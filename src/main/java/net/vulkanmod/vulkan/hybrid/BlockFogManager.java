package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * World-anchored near-field volumetric light field for block-light scattering.
 *
 * <p>Replaces the old view-aligned froxel block scattering (which picked 2 of 15 lights by a
 * per-froxel hash and had no visibility term, producing colored halos, speckle and light leaks).</p>
 *
 * <ul>
 *     <li>{@code block_fog_volume_update.comp}: {@code 128x64x128} cells of {@code 0.5} blocks
 *         (i.e. {@code +-32} blocks XZ, {@code +-16} Y) in a {@code B10G11R11_UFLOAT_PACK32} 3D texture. Texel
 *         index is {@code worldCell & (extent - 1)}, so the volume is anchored to world cells and
 *         never reprojects with the camera. Each frame exactly {@code 1/16} of the world cells
 *         (selected by a hash of the world cell) is re-evaluated: the 4 dominant
 *         {@code LightGrid} emitters (by per-block fog strength and scatter radius) are scored
 *         deterministically, attenuated with the same {@code power * 0.25 / (d^2 + 0.65)} falloff
 *         as surface lighting, scaled by the block's fog strength, windowed smoothly to that
 *         block's per-emitter radius and tested with a voxel visibility/transmittance ray.
 *         Per-block fog profiles live in {@code EmissiveFogBuf} (parallel to the unchanged
 *         {@code EmissiveLightsBuf}), so surface lighting/GI are unaffected. A per-texel
 *         {@code R32_UINT} metadata word (24-bit world-cell id + 8-bit frame stamp) makes cells
 *         that changed identity (camera movement, teleport) or missed a cycle replace their
 *         history instead of blending it.</li>
 *     <li>{@code block_fog_march.comp}: half-render-resolution march terminated at
 *         {@code min(sceneDepth, 32)} blocks, hardware trilinear + {@code REPEAT} sampling of the
 *         field, Beer-Lambert integration with the same density/height profile as the froxel fog.
 *         Output RGB is additive in-scattered radiance, alpha is the marched distance used by the
 *         composite for a depth-aware upsample.</li>
 * </ul>
 */
public class BlockFogManager {

    public static final int EXTENT_X = 128;
    public static final int EXTENT_Y = 64;
    public static final int EXTENT_Z = 128;
    public static final float CELL_SIZE = 0.5f;

    private static final int LOCAL_X = 4;
    private static final int LOCAL_Y = 4;
    private static final int LOCAL_Z = 4;
    /** Camera jump (in 0.5-block cells) that invalidates the whole volume, e.g. a teleport. */
    private static final int TELEPORT_CELLS = 24;

    private int giWidth = 1;
    private int giHeight = 1;

    private VulkanImage volume;
    private VulkanImage meta;
    private final VulkanImage[] halfFog = new VulkanImage[2];
    private int halfFogPing = 0;

    private ComputePipeline updatePipeline;
    private StorageBufferDescriptor uParamsDesc;
    private StorageBufferDescriptor uLightsDesc;
    private StorageBufferDescriptor uLightGridDesc;
    private ImageDescriptor uVoxelOccDesc;
    private ImageDescriptor uVoxelMaskDesc;
    private ImageDescriptor uVoxelAlbedoDesc;
    private ImageDescriptor uVolumeDesc;
    private ImageDescriptor uMetaDesc;
    private StorageBufferDescriptor uEmissiveFogDesc;

    private ComputePipeline marchPipeline;
    private StorageBufferDescriptor mParamsDesc;
    private ImageDescriptor mDepthDesc;
    private ImageDescriptor mVolumeDesc;
    private ImageDescriptor mOutFogDesc;
    private ImageDescriptor mShadowDesc;
    private ImageDescriptor mVoxelOccDesc;
    private ImageDescriptor mBeerShadowDesc;
    private StorageBufferDescriptor mAtmoParamsDesc;
    private StorageBufferDescriptor mDynLightsDesc;
    private ImageDescriptor mMotionDesc;
    private ImageDescriptor mPrevFogDesc;
    private ImageDescriptor mBlueNoiseDesc;
    private AccelerationStructureDescriptor mTlasDesc;
    private boolean marchPipelineRtEnabled = false;

    private final VulkanImage[] clearHalfFogBatch = new VulkanImage[2];
    private final VulkanImage[] clearVolBatch = new VulkanImage[2];

    private boolean pendingClear = true;
    private boolean halfFogNeedsClear = true;
    private boolean halfFogInitialized = false;
    private boolean halfFogHistoryValid = false;
    private boolean volumeCleanZero = false;
    private boolean halfFogCleanZero = false;
    private boolean marchedThisFrame = false;
    private boolean wasBlockFogEnabled = false;
    private boolean hasPrevCell = false;
    private int prevCamCellX;
    private int prevCamCellY;
    private int prevCamCellZ;

    private VulkanImage frameBlueNoise;
    private float frameJitterDeltaX = 0.0f;
    private float frameJitterDeltaY = 0.0f;
    private boolean frameHistoryAllowed = false;

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createImages();
        createPipelines();
    }

    private void updateDimensions(int renderWidth, int renderHeight) {
        this.giWidth = Math.max(1, Math.max(1, renderWidth) / 2);
        this.giHeight = Math.max(1, Math.max(1, renderHeight) / 2);
    }

    private void createImages() {
        if (HybridConfig.BLOCK_FOG_ENABLED) {
            ensureVolumeImages();
        }
        for (int i = 0; i < 2; i++) {
            this.halfFog[i] = createHalfFog(i);
        }
        this.halfFogPing = 0;
        this.pendingClear = true;
        this.halfFogNeedsClear = true;
        this.halfFogInitialized = false;
        this.halfFogHistoryValid = false;
        this.volumeCleanZero = false;
        this.halfFogCleanZero = false;
        this.marchedThisFrame = false;
        this.wasBlockFogEnabled = HybridConfig.BLOCK_FOG_ENABLED;
        this.hasPrevCell = false;
    }

    private void ensureVolumeImages() {
        if (this.volume == null) {
            this.volume = VulkanImage.builder(EXTENT_X, EXTENT_Y, EXTENT_Z)
                    .setName("Hybrid BlockFogVolume")
                    .setFormat(VK_FORMAT_B10G11R11_UFLOAT_PACK32)
                    .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    // linear + REPEAT: the world-anchored volume is sampled toroidally
                    .setLinearFiltering(true)
                    .setClamp(false)
                    .createVulkanImage();
            this.pendingClear = true;
            this.hasPrevCell = false;
        }
        if (this.meta == null) {
            this.meta = VulkanImage.builder(EXTENT_X, EXTENT_Y, EXTENT_Z)
                    .setName("Hybrid BlockFogMeta")
                    .setFormat(VK_FORMAT_R32_UINT)
                    .setUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .setLinearFiltering(false)
                    .setClamp(true)
                    .createVulkanImage();
            this.pendingClear = true;
            this.hasPrevCell = false;
        }
    }

    private VulkanImage createHalfFog(int index) {
        return VulkanImage.builder(this.giWidth, this.giHeight)
                .setName("Hybrid BlockFogHalf_" + index)
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createPipelines() {
        this.uParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uVoxelOccDesc = new ImageDescriptor(3, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelMaskDesc = new ImageDescriptor(4, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelAlbedoDesc = new ImageDescriptor(5, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVolumeDesc = new ImageDescriptor(6, "image3D", "blockFogVolume", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.uMetaDesc = new ImageDescriptor(7, "uimage3D", "blockFogMeta", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.uEmissiveFogDesc = new StorageBufferDescriptor(8, "EmissiveFogBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        buildUpdatePipeline();

        this.mParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mVolumeDesc = new ImageDescriptor(2, "sampler3D", "blockFogVolume", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mOutFogDesc = new ImageDescriptor(3, "image2D", "outBlockFog", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.mShadowDesc = new ImageDescriptor(4, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mVoxelOccDesc = new ImageDescriptor(5, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mBeerShadowDesc = new ImageDescriptor(6, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mAtmoParamsDesc = new StorageBufferDescriptor(7, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mDynLightsDesc = new StorageBufferDescriptor(9, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.mMotionDesc = new ImageDescriptor(10, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mPrevFogDesc = new ImageDescriptor(11, "sampler2D", "halfFogPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.mBlueNoiseDesc = new ImageDescriptor(12, "sampler2D", "cloudNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        buildMarchPipeline();
    }

    private void buildMarchPipeline() {
        this.marchPipeline = HybridResourceUtil.cleanUpPipeline(this.marchPipeline);
        boolean useRt = HybridConfig.isRtActive();
        this.marchPipelineRtEnabled = useRt;

        ComputePipeline.Builder builder = ComputePipeline.builder("block_fog_march")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/block_fog_march.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.mParamsDesc)
                .addImageDescriptor(this.mDepthDesc)
                .addImageDescriptor(this.mVolumeDesc)
                .addImageDescriptor(this.mOutFogDesc)
                .addImageDescriptor(this.mShadowDesc)
                .addImageDescriptor(this.mVoxelOccDesc)
                .addImageDescriptor(this.mBeerShadowDesc)
                .addStorageBuffer(this.mAtmoParamsDesc)
                .addStorageBuffer(this.mDynLightsDesc)
                .addImageDescriptor(this.mMotionDesc)
                .addImageDescriptor(this.mPrevFogDesc)
                .addImageDescriptor(this.mBlueNoiseDesc);
        if (useRt) {
            this.mTlasDesc = new AccelerationStructureDescriptor(8, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.mTlasDesc);
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "1"));
        } else {
            this.mTlasDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0"));
        }
        this.marchPipeline = builder.build();
    }

    private void buildUpdatePipeline() {
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);

        this.updatePipeline = ComputePipeline.builder("block_fog_volume_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/block_fog_volume_update.comp")
                .addStorageBuffer(this.uParamsDesc)
                .addStorageBuffer(this.uLightsDesc)
                .addStorageBuffer(this.uLightGridDesc)
                .addImageDescriptor(this.uVoxelOccDesc)
                .addImageDescriptor(this.uVoxelMaskDesc)
                .addImageDescriptor(this.uVoxelAlbedoDesc)
                .addImageDescriptor(this.uVolumeDesc)
                .addImageDescriptor(this.uMetaDesc)
                .addStorageBuffer(this.uEmissiveFogDesc)
                .build();
    }

    public void rebuildPipelinesForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        if (this.marchPipelineRtEnabled != wantRt) {
            buildMarchPipeline();
        }
    }

    public void resize(int renderWidth, int renderHeight) {
        int newGiW = Math.max(1, Math.max(1, renderWidth) / 2);
        int newGiH = Math.max(1, Math.max(1, renderHeight) / 2);
        if (newGiW == this.giWidth && newGiH == this.giHeight) {
            return;
        }
        for (int i = 0; i < 2; i++) {
            this.halfFog[i] = HybridResourceUtil.freeImage(this.halfFog[i]);
        }
        this.giWidth = newGiW;
        this.giHeight = newGiH;
        for (int i = 0; i < 2; i++) {
            this.halfFog[i] = createHalfFog(i);
        }
        this.halfFogPing = 0;
        this.halfFogNeedsClear = true;
        this.halfFogInitialized = false;
        this.halfFogHistoryValid = false;
        this.halfFogCleanZero = false;
        this.marchedThisFrame = false;
    }

    public void recreateForFrames(int framesNum) {
    }

    public void resetHistory() {
        this.pendingClear = true;
        this.halfFogNeedsClear = true;
        this.halfFogInitialized = false;
        this.halfFogHistoryValid = false;
        this.volumeCleanZero = false;
        this.halfFogCleanZero = false;
        this.marchedThisFrame = false;
        this.halfFogPing = 0;
        this.hasPrevCell = false;
        this.prevCamCellX = 0;
        this.prevCamCellY = 0;
        this.prevCamCellZ = 0;
    }

    /**
     * Supplies per-frame blue-noise, jitter delta, and history validity for {@code block_fog_march.comp}.
     * Called once per frame before Window B with zero allocations.
     */
    public void prepareMarchFrame(
            VulkanImage blueNoiseImg,
            float jitterDeltaX,
            float jitterDeltaY,
            boolean historyAllowed
    ) {
        this.frameBlueNoise = blueNoiseImg;
        this.frameJitterDeltaX = Float.isFinite(jitterDeltaX) ? jitterDeltaX : 0.0f;
        this.frameJitterDeltaY = Float.isFinite(jitterDeltaY) ? jitterDeltaY : 0.0f;
        this.frameHistoryAllowed = historyAllowed;
    }

    /**
     * Flips the {@code halfFog[2]} ping-pong index after downstream composite and translucent passes
     * have finished reading the current frame's {@link #getHalfFog()}.
     */
    public void commitFrame() {
        if (this.marchedThisFrame) {
            this.halfFogPing = 1 - this.halfFogPing;
            this.halfFogHistoryValid = true;
            this.marchedThisFrame = false;
        }
    }

    public boolean isVolumeActive() {
        return HybridConfig.BLOCK_FOG_ENABLED
                && this.volume != null
                && this.meta != null
                && this.halfFog[0] != null
                && this.halfFog[1] != null
                && this.updatePipeline != null
                && this.marchPipeline != null;
    }

    public boolean isMarchReady() {
        return this.halfFog[0] != null && this.halfFog[1] != null && this.marchPipeline != null;
    }

    /**
     * Performs one-time / teleport / reset clears upfront before Window A.
     * <ul>
     *     <li>Always clears both {@code halfFog[0]} and {@code halfFog[1]} to zero and transitions
     *         both to {@code SHADER_READ_ONLY_OPTIMAL} on init, resize, reset, teleport, or disable.</li>
     *     <li>When {@code BLOCK_FOG_ENABLED} is {@code true}, clears {@code volume} and {@code meta}
     *         if {@code pendingClear} or teleport threshold is hit, leaving them in {@code GENERAL}
     *         so the Window A pre-barrier synchronizes {@code TRANSFER_WRITE -> COMPUTE READ|WRITE}.</li>
     * </ul>
     */
    public void prepareClearIfNeeded(
            VkCommandBuffer cmd,
            int camCellX, int camCellY, int camCellZ
    ) {
        SharedDummyResources.ensureCleared(cmd);
        this.marchedThisFrame = false;
        if (this.halfFog[0] == null || this.halfFog[1] == null) {
            return;
        }
        if (!HybridConfig.BLOCK_FOG_ENABLED) {
            if (this.wasBlockFogEnabled) {
                this.halfFogNeedsClear = true;
                this.halfFogInitialized = false;
                this.halfFogHistoryValid = false;
                this.wasBlockFogEnabled = false;
            }
            if (this.halfFogNeedsClear || !this.halfFogInitialized) {
                clearBothHalfFog(cmd);
            }
            return;
        }
        this.wasBlockFogEnabled = true;
        ensureVolumeImages();
        if (!isVolumeActive()) {
            return;
        }

        if (this.hasPrevCell) {
            int dx = Math.abs(camCellX - this.prevCamCellX);
            int dy = Math.abs(camCellY - this.prevCamCellY);
            int dz = Math.abs(camCellZ - this.prevCamCellZ);
            if (dx > TELEPORT_CELLS || dy > TELEPORT_CELLS || dz > TELEPORT_CELLS) {
                this.pendingClear = true;
                this.halfFogNeedsClear = true;
                this.halfFogHistoryValid = false;
            }
        }
        this.prevCamCellX = camCellX;
        this.prevCamCellY = camCellY;
        this.prevCamCellZ = camCellZ;
        this.hasPrevCell = true;

        if (this.halfFogNeedsClear) {
            clearBothHalfFog(cmd);
        }

        if (this.pendingClear) {
            try (MemoryStack stack = stackPush()) {
                this.clearVolBatch[0] = this.volume;
                this.clearVolBatch[1] = this.meta;
                batchTransitionToGeneralForClear(cmd, stack, this.clearVolBatch, 2);
                clearImage(cmd, stack, this.volume, 0.0f);
                clearImage(cmd, stack, this.meta, 0);
            }
            this.pendingClear = false;
            this.volumeCleanZero = true;
        }
    }

    private void clearBothHalfFog(VkCommandBuffer cmd) {
        try (MemoryStack stack = stackPush()) {
            this.clearHalfFogBatch[0] = this.halfFog[0];
            this.clearHalfFogBatch[1] = this.halfFog[1];
            batchTransitionToGeneralForClear(cmd, stack, this.clearHalfFogBatch, 2);
            clearImage(cmd, stack, this.halfFog[0], 0.0f);
            clearImage(cmd, stack, this.halfFog[1], 0.0f);
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.clearHalfFogBatch);
        }
        this.halfFogNeedsClear = false;
        this.halfFogInitialized = true;
        this.halfFogHistoryValid = false;
        this.halfFogCleanZero = true;
    }

    public void dispatchVolumeUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager
    ) {
        if (!isVolumeActive() || paramsBuf == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        // T1-6: Skip 65K-thread volume update when zero emissive block lights exist; if volume still
        // holds prior radiance, schedule a full clear on next frame's prepareClearIfNeeded().
        if (lightGrid.getActiveLightCount() <= 0) {
            if (!this.volumeCleanZero) {
                this.pendingClear = true;
            }
            return;
        }
        this.uParamsDesc.setBuffer(paramsBuf);
        this.uLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.uLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.uVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.uVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.uVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.uVolumeDesc.setImage(this.volume);
        this.uMetaDesc.setImage(this.meta);
        this.uEmissiveFogDesc.setBuffer(lightGrid.getActiveEmissiveFogBuffer(frameIndex));

        // Compact 1/16 world-anchored dispatch over 64x32x32 2x2x4-cell blocks (65,536 threads).
        this.updatePipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(EXTENT_X / 2, LOCAL_X),
                HybridResourceUtil.divUp(EXTENT_Y / 2, LOCAL_Y),
                HybridResourceUtil.divUp(EXTENT_Z / 4, LOCAL_Z));
        this.volumeCleanZero = false;
    }

    public void dispatchHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VulkanImage fallbackVolume3D,
            VoxelWorldManager voxelWorld
    ) {
        dispatchHalfMarch(cmd, frameIndex, paramsBuf, gbuffer, shadowMap, fallbackVolume3D, voxelWorld, null, null);
    }

    public void dispatchHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VulkanImage fallbackVolume3D,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        dispatchHalfMarch(cmd, frameIndex, paramsBuf, gbuffer, shadowMap, fallbackVolume3D, voxelWorld,
                atmosphereManager, beerShadowMap, null);
    }

    public void dispatchHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VulkanImage fallbackVolume3D,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            RtAccelerationManager rtManager
    ) {
        dispatchHalfMarch(cmd, frameIndex, paramsBuf, gbuffer, shadowMap, fallbackVolume3D, voxelWorld,
                atmosphereManager, beerShadowMap, rtManager, null);
    }

    public void dispatchHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VulkanImage fallbackVolume3D,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            RtAccelerationManager rtManager,
            StorageBuffer dynLightsBuf
    ) {
        dispatchHalfMarch(cmd, frameIndex, paramsBuf, gbuffer, shadowMap, fallbackVolume3D, voxelWorld,
                atmosphereManager, beerShadowMap, rtManager, dynLightsBuf, 1, false);
    }

    public void dispatchHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VulkanImage fallbackVolume3D,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            RtAccelerationManager rtManager,
            StorageBuffer dynLightsBuf,
            int activeLightCount,
            boolean isUnderwater
    ) {
        if (!isMarchReady() || paramsBuf == null || gbuffer == null || shadowMap == null || shadowMap.getDepthImage() == null
                || voxelWorld == null || voxelWorld.getVoxelOccupancy() == null) {
            return;
        }
        // T1-6: Skip half-res march when no emissive/dynamic lights exist and camera is not underwater
        // (after ensuring both halfFog[0/1] are clean zero; on the 1 transition frame, run the trivial
        // zero-output march and schedule clearBothHalfFog() for the next frame).
        int dynLightCount = (dynLightsBuf != null && dynLightsBuf.getDataPtr() != 0L)
                ? MemoryUtil.memGetInt(dynLightsBuf.getDataPtr())
                : 0;
        if (!isUnderwater && (!HybridConfig.BLOCK_FOG_ENABLED || (activeLightCount <= 0 && dynLightCount <= 0))) {
            if (this.halfFogCleanZero) {
                return;
            }
            this.halfFogNeedsClear = true;
        }
        SharedDummyResources.ensureCleared(cmd);
        VulkanImage volImg = (isVolumeActive() && this.volume != null)
                ? this.volume
                : (fallbackVolume3D != null ? fallbackVolume3D : SharedDummyResources.getZero3D());
        StorageBuffer atmoBuf = resolveAtmoParams(atmosphereManager, frameIndex);
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());
        VulkanImage motionImg = gbuffer.getMotion() != null
                ? gbuffer.getMotion()
                : SharedDummyResources.getBlack2D();
        VulkanImage blueNoiseImg = this.frameBlueNoise != null
                ? this.frameBlueNoise
                : SharedDummyResources.getWhite2D();
        this.mParamsDesc.setBuffer(paramsBuf);
        this.mDepthDesc.setImage(gbuffer.getDepth());
        this.mVolumeDesc.setImage(volImg);
        this.mOutFogDesc.setImage(this.halfFog[this.halfFogPing]);
        this.mShadowDesc.setImage(shadowMap.getDepthImage());
        this.mVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.mBeerShadowDesc.setImage(bsmImg);
        this.mAtmoParamsDesc.setBuffer(atmoBuf);
        this.mDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.mMotionDesc.setImage(motionImg);
        this.mPrevFogDesc.setImage(this.halfFog[1 - this.halfFogPing]);
        this.mBlueNoiseDesc.setImage(blueNoiseImg);
        if (this.mTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            if (tlasHandle == VK_NULL_HANDLE) {
                return;
            }
            this.mTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }

        boolean historyValid = this.halfFogHistoryValid && this.frameHistoryAllowed;
        int gx = HybridResourceUtil.divUp(this.giWidth, 8);
        int gy = HybridResourceUtil.divUp(this.giHeight, 8);
        this.marchPipeline.bind(cmd, frameIndex);
        this.marchPipeline.pushConstantsFloat4(
                cmd,
                historyValid ? this.frameJitterDeltaX : 0.0f,
                historyValid ? this.frameJitterDeltaY : 0.0f,
                historyValid ? 1.0f : 0.0f,
                0.0f
        );
        this.marchPipeline.dispatch(cmd, gx, gy, 1);
        this.halfFogInitialized = true;
        this.halfFogCleanZero = false;
        this.marchedThisFrame = true;
    }

    private static StorageBuffer resolveAtmoParams(AtmosphereManager atmosphereManager, int frameIndex) {
        if (atmosphereManager != null) {
            StorageBuffer buf = atmosphereManager.getParamsBuffer(frameIndex);
            if (buf != null) {
                return buf;
            }
        }
        return SharedDummyResources.getZeroBuffer();
    }

    private static void clearImage(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image, float value) {
        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.float32(0, value);
        clear.float32(1, value);
        clear.float32(2, value);
        clear.float32(3, value);
        clearImage(cmd, stack, image, clear);
    }

    private static void clearImage(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image, int value) {
        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.uint32(0, value);
        clear.uint32(1, value);
        clear.uint32(2, value);
        clear.uint32(3, value);
        clearImage(cmd, stack, image, clear);
    }

    private static void clearImage(VkCommandBuffer cmd, MemoryStack stack, VulkanImage image, VkClearColorValue clear) {
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        range.baseMipLevel(0);
        range.levelCount(1);
        range.baseArrayLayer(0);
        range.layerCount(1);
        vkCmdClearColorImage(cmd, image.getId(), VK_IMAGE_LAYOUT_GENERAL, clear, range);
    }

    /**
     * Minimal batched layout transition to {@code GENERAL} targeting {@code TRANSFER_WRITE}
     * immediately before {@code vkCmdClearColorImage} (one-time init / teleport only).
     */
    private static void batchTransitionToGeneralForClear(VkCommandBuffer cmd, MemoryStack stack,
                                                         VulkanImage[] images, int count) {
        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(count, stack);
        for (int i = 0; i < count; i++) {
            VulkanImage image = images[i];
            int oldLayout = image.getCurrentLayout();
            // PA-03: canonical source scope (SHADER_READ_ONLY includes VERTEX_SHADER for
            // rain_streak.vsh's blockFogVolume reads) -> no WAR against the reset clear.
            long srcStage = VulkanImage.srcStageForLayout(oldLayout);
            long srcAccess = VulkanImage.srcAccessForLayout(oldLayout);
            org.lwjgl.vulkan.VkImageMemoryBarrier2 barrier = barriers.get(i);
            barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
            barrier.srcStageMask(srcStage);
            barrier.srcAccessMask(srcAccess);
            barrier.dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            barrier.dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
            barrier.oldLayout(oldLayout);
            barrier.newLayout(VK_IMAGE_LAYOUT_GENERAL);
            barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.image(image.getId());
            barrier.subresourceRange().aspectMask(image.aspect);
            barrier.subresourceRange().baseMipLevel(0);
            barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
            barrier.subresourceRange().baseArrayLayer(0);
            barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
            image.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
        }
        VkDependencyInfoKHR dependencyInfo = VkDependencyInfoKHR.calloc(stack);
        dependencyInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        dependencyInfo.pImageMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dependencyInfo);
    }

    public VulkanImage getVolume() {
        return this.volume;
    }

    public VulkanImage getMeta() {
        return this.meta;
    }

    public VulkanImage getHalfFog() {
        return this.halfFog[this.halfFogPing];
    }

    public VulkanImage getHalfFogPrev() {
        return this.halfFog[1 - this.halfFogPing];
    }

    public VulkanImage getDummyVolume3D() {
        return SharedDummyResources.getZero3D();
    }

    public void cleanUp() {
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);
        this.marchPipeline = HybridResourceUtil.cleanUpPipeline(this.marchPipeline);
        this.volume = HybridResourceUtil.freeImage(this.volume);
        this.meta = HybridResourceUtil.freeImage(this.meta);
        for (int i = 0; i < 2; i++) {
            this.halfFog[i] = HybridResourceUtil.freeImage(this.halfFog[i]);
        }
        this.frameBlueNoise = null;
        this.halfFogHistoryValid = false;
        this.volumeCleanZero = false;
        this.halfFogCleanZero = false;
        this.marchedThisFrame = false;
    }
}
