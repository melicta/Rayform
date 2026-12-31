package net.vulkanmod.vulkan.hybrid.rt;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.hybrid.SharedDummyResources;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Phase 4B world-space SHaRC (Spatial Hash Radiance Cache) manager.
 *
 * <p>Maintains a fixed-capacity GPU hash table anchored to the TLAS 64-block anchor:
 * <ul>
 *     <li>{@code sharc_update.comp}: traces adaptive {@code 64x64} (4,096 probes, steady state) or
 *         {@code 64x96} (6,144 probes, fast camera turn/cut burst) rays/frame into the TLAS</li>
 *     <li>{@code sharc_resolve.comp}: resolves accumulated samples into {@code resolvedBuffer}</li>
 * </ul>
 * When inactive, exposes valid 16-byte zeroed dummy buffers so downstream readers
 * ({@code diffuse_gi_dda.comp}, {@code rt_specular_half.comp}) keep fixed descriptor layouts.
 */
public final class SharcRadianceCache {

    public static final int CAPACITY = 524288; // 1 << 19 (mask 0x7FFFF)
    public static final int PROBE_GRID = 64;   // Legacy X-grid constant (64)
    public static final int PROBE_GRID_X = 64;
    public static final int PROBE_GRID_Y_STEADY = 64; // 64x64 = 4,096 probes/frame steady state (8x8x1 WGs)
    public static final int PROBE_GRID_Y_BURST = 96;  // 64x96 = 6,144 probes/frame on fast turns/cuts (8x12x1 WGs)
    public static final int PROBE_GRID_Y = PROBE_GRID_Y_BURST;
    public static final int RESOLVE_LOCAL_SIZE = 256;
    public static final int DIRTY_WORD_COUNT = CAPACITY >>> 5; // 16,384 uints (64 KiB bitmask)
    public static final int BARRIER_BUFFER_COUNT = 4;

    // Camera-motion thresholds triggering 64x96 burst warm-up (keeps wp01_subfloor_dark_turn 2x warm-up).
    private static final float TURN_BURST_COS_THRESHOLD = 0.9993908f; // cos(2.0 deg) per frame
    private static final double CUT_BURST_DIST_SQ = 16.0;             // > 4 m/frame camera cut/teleport
    private static final int TURN_BURST_COOLDOWN_FRAMES = 6;
    private static final int CUT_BURST_COOLDOWN_FRAMES = 12;

    // 2 mat4 (128) + 5 vec4 (80) + 4 ivec4 (64) = 272 bytes (exact lockstep with HYBRID_SHARC_PARAMS_FIELDS)
    public static final int PARAMS_BYTES = 272;

    private static final long KEYS_BYTES = (long) CAPACITY * 8L;      // 4 MB
    private static final long ACCUM_BYTES = (long) CAPACITY * 16L;    // 8 MB
    private static final long RESOLVED_BYTES = (long) CAPACITY * 16L; // 8 MB
    private static final long DIRTY_BITS_BYTES = (long) DIRTY_WORD_COUNT * 4L; // 64 KiB

    private StorageBuffer keysBuffer;
    private StorageBuffer accumBuffer;
    private StorageBuffer resolvedBuffer;
    private StorageBuffer dirtyBitsBuffer;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private int framesNum = 0;

    private ComputePipeline updatePipeline;
    private StorageBufferDescriptor uParamsDesc;
    private StorageBufferDescriptor uLightsDesc;
    private StorageBufferDescriptor uLightGridDesc;
    private ImageDescriptor uDepthDesc;
    private ImageDescriptor uNormalDesc;
    private ImageDescriptor uShadowDesc;
    private ImageDescriptor uVoxelOccDesc;
    private ImageDescriptor uVoxelAlbedoDesc;
    private AccelerationStructureDescriptor uTlasDesc;
    private StorageBufferDescriptor uSectionMetaDesc;
    private ImageDescriptor uBlockAtlasDesc;
    private StorageBufferDescriptor uKeysDesc;
    private StorageBufferDescriptor uAccumDesc;
    private StorageBufferDescriptor uResolvedDesc;
    private ImageDescriptor uSkyCloudEnvDesc;
    private ImageDescriptor uBeerShadowDesc;
    private StorageBufferDescriptor uAtmoParamsDesc;
    private StorageBufferDescriptor uDynLightsDesc;
    private StorageBufferDescriptor uDirtyBitsDesc;

    private ComputePipeline resolvePipeline;
    private StorageBufferDescriptor rParamsDesc;
    private StorageBufferDescriptor rKeysDesc;
    private StorageBufferDescriptor rAccumDesc;
    private StorageBufferDescriptor rResolvedDesc;
    private StorageBufferDescriptor rDirtyBitsDesc;

    private boolean active = false;
    private boolean pipelinesPosFetch = false;
    private boolean pipelinesInt64Atomics = false;
    private boolean hasAnchor = false;
    private double prevAnchorX = 0.0;
    private double prevAnchorY = 0.0;
    private double prevAnchorZ = 0.0;
    private boolean pendingClear = true;
    private boolean hasHistory = false;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private int frameCounter = 0;
    private boolean hasPrevCamPose = false;
    private double prevCamX = 0.0;
    private double prevCamY = 0.0;
    private double prevCamZ = 0.0;
    private float prevFwdX = 0.0f;
    private float prevFwdY = 0.0f;
    private float prevFwdZ = -1.0f;
    private int burstFramesRemaining = 0;
    private int currentProbeGridY = PROBE_GRID_Y_BURST;

    public void init(int framesNum) {
        cleanUp();
        this.framesNum = Math.max(0, framesNum);
        if (this.framesNum <= 0) {
            return;
        }

        this.paramsBuffers = new PerFrameParamBuffer("Hybrid SharcParams", PARAMS_BYTES, this.framesNum);
        initDescriptors();

        if (HybridConfig.isRtSharcActive()) {
            allocateActiveResources();
        }
    }

    private void initDescriptors() {
        this.uParamsDesc = new StorageBufferDescriptor(0, "SharcParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uShadowDesc = new ImageDescriptor(5, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelOccDesc = new ImageDescriptor(6, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uVoxelAlbedoDesc = new ImageDescriptor(7, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uTlasDesc = new AccelerationStructureDescriptor(8, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uSectionMetaDesc = new StorageBufferDescriptor(9, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uBlockAtlasDesc = new ImageDescriptor(10, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uKeysDesc = new StorageBufferDescriptor(11, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uAccumDesc = new StorageBufferDescriptor(12, "SharcAccumBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uResolvedDesc = new StorageBufferDescriptor(13, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uSkyCloudEnvDesc = new ImageDescriptor(14, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uBeerShadowDesc = new ImageDescriptor(15, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.uAtmoParamsDesc = new StorageBufferDescriptor(16, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uDynLightsDesc = new StorageBufferDescriptor(17, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uDirtyBitsDesc = new StorageBufferDescriptor(18, "SharcDirtyBitsBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.rParamsDesc = new StorageBufferDescriptor(0, "SharcParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rKeysDesc = new StorageBufferDescriptor(1, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rAccumDesc = new StorageBufferDescriptor(2, "SharcAccumBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rResolvedDesc = new StorageBufferDescriptor(3, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rDirtyBitsDesc = new StorageBufferDescriptor(4, "SharcDirtyBitsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
    }

    private void allocateActiveResources() {
        this.keysBuffer = new StorageBuffer(
                "Hybrid SharcKeys", KEYS_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.accumBuffer = new StorageBuffer(
                "Hybrid SharcAccum", ACCUM_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.resolvedBuffer = new StorageBuffer(
                "Hybrid SharcResolved", RESOLVED_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.dirtyBitsBuffer = new StorageBuffer(
                "Hybrid SharcDirtyBits", DIRTY_BITS_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);

        buildPipelines();
        this.active = true;
        this.pendingClear = true;
        this.hasHistory = false;
        this.hasAnchor = false;
        this.frameCounter = 0;
        this.hasPrevCamPose = false;
        this.burstFramesRemaining = CUT_BURST_COOLDOWN_FRAMES;
        this.currentProbeGridY = PROBE_GRID_Y_BURST;
    }

    private void buildPipelines() {
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);
        this.resolvePipeline = HybridResourceUtil.cleanUpPipeline(this.resolvePipeline);

        boolean usePosFetch = HybridConfig.useRtPositionFetch();
        boolean useInt64Atomics = DeviceManager.shaderBufferInt64AtomicsEnabled;
        this.pipelinesPosFetch = usePosFetch;
        this.pipelinesInt64Atomics = useInt64Atomics;

        this.updatePipeline = ComputePipeline.builder("sharc_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/sharc_update.comp")
                .setShaderDefines(Map.of(
                        "HYBRID_USE_RT", "1",
                        "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                        "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0"
                ))
                .addStorageBuffer(this.uParamsDesc)
                .addStorageBuffer(this.uLightsDesc)
                .addStorageBuffer(this.uLightGridDesc)
                .addImageDescriptor(this.uDepthDesc)
                .addImageDescriptor(this.uNormalDesc)
                .addImageDescriptor(this.uShadowDesc)
                .addImageDescriptor(this.uVoxelOccDesc)
                .addImageDescriptor(this.uVoxelAlbedoDesc)
                .addAccelerationStructure(this.uTlasDesc)
                .addStorageBuffer(this.uSectionMetaDesc)
                .addImageDescriptor(this.uBlockAtlasDesc)
                .addStorageBuffer(this.uKeysDesc)
                .addStorageBuffer(this.uAccumDesc)
                .addStorageBuffer(this.uResolvedDesc)
                .addImageDescriptor(this.uSkyCloudEnvDesc)
                .addImageDescriptor(this.uBeerShadowDesc)
                .addStorageBuffer(this.uAtmoParamsDesc)
                .addStorageBuffer(this.uDynLightsDesc)
                .addStorageBuffer(this.uDirtyBitsDesc)
                .build();

        this.resolvePipeline = ComputePipeline.builder("sharc_resolve")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/sharc_resolve.comp")
                .setShaderDefines(Map.of(
                        "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0"
                ))
                .addStorageBuffer(this.rParamsDesc)
                .addStorageBuffer(this.rKeysDesc)
                .addStorageBuffer(this.rAccumDesc)
                .addStorageBuffer(this.rResolvedDesc)
                .addStorageBuffer(this.rDirtyBitsDesc)
                .build();
    }

    private void freeActiveResources() {
        this.active = false;
        this.updatePipeline = HybridResourceUtil.cleanUpPipeline(this.updatePipeline);
        this.resolvePipeline = HybridResourceUtil.cleanUpPipeline(this.resolvePipeline);
        if (this.keysBuffer != null) {
            this.keysBuffer.scheduleFree();
            this.keysBuffer = null;
        }
        if (this.accumBuffer != null) {
            this.accumBuffer.scheduleFree();
            this.accumBuffer = null;
        }
        if (this.resolvedBuffer != null) {
            this.resolvedBuffer.scheduleFree();
            this.resolvedBuffer = null;
        }
        if (this.dirtyBitsBuffer != null) {
            this.dirtyBitsBuffer.scheduleFree();
            this.dirtyBitsBuffer = null;
        }
        this.hasAnchor = false;
        this.hasHistory = false;
        this.pendingClear = true;
        this.frameCounter = 0;
        this.hasPrevCamPose = false;
        this.burstFramesRemaining = 0;
        this.currentProbeGridY = PROBE_GRID_Y_STEADY;
    }

    public void recreateForFrames(int framesNum) {
        this.framesNum = Math.max(0, framesNum);
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(this.framesNum);
        } else if (this.framesNum > 0) {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid SharcParams", PARAMS_BYTES, this.framesNum);
        }
    }

    public void rebuildPipelinesForRt() {
        boolean wantActive = HybridConfig.isRtSharcActive();
        if (!wantActive) {
            if (this.active) {
                freeActiveResources();
            }
            return;
        }
        if (!this.active) {
            if (this.framesNum > 0) {
                allocateActiveResources();
            }
            return;
        }
        boolean wantPosFetch = HybridConfig.useRtPositionFetch();
        boolean wantInt64Atomics = DeviceManager.shaderBufferInt64AtomicsEnabled;
        if (this.pipelinesPosFetch != wantPosFetch || this.pipelinesInt64Atomics != wantInt64Atomics) {
            buildPipelines();
            resetHistory();
        }
    }

    public void resetHistory() {
        this.hasAnchor = false;
        this.hasHistory = false;
        this.pendingClear = true;
        this.frameCounter = 0;
        this.hasPrevCamPose = false;
        this.burstFramesRemaining = CUT_BURST_COOLDOWN_FRAMES;
        this.currentProbeGridY = PROBE_GRID_Y_BURST;
    }

    public void updateAnchor(double anchorX, double anchorY, double anchorZ) {
        if (!this.hasAnchor) {
            this.prevAnchorX = anchorX;
            this.prevAnchorY = anchorY;
            this.prevAnchorZ = anchorZ;
            this.hasAnchor = true;
            this.pendingClear = true;
            this.hasHistory = false;
            return;
        }
        double dx = anchorX - this.prevAnchorX;
        double dy = anchorY - this.prevAnchorY;
        double dz = anchorZ - this.prevAnchorZ;
        this.prevAnchorX = anchorX;
        this.prevAnchorY = anchorY;
        this.prevAnchorZ = anchorZ;
        // World-locked 6-face keys survive normal 64-block TLAS anchor shifts without wiping the table.
        // Wipe only on teleports > 256 blocks (dimension changes & explicit clears handled separately).
        if (dx * dx + dy * dy + dz * dz > 256.0 * 256.0) {
            this.pendingClear = true;
            this.hasHistory = false;
        }
    }

    public void clearIfNeeded(VkCommandBuffer cmd) {
        if (cmd == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        boolean clearActive = this.active && this.pendingClear
                && this.keysBuffer != null && this.accumBuffer != null
                && this.resolvedBuffer != null && this.dirtyBitsBuffer != null;
        if (clearActive) {
            try (MemoryStack stack = stackPush()) {
                recordBufferBarriers(stack, cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                vkCmdFillBuffer(cmd, this.keysBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                vkCmdFillBuffer(cmd, this.accumBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                vkCmdFillBuffer(cmd, this.resolvedBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                vkCmdFillBuffer(cmd, this.dirtyBitsBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
                this.pendingClear = false;
                this.hasHistory = false;
                recordBufferBarriers(stack, cmd,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
            }
        }
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            double camX,
            double camY,
            double camZ,
            int renderW,
            int renderH
    ) {
        if (!isActive() || this.paramsBuffers == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return false;
        }

        int dimMode = ctx != null ? ctx.dimMode : EnvironmentState.DIM_OVERWORLD;
        boolean dimChanged = dimMode != this.prevDimMode;
        if (dimChanged) {
            this.prevDimMode = dimMode;
            this.pendingClear = true;
            this.hasHistory = false;
        }

        // Zero-alloc camera forward extraction from invCurrMVP center ray (z=0.0 -> z=0.5, safe for infinite far).
        float fwdX = this.prevFwdX;
        float fwdY = this.prevFwdY;
        float fwdZ = this.prevFwdZ;
        boolean validFwd = false;
        if (invCurrMVP != null) {
            float nearW = invCurrMVP.m33();
            float invNearW = Math.abs(nearW) > 1e-6f ? (1.0f / nearW) : 1.0f;
            float nearX = invCurrMVP.m30() * invNearW;
            float nearY = invCurrMVP.m31() * invNearW;
            float nearZ = invCurrMVP.m32() * invNearW;

            float midW = nearW + invCurrMVP.m23() * 0.5f;
            float invMidW = Math.abs(midW) > 1e-6f ? (1.0f / midW) : 1.0f;
            float dx = (invCurrMVP.m30() + invCurrMVP.m20() * 0.5f) * invMidW - nearX;
            float dy = (invCurrMVP.m31() + invCurrMVP.m21() * 0.5f) * invMidW - nearY;
            float dz = (invCurrMVP.m32() + invCurrMVP.m22() * 0.5f) * invMidW - nearZ;
            float lenSq = dx * dx + dy * dy + dz * dz;
            if (lenSq > 1e-10f && Float.isFinite(lenSq)) {
                float invLen = (float) (1.0 / Math.sqrt(lenSq));
                fwdX = dx * invLen;
                fwdY = dy * invLen;
                fwdZ = dz * invLen;
                validFwd = true;
            }
        }

        if (!this.hasPrevCamPose || this.pendingClear || !this.hasHistory || dimChanged) {
            this.burstFramesRemaining = Math.max(this.burstFramesRemaining, CUT_BURST_COOLDOWN_FRAMES);
        } else {
            double cdx = camX - this.prevCamX;
            double cdy = camY - this.prevCamY;
            double cdz = camZ - this.prevCamZ;
            if (cdx * cdx + cdy * cdy + cdz * cdz > CUT_BURST_DIST_SQ) {
                this.burstFramesRemaining = Math.max(this.burstFramesRemaining, CUT_BURST_COOLDOWN_FRAMES);
            } else if (validFwd) {
                float fwdDot = fwdX * this.prevFwdX + fwdY * this.prevFwdY + fwdZ * this.prevFwdZ;
                if (fwdDot < TURN_BURST_COS_THRESHOLD) {
                    this.burstFramesRemaining = Math.max(this.burstFramesRemaining, TURN_BURST_COOLDOWN_FRAMES);
                }
            }
        }
        this.prevCamX = camX;
        this.prevCamY = camY;
        this.prevCamZ = camZ;
        if (validFwd) {
            this.prevFwdX = fwdX;
            this.prevFwdY = fwdY;
            this.prevFwdZ = fwdZ;
        }
        this.hasPrevCamPose = true;

        if (this.burstFramesRemaining > 0) {
            this.currentProbeGridY = PROBE_GRID_Y_BURST;
            this.burstFramesRemaining--;
        } else {
            this.currentProbeGridY = PROBE_GRID_Y_STEADY;
        }

        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int rtFlags = rtManager != null ? rtManager.getRtFlags() : 0;
        int packedMeta = (dimMode & 0xFF) | ((this.hasHistory ? 1 : 0) << 8);
        int anchorBlockX = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorX()) : 0;
        int anchorBlockY = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorY()) : 0;
        int anchorBlockZ = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorZ()) : 0;
        // Advance frame ID once at prepareParams so SharcParams, GiParams, SpecularParams,
        // TranslucentUB, and RainParams all observe the exact same currFrameId for this frame.
        this.frameCounter = (this.frameCounter + 1) & 0xFFFFFF;
        if (this.frameCounter == 0) {
            this.frameCounter = 1;
        }
        int effectiveRtRadius = (rtManager != null) ? rtManager.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS;
        float tlasRadius = (float) ((effectiveRtRadius + 1) * 16);

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP
                .putMat4(invCurrMVP)
                // offset 64: shadowVP
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: voxelCamOffset (w = tlasRadius blocks for cave-safe sky miss guard)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        tlasRadius)
                // offset 176: lightGridCamOffset (w = activeLightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 192: tlasCamOffset (w = rtFlags)
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        (float) rtFlags)
                // offset 208: voxelOriginMod (w = frameCounter)
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 224: lightGridOriginCell (w = dimMode | (hasHistory << 8))
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        packedMeta)
                // offset 240: renderSize (.xy = renderSize, .zw = ivec2(64, 64|96))
                .putIVec4(Math.max(1, renderW), Math.max(1, renderH), PROBE_GRID_X, this.currentProbeGridY)
                // offset 256: tlasAnchorBlock (.xyz = world block coords of TLAS anchor, .w = sharcFrameId)
                .putIVec4(anchorBlockX, anchorBlockY, anchorBlockZ, this.frameCounter)
                .finish(PARAMS_BYTES);

        return true;
    }

    public void dispatchUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchUpdate(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager, skyCloudEnvLUT, null, null);
    }

    public void dispatchUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        dispatchUpdate(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                skyCloudEnvLUT, atmosphereManager, beerShadowMap, null);
    }

    public void dispatchUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf
    ) {
        if (!isActive() || this.updatePipeline == null || this.paramsBuffers == null
                || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        StorageBuffer atmoBuf = (atmosphereManager != null && atmosphereManager.getParamsBuffer(frameIndex) != null)
                ? atmosphereManager.getParamsBuffer(frameIndex)
                : SharedDummyResources.getZeroBuffer();
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());

        this.uParamsDesc.setBuffer(paramsBuf);
        this.uLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.uLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.uDepthDesc.setImage(gbuffer.getDepth());
        this.uNormalDesc.setImage(gbuffer.getNormalMat());
        this.uShadowDesc.setImage(shadowMap.getDepthImage());
        this.uVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.uVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
        long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
        this.uTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
        this.uSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        this.uBlockAtlasDesc.setImage(resolveBlockAtlas(gbuffer.getAlbedo()));
        this.uKeysDesc.setBuffer(this.keysBuffer);
        this.uAccumDesc.setBuffer(this.accumBuffer);
        this.uResolvedDesc.setBuffer(this.resolvedBuffer);
        this.uSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : SharedDummyResources.getBlack2D());
        this.uBeerShadowDesc.setImage(bsmImg);
        this.uAtmoParamsDesc.setBuffer(atmoBuf);
        this.uDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.uDirtyBitsDesc.setBuffer(this.dirtyBitsBuffer);

        this.updatePipeline.dispatch(cmd, frameIndex, PROBE_GRID_X / 8, this.currentProbeGridY / 8, 1);
    }

    public void recordUpdateToResolveBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (!isActive() || cmd == null) {
            return;
        }
        // Targeted buffer barriers on SHaRC SSBOs only (never global memory barrier, which stalls irc_update.comp)
        recordBufferBarriers(stack, cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
    }

    public void dispatchResolve(VkCommandBuffer cmd, int frameIndex) {
        if (!isActive() || this.resolvePipeline == null || this.paramsBuffers == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        this.rParamsDesc.setBuffer(paramsBuf);
        this.rKeysDesc.setBuffer(this.keysBuffer);
        this.rAccumDesc.setBuffer(this.accumBuffer);
        this.rResolvedDesc.setBuffer(this.resolvedBuffer);
        this.rDirtyBitsDesc.setBuffer(this.dirtyBitsBuffer);

        // 64 WGs (16,384 threads, 32x fewer than 2,048 WGs): each thread drains its 32-slot dirty word + 1 GC slot.
        this.resolvePipeline.dispatch(cmd, frameIndex, HybridResourceUtil.divUp(DIRTY_WORD_COUNT, RESOLVE_LOCAL_SIZE), 1, 1);
        this.hasHistory = true;
    }

    /**
     * Populates 4 targeted {@code VkBufferMemoryBarrier2KHR} entries for {@code keysBuffer},
     * {@code accumBuffer}, {@code resolvedBuffer}, and {@code dirtyBitsBuffer} starting at {@code offset}.
     * Returns the updated offset ({@code offset + 4}, or {@code offset} if inactive).
     */
    public int fillBufferBarriers(
            VkBufferMemoryBarrier2KHR.Buffer barriers,
            int offset,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        if (!isActive() || this.keysBuffer == null || this.accumBuffer == null
                || this.resolvedBuffer == null || this.dirtyBitsBuffer == null) {
            return offset;
        }
        fillBufferBarrier(barriers.get(offset), this.keysBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(offset + 1), this.accumBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(offset + 2), this.resolvedBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(offset + 3), this.dirtyBitsBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        return offset + 4;
    }

    public int getFrameCounter() {
        return this.frameCounter;
    }

    public void recordResolveToReadBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (!isActive() || cmd == null) {
            return;
        }
        recordBufferBarriers(stack, cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
    }

    private void recordBufferBarriers(
            MemoryStack stack,
            VkCommandBuffer cmd,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        if (this.keysBuffer == null || this.accumBuffer == null
                || this.resolvedBuffer == null || this.dirtyBitsBuffer == null) {
            return;
        }
        VkBufferMemoryBarrier2KHR.Buffer barriers = VkBufferMemoryBarrier2KHR.calloc(4, stack);
        fillBufferBarrier(barriers.get(0), this.keysBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(1), this.accumBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(2), this.resolvedBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        fillBufferBarrier(barriers.get(3), this.dirtyBitsBuffer.getId(), srcStage, srcAccess, dstStage, dstAccess);
        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    private static void fillBufferBarrier(
            VkBufferMemoryBarrier2 barrier,
            long bufferId,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        barrier.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(dstStage)
                .dstAccessMask(dstAccess)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(bufferId)
                .offset(0L)
                .size(VK_WHOLE_SIZE);
    }

    public boolean isActive() {
        return this.active && HybridConfig.isRtSharcActive();
    }

    public StorageBuffer getKeysBufferForRead() {
        return (isActive() && this.keysBuffer != null) ? this.keysBuffer : SharedDummyResources.getZeroBuffer();
    }

    public StorageBuffer getResolvedBufferForRead() {
        return (isActive() && this.resolvedBuffer != null) ? this.resolvedBuffer : SharedDummyResources.getZeroBuffer();
    }

    public void cleanUp() {
        freeActiveResources();
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        this.framesNum = 0;
    }

    private static VulkanImage resolveBlockAtlas(VulkanImage fallback) {
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.getTextureManager() != null) {
            AbstractTexture atlasTex = mc.getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS);
            if (atlasTex != null && atlasTex.getTextureView() != null
                    && atlasTex.getTextureView().texture() instanceof VkGpuTexture gpuTex) {
                VulkanImage img = gpuTex.getVulkanImage();
                if (img != null) {
                    return img;
                }
            }
        }
        return fallback;
    }
}
