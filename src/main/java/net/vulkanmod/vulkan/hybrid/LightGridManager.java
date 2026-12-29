package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;

import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Gathers active {@code EmissiveBlock}s around the camera into {@code EmissiveLights}
 * and builds the toroidal {@code 64x32x64} (2x2x2-block cell) {@code LightGrid} SSBO via
 * {@code light_grid_build.comp}.
 *
 * <p>In parallel it fills a per-frame host-mapped {@code EmissiveFogBuf} holding
 * {@code vec4(strength, radius, 0, 0)} per light index (from each emissive block's fog
 * profile) for {@code block_fog_volume_update.comp}. Surface lighting/GI keep reading the
 * unmodified {@code EmissiveLightsBuf}.</p>
 */
public class LightGridManager {

    private static final int GRID_XZ = HybridConfig.LIGHT_GRID_XZ;
    private static final int GRID_Y = HybridConfig.LIGHT_GRID_Y;
    private static final int CELL_SIZE = HybridConfig.LIGHT_GRID_CELL_SIZE;
    private static final int ORIGIN_SNAP_CELLS = 8; // 16-block snap -> 8x fewer rebuilds while walking
    private static final int ORIGIN_SNAP_BLOCKS = CELL_SIZE * ORIGIN_SNAP_CELLS;
    private static final int ORIGIN_SNAP_CELLS_Y = 4; // 8-block vertical snap matching +/-8 block Y hysteresis
    private static final int ORIGIN_SNAP_BLOCKS_Y = CELL_SIZE * ORIGIN_SNAP_CELLS_Y;
    private static final int ORIGIN_HYSTERESIS_XZ_BLOCKS = 16;
    private static final int ORIGIN_HYSTERESIS_Y_BLOCKS = 8;
    private static final float MAX_EMISSIVE_RADIUS = 32.0f;
    private static final int LIGHT_GATHER_BORDER_BLOCKS = 32;
    private static final int CELL_INTS = HybridConfig.LIGHT_GRID_CELL_INTS;
    private static final int MAX_LIGHTS = HybridConfig.MAX_EMISSIVE_LIGHTS;

    private static final float[] SRGB_TO_LINEAR_LUT = new float[256];
    static {
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            SRGB_TO_LINEAR_LUT[i] = (float) (c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4));
        }
    }

    // 64 bytes (16 uint32/float words) per EmissiveLight (std430 EmissiveLightPatch):
    //   [0..3]  vec4 posAndRadius     (xyz = grid-rel exact patch center, w = radius)
    //   [4..7]  vec4 colorAndPower    (rgb = linear exitance * color, w = calibrated effective power)
    //   [8..11] vec4 normalAndArea    (xyz = unit outward normal or 0 for omni, w = emitting area A [m^2])
    //   [12..15] uvec4 tangentExtFlags (x = packHalf2x16(tx, ty), y = packHalf2x16(tz, hx),
    //                                   z = packHalf2x16(hy, fogStrength), w = flags | (fogRadiusQ88 << 16))
    private static final int LIGHT_STRUCT_WORDS = 16;
    private static final int LIGHT_STRUCT_BYTES = LIGHT_STRUCT_WORDS * Integer.BYTES;
    // 16 bytes per EmissiveFog entry: vec4(fogStrength, fogRadius, 0, 0)
    private static final int FOG_STRUCT_BYTES = 4 * Float.BYTES;
    public static final float DEFAULT_BLOCK_LIGHT_TINT_R = 1.0f;
    public static final float DEFAULT_BLOCK_LIGHT_TINT_G = 0.78f;
    public static final float DEFAULT_BLOCK_LIGHT_TINT_B = 0.52f;
    private static final float BLOCK_LIGHT_TINT_MAX_DIST_SQ = 16.0f * 16.0f;

    private StorageBuffer lightGridBuffer;
    private StorageBuffer[] paramsBuffers;
    private StorageBuffer[] emissiveLightBuffers;
    private StorageBuffer[] emissiveFogBuffers;
    private Buffer[] emissiveLightStagingBuffers;
    private Buffer[] emissiveFogStagingBuffers;
    private IntBuffer[] emissiveLightStagingViews;
    private FloatBuffer[] emissiveFogStagingViews;

    private ComputePipeline buildPipeline;
    private StorageBufferDescriptor paramsDesc;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor gridDesc;

    private int gridOriginCellX;
    private int gridOriginCellY;
    private int gridOriginCellZ;
    private int activeLightCount = 0;
    private final int[] cachedLightData = new int[MAX_LIGHTS * LIGHT_STRUCT_WORDS];
    // 16 bytes per light: vec4(fogStrength, fogRadius, 0, 0) parallel to emissiveLightBuffers.
    private final float[] cachedFogData = new float[MAX_LIGHTS * 4];
    private long[] frameLightSig = new long[0];
    private boolean[] dirty = new boolean[0];

    private final ArrayList<RenderSection> activeEmissiveSections = new ArrayList<>(128);
    private double[] activeEmissiveDistSq = new double[256];
    private int lastOriginCellX = Integer.MIN_VALUE;
    private int lastOriginCellY = Integer.MIN_VALUE;
    private int lastOriginCellZ = Integer.MIN_VALUE;
    private long lastEmissiveChangeGen = -1L;
    private long lastSignature = Long.MIN_VALUE;
    private int lastUploadedLightCount = -1;
    private boolean builtOnce = false;
    private boolean clearedOnce = false;

    public void init(int framesNum) {
        long gridBytes = (long) HybridConfig.LIGHT_GRID_CELL_COUNT * CELL_INTS * Integer.BYTES;
        this.lightGridBuffer = new StorageBuffer("Hybrid LightGrid", gridBytes, MemoryTypes.GPU_MEM);

        this.paramsDesc = new StorageBufferDescriptor(0, "LightGridParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.lightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.buildPipeline = ComputePipeline.builder("light_grid_build")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/light_grid_build.comp")
                .addStorageBuffer(this.paramsDesc)
                .addStorageBuffer(this.lightsDesc)
                .addStorageBuffer(this.gridDesc)
                .build();

        allocatePerFrameBuffers(framesNum);
    }

    private void allocatePerFrameBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        this.emissiveLightBuffers = new StorageBuffer[framesNum];
        this.emissiveFogBuffers = new StorageBuffer[framesNum];
        this.emissiveLightStagingBuffers = new Buffer[framesNum];
        this.emissiveFogStagingBuffers = new Buffer[framesNum];
        this.emissiveLightStagingViews = new IntBuffer[framesNum];
        this.emissiveFogStagingViews = new FloatBuffer[framesNum];
        this.frameLightSig = new long[framesNum];
        this.dirty = new boolean[framesNum];
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        Arrays.fill(this.dirty, true);
        long lightsBytes = (long) MAX_LIGHTS * LIGHT_STRUCT_BYTES;
        long fogBytes = (long) MAX_LIGHTS * FOG_STRUCT_BYTES;
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid LightGridParams_" + i, 4L * Integer.BYTES, MemoryTypes.HOST_MEM);
            this.emissiveLightBuffers[i] = new StorageBuffer(
                    "Hybrid EmissiveLights_" + i, lightsBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
            this.emissiveFogBuffers[i] = new StorageBuffer(
                    "Hybrid EmissiveFog_" + i, fogBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
            Buffer lightStaging = new Buffer(
                    "Hybrid EmissiveLightsStaging_" + i, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            lightStaging.createBuffer(lightsBytes);
            this.emissiveLightStagingBuffers[i] = lightStaging;
            this.emissiveLightStagingViews[i] = lightStaging.getDataPtr() != 0L
                    ? MemoryUtil.memIntBuffer(lightStaging.getDataPtr(), MAX_LIGHTS * LIGHT_STRUCT_WORDS)
                    : null;
            Buffer fogStaging = new Buffer(
                    "Hybrid EmissiveFogStaging_" + i, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            fogStaging.createBuffer(fogBytes);
            this.emissiveFogStagingBuffers[i] = fogStaging;
            this.emissiveFogStagingViews[i] = fogStaging.getDataPtr() != 0L
                    ? MemoryUtil.memFloatBuffer(fogStaging.getDataPtr(), MAX_LIGHTS * 4)
                    : null;
        }
    }

    public void recreateForFrames(int newFramesNum) {
        freePerFrameBuffers();
        allocatePerFrameBuffers(newFramesNum);
        this.builtOnce = false;
        this.lastUploadedLightCount = -1;
    }

    public void resetTracking() {
        this.builtOnce = false;
        this.clearedOnce = false;
        this.lastOriginCellX = Integer.MIN_VALUE;
        this.lastOriginCellY = Integer.MIN_VALUE;
        this.lastOriginCellZ = Integer.MIN_VALUE;
        this.lastEmissiveChangeGen = -1L;
        this.lastSignature = Long.MIN_VALUE;
        this.lastUploadedLightCount = -1;
        this.activeLightCount = 0;
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        Arrays.fill(this.dirty, true);
        this.activeEmissiveSections.clear();
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        if (this.lightGridBuffer == null || level == null) {
            return;
        }

        if (!this.clearedOnce) {
            // Synchronize any prior frame compute/fragment reads (e.g. after teleport/dimension change)
            // before clearing lightGridBuffer with vkCmdFillBuffer.
            // PA-03: include VERTEX_SHADER (rain_streak.vsh reads LightGridBuf) in the WAR scope.
            recordLightGridBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
            vkCmdFillBuffer(cmd, this.lightGridBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
            recordLightGridBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR
            );
            this.clearedOnce = true;
        }

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);

        int originCellX;
        int originCellY;
        int originCellZ;
        if (this.lastOriginCellX != Integer.MIN_VALUE) {
            int centerX = this.gridOriginCellX * CELL_SIZE + 64;
            int centerY = this.gridOriginCellY * CELL_SIZE + 32;
            int centerZ = this.gridOriginCellZ * CELL_SIZE + 64;
            originCellX = (Math.abs(camBlockX - centerX) <= ORIGIN_HYSTERESIS_XZ_BLOCKS)
                    ? this.gridOriginCellX
                    : Math.floorDiv(camBlockX - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
            originCellY = (Math.abs(camBlockY - centerY) <= ORIGIN_HYSTERESIS_Y_BLOCKS)
                    ? this.gridOriginCellY
                    : Math.floorDiv(camBlockY - 32 + (ORIGIN_SNAP_BLOCKS_Y >> 1), ORIGIN_SNAP_BLOCKS_Y) * ORIGIN_SNAP_CELLS_Y;
            originCellZ = (Math.abs(camBlockZ - centerZ) <= ORIGIN_HYSTERESIS_XZ_BLOCKS)
                    ? this.gridOriginCellZ
                    : Math.floorDiv(camBlockZ - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        } else {
            originCellX = Math.floorDiv(camBlockX - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
            originCellY = Math.floorDiv(camBlockY - 32 + (ORIGIN_SNAP_BLOCKS_Y >> 1), ORIGIN_SNAP_BLOCKS_Y) * ORIGIN_SNAP_CELLS_Y;
            originCellZ = Math.floorDiv(camBlockZ - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        }

        long curEmissiveChangeGen = VoxelSectionData.getEmissiveChangeGeneration();
        boolean originMoved = this.lastOriginCellX != originCellX
                || this.lastOriginCellY != originCellY
                || this.lastOriginCellZ != originCellZ;
        if (this.clearedOnce && this.builtOnce && !originMoved && this.lastEmissiveChangeGen == curEmissiveChangeGen) {
            syncPerFrameLightsBuffer(cmd, frameIndex);
            return;
        }

        int originBlockX = originCellX * CELL_SIZE;
        int originBlockY = originCellY * CELL_SIZE;
        int originBlockZ = originCellZ * CELL_SIZE;

        // Include +/-32 block border around the 128x64x128 LightGrid so distant bright emitters (radius up to 32m) reach edge cells.
        int minSecX = Math.floorDiv(originBlockX - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecX = Math.floorDiv(originBlockX + 128 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);
        int minSecY = Math.floorDiv(originBlockY - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecY = Math.floorDiv(originBlockY + 64 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);
        int minSecZ = Math.floorDiv(originBlockZ - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecZ = Math.floorDiv(originBlockZ + 128 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);

        int camSecX = camBlockX >> 4;
        int camSecZ = camBlockZ >> 4;
        int levelMinSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;
        int clampedMinSecX = Math.max(minSecX, camSecX - gridHalfWidth);
        int clampedMaxSecX = Math.min(maxSecX, camSecX + gridHalfWidth);
        int clampedMinSecZ = Math.max(minSecZ, camSecZ - gridHalfWidth);
        int clampedMaxSecZ = Math.min(maxSecZ, camSecZ + gridHalfWidth);
        int clampedMinSecY = Math.max(minSecY, levelMinSecY);
        int clampedMaxSecY = Math.min(maxSecY, levelMinSecY + sectionGrid.getGridHeight() - 1);

        long sig = 1469598103934665603L;
        sig = (sig ^ originCellX) * 1099511628211L;
        sig = (sig ^ originCellY) * 1099511628211L;
        sig = (sig ^ originCellZ) * 1099511628211L;

        this.activeEmissiveSections.clear();
        for (int sy = clampedMinSecY; sy <= clampedMaxSecY; sy++) {
            int localSy = sy - levelMinSecY;
            int expectedY = sy << 4;
            for (int sz = clampedMinSecZ; sz <= clampedMaxSecZ; sz++) {
                int expectedZ = sz << 4;
                for (int sx = clampedMinSecX; sx <= clampedMaxSecX; sx++) {
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, localSy, sz);
                    if (section == null || section.xOffset != (sx << 4) || section.yOffset != expectedY || section.zOffset != expectedZ) {
                        continue;
                    }
                    VoxelSectionData vox = section.getVoxelSectionData();
                    if (vox != null && (vox.hasPatches() || vox.emissiveCount() > 0)) {
                        this.activeEmissiveSections.add(section);
                        long packedCoord = ((long) (sx & 0xFFFFF) << 40) | ((long) (sy & 0xFFFFF) << 20) | (sz & 0xFFFFF);
                        sig = (sig ^ packedCoord) * 1099511628211L;
                        sig = (sig ^ vox.revision) * 1099511628211L;
                    }
                }
            }
        }

        this.lastOriginCellX = originCellX;
        this.lastOriginCellY = originCellY;
        this.lastOriginCellZ = originCellZ;
        this.lastEmissiveChangeGen = curEmissiveChangeGen;

        if (this.builtOnce && sig == this.lastSignature) {
            this.activeEmissiveSections.clear();
            syncPerFrameLightsBuffer(cmd, frameIndex);
            return;
        }

        this.gridOriginCellX = originCellX;
        this.gridOriginCellY = originCellY;
        this.gridOriginCellZ = originCellZ;
        this.lastSignature = sig;
        this.builtOnce = true;

        // Sort emissive sections nearest-first so nearby torches/glowstone/fire/portals always win over distant lava oceans.
        sortActiveEmissiveSections(camX, camY, camZ);

        int count = gatherEmissiveLights(originBlockX, originBlockY, originBlockZ);
        this.activeEmissiveSections.clear();
        this.activeLightCount = count;

        // Empty-world fast path: lightGridBuffer is already all zeros, so skip staging upload,
        // barriers, and light_grid_build.comp dispatch while keeping CPU gridOriginCellX/Y/Z current.
        if (count == 0 && this.lastUploadedLightCount == 0 && this.clearedOnce) {
            return;
        }

        Arrays.fill(this.dirty, true);
        syncPerFrameLightsBuffer(cmd, frameIndex);
        StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];

        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        long paramsPtr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(paramsPtr, originCellX);
        MemoryUtil.memPutInt(paramsPtr + 4L, originCellY);
        MemoryUtil.memPutInt(paramsPtr + 8L, originCellZ);
        MemoryUtil.memPutInt(paramsPtr + 12L, count);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);
        Renderer.pushDebugSection("Hybrid_LightGrid");

        this.paramsDesc.setBuffer(paramsBuf);
        this.lightsDesc.setBuffer(lightsBuf);
        this.gridDesc.setBuffer(this.lightGridBuffer);

        recordLightGridBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );

        this.buildPipeline.dispatch(cmd, frameIndex, GRID_XZ / 4, GRID_Y / 4, GRID_XZ / 4);

        recordLightGridBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);
        this.lastUploadedLightCount = count;
    }

    private void recordLightGridBarrier(VkCommandBuffer cmd, long srcStage, long srcAccess, long dstStage, long dstAccess) {
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
            barrier.sType$Default();
            barrier.srcStageMask(srcStage);
            barrier.srcAccessMask(srcAccess);
            barrier.dstStageMask(dstStage);
            barrier.dstAccessMask(dstAccess);
            barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.buffer(this.lightGridBuffer.getId());
            barrier.offset(0L);
            barrier.size(VK_WHOLE_SIZE);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pBufferMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }
    }

    private void syncPerFrameLightsBuffer(VkCommandBuffer cmd, int frameIndex) {
        if (this.emissiveLightBuffers == null || this.emissiveFogBuffers == null
                || this.emissiveLightStagingBuffers == null || this.emissiveFogStagingBuffers == null
                || frameIndex < 0
                || frameIndex >= this.emissiveLightBuffers.length
                || frameIndex >= this.emissiveFogBuffers.length) {
            return;
        }
        if (!this.dirty[frameIndex] && this.frameLightSig[frameIndex] == this.lastSignature) {
            return;
        }
        Buffer lightStaging = this.emissiveLightStagingBuffers[frameIndex];
        Buffer fogStaging = this.emissiveFogStagingBuffers[frameIndex];
        StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];
        StorageBuffer fogBuf = this.emissiveFogBuffers[frameIndex];

        long lightStagingPtr = lightStaging.getDataPtr();
        long fogStagingPtr = fogStaging.getDataPtr();
        int count = this.activeLightCount;
        if (count > 0) {
            IntBuffer lightView = this.emissiveLightStagingViews != null ? this.emissiveLightStagingViews[frameIndex] : null;
            if (lightView != null) {
                lightView.clear();
                lightView.put(this.cachedLightData, 0, count * LIGHT_STRUCT_WORDS);
            } else {
                int lightWords = count * LIGHT_STRUCT_WORDS;
                int[] lightSrc = this.cachedLightData;
                for (int i = 0; i < lightWords; i++) {
                    MemoryUtil.memPutInt(lightStagingPtr + ((long) i << 2), lightSrc[i]);
                }
            }
            FloatBuffer fogView = this.emissiveFogStagingViews != null ? this.emissiveFogStagingViews[frameIndex] : null;
            if (fogView != null) {
                fogView.clear();
                fogView.put(this.cachedFogData, 0, count * 4);
            } else {
                int fogFloats = count * 4;
                float[] fogSrc = this.cachedFogData;
                for (int i = 0; i < fogFloats; i++) {
                    MemoryUtil.memPutFloat(fogStagingPtr + ((long) i << 2), fogSrc[i]);
                }
            }
        } else {
            MemoryUtil.memSet(lightStagingPtr, 0, LIGHT_STRUCT_BYTES);
            MemoryUtil.memSet(fogStagingPtr, 0, FOG_STRUCT_BYTES);
        }

        long copyCount = Math.max(count, 1);
        long lightCopyBytes = copyCount * LIGHT_STRUCT_BYTES;
        long fogCopyBytes = copyCount * FOG_STRUCT_BYTES;

        try (MemoryStack stack = stackPush()) {
            VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
            copyRegion.srcOffset(0L).dstOffset(0L).size(lightCopyBytes);
            vkCmdCopyBuffer(cmd, lightStaging.getId(), lightsBuf.getId(), copyRegion);

            copyRegion.size(fogCopyBytes);
            vkCmdCopyBuffer(cmd, fogStaging.getId(), fogBuf.getId(), copyRegion);

            long dstStages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                    | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR;
            VkBufferMemoryBarrier2.Buffer barriers = VkBufferMemoryBarrier2.calloc(2, stack);
            barriers.get(0)
                    .sType$Default()
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(dstStages)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(lightsBuf.getId())
                    .offset(0L)
                    .size(lightCopyBytes);
            barriers.get(1)
                    .sType$Default()
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(dstStages)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(fogBuf.getId())
                    .offset(0L)
                    .size(fogCopyBytes);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pBufferMemoryBarriers(barriers);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }

        this.dirty[frameIndex] = false;
        this.frameLightSig[frameIndex] = this.lastSignature;
    }

    private void sortActiveEmissiveSections(double camX, double camY, double camZ) {
        int n = this.activeEmissiveSections.size();
        if (n <= 1) {
            return;
        }
        if (this.activeEmissiveDistSq.length < n) {
            this.activeEmissiveDistSq = new double[Math.max(n, this.activeEmissiveDistSq.length * 2)];
        }
        double[] dists = this.activeEmissiveDistSq;
        ArrayList<RenderSection> sections = this.activeEmissiveSections;
        for (int i = 0; i < n; i++) {
            RenderSection section = sections.get(i);
            double dx = (section.xOffset + 8.0) - camX;
            double dy = (section.yOffset + 8.0) - camY;
            double dz = (section.zOffset + 8.0) - camZ;
            dists[i] = dx * dx + dy * dy + dz * dz;
        }
        // In-place O(N log N) heapsort (strictly zero heap allocations, deterministic worst-case).
        for (int i = (n >>> 1) - 1; i >= 0; i--) {
            siftDown(dists, sections, i, n);
        }
        for (int end = n - 1; end > 0; end--) {
            double maxDist = dists[0];
            RenderSection maxSec = sections.get(0);
            dists[0] = dists[end];
            sections.set(0, sections.get(end));
            dists[end] = maxDist;
            sections.set(end, maxSec);
            siftDown(dists, sections, 0, end);
        }
    }

    private static void siftDown(double[] dists, ArrayList<RenderSection> sections, int start, int end) {
        int root = start;
        double rootDist = dists[root];
        RenderSection rootSec = sections.get(root);
        while (true) {
            int child = (root << 1) + 1;
            if (child >= end) {
                break;
            }
            int right = child + 1;
            if (right < end && dists[right] > dists[child]) {
                child = right;
            }
            if (dists[child] <= rootDist) {
                break;
            }
            dists[root] = dists[child];
            sections.set(root, sections.get(child));
            root = child;
        }
        dists[root] = rootDist;
        sections.set(root, rootSec);
    }

    private static int packHalf2x16(float lo, float hi) {
        return (Float.floatToFloat16(lo) & 0xFFFF) | ((Float.floatToFloat16(hi) & 0xFFFF) << 16);
    }

    /** Matches {@code evalEmissiveLightRadius(power)} in {@code light_common.glsl}. */
    static float evalEmissiveLightRadius(float power) {
        float safePower = Math.max(power, 0.0f);
        return Math.min(MAX_EMISSIVE_RADIUS, 1.0f + 7.0f * (float) Math.sqrt(safePower));
    }

    /**
     * Calibrates area-weighted effective power ({@code colorAndPower.w}) from physical patch flux so
     * a small 2x2 px indicator LED or partial-crack low-em block (e.g., magma_block, em=3) has
     * proportionally smaller flux/power than a full 1 m^2 glowing panel while matching the existing
     * {@code 0.25} energy scale cleanly for standard high-emission blocks (em >= 8).
     */
    static float calibratePatchPower(int emission, float patchArea, float patchFlux, int flags) {
        float power;
        if ((flags & VoxelSectionData.PATCH_FLAG_OMNI_SMALL) != 0) {
            if (patchArea >= 0.90f) {
                // Full 5/6-face symmetric cube (floating glowstone/sea lantern/magma): radiant intensity = flux / (4*PI).
                power = patchFlux / (4.0f * (float) Math.PI);
            } else {
                // Compact small omni emitter (torch, candle, lantern, end rod, small bead, fallback lava).
                float effArea = (emission > 0) ? (patchFlux / ((float) Math.PI * emission)) : patchArea;
                float areaScale = Math.clamp((float) Math.sqrt(Math.max(effArea, 0.005f) / 0.20f), 0.25f, 1.0f);
                power = Math.max(emission, 0.25f) * areaScale;
            }
        } else if ((flags & VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED) != 0) {
            // Double-sided planar emitter: BlockRenderer stores flux = 2*PI*A*em -> per-side intensity = A*em.
            power = patchFlux / (2.0f * (float) Math.PI);
        } else {
            // Single-sided planar emitter: BlockRenderer stores flux = PI*A*em -> on-axis intensity = A*em.
            power = patchFlux / (float) Math.PI;
        }
        if (emission > 0 && emission < 8) {
            // Perceptual rolloff for low-emission blocks (em <= 7) while keeping em >= 8 untouched.
            power *= (0.15f + 0.85f * (emission / 8.0f));
        }
        return Math.clamp(power, 0.02f, 250.0f);
    }

    private void storePackedLight(
            int index,
            float relX, float relY, float relZ, float radius,
            float r, float g, float b, float power,
            float nx, float ny, float nz, float area,
            float tx, float ty, float tz, float hx, float hy,
            float fogStrength, float fogRadius, int flags
    ) {
        int baseIdx = index * LIGHT_STRUCT_WORDS;
        int[] dst = this.cachedLightData;
        dst[baseIdx]      = Float.floatToRawIntBits(relX);
        dst[baseIdx + 1]  = Float.floatToRawIntBits(relY);
        dst[baseIdx + 2]  = Float.floatToRawIntBits(relZ);
        dst[baseIdx + 3]  = Float.floatToRawIntBits(radius);
        dst[baseIdx + 4]  = Float.floatToRawIntBits(r);
        dst[baseIdx + 5]  = Float.floatToRawIntBits(g);
        dst[baseIdx + 6]  = Float.floatToRawIntBits(b);
        dst[baseIdx + 7]  = Float.floatToRawIntBits(power);
        dst[baseIdx + 8]  = Float.floatToRawIntBits(nx);
        dst[baseIdx + 9]  = Float.floatToRawIntBits(ny);
        dst[baseIdx + 10] = Float.floatToRawIntBits(nz);
        dst[baseIdx + 11] = Float.floatToRawIntBits(area);
        dst[baseIdx + 12] = packHalf2x16(tx, ty);
        dst[baseIdx + 13] = packHalf2x16(tz, hx);
        dst[baseIdx + 14] = packHalf2x16(hy, fogStrength);
        int fogRadiusQ88 = Math.clamp(Math.round(Math.max(fogRadius, 0.0f) * 256.0f), 0, 65535);
        dst[baseIdx + 15] = (flags & 0xFFFF) | (fogRadiusQ88 << 16);

        int fogBaseIdx = index * 4;
        this.cachedFogData[fogBaseIdx] = fogStrength;
        this.cachedFogData[fogBaseIdx + 1] = fogRadius;
        this.cachedFogData[fogBaseIdx + 2] = 0.0f;
        this.cachedFogData[fogBaseIdx + 3] = 0.0f;
    }

    private int gatherEmissiveLights(int originBlockX, int originBlockY, int originBlockZ) {
        int count = 0;
        for (int s = 0, n = this.activeEmissiveSections.size(); s < n && count < MAX_LIGHTS; s++) {
            RenderSection section = this.activeEmissiveSections.get(s);
            VoxelSectionData vox = section.getVoxelSectionData();
            if (vox == null) {
                continue;
            }

            if (vox.hasPatches()) {
                int patchCount = vox.patchCount();
                float secRelX = section.xOffset - originBlockX;
                float secRelY = section.yOffset - originBlockY;
                float secRelZ = section.zOffset - originBlockZ;
                for (int i = 0; i < patchCount && count < MAX_LIGHTS; i++) {
                    int emission = vox.patchEmission(i);
                    float flux = vox.patchFlux(i);
                    if (emission <= 0 && flux <= 0.0f) {
                        continue;
                    }
                    int flags = vox.patchFlags(i);
                    float area = Math.max(vox.patchArea(i), 1e-4f);
                    float power = calibratePatchPower(emission, area, flux, flags);
                    float radius = evalEmissiveLightRadius(power);

                    int rgb24 = vox.patchRgb24(i);
                    float r = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
                    float g = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
                    float b = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];

                    storePackedLight(
                            count,
                            secRelX + vox.patchLocalPosX(i),
                            secRelY + vox.patchLocalPosY(i),
                            secRelZ + vox.patchLocalPosZ(i),
                            radius,
                            r, g, b, power,
                            vox.patchNormalX(i), vox.patchNormalY(i), vox.patchNormalZ(i), area,
                            vox.patchTangentX(i), vox.patchTangentY(i), vox.patchTangentZ(i),
                            vox.patchHalfExtentX(i), vox.patchHalfExtentY(i),
                            vox.patchFogStrength(i), vox.patchFogRadius(i), flags
                    );
                    count++;
                }
                continue;
            }

            int emissiveCount = vox.emissiveCount();
            if (emissiveCount == 0) {
                continue;
            }
            int[] packed = vox.packedEmissives;
            for (int i = 0; i < emissiveCount && count < MAX_LIGHTS; i++) {
                int packedBase = i * 3;
                int meta = packed[packedBase];
                int rgb24 = packed[packedBase + 1];
                int fogParams = packed[packedBase + 2];

                int lx = meta & 0xF;
                int ly = (meta >> 4) & 0xF;
                int lz = (meta >> 8) & 0xF;
                int emission = (meta >> 12) & 0xF;
                if (emission <= 0) {
                    continue;
                }

                boolean hasSubOffset = (meta & (1 << 28)) != 0;
                float offX = hasSubOffset ? (((meta >> 16) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offY = hasSubOffset ? (((meta >> 20) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offZ = hasSubOffset ? (((meta >> 24) & 0xF) + 0.5f) / 16.0f : 0.5f;

                float relX = (section.xOffset + lx - originBlockX) + offX;
                float relY = (section.yOffset + ly - originBlockY) + offY;
                float relZ = (section.zOffset + lz - originBlockZ) + offZ;
                float power = (emission < 8)
                        ? (float) emission * (0.15f + 0.85f * (emission / 8.0f))
                        : (float) emission;
                float radius = evalEmissiveLightRadius(power);

                float r = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
                float g = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
                float b = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];

                storePackedLight(
                        count,
                        relX, relY, relZ, radius,
                        r, g, b, power,
                        0.0f, 0.0f, 0.0f, 1.0f,
                        1.0f, 0.0f, 0.0f, 0.25f, 0.25f,
                        VoxelSectionData.unpackFogStrength(fogParams),
                        VoxelSectionData.unpackFogRadius(fogParams),
                        VoxelSectionData.PATCH_FLAG_OMNI_SMALL
                );
                count++;
            }
        }
        return count;
    }

    private void freePerFrameBuffers() {
        if (this.paramsBuffers != null) {
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
        if (this.emissiveLightBuffers != null) {
            for (StorageBuffer buf : this.emissiveLightBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveLightBuffers = null;
        }
        if (this.emissiveFogBuffers != null) {
            for (StorageBuffer buf : this.emissiveFogBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveFogBuffers = null;
        }
        if (this.emissiveLightStagingBuffers != null) {
            for (Buffer buf : this.emissiveLightStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveLightStagingBuffers = null;
        }
        if (this.emissiveFogStagingBuffers != null) {
            for (Buffer buf : this.emissiveFogStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveFogStagingBuffers = null;
        }
        this.emissiveLightStagingViews = null;
        this.emissiveFogStagingViews = null;
    }

    public void cleanUp() {
        if (this.buildPipeline != null) {
            this.buildPipeline.cleanUp();
            this.buildPipeline = null;
        }
        freePerFrameBuffers();
        if (this.lightGridBuffer != null) {
            this.lightGridBuffer.scheduleFree();
            this.lightGridBuffer = null;
        }
        this.clearedOnce = false;
        this.lastUploadedLightCount = -1;
        this.activeEmissiveSections.clear();
    }

    public StorageBuffer getLightGridBuffer() {
        return this.lightGridBuffer;
    }

    public StorageBuffer getActiveEmissiveLightsBuffer(int frameIndex) {
        return this.emissiveLightBuffers != null ? this.emissiveLightBuffers[frameIndex] : null;
    }

    public StorageBuffer getActiveEmissiveFogBuffer(int frameIndex) {
        return this.emissiveFogBuffers != null ? this.emissiveFogBuffers[frameIndex] : null;
    }

    public int getActiveLightCount() {
        return this.activeLightCount;
    }

    public int getGridOriginCellX() {
        return this.gridOriginCellX;
    }

    public int getGridOriginCellY() {
        return this.gridOriginCellY;
    }

    public int getGridOriginCellZ() {
        return this.gridOriginCellZ;
    }

    public int getGridOriginBlockX() {
        return this.gridOriginCellX * CELL_SIZE;
    }

    public int getGridOriginBlockY() {
        return this.gridOriginCellY * CELL_SIZE;
    }

    public int getGridOriginBlockZ() {
        return this.gridOriginCellZ * CELL_SIZE;
    }

    /**
     * Zero-allocation environmental block-light tint sampler at an arbitrary world position
     * (F-20: per-entity / per-BE tint sampling instead of camera-only tint).
     */
    public void sampleNearestBlockLightTintAt(double worldX, double worldY, double worldZ, float[] outRgb) {
        sampleNearestBlockLightTint(worldX, worldY, worldZ, outRgb, null);
    }

    /**
     * Zero-allocation environmental block-light tint sampler for forward translucent entities
     * (e.g. Slimes, dropped items, particles, 1st-person hand).
     */
    public void sampleNearestBlockLightTint(double camX, double camY, double camZ, float[] outRgb) {
        sampleNearestBlockLightTint(camX, camY, camZ, outRgb, null);
    }

    /**
     * Zero-allocation environmental block-light tint + dominant camera-relative position sampler
     * for forward translucent entities (e.g. Slime subsurface scattering toward a nearby lantern).
     * Averages the 4 closest active placed lights within 16 m weighted by {@code power / (distSq + 1.0)},
     * peak-normalizing RGB chromaticity while writing dominant light cam-relative XYZ and effective
     * directional strength {@code [0, 1]} into {@code outPosCamRel4} (when non-null, length >= 4).
     * Falls back to neutral warm {@code (1.0, 0.78, 0.52)} and {@code outPosCamRel4[3] = 0.0} when
     * no placed lights are nearby.
     */
    public void sampleNearestBlockLightTint(
            double camX, double camY, double camZ,
            float[] outRgb,
            float[] outPosCamRel4
    ) {
        if (outRgb == null || outRgb.length < 3) {
            return;
        }
        if (this.activeLightCount <= 0 || !this.builtOnce) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (outPosCamRel4 != null && outPosCamRel4.length >= 4) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        float relCamX = (float) (camX - getGridOriginBlockX());
        float relCamY = (float) (camY - getGridOriginBlockY());
        float relCamZ = (float) (camZ - getGridOriginBlockZ());
        sampleNearestBlockLightTintFromPackedArray(
                this.cachedLightData, this.activeLightCount, relCamX, relCamY, relCamZ, outRgb, outPosCamRel4);
    }

    static void sampleNearestBlockLightTintFromPackedArray(
            int[] packedLightData,
            int lightCount,
            float posRelOriginX,
            float posRelOriginY,
            float posRelOriginZ,
            float[] outRgb,
            float[] outPosRel4
    ) {
        boolean writePos = (outPosRel4 != null && outPosRel4.length >= 4);
        if (packedLightData == null || lightCount <= 0) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }
        int limit = Math.min(lightCount, packedLightData.length / LIGHT_STRUCT_WORDS);

        // Track up to 4 closest lights within 16 m without any heap allocations.
        float d0 = Float.MAX_VALUE, d1 = Float.MAX_VALUE, d2 = Float.MAX_VALUE, d3 = Float.MAX_VALUE;
        int i0 = -1, i1 = -1, i2 = -1, i3 = -1;

        for (int i = 0; i < limit; i++) {
            int base = i * LIGHT_STRUCT_WORDS;
            float power = Float.intBitsToFloat(packedLightData[base + 7]);
            if (!(power > 0.0f)) {
                continue;
            }
            float dx = Float.intBitsToFloat(packedLightData[base]) - posRelOriginX;
            float dy = Float.intBitsToFloat(packedLightData[base + 1]) - posRelOriginY;
            float dz = Float.intBitsToFloat(packedLightData[base + 2]) - posRelOriginZ;
            float distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > BLOCK_LIGHT_TINT_MAX_DIST_SQ) {
                continue;
            }
            if (distSq < d0) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = d0; i1 = i0;
                d0 = distSq; i0 = i;
            } else if (distSq < d1) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = distSq; i1 = i;
            } else if (distSq < d2) {
                d3 = d2; i3 = i2;
                d2 = distSq; i2 = i;
            } else if (distSq < d3) {
                d3 = distSq; i3 = i;
            }
        }

        float sumR = 0.0f;
        float sumG = 0.0f;
        float sumB = 0.0f;
        float sumW = 0.0f;
        float sumPx = 0.0f;
        float sumPy = 0.0f;
        float sumPz = 0.0f;
        float sumWPos = 0.0f;

        if (i0 >= 0) {
            int b = i0 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d0 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i1 >= 0) {
            int b = i1 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d1 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i2 >= 0) {
            int b = i2 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d2 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i3 >= 0) {
            int b = i3 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d3 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }

        if (sumW <= 1e-6f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }

        float r = Math.max(0.0f, sumR / sumW);
        float g = Math.max(0.0f, sumG / sumW);
        float b = Math.max(0.0f, sumB / sumW);
        float peak = Math.max(r, Math.max(g, b));
        if (peak <= 1e-5f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }
        float invPeak = 1.0f / peak;
        outRgb[0] = r * invPeak;
        outRgb[1] = g * invPeak;
        outRgb[2] = b * invPeak;
        if (writePos) {
            if (sumWPos > 1e-8f) {
                float invWPos = 1.0f / sumWPos;
                outPosRel4[0] = sumPx * invWPos;
                outPosRel4[1] = sumPy * invWPos;
                outPosRel4[2] = sumPz * invWPos;
                outPosRel4[3] = Math.clamp(1.0f - (float) Math.sqrt(d0) / 16.0f, 0.0f, 1.0f);
            } else {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
        }
    }

    static void sampleNearestBlockLightTintFromArray(
            float[] lightData,
            int lightCount,
            float camRelOriginX,
            float camRelOriginY,
            float camRelOriginZ,
            float[] outRgb
    ) {
        sampleNearestBlockLightTintFromArray(
                lightData, lightCount, camRelOriginX, camRelOriginY, camRelOriginZ, outRgb, null);
    }

    static void sampleNearestBlockLightTintFromArray(
            float[] lightData,
            int lightCount,
            float camRelOriginX,
            float camRelOriginY,
            float camRelOriginZ,
            float[] outRgb,
            float[] outPosCamRel4
    ) {
        boolean writePos = (outPosCamRel4 != null && outPosCamRel4.length >= 4);
        if (lightData == null || lightCount <= 0) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        int limit = Math.min(lightCount, lightData.length / 8);

        // Track up to 4 closest lights within 16 m without any heap allocations.
        float d0 = Float.MAX_VALUE, d1 = Float.MAX_VALUE, d2 = Float.MAX_VALUE, d3 = Float.MAX_VALUE;
        int i0 = -1, i1 = -1, i2 = -1, i3 = -1;

        for (int i = 0; i < limit; i++) {
            int base = i * 8;
            float emission = lightData[base + 7];
            if (!(emission > 0.0f)) {
                continue;
            }
            float dx = lightData[base] - camRelOriginX;
            float dy = lightData[base + 1] - camRelOriginY;
            float dz = lightData[base + 2] - camRelOriginZ;
            float distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > BLOCK_LIGHT_TINT_MAX_DIST_SQ) {
                continue;
            }
            if (distSq < d0) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = d0; i1 = i0;
                d0 = distSq; i0 = i;
            } else if (distSq < d1) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = distSq; i1 = i;
            } else if (distSq < d2) {
                d3 = d2; i3 = i2;
                d2 = distSq; i2 = i;
            } else if (distSq < d3) {
                d3 = distSq; i3 = i;
            }
        }

        float sumR = 0.0f;
        float sumG = 0.0f;
        float sumB = 0.0f;
        float sumW = 0.0f;
        float sumPx = 0.0f;
        float sumPy = 0.0f;
        float sumPz = 0.0f;
        float sumWPos = 0.0f;

        if (i0 >= 0) {
            int b = i0 * 8;
            float w = lightData[b + 7] / (d0 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i1 >= 0) {
            int b = i1 * 8;
            float w = lightData[b + 7] / (d1 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i2 >= 0) {
            int b = i2 * 8;
            float w = lightData[b + 7] / (d2 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i3 >= 0) {
            int b = i3 * 8;
            float w = lightData[b + 7] / (d3 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }

        if (sumW <= 1e-6f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }

        float r = Math.max(0.0f, sumR / sumW);
        float g = Math.max(0.0f, sumG / sumW);
        float b = Math.max(0.0f, sumB / sumW);
        float peak = Math.max(r, Math.max(g, b));
        if (peak <= 1e-5f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        float invPeak = 1.0f / peak;
        outRgb[0] = r * invPeak;
        outRgb[1] = g * invPeak;
        outRgb[2] = b * invPeak;
        if (writePos) {
            if (sumWPos > 1e-8f) {
                float invWPos = 1.0f / sumWPos;
                outPosCamRel4[0] = sumPx * invWPos;
                outPosCamRel4[1] = sumPy * invWPos;
                outPosCamRel4[2] = sumPz * invWPos;
                outPosCamRel4[3] = Math.clamp(1.0f - (float) Math.sqrt(d0) / 16.0f, 0.0f, 1.0f);
            } else {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
        }
    }
}
