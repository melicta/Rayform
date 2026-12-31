package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.material.FluidState;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.RenderRegion;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.nio.IntBuffer;
import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Manages the GPU 128x128x128 toroidal 3D voxel volumes ({@code voxel_occupancy},
 * {@code voxel_albedo_emit}) and 32x32x32 4x4x4-brick {@code voxel_supermask} via incremental
 * section uploads and {@code voxel_supermask.comp} rebuilds.
 */
public class VoxelWorldManager {

    private static final int VOLUME_DIM = HybridConfig.VOXEL_VOLUME_DIM;
    private static final int SUPERMASK_DIM = HybridConfig.VOXEL_SUPERMASK_DIM;
    private static final int WINDOW_SECTIONS = HybridConfig.VOXEL_WINDOW_SECTIONS;
    private static final int TOTAL_SLOTS = WINDOW_SECTIONS * WINDOW_SECTIONS * WINDOW_SECTIONS;

    private static final int MAX_BATCH_SECTIONS = 128;
    private static final int MAX_DATA_UPLOADS_PER_FRAME = 16;
    private static final int MAX_DATA_UPLOADS_FAST_MOTION = 16;
    private static final int MAX_DATA_UPLOADS_ORIGIN_MOVED = 8;
    private static final int ORIGIN_MOVE_COOLDOWN_FRAMES = 2; // 8 uploads/frame x 3 frames = 24 spread cleanly
    private static final int MAX_LAZY_EXTRACTS_PER_FRAME = 4;
    private static final long MAX_LAZY_EXTRACT_CPU_BUDGET_NS = 500_000L; // 0.5 ms CPU deadline
    private static final int EVICT_SCAN_BUDGET_PER_FRAME = 1024;
    private static final int MAX_PAYLOAD_UPLOADS = Math.max(
            MAX_DATA_UPLOADS_ORIGIN_MOVED,
            Math.max(MAX_DATA_UPLOADS_PER_FRAME, MAX_DATA_UPLOADS_FAST_MOTION)
    );
    private static final double FAST_MOTION_STEP_SQ = 0.04; // > 0.2 blocks/frame (~12+ b/s @ 60 FPS)
    private static final int ORIGIN_HYSTERESIS_BLOCKS = 16;
    private static final long REVISION_UNCOMPILED = -1L;
    private static final long REVISION_OUT_OF_WORLD = 0L;

    // 128x128 vertical solid-ceiling occupancy bitfield (4x32 = 128 Y bits/column = 256 KiB).
    // Matches volumetric_composite.comp solid vtype mask 0x132u (vtypes 1, 4, 5, 8).
    private static final int SKY_COLUMN_WORDS_PER_COL = 4;
    private static final int SKY_COLUMN_BAND_COUNT = WINDOW_SECTIONS;
    private static final int SKY_COLUMN_INTS_PER_BAND = 16 * VOLUME_DIM * SKY_COLUMN_WORDS_PER_COL;
    private static final int SKY_COLUMN_INTS = VOLUME_DIM * VOLUME_DIM * SKY_COLUMN_WORDS_PER_COL;
    private static final long SKY_COLUMN_BYTES = (long) SKY_COLUMN_INTS * Integer.BYTES;
    private static final int SOLID_CEILING_VTYPE_MASK = 0x132;

    public static final int FLAG_CAM_AIR_SKY_OPEN = 0x200;
    public static final int FLAG_CAM_OVERBURDEN_GE6 = 0x400;

    private VulkanImage voxelOccupancy;
    private VulkanImage voxelAlbedoEmit;
    private VulkanImage voxelSupermask;
    private StorageBuffer skyColumnGpuBuffer;

    private ComputePipeline uploadPipeline;
    private ComputePipeline supermaskPipeline;

    private StorageBufferDescriptor uploadHeaderDesc;
    private StorageBufferDescriptor uploadPayloadDesc;
    private ImageDescriptor uploadOccDesc;
    private ImageDescriptor uploadAlbedoDesc;
    private StorageBufferDescriptor supermaskHeaderDesc;
    private ImageDescriptor supermaskOccDesc;
    private ImageDescriptor supermaskOutDesc;

    private StorageBuffer[] uploadHeaderBuffers;
    private StorageBuffer[] uploadPayloadBuffers;
    private IntBuffer[] uploadPayloadViews;
    private StorageBuffer[] skyColumnStagingBuffers;
    private IntBuffer[] skyColumnStagingViews;
    private final int[] cpuSkyColumnMask = new int[SKY_COLUMN_INTS];

    private final int[] slotWorldSecX = new int[TOTAL_SLOTS];
    private final int[] slotWorldSecY = new int[TOTAL_SLOTS];
    private final int[] slotWorldSecZ = new int[TOTAL_SLOTS];
    private final long[] slotRevision = new long[TOTAL_SLOTS];
    private final int[] sortedSlotOffsets = new int[TOTAL_SLOTS];
    private final int[] sortedSlotDistSq = new int[TOTAL_SLOTS];

    private final VulkanImage[] uploadWriteBatch = new VulkanImage[2];
    private final VulkanImage[] supermaskReadBatch = new VulkanImage[1];
    private final VulkanImage[] supermaskWriteBatch = new VulkanImage[1];
    private final VulkanImage[] postSupermaskReadBatch = new VulkanImage[2];

    private int originSecX;
    private int originSecY;
    private int originSecZ;
    private int prevOriginSecX;
    private int prevOriginSecY;
    private int prevOriginSecZ;
    private boolean hasPrevOrigin = false;
    private boolean initializedLayouts = false;
    private boolean pendingVolumeClear = true;
    private long lastCheckedVoxelGen = Long.MIN_VALUE;
    private boolean hadDeferredWork = true;
    private SectionGrid lastSectionGrid = null;
    private int lastGridHalfWidth = -1;
    private int lastCamSecX = Integer.MIN_VALUE;
    private int lastCamSecZ = Integer.MIN_VALUE;
    private int lastSortCamSecX = Integer.MIN_VALUE;
    private int lastSortCamSecY = Integer.MIN_VALUE;
    private int lastSortCamSecZ = Integer.MIN_VALUE;
    private int lastSortOriginSecX = Integer.MIN_VALUE;
    private int lastSortOriginSecY = Integer.MIN_VALUE;
    private int lastSortOriginSecZ = Integer.MIN_VALUE;
    private double lastCamX = 0.0;
    private double lastCamY = 0.0;
    private double lastCamZ = 0.0;
    private boolean hasLastCamPos = false;
    private int dirtySkyBandMask = 0;
    private final int[] skyCopyRunStartBand = new int[4];
    private final int[] skyCopyRunEndBand = new int[4];
    private int lastBatchCount = 0;
    private int lastDataUploads = 0;
    private int originMoveCooldownFrames = 0;
    private int evictCursor = 0;
    private int evictSweepRemaining = 0;
    private int lastEvictCamSecX = Integer.MIN_VALUE;
    private int lastEvictCamSecY = Integer.MIN_VALUE;
    private int lastEvictCamSecZ = Integer.MIN_VALUE;
    private long lastEvictVoxelGen = Long.MIN_VALUE;
    private SectionGrid lastEvictSectionGrid = null;
    private ClientLevel cachedLevelViewLevel = null;
    private RenderRegion cachedLevelView = null;
    private final int[] lazyVoxelExtra = new int[3];
    private final BlockPos.MutableBlockPos lazyBlockPos = new BlockPos.MutableBlockPos();

    public void init(int framesNum) {
        this.voxelOccupancy = VulkanImage.builder(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM)
                .setName("Hybrid VoxelOccupancy")
                .setFormat(VK_FORMAT_R32_UINT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.voxelAlbedoEmit = VulkanImage.builder(VOLUME_DIM, VOLUME_DIM, VOLUME_DIM)
                .setName("Hybrid VoxelAlbedoEmit")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.voxelSupermask = VulkanImage.builder(SUPERMASK_DIM, SUPERMASK_DIM, SUPERMASK_DIM)
                .setName("Hybrid VoxelSupermask")
                .setFormat(VK_FORMAT_R32_UINT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(false)
                .createVulkanImage();

        this.skyColumnGpuBuffer = new StorageBuffer(
                "Hybrid VoxelSkyColumns", SKY_COLUMN_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);

        this.uploadHeaderDesc = new StorageBufferDescriptor(0, "UploadBatchBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uploadPayloadDesc = new StorageBufferDescriptor(1, "UploadPayloadBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.uploadOccDesc = new ImageDescriptor(2, "uimage3D", "uVoxelOccupancy", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.uploadAlbedoDesc = new ImageDescriptor(3, "image3D", "uVoxelAlbedoEmit", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.uploadPipeline = ComputePipeline.builder("voxel_upload_section")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/voxel_upload_section.comp")
                .addStorageBuffer(this.uploadHeaderDesc)
                .addStorageBuffer(this.uploadPayloadDesc)
                .addImageDescriptor(this.uploadOccDesc)
                .addImageDescriptor(this.uploadAlbedoDesc)
                .build();

        this.supermaskHeaderDesc = new StorageBufferDescriptor(0, "UploadBatchBuffer", VK_SHADER_STAGE_COMPUTE_BIT);
        this.supermaskOccDesc = new ImageDescriptor(1, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.supermaskOutDesc = new ImageDescriptor(2, "uimage3D", "uVoxelSupermask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.supermaskPipeline = ComputePipeline.builder("voxel_supermask")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/voxel_supermask.comp")
                .addStorageBuffer(this.supermaskHeaderDesc)
                .addImageDescriptor(this.supermaskOccDesc)
                .addImageDescriptor(this.supermaskOutDesc)
                .build();

        int initIdx = 0;
        for (int dy = 0; dy < WINDOW_SECTIONS; dy++) {
            for (int dz = 0; dz < WINDOW_SECTIONS; dz++) {
                for (int dx = 0; dx < WINDOW_SECTIONS; dx++) {
                    this.sortedSlotOffsets[initIdx++] = dx | (dy << 4) | (dz << 8);
                }
            }
        }

        allocateStagingBuffers(framesNum);
        this.pendingVolumeClear = true;
        resetTracking();
    }

    private void allocateStagingBuffers(int framesNum) {
        long headerBytes = (long) MAX_BATCH_SECTIONS * 4L * Integer.BYTES;
        int payloadInts = MAX_PAYLOAD_UPLOADS * VoxelSectionData.VOXELS_PER_SECTION * 2;
        long payloadBytes = (long) payloadInts * Integer.BYTES;
        this.uploadHeaderBuffers = new StorageBuffer[framesNum];
        this.uploadPayloadBuffers = new StorageBuffer[framesNum];
        this.uploadPayloadViews = new IntBuffer[framesNum];
        this.skyColumnStagingBuffers = new StorageBuffer[framesNum];
        this.skyColumnStagingViews = new IntBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.uploadHeaderBuffers[i] = new StorageBuffer("Hybrid VoxelHeader_" + i, headerBytes, MemoryTypes.HOST_MEM);
            this.uploadPayloadBuffers[i] = new StorageBuffer("Hybrid VoxelPayload_" + i, payloadBytes, MemoryTypes.HOST_MEM);
            this.uploadPayloadViews[i] = MemoryUtil.memIntBuffer(this.uploadPayloadBuffers[i].getDataPtr(), payloadInts);
            this.skyColumnStagingBuffers[i] = new StorageBuffer(
                    "Hybrid VoxelSkyColStaging_" + i, SKY_COLUMN_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            this.skyColumnStagingViews[i] = MemoryUtil.memIntBuffer(this.skyColumnStagingBuffers[i].getDataPtr(), SKY_COLUMN_INTS);
        }
    }

    public void recreateForFrames(int newFramesNum) {
        freeStagingBuffers();
        allocateStagingBuffers(newFramesNum);
    }

    public void resetTracking() {
        Arrays.fill(this.slotRevision, Long.MIN_VALUE);
        Arrays.fill(this.slotWorldSecX, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecY, Integer.MIN_VALUE);
        Arrays.fill(this.slotWorldSecZ, Integer.MIN_VALUE);
        Arrays.fill(this.cpuSkyColumnMask, 0);
        this.hasPrevOrigin = false;
        this.pendingVolumeClear = true;
        this.lastCheckedVoxelGen = Long.MIN_VALUE;
        this.hadDeferredWork = true;
        this.lastSectionGrid = null;
        this.lastGridHalfWidth = -1;
        this.lastCamSecX = Integer.MIN_VALUE;
        this.lastCamSecZ = Integer.MIN_VALUE;
        this.lastSortCamSecX = Integer.MIN_VALUE;
        this.lastSortCamSecY = Integer.MIN_VALUE;
        this.lastSortCamSecZ = Integer.MIN_VALUE;
        this.lastSortOriginSecX = Integer.MIN_VALUE;
        this.lastSortOriginSecY = Integer.MIN_VALUE;
        this.lastSortOriginSecZ = Integer.MIN_VALUE;
        this.hasLastCamPos = false;
        this.dirtySkyBandMask = 0;
        this.lastBatchCount = 0;
        this.lastDataUploads = 0;
        this.originMoveCooldownFrames = 0;
        this.evictCursor = 0;
        this.evictSweepRemaining = 0;
        this.lastEvictCamSecX = Integer.MIN_VALUE;
        this.lastEvictCamSecY = Integer.MIN_VALUE;
        this.lastEvictCamSecZ = Integer.MIN_VALUE;
        this.lastEvictVoxelGen = Long.MIN_VALUE;
        this.lastEvictSectionGrid = null;
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        this.lastBatchCount = 0;
        this.lastDataUploads = 0;
        if (this.voxelOccupancy == null || level == null) {
            return;
        }

        boolean didClear = false;
        if (!this.initializedLayouts || this.pendingVolumeClear) {
            clearInitialVolumes(cmd);
            didClear = true;
        }

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);
        double camStepSq = 0.0;
        if (this.hasLastCamPos) {
            double cdx = camX - this.lastCamX;
            double cdy = camY - this.lastCamY;
            double cdz = camZ - this.lastCamZ;
            camStepSq = cdx * cdx + cdy * cdy + cdz * cdz;
        }
        this.lastCamX = camX;
        this.lastCamY = camY;
        this.lastCamZ = camZ;
        this.hasLastCamPos = true;

        // Snap 128^3 window origin to 16-block section boundaries with +/-16 block hysteresis,
        // keeping >=48m margin in all directions and preventing border strafe-thrashing.
        if (this.hasPrevOrigin) {
            this.originSecX = (Math.abs(camBlockX - ((this.prevOriginSecX << 4) + 64)) > ORIGIN_HYSTERESIS_BLOCKS)
                    ? Math.floorDiv(camBlockX - 56, 16)
                    : this.prevOriginSecX;
            this.originSecY = (Math.abs(camBlockY - ((this.prevOriginSecY << 4) + 64)) > ORIGIN_HYSTERESIS_BLOCKS)
                    ? Math.floorDiv(camBlockY - 56, 16)
                    : this.prevOriginSecY;
            this.originSecZ = (Math.abs(camBlockZ - ((this.prevOriginSecZ << 4) + 64)) > ORIGIN_HYSTERESIS_BLOCKS)
                    ? Math.floorDiv(camBlockZ - 56, 16)
                    : this.prevOriginSecZ;
        } else {
            this.originSecX = Math.floorDiv(camBlockX - 56, 16);
            this.originSecY = Math.floorDiv(camBlockY - 56, 16);
            this.originSecZ = Math.floorDiv(camBlockZ - 56, 16);
        }

        boolean originMoved = !this.hasPrevOrigin
                || this.originSecX != this.prevOriginSecX
                || this.originSecY != this.prevOriginSecY
                || this.originSecZ != this.prevOriginSecZ;

        if (this.hasPrevOrigin
                && (Math.abs(this.originSecX - this.prevOriginSecX) >= 4
                || Math.abs(this.originSecY - this.prevOriginSecY) >= 4
                || Math.abs(this.originSecZ - this.prevOriginSecZ) >= 4)) {
            resetTracking();
            clearInitialVolumes(cmd);
            didClear = true;
        }
        this.prevOriginSecX = this.originSecX;
        this.prevOriginSecY = this.originSecY;
        this.prevOriginSecZ = this.originSecZ;
        this.hasPrevOrigin = true;

        int camSecX = camBlockX >> 4;
        int camSecY = camBlockY >> 4;
        int camSecZ = camBlockZ >> 4;
        int minSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;

        long curVoxelChangeGen = VoxelSectionData.getVoxelChangeGeneration();

        // Amortized distant dense-voxel eviction (> 10 chunks Chebyshev, strictly outside 8x8x8 window).
        // Zero-cost on static frames once the sweep completes.
        if (sectionGrid != this.lastEvictSectionGrid
                || camSecX != this.lastEvictCamSecX
                || camSecY != this.lastEvictCamSecY
                || camSecZ != this.lastEvictCamSecZ
                || curVoxelChangeGen != this.lastEvictVoxelGen) {
            this.lastEvictSectionGrid = sectionGrid;
            this.lastEvictCamSecX = camSecX;
            this.lastEvictCamSecY = camSecY;
            this.lastEvictCamSecZ = camSecZ;
            this.lastEvictVoxelGen = curVoxelChangeGen;
            if (sectionGrid.sections != null) {
                this.evictSweepRemaining = sectionGrid.sections.length;
            }
        }
        if (this.evictSweepRemaining > 0) {
            evictDistantDenseVoxels(sectionGrid, camSecX, camSecY, camSecZ);
        }

        if (didClear) {
            this.originMoveCooldownFrames = 0;
        } else if (originMoved) {
            this.originMoveCooldownFrames = ORIGIN_MOVE_COOLDOWN_FRAMES;
        }

        boolean gridChanged = sectionGrid != this.lastSectionGrid
                || gridHalfWidth != this.lastGridHalfWidth
                || (gridHalfWidth < 5 && (camSecX != this.lastCamSecX || camSecZ != this.lastCamSecZ));

        // O(1) early-out when scene is static: volumes are already in SHADER_READ_ONLY_OPTIMAL,
        // window origin & section grid did not change, no work was deferred, and no sections compiled.
        if (!didClear
                && !originMoved
                && !gridChanged
                && !this.hadDeferredWork
                && curVoxelChangeGen == this.lastCheckedVoxelGen) {
            return;
        }

        // S5: Skip the 512-slot insertion sort unless camSec or originSec actually changed.
        if (camSecX != this.lastSortCamSecX
                || camSecY != this.lastSortCamSecY
                || camSecZ != this.lastSortCamSecZ
                || this.originSecX != this.lastSortOriginSecX
                || this.originSecY != this.lastSortOriginSecY
                || this.originSecZ != this.lastSortOriginSecZ) {
            for (int i = 0; i < TOTAL_SLOTS; i++) {
                int off = this.sortedSlotOffsets[i];
                int dx = (this.originSecX + (off & 0xF)) - camSecX;
                int dy = (this.originSecY + ((off >> 4) & 0xF)) - camSecY;
                int dz = (this.originSecZ + ((off >> 8) & 0xF)) - camSecZ;
                this.sortedSlotDistSq[i] = dx * dx + dy * dy + dz * dz;
            }
            for (int i = 1; i < TOTAL_SLOTS; i++) {
                int keyDist = this.sortedSlotDistSq[i];
                int keyOff = this.sortedSlotOffsets[i];
                int j = i - 1;
                while (j >= 0 && this.sortedSlotDistSq[j] > keyDist) {
                    this.sortedSlotDistSq[j + 1] = this.sortedSlotDistSq[j];
                    this.sortedSlotOffsets[j + 1] = this.sortedSlotOffsets[j];
                    j--;
                }
                this.sortedSlotDistSq[j + 1] = keyDist;
                this.sortedSlotOffsets[j + 1] = keyOff;
            }
            this.lastSortCamSecX = camSecX;
            this.lastSortCamSecY = camSecY;
            this.lastSortCamSecZ = camSecZ;
            this.lastSortOriginSecX = this.originSecX;
            this.lastSortOriginSecY = this.originSecY;
            this.lastSortOriginSecZ = this.originSecZ;
        }

        boolean throttledOriginMove = !didClear && (originMoved || this.originMoveCooldownFrames > 0);
        if (!originMoved && this.originMoveCooldownFrames > 0) {
            this.originMoveCooldownFrames--;
        }
        int maxDataUploads = throttledOriginMove
                ? MAX_DATA_UPLOADS_ORIGIN_MOVED
                : (camStepSq > FAST_MOTION_STEP_SQ
                    ? MAX_DATA_UPLOADS_FAST_MOTION
                    : MAX_DATA_UPLOADS_PER_FRAME);

        StorageBuffer headerBuf = this.uploadHeaderBuffers[frameIndex];
        StorageBuffer payloadBuf = this.uploadPayloadBuffers[frameIndex];
        IntBuffer payloadView = this.uploadPayloadViews[frameIndex];
        payloadView.clear();
        long headerPtr = headerBuf.getDataPtr();

        int batchCount = 0;
        int dataUploads = 0;
        int lazyExtracts = 0;
        long lazyExtractDeadlineNs = 0L;
        int payloadIntOffset = 0;
        boolean deferredWork = false;

        for (int i = 0; i < TOTAL_SLOTS; i++) {
            if (batchCount >= MAX_BATCH_SECTIONS) {
                deferredWork = true;
                break;
            }
            int off = this.sortedSlotOffsets[i];
            int sx = this.originSecX + (off & 0xF);
            int sy = this.originSecY + ((off >> 4) & 0xF);
            int sz = this.originSecZ + ((off >> 8) & 0xF);

            int slot = slotIndex(sx, sy, sz);
            boolean sameCoords = (this.slotWorldSecX[slot] == sx
                    && this.slotWorldSecY[slot] == sy
                    && this.slotWorldSecZ[slot] == sz);

            RenderSection section = null;
            if (Math.abs(sx - camSecX) <= gridHalfWidth && Math.abs(sz - camSecZ) <= gridHalfWidth) {
                RenderSection candidate = sectionGrid.getSectionAtSectionPos(sx, sy - minSecY, sz);
                if (candidate != null
                        && candidate.xOffset == (sx << 4)
                        && candidate.yOffset == (sy << 4)
                        && candidate.zOffset == (sz << 4)) {
                    section = candidate;
                }
            }

            if (section == null) {
                if (!sameCoords || this.slotRevision[slot] != REVISION_OUT_OF_WORLD) {
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                    clearSectionSkyColumns(sx, sy, sz);
                    setSlotState(slot, sx, sy, sz, REVISION_OUT_OF_WORLD);
                }
                continue;
            }

            VoxelSectionData vox = section.getVoxelSectionData();
            if (vox == null) {
                if (!sameCoords || this.slotRevision[slot] != REVISION_UNCOMPILED) {
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                    clearSectionSkyColumns(sx, sy, sz);
                    setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                }
                continue;
            }

            if (!sameCoords || this.slotRevision[slot] != vox.revision) {
                if (!vox.nonEmpty) {
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                    clearSectionSkyColumns(sx, sy, sz);
                    setSlotState(slot, sx, sy, sz, vox.revision);
                } else if (dataUploads < maxDataUploads) {
                    int[] voxelData = vox.getVoxelData();
                    int[] aabbData = vox.getAabbData();
                    short[] skyMask = vox.getSkyColumnMask();
                    if (voxelData == null) {
                        // Distant or previously evicted non-empty section entered the 8x8x8 GPU window:
                        // lazily extract its dense voxel arrays directly from ClientLevel (no mesh/BLAS rebuild).
                        boolean withinLazyBudget = lazyExtracts == 0
                                || (lazyExtracts < MAX_LAZY_EXTRACTS_PER_FRAME
                                    && System.nanoTime() < lazyExtractDeadlineNs);
                        if (withinLazyBudget) {
                            if (lazyExtracts == 0) {
                                lazyExtractDeadlineNs = System.nanoTime() + MAX_LAZY_EXTRACT_CPU_BUDGET_NS;
                            }
                            if (populateDenseVoxelsFromLevel(level, sx, sy, sz, vox)) {
                                lazyExtracts++;
                                voxelData = vox.getVoxelData();
                                aabbData = vox.getAabbData();
                                skyMask = vox.getSkyColumnMask();
                            } else {
                                deferredWork = true;
                                if (!sameCoords && batchCount < MAX_BATCH_SECTIONS) {
                                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                                    clearSectionSkyColumns(sx, sy, sz);
                                    setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                                }
                                continue;
                            }
                        } else {
                            deferredWork = true;
                            if (!sameCoords && batchCount < MAX_BATCH_SECTIONS) {
                                writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                                clearSectionSkyColumns(sx, sy, sz);
                                setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                            }
                            continue;
                        }
                    }
                    if (voxelData == null) {
                        // Section now contains only air in ClientLevel.
                        writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                        clearSectionSkyColumns(sx, sy, sz);
                        setSlotState(slot, sx, sy, sz, vox.revision);
                        continue;
                    }
                    payloadView.position(payloadIntOffset);
                    payloadView.put(voxelData, 0, VoxelSectionData.VOXELS_PER_SECTION);
                    int headerOffset;
                    if (aabbData != null) {
                        payloadView.put(aabbData, 0, VoxelSectionData.VOXELS_PER_SECTION);
                        headerOffset = payloadIntOffset | 0x40000000;
                        payloadIntOffset += VoxelSectionData.VOXELS_PER_SECTION * 2;
                    } else {
                        headerOffset = payloadIntOffset;
                        payloadIntOffset += VoxelSectionData.VOXELS_PER_SECTION;
                    }
                    writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, headerOffset);
                    if (skyMask != null) {
                        updateSectionSkyColumnsFromMask(sx, sy, sz, skyMask);
                    } else {
                        updateSectionSkyColumns(sx, sy, sz, voxelData);
                    }
                    setSlotState(slot, sx, sy, sz, vox.revision);
                    dataUploads++;
                } else {
                    deferredWork = true;
                    if (!sameCoords && batchCount < MAX_BATCH_SECTIONS) {
                        writeBatchHeader(headerPtr, batchCount++, sx, sy, sz, -1);
                        clearSectionSkyColumns(sx, sy, sz);
                        setSlotState(slot, sx, sy, sz, REVISION_UNCOMPILED);
                    }
                }
            }
        }

        this.lastCheckedVoxelGen = curVoxelChangeGen;
        this.hadDeferredWork = deferredWork;
        this.lastSectionGrid = sectionGrid;
        this.lastGridHalfWidth = gridHalfWidth;
        this.lastCamSecX = camSecX;
        this.lastCamSecZ = camSecZ;
        this.lastBatchCount = batchCount;
        this.lastDataUploads = dataUploads;

        if (batchCount == 0) {
            return;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
        Renderer.pushDebugSection("Hybrid_VoxelUpload");

        try (MemoryStack stack = stackPush()) {
            this.uploadWriteBatch[0] = this.voxelOccupancy;
            this.uploadWriteBatch[1] = this.voxelAlbedoEmit;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.uploadWriteBatch);

            this.uploadHeaderDesc.setBuffer(headerBuf);
            this.uploadPayloadDesc.setBuffer(payloadBuf);
            this.uploadOccDesc.setImage(this.voxelOccupancy);
            this.uploadAlbedoDesc.setImage(this.voxelAlbedoEmit);

            this.uploadPipeline.dispatch(cmd, frameIndex, 2, 2, batchCount * 2);

            // Transition voxelOccupancy GENERAL -> SHADER_READ_ONLY_OPTIMAL (keeping fragment visibility)
            // batched with voxelSupermask -> GENERAL for dirty supermask rebuild.
            this.supermaskReadBatch[0] = this.voxelOccupancy;
            this.supermaskWriteBatch[0] = this.voxelSupermask;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.supermaskReadBatch, this.supermaskWriteBatch, true);

            this.supermaskHeaderDesc.setBuffer(headerBuf);
            this.supermaskOccDesc.setImage(this.voxelOccupancy);
            this.supermaskOutDesc.setImage(this.voxelSupermask);
            this.supermaskPipeline.dispatch(cmd, frameIndex, 1, 1, batchCount);

            this.postSupermaskReadBatch[0] = this.voxelAlbedoEmit;
            this.postSupermaskReadBatch[1] = this.voxelSupermask;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.postSupermaskReadBatch);

            if (this.dirtySkyBandMask != 0
                    && this.skyColumnGpuBuffer != null
                    && this.skyColumnStagingBuffers != null
                    && frameIndex < this.skyColumnStagingBuffers.length) {
                // S5: Coalesce dirty 16-row Z-bands (32 KiB each) into contiguous sub-range copies
                // instead of unconditionally uploading all 256 KiB when 1 section updates.
                int mask = this.dirtySkyBandMask;
                this.dirtySkyBandMask = 0;
                int runCount = 0;
                int band = 0;
                while (band < SKY_COLUMN_BAND_COUNT) {
                    if ((mask & (1 << band)) == 0) {
                        band++;
                        continue;
                    }
                    int startBand = band;
                    while (band < SKY_COLUMN_BAND_COUNT && (mask & (1 << band)) != 0) {
                        band++;
                    }
                    this.skyCopyRunStartBand[runCount] = startBand;
                    this.skyCopyRunEndBand[runCount] = band - 1;
                    runCount++;
                }

                if (runCount > 0) {
                    IntBuffer colDst = this.skyColumnStagingViews[frameIndex];
                    long barrierStartBytes = (long) this.skyCopyRunStartBand[0] * SKY_COLUMN_INTS_PER_BAND * Integer.BYTES;
                    long barrierEndBytes = (long) (this.skyCopyRunEndBand[runCount - 1] + 1) * SKY_COLUMN_INTS_PER_BAND * Integer.BYTES;
                    long barrierSize = barrierEndBytes - barrierStartBytes;

                    VkBufferMemoryBarrier2.Buffer preCopy = VkBufferMemoryBarrier2.calloc(1, stack);
                    preCopy.get(0)
                            .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                            .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                            .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                            .dstStageMask(VK_PIPELINE_STAGE_2_COPY_BIT_KHR)
                            .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                            .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .buffer(this.skyColumnGpuBuffer.getId())
                            .offset(barrierStartBytes)
                            .size(barrierSize);
                    VkDependencyInfo depPre = VkDependencyInfo.calloc(stack);
                    depPre.sType$Default();
                    depPre.pBufferMemoryBarriers(preCopy);
                    vkCmdPipelineBarrier2KHR(cmd, depPre);

                    VkBufferCopy.Buffer copyRegions = VkBufferCopy.calloc(runCount, stack);
                    for (int r = 0; r < runCount; r++) {
                        int startInt = this.skyCopyRunStartBand[r] * SKY_COLUMN_INTS_PER_BAND;
                        int intCount = (this.skyCopyRunEndBand[r] - this.skyCopyRunStartBand[r] + 1) * SKY_COLUMN_INTS_PER_BAND;
                        colDst.clear();
                        colDst.position(startInt);
                        colDst.put(this.cpuSkyColumnMask, startInt, intCount);
                        long offBytes = (long) startInt * Integer.BYTES;
                        long lenBytes = (long) intCount * Integer.BYTES;
                        copyRegions.get(r).srcOffset(offBytes).dstOffset(offBytes).size(lenBytes);
                    }
                    vkCmdCopyBuffer(cmd, this.skyColumnStagingBuffers[frameIndex].getId(), this.skyColumnGpuBuffer.getId(), copyRegions);

                    VkBufferMemoryBarrier2.Buffer postCopy = VkBufferMemoryBarrier2.calloc(1, stack);
                    postCopy.get(0)
                            .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                            .srcStageMask(VK_PIPELINE_STAGE_2_COPY_BIT_KHR)
                            .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                            .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                            .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                            .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .buffer(this.skyColumnGpuBuffer.getId())
                            .offset(barrierStartBytes)
                            .size(barrierSize);
                    VkDependencyInfo depPost = VkDependencyInfo.calloc(stack);
                    depPost.sType$Default();
                    depPost.pBufferMemoryBarriers(postCopy);
                    vkCmdPipelineBarrier2KHR(cmd, depPost);
                }
            }
            this.initializedLayouts = true;
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.VOXEL_UPLOAD);
    }

    private void clearInitialVolumes(VkCommandBuffer cmd) {
        Arrays.fill(this.cpuSkyColumnMask, 0);
        this.dirtySkyBandMask = 0;
        try (MemoryStack stack = stackPush()) {
            VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillTransferDstBarrier(preBarriers.get(0), this.voxelOccupancy);
            fillTransferDstBarrier(preBarriers.get(1), this.voxelAlbedoEmit);
            fillTransferDstBarrier(preBarriers.get(2), this.voxelSupermask);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pImageMemoryBarriers(preBarriers);
            if (this.skyColumnGpuBuffer != null) {
                VkBufferMemoryBarrier2.Buffer preBuf = VkBufferMemoryBarrier2.calloc(1, stack);
                preBuf.get(0)
                        .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.skyColumnGpuBuffer.getId())
                        .offset(0L)
                        .size(SKY_COLUMN_BYTES);
                depInfo.pBufferMemoryBarriers(preBuf);
            }
            vkCmdPipelineBarrier2KHR(cmd, depInfo);

            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
            range.baseMipLevel(0);
            range.levelCount(1);
            range.baseArrayLayer(0);
            range.layerCount(1);

            VkClearColorValue clearUint = VkClearColorValue.calloc(stack);
            clearUint.uint32().put(0, 0).put(1, 0).put(2, 0).put(3, 0);
            vkCmdClearColorImage(cmd, this.voxelOccupancy.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearUint, range);
            vkCmdClearColorImage(cmd, this.voxelSupermask.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearUint, range);

            VkClearColorValue clearFloat = VkClearColorValue.calloc(stack);
            clearFloat.float32().put(0, 0.0f).put(1, 0.0f).put(2, 0.0f).put(3, 0.0f);
            vkCmdClearColorImage(cmd, this.voxelAlbedoEmit.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearFloat, range);
            if (this.skyColumnGpuBuffer != null) {
                vkCmdFillBuffer(cmd, this.skyColumnGpuBuffer.getId(), 0L, SKY_COLUMN_BYTES, 0);
            }

            VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(3, stack);
            fillTransferDstToShaderReadBarrier(postBarriers.get(0), this.voxelOccupancy);
            fillTransferDstToShaderReadBarrier(postBarriers.get(1), this.voxelAlbedoEmit);
            fillTransferDstToShaderReadBarrier(postBarriers.get(2), this.voxelSupermask);

            depInfo.pImageMemoryBarriers(postBarriers);
            if (this.skyColumnGpuBuffer != null) {
                VkBufferMemoryBarrier2.Buffer postBuf = VkBufferMemoryBarrier2.calloc(1, stack);
                postBuf.get(0)
                        .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.skyColumnGpuBuffer.getId())
                        .offset(0L)
                        .size(SKY_COLUMN_BYTES);
                depInfo.pBufferMemoryBarriers(postBuf);
            } else {
                depInfo.pBufferMemoryBarriers(null);
            }
            vkCmdPipelineBarrier2KHR(cmd, depInfo);

            this.initializedLayouts = true;
            this.pendingVolumeClear = false;
        }
    }

    private static void fillTransferDstBarrier(VkImageMemoryBarrier2 barrier, VulkanImage image) {
        int oldLayout = image.getCurrentLayout();
        // PA-03: canonical source scope includes VERTEX_SHADER (rain_streak.vsh samples
        // uVoxelOccupancy in the vertex stage of the previous frame) -> no WAR on reset clears.
        long srcStage = VulkanImage.srcStageForLayout(oldLayout);
        long srcAccess = VulkanImage.srcAccessForLayout(oldLayout);
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(srcStage);
        barrier.srcAccessMask(srcAccess);
        barrier.dstStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR);
        barrier.dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        barrier.oldLayout(oldLayout);
        barrier.newLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(image.getId());
        barrier.subresourceRange().aspectMask(image.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
        image.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }

    private static void fillTransferDstToShaderReadBarrier(VkImageMemoryBarrier2 barrier, VulkanImage image) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR);
        barrier.srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        barrier.dstStageMask(VulkanImage.SHADER_READ_STAGES);
        barrier.dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR);
        barrier.oldLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        barrier.newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(image.getId());
        barrier.subresourceRange().aspectMask(image.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
        image.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    private static void writeBatchHeader(long headerPtr, int index, int sx, int sy, int sz, int payloadOffset) {
        long base = headerPtr + (long) index * 4L * Integer.BYTES;
        MemoryUtil.memPutInt(base, (sx & 7) * 16);
        MemoryUtil.memPutInt(base + 4L, (sy & 7) * 16);
        MemoryUtil.memPutInt(base + 8L, (sz & 7) * 16);
        MemoryUtil.memPutInt(base + 12L, payloadOffset);
    }

    private void setSlotState(int slot, int sx, int sy, int sz, long revision) {
        this.slotWorldSecX[slot] = sx;
        this.slotWorldSecY[slot] = sy;
        this.slotWorldSecZ[slot] = sz;
        this.slotRevision[slot] = revision;
    }

    private static int slotIndex(int sx, int sy, int sz) {
        return (sx & 7) | ((sy & 7) << 3) | ((sz & 7) << 6);
    }

    private void freeStagingBuffers() {
        if (this.uploadHeaderBuffers != null) {
            for (StorageBuffer buf : this.uploadHeaderBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.uploadHeaderBuffers = null;
        }
        if (this.uploadPayloadBuffers != null) {
            for (StorageBuffer buf : this.uploadPayloadBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.uploadPayloadBuffers = null;
        }
        this.uploadPayloadViews = null;
        if (this.skyColumnStagingBuffers != null) {
            for (StorageBuffer buf : this.skyColumnStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.skyColumnStagingBuffers = null;
        }
        this.skyColumnStagingViews = null;
    }

    public void cleanUp() {
        if (this.uploadPipeline != null) {
            this.uploadPipeline.cleanUp();
            this.uploadPipeline = null;
        }
        if (this.supermaskPipeline != null) {
            this.supermaskPipeline.cleanUp();
            this.supermaskPipeline = null;
        }
        freeStagingBuffers();
        if (this.skyColumnGpuBuffer != null) {
            this.skyColumnGpuBuffer.scheduleFree();
            this.skyColumnGpuBuffer = null;
        }
        Arrays.fill(this.cpuSkyColumnMask, 0);
        if (this.voxelOccupancy != null) {
            this.voxelOccupancy.free();
            this.voxelOccupancy = null;
        }
        if (this.voxelAlbedoEmit != null) {
            this.voxelAlbedoEmit.free();
            this.voxelAlbedoEmit = null;
        }
        if (this.voxelSupermask != null) {
            this.voxelSupermask.free();
            this.voxelSupermask = null;
        }
        this.hasPrevOrigin = false;
        this.initializedLayouts = false;
        this.pendingVolumeClear = true;
        this.lastCheckedVoxelGen = Long.MIN_VALUE;
        this.hadDeferredWork = true;
        this.lastSectionGrid = null;
        this.lastGridHalfWidth = -1;
        this.lastCamSecX = Integer.MIN_VALUE;
        this.lastCamSecZ = Integer.MIN_VALUE;
        this.lastSortCamSecX = Integer.MIN_VALUE;
        this.lastSortCamSecY = Integer.MIN_VALUE;
        this.lastSortCamSecZ = Integer.MIN_VALUE;
        this.lastSortOriginSecX = Integer.MIN_VALUE;
        this.lastSortOriginSecY = Integer.MIN_VALUE;
        this.lastSortOriginSecZ = Integer.MIN_VALUE;
        this.hasLastCamPos = false;
        this.dirtySkyBandMask = 0;
        this.lastBatchCount = 0;
        this.lastDataUploads = 0;
        this.originMoveCooldownFrames = 0;
        this.evictCursor = 0;
        this.evictSweepRemaining = 0;
        this.lastEvictCamSecX = Integer.MIN_VALUE;
        this.lastEvictCamSecY = Integer.MIN_VALUE;
        this.lastEvictCamSecZ = Integer.MIN_VALUE;
        this.lastEvictVoxelGen = Long.MIN_VALUE;
        this.lastEvictSectionGrid = null;
        this.cachedLevelViewLevel = null;
        this.cachedLevelView = null;
    }

    private void evictDistantDenseVoxels(SectionGrid sectionGrid, int camSecX, int camSecY, int camSecZ) {
        RenderSection[] sections = sectionGrid.sections;
        if (sections == null || sections.length == 0) {
            this.evictSweepRemaining = 0;
            return;
        }
        int len = sections.length;
        int budget = Math.min(EVICT_SCAN_BUDGET_PER_FRAME, this.evictSweepRemaining);
        int cursor = this.evictCursor;
        if (cursor >= len) {
            cursor = 0;
        }
        int minWinX = this.originSecX;
        int maxWinX = minWinX + WINDOW_SECTIONS;
        int minWinY = this.originSecY;
        int maxWinY = minWinY + WINDOW_SECTIONS;
        int minWinZ = this.originSecZ;
        int maxWinZ = minWinZ + WINDOW_SECTIONS;

        for (int i = 0; i < budget; i++) {
            RenderSection sec = sections[cursor];
            if (++cursor >= len) {
                cursor = 0;
            }
            if (sec == null) {
                continue;
            }
            VoxelSectionData vox = sec.getVoxelSectionData();
            if (vox == null || !vox.hasDenseData()) {
                continue;
            }
            int sx = sec.xOffset >> 4;
            int sy = sec.yOffset >> 4;
            int sz = sec.zOffset >> 4;
            if (sx >= minWinX && sx < maxWinX
                    && sy >= minWinY && sy < maxWinY
                    && sz >= minWinZ && sz < maxWinZ) {
                continue;
            }
            int dx = Math.abs(sx - camSecX);
            int dy = Math.abs(sy - camSecY);
            int dz = Math.abs(sz - camSecZ);
            if (Math.max(dx, Math.max(dy, dz)) > VoxelSectionData.DENSE_VOXEL_EVICT_RADIUS_CHUNKS) {
                vox.evictDenseData();
            }
        }
        this.evictCursor = cursor;
        this.evictSweepRemaining -= budget;
    }

    private boolean populateDenseVoxelsFromLevel(ClientLevel level, int sx, int sy, int sz, VoxelSectionData vox) {
        if (!(level.getChunk(sx, sz, ChunkStatus.FULL, false) instanceof LevelChunk chunk)) {
            return false;
        }
        int secIdx = level.getSectionIndexFromSectionY(sy);
        LevelChunkSection[] chunkSections = chunk.getSections();
        if (secIdx < 0 || secIdx >= chunkSections.length) {
            return false;
        }
        LevelChunkSection chunkSection = chunkSections[secIdx];
        if (chunkSection == null || chunkSection.hasOnlyAir()) {
            return true;
        }

        if (this.cachedLevelView == null || this.cachedLevelViewLevel != level) {
            this.cachedLevelView = RenderRegion.createDirectLevelView(level);
            this.cachedLevelViewLevel = level;
        }

        int originX = sx << 4;
        int originY = sy << 4;
        int originZ = sz << 4;
        int[] voxelData = null;
        int[] aabbData = null;
        short[] skyMask = null;
        int[] voxelExtra = this.lazyVoxelExtra;
        BlockPos.MutableBlockPos blockPos = this.lazyBlockPos;

        for (int y = 0; y < 16; y++) {
            int wy = originY + y;
            int yShift = y << 8;
            int yBit = 1 << y;
            for (int z = 0; z < 16; z++) {
                int wz = originZ + z;
                int yzOff = yShift | (z << 4);
                int colOff = z << 4;
                for (int x = 0; x < 16; x++) {
                    BlockState blockState = chunkSection.getBlockState(x, y, z);
                    FluidState fluidState = blockState.getFluidState();
                    if (blockState.isAir() && fluidState.isEmpty()) {
                        continue;
                    }
                    blockPos.set(originX + x, wy, wz);
                    int packedVoxel = VoxelBlockClassifier.classifyAndPack(
                            blockState, fluidState, this.cachedLevelView, blockPos, voxelExtra);
                    if (packedVoxel == 0) {
                        continue;
                    }
                    if (voxelData == null) {
                        voxelData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                        skyMask = new short[VoxelSectionData.SKY_COLUMN_COUNT];
                    }
                    int vIdx = yzOff | x;
                    voxelData[vIdx] = packedVoxel;
                    if ((SOLID_CEILING_VTYPE_MASK & (1 << (packedVoxel >>> 28))) != 0) {
                        skyMask[colOff | x] = (short) (skyMask[colOff | x] | yBit);
                    }
                    int aux24 = voxelExtra[0];
                    if (aux24 != VoxelSectionData.FULL_AABB) {
                        if (aabbData == null) {
                            aabbData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                            Arrays.fill(aabbData, VoxelSectionData.FULL_AABB);
                        }
                        aabbData[vIdx] = aux24;
                    }
                }
            }
        }

        // Re-apply oriented emissive face masks / FRAPI-promoted emissives preserved on VoxelSectionData.
        int patchCount = vox.patchCount();
        if (patchCount > 0) {
            for (int p = 0; p < patchCount; p++) {
                int vIdx = vox.patchBlockLocalIdx(p);
                if (vIdx < 0 || vIdx >= VoxelSectionData.VOXELS_PER_SECTION) {
                    continue;
                }
                if (voxelData == null) {
                    voxelData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                    skyMask = new short[VoxelSectionData.SKY_COLUMN_COUNT];
                }
                int existing = voxelData[vIdx];
                int vtype = existing >>> 28;
                int emission = (existing >>> 24) & 0xF;
                int rgb24 = existing & 0x00FFFFFF;
                int pEm = vox.patchEmission(p);
                int pRgb = vox.patchRgb24(p);
                if (existing == 0) {
                    vtype = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                    emission = pEm;
                    rgb24 = pRgb;
                } else {
                    if (pEm > emission) {
                        emission = pEm;
                    }
                    if (vtype == HybridConfig.VOXEL_TYPE_SOLID) {
                        vtype = HybridConfig.VOXEL_TYPE_EMISSIVE;
                    } else if (vtype == HybridConfig.VOXEL_TYPE_PARTIAL
                            || vtype == HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT) {
                        vtype = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                    }
                }
                voxelData[vIdx] = VoxelSectionData.packVoxel(vtype, emission, rgb24);
                if ((SOLID_CEILING_VTYPE_MASK & (1 << vtype)) != 0) {
                    int ly = vIdx >>> 8;
                    int colOff = vIdx & 0xFF;
                    skyMask[colOff] = (short) (skyMask[colOff] | (1 << ly));
                }
                if (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE) {
                    int faceBit = resolvePatchFaceMask(vox, p);
                    if (aabbData == null) {
                        aabbData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                        Arrays.fill(aabbData, VoxelSectionData.FULL_AABB);
                    }
                    int prevAux = aabbData[vIdx];
                    int prevMask = ((prevAux & VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT) != 0)
                            ? (prevAux & VoxelSectionData.FACE_MASK_ALL)
                            : 0;
                    aabbData[vIdx] = VoxelSectionData.packEmissiveVoxelAux(prevMask | faceBit, 0);
                }
            }
        }

        if (voxelData != null) {
            vox.setDenseData(voxelData, aabbData, skyMask);
        }
        return true;
    }

    private static int resolvePatchFaceMask(VoxelSectionData vox, int patchIdx) {
        if ((vox.patchFlags(patchIdx) & VoxelSectionData.PATCH_FLAG_OMNI_SMALL) != 0) {
            return VoxelSectionData.FACE_MASK_ALL;
        }
        float nx = vox.patchNormalX(patchIdx);
        float ny = vox.patchNormalY(patchIdx);
        float nz = vox.patchNormalZ(patchIdx);
        float ax = Math.abs(nx);
        float ay = Math.abs(ny);
        float az = Math.abs(nz);
        if (ax >= ay && ax >= az && ax > 0.1f) {
            return nx >= 0.0f ? VoxelSectionData.FACE_MASK_POS_X : VoxelSectionData.FACE_MASK_NEG_X;
        }
        if (ay >= ax && ay >= az && ay > 0.1f) {
            return ny >= 0.0f ? VoxelSectionData.FACE_MASK_POS_Y : VoxelSectionData.FACE_MASK_NEG_Y;
        }
        if (az > 0.1f) {
            return nz >= 0.0f ? VoxelSectionData.FACE_MASK_POS_Z : VoxelSectionData.FACE_MASK_NEG_Z;
        }
        return VoxelSectionData.FACE_MASK_ALL;
    }

    private void updateSectionSkyColumnsFromMask(int sx, int sy, int sz, short[] skyColumnMask) {
        int txBase = (sx & 7) << 4;
        int tzBase = (sz & 7) << 4;
        int wordIdx = (sy & 7) >> 1;
        int bitShift = (sy & 1) << 4;
        int clearMask = ~(0xFFFF << bitShift);
        boolean changed = false;
        for (int lz = 0; lz < 16; lz++) {
            int rowBase = ((tzBase + lz) << 7) + txBase;
            int zOff = lz << 4;
            for (int lx = 0; lx < 16; lx++) {
                int bits16 = skyColumnMask[zOff | lx] & 0xFFFF;
                int idx = ((rowBase + lx) << 2) | wordIdx;
                int prev = this.cpuSkyColumnMask[idx];
                int next = (prev & clearMask) | (bits16 << bitShift);
                if (next != prev) {
                    this.cpuSkyColumnMask[idx] = next;
                    changed = true;
                }
            }
        }
        if (changed) {
            this.dirtySkyBandMask |= (1 << (sz & 7));
        }
    }

    private void clearSectionSkyColumns(int sx, int sy, int sz) {
        int txBase = (sx & 7) << 4;
        int tzBase = (sz & 7) << 4;
        int wordIdx = (sy & 7) >> 1;
        int clearMask = ~(0xFFFF << ((sy & 1) << 4));
        boolean changed = false;
        for (int lz = 0; lz < 16; lz++) {
            int rowBase = ((tzBase + lz) << 7) + txBase;
            for (int lx = 0; lx < 16; lx++) {
                int idx = ((rowBase + lx) << 2) | wordIdx;
                int prev = this.cpuSkyColumnMask[idx];
                int next = prev & clearMask;
                if (next != prev) {
                    this.cpuSkyColumnMask[idx] = next;
                    changed = true;
                }
            }
        }
        if (changed) {
            this.dirtySkyBandMask |= (1 << (sz & 7));
        }
    }

    private void updateSectionSkyColumns(int sx, int sy, int sz, int[] voxelData) {
        if (voxelData == null) {
            clearSectionSkyColumns(sx, sy, sz);
            return;
        }
        int txBase = (sx & 7) << 4;
        int tzBase = (sz & 7) << 4;
        int wordIdx = (sy & 7) >> 1;
        int bitShift = (sy & 1) << 4;
        int clearMask = ~(0xFFFF << bitShift);
        boolean changed = false;
        for (int lz = 0; lz < 16; lz++) {
            int rowBase = ((tzBase + lz) << 7) + txBase;
            int zOff = lz << 4;
            for (int lx = 0; lx < 16; lx++) {
                int bits16 = 0;
                int colOff = zOff | lx;
                for (int ly = 0; ly < 16; ly++) {
                    int packed = voxelData[(ly << 8) | colOff];
                    if (packed != 0 && ((SOLID_CEILING_VTYPE_MASK & (1 << (packed >>> 28))) != 0)) {
                        bits16 |= (1 << ly);
                    }
                }
                int idx = ((rowBase + lx) << 2) | wordIdx;
                int prev = this.cpuSkyColumnMask[idx];
                int next = (prev & clearMask) | (bits16 << bitShift);
                if (next != prev) {
                    this.cpuSkyColumnMask[idx] = next;
                    changed = true;
                }
            }
        }
        if (changed) {
            this.dirtySkyBandMask |= (1 << (sz & 7));
        }
    }

    private static int wordBitMask(int a, int b, int wBase) {
        if (b < wBase || a > wBase + 31) {
            return 0;
        }
        int lo = Math.max(a, wBase) - wBase;
        int hi = Math.min(b, wBase + 31) - wBase;
        int n = hi - lo + 1;
        int m = (n >= 32) ? -1 : ((1 << n) - 1);
        return m << lo;
    }

    private static int countBitsInRange128(int w0, int w1, int w2, int w3, int startBit, int count) {
        int endExcl = startBit + count;
        int b0 = Math.min(endExcl, 128) - 1;
        int m0 = wordBitMask(startBit, b0, 0);
        int m1 = wordBitMask(startBit, b0, 32);
        int m2 = wordBitMask(startBit, b0, 64);
        int m3 = wordBitMask(startBit, b0, 96);
        if (endExcl > 128) {
            int b1 = endExcl - 129;
            m0 |= wordBitMask(0, b1, 0);
            m1 |= wordBitMask(0, b1, 32);
            m2 |= wordBitMask(0, b1, 64);
            m3 |= wordBitMask(0, b1, 96);
        }
        return Integer.bitCount(w0 & m0)
                + Integer.bitCount(w1 & m1)
                + Integer.bitCount(w2 & m2)
                + Integer.bitCount(w3 & m3);
    }

    /**
     * Evaluates frame-constant camera-origin sky-open (bit 9) and solid overburden &gt;= 6 (bit 10)
     * flags directly from the CPU sky-column bitfield in O(1), eliminating per-workgroup GPU stalls.
     */
    public int evaluateCameraSkyColumnFlags(double camX, double camY, double camZ) {
        if (camY >= 320.0 || !this.hasPrevOrigin) {
            return FLAG_CAM_AIR_SKY_OPEN;
        }
        int wx = Mth.floor(camX);
        int wy0 = Mth.floor(camY);
        int wz = Mth.floor(camZ);
        int vx = wx - getOriginBlockX();
        int vy0 = wy0 - getOriginBlockY();
        int vz = wz - getOriginBlockZ();
        if (vx < 0 || vx >= VOLUME_DIM || vy0 < 0 || vy0 >= VOLUME_DIM || vz < 0 || vz >= VOLUME_DIM) {
            return FLAG_CAM_AIR_SKY_OPEN;
        }
        int maxDy = Math.min(56, (VOLUME_DIM - 1) - vy0);
        if (maxDy <= 0) {
            return FLAG_CAM_AIR_SKY_OPEN;
        }
        int tx = wx & 127;
        int tz = wz & 127;
        int tyStart = (wy0 + 1) & 127;
        int baseIdx = ((tz << 7) | tx) << 2;
        int solidCount = countBitsInRange128(
                this.cpuSkyColumnMask[baseIdx],
                this.cpuSkyColumnMask[baseIdx + 1],
                this.cpuSkyColumnMask[baseIdx + 2],
                this.cpuSkyColumnMask[baseIdx + 3],
                tyStart,
                maxDy
        );
        if (solidCount == 0) {
            return FLAG_CAM_AIR_SKY_OPEN;
        }
        return (solidCount >= 6) ? FLAG_CAM_OVERBURDEN_GE6 : 0;
    }

    public StorageBuffer getSkyColumnBuffer() {
        return this.skyColumnGpuBuffer;
    }

    public VulkanImage getVoxelOccupancy() {
        return this.voxelOccupancy;
    }

    public VulkanImage getVoxelAlbedoEmit() {
        return this.voxelAlbedoEmit;
    }

    public VulkanImage getVoxelSupermask() {
        return this.voxelSupermask;
    }

    public int getOriginBlockX() {
        return this.originSecX << 4;
    }

    public int getOriginBlockY() {
        return this.originSecY << 4;
    }

    public int getOriginBlockZ() {
        return this.originSecZ << 4;
    }

    public int getOriginSecX() {
        return this.originSecX;
    }

    public int getOriginSecY() {
        return this.originSecY;
    }

    public int getOriginSecZ() {
        return this.originSecZ;
    }

    public int getLastBatchCount() {
        return this.lastBatchCount;
    }

    public int getLastDataUploads() {
        return this.lastDataUploads;
    }
}
