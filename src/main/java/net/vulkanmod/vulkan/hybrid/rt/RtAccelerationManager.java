package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.ints.IntOpenHashSet;
import net.minecraft.client.multiplayer.ClientLevel;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.EntityPartProxyCollector;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.Arrays;
import java.util.function.IntConsumer;

/**
 * Facade coordinating terrain BLAS management, colored-glass vertex extraction,
 * section vertex metadata, and per-frame TLAS construction.
 */
public final class RtAccelerationManager {

    public static final int RT_FLAG_HAS_ENTITIES = 1 << 6;

    private final SectionBlasPool blasPool = new SectionBlasPool();
    private final TlasBuilder tlasBuilder = new TlasBuilder();
    private final ColoredGlassBlasBuffer coloredGlassBuffer = new ColoredGlassBlasBuffer();
    private final ColoredGlassBlasBuffer waterBuffer = new ColoredGlassBlasBuffer(true);
    private final IntOpenHashSet areasWithColoredGlass = new IntOpenHashSet(64);
    private final IntOpenHashSet areasWithWater = new IntOpenHashSet(64);
    private final SectionVertexMetaBuffer sectionVertexMetaBuffer = new SectionVertexMetaBuffer();

    private final int[] freeMetaSlots = new int[SectionVertexMetaBuffer.MAX_SLOTS];
    private int freeMetaSlotTop = SectionVertexMetaBuffer.MAX_SLOTS;
    private final boolean[] slotInUse = new boolean[SectionVertexMetaBuffer.MAX_SLOTS];
    private final IntConsumer releaseSlotConsumer = this::releaseMetaSlot;
    private final SectionBlasPool.SlotHost slotHost = new SectionBlasPool.SlotHost() {
        @Override
        public int acquireSlot() {
            return acquireNewMetaSlot();
        }

        @Override
        public void releaseSlot(int slot) {
            releaseMetaSlot(slot);
        }

        @Override
        public void writeSlot(int slot, int areaIndex, int layer, long vertDevAddr, int firstVert, int flags,
                              int secX, int secY, int secZ) {
            sectionVertexMetaBuffer.updateSlotWithAreaAndExtra(
                    slot, areaIndex, layer, vertDevAddr, firstVert, flags, secX, secY, secZ, 0
            );
        }

        @Override
        public void writeSlotExtra(int slot, int areaIndex, int layer, long vertDevAddr, int firstVert, int flags,
                                   int secX, int secY, int secZ, int extraW) {
            sectionVertexMetaBuffer.updateSlotWithAreaAndExtra(
                    slot, areaIndex, layer, vertDevAddr, firstVert, flags, secX, secY, secZ, extraW
            );
        }

        @Override
        public void writeFarOverflowSlot(int extSlot, int firstVert5, int firstVert6, int firstVert7) {
            sectionVertexMetaBuffer.updateFarOverflowSlot(extSlot, firstVert5, firstVert6, firstVert7);
        }
    };

    private boolean active = false;
    private boolean sharcRuntimeActive = false;
    private boolean pendingAsReadBarrier = false;
    private boolean tlasAnchorInitialized = false;
    private double tlasAnchorX = 0.0;
    private double tlasAnchorY = 0.0;
    private double tlasAnchorZ = 0.0;
    private ClientLevel lastLevel = null;

    public void init(int framesNum) {
        cleanUp();
        if (!HybridConfig.isRtActive() || framesNum <= 0 || DeviceManager.vkDevice == null) {
            return;
        }
        resetMetaSlots();
        this.coloredGlassBuffer.init(HybridConfig.useRtAsyncBuild());
        this.waterBuffer.init(HybridConfig.useRtAsyncBuild());
        this.sectionVertexMetaBuffer.init(framesNum);
        this.blasPool.setSlotHost(this.slotHost);
        this.blasPool.init(framesNum);
        this.tlasBuilder.init(framesNum);
        this.active = true;
        Initializer.LOGGER.info(
                "[RtAccelerationManager] Initialized (mode={}, radius={}, posFetch={}, omm={}, async={}, caps={})",
                HybridConfig.RT_MODE.name(),
                HybridConfig.RT_RADIUS_CHUNKS,
                HybridConfig.useRtPositionFetch(),
                HybridConfig.useRtOmm(),
                HybridConfig.useRtAsyncBuild(),
                DeviceManager.rtCapabilities.summary()
        );
    }

    public void recreateForFrames(int framesNum) {
        if (!HybridConfig.isRtActive()) {
            cleanUp();
            return;
        }
        if (!this.active) {
            init(framesNum);
            return;
        }
        this.sectionVertexMetaBuffer.recreateForFrames(framesNum);
        this.blasPool.recreateForFrames(framesNum);
        this.tlasBuilder.recreateForFrames(framesNum);
    }

    public void resetWorldState() {
        this.lastLevel = null;
        if (!this.active) {
            return;
        }
        this.blasPool.resetWorldState();
        this.coloredGlassBuffer.clear();
        this.waterBuffer.clear();
        this.areasWithColoredGlass.clear();
        this.areasWithWater.clear();
        this.sectionVertexMetaBuffer.clearAll();
        this.tlasBuilder.resetAnchor();
        this.pendingAsReadBarrier = false;
        this.tlasAnchorInitialized = false;
        this.tlasAnchorX = 0.0;
        this.tlasAnchorY = 0.0;
        this.tlasAnchorZ = 0.0;
        resetMetaSlots();
    }

    public void cleanUp() {
        this.active = false;
        this.sharcRuntimeActive = false;
        this.pendingAsReadBarrier = false;
        this.tlasAnchorInitialized = false;
        this.tlasAnchorX = 0.0;
        this.tlasAnchorY = 0.0;
        this.tlasAnchorZ = 0.0;
        this.lastLevel = null;
        this.tlasBuilder.cleanUp();
        this.blasPool.cleanUp();
        this.coloredGlassBuffer.cleanUp();
        this.waterBuffer.cleanUp();
        this.areasWithColoredGlass.clear();
        this.areasWithWater.clear();
        this.sectionVertexMetaBuffer.cleanUp();
        resetMetaSlots();
    }

    public void onSectionUploaded(
            int areaIndex,
            int inAreaIndex,
            int secX,
            int secY,
            int secZ,
            TerrainRenderType renderType,
            long vertBufId,
            long vertDevAddr,
            long vertBufSize,
            int vertexOffset,
            int vertexCount,
            boolean hasColoredGlass,
            UploadBuffer uploadBuffer
    ) {
        onSectionUploaded(
                areaIndex, inAreaIndex, secX, secY, secZ, renderType,
                vertBufId, vertDevAddr, vertBufSize, vertexOffset, vertexCount,
                (renderType == TerrainRenderType.CUTOUT) ? 0 : vertexCount,
                hasColoredGlass, uploadBuffer
        );
    }

    public void onSectionUploaded(
            int areaIndex,
            int inAreaIndex,
            int secX,
            int secY,
            int secZ,
            TerrainRenderType renderType,
            long vertBufId,
            long vertDevAddr,
            long vertBufSize,
            int vertexOffset,
            int vertexCount,
            int opaqueVertexCount,
            boolean hasColoredGlass,
            UploadBuffer uploadBuffer
    ) {
        if (!this.active || renderType == null || renderType == TerrainRenderType.TRIPWIRE) {
            return;
        }
        if (renderType == TerrainRenderType.TRANSLUCENT) {
            long key = ColoredGlassBlasBuffer.packSectionKey(areaIndex, inAreaIndex);
            boolean uploadedGlass = false;
            if (hasColoredGlass && uploadBuffer != null) {
                long beforeAddr = this.coloredGlassBuffer.getCurrentDeviceAddress();
                ColoredGlassBlasBuffer.Entry entry = this.coloredGlassBuffer.uploadSection(areaIndex, inAreaIndex, uploadBuffer);
                long afterAddr = this.coloredGlassBuffer.getCurrentDeviceAddress();
                if (afterAddr != 0L && beforeAddr != 0L && afterAddr != beforeAddr) {
                    long afterSize = this.coloredGlassBuffer.getCurrentBufferSize();
                    this.blasPool.updatePendingLayerAddress(SectionBlasPool.LAYER_COLORED_GLASS, afterAddr, afterSize);
                    this.sectionVertexMetaBuffer.updateLayerBufferAddress(SectionBlasPool.LAYER_COLORED_GLASS, afterAddr);
                }
                if (entry != null && entry.vertexCount() >= 4) {
                    int firstVert = entry.byteOffset() / RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                    this.blasPool.enqueueBuild(
                            areaIndex,
                            inAreaIndex,
                            secX,
                            secY,
                            secZ,
                            SectionBlasPool.LAYER_COLORED_GLASS,
                            entry.deviceAddress(),
                            this.coloredGlassBuffer.getCurrentBufferSize(),
                            firstVert,
                            entry.vertexCount(),
                            entry.vertexCount(),
                            0x4,
                            entry.packedLocalAabb()
                    );
                    this.areasWithColoredGlass.add(areaIndex);
                    uploadedGlass = true;
                }
            }
            if (!uploadedGlass) {
                this.coloredGlassBuffer.removeSection(key);
                int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, SectionBlasPool.LAYER_COLORED_GLASS);
                releaseMetaSlot(freedSlot);
            }

            boolean uploadedWater = false;
            if (uploadBuffer != null) {
                long beforeWaterAddr = this.waterBuffer.getCurrentDeviceAddress();
                ColoredGlassBlasBuffer.Entry waterEntry = this.waterBuffer.uploadSection(areaIndex, inAreaIndex, uploadBuffer);
                long afterWaterAddr = this.waterBuffer.getCurrentDeviceAddress();
                if (afterWaterAddr != 0L && beforeWaterAddr != 0L && afterWaterAddr != beforeWaterAddr) {
                    long afterWaterSize = this.waterBuffer.getCurrentBufferSize();
                    this.blasPool.updatePendingLayerAddress(SectionBlasPool.LAYER_WATER, afterWaterAddr, afterWaterSize);
                    this.sectionVertexMetaBuffer.updateLayerBufferAddress(SectionBlasPool.LAYER_WATER, afterWaterAddr);
                }
                if (waterEntry != null && waterEntry.vertexCount() >= 4) {
                    int firstWaterVert = waterEntry.byteOffset() / RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                    this.blasPool.enqueueBuild(
                            areaIndex,
                            inAreaIndex,
                            secX,
                            secY,
                            secZ,
                            SectionBlasPool.LAYER_WATER,
                            waterEntry.deviceAddress(),
                            this.waterBuffer.getCurrentBufferSize(),
                            firstWaterVert,
                            waterEntry.vertexCount(),
                            waterEntry.vertexCount(),
                            SectionBlasPool.LAYER_WATER
                    );
                    this.areasWithWater.add(areaIndex);
                    uploadedWater = true;
                }
            }
            if (!uploadedWater) {
                this.waterBuffer.removeSection(key);
                int freedWaterSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, SectionBlasPool.LAYER_WATER);
                releaseMetaSlot(freedWaterSlot);
            }
            return;
        }

        int layer = (renderType == TerrainRenderType.CUTOUT)
                ? SectionBlasPool.LAYER_CUTOUT
                : SectionBlasPool.LAYER_SOLID;
        if (vertDevAddr == 0L || vertexCount < 4) {
            int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, layer);
            releaseMetaSlot(freedSlot);
            return;
        }
        int clampedOpaqueVerts = (layer == SectionBlasPool.LAYER_CUTOUT)
                ? Math.clamp(opaqueVertexCount & ~3, 0, vertexCount)
                : vertexCount;
        int flags = (layer & 0x3) | (hasColoredGlass ? 0x4 : 0);
        this.blasPool.enqueueBuild(
                areaIndex,
                inAreaIndex,
                secX,
                secY,
                secZ,
                layer,
                vertDevAddr,
                vertBufSize,
                vertexOffset,
                vertexCount,
                clampedOpaqueVerts,
                flags
        );
    }

    /**
     * Retires a vertex buffer that async-compute BLAS builds may still be reading, deferring
     * {@link Buffer#scheduleFree()} until the compute timeline has moved past in-flight batches.
     */
    public void deferBufferFree(Buffer buffer) {
        if (buffer == null) {
            return;
        }
        if (this.active) {
            this.blasPool.deferBufferFree(buffer);
        } else {
            buffer.scheduleFree();
        }
    }

    public void onAreaBufferReallocated(int areaIndex, TerrainRenderType renderType, long newVertBufId, long newVertDevAddr, long newVertBufSize) {
        if (!this.active || renderType == null || newVertDevAddr == 0L) {
            return;
        }
        int layer = switch (renderType) {
            case CUTOUT -> SectionBlasPool.LAYER_CUTOUT;
            case SOLID -> SectionBlasPool.LAYER_SOLID;
            default -> -1;
        };
        if (layer < 0) {
            return;
        }
        this.blasPool.updatePendingAreaAddress(areaIndex, layer, newVertDevAddr, newVertBufSize);
        this.sectionVertexMetaBuffer.updateAreaBufferAddress(areaIndex, layer, newVertDevAddr);
    }

    public void onSectionReset(int areaIndex, int inAreaIndex, TerrainRenderType renderType) {
        if (!this.active || renderType == null || renderType == TerrainRenderType.TRIPWIRE) {
            return;
        }
        if (renderType == TerrainRenderType.TRANSLUCENT) {
            long key = ColoredGlassBlasBuffer.packSectionKey(areaIndex, inAreaIndex);
            this.coloredGlassBuffer.removeSection(key);
            releaseMetaSlot(this.blasPool.removeEntry(areaIndex, inAreaIndex, SectionBlasPool.LAYER_COLORED_GLASS));
            this.waterBuffer.removeSection(key);
            releaseMetaSlot(this.blasPool.removeEntry(areaIndex, inAreaIndex, SectionBlasPool.LAYER_WATER));
            return;
        }
        int layer = (renderType == TerrainRenderType.CUTOUT)
                ? SectionBlasPool.LAYER_CUTOUT
                : SectionBlasPool.LAYER_SOLID;
        int freedSlot = this.blasPool.removeEntry(areaIndex, inAreaIndex, layer);
        releaseMetaSlot(freedSlot);
    }

    public void onChunkAreaReleased(int areaIndex) {
        if (!this.active) {
            return;
        }
        // S2: Only scan coloredGlassBuffer/waterBuffer when this area actually uploaded glass/water,
        // and invalidate terrain BLAS entries immediately in O(entries in area) via per-area buckets
        // so freed AreaBuffer device addresses are never retained.
        if (this.areasWithColoredGlass.remove(areaIndex)) {
            this.coloredGlassBuffer.removeArea(areaIndex);
        }
        if (this.areasWithWater.remove(areaIndex)) {
            this.waterBuffer.removeArea(areaIndex);
        }
        this.blasPool.removeAreaEntries(areaIndex, this.releaseSlotConsumer);
    }

    /**
     * Phase 1 (pre-{@code GBUFFER}): builds dirty terrain BLASes and syncs {@link SectionVertexMetaBuffer}.
     * Bracketed under {@link GpuPassProfiler.Pass#RT_AS_BUILD} so {@code GBUFFER} overlaps cleanly.
     */
    public void updateBlas(
            VkCommandBuffer cmd,
            int frameIndex,
            ClientLevel level,
            double camX,
            double camY,
            double camZ
    ) {
        if (!this.active || cmd == null) {
            return;
        }
        if (level != this.lastLevel) {
            if (this.lastLevel != null) {
                resetWorldState();
            }
            this.lastLevel = level;
        }

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RT_AS_BUILD);
        try {
            boolean blasBuiltOnGraphics = this.blasPool.processQueue(cmd, frameIndex, camX, camY, camZ);
            this.sectionVertexMetaBuffer.uploadIfDirty(cmd, frameIndex);
            if (blasBuiltOnGraphics) {
                this.pendingAsReadBarrier = true;
            }
        } finally {
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RT_AS_BUILD);
        }
    }

    /**
     * Phase 2 (post-{@code GBUFFER}, pre-{@code ATMO_LUTS}): builds the 0-lag per-frame TLAS
     * incorporating articulated {@code ModelPart} OBBs captured during {@code GBUFFER} plus
     * first-person player and offscreen fallbacks. Overlaps with {@code ATMO_LUTS} and synchronizes
     * at the existing {@link #recordPendingAsReadBarrier} right before Window A.
     */
    public void buildTlas(
            VkCommandBuffer cmd,
            int frameIndex,
            EntityPartProxyCollector proxyCollector,
            double camX,
            double camY,
            double camZ
    ) {
        if (!this.active || cmd == null) {
            return;
        }
        // SectionBlasPool.recordBatch already emits barrierAsBuildToCompaction (AS_BUILD_WRITE -> AS_BUILD_READ)
        // whenever any BLAS was built or compacted on the graphics queue.
        this.sectionVertexMetaBuffer.uploadIfDirty(cmd, frameIndex);
        boolean tlasBuilt = this.tlasBuilder.build(cmd, frameIndex, this.blasPool, camX, camY, camZ, proxyCollector);
        if (tlasBuilt) {
            this.pendingAsReadBarrier = true;
        }
        this.tlasAnchorX = this.tlasBuilder.getAnchorX();
        this.tlasAnchorY = this.tlasBuilder.getAnchorY();
        this.tlasAnchorZ = this.tlasBuilder.getAnchorZ();
        this.tlasAnchorInitialized = true;
    }

    /**
     * Atomically checks and consumes the deferred {@code AS_BUILD -> COMPUTE | FRAGMENT}
     * read barrier flag so callers can fold the {@code VkMemoryBarrier2} directly into an
     * existing batched {@code vkCmdPipelineBarrier2KHR} (eliminating a mid-window compute drain).
     */
    public boolean consumePendingAsReadBarrier() {
        if (!this.pendingAsReadBarrier) {
            return false;
        }
        this.pendingAsReadBarrier = false;
        return true;
    }

    /**
     * Emits the deferred {@code AS_BUILD -> COMPUTE | FRAGMENT} memory barrier right before Window A
     * so {@code GBUFFER} fragment shaders do not stall on {@code RT_AS_BUILD}.
     */
    public void recordPendingAsReadBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        if (!this.pendingAsReadBarrier || cmd == null) {
            return;
        }
        RtBufferUtil.barrierAsBuildToRead(stack, cmd);
        this.pendingAsReadBarrier = false;
    }

    public boolean isActive() {
        return this.active && HybridConfig.isRtActive();
    }

    public long getAsyncTimelineSemaphore() {
        return (this.active && this.blasPool.isAsyncEnabled())
                ? this.blasPool.getTimelineSemaphore()
                : 0L;
    }

    public long getPendingGraphicsTimelineWaitValue() {
        return this.active ? this.blasPool.getPendingGraphicsTimelineWaitValue() : 0L;
    }

    public void markGraphicsTimelineWaited(long value) {
        if (this.active) {
            this.blasPool.markGraphicsTimelineWaited(value);
        }
    }

    public long getCurrentTlasHandle(int frameIndex) {
        return this.active ? this.tlasBuilder.getCurrentTlasHandle(frameIndex) : 0L;
    }

    public long getCurrentTlasGeneration(int frameIndex) {
        return this.active ? this.tlasBuilder.getCurrentTlasGeneration(frameIndex) : 0L;
    }

    public float getTlasCamOffsetX() {
        return this.tlasBuilder.getCamOffsetX();
    }

    public float getTlasCamOffsetY() {
        return this.tlasBuilder.getCamOffsetY();
    }

    public float getTlasCamOffsetZ() {
        return this.tlasBuilder.getCamOffsetZ();
    }

    public double getTlasAnchorX() {
        return this.tlasAnchorX;
    }

    public double getTlasAnchorY() {
        return this.tlasAnchorY;
    }

    public double getTlasAnchorZ() {
        return this.tlasAnchorZ;
    }

    public boolean isTlasAnchorInitialized() {
        return this.tlasAnchorInitialized;
    }

    public void setSharcRuntimeActive(boolean active) {
        this.sharcRuntimeActive = active;
    }

    public int getRtFlags() {
        if (!isActive()) {
            return 0;
        }
        int flags = RtBufferUtil.RT_FLAG_ACTIVE;
        if (HybridConfig.useRtPositionFetch()) {
            flags |= RtBufferUtil.RT_FLAG_POSITION_FETCH;
        }
        if (this.tlasBuilder.hasNearbyColoredGlass()) {
            flags |= RtBufferUtil.RT_FLAG_HAS_COLORED_GLASS;
        }
        if (HybridConfig.useRtOmm()) {
            flags |= RtBufferUtil.RT_FLAG_USE_OMM;
        }
        if (HybridConfig.isRtFullSun() || HybridConfig.isRtConeSunActive()) {
            flags |= RtBufferUtil.RT_FLAG_FULL_SUN;
        }
        if (HybridConfig.isRtConeSunActive()) {
            flags |= RtBufferUtil.RT_FLAG_SIGMA_SUN;
        }
        if (this.active && this.sharcRuntimeActive) {
            flags |= RtBufferUtil.RT_FLAG_SHARC_ACTIVE;
        }
        if (this.tlasBuilder.hasOpaqueEntities()) {
            flags |= RT_FLAG_HAS_ENTITIES;
        }
        return flags;
    }

    public StorageBuffer getSectionVertexMetaBuffer(int frameIndex) {
        return this.active ? this.sectionVertexMetaBuffer.getBuffer(frameIndex) : null;
    }

    public int getActiveBlasCount() {
        return this.active ? this.blasPool.getActiveEntryCount() : 0;
    }

    public int getEffectiveRtRadius() {
        return this.active ? this.blasPool.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS;
    }

    public int getLastTlasInstanceCount() {
        return this.active ? this.tlasBuilder.getLastInstanceCount() : 0;
    }

    public int getUsedMetaSlots() {
        return this.active ? (SectionVertexMetaBuffer.MAX_SLOTS - this.freeMetaSlotTop) : 0;
    }

    private int acquireNewMetaSlot() {
        if (this.freeMetaSlotTop == 0) {
            return -1;
        }
        int slot = this.freeMetaSlots[--this.freeMetaSlotTop];
        this.slotInUse[slot] = true;
        return slot;
    }

    private void releaseMetaSlot(int slot) {
        if (slot < 0 || slot >= SectionVertexMetaBuffer.MAX_SLOTS || !this.slotInUse[slot]) {
            return;
        }
        this.slotInUse[slot] = false;
        this.sectionVertexMetaBuffer.clearSlot(slot);
        this.freeMetaSlots[this.freeMetaSlotTop++] = slot;
    }

    private void resetMetaSlots() {
        Arrays.fill(this.slotInUse, false);
        this.freeMetaSlotTop = SectionVertexMetaBuffer.MAX_SLOTS;
        for (int i = 0; i < SectionVertexMetaBuffer.MAX_SLOTS; i++) {
            this.freeMetaSlots[i] = SectionVertexMetaBuffer.MAX_SLOTS - 1 - i;
        }
    }
}
