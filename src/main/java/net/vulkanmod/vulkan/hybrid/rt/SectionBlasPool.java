package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.buffer.UploadManager;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.memory.buffer.index.AutoIndexBuffer;
import net.vulkanmod.vulkan.queue.ComputeQueue;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;

import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.Arrays;

import static org.lwjgl.vulkan.KHRAccelerationStructure.*;
import static org.lwjgl.vulkan.KHRRayTracingPositionFetch.VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK12.*;

/**
 * Manages zero-copy terrain triangle BLASes backed by sub-allocated 32 MiB storage pages,
 * distance-sorted build budgeting, 2-frame non-blocking compaction, and optional Phase 0b
 * async builds on {@link ComputeQueue} synchronized via a Vulkan 1.2 timeline semaphore.
 */
public final class SectionBlasPool {

    public static final int LAYER_SOLID = 0;
    public static final int LAYER_CUTOUT = 1;
    public static final int LAYER_COLORED_GLASS = 2;

    public static final int AS_ALIGNMENT = 256;
    public static final long PAGE_SIZE = 32L * 1024L * 1024L;
    public static final long INITIAL_SCRATCH_SIZE = 16L * 1024L * 1024L;
    public static final int MAX_PENDING_COMPACT = 64;
    public static final int MAX_BLAS_BUILDS_PER_FRAME = 8;
    public static final int MAX_COMPACTIONS_PER_FRAME = 16;
    public static final int MAX_ENTRIES = 16384;
    public static final int INVALID_ENTRY = -1;
    private static final double COMPACT_RATIO_THRESHOLD = 0.90;
    private static final int MAX_PAGES = 64;
    private static final int MAX_ASYNC_DEFERRED_DESTROYS = 4096;
    /** Completely empty 32 MiB pages kept resident as warm hysteresis (F-05 VRAM ratchet). */
    private static final int WARM_PAGES = 2;
    private static final int PAGE_RECLAIM_INTERVAL_FRAMES = 60;
    private static final int MAX_PAGE_RECLAIMS_PER_PASS = 2;
    /** Buffers read by async compute BLAS builds, retired only after the compute timeline passes. */
    private static final int MAX_DEFERRED_BUFFER_FREES = 256;
    /** Entries beyond {@code RT_RADIUS_CHUNKS + EVICT_MARGIN} are evicted to the dormant table (F-10). */
    private static final int EVICT_MARGIN_CHUNKS = 3;
    /** Dormant sections within {@code RT_RADIUS_CHUNKS + RESTORE_MARGIN} are re-queued (hysteresis). */
    private static final int RESTORE_MARGIN_CHUNKS = 2;
    private static final int RESIDENCY_RETRY_FRAMES = 30;
    private static final int DORMANT_INITIAL_CAPACITY = 16384;
    private static final int DORMANT_MAX_CAPACITY = 1 << 18;

    /**
     * Owner of {@link SectionVertexMetaBuffer} slots ({@link RtAccelerationManager}). Lets the pool
     * release/re-acquire meta slots when evicting/restoring out-of-radius sections without allocation.
     */
    public interface SlotHost {
        /** @return a free meta slot or {@code -1} if saturated */
        int acquireSlot();

        void releaseSlot(int slot);

        void writeSlot(int slot, int areaIndex, int layer, long vertDevAddr, int firstVert, int flags,
                       int secX, int secY, int secZ);
    }

    private static final int AS_STORAGE_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int SCRATCH_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    private static final class AsPage {
        final Buffer buffer;
        final long size;
        long[] freeOffsets = new long[256];
        long[] freeSizes = new long[256];
        int freeCount = 1;

        AsPage(Buffer buffer, long size) {
            this.buffer = buffer;
            this.size = size;
            this.freeOffsets[0] = 0L;
            this.freeSizes[0] = size;
        }

        boolean isEmpty() {
            return this.freeCount == 1 && this.freeOffsets[0] == 0L && this.freeSizes[0] == this.size;
        }

        long alloc(long reqSize) {
            long aligned = RtBufferUtil.alignUp(reqSize, AS_ALIGNMENT);
            for (int i = 0; i < this.freeCount; i++) {
                long blockSize = this.freeSizes[i];
                if (blockSize >= aligned) {
                    long offset = this.freeOffsets[i];
                    if (blockSize == aligned) {
                        int rem = this.freeCount - i - 1;
                        if (rem > 0) {
                            System.arraycopy(this.freeOffsets, i + 1, this.freeOffsets, i, rem);
                            System.arraycopy(this.freeSizes, i + 1, this.freeSizes, i, rem);
                        }
                        this.freeCount--;
                    } else {
                        this.freeOffsets[i] = offset + aligned;
                        this.freeSizes[i] = blockSize - aligned;
                    }
                    return offset;
                }
            }
            return -1L;
        }

        void free(long offset, long size) {
            long aligned = RtBufferUtil.alignUp(size, AS_ALIGNMENT);
            if (aligned <= 0L) {
                return;
            }
            int idx = 0;
            while (idx < this.freeCount && this.freeOffsets[idx] < offset) {
                idx++;
            }
            boolean mergedPrev = false;
            if (idx > 0 && this.freeOffsets[idx - 1] + this.freeSizes[idx - 1] == offset) {
                this.freeSizes[idx - 1] += aligned;
                mergedPrev = true;
            }
            boolean mergedNext = false;
            if (idx < this.freeCount && offset + aligned == this.freeOffsets[idx]) {
                if (mergedPrev) {
                    this.freeSizes[idx - 1] += this.freeSizes[idx];
                    int rem = this.freeCount - idx - 1;
                    if (rem > 0) {
                        System.arraycopy(this.freeOffsets, idx + 1, this.freeOffsets, idx, rem);
                        System.arraycopy(this.freeSizes, idx + 1, this.freeSizes, idx, rem);
                    }
                    this.freeCount--;
                } else {
                    this.freeOffsets[idx] = offset;
                    this.freeSizes[idx] += aligned;
                }
                mergedNext = true;
            }
            if (!mergedPrev && !mergedNext) {
                if (this.freeCount == this.freeOffsets.length) {
                    this.freeOffsets = Arrays.copyOf(this.freeOffsets, this.freeOffsets.length * 2);
                    this.freeSizes = Arrays.copyOf(this.freeSizes, this.freeSizes.length * 2);
                }
                int rem = this.freeCount - idx;
                if (rem > 0) {
                    System.arraycopy(this.freeOffsets, idx, this.freeOffsets, idx + 1, rem);
                    System.arraycopy(this.freeSizes, idx, this.freeSizes, idx + 1, rem);
                }
                this.freeOffsets[idx] = offset;
                this.freeSizes[idx] = aligned;
                this.freeCount++;
            }
        }
    }

    private final Long2IntOpenHashMap keyToEntry = new Long2IntOpenHashMap(4096);
    private final AsPage[] pages = new AsPage[MAX_PAGES];
    private int pageCount = 0;

    private Buffer scratchBuffer;
    private long scratchSize = 0L;
    private long compactQueryPool = VK_NULL_HANDLE;
    private boolean compactQueryPoolInitialized = false;
    private boolean asyncEnabled = false;
    private boolean concurrentSharing = false;
    private boolean initialized = false;
    private boolean loggedOversizedSection = false;
    private boolean loggedOutOfBoundsSlice = false;
    private boolean loggedFirstBuild = false;
    private boolean loggedSnormUnsupported = false;
    private int epoch = 0;
    private long frameCounter = 0L;
    private long blasChangeGen = 1L;
    private int lastCamSecX = 0;
    private int lastCamSecZ = 0;
    private boolean lastCamSecValid = false;
    private long earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
    private long latestInRadiusFirstBuildTimeline = 0L;
    private SlotHost slotHost;
    private boolean residencyValid = false;
    private int residencyCamSecX = 0;
    private int residencyCamSecZ = 0;
    private int lastResidencyRadius = -1;
    private long lastResidencyFrame = 0L;
    private boolean loggedDormantFull = false;

    // Async compute resources (Phase 0b)
    private long asyncCommandPool = VK_NULL_HANDLE;
    private VkCommandBuffer[] asyncCmdBuffers;
    private long[] asyncFences;
    private long[] asyncSlotTimelines;
    private long timelineSemaphore = VK_NULL_HANDLE;
    private long nextTimelineValue = 1L;
    private long lastSubmittedTimelineValue = 0L;
    private long completedTimelineValue = 0L;
    private int framesNum = 0;
    // Timeline signaled by UploadManager on every TransferQueue upload batch; waited by the async
    // compute BLAS submit at ACCELERATION_STRUCTURE_BUILD (replaces the CPU waitFences() stall).
    private long uploadTimelineSemaphore = VK_NULL_HANDLE;

    // Buffers (scratch, reallocated/released terrain AreaBuffers, reclaimed AS pages) that async compute
    // may still read: retired via scheduleFree() only once the compute timeline reaches dbTimeline.
    private final Buffer[] dbBuffer = new Buffer[MAX_DEFERRED_BUFFER_FREES];
    private final long[] dbTimeline = new long[MAX_DEFERRED_BUFFER_FREES];
    private int dbCount = 0;

    // Dormant (evicted / not-yet-resident) section layers: keep the latest vertex slice so sections
    // re-entering RT radius are re-queued without a chunk rebuild. SoA, grown only on demand.
    private final Long2IntOpenHashMap keyToDormant = new Long2IntOpenHashMap(DORMANT_INITIAL_CAPACITY);
    private long[] dormantKey = new long[DORMANT_INITIAL_CAPACITY];
    private long[] dormantVertDevAddr = new long[DORMANT_INITIAL_CAPACITY];
    private long[] dormantVertBufSize = new long[DORMANT_INITIAL_CAPACITY];
    private int[] dormantSecX = new int[DORMANT_INITIAL_CAPACITY];
    private int[] dormantSecY = new int[DORMANT_INITIAL_CAPACITY];
    private int[] dormantSecZ = new int[DORMANT_INITIAL_CAPACITY];
    private int[] dormantFirstVert = new int[DORMANT_INITIAL_CAPACITY];
    private int[] dormantVertCount = new int[DORMANT_INITIAL_CAPACITY];
    private byte[] dormantFlags = new byte[DORMANT_INITIAL_CAPACITY];
    private int dormantCount = 0;

    // Deferred async AS destroy ring
    private final long[] ddTimeline = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddHandle = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final int[] ddPage = new int[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddOffset = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddSize = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final boolean[] ddActive = new boolean[MAX_ASYNC_DEFERRED_DESTROYS];

    // Entry arrays (SoA for zero GC allocation)
    private final long[] entryKey = new long[MAX_ENTRIES];
    private final int[] entryAreaIndex = new int[MAX_ENTRIES];
    private final int[] entryInAreaIndex = new int[MAX_ENTRIES];
    private final int[] entryLayer = new int[MAX_ENTRIES];
    private final int[] entrySecX = new int[MAX_ENTRIES];
    private final int[] entrySecY = new int[MAX_ENTRIES];
    private final int[] entrySecZ = new int[MAX_ENTRIES];
    private final int[] entrySlot = new int[MAX_ENTRIES];
    private final byte[] entryMetaFlags = new byte[MAX_ENTRIES];

    private final long[] entryAsHandle = new long[MAX_ENTRIES];
    private final long[] entryAsDevAddr = new long[MAX_ENTRIES];
    private final int[] entryPageIdx = new int[MAX_ENTRIES];
    private final long[] entryPageOffset = new long[MAX_ENTRIES];
    private final long[] entryAsSize = new long[MAX_ENTRIES];
    private final long[] entryReadyTimeline = new long[MAX_ENTRIES];
    private final long[] entryGen = new long[MAX_ENTRIES];

    // Pending async replacement BLAS (avoids 1-frame flicker on chunk rebuilds)
    private final long[] pendingNewHandle = new long[MAX_ENTRIES];
    private final long[] pendingNewDevAddr = new long[MAX_ENTRIES];
    private final int[] pendingNewPageIdx = new int[MAX_ENTRIES];
    private final long[] pendingNewOffset = new long[MAX_ENTRIES];
    private final long[] pendingNewSize = new long[MAX_ENTRIES];
    private final long[] pendingNewTimeline = new long[MAX_ENTRIES];
    private final long[] pendingNewGen = new long[MAX_ENTRIES];
    private final int[] pendingPromoteList = new int[MAX_ENTRIES];
    private final boolean[] entryInPromoteList = new boolean[MAX_ENTRIES];
    private int pendingPromoteCount = 0;

    private final long[] pendingVertDevAddr = new long[MAX_ENTRIES];
    private final long[] pendingVertBufSize = new long[MAX_ENTRIES];
    private final int[] pendingFirstVert = new int[MAX_ENTRIES];
    private final int[] pendingVertCount = new int[MAX_ENTRIES];

    private final boolean[] entryActive = new boolean[MAX_ENTRIES];
    private final boolean[] entryQueuedDirty = new boolean[MAX_ENTRIES];
    private final int[] entryActiveListPos = new int[MAX_ENTRIES];
    private final int[] entryDirtyPos = new int[MAX_ENTRIES];

    private final int[] freeEntries = new int[MAX_ENTRIES];
    private int freeEntryTop = 0;

    private final int[] activeEntries = new int[MAX_ENTRIES];
    private int activeEntryCount = 0;

    private final int[] dirtyEntries = new int[MAX_ENTRIES];
    private int dirtyCount = 0;

    // Reusable per-frame selection scratch arrays
    private final int[] selectedBuildIndices = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final double[] selectedBuildDistSq = new double[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] selectedCompactSlots = new int[MAX_COMPACTIONS_PER_FRAME];
    private final long[] selectedCompactSizes = new long[MAX_COMPACTIONS_PER_FRAME];
    private final int[] batchBuiltEntries = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] batchCompactQueries = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltHandles = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] batchBuiltPages = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltOffsets = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltSizes = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltGens = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] tempAreaRemoveEntries = new int[4096];

    // Compaction ring
    private final int[] pcEntryIdx = new int[MAX_PENDING_COMPACT];
    private final long[] pcGen = new long[MAX_PENDING_COMPACT];
    private final long[] pcUncompactedHandle = new long[MAX_PENDING_COMPACT];
    private final int[] pcUncompactedPageIdx = new int[MAX_PENDING_COMPACT];
    private final long[] pcUncompactedOffset = new long[MAX_PENDING_COMPACT];
    private final long[] pcUncompactedSize = new long[MAX_PENDING_COMPACT];
    private final long[] pcBuildFrame = new long[MAX_PENDING_COMPACT];
    private final long[] pcReadyTimeline = new long[MAX_PENDING_COMPACT];
    private final boolean[] pcActive = new boolean[MAX_PENDING_COMPACT];
    private int pcAllocCursor = 0;

    public SectionBlasPool() {
        this.keyToEntry.defaultReturnValue(INVALID_ENTRY);
        this.keyToDormant.defaultReturnValue(-1);
        resetEntryArrays();
    }

    public void setSlotHost(SlotHost host) {
        this.slotHost = host;
    }

    public static long packKey(int areaIndex, int inAreaIndex, int layer) {
        return (((long) areaIndex & 0xFFFFFFFFL) << 20)
                | (((long) inAreaIndex & 0xFFFFL) << 4)
                | (layer & 0xFL);
    }

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0 || DeviceManager.vkDevice == null || !DeviceManager.rayQuerySupported) {
            return;
        }
        this.framesNum = framesNum;
        this.asyncEnabled = HybridConfig.useRtAsyncBuild();
        this.concurrentSharing = this.asyncEnabled;
        this.scratchSize = INITIAL_SCRATCH_SIZE;
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtBlasScratch",
                this.scratchSize,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );
        createCompactQueryPool();
        if (this.asyncEnabled) {
            initAsyncResources(framesNum);
        }
        this.initialized = true;
        this.epoch++;
        this.lastCamSecValid = false;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.blasChangeGen++;
    }

    public void recreateForFrames(int framesNum) {
        if (!this.initialized) {
            init(framesNum);
            return;
        }
        boolean wantAsync = HybridConfig.useRtAsyncBuild();
        if (wantAsync != this.asyncEnabled || framesNum != this.framesNum) {
            init(framesNum);
        }
    }

    public void resetWorldState() {
        if (this.asyncEnabled) {
            waitAsyncQueueIdle();
            pollAsyncTimeline();
            drainAsyncDeferredDestroys();
        }
        // Compute queue is idle (or never used): every deferred buffer can follow the graphics frame ring.
        flushAllDeferredBufferFrees();
        clearDormant();
        for (int i = 0; i < MAX_ASYNC_DEFERRED_DESTROYS; i++) {
            if (this.ddActive[i]) {
                scheduleGraphicsDeferredDestroy(this.ddHandle[i], this.ddPage[i], this.ddOffset[i], this.ddSize[i]);
                this.ddHandle[i] = VK_NULL_HANDLE;
                this.ddActive[i] = false;
            }
        }
        for (int i = 0; i < this.activeEntryCount; i++) {
            int e = this.activeEntries[i];
            scheduleDestroyEntryAs(e, 0L);
            if (this.pendingNewHandle[e] != VK_NULL_HANDLE) {
                destroyAsImmediate(this.pendingNewHandle[e], this.pendingNewPageIdx[e], this.pendingNewOffset[e], this.pendingNewSize[e]);
                this.pendingNewHandle[e] = VK_NULL_HANDLE;
            }
        }
        for (int q = 0; q < MAX_PENDING_COMPACT; q++) {
            this.pcActive[q] = false;
        }
        // Increment epoch before reclaiming pages so earlier deferred AS-destroy frame ops
        // do not mutate the reset page table, and schedule buffer frees via addFrameOp AFTER
        // all vkDestroyAccelerationStructureKHR ops above so Vulkan destruction order holds.
        this.epoch++;
        for (int i = 0; i < this.pageCount; i++) {
            AsPage page = this.pages[i];
            if (page != null && page.buffer != null) {
                long bufId = page.buffer.getId();
                long alloc = page.buffer.getAllocation();
                MemoryManager.getInstance().addFrameOp(() -> MemoryManager.freeBuffer(bufId, alloc));
            }
            this.pages[i] = null;
        }
        this.pageCount = 0;
        this.keyToEntry.clear();
        resetEntryArrays();
        this.lastCamSecValid = false;
        this.residencyValid = false;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.blasChangeGen++;
    }

    /**
     * Enqueues or updates a section layer BLAS build. Sections beyond
     * {@code RT_RADIUS_CHUNKS + EVICT_MARGIN_CHUNKS} (or arriving while {@link #MAX_ENTRIES} is
     * saturated) are parked in the dormant table and re-queued by {@link #updateResidency()}.
     *
     * @param metaFlags {@link SectionVertexMetaBuffer} flags written for the assigned slot
     * @return the assigned {@link SectionVertexMetaBuffer} slot, or {@code -1}
     */
    public int enqueueBuild(
            int areaIndex,
            int inAreaIndex,
            int secX,
            int secY,
            int secZ,
            int layer,
            long vertDevAddr,
            long vertBufSize,
            int firstVert,
            int vertCount,
            int metaFlags
    ) {
        if (!this.initialized || vertDevAddr == 0L || vertCount < 4 || (vertCount & 3) != 0) {
            return INVALID_ENTRY;
        }
        long key = packKey(areaIndex, inAreaIndex, layer);
        int e = this.keyToEntry.get(key);
        if (e == INVALID_ENTRY) {
            if (isSectionBeyondEvictRadius(secX, secZ) || this.freeEntryTop == 0) {
                storeDormant(key, secX, secY, secZ, vertDevAddr, vertBufSize, firstVert, vertCount, metaFlags);
                return INVALID_ENTRY;
            }
            removeDormant(key);
            e = activateEntry(key, areaIndex, inAreaIndex, layer);
        }
        return assignSlotAndQueue(e, secX, secY, secZ, vertDevAddr, vertBufSize, firstVert, vertCount, metaFlags);
    }

    private int activateEntry(long key, int areaIndex, int inAreaIndex, int layer) {
        int e = this.freeEntries[--this.freeEntryTop];
        this.keyToEntry.put(key, e);
        this.entryKey[e] = key;
        this.entryAreaIndex[e] = areaIndex;
        this.entryInAreaIndex[e] = inAreaIndex;
        this.entryLayer[e] = layer;
        this.entrySlot[e] = -1;
        this.entryActive[e] = true;
        this.entryActiveListPos[e] = this.activeEntryCount;
        this.activeEntries[this.activeEntryCount++] = e;
        this.entryAsHandle[e] = VK_NULL_HANDLE;
        this.entryAsDevAddr[e] = 0L;
        this.entryPageIdx[e] = -1;
        this.entryReadyTimeline[e] = 0L;
        this.pendingNewHandle[e] = VK_NULL_HANDLE;
        return e;
    }

    private int assignSlotAndQueue(int e, int secX, int secY, int secZ, long vertDevAddr, long vertBufSize,
                                   int firstVert, int vertCount, int metaFlags) {
        int slot = this.entrySlot[e];
        if (slot < 0 && this.slotHost != null) {
            slot = this.slotHost.acquireSlot();
            this.entrySlot[e] = slot;
        }
        this.entrySecX[e] = secX;
        this.entrySecY[e] = secY;
        this.entrySecZ[e] = secZ;
        this.entryMetaFlags[e] = (byte) metaFlags;
        this.pendingVertDevAddr[e] = vertDevAddr;
        this.pendingVertBufSize[e] = vertBufSize;
        this.pendingFirstVert[e] = firstVert;
        this.pendingVertCount[e] = vertCount;
        this.entryGen[e]++;

        markEntryDirty(e);
        if (slot >= 0 && this.slotHost != null) {
            this.slotHost.writeSlot(slot, this.entryAreaIndex[e], this.entryLayer[e], vertDevAddr, firstVert,
                    metaFlags, secX, secY, secZ);
        }
        return slot;
    }

    public int getSlotForKey(int areaIndex, int inAreaIndex, int layer) {
        int e = this.keyToEntry.get(packKey(areaIndex, inAreaIndex, layer));
        return e != INVALID_ENTRY ? this.entrySlot[e] : -1;
    }

    public void updatePendingAreaAddress(int areaIndex, int layer, long newVertDevAddr, long newVertBufSize) {
        if (newVertDevAddr == 0L) {
            return;
        }
        // Update ALL active entries (not only dirty ones): pending* is the source of truth when an entry is
        // evicted to the dormant table, so it must never keep the retired AreaBuffer address.
        for (int i = 0; i < this.activeEntryCount; i++) {
            int e = this.activeEntries[i];
            if (this.entryAreaIndex[e] == areaIndex && this.entryLayer[e] == layer) {
                this.pendingVertDevAddr[e] = newVertDevAddr;
                this.pendingVertBufSize[e] = newVertBufSize;
            }
        }
        for (int d = 0; d < this.dormantCount; d++) {
            long key = this.dormantKey[d];
            if (unpackKeyArea(key) == areaIndex && unpackKeyLayer(key) == layer) {
                this.dormantVertDevAddr[d] = newVertDevAddr;
                this.dormantVertBufSize[d] = newVertBufSize;
            }
        }
    }

    public void updatePendingLayerAddress(int layer, long newVertDevAddr, long newVertBufSize) {
        if (newVertDevAddr == 0L) {
            return;
        }
        for (int i = 0; i < this.activeEntryCount; i++) {
            int e = this.activeEntries[i];
            if (this.entryLayer[e] == layer) {
                this.pendingVertDevAddr[e] = newVertDevAddr;
                this.pendingVertBufSize[e] = newVertBufSize;
            }
        }
        for (int d = 0; d < this.dormantCount; d++) {
            if (unpackKeyLayer(this.dormantKey[d]) == layer) {
                this.dormantVertDevAddr[d] = newVertDevAddr;
                this.dormantVertBufSize[d] = newVertBufSize;
            }
        }
    }

    /**
     * Removes a single {@code (areaIndex, inAreaIndex, layer)} entry and returns its meta slot (or {@code -1}).
     */
    public int removeEntry(int areaIndex, int inAreaIndex, int layer) {
        long key = packKey(areaIndex, inAreaIndex, layer);
        removeDormant(key);
        int e = this.keyToEntry.remove(key);
        if (e == INVALID_ENTRY) {
            return -1;
        }
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        return freedSlot;
    }

    public void removeAreaEntries(int areaIndex, java.util.function.IntConsumer freedSlotCallback) {
        for (int d = this.dormantCount - 1; d >= 0; d--) {
            if (unpackKeyArea(this.dormantKey[d]) == areaIndex) {
                removeDormantAt(d);
            }
        }
        int count = 0;
        for (int i = 0; i < this.activeEntryCount; i++) {
            int e = this.activeEntries[i];
            if (this.entryAreaIndex[e] == areaIndex) {
                if (count == this.tempAreaRemoveEntries.length) {
                    break;
                }
                this.tempAreaRemoveEntries[count++] = e;
            }
        }
        for (int i = 0; i < count; i++) {
            int e = this.tempAreaRemoveEntries[i];
            if (!this.entryActive[e]) {
                continue;
            }
            this.keyToEntry.remove(this.entryKey[e]);
            int freedSlot = this.entrySlot[e];
            deactivateEntry(e);
            if (freedSlotCallback != null && freedSlot >= 0) {
                freedSlotCallback.accept(freedSlot);
            }
        }
    }

    public boolean processQueue(VkCommandBuffer graphicsCmd, int frameIndex, double camX, double camY, double camZ) {
        if (!this.initialized || DeviceManager.vkDevice == null) {
            return false;
        }
        this.frameCounter++;
        this.lastCamSecX = Math.floorDiv((int) Math.floor(camX), 16);
        this.lastCamSecZ = Math.floorDiv((int) Math.floor(camZ), 16);
        this.lastCamSecValid = true;

        if (this.asyncEnabled) {
            pollAsyncTimeline();
            promoteCompletedAsyncBuilds();
            drainAsyncDeferredDestroys();
            drainDeferredBufferFrees();
        }

        updateResidency();
        if ((this.frameCounter % PAGE_RECLAIM_INTERVAL_FRAMES) == 0L) {
            reclaimEmptyPages();
        }

        if (!DeviceManager.rtCapabilities.snormVertexSupported()) {
            if (!this.loggedSnormUnsupported) {
                Initializer.LOGGER.warn("[SectionBlasPool] VK_FORMAT_R16G16B16A16_SNORM AS vertex format unsupported; skipping terrain BLAS builds");
                this.loggedSnormUnsupported = true;
            }
            return false;
        }

        // Gather ready compactions (non-blocking query readback after >= 2 frames)
        int compactCount = gatherReadyCompactions();

        // Select up to MAX_BLAS_BUILDS_PER_FRAME closest dirty entries
        int buildCount = selectClosestDirtyBuilds(camX, camY, camZ);

        if (compactCount == 0 && buildCount == 0) {
            return false;
        }

        if (this.asyncEnabled) {
            recordAndSubmitAsyncBatch(frameIndex, compactCount, buildCount);
            return false;
        } else {
            return recordBatch(graphicsCmd, compactCount, buildCount, 0L);
        }
    }

    public int getActiveEntryCount() {
        return this.activeEntryCount;
    }

    public int getActiveEntryIndex(int listPos) {
        return this.activeEntries[listPos];
    }

    public boolean isEntryReady(int e) {
        if (!this.entryActive[e] || this.entryAsHandle[e] == VK_NULL_HANDLE || this.entryAsDevAddr[e] == 0L) {
            return false;
        }
        return !this.asyncEnabled || this.entryReadyTimeline[e] <= this.completedTimelineValue;
    }

    public long getEntryAsDevAddr(int e) {
        return this.entryAsDevAddr[e];
    }

    public int getEntryLayer(int e) {
        return this.entryLayer[e];
    }

    public int getEntrySecX(int e) {
        return this.entrySecX[e];
    }

    public int getEntrySecY(int e) {
        return this.entrySecY[e];
    }

    public int getEntrySecZ(int e) {
        return this.entrySecZ[e];
    }

    public int getEntrySlot(int e) {
        return this.entrySlot[e];
    }

    public boolean isAsyncEnabled() {
        return this.asyncEnabled;
    }

    public long getTimelineSemaphore() {
        return this.timelineSemaphore;
    }

    public long getCompletedTimelineValue() {
        return this.completedTimelineValue;
    }

    public long getChangeGeneration() {
        return this.blasChangeGen;
    }

    public int getDormantEntryCount() {
        return this.dormantCount;
    }

    public int getActivePageCount() {
        int n = 0;
        for (int i = 0; i < this.pageCount; i++) {
            if (this.pages[i] != null) {
                n++;
            }
        }
        return n;
    }

    /**
     * Retires a buffer that async compute BLAS builds may still be reading (e.g., a reallocated or
     * released terrain {@code AreaBuffer}, or a grown scratch buffer). When async compute is in flight,
     * queues the buffer behind the latest submitted compute timeline value and forwards it to
     * {@link Buffer#scheduleFree()} only after the compute queue has moved past that epoch.
     */
    public void deferBufferFree(Buffer buffer) {
        deferBufferFree(buffer, this.lastSubmittedTimelineValue);
    }

    private void deferBufferFree(Buffer buffer, long requiredTimeline) {
        if (buffer == null) {
            return;
        }
        if (!this.asyncEnabled || requiredTimeline <= this.completedTimelineValue) {
            buffer.scheduleFree();
            return;
        }
        if (this.dbCount >= MAX_DEFERRED_BUFFER_FREES) {
            waitAsyncQueueIdle();
            pollAsyncTimeline();
            drainDeferredBufferFrees();
            if (requiredTimeline <= this.completedTimelineValue || this.dbCount >= MAX_DEFERRED_BUFFER_FREES) {
                buffer.scheduleFree();
                return;
            }
        }
        this.dbBuffer[this.dbCount] = buffer;
        this.dbTimeline[this.dbCount] = requiredTimeline;
        this.dbCount++;
    }

    private void drainDeferredBufferFrees() {
        int i = 0;
        while (i < this.dbCount) {
            if (this.dbTimeline[i] <= this.completedTimelineValue) {
                Buffer buf = this.dbBuffer[i];
                int last = --this.dbCount;
                this.dbBuffer[i] = this.dbBuffer[last];
                this.dbTimeline[i] = this.dbTimeline[last];
                this.dbBuffer[last] = null;
                this.dbTimeline[last] = 0L;
                if (buf != null) {
                    buf.scheduleFree();
                }
            } else {
                i++;
            }
        }
    }

    private void flushAllDeferredBufferFrees() {
        for (int i = 0; i < this.dbCount; i++) {
            if (this.dbBuffer[i] != null) {
                this.dbBuffer[i].scheduleFree();
                this.dbBuffer[i] = null;
            }
            this.dbTimeline[i] = 0L;
        }
        this.dbCount = 0;
    }

    public void cleanUp() {
        if (this.asyncEnabled) {
            waitAsyncQueueIdle();
        }
        this.initialized = false;
        this.epoch++;

        if (DeviceManager.vkDevice != null) {
            for (int i = 0; i < this.activeEntryCount; i++) {
                int e = this.activeEntries[i];
                if (this.entryAsHandle[e] != VK_NULL_HANDLE) {
                    vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.entryAsHandle[e], null);
                    this.entryAsHandle[e] = VK_NULL_HANDLE;
                }
                if (this.pendingNewHandle[e] != VK_NULL_HANDLE) {
                    vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.pendingNewHandle[e], null);
                    this.pendingNewHandle[e] = VK_NULL_HANDLE;
                }
            }
            for (int i = 0; i < MAX_ASYNC_DEFERRED_DESTROYS; i++) {
                if (this.ddActive[i] && this.ddHandle[i] != VK_NULL_HANDLE) {
                    vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.ddHandle[i], null);
                    this.ddHandle[i] = VK_NULL_HANDLE;
                }
                this.ddActive[i] = false;
            }
            if (this.compactQueryPool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(DeviceManager.vkDevice, this.compactQueryPool, null);
                this.compactQueryPool = VK_NULL_HANDLE;
            }
            this.compactQueryPoolInitialized = false;
            destroyAsyncResources();
        }

        for (int i = 0; i < this.pageCount; i++) {
            if (this.pages[i] != null && this.pages[i].buffer != null) {
                this.pages[i].buffer.scheduleFree();
            }
            this.pages[i] = null;
        }
        this.pageCount = 0;

        if (this.scratchBuffer != null) {
            this.scratchBuffer.scheduleFree();
            this.scratchBuffer = null;
        }
        this.scratchSize = 0L;
        flushAllDeferredBufferFrees();
        clearDormant();

        this.keyToEntry.clear();
        resetEntryArrays();
        for (int q = 0; q < MAX_PENDING_COMPACT; q++) {
            this.pcActive[q] = false;
        }
        this.lastSubmittedTimelineValue = 0L;
        this.asyncEnabled = false;
        this.lastCamSecValid = false;
        this.residencyValid = false;
        this.lastResidencyRadius = -1;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.blasChangeGen++;
    }

    private void recordAndSubmitAsyncBatch(int frameIndex, int compactCount, int buildCount) {
        if (this.asyncCommandPool == VK_NULL_HANDLE || this.asyncCmdBuffers == null || this.timelineSemaphore == VK_NULL_HANDLE) {
            return;
        }
        int slot = frameIndex % this.framesNum;
        boolean busy = this.completedTimelineValue < this.lastSubmittedTimelineValue
                || this.completedTimelineValue < this.asyncSlotTimelines[slot]
                || vkGetFenceStatus(DeviceManager.vkDevice, this.asyncFences[slot]) != VK_SUCCESS;
        if (busy) {
            // Re-queue selected builds so they run once compute queue catches up.
            for (int i = 0; i < buildCount; i++) {
                int e = this.selectedBuildIndices[i];
                if (this.entryActive[e]) {
                    markEntryDirty(e);
                }
            }
            return;
        }

        // F-02: GPU-wait on TransferQueue vertex/index uploads via the Vulkan 1.2 upload timeline
        // semaphore instead of a CPU Synchronization.INSTANCE.waitFences() stall.
        long waitUploadSem = VK_NULL_HANDLE;
        long waitUploadVal = 0L;
        if (this.uploadTimelineSemaphore != VK_NULL_HANDLE && UploadManager.INSTANCE != null) {
            if (UploadManager.INSTANCE.hasPendingUploads()) {
                UploadManager.INSTANCE.flushForAsyncCompute();
            }
            if (UploadManager.INSTANCE.getRtUploadTimeline() == this.uploadTimelineSemaphore) {
                waitUploadVal = UploadManager.INSTANCE.getRtUploadTimelineValue();
                if (waitUploadVal > 0L) {
                    waitUploadSem = this.uploadTimelineSemaphore;
                }
            }
        } else {
            Synchronization.INSTANCE.waitFences();
        }

        VkCommandBuffer cmd = this.asyncCmdBuffers[slot];
        long fence = this.asyncFences[slot];
        long signalValue = this.nextTimelineValue++;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            Vulkan.checkResult(vkBeginCommandBuffer(cmd, beginInfo), "Failed to begin async RT BLAS command buffer");

            recordBatch(cmd, compactCount, buildCount, signalValue);

            Vulkan.checkResult(vkEndCommandBuffer(cmd), "Failed to end async RT BLAS command buffer");
            vkResetFences(DeviceManager.vkDevice, fence);

            VkTimelineSemaphoreSubmitInfo timelineInfo = VkTimelineSemaphoreSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
                    .pSignalSemaphoreValues(stack.longs(signalValue));

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pNext(timelineInfo.address())
                    .pCommandBuffers(stack.pointers(cmd))
                    .pSignalSemaphores(stack.longs(this.timelineSemaphore));

            if (waitUploadSem != VK_NULL_HANDLE) {
                timelineInfo.pWaitSemaphoreValues(stack.longs(waitUploadVal));
                submitInfo.waitSemaphoreCount(1)
                        .pWaitSemaphores(stack.longs(waitUploadSem))
                        .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR));
            }

            ComputeQueue computeQueue = DeviceManager.getComputeQueue();
            int res = vkQueueSubmit(computeQueue.vkQueue(), submitInfo, fence);
            Vulkan.checkResult(res, "Failed to submit async RT BLAS build batch");
            this.asyncSlotTimelines[slot] = signalValue;
            this.lastSubmittedTimelineValue = signalValue;
        }
    }

    private boolean recordBatch(VkCommandBuffer cmd, int compactCount, int buildCount, long timelineValue) {
        IndexBuffer quadIdxBuf = Renderer.getDrawer() != null
                ? Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer()
                : null;
        long indexDevAddr = (quadIdxBuf != null) ? quadIdxBuf.getDeviceAddress() : 0L;

        int buildFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        if (HybridConfig.useRtPositionFetch()) {
            buildFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
        }
        long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());

        try (MemoryStack stack = MemoryStack.stackPush()) {
            // 1. Execute ready compactions first
            int executedCompactions = 0;
            boolean anyInRadiusChanged = false;
            for (int i = 0; i < compactCount; i++) {
                int q = this.selectedCompactSlots[i];
                long compactedSize = this.selectedCompactSizes[i];
                int e = this.pcEntryIdx[q];
                long srcHandle = this.pcUncompactedHandle[q];
                if (!this.entryActive[e] || this.entryGen[e] != this.pcGen[q] || this.entryAsHandle[e] != srcHandle) {
                    this.pcActive[q] = false;
                    continue;
                }
                int srcPage = this.pcUncompactedPageIdx[q];
                long srcOffset = this.pcUncompactedOffset[q];
                long srcSize = this.pcUncompactedSize[q];
                this.pcActive[q] = false;

                if (srcHandle == VK_NULL_HANDLE) {
                    continue;
                }
                long alignedCompactSize = RtBufferUtil.alignUp(compactedSize, AS_ALIGNMENT);
                long dstAlloc = allocAsSlice(alignedCompactSize);
                if (dstAlloc < 0L) {
                    continue;
                }
                int dstPage = unpackPageIdx(dstAlloc);
                long dstOffset = unpackPageOffset(dstAlloc);
                long dstHandle = createAsHandle(stack, dstPage, dstOffset, alignedCompactSize);
                if (dstHandle == VK_NULL_HANDLE) {
                    this.pages[dstPage].free(dstOffset, alignedCompactSize);
                    continue;
                }
                long dstAddr = RtBufferUtil.getAsDeviceAddress(dstHandle);

                VkCopyAccelerationStructureInfoKHR copyInfo = VkCopyAccelerationStructureInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR)
                        .src(srcHandle)
                        .dst(dstHandle)
                        .mode(VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR);
                vkCmdCopyAccelerationStructureKHR(cmd, copyInfo);

                // Replace entry handle safely
                if (this.asyncEnabled && timelineValue > 0L) {
                    // Keep old handle active until async copy completes; promoteCompletedAsyncBuilds()
                    // schedules destruction of the previous entryAsHandle once swapped.
                    replacePendingNewAs(e, dstHandle, dstAddr, dstPage, dstOffset, alignedCompactSize, timelineValue, this.entryGen[e]);
                } else {
                    this.entryAsHandle[e] = dstHandle;
                    this.entryAsDevAddr[e] = dstAddr;
                    this.entryPageIdx[e] = dstPage;
                    this.entryPageOffset[e] = dstOffset;
                    this.entryAsSize[e] = alignedCompactSize;
                    this.entryReadyTimeline[e] = 0L;
                    scheduleDestroyAs(srcHandle, srcPage, srcOffset, srcSize, 0L);
                }
                if (isEntryInLastCamRadius(e)) {
                    anyInRadiusChanged = true;
                }
                executedCompactions++;
            }

            // 2. Build new / updated BLASes with aligned disjoint scratch slices
            int builtCount = 0;
            int logFirstVert = 0;
            int logVertCount = 0;
            if (buildCount > 0 && quadIdxBuf != null && indexDevAddr != 0L) {
                RtBufferUtil.barrierTransferToAsBuild(stack, cmd);

                long scratchCursor = 0L;
                long scratchBaseAddr = this.scratchBuffer.getDeviceAddress();
                long scratchEndAddr = scratchBaseAddr + this.scratchSize;
                long indexBufSize = quadIdxBuf.getBufferSize();
                IndexBuffer.IndexType indexType = quadIdxBuf.indexType;

                VkAccelerationStructureGeometryKHR.Buffer tmpGeomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
                VkAccelerationStructureBuildGeometryInfoKHR tmpBuildInfo =
                        VkAccelerationStructureBuildGeometryInfoKHR.calloc(stack);
                VkAccelerationStructureGeometryKHR.Buffer batchGeoms =
                        VkAccelerationStructureGeometryKHR.calloc(buildCount, stack);
                VkAccelerationStructureBuildGeometryInfoKHR.Buffer batchBuildInfos =
                        VkAccelerationStructureBuildGeometryInfoKHR.calloc(buildCount, stack);
                VkAccelerationStructureBuildRangeInfoKHR.Buffer batchRangeInfos =
                        VkAccelerationStructureBuildRangeInfoKHR.calloc(buildCount, stack);
                PointerBuffer batchPpRangeInfos = stack.mallocPointer(buildCount);
                int batchLen = 0;

                VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
                IntBuffer maxPrimCountBuf = stack.mallocInt(1);

                for (int i = 0; i < buildCount; i++) {
                    int e = this.selectedBuildIndices[i];
                    if (!this.entryActive[e]) {
                        continue;
                    }
                    int vertCount = this.pendingVertCount[e];
                    int firstVert = this.pendingFirstVert[e];
                    if (indexType == IndexBuffer.IndexType.UINT16 && vertCount > AutoIndexBuffer.U16_MAX_VERTEX_COUNT) {
                        if (!this.loggedOversizedSection) {
                            Initializer.LOGGER.warn("[SectionBlasPool] Skipping section mesh with {} vertices (> U16 limit {})",
                                    vertCount, AutoIndexBuffer.U16_MAX_VERTEX_COUNT);
                            this.loggedOversizedSection = true;
                        }
                        continue;
                    }
                    int primCount = (vertCount / 4) * 2;
                    long requiredIndexBytes = (long) primCount * 3L * indexType.size;
                    if (requiredIndexBytes > indexBufSize) {
                        if (!this.loggedOutOfBoundsSlice) {
                            Initializer.LOGGER.warn("[SectionBlasPool] Skipping section mesh requiring {} index bytes (> index buffer {})",
                                    requiredIndexBytes, indexBufSize);
                            this.loggedOutOfBoundsSlice = true;
                        }
                        continue;
                    }
                    long sliceByteOffset = (long) firstVert * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                    long sliceByteLength = (long) vertCount * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                    long vertBufSize = this.pendingVertBufSize[e];
                    if (firstVert < 0 || (vertBufSize > 0L && sliceByteOffset + sliceByteLength > vertBufSize)) {
                        if (!this.loggedOutOfBoundsSlice) {
                            Initializer.LOGGER.warn("[SectionBlasPool] Skipping out-of-bounds vertex slice (firstVert={}, vertCount={}, bufSize={})",
                                    firstVert, vertCount, vertBufSize);
                            this.loggedOutOfBoundsSlice = true;
                        }
                        continue;
                    }

                    int layer = this.entryLayer[e];
                    // Non-opaque only for cutout so rt_specular_half can alpha-test with gl_RayFlagsNoneEXT;
                    // all opaque RT queries pass gl_RayFlagsOpaqueEXT to bypass any-hit in hardware.
                    int geomFlags = (layer == LAYER_CUTOUT) ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;

                    VkAccelerationStructureGeometryKHR geom = tmpGeomBuf.get(0);
                    MemoryUtil.memSet(geom.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                    geom.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                            .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                            .flags(geomFlags);
                    geom.geometry().triangles()
                            .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                            .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                            .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                            .maxVertex(vertCount - 1)
                            .indexType(indexType.value);
                    // Offset vertexData to the slice base so firstVertex is 0 and maxVertex == vertCount - 1.
                    geom.geometry().triangles().vertexData().deviceAddress(this.pendingVertDevAddr[e] + sliceByteOffset);
                    geom.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                    geom.geometry().triangles().transformData().deviceAddress(0L);

                    MemoryUtil.memSet(tmpBuildInfo.address(), 0, VkAccelerationStructureBuildGeometryInfoKHR.SIZEOF);
                    tmpBuildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                            .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
                            .flags(buildFlags)
                            .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                            .geometryCount(1)
                            .pGeometries(tmpGeomBuf);

                    maxPrimCountBuf.put(0, primCount);
                    vkGetAccelerationStructureBuildSizesKHR(
                            DeviceManager.vkDevice,
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            tmpBuildInfo,
                            maxPrimCountBuf,
                            sizesInfo
                    );

                    long asReqSize = sizesInfo.accelerationStructureSize();
                    long scratchReqSize = sizesInfo.buildScratchSize();
                    if (scratchReqSize + scratchAlign > this.scratchSize) {
                        if (batchLen > 0) {
                            flushBlasBuildBatch(cmd, batchBuildInfos, batchPpRangeInfos, batchLen);
                            RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
                            batchLen = 0;
                        }
                        growScratchBuffer(Math.max(this.scratchSize * 2L, scratchReqSize + scratchAlign), timelineValue);
                        scratchBaseAddr = this.scratchBuffer.getDeviceAddress();
                        scratchEndAddr = scratchBaseAddr + this.scratchSize;
                        scratchCursor = 0L;
                    }
                    long scratchAddr = RtBufferUtil.alignUp(scratchBaseAddr + scratchCursor, scratchAlign);
                    if (scratchAddr + scratchReqSize > scratchEndAddr) {
                        // Flush pending batch using current scratch slices, barrier, and wrap safely.
                        if (batchLen > 0) {
                            flushBlasBuildBatch(cmd, batchBuildInfos, batchPpRangeInfos, batchLen);
                            batchLen = 0;
                        }
                        RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
                        scratchCursor = 0L;
                        scratchAddr = RtBufferUtil.alignUp(scratchBaseAddr, scratchAlign);
                    }

                    long asAlloc = allocAsSlice(asReqSize);
                    if (asAlloc < 0L) {
                        continue;
                    }
                    int asPage = unpackPageIdx(asAlloc);
                    long asOffset = unpackPageOffset(asAlloc);
                    long asHandle = createAsHandle(stack, asPage, asOffset, asReqSize);
                    if (asHandle == VK_NULL_HANDLE) {
                        this.pages[asPage].free(asOffset, asReqSize);
                        continue;
                    }
                    long asAddr = RtBufferUtil.getAsDeviceAddress(asHandle);

                    MemoryUtil.memCopy(tmpGeomBuf.address(0), batchGeoms.address(batchLen), VkAccelerationStructureGeometryKHR.SIZEOF);
                    MemoryUtil.memCopy(tmpBuildInfo.address(), batchBuildInfos.address(batchLen), VkAccelerationStructureBuildGeometryInfoKHR.SIZEOF);
                    batchGeoms.limit(batchLen + 1).position(batchLen);
                    VkAccelerationStructureBuildGeometryInfoKHR dstBuildInfo = batchBuildInfos.get(batchLen);
                    dstBuildInfo.pGeometries(batchGeoms);
                    dstBuildInfo.dstAccelerationStructure(asHandle);
                    dstBuildInfo.scratchData().deviceAddress(scratchAddr);
                    batchGeoms.clear();

                    batchRangeInfos.get(batchLen)
                            .primitiveCount(primCount)
                            .primitiveOffset(0)
                            .firstVertex(0)
                            .transformOffset(0);
                    batchPpRangeInfos.put(batchLen, batchRangeInfos.address(batchLen));
                    batchLen++;
                    scratchCursor = (scratchAddr - scratchBaseAddr) + scratchReqSize;
                    if (builtCount == 0) {
                        logFirstVert = firstVert;
                        logVertCount = vertCount;
                    }

                    boolean inRadius = isEntryInLastCamRadius(e);
                    if (inRadius) {
                        anyInRadiusChanged = true;
                    }
                    if (this.asyncEnabled && timelineValue > 0L) {
                        if (this.entryAsHandle[e] == VK_NULL_HANDLE) {
                            this.entryAsHandle[e] = asHandle;
                            this.entryAsDevAddr[e] = asAddr;
                            this.entryPageIdx[e] = asPage;
                            this.entryPageOffset[e] = asOffset;
                            this.entryAsSize[e] = asReqSize;
                            this.entryReadyTimeline[e] = timelineValue;
                            if (inRadius) {
                                if (timelineValue < this.earliestInRadiusFirstBuildTimeline) {
                                    this.earliestInRadiusFirstBuildTimeline = timelineValue;
                                }
                                if (timelineValue > this.latestInRadiusFirstBuildTimeline) {
                                    this.latestInRadiusFirstBuildTimeline = timelineValue;
                                }
                            }
                        } else {
                            replacePendingNewAs(e, asHandle, asAddr, asPage, asOffset, asReqSize, timelineValue, this.entryGen[e]);
                        }
                    } else {
                        if (this.entryAsHandle[e] != VK_NULL_HANDLE) {
                            scheduleDestroyAs(this.entryAsHandle[e], this.entryPageIdx[e], this.entryPageOffset[e], this.entryAsSize[e], 0L);
                        }
                        this.entryAsHandle[e] = asHandle;
                        this.entryAsDevAddr[e] = asAddr;
                        this.entryPageIdx[e] = asPage;
                        this.entryPageOffset[e] = asOffset;
                        this.entryAsSize[e] = asReqSize;
                        this.entryReadyTimeline[e] = 0L;
                    }

                    int qSlot = allocCompactQuerySlot();
                    if (qSlot >= 0) {
                        this.pcEntryIdx[qSlot] = e;
                        this.pcGen[qSlot] = this.entryGen[e];
                        this.pcUncompactedHandle[qSlot] = asHandle;
                        this.pcUncompactedPageIdx[qSlot] = asPage;
                        this.pcUncompactedOffset[qSlot] = asOffset;
                        this.pcUncompactedSize[qSlot] = asReqSize;
                        this.pcBuildFrame[qSlot] = this.frameCounter;
                        this.pcReadyTimeline[qSlot] = timelineValue;
                        this.pcActive[qSlot] = true;
                    }

                    this.batchBuiltEntries[builtCount] = e;
                    this.batchCompactQueries[builtCount] = qSlot;
                    this.batchBuiltHandles[builtCount] = asHandle;
                    this.batchBuiltPages[builtCount] = asPage;
                    this.batchBuiltOffsets[builtCount] = asOffset;
                    this.batchBuiltSizes[builtCount] = asReqSize;
                    this.batchBuiltGens[builtCount] = this.entryGen[e];
                    builtCount++;
                }

                if (batchLen > 0) {
                    flushBlasBuildBatch(cmd, batchBuildInfos, batchPpRangeInfos, batchLen);
                }

                if (builtCount > 0 && !this.loggedFirstBuild) {
                    Initializer.LOGGER.info(
                            "[SectionBlasPool] First BLAS batch built: count={}, firstVert={}, vertCount={}, indexType={}",
                            builtCount, logFirstVert, logVertCount, indexType.name());
                    this.loggedFirstBuild = true;
                }
            }

            // 3. Emit barrier and write compacted size queries in contiguous runs
            if (builtCount > 0 || executedCompactions > 0) {
                RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
            }
            if (builtCount > 0 && this.compactQueryPool != VK_NULL_HANDLE) {
                boolean didFullReset = false;
                if (!this.compactQueryPoolInitialized) {
                    vkCmdResetQueryPool(cmd, this.compactQueryPool, 0, MAX_PENDING_COMPACT);
                    this.compactQueryPoolInitialized = true;
                    didFullReset = true;
                }
                LongBuffer batchHandles = stack.mallocLong(builtCount);
                int i = 0;
                while (i < builtCount) {
                    int firstQ = this.batchCompactQueries[i];
                    if (firstQ < 0) {
                        i++;
                        continue;
                    }
                    int runLen = 0;
                    batchHandles.put(runLen++, this.batchBuiltHandles[i]);
                    int expectedQ = firstQ + 1;
                    i++;
                    while (i < builtCount && this.batchCompactQueries[i] == expectedQ) {
                        batchHandles.put(runLen++, this.batchBuiltHandles[i]);
                        expectedQ++;
                        i++;
                    }
                    if (!didFullReset) {
                        vkCmdResetQueryPool(cmd, this.compactQueryPool, firstQ, runLen);
                    }
                    batchHandles.position(0).limit(runLen);
                    vkCmdWriteAccelerationStructuresPropertiesKHR(
                            cmd,
                            batchHandles,
                            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                            this.compactQueryPool,
                            firstQ
                    );
                    batchHandles.clear();
                }
            }

            // 4. Sync path: step 3's barrierAsBuildToCompaction already synchronizes AS_BUILD -> AS_BUILD
            //    for TlasBuilder.build(); shader-read visibility (COMPUTE | FRAGMENT) is deferred to
            //    RtAccelerationManager.recordPendingAsReadBarrier() right before Window A so GBUFFER
            //    fragment shaders do not stall on RT_AS_BUILD.
            boolean changed = (builtCount > 0 || executedCompactions > 0);
            if (!this.asyncEnabled && anyInRadiusChanged) {
                this.blasChangeGen++;
            }
            return !this.asyncEnabled && changed;
        }
    }

    private static void flushBlasBuildBatch(
            VkCommandBuffer cmd,
            VkAccelerationStructureBuildGeometryInfoKHR.Buffer batchBuildInfos,
            PointerBuffer batchPpRangeInfos,
            int batchLen
    ) {
        batchBuildInfos.position(0).limit(batchLen);
        batchPpRangeInfos.position(0).limit(batchLen);
        vkCmdBuildAccelerationStructuresKHR(cmd, batchBuildInfos, batchPpRangeInfos);
        batchBuildInfos.clear();
        batchPpRangeInfos.clear();
    }

    private int gatherReadyCompactions() {
        if (this.compactQueryPool == VK_NULL_HANDLE || !this.compactQueryPoolInitialized) {
            return 0;
        }
        long minFrameAge = this.asyncEnabled ? 2L : Math.max(2L, (long) this.framesNum);
        boolean anyCandidate = false;
        for (int q = 0; q < MAX_PENDING_COMPACT; q++) {
            if (!this.pcActive[q]) {
                continue;
            }
            if (this.frameCounter - this.pcBuildFrame[q] < minFrameAge) {
                continue;
            }
            if (this.asyncEnabled && this.pcReadyTimeline[q] > this.completedTimelineValue) {
                continue;
            }
            int e = this.pcEntryIdx[q];
            if (!this.entryActive[e] || this.entryGen[e] != this.pcGen[q] || this.entryAsHandle[e] != this.pcUncompactedHandle[q]) {
                this.pcActive[q] = false;
                continue;
            }
            anyCandidate = true;
        }
        if (!anyCandidate) {
            return 0;
        }

        int count = 0;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer queryResults = stack.callocLong(MAX_PENDING_COMPACT * 2);
            int res = vkGetQueryPoolResults(
                    DeviceManager.vkDevice,
                    this.compactQueryPool,
                    0,
                    MAX_PENDING_COMPACT,
                    queryResults,
                    2L * Long.BYTES,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT
            );
            if (res != VK_SUCCESS && res != VK_NOT_READY) {
                return 0;
            }
            for (int q = 0; q < MAX_PENDING_COMPACT && count < MAX_COMPACTIONS_PER_FRAME; q++) {
                if (!this.pcActive[q]) {
                    continue;
                }
                if (this.frameCounter - this.pcBuildFrame[q] < minFrameAge) {
                    continue;
                }
                if (this.asyncEnabled && this.pcReadyTimeline[q] > this.completedTimelineValue) {
                    continue;
                }
                long avail = queryResults.get((q << 1) + 1);
                if (avail == 0L) {
                    continue;
                }
                long compactedSize = queryResults.get(q << 1);
                long uncompactedSize = this.pcUncompactedSize[q];
                if (compactedSize > 0L && compactedSize < (long) (uncompactedSize * COMPACT_RATIO_THRESHOLD)) {
                    this.selectedCompactSlots[count] = q;
                    this.selectedCompactSizes[count] = compactedSize;
                    count++;
                } else {
                    this.pcActive[q] = false;
                }
            }
        }
        return count;
    }

    private int selectClosestDirtyBuilds(double camX, double camY, double camZ) {
        if (this.dirtyCount == 0) {
            return 0;
        }
        int camSecX = Math.floorDiv((int) Math.floor(camX), 16);
        int camSecZ = Math.floorDiv((int) Math.floor(camZ), 16);
        int maxRadSq = getMaxRadiusSq();
        int selected = 0;
        int i = 0;
        while (i < this.dirtyCount) {
            int e = this.dirtyEntries[i];
            if (!this.entryActive[e]) {
                unmarkEntryDirty(e);
                continue;
            }
            int dSecX = this.entrySecX[e] - camSecX;
            int dSecZ = this.entrySecZ[e] - camSecZ;
            if (dSecX * dSecX + dSecZ * dSecZ > maxRadSq) {
                i++;
                continue;
            }
            double dx = (this.entrySecX[e] * 16.0 + 8.0) - camX;
            double dy = (this.entrySecY[e] * 16.0 + 8.0) - camY;
            double dz = (this.entrySecZ[e] * 16.0 + 8.0) - camZ;
            double distSq = dx * dx + dy * dy + dz * dz;

            if (selected < MAX_BLAS_BUILDS_PER_FRAME) {
                this.selectedBuildIndices[selected] = e;
                this.selectedBuildDistSq[selected] = distSq;
                selected++;
            } else {
                int worstPos = 0;
                double worstDist = this.selectedBuildDistSq[0];
                for (int s = 1; s < selected; s++) {
                    if (this.selectedBuildDistSq[s] > worstDist) {
                        worstDist = this.selectedBuildDistSq[s];
                        worstPos = s;
                    }
                }
                if (distSq < worstDist) {
                    this.selectedBuildIndices[worstPos] = e;
                    this.selectedBuildDistSq[worstPos] = distSq;
                }
            }
            i++;
        }

        // Remove selected entries from dirty queue in O(1) each
        for (int s = 0; s < selected; s++) {
            unmarkEntryDirty(this.selectedBuildIndices[s]);
        }
        return selected;
    }

    private void markEntryDirty(int e) {
        if (!this.entryQueuedDirty[e]) {
            this.entryQueuedDirty[e] = true;
            this.entryDirtyPos[e] = this.dirtyCount;
            this.dirtyEntries[this.dirtyCount++] = e;
        }
    }

    private void unmarkEntryDirty(int e) {
        if (!this.entryQueuedDirty[e]) {
            return;
        }
        this.entryQueuedDirty[e] = false;
        int pos = this.entryDirtyPos[e];
        int last = this.dirtyEntries[--this.dirtyCount];
        if (pos < this.dirtyCount) {
            this.dirtyEntries[pos] = last;
            this.entryDirtyPos[last] = pos;
        }
        this.entryDirtyPos[e] = -1;
    }

    private void replacePendingNewAs(
            int e,
            long handle,
            long devAddr,
            int pageIdx,
            long offset,
            long size,
            long timeline,
            long gen
    ) {
        if (this.pendingNewHandle[e] != VK_NULL_HANDLE) {
            scheduleDestroyAs(
                    this.pendingNewHandle[e],
                    this.pendingNewPageIdx[e],
                    this.pendingNewOffset[e],
                    this.pendingNewSize[e],
                    this.pendingNewTimeline[e]
            );
        }
        if (!this.entryInPromoteList[e]) {
            this.entryInPromoteList[e] = true;
            this.pendingPromoteList[this.pendingPromoteCount++] = e;
        }
        this.pendingNewHandle[e] = handle;
        this.pendingNewDevAddr[e] = devAddr;
        this.pendingNewPageIdx[e] = pageIdx;
        this.pendingNewOffset[e] = offset;
        this.pendingNewSize[e] = size;
        this.pendingNewTimeline[e] = timeline;
        this.pendingNewGen[e] = gen;
    }

    private void promoteCompletedAsyncBuilds() {
        int write = 0;
        boolean promotedInRadius = false;
        for (int i = 0; i < this.pendingPromoteCount; i++) {
            int e = this.pendingPromoteList[i];
            if (this.pendingNewHandle[e] == VK_NULL_HANDLE) {
                this.entryInPromoteList[e] = false;
                continue;
            }
            if (!this.entryActive[e]) {
                scheduleDestroyAs(
                        this.pendingNewHandle[e],
                        this.pendingNewPageIdx[e],
                        this.pendingNewOffset[e],
                        this.pendingNewSize[e],
                        this.pendingNewTimeline[e]
                );
                this.pendingNewHandle[e] = VK_NULL_HANDLE;
                this.entryInPromoteList[e] = false;
                continue;
            }
            if (this.pendingNewTimeline[e] <= this.completedTimelineValue) {
                if (this.entryAsHandle[e] != VK_NULL_HANDLE && this.entryAsHandle[e] != this.pendingNewHandle[e]) {
                    scheduleDestroyAs(
                            this.entryAsHandle[e],
                            this.entryPageIdx[e],
                            this.entryPageOffset[e],
                            this.entryAsSize[e],
                            this.completedTimelineValue
                    );
                }
                this.entryAsHandle[e] = this.pendingNewHandle[e];
                this.entryAsDevAddr[e] = this.pendingNewDevAddr[e];
                this.entryPageIdx[e] = this.pendingNewPageIdx[e];
                this.entryPageOffset[e] = this.pendingNewOffset[e];
                this.entryAsSize[e] = this.pendingNewSize[e];
                this.entryReadyTimeline[e] = this.pendingNewTimeline[e];
                this.pendingNewHandle[e] = VK_NULL_HANDLE;
                this.entryInPromoteList[e] = false;
                if (isEntryInLastCamRadius(e)) {
                    promotedInRadius = true;
                }
            } else {
                this.pendingPromoteList[write++] = e;
            }
        }
        this.pendingPromoteCount = write;
        if (promotedInRadius) {
            this.blasChangeGen++;
        }
    }

    private void deactivateEntry(int e) {
        if (!this.entryActive[e]) {
            return;
        }
        unmarkEntryDirty(e);
        boolean hasPendingNew = this.pendingNewHandle[e] != VK_NULL_HANDLE;
        boolean hadAs = (this.entryAsHandle[e] != VK_NULL_HANDLE) || hasPendingNew;
        long safeTimeline = 0L;
        if (this.asyncEnabled) {
            safeTimeline = hasPendingNew
                    ? Math.max(this.entryReadyTimeline[e], this.pendingNewTimeline[e])
                    : this.entryReadyTimeline[e];
        }
        scheduleDestroyEntryAs(e, safeTimeline);
        if (hasPendingNew) {
            scheduleDestroyAs(
                    this.pendingNewHandle[e],
                    this.pendingNewPageIdx[e],
                    this.pendingNewOffset[e],
                    this.pendingNewSize[e],
                    this.pendingNewTimeline[e]
            );
            this.pendingNewHandle[e] = VK_NULL_HANDLE;
        }
        this.entryActive[e] = false;
        this.entryAsHandle[e] = VK_NULL_HANDLE;
        this.entryAsDevAddr[e] = 0L;
        this.entryPageIdx[e] = -1;
        this.entrySlot[e] = -1;

        int pos = this.entryActiveListPos[e];
        int last = this.activeEntries[--this.activeEntryCount];
        if (pos < this.activeEntryCount) {
            this.activeEntries[pos] = last;
            this.entryActiveListPos[last] = pos;
        }
        this.freeEntries[this.freeEntryTop++] = e;
        if (hadAs && isEntryInLastCamRadius(e)) {
            this.blasChangeGen++;
        }
    }

    private void scheduleDestroyEntryAs(int e, long timelineGate) {
        if (this.entryAsHandle[e] != VK_NULL_HANDLE) {
            scheduleDestroyAs(
                    this.entryAsHandle[e],
                    this.entryPageIdx[e],
                    this.entryPageOffset[e],
                    this.entryAsSize[e],
                    timelineGate
            );
            this.entryAsHandle[e] = VK_NULL_HANDLE;
            this.entryAsDevAddr[e] = 0L;
            this.entryPageIdx[e] = -1;
        }
    }

    private void scheduleDestroyAs(long handle, int pageIdx, long offset, long size, long timelineGate) {
        if (handle == VK_NULL_HANDLE) {
            return;
        }
        if (this.asyncEnabled && timelineGate > 0L && timelineGate > this.completedTimelineValue) {
            for (int i = 0; i < MAX_ASYNC_DEFERRED_DESTROYS; i++) {
                if (!this.ddActive[i]) {
                    this.ddActive[i] = true;
                    this.ddHandle[i] = handle;
                    this.ddPage[i] = pageIdx;
                    this.ddOffset[i] = offset;
                    this.ddSize[i] = size;
                    this.ddTimeline[i] = timelineGate;
                    return;
                }
            }
            // Ring full: drain completed async destroys after flushing compute queue, then defer behind graphics frames
            waitAsyncQueueIdle();
            pollAsyncTimeline();
            drainAsyncDeferredDestroys();
            scheduleGraphicsDeferredDestroy(handle, pageIdx, offset, size);
            return;
        }
        scheduleGraphicsDeferredDestroy(handle, pageIdx, offset, size);
    }

    private void scheduleGraphicsDeferredDestroy(long handle, int pageIdx, long offset, long size) {
        if (handle == VK_NULL_HANDLE) {
            return;
        }
        int expectedEpoch = this.epoch;
        AsPage expectedPage = (pageIdx >= 0 && pageIdx < MAX_PAGES) ? this.pages[pageIdx] : null;
        MemoryManager.getInstance().addFrameOp(() -> {
            if (DeviceManager.vkDevice != null) {
                vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, handle, null);
            }
            if (this.epoch == expectedEpoch
                    && expectedPage != null
                    && pageIdx >= 0
                    && pageIdx < MAX_PAGES
                    && this.pages[pageIdx] == expectedPage) {
                expectedPage.free(offset, size);
            }
        });
    }

    private void drainAsyncDeferredDestroys() {
        for (int i = 0; i < MAX_ASYNC_DEFERRED_DESTROYS; i++) {
            if (this.ddActive[i] && this.ddTimeline[i] <= this.completedTimelineValue) {
                scheduleGraphicsDeferredDestroy(this.ddHandle[i], this.ddPage[i], this.ddOffset[i], this.ddSize[i]);
                this.ddHandle[i] = VK_NULL_HANDLE;
                this.ddActive[i] = false;
            }
        }
    }

    private void destroyAsImmediate(long handle, int pageIdx, long offset, long size) {
        if (handle != VK_NULL_HANDLE && DeviceManager.vkDevice != null) {
            vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, handle, null);
        }
        if (pageIdx >= 0 && pageIdx < this.pageCount && this.pages[pageIdx] != null) {
            this.pages[pageIdx].free(offset, size);
        }
    }

    private long createAsHandle(MemoryStack stack, int pageIdx, long offset, long size) {
        AsPage page = this.pages[pageIdx];
        VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                .buffer(page.buffer.getId())
                .offset(offset)
                .size(size)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
        LongBuffer pAs = stack.mallocLong(1);
        int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
        if (res != VK_SUCCESS) {
            Initializer.LOGGER.warn("[SectionBlasPool] vkCreateAccelerationStructureKHR failed: {}", res);
            return VK_NULL_HANDLE;
        }
        return pAs.get(0);
    }

    private long allocAsSlice(long reqSize) {
        int freeSlot = -1;
        for (int i = 0; i < this.pageCount; i++) {
            AsPage existing = this.pages[i];
            if (existing == null) {
                if (freeSlot < 0) {
                    freeSlot = i;
                }
                continue;
            }
            long offset = existing.alloc(reqSize);
            if (offset >= 0L) {
                return packPageAlloc(i, offset);
            }
        }
        if (freeSlot < 0) {
            if (this.pageCount >= MAX_PAGES) {
                return -1L;
            }
            freeSlot = this.pageCount++;
        }
        long pageSize = Math.max(PAGE_SIZE, RtBufferUtil.alignUp(reqSize, AS_ALIGNMENT));
        Buffer buf = RtBufferUtil.createRtBuffer(
                "Hybrid RtBlasPage_" + freeSlot,
                pageSize,
                AS_STORAGE_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );
        AsPage page = new AsPage(buf, pageSize);
        this.pages[freeSlot] = page;
        long offset = page.alloc(reqSize);
        return offset >= 0L ? packPageAlloc(freeSlot, offset) : -1L;
    }

    /**
     * F-05: Reclaims completely empty 32 MiB BLAS storage pages while retaining {@link #WARM_PAGES}
     * empty pages as warm hysteresis. Because {@link AsPage#free} only runs after the AS handle has
     * been destroyed via {@code vkDestroyAccelerationStructureKHR}, an empty page has zero live AS
     * handles; its backing {@link Buffer} is still retired through {@link #deferBufferFree(Buffer)}
     * so both async compute and graphics frame rings finish before VMA frees it.
     */
    private void reclaimEmptyPages() {
        int emptyCount = 0;
        for (int i = 0; i < this.pageCount; i++) {
            AsPage page = this.pages[i];
            if (page != null && page.isEmpty()) {
                emptyCount++;
            }
        }
        if (emptyCount <= WARM_PAGES) {
            return;
        }
        int toReclaim = Math.min(emptyCount - WARM_PAGES, MAX_PAGE_RECLAIMS_PER_PASS);
        for (int i = this.pageCount - 1; i >= 0 && toReclaim > 0; i--) {
            AsPage page = this.pages[i];
            if (page != null && page.isEmpty()) {
                this.pages[i] = null;
                deferBufferFree(page.buffer);
                toReclaim--;
            }
        }
        while (this.pageCount > 0 && this.pages[this.pageCount - 1] == null) {
            this.pageCount--;
        }
    }

    private static long packPageAlloc(int pageIdx, long offset) {
        return (((long) pageIdx) << 48) | (offset & 0x0000FFFFFFFFFFFFL);
    }

    private static int unpackPageIdx(long packed) {
        return (int) (packed >>> 48);
    }

    private static long unpackPageOffset(long packed) {
        return packed & 0x0000FFFFFFFFFFFFL;
    }

    private void growScratchBuffer(long newSize, long activeTimeline) {
        long aligned = RtBufferUtil.alignUp(newSize, Math.max(AS_ALIGNMENT, DeviceManager.rtCapabilities.minScratchOffsetAlignment()));
        if (this.scratchBuffer != null) {
            long gate = Math.max(activeTimeline, this.lastSubmittedTimelineValue);
            deferBufferFree(this.scratchBuffer, gate);
        }
        this.scratchBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtBlasScratch",
                aligned,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );
        this.scratchSize = aligned;
    }

    private int allocCompactQuerySlot() {
        for (int i = 0; i < MAX_PENDING_COMPACT; i++) {
            int q = (this.pcAllocCursor + i) % MAX_PENDING_COMPACT;
            if (!this.pcActive[q]) {
                this.pcAllocCursor = (q + 1) % MAX_PENDING_COMPACT;
                return q;
            }
        }
        return -1;
    }

    private void createCompactQueryPool() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkQueryPoolCreateInfo poolInfo = VkQueryPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO)
                    .queryType(VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                    .queryCount(MAX_PENDING_COMPACT);
            LongBuffer pPool = stack.mallocLong(1);
            int res = vkCreateQueryPool(DeviceManager.vkDevice, poolInfo, null, pPool);
            if (res == VK_SUCCESS) {
                this.compactQueryPool = pPool.get(0);
                this.compactQueryPoolInitialized = false;
            } else {
                Initializer.LOGGER.warn("[SectionBlasPool] Failed to create compaction query pool: {}", res);
                this.compactQueryPool = VK_NULL_HANDLE;
                this.compactQueryPoolInitialized = false;
            }
        }
    }

    private void initAsyncResources(int framesNum) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int computeFamily = DeviceManager.rtCapabilities.computeFamily();
            VkCommandPoolCreateInfo poolInfo = VkCommandPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO)
                    .queueFamilyIndex(computeFamily)
                    .flags(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
            LongBuffer pPool = stack.mallocLong(1);
            Vulkan.checkResult(vkCreateCommandPool(DeviceManager.vkDevice, poolInfo, null, pPool),
                    "Failed to create async RT compute command pool");
            this.asyncCommandPool = pPool.get(0);

            VkCommandBufferAllocateInfo allocInfo = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(this.asyncCommandPool)
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(framesNum);
            PointerBuffer pCmds = stack.mallocPointer(framesNum);
            Vulkan.checkResult(vkAllocateCommandBuffers(DeviceManager.vkDevice, allocInfo, pCmds),
                    "Failed to allocate async RT compute command buffers");

            this.asyncCmdBuffers = new VkCommandBuffer[framesNum];
            this.asyncFences = new long[framesNum];
            this.asyncSlotTimelines = new long[framesNum];
            VkFenceCreateInfo fenceInfo = VkFenceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
                    .flags(VK_FENCE_CREATE_SIGNALED_BIT);
            LongBuffer pFence = stack.mallocLong(1);
            for (int i = 0; i < framesNum; i++) {
                this.asyncCmdBuffers[i] = new VkCommandBuffer(pCmds.get(i), DeviceManager.vkDevice);
                Vulkan.checkResult(vkCreateFence(DeviceManager.vkDevice, fenceInfo, null, pFence),
                        "Failed to create async RT fence");
                this.asyncFences[i] = pFence.get(0);
                this.asyncSlotTimelines[i] = 0L;
            }

            VkSemaphoreTypeCreateInfo typeInfo = VkSemaphoreTypeCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO)
                    .semaphoreType(VK_SEMAPHORE_TYPE_TIMELINE)
                    .initialValue(0L);
            VkSemaphoreCreateInfo semInfo = VkSemaphoreCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
                    .pNext(typeInfo.address());
            LongBuffer pSem = stack.mallocLong(1);
            Vulkan.checkResult(vkCreateSemaphore(DeviceManager.vkDevice, semInfo, null, pSem),
                    "Failed to create async RT timeline semaphore");
            this.timelineSemaphore = pSem.get(0);
            this.nextTimelineValue = 1L;
            this.lastSubmittedTimelineValue = 0L;
            this.completedTimelineValue = 0L;

            Vulkan.checkResult(vkCreateSemaphore(DeviceManager.vkDevice, semInfo, null, pSem),
                    "Failed to create async RT upload timeline semaphore");
            this.uploadTimelineSemaphore = pSem.get(0);
            if (UploadManager.INSTANCE != null) {
                UploadManager.INSTANCE.setRtUploadTimeline(this.uploadTimelineSemaphore);
            }
        }
    }

    private static int getMaxRadiusSq() {
        int r = HybridConfig.RT_RADIUS_CHUNKS + 1;
        return r * r;
    }

    private static int getEvictRadiusSq() {
        int r = HybridConfig.RT_RADIUS_CHUNKS + EVICT_MARGIN_CHUNKS;
        return r * r;
    }

    private static int getRestoreRadiusSq() {
        int r = HybridConfig.RT_RADIUS_CHUNKS + RESTORE_MARGIN_CHUNKS;
        return r * r;
    }

    private static int unpackKeyArea(long key) {
        return (int) (key >>> 20);
    }

    private static int unpackKeyInArea(long key) {
        return (int) ((key >>> 4) & 0xFFFFL);
    }

    private static int unpackKeyLayer(long key) {
        return (int) (key & 0xFL);
    }

    private boolean isSectionBeyondEvictRadius(int secX, int secZ) {
        if (!this.lastCamSecValid) {
            return false;
        }
        int dx = secX - this.lastCamSecX;
        int dz = secZ - this.lastCamSecZ;
        return dx * dx + dz * dz > getEvictRadiusSq();
    }

    /**
     * F-10: Evicts active BLAS + meta entries beyond {@code RT_RADIUS_CHUNKS + 3} into the dormant
     * table (freeing BLAS VRAM and {@link SectionVertexMetaBuffer} slots so {@link #MAX_ENTRIES} never
     * saturates at RD=32) and restores dormant sections re-entering {@code RT_RADIUS_CHUNKS + 2}.
     */
    private void updateResidency() {
        if (!this.lastCamSecValid) {
            return;
        }
        int rtRadius = HybridConfig.RT_RADIUS_CHUNKS;
        boolean camMoved = !this.residencyValid
                || this.lastCamSecX != this.residencyCamSecX
                || this.lastCamSecZ != this.residencyCamSecZ
                || rtRadius != this.lastResidencyRadius;
        boolean retryRestore = !camMoved
                && this.dormantCount > 0
                && this.freeEntryTop > 0
                && (this.frameCounter - this.lastResidencyFrame) >= RESIDENCY_RETRY_FRAMES;
        if (!camMoved && !retryRestore) {
            return;
        }
        this.residencyValid = true;
        this.residencyCamSecX = this.lastCamSecX;
        this.residencyCamSecZ = this.lastCamSecZ;
        this.lastResidencyRadius = rtRadius;
        this.lastResidencyFrame = this.frameCounter;

        int evictRadSq = getEvictRadiusSq();
        for (int i = this.activeEntryCount - 1; i >= 0; i--) {
            int e = this.activeEntries[i];
            int dx = this.entrySecX[e] - this.lastCamSecX;
            int dz = this.entrySecZ[e] - this.lastCamSecZ;
            if (dx * dx + dz * dz > evictRadSq) {
                long key = this.entryKey[e];
                long vAddr = this.pendingVertDevAddr[e];
                int vCount = this.pendingVertCount[e];
                if (vAddr != 0L && vCount >= 4) {
                    storeDormant(
                            key,
                            this.entrySecX[e],
                            this.entrySecY[e],
                            this.entrySecZ[e],
                            vAddr,
                            this.pendingVertBufSize[e],
                            this.pendingFirstVert[e],
                            vCount,
                            this.entryMetaFlags[e] & 0xFF
                    );
                }
                this.keyToEntry.remove(key);
                int freedSlot = this.entrySlot[e];
                deactivateEntry(e);
                if (this.slotHost != null && freedSlot >= 0) {
                    this.slotHost.releaseSlot(freedSlot);
                }
            }
        }

        if (this.dormantCount == 0 || this.freeEntryTop == 0) {
            return;
        }
        int restoreRadSq = getRestoreRadiusSq();
        for (int d = this.dormantCount - 1; d >= 0 && this.freeEntryTop > 0; d--) {
            int dx = this.dormantSecX[d] - this.lastCamSecX;
            int dz = this.dormantSecZ[d] - this.lastCamSecZ;
            if (dx * dx + dz * dz <= restoreRadSq) {
                long key = this.dormantKey[d];
                int secX = this.dormantSecX[d];
                int secY = this.dormantSecY[d];
                int secZ = this.dormantSecZ[d];
                long vAddr = this.dormantVertDevAddr[d];
                long vBufSize = this.dormantVertBufSize[d];
                int firstVert = this.dormantFirstVert[d];
                int vCount = this.dormantVertCount[d];
                int flags = this.dormantFlags[d] & 0xFF;
                removeDormantAt(d);
                if (vAddr == 0L || vCount < 4) {
                    continue;
                }
                int areaIndex = unpackKeyArea(key);
                int inAreaIndex = unpackKeyInArea(key);
                int layer = unpackKeyLayer(key);
                int e = activateEntry(key, areaIndex, inAreaIndex, layer);
                assignSlotAndQueue(e, secX, secY, secZ, vAddr, vBufSize, firstVert, vCount, flags);
            }
        }
    }

    private void storeDormant(long key, int secX, int secY, int secZ, long vertDevAddr, long vertBufSize,
                              int firstVert, int vertCount, int flags) {
        int d = this.keyToDormant.get(key);
        if (d < 0) {
            if (this.dormantCount == this.dormantKey.length) {
                if (!growDormantArrays()) {
                    if (!this.loggedDormantFull) {
                        Initializer.LOGGER.warn("[SectionBlasPool] Dormant section table reached cap ({})", DORMANT_MAX_CAPACITY);
                        this.loggedDormantFull = true;
                    }
                    return;
                }
            }
            d = this.dormantCount++;
            this.keyToDormant.put(key, d);
            this.dormantKey[d] = key;
        }
        this.dormantSecX[d] = secX;
        this.dormantSecY[d] = secY;
        this.dormantSecZ[d] = secZ;
        this.dormantVertDevAddr[d] = vertDevAddr;
        this.dormantVertBufSize[d] = vertBufSize;
        this.dormantFirstVert[d] = firstVert;
        this.dormantVertCount[d] = vertCount;
        this.dormantFlags[d] = (byte) flags;
    }

    private boolean growDormantArrays() {
        int cur = this.dormantKey.length;
        if (cur >= DORMANT_MAX_CAPACITY) {
            return false;
        }
        int next = Math.min(DORMANT_MAX_CAPACITY, cur << 1);
        this.dormantKey = Arrays.copyOf(this.dormantKey, next);
        this.dormantVertDevAddr = Arrays.copyOf(this.dormantVertDevAddr, next);
        this.dormantVertBufSize = Arrays.copyOf(this.dormantVertBufSize, next);
        this.dormantSecX = Arrays.copyOf(this.dormantSecX, next);
        this.dormantSecY = Arrays.copyOf(this.dormantSecY, next);
        this.dormantSecZ = Arrays.copyOf(this.dormantSecZ, next);
        this.dormantFirstVert = Arrays.copyOf(this.dormantFirstVert, next);
        this.dormantVertCount = Arrays.copyOf(this.dormantVertCount, next);
        this.dormantFlags = Arrays.copyOf(this.dormantFlags, next);
        return true;
    }

    private void removeDormant(long key) {
        int d = this.keyToDormant.get(key);
        if (d >= 0) {
            removeDormantAt(d);
        }
    }

    private void removeDormantAt(int d) {
        long removedKey = this.dormantKey[d];
        this.keyToDormant.remove(removedKey);
        int last = --this.dormantCount;
        if (d < last) {
            long movedKey = this.dormantKey[last];
            this.dormantKey[d] = movedKey;
            this.dormantVertDevAddr[d] = this.dormantVertDevAddr[last];
            this.dormantVertBufSize[d] = this.dormantVertBufSize[last];
            this.dormantSecX[d] = this.dormantSecX[last];
            this.dormantSecY[d] = this.dormantSecY[last];
            this.dormantSecZ[d] = this.dormantSecZ[last];
            this.dormantFirstVert[d] = this.dormantFirstVert[last];
            this.dormantVertCount[d] = this.dormantVertCount[last];
            this.dormantFlags[d] = this.dormantFlags[last];
            this.keyToDormant.put(movedKey, d);
        }
    }

    private void clearDormant() {
        this.keyToDormant.clear();
        this.dormantCount = 0;
        this.loggedDormantFull = false;
    }

    private boolean isEntryInLastCamRadius(int e) {
        if (!this.lastCamSecValid) {
            return true;
        }
        int dx = this.entrySecX[e] - this.lastCamSecX;
        int dz = this.entrySecZ[e] - this.lastCamSecZ;
        return dx * dx + dz * dz <= getMaxRadiusSq();
    }

    private void pollAsyncTimeline() {
        if (this.timelineSemaphore == VK_NULL_HANDLE || DeviceManager.vkDevice == null) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer counterResult = stack.mallocLong(1);
            int res = vkGetSemaphoreCounterValue(DeviceManager.vkDevice, this.timelineSemaphore, counterResult);
            if (res == VK_SUCCESS) {
                long nowCompleted = counterResult.get(0);
                if (nowCompleted != this.completedTimelineValue) {
                    this.completedTimelineValue = nowCompleted;
                    if (!this.lastCamSecValid) {
                        this.blasChangeGen++;
                    } else if (nowCompleted >= this.earliestInRadiusFirstBuildTimeline) {
                        this.blasChangeGen++;
                        if (nowCompleted >= this.latestInRadiusFirstBuildTimeline) {
                            this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
                            this.latestInRadiusFirstBuildTimeline = 0L;
                        } else {
                            this.earliestInRadiusFirstBuildTimeline = nowCompleted + 1L;
                        }
                    }
                }
            }
        }
    }

    private void waitAsyncQueueIdle() {
        ComputeQueue computeQueue = DeviceManager.getComputeQueue();
        if (computeQueue != null && computeQueue.vkQueue() != null) {
            computeQueue.waitIdle();
            pollAsyncTimeline();
        }
    }

    private void destroyAsyncResources() {
        if (this.asyncFences != null) {
            for (long fence : this.asyncFences) {
                if (fence != VK_NULL_HANDLE) {
                    vkDestroyFence(DeviceManager.vkDevice, fence, null);
                }
            }
            this.asyncFences = null;
        }
        this.asyncCmdBuffers = null;
        this.asyncSlotTimelines = null;
        if (this.asyncCommandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(DeviceManager.vkDevice, this.asyncCommandPool, null);
            this.asyncCommandPool = VK_NULL_HANDLE;
        }
        if (this.timelineSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(DeviceManager.vkDevice, this.timelineSemaphore, null);
            this.timelineSemaphore = VK_NULL_HANDLE;
        }
        if (this.uploadTimelineSemaphore != VK_NULL_HANDLE) {
            if (UploadManager.INSTANCE != null
                    && UploadManager.INSTANCE.getRtUploadTimeline() == this.uploadTimelineSemaphore) {
                UploadManager.INSTANCE.setRtUploadTimeline(VK_NULL_HANDLE);
            }
            var transferQueue = DeviceManager.getTransferQueue();
            if (transferQueue != null && transferQueue.vkQueue() != null) {
                transferQueue.waitIdle();
            }
            vkDestroySemaphore(DeviceManager.vkDevice, this.uploadTimelineSemaphore, null);
            this.uploadTimelineSemaphore = VK_NULL_HANDLE;
        }
        this.lastSubmittedTimelineValue = 0L;
    }

    private void resetEntryArrays() {
        Arrays.fill(this.entryActive, false);
        Arrays.fill(this.entryQueuedDirty, false);
        Arrays.fill(this.entryDirtyPos, -1);
        Arrays.fill(this.entryInPromoteList, false);
        Arrays.fill(this.entryAsHandle, VK_NULL_HANDLE);
        Arrays.fill(this.entryAsDevAddr, 0L);
        Arrays.fill(this.entryPageIdx, -1);
        Arrays.fill(this.entrySlot, -1);
        Arrays.fill(this.entryReadyTimeline, 0L);
        Arrays.fill(this.entryGen, 0L);
        Arrays.fill(this.pendingNewHandle, VK_NULL_HANDLE);
        this.activeEntryCount = 0;
        this.dirtyCount = 0;
        this.pendingPromoteCount = 0;
        this.freeEntryTop = MAX_ENTRIES;
        for (int i = 0; i < MAX_ENTRIES; i++) {
            this.freeEntries[i] = MAX_ENTRIES - 1 - i;
        }
    }
}
