package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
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
    public static final int LAYER_WATER = 3;

    public static final int AS_ALIGNMENT = 256;
    public static final long PAGE_SIZE = 32L * 1024L * 1024L;
    public static final long TRANSIENT_PAGE_SIZE = 16L * 1024L * 1024L;
    public static final long INITIAL_SCRATCH_SIZE = 8L * 1024L * 1024L;
    private static final int SCRATCH_SLOTS = 2;
    public static final int MAX_PENDING_COMPACT = 192;
    public static final int MAX_BLAS_BUILDS_PER_FRAME = 12;
    public static final int MAX_COMPACTIONS_PER_FRAME = 12;
    private static final long MAX_QUEUE_CPU_BUDGET_NS = 1_500_000L; // 1.5 ms CPU budget guard
    public static final int MAX_ENTRIES = 16384;
    public static final int INVALID_ENTRY = -1;
    private static final double COMPACT_RATIO_THRESHOLD = 0.90;
    private static final int MAX_PAGES = 64;
    private static final int MAX_ASYNC_DEFERRED_DESTROYS = 4096;
    private static final int INITIAL_GD_CAPACITY = 4096;
    private static final int MAX_GD_DESTROYS_PER_FRAME = 128;
    private static final long MAX_GD_DRAIN_BUDGET_NS = 300_000L;
    private static final int GD_BACKLOG_SCALE_THRESHOLD = 1024;
    private static final long PREWARM_MIN_VRAM_MIB = 4096L;
    private static final int PREWARM_COMPACTED_PAGES = 2;
    private static final int PREWARM_TRANSIENT_PAGES = 1;
    /** Completely empty pages kept resident per pool (transient vs compacted) as warm hysteresis. */
    private static final int WARM_TRANSIENT_PAGES = 1;
    private static final int WARM_COMPACTED_PAGES = 1;
    private static final int PAGE_RECLAIM_INTERVAL_FRAMES = 60;
    private static final int MAX_PAGE_RECLAIMS_PER_PASS = 2;
    private static final long RESIDENCY_CPU_BUDGET_NS = 400_000L; // <= 0.4 ms per-frame time-slice budget
    /** Buffers read by async compute BLAS builds, retired only after the compute timeline passes. */
    private static final int MAX_DEFERRED_BUFFER_FREES = 1024;
    /** Build radius margin around effective RT radius. */
    private static final int BUILD_MARGIN_CHUNKS = 1;
    /** Entries beyond {@code effectiveRtRadius + EVICT_MARGIN} are evicted to the dormant table (F-10). */
    private static final int EVICT_MARGIN_CHUNKS = 3;
    /** Dormant sections within {@code effectiveRtRadius + RESTORE_MARGIN} are re-queued (matches build margin). */
    private static final int RESTORE_MARGIN_CHUNKS = BUILD_MARGIN_CHUNKS;
    private static final int RESIDENCY_RETRY_FRAMES = 30;
    private static final int DORMANT_INITIAL_CAPACITY = 16384;
    private static final int DORMANT_MAX_CAPACITY = 1 << 18;

    // P2-C / S1: 2x2x2 Far BLAS clustering (LAYER_SOLID only) with widened hysteresis (SPLIT=6, MERGE=12)
    private static final int MAX_CLUSTERS = 4096;
    private static final int FAR_CLUSTER_MERGE_DIST = 12;
    private static final int FAR_CLUSTER_MERGE_DIST_SQ = FAR_CLUSTER_MERGE_DIST * FAR_CLUSTER_MERGE_DIST;
    private static final int FAR_CLUSTER_SPLIT_DIST = 6;
    private static final int FAR_CLUSTER_SPLIT_DIST_SQ = FAR_CLUSTER_SPLIT_DIST * FAR_CLUSTER_SPLIT_DIST;
    private static final int MAX_CLUSTER_SPLITS_PER_UPDATE = 4;
    private static final int MAX_CLUSTER_MERGES_PER_UPDATE = 2;
    private static final int TRANSFORM_MATRIX_BYTES = 48; // 3x4 float row-major (16-byte aligned)

    // S1: Near-camera (<= 32m = 2 chunks) immediate BLAS promotion vs 4-frame batched distant promotion
    private static final int NEAR_CAMERA_IMMEDIATE_DIST_CHUNKS = 2;
    private static final int NEAR_CAMERA_IMMEDIATE_DIST_SQ =
            NEAR_CAMERA_IMMEDIATE_DIST_CHUNKS * NEAR_CAMERA_IMMEDIATE_DIST_CHUNKS;
    private static final long DISTANT_PROMOTE_BATCH_INTERVAL_FRAMES = 4L;

    // P2-C: Batched compaction swaps & dirty-slot mutation log
    private static final int COMPACT_SWAP_BATCH_THRESHOLD = 64;
    private static final long COMPACT_SWAP_INTERVAL_FRAMES = 45L;
    public static final int MUTATION_LOG_CAPACITY = 8192;
    private static final int MAX_PENDING_FIRST_BUILD_ENTRIES = 256;

    // P2-C: VK_EXT_memory_budget dynamic RT radius guard
    private static final int VRAM_CHECK_INTERVAL_FRAMES = 30;
    private static final int MIN_EFFECTIVE_RT_RADIUS = 6;
    private static final float VRAM_PRESSURE_HIGH_RATIO = 0.85f;
    private static final float VRAM_PRESSURE_LOW_RATIO = 0.72f;
    private static final long VRAM_RESTORE_COOLDOWN_FRAMES = 180L;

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

        default void writeSlotExtra(int slot, int areaIndex, int layer, long vertDevAddr, int firstVert, int flags,
                                    int secX, int secY, int secZ, int extraW) {
            writeSlot(slot, areaIndex, layer, vertDevAddr, firstVert, flags, secX, secY, secZ);
        }

        default void writeFarOverflowSlot(int extSlot, int firstVert5, int firstVert6, int firstVert7) {
        }
    }

    private static final int AS_STORAGE_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int SCRATCH_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int TRANSFORM_INPUT_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    private static final class AsPage {
        final long id;
        final Buffer buffer;
        final long size;
        final boolean isTransient;
        long[] freeOffsets = new long[256];
        long[] freeSizes = new long[256];
        int freeCount = 1;

        AsPage(long id, Buffer buffer, long size, boolean isTransient) {
            this.id = id;
            this.buffer = buffer;
            this.size = size;
            this.isTransient = isTransient;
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
    private final Long2IntOpenHashMap clusterKeyToEntry = new Long2IntOpenHashMap(2048);
    private final Long2IntOpenHashMap sectionKeyToCluster = new Long2IntOpenHashMap(8192);
    // S2: Per-area O(entries in area) intrusive doubly-linked lists for active and dormant entries
    private final Int2IntOpenHashMap areaActiveHead = new Int2IntOpenHashMap(256);
    private final int[] entryAreaPrev = new int[MAX_ENTRIES];
    private final int[] entryAreaNext = new int[MAX_ENTRIES];
    private final Int2IntOpenHashMap areaDormantHead = new Int2IntOpenHashMap(512);
    private final AsPage[] pages = new AsPage[MAX_PAGES];
    private int pageCount = 0;
    private long nextPageId = 1L;
    private boolean prewarmedPages = false;

    private Buffer farTransformBuffer;
    private long farTransformDevAddr = 0L;

    private final Buffer[] scratchBuffers = new Buffer[SCRATCH_SLOTS];
    private final long[] scratchSizes = new long[SCRATCH_SLOTS];
    private final long[] scratchSlotTimelines = new long[SCRATCH_SLOTS];
    private int scratchSlotCount = 0;
    private int activeScratchSlot = 0;
    private long compactQueryPool = VK_NULL_HANDLE;
    private boolean compactQueryPoolInitialized = false;
    private long compactQueryPoolInitTimeline = 0L;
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
    private long earliestNearFirstBuildTimeline = Long.MAX_VALUE;
    private long latestNearFirstBuildTimeline = 0L;
    private boolean pendingDistantBlasGenBump = false;
    private long lastBlasGenBumpFrame = 0L;
    private SlotHost slotHost;
    private boolean residencyValid = false;
    private int residencyCamSecX = 0;
    private int residencyCamSecZ = 0;
    private int lastResidencyRadius = -1;
    private long lastResidencyFrame = 0L;
    private boolean hasPendingNearClusterSplits = false;
    private boolean residencyActiveInProgress = false;
    private int residencyActiveCursor = -1;
    private boolean residencyDormantInProgress = false;
    private int residencyDormantCursor = -1;
    private boolean residencyFullMode = false;
    private boolean residencyMoreSplitsNeeded = false;
    private boolean loggedDormantFull = false;

    // VRAM budget guard (zero-alloc reusable stats struct)
    private final MemoryManager.VramStats vramStats = new MemoryManager.VramStats();
    private int vramRadiusPenalty = 0;
    private long lastVramPressureFrame = 0L;
    private long lastVramLogFrame = -1000L;

    // Batched compaction swap & mutation log for dirty-slot TLAS updates
    private long lastCompactSwapFrame = 0L;
    private final int[] mutationEntryLog = new int[MUTATION_LOG_CAPACITY];
    private long mutationSeq = 0L;

    // Async compute resources (Phase 0b)
    private long asyncCommandPool = VK_NULL_HANDLE;
    private VkCommandBuffer[] asyncCmdBuffers;
    private long[] asyncFences;
    private long[] asyncSlotTimelines;
    private long timelineSemaphore = VK_NULL_HANDLE;
    private long nextTimelineValue = 1L;
    private long lastSubmittedTimelineValue = 0L;
    private long completedTimelineValue = 0L;
    /** Highest timeline value among BLASes actually promoted/visible in {@code entryAsDevAddr} (<= completedTimelineValue). */
    private long promotedTimelineValue = 0L;
    /** Highest timeline value already waited on by GraphicsQueue via VkTimelineSemaphoreSubmitInfo. */
    private long waitedGraphicsTimelineValue = 0L;
    private final long[] pendingFirstBuildTimelines = new long[16];
    private int pendingFirstBuildCount = 0;
    private final int[] pendingFirstBuildEntries = new int[MAX_PENDING_FIRST_BUILD_ENTRIES];
    private final long[] pendingFirstBuildEntryTimelines = new long[MAX_PENDING_FIRST_BUILD_ENTRIES];
    private int pendingFirstBuildEntryCount = 0;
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
    private int[] dormantOpaqueVertCount = new int[DORMANT_INITIAL_CAPACITY];
    private byte[] dormantFlags = new byte[DORMANT_INITIAL_CAPACITY];
    private long[] dormantLocalAabb = new long[DORMANT_INITIAL_CAPACITY];
    private int[] dormantAreaPrev = new int[DORMANT_INITIAL_CAPACITY];
    private int[] dormantAreaNext = new int[DORMANT_INITIAL_CAPACITY];
    private int dormantCount = 0;

    // Packed deferred async AS destroy list (O(1) insert, O(active) drain)
    private final long[] ddTimeline = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddHandle = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final int[] ddPage = new int[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddOffset = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private final long[] ddSize = new long[MAX_ASYNC_DEFERRED_DESTROYS];
    private int ddCount = 0;

    // Primitive power-of-2 graphics-deferred AS destroy ring (zero per-BLAS lambda allocations)
    private long[] gdHandle = new long[INITIAL_GD_CAPACITY];
    private int[] gdPageIdx = new int[INITIAL_GD_CAPACITY];
    private long[] gdOffset = new long[INITIAL_GD_CAPACITY];
    private long[] gdSize = new long[INITIAL_GD_CAPACITY];
    private int[] gdEpoch = new int[INITIAL_GD_CAPACITY];
    private long[] gdPageId = new long[INITIAL_GD_CAPACITY];
    private long[] gdRetireFrame = new long[INITIAL_GD_CAPACITY];
    private int gdHead = 0;
    private int gdCount = 0;
    private long gdTotalEnqueued = 0L;
    private long gdTotalDrained = 0L;

    // Entry arrays (SoA for zero GC allocation)
    private final long[] entryKey = new long[MAX_ENTRIES];
    private final int[] entryAreaIndex = new int[MAX_ENTRIES];
    private final int[] entryInAreaIndex = new int[MAX_ENTRIES];
    private final int[] entryLayer = new int[MAX_ENTRIES];
    private final int[] entrySecX = new int[MAX_ENTRIES];
    private final int[] entrySecY = new int[MAX_ENTRIES];
    private final int[] entrySecZ = new int[MAX_ENTRIES];
    private final int[] entrySlot = new int[MAX_ENTRIES];
    private final int[] entryExtSlot = new int[MAX_ENTRIES];
    private final byte[] entryMetaFlags = new byte[MAX_ENTRIES];
    private final long[] entryLocalAabb = new long[MAX_ENTRIES];
    private final boolean[] entryIsCluster = new boolean[MAX_ENTRIES];
    private final int[] entryClusterId = new int[MAX_ENTRIES];

    // Compact 2x2x2 far cluster sub-section pool (MAX_CLUSTERS * 8 sub-slots)
    private final int[] freeClusterIds = new int[MAX_CLUSTERS];
    private int freeClusterTop = 0;
    private final int[] clusterSubMask = new int[MAX_CLUSTERS];
    private final long[] clusterSubSecKey = new long[MAX_CLUSTERS * 8];
    private final int[] clusterSubInArea = new int[MAX_CLUSTERS * 8];
    private final int[] clusterSubFirstVert = new int[MAX_CLUSTERS * 8];
    private final int[] clusterSubVertCount = new int[MAX_CLUSTERS * 8];
    private final int[] clusterSubOpaqueVertCount = new int[MAX_CLUSTERS * 8];
    private final byte[] clusterSubMetaFlags = new byte[MAX_CLUSTERS * 8];

    private final long[] entryAsHandle = new long[MAX_ENTRIES];
    private final long[] entryAsDevAddr = new long[MAX_ENTRIES];
    private final int[] entryPageIdx = new int[MAX_ENTRIES];
    private final long[] entryPageOffset = new long[MAX_ENTRIES];
    private final long[] entryAsSize = new long[MAX_ENTRIES];
    private final long[] entryReadyTimeline = new long[MAX_ENTRIES];
    private final long[] entryGen = new long[MAX_ENTRIES];

    // Pending async replacement or batched-compaction BLAS (avoids 1-frame flicker & TLAS storms)
    private final long[] pendingNewHandle = new long[MAX_ENTRIES];
    private final long[] pendingNewDevAddr = new long[MAX_ENTRIES];
    private final int[] pendingNewPageIdx = new int[MAX_ENTRIES];
    private final long[] pendingNewOffset = new long[MAX_ENTRIES];
    private final long[] pendingNewSize = new long[MAX_ENTRIES];
    private final long[] pendingNewTimeline = new long[MAX_ENTRIES];
    private final long[] pendingNewGen = new long[MAX_ENTRIES];
    private final boolean[] pendingNewIsCompaction = new boolean[MAX_ENTRIES];
    private final int[] pendingPromoteList = new int[MAX_ENTRIES];
    private final boolean[] entryInPromoteList = new boolean[MAX_ENTRIES];
    private int pendingPromoteCount = 0;

    private final long[] pendingVertDevAddr = new long[MAX_ENTRIES];
    private final long[] pendingVertBufSize = new long[MAX_ENTRIES];
    private final int[] pendingFirstVert = new int[MAX_ENTRIES];
    private final int[] pendingVertCount = new int[MAX_ENTRIES];
    private final int[] pendingOpaqueVertCount = new int[MAX_ENTRIES];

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

    // Reusable per-frame selection & cluster scratch arrays (zero GC alloc)
    private final int[] selectedBuildIndices = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final double[] selectedBuildDistSq = new double[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] selectedSplitEntries = new int[MAX_CLUSTER_SPLITS_PER_UPDATE];
    private final int[] selectedSplitDistSq = new int[MAX_CLUSTER_SPLITS_PER_UPDATE];
    private final int[] selectedCompactSlots = new int[MAX_COMPACTIONS_PER_FRAME];
    private final long[] selectedCompactSizes = new long[MAX_COMPACTIONS_PER_FRAME];
    private final int[] batchBuiltEntries = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] batchCompactQueries = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltHandles = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] batchBuiltPages = new int[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltOffsets = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltSizes = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final long[] batchBuiltGens = new long[MAX_BLAS_BUILDS_PER_FRAME];
    private final int[] tmpClusterFirstVerts = new int[8];
    private final int[] tmpClusterVertCounts = new int[8];
    private final int[] tmpClusterSubIndices = new int[8];
    private final int[] tmpSplitInArea = new int[8];
    private final int[] tmpSplitFirstVert = new int[8];
    private final int[] tmpSplitVertCount = new int[8];
    private final int[] tmpSplitOpaqueVertCount = new int[8];
    private final int[] tmpSplitFlags = new int[8];
    private final int[] tmpSplitSub = new int[8];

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
        this.clusterKeyToEntry.defaultReturnValue(INVALID_ENTRY);
        this.sectionKeyToCluster.defaultReturnValue(INVALID_ENTRY);
        this.keyToDormant.defaultReturnValue(-1);
        this.areaActiveHead.defaultReturnValue(-1);
        this.areaDormantHead.defaultReturnValue(-1);
        Arrays.fill(this.dormantAreaPrev, -1);
        Arrays.fill(this.dormantAreaNext, -1);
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

    private static long packClusterKey(int areaIndex, int groupSecX, int groupSecY, int groupSecZ, int layer) {
        int localIdx = ((groupSecX >> 1) & 0x3)
                | (((groupSecZ >> 1) & 0x3) << 2)
                | (((groupSecY >> 1) & 0x7) << 4);
        return (((long) areaIndex & 0xFFFFFFFFL) << 20)
                | ((long) localIdx << 4)
                | (layer & 0xFL);
    }

    private static int packSubIndex(int secX, int secY, int secZ) {
        return (secX & 1) | ((secY & 1) << 1) | ((secZ & 1) << 2);
    }

    private void createFarTransformBuffer() {
        long bytes = 8L * TRANSFORM_MATRIX_BYTES;
        this.farTransformBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtFarClusterTransforms",
                bytes,
                TRANSFORM_INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                this.concurrentSharing
        );
        this.farTransformDevAddr = this.farTransformBuffer.getDeviceAddress();
        long ptr = this.farTransformBuffer.getDataPtr();
        if (ptr != 0L) {
            final float s = RtBufferUtil.SNORM_POSITION_SCALE;
            final float baseOff = RtBufferUtil.SECTION_POS_OFFSET;
            for (int sub = 0; sub < 8; sub++) {
                float ox = (sub & 1) * 16.0f + baseOff;
                float oy = ((sub >> 1) & 1) * 16.0f + baseOff;
                float oz = ((sub >> 2) & 1) * 16.0f + baseOff;
                long mPtr = ptr + (long) sub * TRANSFORM_MATRIX_BYTES;
                MemoryUtil.memPutFloat(mPtr + 0L, s);
                MemoryUtil.memPutFloat(mPtr + 4L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 8L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 12L, ox);
                MemoryUtil.memPutFloat(mPtr + 16L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 20L, s);
                MemoryUtil.memPutFloat(mPtr + 24L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 28L, oy);
                MemoryUtil.memPutFloat(mPtr + 32L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 36L, 0.0f);
                MemoryUtil.memPutFloat(mPtr + 40L, s);
                MemoryUtil.memPutFloat(mPtr + 44L, oz);
            }
        }
    }

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0 || DeviceManager.vkDevice == null || !DeviceManager.rayQuerySupported) {
            return;
        }
        this.framesNum = framesNum;
        this.asyncEnabled = HybridConfig.useRtAsyncBuild();
        this.concurrentSharing = this.asyncEnabled;
        this.scratchSlotCount = this.asyncEnabled ? SCRATCH_SLOTS : 1;
        for (int s = 0; s < this.scratchSlotCount; s++) {
            this.scratchSizes[s] = INITIAL_SCRATCH_SIZE;
            this.scratchSlotTimelines[s] = 0L;
            this.scratchBuffers[s] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtBlasScratch_" + s,
                    this.scratchSizes[s],
                    SCRATCH_USAGE,
                    MemoryTypes.GPU_MEM,
                    this.concurrentSharing
            );
        }
        this.activeScratchSlot = 0;
        this.compactQueryPoolInitTimeline = 0L;
        this.promotedTimelineValue = 0L;
        this.waitedGraphicsTimelineValue = 0L;
        this.pendingFirstBuildCount = 0;
        this.pendingFirstBuildEntryCount = 0;
        this.vramRadiusPenalty = 0;
        this.lastVramPressureFrame = 0L;
        this.lastCompactSwapFrame = 0L;
        createFarTransformBuffer();
        createCompactQueryPool();
        prewarmAsPages();
        if (this.asyncEnabled) {
            initAsyncResources(framesNum);
        }
        this.initialized = true;
        this.epoch++;
        this.lastCamSecValid = false;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.earliestNearFirstBuildTimeline = Long.MAX_VALUE;
        this.latestNearFirstBuildTimeline = 0L;
        this.pendingDistantBlasGenBump = false;
        this.lastBlasGenBumpFrame = 0L;
        this.mutationSeq += MUTATION_LOG_CAPACITY + 1L;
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
        for (int i = 0; i < this.ddCount; i++) {
            scheduleGraphicsDeferredDestroy(this.ddHandle[i], this.ddPage[i], this.ddOffset[i], this.ddSize[i]);
            this.ddHandle[i] = VK_NULL_HANDLE;
            this.ddTimeline[i] = 0L;
        }
        this.ddCount = 0;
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
        // Increment epoch before reclaiming pages so earlier deferred AS-destroy ops do not mutate
        // the reset page table, and flush all queued AS destroys in ONE frameOp BEFORE freeing the
        // backing page buffers so Vulkan destruction order holds.
        this.epoch++;
        MemoryManager mm = MemoryManager.getInstance();
        if (this.gdCount > 0) {
            long flushTarget = this.gdTotalEnqueued;
            if (mm != null) {
                mm.addFrameOp(() -> drainGraphicsDeferredDestroysUpTo(flushTarget));
            } else {
                drainGraphicsDeferredDestroysUpTo(flushTarget);
            }
        }
        for (int i = 0; i < this.pageCount; i++) {
            AsPage page = this.pages[i];
            if (page != null && page.buffer != null) {
                long bufId = page.buffer.getId();
                long alloc = page.buffer.getAllocation();
                if (mm != null) {
                    mm.addFrameOp(() -> MemoryManager.freeBuffer(bufId, alloc));
                } else {
                    MemoryManager.freeBuffer(bufId, alloc);
                }
            }
            this.pages[i] = null;
        }
        this.pageCount = 0;
        this.prewarmedPages = false;
        this.keyToEntry.clear();
        this.clusterKeyToEntry.clear();
        this.sectionKeyToCluster.clear();
        this.areaActiveHead.clear();
        resetEntryArrays();
        this.lastCamSecValid = false;
        this.residencyValid = false;
        this.hasPendingNearClusterSplits = false;
        resetResidencyScanState();
        this.vramRadiusPenalty = 0;
        this.lastVramPressureFrame = 0L;
        this.lastCompactSwapFrame = 0L;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.earliestNearFirstBuildTimeline = Long.MAX_VALUE;
        this.latestNearFirstBuildTimeline = 0L;
        this.pendingDistantBlasGenBump = false;
        this.lastBlasGenBumpFrame = 0L;
        this.promotedTimelineValue = 0L;
        this.waitedGraphicsTimelineValue = 0L;
        this.pendingFirstBuildCount = 0;
        this.pendingFirstBuildEntryCount = 0;
        this.compactQueryPoolInitTimeline = 0L;
        Arrays.fill(this.scratchSlotTimelines, 0L);
        this.mutationSeq += MUTATION_LOG_CAPACITY + 1L;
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
        int defaultOpaqueVerts = (layer == LAYER_CUTOUT) ? 0 : vertCount;
        return enqueueBuild(
                areaIndex, inAreaIndex, secX, secY, secZ, layer,
                vertDevAddr, vertBufSize, firstVert, vertCount, defaultOpaqueVerts, metaFlags
        );
    }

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
            int opaqueVertCount,
            int metaFlags
    ) {
        return enqueueBuild(
                areaIndex, inAreaIndex, secX, secY, secZ, layer,
                vertDevAddr, vertBufSize, firstVert, vertCount, opaqueVertCount, metaFlags, 0L
        );
    }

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
            int opaqueVertCount,
            int metaFlags,
            long packedLocalAabb
    ) {
        if (!this.initialized || vertDevAddr == 0L || vertCount < 4 || (vertCount & 3) != 0) {
            return INVALID_ENTRY;
        }
        int clampedOpaque = (layer == LAYER_CUTOUT) ? Math.clamp(opaqueVertCount & ~3, 0, vertCount) : vertCount;
        long key = packKey(areaIndex, inAreaIndex, layer);

        // If already belonging to a 2x2x2 far cluster, update its sub-slot in place.
        int existingCluster = this.sectionKeyToCluster.get(key);
        if (existingCluster != INVALID_ENTRY && this.entryActive[existingCluster] && this.entryIsCluster[existingCluster]) {
            removeDormant(key);
            updateClusterSubSection(
                    existingCluster, key, inAreaIndex, secX, secY, secZ,
                    vertDevAddr, vertBufSize, firstVert, vertCount, clampedOpaque, metaFlags
            );
            return this.entrySlot[existingCluster];
        }

        int e = this.keyToEntry.get(key);
        if (e == INVALID_ENTRY) {
            if (isSectionBeyondEvictRadius(secX, secZ)) {
                storeDormant(key, secX, secY, secZ, vertDevAddr, vertBufSize, firstVert, vertCount, clampedOpaque, metaFlags, packedLocalAabb);
                return INVALID_ENTRY;
            }
            if (shouldUseFarCluster(secX, secZ, layer)) {
                int ce = upsertFarClusterSubSection(
                        areaIndex, inAreaIndex, key, secX, secY, secZ, layer,
                        vertDevAddr, vertBufSize, firstVert, vertCount, clampedOpaque, metaFlags
                );
                if (ce != INVALID_ENTRY) {
                    removeDormant(key);
                    return this.entrySlot[ce];
                }
            }
            if (this.freeEntryTop == 0) {
                storeDormant(key, secX, secY, secZ, vertDevAddr, vertBufSize, firstVert, vertCount, clampedOpaque, metaFlags, packedLocalAabb);
                return INVALID_ENTRY;
            }
            removeDormant(key);
            e = activateEntry(key, areaIndex, inAreaIndex, layer);
        }
        return assignSlotAndQueue(e, secX, secY, secZ, vertDevAddr, vertBufSize, firstVert, vertCount, clampedOpaque, metaFlags, packedLocalAabb);
    }

    private int activateEntry(long key, int areaIndex, int inAreaIndex, int layer) {
        int e = this.freeEntries[--this.freeEntryTop];
        this.keyToEntry.put(key, e);
        this.entryKey[e] = key;
        this.entryAreaIndex[e] = areaIndex;
        linkActiveToArea(e, areaIndex);
        this.entryInAreaIndex[e] = inAreaIndex;
        this.entryLayer[e] = layer;
        this.entrySlot[e] = -1;
        this.entryExtSlot[e] = -1;
        this.entryLocalAabb[e] = 0L;
        this.entryIsCluster[e] = false;
        this.entryClusterId[e] = -1;
        this.entryActive[e] = true;
        this.entryActiveListPos[e] = this.activeEntryCount;
        this.activeEntries[this.activeEntryCount++] = e;
        this.entryAsHandle[e] = VK_NULL_HANDLE;
        this.entryAsDevAddr[e] = 0L;
        this.entryPageIdx[e] = -1;
        this.entryReadyTimeline[e] = 0L;
        this.pendingNewHandle[e] = VK_NULL_HANDLE;
        this.pendingNewIsCompaction[e] = false;
        return e;
    }

    private int activateClusterEntry(long clusterKey, int areaIndex, int groupSecX, int groupSecY, int groupSecZ, int layer) {
        if (this.freeEntryTop == 0 || this.freeClusterTop == 0) {
            return INVALID_ENTRY;
        }
        int e = this.freeEntries[--this.freeEntryTop];
        int cid = this.freeClusterIds[--this.freeClusterTop];
        this.clusterKeyToEntry.put(clusterKey, e);
        this.entryKey[e] = clusterKey;
        this.entryAreaIndex[e] = areaIndex;
        linkActiveToArea(e, areaIndex);
        this.entryInAreaIndex[e] = -1;
        this.entryLayer[e] = layer;
        this.entrySecX[e] = groupSecX;
        this.entrySecY[e] = groupSecY;
        this.entrySecZ[e] = groupSecZ;
        this.entrySlot[e] = -1;
        this.entryExtSlot[e] = -1;
        this.entryMetaFlags[e] = (byte) (layer & 0x3);
        this.entryLocalAabb[e] = 0L;
        this.entryIsCluster[e] = true;
        this.entryClusterId[e] = cid;
        this.clusterSubMask[cid] = 0;
        this.entryActive[e] = true;
        this.entryActiveListPos[e] = this.activeEntryCount;
        this.activeEntries[this.activeEntryCount++] = e;
        this.entryAsHandle[e] = VK_NULL_HANDLE;
        this.entryAsDevAddr[e] = 0L;
        this.entryPageIdx[e] = -1;
        this.entryReadyTimeline[e] = 0L;
        this.pendingNewHandle[e] = VK_NULL_HANDLE;
        this.pendingNewIsCompaction[e] = false;
        return e;
    }

    private int upsertFarClusterSubSection(
            int areaIndex,
            int inAreaIndex,
            long secKey,
            int secX,
            int secY,
            int secZ,
            int layer,
            long vertDevAddr,
            long vertBufSize,
            int firstVert,
            int vertCount,
            int opaqueVertCount,
            int metaFlags
    ) {
        int gx = secX & ~1;
        int gy = secY & ~1;
        int gz = secZ & ~1;
        long clusterKey = packClusterKey(areaIndex, gx, gy, gz, layer);
        int e = this.clusterKeyToEntry.get(clusterKey);
        if (e == INVALID_ENTRY) {
            e = activateClusterEntry(clusterKey, areaIndex, gx, gy, gz, layer);
            if (e == INVALID_ENTRY) {
                return INVALID_ENTRY;
            }
        }
        updateClusterSubSection(
                e, secKey, inAreaIndex, secX, secY, secZ,
                vertDevAddr, vertBufSize, firstVert, vertCount, opaqueVertCount, metaFlags
        );
        return e;
    }

    private void updateClusterSubSection(
            int e,
            long secKey,
            int inAreaIndex,
            int secX,
            int secY,
            int secZ,
            long vertDevAddr,
            long vertBufSize,
            int firstVert,
            int vertCount,
            int opaqueVertCount,
            int metaFlags
    ) {
        int cid = this.entryClusterId[e];
        int sub = packSubIndex(secX, secY, secZ);
        int base = (cid << 3) + sub;
        this.clusterSubMask[cid] |= (1 << sub);
        this.clusterSubSecKey[base] = secKey;
        this.clusterSubInArea[base] = inAreaIndex;
        this.clusterSubFirstVert[base] = firstVert;
        this.clusterSubVertCount[base] = vertCount;
        this.clusterSubOpaqueVertCount[base] = opaqueVertCount;
        this.clusterSubMetaFlags[base] = (byte) metaFlags;
        this.sectionKeyToCluster.put(secKey, e);

        if (this.entrySlot[e] < 0 && this.slotHost != null) {
            this.entrySlot[e] = this.slotHost.acquireSlot();
        }
        this.pendingVertDevAddr[e] = vertDevAddr;
        this.pendingVertBufSize[e] = vertBufSize;
        this.entryGen[e]++;
        markEntryDirty(e);
    }

    private int assignSlotAndQueue(int e, int secX, int secY, int secZ, long vertDevAddr, long vertBufSize,
                                   int firstVert, int vertCount, int opaqueVertCount, int metaFlags,
                                   long packedLocalAabb) {
        int slot = this.entrySlot[e];
        if (slot < 0 && this.slotHost != null) {
            slot = this.slotHost.acquireSlot();
            this.entrySlot[e] = slot;
        }
        this.entrySecX[e] = secX;
        this.entrySecY[e] = secY;
        this.entrySecZ[e] = secZ;
        this.entryMetaFlags[e] = (byte) metaFlags;
        this.entryLocalAabb[e] = packedLocalAabb;
        this.pendingVertDevAddr[e] = vertDevAddr;
        this.pendingVertBufSize[e] = vertBufSize;
        this.pendingFirstVert[e] = firstVert;
        this.pendingVertCount[e] = vertCount;
        this.pendingOpaqueVertCount[e] = opaqueVertCount;
        this.entryGen[e]++;

        int alphaFirstVert = (this.entryLayer[e] == LAYER_CUTOUT && opaqueVertCount > 0 && opaqueVertCount < vertCount)
                ? (firstVert + opaqueVertCount)
                : firstVert;
        markEntryDirty(e);
        if (slot >= 0 && this.slotHost != null) {
            this.slotHost.writeSlotExtra(slot, this.entryAreaIndex[e], this.entryLayer[e], vertDevAddr, firstVert,
                    metaFlags, secX, secY, secZ, alphaFirstVert);
        }
        return slot;
    }

    public int getSlotForKey(int areaIndex, int inAreaIndex, int layer) {
        long key = packKey(areaIndex, inAreaIndex, layer);
        int e = this.keyToEntry.get(key);
        if (e != INVALID_ENTRY) {
            return this.entrySlot[e];
        }
        int ce = this.sectionKeyToCluster.get(key);
        return ce != INVALID_ENTRY ? this.entrySlot[ce] : -1;
    }

    public void updatePendingAreaAddress(int areaIndex, int layer, long newVertDevAddr, long newVertBufSize) {
        if (newVertDevAddr == 0L) {
            return;
        }
        // S2: O(entries in area) scan via per-area intrusive linked lists instead of scanning all active + dormant entries.
        for (int e = this.areaActiveHead.get(areaIndex); e >= 0; e = this.entryAreaNext[e]) {
            if (this.entryLayer[e] == layer) {
                this.pendingVertDevAddr[e] = newVertDevAddr;
                this.pendingVertBufSize[e] = newVertBufSize;
            }
        }
        for (int d = this.areaDormantHead.get(areaIndex); d >= 0; d = this.dormantAreaNext[d]) {
            if (unpackKeyLayer(this.dormantKey[d]) == layer) {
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
        int ce = this.sectionKeyToCluster.remove(key);
        if (ce != INVALID_ENTRY && this.entryActive[ce] && this.entryIsCluster[ce]) {
            int cid = this.entryClusterId[ce];
            int mask = this.clusterSubMask[cid];
            int base = cid << 3;
            for (int sub = 0; sub < 8; sub++) {
                if ((mask & (1 << sub)) != 0 && this.clusterSubSecKey[base + sub] == key) {
                    mask &= ~(1 << sub);
                    this.clusterSubMask[cid] = mask;
                    this.clusterSubVertCount[base + sub] = 0;
                    break;
                }
            }
            if (mask == 0) {
                this.clusterKeyToEntry.remove(this.entryKey[ce]);
                int freedSlot = this.entrySlot[ce];
                deactivateEntry(ce);
                return freedSlot;
            }
            this.entryGen[ce]++;
            markEntryDirty(ce);
            return -1;
        }
        int e = this.keyToEntry.remove(key);
        if (e == INVALID_ENTRY) {
            return -1;
        }
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        return freedSlot;
    }

    public void removeAreaEntries(int areaIndex, java.util.function.IntConsumer freedSlotCallback) {
        // S2: O(entries in area) removal via per-area intrusive linked lists.
        int d;
        while ((d = this.areaDormantHead.get(areaIndex)) >= 0) {
            removeDormantAt(d);
        }
        int e;
        while ((e = this.areaActiveHead.get(areaIndex)) >= 0) {
            if (!this.entryActive[e]) {
                unlinkActiveFromArea(e);
                continue;
            }
            if (this.entryIsCluster[e]) {
                this.clusterKeyToEntry.remove(this.entryKey[e]);
            } else {
                this.keyToEntry.remove(this.entryKey[e]);
            }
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
        long queueDeadlineNs = System.nanoTime() + MAX_QUEUE_CPU_BUDGET_NS;
        this.frameCounter++;
        this.lastCamSecX = Math.floorDiv((int) Math.floor(camX), 16);
        this.lastCamSecZ = Math.floorDiv((int) Math.floor(camZ), 16);
        this.lastCamSecValid = true;

        if ((this.frameCounter % VRAM_CHECK_INTERVAL_FRAMES) == 0L) {
            updateVramPressureGuard();
        }

        boolean immediateGenBumped = false;
        if (this.asyncEnabled) {
            pollAsyncTimeline();
            immediateGenBumped = promoteCompletedAsyncBuilds();
            drainAsyncDeferredDestroys();
            drainDeferredBufferFrees();
        }
        drainGraphicsDeferredDestroys(false);

        updateResidency();
        if ((this.frameCounter % PAGE_RECLAIM_INTERVAL_FRAMES) == 0L) {
            reclaimEmptyPages(false);
        }

        if (!DeviceManager.rtCapabilities.snormVertexSupported()) {
            if (!this.loggedSnormUnsupported) {
                Initializer.LOGGER.warn("[SectionBlasPool] VK_FORMAT_R16G16B16A16_SNORM AS vertex format unsupported; skipping terrain BLAS builds");
                this.loggedSnormUnsupported = true;
            }
            flushDistantAndCompactionPromotions(immediateGenBumped);
            return false;
        }

        // Gather ready compactions (non-blocking query readback after >= 2 frames)
        int compactCount = gatherReadyCompactions();

        // Select up to MAX_BLAS_BUILDS_PER_FRAME closest dirty entries (also prunes out-of-radius unbuilt entries)
        int buildCount = selectClosestDirtyBuilds(camX, camY, camZ);

        boolean recordedOnGraphics = false;
        if (compactCount > 0 || buildCount > 0) {
            if (this.asyncEnabled) {
                recordAndSubmitAsyncBatch(frameIndex, compactCount, buildCount, queueDeadlineNs);
            } else {
                recordedOnGraphics = recordBatch(graphicsCmd, compactCount, buildCount, 0L, 0, queueDeadlineNs);
                if (this.lastBlasGenBumpFrame == this.frameCounter) {
                    immediateGenBumped = true;
                }
            }
        }
        flushDistantAndCompactionPromotions(immediateGenBumped);
        return recordedOnGraphics;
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

    public long getEntryLocalAabb(int e) {
        return this.entryLocalAabb[e];
    }

    public boolean isEntryFarCluster(int e) {
        return this.entryIsCluster[e];
    }

    public int getEffectiveRtRadius() {
        int userRadius = HybridConfig.RT_RADIUS_CHUNKS;
        return Math.clamp(userRadius - this.vramRadiusPenalty, MIN_EFFECTIVE_RT_RADIUS, userRadius);
    }

    public long getMutationSequence() {
        return this.mutationSeq;
    }

    public int getMutatedEntry(long seq) {
        return this.mutationEntryLog[(int) (seq & (MUTATION_LOG_CAPACITY - 1))];
    }

    private void recordMutation(int e) {
        long seq = this.mutationSeq++;
        this.mutationEntryLog[(int) (seq & (MUTATION_LOG_CAPACITY - 1))] = e;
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

    public long getPromotedTimelineValue() {
        return this.promotedTimelineValue;
    }

    /**
     * Returns the pending timeline wait value ({@code <= completedTimelineValue}) that
     * {@code GraphicsQueue} must wait on before TLAS/shader consumption of newly promoted
     * async-compute BLASes, or {@code 0L} if no unsynchronized promotions exist.
     */
    public long getPendingGraphicsTimelineWaitValue() {
        if (!this.asyncEnabled || this.timelineSemaphore == VK_NULL_HANDLE) {
            return 0L;
        }
        return (this.promotedTimelineValue > this.waitedGraphicsTimelineValue)
                ? this.promotedTimelineValue
                : 0L;
    }

    public void markGraphicsTimelineWaited(long value) {
        if (value > this.waitedGraphicsTimelineValue) {
            this.waitedGraphicsTimelineValue = value;
        }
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
        pollAsyncTimeline();
        drainDeferredBufferFrees();
        if (requiredTimeline <= this.completedTimelineValue) {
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
            for (int i = 0; i < this.ddCount; i++) {
                if (this.ddHandle[i] != VK_NULL_HANDLE) {
                    vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.ddHandle[i], null);
                    this.ddHandle[i] = VK_NULL_HANDLE;
                }
                this.ddTimeline[i] = 0L;
            }
            this.ddCount = 0;
            drainGraphicsDeferredDestroys(true);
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
        this.prewarmedPages = false;
        this.ddCount = 0;
        drainGraphicsDeferredDestroys(true);

        for (int s = 0; s < SCRATCH_SLOTS; s++) {
            if (this.scratchBuffers[s] != null) {
                this.scratchBuffers[s].scheduleFree();
                this.scratchBuffers[s] = null;
            }
            this.scratchSizes[s] = 0L;
            this.scratchSlotTimelines[s] = 0L;
        }
        if (this.farTransformBuffer != null) {
            this.farTransformBuffer.scheduleFree();
            this.farTransformBuffer = null;
            this.farTransformDevAddr = 0L;
        }
        this.scratchSlotCount = 0;
        this.activeScratchSlot = 0;
        this.compactQueryPoolInitTimeline = 0L;
        this.promotedTimelineValue = 0L;
        this.waitedGraphicsTimelineValue = 0L;
        this.pendingFirstBuildCount = 0;
        this.pendingFirstBuildEntryCount = 0;
        this.vramRadiusPenalty = 0;
        this.lastVramPressureFrame = 0L;
        this.lastCompactSwapFrame = 0L;
        flushAllDeferredBufferFrees();
        clearDormant();

        this.keyToEntry.clear();
        this.clusterKeyToEntry.clear();
        this.sectionKeyToCluster.clear();
        this.areaActiveHead.clear();
        resetEntryArrays();
        for (int q = 0; q < MAX_PENDING_COMPACT; q++) {
            this.pcActive[q] = false;
        }
        this.lastSubmittedTimelineValue = 0L;
        this.asyncEnabled = false;
        this.lastCamSecValid = false;
        this.residencyValid = false;
        this.hasPendingNearClusterSplits = false;
        resetResidencyScanState();
        this.lastResidencyRadius = -1;
        this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
        this.latestInRadiusFirstBuildTimeline = 0L;
        this.earliestNearFirstBuildTimeline = Long.MAX_VALUE;
        this.latestNearFirstBuildTimeline = 0L;
        this.pendingDistantBlasGenBump = false;
        this.lastBlasGenBumpFrame = 0L;
        this.mutationSeq += MUTATION_LOG_CAPACITY + 1L;
        this.blasChangeGen++;
    }

    private void recordAndSubmitAsyncBatch(int frameIndex, int compactCount, int buildCount, long queueDeadlineNs) {
        if (this.asyncCommandPool == VK_NULL_HANDLE || this.asyncCmdBuffers == null || this.timelineSemaphore == VK_NULL_HANDLE) {
            return;
        }
        int slot = frameIndex % this.framesNum;
        int scratchSlot = -1;
        for (int s = 0; s < this.scratchSlotCount; s++) {
            int cand = (this.activeScratchSlot + s) % this.scratchSlotCount;
            if (this.scratchSlotTimelines[cand] <= this.completedTimelineValue) {
                scratchSlot = cand;
                break;
            }
        }
        boolean busy = scratchSlot < 0
                || (this.compactQueryPoolInitTimeline > 0L && this.completedTimelineValue < this.compactQueryPoolInitTimeline)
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
            if (UploadManager.INSTANCE.getRtUploadTimeline() != this.uploadTimelineSemaphore) {
                UploadManager.INSTANCE.syncUploads();
                UploadManager.INSTANCE.setRtUploadTimeline(this.uploadTimelineSemaphore);
            }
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

            recordBatch(cmd, compactCount, buildCount, signalValue, scratchSlot, queueDeadlineNs);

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
            this.scratchSlotTimelines[scratchSlot] = signalValue;
            this.activeScratchSlot = (scratchSlot + 1) % this.scratchSlotCount;
            this.lastSubmittedTimelineValue = signalValue;
        }
    }

    private boolean recordBatch(VkCommandBuffer cmd, int compactCount, int buildCount, long timelineValue, int scratchSlot, long queueDeadlineNs) {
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
            // 1. Execute ready compactions first (always into persistent compacted pages;
            //    swaps are batched in flushDistantAndCompactionPromotions() to avoid per-frame TLAS rebuild storms).
            int executedCompactions = 0;
            boolean anyNearChanged = false;
            boolean anyDistantChanged = false;
            for (int i = 0; i < compactCount; i++) {
                if (executedCompactions > 0 && System.nanoTime() >= queueDeadlineNs) {
                    break;
                }
                int q = this.selectedCompactSlots[i];
                long compactedSize = this.selectedCompactSizes[i];
                int e = this.pcEntryIdx[q];
                long srcHandle = this.pcUncompactedHandle[q];
                if (!this.entryActive[e] || this.entryGen[e] != this.pcGen[q] || this.entryAsHandle[e] != srcHandle) {
                    this.pcActive[q] = false;
                    continue;
                }
                this.pcActive[q] = false;

                if (srcHandle == VK_NULL_HANDLE) {
                    continue;
                }
                long alignedCompactSize = RtBufferUtil.alignUp(compactedSize, AS_ALIGNMENT);
                long dstAlloc = allocAsSlice(alignedCompactSize, false);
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

                // Stage compacted handle for batched swap (async waits for timelineValue; sync is ready after barrier).
                replacePendingNewAs(
                        e, dstHandle, dstAddr, dstPage, dstOffset, alignedCompactSize,
                        this.asyncEnabled ? timelineValue : 0L,
                        this.entryGen[e],
                        true
                );
                executedCompactions++;
            }

            // 2. Build new / updated BLASes with aligned disjoint scratch slices
            int builtCount = 0;
            int logFirstVert = 0;
            int logVertCount = 0;
            if (buildCount > 0 && quadIdxBuf != null && indexDevAddr != 0L) {
                RtBufferUtil.barrierTransferToAsBuild(stack, cmd);

                long scratchCursor = 0L;
                long scratchBaseAddr = this.scratchBuffers[scratchSlot].getDeviceAddress();
                long scratchEndAddr = scratchBaseAddr + this.scratchSizes[scratchSlot];
                long indexBufSize = quadIdxBuf.getBufferSize();
                IndexBuffer.IndexType indexType = quadIdxBuf.indexType;
                boolean anyFirstBuildInBatch = false;

                final int maxGeomsPerBlas = 8;
                VkAccelerationStructureGeometryKHR.Buffer tmpGeomBuf =
                        VkAccelerationStructureGeometryKHR.calloc(maxGeomsPerBlas, stack);
                VkAccelerationStructureBuildGeometryInfoKHR tmpBuildInfo =
                        VkAccelerationStructureBuildGeometryInfoKHR.calloc(stack);
                VkAccelerationStructureGeometryKHR.Buffer batchGeoms =
                        VkAccelerationStructureGeometryKHR.calloc(buildCount * maxGeomsPerBlas, stack);
                VkAccelerationStructureBuildGeometryInfoKHR.Buffer batchBuildInfos =
                        VkAccelerationStructureBuildGeometryInfoKHR.calloc(buildCount, stack);
                VkAccelerationStructureBuildRangeInfoKHR.Buffer batchRangeInfos =
                        VkAccelerationStructureBuildRangeInfoKHR.calloc(buildCount * maxGeomsPerBlas, stack);
                PointerBuffer batchPpRangeInfos = stack.mallocPointer(buildCount);
                int batchLen = 0;
                int batchGeomCursor = 0;

                VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
                IntBuffer maxPrimCountBuf = stack.mallocInt(maxGeomsPerBlas);

                for (int i = 0; i < buildCount; i++) {
                    if (builtCount > 0 && System.nanoTime() >= queueDeadlineNs) {
                        for (int rem = i; rem < buildCount; rem++) {
                            int remEntry = this.selectedBuildIndices[rem];
                            if (this.entryActive[remEntry]) {
                                markEntryDirty(remEntry);
                            }
                        }
                        break;
                    }
                    int e = this.selectedBuildIndices[i];
                    if (!this.entryActive[e]) {
                        continue;
                    }
                    long vertDevAddr = this.pendingVertDevAddr[e];
                    long vertBufSize = this.pendingVertBufSize[e];
                    if (vertDevAddr == 0L) {
                        continue;
                    }

                    int geomCount = 0;
                    int totalEntryVerts = 0;
                    int firstLoggedVert = 0;

                    if (this.entryIsCluster[e]) {
                        if (this.farTransformDevAddr == 0L) {
                            continue;
                        }
                        int cid = this.entryClusterId[e];
                        int mask = this.clusterSubMask[cid];
                        int base = cid << 3;
                        for (int sub = 0; sub < 8; sub++) {
                            if ((mask & (1 << sub)) == 0) {
                                continue;
                            }
                            int subVerts = this.clusterSubVertCount[base + sub];
                            int subFirstVert = this.clusterSubFirstVert[base + sub];
                            if (subVerts < 4 || (subVerts & 3) != 0) {
                                continue;
                            }
                            if (indexType == IndexBuffer.IndexType.UINT16 && subVerts > AutoIndexBuffer.U16_MAX_VERTEX_COUNT) {
                                if (!this.loggedOversizedSection) {
                                    Initializer.LOGGER.warn("[SectionBlasPool] Skipping section mesh with {} vertices (> U16 limit {})",
                                            subVerts, AutoIndexBuffer.U16_MAX_VERTEX_COUNT);
                                    this.loggedOversizedSection = true;
                                }
                                continue;
                            }
                            int primCount = (subVerts / 4) * 2;
                            long requiredIndexBytes = (long) primCount * 3L * indexType.size;
                            if (requiredIndexBytes > indexBufSize) {
                                continue;
                            }
                            long sliceByteOffset = (long) subFirstVert * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                            long sliceByteLength = (long) subVerts * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                            if (subFirstVert < 0 || (vertBufSize > 0L && sliceByteOffset + sliceByteLength > vertBufSize)) {
                                if (!this.loggedOutOfBoundsSlice) {
                                    Initializer.LOGGER.warn("[SectionBlasPool] Skipping out-of-bounds cluster slice (firstVert={}, vertCount={}, bufSize={})",
                                            subFirstVert, subVerts, vertBufSize);
                                    this.loggedOutOfBoundsSlice = true;
                                }
                                continue;
                            }
                            VkAccelerationStructureGeometryKHR geom = tmpGeomBuf.get(geomCount);
                            MemoryUtil.memSet(geom.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                            geom.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                                    .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                                    .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
                            geom.geometry().triangles()
                                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                                    .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                                    .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                                    .maxVertex(subVerts - 1)
                                    .indexType(indexType.value);
                            geom.geometry().triangles().vertexData().deviceAddress(vertDevAddr + sliceByteOffset);
                            geom.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                            geom.geometry().triangles().transformData().deviceAddress(
                                    this.farTransformDevAddr + (long) sub * TRANSFORM_MATRIX_BYTES
                            );
                            maxPrimCountBuf.put(geomCount, primCount);
                            this.tmpClusterFirstVerts[geomCount] = subFirstVert;
                            this.tmpClusterVertCounts[geomCount] = subVerts;
                            this.tmpClusterSubIndices[geomCount] = sub;
                            if (geomCount == 0) {
                                firstLoggedVert = subFirstVert;
                            }
                            totalEntryVerts += subVerts;
                            geomCount++;
                        }
                        if (geomCount == 0) {
                            continue;
                        }
                        updateClusterMetaSlots(e, vertDevAddr, geomCount);
                    } else {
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
                        int totalPrimCount = (vertCount / 4) * 2;
                        long requiredIndexBytes = (long) totalPrimCount * 3L * indexType.size;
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
                        if (firstVert < 0 || (vertBufSize > 0L && sliceByteOffset + sliceByteLength > vertBufSize)) {
                            if (!this.loggedOutOfBoundsSlice) {
                                Initializer.LOGGER.warn("[SectionBlasPool] Skipping out-of-bounds vertex slice (firstVert={}, vertCount={}, bufSize={})",
                                        firstVert, vertCount, vertBufSize);
                                this.loggedOutOfBoundsSlice = true;
                            }
                            continue;
                        }
                        firstLoggedVert = firstVert;
                        totalEntryVerts = vertCount;

                        int layer = this.entryLayer[e];
                        if (layer == LAYER_CUTOUT) {
                            // P1-C: 2-Geometry split on LAYER_CUTOUT — Geom 0 (grass_block/leaves) is hardware OPAQUE,
                            // Geom 1 (bars/doors/flowers/foliage/glass panes) is non-opaque for exact alpha-testing.
                            int opaqueVerts = Math.clamp(this.pendingOpaqueVertCount[e] & ~3, 0, vertCount);
                            int alphaVerts = vertCount - opaqueVerts;
                            if (opaqueVerts > 0 && alphaVerts > 0) {
                                int opPrims = (opaqueVerts / 4) * 2;
                                int alPrims = (alphaVerts / 4) * 2;
                                VkAccelerationStructureGeometryKHR g0 = tmpGeomBuf.get(0);
                                MemoryUtil.memSet(g0.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                                g0.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                                        .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                                        .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
                                g0.geometry().triangles()
                                        .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                                        .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                                        .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                                        .maxVertex(opaqueVerts - 1)
                                        .indexType(indexType.value);
                                g0.geometry().triangles().vertexData().deviceAddress(vertDevAddr + sliceByteOffset);
                                g0.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                                g0.geometry().triangles().transformData().deviceAddress(0L);
                                maxPrimCountBuf.put(0, opPrims);

                                long alphaByteOffset = (long) (firstVert + opaqueVerts) * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                                VkAccelerationStructureGeometryKHR g1 = tmpGeomBuf.get(1);
                                MemoryUtil.memSet(g1.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                                g1.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                                        .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                                        .flags(0);
                                g1.geometry().triangles()
                                        .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                                        .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                                        .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                                        .maxVertex(alphaVerts - 1)
                                        .indexType(indexType.value);
                                g1.geometry().triangles().vertexData().deviceAddress(vertDevAddr + alphaByteOffset);
                                g1.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                                g1.geometry().triangles().transformData().deviceAddress(0L);
                                maxPrimCountBuf.put(1, alPrims);
                                geomCount = 2;
                            } else {
                                int geomFlags = (opaqueVerts > 0) ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
                                VkAccelerationStructureGeometryKHR g0 = tmpGeomBuf.get(0);
                                MemoryUtil.memSet(g0.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                                g0.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                                        .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                                        .flags(geomFlags);
                                g0.geometry().triangles()
                                        .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                                        .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                                        .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                                        .maxVertex(vertCount - 1)
                                        .indexType(indexType.value);
                                g0.geometry().triangles().vertexData().deviceAddress(vertDevAddr + sliceByteOffset);
                                g0.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                                g0.geometry().triangles().transformData().deviceAddress(0L);
                                maxPrimCountBuf.put(0, totalPrimCount);
                                geomCount = 1;
                            }
                        } else {
                            VkAccelerationStructureGeometryKHR g0 = tmpGeomBuf.get(0);
                            MemoryUtil.memSet(g0.address(), 0, VkAccelerationStructureGeometryKHR.SIZEOF);
                            g0.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                                    .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                                    .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
                            g0.geometry().triangles()
                                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                                    .vertexFormat(VK_FORMAT_R16G16B16A16_SNORM)
                                    .vertexStride(RtBufferUtil.TERRAIN_VERTEX_STRIDE)
                                    .maxVertex(vertCount - 1)
                                    .indexType(indexType.value);
                            g0.geometry().triangles().vertexData().deviceAddress(vertDevAddr + sliceByteOffset);
                            g0.geometry().triangles().indexData().deviceAddress(indexDevAddr);
                            g0.geometry().triangles().transformData().deviceAddress(0L);
                            maxPrimCountBuf.put(0, totalPrimCount);
                            geomCount = 1;
                        }
                    }

                    tmpGeomBuf.position(0).limit(geomCount);
                    maxPrimCountBuf.position(0).limit(geomCount);
                    MemoryUtil.memSet(tmpBuildInfo.address(), 0, VkAccelerationStructureBuildGeometryInfoKHR.SIZEOF);
                    tmpBuildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                            .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
                            .flags(buildFlags)
                            .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                            .geometryCount(geomCount)
                            .pGeometries(tmpGeomBuf);

                    vkGetAccelerationStructureBuildSizesKHR(
                            DeviceManager.vkDevice,
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            tmpBuildInfo,
                            maxPrimCountBuf,
                            sizesInfo
                    );
                    tmpGeomBuf.clear();
                    maxPrimCountBuf.clear();

                    long asReqSize = sizesInfo.accelerationStructureSize();
                    long scratchReqSize = sizesInfo.buildScratchSize();
                    if (scratchReqSize + scratchAlign > this.scratchSizes[scratchSlot]) {
                        if (batchLen > 0) {
                            flushBlasBuildBatch(cmd, batchBuildInfos, batchPpRangeInfos, batchLen);
                            RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
                            batchLen = 0;
                            batchGeomCursor = 0;
                        }
                        growScratchBuffer(scratchSlot, Math.max(this.scratchSizes[scratchSlot] * 2L, scratchReqSize + scratchAlign), timelineValue);
                        scratchBaseAddr = this.scratchBuffers[scratchSlot].getDeviceAddress();
                        scratchEndAddr = scratchBaseAddr + this.scratchSizes[scratchSlot];
                        scratchCursor = 0L;
                    }
                    long scratchAddr = RtBufferUtil.alignUp(scratchBaseAddr + scratchCursor, scratchAlign);
                    if (scratchAddr + scratchReqSize > scratchEndAddr) {
                        // Flush pending batch using current scratch slices, barrier, and wrap safely.
                        if (batchLen > 0) {
                            flushBlasBuildBatch(cmd, batchBuildInfos, batchPpRangeInfos, batchLen);
                            batchLen = 0;
                            batchGeomCursor = 0;
                        }
                        RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
                        scratchCursor = 0L;
                        scratchAddr = RtBufferUtil.alignUp(scratchBaseAddr, scratchAlign);
                    }

                    // Allocate uncompacted BLAS in a segregated transient page so persistent compacted
                    // pages never suffer Swiss-cheese fragmentation.
                    long asAlloc = allocAsSlice(asReqSize, true);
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

                    int geomStart = batchGeomCursor;
                    MemoryUtil.memCopy(
                            tmpGeomBuf.address(0),
                            batchGeoms.address(geomStart),
                            (long) geomCount * VkAccelerationStructureGeometryKHR.SIZEOF
                    );
                    MemoryUtil.memCopy(tmpBuildInfo.address(), batchBuildInfos.address(batchLen), VkAccelerationStructureBuildGeometryInfoKHR.SIZEOF);
                    batchGeoms.limit(geomStart + geomCount).position(geomStart);
                    VkAccelerationStructureBuildGeometryInfoKHR dstBuildInfo = batchBuildInfos.get(batchLen);
                    dstBuildInfo.geometryCount(geomCount);
                    dstBuildInfo.pGeometries(batchGeoms);
                    dstBuildInfo.dstAccelerationStructure(asHandle);
                    dstBuildInfo.scratchData().deviceAddress(scratchAddr);
                    batchGeoms.clear();

                    for (int g = 0; g < geomCount; g++) {
                        batchRangeInfos.get(geomStart + g)
                                .primitiveCount(maxPrimCountBuf.get(g))
                                .primitiveOffset(0)
                                .firstVertex(0)
                                .transformOffset(0);
                    }
                    batchPpRangeInfos.put(batchLen, batchRangeInfos.address(geomStart));
                    batchGeomCursor += geomCount;
                    batchLen++;
                    scratchCursor = (scratchAddr - scratchBaseAddr) + scratchReqSize;
                    if (builtCount == 0) {
                        logFirstVert = firstLoggedVert;
                        logVertCount = totalEntryVerts;
                    }

                    boolean inRadius = isEntryInLastCamRadius(e);
                    boolean nearCam = inRadius && isEntryNearCamera(e);
                    if (nearCam) {
                        anyNearChanged = true;
                    } else if (inRadius) {
                        anyDistantChanged = true;
                    }
                    if (this.asyncEnabled && timelineValue > 0L) {
                        if (this.entryAsHandle[e] == VK_NULL_HANDLE) {
                            this.entryAsHandle[e] = asHandle;
                            this.entryAsDevAddr[e] = asAddr;
                            this.entryPageIdx[e] = asPage;
                            this.entryPageOffset[e] = asOffset;
                            this.entryAsSize[e] = asReqSize;
                            this.entryReadyTimeline[e] = timelineValue;
                            anyFirstBuildInBatch = true;
                            if (this.pendingFirstBuildEntryCount < MAX_PENDING_FIRST_BUILD_ENTRIES) {
                                this.pendingFirstBuildEntries[this.pendingFirstBuildEntryCount] = e;
                                this.pendingFirstBuildEntryTimelines[this.pendingFirstBuildEntryCount] = timelineValue;
                                this.pendingFirstBuildEntryCount++;
                            } else {
                                this.mutationSeq += MUTATION_LOG_CAPACITY + 1L;
                            }
                            if (inRadius) {
                                if (timelineValue < this.earliestInRadiusFirstBuildTimeline) {
                                    this.earliestInRadiusFirstBuildTimeline = timelineValue;
                                }
                                if (timelineValue > this.latestInRadiusFirstBuildTimeline) {
                                    this.latestInRadiusFirstBuildTimeline = timelineValue;
                                }
                                if (nearCam) {
                                    if (timelineValue < this.earliestNearFirstBuildTimeline) {
                                        this.earliestNearFirstBuildTimeline = timelineValue;
                                    }
                                    if (timelineValue > this.latestNearFirstBuildTimeline) {
                                        this.latestNearFirstBuildTimeline = timelineValue;
                                    }
                                }
                            }
                        } else {
                            replacePendingNewAs(e, asHandle, asAddr, asPage, asOffset, asReqSize, timelineValue, this.entryGen[e], false);
                        }
                    } else if (this.entryAsHandle[e] != VK_NULL_HANDLE && !nearCam) {
                        // S1: Stage distant (>32m) geometry replacements so old BLAS stays valid in TLAS
                        // until the 4-frame batched promotion swaps it in and schedules deferred destroy.
                        replacePendingNewAs(e, asHandle, asAddr, asPage, asOffset, asReqSize, 0L, this.entryGen[e], false);
                    } else {
                        // Discard any stale unswapped compaction before installing new geometry.
                        if (this.pendingNewHandle[e] != VK_NULL_HANDLE) {
                            scheduleDestroyAs(
                                    this.pendingNewHandle[e],
                                    this.pendingNewPageIdx[e],
                                    this.pendingNewOffset[e],
                                    this.pendingNewSize[e],
                                    0L
                            );
                            this.pendingNewHandle[e] = VK_NULL_HANDLE;
                            this.pendingNewIsCompaction[e] = false;
                        }
                        if (this.entryAsHandle[e] != VK_NULL_HANDLE) {
                            scheduleDestroyAs(this.entryAsHandle[e], this.entryPageIdx[e], this.entryPageOffset[e], this.entryAsSize[e], 0L);
                        }
                        this.entryAsHandle[e] = asHandle;
                        this.entryAsDevAddr[e] = asAddr;
                        this.entryPageIdx[e] = asPage;
                        this.entryPageOffset[e] = asOffset;
                        this.entryAsSize[e] = asReqSize;
                        this.entryReadyTimeline[e] = 0L;
                        recordMutation(e);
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

                if (anyFirstBuildInBatch) {
                    if (this.pendingFirstBuildCount < this.pendingFirstBuildTimelines.length) {
                        this.pendingFirstBuildTimelines[this.pendingFirstBuildCount++] = timelineValue;
                    } else {
                        int lastIdx = this.pendingFirstBuildTimelines.length - 1;
                        this.pendingFirstBuildTimelines[lastIdx] = Math.max(this.pendingFirstBuildTimelines[lastIdx], timelineValue);
                    }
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
                    if (this.asyncEnabled && timelineValue > 0L) {
                        this.compactQueryPoolInitTimeline = timelineValue;
                    }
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
            if (!this.asyncEnabled) {
                if (anyNearChanged) {
                    requestBlasChangeGenBump(true);
                } else if (anyDistantChanged) {
                    requestBlasChangeGenBump(false);
                }
            }
            return !this.asyncEnabled && changed;
        }
    }

    private void updateClusterMetaSlots(int e, long vertDevAddr, int geomCount) {
        if (this.slotHost == null) {
            return;
        }
        int slot = this.entrySlot[e];
        if (slot < 0) {
            slot = this.slotHost.acquireSlot();
            this.entrySlot[e] = slot;
        }
        if (slot < 0) {
            return;
        }
        int extSlot = this.entryExtSlot[e];
        if (geomCount > 5) {
            if (extSlot < 0) {
                extSlot = this.slotHost.acquireSlot();
                this.entryExtSlot[e] = extSlot;
            }
            if (extSlot >= 0) {
                int fv5 = (geomCount > 5) ? this.tmpClusterFirstVerts[5] : 0;
                int fv6 = (geomCount > 6) ? this.tmpClusterFirstVerts[6] : 0;
                int fv7 = (geomCount > 7) ? this.tmpClusterFirstVerts[7] : 0;
                this.slotHost.writeFarOverflowSlot(extSlot, fv5, fv6, fv7);
            }
        } else if (extSlot >= 0) {
            this.slotHost.releaseSlot(extSlot);
            this.entryExtSlot[e] = -1;
            extSlot = -1;
        }
        int fv0 = (geomCount > 0) ? this.tmpClusterFirstVerts[0] : 0;
        int fv1 = (geomCount > 1) ? this.tmpClusterFirstVerts[1] : 0;
        int fv2 = (geomCount > 2) ? this.tmpClusterFirstVerts[2] : 0;
        int fv3 = (geomCount > 3) ? this.tmpClusterFirstVerts[3] : 0;
        int fv4 = (geomCount > 4) ? this.tmpClusterFirstVerts[4] : 0;
        int flagsWithExt = (this.entryLayer[e] & 0x3)
                | SectionVertexMetaBuffer.FLAG_FAR_2X2X2
                | ((extSlot >= 0 ? (extSlot & TlasBuilder.TERRAIN_SLOT_MASK) : 0) << 16);
        this.slotHost.writeSlotExtra(
                slot, this.entryAreaIndex[e], this.entryLayer[e],
                vertDevAddr, fv0, flagsWithExt, fv1, fv2, fv3, fv4
        );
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
        if (this.asyncEnabled && this.compactQueryPoolInitTimeline > 0L
                && this.completedTimelineValue < this.compactQueryPoolInitTimeline) {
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
                int srcPageIdx = this.pcUncompactedPageIdx[q];
                boolean onTransientPage = srcPageIdx >= 0 && srcPageIdx < this.pageCount
                        && this.pages[srcPageIdx] != null && this.pages[srcPageIdx].isTransient;
                // Always migrate surviving BLASes out of transient pages into persistent compacted pages
                // so transient pages drain completely and reclaim without Swiss-cheese fragmentation.
                if (compactedSize > 0L
                        && (onTransientPage || compactedSize < (long) (uncompactedSize * COMPACT_RATIO_THRESHOLD))) {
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
        int evictRadSq = getEvictRadiusSq();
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
            int distSecSq = this.entryIsCluster[e]
                    ? clusterCenterDistSq(this.entrySecX[e], this.entrySecZ[e])
                    : (dSecX * dSecX + dSecZ * dSecZ);
            if (distSecSq > maxRadSq) {
                // S1: Prune out-of-radius unbuilt or evictable entries from dirtyEntries[] back to dormant
                // so flight streaming never leaves stale out-of-radius entries accumulating in dirtyEntries[].
                if (distSecSq > evictRadSq || this.entryAsHandle[e] == VK_NULL_HANDLE) {
                    evictEntryToDormant(e);
                    continue;
                }
                i++;
                continue;
            }
            double dx = (this.entrySecX[e] * 16.0 + 8.0) - camX;
            double dy = (this.entrySecY[e] * 16.0 + 8.0) - camY;
            double dz = (this.entrySecZ[e] * 16.0 + 8.0) - camZ;
            double distSq = dx * dx + dz * dz + (dy * dy) / 6.0;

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
            long gen,
            boolean isCompaction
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
        this.pendingNewIsCompaction[e] = isCompaction;
    }

    private boolean promoteCompletedAsyncBuilds() {
        int fbWrite = 0;
        for (int i = 0; i < this.pendingFirstBuildCount; i++) {
            long t = this.pendingFirstBuildTimelines[i];
            if (t <= this.completedTimelineValue) {
                if (t > this.promotedTimelineValue) {
                    this.promotedTimelineValue = t;
                }
            } else {
                this.pendingFirstBuildTimelines[fbWrite++] = t;
            }
        }
        this.pendingFirstBuildCount = fbWrite;

        int fbeWrite = 0;
        boolean anyNearFirstBuild = false;
        boolean anyDistantFirstBuild = false;
        for (int i = 0; i < this.pendingFirstBuildEntryCount; i++) {
            long t = this.pendingFirstBuildEntryTimelines[i];
            int e = this.pendingFirstBuildEntries[i];
            if (t <= this.completedTimelineValue) {
                if (this.entryActive[e]) {
                    recordMutation(e);
                    if (isEntryNearCamera(e)) {
                        anyNearFirstBuild = true;
                    } else if (isEntryInLastCamRadius(e)) {
                        anyDistantFirstBuild = true;
                    }
                }
            } else {
                this.pendingFirstBuildEntries[fbeWrite] = e;
                this.pendingFirstBuildEntryTimelines[fbeWrite] = t;
                fbeWrite++;
            }
        }
        this.pendingFirstBuildEntryCount = fbeWrite;

        // S1: Promote near-camera (<= 32m) non-compaction replacements immediately (frame-1 shadow updates);
        // keep distant (> 32m) replacements and compactions staged for batched 4-frame promotion in
        // flushDistantAndCompactionPromotions() so old BLAS handles stay alive in TLAS with zero use-after-free.
        int write = 0;
        boolean promotedNear = false;
        boolean hasReadyDistantReplacement = false;
        for (int i = 0; i < this.pendingPromoteCount; i++) {
            int e = this.pendingPromoteList[i];
            if (this.pendingNewHandle[e] == VK_NULL_HANDLE) {
                this.entryInPromoteList[e] = false;
                this.pendingNewIsCompaction[e] = false;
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
                this.pendingNewIsCompaction[e] = false;
                this.entryInPromoteList[e] = false;
                continue;
            }
            if (!this.pendingNewIsCompaction[e] && this.pendingNewTimeline[e] <= this.completedTimelineValue) {
                if (isEntryNearCamera(e)) {
                    installPendingReplacement(e);
                    promotedNear = true;
                } else {
                    hasReadyDistantReplacement = true;
                    this.pendingPromoteList[write++] = e;
                }
            } else {
                this.pendingPromoteList[write++] = e;
            }
        }
        this.pendingPromoteCount = write;
        if (promotedNear || anyNearFirstBuild) {
            requestBlasChangeGenBump(true);
            return true;
        }
        if (anyDistantFirstBuild || hasReadyDistantReplacement) {
            requestBlasChangeGenBump(false);
        }
        return false;
    }

    private void installPendingReplacement(int e) {
        if (this.entryAsHandle[e] != VK_NULL_HANDLE && this.entryAsHandle[e] != this.pendingNewHandle[e]) {
            scheduleDestroyAs(
                    this.entryAsHandle[e],
                    this.entryPageIdx[e],
                    this.entryPageOffset[e],
                    this.entryAsSize[e],
                    this.asyncEnabled ? this.completedTimelineValue : 0L
            );
        }
        this.entryAsHandle[e] = this.pendingNewHandle[e];
        this.entryAsDevAddr[e] = this.pendingNewDevAddr[e];
        this.entryPageIdx[e] = this.pendingNewPageIdx[e];
        this.entryPageOffset[e] = this.pendingNewOffset[e];
        this.entryAsSize[e] = this.pendingNewSize[e];
        this.entryReadyTimeline[e] = this.pendingNewTimeline[e];
        if (this.asyncEnabled && this.pendingNewTimeline[e] > this.promotedTimelineValue) {
            this.promotedTimelineValue = this.pendingNewTimeline[e];
        }
        this.pendingNewHandle[e] = VK_NULL_HANDLE;
        this.pendingNewIsCompaction[e] = false;
        this.entryInPromoteList[e] = false;
        recordMutation(e);
    }

    /**
     * S1: Flushes batched distant (>32m) promotions every {@link #DISTANT_PROMOTE_BATCH_INTERVAL_FRAMES}
     * frames (or piggybacks onto a near-camera geometry-change frame) together with staged compactions,
     * eliminating back-to-back per-frame full TLAS rebuilds during flight while guaranteeing zero
     * use-after-free on retired BLAS handles.
     */
    private void flushDistantAndCompactionPromotions(boolean immediateGenBumped) {
        int readyDistantRepl = 0;
        int readyCompacts = 0;
        for (int i = 0; i < this.pendingPromoteCount; i++) {
            int e = this.pendingPromoteList[i];
            if (this.pendingNewHandle[e] == VK_NULL_HANDLE) {
                continue;
            }
            boolean ready = !this.asyncEnabled || this.pendingNewTimeline[e] <= this.completedTimelineValue;
            if (!ready) {
                continue;
            }
            if (this.pendingNewIsCompaction[e]) {
                readyCompacts++;
            } else {
                readyDistantRepl++;
            }
        }

        boolean distantBatchDue = (this.pendingDistantBlasGenBump || readyDistantRepl > 0)
                && (immediateGenBumped || (this.frameCounter - this.lastBlasGenBumpFrame) >= DISTANT_PROMOTE_BATCH_INTERVAL_FRAMES);
        boolean compactBatchDue = readyCompacts > 0 && (
                immediateGenBumped
                        || distantBatchDue
                        || readyCompacts >= COMPACT_SWAP_BATCH_THRESHOLD
                        || (this.frameCounter - this.lastCompactSwapFrame) >= COMPACT_SWAP_INTERVAL_FRAMES
        );

        if (!distantBatchDue && !compactBatchDue) {
            return;
        }

        int write = 0;
        boolean anySwapped = false;
        for (int i = 0; i < this.pendingPromoteCount; i++) {
            int e = this.pendingPromoteList[i];
            if (this.pendingNewHandle[e] == VK_NULL_HANDLE) {
                this.entryInPromoteList[e] = false;
                this.pendingNewIsCompaction[e] = false;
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
                this.pendingNewIsCompaction[e] = false;
                this.entryInPromoteList[e] = false;
                continue;
            }
            boolean ready = !this.asyncEnabled || this.pendingNewTimeline[e] <= this.completedTimelineValue;
            if (!ready) {
                this.pendingPromoteList[write++] = e;
                continue;
            }
            if (!this.pendingNewIsCompaction[e] && distantBatchDue) {
                installPendingReplacement(e);
                anySwapped = true;
            } else if (this.pendingNewIsCompaction[e] && compactBatchDue) {
                if (this.pendingNewGen[e] == this.entryGen[e]) {
                    installPendingReplacement(e);
                    anySwapped = true;
                } else {
                    // Entry was rebuilt while compacting: discard obsolete compacted copy.
                    scheduleDestroyAs(
                            this.pendingNewHandle[e],
                            this.pendingNewPageIdx[e],
                            this.pendingNewOffset[e],
                            this.pendingNewSize[e],
                            this.asyncEnabled ? this.completedTimelineValue : 0L
                    );
                    this.pendingNewHandle[e] = VK_NULL_HANDLE;
                    this.pendingNewIsCompaction[e] = false;
                    this.entryInPromoteList[e] = false;
                }
            } else {
                this.pendingPromoteList[write++] = e;
            }
        }
        this.pendingPromoteCount = write;
        if (compactBatchDue) {
            this.lastCompactSwapFrame = this.frameCounter;
        }
        if ((distantBatchDue || anySwapped) && !immediateGenBumped) {
            requestBlasChangeGenBump(true);
        } else if (distantBatchDue) {
            this.pendingDistantBlasGenBump = false;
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
            this.pendingNewIsCompaction[e] = false;
        }
        if (this.entryExtSlot[e] >= 0) {
            if (this.slotHost != null) {
                this.slotHost.releaseSlot(this.entryExtSlot[e]);
            }
            this.entryExtSlot[e] = -1;
        }
        if (this.entryIsCluster[e]) {
            int cid = this.entryClusterId[e];
            if (cid >= 0) {
                int mask = this.clusterSubMask[cid];
                int base = cid << 3;
                for (int sub = 0; sub < 8; sub++) {
                    if ((mask & (1 << sub)) != 0) {
                        this.sectionKeyToCluster.remove(this.clusterSubSecKey[base + sub]);
                        this.clusterSubVertCount[base + sub] = 0;
                    }
                }
                this.clusterSubMask[cid] = 0;
                this.freeClusterIds[this.freeClusterTop++] = cid;
            }
            this.entryIsCluster[e] = false;
            this.entryClusterId[e] = -1;
        }
        unlinkActiveFromArea(e);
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
        if (hadAs) {
            recordMutation(e);
            requestBlasChangeGenBump(true);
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

    private boolean tryInsertAsyncDeferredDestroy(long handle, int pageIdx, long offset, long size, long timelineGate) {
        if (this.ddCount >= MAX_ASYNC_DEFERRED_DESTROYS) {
            return false;
        }
        int idx = this.ddCount++;
        this.ddHandle[idx] = handle;
        this.ddPage[idx] = pageIdx;
        this.ddOffset[idx] = offset;
        this.ddSize[idx] = size;
        this.ddTimeline[idx] = timelineGate;
        return true;
    }

    private void scheduleDestroyAs(long handle, int pageIdx, long offset, long size, long timelineGate) {
        if (handle == VK_NULL_HANDLE) {
            return;
        }
        if (this.asyncEnabled && timelineGate > 0L && timelineGate > this.completedTimelineValue) {
            if (tryInsertAsyncDeferredDestroy(handle, pageIdx, offset, size, timelineGate)) {
                return;
            }
            // Ring full: poll and reclaim already-completed async destroys before ever blocking the compute queue.
            pollAsyncTimeline();
            drainAsyncDeferredDestroys();
            if (timelineGate <= this.completedTimelineValue) {
                scheduleGraphicsDeferredDestroy(handle, pageIdx, offset, size);
                return;
            }
            if (tryInsertAsyncDeferredDestroy(handle, pageIdx, offset, size, timelineGate)) {
                return;
            }
            // Still saturated with genuinely in-flight destroys: flush compute queue, then defer behind graphics frames.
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
        if (this.gdCount == this.gdHandle.length) {
            growGdRing();
        }
        int mask = this.gdHandle.length - 1;
        int tail = (this.gdHead + this.gdCount) & mask;
        long pageId = (pageIdx >= 0 && pageIdx < MAX_PAGES && this.pages[pageIdx] != null)
                ? this.pages[pageIdx].id
                : 0L;
        long retireDelay = Math.max(2L, (long) this.framesNum) + 1L;
        this.gdHandle[tail] = handle;
        this.gdPageIdx[tail] = pageIdx;
        this.gdOffset[tail] = offset;
        this.gdSize[tail] = size;
        this.gdEpoch[tail] = this.epoch;
        this.gdPageId[tail] = pageId;
        this.gdRetireFrame[tail] = this.frameCounter + retireDelay;
        this.gdCount++;
        this.gdTotalEnqueued++;
    }

    private void growGdRing() {
        int cap = this.gdHandle.length;
        int newCap = cap << 1;
        int tailLen = cap - this.gdHead;

        long[] newHandle = new long[newCap];
        int[] newPageIdx = new int[newCap];
        long[] newOffset = new long[newCap];
        long[] newSize = new long[newCap];
        int[] newEpoch = new int[newCap];
        long[] newPageId = new long[newCap];
        long[] newRetireFrame = new long[newCap];

        System.arraycopy(this.gdHandle, this.gdHead, newHandle, 0, tailLen);
        System.arraycopy(this.gdHandle, 0, newHandle, tailLen, this.gdHead);
        System.arraycopy(this.gdPageIdx, this.gdHead, newPageIdx, 0, tailLen);
        System.arraycopy(this.gdPageIdx, 0, newPageIdx, tailLen, this.gdHead);
        System.arraycopy(this.gdOffset, this.gdHead, newOffset, 0, tailLen);
        System.arraycopy(this.gdOffset, 0, newOffset, tailLen, this.gdHead);
        System.arraycopy(this.gdSize, this.gdHead, newSize, 0, tailLen);
        System.arraycopy(this.gdSize, 0, newSize, tailLen, this.gdHead);
        System.arraycopy(this.gdEpoch, this.gdHead, newEpoch, 0, tailLen);
        System.arraycopy(this.gdEpoch, 0, newEpoch, tailLen, this.gdHead);
        System.arraycopy(this.gdPageId, this.gdHead, newPageId, 0, tailLen);
        System.arraycopy(this.gdPageId, 0, newPageId, tailLen, this.gdHead);
        System.arraycopy(this.gdRetireFrame, this.gdHead, newRetireFrame, 0, tailLen);
        System.arraycopy(this.gdRetireFrame, 0, newRetireFrame, tailLen, this.gdHead);

        this.gdHandle = newHandle;
        this.gdPageIdx = newPageIdx;
        this.gdOffset = newOffset;
        this.gdSize = newSize;
        this.gdEpoch = newEpoch;
        this.gdPageId = newPageId;
        this.gdRetireFrame = newRetireFrame;
        this.gdHead = 0;
    }

    private void popAndDestroyOneGdEntry() {
        int head = this.gdHead;
        long handle = this.gdHandle[head];
        int pageIdx = this.gdPageIdx[head];
        long offset = this.gdOffset[head];
        long size = this.gdSize[head];
        int expectedEpoch = this.gdEpoch[head];
        long expectedPageId = this.gdPageId[head];
        this.gdHandle[head] = VK_NULL_HANDLE;
        this.gdHead = (head + 1) & (this.gdHandle.length - 1);
        this.gdCount--;
        this.gdTotalDrained++;

        if (handle != VK_NULL_HANDLE && DeviceManager.vkDevice != null) {
            vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, handle, null);
        }
        if (this.epoch == expectedEpoch
                && expectedPageId != 0L
                && pageIdx >= 0
                && pageIdx < MAX_PAGES) {
            AsPage page = this.pages[pageIdx];
            if (page != null && page.id == expectedPageId) {
                page.free(offset, size);
            }
        }
    }

    private void drainGraphicsDeferredDestroys(boolean forceAll) {
        if (this.gdCount == 0) {
            return;
        }
        if (forceAll) {
            while (this.gdCount > 0) {
                popAndDestroyOneGdEntry();
            }
            return;
        }
        int capScale = (this.gdCount > GD_BACKLOG_SCALE_THRESHOLD * 2) ? 4
                : (this.gdCount > GD_BACKLOG_SCALE_THRESHOLD ? 2 : 1);
        int maxCount = MAX_GD_DESTROYS_PER_FRAME * capScale;
        long deadlineNs = System.nanoTime() + (MAX_GD_DRAIN_BUDGET_NS * capScale);
        int drained = 0;
        while (this.gdCount > 0 && drained < maxCount) {
            if (this.gdRetireFrame[this.gdHead] > this.frameCounter) {
                break;
            }
            if (drained > 0 && (drained & 15) == 0 && System.nanoTime() >= deadlineNs) {
                break;
            }
            popAndDestroyOneGdEntry();
            drained++;
        }
    }

    private void drainGraphicsDeferredDestroysUpTo(long targetSeq) {
        while (this.gdCount > 0 && this.gdTotalDrained < targetSeq) {
            popAndDestroyOneGdEntry();
        }
    }

    private void drainAsyncDeferredDestroys() {
        int i = 0;
        while (i < this.ddCount) {
            if (this.ddTimeline[i] <= this.completedTimelineValue) {
                long handle = this.ddHandle[i];
                int page = this.ddPage[i];
                long offset = this.ddOffset[i];
                long size = this.ddSize[i];
                int last = --this.ddCount;
                if (i < last) {
                    this.ddHandle[i] = this.ddHandle[last];
                    this.ddPage[i] = this.ddPage[last];
                    this.ddOffset[i] = this.ddOffset[last];
                    this.ddSize[i] = this.ddSize[last];
                    this.ddTimeline[i] = this.ddTimeline[last];
                }
                this.ddHandle[last] = VK_NULL_HANDLE;
                this.ddTimeline[last] = 0L;
                scheduleGraphicsDeferredDestroy(handle, page, offset, size);
            } else {
                i++;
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

    private long allocAsSlice(long reqSize, boolean isTransient) {
        int freeSlot = -1;
        for (int i = 0; i < this.pageCount; i++) {
            AsPage existing = this.pages[i];
            if (existing == null) {
                if (freeSlot < 0) {
                    freeSlot = i;
                }
                continue;
            }
            if (existing.isTransient != isTransient) {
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
        long basePageSize = isTransient ? TRANSIENT_PAGE_SIZE : PAGE_SIZE;
        long pageSize = Math.max(basePageSize, RtBufferUtil.alignUp(reqSize, AS_ALIGNMENT));
        Buffer buf = RtBufferUtil.createRtBuffer(
                (isTransient ? "Hybrid RtBlasTransientPage_" : "Hybrid RtBlasCompactPage_") + freeSlot,
                pageSize,
                AS_STORAGE_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );
        AsPage page = new AsPage(this.nextPageId++, buf, pageSize, isTransient);
        this.pages[freeSlot] = page;
        long offset = page.alloc(reqSize);
        return offset >= 0L ? packPageAlloc(freeSlot, offset) : -1L;
    }

    private void prewarmAsPages() {
        long deviceLocalVramMiB = DeviceManager.getDeviceLocalVramBytes() / (1024L * 1024L);
        this.prewarmedPages = (deviceLocalVramMiB >= PREWARM_MIN_VRAM_MIB);
        if (!this.prewarmedPages) {
            return;
        }
        for (int i = 0; i < PREWARM_COMPACTED_PAGES && this.pageCount < MAX_PAGES; i++) {
            int slot = this.pageCount++;
            Buffer buf = RtBufferUtil.createRtBuffer(
                    "Hybrid RtBlasCompactPage_" + slot,
                    PAGE_SIZE,
                    AS_STORAGE_USAGE,
                    MemoryTypes.GPU_MEM,
                    this.concurrentSharing
            );
            this.pages[slot] = new AsPage(this.nextPageId++, buf, PAGE_SIZE, false);
        }
        for (int i = 0; i < PREWARM_TRANSIENT_PAGES && this.pageCount < MAX_PAGES; i++) {
            int slot = this.pageCount++;
            Buffer buf = RtBufferUtil.createRtBuffer(
                    "Hybrid RtBlasTransientPage_" + slot,
                    TRANSIENT_PAGE_SIZE,
                    AS_STORAGE_USAGE,
                    MemoryTypes.GPU_MEM,
                    this.concurrentSharing
            );
            this.pages[slot] = new AsPage(this.nextPageId++, buf, TRANSIENT_PAGE_SIZE, true);
        }
    }

    /**
     * F-05 / P2-C: Reclaims completely empty transient (16 MiB) and compacted (32 MiB) BLAS pages
     * independently while retaining warm hysteresis pages (or reclaiming all empty pages under VRAM pressure).
     */
    private void reclaimEmptyPages(boolean underPressure) {
        int emptyTransient = 0;
        int emptyCompacted = 0;
        for (int i = 0; i < this.pageCount; i++) {
            AsPage page = this.pages[i];
            if (page != null && page.isEmpty()) {
                if (page.isTransient) {
                    emptyTransient++;
                } else {
                    emptyCompacted++;
                }
            }
        }
        int keepTransient = underPressure ? 0 : WARM_TRANSIENT_PAGES;
        int keepCompacted = underPressure ? 0 : (this.prewarmedPages ? PREWARM_COMPACTED_PAGES : WARM_COMPACTED_PAGES);
        int reclaimTransient = Math.max(0, emptyTransient - keepTransient);
        int reclaimCompacted = Math.max(0, emptyCompacted - keepCompacted);
        if (reclaimTransient == 0 && reclaimCompacted == 0) {
            return;
        }
        int reclaimed = 0;
        for (int i = this.pageCount - 1; i >= 0 && reclaimed < MAX_PAGE_RECLAIMS_PER_PASS; i--) {
            AsPage page = this.pages[i];
            if (page == null || !page.isEmpty()) {
                continue;
            }
            if (page.isTransient && reclaimTransient > 0) {
                this.pages[i] = null;
                deferBufferFree(page.buffer);
                reclaimTransient--;
                reclaimed++;
            } else if (!page.isTransient && reclaimCompacted > 0) {
                this.pages[i] = null;
                deferBufferFree(page.buffer);
                reclaimCompacted--;
                reclaimed++;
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

    private void growScratchBuffer(int scratchSlot, long newSize, long activeTimeline) {
        long aligned = RtBufferUtil.alignUp(newSize, Math.max(AS_ALIGNMENT, DeviceManager.rtCapabilities.minScratchOffsetAlignment()));
        Buffer oldBuf = this.scratchBuffers[scratchSlot];
        if (oldBuf != null) {
            long gate = Math.max(activeTimeline, this.scratchSlotTimelines[scratchSlot]);
            deferBufferFree(oldBuf, gate);
        }
        this.scratchBuffers[scratchSlot] = RtBufferUtil.createRtBuffer(
                "Hybrid RtBlasScratch_" + scratchSlot,
                aligned,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );
        this.scratchSizes[scratchSlot] = aligned;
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

    private void updateVramPressureGuard() {
        MemoryManager mm = MemoryManager.getInstance();
        if (mm == null) {
            return;
        }
        mm.readVramStats(this.vramStats);
        if (this.vramStats.budgetMB <= 0) {
            return;
        }
        float ratio = (float) this.vramStats.usageMB / (float) this.vramStats.budgetMB;
        int userRadius = HybridConfig.RT_RADIUS_CHUNKS;
        int maxPenalty = Math.max(0, userRadius - MIN_EFFECTIVE_RT_RADIUS);
        if (this.vramRadiusPenalty > maxPenalty) {
            this.vramRadiusPenalty = maxPenalty;
        }

        if (ratio > VRAM_PRESSURE_HIGH_RATIO) {
            this.lastVramPressureFrame = this.frameCounter;
            int before = getEffectiveRtRadius();
            if (this.vramRadiusPenalty < maxPenalty) {
                this.vramRadiusPenalty = Math.min(maxPenalty, this.vramRadiusPenalty + 2);
                int after = getEffectiveRtRadius();
                if (after != before && (this.frameCounter - this.lastVramLogFrame) >= 300L) {
                    Initializer.LOGGER.info(
                            "[SectionBlasPool] VRAM pressure ({}/{} MiB, {}%): stepping effective RT radius {} -> {}",
                            this.vramStats.usageMB, this.vramStats.budgetMB, Math.round(ratio * 100.0f), before, after
                    );
                    this.lastVramLogFrame = this.frameCounter;
                }
            }
            reclaimEmptyPages(true);
        } else if (this.vramRadiusPenalty > 0
                && ratio < VRAM_PRESSURE_LOW_RATIO
                && (this.frameCounter - this.lastVramPressureFrame) >= VRAM_RESTORE_COOLDOWN_FRAMES) {
            int before = getEffectiveRtRadius();
            this.vramRadiusPenalty--;
            this.lastVramPressureFrame = this.frameCounter;
            int after = getEffectiveRtRadius();
            if (after != before && (this.frameCounter - this.lastVramLogFrame) >= 300L) {
                Initializer.LOGGER.info(
                        "[SectionBlasPool] VRAM headroom restored ({}/{} MiB, {}%): stepping effective RT radius {} -> {}",
                        this.vramStats.usageMB, this.vramStats.budgetMB, Math.round(ratio * 100.0f), before, after
                );
                this.lastVramLogFrame = this.frameCounter;
            }
        }
    }

    private int getMaxRadiusSq() {
        int r = getEffectiveRtRadius() + BUILD_MARGIN_CHUNKS;
        return r * r;
    }

    private int getEvictRadiusSq() {
        int r = getEffectiveRtRadius() + EVICT_MARGIN_CHUNKS;
        return r * r;
    }

    private int getRestoreRadiusSq() {
        int r = getEffectiveRtRadius() + RESTORE_MARGIN_CHUNKS;
        return r * r;
    }

    private int clusterCenterDistSq(int secX, int secZ) {
        int cx = (secX & ~1) + 1;
        int cz = (secZ & ~1) + 1;
        int dx = cx - this.lastCamSecX;
        int dz = cz - this.lastCamSecZ;
        return dx * dx + dz * dz;
    }

    private boolean shouldUseFarCluster(int secX, int secZ, int layer) {
        if (!this.lastCamSecValid || layer != LAYER_SOLID || this.farTransformDevAddr == 0L) {
            return false;
        }
        return clusterCenterDistSq(secX, secZ) > FAR_CLUSTER_MERGE_DIST_SQ;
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

    private void resetResidencyScanState() {
        this.residencyActiveInProgress = false;
        this.residencyActiveCursor = -1;
        this.residencyDormantInProgress = false;
        this.residencyDormantCursor = -1;
        this.residencyFullMode = false;
        this.residencyMoreSplitsNeeded = false;
    }

    /**
     * F-10 / P2-C / Wave 1C: Time-sliced residency manager (<= 0.4 ms per frame CPU budget) with
     * persistent descending cursors. Evicts active BLAS + meta entries beyond
     * {@code effectiveRtRadius + 3} into the dormant table, migrates sections across the 2x2x2
     * far-cluster boundary (with SPLIT=6 / MERGE=12 hysteresis and stationary split draining),
     * and restores dormant sections re-entering {@code effectiveRtRadius + 1}.
     */
    private void updateResidency() {
        if (!this.lastCamSecValid) {
            return;
        }
        int rtRadius = getEffectiveRtRadius();
        boolean camMoved = !this.residencyValid
                || this.lastCamSecX != this.residencyCamSecX
                || this.lastCamSecZ != this.residencyCamSecZ
                || rtRadius != this.lastResidencyRadius;
        boolean retryRestore = !camMoved
                && !this.residencyActiveInProgress
                && !this.residencyDormantInProgress
                && this.dormantCount > 0
                && this.freeEntryTop > 0
                && (this.frameCounter - this.lastResidencyFrame) >= RESIDENCY_RETRY_FRAMES;

        if (camMoved || retryRestore) {
            this.residencyValid = true;
            this.residencyCamSecX = this.lastCamSecX;
            this.residencyCamSecZ = this.lastCamSecZ;
            this.lastResidencyRadius = rtRadius;
            this.lastResidencyFrame = this.frameCounter;
            this.residencyFullMode = true;
            this.residencyActiveCursor = this.activeEntryCount - 1;
            this.residencyActiveInProgress = (this.activeEntryCount > 0);
            this.residencyDormantCursor = this.dormantCount - 1;
            this.residencyDormantInProgress = (this.dormantCount > 0);
            this.residencyMoreSplitsNeeded = false;
        } else if (!this.residencyActiveInProgress
                && !this.residencyDormantInProgress
                && this.hasPendingNearClusterSplits) {
            this.residencyFullMode = false;
            this.residencyActiveCursor = this.activeEntryCount - 1;
            this.residencyActiveInProgress = (this.activeEntryCount > 0);
            this.residencyMoreSplitsNeeded = false;
        }

        if (!this.residencyActiveInProgress && !this.residencyDormantInProgress) {
            return;
        }

        long deadlineNs = System.nanoTime() + RESIDENCY_CPU_BUDGET_NS;

        if (this.residencyActiveInProgress) {
            int evictRadSq = getEvictRadiusSq();
            int merges = 0;
            int splitCandidateCount = 0;
            int totalSplitEligible = 0;
            int i = Math.min(this.residencyActiveCursor, this.activeEntryCount - 1);
            int steps = 0;
            boolean budgetExceeded = false;
            for (; i >= 0; i--) {
                if (steps > 0 && (steps & 63) == 0 && System.nanoTime() >= deadlineNs) {
                    budgetExceeded = true;
                    break;
                }
                steps++;
                int e = this.activeEntries[i];
                if (this.entryIsCluster[e]) {
                    int cDistSq = clusterCenterDistSq(this.entrySecX[e], this.entrySecZ[e]);
                    if (cDistSq > evictRadSq) {
                        evictClusterToDormant(e);
                        if (System.nanoTime() >= deadlineNs) {
                            i--;
                            budgetExceeded = (i >= 0);
                            break;
                        }
                    } else if (cDistSq <= FAR_CLUSTER_SPLIT_DIST_SQ) {
                        totalSplitEligible++;
                        if (splitCandidateCount < MAX_CLUSTER_SPLITS_PER_UPDATE) {
                            this.selectedSplitEntries[splitCandidateCount] = e;
                            this.selectedSplitDistSq[splitCandidateCount] = cDistSq;
                            splitCandidateCount++;
                        } else {
                            int worstPos = 0;
                            int worstDist = this.selectedSplitDistSq[0];
                            for (int s = 1; s < splitCandidateCount; s++) {
                                if (this.selectedSplitDistSq[s] > worstDist) {
                                    worstDist = this.selectedSplitDistSq[s];
                                    worstPos = s;
                                }
                            }
                            if (cDistSq < worstDist) {
                                this.selectedSplitEntries[worstPos] = e;
                                this.selectedSplitDistSq[worstPos] = cDistSq;
                            }
                        }
                    }
                } else if (this.residencyFullMode) {
                    int dx = this.entrySecX[e] - this.lastCamSecX;
                    int dz = this.entrySecZ[e] - this.lastCamSecZ;
                    int distSq = dx * dx + dz * dz;
                    if (distSq > evictRadSq) {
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
                                    this.pendingOpaqueVertCount[e],
                                    this.entryMetaFlags[e] & 0xFF,
                                    this.entryLocalAabb[e]
                            );
                        }
                        this.keyToEntry.remove(key);
                        int freedSlot = this.entrySlot[e];
                        deactivateEntry(e);
                        if (this.slotHost != null && freedSlot >= 0) {
                            this.slotHost.releaseSlot(freedSlot);
                        }
                        if (System.nanoTime() >= deadlineNs) {
                            i--;
                            budgetExceeded = (i >= 0);
                            break;
                        }
                    } else if (merges < MAX_CLUSTER_MERGES_PER_UPDATE
                            && shouldUseFarCluster(this.entrySecX[e], this.entrySecZ[e], this.entryLayer[e])) {
                        if (mergeNearToCluster(e)) {
                            merges++;
                            if (System.nanoTime() >= deadlineNs) {
                                i--;
                                budgetExceeded = (i >= 0);
                                break;
                            }
                        }
                    }
                }
            }

            // Split closest eligible clusters from this slice first and keep draining across frames while stationary.
            for (int s = 1; s < splitCandidateCount; s++) {
                int keyEntry = this.selectedSplitEntries[s];
                int keyDist = this.selectedSplitDistSq[s];
                int j = s - 1;
                while (j >= 0 && this.selectedSplitDistSq[j] > keyDist) {
                    this.selectedSplitEntries[j + 1] = this.selectedSplitEntries[j];
                    this.selectedSplitDistSq[j + 1] = this.selectedSplitDistSq[j];
                    j--;
                }
                this.selectedSplitEntries[j + 1] = keyEntry;
                this.selectedSplitDistSq[j + 1] = keyDist;
            }
            int splitsDone = 0;
            for (int s = 0; s < splitCandidateCount; s++) {
                int se = this.selectedSplitEntries[s];
                if (this.entryActive[se] && this.entryIsCluster[se] && splitClusterToNear(se)) {
                    splitsDone++;
                }
            }
            if (totalSplitEligible > splitsDone && splitsDone > 0) {
                this.residencyMoreSplitsNeeded = true;
            }

            if (budgetExceeded && i >= 0) {
                this.residencyActiveCursor = i;
                return;
            }
            this.residencyActiveInProgress = false;
            this.residencyActiveCursor = -1;
            this.hasPendingNearClusterSplits = this.residencyMoreSplitsNeeded;
            this.residencyMoreSplitsNeeded = false;
        }

        if (!this.residencyDormantInProgress) {
            return;
        }
        if (this.dormantCount == 0 || this.freeEntryTop == 0) {
            this.residencyDormantInProgress = false;
            this.residencyDormantCursor = -1;
            return;
        }
        if (System.nanoTime() >= deadlineNs) {
            return;
        }
        int restoreRadSq = getRestoreRadiusSq();
        int d = Math.min(this.residencyDormantCursor, this.dormantCount - 1);
        int dormantSteps = 0;
        for (; d >= 0 && this.freeEntryTop > 0; d--) {
            if (dormantSteps > 0 && (dormantSteps & 255) == 0 && System.nanoTime() >= deadlineNs) {
                this.residencyDormantCursor = d;
                return;
            }
            dormantSteps++;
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
                int opaqueCount = this.dormantOpaqueVertCount[d];
                int flags = this.dormantFlags[d] & 0xFF;
                long localAabb = this.dormantLocalAabb[d];
                removeDormantAt(d);
                if (vAddr == 0L || vCount < 4) {
                    continue;
                }
                int areaIndex = unpackKeyArea(key);
                int inAreaIndex = unpackKeyInArea(key);
                int layer = unpackKeyLayer(key);
                if (shouldUseFarCluster(secX, secZ, layer)) {
                    int ce = upsertFarClusterSubSection(
                            areaIndex, inAreaIndex, key, secX, secY, secZ, layer,
                            vAddr, vBufSize, firstVert, vCount, opaqueCount, flags
                    );
                    if (ce != INVALID_ENTRY) {
                        if (System.nanoTime() >= deadlineNs && d > 0) {
                            this.residencyDormantCursor = d - 1;
                            return;
                        }
                        continue;
                    }
                }
                int e = activateEntry(key, areaIndex, inAreaIndex, layer);
                assignSlotAndQueue(e, secX, secY, secZ, vAddr, vBufSize, firstVert, vCount, opaqueCount, flags, localAabb);
                if (System.nanoTime() >= deadlineNs && d > 0) {
                    this.residencyDormantCursor = d - 1;
                    return;
                }
            }
        }
        this.residencyDormantInProgress = false;
        this.residencyDormantCursor = -1;
    }

    private void evictEntryToDormant(int e) {
        if (!this.entryActive[e]) {
            return;
        }
        if (this.entryIsCluster[e]) {
            evictClusterToDormant(e);
            return;
        }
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
                    this.pendingOpaqueVertCount[e],
                    this.entryMetaFlags[e] & 0xFF,
                    this.entryLocalAabb[e]
            );
        }
        this.keyToEntry.remove(key);
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        if (this.slotHost != null && freedSlot >= 0) {
            this.slotHost.releaseSlot(freedSlot);
        }
    }

    private void evictClusterToDormant(int e) {
        int cid = this.entryClusterId[e];
        long vAddr = this.pendingVertDevAddr[e];
        long vBufSize = this.pendingVertBufSize[e];
        int gx = this.entrySecX[e];
        int gy = this.entrySecY[e];
        int gz = this.entrySecZ[e];
        if (cid >= 0 && vAddr != 0L) {
            int mask = this.clusterSubMask[cid];
            int base = cid << 3;
            for (int sub = 0; sub < 8; sub++) {
                if ((mask & (1 << sub)) == 0) {
                    continue;
                }
                int vCount = this.clusterSubVertCount[base + sub];
                if (vCount >= 4) {
                    storeDormant(
                            this.clusterSubSecKey[base + sub],
                            gx + (sub & 1),
                            gy + ((sub >> 1) & 1),
                            gz + ((sub >> 2) & 1),
                            vAddr,
                            vBufSize,
                            this.clusterSubFirstVert[base + sub],
                            vCount,
                            this.clusterSubOpaqueVertCount[base + sub],
                            this.clusterSubMetaFlags[base + sub] & 0xFF,
                            0L
                    );
                }
            }
        }
        this.clusterKeyToEntry.remove(this.entryKey[e]);
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        if (this.slotHost != null && freedSlot >= 0) {
            this.slotHost.releaseSlot(freedSlot);
        }
    }

    private boolean splitClusterToNear(int e) {
        int cid = this.entryClusterId[e];
        if (cid < 0) {
            return false;
        }
        int mask = this.clusterSubMask[cid];
        int subCount = Integer.bitCount(mask);
        if (this.freeEntryTop + 1 < subCount) {
            return false;
        }
        int areaIndex = this.entryAreaIndex[e];
        int layer = this.entryLayer[e];
        int gx = this.entrySecX[e];
        int gy = this.entrySecY[e];
        int gz = this.entrySecZ[e];
        long vAddr = this.pendingVertDevAddr[e];
        long vBufSize = this.pendingVertBufSize[e];
        int base = cid << 3;
        int n = 0;
        for (int sub = 0; sub < 8; sub++) {
            if ((mask & (1 << sub)) == 0) {
                continue;
            }
            this.tmpSplitSub[n] = sub;
            this.tmpSplitInArea[n] = this.clusterSubInArea[base + sub];
            this.tmpSplitFirstVert[n] = this.clusterSubFirstVert[base + sub];
            this.tmpSplitVertCount[n] = this.clusterSubVertCount[base + sub];
            this.tmpSplitOpaqueVertCount[n] = this.clusterSubOpaqueVertCount[base + sub];
            this.tmpSplitFlags[n] = this.clusterSubMetaFlags[base + sub] & 0xFF;
            n++;
        }
        this.clusterKeyToEntry.remove(this.entryKey[e]);
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        if (this.slotHost != null && freedSlot >= 0) {
            this.slotHost.releaseSlot(freedSlot);
        }
        if (vAddr == 0L) {
            return true;
        }
        for (int k = 0; k < n && this.freeEntryTop > 0; k++) {
            int sub = this.tmpSplitSub[k];
            int inArea = this.tmpSplitInArea[k];
            int vCount = this.tmpSplitVertCount[k];
            if (vCount < 4) {
                continue;
            }
            long secKey = packKey(areaIndex, inArea, layer);
            int ne = activateEntry(secKey, areaIndex, inArea, layer);
            assignSlotAndQueue(
                    ne,
                    gx + (sub & 1),
                    gy + ((sub >> 1) & 1),
                    gz + ((sub >> 2) & 1),
                    vAddr,
                    vBufSize,
                    this.tmpSplitFirstVert[k],
                    vCount,
                    this.tmpSplitOpaqueVertCount[k],
                    this.tmpSplitFlags[k],
                    0L
            );
        }
        return true;
    }

    private boolean mergeNearToCluster(int e) {
        int areaIndex = this.entryAreaIndex[e];
        int inArea = this.entryInAreaIndex[e];
        int layer = this.entryLayer[e];
        int secX = this.entrySecX[e];
        int secY = this.entrySecY[e];
        int secZ = this.entrySecZ[e];
        long secKey = this.entryKey[e];
        long vAddr = this.pendingVertDevAddr[e];
        long vBufSize = this.pendingVertBufSize[e];
        int firstVert = this.pendingFirstVert[e];
        int vCount = this.pendingVertCount[e];
        int opaqueCount = this.pendingOpaqueVertCount[e];
        int flags = this.entryMetaFlags[e] & 0xFF;
        if (vAddr == 0L || vCount < 4) {
            return false;
        }
        int gx = secX & ~1;
        int gy = secY & ~1;
        int gz = secZ & ~1;
        long clusterKey = packClusterKey(areaIndex, gx, gy, gz, layer);
        if (this.clusterKeyToEntry.get(clusterKey) == INVALID_ENTRY
                && (this.freeEntryTop == 0 || this.freeClusterTop == 0)) {
            return false;
        }
        this.keyToEntry.remove(secKey);
        int freedSlot = this.entrySlot[e];
        deactivateEntry(e);
        if (this.slotHost != null && freedSlot >= 0) {
            this.slotHost.releaseSlot(freedSlot);
        }
        upsertFarClusterSubSection(
                areaIndex, inArea, secKey, secX, secY, secZ, layer,
                vAddr, vBufSize, firstVert, vCount, opaqueCount, flags
        );
        return true;
    }

    private void storeDormant(long key, int secX, int secY, int secZ, long vertDevAddr, long vertBufSize,
                              int firstVert, int vertCount, int opaqueVertCount, int flags, long packedLocalAabb) {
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
            this.dormantAreaPrev[d] = -1;
            this.dormantAreaNext[d] = -1;
            linkDormantToArea(d, unpackKeyArea(key));
        }
        this.dormantSecX[d] = secX;
        this.dormantSecY[d] = secY;
        this.dormantSecZ[d] = secZ;
        this.dormantVertDevAddr[d] = vertDevAddr;
        this.dormantVertBufSize[d] = vertBufSize;
        this.dormantFirstVert[d] = firstVert;
        this.dormantVertCount[d] = vertCount;
        this.dormantOpaqueVertCount[d] = opaqueVertCount;
        this.dormantFlags[d] = (byte) flags;
        this.dormantLocalAabb[d] = packedLocalAabb;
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
        this.dormantOpaqueVertCount = Arrays.copyOf(this.dormantOpaqueVertCount, next);
        this.dormantFlags = Arrays.copyOf(this.dormantFlags, next);
        this.dormantLocalAabb = Arrays.copyOf(this.dormantLocalAabb, next);
        this.dormantAreaPrev = Arrays.copyOf(this.dormantAreaPrev, next);
        this.dormantAreaNext = Arrays.copyOf(this.dormantAreaNext, next);
        Arrays.fill(this.dormantAreaPrev, cur, next, -1);
        Arrays.fill(this.dormantAreaNext, cur, next, -1);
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
        unlinkDormantFromArea(d, unpackKeyArea(removedKey));
        int last = --this.dormantCount;
        if (d < last) {
            long movedKey = this.dormantKey[last];
            int movedArea = unpackKeyArea(movedKey);
            unlinkDormantFromArea(last, movedArea);
            this.dormantKey[d] = movedKey;
            this.dormantVertDevAddr[d] = this.dormantVertDevAddr[last];
            this.dormantVertBufSize[d] = this.dormantVertBufSize[last];
            this.dormantSecX[d] = this.dormantSecX[last];
            this.dormantSecY[d] = this.dormantSecY[last];
            this.dormantSecZ[d] = this.dormantSecZ[last];
            this.dormantFirstVert[d] = this.dormantFirstVert[last];
            this.dormantVertCount[d] = this.dormantVertCount[last];
            this.dormantOpaqueVertCount[d] = this.dormantOpaqueVertCount[last];
            this.dormantFlags[d] = this.dormantFlags[last];
            this.dormantLocalAabb[d] = this.dormantLocalAabb[last];
            this.keyToDormant.put(movedKey, d);
            linkDormantToArea(d, movedArea);
        }
    }

    private void clearDormant() {
        this.keyToDormant.clear();
        this.areaDormantHead.clear();
        Arrays.fill(this.dormantAreaPrev, 0, this.dormantCount, -1);
        Arrays.fill(this.dormantAreaNext, 0, this.dormantCount, -1);
        this.dormantCount = 0;
        this.loggedDormantFull = false;
    }

    private void linkActiveToArea(int e, int areaIndex) {
        int head = this.areaActiveHead.get(areaIndex);
        this.entryAreaPrev[e] = -1;
        this.entryAreaNext[e] = head;
        if (head >= 0) {
            this.entryAreaPrev[head] = e;
        }
        this.areaActiveHead.put(areaIndex, e);
    }

    private void unlinkActiveFromArea(int e) {
        int areaIndex = this.entryAreaIndex[e];
        int prev = this.entryAreaPrev[e];
        int next = this.entryAreaNext[e];
        if (prev >= 0) {
            this.entryAreaNext[prev] = next;
        } else if (this.areaActiveHead.get(areaIndex) == e) {
            if (next >= 0) {
                this.areaActiveHead.put(areaIndex, next);
            } else {
                this.areaActiveHead.remove(areaIndex);
            }
        }
        if (next >= 0) {
            this.entryAreaPrev[next] = prev;
        }
        this.entryAreaPrev[e] = -1;
        this.entryAreaNext[e] = -1;
    }

    private void linkDormantToArea(int d, int areaIndex) {
        int head = this.areaDormantHead.get(areaIndex);
        this.dormantAreaPrev[d] = -1;
        this.dormantAreaNext[d] = head;
        if (head >= 0) {
            this.dormantAreaPrev[head] = d;
        }
        this.areaDormantHead.put(areaIndex, d);
    }

    private void unlinkDormantFromArea(int d, int areaIndex) {
        int prev = this.dormantAreaPrev[d];
        int next = this.dormantAreaNext[d];
        if (prev >= 0) {
            this.dormantAreaNext[prev] = next;
        } else if (this.areaDormantHead.get(areaIndex) == d) {
            if (next >= 0) {
                this.areaDormantHead.put(areaIndex, next);
            } else {
                this.areaDormantHead.remove(areaIndex);
            }
        }
        if (next >= 0) {
            this.dormantAreaPrev[next] = prev;
        }
        this.dormantAreaPrev[d] = -1;
        this.dormantAreaNext[d] = -1;
    }

    private boolean isEntryInLastCamRadius(int e) {
        if (!this.lastCamSecValid) {
            return true;
        }
        int dx = this.entrySecX[e] - this.lastCamSecX;
        int dz = this.entrySecZ[e] - this.lastCamSecZ;
        return dx * dx + dz * dz <= getMaxRadiusSq();
    }

    private boolean isEntryInTlasRadius(int e) {
        if (!this.lastCamSecValid) {
            return true;
        }
        int dx = this.entrySecX[e] - this.lastCamSecX;
        int dz = this.entrySecZ[e] - this.lastCamSecZ;
        return dx * dx + dz * dz <= getEvictRadiusSq();
    }

    private boolean isEntryNearCamera(int e) {
        if (!this.lastCamSecValid) {
            return true;
        }
        if (this.entryIsCluster[e]) {
            return false;
        }
        int dx = this.entrySecX[e] - this.lastCamSecX;
        int dz = this.entrySecZ[e] - this.lastCamSecZ;
        return dx * dx + dz * dz <= NEAR_CAMERA_IMMEDIATE_DIST_SQ;
    }

    private void requestBlasChangeGenBump(boolean immediate) {
        if (immediate) {
            this.blasChangeGen++;
            this.pendingDistantBlasGenBump = false;
            this.lastBlasGenBumpFrame = this.frameCounter;
        } else {
            this.pendingDistantBlasGenBump = true;
        }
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
                    if (this.compactQueryPoolInitTimeline > 0L && nowCompleted >= this.compactQueryPoolInitTimeline) {
                        this.compactQueryPoolInitTimeline = 0L;
                    }
                    if (!this.lastCamSecValid) {
                        requestBlasChangeGenBump(true);
                    } else {
                        boolean nearDone = nowCompleted >= this.earliestNearFirstBuildTimeline;
                        if (nearDone) {
                            if (nowCompleted >= this.latestNearFirstBuildTimeline) {
                                this.earliestNearFirstBuildTimeline = Long.MAX_VALUE;
                                this.latestNearFirstBuildTimeline = 0L;
                            } else {
                                this.earliestNearFirstBuildTimeline = nowCompleted + 1L;
                            }
                            requestBlasChangeGenBump(true);
                        }
                        if (nowCompleted >= this.earliestInRadiusFirstBuildTimeline) {
                            if (nowCompleted >= this.latestInRadiusFirstBuildTimeline) {
                                this.earliestInRadiusFirstBuildTimeline = Long.MAX_VALUE;
                                this.latestInRadiusFirstBuildTimeline = 0L;
                            } else {
                                this.earliestInRadiusFirstBuildTimeline = nowCompleted + 1L;
                            }
                            if (!nearDone) {
                                requestBlasChangeGenBump(false);
                            }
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
        this.completedTimelineValue = 0L;
        this.promotedTimelineValue = 0L;
        this.waitedGraphicsTimelineValue = 0L;
        this.pendingFirstBuildCount = 0;
        this.compactQueryPoolInitTimeline = 0L;
    }

    private void resetEntryArrays() {
        Arrays.fill(this.entryActive, false);
        Arrays.fill(this.entryQueuedDirty, false);
        Arrays.fill(this.entryDirtyPos, -1);
        Arrays.fill(this.entryAreaPrev, -1);
        Arrays.fill(this.entryAreaNext, -1);
        Arrays.fill(this.entryInPromoteList, false);
        Arrays.fill(this.entryIsCluster, false);
        Arrays.fill(this.entryClusterId, -1);
        Arrays.fill(this.entryAsHandle, VK_NULL_HANDLE);
        Arrays.fill(this.entryAsDevAddr, 0L);
        Arrays.fill(this.entryPageIdx, -1);
        Arrays.fill(this.entrySlot, -1);
        Arrays.fill(this.entryExtSlot, -1);
        Arrays.fill(this.entryReadyTimeline, 0L);
        Arrays.fill(this.entryGen, 0L);
        Arrays.fill(this.pendingNewHandle, VK_NULL_HANDLE);
        Arrays.fill(this.pendingNewIsCompaction, false);
        Arrays.fill(this.clusterSubMask, 0);
        this.activeEntryCount = 0;
        this.dirtyCount = 0;
        this.pendingPromoteCount = 0;
        this.freeEntryTop = MAX_ENTRIES;
        for (int i = 0; i < MAX_ENTRIES; i++) {
            this.freeEntries[i] = MAX_ENTRIES - 1 - i;
        }
        this.freeClusterTop = MAX_CLUSTERS;
        for (int i = 0; i < MAX_CLUSTERS; i++) {
            this.freeClusterIds[i] = MAX_CLUSTERS - 1 - i;
        }
    }
}
