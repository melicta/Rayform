package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.EntityPartProxyCollector;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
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
import static org.lwjgl.vulkan.VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/**
 * Per-frame ring-buffered TLAS builder with a 64-block snapped anchor,
 * fixed TLAS handles for zero descriptor churn, and a shared unit-cube BLAS
 * for dynamic entity/block-entity proxy AABBs.
 */
public final class TlasBuilder {

    public static final int INITIAL_INSTANCE_CAPACITY = 16384;
    public static final int MAX_ENTITY_PROXIES = 512;
    // Keep update streak short (32) so MODE_UPDATE_KHR refit BVH bounds stay crisp as mobs move around.
    private static final int MAX_UPDATE_STREAK = 32;
    private static final float ENTITY_TRANSFORM_QUANT_SCALE = 64.0f;
    private static final int TERRAIN_DIRTY_WORDS = SectionBlasPool.MAX_ENTRIES / 64;
    private static final int MAX_INSTANCE_COPY_REGIONS = 16;
    private static final int INSTANCE_COPY_MERGE_GAP = 32;
    public static final float ANCHOR_SNAP_BLOCKS = 64.0f;
    public static final float ANCHOR_RECENTER_DIST = 128.0f;

    public static final int TERRAIN_SLOT_MASK = 0x3FFF;
    public static final int TERRAIN_LAYER_SHIFT = 14;
    public static final int RT_ENTITY_GLASS_BIT = 0x00200000;
    /** Dedicated TLAS instance mask for {@link SectionBlasPool#LAYER_WATER} (never overlaps {@code MASK_COLORED_GLASS}). */
    public static final int MASK_WATER = 0x10;

    private static final int TLAS_BUILD_FLAGS =
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                    | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

    private static final int INSTANCE_SIZE = VkAccelerationStructureInstanceKHR.SIZEOF;
    // 5 chunks (80m = 64m 128^3 voxel window + 1-chunk snappedSec hysteresis) Chebyshev gate for
    // RT_FLAG_HAS_COLORED_GLASS: excludes >80m glass outside voxelAlbedoEmit so glassSphere stays tight.
    private static final int COLORED_GLASS_NEARBY_CHUNKS = 5;
    private static final float SECTION_HALF_EXTENT = 8.0f;
    private static final float SECTION_HALF_DIAG = (float) (8.0 * Math.sqrt(3.0));

    private static final int AS_STORAGE_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int INPUT_USAGE =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    private static final int GPU_INSTANCE_USAGE =
            INPUT_USAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    private static final int STAGING_INSTANCE_USAGE =
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    private static final int SCRATCH_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    public static final float[] UNIT_CUBE_VERTS = {
            0f, 0f, 0f,
            1f, 0f, 0f,
            1f, 1f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f,
            1f, 0f, 1f,
            1f, 1f, 1f,
            0f, 1f, 1f
    };

    public static final short[] UNIT_CUBE_INDICES = {
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
            0, 1, 5, 0, 5, 4, // -Y
            3, 7, 6, 3, 6, 2  // +Y
    };

    private int framesNum = 0;
    private long[] tlasHandles;
    private long[] tlasDevAddrs;
    private Buffer[] tlasBuffers;
    private Buffer[] instanceBuffers;
    private Buffer[] instanceStagingBuffers;
    private int[] instanceCapacities;
    private long[] tlasGeneration;
    private long[] builtSlotGen;
    private boolean[] slotHasNearbyColoredGlass;
    private boolean[] slotHasOpaqueEntities;
    private int[] slotInstanceCount;
    private boolean[] slotTerrainUploaded;
    private long[] builtTerrainSig;
    private long[] builtTerrainLayoutSig;
    private int[] builtTerrainCount;
    private boolean[] builtTerrainHasGlass;
    private float[] builtTerrainGlassMinX;
    private float[] builtTerrainGlassMinY;
    private float[] builtTerrainGlassMinZ;
    private float[] builtTerrainGlassMaxX;
    private float[] builtTerrainGlassMaxY;
    private float[] builtTerrainGlassMaxZ;
    private float[] slotGlassCenterX;
    private float[] slotGlassCenterY;
    private float[] slotGlassCenterZ;
    private float[] slotGlassRadius;
    private int[] builtInstanceCount;
    private int[] builtRawProxyCount;
    private boolean[] builtValid;
    private int[] slotUpdateStreak;

    // P2-C: Canonical terrain slot table + per-frame dirty bitsets for incremental TLAS uploads
    private final int[] entryToTlasSlot = new int[SectionBlasPool.MAX_ENTRIES];
    private final int[] tlasSlotToEntry = new int[SectionBlasPool.MAX_ENTRIES];
    private int canonicalTerrainCount = 0;
    private boolean canonicalValid = false;
    private long terrainLayoutGen = 1L;
    private long canonicalAnchorBitsX = 0L;
    private long canonicalAnchorBitsY = 0L;
    private long canonicalAnchorBitsZ = 0L;
    private int canonicalRefSecX = 0;
    private int canonicalRefSecY = 0;
    private int canonicalRefSecZ = 0;
    private int canonicalRadius = -1;
    private long lastCanonicalMutSeq = Long.MIN_VALUE;
    private boolean canonicalTerrainHasGlass = false;
    private float canonicalGlassMinX = Float.POSITIVE_INFINITY;
    private float canonicalGlassMinY = Float.POSITIVE_INFINITY;
    private float canonicalGlassMinZ = Float.POSITIVE_INFINITY;
    private float canonicalGlassMaxX = Float.NEGATIVE_INFINITY;
    private float canonicalGlassMaxY = Float.NEGATIVE_INFINITY;
    private float canonicalGlassMaxZ = Float.NEGATIVE_INFINITY;
    private float canonicalGlassSphereCx = 0.0f;
    private float canonicalGlassSphereCy = 0.0f;
    private float canonicalGlassSphereCz = 0.0f;
    private float canonicalGlassSphereR = 0.0f;
    private final float[] glassExtX = new float[6];
    private final float[] glassExtY = new float[6];
    private final float[] glassExtZ = new float[6];
    private long[][] dirtyTerrainSlotWords;
    private boolean[] needsFullTerrainUpload;
    private boolean[] hasDirtyTerrainSlots;
    private final int[] copyRunStart = new int[MAX_INSTANCE_COPY_REGIONS + 1];
    private final int[] copyRunEnd = new int[MAX_INSTANCE_COPY_REGIONS + 1];

    private Buffer[] scratchBuffers;
    private long[] scratchSizes;

    // Shared unit-cube [0,1]^3 BLAS for entity/BE proxies
    private long entityBoxBlasHandle = VK_NULL_HANDLE;
    private long entityBoxBlasDevAddr = 0L;
    private Buffer entityBoxBlasBuffer;
    private Buffer entityBoxVertBuffer;
    private Buffer entityBoxIdxBuffer;
    private boolean entityBoxBuilt = false;

    private double anchorX = 0.0;
    private double anchorY = 0.0;
    private double anchorZ = 0.0;
    private boolean anchorInitialized = false;
    private int snappedSecX = 0;
    private int snappedSecY = 0;
    private int snappedSecZ = 0;
    private boolean snappedSecInitialized = false;
    private float camOffsetX = 0.0f;
    private float camOffsetY = 0.0f;
    private float camOffsetZ = 0.0f;
    private int lastInstanceCount = 0;
    private boolean loggedFirstNonEmptyTlas = false;
    private long lastSceneSig = Long.MIN_VALUE;
    private boolean hasNearbyColoredGlass = false;
    private boolean hasOpaqueEntities = false;
    private float coloredGlassCenterX = 0.0f;
    private float coloredGlassCenterY = 0.0f;
    private float coloredGlassCenterZ = 0.0f;
    private float coloredGlassRadius = -1.0f;

    // Zero-alloc latest-frame snapshot for GI/Specular colored-glass sphere culling (<0 = unbounded fallback)
    private static volatile float lastGlassCenterX = 0.0f;
    private static volatile float lastGlassCenterY = 0.0f;
    private static volatile float lastGlassCenterZ = 0.0f;
    private static volatile float lastGlassRadius = -1.0f;

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0 || DeviceManager.vkDevice == null || !DeviceManager.rayQuerySupported) {
            return;
        }
        this.framesNum = framesNum;
        this.tlasHandles = new long[framesNum];
        this.tlasDevAddrs = new long[framesNum];
        this.tlasBuffers = new Buffer[framesNum];
        this.instanceBuffers = new Buffer[framesNum];
        this.instanceStagingBuffers = new Buffer[framesNum];
        this.instanceCapacities = new int[framesNum];
        this.tlasGeneration = new long[framesNum];
        this.builtSlotGen = new long[framesNum];
        Arrays.fill(this.builtSlotGen, Long.MIN_VALUE);
        this.slotHasNearbyColoredGlass = new boolean[framesNum];
        this.slotHasOpaqueEntities = new boolean[framesNum];
        this.slotInstanceCount = new int[framesNum];
        this.slotTerrainUploaded = new boolean[framesNum];
        this.builtTerrainSig = new long[framesNum];
        Arrays.fill(this.builtTerrainSig, Long.MIN_VALUE);
        this.builtTerrainLayoutSig = new long[framesNum];
        Arrays.fill(this.builtTerrainLayoutSig, Long.MIN_VALUE);
        this.builtTerrainCount = new int[framesNum];
        this.builtTerrainHasGlass = new boolean[framesNum];
        this.builtTerrainGlassMinX = new float[framesNum];
        this.builtTerrainGlassMinY = new float[framesNum];
        this.builtTerrainGlassMinZ = new float[framesNum];
        this.builtTerrainGlassMaxX = new float[framesNum];
        this.builtTerrainGlassMaxY = new float[framesNum];
        this.builtTerrainGlassMaxZ = new float[framesNum];
        this.slotGlassCenterX = new float[framesNum];
        this.slotGlassCenterY = new float[framesNum];
        this.slotGlassCenterZ = new float[framesNum];
        this.slotGlassRadius = new float[framesNum];
        Arrays.fill(this.slotGlassRadius, -1.0f);
        this.builtInstanceCount = new int[framesNum];
        this.builtRawProxyCount = new int[framesNum];
        this.builtValid = new boolean[framesNum];
        this.slotUpdateStreak = new int[framesNum];
        this.dirtyTerrainSlotWords = new long[framesNum][TERRAIN_DIRTY_WORDS];
        this.needsFullTerrainUpload = new boolean[framesNum];
        Arrays.fill(this.needsFullTerrainUpload, true);
        this.hasDirtyTerrainSlots = new boolean[framesNum];
        Arrays.fill(this.hasDirtyTerrainSlots, true);
        Arrays.fill(this.entryToTlasSlot, -1);
        this.canonicalTerrainCount = 0;
        this.canonicalValid = false;
        this.lastCanonicalMutSeq = Long.MIN_VALUE;
        this.canonicalTerrainHasGlass = false;
        this.scratchBuffers = new Buffer[framesNum];
        this.scratchSizes = new long[framesNum];
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;
        this.hasOpaqueEntities = false;
        this.snappedSecInitialized = false;
        setColoredGlassSphere(0.0f, 0.0f, 0.0f, -1.0f);

        for (int i = 0; i < framesNum; i++) {
            this.scratchSizes[i] = 4L * 1024L * 1024L;
            this.scratchBuffers[i] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtTlasScratch_" + i,
                    this.scratchSizes[i],
                    SCRATCH_USAGE,
                    MemoryTypes.GPU_MEM,
                    false
            );
            this.instanceCapacities[i] = INITIAL_INSTANCE_CAPACITY;
            long instBytes = (long) INITIAL_INSTANCE_CAPACITY * INSTANCE_SIZE;
            this.instanceStagingBuffers[i] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtInstancesStaging_" + i,
                    instBytes,
                    STAGING_INSTANCE_USAGE,
                    MemoryTypes.HOST_MEM,
                    false
            );
            this.instanceBuffers[i] = RtBufferUtil.createRtBuffer(
                    "Hybrid RtInstances_" + i,
                    instBytes,
                    GPU_INSTANCE_USAGE,
                    MemoryTypes.GPU_MEM,
                    false
            );
            allocateTlasForFrame(i, INITIAL_INSTANCE_CAPACITY);
        }

        createUnitCubeBuffers();
    }

    public void recreateForFrames(int newFramesNum) {
        init(newFramesNum);
    }

    public void resetAnchor() {
        this.anchorInitialized = false;
        this.snappedSecInitialized = false;
        this.camOffsetX = 0.0f;
        this.camOffsetY = 0.0f;
        this.camOffsetZ = 0.0f;
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;
        this.hasOpaqueEntities = false;
        setColoredGlassSphere(0.0f, 0.0f, 0.0f, -1.0f);
        if (this.builtSlotGen != null) {
            Arrays.fill(this.builtSlotGen, Long.MIN_VALUE);
        }
        if (this.slotTerrainUploaded != null) {
            Arrays.fill(this.slotTerrainUploaded, false);
        }
        if (this.builtTerrainSig != null) {
            Arrays.fill(this.builtTerrainSig, Long.MIN_VALUE);
        }
        if (this.builtTerrainLayoutSig != null) {
            Arrays.fill(this.builtTerrainLayoutSig, Long.MIN_VALUE);
        }
        if (this.builtTerrainCount != null) {
            Arrays.fill(this.builtTerrainCount, 0);
        }
        if (this.builtTerrainHasGlass != null) {
            Arrays.fill(this.builtTerrainHasGlass, false);
        }
        if (this.slotGlassRadius != null) {
            Arrays.fill(this.slotGlassRadius, -1.0f);
        }
        if (this.builtInstanceCount != null) {
            Arrays.fill(this.builtInstanceCount, 0);
        }
        if (this.builtRawProxyCount != null) {
            Arrays.fill(this.builtRawProxyCount, 0);
        }
        if (this.builtValid != null) {
            Arrays.fill(this.builtValid, false);
        }
        if (this.slotUpdateStreak != null) {
            Arrays.fill(this.slotUpdateStreak, 0);
        }
        Arrays.fill(this.entryToTlasSlot, -1);
        this.canonicalTerrainCount = 0;
        this.canonicalValid = false;
        this.lastCanonicalMutSeq = Long.MIN_VALUE;
        this.canonicalTerrainHasGlass = false;
        if (this.needsFullTerrainUpload != null) {
            Arrays.fill(this.needsFullTerrainUpload, true);
        }
        if (this.hasDirtyTerrainSlots != null) {
            Arrays.fill(this.hasDirtyTerrainSlots, true);
        }
        if (this.dirtyTerrainSlotWords != null) {
            for (long[] words : this.dirtyTerrainSlotWords) {
                Arrays.fill(words, 0L);
            }
        }
    }

    /**
     * Updates the per-frame TLAS if scene geometry, snapped chunk window, anchor, or entity proxies
     * changed since this ring slot was last built.
     *
     * @return {@code true} if an acceleration structure build was recorded on {@code cmd}
     */
    public boolean build(
            VkCommandBuffer cmd,
            int frameIndex,
            SectionBlasPool blasPool,
            double camX,
            double camY,
            double camZ,
            EntityPartProxyCollector proxyCollector
    ) {
        if (this.framesNum <= 0 || frameIndex < 0 || frameIndex >= this.framesNum || DeviceManager.vkDevice == null) {
            return false;
        }

        updateAnchor(camX, camY, camZ);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            boolean builtAny = false;
            if (!this.entityBoxBuilt) {
                buildUnitCubeBlas(cmd, frameIndex, stack);
                if (this.entityBoxBuilt) {
                    builtAny = true;
                }
            }

            // 1-chunk hysteresis on TLAS terrain signature (#10 F7): only snap to new chunk coords when
            // camera moves >1 chunk from snappedSec, preventing full TLAS rebuilds when straddling a chunk border.
            int camSecX = Math.floorDiv((int) Math.floor(camX), 16);
            int camSecY = Math.floorDiv((int) Math.floor(camY), 16);
            int camSecZ = Math.floorDiv((int) Math.floor(camZ), 16);
            if (!this.snappedSecInitialized
                    || Math.abs(camSecX - this.snappedSecX) > 1
                    || Math.abs(camSecY - this.snappedSecY) > 1
                    || Math.abs(camSecZ - this.snappedSecZ) > 1) {
                this.snappedSecX = camSecX;
                this.snappedSecY = camSecY;
                this.snappedSecZ = camSecZ;
                this.snappedSecInitialized = true;
            }
            int refSecX = this.snappedSecX;
            int refSecY = this.snappedSecY;
            int refSecZ = this.snappedSecZ;
            int rtRadius = (blasPool != null) ? blasPool.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS;
            int radiusChunks = rtRadius + 2;
            int radiusChunksSq = radiusChunks * radiusChunks;

            int rawProxyCount = (proxyCollector != null) ? proxyCollector.getObbCount() : 0;
            int maxProxies = (this.entityBoxBuilt && this.entityBoxBlasDevAddr != 0L && rawProxyCount > 0)
                    ? Math.min(rawProxyCount, MAX_ENTITY_PROXIES)
                    : 0;
            int paddedProxyCount = (maxProxies > 0 && this.entityBoxBlasDevAddr != 0L)
                    ? Math.min(MAX_ENTITY_PROXIES, (maxProxies + 31) & ~31)
                    : 0;
            long blasGen = (blasPool != null) ? blasPool.getChangeGeneration() : 0L;
            long terrainSig = computeTerrainSignature(blasGen, refSecX, refSecY, refSecZ, rtRadius);
            long sceneSig = computeSceneSignature(terrainSig, maxProxies, proxyCollector);

            if (sceneSig == this.lastSceneSig
                    && this.builtSlotGen != null
                    && this.builtSlotGen[frameIndex] == sceneSig
                    && this.tlasHandles[frameIndex] != VK_NULL_HANDLE) {
                this.hasNearbyColoredGlass = this.slotHasNearbyColoredGlass[frameIndex];
                this.hasOpaqueEntities = this.slotHasOpaqueEntities[frameIndex];
                this.lastInstanceCount = this.slotInstanceCount[frameIndex];
                setColoredGlassSphere(
                        this.slotGlassCenterX[frameIndex],
                        this.slotGlassCenterY[frameIndex],
                        this.slotGlassCenterZ[frameIndex],
                        this.slotGlassRadius[frameIndex]
                );
                return builtAny;
            }

            // P2-C: Keep canonical terrain slot table synced via O(changed_slots) mutation log
            // (falling back to full scan only on anchor/window/radius changes or log overflow).
            if (blasPool != null) {
                syncCanonicalTerrain(blasPool, refSecX, refSecY, refSecZ, rtRadius, radiusChunksSq);
            } else {
                this.canonicalTerrainCount = 0;
                this.canonicalTerrainHasGlass = false;
            }

            int maxCapLimit = (int) Math.min(Integer.MAX_VALUE, DeviceManager.rtCapabilities.maxInstanceCount());
            int terrainNeeded = this.canonicalTerrainCount;
            int maxNeeded = Math.min(terrainNeeded + paddedProxyCount, maxCapLimit);
            if (maxNeeded > this.instanceCapacities[frameIndex]) {
                growInstanceBuffer(frameIndex, maxNeeded);
            }

            long dstBase = this.instanceStagingBuffers[frameIndex].getDataPtr();
            int cap = this.instanceCapacities[frameIndex];
            int terrainCount = Math.min(this.canonicalTerrainCount, cap);
            int instanceCount = terrainCount;
            int activeProxyCount = 0;
            boolean terrainHasGlass = this.canonicalTerrainHasGlass;
            boolean nearbyColoredGlass = terrainHasGlass;
            boolean opaqueEntities = false;
            float tGlassMinX = terrainHasGlass ? this.canonicalGlassMinX : Float.POSITIVE_INFINITY;
            float tGlassMinY = terrainHasGlass ? this.canonicalGlassMinY : Float.POSITIVE_INFINITY;
            float tGlassMinZ = terrainHasGlass ? this.canonicalGlassMinZ : Float.POSITIVE_INFINITY;
            float tGlassMaxX = terrainHasGlass ? this.canonicalGlassMaxX : Float.NEGATIVE_INFINITY;
            float tGlassMaxY = terrainHasGlass ? this.canonicalGlassMaxY : Float.NEGATIVE_INFINITY;
            float tGlassMaxZ = terrainHasGlass ? this.canonicalGlassMaxZ : Float.NEGATIVE_INFINITY;
            boolean hasGlassSphere = terrainHasGlass && this.canonicalGlassSphereR > 0.0f;
            float sphereCx = hasGlassSphere ? this.canonicalGlassSphereCx : 0.0f;
            float sphereCy = hasGlassSphere ? this.canonicalGlassSphereCy : 0.0f;
            float sphereCz = hasGlassSphere ? this.canonicalGlassSphereCz : 0.0f;
            float sphereR = hasGlassSphere ? this.canonicalGlassSphereR : 0.0f;

            boolean doFullTerrainUpload = this.needsFullTerrainUpload[frameIndex] || !this.slotTerrainUploaded[frameIndex];
            int runCount = 0;
            int minCopySlot = Integer.MAX_VALUE;
            int maxCopySlot = -1;

            if (dstBase != 0L && blasPool != null) {
                if (doFullTerrainUpload) {
                    for (int slot = 0; slot < terrainCount; slot++) {
                        int e = this.tlasSlotToEntry[slot];
                        writeTerrainInstanceForEntry(dstBase + (long) slot * INSTANCE_SIZE, blasPool, e);
                    }
                    this.needsFullTerrainUpload[frameIndex] = false;
                    this.hasDirtyTerrainSlots[frameIndex] = false;
                    Arrays.fill(this.dirtyTerrainSlotWords[frameIndex], 0L);
                    if (terrainCount > 0) {
                        this.copyRunStart[0] = 0;
                        this.copyRunEnd[0] = terrainCount - 1;
                        runCount = 1;
                        minCopySlot = 0;
                        maxCopySlot = terrainCount - 1;
                    }
                } else if (this.hasDirtyTerrainSlots[frameIndex]) {
                    long[] words = this.dirtyTerrainSlotWords[frameIndex];
                    boolean overflowedRuns = false;
                    for (int w = 0; w < TERRAIN_DIRTY_WORDS; w++) {
                        long bits = words[w];
                        if (bits == 0L) {
                            continue;
                        }
                        int baseSlot = w << 6;
                        while (bits != 0L) {
                            int tz = Long.numberOfTrailingZeros(bits);
                            int slot = baseSlot + tz;
                            if (slot < terrainCount) {
                                int e = this.tlasSlotToEntry[slot];
                                writeTerrainInstanceForEntry(dstBase + (long) slot * INSTANCE_SIZE, blasPool, e);
                                if (slot < minCopySlot) minCopySlot = slot;
                                if (slot > maxCopySlot) maxCopySlot = slot;
                                if (!overflowedRuns) {
                                    if (runCount == 0) {
                                        this.copyRunStart[0] = slot;
                                        this.copyRunEnd[0] = slot;
                                        runCount = 1;
                                    } else if (slot - this.copyRunEnd[runCount - 1] - 1 <= INSTANCE_COPY_MERGE_GAP) {
                                        this.copyRunEnd[runCount - 1] = slot;
                                    } else if (runCount < MAX_INSTANCE_COPY_REGIONS) {
                                        this.copyRunStart[runCount] = slot;
                                        this.copyRunEnd[runCount] = slot;
                                        runCount++;
                                    } else {
                                        overflowedRuns = true;
                                    }
                                }
                            }
                            bits &= bits - 1L;
                        }
                        words[w] = 0L;
                    }
                    this.hasDirtyTerrainSlots[frameIndex] = false;
                    if (overflowedRuns && minCopySlot <= maxCopySlot) {
                        this.copyRunStart[0] = minCopySlot;
                        this.copyRunEnd[0] = maxCopySlot;
                        runCount = 1;
                    }
                }

                if (maxProxies > 0 && proxyCollector != null && this.entityBoxBlasDevAddr != 0L) {
                    float[] mats = proxyCollector.getObbMatrices();
                    for (int p = 0; p < maxProxies && instanceCount < cap; p++) {
                        int off = p * 12;
                        float r00 = mats[off], r01 = mats[off + 1], r02 = mats[off + 2];
                        float r03 = mats[off + 3] + this.camOffsetX;
                        float r10 = mats[off + 4], r11 = mats[off + 5], r12 = mats[off + 6];
                        float r13 = mats[off + 7] + this.camOffsetY;
                        float r20 = mats[off + 8], r21 = mats[off + 9], r22 = mats[off + 10];
                        float r23 = mats[off + 11] + this.camOffsetZ;
                        if (!Float.isFinite(r00) || !Float.isFinite(r01) || !Float.isFinite(r02) || !Float.isFinite(r03)
                                || !Float.isFinite(r10) || !Float.isFinite(r11) || !Float.isFinite(r12) || !Float.isFinite(r13)
                                || !Float.isFinite(r20) || !Float.isFinite(r21) || !Float.isFinite(r22) || !Float.isFinite(r23)) {
                            continue;
                        }
                        int customIndex = proxyCollector.getObbCustomIndex(p);
                        boolean isTranslucent = proxyCollector.isObbTranslucent(p);
                        if (isTranslucent) {
                            nearbyColoredGlass = true;
                            customIndex |= RT_ENTITY_GLASS_BIT;
                            float eMinX = r03 + Math.min(0.0f, r00) + Math.min(0.0f, r01) + Math.min(0.0f, r02);
                            float eMaxX = r03 + Math.max(0.0f, r00) + Math.max(0.0f, r01) + Math.max(0.0f, r02);
                            float eMinY = r13 + Math.min(0.0f, r10) + Math.min(0.0f, r11) + Math.min(0.0f, r12);
                            float eMaxY = r13 + Math.max(0.0f, r10) + Math.max(0.0f, r11) + Math.max(0.0f, r12);
                            float eMinZ = r23 + Math.min(0.0f, r20) + Math.min(0.0f, r21) + Math.min(0.0f, r22);
                            float eMaxZ = r23 + Math.max(0.0f, r20) + Math.max(0.0f, r21) + Math.max(0.0f, r22);
                            float ecx = 0.5f * (eMinX + eMaxX);
                            float ecy = 0.5f * (eMinY + eMaxY);
                            float ecz = 0.5f * (eMinZ + eMaxZ);
                            float ehx = 0.5f * (eMaxX - eMinX);
                            float ehy = 0.5f * (eMaxY - eMinY);
                            float ehz = 0.5f * (eMaxZ - eMinZ);
                            float eR = (float) Math.sqrt(ehx * ehx + ehy * ehy + ehz * ehz) + 0.25f;
                            if (!hasGlassSphere) {
                                sphereCx = ecx;
                                sphereCy = ecy;
                                sphereCz = ecz;
                                sphereR = eR;
                                hasGlassSphere = true;
                            } else {
                                float dx = ecx - sphereCx;
                                float dy = ecy - sphereCy;
                                float dz = ecz - sphereCz;
                                float d = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                                if (d + eR <= sphereR) {
                                    // Existing sphere already encloses entity sphere.
                                } else if (d + sphereR <= eR) {
                                    sphereCx = ecx;
                                    sphereCy = ecy;
                                    sphereCz = ecz;
                                    sphereR = eR;
                                } else {
                                    float newR = 0.5f * (d + sphereR + eR);
                                    float shift = (newR - sphereR) / d;
                                    sphereCx += dx * shift;
                                    sphereCy += dy * shift;
                                    sphereCz += dz * shift;
                                    sphereR = newR + 0.05f;
                                }
                            }
                        } else {
                            opaqueEntities = true;
                        }
                        int instanceMask = isTranslucent
                                ? RtBufferUtil.MASK_COLORED_GLASS
                                : RtBufferUtil.MASK_ENTITY;
                        int sbtOffset = isTranslucent ? 2 : 0;
                        float det = r00 * (r11 * r22 - r12 * r21)
                                - r01 * (r10 * r22 - r12 * r20)
                                + r02 * (r10 * r21 - r11 * r20);
                        if (det < 0.0f) {
                            r03 += r00;
                            r13 += r10;
                            r23 += r20;
                            r00 = -r00;
                            r10 = -r10;
                            r20 = -r20;
                        }
                        // UNIT_CUBE_INDICES has outward CCW winding ((v1-v0)x(v2-v0) points outward).
                        // In Vulkan RT (Spec §40.3.2), flags=0 treats dot(D, (v1-v0)x(v2-v0)) < 0 as
                        // front-facing; setting FRONT_COUNTERCLOCKWISE (= FLIP_FACING_BIT_KHR) inverts
                        // outward CCW faces into backfaces! With det > 0 and flags=0, exterior hits are
                        // front-facing and rays originating inside a convex entity OBB exit backfaces cleanly.
                        writeInstanceAffineRaw(
                                dstBase + (long) instanceCount * INSTANCE_SIZE,
                                r00, r01, r02, r03,
                                r10, r11, r12, r13,
                                r20, r21, r22, r23,
                                customIndex,
                                instanceMask,
                                sbtOffset,
                                0,
                                this.entityBoxBlasDevAddr
                        );
                        instanceCount++;
                    }
                    activeProxyCount = instanceCount - terrainCount;
                    int targetInstances = Math.min(cap, terrainCount + paddedProxyCount);
                    while (instanceCount < targetInstances) {
                        writeActiveDegenerateEntityInstanceRaw(
                                dstBase + (long) instanceCount * INSTANCE_SIZE,
                                this.entityBoxBlasDevAddr);
                        instanceCount++;
                    }
                    if (instanceCount > terrainCount) {
                        int entityEnd = instanceCount - 1;
                        if (runCount > 0 && terrainCount - this.copyRunEnd[runCount - 1] - 1 <= INSTANCE_COPY_MERGE_GAP) {
                            this.copyRunEnd[runCount - 1] = entityEnd;
                        } else {
                            this.copyRunStart[runCount] = terrainCount;
                            this.copyRunEnd[runCount] = entityEnd;
                            runCount++;
                        }
                        if (terrainCount < minCopySlot) minCopySlot = terrainCount;
                        if (entityEnd > maxCopySlot) maxCopySlot = entityEnd;
                    }
                }
            }

            // P2-C: Upload ONLY dirty instance ranges (as little as 64 B on single-block edits, or entity tail only)
            // from HOST_MEM staging buffer to GPU_MEM instance buffer before TLAS build.
            if (instanceCount > 0 && runCount > 0
                    && this.instanceStagingBuffers[frameIndex] != null
                    && this.instanceBuffers[frameIndex] != null) {
                VkBufferCopy.Buffer copyRegions = VkBufferCopy.calloc(runCount, stack);
                for (int r = 0; r < runCount; r++) {
                    long off = (long) this.copyRunStart[r] * INSTANCE_SIZE;
                    long len = (long) (this.copyRunEnd[r] - this.copyRunStart[r] + 1) * INSTANCE_SIZE;
                    copyRegions.get(r)
                            .srcOffset(off)
                            .dstOffset(off)
                            .size(len);
                }
                vkCmdCopyBuffer(
                        cmd,
                        this.instanceStagingBuffers[frameIndex].getId(),
                        this.instanceBuffers[frameIndex].getId(),
                        copyRegions
                );
                long barrierOffset = (long) minCopySlot * INSTANCE_SIZE;
                long barrierBytes = (long) (maxCopySlot - minCopySlot + 1) * INSTANCE_SIZE;
                VkBufferMemoryBarrier2.Buffer instBarrier = VkBufferMemoryBarrier2.calloc(1, stack);
                instBarrier.get(0)
                        .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                        .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                        .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        .dstStageMask(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR)
                        .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR)
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(this.instanceBuffers[frameIndex].getId())
                        .offset(barrierOffset)
                        .size(barrierBytes);
                VkDependencyInfo dep = VkDependencyInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                        .pBufferMemoryBarriers(instBarrier);
                vkCmdPipelineBarrier2KHR(cmd, dep);
            }

            if (!nearbyColoredGlass || !hasGlassSphere) {
                sphereCx = 0.0f;
                sphereCy = 0.0f;
                sphereCz = 0.0f;
                sphereR = 0.0f;
            }
            setColoredGlassSphere(sphereCx, sphereCy, sphereCz, sphereR);

            this.lastInstanceCount = instanceCount;
            this.hasNearbyColoredGlass = nearbyColoredGlass;
            this.hasOpaqueEntities = opaqueEntities;
            if (instanceCount > 0 && !this.loggedFirstNonEmptyTlas) {
                Initializer.LOGGER.info(
                        "[TlasBuilder] First non-empty TLAS built: instances={}, anchor=({}, {}, {}), entityProxies={}",
                        instanceCount, this.anchorX, this.anchorY, this.anchorZ, maxProxies);
                this.loggedFirstNonEmptyTlas = true;
            }

            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR)
                    .flags(0);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);
            geomBuf.get(0).geometry().instances().data()
                    .deviceAddress(this.instanceBuffers[frameIndex].getDeviceAddress());

            VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
            VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
            buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                    .flags(TLAS_BUILD_FLAGS)
                    .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                    .geometryCount(1)
                    .pGeometries(geomBuf);

            IntBuffer maxPrimCount = stack.ints(instanceCount);
            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    maxPrimCount,
                    sizesInfo
            );

            if (this.tlasBuffers[frameIndex] == null
                    || sizesInfo.accelerationStructureSize() > this.tlasBuffers[frameIndex].getBufferSize()) {
                allocateTlasForFrame(frameIndex, Math.max(this.instanceCapacities[frameIndex], Math.max(instanceCount, 1)));
            }
            if (this.tlasHandles[frameIndex] == VK_NULL_HANDLE) {
                return builtAny;
            }

            long terrainLayoutSig = computeTerrainLayoutSignature(
                    this.terrainLayoutGen, refSecX, refSecY, refSecZ, rtRadius, terrainCount);
            // Force MODE_BUILD_KHR whenever active entity proxies grow past builtRawProxyCount[frameIndex]
            // so entities entering previously mask=0 padded tail slots are never pruned/invisible in Turing's TLAS.
            boolean canUpdate = this.builtValid != null
                    && this.builtValid[frameIndex]
                    && instanceCount > 0
                    && this.builtTerrainCount[frameIndex] == terrainCount
                    && this.builtTerrainLayoutSig[frameIndex] == terrainLayoutSig
                    && this.builtInstanceCount[frameIndex] == instanceCount
                    && activeProxyCount <= this.builtRawProxyCount[frameIndex]
                    && this.slotUpdateStreak[frameIndex] < MAX_UPDATE_STREAK;
            long neededScratch = canUpdate ? sizesInfo.updateScratchSize() : sizesInfo.buildScratchSize();

            if (this.scratchBuffers[frameIndex] == null
                    || neededScratch > this.scratchSizes[frameIndex]) {
                growScratchBuffer(frameIndex, Math.max(this.scratchSizes[frameIndex] * 2L, neededScratch));
            }

            long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
            long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffers[frameIndex].getDeviceAddress(), scratchAlign);
            if (scratchAddr - this.scratchBuffers[frameIndex].getDeviceAddress() + neededScratch > this.scratchSizes[frameIndex]) {
                growScratchBuffer(frameIndex, neededScratch + scratchAlign);
                scratchAddr = RtBufferUtil.alignUp(this.scratchBuffers[frameIndex].getDeviceAddress(), scratchAlign);
            }

            if (canUpdate) {
                buildInfo.mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
                        .srcAccelerationStructure(this.tlasHandles[frameIndex])
                        .dstAccelerationStructure(this.tlasHandles[frameIndex]);
            } else {
                buildInfo.mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                        .srcAccelerationStructure(VK_NULL_HANDLE)
                        .dstAccelerationStructure(this.tlasHandles[frameIndex]);
            }
            buildInfo.scratchData().deviceAddress(scratchAddr);

            VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                    .primitiveCount(instanceCount)
                    .primitiveOffset(0)
                    .firstVertex(0)
                    .transformOffset(0);
            PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

            vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
            // AS_BUILD -> COMPUTE/FRAGMENT barrier is deferred to RtAccelerationManager.recordPendingAsReadBarrier()
            // right before RT passes inside Window A so ATMO_LUTS and non-RT Window A passes overlap with TLAS_BUILD.
            this.lastSceneSig = sceneSig;
            this.builtSlotGen[frameIndex] = sceneSig;
            this.slotHasNearbyColoredGlass[frameIndex] = nearbyColoredGlass;
            this.slotHasOpaqueEntities[frameIndex] = opaqueEntities;
            this.slotInstanceCount[frameIndex] = instanceCount;
            this.slotTerrainUploaded[frameIndex] = (instanceCount > 0);
            this.builtTerrainSig[frameIndex] = terrainSig;
            this.builtTerrainLayoutSig[frameIndex] = terrainLayoutSig;
            this.builtTerrainCount[frameIndex] = terrainCount;
            this.builtTerrainHasGlass[frameIndex] = terrainHasGlass;
            this.builtTerrainGlassMinX[frameIndex] = tGlassMinX;
            this.builtTerrainGlassMinY[frameIndex] = tGlassMinY;
            this.builtTerrainGlassMinZ[frameIndex] = tGlassMinZ;
            this.builtTerrainGlassMaxX[frameIndex] = tGlassMaxX;
            this.builtTerrainGlassMaxY[frameIndex] = tGlassMaxY;
            this.builtTerrainGlassMaxZ[frameIndex] = tGlassMaxZ;
            this.slotGlassCenterX[frameIndex] = sphereCx;
            this.slotGlassCenterY[frameIndex] = sphereCy;
            this.slotGlassCenterZ[frameIndex] = sphereCz;
            this.slotGlassRadius[frameIndex] = sphereR;
            this.builtInstanceCount[frameIndex] = instanceCount;
            this.builtRawProxyCount[frameIndex] = activeProxyCount;
            this.builtValid[frameIndex] = (instanceCount > 0);
            this.slotUpdateStreak[frameIndex] = canUpdate ? (this.slotUpdateStreak[frameIndex] + 1) : 0;
            return true;
        }
    }

    public long getCurrentTlasHandle(int frameIndex) {
        if (this.tlasHandles == null || frameIndex < 0 || frameIndex >= this.tlasHandles.length) {
            return VK_NULL_HANDLE;
        }
        return this.tlasHandles[frameIndex];
    }

    public long getCurrentTlasGeneration(int frameIndex) {
        if (this.tlasGeneration == null || frameIndex < 0 || frameIndex >= this.tlasGeneration.length) {
            return 0L;
        }
        return this.tlasGeneration[frameIndex];
    }

    public double getAnchorX() {
        return this.anchorX;
    }

    public double getAnchorY() {
        return this.anchorY;
    }

    public double getAnchorZ() {
        return this.anchorZ;
    }

    public float getCamOffsetX() {
        return this.camOffsetX;
    }

    public float getCamOffsetY() {
        return this.camOffsetY;
    }

    public float getCamOffsetZ() {
        return this.camOffsetZ;
    }

    public int getLastInstanceCount() {
        return this.lastInstanceCount;
    }

    public boolean hasNearbyColoredGlass() {
        return this.hasNearbyColoredGlass;
    }

    public boolean hasOpaqueEntities() {
        return this.hasOpaqueEntities;
    }

    public float getColoredGlassSphereCenterX() {
        return this.coloredGlassCenterX;
    }

    public float getColoredGlassSphereCenterY() {
        return this.coloredGlassCenterY;
    }

    public float getColoredGlassSphereCenterZ() {
        return this.coloredGlassCenterZ;
    }

    public float getColoredGlassSphereRadius() {
        return this.coloredGlassRadius;
    }

    public static float getLastColoredGlassSphereCenterX() {
        return lastGlassCenterX;
    }

    public static float getLastColoredGlassSphereCenterY() {
        return lastGlassCenterY;
    }

    public static float getLastColoredGlassSphereCenterZ() {
        return lastGlassCenterZ;
    }

    public static float getLastColoredGlassSphereRadius() {
        return lastGlassRadius;
    }

    private void setColoredGlassSphere(float cx, float cy, float cz, float r) {
        this.coloredGlassCenterX = cx;
        this.coloredGlassCenterY = cy;
        this.coloredGlassCenterZ = cz;
        this.coloredGlassRadius = r;
        lastGlassCenterX = cx;
        lastGlassCenterY = cy;
        lastGlassCenterZ = cz;
        lastGlassRadius = r;
    }

    public void cleanUp() {
        if (DeviceManager.vkDevice != null) {
            if (this.tlasHandles != null) {
                for (int i = 0; i < this.tlasHandles.length; i++) {
                    if (this.tlasHandles[i] != VK_NULL_HANDLE) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.tlasHandles[i], null);
                        this.tlasHandles[i] = VK_NULL_HANDLE;
                    }
                }
            }
            if (this.entityBoxBlasHandle != VK_NULL_HANDLE) {
                vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, this.entityBoxBlasHandle, null);
                this.entityBoxBlasHandle = VK_NULL_HANDLE;
            }
        }
        if (this.tlasBuffers != null) {
            for (Buffer b : this.tlasBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.tlasBuffers = null;
        }
        if (this.instanceBuffers != null) {
            for (Buffer b : this.instanceBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.instanceBuffers = null;
        }
        if (this.instanceStagingBuffers != null) {
            for (Buffer b : this.instanceStagingBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.instanceStagingBuffers = null;
        }
        if (this.scratchBuffers != null) {
            for (Buffer b : this.scratchBuffers) {
                if (b != null) b.scheduleFree();
            }
            this.scratchBuffers = null;
        }
        if (this.entityBoxBlasBuffer != null) {
            this.entityBoxBlasBuffer.scheduleFree();
            this.entityBoxBlasBuffer = null;
        }
        if (this.entityBoxVertBuffer != null) {
            this.entityBoxVertBuffer.scheduleFree();
            this.entityBoxVertBuffer = null;
        }
        if (this.entityBoxIdxBuffer != null) {
            this.entityBoxIdxBuffer.scheduleFree();
            this.entityBoxIdxBuffer = null;
        }
        this.tlasHandles = null;
        this.tlasDevAddrs = null;
        this.instanceCapacities = null;
        this.tlasGeneration = null;
        this.builtSlotGen = null;
        this.slotHasNearbyColoredGlass = null;
        this.slotHasOpaqueEntities = null;
        this.slotInstanceCount = null;
        this.slotTerrainUploaded = null;
        this.builtTerrainSig = null;
        this.builtTerrainLayoutSig = null;
        this.builtTerrainCount = null;
        this.builtTerrainHasGlass = null;
        this.builtTerrainGlassMinX = null;
        this.builtTerrainGlassMinY = null;
        this.builtTerrainGlassMinZ = null;
        this.builtTerrainGlassMaxX = null;
        this.builtTerrainGlassMaxY = null;
        this.builtTerrainGlassMaxZ = null;
        this.slotGlassCenterX = null;
        this.slotGlassCenterY = null;
        this.slotGlassCenterZ = null;
        this.slotGlassRadius = null;
        this.builtInstanceCount = null;
        this.builtRawProxyCount = null;
        this.builtValid = null;
        this.slotUpdateStreak = null;
        this.dirtyTerrainSlotWords = null;
        this.needsFullTerrainUpload = null;
        this.hasDirtyTerrainSlots = null;
        Arrays.fill(this.entryToTlasSlot, -1);
        this.canonicalTerrainCount = 0;
        this.canonicalValid = false;
        this.lastCanonicalMutSeq = Long.MIN_VALUE;
        this.canonicalTerrainHasGlass = false;
        this.scratchSizes = null;
        this.entityBoxBlasDevAddr = 0L;
        this.entityBoxBuilt = false;
        this.framesNum = 0;
        this.anchorInitialized = false;
        this.snappedSecInitialized = false;
        this.lastInstanceCount = 0;
        this.lastSceneSig = Long.MIN_VALUE;
        this.hasNearbyColoredGlass = false;
        this.hasOpaqueEntities = false;
        setColoredGlassSphere(0.0f, 0.0f, 0.0f, -1.0f);
    }

    private void updateAnchor(double camX, double camY, double camZ) {
        if (!this.anchorInitialized
                || Math.abs(camX - this.anchorX) > ANCHOR_RECENTER_DIST
                || Math.abs(camY - this.anchorY) > ANCHOR_RECENTER_DIST
                || Math.abs(camZ - this.anchorZ) > ANCHOR_RECENTER_DIST) {
            this.anchorX = Math.floor(camX / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorY = Math.floor(camY / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorZ = Math.floor(camZ / ANCHOR_SNAP_BLOCKS) * ANCHOR_SNAP_BLOCKS;
            this.anchorInitialized = true;
        }
        this.camOffsetX = (float) (camX - this.anchorX);
        this.camOffsetY = (float) (camY - this.anchorY);
        this.camOffsetZ = (float) (camZ - this.anchorZ);
    }

    private void allocateTlasForFrame(int frameIndex, int capacity) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
            geomBuf.get(0)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                    .geometryType(VK_GEOMETRY_TYPE_INSTANCES_KHR);
            geomBuf.get(0).geometry().instances()
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR)
                    .arrayOfPointers(false);

            VkAccelerationStructureBuildGeometryInfoKHR buildInfo =
                    VkAccelerationStructureBuildGeometryInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                            .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                            .flags(TLAS_BUILD_FLAGS)
                            .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                            .geometryCount(1)
                            .pGeometries(geomBuf);

            VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
            vkGetAccelerationStructureBuildSizesKHR(
                    DeviceManager.vkDevice,
                    VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                    buildInfo,
                    stack.ints(Math.max(1, capacity)),
                    sizesInfo
            );

            long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
            // PA-01: MemoryManager.initFrame() runs freeBuffers() BEFORE doFrameOps(), so retiring the
            // backing VkBuffer via scheduleFree() would destroy it before the TLAS that lives in it.
            // Retire both in ONE ordered frame op: destroy the AS first, then free the buffer through
            // MemoryManager.freeBuffer() (same VMA destroy + device-memory accounting as scheduleFree()).
            long oldTlasHandle = this.tlasHandles[frameIndex];
            Buffer oldTlasBuf = this.tlasBuffers[frameIndex];
            if (oldTlasHandle != VK_NULL_HANDLE || oldTlasBuf != null) {
                long oldBufId = oldTlasBuf != null ? oldTlasBuf.getId() : VK_NULL_HANDLE;
                long oldBufAlloc = oldTlasBuf != null ? oldTlasBuf.getAllocation() : VK_NULL_HANDLE;
                MemoryManager.getInstance().addFrameOp(() -> {
                    if (oldTlasHandle != VK_NULL_HANDLE && DeviceManager.vkDevice != null) {
                        vkDestroyAccelerationStructureKHR(DeviceManager.vkDevice, oldTlasHandle, null);
                    }
                    MemoryManager.freeBuffer(oldBufId, oldBufAlloc);
                });
                this.tlasHandles[frameIndex] = VK_NULL_HANDLE;
                this.tlasBuffers[frameIndex] = null;
            }

            Buffer buf = RtBufferUtil.createRtBuffer(
                    "Hybrid RtTlas_" + frameIndex,
                    asSize,
                    AS_STORAGE_USAGE,
                    MemoryTypes.GPU_MEM,
                    false
            );
            VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                    .buffer(buf.getId())
                    .offset(0L)
                    .size(asSize)
                    .type(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
            LongBuffer pAs = stack.mallocLong(1);
            int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
            if (res != VK_SUCCESS) {
                Initializer.LOGGER.warn("[TlasBuilder] Failed to create TLAS for frame {}: {}", frameIndex, res);
                buf.scheduleFree();
                this.tlasBuffers[frameIndex] = null;
                this.tlasHandles[frameIndex] = VK_NULL_HANDLE;
                this.tlasDevAddrs[frameIndex] = 0L;
                return;
            }
            this.tlasBuffers[frameIndex] = buf;
            this.tlasHandles[frameIndex] = pAs.get(0);
            this.tlasDevAddrs[frameIndex] = RtBufferUtil.getAsDeviceAddress(this.tlasHandles[frameIndex]);
            this.tlasGeneration[frameIndex]++;
            if (this.builtSlotGen != null) {
                this.builtSlotGen[frameIndex] = Long.MIN_VALUE;
            }
            if (this.builtTerrainSig != null) {
                this.builtTerrainSig[frameIndex] = Long.MIN_VALUE;
            }
            if (this.builtTerrainLayoutSig != null) {
                this.builtTerrainLayoutSig[frameIndex] = Long.MIN_VALUE;
            }
            if (this.builtTerrainCount != null) {
                this.builtTerrainCount[frameIndex] = 0;
            }
            if (this.builtTerrainHasGlass != null) {
                this.builtTerrainHasGlass[frameIndex] = false;
            }
            if (this.builtInstanceCount != null) {
                this.builtInstanceCount[frameIndex] = 0;
            }
            if (this.builtRawProxyCount != null) {
                this.builtRawProxyCount[frameIndex] = 0;
            }
            if (this.builtValid != null) {
                this.builtValid[frameIndex] = false;
            }
            if (this.slotUpdateStreak != null) {
                this.slotUpdateStreak[frameIndex] = 0;
            }
        }
    }

    private void growInstanceBuffer(int frameIndex, int neededCapacity) {
        int newCap = Math.max(INITIAL_INSTANCE_CAPACITY, this.instanceCapacities[frameIndex]);
        while (newCap < neededCapacity) {
            newCap *= 2;
        }
        if (this.instanceStagingBuffers[frameIndex] != null) {
            this.instanceStagingBuffers[frameIndex].scheduleFree();
        }
        if (this.instanceBuffers[frameIndex] != null) {
            this.instanceBuffers[frameIndex].scheduleFree();
        }
        long instBytes = (long) newCap * INSTANCE_SIZE;
        this.instanceStagingBuffers[frameIndex] = RtBufferUtil.createRtBuffer(
                "Hybrid RtInstancesStaging_" + frameIndex,
                instBytes,
                STAGING_INSTANCE_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.instanceBuffers[frameIndex] = RtBufferUtil.createRtBuffer(
                "Hybrid RtInstances_" + frameIndex,
                instBytes,
                GPU_INSTANCE_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );
        this.instanceCapacities[frameIndex] = newCap;
        if (this.builtSlotGen != null) {
            this.builtSlotGen[frameIndex] = Long.MIN_VALUE;
        }
        if (this.slotTerrainUploaded != null) {
            this.slotTerrainUploaded[frameIndex] = false;
        }
        if (this.needsFullTerrainUpload != null) {
            this.needsFullTerrainUpload[frameIndex] = true;
        }
        if (this.hasDirtyTerrainSlots != null) {
            this.hasDirtyTerrainSlots[frameIndex] = true;
        }
        if (this.dirtyTerrainSlotWords != null && this.dirtyTerrainSlotWords[frameIndex] != null) {
            Arrays.fill(this.dirtyTerrainSlotWords[frameIndex], 0L);
        }
        if (this.builtTerrainSig != null) {
            this.builtTerrainSig[frameIndex] = Long.MIN_VALUE;
        }
        if (this.builtTerrainLayoutSig != null) {
            this.builtTerrainLayoutSig[frameIndex] = Long.MIN_VALUE;
        }
        if (this.builtTerrainCount != null) {
            this.builtTerrainCount[frameIndex] = 0;
        }
        if (this.builtTerrainHasGlass != null) {
            this.builtTerrainHasGlass[frameIndex] = false;
        }
        if (this.builtInstanceCount != null) {
            this.builtInstanceCount[frameIndex] = 0;
        }
        if (this.builtRawProxyCount != null) {
            this.builtRawProxyCount[frameIndex] = 0;
        }
        if (this.builtValid != null) {
            this.builtValid[frameIndex] = false;
        }
        if (this.slotUpdateStreak != null) {
            this.slotUpdateStreak[frameIndex] = 0;
        }
    }

    private void growScratchBuffer(int frameIndex, long minSize) {
        long aligned = RtBufferUtil.alignUp(minSize, Math.max(256L, DeviceManager.rtCapabilities.minScratchOffsetAlignment()));
        if (this.scratchBuffers[frameIndex] != null) {
            this.scratchBuffers[frameIndex].scheduleFree();
        }
        this.scratchBuffers[frameIndex] = RtBufferUtil.createRtBuffer(
                "Hybrid RtTlasScratch_" + frameIndex,
                aligned,
                SCRATCH_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );
        this.scratchSizes[frameIndex] = aligned;
    }

    private void createUnitCubeBuffers() {
        long vertBytes = (long) UNIT_CUBE_VERTS.length * Float.BYTES;
        long idxBytes = (long) UNIT_CUBE_INDICES.length * Short.BYTES;
        this.entityBoxVertBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeVB",
                vertBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        this.entityBoxIdxBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeIB",
                idxBytes,
                INPUT_USAGE,
                MemoryTypes.HOST_MEM,
                false
        );
        long vPtr = this.entityBoxVertBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_VERTS.length; i++) {
            MemoryUtil.memPutFloat(vPtr + (long) i * Float.BYTES, UNIT_CUBE_VERTS[i]);
        }
        long iPtr = this.entityBoxIdxBuffer.getDataPtr();
        for (int i = 0; i < UNIT_CUBE_INDICES.length; i++) {
            MemoryUtil.memPutShort(iPtr + (long) i * Short.BYTES, UNIT_CUBE_INDICES[i]);
        }
    }

    private void buildUnitCubeBlas(VkCommandBuffer cmd, int frameIndex, MemoryStack stack) {
        if (this.entityBoxVertBuffer == null || this.entityBoxIdxBuffer == null) {
            return;
        }
        VkAccelerationStructureGeometryKHR.Buffer geomBuf = VkAccelerationStructureGeometryKHR.calloc(1, stack);
        VkAccelerationStructureGeometryKHR geom = geomBuf.get(0);
        geom.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR)
                .geometryType(VK_GEOMETRY_TYPE_TRIANGLES_KHR)
                .flags(VK_GEOMETRY_OPAQUE_BIT_KHR);
        geom.geometry().triangles()
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR)
                .vertexFormat(VK_FORMAT_R32G32B32_SFLOAT)
                .vertexStride(12L)
                .maxVertex(7)
                .indexType(VK_INDEX_TYPE_UINT16);
        geom.geometry().triangles().vertexData().deviceAddress(this.entityBoxVertBuffer.getDeviceAddress());
        geom.geometry().triangles().indexData().deviceAddress(this.entityBoxIdxBuffer.getDeviceAddress());
        geom.geometry().triangles().transformData().deviceAddress(0L);

        int unitBlasFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (HybridConfig.useRtPositionFetch()) {
            unitBlasFlags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
        }
        VkAccelerationStructureBuildGeometryInfoKHR.Buffer buildInfoBuf =
                VkAccelerationStructureBuildGeometryInfoKHR.calloc(1, stack);
        VkAccelerationStructureBuildGeometryInfoKHR buildInfo = buildInfoBuf.get(0);
        buildInfo.sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
                .flags(unitBlasFlags)
                .mode(VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR)
                .geometryCount(1)
                .pGeometries(geomBuf);

        VkAccelerationStructureBuildSizesInfoKHR sizesInfo = VkAccelerationStructureBuildSizesInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(
                DeviceManager.vkDevice,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                buildInfo,
                stack.ints(12),
                sizesInfo
        );

        long asSize = RtBufferUtil.alignUp(Math.max(256L, sizesInfo.accelerationStructureSize()), 256L);
        this.entityBoxBlasBuffer = RtBufferUtil.createRtBuffer(
                "Hybrid RtUnitCubeBLAS",
                asSize,
                AS_STORAGE_USAGE,
                MemoryTypes.GPU_MEM,
                false
        );

        VkAccelerationStructureCreateInfoKHR createInfo = VkAccelerationStructureCreateInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR)
                .buffer(this.entityBoxBlasBuffer.getId())
                .offset(0L)
                .size(asSize)
                .type(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
        LongBuffer pAs = stack.mallocLong(1);
        int res = vkCreateAccelerationStructureKHR(DeviceManager.vkDevice, createInfo, null, pAs);
        if (res != VK_SUCCESS) {
            Initializer.LOGGER.warn("[TlasBuilder] Failed to create unit-cube BLAS: {}", res);
            return;
        }
        this.entityBoxBlasHandle = pAs.get(0);
        this.entityBoxBlasDevAddr = RtBufferUtil.getAsDeviceAddress(this.entityBoxBlasHandle);

        long scratchAlign = Math.max(1L, DeviceManager.rtCapabilities.minScratchOffsetAlignment());
        if (this.scratchBuffers[frameIndex] == null
                || sizesInfo.buildScratchSize() + scratchAlign > this.scratchSizes[frameIndex]) {
            growScratchBuffer(frameIndex, sizesInfo.buildScratchSize() + scratchAlign);
        }
        long scratchAddr = RtBufferUtil.alignUp(this.scratchBuffers[frameIndex].getDeviceAddress(), scratchAlign);

        buildInfo.dstAccelerationStructure(this.entityBoxBlasHandle);
        buildInfo.scratchData().deviceAddress(scratchAddr);

        VkAccelerationStructureBuildRangeInfoKHR rangeInfo = VkAccelerationStructureBuildRangeInfoKHR.calloc(stack)
                .primitiveCount(12)
                .primitiveOffset(0)
                .firstVertex(0)
                .transformOffset(0);
        PointerBuffer ppRangeInfo = stack.pointers(rangeInfo.address());

        vkCmdBuildAccelerationStructuresKHR(cmd, buildInfoBuf, ppRangeInfo);
        RtBufferUtil.barrierAsBuildToCompaction(stack, cmd);
        this.entityBoxBuilt = true;
    }

    private void syncCanonicalTerrain(
            SectionBlasPool blasPool,
            int refSecX,
            int refSecY,
            int refSecZ,
            int rtRadius,
            int radiusChunksSq
    ) {
        long axBits = Double.doubleToRawLongBits(this.anchorX);
        long ayBits = Double.doubleToRawLongBits(this.anchorY);
        long azBits = Double.doubleToRawLongBits(this.anchorZ);
        long poolMutSeq = blasPool.getMutationSequence();

        boolean fullRebuild = !this.canonicalValid
                || axBits != this.canonicalAnchorBitsX
                || ayBits != this.canonicalAnchorBitsY
                || azBits != this.canonicalAnchorBitsZ
                || refSecX != this.canonicalRefSecX
                || refSecY != this.canonicalRefSecY
                || refSecZ != this.canonicalRefSecZ
                || rtRadius != this.canonicalRadius
                || this.lastCanonicalMutSeq == Long.MIN_VALUE
                || poolMutSeq < this.lastCanonicalMutSeq
                || (poolMutSeq - this.lastCanonicalMutSeq) > SectionBlasPool.MUTATION_LOG_CAPACITY;

        if (fullRebuild) {
            Arrays.fill(this.entryToTlasSlot, -1);
            this.canonicalTerrainCount = 0;
            this.terrainLayoutGen++;
            this.canonicalAnchorBitsX = axBits;
            this.canonicalAnchorBitsY = ayBits;
            this.canonicalAnchorBitsZ = azBits;
            this.canonicalRefSecX = refSecX;
            this.canonicalRefSecY = refSecY;
            this.canonicalRefSecZ = refSecZ;
            this.canonicalRadius = rtRadius;
            this.canonicalValid = true;
            this.lastCanonicalMutSeq = poolMutSeq;

            int maxTerrain = blasPool.getActiveEntryCount();
            for (int i = 0; i < maxTerrain && this.canonicalTerrainCount < SectionBlasPool.MAX_ENTRIES; i++) {
                int e = blasPool.getActiveEntryIndex(i);
                if (!isTerrainEntryVisible(blasPool, e, refSecX, refSecZ, radiusChunksSq)) {
                    continue;
                }
                int slot = this.canonicalTerrainCount++;
                this.tlasSlotToEntry[slot] = e;
                this.entryToTlasSlot[e] = slot;
            }
            recomputeCanonicalGlassBounds(blasPool, refSecX, refSecY, refSecZ);
            if (this.needsFullTerrainUpload != null) {
                Arrays.fill(this.needsFullTerrainUpload, true);
            }
            if (this.hasDirtyTerrainSlots != null) {
                Arrays.fill(this.hasDirtyTerrainSlots, true);
            }
            if (this.dirtyTerrainSlotWords != null) {
                for (long[] words : this.dirtyTerrainSlotWords) {
                    Arrays.fill(words, 0L);
                }
            }
            return;
        }

        if (poolMutSeq == this.lastCanonicalMutSeq) {
            return;
        }

        boolean glassTouched = false;
        boolean layoutChanged = false;
        for (long seq = this.lastCanonicalMutSeq; seq < poolMutSeq; seq++) {
            int e = blasPool.getMutatedEntry(seq);
            if (e < 0 || e >= SectionBlasPool.MAX_ENTRIES) {
                continue;
            }
            int curSlot = this.entryToTlasSlot[e];
            boolean wantInTlas = isTerrainEntryVisible(blasPool, e, refSecX, refSecZ, radiusChunksSq);
            if (wantInTlas) {
                if (curSlot >= 0) {
                    // In-place BLAS address/compaction update: slot layout & active flags unchanged -> MODE_UPDATE_KHR legal!
                    markTerrainSlotDirtyAllFrames(curSlot);
                } else if (this.canonicalTerrainCount < SectionBlasPool.MAX_ENTRIES) {
                    int slot = this.canonicalTerrainCount++;
                    this.tlasSlotToEntry[slot] = e;
                    this.entryToTlasSlot[e] = slot;
                    markTerrainSlotDirtyAllFrames(slot);
                    layoutChanged = true;
                }
                if (blasPool.getEntryLayer(e) == SectionBlasPool.LAYER_COLORED_GLASS) {
                    glassTouched = true;
                }
            } else if (curSlot >= 0) {
                int lastSlot = --this.canonicalTerrainCount;
                this.entryToTlasSlot[e] = -1;
                if (curSlot < lastSlot) {
                    int movedEntry = this.tlasSlotToEntry[lastSlot];
                    this.tlasSlotToEntry[curSlot] = movedEntry;
                    this.entryToTlasSlot[movedEntry] = curSlot;
                    markTerrainSlotDirtyAllFrames(curSlot);
                }
                layoutChanged = true;
                if (this.canonicalTerrainHasGlass) {
                    glassTouched = true;
                }
            }
        }
        if (layoutChanged) {
            this.terrainLayoutGen++;
        }
        this.lastCanonicalMutSeq = poolMutSeq;
        if (glassTouched) {
            recomputeCanonicalGlassBounds(blasPool, refSecX, refSecY, refSecZ);
        }
    }

    private static boolean isTerrainEntryVisible(
            SectionBlasPool blasPool,
            int e,
            int refSecX,
            int refSecZ,
            int radiusChunksSq
    ) {
        if (!blasPool.isEntryReady(e) || blasPool.getEntryAsDevAddr(e) == 0L) {
            return false;
        }
        int dSecX = blasPool.getEntrySecX(e) - refSecX;
        int dSecZ = blasPool.getEntrySecZ(e) - refSecZ;
        return dSecX * dSecX + dSecZ * dSecZ <= radiusChunksSq;
    }

    private void recomputeCanonicalGlassBounds(SectionBlasPool blasPool, int refSecX, int refSecY, int refSecZ) {
        final float glassBoundsMargin = 0.15f;
        int glassCount = 0;
        float minX = Float.POSITIVE_INFINITY, minY = Float.POSITIVE_INFINITY, minZ = Float.POSITIVE_INFINITY;
        float maxX = Float.NEGATIVE_INFINITY, maxY = Float.NEGATIVE_INFINITY, maxZ = Float.NEGATIVE_INFINITY;
        float sumX = 0.0f, sumY = 0.0f, sumZ = 0.0f;
        float singleHx = 0.0f, singleHy = 0.0f, singleHz = 0.0f;
        float maxHalfDiag = 0.0f;
        for (int slot = 0; slot < this.canonicalTerrainCount; slot++) {
            int e = this.tlasSlotToEntry[slot];
            if (blasPool.getEntryLayer(e) != SectionBlasPool.LAYER_COLORED_GLASS) {
                continue;
            }
            int secX = blasPool.getEntrySecX(e);
            int secY = blasPool.getEntrySecY(e);
            int secZ = blasPool.getEntrySecZ(e);
            if (Math.abs(secX - refSecX) <= COLORED_GLASS_NEARBY_CHUNKS
                    && Math.abs(secY - refSecY) <= COLORED_GLASS_NEARBY_CHUNKS
                    && Math.abs(secZ - refSecZ) <= COLORED_GLASS_NEARBY_CHUNKS) {
                long packedAabb = blasPool.getEntryLocalAabb(e);
                float baseX = (float) (secX * 16.0 - this.anchorX);
                float baseY = (float) (secY * 16.0 - this.anchorY);
                float baseZ = (float) (secZ * 16.0 - this.anchorZ);
                float sMinX = baseX + ColoredGlassBlasBuffer.unpackLocalMinX(packedAabb);
                float sMinY = baseY + ColoredGlassBlasBuffer.unpackLocalMinY(packedAabb);
                float sMinZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMinZ(packedAabb);
                float sMaxX = baseX + ColoredGlassBlasBuffer.unpackLocalMaxX(packedAabb);
                float sMaxY = baseY + ColoredGlassBlasBuffer.unpackLocalMaxY(packedAabb);
                float sMaxZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMaxZ(packedAabb);
                float cx = 0.5f * (sMinX + sMaxX);
                float cy = 0.5f * (sMinY + sMaxY);
                float cz = 0.5f * (sMinZ + sMaxZ);
                float hx = 0.5f * (sMaxX - sMinX);
                float hy = 0.5f * (sMaxY - sMinY);
                float hz = 0.5f * (sMaxZ - sMinZ);
                float halfDiag = (float) Math.sqrt(hx * hx + hy * hy + hz * hz);
                if (halfDiag > maxHalfDiag) {
                    maxHalfDiag = halfDiag;
                }
                if (glassCount == 0) {
                    singleHx = hx;
                    singleHy = hy;
                    singleHz = hz;
                    for (int k = 0; k < 6; k++) {
                        this.glassExtX[k] = cx;
                        this.glassExtY[k] = cy;
                        this.glassExtZ[k] = cz;
                    }
                } else {
                    if (cx < this.glassExtX[0]) { this.glassExtX[0] = cx; this.glassExtY[0] = cy; this.glassExtZ[0] = cz; }
                    if (cx > this.glassExtX[1]) { this.glassExtX[1] = cx; this.glassExtY[1] = cy; this.glassExtZ[1] = cz; }
                    if (cy < this.glassExtY[2]) { this.glassExtX[2] = cx; this.glassExtY[2] = cy; this.glassExtZ[2] = cz; }
                    if (cy > this.glassExtY[3]) { this.glassExtX[3] = cx; this.glassExtY[3] = cy; this.glassExtZ[3] = cz; }
                    if (cz < this.glassExtZ[4]) { this.glassExtX[4] = cx; this.glassExtY[4] = cy; this.glassExtZ[4] = cz; }
                    if (cz > this.glassExtZ[5]) { this.glassExtX[5] = cx; this.glassExtY[5] = cy; this.glassExtZ[5] = cz; }
                }
                sumX += cx;
                sumY += cy;
                sumZ += cz;
                glassCount++;
                minX = Math.min(minX, sMinX);
                minY = Math.min(minY, sMinY);
                minZ = Math.min(minZ, sMinZ);
                maxX = Math.max(maxX, sMaxX);
                maxY = Math.max(maxY, sMaxY);
                maxZ = Math.max(maxZ, sMaxZ);
            }
        }
        this.canonicalTerrainHasGlass = (glassCount > 0);
        this.canonicalGlassMinX = minX;
        this.canonicalGlassMinY = minY;
        this.canonicalGlassMinZ = minZ;
        this.canonicalGlassMaxX = maxX;
        this.canonicalGlassMaxY = maxY;
        this.canonicalGlassMaxZ = maxZ;

        if (glassCount == 0) {
            this.canonicalGlassSphereCx = 0.0f;
            this.canonicalGlassSphereCy = 0.0f;
            this.canonicalGlassSphereCz = 0.0f;
            this.canonicalGlassSphereR = 0.0f;
            return;
        }
        if (glassCount == 1) {
            this.canonicalGlassSphereCx = sumX;
            this.canonicalGlassSphereCy = sumY;
            this.canonicalGlassSphereCz = sumZ;
            this.canonicalGlassSphereR = (float) Math.sqrt(singleHx * singleHx + singleHy * singleHy + singleHz * singleHz) + glassBoundsMargin;
            return;
        }

        // Ritter Step 1: farthest pair among the 6 extremal exact glass AABB centers.
        int bestA = 0, bestB = 1;
        float bestDist2 = -1.0f;
        for (int i = 0; i < 6; i++) {
            for (int j = i + 1; j < 6; j++) {
                float dx = this.glassExtX[i] - this.glassExtX[j];
                float dy = this.glassExtY[i] - this.glassExtY[j];
                float dz = this.glassExtZ[i] - this.glassExtZ[j];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > bestDist2) {
                    bestDist2 = d2;
                    bestA = i;
                    bestB = j;
                }
            }
        }
        float rcx = 0.5f * (this.glassExtX[bestA] + this.glassExtX[bestB]);
        float rcy = 0.5f * (this.glassExtY[bestA] + this.glassExtY[bestB]);
        float rcz = 0.5f * (this.glassExtZ[bestA] + this.glassExtZ[bestB]);
        float rr = 0.5f * (float) Math.sqrt(Math.max(bestDist2, 0.0f)) + maxHalfDiag;

        // Ritter Step 2: expand minimally around every actual glass section's farthest tight AABB corner.
        for (int slot = 0; slot < this.canonicalTerrainCount; slot++) {
            int e = this.tlasSlotToEntry[slot];
            if (blasPool.getEntryLayer(e) != SectionBlasPool.LAYER_COLORED_GLASS) {
                continue;
            }
            int secX = blasPool.getEntrySecX(e);
            int secY = blasPool.getEntrySecY(e);
            int secZ = blasPool.getEntrySecZ(e);
            if (Math.abs(secX - refSecX) > COLORED_GLASS_NEARBY_CHUNKS
                    || Math.abs(secY - refSecY) > COLORED_GLASS_NEARBY_CHUNKS
                    || Math.abs(secZ - refSecZ) > COLORED_GLASS_NEARBY_CHUNKS) {
                continue;
            }
            long packedAabb = blasPool.getEntryLocalAabb(e);
            float baseX = (float) (secX * 16.0 - this.anchorX);
            float baseY = (float) (secY * 16.0 - this.anchorY);
            float baseZ = (float) (secZ * 16.0 - this.anchorZ);
            float sMinX = baseX + ColoredGlassBlasBuffer.unpackLocalMinX(packedAabb);
            float sMinY = baseY + ColoredGlassBlasBuffer.unpackLocalMinY(packedAabb);
            float sMinZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMinZ(packedAabb);
            float sMaxX = baseX + ColoredGlassBlasBuffer.unpackLocalMaxX(packedAabb);
            float sMaxY = baseY + ColoredGlassBlasBuffer.unpackLocalMaxY(packedAabb);
            float sMaxZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMaxZ(packedAabb);
            float bx = 0.5f * (sMinX + sMaxX);
            float by = 0.5f * (sMinY + sMaxY);
            float bz = 0.5f * (sMinZ + sMaxZ);
            float hx = 0.5f * (sMaxX - sMinX);
            float hy = 0.5f * (sMaxY - sMinY);
            float hz = 0.5f * (sMaxZ - sMinZ);
            float fx = bx + (bx >= rcx ? hx : -hx);
            float fy = by + (by >= rcy ? hy : -hy);
            float fz = bz + (bz >= rcz ? hz : -hz);
            float dx = fx - rcx;
            float dy = fy - rcy;
            float dz = fz - rcz;
            float d = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (d > rr) {
                float newR = 0.5f * (rr + d);
                float shift = (d - newR) / d;
                rcx += dx * shift;
                rcy += dy * shift;
                rcz += dz * shift;
                rr = newR;
            }
        }

        // Exact verification pass: compare Ritter, centroid, and AABB midpoint against all 8 tight AABB corners
        // of every nearby glass section and pick the tightest guaranteed-enclosing sphere.
        float invN = 1.0f / glassCount;
        float mcx = sumX * invN, mcy = sumY * invN, mcz = sumZ * invN;
        float acx = 0.5f * (minX + maxX), acy = 0.5f * (minY + maxY), acz = 0.5f * (minZ + maxZ);
        float maxR2Ritter = 0.0f, maxR2Mean = 0.0f, maxR2Aabb = 0.0f;
        for (int slot = 0; slot < this.canonicalTerrainCount; slot++) {
            int e = this.tlasSlotToEntry[slot];
            if (blasPool.getEntryLayer(e) != SectionBlasPool.LAYER_COLORED_GLASS) {
                continue;
            }
            int secX = blasPool.getEntrySecX(e);
            int secY = blasPool.getEntrySecY(e);
            int secZ = blasPool.getEntrySecZ(e);
            if (Math.abs(secX - refSecX) > COLORED_GLASS_NEARBY_CHUNKS
                    || Math.abs(secY - refSecY) > COLORED_GLASS_NEARBY_CHUNKS
                    || Math.abs(secZ - refSecZ) > COLORED_GLASS_NEARBY_CHUNKS) {
                continue;
            }
            long packedAabb = blasPool.getEntryLocalAabb(e);
            float baseX = (float) (secX * 16.0 - this.anchorX);
            float baseY = (float) (secY * 16.0 - this.anchorY);
            float baseZ = (float) (secZ * 16.0 - this.anchorZ);
            float sMinX = baseX + ColoredGlassBlasBuffer.unpackLocalMinX(packedAabb);
            float sMinY = baseY + ColoredGlassBlasBuffer.unpackLocalMinY(packedAabb);
            float sMinZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMinZ(packedAabb);
            float sMaxX = baseX + ColoredGlassBlasBuffer.unpackLocalMaxX(packedAabb);
            float sMaxY = baseY + ColoredGlassBlasBuffer.unpackLocalMaxY(packedAabb);
            float sMaxZ = baseZ + ColoredGlassBlasBuffer.unpackLocalMaxZ(packedAabb);
            float bx = 0.5f * (sMinX + sMaxX);
            float by = 0.5f * (sMinY + sMaxY);
            float bz = 0.5f * (sMinZ + sMaxZ);
            float hx = 0.5f * (sMaxX - sMinX);
            float hy = 0.5f * (sMaxY - sMinY);
            float hz = 0.5f * (sMaxZ - sMinZ);

            float drx = Math.abs(bx - rcx) + hx;
            float dry = Math.abs(by - rcy) + hy;
            float drz = Math.abs(bz - rcz) + hz;
            maxR2Ritter = Math.max(maxR2Ritter, drx * drx + dry * dry + drz * drz);

            float dmx = Math.abs(bx - mcx) + hx;
            float dmy = Math.abs(by - mcy) + hy;
            float dmz = Math.abs(bz - mcz) + hz;
            maxR2Mean = Math.max(maxR2Mean, dmx * dmx + dmy * dmy + dmz * dmz);

            float dax = Math.abs(bx - acx) + hx;
            float day = Math.abs(by - acy) + hy;
            float daz = Math.abs(bz - acz) + hz;
            maxR2Aabb = Math.max(maxR2Aabb, dax * dax + day * day + daz * daz);
        }

        if (maxR2Mean <= maxR2Ritter && maxR2Mean <= maxR2Aabb) {
            this.canonicalGlassSphereCx = mcx;
            this.canonicalGlassSphereCy = mcy;
            this.canonicalGlassSphereCz = mcz;
            this.canonicalGlassSphereR = (float) Math.sqrt(maxR2Mean) + glassBoundsMargin;
        } else if (maxR2Ritter <= maxR2Aabb) {
            this.canonicalGlassSphereCx = rcx;
            this.canonicalGlassSphereCy = rcy;
            this.canonicalGlassSphereCz = rcz;
            this.canonicalGlassSphereR = (float) Math.sqrt(maxR2Ritter) + glassBoundsMargin;
        } else {
            this.canonicalGlassSphereCx = acx;
            this.canonicalGlassSphereCy = acy;
            this.canonicalGlassSphereCz = acz;
            this.canonicalGlassSphereR = (float) Math.sqrt(maxR2Aabb) + glassBoundsMargin;
        }
    }

    private void markTerrainSlotDirtyAllFrames(int slot) {
        if (this.dirtyTerrainSlotWords == null || slot < 0 || slot >= SectionBlasPool.MAX_ENTRIES) {
            return;
        }
        int wordIdx = slot >>> 6;
        long bit = 1L << (slot & 63);
        for (int f = 0; f < this.dirtyTerrainSlotWords.length; f++) {
            this.hasDirtyTerrainSlots[f] = true;
            if (!this.needsFullTerrainUpload[f]) {
                this.dirtyTerrainSlotWords[f][wordIdx] |= bit;
            }
        }
    }

    private void writeTerrainInstanceForEntry(long dstAddr, SectionBlasPool blasPool, int e) {
        long blasAddr = blasPool.getEntryAsDevAddr(e);
        int layer = blasPool.getEntryLayer(e);
        int secX = blasPool.getEntrySecX(e);
        int secY = blasPool.getEntrySecY(e);
        int secZ = blasPool.getEntrySecZ(e);
        int mask = switch (layer) {
            case SectionBlasPool.LAYER_CUTOUT -> RtBufferUtil.MASK_LEAVES;
            case SectionBlasPool.LAYER_COLORED_GLASS -> RtBufferUtil.MASK_COLORED_GLASS;
            case SectionBlasPool.LAYER_WATER -> MASK_WATER;
            default -> RtBufferUtil.MASK_SOLID;
        };
        int layerTag = switch (layer) {
            case SectionBlasPool.LAYER_CUTOUT -> 1;
            case SectionBlasPool.LAYER_COLORED_GLASS -> 2;
            case SectionBlasPool.LAYER_WATER -> 3;
            default -> 0;
        };
        int rawSlot = blasPool.getEntrySlot(e);
        int customIndex = (rawSlot >= 0 && rawSlot < SectionVertexMetaBuffer.MAX_SLOTS)
                ? ((rawSlot & TERRAIN_SLOT_MASK) | (layerTag << TERRAIN_LAYER_SHIFT))
                : RtBufferUtil.INVALID_TERRAIN_CUSTOM_INDEX;
        // Keep CULL_DISABLE on ALL terrain layers (including LAYER_SOLID):
        //   - Single-sided underground ceilings/walls (only 1 meshed face) never leak sky/sun rays.
        //   - Depth-reconstructed surface origins within ~5 mm of a 1-block wall (cave_leak) that
        //     start slightly past the front face are still blocked by the back face (0% leak).
        // Entity OBBs (writeInstanceAffineRaw above) keep flags=0 (outward-CCW front-facing) so
        // rays originating inside convex entity boxes exit backfaces cleanly.
        int instFlags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;

        if (blasPool.isEntryFarCluster(e)) {
            // 2x2x2 Far BLAS bakes SNORM_POSITION_SCALE + (ox*16 + 4.0) into per-geometry transformData.
            float tx = (float) (secX * 16.0 - this.anchorX);
            float ty = (float) (secY * 16.0 - this.anchorY);
            float tz = (float) (secZ * 16.0 - this.anchorZ);
            writeInstanceRaw(dstAddr, 1.0f, 1.0f, 1.0f, tx, ty, tz, customIndex, mask, layerTag, instFlags, blasAddr);
        } else {
            float tx = (float) (secX * 16.0 - this.anchorX) + RtBufferUtil.SECTION_POS_OFFSET;
            float ty = (float) (secY * 16.0 - this.anchorY) + RtBufferUtil.SECTION_POS_OFFSET;
            float tz = (float) (secZ * 16.0 - this.anchorZ) + RtBufferUtil.SECTION_POS_OFFSET;
            writeInstanceRaw(
                    dstAddr,
                    RtBufferUtil.SNORM_POSITION_SCALE,
                    RtBufferUtil.SNORM_POSITION_SCALE,
                    RtBufferUtil.SNORM_POSITION_SCALE,
                    tx, ty, tz,
                    customIndex,
                    mask,
                    layerTag,
                    instFlags,
                    blasAddr
            );
        }
    }

    private static void writeInstanceRaw(
            long addr,
            float sx, float sy, float sz,
            float tx, float ty, float tz,
            int customIndex,
            int mask,
            int sbtOffset,
            int flags,
            long blasDevAddr
    ) {
        long tPtr = addr + VkAccelerationStructureInstanceKHR.TRANSFORM;
        MemoryUtil.memPutFloat(tPtr + 0L, sx);
        MemoryUtil.memPutFloat(tPtr + 4L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 8L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 12L, tx);
        MemoryUtil.memPutFloat(tPtr + 16L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 20L, sy);
        MemoryUtil.memPutFloat(tPtr + 24L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 28L, ty);
        MemoryUtil.memPutFloat(tPtr + 32L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 36L, 0.0f);
        MemoryUtil.memPutFloat(tPtr + 40L, sz);
        MemoryUtil.memPutFloat(tPtr + 44L, tz);
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD0,
                (customIndex & 0x00FFFFFF) | ((mask & 0xFF) << 24));
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD1,
                (sbtOffset & 0x00FFFFFF) | ((flags & 0xFF) << 24));
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }

    private static void writeInstanceAffineRaw(
            long addr,
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23,
            int customIndex,
            int mask,
            int sbtOffset,
            int flags,
            long blasDevAddr
    ) {
        long tPtr = addr + VkAccelerationStructureInstanceKHR.TRANSFORM;
        MemoryUtil.memPutFloat(tPtr + 0L, r00);
        MemoryUtil.memPutFloat(tPtr + 4L, r01);
        MemoryUtil.memPutFloat(tPtr + 8L, r02);
        MemoryUtil.memPutFloat(tPtr + 12L, r03);
        MemoryUtil.memPutFloat(tPtr + 16L, r10);
        MemoryUtil.memPutFloat(tPtr + 20L, r11);
        MemoryUtil.memPutFloat(tPtr + 24L, r12);
        MemoryUtil.memPutFloat(tPtr + 28L, r13);
        MemoryUtil.memPutFloat(tPtr + 32L, r20);
        MemoryUtil.memPutFloat(tPtr + 36L, r21);
        MemoryUtil.memPutFloat(tPtr + 40L, r22);
        MemoryUtil.memPutFloat(tPtr + 44L, r23);
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD0,
                (customIndex & 0x00FFFFFF) | ((mask & 0xFF) << 24));
        MemoryUtil.memPutInt(addr + VkAccelerationStructureInstanceKHR.BITFIELD1,
                (sbtOffset & 0x00FFFFFF) | ((flags & 0xFF) << 24));
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }

    private static void writeActiveDegenerateEntityInstanceRaw(long addr, long blasDevAddr) {
        MemoryUtil.memSet(addr, 0, INSTANCE_SIZE);
        MemoryUtil.memPutLong(addr + VkAccelerationStructureInstanceKHR.ACCELERATIONSTRUCTUREREFERENCE, blasDevAddr);
    }

    private long computeTerrainLayoutSignature(
            long layoutGen,
            int camSecX,
            int camSecY,
            int camSecZ,
            int rtRadius,
            int terrainCount
    ) {
        long h = 0xcbf29ce484222325L;
        h = mixHash(h, layoutGen);
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorX));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorY));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorZ));
        h = mixHash(h, camSecX);
        h = mixHash(h, camSecY);
        h = mixHash(h, camSecZ);
        h = mixHash(h, rtRadius);
        h = mixHash(h, terrainCount);
        h = mixHash(h, this.entityBoxBuilt ? 1L : 0L);
        return (h == Long.MIN_VALUE) ? 0L : h;
    }

    private long computeTerrainSignature(
            long blasGen,
            int camSecX,
            int camSecY,
            int camSecZ,
            int rtRadius
    ) {
        long h = 0xcbf29ce484222325L;
        h = mixHash(h, blasGen);
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorX));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorY));
        h = mixHash(h, Double.doubleToRawLongBits(this.anchorZ));
        h = mixHash(h, camSecX);
        h = mixHash(h, camSecY);
        h = mixHash(h, camSecZ);
        h = mixHash(h, rtRadius);
        h = mixHash(h, this.entityBoxBuilt ? 1L : 0L);
        return (h == Long.MIN_VALUE) ? 0L : h;
    }

    private long computeSceneSignature(
            long terrainSig,
            int maxProxies,
            EntityPartProxyCollector proxyCollector
    ) {
        long h = terrainSig;
        h = mixHash(h, maxProxies);
        if (maxProxies > 0 && proxyCollector != null && this.entityBoxBlasDevAddr != 0L) {
            float[] mats = proxyCollector.getObbMatrices();
            for (int p = 0; p < maxProxies; p++) {
                int off = p * 12;
                float r00 = mats[off], r01 = mats[off + 1], r02 = mats[off + 2];
                float r03 = mats[off + 3] + this.camOffsetX;
                float r10 = mats[off + 4], r11 = mats[off + 5], r12 = mats[off + 6];
                float r13 = mats[off + 7] + this.camOffsetY;
                float r20 = mats[off + 8], r21 = mats[off + 9], r22 = mats[off + 10];
                float r23 = mats[off + 11] + this.camOffsetZ;
                if (!Float.isFinite(r00) || !Float.isFinite(r01) || !Float.isFinite(r02) || !Float.isFinite(r03)
                        || !Float.isFinite(r10) || !Float.isFinite(r11) || !Float.isFinite(r12) || !Float.isFinite(r13)
                        || !Float.isFinite(r20) || !Float.isFinite(r21) || !Float.isFinite(r22) || !Float.isFinite(r23)) {
                    h = mixHash(h, 0x55AA55AAL);
                    continue;
                }
                h = mixHash(h, Math.round(r00 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r01 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r02 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r03 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r10 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r11 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r12 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r13 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r20 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r21 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r22 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, Math.round(r23 * ENTITY_TRANSFORM_QUANT_SCALE));
                h = mixHash(h, proxyCollector.getObbCustomIndex(p));
                h = mixHash(h, proxyCollector.isObbTranslucent(p) ? 1L : 0L);
            }
        }
        return (h == Long.MIN_VALUE) ? 0L : h;
    }

    private static long mixHash(long h, long v) {
        h ^= v;
        h *= 0x100000001b3L;
        return h;
    }
}
