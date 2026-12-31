package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap;
import it.unimi.dsi.fastutil.longs.LongArrayList;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.tags.TagKey;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.buffer.UploadManager;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.util.Arrays;

import static org.lwjgl.vulkan.KHRAccelerationStructure.VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
import static org.lwjgl.vulkan.VK12.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/**
 * Compact GPU vertex store containing colored translucent quads
 * ({@link HybridConfig#MAT_STAINED_GLASS}, {@link HybridConfig#MAT_SLIME}, and
 * {@link HybridConfig#MAT_HONEY}) extracted from translucent section uploads.
 * The underlying GPU vertex buffer is lazy-allocated on first extracted quad.
 */
public final class ColoredGlassBlasBuffer {

    public static final int INITIAL_CAPACITY_BYTES = 4 * 1024 * 1024;
    public static final int QUAD_BYTES = RtBufferUtil.TERRAIN_VERTEX_STRIDE * 4;
    public static final float LOCAL_AABB_MIN = -0.5f;
    public static final float LOCAL_AABB_SPAN = 17.0f;
    private static final int LOCAL_AABB_MASK = 0x3FF;
    private static final long LOCAL_AABB_VALID_BIT = 1L << 60;
    private static final float LOCAL_AABB_SCALE = 1023.0f / LOCAL_AABB_SPAN;
    private static final float LOCAL_AABB_INV_SCALE = LOCAL_AABB_SPAN / 1023.0f;
    private static final int INITIAL_SCRATCH_BYTES = 64 * 1024;
    private static final int INITIAL_FREE_BLOCKS = 256;
    private static final int INITIAL_SLOT_CAPACITY = 256;

    private static final TagKey<Block> C_GLASS_BLOCKS =
            TagKey.create(Registries.BLOCK, Identifier.fromNamespaceAndPath("c", "glass_blocks"));
    private static final TagKey<Block> C_GLASS_PANES =
            TagKey.create(Registries.BLOCK, Identifier.fromNamespaceAndPath("c", "glass_panes"));

    /**
     * Returns {@code true} if {@code state} is a vanilla or modded colored/translucent glass,
     * slime, or honey block eligible for colored-glass RT BLAS extraction.
     * <p>Note: {@link Blocks#TINTED_GLASS} renders on {@code ChunkSectionLayer.TRANSLUCENT} and
     * therefore does not appear in {@code LAYER_SOLID} or {@code LAYER_CUTOUT} BLASes; keeping it
     * here ensures RT shadow rays intersect its triangles, where {@code VoxelBlockClassifier}
     * marks it {@code VOXEL_TYPE_SOLID} ({@code 0x08060A} sentinel) for 100% opaque light blocking.
     */
    public static boolean isColoredGlassBlock(BlockState state) {
        if (state == null) {
            return false;
        }
        Block block = state.getBlock();
        if (block instanceof StainedGlassBlock
                || block instanceof StainedGlassPaneBlock
                || block == Blocks.TINTED_GLASS
                || block == Blocks.SLIME_BLOCK
                || block == Blocks.HONEY_BLOCK) {
            return true;
        }
        if (block == Blocks.GLASS || block == Blocks.GLASS_PANE) {
            return false;
        }
        return state.is(C_GLASS_BLOCKS) || state.is(C_GLASS_PANES);
    }

    /**
     * Returns {@code true} for translucent-layer vertex material IDs that should enter the
     * colored-glass RT BLAS: explicit {@code MAT_STAINED_GLASS}, {@code MAT_SLIME},
     * {@code MAT_HONEY}, and generic modded translucent blocks ({@code MAT_SOLID}) while
     * excluding water ({@code MAT_WATER}), ice ({@code MAT_TRANSLUCENT_GEL}), and emissive portals.
     */
    public static boolean isColoredTranslucentMaterial(int matId) {
        return matId == HybridConfig.MAT_STAINED_GLASS
                || matId == HybridConfig.MAT_SLIME
                || matId == HybridConfig.MAT_HONEY
                || matId == HybridConfig.MAT_SOLID;
    }

    /**
     * Returns {@code true} for water surface quads ({@link HybridConfig#MAT_WATER}) extracted
     * into the separate {@code LAYER_WATER} ({@code RT_MASK_WATER = 0x10u}) RT BLAS.
     */
    public static boolean isWaterMaterial(int matId) {
        return matId == HybridConfig.MAT_WATER;
    }

    private static final int BUFFER_USAGE =
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                    | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    /**
     * Conservatively packs a section-local AABB over {@code [-0.5, 16.5]} into 6x10-bit fixed-point
     * coordinates (floor on min, ceil on max, ~1.66 cm precision). Returns {@code 0L} on invalid bounds
     * so callers fall back to the full {@code [0, 16]^3} section cube.
     */
    public static long packLocalAabb(float minX, float minY, float minZ, float maxX, float maxY, float maxZ) {
        if (!Float.isFinite(minX) || !Float.isFinite(minY) || !Float.isFinite(minZ)
                || !Float.isFinite(maxX) || !Float.isFinite(maxY) || !Float.isFinite(maxZ)
                || minX > maxX || minY > maxY || minZ > maxZ) {
            return 0L;
        }
        int qMinX = Math.clamp((int) Math.floor((minX - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        int qMinY = Math.clamp((int) Math.floor((minY - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        int qMinZ = Math.clamp((int) Math.floor((minZ - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        int qMaxX = Math.clamp((int) Math.ceil((maxX - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        int qMaxY = Math.clamp((int) Math.ceil((maxY - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        int qMaxZ = Math.clamp((int) Math.ceil((maxZ - LOCAL_AABB_MIN) * LOCAL_AABB_SCALE), 0, LOCAL_AABB_MASK);
        return LOCAL_AABB_VALID_BIT
                | ((long) qMinX)
                | (((long) qMinY) << 10)
                | (((long) qMinZ) << 20)
                | (((long) qMaxX) << 30)
                | (((long) qMaxY) << 40)
                | (((long) qMaxZ) << 50);
    }

    public static float unpackLocalMinX(long packed) {
        return packed == 0L ? 0.0f : (LOCAL_AABB_MIN + ((int) (packed & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    public static float unpackLocalMinY(long packed) {
        return packed == 0L ? 0.0f : (LOCAL_AABB_MIN + ((int) ((packed >>> 10) & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    public static float unpackLocalMinZ(long packed) {
        return packed == 0L ? 0.0f : (LOCAL_AABB_MIN + ((int) ((packed >>> 20) & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    public static float unpackLocalMaxX(long packed) {
        return packed == 0L ? 16.0f : (LOCAL_AABB_MIN + ((int) ((packed >>> 30) & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    public static float unpackLocalMaxY(long packed) {
        return packed == 0L ? 16.0f : (LOCAL_AABB_MIN + ((int) ((packed >>> 40) & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    public static float unpackLocalMaxZ(long packed) {
        return packed == 0L ? 16.0f : (LOCAL_AABB_MIN + ((int) ((packed >>> 50) & LOCAL_AABB_MASK)) * LOCAL_AABB_INV_SCALE);
    }

    /** Reusable view returned by {@link #uploadSection} and {@link #getEntry} (zero per-upload allocation). */
    public static final class Entry {
        private long bufferId;
        private long deviceAddress;
        private int byteOffset;
        private int vertexCount;
        private long packedLocalAabb;

        void set(long bufferId, long deviceAddress, int byteOffset, int vertexCount, long packedLocalAabb) {
            this.bufferId = bufferId;
            this.deviceAddress = deviceAddress;
            this.byteOffset = byteOffset;
            this.vertexCount = vertexCount;
            this.packedLocalAabb = packedLocalAabb;
        }

        public long bufferId() {
            return this.bufferId;
        }

        public long deviceAddress() {
            return this.deviceAddress;
        }

        public int byteOffset() {
            return this.byteOffset;
        }

        public int vertexCount() {
            return this.vertexCount;
        }

        public long packedLocalAabb() {
            return this.packedLocalAabb;
        }
    }

    private final Long2IntOpenHashMap keyToSlot = new Long2IntOpenHashMap(INITIAL_SLOT_CAPACITY);
    private long[] slotKeys = new long[INITIAL_SLOT_CAPACITY];
    private int[] slotByteOffsets = new int[INITIAL_SLOT_CAPACITY];
    private int[] slotVertexCounts = new int[INITIAL_SLOT_CAPACITY];
    private long[] slotLocalAabbs = new long[INITIAL_SLOT_CAPACITY];
    private boolean[] slotOccupied = new boolean[INITIAL_SLOT_CAPACITY];
    private long lastExtractedLocalAabb = 0L;
    private int[] freeSlots = new int[INITIAL_SLOT_CAPACITY];
    private int freeSlotTop = 0;
    private int slotHighWater = 0;
    private final Entry scratchEntry = new Entry();
    private final LongArrayList tempRemoveKeys = new LongArrayList();

    private final boolean waterMode;
    private final String bufferName;

    public ColoredGlassBlasBuffer() {
        this(false);
    }

    public ColoredGlassBlasBuffer(boolean waterMode) {
        this.waterMode = waterMode;
        this.bufferName = waterMode ? "Hybrid RtWaterVB" : "Hybrid RtColoredGlassVB";
        this.keyToSlot.defaultReturnValue(-1);
    }

    public boolean isWaterMode() {
        return this.waterMode;
    }

    private Buffer gpuBuffer;
    private int capacityBytes = 0;
    private boolean concurrentSharing = false;
    private boolean alive = false;
    private int epoch = 0;

    private int[] freeOffsets = new int[INITIAL_FREE_BLOCKS];
    private int[] freeSizes = new int[INITIAL_FREE_BLOCKS];
    private int freeCount = 0;

    private ByteBuffer scratch;
    private long scratchAddr = 0L;

    public static long packSectionKey(int areaIndex, int inAreaIndex) {
        return (((long) areaIndex) << 16) | (inAreaIndex & 0xFFFFL);
    }

    public void init(boolean concurrentSharing) {
        cleanUp();
        this.concurrentSharing = concurrentSharing;
        this.capacityBytes = 0;
        this.gpuBuffer = null;
        this.freeCount = 0;
        this.alive = true;
        this.epoch++;
    }

    public boolean hasAnyGlass() {
        return !this.keyToSlot.isEmpty();
    }

    public long getCurrentDeviceAddress() {
        return this.gpuBuffer != null ? this.gpuBuffer.getDeviceAddress() : 0L;
    }

    public long getCurrentBufferSize() {
        return this.gpuBuffer != null ? this.gpuBuffer.getBufferSize() : 0L;
    }

    public Entry getEntry(long sectionKey) {
        int slot = this.keyToSlot.get(sectionKey);
        if (slot < 0 || this.gpuBuffer == null) {
            return null;
        }
        this.scratchEntry.set(
                this.gpuBuffer.getId(),
                this.gpuBuffer.getDeviceAddress(),
                this.slotByteOffsets[slot],
                this.slotVertexCounts[slot],
                this.slotLocalAabbs[slot]
        );
        return this.scratchEntry;
    }

    /**
     * Extracts {@code MAT_STAINED_GLASS}, {@code MAT_SLIME}, and {@code MAT_HONEY} quads from
     * {@code uploadBuffer} and uploads them, lazy-allocating the GPU vertex buffer on first quad.
     * Removes any prior entry for the section if no matching quads remain.
     *
     * @return the updated {@link Entry} (reused view; read immediately), or {@code null} if none
     */
    public Entry uploadSection(int areaIndex, int inAreaIndex, UploadBuffer uploadBuffer) {
        long key = packSectionKey(areaIndex, inAreaIndex);
        if (!this.alive || uploadBuffer == null) {
            removeSection(key);
            return null;
        }

        ByteBuffer[] vertexBuffers = uploadBuffer.getVertexBuffers();
        if (vertexBuffers == null) {
            removeSection(key);
            return null;
        }

        int extractedBytes = extractGlassQuads(vertexBuffers);
        if (extractedBytes <= 0) {
            removeSection(key);
            return null;
        }

        int oldSlot = this.keyToSlot.remove(key);
        if (oldSlot >= 0) {
            deferFreeSlice(this.slotByteOffsets[oldSlot], this.slotVertexCounts[oldSlot] * RtBufferUtil.TERRAIN_VERTEX_STRIDE);
            releaseSlot(oldSlot);
        }

        int alignedSize = (int) RtBufferUtil.alignUp(extractedBytes, QUAD_BYTES);
        if (this.gpuBuffer == null) {
            int initialCap = (int) RtBufferUtil.alignUp(Math.max(INITIAL_CAPACITY_BYTES, alignedSize), QUAD_BYTES);
            this.gpuBuffer = RtBufferUtil.createRtBuffer(
                    this.bufferName,
                    initialCap,
                    BUFFER_USAGE,
                    MemoryTypes.GPU_MEM,
                    this.concurrentSharing
            );
            this.capacityBytes = initialCap;
            this.freeOffsets[0] = 0;
            this.freeSizes[0] = this.capacityBytes;
            this.freeCount = 1;
        }

        int dstOffset = allocSlice(alignedSize);
        if (dstOffset < 0) {
            growBuffer(Math.max(this.capacityBytes * 2, this.capacityBytes + alignedSize));
            dstOffset = allocSlice(alignedSize);
            if (dstOffset < 0) {
                return null;
            }
        }

        this.scratch.position(0).limit(extractedBytes);
        UploadManager.INSTANCE.recordUpload(this.gpuBuffer, dstOffset, extractedBytes, this.scratch);

        int vertexCount = extractedBytes / RtBufferUtil.TERRAIN_VERTEX_STRIDE;
        long packedAabb = this.lastExtractedLocalAabb;
        int slot = acquireSlot();
        this.slotKeys[slot] = key;
        this.slotByteOffsets[slot] = dstOffset;
        this.slotVertexCounts[slot] = vertexCount;
        this.slotLocalAabbs[slot] = packedAabb;
        this.slotOccupied[slot] = true;
        this.keyToSlot.put(key, slot);

        this.scratchEntry.set(this.gpuBuffer.getId(), this.gpuBuffer.getDeviceAddress(), dstOffset, vertexCount, packedAabb);
        return this.scratchEntry;
    }

    public void removeSection(long sectionKey) {
        int oldSlot = this.keyToSlot.remove(sectionKey);
        if (oldSlot >= 0) {
            if (this.alive) {
                deferFreeSlice(this.slotByteOffsets[oldSlot], this.slotVertexCounts[oldSlot] * RtBufferUtil.TERRAIN_VERTEX_STRIDE);
            }
            releaseSlot(oldSlot);
        }
    }

    public void removeArea(int areaIndex) {
        if (this.keyToSlot.isEmpty()) {
            return;
        }
        this.tempRemoveKeys.clear();
        for (int s = 0; s < this.slotHighWater; s++) {
            if (this.slotOccupied[s] && (int) (this.slotKeys[s] >>> 16) == areaIndex) {
                this.tempRemoveKeys.add(this.slotKeys[s]);
            }
        }
        for (int i = 0; i < this.tempRemoveKeys.size(); i++) {
            removeSection(this.tempRemoveKeys.getLong(i));
        }
        this.tempRemoveKeys.clear();
    }

    public void clear() {
        clearSlots();
        this.epoch++;
        if (this.gpuBuffer != null) {
            retireBuffer(this.gpuBuffer);
            this.gpuBuffer = null;
        }
        this.capacityBytes = 0;
        this.freeCount = 0;
    }

    public void cleanUp() {
        this.alive = false;
        this.epoch++;
        clearSlots();
        this.freeCount = 0;
        this.capacityBytes = 0;
        if (this.gpuBuffer != null) {
            retireBuffer(this.gpuBuffer);
            this.gpuBuffer = null;
        }
        if (this.scratch != null) {
            MemoryUtil.memFree(this.scratch);
            this.scratch = null;
            this.scratchAddr = 0L;
        }
    }

    private int acquireSlot() {
        if (this.freeSlotTop > 0) {
            return this.freeSlots[--this.freeSlotTop];
        }
        int slot = this.slotHighWater++;
        if (slot >= this.slotKeys.length) {
            int newCap = this.slotKeys.length * 2;
            this.slotKeys = Arrays.copyOf(this.slotKeys, newCap);
            this.slotByteOffsets = Arrays.copyOf(this.slotByteOffsets, newCap);
            this.slotVertexCounts = Arrays.copyOf(this.slotVertexCounts, newCap);
            this.slotLocalAabbs = Arrays.copyOf(this.slotLocalAabbs, newCap);
            this.slotOccupied = Arrays.copyOf(this.slotOccupied, newCap);
        }
        return slot;
    }

    private void releaseSlot(int slot) {
        this.slotOccupied[slot] = false;
        if (this.freeSlotTop >= this.freeSlots.length) {
            this.freeSlots = Arrays.copyOf(this.freeSlots, this.freeSlots.length * 2);
        }
        this.freeSlots[this.freeSlotTop++] = slot;
    }

    private void clearSlots() {
        this.keyToSlot.clear();
        if (this.slotHighWater > 0) {
            Arrays.fill(this.slotOccupied, 0, this.slotHighWater, false);
        }
        this.slotHighWater = 0;
        this.freeSlotTop = 0;
    }

    private int extractGlassQuads(ByteBuffer[] vertexBuffers) {
        int outBytes = 0;
        this.lastExtractedLocalAabb = 0L;
        final boolean trackAabb = !this.waterMode;
        short minSx = Short.MAX_VALUE, minSy = Short.MAX_VALUE, minSz = Short.MAX_VALUE;
        short maxSx = Short.MIN_VALUE, maxSy = Short.MIN_VALUE, maxSz = Short.MIN_VALUE;
        for (ByteBuffer bb : vertexBuffers) {
            if (bb == null || !bb.isDirect()) {
                continue;
            }
            int remaining = bb.remaining();
            int quadCount = remaining / QUAD_BYTES;
            if (quadCount <= 0) {
                continue;
            }
            long srcBase = MemoryUtil.memAddress(bb);
            for (int q = 0; q < quadCount; q++) {
                long qPtr = srcBase + (long) q * QUAD_BYTES;
                int packedAttr = MemoryUtil.memGetInt(qPtr + 16L);
                int matAttr = (packedAttr >>> 24) & 0xFF;
                if (matAttr == TerrainBuilder.CLEAR_GLASS_ATTR) {
                    continue;
                }
                int matId = matAttr & 0xF;
                boolean matches = this.waterMode
                        ? isWaterMaterial(matId)
                        : isColoredTranslucentMaterial(matId);
                if (!matches) {
                    continue;
                }
                if (trackAabb) {
                    for (int v = 0; v < 4; v++) {
                        long vPtr = qPtr + (long) v * RtBufferUtil.TERRAIN_VERTEX_STRIDE;
                        short sx = MemoryUtil.memGetShort(vPtr);
                        short sy = MemoryUtil.memGetShort(vPtr + 2L);
                        short sz = MemoryUtil.memGetShort(vPtr + 4L);
                        if (sx < minSx) minSx = sx;
                        if (sx > maxSx) maxSx = sx;
                        if (sy < minSy) minSy = sy;
                        if (sy > maxSy) maxSy = sy;
                        if (sz < minSz) minSz = sz;
                        if (sz > maxSz) maxSz = sz;
                    }
                }
                ensureScratchCapacity(outBytes + QUAD_BYTES);
                MemoryUtil.memCopy(qPtr, this.scratchAddr + outBytes, QUAD_BYTES);
                outBytes += QUAD_BYTES;
            }
        }
        if (trackAabb && outBytes > 0 && minSx <= maxSx && minSy <= maxSy && minSz <= maxSz) {
            this.lastExtractedLocalAabb = packLocalAabb(
                    RtBufferUtil.snormToSectionLocal(minSx),
                    RtBufferUtil.snormToSectionLocal(minSy),
                    RtBufferUtil.snormToSectionLocal(minSz),
                    RtBufferUtil.snormToSectionLocal(maxSx),
                    RtBufferUtil.snormToSectionLocal(maxSy),
                    RtBufferUtil.snormToSectionLocal(maxSz)
            );
        }
        return outBytes;
    }

    private void ensureScratchCapacity(int neededBytes) {
        if (this.scratch != null && this.scratch.capacity() >= neededBytes) {
            return;
        }
        int newCap = Math.max(INITIAL_SCRATCH_BYTES, this.scratch != null ? this.scratch.capacity() * 2 : INITIAL_SCRATCH_BYTES);
        while (newCap < neededBytes) {
            newCap *= 2;
        }
        ByteBuffer newScratch = MemoryUtil.memAlloc(newCap);
        if (this.scratch != null) {
            this.scratch.position(0).limit(this.scratch.capacity());
            MemoryUtil.memCopy(this.scratchAddr, MemoryUtil.memAddress(newScratch), this.scratch.capacity());
            MemoryUtil.memFree(this.scratch);
        }
        this.scratch = newScratch;
        this.scratchAddr = MemoryUtil.memAddress(newScratch);
    }

    private void growBuffer(int newCapacity) {
        int oldCapacity = this.capacityBytes;
        int alignedNewCap = (int) RtBufferUtil.alignUp(newCapacity, QUAD_BYTES);
        Buffer oldBuffer = this.gpuBuffer;
        Buffer newBuffer = RtBufferUtil.createRtBuffer(
                this.bufferName,
                alignedNewCap,
                BUFFER_USAGE,
                MemoryTypes.GPU_MEM,
                this.concurrentSharing
        );

        if (oldBuffer != null && oldCapacity > 0) {
            UploadManager.INSTANCE.copyBuffer(oldBuffer, 0, newBuffer, 0, oldCapacity);
            // PA-02: route old buffer retirement through the async-compute BLAS timeline.
            retireBuffer(oldBuffer);
        }

        this.gpuBuffer = newBuffer;
        this.capacityBytes = alignedNewCap;
        freeSliceNow(oldCapacity, alignedNewCap - oldCapacity);
    }

    private static void retireBuffer(Buffer buffer) {
        if (buffer == null) {
            return;
        }
        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        RtAccelerationManager rt = hwr != null ? hwr.getRtAccelerationManager() : null;
        if (rt != null && rt.isActive()) {
            rt.deferBufferFree(buffer);
        } else {
            buffer.scheduleFree();
        }
    }

    private void deferFreeSlice(int offset, int size) {
        int alignedSize = (int) RtBufferUtil.alignUp(size, QUAD_BYTES);
        if (alignedSize <= 0) {
            return;
        }
        int expectedEpoch = this.epoch;
        MemoryManager.getInstance().addFrameOp(() -> {
            if (this.alive && this.epoch == expectedEpoch) {
                freeSliceNow(offset, alignedSize);
            }
        });
    }

    private int allocSlice(int size) {
        for (int i = 0; i < this.freeCount; i++) {
            int blockSize = this.freeSizes[i];
            if (blockSize >= size) {
                int offset = this.freeOffsets[i];
                if (blockSize == size) {
                    int remaining = this.freeCount - i - 1;
                    if (remaining > 0) {
                        System.arraycopy(this.freeOffsets, i + 1, this.freeOffsets, i, remaining);
                        System.arraycopy(this.freeSizes, i + 1, this.freeSizes, i, remaining);
                    }
                    this.freeCount--;
                } else {
                    this.freeOffsets[i] = offset + size;
                    this.freeSizes[i] = blockSize - size;
                }
                return offset;
            }
        }
        return -1;
    }

    private void freeSliceNow(int offset, int size) {
        if (size <= 0) {
            return;
        }
        int insertIdx = 0;
        while (insertIdx < this.freeCount && this.freeOffsets[insertIdx] < offset) {
            insertIdx++;
        }

        boolean mergedPrev = false;
        if (insertIdx > 0 && this.freeOffsets[insertIdx - 1] + this.freeSizes[insertIdx - 1] == offset) {
            this.freeSizes[insertIdx - 1] += size;
            mergedPrev = true;
        }

        boolean mergedNext = false;
        if (insertIdx < this.freeCount && offset + size == this.freeOffsets[insertIdx]) {
            if (mergedPrev) {
                this.freeSizes[insertIdx - 1] += this.freeSizes[insertIdx];
                int remaining = this.freeCount - insertIdx - 1;
                if (remaining > 0) {
                    System.arraycopy(this.freeOffsets, insertIdx + 1, this.freeOffsets, insertIdx, remaining);
                    System.arraycopy(this.freeSizes, insertIdx + 1, this.freeSizes, insertIdx, remaining);
                }
                this.freeCount--;
            } else {
                this.freeOffsets[insertIdx] = offset;
                this.freeSizes[insertIdx] += size;
            }
            mergedNext = true;
        }

        if (!mergedPrev && !mergedNext) {
            if (this.freeCount == this.freeOffsets.length) {
                this.freeOffsets = Arrays.copyOf(this.freeOffsets, this.freeOffsets.length * 2);
                this.freeSizes = Arrays.copyOf(this.freeSizes, this.freeSizes.length * 2);
            }
            int remaining = this.freeCount - insertIdx;
            if (remaining > 0) {
                System.arraycopy(this.freeOffsets, insertIdx, this.freeOffsets, insertIdx + 1, remaining);
                System.arraycopy(this.freeSizes, insertIdx, this.freeSizes, insertIdx + 1, remaining);
            }
            this.freeOffsets[insertIdx] = offset;
            this.freeSizes[insertIdx] = size;
            this.freeCount++;
        }
    }
}
