package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Heightmap;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.Arrays;

/**
 * Zero-allocation CPU cache for the camera-centered {@code 128×128} ({@code 8×8} chunk)
 * precipitation heightmap SSBO consumed by {@link RainParticleManager}.
 *
 * <p>Uses toroidal chunk slot caching, center-out spiral rebuild scheduling (capped at
 * {@value #MAX_HM_CHUNKS_PER_FRAME} chunks/frame), and per-column voxel revision hashing so
 * crossing a chunk boundary rebuilds only newly entered chunks and distant builds trigger
 * zero column rescans.</p>
 */
public final class PrecipitationHeightmapCache {

    public static final int HM_SIZE = 128;               // 8 x 8 chunks
    public static final int HM_CHUNKS = HM_SIZE / 16;    // 8
    public static final int HM_BYTES = HM_SIZE * HM_SIZE * 4;
    public static final int MAX_HM_CHUNKS_PER_FRAME = 2;
    public static final long MAX_HM_UPDATE_BUDGET_NS = 500_000L; // 0.5 ms CPU deadline per frame

    public static final int FLAG_ALLOWS_RAIN = 1;
    public static final int FLAG_IS_WATER = 2;

    // Precomputed center-out traversal order for the 8x8 heightmap window (closest chunks rebuild first).
    private static final int[] HM_SPIRAL_ORDER = new int[HM_CHUNKS * HM_CHUNKS];
    static {
        int[] dists = new int[HM_CHUNKS * HM_CHUNKS];
        int idx = 0;
        for (int cz = 0; cz < HM_CHUNKS; cz++) {
            int dz = cz * 2 - (HM_CHUNKS - 1);
            for (int cx = 0; cx < HM_CHUNKS; cx++) {
                int dx = cx * 2 - (HM_CHUNKS - 1);
                HM_SPIRAL_ORDER[idx] = (cz << 3) | cx;
                dists[idx] = dx * dx + dz * dz;
                idx++;
            }
        }
        for (int i = 1; i < HM_SPIRAL_ORDER.length; i++) {
            int keyOrder = HM_SPIRAL_ORDER[i];
            int keyDist = dists[i];
            int j = i - 1;
            while (j >= 0 && dists[j] > keyDist) {
                HM_SPIRAL_ORDER[j + 1] = HM_SPIRAL_ORDER[j];
                dists[j + 1] = dists[j];
                j--;
            }
            HM_SPIRAL_ORDER[j + 1] = keyOrder;
            dists[j + 1] = keyDist;
        }
    }

    private boolean[] frameDirty = new boolean[0];
    private final int[] cpuCells = new int[HM_SIZE * HM_SIZE];
    private final int[] chunkCache = new int[HM_CHUNKS * HM_CHUNKS * 256];
    private final long[] cachedChunkKeys = new long[HM_CHUNKS * HM_CHUNKS];
    private final long[] cachedChunkRevs = new long[HM_CHUNKS * HM_CHUNKS];
    // Per-chunk cached 4x4 quart biome rain bitmask (16 bits/chunk), keyed by chunkKey(cx, cz)
    // and evicted when another chunk takes the toroidal slot or on reset(). Avoids redundant
    // level.getBiome() lookups when worldChanged triggers height/fluid rescans.
    private final long[] cachedBiomeChunkKeys = new long[HM_CHUNKS * HM_CHUNKS];
    private final short[] cachedBiomeRainMask = new short[HM_CHUNKS * HM_CHUNKS];
    {
        Arrays.fill(this.cachedChunkKeys, Long.MIN_VALUE);
        Arrays.fill(this.cachedChunkRevs, Long.MIN_VALUE);
        Arrays.fill(this.cachedBiomeChunkKeys, Long.MIN_VALUE);
    }
    private final BlockPos.MutableBlockPos scratchPos = new BlockPos.MutableBlockPos();

    private ByteBuffer stagingBuf;
    private IntBuffer stagingIntBuf;

    private int originChunkX = Integer.MIN_VALUE;
    private int originChunkZ = Integer.MIN_VALUE;
    private long lastVoxelChangeGen = -1L;
    private boolean forceRebuild = true;
    private boolean hasPendingChunks = false;

    public static int packCell(int surfaceTopY, boolean allowsRain, boolean isWater) {
        int flags = allowsRain ? (isWater ? (FLAG_ALLOWS_RAIN | FLAG_IS_WATER) : FLAG_ALLOWS_RAIN) : 0;
        return (flags << 16) | (surfaceTopY & 0xFFFF);
    }

    public static int unpackSurfaceY(int packed) {
        return (short) (packed & 0xFFFF);
    }

    public static boolean unpackAllowsRain(int packed) {
        return ((packed >>> 16) & FLAG_ALLOWS_RAIN) != 0;
    }

    public static boolean unpackIsWater(int packed) {
        return ((packed >>> 16) & FLAG_IS_WATER) != 0;
    }

    public static int toroidalSlot(int chunkX, int chunkZ) {
        int slotZ = chunkZ & (HM_CHUNKS - 1);
        return (slotZ << 3) | (chunkX & (HM_CHUNKS - 1));
    }

    public static long chunkKey(int chunkX, int chunkZ) {
        return (((long) chunkX) << 32) | (chunkZ & 0xFFFFFFFFL);
    }

    public static int[] copySpiralOrder() {
        return HM_SPIRAL_ORDER.clone();
    }

    public void init(int framesNum) {
        if (this.stagingBuf == null) {
            this.stagingBuf = MemoryUtil.memAlloc(HM_BYTES);
            this.stagingIntBuf = this.stagingBuf.asIntBuffer();
        }
        recreateForFrames(framesNum);
        reset();
    }

    public void recreateForFrames(int framesNum) {
        int count = Math.max(1, framesNum);
        this.frameDirty = new boolean[count];
        Arrays.fill(this.frameDirty, true);
        this.forceRebuild = true;
    }

    public void reset() {
        this.originChunkX = Integer.MIN_VALUE;
        this.originChunkZ = Integer.MIN_VALUE;
        this.lastVoxelChangeGen = -1L;
        this.forceRebuild = true;
        this.hasPendingChunks = false;
        Arrays.fill(this.cachedChunkKeys, Long.MIN_VALUE);
        Arrays.fill(this.cachedChunkRevs, Long.MIN_VALUE);
        Arrays.fill(this.cachedBiomeChunkKeys, Long.MIN_VALUE);
        Arrays.fill(this.cachedBiomeRainMask, (short) 0);
        Arrays.fill(this.frameDirty, true);
    }

    /**
     * Synchronizes dirty chunks in the 8x8 camera-centered chunk window into the per-frame
     * {@code targetBuf} SSBO. Zero heap allocations in steady state.
     */
    public void update(ClientLevel level, int frameIndex, int originChunkX, int originChunkZ, StorageBuffer targetBuf) {
        long voxelGen = VoxelSectionData.getVoxelChangeGeneration();
        boolean originChanged = (originChunkX != this.originChunkX || originChunkZ != this.originChunkZ);
        boolean worldChanged = (voxelGen != this.lastVoxelChangeGen);

        if (this.forceRebuild || this.hasPendingChunks || originChanged || worldChanged) {
            boolean anyChunkUpdated = false;
            boolean hasRemainingDirty = false;
            boolean forceCopy = this.forceRebuild;
            int rebuiltChunks = 0;
            long deadlineNs = System.nanoTime() + MAX_HM_UPDATE_BUDGET_NS;
            int minY = level.getMinY();
            int seaLevel = level.getSeaLevel();
            WorldRenderer wr = WorldRenderer.getInstance();
            SectionGrid sectionGrid = (wr != null) ? wr.getSectionGrid() : null;
            int gridHeight = (sectionGrid != null) ? sectionGrid.getGridHeight() : 0;
            boolean canCheckColRev = (sectionGrid != null && gridHeight > 0);

            if (this.forceRebuild) {
                if (this.originChunkX == Integer.MIN_VALUE) {
                    int fallbackPacked = packCell(minY - 1, true, false);
                    Arrays.fill(this.chunkCache, fallbackPacked);
                }
                Arrays.fill(this.cachedChunkKeys, Long.MIN_VALUE);
                Arrays.fill(this.cachedChunkRevs, Long.MIN_VALUE);
                this.forceRebuild = false;
            } else if (worldChanged && !canCheckColRev) {
                Arrays.fill(this.cachedChunkKeys, Long.MIN_VALUE);
                Arrays.fill(this.cachedChunkRevs, Long.MIN_VALUE);
            }

            for (int idx = 0; idx < HM_SPIRAL_ORDER.length; idx++) {
                int packedOff = HM_SPIRAL_ORDER[idx];
                int cxOff = packedOff & 7;
                int czOff = (packedOff >> 3) & 7;
                int cx = originChunkX + cxOff;
                int cz = originChunkZ + czOff;
                int slot = toroidalSlot(cx, cz);
                long key = chunkKey(cx, cz);

                long colRev = 0L;
                if (canCheckColRev) {
                    colRev = 1469598103934665603L;
                    int chunkBlockX = cx << 4;
                    int chunkBlockZ = cz << 4;
                    for (int sy = 0; sy < gridHeight; sy++) {
                        RenderSection sec = sectionGrid.getSectionAtSectionPos(cx, sy, cz);
                        if (sec != null && sec.xOffset == chunkBlockX && sec.zOffset == chunkBlockZ) {
                            VoxelSectionData vox = sec.getVoxelSectionData();
                            if (vox != null) {
                                colRev = (colRev ^ vox.revision) * 1099511628211L;
                            }
                        }
                    }
                }

                if (this.cachedChunkKeys[slot] == key
                        && (!canCheckColRev || this.cachedChunkRevs[slot] == colRev)) {
                    continue;
                }

                if (rebuiltChunks >= MAX_HM_CHUNKS_PER_FRAME
                        || (rebuiltChunks > 0 && System.nanoTime() >= deadlineNs)) {
                    hasRemainingDirty = true;
                    break;
                }

                int cacheBase = slot << 8;
                if (!(level.getChunk(cx, cz, ChunkStatus.FULL, false) instanceof LevelChunk chunk)) {
                    if (this.cachedChunkKeys[slot] != Long.MIN_VALUE) {
                        this.cachedChunkKeys[slot] = Long.MIN_VALUE;
                        this.cachedChunkRevs[slot] = Long.MIN_VALUE;
                        this.cachedBiomeChunkKeys[slot] = Long.MIN_VALUE;
                        this.cachedBiomeRainMask[slot] = 0;
                        // Unknown chunk: default open sky so distant rain isn't abruptly boxed out.
                        int fallbackPacked = packCell(minY - 1, true, false);
                        Arrays.fill(this.chunkCache, cacheBase, cacheBase + 256, fallbackPacked);
                        anyChunkUpdated = true;
                    }
                    continue;
                }

                int chunkWorldX = cx * 16;
                int chunkWorldZ = cz * 16;
                int rainMask;
                if (this.cachedBiomeChunkKeys[slot] == key) {
                    rainMask = this.cachedBiomeRainMask[slot] & 0xFFFF;
                } else {
                    // Sample biome precipitation once per chunk at 4x4 quart grid (16 queries/chunk)
                    // and cache until evicted by a different chunk or world reset.
                    rainMask = 0;
                    for (int qz = 0; qz < 4; qz++) {
                        int wz = chunkWorldZ + qz * 4 + 2;
                        for (int qx = 0; qx < 4; qx++) {
                            int wx = chunkWorldX + qx * 4 + 2;
                            int topY = chunk.getHeight(Heightmap.Types.MOTION_BLOCKING, qx * 4 + 2, qz * 4 + 2) + 1;
                            this.scratchPos.set(wx, Math.max(minY, topY), wz);
                            Biome.Precipitation prec = level.getBiome(this.scratchPos).value()
                                    .getPrecipitationAt(this.scratchPos, seaLevel);
                            if (prec == Biome.Precipitation.RAIN) {
                                rainMask |= (1 << (qz * 4 + qx));
                            }
                        }
                    }
                    this.cachedBiomeChunkKeys[slot] = key;
                    this.cachedBiomeRainMask[slot] = (short) rainMask;
                }

                for (int lz = 0; lz < 16; lz++) {
                    int row = cacheBase + (lz << 4);
                    int qz = lz >> 2;
                    for (int lx = 0; lx < 16; lx++) {
                        int qx = lx >> 2;
                        int topBlockY = chunk.getHeight(Heightmap.Types.MOTION_BLOCKING, lx, lz);
                        int surfaceTopY = topBlockY + 1;
                        boolean allowsRain = ((rainMask >>> (qz * 4 + qx)) & 1) != 0;
                        boolean isWater = false;
                        if (allowsRain && topBlockY >= minY) {
                            this.scratchPos.set(chunkWorldX + lx, topBlockY, chunkWorldZ + lz);
                            isWater = chunk.getFluidState(this.scratchPos).is(FluidTags.WATER);
                        }
                        this.chunkCache[row + lx] = packCell(surfaceTopY, allowsRain, isWater);
                    }
                }
                this.cachedChunkKeys[slot] = key;
                this.cachedChunkRevs[slot] = colRev;
                anyChunkUpdated = true;
                rebuiltChunks++;
            }

            if (anyChunkUpdated || originChanged || forceCopy) {
                assembleWindow(originChunkX, originChunkZ);
                if (this.stagingIntBuf != null) {
                    this.stagingIntBuf.put(0, this.cpuCells, 0, this.cpuCells.length);
                }
                Arrays.fill(this.frameDirty, true);
            }
            this.originChunkX = originChunkX;
            this.originChunkZ = originChunkZ;
            this.lastVoxelChangeGen = voxelGen;
            this.hasPendingChunks = hasRemainingDirty;
        }

        if (frameIndex >= 0 && frameIndex < this.frameDirty.length && this.frameDirty[frameIndex]) {
            if (targetBuf != null && targetBuf.getDataPtr() != 0L && this.stagingBuf != null) {
                MemoryUtil.memCopy(MemoryUtil.memAddress(this.stagingBuf), targetBuf.getDataPtr(), HM_BYTES);
            }
            this.frameDirty[frameIndex] = false;
        }
    }

    /** Copies the toroidal 8x8 chunk cache into linear {@code cpuCells} for the given window origin. */
    void assembleWindow(int originChunkX, int originChunkZ) {
        for (int czOff = 0; czOff < HM_CHUNKS; czOff++) {
            int slotZ = (originChunkZ + czOff) & (HM_CHUNKS - 1);
            int baseZ = czOff << 4;
            for (int cxOff = 0; cxOff < HM_CHUNKS; cxOff++) {
                int slot = (slotZ << 3) | ((originChunkX + cxOff) & (HM_CHUNKS - 1));
                int cacheBase = slot << 8;
                int baseX = cxOff << 4;
                for (int lz = 0; lz < 16; lz++) {
                    System.arraycopy(
                            this.chunkCache, cacheBase + (lz << 4),
                            this.cpuCells, (baseZ + lz) * HM_SIZE + baseX, 16);
                }
            }
        }
    }

    public int[] getCpuCells() {
        return this.cpuCells;
    }

    public void cleanUp() {
        this.frameDirty = new boolean[0];
        if (this.stagingBuf != null) {
            MemoryUtil.memFree(this.stagingBuf);
            this.stagingBuf = null;
            this.stagingIntBuf = null;
        }
    }
}
