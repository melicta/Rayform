package net.vulkanmod.render.chunk.build.biome;

import net.minecraft.core.registries.Registries;
import net.minecraft.util.LinearCongruentialGenerator;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.vulkanmod.render.chunk.build.RenderRegion;

import java.util.Arrays;

public class BiomeData {
    private static final int ZOOM_LENGTH = 4;
    private static final int BIOMES_PER_SECTION = 4 * 4 * 4;
    public static final int SIZE = RenderRegion.SIZE * BIOMES_PER_SECTION;

    private final long biomeZoomSeed;
    int secX, secY, secZ;

    // Fast path for single-biome 3x3x3 regions (~85%+ of sections): avoids allocating
    // Biome[1728] on the Render Thread and skips 8-cell Voronoi search on worker threads.
    private Biome uniformBiome;
    private boolean hasUniformBiome;
    private boolean uniform = true;
    private int populatedSectionMask;
    Biome[] biomes;

    // Pooled primitive cell-offset scratch (float[SIZE * 3] + generation stamp) attached
    // from per-worker BuilderResources during BuildTask.compile, eliminating up to 1,728
    // boxed Vector3f allocations per section. Falls back lazily if queried unattached.
    private float[] offsetFloats;
    private int[] offsetStamps;
    private int offsetStampGen;

    public BiomeData(long biomeZoomSeed, int secX, int secY, int secZ) {
        this.biomeZoomSeed = biomeZoomSeed;
        this.secX = secX;
        this.secY = secY;
        this.secZ = secZ;
    }

    public void attachOffsetScratch(float[] offsetFloats, int[] offsetStamps, int offsetStampGen) {
        this.offsetFloats = offsetFloats;
        this.offsetStamps = offsetStamps;
        this.offsetStampGen = offsetStampGen;
    }

    public void detachOffsetScratch() {
        this.offsetFloats = null;
        this.offsetStamps = null;
        this.offsetStampGen = 0;
    }

    public void getBiomeData(Level level, LevelChunkSection chunkSection, int secX, int secY, int secZ) {
        Biome defaultValue = level.registryAccess()
                                  .lookupOrThrow(Registries.BIOME)
                                  .getOrThrow(Biomes.PLAINS)
                                  .value();
        getBiomeData(defaultValue, chunkSection, secX, secY, secZ);
    }

    public void getBiomeData(Biome defaultValue, LevelChunkSection chunkSection, int secX, int secY, int secZ) {
        int baseIdx = getRelativeSectionIdx(secX, secY, secZ);
        int sectionOrdinal = baseIdx >>> 6;

        if (chunkSection != null) {
            if (this.uniform) {
                for (int x = 0; x < 4; x++) {
                    for (int y = 0; y < 4; y++) {
                        for (int z = 0; z < 4; z++) {
                            Biome biome = chunkSection.getNoiseBiome(x, y, z).value();
                            if (!this.hasUniformBiome) {
                                this.uniformBiome = biome;
                                this.hasUniformBiome = true;
                            } else if (biome != this.uniformBiome) {
                                int relIdx = getRelativeIdx(x, y, z);
                                materializeBiomes(baseIdx, relIdx);
                                this.biomes[baseIdx + relIdx] = biome;
                                fillRemainingBiomes(chunkSection, baseIdx, x, y, z);
                                this.populatedSectionMask |= (1 << sectionOrdinal);
                                return;
                            }
                        }
                    }
                }
            } else {
                Biome[] arr = this.biomes;
                for (int x = 0; x < 4; x++) {
                    for (int y = 0; y < 4; y++) {
                        for (int z = 0; z < 4; z++) {
                            int relIdx = getRelativeIdx(x, y, z);
                            arr[baseIdx + relIdx] = chunkSection.getNoiseBiome(x, y, z).value();
                        }
                    }
                }
            }
        } else {
            if (this.uniform) {
                if (!this.hasUniformBiome) {
                    this.uniformBiome = defaultValue;
                    this.hasUniformBiome = true;
                } else if (defaultValue != this.uniformBiome) {
                    materializeBiomes(baseIdx, 0);
                    Arrays.fill(this.biomes, baseIdx, baseIdx + BIOMES_PER_SECTION, defaultValue);
                }
            } else {
                Arrays.fill(this.biomes, baseIdx, baseIdx + BIOMES_PER_SECTION, defaultValue);
            }
        }

        this.populatedSectionMask |= (1 << sectionOrdinal);
    }

    private void fillRemainingBiomes(LevelChunkSection chunkSection, int baseIdx, int startX, int startY, int startZ) {
        Biome[] arr = this.biomes;
        int yStart = startY;
        int zStart = startZ + 1;
        for (int x = startX; x < 4; x++) {
            for (int y = yStart; y < 4; y++) {
                for (int z = zStart; z < 4; z++) {
                    arr[baseIdx + getRelativeIdx(x, y, z)] = chunkSection.getNoiseBiome(x, y, z).value();
                }
                zStart = 0;
            }
            yStart = 0;
        }
    }

    private void materializeBiomes(int currentBaseIdx, int currentVisitedCount) {
        Biome[] arr = new Biome[SIZE];
        int mask = this.populatedSectionMask;
        Biome fill = this.uniformBiome;
        if (mask != 0) {
            for (int s = 0; s < RenderRegion.SIZE; s++) {
                if ((mask & (1 << s)) != 0) {
                    int sBase = s * BIOMES_PER_SECTION;
                    Arrays.fill(arr, sBase, sBase + BIOMES_PER_SECTION, fill);
                }
            }
        }
        if (currentVisitedCount > 0) {
            Arrays.fill(arr, currentBaseIdx, currentBaseIdx + currentVisitedCount, fill);
        }
        this.biomes = arr;
        this.uniform = false;
    }

    public Biome getBiome(int blockX, int blockY, int blockZ) {
        if (this.uniform) {
            return this.uniformBiome;
        }

        float[] off = this.offsetFloats;
        int[] stamps = this.offsetStamps;
        int stampGen = this.offsetStampGen;
        if (off == null || stamps == null) {
            off = new float[SIZE * 3];
            stamps = new int[SIZE];
            stampGen = 1;
            this.offsetFloats = off;
            this.offsetStamps = stamps;
            this.offsetStampGen = stampGen;
        }

        int x = blockX - 2;
        int y = blockY - 2;
        int z = blockZ - 2;

        int zoomX = x >> 2;
        int zoomY = y >> 2;
        int zoomZ = z >> 2;

        float fracZoomX = (x & 3) * 0.25f;
        float fracZoomY = (y & 3) * 0.25f;
        float fracZoomZ = (z & 3) * 0.25f;

        int closestCellIdx = 0;
        double closestDistance = Double.POSITIVE_INFINITY;

        for (int i = 0; i < 8; ++i) {
            boolean dirX = (i & 4) != 0;
            boolean dirY = (i & 2) != 0;
            boolean dirZ = (i & 1) != 0;

            int cellX = dirX ? zoomX + 1 : zoomX;
            int cellY = dirY ? zoomY + 1 : zoomY;
            int cellZ = dirZ ? zoomZ + 1 : zoomZ;

            float fCellX = dirX ? fracZoomX - 1.0f : fracZoomX;
            float fCellY = dirY ? fracZoomY - 1.0f : fracZoomY;
            float fCellZ = dirZ ? fracZoomZ - 1.0f : fracZoomZ;

            int baseSectionIdx = getSectionIdx(cellX >> 2, cellY >> 2, cellZ >> 2);
            int cellIdx = baseSectionIdx + getRelativeIdx(cellX & 3, cellY & 3, cellZ & 3);

            int offBase = cellIdx * 3;
            if (stamps[cellIdx] != stampGen) {
                computeCellOffset(this.biomeZoomSeed, cellX, cellY, cellZ, off, offBase);
                stamps[cellIdx] = stampGen;
            }

            float dx = fCellX + off[offBase];
            float dy = fCellY + off[offBase + 1];
            float dz = fCellZ + off[offBase + 2];
            float distance = dx * dx + dy * dy + dz * dz;

            if (closestDistance > distance) {
                closestCellIdx = cellIdx;
                closestDistance = distance;
            }
        }

        return this.biomes[closestCellIdx];
    }

    private int getSectionIdx(int secX, int secY, int secZ) {
        return getRelativeSectionIdx(secX - this.secX, secY - this.secY, secZ - this.secZ);
    }

    private static void computeCellOffset(long l, int cellX, int cellY, int cellZ, float[] out, int outBase) {
        long seed;
        seed = LinearCongruentialGenerator.next(l, cellX);
        seed = LinearCongruentialGenerator.next(seed, cellY);
        seed = LinearCongruentialGenerator.next(seed, cellZ);
        seed = LinearCongruentialGenerator.next(seed, cellX);
        seed = LinearCongruentialGenerator.next(seed, cellY);
        seed = LinearCongruentialGenerator.next(seed, cellZ);

        out[outBase] = getFiddle(seed);
        seed = LinearCongruentialGenerator.next(seed, l);
        out[outBase + 1] = getFiddle(seed);
        seed = LinearCongruentialGenerator.next(seed, l);
        out[outBase + 2] = getFiddle(seed);
    }

    private static float getFiddle(long l) {
        float d = Math.floorMod(l >> 24, 1024) * (1.0f / 1024.0f);
        return (d - 0.5f) * 0.9f;
    }

    private static int getRelativeSectionIdx(int x, int y, int z) {
        return ((x * RenderRegion.WIDTH * RenderRegion.WIDTH) + (y * RenderRegion.WIDTH) + z) * BIOMES_PER_SECTION;
    }

    private static int getRelativeIdx(int x, int y, int z) {
        return (x * ZOOM_LENGTH * ZOOM_LENGTH) + (y * ZOOM_LENGTH) + z;
    }
}
