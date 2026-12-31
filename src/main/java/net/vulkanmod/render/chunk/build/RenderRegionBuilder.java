package net.vulkanmod.render.chunk.build;

import it.unimi.dsi.fastutil.longs.Long2ReferenceLinkedOpenHashMap;
import net.fabricmc.fabric.api.blockview.v2.RenderDataBlockEntity;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.DataLayer;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainer;
import net.minecraft.world.level.lighting.LayerLightEventListener;
import net.minecraft.world.level.lighting.LevelLightEngine;
import net.vulkanmod.interfaces.biome.BiomeManagerExtended;
import net.vulkanmod.render.chunk.build.biome.BiomeData;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.function.IntPredicate;

public class RenderRegionBuilder {
    private static final DataLayer DEFAULT_SKY_LIGHT_DATA_LAYER = new DataLayer(15);
    private static final DataLayer EMPTY_SKY_LIGHT_DATA_LAYER = new DataLayer(0);
    private static final DataLayer DEFAULT_BLOCK_LIGHT_DATA_LAYER = new DataLayer(0);
    private static final int BLOCK_LIGHT_ORDINAL = LightLayer.BLOCK.ordinal();
    private static final int SKY_LIGHT_ORDINAL = LightLayer.SKY.ordinal();

    private static final int MAX_CACHE_ENTRIES = 256;
    private final Long2ReferenceLinkedOpenHashMap<LevelChunk> levelChunkCache = new Long2ReferenceLinkedOpenHashMap<>(MAX_CACHE_ENTRIES);
    private Level cachedBiomeLevel;
    private Biome cachedDefaultBiome;

    public RenderRegion createRegion(Level level, int secX, int secY, int secZ) {
        LevelChunk levelChunk = getLevelChunk(level, secX, secZ);
        var sections = levelChunk.getSections();
        LevelChunkSection section = sections[level.getSectionIndexFromSectionY(secY)];

        if (section == null || section.hasOnlyAir())
            return null;

        int minSecX = secX - 1;
        int minSecZ = secZ - 1;
        int minSecY = secY - 1;
        int maxSecX = secX + 1;
        int maxSecZ = secZ + 1;
        int maxSecY = secY + 1;

        final int regionMinX = (secX << 4) - RenderRegion.BOUNDARY_BLOCK_WIDTH;
        final int regionMinY = (secY << 4) - RenderRegion.BOUNDARY_BLOCK_WIDTH;
        final int regionMinZ = (secZ << 4) - RenderRegion.BOUNDARY_BLOCK_WIDTH;
        final int regionMaxX = regionMinX + RenderRegion.REGION_BLOCK_WIDTH;
        final int regionMaxY = regionMinY + RenderRegion.REGION_BLOCK_WIDTH;
        final int regionMaxZ = regionMinZ + RenderRegion.REGION_BLOCK_WIDTH;

        HashMap<BlockPos, BlockEntity> blockEntitySnapshot = null;
        HashMap<BlockPos, Object> blockEntityRenderData = null;

        PalettedContainer<BlockState>[] blockData = new PalettedContainer[RenderRegion.SIZE];

        DataLayer[] lightData = new DataLayer[RenderRegion.SIZE * 2 /* Light types */];

        long biomeZoomSeed = BiomeManagerExtended.of(level.getBiomeManager()).getBiomeZoomSeed();
        BiomeData biomeData = new BiomeData(biomeZoomSeed, minSecX, minSecY, minSecZ);

        // Hoist per-region / per-level lookups out of the 27-neighbor section loop.
        final Biome defaultBiome = getDefaultBiome(level);
        final LevelLightEngine lightEngine = level.getLightEngine();
        final LayerLightEventListener blockLightListener = lightEngine.getLayerListener(LightLayer.BLOCK);
        final LayerLightEventListener skyLightListener = level.dimensionType().hasSkyLight()
                ? lightEngine.getLayerListener(LightLayer.SKY)
                : null;

        final int minHeightSec = level.getMinY() >> 4;
        for (int x = minSecX; x <= maxSecX; ++x) {
            for (int z = minSecZ; z <= maxSecZ; ++z) {
                LevelChunk levelChunk1 = getLevelChunk(level, x, z);
                sections = levelChunk1.getSections();

                // F-11: Snapshot BlockEntities and Fabric RenderDataBlockEntity render data across
                // all 9 chunks on the main thread so background builders never race live chunk maps
                // and connected-texture / multi-block mods see neighbor BlockEntities cleanly.
                Map<BlockPos, BlockEntity> chunkBlockEntities = levelChunk1.getBlockEntities();
                if (chunkBlockEntities != null && !chunkBlockEntities.isEmpty()) {
                    for (Map.Entry<BlockPos, BlockEntity> entry : chunkBlockEntities.entrySet()) {
                        BlockPos bePos = entry.getKey();
                        BlockEntity be = entry.getValue();
                        if (bePos == null || be == null) {
                            continue;
                        }
                        int bx = bePos.getX();
                        int by = bePos.getY();
                        int bz = bePos.getZ();
                        if (bx < regionMinX || bx >= regionMaxX
                                || by < regionMinY || by >= regionMaxY
                                || bz < regionMinZ || bz >= regionMaxZ) {
                            continue;
                        }
                        BlockPos key = bePos.immutable();
                        if (blockEntitySnapshot == null) {
                            blockEntitySnapshot = new HashMap<>(4);
                        }
                        blockEntitySnapshot.put(key, be);
                        if (be instanceof RenderDataBlockEntity renderDataBe) {
                            Object renderData = renderDataBe.getRenderData();
                            if (renderData != null) {
                                if (blockEntityRenderData == null) {
                                    blockEntityRenderData = new HashMap<>(4);
                                }
                                blockEntityRenderData.put(key, renderData);
                            }
                        }
                    }
                }

                for (int y = minSecY; y <= maxSecY; ++y) {
                    int sectionIdx = y - minHeightSec;
                    section = sectionIdx >= 0 && sectionIdx < sections.length ? sections[sectionIdx] : null;

                    final int relX = (x - minSecX), relY = (y - minSecY), relZ = (z - minSecZ);
                    final int idx = (relY * RenderRegion.WIDTH + relZ) * RenderRegion.WIDTH + relX;

                    PalettedContainer<BlockState> values = section == null || section.hasOnlyAir() ? null : section.getStates().copy();

                    blockData[idx] = values;

                    SectionPos pos = SectionPos.of(x, y, z);
                    fillSectionDataLayers(lightData, idx, sections, minHeightSec, blockLightListener, skyLightListener, pos);

                    biomeData.getBiomeData(defaultBiome, section, relX, relY, relZ);
                }
            }
        }

        Map<BlockPos, BlockEntity> immutableBeMap = blockEntitySnapshot == null
                ? Map.of()
                : Collections.unmodifiableMap(blockEntitySnapshot);
        Map<BlockPos, Object> immutableRenderDataMap = blockEntityRenderData == null
                ? Map.of()
                : Collections.unmodifiableMap(blockEntityRenderData);

        return new RenderRegion(level, secX, secY, secZ, blockData, lightData, biomeData,
                immutableBeMap, immutableRenderDataMap);
    }

    private Biome getDefaultBiome(Level level) {
        if (this.cachedBiomeLevel != level || this.cachedDefaultBiome == null) {
            this.cachedDefaultBiome = level.registryAccess()
                    .lookupOrThrow(Registries.BIOME)
                    .getOrThrow(Biomes.PLAINS)
                    .value();
            this.cachedBiomeLevel = level;
        }
        return this.cachedDefaultBiome;
    }

    private void fillSectionDataLayers(DataLayer[] flatLightData,
                                       int sectionIdx,
                                       LevelChunkSection[] sections,
                                       int minHeightSec,
                                       LayerLightEventListener blockLightListener,
                                       LayerLightEventListener skyLightListener,
                                       SectionPos pos) {
        int base = sectionIdx << 1;

        DataLayer blockDataLayer = blockLightListener.getDataLayerData(pos);
        if (blockDataLayer == null)
            blockDataLayer = DEFAULT_BLOCK_LIGHT_DATA_LAYER;

        flatLightData[base | BLOCK_LIGHT_ORDINAL] = blockDataLayer;

        DataLayer skyDataLayer;
        if (skyLightListener != null) {
            skyDataLayer = skyLightListener.getDataLayerData(pos);

            if (skyDataLayer == null)
                skyDataLayer = resolveMissingSkyDataLayer(sections, minHeightSec, skyLightListener, pos);
        } else {
            skyDataLayer = null;
        }

        flatLightData[base | SKY_LIGHT_ORDINAL] = skyDataLayer;
    }

    static DataLayer resolveMissingSkyDataLayer(LevelChunkSection[] sections,
                                                int minHeightSec,
                                                LayerLightEventListener skyLightListener,
                                                SectionPos pos) {
        return resolveMissingSkyDataLayer(
                sections.length,
                minHeightSec,
                idx -> {
                    LevelChunkSection sec = sections[idx];
                    return sec != null && !sec.hasOnlyAir();
                },
                skyLightListener,
                pos
        );
    }

    static DataLayer resolveMissingSkyDataLayer(int sectionCount,
                                                int minHeightSec,
                                                IntPredicate hasNonAirSection,
                                                LayerLightEventListener skyLightListener,
                                                SectionPos pos) {
        int curIdx = pos.y() - minHeightSec;
        if (curIdx >= 0 && curIdx < sectionCount && hasNonAirSection.test(curIdx)) {
            return EMPTY_SKY_LIGHT_DATA_LAYER;
        }

        final int maxSkySectionY = minHeightSec + sectionCount;
        for (int sy = pos.y() + 1; sy <= maxSkySectionY; ++sy) {
            DataLayer above = skyLightListener.getDataLayerData(SectionPos.of(pos.x(), sy, pos.z()));
            if (above == null) {
                int sIdx = sy - minHeightSec;
                if (sIdx >= 0 && sIdx < sectionCount && hasNonAirSection.test(sIdx)) {
                    return EMPTY_SKY_LIGHT_DATA_LAYER;
                }
                continue;
            }

            if (above.isEmpty()) {
                return EMPTY_SKY_LIGHT_DATA_LAYER;
            }
            if (above.isDefinitelyFilledWith(15)) {
                return DEFAULT_SKY_LIGHT_DATA_LAYER;
            }

            int first = above.get(0, 0, 0);
            boolean uniform = true;
            for (int lz = 0; lz < 16 && uniform; ++lz) {
                for (int lx = 0; lx < 16; ++lx) {
                    if (above.get(lx, 0, lz) != first) {
                        uniform = false;
                        break;
                    }
                }
            }
            if (uniform) {
                if (first == 0) {
                    return EMPTY_SKY_LIGHT_DATA_LAYER;
                }
                if (first == 15) {
                    return DEFAULT_SKY_LIGHT_DATA_LAYER;
                }
                return new DataLayer(first);
            }

            DataLayer extruded = new DataLayer();
            for (int lz = 0; lz < 16; ++lz) {
                for (int lx = 0; lx < 16; ++lx) {
                    int v = above.get(lx, 0, lz);
                    if (v != 0) {
                        for (int ly = 0; ly < 16; ++ly) {
                            extruded.set(lx, ly, lz, v);
                        }
                    }
                }
            }
            return extruded;
        }

        return DEFAULT_SKY_LIGHT_DATA_LAYER;
    }

    private LevelChunk getLevelChunk(Level level, int x, int z) {
        long l = ChunkPos.asLong(x, z);
        LevelChunk chunk = this.levelChunkCache.getAndMoveToFirst(l);

        if (chunk == null) {
            chunk = level.getChunk(x, z);

            while (levelChunkCache.size() >= MAX_CACHE_ENTRIES) {
                levelChunkCache.removeLast();
            }

            this.levelChunkCache.putAndMoveToFirst(l, chunk);
        }

        return chunk;
    }

    public void remove(int x, int z) {
        levelChunkCache.remove(ChunkPos.asLong(x, z));
    }

    public void clear() {
        this.levelChunkCache.clear();
        this.cachedBiomeLevel = null;
        this.cachedDefaultBiome = null;
    }
}
