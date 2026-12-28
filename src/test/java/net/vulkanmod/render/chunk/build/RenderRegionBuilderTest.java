package net.vulkanmod.render.chunk.build;

import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.chunk.DataLayer;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.lighting.LayerLightEventListener;
import org.junit.jupiter.api.Test;

import java.util.HashMap;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

class RenderRegionBuilderTest {

    private static final int MIN_HEIGHT_SEC = -4;
    private static final int SECTION_COUNT = 24; // Y = -64 .. 319

    private static final class MapSkyLightListener implements LayerLightEventListener {
        private final Map<SectionPos, DataLayer> layers = new HashMap<>();

        MapSkyLightListener put(int secX, int secY, int secZ, DataLayer layer) {
            layers.put(SectionPos.of(secX, secY, secZ), layer);
            return this;
        }

        @Override
        public DataLayer getDataLayerData(SectionPos pos) {
            return layers.get(pos);
        }

        @Override
        public int getLightValue(BlockPos pos) {
            DataLayer layer = layers.get(SectionPos.of(pos));
            if (layer == null) {
                return 0;
            }
            return layer.get(pos.getX() & 15, pos.getY() & 15, pos.getZ() & 15);
        }

        @Override
        public void checkBlock(BlockPos pos) {
        }

        @Override
        public boolean hasLightWork() {
            return false;
        }

        @Override
        public int runLightUpdates() {
            return 0;
        }

        @Override
        public void updateSectionStatus(SectionPos pos, boolean isEmpty) {
        }

        @Override
        public void setLightEnabled(net.minecraft.world.level.ChunkPos pos, boolean enabled) {
        }

        @Override
        public void propagateLightSources(net.minecraft.world.level.ChunkPos pos) {
        }
    }

    private static void assertUniformSky(DataLayer layer, int expected, String label) {
        for (int ly = 0; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                for (int lx = 0; lx < 16; ++lx) {
                    assertEquals(expected, layer.get(lx, ly, lz),
                            label + " mismatch at (" + lx + "," + ly + "," + lz + ")");
                }
            }
        }
    }

    @Test
    void nonAirUndergroundSectionWithNullSkyLayerNeverInheritsOpenSkyAbove() {
        // Solid cave wall at secY = 0 (idx 4), solid rock up to surface secY = 4, open sky DataLayer(15) at secY = 5.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        for (int sy = MIN_HEIGHT_SEC; sy <= 4; ++sy) {
            nonAir[sy - MIN_HEIGHT_SEC] = true;
        }
        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 5, 0, new DataLayer(15));

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 0, 0));

        assertUniformSky(resolved, 0, "underground non-air section must stay dark");
    }

    @Test
    void airCaveSectionStopsAtUnlitSolidStoneRoofInsteadOfWalkingToSky() {
        // Giant cave air section at secY = 0 (air), solid unlit stone roof at secY = 1..3 (skyDataLayer == null),
        // and full open sky DataLayer(15) at secY = 5.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        nonAir[1 - MIN_HEIGHT_SEC] = true;
        nonAir[2 - MIN_HEIGHT_SEC] = true;
        nonAir[3 - MIN_HEIGHT_SEC] = true;
        nonAir[4 - MIN_HEIGHT_SEC] = true;

        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 5, 0, new DataLayer(15));

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 0, 0));

        assertUniformSky(resolved, 0, "air cave below unlit stone roof must stay dark");
    }

    @Test
    void airCaveSectionBelowSurfaceSectionWithDarkBottomSliceStaysDark() {
        // Air cave at secY = 3 directly below a surface section at secY = 4 whose bottom slice (y=0) is 0
        // and top slices (y=8..15) are sunlit 15.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        nonAir[4 - MIN_HEIGHT_SEC] = true;

        DataLayer surfaceLayer = new DataLayer(0);
        for (int ly = 8; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                for (int lx = 0; lx < 16; ++lx) {
                    surfaceLayer.set(lx, ly, lz, 15);
                }
            }
        }
        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 4, 0, surfaceLayer)
                .put(0, 5, 0, new DataLayer(15));

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 3, 0));

        assertUniformSky(resolved, 0, "air cave under surface section with dark y=0 slice must stay dark");
    }

    @Test
    void openAirSectionAboveAllTerrainResolvesToFullSkyLight() {
        // Terrain exists only up to secY = 4; secY = 8 has only air above and no allocated sky layers.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        for (int sy = MIN_HEIGHT_SEC; sy <= 4; ++sy) {
            nonAir[sy - MIN_HEIGHT_SEC] = true;
        }
        MapSkyLightListener listener = new MapSkyLightListener();

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 8, 0));

        assertUniformSky(resolved, 15, "open air section above all terrain must receive skylight 15");
    }

    @Test
    void airSectionBelowOpenSkyLayerWithOnlyAirBetweenInheritsFullSky() {
        // Pure air from secY = 5..10; DataLayer(15) at secY = 10.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        nonAir[4 - MIN_HEIGHT_SEC] = true;

        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 10, 0, new DataLayer(15));

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 5, 0));

        assertUniformSky(resolved, 15, "open air section below DataLayer(15) must inherit skylight 15");
    }

    @Test
    void airSectionBelowMixedOverhangExtrudesBottomSliceVertically() {
        // Air section at secY = 5 directly under overhang at secY = 6 with mixed y=0 sky values.
        boolean[] nonAir = new boolean[SECTION_COUNT];
        nonAir[6 - MIN_HEIGHT_SEC] = true;

        DataLayer overhang = new DataLayer(0);
        for (int lz = 0; lz < 16; ++lz) {
            for (int lx = 0; lx < 16; ++lx) {
                int v = (lx < 4) ? 0 : (lx < 10 ? 10 : 15);
                overhang.set(lx, 0, lz, v);
                // Put distinct values on y=1..15 to prove only y=0 is extruded.
                overhang.set(lx, 1, lz, 15);
            }
        }
        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 6, 0, overhang);

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 5, 0));

        for (int ly = 0; ly < 16; ++ly) {
            for (int lz = 0; lz < 16; ++lz) {
                for (int lx = 0; lx < 16; ++lx) {
                    int expected = (lx < 4) ? 0 : (lx < 10 ? 10 : 15);
                    assertEquals(expected, resolved.get(lx, ly, lz),
                            "extruded overhang mismatch at (" + lx + "," + ly + "," + lz + ")");
                }
            }
        }
    }

    @Test
    void airSectionBelowUniformPartialSkyLayerReturnsUniformValue() {
        boolean[] nonAir = new boolean[SECTION_COUNT];
        nonAir[6 - MIN_HEIGHT_SEC] = true;

        DataLayer partial = new DataLayer(7);
        MapSkyLightListener listener = new MapSkyLightListener()
                .put(0, 6, 0, partial);

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                SECTION_COUNT, MIN_HEIGHT_SEC, idx -> nonAir[idx], listener, SectionPos.of(0, 5, 0));

        assertUniformSky(resolved, 7, "air section under uniform partial sky layer must return 7");
    }

    @Test
    void sectionArrayOverloadDelegatesCleanlyForAllAirColumn() {
        LevelChunkSection[] allNullAir = new LevelChunkSection[SECTION_COUNT];
        MapSkyLightListener listener = new MapSkyLightListener();

        DataLayer resolved = RenderRegionBuilder.resolveMissingSkyDataLayer(
                allNullAir, MIN_HEIGHT_SEC, listener, SectionPos.of(0, 5, 0));

        assertUniformSky(resolved, 15, "all-air LevelChunkSection[] overload must return 15");
    }
}
