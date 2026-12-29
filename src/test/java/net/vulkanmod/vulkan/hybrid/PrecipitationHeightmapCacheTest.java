package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PrecipitationHeightmapCacheTest {

    @Test
    void packAndUnpackCellRoundTripsSignedSurfaceYAndFlags() {
        assertEquals(128, PrecipitationHeightmapCache.HM_SIZE);
        assertEquals(8, PrecipitationHeightmapCache.HM_CHUNKS);
        assertEquals(128 * 128 * 4, PrecipitationHeightmapCache.HM_BYTES);

        int[] surfaceYs = {-32768, -2048, -64, -1, 0, 1, 63, 64, 128, 320, 32767};
        for (int y : surfaceYs) {
            int rainDry = PrecipitationHeightmapCache.packCell(y, true, false);
            assertEquals(y, PrecipitationHeightmapCache.unpackSurfaceY(rainDry), "Y=" + y);
            assertTrue(PrecipitationHeightmapCache.unpackAllowsRain(rainDry));
            assertFalse(PrecipitationHeightmapCache.unpackIsWater(rainDry));

            int rainWater = PrecipitationHeightmapCache.packCell(y, true, true);
            assertEquals(y, PrecipitationHeightmapCache.unpackSurfaceY(rainWater), "Y=" + y);
            assertTrue(PrecipitationHeightmapCache.unpackAllowsRain(rainWater));
            assertTrue(PrecipitationHeightmapCache.unpackIsWater(rainWater));

            // When rain is disallowed, packCell intentionally clears both rain and water flags.
            int noRainDry = PrecipitationHeightmapCache.packCell(y, false, false);
            assertEquals(y, PrecipitationHeightmapCache.unpackSurfaceY(noRainDry), "Y=" + y);
            assertFalse(PrecipitationHeightmapCache.unpackAllowsRain(noRainDry));
            assertFalse(PrecipitationHeightmapCache.unpackIsWater(noRainDry));

            int noRainWater = PrecipitationHeightmapCache.packCell(y, false, true);
            assertEquals(y, PrecipitationHeightmapCache.unpackSurfaceY(noRainWater), "Y=" + y);
            assertFalse(PrecipitationHeightmapCache.unpackAllowsRain(noRainWater));
            assertFalse(PrecipitationHeightmapCache.unpackIsWater(noRainWater));
        }
    }

    @Test
    void toroidalSlotWrapsCleanlyAcrossNegativeAndPositiveChunkCoords() {
        int[][] origins = {
                {0, 0},
                {-4, -3},
                {-8, -8},
                {-1003, -519},
                {1021, -777},
                {-99999, 88888}
        };
        for (int[] origin : origins) {
            int ox = origin[0];
            int oz = origin[1];
            Set<Integer> seenSlots = new HashSet<>(64);
            for (int dz = 0; dz < PrecipitationHeightmapCache.HM_CHUNKS; dz++) {
                for (int dx = 0; dx < PrecipitationHeightmapCache.HM_CHUNKS; dx++) {
                    int cx = ox + dx;
                    int cz = oz + dz;
                    int slot = PrecipitationHeightmapCache.toroidalSlot(cx, cz);
                    assertTrue(slot >= 0 && slot < 64, "Slot out of [0,63] for (" + cx + "," + cz + "): " + slot);
                    assertTrue(seenSlots.add(slot), "Duplicate toroidal slot " + slot + " in 8x8 window at (" + ox + "," + oz + ")");

                    // Exact 8-chunk periodicity in both negative and positive directions.
                    assertEquals(slot, PrecipitationHeightmapCache.toroidalSlot(cx + 8, cz));
                    assertEquals(slot, PrecipitationHeightmapCache.toroidalSlot(cx - 8, cz));
                    assertEquals(slot, PrecipitationHeightmapCache.toroidalSlot(cx, cz + 8));
                    assertEquals(slot, PrecipitationHeightmapCache.toroidalSlot(cx, cz - 8));
                }
            }
            assertEquals(64, seenSlots.size(), "Every 8x8 chunk window must cover all 64 toroidal slots");
        }

        // Extreme int boundaries stay within [0, 63]
        int minSlot = PrecipitationHeightmapCache.toroidalSlot(Integer.MIN_VALUE, Integer.MIN_VALUE);
        int maxSlot = PrecipitationHeightmapCache.toroidalSlot(Integer.MAX_VALUE, Integer.MAX_VALUE);
        assertEquals(0, minSlot);
        assertEquals(63, maxSlot);
    }

    @Test
    void chunkKeyDistinguishesNegativeAndPositiveCoordinatesWithoutSignBleed() {
        Set<Long> keys = new HashSet<>();
        int[] coords = {Integer.MIN_VALUE, -100000, -9, -8, -1, 0, 1, 8, 9, 100000, Integer.MAX_VALUE};
        for (int cx : coords) {
            for (int cz : coords) {
                long key = PrecipitationHeightmapCache.chunkKey(cx, cz);
                assertTrue(keys.add(key), "Collision for chunkKey(" + cx + ", " + cz + ")");
                assertEquals(cx, (int) (key >> 32), "Upper 32 bits must preserve chunkX for (" + cx + ", " + cz + ")");
                assertEquals(cz, (int) key, "Lower 32 bits must preserve chunkZ for (" + cx + ", " + cz + ")");
            }
        }
        assertNotEquals(
                PrecipitationHeightmapCache.chunkKey(0, -1),
                PrecipitationHeightmapCache.chunkKey(-1, -1),
                "Negative chunkZ must not sign-extend into chunkX"
        );
    }

    @Test
    void spiralOrderCoversAll64ChunksCenterOut() {
        int[] spiral = PrecipitationHeightmapCache.copySpiralOrder();
        assertEquals(64, spiral.length);

        Set<Integer> seen = new HashSet<>(64);
        int prevDistSq = -1;
        for (int entry : spiral) {
            assertTrue(entry >= 0 && entry < 64);
            assertTrue(seen.add(entry), "Spiral order must be a bijection over 0..63");
            int cx = entry & 7;
            int cz = (entry >> 3) & 7;
            int dx = cx * 2 - 7;
            int dz = cz * 2 - 7;
            int distSq = dx * dx + dz * dz;
            assertTrue(distSq >= prevDistSq, "Spiral order must be monotonically non-decreasing from center");
            prevDistSq = distSq;
        }
        assertEquals(64, seen.size());
    }
}
