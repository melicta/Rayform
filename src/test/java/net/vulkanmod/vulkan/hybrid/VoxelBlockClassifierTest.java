package net.vulkanmod.vulkan.hybrid;

import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VoxelBlockClassifierTest {

    @BeforeAll
    static void bootstrapRegistries() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
    }

    @Test
    void clearCacheEvictsStateAndStaticColorCachesAndAdvancesEpoch() throws Exception {
        Field stateCacheField = VoxelBlockClassifier.class.getDeclaredField("STATE_CACHE");
        stateCacheField.setAccessible(true);
        Field staticColorCacheField = VoxelBlockClassifier.class.getDeclaredField("STATIC_COLOR_CACHE");
        staticColorCacheField.setAccessible(true);
        Field epochField = VoxelBlockClassifier.class.getDeclaredField("cacheEpoch");
        epochField.setAccessible(true);

        BlockState stone = Blocks.STONE.defaultBlockState();
        int packedBefore = VoxelBlockClassifier.classifyAndPack(stone, stone.getFluidState(), null, BlockPos.ZERO);
        assertEquals(HybridConfig.VOXEL_TYPE_SOLID, (packedBefore >>> 28) & 0xF);

        Object stateCacheBefore = stateCacheField.get(null);
        Map<?, ?> colorCache = (Map<?, ?>) staticColorCacheField.get(null);
        int epochBefore = epochField.getInt(null);

        assertNotNull(stateCacheBefore, "classifyAndPack must populate STATE_CACHE");
        assertFalse(colorCache.isEmpty(), "classifyAndPack must populate STATIC_COLOR_CACHE");

        VoxelBlockClassifier.clearCache();

        assertNull(stateCacheField.get(null), "clearCache() must evict STATE_CACHE");
        assertTrue(colorCache.isEmpty(), "clearCache() must evict STATIC_COLOR_CACHE");
        assertEquals(epochBefore + 1, epochField.getInt(null), "clearCache() must increment cacheEpoch");

        // Re-classifying after clearCache() must repopulate cleanly with identical voxel encoding.
        int packedAfter = VoxelBlockClassifier.classifyAndPack(stone, stone.getFluidState(), null, BlockPos.ZERO);
        assertEquals(packedBefore, packedAfter);
        assertNotNull(stateCacheField.get(null), "classifyAndPack after clearCache() must repopulate STATE_CACHE");
    }

    @Test
    void computeEmissiveSubBitsSpansFullFaceRangeWithoutLegacyClamping() throws Exception {
        Method compute = VoxelBlockClassifier.class.getDeclaredMethod("computeEmissiveSubBits", AABB.class);
        compute.setAccessible(true);

        // West thin 1/16 panel: fx = 0.03125 -> subX = 0 (legacy [0.18, 0.82] clamping would force subX = 2)
        int west = (int) compute.invoke(null, new AABB(0.0, 0.0, 0.0, 0.0625, 1.0, 1.0));
        assertEquals(0, (west >>> 16) & 0xF, "West thin panel must sit at subX=0 (0.03125)");
        assertEquals(1, (west >>> 28) & 0x1, "hasSub flag must be set");
        assertEquals(0, west >>> 29);

        // East thin 1/16 panel: fx = 0.96875 -> subX = 15 (legacy [0.18, 0.82] clamping would force subX = 13)
        int east = (int) compute.invoke(null, new AABB(0.9375, 0.0, 0.0, 1.0, 1.0, 1.0));
        assertEquals(15, (east >>> 16) & 0xF, "East thin panel must sit at subX=15 (0.96875)");
        assertEquals(1, (east >>> 28) & 0x1);

        // North thin 1/16 panel: fz = 0.03125 -> subZ = 0
        int north = (int) compute.invoke(null, new AABB(0.0, 0.0, 0.0, 1.0, 1.0, 0.0625));
        assertEquals(0, (north >>> 24) & 0xF, "North thin panel must sit at subZ=0 (0.03125)");

        // South thin 1/16 panel: fz = 0.96875 -> subZ = 15
        int south = (int) compute.invoke(null, new AABB(0.0, 0.0, 0.9375, 1.0, 1.0, 1.0));
        assertEquals(15, (south >>> 24) & 0xF, "South thin panel must sit at subZ=15 (0.96875)");

        // Floor thin 1/16 panel: fy = 0.0 + 0.0625 * 0.68 = 0.0425 -> subY = 0
        int floor = (int) compute.invoke(null, new AABB(0.0, 0.0, 0.0, 1.0, 0.0625, 1.0));
        assertEquals(0, (floor >>> 20) & 0xF, "Floor thin panel must sit at subY=0");

        // Ceiling thin 1/16 panel: fy = 0.9375 + 0.0625 * 0.68 = 0.98 -> clamped to 0.96875 -> subY = 15
        int ceiling = (int) compute.invoke(null, new AABB(0.0, 0.9375, 0.0, 1.0, 1.0, 1.0));
        assertEquals(15, (ceiling >>> 20) & 0xF, "Ceiling thin panel must sit at subY=15 (0.96875)");

        // Centered cube remains centered in XZ
        int center = (int) compute.invoke(null, new AABB(0.25, 0.25, 0.25, 0.75, 0.75, 0.75));
        assertEquals(8, (center >>> 16) & 0xF);
        assertEquals(9, (center >>> 20) & 0xF);
        assertEquals(8, (center >>> 24) & 0xF);
    }

    @Test
    void computeFluxDerivedFogParamsScalesWithEmissionAndAreaForModdedEmissives() {
        assertEquals(0, VoxelBlockClassifier.computeFluxDerivedFogParams(0, 1.0f));
        assertEquals(0, VoxelBlockClassifier.computeFluxDerivedFogParams(1, 1.0f));

        int lowEm = VoxelBlockClassifier.computeFluxDerivedFogParams(5, 0.5f);
        int midEm = VoxelBlockClassifier.computeFluxDerivedFogParams(10, 0.5f);
        int highEm = VoxelBlockClassifier.computeFluxDerivedFogParams(15, 0.5f);
        assertTrue(lowEm > 0 && midEm > 0 && highEm > 0, "Modded emissives with emission >= 2 must produce non-zero fog");

        float sLow = VoxelSectionData.unpackFogStrength(lowEm);
        float sMid = VoxelSectionData.unpackFogStrength(midEm);
        float sHigh = VoxelSectionData.unpackFogStrength(highEm);
        float rLow = VoxelSectionData.unpackFogRadius(lowEm);
        float rMid = VoxelSectionData.unpackFogRadius(midEm);
        float rHigh = VoxelSectionData.unpackFogRadius(highEm);

        assertTrue(sLow < sMid && sMid < sHigh, "Fog strength must increase monotonically with emission");
        assertTrue(rLow < rMid && rMid < rHigh, "Fog radius must increase monotonically with emission");

        int smallArea = VoxelBlockClassifier.computeFluxDerivedFogParams(15, 0.08f);
        int fullArea = VoxelBlockClassifier.computeFluxDerivedFogParams(15, 1.0f);
        assertTrue(VoxelSectionData.unpackFogStrength(fullArea) > VoxelSectionData.unpackFogStrength(smallArea),
                "Larger emitting patch area must yield stronger flux-derived fog");
        assertTrue(VoxelSectionData.unpackFogRadius(fullArea) > VoxelSectionData.unpackFogRadius(smallArea),
                "Larger emitting patch area must yield wider flux-derived fog radius");

        // Extreme values clamp cleanly inside physical bounds.
        int extreme = VoxelBlockClassifier.computeFluxDerivedFogParams(99, 100.0f);
        assertTrue(VoxelSectionData.unpackFogStrength(extreme) <= 0.85f + 0.01f);
        assertTrue(VoxelSectionData.unpackFogRadius(extreme) <= 16.0f + 0.5f);
    }

    @Test
    void packEmissiveVoxelAuxEncodesAllSixCardinalFacesCleanly() {
        int[] cardinalFaces = {
                VoxelSectionData.FACE_MASK_POS_X,
                VoxelSectionData.FACE_MASK_NEG_X,
                VoxelSectionData.FACE_MASK_POS_Y,
                VoxelSectionData.FACE_MASK_NEG_Y,
                VoxelSectionData.FACE_MASK_POS_Z,
                VoxelSectionData.FACE_MASK_NEG_Z
        };

        int combined = 0;
        for (int i = 0; i < cardinalFaces.length; i++) {
            int face = cardinalFaces[i];
            assertEquals(1 << i, face, "Cardinal face mask bit " + i + " must match GLSL isVoxelEmissiveFaceLit order");
            combined |= face;

            int aux = VoxelSectionData.packEmissiveVoxelAux(face, i + 1);
            assertEquals(face, VoxelSectionData.unpackEmissiveFaceMask(aux));
            assertEquals(VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT, aux & VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT);
            assertEquals(i + 1, (aux >>> 7) & 0x1FFFF);
            assertEquals(0, aux >>> 24);
        }
        assertEquals(VoxelSectionData.FACE_MASK_ALL, combined);
    }
}
