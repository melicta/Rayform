package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VoxelSectionDataTest {

    @Test
    void partialOctantTypeMatchesHybridConfigAndEqualsEight() {
        assertEquals(8, HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT);
        assertEquals(HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT, VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT);
    }

    @Test
    void packVoxelPacksNonOverlappingFields() {
        int packed = VoxelSectionData.packVoxel(0xA, 0xD, 0x123456);
        assertEquals(0xA, (packed >>> 28) & 0xF);
        assertEquals(0xD, (packed >>> 24) & 0xF);
        assertEquals(0x123456, packed & 0x00FFFFFF);

        // Overflowing inputs must be masked cleanly without bleeding into neighboring fields.
        int masked = VoxelSectionData.packVoxel(0xFF, 0xFF, 0xFFABCDEF);
        assertEquals(0xF, (masked >>> 28) & 0xF);
        assertEquals(0xF, (masked >>> 24) & 0xF);
        assertEquals(0xABCDEF, masked & 0x00FFFFFF);

        // Partial octant type 8 with zero emission and 8-bit octant mask in low byte.
        int octant = VoxelSectionData.packVoxel(VoxelSectionData.VOXEL_TYPE_PARTIAL_OCTANT, 0, 0x5A);
        assertEquals(8, (octant >>> 28) & 0xF);
        assertEquals(0, (octant >>> 24) & 0xF);
        assertEquals(0x5A, octant & 0x00FFFFFF);
    }

    @Test
    void packAabb24MatchesFullAabbAndWaterBit() {
        assertEquals(0x00FFF000, VoxelSectionData.FULL_AABB);
        assertEquals(VoxelSectionData.FULL_AABB, VoxelSectionData.packAabb24(0, 0, 0, 15, 15, 15));

        int aabb = VoxelSectionData.packAabb24(1, 2, 3, 12, 13, 14);
        assertEquals(1, aabb & 0xF);
        assertEquals(2, (aabb >>> 4) & 0xF);
        assertEquals(3, (aabb >>> 8) & 0xF);
        assertEquals(12, (aabb >>> 12) & 0xF);
        assertEquals(13, (aabb >>> 16) & 0xF);
        assertEquals(14, (aabb >>> 20) & 0xF);
        assertEquals(0, aabb >>> 24, "packAabb24 must fit strictly in 24 bits");

        // Waterlogged/water marker encodes bit 0 on top of FULL_AABB without altering upper bounds.
        int waterAabb = VoxelSectionData.FULL_AABB | 1;
        assertNotEquals(VoxelSectionData.FULL_AABB, waterAabb);
        assertEquals(1, waterAabb & 0x1);
        assertEquals(VoxelSectionData.FULL_AABB, waterAabb & ~1);
    }

    @Test
    void packEmissiveMetaPacksPositionEmissionAndSubOffsetWithoutOverlap() {
        int base = VoxelSectionData.packEmissiveMeta(3, 7, 11, 14);
        assertEquals(3, base & 0xF);
        assertEquals(7, (base >>> 4) & 0xF);
        assertEquals(11, (base >>> 8) & 0xF);
        assertEquals(14, (base >>> 12) & 0xF);
        assertEquals(0, base >>> 16);

        int subBits = (5 << 16) | (6 << 20) | (7 << 24) | (1 << 28);
        // Include stray bits outside 0x1FFF0000 to verify masking preserves lower fields and top bits.
        int withSub = VoxelSectionData.packEmissiveMeta(3, 7, 11, 14, subBits | 0xE000FFFF);
        assertEquals(3, withSub & 0xF);
        assertEquals(7, (withSub >>> 4) & 0xF);
        assertEquals(11, (withSub >>> 8) & 0xF);
        assertEquals(14, (withSub >>> 12) & 0xF);
        assertEquals(5, (withSub >>> 16) & 0xF);
        assertEquals(6, (withSub >>> 20) & 0xF);
        assertEquals(7, (withSub >>> 24) & 0xF);
        assertEquals(1, (withSub >>> 28) & 0x1);
        assertEquals(0, withSub >>> 29);
    }

    @Test
    void packAndUnpackFogParamsRoundTripAndClamp() {
        assertEquals(0, VoxelSectionData.packFogParams(0.0f, 0.0f));
        assertEquals(0.0f, VoxelSectionData.unpackFogStrength(0), 1e-6f);
        assertEquals(0.0f, VoxelSectionData.unpackFogRadius(0), 1e-6f);

        int packed = VoxelSectionData.packFogParams(0.75f, 6.5f);
        assertEquals(0.75f, VoxelSectionData.unpackFogStrength(packed), 1.5f / 255.0f);
        assertEquals(6.5f, VoxelSectionData.unpackFogRadius(packed), 1e-6f);
        assertEquals(0, packed >>> 16, "fogParams must fit strictly in low 16 bits");

        // Negative values clamp to 0; oversized values clamp to max representable.
        int clampedLow = VoxelSectionData.packFogParams(-2.0f, -5.0f);
        assertEquals(0, clampedLow);

        int clampedHigh = VoxelSectionData.packFogParams(10.0f, 500.0f);
        assertEquals(0xFF, clampedHigh & 0xFF);
        assertEquals(0xFF, (clampedHigh >>> 8) & 0xFF);
        assertEquals(1.5f, VoxelSectionData.unpackFogStrength(clampedHigh), 1e-5f);
        assertEquals(127.5f, VoxelSectionData.unpackFogRadius(clampedHigh), 1e-5f);
        assertTrue(VoxelSectionData.unpackFogStrength(clampedHigh) <= 1.5f + 1e-6f);
    }

    @Test
    void emissivePatchSoaPackingAndGettersPreserveGeometryMetadata() {
        assertEquals(1, VoxelSectionData.PATCH_FLAG_PLANAR_ONE_SIDED);
        assertEquals(2, VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED);
        assertEquals(4, VoxelSectionData.PATCH_FLAG_OMNI_SMALL);
        assertEquals(14, VoxelSectionData.PATCH_FLOAT_STRIDE);
        assertEquals(2, VoxelSectionData.PATCH_INT_STRIDE);

        assertFalse(VoxelSectionData.EMPTY.hasPatches());
        assertEquals(0, VoxelSectionData.EMPTY.patchCount());

        // Over-provisioned scratch arrays verify exact trimming on construction.
        float[] patchFloats = new float[3 * VoxelSectionData.PATCH_FLOAT_STRIDE];
        int[] patchInts = new int[3 * VoxelSectionData.PATCH_INT_STRIDE];

        // Patch 0: planar one-sided shifted panel on +X wall (hx=0.5, hy=0.25 -> area=0.5 m^2)
        int f0 = 0;
        patchFloats[f0] = 3.96875f;
        patchFloats[f0 + 1] = 7.5f;
        patchFloats[f0 + 2] = 11.25f;
        patchFloats[f0 + 3] = 1.0f;
        patchFloats[f0 + 4] = 0.0f;
        patchFloats[f0 + 5] = 0.0f;
        patchFloats[f0 + 6] = 0.0f;
        patchFloats[f0 + 7] = 1.0f;
        patchFloats[f0 + 8] = 0.0f;
        patchFloats[f0 + 9] = 0.5f;
        patchFloats[f0 + 10] = 0.25f;
        patchFloats[f0 + 11] = 4.25f;
        patchFloats[f0 + 12] = 0.45f;
        patchFloats[f0 + 13] = 11.5f;
        patchInts[0] = 0xFFAA44;
        patchInts[1] = VoxelSectionData.packPatchMeta(0xABC, 15, VoxelSectionData.PATCH_FLAG_PLANAR_ONE_SIDED);

        // Patch 1: omni small emitter (e.g., torch flame) with masked overflow bits in packPatchMeta
        int f1 = VoxelSectionData.PATCH_FLOAT_STRIDE;
        patchFloats[f1] = 1.5f;
        patchFloats[f1 + 1] = 2.625f;
        patchFloats[f1 + 2] = 14.5f;
        patchFloats[f1 + 3] = 0.0f;
        patchFloats[f1 + 4] = 0.0f;
        patchFloats[f1 + 5] = 0.0f;
        patchFloats[f1 + 6] = 1.0f;
        patchFloats[f1 + 7] = 0.0f;
        patchFloats[f1 + 8] = 0.0f;
        patchFloats[f1 + 9] = 0.125f;
        patchFloats[f1 + 10] = 0.125f;
        patchFloats[f1 + 11] = 1.75f;
        patchFloats[f1 + 12] = 0.20f;
        patchFloats[f1 + 13] = 10.0f;
        patchInts[2] = 0xFF38E0E8; // upper alpha byte must be masked cleanly by patchRgb24
        patchInts[3] = VoxelSectionData.packPatchMeta(0xF123, 0xFF, VoxelSectionData.PATCH_FLAG_OMNI_SMALL | VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED);

        VoxelSectionData sec = new VoxelSectionData(null, null, null, 0, patchFloats, patchInts, 2, true, false);
        assertTrue(sec.hasPatches());
        assertEquals(2, sec.patchCount());
        assertEquals(2 * VoxelSectionData.PATCH_FLOAT_STRIDE, sec.patchFloats.length);
        assertEquals(2 * VoxelSectionData.PATCH_INT_STRIDE, sec.patchInts.length);

        assertEquals(3.96875f, sec.patchLocalPosX(0), 1e-6f);
        assertEquals(7.5f, sec.patchLocalPosY(0), 1e-6f);
        assertEquals(11.25f, sec.patchLocalPosZ(0), 1e-6f);
        assertEquals(1.0f, sec.patchNormalX(0), 1e-6f);
        assertEquals(0.0f, sec.patchNormalY(0), 1e-6f);
        assertEquals(0.0f, sec.patchNormalZ(0), 1e-6f);
        assertEquals(0.0f, sec.patchTangentX(0), 1e-6f);
        assertEquals(1.0f, sec.patchTangentY(0), 1e-6f);
        assertEquals(0.0f, sec.patchTangentZ(0), 1e-6f);
        assertEquals(0.5f, sec.patchHalfExtentX(0), 1e-6f);
        assertEquals(0.25f, sec.patchHalfExtentY(0), 1e-6f);
        assertEquals(0.5f, sec.patchArea(0), 1e-6f);
        assertEquals(4.25f, sec.patchFlux(0), 1e-6f);
        assertEquals(0.45f, sec.patchFogStrength(0), 1e-6f);
        assertEquals(11.5f, sec.patchFogRadius(0), 1e-6f);
        assertEquals(0xFFAA44, sec.patchRgb24(0));
        assertEquals(0xABC, sec.patchBlockLocalIdx(0));
        assertEquals(15, sec.patchEmission(0));
        assertEquals(VoxelSectionData.PATCH_FLAG_PLANAR_ONE_SIDED, sec.patchFlags(0));

        assertEquals(1.5f, sec.patchLocalPosX(1), 1e-6f);
        assertEquals(2.625f, sec.patchLocalPosY(1), 1e-6f);
        assertEquals(14.5f, sec.patchLocalPosZ(1), 1e-6f);
        assertEquals(0.0625f, sec.patchArea(1), 1e-6f);
        assertEquals(1.75f, sec.patchFlux(1), 1e-6f);
        assertEquals(0x38E0E8, sec.patchRgb24(1));
        assertEquals(0x123, sec.patchBlockLocalIdx(1));
        assertEquals(0xF, sec.patchEmission(1));
        assertEquals(VoxelSectionData.PATCH_FLAG_OMNI_SMALL | VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED, sec.patchFlags(1));

        long emGenBefore = VoxelSectionData.getEmissiveChangeGeneration();
        VoxelSectionData.notifySectionChanged(VoxelSectionData.EMPTY, sec);
        assertTrue(VoxelSectionData.getEmissiveChangeGeneration() > emGenBefore,
                "Patch-only section updates must bump emissive change generation");
    }

    @Test
    void packEmissiveVoxelAuxEncodesSixBitFaceMaskAndValidBit() {
        assertEquals(0x40, VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT);
        assertEquals(0x3F, VoxelSectionData.FACE_MASK_ALL);

        // Legacy entries without valid bit (0x40) default to all 6 faces lit.
        assertEquals(VoxelSectionData.FACE_MASK_ALL, VoxelSectionData.unpackEmissiveFaceMask(0));
        assertEquals(VoxelSectionData.FACE_MASK_ALL, VoxelSectionData.unpackEmissiveFaceMask(VoxelSectionData.FULL_AABB));

        int allSingleFaces = VoxelSectionData.FACE_MASK_POS_X
                | VoxelSectionData.FACE_MASK_NEG_X
                | VoxelSectionData.FACE_MASK_POS_Y
                | VoxelSectionData.FACE_MASK_NEG_Y
                | VoxelSectionData.FACE_MASK_POS_Z
                | VoxelSectionData.FACE_MASK_NEG_Z;
        assertEquals(VoxelSectionData.FACE_MASK_ALL, allSingleFaces);

        int[] masks = {
                0,
                VoxelSectionData.FACE_MASK_POS_X,
                VoxelSectionData.FACE_MASK_NEG_X,
                VoxelSectionData.FACE_MASK_POS_Y,
                VoxelSectionData.FACE_MASK_NEG_Y,
                VoxelSectionData.FACE_MASK_POS_Z,
                VoxelSectionData.FACE_MASK_NEG_Z,
                VoxelSectionData.FACE_MASK_POS_X | VoxelSectionData.FACE_MASK_NEG_Z,
                VoxelSectionData.FACE_MASK_ALL
        };
        for (int mask : masks) {
            int subInfo = 0x15A5A;
            int aux = VoxelSectionData.packEmissiveVoxelAux(mask, subInfo);
            assertEquals(VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT, aux & VoxelSectionData.EMISSIVE_FACE_MASK_VALID_BIT,
                    "Valid bit 0x40 must always be set");
            assertEquals(mask, VoxelSectionData.unpackEmissiveFaceMask(aux));
            assertEquals(subInfo, (aux >>> 7) & 0x1FFFF);
            assertEquals(0, aux >>> 24, "packEmissiveVoxelAux must fit strictly in 24 bits");
        }
    }
}
