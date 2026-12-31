package net.vulkanmod.vulkan.hybrid;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Immutable CPU-side 16x16x16 voxel payload, legacy emissive block list, and geometry-aware
 * oriented {@code EmissivePatch} arrays produced on worker threads during {@code BuildTask.compile}
 * and attached to {@code RenderSection}.
 */
public final class VoxelSectionData {

    private static final AtomicLong REVISION_GEN = new AtomicLong(1L);
    public static final AtomicLong VOXEL_CHANGE_GEN = new AtomicLong();
    private static final AtomicLong EMISSIVE_CHANGE_GEN = new AtomicLong(1L);
    private static final int[] EMPTY_EMISSIVES = new int[0];
    private static final float[] EMPTY_PATCH_FLOATS = new float[0];
    private static final int[] EMPTY_PATCH_INTS = new int[0];

    public static final int VOXELS_PER_SECTION = 16 * 16 * 16;
    public static final int SKY_COLUMN_COUNT = 16 * 16;
    public static final int SOLID_CEILING_VTYPE_MASK = 0x132; // matches volumetric_composite.comp (vtypes 1, 4, 5, 8)
    public static final int DENSE_VOXEL_RETAIN_RADIUS_CHUNKS = 8;
    public static final int DENSE_VOXEL_EVICT_RADIUS_CHUNKS = 10;
    public static final int FULL_AABB = 0x00FFF000;
    public static final int VOXEL_TYPE_PARTIAL_OCTANT = HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT;

    // 6-bit cardinal emissive face mask packed into low bits of uVoxelOccupancy for VOXEL_TYPE_EMISSIVE (4)
    // (bits 0..5 = faceMask6, bit 6 = valid flag distinguishing from FULL_AABB, bits 7..23 = sub-info).
    public static final int FACE_MASK_POS_X = 1 << 0; // +X (East)
    public static final int FACE_MASK_NEG_X = 1 << 1; // -X (West)
    public static final int FACE_MASK_POS_Y = 1 << 2; // +Y (Up)
    public static final int FACE_MASK_NEG_Y = 1 << 3; // -Y (Down)
    public static final int FACE_MASK_POS_Z = 1 << 4; // +Z (South)
    public static final int FACE_MASK_NEG_Z = 1 << 5; // -Z (North)
    public static final int FACE_MASK_ALL = 0x3F;
    public static final int EMISSIVE_FACE_MASK_VALID_BIT = 1 << 6;

    // Geometry-aware EmissivePatch flags (matches GPU EmissiveLightPatch bitfield)
    public static final int PATCH_FLAG_PLANAR_ONE_SIDED = 1;
    public static final int PATCH_FLAG_DOUBLE_SIDED = 2;
    public static final int PATCH_FLAG_OMNI_SMALL = 4;

    /**
     * Stride in {@link #patchFloats} per {@code EmissivePatch}:
     * {@code [0..2]=localPosXYZ (section-local 0..16), [3..5]=normalXYZ (0 for omni),
     * [6..8]=tangentXYZ, [9]=hx, [10]=hy, [11]=flux, [12]=fogStrength, [13]=fogRadius}.
     */
    public static final int PATCH_FLOAT_STRIDE = 14;

    /**
     * Stride in {@link #patchInts} per {@code EmissivePatch}:
     * {@code [0]=rgb24 (sRGB 0xRRGGBB),
     * [1]=(blockLocalIdx & 0xFFF) | ((emission & 0xF) << 12) | ((flags & 0xFF) << 16)}.
     */
    public static final int PATCH_INT_STRIDE = 2;

    /** Shared zero-allocation singleton for empty air sections (revision = 1L, distinct from 0L/-1L). */
    public static final VoxelSectionData EMPTY = new VoxelSectionData(null, null, null, 0, false, false);

    /**
     * Atomic immutable bundle of the optional dense per-section voxel arrays so eviction
     * ({@link #evictDenseData()}) and lazy re-population ({@link #setDenseData}) publish
     * {@code voxelData}, {@code aabbData}, and {@code skyColumnMask} together without tearing.
     */
    private static final class DensePayload {
        final int[] voxelData;
        final int[] aabbData;
        final short[] skyColumnMask;

        DensePayload(int[] voxelData, int[] aabbData, short[] skyColumnMask) {
            this.voxelData = voxelData;
            this.aabbData = aabbData;
            this.skyColumnMask = skyColumnMask;
        }
    }

    /**
     * Optional dense 16x16x16 voxel payload + precomputed 16x16 sky-column opacity bitmask.
     * Retained only within {@value #DENSE_VOXEL_RETAIN_RADIUS_CHUNKS} chunks of the camera and
     * evicted beyond {@value #DENSE_VOXEL_EVICT_RADIUS_CHUNKS} chunks to eliminate ~800 MiB-1.1 GiB
     * of Old-Gen heap bloat at RD=32 while preserving compact emissive patches on distant sections.
     */
    private volatile DensePayload densePayload;

    /**
     * Legacy-compatible compact emissive triples (3 ints per emissive entry):
     * {@code [3*i+0] = lx | (ly << 4) | (lz << 8) | (emission << 12) | (subX << 16) | (subY << 20) | (subZ << 24) | (hasSub << 28)},
     * {@code [3*i+1] = rgb24},
     * {@code [3*i+2] = fogParams (low 8 bits quantized strength 0..1.5, next 8 bits radius in half-blocks)}.
     */
    public final int[] packedEmissives;

    /**
     * Zero-GC compact float payload for geometry-aware oriented {@code EmissivePatch}es
     * ({@value #PATCH_FLOAT_STRIDE} floats per patch).
     */
    public final float[] patchFloats;

    /**
     * Zero-GC compact int payload for geometry-aware oriented {@code EmissivePatch}es
     * ({@value #PATCH_INT_STRIDE} ints per patch).
     */
    public final int[] patchInts;

    public final boolean nonEmpty;
    public final boolean hasColoredGlass;
    public final long revision;

    public VoxelSectionData(int[] voxelData, int[] packedEmissives, int emissiveIntCount, boolean nonEmpty) {
        this(voxelData, null, packedEmissives, emissiveIntCount, nonEmpty, false);
    }

    public VoxelSectionData(int[] voxelData, int[] aabbData, int[] packedEmissives, int emissiveIntCount, boolean nonEmpty) {
        this(voxelData, aabbData, packedEmissives, emissiveIntCount, nonEmpty, false);
    }

    public VoxelSectionData(
            int[] voxelData,
            int[] aabbData,
            int[] packedEmissives,
            int emissiveIntCount,
            boolean nonEmpty,
            boolean hasColoredGlass
    ) {
        this(voxelData, aabbData, packedEmissives, emissiveIntCount, null, null, 0, nonEmpty, hasColoredGlass);
    }

    public VoxelSectionData(
            int[] voxelData,
            int[] aabbData,
            int[] packedEmissives,
            int emissiveIntCount,
            float[] patchFloats,
            int[] patchInts,
            int patchCount,
            boolean nonEmpty,
            boolean hasColoredGlass
    ) {
        this(voxelData, aabbData, null, packedEmissives, emissiveIntCount,
                patchFloats, patchInts, patchCount, nonEmpty, hasColoredGlass);
    }

    public VoxelSectionData(
            int[] voxelData,
            int[] aabbData,
            short[] skyColumnMask,
            int[] packedEmissives,
            int emissiveIntCount,
            float[] patchFloats,
            int[] patchInts,
            int patchCount,
            boolean nonEmpty,
            boolean hasColoredGlass
    ) {
        if (voxelData != null) {
            short[] mask = (skyColumnMask != null) ? skyColumnMask : computeSkyColumnMask(voxelData);
            this.densePayload = new DensePayload(voxelData, aabbData, mask);
        } else {
            this.densePayload = null;
        }
        if (emissiveIntCount > 0 && packedEmissives != null) {
            if (packedEmissives.length == emissiveIntCount) {
                this.packedEmissives = packedEmissives;
            } else {
                this.packedEmissives = new int[emissiveIntCount];
                System.arraycopy(packedEmissives, 0, this.packedEmissives, 0, emissiveIntCount);
            }
        } else {
            this.packedEmissives = EMPTY_EMISSIVES;
        }

        int floatCount = patchCount * PATCH_FLOAT_STRIDE;
        int intCount = patchCount * PATCH_INT_STRIDE;
        if (patchCount > 0 && patchFloats != null && patchInts != null
                && patchFloats.length >= floatCount && patchInts.length >= intCount) {
            if (patchFloats.length == floatCount) {
                this.patchFloats = patchFloats;
            } else {
                this.patchFloats = new float[floatCount];
                System.arraycopy(patchFloats, 0, this.patchFloats, 0, floatCount);
            }
            if (patchInts.length == intCount) {
                this.patchInts = patchInts;
            } else {
                this.patchInts = new int[intCount];
                System.arraycopy(patchInts, 0, this.patchInts, 0, intCount);
            }
        } else {
            this.patchFloats = EMPTY_PATCH_FLOATS;
            this.patchInts = EMPTY_PATCH_INTS;
        }

        this.nonEmpty = nonEmpty;
        this.hasColoredGlass = hasColoredGlass;
        this.revision = REVISION_GEN.getAndIncrement();
    }

    public static void notifySectionChanged() {
        VOXEL_CHANGE_GEN.incrementAndGet();
        EMISSIVE_CHANGE_GEN.incrementAndGet();
    }

    public static void notifySectionChanged(VoxelSectionData prev, VoxelSectionData next) {
        VOXEL_CHANGE_GEN.incrementAndGet();
        if ((prev != null && (prev.emissiveCount() > 0 || prev.patchCount() > 0))
                || (next != null && (next.emissiveCount() > 0 || next.patchCount() > 0))) {
            EMISSIVE_CHANGE_GEN.incrementAndGet();
        }
    }

    public static void notifyEmissiveChanged() {
        EMISSIVE_CHANGE_GEN.incrementAndGet();
    }

    public static long getVoxelChangeGeneration() {
        return VOXEL_CHANGE_GEN.get();
    }

    public static long getEmissiveChangeGeneration() {
        return EMISSIVE_CHANGE_GEN.get();
    }

    public boolean hasDenseData() {
        DensePayload payload = this.densePayload;
        return payload != null && payload.voxelData != null;
    }

    public int[] getVoxelData() {
        DensePayload payload = this.densePayload;
        return payload != null ? payload.voxelData : null;
    }

    public int[] getAabbData() {
        DensePayload payload = this.densePayload;
        return payload != null ? payload.aabbData : null;
    }

    public short[] getSkyColumnMask() {
        DensePayload payload = this.densePayload;
        return payload != null ? payload.skyColumnMask : null;
    }

    /**
     * Releases dense 16x16x16 voxel + AABB + sky-column arrays while preserving compact emissives,
     * oriented patches, {@link #nonEmpty}, {@link #hasColoredGlass}, and {@link #revision}.
     */
    public void evictDenseData() {
        this.densePayload = null;
    }

    /**
     * Atomically attaches dense 16x16x16 voxel arrays and precomputed sky-column bitmask
     * (used during lazy re-extraction when a distant/evicted section enters the 8x8x8 GPU window).
     */
    public void setDenseData(int[] voxelData, int[] aabbData, short[] skyColumnMask) {
        if (voxelData == null) {
            this.densePayload = null;
            return;
        }
        short[] mask = (skyColumnMask != null) ? skyColumnMask : computeSkyColumnMask(voxelData);
        this.densePayload = new DensePayload(voxelData, aabbData, mask);
    }

    /**
     * Computes the compact 16x16 per-column 16-bit solid-ceiling opacity mask
     * ({@code mask[(lz << 4) | lx]} has bit {@code ly} set for solid-ceiling vtypes).
     */
    public static short[] computeSkyColumnMask(int[] voxelData) {
        if (voxelData == null) {
            return null;
        }
        short[] mask = new short[SKY_COLUMN_COUNT];
        for (int lz = 0; lz < 16; lz++) {
            int zOff = lz << 4;
            for (int lx = 0; lx < 16; lx++) {
                int bits16 = 0;
                int colOff = zOff | lx;
                for (int ly = 0; ly < 16; ly++) {
                    int packed = voxelData[(ly << 8) | colOff];
                    if (packed != 0 && ((SOLID_CEILING_VTYPE_MASK & (1 << (packed >>> 28))) != 0)) {
                        bits16 |= (1 << ly);
                    }
                }
                mask[colOff] = (short) bits16;
            }
        }
        return mask;
    }

    /** Legacy emissive triple count (kept backward-compatible for LightGridManager). */
    public int emissiveCount() {
        return this.packedEmissives.length / 3;
    }

    /** Geometry-aware oriented {@code EmissivePatch} count in this section. */
    public int patchCount() {
        return this.patchInts.length / PATCH_INT_STRIDE;
    }

    public boolean hasPatches() {
        return this.patchInts.length >= PATCH_INT_STRIDE;
    }

    public float patchLocalPosX(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE];
    }

    public float patchLocalPosY(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 1];
    }

    public float patchLocalPosZ(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 2];
    }

    public float patchNormalX(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 3];
    }

    public float patchNormalY(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 4];
    }

    public float patchNormalZ(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 5];
    }

    public float patchTangentX(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 6];
    }

    public float patchTangentY(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 7];
    }

    public float patchTangentZ(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 8];
    }

    public float patchHalfExtentX(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 9];
    }

    public float patchHalfExtentY(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 10];
    }

    public float patchArea(int index) {
        int base = index * PATCH_FLOAT_STRIDE;
        return 4.0f * this.patchFloats[base + 9] * this.patchFloats[base + 10];
    }

    public float patchFlux(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 11];
    }

    public float patchFogStrength(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 12];
    }

    public float patchFogRadius(int index) {
        return this.patchFloats[index * PATCH_FLOAT_STRIDE + 13];
    }

    public int patchRgb24(int index) {
        return this.patchInts[index * PATCH_INT_STRIDE] & 0x00FFFFFF;
    }

    public int patchBlockLocalIdx(int index) {
        return this.patchInts[index * PATCH_INT_STRIDE + 1] & 0xFFF;
    }

    public int patchEmission(int index) {
        return (this.patchInts[index * PATCH_INT_STRIDE + 1] >>> 12) & 0xF;
    }

    public int patchFlags(int index) {
        return (this.patchInts[index * PATCH_INT_STRIDE + 1] >>> 16) & 0xFF;
    }

    public static int packPatchMeta(int blockLocalIdx, int emission, int flags) {
        return (blockLocalIdx & 0xFFF)
                | ((emission & 0xF) << 12)
                | ((flags & 0xFF) << 16);
    }

    /**
     * Packs the 6-bit cardinal emissive face mask ({@code bits 0..5}) and 17-bit sub-info
     * ({@code bits 7..23}) with {@link #EMISSIVE_FACE_MASK_VALID_BIT} (bit 6) set for
     * {@code VOXEL_TYPE_EMISSIVE (4)} entries in {@link #aabbData} / {@code uVoxelOccupancy}.
     */
    public static int packEmissiveVoxelAux(int faceMask6, int subInfo17) {
        return (faceMask6 & FACE_MASK_ALL)
                | EMISSIVE_FACE_MASK_VALID_BIT
                | ((subInfo17 & 0x1FFFF) << 7);
    }

    public static int unpackEmissiveFaceMask(int aux24) {
        return (aux24 & EMISSIVE_FACE_MASK_VALID_BIT) != 0 ? (aux24 & FACE_MASK_ALL) : FACE_MASK_ALL;
    }

    public static int packVoxel(int type, int emission, int rgb24) {
        return ((type & 0xF) << 28) | ((emission & 0xF) << 24) | (rgb24 & 0x00FFFFFF);
    }

    /**
     * Packs per-block block-fog strength (clamped to {@code 0..1.5}) and scatter radius
     * (blocks, quantized in half-blocks) into one int. Zero means "no volumetric contribution".
     */
    public static int packFogParams(float strength, float radius) {
        float clampedStrength = Math.max(0.0f, Math.min(1.5f, strength));
        int quantizedStrength = Math.round(clampedStrength * (255.0f / 1.5f));
        int quantizedRadius = Math.max(0, Math.min(255, Math.round(radius * 2.0f)));
        return (quantizedStrength & 0xFF) | ((quantizedRadius & 0xFF) << 8);
    }

    public static float unpackFogStrength(int fogParams) {
        return (fogParams & 0xFF) * (1.5f / 255.0f);
    }

    public static float unpackFogRadius(int fogParams) {
        return ((fogParams >> 8) & 0xFF) * 0.5f;
    }

    public static int packAabb24(int minX, int minY, int minZ, int maxXm1, int maxYm1, int maxZm1) {
        return (minX & 0xF)
                | ((minY & 0xF) << 4)
                | ((minZ & 0xF) << 8)
                | ((maxXm1 & 0xF) << 12)
                | ((maxYm1 & 0xF) << 16)
                | ((maxZm1 & 0xF) << 20);
    }

    public static int packEmissiveMeta(int lx, int ly, int lz, int emission) {
        return (lx & 0xF) | ((ly & 0xF) << 4) | ((lz & 0xF) << 8) | ((emission & 0xF) << 12);
    }

    public static int packEmissiveMeta(int lx, int ly, int lz, int emission, int subOffsetBits) {
        return packEmissiveMeta(lx, ly, lz, emission) | (subOffsetBits & 0x1FFF0000);
    }
}
