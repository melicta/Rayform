package net.vulkanmod.render.chunk.build.renderer;

import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.renderer.v1.mesh.ShadeMode;
import net.fabricmc.fabric.api.util.TriState;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.ItemBlockRenderTypes;
import net.minecraft.client.renderer.block.model.BlockStateModel;
import net.minecraft.client.renderer.chunk.ChunkSectionLayer;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.world.level.BlockAndTintGetter;
import net.minecraft.world.level.block.AbstractCandleBlock;
import net.minecraft.world.level.block.AbstractFurnaceBlock;
import net.minecraft.world.level.block.BaseTorchBlock;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.IronBarsBlock;
import net.minecraft.world.level.block.SculkSensorBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.SculkSensorPhase;
import net.minecraft.world.level.levelgen.SingleThreadedRandomSource;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.build.frapi.mesh.MutableQuadViewImpl;
import net.vulkanmod.render.chunk.build.frapi.render.AbstractBlockRenderContext;
import net.vulkanmod.render.chunk.build.light.LightPipeline;
import net.vulkanmod.render.chunk.build.light.data.QuadLightData;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.model.quad.ModelQuadView;
import net.vulkanmod.render.model.quad.QuadUtils;
import net.vulkanmod.render.vertex.TerrainBufferBuilder;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.LabPbrAtlasLoader;
import net.vulkanmod.vulkan.hybrid.SpriteEmissiveAnalyzer;
import net.vulkanmod.vulkan.hybrid.VoxelBlockClassifier;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import net.vulkanmod.vulkan.util.ColorUtil;
import org.joml.Vector3f;
import org.joml.Vector3fc;

public class BlockRenderer extends AbstractBlockRenderContext {
    private static final int MAX_RAW_EMISSIVE_QUADS = 32;
    public static final int MAX_PATCHES_PER_BLOCK = 4;
    private static final int CANDLE_FLAME_RGB24 = 0xFFC85C;
    private static final float QUANT_LSB = 1.0f / 2048.0f;

    private Vector3f pos;

    private BuilderResources resources;
    private TerrainBuilder terrainBuilder;

    final boolean backFaceCulling = Initializer.CONFIG.backFaceCulling;

    private TerrainRenderType renderType;

    // Zero-GC per-block emissive quad collector (touched ONLY for emissive blocks or emissive quads)
    private boolean collectEmissiveQuads = false;
    private boolean emittedAnyQuadForBlock = false;
    private int blockBaseEmission = 0;
    private float blockOffsetX = 0.0f;
    private float blockOffsetY = 0.0f;
    private float blockOffsetZ = 0.0f;
    private int collectedQuadCount = 0;

    // Flat primitive storage for up to MAX_RAW_EMISSIVE_QUADS candidate quads per block
    private final float[] qPos = new float[MAX_RAW_EMISSIVE_QUADS * 12]; // 4 verts * xyz (block-local)
    private final float[] qUv = new float[MAX_RAW_EMISSIVE_QUADS * 8];   // 4 verts * uv (atlas UV)
    private final float[] qNorm = new float[MAX_RAW_EMISSIVE_QUADS * 3]; // face normal xyz
    private final int[] qTintRgb = new int[MAX_RAW_EMISSIVE_QUADS];      // average vertex tint sRGB24
    private final int[] qExplicitEm = new int[MAX_RAW_EMISSIVE_QUADS];   // per-quad emission (0..15)
    private final int[] qLightFace = new int[MAX_RAW_EMISSIVE_QUADS];    // Direction.ordinal()
    private final TextureAtlasSprite[] qSprites = new TextureAtlasSprite[MAX_RAW_EMISSIVE_QUADS];
    private final SpriteEmissiveAnalyzer.SpriteEmitInfo[] qInfos =
            new SpriteEmissiveAnalyzer.SpriteEmitInfo[MAX_RAW_EMISSIVE_QUADS];

    // Zero-GC scratch buffers for patch clustering (6 cardinal buckets + clipped quad corners)
    private final float[] clipPts = new float[12]; // 4 clipped corners * xyz
    private final int[] bucketCount = new int[6];
    private final float[] bucketAreaSum = new float[6];
    private final float[] bucketEmitAreaSum = new float[6];
    private final float[] bucketNx = new float[6];
    private final float[] bucketNy = new float[6];
    private final float[] bucketNz = new float[6];
    private final float[] bucketLinR = new float[6];
    private final float[] bucketLinG = new float[6];
    private final float[] bucketLinB = new float[6];
    private final float[] bucketEmSum = new float[6];
    private final int[] bucketMaxEm = new int[6];
    private final boolean[] bucketHasExplicit = new boolean[6];
    // Per-bucket axis-aligned min/max in block-local space for tight oriented bounds
    private final float[] bucketMinX = new float[6];
    private final float[] bucketMinY = new float[6];
    private final float[] bucketMinZ = new float[6];
    private final float[] bucketMaxX = new float[6];
    private final float[] bucketMaxY = new float[6];
    private final float[] bucketMaxZ = new float[6];
    private final float[] bucketWeightedCx = new float[6];
    private final float[] bucketWeightedCy = new float[6];
    private final float[] bucketWeightedCz = new float[6];

    // Output scratch for up to 6 candidate patches before capping to MAX_PATCHES_PER_BLOCK (4)
    private final float[] outPatchFloats = new float[6 * VoxelSectionData.PATCH_FLOAT_STRIDE];
    private final int[] outPatchInts = new int[6 * VoxelSectionData.PATCH_INT_STRIDE];
    private final int[] outOrder = new int[6];
    private int lastBuiltPatchCount = 0;
    private int lastBuiltFaceMask6 = 0;
    private int lastBuiltMaxEmission = 0;
    private int lastBuiltDominantRgb24 = 0;
    private boolean lastBuiltIsPartialEmissive = false;
    private float lastBuiltEmissiveCoverage = 1.0f;

    public void setResources(BuilderResources resources) {
        this.resources = resources;
    }

    public BlockRenderer(LightPipeline flatLightPipeline, LightPipeline smoothLightPipeline) {
        super();
        this.setupLightPipelines(flatLightPipeline, smoothLightPipeline);

        this.random = new SingleThreadedRandomSource(42L);
    }

    public void renderBlock(BlockState blockState, BlockPos blockPos, Vector3f pos) {
        this.pos = pos;
        this.blockPos = blockPos;
        this.blockState = blockState;
        this.random.setSeed(blockState.getSeed(blockPos));

        // Reset per-block emissive collector (3 scalar writes on the 99% non-emissive hot path)
        this.emittedAnyQuadForBlock = false;
        this.collectedQuadCount = 0;
        this.collectEmissiveQuads = HybridConfig.ENABLED;
        if (this.collectEmissiveQuads) {
            Block blk = blockState.getBlock();
            if (blk == Blocks.SCULK || blk == Blocks.SCULK_VEIN) {
                this.blockBaseEmission = 0;
            } else {
                int baseEm = blockState.getLightEmission();
                if (baseEm == 0 && blk == Blocks.SCULK_SHRIEKER) {
                    baseEm = 1;
                }
                this.blockBaseEmission = baseEm;
            }
        } else {
            this.blockBaseEmission = 0;
        }

        TerrainRenderType renderType = TerrainRenderType.get(ItemBlockRenderTypes.getChunkRenderType(blockState));
        renderType = TerrainRenderType.getRemapped(renderType);
        this.renderType = renderType;
        this.terrainBuilder = this.resources.builderPack.builder(renderType);
        this.terrainBuilder.setBlockAttributes(blockState);

        BlockStateModel model = Minecraft.getInstance().getBlockRenderer().getBlockModel(blockState);

        BlockAndTintGetter renderRegion = this.renderRegion;
        Vec3 offset = blockState.getOffset(blockPos);
        this.blockOffsetX = (float) offset.x;
        this.blockOffsetY = (float) offset.y;
        this.blockOffsetZ = (float) offset.z;
        pos.add(this.blockOffsetX, this.blockOffsetY, this.blockOffsetZ);

        this.prepareForBlock(blockState, blockPos, blockState.getLightEmission() == 0);

        model.emitQuads(this.getEmitter(), renderRegion, blockPos, blockState, this.random, this::isFaceCulled);
    }

    public boolean emittedAnyQuadForBlock() {
        return this.emittedAnyQuadForBlock;
    }

    public int getCollectedEmissiveQuadCount() {
        return this.collectedQuadCount;
    }

    public int getLastBuiltPatchCount() {
        return this.lastBuiltPatchCount;
    }

    public int getLastBuiltFaceMask6() {
        return this.lastBuiltFaceMask6;
    }

    public int getLastBuiltMaxEmission() {
        return this.lastBuiltMaxEmission;
    }

    public int getLastBuiltDominantRgb24() {
        return this.lastBuiltDominantRgb24;
    }

    public boolean isLastBuiltPartialEmissive() {
        return this.lastBuiltIsPartialEmissive;
    }

    public float getLastBuiltEmissiveCoverage() {
        return this.lastBuiltEmissiveCoverage;
    }

    public float[] getLastBuiltPatchFloats() {
        return this.outPatchFloats;
    }

    public int[] getLastBuiltPatchInts() {
        return this.outPatchInts;
    }

    public int[] getLastBuiltPatchOrder() {
        return this.outOrder;
    }

    @Override
    protected VertexConsumer getVertexConsumer(ChunkSectionLayer layer) {
        return null;
    }

    protected void endRenderQuad(MutableQuadViewImpl quad) {
        Block block = this.blockState.getBlock();
        boolean isIronBars = block instanceof IronBarsBlock;
        if (isIronBars && (block instanceof StainedGlassPaneBlock || block == Blocks.GLASS_PANE)) {
            if (isInwardGlassPaneBackSheet(quad)) {
                return;
            }
        }

        this.emittedAnyQuadForBlock = true;

        final TriState aoMode = quad.ambientOcclusion();
        final boolean ao = this.useAO && (aoMode == TriState.TRUE || (aoMode == TriState.DEFAULT && this.defaultAO));
        final boolean emissive = quad.emissive();
        final int quadLightEm = quad.quadLightEmission();
        final int effectiveQuadEm = emissive ? 15 : quadLightEm;
        final boolean vanillaShade = quad.shadeMode() == ShadeMode.VANILLA;

        TerrainRenderType effectiveRenderType = effectiveQuadRenderType(quad.renderLayer());
        TerrainBuilder terrainBuilder = getBufferBuilder(quad.renderLayer(), effectiveRenderType);

        LightPipeline lightPipeline = ao ? this.smoothLightPipeline : this.flatLightPipeline;

        tintQuad(quad);
        shadeQuad(quad, lightPipeline, emissive, vanillaShade);

        // Hot-path emissive quad collection: 2 primitive checks when block & quad are non-emissive (~99% of quads).
        if (this.collectEmissiveQuads
                && (this.blockBaseEmission > 0
                || effectiveQuadEm > 0
                || (LabPbrAtlasLoader.hasAnySpecularMaps() && LabPbrAtlasLoader.hasSpriteEmissive(quad.quadSprite())))) {
            recordCandidateEmissiveQuad(quad, effectiveQuadEm);
        }

        TerrainBufferBuilder bb = null;
        int prevAttr = -1;
        int overrideAttr = -1;
        if (block instanceof AbstractFurnaceBlock && this.blockState.getValue(AbstractFurnaceBlock.LIT)) {
            if (quad.lightFace() == this.blockState.getValue(AbstractFurnaceBlock.FACING)) {
                overrideAttr = (9 << 4) | HybridConfig.MAT_EMISSIVE_WARM;
            }
        } else if (block instanceof SculkSensorBlock) {
            boolean active = SculkSensorBlock.getPhase(this.blockState) == SculkSensorPhase.ACTIVE;
            float minY = Math.min(Math.min(quad.getY(0), quad.getY(1)), Math.min(quad.getY(2), quad.getY(3)));
            float maxY = Math.max(Math.max(quad.getY(0), quad.getY(1)), Math.max(quad.getY(2), quad.getY(3)));
            if (maxY > 1.01f || !quad.diffuseShade()) {
                // Calibrated amethyst crystal above the sensor
                overrideAttr = active ? ((4 << 4) | HybridConfig.MAT_EMISSIVE_PURPLE) : HybridConfig.MAT_SOLID;
            } else if (minY >= 0.499f && maxY <= 1.001f) {
                // Tendrils
                overrideAttr = ((active ? 11 : 2) << 4) | HybridConfig.MAT_EMISSIVE_CYAN;
            } else if (maxY <= 0.501f) {
                // Base slab: only tiny cyan speckles pulse softly
                overrideAttr = ((active ? 3 : 1) << 4) | HybridConfig.MAT_EMISSIVE_CYAN;
            }
        } else if (effectiveQuadEm > 0) {
            // F-07: Propagate full MC 1.21.11 BakedQuad.lightEmission() 1..15 AND FRAPI quad.emissive() to PackedAttr
            overrideAttr = ((effectiveQuadEm & 0xF) << 4) | HybridConfig.MAT_EMISSIVE;
        }

        if (overrideAttr != -1 || effectiveRenderType == TerrainRenderType.TRANSLUCENT) {
            bb = terrainBuilder.getBufferBuilder(
                    (effectiveRenderType == TerrainRenderType.TRANSLUCENT || !this.backFaceCulling)
                            ? QuadFacing.UNDEFINED.ordinal()
                            : quad.getQuadFacing().ordinal()
            );
            int currentAttr = bb.getMaterialAttr();
            int baseMat = currentAttr & 0xF;
            if (overrideAttr == -1 && (baseMat == HybridConfig.MAT_SLIME || baseMat == HybridConfig.MAT_HONEY)) {
                // Mark inner nested cube quads (cullFace == null) using unused upper nibble bit 0x10.
                if (quad.cullFace() == null) {
                    overrideAttr = currentAttr | 0x10;
                }
            } else if (effectiveQuadEm > 0 && overrideAttr == (((effectiveQuadEm & 0xF) << 4) | HybridConfig.MAT_EMISSIVE)) {
                int currentEmission = (currentAttr >>> 4) & 0xF;
                if (effectiveQuadEm <= currentEmission && baseMat == HybridConfig.MAT_EMISSIVE) {
                    overrideAttr = -1;
                }
            }
            if (overrideAttr != -1 && overrideAttr != currentAttr) {
                prevAttr = currentAttr;
                bb.setMaterialAttr(overrideAttr);
            }
        }

        try {
            bufferQuad(terrainBuilder, effectiveRenderType, this.pos, quad, this.quadLightData, isIronBars);
        } finally {
            if (prevAttr != -1) {
                bb.setMaterialAttr(prevAttr);
            }
        }
    }

    private void recordCandidateEmissiveQuad(MutableQuadViewImpl quad, int effectiveQuadEm) {
        int idx = this.collectedQuadCount;
        if (idx >= MAX_RAW_EMISSIVE_QUADS) {
            return;
        }

        int pOff = idx * 12;
        int uvOff = idx * 8;
        int rSum = 0, gSum = 0, bSum = 0;
        for (int v = 0; v < 4; v++) {
            this.qPos[pOff + v * 3] = quad.x(v) + this.blockOffsetX;
            this.qPos[pOff + v * 3 + 1] = quad.y(v) + this.blockOffsetY;
            this.qPos[pOff + v * 3 + 2] = quad.z(v) + this.blockOffsetZ;
            this.qUv[uvOff + v * 2] = quad.u(v);
            this.qUv[uvOff + v * 2 + 1] = quad.v(v);
            int c = quad.color(v);
            rSum += (c >>> 16) & 0xFF;
            gSum += (c >>> 8) & 0xFF;
            bSum += c & 0xFF;
        }

        Vector3fc fn = quad.faceNormal();
        int nOff = idx * 3;
        this.qNorm[nOff] = fn.x();
        this.qNorm[nOff + 1] = fn.y();
        this.qNorm[nOff + 2] = fn.z();

        this.qTintRgb[idx] = ((rSum >> 2) << 16) | ((gSum >> 2) << 8) | (bSum >> 2);
        this.qExplicitEm[idx] = effectiveQuadEm;
        Direction lf = quad.lightFace();
        this.qLightFace[idx] = (lf != null) ? lf.ordinal() : Direction.UP.ordinal();
        this.qSprites[idx] = quad.quadSprite();
        this.collectedQuadCount = idx + 1;
    }

    /**
     * Clusters the emitting quads collected during the most recent {@link #renderBlock} call into
     * up to {@value #MAX_PATCHES_PER_BLOCK} geometry-aware oriented {@code EmissivePatch}es and
     * computes the 6-bit cardinal {@code emissiveFaceMask} for {@code uVoxelOccupancy}.
     *
     * <p>Zero per-block steady-state heap allocations.</p>
     *
     * @return number of built patches in {@code [0..MAX_PATCHES_PER_BLOCK]}
     */
    public int buildEmissivePatches(
            BlockState state,
            int lx, int ly, int lz,
            int classifiedEmission,
            int classifiedRgb24
    ) {
        this.lastBuiltPatchCount = 0;
        this.lastBuiltFaceMask6 = 0;
        this.lastBuiltMaxEmission = 0;
        this.lastBuiltDominantRgb24 = classifiedRgb24;
        this.lastBuiltIsPartialEmissive = false;
        this.lastBuiltEmissiveCoverage = 1.0f;

        int rawCount = this.collectedQuadCount;
        if (rawCount <= 0) {
            return 0;
        }

        Block block = state.getBlock();
        boolean isFurnace = block instanceof AbstractFurnaceBlock && state.getValue(AbstractFurnaceBlock.LIT);
        int furnaceFacingOrd = isFurnace ? state.getValue(AbstractFurnaceBlock.FACING).ordinal() : -1;
        boolean isCandle = block instanceof AbstractCandleBlock;
        boolean isTorch = block instanceof BaseTorchBlock;

        // Pass 1: Analyze sprites (lock-free cache hit) and determine block-wide contrast / explicit signals
        boolean anyExplicitQuad = false;
        boolean anyLabPbrEmissive = false;
        float maxPeakScore = 0.0f;
        for (int i = 0; i < rawCount; i++) {
            SpriteEmissiveAnalyzer.SpriteEmitInfo info = SpriteEmissiveAnalyzer.analyze(this.qSprites[i]);
            this.qInfos[i] = info;
            if (info.hasLabPbrEmissive) {
                anyLabPbrEmissive = true;
                anyExplicitQuad = true;
            }
            if (this.qExplicitEm[i] > 0) {
                anyExplicitQuad = true;
            }
            if (info.analyzedFromPixels && info.peakEmissiveScore > maxPeakScore) {
                maxPeakScore = info.peakEmissiveScore;
            }
        }

        // Clear 6 cardinal face buckets
        for (int b = 0; b < 6; b++) {
            this.bucketCount[b] = 0;
            this.bucketAreaSum[b] = 0.0f;
            this.bucketEmitAreaSum[b] = 0.0f;
            this.bucketNx[b] = 0.0f;
            this.bucketNy[b] = 0.0f;
            this.bucketNz[b] = 0.0f;
            this.bucketLinR[b] = 0.0f;
            this.bucketLinG[b] = 0.0f;
            this.bucketLinB[b] = 0.0f;
            this.bucketEmSum[b] = 0.0f;
            this.bucketMaxEm[b] = 0;
            this.bucketHasExplicit[b] = false;
            this.bucketMinX[b] = Float.MAX_VALUE;
            this.bucketMinY[b] = Float.MAX_VALUE;
            this.bucketMinZ[b] = Float.MAX_VALUE;
            this.bucketMaxX[b] = -Float.MAX_VALUE;
            this.bucketMaxY[b] = -Float.MAX_VALUE;
            this.bucketMaxZ[b] = -Float.MAX_VALUE;
            this.bucketWeightedCx[b] = 0.0f;
            this.bucketWeightedCy[b] = 0.0f;
            this.bucketWeightedCz[b] = 0.0f;
        }

        // Pass 2: Clip each emitting quad to its sprite's dominant emitting sub-rect UV & accumulate per face bucket
        boolean anyPartialEmissive = false;
        for (int i = 0; i < rawCount; i++) {
            SpriteEmissiveAnalyzer.SpriteEmitInfo info = this.qInfos[i];
            int explicitEm = this.qExplicitEm[i];

            if (isFurnace && this.qLightFace[i] != furnaceFacingOrd && explicitEm == 0 && !info.hasLabPbrEmissive) {
                continue;
            }

            int quadEm;
            if (info.hasLabPbrEmissive) {
                int labEm = Math.max(1, Math.min(15, Math.round(info.labPbrStrength * 15.0f)));
                quadEm = Math.max(explicitEm, Math.max(classifiedEmission, labEm));
            } else if (explicitEm > 0) {
                quadEm = explicitEm;
            } else {
                // If LabPBR or explicit quad.emissive() exists on other faces of a block whose BlockState
                // has 0 emission, skip non-emissive faces.
                if (classifiedEmission <= 0) {
                    continue;
                }
                if (anyLabPbrEmissive) {
                    LabPbrAtlasLoader.LabPbrSpriteData labData = LabPbrAtlasLoader.get(this.qSprites[i]);
                    if (labData.hasSpecularMap && !labData.hasEmissive) {
                        continue;
                    }
                }
                // Suppress uniform dark non-emitting casings on multi-face modded lamps/machines (S9/S10)
                if (!anyExplicitQuad && info.analyzedFromPixels && !info.isPartialEmissive
                        && maxPeakScore >= 0.40f && info.peakEmissiveScore < maxPeakScore * 0.45f) {
                    continue;
                }
                quadEm = classifiedEmission;
            }

            if (quadEm <= 0 || info.emissiveCoverage <= 1e-4f) {
                continue;
            }

            int pOff = i * 12;
            int uvOff = i * 8;
            if (!clipQuadToSpriteSubRect(pOff, uvOff, this.qSprites[i], info, this.clipPts)) {
                continue;
            }

            // Compute clipped quad area & centroid from the 4 clipped 3D corners
            float e1x = this.clipPts[3] - this.clipPts[0];
            float e1y = this.clipPts[4] - this.clipPts[1];
            float e1z = this.clipPts[5] - this.clipPts[2];
            float e2x = this.clipPts[9] - this.clipPts[0];
            float e2y = this.clipPts[10] - this.clipPts[1];
            float e2z = this.clipPts[11] - this.clipPts[2];
            float crx = e1y * e2z - e1z * e2y;
            float cry = e1z * e2x - e1x * e2z;
            float crz = e1x * e2y - e1y * e2x;
            float area = (float) Math.sqrt(crx * crx + cry * cry + crz * crz);
            if (!Float.isFinite(area) || area < 1e-5f) {
                continue;
            }

            int nOff = i * 3;
            float nx = this.qNorm[nOff];
            float ny = this.qNorm[nOff + 1];
            float nz = this.qNorm[nOff + 2];
            float nLen = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (nLen > 1e-5f) {
                nx /= nLen;
                ny /= nLen;
                nz /= nLen;
            } else {
                nx = crx / area;
                ny = cry / area;
                nz = crz / area;
            }

            int bucket = quantizeNormalToBucket(nx, ny, nz);

            // Compute linear emitting color: sprite exact linear RGB * vertex tint (or fallback to classifiedRgb24)
            float linR, linG, linB;
            if (isCandle && !info.hasLabPbrEmissive) {
                linR = SpriteEmissiveAnalyzer.srgb8ToLinear((CANDLE_FLAME_RGB24 >> 16) & 0xFF);
                linG = SpriteEmissiveAnalyzer.srgb8ToLinear((CANDLE_FLAME_RGB24 >> 8) & 0xFF);
                linB = SpriteEmissiveAnalyzer.srgb8ToLinear(CANDLE_FLAME_RGB24 & 0xFF);
            } else if (info.analyzedFromPixels) {
                int tint = this.qTintRgb[i];
                float tr = SpriteEmissiveAnalyzer.srgb8ToLinear((tint >> 16) & 0xFF);
                float tg = SpriteEmissiveAnalyzer.srgb8ToLinear((tint >> 8) & 0xFF);
                float tb = SpriteEmissiveAnalyzer.srgb8ToLinear(tint & 0xFF);
                linR = info.avgLinearR * tr;
                linG = info.avgLinearG * tg;
                linB = info.avgLinearB * tb;
            } else {
                linR = SpriteEmissiveAnalyzer.srgb8ToLinear((classifiedRgb24 >> 16) & 0xFF);
                linG = SpriteEmissiveAnalyzer.srgb8ToLinear((classifiedRgb24 >> 8) & 0xFF);
                linB = SpriteEmissiveAnalyzer.srgb8ToLinear(classifiedRgb24 & 0xFF);
            }

            float cx = 0.25f * (this.clipPts[0] + this.clipPts[3] + this.clipPts[6] + this.clipPts[9]);
            float cy = 0.25f * (this.clipPts[1] + this.clipPts[4] + this.clipPts[7] + this.clipPts[10]);
            float cz = 0.25f * (this.clipPts[2] + this.clipPts[5] + this.clipPts[8] + this.clipPts[11]);

            float quadEmitFill = 1.0f;
            if (info.isPartialEmissive || info.hasLabPbrEmissive) {
                anyPartialEmissive = true;
                float subRectFrac = Math.max((info.uMax - info.uMin) * (info.vMax - info.vMin), 1e-4f);
                quadEmitFill = Math.clamp(info.emissiveCoverage / subRectFrac, 0.05f, 1.0f);
            }

            this.bucketCount[bucket]++;
            this.bucketAreaSum[bucket] += area;
            this.bucketEmitAreaSum[bucket] += area * quadEmitFill;
            this.bucketNx[bucket] += nx * area;
            this.bucketNy[bucket] += ny * area;
            this.bucketNz[bucket] += nz * area;
            this.bucketLinR[bucket] += linR * area;
            this.bucketLinG[bucket] += linG * area;
            this.bucketLinB[bucket] += linB * area;
            this.bucketEmSum[bucket] += quadEm * area;
            if (quadEm > this.bucketMaxEm[bucket]) {
                this.bucketMaxEm[bucket] = quadEm;
            }
            if (explicitEm > 0 || info.hasLabPbrEmissive) {
                this.bucketHasExplicit[bucket] = true;
            }
            this.bucketWeightedCx[bucket] += cx * area;
            this.bucketWeightedCy[bucket] += cy * area;
            this.bucketWeightedCz[bucket] += cz * area;

            for (int v = 0; v < 4; v++) {
                float vx = this.clipPts[v * 3];
                float vy = this.clipPts[v * 3 + 1];
                float vz = this.clipPts[v * 3 + 2];
                if (vx < this.bucketMinX[bucket]) this.bucketMinX[bucket] = vx;
                if (vy < this.bucketMinY[bucket]) this.bucketMinY[bucket] = vy;
                if (vz < this.bucketMinZ[bucket]) this.bucketMinZ[bucket] = vz;
                if (vx > this.bucketMaxX[bucket]) this.bucketMaxX[bucket] = vx;
                if (vy > this.bucketMaxY[bucket]) this.bucketMaxY[bucket] = vy;
                if (vz > this.bucketMaxZ[bucket]) this.bucketMaxZ[bucket] = vz;
            }
        }

        // Count active buckets & compute 6-bit cardinal emissiveFaceMask + total block bounds
        int activeBuckets = 0;
        int faceMask6 = 0;
        float totalArea = 0.0f;
        float totalEmitArea = 0.0f;
        float allMinX = Float.MAX_VALUE, allMinY = Float.MAX_VALUE, allMinZ = Float.MAX_VALUE;
        float allMaxX = -Float.MAX_VALUE, allMaxY = -Float.MAX_VALUE, allMaxZ = -Float.MAX_VALUE;
        float allCx = 0.0f, allCy = 0.0f, allCz = 0.0f;
        float allLinR = 0.0f, allLinG = 0.0f, allLinB = 0.0f;
        int allMaxEm = 0;

        for (int b = 0; b < 6; b++) {
            if (this.bucketCount[b] <= 0 || this.bucketAreaSum[b] <= 1e-5f) {
                continue;
            }
            activeBuckets++;
            faceMask6 |= (1 << b);
            totalArea += this.bucketAreaSum[b];
            totalEmitArea += this.bucketEmitAreaSum[b];
            allCx += this.bucketWeightedCx[b];
            allCy += this.bucketWeightedCy[b];
            allCz += this.bucketWeightedCz[b];
            allLinR += this.bucketLinR[b];
            allLinG += this.bucketLinG[b];
            allLinB += this.bucketLinB[b];
            if (this.bucketMaxEm[b] > allMaxEm) {
                allMaxEm = this.bucketMaxEm[b];
            }
            if (this.bucketMinX[b] < allMinX) allMinX = this.bucketMinX[b];
            if (this.bucketMinY[b] < allMinY) allMinY = this.bucketMinY[b];
            if (this.bucketMinZ[b] < allMinZ) allMinZ = this.bucketMinZ[b];
            if (this.bucketMaxX[b] > allMaxX) allMaxX = this.bucketMaxX[b];
            if (this.bucketMaxY[b] > allMaxY) allMaxY = this.bucketMaxY[b];
            if (this.bucketMaxZ[b] > allMaxZ) allMaxZ = this.bucketMaxZ[b];
        }

        if (activeBuckets == 0 || totalArea <= 1e-5f || allMaxEm <= 0) {
            return 0;
        }

        this.lastBuiltFaceMask6 = faceMask6;
        this.lastBuiltMaxEmission = allMaxEm;
        this.lastBuiltIsPartialEmissive = anyPartialEmissive;
        this.lastBuiltEmissiveCoverage = Math.clamp(totalEmitArea / totalArea, 0.05f, 1.0f);
        int blockLocalIdx = (ly << 8) | (lz << 4) | lx;

        float spanX = allMaxX - allMinX;
        float spanY = allMaxY - allMinY;
        float spanZ = allMaxZ - allMinZ;
        float maxSpan = Math.max(spanX, Math.max(spanY, spanZ));

        // Case A: Compact small/crossed omnidirectional emitter (torches, candles, lanterns, end rods, blossoms)
        boolean isSmallOmni = isCandle || isTorch
                || (!state.isSolidRender() && activeBuckets >= 3 && (totalArea < 0.45f || maxSpan < 0.48f));
        // Case B: Symmetric 5- or 6-face exposed uniform full cube (or 4+ faces on a solid cube with at least
        // one opposite face pair, e.g. wall-adjacent magma/glowstone, keeping emission smooth and radial).
        boolean hasOppositeFacePair = ((faceMask6 & 0x03) == 0x03)
                || ((faceMask6 & 0x0C) == 0x0C)
                || ((faceMask6 & 0x30) == 0x30);
        boolean isFullUniformCube = !isSmallOmni
                && (activeBuckets >= 5 || (state.isSolidRender() && activeBuckets >= 4 && hasOppositeFacePair))
                && areActiveBucketsUniformColor(allLinR / totalArea, allLinG / totalArea, allLinB / totalArea);

        if (isSmallOmni || isFullUniformCube) {
            float invA = 1.0f / totalArea;
            float cx = Math.clamp(allCx * invA, 0.005f, 0.995f);
            float cy = Math.clamp(allCy * invA, 0.005f, 0.995f);
            float cz = Math.clamp(allCz * invA, 0.005f, 0.995f);
            if (isCandle) {
                // F-17: Lift flame center above the 6/16 (0.375) wax body to y ~= 0.44 while keeping exact multi-candle XZ centroid!
                cy = Math.max(cy, 0.44f);
            }
            float hx = isFullUniformCube
                    ? 0.50f
                    : (isCandle ? 0.045f : Math.clamp(0.5f * Math.max(spanX, spanZ), 0.03f, 0.45f));
            float hy = isFullUniformCube
                    ? 0.50f
                    : (isCandle ? 0.055f : Math.clamp(0.5f * spanY, 0.03f, 0.45f));
            float effArea = isFullUniformCube
                    ? totalEmitArea
                    : Math.max(totalEmitArea, 4.0f * hx * hy * this.lastBuiltEmissiveCoverage);
            float linR = allLinR * invA;
            float linG = allLinG * invA;
            float linB = allLinB * invA;
            int rgb24 = calibrateLinearToRgb24(linR, linG, linB, classifiedRgb24, allMaxEm);
            // Physical flux scales with coverage-weighted emitting area and emission level
            float flux = (float) Math.PI * effArea * allMaxEm;
            int fogParams = VoxelBlockClassifier.resolvePatchFogParams(state, allMaxEm, effArea);
            writePatch(
                    0,
                    lx + cx, ly + cy, lz + cz,
                    0.0f, 0.0f, 0.0f,
                    1.0f, 0.0f, 0.0f,
                    hx, hy,
                    flux,
                    VoxelSectionData.unpackFogStrength(fogParams),
                    VoxelSectionData.unpackFogRadius(fogParams),
                    rgb24,
                    blockLocalIdx,
                    allMaxEm,
                    VoxelSectionData.PATCH_FLAG_OMNI_SMALL
            );
            this.outOrder[0] = 0;
            this.lastBuiltPatchCount = 1;
            this.lastBuiltDominantRgb24 = rgb24;
            return 1;
        }

        // Case C: Oriented planar / double-sided patches clustered by quantized face normal (up to 4 per block)
        int consumedMask = 0;
        int built = 0;
        for (int b = 0; b < 6; b++) {
            if ((consumedMask & (1 << b)) != 0 || this.bucketCount[b] <= 0 || this.bucketAreaSum[b] <= 1e-5f) {
                continue;
            }
            int opp = b ^ 1;
            boolean mergedDoubleSided = false;
            float aSum = this.bucketAreaSum[b];
            float emitASum = this.bucketEmitAreaSum[b];
            float wCx = this.bucketWeightedCx[b];
            float wCy = this.bucketWeightedCy[b];
            float wCz = this.bucketWeightedCz[b];
            float minX = this.bucketMinX[b], minY = this.bucketMinY[b], minZ = this.bucketMinZ[b];
            float maxX = this.bucketMaxX[b], maxY = this.bucketMaxY[b], maxZ = this.bucketMaxZ[b];
            float lR = this.bucketLinR[b], lG = this.bucketLinG[b], lB = this.bucketLinB[b];
            int maxEm = this.bucketMaxEm[b];

            // Merge coplanar opposing thin back-to-back quads (e.g., thin glowing pane / portal) into DOUBLE_SIDED
            if ((consumedMask & (1 << opp)) == 0 && this.bucketCount[opp] > 0 && this.bucketAreaSum[opp] > 1e-5f) {
                float c0Axis = axisCenter(b >> 1, wCx / aSum, wCy / aSum, wCz / aSum);
                float c1Axis = axisCenter(b >> 1,
                        this.bucketWeightedCx[opp] / this.bucketAreaSum[opp],
                        this.bucketWeightedCy[opp] / this.bucketAreaSum[opp],
                        this.bucketWeightedCz[opp] / this.bucketAreaSum[opp]);
                if (Math.abs(c0Axis - c1Axis) <= 0.08f) {
                    consumedMask |= (1 << opp);
                    mergedDoubleSided = true;
                    aSum += this.bucketAreaSum[opp];
                    emitASum += this.bucketEmitAreaSum[opp];
                    wCx += this.bucketWeightedCx[opp];
                    wCy += this.bucketWeightedCy[opp];
                    wCz += this.bucketWeightedCz[opp];
                    lR += this.bucketLinR[opp];
                    lG += this.bucketLinG[opp];
                    lB += this.bucketLinB[opp];
                    maxEm = Math.max(maxEm, this.bucketMaxEm[opp]);
                    minX = Math.min(minX, this.bucketMinX[opp]);
                    minY = Math.min(minY, this.bucketMinY[opp]);
                    minZ = Math.min(minZ, this.bucketMinZ[opp]);
                    maxX = Math.max(maxX, this.bucketMaxX[opp]);
                    maxY = Math.max(maxY, this.bucketMaxY[opp]);
                    maxZ = Math.max(maxZ, this.bucketMaxZ[opp]);
                }
            }

            float invA = 1.0f / aSum;
            float cx = Math.clamp(wCx * invA, 0.005f, 0.995f);
            float cy = Math.clamp(wCy * invA, 0.005f, 0.995f);
            float cz = Math.clamp(wCz * invA, 0.005f, 0.995f);

            float nx = this.bucketNx[b];
            float ny = this.bucketNy[b];
            float nz = this.bucketNz[b];
            float nLen = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (nLen > 1e-5f) {
                nx /= nLen;
                ny /= nLen;
                nz /= nLen;
            } else {
                nx = (b == 0) ? 1.0f : (b == 1 ? -1.0f : 0.0f);
                ny = (b == 2) ? 1.0f : (b == 3 ? -1.0f : 0.0f);
                nz = (b == 4) ? 1.0f : (b == 5 ? -1.0f : 0.0f);
            }

            // Build orthonormal tangent T and bitangent B = N x T, and project tight bounds onto (T, B)
            float tx, ty, tz;
            if (Math.abs(ny) < 0.9f) {
                // Up-projected horizontal tangent: T = normalize(cross((0,1,0), N))
                tx = nz;
                ty = 0.0f;
                tz = -nx;
            } else {
                // For ±Y faces, align tangent with +X
                tx = 1.0f;
                ty = 0.0f;
                tz = 0.0f;
            }
            float tLen = (float) Math.sqrt(tx * tx + ty * ty + tz * tz);
            if (tLen > 1e-5f) {
                tx /= tLen;
                ty /= tLen;
                tz /= tLen;
            } else {
                tx = 1.0f;
                ty = 0.0f;
                tz = 0.0f;
            }
            float bx = ny * tz - nz * ty;
            float by = nz * tx - nx * tz;
            float bz = nx * ty - ny * tx;

            float extX = maxX - minX;
            float extY = maxY - minY;
            float extZ = maxZ - minZ;
            float hx = Math.clamp(0.5f * (Math.abs(tx) * extX + Math.abs(ty) * extY + Math.abs(tz) * extZ), 0.02f, 0.50f);
            float hy = Math.clamp(0.5f * (Math.abs(bx) * extX + Math.abs(by) * extY + Math.abs(bz) * extZ), 0.02f, 0.50f);
            float patchArea = 4.0f * hx * hy;
            float emitFill = Math.clamp(emitASum * invA, 0.05f, 1.0f);
            float emitPatchArea = patchArea * emitFill;

            int flags = mergedDoubleSided
                    ? VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED
                    : VoxelSectionData.PATCH_FLAG_PLANAR_ONE_SIDED;
            float hemiFactor = mergedDoubleSided ? (float) (2.0 * Math.PI) : (float) Math.PI;
            float flux = hemiFactor * emitPatchArea * maxEm;
            int rgb24 = calibrateLinearToRgb24(lR * invA, lG * invA, lB * invA, classifiedRgb24, maxEm);
            int fogParams = VoxelBlockClassifier.resolvePatchFogParams(state, maxEm, emitPatchArea);

            writePatch(
                    built,
                    lx + cx, ly + cy, lz + cz,
                    nx, ny, nz,
                    tx, ty, tz,
                    hx, hy,
                    flux,
                    VoxelSectionData.unpackFogStrength(fogParams),
                    VoxelSectionData.unpackFogRadius(fogParams),
                    rgb24,
                    blockLocalIdx,
                    maxEm,
                    flags
            );
            this.outOrder[built] = built;
            built++;
        }

        // Sort descending by flux and cap at MAX_PATCHES_PER_BLOCK (4)
        for (int i = 1; i < built; i++) {
            int keyIdx = this.outOrder[i];
            float keyFlux = this.outPatchFloats[keyIdx * VoxelSectionData.PATCH_FLOAT_STRIDE + 11];
            int j = i - 1;
            while (j >= 0 && this.outPatchFloats[this.outOrder[j] * VoxelSectionData.PATCH_FLOAT_STRIDE + 11] < keyFlux) {
                this.outOrder[j + 1] = this.outOrder[j];
                j--;
            }
            this.outOrder[j + 1] = keyIdx;
        }

        int finalCount = Math.min(built, MAX_PATCHES_PER_BLOCK);
        this.lastBuiltPatchCount = finalCount;
        if (finalCount > 0) {
            this.lastBuiltDominantRgb24 = this.outPatchInts[this.outOrder[0] * VoxelSectionData.PATCH_INT_STRIDE];
        }
        return finalCount;
    }

    private boolean areActiveBucketsUniformColor(float meanR, float meanG, float meanB) {
        for (int b = 0; b < 6; b++) {
            float a = this.bucketAreaSum[b];
            if (a <= 1e-5f) {
                continue;
            }
            float dr = Math.abs(this.bucketLinR[b] / a - meanR);
            float dg = Math.abs(this.bucketLinG[b] / a - meanG);
            float db = Math.abs(this.bucketLinB[b] / a - meanB);
            if (dr + dg + db > 0.20f) {
                return false;
            }
        }
        return true;
    }

    private void writePatch(
            int slot,
            float localPosX, float localPosY, float localPosZ,
            float nx, float ny, float nz,
            float tx, float ty, float tz,
            float hx, float hy,
            float flux,
            float fogStrength, float fogRadius,
            int rgb24,
            int blockLocalIdx, int emission, int flags
    ) {
        int fOff = slot * VoxelSectionData.PATCH_FLOAT_STRIDE;
        this.outPatchFloats[fOff] = localPosX;
        this.outPatchFloats[fOff + 1] = localPosY;
        this.outPatchFloats[fOff + 2] = localPosZ;
        this.outPatchFloats[fOff + 3] = nx;
        this.outPatchFloats[fOff + 4] = ny;
        this.outPatchFloats[fOff + 5] = nz;
        this.outPatchFloats[fOff + 6] = tx;
        this.outPatchFloats[fOff + 7] = ty;
        this.outPatchFloats[fOff + 8] = tz;
        this.outPatchFloats[fOff + 9] = hx;
        this.outPatchFloats[fOff + 10] = hy;
        this.outPatchFloats[fOff + 11] = flux;
        this.outPatchFloats[fOff + 12] = fogStrength;
        this.outPatchFloats[fOff + 13] = fogRadius;

        int iOff = slot * VoxelSectionData.PATCH_INT_STRIDE;
        this.outPatchInts[iOff] = rgb24 & 0x00FFFFFF;
        this.outPatchInts[iOff + 1] = VoxelSectionData.packPatchMeta(blockLocalIdx, emission, flags);
    }

    /**
     * Clips a baked quad's 3D block-local corners against {@code info}'s sprite-local emitting
     * sub-rect {@code [uMin, uMax] x [vMin, vMax]} via exact 2x2 UV-to-3D affine inversion.
     *
     * @return {@code false} if the quad's UV range does not intersect the emitting sub-rect
     */
    private boolean clipQuadToSpriteSubRect(
            int pOff,
            int uvOff,
            TextureAtlasSprite sprite,
            SpriteEmissiveAnalyzer.SpriteEmitInfo info,
            float[] outPts12
    ) {
        if ((!info.isPartialEmissive && !info.hasLabPbrEmissive) || sprite == null) {
            System.arraycopy(this.qPos, pOff, outPts12, 0, 12);
            return true;
        }
        float su0 = sprite.getU0();
        float su1 = sprite.getU1();
        float sv0 = sprite.getV0();
        float sv1 = sprite.getV1();
        float sdu = su1 - su0;
        float sdv = sv1 - sv0;
        if (Math.abs(sdu) < 1e-6f || Math.abs(sdv) < 1e-6f) {
            System.arraycopy(this.qPos, pOff, outPts12, 0, 12);
            return true;
        }

        // Convert atlas UVs to sprite-local [0..1] UVs
        float lu0 = (this.qUv[uvOff] - su0) / sdu;
        float lv0 = (this.qUv[uvOff + 1] - sv0) / sdv;
        float lu1 = (this.qUv[uvOff + 2] - su0) / sdu;
        float lv1 = (this.qUv[uvOff + 3] - sv0) / sdv;
        float lu2 = (this.qUv[uvOff + 4] - su0) / sdu;
        float lv2 = (this.qUv[uvOff + 5] - sv0) / sdv;
        float lu3 = (this.qUv[uvOff + 6] - su0) / sdu;
        float lv3 = (this.qUv[uvOff + 7] - sv0) / sdv;

        float qUMin = Math.min(Math.min(lu0, lu1), Math.min(lu2, lu3));
        float qUMax = Math.max(Math.max(lu0, lu1), Math.max(lu2, lu3));
        float qVMin = Math.min(Math.min(lv0, lv1), Math.min(lv2, lv3));
        float qVMax = Math.max(Math.max(lv0, lv1), Math.max(lv2, lv3));

        float cU0 = Math.max(qUMin, info.uMin);
        float cU1 = Math.min(qUMax, info.uMax);
        float cV0 = Math.max(qVMin, info.vMin);
        float cV1 = Math.min(qVMax, info.vMax);
        if (cU1 <= cU0 + 1e-4f || cV1 <= cV0 + 1e-4f) {
            return false;
        }

        // Solve 2x2 UV basis from edges (v1 - v0) and (v3 - v0)
        float du1 = lu1 - lu0, dv1 = lv1 - lv0;
        float du2 = lu3 - lu0, dv2 = lv3 - lv0;
        float det = du1 * dv2 - dv1 * du2;
        if (Math.abs(det) < 1e-6f) {
            System.arraycopy(this.qPos, pOff, outPts12, 0, 12);
            return true;
        }
        float invDet = 1.0f / det;

        float p0x = this.qPos[pOff], p0y = this.qPos[pOff + 1], p0z = this.qPos[pOff + 2];
        float d1x = this.qPos[pOff + 3] - p0x, d1y = this.qPos[pOff + 4] - p0y, d1z = this.qPos[pOff + 5] - p0z;
        float d2x = this.qPos[pOff + 9] - p0x, d2y = this.qPos[pOff + 10] - p0y, d2z = this.qPos[pOff + 11] - p0z;

        // Map the 4 clipped UV corners (cU0,cV0), (cU0,cV1), (cU1,cV1), (cU1,cV0) into 3D
        mapUvCornerTo3d(cU0, cV0, lu0, lv0, du1, dv1, du2, dv2, invDet, p0x, p0y, p0z, d1x, d1y, d1z, d2x, d2y, d2z, outPts12, 0);
        mapUvCornerTo3d(cU0, cV1, lu0, lv0, du1, dv1, du2, dv2, invDet, p0x, p0y, p0z, d1x, d1y, d1z, d2x, d2y, d2z, outPts12, 3);
        mapUvCornerTo3d(cU1, cV1, lu0, lv0, du1, dv1, du2, dv2, invDet, p0x, p0y, p0z, d1x, d1y, d1z, d2x, d2y, d2z, outPts12, 6);
        mapUvCornerTo3d(cU1, cV0, lu0, lv0, du1, dv1, du2, dv2, invDet, p0x, p0y, p0z, d1x, d1y, d1z, d2x, d2y, d2z, outPts12, 9);
        return true;
    }

    private static void mapUvCornerTo3d(
            float u, float v,
            float u0, float v0,
            float du1, float dv1, float du2, float dv2, float invDet,
            float p0x, float p0y, float p0z,
            float d1x, float d1y, float d1z,
            float d2x, float d2y, float d2z,
            float[] out, int outOff
    ) {
        float du = u - u0;
        float dv = v - v0;
        float a = Math.clamp((du * dv2 - dv * du2) * invDet, 0.0f, 1.0f);
        float b = Math.clamp((du1 * dv - dv1 * du) * invDet, 0.0f, 1.0f);
        out[outOff] = p0x + a * d1x + b * d2x;
        out[outOff + 1] = p0y + a * d1y + b * d2y;
        out[outOff + 2] = p0z + a * d1z + b * d2z;
    }

    private static int quantizeNormalToBucket(float nx, float ny, float nz) {
        float ax = Math.abs(nx);
        float ay = Math.abs(ny);
        float az = Math.abs(nz);
        if (ax >= ay && ax >= az) {
            return nx >= 0.0f ? 0 : 1; // +X : -X
        }
        if (ay >= ax && ay >= az) {
            return ny >= 0.0f ? 2 : 3; // +Y : -Y
        }
        return nz >= 0.0f ? 4 : 5;     // +Z : -Z
    }

    private static float axisCenter(int axis, float cx, float cy, float cz) {
        return switch (axis) {
            case 0 -> cx;
            case 1 -> cy;
            default -> cz;
        };
    }

    private static int calibrateLinearToRgb24(float linR, float linG, float linB, int fallbackRgb24, int emission) {
        float peak = Math.max(linR, Math.max(linG, linB));
        if (!Float.isFinite(peak) || peak < 1e-4f) {
            return fallbackRgb24 & 0x00FFFFFF;
        }
        float scale;
        if (peak > 1.0f) {
            scale = 1.0f / peak;
        } else if (emission <= 6) {
            // Preserve natural linear exitance for low-emission dark-crust blocks (e.g., magma_block)
            scale = 1.0f;
        } else if (peak < 0.65f) {
            // Preserve vivid emissive chromaticity when linear peak is modest (e.g. colored lamps/LEDs)
            float maxBoost = (emission >= 10) ? 3.0f : (1.0f + 0.5f * (emission - 6));
            scale = Math.min(0.85f / peak, maxBoost);
        } else {
            scale = 1.0f;
        }
        return SpriteEmissiveAnalyzer.linearRgbToSrgb24(linR * scale, linG * scale, linB * scale);
    }

    private TerrainRenderType effectiveQuadRenderType(ChunkSectionLayer layer) {
        if (layer == null) {
            return this.renderType;
        }
        return TerrainRenderType.getRemapped(TerrainRenderType.get(layer));
    }

    private TerrainBuilder getBufferBuilder(ChunkSectionLayer layer, TerrainRenderType effectiveRenderType) {
        if (layer == null) {
            return this.terrainBuilder;
        } else {
            TerrainBuilder bufferBuilder = this.resources.builderPack.builder(effectiveRenderType);
            bufferBuilder.setBlockAttributes(this.blockState);

            return bufferBuilder;
        }
    }

    public void bufferQuad(TerrainBuilder terrainBuilder, Vector3f pos, ModelQuadView quad, QuadLightData quadLightData) {
        bufferQuad(terrainBuilder, this.renderType, pos, quad, quadLightData, false);
    }

    private static boolean isInwardGlassPaneBackSheet(MutableQuadViewImpl quad) {
        Vector3fc fn = quad.faceNormal();
        float nx = fn.x();
        float nz = fn.z();
        if (Math.abs(nx) > 0.9f) {
            float qx = 0.25f * (quad.x(0) + quad.x(1) + quad.x(2) + quad.x(3));
            return (Math.abs(qx - 0.4375f) < 0.005f && nx > 0.5f)
                    || (Math.abs(qx - 0.5625f) < 0.005f && nx < -0.5f);
        }
        if (Math.abs(nz) > 0.9f) {
            float qz = 0.25f * (quad.z(0) + quad.z(1) + quad.z(2) + quad.z(3));
            return (Math.abs(qz - 0.4375f) < 0.005f && nz > 0.5f)
                    || (Math.abs(qz - 0.5625f) < 0.005f && nz < -0.5f);
        }
        return false;
    }

    private static float preserveSubLsbOffset(float c) {
        float nearestSixteenth = Math.round(c * 16.0f) * 0.0625f;
        float delta = c - nearestSixteenth;
        float absDelta = Math.abs(delta);
        if (absDelta > 1e-6f && absDelta < 0.0004f) {
            return nearestSixteenth + Math.copySign(QUANT_LSB, delta);
        }
        return c;
    }

    private void bufferQuad(TerrainBuilder terrainBuilder, TerrainRenderType effectiveRenderType, Vector3f pos, ModelQuadView quad, QuadLightData quadLightData, boolean preserveSubLsbOffsets) {
        QuadFacing quadFacing = quad.getQuadFacing();

        if (effectiveRenderType == TerrainRenderType.TRANSLUCENT || !this.backFaceCulling) {
            quadFacing = QuadFacing.UNDEFINED;
        }

        TerrainBufferBuilder bufferBuilder = terrainBuilder.getBufferBuilder(quadFacing.ordinal());

        int packedNormal = quad.getNormal();

        float[] brightnessArr = quadLightData.br;
        int[] lights = quadLightData.lm;

        // Rotate triangles if needed to fix AO anisotropy
        int idx = QuadUtils.getIterationStartIdx(brightnessArr, lights);

        bufferBuilder.ensureCapacity();

        for (byte i = 0; i < 4; ++i) {
            float qx = quad.getX(idx);
            float qy = quad.getY(idx);
            float qz = quad.getZ(idx);
            if (preserveSubLsbOffsets) {
                qx = preserveSubLsbOffset(qx);
                qy = preserveSubLsbOffset(qy);
                qz = preserveSubLsbOffset(qz);
            }
            final float x = pos.x() + qx;
            final float y = pos.y() + qy;
            final float z = pos.z() + qz;

            final int quadColor = quad.getColor(idx);

            int color = ColorUtil.ARGB.toRGBA(quadColor);

            final int light = lights[idx];
            final float u = quad.getU(idx);
            final float v = quad.getV(idx);

            bufferBuilder.vertex(x, y, z, color, u, v, light, packedNormal);

            idx = (idx + 1) & 0b11;
        }

    }

}
