package net.vulkanmod.render.chunk.build.task;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderer;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.chunk.VisGraph;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.entity.BeaconBeamOwner;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.entity.TheEndGatewayBlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.build.RenderRegion;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.build.renderer.BlockRenderer;
import net.vulkanmod.render.chunk.build.renderer.FluidRenderer;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.build.thread.ThreadBuilderPack;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.VoxelBlockClassifier;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import org.jetbrains.annotations.Nullable;
import org.joml.Vector3d;
import org.joml.Vector3f;

public class BuildTask extends ChunkTask {
    @Nullable
    protected RenderRegion region;
    private final int originX;
    private final int originY;
    private final int originZ;
    private final int originGeneration;

    public BuildTask(RenderSection renderSection, RenderRegion renderRegion, Vector3d cameraPos, boolean highPriority) {
        super(renderSection, cameraPos);
        this.region = renderRegion;
        this.highPriority = highPriority;
        this.originX = renderSection.xOffset();
        this.originY = renderSection.yOffset();
        this.originZ = renderSection.zOffset();
        this.originGeneration = renderSection.getOriginGeneration();
    }

    public String name() {
        return "rend_chk_rebuild";
    }

    public Result runTask(BuilderResources builderResources) {
        long startTime = System.nanoTime();

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            return Result.CANCELLED;
        }

        float x = (float) this.cameraPos.x;
        float y = (float) this.cameraPos.y;
        float z = (float) this.cameraPos.z;
        CompileResult compileResult = this.compile(x, y, z, builderResources);

        CompiledSection compiledSection = new CompiledSection();
        compiledSection.blockEntities.addAll(compileResult.blockEntities);
        compiledSection.transparencyState = compileResult.transparencyState;
        compiledSection.isCompletelyEmpty = compileResult.renderedLayers.isEmpty();
        compiledSection.translucentTier = compileResult.translucentTier;
        compileResult.compiledSection = compiledSection;

        if (this.cancelled.get() || this.section.getOriginGeneration() != this.originGeneration) {
            compileResult.free();
            return Result.CANCELLED;
        }

        taskDispatcher.scheduleSectionUpdate(compileResult);

        float buildTime = (System.nanoTime() - startTime) * 0.000001f;
        if (BENCH) {
            builderResources.updateBuildStats((int) buildTime);
        }

        return Result.SUCCESSFUL;
    }

    private CompileResult compile(float camX, float camY, float camZ, BuilderResources builderResources) {
        CompileResult compileResult = new CompileResult(this.section, true, this.originX, this.originY, this.originZ, this.originGeneration);

        BlockPos startBlockPos = new BlockPos(this.originX, this.originY, this.originZ).immutable();
        VisGraph visGraph = new VisGraph();

        if (this.region == null) {
            compileResult.visibilitySet = visGraph.resolve();
            return compileResult;
        }

        Vector3f pos = builderResources.blockPosScratch;
        ThreadBuilderPack bufferBuilders = builderResources.builderPack;
        setupBufferBuilders(bufferBuilders);

        RenderRegion activeRegion = this.region;
        try {
        activeRegion.loadBlockStates(builderResources.blockDataScratch);
        activeRegion.initTintCache(
                builderResources.tintCache,
                builderResources.biomeOffsetScratch,
                builderResources.biomeOffsetStamp,
                builderResources.nextBiomeOffsetGeneration());

        builderResources.update(activeRegion, this.originX, this.originY, this.originZ);

        BlockRenderer blockRenderer = builderResources.blockRenderer;

        FluidRenderer fluidRenderer = builderResources.fluidRenderer;

        BlockPos.MutableBlockPos blockPos = builderResources.mutableBlockPos;
        BlockPos.MutableBlockPos neighborPos = builderResources.mutableNeighborPos;

        final boolean collectVoxels = HybridConfig.ENABLED;
        final int secX = this.originX >> 4;
        final int secY = this.originY >> 4;
        final int secZ = this.originZ >> 4;
        final int camSecX = Mth.floor(camX) >> 4;
        final int camSecY = Mth.floor(camY) >> 4;
        final int camSecZ = Mth.floor(camZ) >> 4;
        final int chebyshevChunkDist = Math.max(
                Math.abs(secX - camSecX),
                Math.max(Math.abs(secY - camSecY), Math.abs(secZ - camSecZ)));
        final boolean retainDenseVoxels = collectVoxels
                && chebyshevChunkDist <= VoxelSectionData.DENSE_VOXEL_RETAIN_RADIUS_CHUNKS;

        int[] voxelData = null;
        int[] aabbData = null;
        short[] skyColumnMask = null;
        final int[] voxelExtra = collectVoxels ? builderResources.voxelExtraScratch : null;
        int[] emissiveBuf = builderResources.emissiveScratch;
        int emissiveIntCount = 0;
        float[] patchFloatBuf = builderResources.patchFloatScratch;
        int[] patchIntBuf = builderResources.patchIntScratch;
        int patchCount = 0;
        boolean voxelNonEmpty = false;
        boolean voxelHasColoredGlass = false;

        for (int y = 0; y < 16; ++y) {
            for (int z = 0; z < 16; ++z) {
                for (int x = 0; x < 16; ++x) {
                    blockPos.set(this.originX + x, this.originY + y, this.originZ + z);

                    BlockState blockState = this.region.getBlockState(blockPos);
                    if (blockState.isSolidRender()) {
                        visGraph.setOpaque(blockPos);
                    }

                    if (blockState.hasBlockEntity()) {
                        BlockEntity blockEntity = this.region.getBlockEntity(blockPos);
                        if (blockEntity != null) {
                            this.handleBlockEntity(compileResult, blockEntity);
                        }
                    }

                    FluidState fluidState = blockState.getFluidState();
                    if (!fluidState.isEmpty()) {
                        fluidRenderer.renderLiquid(blockState, fluidState, blockPos);
                    }

                    boolean renderedModel = false;
                    if (blockState.getRenderShape() == RenderShape.MODEL) {
                        pos.set(blockPos.getX() & 15, blockPos.getY() & 15, blockPos.getZ() & 15);
                        blockRenderer.renderBlock(blockState, blockPos, pos);
                        renderedModel = true;
                    }

                    if (collectVoxels) {
                        int packedVoxel = VoxelBlockClassifier.classifyAndPack(blockState, fluidState, this.region, blockPos, voxelExtra);
                        int collectedEmQuads = renderedModel ? blockRenderer.getCollectedEmissiveQuadCount() : 0;
                        boolean isSculkExcluded = blockState.is(Blocks.SCULK) || blockState.is(Blocks.SCULK_VEIN);

                        if (packedVoxel != 0 || collectedEmQuads > 0) {
                            int vIdx = (y << 8) | (z << 4) | x;

                            int vtype = packedVoxel >>> 28;
                            int emission = (packedVoxel >>> 24) & 0xF;
                            int rgb24 = packedVoxel & 0x00FFFFFF;
                            int aux24 = (packedVoxel != 0) ? voxelExtra[0] : VoxelSectionData.FULL_AABB;

                            boolean isClassifiedEmissive = (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE
                                    || vtype == HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE
                                    || emission > 0);

                            // Geometry-aware emissive patch extraction from baked quads (F-01/F-02/F-03/F-07)
                            int builtPatches = 0;
                            if (collectedEmQuads > 0 && !isSculkExcluded) {
                                builtPatches = blockRenderer.buildEmissivePatches(
                                        blockState, x, y, z, emission, rgb24);
                            }

                            if (builtPatches > 0) {
                                int patchMaxEm = blockRenderer.getLastBuiltMaxEmission();
                                int patchDomRgb = blockRenderer.getLastBuiltDominantRgb24();
                                int faceMask6 = blockRenderer.getLastBuiltFaceMask6();
                                boolean patchPartialEm = blockRenderer.isLastBuiltPartialEmissive();
                                float patchEmCov = blockRenderer.getLastBuiltEmissiveCoverage();

                                // Promote blocks emitting via FRAPI quad.emissive() / BakedQuad.lightEmission() / LabPBR
                                if (packedVoxel == 0) {
                                    vtype = blockState.isSolidRender()
                                            ? HybridConfig.VOXEL_TYPE_EMISSIVE
                                            : HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                                    emission = patchMaxEm;
                                    rgb24 = patchDomRgb;
                                } else {
                                    if (patchMaxEm > emission) {
                                        emission = patchMaxEm;
                                    }
                                    if (vtype == HybridConfig.VOXEL_TYPE_SOLID) {
                                        vtype = HybridConfig.VOXEL_TYPE_EMISSIVE;
                                    } else if (vtype == HybridConfig.VOXEL_TYPE_PARTIAL || vtype == HybridConfig.VOXEL_TYPE_PARTIAL_OCTANT) {
                                        vtype = HybridConfig.VOXEL_TYPE_PARTIAL_EMISSIVE;
                                    }
                                    // Keep dark-crust partial/low-em block albedo in uVoxelAlbedoEmit instead of
                                    // overwriting with bright crack/hearth tint; only adopt patch RGB for uniform high-em blocks.
                                    if (patchDomRgb != 0 && !patchPartialEm && patchMaxEm > 6) {
                                        rgb24 = patchDomRgb;
                                    }
                                }
                                int voxelEmit = (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE && patchPartialEm && patchEmCov < 0.95f)
                                        ? Math.max(1, Math.round(emission * patchEmCov))
                                        : emission;
                                packedVoxel = VoxelSectionData.packVoxel(vtype, voxelEmit, rgb24);

                                // Pack 6-bit emissiveFaceMask into unused low 24 bits of uVoxelOccupancy for VOXEL_TYPE_EMISSIVE (4)
                                if (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE) {
                                    aux24 = VoxelSectionData.packEmissiveVoxelAux(faceMask6, 0);
                                }

                                float[] srcF = blockRenderer.getLastBuiltPatchFloats();
                                int[] srcI = blockRenderer.getLastBuiltPatchInts();
                                int[] order = blockRenderer.getLastBuiltPatchOrder();
                                for (int pi = 0; pi < builtPatches; pi++) {
                                    int srcSlot = order[pi];
                                    int sfOff = srcSlot * VoxelSectionData.PATCH_FLOAT_STRIDE;
                                    int siOff = srcSlot * VoxelSectionData.PATCH_INT_STRIDE;

                                    if ((patchCount + 1) * VoxelSectionData.PATCH_FLOAT_STRIDE > patchFloatBuf.length) {
                                        patchFloatBuf = java.util.Arrays.copyOf(patchFloatBuf, patchFloatBuf.length * 2);
                                        patchIntBuf = java.util.Arrays.copyOf(patchIntBuf, patchIntBuf.length * 2);
                                        builderResources.patchFloatScratch = patchFloatBuf;
                                        builderResources.patchIntScratch = patchIntBuf;
                                    }
                                    System.arraycopy(srcF, sfOff, patchFloatBuf, patchCount * VoxelSectionData.PATCH_FLOAT_STRIDE, VoxelSectionData.PATCH_FLOAT_STRIDE);
                                    System.arraycopy(srcI, siOff, patchIntBuf, patchCount * VoxelSectionData.PATCH_INT_STRIDE, VoxelSectionData.PATCH_INT_STRIDE);
                                    patchCount++;

                                    // Also append backward-compatible triple to emissiveBuf for LightGridManager
                                    if (emissiveIntCount + 3 > emissiveBuf.length) {
                                        emissiveBuf = java.util.Arrays.copyOf(emissiveBuf, emissiveBuf.length * 2);
                                        builderResources.emissiveScratch = emissiveBuf;
                                    }
                                    float bxLoc = Math.clamp(srcF[sfOff] - x, 0.0f, 0.9999f);
                                    float byLoc = Math.clamp(srcF[sfOff + 1] - y, 0.0f, 0.9999f);
                                    float bzLoc = Math.clamp(srcF[sfOff + 2] - z, 0.0f, 0.9999f);
                                    int subX = Math.min(15, Math.max(0, (int) Math.floor(bxLoc * 16.0f)));
                                    int subY = Math.min(15, Math.max(0, (int) Math.floor(byLoc * 16.0f)));
                                    int subZ = Math.min(15, Math.max(0, (int) Math.floor(bzLoc * 16.0f)));
                                    int subBits = (subX << 16) | (subY << 20) | (subZ << 24) | (1 << 28);
                                    int pEm = (srcI[siOff + 1] >>> 12) & 0xF;
                                    int pRgb = srcI[siOff] & 0x00FFFFFF;
                                    int pFog = VoxelSectionData.packFogParams(srcF[sfOff + 12], srcF[sfOff + 13]);
                                    emissiveBuf[emissiveIntCount++] = VoxelSectionData.packEmissiveMeta(x, y, z, pEm, subBits);
                                    emissiveBuf[emissiveIntCount++] = pRgb;
                                    emissiveBuf[emissiveIntCount++] = pFog;
                                }
                            } else if (isClassifiedEmissive && !isSculkExcluded) {
                                // Non-model emissive (lava, Blocks.LIGHT, END_PORTAL, BER-only glowing block without baked quads)
                                boolean modelProducedQuads = renderedModel && blockRenderer.emittedAnyQuadForBlock();
                                boolean isLava = blockState.is(Blocks.LAVA);
                                boolean occPosX = false, occNegX = false, occPosY = false, occNegY = false, occPosZ = false, occNegZ = false;
                                boolean occludedEmitter = false;
                                if (blockState.getBlock() instanceof net.minecraft.world.level.block.AbstractFurnaceBlock) {
                                    var facing = blockState.getValue(net.minecraft.world.level.block.AbstractFurnaceBlock.FACING);
                                    occludedEmitter = this.region.getBlockState(neighborPos.setWithOffset(blockPos, facing)).isSolidRender();
                                } else if (isLava || blockState.isSolidRender()) {
                                    int bx = blockPos.getX();
                                    int by = blockPos.getY();
                                    int bz = blockPos.getZ();
                                    occPosX = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx + 1, by, bz));
                                    occNegX = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx - 1, by, bz));
                                    occPosY = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by + 1, bz));
                                    occNegY = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by - 1, bz));
                                    occPosZ = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by, bz + 1));
                                    occNegZ = isEmitterOccludingNeighbor(blockState, neighborPos.set(bx, by, bz - 1));
                                    occludedEmitter = occPosX && occNegX && occPosY && occNegY && occPosZ && occNegZ;
                                }

                                // If a model DID emit quads on unculled faces yet 0 quads survived emissive filtering
                                // (e.g., furnace front covered by stone while dark back faces air), suppress light cleanly.
                                if (!occludedEmitter && !modelProducedQuads) {
                                    if (emissiveIntCount + 3 > emissiveBuf.length) {
                                        emissiveBuf = java.util.Arrays.copyOf(emissiveBuf, emissiveBuf.length * 2);
                                        builderResources.emissiveScratch = emissiveBuf;
                                    }
                                    emissiveBuf[emissiveIntCount++] = VoxelSectionData.packEmissiveMeta(x, y, z, emission, voxelExtra[1]);
                                    emissiveBuf[emissiveIntCount++] = rgb24;
                                    emissiveBuf[emissiveIntCount++] = voxelExtra[2];

                                    float fogStr = VoxelSectionData.unpackFogStrength(voxelExtra[2]);
                                    float fogRad = VoxelSectionData.unpackFogRadius(voxelExtra[2]);

                                    if (isLava) {
                                        // Emit oriented PLANAR_ONE_SIDED patches for each unoccluded lava face
                                        // (never collapsing lava into OMNI_SMALL with area=0.81 < 0.90).
                                        float lavaTopY = occPosY ? 1.0f : Math.clamp(fluidState.getOwnHeight(), 0.125f, 1.0f);
                                        int lavaFaceMask = 0;
                                        for (int face = 0; face < 6; face++) {
                                            boolean occ = switch (face) {
                                                case 0 -> occPosX;
                                                case 1 -> occNegX;
                                                case 2 -> occPosY;
                                                case 3 -> occNegY;
                                                case 4 -> occPosZ;
                                                default -> occNegZ;
                                            };
                                            if (occ) {
                                                continue;
                                            }
                                            lavaFaceMask |= (1 << face);
                                            if ((patchCount + 1) * VoxelSectionData.PATCH_FLOAT_STRIDE > patchFloatBuf.length) {
                                                patchFloatBuf = java.util.Arrays.copyOf(patchFloatBuf, patchFloatBuf.length * 2);
                                                patchIntBuf = java.util.Arrays.copyOf(patchIntBuf, patchIntBuf.length * 2);
                                                builderResources.patchFloatScratch = patchFloatBuf;
                                                builderResources.patchIntScratch = patchIntBuf;
                                            }
                                            float px, py, pz, nx, ny, nz, tx, ty, tz, hx, hy;
                                            switch (face) {
                                                case 0 -> { // +X
                                                    px = x + 0.995f; py = y + 0.5f * lavaTopY; pz = z + 0.5f;
                                                    nx = 1.0f; ny = 0.0f; nz = 0.0f;
                                                    tx = 0.0f; ty = 0.0f; tz = -1.0f;
                                                    hx = 0.5f; hy = 0.5f * lavaTopY;
                                                }
                                                case 1 -> { // -X
                                                    px = x + 0.005f; py = y + 0.5f * lavaTopY; pz = z + 0.5f;
                                                    nx = -1.0f; ny = 0.0f; nz = 0.0f;
                                                    tx = 0.0f; ty = 0.0f; tz = 1.0f;
                                                    hx = 0.5f; hy = 0.5f * lavaTopY;
                                                }
                                                case 2 -> { // +Y
                                                    px = x + 0.5f; py = y + lavaTopY; pz = z + 0.5f;
                                                    nx = 0.0f; ny = 1.0f; nz = 0.0f;
                                                    tx = 1.0f; ty = 0.0f; tz = 0.0f;
                                                    hx = 0.5f; hy = 0.5f;
                                                }
                                                case 3 -> { // -Y
                                                    px = x + 0.5f; py = y + 0.005f; pz = z + 0.5f;
                                                    nx = 0.0f; ny = -1.0f; nz = 0.0f;
                                                    tx = 1.0f; ty = 0.0f; tz = 0.0f;
                                                    hx = 0.5f; hy = 0.5f;
                                                }
                                                case 4 -> { // +Z
                                                    px = x + 0.5f; py = y + 0.5f * lavaTopY; pz = z + 0.995f;
                                                    nx = 0.0f; ny = 0.0f; nz = 1.0f;
                                                    tx = 1.0f; ty = 0.0f; tz = 0.0f;
                                                    hx = 0.5f; hy = 0.5f * lavaTopY;
                                                }
                                                default -> { // -Z
                                                    px = x + 0.5f; py = y + 0.5f * lavaTopY; pz = z + 0.005f;
                                                    nx = 0.0f; ny = 0.0f; nz = -1.0f;
                                                    tx = -1.0f; ty = 0.0f; tz = 0.0f;
                                                    hx = 0.5f; hy = 0.5f * lavaTopY;
                                                }
                                            }
                                            float faceArea = 4.0f * hx * hy;
                                            int pfOff = patchCount * VoxelSectionData.PATCH_FLOAT_STRIDE;
                                            patchFloatBuf[pfOff] = px;
                                            patchFloatBuf[pfOff + 1] = py;
                                            patchFloatBuf[pfOff + 2] = pz;
                                            patchFloatBuf[pfOff + 3] = nx;
                                            patchFloatBuf[pfOff + 4] = ny;
                                            patchFloatBuf[pfOff + 5] = nz;
                                            patchFloatBuf[pfOff + 6] = tx;
                                            patchFloatBuf[pfOff + 7] = ty;
                                            patchFloatBuf[pfOff + 8] = tz;
                                            patchFloatBuf[pfOff + 9] = hx;
                                            patchFloatBuf[pfOff + 10] = hy;
                                            patchFloatBuf[pfOff + 11] = (float) Math.PI * faceArea * emission;
                                            patchFloatBuf[pfOff + 12] = fogStr;
                                            patchFloatBuf[pfOff + 13] = fogRad;
                                            int piOff = patchCount * VoxelSectionData.PATCH_INT_STRIDE;
                                            patchIntBuf[piOff] = rgb24;
                                            patchIntBuf[piOff + 1] = VoxelSectionData.packPatchMeta(vIdx, emission, VoxelSectionData.PATCH_FLAG_PLANAR_ONE_SIDED);
                                            patchCount++;
                                        }
                                        if (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE) {
                                            aux24 = VoxelSectionData.packEmissiveVoxelAux(lavaFaceMask, 0);
                                        }
                                    } else {
                                        // Synthesize OMNI_SMALL patch ONLY for truly non-model emitters (Blocks.LIGHT, BER beacons/conduits, END_PORTAL).
                                        if ((patchCount + 1) * VoxelSectionData.PATCH_FLOAT_STRIDE > patchFloatBuf.length) {
                                            patchFloatBuf = java.util.Arrays.copyOf(patchFloatBuf, patchFloatBuf.length * 2);
                                            patchIntBuf = java.util.Arrays.copyOf(patchIntBuf, patchIntBuf.length * 2);
                                            builderResources.patchFloatScratch = patchFloatBuf;
                                            builderResources.patchIntScratch = patchIntBuf;
                                        }
                                        int sub = voxelExtra[1];
                                        boolean hasSub = (sub & (1 << 28)) != 0;
                                        float offX = hasSub ? (((sub >> 16) & 0xF) + 0.5f) / 16.0f : 0.5f;
                                        float offY = hasSub ? (((sub >> 20) & 0xF) + 0.5f) / 16.0f : 0.5f;
                                        float offZ = hasSub ? (((sub >> 24) & 0xF) + 0.5f) / 16.0f : 0.5f;
                                        float halfExt = 0.30f;
                                        float area = 4.0f * halfExt * halfExt;
                                        int pfOff = patchCount * VoxelSectionData.PATCH_FLOAT_STRIDE;
                                        patchFloatBuf[pfOff] = x + offX;
                                        patchFloatBuf[pfOff + 1] = y + offY;
                                        patchFloatBuf[pfOff + 2] = z + offZ;
                                        patchFloatBuf[pfOff + 3] = 0.0f;
                                        patchFloatBuf[pfOff + 4] = 0.0f;
                                        patchFloatBuf[pfOff + 5] = 0.0f;
                                        patchFloatBuf[pfOff + 6] = 1.0f;
                                        patchFloatBuf[pfOff + 7] = 0.0f;
                                        patchFloatBuf[pfOff + 8] = 0.0f;
                                        patchFloatBuf[pfOff + 9] = halfExt;
                                        patchFloatBuf[pfOff + 10] = halfExt;
                                        // Full 4*PI omni radiant flux so LightGridManager.calibratePatchPower divides by 4*PI cleanly.
                                        patchFloatBuf[pfOff + 11] = 4.0f * (float) Math.PI * area * emission;
                                        patchFloatBuf[pfOff + 12] = fogStr;
                                        patchFloatBuf[pfOff + 13] = fogRad;
                                        int piOff = patchCount * VoxelSectionData.PATCH_INT_STRIDE;
                                        patchIntBuf[piOff] = rgb24;
                                        patchIntBuf[piOff + 1] = VoxelSectionData.packPatchMeta(vIdx, emission, VoxelSectionData.PATCH_FLAG_OMNI_SMALL);
                                        patchCount++;

                                        if (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE) {
                                            aux24 = VoxelSectionData.packEmissiveVoxelAux(VoxelSectionData.FACE_MASK_ALL, 0);
                                        }
                                    }
                                } else if (vtype == HybridConfig.VOXEL_TYPE_EMISSIVE) {
                                    // Occluded / non-emitting back-face block: mark 0 emitting faces in uVoxelOccupancy
                                    aux24 = VoxelSectionData.packEmissiveVoxelAux(0, 0);
                                }
                            }

                            if (retainDenseVoxels && packedVoxel != 0) {
                                if (voxelData == null) {
                                    voxelData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                                    skyColumnMask = new short[VoxelSectionData.SKY_COLUMN_COUNT];
                                }
                                voxelData[vIdx] = packedVoxel;
                                if ((VoxelSectionData.SOLID_CEILING_VTYPE_MASK & (1 << (packedVoxel >>> 28))) != 0) {
                                    int colOff = (z << 4) | x;
                                    skyColumnMask[colOff] = (short) (skyColumnMask[colOff] | (1 << y));
                                }
                                if (aux24 != VoxelSectionData.FULL_AABB) {
                                    if (aabbData == null) {
                                        aabbData = new int[VoxelSectionData.VOXELS_PER_SECTION];
                                        java.util.Arrays.fill(aabbData, VoxelSectionData.FULL_AABB);
                                    }
                                    aabbData[vIdx] = aux24;
                                }
                            }
                            if (packedVoxel != 0 || builtPatches > 0) {
                                voxelNonEmpty = true;
                            }
                            if (vtype == HybridConfig.VOXEL_TYPE_COLORED_GLASS
                                    || blockState.is(Blocks.SLIME_BLOCK)
                                    || blockState.is(Blocks.HONEY_BLOCK)) {
                                voxelHasColoredGlass = true;
                            }
                        }
                    }
                }
            }
        }

        if (collectVoxels) {
            if (voxelNonEmpty) {
                // Trim pooled worker scratch into exact-sized immutable copies so VoxelSectionData never aliases BuilderResources.
                int[] finalEmissives = (emissiveIntCount > 0)
                        ? java.util.Arrays.copyOf(emissiveBuf, emissiveIntCount)
                        : null;
                float[] finalPatchFloats = (patchCount > 0)
                        ? java.util.Arrays.copyOf(patchFloatBuf, patchCount * VoxelSectionData.PATCH_FLOAT_STRIDE)
                        : null;
                int[] finalPatchInts = (patchCount > 0)
                        ? java.util.Arrays.copyOf(patchIntBuf, patchCount * VoxelSectionData.PATCH_INT_STRIDE)
                        : null;
                compileResult.voxelSectionData = new VoxelSectionData(
                        voxelData, aabbData, skyColumnMask,
                        finalEmissives, emissiveIntCount,
                        finalPatchFloats, finalPatchInts, patchCount,
                        true, voxelHasColoredGlass);
            } else {
                compileResult.voxelSectionData = VoxelSectionData.EMPTY;
            }
        }

        TerrainBuilder trasnlucentTerrainBuilder = bufferBuilders.builder(TerrainRenderType.TRANSLUCENT);
        var translucentUndefBuilder = trasnlucentTerrainBuilder.getBufferBuilder(QuadFacing.UNDEFINED.ordinal());
        int translucentMatMask = 0;
        if (translucentUndefBuilder.getVertices() > 0) {
            translucentMatMask = translucentUndefBuilder.getWrittenMatMask();
            trasnlucentTerrainBuilder.setupQuadSortingPoints();
            trasnlucentTerrainBuilder.setupQuadSorting(camX - (float) startBlockPos.getX(), camY - (float) startBlockPos.getY(), camZ - (float) startBlockPos.getZ());
            compileResult.transparencyState = trasnlucentTerrainBuilder.getSortState();
        }
        compileResult.translucentTier = RenderSection.classifyTranslucentTier(translucentMatMask);

        for (TerrainRenderType renderType : TerrainRenderType.VALUES) {
            TerrainBuilder builder = bufferBuilders.builder(renderType);

            if (!builder.isEmpty()) {
                TerrainBuilder.DrawState drawState = builder.endDrawing();
                UploadBuffer uploadBuffer = new UploadBuffer(builder, drawState);
                compileResult.renderedLayers.put(renderType, uploadBuffer);
            }

            builder.clear();
        }

        compileResult.visibilitySet = visGraph.resolve();
        } finally {
            activeRegion.detachScratch();
            builderResources.clearRegion();
            this.region = null;
        }
        return compileResult;
    }

    private boolean isEmitterOccludingNeighbor(BlockState emitterState, BlockPos neighborPos) {
        BlockState nState = this.region.getBlockState(neighborPos);
        return nState.isSolidRender() || nState.getBlock() == emitterState.getBlock();
    }

    private void setupBufferBuilders(ThreadBuilderPack builderPack) {
        for (TerrainRenderType renderType : TerrainRenderType.VALUES) {
            TerrainBuilder bufferBuilder = builderPack.builder(renderType);
            bufferBuilder.begin();
        }
    }

    private TerrainBuilder getTerrainBuilder(ThreadBuilderPack bufferBuilders, TerrainRenderType renderType) {
        renderType = compactRenderTypes(renderType);
        return bufferBuilders.builder(renderType);
    }

    private TerrainRenderType compactRenderTypes(TerrainRenderType renderType) {
        if (TerrainRenderType.useCompactOpaqueLayer()) {
            renderType = switch (renderType) {
                case SOLID, CUTOUT -> TerrainRenderType.CUTOUT;
                case TRANSLUCENT, TRIPWIRE -> TerrainRenderType.TRANSLUCENT;
            };
        } else {
            renderType = switch (renderType) {
                case SOLID -> TerrainRenderType.SOLID;
                case CUTOUT -> TerrainRenderType.CUTOUT;
                case TRANSLUCENT, TRIPWIRE -> TerrainRenderType.TRANSLUCENT;
            };
        }

        return renderType;
    }

    private <E extends BlockEntity> void handleBlockEntity(CompileResult compileResult, E blockEntity) {
        BlockEntityRenderer<E, BlockEntityRenderState> blockEntityRenderer = Minecraft.getInstance().getBlockEntityRenderDispatcher().getRenderer(blockEntity);
        if (blockEntityRenderer != null) {
            if (blockEntityRenderer.shouldRenderOffScreen()
                    || blockEntity instanceof BeaconBeamOwner
                    || blockEntity instanceof TheEndGatewayBlockEntity) {
                compileResult.globalBlockEntities.add(blockEntity);
            } else {
                compileResult.blockEntities.add(blockEntity);
            }
        }
    }
}
