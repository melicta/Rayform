package net.vulkanmod.render.chunk.build.thread;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.build.biome.BiomeData;
import net.vulkanmod.render.chunk.build.renderer.BlockRenderer;
import net.vulkanmod.render.chunk.build.renderer.FluidRenderer;
import net.vulkanmod.render.chunk.build.RenderRegion;
import net.vulkanmod.render.chunk.build.color.TintCache;
import net.vulkanmod.render.chunk.build.light.LightMode;
import net.vulkanmod.render.chunk.build.light.LightPipeline;
import net.vulkanmod.render.chunk.build.light.data.ArrayLightDataCache;
import net.vulkanmod.render.chunk.build.light.data.QuadLightData;
import net.vulkanmod.render.chunk.build.light.flat.FlatLightPipeline;
import net.vulkanmod.render.chunk.build.light.smooth.NewSmoothLightPipeline;
import net.vulkanmod.render.chunk.build.light.smooth.SmoothLightPipeline;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import org.joml.Vector3f;

import java.util.Arrays;

public class BuilderResources {
    public final ThreadBuilderPack builderPack = new ThreadBuilderPack();
    public final TintCache tintCache = new TintCache();

    public final BlockRenderer blockRenderer;
    public final FluidRenderer fluidRenderer;

    public final ArrayLightDataCache lightDataCache = new ArrayLightDataCache();
    public final QuadLightData quadLightData = new QuadLightData();

    // Per-worker pooled scratch arrays (zero contention, eliminates ~95+ KiB/section young-gen GC churn).
    public final BlockState[] blockDataScratch = new BlockState[RenderRegion.BLOCK_COUNT];
    public final float[] biomeOffsetScratch = new float[BiomeData.SIZE * 3];
    public final int[] biomeOffsetStamp = new int[BiomeData.SIZE];
    private int biomeOffsetGeneration = 0;

    public final Vector3f blockPosScratch = new Vector3f();
    public final BlockPos.MutableBlockPos mutableBlockPos = new BlockPos.MutableBlockPos();
    public final BlockPos.MutableBlockPos mutableNeighborPos = new BlockPos.MutableBlockPos();
    public final int[] voxelExtraScratch = new int[3];
    public int[] emissiveScratch = new int[48];
    public float[] patchFloatScratch = new float[16 * VoxelSectionData.PATCH_FLOAT_STRIDE];
    public int[] patchIntScratch = new int[16 * VoxelSectionData.PATCH_INT_STRIDE];

    private RenderRegion region;

    private int totalBuildTime = 0, buildCount = 0;

    public BuilderResources() {
        LightPipeline flatLightPipeline = new FlatLightPipeline(this.lightDataCache);

        LightPipeline smoothLightPipeline;
        if (Initializer.CONFIG.ambientOcclusion == LightMode.SUB_BLOCK) {
            smoothLightPipeline = new NewSmoothLightPipeline(lightDataCache);
        }
        else {
            smoothLightPipeline = new SmoothLightPipeline(lightDataCache);
        }

        this.blockRenderer = new BlockRenderer(flatLightPipeline, smoothLightPipeline);
        this.fluidRenderer = new FluidRenderer(flatLightPipeline, smoothLightPipeline);

        this.blockRenderer.setResources(this);
        this.fluidRenderer.setResources(this);
    }

    public void update(RenderRegion region, RenderSection renderSection) {
        this.update(region, renderSection.xOffset(), renderSection.yOffset(), renderSection.zOffset());
    }

    public void update(RenderRegion region, int originX, int originY, int originZ) {
        this.region = region;
        this.blockRenderer.prepareForWorld(region, true);

        this.lightDataCache.reset(region, originX, originY, originZ);
    }

    public void clearRegion() {
        this.region = null;
    }

    public int nextBiomeOffsetGeneration() {
        int gen = ++this.biomeOffsetGeneration;
        if (gen == 0) {
            Arrays.fill(this.biomeOffsetStamp, 0);
            gen = 1;
            this.biomeOffsetGeneration = 1;
        }
        return gen;
    }

    public void free() {
        builderPack.freeAll();
    }

    public void updateBuildStats(int buildTime) {
        this.buildCount++;
        this.totalBuildTime += buildTime;
    }

    public RenderRegion getRegion() {
        return region;
    }

    public int getTotalBuildTime() {
        return totalBuildTime;
    }

    public int getBuildCount() {
        return buildCount;
    }

    public void resetCounters() {
        totalBuildTime = 0;
        buildCount = 0;
    }
}
