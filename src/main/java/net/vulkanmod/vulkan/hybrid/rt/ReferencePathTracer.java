package net.vulkanmod.vulkan.hybrid.rt;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.LabPbrAtlasLoader;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.SharedDummyResources;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * P1-E Integrated Unbiased Reference Path Tracer ({@code ref_pathtracer.comp}).
 *
 * <p>Progressive FP32 ({@code R32G32B32A32_SFLOAT}) multi-bounce Monte Carlo path tracer using
 * pure Burley (2020) Owen-scrambled Sobol sampling, Bounded VNDF GGX + symmetric Kulla-Conty
 * multi-scattering, two-sided Veach MIS, and hardware {@code VK_KHR_ray_query} visibility.
 * Lazily allocates zero GPU memory unless {@code -Dvulkanmod.hybrid.refPt=true} is set.</p>
 */
public final class ReferencePathTracer {

    // 2 mat4 (128) + 14 vec4/ivec4 (224) = 352 bytes (lockstep with ref_pathtracer.comp RefPtParams)
    public static final int PARAMS_BYTES = 352;

    public static final int AOV_TOTAL_HDR = 0;
    public static final int AOV_DIRECT = 1;
    public static final int AOV_INDIRECT_DIFFUSE = 2;
    public static final int AOV_INDIRECT_SPECULAR = 3;
    public static final int AOV_WHITE_FURNACE = 4;

    private static final int FLAG_USE_GBUFFER_PRIMARY = 1 << 0;
    private static final int FLAG_WHITE_FURNACE = 1 << 1;
    private static final int FLAG_RESET_ACCUM = 1 << 2;
    private static final int FLAG_ATMO_ACTIVE = 1 << 3;

    // Physical solar angular half-angle: 0.2666 deg = 0.004653048 rad (0.5332 deg diameter)
    private static final float DEFAULT_SUN_ANGULAR_RADIUS_RAD = 0.004653048f;
    private static final float DEFAULT_MOON_ANGULAR_RADIUS_RAD = 0.004537856f;

    private static final boolean CLI_ENABLED = Boolean.getBoolean("vulkanmod.hybrid.refPt");
    private static final int CLI_TARGET_SPP = Math.max(1, Integer.getInteger("vulkanmod.hybrid.refPtTargetSpp", 256));
    private static final int CLI_MAX_BOUNCES = Math.clamp(Integer.getInteger("vulkanmod.hybrid.refPtMaxBounces", 8), 1, 16);
    private static final boolean CLI_WHITE_FURNACE = Boolean.getBoolean("vulkanmod.hybrid.refPtWhiteFurnace");
    private static final int CLI_AOV = CLI_WHITE_FURNACE
            ? AOV_WHITE_FURNACE
            : Math.clamp(Integer.getInteger("vulkanmod.hybrid.refPtAov", AOV_TOTAL_HDR), AOV_TOTAL_HDR, AOV_WHITE_FURNACE);
    private static final boolean CLI_USE_GBUFFER_PRIMARY = parseBoolProp("vulkanmod.hybrid.refPtUseGbufferPrimary", true);
    private static final int CLI_SPP_PER_FRAME = Math.clamp(Integer.getInteger("vulkanmod.hybrid.refPtSppPerFrame", 1), 1, 16);

    private int renderWidth;
    private int renderHeight;
    private int framesNum;

    private VulkanImage accumImg;
    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline pipeline;
    private boolean pipelineUseRt = false;
    private boolean pipelinePosFetch = false;

    private StorageBufferDescriptor pParamsDesc;
    private StorageBufferDescriptor pLightsDesc;
    private StorageBufferDescriptor pLightGridDesc;
    private ImageDescriptor pDepthDesc;
    private ImageDescriptor pNormalDesc;
    private ImageDescriptor pAlbedoDesc;
    private ImageDescriptor pEmissiveDesc;
    private ImageDescriptor pSkyViewDesc;
    private ImageDescriptor pSkyCloudEnvDesc;
    private ImageDescriptor pTransLutDesc;
    private ImageDescriptor pVoxelOccDesc;
    private ImageDescriptor pVoxelAlbedoDesc;
    private ImageDescriptor pVoxelSupermaskDesc;
    private ImageDescriptor pAccumDesc;
    private ImageDescriptor pOutHdrDesc;
    private StorageBufferDescriptor pAtmoParamsDesc;
    private StorageBufferDescriptor pDynLightsDesc;
    private AccelerationStructureDescriptor pTlasDesc;
    private StorageBufferDescriptor pSectionMetaDesc;
    private ImageDescriptor pBlockAtlasDesc;
    private ImageDescriptor pMaterialAtlasDesc;

    private int accumulatedSpp = 0;
    private boolean pendingClear = true;
    private boolean loggedTargetReached = false;

    // Camera-motion auto-reset state (zero per-frame allocations)
    private boolean hasPrevCamera = false;
    private double prevCamX = 0.0;
    private double prevCamY = 0.0;
    private double prevCamZ = 0.0;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private final Matrix4f prevUnjitteredVP = new Matrix4f();

    private static boolean parseBoolProp(String key, boolean defaultVal) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) {
            return defaultVal;
        }
        String norm = raw.trim().toLowerCase();
        if ("true".equals(norm) || "1".equals(norm) || "yes".equals(norm) || "on".equals(norm)) {
            return true;
        }
        if ("false".equals(norm) || "0".equals(norm) || "no".equals(norm) || "off".equals(norm)) {
            return false;
        }
        return defaultVal;
    }

    public boolean isEnabled() {
        return CLI_ENABLED;
    }

    public int getTargetSpp() {
        return CLI_TARGET_SPP;
    }

    public int getMaxBounces() {
        return CLI_MAX_BOUNCES;
    }

    public int getAovMode() {
        return CLI_AOV;
    }

    public boolean isWhiteFurnace() {
        return CLI_WHITE_FURNACE || CLI_AOV == AOV_WHITE_FURNACE;
    }

    public boolean isUseGbufferPrimary() {
        return CLI_USE_GBUFFER_PRIMARY;
    }

    public int getAccumulatedSpp() {
        return this.accumulatedSpp;
    }

    public boolean isTargetReached() {
        return CLI_ENABLED && this.accumulatedSpp >= CLI_TARGET_SPP;
    }

    public VulkanImage getAccumImage() {
        return this.accumImg;
    }

    public void init(int renderW, int renderH, int framesNum) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.framesNum = Math.max(1, framesNum);

        // Zero VRAM / zero pipeline allocation when disabled (normal gameplay)
        if (!CLI_ENABLED) {
            return;
        }

        createAccumImage();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid RefPtParams", PARAMS_BYTES, this.framesNum);
        initDescriptors();
        buildPipeline();
        resetAccumulation();

        Initializer.LOGGER.info(
                "[ReferencePathTracer] Enabled ({}x{}, targetSpp={}, maxBounces={}, aov={}, whiteFurnace={}, gbufferPrimary={}, sppPerFrame={})",
                this.renderWidth, this.renderHeight, CLI_TARGET_SPP, CLI_MAX_BOUNCES,
                CLI_AOV, isWhiteFurnace(), CLI_USE_GBUFFER_PRIMARY, CLI_SPP_PER_FRAME
        );
    }

    private void createAccumImage() {
        this.accumImg = HybridResourceUtil.freeImage(this.accumImg);
        this.accumImg = VulkanImage.builder(this.renderWidth, this.renderHeight)
                .setName("Hybrid RefPtAccumFP32")
                .setFormat(VK_FORMAT_R32G32B32A32_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
    }

    private void initDescriptors() {
        this.pParamsDesc = new StorageBufferDescriptor(0, "RefPtParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pSkyViewDesc = new ImageDescriptor(7, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pSkyCloudEnvDesc = new ImageDescriptor(8, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pTransLutDesc = new ImageDescriptor(9, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pVoxelOccDesc = new ImageDescriptor(10, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pVoxelAlbedoDesc = new ImageDescriptor(11, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pVoxelSupermaskDesc = new ImageDescriptor(12, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pAccumDesc = new ImageDescriptor(13, "image2D", "accumImg", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.pOutHdrDesc = new ImageDescriptor(14, "image2D", "outHdrColor", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.pAtmoParamsDesc = new StorageBufferDescriptor(15, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pDynLightsDesc = new StorageBufferDescriptor(16, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pTlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pSectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pBlockAtlasDesc = new ImageDescriptor(19, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pMaterialAtlasDesc = new ImageDescriptor(20, "sampler2D", "uMaterialAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }

    private void buildPipeline() {
        this.pipeline = HybridResourceUtil.cleanUpPipeline(this.pipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelineUseRt = useRt;
        this.pipelinePosFetch = usePosFetch;

        ComputePipeline.Builder builder = ComputePipeline.builder("ref_pathtracer")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/ref_pathtracer.comp")
                .setShaderDefines(useRt
                        ? Map.of(
                                "HYBRID_USE_RT", "1",
                                "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0")
                        : Map.of("HYBRID_USE_RT", "0"))
                .addStorageBuffer(this.pParamsDesc)
                .addStorageBuffer(this.pLightsDesc)
                .addStorageBuffer(this.pLightGridDesc)
                .addImageDescriptor(this.pDepthDesc)
                .addImageDescriptor(this.pNormalDesc)
                .addImageDescriptor(this.pAlbedoDesc)
                .addImageDescriptor(this.pEmissiveDesc)
                .addImageDescriptor(this.pSkyViewDesc)
                .addImageDescriptor(this.pSkyCloudEnvDesc)
                .addImageDescriptor(this.pTransLutDesc)
                .addImageDescriptor(this.pVoxelOccDesc)
                .addImageDescriptor(this.pVoxelAlbedoDesc)
                .addImageDescriptor(this.pVoxelSupermaskDesc)
                .addImageDescriptor(this.pAccumDesc)
                .addImageDescriptor(this.pOutHdrDesc)
                .addStorageBuffer(this.pAtmoParamsDesc)
                .addStorageBuffer(this.pDynLightsDesc);

        if (useRt) {
            builder.addAccelerationStructure(this.pTlasDesc)
                    .addStorageBuffer(this.pSectionMetaDesc)
                    .addImageDescriptor(this.pBlockAtlasDesc)
                    .addImageDescriptor(this.pMaterialAtlasDesc);
        }
        this.pipeline = builder.build();
    }

    public void resize(int renderW, int renderH) {
        int w = Math.max(1, renderW);
        int h = Math.max(1, renderH);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        this.renderWidth = w;
        this.renderHeight = h;
        if (!CLI_ENABLED) {
            return;
        }
        createAccumImage();
        resetAccumulation();
    }

    public void recreateForFrames(int framesNum) {
        this.framesNum = Math.max(1, framesNum);
        if (!CLI_ENABLED) {
            return;
        }
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(this.framesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid RefPtParams", PARAMS_BYTES, this.framesNum);
        }
        if (this.pipeline != null) {
            buildPipeline();
        }
    }

    public void rebuildPipelinesForRt() {
        if (!CLI_ENABLED) {
            return;
        }
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        if (this.pipeline == null || this.pipelineUseRt != wantRt || this.pipelinePosFetch != wantPosFetch) {
            buildPipeline();
            resetAccumulation();
        }
    }

    public void resetAccumulation() {
        this.accumulatedSpp = 0;
        this.pendingClear = true;
        this.loggedTargetReached = false;
        this.hasPrevCamera = false;
    }

    private boolean detectCameraOrWorldReset(FrameLightingContext ctx) {
        if (ctx.cameraCut || !this.hasPrevCamera) {
            snapshotCamera(ctx);
            return true;
        }
        if (ctx.dimMode != this.prevDimMode
                || Math.abs(ctx.camX - this.prevCamX) > 1e-5
                || Math.abs(ctx.camY - this.prevCamY) > 1e-5
                || Math.abs(ctx.camZ - this.prevCamZ) > 1e-5
                || matrixDiffers(ctx.currUnjitteredVP, this.prevUnjitteredVP, 1e-4f)) {
            snapshotCamera(ctx);
            return true;
        }
        return false;
    }

    private void snapshotCamera(FrameLightingContext ctx) {
        this.hasPrevCamera = true;
        this.prevCamX = ctx.camX;
        this.prevCamY = ctx.camY;
        this.prevCamZ = ctx.camZ;
        this.prevDimMode = ctx.dimMode;
        this.prevUnjitteredVP.set(ctx.currUnjitteredVP);
    }

    private static boolean matrixDiffers(Matrix4f a, Matrix4f b, float eps) {
        return Math.abs(a.m00() - b.m00()) > eps || Math.abs(a.m01() - b.m01()) > eps
                || Math.abs(a.m02() - b.m02()) > eps || Math.abs(a.m03() - b.m03()) > eps
                || Math.abs(a.m10() - b.m10()) > eps || Math.abs(a.m11() - b.m11()) > eps
                || Math.abs(a.m12() - b.m12()) > eps || Math.abs(a.m13() - b.m13()) > eps
                || Math.abs(a.m20() - b.m20()) > eps || Math.abs(a.m21() - b.m21()) > eps
                || Math.abs(a.m22() - b.m22()) > eps || Math.abs(a.m23() - b.m23()) > eps
                || Math.abs(a.m30() - b.m30()) > eps || Math.abs(a.m31() - b.m31()) > eps
                || Math.abs(a.m32() - b.m32()) > eps || Math.abs(a.m33() - b.m33()) > eps;
    }

    /**
     * Dispatches 1 frame of progressive unbiased path tracing into {@code accumImg} ({@code RGBA32F})
     * and writes the preview linear HDR mean into {@code outHdrColor} ({@code RGBA16F}, transitioned
     * back to {@code SHADER_READ_ONLY_OPTIMAL} after dispatch).
     */
    public void dispatch(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            MrtGbuffer gbuffer,
            VulkanImage outHdrColor,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            AtmosphereManager atmosphereManager,
            StorageBuffer dynLightsBuf
    ) {
        if (!CLI_ENABLED || cmd == null || ctx == null || gbuffer == null || outHdrColor == null
                || voxelWorld == null || lightGrid == null) {
            return;
        }
        if (this.accumImg == null || this.paramsBuffers == null || this.pipeline == null) {
            init(ctx.renderWidth > 0 ? ctx.renderWidth : this.renderWidth,
                    ctx.renderHeight > 0 ? ctx.renderHeight : this.renderHeight,
                    Math.max(1, Renderer.getFramesNum()));
        }
        if (ctx.renderWidth > 0 && ctx.renderHeight > 0
                && (ctx.renderWidth != this.renderWidth || ctx.renderHeight != this.renderHeight)) {
            resize(ctx.renderWidth, ctx.renderHeight);
        }
        rebuildPipelinesForRt();

        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null || this.accumImg == null || this.pipeline == null) {
            return;
        }

        SharedDummyResources.ensureCleared(cmd);

        boolean resetThisFrame = detectCameraOrWorldReset(ctx) || this.pendingClear;
        if (resetThisFrame) {
            this.accumulatedSpp = 0;
            this.loggedTargetReached = false;
        }

        int remainingSpp = Math.max(0, CLI_TARGET_SPP - this.accumulatedSpp);
        int sppThisFrame = Math.min(CLI_SPP_PER_FRAME, remainingSpp);
        int baseSppIndex = this.accumulatedSpp;

        boolean hasRt = rtManager != null && rtManager.isActive();
        int rtFlags = hasRt ? rtManager.getRtFlags() : 0;
        boolean atmoActive = atmosphereManager != null && atmosphereManager.getSkyViewLUT() != null;

        int ptFlags = 0;
        if (CLI_USE_GBUFFER_PRIMARY) {
            ptFlags |= FLAG_USE_GBUFFER_PRIMARY;
        }
        if (isWhiteFurnace()) {
            ptFlags |= FLAG_WHITE_FURNACE;
        }
        if (resetThisFrame) {
            ptFlags |= FLAG_RESET_ACCUM;
        }
        if (atmoActive) {
            ptFlags |= FLAG_ATMO_ACTIVE;
        }

        int anchorX = hasRt ? (int) Math.floor(rtManager.getTlasAnchorX()) : 0;
        int anchorY = hasRt ? (int) Math.floor(rtManager.getTlasAnchorY()) : 0;
        int anchorZ = hasRt ? (int) Math.floor(rtManager.getTlasAnchorZ()) : 0;

        this.paramWriter.reset(paramsBuf)
                .putMat4(ctx.invCurrMVP)
                .putMat4(ctx.invCurrUnjitteredVP)
                .putVec4(ctx.sunDirX, ctx.sunDirY, ctx.sunDirZ, ctx.rawSunElevation)
                .putVec4(ctx.sunColorR, ctx.sunColorG, ctx.sunColorB, ctx.sunIntensity)
                .putVec4(ctx.voxelCamOffsetX, ctx.voxelCamOffsetY, ctx.voxelCamOffsetZ, ctx.rainWetness)
                .putVec4(ctx.gridCamOffsetX, ctx.gridCamOffsetY, ctx.gridCamOffsetZ, (float) ctx.activeLightCount)
                .putVec4(
                        hasRt ? rtManager.getTlasCamOffsetX() : 0.0f,
                        hasRt ? rtManager.getTlasCamOffsetY() : 0.0f,
                        hasRt ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        (float) rtFlags)
                .putVec4((float) ctx.camX, (float) ctx.camY, (float) ctx.camZ, ctx.timeSec)
                .putVec4(ctx.envFogRgb[0], ctx.envFogRgb[1], ctx.envFogRgb[2], ctx.eyeSkyLight)
                .putIVec4(ctx.voxelOriginModX, ctx.voxelOriginModY, ctx.voxelOriginModZ, ctx.dimMode)
                .putIVec4(ctx.gridOriginCellX, ctx.gridOriginCellY, ctx.gridOriginCellZ, ctx.isUnderwater ? 1 : 0)
                .putIVec4(this.renderWidth, this.renderHeight, ptFlags, ctx.frameCounter)
                .putIVec4(CLI_MAX_BOUNCES, CLI_AOV, baseSppIndex, sppThisFrame)
                .putVec4(
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterX() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterY() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterZ() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereRadius() : -1.0f)
                .putIVec4(anchorX, anchorY, anchorZ, 0)
                .putVec4(DEFAULT_SUN_ANGULAR_RADIUS_RAD, DEFAULT_MOON_ANGULAR_RADIUS_RAD, 0.0f, 0.0f)
                .finish(PARAMS_BYTES);

        Renderer.pushDebugSection("Hybrid_ReferencePathTracer");
        try (MemoryStack stack = stackPush()) {
            // Optional clear on first use or explicit reset
            if (this.pendingClear) {
                clearAccumToZero(cmd, stack);
                this.pendingClear = false;
            }

            // Pre-dispatch batched Sync2 barrier: accumImg (RW GENERAL) + outHdrColor (W GENERAL)
            VkImageMemoryBarrier2KHR.Buffer preBarriers = VkImageMemoryBarrier2KHR.calloc(2, stack);
            fillBarrier(preBarriers.get(0), this.accumImg,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_GENERAL);
            fillBarrier(preBarriers.get(1), outHdrColor,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_GENERAL);
            VkDependencyInfoKHR preDep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(preBarriers);
            vkCmdPipelineBarrier2KHR(cmd, preDep);

            // Bind descriptors
            this.pParamsDesc.setBuffer(paramsBuf);
            this.pLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.pLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.pDepthDesc.setImage(gbuffer.getDepth());
            this.pNormalDesc.setImage(gbuffer.getNormalMat());
            this.pAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.pEmissiveDesc.setImage(gbuffer.getEmissive());
            this.pSkyViewDesc.setImage(
                    (atmosphereManager != null && atmosphereManager.getSkyViewLUT() != null)
                            ? atmosphereManager.getSkyViewLUT()
                            : SharedDummyResources.getBlack2D());
            this.pSkyCloudEnvDesc.setImage(
                    (atmosphereManager != null && atmosphereManager.getSkyCloudEnvLUT() != null)
                            ? atmosphereManager.getSkyCloudEnvLUT()
                            : SharedDummyResources.getBlack2D());
            this.pTransLutDesc.setImage(
                    (atmosphereManager != null && atmosphereManager.getTransmittanceLUT() != null)
                            ? atmosphereManager.getTransmittanceLUT()
                            : SharedDummyResources.getWhite2D());
            this.pVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.pVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
            this.pVoxelSupermaskDesc.setImage(voxelWorld.getVoxelSupermask());
            this.pAccumDesc.setImage(this.accumImg);
            this.pOutHdrDesc.setImage(outHdrColor);
            this.pAtmoParamsDesc.setBuffer(
                    (atmosphereManager != null && atmosphereManager.getParamsBuffer(frameIndex) != null)
                            ? atmosphereManager.getParamsBuffer(frameIndex)
                            : SharedDummyResources.getZeroBuffer());
            this.pDynLightsDesc.setBuffer(
                    dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());

            if (this.pipelineUseRt) {
                long tlasHandle = hasRt ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
                long tlasGen = hasRt ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
                this.pTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);

                StorageBuffer metaBuf = hasRt ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
                this.pSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
                this.pBlockAtlasDesc.setImage(HybridResourceUtil.resolveBlockAtlas(SharedDummyResources.getBlack2D()));
                VulkanImage matAtlas = LabPbrAtlasLoader.getMaterialAtlasImage();
                this.pMaterialAtlasDesc.setImage(matAtlas != null ? matAtlas : SharedDummyResources.getBlack2D());
            }

            int gx = HybridResourceUtil.divUp(this.renderWidth, 8);
            int gy = HybridResourceUtil.divUp(this.renderHeight, 8);
            this.pipeline.dispatch(cmd, frameIndex, gx, gy, 1);

            // Post-dispatch barrier: transition outHdrColor -> SHADER_READ_ONLY_OPTIMAL for Upscaler/PostProcess
            VkImageMemoryBarrier2KHR.Buffer postBarriers = VkImageMemoryBarrier2KHR.calloc(1, stack);
            fillBarrier(postBarriers.get(0), outHdrColor,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            VkDependencyInfoKHR postDep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(postBarriers);
            vkCmdPipelineBarrier2KHR(cmd, postDep);
        } finally {
            Renderer.popDebugSection();
        }

        if (sppThisFrame > 0) {
            this.accumulatedSpp += sppThisFrame;
            if (!this.loggedTargetReached && this.accumulatedSpp >= CLI_TARGET_SPP) {
                this.loggedTargetReached = true;
                Initializer.LOGGER.info(
                        "[ReferencePathTracer] Target reached: {}/{} SPP (aov={}, maxBounces={})",
                        this.accumulatedSpp, CLI_TARGET_SPP, CLI_AOV, CLI_MAX_BOUNCES
                );
            }
        }
    }

    private void clearAccumToZero(VkCommandBuffer cmd, MemoryStack stack) {
        if (this.accumImg == null) {
            return;
        }
        VkImageMemoryBarrier2KHR.Buffer toClear = VkImageMemoryBarrier2KHR.calloc(1, stack);
        fillBarrier(toClear.get(0), this.accumImg,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkDependencyInfoKHR clearDep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pImageMemoryBarriers(toClear);
        vkCmdPipelineBarrier2KHR(cmd, clearDep);

        VkClearColorValue clearZero = VkClearColorValue.calloc(stack);
        VkImageSubresourceRange range = VkImageSubresourceRange.calloc(stack)
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(VK_REMAINING_MIP_LEVELS)
                .baseArrayLayer(0)
                .layerCount(VK_REMAINING_ARRAY_LAYERS);
        vkCmdClearColorImage(cmd, this.accumImg.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clearZero, range);
    }

    private static void fillBarrier(
            VkImageMemoryBarrier2 barrier,
            VulkanImage image,
            long dstStage,
            long dstAccess,
            int newLayout
    ) {
        int oldLayout = image.getCurrentLayout();
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VulkanImage.srcStageForLayout(oldLayout))
                .srcAccessMask(VulkanImage.srcAccessForLayout(oldLayout))
                .dstStageMask(dstStage)
                .dstAccessMask(dstAccess)
                .oldLayout(oldLayout)
                .newLayout(newLayout)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image.getId());
        barrier.subresourceRange()
                .aspectMask(image.aspect)
                .baseMipLevel(0)
                .levelCount(VK_REMAINING_MIP_LEVELS)
                .baseArrayLayer(0)
                .layerCount(VK_REMAINING_ARRAY_LAYERS);
        image.setCurrentLayout(newLayout);
    }

    public void cleanUp() {
        this.pipeline = HybridResourceUtil.cleanUpPipeline(this.pipeline);
        this.accumImg = HybridResourceUtil.freeImage(this.accumImg);
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        this.pipelineUseRt = false;
        this.pipelinePosFetch = false;
        resetAccumulation();
    }
}
