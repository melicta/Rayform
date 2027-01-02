package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
import net.minecraft.client.TextureFilteringMethod;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.shader.PipelineConfigs;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtBufferUtil;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;

import java.util.List;
import java.util.Map;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdBeginRenderingKHR;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdEndRenderingKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Forward-lit translucent terrain pass executed at render resolution on {@code hdrColor}
 * after opaque + volumetric lighting, handling water absorption/refraction/caustics,
 * stained glass colored transmission, ice/slime/honey gels, and Nether portals.
 */
public class TranslucentPassManager {

    private final Matrix4f cloudShadowVP = new Matrix4f();
    private final Matrix4f farShadowVpBaked = new Matrix4f();
    private float cloudShadowOriginX = 0.0f;
    private float cloudShadowOriginZ = 0.0f;
    private float cloudShadowHalfExtent = 0.0f;
    private boolean cloudShadowActive = false;
    private final float[] envFogRgbScratch = new float[3];
    private final VulkanImage[] sampledBarrierBatch = new VulkanImage[16];
    private FrameLightingContext frameContext;
    private VulkanImage hizDepth;

    private int width;
    private int height;

    private VulkanImage hdrOpaqueBg;
    private GraphicsPipeline translucentPipeline;
    private GraphicsPipeline translucentNoWaterPipeline;
    private GraphicsPipeline translucentGlassOnlyPipeline;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor lightGridDesc;
    private StorageBufferDescriptor sectionMetaDesc;
    private StorageBufferDescriptor rippleGridDesc;
    private StorageBufferDescriptor dynLightsDesc;
    private StorageBufferDescriptor sharcKeysDesc;
    private StorageBufferDescriptor sharcResolvedDesc;
    private StorageBufferDescriptor voxelSkyColumnsDesc;
    private AccelerationStructureDescriptor tlasDesc;
    private boolean pipelineRtEnabled = false;
    private boolean pipelinePosFetchEnabled = false;
    private boolean pipelineDualSrcEnabled = false;
    private boolean pipelineInt64AtomicsEnabled = false;
    private long translucentAtlasSampler = 0L;
    private int cachedAtlasMaxLod = -1;
    private boolean cachedAtlasAnisotropy = false;
    private int cachedAtlasMaxAnisotropy = -1;
    private int cachedAtlasMipBiasBucket = 0;
    private boolean warnedNoDualSrc = false;

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    /**
     * Supplies the 7-mip min-depth Hi-Z pyramid from {@code RtSpecularManager} for hierarchical
     * water/glass SSR (pass {@code null} when specular / Hi-Z is inactive).
     */
    public void setHizDepth(VulkanImage hizDepth) {
        this.hizDepth = hizDepth;
    }

    public static void registerUniforms() {
        HybridUniformBank.registerTranslucentUniforms();
    }

    public void init(int renderWidth, int renderHeight) {
        this.width = Math.max(1, renderWidth);
        this.height = Math.max(1, renderHeight);
        createTargets();
        createPipeline();
    }

    private void createTargets() {
        this.hdrOpaqueBg = VulkanImage.builder(this.width, this.height)
                .setName("Hybrid TranslucentOpaqueBg")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createPipeline() {
        boolean useDualSrc = DeviceManager.dualSrcBlendSupported;
        if (!useDualSrc && !this.warnedNoDualSrc) {
            this.warnedNoDualSrc = true;
            Initializer.LOGGER.warn(
                    "[TranslucentPassManager] dualSrcBlend not supported; using standard premultiplied alpha fallback (HYBRID_DUAL_SRC_BLEND=0)"
            );
        }
        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "terrain_translucent")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "terrain_translucent")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_ALL_GRAPHICS)
                        .addUniform("mat4", "MVP")
                        .addUniform("mat4", "ShadowVP")
                        .addUniform("mat4", "InvCurrMVP")
                        .addUniform("vec4", "SunColorAndElev")
                        .addUniform("vec4", "TranslucentSunDir4")
                        .addUniform("vec4", "TranslucentCamTime4")
                        .addUniform("vec4", "TranslucentRenderSize4")
                        .addUniform("vec4", "VoxelCamOffset")
                        .addUniform("vec4", "VoxelOriginMod")
                        .addUniform("vec4", "LightGridCamOffset")
                        .addUniform("vec4", "LightGridOriginInfo")
                        .addUniform("mat4", "ModelViewMat")
                        .addUniform("vec4", "TranslucentEnvFog4")
                        .addUniform("vec4", "TranslucentEnvMeta4")
                        .addUniform("vec4", "TranslucentBlockFog4")
                        .addUniform("vec4", "TranslucentTlasOffset4")
                        .addUniform("vec4", "TranslucentRainRipple4")
                        .addUniform("mat4", "CloudShadowVP")
                        .addUniform("vec4", "CloudShadowBounds")
                        .addUniform("vec4", "TranslucentCloudMeta4")
                        .addUniform("vec4", "TranslucentTlasAnchor4")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .addImageDescriptor(4, "sampler2D", "HdrOpaqueBg", 1)
                .addImageDescriptor(5, "sampler2D", "GDepth", 2)
                .addImageDescriptor(6, "sampler2D", "ShadowMap", 3)
                .addImageDescriptor(7, "sampler2D", "ColoredShadowMap", 4)
                .addImageDescriptor(8, "sampler3D", "InIrc", 5)
                .addImageDescriptor(11, "sampler3D", "FroxelAccum", 6)
                .addImageDescriptor(12, "sampler2D", "SkyViewLUT", 7)
                .addImageDescriptor(13, "usampler3D", "VoxelOccupancy", 8)
                .addImageDescriptor(14, "sampler2D", "BlockFogHalf", 9)
                .addImageDescriptor(15, "sampler3D", "VoxelAlbedoEmit", 10)
                .addImageDescriptor(16, "sampler2D", "uMaterialAtlas", 16)
                .addImageDescriptor(20, "sampler2D", "SkyCloudEnvLUT", 11)
                .addImageDescriptor(21, "sampler3D", "AerialPerspectiveLUT", 12)
                .addImageDescriptor(22, "sampler2D", "BeerShadowMap", 13)
                .addImageDescriptor(24, "sampler2D", "CloudResolved", 14)
                .addImageDescriptor(25, "sampler2D", "CloudMeta", 15)
                .addImageDescriptor(28, "sampler2D", "HizDepth", 17)
                .build();

        this.lightsDesc = new StorageBufferDescriptor(9, "EmissiveLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.lightGridDesc = new StorageBufferDescriptor(10, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.rippleGridDesc = new StorageBufferDescriptor(19, "RainRippleGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.dynLightsDesc = new StorageBufferDescriptor(23, "DynamicLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.voxelSkyColumnsDesc = new StorageBufferDescriptor(29, "VoxelSkyColumnBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        boolean useInt64Atomics = useRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        this.pipelineRtEnabled = useRt;
        this.pipelinePosFetchEnabled = usePosFetch;
        this.pipelineDualSrcEnabled = useDualSrc;
        this.pipelineInt64AtomicsEnabled = useInt64Atomics;
        String dualSrcDefine = useDualSrc ? "1" : "0";
        List<AccelerationStructureDescriptor> asList = null;
        Map<String, String> defines;
        Map<String, String> noWaterDefines;
        Map<String, String> glassOnlyDefines = null;
        StorageBufferDescriptor[] ssbos;
        if (useRt) {
            this.tlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_FRAGMENT_BIT);
            this.sectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
            this.sharcKeysDesc = new StorageBufferDescriptor(26, "SharcKeysBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
            this.sharcResolvedDesc = new StorageBufferDescriptor(27, "SharcResolvedBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
            asList = List.of(this.tlasDesc);
            defines = Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                    "HYBRID_DUAL_SRC_BLEND", dualSrcDefine,
                    "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0",
                    "HYBRID_TRANSLUCENT_NO_WATER", "0",
                    "HYBRID_TRANSLUCENT_GLASS_ONLY", "0"
            );
            noWaterDefines = Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                    "HYBRID_DUAL_SRC_BLEND", dualSrcDefine,
                    "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0",
                    "HYBRID_TRANSLUCENT_NO_WATER", "1",
                    "HYBRID_TRANSLUCENT_GLASS_ONLY", "0"
            );
            glassOnlyDefines = Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                    "HYBRID_DUAL_SRC_BLEND", dualSrcDefine,
                    "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0",
                    "HYBRID_TRANSLUCENT_NO_WATER", "1",
                    "HYBRID_TRANSLUCENT_GLASS_ONLY", "1"
            );
            ssbos = new StorageBufferDescriptor[]{
                    this.lightsDesc, this.lightGridDesc, this.sectionMetaDesc,
                    this.rippleGridDesc, this.dynLightsDesc,
                    this.sharcKeysDesc, this.sharcResolvedDesc, this.voxelSkyColumnsDesc
            };
        } else {
            this.tlasDesc = null;
            this.sectionMetaDesc = null;
            this.sharcKeysDesc = null;
            this.sharcResolvedDesc = null;
            defines = Map.of(
                    "HYBRID_USE_RT", "0",
                    "HYBRID_RT_POSITION_FETCH", "0",
                    "HYBRID_DUAL_SRC_BLEND", dualSrcDefine,
                    "HYBRID_SHARC_INT64_ATOMICS", "0",
                    "HYBRID_TRANSLUCENT_NO_WATER", "0",
                    "HYBRID_TRANSLUCENT_GLASS_ONLY", "0"
            );
            noWaterDefines = Map.of(
                    "HYBRID_USE_RT", "0",
                    "HYBRID_RT_POSITION_FETCH", "0",
                    "HYBRID_DUAL_SRC_BLEND", dualSrcDefine,
                    "HYBRID_SHARC_INT64_ATOMICS", "0",
                    "HYBRID_TRANSLUCENT_NO_WATER", "1",
                    "HYBRID_TRANSLUCENT_GLASS_ONLY", "0"
            );
            ssbos = new StorageBufferDescriptor[]{
                    this.lightsDesc, this.lightGridDesc, this.rippleGridDesc,
                    this.dynLightsDesc, this.voxelSkyColumnsDesc
            };
        }

        this.translucentPipeline = PipelineManager.createHybridPipeline(
                "terrain_translucent",
                "hybrid",
                config,
                PipelineManager.getTerrainVertexFormat(),
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                MrtGbuffer.DEPTH_FORMAT,
                asList,
                defines,
                ssbos
        );
        for (var desc : this.translucentPipeline.getImageDescriptors()) {
            if (desc.getBinding() == 5) {
                desc.setLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            }
        }

        this.translucentNoWaterPipeline = PipelineManager.createHybridPipeline(
                "terrain_translucent_no_water",
                "hybrid",
                config,
                PipelineManager.getTerrainVertexFormat(),
                new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                MrtGbuffer.DEPTH_FORMAT,
                asList,
                noWaterDefines,
                ssbos
        );
        for (var desc : this.translucentNoWaterPipeline.getImageDescriptors()) {
            if (desc.getBinding() == 5) {
                desc.setLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            }
        }

        if (glassOnlyDefines != null) {
            this.translucentGlassOnlyPipeline = PipelineManager.createHybridPipeline(
                    "terrain_translucent_glass_only",
                    "hybrid",
                    config,
                    PipelineManager.getTerrainVertexFormat(),
                    new int[]{VK_FORMAT_R16G16B16A16_SFLOAT},
                    MrtGbuffer.DEPTH_FORMAT,
                    asList,
                    glassOnlyDefines,
                    ssbos
            );
            for (var desc : this.translucentGlassOnlyPipeline.getImageDescriptors()) {
                if (desc.getBinding() == 5) {
                    desc.setLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
                }
            }
        } else {
            this.translucentGlassOnlyPipeline = null;
        }
    }

    public void rebuildPipelineForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        boolean wantDualSrc = DeviceManager.dualSrcBlendSupported;
        boolean wantInt64Atomics = wantRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        if (this.pipelineRtEnabled != wantRt
                || this.pipelinePosFetchEnabled != wantPosFetch
                || this.pipelineDualSrcEnabled != wantDualSrc
                || this.pipelineInt64AtomicsEnabled != wantInt64Atomics) {
            this.translucentPipeline = HybridResourceUtil.cleanUpPipeline(this.translucentPipeline);
            this.translucentNoWaterPipeline = HybridResourceUtil.cleanUpPipeline(this.translucentNoWaterPipeline);
            this.translucentGlassOnlyPipeline = HybridResourceUtil.cleanUpPipeline(this.translucentGlassOnlyPipeline);
            createPipeline();
        }
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeTargets();
        this.width = w;
        this.height = h;
        createTargets();
    }

    public void setCloudShadowParams(Matrix4f vp, float originX, float originZ, float halfExtent, boolean active) {
        if (vp != null) {
            this.cloudShadowVP.set(vp);
        } else {
            this.cloudShadowVP.identity();
        }
        this.cloudShadowOriginX = originX;
        this.cloudShadowOriginZ = originZ;
        this.cloudShadowHalfExtent = halfExtent;
        this.cloudShadowActive = active && (vp != null);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VulkanImage blockFogVolume,
            float blockFogAnchorX,
            float blockFogAnchorY,
            float blockFogAnchorZ,
            boolean blockFogVolumeActive,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f modelView,
            Matrix4f projection,
            double camX, double camY, double camZ,
            float timeSec,
            float eyeSkyLight,
            StorageBuffer rippleGridBuf,
            boolean rippleGridActive,
            float rainLevel,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage cloudResolved,
            VulkanImage cloudMeta,
            boolean cloudsEnabled,
            float jitterUvX,
            float jitterUvY
    ) {
        render(cmd, frameIndex, gbuffer, hdrColor, froxelAccum, blockFogHalf, blockFogVolume,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                voxelWorld, shadowMap, giManager, lightGrid, rtManager, null,
                modelView, projection, camX, camY, camZ, timeSec, eyeSkyLight,
                rippleGridBuf, rippleGridActive, rainLevel, atmosphereManager, beerShadowMap,
                dynLightsBuf, cloudResolved, cloudMeta, cloudsEnabled, jitterUvX, jitterUvY);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VulkanImage blockFogVolume,
            float blockFogAnchorX,
            float blockFogAnchorY,
            float blockFogAnchorZ,
            boolean blockFogVolumeActive,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            Matrix4f modelView,
            Matrix4f projection,
            double camX, double camY, double camZ,
            float timeSec,
            float eyeSkyLight,
            StorageBuffer rippleGridBuf,
            boolean rippleGridActive,
            float rainLevel,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage cloudResolved,
            VulkanImage cloudMeta,
            boolean cloudsEnabled,
            float jitterUvX,
            float jitterUvY
    ) {
        if (this.translucentPipeline == null || hdrColor == null || gbuffer == null) {
            return;
        }
        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        if (worldRenderer == null || worldRenderer.getSectionGrid() == null) {
            return;
        }
        // F-12: skip the 9.45-16.0 MiB hdrColor -> hdrOpaqueBg copy and translucent pass entirely
        // when 0 translucent sections are visible in frustum (e.g. opaque / cave scenes).
        if (!worldRenderer.hasTranslucentSections()) {
            return;
        }
        // Wave P2.4: When RT=ON (glassRtActive in terrain_translucent.fsh:2354), ONLY MAT_WATER reads
        // HdrOpaqueBg (stained glass uses RT reflections instead of SSR). Skip the 16.74 MB copy and
        // its transfer barriers whenever no visible translucent section contains water.
        boolean isUnderwater = (this.frameContext != null)
                ? this.frameContext.isUnderwater
                : EnvironmentState.isCameraInWater(Minecraft.getInstance());
        boolean hasVisibleWater = worldRenderer.hasVisibleWaterSections();
        boolean glassRtActive = this.pipelineRtEnabled
                && rtManager != null
                && ((rtManager.getRtFlags() & RtBufferUtil.RT_FLAG_ACTIVE) != 0);
        boolean needOpaqueBgCopy = !glassRtActive || isUnderwater || hasVisibleWater;
        GraphicsPipeline waterPipe = this.translucentPipeline;
        GraphicsPipeline noWaterPipe = (this.pipelineRtEnabled && !glassRtActive)
                ? this.translucentPipeline
                : this.translucentNoWaterPipeline;
        GraphicsPipeline glassOnlyPipe = (glassRtActive && !isUnderwater)
                ? this.translucentGlassOnlyPipeline
                : null;

        boolean hasColoredShadow = shadowMap != null && shadowMap.hasColoredShadow();
        boolean effectiveRippleActive = rippleGridActive && (rippleGridBuf != null);
        boolean effectiveCloudsEnabled = cloudsEnabled && (cloudResolved != null) && (cloudMeta != null);
        boolean hasDynLights = (dynLightsBuf != null)
                && (dynLightsBuf.getDataPtr() == 0L || MemoryUtil.memGetInt(dynLightsBuf.getDataPtr()) > 0);
        // Reuse binding 6 (ShadowMap) + ShadowVP for Far CSM TLAS-exit handoff when RT skips Near CSM (0 new descriptors).
        boolean useFarCsmInSlot6 = HybridConfig.skipNearShadowMap()
                && shadowMap != null
                && shadowMap.hasFarCascade()
                && shadowMap.getFarDepthImage() != null
                && shadowMap.getFarDepthImage().getCurrentLayout() != VK_IMAGE_LAYOUT_UNDEFINED;
        StorageBuffer skyColBuf = (voxelWorld != null) ? voxelWorld.getSkyColumnBuffer() : null;
        boolean hasSkyColumnBuf = (skyColBuf != null);
        updateUniformBuffers(voxelWorld, shadowMap, hasColoredShadow, useFarCsmInSlot6, hasSkyColumnBuf, hasDynLights,
                rtManager, sharcCache, camX, camY, camZ, timeSec, eyeSkyLight,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                effectiveRippleActive, rainLevel, effectiveCloudsEnabled, jitterUvX, jitterUvY);

        Renderer renderer = Renderer.getInstance();
        renderer.endRenderPass(cmd);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TRANSLUCENT);
        Renderer.pushDebugSection("Hybrid_Translucent");

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var atlasTexView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) atlasTexView.texture();
        VulkanImage atlasImg = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImg.getSampler();

        try (MemoryStack stack = stackPush()) {
            // Ensure shared fallback dummy images are cleared and in SHADER_READ_ONLY_OPTIMAL outside the render pass.
            SharedDummyResources.ensureCleared(cmd);

            // Single-pass dual-source blend (HDR rgb + reactive alpha in outHdrAdd.a).
            if (needOpaqueBgCopy) {
                // Batch 1 (pre-copy): transition sampled images (if needed) + skyColumnBuf visibility + hdrColor -> TRANSFER_SRC + hdrOpaqueBg -> TRANSFER_DST.
                batchPreCopyBarriers(stack, cmd, atlasImg, shadowMap, useFarCsmInSlot6, skyColBuf, giManager, froxelAccum, blockFogHalf,
                        voxelWorld, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta, hdrColor, this.hdrOpaqueBg);

                // Snapshot opaque HDR once before rendering for water/RT-OFF glass screen-space refraction & SSR.
                copyImageCmd(stack, cmd, hdrColor, this.hdrOpaqueBg);

                // Batch 2 (post-copy / pre-render): hdrOpaqueBg -> SHADER_READ_ONLY, gDepth -> DEPTH_STENCIL_READ_ONLY, hdrColor -> COLOR_ATTACHMENT.
                batchPostCopyPreRenderBarriers(stack, cmd, this.hdrOpaqueBg, gbuffer.getDepth(), hdrColor);
            } else {
                // Zero-copy fast path (RT=ON & no visible water): merge sampled reads + one-time hdrOpaqueBg UNDEFINED->SRO
                // + gDepth -> DEPTH_STENCIL_READ_ONLY + hdrColor -> COLOR_ATTACHMENT into ONE single Sync2 barrier.
                batchNoCopyPreRenderBarriers(stack, cmd, atlasImg, shadowMap, useFarCsmInSlot6, skyColBuf, giManager, froxelAccum, blockFogHalf,
                        voxelWorld, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta, hdrColor, this.hdrOpaqueBg, gbuffer.getDepth());
            }

            boolean prevDyn = renderer.isDynamicRenderingActive();
            beginHdrTranslucentRendering(stack, cmd, hdrColor, gbuffer.getDepth());
            try {
                bindTranslucentTexturesAndSsbos(waterPipe, frameIndex, gbuffer, froxelAccum, blockFogHalf, voxelWorld, shadowMap, useFarCsmInSlot6, skyColBuf, giManager, lightGrid, rtManager, sharcCache, rippleGridBuf, dynLightsBuf, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta, atlasTexView, atlasImg);
                drawTranslucentGeometry(waterPipe, noWaterPipe, glassOnlyPipe, worldRenderer, camX, camY, camZ, modelView, projection);
            } finally {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    renderer.setDynamicRenderingActive(prevDyn);
                }
            }

            // Batch 3 (post-render): restore hdrColor and gDepth to SHADER_READ_ONLY_OPTIMAL + skyColumnBuf WAR chain to COMPUTE.
            batchPostRenderBarriers(stack, cmd, hdrColor, gbuffer.getDepth(), skyColBuf);
        } finally {
            if (useFarCsmInSlot6 && shadowMap != null) {
                shadowMap.getShadowVPMatrix().getToAddress(HybridUniformBank.getShadowVP().ptr);
            }
            atlasImg.setSampler(prevAtlasSampler);
            VRenderSystem.enableCull();
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO
            );
            GlStateManager._disableBlend();
            GlStateManager._depthMask(true);
            VkGlFramebuffer.resetBoundFramebuffer();
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.TRANSLUCENT);
        }
    }

    private void bindTranslucentTexturesAndSsbos(
            GraphicsPipeline activePipeline,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            boolean useFarCsmInSlot6,
            StorageBuffer skyColBuf,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            StorageBuffer rippleGridBuf,
            StorageBuffer dynLightsBuf,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            VulkanImage cloudResolved,
            VulkanImage cloudMeta,
            com.mojang.blaze3d.textures.GpuTextureView atlasTexView,
            VulkanImage atlasImg
    ) {
        this.lightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.lightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.rippleGridDesc.setBuffer(rippleGridBuf != null ? rippleGridBuf : SharedDummyResources.getZeroBuffer());
        this.dynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.voxelSkyColumnsDesc.setBuffer(skyColBuf != null ? skyColBuf : SharedDummyResources.getZeroBuffer());
        if (this.tlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.tlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.sectionMetaDesc != null) {
            var metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.sectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        }
        if (this.sharcKeysDesc != null && this.sharcResolvedDesc != null) {
            StorageBuffer sharcKeys = sharcCache != null ? sharcCache.getKeysBufferForRead() : null;
            StorageBuffer sharcResolved = sharcCache != null ? sharcCache.getResolvedBufferForRead() : null;
            this.sharcKeysDesc.setBuffer(sharcKeys != null ? sharcKeys : SharedDummyResources.getZeroBuffer());
            this.sharcResolvedDesc.setBuffer(sharcResolved != null ? sharcResolved : SharedDummyResources.getZeroBuffer());
        }

        Minecraft mc = Minecraft.getInstance();
        boolean deviceSupportsAniso = DeviceManager.device != null
                && DeviceManager.device.availableFeatures.features().samplerAnisotropy()
                && DeviceManager.deviceProperties() != null
                && DeviceManager.deviceProperties().limits().maxSamplerAnisotropy() >= 1.0f;
        int deviceMaxAniso = deviceSupportsAniso
                ? Math.max(1, (int) Math.floor(DeviceManager.deviceProperties().limits().maxSamplerAnisotropy()))
                : 1;
        boolean mcAniso = mc.options.textureFiltering().get() == TextureFilteringMethod.ANISOTROPIC;
        int requestedAniso = mcAniso ? Math.max(4, mc.options.maxAnisotropyValue()) : 4;
        boolean useAnisotropy = deviceSupportsAniso && deviceMaxAniso >= 2;
        int maxAnisotropy = useAnisotropy ? Math.min(requestedAniso, deviceMaxAniso) : 1;
        int maxLod = Math.max(0, atlasImg.mipLevels - 1);
        float mipLodBias = SamplerManager.getHybridUpscaleMipBias();
        int mipBiasBucket = SamplerManager.quantizeMipBiasBucket(mipLodBias);
        if (this.translucentAtlasSampler == 0L
                || maxLod != this.cachedAtlasMaxLod
                || useAnisotropy != this.cachedAtlasAnisotropy
                || maxAnisotropy != this.cachedAtlasMaxAnisotropy
                || mipBiasBucket != this.cachedAtlasMipBiasBucket) {
            this.translucentAtlasSampler = SamplerManager.getSampler(true, true, maxLod, useAnisotropy, maxAnisotropy, mipLodBias);
            this.cachedAtlasMaxLod = maxLod;
            this.cachedAtlasAnisotropy = useAnisotropy;
            this.cachedAtlasMaxAnisotropy = maxAnisotropy;
            this.cachedAtlasMipBiasBucket = mipBiasBucket;
        }
        atlasImg.setSampler(this.translucentAtlasSampler);
        VRenderSystem.setShaderTexture(0, atlasTexView);
        VTextureSelector.bindShaderTextures(activePipeline);

        VTextureSelector.bindTexture(1, this.hdrOpaqueBg);
        VTextureSelector.bindTexture(2, gbuffer.getDepth());
        VTextureSelector.bindTexture(3, useFarCsmInSlot6 ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        VTextureSelector.bindTexture(4, shadowMap.getColoredShadowImage() != null
                ? shadowMap.getColoredShadowImage()
                : SharedDummyResources.getWhite2D());
        VTextureSelector.bindTexture(5, giManager.getIrcReadImage());
        VTextureSelector.bindTexture(6, froxelAccum != null ? froxelAccum : SharedDummyResources.getZero3D());
        VulkanImage skyView = (atmosphereManager != null && atmosphereManager.getSkyViewLUT() != null)
                ? atmosphereManager.getSkyViewLUT()
                : SharedDummyResources.getBlack2D();
        VTextureSelector.bindTexture(7, skyView);
        if (voxelWorld != null && voxelWorld.getVoxelOccupancy() != null) {
            VTextureSelector.bindTexture(8, voxelWorld.getVoxelOccupancy());
        }
        if (voxelWorld != null && voxelWorld.getVoxelAlbedoEmit() != null) {
            VTextureSelector.bindTexture(10, voxelWorld.getVoxelAlbedoEmit());
        }
        VTextureSelector.bindTexture(9, blockFogHalf != null ? blockFogHalf : SharedDummyResources.getBlack2D());
        VulkanImage skyEnv = (atmosphereManager != null && atmosphereManager.getSkyCloudEnvLUT() != null)
                ? atmosphereManager.getSkyCloudEnvLUT()
                : SharedDummyResources.getBlack2D();
        VulkanImage aerialLut = (atmosphereManager != null && atmosphereManager.getAerialPerspectiveLUT() != null)
                ? atmosphereManager.getAerialPerspectiveLUT()
                : SharedDummyResources.getZero3D();
        VulkanImage bsm = beerShadowMap != null ? beerShadowMap
                : ((atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null)
                        ? atmosphereManager.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());
        VTextureSelector.bindTexture(11, skyEnv);
        VTextureSelector.bindTexture(12, aerialLut);
        VTextureSelector.bindTexture(13, bsm);
        VTextureSelector.bindTexture(14, cloudResolved != null ? cloudResolved : SharedDummyResources.getWhite2D());
        VTextureSelector.bindTexture(15, cloudMeta != null ? cloudMeta : SharedDummyResources.getBlack2D());
        VTextureSelector.bindTexture(16, LabPbrAtlasLoader.getMaterialAtlasImage());
        VulkanImage resolvedHiz = (this.hizDepth != null
                && this.hizDepth.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                ? this.hizDepth
                : SharedDummyResources.getWhite2D();
        VTextureSelector.bindTexture(17, resolvedHiz);
    }

    private void drawTranslucentGeometry(
            GraphicsPipeline waterPipe,
            GraphicsPipeline noWaterPipe,
            GraphicsPipeline glassOnlyPipe,
            WorldRenderer worldRenderer,
            double camX, double camY, double camZ,
            Matrix4f modelView, Matrix4f projection
    ) {
        GlStateManager._enableBlend();
        if (this.pipelineDualSrcEnabled) {
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC1_COLOR,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            );
        } else {
            // PA-06 / ARCH-07: standard premultiplied alpha fallback when dualSrcBlend is unsupported.
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            );
        }
        // Hardware backface culling matches vanilla WorldRenderer.renderSectionLayer(TRANSLUCENT):
        // FluidRenderer emits flipped front-facing quads for water undersides/interiors, and closed
        // translucent meshes (ice, stained glass, slime, honey, 4px Nether portal slabs) have outward normals.
        VRenderSystem.enableCull();
        VRenderSystem.glDepthFun(GL11.GL_LEQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        worldRenderer.renderHybridTranslucentPass(waterPipe, noWaterPipe, glassOnlyPipe, camX, camY, camZ, modelView, projection);
    }

    private void beginHdrTranslucentRendering(
            MemoryStack stack, VkCommandBuffer cmd, VulkanImage hdrColor, VulkanImage depthImage
    ) {
        VkRenderingAttachmentInfo.Buffer colorAtt = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAtt.imageView(hdrColor.getImageView());
        colorAtt.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        colorAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRenderingAttachmentInfo depthAtt = VkRenderingAttachmentInfo.calloc(stack);
        depthAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAtt.imageView(depthImage.getImageView());
        depthAtt.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        depthAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        depthAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(this.width, this.height);

        VkRenderingInfo info = VkRenderingInfo.calloc(stack);
        info.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        info.renderArea(renderArea);
        info.layerCount(1);
        info.pColorAttachments(colorAtt);
        info.pDepthAttachment(depthAtt);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, info);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(this.height);
            viewport.width(this.width);
            viewport.height(-this.height);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(this.width, this.height);
            vkCmdSetScissor(cmd, 0, scissor);
            needsCleanup = false;
        } finally {
            if (needsCleanup) {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
            }
        }
    }

    private int populateSampledReadBarriers(
            VkImageMemoryBarrier2.Buffer barriers,
            VulkanImage atlasImg, ShadowMap shadowMap, boolean useFarCsmInSlot6, GiManager giManager,
            VulkanImage froxelAccum, VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager, VulkanImage beerShadowMap,
            VulkanImage cloudResolved, VulkanImage cloudMeta
    ) {
        VulkanImage[] batch = this.sampledBarrierBatch;
        batch[0] = atlasImg;
        batch[1] = useFarCsmInSlot6
                ? shadowMap.getFarDepthImage()
                : (shadowMap != null ? shadowMap.getDepthImage() : null);
        batch[2] = shadowMap != null ? shadowMap.getColoredShadowImage() : null;
        batch[3] = giManager != null ? giManager.getIrcReadImage() : null;
        batch[4] = froxelAccum;
        batch[5] = blockFogHalf;
        batch[6] = atmosphereManager != null ? atmosphereManager.getSkyViewLUT() : null;
        batch[7] = voxelWorld != null ? voxelWorld.getVoxelOccupancy() : null;
        batch[8] = voxelWorld != null ? voxelWorld.getVoxelAlbedoEmit() : null;
        batch[9] = atmosphereManager != null ? atmosphereManager.getSkyCloudEnvLUT() : null;
        batch[10] = atmosphereManager != null ? atmosphereManager.getAerialPerspectiveLUT() : null;
        batch[11] = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null ? atmosphereManager.getDummyWhiteBsm() : null);
        batch[12] = cloudResolved;
        batch[13] = cloudMeta;
        batch[14] = LabPbrAtlasLoader.getMaterialAtlasImage();
        batch[15] = (this.hizDepth != null && this.hizDepth.getCurrentLayout() != VK_IMAGE_LAYOUT_UNDEFINED)
                ? this.hizDepth
                : null;

        int count = 0;
        for (VulkanImage img : batch) {
            if (img == null) {
                continue;
            }
            if (img.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                continue;
            }
            count = VulkanImage.appendTransition(
                    barriers, count, img,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR
            );
        }
        return count;
    }

    private static void flushPrePassBarriersWithSkyCol(
            MemoryStack stack, VkCommandBuffer cmd,
            VkImageMemoryBarrier2.Buffer barriers, int count, StorageBuffer skyColBuf
    ) {
        VkDependencyInfoKHR depInfo = VkDependencyInfoKHR.calloc(stack);
        depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        if (count > 0) {
            barriers.limit(count);
            depInfo.pImageMemoryBarriers(barriers);
        }
        if (skyColBuf != null) {
            // Make VoxelWorldManager's COPY/CLEAR writes to VoxelSkyColumnBuf visible to FRAGMENT_SHADER.
            VkBufferMemoryBarrier2.Buffer skyColBarrier = VkBufferMemoryBarrier2.calloc(1, stack);
            skyColBarrier.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COPY_BIT_KHR | VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(skyColBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            depInfo.pBufferMemoryBarriers(skyColBarrier);
        }
        if (count > 0 || skyColBuf != null) {
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }
    }

    private void batchPreCopyBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage atlasImg, ShadowMap shadowMap, boolean useFarCsmInSlot6, StorageBuffer skyColBuf, GiManager giManager,
            VulkanImage froxelAccum, VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager, VulkanImage beerShadowMap,
            VulkanImage cloudResolved, VulkanImage cloudMeta,
            VulkanImage hdrColor, VulkanImage hdrOpaqueBg
    ) {
        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(this.sampledBarrierBatch.length + 2, stack);
        int count = populateSampledReadBarriers(
                barriers, atlasImg, shadowMap, useFarCsmInSlot6, giManager, froxelAccum, blockFogHalf,
                voxelWorld, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta);

        if (hdrColor.getCurrentLayout() != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            count = VulkanImage.appendTransition(
                    barriers, count, hdrColor,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR
            );
        }

        // T5-T2: hdrOpaqueBg is completely overwritten by vkCmdCopyImage; discard stale contents via UNDEFINED.
        int bgCur = hdrOpaqueBg.getCurrentLayout();
        long bgSrcStage = (bgCur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VulkanImage.srcStageForLayout(bgCur);
        long bgSrcAccess = VulkanImage.srcAccessForLayout(bgCur);
        VulkanImage.fillBarrier2(
                barriers.get(count++), hdrOpaqueBg,
                bgSrcStage, bgSrcAccess,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        hdrOpaqueBg.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        flushPrePassBarriersWithSkyCol(stack, cmd, barriers, count, skyColBuf);
    }

    private void batchNoCopyPreRenderBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage atlasImg, ShadowMap shadowMap, boolean useFarCsmInSlot6, StorageBuffer skyColBuf, GiManager giManager,
            VulkanImage froxelAccum, VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager, VulkanImage beerShadowMap,
            VulkanImage cloudResolved, VulkanImage cloudMeta,
            VulkanImage hdrColor, VulkanImage hdrOpaqueBg, VulkanImage depth
    ) {
        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(this.sampledBarrierBatch.length + 3, stack);
        int count = populateSampledReadBarriers(
                barriers, atlasImg, shadowMap, useFarCsmInSlot6, giManager, froxelAccum, blockFogHalf,
                voxelWorld, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta);

        // Keep hdrOpaqueBg in its steady-state SHADER_READ_ONLY_OPTIMAL layout (1-time UNDEFINED->SRO after init/resize)
        // so binding 4 (HdrOpaqueBg) never triggers a VVL layout mismatch when the copy is skipped.
        if (hdrOpaqueBg.getCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            int bgCur = hdrOpaqueBg.getCurrentLayout();
            long bgSrcStage = (bgCur == VK_IMAGE_LAYOUT_UNDEFINED)
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : VulkanImage.srcStageForLayout(bgCur);
            long bgSrcAccess = VulkanImage.srcAccessForLayout(bgCur);
            VulkanImage.fillBarrier2(
                    barriers.get(count++), hdrOpaqueBg,
                    bgSrcStage, bgSrcAccess,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
            hdrOpaqueBg.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        if (depth.getCurrentLayout() != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            count = VulkanImage.appendTransition(
                    barriers, count, depth,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR
            );
        }

        if (hdrColor.getCurrentLayout() != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            count = VulkanImage.appendTransition(
                    barriers, count, hdrColor,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
            );
        }

        flushPrePassBarriersWithSkyCol(stack, cmd, barriers, count, skyColBuf);
    }

    private void copyImageCmd(MemoryStack stack, VkCommandBuffer cmd, VulkanImage src, VulkanImage dst) {
        VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
        region.srcSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        region.srcSubresource().layerCount(1);
        region.dstSubresource().aspectMask(VK_IMAGE_ASPECT_COLOR_BIT);
        region.dstSubresource().layerCount(1);
        region.extent().set(this.width, this.height, 1);

        vkCmdCopyImage(
                cmd,
                src.getId(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                region
        );
    }

    private static void batchPostCopyPreRenderBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage hdrOpaqueBg, VulkanImage depth, VulkanImage hdrColor
    ) {
        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(3, stack);
        int count = 0;

        // 1. hdrOpaqueBg: TRANSFER_DST -> SHADER_READ_ONLY for fragment refraction reads
        count = VulkanImage.appendTransition(
                barriers, count, hdrOpaqueBg,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR
        );

        // 2. gDepth -> DEPTH_STENCIL_READ_ONLY_OPTIMAL for read-only depth test + fragment sampling
        if (depth.getCurrentLayout() != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            count = VulkanImage.appendTransition(
                    barriers, count, depth,
                    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR
            );
        }

        // 3. hdrColor: TRANSFER_SRC -> COLOR_ATTACHMENT_OPTIMAL
        if (hdrColor.getCurrentLayout() != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            count = VulkanImage.appendTransition(
                    barriers, count, hdrColor,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
            );
        }

        VulkanImage.flushImageBarriers(stack, cmd, barriers, count);
    }

    private static void batchPostRenderBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage hdrColor, VulkanImage depth, StorageBuffer skyColBuf
    ) {
        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(2, stack);
        int count = 0;
        count = VulkanImage.appendTransition(
                barriers, count, hdrColor,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
        count = VulkanImage.appendTransition(
                barriers, count, depth,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
        VkDependencyInfoKHR depInfo = VkDependencyInfoKHR.calloc(stack);
        depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        if (count > 0) {
            barriers.limit(count);
            depInfo.pImageMemoryBarriers(barriers);
        }
        if (skyColBuf != null) {
            // Execution-only WAR handoff: FRAGMENT_SHADER -> COMPUTE_SHADER chains into next frame's
            // VoxelWorldManager COMPUTE_SHADER -> COPY/CLEAR preCopy barrier (0 VVL WAR hazards).
            VkBufferMemoryBarrier2.Buffer skyColWar = VkBufferMemoryBarrier2.calloc(1, stack);
            skyColWar.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .srcAccessMask(0L)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(0L)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(skyColBuf.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            depInfo.pBufferMemoryBarriers(skyColWar);
        }
        if (count > 0 || skyColBuf != null) {
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }
    }

    private void updateUniformBuffers(
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap, boolean hasColoredGlass, boolean useFarCsmInSlot6, boolean hasSkyColumnBuf, boolean hasDynLights,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            double camX, double camY, double camZ, float timeSec, float eyeSkyLight,
            float blockFogAnchorX, float blockFogAnchorY, float blockFogAnchorZ, boolean blockFogVolumeActive,
            boolean rippleGridActive, float rainLevel,
            boolean cloudsEnabled, float jitterUvX, float jitterUvY
    ) {
        float sunX;
        float sunY;
        float sunZ;
        if (shadowMap != null) {
            Vector3f sunDir = shadowMap.getSunDirection();
            sunX = sunDir.x;
            sunY = sunDir.y;
            sunZ = sunDir.z;
        } else {
            sunX = 0.3f;
            sunY = 0.9f;
            sunZ = 0.2f;
        }

        int dimMode;
        int fogMode;
        float nightVisionScale;
        float envR;
        float envG;
        float envB;
        float renderDistBlocks;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            fogMode = this.frameContext.fogMode;
            nightVisionScale = this.frameContext.nightVisionScale;
            envR = this.frameContext.envFogRgb[0];
            envG = this.frameContext.envFogRgb[1];
            envB = this.frameContext.envFogRgb[2];
            renderDistBlocks = this.frameContext.renderDistanceBlocks;
        } else {
            Minecraft mc = Minecraft.getInstance();
            ClientLevel level = mc != null ? mc.level : null;
            dimMode = EnvironmentState.getDimensionMode(level);
            fogMode = EnvironmentState.getFogMode(mc);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
            EnvironmentState.readEnvFogColor(dimMode, this.envFogRgbScratch);
            envR = this.envFogRgbScratch[0];
            envG = this.envFogRgbScratch[1];
            envB = this.envFogRgbScratch[2];
            renderDistBlocks = (mc != null && mc.options != null)
                    ? (mc.options.getEffectiveRenderDistance() * 16.0f)
                    : 256.0f;
        }
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean isUnderwater = (this.frameContext != null)
                ? this.frameContext.isUnderwater
                : EnvironmentState.isCameraInWater(Minecraft.getInstance());

        // Preserve Round 7.8 Snell's window flag in TranslucentSunDir4.w
        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentSunDir4(), sunX, sunY, sunZ, isUnderwater ? 1.0f : 0.0f);

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentCamTime4(),
                (float) (camX - Math.floor(camX / 1024.0) * 1024.0),
                (float) camY,
                (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0),
                timeSec);

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentRenderSize4(),
                (float) this.width,
                (float) this.height,
                hasColoredGlass ? 1.0f : 0.0f,
                eyeSkyLight);

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentEnvFog4(), envR, envG, envB, nightVisionScale);

        int camSkyFlags = (voxelWorld != null)
                ? voxelWorld.evaluateCameraSkyColumnFlags(camX, camY, camZ)
                : VoxelWorldManager.FLAG_CAM_AIR_SKY_OPEN;
        boolean camAirSkyOpen = (camSkyFlags & VoxelWorldManager.FLAG_CAM_AIR_SKY_OPEN) != 0;
        boolean camOverburdenGe6 = (camSkyFlags & VoxelWorldManager.FLAG_CAM_OVERBURDEN_GE6) != 0;
        int gradScaleByte = Math.clamp(Math.round(SamplerManager.getHybridUpscaleGradScale() * 255.0f), 1, 255);
        int packedEnvMeta0 = (dimMode & 0xF)
                | (camAirSkyOpen ? 16 : 0)
                | (camOverburdenGe6 ? 32 : 0)
                | (useFarCsmInSlot6 ? 64 : 0)
                | (hasSkyColumnBuf ? 128 : 0)
                | (hasDynLights ? 256 : 0)
                | (gradScaleByte << 9);

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentEnvMeta4(),
                (float) packedEnvMeta0,
                (float) fogMode,
                hasSkyLight ? 1.0f : 0.0f,
                renderDistBlocks);

        if (useFarCsmInSlot6) {
            Vector3f farOff = shadowMap.getFarCamOffset();
            this.farShadowVpBaked.set(shadowMap.getFarShadowVPMatrix()).translate(farOff.x, farOff.y, farOff.z);
            this.farShadowVpBaked.getToAddress(HybridUniformBank.getShadowVP().ptr);
        }

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentBlockFog4(),
                blockFogAnchorX,
                blockFogAnchorY,
                blockFogAnchorZ,
                blockFogVolumeActive ? HybridConfig.BLOCK_FOG_CALIBRATION : 0.0f);

        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentTlasOffset4(),
                rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                rtManager != null ? (float) rtManager.getRtFlags() : 0.0f);

        float visSunX = 0.0f;
        float visSunZ = 1.0f;
        if (shadowMap != null && shadowMap.getCelestialState() != null) {
            Vector3f visSun = shadowMap.getCelestialState().getVisualSunDir();
            visSunX = visSun.x;
            visSunZ = visSun.z;
        }
        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentRainRipple4(),
                rainLevel,
                rippleGridActive ? 1.0f : 0.0f,
                visSunX,
                visSunZ);

        this.cloudShadowVP.getToAddress(HybridUniformBank.getCloudShadowVP().ptr);
        HybridUniformBank.putVec4(HybridUniformBank.getCloudShadowBounds(),
                this.cloudShadowOriginX,
                this.cloudShadowOriginZ,
                this.cloudShadowHalfExtent,
                this.cloudShadowActive ? 1.0f : 0.0f);
        float cloudMetaX = cloudsEnabled ? 1.0f : 0.0f;
        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentCloudMeta4(),
                cloudMetaX,
                (float) camY,
                jitterUvX,
                jitterUvY);
        float anchorX = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (float) Math.floor(rtManager.getTlasAnchorX()) : 0.0f;
        float anchorY = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (float) Math.floor(rtManager.getTlasAnchorY()) : 0.0f;
        float anchorZ = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (float) Math.floor(rtManager.getTlasAnchorZ()) : 0.0f;
        float sharcFrameId = sharcCache != null ? (float) (sharcCache.getFrameCounter() & 0xFFFFFF) : 0.0f;
        HybridUniformBank.putVec4(HybridUniformBank.getTranslucentTlasAnchor4(),
                anchorX, anchorY, anchorZ, sharcFrameId);
    }

    private void freeTargets() {
        if (this.hdrOpaqueBg != null) {
            this.hdrOpaqueBg.free();
            this.hdrOpaqueBg = null;
        }
    }

    public void cleanUp() {
        this.hizDepth = null;
        if (this.translucentPipeline != null) {
            this.translucentPipeline.cleanUp();
            this.translucentPipeline = null;
        }
        if (this.translucentNoWaterPipeline != null) {
            this.translucentNoWaterPipeline.cleanUp();
            this.translucentNoWaterPipeline = null;
        }
        if (this.translucentGlassOnlyPipeline != null) {
            this.translucentGlassOnlyPipeline.cleanUp();
            this.translucentGlassOnlyPipeline = null;
        }
        freeTargets();
    }
}
