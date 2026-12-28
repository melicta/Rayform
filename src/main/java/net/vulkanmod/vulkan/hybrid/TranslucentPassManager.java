package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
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
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;

import java.util.List;
import java.util.Map;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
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

    private static final MappedBuffer sunDir4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer camTime4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer renderSize4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer envFog4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer envMeta4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer blockFog4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer tlasOffset4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer rainRipple4Buffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer cloudShadowVPBuffer = new MappedBuffer(16 * Float.BYTES);
    private static final MappedBuffer cloudShadowBoundsBuffer = new MappedBuffer(4 * Float.BYTES);
    private static final MappedBuffer cloudMeta4Buffer = new MappedBuffer(4 * Float.BYTES);
    private final Matrix4f cloudShadowVP = new Matrix4f();
    private float cloudShadowOriginX = 0.0f;
    private float cloudShadowOriginZ = 0.0f;
    private float cloudShadowHalfExtent = 0.0f;
    private boolean cloudShadowActive = false;
    private final float[] envFogRgbScratch = new float[3];
    private final VulkanImage[] sampledBarrierBatch = new VulkanImage[14];
    private FrameLightingContext frameContext;

    private int width;
    private int height;

    private VulkanImage hdrOpaqueBg;
    private GraphicsPipeline translucentPipeline;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor lightGridDesc;
    private StorageBufferDescriptor sectionMetaDesc;
    private StorageBufferDescriptor rippleGridDesc;
    private StorageBufferDescriptor dynLightsDesc;
    private AccelerationStructureDescriptor tlasDesc;
    private boolean pipelineRtEnabled = false;
    private boolean pipelinePosFetchEnabled = false;
    private long translucentAtlasSampler = 0L;
    private boolean warnedNoDualSrc = false;

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public static void registerUniforms() {
        Uniforms.vec4f_uniformMap.put("TranslucentSunDir4", () -> sunDir4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentCamTime4", () -> camTime4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentRenderSize4", () -> renderSize4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvFog4", () -> envFog4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvMeta4", () -> envMeta4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentBlockFog4", () -> blockFog4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentTlasOffset4", () -> tlasOffset4Buffer);
        Uniforms.vec4f_uniformMap.put("TranslucentRainRipple4", () -> rainRipple4Buffer);
        new Matrix4f().getToAddress(cloudShadowVPBuffer.ptr);
        putVec4(cloudShadowBoundsBuffer, 0.0f, 0.0f, 0.0f, 0.0f);
        putVec4(cloudMeta4Buffer, 0.0f, 64.0f, 0.0f, 0.0f);
        Uniforms.mat4f_uniformMap.put("CloudShadowVP", () -> cloudShadowVPBuffer);
        Uniforms.vec4f_uniformMap.put("CloudShadowBounds", () -> cloudShadowBoundsBuffer);
        Uniforms.vec4f_uniformMap.put("TranslucentCloudMeta4", () -> cloudMeta4Buffer);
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
        if (!DeviceManager.dualSrcBlendSupported) {
            if (!this.warnedNoDualSrc) {
                this.warnedNoDualSrc = true;
                Initializer.LOGGER.warn("[TranslucentPassManager] dualSrcBlend not supported; skipping dual-source translucent pass");
            }
            return;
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
                .addImageDescriptor(20, "sampler2D", "SkyCloudEnvLUT", 11)
                .addImageDescriptor(21, "sampler3D", "AerialPerspectiveLUT", 12)
                .addImageDescriptor(22, "sampler2D", "BeerShadowMap", 13)
                .addImageDescriptor(24, "sampler2D", "CloudResolved", 14)
                .addImageDescriptor(25, "sampler2D", "CloudMeta", 15)
                .build();

        this.lightsDesc = new StorageBufferDescriptor(9, "EmissiveLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.lightGridDesc = new StorageBufferDescriptor(10, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.rippleGridDesc = new StorageBufferDescriptor(19, "RainRippleGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        this.dynLightsDesc = new StorageBufferDescriptor(23, "DynamicLightsBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelineRtEnabled = useRt;
        this.pipelinePosFetchEnabled = usePosFetch;
        List<AccelerationStructureDescriptor> asList = null;
        Map<String, String> defines;
        StorageBufferDescriptor[] ssbos;
        if (useRt) {
            this.tlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_FRAGMENT_BIT);
            this.sectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_FRAGMENT_BIT);
            asList = List.of(this.tlasDesc);
            defines = Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
            );
            ssbos = new StorageBufferDescriptor[]{this.lightsDesc, this.lightGridDesc, this.sectionMetaDesc, this.rippleGridDesc, this.dynLightsDesc};
        } else {
            this.tlasDesc = null;
            this.sectionMetaDesc = null;
            defines = Map.of("HYBRID_USE_RT", "0", "HYBRID_RT_POSITION_FETCH", "0");
            ssbos = new StorageBufferDescriptor[]{this.lightsDesc, this.lightGridDesc, this.rippleGridDesc, this.dynLightsDesc};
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
    }

    public void rebuildPipelineForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        if (this.pipelineRtEnabled != wantRt || this.pipelinePosFetchEnabled != wantPosFetch) {
            this.translucentPipeline = HybridResourceUtil.cleanUpPipeline(this.translucentPipeline);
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
            AtmosphereManager atmosphereManager
    ) {
        render(cmd, frameIndex, gbuffer, hdrColor, froxelAccum, blockFogHalf, blockFogVolume,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                voxelWorld, shadowMap, giManager, lightGrid, rtManager,
                modelView, projection, camX, camY, camZ, timeSec, eyeSkyLight,
                rippleGridBuf, rippleGridActive, rainLevel, atmosphereManager, null);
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
            VulkanImage beerShadowMap
    ) {
        render(cmd, frameIndex, gbuffer, hdrColor, froxelAccum, blockFogHalf, blockFogVolume,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                voxelWorld, shadowMap, giManager, lightGrid, rtManager,
                modelView, projection, camX, camY, camZ, timeSec, eyeSkyLight,
                rippleGridBuf, rippleGridActive, rainLevel, atmosphereManager, beerShadowMap, null);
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
            StorageBuffer dynLightsBuf
    ) {
        render(cmd, frameIndex, gbuffer, hdrColor, froxelAccum, blockFogHalf, blockFogVolume,
                blockFogAnchorX, blockFogAnchorY, blockFogAnchorZ, blockFogVolumeActive,
                voxelWorld, shadowMap, giManager, lightGrid, rtManager,
                modelView, projection, camX, camY, camZ, timeSec, eyeSkyLight,
                rippleGridBuf, rippleGridActive, rainLevel, atmosphereManager, beerShadowMap, dynLightsBuf,
                null, null, false, 0.0f, 0.0f);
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
        if (!DeviceManager.dualSrcBlendSupported) {
            if (!this.warnedNoDualSrc) {
                this.warnedNoDualSrc = true;
                Initializer.LOGGER.warn("[TranslucentPassManager] dualSrcBlend not supported; skipping dual-source translucent pass");
            }
            return;
        }
        if (this.translucentPipeline == null || hdrColor == null || gbuffer == null) {
            return;
        }
        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        if (worldRenderer == null || worldRenderer.getSectionGrid() == null) {
            return;
        }
        if (!worldRenderer.hasTranslucentSections()) {
            return;
        }

        boolean hasColoredShadow = shadowMap != null && shadowMap.hasColoredShadow();
        boolean effectiveRippleActive = rippleGridActive && (rippleGridBuf != null);
        boolean effectiveCloudsEnabled = cloudsEnabled && (cloudResolved != null) && (cloudMeta != null);
        updateUniformBuffers(shadowMap, hasColoredShadow, rtManager, camX, camY, camZ, timeSec, eyeSkyLight,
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
            // Batch 1 (pre-copy): transition sampled images (if needed) + hdrColor -> TRANSFER_SRC + hdrOpaqueBg -> TRANSFER_DST.
            batchPreCopyBarriers(stack, cmd, atlasImg, shadowMap, giManager, froxelAccum, blockFogHalf,
                    voxelWorld, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta, hdrColor, this.hdrOpaqueBg);

            // Snapshot opaque HDR once before rendering for water screen-space refraction.
            copyImageCmd(stack, cmd, hdrColor, this.hdrOpaqueBg);

            // Batch 2 (post-copy / pre-render): hdrOpaqueBg -> SHADER_READ_ONLY, gDepth -> DEPTH_STENCIL_READ_ONLY, hdrColor -> COLOR_ATTACHMENT.
            batchPostCopyPreRenderBarriers(stack, cmd, this.hdrOpaqueBg, gbuffer.getDepth(), hdrColor);

            boolean prevDyn = renderer.isDynamicRenderingActive();
            beginHdrTranslucentRendering(stack, cmd, hdrColor, gbuffer.getDepth());
            try {
                bindTranslucentTexturesAndSsbos(frameIndex, gbuffer, froxelAccum, blockFogHalf, voxelWorld, shadowMap, giManager, lightGrid, rtManager, rippleGridBuf, dynLightsBuf, atmosphereManager, beerShadowMap, cloudResolved, cloudMeta, atlasTexView, atlasImg);
                drawTranslucentGeometry(worldRenderer, camX, camY, camZ, modelView, projection);
            } finally {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    renderer.setDynamicRenderingActive(prevDyn);
                }
            }

            // Batch 3 (post-render): restore hdrColor and gDepth to SHADER_READ_ONLY_OPTIMAL for UpscalerManager / Bloom.
            batchPostRenderBarriers(stack, cmd, hdrColor, gbuffer.getDepth());
        } finally {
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
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage froxelAccum,
            VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            ShadowMap shadowMap,
            GiManager giManager,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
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
        if (this.tlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.tlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.sectionMetaDesc != null) {
            var metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.sectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        }

        if (this.translucentAtlasSampler == 0L) {
            this.translucentAtlasSampler = SamplerManager.getSampler(true, false, 0, false, 0);
        }
        atlasImg.setSampler(this.translucentAtlasSampler);
        VRenderSystem.setShaderTexture(0, atlasTexView);
        VTextureSelector.bindShaderTextures(this.translucentPipeline);

        VTextureSelector.bindTexture(1, this.hdrOpaqueBg);
        VTextureSelector.bindTexture(2, gbuffer.getDepth());
        VTextureSelector.bindTexture(3, shadowMap.getDepthImage());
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
    }

    private void drawTranslucentGeometry(
            WorldRenderer worldRenderer,
            double camX, double camY, double camZ,
            Matrix4f modelView, Matrix4f projection
    ) {
        GlStateManager._enableBlend();
        VRenderSystem.blendFuncSeparate(
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC1_COLOR,
                VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        );
        VRenderSystem.disableCull();
        VRenderSystem.glDepthFun(GL11.GL_LEQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        worldRenderer.renderHybridTranslucentPass(this.translucentPipeline, camX, camY, camZ, modelView, projection);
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

    private void batchPreCopyBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage atlasImg, ShadowMap shadowMap, GiManager giManager,
            VulkanImage froxelAccum, VulkanImage blockFogHalf,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmosphereManager, VulkanImage beerShadowMap,
            VulkanImage cloudResolved, VulkanImage cloudMeta,
            VulkanImage hdrColor, VulkanImage hdrOpaqueBg
    ) {
        VulkanImage[] batch = this.sampledBarrierBatch;
        batch[0] = atlasImg;
        batch[1] = shadowMap != null ? shadowMap.getDepthImage() : null;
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

        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(batch.length + 2, stack);
        int count = 0;

        for (VulkanImage img : batch) {
            if (img == null) {
                continue;
            }
            int oldLayout = img.getCurrentLayout();
            if (oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                continue;
            }
            fillImageBarrier2(
                    barriers.get(count++), img,
                    srcStageForSampledLayout(oldLayout), srcAccessForSampledLayout(oldLayout),
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
            );
            img.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }

        int srcLayout = hdrColor.getCurrentLayout();
        if (srcLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            long srcStage;
            long srcAccess;
            if (srcLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
                srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                srcAccess = 0L;
            } else if (srcLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                srcStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
                srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;
            } else if (srcLayout == VK_IMAGE_LAYOUT_GENERAL) {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            } else {
                srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
                srcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
            }
            fillImageBarrier2(
                    barriers.get(count++), hdrColor,
                    srcStage, srcAccess,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    srcLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            );
            hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        }

        int dstLayout = hdrOpaqueBg.getCurrentLayout();
        long dstSrcStage = dstLayout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
        long dstSrcAccess = dstLayout == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
        fillImageBarrier2(
                barriers.get(count++), hdrOpaqueBg,
                dstSrcStage, dstSrcAccess,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                dstLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        hdrOpaqueBg.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

        if (count > 0) {
            barriers.limit(count);
            VkDependencyInfo dep = VkDependencyInfo.calloc(stack);
            dep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dep.pImageMemoryBarriers(barriers);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }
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
        fillImageBarrier2(
                barriers.get(count++), hdrOpaqueBg,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        hdrOpaqueBg.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        // 2. gDepth -> DEPTH_STENCIL_READ_ONLY_OPTIMAL for read-only depth test + fragment sampling
        int depthCur = depth.getCurrentLayout();
        if (depthCur != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            long depthSrcStage = depthCur == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR);
            long depthSrcAccess = depthCur == VK_IMAGE_LAYOUT_UNDEFINED ? 0L : VK_ACCESS_2_SHADER_READ_BIT_KHR;
            fillImageBarrier2(
                    barriers.get(count++), depth,
                    depthSrcStage, depthSrcAccess,
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    depthCur, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            );
            depth.setCurrentLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        }

        // 3. hdrColor: TRANSFER_SRC -> COLOR_ATTACHMENT_OPTIMAL
        int colorCur = hdrColor.getCurrentLayout();
        if (colorCur != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            long colorSrcStage;
            long colorSrcAccess;
            if (colorCur == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                colorSrcStage = VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
                colorSrcAccess = VK_ACCESS_2_TRANSFER_READ_BIT_KHR;
            } else if (colorCur == VK_IMAGE_LAYOUT_GENERAL) {
                colorSrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                colorSrcAccess = VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            } else {
                colorSrcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR;
                colorSrcAccess = VK_ACCESS_2_SHADER_READ_BIT_KHR;
            }
            fillImageBarrier2(
                    barriers.get(count++), hdrColor,
                    colorSrcStage, colorSrcAccess,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    colorCur, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );
            hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }

        if (count > 0) {
            barriers.limit(count);
            VkDependencyInfo dep = VkDependencyInfo.calloc(stack);
            dep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
            dep.pImageMemoryBarriers(barriers);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }
    }

    private static void batchPostRenderBarriers(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage hdrColor, VulkanImage depth
    ) {
        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(2, stack);
        fillImageBarrier2(
                barriers.get(0), hdrColor,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        fillImageBarrier2(
                barriers.get(1), depth,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        );
        depth.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkDependencyInfo dep = VkDependencyInfo.calloc(stack);
        dep.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        dep.pImageMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    private static void fillImageBarrier2(
            VkImageMemoryBarrier2 barrier, VulkanImage img,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess,
            int oldLayout, int newLayout
    ) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR);
        barrier.srcStageMask(srcStage);
        barrier.srcAccessMask(srcAccess);
        barrier.dstStageMask(dstStage);
        barrier.dstAccessMask(dstAccess);
        barrier.oldLayout(oldLayout);
        barrier.newLayout(newLayout);
        barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
        barrier.image(img.getId());
        barrier.subresourceRange().aspectMask(img.aspect);
        barrier.subresourceRange().baseMipLevel(0);
        barrier.subresourceRange().levelCount(VK_REMAINING_MIP_LEVELS);
        barrier.subresourceRange().baseArrayLayer(0);
        barrier.subresourceRange().layerCount(VK_REMAINING_ARRAY_LAYERS);
    }

    private static long srcStageForSampledLayout(int oldLayout) {
        return switch (oldLayout) {
            case VK_IMAGE_LAYOUT_UNDEFINED -> VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK12.VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            default -> VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR;
        };
    }

    private static long srcAccessForSampledLayout(int oldLayout) {
        return switch (oldLayout) {
            case VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK12.VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL -> 0L;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ->
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ->
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ->
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR;
            default -> VK_ACCESS_2_MEMORY_WRITE_BIT_KHR;
        };
    }

    private static void putVec4(MappedBuffer buf, float x, float y, float z, float w) {
        long p = buf.ptr;
        MemoryUtil.memPutFloat(p, x);
        MemoryUtil.memPutFloat(p + 4L, y);
        MemoryUtil.memPutFloat(p + 8L, z);
        MemoryUtil.memPutFloat(p + 12L, w);
    }

    private void updateUniformBuffers(
            ShadowMap shadowMap, boolean hasColoredGlass, RtAccelerationManager rtManager,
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
        putVec4(sunDir4Buffer, sunX, sunY, sunZ, isUnderwater ? 1.0f : 0.0f);

        putVec4(camTime4Buffer,
                (float) (camX - Math.floor(camX / 1024.0) * 1024.0),
                (float) camY,
                (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0),
                timeSec);

        putVec4(renderSize4Buffer,
                (float) this.width,
                (float) this.height,
                hasColoredGlass ? 1.0f : 0.0f,
                eyeSkyLight);

        putVec4(envFog4Buffer, envR, envG, envB, nightVisionScale);

        putVec4(envMeta4Buffer,
                (float) dimMode,
                (float) fogMode,
                hasSkyLight ? 1.0f : 0.0f,
                renderDistBlocks);

        putVec4(blockFog4Buffer,
                blockFogAnchorX,
                blockFogAnchorY,
                blockFogAnchorZ,
                blockFogVolumeActive ? HybridConfig.BLOCK_FOG_CALIBRATION : 0.0f);

        putVec4(tlasOffset4Buffer,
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
        putVec4(rainRipple4Buffer,
                rainLevel,
                rippleGridActive ? 1.0f : 0.0f,
                visSunX,
                visSunZ);

        this.cloudShadowVP.getToAddress(cloudShadowVPBuffer.ptr);
        putVec4(cloudShadowBoundsBuffer,
                this.cloudShadowOriginX,
                this.cloudShadowOriginZ,
                this.cloudShadowHalfExtent,
                this.cloudShadowActive ? 1.0f : 0.0f);
        float cloudMetaX = cloudsEnabled ? 1.0f : 0.0f;
        putVec4(cloudMeta4Buffer,
                cloudMetaX,
                (float) camY,
                jitterUvX,
                jitterUvY);
    }

    private void freeTargets() {
        if (this.hdrOpaqueBg != null) {
            this.hdrOpaqueBg.free();
            this.hdrOpaqueBg = null;
        }
    }

    public void cleanUp() {
        if (this.translucentPipeline != null) {
            this.translucentPipeline.cleanUp();
            this.translucentPipeline = null;
        }
        freeTargets();
    }
}
