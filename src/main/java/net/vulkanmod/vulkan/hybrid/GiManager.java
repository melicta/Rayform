package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.hybrid.rt.TlasBuilder;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 5 indirect lighting manager:
 * <ul>
 *     <li>Toroidal 128x128x128 3D Irradiance Cache ({@code irc_update.comp}, 1/4 stride per frame)</li>
 *     <li>Half-res secondary Diffuse GI ({@code diffuse_gi_dda.comp}: 6-step SST + 40-step Voxel DDA + IRC)</li>
 * </ul>
 */
public class GiManager {

    private static final int IRC_DIM = HybridConfig.VOXEL_VOLUME_DIM;
    // 3 mat4 (192) + 5 vec4 (80) + 4 ivec4 (64) + vec4 tlasCamOffset (16) + ivec4 tlasAnchorBlock (16) = 368 bytes
    public static final int PARAMS_BYTES = 368;
    private static final int PREFILTER_PARAMS_BYTES = 32;
    // 2 mat4 (128) + 3 vec4 (48) + 2 ivec4 (32) = 208 bytes (lockstep with gi_restir_temporal/spatial.comp)
    private static final int RESTIR_GI_PARAMS_BYTES = 208;
    private static final long RESTIR_GI_RESERVOIR_BYTES = 32L;
    private static final boolean RESTIR_GI_PROP_ENABLED = parseRestirGiProperty();

    private static boolean parseRestirGiProperty() {
        String prop = System.getProperty("vulkanmod.hybrid.restirGi");
        if (prop == null || prop.isBlank()) {
            return true;
        }
        String v = prop.trim();
        return !v.equalsIgnoreCase("false") && !v.equals("0") && !v.equalsIgnoreCase("off");
    }

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;

    // Ping-ponged 128^3 3D IRC volumes (active in RT-OFF or when SHaRC is disabled; bypassed in RT+SHaRC
    // mode to eliminate 32 MiB/f 3D traffic while SharedDummyResources.getZero3D() keeps descriptors VVL-valid).
    private final VulkanImage[] ircVolumes = new VulkanImage[2];
    private int ircPing = 0;
    private int lastIrcReadPing = 0;
    private boolean ircAllocated = false;
    private VulkanImage giDiffuseHalf;
    private VulkanImage giPrefilteredHalf;

    private PerFrameParamBuffer paramsBuffers;
    private PerFrameParamBuffer prefilterParamsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private FrameLightingContext frameContext;

    private ComputePipeline ircPipeline;
    private StorageBufferDescriptor iParamsDesc;
    private StorageBufferDescriptor iLightsDesc;
    private StorageBufferDescriptor iLightGridDesc;
    private ImageDescriptor iVoxelOccDesc;
    private ImageDescriptor iVoxelAlbedoDesc;
    private ImageDescriptor iVoxelMaskDesc;
    private ImageDescriptor iShadowDesc;
    private ImageDescriptor iInIrcDesc;
    private ImageDescriptor iOutIrcDesc;
    private ImageDescriptor iSkyCloudEnvDesc;
    private ImageDescriptor iBeerShadowDesc;
    private StorageBufferDescriptor iAtmoParamsDesc;
    private StorageBufferDescriptor iDynLightsDesc;
    private AccelerationStructureDescriptor iTlasDesc;
    private StorageBufferDescriptor iSectionMetaDesc;

    private ComputePipeline diffusePipeline;
    private StorageBufferDescriptor gParamsDesc;
    private StorageBufferDescriptor gLightsDesc;
    private StorageBufferDescriptor gLightGridDesc;
    private ImageDescriptor gDepthDesc;
    private ImageDescriptor gNormalDesc;
    private ImageDescriptor gAlbedoDesc;
    private ImageDescriptor gEmissiveDesc;
    private ImageDescriptor gDirectDesc;
    private ImageDescriptor gBlockDirectDesc;
    private ImageDescriptor gShadowDesc;
    private ImageDescriptor gVoxelOccDesc;
    private ImageDescriptor gVoxelAlbedoDesc;
    private ImageDescriptor gVoxelMaskDesc;
    private ImageDescriptor gIrcDesc;
    private ImageDescriptor gOutGiDesc;
    private ImageDescriptor gSkyCloudEnvDesc;
    private ImageDescriptor gBeerShadowDesc;
    private StorageBufferDescriptor gAtmoParamsDesc;
    private StorageBufferDescriptor gDynLightsDesc;
    private ImageDescriptor gSkyIrradianceDesc;
    private ImageDescriptor gStbnDesc;
    private ImageDescriptor gPrevGiMomentsDesc;
    private AccelerationStructureDescriptor gTlasDesc;
    private StorageBufferDescriptor gSectionMetaDesc;
    private ImageDescriptor gBlockAtlasDesc;
    private StorageBufferDescriptor gSharcKeysDesc;
    private StorageBufferDescriptor gSharcResolvedDesc;
    private boolean pipelinesRtEnabled = false;
    private boolean pipelinesPosFetchEnabled = false;
    private boolean pipelinesFullSunEnabled = false;
    private boolean pipelinesInt64AtomicsEnabled = false;
    private boolean restirInitialIrcActive = isIrcActive();

    private ComputePipeline prefilterPipeline;
    private StorageBufferDescriptor pParamsDesc;
    private ImageDescriptor pDepthDesc;
    private ImageDescriptor pNormalDesc;
    private ImageDescriptor pInGiDesc;
    private ImageDescriptor pOutGiPrefDesc;

    private final VulkanImage[] prefilterReadBatch = new VulkanImage[1];
    private final VulkanImage[] prefilterWriteBatch = new VulkanImage[1];

    // P3-A Half-Res ReSTIR GI (3-pass: initial sample -> temporal reuse -> spatial pairwise MIS + mandatory RT validation).
    // Ping-pong reservoir SSBOs (2 x giWidth * giHeight * 32 B) are allocated lazily ONLY when RT+ReSTIR GI is active.
    private final StorageBuffer[] restirGiReservoirs = new StorageBuffer[2];
    private PerFrameParamBuffer restirGiParamsBuffers;
    private int restirFramesNum = 0;
    private boolean restirGiAllocated = false;
    private boolean restirGiPendingClear = true;
    private boolean hasRestirGiHistory = false;
    private boolean lastFrameUsedRestirGi = false;
    private int restirGiPing = 0;
    private int prevSubOffPacked = 0;
    private int prevRestirFrameCounter = 0;
    private final Matrix4f currInvMVP = new Matrix4f();
    private final Matrix4f prevInvMVP = new Matrix4f();

    private ComputePipeline restirInitialPipeline;
    private StorageBufferDescriptor riParamsDesc;
    private StorageBufferDescriptor riLightsDesc;
    private StorageBufferDescriptor riLightGridDesc;
    private ImageDescriptor riDepthDesc;
    private ImageDescriptor riNormalDesc;
    private ImageDescriptor riShadowDesc;
    private ImageDescriptor riVoxelOccDesc;
    private ImageDescriptor riVoxelAlbedoDesc;
    private ImageDescriptor riSkyCloudEnvDesc;
    private ImageDescriptor riBeerShadowDesc;
    private StorageBufferDescriptor riAtmoParamsDesc;
    private StorageBufferDescriptor riDynLightsDesc;
    private ImageDescriptor riSkyIrradianceDesc;
    private ImageDescriptor riStbnDesc;
    private ImageDescriptor riPrevGiMomentsDesc;
    private StorageBufferDescriptor riOutResDesc;
    private AccelerationStructureDescriptor riTlasDesc;
    private StorageBufferDescriptor riSectionMetaDesc;
    private ImageDescriptor riBlockAtlasDesc;
    private StorageBufferDescriptor riSharcKeysDesc;
    private StorageBufferDescriptor riSharcResolvedDesc;
    private ImageDescriptor riIrcDesc;
    private ImageDescriptor riMotionDesc;

    private ComputePipeline restirTemporalPipeline;
    private StorageBufferDescriptor rtParamsDesc;
    private ImageDescriptor rtDepthDesc;
    private ImageDescriptor rtNormalDesc;
    private ImageDescriptor rtMotionDesc;
    private ImageDescriptor rtPrevNormalDesc;
    private ImageDescriptor rtStbnDesc;
    private StorageBufferDescriptor rtPrevResDesc;
    private StorageBufferDescriptor rtCurrResDesc;

    private ComputePipeline restirSpatialPipeline;
    private StorageBufferDescriptor rsParamsDesc;
    private ImageDescriptor rsDepthDesc;
    private ImageDescriptor rsNormalDesc;
    private ImageDescriptor rsStbnDesc;
    private StorageBufferDescriptor rsInResDesc;
    private ImageDescriptor rsOutGiDesc;
    private AccelerationStructureDescriptor rsTlasDesc;
    private StorageBufferDescriptor rsOutResDesc;

    private int frameCounter = 0;
    private int lastSubOffsetPacked = 0;
    private boolean hasIrcHistory = false;
    private int prevOriginSecX = 0;
    private int prevOriginSecY = 0;
    private int prevOriginSecZ = 0;
    private int prevDimensionMode = EnvironmentState.DIM_OVERWORLD;

    private int pendingOriginSecX = 0;
    private int pendingOriginSecY = 0;
    private int pendingOriginSecZ = 0;
    private int pendingDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private boolean pendingIrcFullSweep = true;
    private long lastNearEmissiveEditGen = Long.MIN_VALUE;
    private boolean hasPrevSun = false;
    private float prevSunDirX = 0.0f;
    private float prevSunDirY = 1.0f;
    private float prevSunDirZ = 0.0f;
    private float prevSunIntensity = 0.0f;
    private int lightChangeCooldownFrames = 0;
    private boolean pendingForceFullRate = true;

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public void init(int renderWidth, int renderHeight, int framesNum) {
        this.restirFramesNum = Math.max(1, framesNum);
        updateDimensions(renderWidth, renderHeight);
        createIrcVolumes();
        createScreenTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();
        if (wantRestirGi()) {
            allocateRestirGiResources();
        }
    }

    public boolean wantRestirGi() {
        return RESTIR_GI_PROP_ENABLED && HybridConfig.isRtActive();
    }

    /** True when the most recently dispatched GI frame used Half-Res ReSTIR GI (enables 2-pass light ReBLUR GI). */
    public boolean isRestirGiActive() {
        return this.lastFrameUsedRestirGi;
    }

    private void updateDimensions(int w, int h) {
        this.renderWidth = Math.max(1, w);
        this.renderHeight = Math.max(1, h);
        this.giWidth = Math.max(1, this.renderWidth / 2);
        this.giHeight = Math.max(1, this.renderHeight / 2);
    }

    public boolean isIrcActive() {
        return !HybridConfig.isRtSharcActive();
    }

    private void createIrcVolumes() {
        freeIrcVolumes();
        if (!isIrcActive()) {
            this.hasIrcHistory = false;
            return;
        }
        for (int i = 0; i < 2; i++) {
            this.ircVolumes[i] = HybridResourceUtil.createComputeTarget3D(
                    "Hybrid IrcVolume_" + i, IRC_DIM, IRC_DIM, IRC_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, false);
        }
        this.ircPing = 0;
        this.lastIrcReadPing = 0;
        this.ircAllocated = true;
        this.hasIrcHistory = false;
    }

    private void freeIrcVolumes() {
        for (int i = 0; i < 2; i++) {
            this.ircVolumes[i] = HybridResourceUtil.freeImage(this.ircVolumes[i]);
        }
        this.ircPing = 0;
        this.lastIrcReadPing = 0;
        this.ircAllocated = false;
    }

    private void createScreenTargets() {
        this.giDiffuseHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid GiDiffuseHalf", this.giWidth, this.giHeight, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, true);

        this.giPrefilteredHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid GiPrefilteredHalf", this.giWidth, this.giHeight, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, true);
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid GiParams", PARAMS_BYTES, framesNum);
        this.prefilterParamsBuffers = new PerFrameParamBuffer("Hybrid GiPrefilterParams", PREFILTER_PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        this.restirInitialIrcActive = isIrcActive();
        this.iParamsDesc = new StorageBufferDescriptor(0, "GiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iVoxelOccDesc = new ImageDescriptor(3, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iVoxelAlbedoDesc = new ImageDescriptor(4, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iVoxelMaskDesc = new ImageDescriptor(5, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iShadowDesc = new ImageDescriptor(6, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iInIrcDesc = new ImageDescriptor(8, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iOutIrcDesc = new ImageDescriptor(14, "image3D", "outIrc", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.iSkyCloudEnvDesc = new ImageDescriptor(10, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iBeerShadowDesc = new ImageDescriptor(11, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.iAtmoParamsDesc = new StorageBufferDescriptor(12, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.iDynLightsDesc = new StorageBufferDescriptor(13, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        buildIrcPipeline();

        this.gParamsDesc = new StorageBufferDescriptor(0, "GiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gDirectDesc = new ImageDescriptor(7, "sampler2D", "directIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gBlockDirectDesc = new ImageDescriptor(14, "sampler2D", "blockIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gShadowDesc = new ImageDescriptor(8, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelOccDesc = new ImageDescriptor(9, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelAlbedoDesc = new ImageDescriptor(10, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gVoxelMaskDesc = new ImageDescriptor(11, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gIrcDesc = new ImageDescriptor(12, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gOutGiDesc = new ImageDescriptor(13, "image2D", "outGiDiffuseHalf", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.gSkyCloudEnvDesc = new ImageDescriptor(20, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gBeerShadowDesc = new ImageDescriptor(21, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gAtmoParamsDesc = new StorageBufferDescriptor(22, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gDynLightsDesc = new StorageBufferDescriptor(23, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gSkyIrradianceDesc = new ImageDescriptor(24, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gStbnDesc = new ImageDescriptor(25, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.gPrevGiMomentsDesc = new ImageDescriptor(26, "sampler2D", "prevGiMoments", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        buildDiffusePipeline();

        this.pParamsDesc = new StorageBufferDescriptor(0, "PrefilterParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pInGiDesc = new ImageDescriptor(3, "sampler2D", "inGiDiffuseHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pOutGiPrefDesc = new ImageDescriptor(4, "image2D", "outGiPrefilteredHalf", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.prefilterPipeline = ComputePipeline.builder("gi_prefilter")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/gi_prefilter.comp")
                .addStorageBuffer(this.pParamsDesc)
                .addImageDescriptor(this.pDepthDesc)
                .addImageDescriptor(this.pNormalDesc)
                .addImageDescriptor(this.pInGiDesc)
                .addImageDescriptor(this.pOutGiPrefDesc)
                .build();
    }

    private void buildIrcPipeline() {
        this.ircPipeline = HybridResourceUtil.cleanUpPipeline(this.ircPipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        this.pipelinesRtEnabled = useRt;
        this.pipelinesPosFetchEnabled = usePosFetch;

        if (!isIrcActive()) {
            this.iTlasDesc = null;
            this.iSectionMetaDesc = null;
            return;
        }

        ComputePipeline.Builder builder = ComputePipeline.builder("irc_update")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/irc_update.comp")
                .addStorageBuffer(this.iParamsDesc)
                .addStorageBuffer(this.iLightsDesc)
                .addStorageBuffer(this.iLightGridDesc)
                .addImageDescriptor(this.iVoxelOccDesc)
                .addImageDescriptor(this.iVoxelAlbedoDesc)
                .addImageDescriptor(this.iVoxelMaskDesc)
                .addImageDescriptor(this.iShadowDesc)
                .addImageDescriptor(this.iInIrcDesc)
                .addImageDescriptor(this.iOutIrcDesc)
                .addImageDescriptor(this.iSkyCloudEnvDesc)
                .addImageDescriptor(this.iBeerShadowDesc)
                .addStorageBuffer(this.iAtmoParamsDesc)
                .addStorageBuffer(this.iDynLightsDesc);
        if (useRt) {
            this.iTlasDesc = new AccelerationStructureDescriptor(7, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            this.iSectionMetaDesc = new StorageBufferDescriptor(9, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.iTlasDesc);
            builder.addStorageBuffer(this.iSectionMetaDesc);
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0"
            ));
        } else {
            this.iTlasDesc = null;
            this.iSectionMetaDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0", "HYBRID_RT_POSITION_FETCH", "0"));
        }
        this.ircPipeline = builder.build();
    }

    private void buildDiffusePipeline() {
        this.diffusePipeline = HybridResourceUtil.cleanUpPipeline(this.diffusePipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        boolean useFullSun = useRt && HybridConfig.skipNearShadowMap();
        boolean useInt64Atomics = useRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        this.pipelinesFullSunEnabled = useFullSun;
        this.pipelinesInt64AtomicsEnabled = useInt64Atomics;

        ComputePipeline.Builder builder = ComputePipeline.builder("diffuse_gi_dda")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/diffuse_gi_dda.comp")
                .addStorageBuffer(this.gParamsDesc)
                .addStorageBuffer(this.gLightsDesc)
                .addStorageBuffer(this.gLightGridDesc)
                .addImageDescriptor(this.gDepthDesc)
                .addImageDescriptor(this.gNormalDesc)
                .addImageDescriptor(this.gShadowDesc)
                .addImageDescriptor(this.gVoxelOccDesc)
                .addImageDescriptor(this.gVoxelAlbedoDesc)
                .addImageDescriptor(this.gIrcDesc)
                .addImageDescriptor(this.gOutGiDesc)
                .addImageDescriptor(this.gSkyCloudEnvDesc)
                .addImageDescriptor(this.gBeerShadowDesc)
                .addStorageBuffer(this.gAtmoParamsDesc)
                .addStorageBuffer(this.gDynLightsDesc)
                .addImageDescriptor(this.gSkyIrradianceDesc)
                .addImageDescriptor(this.gStbnDesc)
                .addImageDescriptor(this.gPrevGiMomentsDesc);
        if (useRt) {
            this.gTlasDesc = new AccelerationStructureDescriptor(15, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gSectionMetaDesc = new StorageBufferDescriptor(16, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gBlockAtlasDesc = new ImageDescriptor(17, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
            this.gSharcKeysDesc = new StorageBufferDescriptor(18, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            this.gSharcResolvedDesc = new StorageBufferDescriptor(19, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.setPushConstantSize(16);
            builder.addAccelerationStructure(this.gTlasDesc);
            builder.addStorageBuffer(this.gSectionMetaDesc);
            builder.addImageDescriptor(this.gBlockAtlasDesc);
            builder.addStorageBuffer(this.gSharcKeysDesc);
            builder.addStorageBuffer(this.gSharcResolvedDesc);
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                    "HYBRID_RT_FULL_SUN", useFullSun ? "1" : "0",
                    "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0"
            ));
        } else {
            // Non-RT SST/DDA path reads gAlbedo, gEmissive, directIrradiance, voxelSupermask, and blockIrradiance.
            builder.addImageDescriptor(this.gAlbedoDesc)
                    .addImageDescriptor(this.gEmissiveDesc)
                    .addImageDescriptor(this.gDirectDesc)
                    .addImageDescriptor(this.gVoxelMaskDesc)
                    .addImageDescriptor(this.gBlockDirectDesc);
            this.gTlasDesc = null;
            this.gSectionMetaDesc = null;
            this.gBlockAtlasDesc = null;
            this.gSharcKeysDesc = null;
            this.gSharcResolvedDesc = null;
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "0",
                    "HYBRID_RT_POSITION_FETCH", "0",
                    "HYBRID_RT_FULL_SUN", "0",
                    "HYBRID_SHARC_INT64_ATOMICS", "0"
            ));
        }
        this.diffusePipeline = builder.build();
    }

    public void rebuildPipelinesForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantPosFetch = wantRt && HybridConfig.useRtPositionFetch();
        boolean wantFullSun = wantRt && HybridConfig.skipNearShadowMap();
        boolean wantInt64Atomics = wantRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        boolean wantIrc = isIrcActive();
        boolean needDiffuseRebuild = this.pipelinesRtEnabled != wantRt
                || this.pipelinesPosFetchEnabled != wantPosFetch
                || this.pipelinesFullSunEnabled != wantFullSun
                || this.pipelinesInt64AtomicsEnabled != wantInt64Atomics;
        if (this.ircAllocated != wantIrc) {
            if (wantIrc) {
                createIrcVolumes();
            } else {
                freeIrcVolumes();
            }
            buildIrcPipeline();
        } else if (this.pipelinesRtEnabled != wantRt || this.pipelinesPosFetchEnabled != wantPosFetch) {
            buildIrcPipeline();
        }
        if (needDiffuseRebuild) {
            this.pipelinesRtEnabled = wantRt;
            this.pipelinesPosFetchEnabled = wantPosFetch;
            buildDiffusePipeline();
        }
        boolean wantRestir = wantRestirGi();
        if (!wantRestir) {
            if (this.restirGiAllocated) {
                freeRestirGiResources();
            }
        } else if (!this.restirGiAllocated) {
            allocateRestirGiResources();
        } else if (needDiffuseRebuild || this.restirInitialIrcActive != wantIrc) {
            buildRestirGiPipelines();
            this.hasRestirGiHistory = false;
            this.restirGiPendingClear = true;
        }
    }

    private void allocateRestirGiResources() {
        freeRestirGiResources();
        createRestirGiReservoirBuffers();
        if (this.restirFramesNum > 0) {
            this.restirGiParamsBuffers = new PerFrameParamBuffer(
                    "Hybrid RestirGiParams", RESTIR_GI_PARAMS_BYTES, this.restirFramesNum);
        }
        initRestirGiDescriptors();
        buildRestirGiPipelines();
        this.restirGiAllocated = true;
        this.restirGiPendingClear = true;
        this.hasRestirGiHistory = false;
        this.lastFrameUsedRestirGi = false;
        this.restirGiPing = 0;
    }

    private void createRestirGiReservoirBuffers() {
        freeRestirGiReservoirBuffers();
        long bufBytes = Math.max(RESTIR_GI_RESERVOIR_BYTES,
                (long) this.giWidth * (long) this.giHeight * RESTIR_GI_RESERVOIR_BYTES);
        for (int i = 0; i < 2; i++) {
            this.restirGiReservoirs[i] = new StorageBuffer(
                    "Hybrid RestirGiRes_" + i, bufBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        }
        this.restirGiPendingClear = true;
        this.hasRestirGiHistory = false;
        this.restirGiPing = 0;
    }

    private void freeRestirGiReservoirBuffers() {
        for (int i = 0; i < 2; i++) {
            if (this.restirGiReservoirs[i] != null) {
                this.restirGiReservoirs[i].scheduleFree();
                this.restirGiReservoirs[i] = null;
            }
        }
    }

    private void initRestirGiDescriptors() {
        this.riParamsDesc = new StorageBufferDescriptor(0, "GiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riShadowDesc = new ImageDescriptor(5, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riVoxelOccDesc = new ImageDescriptor(6, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riVoxelAlbedoDesc = new ImageDescriptor(7, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riSkyCloudEnvDesc = new ImageDescriptor(8, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riBeerShadowDesc = new ImageDescriptor(9, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riAtmoParamsDesc = new StorageBufferDescriptor(10, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riDynLightsDesc = new StorageBufferDescriptor(11, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riSkyIrradianceDesc = new ImageDescriptor(12, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riStbnDesc = new ImageDescriptor(13, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riPrevGiMomentsDesc = new ImageDescriptor(14, "sampler2D", "prevGiMoments", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riOutResDesc = new StorageBufferDescriptor(15, "OutGiResBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riTlasDesc = new AccelerationStructureDescriptor(16, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riSectionMetaDesc = new StorageBufferDescriptor(17, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riBlockAtlasDesc = new ImageDescriptor(18, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riSharcKeysDesc = new StorageBufferDescriptor(19, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riSharcResolvedDesc = new StorageBufferDescriptor(20, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.riIrcDesc = new ImageDescriptor(21, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.riMotionDesc = new ImageDescriptor(22, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.rtParamsDesc = new StorageBufferDescriptor(0, "RestirGiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rtDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rtNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rtMotionDesc = new ImageDescriptor(3, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rtPrevNormalDesc = new ImageDescriptor(4, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rtStbnDesc = new ImageDescriptor(5, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rtPrevResDesc = new StorageBufferDescriptor(6, "PrevGiResBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rtCurrResDesc = new StorageBufferDescriptor(7, "CurrGiResBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.rsParamsDesc = new StorageBufferDescriptor(0, "RestirGiParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rsDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rsNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rsStbnDesc = new ImageDescriptor(3, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rsInResDesc = new StorageBufferDescriptor(4, "CurrGiResBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rsOutGiDesc = new ImageDescriptor(5, "image2D", "outGiDiffuseHalf", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.rsTlasDesc = new AccelerationStructureDescriptor(6, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rsOutResDesc = new StorageBufferDescriptor(7, "OutGiResBuf", VK_SHADER_STAGE_COMPUTE_BIT);
    }

    private void buildRestirGiPipelines() {
        this.restirInitialPipeline = HybridResourceUtil.cleanUpPipeline(this.restirInitialPipeline);
        this.restirTemporalPipeline = HybridResourceUtil.cleanUpPipeline(this.restirTemporalPipeline);
        this.restirSpatialPipeline = HybridResourceUtil.cleanUpPipeline(this.restirSpatialPipeline);

        boolean usePosFetch = HybridConfig.useRtPositionFetch();
        boolean useFullSun = HybridConfig.skipNearShadowMap();
        boolean useInt64Atomics = DeviceManager.shaderBufferInt64AtomicsEnabled;
        boolean useIrc = isIrcActive();
        this.restirInitialIrcActive = useIrc;

        ComputePipeline.Builder riBuilder = ComputePipeline.builder("gi_initial_sample")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/gi_initial_sample.comp")
                .setPushConstantSize(16)
                .setShaderDefines(Map.of(
                        "HYBRID_USE_RT", "1",
                        "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                        "HYBRID_RT_FULL_SUN", useFullSun ? "1" : "0",
                        "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0",
                        "HYBRID_IRC_ACTIVE", useIrc ? "1" : "0"
                ))
                .addStorageBuffer(this.riParamsDesc)
                .addStorageBuffer(this.riLightsDesc)
                .addStorageBuffer(this.riLightGridDesc)
                .addImageDescriptor(this.riDepthDesc)
                .addImageDescriptor(this.riNormalDesc)
                .addImageDescriptor(this.riShadowDesc)
                .addImageDescriptor(this.riVoxelOccDesc)
                .addImageDescriptor(this.riVoxelAlbedoDesc)
                .addImageDescriptor(this.riSkyCloudEnvDesc)
                .addImageDescriptor(this.riBeerShadowDesc)
                .addStorageBuffer(this.riAtmoParamsDesc)
                .addStorageBuffer(this.riDynLightsDesc)
                .addImageDescriptor(this.riSkyIrradianceDesc)
                .addImageDescriptor(this.riStbnDesc)
                .addImageDescriptor(this.riPrevGiMomentsDesc)
                .addStorageBuffer(this.riOutResDesc)
                .addAccelerationStructure(this.riTlasDesc)
                .addStorageBuffer(this.riSectionMetaDesc)
                .addImageDescriptor(this.riBlockAtlasDesc)
                .addStorageBuffer(this.riSharcKeysDesc)
                .addStorageBuffer(this.riSharcResolvedDesc);
        if (useIrc) {
            riBuilder.addImageDescriptor(this.riIrcDesc);
        }
        riBuilder.addImageDescriptor(this.riMotionDesc);
        this.restirInitialPipeline = riBuilder.build();

        this.restirTemporalPipeline = ComputePipeline.builder("gi_restir_temporal")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/gi_restir_temporal.comp")
                .addStorageBuffer(this.rtParamsDesc)
                .addImageDescriptor(this.rtDepthDesc)
                .addImageDescriptor(this.rtNormalDesc)
                .addImageDescriptor(this.rtMotionDesc)
                .addImageDescriptor(this.rtPrevNormalDesc)
                .addImageDescriptor(this.rtStbnDesc)
                .addStorageBuffer(this.rtPrevResDesc)
                .addStorageBuffer(this.rtCurrResDesc)
                .build();

        this.restirSpatialPipeline = ComputePipeline.builder("gi_restir_spatial")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/gi_restir_spatial.comp")
                .setShaderDefines(Map.of("HYBRID_USE_RT", "1"))
                .addStorageBuffer(this.rsParamsDesc)
                .addImageDescriptor(this.rsDepthDesc)
                .addImageDescriptor(this.rsNormalDesc)
                .addImageDescriptor(this.rsStbnDesc)
                .addStorageBuffer(this.rsInResDesc)
                .addImageDescriptor(this.rsOutGiDesc)
                .addAccelerationStructure(this.rsTlasDesc)
                .addStorageBuffer(this.rsOutResDesc)
                .build();
    }

    private void freeRestirGiResources() {
        this.restirInitialPipeline = HybridResourceUtil.cleanUpPipeline(this.restirInitialPipeline);
        this.restirTemporalPipeline = HybridResourceUtil.cleanUpPipeline(this.restirTemporalPipeline);
        this.restirSpatialPipeline = HybridResourceUtil.cleanUpPipeline(this.restirSpatialPipeline);
        if (this.restirGiParamsBuffers != null) {
            this.restirGiParamsBuffers.free();
            this.restirGiParamsBuffers = null;
        }
        freeRestirGiReservoirBuffers();
        this.restirGiAllocated = false;
        this.restirInitialIrcActive = isIrcActive();
        this.restirGiPendingClear = true;
        this.hasRestirGiHistory = false;
        this.lastFrameUsedRestirGi = false;
        this.restirGiPing = 0;
    }

    public void resize(int newRenderWidth, int newRenderHeight) {
        int w = Math.max(1, newRenderWidth);
        int h = Math.max(1, newRenderHeight);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        freeScreenTargets();
        updateDimensions(w, h);
        createScreenTargets();
        if (this.restirGiAllocated) {
            createRestirGiReservoirBuffers();
        }
    }

    public void recreateForFrames(int newFramesNum) {
        this.restirFramesNum = Math.max(1, newFramesNum);
        if (this.paramsBuffers != null && this.prefilterParamsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
            this.prefilterParamsBuffers.recreateForFrames(newFramesNum);
        } else {
            freeParamsBuffers();
            allocateParamsBuffers(newFramesNum);
        }
        if (this.restirGiAllocated) {
            if (this.restirGiParamsBuffers != null) {
                this.restirGiParamsBuffers.recreateForFrames(newFramesNum);
            } else {
                this.restirGiParamsBuffers = new PerFrameParamBuffer(
                        "Hybrid RestirGiParams", RESTIR_GI_PARAMS_BYTES, newFramesNum);
            }
        }
    }

    public void resetHistory() {
        this.hasIrcHistory = false;
        this.prevOriginSecX = 0;
        this.prevOriginSecY = 0;
        this.prevOriginSecZ = 0;
        this.prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
        this.frameCounter = 0;
        this.lastSubOffsetPacked = 0;
        this.hasRestirGiHistory = false;
        this.restirGiPendingClear = true;
        this.lastFrameUsedRestirGi = false;
        this.restirGiPing = 0;
        this.prevSubOffPacked = 0;
        this.prevRestirFrameCounter = 0;
        this.lastNearEmissiveEditGen = Long.MIN_VALUE;
        this.hasPrevSun = false;
        this.lightChangeCooldownFrames = 0;
        this.pendingForceFullRate = true;
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        return prepareParams(frameIndex, shadowMap, voxelWorld, lightGrid, rtManager, null,
                invCurrMVP, currJitteredVP, camX, camY, camZ, timeSec);
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        int dimMode;
        float nightVisionScale;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            nightVisionScale = this.frameContext.nightVisionScale;
        } else {
            Minecraft mc = Minecraft.getInstance();
            dimMode = EnvironmentState.getDimensionMode(mc != null ? mc.level : null);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
        }
        if (dimMode != this.prevDimensionMode) {
            this.hasIrcHistory = false;
            this.hasRestirGiHistory = false;
            this.restirGiPendingClear = true;
        }
        if (invCurrMVP != null) {
            this.currInvMVP.set(invCurrMVP);
        } else {
            this.currInvMVP.identity();
        }

        // G1 Adaptive ReSTIR GI full-rate invalidation on NEAR (<32 m) emissive edits,
        // sun jumps, or camera cuts — never on distant chunk streaming or 16 m origin wraps.
        long curNearEditGen = lightGrid.getNearEmissiveEditGen();
        boolean nearEmissiveChanged = (this.lastNearEmissiveEditGen != Long.MIN_VALUE)
                && (curNearEditGen != this.lastNearEmissiveEditGen);
        this.lastNearEmissiveEditGen = curNearEditGen;

        Vector3f curSunDir = shadowMap.getSunDirection();
        float curSunInt = shadowMap.getSunIntensity();
        boolean sunJumped = false;
        if (this.hasPrevSun) {
            float sunDot = curSunDir.x * this.prevSunDirX
                    + curSunDir.y * this.prevSunDirY
                    + curSunDir.z * this.prevSunDirZ;
            sunJumped = (Math.abs(curSunInt - this.prevSunIntensity) > 0.05f) || (sunDot < 0.9995f);
        }
        this.prevSunDirX = curSunDir.x;
        this.prevSunDirY = curSunDir.y;
        this.prevSunDirZ = curSunDir.z;
        this.prevSunIntensity = curSunInt;
        this.hasPrevSun = true;

        if (nearEmissiveChanged || sunJumped) {
            // Hold 1/1 full rate for 2 frames so both checkerboard parities sample the new lighting.
            this.lightChangeCooldownFrames = Math.max(this.lightChangeCooldownFrames, 2);
        }
        boolean camCut = this.frameContext == null
                || this.frameContext.cameraCut
                || (this.frameContext.camDeltaX * this.frameContext.camDeltaX
                    + this.frameContext.camDeltaY * this.frameContext.camDeltaY
                    + this.frameContext.camDeltaZ * this.frameContext.camDeltaZ > 256.0f);
        this.pendingForceFullRate = !this.hasRestirGiHistory
                || this.restirGiPendingClear
                || camCut
                || (dimMode != this.prevDimensionMode)
                || nearEmissiveChanged
                || (this.lightChangeCooldownFrames > 0);

        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager, sharcCache,
                invCurrMVP, currJitteredVP, camX, camY, camZ, timeSec, dimMode, nightVisionScale);

        int dSecX = this.hasIrcHistory ? (voxelWorld.getOriginSecX() - this.prevOriginSecX) : 0;
        int dSecY = this.hasIrcHistory ? (voxelWorld.getOriginSecY() - this.prevOriginSecY) : 0;
        int dSecZ = this.hasIrcHistory ? (voxelWorld.getOriginSecZ() - this.prevOriginSecZ) : 0;
        this.pendingIrcFullSweep = !this.hasIrcHistory || dSecX != 0 || dSecY != 0 || dSecZ != 0;
        this.pendingOriginSecX = voxelWorld.getOriginSecX();
        this.pendingOriginSecY = voxelWorld.getOriginSecY();
        this.pendingOriginSecZ = voxelWorld.getOriginSecZ();
        this.pendingDimensionMode = dimMode;
        return true;
    }

    public void dispatchIrcUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchIrcUpdate(cmd, frameIndex, shadowMap, voxelWorld, lightGrid, rtManager, skyCloudEnvLUT, null, null);
    }

    public void dispatchIrcUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        dispatchIrcUpdate(cmd, frameIndex, shadowMap, voxelWorld, lightGrid, rtManager,
                skyCloudEnvLUT, atmosphereManager, beerShadowMap, null);
    }

    public void dispatchIrcUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf
    ) {
        if (!isIrcActive() || this.ircPipeline == null
                || this.ircVolumes[0] == null || this.ircVolumes[1] == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        StorageBuffer atmoBuf = resolveAtmoParams(atmosphereManager, frameIndex);
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());
        int writePing = this.ircPing;
        int readPing = 1 - writePing;
        this.iParamsDesc.setBuffer(paramsBuf);
        this.iLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.iLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.iVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.iVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.iVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.iShadowDesc.setImage(shadowMap.getDepthImage());
        this.iInIrcDesc.setImage(this.ircVolumes[readPing]);
        this.iOutIrcDesc.setImage(this.ircVolumes[writePing]);
        this.iSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : SharedDummyResources.getBlack2D());
        this.iBeerShadowDesc.setImage(bsmImg);
        this.iAtmoParamsDesc.setBuffer(atmoBuf);
        this.iDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        if (this.iTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.iTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.iSectionMetaDesc != null) {
            StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.iSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        }

        // Full 128^3 dispatch copies forward non-updated checkerboard voxels from readonly inIrc -> writeonly outIrc (0 race).
        this.ircPipeline.dispatch(cmd, frameIndex, IRC_DIM / 4, IRC_DIM / 4, IRC_DIM / 4);
    }

    public void commitIrcFrame() {
        if (!isIrcActive() || this.ircVolumes[0] == null || this.ircVolumes[1] == null) {
            return;
        }
        this.lastIrcReadPing = this.ircPing;
        this.ircPing = 1 - this.ircPing;
    }

    /**
     * Dispatches half-res diffuse GI and bilateral prefilter. Caller must have already
     * transitioned {@code ircVolume}, {@code directIrradiance}, and {@code blockIrradiance} to
     * {@code SHADER_READ_ONLY_OPTIMAL} ({@code readInFragment = true} for {@code ircVolume}) and
     * {@code giDiffuseHalf} to {@code GENERAL}.
     */
    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT
    ) {
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                sharcCache, directIrradiance, blockIrradiance, skyCloudEnvLUT, null, null);
    }

    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                sharcCache, directIrradiance, blockIrradiance, skyCloudEnvLUT, atmosphereManager, beerShadowMap, null);
    }

    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf
    ) {
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                sharcCache, directIrradiance, blockIrradiance, skyCloudEnvLUT, atmosphereManager, beerShadowMap,
                dynLightsBuf, null);
    }

    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage stbn3D
    ) {
        dispatchDiffuseAndPrefilter(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, lightGrid, rtManager,
                sharcCache, directIrradiance, blockIrradiance, skyCloudEnvLUT, atmosphereManager, beerShadowMap,
                dynLightsBuf, stbn3D, null);
    }

    public void dispatchDiffuseAndPrefilter(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage directIrradiance,
            VulkanImage blockIrradiance,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage stbn3D,
            VulkanImage prevGiMoments
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer preBuf = this.prefilterParamsBuffers != null ? this.prefilterParamsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || preBuf == null || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        StorageBuffer atmoBuf = resolveAtmoParams(atmosphereManager, frameIndex);
        VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                        ? atmosphereManager.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIFFUSE_GI);
        Renderer.pushDebugSection("Hybrid_DiffuseGI");

        // diffuse_gi_dda.comp & ReSTIR GI passes all use (8,4,1) single-warp Turing tiling; gi_prefilter stays (8,8,1).
        int giGx = HybridResourceUtil.divUp(this.giWidth, 8);
        int giGy = HybridResourceUtil.divUp(this.giHeight, 4);
        int preGx = HybridResourceUtil.divUp(this.giWidth, 8);
        int preGy = HybridResourceUtil.divUp(this.giHeight, 8);

        StorageBuffer restirParamsBuf = (this.restirGiParamsBuffers != null)
                ? this.restirGiParamsBuffers.get(frameIndex)
                : null;
        boolean runRestirGi = wantRestirGi()
                && this.restirGiAllocated
                && this.restirInitialPipeline != null
                && this.restirTemporalPipeline != null
                && this.restirSpatialPipeline != null
                && this.restirGiReservoirs[0] != null
                && this.restirGiReservoirs[1] != null
                && restirParamsBuf != null
                && rtManager != null
                && rtManager.isActive();

        if (runRestirGi) {
            dispatchRestirGi(
                    cmd, frameIndex, paramsBuf, restirParamsBuf, gbuffer, shadowMap, voxelWorld, lightGrid,
                    rtManager, sharcCache, skyCloudEnvLUT, atmosphereManager, bsmImg, atmoBuf,
                    dynLightsBuf, stbn3D, prevGiMoments, giGx, giGy);
        } else {
            this.gParamsDesc.setBuffer(paramsBuf);
            this.gLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.gLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.gDepthDesc.setImage(gbuffer.getDepth());
            this.gNormalDesc.setImage(gbuffer.getNormalMat());
            if (!this.pipelinesRtEnabled) {
                this.gAlbedoDesc.setImage(gbuffer.getAlbedo());
                this.gEmissiveDesc.setImage(gbuffer.getEmissive());
                this.gDirectDesc.setImage(directIrradiance);
                this.gBlockDirectDesc.setImage(blockIrradiance);
                this.gVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
            }
            this.gShadowDesc.setImage(shadowMap.getDepthImage());
            this.gVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.gVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
            this.gIrcDesc.setImage(getIrcReadImage());
            this.gOutGiDesc.setImage(this.giDiffuseHalf);
            this.gSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : SharedDummyResources.getBlack2D());
            this.gBeerShadowDesc.setImage(bsmImg);
            this.gAtmoParamsDesc.setBuffer(atmoBuf);
            this.gDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
            this.gSkyIrradianceDesc.setImage(
                    atmosphereManager != null && atmosphereManager.getSkyIrradianceLUT() != null
                            ? atmosphereManager.getSkyIrradianceLUT()
                            : SharedDummyResources.getBlack2D());
            this.gStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
            this.gPrevGiMomentsDesc.setImage(prevGiMoments != null ? prevGiMoments : SharedDummyResources.getBlack2D());
            if (this.gTlasDesc != null) {
                long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
                long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
                this.gTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
            }
            if (this.gSectionMetaDesc != null) {
                StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
                this.gSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
            }
            if (this.gBlockAtlasDesc != null) {
                this.gBlockAtlasDesc.setImage(HybridResourceUtil.resolveBlockAtlas(gbuffer.getAlbedo()));
            }
            if (this.gSharcKeysDesc != null && this.gSharcResolvedDesc != null) {
                StorageBuffer sharcKeys = sharcCache != null ? sharcCache.getKeysBufferForRead() : null;
                StorageBuffer sharcResolved = sharcCache != null ? sharcCache.getResolvedBufferForRead() : null;
                this.gSharcKeysDesc.setBuffer(sharcKeys != null ? sharcKeys : SharedDummyResources.getZeroBuffer());
                this.gSharcResolvedDesc.setBuffer(sharcResolved != null ? sharcResolved : SharedDummyResources.getZeroBuffer());
            }

            if (this.pipelinesRtEnabled) {
                this.diffusePipeline.bind(cmd, frameIndex);
                boolean hasRt = rtManager != null && rtManager.isActive();
                this.diffusePipeline.pushConstantsFloat4(
                        cmd,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterX() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterY() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereCenterZ() : 0.0f,
                        hasRt ? TlasBuilder.getLastColoredGlassSphereRadius() : -1.0f
                );
                this.diffusePipeline.dispatch(cmd, giGx, giGy, 1);
            } else {
                this.diffusePipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);
            }
            this.hasRestirGiHistory = false;
            this.lastFrameUsedRestirGi = false;
        }

        this.lastSubOffsetPacked = this.frameCounter & 3;
        try (MemoryStack stack = stackPush()) {
            if (runRestirGi) {
                // T4e: Skip gi_prefilter.comp when Half-Res ReSTIR GI already performs spatial resampling;
                // transition giDiffuseHalf directly to SHADER_READ_ONLY_OPTIMAL for SVGF ReBLUR GI.
                this.prefilterReadBatch[0] = this.giDiffuseHalf;
                VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.prefilterReadBatch);
            } else {
                this.prefilterReadBatch[0] = this.giDiffuseHalf;
                this.prefilterWriteBatch[0] = this.giPrefilteredHalf;
                VulkanImage.batchTransitionToCompute(stack, cmd, this.prefilterReadBatch, this.prefilterWriteBatch);

                this.paramWriter.reset(preBuf)
                        .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                        .putIVec4(0, 0, this.frameCounter, this.lastSubOffsetPacked)
                        .finish(PREFILTER_PARAMS_BYTES);

                this.pParamsDesc.setBuffer(preBuf);
                this.pDepthDesc.setImage(gbuffer.getDepth());
                this.pNormalDesc.setImage(gbuffer.getNormalMat());
                this.pInGiDesc.setImage(this.giDiffuseHalf);
                this.pOutGiPrefDesc.setImage(this.giPrefilteredHalf);
                this.prefilterPipeline.dispatch(cmd, frameIndex, preGx, preGy, 1);

                VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.prefilterWriteBatch);
            }
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIFFUSE_GI);

        this.prevInvMVP.set(this.currInvMVP);
        this.prevSubOffPacked = this.frameCounter & 3;
        this.prevRestirFrameCounter = this.frameCounter;
        this.prevOriginSecX = this.pendingOriginSecX;
        this.prevOriginSecY = this.pendingOriginSecY;
        this.prevOriginSecZ = this.pendingOriginSecZ;
        this.prevDimensionMode = this.pendingDimensionMode;
        if (isIrcActive()) {
            this.hasIrcHistory = true;
        }
        this.frameCounter++;
        if (this.lightChangeCooldownFrames > 0) {
            this.lightChangeCooldownFrames--;
        }
    }

    private void dispatchRestirGi(
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer giParamsBuf,
            StorageBuffer restirParamsBuf,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage bsmImg,
            StorageBuffer atmoBuf,
            StorageBuffer dynLightsBuf,
            VulkanImage stbn3D,
            VulkanImage prevGiMoments,
            int giGx,
            int giGy
    ) {
        // Fixed-role ping-pong with spatial->temporal feedback & zero read-write hazards:
        //   workResBuf (buf[0]): Pass 1 (W) -> Pass 2 (R/W) -> Pass 3 (R)
        //   histResBuf (buf[1]): Pass 2 (R prev validated) -> Pass 3 (W curr validated -> next frame's prev)
        StorageBuffer workResBuf = this.restirGiReservoirs[0];
        StorageBuffer histResBuf = this.restirGiReservoirs[1];

        try (MemoryStack stack = stackPush()) {
            if (this.restirGiPendingClear) {
                recordRestirBufferBarrier2(stack, cmd,
                        workResBuf.getId(), histResBuf.getId(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                vkCmdFillBuffer(cmd, workResBuf.getId(), 0L, VK_WHOLE_SIZE, 0);
                vkCmdFillBuffer(cmd, histResBuf.getId(), 0L, VK_WHOLE_SIZE, 0);
                recordRestirBufferBarrier2(stack, cmd,
                        workResBuf.getId(), histResBuf.getId(),
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                this.restirGiPendingClear = false;
                this.hasRestirGiHistory = false;
            } else {
                // Cross-frame WAR barrier: ensure previous frame's Pass 3 read on workResBuf finishes before Pass 1 writes.
                recordRestirBufferBarrier1(stack, cmd, workResBuf.getId(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
            }
        }

        writeRestirGiParams(restirParamsBuf, shadowMap, rtManager);

        long tlasHandle = rtManager.getCurrentTlasHandle(frameIndex);
        long tlasGen = rtManager.getCurrentTlasGeneration(frameIndex);
        StorageBuffer metaBuf = rtManager.getSectionVertexMetaBuffer(frameIndex);
        VulkanImage stbnImg = stbn3D != null ? stbn3D : SharedDummyResources.getZero3D();
        StorageBuffer sharcKeys = sharcCache != null ? sharcCache.getKeysBufferForRead() : null;
        StorageBuffer sharcResolved = sharcCache != null ? sharcCache.getResolvedBufferForRead() : null;

        // Pass 1: gi_initial_sample.comp (1 cosine hemisphere RT ray + Two-Sided Veach MIS + 3D IRC + jittered SHaRC)
        this.riParamsDesc.setBuffer(giParamsBuf);
        this.riLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.riLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.riDepthDesc.setImage(gbuffer.getDepth());
        this.riNormalDesc.setImage(gbuffer.getNormalMat());
        this.riShadowDesc.setImage(shadowMap.getDepthImage());
        this.riVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.riVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.riSkyCloudEnvDesc.setImage(skyCloudEnvLUT != null ? skyCloudEnvLUT : SharedDummyResources.getBlack2D());
        this.riBeerShadowDesc.setImage(bsmImg);
        this.riAtmoParamsDesc.setBuffer(atmoBuf);
        this.riDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.riSkyIrradianceDesc.setImage(
                atmosphereManager != null && atmosphereManager.getSkyIrradianceLUT() != null
                        ? atmosphereManager.getSkyIrradianceLUT()
                        : SharedDummyResources.getBlack2D());
        this.riStbnDesc.setImage(stbnImg);
        this.riPrevGiMomentsDesc.setImage(prevGiMoments != null ? prevGiMoments : SharedDummyResources.getBlack2D());
        this.riOutResDesc.setBuffer(workResBuf);
        this.riTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        this.riSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        this.riBlockAtlasDesc.setImage(HybridResourceUtil.resolveBlockAtlas(gbuffer.getAlbedo()));
        this.riSharcKeysDesc.setBuffer(sharcKeys != null ? sharcKeys : SharedDummyResources.getZeroBuffer());
        this.riSharcResolvedDesc.setBuffer(sharcResolved != null ? sharcResolved : SharedDummyResources.getZeroBuffer());
        if (this.restirInitialIrcActive) {
            this.riIrcDesc.setImage(getIrcReadImage());
        }
        this.riMotionDesc.setImage(gbuffer.getMotion());

        this.restirInitialPipeline.bind(cmd, frameIndex);
        this.restirInitialPipeline.pushConstantsFloat4(
                cmd,
                TlasBuilder.getLastColoredGlassSphereCenterX(),
                TlasBuilder.getLastColoredGlassSphereCenterY(),
                TlasBuilder.getLastColoredGlassSphereCenterZ(),
                TlasBuilder.getLastColoredGlassSphereRadius()
        );
        this.restirInitialPipeline.dispatch(cmd, giGx, giGy, 1);

        // Targeted Sync2 barrier: Pass 1 write -> Pass 2 R/W on workResBuf, and prev-frame Pass 3 write -> Pass 2 R on histResBuf.
        try (MemoryStack stack = stackPush()) {
            recordRestirComputePairBarrier(stack, cmd,
                    workResBuf.getId(), VK_ACCESS_2_SHADER_WRITE_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    histResBuf.getId(), VK_ACCESS_2_SHADER_WRITE_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR);
        }

        // Pass 2: gi_restir_temporal.comp (sub-pixel exact reprojection + grazing-aware plane test -> M_max = 20 Pairwise MIS)
        this.rtParamsDesc.setBuffer(restirParamsBuf);
        this.rtDepthDesc.setImage(gbuffer.getDepth());
        this.rtNormalDesc.setImage(gbuffer.getNormalMat());
        this.rtMotionDesc.setImage(gbuffer.getMotion());
        this.rtPrevNormalDesc.setImage(gbuffer.getPrevNormalMat());
        this.rtStbnDesc.setImage(stbnImg);
        this.rtPrevResDesc.setBuffer(histResBuf);
        this.rtCurrResDesc.setBuffer(workResBuf);
        this.restirTemporalPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

        // Targeted Sync2 barrier: Pass 2 write -> Pass 3 read on workResBuf, and Pass 2 read -> Pass 3 write on histResBuf.
        try (MemoryStack stack = stackPush()) {
            recordRestirComputePairBarrier(stack, cmd,
                    workResBuf.getId(), VK_ACCESS_2_SHADER_WRITE_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR,
                    histResBuf.getId(), VK_ACCESS_2_SHADER_READ_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
        }

        // Pass 3: gi_restir_spatial.comp (M-scaled compact disk Pairwise MIS + mandatory RT validation ray -> giDiffuseHalf + histResBuf feedback)
        this.rsParamsDesc.setBuffer(restirParamsBuf);
        this.rsDepthDesc.setImage(gbuffer.getDepth());
        this.rsNormalDesc.setImage(gbuffer.getNormalMat());
        this.rsStbnDesc.setImage(stbnImg);
        this.rsInResDesc.setBuffer(workResBuf);
        this.rsOutGiDesc.setImage(this.giDiffuseHalf);
        this.rsTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        this.rsOutResDesc.setBuffer(histResBuf);
        this.restirSpatialPipeline.dispatch(cmd, frameIndex, giGx, giGy, 1);

        this.hasRestirGiHistory = true;
        this.lastFrameUsedRestirGi = true;
    }

    private void writeRestirGiParams(
            StorageBuffer buf,
            ShadowMap shadowMap,
            RtAccelerationManager rtManager
    ) {
        float cdx = 0.0f;
        float cdy = 0.0f;
        float cdz = 0.0f;
        float jdx = 0.0f;
        float jdy = 0.0f;
        float nightVision = 0.0f;
        int dimMode = this.pendingDimensionMode;
        boolean camCut = false;
        if (this.frameContext != null) {
            cdx = this.frameContext.camDeltaX;
            cdy = this.frameContext.camDeltaY;
            cdz = this.frameContext.camDeltaZ;
            jdx = this.frameContext.jitterDeltaX;
            jdy = this.frameContext.jitterDeltaY;
            nightVision = this.frameContext.nightVisionScale;
            dimMode = this.frameContext.dimMode;
            camCut = this.frameContext.cameraCut
                    || (cdx * cdx + cdy * cdy + cdz * cdz > 256.0f);
        } else {
            camCut = true;
        }
        boolean validHist = this.hasRestirGiHistory && !camCut && (dimMode == this.prevDimensionMode);
        int currSub = this.frameCounter & 3;
        int packedFlags = (validHist ? 1 : 0)
                | ((this.prevSubOffPacked & 3) << 8)
                | (currSub << 12)
                | (this.pendingForceFullRate ? (1 << 16) : 0);

        this.paramWriter.reset(buf)
                // offset 0: invCurrMVP
                .putMat4(this.currInvMVP)
                // offset 64: prevInvMVP
                .putMat4(validHist ? this.prevInvMVP : this.currInvMVP)
                // offset 128: cameraDeltaAndNv
                .putVec4(cdx, cdy, cdz, Math.clamp(nightVision, 0.0f, 1.0f))
                // offset 144: jitterDeltaAndTlasRad
                .putVec4(
                        jdx,
                        jdy,
                        (float) (((rtManager != null ? rtManager.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS) + 1) * 16),
                        shadowMap.getSunIntensity())
                // offset 160: tlasCamOffset
                .putVec4(
                        rtManager.getTlasCamOffsetX(),
                        rtManager.getTlasCamOffsetY(),
                        rtManager.getTlasCamOffsetZ(),
                        (float) rtManager.getRtFlags())
                // offset 176: renderAndGiSize
                .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                // offset 192: flagsAndFrame
                .putIVec4(this.frameCounter, dimMode, packedFlags, this.prevRestirFrameCounter)
                .finish(RESTIR_GI_PARAMS_BYTES);
    }

    private static void recordRestirBufferBarrier1(
            MemoryStack stack,
            VkCommandBuffer cmd,
            long bufferId,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        VkBufferMemoryBarrier2KHR.Buffer barrier = VkBufferMemoryBarrier2KHR.calloc(1, stack);
        fillRestirBufferBarrier(barrier.get(0), bufferId, srcStage, srcAccess, dstStage, dstAccess);
        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barrier);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    private static void recordRestirBufferBarrier2(
            MemoryStack stack,
            VkCommandBuffer cmd,
            long bufId0,
            long bufId1,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        VkBufferMemoryBarrier2KHR.Buffer barriers = VkBufferMemoryBarrier2KHR.calloc(2, stack);
        fillRestirBufferBarrier(barriers.get(0), bufId0, srcStage, srcAccess, dstStage, dstAccess);
        fillRestirBufferBarrier(barriers.get(1), bufId1, srcStage, srcAccess, dstStage, dstAccess);
        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    private static void recordRestirComputePairBarrier(
            MemoryStack stack,
            VkCommandBuffer cmd,
            long bufId0,
            long srcAccess0,
            long dstAccess0,
            long bufId1,
            long srcAccess1,
            long dstAccess1
    ) {
        VkBufferMemoryBarrier2KHR.Buffer barriers = VkBufferMemoryBarrier2KHR.calloc(2, stack);
        fillRestirBufferBarrier(barriers.get(0), bufId0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, srcAccess0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, dstAccess0);
        fillRestirBufferBarrier(barriers.get(1), bufId1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, srcAccess1,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, dstAccess1);
        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);
    }

    private static void fillRestirBufferBarrier(
            VkBufferMemoryBarrier2 barrier,
            long bufferId,
            long srcStage,
            long srcAccess,
            long dstStage,
            long dstAccess
    ) {
        barrier.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(dstStage)
                .dstAccessMask(dstAccess)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(bufferId)
                .offset(0L)
                .size(VK_WHOLE_SIZE);
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            int dimMode,
            float nightVisionScale
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int dSecX = this.hasIrcHistory ? (voxelWorld.getOriginSecX() - this.prevOriginSecX) : 0;
        int dSecY = this.hasIrcHistory ? (voxelWorld.getOriginSecY() - this.prevOriginSecY) : 0;
        int dSecZ = this.hasIrcHistory ? (voxelWorld.getOriginSecZ() - this.prevOriginSecZ) : 0;
        int anchorBlockX = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorX()) : 0;
        int anchorBlockY = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorY()) : 0;
        int anchorBlockZ = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorZ()) : 0;
        int sharcFrameId = sharcCache != null ? sharcCache.getFrameCounter() : 0;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: currJitteredVP, offset 128: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(currJitteredVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 192: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 208: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 224: voxelCamOffset (w = worldTimeSec)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        timeSec)
                // offset 240: lightGridCamOffset (w = activeLightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 256: worldPhase (x = tlasRadiusBlocks; y = forceFullRate [G1]; z = ircActive [G1]; w = dimMode + nightVisionScale * 0.5)
                .putVec4(
                        (float) (((rtManager != null ? rtManager.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS) + 1) * 16),
                        this.pendingForceFullRate ? 1.0f : 0.0f,
                        isIrcActive() ? 1.0f : 0.0f,
                        (float) dimMode + Math.clamp(nightVisionScale, 0.0f, 1.0f) * 0.5f)
                // offset 272: voxelOriginMod + frameCounter
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 288: lightGridOriginCell + hasIrcHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        (isIrcActive() && this.hasIrcHistory) ? 1 : 0)
                // offset 304: renderAndGiSize
                .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                // offset 320: originSecDelta
                .putIVec4(dSecX, dSecY, dSecZ, shadowMap.getResolution())
                // offset 336: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                // offset 352: tlasAnchorBlock (.xyz = world block coords of TLAS anchor, .w = sharcFrameId)
                .putIVec4(anchorBlockX, anchorBlockY, anchorBlockZ, sharcFrameId)
                .finish(PARAMS_BYTES);
    }

    private void freeScreenTargets() {
        this.giDiffuseHalf = HybridResourceUtil.freeImage(this.giDiffuseHalf);
        this.giPrefilteredHalf = HybridResourceUtil.freeImage(this.giPrefilteredHalf);
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        if (this.prefilterParamsBuffers != null) {
            this.prefilterParamsBuffers.free();
            this.prefilterParamsBuffers = null;
        }
    }

    private static StorageBuffer resolveAtmoParams(AtmosphereManager atmosphereManager, int frameIndex) {
        if (atmosphereManager != null) {
            StorageBuffer buf = atmosphereManager.getParamsBuffer(frameIndex);
            if (buf != null) {
                return buf;
            }
        }
        return SharedDummyResources.getZeroBuffer();
    }

    public void cleanUp() {
        freeRestirGiResources();
        this.ircPipeline = HybridResourceUtil.cleanUpPipeline(this.ircPipeline);
        this.diffusePipeline = HybridResourceUtil.cleanUpPipeline(this.diffusePipeline);
        this.prefilterPipeline = HybridResourceUtil.cleanUpPipeline(this.prefilterPipeline);
        freeParamsBuffers();
        freeScreenTargets();
        freeIrcVolumes();
    }

    public VulkanImage getGiDiffuseHalf() {
        return this.giDiffuseHalf;
    }

    /**
     * Returns the final half-res GI signal ready in {@code SHADER_READ_ONLY_OPTIMAL}:
     * {@code giDiffuseHalf} directly when Half-Res ReSTIR GI skips {@code gi_prefilter.comp},
     * or {@code giPrefilteredHalf} in RT-OFF / non-ReSTIR mode.
     */
    public VulkanImage getGiOutputImage() {
        return this.lastFrameUsedRestirGi ? this.giDiffuseHalf : this.giPrefilteredHalf;
    }

    public VulkanImage getGiPrefilteredHalf() {
        return getGiOutputImage();
    }

    public VulkanImage getIrcReadImage() {
        if (!isIrcActive() || this.ircVolumes[this.lastIrcReadPing] == null) {
            return SharedDummyResources.getZero3D();
        }
        return this.ircVolumes[this.lastIrcReadPing];
    }

    public VulkanImage getIrcPrevReadImage() {
        if (!isIrcActive() || this.ircVolumes[1 - this.ircPing] == null) {
            return null;
        }
        return this.ircVolumes[1 - this.ircPing];
    }

    public VulkanImage getIrcWriteImage() {
        if (!isIrcActive() || this.ircVolumes[this.ircPing] == null) {
            return null;
        }
        return this.ircVolumes[this.ircPing];
    }

    public int getGiWidth() {
        return this.giWidth;
    }

    public int getGiHeight() {
        return this.giHeight;
    }

    public int getLastSubOffsetPacked() {
        return this.lastSubOffsetPacked;
    }

    /** Sub-pixel offset (0..3) that the upcoming {@link #dispatchDiffuseAndPrefilter} call will use. */
    public int getNextSubOffsetPacked() {
        return this.frameCounter & 3;
    }
}
