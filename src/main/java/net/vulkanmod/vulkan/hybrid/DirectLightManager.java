package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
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
 * Step 4 Direct Lighting manager:
 * <ul>
 *     <li>Unified static+dynamic {@code lightId} ReSTIR DI (Pre-WinA 1b ReGIR L0/L1 + LightGrid fallback
 *         with O(K) GRIS Pairwise MIS temporal &amp; spatial reuse using 2 ping-pong reservoir images —
 *         no separate {@code resStateTmp}/{@code resStatsTmp}, saving 18.9 MiB VRAM)</li>
 *     <li>Split-overlap 1-SPP physical 0.2666 deg Cone-RT Sun ({@code direct_sun_rt.comp}, 0..320 m +
 *         1/8-amortized Far CSM 320..512 m) + Stage-10 contact-hardening SIGMA denoiser
 *         ({@code sigma_sun_denoise.comp}) when RT Cone-Sun is active, or full 5x5 Tent PCF CSM
 *         when {@code RT_MODE == OFF}</li>
 * </ul>
 */
public class DirectLightManager {

    // DirectLightParams std430 size: 2 mat4 + 5 vec4 + 4 ivec4 (272) + mat4 shadowVP_far (64)
    // + vec4 farShadowCamOffset (16) + vec4 tlasCamOffset (16) + mat4 cloudShadowVP (64)
    // + vec4 cloudShadowBounds (16) + mat4 currJitteredVP (64) + uvec4 entityShadowMask (16)
    // + vec4 glassSphere (16) = 544 bytes
    public static final int PARAMS_BYTES = 544;
    // 4,096 B (1024 uints = 32,768 16x16 tiles) supports up to 4K (240x135 tiles) with zero resize.
    public static final long TILE_MASK_BYTES = 4096L;
    public static final int WIN_A_PRE_BARRIER_COUNT = 1;
    public static final int WIN_AB_BARRIER_COUNT = 2;
    public static final int POST_WIN_B_BARRIER_COUNT = 1;
    // Conservative NDC expansion (~2.56m on +-64m near CSM) covering ray normal/cam-pull bias and shadow-cell edges.
    private static final float ENTITY_SHADOW_NDC_PAD = 0.04f;
    private static final float DEFAULT_SUN_ANGULAR_RADIUS_RAD = 0.004653048f; // 0.2666 deg

    private static final int RESTIR_FLAG_STATIC_IDS_VALID = 1;
    private static final int RESTIR_FLAG_REGIR_ACTIVE = 2;
    private static final int RESTIR_FLAG_SIGMA_HISTORY_VALID = 4;

    private int width;
    private int height;

    private VulkanImage blockIrradiance;
    private VulkanImage sunIrradiance;
    private final VulkanImage[] distHistory = new VulkanImage[2];
    // [0] = spatial/history reservoir (read in WinA, written in WinB), [1] = temporal intermediate (written in WinA, read in WinB)
    private final VulkanImage[] resState = new VulkanImage[2];
    private final VulkanImage[] resStats = new VulkanImage[2];

    // P2-A SIGMA Cone-RT Sun targets (lazy-allocated when RT Cone-Sun is active)
    private VulkanImage sigmaSunRaw;
    private final VulkanImage[] sigmaSunHistory = new VulkanImage[2];
    private VulkanImage dummySunUnused;
    private boolean dummySunInitialized = false;
    private boolean sigmaResourcesAllocated = false;

    // P7 16x16 tile bitmasks (4,096 B DEVICE_LOCAL each, zero resize up to 4K)
    private StorageBuffer restirActiveTileMask;
    private StorageBuffer directTileMask;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline temporalPipeline;
    private StorageBufferDescriptor tParamsDesc;
    private StorageBufferDescriptor tLightsDesc;
    private StorageBufferDescriptor tLightGridDesc;
    private ImageDescriptor tDepthDesc;
    private ImageDescriptor tNormalDesc;
    private ImageDescriptor tMotionDesc;
    private ImageDescriptor tPrevDistDesc;
    private ImageDescriptor tPrevNormDesc;
    private ImageDescriptor tResStatePrevDesc;
    private ImageDescriptor tResStatsPrevDesc;
    private ImageDescriptor tResStateTmpDesc;
    private ImageDescriptor tResStatsTmpDesc;
    private ImageDescriptor tVoxelOccDesc;
    private ImageDescriptor tVoxelMaskDesc;
    private ImageDescriptor tStbnDesc;
    private StorageBufferDescriptor tRegirCellsDesc;
    private StorageBufferDescriptor tDynLightsDesc;
    private StorageBufferDescriptor tRestirTileMaskDesc;

    private ComputePipeline directPipeline;
    private ComputePipeline directSigmaPipeline;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dDepthDesc;
    private ImageDescriptor dNormalDesc;
    private ImageDescriptor dShadowDesc;
    private ImageDescriptor dVoxelOccDesc;
    private ImageDescriptor dVoxelMaskDesc;
    private ImageDescriptor dResStateTmpDesc;
    private ImageDescriptor dResStatsTmpDesc;
    private ImageDescriptor dOutDirectDesc;
    private ImageDescriptor dOutSunDesc;
    private ImageDescriptor dOutResStateCurrDesc;
    private ImageDescriptor dOutResStatsCurrDesc;
    private ImageDescriptor dOutPrevDistDesc;
    private ImageDescriptor dBeerShadowDesc;
    private ImageDescriptor dVoxelAlbedoDesc;
    private ImageDescriptor dColoredShadowDesc;
    private ImageDescriptor dShadowFarDesc;
    private StorageBufferDescriptor dDynLightsDesc;
    private ImageDescriptor dTransmittanceDesc;
    private ImageDescriptor dStbnDesc;
    private StorageBufferDescriptor dLightsDesc;
    private StorageBufferDescriptor dDirectTileMaskDesc;
    private StorageBufferDescriptor dRestirTileMaskDesc;
    private AccelerationStructureDescriptor dTlasDesc;
    private StorageBufferDescriptor dSectionMetaDesc;
    private ImageDescriptor dBlockAtlasDesc;
    private boolean directPipelineRtEnabled = false;
    private boolean directPipelineSigmaEnabled = false;

    // Split-overlap direct_sun_rt.comp (WinA->WinB overlap slot)
    private ComputePipeline directSunRtPipeline;
    private StorageBufferDescriptor srParamsDesc;
    private ImageDescriptor srDepthDesc;
    private ImageDescriptor srNormalDesc;
    private ImageDescriptor srShadowFarDesc;
    private ImageDescriptor srVoxelOccDesc;
    private ImageDescriptor srVoxelAlbedoDesc;
    private ImageDescriptor srBeerShadowDesc;
    private ImageDescriptor srTransmittanceDesc;
    private ImageDescriptor srStbnDesc;
    private ImageDescriptor srOutSigmaRawDesc;
    private ImageDescriptor srOutSunUnshadowedDesc;
    private AccelerationStructureDescriptor srTlasDesc;
    private StorageBufferDescriptor srSectionMetaDesc;
    private ImageDescriptor srBlockAtlasDesc;

    // Stage-10 sigma_sun_denoise.comp (post-WinB barrier, pre-diffuse_gi_dda)
    private ComputePipeline sigmaSunDenoisePipeline;
    private StorageBufferDescriptor sdParamsDesc;
    private ImageDescriptor sdDepthDesc;
    private ImageDescriptor sdNormalDesc;
    private ImageDescriptor sdMotionDesc;
    private ImageDescriptor sdPrevDistDesc;
    private ImageDescriptor sdPrevNormDesc;
    private ImageDescriptor sdSigmaRawDesc;
    private ImageDescriptor sdSigmaHistPrevDesc;
    private ImageDescriptor sdOutSigmaHistCurrDesc;
    private ImageDescriptor sdSunIrradianceDesc;
    private final VulkanImage[] postSigmaReadBatch = new VulkanImage[2];

    private final Matrix4f identityMat = new Matrix4f().identity();

    private int currPing = 0;
    private int lastPrevPing = 1;
    private int lastCurrPing = 0;
    private int sigmaPing = 0;
    private int frameCounter = 0;
    private boolean hasPrevHistory = false;
    private boolean prevHistoryValid = false;
    private boolean sigmaHistoryValid = false;
    private long prevLightLayoutGen = Long.MIN_VALUE;
    private int prevGridOriginBlockX, prevGridOriginBlockY, prevGridOriginBlockZ;

    private final Matrix4f cloudShadowVP = new Matrix4f();
    private float cloudShadowOriginX = 0.0f;
    private float cloudShadowOriginZ = 0.0f;
    private float cloudShadowHalfExtent = 0.0f;
    private boolean cloudShadowActive = false;
    private int entityShadowMaskLo = -1;
    private int entityShadowMaskHi = -1;

    public void init(int width, int height, int framesNum) {
        this.width = Math.max(1, width);
        this.height = Math.max(1, height);

        createImages();
        allocateTileMaskBuffers();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void allocateTileMaskBuffers() {
        freeTileMaskBuffers();
        this.restirActiveTileMask = new StorageBuffer(
                "Hybrid RestirActiveTileMask", TILE_MASK_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        this.directTileMask = new StorageBuffer(
                "Hybrid DirectTileMask", TILE_MASK_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
    }

    private void freeTileMaskBuffers() {
        if (this.restirActiveTileMask != null) {
            this.restirActiveTileMask.scheduleFree();
            this.restirActiveTileMask = null;
        }
        if (this.directTileMask != null) {
            this.directTileMask.scheduleFree();
            this.directTileMask = null;
        }
    }

    private void createImages() {
        this.blockIrradiance = HybridResourceUtil.createComputeTarget2D("Hybrid BlockIrradiance", this.width, this.height, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, true);
        this.sunIrradiance = HybridResourceUtil.createComputeTarget2D("Hybrid SunIrradiance", this.width, this.height, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, true);
        this.distHistory[0] = HybridResourceUtil.createComputeTarget2D("Hybrid DistHistory_0", this.width, this.height, VK_FORMAT_R32_SFLOAT, false, true);
        this.distHistory[1] = HybridResourceUtil.createComputeTarget2D("Hybrid DistHistory_1", this.width, this.height, VK_FORMAT_R32_SFLOAT, false, true);
        this.resState[0] = HybridResourceUtil.createComputeTarget2D("Hybrid ResState_Hist", this.width, this.height, VK_FORMAT_R16G16B16A16_UINT, false, true);
        this.resState[1] = HybridResourceUtil.createComputeTarget2D("Hybrid ResState_Temp", this.width, this.height, VK_FORMAT_R16G16B16A16_UINT, false, true);
        this.resStats[0] = HybridResourceUtil.createComputeTarget2D("Hybrid ResStats_Hist", this.width, this.height, VK_FORMAT_R32G32_UINT, false, true);
        this.resStats[1] = HybridResourceUtil.createComputeTarget2D("Hybrid ResStats_Temp", this.width, this.height, VK_FORMAT_R32G32_UINT, false, true);

        if (HybridConfig.isRtConeSunActive()) {
            createSigmaImages();
        } else {
            freeSigmaImages();
        }

        this.currPing = 0;
        this.lastPrevPing = 1;
        this.lastCurrPing = 0;
        this.sigmaPing = 0;
        this.hasPrevHistory = false;
        this.prevHistoryValid = false;
        this.sigmaHistoryValid = false;
    }

    private void createSigmaImages() {
        freeSigmaImages();
        this.sigmaSunRaw = HybridResourceUtil.createComputeTarget2D("Hybrid SigmaSunRaw", this.width, this.height, VK_FORMAT_R16G16_SFLOAT, false, true);
        this.sigmaSunHistory[0] = HybridResourceUtil.createComputeTarget2D("Hybrid SigmaSunHist_0", this.width, this.height, VK_FORMAT_R16G16_SFLOAT, true, true);
        this.sigmaSunHistory[1] = HybridResourceUtil.createComputeTarget2D("Hybrid SigmaSunHist_1", this.width, this.height, VK_FORMAT_R16G16_SFLOAT, true, true);
        this.dummySunUnused = HybridResourceUtil.createComputeTarget2D("Hybrid DummySunUnused", 1, 1, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, true);
        this.dummySunInitialized = false;
        this.sigmaResourcesAllocated = true;
        this.sigmaPing = 0;
        this.sigmaHistoryValid = false;
    }

    private void freeSigmaImages() {
        this.sigmaSunRaw = HybridResourceUtil.freeImage(this.sigmaSunRaw);
        this.sigmaSunHistory[0] = HybridResourceUtil.freeImage(this.sigmaSunHistory[0]);
        this.sigmaSunHistory[1] = HybridResourceUtil.freeImage(this.sigmaSunHistory[1]);
        this.dummySunUnused = HybridResourceUtil.freeImage(this.dummySunUnused);
        this.dummySunInitialized = false;
        this.sigmaResourcesAllocated = false;
        this.sigmaHistoryValid = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid DirectLightParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        this.tParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tMotionDesc = new ImageDescriptor(5, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevDistDesc = new ImageDescriptor(6, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevNormDesc = new ImageDescriptor(7, "sampler2D", "prevNormalHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStatePrevDesc = new ImageDescriptor(8, "usampler2D", "resStatePrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStatsPrevDesc = new ImageDescriptor(9, "usampler2D", "resStatsPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tResStateTmpDesc = new ImageDescriptor(10, "uimage2D", "outResStateTmp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tResStatsTmpDesc = new ImageDescriptor(11, "uimage2D", "outResStatsTmp", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tVoxelOccDesc = new ImageDescriptor(12, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tStbnDesc = new ImageDescriptor(13, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tRegirCellsDesc = new StorageBufferDescriptor(14, "RegirCellsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDynLightsDesc = new StorageBufferDescriptor(15, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tVoxelMaskDesc = new ImageDescriptor(16, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tRestirTileMaskDesc = new StorageBufferDescriptor(17, "RestirActiveTileMaskBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.temporalPipeline = ComputePipeline.builder("restir_di_temporal")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/restir_di_temporal.comp")
                .addStorageBuffer(this.tParamsDesc)
                .addStorageBuffer(this.tLightsDesc)
                .addStorageBuffer(this.tLightGridDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tMotionDesc)
                .addImageDescriptor(this.tPrevDistDesc)
                .addImageDescriptor(this.tPrevNormDesc)
                .addImageDescriptor(this.tResStatePrevDesc)
                .addImageDescriptor(this.tResStatsPrevDesc)
                .addImageDescriptor(this.tResStateTmpDesc)
                .addImageDescriptor(this.tResStatsTmpDesc)
                .addImageDescriptor(this.tVoxelOccDesc)
                .addImageDescriptor(this.tStbnDesc)
                .addStorageBuffer(this.tRegirCellsDesc)
                .addStorageBuffer(this.tDynLightsDesc)
                .addImageDescriptor(this.tVoxelMaskDesc)
                .addStorageBuffer(this.tRestirTileMaskDesc)
                .build();

        this.dParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dShadowDesc = new ImageDescriptor(3, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dVoxelMaskDesc = new ImageDescriptor(5, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dResStateTmpDesc = new ImageDescriptor(6, "usampler2D", "resStateTmp", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dResStatsTmpDesc = new ImageDescriptor(7, "usampler2D", "resStatsTmp", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutDirectDesc = new ImageDescriptor(8, "image2D", "outBlockIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutResStateCurrDesc = new ImageDescriptor(9, "uimage2D", "outResStateCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutResStatsCurrDesc = new ImageDescriptor(10, "uimage2D", "outResStatsCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dOutPrevDistDesc = new ImageDescriptor(11, "image2D", "outPrevDistHistory", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dBeerShadowDesc = new ImageDescriptor(12, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSunDesc = new ImageDescriptor(13, "image2D", "outSunIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dVoxelAlbedoDesc = new ImageDescriptor(14, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dColoredShadowDesc = new ImageDescriptor(15, "sampler2D", "coloredShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dShadowFarDesc = new ImageDescriptor(16, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dDynLightsDesc = new StorageBufferDescriptor(18, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dTransmittanceDesc = new ImageDescriptor(19, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dStbnDesc = new ImageDescriptor(22, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dLightsDesc = new StorageBufferDescriptor(23, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDirectTileMaskDesc = new StorageBufferDescriptor(24, "DirectTileMaskBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dRestirTileMaskDesc = new StorageBufferDescriptor(25, "RestirActiveTileMaskBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.srParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.srDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srShadowFarDesc = new ImageDescriptor(3, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srVoxelAlbedoDesc = new ImageDescriptor(5, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srBeerShadowDesc = new ImageDescriptor(6, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srTransmittanceDesc = new ImageDescriptor(7, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srStbnDesc = new ImageDescriptor(8, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.srOutSigmaRawDesc = new ImageDescriptor(9, "image2D", "outSigmaSunRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.srOutSunUnshadowedDesc = new ImageDescriptor(10, "image2D", "outSunUnshadowed", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.sdParamsDesc = new StorageBufferDescriptor(0, "DirectLightParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sdDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdMotionDesc = new ImageDescriptor(3, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdPrevDistDesc = new ImageDescriptor(4, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdPrevNormDesc = new ImageDescriptor(5, "sampler2D", "prevNormalHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdSigmaRawDesc = new ImageDescriptor(6, "sampler2D", "sigmaSunRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdSigmaHistPrevDesc = new ImageDescriptor(7, "sampler2D", "sigmaSunHistPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sdOutSigmaHistCurrDesc = new ImageDescriptor(8, "image2D", "outSigmaSunHistCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.sdSunIrradianceDesc = new ImageDescriptor(9, "image2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        buildDirectPipeline();
        buildSigmaPipelines();
    }

    private void buildDirectPipeline() {
        this.directPipeline = HybridResourceUtil.cleanUpPipeline(this.directPipeline);
        this.directSigmaPipeline = HybridResourceUtil.cleanUpPipeline(this.directSigmaPipeline);
        boolean useRt = HybridConfig.isRtActive();
        boolean useSigma = useRt && HybridConfig.isRtConeSunActive();
        this.directPipelineRtEnabled = useRt;
        this.directPipelineSigmaEnabled = useSigma;

        if (useRt) {
            this.dTlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            this.dSectionMetaDesc = new StorageBufferDescriptor(20, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            this.dBlockAtlasDesc = new ImageDescriptor(21, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        } else {
            this.dTlasDesc = null;
            this.dSectionMetaDesc = null;
            this.dBlockAtlasDesc = null;
        }

        this.directPipeline = createDirectPipelineVariant("direct_lighting", useRt, false);
        if (useSigma) {
            this.directSigmaPipeline = createDirectPipelineVariant("direct_lighting_sigma", true, true);
        }
    }

    private ComputePipeline createDirectPipelineVariant(String name, boolean useRt, boolean sigmaSun) {
        ComputePipeline.Builder builder = ComputePipeline.builder(name)
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/direct_lighting.comp")
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dShadowDesc)
                .addImageDescriptor(this.dVoxelOccDesc)
                .addImageDescriptor(this.dVoxelMaskDesc)
                .addImageDescriptor(this.dResStateTmpDesc)
                .addImageDescriptor(this.dResStatsTmpDesc)
                .addImageDescriptor(this.dOutDirectDesc)
                .addImageDescriptor(this.dOutResStateCurrDesc)
                .addImageDescriptor(this.dOutResStatsCurrDesc)
                .addImageDescriptor(this.dOutPrevDistDesc)
                .addImageDescriptor(this.dBeerShadowDesc)
                .addImageDescriptor(this.dOutSunDesc)
                .addImageDescriptor(this.dVoxelAlbedoDesc)
                .addImageDescriptor(this.dColoredShadowDesc)
                .addImageDescriptor(this.dShadowFarDesc)
                .addStorageBuffer(this.dDynLightsDesc)
                .addImageDescriptor(this.dTransmittanceDesc)
                .addImageDescriptor(this.dStbnDesc)
                .addStorageBuffer(this.dLightsDesc)
                .addStorageBuffer(this.dDirectTileMaskDesc)
                .addStorageBuffer(this.dRestirTileMaskDesc);
        if (useRt) {
            builder.addAccelerationStructure(this.dTlasDesc);
            builder.addStorageBuffer(this.dSectionMetaDesc);
            builder.addImageDescriptor(this.dBlockAtlasDesc);
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "1",
                    "HYBRID_SIGMA_SUN", sigmaSun ? "1" : "0"
            ));
        } else {
            builder.setShaderDefines(Map.of(
                    "HYBRID_USE_RT", "0",
                    "HYBRID_SIGMA_SUN", "0"
            ));
        }
        return builder.build();
    }

    private void buildSigmaPipelines() {
        this.directSunRtPipeline = HybridResourceUtil.cleanUpPipeline(this.directSunRtPipeline);
        this.sigmaSunDenoisePipeline = HybridResourceUtil.cleanUpPipeline(this.sigmaSunDenoisePipeline);
        if (!HybridConfig.isRtConeSunActive()) {
            this.srTlasDesc = null;
            this.srSectionMetaDesc = null;
            this.srBlockAtlasDesc = null;
            return;
        }
        this.srTlasDesc = new AccelerationStructureDescriptor(11, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.srSectionMetaDesc = new StorageBufferDescriptor(12, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.srBlockAtlasDesc = new ImageDescriptor(13, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.directSunRtPipeline = ComputePipeline.builder("direct_sun_rt")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/direct_sun_rt.comp")
                .addStorageBuffer(this.srParamsDesc)
                .addImageDescriptor(this.srDepthDesc)
                .addImageDescriptor(this.srNormalDesc)
                .addImageDescriptor(this.srShadowFarDesc)
                .addImageDescriptor(this.srVoxelOccDesc)
                .addImageDescriptor(this.srVoxelAlbedoDesc)
                .addImageDescriptor(this.srBeerShadowDesc)
                .addImageDescriptor(this.srTransmittanceDesc)
                .addImageDescriptor(this.srStbnDesc)
                .addImageDescriptor(this.srOutSigmaRawDesc)
                .addImageDescriptor(this.srOutSunUnshadowedDesc)
                .addAccelerationStructure(this.srTlasDesc)
                .addStorageBuffer(this.srSectionMetaDesc)
                .addImageDescriptor(this.srBlockAtlasDesc)
                .setShaderDefines(Map.of("HYBRID_USE_RT", "1"))
                .build();

        this.sigmaSunDenoisePipeline = ComputePipeline.builder("sigma_sun_denoise")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/sigma_sun_denoise.comp")
                .addStorageBuffer(this.sdParamsDesc)
                .addImageDescriptor(this.sdDepthDesc)
                .addImageDescriptor(this.sdNormalDesc)
                .addImageDescriptor(this.sdMotionDesc)
                .addImageDescriptor(this.sdPrevDistDesc)
                .addImageDescriptor(this.sdPrevNormDesc)
                .addImageDescriptor(this.sdSigmaRawDesc)
                .addImageDescriptor(this.sdSigmaHistPrevDesc)
                .addImageDescriptor(this.sdOutSigmaHistCurrDesc)
                .addImageDescriptor(this.sdSunIrradianceDesc)
                .build();
    }

    public void rebuildPipelinesForRt() {
        boolean wantRt = HybridConfig.isRtActive();
        boolean wantSigma = HybridConfig.isRtConeSunActive();
        if (this.directPipelineRtEnabled != wantRt || this.directPipelineSigmaEnabled != (wantRt && wantSigma)) {
            buildDirectPipeline();
        }
        if (wantSigma != this.sigmaResourcesAllocated) {
            if (wantSigma) {
                createSigmaImages();
            } else {
                freeSigmaImages();
            }
            buildSigmaPipelines();
        } else if (wantSigma && (this.directSunRtPipeline == null || this.sigmaSunDenoisePipeline == null)) {
            buildSigmaPipelines();
        }
    }

    public boolean isSigmaSunActive() {
        return HybridConfig.isRtConeSunActive()
                && this.sigmaResourcesAllocated
                && this.directSunRtPipeline != null
                && this.sigmaSunDenoisePipeline != null
                && this.sigmaSunRaw != null;
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeImages();
        this.width = w;
        this.height = h;
        createImages();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        this.hasPrevHistory = false;
        this.sigmaHistoryValid = false;
        this.prevLightLayoutGen = Long.MIN_VALUE;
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

    /**
     * Rasterizes all opaque entity/block-entity OBBs into a conservative 64-bit ({@code 8x8})
     * near-CSM shadow-space occupancy bitmask so {@code direct_lighting.comp} skips empty-corridor
     * {@code rtIsEntityOccluded} TLAS rays with zero visual change.
     */
    public void updateEntityShadowMask(EntityPartProxyCollector collector, ShadowMap shadowMap) {
        if (collector == null || shadowMap == null || shadowMap.getShadowVPMatrix() == null) {
            this.entityShadowMaskLo = -1;
            this.entityShadowMaskHi = -1;
            return;
        }
        int count = collector.getObbCount();
        if (count <= 0) {
            this.entityShadowMaskLo = 0;
            this.entityShadowMaskHi = 0;
            return;
        }
        Matrix4f vp = shadowMap.getShadowVPMatrix();
        float m00 = vp.m00(), m10 = vp.m10(), m20 = vp.m20(), m30 = vp.m30();
        float m01 = vp.m01(), m11 = vp.m11(), m21 = vp.m21(), m31 = vp.m31();
        float[] mats = collector.getObbMatrices();
        long mask = 0L;
        for (int i = 0; i < count; i++) {
            if (collector.isObbTranslucent(i)) {
                continue;
            }
            int off = i * 12;
            mask |= rasterizeShadowObbBits(
                    m00, m10, m20, m30,
                    m01, m11, m21, m31,
                    mats[off], mats[off + 1], mats[off + 2], mats[off + 3],
                    mats[off + 4], mats[off + 5], mats[off + 6], mats[off + 7],
                    mats[off + 8], mats[off + 9], mats[off + 10], mats[off + 11]
            );
            if (mask == -1L) {
                break;
            }
        }
        this.entityShadowMaskLo = (int) mask;
        this.entityShadowMaskHi = (int) (mask >>> 32);
    }

    static long rasterizeShadowObbBits(
            float m00, float m10, float m20, float m30,
            float m01, float m11, float m21, float m31,
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23
    ) {
        float cx = 0.5f * (r00 + r01 + r02) + r03;
        float cy = 0.5f * (r10 + r11 + r12) + r13;
        float cz = 0.5f * (r20 + r21 + r22) + r23;
        float ndcX = m00 * cx + m10 * cy + m20 * cz + m30;
        float ndcY = m01 * cx + m11 * cy + m21 * cz + m31;

        float ex = 0.5f * (Math.abs(m00 * r00 + m10 * r10 + m20 * r20)
                + Math.abs(m00 * r01 + m10 * r11 + m20 * r21)
                + Math.abs(m00 * r02 + m10 * r12 + m20 * r22)) + ENTITY_SHADOW_NDC_PAD;
        float ey = 0.5f * (Math.abs(m01 * r00 + m11 * r10 + m21 * r20)
                + Math.abs(m01 * r01 + m11 * r11 + m21 * r21)
                + Math.abs(m01 * r02 + m11 * r12 + m21 * r22)) + ENTITY_SHADOW_NDC_PAD;

        if (!Float.isFinite(ndcX) || !Float.isFinite(ndcY) || !Float.isFinite(ex) || !Float.isFinite(ey)) {
            return -1L;
        }
        float uMin = (ndcX - ex) * 0.5f + 0.5f;
        float uMax = (ndcX + ex) * 0.5f + 0.5f;
        float vMin = 0.5f - (ndcY + ey) * 0.5f;
        float vMax = 0.5f - (ndcY - ey) * 0.5f;
        if (uMax < 0.0f || uMin >= 1.0f || vMax < 0.0f || vMin >= 1.0f) {
            return 0L;
        }
        int cx0 = Math.clamp((int) Math.floor(uMin * 8.0f), 0, 7);
        int cx1 = Math.clamp((int) Math.floor(uMax * 8.0f), 0, 7);
        int cy0 = Math.clamp((int) Math.floor(vMin * 8.0f), 0, 7);
        int cy1 = Math.clamp((int) Math.floor(vMax * 8.0f), 0, 7);
        int rowMask = ((1 << (cx1 - cx0 + 1)) - 1) << cx0;
        long bits = 0L;
        for (int cyIdx = cy0; cyIdx <= cy1; cyIdx++) {
            bits |= ((long) (rowMask & 0xFF)) << (cyIdx * 8);
        }
        return bits;
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        return prepareParams(frameIndex, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, this.identityMat, cameraDelta, camX, camY, camZ, jitterDeltaX, jitterDeltaY, 0);
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY
    ) {
        return prepareParams(frameIndex, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, currJitteredVP, cameraDelta, camX, camY, camZ, jitterDeltaX, jitterDeltaY, 0);
    }

    public boolean prepareParams(
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY,
            int activeDynLightCount
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockIrradiance == null || this.sunIrradiance == null
                || paramsBuf == null
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, currJitteredVP != null ? currJitteredVP : this.identityMat,
                cameraDelta, camX, camY, camZ, jitterDeltaX, jitterDeltaY, activeDynLightCount);
        return true;
    }

    public void dispatchTemporal(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            VulkanImage stbn3D,
            StorageBuffer dynLightsBuf
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        int prevPing = 1 - this.currPing;
        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 8);

        StorageBuffer regirBuf = lightGrid.getRegirCellsBuffer();
        this.tParamsDesc.setBuffer(paramsBuf);
        this.tLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.tLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
        this.tDepthDesc.setImage(gbuffer.getDepth());
        this.tNormalDesc.setImage(gbuffer.getNormalMat());
        this.tMotionDesc.setImage(gbuffer.getMotion());
        this.tPrevDistDesc.setImage(this.distHistory[prevPing]);
        this.tPrevNormDesc.setImage(gbuffer.getPrevNormalMat());
        this.tResStatePrevDesc.setImage(this.resState[0]);
        this.tResStatsPrevDesc.setImage(this.resStats[0]);
        this.tResStateTmpDesc.setImage(this.resState[1]);
        this.tResStatsTmpDesc.setImage(this.resStats[1]);
        this.tVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.tVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.tStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
        this.tRegirCellsDesc.setBuffer(regirBuf != null ? regirBuf : SharedDummyResources.getZeroBuffer());
        this.tDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.tRestirTileMaskDesc.setBuffer(this.restirActiveTileMask != null ? this.restirActiveTileMask : SharedDummyResources.getZeroBuffer());

        this.temporalPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    /**
     * Dispatches 1-SPP physical 0.2666 deg Cone-RT sun ({@code direct_sun_rt.comp}) in the
     * WinA -> WinB split-barrier overlap slot. Writes {@code sigmaSunRaw} ({@code RG16F}) and
     * unshadowed glass-tinted radiance into {@code sunIrradiance} ({@code R11G11B10F}).
     */
    public void dispatchDirectSunRt(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            VulkanImage beerShadowMap,
            VulkanImage transmittanceLUT,
            VulkanImage stbn3D
    ) {
        if (!isSigmaSunActive() || cmd == null || gbuffer == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 4);

        this.srParamsDesc.setBuffer(paramsBuf);
        this.srDepthDesc.setImage(gbuffer.getDepth());
        this.srNormalDesc.setImage(gbuffer.getNormalMat());
        this.srShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        this.srVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.srVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.srBeerShadowDesc.setImage(beerShadowMap != null ? beerShadowMap : SharedDummyResources.getWhite2D());
        this.srTransmittanceDesc.setImage(transmittanceLUT != null ? transmittanceLUT : SharedDummyResources.getWhite2D());
        this.srStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
        this.srOutSigmaRawDesc.setImage(this.sigmaSunRaw);
        this.srOutSunUnshadowedDesc.setImage(this.sunIrradiance);

        long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
        long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
        this.srTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
        this.srSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        this.srBlockAtlasDesc.setImage(resolveBlockAtlas());

        this.directSunRtPipeline.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    public void dispatchDirectLighting(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage transmittanceLUT,
            VulkanImage stbn3D
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        boolean sigmaActive = isSigmaSunActive() && rtManager != null && rtManager.isActive();
        if (sigmaActive && this.dummySunUnused != null && !this.dummySunInitialized) {
            try (MemoryStack stack = stackPush()) {
                this.dummySunUnused.transitionTo(
                        stack, cmd,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                );
            }
            this.dummySunInitialized = true;
        }

        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 4);

        this.dParamsDesc.setBuffer(paramsBuf);
        this.dDepthDesc.setImage(gbuffer.getDepth());
        this.dNormalDesc.setImage(gbuffer.getNormalMat());
        this.dShadowDesc.setImage(shadowMap.getDepthImage());
        this.dVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.dVoxelMaskDesc.setImage(voxelWorld.getVoxelSupermask());
        this.dResStateTmpDesc.setImage(this.resState[1]);
        this.dResStatsTmpDesc.setImage(this.resStats[1]);
        this.dOutDirectDesc.setImage(this.blockIrradiance);
        this.dOutResStateCurrDesc.setImage(this.resState[0]);
        this.dOutResStatsCurrDesc.setImage(this.resStats[0]);
        this.dOutPrevDistDesc.setImage(this.distHistory[this.currPing]);
        this.dBeerShadowDesc.setImage(beerShadowMap != null ? beerShadowMap : SharedDummyResources.getWhite2D());
        // Bind 1x1 dummySunUnused when SIGMA Cone-RT sun owns sunIrradiance in the overlap slot (zero aliasing!)
        this.dOutSunDesc.setImage((sigmaActive && this.dummySunUnused != null) ? this.dummySunUnused : this.sunIrradiance);
        this.dVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
        this.dColoredShadowDesc.setImage(shadowMap.getColoredShadowImage());
        this.dShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        this.dDynLightsDesc.setBuffer(dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer());
        this.dTransmittanceDesc.setImage(transmittanceLUT != null ? transmittanceLUT : SharedDummyResources.getWhite2D());
        this.dStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
        this.dLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
        this.dDirectTileMaskDesc.setBuffer(this.directTileMask != null ? this.directTileMask : SharedDummyResources.getZeroBuffer());
        this.dRestirTileMaskDesc.setBuffer(this.restirActiveTileMask != null ? this.restirActiveTileMask : SharedDummyResources.getZeroBuffer());
        if (this.dTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            this.dTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }
        if (this.dSectionMetaDesc != null) {
            StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
            this.dSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
        }
        if (this.dBlockAtlasDesc != null) {
            this.dBlockAtlasDesc.setImage(resolveBlockAtlas());
        }

        ComputePipeline activePipe = (sigmaActive && this.directSigmaPipeline != null)
                ? this.directSigmaPipeline
                : this.directPipeline;
        activePipe.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    /**
     * Stage-10 Contact-Hardening SIGMA 1-Channel Sun Shadow Denoiser ({@code sigma_sun_denoise.comp}).
     * MUST be called strictly AFTER the Post-WinB barrier so {@code direct_sun_rt.comp} has completed.
     * Transitions {@code sunIrradiance} and {@code sigmaSunHistory[curr]} to
     * {@code SHADER_READ_ONLY_OPTIMAL} immediately after dispatch.
     */
    public void dispatchSigmaSunDenoise(VkCommandBuffer cmd, int frameIndex, MrtGbuffer gbuffer) {
        if (!isSigmaSunActive() || cmd == null || gbuffer == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }
        int prevSigma = 1 - this.sigmaPing;
        int currSigma = this.sigmaPing;
        int gx = HybridResourceUtil.divUp(this.width, 8);
        int gy = HybridResourceUtil.divUp(this.height, 8);

        this.sdParamsDesc.setBuffer(paramsBuf);
        this.sdDepthDesc.setImage(gbuffer.getDepth());
        this.sdNormalDesc.setImage(gbuffer.getNormalMat());
        this.sdMotionDesc.setImage(gbuffer.getMotion());
        this.sdPrevDistDesc.setImage(this.distHistory[this.lastPrevPing]);
        this.sdPrevNormDesc.setImage(gbuffer.getPrevNormalMat());
        this.sdSigmaRawDesc.setImage(this.sigmaSunRaw);
        this.sdSigmaHistPrevDesc.setImage(this.sigmaSunHistory[prevSigma]);
        this.sdOutSigmaHistCurrDesc.setImage(this.sigmaSunHistory[currSigma]);
        this.sdSunIrradianceDesc.setImage(this.sunIrradiance);

        this.sigmaSunDenoisePipeline.dispatch(cmd, frameIndex, gx, gy, 1);

        try (MemoryStack stack = stackPush()) {
            this.postSigmaReadBatch[0] = this.sunIrradiance;
            this.postSigmaReadBatch[1] = this.sigmaSunHistory[currSigma];
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.postSigmaReadBatch);
        }

        this.sigmaPing = prevSigma;
        this.sigmaHistoryValid = true;
    }

    private static VulkanImage resolveBlockAtlas() {
        VulkanImage atlasImg = null;
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.getTextureManager() != null) {
            AbstractTexture atlasTex = mc.getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS);
            if (atlasTex != null && atlasTex.getTextureView() != null
                    && atlasTex.getTextureView().texture() instanceof VkGpuTexture gpuTex) {
                atlasImg = gpuTex.getVulkanImage();
            }
        }
        return atlasImg != null ? atlasImg : SharedDummyResources.getWhite2D();
    }

    public void commitFrame(LightGridManager lightGrid) {
        int prevPing = 1 - this.currPing;
        this.lastPrevPing = prevPing;
        this.lastCurrPing = this.currPing;
        this.prevHistoryValid = this.hasPrevHistory;
        this.currPing = prevPing;
        this.hasPrevHistory = true;
        if (lightGrid != null) {
            this.prevGridOriginBlockX = lightGrid.getGridOriginBlockX();
            this.prevGridOriginBlockY = lightGrid.getGridOriginBlockY();
            this.prevGridOriginBlockZ = lightGrid.getGridOriginBlockZ();
            this.prevLightLayoutGen = lightGrid.getLightLayoutGeneration();
        }
        this.frameCounter++;
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float jitterDeltaX, float jitterDeltaY,
            int activeDynLightCount
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        Vector3f farOff = shadowMap.getFarCamOffset();

        int curOX = lightGrid.getGridOriginBlockX();
        int curOY = lightGrid.getGridOriginBlockY();
        int curOZ = lightGrid.getGridOriginBlockZ();
        int dGridX = this.hasPrevHistory ? (curOX - this.prevGridOriginBlockX) : 0;
        int dGridY = this.hasPrevHistory ? (curOY - this.prevGridOriginBlockY) : 0;
        int dGridZ = this.hasPrevHistory ? (curOZ - this.prevGridOriginBlockZ) : 0;

        // Persistent EmissiveLightsBuf slot IDs remain valid across 16 m origin snaps and incremental
        // chunk streaming; lightLayoutGen only bumps on full pool reset / dimension change.
        boolean staticIdsValid = this.hasPrevHistory && (lightGrid.getLightLayoutGeneration() == this.prevLightLayoutGen);
        boolean regirActive = lightGrid.isRegirActive();
        boolean sigmaHistValid = this.sigmaHistoryValid && this.hasPrevHistory;
        int clampedDynLights = Math.clamp(activeDynLightCount, 0, 32);
        int restirFlags = (staticIdsValid ? RESTIR_FLAG_STATIC_IDS_VALID : 0)
                | (regirActive ? RESTIR_FLAG_REGIR_ACTIVE : 0)
                | (sigmaHistValid ? RESTIR_FLAG_SIGMA_HISTORY_VALID : 0)
                | ((clampedDynLights & 0xFF) << 8);

        CelestialState celestial = shadowMap.getCelestialState();
        float celestialAngRad = DEFAULT_SUN_ANGULAR_RADIUS_RAD;
        if (celestial != null) {
            float rawAng = celestial.isMoonActive()
                    ? celestial.getMoonAngularRadiusRad()
                    : celestial.getSunAngularRadiusRad();
            if (Float.isFinite(rawAng) && rawAng > 0.001f) {
                celestialAngRad = rawAng;
            }
        }

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: cameraDeltaAndLightCnt
                .putVec4(cameraDelta.x, cameraDelta.y, cameraDelta.z, (float) lightGrid.getActiveLightCount())
                // offset 176: voxelCamOffset (.w = jitterDeltaX)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        jitterDeltaX)
                // offset 192: lightGridCamOffset (.w = jitterDeltaY)
                .putVec4(
                        (float) (camX - curOX),
                        (float) (camY - curOY),
                        (float) (camZ - curOZ),
                        jitterDeltaY)
                // offset 208: voxelOriginMod + frameCounter
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 224: lightGridOriginCell + hasPrevHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        this.hasPrevHistory ? 1 : 0)
                // offset 240: renderSize + shadowRes + hasColoredShadow
                .putIVec4(
                        this.width,
                        this.height,
                        shadowMap.getResolution(),
                        shadowMap.hasColoredShadow() ? 1 : 0)
                // offset 256: prevLightGridOriginDelta (.w = rtMaxDist in blocks)
                .putIVec4(dGridX, dGridY, dGridZ,
                        ((rtManager != null ? rtManager.getEffectiveRtRadius() : HybridConfig.RT_RADIUS_CHUNKS) + 1) * 16)
                // offset 272: shadowVP_far
                .putMat4(shadowMap.getFarShadowVPMatrix())
                // offset 336: farShadowCamOffset (xyz = currCam - farCam, w = hasFarCascade)
                .putVec4(farOff.x, farOff.y, farOff.z, shadowMap.isFarCascadeActive() ? 1.0f : 0.0f)
                // offset 352: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                // offset 368: cloudShadowVP
                .putMat4(this.cloudShadowVP)
                // offset 432: cloudShadowBounds (originX, originZ, halfExtent, active)
                .putVec4(
                        this.cloudShadowOriginX,
                        this.cloudShadowOriginZ,
                        this.cloudShadowHalfExtent,
                        this.cloudShadowActive ? 1.0f : 0.0f)
                // offset 448: currJitteredVP (for screen-space contact shadows against gDepth)
                .putMat4(currJitteredVP)
                // offset 512: entityShadowMask (xy = 64-bit near-CSM entity mask, z = restirFlags, w = floatBits(celestialAngRad))
                .putIVec4(this.entityShadowMaskLo, this.entityShadowMaskHi, restirFlags, Float.floatToRawIntBits(celestialAngRad))
                // offset 528: glassSphere (xyz = TLAS-space center, w = radius; <0 unbounded, 0 none, >0 tight sphere)
                .putVec4(
                        (rtManager != null && rtManager.isActive()) ? TlasBuilder.getLastColoredGlassSphereCenterX() : 0.0f,
                        (rtManager != null && rtManager.isActive()) ? TlasBuilder.getLastColoredGlassSphereCenterY() : 0.0f,
                        (rtManager != null && rtManager.isActive()) ? TlasBuilder.getLastColoredGlassSphereCenterZ() : 0.0f,
                        (rtManager != null && rtManager.isActive()) ? TlasBuilder.getLastColoredGlassSphereRadius() : 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void freeImages() {
        this.blockIrradiance = HybridResourceUtil.freeImage(this.blockIrradiance);
        this.sunIrradiance = HybridResourceUtil.freeImage(this.sunIrradiance);
        this.distHistory[0] = HybridResourceUtil.freeImage(this.distHistory[0]);
        this.distHistory[1] = HybridResourceUtil.freeImage(this.distHistory[1]);
        this.resState[0] = HybridResourceUtil.freeImage(this.resState[0]);
        this.resState[1] = HybridResourceUtil.freeImage(this.resState[1]);
        this.resStats[0] = HybridResourceUtil.freeImage(this.resStats[0]);
        this.resStats[1] = HybridResourceUtil.freeImage(this.resStats[1]);
        freeSigmaImages();
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }

    /**
     * Clears {@code restirActiveTileMask} before Window A's batched pre-barrier (1 WAR barrier + 4 KiB fill).
     */
    public void recordPreWindowAFill(VkCommandBuffer cmd) {
        if (cmd == null || this.restirActiveTileMask == null) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2KHR.Buffer b = VkBufferMemoryBarrier2KHR.calloc(1, stack);
            b.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.restirActiveTileMask.getId())
                    .offset(0L)
                    .size(TILE_MASK_BYTES);
            VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pBufferMemoryBarriers(b);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }
        vkCmdFillBuffer(cmd, this.restirActiveTileMask.getId(), 0L, TILE_MASK_BYTES, 0);
    }

    /**
     * Clears {@code directTileMask} before Window B's batched barrier (1 WAR barrier + 4 KiB fill).
     */
    public void recordPreWindowBFill(VkCommandBuffer cmd) {
        if (cmd == null || this.directTileMask == null) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2KHR.Buffer b = VkBufferMemoryBarrier2KHR.calloc(1, stack);
            b.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.directTileMask.getId())
                    .offset(0L)
                    .size(TILE_MASK_BYTES);
            VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pBufferMemoryBarriers(b);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }
        vkCmdFillBuffer(cmd, this.directTileMask.getId(), 0L, TILE_MASK_BYTES, 0);
    }

    public int fillWindowAPreBarriers(VkBufferMemoryBarrier2.Buffer buf, int offset) {
        if (buf == null || this.restirActiveTileMask == null) {
            return offset;
        }
        buf.get(offset)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.restirActiveTileMask.getId())
                .offset(0L)
                .size(TILE_MASK_BYTES);
        return offset + 1;
    }

    public int fillWindowABBarriers(VkBufferMemoryBarrier2.Buffer buf, int offset) {
        if (buf == null) {
            return offset;
        }
        int cur = offset;
        if (this.restirActiveTileMask != null) {
            buf.get(cur++)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.restirActiveTileMask.getId())
                    .offset(0L)
                    .size(TILE_MASK_BYTES);
        }
        if (this.directTileMask != null) {
            buf.get(cur++)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.directTileMask.getId())
                    .offset(0L)
                    .size(TILE_MASK_BYTES);
        }
        return cur;
    }

    public int fillPostWindowBBarriers(VkBufferMemoryBarrier2.Buffer buf, int offset) {
        if (buf == null || this.directTileMask == null) {
            return offset;
        }
        buf.get(offset)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.directTileMask.getId())
                .offset(0L)
                .size(TILE_MASK_BYTES);
        return offset + 1;
    }

    public void cleanUp() {
        this.temporalPipeline = HybridResourceUtil.cleanUpPipeline(this.temporalPipeline);
        this.directPipeline = HybridResourceUtil.cleanUpPipeline(this.directPipeline);
        this.directSigmaPipeline = HybridResourceUtil.cleanUpPipeline(this.directSigmaPipeline);
        this.directSunRtPipeline = HybridResourceUtil.cleanUpPipeline(this.directSunRtPipeline);
        this.sigmaSunDenoisePipeline = HybridResourceUtil.cleanUpPipeline(this.sigmaSunDenoisePipeline);
        freeParamsBuffers();
        freeTileMaskBuffers();
        freeImages();
    }

    public StorageBuffer getRestirActiveTileMask() {
        return this.restirActiveTileMask;
    }

    public StorageBuffer getDirectTileMask() {
        return this.directTileMask;
    }

    public VulkanImage getBlockIrradiance() {
        return this.blockIrradiance;
    }

    public VulkanImage getSunIrradiance() {
        return this.sunIrradiance;
    }

    public VulkanImage getSigmaSunRaw() {
        return this.sigmaSunRaw;
    }

    public VulkanImage getSigmaSunHistPrevActive() {
        return this.sigmaSunHistory[1 - this.sigmaPing];
    }

    public VulkanImage getSigmaSunHistCurrActive() {
        return this.sigmaSunHistory[this.sigmaPing];
    }

    public VulkanImage getPrevDistHistory() {
        return this.distHistory[this.lastPrevPing];
    }

    public VulkanImage getCurrDistHistory() {
        return this.distHistory[this.lastCurrPing];
    }

    public VulkanImage getResStateCurr() {
        return this.resState[0];
    }

    public VulkanImage getResStatsCurr() {
        return this.resStats[0];
    }

    public VulkanImage getPrevDistHistoryActive() {
        return this.distHistory[1 - this.currPing];
    }

    public VulkanImage getCurrDistHistoryActive() {
        return this.distHistory[this.currPing];
    }

    public VulkanImage getResStateHist() {
        return this.resState[0];
    }

    public VulkanImage getResStatsHist() {
        return this.resStats[0];
    }

    public VulkanImage getResStateTemp() {
        return this.resState[1];
    }

    public VulkanImage getResStatsTemp() {
        return this.resStats[1];
    }

    /** True once at least two frames have rendered without resize so prevDist/prevNormal hold frame N-1. */
    public boolean hasPrevFrameHistory() {
        return this.prevHistoryValid;
    }
}
