package net.vulkanmod.vulkan.hybrid.rt;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.DirectLightManager;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.GiManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.LabPbrAtlasLoader;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.hybrid.SharedDummyResources;
import net.vulkanmod.vulkan.hybrid.SvgfDenoiserManager;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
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
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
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
 * Architecture B half-resolution hybrid specular reflection pipeline:
 * <ul>
 *     <li>{@code hiz_build_p1.comp} / {@code hiz_build_p2.comp}: 7-mip min-depth Hi-Z pyramid (mips 0..3 / 4..6)</li>
 *     <li>{@code spec_tile_classify.comp}: active 8x8 tile list &amp; indirect dispatch args</li>
 *     <li>{@code rt_specular_half.comp}: Hi-Z SSR with hardware-RT or voxel DDA fallback</li>
 *     <li>{@code specular_denoise.comp}: temporally accumulates &amp; filters {@code specularRawHalf} with variance moments</li>
 * </ul>
 * Always maintains a 1x1 zeroed {@code dummyZero} fallback image in {@code SHADER_READ_ONLY_OPTIMAL}
 * so downstream {@code volumetric_composite.comp} keeps a fixed descriptor layout when disabled.
 */
public final class RtSpecularManager {

    // 3 mat4 (192) + 7 vec4 (112) + 4 ivec4 (64) + 1 vec4 (16) + 1 ivec4 (16) = 400 bytes (lockstep with HYBRID_SPECULAR_PARAMS_FIELDS)
    public static final int PARAMS_BYTES = 400;
    public static final int WINDOW_A_PRE_BARRIER_COUNT = 4;
    private static final int HIZ_MIP_COUNT = 7;
    /** Exact std430 stride of {@code SpecMissRay} (6 uint32 words = 24 bytes/ray). */
    private static final long MISS_RAY_STRIDE_BYTES = 24L;

    private int renderWidth;
    private int renderHeight;
    private int halfWidth;
    private int halfHeight;
    private int hizWidth;
    private int hizHeight;
    private int tileCountX;
    private int tileCountY;
    private int tileCount;

    private VulkanImage hizDepth;
    private VulkanImage specularRawHalf;
    private VulkanImage specularRoughHalf;
    private final VulkanImage[] specularHistory = new VulkanImage[2];
    private final VulkanImage[] specularMoments = new VulkanImage[2];
    private VulkanImage specularFiltered;
    private StorageBuffer specTileList;
    private StorageBuffer specTileFlags;
    private StorageBuffer specIndirectArgs;
    private StorageBuffer specMissRayQueue;
    private StorageBuffer specMissIndirectArgs;
    private boolean indirectArgsInitialized = false;
    private boolean missIndirectArgsInitialized = false;
    private boolean pendingFlagsClear = true;
    private boolean flagsClearedThisFrame = false;

    private boolean pendingHistoryClear = true;
    private boolean preparedThisFrame = false;
    private boolean validHistoryThisFrame = false;
    private boolean skipUnderwaterThisFrame = false;
    private int pendingWritePing = 0;

    private VulkanImage prevHdrColor;
    private boolean prevHdrValid = false;
    private VulkanImage puddleLut;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline hizP1Pipeline;
    private StorageBufferDescriptor h1ParamsDesc;
    private ImageDescriptor h1DepthDesc;
    private ImageDescriptor h1OutMip0Desc;
    private ImageDescriptor h1OutMip1Desc;
    private ImageDescriptor h1OutMip2Desc;
    private ImageDescriptor h1OutMip3Desc;

    private ComputePipeline hizP2Pipeline;
    private StorageBufferDescriptor h2ParamsDesc;
    private ImageDescriptor h2InMip3Desc;
    private ImageDescriptor h2OutMip4Desc;
    private ImageDescriptor h2OutMip5Desc;
    private ImageDescriptor h2OutMip6Desc;

    private ComputePipeline tileClassifyPipeline;
    private StorageBufferDescriptor tcParamsDesc;
    private ImageDescriptor tcDepthDesc;
    private ImageDescriptor tcNormalDesc;
    private ImageDescriptor tcAlbedoDesc;
    private ImageDescriptor tcVoxelOccDesc;
    private StorageBufferDescriptor tcTileListDesc;
    private StorageBufferDescriptor tcTileFlagsDesc;
    private StorageBufferDescriptor tcIndirectArgsDesc;
    private ImageDescriptor tcPuddleLutDesc;

    // Semi-Wavefront Pass 1: spec_ssr_half.comp (Hi-Z SSR + subgroupBallot miss compaction)
    private ComputePipeline ssrPipeline;
    private StorageBufferDescriptor sParamsDesc;
    private StorageBufferDescriptor sLightsDesc;
    private StorageBufferDescriptor sLightGridDesc;
    private ImageDescriptor sDepthDesc;
    private ImageDescriptor sNormalDesc;
    private ImageDescriptor sAlbedoDesc;
    private ImageDescriptor sEmissiveDesc;
    private ImageDescriptor sSunIrrDesc;
    private ImageDescriptor sDenoisedDirectDesc;
    private ImageDescriptor sDenoisedGiHalfDesc;
    private ImageDescriptor sHizDepthDesc;
    private ImageDescriptor sVoxelOccDesc;
    private ImageDescriptor sStbnDesc;
    private StorageBufferDescriptor sTileListDesc;
    private ImageDescriptor sPuddleLutDesc;
    private ImageDescriptor sOutSpecRawDesc;
    private StorageBufferDescriptor sMissQueueDesc;
    private StorageBufferDescriptor sMissIndirectArgsDesc;
    private ImageDescriptor sSkyCloudEnvDesc;
    private ImageDescriptor sOutSpecRoughDesc;

    // Semi-Wavefront Pass 2: spec_rt_trace_shade.comp (indirect RT/DDA + prevHdrColor 2-bounce + SHaRC)
    private ComputePipeline missTracePipeline;
    private StorageBufferDescriptor tParamsDesc;
    private StorageBufferDescriptor tLightsDesc;
    private StorageBufferDescriptor tLightGridDesc;
    private ImageDescriptor tDepthDesc;
    private ImageDescriptor tNormalDesc;
    private ImageDescriptor tPrevNormalDesc;
    private ImageDescriptor tPrevDistDesc;
    private ImageDescriptor tPrevHdrDesc;
    private ImageDescriptor tSkyCloudEnvDesc;
    private ImageDescriptor tVoxelOccDesc;
    private ImageDescriptor tVoxelAlbedoDesc;
    private ImageDescriptor tIrcDesc;
    private ImageDescriptor tOutSpecRawDesc;
    private ImageDescriptor tVoxelSupermaskDesc;
    private StorageBufferDescriptor tMissQueueDesc;
    private StorageBufferDescriptor tMissIndirectArgsDesc;
    private AccelerationStructureDescriptor tTlasDesc;
    private StorageBufferDescriptor tSectionMetaDesc;
    private ImageDescriptor tBlockAtlasDesc;
    private ImageDescriptor tMaterialAtlasDesc;
    private StorageBufferDescriptor tSharcKeysDesc;
    private StorageBufferDescriptor tSharcResolvedDesc;
    private ImageDescriptor tBeerShadowDesc;
    private StorageBufferDescriptor tAtmoParamsDesc;
    private StorageBufferDescriptor tDynLightsDesc;
    private ImageDescriptor tStbnDesc;

    private ComputePipeline denoisePipelineP0;
    private ComputePipeline denoisePipelineP1;
    private ComputePipeline denoisePipelineP2;
    private StorageBufferDescriptor dParamsDesc;
    private ImageDescriptor dDepthDesc;
    private ImageDescriptor dNormalDesc;
    private ImageDescriptor dPrevNormalDesc;
    private ImageDescriptor dMotionDesc;
    private ImageDescriptor dInSpecRawDesc;
    private ImageDescriptor dInSpecHistDesc;
    private ImageDescriptor dOutSpecHistDesc;
    private ImageDescriptor dInSpecMomentsDesc;
    private ImageDescriptor dOutSpecMomentsDesc;
    private StorageBufferDescriptor dTileFlagsDesc;
    private ImageDescriptor dPrevDistDesc;
    private StorageBufferDescriptor dTileListDesc;
    private ImageDescriptor dInSpecRoughDesc;

    private final VulkanImage[] denoiseReadBatch = new VulkanImage[4];
    private final VulkanImage[] denoiseWriteBatch = new VulkanImage[2];
    private final VulkanImage[] spatialReadBatch = new VulkanImage[2];
    private final VulkanImage[] spatialWriteBatch = new VulkanImage[1];
    private final VulkanImage[] spatial2ReadBatch = new VulkanImage[1];
    private final VulkanImage[] spatial2WriteBatch = new VulkanImage[1];
    private final VulkanImage[] finalReadBatch = new VulkanImage[1];
    private final VulkanImage[] clearReadBatch = new VulkanImage[5];

    private boolean pipelinesActive = false;
    private boolean pipelinesUseRt = false;
    private boolean pipelinesPosFetch = false;
    private boolean pipelinesInt64Atomics = false;
    private int histPing = 0;
    private int lastOutputPing = 0;
    private boolean hasHistory = false;
    private int prevDimMode = EnvironmentState.DIM_OVERWORLD;
    private int frameCounter = 0;

    public void init(int renderW, int renderH, int framesNum) {
        updateDimensions(renderW, renderH);

        createHalfTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid SpecularParams", PARAMS_BYTES, framesNum);
        initDescriptors();

        if (HybridConfig.isSpecularPassActive()) {
            buildPipelines();
        }
    }

    private void updateDimensions(int renderW, int renderH) {
        this.renderWidth = Math.max(1, renderW);
        this.renderHeight = Math.max(1, renderH);
        this.halfWidth = Math.max(1, this.renderWidth / 2);
        this.halfHeight = Math.max(1, this.renderHeight / 2);
        this.hizWidth = HybridResourceUtil.divUp(this.halfWidth, 64) * 64;
        this.hizHeight = HybridResourceUtil.divUp(this.halfHeight, 64) * 64;
        this.tileCountX = HybridResourceUtil.divUp(this.halfWidth, 8);
        this.tileCountY = HybridResourceUtil.divUp(this.halfHeight, 8);
        this.tileCount = this.tileCountX * this.tileCountY;
    }

    private void createHalfTargets() {
        this.hizDepth = VulkanImage.builder(this.hizWidth, this.hizHeight)
                .setName("Hybrid SpecHiZDepth")
                .setFormat(VK_FORMAT_R32_SFLOAT)
                .setMipLevels(HIZ_MIP_COUNT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        this.specularRawHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid SpecRawHalf", this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
        this.specularRoughHalf = HybridResourceUtil.createComputeTarget2D(
                "Hybrid SpecRoughHalf", this.halfWidth, this.halfHeight, VK_FORMAT_R8_UNORM, false, true);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = createClearableTarget(
                    "Hybrid SpecHistory_" + i, this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false);
            // ReBLUR dual-history specular moments: vec4(fastLuma, sigma, histLen, filteredHitT) (8 B/px = 0 new VRAM)
            this.specularMoments[i] = createClearableTarget(
                    "Hybrid SpecMoments_" + i, this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        }
        this.specularFiltered = createClearableTarget(
                "Hybrid SpecFiltered", this.halfWidth, this.halfHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        long tileFlagBytes = (long) Math.max(1, this.tileCount) * Integer.BYTES;
        // 2x tileCount: [0..tileCount) = active trace tiles, [tileCount..2*tileCount) = curr|prev denoise tiles
        this.specTileList = new StorageBuffer("Hybrid SpecTileList", tileFlagBytes * 2L, MemoryTypes.GPU_MEM);
        this.specTileFlags = new StorageBuffer(
                "Hybrid SpecTileFlags", tileFlagBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
        // 32B: offset 0 = trace indirect args (16B), offset 16 = denoise indirect args (16B)
        this.specIndirectArgs = new StorageBuffer(
                "Hybrid SpecIndirectArgs", 32L,
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM);
        long missQueueBytes = (long) Math.max(1, this.halfWidth * this.halfHeight) * MISS_RAY_STRIDE_BYTES;
        this.specMissRayQueue = new StorageBuffer(
                "Hybrid SpecMissRayQueue", missQueueBytes, MemoryTypes.GPU_MEM);
        this.specMissIndirectArgs = new StorageBuffer(
                "Hybrid SpecMissIndirectArgs", 16L,
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM);
        this.indirectArgsInitialized = false;
        this.missIndirectArgsInitialized = false;
        this.pendingFlagsClear = true;
        this.flagsClearedThisFrame = false;

        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.pendingHistoryClear = true;
        this.preparedThisFrame = false;
        this.skipUnderwaterThisFrame = false;
    }

    private static VulkanImage createClearableTarget(String name, int width, int height, int format, boolean linear) {
        return VulkanImage.builder(Math.max(1, width), Math.max(1, height))
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(linear)
                .setClamp(true)
                .createVulkanImage();
    }

    private static ImageDescriptor createStorageMipDescriptor(int binding, String name, int mipLevel) {
        ImageDescriptor desc = new ImageDescriptor(binding, "image2D", name, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        desc.setMipLevel(mipLevel);
        return desc;
    }

    private void initDescriptors() {
        this.h1ParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.h1DepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.h1OutMip0Desc = createStorageMipDescriptor(2, "outMip0", 0);
        this.h1OutMip1Desc = createStorageMipDescriptor(3, "outMip1", 1);
        this.h1OutMip2Desc = createStorageMipDescriptor(4, "outMip2", 2);
        this.h1OutMip3Desc = createStorageMipDescriptor(5, "outMip3", 3);

        this.h2ParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.h2InMip3Desc = createStorageMipDescriptor(1, "inMip3", 3);
        this.h2OutMip4Desc = createStorageMipDescriptor(2, "outMip4", 4);
        this.h2OutMip5Desc = createStorageMipDescriptor(3, "outMip5", 5);
        this.h2OutMip6Desc = createStorageMipDescriptor(4, "outMip6", 6);

        this.tcParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcAlbedoDesc = new ImageDescriptor(3, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tcTileListDesc = new StorageBufferDescriptor(5, "SpecTileListBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcTileFlagsDesc = new StorageBufferDescriptor(6, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcIndirectArgsDesc = new StorageBufferDescriptor(7, "SpecIndirectArgsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tcPuddleLutDesc = new ImageDescriptor(8, "sampler2D", "puddleLut", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.sParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sAlbedoDesc = new ImageDescriptor(5, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sEmissiveDesc = new ImageDescriptor(6, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sSunIrrDesc = new ImageDescriptor(7, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sDenoisedDirectDesc = new ImageDescriptor(8, "sampler2D", "denoisedDirect", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sDenoisedGiHalfDesc = new ImageDescriptor(9, "sampler2D", "denoisedGiHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sHizDepthDesc = new ImageDescriptor(10, "sampler2D", "hizDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sVoxelOccDesc = new ImageDescriptor(11, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sStbnDesc = new ImageDescriptor(12, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sTileListDesc = new StorageBufferDescriptor(13, "SpecTileListBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sPuddleLutDesc = new ImageDescriptor(14, "sampler2D", "puddleLut", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sOutSpecRawDesc = new ImageDescriptor(15, "image2D", "outSpecRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.sMissQueueDesc = new StorageBufferDescriptor(16, "SpecMissRayQueueBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sMissIndirectArgsDesc = new StorageBufferDescriptor(17, "SpecMissIndirectArgsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.sSkyCloudEnvDesc = new ImageDescriptor(18, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.sOutSpecRoughDesc = new ImageDescriptor(19, "image2D", "outSpecRough", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.tParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tLightGridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tNormalDesc = new ImageDescriptor(4, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevNormalDesc = new ImageDescriptor(5, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevDistDesc = new ImageDescriptor(6, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tPrevHdrDesc = new ImageDescriptor(7, "sampler2D", "prevHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSkyCloudEnvDesc = new ImageDescriptor(8, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelOccDesc = new ImageDescriptor(9, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tVoxelAlbedoDesc = new ImageDescriptor(10, "sampler3D", "voxelAlbedoEmit", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tIrcDesc = new ImageDescriptor(11, "sampler3D", "inIrc", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tOutSpecRawDesc = new ImageDescriptor(12, "image2D", "outSpecRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.tVoxelSupermaskDesc = new ImageDescriptor(13, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tMissQueueDesc = new StorageBufferDescriptor(14, "SpecMissRayQueueBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tMissIndirectArgsDesc = new StorageBufferDescriptor(15, "SpecMissIndirectArgsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tBeerShadowDesc = new ImageDescriptor(16, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tTlasDesc = new AccelerationStructureDescriptor(17, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSectionMetaDesc = new StorageBufferDescriptor(18, "RtSectionMetaBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tBlockAtlasDesc = new ImageDescriptor(19, "sampler2D", "blockAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tSharcKeysDesc = new StorageBufferDescriptor(20, "SharcKeysBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tSharcResolvedDesc = new StorageBufferDescriptor(21, "SharcResolvedBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tMaterialAtlasDesc = new ImageDescriptor(22, "sampler2D", "uMaterialAtlas", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.tAtmoParamsDesc = new StorageBufferDescriptor(23, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tDynLightsDesc = new StorageBufferDescriptor(24, "DynamicLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.tStbnDesc = new ImageDescriptor(25, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.dParamsDesc = new StorageBufferDescriptor(0, "SpecularParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dDepthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dPrevNormalDesc = new ImageDescriptor(3, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dMotionDesc = new ImageDescriptor(4, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecRawDesc = new ImageDescriptor(5, "sampler2D", "inSpecRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dInSpecHistDesc = new ImageDescriptor(6, "sampler2D", "inSpecHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSpecHistDesc = new ImageDescriptor(7, "image2D", "outSpecHistory", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dInSpecMomentsDesc = new ImageDescriptor(8, "sampler2D", "inSpecMoments", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dOutSpecMomentsDesc = new ImageDescriptor(9, "image2D", "outSpecMoments", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.dTileFlagsDesc = new StorageBufferDescriptor(10, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dPrevDistDesc = new ImageDescriptor(11, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.dTileListDesc = new StorageBufferDescriptor(12, "SpecTileListBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.dInSpecRoughDesc = new ImageDescriptor(13, "sampler2D", "inSpecRough", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }

    private void buildPipelines() {
        cleanUpAllPipelines();

        boolean useRt = HybridConfig.isRtSpecularActive();
        boolean usePosFetch = useRt && HybridConfig.useRtPositionFetch();
        boolean useInt64Atomics = useRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        this.pipelinesActive = true;
        this.pipelinesUseRt = useRt;
        this.pipelinesPosFetch = usePosFetch;
        this.pipelinesInt64Atomics = useInt64Atomics;

        this.hizP1Pipeline = ComputePipeline.builder("hiz_build_p1")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/hiz_build_p1.comp")
                .addStorageBuffer(this.h1ParamsDesc)
                .addImageDescriptor(this.h1DepthDesc)
                .addImageDescriptor(this.h1OutMip0Desc)
                .addImageDescriptor(this.h1OutMip1Desc)
                .addImageDescriptor(this.h1OutMip2Desc)
                .addImageDescriptor(this.h1OutMip3Desc)
                .build();

        this.hizP2Pipeline = ComputePipeline.builder("hiz_build_p2")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/hiz_build_p2.comp")
                .addStorageBuffer(this.h2ParamsDesc)
                .addImageDescriptor(this.h2InMip3Desc)
                .addImageDescriptor(this.h2OutMip4Desc)
                .addImageDescriptor(this.h2OutMip5Desc)
                .addImageDescriptor(this.h2OutMip6Desc)
                .build();

        this.tileClassifyPipeline = ComputePipeline.builder("spec_tile_classify")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/spec_tile_classify.comp")
                .addStorageBuffer(this.tcParamsDesc)
                .addImageDescriptor(this.tcDepthDesc)
                .addImageDescriptor(this.tcNormalDesc)
                .addImageDescriptor(this.tcAlbedoDesc)
                .addImageDescriptor(this.tcVoxelOccDesc)
                .addStorageBuffer(this.tcTileListDesc)
                .addStorageBuffer(this.tcTileFlagsDesc)
                .addStorageBuffer(this.tcIndirectArgsDesc)
                .addImageDescriptor(this.tcPuddleLutDesc)
                .build();

        this.ssrPipeline = ComputePipeline.builder("spec_ssr_half")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/spec_ssr_half.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.sParamsDesc)
                .addStorageBuffer(this.sLightsDesc)
                .addStorageBuffer(this.sLightGridDesc)
                .addImageDescriptor(this.sDepthDesc)
                .addImageDescriptor(this.sNormalDesc)
                .addImageDescriptor(this.sAlbedoDesc)
                .addImageDescriptor(this.sEmissiveDesc)
                .addImageDescriptor(this.sSunIrrDesc)
                .addImageDescriptor(this.sDenoisedDirectDesc)
                .addImageDescriptor(this.sDenoisedGiHalfDesc)
                .addImageDescriptor(this.sHizDepthDesc)
                .addImageDescriptor(this.sVoxelOccDesc)
                .addImageDescriptor(this.sStbnDesc)
                .addStorageBuffer(this.sTileListDesc)
                .addImageDescriptor(this.sPuddleLutDesc)
                .addImageDescriptor(this.sOutSpecRawDesc)
                .addStorageBuffer(this.sMissQueueDesc)
                .addStorageBuffer(this.sMissIndirectArgsDesc)
                .addImageDescriptor(this.sSkyCloudEnvDesc)
                .addImageDescriptor(this.sOutSpecRoughDesc)
                .build();

        ComputePipeline.Builder missTraceBuilder = ComputePipeline.builder("spec_rt_trace_shade")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/spec_rt_trace_shade.comp")
                .setPushConstantSize(16)
                .setShaderDefines(useRt
                        ? Map.of(
                                "HYBRID_USE_RT", "1",
                                "HYBRID_RT_POSITION_FETCH", usePosFetch ? "1" : "0",
                                "HYBRID_SHARC_INT64_ATOMICS", useInt64Atomics ? "1" : "0")
                        : Map.of("HYBRID_USE_RT", "0", "HYBRID_SHARC_INT64_ATOMICS", "0"))
                .addStorageBuffer(this.tParamsDesc)
                .addStorageBuffer(this.tLightsDesc)
                .addStorageBuffer(this.tLightGridDesc)
                .addImageDescriptor(this.tDepthDesc)
                .addImageDescriptor(this.tNormalDesc)
                .addImageDescriptor(this.tPrevNormalDesc)
                .addImageDescriptor(this.tPrevDistDesc)
                .addImageDescriptor(this.tPrevHdrDesc)
                .addImageDescriptor(this.tSkyCloudEnvDesc)
                .addImageDescriptor(this.tVoxelOccDesc)
                .addImageDescriptor(this.tVoxelAlbedoDesc)
                .addImageDescriptor(this.tIrcDesc)
                .addImageDescriptor(this.tOutSpecRawDesc)
                .addImageDescriptor(this.tVoxelSupermaskDesc)
                .addStorageBuffer(this.tMissQueueDesc)
                .addStorageBuffer(this.tMissIndirectArgsDesc)
                .addImageDescriptor(this.tBeerShadowDesc)
                .addStorageBuffer(this.tAtmoParamsDesc)
                .addStorageBuffer(this.tDynLightsDesc)
                .addImageDescriptor(this.tStbnDesc);

        if (useRt) {
            missTraceBuilder
                    .addAccelerationStructure(this.tTlasDesc)
                    .addStorageBuffer(this.tSectionMetaDesc)
                    .addImageDescriptor(this.tBlockAtlasDesc)
                    .addStorageBuffer(this.tSharcKeysDesc)
                    .addStorageBuffer(this.tSharcResolvedDesc)
                    .addImageDescriptor(this.tMaterialAtlasDesc);
        }
        this.missTracePipeline = missTraceBuilder.build();

        this.denoisePipelineP0 = ComputePipeline.builder("specular_denoise_p0")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/specular_denoise.comp")
                .setShaderDefines(Map.of("SPEC_DENOISE_PASS", "0"))
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dPrevNormalDesc)
                .addImageDescriptor(this.dMotionDesc)
                .addImageDescriptor(this.dInSpecRawDesc)
                .addImageDescriptor(this.dInSpecHistDesc)
                .addImageDescriptor(this.dOutSpecHistDesc)
                .addImageDescriptor(this.dInSpecMomentsDesc)
                .addImageDescriptor(this.dOutSpecMomentsDesc)
                .addStorageBuffer(this.dTileFlagsDesc)
                .addImageDescriptor(this.dPrevDistDesc)
                .addStorageBuffer(this.dTileListDesc)
                .addImageDescriptor(this.dInSpecRoughDesc)
                .build();

        this.denoisePipelineP1 = ComputePipeline.builder("specular_denoise_p1")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/specular_denoise.comp")
                .setShaderDefines(Map.of("SPEC_DENOISE_PASS", "1"))
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dInSpecHistDesc)
                .addImageDescriptor(this.dOutSpecHistDesc)
                .addImageDescriptor(this.dInSpecMomentsDesc)
                .addStorageBuffer(this.dTileFlagsDesc)
                .addStorageBuffer(this.dTileListDesc)
                .addImageDescriptor(this.dInSpecRoughDesc)
                .build();

        this.denoisePipelineP2 = ComputePipeline.builder("specular_denoise_p2")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/specular_denoise.comp")
                .setShaderDefines(Map.of("SPEC_DENOISE_PASS", "2"))
                .addStorageBuffer(this.dParamsDesc)
                .addImageDescriptor(this.dDepthDesc)
                .addImageDescriptor(this.dNormalDesc)
                .addImageDescriptor(this.dInSpecHistDesc)
                .addImageDescriptor(this.dOutSpecHistDesc)
                .addImageDescriptor(this.dInSpecMomentsDesc)
                .addStorageBuffer(this.dTileFlagsDesc)
                .addStorageBuffer(this.dTileListDesc)
                .addImageDescriptor(this.dInSpecRoughDesc)
                .build();
    }

    private void cleanUpAllPipelines() {
        this.hizP1Pipeline = HybridResourceUtil.cleanUpPipeline(this.hizP1Pipeline);
        this.hizP2Pipeline = HybridResourceUtil.cleanUpPipeline(this.hizP2Pipeline);
        this.tileClassifyPipeline = HybridResourceUtil.cleanUpPipeline(this.tileClassifyPipeline);
        this.ssrPipeline = HybridResourceUtil.cleanUpPipeline(this.ssrPipeline);
        this.missTracePipeline = HybridResourceUtil.cleanUpPipeline(this.missTracePipeline);
        this.denoisePipelineP0 = HybridResourceUtil.cleanUpPipeline(this.denoisePipelineP0);
        this.denoisePipelineP1 = HybridResourceUtil.cleanUpPipeline(this.denoisePipelineP1);
        this.denoisePipelineP2 = HybridResourceUtil.cleanUpPipeline(this.denoisePipelineP2);
    }

    public void resize(int renderW, int renderH) {
        int w = Math.max(1, renderW);
        int h = Math.max(1, renderH);
        if (w == this.renderWidth && h == this.renderHeight) {
            return;
        }
        freeHalfTargets();
        updateDimensions(w, h);
        createHalfTargets();
    }

    public void recreateForFrames(int framesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(framesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid SpecularParams", PARAMS_BYTES, framesNum);
        }
    }

    public void rebuildPipelinesForRt() {
        if (!HybridConfig.isSpecularPassActive()) {
            if (this.pipelinesActive) {
                cleanUpAllPipelines();
                this.pipelinesActive = false;
                this.pipelinesUseRt = false;
                this.pipelinesPosFetch = false;
                this.pipelinesInt64Atomics = false;
                resetHistory();
            }
            return;
        }
        boolean wantUseRt = HybridConfig.isRtSpecularActive();
        boolean wantPosFetch = wantUseRt && HybridConfig.useRtPositionFetch();
        boolean wantInt64Atomics = wantUseRt && DeviceManager.shaderBufferInt64AtomicsEnabled;
        if (!this.pipelinesActive || this.pipelinesUseRt != wantUseRt
                || this.pipelinesPosFetch != wantPosFetch
                || this.pipelinesInt64Atomics != wantInt64Atomics) {
            buildPipelines();
            resetHistory();
        }
    }

    public void resetHistory() {
        this.histPing = 0;
        this.lastOutputPing = 0;
        this.hasHistory = false;
        this.validHistoryThisFrame = false;
        this.prevHdrValid = false;
        this.pendingHistoryClear = true;
        this.pendingFlagsClear = true;
        this.preparedThisFrame = false;
        this.skipUnderwaterThisFrame = false;
        this.frameCounter = 0;
    }

    /**
     * Supplies the previous frame's HDR color buffer for 2-bounce secondary specular reprojection.
     * Callers MUST pass {@code prevHdrValid = false} on Frame 0, post-resize, or camera cut;
     * when false (or layout != {@code SHADER_READ_ONLY_OPTIMAL}), {@code SharedDummyResources.getBlack2D()} is bound.
     */
    public void setPrevHdrColor(VulkanImage prevHdrColor, boolean prevHdrValid) {
        this.prevHdrColor = prevHdrColor;
        this.prevHdrValid = prevHdrValid;
    }

    public void setPuddleLut(VulkanImage lut) {
        this.puddleLut = lut;
    }

    public boolean isActive() {
        return this.pipelinesActive && HybridConfig.isSpecularPassActive();
    }

    public VulkanImage getHizDepth() {
        return this.hizDepth;
    }

    /**
     * Unified G-buffer tile flags populated in Pre-WinA 1b ({@code spec_tile_classify.comp}):
     * bit 0 = spec curr, bit 1 = spec prev, bit 2 = cloud visible, bit 3 = has geo.
     */
    public StorageBuffer getSpecTileFlags() {
        return this.preparedThisFrame ? this.specTileFlags : null;
    }

    public StorageBuffer getTileFlagsBuffer() {
        return getSpecTileFlags();
    }

    public VulkanImage getDenoisedSpecular() {
        if (!isActive() || this.skipUnderwaterThisFrame || !this.hasHistory || this.specularFiltered == null) {
            return SharedDummyResources.getBlack2D();
        }
        return this.specularFiltered;
    }

    public void ensureDummyZeroCleared(VkCommandBuffer cmd) {
        SharedDummyResources.ensureCleared(cmd);
    }

    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float jitterDeltaX,
            float jitterDeltaY,
            boolean cameraCut
    ) {
        return prepareParams(
                cmd, frameIndex, shadowMap, voxelWorld, lightGrid, rtManager, ctx,
                invCurrMVP, currJitteredVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec,
                jitterDeltaX, jitterDeltaY, 0.0f, 0.0f, cameraCut
        );
    }

    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float jitterDeltaX,
            float jitterDeltaY,
            float prevJitterX,
            float prevJitterY,
            boolean cameraCut
    ) {
        return prepareParams(
                cmd, frameIndex, shadowMap, voxelWorld, lightGrid, rtManager, null, ctx,
                invCurrMVP, currJitteredVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec,
                jitterDeltaX, jitterDeltaY, prevJitterX, prevJitterY, cameraCut
        );
    }

    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            FrameLightingContext ctx,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float jitterDeltaX,
            float jitterDeltaY,
            float prevJitterX,
            float prevJitterY,
            boolean cameraCut
    ) {
        this.preparedThisFrame = false;
        if (cmd == null) {
            return false;
        }

        ensureDummyZeroCleared(cmd);

        if (!isActive()
                || this.hizP1Pipeline == null || this.hizP2Pipeline == null
                || this.tileClassifyPipeline == null || this.ssrPipeline == null
                || this.missTracePipeline == null
                || this.denoisePipelineP0 == null || this.denoisePipelineP1 == null
                || this.denoisePipelineP2 == null || this.paramsBuffers == null
                || this.hizDepth == null || this.specTileList == null
                || this.specTileFlags == null || this.specIndirectArgs == null
                || this.specMissRayQueue == null || this.specMissIndirectArgs == null
                || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }

        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return false;
        }

        int dimMode = ctx != null ? ctx.dimMode : EnvironmentState.DIM_OVERWORLD;
        float rainWetness = ctx != null ? ctx.rainWetness : 0.0f;
        // SPEC-13 + T1-9: Skip Hi-Z, spec_tile_classify, trace, and denoise completely when underwater
        // or inside opaque fog (lava/powder snow/blindness/darkness, fogMode >= 2).
        boolean isUnderwater = ctx != null && (ctx.isUnderwater || ctx.fogMode >= 2);
        if (isUnderwater) {
            this.skipUnderwaterThisFrame = true;
            if (this.hasHistory) {
                this.hasHistory = false;
                this.pendingHistoryClear = true;
            }
            this.pendingFlagsClear = true;
            return false;
        }
        this.skipUnderwaterThisFrame = false;

        if (dimMode != this.prevDimMode) {
            this.prevDimMode = dimMode;
            this.hasHistory = false;
            this.pendingHistoryClear = true;
            this.pendingFlagsClear = true;
        }

        boolean validHistory = this.hasHistory && !cameraCut && !this.pendingHistoryClear;
        this.validHistoryThisFrame = validHistory;
        this.pendingWritePing = this.histPing;

        writeParams(
                paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager, sharcCache,
                invCurrMVP, currJitteredVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec,
                rainWetness, dimMode, validHistory, isUnderwater,
                jitterDeltaX, jitterDeltaY, prevJitterX, prevJitterY
        );

        this.preparedThisFrame = true;
        return true;
    }

    public void recordPreWindowAFill(VkCommandBuffer cmd) {
        if (cmd == null || this.specIndirectArgs == null) {
            return;
        }
        boolean clearFlags = this.pendingFlagsClear && this.specTileFlags != null;
        boolean fillMiss = this.specMissIndirectArgs != null;
        int preBarrierCount = (this.indirectArgsInitialized ? (clearFlags ? 2 : 1) : 0)
                + ((fillMiss && this.missIndirectArgsInitialized) ? 1 : 0);
        if (preBarrierCount > 0) {
            try (MemoryStack stack = stackPush()) {
                VkBufferMemoryBarrier2KHR.Buffer b = VkBufferMemoryBarrier2KHR.calloc(preBarrierCount, stack);
                int idx = 0;
                if (this.indirectArgsInitialized) {
                    b.get(idx++)
                            .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                            .srcStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                            .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                            .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                            .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                            .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .buffer(this.specIndirectArgs.getId())
                            .offset(0L)
                            .size(VK_WHOLE_SIZE);
                    if (clearFlags) {
                        b.get(idx++)
                                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                                .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                                .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                                .buffer(this.specTileFlags.getId())
                                .offset(0L)
                                .size(VK_WHOLE_SIZE);
                    }
                }
                if (fillMiss && this.missIndirectArgsInitialized) {
                    b.get(idx++)
                            .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                            .srcStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                            .srcAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                            .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                            .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                            .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                            .buffer(this.specMissIndirectArgs.getId())
                            .offset(0L)
                            .size(VK_WHOLE_SIZE);
                }
                VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                        .pBufferMemoryBarriers(b);
                vkCmdPipelineBarrier2KHR(cmd, dep);
            }
        }
        if (!this.indirectArgsInitialized) {
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 4L, 8L, 1);
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 12L, 4L, 0);
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 20L, 8L, 1);
            vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 28L, 4L, 0);
            this.indirectArgsInitialized = true;
        }
        vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 0L, 4L, 0);
        vkCmdFillBuffer(cmd, this.specIndirectArgs.getId(), 16L, 4L, 0);
        if (clearFlags) {
            vkCmdFillBuffer(cmd, this.specTileFlags.getId(), 0L, VK_WHOLE_SIZE, 0);
            this.pendingFlagsClear = false;
            this.flagsClearedThisFrame = true;
        } else {
            this.flagsClearedThisFrame = false;
        }
        if (fillMiss) {
            if (!this.missIndirectArgsInitialized) {
                vkCmdFillBuffer(cmd, this.specMissIndirectArgs.getId(), 4L, 8L, 1);
                this.missIndirectArgsInitialized = true;
            }
            vkCmdFillBuffer(cmd, this.specMissIndirectArgs.getId(), 0L, 4L, 0);
            vkCmdFillBuffer(cmd, this.specMissIndirectArgs.getId(), 12L, 4L, 0);
        }
    }

    /**
     * Pre-WinA 1b: transitions {@code specIndirectArgs}, {@code specTileList}, and {@code specTileFlags}
     * from {@link #recordPreWindowAFill} and dispatches unified {@code spec_tile_classify.comp}
     * right after G-Buffer (parallel with {@code cloud_prep}/{@code atmo_env_oct}, BEFORE Window A's
     * single batched pre-barrier -> 0 intra-WinA barriers and cloud cave-tile skipping!).
     */
    public void dispatchPreWindowATileClassify(
            MemoryStack stack,
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VoxelWorldManager voxelWorld
    ) {
        if (!this.preparedThisFrame || cmd == null || this.paramsBuffers == null
                || this.tileClassifyPipeline == null
                || gbuffer == null || voxelWorld == null
                || this.specIndirectArgs == null || this.specTileList == null || this.specTileFlags == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        VkBufferMemoryBarrier2KHR.Buffer barriers = VkBufferMemoryBarrier2KHR.calloc(3, stack);
        barriers.get(0)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specIndirectArgs.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(1)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileList.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(2)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(this.flagsClearedThisFrame
                        ? VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR
                        : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(this.flagsClearedThisFrame
                        ? VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                        : (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR))
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileFlags.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        this.flagsClearedThisFrame = false;

        VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, dep);

        this.tcParamsDesc.setBuffer(paramsBuf);
        this.tcDepthDesc.setImage(gbuffer.getDepth());
        this.tcNormalDesc.setImage(gbuffer.getNormalMat());
        this.tcAlbedoDesc.setImage(gbuffer.getAlbedo());
        this.tcVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.tcTileListDesc.setBuffer(this.specTileList);
        this.tcTileFlagsDesc.setBuffer(this.specTileFlags);
        this.tcIndirectArgsDesc.setBuffer(this.specIndirectArgs);
        this.tcPuddleLutDesc.setImage(this.puddleLut != null ? this.puddleLut : SharedDummyResources.getBlack2D());
        this.tileClassifyPipeline.dispatch(cmd, frameIndex, this.tileCountX, this.tileCountY, 1);
    }

    /**
     * Populates 4 targeted {@code VkBufferMemoryBarrier2KHR} entries transitioning Pre-WinA 1b
     * {@code spec_tile_classify.comp} outputs ({@code specIndirectArgs}, {@code specTileList},
     * {@code specTileFlags}) plus pre-filled {@code specMissIndirectArgs} ({@code TRANSFER -> COMPUTE})
     * inside Window A's single batched {@code vkCmdPipelineBarrier2KHR} (eliminating 1 full pipeline
     * barrier inside {@code RT_SPECULAR}).
     */
    public int fillWindowAPreBarriers(VkBufferMemoryBarrier2KHR.Buffer barriers, int offset) {
        if (barriers == null || this.specIndirectArgs == null || this.specTileList == null
                || this.specTileFlags == null || this.specMissIndirectArgs == null) {
            return offset;
        }
        barriers.get(offset)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specIndirectArgs.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(offset + 1)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileList.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(offset + 2)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specTileFlags.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        barriers.get(offset + 3)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.specMissIndirectArgs.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        return offset + 4;
    }

    public void dispatchWindowAPrep(VkCommandBuffer cmd, int frameIndex, MrtGbuffer gbuffer, VoxelWorldManager voxelWorld) {
        if (!this.preparedThisFrame || cmd == null || this.paramsBuffers == null
                || this.hizP1Pipeline == null
                || gbuffer == null || this.hizDepth == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        // Hi-Z build pass 1 (mips 0..3); spec_tile_classify already completed in Pre-WinA 1b.
        this.h1ParamsDesc.setBuffer(paramsBuf);
        this.h1DepthDesc.setImage(gbuffer.getDepth());
        this.h1OutMip0Desc.setImage(this.hizDepth);
        this.h1OutMip1Desc.setImage(this.hizDepth);
        this.h1OutMip2Desc.setImage(this.hizDepth);
        this.h1OutMip3Desc.setImage(this.hizDepth);
        this.hizP1Pipeline.dispatch(cmd, frameIndex, this.hizWidth / 8, this.hizHeight / 8, 1);
    }

    public void dispatchWindowBPrep(VkCommandBuffer cmd, int frameIndex) {
        if (!this.preparedThisFrame || cmd == null || this.paramsBuffers == null
                || this.hizP2Pipeline == null || this.hizDepth == null) {
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            return;
        }

        // Hi-Z build pass 2 (read mip 3, write mips 4..6)
        this.h2ParamsDesc.setBuffer(paramsBuf);
        this.h2InMip3Desc.setImage(this.hizDepth);
        this.h2OutMip4Desc.setImage(this.hizDepth);
        this.h2OutMip5Desc.setImage(this.hizDepth);
        this.h2OutMip6Desc.setImage(this.hizDepth);
        this.hizP2Pipeline.dispatch(cmd, frameIndex, this.hizWidth / 64, this.hizHeight / 64, 1);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT
    ) {
        render(cmd, frameIndex, gbuffer, directLight, svgf, shadowMap, voxelWorld, lightGrid,
                gi, rtManager, sharcCache, skyCloudEnvLUT, null, null);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap
    ) {
        render(cmd, frameIndex, gbuffer, directLight, svgf, shadowMap, voxelWorld, lightGrid,
                gi, rtManager, sharcCache, skyCloudEnvLUT, atmosphereManager, beerShadowMap, null);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf
    ) {
        render(cmd, frameIndex, gbuffer, directLight, svgf, shadowMap, voxelWorld, lightGrid,
                gi, rtManager, sharcCache, skyCloudEnvLUT, atmosphereManager, beerShadowMap, dynLightsBuf, null);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage blueNoiseTex
    ) {
        render(cmd, frameIndex, gbuffer, directLight, svgf, shadowMap, voxelWorld, lightGrid,
                gi, rtManager, sharcCache, skyCloudEnvLUT, atmosphereManager, beerShadowMap,
                dynLightsBuf, blueNoiseTex, this.prevHdrColor, this.prevHdrValid);
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            GiManager gi,
            RtAccelerationManager rtManager,
            SharcRadianceCache sharcCache,
            VulkanImage skyCloudEnvLUT,
            AtmosphereManager atmosphereManager,
            VulkanImage beerShadowMap,
            StorageBuffer dynLightsBuf,
            VulkanImage blueNoiseTex,
            VulkanImage prevHdrImg,
            boolean prevHdrImgValid
    ) {
        if (!isActive() || !this.preparedThisFrame) {
            this.preparedThisFrame = false;
            return;
        }
        if (cmd == null || this.ssrPipeline == null || this.missTracePipeline == null
                || this.denoisePipelineP0 == null || this.denoisePipelineP1 == null
                || this.denoisePipelineP2 == null || this.paramsBuffers == null
                || gbuffer == null || directLight == null || svgf == null || shadowMap == null
                || voxelWorld == null || lightGrid == null || gi == null
                || this.hizDepth == null || this.specularRawHalf == null || this.specularRoughHalf == null
                || this.specularFiltered == null || this.specTileList == null
                || this.specTileFlags == null || this.specIndirectArgs == null
                || this.specMissRayQueue == null || this.specMissIndirectArgs == null) {
            this.preparedThisFrame = false;
            return;
        }
        StorageBuffer paramsBuf = this.paramsBuffers.get(frameIndex);
        if (paramsBuf == null) {
            this.preparedThisFrame = false;
            return;
        }

        SharedDummyResources.ensureCleared(cmd);
        int writePing = this.pendingWritePing;
        int readPing = 1 - writePing;

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
        Renderer.pushDebugSection("Hybrid_RtSpecular");
        try (MemoryStack stack = stackPush()) {
            if (this.pendingHistoryClear) {
                this.clearReadBatch[0] = this.specularHistory[0];
                this.clearReadBatch[1] = this.specularHistory[1];
                this.clearReadBatch[2] = this.specularMoments[0];
                this.clearReadBatch[3] = this.specularMoments[1];
                this.clearReadBatch[4] = this.specularFiltered;
                clearImagesToZero(cmd, stack, this.clearReadBatch);
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.clearReadBatch);
                this.pendingHistoryClear = false;
            }

            // 1. Pre-Pass-1 batched barrier: specularRawHalf + specularRoughHalf -> GENERAL + specMissRayQueue WAR
            //    (specMissIndirectArgs was pre-filled in recordPreWindowAFill and transitioned in fillWindowAPreBarriers).
            VkImageMemoryBarrier2KHR.Buffer rawImgBarrier = VkImageMemoryBarrier2KHR.calloc(2, stack);
            fillComputeWriteImageBarrier(rawImgBarrier.get(0), this.specularRawHalf);
            fillComputeWriteImageBarrier(rawImgBarrier.get(1), this.specularRoughHalf);

            VkBufferMemoryBarrier2KHR.Buffer preP1Bufs = VkBufferMemoryBarrier2KHR.calloc(1, stack);
            preP1Bufs.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specMissRayQueue.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            VkDependencyInfoKHR preTraceDep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(rawImgBarrier)
                    .pBufferMemoryBarriers(preP1Bufs);
            vkCmdPipelineBarrier2KHR(cmd, preTraceDep);

            boolean hasRt = this.pipelinesUseRt && rtManager != null && rtManager.isActive();
            float glassCx = hasRt ? TlasBuilder.getLastColoredGlassSphereCenterX() : 0.0f;
            float glassCy = hasRt ? TlasBuilder.getLastColoredGlassSphereCenterY() : 0.0f;
            float glassCz = hasRt ? TlasBuilder.getLastColoredGlassSphereCenterZ() : 0.0f;
            float glassR = hasRt ? TlasBuilder.getLastColoredGlassSphereRadius() : 0.0f;

            VulkanImage skyEnvImg = skyCloudEnvLUT != null ? skyCloudEnvLUT : SharedDummyResources.getBlack2D();
            StorageBuffer resolvedDynLights = dynLightsBuf != null ? dynLightsBuf : SharedDummyResources.getZeroBuffer();
            VulkanImage resolvedStbn = blueNoiseTex != null ? blueNoiseTex : SharedDummyResources.getZero3D();

            // 2a. Semi-Wavefront Pass 1 (spec_ssr_half.comp): Bounded VNDF + 7-mip Hi-Z SSR + subgroupBallot compaction
            this.sParamsDesc.setBuffer(paramsBuf);
            this.sLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.sLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.sDepthDesc.setImage(gbuffer.getDepth());
            this.sNormalDesc.setImage(gbuffer.getNormalMat());
            this.sAlbedoDesc.setImage(gbuffer.getAlbedo());
            this.sEmissiveDesc.setImage(gbuffer.getEmissive());
            this.sSunIrrDesc.setImage(directLight.getSunIrradiance());
            this.sDenoisedDirectDesc.setImage(svgf.getDenoisedDirect());
            this.sDenoisedGiHalfDesc.setImage(svgf.getDenoisedGiHalf());
            this.sHizDepthDesc.setImage(this.hizDepth);
            this.sVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.sStbnDesc.setImage(resolvedStbn);
            this.sTileListDesc.setBuffer(this.specTileList);
            this.sPuddleLutDesc.setImage(this.puddleLut != null ? this.puddleLut : SharedDummyResources.getBlack2D());
            this.sOutSpecRawDesc.setImage(this.specularRawHalf);
            this.sMissQueueDesc.setBuffer(this.specMissRayQueue);
            this.sMissIndirectArgsDesc.setBuffer(this.specMissIndirectArgs);
            this.sSkyCloudEnvDesc.setImage(skyEnvImg);
            this.sOutSpecRoughDesc.setImage(this.specularRoughHalf);

            this.ssrPipeline.bind(cmd, frameIndex);
            this.ssrPipeline.pushConstantsFloat4(cmd, glassCx, glassCy, glassCz, glassR);
            vkCmdDispatchIndirect(cmd, this.specIndirectArgs.getId(), 0L);

            // 2b. Pass 1 -> Pass 2 barrier: SpecMissIndirectArgs (INDIRECT_READ|SHADER_READ),
            //     SpecMissRayQueue (SHADER_READ), specularRawHalf (GENERAL READ|WRITE for border-fade hits)
            VkImageMemoryBarrier2KHR.Buffer p12ImgBarrier = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VkImageMemoryBarrier2 p12Img = p12ImgBarrier.get(0);
            p12Img.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .oldLayout(VK_IMAGE_LAYOUT_GENERAL)
                    .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(this.specularRawHalf.getId());
            p12Img.subresourceRange()
                    .aspectMask(this.specularRawHalf.aspect)
                    .baseMipLevel(0)
                    .levelCount(VK_REMAINING_MIP_LEVELS)
                    .baseArrayLayer(0)
                    .layerCount(VK_REMAINING_ARRAY_LAYERS);

            VkBufferMemoryBarrier2KHR.Buffer p12Bufs = VkBufferMemoryBarrier2KHR.calloc(2, stack);
            p12Bufs.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specMissIndirectArgs.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            p12Bufs.get(1)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.specMissRayQueue.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);

            VkDependencyInfoKHR p12Dep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(p12ImgBarrier)
                    .pBufferMemoryBarriers(p12Bufs);
            vkCmdPipelineBarrier2KHR(cmd, p12Dep);

            // 2c. Semi-Wavefront Pass 2 (spec_rt_trace_shade.comp): full-warp indirect RT/DDA trace + 2-bounce prevHdrColor
            VulkanImage prevNormal = gbuffer.getPrevNormalMat();
            VulkanImage prevDist = directLight.getPrevDistHistory();
            VulkanImage currDist = directLight.getCurrDistHistory();
            VulkanImage resolvedPrevDist = prevDist != null ? prevDist : (currDist != null ? currDist : SharedDummyResources.getBlack2D());
            VulkanImage resolvedPrevHdr = (this.validHistoryThisFrame && prevHdrImgValid && prevHdrImg != null
                    && prevHdrImg.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                    ? prevHdrImg
                    : SharedDummyResources.getBlack2D();

            this.tParamsDesc.setBuffer(paramsBuf);
            this.tLightsDesc.setBuffer(lightGrid.getActiveEmissiveLightsBuffer(frameIndex));
            this.tLightGridDesc.setBuffer(lightGrid.getLightGridBuffer());
            this.tDepthDesc.setImage(gbuffer.getDepth());
            this.tNormalDesc.setImage(gbuffer.getNormalMat());
            this.tPrevNormalDesc.setImage(prevNormal != null ? prevNormal : gbuffer.getNormalMat());
            this.tPrevDistDesc.setImage(resolvedPrevDist);
            this.tPrevHdrDesc.setImage(resolvedPrevHdr);
            this.tSkyCloudEnvDesc.setImage(skyEnvImg);
            this.tVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            this.tVoxelAlbedoDesc.setImage(voxelWorld.getVoxelAlbedoEmit());
            this.tIrcDesc.setImage(gi.getIrcReadImage());
            this.tOutSpecRawDesc.setImage(this.specularRawHalf);
            this.tVoxelSupermaskDesc.setImage(voxelWorld.getVoxelSupermask());
            this.tMissQueueDesc.setBuffer(this.specMissRayQueue);
            this.tMissIndirectArgsDesc.setBuffer(this.specMissIndirectArgs);
            StorageBuffer atmoBuf = (atmosphereManager != null && atmosphereManager.getParamsBuffer(frameIndex) != null)
                    ? atmosphereManager.getParamsBuffer(frameIndex)
                    : SharedDummyResources.getZeroBuffer();
            VulkanImage bsmImg = beerShadowMap != null ? beerShadowMap
                    : (atmosphereManager != null && atmosphereManager.getDummyWhiteBsm() != null
                            ? atmosphereManager.getDummyWhiteBsm()
                            : SharedDummyResources.getWhite2D());
            this.tBeerShadowDesc.setImage(bsmImg);
            this.tAtmoParamsDesc.setBuffer(atmoBuf);
            this.tDynLightsDesc.setBuffer(resolvedDynLights);
            this.tStbnDesc.setImage(resolvedStbn);

            if (this.pipelinesUseRt) {
                long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
                long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
                this.tTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);

                StorageBuffer metaBuf = rtManager != null ? rtManager.getSectionVertexMetaBuffer(frameIndex) : null;
                this.tSectionMetaDesc.setBuffer(metaBuf != null ? metaBuf : SharedDummyResources.getZeroBuffer());
                this.tBlockAtlasDesc.setImage(resolveBlockAtlas(SharedDummyResources.getBlack2D()));
                this.tMaterialAtlasDesc.setImage(LabPbrAtlasLoader.getMaterialAtlasImage());

                StorageBuffer sharcKeys = sharcCache != null ? sharcCache.getKeysBufferForRead() : null;
                StorageBuffer sharcResolved = sharcCache != null ? sharcCache.getResolvedBufferForRead() : null;
                this.tSharcKeysDesc.setBuffer(sharcKeys != null ? sharcKeys : SharedDummyResources.getZeroBuffer());
                this.tSharcResolvedDesc.setBuffer(sharcResolved != null ? sharcResolved : SharedDummyResources.getZeroBuffer());
            }

            this.missTracePipeline.bind(cmd, frameIndex);
            this.missTracePipeline.pushConstantsFloat4(cmd, glassCx, glassCy, glassCz, glassR);
            vkCmdDispatchIndirect(cmd, this.specMissIndirectArgs.getId(), 0L);

            // 3a. Pass 0: ReBLUR temporal accumulation into UN-BLURRED specularHistory[writePing] + RGBA16F moments
            //     (indirect dispatch over curr|prev active tiles; 0 GPU work on persistent inactive tiles)
            this.denoiseReadBatch[0] = this.specularRawHalf;
            this.denoiseReadBatch[1] = this.specularHistory[readPing];
            this.denoiseReadBatch[2] = this.specularMoments[readPing];
            this.denoiseReadBatch[3] = this.specularRoughHalf;
            this.denoiseWriteBatch[0] = this.specularHistory[writePing];
            this.denoiseWriteBatch[1] = this.specularMoments[writePing];
            VulkanImage.batchTransitionToCompute(stack, cmd, this.denoiseReadBatch, this.denoiseWriteBatch);

            this.dParamsDesc.setBuffer(paramsBuf);
            this.dDepthDesc.setImage(gbuffer.getDepth());
            this.dNormalDesc.setImage(gbuffer.getNormalMat());
            this.dPrevNormalDesc.setImage(prevNormal != null ? prevNormal : gbuffer.getNormalMat());
            this.dMotionDesc.setImage(gbuffer.getMotion());
            this.dInSpecRawDesc.setImage(this.specularRawHalf);
            this.dInSpecHistDesc.setImage(this.specularHistory[readPing]);
            this.dOutSpecHistDesc.setImage(this.specularHistory[writePing]);
            this.dInSpecMomentsDesc.setImage(this.specularMoments[readPing]);
            this.dOutSpecMomentsDesc.setImage(this.specularMoments[writePing]);
            this.dTileFlagsDesc.setBuffer(this.specTileFlags);
            this.dPrevDistDesc.setImage(resolvedPrevDist);
            this.dTileListDesc.setBuffer(this.specTileList);
            this.dInSpecRoughDesc.setImage(this.specularRoughHalf);

            this.denoisePipelineP0.dispatchIndirect(cmd, frameIndex, this.specIndirectArgs.getId(), 16L);

            // 3b. Pass 1 (step = 1): Hit-distance lobe-footprint spatial filter hist[writePing] -> hist[readPing]
            //     (reuses dead hist[readPing] as scratch; hist[writePing] stays UN-BLURRED for next frame;
            //      no spurious specularMoments[readPing] transition since Pass 1 never writes outSpecMoments!)
            this.spatialReadBatch[0] = this.specularHistory[writePing];
            this.spatialReadBatch[1] = this.specularMoments[writePing];
            this.spatialWriteBatch[0] = this.specularHistory[readPing];
            VulkanImage.batchTransitionToCompute(stack, cmd, this.spatialReadBatch, this.spatialWriteBatch);

            this.dInSpecHistDesc.setImage(this.specularHistory[writePing]);
            this.dOutSpecHistDesc.setImage(this.specularHistory[readPing]);
            this.dInSpecMomentsDesc.setImage(this.specularMoments[writePing]);

            this.denoisePipelineP1.dispatchIndirect(cmd, frameIndex, this.specIndirectArgs.getId(), 16L);

            // 3c. Pass 2 (step = 2): Lobe-footprint spatial filter hist[readPing] -> specularFiltered
            //     (constant downstream target, 0 new VRAM, 0 descriptor churn; sharp mirrors early-out)
            this.spatial2ReadBatch[0] = this.specularHistory[readPing];
            this.spatial2WriteBatch[0] = this.specularFiltered;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.spatial2ReadBatch, this.spatial2WriteBatch);

            this.dInSpecHistDesc.setImage(this.specularHistory[readPing]);
            this.dOutSpecHistDesc.setImage(this.specularFiltered);

            this.denoisePipelineP2.dispatchIndirect(cmd, frameIndex, this.specIndirectArgs.getId(), 16L);

            this.finalReadBatch[0] = this.specularFiltered;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.RT_SPECULAR);
            this.preparedThisFrame = false;
        }

        this.lastOutputPing = writePing;
        this.histPing = readPing;
        this.hasHistory = true;
        this.frameCounter++;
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
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX,
            double camY,
            double camZ,
            float timeSec,
            float rainWetness,
            int dimMode,
            boolean validHistory,
            boolean isUnderwater,
            float jitterDeltaX,
            float jitterDeltaY,
            float prevJitterX,
            float prevJitterY
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        int rtFlags = rtManager != null ? rtManager.getRtFlags() : 0;
        int packedFlags = (dimMode & 0xFF)
                | ((validHistory ? 1 : 0) << 8)
                | ((isUnderwater ? 1 : 0) << 9);

        float modX = (float) (camX - Math.floor(camX / 1024.0) * 1024.0);
        float modY = (float) (camY - Math.floor(camY / 1024.0) * 1024.0);
        float modZ = (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0);

        int packedTileCounts = (this.tileCountX & 0xFFFF) | ((this.tileCountY & 0xFFFF) << 16);
        float dx = cameraDelta != null ? cameraDelta.x : 0.0f;
        float dy = cameraDelta != null ? cameraDelta.y : 0.0f;
        float dz = cameraDelta != null ? cameraDelta.z : 0.0f;
        int anchorBlockX = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorX()) : 0;
        int anchorBlockY = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorY()) : 0;
        int anchorBlockZ = (rtManager != null && rtManager.isTlasAnchorInitialized())
                ? (int) Math.floor(rtManager.getTlasAnchorZ()) : 0;
        int sharcFrameId = sharcCache != null ? sharcCache.getFrameCounter() : 0;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP
                .putMat4(invCurrMVP)
                // offset 64: currJitteredVP
                .putMat4(currJitteredVP)
                // offset 128: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 144: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 160: voxelCamOffset (.w = rainWetness)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        rainWetness)
                // offset 176: lightGridCamOffset (.w = lightCount)
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 192: tlasCamOffset (.w = rtFlags)
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        (float) rtFlags)
                // offset 208: camWorldPosAndTime (.xyz = camWorldMod1024, .w = timeSec)
                .putVec4(modX, modY, modZ, timeSec)
                // offset 224: voxelOriginMod (.w = frameCounter)
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        this.frameCounter)
                // offset 240: lightGridOriginCell (.w = dimMode | (hasHistory << 8) | (isUnderwater << 9))
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        packedFlags)
                // offset 256: renderAndHalfSize
                .putIVec4(this.renderWidth, this.renderHeight, this.halfWidth, this.halfHeight)
                // offset 272: jitterDeltaAndEnv (.xy = jitterDelta, .zw = prevJitter for prevUnjitteredVP)
                .putVec4(jitterDeltaX, jitterDeltaY, prevJitterX, prevJitterY)
                // offset 288: prevUnjitteredVP
                .putMat4(prevUnjitteredVP)
                // offset 352: hizSizeAndFlags (hizW, hizH, mipCount, tileCountX | (tileCountY << 16))
                .putIVec4(this.hizWidth, this.hizHeight, HIZ_MIP_COUNT, packedTileCounts)
                // offset 368: cameraDeltaAndPad (.xyz = cameraDelta, .w = 1.0 indirect tile list active)
                .putVec4(dx, dy, dz, 1.0f)
                // offset 384: tlasAnchorBlock (.xyz = world block coords of TLAS anchor, .w = sharcFrameId)
                .putIVec4(anchorBlockX, anchorBlockY, anchorBlockZ, sharcFrameId)
                .finish(PARAMS_BYTES);
    }

    private static void fillComputeWriteImageBarrier(VkImageMemoryBarrier2 barrier, VulkanImage img) {
        int oldLayout = img.getCurrentLayout();
        long srcStage = switch (oldLayout) {
            case VK_IMAGE_LAYOUT_UNDEFINED -> VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
            case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR;
            default -> VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR;
        };
        long srcAccess = switch (oldLayout) {
            case VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL -> 0L;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ->
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR;
            default -> VK_ACCESS_2_MEMORY_WRITE_BIT_KHR;
        };
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .oldLayout(oldLayout)
                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(img.getId());
        barrier.subresourceRange()
                .aspectMask(img.aspect)
                .baseMipLevel(0)
                .levelCount(VK_REMAINING_MIP_LEVELS)
                .baseArrayLayer(0)
                .layerCount(VK_REMAINING_ARRAY_LAYERS);
        img.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
    }

    private static void clearImagesToZero(VkCommandBuffer cmd, MemoryStack stack, VulkanImage[] images) {
        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(images.length, stack);
        for (int i = 0; i < images.length; i++) {
            VulkanImage img = images[i];
            int oldLayout = img.getCurrentLayout();
            long srcStage = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                    : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
            long srcAccess = oldLayout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? 0L
                    : (VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);

            VkImageMemoryBarrier2 b = barriers.get(i);
            b.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .oldLayout(oldLayout)
                    .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(img.getId());
            b.subresourceRange()
                    .aspectMask(img.aspect)
                    .baseMipLevel(0)
                    .levelCount(VK_REMAINING_MIP_LEVELS)
                    .baseArrayLayer(0)
                    .layerCount(VK_REMAINING_ARRAY_LAYERS);
            img.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
        }
        VkDependencyInfoKHR depInfo = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pImageMemoryBarriers(barriers);
        vkCmdPipelineBarrier2KHR(cmd, depInfo);

        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.float32(0, 0.0f);
        clear.float32(1, 0.0f);
        clear.float32(2, 0.0f);
        clear.float32(3, 0.0f);
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
        for (VulkanImage img : images) {
            vkCmdClearColorImage(cmd, img.getId(), VK_IMAGE_LAYOUT_GENERAL, clear, range);
        }
    }

    private static VulkanImage resolveBlockAtlas(VulkanImage fallback) {
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.getTextureManager() != null) {
            AbstractTexture atlasTex = mc.getTextureManager().getTexture(TextureAtlas.LOCATION_BLOCKS);
            if (atlasTex != null && atlasTex.getTextureView() != null
                    && atlasTex.getTextureView().texture() instanceof VkGpuTexture gpuTex) {
                VulkanImage img = gpuTex.getVulkanImage();
                if (img != null) {
                    return img;
                }
            }
        }
        return fallback;
    }

    private void freeHalfTargets() {
        this.hizDepth = HybridResourceUtil.freeImage(this.hizDepth);
        this.specularRawHalf = HybridResourceUtil.freeImage(this.specularRawHalf);
        this.specularRoughHalf = HybridResourceUtil.freeImage(this.specularRoughHalf);
        for (int i = 0; i < 2; i++) {
            this.specularHistory[i] = HybridResourceUtil.freeImage(this.specularHistory[i]);
            this.specularMoments[i] = HybridResourceUtil.freeImage(this.specularMoments[i]);
        }
        this.specularFiltered = HybridResourceUtil.freeImage(this.specularFiltered);
        if (this.specTileList != null) {
            this.specTileList.scheduleFree();
            this.specTileList = null;
        }
        if (this.specTileFlags != null) {
            this.specTileFlags.scheduleFree();
            this.specTileFlags = null;
        }
        if (this.specIndirectArgs != null) {
            this.specIndirectArgs.scheduleFree();
            this.specIndirectArgs = null;
        }
        if (this.specMissRayQueue != null) {
            this.specMissRayQueue.scheduleFree();
            this.specMissRayQueue = null;
        }
        if (this.specMissIndirectArgs != null) {
            this.specMissIndirectArgs.scheduleFree();
            this.specMissIndirectArgs = null;
        }
        this.indirectArgsInitialized = false;
        this.missIndirectArgsInitialized = false;
        this.preparedThisFrame = false;
        this.validHistoryThisFrame = false;
        this.prevHdrColor = null;
        this.prevHdrValid = false;
    }

    public void cleanUp() {
        cleanUpAllPipelines();
        this.pipelinesActive = false;
        this.pipelinesUseRt = false;
        this.pipelinesPosFetch = false;
        this.pipelinesInt64Atomics = false;
        this.puddleLut = null;
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
        freeHalfTargets();
    }
}
