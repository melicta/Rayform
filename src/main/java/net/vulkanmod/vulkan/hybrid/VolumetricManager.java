package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.CloudStatus;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.buffer.StagingBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.AccelerationStructureDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.nio.ShortBuffer;
import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Step 6 volumetric atmosphere &amp; clouds manager:
 * <ul>
 *     <li>Unified {@code 512x512} cloud coverage map + {@code 768x768} Beer Shadow Map ({@code cloud_prep.comp})</li>
 *     <li>Split Window A/B volumetric clouds ({@code cloud_raymarch.comp} +
 *         {@code cloud_temporal_resolve.comp}) with dynamic {@link HybridConfig.CloudQuality} sizing</li>
 *     <li>{@code 128x64x64} froxel volumetric fog ({@code froxel_inject.comp} + {@code froxel_raymarch.comp})
 *         with directional sun god-rays, ambient sky haze and the height density profile</li>
 *     <li>World-anchored near-field block-light volume ({@link BlockFogManager})</li>
 *     <li>Full-render-res HDR composition ({@code volumetric_composite.comp}) -> {@code hdrColor}
 *         (+ fused {@code depthR32f} and sky/cloud {@code gMotion})</li>
 * </ul>
 */
public class VolumetricManager {

    private static final int FROXEL_X = 128;
    private static final int FROXEL_Y = 64;
    private static final int FROXEL_Z = 64;
    private static final float FROXEL_NEAR = 0.5f;
    private static final float FROXEL_FAR = 320.0f;
    private static final float CLOUD_BOTTOM_Y = WeatherSimulationManager.MACRO_ORIGIN_Y;
    private static final float CLOUD_TOP_Y = WeatherSimulationManager.MACRO_ORIGIN_Y + WeatherSimulationManager.MACRO_HEIGHT_M;

    public static final int BSM_DIM = 768;
    public static final float BSM_HALF_EXTENT_M = 320.0f;
    private static final int BSM_TILE_OUT_DIM = 12;
    private static final float BSM_ANCHOR_SNAP_M = 64.0f;
    private static final float BSM_Z_RANGE = 4096.0f;
    // cos(0.3 deg) ~= 0.9999863 -> immediate full BSM rebuild on sun jump > 0.3 deg.
    private static final float BSM_SUN_DOT_REBUILD = 0.999986f;
    private static final int BSM_CADENCE_FRAMES = 3;
    private static final int BSM_CADENCE_FRAMES_NIGHT = 6;
    // Aligned with CelestialState.MIN_SHADOW_ELEVATION (0.14f) so cloud shadows match terrain shadows.
    private static final float BSM_MIN_LIGHT_Y = 0.14f;
    // 256x256 RGBA16F tileable puddle LUT over [0, 32.0)^2 blocks (exact GCD = 32 period).
    public static final int PUDDLE_LUT_DIM = 256;
    private static final float PUDDLE_LUT_PERIOD_BLOCKS = 32.0f;
    private static final float PUDDLE_LUT_GRAD_SCALE = 0.75f;

    // VolumetricParams std430 size: 3 mat4 (192) + 6 vec4 (96) + 3 ivec4 (48) + vec4 (16) + ivec4 (16)
    // + block-fog tail: ivec4 (16) + 3 vec4 (48) + envFogColorAndStrength vec4 (16)
    // + far shadow cascade: mat4 shadowVP_far (64) + vec4 farShadowCamOffset (16) + vec4 tlasCamOffset (16) = 544 bytes
    public static final int PARAMS_BYTES = 544;

    private int renderWidth;
    private int renderHeight;
    private int giWidth;
    private int giHeight;
    private int cloudTargetW;
    private int cloudTargetH;
    private int cloudRawW;
    private int cloudRawH;
    private HybridConfig.CloudQuality allocatedCloudQuality = HybridConfig.CloudQuality.BALANCED;

    // Cloud targets (dynamic CloudQuality sizing)
    private VulkanImage cloudRawCurr;
    private VulkanImage cloudAuxCurr;
    private final VulkanImage[] cloudHistory = new VulkanImage[2];
    private final VulkanImage[] cloudMeta = new VulkanImage[2];
    private VulkanImage beerShadowMap;
    private boolean bsmInitialized = false;

    // 1-time 256x256 RGBA16F tileable rain puddle LUT (.r = basin, .gb = gradW, .a = 1.0)
    private VulkanImage puddleLut;
    private short[] puddleLutPixels;
    private boolean puddleLutUploaded = false;

    // Froxel & HDR targets
    private final VulkanImage[] froxelRaw = new VulkanImage[2];
    private VulkanImage froxelAccum;
    private VulkanImage hdrColor;
    private boolean hdrColorReady = false;

    // Fallback dummy storage-image outputs (lazy)
    private VulkanImage dummyDepthR32f;
    private VulkanImage dummyMotionOut;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private FrameLightingContext frameContext;
    private RtAccelerationManager frameRtManager;
    private BlockFogManager blockFog;

    // Pre-allocated Beer Shadow Map ortho state (camera-relative, XZ snapped to 64m)
    private final Matrix4f cloudShadowVP = new Matrix4f();
    private final Matrix4f bsmView = new Matrix4f();
    private final Matrix4f bsmProj = new Matrix4f();
    private final Vector3f bsmLightDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f lastBsmSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private double bsmOriginX = 0.0;
    private double bsmOriginY = 0.0;
    private double bsmOriginZ = 0.0;
    private float bsmHalfExtentM = BSM_HALF_EXTENT_M;
    private int bsmTileIdx = 0;
    private boolean bsmForceFull = true;
    private boolean covForceFull = true;
    private boolean cloudPrepDoneOnce = false;
    private int covPhase = 0;
    private double lastCovCamX = Double.NaN;
    private double lastCovCamZ = Double.NaN;
    private double pendingCamX = 0.0;
    private double pendingCamZ = 0.0;
    private float lastPrepMeanCov = -1.0f;
    private float lastPrepRain = -1.0f;
    private float lastPrepThunder = -1.0f;
    private boolean hasBsmAnchor = false;
    private boolean bsmActive = false;

    // Absolute camera position in 0.5-block cells (block-fog world anchoring, double precision in Java)
    private int camCellX;
    private int camCellY;
    private int camCellZ;
    private float camFracCellX;
    private float camFracCellY;
    private float camFracCellZ;

    // cloud_prep.comp (zero push constants, bindings 0..6)
    private ComputePipeline cloudPrepPipeline;
    private StorageBufferDescriptor pVolParamsDesc;
    private StorageBufferDescriptor pAtmoParamsDesc;
    private StorageBufferDescriptor pWeatherParamsDesc;
    private ImageDescriptor pNoise2dDesc;
    private ImageDescriptor pWorleyBubblyDesc;
    private ImageDescriptor pOutCoverageDesc;
    private ImageDescriptor pOutBsmDesc;

    // cloud_raymarch.comp (16 B PC, bindings 0..15)
    private ComputePipeline cloudRaymarchPipeline;
    private StorageBufferDescriptor crVolParamsDesc;
    private StorageBufferDescriptor crAtmoParamsDesc;
    private StorageBufferDescriptor crWeatherParamsDesc;
    private ImageDescriptor crDepthDesc;
    private ImageDescriptor crCoverageMapDesc;
    private ImageDescriptor crNoise2dDesc;
    private ImageDescriptor crWorleyBubblyDesc;
    private ImageDescriptor crWorleySwirleyDesc;
    private ImageDescriptor crSkyViewDesc;
    private ImageDescriptor crTransDesc;
    private ImageDescriptor crBsmDesc;
    private ImageDescriptor crOutRawDesc;
    private ImageDescriptor crOutAuxDesc;
    private ImageDescriptor crSkyIrradianceDesc;
    private ImageDescriptor crStbnDesc;
    private StorageBufferDescriptor crTileFlagsDesc;

    // cloud_temporal_resolve.comp (16 B PC, bindings 0..10)
    private ComputePipeline cloudResolvePipeline;
    private StorageBufferDescriptor ctVolParamsDesc;
    private StorageBufferDescriptor ctAtmoParamsDesc;
    private StorageBufferDescriptor ctWeatherParamsDesc;
    private ImageDescriptor ctDepthDesc;
    private ImageDescriptor ctInRawDesc;
    private ImageDescriptor ctInAuxDesc;
    private ImageDescriptor ctInResolvedPrevDesc;
    private ImageDescriptor ctInMetaPrevDesc;
    private ImageDescriptor ctOutResolvedDesc;
    private ImageDescriptor ctOutMetaDesc;
    private StorageBufferDescriptor ctTileFlagsDesc;

    // froxel_inject.comp
    private ComputePipeline froxelInjectPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fShadowDesc;
    private ImageDescriptor fInFroxelDesc;
    private ImageDescriptor fOutFroxelDesc;
    private ImageDescriptor fVoxelOccDesc;
    private ImageDescriptor fShadowFarDesc;
    private AccelerationStructureDescriptor fTlasDesc;
    private ImageDescriptor fBeerShadowDesc;
    private StorageBufferDescriptor fAtmoParamsDesc;
    private StorageBufferDescriptor fEntityCapsulesDesc;
    private ImageDescriptor fSkyIrradianceDesc;
    private ImageDescriptor fTransDesc;
    private StorageBufferDescriptor fWeatherParamsDesc;
    private ImageDescriptor fStbnDesc;
    private StorageBufferDescriptor fSkyColumnsDesc;
    private boolean froxelPipelineRtEnabled = false;

    // froxel_raymarch.comp
    private ComputePipeline froxelRaymarchPipeline;
    private StorageBufferDescriptor rParamsDesc;
    private ImageDescriptor rInFroxelRawDesc;
    private ImageDescriptor rOutFroxelAccumDesc;

    private static final class CompositeDescriptors {
        final StorageBufferDescriptor paramsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        final ImageDescriptor depthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor albedoDesc = new ImageDescriptor(2, "sampler2D", "gAlbedo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor normalDesc = new ImageDescriptor(3, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor emissiveDesc = new ImageDescriptor(4, "sampler2D", "gEmissive", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor sunDesc = new ImageDescriptor(5, "sampler2D", "sunIrradiance", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor denoisedDesc = new ImageDescriptor(6, "sampler2D", "denoisedDirect", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor outDepthR32fDesc = new ImageDescriptor(7, "image2D", "outDepthR32f", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        final ImageDescriptor cloudDesc = new ImageDescriptor(8, "sampler2D", "cloudHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor froxelAccumDesc = new ImageDescriptor(9, "sampler3D", "froxelAccum", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor outHdrDesc = new ImageDescriptor(10, "image2D", "outHdrColor", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        final ImageDescriptor blockFogDesc = new ImageDescriptor(11, "sampler2D", "blockFogHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor voxelOccDesc = new ImageDescriptor(12, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor specularDesc = new ImageDescriptor(13, "sampler2D", "specularHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final StorageBufferDescriptor rippleGridDesc = new StorageBufferDescriptor(14, "RainRippleGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        final ImageDescriptor skyViewDesc = new ImageDescriptor(15, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor transDesc = new ImageDescriptor(16, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor aerialDesc = new ImageDescriptor(17, "sampler3D", "aerialPerspectiveLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor lunarDesc = new ImageDescriptor(18, "sampler2D", "lunarMap2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final StorageBufferDescriptor atmoParamsDesc = new StorageBufferDescriptor(19, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        final ImageDescriptor skyCloudEnvDesc = new ImageDescriptor(20, "sampler2D", "skyCloudEnvLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor outMotionDesc = new ImageDescriptor(21, "image2D", "outMotion", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        final ImageDescriptor cloudMetaDesc = new ImageDescriptor(22, "sampler2D", "cloudMeta", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final StorageBufferDescriptor weatherParamsDesc = new StorageBufferDescriptor(23, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        final StorageBufferDescriptor entityCapsulesDesc = new StorageBufferDescriptor(24, "EntityCapsulesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        final StorageBufferDescriptor voxelSkyColumnsDesc = new StorageBufferDescriptor(25, "VoxelSkyColumnBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        final ImageDescriptor denoisedGiHalfDesc = new ImageDescriptor(26, "sampler2D", "denoisedGiHalf", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        final ImageDescriptor puddleLutDesc = new ImageDescriptor(27, "sampler2D", "puddleLut", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    }

    // volumetric_composite.comp (3 cached variants:
    //   HYBRID_COMPOSITE_WET=0 clear dry Overworld,
    //   HYBRID_COMPOSITE_WET=1 rain/lightning Overworld (strips underwater/Nether/End/fogMode>=2),
    //   HYBRID_COMPOSITE_WET=2 full special (underwater/lava/powder-snow/blindness/darkness/Nether/End))
    private ComputePipeline compositePipeline;
    private ComputePipeline compositeRainPipeline;
    private ComputePipeline compositeDryPipeline;
    private CompositeDescriptors compositeFullDesc;
    private CompositeDescriptors compositeRainDesc;
    private CompositeDescriptors compositeDryDesc;

    // Pre-allocated zero-alloc barrier batches
    private final VulkanImage[] compositeWriteBatch = new VulkanImage[3];
    private final VulkanImage[] finalReadBatch = new VulkanImage[3];
    private final VulkanImage[] prepReadBatch = new VulkanImage[2];
    private final VulkanImage[] prepWriteBatch = new VulkanImage[2];
    private final VulkanImage[] singleImageBatch = new VulkanImage[1];

    private int ping = 0;
    private int lastCurrPing = 0;
    private int frameCounter = 0;
    private boolean hasHistory = false;
    private boolean prevUnderwater = false;
    private int prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private int prevFogMode = EnvironmentState.FOG_NONE;
    private boolean prevCloudsEnabled = true;
    private boolean pendingUnderwater = false;
    private int pendingActiveLightCount = 0;
    private int pendingActiveDynLightCount = 0;
    private int pendingDimensionMode = EnvironmentState.DIM_OVERWORLD;
    private int pendingFogMode = EnvironmentState.FOG_NONE;
    private boolean pendingCloudsEnabled = true;
    private boolean rippleGridActive = false;
    private float rainLevel = 0.0f;
    private int giSubOffsetPacked = 0;
    private final float[] envFogRgbScratch = new float[3];

    public void setActiveDynamicLightCount(int count) {
        this.pendingActiveDynLightCount = Math.max(0, count);
    }

    public void setGiSubOffsetPacked(int packed) {
        this.giSubOffsetPacked = packed & 3;
    }

    public void setRainRippleState(boolean rippleGridActive, float rainLevel) {
        this.rippleGridActive = rippleGridActive;
        this.rainLevel = Math.clamp(rainLevel, 0.0f, 1.0f);
    }

    public void setFrameContext(FrameLightingContext ctx) {
        this.frameContext = ctx;
    }

    public void init(int renderWidth, int renderHeight, int framesNum) {
        updateDimensions(renderWidth, renderHeight);
        createFroxelImages();
        createBsmImage();
        createPuddleLut();
        createScreenTargets();
        allocateParamsBuffers(framesNum);
        createPipelines();

        this.blockFog = new BlockFogManager();
        this.blockFog.init(this.renderWidth, this.renderHeight, framesNum);
    }

    private void updateDimensions(int w, int h) {
        this.renderWidth = Math.max(1, w);
        this.renderHeight = Math.max(1, h);
        this.giWidth = Math.max(1, this.renderWidth / 2);
        this.giHeight = Math.max(1, this.renderHeight / 2);
        updateCloudDimensions();
    }

    private void updateCloudDimensions() {
        HybridConfig.CloudQuality q = HybridConfig.CLOUD_QUALITY != null
                ? HybridConfig.CLOUD_QUALITY
                : HybridConfig.CloudQuality.BALANCED;
        this.allocatedCloudQuality = q;
        int checkerDim = Math.max(1, q.checkerDim);
        int targetW = Math.max(checkerDim, HybridResourceUtil.divUp(this.renderWidth, q.scaleDiv));
        int targetH = Math.max(checkerDim, HybridResourceUtil.divUp(this.renderHeight, q.scaleDiv));
        targetW = HybridResourceUtil.divUp(targetW, checkerDim) * checkerDim;
        targetH = HybridResourceUtil.divUp(targetH, checkerDim) * checkerDim;
        this.cloudTargetW = targetW;
        this.cloudTargetH = targetH;
        this.cloudRawW = Math.max(1, targetW / checkerDim);
        this.cloudRawH = Math.max(1, targetH / checkerDim);
    }

    private void createFroxelImages() {
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.createComputeTarget3D(
                    "Hybrid FroxelRaw_" + i, FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
        this.froxelAccum = HybridResourceUtil.createComputeTarget3D(
                "Hybrid FroxelAccum", FROXEL_X, FROXEL_Y, FROXEL_Z, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
    }

    private void createBsmImage() {
        this.beerShadowMap = VulkanImage.builder(BSM_DIM, BSM_DIM)
                .setName("Hybrid CloudBeerShadowMap")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.bsmInitialized = false;
        this.bsmForceFull = true;
        this.covForceFull = true;
        this.cloudPrepDoneOnce = false;
        this.hasBsmAnchor = false;
        this.bsmOriginX = 0.0;
        this.bsmOriginY = 0.0;
        this.bsmOriginZ = 0.0;
        this.bsmTileIdx = 0;
        this.covPhase = 0;
    }

    private void createPuddleLut() {
        this.puddleLut = VulkanImage.builder(PUDDLE_LUT_DIM, PUDDLE_LUT_DIM)
                .setName("Hybrid RainPuddleLut256")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(false)
                .createVulkanImage();
        this.puddleLutPixels = generatePuddleLutPixels();
        this.puddleLutUploaded = false;
    }

    private static float puddleFract(float x) {
        return x - (float) Math.floor(x);
    }

    private static float puddleHash21(float px, float py) {
        float qx = puddleFract((px + 17.31f) * 0.1031f);
        float qy = puddleFract((py + 41.17f) * 0.1030f);
        float d = qx * (qy + 33.33f) + qy * (qx + 33.33f);
        qx += d;
        qy += d;
        return puddleFract((qx + qy) * qx);
    }

    private static void puddleWetNoise2DGrad(float px, float py, float period, float[] out3) {
        float ix = (float) Math.floor(px);
        float iy = (float) Math.floor(py);
        float fx = px - ix;
        float fy = py - iy;
        float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
        float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
        float dux = 30.0f * fx * fx * (fx * (fx - 2.0f) + 1.0f);
        float duy = 30.0f * fy * fy * (fy * (fy - 2.0f) + 1.0f);
        float invPeriod = 1.0f / period;
        float i0x = ix - period * (float) Math.floor(ix * invPeriod);
        float i0y = iy - period * (float) Math.floor(iy * invPeriod);
        float ip1x = ix + 1.0f;
        float ip1y = iy + 1.0f;
        float i1x = ip1x - period * (float) Math.floor(ip1x * invPeriod);
        float i1y = ip1y - period * (float) Math.floor(ip1y * invPeriod);
        float a = puddleHash21(i0x, i0y);
        float b = puddleHash21(i1x, i0y);
        float c = puddleHash21(i0x, i1y);
        float d = puddleHash21(i1x, i1y);
        float k1 = b - a;
        float k2 = c - a;
        float k3 = a - b - c + d;
        out3[0] = a + k1 * ux + k2 * uy + k3 * ux * uy;
        out3[1] = (k1 + k3 * uy) * dux;
        out3[2] = (k2 + k3 * ux) * duy;
    }

    /**
     * Generates the 256x256 RGBA16F tileable puddle LUT over {@code [0, 32.0)^2} blocks.
     * Frequencies {@code 64/1024, 96/1024, 224/1024, 480/1024} have exact integer lattice periods
     * {@code 2, 3, 7, 15} over 32 blocks, guaranteeing seamless C2 tiling under {@code REPEAT} + {@code LINEAR}.
     */
    private static short[] generatePuddleLutPixels() {
        short[] rgba = new short[PUDDLE_LUT_DIM * PUDDLE_LUT_DIM * 4];
        final float sWarp = 64.0f / 1024.0f; // 2 cycles / 32 blocks
        final float s1 = 96.0f / 1024.0f;    // 3 cycles / 32 blocks
        final float s2 = 224.0f / 1024.0f;   // 7 cycles / 32 blocks
        final float s3 = 480.0f / 1024.0f;   // 15 cycles / 32 blocks
        final float step = PUDDLE_LUT_PERIOD_BLOCKS / (float) PUDDLE_LUT_DIM;
        final float invGradScale = 0.5f / PUDDLE_LUT_GRAD_SCALE;
        final short oneHalf = Float.floatToFloat16(1.0f);
        float[] wx = new float[3];
        float[] wz = new float[3];
        float[] n1 = new float[3];
        float[] n2 = new float[3];
        float[] n3 = new float[3];

        for (int iy = 0; iy < PUDDLE_LUT_DIM; iy++) {
            float wzBlock = (iy + 0.5f) * step;
            int rowOff = iy * PUDDLE_LUT_DIM * 4;
            for (int ix = 0; ix < PUDDLE_LUT_DIM; ix++) {
                float wxBlock = (ix + 0.5f) * step;

                puddleWetNoise2DGrad(wxBlock * sWarp + 11.0f, wzBlock * sWarp + 3.0f, 2.0f, wx);
                puddleWetNoise2DGrad(wxBlock * sWarp + 37.0f, wzBlock * sWarp + 29.0f, 2.0f, wz);
                float px = wxBlock + (wx[0] - 0.5f) * 3.5f;
                float pz = wzBlock + (wz[0] - 0.5f) * 3.5f;

                puddleWetNoise2DGrad(px * s1, pz * s1, 3.0f, n1);
                puddleWetNoise2DGrad(px * s2 + 17.0f, pz * s2 + 41.0f, 7.0f, n2);
                puddleWetNoise2DGrad(px * s3 + 61.0f, pz * s3 + 13.0f, 15.0f, n3);

                float val = Math.clamp(n1[0] * 0.55f + n2[0] * 0.30f + n3[0] * 0.15f, 0.0f, 1.0f);
                float gradPx = n1[1] * (0.55f * s1) + n2[1] * (0.30f * s2) + n3[1] * (0.15f * s3);
                float gradPz = n1[2] * (0.55f * s1) + n2[2] * (0.30f * s2) + n3[2] * (0.15f * s3);
                float gradWx = gradPx + (gradPx * wx[1] + gradPz * wz[1]) * (3.5f * sWarp);
                float gradWz = gradPz + (gradPx * wx[2] + gradPz * wz[2]) * (3.5f * sWarp);

                float encGx = Math.clamp(gradWx * invGradScale + 0.5f, 0.0f, 1.0f);
                float encGz = Math.clamp(gradWz * invGradScale + 0.5f, 0.0f, 1.0f);

                int o = rowOff + ix * 4;
                rgba[o]     = Float.floatToFloat16(val);
                rgba[o + 1] = Float.floatToFloat16(encGx);
                rgba[o + 2] = Float.floatToFloat16(encGz);
                rgba[o + 3] = oneHalf;
            }
        }
        return rgba;
    }

    private void uploadPuddleLut(VkCommandBuffer cmd) {
        if (this.puddleLut == null || this.puddleLutPixels == null || cmd == null) {
            return;
        }
        int shortCount = PUDDLE_LUT_DIM * PUDDLE_LUT_DIM * 4;
        long byteSize = (long) shortCount * 2L;
        StagingBuffer staging = new StagingBuffer(byteSize);
        ShortBuffer dst = MemoryUtil.memShortBuffer(staging.getDataPtr(), shortCount);
        dst.put(0, this.puddleLutPixels, 0, shortCount);

        try (MemoryStack stack = stackPush()) {
            VkImageMemoryBarrier2KHR.Buffer toDst = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VkImageMemoryBarrier2 b0 = toDst.get(0);
            b0.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR)
                    .srcAccessMask(0L)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .oldLayout(VK_IMAGE_LAYOUT_UNDEFINED)
                    .newLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(this.puddleLut.getId());
            b0.subresourceRange()
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            VkDependencyInfoKHR dep0 = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toDst);
            vkCmdPipelineBarrier2KHR(cmd, dep0);

            ImageUtil.copyBufferToImageCmd(
                    stack, cmd, staging.getId(), this.puddleLut.getId(),
                    0, 0, PUDDLE_LUT_DIM, PUDDLE_LUT_DIM, 0, 0, 0, PUDDLE_LUT_DIM, PUDDLE_LUT_DIM
            );

            VkImageMemoryBarrier2KHR.Buffer toRead = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VkImageMemoryBarrier2 b1 = toRead.get(0);
            b1.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .oldLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                    .newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(this.puddleLut.getId());
            b1.subresourceRange()
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            VkDependencyInfoKHR dep1 = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toRead);
            vkCmdPipelineBarrier2KHR(cmd, dep1);
            this.puddleLut.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } finally {
            staging.scheduleFree();
        }
        this.puddleLutUploaded = true;
        this.puddleLutPixels = null;
    }

    private void createCloudTargets() {
        this.cloudRawCurr = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudRawCurr", this.cloudRawW, this.cloudRawH, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.cloudAuxCurr = HybridResourceUtil.createComputeTarget2D(
                "Hybrid CloudAuxCurr", this.cloudRawW, this.cloudRawH, VK_FORMAT_R16G16_SFLOAT, false, true);
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid CloudResolved_" + i, this.cloudTargetW, this.cloudTargetH, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
            this.cloudMeta[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid CloudMeta_" + i, this.cloudTargetW, this.cloudTargetH, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        }
        this.ping = 0;
        this.lastCurrPing = 0;
        this.hasHistory = false;
    }

    private void createScreenTargets() {
        createCloudTargets();
        this.hdrColor = VulkanImage.builder(this.renderWidth, this.renderHeight)
                .setName("Hybrid HdrColor")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.hdrColorReady = false;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid VolumetricParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        // 1. cloud_prep.comp (16 B PC, bindings 0..6)
        this.pVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.pNoise2dDesc = new ImageDescriptor(3, "sampler2D", "cloudNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.pOutCoverageDesc = new ImageDescriptor(4, "image2D", "outCoverageMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.pOutBsmDesc = new ImageDescriptor(5, "image2D", "outBeerShadowMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.pWorleyBubblyDesc = new ImageDescriptor(6, "sampler3D", "worleyBubbly3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.cloudPrepPipeline = ComputePipeline.builder("cloud_prep")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_prep.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.pVolParamsDesc)
                .addStorageBuffer(this.pAtmoParamsDesc)
                .addStorageBuffer(this.pWeatherParamsDesc)
                .addImageDescriptor(this.pNoise2dDesc)
                .addImageDescriptor(this.pOutCoverageDesc)
                .addImageDescriptor(this.pOutBsmDesc)
                .addImageDescriptor(this.pWorleyBubblyDesc)
                .build();

        // 2. cloud_raymarch.comp (16 B PC, bindings 0..15)
        this.crVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.crDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crCoverageMapDesc = new ImageDescriptor(4, "sampler2D", "cloudCoverageMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crNoise2dDesc = new ImageDescriptor(5, "sampler2D", "cloudNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crWorleyBubblyDesc = new ImageDescriptor(6, "sampler3D", "worleyBubbly3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crWorleySwirleyDesc = new ImageDescriptor(7, "sampler3D", "worleySwirley3D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crSkyViewDesc = new ImageDescriptor(8, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crTransDesc = new ImageDescriptor(9, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crBsmDesc = new ImageDescriptor(10, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crOutRawDesc = new ImageDescriptor(11, "image2D", "outCloudRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.crOutAuxDesc = new ImageDescriptor(12, "image2D", "outCloudAux", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.crSkyIrradianceDesc = new ImageDescriptor(13, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crStbnDesc = new ImageDescriptor(14, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.crTileFlagsDesc = new StorageBufferDescriptor(15, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.cloudRaymarchPipeline = ComputePipeline.builder("cloud_raymarch")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_raymarch.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.crVolParamsDesc)
                .addStorageBuffer(this.crAtmoParamsDesc)
                .addStorageBuffer(this.crWeatherParamsDesc)
                .addImageDescriptor(this.crDepthDesc)
                .addImageDescriptor(this.crCoverageMapDesc)
                .addImageDescriptor(this.crNoise2dDesc)
                .addImageDescriptor(this.crWorleyBubblyDesc)
                .addImageDescriptor(this.crWorleySwirleyDesc)
                .addImageDescriptor(this.crSkyViewDesc)
                .addImageDescriptor(this.crTransDesc)
                .addImageDescriptor(this.crBsmDesc)
                .addImageDescriptor(this.crOutRawDesc)
                .addImageDescriptor(this.crOutAuxDesc)
                .addImageDescriptor(this.crSkyIrradianceDesc)
                .addImageDescriptor(this.crStbnDesc)
                .addStorageBuffer(this.crTileFlagsDesc)
                .build();

        // 3. cloud_temporal_resolve.comp (16 B PC, bindings 0..10)
        this.ctVolParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctAtmoParamsDesc = new StorageBufferDescriptor(1, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctWeatherParamsDesc = new StorageBufferDescriptor(2, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.ctDepthDesc = new ImageDescriptor(3, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInRawDesc = new ImageDescriptor(4, "sampler2D", "inCloudRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInAuxDesc = new ImageDescriptor(5, "sampler2D", "inCloudAux", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInResolvedPrevDesc = new ImageDescriptor(6, "sampler2D", "inCloudResolvedPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctInMetaPrevDesc = new ImageDescriptor(7, "sampler2D", "inCloudMetaPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.ctOutResolvedDesc = new ImageDescriptor(8, "image2D", "outCloudResolved", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.ctOutMetaDesc = new ImageDescriptor(9, "image2D", "outCloudMeta", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.ctTileFlagsDesc = new StorageBufferDescriptor(10, "SpecTileFlagsBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        this.cloudResolvePipeline = ComputePipeline.builder("cloud_temporal_resolve")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/cloud_temporal_resolve.comp")
                .setPushConstantSize(16)
                .addStorageBuffer(this.ctVolParamsDesc)
                .addStorageBuffer(this.ctAtmoParamsDesc)
                .addStorageBuffer(this.ctWeatherParamsDesc)
                .addImageDescriptor(this.ctDepthDesc)
                .addImageDescriptor(this.ctInRawDesc)
                .addImageDescriptor(this.ctInAuxDesc)
                .addImageDescriptor(this.ctInResolvedPrevDesc)
                .addImageDescriptor(this.ctInMetaPrevDesc)
                .addImageDescriptor(this.ctOutResolvedDesc)
                .addImageDescriptor(this.ctOutMetaDesc)
                .addStorageBuffer(this.ctTileFlagsDesc)
                .build();

        buildFroxelInjectPipeline();

        this.rParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.rInFroxelRawDesc = new ImageDescriptor(1, "sampler3D", "inFroxelRaw", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.rOutFroxelAccumDesc = new ImageDescriptor(2, "image3D", "outFroxelAccum", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.froxelRaymarchPipeline = ComputePipeline.builder("froxel_raymarch")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_raymarch.comp")
                .addStorageBuffer(this.rParamsDesc)
                .addImageDescriptor(this.rInFroxelRawDesc)
                .addImageDescriptor(this.rOutFroxelAccumDesc)
                .build();

        this.compositeFullDesc = new CompositeDescriptors();
        this.compositePipeline = buildCompositePipeline("volumetric_composite", "2", this.compositeFullDesc);
        this.compositeRainDesc = new CompositeDescriptors();
        this.compositeRainPipeline = buildCompositePipeline("volumetric_composite_rain", "1", this.compositeRainDesc);
        this.compositeDryDesc = new CompositeDescriptors();
        this.compositeDryPipeline = buildCompositePipeline("volumetric_composite_dry", "0", this.compositeDryDesc);
    }

    private ComputePipeline buildCompositePipeline(String name, String wetDefine, CompositeDescriptors d) {
        return ComputePipeline.builder(name)
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/volumetric_composite.comp")
                .setShaderDefines(Map.of("HYBRID_COMPOSITE_WET", wetDefine))
                .addStorageBuffer(d.paramsDesc)
                .addImageDescriptor(d.depthDesc)
                .addImageDescriptor(d.albedoDesc)
                .addImageDescriptor(d.normalDesc)
                .addImageDescriptor(d.emissiveDesc)
                .addImageDescriptor(d.sunDesc)
                .addImageDescriptor(d.denoisedDesc)
                .addImageDescriptor(d.outDepthR32fDesc)
                .addImageDescriptor(d.cloudDesc)
                .addImageDescriptor(d.froxelAccumDesc)
                .addImageDescriptor(d.blockFogDesc)
                .addImageDescriptor(d.voxelOccDesc)
                .addImageDescriptor(d.specularDesc)
                .addStorageBuffer(d.rippleGridDesc)
                .addImageDescriptor(d.skyViewDesc)
                .addImageDescriptor(d.transDesc)
                .addImageDescriptor(d.aerialDesc)
                .addImageDescriptor(d.lunarDesc)
                .addStorageBuffer(d.atmoParamsDesc)
                .addImageDescriptor(d.skyCloudEnvDesc)
                .addImageDescriptor(d.outMotionDesc)
                .addImageDescriptor(d.cloudMetaDesc)
                .addStorageBuffer(d.weatherParamsDesc)
                .addStorageBuffer(d.entityCapsulesDesc)
                .addStorageBuffer(d.voxelSkyColumnsDesc)
                .addImageDescriptor(d.denoisedGiHalfDesc)
                .addImageDescriptor(d.puddleLutDesc)
                .addImageDescriptor(d.outHdrDesc)
                .build();
    }

    private void buildFroxelInjectPipeline() {
        this.froxelInjectPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelInjectPipeline);
        boolean useRt = HybridConfig.isRtActive();
        this.froxelPipelineRtEnabled = useRt;

        this.fParamsDesc = new StorageBufferDescriptor(0, "VolumetricParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fShadowDesc = new ImageDescriptor(1, "sampler2D", "shadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fInFroxelDesc = new ImageDescriptor(2, "sampler3D", "inFroxelPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutFroxelDesc = new ImageDescriptor(3, "image3D", "outFroxelRaw", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.fVoxelOccDesc = new ImageDescriptor(4, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fShadowFarDesc = new ImageDescriptor(5, "sampler2D", "shadowMapFar", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fBeerShadowDesc = new ImageDescriptor(7, "sampler2D", "beerShadowMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fAtmoParamsDesc = new StorageBufferDescriptor(9, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fEntityCapsulesDesc = new StorageBufferDescriptor(10, "EntityCapsulesBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fSkyIrradianceDesc = new ImageDescriptor(11, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fTransDesc = new ImageDescriptor(12, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fWeatherParamsDesc = new StorageBufferDescriptor(13, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fStbnDesc = new ImageDescriptor(14, "sampler3D", "stbnTex", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fSkyColumnsDesc = new StorageBufferDescriptor(15, "VoxelSkyColumnBuf", VK_SHADER_STAGE_COMPUTE_BIT);

        ComputePipeline.Builder builder = ComputePipeline.builder("froxel_inject")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/froxel_inject.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fShadowDesc)
                .addImageDescriptor(this.fInFroxelDesc)
                .addImageDescriptor(this.fOutFroxelDesc)
                .addImageDescriptor(this.fVoxelOccDesc)
                .addImageDescriptor(this.fShadowFarDesc)
                .addImageDescriptor(this.fBeerShadowDesc)
                .addStorageBuffer(this.fAtmoParamsDesc)
                .addStorageBuffer(this.fEntityCapsulesDesc)
                .addImageDescriptor(this.fSkyIrradianceDesc)
                .addImageDescriptor(this.fTransDesc)
                .addStorageBuffer(this.fWeatherParamsDesc)
                .addImageDescriptor(this.fStbnDesc)
                .addStorageBuffer(this.fSkyColumnsDesc);
        if (useRt) {
            this.fTlasDesc = new AccelerationStructureDescriptor(6, "tlas", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addAccelerationStructure(this.fTlasDesc);
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "1"));
        } else {
            this.fTlasDesc = null;
            builder.setShaderDefines(Map.of("HYBRID_USE_RT", "0"));
        }
        this.froxelInjectPipeline = builder.build();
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
        if (this.blockFog != null) {
            this.blockFog.resize(this.renderWidth, this.renderHeight);
        }
    }

    /**
     * Recreates ONLY the cloud screen targets when {@link HybridConfig#CLOUD_QUALITY} changes,
     * leaving froxel buffers, {@code beerShadowMap}, {@code hdrColor}, and {@code blockFog} intact.
     */
    public void resizeClouds() {
        freeCloudTargets();
        updateCloudDimensions();
        createCloudTargets();
        this.bsmForceFull = true;
        this.covForceFull = true;
        this.cloudPrepDoneOnce = false;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.blockFog != null) {
            this.blockFog.recreateForFrames(newFramesNum);
        }
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        resetHistory(true);
    }

    public void resetHistory(boolean resetBlockFog) {
        this.hasHistory = false;
        this.hdrColorReady = false;
        this.prevUnderwater = false;
        this.prevDimensionMode = EnvironmentState.DIM_OVERWORLD;
        this.prevFogMode = EnvironmentState.FOG_NONE;
        this.prevCloudsEnabled = true;
        this.ping = 0;
        this.lastCurrPing = 0;
        this.frameCounter = 0;
        this.bsmForceFull = true;
        this.covForceFull = true;
        this.cloudPrepDoneOnce = false;
        this.hasBsmAnchor = false;
        this.bsmOriginX = 0.0;
        this.bsmOriginY = 0.0;
        this.bsmOriginZ = 0.0;
        this.bsmTileIdx = 0;
        this.covPhase = 0;
        this.lastCovCamX = Double.NaN;
        this.lastCovCamZ = Double.NaN;
        this.lastPrepMeanCov = -1.0f;
        this.lastPrepRain = -1.0f;
        this.lastPrepThunder = -1.0f;
        if (resetBlockFog && this.blockFog != null) {
            this.blockFog.resetHistory();
        }
    }

    /**
     * Computes the snapped camera-relative Beer Shadow Map orthographic VP matrix prior to
     * {@link AtmosphereManager#prepareParams}.
     */
    public void updateCloudShadowParams(double camX, double camY, double camZ, ShadowMap shadowMap) {
        Minecraft mc = Minecraft.getInstance();
        int dimMode = (this.frameContext != null)
                ? this.frameContext.dimMode
                : EnvironmentState.getDimensionMode(mc != null ? mc.level : null);
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean cloudsEnabled = hasSkyLight && (mc == null || mc.options == null || mc.options.getCloudsType() != CloudStatus.OFF);

        this.bsmHalfExtentM = BSM_HALF_EXTENT_M;
        if (!HybridConfig.CLOUD_SHADOWS_ENABLED || !hasSkyLight || !cloudsEnabled || shadowMap == null) {
            this.bsmActive = false;
            this.cloudShadowVP.identity();
            return;
        }

        CelestialState celestial = (this.frameContext != null && this.frameContext.celestial != null)
                ? this.frameContext.celestial
                : shadowMap.getCelestialState();
        Vector3f srcDir;
        if (celestial != null) {
            srcDir = celestial.isMoonActive() ? celestial.getVisualMoonDir() : celestial.getVisualSunDir();
        } else {
            srcDir = shadowMap.getSunDirection();
        }
        if (srcDir != null) {
            this.bsmLightDir.set(srcDir);
        } else {
            this.bsmLightDir.set(0.0f, 1.0f, 0.0f);
        }
        float lenSq = this.bsmLightDir.lengthSquared();
        if (!Float.isFinite(lenSq) || lenSq < 1.0e-6f) {
            this.bsmLightDir.set(0.0f, 1.0f, 0.0f);
        } else {
            this.bsmLightDir.mul((float) (1.0 / Math.sqrt(lenSq)));
        }
        if (this.bsmLightDir.y < BSM_MIN_LIGHT_Y) {
            float horizLen = (float) Math.sqrt(
                    this.bsmLightDir.x * this.bsmLightDir.x + this.bsmLightDir.z * this.bsmLightDir.z);
            float targetHoriz = (float) Math.sqrt(1.0f - BSM_MIN_LIGHT_Y * BSM_MIN_LIGHT_Y);
            if (horizLen > 1.0e-6f) {
                float scale = targetHoriz / horizLen;
                this.bsmLightDir.x *= scale;
                this.bsmLightDir.z *= scale;
                this.bsmLightDir.y = BSM_MIN_LIGHT_Y;
            } else {
                this.bsmLightDir.set(targetHoriz, BSM_MIN_LIGHT_Y, 0.0f);
            }
        }

        double snapX = Math.floor(camX / BSM_ANCHOR_SNAP_M) * BSM_ANCHOR_SNAP_M;
        double snapY = Math.min(
                Math.floor(camY / BSM_ANCHOR_SNAP_M) * BSM_ANCHOR_SNAP_M,
                (double) WeatherSimulationManager.CLOUD_SEA_LEVEL_Y
        );
        double snapZ = Math.floor(camZ / BSM_ANCHOR_SNAP_M) * BSM_ANCHOR_SNAP_M;
        boolean anchorMoved = !this.hasBsmAnchor
                || Math.abs(snapX - this.bsmOriginX) >= BSM_ANCHOR_SNAP_M
                || Math.abs(snapY - this.bsmOriginY) >= BSM_ANCHOR_SNAP_M
                || Math.abs(snapZ - this.bsmOriginZ) >= BSM_ANCHOR_SNAP_M;
        boolean sunChanged = !this.hasBsmAnchor
                || this.bsmLightDir.dot(this.lastBsmSunDir) < BSM_SUN_DOT_REBUILD;

        if (anchorMoved || sunChanged) {
            this.bsmOriginX = snapX;
            this.bsmOriginY = snapY;
            this.bsmOriginZ = snapZ;
            this.lastBsmSunDir.set(this.bsmLightDir);
            this.bsmForceFull = true;
            this.hasBsmAnchor = true;
        }

        float anchorRelX = (float) (this.bsmOriginX - camX);
        float anchorRelY = (float) (this.bsmOriginY - camY);
        float anchorRelZ = (float) (this.bsmOriginZ - camZ);

        // Use up=(0,1,0) (fallback (0,0,1) near zenith) and scale ortho Y by max(L.y, 0.22f)
        // so ground-plane BSM texels remain square/isotropic across all sun elevations (0 oblique stretch).
        float upY = (this.bsmLightDir.y > 0.99f) ? 0.0f : 1.0f;
        float upZ = (this.bsmLightDir.y > 0.99f) ? 1.0f : 0.0f;
        float halfY = BSM_HALF_EXTENT_M * Math.max(this.bsmLightDir.y, 0.22f);
        this.bsmView.identity()
                .lookAlong(-this.bsmLightDir.x, -this.bsmLightDir.y, -this.bsmLightDir.z, 0.0f, upY, upZ)
                .translate(-anchorRelX, -anchorRelY, -anchorRelZ);
        this.bsmProj.identity()
                .ortho(-BSM_HALF_EXTENT_M, BSM_HALF_EXTENT_M, -halfY, halfY, -BSM_Z_RANGE, BSM_Z_RANGE, true);
        this.bsmProj.mul(this.bsmView, this.cloudShadowVP);
        this.bsmActive = true;
    }

    /**
     * Writes {@code VolumetricParams} for this frame, handles history invalidations, ensures
     * {@code beerShadowMap} is initialized to valid transmittance, and runs
     * {@link BlockFogManager#prepareClearIfNeeded}.
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cameraCut,
            float eyeSkyLight
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null || lightGrid == null) {
            return false;
        }
        this.frameRtManager = rtManager;

        Minecraft mc = Minecraft.getInstance();
        int dimMode;
        int fogMode;
        float nightVisionScale;
        float renderDistanceBlocks;
        float envR;
        float envG;
        float envB;
        if (this.frameContext != null) {
            dimMode = this.frameContext.dimMode;
            fogMode = this.frameContext.fogMode;
            nightVisionScale = this.frameContext.nightVisionScale;
            envR = this.frameContext.envFogRgb[0];
            envG = this.frameContext.envFogRgb[1];
            envB = this.frameContext.envFogRgb[2];
            renderDistanceBlocks = this.frameContext.renderDistanceBlocks;
        } else {
            ClientLevel level = mc != null ? mc.level : null;
            dimMode = EnvironmentState.getDimensionMode(level);
            fogMode = EnvironmentState.getFogMode(mc);
            nightVisionScale = EnvironmentState.getNightVisionScale(mc);
            EnvironmentState.readEnvFogColor(dimMode, this.envFogRgbScratch);
            envR = this.envFogRgbScratch[0];
            envG = this.envFogRgbScratch[1];
            envB = this.envFogRgbScratch[2];
            renderDistanceBlocks = (mc != null && mc.options != null)
                    ? (mc.options.getEffectiveRenderDistance() * 16.0f)
                    : 256.0f;
        }
        boolean hasSkyLight = (dimMode == EnvironmentState.DIM_OVERWORLD);
        boolean isUnderwater = (this.frameContext != null)
                ? this.frameContext.isUnderwater
                : EnvironmentState.isCameraInWater(mc);
        boolean cloudsEnabled = hasSkyLight && (mc == null || mc.options == null || mc.options.getCloudsType() != CloudStatus.OFF);

        if (cameraCut || isUnderwater != this.prevUnderwater
                || dimMode != this.prevDimensionMode
                || fogMode != this.prevFogMode
                || cloudsEnabled != this.prevCloudsEnabled) {
            this.hasHistory = false;
            this.bsmForceFull = true;
            this.covForceFull = true;
        }

        this.pendingUnderwater = isUnderwater;
        this.pendingActiveLightCount = lightGrid.getActiveLightCount();
        this.pendingDimensionMode = dimMode;
        this.pendingFogMode = fogMode;
        this.pendingCloudsEnabled = cloudsEnabled;
        this.pendingCamX = camX;
        this.pendingCamZ = camZ;

        updateCameraCells(camX, camY, camZ);

        writeParams(paramsBuf, shadowMap, voxelWorld, lightGrid, rtManager,
                invCurrMVP, prevUnjitteredVP, cameraDelta,
                camX, camY, camZ, timeSec, isUnderwater, dimMode, fogMode, cloudsEnabled,
                nightVisionScale, eyeSkyLight, renderDistanceBlocks, envR, envG, envB);

        if (cmd != null) {
            SharedDummyResources.ensureCleared(cmd);
            if (!this.bsmInitialized && this.beerShadowMap != null) {
                try (MemoryStack stack = stackPush()) {
                    clearImageColor(stack, cmd, this.beerShadowMap, 1.0f, 1.0f, 1.0f, 1.0f);
                    this.bsmInitialized = true;
                }
            }
            if (!this.puddleLutUploaded && this.puddleLut != null && this.puddleLutPixels != null) {
                uploadPuddleLut(cmd);
            }
        }

        if (this.blockFog != null) {
            this.blockFog.prepareClearIfNeeded(cmd, this.camCellX, this.camCellY, this.camCellZ);
        }
        return true;
    }

    /**
     * Pre-Window A sub-batch: runs unified {@code cloud_prep.comp} ({@code 64x64} WGs of {@code 16x16}
     * threads, {@code 12x12} output tile + 2-texel SMEM apron seamless 5x5 Gaussian blur) writing
     * {@code cloudCoverageMap} ({@code 512x512 R16F}) and full un-amortized {@code beerShadowMap}
     * ({@code 768x768 RGBA8_UNORM}).
     * Leaves both targets in {@code GENERAL} so {@link AtmosphereManager#dispatchPreWindowAEnv}
     * immediately transitions them to {@code SHADER_READ_ONLY_OPTIMAL} with {@code readInFragment = true}
     * in one batched barrier.
     */
    public void dispatchCloudPrep(
            MemoryStack stack,
            VkCommandBuffer cmd,
            int frameIndex,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        if (this.beerShadowMap == null || this.cloudPrepPipeline == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        VulkanImage coverageMap = weatherMgr.getCloudCoverageMap();
        VulkanImage noise2d = weatherMgr.getCloudNoise2D();
        VulkanImage worleyBubbly = weatherMgr.getWorleyBubbly3D();
        if (volBuf == null || atmoBuf == null || weatherBuf == null || coverageMap == null
                || noise2d == null || worleyBubbly == null) {
            return;
        }

        float meanCov = weatherMgr.getMeanCloudCoverage();
        float curRain = (this.frameContext != null) ? this.frameContext.rainLevel : this.rainLevel;
        float curThunder = (this.frameContext != null) ? this.frameContext.thunderLevel : 0.0f;
        boolean weatherChanged = this.lastPrepMeanCov < 0.0f
                || Math.abs(meanCov - this.lastPrepMeanCov) > 0.02f
                || Math.abs(curRain - this.lastPrepRain) > 0.02f
                || Math.abs(curThunder - this.lastPrepThunder) > 0.02f;
        if (weatherChanged) {
            this.bsmForceFull = true;
            this.covForceFull = true;
            this.lastPrepMeanCov = meanCov;
            this.lastPrepRain = curRain;
            this.lastPrepThunder = curThunder;
        }
        boolean covCamMoved = !Double.isFinite(this.lastCovCamX)
                || Math.abs(this.pendingCamX - this.lastCovCamX) > 1.5
                || Math.abs(this.pendingCamZ - this.lastCovCamZ) > 1.5;
        if (covCamMoved) {
            this.covForceFull = true;
        }

        // Wave 3B / 4D / P6C BSM cadence polish: run full un-amortized 768x768 seamless 5x5 SMEM BSM
        // immediately on sun jump (>0.3 deg), anchor snap, weather change, or world reset, and at
        // 3-frame daytime / 6-frame nighttime cadence for cloud wind drift. Decouple covCamMoved
        // (1.5m walk) from 768x768 BSM: when !bsmDirty && !cadenceHit, dispatch 32x32 WGs with
        // bsmMode = 1 (coverage-only) instead of 64x64 full BSM.
        boolean bsmDirty = this.bsmForceFull || !this.cloudPrepDoneOnce;
        boolean covDirty = this.covForceFull || !this.cloudPrepDoneOnce;
        CelestialState celestial = (this.frameContext != null) ? this.frameContext.celestial : null;
        int bsmCadence = (celestial != null && celestial.isMoonActive())
                ? BSM_CADENCE_FRAMES_NIGHT
                : BSM_CADENCE_FRAMES;
        boolean cadenceHit = (this.frameCounter % bsmCadence) == 0;
        boolean runBsm = bsmDirty || cadenceHit;
        if (!runBsm && !covDirty) {
            if (coverageMap.getCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                    || this.beerShadowMap.getCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                this.prepWriteBatch[0] = coverageMap;
                this.prepWriteBatch[1] = this.beerShadowMap;
                VulkanImage.batchTransitionToShaderRead(stack, cmd, this.prepWriteBatch);
            }
            return;
        }

        this.prepReadBatch[0] = noise2d;
        this.prepReadBatch[1] = worleyBubbly;
        this.prepWriteBatch[0] = coverageMap;
        this.prepWriteBatch[1] = this.beerShadowMap;
        VulkanImage.batchTransitionToCompute(stack, cmd, this.prepReadBatch, this.prepWriteBatch);

        this.pVolParamsDesc.setBuffer(volBuf);
        this.pAtmoParamsDesc.setBuffer(atmoBuf);
        this.pWeatherParamsDesc.setBuffer(weatherBuf);
        this.pNoise2dDesc.setImage(noise2d);
        this.pOutCoverageDesc.setImage(coverageMap);
        this.pOutBsmDesc.setImage(this.beerShadowMap);
        this.pWorleyBubblyDesc.setImage(worleyBubbly);

        int bsmMode = runBsm ? 0 : 1; // 0 = full 768x768 BSM; 1 = coverage-only skip Task B
        int bsmPhase = 0;
        int covMode = 0; // Full 512x512 coverage
        int covPhaseCur = 0;

        int covWgX = HybridResourceUtil.divUp(WeatherSimulationManager.COVERAGE_MAP_DIM, 16);
        int covWgY = HybridResourceUtil.divUp(WeatherSimulationManager.COVERAGE_MAP_DIM, 16);
        int gx = runBsm ? Math.max(HybridResourceUtil.divUp(BSM_DIM, BSM_TILE_OUT_DIM), covWgX) : covWgX;
        int gy = runBsm ? Math.max(HybridResourceUtil.divUp(BSM_DIM, BSM_TILE_OUT_DIM), covWgY) : covWgY;

        this.cloudPrepPipeline.bind(cmd, frameIndex);
        this.cloudPrepPipeline.pushConstantsInt4(cmd, bsmMode, bsmPhase, covMode, covPhaseCur);
        this.cloudPrepPipeline.dispatch(cmd, gx, gy, 1);

        this.cloudPrepDoneOnce = true;
        if (runBsm) {
            this.bsmForceFull = false;
            this.bsmTileIdx = 0;
        }
        this.covForceFull = false;
        this.covPhase = 0;
        this.lastCovCamX = this.pendingCamX;
        this.lastCovCamZ = this.pendingCamZ;
    }

    /**
     * Window A: dispatches volumetric cloud raymarching into {@code cloudRawCurr} &amp;
     * {@code cloudAuxCurr}. Caller owns layout transitions via Window A/B batches.
     */
    public void dispatchCloudRaymarchWindowA(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        dispatchCloudRaymarchWindowA(cmd, frameIndex, gbuffer, weatherMgr, atmoMgr, null);
    }

    public void dispatchCloudRaymarchWindowA(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg
    ) {
        dispatchCloudRaymarchWindowA(cmd, frameIndex, gbuffer, weatherMgr, atmoMgr, beerShadowImg, null, null);
    }

    public void dispatchCloudRaymarchWindowA(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg,
            VulkanImage stbn3D,
            StorageBuffer specTileFlags
    ) {
        if (this.cloudRaymarchPipeline == null || gbuffer == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        if (volBuf == null || atmoBuf == null || weatherBuf == null) {
            return;
        }

        SharedDummyResources.ensureCleared(cmd);
        VulkanImage bsmImg = (beerShadowImg != null)
                ? beerShadowImg
                : ((this.bsmActive && this.beerShadowMap != null)
                        ? this.beerShadowMap
                        : (atmoMgr.getDummyWhiteBsm() != null
                                ? atmoMgr.getDummyWhiteBsm()
                                : SharedDummyResources.getWhite2D()));

        VulkanImage skyIrrImg = (atmoMgr.getSkyIrradianceLUT() != null)
                ? atmoMgr.getSkyIrradianceLUT()
                : SharedDummyResources.getBlack2D();
        boolean hasTileFlags = (specTileFlags != null);

        this.crVolParamsDesc.setBuffer(volBuf);
        this.crAtmoParamsDesc.setBuffer(atmoBuf);
        this.crWeatherParamsDesc.setBuffer(weatherBuf);
        this.crDepthDesc.setImage(gbuffer.getDepth());
        this.crCoverageMapDesc.setImage(weatherMgr.getCloudCoverageMap());
        this.crNoise2dDesc.setImage(weatherMgr.getCloudNoise2D());
        this.crWorleyBubblyDesc.setImage(weatherMgr.getWorleyBubbly3D());
        this.crWorleySwirleyDesc.setImage(weatherMgr.getWorleySwirley3D());
        this.crSkyViewDesc.setImage(atmoMgr.getSkyViewLUT());
        this.crTransDesc.setImage(atmoMgr.getTransmittanceLUT());
        this.crBsmDesc.setImage(bsmImg);
        this.crOutRawDesc.setImage(this.cloudRawCurr);
        this.crOutAuxDesc.setImage(this.cloudAuxCurr);
        this.crSkyIrradianceDesc.setImage(skyIrrImg);
        this.crStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
        this.crTileFlagsDesc.setBuffer(hasTileFlags ? specTileFlags : SharedDummyResources.getZeroBuffer());

        int gx = HybridResourceUtil.divUp(this.cloudRawW, 8);
        int gy = HybridResourceUtil.divUp(this.cloudRawH, 8);
        int pcZ = (this.allocatedCloudQuality.checkerDim & 0xFF) | (hasTileFlags ? (1 << 8) : 0);
        this.cloudRaymarchPipeline.bind(cmd, frameIndex);
        this.cloudRaymarchPipeline.pushConstantsInt4(
                cmd,
                this.cloudTargetW,
                this.cloudTargetH,
                pcZ,
                this.allocatedCloudQuality.maxSteps
        );
        this.cloudRaymarchPipeline.dispatch(cmd, gx, gy, 1);
    }

    /**
     * Window B: temporal resolve of {@code cloudRawCurr} + {@code cloudAuxCurr} with history into
     * {@code cloudHistory[ping]} &amp; {@code cloudMeta[ping]}. Caller owns layout transitions.
     */
    public void dispatchCloudResolveWindowB(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr
    ) {
        dispatchCloudResolveWindowB(cmd, frameIndex, gbuffer, weatherMgr, atmoMgr, null);
    }

    public void dispatchCloudResolveWindowB(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            WeatherSimulationManager weatherMgr,
            AtmosphereManager atmoMgr,
            StorageBuffer specTileFlags
    ) {
        if (this.cloudResolvePipeline == null || gbuffer == null
                || weatherMgr == null || !weatherMgr.isReady()
                || atmoMgr == null || !atmoMgr.isReady()) {
            return;
        }
        StorageBuffer volBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        StorageBuffer atmoBuf = atmoMgr.getParamsBuffer(frameIndex);
        StorageBuffer weatherBuf = weatherMgr.getParamsBuffer(frameIndex);
        if (volBuf == null || atmoBuf == null || weatherBuf == null) {
            return;
        }

        SharedDummyResources.ensureCleared(cmd);
        boolean hasTileFlags = (specTileFlags != null);
        int prevPing = 1 - this.ping;
        this.ctVolParamsDesc.setBuffer(volBuf);
        this.ctAtmoParamsDesc.setBuffer(atmoBuf);
        this.ctWeatherParamsDesc.setBuffer(weatherBuf);
        this.ctDepthDesc.setImage(gbuffer.getDepth());
        this.ctInRawDesc.setImage(this.cloudRawCurr);
        this.ctInAuxDesc.setImage(this.cloudAuxCurr);
        this.ctInResolvedPrevDesc.setImage(this.cloudHistory[prevPing]);
        this.ctInMetaPrevDesc.setImage(this.cloudMeta[prevPing]);
        this.ctOutResolvedDesc.setImage(this.cloudHistory[this.ping]);
        this.ctOutMetaDesc.setImage(this.cloudMeta[this.ping]);
        this.ctTileFlagsDesc.setBuffer(hasTileFlags ? specTileFlags : SharedDummyResources.getZeroBuffer());

        int gx = HybridResourceUtil.divUp(this.cloudTargetW, 8);
        int gy = HybridResourceUtil.divUp(this.cloudTargetH, 8);
        int pcZ = (this.allocatedCloudQuality.checkerDim & 0xFF) | (hasTileFlags ? (1 << 8) : 0);
        this.cloudResolvePipeline.bind(cmd, frameIndex);
        this.cloudResolvePipeline.pushConstantsInt4(
                cmd,
                this.cloudTargetW,
                this.cloudTargetH,
                pcZ,
                this.hasHistory ? 1 : 0
        );
        this.cloudResolvePipeline.dispatch(cmd, gx, gy, 1);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager
    ) {
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager, null);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr
    ) {
        VulkanImage fallbackBsm = (this.bsmActive && this.beerShadowMap != null)
                ? this.beerShadowMap
                : (atmoMgr != null ? atmoMgr.getDummyWhiteBsm() : null);
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager, atmoMgr, fallbackBsm);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg
    ) {
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager, atmoMgr, beerShadowImg, null);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg,
            StorageBuffer entityCapsulesBuf
    ) {
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager, atmoMgr, beerShadowImg, entityCapsulesBuf, null);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg,
            StorageBuffer entityCapsulesBuf,
            WeatherSimulationManager weatherMgr
    ) {
        dispatchFroxelInject(cmd, frameIndex, shadowMap, voxelWorld, rtManager,
                atmoMgr, beerShadowImg, entityCapsulesBuf, weatherMgr, null);
    }

    public void dispatchFroxelInject(
            VkCommandBuffer cmd,
            int frameIndex,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            RtAccelerationManager rtManager,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg,
            StorageBuffer entityCapsulesBuf,
            WeatherSimulationManager weatherMgr,
            VulkanImage stbn3D
    ) {
        this.frameRtManager = rtManager;
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || shadowMap == null || voxelWorld == null) {
            return;
        }
        SharedDummyResources.ensureCleared(cmd);
        int prevPing = 1 - this.ping;
        VulkanImage bsmImg = (beerShadowImg != null)
                ? beerShadowImg
                : (atmoMgr != null && atmoMgr.getDummyWhiteBsm() != null
                        ? atmoMgr.getDummyWhiteBsm()
                        : SharedDummyResources.getWhite2D());
        VulkanImage skyIrrImg = (atmoMgr != null && atmoMgr.getSkyIrradianceLUT() != null)
                ? atmoMgr.getSkyIrradianceLUT()
                : SharedDummyResources.getBlack2D();
        VulkanImage transImg = (atmoMgr != null && atmoMgr.getTransmittanceLUT() != null)
                ? atmoMgr.getTransmittanceLUT()
                : SharedDummyResources.getWhite2D();
        StorageBuffer atmoBuf = (atmoMgr != null && atmoMgr.getParamsBuffer(frameIndex) != null)
                ? atmoMgr.getParamsBuffer(frameIndex)
                : SharedDummyResources.getZeroBuffer();
        StorageBuffer weatherBuf = (weatherMgr != null && weatherMgr.getParamsBuffer(frameIndex) != null)
                ? weatherMgr.getParamsBuffer(frameIndex)
                : SharedDummyResources.getZeroBuffer();

        this.fParamsDesc.setBuffer(paramsBuf);
        this.fShadowDesc.setImage(shadowMap.getDepthImage());
        this.fInFroxelDesc.setImage(this.froxelRaw[prevPing]);
        this.fOutFroxelDesc.setImage(this.froxelRaw[this.ping]);
        this.fVoxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
        this.fShadowFarDesc.setImage(shadowMap.getFarDepthImage() != null ? shadowMap.getFarDepthImage() : shadowMap.getDepthImage());
        this.fBeerShadowDesc.setImage(bsmImg);
        this.fAtmoParamsDesc.setBuffer(atmoBuf);
        this.fEntityCapsulesDesc.setBuffer(entityCapsulesBuf != null ? entityCapsulesBuf : SharedDummyResources.getZeroBuffer());
        this.fSkyIrradianceDesc.setImage(skyIrrImg);
        this.fTransDesc.setImage(transImg);
        this.fWeatherParamsDesc.setBuffer(weatherBuf);
        this.fStbnDesc.setImage(stbn3D != null ? stbn3D : SharedDummyResources.getZero3D());
        StorageBuffer skyColBuf = (voxelWorld.getSkyColumnBuffer() != null)
                ? voxelWorld.getSkyColumnBuffer()
                : SharedDummyResources.getZeroBuffer();
        this.fSkyColumnsDesc.setBuffer(skyColBuf);
        if (this.fTlasDesc != null) {
            long tlasHandle = rtManager != null ? rtManager.getCurrentTlasHandle(frameIndex) : VK_NULL_HANDLE;
            long tlasGen = rtManager != null ? rtManager.getCurrentTlasGeneration(frameIndex) : 0L;
            if (tlasHandle == VK_NULL_HANDLE) {
                return;
            }
            this.fTlasDesc.setAccelerationStructure(tlasHandle, tlasGen);
        }

        this.froxelInjectPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, FROXEL_Z / 4);
    }

    public void dispatchBlockFogVolumeUpdate(
            VkCommandBuffer cmd,
            int frameIndex,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager
    ) {
        this.frameRtManager = rtManager;
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockFog != null && this.blockFog.isVolumeActive() && paramsBuf != null) {
            this.blockFog.dispatchVolumeUpdate(cmd, frameIndex, paramsBuf, voxelWorld, lightGrid, rtManager);
        }
    }

    public void rebuildPipelinesForRt() {
        if (this.froxelPipelineRtEnabled != HybridConfig.isRtActive()) {
            buildFroxelInjectPipeline();
        }
        if (this.blockFog != null) {
            this.blockFog.rebuildPipelinesForRt();
        }
    }

    public void dispatchFroxelRaymarch(VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }
        this.rParamsDesc.setBuffer(paramsBuf);
        this.rInFroxelRawDesc.setImage(this.froxelRaw[this.ping]);
        this.rOutFroxelAccumDesc.setImage(this.froxelAccum);

        this.froxelRaymarchPipeline.dispatch(cmd, frameIndex, FROXEL_X / 8, FROXEL_Y / 8, 1);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld
    ) {
        dispatchBlockFogHalfMarch(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, null);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmoMgr
    ) {
        VulkanImage fallbackBsm = (this.bsmActive && this.beerShadowMap != null)
                ? this.beerShadowMap
                : (atmoMgr != null ? atmoMgr.getDummyWhiteBsm() : null);
        dispatchBlockFogHalfMarch(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, atmoMgr, fallbackBsm);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg
    ) {
        dispatchBlockFogHalfMarch(cmd, frameIndex, gbuffer, shadowMap, voxelWorld, atmoMgr, beerShadowImg, null);
    }

    public void dispatchBlockFogHalfMarch(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            AtmosphereManager atmoMgr,
            VulkanImage beerShadowImg,
            StorageBuffer dynLightsBuf
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (this.blockFog != null && this.blockFog.isMarchReady() && paramsBuf != null) {
            SharedDummyResources.ensureCleared(cmd);
            VulkanImage bsmImg = (beerShadowImg != null)
                    ? beerShadowImg
                    : (atmoMgr != null && atmoMgr.getDummyWhiteBsm() != null
                            ? atmoMgr.getDummyWhiteBsm()
                            : SharedDummyResources.getWhite2D());
            // Pass null as fallbackVolume3D so BlockFogManager binds SharedDummyResources.getZero3D()
            // (in SHADER_READ_ONLY_OPTIMAL) instead of froxelAccum (being written in Window B).
            this.blockFog.dispatchHalfMarch(
                    cmd, frameIndex, paramsBuf, gbuffer, shadowMap, null, voxelWorld, atmoMgr, bsmImg,
                    this.frameRtManager, dynLightsBuf, this.pendingActiveLightCount, this.pendingUnderwater);
        }
    }

    /**
     * Backward-compatible composite overload passing {@code null} {@link WeatherSimulationManager}.
     */
    public void dispatchComposite(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            VoxelWorldManager voxelWorld,
            VulkanImage depthR32f,
            VulkanImage specularHalf,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager
    ) {
        dispatchComposite(
                cmd, frameIndex, gbuffer, directLight, svgf, voxelWorld,
                depthR32f, specularHalf, rippleGridBuf, atmosphereManager, null
        );
    }

    /**
     * Full-render-res HDR composition into {@code hdrColor} (+ fused {@code depthR32f} and
     * sky/cloud {@code gMotion} when supported).
     * Assumes {@code outCloud}, {@code outCloudMeta}, {@code froxelAccum}, and
     * {@code blockFog.halfFog} are already in {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void dispatchComposite(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            VoxelWorldManager voxelWorld,
            VulkanImage depthR32f,
            VulkanImage specularHalf,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager,
            WeatherSimulationManager weatherMgr
    ) {
        dispatchComposite(cmd, frameIndex, gbuffer, directLight, svgf, voxelWorld,
                depthR32f, specularHalf, rippleGridBuf, atmosphereManager, weatherMgr, null);
    }

    public void dispatchComposite(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            SvgfDenoiserManager svgf,
            VoxelWorldManager voxelWorld,
            VulkanImage depthR32f,
            VulkanImage specularHalf,
            StorageBuffer rippleGridBuf,
            AtmosphereManager atmosphereManager,
            WeatherSimulationManager weatherMgr,
            StorageBuffer entityCapsulesBuf
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || gbuffer == null || directLight == null || svgf == null || voxelWorld == null
                || atmosphereManager == null || !atmosphereManager.isReady()) {
            return;
        }
        StorageBuffer atmoParamsBuf = atmosphereManager.getParamsBuffer(frameIndex);
        if (atmoParamsBuf == null) {
            return;
        }

        SharedDummyResources.ensureCleared(cmd);

        VulkanImage outCloud = this.cloudHistory[this.ping];
        VulkanImage outCloudMeta = this.cloudMeta[this.ping];
        VulkanImage depthOut = (depthR32f != null) ? depthR32f : getOrCreateDummyDepthR32f();
        VulkanImage specTex = (specularHalf != null) ? specularHalf : SharedDummyResources.getBlack2D();
        // Never bind hdrColor as both sampled blockFogHalf and storage outHdrColor.
        VulkanImage blockFogHalf = (this.blockFog != null && this.blockFog.getHalfFog() != null)
                ? this.blockFog.getHalfFog()
                : SharedDummyResources.getBlack2D();
        boolean motionStorage = gbuffer.isMotionStorageSupported() && gbuffer.getMotion() != null;
        VulkanImage motionOut = motionStorage ? gbuffer.getMotion() : getOrCreateDummyMotionOut();
        StorageBuffer weatherParamsBuf = (weatherMgr != null && weatherMgr.getParamsBuffer(frameIndex) != null)
                ? weatherMgr.getParamsBuffer(frameIndex)
                : SharedDummyResources.getZeroBuffer();

        boolean hasActiveLightning = false;
        if (weatherMgr != null) {
            for (int i = 0; i < WeatherSimulationManager.MAX_LIGHTNING_SLOTS; i++) {
                if (weatherMgr.getLightningIntensity(i) > 0.001f) {
                    hasActiveLightning = true;
                    break;
                }
            }
        }
        float curRainWetness = (this.frameContext != null) ? this.frameContext.rainWetness : 0.0f;
        boolean isOverworldClear = (this.pendingDimensionMode == EnvironmentState.DIM_OVERWORLD)
                && (this.pendingFogMode == EnvironmentState.FOG_NONE)
                && !this.pendingUnderwater;
        ComputePipeline activeCompositePipeline;
        CompositeDescriptors cd;
        if (isOverworldClear && (curRainWetness <= 0.02f) && !hasActiveLightning && this.compositeDryPipeline != null) {
            activeCompositePipeline = this.compositeDryPipeline;
            cd = this.compositeDryDesc;
        } else if (isOverworldClear && this.compositeRainPipeline != null) {
            activeCompositePipeline = this.compositeRainPipeline;
            cd = this.compositeRainDesc;
        } else {
            activeCompositePipeline = this.compositePipeline;
            cd = this.compositeFullDesc;
        }
        StorageBuffer skyColBuf = (voxelWorld.getSkyColumnBuffer() != null)
                ? voxelWorld.getSkyColumnBuffer()
                : SharedDummyResources.getZeroBuffer();

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);
        Renderer.pushDebugSection("Hybrid_Volumetrics");

        try (MemoryStack stack = stackPush()) {
            this.compositeWriteBatch[0] = this.hdrColor;
            this.compositeWriteBatch[1] = depthOut;
            this.compositeWriteBatch[2] = motionStorage ? motionOut : null;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.compositeWriteBatch);

            cd.paramsDesc.setBuffer(paramsBuf);
            cd.depthDesc.setImage(gbuffer.getDepth());
            cd.albedoDesc.setImage(gbuffer.getAlbedo());
            cd.normalDesc.setImage(gbuffer.getNormalMat());
            cd.emissiveDesc.setImage(gbuffer.getEmissive());
            cd.sunDesc.setImage(directLight.getSunIrradiance());
            cd.denoisedDesc.setImage(svgf.getDenoisedDirect());
            cd.outDepthR32fDesc.setImage(depthOut);
            cd.cloudDesc.setImage(outCloud);
            cd.froxelAccumDesc.setImage(this.froxelAccum);
            cd.blockFogDesc.setImage(blockFogHalf);
            cd.voxelOccDesc.setImage(voxelWorld.getVoxelOccupancy());
            cd.specularDesc.setImage(specTex);
            cd.rippleGridDesc.setBuffer(rippleGridBuf != null ? rippleGridBuf : SharedDummyResources.getZeroBuffer());
            cd.skyViewDesc.setImage(atmosphereManager.getSkyViewLUT());
            cd.transDesc.setImage(atmosphereManager.getTransmittanceLUT());
            cd.aerialDesc.setImage(atmosphereManager.getAerialPerspectiveLUT());
            cd.lunarDesc.setImage(atmosphereManager.getLunarMap2D());
            cd.atmoParamsDesc.setBuffer(atmoParamsBuf);
            cd.skyCloudEnvDesc.setImage(atmosphereManager.getSkyCloudEnvLUT());
            cd.outMotionDesc.setImage(motionOut);
            cd.cloudMetaDesc.setImage(outCloudMeta);
            cd.weatherParamsDesc.setBuffer(weatherParamsBuf);
            cd.entityCapsulesDesc.setBuffer(entityCapsulesBuf != null ? entityCapsulesBuf : SharedDummyResources.getZeroBuffer());
            cd.voxelSkyColumnsDesc.setBuffer(skyColBuf);
            cd.denoisedGiHalfDesc.setImage(svgf.getDenoisedGiHalf() != null ? svgf.getDenoisedGiHalf() : SharedDummyResources.getBlack2D());
            cd.puddleLutDesc.setImage(this.puddleLutUploaded && this.puddleLut != null ? this.puddleLut : SharedDummyResources.getBlack2D());
            cd.outHdrDesc.setImage(this.hdrColor);

            int fullGx = HybridResourceUtil.divUp(this.renderWidth, 8);
            int fullGy = HybridResourceUtil.divUp(this.renderHeight, 8);
            activeCompositePipeline.dispatch(cmd, frameIndex, fullGx, fullGy, 1);

            this.finalReadBatch[0] = this.hdrColor;
            this.finalReadBatch[1] = depthOut;
            this.finalReadBatch[2] = motionStorage ? motionOut : null;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.finalReadBatch);
            this.hdrColorReady = true;
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUDS_FOG);

        int prevPing = 1 - this.ping;
        this.lastCurrPing = this.ping;
        this.ping = prevPing;
        this.hasHistory = true;
        this.prevUnderwater = this.pendingUnderwater;
        this.prevDimensionMode = this.pendingDimensionMode;
        this.prevFogMode = this.pendingFogMode;
        this.prevCloudsEnabled = this.pendingCloudsEnabled;
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || !mc.isPaused()) {
            this.frameCounter++;
        }
    }

    private void writeParams(
            StorageBuffer paramsBuf,
            ShadowMap shadowMap,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            RtAccelerationManager rtManager,
            Matrix4f invCurrMVP,
            Matrix4f prevUnjitteredVP,
            Vector3f cameraDelta,
            double camX, double camY, double camZ,
            float timeSec,
            boolean isUnderwater,
            int dimMode,
            int fogMode,
            boolean cloudsEnabled,
            float nightVisionScale,
            float eyeSkyLight,
            float renderDistanceBlocks,
            float envR, float envG, float envB
    ) {
        Vector3f sunDir = shadowMap.getSunDirection();
        Vector3f sunColor = shadowMap.getSunColor();
        Vector3f farOff = shadowMap.getFarCamOffset();
        int camSkyFlags = voxelWorld.evaluateCameraSkyColumnFlags(camX, camY, camZ);
        int envFlags = (dimMode & 0xF) | ((fogMode & 0xF) << 4) | (cloudsEnabled ? 0x100 : 0) | camSkyFlags
                | ((this.giSubOffsetPacked & 3) << 11);
        float coldBiomeWeight = (this.frameContext != null && Float.isFinite(this.frameContext.coldBiomeWeight))
                ? Math.clamp(this.frameContext.coldBiomeWeight, 0.0f, 1.0f)
                : 0.0f;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrMVP, offset 64: prevUnjitteredVP, offset 128: shadowVP
                .putMat4(invCurrMVP)
                .putMat4(prevUnjitteredVP)
                .putMat4(shadowMap.getShadowVPMatrix())
                // offset 192: sunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, shadowMap.getRawSunElevation())
                // offset 208: sunColorAndIntensity
                .putVec4(sunColor.x, sunColor.y, sunColor.z, shadowMap.getSunIntensity())
                // offset 224: camWorldPosAndTime (mod-1024 XZ avoids float precision drift in procedural cloud noise)
                .putVec4(
                        (float) (camX - Math.floor(camX / 1024.0) * 1024.0),
                        (float) camY,
                        (float) (camZ - Math.floor(camZ / 1024.0) * 1024.0),
                        timeSec)
                // offset 240: lightGridCamOffset + activeLightCount
                .putVec4(
                        (float) (camX - lightGrid.getGridOriginBlockX()),
                        (float) (camY - lightGrid.getGridOriginBlockY()),
                        (float) (camZ - lightGrid.getGridOriginBlockZ()),
                        (float) lightGrid.getActiveLightCount())
                // offset 256: cameraDeltaAndNear
                .putVec4(cameraDelta.x, cameraDelta.y, cameraDelta.z, FROXEL_NEAR)
                // offset 272: fogParams (x = FROXEL_FAR, y = volumetricRaysIntensity, z = coldBiomeWeight, w = isUnderwater)
                .putVec4(FROXEL_FAR, HybridConfig.VOLUMETRIC_RAYS_INTENSITY, coldBiomeWeight, isUnderwater ? 1.0f : 0.0f)
                // offset 288: lightGridOriginCell + hasHistory
                .putIVec4(
                        lightGrid.getGridOriginCellX(),
                        lightGrid.getGridOriginCellY(),
                        lightGrid.getGridOriginCellZ(),
                        this.hasHistory ? 1 : 0)
                // offset 304: renderAndGiSize
                .putIVec4(this.renderWidth, this.renderHeight, this.giWidth, this.giHeight)
                // offset 320: froxelSize + frameCounter
                .putIVec4(FROXEL_X, FROXEL_Y, FROXEL_Z, this.frameCounter)
                // offset 336: voxelCamOffset (w = waterSurfaceY)
                .putVec4(
                        (float) (camX - voxelWorld.getOriginBlockX()),
                        (float) (camY - voxelWorld.getOriginBlockY()),
                        (float) (camZ - voxelWorld.getOriginBlockZ()),
                        this.frameContext != null ? this.frameContext.waterSurfaceY : (float) camY)
                // offset 352: voxelOriginMod (w = packed dimMode | (fogMode << 4) | (cloudsEnabled ? 0x100 : 0))
                .putIVec4(
                        voxelWorld.getOriginBlockX() & 127,
                        voxelWorld.getOriginBlockY() & 127,
                        voxelWorld.getOriginBlockZ() & 127,
                        envFlags)
                // offset 368: blockFogCamCell (absolute 0.5-block cell of the camera, w = rippleGridActive)
                .putIVec4(this.camCellX, this.camCellY, this.camCellZ, this.rippleGridActive ? 1 : 0)
                // offset 384: blockFogAnchor (continuous volume texel space origin, cell units, w = rainLevel)
                .putVec4(
                        (float) (this.camCellX & (BlockFogManager.EXTENT_X - 1)) + this.camFracCellX,
                        (float) (this.camCellY & (BlockFogManager.EXTENT_Y - 1)) + this.camFracCellY,
                        (float) (this.camCellZ & (BlockFogManager.EXTENT_Z - 1)) + this.camFracCellZ,
                        this.rainLevel)
                // offset 400: blockFogFrac (camera position inside its 0.5-block cell; w = rainWetness)
                .putVec4(this.camFracCellX, this.camFracCellY, this.camFracCellZ,
                        this.frameContext != null ? this.frameContext.rainWetness : 0.0f)
                // offset 416: blockFogParams (x = calibration, y = active march gate, z = renderDistanceBlocks, w = eyeSkyLight)
                // Gate blockFogParams.y by active lights or underwater so daylight/zero-light scenes skip
                // all 36 RGBA16F blockFogHalf SMEM fetches/WG in volumetric_composite.comp.
                .putVec4(
                        HybridConfig.BLOCK_FOG_CALIBRATION,
                        (HybridConfig.BLOCK_FOG_ENABLED
                                && (this.pendingActiveLightCount > 0 || this.pendingActiveDynLightCount > 0 || isUnderwater))
                                ? 1.0f : 0.0f,
                        renderDistanceBlocks,
                        eyeSkyLight)
                // offset 432: envFogColorAndStrength (rgb = VRenderSystem.shaderFogColor, w = nightVisionScale)
                .putVec4(envR, envG, envB, nightVisionScale)
                // offset 448: shadowVP_far
                .putMat4(shadowMap.getFarShadowVPMatrix())
                // offset 512: farShadowCamOffset (xyz = currCam - farCam, w = hasFarCascade)
                .putVec4(farOff.x, farOff.y, farOff.z, shadowMap.isFarCascadeActive() ? 1.0f : 0.0f)
                // offset 528: tlasCamOffset (xyz = currCam - tlasAnchor, w = float(rtFlags))
                .putVec4(
                        rtManager != null ? rtManager.getTlasCamOffsetX() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetY() : 0.0f,
                        rtManager != null ? rtManager.getTlasCamOffsetZ() : 0.0f,
                        rtManager != null ? (float) rtManager.getRtFlags() : 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void updateCameraCells(double camX, double camY, double camZ) {
        double cellX = Math.floor(camX * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellY = Math.floor(camY * (double) (1.0f / BlockFogManager.CELL_SIZE));
        double cellZ = Math.floor(camZ * (double) (1.0f / BlockFogManager.CELL_SIZE));
        this.camCellX = (int) cellX;
        this.camCellY = (int) cellY;
        this.camCellZ = (int) cellZ;
        this.camFracCellX = (float) (camX * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellX);
        this.camFracCellY = (float) (camY * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellY);
        this.camFracCellZ = (float) (camZ * (double) (1.0f / BlockFogManager.CELL_SIZE) - cellZ);
    }

    private void clearImageColor(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img,
                                 float r, float g, float b, float a) {
        img.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.float32(0, r);
        clear.float32(1, g);
        clear.float32(2, b);
        clear.float32(3, a);
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
        vkCmdClearColorImage(cmd, img.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
        this.singleImageBatch[0] = img;
        VulkanImage.batchTransitionToShaderRead(stack, cmd, this.singleImageBatch);
    }

    private VulkanImage getOrCreateDummyDepthR32f() {
        if (this.dummyDepthR32f == null) {
            this.dummyDepthR32f = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid DummyDepthR32f", 1, 1, VK_FORMAT_R32_SFLOAT, false, true);
        }
        return this.dummyDepthR32f;
    }

    private VulkanImage getOrCreateDummyMotionOut() {
        if (this.dummyMotionOut == null) {
            this.dummyMotionOut = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid DummyMotionOut", 1, 1, VK_FORMAT_R16G16_SFLOAT, false, true);
        }
        return this.dummyMotionOut;
    }

    private void freeCloudTargets() {
        this.cloudRawCurr = HybridResourceUtil.freeImage(this.cloudRawCurr);
        this.cloudAuxCurr = HybridResourceUtil.freeImage(this.cloudAuxCurr);
        for (int i = 0; i < 2; i++) {
            this.cloudHistory[i] = HybridResourceUtil.freeImage(this.cloudHistory[i]);
            this.cloudMeta[i] = HybridResourceUtil.freeImage(this.cloudMeta[i]);
        }
    }

    private void freeScreenTargets() {
        freeCloudTargets();
        this.hdrColor = HybridResourceUtil.freeImage(this.hdrColor);
        this.hdrColorReady = false;
    }

    private void freeParamsBuffers() {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }

    public void cleanUp() {
        this.cloudPrepPipeline = HybridResourceUtil.cleanUpPipeline(this.cloudPrepPipeline);
        this.cloudRaymarchPipeline = HybridResourceUtil.cleanUpPipeline(this.cloudRaymarchPipeline);
        this.cloudResolvePipeline = HybridResourceUtil.cleanUpPipeline(this.cloudResolvePipeline);
        this.froxelInjectPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelInjectPipeline);
        this.froxelRaymarchPipeline = HybridResourceUtil.cleanUpPipeline(this.froxelRaymarchPipeline);
        this.compositePipeline = HybridResourceUtil.cleanUpPipeline(this.compositePipeline);
        this.compositeRainPipeline = HybridResourceUtil.cleanUpPipeline(this.compositeRainPipeline);
        this.compositeDryPipeline = HybridResourceUtil.cleanUpPipeline(this.compositeDryPipeline);
        if (this.blockFog != null) {
            this.blockFog.cleanUp();
            this.blockFog = null;
        }
        freeParamsBuffers();
        freeScreenTargets();
        this.beerShadowMap = HybridResourceUtil.freeImage(this.beerShadowMap);
        this.bsmInitialized = false;
        this.puddleLut = HybridResourceUtil.freeImage(this.puddleLut);
        this.puddleLutPixels = null;
        this.puddleLutUploaded = false;
        for (int i = 0; i < 2; i++) {
            this.froxelRaw[i] = HybridResourceUtil.freeImage(this.froxelRaw[i]);
        }
        this.froxelAccum = HybridResourceUtil.freeImage(this.froxelAccum);
        this.dummyDepthR32f = HybridResourceUtil.freeImage(this.dummyDepthR32f);
        this.dummyMotionOut = HybridResourceUtil.freeImage(this.dummyMotionOut);
        this.frameRtManager = null;
    }

    public VulkanImage getHdrColor() {
        return this.hdrColor;
    }

    /**
     * Returns {@code true} iff {@code hdrColor} holds a valid previous-frame HDR image in
     * {@code VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL} (false on Frame 0, post-resize, or history reset).
     */
    public boolean isPrevHdrColorReady() {
        return this.hdrColorReady && this.hdrColor != null
                && this.hdrColor.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    /**
     * Returns {@code hdrColor} when {@link #isPrevHdrColorReady()} is true, otherwise the guaranteed-valid
     * 1x1 black dummy texture so shaders never sample an {@code UNDEFINED} layout.
     */
    public VulkanImage getPrevHdrColorSafe() {
        return isPrevHdrColorReady() ? this.hdrColor : SharedDummyResources.getBlack2D();
    }

    public VulkanImage getCloudHalf() {
        return this.cloudHistory[this.lastCurrPing];
    }

    public VulkanImage getCloudMetaResolved() {
        return this.cloudMeta[this.lastCurrPing];
    }

    public VulkanImage getCloudRawCurr() {
        return this.cloudRawCurr;
    }

    public VulkanImage getCloudAuxCurr() {
        return this.cloudAuxCurr;
    }

    public VulkanImage getInCloudMetaActive() {
        return this.cloudMeta[1 - this.ping];
    }

    public VulkanImage getOutCloudMetaActive() {
        return this.cloudMeta[this.ping];
    }

    public VulkanImage getFroxelAccum() {
        return this.froxelAccum;
    }

    public VulkanImage getInCloudActive() {
        return this.cloudHistory[1 - this.ping];
    }

    public VulkanImage getOutCloudActive() {
        return this.cloudHistory[this.ping];
    }

    public VulkanImage getInFroxelActive() {
        return this.froxelRaw[1 - this.ping];
    }

    public VulkanImage getOutFroxelActive() {
        return this.froxelRaw[this.ping];
    }

    public VulkanImage getBeerShadowMap() {
        return this.beerShadowMap;
    }

    public VulkanImage getPuddleLut() {
        return this.puddleLutUploaded ? this.puddleLut : null;
    }

    public Matrix4f getCloudShadowVP() {
        return this.cloudShadowVP;
    }

    public float getBsmOriginX() {
        return (float) this.bsmOriginX;
    }

    public float getBsmOriginZ() {
        return (float) this.bsmOriginZ;
    }

    public float getBsmHalfExtentM() {
        return this.bsmHalfExtentM;
    }

    public boolean isBsmActive() {
        return this.bsmActive;
    }

    public BlockFogManager getBlockFog() {
        return this.blockFog;
    }

    /**
     * Stub retained for legacy callers; cloud 3D noise is now owned by {@link WeatherSimulationManager}.
     */
    public VulkanImage getCloudNoise3D() {
        return null;
    }

    public float getBlockFogAnchorX() {
        return (float) (this.camCellX & (BlockFogManager.EXTENT_X - 1)) + this.camFracCellX;
    }

    public float getBlockFogAnchorY() {
        return (float) (this.camCellY & (BlockFogManager.EXTENT_Y - 1)) + this.camFracCellY;
    }

    public float getBlockFogAnchorZ() {
        return (float) (this.camCellZ & (BlockFogManager.EXTENT_Z - 1)) + this.camFracCellZ;
    }

    public VulkanImage getBlockFogVolume() {
        if (this.blockFog != null) {
            if (this.blockFog.isVolumeActive()) {
                return this.blockFog.getVolume();
            }
            if (this.blockFog.getDummyVolume3D() != null) {
                return this.blockFog.getDummyVolume3D();
            }
        }
        return SharedDummyResources.getZero3D();
    }

    public boolean isBlockFogVolumeActive() {
        return this.blockFog != null && this.blockFog.isVolumeActive();
    }

    public boolean isUnderwaterOverworld() {
        return this.pendingUnderwater && this.pendingDimensionMode == EnvironmentState.DIM_OVERWORLD;
    }
}
