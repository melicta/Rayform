package net.vulkanmod.vulkan.hybrid.atmosphere;

import net.minecraft.client.Minecraft;
import net.vulkanmod.vulkan.hybrid.EnvironmentState;
import net.vulkanmod.vulkan.hybrid.FrameLightingContext;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridResourceUtil;
import net.vulkanmod.vulkan.hybrid.ParamWriter;
import net.vulkanmod.vulkan.hybrid.PerFrameParamBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Physical sky/atmosphere LUT manager (Hillaire 2020 parameterization):
 * <ul>
 *     <li>One-time procedural lunar albedo/normal map ({@code atmo_lunar_init.comp})</li>
 *     <li>Dirty-rebuilt transmittance ({@code atmo_transmittance.comp}) and multi-scattering
 *         ({@code atmo_multiscat.comp}) LUTs</li>
 *     <li>Per-frame sky-view ({@code atmo_skyview.comp}) and octahedral sky/cloud environment
 *         ({@code atmo_env_oct.comp}) LUTs run pre-Window A</li>
 *     <li>Per-frame camera-frustum aerial perspective volume ({@code atmo_aerial_lut.comp})
 *         run inside Window A</li>
 * </ul>
 * All compute pipelines use SSBO + image bindings only (no UBOs) so
 * {@code DescriptorSets.useComputeCache = true} remains active with zero descriptor churn.
 */
public class AtmosphereManager {

    public static final int PARAMS_BYTES = 512;

    public static final int LUNAR_MAP_DIM = 256;
    public static final int TRANSMITTANCE_W = 256;
    public static final int TRANSMITTANCE_H = 64;
    public static final int MULTISCAT_DIM = 32;
    public static final int IRRADIANCE_W = 64;
    public static final int IRRADIANCE_H = 16;
    public static final int SKYVIEW_W = 192;
    public static final int SKYVIEW_H = 108;
    public static final int ENV_OCT_W = 64;
    public static final int ENV_OCT_H = 64;
    public static final int AERIAL_DIM = 32;
    public static final int AERIAL_Z_SLICES = AERIAL_DIM * 2;

    // Exoatmospheric radiance constants tuned so Hillaire sky integration sits in HDR exposure range.
    // Phase 4 can refine these against reference captures.
    public static final float SUN_RADIANCE_SCALE = 16.0f;
    public static final float MOON_RADIANCE_SCALE = 0.28f;

    private static final float TURBIDITY_REBUILD_EPS = 0.02f;
    private static final float RAIN_REBUILD_EPS = 0.05f;
    private static final float GROUND_ALBEDO_REBUILD_EPS = 0.05f;

    private VulkanImage lunarMap2D;
    private VulkanImage transmittanceLUT;
    private VulkanImage transSpecLo;
    private VulkanImage transSpecHi;
    private VulkanImage multiScatSpecLo;
    private VulkanImage multiScatSpecHi;
    private VulkanImage multiScat2ndMom;
    private VulkanImage skyIrradianceLUT;
    private VulkanImage skyViewLUT;
    private VulkanImage skyCloudEnvLUT;
    private VulkanImage aerialPerspectiveLUT;
    private VulkanImage dummyWhiteBsm;
    private VulkanImage dummyZeroCoverage;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();
    private final Matrix4f identityMat = new Matrix4f();

    private ComputePipeline lunarInitPipeline;
    private ImageDescriptor lunarOutDesc;

    private ComputePipeline transmittancePipeline;
    private StorageBufferDescriptor transParamsDesc;
    private ImageDescriptor transOutDesc;
    private ImageDescriptor transOutSpecLoDesc;
    private ImageDescriptor transOutSpecHiDesc;

    private ComputePipeline multiScatPipeline;
    private StorageBufferDescriptor msParamsDesc;
    private ImageDescriptor msTransSpecLoDesc;
    private ImageDescriptor msTransSpecHiDesc;
    private ImageDescriptor msOutLoDesc;
    private ImageDescriptor msOutHiDesc;
    private ImageDescriptor msOut2ndMomDesc;

    private ComputePipeline irradiancePipeline;
    private StorageBufferDescriptor irrParamsDesc;
    private ImageDescriptor irrTransSpecLoDesc;
    private ImageDescriptor irrTransSpecHiDesc;
    private ImageDescriptor irrMultiScatLoDesc;
    private ImageDescriptor irrMultiScatHiDesc;
    private ImageDescriptor irrOutDesc;

    private ComputePipeline skyViewPipeline;
    private StorageBufferDescriptor svParamsDesc;
    private ImageDescriptor svTransSpecLoDesc;
    private ImageDescriptor svTransSpecHiDesc;
    private ImageDescriptor svMultiScatLoDesc;
    private ImageDescriptor svMultiScatHiDesc;
    private ImageDescriptor svMultiScat2ndMomDesc;
    private ImageDescriptor svIrradianceDesc;
    private ImageDescriptor svOutDesc;

    private ComputePipeline envOctPipeline;
    private StorageBufferDescriptor envParamsDesc;
    private StorageBufferDescriptor envWeatherParamsDesc;
    private ImageDescriptor envSkyViewDesc;
    private ImageDescriptor envOutDesc;
    private ImageDescriptor envCoverageDesc;
    private ImageDescriptor envNoise2DDesc;
    private ImageDescriptor envTransDesc;
    private ImageDescriptor envIrradianceDesc;

    private ComputePipeline aerialLutPipeline;
    private StorageBufferDescriptor aerialParamsDesc;
    private ImageDescriptor aerialTransSpecLoDesc;
    private ImageDescriptor aerialTransSpecHiDesc;
    private ImageDescriptor aerialMultiScatLoDesc;
    private ImageDescriptor aerialMultiScatHiDesc;
    private ImageDescriptor aerialOutDesc;

    // Pre-allocated zero-alloc barrier batches and fallback scratch
    private final VulkanImage[] write1 = new VulkanImage[1];
    private final VulkanImage[] write3 = new VulkanImage[3];
    private final VulkanImage[] read1 = new VulkanImage[1];
    private final VulkanImage[] read3 = new VulkanImage[3];
    private final VulkanImage[] read4 = new VulkanImage[4];
    private final VulkanImage[] read6 = new VulkanImage[6];
    private final VulkanImage[] allLutsBatch = new VulkanImage[10];
    private final Vector3f fallbackSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f fallbackMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private final Vector3f fallbackRight = new Vector3f(1.0f, 0.0f, 0.0f);
    private final Vector3f fallbackUp = new Vector3f(0.0f, 1.0f, 0.0f);

    private boolean lutsInitialized = false;
    private boolean lunarMapInitialized = false;
    private boolean dummyBsmCleared = false;
    private boolean dummyZeroCovCleared = false;
    private boolean dirtyTransAndMs = true;
    private boolean activeThisFrame = false;

    // Dirty-gated cadence tracking for per-frame skyViewLUT (192x108) and skyCloudEnvLUT (64x64)
    private boolean skyViewInitialized = false;
    private boolean envOctInitialized = false;
    private boolean pendingSkyViewDirty = true;
    private boolean pendingEnvOctDirty = true;
    private int skyViewSkipCount = 0;
    private int envOctSkipCount = 0;
    private float lastSkyViewAltKm = -1.0f;
    private final Vector3f lastSkyViewSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f lastSkyViewMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private float lastSkyViewRain = -1.0f;
    private float lastSkyViewThunder = -1.0f;
    private float lastSkyViewCloudCover = -1.0f;
    private float lastSkyViewTurbidity = -1.0f;
    private int lastSkyViewFlags = Integer.MIN_VALUE;
    private float pendingSkyViewAltKm = 0.2f;
    private final Vector3f pendingSkyViewSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f pendingSkyViewMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private float pendingSkyViewThunder = 0.0f;
    private float pendingSkyViewCloudCover = 0.0f;
    private int pendingSkyViewFlags = 0;
    private double lastEnvCamX = Double.NaN;
    private double lastEnvCamY = Double.NaN;
    private double lastEnvCamZ = Double.NaN;
    private double pendingEnvCamX = 0.0;
    private double pendingEnvCamY = 0.0;
    private double pendingEnvCamZ = 0.0;

    private float lastBuiltTurbidity = -1.0f;
    private float lastBuiltRain = -1.0f;
    private float lastGroundR = -1.0f;
    private float lastGroundG = -1.0f;
    private float lastGroundB = -1.0f;

    private float pendingTurbidity = 1.0f;
    private float pendingRain = 0.0f;
    private float pendingGroundR = 0.14f;
    private float pendingGroundG = 0.22f;
    private float pendingGroundB = 0.09f;

    private int frameCounter = 0;

    public void init(int framesNum) {
        cleanUp();
        createImages();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid AtmosphereParams", PARAMS_BYTES, framesNum);
        createPipelines();
        refreshAllLutsBatch();
    }

    private void createImages() {
        this.lunarMap2D = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoLunarMap", LUNAR_MAP_DIM, LUNAR_MAP_DIM, VK_FORMAT_R8G8B8A8_UNORM, true, true);
        this.transmittanceLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoTransmittance", TRANSMITTANCE_W, TRANSMITTANCE_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.transSpecLo = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoTransSpecLo", TRANSMITTANCE_W, TRANSMITTANCE_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.transSpecHi = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoTransSpecHi", TRANSMITTANCE_W, TRANSMITTANCE_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.multiScatSpecLo = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoMultiScatSpecLo", MULTISCAT_DIM, MULTISCAT_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.multiScatSpecHi = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoMultiScatSpecHi", MULTISCAT_DIM, MULTISCAT_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.multiScat2ndMom = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoMultiScat2ndMom", MULTISCAT_DIM, MULTISCAT_DIM, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.skyIrradianceLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoSkyIrradiance", IRRADIANCE_W, IRRADIANCE_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.skyViewLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoSkyView", SKYVIEW_W, SKYVIEW_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.skyViewLUT.setSampler(SamplerManager.getSampler(
                VK_SAMPLER_ADDRESS_MODE_REPEAT,
                VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                VK_FILTER_LINEAR,
                VK_FILTER_LINEAR,
                VK_SAMPLER_MIPMAP_MODE_LINEAR,
                0.0f,
                false,
                0.0f,
                -1
        ));
        this.skyCloudEnvLUT = HybridResourceUtil.createComputeTarget2D(
                "Hybrid AtmoSkyCloudEnv", ENV_OCT_W, ENV_OCT_H, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.aerialPerspectiveLUT = HybridResourceUtil.createComputeTarget3D(
                "Hybrid AtmoAerialPerspective", AERIAL_DIM, AERIAL_DIM, AERIAL_Z_SLICES, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.dummyWhiteBsm = VulkanImage.builder(1, 1)
                .setName("Hybrid AtmoDummyWhiteBsm")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
        this.dummyZeroCoverage = VulkanImage.builder(1, 1)
                .setName("Hybrid AtmoDummyZeroCoverage")
                .setFormat(VK_FORMAT_R16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createPipelines() {
        this.lunarOutDesc = new ImageDescriptor(0, "image2D", "outLunarMap", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.lunarInitPipeline = ComputePipeline.builder("atmo_lunar_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_lunar_init.comp")
                .addImageDescriptor(this.lunarOutDesc)
                .build();

        this.transParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.transOutDesc = new ImageDescriptor(1, "image2D", "outTransmittance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.transOutSpecLoDesc = new ImageDescriptor(2, "image2D", "outTransSpecLo", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.transOutSpecHiDesc = new ImageDescriptor(3, "image2D", "outTransSpecHi", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.transmittancePipeline = ComputePipeline.builder("atmo_transmittance")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_transmittance.comp")
                .addStorageBuffer(this.transParamsDesc)
                .addImageDescriptor(this.transOutDesc)
                .addImageDescriptor(this.transOutSpecLoDesc)
                .addImageDescriptor(this.transOutSpecHiDesc)
                .build();

        this.msParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.msTransSpecLoDesc = new ImageDescriptor(1, "sampler2D", "transSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.msTransSpecHiDesc = new ImageDescriptor(2, "sampler2D", "transSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.msOutLoDesc = new ImageDescriptor(3, "image2D", "outMultiScatLo", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.msOutHiDesc = new ImageDescriptor(4, "image2D", "outMultiScatHi", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.msOut2ndMomDesc = new ImageDescriptor(5, "image2D", "outMultiScat2ndMom", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.multiScatPipeline = ComputePipeline.builder("atmo_multiscat")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_multiscat.comp")
                .addStorageBuffer(this.msParamsDesc)
                .addImageDescriptor(this.msTransSpecLoDesc)
                .addImageDescriptor(this.msTransSpecHiDesc)
                .addImageDescriptor(this.msOutLoDesc)
                .addImageDescriptor(this.msOutHiDesc)
                .addImageDescriptor(this.msOut2ndMomDesc)
                .build();

        this.irrParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.irrTransSpecLoDesc = new ImageDescriptor(1, "sampler2D", "transSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.irrTransSpecHiDesc = new ImageDescriptor(2, "sampler2D", "transSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.irrMultiScatLoDesc = new ImageDescriptor(3, "sampler2D", "multiScatSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.irrMultiScatHiDesc = new ImageDescriptor(4, "sampler2D", "multiScatSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.irrOutDesc = new ImageDescriptor(5, "image2D", "outSkyIrradiance", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.irradiancePipeline = ComputePipeline.builder("atmo_irradiance")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_irradiance.comp")
                .addStorageBuffer(this.irrParamsDesc)
                .addImageDescriptor(this.irrTransSpecLoDesc)
                .addImageDescriptor(this.irrTransSpecHiDesc)
                .addImageDescriptor(this.irrMultiScatLoDesc)
                .addImageDescriptor(this.irrMultiScatHiDesc)
                .addImageDescriptor(this.irrOutDesc)
                .build();

        this.svParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.svTransSpecLoDesc = new ImageDescriptor(1, "sampler2D", "transSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svTransSpecHiDesc = new ImageDescriptor(2, "sampler2D", "transSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svMultiScatLoDesc = new ImageDescriptor(3, "sampler2D", "multiScatSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svMultiScatHiDesc = new ImageDescriptor(4, "sampler2D", "multiScatSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svMultiScat2ndMomDesc = new ImageDescriptor(5, "sampler2D", "multiScat2ndMom", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svIrradianceDesc = new ImageDescriptor(6, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.svOutDesc = new ImageDescriptor(7, "image2D", "outSkyView", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.skyViewPipeline = ComputePipeline.builder("atmo_skyview")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_skyview.comp")
                .addStorageBuffer(this.svParamsDesc)
                .addImageDescriptor(this.svTransSpecLoDesc)
                .addImageDescriptor(this.svTransSpecHiDesc)
                .addImageDescriptor(this.svMultiScatLoDesc)
                .addImageDescriptor(this.svMultiScatHiDesc)
                .addImageDescriptor(this.svMultiScat2ndMomDesc)
                .addImageDescriptor(this.svIrradianceDesc)
                .addImageDescriptor(this.svOutDesc)
                .build();

        this.envParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.envWeatherParamsDesc = new StorageBufferDescriptor(1, "WeatherParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.envSkyViewDesc = new ImageDescriptor(2, "sampler2D", "skyViewLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envOutDesc = new ImageDescriptor(3, "image2D", "outSkyCloudEnv", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.envCoverageDesc = new ImageDescriptor(4, "sampler2D", "cloudCoverageMap", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envNoise2DDesc = new ImageDescriptor(5, "sampler2D", "cloudNoise2D", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envTransDesc = new ImageDescriptor(6, "sampler2D", "transmittanceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envIrradianceDesc = new ImageDescriptor(7, "sampler2D", "skyIrradianceLUT", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.envOctPipeline = ComputePipeline.builder("atmo_env_oct")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_env_oct.comp")
                .addStorageBuffer(this.envParamsDesc)
                .addStorageBuffer(this.envWeatherParamsDesc)
                .addImageDescriptor(this.envSkyViewDesc)
                .addImageDescriptor(this.envOutDesc)
                .addImageDescriptor(this.envCoverageDesc)
                .addImageDescriptor(this.envNoise2DDesc)
                .addImageDescriptor(this.envTransDesc)
                .addImageDescriptor(this.envIrradianceDesc)
                .build();

        this.aerialParamsDesc = new StorageBufferDescriptor(0, "AtmosphereParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.aerialTransSpecLoDesc = new ImageDescriptor(1, "sampler2D", "transSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialTransSpecHiDesc = new ImageDescriptor(2, "sampler2D", "transSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialMultiScatLoDesc = new ImageDescriptor(3, "sampler2D", "multiScatSpecLo", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialMultiScatHiDesc = new ImageDescriptor(4, "sampler2D", "multiScatSpecHi", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.aerialOutDesc = new ImageDescriptor(5, "image3D", "outAerialPerspective", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.aerialLutPipeline = ComputePipeline.builder("atmo_aerial_lut")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/atmo_aerial_lut.comp")
                .addStorageBuffer(this.aerialParamsDesc)
                .addImageDescriptor(this.aerialTransSpecLoDesc)
                .addImageDescriptor(this.aerialTransSpecHiDesc)
                .addImageDescriptor(this.aerialMultiScatLoDesc)
                .addImageDescriptor(this.aerialMultiScatHiDesc)
                .addImageDescriptor(this.aerialOutDesc)
                .build();
    }

    private void refreshAllLutsBatch() {
        this.allLutsBatch[0] = this.transmittanceLUT;
        this.allLutsBatch[1] = this.transSpecLo;
        this.allLutsBatch[2] = this.transSpecHi;
        this.allLutsBatch[3] = this.multiScatSpecLo;
        this.allLutsBatch[4] = this.multiScatSpecHi;
        this.allLutsBatch[5] = this.multiScat2ndMom;
        this.allLutsBatch[6] = this.skyIrradianceLUT;
        this.allLutsBatch[7] = this.skyViewLUT;
        this.allLutsBatch[8] = this.skyCloudEnvLUT;
        this.allLutsBatch[9] = this.aerialPerspectiveLUT;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid AtmosphereParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void resetHistory() {
        this.dirtyTransAndMs = true;
        this.skyViewInitialized = false;
        this.envOctInitialized = false;
        this.pendingSkyViewDirty = true;
        this.pendingEnvOctDirty = true;
        this.skyViewSkipCount = 0;
        this.envOctSkipCount = 0;
        this.frameCounter = 0;
    }

    public void cleanUp() {
        this.lunarInitPipeline = HybridResourceUtil.cleanUpPipeline(this.lunarInitPipeline);
        this.transmittancePipeline = HybridResourceUtil.cleanUpPipeline(this.transmittancePipeline);
        this.multiScatPipeline = HybridResourceUtil.cleanUpPipeline(this.multiScatPipeline);
        this.irradiancePipeline = HybridResourceUtil.cleanUpPipeline(this.irradiancePipeline);
        this.skyViewPipeline = HybridResourceUtil.cleanUpPipeline(this.skyViewPipeline);
        this.envOctPipeline = HybridResourceUtil.cleanUpPipeline(this.envOctPipeline);
        this.aerialLutPipeline = HybridResourceUtil.cleanUpPipeline(this.aerialLutPipeline);

        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }

        this.lunarMap2D = HybridResourceUtil.freeImage(this.lunarMap2D);
        this.transmittanceLUT = HybridResourceUtil.freeImage(this.transmittanceLUT);
        this.transSpecLo = HybridResourceUtil.freeImage(this.transSpecLo);
        this.transSpecHi = HybridResourceUtil.freeImage(this.transSpecHi);
        this.multiScatSpecLo = HybridResourceUtil.freeImage(this.multiScatSpecLo);
        this.multiScatSpecHi = HybridResourceUtil.freeImage(this.multiScatSpecHi);
        this.multiScat2ndMom = HybridResourceUtil.freeImage(this.multiScat2ndMom);
        this.skyIrradianceLUT = HybridResourceUtil.freeImage(this.skyIrradianceLUT);
        this.skyViewLUT = HybridResourceUtil.freeImage(this.skyViewLUT);
        this.skyCloudEnvLUT = HybridResourceUtil.freeImage(this.skyCloudEnvLUT);
        this.aerialPerspectiveLUT = HybridResourceUtil.freeImage(this.aerialPerspectiveLUT);
        this.dummyWhiteBsm = HybridResourceUtil.freeImage(this.dummyWhiteBsm);
        this.dummyZeroCoverage = HybridResourceUtil.freeImage(this.dummyZeroCoverage);
        refreshAllLutsBatch();

        this.lutsInitialized = false;
        this.lunarMapInitialized = false;
        this.dummyBsmCleared = false;
        this.dummyZeroCovCleared = false;
        this.dirtyTransAndMs = true;
        this.activeThisFrame = false;
        this.skyViewInitialized = false;
        this.envOctInitialized = false;
        this.pendingSkyViewDirty = true;
        this.pendingEnvOctDirty = true;
        this.skyViewSkipCount = 0;
        this.envOctSkipCount = 0;
        this.lastSkyViewAltKm = -1.0f;
        this.lastSkyViewRain = -1.0f;
        this.lastSkyViewThunder = -1.0f;
        this.lastSkyViewCloudCover = -1.0f;
        this.lastSkyViewTurbidity = -1.0f;
        this.lastSkyViewFlags = Integer.MIN_VALUE;
        this.lastEnvCamX = Double.NaN;
        this.lastEnvCamY = Double.NaN;
        this.lastEnvCamZ = Double.NaN;
        this.lastBuiltTurbidity = -1.0f;
        this.lastBuiltRain = -1.0f;
        this.lastGroundR = -1.0f;
        this.lastGroundG = -1.0f;
        this.lastGroundB = -1.0f;
        this.frameCounter = 0;
    }

    /**
     * Backward-compatible overload without weather/BSM inputs.
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            CelestialState celestial,
            Matrix4f invCurrUnjitteredVP,
            Matrix4f currUnjitteredVP,
            Matrix4f prevUnjitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cloudsEnabled
    ) {
        return prepareParams(
                cmd, frameIndex, ctx, celestial,
                invCurrUnjitteredVP, currUnjitteredVP, prevUnjitteredVP,
                camX, camY, camZ, timeSec, cloudsEnabled,
                null, null, 0.0f, 0.0f, 1536.0f, false
        );
    }

    /**
     * Packs {@code AtmosphereParams} for {@code frameIndex}, performs one-time initialization
     * for {@code dummyWhiteBsm}, {@code dummyZeroCoverage}, and {@code lunarMap2D}, and determines
     * whether per-frame LUT dispatches should run (Overworld only).
     *
     * @return {@code true} when the caller should invoke {@link #dispatchPreWindowASky},
     *         {@link #dispatchPreWindowAEnv}, and {@link #dispatchAerialWindowA} this frame;
     *         {@code false} when skipped (all LUTs are guaranteed to be in
     *         {@code SHADER_READ_ONLY_OPTIMAL} with valid params).
     */
    public boolean prepareParams(
            VkCommandBuffer cmd,
            int frameIndex,
            FrameLightingContext ctx,
            CelestialState celestial,
            Matrix4f invCurrUnjitteredVP,
            Matrix4f currUnjitteredVP,
            Matrix4f prevUnjitteredVP,
            double camX, double camY, double camZ,
            float timeSec,
            boolean cloudsEnabled,
            WeatherSimulationManager weatherMgr,
            Matrix4f cloudShadowVP,
            float bsmOriginX,
            float bsmOriginZ,
            float bsmHalfExtentM,
            boolean bsmActive
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || ctx == null || !isReady()) {
            this.activeThisFrame = false;
            return false;
        }

        Vector3f sunDir;
        float sunElev;
        Vector3f moonDir;
        float moonPhaseAngleRad;
        Vector3f moonRight;
        float moonAngRadius;
        Vector3f moonUp;
        float sunAngRadius;
        Vector3f moonSunLightDir;
        float moonPhaseFactor;
        float turbidity;
        float earthshine;
        float rain;
        float thunder;

        if (celestial != null) {
            sunDir = celestial.getVisualSunDir();
            sunElev = celestial.getSunElevation();
            moonDir = celestial.getVisualMoonDir();
            moonPhaseAngleRad = celestial.getMoonPhaseAngleRad();
            moonRight = celestial.getMoonRight();
            moonAngRadius = celestial.getMoonAngularRadiusRad();
            moonUp = celestial.getMoonUp();
            sunAngRadius = celestial.getSunAngularRadiusRad();
            moonSunLightDir = celestial.getMoonSunLightDir();
            moonPhaseFactor = celestial.getMoonPhaseFactor();
            turbidity = celestial.getMieTurbidity();
            earthshine = celestial.getEarthshineIntensity();
            rain = celestial.getRainLevel();
            thunder = celestial.getThunderLevel();
        } else {
            this.fallbackSunDir.set(ctx.sunDirX, ctx.sunDirY, ctx.sunDirZ);
            if (this.fallbackSunDir.lengthSquared() < 1.0e-6f) {
                this.fallbackSunDir.set(0.0f, 1.0f, 0.0f);
            } else {
                this.fallbackSunDir.normalize();
            }
            sunDir = this.fallbackSunDir;
            sunElev = ctx.rawSunElevation;
            this.fallbackMoonDir.set(-sunDir.x, -sunDir.y, -sunDir.z);
            moonDir = this.fallbackMoonDir;
            moonPhaseAngleRad = 0.0f;
            moonRight = this.fallbackRight;
            moonAngRadius = 0.025f;
            moonUp = this.fallbackUp;
            sunAngRadius = 0.0175f;
            moonSunLightDir = sunDir;
            moonPhaseFactor = 0.5f;
            earthshine = 0.04f;
            rain = ctx.rainLevel;
            thunder = ctx.thunderLevel;
            float weatherHum = (weatherMgr != null && weatherMgr.isActiveThisFrame() && weatherMgr.getCloudsParams() != null)
                    ? weatherMgr.getCloudsParams().humidity
                    : 0.5f;
            turbidity = CelestialState.computeMieTurbidity(rain, thunder, weatherHum);
        }

        float temp = ctx.biomeTemperature;
        float hum = ctx.biomeHumidity;
        float snowW = smoothstep(0.25f, 0.05f, temp);
        float desertW = smoothstep(0.75f, 0.95f, temp) * smoothstep(0.30f, 0.12f, hum);
        float groundR = lerp(0.15f, 0.26f, desertW);
        float groundG = lerp(0.16f, 0.23f, desertW);
        float groundB = lerp(0.18f, 0.19f, desertW);
        groundR = lerp(groundR, 0.58f, snowW);
        groundG = lerp(groundG, 0.62f, snowW);
        groundB = lerp(groundB, 0.68f, snowW);

        float camAltitudeKm = Math.clamp(
                0.20f + ((float) camY - 62.0f) * 0.001f + Math.max((float) camY - 175.0f, 0.0f) * 0.0115f,
                0.05f,
                99.9f
        );
        float cloudCover = (weatherMgr != null)
                ? weatherMgr.getMeanCloudCoverage()
                : (rain * 0.65f + thunder * 0.30f);
        float overcast = clamp01(rain * 0.45f + thunder * 0.45f);
        boolean weatherActive = (weatherMgr != null && weatherMgr.isActiveThisFrame());
        boolean classicPalette = (HybridConfig.SKY_PALETTE == HybridConfig.SkyPalette.CLASSIC);
        int apScaleTenths = Math.clamp(Math.round(HybridConfig.AERIAL_PERSPECTIVE_SCALE * 10.0f), 10, 600);
        int atmoFlags = (cloudsEnabled ? 1 : 0)
                | (bsmActive ? 2 : 0)
                | (weatherActive ? 4 : 0)
                | (classicPalette ? 8 : 0)
                | ((apScaleTenths & 0xFFF) << 16);

        this.pendingTurbidity = turbidity;
        this.pendingRain = rain;
        this.pendingGroundR = groundR;
        this.pendingGroundG = groundG;
        this.pendingGroundB = groundB;

        this.paramWriter.reset(paramsBuf)
                // offset 0: invCurrUnjitteredVP
                .putMat4(invCurrUnjitteredVP != null ? invCurrUnjitteredVP : this.identityMat)
                // offset 64: currUnjitteredVP
                .putMat4(currUnjitteredVP != null ? currUnjitteredVP : this.identityMat)
                // offset 128: prevUnjitteredVP
                .putMat4(prevUnjitteredVP != null ? prevUnjitteredVP : this.identityMat)
                // offset 192: cloudShadowVP
                .putMat4(cloudShadowVP != null ? cloudShadowVP : this.identityMat)
                // offset 256: visualSunDirAndElev
                .putVec4(sunDir.x, sunDir.y, sunDir.z, sunElev)
                // offset 272: visualMoonDirAndPhase
                .putVec4(moonDir.x, moonDir.y, moonDir.z, moonPhaseAngleRad)
                // offset 288: moonRightAndScale
                .putVec4(moonRight.x, moonRight.y, moonRight.z, moonAngRadius)
                // offset 304: moonUpAndSunRadius
                .putVec4(moonUp.x, moonUp.y, moonUp.z, sunAngRadius)
                // offset 320: moonSunLightDirAndInt
                .putVec4(moonSunLightDir.x, moonSunLightDir.y, moonSunLightDir.z, moonPhaseFactor)
                // offset 336: sunRadianceAndTurb (physical AM0 solar RGB, exact unit luma)
                .putVec4(
                        SUN_RADIANCE_SCALE * 1.08932f,
                        SUN_RADIANCE_SCALE * 0.97913f,
                        SUN_RADIANCE_SCALE * 0.94373f,
                        turbidity)
                // offset 352: moonRadianceAndEarth (physical Apollo-16/ROLO lunar RGB, exact unit luma; phase is in moonSunLightDirAndInt.w)
                .putVec4(
                        MOON_RADIANCE_SCALE * 1.20086f,
                        MOON_RADIANCE_SCALE * 0.96054f,
                        MOON_RADIANCE_SCALE * 0.79945f,
                        earthshine)
                // offset 368: camWorldPosAndTime (mod-4096 XZ avoids float32 precision drift far from spawn)
                .putVec4(
                        (float) (camX - Math.floor(camX / 4096.0) * 4096.0),
                        (float) camY,
                        (float) (camZ - Math.floor(camZ / 4096.0) * 4096.0),
                        timeSec)
                // offset 384: groundAlbedoAndPlanetH
                .putVec4(groundR, groundG, groundB, camAltitudeKm)
                // offset 400: weatherGlobal
                .putVec4(rain, thunder, cloudCover, overcast)
                // offset 416: cloudShadowBounds
                .putVec4(bsmOriginX, bsmOriginZ, bsmHalfExtentM, bsmActive ? 1.0f : 0.0f);
        // offset 432..495: lightning0..3
        for (int i = 0; i < 4; i++) {
            if (weatherMgr != null) {
                this.paramWriter.putVec4(
                        weatherMgr.getLightningCamRelX(i),
                        weatherMgr.getLightningCamRelY(i),
                        weatherMgr.getLightningCamRelZ(i),
                        weatherMgr.getLightningIntensity(i));
            } else {
                this.paramWriter.putVec4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        // offset 496: atmoFlagsAndFrame (.w carries renderDistanceBlocks * 1.42 >= 96 for aerial LUT scaling)
        float rdBlocks = (Float.isFinite(ctx.renderDistanceBlocks) && ctx.renderDistanceBlocks > 16.0f)
                ? ctx.renderDistanceBlocks : 256.0f;
        int apMaxDistBlocks = Math.max(96, Math.round(rdBlocks * 1.42f));
        this.paramWriter
                .putIVec4(ctx.dimMode, atmoFlags, this.frameCounter, apMaxDistBlocks)
                .finish(PARAMS_BYTES);

        Minecraft mc = Minecraft.getInstance();
        if (mc == null || !mc.isPaused()) {
            this.frameCounter++;
        }

        if (cmd != null && (!this.dummyBsmCleared || !this.dummyZeroCovCleared || !this.lunarMapInitialized)) {
            try (MemoryStack stack = stackPush()) {
                initOneTimeResources(stack, cmd, frameIndex);
            }
        }

        if (ctx.dimMode != EnvironmentState.DIM_OVERWORLD) {
            if (cmd != null) {
                try (MemoryStack stack = stackPush()) {
                    if (!this.lutsInitialized) {
                        this.dirtyTransAndMs = true;
                        this.pendingSkyViewDirty = true;
                        this.pendingEnvOctDirty = true;
                        dispatchPreWindowA(stack, cmd, frameIndex);
                        this.write1[0] = this.aerialPerspectiveLUT;
                        VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write1);
                        dispatchAerialWindowA(cmd, frameIndex);
                    }
                    ensureAllLutsReadable(stack, cmd);
                }
            }
            this.activeThisFrame = false;
            return false;
        }

        if (!this.lutsInitialized
                || Math.abs(turbidity - this.lastBuiltTurbidity) > TURBIDITY_REBUILD_EPS
                || Math.abs(rain - this.lastBuiltRain) > RAIN_REBUILD_EPS
                || Math.abs(groundR - this.lastGroundR) > GROUND_ALBEDO_REBUILD_EPS
                || Math.abs(groundG - this.lastGroundG) > GROUND_ALBEDO_REBUILD_EPS
                || Math.abs(groundB - this.lastGroundB) > GROUND_ALBEDO_REBUILD_EPS) {
            this.dirtyTransAndMs = true;
        }

        this.pendingSkyViewAltKm = camAltitudeKm;
        this.pendingSkyViewSunDir.set(sunDir);
        this.pendingSkyViewMoonDir.set(moonDir);
        this.pendingSkyViewThunder = thunder;
        this.pendingSkyViewCloudCover = cloudCover;
        this.pendingSkyViewFlags = atmoFlags;
        this.pendingEnvCamX = camX;
        this.pendingEnvCamY = camY;
        this.pendingEnvCamZ = camZ;

        boolean auroraActive = (sunElev < -0.10f && snowW > 0.01f);
        boolean skyViewDirty = !this.skyViewInitialized
                || this.dirtyTransAndMs
                || Math.abs(camAltitudeKm - this.lastSkyViewAltKm) > 0.005f
                || sunDir.dot(this.lastSkyViewSunDir) < 0.999995f
                || moonDir.dot(this.lastSkyViewMoonDir) < 0.999995f
                || Math.abs(rain - this.lastSkyViewRain) > 0.005f
                || Math.abs(thunder - this.lastSkyViewThunder) > 0.005f
                || Math.abs(cloudCover - this.lastSkyViewCloudCover) > 0.01f
                || Math.abs(turbidity - this.lastSkyViewTurbidity) > 0.01f
                || atmoFlags != this.lastSkyViewFlags
                || (auroraActive && this.skyViewSkipCount >= 1)
                || this.skyViewSkipCount >= 3;
        this.pendingSkyViewDirty = skyViewDirty;

        boolean envCamMoved = !Double.isFinite(this.lastEnvCamX)
                || Math.abs(camX - this.lastEnvCamX) > 4.0
                || Math.abs(camY - this.lastEnvCamY) > 2.0
                || Math.abs(camZ - this.lastEnvCamZ) > 4.0;
        this.pendingEnvOctDirty = !this.envOctInitialized
                || skyViewDirty
                || envCamMoved
                || this.envOctSkipCount >= 1;

        this.activeThisFrame = true;
        return true;
    }

    private void initOneTimeResources(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        if (!this.dummyBsmCleared && this.dummyWhiteBsm != null) {
            this.dummyWhiteBsm.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkClearColorValue clear = VkClearColorValue.calloc(stack);
            clear.float32(0, 1.0f);
            clear.float32(1, 1.0f);
            clear.float32(2, 1.0f);
            clear.float32(3, 1.0f);
            VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
            range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            vkCmdClearColorImage(cmd, this.dummyWhiteBsm.getId(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
            this.write1[0] = this.dummyWhiteBsm;
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.write1);
            this.dummyBsmCleared = true;
        }

        if (!this.dummyZeroCovCleared && this.dummyZeroCoverage != null) {
            this.dummyZeroCoverage.transitionImageLayout(stack, cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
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
            vkCmdClearColorImage(cmd, this.dummyZeroCoverage.getId(),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
            this.write1[0] = this.dummyZeroCoverage;
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.write1);
            this.dummyZeroCovCleared = true;
        }

        if (!this.lunarMapInitialized && this.lunarMap2D != null && this.lunarInitPipeline != null) {
            this.write1[0] = this.lunarMap2D;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write1);
            this.lunarOutDesc.setImage(this.lunarMap2D);
            this.lunarInitPipeline.dispatch(cmd, frameIndex,
                    HybridResourceUtil.divUp(LUNAR_MAP_DIM, 8),
                    HybridResourceUtil.divUp(LUNAR_MAP_DIM, 8), 1);
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.write1);
            this.lunarMapInitialized = true;
        }
    }

    /**
     * Backward-compatible wrapper dispatching both {@link #dispatchPreWindowASky} and
     * {@link #dispatchPreWindowAEnv} with no weather/BSM inputs.
     */
    public void dispatchPreWindowA(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        dispatchPreWindowASky(stack, cmd, frameIndex);
        dispatchPreWindowAEnv(stack, cmd, frameIndex, null, this.dummyWhiteBsm);
    }

    /**
     * Sub-batch 1a: rebuilds dirty spectral transmittance, multi-scattering, and sky irradiance LUTs
     * and updates sky-view LUT prior to Window A. Leaves {@code skyViewLUT} in
     * {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void dispatchPreWindowASky(MemoryStack stack, VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || !isReady()) {
            return;
        }

        if (this.dirtyTransAndMs) {
            this.write3[0] = this.transmittanceLUT;
            this.write3[1] = this.transSpecLo;
            this.write3[2] = this.transSpecHi;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.write3);
            this.transParamsDesc.setBuffer(paramsBuf);
            this.transOutDesc.setImage(this.transmittanceLUT);
            this.transOutSpecLoDesc.setImage(this.transSpecLo);
            this.transOutSpecHiDesc.setImage(this.transSpecHi);
            this.transmittancePipeline.dispatch(cmd, frameIndex,
                    HybridResourceUtil.divUp(TRANSMITTANCE_W, 8),
                    HybridResourceUtil.divUp(TRANSMITTANCE_H, 8), 1);

            // readInFragment = true ensures transmittanceLUT is immediately valid for both
            // atmo_env_oct.comp and fragment readers (e.g. terrain_translucent.fsh).
            this.read3[0] = this.transmittanceLUT;
            this.read3[1] = this.transSpecLo;
            this.read3[2] = this.transSpecHi;
            this.write3[0] = this.multiScatSpecLo;
            this.write3[1] = this.multiScatSpecHi;
            this.write3[2] = this.multiScat2ndMom;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.read3, this.write3, true);
            this.msParamsDesc.setBuffer(paramsBuf);
            this.msTransSpecLoDesc.setImage(this.transSpecLo);
            this.msTransSpecHiDesc.setImage(this.transSpecHi);
            this.msOutLoDesc.setImage(this.multiScatSpecLo);
            this.msOutHiDesc.setImage(this.multiScatSpecHi);
            this.msOut2ndMomDesc.setImage(this.multiScat2ndMom);
            this.multiScatPipeline.dispatch(cmd, frameIndex, MULTISCAT_DIM, MULTISCAT_DIM, 1);

            this.read3[0] = this.multiScatSpecLo;
            this.read3[1] = this.multiScatSpecHi;
            this.read3[2] = this.multiScat2ndMom;
            this.write1[0] = this.skyIrradianceLUT;
            VulkanImage.batchTransitionToCompute(stack, cmd, this.read3, this.write1);
            this.irrParamsDesc.setBuffer(paramsBuf);
            this.irrTransSpecLoDesc.setImage(this.transSpecLo);
            this.irrTransSpecHiDesc.setImage(this.transSpecHi);
            this.irrMultiScatLoDesc.setImage(this.multiScatSpecLo);
            this.irrMultiScatHiDesc.setImage(this.multiScatSpecHi);
            this.irrOutDesc.setImage(this.skyIrradianceLUT);
            this.irradiancePipeline.dispatch(cmd, frameIndex, IRRADIANCE_W, IRRADIANCE_H, 1);

            this.read1[0] = this.skyIrradianceLUT;
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.read1);

            this.lutsInitialized = true;
            this.dirtyTransAndMs = false;
            this.pendingSkyViewDirty = true;
            this.lastBuiltTurbidity = this.pendingTurbidity;
            this.lastBuiltRain = this.pendingRain;
            this.lastGroundR = this.pendingGroundR;
            this.lastGroundG = this.pendingGroundG;
            this.lastGroundB = this.pendingGroundB;
        }

        if (!this.pendingSkyViewDirty && this.skyViewInitialized) {
            this.skyViewSkipCount++;
            return;
        }

        this.read6[0] = this.transSpecLo;
        this.read6[1] = this.transSpecHi;
        this.read6[2] = this.multiScatSpecLo;
        this.read6[3] = this.multiScatSpecHi;
        this.read6[4] = this.multiScat2ndMom;
        this.read6[5] = this.skyIrradianceLUT;
        this.write1[0] = this.skyViewLUT;
        VulkanImage.batchTransitionToCompute(stack, cmd, this.read6, this.write1);
        this.svParamsDesc.setBuffer(paramsBuf);
        this.svTransSpecLoDesc.setImage(this.transSpecLo);
        this.svTransSpecHiDesc.setImage(this.transSpecHi);
        this.svMultiScatLoDesc.setImage(this.multiScatSpecLo);
        this.svMultiScatHiDesc.setImage(this.multiScatSpecHi);
        this.svMultiScat2ndMomDesc.setImage(this.multiScat2ndMom);
        this.svIrradianceDesc.setImage(this.skyIrradianceLUT);
        this.svOutDesc.setImage(this.skyViewLUT);
        this.skyViewPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(SKYVIEW_W, 8),
                HybridResourceUtil.divUp(SKYVIEW_H, 8), 1);

        this.read1[0] = this.skyViewLUT;
        VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.read1);

        this.skyViewInitialized = true;
        this.pendingSkyViewDirty = false;
        this.skyViewSkipCount = 0;
        this.lastSkyViewAltKm = this.pendingSkyViewAltKm;
        this.lastSkyViewSunDir.set(this.pendingSkyViewSunDir);
        this.lastSkyViewMoonDir.set(this.pendingSkyViewMoonDir);
        this.lastSkyViewRain = this.pendingRain;
        this.lastSkyViewThunder = this.pendingSkyViewThunder;
        this.lastSkyViewCloudCover = this.pendingSkyViewCloudCover;
        this.lastSkyViewTurbidity = this.pendingTurbidity;
        this.lastSkyViewFlags = this.pendingSkyViewFlags;
    }

    /**
     * Sub-batch 1b: updates the octahedral sky/cloud environment LUT ({@code atmo_env_oct.comp})
     * using {@code skyViewLUT}, {@code WeatherParams}, {@code cloudCoverageMap}, and {@code cloudNoise2D}.
     * Leaves {@code skyCloudEnvLUT} in {@code GENERAL} so the caller's existing Window A pre-barrier
     * transitions it (along with {@code beerShadowMap}, which {@code atmo_env_oct.comp} does not bind)
     * into {@code SHADER_READ_ONLY_OPTIMAL} with {@code readInFragment = true} at zero extra cost.
     */
    public void dispatchPreWindowAEnv(
            MemoryStack stack,
            VkCommandBuffer cmd,
            int frameIndex,
            WeatherSimulationManager weatherMgr,
            VulkanImage beerShadowMap
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || !isReady()) {
            return;
        }
        if (!this.pendingEnvOctDirty && this.envOctInitialized) {
            this.envOctSkipCount++;
            return;
        }

        StorageBuffer weatherParamsBuf = (weatherMgr != null && weatherMgr.getParamsBuffer(frameIndex) != null)
                ? weatherMgr.getParamsBuffer(frameIndex)
                : paramsBuf;
        VulkanImage covMap = (weatherMgr != null && weatherMgr.getCloudCoverageMap() != null)
                ? weatherMgr.getCloudCoverageMap()
                : this.dummyZeroCoverage;
        VulkanImage noise2D = (weatherMgr != null && weatherMgr.getCloudNoise2D() != null)
                ? weatherMgr.getCloudNoise2D()
                : this.dummyWhiteBsm;

        this.read4[0] = this.skyViewLUT;
        this.read4[1] = covMap;
        this.read4[2] = noise2D;
        this.read4[3] = this.transmittanceLUT;
        this.write1[0] = this.skyCloudEnvLUT;
        // readInFragment = true keeps skyViewLUT, cloudCoverageMap, and transmittanceLUT visible to terrain_translucent.fsh.
        VulkanImage.batchTransitionCompute(stack, cmd, this.read4, this.write1, null, true);

        this.envParamsDesc.setBuffer(paramsBuf);
        this.envWeatherParamsDesc.setBuffer(weatherParamsBuf);
        this.envSkyViewDesc.setImage(this.skyViewLUT);
        this.envOutDesc.setImage(this.skyCloudEnvLUT);
        this.envCoverageDesc.setImage(covMap);
        this.envNoise2DDesc.setImage(noise2D);
        this.envTransDesc.setImage(this.transmittanceLUT);
        this.envIrradianceDesc.setImage(this.skyIrradianceLUT);
        this.envOctPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(ENV_OCT_W, 8),
                HybridResourceUtil.divUp(ENV_OCT_H, 8), 1);

        this.envOctInitialized = true;
        this.pendingEnvOctDirty = false;
        this.envOctSkipCount = 0;
        this.lastEnvCamX = this.pendingEnvCamX;
        this.lastEnvCamY = this.pendingEnvCamY;
        this.lastEnvCamZ = this.pendingEnvCamZ;
    }

    /**
     * Dispatches the camera-frustum aerial perspective volume LUT inside Window A.
     * Caller owns {@code aerialPerspectiveLUT} layout transitions via Window A write batch
     * and post-Window B read batch.
     */
    public void dispatchAerialWindowA(VkCommandBuffer cmd, int frameIndex) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || this.aerialLutPipeline == null) {
            return;
        }
        this.aerialParamsDesc.setBuffer(paramsBuf);
        this.aerialTransSpecLoDesc.setImage(this.transSpecLo);
        this.aerialTransSpecHiDesc.setImage(this.transSpecHi);
        this.aerialMultiScatLoDesc.setImage(this.multiScatSpecLo);
        this.aerialMultiScatHiDesc.setImage(this.multiScatSpecHi);
        this.aerialOutDesc.setImage(this.aerialPerspectiveLUT);
        this.aerialLutPipeline.dispatch(cmd, frameIndex,
                HybridResourceUtil.divUp(AERIAL_DIM, 8),
                HybridResourceUtil.divUp(AERIAL_DIM, 8), 1);
    }

    /**
     * Ensures all atmosphere LUTs are in {@code SHADER_READ_ONLY_OPTIMAL} (no-op for images
     * already in that layout). Used for non-Overworld dimensions and first-frame fallback.
     */
    public void ensureAllLutsReadable(MemoryStack stack, VkCommandBuffer cmd) {
        VulkanImage.batchTransitionToShaderRead(stack, cmd, this.allLutsBatch);
    }

    public StorageBuffer getParamsBuffer(int frameIndex) {
        return this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
    }

    public VulkanImage getLunarMap2D() {
        return this.lunarMap2D;
    }

    public VulkanImage getTransmittanceLUT() {
        return this.transmittanceLUT;
    }

    public VulkanImage getMultiScatLUT() {
        return this.multiScatSpecLo;
    }

    public VulkanImage getSkyIrradianceLUT() {
        return this.skyIrradianceLUT;
    }

    public VulkanImage getTransSpecLo() {
        return this.transSpecLo;
    }

    public VulkanImage getTransSpecHi() {
        return this.transSpecHi;
    }

    public VulkanImage getMultiScatSpecLo() {
        return this.multiScatSpecLo;
    }

    public VulkanImage getMultiScatSpecHi() {
        return this.multiScatSpecHi;
    }

    public VulkanImage getMultiScat2ndMom() {
        return this.multiScat2ndMom;
    }

    public VulkanImage getSkyViewLUT() {
        return this.skyViewLUT;
    }

    public VulkanImage getSkyCloudEnvLUT() {
        return this.skyCloudEnvLUT;
    }

    public VulkanImage getAerialPerspectiveLUT() {
        return this.aerialPerspectiveLUT;
    }

    public VulkanImage getDummyWhiteBsm() {
        return this.dummyWhiteBsm;
    }

    public boolean isReady() {
        return this.paramsBuffers != null
                && this.lunarMap2D != null
                && this.transmittanceLUT != null
                && this.transSpecLo != null
                && this.transSpecHi != null
                && this.multiScatSpecLo != null
                && this.multiScatSpecHi != null
                && this.multiScat2ndMom != null
                && this.skyIrradianceLUT != null
                && this.skyViewLUT != null
                && this.skyCloudEnvLUT != null
                && this.aerialPerspectiveLUT != null
                && this.dummyWhiteBsm != null
                && this.dummyZeroCoverage != null
                && this.lunarInitPipeline != null
                && this.transmittancePipeline != null
                && this.multiScatPipeline != null
                && this.irradiancePipeline != null
                && this.skyViewPipeline != null
                && this.envOctPipeline != null
                && this.aerialLutPipeline != null;
    }

    public boolean isActiveThisFrame() {
        return this.activeThisFrame;
    }

    private static float clamp01(float v) {
        if (!Float.isFinite(v)) {
            return 0.0f;
        }
        return Math.max(0.0f, Math.min(1.0f, v));
    }

    private static float lerp(float a, float b, float t) {
        return a + (b - a) * t;
    }

    private static float smoothstep(float edge0, float edge1, float x) {
        if (!Float.isFinite(x) || edge0 == edge1) {
            return 0.0f;
        }
        float t = clamp01((x - edge0) / (edge1 - edge0));
        return t * t * (3.0f - 2.0f * t);
    }
}
