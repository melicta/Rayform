package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.levelgen.Heightmap;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.render.profiling.hud.CpuFrameTimings;
import net.vulkanmod.vulkan.RenderTargetKind;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.Framebuffer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.pass.DefaultMainPass;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.ReferencePathTracer;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4d;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkEventCreateInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkMemoryBarrier2;
import org.lwjgl.vulkan.VkMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.nio.LongBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdBeginRenderingKHR;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdEndRenderingKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Coordinates the hybrid path tracing frame pipeline: 2-cascade directional {@link ShadowMap},
 * optional ray-tracing acceleration structures ({@link RtAccelerationManager}), jittered
 * {@link MrtGbuffer} world pass, overlapped compute lighting/GI/volumetrics/clouds/SHaRC
 * (Pre-Window A, Window A, and Window B), SVGF denoising, half-res RT specular, volumetric
 * HDR composition, single-pass translucent terrain, deferred forward HDR entities, temporal
 * upscaling (FSR 3 / DLSS / fallback), native-res rain &amp; first-person hand rendering, and
 * post-process exposure/bloom/AgX tonemap presentation into the {@link SwapChain}.
 */
public class HybridWorldRenderer {

    private static final int HALTON_MIN_LENGTH = 8;
    private static final int HALTON_MAX_LENGTH = 64;

    private static HybridWorldRenderer instance;

    private final FrameLightingContext frameContext = new FrameLightingContext();
    private final CelestialState celestialState = new CelestialState();
    private final MovingEntityTracker movingEntityTracker = new MovingEntityTracker();
    private final ModelPartMotionTracker modelPartMotionTracker = new ModelPartMotionTracker();
    private final EntityPartProxyCollector entityPartProxyCollector = new EntityPartProxyCollector();
    private final HybridScreenshotHelper screenshotHelper = new HybridScreenshotHelper();

    private final Matrix4f currUnjitteredProj = new Matrix4f();
    private final Matrix4f currJitteredProj = new Matrix4f();
    private final Matrix4f currModelView = new Matrix4f();
    private final Matrix4f currUnjitteredVP = new Matrix4f();
    private final Matrix4f currJitteredVP = new Matrix4f();
    private final Matrix4f prevUnjitteredVP = new Matrix4f();
    private final Matrix4f invCurrUnjitteredVP = new Matrix4f();
    private final Matrix4f invCurrMVP = new Matrix4f();
    private final Matrix4d tmpJitteredVPD = new Matrix4d();
    private final Matrix4d tmpModelViewD = new Matrix4d();
    private final Vector3f cameraDelta = new Vector3f();

    private MrtGbuffer mrtGbuffer;
    private ShadowMap shadowMap;
    private VoxelWorldManager voxelWorldManager;
    private LightGridManager lightGridManager;
    private DynamicEntityLightManager dynamicEntityLightManager;
    private RtAccelerationManager rtAccelerationManager;
    private SharcRadianceCache sharcRadianceCache;
    private RtSpecularManager rtSpecularManager;
    private ReferencePathTracer referencePathTracer;
    private DirectLightManager directLightManager;
    private GiManager giManager;
    private SvgfDenoiserManager svgfDenoiserManager;
    private StbnManager stbnManager;
    private AtmosphereManager atmosphereManager;
    private WeatherSimulationManager weatherSimulationManager;
    private VolumetricManager volumetricManager;
    private TranslucentPassManager translucentPassManager;
    private ForwardEntityPassManager forwardEntityPassManager;
    private UpscalerManager upscalerManager;
    private RainParticleManager rainParticleManager;
    private PostProcessManager postProcessManager;
    private VulkanImage handDepth;
    private boolean usingSwapChainHandDepth = false;
    private GraphicsPipeline debugCompositePipeline;
    private StorageBufferDescriptor debugLightGridDesc;
    private int bakedCompositeColorFormat = VK_FORMAT_UNDEFINED;
    private int bakedCompositeDepthFormat = VK_FORMAT_UNDEFINED;

    private final VulkanImage[] windowAReadBatch = new VulkanImage[15];
    private final VulkanImage[] windowAWriteBatch = new VulkanImage[10];
    private final VulkanImage[] windowARwBatch = new VulkanImage[2];
    private final VulkanImage[] windowBReadBatch = new VulkanImage[8];
    private final VulkanImage[] windowBWriteBatch = new VulkanImage[9];
    private final VulkanImage[] windowBRwBatch = new VulkanImage[1];
    private final VulkanImage[] postWindowBComputeReadBatch = new VulkanImage[5];
    private final VulkanImage[] postWindowBFragReadBatch = new VulkanImage[7];
    private long[] winAEvents;

    private int displayWidth;
    private int displayHeight;
    private int renderWidth;
    private int renderHeight;
    private float currJitterX = 0.0f;
    private float currJitterY = 0.0f;
    private float prevJitterX = 0.0f;
    private float prevJitterY = 0.0f;
    private int frameCounter = 0;
    private int haltonFrameCounter = 0;
    private int worldFrameCounter = 0;

    private double prevCamX;
    private double prevCamY;
    private double prevCamZ;
    private double pendingCamX;
    private double pendingCamY;
    private double pendingCamZ;
    private final Vector3f prevForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private final Vector3f currForward = new Vector3f(0.0f, 0.0f, -1.0f);
    private boolean hasPrevForward = false;
    private CameraType prevCameraType = null;
    private boolean pendingLevelReset = true;
    private volatile boolean pendingRenderScaleResize = false;
    private volatile boolean pendingUpscalerReinit = false;
    private volatile boolean pendingShadowResize = false;
    private volatile boolean pendingCloudResize = false;
    private volatile boolean pendingRtReinit = false;
    private volatile boolean pendingRtPipelineReinit = false;
    private boolean frameWasFirst = true;
    private boolean hasPrevFrame = false;
    private long lastTimeNs = 0L;
    private double accumulatedTimeSec = 0.0;
    private final BlockPos.MutableBlockPos eyeBlockPos = new BlockPos.MutableBlockPos();
    private float smoothEyeSkyLight = 1.0f;
    private boolean hasSmoothEyeSkyLight = false;
    private float smoothRainWetness = 0.0f;
    private boolean hasSmoothRainWetness = false;
    private float smoothBiomeTemp = 0.65f;
    private float smoothBiomeHum = 0.45f;
    private float smoothedColdBiomeWeight = 0.0f;
    private boolean hasSmoothBiome = false;
    private boolean tonemapHudActive = false;
    private boolean pendingPostProcessAndPresent = false;
    private boolean pendingPipelineReady = false;
    private boolean pendingCameraCut = false;
    private boolean pendingValidForward = false;
    private CameraType pendingCurrCameraType = null;
    private final float[] forwardBlockLightTint = new float[]{
            LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_R,
            LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_G,
            LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_B
    };
    private final float[] forwardBlockLightPos = new float[4];
    private boolean handPassOpen = false;
    private boolean handPassProfileActive = false;
    private boolean preFrameColorClearSkipped = false;
    private boolean preFrameDepthClearSkipped = false;

    /**
     * Returns true only when this renderer is fully initialized for the current SwapChain
     * dimensions with no pending reconfigurations, guaranteeing that {@code finishPostProcessAndPresent()}
     * will overwrite 100% of SwapChain color (or fall back to clearing it if {@code !pipelineReady}).
     */
    public boolean canGuaranteeSwapChainOverwrite(Renderer renderer) {
        if (renderer == null || !HybridConfig.ENABLED
                || HybridConfig.DEBUG_VIEW != HybridConfig.DebugView.LIT) {
            return false;
        }
        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || !swapChain.hasImages()) {
            return false;
        }
        int scW = swapChain.getWidth();
        int scH = swapChain.getHeight();
        if (scW <= 0 || scH <= 0
                || this.displayWidth != scW || this.displayHeight != scH
                || this.renderWidth <= 0 || this.renderHeight <= 0) {
            return false;
        }
        if (this.pendingRenderScaleResize || this.pendingUpscalerReinit
                || this.pendingShadowResize || this.pendingCloudResize
                || this.pendingRtReinit || this.pendingRtPipelineReinit) {
            return false;
        }
        return this.worldFrameCounter > 0
                && this.mrtGbuffer != null
                && this.directLightManager != null
                && this.giManager != null
                && this.volumetricManager != null
                && this.postProcessManager != null
                && this.upscalerManager != null;
    }

    public boolean isUsingSwapChainHandDepth(Renderer renderer) {
        return this.usingSwapChainHandDepth && getReusableSwapChainDepth(renderer) != null;
    }

    public void markPreFrameClearSkipped(boolean colorSkipped, boolean depthSkipped) {
        this.preFrameColorClearSkipped = colorSkipped;
        this.preFrameDepthClearSkipped = depthSkipped;
    }

    public static void registerUniforms() {
        HybridUniformBank.registerUniforms();
    }

    public static HybridWorldRenderer getInstance() {
        return instance;
    }

    public void init() {
        instance = this;
        HybridUniformBank.ensureAllocated();
        HybridConfig.logStartupConfig();

        SwapChain swapChain = Renderer.getInstance().getSwapChain();
        this.displayWidth = Math.max(1, swapChain.getWidth());
        this.displayHeight = Math.max(1, swapChain.getHeight());
        this.renderWidth = HybridConfig.computeRenderWidth(this.displayWidth);
        this.renderHeight = HybridConfig.computeRenderHeight(this.displayHeight);
        updateRenderSizeUniform();

        this.mrtGbuffer = new MrtGbuffer(this.renderWidth, this.renderHeight);
        this.shadowMap = new ShadowMap();
        this.shadowMap.setCelestialState(this.celestialState);
        this.shadowMap.setFrameContext(this.frameContext);
        this.shadowMap.init();

        this.atmosphereManager = new AtmosphereManager();
        this.atmosphereManager.init(Renderer.getFramesNum());
        this.weatherSimulationManager = new WeatherSimulationManager();
        this.weatherSimulationManager.init(Renderer.getFramesNum());
        this.frameContext.celestial = this.celestialState;

        this.voxelWorldManager = new VoxelWorldManager();
        this.voxelWorldManager.init(Renderer.getFramesNum());

        this.lightGridManager = new LightGridManager();
        this.lightGridManager.init(Renderer.getFramesNum());

        this.dynamicEntityLightManager = new DynamicEntityLightManager();
        this.dynamicEntityLightManager.init(Renderer.getFramesNum());

        this.rtAccelerationManager = new RtAccelerationManager();
        this.rtAccelerationManager.init(Renderer.getFramesNum());

        this.sharcRadianceCache = new SharcRadianceCache();
        this.sharcRadianceCache.init(Renderer.getFramesNum());

        this.rtSpecularManager = new RtSpecularManager();
        this.rtSpecularManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.referencePathTracer = new ReferencePathTracer();
        this.referencePathTracer.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.directLightManager = new DirectLightManager();
        this.directLightManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.giManager = new GiManager();
        this.giManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.svgfDenoiserManager = new SvgfDenoiserManager();
        this.svgfDenoiserManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());

        this.stbnManager = new StbnManager();
        this.stbnManager.init();

        this.volumetricManager = new VolumetricManager();
        this.volumetricManager.init(this.renderWidth, this.renderHeight, Renderer.getFramesNum());
        this.rtSpecularManager.setPuddleLut(this.volumetricManager.getPuddleLut());

        this.translucentPassManager = new TranslucentPassManager();
        this.translucentPassManager.init(this.renderWidth, this.renderHeight);

        this.forwardEntityPassManager = new ForwardEntityPassManager();

        this.rainParticleManager = new RainParticleManager();
        this.rainParticleManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum());

        this.upscalerManager = new UpscalerManager();
        this.upscalerManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum());

        createHandDepthTarget();
        createWinAEvents(Renderer.getFramesNum());

        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        int swapFmt = mainFb != null ? mainFb.getFormat() : VK_FORMAT_UNDEFINED;
        this.postProcessManager = new PostProcessManager();
        this.postProcessManager.init(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, Renderer.getFramesNum(), swapFmt);

        createDebugCompositePipeline();
    }

    private void createDebugCompositePipeline() {
        this.debugCompositePipeline = HybridResourceUtil.cleanUpPipeline(this.debugCompositePipeline);

        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        int colorFormat = mainFb.getFormat();
        int depthFormat = mainFb.getDepthFormat();

        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "gbuffer_debug")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "gbuffer_debug")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_FRAGMENT_BIT)
                        .addUniform("int", "HybridDebugView")
                        .addUniform("mat4", "InvCurrUnjitteredVP")
                        .addUniform("vec4", "VoxelCamOffset")
                        .addUniform("vec4", "VoxelOriginMod")
                        .addUniform("vec4", "LightGridCamOffset")
                        .addUniform("vec4", "LightGridOriginInfo")
                        .addUniform("vec4", "SunColorAndElev")
                        .build())
                .addImageDescriptor(1, "sampler2D", "GAlbedo", 0)
                .addImageDescriptor(2, "sampler2D", "GNormalMat", 1)
                .addImageDescriptor(3, "sampler2D", "GMotion", 2)
                .addImageDescriptor(4, "sampler2D", "GEmissive", 3)
                .addImageDescriptor(5, "sampler2D", "GShadow", 4)
                .addImageDescriptor(6, "usampler3D", "VoxelOccupancy", 5)
                .addImageDescriptor(7, "sampler3D", "VoxelAlbedoEmit", 6)
                .addImageDescriptor(8, "usampler3D", "VoxelSupermask", 7)
                .addImageDescriptor(10, "sampler2D", "GDepth", 8)
                .addImageDescriptor(11, "sampler2D", "GDenoisedLight", 9)
                .addImageDescriptor(13, "sampler2D", "GGiHalf", 10)
                .addImageDescriptor(14, "sampler2D", "GSunLight", 11)
                .addImageDescriptor(15, "sampler2D", "GHdrColor", 12)
                .addImageDescriptor(16, "sampler2D", "GUpscaledHdr", 13)
                .addImageDescriptor(17, "sampler2D", "GDenoisedGi", 14)
                .build();

        this.debugLightGridDesc = new StorageBufferDescriptor(9, "LightGridBuf", VK_SHADER_STAGE_FRAGMENT_BIT);

        this.debugCompositePipeline = PipelineManager.createHybridPipeline(
                "gbuffer_debug",
                "hybrid",
                config,
                CustomVertexFormat.NONE,
                new int[]{colorFormat},
                depthFormat,
                this.debugLightGridDesc
        );

        this.bakedCompositeColorFormat = colorFormat;
        this.bakedCompositeDepthFormat = depthFormat;
    }

    private void ensureCompositePipelinesMatchFormat() {
        ensureCompositePipelinesMatchFormat(false);
    }

    private void ensureCompositePipelinesMatchFormat(boolean alreadyIdle) {
        Framebuffer mainFb = Renderer.getInstance().getMainPass().getMainFramebuffer();
        if (mainFb == null) {
            return;
        }
        int colorFormat = mainFb.getFormat();
        int depthFormat = mainFb.getDepthFormat();
        if (colorFormat == VK_FORMAT_UNDEFINED || depthFormat == VK_FORMAT_UNDEFINED) {
            return;
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.ensurePresentPipelineMatchesFormat(colorFormat, alreadyIdle);
        }
        if (this.debugCompositePipeline == null
                || colorFormat != this.bakedCompositeColorFormat
                || depthFormat != this.bakedCompositeDepthFormat) {
            if (this.debugCompositePipeline != null && !alreadyIdle) {
                Vulkan.waitIdle();
            }
            createDebugCompositePipeline();
        }
    }

    public void onLevelChanged(ClientLevel newLevel) {
        resetWorldState();
    }

    public void onAllChanged() {
        resetWorldState();
    }

    private void resetWorldState() {
        if (this.shadowMap != null) {
            this.shadowMap.resetTracking();
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.resetTracking();
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.resetTracking();
        }
        if (this.dynamicEntityLightManager != null) {
            this.dynamicEntityLightManager.reset();
        }
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.resetWorldState();
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.resetHistory();
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.resetHistory();
        }
        if (this.referencePathTracer != null) {
            this.referencePathTracer.resetAccumulation();
        }
        if (this.directLightManager != null) {
            this.directLightManager.resetHistory();
        }
        if (this.giManager != null) {
            this.giManager.resetHistory();
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.resetHistory();
        }
        if (this.atmosphereManager != null) {
            this.atmosphereManager.resetHistory();
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.resetHistory();
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.resetHistory();
        }
        this.movingEntityTracker.reset();
        this.modelPartMotionTracker.reset();
        this.entityPartProxyCollector.reset();
        if (this.forwardEntityPassManager != null) {
            this.forwardEntityPassManager.resetFrame();
        }
        this.pendingPostProcessAndPresent = false;
        this.handPassProfileActive = false;
        MemoryUtil.memPutFloat(HybridUniformBank.getHybridMovingEntityMeta().ptr, 0.0f);
        if (this.upscalerManager != null) {
            this.upscalerManager.requestReset();
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.resetState();
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.requestReset(true);
        }
        this.hasPrevFrame = false;
        this.frameWasFirst = true;
        this.hasPrevForward = false;
        this.prevCameraType = null;
        this.pendingLevelReset = true;
        this.worldFrameCounter = 0;
        this.haltonFrameCounter = 0;
        this.prevJitterX = 0.0f;
        this.prevJitterY = 0.0f;
        this.cameraDelta.zero();
        this.lastTimeNs = 0L;
        this.hasSmoothEyeSkyLight = false;
        this.smoothRainWetness = 0.0f;
        this.hasSmoothRainWetness = false;
        this.smoothBiomeTemp = 0.65f;
        this.smoothBiomeHum = 0.45f;
        this.smoothedColdBiomeWeight = 0.0f;
        this.hasSmoothBiome = false;
    }

    public void scheduleRenderScaleResize() {
        this.pendingRenderScaleResize = true;
    }

    public void scheduleUpscalerReinit() {
        this.pendingUpscalerReinit = true;
    }

    public void scheduleShadowResolutionResize() {
        this.pendingShadowResize = true;
    }

    public void scheduleCloudResize() {
        this.pendingCloudResize = true;
    }

    public void scheduleRtReinit() {
        this.pendingRtReinit = true;
    }

    public void scheduleRtPipelineReinit() {
        this.pendingRtPipelineReinit = true;
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.shadowMap != null) {
            this.shadowMap.recreateForFrames(newFramesNum);
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.recreateForFrames(newFramesNum);
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.recreateForFrames(newFramesNum);
        }
        if (this.dynamicEntityLightManager != null) {
            this.dynamicEntityLightManager.recreateForFrames(newFramesNum);
        }
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.recreateForFrames(newFramesNum);
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.recreateForFrames(newFramesNum);
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.recreateForFrames(newFramesNum);
        }
        if (this.referencePathTracer != null) {
            this.referencePathTracer.recreateForFrames(newFramesNum);
        }
        if (this.directLightManager != null) {
            this.directLightManager.recreateForFrames(newFramesNum);
        }
        if (this.giManager != null) {
            this.giManager.recreateForFrames(newFramesNum);
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.recreateForFrames(newFramesNum);
        }
        if (this.atmosphereManager != null) {
            this.atmosphereManager.recreateForFrames(newFramesNum);
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.recreateForFrames(newFramesNum);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.recreateForFrames(newFramesNum);
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.recreateForFrames(newFramesNum);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.recreateForFrames(newFramesNum);
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.recreateForFrames(newFramesNum);
        }
        createWinAEvents(newFramesNum);
    }

    public void onResize(int swapWidth, int swapHeight) {
        onResizeInternal(swapWidth, swapHeight, false);
    }

    private void onResizeInternal(int swapWidth, int swapHeight, boolean alreadyIdle) {
        if (swapWidth <= 0 || swapHeight <= 0) {
            return;
        }
        ensureCompositePipelinesMatchFormat(alreadyIdle);

        int newDisplayW = swapWidth;
        int newDisplayH = swapHeight;
        int newWidth = HybridConfig.computeRenderWidth(newDisplayW);
        int newHeight = HybridConfig.computeRenderHeight(newDisplayH);
        if (newWidth == this.renderWidth && newHeight == this.renderHeight
                && newDisplayW == this.displayWidth && newDisplayH == this.displayHeight) {
            return;
        }
        this.displayWidth = newDisplayW;
        this.displayHeight = newDisplayH;
        this.renderWidth = newWidth;
        this.renderHeight = newHeight;
        updateRenderSizeUniform();
        restoreRenderSizeUniform();

        if (this.mrtGbuffer != null) {
            this.mrtGbuffer.resize(this.renderWidth, this.renderHeight);
        }
        if (this.directLightManager != null) {
            this.directLightManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.giManager != null) {
            this.giManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.referencePathTracer != null) {
            this.referencePathTracer.resize(this.renderWidth, this.renderHeight);
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.resize(this.renderWidth, this.renderHeight);
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, alreadyIdle);
        }
        if (this.postProcessManager != null) {
            this.postProcessManager.resize(this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight, alreadyIdle);
        }
        freeHandDepthTarget();
        createHandDepthTarget();
        this.hasPrevFrame = false;
        this.frameWasFirst = true;
        this.hasPrevForward = false;
        this.pendingLevelReset = true;
        this.prevJitterX = this.currJitterX;
        this.prevJitterY = this.currJitterY;
    }

    /**
     * Computes the scale-adaptive Halton(2,3) jitter cycle length ({@code ceil(8 * scaleRatio^2)},
     * clamped to {@code [8, 64]}): 32 phases at 0.5x render scale (FSR 3 / DLSS spec), 8 at native.
     */
    private int computeHaltonSequenceLength() {
        double scaleRatio = (double) Math.max(1, this.displayWidth) / (double) Math.max(1, this.renderWidth);
        return Math.clamp((int) Math.ceil(8.0 * scaleRatio * scaleRatio), HALTON_MIN_LENGTH, HALTON_MAX_LENGTH);
    }

    /**
     * Saves the unjittered camera projection matrix and applies a scale-adaptive Halton(2,3)
     * subpixel offset directly to {@code proj} in-place for half-resolution G-Buffer jitter.
     */
    public void saveUnjitteredAndApplyJitter(Matrix4f proj) {
        this.currUnjitteredProj.set(proj);

        if (HybridConfig.JITTER_ENABLED && HybridConfig.UPSCALER_MODE != HybridConfig.UpscalerMode.NONE) {
            int haltonSeqLen = computeHaltonSequenceLength();
            int haltonIdx = (this.haltonFrameCounter % haltonSeqLen) + 1;
            float jitterPxX = halton(haltonIdx, 2) - 0.5f;
            float jitterPxY = halton(haltonIdx, 3) - 0.5f;

            // VulkanMod renders with inverted-Y viewport: positive screen-down jitterPxY corresponds to +ndcY.
            float ndcJitterX = -(jitterPxX * 2.0f) / Math.max(1, this.renderWidth);
            float ndcJitterY = +(jitterPxY * 2.0f) / Math.max(1, this.renderHeight);

            proj.translateLocal(ndcJitterX, ndcJitterY, 0.0f);
            this.currJitterX = jitterPxX;
            this.currJitterY = jitterPxY;
        } else {
            this.currJitterX = 0.0f;
            this.currJitterY = 0.0f;
        }
        this.currJitteredProj.set(proj);
    }

    /** Updates unjittered/jittered VP matrices, inverse matrices, and double-precision camera delta. */
    public void updateCameraMatrices(Matrix4f modelView, double camX, double camY, double camZ) {
        this.currModelView.set(modelView);
        this.currUnjitteredVP.set(this.currUnjitteredProj).mul(modelView);
        this.currJitteredVP.set(this.currJitteredProj).mul(modelView);
        this.tmpJitteredVPD.set(this.currJitteredProj);
        this.tmpModelViewD.set(modelView);
        this.tmpJitteredVPD.mul(this.tmpModelViewD).invert();
        this.invCurrMVP.set(this.tmpJitteredVPD);

        if (!this.hasPrevFrame) {
            this.frameWasFirst = true;
            this.prevUnjitteredVP.set(this.currUnjitteredVP);
            this.prevJitterX = this.currJitterX;
            this.prevJitterY = this.currJitterY;
            this.prevCamX = camX;
            this.prevCamY = camY;
            this.prevCamZ = camZ;
            this.hasPrevFrame = true;
        }

        this.pendingCamX = camX;
        this.pendingCamY = camY;
        this.pendingCamZ = camZ;

        this.currUnjitteredVP.getToAddress(HybridUniformBank.getCurrUnjitteredVP().ptr);
        this.prevUnjitteredVP.getToAddress(HybridUniformBank.getPrevUnjitteredVP().ptr);
        this.invCurrMVP.getToAddress(HybridUniformBank.getInvCurrMVP().ptr);

        this.cameraDelta.set(
                (float) (camX - this.prevCamX),
                (float) (camY - this.prevCamY),
                (float) (camZ - this.prevCamZ)
        );
        long camDeltaPtr = HybridUniformBank.getCameraDelta().ptr;
        MemoryUtil.memPutFloat(camDeltaPtr, this.cameraDelta.x);
        MemoryUtil.memPutFloat(camDeltaPtr + 4L, this.cameraDelta.y);
        MemoryUtil.memPutFloat(camDeltaPtr + 8L, this.cameraDelta.z);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridCamDelta4(),
                this.cameraDelta.x, this.cameraDelta.y, this.cameraDelta.z, 0.0f);
        float invW = 1.0f / Math.max(1, this.renderWidth);
        float invH = 1.0f / Math.max(1, this.renderHeight);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridRenderSize4(),
                (float) this.renderWidth, (float) this.renderHeight,
                this.currJitterX * invW, this.currJitterY * invH);
    }

    public void beginShadowAndGbuffer(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        Renderer renderer = Renderer.getInstance();
        if (!Renderer.isRecording()) {
            renderer.beginFrame();
            if (!Renderer.isRecording()) {
                return;
            }
        }
        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0) {
            return;
        }
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        int frameIndex = Renderer.getCurrentFrame();

        renderer.endRenderPass(cmd);

        applyPendingReconfigurations(swapChain);

        if (this.renderWidth <= 0 || this.renderHeight <= 0
                || this.displayWidth <= 0 || this.displayHeight <= 0) {
            return;
        }

        CpuFrameTimings cpuTimings = CpuFrameTimings.getInstance();
        cpuTimings.endSpan(CpuFrameTimings.CpuSpan.TICK_AND_CULL);
        cpuTimings.beginSpan(CpuFrameTimings.CpuSpan.HYBRID_PREP);

        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.update(cmd, frameIndex, level, camX, camY, camZ);
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.update(cmd, frameIndex, level, camX, camY, camZ);
        }
        updateWorldVolumeUniforms(camX, camY, camZ);
        Minecraft mcBegin = Minecraft.getInstance();
        boolean firstPerson = mcBegin != null && mcBegin.options != null && mcBegin.options.getCameraType().isFirstPerson();
        var cameraEntity = mcBegin != null ? mcBegin.getCameraEntity() : null;

        this.movingEntityTracker.update(
                level, camX, camY, camZ, partialTick, firstPerson, cameraEntity,
                HybridUniformBank.getHybridMovingEntityMeta(), HybridUniformBank.getHybridMovingEntities());
        this.modelPartMotionTracker.beginFrame(
                level, camX, camY, camZ,
                this.prevCamX, this.prevCamY, this.prevCamZ,
                this.hasPrevFrame && !this.frameWasFirst,
                partialTick,
                firstPerson,
                cameraEntity,
                HybridUniformBank.getHybridPartPrevMats(),
                HybridUniformBank.getHybridPartSelfLit(),
                HybridUniformBank.getHybridPartMetallic()
        );
        if (this.forwardEntityPassManager != null) {
            this.forwardEntityPassManager.resetFrame();
        }
        this.pendingPostProcessAndPresent = false;
        this.entityPartProxyCollector.beginFrame(
                level, camX, camY, camZ, partialTick, firstPerson, cameraEntity);

        float weatherHumidity = 0.5f;
        if (this.weatherSimulationManager != null
                && this.weatherSimulationManager.isActiveThisFrame()
                && this.weatherSimulationManager.getCloudsParams() != null) {
            float simHum = this.weatherSimulationManager.getCloudsParams().humidity;
            if (Float.isFinite(simHum)) {
                weatherHumidity = simHum;
            }
        }

        // ARCH-03 Phase 1: populate all pre-shadow FrameLightingContext fields BEFORE shadowMap.render()
        // so ShadowMap, CelestialState, and G-Buffer passes observe fresh environment/camera/voxel/grid state.
        int giW = this.giManager != null ? this.giManager.getGiWidth() : Math.max(1, this.renderWidth / 2);
        int giH = this.giManager != null ? this.giManager.getGiHeight() : Math.max(1, this.renderHeight / 2);
        this.frameContext.populatePreShadow(
                frameIndex,
                this.frameCounter,
                this.renderWidth,
                this.renderHeight,
                this.displayWidth,
                this.displayHeight,
                giW,
                giH,
                camX, camY, camZ,
                this.cameraDelta.x, this.cameraDelta.y, this.cameraDelta.z,
                this.currJitterX, this.currJitterY,
                this.prevJitterX, this.prevJitterY,
                this.hasPrevFrame && !this.frameWasFirst,
                this.currUnjitteredVP,
                this.invCurrUnjitteredVP,
                this.prevUnjitteredVP,
                this.invCurrMVP,
                this.currJitteredVP,
                this.voxelWorldManager,
                this.lightGridManager,
                this.celestialState,
                weatherHumidity,
                mcBegin,
                level
        );

        boolean rtActive = this.rtAccelerationManager != null && this.rtAccelerationManager.isActive();
        if (this.shadowMap != null) {
            this.shadowMap.render(level, camX, camY, camZ, partialTick, rtActive, this.entityPartProxyCollector);
        }
        // ARCH-03 Phase 2a: publish sun/moon/far-cascade/colored-shadow outputs immediately after shadowMap.render().
        this.frameContext.populateShadowOutputs(this.shadowMap);
        if (rtActive) {
            this.rtAccelerationManager.updateBlas(cmd, frameIndex, level, camX, camY, camZ);
        }

        cpuTimings.endSpan(CpuFrameTimings.CpuSpan.HYBRID_PREP);
        cpuTimings.beginSpan(CpuFrameTimings.CpuSpan.GBUFFER_RECORD);

        LabPbrAtlasLoader.ensureMaterialAtlasUploaded(cmd);
        VTextureSelector.bindTexture(16, LabPbrAtlasLoader.getMaterialAtlasImage());

        renderer.setHybridWorldPassActive(true);
        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.GBUFFER);
        renderer.beginMrtRenderPass(this.mrtGbuffer, true);

        Renderer.pushDebugSection("Hybrid_GBuffer");
    }

    private void updateWorldVolumeUniforms(double camX, double camY, double camZ) {
        this.currUnjitteredVP.invert(this.invCurrUnjitteredVP);
        this.invCurrUnjitteredVP.getToAddress(HybridUniformBank.getInvCurrUnjitteredVP().ptr);

        if (this.voxelWorldManager != null) {
            int vx = this.voxelWorldManager.getOriginBlockX();
            int vy = this.voxelWorldManager.getOriginBlockY();
            int vz = this.voxelWorldManager.getOriginBlockZ();
            HybridUniformBank.putVec4(HybridUniformBank.getVoxelCamOffset(),
                    (float) (camX - vx),
                    (float) (camY - vy),
                    (float) (camZ - vz),
                    this.frameContext != null ? this.frameContext.waterSurfaceY : (float) camY);
            int effectiveRtRadius = (this.rtAccelerationManager != null)
                    ? this.rtAccelerationManager.getEffectiveRtRadius()
                    : HybridConfig.RT_RADIUS_CHUNKS;
            HybridUniformBank.putVec4(HybridUniformBank.getVoxelOriginMod(),
                    (float) (vx & 127),
                    (float) (vy & 127),
                    (float) (vz & 127),
                    (float) ((effectiveRtRadius + 1) * 16));
        }

        if (this.lightGridManager != null) {
            int gx = this.lightGridManager.getGridOriginBlockX();
            int gy = this.lightGridManager.getGridOriginBlockY();
            int gz = this.lightGridManager.getGridOriginBlockZ();
            HybridUniformBank.putVec4(HybridUniformBank.getLightGridCamOffset(),
                    (float) (camX - gx),
                    (float) (camY - gy),
                    (float) (camZ - gz),
                    0.0f);
            HybridUniformBank.putVec4(HybridUniformBank.getLightGridOriginInfo(),
                    (float) this.lightGridManager.getGridOriginCellX(),
                    (float) this.lightGridManager.getGridOriginCellY(),
                    (float) this.lightGridManager.getGridOriginCellZ(),
                    (float) this.lightGridManager.getActiveLightCount());
        }
    }

    public void endGbufferAndComposite() {
        endGbufferAndUpscale();
        finishPostProcessAndPresent();
    }

    /**
     * Stage 1 of post-GBuffer frame completion (called at {@code LevelRenderer.renderLevel} RETURN):
     * executes compute lighting, GI, SVGF, RT specular, volumetric composite, translucent terrain,
     * deferred forward translucent/emissive entities, temporal upscaling, and native-res rain,
     * then opens the native-resolution HDR first-person hand pass on {@code upscaledHdr + handDepth}.
     */
    public void endGbufferAndUpscale() {
        Renderer renderer = Renderer.getInstance();
        if (!Renderer.isRecording()) {
            renderer.setHybridWorldPassActive(false);
            if (this.forwardEntityPassManager != null) {
                this.forwardEntityPassManager.resetFrame();
            }
            this.pendingPostProcessAndPresent = false;
            return;
        }
        if (!renderer.isHybridWorldPassActive()) {
            return;
        }

        Renderer.popDebugSection();

        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        renderer.endMrtPass(cmd);
        this.modelPartMotionTracker.endFrame();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.GBUFFER);
        CpuFrameTimings cpuTimings = CpuFrameTimings.getInstance();
        cpuTimings.endSpan(CpuFrameTimings.CpuSpan.GBUFFER_RECORD);

        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0
                || this.renderWidth <= 0 || this.renderHeight <= 0
                || this.displayWidth <= 0 || this.displayHeight <= 0) {
            return;
        }

        cpuTimings.beginSpan(CpuFrameTimings.CpuSpan.TLAS_AND_PARAMS);

        try (MemoryStack stack = stackPush()) {
            this.mrtGbuffer.transitionToShaderRead(stack, cmd);
        }

        Minecraft mc = Minecraft.getInstance();
        ClientLevel level = mc != null ? mc.level : null;
        int currentFrame = Renderer.getCurrentFrame();

        // Finalize articulated entity/player OBBs captured during GBUFFER and build 0-lag TLAS
        // before prepareParams & ATMO_LUTS so tlasAnchor/tlasCamOffset/rtFlags are current and
        // GPU TLAS build overlaps with ATMO_LUTS until recordPendingAsReadBarrier before Window A.
        this.entityPartProxyCollector.finalizeForTlas(level);
        if (this.rtAccelerationManager != null && this.rtAccelerationManager.isActive()) {
            GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TLAS_BUILD);
            try {
                this.rtAccelerationManager.buildTlas(
                        cmd, currentFrame, this.entityPartProxyCollector,
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ);
            } finally {
                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.TLAS_BUILD);
            }
        }
        CameraType currCameraType = (mc != null && mc.options != null) ? mc.options.getCameraType() : null;
        this.currForward.set(-this.currModelView.m02(), -this.currModelView.m12(), -this.currModelView.m22());
        float fwdLenSq = this.currForward.lengthSquared();
        boolean validForward = fwdLenSq > 1e-8f;
        if (validForward) {
            this.currForward.mul((float) (1.0 / Math.sqrt(fwdLenSq)));
        }
        boolean largeRotation = this.hasPrevForward && validForward
                && this.currForward.dot(this.prevForward) < -0.25f;
        boolean perspectiveChanged = this.prevCameraType != null && currCameraType != null
                && this.prevCameraType != currCameraType;
        boolean rainWorldReset = this.pendingLevelReset
                || this.frameWasFirst
                || !this.hasPrevFrame
                || (this.worldFrameCounter <= 2)
                || (this.cameraDelta.lengthSquared() > 64.0f);
        boolean cameraCut = rainWorldReset
                || largeRotation
                || perspectiveChanged;
        this.pendingLevelReset = false;
        this.frameWasFirst = false;

        boolean timeJump = this.shadowMap != null
                && this.shadowMap.getCelestialState() != null
                && this.shadowMap.getCelestialState().consumeTimeJump();
        boolean skyAffectedTimeJump = timeJump
                && this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD
                && this.smoothEyeSkyLight > 0.02f;
        if (rainWorldReset || skyAffectedTimeJump) {
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.resetHistory();
            }
        }
        if (cameraCut || skyAffectedTimeJump) {
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.resetHistory();
            }
            if (this.giManager != null) {
                this.giManager.resetHistory();
            }
            if (this.svgfDenoiserManager != null) {
                this.svgfDenoiserManager.resetHistory();
            }
            if (this.volumetricManager != null) {
                this.volumetricManager.resetHistory(cameraCut);
            }
        }
        if (cameraCut) {
            if (this.directLightManager != null) {
                this.directLightManager.resetHistory();
            }
            if (this.upscalerManager != null) {
                this.upscalerManager.requestReset();
            }
            if (this.postProcessManager != null) {
                this.postProcessManager.requestReset(false);
            }
        }

        long nowNs = System.nanoTime();
        double dtSec = 0.0;
        if (this.lastTimeNs != 0L) {
            dtSec = Math.clamp((nowNs - this.lastTimeNs) * 1.0e-9, 0.0, 0.1);
            if (mc == null || !mc.isPaused()) {
                this.accumulatedTimeSec += dtSec;
            }
        }
        this.lastTimeNs = nowNs;
        float timeSec = (float) this.accumulatedTimeSec;

        this.frameContext.populateEnvironment(mc, level);
        this.frameContext.invCurrUnjitteredVP.set(this.invCurrUnjitteredVP);
        this.frameContext.celestial = this.celestialState;
        float biomeTemp;
        float biomeHum;
        float coldBiomeW;
        boolean biomeRain;
        if (level != null && this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD) {
            this.eyeBlockPos.set(Mth.floor(this.pendingCamX), Mth.floor(this.pendingCamY), Mth.floor(this.pendingCamZ));
            var biome = level.getBiome(this.eyeBlockPos).value();
            float rawTemp = biome.getBaseTemperature();
            float coldTarget = Float.isFinite(rawTemp) ? Math.clamp((0.25f - rawTemp) / 0.45f, 0.0f, 1.0f) : 0.0f;
            float targetTemp = Float.isFinite(rawTemp) ? Math.clamp(rawTemp, 0.0f, 1.5f) : 0.65f;
            biomeRain = biome.hasPrecipitation();
            float targetHum = biomeRain
                    ? Math.clamp(0.45f + this.frameContext.rainLevel * 0.45f, 0.0f, 1.0f)
                    : 0.12f;
            if (!this.hasSmoothBiome || cameraCut || dtSec <= 0.0) {
                this.smoothBiomeTemp = targetTemp;
                this.smoothBiomeHum = targetHum;
                this.smoothedColdBiomeWeight = coldTarget;
                this.hasSmoothBiome = true;
            } else {
                float alpha = 1.0f - (float) Math.exp(-dtSec * 0.5);
                this.smoothBiomeTemp += (targetTemp - this.smoothBiomeTemp) * alpha;
                this.smoothBiomeHum += (targetHum - this.smoothBiomeHum) * alpha;
                this.smoothedColdBiomeWeight += (coldTarget - this.smoothedColdBiomeWeight) * alpha;
            }
            biomeTemp = this.smoothBiomeTemp;
            biomeHum = this.smoothBiomeHum;
            coldBiomeW = this.smoothedColdBiomeWeight;
        } else {
            biomeTemp = 0.65f;
            biomeHum = 0.0f;
            biomeRain = false;
            coldBiomeW = 0.0f;
            this.smoothBiomeTemp = 0.65f;
            this.smoothBiomeHum = 0.45f;
            this.smoothedColdBiomeWeight = 0.0f;
            this.hasSmoothBiome = false;
        }
        float waterSurfaceY;
        if (this.frameContext.isUnderwater && this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD && level != null) {
            waterSurfaceY = EnvironmentState.findWaterSurfaceY(
                    level, this.pendingCamX, this.pendingCamY, this.pendingCamZ, this.eyeBlockPos);
        } else {
            waterSurfaceY = (float) this.pendingCamY;
        }
        MemoryUtil.memPutFloat(HybridUniformBank.getVoxelCamOffset().ptr + 12L, waterSurfaceY);
        if (this.giManager != null) {
            this.giManager.setFrameContext(this.frameContext);
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.setFrameContext(this.frameContext);
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.setFrameContext(this.frameContext);
        }

        float targetEyeSky = 1.0f;
        if (level != null) {
            if (this.frameContext.dimMode != EnvironmentState.DIM_OVERWORLD) {
                targetEyeSky = 0.0f;
            } else {
                this.eyeBlockPos.set(Mth.floor(this.pendingCamX), Mth.floor(this.pendingCamY), Mth.floor(this.pendingCamZ));
                int rawSky = level.getBrightness(LightLayer.SKY, this.eyeBlockPos);
                if (rawSky >= 15 && this.eyeBlockPos.getY() < 56) {
                    int surfaceY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, this.eyeBlockPos.getX(), this.eyeBlockPos.getZ());
                    if (surfaceY > this.eyeBlockPos.getY() + 8) {
                        rawSky = 0;
                    }
                }
                targetEyeSky = Mth.clamp(rawSky / 15.0f, 0.0f, 1.0f);
            }
        }
        if (cameraCut || !this.hasSmoothEyeSkyLight || dtSec <= 0.0) {
            this.smoothEyeSkyLight = targetEyeSky;
            this.hasSmoothEyeSkyLight = true;
        } else {
            float alpha = 1.0f - (float) Math.exp(-dtSec * 6.0);
            this.smoothEyeSkyLight = Mth.lerp(alpha, this.smoothEyeSkyLight, targetEyeSky);
        }

        if (!HybridConfig.RT_RAIN_PUDDLES_ENABLED || !HybridConfig.isSpecularPassActive()) {
            this.smoothRainWetness = 0.0f;
            this.hasSmoothRainWetness = false;
        } else {
            float targetRain = EnvironmentState.getRainWetness(level, this.frameContext.dimMode, this.eyeBlockPos);
            if (cameraCut || !this.hasSmoothRainWetness || dtSec <= 0.0) {
                this.smoothRainWetness = targetRain;
                this.hasSmoothRainWetness = true;
            } else {
                float rate = (targetRain > this.smoothRainWetness) ? 0.14f : 0.08f;
                float alpha = 1.0f - (float) Math.exp(-dtSec * rate);
                this.smoothRainWetness = Mth.lerp(alpha, this.smoothRainWetness, targetRain);
                if (this.smoothRainWetness < 1e-4f) {
                    this.smoothRainWetness = 0.0f;
                }
            }
        }

        float jitterDeltaX = (this.hasPrevFrame && !cameraCut) ? (this.currJitterX - this.prevJitterX) : 0.0f;
        float jitterDeltaY = (this.hasPrevFrame && !cameraCut) ? (this.currJitterY - this.prevJitterY) : 0.0f;

        // ARCH-03 Phase 2b: finalize all remaining FrameLightingContext fields before any compute,
        // translucent, rain, or post-process pass runs.
        this.frameContext.populatePostGbuffer(
                currentFrame,
                timeSec,
                (float) dtSec,
                cameraCut,
                jitterDeltaX,
                jitterDeltaY,
                this.smoothEyeSkyLight,
                this.smoothRainWetness,
                waterSurfaceY,
                biomeTemp,
                biomeHum,
                coldBiomeW,
                biomeRain
        );

        if (this.dynamicEntityLightManager != null) {
            var mainCam = (mc != null && mc.gameRenderer != null) ? mc.gameRenderer.getMainCamera() : null;
            float camYaw = mainCam != null ? mainCam.yRot() : 0.0f;
            float camPitch = mainCam != null ? mainCam.xRot() : 0.0f;
            boolean fpCam = currCameraType != null && currCameraType.isFirstPerson();
            var camEnt = mc != null ? mc.getCameraEntity() : null;
            this.dynamicEntityLightManager.update(
                    currentFrame,
                    level,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    camYaw, camPitch,
                    fpCam,
                    camEnt,
                    this.frameContext.dimMode,
                    (float) this.accumulatedTimeSec
            );
        }
        StorageBuffer dynLightsBuf = this.dynamicEntityLightManager != null
                ? this.dynamicEntityLightManager.getLightsBuffer(currentFrame)
                : null;
        StorageBuffer entityCapsulesBuf = this.dynamicEntityLightManager != null
                ? this.dynamicEntityLightManager.getCapsulesBuffer(currentFrame)
                : null;

        boolean pipelineReady = false;
        boolean specReadyForTranslucent = false;
        if (this.directLightManager != null && this.giManager != null && this.volumetricManager != null) {
            // 1. Update SHaRC anchor/params first so rtFlags (including RT_FLAG_SHARC_ACTIVE)
            //    match across SHaRC, DirectLight, Gi, and Volumetric for this frame.
            if (this.sharcRadianceCache != null && this.rtAccelerationManager != null
                    && this.rtAccelerationManager.isTlasAnchorInitialized()) {
                this.sharcRadianceCache.updateAnchor(
                        this.rtAccelerationManager.getTlasAnchorX(),
                        this.rtAccelerationManager.getTlasAnchorY(),
                        this.rtAccelerationManager.getTlasAnchorZ()
                );
            }
            boolean sharcCandidate = this.sharcRadianceCache != null && this.sharcRadianceCache.isActive();
            if (this.rtAccelerationManager != null) {
                this.rtAccelerationManager.setSharcRuntimeActive(sharcCandidate);
            }
            boolean sharcReady = sharcCandidate && this.sharcRadianceCache.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.frameContext,
                    this.invCurrMVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    this.renderWidth, this.renderHeight
            );
            if (this.rtAccelerationManager != null && sharcReady != sharcCandidate) {
                this.rtAccelerationManager.setSharcRuntimeActive(sharcReady);
            }
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.clearIfNeeded(cmd);
            }

            // Update cloud Beer Shadow Map ortho matrix BEFORE DirectLightManager.prepareParams
            // so DirectLightParams receives the exact current-frame cloudShadowVP & bounds (0-frame lag).
            boolean bsmActive = false;
            if (this.shadowMap != null) {
                this.volumetricManager.updateCloudShadowParams(
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ, this.shadowMap);
                bsmActive = this.volumetricManager.isBsmActive();
                this.directLightManager.setCloudShadowParams(
                        this.volumetricManager.getCloudShadowVP(),
                        this.volumetricManager.getBsmOriginX(),
                        this.volumetricManager.getBsmOriginZ(),
                        this.volumetricManager.getBsmHalfExtentM(),
                        bsmActive
                );
                if (this.translucentPassManager != null) {
                    this.translucentPassManager.setCloudShadowParams(
                            this.volumetricManager.getCloudShadowVP(),
                            this.volumetricManager.getBsmOriginX(),
                            this.volumetricManager.getBsmOriginZ(),
                            this.volumetricManager.getBsmHalfExtentM(),
                            bsmActive
                    );
                }
            }

            if (this.stbnManager != null) {
                this.stbnManager.ensureInitialized(cmd, currentFrame);
            }
            VulkanImage stbn3D = this.stbnManager != null
                    ? this.stbnManager.getStbn3D()
                    : SharedDummyResources.getZero3D();

            // Prepare params & rare/one-time clears upfront (blockFog clear + static noise LUTs)
            int activeDynLightsPre = (this.dynamicEntityLightManager != null)
                    ? this.dynamicEntityLightManager.getActiveLightCount()
                    : 0;
            this.directLightManager.updateEntityShadowMask(this.entityPartProxyCollector, this.shadowMap);
            boolean directReady = this.directLightManager.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.invCurrMVP,
                    this.currJitteredVP,
                    this.cameraDelta,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    jitterDeltaX, jitterDeltaY,
                    activeDynLightsPre
            );
            boolean giReady = this.giManager.prepareParams(
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.sharcRadianceCache,
                    this.invCurrMVP,
                    this.currJitteredVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec
            );
            boolean rainRippleActive = this.rainParticleManager != null
                    && this.rainParticleManager.getRippleGridBuffer() != null
                    && this.rainParticleManager.isRippleFieldActive();
            this.volumetricManager.setRainRippleState(rainRippleActive, this.frameContext.rainLevel);
            this.volumetricManager.setActiveDynamicLightCount(activeDynLightsPre);
            this.volumetricManager.setGiSubOffsetPacked(this.giManager.getNextSubOffsetPacked());
            boolean volReady = this.volumetricManager.prepareParams(
                    cmd,
                    currentFrame,
                    this.shadowMap,
                    this.voxelWorldManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.invCurrMVP,
                    this.prevUnjitteredVP,
                    this.cameraDelta,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    cameraCut,
                    this.smoothEyeSkyLight
            );
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.ensureDummyZeroCleared(cmd);
                this.rtSpecularManager.setPuddleLut(this.volumetricManager.getPuddleLut());
            }

            boolean atmoCloudsEnabled = (this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD)
                    && (mc == null || mc.options == null || mc.options.getCloudsType() != net.minecraft.client.CloudStatus.OFF);
            boolean weatherActive = false;
            if (this.weatherSimulationManager != null) {
                this.weatherSimulationManager.updateLightning(
                        level, this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        (float) dtSec, this.frameContext.thunderLevel);
                float effCloudCoverage = (HybridConfig.TEST_CLOUD_COVERAGE >= 0.0f)
                        ? HybridConfig.TEST_CLOUD_COVERAGE
                        : HybridBenchmarkHelper.getActiveSceneCloudCoverage();
                float effCloudType = (HybridConfig.TEST_CLOUD_TYPE >= 0.0f)
                        ? HybridConfig.TEST_CLOUD_TYPE
                        : HybridBenchmarkHelper.getActiveSceneCloudType();
                float effWindSpeed = (HybridConfig.TEST_WIND_SPEED >= 0.0f)
                        ? HybridConfig.TEST_WIND_SPEED
                        : HybridBenchmarkHelper.getActiveSceneWindSpeed();
                weatherActive = this.weatherSimulationManager.prepareParams(
                        cmd,
                        currentFrame,
                        this.frameContext,
                        this.celestialState,
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        timeSec,
                        (mc != null && mc.isPaused()) ? 0.0f : (float) dtSec,
                        cameraCut,
                        effCloudCoverage,
                        effCloudType,
                        effWindSpeed
                );
            }
            boolean atmoActive = this.atmosphereManager != null && this.atmosphereManager.prepareParams(
                    cmd,
                    currentFrame,
                    this.frameContext,
                    this.celestialState,
                    this.invCurrUnjitteredVP,
                    this.currUnjitteredVP,
                    this.prevUnjitteredVP,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    atmoCloudsEnabled,
                    this.weatherSimulationManager,
                    this.volumetricManager.getCloudShadowVP(),
                    this.volumetricManager.getBsmOriginX(),
                    this.volumetricManager.getBsmOriginZ(),
                    this.volumetricManager.getBsmHalfExtentM(),
                    bsmActive
            );
            VulkanImage skyCloudEnv = (this.atmosphereManager != null)
                    ? this.atmosphereManager.getSkyCloudEnvLUT()
                    : null;
            VulkanImage beerShadowImg = (bsmActive && weatherActive && atmoCloudsEnabled)
                    ? this.volumetricManager.getBeerShadowMap()
                    : (this.atmosphereManager != null ? this.atmosphereManager.getDummyWhiteBsm() : null);
            boolean aerialActive = atmoActive;

            if (directReady && giReady && volReady) {
                pipelineReady = true;
                BlockFogManager blockFog = this.volumetricManager.getBlockFog();
                boolean bfActive = blockFog != null && blockFog.isVolumeActive();
                boolean bfMarchActive = bfActive
                        || (blockFog != null && blockFog.isMarchReady() && this.volumetricManager.isUnderwaterOverworld());
                if (blockFog != null) {
                    VulkanImage bfBlueNoise = (this.weatherSimulationManager != null)
                            ? this.weatherSimulationManager.getCloudNoise2D()
                            : null;
                    blockFog.prepareMarchFrame(bfBlueNoise, jitterDeltaX, jitterDeltaY, this.hasPrevFrame && !cameraCut);
                }

                boolean specReady = this.rtSpecularManager != null && this.rtSpecularManager.prepareParams(
                        cmd,
                        currentFrame,
                        this.shadowMap,
                        this.voxelWorldManager,
                        this.lightGridManager,
                        this.rtAccelerationManager,
                        this.sharcRadianceCache,
                        this.frameContext,
                        this.invCurrMVP,
                        this.currJitteredVP,
                        this.prevUnjitteredVP,
                        this.cameraDelta,
                        this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                        timeSec,
                        jitterDeltaX,
                        jitterDeltaY,
                        (this.hasPrevFrame && !cameraCut) ? this.prevJitterX : 0.0f,
                        (this.hasPrevFrame && !cameraCut) ? this.prevJitterY : 0.0f,
                        cameraCut
                );
                if (specReady) {
                    this.rtSpecularManager.recordPreWindowAFill(cmd);
                }
                // Pre-fill restirActiveTileMask (WinA) and directTileMask (WinB) BEFORE Pre-WinA/WinA so
                // their tiny 4 KiB clears overlap with ATMO_LUTS/WinA and NEVER stall WinA->WinB VkEvent overlap.
                this.directLightManager.recordPreWindowAFill(cmd);
                this.directLightManager.recordPreWindowBFill(cmd);
                specReadyForTranslucent = specReady;

                // CPU-gate restir_di_temporal.comp when there are zero static and dynamic lights:
                // direct_lighting.comp already ignores temporal reservoirs when lightCount == 0 && dynCnt == 0.
                int activeStaticLights = (this.lightGridManager != null) ? this.lightGridManager.getActiveLightCount() : 0;
                int activeDynLights = activeDynLightsPre;
                boolean runRestirTemporal = (activeStaticLights > 0) || (activeDynLights > 0);
                // RT-mode gating (G1): skip irc_update.comp and 3D IRC allocation/transitions when SHaRC supersedes IRC
                // (giManager.isIrcActive() == false in RT+SHaRC mode; RT-OFF continues running IRC identically).
                boolean ircActive = this.giManager.isIrcActive()
                        && this.giManager.getIrcWriteImage() != null
                        && this.giManager.getIrcPrevReadImage() != null;
                // P2-A Split-Overlap 1-SPP Cone-RT Sun + Stage-10 SIGMA denoiser (active when RT Cone-Sun is on).
                boolean sigmaSunActive = this.directLightManager.isSigmaSunActive()
                        && this.rtAccelerationManager != null
                        && this.rtAccelerationManager.isActive();

                cpuTimings.endSpan(CpuFrameTimings.CpuSpan.TLAS_AND_PARAMS);
                cpuTimings.beginSpan(CpuFrameTimings.CpuSpan.COMPUTE_RECORD);

                try (MemoryStack stack = stackPush()) {
                    // 1a. Pre-Window A sub-batch 1a: sky-view LUT.
                    // 1b. Pre-Window A sub-batch 1b: unified cloud_prep (coverageMap + BSM) + octahedral sky/cloud env LUT
                    //     + spec_tile_classify + Compact 2-Cascade ReGIR L0/L1 (regir_cell_update.comp).
                    //     skyCloudEnvLUT and RegirCellsBuf piggyback onto Window A's single pre-barrier (ZERO intra-WinA barriers).
                    GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.ATMO_LUTS);
                    try {
                        if (atmoActive) {
                            this.atmosphereManager.dispatchPreWindowASky(stack, cmd, currentFrame);
                        }
                        if (weatherActive && atmoActive && atmoCloudsEnabled) {
                            this.volumetricManager.dispatchCloudPrep(
                                    stack, cmd, currentFrame, this.weatherSimulationManager, this.atmosphereManager);
                        }
                        if (atmoActive) {
                            this.atmosphereManager.dispatchPreWindowAEnv(
                                    stack, cmd, currentFrame, this.weatherSimulationManager, beerShadowImg);
                        }
                        if (specReady) {
                            this.rtSpecularManager.dispatchPreWindowATileClassify(
                                    stack, cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager);
                        }
                        if (this.lightGridManager != null) {
                            this.lightGridManager.dispatchRegirPreWindowA(
                                    cmd, currentFrame, this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                                    dynLightsBuf, activeDynLights);
                        }
                    } finally {
                        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.ATMO_LUTS);
                    }

                    // Overlapped compute Windows A & B bracketed under DIRECT_LIGHT,
                    // with inner WINDOW_A and WINDOW_B sub-pass timestamps.
                    GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
                    Renderer.pushDebugSection("Hybrid_OverlapAB");
                    try {
                        boolean profileCloudDetail = HybridConfig.PROFILE_ATMO_DETAIL || HybridConfig.PROFILE_OVERLAP_DETAIL;
                        boolean isolateOverlap = HybridConfig.PROFILE_OVERLAP_DETAIL;

                        // 2. Window A: 1 batched pre-barrier, NO barriers between dispatches
                        this.windowAReadBatch[0] = this.directLightManager.getPrevDistHistoryActive();
                        this.windowAReadBatch[1] = this.directLightManager.getResStateHist();
                        this.windowAReadBatch[2] = this.directLightManager.getResStatsHist();
                        this.windowAReadBatch[3] = this.volumetricManager.getInFroxelActive();
                        this.windowAReadBatch[4] = this.volumetricManager.getInCloudActive();
                        this.windowAReadBatch[5] = this.atmosphereManager != null ? this.atmosphereManager.getTransmittanceLUT() : null;
                        this.windowAReadBatch[6] = this.atmosphereManager != null ? this.atmosphereManager.getSkyViewLUT() : null;
                        this.windowAReadBatch[7] = skyCloudEnv;
                        this.windowAReadBatch[8] = beerShadowImg;
                        this.windowAReadBatch[9] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getCloudCoverageMap() : null;
                        this.windowAReadBatch[10] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getCloudNoise2D() : null;
                        this.windowAReadBatch[11] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getWorleyBubbly3D() : null;
                        this.windowAReadBatch[12] = this.weatherSimulationManager != null ? this.weatherSimulationManager.getWorleySwirley3D() : null;
                        this.windowAReadBatch[13] = ircActive ? this.giManager.getIrcPrevReadImage() : null;
                        this.windowAReadBatch[14] = sigmaSunActive ? this.directLightManager.getSigmaSunHistPrevActive() : null;

                        this.windowAWriteBatch[0] = runRestirTemporal ? this.directLightManager.getResStateTemp() : null;
                        this.windowAWriteBatch[1] = runRestirTemporal ? this.directLightManager.getResStatsTemp() : null;
                        this.windowAWriteBatch[2] = this.volumetricManager.getOutFroxelActive();
                        this.windowAWriteBatch[3] = specReady ? this.rtSpecularManager.getHizDepth() : null;
                        this.windowAWriteBatch[4] = aerialActive ? this.atmosphereManager.getAerialPerspectiveLUT() : null;
                        this.windowAWriteBatch[5] = this.volumetricManager.getCloudRawCurr();
                        this.windowAWriteBatch[6] = this.volumetricManager.getCloudAuxCurr();
                        this.windowAWriteBatch[7] = ircActive ? this.giManager.getIrcWriteImage() : null;
                        this.windowAWriteBatch[8] = sigmaSunActive ? this.directLightManager.getSigmaSunRaw() : null;
                        this.windowAWriteBatch[9] = sigmaSunActive ? this.directLightManager.getSunIrradiance() : null;

                        this.windowARwBatch[0] = bfActive ? blockFog.getVolume() : null;
                        this.windowARwBatch[1] = bfActive ? blockFog.getMeta() : null;

                        // Merge deferred AS_BUILD -> COMPUTE|FRAGMENT barrier AND targeted RtSpecular +
                        // SHaRC + RegirCellsBuf barriers into Window A's single vkCmdPipelineBarrier2KHR call.
                        VkMemoryBarrier2KHR.Buffer winAExtraMemBarriers = null;
                        if (this.rtAccelerationManager != null && this.rtAccelerationManager.consumePendingAsReadBarrier()) {
                            winAExtraMemBarriers = VkMemoryBarrier2KHR.calloc(1, stack);
                            winAExtraMemBarriers.get(0)
                                    .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR)
                                    .srcStageMask(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR)
                                    .srcAccessMask(VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR)
                                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                                    .dstAccessMask(VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
                        }

                        boolean regirBarrierNeeded = this.lightGridManager != null && this.lightGridManager.wasRegirDispatchedThisFrame();
                        int winABufCap = (specReady ? RtSpecularManager.WINDOW_A_PRE_BARRIER_COUNT : 0)
                                + (sharcReady ? SharcRadianceCache.BARRIER_BUFFER_COUNT : 0)
                                + (regirBarrierNeeded ? 1 : 0)
                                + DirectLightManager.WIN_A_PRE_BARRIER_COUNT;
                        VkBufferMemoryBarrier2KHR.Buffer winAExtraBufBarriers = null;
                        if (winABufCap > 0) {
                            winAExtraBufBarriers = VkBufferMemoryBarrier2KHR.calloc(winABufCap, stack);
                            int bufOff = 0;
                            if (specReady) {
                                bufOff = this.rtSpecularManager.fillWindowAPreBarriers(winAExtraBufBarriers, bufOff);
                            }
                            if (sharcReady) {
                                bufOff = this.sharcRadianceCache.fillBufferBarriers(
                                        winAExtraBufBarriers, bufOff,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                            }
                            if (regirBarrierNeeded) {
                                bufOff = this.lightGridManager.fillRegirWinAPreBarrier(winAExtraBufBarriers, bufOff);
                            }
                            bufOff = this.directLightManager.fillWindowAPreBarriers(winAExtraBufBarriers, bufOff);
                            if (bufOff == 0) {
                                winAExtraBufBarriers = null;
                            } else if (bufOff < winABufCap) {
                                winAExtraBufBarriers.limit(bufOff);
                            }
                        }

                        long winAEvent = (ircActive || sigmaSunActive) ? getWinAEvent(currentFrame) : VK_NULL_HANDLE;
                        if (winAEvent != VK_NULL_HANDLE) {
                            vkCmdResetEvent2KHR(cmd, winAEvent, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR);
                        }

                        VulkanImage.batchTransitionCompute(stack, cmd,
                                this.windowAReadBatch, this.windowAWriteBatch, this.windowARwBatch, true,
                                winAExtraMemBarriers, winAExtraBufBarriers);

                        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.WINDOW_A);
                        try {
                            // 2a. Dispatch low-WG latency/RT passes FIRST (sharc_update 64 WGs, atmo_aerial_lut 16 WGs,
                            //     froxel_inject RT) so Turing RT cores engage at t=0 and tiny tails stay buried under
                            //     high-occupancy ALU/bandwidth fillers (cloud_raymarch, restir_di_temporal, Hi-Z, blockFog).
                            if (sharcReady) {
                                this.sharcRadianceCache.dispatchUpdate(
                                        cmd, currentFrame, this.mrtGbuffer, this.shadowMap,
                                        this.voxelWorldManager, this.lightGridManager, this.rtAccelerationManager,
                                        skyCloudEnv, this.atmosphereManager, beerShadowImg, dynLightsBuf);
                            }
                            if (aerialActive) {
                                this.atmosphereManager.dispatchAerialWindowA(cmd, currentFrame);
                            }
                            this.volumetricManager.dispatchFroxelInject(
                                    cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.rtAccelerationManager,
                                    this.atmosphereManager, beerShadowImg, entityCapsulesBuf, this.weatherSimulationManager, stbn3D);
                            StorageBuffer cloudTileFlags = specReady ? this.rtSpecularManager.getSpecTileFlags() : null;
                            if (profileCloudDetail) {
                                if (isolateOverlap) {
                                    emitComputeBarrier(stack, cmd);
                                }
                                GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUD_MARCH);
                                try {
                                    this.volumetricManager.dispatchCloudRaymarchWindowA(
                                            cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager,
                                            this.atmosphereManager, beerShadowImg, stbn3D, cloudTileFlags);
                                } finally {
                                    GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUD_MARCH);
                                    if (isolateOverlap) {
                                        emitComputeBarrier(stack, cmd);
                                    }
                                }
                            } else {
                                this.volumetricManager.dispatchCloudRaymarchWindowA(
                                        cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager,
                                        this.atmosphereManager, beerShadowImg, stbn3D, cloudTileFlags);
                            }
                            if (runRestirTemporal) {
                                this.directLightManager.dispatchTemporal(
                                        cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager,
                                        this.lightGridManager, stbn3D, dynLightsBuf);
                            }
                            if (specReady) {
                                this.rtSpecularManager.dispatchWindowAPrep(
                                        cmd, currentFrame, this.mrtGbuffer, this.voxelWorldManager);
                            }
                            if (bfActive) {
                                this.volumetricManager.dispatchBlockFogVolumeUpdate(
                                        cmd, currentFrame, this.voxelWorldManager, this.lightGridManager, this.rtAccelerationManager);
                            }
                            if (ircActive && winAEvent == VK_NULL_HANDLE) {
                                this.giManager.dispatchIrcUpdate(
                                        cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.lightGridManager,
                                        this.rtAccelerationManager, skyCloudEnv, this.atmosphereManager, beerShadowImg, dynLightsBuf);
                            }
                        } finally {
                            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.WINDOW_A);
                        }

                        // 3. Window B: targeted SHaRC buffer barriers + split-barrier VkEvent overlap:
                        //    - RT-OFF: irc_update.comp overlaps WinA tail + WinB.
                        //    - RT-ON (Cone-Sun): direct_sun_rt.comp reclaims the overlap slot (overlaps WinA tail + WinB
                        //      with ZERO extra stall; Stage-10 sigma_sun_denoise runs strictly AFTER Post-WinB barrier!).
                        this.windowBReadBatch[0] = this.directLightManager.getResStateTemp();
                        this.windowBReadBatch[1] = this.directLightManager.getResStatsTemp();
                        this.windowBReadBatch[2] = this.volumetricManager.getOutFroxelActive();
                        this.windowBReadBatch[3] = bfActive ? blockFog.getVolume() : null;
                        this.windowBReadBatch[4] = this.volumetricManager.getCloudRawCurr();
                        this.windowBReadBatch[5] = this.volumetricManager.getCloudAuxCurr();
                        this.windowBReadBatch[6] = this.volumetricManager.getInCloudMetaActive();
                        this.windowBReadBatch[7] = bfMarchActive ? blockFog.getHalfFogPrev() : null;

                        this.windowBWriteBatch[0] = this.directLightManager.getBlockIrradiance();
                        this.windowBWriteBatch[1] = sigmaSunActive ? null : this.directLightManager.getSunIrradiance();
                        this.windowBWriteBatch[2] = this.directLightManager.getResStateHist();
                        this.windowBWriteBatch[3] = this.directLightManager.getResStatsHist();
                        this.windowBWriteBatch[4] = this.directLightManager.getCurrDistHistoryActive();
                        this.windowBWriteBatch[5] = this.volumetricManager.getFroxelAccum();
                        this.windowBWriteBatch[6] = bfMarchActive ? blockFog.getHalfFog() : null;
                        this.windowBWriteBatch[7] = this.volumetricManager.getOutCloudActive();
                        this.windowBWriteBatch[8] = this.volumetricManager.getOutCloudMetaActive();

                        this.windowBRwBatch[0] = specReady ? this.rtSpecularManager.getHizDepth() : null;

                        int winABBufCap = (sharcReady ? SharcRadianceCache.BARRIER_BUFFER_COUNT : 0)
                                + DirectLightManager.WIN_AB_BARRIER_COUNT;
                        VkBufferMemoryBarrier2KHR.Buffer winABBufBarriers = null;
                        if (winABBufCap > 0) {
                            winABBufBarriers = VkBufferMemoryBarrier2KHR.calloc(winABBufCap, stack);
                            int winABOff = 0;
                            if (sharcReady) {
                                winABOff = this.sharcRadianceCache.fillBufferBarriers(
                                        winABBufBarriers, winABOff,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                        VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);
                            }
                            winABOff = this.directLightManager.fillWindowABBarriers(winABBufBarriers, winABOff);
                            if (winABOff == 0) {
                                winABBufBarriers = null;
                            } else if (winABOff < winABBufCap) {
                                winABBufBarriers.limit(winABOff);
                            }
                        }

                        VulkanImage transLut = (this.atmosphereManager != null)
                                ? this.atmosphereManager.getTransmittanceLUT()
                                : null;

                        if ((ircActive || sigmaSunActive) && winAEvent != VK_NULL_HANDLE) {
                            VkDependencyInfoKHR.Buffer winABDepInfos = VulkanImage.buildBatchTransitionComputeDepInfo(
                                    stack, this.windowBReadBatch, this.windowBWriteBatch, this.windowBRwBatch,
                                    true, null, winABBufBarriers);
                            if (winABDepInfos != null) {
                                vkCmdSetEvent2KHR(cmd, winAEvent, winABDepInfos.get(0));
                                if (ircActive) {
                                    this.giManager.dispatchIrcUpdate(
                                            cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.lightGridManager,
                                            this.rtAccelerationManager, skyCloudEnv, this.atmosphereManager, beerShadowImg, dynLightsBuf);
                                }
                                if (sigmaSunActive) {
                                    this.directLightManager.dispatchDirectSunRt(
                                            cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                            this.rtAccelerationManager, beerShadowImg, transLut, stbn3D);
                                }
                                vkCmdWaitEvents2KHR(cmd, stack.longs(winAEvent), winABDepInfos);
                            } else {
                                if (ircActive) {
                                    this.giManager.dispatchIrcUpdate(
                                            cmd, currentFrame, this.shadowMap, this.voxelWorldManager, this.lightGridManager,
                                            this.rtAccelerationManager, skyCloudEnv, this.atmosphereManager, beerShadowImg, dynLightsBuf);
                                }
                                if (sigmaSunActive) {
                                    this.directLightManager.dispatchDirectSunRt(
                                            cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                            this.rtAccelerationManager, beerShadowImg, transLut, stbn3D);
                                }
                            }
                        } else {
                            VulkanImage.batchTransitionCompute(stack, cmd,
                                    this.windowBReadBatch, this.windowBWriteBatch, this.windowBRwBatch, true,
                                    null, winABBufBarriers);
                            if (sigmaSunActive) {
                                this.directLightManager.dispatchDirectSunRt(
                                        cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                        this.rtAccelerationManager, beerShadowImg, transLut, stbn3D);
                            }
                        }

                        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.WINDOW_B);
                        try {
                            // Launch low-WG sequential/small passes FIRST (froxel_raymarch 128 WGs, hiz_build_p2 144 WGs,
                            // sharc_resolve) so their latency tails stay hidden under the 32K-WG direct_lighting & cloud resolve waves.
                            this.volumetricManager.dispatchFroxelRaymarch(cmd, currentFrame);
                            if (specReady) {
                                this.rtSpecularManager.dispatchWindowBPrep(cmd, currentFrame);
                            }
                            if (sharcReady) {
                                this.sharcRadianceCache.dispatchResolve(cmd, currentFrame);
                            }
                            this.directLightManager.dispatchDirectLighting(
                                    cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                    this.lightGridManager, this.rtAccelerationManager, beerShadowImg, dynLightsBuf, transLut, stbn3D);
                            if (bfMarchActive) {
                                this.volumetricManager.dispatchBlockFogHalfMarch(
                                        cmd, currentFrame, this.mrtGbuffer, this.shadowMap, this.voxelWorldManager,
                                        this.atmosphereManager, beerShadowImg, dynLightsBuf);
                            }
                            StorageBuffer resolveTileFlags = specReady ? this.rtSpecularManager.getSpecTileFlags() : null;
                            if (profileCloudDetail) {
                                if (isolateOverlap) {
                                    emitComputeBarrier(stack, cmd);
                                }
                                GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.CLOUD_RESOLVE);
                                try {
                                    this.volumetricManager.dispatchCloudResolveWindowB(
                                            cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager,
                                            this.atmosphereManager, resolveTileFlags);
                                } finally {
                                    GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.CLOUD_RESOLVE);
                                    if (isolateOverlap) {
                                        emitComputeBarrier(stack, cmd);
                                    }
                                }
                            } else {
                                this.volumetricManager.dispatchCloudResolveWindowB(
                                        cmd, currentFrame, this.mrtGbuffer, this.weatherSimulationManager,
                                        this.atmosphereManager, resolveTileFlags);
                            }
                        } finally {
                            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.WINDOW_B);
                        }
                    } finally {
                        Renderer.popDebugSection();
                        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.DIRECT_LIGHT);
                    }
                }

                // Flip DirectLight and IRC ping-pong history pointers before downstream GI / SVGF / Translucent read them.
                this.directLightManager.commitFrame(this.lightGridManager);
                if (ircActive) {
                    this.giManager.commitIrcFrame();
                }

                // 4. Post-Window B barrier (1 batched vkCmdPipelineBarrier2KHR):
                //    - Compute-only dstStage for direct_lighting outputs & sigmaSunRaw (never read in fragment shaders).
                //    - When sigmaSunActive: transitions sunIrradiance (GENERAL W -> GENERAL RW) and sigmaSunHistory[curr]
                //      (-> GENERAL W) for Stage-10 sigma_sun_denoise.comp (strictly AFTER direct_sun_rt finishes!).
                //    - Compute|Fragment dstStage for ircVolume (RT-OFF), froxelAccum, outCloud, halfFog,
                //      hizDepth (kept for translucent Hi-Z SSR), aerialPerspectiveLUT, outCloudMeta.
                //    - Targeted SHaRC buffer barriers with Compute|Fragment SHADER_READ (for terrain_translucent.fsh).
                try (MemoryStack stack = stackPush()) {
                    this.postWindowBComputeReadBatch[0] = this.directLightManager.getBlockIrradiance();
                    this.postWindowBComputeReadBatch[1] = sigmaSunActive
                            ? this.directLightManager.getSigmaSunRaw()
                            : this.directLightManager.getSunIrradiance();
                    this.postWindowBComputeReadBatch[2] = this.directLightManager.getResStateHist();
                    this.postWindowBComputeReadBatch[3] = this.directLightManager.getResStatsHist();
                    this.postWindowBComputeReadBatch[4] = this.directLightManager.getCurrDistHistory();

                    // Always include getIrcReadImage() in Post-WinB read batch: when !ircActive it returns
                    // SharedDummyResources.getZero3D() (already in SHADER_READ_ONLY_OPTIMAL -> 0 barrier cost),
                    // and on any toggle/init edge case it guarantees SHADER_READ_ONLY_OPTIMAL (never UNDEFINED/GENERAL).
                    this.postWindowBFragReadBatch[0] = this.giManager.getIrcReadImage();
                    this.postWindowBFragReadBatch[1] = this.volumetricManager.getFroxelAccum();
                    this.postWindowBFragReadBatch[2] = this.volumetricManager.getOutCloudActive();
                    this.postWindowBFragReadBatch[3] = (blockFog != null) ? blockFog.getHalfFog() : null;
                    this.postWindowBFragReadBatch[4] = specReady ? this.rtSpecularManager.getHizDepth() : null;
                    this.postWindowBFragReadBatch[5] = atmoActive ? this.atmosphereManager.getAerialPerspectiveLUT() : null;
                    this.postWindowBFragReadBatch[6] = this.volumetricManager.getOutCloudMetaActive();

                    VkImageMemoryBarrier2KHR.Buffer postImgBarriers = VkImageMemoryBarrier2KHR.calloc(15, stack);
                    int postImgCount = 0;
                    for (VulkanImage img : this.postWindowBComputeReadBatch) {
                        if (img == null) {
                            continue;
                        }
                        int oldLayout = img.getCurrentLayout();
                        if (oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            continue;
                        }
                        VulkanImage.fillBarrier2(
                                postImgBarriers.get(postImgCount++), img,
                                VulkanImage.srcStageForLayout(oldLayout),
                                VulkanImage.srcAccessForLayout(oldLayout),
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                                oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        img.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    }
                    for (VulkanImage img : this.postWindowBFragReadBatch) {
                        if (img == null) {
                            continue;
                        }
                        int oldLayout = img.getCurrentLayout();
                        if (oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                            continue;
                        }
                        VulkanImage.fillBarrier2(
                                postImgBarriers.get(postImgCount++), img,
                                VulkanImage.srcStageForLayout(oldLayout),
                                VulkanImage.srcAccessForLayout(oldLayout),
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                                oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        img.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                    }
                    if (sigmaSunActive) {
                        VulkanImage sunIrrImg = this.directLightManager.getSunIrradiance();
                        if (sunIrrImg != null) {
                            int oldLayout = sunIrrImg.getCurrentLayout();
                            VulkanImage.fillBarrier2(
                                    postImgBarriers.get(postImgCount++), sunIrrImg,
                                    VulkanImage.srcStageForLayout(oldLayout),
                                    VulkanImage.srcAccessForLayout(oldLayout),
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                    oldLayout, VK_IMAGE_LAYOUT_GENERAL);
                            sunIrrImg.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                        }
                        VulkanImage sigmaHistCurr = this.directLightManager.getSigmaSunHistCurrActive();
                        if (sigmaHistCurr != null) {
                            int oldLayout = sigmaHistCurr.getCurrentLayout();
                            VulkanImage.fillBarrier2(
                                    postImgBarriers.get(postImgCount++), sigmaHistCurr,
                                    VulkanImage.srcStageForLayout(oldLayout),
                                    VulkanImage.srcAccessForLayout(oldLayout),
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                    oldLayout, VK_IMAGE_LAYOUT_GENERAL);
                            sigmaHistCurr.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                        }
                    }
                    VulkanImage giDiffuseWrite = this.giManager.getGiDiffuseHalf();
                    if (giDiffuseWrite != null) {
                        int oldLayout = giDiffuseWrite.getCurrentLayout();
                        VulkanImage.fillBarrier2(
                                postImgBarriers.get(postImgCount++), giDiffuseWrite,
                                VulkanImage.srcStageForLayout(oldLayout),
                                VulkanImage.srcAccessForLayout(oldLayout),
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                oldLayout, VK_IMAGE_LAYOUT_GENERAL);
                        giDiffuseWrite.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                    }

                    int postBufCap = (sharcReady ? SharcRadianceCache.BARRIER_BUFFER_COUNT : 0)
                            + DirectLightManager.POST_WIN_B_BARRIER_COUNT
                            + (this.svgfDenoiserManager != null ? SvgfDenoiserManager.POST_WIN_B_BARRIER_COUNT : 0);
                    VkBufferMemoryBarrier2KHR.Buffer postBufBarriers = null;
                    if (postBufCap > 0) {
                        postBufBarriers = VkBufferMemoryBarrier2KHR.calloc(postBufCap, stack);
                        int postBufOff = 0;
                        if (sharcReady) {
                            postBufOff = this.sharcRadianceCache.fillBufferBarriers(
                                    postBufBarriers, postBufOff,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                                    VK_ACCESS_2_SHADER_READ_BIT_KHR);
                        }
                        postBufOff = this.directLightManager.fillPostWindowBBarriers(postBufBarriers, postBufOff);
                        if (this.svgfDenoiserManager != null) {
                            postBufOff = this.svgfDenoiserManager.fillPostWindowBBarriers(postBufBarriers, postBufOff);
                        }
                        if (postBufOff == 0) {
                            postBufBarriers = null;
                        } else if (postBufOff < postBufCap) {
                            postBufBarriers.limit(postBufOff);
                        }
                    }

                    if (postImgCount > 0 || postBufBarriers != null) {
                        VkDependencyInfoKHR postDepInfo = VkDependencyInfoKHR.calloc(stack);
                        postDepInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
                        if (postImgCount > 0) {
                            postImgBarriers.limit(postImgCount);
                            postDepInfo.pImageMemoryBarriers(postImgBarriers);
                        }
                        if (postBufBarriers != null) {
                            postDepInfo.pBufferMemoryBarriers(postBufBarriers);
                        }
                        vkCmdPipelineBarrier2KHR(cmd, postDepInfo);
                    }
                    // Overlap SVGF directHistMask[curr] 4 KiB clear with SIGMA_SUN & DIFFUSE_GI (0 extra barriers!).
                    if (this.svgfDenoiserManager != null) {
                        this.svgfDenoiserManager.recordPreTemporalFill(cmd);
                    }
                }

                // Stage 10: Contact-hardening SIGMA 1-ch sun shadow denoiser (strictly AFTER Post-WinB barrier!)
                if (sigmaSunActive) {
                    GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SIGMA_SUN);
                    try {
                        this.directLightManager.dispatchSigmaSunDenoise(cmd, currentFrame, this.mrtGbuffer);
                    } finally {
                        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SIGMA_SUN);
                    }
                }

                VulkanImage prevGiMoments = (this.svgfDenoiserManager != null)
                        ? this.svgfDenoiserManager.getPrevGiMoments()
                        : null;

                // Diffuse GI + prefilter reads sunIrradiance, blockIrradiance, ircVolume, skyCloudEnvLUT, stbn3D, prevGiMoments
                this.giManager.dispatchDiffuseAndPrefilter(
                        cmd,
                        currentFrame,
                        this.mrtGbuffer,
                        this.shadowMap,
                        this.voxelWorldManager,
                        this.lightGridManager,
                        this.rtAccelerationManager,
                        this.sharcRadianceCache,
                        this.directLightManager.getSunIrradiance(),
                        this.directLightManager.getBlockIrradiance(),
                        skyCloudEnv,
                        this.atmosphereManager,
                        beerShadowImg,
                        dynLightsBuf,
                        stbn3D,
                        prevGiMoments
                );

                if (this.svgfDenoiserManager != null) {
                    this.svgfDenoiserManager.setDirectTileMaskBuffer(this.directLightManager.getDirectTileMask());
                    this.svgfDenoiserManager.render(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.giManager,
                            this.invCurrMVP,
                            this.cameraDelta,
                            jitterDeltaX,
                            jitterDeltaY
                    );
                }

                if (specReady && this.svgfDenoiserManager != null && this.rtSpecularManager != null) {
                    this.rtSpecularManager.setPrevHdrColor(
                            this.volumetricManager.getPrevHdrColorSafe(),
                            this.volumetricManager.isPrevHdrColorReady() && !cameraCut
                    );
                    this.rtSpecularManager.render(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.svgfDenoiserManager,
                            this.shadowMap,
                            this.voxelWorldManager,
                            this.lightGridManager,
                            this.giManager,
                            this.rtAccelerationManager,
                            this.sharcRadianceCache,
                            skyCloudEnv,
                            this.atmosphereManager,
                            beerShadowImg,
                            dynLightsBuf,
                            stbn3D
                    );
                }

                if (this.svgfDenoiserManager != null) {
                    this.volumetricManager.dispatchComposite(
                            cmd,
                            currentFrame,
                            this.mrtGbuffer,
                            this.directLightManager,
                            this.svgfDenoiserManager,
                            this.voxelWorldManager,
                            this.upscalerManager != null ? this.upscalerManager.getDepthR32f() : null,
                            this.rtSpecularManager != null ? this.rtSpecularManager.getDenoisedSpecular() : null,
                            this.rainParticleManager != null ? this.rainParticleManager.getRippleGridBuffer() : null,
                            this.atmosphereManager,
                            this.weatherSimulationManager,
                            entityCapsulesBuf
                    );
                    if (this.referencePathTracer != null && this.referencePathTracer.isEnabled()) {
                        this.referencePathTracer.dispatch(
                                cmd,
                                currentFrame,
                                this.frameContext,
                                this.mrtGbuffer,
                                this.volumetricManager.getHdrColor(),
                                this.voxelWorldManager,
                                this.lightGridManager,
                                this.rtAccelerationManager,
                                this.atmosphereManager,
                                dynLightsBuf
                        );
                    }
                }
            }
        }

        if (this.shadowMap != null) {
            var sunColor = this.shadowMap.getSunColor();
            float intensity = this.shadowMap.getSunIntensity();
            HybridUniformBank.putVec4(HybridUniformBank.getSunColorAndElev(),
                    sunColor.x * intensity,
                    sunColor.y * intensity,
                    sunColor.z * intensity,
                    this.shadowMap.getRawSunElevation());
        }

        if (pipelineReady && this.translucentPassManager != null && this.volumetricManager != null) {
            boolean rainRippleActive = this.rainParticleManager != null
                    && this.rainParticleManager.getRippleGridBuffer() != null
                    && this.rainParticleManager.isRippleFieldActive();
            boolean weatherWasActive = this.weatherSimulationManager != null && this.weatherSimulationManager.isActiveThisFrame();
            VulkanImage translucentBsm = (this.volumetricManager.isBsmActive() && weatherWasActive)
                    ? this.volumetricManager.getBeerShadowMap()
                    : (this.atmosphereManager != null ? this.atmosphereManager.getDummyWhiteBsm() : null);
            Minecraft mcClouds = Minecraft.getInstance();
            boolean translucentCloudsEnabled = (this.frameContext.dimMode == EnvironmentState.DIM_OVERWORLD)
                    && weatherWasActive
                    && (mcClouds == null || mcClouds.options == null
                            || mcClouds.options.getCloudsType() != net.minecraft.client.CloudStatus.OFF);
            VulkanImage cloudResolvedImg = translucentCloudsEnabled ? this.volumetricManager.getCloudHalf() : null;
            VulkanImage cloudMetaImg = translucentCloudsEnabled ? this.volumetricManager.getCloudMetaResolved() : null;
            float invRenderW = 1.0f / Math.max(1, this.renderWidth);
            float invRenderH = 1.0f / Math.max(1, this.renderHeight);
            this.translucentPassManager.setHizDepth(
                    specReadyForTranslucent && this.rtSpecularManager != null
                            ? this.rtSpecularManager.getHizDepth()
                            : null
            );
            this.translucentPassManager.render(
                    cmd,
                    currentFrame,
                    this.mrtGbuffer,
                    this.volumetricManager.getHdrColor(),
                    this.volumetricManager.getFroxelAccum(),
                    this.volumetricManager.getBlockFog() != null ? this.volumetricManager.getBlockFog().getHalfFog() : null,
                    this.volumetricManager.getBlockFogVolume(),
                    this.volumetricManager.getBlockFogAnchorX(),
                    this.volumetricManager.getBlockFogAnchorY(),
                    this.volumetricManager.getBlockFogAnchorZ(),
                    this.volumetricManager.isBlockFogVolumeActive(),
                    this.voxelWorldManager,
                    this.shadowMap,
                    this.giManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.sharcRadianceCache,
                    this.currModelView,
                    this.currJitteredProj,
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    timeSec,
                    this.smoothEyeSkyLight,
                    this.rainParticleManager != null ? this.rainParticleManager.getRippleGridBuffer() : null,
                    rainRippleActive,
                    this.frameContext.rainLevel,
                    this.atmosphereManager,
                    translucentBsm,
                    dynLightsBuf,
                    cloudResolvedImg,
                    cloudMetaImg,
                    translucentCloudsEnabled,
                    this.currJitterX * invRenderW,
                    this.currJitterY * invRenderH
            );
        }

        if (pipelineReady && this.volumetricManager != null && this.volumetricManager.getBlockFog() != null) {
            this.volumetricManager.getBlockFog().commitFrame();
        }

        updateForwardLightingUniforms();

        if (pipelineReady && this.forwardEntityPassManager != null && this.volumetricManager != null) {
            GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.FORWARD_ENTITY);
            try {
                this.forwardEntityPassManager.render(
                        cmd,
                        this.mrtGbuffer,
                        this.volumetricManager.getHdrColor(),
                        this.renderWidth,
                        this.renderHeight
                );
            } finally {
                GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.FORWARD_ENTITY);
            }
        } else if (this.forwardEntityPassManager != null) {
            this.forwardEntityPassManager.resetFrame();
        }

        if (pipelineReady && this.screenshotHelper.shouldDumpHdr(this.worldFrameCounter + 1)) {
            String hdrPath = this.screenshotHelper.consumePendingHdrDumpPath();
            VulkanImage hdrSrc = (this.referencePathTracer != null && this.referencePathTracer.isEnabled()
                    && this.referencePathTracer.getAccumImage() != null)
                    ? this.referencePathTracer.getAccumImage()
                    : ((this.volumetricManager != null) ? this.volumetricManager.getHdrColor() : null);
            if (hdrPath != null && hdrSrc != null) {
                this.screenshotHelper.recordHdrDump(cmd, hdrSrc, hdrPath);
            }
        }

        if (pipelineReady && this.upscalerManager != null && this.volumetricManager != null) {
            float fovVerticalRad = 2.0f * (float) Math.atan(1.0 / Math.max(1e-4, Math.abs(this.currUnjitteredProj.m11())));
            float camMotionSpeed = 0.0f;
            if (this.hasPrevFrame && !cameraCut) {
                float transDelta = this.cameraDelta.length();
                float rotDelta = 0.0f;
                if (this.hasPrevForward && validForward) {
                    float dfx = this.currForward.x - this.prevForward.x;
                    float dfy = this.currForward.y - this.prevForward.y;
                    float dfz = this.currForward.z - this.prevForward.z;
                    rotDelta = (float) Math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz);
                }
                float sum = transDelta + rotDelta;
                if (Float.isFinite(sum)) {
                    camMotionSpeed = sum;
                }
            }
            // Pass FSR 3 geometry-shift jitter (-currJitterX, -currJitterY); UpscalerManager negates to
            // DLSS sample-offset sign (+currJitterX, +currJitterY) when DLSS is active (dlssInvertJitter).
            this.upscalerManager.upscale(
                    cmd,
                    currentFrame,
                    this.mrtGbuffer,
                    this.volumetricManager.getHdrColor(),
                    -this.currJitterX,
                    -this.currJitterY,
                    jitterDeltaX,
                    jitterDeltaY,
                    fovVerticalRad,
                    cameraCut,
                    camMotionSpeed
            );
        }

        if (pipelineReady && this.rainParticleManager != null && this.volumetricManager != null
                && this.upscalerManager != null && this.upscalerManager.getUpscaledHdr() != null
                && this.shadowMap != null && this.voxelWorldManager != null
                && this.giManager != null && this.lightGridManager != null) {
            if (this.weatherSimulationManager != null && this.weatherSimulationManager.isActiveThisFrame()) {
                this.rainParticleManager.setExternalWeatherWind(
                        this.weatherSimulationManager.getLocalWindX(),
                        this.weatherSimulationManager.getLocalWindZ(),
                        this.weatherSimulationManager.getLocalStormStrength(),
                        true
                );
            } else {
                this.rainParticleManager.setExternalWeatherWind(0.0f, 0.0f, 0.0f, false);
            }
            this.rainParticleManager.renderRain(
                    cmd,
                    currentFrame,
                    level,
                    this.frameContext,
                    this.mrtGbuffer,
                    this.upscalerManager.getUpscaledHdr(),
                    this.volumetricManager.getHdrColor(),
                    this.volumetricManager.getFroxelAccum(),
                    this.volumetricManager.getBlockFogVolume(),
                    this.volumetricManager.getBlockFogAnchorX(),
                    this.volumetricManager.getBlockFogAnchorY(),
                    this.volumetricManager.getBlockFogAnchorZ(),
                    this.volumetricManager.isBlockFogVolumeActive(),
                    this.voxelWorldManager,
                    this.shadowMap,
                    this.giManager,
                    this.lightGridManager,
                    this.rtAccelerationManager,
                    this.sharcRadianceCache,
                    this.atmosphereManager != null ? this.atmosphereManager.getSkyCloudEnvLUT() : null,
                    this.currModelView,
                    this.currJitteredProj,
                    (float) dtSec,
                    rainWorldReset,
                    dynLightsBuf
            );
        }

        this.pendingPipelineReady = pipelineReady;
        this.pendingCameraCut = cameraCut;
        this.pendingValidForward = validForward;
        this.pendingCurrCameraType = currCameraType;
        this.pendingPostProcessAndPresent = true;

        if (pipelineReady
                && this.postProcessManager != null
                && this.upscalerManager != null
                && this.upscalerManager.getUpscaledHdr() != null
                && HybridConfig.DEBUG_VIEW == HybridConfig.DebugView.LIT) {
            beginNativeHandPass(cmd, renderer, this.upscalerManager.getUpscaledHdr());
            if (this.handPassOpen) {
                GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.HAND_PASS);
                this.handPassProfileActive = true;
            }
        }

        cpuTimings.endSpan(CpuFrameTimings.CpuSpan.TLAS_AND_PARAMS);
        cpuTimings.endSpan(CpuFrameTimings.CpuSpan.COMPUTE_RECORD);
        cpuTimings.beginSpan(CpuFrameTimings.CpuSpan.POST_HAND_HUD);
    }

    /**
     * Stage 2 of post-GBuffer frame completion (called right after {@code GameRenderer.renderItemInHand}
     * and idempotently at {@code GameRenderer.renderLevel} RETURN): closes the native-resolution HDR
     * hand pass, runs exposure adaptation &amp; 5-pass Bloom over {@code upscaledHdr}, tonemaps &amp;
     * presents to the SwapChain, and advances temporal frame history.
     */
    public void finishPostProcessAndPresent() {
        if (!this.pendingPostProcessAndPresent) {
            return;
        }
        this.pendingPostProcessAndPresent = false;

        Renderer renderer = Renderer.getInstance();
        if (!Renderer.isRecording()) {
            this.handPassOpen = false;
            this.handPassProfileActive = false;
            this.preFrameColorClearSkipped = false;
            this.preFrameDepthClearSkipped = false;
            restoreRenderSizeUniform();
            if (renderer != null) {
                renderer.setHybridHandPassActive(false);
                renderer.setDynamicRenderingActive(false);
                renderer.setActiveTargetSignature(RenderTargetKind.SWAPCHAIN);
            }
            return;
        }

        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        int currentFrame = Renderer.getCurrentFrame();
        endHandPassIfOpen(cmd);
        if (this.handPassProfileActive) {
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.HAND_PASS);
            this.handPassProfileActive = false;
        }
        // Ensure no open SwapChain/FBO render pass remains (e.g. when DEBUG_VIEW != LIT and
        // renderItemInHand rebound auxRenderPass) before PostProcessManager dispatches compute.
        renderer.endRenderPass(cmd);

        boolean pipelineReady = this.pendingPipelineReady;
        boolean cameraCut = this.pendingCameraCut;
        boolean validForward = this.pendingValidForward;
        CameraType currCameraType = this.pendingCurrCameraType;
        Minecraft mc = Minecraft.getInstance();

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.TONEMAP_HUD);
        this.tonemapHudActive = true;
        if (pipelineReady && this.postProcessManager != null && this.upscalerManager != null) {
            // Honor HybridConfig.SHARPNESS via zero-cost 5-tap CAS in tonemap_present.fsh when DLSS
            // upscaled this frame (FSR 3 already runs built-in RCAS; upscale_fallback runs its own RCAS).
            float casSharpness = this.upscalerManager.wasLastUpscaleDlss()
                    ? Math.clamp(Float.isFinite(HybridConfig.SHARPNESS) ? HybridConfig.SHARPNESS : 0.0f, 0.0f, 1.0f)
                    : 0.0f;
            this.postProcessManager.runExposureAndBloom(
                    cmd,
                    currentFrame,
                    this.upscalerManager.getUpscaledHdr(),
                    this.displayWidth,
                    this.displayHeight,
                    this.renderWidth,
                    this.renderHeight,
                    this.shadowMap != null ? this.shadowMap.getRawSunElevation() : 0.0f,
                    cameraCut,
                    this.frameContext.dimMode,
                    this.frameContext.hasSkyLight,
                    this.weatherSimulationManager != null ? this.weatherSimulationManager.getLocalStormStrength() : 0.0f,
                    this.smoothEyeSkyLight,
                    casSharpness
            );
        }

        ensureCompositePipelinesMatchFormat();

        // Switch back to native SwapChain for final full-res composite / debug view and vanilla HUD/GUI.
        // For full-screen LIT tonemap present, bind tonemapRenderPass (LOAD_OP_DONT_CARE color +
        // LOAD_OP_CLEAR depth=1.0) to eliminate SwapChain LOAD_OP_LOAD + redundant depth clear.
        boolean useDirectTonemap = pipelineReady
                && HybridConfig.DEBUG_VIEW == HybridConfig.DebugView.LIT
                && this.postProcessManager != null
                && this.postProcessManager.isPresentReady()
                && this.upscalerManager != null;
        if (useDirectTonemap && renderer.getMainPass() instanceof DefaultMainPass defaultMainPass) {
            defaultMainPass.rebindForTonemap(cmd);
        } else {
            renderer.getMainPass().rebindMainTarget();
            if (this.usingSwapChainHandDepth || this.preFrameDepthClearSkipped) {
                VRenderSystem.clearDepth(1.0);
                Renderer.clearAttachments(cmd, GL11.GL_DEPTH_BUFFER_BIT);
            }
        }

        if (pipelineReady) {
            Renderer.pushDebugSection("Hybrid_DebugComposite");

            drawDebugComposite(renderer, cmd);

            Renderer.popDebugSection();
        } else if (this.preFrameColorClearSkipped) {
            VRenderSystem.setClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            Renderer.clearAttachments(cmd, GL11.GL_COLOR_BUFFER_BIT);
        }
        this.preFrameColorClearSkipped = false;
        this.preFrameDepthClearSkipped = false;

        this.prevUnjitteredVP.set(this.currUnjitteredVP);
        this.prevJitterX = this.currJitterX;
        this.prevJitterY = this.currJitterY;
        this.prevCamX = this.pendingCamX;
        this.prevCamY = this.pendingCamY;
        this.prevCamZ = this.pendingCamZ;
        if (validForward) {
            this.prevForward.set(this.currForward);
        }
        this.hasPrevForward = validForward;
        this.prevCameraType = currCameraType;
        this.frameCounter++;
        if (mc == null || !mc.isPaused()) {
            this.haltonFrameCounter++;
        }
        this.worldFrameCounter++;
    }

    private VulkanImage getReusableSwapChainDepth(Renderer renderer) {
        if (renderer == null) {
            return null;
        }
        SwapChain swapChain = renderer.getSwapChain();
        if (swapChain == null || swapChain.getDepthFormat() != MrtGbuffer.DEPTH_FORMAT) {
            return null;
        }
        VulkanImage scDepth = swapChain.getDepthAttachment();
        if (scDepth == null || scDepth.getId() == 0L
                || scDepth.format != MrtGbuffer.DEPTH_FORMAT
                || scDepth.width != this.displayWidth
                || scDepth.height != this.displayHeight) {
            return null;
        }
        return scDepth;
    }

    private void createHandDepthTarget() {
        if (this.displayWidth <= 0 || this.displayHeight <= 0) {
            return;
        }
        // F-08: Reuse SwapChain.depthAttachment when its format matches LINEAR_HDR_FORWARD (D32_SFLOAT)
        // to reclaim ~18.9 MiB VRAM at 3440x1440; fall back to a dedicated D32_SFLOAT target if D24S8.
        if (getReusableSwapChainDepth(Renderer.getInstance()) != null) {
            freeHandDepthTarget();
            this.usingSwapChainHandDepth = true;
            return;
        }
        this.usingSwapChainHandDepth = false;
        if (this.handDepth != null && this.handDepth.width == this.displayWidth && this.handDepth.height == this.displayHeight) {
            return;
        }
        freeHandDepthTarget();
        this.handDepth = VulkanImage.builder(this.displayWidth, this.displayHeight)
                .setName("Hybrid HandDepth")
                .setFormat(MrtGbuffer.DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
    }

    private void freeHandDepthTarget() {
        if (this.handDepth != null) {
            this.handDepth.free();
            this.handDepth = null;
        }
    }

    private VulkanImage resolveHandDepthTarget(Renderer renderer) {
        VulkanImage scDepth = getReusableSwapChainDepth(renderer);
        if (scDepth != null) {
            if (this.handDepth != null) {
                freeHandDepthTarget();
            }
            this.usingSwapChainHandDepth = true;
            return scDepth;
        }
        this.usingSwapChainHandDepth = false;
        createHandDepthTarget();
        return this.handDepth;
    }

    private void beginNativeHandPass(VkCommandBuffer cmd, Renderer renderer, VulkanImage upscaledHdr) {
        openNativeHandPass(cmd, renderer, upscaledHdr, true);
    }

    public void resumeNativeHandPass(VkCommandBuffer cmd, Renderer renderer) {
        if (this.upscalerManager == null || this.upscalerManager.getUpscaledHdr() == null) {
            return;
        }
        openNativeHandPass(cmd, renderer, this.upscalerManager.getUpscaledHdr(), false);
    }

    private void openNativeHandPass(VkCommandBuffer cmd, Renderer renderer, VulkanImage upscaledHdr, boolean clearDepth) {
        VulkanImage activeHandDepth = resolveHandDepthTarget(renderer);
        if (activeHandDepth == null || upscaledHdr == null) {
            return;
        }
        renderer.endRenderPass(cmd);

        try (MemoryStack stack = stackPush()) {
            VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(2, stack);
            int barrierCount = VulkanImage.appendTransition(
                    barriers, 0, upscaledHdr,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
            );

            int dCur = activeHandDepth.getCurrentLayout();
            int dOldLayout = clearDepth ? VK_IMAGE_LAYOUT_UNDEFINED : dCur;
            VulkanImage.fillBarrier2(
                    barriers.get(barrierCount++), activeHandDepth,
                    VulkanImage.srcStageForLayout(dCur),
                    VulkanImage.srcAccessForLayout(dCur),
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                    dOldLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            );
            activeHandDepth.setCurrentLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VulkanImage.flushImageBarriers(stack, cmd, barriers, barrierCount);

            VkRenderingAttachmentInfo.Buffer colorAtt = VkRenderingAttachmentInfo.calloc(1, stack);
            colorAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
            colorAtt.imageView(upscaledHdr.getImageView());
            colorAtt.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            colorAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
            colorAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

            VkRenderingAttachmentInfo depthAtt = VkRenderingAttachmentInfo.calloc(stack);
            depthAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
            depthAtt.imageView(activeHandDepth.getImageView());
            depthAtt.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            depthAtt.loadOp(clearDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD);
            depthAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
            depthAtt.clearValue().depthStencil().set(1.0f, 0);

            VkRect2D renderArea = VkRect2D.malloc(stack);
            renderArea.offset().set(0, 0);
            renderArea.extent().set(this.displayWidth, this.displayHeight);

            VkRenderingInfo info = VkRenderingInfo.calloc(stack);
            info.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
            info.renderArea(renderArea);
            info.layerCount(1);
            info.pColorAttachments(colorAtt);
            info.pDepthAttachment(depthAtt);

            vkCmdBeginRenderingKHR(cmd, info);
            this.handPassOpen = true;
            renderer.setDynamicRenderingActive(true);
            renderer.setActiveTargetSignature(RenderTargetKind.LINEAR_HDR_FORWARD);
            renderer.setHybridHandPassActive(true);
            renderer.setBoundFramebuffer(renderer.getMainPass().getMainFramebuffer());

            // Match HybridRenderSize4.xy to native display resolution while rendering the 1st-person hand
            // so shaders without _hybridCamRelPos (e.g. held maps using text shaders) compute valid screen UVs.
            HybridUniformBank.putVec4(HybridUniformBank.getHybridRenderSize4(),
                    (float) this.displayWidth, (float) this.displayHeight, 0.0f, 0.0f);

            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(this.displayHeight);
            viewport.width(this.displayWidth);
            viewport.height(-this.displayHeight);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(this.displayWidth, this.displayHeight);
            vkCmdSetScissor(cmd, 0, scissor);
        }

        if (com.mojang.blaze3d.systems.RenderSystem.getDevice() != null) {
            var enc = (net.vulkanmod.render.engine.VkCommandEncoder) com.mojang.blaze3d.systems.RenderSystem.getDevice().createCommandEncoder();
            enc.invalidateCachedPipelineState();
        }
        Renderer.pushDebugSection("Hybrid_NativeHand");
    }

    public void endHandPassIfOpen(VkCommandBuffer cmd) {
        if (!this.handPassOpen) {
            return;
        }
        this.handPassOpen = false;
        Renderer renderer = Renderer.getInstance();
        try {
            if (cmd != null) {
                vkCmdEndRenderingKHR(cmd);
            }
        } finally {
            if (renderer != null) {
                renderer.setDynamicRenderingActive(false);
                renderer.setHybridHandPassActive(false);
                renderer.setActiveTargetSignature(RenderTargetKind.SWAPCHAIN);
                renderer.setBoundFramebuffer(null);
            }
            if (cmd != null && this.upscalerManager != null && this.upscalerManager.getUpscaledHdr() != null) {
                VulkanImage upscaledHdr = this.upscalerManager.getUpscaledHdr();
                VulkanImage sharedDepth = this.usingSwapChainHandDepth ? getReusableSwapChainDepth(renderer) : null;
                try (MemoryStack stack = stackPush()) {
                    if (sharedDepth != null) {
                        VkImageMemoryBarrier2.Buffer barriers = VkImageMemoryBarrier2.calloc(2, stack);
                        int count = VulkanImage.appendTransition(
                                barriers, 0, upscaledHdr,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR
                        );
                        VulkanImage.fillBarrier2(
                                barriers.get(count++), sharedDepth,
                                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                        );
                        VulkanImage.flushImageBarriers(stack, cmd, barriers, count);
                    } else {
                        upscaledHdr.transitionTo(
                                stack, cmd,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR
                        );
                    }
                }
            }
            restoreRenderSizeUniform();
            VRenderSystem.enableCull();
            GlStateManager._disableBlend();
            GlStateManager._enableDepthTest();
            GlStateManager._depthMask(true);
            GlStateManager._colorMask(true, true, true, true);
            GlStateManager._disablePolygonOffset();
            GlStateManager._disableScissorTest();
            net.vulkanmod.gl.VkGlFramebuffer.resetBoundFramebuffer();
            Renderer.popDebugSection();
        }
    }

    private void updateForwardLightingUniforms() {
        float sunDirX = 0.0f;
        float sunDirY = 1.0f;
        float sunDirZ = 0.0f;
        float sunIntensity = 0.0f;
        float sunColR = 1.0f;
        float sunColG = 1.0f;
        float sunColB = 1.0f;
        float rawSunElev = 0.5f;

        if (this.shadowMap != null) {
            Vector3f sDir = this.shadowMap.getSunDirection();
            Vector3f sCol = this.shadowMap.getSunColor();
            sunDirX = sDir.x;
            sunDirY = sDir.y;
            sunDirZ = sDir.z;
            sunIntensity = this.shadowMap.getSunIntensity();
            sunColR = sCol.x;
            sunColG = sCol.y;
            sunColB = sCol.z;
            rawSunElev = this.shadowMap.getRawSunElevation();
        }

        int dimMode = this.frameContext.dimMode;
        float rainWetness = (dimMode == EnvironmentState.DIM_OVERWORLD) ? this.smoothRainWetness : 0.0f;
        float rainLevel = (dimMode == EnvironmentState.DIM_OVERWORLD) ? Math.clamp(this.frameContext.rainLevel, 0.0f, 1.0f) : 0.0f;
        float thunderLevel = (dimMode == EnvironmentState.DIM_OVERWORLD) ? Math.clamp(this.frameContext.thunderLevel, 0.0f, 1.0f) : 0.0f;
        Minecraft mcFwd = Minecraft.getInstance();
        boolean fwdCloudsEnabled = (dimMode == EnvironmentState.DIM_OVERWORLD)
                && (mcFwd == null || mcFwd.options == null
                        || mcFwd.options.getCloudsType() != net.minecraft.client.CloudStatus.OFF);
        if (fwdCloudsEnabled && HybridConfig.CLOUD_SHADOWS_ENABLED) {
            float weatherAttenT = Mth.clamp(rainLevel * 0.5f + thunderLevel * 0.5f, 0.0f, 1.0f);
            sunIntensity *= Mth.lerp(weatherAttenT, 1.0f, 0.45f);
        }

        float skyAmbR;
        float skyAmbG;
        float skyAmbB;
        if (dimMode == EnvironmentState.DIM_NETHER) {
            skyAmbR = 0.045f;
            skyAmbG = 0.020f;
            skyAmbB = 0.014f;
        } else if (dimMode == EnvironmentState.DIM_END) {
            skyAmbR = 0.030f;
            skyAmbG = 0.024f;
            skyAmbB = 0.046f;
        } else {
            // Physical Rayleigh + Mie hemisphere sky irradiance (Lambertian E/pi) derived from
            // CelestialState + AtmosphereManager physical constants & WeatherSimulationManager cloud cover.
            // Strictly gated by eyeSkyLight so deep caves (eyeSkyLight == 0) receive 0.0 ambient leak.
            float eyeSkyT = Mth.clamp(this.smoothEyeSkyLight / 0.20f, 0.0f, 1.0f);
            float eyeSkyGate = eyeSkyT * eyeSkyT * (3.0f - 2.0f * eyeSkyT);
            if (eyeSkyGate <= 0.0f) {
                skyAmbR = 0.0f;
                skyAmbG = 0.0f;
                skyAmbB = 0.0f;
            } else {
                float sunElev = this.celestialState.getSunElevation();
                float turbidity = Math.max(0.35f, this.celestialState.getMieTurbidity());
                // Hillaire 2020 sea-level zenith optical depths: tau_R = sigma_R * H_R (8 km), tau_M = sigma_M * H_M (1.2 km)
                final float effAirMass = 1.65f;
                float rayR = 1.0f - (float) Math.exp(-0.046416f * effAirMass);
                float rayG = 1.0f - (float) Math.exp(-0.108464f * effAirMass);
                float rayB = 1.0f - (float) Math.exp(-0.264800f * effAirMass);
                float mieScat = 1.0f - (float) Math.exp(-0.0047952f * turbidity * effAirMass);

                // Daytime + civil/nautical twilight solar dome irradiance
                float twiT = Mth.clamp((sunElev + 0.14f) / 0.32f, 0.0f, 1.0f);
                float twilightGate = twiT * twiT * (3.0f - 2.0f * twiT);
                float upperSunE = (AtmosphereManager.SUN_RADIANCE_SCALE / (float) Math.PI) * twilightGate;
                Vector3f dirSunCol = this.celestialState.getDirectSunColor();
                float dirSunI = this.celestialState.getDirectSunIntensity();
                // Blend upper-atmosphere (blue zenith Rayleigh) with lower-atmosphere reddened sun color
                float sunElevW = Mth.clamp((sunElev + 0.04f) / 0.34f, 0.0f, 1.0f);
                float effSunR = Mth.lerp(sunElevW, 0.78f, Math.max(dirSunCol.x, 0.25f));
                float effSunG = Mth.lerp(sunElevW, 0.68f, Math.max(dirSunCol.y, 0.20f));
                float effSunB = Mth.lerp(sunElevW, 0.64f, Math.max(dirSunCol.z, 0.18f));
                float solarScale = Math.max(upperSunE * 0.21f, dirSunI * 0.22f);
                float solR = solarScale * effSunR * (rayR + mieScat * 0.85f);
                float solG = solarScale * effSunG * (rayG + mieScat * 0.85f);
                float solB = solarScale * effSunB * (rayB + mieScat * 0.85f);

                // Nighttime lunar Rayleigh + Mie dome irradiance + faint airglow/starlight floor
                Vector3f dirMoonCol = this.celestialState.getDirectMoonColor();
                float moonScale = this.celestialState.getDirectMoonIntensity() * 0.35f;
                float lunR = moonScale * dirMoonCol.x * (rayR + mieScat * 0.85f) + 0.0032f;
                float lunG = moonScale * dirMoonCol.y * (rayG + mieScat * 0.85f) + 0.0044f;
                float lunB = moonScale * dirMoonCol.z * (rayB + mieScat * 0.85f) + 0.0078f;

                float baseR = solR + lunR;
                float baseG = solG + lunG;
                float baseB = solB + lunB;

                float cloudCover = (fwdCloudsEnabled && this.weatherSimulationManager != null
                        && this.weatherSimulationManager.isActiveThisFrame())
                        ? Mth.clamp(this.weatherSimulationManager.getMeanCloudCoverage(), 0.0f, 1.0f)
                        : 0.0f;
                float overcastT = Mth.clamp(Math.max(rainLevel, cloudCover * 0.70f), 0.0f, 1.0f);
                float stormAtten = Mth.lerp(Mth.clamp(rainLevel * 0.65f + thunderLevel * 0.35f, 0.0f, 1.0f), 1.0f, 0.52f);
                float cloudAtten = Mth.lerp(cloudCover, 1.0f, 0.78f);
                float luma = baseR * 0.2126f + baseG * 0.7152f + baseB * 0.0722f;
                float desatMix = overcastT * 0.62f;
                float scale = Math.min(stormAtten, cloudAtten) * eyeSkyGate;
                skyAmbR = Mth.lerp(desatMix, baseR, luma) * scale;
                skyAmbG = Mth.lerp(desatMix, baseG, luma) * scale;
                skyAmbB = Mth.lerp(desatMix, baseB, luma) * scale;
            }
        }

        HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardSunDir(),
                sunDirX, sunDirY, sunDirZ, sunIntensity);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardSunCol(),
                sunColR, sunColG, sunColB, rainWetness);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardSkyAmb(),
                skyAmbR, skyAmbG, skyAmbB, (float) dimMode);

        if (this.dynamicEntityLightManager != null && this.dynamicEntityLightManager.hasDominantLight()) {
            HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardDynPos(),
                    this.dynamicEntityLightManager.getDominantLightPosX(),
                    this.dynamicEntityLightManager.getDominantLightPosY(),
                    this.dynamicEntityLightManager.getDominantLightPosZ(),
                    this.dynamicEntityLightManager.getDominantLightRadius());
            HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardDynCol(),
                    this.dynamicEntityLightManager.getDominantLightColorR(),
                    this.dynamicEntityLightManager.getDominantLightColorG(),
                    this.dynamicEntityLightManager.getDominantLightColorB(),
                    this.dynamicEntityLightManager.getDominantLightPower());
        } else {
            HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardDynPos(), 0.0f, 0.0f, 0.0f, 0.0f);
            HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardDynCol(), 0.0f, 0.0f, 0.0f, 0.0f);
        }

        if (this.lightGridManager != null) {
            this.lightGridManager.sampleNearestBlockLightTint(
                    this.pendingCamX, this.pendingCamY, this.pendingCamZ,
                    this.forwardBlockLightTint, this.forwardBlockLightPos);
        } else {
            this.forwardBlockLightTint[0] = LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_R;
            this.forwardBlockLightTint[1] = LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_G;
            this.forwardBlockLightTint[2] = LightGridManager.DEFAULT_BLOCK_LIGHT_TINT_B;
            this.forwardBlockLightPos[0] = 0.0f;
            this.forwardBlockLightPos[1] = 0.0f;
            this.forwardBlockLightPos[2] = 0.0f;
            this.forwardBlockLightPos[3] = 0.0f;
        }
        float aboveCloudOvercastAtten = 1.0f;
        if (fwdCloudsEnabled
                && this.pendingCamY > 195.0
                && this.weatherSimulationManager != null
                && this.weatherSimulationManager.isActiveThisFrame()) {
            float cloudCover = Math.clamp(this.weatherSimulationManager.getMeanCloudCoverage(), 0.0f, 1.0f);
            if (cloudCover > 0.45f) {
                float altW = Mth.clamp((float) ((this.pendingCamY - 195.0) / 70.0), 0.0f, 1.0f);
                altW = altW * altW * (3.0f - 2.0f * altW);
                float covW = Mth.clamp((cloudCover - 0.45f) / 0.40f, 0.0f, 1.0f);
                covW = covW * covW * (3.0f - 2.0f * covW);
                float targetAtten = Mth.lerp(cloudCover, 1.0f, 0.25f);
                aboveCloudOvercastAtten = Mth.lerp(altW * covW, 1.0f, targetAtten);
            }
        }
        HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardBlockCol(),
                this.forwardBlockLightTint[0],
                this.forwardBlockLightTint[1],
                this.forwardBlockLightTint[2],
                aboveCloudOvercastAtten);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridForwardBlockPos(),
                this.forwardBlockLightPos[0],
                this.forwardBlockLightPos[1],
                this.forwardBlockLightPos[2],
                this.forwardBlockLightPos[3]);
    }

    /**
     * Rotates a world-space unit direction vector into view space using the upper-left 3x3
     * rotation of {@code modelView}, preserving unit length for orthogonal camera matrices.
     */
    public static Vector3f rotateWorldDirToViewSpace(Matrix4f modelView, float wx, float wy, float wz, Vector3f out) {
        if (out == null) {
            out = new Vector3f();
        }
        if (modelView == null) {
            out.set(wx, wy, wz);
        } else {
            float vx = modelView.m00() * wx + modelView.m10() * wy + modelView.m20() * wz;
            float vy = modelView.m01() * wx + modelView.m11() * wy + modelView.m21() * wz;
            float vz = modelView.m02() * wx + modelView.m12() * wy + modelView.m22() * wz;
            out.set(vx, vy, vz);
        }
        float lenSq = out.lengthSquared();
        if (lenSq > 1e-10f) {
            out.mul((float) (1.0 / Math.sqrt(lenSq)));
        }
        return out;
    }

    private void drawDebugComposite(Renderer renderer, VkCommandBuffer cmd) {
        boolean useDirectTonemap = (HybridConfig.DEBUG_VIEW == HybridConfig.DebugView.LIT
                && this.postProcessManager != null
                && this.postProcessManager.isPresentReady()
                && this.upscalerManager != null);
        if (!useDirectTonemap && this.debugCompositePipeline == null) {
            return;
        }

        if (useDirectTonemap) {
            this.postProcessManager.drawPresent(
                    cmd,
                    Renderer.getCurrentFrame(),
                    this.upscalerManager.getUpscaledHdr(),
                    this.displayWidth,
                    this.displayHeight
            );
            return;
        }

        GlStateManager._disableBlend();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        VRenderSystem.disableCull();
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        renderer.bindGraphicsPipeline(this.debugCompositePipeline);

        VTextureSelector.bindTexture(0, this.mrtGbuffer.getAlbedo());
        VTextureSelector.bindTexture(1, this.mrtGbuffer.getNormalMat());
        VTextureSelector.bindTexture(2, this.mrtGbuffer.getMotion());
        VTextureSelector.bindTexture(3, this.mrtGbuffer.getEmissive());
        VTextureSelector.bindTexture(4, this.shadowMap.getDepthImage());
        VTextureSelector.bindTexture(5, this.voxelWorldManager.getVoxelOccupancy());
        VTextureSelector.bindTexture(6, this.voxelWorldManager.getVoxelAlbedoEmit());
        VTextureSelector.bindTexture(7, this.voxelWorldManager.getVoxelSupermask());
        VTextureSelector.bindTexture(8, this.mrtGbuffer.getDepth());
        VTextureSelector.bindTexture(9, this.svgfDenoiserManager.getDenoisedDirect());
        VTextureSelector.bindTexture(10, this.giManager.getGiPrefilteredHalf());
        VTextureSelector.bindTexture(11, this.directLightManager.getSunIrradiance());
        VTextureSelector.bindTexture(12, this.volumetricManager.getHdrColor());
        VTextureSelector.bindTexture(13, this.upscalerManager.getUpscaledHdr());
        VTextureSelector.bindTexture(14, this.svgfDenoiserManager.getDenoisedGiHalf());
        this.debugLightGridDesc.setBuffer(this.lightGridManager.getLightGridBuffer());

        renderer.uploadAndBindUBOs(this.debugCompositePipeline);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        VRenderSystem.enableCull();
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
    }

    public void finishTonemapHudProfile() {
        this.preFrameColorClearSkipped = false;
        this.preFrameDepthClearSkipped = false;
        if (this.tonemapHudActive) {
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.TONEMAP_HUD);
            this.tonemapHudActive = false;
        }
    }

    public boolean shouldCaptureScreenshot() {
        return this.screenshotHelper.shouldCaptureScreenshot(this.worldFrameCounter);
    }

    public boolean hasPendingHdrDump() {
        return this.screenshotHelper.hasPendingHdrDump();
    }

    public void recordScreenshotCopy(VkCommandBuffer cmd, SwapChain swapChain) {
        this.screenshotHelper.recordScreenshotCopy(cmd, swapChain);
    }

    public void finalizeScreenshotAndQuitIfRequested(long submittedFence, SwapChain swapChain) {
        this.screenshotHelper.finalizeScreenshotAndQuitIfRequested(submittedFence, swapChain, this.worldFrameCounter);
    }

    private void restoreRenderSizeUniform() {
        float invW = 1.0f / Math.max(1, this.renderWidth);
        float invH = 1.0f / Math.max(1, this.renderHeight);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridRenderSize4(),
                (float) this.renderWidth, (float) this.renderHeight,
                this.currJitterX * invW, this.currJitterY * invH);
    }

    /**
     * ARCH-06: Drains all 6 pending reconfiguration flags behind at most a single
     * {@link Vulkan#waitIdle()} call per frame.
     */
    private void applyPendingReconfigurations(SwapChain swapChain) {
        boolean doRenderScale = this.pendingRenderScaleResize;
        boolean doUpscaler = this.pendingUpscalerReinit;
        boolean doShadow = this.pendingShadowResize;
        boolean doCloud = this.pendingCloudResize;
        boolean doRtFull = this.pendingRtReinit;
        boolean doRtPipe = this.pendingRtPipelineReinit;
        if (!doRenderScale && !doUpscaler && !doShadow && !doCloud && !doRtFull && !doRtPipe) {
            return;
        }
        this.pendingRenderScaleResize = false;
        this.pendingUpscalerReinit = false;
        this.pendingShadowResize = false;
        this.pendingCloudResize = false;
        this.pendingRtReinit = false;
        this.pendingRtPipelineReinit = false;

        Vulkan.waitIdle();

        if (doRenderScale) {
            onResizeInternal(swapChain.getWidth(), swapChain.getHeight(), true);
        }
        if (doUpscaler && this.upscalerManager != null) {
            this.upscalerManager.reinitBackend(true);
            this.hasPrevFrame = false;
            this.frameWasFirst = true;
        }
        if (doShadow && this.shadowMap != null) {
            this.shadowMap.resizeNearCascade(HybridConfig.SHADOW_RESOLUTION, true);
        }
        if (doCloud && this.volumetricManager != null) {
            this.volumetricManager.resizeClouds();
        }
        if (doRtFull || doRtPipe) {
            if (doRtFull && this.rtAccelerationManager != null) {
                this.rtAccelerationManager.init(Renderer.getFramesNum());
            }
            if (this.sharcRadianceCache != null) {
                this.sharcRadianceCache.rebuildPipelinesForRt();
            }
            if (this.rtSpecularManager != null) {
                this.rtSpecularManager.rebuildPipelinesForRt();
            }
            if (this.referencePathTracer != null) {
                this.referencePathTracer.rebuildPipelinesForRt();
            }
            if (this.shadowMap != null) {
                this.shadowMap.syncResourcesForRtMode();
            }
            if (this.directLightManager != null) {
                this.directLightManager.rebuildPipelinesForRt();
            }
            if (this.giManager != null) {
                this.giManager.rebuildPipelinesForRt();
            }
            if (this.volumetricManager != null) {
                this.volumetricManager.rebuildPipelinesForRt();
            }
            if (this.translucentPassManager != null) {
                this.translucentPassManager.rebuildPipelineForRt();
            }
            if (this.rainParticleManager != null) {
                this.rainParticleManager.rebuildPipelinesForRt();
            }
            if (doRtFull && this.rtAccelerationManager != null && this.rtAccelerationManager.isActive()) {
                Minecraft mcReinit = Minecraft.getInstance();
                if (mcReinit != null && mcReinit.levelRenderer != null) {
                    mcReinit.levelRenderer.allChanged();
                }
            }
            this.hasPrevFrame = false;
            this.frameWasFirst = true;
        }
    }

    private void updateRenderSizeUniform() {
        long rsPtr = HybridUniformBank.getRenderSize().ptr;
        MemoryUtil.memPutFloat(rsPtr, (float) this.renderWidth);
        MemoryUtil.memPutFloat(rsPtr + 4L, (float) this.renderHeight);
        HybridUniformBank.putVec4(HybridUniformBank.getHybridRenderSize4(),
                (float) this.renderWidth, (float) this.renderHeight, 0.0f, 0.0f);
    }

    private static float halton(int index, int base) {
        float result = 0.0f;
        float f = 1.0f;
        int i = index;
        while (i > 0) {
            f /= base;
            result += f * (i % base);
            i /= base;
        }
        return result;
    }

    public void cleanUp() {
        this.debugCompositePipeline = HybridResourceUtil.cleanUpPipeline(this.debugCompositePipeline);
        destroyWinAEvents();
        freeHandDepthTarget();
        if (this.forwardEntityPassManager != null) {
            this.forwardEntityPassManager.cleanUp();
            this.forwardEntityPassManager = null;
        }
        this.pendingPostProcessAndPresent = false;
        this.handPassOpen = false;
        this.handPassProfileActive = false;
        if (this.postProcessManager != null) {
            this.postProcessManager.cleanUp();
            this.postProcessManager = null;
        }
        if (this.upscalerManager != null) {
            this.upscalerManager.cleanUp();
            this.upscalerManager = null;
        }
        if (this.rainParticleManager != null) {
            this.rainParticleManager.cleanUp();
            this.rainParticleManager = null;
        }
        if (this.translucentPassManager != null) {
            this.translucentPassManager.cleanUp();
            this.translucentPassManager = null;
        }
        if (this.volumetricManager != null) {
            this.volumetricManager.cleanUp();
            this.volumetricManager = null;
        }
        if (this.atmosphereManager != null) {
            this.atmosphereManager.cleanUp();
            this.atmosphereManager = null;
        }
        if (this.weatherSimulationManager != null) {
            this.weatherSimulationManager.cleanUp();
            this.weatherSimulationManager = null;
        }
        if (this.stbnManager != null) {
            this.stbnManager.cleanUp();
            this.stbnManager = null;
        }
        if (this.svgfDenoiserManager != null) {
            this.svgfDenoiserManager.cleanUp();
            this.svgfDenoiserManager = null;
        }
        if (this.giManager != null) {
            this.giManager.cleanUp();
            this.giManager = null;
        }
        if (this.directLightManager != null) {
            this.directLightManager.cleanUp();
            this.directLightManager = null;
        }
        if (this.lightGridManager != null) {
            this.lightGridManager.cleanUp();
            this.lightGridManager = null;
        }
        if (this.dynamicEntityLightManager != null) {
            this.dynamicEntityLightManager.cleanUp();
            this.dynamicEntityLightManager = null;
        }
        if (this.rtSpecularManager != null) {
            this.rtSpecularManager.cleanUp();
            this.rtSpecularManager = null;
        }
        if (this.referencePathTracer != null) {
            this.referencePathTracer.cleanUp();
            this.referencePathTracer = null;
        }
        if (this.sharcRadianceCache != null) {
            this.sharcRadianceCache.cleanUp();
            this.sharcRadianceCache = null;
        }
        if (this.rtAccelerationManager != null) {
            this.rtAccelerationManager.cleanUp();
            this.rtAccelerationManager = null;
        }
        if (this.voxelWorldManager != null) {
            this.voxelWorldManager.cleanUp();
            this.voxelWorldManager = null;
        }
        if (this.shadowMap != null) {
            this.shadowMap.cleanUp();
            this.shadowMap = null;
        }
        if (this.mrtGbuffer != null) {
            this.mrtGbuffer.cleanUp();
            this.mrtGbuffer = null;
        }
        LabPbrAtlasLoader.cleanUpGpuResources();
        SharedDummyResources.cleanUp();
        HybridUniformBank.free();
        this.screenshotHelper.cleanUp();
        this.movingEntityTracker.reset();
        this.modelPartMotionTracker.reset();
        this.entityPartProxyCollector.reset();
        this.smoothBiomeTemp = 0.65f;
        this.smoothBiomeHum = 0.45f;
        this.smoothedColdBiomeWeight = 0.0f;
        this.hasSmoothBiome = false;
        if (instance == this) {
            instance = null;
        }
    }

    public MrtGbuffer getMrtGbuffer() {
        return this.mrtGbuffer;
    }

    public ShadowMap getShadowMap() {
        return this.shadowMap;
    }

    public int getRenderWidth() {
        return this.renderWidth;
    }

    public int getRenderHeight() {
        return this.renderHeight;
    }

    public int getDisplayWidth() {
        return this.displayWidth;
    }

    public int getDisplayHeight() {
        return this.displayHeight;
    }

    public static MappedBuffer getCurrUnjitteredVP() {
        return HybridUniformBank.getCurrUnjitteredVP();
    }

    public static MappedBuffer getPrevUnjitteredVP() {
        return HybridUniformBank.getPrevUnjitteredVP();
    }

    public static MappedBuffer getCameraDelta() {
        return HybridUniformBank.getCameraDelta();
    }

    public static MappedBuffer getRenderSize() {
        return HybridUniformBank.getRenderSize();
    }

    public static MappedBuffer getInvCurrUnjitteredVP() {
        return HybridUniformBank.getInvCurrUnjitteredVP();
    }

    public static MappedBuffer getInvCurrMVP() {
        return HybridUniformBank.getInvCurrMVP();
    }

    public static MappedBuffer getSunColorAndElev() {
        return HybridUniformBank.getSunColorAndElev();
    }

    public static MappedBuffer getVoxelCamOffset() {
        return HybridUniformBank.getVoxelCamOffset();
    }

    public static MappedBuffer getVoxelOriginMod() {
        return HybridUniformBank.getVoxelOriginMod();
    }

    public static MappedBuffer getLightGridCamOffset() {
        return HybridUniformBank.getLightGridCamOffset();
    }

    public static MappedBuffer getLightGridOriginInfo() {
        return HybridUniformBank.getLightGridOriginInfo();
    }

    public VoxelWorldManager getVoxelWorldManager() {
        return this.voxelWorldManager;
    }

    public LightGridManager getLightGridManager() {
        return this.lightGridManager;
    }

    public RtAccelerationManager getRtAccelerationManager() {
        return this.rtAccelerationManager;
    }

    public DynamicEntityLightManager getDynamicEntityLightManager() {
        return this.dynamicEntityLightManager;
    }

    public int getWorldFrameCounter() {
        return this.worldFrameCounter;
    }

    public UpscalerManager getUpscalerManager() {
        return this.upscalerManager;
    }

    public PostProcessManager getPostProcessManager() {
        return this.postProcessManager;
    }

    public ModelPartMotionTracker getModelPartMotionTracker() {
        return this.modelPartMotionTracker;
    }

    public EntityPartProxyCollector getEntityPartProxyCollector() {
        return this.entityPartProxyCollector;
    }

    public ForwardEntityPassManager getForwardEntityPassManager() {
        return this.forwardEntityPassManager;
    }

    private void createWinAEvents(int framesNum) {
        destroyWinAEvents();
        if (framesNum <= 0 || DeviceManager.vkDevice == null) {
            return;
        }
        long[] events = new long[framesNum];
        try (MemoryStack stack = stackPush()) {
            VkEventCreateInfo info = VkEventCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_EVENT_CREATE_INFO)
                    .flags(VK_EVENT_CREATE_DEVICE_ONLY_BIT_KHR);
            LongBuffer pEvent = stack.mallocLong(1);
            for (int i = 0; i < framesNum; i++) {
                int err = vkCreateEvent(DeviceManager.vkDevice, info, null, pEvent);
                events[i] = (err == VK_SUCCESS) ? pEvent.get(0) : VK_NULL_HANDLE;
            }
        }
        this.winAEvents = events;
    }

    private void destroyWinAEvents() {
        if (this.winAEvents == null) {
            return;
        }
        if (DeviceManager.vkDevice != null) {
            for (long ev : this.winAEvents) {
                if (ev != VK_NULL_HANDLE) {
                    vkDestroyEvent(DeviceManager.vkDevice, ev, null);
                }
            }
        }
        this.winAEvents = null;
    }

    private long getWinAEvent(int frameIndex) {
        if (this.winAEvents == null || frameIndex < 0 || frameIndex >= this.winAEvents.length) {
            return VK_NULL_HANDLE;
        }
        return this.winAEvents[frameIndex];
    }

    private static void emitComputeBarrier(MemoryStack stack, VkCommandBuffer cmd) {
        VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR);

        VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
        depInfo.sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR);
        depInfo.pMemoryBarriers(barrier);

        vkCmdPipelineBarrier2KHR(cmd, depInfo);
    }
}
