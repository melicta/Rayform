package net.vulkanmod.vulkan.hybrid;

import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import net.vulkanmod.Initializer;
import net.vulkanmod.config.Platform;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.queue.Queue;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.Set;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Manages Step 7 temporal upscaling (FSR 3.1 primary, DLSS 3 optional via NGX,
 * bilinear fallback when disabled/unavailable). Exposure, bloom, and AgX tonemap
 * presentation live in {@link PostProcessManager}.
 */
public class UpscalerManager {

    private static final int PARAMS_BYTES = 48; // HYBRID_UPSCALER_PARAMS_FIELDS (used by upscale_fallback.comp)
    /**
     * {@code HybridWorldRenderer} passes {@code (-currJitterX, -currJitterY)}, which already matches
     * BOTH FSR 3 and NVIDIA NGX DLSS ({@code InJitterOffsetX/Y}) under VulkanMod's inverted-Y
     * projection ({@code ndcJitterX = -2*jx/W, ndcJitterY = +2*jy/H}). Negating it doubles jitter
     * error and breaks DLSS sub-pixel AA on all presets ({@code C}, {@code E}, {@code K}), causing
     * stairstepped diagonal edges. Default {@code false}; pass
     * {@code -Dvulkanmod.hybrid.dlssInvertJitter=true} as an opt-in A/B override.
     */
    private static final boolean DLSS_INVERT_JITTER = parseBooleanProperty("vulkanmod.hybrid.dlssInvertJitter", false);

    private int renderWidth;
    private int renderHeight;
    private int displayWidth;
    private int displayHeight;

    private VulkanImage depthR32f;
    private VulkanImage reactiveMask;
    private VulkanImage transparencyCompMask;
    private VulkanImage upscaledHdr;

    private PerFrameParamBuffer paramsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private ComputePipeline fallbackPipeline;
    private StorageBufferDescriptor fParamsDesc;
    private ImageDescriptor fInHdrDesc;
    private ImageDescriptor fOutHdrDesc;

    private ComputePipeline extractReactivePipeline;
    private ImageDescriptor erInHdrDesc;
    private ImageDescriptor erOutReactiveDesc;
    private ImageDescriptor erNormalDesc;
    private ImageDescriptor erPrevNormalDesc;
    private ImageDescriptor erMotionDesc;
    private ImageDescriptor erOutTransCompDesc;

    private long nativeHandle = 0L;
    private int activeMode = NativeUpscaler.MODE_NONE;
    private String activeInfo = "BilinearFallback";
    private boolean lastUpscaleUsedDlss = false;
    private boolean forceReset = true;
    private boolean prevFrameHadEntities = true;
    private long lastFrameNs = 0L;

    public void init(int renderWidth, int renderHeight, int displayWidth, int displayHeight, int framesNum) {
        this.renderWidth = Math.max(1, renderWidth);
        this.renderHeight = Math.max(1, renderHeight);
        this.displayWidth = Math.max(1, displayWidth);
        this.displayHeight = Math.max(1, displayHeight);

        initNativeContext();
        createTargets();
        this.paramsBuffers = new PerFrameParamBuffer("Hybrid UpscalerParams", PARAMS_BYTES, framesNum);
        createPipelines();
    }

    private void createTargets() {
        boolean needFsrInputs = (this.activeMode == NativeUpscaler.MODE_FSR3);
        int fsrInputW = needFsrInputs ? this.renderWidth : 1;
        int fsrInputH = needFsrInputs ? this.renderHeight : 1;
        this.depthR32f = HybridResourceUtil.createComputeTarget2D(
                "Hybrid UpscalerDepthR32f", fsrInputW, fsrInputH, VK_FORMAT_R32_SFLOAT, false, true);

        boolean needReactiveMask = (this.activeMode == NativeUpscaler.MODE_FSR3 || this.activeMode == NativeUpscaler.MODE_DLSS);
        int reactiveW = needReactiveMask ? this.renderWidth : 1;
        int reactiveH = needReactiveMask ? this.renderHeight : 1;
        this.reactiveMask = VulkanImage.builder(reactiveW, reactiveH)
                .setName("Hybrid UpscalerReactiveMask")
                .setFormat(VK_FORMAT_R8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.transparencyCompMask = VulkanImage.builder(fsrInputW, fsrInputH)
                .setName("Hybrid UpscalerTransparencyCompMask")
                .setFormat(VK_FORMAT_R8_UNORM)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();

        this.upscaledHdr = VulkanImage.builder(this.displayWidth, this.displayHeight)
                .setName("Hybrid UpscaledHdr")
                .setFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK_IMAGE_USAGE_STORAGE_BIT
                        | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();

        this.forceReset = true;
        this.prevFrameHadEntities = true;
    }

    public void requestReset() {
        this.forceReset = true;
        this.prevFrameHadEntities = true;
    }

    private void createPipelines() {
        this.fParamsDesc = new StorageBufferDescriptor(0, "UpscaleParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.fInHdrDesc = new ImageDescriptor(1, "sampler2D", "inHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.fOutHdrDesc = new ImageDescriptor(2, "image2D", "outUpscaledHdr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        this.fallbackPipeline = ComputePipeline.builder("upscale_fallback")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/upscale_fallback.comp")
                .addStorageBuffer(this.fParamsDesc)
                .addImageDescriptor(this.fInHdrDesc)
                .addImageDescriptor(this.fOutHdrDesc)
                .build();

        this.erInHdrDesc = new ImageDescriptor(0, "sampler2D", "inHdrColor", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erOutReactiveDesc = new ImageDescriptor(1, "image2D", "outReactiveMask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.erNormalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erPrevNormalDesc = new ImageDescriptor(3, "sampler2D", "prevNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erMotionDesc = new ImageDescriptor(4, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.erOutTransCompDesc = new ImageDescriptor(5, "image2D", "outTransCompMask", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.extractReactivePipeline = ComputePipeline.builder("extract_reactive")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/extract_reactive.comp")
                .setPushConstantSize(16)
                .addImageDescriptor(this.erInHdrDesc)
                .addImageDescriptor(this.erOutReactiveDesc)
                .addImageDescriptor(this.erNormalDesc)
                .addImageDescriptor(this.erPrevNormalDesc)
                .addImageDescriptor(this.erMotionDesc)
                .addImageDescriptor(this.erOutTransCompDesc)
                .build();
    }

    private void initNativeContext() {
        destroyNativeContext();
        this.lastUpscaleUsedDlss = false;
        if (HybridConfig.UPSCALER_MODE == HybridConfig.UpscalerMode.NONE || !NativeUpscaler.isLoaded()) {
            this.activeMode = NativeUpscaler.MODE_NONE;
            this.activeInfo = "BilinearFallback";
            Initializer.LOGGER.info("[UpscalerManager] Active upscaler = {}", this.activeInfo);
            return;
        }

        int requested = HybridConfig.UPSCALER_MODE == HybridConfig.UpscalerMode.DLSS
                ? NativeUpscaler.MODE_DLSS
                : NativeUpscaler.MODE_FSR3;
        int queueFamily = Queue.getQueueFamilies().graphicsFamily;
        long queueHandle = DeviceManager.getGraphicsQueue().vkQueue().address();
        String dlssPluginPath = requested == NativeUpscaler.MODE_DLSS
                ? NativeUpscaler.resolveDlssPluginPath()
                : "";
        if (requested == NativeUpscaler.MODE_DLSS && dlssPluginPath.isEmpty()) {
            String pluginName = NativeUpscaler.getExpectedDlssPluginFileName();
            String runtimeHint = Platform.isWindows() ? " and nvngx_dlss.dll" : "";
            Path dlssDir = FabricLoader.getInstance()
                    .getGameDir()
                    .resolve("config")
                    .resolve("vulkanmod")
                    .resolve("dlss")
                    .toAbsolutePath()
                    .normalize();
            Initializer.LOGGER.warn(
                    "[UpscalerManager] DLSS requested, but {} was not found. Place {}{} into {} (or config/vulkanmod/, mods/, natives/), or set -Dvulkanmod.hybrid.dlssPluginPath.",
                    pluginName, pluginName, runtimeHint, dlssDir);
        }
        String dlssLibDir = requested == NativeUpscaler.MODE_DLSS
                ? NativeUpscaler.resolveDlssLibDir(dlssPluginPath)
                : "";
        String appDir = (requested == NativeUpscaler.MODE_DLSS && !dlssPluginPath.isEmpty())
                ? prepareNgxCacheDir()
                : "";

        this.nativeHandle = NativeUpscaler.createContext(
                requested,
                Vulkan.getVkInstance(),
                DeviceManager.physicalDevice,
                DeviceManager.vkDevice,
                queueFamily,
                queueHandle,
                this.renderWidth,
                this.renderHeight,
                this.displayWidth,
                this.displayHeight,
                appDir,
                dlssLibDir,
                HybridConfig.DLSS_PRESET,
                dlssPluginPath,
                HybridConfig.NGX_DEBUG_LOGGING
        );
        if (this.nativeHandle != 0L) {
            this.activeMode = NativeUpscaler.getActiveMode(this.nativeHandle);
            String rawInfo = NativeUpscaler.getActiveInfo(this.nativeHandle);
            if (this.activeMode == NativeUpscaler.MODE_FSR3) {
                String label = rawInfo.startsWith("FSR") ? rawInfo : ("FSR " + rawInfo);
                this.activeInfo = (requested == NativeUpscaler.MODE_DLSS)
                        ? (label + " (DLSS fallback)")
                        : label;
                if (requested == NativeUpscaler.MODE_DLSS && !dlssPluginPath.isEmpty()) {
                    String runtimeName = Platform.isWindows() ? "nvngx_dlss.dll" : "libnvidia-ngx-dlss.so.*";
                    Initializer.LOGGER.warn(
                            "[UpscalerManager] DLSS init fell back to FSR 3 (plugin={}, libDir={}). Make sure {} is placed in {} (or set -Dvulkanmod.hybrid.dlssLibDir / VULKANMOD_DLSS_LIB_DIR); check stderr for [DLSS] details.",
                            dlssPluginPath, dlssLibDir, runtimeName, dlssLibDir);
                }
            } else {
                this.activeInfo = rawInfo;
            }
        } else {
            this.activeMode = NativeUpscaler.MODE_NONE;
            this.activeInfo = "BilinearFallback";
        }
        if (this.activeMode == NativeUpscaler.MODE_DLSS) {
            Initializer.LOGGER.info("[UpscalerManager] Active upscaler = {} ({}x{} -> {}x{}, dlssInvertJitter={})",
                    this.activeInfo, this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight,
                    DLSS_INVERT_JITTER);
        } else {
            Initializer.LOGGER.info("[UpscalerManager] Active upscaler = {} ({}x{} -> {}x{})",
                    this.activeInfo, this.renderWidth, this.renderHeight, this.displayWidth, this.displayHeight);
        }
        this.forceReset = true;
        this.prevFrameHadEntities = true;
    }

    private static String prepareNgxCacheDir() {
        Path cacheDir = FabricLoader.getInstance()
                .getGameDir()
                .resolve("cache/vulkanmod/ngx")
                .toAbsolutePath();
        Set<PosixFilePermission> perms = PosixFilePermissions.fromString("rwx------");
        try {
            try {
                Files.createDirectories(cacheDir, PosixFilePermissions.asFileAttribute(perms));
            } catch (UnsupportedOperationException e) {
                Files.createDirectories(cacheDir);
            }
            try {
                Files.setPosixFilePermissions(cacheDir, perms);
            } catch (UnsupportedOperationException | IOException ignored) {
            }
            return cacheDir.toString();
        } catch (IOException e) {
            Initializer.LOGGER.warn("[UpscalerManager] Failed to create NGX cache dir {}: {}", cacheDir, e.getMessage());
            return "";
        }
    }

    private void destroyNativeContext() {
        if (this.nativeHandle != 0L) {
            NativeUpscaler.destroyContext(this.nativeHandle);
            this.nativeHandle = 0L;
        }
    }

    public void reinitBackend() {
        reinitBackend(false);
    }

    public void reinitBackend(boolean alreadyIdle) {
        if (!alreadyIdle) {
            Vulkan.waitIdle();
        }
        freeTargets();
        initNativeContext();
        createTargets();
        this.forceReset = true;
    }

    public void resize(int newRenderW, int newRenderH, int newDisplayW, int newDisplayH) {
        resize(newRenderW, newRenderH, newDisplayW, newDisplayH, false);
    }

    public void resize(int newRenderW, int newRenderH, int newDisplayW, int newDisplayH, boolean alreadyIdle) {
        int rw = Math.max(1, newRenderW);
        int rh = Math.max(1, newRenderH);
        int dw = Math.max(1, newDisplayW);
        int dh = Math.max(1, newDisplayH);
        if (rw == this.renderWidth && rh == this.renderHeight
                && dw == this.displayWidth && dh == this.displayHeight) {
            return;
        }
        if (!alreadyIdle) {
            Vulkan.waitIdle();
        }
        freeTargets();

        this.renderWidth = rw;
        this.renderHeight = rh;
        this.displayWidth = dw;
        this.displayHeight = dh;

        if (this.nativeHandle != 0L && NativeUpscaler.resizeContext(this.nativeHandle, rw, rh, dw, dh)) {
            this.forceReset = true;
        } else {
            destroyNativeContext();
            initNativeContext();
        }
        createTargets();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.paramsBuffers != null) {
            this.paramsBuffers.recreateForFrames(newFramesNum);
        } else {
            this.paramsBuffers = new PerFrameParamBuffer("Hybrid UpscalerParams", PARAMS_BYTES, newFramesNum);
        }
    }

    public void upscale(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            float jitterX,
            float jitterY,
            float jitterDeltaX,
            float jitterDeltaY,
            float fovVerticalRad,
            boolean cameraCut
    ) {
        upscale(cmd, frameIndex, gbuffer, hdrColor, jitterX, jitterY,
                jitterDeltaX, jitterDeltaY, fovVerticalRad, cameraCut, 0.0f);
    }

    public void upscale(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            float jitterX,
            float jitterY,
            float jitterDeltaX,
            float jitterDeltaY,
            float fovVerticalRad,
            boolean cameraCut,
            float camMotionSpeed
    ) {
        StorageBuffer paramsBuf = this.paramsBuffers != null ? this.paramsBuffers.get(frameIndex) : null;
        if (paramsBuf == null || hdrColor == null) {
            return;
        }

        long nowNs = System.nanoTime();
        float frameTimeMs = this.lastFrameNs != 0L
                ? Math.clamp((nowNs - this.lastFrameNs) / 1_000_000.0f, 1.0f, 100.0f)
                : 16.67f;
        this.lastFrameNs = nowNs;

        boolean reset = this.forceReset || cameraCut;
        this.forceReset = false;

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.UPSCALER);
        Renderer.pushDebugSection("Hybrid_Upscaler");
        boolean upscaledByNative = false;
        boolean nativeAttempted = false;
        try (MemoryStack stack = stackPush()) {
            if (this.nativeHandle != 0L) {
                boolean isDlss = (this.activeMode == NativeUpscaler.MODE_DLSS);
                // Note: dlss_backend.cpp passes rw=false for color/depth/motion and rw=true for output.
                // NGX/DLSS expects GENERAL layout on active inputs on current Linux drivers; we keep
                // GENERAL here for VVL/driver compatibility and unconditionally restore
                // SHADER_READ_ONLY_OPTIMAL in the finally block below even if dispatch returns false or throws.
                // (FSR 3 always uses SHADER_READ_ONLY_OPTIMAL / PIXEL_COMPUTE_READ for inputs.)
                int inputLayout = isDlss
                        ? VK_IMAGE_LAYOUT_GENERAL
                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                boolean depthTransitioned = false;
                boolean hdrTransitioned = false;
                boolean motionTransitioned = false;
                boolean reactiveTransitioned = false;
                boolean upscaledTransitioned = false;
                boolean threw = true;
                try {
                    long reactiveImg = 0L;
                    long reactiveView = 0L;
                    int reactiveFmt = VK_FORMAT_UNDEFINED;
                    boolean extractedReactive = false;
                    long transCompImg = 0L;
                    long transCompView = 0L;
                    int transCompFmt = VK_FORMAT_UNDEFINED;
                    boolean extractedTransComp = false;
                    HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
                    boolean currHasEntities = hasPotentialEntitiesInFrame(hybrid);
                    boolean hasEntitiesInFrameOrPrev = currHasEntities || this.prevFrameHadEntities;
                    this.prevFrameHadEntities = currHasEntities;
                    if (this.reactiveMask != null && this.transparencyCompMask != null && this.extractReactivePipeline != null
                            && this.reactiveMask.width == this.renderWidth && this.reactiveMask.height == this.renderHeight) {
                        // Batched barrier 1: pre-extract-reactive (up to 4 reads + reactiveMask & transparencyCompMask discard-writes).
                        VkImageMemoryBarrier2KHR.Buffer preExtract = VkImageMemoryBarrier2KHR.calloc(6, stack);
                        int preExtractCount = 0;
                        preExtractCount = appendEnsureComputeRead(preExtract, preExtractCount, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        preExtractCount = appendEnsureComputeRead(preExtract, preExtractCount, gbuffer.getMotion(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        preExtractCount = appendEnsureComputeRead(preExtract, preExtractCount, gbuffer.getNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        preExtractCount = appendEnsureComputeRead(preExtract, preExtractCount, gbuffer.getPrevNormalMat(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        preExtractCount = appendDiscardWriteGeneral(
                                preExtract, preExtractCount, this.reactiveMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                        );
                        preExtractCount = appendDiscardWriteGeneral(
                                preExtract, preExtractCount, this.transparencyCompMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                        );
                        VulkanImage.flushImageBarriers(stack, cmd, preExtract, preExtractCount);

                        this.erInHdrDesc.setImage(hdrColor);
                        this.erOutReactiveDesc.setImage(this.reactiveMask);
                        this.erNormalDesc.setImage(gbuffer.getNormalMat());
                        this.erPrevNormalDesc.setImage(gbuffer.getPrevNormalMat());
                        this.erMotionDesc.setImage(gbuffer.getMotion());
                        this.erOutTransCompDesc.setImage(this.transparencyCompMask);
                        int rx = HybridResourceUtil.divUp(this.renderWidth, 8);
                        int ry = HybridResourceUtil.divUp(this.renderHeight, 8);
                        float safeCamMotion = (!reset && Float.isFinite(camMotionSpeed) && camMotionSpeed > 0.0f)
                                ? camMotionSpeed
                                : 0.0f;
                        // T5-U1: z = 0 (reset), 1 (prev history, no entities), 2 (prev history, entities present).
                        float histFlag = reset ? 0.0f : (hasEntitiesInFrameOrPrev ? 2.0f : 1.0f);
                        this.extractReactivePipeline.bind(cmd, frameIndex);
                        this.extractReactivePipeline.pushConstantsFloat4(
                                cmd,
                                reset ? 0.0f : jitterDeltaX,
                                reset ? 0.0f : jitterDeltaY,
                                histFlag,
                                safeCamMotion
                        );
                        this.extractReactivePipeline.dispatch(cmd, rx, ry, 1);

                        extractedReactive = true;
                        reactiveImg = this.reactiveMask.getId();
                        reactiveView = this.reactiveMask.getImageView();
                        reactiveFmt = this.reactiveMask.format;
                        if (!isDlss && this.transparencyCompMask.width == this.renderWidth
                                && this.transparencyCompMask.height == this.renderHeight) {
                            extractedTransComp = true;
                            transCompImg = this.transparencyCompMask.getId();
                            transCompView = this.transparencyCompMask.getImageView();
                            transCompFmt = this.transparencyCompMask.format;
                        }
                    }

                    // Batched barrier 2: pre-native-upscale (reactiveMask + transparencyCompMask + depth + hdrColor + motion + upscaledHdr).
                    VkImageMemoryBarrier2KHR.Buffer preNative = VkImageMemoryBarrier2KHR.calloc(6, stack);
                    int preNativeCount = 0;
                    if (extractedReactive) {
                        long reactiveDstStage = isDlss
                                ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                        long reactiveDstAccess = isDlss
                                ? (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_READ_BIT_KHR)
                                : VK_ACCESS_2_SHADER_READ_BIT_KHR;
                        preNativeCount = VulkanImage.appendTransition(
                                preNative, preNativeCount, this.reactiveMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                inputLayout,
                                reactiveDstStage,
                                reactiveDstAccess
                        );
                        reactiveTransitioned = isDlss;
                    }
                    if (extractedTransComp) {
                        preNativeCount = VulkanImage.appendTransition(
                                preNative, preNativeCount, this.transparencyCompMask,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                                VK_ACCESS_2_SHADER_READ_BIT_KHR
                        );
                    }

                    VulkanImage depthInput = gbuffer.getDepth();
                    if (!isDlss && this.depthR32f != null && this.depthR32f.width == this.renderWidth && this.depthR32f.height == this.renderHeight) {
                        // depthR32f was already written and transitioned to SHADER_READ_ONLY_OPTIMAL by volumetric_composite.comp
                        preNativeCount = appendEnsureComputeRead(preNative, preNativeCount, this.depthR32f, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                        depthInput = this.depthR32f;
                    } else {
                        preNativeCount = appendEnsureComputeRead(preNative, preNativeCount, gbuffer.getDepth(), inputLayout);
                        depthTransitioned = isDlss;
                    }

                    preNativeCount = appendEnsureComputeRead(preNative, preNativeCount, hdrColor, inputLayout);
                    hdrTransitioned = isDlss;
                    preNativeCount = appendEnsureComputeRead(preNative, preNativeCount, gbuffer.getMotion(), inputLayout);
                    motionTransitioned = isDlss;

                    long outDstStage = isDlss
                            ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                    long outDstAccess = isDlss
                            ? (VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR
                               | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_READ_BIT_KHR)
                            : (VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR);
                    // T5-U2: upscaledHdr is overwritten in full by DLSS/FSR3; discard prior-frame contents via UNDEFINED.
                    preNativeCount = appendDiscardWriteGeneral(
                            preNative, preNativeCount, this.upscaledHdr, outDstStage, outDstAccess);
                    upscaledTransitioned = true;
                    VulkanImage.flushImageBarriers(stack, cmd, preNative, preNativeCount);
                    nativeAttempted = true;

                    float preExposure;
                    if (reset) {
                        preExposure = resolveInitialExposure();
                    } else {
                        PostProcessManager postProcessManager = hybrid != null ? hybrid.getPostProcessManager() : null;
                        preExposure = (postProcessManager != null)
                                ? Math.max(0.04f, postProcessManager.getLastAdaptedExposure())
                                : 1.0f;
                    }
                    if (!Float.isFinite(preExposure)) {
                        preExposure = 1.0f;
                    }
                    // DLSS deprecated built-in sharpening; pass 0.0f to NGX and honor HybridConfig.SHARPNESS
                    // via zero-cost 5-tap AMD FidelityFX CAS in tonemap_present.fsh (FSR 3 uses built-in RCAS).
                    float sharpness = isDlss ? 0.0f : HybridConfig.SHARPNESS;
                    float dispatchJitterX = (isDlss && DLSS_INVERT_JITTER)
                            ? (jitterX == 0.0f ? 0.0f : -jitterX)
                            : jitterX;
                    float dispatchJitterY = (isDlss && DLSS_INVERT_JITTER)
                            ? (jitterY == 0.0f ? 0.0f : -jitterY)
                            : jitterY;

                    upscaledByNative = NativeUpscaler.dispatch(
                            this.nativeHandle,
                            cmd.address(),
                            hdrColor.getId(), hdrColor.getImageView(), hdrColor.format,
                            depthInput.getId(), depthInput.getImageView(), depthInput.format,
                            gbuffer.getMotion().getId(), gbuffer.getMotion().getImageView(), gbuffer.getMotion().format,
                            this.upscaledHdr.getId(), this.upscaledHdr.getImageView(), this.upscaledHdr.format,
                            this.renderWidth, this.renderHeight,
                            this.displayWidth, this.displayHeight,
                            dispatchJitterX, dispatchJitterY,
                            -(float) this.renderWidth, -(float) this.renderHeight,
                            sharpness,
                            frameTimeMs,
                            preExposure,
                            0.05f,
                            Float.MAX_VALUE,
                            fovVerticalRad,
                            reset,
                            reactiveImg, reactiveView, reactiveFmt,
                            transCompImg, transCompView, transCompFmt
                    );
                    threw = false;
                } finally {
                    // Native SDKs leave upscaledHdr in GENERAL; DLSS inputs must also be restored unconditionally.
                    if (upscaledTransitioned) {
                        this.upscaledHdr.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                    }
                    long nativeSrcStage = isDlss
                            ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
                    long nativeSrcAccess = isDlss
                            ? (VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                            : VK_ACCESS_2_SHADER_WRITE_BIT_KHR;

                    // Batched barrier 3: post-native-upscale restore of needed DLSS inputs + upscaledHdr -> SHADER_READ_ONLY_OPTIMAL.
                    // T5-U2:
                    //  - reactiveMask is never read after DLSS (next frame preExtract overwrites it from UNDEFINED).
                    //  - gMotion is never read after DLSS in LIT mode (next frame MrtGbuffer clears it from UNDEFINED).
                    //  - DLSS binds color/depth/motion read-only (rw=false), so their restore uses srcAccess=0 (execution dep only).
                    VkImageMemoryBarrier2KHR.Buffer postNative = VkImageMemoryBarrier2KHR.calloc(4, stack);
                    int postCount = 0;
                    if (isDlss) {
                        if (reactiveTransitioned && this.reactiveMask != null) {
                            this.reactiveMask.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                        }
                        if (hdrTransitioned) {
                            hdrColor.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            postCount = appendRestoreFromNativeToShaderRead(
                                    postNative, postCount, hdrColor, nativeSrcStage, 0L);
                        }
                        if (depthTransitioned) {
                            gbuffer.getDepth().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            postCount = appendRestoreFromNativeToShaderRead(
                                    postNative, postCount, gbuffer.getDepth(), nativeSrcStage, 0L);
                        }
                        if (motionTransitioned) {
                            gbuffer.getMotion().setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
                            if (HybridConfig.DEBUG_VIEW != HybridConfig.DebugView.LIT) {
                                postCount = appendRestoreFromNativeToShaderRead(
                                        postNative, postCount, gbuffer.getMotion(), nativeSrcStage, 0L);
                            }
                        }
                    }
                    if (!threw && upscaledByNative && upscaledTransitioned) {
                        postCount = appendRestoreFromNativeToShaderRead(
                                postNative, postCount, this.upscaledHdr, nativeSrcStage, nativeSrcAccess);
                    }
                    VulkanImage.flushImageBarriers(stack, cmd, postNative, postCount);
                }
            }

            if (!upscaledByNative) {
                writeUpscaleParams(paramsBuf);
                VkImageMemoryBarrier2KHR.Buffer preFallback = VkImageMemoryBarrier2KHR.calloc(2, stack);
                int preFbCount = 0;
                preFbCount = appendEnsureComputeRead(preFallback, preFbCount, hdrColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (nativeAttempted && this.upscaledHdr.getCurrentLayout() == VK_IMAGE_LAYOUT_GENERAL) {
                    // PA-15: native dispatch failed after possibly recording partial writes into
                    // upscaledHdr (GENERAL). Order ANY prior write before upscale_fallback.comp's
                    // imageStore with a conservative GENERAL -> GENERAL barrier.
                    preFbCount = VulkanImage.appendTransition(
                            preFallback, preFbCount, this.upscaledHdr,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                            VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                            VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                    );
                } else {
                    preFbCount = appendDiscardWriteGeneral(
                            preFallback, preFbCount, this.upscaledHdr,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                    );
                }
                VulkanImage.flushImageBarriers(stack, cmd, preFallback, preFbCount);

                this.fParamsDesc.setBuffer(paramsBuf);
                this.fInHdrDesc.setImage(hdrColor);
                this.fOutHdrDesc.setImage(this.upscaledHdr);
                int gx = HybridResourceUtil.divUp(this.displayWidth, 8);
                int gy = HybridResourceUtil.divUp(this.displayHeight, 8);
                this.fallbackPipeline.dispatch(cmd, frameIndex, gx, gy, 1);

                VkImageMemoryBarrier2KHR.Buffer postFallback = VkImageMemoryBarrier2KHR.calloc(1, stack);
                int postFbCount = VulkanImage.appendTransition(
                        postFallback, 0, this.upscaledHdr,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                        VK_ACCESS_2_SHADER_READ_BIT_KHR
                );
                VulkanImage.flushImageBarriers(stack, cmd, postFallback, postFbCount);
            }
        } finally {
            this.lastUpscaleUsedDlss = upscaledByNative && (this.activeMode == NativeUpscaler.MODE_DLSS);
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.UPSCALER);
        }
    }

    private void writeUpscaleParams(StorageBuffer paramsBuf) {
        float sharpness = Float.isFinite(HybridConfig.SHARPNESS)
                ? Math.clamp(HybridConfig.SHARPNESS, 0.0f, 1.0f)
                : 0.0f;
        this.paramWriter.reset(paramsBuf)
                .putIVec4(this.displayWidth, this.displayHeight, this.renderWidth, this.renderHeight)
                .putVec4(sharpness, 0.0f, 0.0f, 0.0f)
                .putIVec4(0, 0, 0, 0)
                .finish(PARAMS_BYTES);
    }

    private static int appendRestoreFromNativeToShaderRead(
            VkImageMemoryBarrier2.Buffer barriers,
            int count,
            VulkanImage img,
            long nativeSrcStage,
            long nativeSrcAccess
    ) {
        if (img.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return count;
        }
        // Restored DLSS inputs (incl. gDepth) are sampled later by rain_streak.vsh -> include VERTEX.
        return VulkanImage.appendTransition(
                barriers, count, img,
                nativeSrcStage, nativeSrcAccess,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
    }

    private static int appendEnsureComputeRead(
            VkImageMemoryBarrier2.Buffer barriers,
            int count,
            VulkanImage img,
            int targetLayout
    ) {
        if (img.getCurrentLayout() == targetLayout) {
            return count;
        }
        boolean shaderRead = targetLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        long dstStage = shaderRead
                ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR)
                : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR);
        long dstAccess = shaderRead
                ? VK_ACCESS_2_SHADER_READ_BIT_KHR
                : (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_READ_BIT_KHR);
        return VulkanImage.appendTransition(barriers, count, img, targetLayout, dstStage, dstAccess);
    }

    private static float resolveInitialExposure() {
        Minecraft mc = Minecraft.getInstance();
        int dimMode = (mc != null && mc.level != null)
                ? EnvironmentState.getDimensionMode(mc.level)
                : EnvironmentState.DIM_OVERWORLD;
        return switch (dimMode) {
            case EnvironmentState.DIM_NETHER -> 1.15f;
            case EnvironmentState.DIM_END -> 1.25f;
            default -> 1.0f;
        };
    }

    private static boolean hasPotentialEntitiesInFrame(HybridWorldRenderer hybrid) {
        if (hybrid == null) {
            return true;
        }
        ModelPartMotionTracker mpm = hybrid.getModelPartMotionTracker();
        EntityPartProxyCollector epc = hybrid.getEntityPartProxyCollector();
        boolean noTrackedPartsOrObbs = mpm != null && mpm.getUsedSlots() == 0
                && epc != null && epc.getObbCount() == 0;
        if (!noTrackedPartsOrObbs) {
            return true;
        }
        Minecraft mc = Minecraft.getInstance();
        boolean noWorldEntities = mc != null && mc.level != null && mc.options != null
                && mc.options.getCameraType().isFirstPerson()
                && mc.player != null && mc.getCameraEntity() == mc.player
                && mc.level.getEntityCount() <= 1;
        return !noWorldEntities;
    }

    private static int appendDiscardWriteGeneral(
            VkImageMemoryBarrier2.Buffer barriers,
            int count,
            VulkanImage img,
            long dstStage,
            long dstAccess
    ) {
        int cur = img.getCurrentLayout();
        long srcStage = (cur == VK_IMAGE_LAYOUT_UNDEFINED)
                ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR
                : VulkanImage.srcStageForLayout(cur);
        // Full-image overwrite: discard stale contents via oldLayout=UNDEFINED. Use canonical srcAccess
        // (0 for read-only/UNDEFINED; SHADER_WRITE|TRANSFER_WRITE for GENERAL so unwritten/unread targets
        // like 1x1 transparencyCompMask in DLSS mode never trigger a Sync2 WAW hazard).
        long srcAccess = VulkanImage.srcAccessForLayout(cur);
        VulkanImage.fillBarrier2(
                barriers.get(count), img,
                srcStage, srcAccess,
                dstStage, dstAccess,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL
        );
        img.setCurrentLayout(VK_IMAGE_LAYOUT_GENERAL);
        return count + 1;
    }

    public VulkanImage getDepthR32f() {
        return this.depthR32f;
    }

    public VulkanImage getUpscaledHdr() {
        return this.upscaledHdr;
    }

    public String getActiveInfo() {
        return this.activeInfo;
    }

    public boolean isDlssActive() {
        return this.activeMode == NativeUpscaler.MODE_DLSS;
    }

    public boolean wasLastUpscaleDlss() {
        return this.lastUpscaleUsedDlss;
    }

    private static boolean parseBooleanProperty(String key, boolean defaultValue) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) {
            return defaultValue;
        }
        String trimmed = raw.trim();
        if ("true".equalsIgnoreCase(trimmed) || "1".equals(trimmed) || "yes".equalsIgnoreCase(trimmed)) {
            return true;
        }
        if ("false".equalsIgnoreCase(trimmed) || "0".equals(trimmed) || "no".equalsIgnoreCase(trimmed)) {
            return false;
        }
        return defaultValue;
    }

    private void freeTargets() {
        this.depthR32f = HybridResourceUtil.freeImage(this.depthR32f);
        this.reactiveMask = HybridResourceUtil.freeImage(this.reactiveMask);
        this.transparencyCompMask = HybridResourceUtil.freeImage(this.transparencyCompMask);
        this.upscaledHdr = HybridResourceUtil.freeImage(this.upscaledHdr);
    }

    public void cleanUp() {
        destroyNativeContext();
        this.lastUpscaleUsedDlss = false;
        this.fallbackPipeline = HybridResourceUtil.cleanUpPipeline(this.fallbackPipeline);
        this.extractReactivePipeline = HybridResourceUtil.cleanUpPipeline(this.extractReactivePipeline);
        freeTargets();
        if (this.paramsBuffers != null) {
            this.paramsBuffers.free();
            this.paramsBuffers = null;
        }
    }
}
