package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.Minecraft;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.ColorUtil;
import net.vulkanmod.vulkan.util.VUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Handles automated single, dual, and burst swapchain screenshot readback, optional linear HDR
 * Portable FloatMap (PFM) dumps ({@code RGBA16F}/{@code RGBA32F}), and optional auto-quit for
 * hybrid path-tracer verification runs.
 */
public final class HybridScreenshotHelper {

    private static final String AUTO_HDR_DUMP_PATH = System.getProperty("vulkanmod.hybrid.autoHdrDump", "").trim();
    private static final int AUTO_HDR_DUMP_FRAMES = Math.max(
            1,
            Integer.getInteger("vulkanmod.hybrid.autoHdrDumpFrames", HybridConfig.AUTO_SCREENSHOT_FRAMES)
    );

    private static final int TEMPORAL_SEQ_TOTAL_SHOTS = 5;
    private static final int TEMPORAL_SEQ_FRAME_STRIDE = 8;

    private boolean screenshotCaptured = false;
    private boolean screenshot2Captured = false;
    private int shot1CapturedFrame = -1;
    private int temporalSeqTaken = 0;
    private int temporalSeqLastFrame = -1;
    private StorageBuffer screenshotStagingBuffer;
    private int screenshotWidth;
    private int screenshotHeight;
    private int screenshotFormat = VK_FORMAT_UNDEFINED;
    private String pendingScreenshotPath;
    private boolean pendingQuitAfterScreenshot = false;
    private boolean pendingMidFlightShot = false;

    private static boolean isTemporalStabilityBenchScene() {
        if (!HybridBenchmarkHelper.isBenchSceneActive()
                || HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0
                || !HybridConfig.AUTO_SCREENSHOT_2.isBlank()) {
            return false;
        }
        String sc = HybridConfig.BENCH_SCENE == null ? "" : HybridConfig.BENCH_SCENE.trim().toLowerCase(Locale.ROOT);
        return sc.equals("diag_single_emitter")
                || sc.equals("diag_multibounce_corridor")
                || sc.equals("diag_dynamic_light_step")
                || sc.equals("diag_camera_pan_disocclusion")
                || sc.equals("gp_deep_cave")
                || sc.equals("gp_village_night")
                || sc.equals("shifted_panel")
                || sc.equals("hall");
    }

    private static String appendTemporalSuffix(String basePath, int shotIdx) {
        if (shotIdx <= 0 || basePath == null || basePath.isBlank()) {
            return basePath;
        }
        int dot = basePath.lastIndexOf('.');
        int lastSep = Math.max(basePath.lastIndexOf('/'), basePath.lastIndexOf('\\'));
        if (dot > 0 && dot > lastSep) {
            return basePath.substring(0, dot) + "_t" + shotIdx + basePath.substring(dot);
        }
        return basePath + "_t" + shotIdx;
    }

    private int burstCapturedCount = 0;
    private int burstPendingIndex = -1;
    private StorageBuffer[] burstStagingBuffers;
    private int[] burstWidths;
    private int[] burstHeights;
    private int[] burstFormats;

    private boolean hdrDumpCaptured = false;
    private StorageBuffer hdrDumpStagingBuffer;
    private int hdrDumpWidth;
    private int hdrDumpHeight;
    private int hdrDumpFormat = VK_FORMAT_UNDEFINED;
    private String pendingHdrDumpPath;
    private String queuedManualHdrDumpPath;

    private long checkedTransferSrcSwapChainId = VK_NULL_HANDLE;
    private boolean swapChainSupportsTransferSrc = false;
    private boolean loggedUnsupportedTransferSrc = false;

    private boolean supportsTransferSrc(SwapChain swapChain) {
        if (swapChain == null || !swapChain.hasImages()) {
            return false;
        }
        long id = swapChain.getId();
        if (id == VK_NULL_HANDLE) {
            return false;
        }
        if (id != this.checkedTransferSrcSwapChainId) {
            this.checkedTransferSrcSwapChainId = id;
            this.loggedUnsupportedTransferSrc = false;
            this.swapChainSupportsTransferSrc = false;
            try (MemoryStack stack = stackPush()) {
                var props = DeviceManager.querySurfaceProperties(DeviceManager.vkDevice.getPhysicalDevice(), stack);
                int supported = props.capabilities.supportedUsageFlags();
                this.swapChainSupportsTransferSrc = (supported & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
            } catch (Exception e) {
                Initializer.LOGGER.warn("[HybridConfig] Failed to query swapchain transfer_src support", e);
                this.swapChainSupportsTransferSrc = false;
            }
        }
        if (!this.swapChainSupportsTransferSrc && !this.loggedUnsupportedTransferSrc) {
            this.loggedUnsupportedTransferSrc = true;
            Initializer.LOGGER.warn("[HybridConfig] SwapChain does not support VK_IMAGE_USAGE_TRANSFER_SRC_BIT; skipping screenshot capture.");
        }
        return this.swapChainSupportsTransferSrc;
    }

    public boolean shouldCaptureScreenshot(int worldFrameCounter) {
        boolean benchActive = HybridBenchmarkHelper.isBenchSceneActive();
        boolean tourActive = HybridTourRunner.isTourScene(HybridConfig.BENCH_SCENE);
        String midFlightPath = (benchActive && (tourActive || HybridConfig.AUTO_SCREENSHOT_BURST_COUNT <= 0))
                ? HybridBenchmarkHelper.consumePendingMidFlightScreenshotPath()
                : null;
        if (midFlightPath != null) {
            SwapChain swapChain = Renderer.getInstance().getSwapChain();
            if (swapChain != null && swapChain.hasImages()
                    && swapChain.getWidth() > 0 && swapChain.getHeight() > 0) {
                if (supportsTransferSrc(swapChain)) {
                    this.pendingScreenshotPath = midFlightPath;
                    this.pendingQuitAfterScreenshot = false;
                    this.pendingMidFlightShot = true;
                    HybridBenchmarkHelper.notifyMidFlightScreenshotTaken();
                    return true;
                } else {
                    // Swapchain lacks TRANSFER_SRC: release any waiting tour waypoint so it does not stall.
                    HybridBenchmarkHelper.notifyMidFlightScreenshotFinalized();
                    return false;
                }
            }
            if (tourActive) {
                HybridBenchmarkHelper.notifyMidFlightScreenshotFinalized();
            }
            return false;
        }
        // Multi-waypoint tours manage all captures and final autoQuit themselves after writing summary reports.
        if (tourActive) {
            return false;
        }
        boolean frameReady1 = benchActive
                ? HybridBenchmarkHelper.isReadyForCapture()
                : (worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES);
        int shot2Delta = Math.max(1, HybridConfig.AUTO_SCREENSHOT_FRAMES_2 - HybridConfig.AUTO_SCREENSHOT_FRAMES);
        boolean frameReady2 = benchActive
                ? (this.shot1CapturedFrame >= 0 && worldFrameCounter >= this.shot1CapturedFrame + shot2Delta)
                : (worldFrameCounter >= HybridConfig.AUTO_SCREENSHOT_FRAMES_2);

        boolean temporalSeqMode = isTemporalStabilityBenchScene() && !HybridConfig.AUTO_SCREENSHOT.isBlank();
        boolean temporalSeqDue = temporalSeqMode
                && this.temporalSeqTaken < TEMPORAL_SEQ_TOTAL_SHOTS
                && (this.temporalSeqTaken == 0
                        ? frameReady1
                        : (this.temporalSeqLastFrame >= 0
                                && worldFrameCounter >= this.temporalSeqLastFrame + TEMPORAL_SEQ_FRAME_STRIDE));

        boolean burstDue = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0
                && !HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX.isBlank()
                && this.burstCapturedCount < HybridConfig.AUTO_SCREENSHOT_BURST_COUNT
                && frameReady1;
        boolean shot1Due = !burstDue && !temporalSeqMode
                && !this.screenshotCaptured
                && !HybridConfig.AUTO_SCREENSHOT.isBlank()
                && frameReady1;
        boolean shot2Due = !burstDue && !temporalSeqMode && !shot1Due
                && this.screenshotCaptured && !this.screenshot2Captured
                && !HybridConfig.AUTO_SCREENSHOT_2.isBlank()
                && frameReady2;

        if (!burstDue && !temporalSeqDue && !shot1Due && !shot2Due) {
            return false;
        }

        SwapChain swapChain = Renderer.getInstance().getSwapChain();
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0) {
            return false;
        }
        if (!supportsTransferSrc(swapChain)) {
            if (HybridConfig.AUTO_QUIT) {
                this.screenshotCaptured = true;
                this.screenshot2Captured = true;
                this.burstCapturedCount = Math.max(this.burstCapturedCount, HybridConfig.AUTO_SCREENSHOT_BURST_COUNT);
                HybridBenchmarkHelper.logBenchmarkSummaryIfEnabled();
                Initializer.LOGGER.info("[GpuPassProfiler] {}", Renderer.getInstance().getGpuPassProfiler().getSummary());
                Initializer.LOGGER.info("[HybridConfig] autoQuit=true (swapchain lacks TRANSFER_SRC) -> stopping Minecraft cleanly.");
                Minecraft.getInstance().stop();
            }
            return false;
        }

        if (burstDue) {
            this.burstPendingIndex = this.burstCapturedCount++;
            return true;
        }
        if (temporalSeqDue) {
            int shotIdx = this.temporalSeqTaken++;
            this.temporalSeqLastFrame = worldFrameCounter;
            this.pendingScreenshotPath = appendTemporalSuffix(HybridConfig.AUTO_SCREENSHOT, shotIdx);
            this.pendingQuitAfterScreenshot = (shotIdx >= TEMPORAL_SEQ_TOTAL_SHOTS - 1) && HybridConfig.AUTO_QUIT;
            if (shotIdx == 0) {
                this.screenshotCaptured = true;
                this.shot1CapturedFrame = worldFrameCounter;
            }
            if (!AUTO_HDR_DUMP_PATH.isBlank() && shotIdx > 0) {
                requestHdrDump(appendTemporalSuffix(AUTO_HDR_DUMP_PATH, shotIdx));
            }
            return true;
        }
        if (shot1Due) {
            this.pendingScreenshotPath = HybridConfig.AUTO_SCREENSHOT;
            this.pendingQuitAfterScreenshot = HybridConfig.AUTO_SCREENSHOT_2.isBlank() && HybridConfig.AUTO_QUIT;
            this.screenshotCaptured = true;
            this.shot1CapturedFrame = worldFrameCounter;
            return true;
        }
        this.pendingScreenshotPath = HybridConfig.AUTO_SCREENSHOT_2;
        this.pendingQuitAfterScreenshot = HybridConfig.AUTO_QUIT;
        this.screenshot2Captured = true;
        return true;
    }

    /**
     * Requests a one-shot linear HDR Portable FloatMap (PFM) dump on the next frame where
     * {@link #recordHdrDump(VkCommandBuffer, VulkanImage, String)} is invoked.
     */
    public void requestHdrDump(String outPath) {
        if (outPath != null && !outPath.isBlank()) {
            this.queuedManualHdrDumpPath = outPath.trim();
        }
    }

    /**
     * Returns true when a linear HDR PFM dump is due via {@code -Dvulkanmod.hybrid.autoHdrDump=...}
     * or a programmatic {@link #requestHdrDump(String)} call.
     */
    public boolean shouldDumpHdr(int worldFrameCounter) {
        if (this.queuedManualHdrDumpPath != null && !this.queuedManualHdrDumpPath.isBlank()) {
            return true;
        }
        if (this.hdrDumpCaptured || AUTO_HDR_DUMP_PATH.isBlank() || HybridTourRunner.isTourScene(HybridConfig.BENCH_SCENE)) {
            return false;
        }
        if (HybridBenchmarkHelper.isBenchSceneActive()) {
            return HybridBenchmarkHelper.isReadyForCapture();
        }
        return worldFrameCounter >= AUTO_HDR_DUMP_FRAMES;
    }

    /**
     * Returns the pending target path for {@link #recordHdrDump(VkCommandBuffer, VulkanImage, String)}.
     */
    public String consumePendingHdrDumpPath() {
        if (this.queuedManualHdrDumpPath != null && !this.queuedManualHdrDumpPath.isBlank()) {
            String path = this.queuedManualHdrDumpPath;
            this.queuedManualHdrDumpPath = null;
            return path;
        }
        if (!this.hdrDumpCaptured && !AUTO_HDR_DUMP_PATH.isBlank()) {
            this.hdrDumpCaptured = true;
            return AUTO_HDR_DUMP_PATH;
        }
        return null;
    }

    /**
     * Records a GPU transfer copy from a linear HDR {@code RGBA16F} or {@code RGBA32F} image
     * (e.g. {@code hdrColor}, {@code upscaledHdr}, or {@code refPtAccum}) into a host-visible
     * staging buffer for subsequent PFM serialization via {@link #finalizeHdrDump(long, int)}.
     */
    public boolean recordHdrDump(VkCommandBuffer cmd, VulkanImage hdrImage, String outPath) {
        if (cmd == null || hdrImage == null || outPath == null || outPath.isBlank()) {
            return false;
        }
        int fmt = hdrImage.format;
        int bytesPerPixel;
        if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            bytesPerPixel = 8;
        } else if (fmt == VK_FORMAT_R32G32B32A32_SFLOAT) {
            bytesPerPixel = 16;
        } else {
            Initializer.LOGGER.warn("[HybridHdrDump] Unsupported format {} for PFM dump of '{}'", fmt, hdrImage.name);
            return false;
        }
        if ((hdrImage.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
            Initializer.LOGGER.warn("[HybridHdrDump] Image '{}' lacks VK_IMAGE_USAGE_TRANSFER_SRC_BIT; skipping PFM dump.", hdrImage.name);
            return false;
        }
        int w = hdrImage.width;
        int h = hdrImage.height;
        if (w <= 0 || h <= 0) {
            return false;
        }

        int prevLayout = hdrImage.getCurrentLayout();
        if (prevLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
            Initializer.LOGGER.warn("[HybridHdrDump] Image '{}' is in VK_IMAGE_LAYOUT_UNDEFINED; skipping PFM dump.", hdrImage.name);
            return false;
        }

        Renderer.getInstance().endRenderPass(cmd);

        if (this.hdrDumpStagingBuffer != null) {
            this.hdrDumpStagingBuffer.scheduleFree();
            this.hdrDumpStagingBuffer = null;
        }
        long byteSize = (long) w * h * bytesPerPixel;
        this.hdrDumpStagingBuffer = new StorageBuffer(
                "Hybrid HdrDumpPfm", byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.HOST_MEM
        );
        this.hdrDumpWidth = w;
        this.hdrDumpHeight = h;
        this.hdrDumpFormat = fmt;
        this.pendingHdrDumpPath = outPath;

        try (MemoryStack stack = stackPush()) {
            hdrImage.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                    VK_ACCESS_2_MEMORY_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_READ_BIT_KHR,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    prevLayout,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            );

            ImageUtil.copyImageToBuffer(
                    stack, cmd, this.hdrDumpStagingBuffer.getId(), hdrImage.getId(),
                    0, w, h, 0, 0, 0L, w, h
            );

            hdrImage.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                    VK_ACCESS_2_MEMORY_READ_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    prevLayout
            );
        }
        return true;
    }

    public boolean hasPendingHdrDump() {
        return this.hdrDumpStagingBuffer != null && this.pendingHdrDumpPath != null;
    }

    /**
     * Waits for {@code submittedFence} (when non-zero) and writes any pending HDR PFM dump to disk.
     */
    public void finalizeHdrDump(long submittedFence, int worldFrameCounter) {
        if (this.hdrDumpStagingBuffer == null || this.pendingHdrDumpPath == null) {
            return;
        }
        String savePath = this.pendingHdrDumpPath;
        this.pendingHdrDumpPath = null;

        if (submittedFence != VK_NULL_HANDLE) {
            vkWaitForFences(DeviceManager.vkDevice, submittedFence, true, VUtil.UINT64_MAX);
        }
        try {
            if (this.hdrDumpWidth > 0 && this.hdrDumpHeight > 0) {
                Path outPath = Path.of(savePath);
                HdrDumpStats stats = writePfm(
                        this.hdrDumpStagingBuffer,
                        this.hdrDumpWidth,
                        this.hdrDumpHeight,
                        this.hdrDumpFormat,
                        outPath
                );
                Initializer.LOGGER.info(
                        "[HybridHdrDump] Saved PFM ({}x{}, fmt={}, worldFrames={}, meanLum={}, nan={}, inf={}) -> {}",
                        this.hdrDumpWidth, this.hdrDumpHeight,
                        this.hdrDumpFormat == VK_FORMAT_R32G32B32A32_SFLOAT ? "RGBA32F" : "RGBA16F",
                        worldFrameCounter,
                        String.format(Locale.ROOT, "%.5f", stats.meanLuma),
                        stats.nanCount, stats.infCount,
                        outPath.toAbsolutePath()
                );
            }
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridHdrDump] Failed to write PFM: {}", savePath, e);
        } finally {
            this.hdrDumpStagingBuffer.scheduleFree();
            this.hdrDumpStagingBuffer = null;
        }
    }

    public static final class HdrDumpStats {
        public final double meanLuma;
        public final long nanCount;
        public final long infCount;

        public HdrDumpStats(double meanLuma, long nanCount, long infCount) {
            this.meanLuma = meanLuma;
            this.nanCount = nanCount;
            this.infCount = infCount;
        }
    }

    /**
     * Serializes a host-visible linear HDR staging buffer ({@code VK_FORMAT_R16G16B16A16_SFLOAT} or
     * {@code VK_FORMAT_R32G32B32A32_SFLOAT}) to a binary little-endian RGB Portable FloatMap
     * ({@code PF\n<W> <H>\n-1.0\n}, bottom-to-top scanlines per PFM specification).
     */
    public static HdrDumpStats writePfm(StorageBuffer staging, int width, int height, int vkFormat, Path outPath) throws IOException {
        if (staging == null || width <= 0 || height <= 0) {
            throw new IllegalArgumentException("Invalid PFM staging buffer or dimensions");
        }
        boolean isF32;
        if (vkFormat == VK_FORMAT_R32G32B32A32_SFLOAT) {
            isF32 = true;
        } else if (vkFormat == VK_FORMAT_R16G16B16A16_SFLOAT) {
            isF32 = false;
        } else {
            throw new IllegalArgumentException("Unsupported Vulkan format for PFM: " + vkFormat);
        }

        if (outPath.getParent() != null) {
            Files.createDirectories(outPath.getParent());
        }

        long basePtr = staging.getDataPtr();
        long srcPixelStride = isF32 ? 16L : 8L;
        byte[] rowBytes = new byte[width * 12];
        ByteBuffer rowBuf = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN);

        double lumaSum = 0.0;
        long validPixels = 0L;
        long nanCount = 0L;
        long infCount = 0L;

        String header = "PF\n" + width + " " + height + "\n-1.0\n";
        try (OutputStream os = new BufferedOutputStream(Files.newOutputStream(outPath), 65536)) {
            os.write(header.getBytes(StandardCharsets.US_ASCII));
            // PFM scanlines are stored bottom-to-top (row height-1 first down to row 0).
            for (int y = height - 1; y >= 0; y--) {
                rowBuf.clear();
                long rowPtr = basePtr + (long) y * width * srcPixelStride;
                for (int x = 0; x < width; x++) {
                    long pxPtr = rowPtr + (long) x * srcPixelStride;
                    float r;
                    float g;
                    float b;
                    if (isF32) {
                        r = MemoryUtil.memGetFloat(pxPtr);
                        g = MemoryUtil.memGetFloat(pxPtr + 4L);
                        b = MemoryUtil.memGetFloat(pxPtr + 8L);
                    } else {
                        r = Float.float16ToFloat(MemoryUtil.memGetShort(pxPtr));
                        g = Float.float16ToFloat(MemoryUtil.memGetShort(pxPtr + 2L));
                        b = Float.float16ToFloat(MemoryUtil.memGetShort(pxPtr + 4L));
                    }
                    if (Float.isNaN(r) || Float.isNaN(g) || Float.isNaN(b)) {
                        nanCount++;
                    } else if (Float.isInfinite(r) || Float.isInfinite(g) || Float.isInfinite(b)) {
                        infCount++;
                    } else {
                        lumaSum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        validPixels++;
                    }
                    rowBuf.putFloat(r);
                    rowBuf.putFloat(g);
                    rowBuf.putFloat(b);
                }
                os.write(rowBytes);
            }
        }
        double meanLuma = validPixels > 0L ? (lumaSum / validPixels) : 0.0;
        return new HdrDumpStats(meanLuma, nanCount, infCount);
    }

    public void recordScreenshotCopy(VkCommandBuffer cmd, SwapChain swapChain) {
        if (swapChain == null || !swapChain.hasImages()
                || swapChain.getWidth() <= 0 || swapChain.getHeight() <= 0) {
            return;
        }
        Renderer.getInstance().endRenderPass(cmd);

        VulkanImage swapColor = swapChain.getColorAttachment();
        int copyW = swapChain.getWidth();
        int copyH = swapChain.getHeight();
        int copyFmt = swapChain.getFormat();
        long byteSize = (long) copyW * copyH * 4L;

        StorageBuffer targetBuffer;
        if (this.burstPendingIndex >= 0) {
            int slot = this.burstPendingIndex;
            if (this.burstStagingBuffers == null) {
                int count = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT;
                this.burstStagingBuffers = new StorageBuffer[count];
                this.burstWidths = new int[count];
                this.burstHeights = new int[count];
                this.burstFormats = new int[count];
            }
            targetBuffer = new StorageBuffer(
                    "Hybrid BurstScreenshot_" + slot, byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.HOST_MEM
            );
            this.burstStagingBuffers[slot] = targetBuffer;
            this.burstWidths[slot] = copyW;
            this.burstHeights[slot] = copyH;
            this.burstFormats[slot] = copyFmt;
        } else {
            if (this.screenshotStagingBuffer != null) {
                this.screenshotStagingBuffer.scheduleFree();
            }
            this.screenshotWidth = copyW;
            this.screenshotHeight = copyH;
            this.screenshotFormat = copyFmt;
            this.screenshotStagingBuffer = new StorageBuffer(
                    "Hybrid AutoScreenshot", byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.HOST_MEM
            );
            targetBuffer = this.screenshotStagingBuffer;
        }

        try (MemoryStack stack = stackPush()) {
            swapColor.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
            );

            ImageUtil.copyImageToBuffer(
                    stack, cmd, targetBuffer.getId(), swapColor.getId(),
                    0, copyW, copyH, 0, 0, 0L, copyW, copyH
            );

            swapColor.transitionLayout2(
                    stack, cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
            );
        }
    }

    public void finalizeScreenshotAndQuitIfRequested(long submittedFence, SwapChain swapChain, int worldFrameCounter) {
        if (this.burstPendingIndex >= 0) {
            int idx = this.burstPendingIndex;
            this.burstPendingIndex = -1;
            int total = HybridConfig.AUTO_SCREENSHOT_BURST_COUNT;
            if (idx < total - 1) {
                // Defer waiting and disk I/O until all burst frames finish GPU submission -> zero stall between frames.
                return;
            }
            vkDeviceWaitIdle(DeviceManager.vkDevice);
            for (int i = 0; i < total; i++) {
                StorageBuffer buf = this.burstStagingBuffers != null ? this.burstStagingBuffers[i] : null;
                if (buf != null) {
                    int w = this.burstWidths != null ? this.burstWidths[i] : 0;
                    int h = this.burstHeights != null ? this.burstHeights[i] : 0;
                    int fmt = this.burstFormats != null ? this.burstFormats[i] : swapChain.getFormat();
                    if (w > 0 && h > 0) {
                        writeStagingBufferToPng(buf, w, h, fmt, HybridConfig.AUTO_SCREENSHOT_BURST_PREFIX + i + ".png", worldFrameCounter);
                    }
                    buf.scheduleFree();
                    this.burstStagingBuffers[i] = null;
                }
            }
            if (hasPendingHdrDump()) {
                finalizeHdrDump(VK_NULL_HANDLE, worldFrameCounter);
            }
            if (HybridConfig.AUTO_QUIT) {
                HybridBenchmarkHelper.logBenchmarkSummaryIfEnabled();
                Initializer.LOGGER.info("[GpuPassProfiler] {}", Renderer.getInstance().getGpuPassProfiler().getSummary());
                Initializer.LOGGER.info("[HybridConfig] autoQuit=true -> stopping Minecraft cleanly.");
                Minecraft.getInstance().stop();
            }
            return;
        }

        if (this.screenshotStagingBuffer == null || this.pendingScreenshotPath == null) {
            if (hasPendingHdrDump()) {
                finalizeHdrDump(submittedFence, worldFrameCounter);
            }
            return;
        }
        String savePath = this.pendingScreenshotPath;
        boolean shouldQuit = this.pendingQuitAfterScreenshot;
        boolean wasMidFlight = this.pendingMidFlightShot;
        this.pendingScreenshotPath = null;
        this.pendingQuitAfterScreenshot = false;
        this.pendingMidFlightShot = false;

        vkWaitForFences(DeviceManager.vkDevice, submittedFence, true, VUtil.UINT64_MAX);
        if (this.screenshotWidth > 0 && this.screenshotHeight > 0) {
            writeStagingBufferToPng(
                    this.screenshotStagingBuffer,
                    this.screenshotWidth,
                    this.screenshotHeight,
                    this.screenshotFormat,
                    savePath,
                    worldFrameCounter
            );
        }
        this.screenshotStagingBuffer.scheduleFree();
        this.screenshotStagingBuffer = null;

        if (hasPendingHdrDump()) {
            finalizeHdrDump(VK_NULL_HANDLE, worldFrameCounter);
        }

        if (wasMidFlight) {
            HybridBenchmarkHelper.notifyMidFlightScreenshotFinalized();
        }

        if (shouldQuit) {
            HybridBenchmarkHelper.logBenchmarkSummaryIfEnabled();
            Initializer.LOGGER.info("[GpuPassProfiler] {}", Renderer.getInstance().getGpuPassProfiler().getSummary());
            Initializer.LOGGER.info("[HybridConfig] autoQuit=true -> stopping Minecraft cleanly.");
            Minecraft.getInstance().stop();
        }
    }

    private void writeStagingBufferToPng(StorageBuffer staging, int w, int h, int fmt, String savePath, int worldFrameCounter) {
        try {
            long ptr = staging.getDataPtr();
            boolean isBgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);

            try (NativeImage image = new NativeImage(w, h, false)) {
                for (int y = 0; y < h; y++) {
                    long rowPtr = ptr + (long) y * w * 4L;
                    for (int x = 0; x < w; x++) {
                        int pixel = MemoryUtil.memGetInt(rowPtr + (long) x * 4L);
                        if (isBgra) {
                            pixel = ColorUtil.BGRAtoRGBA(pixel);
                        }
                        image.setPixelABGR(x, y, pixel | 0xFF000000);
                    }
                }
                Path outPath = Path.of(savePath);
                if (outPath.getParent() != null) {
                    Files.createDirectories(outPath.getParent());
                }
                image.writeToFile(outPath);
                Initializer.LOGGER.info(
                        "[HybridConfig] Saved autoScreenshot ({}x{}, worldFrames={}) -> {}",
                        w, h, worldFrameCounter, outPath.toAbsolutePath()
                );
            }
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridConfig] Failed to save autoScreenshot: {}", savePath, e);
        }
    }

    public void cleanUp() {
        if (this.screenshotStagingBuffer != null) {
            this.screenshotStagingBuffer.scheduleFree();
            this.screenshotStagingBuffer = null;
        }
        if (this.hdrDumpStagingBuffer != null) {
            this.hdrDumpStagingBuffer.scheduleFree();
            this.hdrDumpStagingBuffer = null;
        }
        this.pendingHdrDumpPath = null;
        this.queuedManualHdrDumpPath = null;
        if (this.burstStagingBuffers != null) {
            for (int i = 0; i < this.burstStagingBuffers.length; i++) {
                if (this.burstStagingBuffers[i] != null) {
                    this.burstStagingBuffers[i].scheduleFree();
                    this.burstStagingBuffers[i] = null;
                }
            }
            this.burstStagingBuffers = null;
            this.burstWidths = null;
            this.burstHeights = null;
            this.burstFormats = null;
        }
    }
}
