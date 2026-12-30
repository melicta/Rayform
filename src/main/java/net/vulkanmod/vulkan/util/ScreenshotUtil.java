package net.vulkanmod.vulkan.util;

import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.CommandEncoder;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.textures.GpuTexture;
import com.mojang.blaze3d.textures.TextureFormat;
import net.minecraft.client.Minecraft;
import net.minecraft.util.ARGB;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.engine.VkGpuBuffer;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.Renderer;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VK10;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.Consumer;

public abstract class ScreenshotUtil {

    private static final ExecutorService SCREENSHOT_WORKER = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "VulkanMod-Screenshot");
        t.setDaemon(true);
        return t;
    });

    private static volatile boolean shuttingDown = false;

    /** Resets shutdown gating on renderer initialization. */
    public static void resetShutdownState() {
        shuttingDown = false;
    }

    /** Blocks until all currently queued screenshot worker tasks have finished reading VMA buffers. */
    public static void awaitIdle() {
        try {
            SCREENSHOT_WORKER.submit(() -> {}).get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (Throwable t) {
            Initializer.LOGGER.warn("[ScreenshotUtil] Failed awaiting screenshot worker idle", t);
        }
    }

    /**
     * Prevents new async screenshot worker tasks from starting and blocks until all in-flight
     * worker tasks have finished reading mapped VMA pointers and closed their staging buffers.
     * Must be called during teardown BEFORE {@code MemoryManager.freeAllBuffers()} / VMA destroy.
     */
    public static void beginShutdownAndAwaitIdle() {
        shuttingDown = true;
        awaitIdle();
    }

    public static void takeScreenshot(RenderTarget renderTarget, int mipLevel, Consumer<NativeImage> consumer) {
        if (shuttingDown) {
            return;
        }
        int width = renderTarget.width;
        int height = renderTarget.height;
        GpuTexture gpuTexture = renderTarget.getColorTexture();
        if (gpuTexture == null) {
            throw new IllegalStateException("Tried to capture screenshot of an incomplete framebuffer");
        }

        int pixelSize = TextureFormat.RGBA8.pixelSize();
        long byteSize = (long) width * (long) height * (long) pixelSize;
        GpuBuffer gpuBuffer = RenderSystem.getDevice().createBuffer(
                () -> "Screenshot buffer",
                GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_MAP_READ,
                byteSize);

        VkGpuTexture srcTex = (gpuTexture instanceof VkGpuTexture vkTex)
                ? vkTex
                : (VkGpuTexture) Renderer.getInstance().getMainPass().getColorAttachment();
        int vkFmt = srcTex.getVulkanImage().format;
        final boolean isBgraFormat = (vkFmt == VK10.VK_FORMAT_B8G8R8A8_UNORM || vkFmt == VK10.VK_FORMAT_B8G8R8A8_SRGB);
        final long dataPtr = ((VkGpuBuffer) gpuBuffer).getBuffer().getDataPtr();

        CommandEncoder commandEncoder = RenderSystem.getDevice().createCommandEncoder();
        commandEncoder.copyTextureToBuffer(gpuTexture, gpuBuffer, 0, () -> {
            if (shuttingDown) {
                gpuBuffer.close();
                return;
            }
            // Offload the 4.95M-pixel cached HOST_CACHED_MEM swizzle + NativeImage fill to the
            // dedicated background worker thread so the render thread (CpuSpan.UPLOADS) never stalls.
            SCREENSHOT_WORKER.execute(() -> {
                NativeImage nativeImage = null;
                try {
                    if (!shuttingDown) {
                        nativeImage = buildNativeImage(dataPtr, width, height, pixelSize, mipLevel, isBgraFormat);
                    }
                } catch (Throwable t) {
                    Initializer.LOGGER.error("[ScreenshotUtil] Failed to build screenshot NativeImage", t);
                } finally {
                    // Close staging buffer on the worker right after reading dataPtr (MemoryManager.addToFreeable
                    // is synchronized and defers actual VMA destruction), guaranteeing beginShutdownAndAwaitIdle()
                    // never leaves an unclosed buffer or post-teardown gpuBuffer.close() queued on Minecraft.
                    gpuBuffer.close();
                }

                final NativeImage finished = nativeImage;
                if (finished == null) {
                    return;
                }
                if (shuttingDown) {
                    finished.close();
                    return;
                }
                Minecraft mc = Minecraft.getInstance();
                Runnable deliver = () -> {
                    if (shuttingDown) {
                        finished.close();
                    } else {
                        consumer.accept(finished);
                    }
                };
                if (mc != null) {
                    mc.execute(deliver);
                } else {
                    deliver.run();
                }
            });
        }, 0);
    }

    private static NativeImage buildNativeImage(
            long dataPtr,
            int width,
            int height,
            int pixelSize,
            int mipLevel,
            boolean isBgraFormat
    ) {
        NativeImage nativeImage = new NativeImage(width, height, false);
        long rowStride = (long) width * (long) pixelSize;

        if (mipLevel <= 1) {
            for (int y = 0; y < height; y++) {
                long rowPtr = dataPtr + (long) y * rowStride;
                for (int x = 0; x < width; x++) {
                    int color = MemoryUtil.memGetInt(rowPtr + (long) x * (long) pixelSize);
                    if (isBgraFormat) {
                        color = ColorUtil.BGRAtoRGBA(color);
                    }
                    nativeImage.setPixelABGR(x, y, color | 0xFF000000);
                }
            }
        } else {
            int size = mipLevel * mipLevel;
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int red = 0;
                    int green = 0;
                    int blue = 0;
                    for (int y1 = 0; y1 < mipLevel; y1++) {
                        int sy = Math.min(height - 1, y + y1);
                        long rowPtr = dataPtr + (long) sy * rowStride;
                        for (int x1 = 0; x1 < mipLevel; x1++) {
                            int sx = Math.min(width - 1, x + x1);
                            int color = MemoryUtil.memGetInt(rowPtr + (long) sx * (long) pixelSize);
                            if (isBgraFormat) {
                                color = ColorUtil.BGRAtoRGBA(color);
                            }
                            red += ARGB.red(color);
                            green += ARGB.green(color);
                            blue += ARGB.blue(color);
                        }
                    }
                    nativeImage.setPixelABGR(x, y, ARGB.color(255, red / size, green / size, blue / size));
                }
            }
        }

        return nativeImage;
    }
}
