package net.vulkanmod.render.engine;

import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.buffers.GpuFence;
import com.mojang.blaze3d.opengl.*;
import com.mojang.blaze3d.pipeline.BlendFunction;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.platform.DepthTestFunction;
import com.mojang.blaze3d.platform.NativeImage;
import com.mojang.blaze3d.systems.CommandEncoder;
import com.mojang.blaze3d.systems.GpuQuery;
import com.mojang.blaze3d.systems.RenderPass;
import com.mojang.blaze3d.textures.FilterMode;
import com.mojang.blaze3d.textures.GpuTexture;
import com.mojang.blaze3d.textures.GpuTextureView;
import com.mojang.blaze3d.vertex.VertexFormat;
import com.mojang.logging.LogUtils;
import net.minecraft.client.Minecraft;
import net.minecraft.util.ARGB;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.gl.VkGlTexture;
import net.vulkanmod.interfaces.shader.ExtendedRenderPipeline;
import net.vulkanmod.vulkan.RenderTargetKind;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.Framebuffer;
import net.vulkanmod.vulkan.hybrid.ForwardEntityPassManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StagingBuffer;
import net.vulkanmod.vulkan.queue.CommandPool;
import net.vulkanmod.vulkan.queue.GraphicsQueue;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.VUtil;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.opengl.*;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.*;
import org.slf4j.Logger;

import java.nio.ByteBuffer;
import java.util.*;
import java.util.function.BiConsumer;
import java.util.function.Supplier;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

public class VkCommandEncoder implements CommandEncoder {
    private static final Logger LOGGER = LogUtils.getLogger();
    private final VkGpuDevice device;

    // Subtle negative depth bias for opaque entities in the hybrid MRT pass so flat feet/bases
    // sitting <= 1 mm above terrain blocks (e.g. ChickenModel feet at y = blockTopY + 0.001 m)
    // never Z-fight against the ground plane under half-res Halton(2,3) jitter + infinite far plane.
    // Reused identically (biasMode = 1) by armor_entity_glint / entity_glint so VK_COMPARE_OP_EQUAL
    // matches biased opaque armor/entity depth bit-for-bit without leaking onto transparent pixels.
    private static final float HYBRID_ENTITY_DEPTH_BIAS_SLOPE = -1.0f;
    private static final float HYBRID_ENTITY_DEPTH_BIAS_CONSTANT = -8.0f;
    // Slightly stronger negative depth bias for LEQUAL coplanar forward HDR entity overlays (EYES,
    // ENTITY_TRANSLUCENT_EMISSIVE, ENERGY_SWIRL, ARMOR_TRANSLUCENT, BREEZE_WIND) replayed onto gDepth
    // so they always pass depth test cleanly over the biased opaque entity body without clipping walls.
    private static final float HYBRID_FWD_OVERLAY_DEPTH_BIAS_SLOPE = -1.05f;
    private static final float HYBRID_FWD_OVERLAY_DEPTH_BIAS_CONSTANT = -10.0f;

    @Nullable
    private RenderPipeline lastPipeline;
    private int lastHybridBiasMode;
    private final IdentityHashMap<RenderPipeline, Boolean> hybridOpaqueEntityCache = new IdentityHashMap<>();
    private final IdentityHashMap<RenderPipeline, Boolean> hybridForwardOverlayCache = new IdentityHashMap<>();
    private final IdentityHashMap<RenderPipeline, Boolean> hybridGlintCache = new IdentityHashMap<>();
    private boolean inRenderPass;

    @Nullable
    private EGlProgram lastProgram;

    private static final int RENDER_PASS_POOL_SIZE = 2;
    private final VkRenderPass[] renderPassPool = new VkRenderPass[RENDER_PASS_POOL_SIZE];
    private int renderPassPoolSize;

    private static final class PendingReadback {
        final long fence;
        final Runnable callback;

        PendingReadback(long fence, Runnable callback) {
            this.fence = fence;
            this.callback = callback;
        }
    }

    private static final ArrayDeque<PendingReadback> PENDING_READBACKS = new ArrayDeque<>(4);

    /**
     * Non-blocking poll called once per frame on the render thread: completes any submitted
     * off-frame texture-to-buffer readbacks whose fence has signaled and runs callbacks in FIFO
     * order. Command buffer recycling is owned by {@link Synchronization#scheduleCbReset()} so
     * {@code cb} and its binary semaphore are only reset after the frame that waited on it finishes.
     */
    public static void pollPendingReadbacks() {
        if (PENDING_READBACKS.isEmpty()) {
            return;
        }
        VkDevice vkDev = DeviceManager.vkDevice;
        if (vkDev == null) {
            return;
        }
        while (!PENDING_READBACKS.isEmpty()) {
            PendingReadback head = PENDING_READBACKS.peekFirst();
            int status = vkGetFenceStatus(vkDev, head.fence);
            if (status == VK_NOT_READY) {
                break;
            }
            PENDING_READBACKS.pollFirst();
            if (status == VK_ERROR_DEVICE_LOST) {
                Vulkan.handleDeviceLost("VkCommandEncoder.pollPendingReadbacks.vkGetFenceStatus", status);
            }
            if (head.callback != null) {
                head.callback.run();
            }
        }
    }

    /**
     * Synchronously drains all pending readbacks (called after {@link Vulkan#waitIdle()} during
     * swapchain recreation or shutdown so no callback outlives the swapchain/device).
     */
    public static void drainPendingReadbacks() {
        if (PENDING_READBACKS.isEmpty()) {
            return;
        }
        VkDevice vkDev = DeviceManager.vkDevice;
        while (!PENDING_READBACKS.isEmpty()) {
            PendingReadback head = PENDING_READBACKS.pollFirst();
            if (vkDev != null) {
                int waitRes = vkWaitForFences(vkDev, head.fence, true, VUtil.UINT64_MAX);
                Vulkan.checkFenceResult(waitRes, "VkCommandEncoder.drainPendingReadbacks.vkWaitForFences");
            }
            if (head.callback != null) {
                head.callback.run();
            }
        }
    }

    private int framebufferId = VkGlFramebuffer.genFramebufferId();

    protected VkCommandEncoder(VkGpuDevice glDevice) {
        this.device = glDevice;
    }

    @Override
    public RenderPass createRenderPass(Supplier<String> supplier, GpuTextureView colorAttachmentView, OptionalInt optionalInt) {
        return this.createRenderPass(supplier, colorAttachmentView, optionalInt, null, OptionalDouble.empty());
    }

    @Override
    public RenderPass createRenderPass(Supplier<String> supplier, GpuTextureView colorAttachmentView, OptionalInt optionalInt, @Nullable GpuTextureView depthTexture, OptionalDouble optionalDouble) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before creating a new one!");
        } else {
            if (optionalDouble.isPresent() && depthTexture == null) {
                LOGGER.warn("Depth clear value was provided but no depth texture is being used");
            }

            if (Minecraft.getInstance().getMainRenderTarget().getColorTexture() == colorAttachmentView.texture()) {
                Renderer.getInstance().getMainPass().rebindMainTarget();

                int j = 0;
                if (optionalInt.isPresent()) {
                    int k = optionalInt.getAsInt();
                    GL11.glClearColor(ARGB.redFloat(k), ARGB.greenFloat(k), ARGB.blueFloat(k), ARGB.alphaFloat(k));
                    j |= 16384;
                }

                if (depthTexture != null && optionalDouble.isPresent()) {
                    GL11.glClearDepth(optionalDouble.getAsDouble());
                    j |= 256;
                }

                if (j != 0) {
                    GlStateManager._disableScissorTest();
                    GlStateManager._depthMask(true);
                    GlStateManager._colorMask(true, true, true, true);
                    GlStateManager._clear(j);
                }

                return acquireRenderPass(depthTexture != null, true, true);
            }

            if (colorAttachmentView.isClosed()) {
                throw new IllegalStateException("Color texture is closed");
            } else if (depthTexture != null && depthTexture.isClosed()) {
                throw new IllegalStateException("Depth texture is closed");
            } else {
                this.inRenderPass = true;
                GpuTexture depthTexture1 = depthTexture != null ? depthTexture.texture() : null;
                VkFbo fbo = ((VkTextureView)colorAttachmentView).getFbo(depthTexture1);
                fbo.bind();

                int j = 0;
                if (optionalInt.isPresent()) {
                    int k = optionalInt.getAsInt();
                    GL11.glClearColor(ARGB.redFloat(k), ARGB.greenFloat(k), ARGB.blueFloat(k), ARGB.alphaFloat(k));
                    j |= 16384;
                }

                if (depthTexture != null && optionalDouble.isPresent()) {
                    GL11.glClearDepth(optionalDouble.getAsDouble());
                    j |= 256;
                }

                if (j != 0) {
                    GlStateManager._disableScissorTest();
                    GlStateManager._depthMask(true);
                    GlStateManager._colorMask(true, true, true, true);
                    GlStateManager._clear(j);
                }

                GlStateManager._viewport(0, 0, colorAttachmentView.getWidth(0), colorAttachmentView.getHeight(0));
                this.lastPipeline = null;
                return acquireRenderPass(depthTexture != null, true, false);
            }
        }

    }

    @Override
    public void clearColorTexture(GpuTexture colorAttachment, int clearColor) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before creating a new one!");
        }
        else if (Renderer.isRecording()) {
            if (Minecraft.getInstance().getMainRenderTarget().getColorTexture() == colorAttachment) {
                Renderer.getInstance().getMainPass().rebindMainTarget();

                VRenderSystem.setClearColor(ARGB.redFloat(clearColor), ARGB.greenFloat(clearColor), ARGB.blueFloat(clearColor), ARGB.alphaFloat(clearColor));
                Renderer.clearAttachments(0x4000);
            }
            else {
                VkGpuTexture vkGpuTexture = (VkGpuTexture) colorAttachment;
                VkGlFramebuffer.bindFramebuffer(GL30.GL_FRAMEBUFFER, framebufferId);
                VkGlFramebuffer.framebufferTexture2D(GL30.GL_FRAMEBUFFER, GL30.GL_COLOR_ATTACHMENT0, GL11.GL_TEXTURE_2D, vkGpuTexture.glId(), 0);

                VkGlFramebuffer.beginRendering(VkGlFramebuffer.getFramebuffer(framebufferId));
                VRenderSystem.setClearColor(ARGB.redFloat(clearColor), ARGB.greenFloat(clearColor), ARGB.blueFloat(clearColor), ARGB.alphaFloat(clearColor));
                Renderer.clearAttachments(0x4000);
                Renderer.getInstance().endRenderPass();

                VkFbo fbo = ((VkGpuTexture)colorAttachment).getFbo(null);

                ((VkGpuTexture) colorAttachment).setClearColor(clearColor);

                Framebuffer boundFramebuffer = Renderer.getInstance().getBoundFramebuffer();
                if (boundFramebuffer != null && boundFramebuffer.getColorAttachment() == ((VkGpuTexture) colorAttachment).getVulkanImage()) {
                    fbo.clearAttachments();
                }
            }
        }
        else {
            GraphicsQueue graphicsQueue = DeviceManager.getGraphicsQueue();
            var commandBuffer = graphicsQueue.getCommandBuffer();
            VkGpuTexture vkGpuTexture = (VkGpuTexture) colorAttachment;

            VkGlFramebuffer glFramebuffer = VkGlFramebuffer.getFramebuffer(this.framebufferId);
            glFramebuffer.setAttachmentTexture(GL30.GL_COLOR_ATTACHMENT0, vkGpuTexture.glId());
            glFramebuffer.create();

            Framebuffer framebuffer = glFramebuffer.getFramebuffer();
            var renderPass = glFramebuffer.getRenderPass();
            try (MemoryStack stack = stackPush()) {
                framebuffer.beginRenderPass(commandBuffer.handle, renderPass, stack);
            }

            VRenderSystem.setClearColor(ARGB.redFloat(clearColor), ARGB.greenFloat(clearColor), ARGB.blueFloat(clearColor), ARGB.alphaFloat(clearColor));
            Renderer.clearAttachments(commandBuffer.handle, 0x4000, 0, 0, framebuffer.getWidth(), framebuffer.getHeight());
            renderPass.endRenderPass(commandBuffer.handle);

            long fence = graphicsQueue.submitCommands(commandBuffer);
            Synchronization.waitFence(fence);
        }
    }

    @Override
    public void clearColorAndDepthTextures(GpuTexture colorAttachment, int clearColor, GpuTexture depthAttachment, double clearDepth) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before creating a new one!");
        }
        else {
            if (Minecraft.getInstance().getMainRenderTarget().getColorTexture() == colorAttachment) {
                Renderer.getInstance().getMainPass().rebindMainTarget();

                VRenderSystem.clearDepth(clearDepth);
                VRenderSystem.setClearColor(ARGB.redFloat(clearColor), ARGB.greenFloat(clearColor), ARGB.blueFloat(clearColor), ARGB.alphaFloat(clearColor));
                Renderer.clearAttachments(0x4100);
            }
            else {
                VkFbo fbo = ((VkGpuTexture)colorAttachment).getFbo(depthAttachment);

                ((VkGpuTexture) colorAttachment).setClearColor(clearColor);
                ((VkGpuTexture) depthAttachment).setDepthClearValue((float) clearDepth);

                Framebuffer boundFramebuffer = Renderer.getInstance().getBoundFramebuffer();
                if (boundFramebuffer != null && boundFramebuffer.getColorAttachment() == ((VkGpuTexture) colorAttachment).getVulkanImage()
                    && boundFramebuffer.getDepthAttachment() == ((VkGpuTexture) depthAttachment).getVulkanImage())
                {
                    fbo.clearAttachments();
                }
            }
        }
    }

    @Override
    public void clearColorAndDepthTextures(GpuTexture colorAttachment, int clearColor, GpuTexture depthAttachment, double clearDepth, int x0, int y0, int width, int height) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before creating a new one!");
        } else {
            VRenderSystem.clearDepth(clearDepth);
            VRenderSystem.setClearColor(ARGB.redFloat(clearColor), ARGB.greenFloat(clearColor), ARGB.blueFloat(clearColor), ARGB.alphaFloat(clearColor));

            int framebufferHeight = colorAttachment.getHeight(0);
            y0 = framebufferHeight - height - y0;

            Framebuffer boundFramebuffer = Renderer.getInstance().getBoundFramebuffer();
            if (boundFramebuffer != null && boundFramebuffer.getColorAttachment() == ((VkGpuTexture) colorAttachment).getVulkanImage()
                && boundFramebuffer.getDepthAttachment() == ((VkGpuTexture) depthAttachment).getVulkanImage())
            {
                Renderer.clearAttachments(0x4100, x0, y0, width, height);
            }
            else {
                VkGpuTexture gpuTexture = (VkGpuTexture) colorAttachment;
                gpuTexture.getFbo(depthAttachment).bind();

                Renderer.clearAttachments(0x4100, x0, y0, width, height);
            }
        }
    }

    @Override
    public void clearDepthTexture(GpuTexture depthAttachment, double clearDepth) {
        Renderer renderer = Renderer.getInstance();
        if (renderer != null && renderer.isHybridHandPassActive()) {
            // Native-res handDepth was already cleared to 1.0 when opening the upscaledHdr dynamic rendering pass.
            return;
        }
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before creating a new one!");
        }
        else {
            Framebuffer boundFramebuffer = Renderer.getInstance().getBoundFramebuffer();
            if (boundFramebuffer != null && boundFramebuffer.getDepthAttachment() == ((VkGpuTexture) depthAttachment).getVulkanImage()) {
                VRenderSystem.clearDepth(clearDepth);
                Renderer.clearAttachments(0x100);
            }
            else {
                ((VkGpuTexture) depthAttachment).setDepthClearValue((float) clearDepth);
            }
        }
    }

    @Override
    public void writeToBuffer(GpuBufferSlice gpuBufferSlice, ByteBuffer byteBuffer) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else {
            VkGpuBuffer vkGpuBuffer = (VkGpuBuffer) gpuBufferSlice.buffer();
            if (vkGpuBuffer.closed) {
                throw new IllegalStateException("Buffer already closed");
            }
            else {
                int size = byteBuffer.remaining();
                if (size + gpuBufferSlice.offset() > vkGpuBuffer.size()) {
                    throw new IllegalArgumentException(
                            "Cannot write more data than this buffer can hold (attempting to write " + size + " bytes at offset " + gpuBufferSlice.offset() + " to " + gpuBufferSlice.length() + " slice size)"
                    );
                } else if (vkGpuBuffer.hasCpuShadow()) {
                    vkGpuBuffer.writeCpuShadow(gpuBufferSlice.offset(), byteBuffer);
                } else {
                    long dstOffset = gpuBufferSlice.offset();

                    var commandBuffer = Renderer.getInstance().getTransferCb();

                    StagingBuffer stagingBuffer = Vulkan.getStagingBuffer();
                    stagingBuffer.copyBuffer(size, byteBuffer);

                    long srcOffset = stagingBuffer.getOffset();

                    try (MemoryStack stack = MemoryStack.stackPush()) {
                        if (!commandBuffer.isRecording()) {
                            commandBuffer.begin(stack);
                        }

                        VkBufferMemoryBarrier.Buffer bufferMemoryBarriers = VkBufferMemoryBarrier.calloc(1, stack);
                        VkBufferMemoryBarrier bufferMemoryBarrier = bufferMemoryBarriers.get(0);
                        bufferMemoryBarrier.sType$Default();
                        bufferMemoryBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                        bufferMemoryBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
                        bufferMemoryBarrier.buffer(vkGpuBuffer.buffer.getId());
                        bufferMemoryBarrier.srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
                        bufferMemoryBarrier.dstAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
                        bufferMemoryBarrier.size(VK_WHOLE_SIZE);

                        vkCmdPipelineBarrier(commandBuffer.handle,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0,
                                             null,
                                             bufferMemoryBarriers,
                                             null);

                        VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
                        copyRegion.size(size);
                        copyRegion.srcOffset(srcOffset);
                        copyRegion.dstOffset(dstOffset);

                        vkCmdCopyBuffer(commandBuffer.handle, stagingBuffer.getId(), vkGpuBuffer.buffer.getId(), copyRegion);
                    }
                }
            }
        }
    }

    @Override
    public GpuBuffer.MappedView mapBuffer(GpuBuffer gpuBuffer, boolean readable, boolean writable) {
        return this.mapBuffer(gpuBuffer.slice(), readable, writable);
    }

    @Override
    public GpuBuffer.MappedView mapBuffer(GpuBufferSlice gpuBufferSlice, boolean readable, boolean writable) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else {
            VkGpuBuffer gpuBuffer = (VkGpuBuffer)(gpuBufferSlice.buffer());
            if (gpuBuffer.closed) {
                throw new IllegalStateException("Buffer already closed");
            } else if (!readable && !writable) {
                throw new IllegalArgumentException("At least read or write must be true");
            } else if (readable && (gpuBuffer.usage() & 1) == 0) {
                throw new IllegalStateException("Buffer is not readable");
            } else if (writable && (gpuBuffer.usage() & 2) == 0) {
                throw new IllegalStateException("Buffer is not writable");
            } else if (gpuBufferSlice.offset() + gpuBufferSlice.length() > gpuBuffer.size()) {
                throw new IllegalArgumentException(
                        "Cannot map more data than this buffer can hold (attempting to map "
                        + gpuBufferSlice.length()
                        + " bytes at offset "
                        + gpuBufferSlice.offset()
                        + " from "
                        + gpuBuffer.size()
                        + " size buffer)"
                );
            } else {
                int i = 0;
                if (readable) {
                    i |= 1;
                }

                if (writable) {
                    i |= 34;
                }

                ByteBuffer byteBuffer = MemoryUtil.memByteBuffer(gpuBuffer.getBuffer().getDataPtr() + gpuBufferSlice.offset(), (int) gpuBufferSlice.length());
                return new VkGpuBuffer.MappedView(0, byteBuffer);
            }
        }
    }

    @Override
    public void copyToBuffer(GpuBufferSlice source, GpuBufferSlice target) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        }
        VkGpuBuffer srcBuf = (VkGpuBuffer) source.buffer();
        if (srcBuf.closed) {
            throw new IllegalStateException("Source buffer already closed");
        }
        if ((srcBuf.usage() & GpuBuffer.USAGE_COPY_SRC) == 0) {
            throw new IllegalStateException("Source buffer needs USAGE_COPY_SRC to be a source for a copy");
        }
        VkGpuBuffer dstBuf = (VkGpuBuffer) target.buffer();
        if (dstBuf.closed) {
            throw new IllegalStateException("Target buffer already closed");
        }
        if ((dstBuf.usage() & GpuBuffer.USAGE_COPY_DST) == 0) {
            throw new IllegalStateException("Target buffer needs USAGE_COPY_DST to be a destination for a copy");
        }
        long length = source.length();
        if (length != target.length()) {
            throw new IllegalArgumentException(
                    "Cannot copy from slice of size " + length + " to slice of size " + target.length() + ", they must be equal"
            );
        }
        if (source.offset() + length > srcBuf.size()) {
            throw new IllegalArgumentException(
                    "Cannot copy more data than the source buffer holds (attempting to copy "
                            + length + " bytes at offset " + source.offset() + " from " + srcBuf.size() + " size buffer)"
            );
        }
        if (target.offset() + length > dstBuf.size()) {
            throw new IllegalArgumentException(
                    "Cannot copy more data than the target buffer can hold (attempting to copy "
                            + length + " bytes at offset " + target.offset() + " to " + dstBuf.size() + " size buffer)"
            );
        }
        if (length <= 0L) {
            return;
        }

        long srcOffset = source.offset();
        long dstOffset = target.offset();

        if (dstBuf.hasCpuShadow()) {
            if (srcBuf.hasCpuShadow()) {
                MemoryUtil.memCopy(srcBuf.getCpuShadowPtr() + srcOffset, dstBuf.getCpuShadowPtr() + dstOffset, length);
                return;
            }
            long srcMapped = srcBuf.getBuffer().getDataPtr();
            if (srcMapped != 0L) {
                MemoryUtil.memCopy(srcMapped + srcOffset, dstBuf.getCpuShadowPtr() + dstOffset, length);
                return;
            }
        } else if (srcBuf.hasCpuShadow()) {
            ByteBuffer shadowView = MemoryUtil.memByteBuffer(srcBuf.getCpuShadowPtr() + srcOffset, (int) length);
            this.writeToBuffer(target, shadowView);
            return;
        }

        long srcId = srcBuf.buffer.getId();
        long dstId = dstBuf.buffer.getId();
        boolean hostReadback = (dstBuf.usage() & GpuBuffer.USAGE_MAP_READ) != 0;

        if (Renderer.isRecording() && !hostReadback) {
            var commandBuffer = Renderer.getInstance().getTransferCb();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                if (!commandBuffer.isRecording()) {
                    commandBuffer.begin(stack);
                }

                VkBufferMemoryBarrier.Buffer barriers = VkBufferMemoryBarrier.calloc(2, stack);
                barriers.get(0)
                        .sType$Default()
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(srcId)
                        .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT)
                        .dstAccessMask(VK_ACCESS_TRANSFER_READ_BIT)
                        .offset(srcOffset)
                        .size(length);
                barriers.get(1)
                        .sType$Default()
                        .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                        .buffer(dstId)
                        .srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT)
                        .dstAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT)
                        .offset(dstOffset)
                        .size(length);

                vkCmdPipelineBarrier(
                        commandBuffer.handle,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, null, barriers, null
                );

                VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
                copyRegion.srcOffset(srcOffset);
                copyRegion.dstOffset(dstOffset);
                copyRegion.size(length);
                vkCmdCopyBuffer(commandBuffer.handle, srcId, dstId, copyRegion);
            }
        } else {
            var transferQueue = DeviceManager.getTransferQueue();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                CommandPool.CommandBuffer commandBuffer = transferQueue.beginCommands();
                VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
                copyRegion.srcOffset(srcOffset);
                copyRegion.dstOffset(dstOffset);
                copyRegion.size(length);
                vkCmdCopyBuffer(commandBuffer.getHandle(), srcId, dstId, copyRegion);

                long fence = transferQueue.submitCommands(commandBuffer);
                int waitRes = vkWaitForFences(DeviceManager.vkDevice, fence, true, VUtil.UINT64_MAX);
                Vulkan.checkFenceResult(waitRes, "VkCommandEncoder.copyToBuffer.vkWaitForFences");
                commandBuffer.reset();
            }
        }
    }

    @Override
    public void writeToTexture(GpuTexture gpuTexture, NativeImage nativeImage) {
        int i = gpuTexture.getWidth(0);
        int j = gpuTexture.getHeight(0);
        if (nativeImage.getWidth() != i || nativeImage.getHeight() != j) {
            throw new IllegalArgumentException(
                    "Cannot replace texture of size " + i + "x" + j + " with image of size " + nativeImage.getWidth() + "x" + nativeImage.getHeight()
            );
        } else if (gpuTexture.isClosed()) {
            throw new IllegalStateException("Destination texture is closed");
        } else {
            this.writeToTexture(gpuTexture, nativeImage, 0, 0, 0, 0, i, j, 0, 0);
        }
    }

    @Override
    public void writeToTexture(GpuTexture gpuTexture, NativeImage nativeImage, int level, int arrayLayer, int xOffset, int yOffset, int width, int height, int unpackSkipPixels, int unpackSkipRows) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else if (level >= 0 && level < gpuTexture.getMipLevels()) {
            if (unpackSkipPixels + width > nativeImage.getWidth() || unpackSkipRows + height > nativeImage.getHeight()) {
                throw new IllegalArgumentException(
                        "Copy source ("
                        + nativeImage.getWidth()
                        + "x"
                        + nativeImage.getHeight()
                        + ") is not large enough to read a rectangle of "
                        + width
                        + "x"
                        + height
                        + " from "
                        + unpackSkipPixels
                        + "x"
                        + unpackSkipRows
                );
            } else if (xOffset + width > gpuTexture.getWidth(level) || yOffset + height > gpuTexture.getHeight(level)) {
                throw new IllegalArgumentException(
                        "Dest texture (" + width + "x" + height + ") is not large enough to write a rectangle of " + width + "x" + height + " at " + xOffset + "x" + yOffset + " (at mip level " + level + ")"
                );
            } else if (gpuTexture.isClosed()) {
                throw new IllegalStateException("Destination texture is closed");
            } else {
                VTextureSelector.setActiveTexture(0);
                var glTexture = VkGlTexture.getTexture(((GlTexture) gpuTexture).glId());
//                VTextureSelector.bindTexture(((VkGpuTexture) gpuTexture).getVulkanImage());
                VTextureSelector.bindTexture(glTexture.getVulkanImage());
                VTextureSelector.uploadSubTexture(level, arrayLayer, width, height, xOffset, yOffset, unpackSkipRows, unpackSkipPixels, nativeImage.getWidth(), nativeImage.getPointer());
            }
        } else {
            throw new IllegalArgumentException("Invalid mipLevel " + level + ", must be >= 0 and < " + gpuTexture.getMipLevels());
        }
    }

    @Override
    public void writeToTexture(GpuTexture gpuTexture, ByteBuffer byteBuffer, NativeImage.Format format, int level, int j, int xOffset, int yOffset, int width, int height) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else if (level >= 0 && level < gpuTexture.getMipLevels()) {
            if (width * height * format.components() > byteBuffer.remaining()) {
                throw new IllegalArgumentException(
                        "Copy would overrun the source buffer (remaining length of " + byteBuffer.remaining() + ", but copy is " + width + "x" + height + " of format " + format + ")"
                );
            } else if (xOffset + width > gpuTexture.getWidth(level) || yOffset + height > gpuTexture.getHeight(level)) {
                throw new IllegalArgumentException(
                        "Dest texture ("
                        + gpuTexture.getWidth(level)
                        + "x"
                        + gpuTexture.getHeight(level)
                        + ") is not large enough to write a rectangle of "
                        + width
                        + "x"
                        + height
                        + " at "
                        + xOffset
                        + "x"
                        + yOffset
                );
            } else if (gpuTexture.isClosed()) {
                throw new IllegalStateException("Destination texture is closed");
            } else if ((gpuTexture.usage() & 1) == 0) {
                throw new IllegalStateException("Color texture must have USAGE_COPY_DST to be a destination for a write");
            } else if (j >= gpuTexture.getDepthOrLayers()) {
                throw new UnsupportedOperationException("Depth or layer is out of range, must be >= 0 and < " + gpuTexture.getDepthOrLayers());
            }
            else {
                GlStateManager._bindTexture(((VkGpuTexture)gpuTexture).id);

                GlStateManager._pixelStore(3314, width);
                GlStateManager._pixelStore(3316, 0);
                GlStateManager._pixelStore(3315, 0);
                GlStateManager._pixelStore(3317, format.components());
                GlStateManager._texSubImage2D(3553, level, xOffset, yOffset, width, height, GlConst.toGl(format), 5121, byteBuffer);
            }
        } else {
            throw new IllegalArgumentException("Invalid mipLevel, must be >= 0 and < " + gpuTexture.getMipLevels());
        }
    }

    @Override
    public void copyTextureToBuffer(GpuTexture gpuTexture, GpuBuffer gpuBuffer, long i, Runnable runnable, int j) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else {
            this.copyTextureToBuffer(gpuTexture, gpuBuffer, i, runnable, j, 0, 0, gpuTexture.getWidth(j), gpuTexture.getHeight(j));
        }
    }

    @Override
    public void copyTextureToBuffer(GpuTexture gpuTexture, GpuBuffer gpuBuffer, long dstOffset, Runnable runnable, int mipLevel, int xOffset, int yOffset, int width, int height) {
        VkGpuBuffer vkGpuBuffer = (VkGpuBuffer) gpuBuffer;
        VkGpuTexture vkGpuTexture = (VkGpuTexture) gpuTexture;

        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        } else if (mipLevel >= 0 && mipLevel < gpuTexture.getMipLevels()) {
            if (gpuTexture.getWidth(mipLevel) * gpuTexture.getHeight(mipLevel) * vkGpuTexture.getVulkanImage().formatSize + dstOffset > gpuBuffer.size()) {
                throw new IllegalArgumentException(
                        "Buffer of size "
                        + gpuBuffer.size()
                        + " is not large enough to hold "
                        + width
                        + "x"
                        + height
                        + " pixels ("
                        + vkGpuTexture.getVulkanImage().formatSize
                        + " bytes each) starting from offset "
                        + dstOffset
                );
            }
            else if (xOffset + width > gpuTexture.getWidth(mipLevel) || yOffset + height > gpuTexture.getHeight(mipLevel)) {
                throw new IllegalArgumentException(
                        "Copy source texture ("
                        + gpuTexture.getWidth(mipLevel)
                        + "x"
                        + gpuTexture.getHeight(mipLevel)
                        + ") is not large enough to read a rectangle of "
                        + width
                        + "x"
                        + height
                        + " from "
                        + xOffset
                        + ","
                        + yOffset
                );
            } else if (gpuTexture.isClosed()) {
                throw new IllegalStateException("Source texture is closed");
            } else if (gpuBuffer.isClosed()) {
                throw new IllegalStateException("Destination buffer is closed");
            } else {
                VulkanImage image = vkGpuTexture.getVulkanImage();
                Buffer buffer = vkGpuBuffer.getBuffer();
                long copyBytes = (long) width * (long) height * (long) image.formatSize;

                if (Renderer.isRecording()) {
                    VkCommandBuffer cmd = Renderer.getCommandBuffer();
                    Renderer.getInstance().endRenderPass(cmd);
                    try (MemoryStack stack = MemoryStack.stackPush()) {
                        recordCopyTextureToBufferSync2(stack, cmd, image, buffer, mipLevel, xOffset, yOffset, width, height, dstOffset, copyBytes);
                    }
                    if (runnable != null) {
                        MemoryManager.getInstance().addFrameOp(runnable);
                    }
                } else {
                    try (MemoryStack stack = MemoryStack.stackPush()) {
                        CommandPool.CommandBuffer commandBuffer = DeviceManager.getGraphicsQueue().beginCommands();
                        VkCommandBuffer vkCommandBuffer = commandBuffer.getHandle();

                        recordCopyTextureToBufferSync2(stack, vkCommandBuffer, image, buffer, mipLevel, xOffset, yOffset, width, height, dstOffset, copyBytes);

                        // Signal both the command buffer's binary semaphore (registered with
                        // Synchronization.addCommandBuffer(..., true) so the exact frame that
                        // consumes the semaphore via submitFrame()/flushCmds() owns cb.reset()
                        // after its fence completes) and its fence (polled non-blockingly via
                        // pollPendingReadbacks() to fire the host callback immediately).
                        long fence = commandBuffer.submitCommands(stack, DeviceManager.getGraphicsQueue().vkQueue(), true);
                        Synchronization.INSTANCE.addCommandBuffer(commandBuffer, true);
                        PENDING_READBACKS.addLast(new PendingReadback(fence, runnable));
                    }
                }
            }
        } else {
            throw new IllegalArgumentException("Invalid mipLevel " + mipLevel + ", must be >= 0 and < " + gpuTexture.getMipLevels());
        }
    }

    private static void recordCopyTextureToBufferSync2(
            MemoryStack stack,
            VkCommandBuffer cmd,
            VulkanImage image,
            Buffer buffer,
            int mipLevel,
            int xOffset,
            int yOffset,
            int width,
            int height,
            long dstOffset,
            long copyBytes
    ) {
        int prevLayout = image.getCurrentLayout();
        long preSrcStage;
        long preSrcAccess;
        if (prevLayout == KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            preSrcStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                    | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR
                    | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR;
            preSrcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                    | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                    | VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
        } else {
            preSrcStage = VulkanImage.srcStageForLayout(prevLayout);
            preSrcAccess = VulkanImage.srcAccessForLayout(prevLayout);
        }

        image.transitionLayout2(
                stack, cmd,
                preSrcStage, preSrcAccess,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                prevLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );

        ImageUtil.copyImageToBuffer(
                stack, cmd, buffer.getId(), image.getId(),
                mipLevel, width, height, xOffset, yOffset, dstOffset, width, height
        );

        VkBufferMemoryBarrier2KHR.Buffer bufBarrier = VkBufferMemoryBarrier2KHR.calloc(1, stack);
        bufBarrier.get(0)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_HOST_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_HOST_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(buffer.getId())
                .offset(dstOffset)
                .size(copyBytes > 0L ? copyBytes : VK_WHOLE_SIZE);

        VkImageMemoryBarrier2KHR.Buffer imgBarrier = null;
        if (prevLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            long postDstStage;
            long postDstAccess;
            if (prevLayout == KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                postDstStage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT_KHR;
                postDstAccess = 0L;
            } else {
                postDstStage = dstStageForRestoredLayout(prevLayout);
                postDstAccess = dstAccessForRestoredLayout(prevLayout);
            }
            imgBarrier = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VulkanImage.fillBarrier2(
                    imgBarrier.get(0), image,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    postDstStage, postDstAccess,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prevLayout
            );
            image.setCurrentLayout(prevLayout);
        }

        VkDependencyInfoKHR postDep = VkDependencyInfoKHR.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                .pBufferMemoryBarriers(bufBarrier);
        if (imgBarrier != null) {
            postDep.pImageMemoryBarriers(imgBarrier);
        }
        vkCmdPipelineBarrier2KHR(cmd, postDep);
    }

    @Override
    public void copyTextureToTexture(GpuTexture source, GpuTexture dest, int mipLevel, int dstX, int dstY, int srcX, int srcY, int width, int height) {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        }
        if (mipLevel < 0 || mipLevel >= source.getMipLevels() || mipLevel >= dest.getMipLevels()) {
            throw new IllegalArgumentException(
                    "Invalid mipLevel " + mipLevel + ", must be >= 0 and < " + source.getMipLevels() + " and < " + dest.getMipLevels()
            );
        }
        if (dstX < 0 || dstY < 0 || srcX < 0 || srcY < 0 || width < 0 || height < 0) {
            throw new IllegalArgumentException(
                    "Copy region coordinates and dimensions must be non-negative (src=" + srcX + "," + srcY
                            + " dst=" + dstX + "," + dstY + " size=" + width + "x" + height + ")"
            );
        }
        if (dstX + width > dest.getWidth(mipLevel) || dstY + height > dest.getHeight(mipLevel)) {
            throw new IllegalArgumentException(
                    "Dest texture ("
                            + dest.getWidth(mipLevel)
                            + "x"
                            + dest.getHeight(mipLevel)
                            + ") is not large enough to write a rectangle of "
                            + width
                            + "x"
                            + height
                            + " at "
                            + dstX
                            + "x"
                            + dstY
            );
        }
        if (srcX + width > source.getWidth(mipLevel) || srcY + height > source.getHeight(mipLevel)) {
            throw new IllegalArgumentException(
                    "Source texture ("
                            + source.getWidth(mipLevel)
                            + "x"
                            + source.getHeight(mipLevel)
                            + ") is not large enough to read a rectangle of "
                            + width
                            + "x"
                            + height
                            + " at "
                            + srcX
                            + "x"
                            + srcY
            );
        }
        if (source.isClosed()) {
            throw new IllegalStateException("Source texture is closed");
        }
        if (dest.isClosed()) {
            throw new IllegalStateException("Destination texture is closed");
        }
        if (width == 0 || height == 0) {
            return;
        }

        VulkanImage srcImg = ((VkGpuTexture) source).getVulkanImage();
        VulkanImage dstImg = ((VkGpuTexture) dest).getVulkanImage();
        if (srcImg == null || dstImg == null) {
            return;
        }

        if (Renderer.isRecording()) {
            VkCommandBuffer cmd = Renderer.getCommandBuffer();
            Renderer.getInstance().endRenderPass(cmd);
            try (MemoryStack stack = MemoryStack.stackPush()) {
                recordCopyImageSync2(stack, cmd, srcImg, dstImg, mipLevel, dstX, dstY, srcX, srcY, width, height);
            }
        } else {
            GraphicsQueue graphicsQueue = DeviceManager.getGraphicsQueue();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                CommandPool.CommandBuffer commandBuffer = graphicsQueue.beginCommands();
                recordCopyImageSync2(stack, commandBuffer.getHandle(), srcImg, dstImg, mipLevel, dstX, dstY, srcX, srcY, width, height);
                long fence = graphicsQueue.submitCommands(commandBuffer);
                int waitRes = vkWaitForFences(DeviceManager.vkDevice, fence, true, VUtil.UINT64_MAX);
                Vulkan.checkFenceResult(waitRes, "VkCommandEncoder.copyTextureToTexture.vkWaitForFences");
                commandBuffer.reset();
            }
        }
    }

    private static void recordCopyImageSync2(
            MemoryStack stack, VkCommandBuffer cmd,
            VulkanImage srcImg, VulkanImage dstImg,
            int mipLevel, int dstX, int dstY, int srcX, int srcY, int width, int height
    ) {
        boolean sameImage = (srcImg == dstImg || srcImg.getId() == dstImg.getId());
        int srcPrevLayout = srcImg.getCurrentLayout();
        int dstPrevLayout = dstImg.getCurrentLayout();

        int srcCopyLayout = sameImage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        int dstCopyLayout = sameImage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        VkImageMemoryBarrier2.Buffer preBarriers = VkImageMemoryBarrier2.calloc(sameImage ? 1 : 2, stack);
        int preCount = 0;
        if (sameImage) {
            preCount = VulkanImage.appendTransition(
                    preBarriers, preCount, srcImg,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
        } else {
            preCount = VulkanImage.appendTransition(
                    preBarriers, preCount, srcImg,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_READ_BIT_KHR
            );
            preCount = VulkanImage.appendTransition(
                    preBarriers, preCount, dstImg,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
        }
        VulkanImage.flushImageBarriers(stack, cmd, preBarriers, preCount);

        VkImageCopy.Buffer region = VkImageCopy.calloc(1, stack);
        region.srcSubresource()
                .aspectMask(srcImg.aspect)
                .mipLevel(mipLevel)
                .baseArrayLayer(0)
                .layerCount(1);
        region.srcOffset().set(srcX, srcY, 0);
        region.dstSubresource()
                .aspectMask(dstImg.aspect)
                .mipLevel(mipLevel)
                .baseArrayLayer(0)
                .layerCount(1);
        region.dstOffset().set(dstX, dstY, 0);
        region.extent().set(width, height, 1);

        vkCmdCopyImage(cmd, srcImg.getId(), srcCopyLayout, dstImg.getId(), dstCopyLayout, region);

        int srcRestoreLayout = restoreLayoutAfterCopy(srcPrevLayout, srcImg.aspect);
        int dstRestoreLayout = restoreLayoutAfterCopy(dstPrevLayout, dstImg.aspect);

        VkImageMemoryBarrier2.Buffer postBarriers = VkImageMemoryBarrier2.calloc(sameImage ? 1 : 2, stack);
        int postCount = 0;
        if (sameImage) {
            postCount = VulkanImage.appendTransition(
                    postBarriers, postCount, srcImg,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    dstRestoreLayout, dstStageForRestoredLayout(dstRestoreLayout), dstAccessForRestoredLayout(dstRestoreLayout)
            );
        } else {
            postCount = VulkanImage.appendTransition(
                    postBarriers, postCount, srcImg,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    srcRestoreLayout, dstStageForRestoredLayout(srcRestoreLayout), dstAccessForRestoredLayout(srcRestoreLayout)
            );
            postCount = VulkanImage.appendTransition(
                    postBarriers, postCount, dstImg,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    dstRestoreLayout, dstStageForRestoredLayout(dstRestoreLayout), dstAccessForRestoredLayout(dstRestoreLayout)
            );
        }
        VulkanImage.flushImageBarriers(stack, cmd, postBarriers, postCount);
    }

    private static int restoreLayoutAfterCopy(int prevLayout, int aspect) {
        if (prevLayout != VK_IMAGE_LAYOUT_UNDEFINED
                && prevLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                && prevLayout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            return prevLayout;
        }
        return (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0
                ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    private static long dstStageForRestoredLayout(int layout) {
        return switch (layout) {
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK12.VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ->
                    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | VulkanImage.SHADER_READ_STAGES;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VulkanImage.SHADER_READ_STAGES;
            default -> VulkanImage.SHADER_READ_STAGES;
        };
    }

    private static long dstAccessForRestoredLayout(int layout) {
        return switch (layout) {
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ->
                    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ->
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK12.VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ->
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT_KHR;
            case VK_IMAGE_LAYOUT_GENERAL ->
                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR;
            default -> VK_ACCESS_2_SHADER_READ_BIT_KHR;
        };
    }

    @Override
    public GpuFence createFence() {
        if (this.inRenderPass) {
            throw new IllegalStateException("Close the existing render pass before performing additional commands");
        }
        Renderer renderer = Renderer.getInstance();
        final long targetSerial = (renderer != null) ? renderer.getLastSubmittedFrameSerial() : 0L;
        return new GpuFence() {
            private boolean closed;

            @Override
            public void close() {
                this.closed = true;
            }

            @Override
            public boolean awaitCompletion(long timeoutNanos) {
                if (this.closed || targetSerial <= 0L) {
                    return true;
                }
                Renderer r = Renderer.getInstance();
                return r == null || r.awaitFrameSerial(targetSerial, timeoutNanos);
            }
        };
    }

    @Override
    public GpuQuery timerQueryBegin() {
        return null;
    }

    @Override
    public void timerQueryEnd(GpuQuery gpuQuery) {

    }

    @Override
    public void presentTexture(GpuTextureView gpuTexture) {
        throw new UnsupportedOperationException();
    }

    protected <T> void executeDrawMultiple(
            VkRenderPass renderPass,
            Collection<RenderPass.Draw<T>> collection,
            @Nullable GpuBuffer indexBuffer,
            @Nullable VertexFormat.IndexType indexType,
            Collection<String> collection2,
            T object
    ) {
        if (this.trySetup(renderPass)) {
            if (indexType == null) {
                indexType = VertexFormat.IndexType.SHORT;
            }

            Pipeline pipeline = ExtendedRenderPipeline.of(renderPass.getPipeline()).getPipeline();

            for (RenderPass.Draw draw : collection) {
                VertexFormat.IndexType indexType2 = draw.indexType() == null ? indexType : draw.indexType();
                renderPass.setIndexBuffer(draw.indexBuffer() == null ? indexBuffer : draw.indexBuffer(), indexType2);
                renderPass.setVertexBuffer(draw.slot(), draw.vertexBuffer());

                if (GlRenderPass.VALIDATION) {
                    if (renderPass.indexBuffer == null) {
                        throw new IllegalStateException("Missing index buffer");
                    }

                    if (renderPass.indexBuffer.isClosed()) {
                        throw new IllegalStateException("Index buffer has been closed!");
                    }

                    if (renderPass.vertexBuffers[0] == null) {
                        throw new IllegalStateException("Missing vertex buffer at slot 0");
                    }

                    if (renderPass.vertexBuffers[0].isClosed()) {
                        throw new IllegalStateException("Vertex buffer at slot 0 has been closed!");
                    }
                }

                BiConsumer<T, RenderPass.UniformUploader> biConsumer = draw.uniformUploaderConsumer();
                if (biConsumer != null) {
                    biConsumer.accept(object, (string, gpuBufferSlice) -> {
                        EGlProgram glProgram = ExtendedRenderPipeline.of(renderPass.pipeline).getProgram();
                        if (glProgram.getUniform(string) instanceof Uniform.Ubo ubo1) {

                            int blockBinding;
                            try {
                                blockBinding = ubo1.blockBinding();
                            } catch (Throwable var7) {
                                throw new MatchException(var7.toString(), var7);
                            }

                            VkGpuBuffer gpuBuffer1 = (VkGpuBuffer) gpuBufferSlice.buffer();

                            UBO ubo = pipeline.getUBO(blockBinding);
                            if (gpuBuffer1.hasCpuShadow()) {
                                ubo.setRawCopySource(gpuBuffer1.getCpuShadowPtr() + gpuBufferSlice.offset(), (int) gpuBufferSlice.length());
                                ubo.setUseGlobalBuffer(true);
                                ubo.setUpdate(true);
                            } else {
                                ubo.clearRawCopySource();
                                ubo.setUseGlobalBuffer(false);
                                ubo.getBufferSlice().set(gpuBuffer1.buffer, gpuBufferSlice.offset(), (int) gpuBufferSlice.length());
                            }
                        }
                    });

                    Renderer.getInstance().uploadAndBindUBOs(pipeline);
                }

                this.drawFromBuffers(renderPass, 0, draw.firstIndex(), draw.indexCount(), indexType2, renderPass.pipeline, 1);
            }
        }
    }

    protected void executeDraw(VkRenderPass renderPass, int vertexOffset, int firstIndex, int vertexCount, @Nullable VertexFormat.IndexType indexType, int instanceCount) {
        if (HybridConfig.ENABLED && renderPass.isMainTarget() && renderPass.pipeline != null && renderPass.pipeline.getBlendFunction().isPresent()) {
            Renderer renderer = Renderer.getInstance();
            if (renderer != null && renderer.isHybridWorldPassActive() && !renderer.isHybridHandPassActive()
                    && VkGpuDevice.shouldDeferToForwardPass(renderPass.pipeline)) {
                HybridWorldRenderer hybrid = renderer.getHybridWorldRenderer();
                ForwardEntityPassManager fwdMgr = (hybrid != null) ? hybrid.getForwardEntityPassManager() : null;
                if (fwdMgr != null && !fwdMgr.isReplaying()
                        && fwdMgr.recordEncoderDraw(renderPass, vertexOffset, firstIndex, vertexCount, indexType, instanceCount)) {
                    return;
                }
            }
        }
        if (this.trySetup(renderPass)) {
            if (GlRenderPass.VALIDATION) {
                if (indexType != null) {
                    if (renderPass.indexBuffer == null) {
                        throw new IllegalStateException("Missing index buffer");
                    }

                    if (renderPass.indexBuffer.isClosed()) {
                        throw new IllegalStateException("Index buffer has been closed!");
                    }
                }

                if (renderPass.vertexBuffers[0] == null) {
                    throw new IllegalStateException("Missing vertex buffer at slot 0");
                }

                if (renderPass.vertexBuffers[0].isClosed()) {
                    throw new IllegalStateException("Vertex buffer at slot 0 has been closed!");
                }
            }

            this.drawFromBuffers(renderPass, vertexOffset, firstIndex, vertexCount, indexType, renderPass.pipeline, instanceCount);
        }
    }

    public void drawFromBuffers(VkRenderPass renderPass, int vertexOffset, int firstIndex, int vertexCount,
                                @Nullable VertexFormat.IndexType indexType, RenderPipeline renderPipeline, int instanceCount)
    {
        if (instanceCount < 1) {
            instanceCount = 1;
        }
        if (vertexOffset < 0) {
            vertexOffset = 0;
        }

        VkCommandBuffer vkCommandBuffer = Renderer.getCommandBuffer();
        VkGpuBuffer vertexBuffer = (VkGpuBuffer)renderPass.vertexBuffers[0];
        try (MemoryStack stack = stackPush()) {
            if (vertexBuffer != null) {
//                VK11.vkCmdBindVertexBuffers(vkCommandBuffer, 0, stack.longs(vertexBuffer.buffer.getId()), stack.longs(0));
                VK11.vkCmdBindVertexBuffers(vkCommandBuffer, 0, stack.longs(vertexBuffer.buffer.getId()), stack.longs(vertexBuffer.offset));
            }

            if (renderPass.indexBuffer != null) {
                VkGpuBuffer indexBuffer = (VkGpuBuffer)renderPass.indexBuffer;

                int vkIndexType = switch (indexType) {
                    case SHORT -> VK_INDEX_TYPE_UINT16;
                    case INT -> VK_INDEX_TYPE_UINT32;
                };

//                VK11.vkCmdBindIndexBuffer(vkCommandBuffer, indexBuffer.buffer.getId(), 0, vkIndexType);
                VK11.vkCmdBindIndexBuffer(vkCommandBuffer, indexBuffer.buffer.getId(), indexBuffer.offset, vkIndexType);
                VK11.vkCmdDrawIndexed(vkCommandBuffer, vertexCount, instanceCount, firstIndex, vertexOffset, 0);
            }
            else {
                var autoIndexBuffer = Renderer.getDrawer().getAutoIndexBuffer(renderPipeline.getVertexFormatMode(), vertexCount);
                if (autoIndexBuffer != null) {
                    int indexCount = autoIndexBuffer.getIndexCount(vertexCount);
                    VK11.vkCmdBindIndexBuffer(vkCommandBuffer, autoIndexBuffer.getIndexBuffer().getId(), 0, autoIndexBuffer.getIndexBuffer().indexType.value);
                    VK11.vkCmdDrawIndexed(vkCommandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, 0);
                }
                else {
                    VK11.vkCmdDraw(vkCommandBuffer, vertexCount, instanceCount, vertexOffset, 0);
                }
            }
        }
    }

    public boolean trySetup(VkRenderPass renderPass) {
        if (VkRenderPass.VALIDATION) {
            if (renderPass.pipeline == null) {
                throw new IllegalStateException("Can't draw without a render pipeline");
            }

            for (RenderPipeline.UniformDescription uniformDescription : renderPass.pipeline.getUniforms()) {
                Object object = renderPass.uniforms.get(uniformDescription.name());
                if (object == null && !GlProgram.BUILT_IN_UNIFORMS.contains(uniformDescription.name())) {
                    throw new IllegalStateException("Missing uniform " + uniformDescription.name() + " (should be " + uniformDescription.type() + ")");
                }
            }

        }

        applyPipelineState(renderPass.pipeline);
        setupUniforms(renderPass);

        if (renderPass.isScissorEnabled()) {
            GlStateManager._enableScissorTest();
            GlStateManager._scissorBox(
                    renderPass.getScissorX(), renderPass.getScissorY(), renderPass.getScissorWidth(), renderPass.getScissorHeight()
            );
        } else {
            GlStateManager._disableScissorTest();
        }

        return bindPipeline(renderPass.pipeline);
    }

    public void setupUniforms(VkRenderPass renderPass) {
        RenderPipeline renderPipeline = renderPass.pipeline;
        EGlProgram glProgram = ExtendedRenderPipeline.of(renderPass.pipeline).getProgram();
        Pipeline pipeline = ExtendedRenderPipeline.of(renderPass.pipeline).getPipeline();

        for (UBO ubo : pipeline.getBuffers()) {
            String uniformName = ubo.name;
            Uniform uniform = glProgram.getUniform(uniformName);

            GpuBufferSlice gpuBufferSlice = renderPass.uniforms.get(uniformName);

            // In case uniform buffer is not set, fallback to global buffer
            if (gpuBufferSlice == null) {
                ubo.clearRawCopySource();
                ubo.setUseGlobalBuffer(true);
                ubo.setUpdate(true);
                continue;
            }

            VkGpuBuffer gpuBuffer = (VkGpuBuffer) gpuBufferSlice.buffer();

            assert ubo != null;
            if (gpuBuffer.hasCpuShadow()) {
                ubo.setRawCopySource(gpuBuffer.getCpuShadowPtr() + gpuBufferSlice.offset(), (int) gpuBufferSlice.length());
                ubo.setUseGlobalBuffer(true);
                ubo.setUpdate(true);
            } else {
                ubo.clearRawCopySource();
                ubo.setUseGlobalBuffer(false);
                ubo.getBufferSlice().set(gpuBuffer.buffer, gpuBufferSlice.offset(), (int) gpuBufferSlice.length());
            }
        }

        Renderer renderer = Renderer.getInstance();
        boolean useEntityLinearFilter = renderer != null
                && (renderer.isHybridWorldPassActive() || renderer.isHybridHandPassActive())
                && VkGpuDevice.isHybridEntityPixelArtPipeline(renderPipeline);

        for (ImageDescriptor imageDescriptor : pipeline.getImageDescriptors()) {
            String uniformName = imageDescriptor.name;
            int samplerIndex = imageDescriptor.imageIdx;

            var textureSampler = renderPass.samplers.get(uniformName);
            if (textureSampler == null) {
                continue;
            }

            VkTextureView textureView = textureSampler.view();
            VkGpuTexture gpuTexture = textureView.texture();
            if (gpuTexture.isClosed()) {
                continue;
            }

            GlStateManager._activeTexture(33984 + samplerIndex);
            GlStateManager._bindTexture(gpuTexture.id);

            VkSampler origSampler = textureSampler.sampler();
            long samplerId = origSampler.getId();
            if (useEntityLinearFilter
                    && "Sampler0".equals(uniformName)
                    && origSampler.getMinFilter() == FilterMode.NEAREST
                    && origSampler.getMagFilter() == FilterMode.NEAREST) {
                // Entity MRT shaders apply sampleNearestUV pixel-art AA (matching terrain_gbuffer.fsh),
                // which requires LINEAR hardware filtering to anti-alias subpixel texel edges for FSR3/DLSS.
                float maxLod = Math.max(0.0f, (float) (gpuTexture.getVulkanImage().mipLevels - 1));
                samplerId = SamplerManager.getSampler(
                        VkConst.of(origSampler.getAddressModeU()),
                        VkConst.of(origSampler.getAddressModeV()),
                        VK_FILTER_LINEAR,
                        VK_FILTER_LINEAR,
                        VK_SAMPLER_MIPMAP_MODE_LINEAR,
                        maxLod,
                        false,
                        1.0f,
                        -1
                );
            }

            gpuTexture.getVulkanImage().setSampler(samplerId);
        }

    }

    public boolean bindPipeline(RenderPipeline renderPipeline) {
        Pipeline pipeline = ExtendedRenderPipeline.of(renderPipeline).getPipeline();

        if (pipeline == null) {
            return false;
        }

        Renderer renderer = Renderer.getInstance();
        renderer.bindGraphicsPipeline((GraphicsPipeline) pipeline);
//        VTextureSelector.bindShaderTextures(pipeline);

        renderer.uploadAndBindUBOs(pipeline);

        return true;
    }

    /**
     * Evicts cached per-{@link RenderPipeline} hybrid classification maps (e.g. on shader /
     * resource-pack reload) so stale {@link RenderPipeline} instances are never retained.
     */
    public void clearHybridPipelineCaches() {
        this.hybridOpaqueEntityCache.clear();
        this.hybridForwardOverlayCache.clear();
        this.hybridGlintCache.clear();
        invalidateCachedPipelineState();
    }

    private boolean isHybridOpaqueEntity(RenderPipeline renderPipeline) {
        Boolean cached = this.hybridOpaqueEntityCache.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = VkGpuDevice.isHybridOpaqueEntityPipeline(renderPipeline);
        this.hybridOpaqueEntityCache.put(renderPipeline, result ? Boolean.TRUE : Boolean.FALSE);
        return result;
    }

    private boolean isHybridForwardOverlay(RenderPipeline renderPipeline) {
        Boolean cached = this.hybridForwardOverlayCache.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = VkGpuDevice.isHybridForwardOverlayPipeline(renderPipeline);
        this.hybridForwardOverlayCache.put(renderPipeline, result ? Boolean.TRUE : Boolean.FALSE);
        return result;
    }

    private boolean isHybridGlint(RenderPipeline renderPipeline) {
        Boolean cached = this.hybridGlintCache.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = VkGpuDevice.isHybridGlintPipeline(renderPipeline);
        this.hybridGlintCache.put(renderPipeline, result ? Boolean.TRUE : Boolean.FALSE);
        return result;
    }

    public void invalidateCachedPipelineState() {
        this.lastPipeline = null;
        this.lastHybridBiasMode = 0;
    }

    private static void applyHybridDepthBias(int biasMode) {
        switch (biasMode) {
            case 1 -> {
                GlStateManager._polygonOffset(HYBRID_ENTITY_DEPTH_BIAS_SLOPE, HYBRID_ENTITY_DEPTH_BIAS_CONSTANT);
                GlStateManager._enablePolygonOffset();
            }
            case 2 -> {
                GlStateManager._polygonOffset(HYBRID_FWD_OVERLAY_DEPTH_BIAS_SLOPE, HYBRID_FWD_OVERLAY_DEPTH_BIAS_CONSTANT);
                GlStateManager._enablePolygonOffset();
            }
            default -> GlStateManager._disablePolygonOffset();
        }
    }

    public void applyPipelineState(RenderPipeline renderPipeline) {
        applyPipelineState(renderPipeline, null);
    }

    public void applyPipelineState(RenderPipeline renderPipeline, @Nullable String renderTypeName) {
        Renderer renderer = Renderer.getInstance();
        int hybridBiasMode = 0;
        if (renderer != null
                && renderPipeline.getDepthBiasConstant() == 0.0F
                && renderPipeline.getDepthBiasScaleFactor() == 0.0F) {
            if (renderer.isHybridWorldPassActive() && isHybridOpaqueEntity(renderPipeline)) {
                hybridBiasMode = 1;
            } else if (renderer.getActiveTargetSignature() == RenderTargetKind.LINEAR_HDR_FORWARD
                    && !renderer.isHybridHandPassActive()) {
                if (isHybridGlint(renderPipeline)) {
                    // Exact depth-bias parity for VK_COMPARE_OP_EQUAL:
                    // - armor_entity_glint / entity_glint match biased opaque armor/entity gDepth (-1.0, -8.0)
                    // - glint / glint_translucent match unbiased ITEM_ENTITY_TRANSLUCENT_CULL gDepth (0.0, 0.0)
                    hybridBiasMode = VkGpuDevice.isHybridEntityGlintRenderType(renderTypeName) ? 1 : 0;
                } else if (isHybridForwardOverlay(renderPipeline)) {
                    hybridBiasMode = 2;
                }
            }
        }

        if (this.lastPipeline != renderPipeline || this.lastHybridBiasMode != hybridBiasMode) {
            this.lastPipeline = renderPipeline;
            this.lastHybridBiasMode = hybridBiasMode;
            if (renderPipeline.getDepthTestFunction() != DepthTestFunction.NO_DEPTH_TEST) {
                GlStateManager._enableDepthTest();
                GlStateManager._depthFunc(GlConst.toGl(renderPipeline.getDepthTestFunction()));
            } else {
                GlStateManager._disableDepthTest();
            }

            if (renderPipeline.isCull()) {
                GlStateManager._enableCull();
            } else {
                GlStateManager._disableCull();
            }

            if (renderPipeline.getBlendFunction().isPresent()) {
                GlStateManager._enableBlend();
                BlendFunction blendFunction = renderPipeline.getBlendFunction().get();
                GlStateManager._blendFuncSeparate(
                        GlConst.toGl(blendFunction.sourceColor()),
                        GlConst.toGl(blendFunction.destColor()),
                        GlConst.toGl(blendFunction.sourceAlpha()),
                        GlConst.toGl(blendFunction.destAlpha())
                );
            } else {
                GlStateManager._disableBlend();
            }

            GlStateManager._polygonMode(1032, GlConst.toGl(renderPipeline.getPolygonMode()));
            GlStateManager._depthMask(renderPipeline.isWriteDepth());
            GlStateManager._colorMask(renderPipeline.isWriteColor(), renderPipeline.isWriteColor(), renderPipeline.isWriteColor(), renderPipeline.isWriteAlpha());
            if (hybridBiasMode != 0) {
                applyHybridDepthBias(hybridBiasMode);
            } else if (renderPipeline.getDepthBiasConstant() == 0.0F && renderPipeline.getDepthBiasScaleFactor() == 0.0F) {
                GlStateManager._disablePolygonOffset();
            } else {
                GlStateManager._polygonOffset(renderPipeline.getDepthBiasScaleFactor(), renderPipeline.getDepthBiasConstant());
                GlStateManager._enablePolygonOffset();
            }

            switch (renderPipeline.getColorLogic()) {
                case NONE:
                    GlStateManager._disableColorLogicOp();
                    break;
                case OR_REVERSE:
                    GlStateManager._enableColorLogicOp();
                    GlStateManager._logicOp(5387);
            }

            VRenderSystem.setPrimitiveTopologyGL(GlConst.toGl(renderPipeline.getVertexFormatMode()));
        } else if (hybridBiasMode != 0 && !VRenderSystem.isPolygonOffsetEnabled()) {
            // Re-apply after a command-buffer dynamic state reset (e.g. new frame or flushCmds)
            // when the same entity pipeline happens to be bound first again.
            applyHybridDepthBias(hybridBiasMode);
        }
    }

    private VkRenderPass acquireRenderPass(boolean hasDepthTexture, boolean autoManaged, boolean isMainTarget) {
        if (this.renderPassPoolSize > 0) {
            VkRenderPass pass = this.renderPassPool[--this.renderPassPoolSize];
            this.renderPassPool[this.renderPassPoolSize] = null;
            pass.reset(hasDepthTexture, autoManaged, isMainTarget);
            return pass;
        }
        VkRenderPass pass = new VkRenderPass(this, hasDepthTexture, autoManaged, isMainTarget);
        pass.pooled = true;
        return pass;
    }

    public void finishRenderPass(boolean forceEnd) {
        if (forceEnd) {
            Renderer.getInstance().endRenderPass();
        }

        this.inRenderPass = false;
    }

    void finishRenderPass(boolean forceEnd, VkRenderPass pass) {
        finishRenderPass(forceEnd);
        if (pass.pooled && this.renderPassPoolSize < RENDER_PASS_POOL_SIZE) {
            this.renderPassPool[this.renderPassPoolSize++] = pass;
        }
    }

    protected VkGpuDevice getDevice() {
        return this.device;
    }
}
