package net.vulkanmod.render.chunk.buffer;

import it.unimi.dsi.fastutil.longs.LongOpenHashSet;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StagingBuffer;
import net.vulkanmod.vulkan.queue.CommandPool;
import net.vulkanmod.vulkan.queue.TransferQueue;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferMemoryBarrier;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkMemoryBarrier;

import java.nio.ByteBuffer;

import static org.lwjgl.vulkan.VK10.*;

public class UploadManager {
    public static UploadManager INSTANCE;

    public static void createInstance() {
        INSTANCE = new UploadManager();
    }

    private static final int MAX_TRACKED_WRITE_RANGES = 512;

    TransferQueue queue = DeviceManager.getTransferQueue();
    CommandPool.CommandBuffer commandBuffer;

    LongOpenHashSet dstBuffers = new LongOpenHashSet();
    private final long[] writeBufIds = new long[MAX_TRACKED_WRITE_RANGES];
    private final long[] writeStarts = new long[MAX_TRACKED_WRITE_RANGES];
    private final long[] writeEnds = new long[MAX_TRACKED_WRITE_RANGES];
    private int writeRangeCount = 0;

    // Optional Vulkan 1.2 timeline semaphore registered by SectionBlasPool while async-compute BLAS
    // builds are active. Every upload batch signals it with a monotonically increasing value so the
    // compute queue GPU-waits (ACCELERATION_STRUCTURE_BUILD) instead of a CPU waitFences() stall.
    private long rtUploadTimeline = VK_NULL_HANDLE;
    private long rtUploadTimelineValue = 0L;

    /**
     * Fence-tracked submit (never promoted). Used by staging-buffer overflow and {@link #syncUploads()}
     * which CPU-wait {@link Synchronization#waitFences()} right after.
     */
    public void submitUploads() {
        submitUploadsInternal(false, false);
    }

    /**
     * Per-frame submit from {@code Renderer.preInitFrame()}. While an async-RT upload timeline is
     * registered, the batch additionally signals the command buffer's binary semaphore (graphics queue
     * waits it at {@code Renderer.getUploadWaitDstStageMask()} incl. VERTEX_INPUT) and the timeline
     * (compute queue waits it at ACCELERATION_STRUCTURE_BUILD), so neither queue needs a CPU fence wait.
     */
    public void submitUploads(boolean useSemaphore) {
        submitUploadsInternal(useSemaphore, true);
    }

    /**
     * Flushes recorded-but-unsubmitted uploads so an imminent async-compute BLAS batch can GPU-wait on
     * them via the timeline. When {@link #rtUploadTimeline} is registered, promotes the batch to signal
     * both the command buffer's binary semaphore (graphics queue GPU-waits at
     * {@code Renderer.getUploadWaitDstStageMask()}) and the timeline semaphore (async compute queue
     * GPU-waits at ACCELERATION_STRUCTURE_BUILD) with zero CPU {@code vkWaitForFences()} stall.
     * Falls back to fence-tracked submission when no upload timeline is registered.
     */
    public void flushForAsyncCompute() {
        submitUploadsInternal(false, true);
    }

    public boolean hasPendingUploads() {
        return this.commandBuffer != null;
    }

    private void submitUploadsInternal(boolean useSemaphore, boolean allowTimelinePromotion) {
        if (this.commandBuffer == null)
            return;

        long timeline = this.rtUploadTimeline;
        boolean binary = useSemaphore;
        if (timeline != VK_NULL_HANDLE) {
            binary = useSemaphore || allowTimelinePromotion;
            long value = this.rtUploadTimelineValue + 1L;
            this.queue.submitCommandsTimeline(this.commandBuffer, binary, timeline, value);
            this.rtUploadTimelineValue = value;
        } else {
            this.queue.submitCommands(this.commandBuffer, binary);
        }

        Synchronization.INSTANCE.addCommandBuffer(this.commandBuffer, binary);

        this.commandBuffer = null;
        this.dstBuffers.clear();
        this.writeRangeCount = 0;
    }

    /**
     * Registers (or with {@code VK_NULL_HANDLE} unregisters) the async-RT upload timeline semaphore.
     * The semaphore must be freshly created with initial value {@code 0}. Pending recorded uploads are
     * flushed first so they are not signaled on a stale/destroyed semaphore.
     */
    public void setRtUploadTimeline(long timelineSemaphore) {
        if (this.commandBuffer != null) {
            submitUploadsInternal(false, false);
        }
        this.rtUploadTimeline = timelineSemaphore;
        this.rtUploadTimelineValue = 0L;
    }

    public long getRtUploadTimeline() {
        return this.rtUploadTimeline;
    }

    /** Last timeline value submitted for signaling (0 if none yet). */
    public long getRtUploadTimelineValue() {
        return this.rtUploadTimelineValue;
    }

    private boolean overlapsTrackedWrite(long bufId, long start, long end) {
        if (!this.dstBuffers.contains(bufId)) {
            return false;
        }
        for (int i = 0; i < this.writeRangeCount; i++) {
            if (this.writeBufIds[i] == bufId && start < this.writeEnds[i] && end > this.writeStarts[i]) {
                return true;
            }
        }
        return false;
    }

    private void recordTrackedWrite(long bufId, long start, long end) {
        this.dstBuffers.add(bufId);
        if (this.writeRangeCount > 0) {
            int last = this.writeRangeCount - 1;
            if (this.writeBufIds[last] == bufId && this.writeEnds[last] == start) {
                this.writeEnds[last] = end;
                return;
            }
        }
        this.writeBufIds[this.writeRangeCount] = bufId;
        this.writeStarts[this.writeRangeCount] = start;
        this.writeEnds[this.writeRangeCount] = end;
        this.writeRangeCount++;
    }

    public void recordUpload(Buffer buffer, long dstOffset, long bufferSize, ByteBuffer src) {
        if (bufferSize < 0 || bufferSize > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Upload bufferSize out of range: " + bufferSize);
        }

        StagingBuffer stagingBuffer = Vulkan.getStagingBuffer();
        stagingBuffer.copyBuffer((int) bufferSize, src);

        beginCommands();
        VkCommandBuffer commandBuffer = this.commandBuffer.getHandle();

        long bufId = buffer.getId();
        long dstEnd = dstOffset + bufferSize;
        boolean needWawBarrier = (bufferSize > 0L)
                && (this.writeRangeCount >= MAX_TRACKED_WRITE_RANGES || overlapsTrackedWrite(bufId, dstOffset, dstEnd));
        if (needWawBarrier) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
                barrier.sType$Default();
                barrier.srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
                barrier.dstAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);

                vkCmdPipelineBarrier(commandBuffer,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0,
                        barrier,
                        null,
                        null);
            }

            this.dstBuffers.clear();
            this.writeRangeCount = 0;
        }

        TransferQueue.uploadBufferCmd(commandBuffer, stagingBuffer.getId(), stagingBuffer.getOffset(), bufId, dstOffset, bufferSize);
        if (bufferSize > 0L) {
            recordTrackedWrite(bufId, dstOffset, dstEnd);
        }
    }

    public void copyBuffer(Buffer src, Buffer dst) {
        copyBuffer(src, 0, dst, 0, src.getBufferSize());
    }

    public void copyBuffer(Buffer src, long srcOffset, Buffer dst, long dstOffset, long size) {
        beginCommands();

        VkCommandBuffer commandBuffer = this.commandBuffer.getHandle();

        long dstId = dst.getId();
        long dstEnd = dstOffset + size;
        boolean dstNeedsWawBarrier = (size > 0L)
                && (this.writeRangeCount >= MAX_TRACKED_WRITE_RANGES || overlapsTrackedWrite(dstId, dstOffset, dstEnd));

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkMemoryBarrier.Buffer memoryBarriers = null;
            if (dstNeedsWawBarrier) {
                memoryBarriers = VkMemoryBarrier.calloc(1, stack);
                memoryBarriers.sType$Default();
                memoryBarriers.srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
                memoryBarriers.dstAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
            }

            VkBufferMemoryBarrier.Buffer bufferMemoryBarriers = VkBufferMemoryBarrier.calloc(1, stack);
            VkBufferMemoryBarrier bufferMemoryBarrier = bufferMemoryBarriers.get(0);
            bufferMemoryBarrier.sType$Default();
            bufferMemoryBarrier.srcAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT);
            bufferMemoryBarrier.dstAccessMask(VK_ACCESS_TRANSFER_READ_BIT);
            bufferMemoryBarrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            bufferMemoryBarrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            bufferMemoryBarrier.buffer(src.getId());
            bufferMemoryBarrier.size(VK_WHOLE_SIZE);

            vkCmdPipelineBarrier(commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    memoryBarriers,
                    bufferMemoryBarriers,
                    null);
        }

        if (dstNeedsWawBarrier) {
            this.dstBuffers.clear();
            this.writeRangeCount = 0;
        }

        TransferQueue.uploadBufferCmd(commandBuffer, src.getId(), srcOffset, dstId, dstOffset, size);
        if (size > 0L) {
            recordTrackedWrite(dstId, dstOffset, dstEnd);
        }
    }

    public void syncUploads() {
        submitUploadsInternal(false, false);

        Synchronization.INSTANCE.waitFences();
    }

    private void beginCommands() {
        if (this.commandBuffer == null)
            this.commandBuffer = queue.beginCommands();
    }

}
