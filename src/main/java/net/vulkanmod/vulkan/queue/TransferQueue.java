package net.vulkanmod.vulkan.queue;

import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.util.VUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkSubmitInfo;
import org.lwjgl.vulkan.VkTimelineSemaphoreSubmitInfo;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;

public class TransferQueue extends Queue {
    private static final VkDevice DEVICE = Vulkan.getVkDevice();

    public TransferQueue(MemoryStack stack, int familyIndex) {
        super(stack, familyIndex);
    }

    /**
     * Ends and submits {@code commandBuffer} on this queue, signaling a Vulkan 1.2 timeline semaphore
     * to {@code timelineValue} (and optionally the command buffer's binary semaphore for the graphics
     * queue). Lets async-compute BLAS builds GPU-wait on vertex uploads instead of a CPU fence stall.
     * Synchronized on this queue like {@link Queue#submitCommands(CommandPool.CommandBuffer, boolean)}.
     *
     * @return the command buffer fence (always signaled on completion)
     */
    public synchronized long submitCommandsTimeline(CommandPool.CommandBuffer commandBuffer, boolean signalBinarySemaphore,
                                                    long timelineSemaphore, long timelineValue) {
        try (MemoryStack stack = stackPush()) {
            vkEndCommandBuffer(commandBuffer.handle);
            vkResetFences(DEVICE, commandBuffer.fence);

            VkTimelineSemaphoreSubmitInfo timelineInfo = VkTimelineSemaphoreSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);
            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pNext(timelineInfo.address())
                    .pCommandBuffers(stack.pointers(commandBuffer.handle));
            if (signalBinarySemaphore) {
                // Binary semaphore value is ignored; value count must match signalSemaphoreCount.
                submitInfo.pSignalSemaphores(stack.longs(commandBuffer.semaphore, timelineSemaphore));
                timelineInfo.pSignalSemaphoreValues(stack.longs(0L, timelineValue));
            } else {
                submitInfo.pSignalSemaphores(stack.longs(timelineSemaphore));
                timelineInfo.pSignalSemaphoreValues(stack.longs(timelineValue));
            }

            int res = vkQueueSubmit(this.vkQueue(), submitInfo, commandBuffer.fence);
            commandBuffer.recording = false;
            commandBuffer.submitted = true;
            Vulkan.checkResult(res, "Failed to submit transfer uploads with timeline signal");
            return commandBuffer.fence;
        }
    }

    public long copyBufferCmd(long srcBuffer, long srcOffset, long dstBuffer, long dstOffset, long size) {

        try (MemoryStack stack = stackPush()) {

            CommandPool.CommandBuffer commandBuffer = beginCommands();

            VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
            copyRegion.size(size);
            copyRegion.srcOffset(srcOffset);
            copyRegion.dstOffset(dstOffset);

            vkCmdCopyBuffer(commandBuffer.getHandle(), srcBuffer, dstBuffer, copyRegion);

            this.submitCommands(commandBuffer);
            Synchronization.INSTANCE.addCommandBuffer(commandBuffer);

            return commandBuffer.fence;
        }
    }

    public void uploadBufferImmediate(long srcBuffer, long srcOffset, long dstBuffer, long dstOffset, long size) {

        try (MemoryStack stack = stackPush()) {
            CommandPool.CommandBuffer commandBuffer = this.beginCommands();

            VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
            copyRegion.size(size);
            copyRegion.srcOffset(srcOffset);
            copyRegion.dstOffset(dstOffset);

            vkCmdCopyBuffer(commandBuffer.getHandle(), srcBuffer, dstBuffer, copyRegion);

            this.submitCommands(commandBuffer);
            vkWaitForFences(DEVICE, commandBuffer.fence, true, VUtil.UINT64_MAX);
            commandBuffer.reset();
        }
    }

    public static void uploadBufferCmd(VkCommandBuffer commandBuffer, long srcBuffer, long srcOffset, long dstBuffer, long dstOffset, long size) {

        try (MemoryStack stack = stackPush()) {

            VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
            copyRegion.size(size);
            copyRegion.srcOffset(srcOffset);
            copyRegion.dstOffset(dstOffset);

            vkCmdCopyBuffer(commandBuffer, srcBuffer, dstBuffer, copyRegion);
        }
    }

}
