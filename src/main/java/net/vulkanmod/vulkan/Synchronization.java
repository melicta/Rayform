package net.vulkanmod.vulkan;

import it.unimi.dsi.fastutil.longs.LongArrayList;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.queue.CommandPool;
import net.vulkanmod.vulkan.util.VUtil;
import net.vulkanmod.vulkan.util.VkResult;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkSubmitInfo;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.*;

/***
 * Synchronization utility to sync in frame ops that need to be completed before executing main cmd buffer.
 */
public class Synchronization {
    private static final int ALLOCATION_SIZE = 50;

    public static final Synchronization INSTANCE = new Synchronization(ALLOCATION_SIZE);

    private final LongBuffer fences;
    private int idx = 0;

    private final ObjectArrayList<CommandPool.CommandBuffer> fenceCbs = new ObjectArrayList<>();

    private final LongArrayList semaphores = new LongArrayList();
    private final ObjectArrayList<CommandPool.CommandBuffer> semaphoreCbs = new ObjectArrayList<>();
    private final ObjectArrayList<CbResetBatch> freeResetBatches = new ObjectArrayList<>(4);

    private final class CbResetBatch implements Runnable {
        final ObjectArrayList<CommandPool.CommandBuffer> cbs = new ObjectArrayList<>(4);

        @Override
        public void run() {
            for (int i = 0, n = this.cbs.size(); i < n; i++) {
                this.cbs.get(i).reset();
            }
            this.cbs.clear();
            recycleResetBatch(this);
        }
    }

    private synchronized void recycleResetBatch(CbResetBatch batch) {
        this.freeResetBatches.add(batch);
    }

    Synchronization(int allocSize) {
        this.fences = MemoryUtil.memAllocLong(allocSize);
    }

    public void addCommandBuffer(CommandPool.CommandBuffer commandBuffer) {
        addCommandBuffer(commandBuffer, false);
    }

    public synchronized void addCommandBuffer(CommandPool.CommandBuffer commandBuffer, boolean useSemaphore) {
        if (!useSemaphore) {
            this.addFence(commandBuffer.getFence());
            this.fenceCbs.add(commandBuffer);
        }
        else {
            this.semaphores.add(commandBuffer.getSemaphore());
            this.semaphoreCbs.add(commandBuffer);
        }
    }

    public synchronized void addFence(long fence) {
        if (idx == ALLOCATION_SIZE)
            waitFences();

        fences.put(idx, fence);
        idx++;
    }

    public synchronized void waitFences() {
        if (idx == 0)
            return;

        VkDevice device = Vulkan.getVkDevice();

        fences.limit(idx);
        try {
            int res = vkWaitForFences(device, fences, true, VUtil.UINT64_MAX);
            Vulkan.checkFenceResult(res, "Synchronization.waitFences");
        } finally {
            fences.limit(ALLOCATION_SIZE);
        }

        this.fenceCbs.forEach(CommandPool.CommandBuffer::reset);
        this.fenceCbs.clear();

        idx = 0;
    }

    public synchronized void addWaitSemaphore(long semaphore) {
        this.semaphores.add(semaphore);
    }

    public int getWaitSemaphoreCount() {
        return this.semaphores.size();
    }

    public void getWaitSemaphores(LongBuffer buffer) {
        buffer.put(this.semaphores.elements(), 0, this.semaphores.size());

        this.semaphores.clear();
    }

    public void scheduleCbReset() {
        CbResetBatch batch;
        synchronized (this) {
            if (this.semaphoreCbs.isEmpty()) {
                return;
            }
            batch = this.freeResetBatches.isEmpty()
                    ? new CbResetBatch()
                    : this.freeResetBatches.pop();
            for (int i = 0, n = this.semaphoreCbs.size(); i < n; i++) {
                batch.cbs.add(this.semaphoreCbs.get(i));
            }
            this.semaphoreCbs.clear();
        }
        MemoryManager.getInstance().addFrameOp(batch);
    }

    /**
     * Drains and clears pending wait semaphores & resets semaphore CBs after {@link Vulkan#waitIdle()}.
     * {@code vkDeviceWaitIdle} does not unsignal binary semaphores, so any pending binary semaphores
     * must be consumed by an empty wait-only submit before their owning command buffers are recycled.
     */
    public synchronized void clearAfterDeviceIdle() {
        if (!this.semaphores.isEmpty()) {
            var graphicsQueue = DeviceManager.getGraphicsQueue();
            if (graphicsQueue != null && graphicsQueue.vkQueue() != null) {
                try (MemoryStack stack = MemoryStack.stackPush()) {
                    int rawCount = this.semaphores.size();
                    LongBuffer waitSemaphores = stack.mallocLong(rawCount);
                    int uniqueCount = 0;
                    for (int i = 0; i < rawCount; i++) {
                        long sem = this.semaphores.getLong(i);
                        if (sem == VK_NULL_HANDLE) {
                            continue;
                        }
                        boolean duplicate = false;
                        for (int j = 0; j < uniqueCount; j++) {
                            if (waitSemaphores.get(j) == sem) {
                                duplicate = true;
                                break;
                            }
                        }
                        if (!duplicate) {
                            waitSemaphores.put(uniqueCount++, sem);
                        }
                    }

                    if (uniqueCount > 0) {
                        waitSemaphores.position(0).limit(uniqueCount);
                        IntBuffer waitDstStageMask = stack.mallocInt(uniqueCount);
                        for (int i = 0; i < uniqueCount; i++) {
                            waitDstStageMask.put(i, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                        }
                        waitDstStageMask.position(0).limit(uniqueCount);

                        VkSubmitInfo info = VkSubmitInfo.calloc(stack)
                                .sType$Default()
                                .pWaitSemaphores(waitSemaphores)
                                .waitSemaphoreCount(uniqueCount)
                                .pWaitDstStageMask(waitDstStageMask);

                        int submitRes = vkQueueSubmit(graphicsQueue.vkQueue(), info, VK_NULL_HANDLE);
                        if (submitRes != VK_SUCCESS) {
                            Initializer.LOGGER.warn(
                                    "[Synchronization] Failed to drain {} pending semaphore(s) after device idle: {}",
                                    uniqueCount, VkResult.decode(submitRes));
                        } else {
                            graphicsQueue.waitIdle();
                        }
                    }
                }
            }
            this.semaphores.clear();
        }
        for (int i = 0, n = this.semaphoreCbs.size(); i < n; i++) {
            this.semaphoreCbs.get(i).reset();
        }
        this.semaphoreCbs.clear();
    }

    public static void waitFence(long fence) {
        VkDevice device = Vulkan.getVkDevice();

        int res = vkWaitForFences(device, fence, true, VUtil.UINT64_MAX);
        Vulkan.checkFenceResult(res, "Synchronization.waitFence");
    }

    public static boolean checkFenceStatus(long fence) {
        VkDevice device = Vulkan.getVkDevice();
        return vkGetFenceStatus(device, fence) == VK_SUCCESS;
    }

}
