package net.vulkanmod.vulkan.memory;

import it.unimi.dsi.fastutil.ints.IntArrayList;
import it.unimi.dsi.fastutil.longs.Long2ReferenceOpenHashMap;
import it.unimi.dsi.fastutil.longs.LongOpenHashSet;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.buffer.AreaBuffer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.queue.Queue;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.VkResult;
import org.apache.commons.lang3.Validate;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.util.vma.VmaBudget;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkImageCreateInfo;

import java.nio.LongBuffer;
import java.util.ArrayDeque;
import java.util.function.Consumer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.util.vma.Vma.*;
import static org.lwjgl.vulkan.VK10.*;

public class MemoryManager {
    private static final boolean DEBUG = false;
    public static final long BYTES_IN_MB = 1024 * 1024;

    private static MemoryManager INSTANCE;
    private static final long ALLOCATOR = Vulkan.getAllocator();

    private static final Long2ReferenceOpenHashMap<Buffer> buffers = new Long2ReferenceOpenHashMap<>();
    private static final Long2ReferenceOpenHashMap<VulkanImage> images = new Long2ReferenceOpenHashMap<>();
    private static final LongOpenHashSet mappedAllocations = new LongOpenHashSet();

    static int Frames;

    private static long deviceMemory = 0;
    private static long nativeMemory = 0;

    private int currentFrame = 0;

    private static final long FRAME_DRAIN_BUDGET_NS = 600_000L;
    private static final int MAX_OPS_PER_FRAME = 64;
    private static final int MAX_BUFFERS_PER_FRAME = 24;
    private static final int MAX_IMAGES_PER_FRAME = 8;
    private static final int MAX_SEGMENTS_PER_FRAME = 64;
    private static final int BACKLOG_SAFETY_THRESHOLD = 2048;

    private final ObjectArrayList<Buffer.BufferInfo>[] freeableBuffers = new ObjectArrayList[Frames];
    private final ObjectArrayList<VulkanImage>[] freeableImages = new ObjectArrayList[Frames];

    private final ObjectArrayList<Runnable>[] frameOps = new ObjectArrayList[Frames];
    private final ObjectArrayList<AreaBuffer>[] segmentBuffersToFree = new ObjectArrayList[Frames];
    private final IntArrayList[] segmentOffsetsToFree = new IntArrayList[Frames];

    // Reusable FIFO queues holding items whose in-flight frame fence has already completed.
    // Drained in strict FIFO order under a per-frame CPU time budget to prevent chunk-area
    // destruction bursts from stalling the render thread in the Vulkan driver.
    private final ArrayDeque<Buffer.BufferInfo> readyBuffers = new ArrayDeque<>(256);
    private final ArrayDeque<VulkanImage> readyImages = new ArrayDeque<>(64);
    private final ArrayDeque<Runnable> readyOps = new ArrayDeque<>(1024);
    // Primitive parallel power-of-2 ring for ready segment frees (zero Pair/Integer boxing).
    private AreaBuffer[] readySegmentBuffers = new AreaBuffer[256];
    private int[] readySegmentOffsets = new int[256];
    private int readySegmentHead = 0;
    private int readySegmentCount = 0;

    //debug
    private ObjectArrayList<StackTraceElement[]>[] stackTraces;

    public static MemoryManager getInstance() {
        return INSTANCE;
    }

    public static void createInstance(int frames) {
        Frames = frames;

        INSTANCE = new MemoryManager();
    }

    MemoryManager() {
        for (int i = 0; i < Frames; ++i) {
            this.freeableBuffers[i] = new ObjectArrayList<>();
            this.freeableImages[i] = new ObjectArrayList<>();

            this.frameOps[i] = new ObjectArrayList<>();
            this.segmentBuffersToFree[i] = new ObjectArrayList<>();
            this.segmentOffsetsToFree[i] = new IntArrayList();
        }

        if (DEBUG) {
            this.stackTraces = new ObjectArrayList[Frames];
            for (int i = 0; i < Frames; ++i) {
                this.stackTraces[i] = new ObjectArrayList<>();
            }
        }
    }

    public synchronized void initFrame(int frame) {
        this.setCurrentFrame(frame);
        this.enqueueFrameSlot(frame);

        // Always drain ready segment frees unconditionally outside the 600 us Vulkan driver
        // destruction budget: AreaBuffer.setSegmentFree() is pure CPU linked-list pointer
        // coalescing (~50 ns/segment, zero Vulkan API calls). Starving it causes AreaBuffer
        // fragmentation and cascading buffer reallocations.
        this.drainAllReadySegments();

        int totalBacklog = this.getReadyBacklogSize();
        if (totalBacklog == 0) {
            return;
        }

        int capScale = 1;
        if (totalBacklog > BACKLOG_SAFETY_THRESHOLD * 2) {
            capScale = 4;
        } else if (totalBacklog > BACKLOG_SAFETY_THRESHOLD) {
            capScale = 2;
        }

        long deadlineNs = System.nanoTime() + (FRAME_DRAIN_BUDGET_NS * capScale);

        // Drain in strict FIFO order, running readyOps (e.g. vkDestroyFramebuffer,
        // vkDestroyAccelerationStructureKHR, and ordered AS+buffer teardown ops) to completion
        // BEFORE destroying any readyBuffers or readyImages so Vulkan destruction order holds.
        // Share totalDrained across stages so once >=1 item has drained we respect deadlineNs.
        int totalDrained = 0;
        totalDrained += this.drainReadyOps(MAX_OPS_PER_FRAME * capScale, deadlineNs, totalDrained);
        if (this.readyOps.isEmpty()) {
            totalDrained += this.drainReadyBuffers(MAX_BUFFERS_PER_FRAME * capScale, deadlineNs, totalDrained);
            totalDrained += this.drainReadyImages(MAX_IMAGES_PER_FRAME * capScale, deadlineNs, totalDrained);
        }
    }

    public void setCurrentFrame(int frame) {
        Validate.isTrue(frame < Frames, "Out of bounds frame index");
        this.currentFrame = frame;
    }

    public synchronized void freeAllBuffers() {
        // Move all frame slots into the FIFO ready queues and drain 100% unconditionally.
        // Loop in case a frameOp enqueues follow-up teardown work during world exit / shutdown.
        for (int pass = 0; pass < 8; pass++) {
            for (int frame = 0; frame < Frames; ++frame) {
                this.enqueueFrameSlot(frame);
            }
            if (this.getReadyBacklogSize() == 0) {
                break;
            }
            this.drainAllReadyOps();
            this.drainAllReadyBuffers();
            this.drainAllReadyImages();
            this.drainAllReadySegments();
        }

//        buffers.values().forEach(buffer -> freeBuffer(buffer.getId(), buffer.getAllocation()));
//        images.values().forEach(image -> image.doFree(this));
    }

    private int getReadyBacklogSize() {
        return this.readyOps.size()
                + this.readyBuffers.size()
                + this.readyImages.size()
                + this.readySegmentCount;
    }

    private void enqueueReadySegment(AreaBuffer areaBuffer, int offset) {
        int cap = this.readySegmentBuffers.length;
        if (this.readySegmentCount == cap) {
            int newCap = cap << 1;
            AreaBuffer[] newBufs = new AreaBuffer[newCap];
            int[] newOffs = new int[newCap];
            int tailLen = cap - this.readySegmentHead;
            System.arraycopy(this.readySegmentBuffers, this.readySegmentHead, newBufs, 0, tailLen);
            System.arraycopy(this.readySegmentBuffers, 0, newBufs, tailLen, this.readySegmentHead);
            System.arraycopy(this.readySegmentOffsets, this.readySegmentHead, newOffs, 0, tailLen);
            System.arraycopy(this.readySegmentOffsets, 0, newOffs, tailLen, this.readySegmentHead);
            this.readySegmentBuffers = newBufs;
            this.readySegmentOffsets = newOffs;
            this.readySegmentHead = 0;
            cap = newCap;
        }
        int writeIdx = (this.readySegmentHead + this.readySegmentCount) & (cap - 1);
        this.readySegmentBuffers[writeIdx] = areaBuffer;
        this.readySegmentOffsets[writeIdx] = offset;
        this.readySegmentCount++;
    }

    private void enqueueFrameSlot(int frame) {
        ObjectArrayList<Runnable> ops = this.frameOps[frame];
        for (int i = 0, n = ops.size(); i < n; i++) {
            this.readyOps.addLast(ops.get(i));
        }
        ops.clear();

        ObjectArrayList<Buffer.BufferInfo> bufs = this.freeableBuffers[frame];
        for (int i = 0, n = bufs.size(); i < n; i++) {
            this.readyBuffers.addLast(bufs.get(i));
        }
        bufs.clear();
        if (DEBUG && this.stackTraces != null) {
            this.stackTraces[frame].clear();
        }

        ObjectArrayList<VulkanImage> imgs = this.freeableImages[frame];
        for (int i = 0, n = imgs.size(); i < n; i++) {
            this.readyImages.addLast(imgs.get(i));
        }
        imgs.clear();

        ObjectArrayList<AreaBuffer> segBufs = this.segmentBuffersToFree[frame];
        IntArrayList segOffs = this.segmentOffsetsToFree[frame];
        for (int i = 0, n = segBufs.size(); i < n; i++) {
            this.enqueueReadySegment(segBufs.get(i), segOffs.getInt(i));
        }
        segBufs.clear();
        segOffs.clear();
    }

    private int drainReadyOps(int maxCount, long deadlineNs, int totalDrained) {
        int drained = 0;
        while (drained < maxCount && !this.readyOps.isEmpty()) {
            if ((totalDrained + drained) > 0 && System.nanoTime() >= deadlineNs) {
                break;
            }
            Runnable op = this.readyOps.pollFirst();
            drained++;
            if (op != null) {
                op.run();
            }
        }
        return drained;
    }

    private int drainReadyBuffers(int maxCount, long deadlineNs, int totalDrained) {
        int drained = 0;
        while (drained < maxCount && !this.readyBuffers.isEmpty()) {
            if ((totalDrained + drained) > 0 && System.nanoTime() >= deadlineNs) {
                break;
            }
            Buffer.BufferInfo bufferInfo = this.readyBuffers.pollFirst();
            drained++;
            if (bufferInfo != null) {
                freeBuffer(bufferInfo);
            }
        }
        return drained;
    }

    private int drainReadyImages(int maxCount, long deadlineNs, int totalDrained) {
        int drained = 0;
        while (drained < maxCount && !this.readyImages.isEmpty()) {
            if ((totalDrained + drained) > 0 && System.nanoTime() >= deadlineNs) {
                break;
            }
            VulkanImage image = this.readyImages.pollFirst();
            drained++;
            if (image != null) {
                image.doFree();
            }
        }
        return drained;
    }

    private int drainReadySegments(int maxCount, long deadlineNs, int totalDrained) {
        int drained = 0;
        while (drained < maxCount && this.readySegmentCount > 0) {
            if ((totalDrained + drained) > 0 && System.nanoTime() >= deadlineNs) {
                break;
            }
            int head = this.readySegmentHead;
            AreaBuffer areaBuffer = this.readySegmentBuffers[head];
            int offset = this.readySegmentOffsets[head];
            this.readySegmentBuffers[head] = null;
            this.readySegmentHead = (head + 1) & (this.readySegmentBuffers.length - 1);
            this.readySegmentCount--;
            drained++;
            if (areaBuffer != null) {
                areaBuffer.setSegmentFree(offset);
            }
        }
        return drained;
    }

    private void drainAllReadyOps() {
        while (!this.readyOps.isEmpty()) {
            Runnable op = this.readyOps.pollFirst();
            if (op != null) {
                op.run();
            }
        }
    }

    private void drainAllReadyBuffers() {
        while (!this.readyBuffers.isEmpty()) {
            Buffer.BufferInfo bufferInfo = this.readyBuffers.pollFirst();
            if (bufferInfo != null) {
                freeBuffer(bufferInfo);
            }
        }
    }

    private void drainAllReadyImages() {
        while (!this.readyImages.isEmpty()) {
            VulkanImage image = this.readyImages.pollFirst();
            if (image != null) {
                image.doFree();
            }
        }
    }

    private void drainAllReadySegments() {
        while (this.readySegmentCount > 0) {
            int head = this.readySegmentHead;
            AreaBuffer areaBuffer = this.readySegmentBuffers[head];
            int offset = this.readySegmentOffsets[head];
            this.readySegmentBuffers[head] = null;
            this.readySegmentHead = (head + 1) & (this.readySegmentBuffers.length - 1);
            this.readySegmentCount--;
            if (areaBuffer != null) {
                areaBuffer.setSegmentFree(offset);
            }
        }
        this.readySegmentHead = 0;
    }

    public void createBuffer(long size, int usage, int properties, LongBuffer pBuffer, PointerBuffer pBufferMemory) {
        createBuffer(size, usage, properties, false, pBuffer, pBufferMemory);
    }

    public void createBuffer(long size, int usage, int properties, boolean concurrentSharing, LongBuffer pBuffer, PointerBuffer pBufferMemory) {
        try (MemoryStack stack = stackPush()) {

            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack);
            bufferInfo.sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
            bufferInfo.size(size);
            bufferInfo.usage(usage);
            if (concurrentSharing) {
                Queue.QueueFamilyIndices qf = Queue.getQueueFamilies();
                int f0 = qf.graphicsFamily;
                int f1 = qf.computeFamily;
                int f2 = qf.transferFamily;
                int count = 0;
                int u0 = -1;
                int u1 = -1;
                int u2 = -1;
                if (f0 >= 0) {
                    u0 = f0;
                    count = 1;
                }
                if (f1 >= 0 && f1 != u0) {
                    if (count == 0) u0 = f1;
                    else u1 = f1;
                    count++;
                }
                if (f2 >= 0 && f2 != u0 && f2 != u1) {
                    if (count == 0) u0 = f2;
                    else if (count == 1) u1 = f2;
                    else u2 = f2;
                    count++;
                }
                if (count == 2) {
                    bufferInfo.sharingMode(VK_SHARING_MODE_CONCURRENT);
                    bufferInfo.pQueueFamilyIndices(stack.ints(u0, u1));
                } else if (count == 3) {
                    bufferInfo.sharingMode(VK_SHARING_MODE_CONCURRENT);
                    bufferInfo.pQueueFamilyIndices(stack.ints(u0, u1, u2));
                }
            }

            VmaAllocationCreateInfo allocationInfo = VmaAllocationCreateInfo.calloc(stack);
            allocationInfo.requiredFlags(properties);

            int result = vmaCreateBuffer(ALLOCATOR, bufferInfo, allocationInfo, pBuffer, pBufferMemory, null);
            if (result != VK_SUCCESS) {
                Initializer.LOGGER.info(String.format("Failed to create buffer with size: %.3f MB", ((float) size / BYTES_IN_MB)));
                Initializer.LOGGER.info(String.format("Tracked Device Memory used: %d/%d MB", getAllocatedDeviceMemoryMB(), getDeviceMemoryMB()));
                Initializer.LOGGER.info(getHeapStats());

                throw new RuntimeException("Failed to create buffer: %s".formatted(VkResult.decode(result)));
            }

        }
    }

    public synchronized void createBuffer(Buffer buffer, long size, int usage, int properties) {
        try (MemoryStack stack = stackPush()) {
            LongBuffer pBuffer = stack.mallocLong(1);
            PointerBuffer pAllocation = stack.pointers(VK_NULL_HANDLE);

            this.createBuffer(size, usage, properties, buffer.isConcurrentComputeSharing(), pBuffer, pAllocation);

            buffer.setId(pBuffer.get(0));
            buffer.setAllocation(pAllocation.get(0));
            buffer.setBufferSize(size);

            synchronized (MemoryManager.class) {
                if ((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    deviceMemory += size;
                }
                else {
                    nativeMemory += size;
                }

                buffers.putIfAbsent(buffer.getId(), buffer);
            }
        }
    }

    public void createImage(int width, int height, int arrayLayers, int mipLevels,
                            int format, int tiling, int usage, int flags,
                            int memProperties,
                            LongBuffer pTextureImage, PointerBuffer pTextureImageMemory) {
        createImage(width, height, 1, arrayLayers, mipLevels, format, tiling, usage, flags, memProperties, pTextureImage, pTextureImageMemory);
    }

    public void createImage(int width, int height, int depth, int arrayLayers, int mipLevels,
                            int format, int tiling, int usage, int flags,
                            int memProperties,
                            LongBuffer pTextureImage, PointerBuffer pTextureImageMemory) {
        try (MemoryStack stack = stackPush()) {
            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack);
            imageInfo.sType(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
            imageInfo.imageType(depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D);
            imageInfo.extent().width(width);
            imageInfo.extent().height(height);
            imageInfo.extent().depth(depth);
            imageInfo.mipLevels(mipLevels);
            imageInfo.arrayLayers(arrayLayers);
            imageInfo.format(format);
            imageInfo.tiling(tiling);
            imageInfo.initialLayout(VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.usage(usage);
            imageInfo.samples(VK_SAMPLE_COUNT_1_BIT);
            imageInfo.flags(flags);
//            imageInfo.sharingMode(VK_SHARING_MODE_CONCURRENT);
            imageInfo.pQueueFamilyIndices(
                    stack.ints(Queue.getQueueFamilies().graphicsFamily, Queue.getQueueFamilies().computeFamily));

            VmaAllocationCreateInfo allocationInfo = VmaAllocationCreateInfo.calloc(stack);
            allocationInfo.requiredFlags(memProperties);

            int result = vmaCreateImage(ALLOCATOR, imageInfo, allocationInfo, pTextureImage, pTextureImageMemory, null);
            if (result != VK_SUCCESS) {
                Initializer.LOGGER.info(String.format("Failed to create image with size: %dx%dx%d", width, height, depth));

                throw new RuntimeException("Failed to create image: %s".formatted(VkResult.decode(result)));
            }

        }
    }

    public static synchronized void addImage(VulkanImage image) {
        images.putIfAbsent(image.getId(), image);

        deviceMemory += image.size;
    }

    public static void MapAndCopy(long allocation, Consumer<PointerBuffer> consumer) {
        try (MemoryStack stack = stackPush()) {
            PointerBuffer data = stack.mallocPointer(1);

            vmaMapMemory(ALLOCATOR, allocation, data);
            consumer.accept(data);
            vmaUnmapMemory(ALLOCATOR, allocation);
        }
    }

    public long mapPointer(long allocation) {
        try (MemoryStack stack = stackPush()) {
            PointerBuffer data = stack.mallocPointer(1);
            int res = vmaMapMemory(ALLOCATOR, allocation, data);
            if (res != VK_SUCCESS) {
                throw new RuntimeException("Failed to map VMA allocation: " + VkResult.decode(res));
            }
            synchronized (MemoryManager.class) {
                mappedAllocations.add(allocation);
            }
            return data.get(0);
        }
    }

    public static synchronized void freeBuffer(long buffer, long allocation) {
        if (buffer == VK_NULL_HANDLE && allocation == VK_NULL_HANDLE) {
            return;
        }
        if (allocation != VK_NULL_HANDLE && mappedAllocations.remove(allocation)) {
            vmaUnmapMemory(ALLOCATOR, allocation);
        }
        vmaDestroyBuffer(ALLOCATOR, buffer, allocation);

        Buffer removed = buffers.remove(buffer);
        if (removed != null) {
            if (removed.type.getType() == MemoryType.Type.DEVICE_LOCAL) {
                deviceMemory -= removed.getBufferSize();
            } else {
                nativeMemory -= removed.getBufferSize();
            }
        }
    }

    private static synchronized void freeBuffer(Buffer.BufferInfo bufferInfo) {
        if (bufferInfo.allocation() != VK_NULL_HANDLE && mappedAllocations.remove(bufferInfo.allocation())) {
            vmaUnmapMemory(ALLOCATOR, bufferInfo.allocation());
        }
        vmaDestroyBuffer(ALLOCATOR, bufferInfo.id(), bufferInfo.allocation());

        if (bufferInfo.type() == MemoryType.Type.DEVICE_LOCAL) {
            deviceMemory -= bufferInfo.bufferSize();
        }
        else {
            nativeMemory -= bufferInfo.bufferSize();
        }

        buffers.remove(bufferInfo.id());
    }

    public static synchronized void freeImage(long imageId, long allocation) {
        if (imageId == VK_NULL_HANDLE && allocation == VK_NULL_HANDLE) {
            return;
        }
        vmaDestroyImage(ALLOCATOR, imageId, allocation);

        VulkanImage image = images.remove(imageId);
        if (image != null) {
            deviceMemory -= image.size;
        }
    }

    public synchronized void addToFreeable(Buffer buffer) {
        Buffer.BufferInfo bufferInfo = buffer.getBufferInfo();

        checkBuffer(bufferInfo);

        freeableBuffers[currentFrame].add(bufferInfo);

        if (DEBUG)
            stackTraces[currentFrame].add(new Throwable().getStackTrace());
    }

    public synchronized void addToFreeable(VulkanImage image) {
        freeableImages[currentFrame].add(image);
    }

    public synchronized void addFrameOp(Runnable runnable) {
        this.frameOps[currentFrame].add(runnable);
    }

    public synchronized void doFrameOps(int frame) {
        ObjectArrayList<Runnable> ops = this.frameOps[frame];
        for (int i = 0, n = ops.size(); i < n; i++) {
            Runnable runnable = ops.get(i);
            if (runnable != null) {
                runnable.run();
            }
        }

        ops.clear();
    }

    private void checkBuffer(Buffer.BufferInfo bufferInfo) {
        if (buffers.get(bufferInfo.id()) == null) {
            throw new RuntimeException("trying to free not present buffer");
        }
    }

    public synchronized void addToFreeSegment(AreaBuffer areaBuffer, int offset) {
        if (areaBuffer == null) {
            return;
        }
        this.segmentBuffersToFree[this.currentFrame].add(areaBuffer);
        this.segmentOffsetsToFree[this.currentFrame].add(offset);
    }

    public int getNativeMemoryMB() {
        return bytesInMb(nativeMemory);
    }

    public int getAllocatedDeviceMemoryMB() {
        return bytesInMb(deviceMemory);
    }

    public int getDeviceMemoryMB() {
        return bytesInMb(MemoryTypes.GPU_MEM.vkMemoryHeap.size());
    }

    int bytesInMb(long bytes) {
        return (int) (bytes / BYTES_IN_MB);
    }

    public static final class VramStats {
        public int usageMB;
        public int budgetMB;
        public int vmaAllocatedMB;
        public int heapTotalMB;
        public int nativeMB;
        public boolean exactBudget;
    }

    public void readVramStats(VramStats out) {
        if (out == null) {
            return;
        }
        out.vmaAllocatedMB = getAllocatedDeviceMemoryMB();
        out.nativeMB = getNativeMemoryMB();
        out.exactBudget = DeviceManager.memoryBudgetSupported;
        if (MemoryTypes.GPU_MEM == null || DeviceManager.memoryProperties() == null || ALLOCATOR == 0L) {
            out.heapTotalMB = 0;
            out.usageMB = out.vmaAllocatedMB;
            out.budgetMB = 0;
            return;
        }
        out.heapTotalMB = getDeviceMemoryMB();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int heapCount = DeviceManager.memoryProperties().memoryHeapCount();
            int heapIdx = MemoryTypes.GPU_MEM.vkMemoryType.heapIndex();
            if (heapIdx < 0 || heapIdx >= heapCount) {
                out.usageMB = out.vmaAllocatedMB;
                out.budgetMB = out.heapTotalMB;
                return;
            }
            VmaBudget.Buffer vmaBudgets = VmaBudget.calloc(heapCount, stack);
            vmaGetHeapBudgets(ALLOCATOR, vmaBudgets);
            VmaBudget vmaBudget = vmaBudgets.get(heapIdx);
            out.usageMB = bytesInMb(vmaBudget.usage());
            out.budgetMB = bytesInMb(vmaBudget.budget());
        }
    }

    public String getHeapStats() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VmaBudget.Buffer vmaBudgets = VmaBudget.calloc(DeviceManager.memoryProperties().memoryHeapCount(), stack);

            vmaGetHeapBudgets(ALLOCATOR, vmaBudgets);

            VmaBudget vmaBudget = vmaBudgets.get(MemoryTypes.GPU_MEM.vkMemoryType.heapIndex());
            long usage = vmaBudget.usage();
            long budget = vmaBudget.budget();

            return String.format("Device Memory Heap Usage: %d/%dMB", bytesInMb(usage), bytesInMb(budget));
        }
    }
}
