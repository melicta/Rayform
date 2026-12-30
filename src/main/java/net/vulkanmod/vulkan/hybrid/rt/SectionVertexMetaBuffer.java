package net.vulkanmod.vulkan.hybrid.rt;

import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;

import java.util.Arrays;

import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Per-frame device-local ({@link MemoryTypes#GPU_MEM}) metadata table indexing terrain BLAS vertex
 * slices for RT hit-attribute fetch, backed by per-frame {@link MemoryTypes#HOST_MEM} staging buffers
 * with dirty-range GPU upload (0 bytes copied in steady state).
 *
 * <p>Layout: {@code 32 bytes/slot}: {@code uint64 solidVertAddr}, {@code uint32 solidFirstVert},
 * {@code uint32 flags}, {@code int32 secX}, {@code int32 secY}, {@code int32 secZ}, {@code uint32 pad}.
 */
public final class SectionVertexMetaBuffer {

    public static final int MAX_SLOTS = SectionBlasPool.MAX_ENTRIES;
    public static final int SLOT_BYTES = 32;
    public static final int BUFFER_BYTES = MAX_SLOTS * SLOT_BYTES;
    public static final int FLAG_FAR_2X2X2 = 0x8;
    private static final int DIRTY_WORD_COUNT = MAX_SLOTS / 64;
    private static final int MAX_COPY_REGIONS = 16;
    private static final int COPY_MERGE_GAP_SLOTS = 64;

    private final long[] vertAddr = new long[MAX_SLOTS];
    private final int[] firstVert = new int[MAX_SLOTS];
    private final int[] flags = new int[MAX_SLOTS];
    private final int[] secX = new int[MAX_SLOTS];
    private final int[] secY = new int[MAX_SLOTS];
    private final int[] secZ = new int[MAX_SLOTS];
    private final int[] extraW = new int[MAX_SLOTS];
    private final int[] slotAreaIndex = new int[MAX_SLOTS];
    private final int[] slotLayer = new int[MAX_SLOTS];
    private final Int2IntOpenHashMap areaSlotHead = new Int2IntOpenHashMap(256);
    private final int[] slotAreaPrev = new int[MAX_SLOTS];
    private final int[] slotAreaNext = new int[MAX_SLOTS];
    private final int[] runStartSlots = new int[MAX_COPY_REGIONS];
    private final int[] runEndSlots = new int[MAX_COPY_REGIONS];

    private StorageBuffer[] gpuBuffers;
    private Buffer[] stagingBuffers;
    private long[][] dirtyWords;
    private boolean[] needsFullSync;
    private boolean[] hasDirtySlots;

    public SectionVertexMetaBuffer() {
        this.areaSlotHead.defaultReturnValue(-1);
        Arrays.fill(this.slotAreaIndex, -1);
        Arrays.fill(this.slotLayer, -1);
        Arrays.fill(this.slotAreaPrev, -1);
        Arrays.fill(this.slotAreaNext, -1);
    }

    public void init(int framesNum) {
        cleanUp();
        if (framesNum <= 0) {
            return;
        }
        this.gpuBuffers = new StorageBuffer[framesNum];
        this.stagingBuffers = new Buffer[framesNum];
        this.dirtyWords = new long[framesNum][DIRTY_WORD_COUNT];
        this.needsFullSync = new boolean[framesNum];
        this.hasDirtySlots = new boolean[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.gpuBuffers[i] = new StorageBuffer(
                    "Hybrid RtSectionMetaGpu_" + i,
                    BUFFER_BYTES,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    MemoryTypes.GPU_MEM
            );
            Buffer stage = new Buffer(
                    "Hybrid RtSectionMetaStage_" + i,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    MemoryTypes.HOST_MEM
            );
            stage.createBuffer(BUFFER_BYTES);
            long ptr = stage.getDataPtr();
            if (ptr != 0L) {
                MemoryUtil.memSet(ptr, 0, BUFFER_BYTES);
            }
            this.stagingBuffers[i] = stage;
            this.needsFullSync[i] = true;
            this.hasDirtySlots[i] = true;
        }
    }

    public void recreateForFrames(int framesNum) {
        init(framesNum);
    }

    public void updateSlot(int slot, long vertAddr, int firstVert, int flags, int secX, int secY, int secZ) {
        updateSlotWithArea(slot, -1, -1, vertAddr, firstVert, flags, secX, secY, secZ);
    }

    public void updateSlotWithArea(
            int slot,
            int areaIndex,
            int layer,
            long vertAddr,
            int firstVert,
            int flags,
            int secX,
            int secY,
            int secZ
    ) {
        updateSlotWithAreaAndExtra(slot, areaIndex, layer, vertAddr, firstVert, flags, secX, secY, secZ, 0);
    }

    public void updateSlotWithAreaAndExtra(
            int slot,
            int areaIndex,
            int layer,
            long vertAddr,
            int firstVert,
            int flags,
            int secX,
            int secY,
            int secZ,
            int extraW
    ) {
        if (slot < 0 || slot >= MAX_SLOTS) {
            return;
        }
        this.vertAddr[slot] = vertAddr;
        this.firstVert[slot] = firstVert;
        this.flags[slot] = flags;
        this.secX[slot] = secX;
        this.secY[slot] = secY;
        this.secZ[slot] = secZ;
        this.extraW[slot] = extraW;
        setSlotArea(slot, areaIndex);
        this.slotLayer[slot] = layer;
        markDirtyAllFrames(slot);
    }

    /**
     * Stores overflow sub-section vertex offsets ({@code firstVert[5..7]}) for a 2x2x2 far BLAS
     * with 6..8 populated sub-sections. Leaves {@code slotAreaIndex = -1, slotLayer = -1} so
     * {@link #updateAreaBufferAddress} never overwrites the packed integer offsets.
     */
    public void updateFarOverflowSlot(int slot, int firstVert5, int firstVert6, int firstVert7) {
        if (slot < 0 || slot >= MAX_SLOTS) {
            return;
        }
        long packed56 = (firstVert5 & 0xFFFFFFFFL) | ((firstVert6 & 0xFFFFFFFFL) << 32);
        this.vertAddr[slot] = packed56;
        this.firstVert[slot] = firstVert7;
        this.flags[slot] = 0;
        this.secX[slot] = 0;
        this.secY[slot] = 0;
        this.secZ[slot] = 0;
        this.extraW[slot] = 0;
        setSlotArea(slot, -1);
        this.slotLayer[slot] = -1;
        markDirtyAllFrames(slot);
    }

    public void updateAreaBufferAddress(int areaIndex, int layer, long newVertAddr) {
        if (areaIndex < 0) {
            return;
        }
        for (int slot = this.areaSlotHead.get(areaIndex); slot >= 0; slot = this.slotAreaNext[slot]) {
            if (this.slotLayer[slot] == layer) {
                this.vertAddr[slot] = newVertAddr;
                markDirtyAllFrames(slot);
            }
        }
    }

    public void updateLayerBufferAddress(int layer, long newVertAddr) {
        for (int slot = 0; slot < MAX_SLOTS; slot++) {
            if (this.slotLayer[slot] == layer) {
                this.vertAddr[slot] = newVertAddr;
                markDirtyAllFrames(slot);
            }
        }
    }

    public void clearSlot(int slot) {
        if (slot < 0 || slot >= MAX_SLOTS) {
            return;
        }
        this.vertAddr[slot] = 0L;
        this.firstVert[slot] = 0;
        this.flags[slot] = 0;
        this.secX[slot] = 0;
        this.secY[slot] = 0;
        this.secZ[slot] = 0;
        this.extraW[slot] = 0;
        setSlotArea(slot, -1);
        this.slotLayer[slot] = -1;
        markDirtyAllFrames(slot);
    }

    public void clearAll() {
        Arrays.fill(this.vertAddr, 0L);
        Arrays.fill(this.firstVert, 0);
        Arrays.fill(this.flags, 0);
        Arrays.fill(this.secX, 0);
        Arrays.fill(this.secY, 0);
        Arrays.fill(this.secZ, 0);
        Arrays.fill(this.extraW, 0);
        Arrays.fill(this.slotAreaIndex, -1);
        Arrays.fill(this.slotLayer, -1);
        this.areaSlotHead.clear();
        Arrays.fill(this.slotAreaPrev, -1);
        Arrays.fill(this.slotAreaNext, -1);
        if (this.needsFullSync != null) {
            Arrays.fill(this.needsFullSync, true);
        }
        if (this.hasDirtySlots != null) {
            Arrays.fill(this.hasDirtySlots, true);
        }
        if (this.dirtyWords != null) {
            for (long[] words : this.dirtyWords) {
                Arrays.fill(words, 0L);
            }
        }
    }

    /**
     * Uploads dirty metadata slots from the per-frame {@code HOST_MEM} staging buffer into the
     * per-frame {@code GPU_MEM} storage buffer via {@code vkCmdCopyBuffer} + Sync2 buffer barrier.
     * Performs zero copies and zero barriers when no slots changed since this frame slot's last upload.
     */
    public void uploadIfDirty(VkCommandBuffer cmd, int frameIndex) {
        if (cmd == null || this.gpuBuffers == null || this.stagingBuffers == null
                || frameIndex < 0 || frameIndex >= this.gpuBuffers.length) {
            return;
        }
        if (!this.needsFullSync[frameIndex] && !this.hasDirtySlots[frameIndex]) {
            return;
        }
        StorageBuffer gpuBuf = this.gpuBuffers[frameIndex];
        Buffer stageBuf = this.stagingBuffers[frameIndex];
        if (gpuBuf == null || stageBuf == null) {
            return;
        }
        long basePtr = stageBuf.getDataPtr();
        if (basePtr == 0L) {
            return;
        }

        int minSlot;
        int maxSlot;
        int runCount;
        if (this.needsFullSync[frameIndex]) {
            for (int slot = 0; slot < MAX_SLOTS; slot++) {
                writeSlot(basePtr, slot);
            }
            this.needsFullSync[frameIndex] = false;
            this.hasDirtySlots[frameIndex] = false;
            Arrays.fill(this.dirtyWords[frameIndex], 0L);
            minSlot = 0;
            maxSlot = MAX_SLOTS - 1;
            this.runStartSlots[0] = 0;
            this.runEndSlots[0] = MAX_SLOTS - 1;
            runCount = 1;
        } else {
            long[] words = this.dirtyWords[frameIndex];
            minSlot = MAX_SLOTS;
            maxSlot = -1;
            runCount = 0;
            boolean overflowedRuns = false;
            for (int w = 0; w < DIRTY_WORD_COUNT; w++) {
                long bits = words[w];
                if (bits == 0L) {
                    continue;
                }
                int baseSlot = w << 6;
                while (bits != 0L) {
                    int tz = Long.numberOfTrailingZeros(bits);
                    int slot = baseSlot + tz;
                    writeSlot(basePtr, slot);
                    if (slot < minSlot) {
                        minSlot = slot;
                    }
                    if (slot > maxSlot) {
                        maxSlot = slot;
                    }
                    if (!overflowedRuns) {
                        if (runCount == 0) {
                            this.runStartSlots[0] = slot;
                            this.runEndSlots[0] = slot;
                            runCount = 1;
                        } else if (slot - this.runEndSlots[runCount - 1] - 1 <= COPY_MERGE_GAP_SLOTS) {
                            this.runEndSlots[runCount - 1] = slot;
                        } else if (runCount < MAX_COPY_REGIONS) {
                            this.runStartSlots[runCount] = slot;
                            this.runEndSlots[runCount] = slot;
                            runCount++;
                        } else {
                            overflowedRuns = true;
                        }
                    }
                    bits &= bits - 1L;
                }
                words[w] = 0L;
            }
            this.hasDirtySlots[frameIndex] = false;
            if (minSlot > maxSlot) {
                return;
            }
            if (overflowedRuns) {
                this.runStartSlots[0] = minSlot;
                this.runEndSlots[0] = maxSlot;
                runCount = 1;
            }
        }

        long barrierOffset = (long) minSlot * SLOT_BYTES;
        long barrierSize = (long) (maxSlot - minSlot + 1) * SLOT_BYTES;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCopy.Buffer copyRegions = VkBufferCopy.calloc(runCount, stack);
            for (int r = 0; r < runCount; r++) {
                long offset = (long) this.runStartSlots[r] * SLOT_BYTES;
                long size = (long) (this.runEndSlots[r] - this.runStartSlots[r] + 1) * SLOT_BYTES;
                copyRegions.get(r)
                        .srcOffset(offset)
                        .dstOffset(offset)
                        .size(size);
            }
            vkCmdCopyBuffer(cmd, stageBuf.getId(), gpuBuf.getId(), copyRegions);

            VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
            barrier.get(0)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR
                            | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(gpuBuf.getId())
                    .offset(barrierOffset)
                    .size(barrierSize);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pBufferMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }
    }

    public StorageBuffer getBuffer(int frameIndex) {
        if (this.gpuBuffers == null || frameIndex < 0 || frameIndex >= this.gpuBuffers.length) {
            return null;
        }
        return this.gpuBuffers[frameIndex];
    }

    public void cleanUp() {
        if (this.gpuBuffers != null) {
            for (StorageBuffer buf : this.gpuBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.gpuBuffers = null;
        }
        if (this.stagingBuffers != null) {
            for (Buffer buf : this.stagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.stagingBuffers = null;
        }
        this.dirtyWords = null;
        this.needsFullSync = null;
        this.hasDirtySlots = null;
    }

    private void setSlotArea(int slot, int newAreaIndex) {
        int oldArea = this.slotAreaIndex[slot];
        if (oldArea == newAreaIndex) {
            return;
        }
        if (oldArea >= 0) {
            int prev = this.slotAreaPrev[slot];
            int next = this.slotAreaNext[slot];
            if (prev >= 0) {
                this.slotAreaNext[prev] = next;
            } else if (this.areaSlotHead.get(oldArea) == slot) {
                if (next >= 0) {
                    this.areaSlotHead.put(oldArea, next);
                } else {
                    this.areaSlotHead.remove(oldArea);
                }
            }
            if (next >= 0) {
                this.slotAreaPrev[next] = prev;
            }
            this.slotAreaPrev[slot] = -1;
            this.slotAreaNext[slot] = -1;
        }
        this.slotAreaIndex[slot] = newAreaIndex;
        if (newAreaIndex >= 0) {
            int head = this.areaSlotHead.get(newAreaIndex);
            this.slotAreaPrev[slot] = -1;
            this.slotAreaNext[slot] = head;
            if (head >= 0) {
                this.slotAreaPrev[head] = slot;
            }
            this.areaSlotHead.put(newAreaIndex, slot);
        }
    }

    private void markDirtyAllFrames(int slot) {
        if (this.dirtyWords == null) {
            return;
        }
        int wordIdx = slot >>> 6;
        long bit = 1L << (slot & 63);
        for (int i = 0; i < this.dirtyWords.length; i++) {
            this.hasDirtySlots[i] = true;
            if (!this.needsFullSync[i]) {
                this.dirtyWords[i][wordIdx] |= bit;
            }
        }
    }

    private void writeSlot(long basePtr, int slot) {
        long ptr = basePtr + (long) slot * SLOT_BYTES;
        MemoryUtil.memPutLong(ptr + 0L, this.vertAddr[slot]);
        MemoryUtil.memPutInt(ptr + 8L, this.firstVert[slot]);
        MemoryUtil.memPutInt(ptr + 12L, this.flags[slot]);
        MemoryUtil.memPutInt(ptr + 16L, this.secX[slot]);
        MemoryUtil.memPutInt(ptr + 20L, this.secY[slot]);
        MemoryUtil.memPutInt(ptr + 24L, this.secZ[slot]);
        MemoryUtil.memPutInt(ptr + 28L, this.extraW[slot]);
    }
}
