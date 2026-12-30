package net.vulkanmod.render.engine;

import com.mojang.blaze3d.buffers.GpuBuffer;

import java.nio.ByteBuffer;
import java.util.function.Supplier;
import net.fabricmc.api.EnvType;
import net.fabricmc.api.Environment;
import net.vulkanmod.vulkan.memory.MemoryManager;
import net.vulkanmod.vulkan.memory.MemoryType;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryUtil;

import static org.lwjgl.vulkan.VK10.*;

@Environment(EnvType.CLIENT)
public class VkGpuBuffer extends GpuBuffer {
    private static final long CPU_SHADOW_MAX_BYTES = 4096L;

    protected boolean closed;
    @Nullable protected final Supplier<String> label;

    Buffer buffer;

    int offset;

    @Nullable private ByteBuffer cpuShadow;
    private long cpuShadowPtr;

    protected VkGpuBuffer(VkDebugLabel debugLabel, @Nullable Supplier<String> supplier, int usage, long size) {
        super(usage, size);
        this.label = supplier;

        int vkUsage = 0;
        if ((usage & GpuBuffer.USAGE_COPY_SRC) != 0) {
            vkUsage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        }
        if ((usage & GpuBuffer.USAGE_COPY_DST) != 0) {
            vkUsage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        }
        if ((usage & GpuBuffer.USAGE_VERTEX) != 0) {
            vkUsage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        }
        if ((usage & GpuBuffer.USAGE_INDEX) != 0) {
            vkUsage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        }
        if ((usage & GpuBuffer.USAGE_UNIFORM) != 0) {
            vkUsage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        }
        if ((usage & GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER) != 0) {
            vkUsage |= VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
        }

        boolean mapRead = (usage & GpuBuffer.USAGE_MAP_READ) != 0;
        boolean mappable = mapRead |
                           (usage & GpuBuffer.USAGE_MAP_WRITE) != 0 |
                           (usage & GpuBuffer.USAGE_HINT_CLIENT_STORAGE) != 0;

        MemoryType memoryType = mapRead
                ? (MemoryTypes.HOST_CACHED_MEM != null ? MemoryTypes.HOST_CACHED_MEM : MemoryTypes.HOST_MEM)
                : (mappable ? MemoryTypes.HOST_MEM : MemoryTypes.GPU_MEM);

        String label = supplier != null ? supplier.get() : null;
        this.buffer = new Buffer(label, vkUsage, memoryType);
        this.buffer.createBuffer(this.size());

        // Small non-mappable uniform buffers updated via writeToBuffer (e.g. MC's single-buffered
        // Projection, Lighting, and Globals UBOs) would otherwise race across frames on the async
        // transfer queue and overwrite earlier draws within the same frame. Shadow them on CPU so
        // each draw snapshots exact current bytes into the per-frame dynamic UniformBuffer.
        boolean useCpuShadow = !mappable
                && (usage & GpuBuffer.USAGE_UNIFORM) != 0
                && (usage & GpuBuffer.USAGE_COPY_DST) != 0
                && (usage & (GpuBuffer.USAGE_VERTEX | GpuBuffer.USAGE_INDEX
                        | GpuBuffer.USAGE_COPY_SRC | GpuBuffer.USAGE_UNIFORM_TEXEL_BUFFER)) == 0
                && size > 0L && size <= CPU_SHADOW_MAX_BYTES;
        if (useCpuShadow) {
            this.cpuShadow = MemoryUtil.memCalloc((int) size);
            this.cpuShadowPtr = MemoryUtil.memAddress(this.cpuShadow);
        }
    }

    protected VkGpuBuffer(Buffer buffer) {
        super(buffer.usage, buffer.getBufferSize());

        this.label = null;
        this.buffer = buffer;
    }

    @Override
    public boolean isClosed() {
        return this.closed;
    }

    @Override
    public void close() {
        if (!this.closed) {
            this.closed = true;

            if (this.cpuShadow != null) {
                MemoryUtil.memFree(this.cpuShadow);
                this.cpuShadow = null;
                this.cpuShadowPtr = 0L;
            }
            MemoryManager.getInstance().addToFreeable(this.buffer);
        }
    }

    public boolean hasCpuShadow() {
        return this.cpuShadowPtr != 0L;
    }

    public long getCpuShadowPtr() {
        return this.cpuShadowPtr;
    }

    public void writeCpuShadow(long dstOffset, ByteBuffer src) {
        int len = src.remaining();
        if (len <= 0 || this.cpuShadowPtr == 0L) {
            return;
        }
        if (src.isDirect()) {
            MemoryUtil.memCopy(MemoryUtil.memAddress(src), this.cpuShadowPtr + dstOffset, len);
        } else {
            int pos = src.position();
            for (int i = 0; i < len; i++) {
                MemoryUtil.memPutByte(this.cpuShadowPtr + dstOffset + i, src.get(pos + i));
            }
        }
    }

    public Buffer getBuffer() {
        return buffer;
    }

    public void setOffset(int offset) {
        this.offset = offset;
    }

    public int getOffset() {
        return this.offset;
    }

    public static int bufferUsageToGlEnum(int i) {
        boolean stream = (i & 4) != 0;
        // Draw
        if ((i & 2) != 0) {
            return stream ? 35040 : 35044;
        }
        // Read
        else if ((i & 1) != 0) {
            return stream ? 35041 : 35045;
        } else {
            return 35044;
        }
    }

    public static VkGpuBuffer from(Buffer buffer) {
        return new VkGpuBuffer(buffer);
    }

    @Environment(EnvType.CLIENT)
    public static class MappedView implements GpuBuffer.MappedView {
        private final int target;
        private final ByteBuffer data;

        protected MappedView(int i, ByteBuffer byteBuffer) {
            this.target = i;
            this.data = byteBuffer;
        }

        @Override
        public ByteBuffer data() {
            return this.data;
        }

        @Override
        public void close() {
//            GlStateManager._glUnmapBuffer(this.target);
        }
    }
}

