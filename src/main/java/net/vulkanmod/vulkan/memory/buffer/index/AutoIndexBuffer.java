package net.vulkanmod.vulkan.memory.buffer.index;

import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.ShortBuffer;

public class AutoIndexBuffer {
    public static final int U16_MAX_VERTEX_COUNT = 65536;
    public static final int QUAD_U16_MAX_INDEX_COUNT = U16_MAX_VERTEX_COUNT * 3 / 2;
    private static final int QUAD_U32_PREALLOC_VERTEX_COUNT = 262144;

    int vertexCount;
    DrawType drawType;
    IndexBuffer indexBuffer;

    public AutoIndexBuffer(int vertexCount, DrawType type) {
        this.drawType = type;

        // Pre-allocate full U16 capacity (65536 verts, or 262144 for U32 quads) at startup
        // so runtime draws never trigger mid-frame reallocation + Synchronization.waitFences() stalls.
        int initialVertexCount;
        if (type == DrawType.QUADS && vertexCount > U16_MAX_VERTEX_COUNT) {
            initialVertexCount = Math.max(vertexCount, QUAD_U32_PREALLOC_VERTEX_COUNT);
        } else {
            initialVertexCount = Math.max(vertexCount, U16_MAX_VERTEX_COUNT);
        }
        createIndexBuffer(initialVertexCount);
    }

    private void createIndexBuffer(int vertexCount) {
        this.vertexCount = vertexCount;
        ByteBuffer buffer;

        IndexBuffer.IndexType indexType = IndexBuffer.IndexType.UINT16;

        if (vertexCount > U16_MAX_VERTEX_COUNT &&
            (this.drawType == DrawType.QUADS || this.drawType == DrawType.LINES)) {
            indexType = IndexBuffer.IndexType.UINT32;
        }

        switch (this.drawType) {
            case QUADS -> {
                if (indexType == IndexBuffer.IndexType.UINT16)
                    buffer = genQuadIndices(vertexCount);
                else {
                    buffer = genIntQuadIndices(vertexCount);
                }
            }
            case TRIANGLE_FAN -> buffer = genTriangleFanIndices(vertexCount);
            case TRIANGLE_STRIP -> buffer = genTriangleStripIndices(vertexCount);
            case LINES -> {
                if (indexType == IndexBuffer.IndexType.UINT16)
                    buffer = genLinesIndices(vertexCount);
                else {
                    buffer = genIntLinesIndices(vertexCount);
                }
            }
            case DEBUG_LINE_STRIP -> buffer = genDebugLineStripIndices(vertexCount);
            default -> throw new IllegalArgumentException("Unsupported drawType: %s".formatted(this.drawType));
        }

        int size = buffer.capacity();
        this.indexBuffer = new IndexBuffer(size, MemoryTypes.GPU_MEM, indexType);
        this.indexBuffer.copyBuffer(buffer, buffer.remaining());

        MemoryUtil.memFree(buffer);

        // P0-A: IndexBuffer.copyBuffer() records a fence-tracked TransferQueue copy (outside
        // UploadManager's RT upload timeline). When async-compute RT BLAS builds are enabled, wait
        // only for QUADS index buffer creation/realloc (the only auto-index buffer read by ComputeQueue BLAS builds).
        if (HybridConfig.useRtAsyncBuild() && this.drawType == DrawType.QUADS) {
            Synchronization.INSTANCE.waitFences();
        }
    }

    public void checkCapacity(int vertexCount) {
        if (vertexCount > this.vertexCount) {
            int newVertexCount = Math.max(this.vertexCount * 2, vertexCount);
            Initializer.LOGGER.info("Reallocating AutoIndexBuffer from {} to {}", this.vertexCount, newVertexCount);

            deferOrScheduleFree(this.indexBuffer);
            createIndexBuffer(newVertexCount);
        }
    }

    public IndexBuffer getIndexBuffer() {
        return this.indexBuffer;
    }

    public void freeBuffer() {
        deferOrScheduleFree(this.indexBuffer);
    }

    private static void deferOrScheduleFree(IndexBuffer buf) {
        if (buf == null) {
            return;
        }
        HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
        RtAccelerationManager rt = (hybrid != null) ? hybrid.getRtAccelerationManager() : null;
        if (rt != null && rt.isActive()) {
            rt.deferBufferFree(buf);
        } else {
            buf.scheduleFree();
        }
    }

    public int getIndexCount(int vertexCount) {
        return getIndexCount(this.drawType, vertexCount);
    }

    public static int getIndexCount(DrawType drawType, int vertexCount) {
        switch (drawType) {
            case QUADS, LINES -> {
                return vertexCount * 3 / 2;
            }
            case TRIANGLE_FAN, TRIANGLE_STRIP -> {
                return (vertexCount - 2) * 3;
            }
            case DEBUG_LINE_STRIP -> {
                return (vertexCount - 1) * 2;
            }
            default -> throw new RuntimeException(String.format("unknown drawMode: %s", drawType));
        }
    }

    public static int maxVertexCount(DrawType drawType, int maxIndexCount) {
        return switch (drawType) {
            case QUADS, LINES -> maxIndexCount * 3 / 2;

            default -> maxIndexCount;
        };
    }

    public static ByteBuffer genQuadIndices(int vertexCount) {
        int indexCount = vertexCount * 3 / 2;
        indexCount = roundUpToDivisible(indexCount, 6);

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Short.BYTES);
        ShortBuffer idxs = buffer.asShortBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount; i += 4) {
            idxs.put(j + 0, (short) (i));
            idxs.put(j + 1, (short) (i + 1));
            idxs.put(j + 2, (short) (i + 2));
            idxs.put(j + 3, (short) (i));
            idxs.put(j + 4, (short) (i + 2));
            idxs.put(j + 5, (short) (i + 3));

            j += 6;
        }

        return buffer;
    }

    public static ByteBuffer genIntQuadIndices(int vertexCount) {
        int indexCount = vertexCount * 3 / 2;
        indexCount = roundUpToDivisible(indexCount, 6);

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Integer.BYTES);
        IntBuffer idxs = buffer.asIntBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount; i += 4) {
            idxs.put(j + 0, (i));
            idxs.put(j + 1, (i + 1));
            idxs.put(j + 2, (i + 2));
            idxs.put(j + 3, (i));
            idxs.put(j + 4, (i + 2));
            idxs.put(j + 5, (i + 3));

            j += 6;
        }

        return buffer;
    }

    public static ByteBuffer genLinesIndices(int vertexCount) {
        int indexCount = vertexCount * 3 / 2;
        indexCount = roundUpToDivisible(indexCount, 6);

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Short.BYTES);
        ShortBuffer idxs = buffer.asShortBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount; i += 4) {
            idxs.put(j + 0, (short) (i));
            idxs.put(j + 1, (short) (i + 1));
            idxs.put(j + 2, (short) (i + 2));
            idxs.put(j + 3, (short) (i + 3));
            idxs.put(j + 4, (short) (i + 2));
            idxs.put(j + 5, (short) (i + 1));

            j += 6;
        }

        return buffer;
    }

    public static ByteBuffer genIntLinesIndices(int vertexCount) {
        int indexCount = vertexCount * 3 / 2;
        indexCount = roundUpToDivisible(indexCount, 6);

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Integer.BYTES);
        IntBuffer idxs = buffer.asIntBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount; i += 4) {
            idxs.put(j + 0, (i));
            idxs.put(j + 1, (i + 1));
            idxs.put(j + 2, (i + 2));
            idxs.put(j + 3, (i + 3));
            idxs.put(j + 4, (i + 2));
            idxs.put(j + 5, (i + 1));

            j += 6;
        }

        return buffer;
    }

    public static ByteBuffer genTriangleFanIndices(int vertexCount) {
        int indexCount = (vertexCount - 2) * 3;
        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Short.BYTES);
        ShortBuffer idxs = buffer.asShortBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount - 2; ++i) {
            idxs.put(j + 0, (short) 0);
            idxs.put(j + 1, (short) (i + 1));
            idxs.put(j + 2, (short) (i + 2));

            j += 3;
        }

        return buffer;
    }

    public static ByteBuffer genTriangleStripIndices(int vertexCount) {
        int indexCount = (vertexCount - 2) * 3;

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Short.BYTES);
        ShortBuffer idxs = buffer.asShortBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount - 2; ++i) {
            idxs.put(j + 0, (short) i);
            idxs.put(j + 1, (short) (i + 1));
            idxs.put(j + 2, (short) (i + 2));

            j += 3;
        }

        return buffer;
    }

    public static ByteBuffer genDebugLineStripIndices(int vertexCount) {
        int indexCount = (vertexCount - 1) * 2;

        ByteBuffer buffer = MemoryUtil.memAlloc(indexCount * Short.BYTES);
        ShortBuffer idxs = buffer.asShortBuffer();

        int j = 0;
        for (int i = 0; i < vertexCount - 1; ++i) {
            idxs.put(j + 0, (short) i);
            idxs.put(j + 1, (short) (i + 1));

            j += 2;
        }

        return buffer;
    }

    public static int roundUpToDivisible(int n, int d) {
        return ((n + d - 1) / d) * d;
    }

    public enum DrawType {
        QUADS(7),
        TRIANGLE_FAN(6),
        TRIANGLE_STRIP(5),
        DEBUG_LINE_STRIP(4),
        DEBUG_LINES(3),
        LINES(1); // Emulates lines with quads

        public final int n;

        DrawType(int n) {
            this.n = n;
        }

        public static int getQuadIndexCount(int vertexCount) {
            return vertexCount * 3 / 2;
        }

        public static int getTriangleStripIndexCount(int vertexCount) {
            return (vertexCount - 2) * 3;
        }
    }
}
