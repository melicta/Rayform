package net.vulkanmod.render.chunk.buffer;

import net.minecraft.util.Mth;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.chunk.ChunkAreaManager;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.build.task.CompiledSection;
import net.vulkanmod.render.chunk.cull.QuadFacing;
import net.vulkanmod.render.chunk.util.StaticQueue;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.memory.buffer.IndirectBuffer;
import net.vulkanmod.vulkan.memory.buffer.UniformBuffer;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import org.joml.Vector3d;
import org.joml.Vector3i;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;
import java.util.EnumMap;

import static org.lwjgl.vulkan.VK10.*;

public class DrawBuffers {
    public static final int INDEX_SIZE = Short.BYTES;
    public static final int UNDEFINED_FACING_IDX = QuadFacing.UNDEFINED.ordinal();
    public static final float POS_OFFSET = CustomVertexFormat.getPositionOffset();

    private static final int CMD_STRIDE = 32;
    private static final int CMD_BUFFER_CAPACITY = ChunkAreaManager.AREA_SIZE * QuadFacing.COUNT * CMD_STRIDE;
    private static final int SECTION_DATA_BYTES = ChunkAreaManager.AREA_SIZE * 2 * 4;
    private static final int INITIAL_SHARED_AREA_CAPACITY = 256;

    private static final long cmdBufferPtr = MemoryUtil.nmemAlignedAlloc(CMD_STRIDE, CMD_BUFFER_CAPACITY);
    private static final ByteBuffer cmdByteBuffer = MemoryUtil.memByteBuffer(cmdBufferPtr, CMD_BUFFER_CAPACITY);

    private static UniformBuffer sharedSectionDataBuffer;
    private static int sharedSectionDataAreaCapacity = 0;
    private static int sharedSectionDataStride = 0;

    private static final int[] DEFAULT_FACING_ORDER = {
            QuadFacing.X_POS.ordinal(),
            QuadFacing.Y_POS.ordinal(),
            QuadFacing.Z_POS.ordinal(),
            QuadFacing.X_NEG.ordinal(),
            QuadFacing.Z_NEG.ordinal(),
            QuadFacing.UNDEFINED.ordinal(),
            QuadFacing.Y_NEG.ordinal()
    };
    private static final int[] CUTOUT_FACING_ORDER = {
            QuadFacing.X_POS.ordinal(),
            QuadFacing.Y_POS.ordinal(),
            QuadFacing.Z_POS.ordinal(),
            QuadFacing.X_NEG.ordinal(),
            QuadFacing.Z_NEG.ordinal(),
            QuadFacing.Y_NEG.ordinal(),
            QuadFacing.UNDEFINED.ordinal()
    };

    private static ByteBuffer uploadCoalesceBuf;
    private static long uploadCoalesceAddr = 0L;
    private static int uploadCoalesceCapacity = 0;

    private static ByteBuffer cutoutAlphaScratchBuf;
    private static long cutoutAlphaScratchAddr = 0L;
    private static int cutoutAlphaScratchCapacity = 0;

    private final int index;
    public final int vertexSize = PipelineManager.getTerrainVertexFormat().getVertexSize();
    private final Vector3i origin;
    private final int minHeight;

    private boolean allocated = false;
    private boolean pendingDeferredRtRelease = false;
    AreaBuffer indexBuffer;
    private final EnumMap<TerrainRenderType, AreaBuffer> vertexBuffers = new EnumMap<>(TerrainRenderType.class);

    public static final class PendingBufferRelease {
        final DrawBuffers owner;
        final int areaIndex;
        final AreaBuffer[] buffers;
        final int bufferCount;

        PendingBufferRelease(DrawBuffers owner, int areaIndex, AreaBuffer[] buffers, int bufferCount) {
            this.owner = owner;
            this.areaIndex = areaIndex;
            this.buffers = buffers;
            this.bufferCount = bufferCount;
        }

        public void execute() {
            if (this.owner.consumePendingDeferredRtRelease()) {
                HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
                RtAccelerationManager rt = hwr != null ? hwr.getRtAccelerationManager() : null;
                if (rt != null && rt.isActive()) {
                    rt.onChunkAreaReleased(this.areaIndex);
                }
            }
            for (int i = 0; i < this.bufferCount; i++) {
                AreaBuffer buf = this.buffers[i];
                if (buf != null) {
                    buf.freeBuffer();
                    this.buffers[i] = null;
                }
            }
        }
    }

    private static UniformBuffer ensureSharedSectionData(int areaIndex) {
        int stride = sharedSectionDataStride;
        if (stride == 0) {
            stride = UniformBuffer.getAlignedSize(SECTION_DATA_BYTES);
            sharedSectionDataStride = stride;
        }
        if (sharedSectionDataBuffer == null || areaIndex >= sharedSectionDataAreaCapacity) {
            int newCap = Math.max(INITIAL_SHARED_AREA_CAPACITY, sharedSectionDataAreaCapacity);
            while (newCap <= areaIndex) {
                newCap <<= 1;
            }
            int newBytes = newCap * stride;
            UniformBuffer newBuf = new UniformBuffer(newBytes, MemoryTypes.HOST_MEM);
            long newPtr = newBuf.getDataPtr();
            if (sharedSectionDataBuffer != null) {
                int oldBytes = sharedSectionDataAreaCapacity * stride;
                MemoryUtil.memCopy(sharedSectionDataBuffer.getDataPtr(), newPtr, oldBytes);
                MemoryUtil.memSet(newPtr + oldBytes, 0, newBytes - oldBytes);
                sharedSectionDataBuffer.scheduleFree();
            } else {
                MemoryUtil.memSet(newPtr, 0, newBytes);
            }
            sharedSectionDataBuffer = newBuf;
            sharedSectionDataAreaCapacity = newCap;
        }
        return sharedSectionDataBuffer;
    }

    private long getSectionDataBasePtr() {
        UniformBuffer buf = ensureSharedSectionData(this.index);
        return buf.getDataPtr() + (long) this.index * sharedSectionDataStride;
    }

    private static ByteBuffer ensureUploadCoalesceBuffer(int neededBytes) {
        if (uploadCoalesceBuf == null || uploadCoalesceCapacity < neededBytes) {
            int newCap = Math.max(65536, uploadCoalesceCapacity);
            while (newCap < neededBytes) {
                newCap <<= 1;
            }
            if (uploadCoalesceBuf != null) {
                MemoryUtil.memFree(uploadCoalesceBuf);
            }
            uploadCoalesceBuf = MemoryUtil.memAlloc(newCap);
            uploadCoalesceAddr = MemoryUtil.memAddress(uploadCoalesceBuf);
            uploadCoalesceCapacity = newCap;
        }
        return uploadCoalesceBuf;
    }

    private static ByteBuffer ensureCutoutAlphaScratchBuffer(int neededBytes) {
        if (cutoutAlphaScratchBuf == null || cutoutAlphaScratchCapacity < neededBytes) {
            int newCap = Math.max(32768, cutoutAlphaScratchCapacity);
            while (newCap < neededBytes) {
                newCap <<= 1;
            }
            if (cutoutAlphaScratchBuf != null) {
                MemoryUtil.memFree(cutoutAlphaScratchBuf);
            }
            cutoutAlphaScratchBuf = MemoryUtil.memAlloc(newCap);
            cutoutAlphaScratchAddr = MemoryUtil.memAddress(cutoutAlphaScratchBuf);
            cutoutAlphaScratchCapacity = newCap;
        }
        return cutoutAlphaScratchBuf;
    }

    public static void cleanUpSharedSectionData() {
        if (sharedSectionDataBuffer != null) {
            sharedSectionDataBuffer.scheduleFree();
            sharedSectionDataBuffer = null;
        }
        sharedSectionDataAreaCapacity = 0;
        sharedSectionDataStride = 0;
        if (uploadCoalesceBuf != null) {
            MemoryUtil.memFree(uploadCoalesceBuf);
            uploadCoalesceBuf = null;
            uploadCoalesceAddr = 0L;
            uploadCoalesceCapacity = 0;
        }
        if (cutoutAlphaScratchBuf != null) {
            MemoryUtil.memFree(cutoutAlphaScratchBuf);
            cutoutAlphaScratchBuf = null;
            cutoutAlphaScratchAddr = 0L;
            cutoutAlphaScratchCapacity = 0;
        }
    }

    final long drawParamsPtr;
    final int[] sectionIndices = new int[512];
    final int[] masks = new int[512];
    private final int[] uploadFacingStartByte = new int[QuadFacing.COUNT];
    private final int[] uploadFacingByteLen = new int[QuadFacing.COUNT];

    final long[] buildTimes = new long[512];
    long latestBuildTime = 0;
    long lastFadeUpdate = -1;

    // Need ugly minHeight parameter to fix custom world heights (exceeding 384 Blocks in total)
    public DrawBuffers(int index, Vector3i origin, int minHeight) {
        this.index = index;
        this.origin = origin;
        this.minHeight = minHeight;

        this.drawParamsPtr = DrawParametersBuffer.allocateBuffer();
    }

    public void upload(RenderSection section, UploadBuffer buffer, TerrainRenderType renderType) {
        VoxelSectionData vox = section.getVoxelSectionData();
        upload(section, buffer, renderType, vox != null && vox.hasColoredGlass);
    }

    public void upload(RenderSection section, UploadBuffer buffer, TerrainRenderType renderType, boolean hasColoredGlass) {
        var vertexBuffers = buffer.getVertexBuffers();

        if (buffer.indexOnly) {
            long paramsPtr = DrawParametersBuffer.getParamsPtr(this.drawParamsPtr, section.inAreaIndex, renderType.ordinal(), QuadFacing.UNDEFINED.ordinal());

            int firstIndex = DrawParametersBuffer.getFirstIndex(paramsPtr);
            int indexCount = DrawParametersBuffer.getIndexCount(paramsPtr);

            int oldOffset = indexCount > 0 ? firstIndex : -1;
            AreaBuffer.Segment segment = this.indexBuffer.upload(buffer.getIndexBuffer(), oldOffset, paramsPtr);
            firstIndex = segment.offset / INDEX_SIZE;

            DrawParametersBuffer.setFirstIndex(paramsPtr, firstIndex);

            buffer.release();
            return;
        }

        int oldOffset = -1;
        int size = 0;
        int nonNullFacings = 0;
        ByteBuffer singleFacingBuf = null;
        for (int i = 0; i < QuadFacing.COUNT; i++) {
            long paramPtr = DrawParametersBuffer.getParamsPtr(this.drawParamsPtr, section.inAreaIndex, renderType.ordinal(), i);
            int vertexOffset = DrawParametersBuffer.getVertexOffset(paramPtr);

            // Only need to get first used offset, as it identifies the whole segment that will be freed
            if (oldOffset == -1) {
                oldOffset = vertexOffset;
            }

            var vertexBuffer = vertexBuffers[i];
            if (vertexBuffer != null) {
                int rem = vertexBuffer.remaining();
                size += rem;
                if (rem > 0) {
                    nonNullFacings++;
                    singleFacingBuf = vertexBuffer;
                }
            }
        }

        AreaBuffer areaBuffer = null;
        AreaBuffer.Segment segment = null;
        boolean doUpload = false;
        boolean cutoutPartitioned = false;
        int opaqueVertCount = size / vertexSize;
        if (size > 0) {
            areaBuffer = this.getAreaBufferOrAlloc(renderType);
            areaBuffer.freeSegment(oldOffset);
            segment = areaBuffer.allocateSegment(size);
            doUpload = true;
            if (buffer.autoIndices) {
                Renderer.getDrawer().getQuadsIndexBuffer().checkCapacity(size / vertexSize);
            }
            if (renderType == TerrainRenderType.CUTOUT && vertexSize == 20 && buffer.autoIndices) {
                // P1-C: Partition CUTOUT quads into 2 contiguous slices:
                //   [0 .. opaqueBytes):    Geom 0 opaque-cutout (grass_block, 0x00 -> MAT_SOLID)
                //   [opaqueBytes .. size): Geom 1 alpha-cutout (leaves/flowers/bars)
                // while preserving 6-way QuadFacing culling for opaque-cutout quads and full raster coverage.
                ByteBuffer coalesced = ensureUploadCoalesceBuffer(size);
                ensureCutoutAlphaScratchBuffer(size);
                boolean hasAxisFacing = false;
                for (int ord = 0; ord < 6; ord++) {
                    var vb = vertexBuffers[CUTOUT_FACING_ORDER[ord]];
                    if (vb != null && vb.remaining() > 0) {
                        hasAxisFacing = true;
                        break;
                    }
                }
                final int quadBytes = 4 * vertexSize;
                int opaqueBytes = 0;
                int alphaBytes = 0;
                if (hasAxisFacing) {
                    for (int ord = 0; ord < 6; ord++) {
                        int f = CUTOUT_FACING_ORDER[ord];
                        this.uploadFacingStartByte[f] = opaqueBytes;
                        var vb = vertexBuffers[f];
                        if (vb != null) {
                            int rem = vb.remaining();
                            long srcBase = MemoryUtil.memAddress(vb);
                            int pos = 0;
                            while (pos + quadBytes <= rem) {
                                int packedAttr = MemoryUtil.memGetInt(srcBase + pos + 16L);
                                int matAttr = (packedAttr >>> 24) & 0xFF;
                                if (matAttr == 0) {
                                    long dstPtr = uploadCoalesceAddr + opaqueBytes;
                                    MemoryUtil.memCopy(srcBase + pos, dstPtr, quadBytes);
                                    stripOpaqueCutoutTag(dstPtr, vertexSize);
                                    opaqueBytes += quadBytes;
                                } else {
                                    MemoryUtil.memCopy(srcBase + pos, cutoutAlphaScratchAddr + alphaBytes, quadBytes);
                                    alphaBytes += quadBytes;
                                }
                                pos += quadBytes;
                            }
                            if (pos < rem) {
                                int tail = rem - pos;
                                MemoryUtil.memCopy(srcBase + pos, cutoutAlphaScratchAddr + alphaBytes, tail);
                                alphaBytes += tail;
                            }
                        }
                        this.uploadFacingByteLen[f] = opaqueBytes - this.uploadFacingStartByte[f];
                    }
                    var undefVb = vertexBuffers[UNDEFINED_FACING_IDX];
                    if (undefVb != null) {
                        int rem = undefVb.remaining();
                        if (rem > 0) {
                            long srcBase = MemoryUtil.memAddress(undefVb);
                            int pos = 0;
                            while (pos + quadBytes <= rem) {
                                int packedAttr = MemoryUtil.memGetInt(srcBase + pos + 16L);
                                int matAttr = (packedAttr >>> 24) & 0xFF;
                                long dstPtr = cutoutAlphaScratchAddr + alphaBytes;
                                MemoryUtil.memCopy(srcBase + pos, dstPtr, quadBytes);
                                if (matAttr == 0) {
                                    stripOpaqueCutoutTag(dstPtr, vertexSize);
                                }
                                alphaBytes += quadBytes;
                                pos += quadBytes;
                            }
                            if (pos < rem) {
                                int tail = rem - pos;
                                MemoryUtil.memCopy(srcBase + pos, cutoutAlphaScratchAddr + alphaBytes, tail);
                                alphaBytes += tail;
                            }
                        }
                    }
                    if (alphaBytes > 0) {
                        MemoryUtil.memCopy(cutoutAlphaScratchAddr, uploadCoalesceAddr + opaqueBytes, alphaBytes);
                    }
                    this.uploadFacingStartByte[UNDEFINED_FACING_IDX] = opaqueBytes;
                    this.uploadFacingByteLen[UNDEFINED_FACING_IDX] = alphaBytes;
                } else {
                    for (int i = 0; i < QuadFacing.COUNT; i++) {
                        this.uploadFacingStartByte[i] = 0;
                        this.uploadFacingByteLen[i] = 0;
                    }
                    var undefVb = vertexBuffers[UNDEFINED_FACING_IDX];
                    if (undefVb != null) {
                        int rem = undefVb.remaining();
                        long srcBase = MemoryUtil.memAddress(undefVb);
                        int pos = 0;
                        while (pos + quadBytes <= rem) {
                            int packedAttr = MemoryUtil.memGetInt(srcBase + pos + 16L);
                            int matAttr = (packedAttr >>> 24) & 0xFF;
                            if (matAttr == 0) {
                                long dstPtr = uploadCoalesceAddr + opaqueBytes;
                                MemoryUtil.memCopy(srcBase + pos, dstPtr, quadBytes);
                                stripOpaqueCutoutTag(dstPtr, vertexSize);
                                opaqueBytes += quadBytes;
                            } else {
                                MemoryUtil.memCopy(srcBase + pos, cutoutAlphaScratchAddr + alphaBytes, quadBytes);
                                alphaBytes += quadBytes;
                            }
                            pos += quadBytes;
                        }
                        if (pos < rem) {
                            int tail = rem - pos;
                            MemoryUtil.memCopy(srcBase + pos, cutoutAlphaScratchAddr + alphaBytes, tail);
                            alphaBytes += tail;
                        }
                    }
                    if (alphaBytes > 0) {
                        MemoryUtil.memCopy(cutoutAlphaScratchAddr, uploadCoalesceAddr + opaqueBytes, alphaBytes);
                    }
                    this.uploadFacingStartByte[UNDEFINED_FACING_IDX] = 0;
                    this.uploadFacingByteLen[UNDEFINED_FACING_IDX] = opaqueBytes + alphaBytes;
                }
                coalesced.limit(size).position(0);
                areaBuffer.upload(segment, coalesced, 0);
                cutoutPartitioned = true;
                opaqueVertCount = opaqueBytes / vertexSize;
            } else if (nonNullFacings == 1) {
                // P2-1: Coalesce all non-empty quad-facing buffers of this section into a single
                // contiguous UploadManager.recordUpload call (1 copy cmd instead of up to 7).
                areaBuffer.upload(segment, singleFacingBuf, 0);
            } else {
                ByteBuffer coalesced = ensureUploadCoalesceBuffer(size);
                int copyOffset = 0;
                for (int i = 0; i < QuadFacing.COUNT; i++) {
                    var vb = vertexBuffers[i];
                    if (vb != null) {
                        int rem = vb.remaining();
                        if (rem > 0) {
                            MemoryUtil.memCopy(MemoryUtil.memAddress(vb), uploadCoalesceAddr + copyOffset, rem);
                            copyOffset += rem;
                        }
                    }
                }
                coalesced.limit(size).position(0);
                areaBuffer.upload(segment, coalesced, 0);
            }
        } else if (oldOffset != -1) {
            areaBuffer = this.getAreaBuffer(renderType);
            if (areaBuffer != null) {
                areaBuffer.freeSegment(oldOffset);
            }
        }

        int baseInstance = section.inAreaIndex;

        int offset = 0;
        for (int i = 0; i < QuadFacing.COUNT; i++) {
            long paramPtr = DrawParametersBuffer.getParamsPtr(this.drawParamsPtr, section.inAreaIndex, renderType.ordinal(), i);

            int vertexOffset = -1;
            int firstIndex = 0;
            int indexCount = 0;

            var vertexBuffer = vertexBuffers[i];
            int vertexCount = 0;

            if (cutoutPartitioned) {
                int byteLen = this.uploadFacingByteLen[i];
                if (byteLen > 0) {
                    vertexOffset = (segment.offset + this.uploadFacingStartByte[i]) / vertexSize;
                    vertexCount = byteLen / vertexSize;
                    indexCount = vertexCount * 6 / 4;
                }
            } else if (vertexBuffer != null && doUpload) {
                vertexOffset = (segment.offset + offset) / vertexSize;

                offset += vertexBuffer.remaining();
                vertexCount = vertexBuffer.limit() / vertexSize;
                indexCount = vertexCount * 6 / 4;
            }

            if (i == QuadFacing.UNDEFINED.ordinal() && !buffer.autoIndices) {
                if (this.indexBuffer == null) {
                    this.indexBuffer = new AreaBuffer(AreaBuffer.Usage.INDEX, 60000, INDEX_SIZE);
                }

                oldOffset = DrawParametersBuffer.getIndexCount(paramPtr) > 0 ? DrawParametersBuffer.getFirstIndex(paramPtr) : -1;
                AreaBuffer.Segment ibSegment = this.indexBuffer.upload(buffer.getIndexBuffer(), oldOffset, paramPtr);
                firstIndex = ibSegment.offset / INDEX_SIZE;
            } else {
                Renderer.getDrawer().getQuadsIndexBuffer().checkCapacity(vertexCount);
            }

            DrawParametersBuffer.setIndexCount(paramPtr, indexCount);
            DrawParametersBuffer.setFirstIndex(paramPtr, firstIndex);
            DrawParametersBuffer.setVertexOffset(paramPtr, vertexOffset);
            DrawParametersBuffer.setBaseInstance(paramPtr, baseInstance);
        }

        updateUniformData(section);

        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        RtAccelerationManager rt = hwr != null ? hwr.getRtAccelerationManager() : null;
        if (rt != null && rt.isActive()) {
            if (this.consumePendingDeferredRtRelease()) {
                rt.onChunkAreaReleased(this.index);
            }
            if (doUpload && segment != null && areaBuffer != null) {
                var gpuBuf = areaBuffer.getBuffer();
                rt.onSectionUploaded(
                        this.index, section.inAreaIndex,
                        section.xOffset() >> 4, section.yOffset() >> 4, section.zOffset() >> 4,
                        renderType,
                        gpuBuf.getId(), gpuBuf.getDeviceAddress(), gpuBuf.getBufferSize(),
                        segment.offset / vertexSize, size / vertexSize,
                        opaqueVertCount,
                        hasColoredGlass, buffer
                );
            } else {
                rt.onSectionReset(this.index, section.inAreaIndex, renderType);
            }
        }

        buffer.release();
    }

    private static void stripOpaqueCutoutTag(long quadPtr, int vertexSize) {
        final int solidTag = HybridConfig.MAT_SOLID << 24;
        for (int v = 0; v < 4; v++) {
            long attrPtr = quadPtr + (long) v * vertexSize + 16L;
            int attr = MemoryUtil.memGetInt(attrPtr);
            MemoryUtil.memPutInt(attrPtr, (attr & 0x00FFFFFF) | solidTag);
        }
    }

    private void updateUniformData(RenderSection section) {
        int encodedOffset = encodeSectionOffset(section.xOffset(), section.yOffset(), section.zOffset());
        int ptrOffset = section.inAreaIndex * 4;
        MemoryUtil.memPutInt(getSectionDataBasePtr() + ptrOffset, encodedOffset);

        if (section.getCompiledSection() == CompiledSection.UNCOMPILED) {
            long buildTime = System.currentTimeMillis();
            this.buildTimes[section.inAreaIndex] = buildTime;

            if (buildTime > this.latestBuildTime) {
                this.latestBuildTime = buildTime;
            }
        }
    }

    private void updateFadeUniform(long currentTime, int fadeTimeMs, float fadeTimeInv) {
        if (this.lastFadeUpdate < this.latestBuildTime + fadeTimeMs) {
            long basePtr = getSectionDataBasePtr();
            int ptrOffset = 512 * 4;
            for (int i = 0; i < 512; i++) {
                long delta = currentTime - this.buildTimes[i];
                float fade = fadeTimeMs > 0 ? Mth.clamp(delta * fadeTimeInv, 0.0f, 1.0f) : 1.0f;

                MemoryUtil.memPutFloat(basePtr + ptrOffset, fade);
                ptrOffset += 4;
            }

            this.lastFadeUpdate = currentTime;
        }
    }

    private AreaBuffer getAreaBufferOrAlloc(TerrainRenderType renderType) {
        this.allocated = true;

        // Pre-allocate ~2 MiB for SOLID/CUTOUT areas (104,856 verts @ 20B hybrid stride) to eliminate
        // cascading early AreaBuffer.reallocate() stalls while keeping AreaBuffer's +50% (16 MiB cap) growth.
        int twoMibVerts = Math.max(32768, ((2 * 1024 * 1024) / Math.max(1, vertexSize)) & ~3);
        int initialSize = switch (renderType) {
            case SOLID, CUTOUT -> twoMibVerts;
            case TRANSLUCENT, TRIPWIRE -> 16384;
        };

        return this.vertexBuffers.computeIfAbsent(
                renderType, renderType1 -> {
                    AreaBuffer ab = new AreaBuffer(AreaBuffer.Usage.VERTEX, initialSize, vertexSize);
                    ab.setRtOwner(this.index, renderType1);
                    return ab;
                });
    }

    public AreaBuffer getAreaBuffer(TerrainRenderType r) {
        return this.vertexBuffers.get(r);
    }

    public boolean hasRenderType(TerrainRenderType r) {
        return this.vertexBuffers.containsKey(r);
    }

    private int encodeSectionOffset(int xOffset, int yOffset, int zOffset) {
        final int xOffset1 = (xOffset & 127);
        final int zOffset1 = (zOffset & 127);
        final int yOffset1 = (yOffset - this.minHeight & 127);
        return yOffset1 << 16 | zOffset1 << 8 | xOffset1;
    }

    private void updateChunkAreaOrigin(VkCommandBuffer commandBuffer, Pipeline pipeline, double camX, double camY, double camZ, MemoryStack stack) {
        float xOffset = (float) ((this.origin.x) + POS_OFFSET - camX);
        float yOffset = (float) ((this.origin.y) + POS_OFFSET - camY);
        float zOffset = (float) ((this.origin.z) + POS_OFFSET - camZ);

        ByteBuffer byteBuffer = stack.malloc(12);

        byteBuffer.putFloat(0, xOffset);
        byteBuffer.putFloat(4, yOffset);
        byteBuffer.putFloat(8, zOffset);

        vkCmdPushConstants(commandBuffer, pipeline.getLayout(), VK_SHADER_STAGE_VERTEX_BIT, 0, byteBuffer);
    }

    public void buildDrawBatchesIndirect(Vector3d cameraPos, IndirectBuffer indirectBuffer, StaticQueue<RenderSection> queue, TerrainRenderType terrainRenderType) {
        long bufferPtr = cmdBufferPtr;

        boolean isTranslucent = terrainRenderType == TerrainRenderType.TRANSLUCENT;
        boolean backFaceCulling = Initializer.CONFIG.backFaceCulling && !isTranslucent;

        int drawCount = 0;

        long drawParamsBasePtr = this.drawParamsPtr + (terrainRenderType.ordinal() * DrawParametersBuffer.SECTIONS * DrawParametersBuffer.FACINGS) * DrawParametersBuffer.STRIDE;
        final long facingsStride = DrawParametersBuffer.FACINGS * DrawParametersBuffer.STRIDE;

        int count = 0;
        if (backFaceCulling) {
            for (var iterator = queue.iterator(isTranslucent); iterator.hasNext(); ) {
                final RenderSection section = iterator.next();

                sectionIndices[count] = section.inAreaIndex;
                masks[count] = getMask(cameraPos, section);
                count++;
            }

            long ptr = bufferPtr;

            final int[] facingOrder = (terrainRenderType == TerrainRenderType.CUTOUT)
                    ? CUTOUT_FACING_ORDER
                    : DEFAULT_FACING_ORDER;

            for (int j = 0; j < count; ++j) {
                final int sectionIdx = sectionIndices[j];

                int mask = masks[j];

                long drawParamsBasePtr2 = drawParamsBasePtr + (sectionIdx * facingsStride);

                int indexCount = 0;
                int firstIndex = 0;
                int vertexOffset = 0;
                int baseInstance = 0;

                for (int ord = 0; ord < QuadFacing.COUNT; ord++) {
                    final int i = facingOrder[ord];

                    if ((mask & (1 << i)) == 0) {
                        // Flush draw cmd
                        if (indexCount > 0) {
                            MemoryUtil.memPutInt(ptr, indexCount);
                            MemoryUtil.memPutInt(ptr + 4, 1);
                            MemoryUtil.memPutInt(ptr + 8, firstIndex);
                            MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                            MemoryUtil.memPutInt(ptr + 16, baseInstance);

                            ptr += CMD_STRIDE;
                            drawCount++;
                        }

                        indexCount = 0;
                        firstIndex = 0;
                        vertexOffset = 0;
                        baseInstance = 0;

                        continue;
                    }

                    long drawParamsPtr = drawParamsBasePtr2 + (long) i * DrawParametersBuffer.STRIDE;

                    final int indexCount_i = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                    if (indexCount_i <= 0) {
                        continue;
                    }
                    final int firstIndex_i = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                    final int vertexOffset_i = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                    final int baseInstance_i = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                    if (indexCount == 0) {
                        indexCount = indexCount_i;
                        firstIndex = firstIndex_i;
                        vertexOffset = vertexOffset_i;
                        baseInstance = baseInstance_i;
                    }
                    else if (firstIndex == 0 && firstIndex_i == 0
                            && baseInstance == baseInstance_i
                            && vertexOffset_i == vertexOffset + (indexCount * 2) / 3) {
                        indexCount += indexCount_i;
                    }
                    else {
                        MemoryUtil.memPutInt(ptr, indexCount);
                        MemoryUtil.memPutInt(ptr + 4, 1);
                        MemoryUtil.memPutInt(ptr + 8, firstIndex);
                        MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                        MemoryUtil.memPutInt(ptr + 16, baseInstance);

                        ptr += CMD_STRIDE;
                        drawCount++;

                        indexCount = indexCount_i;
                        firstIndex = firstIndex_i;
                        vertexOffset = vertexOffset_i;
                        baseInstance = baseInstance_i;
                    }
                }

                if (indexCount > 0) {
                    MemoryUtil.memPutInt(ptr, indexCount);
                    MemoryUtil.memPutInt(ptr + 4, 1);
                    MemoryUtil.memPutInt(ptr + 8, firstIndex);
                    MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                    MemoryUtil.memPutInt(ptr + 16, baseInstance);

                    ptr += CMD_STRIDE;
                    drawCount++;
                }
            }

        }
        else {
            for (var iterator = queue.iterator(isTranslucent); iterator.hasNext(); ) {
                final RenderSection section = iterator.next();

                sectionIndices[count] = section.inAreaIndex;
                count++;
            }

            final long facingOffset = UNDEFINED_FACING_IDX * DrawParametersBuffer.STRIDE;
            drawParamsBasePtr += facingOffset;

            long ptr = bufferPtr;
            for (int i = 0; i < count; ++i) {
                int sectionIdx = sectionIndices[i];

                long drawParamsPtr = drawParamsBasePtr + (sectionIdx * facingsStride);

                final int indexCount = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                final int firstIndex = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                final int vertexOffset = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                final int baseInstance = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                if (indexCount <= 0) {
                    continue;
                }

                MemoryUtil.memPutInt(ptr, indexCount);
                MemoryUtil.memPutInt(ptr + 4, 1);
                MemoryUtil.memPutInt(ptr + 8, firstIndex);
                MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                MemoryUtil.memPutInt(ptr + 16, baseInstance);

                ptr += CMD_STRIDE;
                drawCount++;
            }
        }

        if (drawCount == 0) {
            return;
        }

        cmdByteBuffer.limit(drawCount * CMD_STRIDE).position(0);
        indirectBuffer.recordCopyCmd(cmdByteBuffer);

        vkCmdDrawIndexedIndirect(Renderer.getCommandBuffer(), indirectBuffer.getId(), indirectBuffer.getOffset(), drawCount, CMD_STRIDE);
    }

    public void buildDrawBatchesDirect(Vector3d cameraPos, StaticQueue<RenderSection> queue, TerrainRenderType terrainRenderType) {
        boolean isTranslucent = terrainRenderType == TerrainRenderType.TRANSLUCENT;
        boolean backFaceCulling = Initializer.CONFIG.backFaceCulling && !isTranslucent;

        VkCommandBuffer commandBuffer = Renderer.getCommandBuffer();

        long drawParamsBasePtr = this.drawParamsPtr + (terrainRenderType.ordinal() * DrawParametersBuffer.SECTIONS * DrawParametersBuffer.FACINGS) * DrawParametersBuffer.STRIDE;
        final long facingsStride = DrawParametersBuffer.FACINGS * DrawParametersBuffer.STRIDE;

        int count = 0;
        if (backFaceCulling) {
            for (var iterator = queue.iterator(isTranslucent); iterator.hasNext(); ) {
                final RenderSection section = iterator.next();

                sectionIndices[count] = section.inAreaIndex;
                masks[count] = getMask(cameraPos, section);
                count++;
            }

            final int[] facingOrder = (terrainRenderType == TerrainRenderType.CUTOUT)
                    ? CUTOUT_FACING_ORDER
                    : DEFAULT_FACING_ORDER;

            for (int j = 0; j < count; ++j) {
                final int sectionIdx = sectionIndices[j];

                int mask = masks[j];

                long drawParamsBasePtr2 = drawParamsBasePtr + (sectionIdx * facingsStride);

                int indexCount   = 0;
                int firstIndex   = 0;
                int vertexOffset = 0;
                int baseInstance = 0;

                for (int ord = 0; ord < QuadFacing.COUNT; ord++) {
                    final int i = facingOrder[ord];

                    if ((mask & (1 << i)) == 0) {
                        // Flush draw cmd
                        if (indexCount > 0) {
                            vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
                        }

                        indexCount   = 0;
                        firstIndex   = 0;
                        vertexOffset = 0;
                        baseInstance = 0;

                        continue;
                    }

                    long drawParamsPtr = drawParamsBasePtr2 + (long) i * DrawParametersBuffer.STRIDE;

                    final int indexCount_i = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                    if (indexCount_i <= 0) {
                        continue;
                    }
                    final int firstIndex_i = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                    final int vertexOffset_i = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                    final int baseInstance_i = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                    if (indexCount == 0) {
                        indexCount   = indexCount_i;
                        firstIndex   = firstIndex_i;
                        vertexOffset = vertexOffset_i;
                        baseInstance = baseInstance_i;
                    }
                    else if (firstIndex == 0 && firstIndex_i == 0
                            && baseInstance == baseInstance_i
                            && vertexOffset_i == vertexOffset + (indexCount * 2) / 3) {
                        indexCount += indexCount_i;
                    }
                    else {
                        vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
                        indexCount   = indexCount_i;
                        firstIndex   = firstIndex_i;
                        vertexOffset = vertexOffset_i;
                        baseInstance = baseInstance_i;
                    }
                }

                if (indexCount > 0) {
                    vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
                }
            }

        }
        else {
            final long facingOffset = UNDEFINED_FACING_IDX * DrawParametersBuffer.STRIDE;
            drawParamsBasePtr += facingOffset;

            for (var iterator = queue.iterator(isTranslucent); iterator.hasNext(); ) {
                final RenderSection section = iterator.next();

                sectionIndices[count] = section.inAreaIndex;
                count++;
            }

            for (int i = 0; i < count; ++i) {
                int sectionIdx = sectionIndices[i];

                long drawParamsPtr = drawParamsBasePtr + (sectionIdx * facingsStride);

                final int indexCount = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                final int firstIndex = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                final int vertexOffset = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                final int baseInstance = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                if (indexCount <= 0) {
                    continue;
                }

                vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
            }
        }
    }

    /** Draws all non-empty quad facings of sections in {@code queue} without camera backface culling via a single indirect draw per ChunkArea. */
    public void buildShadowBatchesIndirect(IndirectBuffer indirectBuffer, StaticQueue<RenderSection> queue,
                                           TerrainRenderType terrainRenderType, int maxAutoIndexCount) {
        buildShadowBatchesIndirect(indirectBuffer, queue, terrainRenderType, maxAutoIndexCount,
                false, 0.0f, 1.0f, 0.0f);
    }

    /**
     * Draws quad facings of sections in {@code queue} via a single indirect draw per ChunkArea.
     * When {@code cullBackFacing} is true (for CUTOUT with hardware backface culling enabled),
     * skips axis-aligned {@link QuadFacing} buckets facing away from {@code (sunDirX, sunDirY, sunDirZ)}
     * while always retaining {@link QuadFacing#UNDEFINED}. Keep {@code cullBackFacing == false} for SOLID
     * so downward-facing cave ceilings cast watertight shadows.
     */
    public void buildShadowBatchesIndirect(IndirectBuffer indirectBuffer, StaticQueue<RenderSection> queue,
                                           TerrainRenderType terrainRenderType, int maxAutoIndexCount,
                                           boolean cullBackFacing, float sunDirX, float sunDirY, float sunDirZ) {
        if (this.getAreaBuffer(terrainRenderType) == null || queue.size() == 0) {
            return;
        }

        int facingMask;
        if (cullBackFacing) {
            facingMask = 1 << UNDEFINED_FACING_IDX;
            if (sunDirX >= -0.05f) facingMask |= 1 << QuadFacing.X_POS.ordinal();
            if (sunDirY >= -0.05f) facingMask |= 1 << QuadFacing.Y_POS.ordinal();
            if (sunDirZ >= -0.05f) facingMask |= 1 << QuadFacing.Z_POS.ordinal();
            if (-sunDirX >= -0.05f) facingMask |= 1 << QuadFacing.X_NEG.ordinal();
            if (-sunDirY >= -0.05f) facingMask |= 1 << QuadFacing.Y_NEG.ordinal();
            if (-sunDirZ >= -0.05f) facingMask |= 1 << QuadFacing.Z_NEG.ordinal();
        } else {
            facingMask = (1 << QuadFacing.COUNT) - 1;
        }

        long drawParamsBasePtr = this.drawParamsPtr + (terrainRenderType.ordinal() * DrawParametersBuffer.SECTIONS * DrawParametersBuffer.FACINGS) * DrawParametersBuffer.STRIDE;
        final long facingsStride = DrawParametersBuffer.FACINGS * DrawParametersBuffer.STRIDE;

        long ptr = cmdBufferPtr;
        int drawCount = 0;

        final int[] facingOrder = (terrainRenderType == TerrainRenderType.CUTOUT)
                ? CUTOUT_FACING_ORDER
                : DEFAULT_FACING_ORDER;

        for (var iterator = queue.iterator(); iterator.hasNext(); ) {
            final RenderSection section = iterator.next();
            long drawParamsBasePtr2 = drawParamsBasePtr + (section.inAreaIndex * facingsStride);

            int indexCount = 0;
            int firstIndex = 0;
            int vertexOffset = 0;
            int baseInstance = 0;

            for (int ord = 0; ord < QuadFacing.COUNT; ord++) {
                final int i = facingOrder[ord];
                if ((facingMask & (1 << i)) == 0) {
                    continue;
                }
                long drawParamsPtr = drawParamsBasePtr2 + (long) i * DrawParametersBuffer.STRIDE;
                final int indexCount_i = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                if (indexCount_i <= 0) {
                    continue;
                }

                final int firstIndex_i = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                final int vertexOffset_i = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                final int baseInstance_i = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                if (indexCount == 0) {
                    indexCount = indexCount_i;
                    firstIndex = firstIndex_i;
                    vertexOffset = vertexOffset_i;
                    baseInstance = baseInstance_i;
                } else if (firstIndex == 0 && firstIndex_i == 0 && baseInstance_i == baseInstance
                        && vertexOffset_i == vertexOffset + (indexCount * 2) / 3
                        && indexCount + indexCount_i <= maxAutoIndexCount) {
                    indexCount += indexCount_i;
                } else if (vertexOffset_i == vertexOffset && baseInstance_i == baseInstance
                        && firstIndex_i == firstIndex + indexCount) {
                    indexCount += indexCount_i;
                } else {
                    MemoryUtil.memPutInt(ptr, indexCount);
                    MemoryUtil.memPutInt(ptr + 4, 1);
                    MemoryUtil.memPutInt(ptr + 8, firstIndex);
                    MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                    MemoryUtil.memPutInt(ptr + 16, baseInstance);
                    ptr += CMD_STRIDE;
                    drawCount++;

                    indexCount = indexCount_i;
                    firstIndex = firstIndex_i;
                    vertexOffset = vertexOffset_i;
                    baseInstance = baseInstance_i;
                }
            }

            if (indexCount > 0) {
                MemoryUtil.memPutInt(ptr, indexCount);
                MemoryUtil.memPutInt(ptr + 4, 1);
                MemoryUtil.memPutInt(ptr + 8, firstIndex);
                MemoryUtil.memPutInt(ptr + 12, vertexOffset);
                MemoryUtil.memPutInt(ptr + 16, baseInstance);
                ptr += CMD_STRIDE;
                drawCount++;
            }
        }

        if (drawCount == 0) {
            return;
        }

        cmdByteBuffer.limit(drawCount * CMD_STRIDE).position(0);
        indirectBuffer.recordCopyCmd(cmdByteBuffer);

        vkCmdDrawIndexedIndirect(Renderer.getCommandBuffer(), indirectBuffer.getId(), indirectBuffer.getOffset(), drawCount, CMD_STRIDE);
    }

    /** Draws all non-empty quad facings of sections in {@code queue} without camera backface culling (for shadow maps). */
    public void buildShadowBatchesDirect(StaticQueue<RenderSection> queue, TerrainRenderType terrainRenderType) {
        if (this.getAreaBuffer(terrainRenderType) == null || queue.size() == 0) {
            return;
        }

        VkCommandBuffer commandBuffer = Renderer.getCommandBuffer();

        long drawParamsBasePtr = this.drawParamsPtr + (terrainRenderType.ordinal() * DrawParametersBuffer.SECTIONS * DrawParametersBuffer.FACINGS) * DrawParametersBuffer.STRIDE;
        final long facingsStride = DrawParametersBuffer.FACINGS * DrawParametersBuffer.STRIDE;

        for (var iterator = queue.iterator(); iterator.hasNext(); ) {
            final RenderSection section = iterator.next();
            long drawParamsBasePtr2 = drawParamsBasePtr + (section.inAreaIndex * facingsStride);

            int indexCount = 0;
            int firstIndex = 0;
            int vertexOffset = 0;
            int baseInstance = 0;

            for (int i = 0; i < QuadFacing.COUNT; i++) {
                long drawParamsPtr = drawParamsBasePtr2 + (long) i * DrawParametersBuffer.STRIDE;
                final int indexCount_i = DrawParametersBuffer.getIndexCount(drawParamsPtr);
                if (indexCount_i <= 0) {
                    if (indexCount > 0) {
                        vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
                        indexCount = 0;
                    }
                    continue;
                }

                final int firstIndex_i = DrawParametersBuffer.getFirstIndex(drawParamsPtr);
                final int vertexOffset_i = DrawParametersBuffer.getVertexOffset(drawParamsPtr);
                final int baseInstance_i = DrawParametersBuffer.getBaseInstance(drawParamsPtr);

                if (indexCount == 0) {
                    indexCount = indexCount_i;
                    firstIndex = firstIndex_i;
                    vertexOffset = vertexOffset_i;
                    baseInstance = baseInstance_i;
                } else if (vertexOffset_i == vertexOffset && baseInstance_i == baseInstance && firstIndex_i == firstIndex + indexCount) {
                    indexCount += indexCount_i;
                } else {
                    vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
                    indexCount = indexCount_i;
                    firstIndex = firstIndex_i;
                    vertexOffset = vertexOffset_i;
                    baseInstance = baseInstance_i;
                }
            }

            if (indexCount > 0) {
                vkCmdDrawIndexed(commandBuffer, indexCount, 1, firstIndex, vertexOffset, baseInstance);
            }
        }
    }

    private int getMask(Vector3d camera, RenderSection section) {
        final int secX = section.xOffset;
        final int secY = section.yOffset;
        final int secZ = section.zOffset;

        int mask = 1 << UNDEFINED_FACING_IDX;

        mask |= camera.x - secX >= 0 ? 1 << QuadFacing.X_POS.ordinal() : 0;
        mask |= camera.y - secY >= 0 ? 1 << QuadFacing.Y_POS.ordinal() : 0;
        mask |= camera.z - secZ >= 0 ? 1 << QuadFacing.Z_POS.ordinal() : 0;
        mask |= camera.x - (secX + 16) < 0 ? 1 << QuadFacing.X_NEG.ordinal() : 0;
        mask |= camera.y - (secY + 16) < 0 ? 1 << QuadFacing.Y_NEG.ordinal() : 0;
        mask |= camera.z - (secZ + 16) < 0 ? 1 << QuadFacing.Z_NEG.ordinal() : 0;

        return mask;
    }

    public void bindBuffersForShadow(VkCommandBuffer commandBuffer, Pipeline pipeline, TerrainRenderType terrainRenderType,
                                     UBO sectionData,
                                     double camX, double camY, double camZ
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            var vertexBuffer = getAreaBuffer(terrainRenderType);
            nvkCmdBindVertexBuffers(commandBuffer, 0, 1, stack.npointer(vertexBuffer.getId()), stack.npointer(0));
            updateChunkAreaOrigin(commandBuffer, pipeline, camX, camY, camZ, stack);
        }

        UniformBuffer sectionBuf = ensureSharedSectionData(this.index);
        sectionData.getBufferSlice().set(sectionBuf, (long) this.index * sharedSectionDataStride, SECTION_DATA_BYTES);

        if (terrainRenderType == TerrainRenderType.TRANSLUCENT) {
            if (this.indexBuffer != null) {
                vkCmdBindIndexBuffer(commandBuffer, this.indexBuffer.getId(), 0, VK_INDEX_TYPE_UINT16);
            } else {
                IndexBuffer autoIdx = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
                Renderer.getDrawer().bindIndexBuffer(commandBuffer, autoIdx, autoIdx.indexType.value);
            }
        }
    }

    public void bindTranslucentGeometryBuffers(
            VkCommandBuffer commandBuffer,
            long currentTime, int fadeTimeMs, float fadeTimeInv
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            var vertexBuffer = getAreaBuffer(TerrainRenderType.TRANSLUCENT);
            nvkCmdBindVertexBuffers(commandBuffer, 0, 1, stack.npointer(vertexBuffer.getId()), stack.npointer(0));
        }
        ensureSharedSectionData(this.index);
        this.updateFadeUniform(currentTime, fadeTimeMs, fadeTimeInv);
        if (this.indexBuffer != null) {
            vkCmdBindIndexBuffer(commandBuffer, this.indexBuffer.getId(), 0, VK_INDEX_TYPE_UINT16);
        } else {
            IndexBuffer autoIdx = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(commandBuffer, autoIdx, autoIdx.indexType.value);
        }
    }

    public void bindTranslucentAreaUniforms(
            VkCommandBuffer commandBuffer, Pipeline pipeline, UBO sectionData,
            double camX, double camY, double camZ
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            updateChunkAreaOrigin(commandBuffer, pipeline, camX, camY, camZ, stack);
        }
        UniformBuffer sectionBuf = ensureSharedSectionData(this.index);
        sectionData.getBufferSlice().set(sectionBuf, (long) this.index * sharedSectionDataStride, SECTION_DATA_BYTES);
    }

    public static int appendTranslucentIndirectCmd(int drawCount, long drawParamsPtr) {
        long ptr = cmdBufferPtr + (long) drawCount * CMD_STRIDE;
        MemoryUtil.memPutInt(ptr, DrawParametersBuffer.getIndexCount(drawParamsPtr));
        MemoryUtil.memPutInt(ptr + 4L, 1);
        MemoryUtil.memPutInt(ptr + 8L, DrawParametersBuffer.getFirstIndex(drawParamsPtr));
        MemoryUtil.memPutInt(ptr + 12L, DrawParametersBuffer.getVertexOffset(drawParamsPtr));
        MemoryUtil.memPutInt(ptr + 16L, DrawParametersBuffer.getBaseInstance(drawParamsPtr));
        return drawCount + 1;
    }

    public static void flushTranslucentIndirectBatch(VkCommandBuffer commandBuffer, IndirectBuffer indirectBuffer, int drawCount) {
        if (drawCount <= 0) {
            return;
        }
        cmdByteBuffer.limit(drawCount * CMD_STRIDE).position(0);
        indirectBuffer.recordCopyCmd(cmdByteBuffer);
        vkCmdDrawIndexedIndirect(commandBuffer, indirectBuffer.getId(), indirectBuffer.getOffset(), drawCount, CMD_STRIDE);
    }

    public static void drawTranslucentDirectCmd(VkCommandBuffer commandBuffer, long drawParamsPtr) {
        vkCmdDrawIndexed(
                commandBuffer,
                DrawParametersBuffer.getIndexCount(drawParamsPtr),
                1,
                DrawParametersBuffer.getFirstIndex(drawParamsPtr),
                DrawParametersBuffer.getVertexOffset(drawParamsPtr),
                DrawParametersBuffer.getBaseInstance(drawParamsPtr)
        );
    }

    public void bindBuffers(VkCommandBuffer commandBuffer, Pipeline pipeline, TerrainRenderType terrainRenderType,
                            UBO sectionData,
                            double camX, double camY, double camZ,
                            long currentTime, int fadeTimeMs, float fadeTimeInv
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            var vertexBuffer = getAreaBuffer(terrainRenderType);
            nvkCmdBindVertexBuffers(commandBuffer, 0, 1, stack.npointer(vertexBuffer.getId()), stack.npointer(0));
            updateChunkAreaOrigin(commandBuffer, pipeline, camX, camY, camZ, stack);
        }

        UniformBuffer sectionBuf = ensureSharedSectionData(this.index);
        this.updateFadeUniform(currentTime, fadeTimeMs, fadeTimeInv);

        sectionData.getBufferSlice().set(sectionBuf, (long) this.index * sharedSectionDataStride, SECTION_DATA_BYTES);

        if (terrainRenderType == TerrainRenderType.TRANSLUCENT) {
            if (this.indexBuffer != null) {
                vkCmdBindIndexBuffer(commandBuffer, this.indexBuffer.getId(), 0, VK_INDEX_TYPE_UINT16);
            } else {
                IndexBuffer autoIdx = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
                Renderer.getDrawer().bindIndexBuffer(commandBuffer, autoIdx, autoIdx.indexType.value);
            }
        }
    }

    private boolean consumePendingDeferredRtRelease() {
        if (this.pendingDeferredRtRelease) {
            this.pendingDeferredRtRelease = false;
            return true;
        }
        return false;
    }

    /**
     * Immediately detaches current GPU buffers from this {@code DrawBuffers} so the repositioned
     * {@code ChunkArea} starts clean with zero stale draws, returning a {@link PendingBufferRelease}
     * that can be executed staggered over subsequent frames by {@code ChunkAreaManager}.
     */
    public PendingBufferRelease detachBuffersForDeferredRelease() {
        this.lastFadeUpdate = -1;

        if (!this.allocated) {
            return null;
        }

        int count = this.vertexBuffers.size() + (this.indexBuffer != null ? 1 : 0);
        AreaBuffer[] detached = new AreaBuffer[count];
        int i = 0;
        for (AreaBuffer ab : this.vertexBuffers.values()) {
            detached[i++] = ab;
        }
        this.vertexBuffers.clear();

        if (this.indexBuffer != null) {
            detached[i++] = this.indexBuffer;
            this.indexBuffer = null;
        }

        this.allocated = false;
        this.pendingDeferredRtRelease = true;
        return new PendingBufferRelease(this, this.index, detached, i);
    }

    public void releaseBuffers() {
        this.lastFadeUpdate = -1;

        boolean hadPendingRt = this.consumePendingDeferredRtRelease();
        if (!this.allocated && !hadPendingRt)
            return;

        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        RtAccelerationManager rt = hwr != null ? hwr.getRtAccelerationManager() : null;
        if (rt != null && rt.isActive()) {
            rt.onChunkAreaReleased(this.index);
        }

        if (!this.allocated) {
            return;
        }

        this.vertexBuffers.values().forEach(AreaBuffer::freeBuffer);
        this.vertexBuffers.clear();

        if (this.indexBuffer != null)
            this.indexBuffer.freeBuffer();
        this.indexBuffer = null;

        this.allocated = false;
    }

    public void free() {
        this.releaseBuffers();

        DrawParametersBuffer.freeBuffer(this.drawParamsPtr);
    }

    public boolean isAllocated() {
        return !this.vertexBuffers.isEmpty();
    }

    public EnumMap<TerrainRenderType, AreaBuffer> getVertexBuffers() {
        return vertexBuffers;
    }

    public AreaBuffer getIndexBuffer() {
        return indexBuffer;
    }

    public long getDrawParamsPtr() {
        return drawParamsPtr;
    }

}
