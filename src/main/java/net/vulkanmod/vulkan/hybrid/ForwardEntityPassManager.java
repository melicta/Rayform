package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.opengl.GlStateManager;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.systems.ScissorState;
import com.mojang.blaze3d.textures.FilterMode;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.minecraft.client.renderer.rendertype.RenderSetup;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.interfaces.shader.ExtendedRenderPipeline;
import net.vulkanmod.render.engine.VkCommandEncoder;
import net.vulkanmod.render.engine.VkConst;
import net.vulkanmod.render.engine.VkGpuBuffer;
import net.vulkanmod.render.engine.VkGpuDevice;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.engine.VkRenderPass;
import net.vulkanmod.render.engine.VkSampler;
import net.vulkanmod.render.engine.VkTextureView;
import net.vulkanmod.vulkan.RenderTargetKind;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.Pipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.joml.Vector3f;
import org.joml.Vector4f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Map;
import java.util.function.BiConsumer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdBeginRenderingKHR;
import static org.lwjgl.vulkan.KHRDynamicRendering.vkCmdEndRenderingKHR;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Zero-steady-state-allocation deferred replay pass for blended/emissive world entities,
 * overlays, sign text, enchantment glint, lightning, and translucent particles.
 *
 * <p>Captures immediate draws from {@code RenderTypeM.draw(MeshData)} and particle draws from
 * {@code VkCommandEncoder.executeDraw(...)} during the hybrid MRT world pass into a reusable
 * native staging arena + pooled {@link DeferredDraw} structs, then replays them in exact
 * submission order onto linear HDR {@code hdrColor} + {@code gDepth} right after
 * {@link TranslucentPassManager} and before {@link UpscalerManager} using {@code targetSignature == 3}
 * ({@code fwdFragShaderModule}).
 */
public final class ForwardEntityPassManager {

    public static final int INITIAL_ARENA_BYTES = 256 * 1024;
    public static final int INITIAL_DRAW_POOL = 64;
    public static final int MAX_CAPTURED_TEXTURES = 4;
    public static final int MAX_CAPTURED_UNIFORMS = 6;
    private static final int ARENA_ALIGN = 16;
    private static final Vector4f IDENTITY_COLOR = new Vector4f(1.0f, 1.0f, 1.0f, 1.0f);
    private static final Vector3f ZERO_MODEL_OFFSET = new Vector3f(0.0f, 0.0f, 0.0f);

    static final class DeferredDraw {
        boolean isEncoderDraw;
        RenderPipeline renderPipeline;
        @Nullable String renderTypeName;
        VertexFormat.Mode mode;
        VertexFormat vertexFormat;
        VertexFormat.IndexType indexType;
        int vertexOffset;
        int firstIndex;
        int vertexCount;
        int instanceCount;

        // Immediate draw staging arena spans & DynamicTransforms inputs
        int vertexArenaOffset;
        int vertexBytes;
        int indexArenaOffset;
        int indexBytes;
        final Matrix4f modelView = new Matrix4f();
        final Matrix4f textureMat = new Matrix4f();

        // Encoder draw GPU buffers & snapshotted UBO slices
        VkGpuBuffer vertexGpuBuffer;
        VkGpuBuffer indexGpuBuffer;
        boolean hasIndexBuffer;
        final String[] uniformNames = new String[MAX_CAPTURED_UNIFORMS];
        final int[] uniformArenaOffsets = new int[MAX_CAPTURED_UNIFORMS];
        final int[] uniformLengths = new int[MAX_CAPTURED_UNIFORMS];
        int uniformCount;

        // Bound textures (up to 4)
        final String[] texNames = new String[MAX_CAPTURED_TEXTURES];
        final VkTextureView[] texViews = new VkTextureView[MAX_CAPTURED_TEXTURES];
        final VkSampler[] texSamplers = new VkSampler[MAX_CAPTURED_TEXTURES];
        int texCount;

        // Scissor state
        boolean scissorEnabled;
        int scissorX;
        int scissorY;
        int scissorW;
        int scissorH;

        void clearReferences() {
            this.renderPipeline = null;
            this.renderTypeName = null;
            this.mode = null;
            this.vertexFormat = null;
            this.indexType = null;
            this.vertexGpuBuffer = null;
            this.indexGpuBuffer = null;
            this.hasIndexBuffer = false;
            for (int i = 0; i < this.texCount; i++) {
                this.texNames[i] = null;
                this.texViews[i] = null;
                this.texSamplers[i] = null;
            }
            this.texCount = 0;
            for (int i = 0; i < this.uniformCount; i++) {
                this.uniformNames[i] = null;
            }
            this.uniformCount = 0;
        }
    }

    private ByteBuffer stagingArena;
    private ByteBuffer stagingViewA;
    private ByteBuffer stagingViewB;
    private long stagingArenaPtr;
    private int stagingCapacity;
    private int arenaOffset;

    private DeferredDraw[] drawPool;
    private int activeDrawCount;
    private boolean replaying;

    private final VulkanImage[] savedTextures = new VulkanImage[MAX_CAPTURED_TEXTURES];
    private DeferredDraw captureTargetDraw;
    private final BiConsumer<String, RenderSetup.TextureAndSampler> captureRenderTypeTexConsumer = this::captureRenderTypeTexture;
    private final BiConsumer<String, GpuBufferSlice> captureUniformSliceConsumer = this::captureUniformSlice;
    private final BiConsumer<String, VkRenderPass.TextureViewAndSampler> captureEncoderTexConsumer = this::captureEncoderTexture;
    private boolean lastScissorEnabled;
    private int lastScissorX;
    private int lastScissorY;
    private int lastScissorW;
    private int lastScissorH;

    // Active dynamic-rendering scope state (registered with Renderer so flushCmds() can
    // suspend/resume the pass across a mid-replay command buffer submit). Zero-alloc: the
    // scope object is created once and its targets are plain fields.
    private VulkanImage scopeHdr;
    private VulkanImage scopeDepth;
    private int scopeWidth;
    private int scopeHeight;
    private VkCommandEncoder scopeEncoder;
    private boolean scopeRenderingOpen;
    private final Renderer.DynamicRenderScope forwardScope = new Renderer.DynamicRenderScope() {
        @Override
        public void suspend(VkCommandBuffer cmd) {
            if (ForwardEntityPassManager.this.scopeRenderingOpen) {
                vkCmdEndRenderingKHR(cmd);
                ForwardEntityPassManager.this.scopeRenderingOpen = false;
            }
        }

        @Override
        public void resume(VkCommandBuffer cmd) {
            ForwardEntityPassManager self = ForwardEntityPassManager.this;
            if (self.scopeRenderingOpen || self.scopeHdr == null || self.scopeDepth == null) {
                return;
            }
            try (MemoryStack stack = stackPush()) {
                self.beginForwardRendering(stack, cmd);
            }
            if (self.scopeEncoder != null) {
                self.scopeEncoder.invalidateCachedPipelineState();
            }
        }
    };

    public ForwardEntityPassManager() {
        allocateArena(INITIAL_ARENA_BYTES);
        this.drawPool = new DeferredDraw[INITIAL_DRAW_POOL];
        for (int i = 0; i < INITIAL_DRAW_POOL; i++) {
            this.drawPool[i] = new DeferredDraw();
        }
    }

    private void allocateArena(int bytes) {
        int cap = Math.max(INITIAL_ARENA_BYTES, alignUp(bytes, ARENA_ALIGN));
        this.stagingArena = MemoryUtil.memAlloc(cap);
        this.stagingArenaPtr = MemoryUtil.memAddress(this.stagingArena);
        this.stagingViewA = this.stagingArena.duplicate();
        this.stagingViewB = this.stagingArena.duplicate();
        this.stagingCapacity = cap;
    }

    private void ensureArenaSpace(int extraBytes) {
        int alignedStart = alignUp(this.arenaOffset, ARENA_ALIGN);
        long needed = (long) alignedStart + extraBytes;
        if (needed <= this.stagingCapacity) {
            return;
        }
        long newCap = this.stagingCapacity;
        while (newCap < needed) {
            newCap = Math.min(newCap * 2L, 64L * 1024L * 1024L);
            if (newCap < needed && newCap == 64L * 1024L * 1024L) {
                newCap = alignUp((int) needed, ARENA_ALIGN);
                break;
            }
        }
        ByteBuffer newBuf = MemoryUtil.memAlloc((int) newCap);
        long newPtr = MemoryUtil.memAddress(newBuf);
        if (this.arenaOffset > 0 && this.stagingArenaPtr != 0L) {
            MemoryUtil.memCopy(this.stagingArenaPtr, newPtr, this.arenaOffset);
        }
        if (this.stagingArena != null) {
            MemoryUtil.memFree(this.stagingArena);
        }
        this.stagingArena = newBuf;
        this.stagingArenaPtr = newPtr;
        this.stagingViewA = newBuf.duplicate();
        this.stagingViewB = newBuf.duplicate();
        this.stagingCapacity = (int) newCap;
    }

    int stageBytes(ByteBuffer src, int byteLen) {
        if (src == null || byteLen <= 0) {
            return -1;
        }
        int offset = alignUp(this.arenaOffset, ARENA_ALIGN);
        ensureArenaSpace(byteLen);
        if (src.isDirect()) {
            MemoryUtil.memCopy(MemoryUtil.memAddress(src), this.stagingArenaPtr + offset, byteLen);
        } else {
            int pos = src.position();
            for (int i = 0; i < byteLen; i++) {
                MemoryUtil.memPutByte(this.stagingArenaPtr + offset + i, src.get(pos + i));
            }
        }
        this.arenaOffset = offset + byteLen;
        return offset;
    }

    int stageRawPtr(long srcPtr, int byteLen) {
        if (srcPtr == 0L || byteLen <= 0) {
            return -1;
        }
        int offset = alignUp(this.arenaOffset, ARENA_ALIGN);
        ensureArenaSpace(byteLen);
        MemoryUtil.memCopy(srcPtr, this.stagingArenaPtr + offset, byteLen);
        this.arenaOffset = offset + byteLen;
        return offset;
    }

    DeferredDraw acquireDrawSlot() {
        if (this.activeDrawCount >= this.drawPool.length) {
            int oldLen = this.drawPool.length;
            int newLen = oldLen * 2;
            this.drawPool = Arrays.copyOf(this.drawPool, newLen);
            for (int i = oldLen; i < newLen; i++) {
                this.drawPool[i] = new DeferredDraw();
            }
        }
        return this.drawPool[this.activeDrawCount++];
    }

    public boolean isReplaying() {
        return this.replaying;
    }

    public int getActiveDrawCount() {
        return this.activeDrawCount;
    }

    public int getArenaUsedBytes() {
        return this.arenaOffset;
    }

    public int getArenaCapacityBytes() {
        return this.stagingCapacity;
    }

    public int getDrawPoolCapacity() {
        return this.drawPool != null ? this.drawPool.length : 0;
    }

    public void resetFrame() {
        for (int i = 0; i < this.activeDrawCount; i++) {
            this.drawPool[i].clearReferences();
        }
        this.activeDrawCount = 0;
        this.arenaOffset = 0;
    }

    /**
     * Captures a blended immediate draw from {@code RenderTypeM.draw(MeshData)} into the staging arena.
     */
    public boolean recordImmediateDraw(
            RenderPipeline renderPipeline,
            @Nullable String renderTypeName,
            ByteBuffer vertexData,
            @Nullable ByteBuffer indexData,
            VertexFormat.Mode mode,
            VertexFormat vertexFormat,
            int vertexCount,
            @Nullable VertexFormat.IndexType indexType,
            Matrix4fc modelView,
            Matrix4fc textureMat,
            Map<String, RenderSetup.TextureAndSampler> textures,
            ScissorState scissorState
    ) {
        if (this.replaying || renderPipeline == null || vertexData == null || vertexFormat == null || vertexCount <= 0) {
            return false;
        }
        int vBytes = vertexFormat.getVertexSize() * vertexCount;
        if (vBytes <= 0 || vBytes > vertexData.remaining()) {
            return false;
        }
        int vOff = stageBytes(vertexData, vBytes);
        int iOff = -1;
        int iBytes = 0;
        if (indexData != null && indexData.remaining() > 0) {
            iBytes = indexData.remaining();
            iOff = stageBytes(indexData, iBytes);
        }

        DeferredDraw d = acquireDrawSlot();
        d.isEncoderDraw = false;
        d.renderPipeline = renderPipeline;
        d.renderTypeName = renderTypeName;
        d.mode = mode;
        d.vertexFormat = vertexFormat;
        d.indexType = indexType;
        d.vertexOffset = 0;
        d.firstIndex = 0;
        d.vertexCount = vertexCount;
        d.instanceCount = 1;
        d.vertexArenaOffset = vOff;
        d.vertexBytes = vBytes;
        d.indexArenaOffset = iOff;
        d.indexBytes = iBytes;
        d.modelView.set(modelView);
        d.textureMat.set(textureMat);

        d.texCount = 0;
        if (textures != null && !textures.isEmpty()) {
            this.captureTargetDraw = d;
            try {
                textures.forEach(this.captureRenderTypeTexConsumer);
            } finally {
                this.captureTargetDraw = null;
            }
        }

        if (scissorState != null && scissorState.enabled()) {
            d.scissorEnabled = true;
            d.scissorX = scissorState.x();
            d.scissorY = scissorState.y();
            d.scissorW = scissorState.width();
            d.scissorH = scissorState.height();
        } else {
            d.scissorEnabled = false;
        }
        return true;
    }

    /**
     * Captures a blended encoder draw (such as {@code TRANSLUCENT_PARTICLE} from
     * {@code ParticleFeatureRenderer}) during the hybrid world pass.
     */
    public boolean recordEncoderDraw(
            VkRenderPass renderPass,
            int vertexOffset,
            int firstIndex,
            int vertexCount,
            @Nullable VertexFormat.IndexType indexType,
            int instanceCount
    ) {
        if (this.replaying || renderPass == null || vertexCount <= 0) {
            return false;
        }
        RenderPipeline renderPipeline = renderPass.getPipeline();
        if (renderPipeline == null) {
            return false;
        }
        GpuBuffer vbRaw = renderPass.getVertexBuffer(0);
        if (!(vbRaw instanceof VkGpuBuffer vkVb) || vkVb.isClosed()) {
            return false;
        }
        GpuBuffer ibRaw = renderPass.getIndexBuffer();
        VkGpuBuffer vkIb = (ibRaw instanceof VkGpuBuffer ib && !ib.isClosed()) ? ib : null;

        DeferredDraw d = acquireDrawSlot();
        d.isEncoderDraw = true;
        d.renderPipeline = renderPipeline;
        d.mode = renderPipeline.getVertexFormatMode();
        d.vertexFormat = renderPipeline.getVertexFormat();
        d.indexType = indexType != null ? indexType : VertexFormat.IndexType.SHORT;
        d.vertexOffset = Math.max(0, vertexOffset);
        d.firstIndex = Math.max(0, firstIndex);
        d.vertexCount = vertexCount;
        d.instanceCount = Math.max(1, instanceCount);
        d.vertexGpuBuffer = vkVb;
        d.indexGpuBuffer = vkIb;
        d.hasIndexBuffer = (ibRaw != null);

        // Snapshot bound uniform slices (DynamicTransforms, Projection, Fog, Globals) into arena
        d.uniformCount = 0;
        Map<String, GpuBufferSlice> uniformSlices = renderPass.getUniformSlices();
        if (!uniformSlices.isEmpty()) {
            this.captureTargetDraw = d;
            try {
                uniformSlices.forEach(this.captureUniformSliceConsumer);
            } finally {
                this.captureTargetDraw = null;
            }
        }

        d.texCount = 0;
        Map<String, VkRenderPass.TextureViewAndSampler> samplerBindings = renderPass.getSamplerBindings();
        if (!samplerBindings.isEmpty()) {
            this.captureTargetDraw = d;
            try {
                samplerBindings.forEach(this.captureEncoderTexConsumer);
            } finally {
                this.captureTargetDraw = null;
            }
        }

        if (renderPass.isScissorEnabled()) {
            d.scissorEnabled = true;
            d.scissorX = renderPass.getScissorX();
            d.scissorY = renderPass.getScissorY();
            d.scissorW = renderPass.getScissorWidth();
            d.scissorH = renderPass.getScissorHeight();
        } else {
            d.scissorEnabled = false;
        }
        return true;
    }

    private void captureRenderTypeTexture(String name, RenderSetup.TextureAndSampler ts) {
        DeferredDraw d = this.captureTargetDraw;
        if (d == null || d.texCount >= MAX_CAPTURED_TEXTURES || ts == null) {
            return;
        }
        if (ts.textureView() instanceof VkTextureView vView && ts.sampler() instanceof VkSampler vSamp) {
            int idx = d.texCount++;
            d.texNames[idx] = name;
            d.texViews[idx] = vView;
            d.texSamplers[idx] = vSamp;
        }
    }

    private void captureUniformSlice(String name, GpuBufferSlice slice) {
        DeferredDraw d = this.captureTargetDraw;
        if (d == null || d.uniformCount >= MAX_CAPTURED_UNIFORMS || slice == null) {
            return;
        }
        if (!(slice.buffer() instanceof VkGpuBuffer uBuf) || uBuf.isClosed()) {
            return;
        }
        int len = (int) slice.length();
        if (len <= 0 || slice.offset() < 0L || slice.offset() + len > uBuf.size()) {
            return;
        }
        long srcPtr = 0L;
        if (uBuf.hasCpuShadow()) {
            srcPtr = uBuf.getCpuShadowPtr() + slice.offset();
        } else if (uBuf.getBuffer() != null && uBuf.getBuffer().getDataPtr() != 0L) {
            srcPtr = uBuf.getBuffer().getDataPtr() + slice.offset();
        }
        if (srcPtr != 0L) {
            int off = stageRawPtr(srcPtr, len);
            if (off >= 0) {
                int idx = d.uniformCount++;
                d.uniformNames[idx] = name;
                d.uniformArenaOffsets[idx] = off;
                d.uniformLengths[idx] = len;
            }
        }
    }

    private void captureEncoderTexture(String name, VkRenderPass.TextureViewAndSampler ts) {
        DeferredDraw d = this.captureTargetDraw;
        if (d == null || d.texCount >= MAX_CAPTURED_TEXTURES || ts == null) {
            return;
        }
        if (ts.view() != null && ts.sampler() != null) {
            int idx = d.texCount++;
            d.texNames[idx] = name;
            d.texViews[idx] = ts.view();
            d.texSamplers[idx] = ts.sampler();
        }
    }

    /**
     * Replays all deferred blended/emissive entity, overlay, text, and particle draws onto
     * {@code hdrColor} + {@code gDepth} using {@code targetSignature == 3} ({@code fwdFragShaderModule}),
     * then transitions {@code hdrColor} and {@code gDepth} cleanly to {@code SHADER_READ_ONLY_OPTIMAL}.
     */
    public void render(
            VkCommandBuffer cmd,
            MrtGbuffer gbuffer,
            VulkanImage hdrColor,
            int renderWidth,
            int renderHeight
    ) {
        if (this.activeDrawCount == 0 || cmd == null || gbuffer == null || hdrColor == null) {
            resetFrame();
            return;
        }
        VulkanImage gDepth = gbuffer.getDepth();
        if (gDepth == null) {
            resetFrame();
            return;
        }

        Renderer renderer = Renderer.getInstance();
        VkCommandEncoder encoder = (VkCommandEncoder) RenderSystem.getDevice().createCommandEncoder();
        boolean prevDyn = renderer.isDynamicRenderingActive();
        int prevSig = renderer.getActiveTargetSignature();

        for (int i = 0; i < MAX_CAPTURED_TEXTURES; i++) {
            this.savedTextures[i] = VTextureSelector.getImage(i);
        }

        boolean renderingStarted = false;
        this.replaying = true;
        try {
            Renderer.pushDebugSection("Hybrid_ForwardEntities");
            renderer.endRenderPass(cmd);

            this.scopeHdr = hdrColor;
            this.scopeDepth = gDepth;
            this.scopeWidth = renderWidth;
            this.scopeHeight = renderHeight;
            this.scopeEncoder = encoder;
            try (MemoryStack stack = stackPush()) {
                beginForwardRendering(stack, cmd);
            }
            renderingStarted = true;
            renderer.beginDynamicRenderScope(this.forwardScope);
            renderer.setActiveTargetSignature(RenderTargetKind.LINEAR_HDR_FORWARD);
            renderer.setBoundFramebuffer(gbuffer.asFramebuffer());

            encoder.invalidateCachedPipelineState();

            GpuBufferSlice projSlice = RenderSystem.getProjectionMatrixBuffer();
            GpuBufferSlice fogSlice = RenderSystem.getShaderFog();
            GpuBuffer globalsBuf = RenderSystem.getGlobalSettingsUniform();
            GpuBufferSlice lightsSlice = RenderSystem.getShaderLights();

            for (int i = 0; i < this.activeDrawCount; i++) {
                replayDraw(cmd, renderer, encoder, this.drawPool[i], renderWidth, renderHeight,
                        projSlice, fogSlice, globalsBuf, lightsSlice);
            }
        } finally {
            this.replaying = false;
            if (renderingStarted) {
                try {
                    // Renderer.flushCmds() may have suspended/resumed us on the re-begun command
                    // buffer (same VkCommandBuffer handle): only end if the pass is still open.
                    this.forwardScope.suspend(cmd);
                } finally {
                    renderer.endDynamicRenderScope(this.forwardScope);
                    renderer.setDynamicRenderingActive(prevDyn);
                    renderer.setActiveTargetSignature(prevSig);
                    renderer.setBoundFramebuffer(null);
                }
            }
            this.scopeRenderingOpen = false;
            this.scopeHdr = null;
            this.scopeDepth = null;
            this.scopeEncoder = null;
            try (MemoryStack stack = stackPush()) {
                transitionToShaderRead(stack, cmd, hdrColor);
                transitionToShaderRead(stack, cmd, gDepth);
            }
            for (int i = 0; i < MAX_CAPTURED_TEXTURES; i++) {
                VTextureSelector.bindTexture(i, this.savedTextures[i]);
                this.savedTextures[i] = null;
            }
            VRenderSystem.enableCull();
            VRenderSystem.blendFuncSeparate(
                    VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO
            );
            GlStateManager._disableBlend();
            GlStateManager._enableDepthTest();
            GlStateManager._depthMask(true);
            GlStateManager._colorMask(true, true, true, true);
            GlStateManager._disablePolygonOffset();
            GlStateManager._disableScissorTest();
            encoder.invalidateCachedPipelineState();
            VkGlFramebuffer.resetBoundFramebuffer();
            Renderer.popDebugSection();
            resetFrame();
        }
    }

    private void replayDraw(
            VkCommandBuffer cmd,
            Renderer renderer,
            VkCommandEncoder encoder,
            DeferredDraw d,
            int renderWidth,
            int renderHeight,
            GpuBufferSlice projSlice,
            GpuBufferSlice fogSlice,
            GpuBuffer globalsBuf,
            GpuBufferSlice lightsSlice
    ) {
        if (d.renderPipeline == null) {
            return;
        }
        ExtendedRenderPipeline ext = ExtendedRenderPipeline.of(d.renderPipeline);
        if (ext.getPipeline() == null) {
            ((VkGpuDevice) RenderSystem.getDevice()).compilePipeline(d.renderPipeline);
        }
        Pipeline pipeline = ext.getPipeline();
        if (!(pipeline instanceof GraphicsPipeline gfxPipeline)) {
            return;
        }

        encoder.applyPipelineState(d.renderPipeline, d.renderTypeName);

        // Bind UBOs
        if (!d.isEncoderDraw) {
            GpuBufferSlice dynSlice = RenderSystem.getDynamicUniforms()
                    .writeTransform(d.modelView, IDENTITY_COLOR, ZERO_MODEL_OFFSET, d.textureMat);

            for (UBO ubo : pipeline.getBuffers()) {
                if ("Globals".equals(ubo.name)) {
                    bindUboFromBuffer(ubo, globalsBuf);
                } else {
                    GpuBufferSlice slice = switch (ubo.name) {
                        case "DynamicTransforms" -> dynSlice;
                        case "Projection" -> projSlice;
                        case "Fog" -> fogSlice;
                        case "Lighting" -> lightsSlice;
                        default -> null;
                    };
                    bindUboFromSlice(ubo, slice);
                }
            }
        } else {
            for (UBO ubo : pipeline.getBuffers()) {
                int capIdx = findCapturedUniform(d, ubo.name);
                if (capIdx >= 0) {
                    ubo.setRawCopySource(
                            this.stagingArenaPtr + d.uniformArenaOffsets[capIdx],
                            d.uniformLengths[capIdx]);
                    ubo.setUseGlobalBuffer(true);
                    ubo.setUpdate(true);
                } else if ("Globals".equals(ubo.name)) {
                    bindUboFromBuffer(ubo, globalsBuf);
                } else {
                    GpuBufferSlice slice = switch (ubo.name) {
                        case "Projection" -> projSlice;
                        case "Fog" -> fogSlice;
                        case "Lighting" -> lightsSlice;
                        default -> null;
                    };
                    bindUboFromSlice(ubo, slice);
                }
            }
        }

        // Validate captured textures & GPU buffers before issuing Vulkan state/draws
        if (d.isEncoderDraw) {
            if (d.vertexGpuBuffer == null || d.vertexGpuBuffer.isClosed() || d.vertexGpuBuffer.getBuffer() == null) {
                return;
            }
            if (d.hasIndexBuffer && (d.indexGpuBuffer == null || d.indexGpuBuffer.isClosed() || d.indexGpuBuffer.getBuffer() == null)) {
                return;
            }
        }
        for (ImageDescriptor imageDescriptor : pipeline.getImageDescriptors()) {
            int tIdx = findCapturedTexture(d, imageDescriptor.name);
            if (tIdx >= 0) {
                VkTextureView view = d.texViews[tIdx];
                VkGpuTexture gpuTexture = (view != null) ? view.texture() : null;
                if (gpuTexture == null || gpuTexture.isClosed() || gpuTexture.getVulkanImage() == null) {
                    return;
                }
            }
        }

        // Bind textures & entity pixel-art AA linear filter + upscale mip bias / anisotropy when applicable
        boolean useEntityLinearFilter = VkGpuDevice.isHybridEntityPixelArtPipeline(d.renderPipeline);
        float mipLodBias = SamplerManager.getHybridUpscaleMipBias();
        boolean deviceSupportsAniso = DeviceManager.device != null
                && DeviceManager.device.availableFeatures.features().samplerAnisotropy()
                && DeviceManager.deviceProperties() != null
                && DeviceManager.deviceProperties().limits().maxSamplerAnisotropy() >= 1.0f;
        int deviceMaxAniso = deviceSupportsAniso
                ? Math.max(1, (int) Math.floor(DeviceManager.deviceProperties().limits().maxSamplerAnisotropy()))
                : 1;
        for (ImageDescriptor imageDescriptor : pipeline.getImageDescriptors()) {
            int tIdx = findCapturedTexture(d, imageDescriptor.name);
            if (tIdx < 0) {
                continue;
            }
            VkTextureView view = d.texViews[tIdx];
            VkSampler origSampler = d.texSamplers[tIdx];
            VkGpuTexture gpuTexture = view.texture();
            VulkanImage vkImg = gpuTexture.getVulkanImage();
            GlStateManager._activeTexture(33984 + imageDescriptor.imageIdx);
            GlStateManager._bindTexture(gpuTexture.glId());

            long samplerId = origSampler.getId();
            if ("Sampler0".equals(imageDescriptor.name)) {
                float maxLod = Math.max(0.0f, (float) (vkImg.mipLevels - 1));
                float effBias = (maxLod > 0.0f) ? mipLodBias : 0.0f;
                if (useEntityLinearFilter
                        && origSampler.getMinFilter() == FilterMode.NEAREST
                        && origSampler.getMagFilter() == FilterMode.NEAREST) {
                    boolean useAniso = deviceSupportsAniso && deviceMaxAniso >= 2 && maxLod > 0.0f;
                    float effAniso = useAniso ? (float) Math.min(Math.max(4, origSampler.getMaxAnisotropy()), deviceMaxAniso) : 1.0f;
                    samplerId = SamplerManager.getSampler(
                            VkConst.of(origSampler.getAddressModeU()),
                            VkConst.of(origSampler.getAddressModeV()),
                            VK_FILTER_LINEAR,
                            VK_FILTER_LINEAR,
                            VK_SAMPLER_MIPMAP_MODE_LINEAR,
                            maxLod,
                            useAniso,
                            effAniso,
                            -1,
                            effBias
                    );
                } else if (effBias != 0.0f) {
                    boolean useAniso = deviceSupportsAniso && deviceMaxAniso >= 2;
                    float effAniso = useAniso ? (float) Math.min(Math.max(4, origSampler.getMaxAnisotropy()), deviceMaxAniso) : 1.0f;
                    samplerId = SamplerManager.getSampler(
                            VkConst.of(origSampler.getAddressModeU()),
                            VkConst.of(origSampler.getAddressModeV()),
                            VkConst.of(origSampler.getMinFilter()),
                            VkConst.of(origSampler.getMagFilter()),
                            VK_SAMPLER_MIPMAP_MODE_LINEAR,
                            maxLod,
                            useAniso,
                            effAniso,
                            -1,
                            effBias
                    );
                }
            }
            vkImg.setSampler(samplerId);
        }

        // Apply scissor only when changed (clamped strictly to [0, renderWidth] x [0, renderHeight] so VkRect2D.offset >= 0)
        if (d.scissorEnabled) {
            int sx = Math.clamp(d.scissorX, 0, renderWidth);
            int sy = Math.clamp(d.scissorY, 0, renderHeight);
            int sw = Math.clamp(d.scissorW, 0, renderWidth - sx);
            int sh = Math.clamp(d.scissorH, 0, renderHeight - sy);
            if (!this.lastScissorEnabled
                    || sx != this.lastScissorX
                    || sy != this.lastScissorY
                    || sw != this.lastScissorW
                    || sh != this.lastScissorH) {
                Renderer.setScissor(sx, sy, sw, sh);
                this.lastScissorEnabled = true;
                this.lastScissorX = sx;
                this.lastScissorY = sy;
                this.lastScissorW = sw;
                this.lastScissorH = sh;
            }
        } else if (this.lastScissorEnabled) {
            Renderer.setScissor(0, 0, renderWidth, renderHeight);
            this.lastScissorEnabled = false;
            this.lastScissorX = 0;
            this.lastScissorY = 0;
            this.lastScissorW = renderWidth;
            this.lastScissorH = renderHeight;
        }

        renderer.bindGraphicsPipeline(gfxPipeline);
        renderer.uploadAndBindUBOs(gfxPipeline);

        if (!d.isEncoderDraw) {
            this.stagingViewA.clear();
            this.stagingViewA.position(d.vertexArenaOffset).limit(d.vertexArenaOffset + d.vertexBytes);
            ByteBuffer idxBuf = null;
            if (d.indexArenaOffset >= 0 && d.indexBytes > 0) {
                this.stagingViewB.clear();
                this.stagingViewB.position(d.indexArenaOffset).limit(d.indexArenaOffset + d.indexBytes);
                idxBuf = this.stagingViewB;
            }
            Renderer.getDrawer().draw(this.stagingViewA, idxBuf, d.mode, d.vertexFormat, d.vertexCount);
        } else {
            try (MemoryStack stack = stackPush()) {
                vkCmdBindVertexBuffers(
                        cmd, 0,
                        stack.longs(d.vertexGpuBuffer.getBuffer().getId()),
                        stack.longs(d.vertexGpuBuffer.getOffset())
                );
                if (d.hasIndexBuffer) {
                    int vkIdxType = (d.indexType == VertexFormat.IndexType.INT)
                            ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                    vkCmdBindIndexBuffer(
                            cmd,
                            d.indexGpuBuffer.getBuffer().getId(),
                            d.indexGpuBuffer.getOffset(),
                            vkIdxType
                    );
                    vkCmdDrawIndexed(cmd, d.vertexCount, d.instanceCount, d.firstIndex, d.vertexOffset, 0);
                } else {
                    var autoIdx = Renderer.getDrawer().getAutoIndexBuffer(d.mode, d.vertexCount);
                    if (autoIdx != null) {
                        int idxCnt = autoIdx.getIndexCount(d.vertexCount);
                        vkCmdBindIndexBuffer(cmd, autoIdx.getIndexBuffer().getId(), 0L, autoIdx.getIndexBuffer().indexType.value);
                        vkCmdDrawIndexed(cmd, idxCnt, d.instanceCount, d.firstIndex, d.vertexOffset, 0);
                    } else {
                        vkCmdDraw(cmd, d.vertexCount, d.instanceCount, d.vertexOffset, 0);
                    }
                }
            }
        }
    }

    private static void bindUboFromBuffer(UBO ubo, @Nullable GpuBuffer buf) {
        if (!(buf instanceof VkGpuBuffer gpuBuffer) || gpuBuffer.isClosed()) {
            ubo.clearRawCopySource();
            ubo.setUseGlobalBuffer(true);
            ubo.setUpdate(true);
            return;
        }
        int len = (int) gpuBuffer.size();
        if (gpuBuffer.hasCpuShadow()) {
            ubo.setRawCopySource(gpuBuffer.getCpuShadowPtr(), len);
            ubo.setUseGlobalBuffer(true);
            ubo.setUpdate(true);
        } else {
            ubo.clearRawCopySource();
            ubo.setUseGlobalBuffer(false);
            ubo.getBufferSlice().set(gpuBuffer.getBuffer(), 0L, len);
        }
    }

    private static void bindUboFromSlice(UBO ubo, @Nullable GpuBufferSlice slice) {
        if (slice == null || !(slice.buffer() instanceof VkGpuBuffer gpuBuffer) || gpuBuffer.isClosed()) {
            ubo.clearRawCopySource();
            ubo.setUseGlobalBuffer(true);
            ubo.setUpdate(true);
            return;
        }
        if (gpuBuffer.hasCpuShadow()) {
            ubo.setRawCopySource(gpuBuffer.getCpuShadowPtr() + slice.offset(), (int) slice.length());
            ubo.setUseGlobalBuffer(true);
            ubo.setUpdate(true);
        } else {
            ubo.clearRawCopySource();
            ubo.setUseGlobalBuffer(false);
            ubo.getBufferSlice().set(gpuBuffer.getBuffer(), slice.offset(), (int) slice.length());
        }
    }

    private static int findCapturedUniform(DeferredDraw d, String name) {
        for (int i = 0; i < d.uniformCount; i++) {
            if (name.equals(d.uniformNames[i])) {
                return i;
            }
        }
        return -1;
    }

    private static int findCapturedTexture(DeferredDraw d, String name) {
        for (int i = 0; i < d.texCount; i++) {
            if (name.equals(d.texNames[i])) {
                return i;
            }
        }
        return -1;
    }

    /**
     * Transitions the scope targets to attachment layouts (same-layout barriers make prior
     * attachment writes from a pre-flush submission visible) and opens dynamic rendering with
     * {@code LOAD_OP_LOAD} + full viewport/scissor. Used by both initial begin and
     * {@link Renderer#flushCmds()} resume.
     */
    private void beginForwardRendering(MemoryStack stack, VkCommandBuffer cmd) {
        VulkanImage hdrColor = this.scopeHdr;
        VulkanImage gDepth = this.scopeDepth;
        int renderWidth = this.scopeWidth;
        int renderHeight = this.scopeHeight;

        hdrColor.transitionTo(stack, cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR);
        gDepth.transitionTo(stack, cmd, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR);

        VkRenderingAttachmentInfo.Buffer colorAtt = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAtt.imageView(hdrColor.getImageView());
        colorAtt.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        colorAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRenderingAttachmentInfo depthAtt = VkRenderingAttachmentInfo.calloc(stack);
        depthAtt.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAtt.imageView(gDepth.getImageView());
        depthAtt.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depthAtt.loadOp(VK_ATTACHMENT_LOAD_OP_LOAD);
        depthAtt.storeOp(VK_ATTACHMENT_STORE_OP_STORE);

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(renderWidth, renderHeight);

        VkRenderingInfo info = VkRenderingInfo.calloc(stack);
        info.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        info.renderArea(renderArea);
        info.layerCount(1);
        info.pColorAttachments(colorAtt);
        info.pDepthAttachment(depthAtt);

        vkCmdBeginRenderingKHR(cmd, info);
        this.scopeRenderingOpen = true;

        VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
        viewport.x(0.0f);
        viewport.y(renderHeight);
        viewport.width(renderWidth);
        viewport.height(-renderHeight);
        viewport.minDepth(0.0f);
        viewport.maxDepth(1.0f);
        vkCmdSetViewport(cmd, 0, viewport);

        VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
        scissor.offset().set(0, 0);
        scissor.extent().set(renderWidth, renderHeight);
        vkCmdSetScissor(cmd, 0, scissor);

        this.lastScissorEnabled = false;
        this.lastScissorX = 0;
        this.lastScissorY = 0;
        this.lastScissorW = renderWidth;
        this.lastScissorH = renderHeight;
    }

    private static void transitionToShaderRead(MemoryStack stack, VkCommandBuffer cmd, VulkanImage img) {
        if (img.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return;
        }
        // gDepth is sampled by rain_streak.vsh downstream -> VERTEX in dst scope.
        img.transitionTo(stack, cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES, VK_ACCESS_2_SHADER_READ_BIT_KHR);
    }

    private static int alignUp(int value, int align) {
        return (value + align - 1) & ~(align - 1);
    }

    public void cleanUp() {
        resetFrame();
        if (this.stagingArena != null) {
            MemoryUtil.memFree(this.stagingArena);
            this.stagingArena = null;
            this.stagingViewA = null;
            this.stagingViewB = null;
            this.stagingArenaPtr = 0L;
            this.stagingCapacity = 0;
        }
    }
}
