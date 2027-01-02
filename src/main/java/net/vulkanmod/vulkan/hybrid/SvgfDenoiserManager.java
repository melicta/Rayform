package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkImageSubresourceRange;

import java.util.Map;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Split SVGF denoiser (Wave 1C + Wave P4.3) separating demodulated Direct and Diffuse GI into dedicated streams:
 * <ol>
 *     <li><b>Stream 1 — Full-Res ReLAX Direct</b> ({@code width x height}, {@code blockIrradiance}):
 *         native {@code RGBA16F} history, zero-light complete stream bypass (clearing {@code directAtrous}
 *         once when active lights drop to 0), point-to-plane disocclusion, strict foliage normal check,
 *         and 3 tile-skipped A-Trous passes ({@code step = 1} 16x16, {@code step = 2} 16x8 unpacked SMEM
 *         reusing consumed {@code dirMomPrev}, {@code step = 4} 16x8 packed 4,608 B/WG SMEM) into
 *         {@code B10G11R11_UFLOAT_PACK32} {@code directAtrous}.</li>
 *     <li><b>Stream 2 — Half-Res ReBLUR GI</b> ({@code giWidth x giHeight}, {@code giPrefilteredHalf}):
 *         native half-resolution accumulation ({@code 48f} history, CAVE-3/4, STAB-1) with point-to-plane
 *         disocclusion and 3 half-res A-Trous passes ({@code step = 1} 16x16, {@code step = 2} 16x8
 *         unpacked 4,800 B/WG SMEM, {@code step = 4} 16x8 packed 4,608 B/WG SMEM) into {@code RGBA16F}
 *         {@code giAtrous}.</li>
 * </ol>
 * Both streams overlap in Temporal, Step 1, Step 2, and Step 4 with zero extra Sync2 barriers.
 */
public class SvgfDenoiserManager {

    private static final int[] DIRECT_ATROUS_STEPS = {1, 2, 4};
    private static final int[] GI_ATROUS_STEPS = {1, 2, 4};
    private static final int[] ATROUS_WG_X = {16, 16, 16};
    private static final int[] ATROUS_WG_Y = {16, 8, 8};

    // ivec4 renderAndGiSize [0..15] + ivec4 flags [16..31] + vec4 cameraDelta [32..47] + mat4 invCurrMVP [48..111] + vec4 jitterDelta [112..127]
    public static final int PARAMS_BYTES = 128;
    // 4 KiB = 1024 uints = 32,768 16x16 tiles (supports up to 4K 240x135 with zero resize).
    private static final long TILE_MASK_BYTES = 4096L;
    private static final int HIST_MASK_RING_SIZE = 3;
    public static final int POST_WIN_B_BARRIER_COUNT = 1;

    private int width;
    private int height;
    private int giWidth;
    private int giHeight;

    // Stream 1: Full-Res ReLAX Direct
    private final VulkanImage[] directHistory = new VulkanImage[2];
    private final VulkanImage[] directMoments = new VulkanImage[2];
    private VulkanImage directAtrous;

    // Wave P7C (G1): 3-slot ring of 4 KiB 16x16 direct history bitmasks (curr, prev, prev2)
    // guaranteeing 100% zero-stale-data across ping-pong directHistory/directMoments + directAtrous.
    private final StorageBuffer[] directHistMask = new StorageBuffer[HIST_MASK_RING_SIZE];
    private StorageBuffer allOnesTileMask;
    private StorageBuffer externalDirectTileMask;

    // Stream 2: Half-Res ReBLUR GI
    private final VulkanImage[] giHistory = new VulkanImage[2];
    private final VulkanImage[] giMoments = new VulkanImage[2];
    private VulkanImage giAtrous;

    private PerFrameParamBuffer temporalParamsBuffers;
    private final ParamWriter paramWriter = new ParamWriter();

    private static final class TemporalStream {
        ComputePipeline pipeline;
        StorageBufferDescriptor paramsDesc;
        ImageDescriptor depthDesc;
        ImageDescriptor normalDesc;
        ImageDescriptor motionDesc;
        ImageDescriptor signalDesc;
        ImageDescriptor currDistDesc;
        ImageDescriptor prevDistDesc;
        ImageDescriptor prevNormDesc;
        ImageDescriptor histPrevDesc;
        ImageDescriptor momPrevDesc;
        ImageDescriptor outHistCurrDesc;
        ImageDescriptor outMomCurrDesc;
        // Stream 0 (Direct) only: 16x16 tile masks (bindings 12..15)
        StorageBufferDescriptor directTileMaskDesc;
        StorageBufferDescriptor directHistMaskPrevDesc;
        StorageBufferDescriptor directHistMaskCurrDesc;
        StorageBufferDescriptor directHistMaskPrev2Desc;
    }

    private static final class AtrousStage {
        ComputePipeline pipeline;
        ImageDescriptor normalDesc;
        ImageDescriptor currDistDesc;
        ImageDescriptor inAtrousDesc;
        ImageDescriptor outAtrousDesc;
        ImageDescriptor inMomentsDesc;
        // Stream 0 (Direct) only: 16x16 tile masks (bindings 5..6)
        StorageBufferDescriptor directHistMaskCurrDesc;
        StorageBufferDescriptor directHistMaskPrevDesc;
    }

    private final TemporalStream directTemporal = new TemporalStream();
    private final TemporalStream giTemporal = new TemporalStream();
    private final AtrousStage[] directAtrousStages = new AtrousStage[DIRECT_ATROUS_STEPS.length];
    private final AtrousStage[] giAtrousStages = new AtrousStage[GI_ATROUS_STEPS.length];

    // Pre-allocated zero-alloc Sync2 barrier batches (Direct + GI overlapped)
    private final VulkanImage[] temporalReadBatch = new VulkanImage[4];
    private final VulkanImage[] temporalWriteBatch = new VulkanImage[4];
    private final VulkanImage[] step1ReadBatch = new VulkanImage[4];
    private final VulkanImage[] step1WriteBatch = new VulkanImage[2];
    private final VulkanImage[] step2ReadBatch = new VulkanImage[2];
    private final VulkanImage[] step2WriteBatch = new VulkanImage[2];
    private final VulkanImage[] step4ReadBatch = new VulkanImage[2];
    private final VulkanImage[] step4WriteBatch = new VulkanImage[2];
    private final VulkanImage[] finalReadBatch = new VulkanImage[2];

    // Pre-allocated zero-alloc Sync2 barrier batches (GI-only / single-stream Step 4)
    private final VulkanImage[] giTemporalReadBatch = new VulkanImage[2];
    private final VulkanImage[] giTemporalWriteBatch = new VulkanImage[2];
    private final VulkanImage[] giStep1ReadBatch = new VulkanImage[2];
    private final VulkanImage[] giStep1WriteBatch = new VulkanImage[1];
    private final VulkanImage[] giStep2ReadBatch = new VulkanImage[1];
    private final VulkanImage[] giStep2WriteBatch = new VulkanImage[1];
    private final VulkanImage[] singleStep4ReadBatch = new VulkanImage[1];
    private final VulkanImage[] singleStep4WriteBatch = new VulkanImage[1];
    private final VulkanImage[] directClearBatch = new VulkanImage[5];

    private int histPing = 0;
    private int histMaskSlot = 0;
    private int frameCounter = 0;
    private boolean hasHistory = false;
    private boolean directHistoryValid = false;
    private boolean directOutputZeroed = false;
    private boolean allOnesMaskInitialized = false;
    private boolean masksEverFilled = false;
    private boolean pendingMaskClear = true;
    private boolean postWinBBarrierRecorded = false;
    private boolean preTemporalFillRecorded = false;
    private int preTemporalFilledSlot = -1;
    private Boolean lightGiDenoiseOverride = null;

    /**
     * Explicitly enables/disables 2-pass light half-res ReBLUR GI ({@code step = 1, 2}, skipping
     * {@code step = 4}). When unset, automatically activates whenever Half-Res ReSTIR GI is active.
     */
    public void setLightGiDenoise(boolean enabled) {
        this.lightGiDenoiseOverride = enabled;
    }

    public boolean isLightGiDenoise(GiManager giManager) {
        if (this.lightGiDenoiseOverride != null) {
            return this.lightGiDenoiseOverride;
        }
        // Keep full 3-pass Half-Res ReBLUR A-Trous {1, 2, 4} (packed 4,608 B/WG step=4 SMEM)
        // by default even with ReSTIR GI so dim ceiling/floor bounce GI stays smooth and mottle-free.
        return false;
    }

    public void init(int width, int height, int framesNum) {
        updateDimensions(width, height);
        createImages();
        allocateTileMaskBuffers();
        allocateParamsBuffers(framesNum);
        createPipelines();
    }

    private void allocateTileMaskBuffers() {
        freeTileMaskBuffers();
        for (int i = 0; i < HIST_MASK_RING_SIZE; i++) {
            this.directHistMask[i] = new StorageBuffer(
                    "Hybrid SvgfDirectHistMask_" + i,
                    TILE_MASK_BYTES,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    MemoryTypes.GPU_MEM);
        }
        this.allOnesTileMask = new StorageBuffer(
                "Hybrid SvgfAllOnesTileMask",
                TILE_MASK_BYTES,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemoryTypes.GPU_MEM);
        this.allOnesMaskInitialized = false;
        this.masksEverFilled = false;
        this.pendingMaskClear = true;
        this.histMaskSlot = 0;
        this.postWinBBarrierRecorded = false;
        this.preTemporalFillRecorded = false;
        this.preTemporalFilledSlot = -1;
    }

    private void freeTileMaskBuffers() {
        for (int i = 0; i < HIST_MASK_RING_SIZE; i++) {
            if (this.directHistMask[i] != null) {
                this.directHistMask[i].scheduleFree();
                this.directHistMask[i] = null;
            }
        }
        if (this.allOnesTileMask != null) {
            this.allOnesTileMask.scheduleFree();
            this.allOnesTileMask = null;
        }
        this.externalDirectTileMask = null;
        this.allOnesMaskInitialized = false;
        this.masksEverFilled = false;
    }

    public void setDirectTileMaskBuffer(StorageBuffer buf) {
        this.externalDirectTileMask = buf;
    }

    /**
     * Folds the steady-state WAR barrier ({@code COMPUTE SHADER_READ|WRITE -> TRANSFER TRANSFER_WRITE})
     * for the upcoming frame's {@code directHistMask[curr]} slot into {@code HybridWorldRenderer}'s
     * Post-WinB barrier (0 extra pipeline barriers!). Call {@link #recordPreTemporalFill} immediately
     * after the Post-WinB barrier so the 4 KiB clear overlaps with {@code SIGMA_SUN} and {@code DIFFUSE_GI}.
     */
    public int fillPostWindowBBarriers(VkBufferMemoryBarrier2.Buffer barriers, int offset) {
        this.postWinBBarrierRecorded = false;
        if (barriers == null || this.pendingMaskClear || !this.masksEverFilled) {
            return offset;
        }
        StorageBuffer currMask = this.directHistMask[this.histMaskSlot];
        if (currMask == null) {
            return offset;
        }
        fillBufferBarrier(
                barriers.get(offset), currMask,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
        this.postWinBBarrierRecorded = true;
        this.preTemporalFilledSlot = this.histMaskSlot;
        return offset + 1;
    }

    /**
     * Issues the 4 KiB {@code vkCmdFillBuffer(..., 0)} on the upcoming frame's {@code directHistMask[curr]}
     * right after the Post-WinB barrier so it executes in parallel with {@code SIGMA_SUN}/{@code DIFFUSE_GI}.
     */
    public void recordPreTemporalFill(VkCommandBuffer cmd) {
        if (cmd == null || !this.postWinBBarrierRecorded || this.pendingMaskClear || this.preTemporalFilledSlot < 0) {
            this.postWinBBarrierRecorded = false;
            return;
        }
        StorageBuffer currMask = this.directHistMask[this.preTemporalFilledSlot];
        this.postWinBBarrierRecorded = false;
        if (currMask == null) {
            this.preTemporalFilledSlot = -1;
            return;
        }
        vkCmdFillBuffer(cmd, currMask.getId(), 0L, TILE_MASK_BYTES, 0);
        this.preTemporalFillRecorded = true;
    }

    private static void fillBufferBarrier(
            VkBufferMemoryBarrier2 barrier,
            StorageBuffer buf,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess
    ) {
        barrier.sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(srcStage)
                .srcAccessMask(srcAccess)
                .dstStageMask(dstStage)
                .dstAccessMask(dstAccess)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(buf.getId())
                .offset(0L)
                .size(TILE_MASK_BYTES);
    }

    private void updateDimensions(int w, int h) {
        this.width = Math.max(1, w);
        this.height = Math.max(1, h);
        this.giWidth = Math.max(1, this.width / 2);
        this.giHeight = Math.max(1, this.height / 2);
    }

    private static VulkanImage createClearableTarget2D(String name, int w, int h, int format, boolean linear) {
        return VulkanImage.builder(Math.max(1, w), Math.max(1, h))
                .setName(name)
                .setFormat(format)
                .setUsage(VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                .setLinearFiltering(linear)
                .setClamp(true)
                .createVulkanImage();
    }

    private void createImages() {
        for (int i = 0; i < 2; i++) {
            this.directHistory[i] = createClearableTarget2D(
                    "Hybrid SvgfDirectHistory_" + i, this.width, this.height, VK_FORMAT_R16G16B16A16_SFLOAT, false);
            this.directMoments[i] = createClearableTarget2D(
                    "Hybrid SvgfDirectMoments_" + i, this.width, this.height, VK_FORMAT_R16G16B16A16_SFLOAT, false);

            this.giHistory[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid SvgfGiHistory_" + i, this.giWidth, this.giHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
            this.giMoments[i] = HybridResourceUtil.createComputeTarget2D(
                    "Hybrid SvgfGiMoments_" + i, this.giWidth, this.giHeight, VK_FORMAT_R16G16B16A16_SFLOAT, false, true);
        }
        // Full-res Direct final output needs RGB only -> B10G11R11 (+TRANSFER_DST for 1-shot zero clear on 0-light bypass & init).
        this.directAtrous = createClearableTarget2D(
                "Hybrid SvgfDirectAtrous", this.width, this.height, VK_FORMAT_B10G11R11_UFLOAT_PACK32, true);
        // Half-res GI scratch + final output carries variance in .a across step=1/2/4 -> RGBA16F (2.36 MiB).
        this.giAtrous = HybridResourceUtil.createComputeTarget2D(
                "Hybrid SvgfGiAtrous", this.giWidth, this.giHeight, VK_FORMAT_R16G16B16A16_SFLOAT, true, true);
        this.histPing = 0;
        this.histMaskSlot = 0;
        this.hasHistory = false;
        this.directHistoryValid = false;
        this.directOutputZeroed = false;
        this.pendingMaskClear = true;
        this.postWinBBarrierRecorded = false;
        this.preTemporalFillRecorded = false;
        this.preTemporalFilledSlot = -1;
    }

    private void allocateParamsBuffers(int framesNum) {
        this.temporalParamsBuffers = new PerFrameParamBuffer("Hybrid SvgfTemporalParams", PARAMS_BYTES, framesNum);
    }

    private void createPipelines() {
        buildTemporalStream(this.directTemporal, "svgf_temporal_direct", 0);
        buildTemporalStream(this.giTemporal, "svgf_temporal_gi", 1);

        for (int s = 0; s < DIRECT_ATROUS_STEPS.length; s++) {
            this.directAtrousStages[s] = buildAtrousStage(
                    "svgf_atrous_direct_s" + DIRECT_ATROUS_STEPS[s], DIRECT_ATROUS_STEPS[s], 0);
        }
        for (int s = 0; s < GI_ATROUS_STEPS.length; s++) {
            this.giAtrousStages[s] = buildAtrousStage(
                    "svgf_atrous_gi_s" + GI_ATROUS_STEPS[s], GI_ATROUS_STEPS[s], 1);
        }
    }

    private static void buildTemporalStream(TemporalStream st, String name, int streamId) {
        st.paramsDesc = new StorageBufferDescriptor(0, "SvgfParams", VK_SHADER_STAGE_COMPUTE_BIT);
        st.depthDesc = new ImageDescriptor(1, "sampler2D", "gDepth", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.normalDesc = new ImageDescriptor(2, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.motionDesc = new ImageDescriptor(3, "sampler2D", "gMotion", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.signalDesc = new ImageDescriptor(4, "sampler2D", "inSignal", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.currDistDesc = new ImageDescriptor(5, "sampler2D", "currDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.prevDistDesc = new ImageDescriptor(6, "sampler2D", "prevDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.prevNormDesc = new ImageDescriptor(7, "sampler2D", "prevNormalHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.histPrevDesc = new ImageDescriptor(8, "sampler2D", "svgfHistoryPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.momPrevDesc = new ImageDescriptor(9, "sampler2D", "svgfMomentsPrev", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.outHistCurrDesc = new ImageDescriptor(10, "image2D", "outHistoryCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        st.outMomCurrDesc = new ImageDescriptor(11, "image2D", "outMomentsCurr", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

        ComputePipeline.Builder builder = ComputePipeline.builder(name)
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/svgf_temporal.comp")
                .setShaderDefines(Map.of("SVGF_STREAM", Integer.toString(streamId)))
                .addStorageBuffer(st.paramsDesc)
                .addImageDescriptor(st.depthDesc)
                .addImageDescriptor(st.normalDesc)
                .addImageDescriptor(st.motionDesc)
                .addImageDescriptor(st.signalDesc)
                .addImageDescriptor(st.currDistDesc)
                .addImageDescriptor(st.prevDistDesc)
                .addImageDescriptor(st.prevNormDesc)
                .addImageDescriptor(st.histPrevDesc)
                .addImageDescriptor(st.momPrevDesc)
                .addImageDescriptor(st.outHistCurrDesc)
                .addImageDescriptor(st.outMomCurrDesc);
        if (streamId == 0) {
            st.directTileMaskDesc = new StorageBufferDescriptor(12, "DirectTileMaskBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            st.directHistMaskPrevDesc = new StorageBufferDescriptor(13, "DirectHistMaskPrevBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            st.directHistMaskCurrDesc = new StorageBufferDescriptor(14, "DirectHistMaskCurrBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            st.directHistMaskPrev2Desc = new StorageBufferDescriptor(15, "DirectHistMaskPrev2Buf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addStorageBuffer(st.directTileMaskDesc)
                    .addStorageBuffer(st.directHistMaskPrevDesc)
                    .addStorageBuffer(st.directHistMaskCurrDesc)
                    .addStorageBuffer(st.directHistMaskPrev2Desc);
        }
        st.pipeline = builder.build();
    }

    private static AtrousStage buildAtrousStage(String name, int step, int streamId) {
        AtrousStage st = new AtrousStage();
        st.normalDesc = new ImageDescriptor(0, "sampler2D", "gNormalMat", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.currDistDesc = new ImageDescriptor(1, "sampler2D", "currDistHistory", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.inAtrousDesc = new ImageDescriptor(2, "sampler2D", "inAtrous", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        st.outAtrousDesc = new ImageDescriptor(3, "image2D", "outAtrous", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        st.inMomentsDesc = new ImageDescriptor(4, "sampler2D", "inMoments", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        ComputePipeline.Builder builder = ComputePipeline.builder(name)
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/svgf_atrous.comp")
                .setShaderDefines(Map.of(
                        "ATROUS_STEP", Integer.toString(step),
                        "SVGF_STREAM", Integer.toString(streamId)))
                .setPushConstantSize(16)
                .addImageDescriptor(st.normalDesc)
                .addImageDescriptor(st.currDistDesc)
                .addImageDescriptor(st.inAtrousDesc)
                .addImageDescriptor(st.outAtrousDesc)
                .addImageDescriptor(st.inMomentsDesc);
        if (streamId == 0) {
            st.directHistMaskCurrDesc = new StorageBufferDescriptor(5, "DirectHistMaskCurrBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            st.directHistMaskPrevDesc = new StorageBufferDescriptor(6, "DirectHistMaskPrevBuf", VK_SHADER_STAGE_COMPUTE_BIT);
            builder.addStorageBuffer(st.directHistMaskCurrDesc)
                    .addStorageBuffer(st.directHistMaskPrevDesc);
        }
        st.pipeline = builder.build();
        return st;
    }

    public void resize(int newWidth, int newHeight) {
        int w = Math.max(1, newWidth);
        int h = Math.max(1, newHeight);
        if (w == this.width && h == this.height) {
            return;
        }
        freeImages();
        updateDimensions(w, h);
        createImages();
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.temporalParamsBuffers != null) {
            this.temporalParamsBuffers.recreateForFrames(newFramesNum);
        } else {
            allocateParamsBuffers(newFramesNum);
        }
    }

    public void resetHistory() {
        this.hasHistory = false;
        this.directHistoryValid = false;
        this.directOutputZeroed = false;
        this.histPing = 0;
        this.histMaskSlot = 0;
        this.pendingMaskClear = true;
        this.postWinBBarrierRecorded = false;
        this.preTemporalFillRecorded = false;
        this.preTemporalFilledSlot = -1;
        this.frameCounter = 0;
    }

    private static boolean hasActiveDirectLights() {
        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        if (hwr == null) {
            return true;
        }
        LightGridManager lg = hwr.getLightGridManager();
        DynamicEntityLightManager dl = hwr.getDynamicEntityLightManager();
        int staticCnt = lg != null ? lg.getActiveLightCount() : 0;
        int dynCnt = dl != null ? dl.getActiveLightCount() : 0;
        return (staticCnt > 0) || (dynCnt > 0);
    }

    private void clearDirectImagesToZero(MemoryStack stack, VkCommandBuffer cmd) {
        this.directClearBatch[0] = this.directHistory[0];
        this.directClearBatch[1] = this.directHistory[1];
        this.directClearBatch[2] = this.directMoments[0];
        this.directClearBatch[3] = this.directMoments[1];
        this.directClearBatch[4] = this.directAtrous;

        VkImageMemoryBarrier2KHR.Buffer barriers = VkImageMemoryBarrier2KHR.calloc(this.directClearBatch.length, stack);
        int count = 0;
        for (VulkanImage img : this.directClearBatch) {
            if (img == null) {
                continue;
            }
            int oldLayout = img.getCurrentLayout();
            VulkanImage.fillBarrier2(
                    barriers.get(count++), img,
                    VulkanImage.srcStageForLayout(oldLayout),
                    VulkanImage.srcAccessForLayout(oldLayout),
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    oldLayout,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            img.setCurrentLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        }
        if (count > 0) {
            barriers.limit(count);
            VkDependencyInfoKHR dep = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(barriers);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }

        VkClearColorValue clear = VkClearColorValue.calloc(stack);
        clear.float32(0, 0.0f);
        clear.float32(1, 0.0f);
        clear.float32(2, 0.0f);
        clear.float32(3, 0.0f);
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
        for (VulkanImage img : this.directClearBatch) {
            if (img != null) {
                vkCmdClearColorImage(cmd, img.getId(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, clear, range);
            }
        }
    }

    public void render(
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            GiManager giManager,
            Matrix4f invCurrMVP,
            Vector3f cameraDelta,
            float jitterDeltaX,
            float jitterDeltaY
    ) {
        StorageBuffer paramsBuf = this.temporalParamsBuffers != null ? this.temporalParamsBuffers.get(frameIndex) : null;
        if (paramsBuf == null) {
            return;
        }

        int prevPing = 1 - this.histPing;
        VulkanImage dirHistPrev = this.directHistory[prevPing];
        VulkanImage dirMomPrev = this.directMoments[prevPing];
        VulkanImage dirHistCurr = this.directHistory[this.histPing];
        VulkanImage dirMomCurr = this.directMoments[this.histPing];

        VulkanImage giHistPrev = this.giHistory[prevPing];
        VulkanImage giMomPrev = this.giMoments[prevPing];
        VulkanImage giHistCurr = this.giHistory[this.histPing];
        VulkanImage giMomCurr = this.giMoments[this.histPing];

        boolean runDirect = hasActiveDirectLights();
        boolean validPrevGi = this.hasHistory && directLight.hasPrevFrameHistory();
        boolean validPrevDirect = runDirect && this.directHistoryValid && directLight.hasPrevFrameHistory();
        int validPrevMask = (validPrevDirect ? 1 : 0) | (validPrevGi ? 2 : 0);

        int giW = giManager.getGiWidth();
        int giH = giManager.getGiHeight();
        int giSubOffPacked = giManager.getLastSubOffsetPacked() & 3;

        writeParams(paramsBuf, giW, giH, 0, validPrevMask, giSubOffPacked, invCurrMVP, cameraDelta, jitterDeltaX, jitterDeltaY);

        int fullGx = HybridResourceUtil.divUp(this.width, 8);
        int fullGy = HybridResourceUtil.divUp(this.height, 8);
        int giGx = HybridResourceUtil.divUp(this.giWidth, 8);
        int giGy = HybridResourceUtil.divUp(this.giHeight, 8);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SVGF_DENOISE);
        Renderer.pushDebugSection("Hybrid_SplitSVGF");

        boolean lightGi = isLightGiDenoise(giManager);
        this.postWinBBarrierRecorded = false;
        int currMaskIdx = this.histMaskSlot;
        int prevMaskIdx = (currMaskIdx + HIST_MASK_RING_SIZE - 1) % HIST_MASK_RING_SIZE;
        int prev2MaskIdx = (currMaskIdx + HIST_MASK_RING_SIZE - 2) % HIST_MASK_RING_SIZE;
        StorageBuffer maskCurr = this.directHistMask[currMaskIdx];
        StorageBuffer maskPrev = this.directHistMask[prevMaskIdx];
        StorageBuffer maskPrev2 = this.directHistMask[prev2MaskIdx];
        StorageBuffer currDirectTileMask = (this.externalDirectTileMask != null)
                ? this.externalDirectTileMask
                : this.allOnesTileMask;

        try (MemoryStack stack = stackPush()) {
            // Prepare 3-slot directHistMask ring + 1-time allOnesTileMask + 1-time direct image clears.
            // Steady-state frames already had WAR folded into Post-WinB + vkCmdFillBuffer overlapped
            // with SIGMA_SUN/DIFFUSE_GI -> 0 extra pipeline barriers here!
            boolean needFullDirectReset = this.pendingMaskClear || (!runDirect && !this.directOutputZeroed);
            VkBufferMemoryBarrier2KHR.Buffer temporalMaskBarriers = null;

            if (needFullDirectReset && maskCurr != null && maskPrev != null && maskPrev2 != null && this.allOnesTileMask != null) {
                boolean needAllOnesFill = !this.allOnesMaskInitialized;
                int warCount = HIST_MASK_RING_SIZE + (needAllOnesFill ? 1 : 0);
                VkBufferMemoryBarrier2KHR.Buffer warBarriers = VkBufferMemoryBarrier2KHR.calloc(warCount, stack);
                long warSrcStage = this.masksEverFilled
                        ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                        : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR;
                long warSrcAccess = this.masksEverFilled
                        ? (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                        : 0L;
                for (int i = 0; i < HIST_MASK_RING_SIZE; i++) {
                    fillBufferBarrier(warBarriers.get(i), this.directHistMask[i],
                            warSrcStage, warSrcAccess,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                }
                if (needAllOnesFill) {
                    fillBufferBarrier(warBarriers.get(HIST_MASK_RING_SIZE), this.allOnesTileMask,
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                }
                VkDependencyInfoKHR warDep = VkDependencyInfoKHR.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                        .pBufferMemoryBarriers(warBarriers);
                vkCmdPipelineBarrier2KHR(cmd, warDep);

                for (int i = 0; i < HIST_MASK_RING_SIZE; i++) {
                    vkCmdFillBuffer(cmd, this.directHistMask[i].getId(), 0L, TILE_MASK_BYTES, 0);
                }
                if (needAllOnesFill) {
                    vkCmdFillBuffer(cmd, this.allOnesTileMask.getId(), 0L, TILE_MASK_BYTES, 0xFFFFFFFF);
                }
                clearDirectImagesToZero(stack, cmd);

                temporalMaskBarriers = VkBufferMemoryBarrier2KHR.calloc(warCount, stack);
                fillBufferBarrier(temporalMaskBarriers.get(0), maskCurr,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        runDirect
                                ? (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                                : VK_ACCESS_2_SHADER_READ_BIT_KHR);
                fillBufferBarrier(temporalMaskBarriers.get(1), maskPrev,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR);
                fillBufferBarrier(temporalMaskBarriers.get(2), maskPrev2,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR);
                if (needAllOnesFill) {
                    fillBufferBarrier(temporalMaskBarriers.get(3), this.allOnesTileMask,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR);
                }
                this.pendingMaskClear = false;
                this.allOnesMaskInitialized = true;
                this.masksEverFilled = true;
                this.directOutputZeroed = true;
            } else if (maskCurr != null) {
                boolean alreadyFilled = this.preTemporalFillRecorded && this.preTemporalFilledSlot == currMaskIdx;
                if (!alreadyFilled) {
                    VkBufferMemoryBarrier2KHR.Buffer warBarriers = VkBufferMemoryBarrier2KHR.calloc(1, stack);
                    fillBufferBarrier(warBarriers.get(0), maskCurr,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR);
                    VkDependencyInfoKHR warDep = VkDependencyInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                            .pBufferMemoryBarriers(warBarriers);
                    vkCmdPipelineBarrier2KHR(cmd, warDep);
                    vkCmdFillBuffer(cmd, maskCurr.getId(), 0L, TILE_MASK_BYTES, 0);
                }
                temporalMaskBarriers = VkBufferMemoryBarrier2KHR.calloc(1, stack);
                fillBufferBarrier(temporalMaskBarriers.get(0), maskCurr,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        runDirect
                                ? (VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR)
                                : VK_ACCESS_2_SHADER_READ_BIT_KHR);
            }
            this.preTemporalFillRecorded = false;
            this.preTemporalFilledSlot = -1;

            if (!runDirect) {
                // P4.3 Zero-light Direct bypass: skip all 3 full-res Direct dispatches & barriers;
                // directHistory/directMoments/directAtrous & directHistMask[0..2] were cleared above.
                this.directHistoryValid = false;
                this.directOutputZeroed = true;

                this.giTemporalReadBatch[0] = giHistPrev;
                this.giTemporalReadBatch[1] = giMomPrev;
                this.giTemporalWriteBatch[0] = giHistCurr;
                this.giTemporalWriteBatch[1] = giMomCurr;
                VulkanImage.batchTransitionCompute(
                        stack, cmd, this.giTemporalReadBatch, this.giTemporalWriteBatch, null, false,
                        null, temporalMaskBarriers);

                dispatchTemporalStream(
                        this.giTemporal, cmd, frameIndex, paramsBuf, gbuffer, directLight,
                        giManager.getGiOutputImage(), giHistPrev, giMomPrev, giHistCurr, giMomCurr,
                        null, null, null, null,
                        giGx, giGy);

                if (lightGi) {
                    this.giStep1ReadBatch[0] = giHistCurr;
                    this.giStep1ReadBatch[1] = giMomCurr;
                    this.giStep1WriteBatch[0] = giHistPrev;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.giStep1ReadBatch, this.giStep1WriteBatch);

                    dispatchAtrousStage(
                            this.giAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            giHistCurr, giHistPrev, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 1, (giSubOffPacked << 1), ATROUS_WG_X[0], ATROUS_WG_Y[0]);

                    this.giStep2ReadBatch[0] = giHistPrev;
                    this.giStep2WriteBatch[0] = this.giAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.giStep2ReadBatch, this.giStep2WriteBatch);

                    dispatchAtrousStage(
                            this.giAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            giHistPrev, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 2, 1 | (giSubOffPacked << 1), ATROUS_WG_X[1], ATROUS_WG_Y[1]);
                } else {
                    this.giStep1ReadBatch[0] = giHistCurr;
                    this.giStep1ReadBatch[1] = giMomCurr;
                    this.giStep1WriteBatch[0] = this.giAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.giStep1ReadBatch, this.giStep1WriteBatch);

                    dispatchAtrousStage(
                            this.giAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            giHistCurr, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 1, (giSubOffPacked << 1), ATROUS_WG_X[0], ATROUS_WG_Y[0]);

                    this.giStep2ReadBatch[0] = this.giAtrous;
                    this.giStep2WriteBatch[0] = giHistPrev;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.giStep2ReadBatch, this.giStep2WriteBatch);

                    dispatchAtrousStage(
                            this.giAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            this.giAtrous, giHistPrev, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 2, (giSubOffPacked << 1), ATROUS_WG_X[1], ATROUS_WG_Y[1]);

                    this.singleStep4ReadBatch[0] = giHistPrev;
                    this.singleStep4WriteBatch[0] = this.giAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.singleStep4ReadBatch, this.singleStep4WriteBatch);

                    dispatchAtrousStage(
                            this.giAtrousStages[2], cmd, frameIndex, gbuffer, directLight,
                            giHistPrev, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 4, 1 | (giSubOffPacked << 1), ATROUS_WG_X[2], ATROUS_WG_Y[2]);
                }
            } else {
                this.directHistoryValid = true;
                this.directOutputZeroed = false;

                // 1. Overlapped Temporal Pass: Full-Res ReLAX Direct + Half-Res ReBLUR GI (1 batched barrier)
                this.temporalReadBatch[0] = dirHistPrev;
                this.temporalReadBatch[1] = dirMomPrev;
                this.temporalReadBatch[2] = giHistPrev;
                this.temporalReadBatch[3] = giMomPrev;
                this.temporalWriteBatch[0] = dirHistCurr;
                this.temporalWriteBatch[1] = dirMomCurr;
                this.temporalWriteBatch[2] = giHistCurr;
                this.temporalWriteBatch[3] = giMomCurr;
                VulkanImage.batchTransitionCompute(
                        stack, cmd, this.temporalReadBatch, this.temporalWriteBatch, null, false,
                        null, temporalMaskBarriers);

                dispatchTemporalStream(
                        this.directTemporal, cmd, frameIndex, paramsBuf, gbuffer, directLight,
                        directLight.getBlockIrradiance(), dirHistPrev, dirMomPrev, dirHistCurr, dirMomCurr,
                        currDirectTileMask, maskPrev, maskCurr, maskPrev2,
                        fullGx, fullGy);
                dispatchTemporalStream(
                        this.giTemporal, cmd, frameIndex, paramsBuf, gbuffer, directLight,
                        giManager.getGiOutputImage(), giHistPrev, giMomPrev, giHistCurr, giMomCurr,
                        null, null, null, null,
                        giGx, giGy);

                // Fold directHistMask[curr] SHADER_WRITE -> SHADER_READ into existing post-temporal barrier
                // (makes directHistMask[curr] readable by svgf_atrous Step 1/2 with 0 extra barriers!).
                VkBufferMemoryBarrier2KHR.Buffer postTemporalMaskBarrier = null;
                if (maskCurr != null) {
                    postTemporalMaskBarrier = VkBufferMemoryBarrier2KHR.calloc(1, stack);
                    fillBufferBarrier(postTemporalMaskBarrier.get(0), maskCurr,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT_KHR);
                }

                if (lightGi) {
                    // P3-A Light 2-Pass Half-Res ReBLUR GI (step = 1, 2) + 3-Pass Full-Res Direct (step = 1, 2, 4)
                    this.step1ReadBatch[0] = dirHistCurr;
                    this.step1ReadBatch[1] = dirMomCurr;
                    this.step1ReadBatch[2] = giHistCurr;
                    this.step1ReadBatch[3] = giMomCurr;
                    this.step1WriteBatch[0] = dirHistPrev;
                    this.step1WriteBatch[1] = giHistPrev;
                    VulkanImage.batchTransitionCompute(
                            stack, cmd, this.step1ReadBatch, this.step1WriteBatch, null, false,
                            null, postTemporalMaskBarrier);

                    dispatchAtrousStage(
                            this.directAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            dirHistCurr, dirHistPrev, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 1, 0, ATROUS_WG_X[0], ATROUS_WG_Y[0]);
                    dispatchAtrousStage(
                            this.giAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            giHistCurr, giHistPrev, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 1, (giSubOffPacked << 1), ATROUS_WG_X[0], ATROUS_WG_Y[0]);

                    // Direct Step 2 reuses dirMomPrev (RGBA16F, already consumed by Temporal -> 0 extra VRAM)
                    // while preserving dirHistCurr & dirMomCurr untouched for next frame's Temporal pass.
                    this.step2ReadBatch[0] = dirHistPrev;
                    this.step2ReadBatch[1] = giHistPrev;
                    this.step2WriteBatch[0] = dirMomPrev;
                    this.step2WriteBatch[1] = this.giAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.step2ReadBatch, this.step2WriteBatch);

                    dispatchAtrousStage(
                            this.directAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            dirHistPrev, dirMomPrev, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 2, 0, ATROUS_WG_X[1], ATROUS_WG_Y[1]);
                    dispatchAtrousStage(
                            this.giAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            giHistPrev, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 2, 1 | (giSubOffPacked << 1), ATROUS_WG_X[1], ATROUS_WG_Y[1]);

                    // Direct Step 4 (FINAL, B10G11R11, 16x16 tile-skip): dirMomPrev -> directAtrous
                    this.singleStep4ReadBatch[0] = dirMomPrev;
                    this.singleStep4WriteBatch[0] = this.directAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.singleStep4ReadBatch, this.singleStep4WriteBatch);

                    dispatchAtrousStage(
                            this.directAtrousStages[2], cmd, frameIndex, gbuffer, directLight,
                            dirMomPrev, this.directAtrous, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 4, 1, ATROUS_WG_X[2], ATROUS_WG_Y[2]);
                } else {
                    // Full 3-Pass Overlapped A-Trous (step = 1, 2, 4) for BOTH Direct and GI (0 extra barriers, 0 extra VRAM):
                    // 2. Overlapped A-Trous Step 1:
                    //    Direct (RGBA16F): dirHistCurr -> dirHistPrev
                    //    GI     (RGBA16F): giHistCurr  -> giAtrous
                    this.step1ReadBatch[0] = dirHistCurr;
                    this.step1ReadBatch[1] = dirMomCurr;
                    this.step1ReadBatch[2] = giHistCurr;
                    this.step1ReadBatch[3] = giMomCurr;
                    this.step1WriteBatch[0] = dirHistPrev;
                    this.step1WriteBatch[1] = this.giAtrous;
                    VulkanImage.batchTransitionCompute(
                            stack, cmd, this.step1ReadBatch, this.step1WriteBatch, null, false,
                            null, postTemporalMaskBarrier);

                    dispatchAtrousStage(
                            this.directAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            dirHistCurr, dirHistPrev, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 1, 0, ATROUS_WG_X[0], ATROUS_WG_Y[0]);
                    dispatchAtrousStage(
                            this.giAtrousStages[0], cmd, frameIndex, gbuffer, directLight,
                            giHistCurr, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 1, (giSubOffPacked << 1), ATROUS_WG_X[0], ATROUS_WG_Y[0]);

                    // 3. Overlapped A-Trous Step 2:
                    //    Direct (RGBA16F): dirHistPrev -> dirMomPrev (reuses already-consumed prev moments -> 0 extra VRAM)
                    //    GI     (RGBA16F): giAtrous    -> giHistPrev
                    this.step2ReadBatch[0] = dirHistPrev;
                    this.step2ReadBatch[1] = this.giAtrous;
                    this.step2WriteBatch[0] = dirMomPrev;
                    this.step2WriteBatch[1] = giHistPrev;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.step2ReadBatch, this.step2WriteBatch);

                    dispatchAtrousStage(
                            this.directAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            dirHistPrev, dirMomPrev, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 2, 0, ATROUS_WG_X[1], ATROUS_WG_Y[1]);
                    dispatchAtrousStage(
                            this.giAtrousStages[1], cmd, frameIndex, gbuffer, directLight,
                            this.giAtrous, giHistPrev, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 2, (giSubOffPacked << 1), ATROUS_WG_X[1], ATROUS_WG_Y[1]);

                    // 4. Overlapped A-Trous Step 4 (FINAL, packed 4,608 B/WG 16x8 SMEM, 0 extra barriers):
                    //    Direct (FINAL, B10G11R11, 16x16 tile-skip): dirMomPrev -> directAtrous
                    //    GI     (FINAL, RGBA16F):                    giHistPrev -> giAtrous
                    this.step4ReadBatch[0] = dirMomPrev;
                    this.step4ReadBatch[1] = giHistPrev;
                    this.step4WriteBatch[0] = this.directAtrous;
                    this.step4WriteBatch[1] = this.giAtrous;
                    VulkanImage.batchTransitionToCompute(stack, cmd, this.step4ReadBatch, this.step4WriteBatch);

                    dispatchAtrousStage(
                            this.directAtrousStages[2], cmd, frameIndex, gbuffer, directLight,
                            dirMomPrev, this.directAtrous, dirMomCurr, maskCurr, maskPrev,
                            this.width, this.height, 4, 1, ATROUS_WG_X[2], ATROUS_WG_Y[2]);
                    dispatchAtrousStage(
                            this.giAtrousStages[2], cmd, frameIndex, gbuffer, directLight,
                            giHistPrev, this.giAtrous, giMomCurr, null, null,
                            this.giWidth, this.giHeight, 4, 1 | (giSubOffPacked << 1), ATROUS_WG_X[2], ATROUS_WG_Y[2]);
                }
            }

            // 5. Final transition for both constant downstream outputs (handles COMPUTE & TRANSFER_DST -> SRO,
            // and cleanly skips directAtrous when already in SRO on steady-state zero-light frames).
            this.finalReadBatch[0] = this.directAtrous;
            this.finalReadBatch[1] = this.giAtrous;
            VulkanImage.batchTransitionToShaderRead(stack, cmd, this.finalReadBatch);
        }

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SVGF_DENOISE);

        this.histPing = prevPing;
        this.histMaskSlot = (currMaskIdx + 1) % HIST_MASK_RING_SIZE;
        this.hasHistory = true;
        this.frameCounter++;
    }

    private static void dispatchTemporalStream(
            TemporalStream st,
            VkCommandBuffer cmd,
            int frameIndex,
            StorageBuffer paramsBuf,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            VulkanImage signalImg,
            VulkanImage histPrev,
            VulkanImage momPrev,
            VulkanImage histCurr,
            VulkanImage momCurr,
            StorageBuffer directTileMask,
            StorageBuffer directHistMaskPrev,
            StorageBuffer directHistMaskCurr,
            StorageBuffer directHistMaskPrev2,
            int gx,
            int gy
    ) {
        st.paramsDesc.setBuffer(paramsBuf);
        st.depthDesc.setImage(gbuffer.getDepth());
        st.normalDesc.setImage(gbuffer.getNormalMat());
        st.motionDesc.setImage(gbuffer.getMotion());
        st.signalDesc.setImage(signalImg);
        st.currDistDesc.setImage(directLight.getCurrDistHistory());
        st.prevDistDesc.setImage(directLight.getPrevDistHistory());
        st.prevNormDesc.setImage(gbuffer.getPrevNormalMat());
        st.histPrevDesc.setImage(histPrev);
        st.momPrevDesc.setImage(momPrev);
        st.outHistCurrDesc.setImage(histCurr);
        st.outMomCurrDesc.setImage(momCurr);
        if (st.directTileMaskDesc != null) {
            st.directTileMaskDesc.setBuffer(directTileMask);
            st.directHistMaskPrevDesc.setBuffer(directHistMaskPrev);
            st.directHistMaskCurrDesc.setBuffer(directHistMaskCurr);
            st.directHistMaskPrev2Desc.setBuffer(directHistMaskPrev2);
        }
        st.pipeline.dispatch(cmd, frameIndex, gx, gy, 1);
    }

    private static void dispatchAtrousStage(
            AtrousStage st,
            VkCommandBuffer cmd,
            int frameIndex,
            MrtGbuffer gbuffer,
            DirectLightManager directLight,
            VulkanImage src,
            VulkanImage dst,
            VulkanImage momentsImg,
            StorageBuffer directHistMaskCurr,
            StorageBuffer directHistMaskPrev,
            int passW,
            int passH,
            int step,
            int flagsW,
            int wgX,
            int wgY
    ) {
        st.normalDesc.setImage(gbuffer.getNormalMat());
        st.currDistDesc.setImage(directLight.getCurrDistHistory());
        st.inAtrousDesc.setImage(src);
        st.outAtrousDesc.setImage(dst);
        if (st.inMomentsDesc != null) {
            st.inMomentsDesc.setImage(momentsImg);
        }
        if (st.directHistMaskCurrDesc != null) {
            st.directHistMaskCurrDesc.setBuffer(directHistMaskCurr);
            st.directHistMaskPrevDesc.setBuffer(directHistMaskPrev);
        }
        st.pipeline.bind(cmd, frameIndex);
        st.pipeline.pushConstantsInt4(cmd, passW, passH, step, flagsW);
        st.pipeline.dispatch(cmd, HybridResourceUtil.divUp(passW, wgX), HybridResourceUtil.divUp(passH, wgY), 1);
    }

    private void writeParams(
            StorageBuffer buf, int giW, int giH, int stepSize, int validPrevMask, int giSubOffPacked,
            Matrix4f invCurrMVP, Vector3f cameraDelta,
            float jitterDeltaX, float jitterDeltaY
    ) {
        float cdx = cameraDelta != null ? cameraDelta.x : 0.0f;
        float cdy = cameraDelta != null ? cameraDelta.y : 0.0f;
        float cdz = cameraDelta != null ? cameraDelta.z : 0.0f;

        this.paramWriter.reset(buf)
                // offset 0: renderAndGiSize
                .putIVec4(this.width, this.height, giW, giH)
                // offset 16: flags (x=stepSize [unused=0], y=validPrevMask [bit0=direct, bit1=gi], z=frameCounter, w=giSubOffPacked [0..3])
                .putIVec4(stepSize, validPrevMask, this.frameCounter, giSubOffPacked)
                // offset 32: cameraDelta (zeroed if null)
                .putVec4(cdx, cdy, cdz, 0.0f)
                // offset 48: invCurrMVP (identity if null)
                .putMat4(invCurrMVP)
                // offset 112: jitterDelta
                .putVec4(jitterDeltaX, jitterDeltaY, 0.0f, 0.0f)
                .finish(PARAMS_BYTES);
    }

    private void freeImages() {
        for (int i = 0; i < 2; i++) {
            this.directHistory[i] = HybridResourceUtil.freeImage(this.directHistory[i]);
            this.directMoments[i] = HybridResourceUtil.freeImage(this.directMoments[i]);
            this.giHistory[i] = HybridResourceUtil.freeImage(this.giHistory[i]);
            this.giMoments[i] = HybridResourceUtil.freeImage(this.giMoments[i]);
        }
        this.directAtrous = HybridResourceUtil.freeImage(this.directAtrous);
        this.giAtrous = HybridResourceUtil.freeImage(this.giAtrous);
    }

    private void freeParamsBuffers() {
        if (this.temporalParamsBuffers != null) {
            this.temporalParamsBuffers.free();
            this.temporalParamsBuffers = null;
        }
    }

    public void cleanUp() {
        this.directTemporal.pipeline = HybridResourceUtil.cleanUpPipeline(this.directTemporal.pipeline);
        this.giTemporal.pipeline = HybridResourceUtil.cleanUpPipeline(this.giTemporal.pipeline);
        for (int s = 0; s < this.directAtrousStages.length; s++) {
            if (this.directAtrousStages[s] != null) {
                this.directAtrousStages[s].pipeline = HybridResourceUtil.cleanUpPipeline(this.directAtrousStages[s].pipeline);
                this.directAtrousStages[s] = null;
            }
        }
        for (int s = 0; s < this.giAtrousStages.length; s++) {
            if (this.giAtrousStages[s] != null) {
                this.giAtrousStages[s].pipeline = HybridResourceUtil.cleanUpPipeline(this.giAtrousStages[s].pipeline);
                this.giAtrousStages[s] = null;
            }
        }
        freeParamsBuffers();
        freeTileMaskBuffers();
        freeImages();
    }

    /** Full-res denoised ReLAX direct block-light irradiance ({@code B10G11R11}). */
    public VulkanImage getDenoisedDirect() {
        return this.directAtrous;
    }

    /** Half-res denoised ReBLUR diffuse GI ({@code RGBA16F}). */
    public VulkanImage getDenoisedGiHalf() {
        return this.giAtrous;
    }

    /**
     * Previous frame's half-res GI ReBLUR moments ({@code vec4(mainM1, fastM1, sigma, histLen)})
     * already in {@code SHADER_READ_ONLY_OPTIMAL} for {@code diffuse_gi_dda.comp} / {@code gi_initial_sample.comp}.
     */
    public VulkanImage getPrevGiMoments() {
        if (!this.hasHistory) {
            return SharedDummyResources.getBlack2D();
        }
        VulkanImage prev = this.giMoments[1 - this.histPing];
        return prev != null ? prev : SharedDummyResources.getBlack2D();
    }

    /** Compatibility alias returning full-res denoised direct irradiance. */
    public VulkanImage getDenoisedIrradiance() {
        return this.directAtrous;
    }
}
