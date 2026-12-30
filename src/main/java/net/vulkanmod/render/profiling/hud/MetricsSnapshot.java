package net.vulkanmod.render.profiling.hud;

import net.minecraft.client.Minecraft;
import net.vulkanmod.render.chunk.ChunkAreaManager;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.task.TaskDispatcher;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.SwapChain;
import net.vulkanmod.vulkan.hybrid.DynamicEntityLightManager;
import net.vulkanmod.vulkan.hybrid.EntityPartProxyCollector;
import net.vulkanmod.vulkan.hybrid.ForwardEntityPassManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.LightGridManager;
import net.vulkanmod.vulkan.hybrid.PostProcessManager;
import net.vulkanmod.vulkan.hybrid.ShadowMap;
import net.vulkanmod.vulkan.hybrid.UpscalerManager;
import net.vulkanmod.vulkan.hybrid.VoxelWorldManager;
import net.vulkanmod.vulkan.hybrid.rt.RtAccelerationManager;
import net.vulkanmod.vulkan.memory.MemoryManager;
import org.lwjgl.vulkan.VkExtent2D;

/**
 * Throttled telemetry view-model for {@link PerfHudOverlay}.
 *
 * <p>Updated at most once every {@link PerfHudConfig#REFRESH_MS} ms (or immediately on
 * HUD mode / Hybrid enable transitions) so frame-by-frame HUD rendering performs zero heap
 * allocations while graphs remain smooth at full frame rate.</p>
 */
public final class MetricsSnapshot {

    public static final int COLOR_GOOD = 0xFF4ADE80;
    public static final int COLOR_WARN = 0xFFFBBF24;
    public static final int COLOR_BAD = 0xFFF87171;
    public static final int COLOR_CYAN = 0xFF38BDF8;
    public static final int COLOR_INDIGO = 0xFF818CF8;
    public static final int COLOR_VIOLET = 0xFFA78BFA;
    public static final int COLOR_SLATE = 0xFF94A3B8;

    private static final GpuPassProfiler.Pass[] ALL_PASSES = GpuPassProfiler.Pass.values();
    private static final int PASS_COUNT = ALL_PASSES.length;
    private static final int CPU_SPAN_COUNT = CpuFrameTimings.CpuSpan.VALUES.length;

    public static final String[] CPU_SHORT_LABELS = {
            "Fence",
            "Pacing",
            "Acquire",
            "Uploads",
            "Tick/Cull",
            "Prep",
            "GBufRec",
            "TLAS/Prm",
            "CompRec",
            "Post/HUD",
            "Submit"
    };

    public static final String[] HIST_BUCKET_LABELS = {
            "<8",
            "8-14",
            "14-17",
            "17-25",
            ">25"
    };

    public static final class GpuPassEntry {
        public GpuPassProfiler.Pass pass;
        public String label = "";
        public FrameMetricsRing.GpuPassGroup group = FrameMetricsRing.GpuPassGroup.UPSCALE_POST;
        public int color = FrameMetricsRing.GpuPassGroup.UPSCALE_POST.argbColor;
        public float avgMs;
        public float lastMs;
        public float pctOfTotal;
        public boolean nested;
    }

    public final FrameMetricsRing.SummaryStats summary = new FrameMetricsRing.SummaryStats();
    public final MemoryManager.VramStats vram = new MemoryManager.VramStats();
    public final ChunkAreaManager.ChunkMemStats chunkMem = new ChunkAreaManager.ChunkMemStats();

    public final GpuPassEntry[] activeGpuPasses = new GpuPassEntry[PASS_COUNT];
    public int activeGpuPassCount;
    public final int[] standardTopPassIndices = new int[5];
    public int standardTopPassCount;

    public final float[] cpuSpanMs = new float[CPU_SPAN_COUNT];
    public float gpuPassSumMs;
    public float gpuStackedTotalMs;
    public float maxActivePassMs;

    // Metadata & scene telemetry
    public boolean hybridEnabled;
    public boolean gpuProfilerSupported;
    public boolean vsyncEnabled;
    public int renderWidth;
    public int renderHeight;
    public int displayWidth;
    public int displayHeight;
    public String upscalerInfo = "";
    public String rtModeLabel = "";
    public String cloudQualityLabel = "";
    public String gpuName = "";
    public int heapUsedMB;
    public int heapMaxMB;
    public int visibleSections;
    public int activeBlas;
    public int tlasInstances;
    public int activeLights;
    public int dynamicLights;
    public int dynamicCapsules;
    public int entityObbs;
    public int forwardDraws;
    public int voxelBatch;
    public int voxelUploads;
    public int shadowRes;
    public boolean shadowFarActive;
    public float adaptedExposure;
    public float avgLum;
    public String chunkStatsSummary = "";
    public String builderStatsSummary = "";

    // Pre-computed derived fractions & status colors
    public float vramFraction;
    public float heapFraction;
    public int vramBarColor = COLOR_CYAN;
    public int heapBarColor = COLOR_INDIGO;
    public int statusAccentColor = COLOR_SLATE;
    public int fpsTextColor = 0xFFF1F5F9;
    public int bottleneckColor = COLOR_GOOD;
    public int modeBadgeColor = COLOR_SLATE;

    // Pre-formatted cached display strings (rebuilt only on refresh tick)
    public String fpsMainText = "-- FPS";
    public String fpsSubText = "";
    public String compactSubText = "";
    public String bottleneckBadge = "[BAL]";
    public String modeBadge = "[RASTER]";
    public String headerDetailText = "";
    public String graphMaxLabel = "16.7ms";
    public String gpuTotalLabel = "GPU --";
    public String gpuOverlapNote = "";
    public String cpuSummaryLabel = "";
    public String vramLineText = "VRAM --";
    public String vramShortText = "VRAM --";
    public String heapLineText = "Heap --";
    public String sceneLine1 = "";
    public String sceneLine2 = "";
    public String engineLine1 = "";
    public String engineLine2 = "";
    public String gpuNameLine = "";
    public String compactBottomText = "";

    public final String[] passLabels = new String[PASS_COUNT];
    public final String[] passMsTexts = new String[PASS_COUNT];
    public final String[] passShortMsTexts = new String[PASS_COUNT];
    public final String[] passPctTexts = new String[PASS_COUNT];
    public final String[] cpuSpanTexts = new String[CPU_SPAN_COUNT];
    public final String[] histBucketTexts = new String[FrameMetricsRing.HISTOGRAM_BUCKET_COUNT];

    private long lastRefreshNs = 0L;
    private PerfHudMode lastMode = null;
    private boolean lastHybridEnabled = false;
    private final StringBuilder fmtBuf = new StringBuilder(128);

    public MetricsSnapshot() {
        for (int i = 0; i < PASS_COUNT; i++) {
            this.activeGpuPasses[i] = new GpuPassEntry();
            this.passLabels[i] = "";
            this.passMsTexts[i] = "";
            this.passShortMsTexts[i] = "";
            this.passPctTexts[i] = "";
        }
        for (int i = 0; i < CPU_SPAN_COUNT; i++) {
            this.cpuSpanTexts[i] = "0.0ms";
        }
        for (int i = 0; i < FrameMetricsRing.HISTOGRAM_BUCKET_COUNT; i++) {
            this.histBucketTexts[i] = HIST_BUCKET_LABELS[i] + " 0%";
        }
    }

    /**
     * Refreshes telemetry and cached strings if the refresh interval has elapsed
     * or if the HUD mode / Hybrid enable state changed.
     *
     * @return {@code true} if a refresh occurred on this call.
     */
    public boolean updateIfDue(Minecraft mc) {
        long nowNs = System.nanoTime();
        PerfHudMode mode = PerfHudConfig.MODE;
        Renderer renderer = Renderer.getInstance();
        HybridWorldRenderer hwr = (renderer != null) ? renderer.getHybridWorldRenderer() : null;
        boolean curHybrid = HybridConfig.ENABLED && hwr != null;

        long intervalNs = Math.max(50L, PerfHudConfig.REFRESH_MS) * 1_000_000L;
        if (this.lastRefreshNs != 0L
                && mode == this.lastMode
                && curHybrid == this.lastHybridEnabled
                && (nowNs - this.lastRefreshNs) < intervalNs) {
            return false;
        }

        this.lastRefreshNs = nowNs;
        this.lastMode = mode;
        this.lastHybridEnabled = curHybrid;

        refreshNow(mc, renderer, hwr, curHybrid);
        return true;
    }

    /**
     * Forces an immediate refresh on the next {@link #updateIfDue(Minecraft)} call.
     */
    public void invalidate() {
        this.lastRefreshNs = 0L;
    }

    private void refreshNow(
            Minecraft mc,
            Renderer renderer,
            HybridWorldRenderer hwr,
            boolean curHybrid
    ) {
        this.hybridEnabled = curHybrid;

        // SwapChain & VSync & fallback display dimensions
        SwapChain swapChain = (renderer != null) ? renderer.getSwapChain() : null;
        this.vsyncEnabled = swapChain != null && swapChain.isVsync();

        int dispW = 0;
        int dispH = 0;
        if (swapChain != null && swapChain.getExtent() != null) {
            VkExtent2D extent = swapChain.getExtent();
            dispW = extent.width();
            dispH = extent.height();
        } else if (mc != null && mc.getWindow() != null) {
            dispW = mc.getWindow().getWidth();
            dispH = mc.getWindow().getHeight();
        }

        int fpsCap = (mc != null && mc.options != null) ? mc.options.framerateLimit().get() : 260;

        // Summary stats from FrameMetricsRing
        FrameMetricsRing.getInstance().computeStats(this.summary, this.vsyncEnabled, fpsCap);

        // GPU Name
        if (DeviceManager.device != null && DeviceManager.device.deviceName != null) {
            this.gpuName = DeviceManager.device.deviceName;
        } else {
            this.gpuName = "";
        }

        // Hybrid vs Raster metadata & scene counters
        if (curHybrid && hwr != null) {
            this.renderWidth = hwr.getRenderWidth();
            this.renderHeight = hwr.getRenderHeight();
            this.displayWidth = (hwr.getDisplayWidth() > 0) ? hwr.getDisplayWidth() : dispW;
            this.displayHeight = (hwr.getDisplayHeight() > 0) ? hwr.getDisplayHeight() : dispH;

            UpscalerManager upscaler = hwr.getUpscalerManager();
            this.upscalerInfo = (upscaler != null && upscaler.getActiveInfo() != null)
                    ? upscaler.getActiveInfo()
                    : "";

            RtAccelerationManager rt = hwr.getRtAccelerationManager();
            if (rt != null && rt.isActive()) {
                this.activeBlas = rt.getActiveBlasCount();
                this.tlasInstances = rt.getLastTlasInstanceCount();
                this.rtModeLabel = formatRtModeShort(HybridConfig.RT_MODE);
            } else {
                this.activeBlas = 0;
                this.tlasInstances = 0;
                this.rtModeLabel = "OFF";
            }

            this.cloudQualityLabel = formatCloudQualityShort(HybridConfig.CLOUD_QUALITY);

            LightGridManager lg = hwr.getLightGridManager();
            this.activeLights = (lg != null) ? lg.getActiveLightCount() : 0;

            DynamicEntityLightManager dlm = hwr.getDynamicEntityLightManager();
            if (dlm != null) {
                this.dynamicLights = dlm.getActiveLightCount();
                this.dynamicCapsules = dlm.getActiveCapsuleCount();
            } else {
                this.dynamicLights = 0;
                this.dynamicCapsules = 0;
            }

            EntityPartProxyCollector epc = hwr.getEntityPartProxyCollector();
            this.entityObbs = (epc != null) ? epc.getObbCount() : 0;

            ForwardEntityPassManager fep = hwr.getForwardEntityPassManager();
            this.forwardDraws = (fep != null) ? fep.getActiveDrawCount() : 0;

            VoxelWorldManager vw = hwr.getVoxelWorldManager();
            if (vw != null) {
                this.voxelBatch = vw.getLastBatchCount();
                this.voxelUploads = vw.getLastDataUploads();
            } else {
                this.voxelBatch = 0;
                this.voxelUploads = 0;
            }

            ShadowMap sm = hwr.getShadowMap();
            this.shadowFarActive = (sm != null && sm.hasFarCascade());
            this.shadowRes = HybridConfig.skipNearShadowMap()
                    ? 0
                    : ((sm != null) ? sm.getResolution() : HybridConfig.SHADOW_RESOLUTION);

            PostProcessManager ppm = hwr.getPostProcessManager();
            if (ppm != null) {
                this.adaptedExposure = ppm.getLastAdaptedExposure();
                this.avgLum = ppm.getLastAvgLum();
            } else {
                this.adaptedExposure = 0.0f;
                this.avgLum = 0.0f;
            }
        } else {
            this.displayWidth = dispW;
            this.displayHeight = dispH;
            this.renderWidth = dispW;
            this.renderHeight = dispH;
            this.upscalerInfo = "";
            this.rtModeLabel = "";
            this.cloudQualityLabel = "";
            this.activeBlas = 0;
            this.tlasInstances = 0;
            this.activeLights = 0;
            this.dynamicLights = 0;
            this.dynamicCapsules = 0;
            this.entityObbs = 0;
            this.forwardDraws = 0;
            this.voxelBatch = 0;
            this.voxelUploads = 0;
            this.shadowRes = 0;
            this.shadowFarActive = false;
            this.adaptedExposure = 0.0f;
            this.avgLum = 0.0f;
        }

        // VRAM stats
        MemoryManager memMgr = MemoryManager.getInstance();
        if (memMgr != null) {
            memMgr.readVramStats(this.vram);
        } else {
            this.vram.usageMB = 0;
            this.vram.budgetMB = 0;
            this.vram.vmaAllocatedMB = 0;
            this.vram.heapTotalMB = 0;
            this.vram.nativeMB = 0;
            this.vram.exactBudget = false;
        }

        // Java Heap stats
        Runtime rt = Runtime.getRuntime();
        long maxBytes = rt.maxMemory();
        long usedBytes = Math.max(0L, rt.totalMemory() - rt.freeMemory());
        this.heapUsedMB = (int) (usedBytes / (1024L * 1024L));
        this.heapMaxMB = (int) (maxBytes / (1024L * 1024L));

        // WorldRenderer / ChunkAreaManager / TaskDispatcher (guarded for null level)
        WorldRenderer wr = WorldRenderer.getInstance();
        if (wr != null && mc != null && mc.level != null) {
            String chunkStats = wr.getChunkStatistics();
            this.chunkStatsSummary = (chunkStats != null) ? chunkStats : "";
            this.visibleSections = (chunkStats != null) ? wr.getVisibleSectionsCount() : 0;

            ChunkAreaManager cam = wr.getChunkAreaManager();
            if (cam != null) {
                cam.fillNumericStats(this.chunkMem);
            } else {
                resetChunkMem();
            }

            TaskDispatcher td = wr.getTaskDispatcher();
            this.builderStatsSummary = (td != null) ? td.getStats() : "";
        } else {
            this.visibleSections = 0;
            this.chunkStatsSummary = "";
            this.builderStatsSummary = "";
            resetChunkMem();
        }

        // GPU pass profiler breakdown
        refreshGpuPasses(renderer);

        // CPU span smoothed timings
        CpuFrameTimings cpuTimings = CpuFrameTimings.getInstance();
        for (int i = 0; i < CPU_SPAN_COUNT; i++) {
            float ms = cpuTimings.getSmoothedMs(CpuFrameTimings.CpuSpan.VALUES[i]);
            this.cpuSpanMs[i] = Float.isFinite(ms) && ms > 0.0f ? ms : 0.0f;
            this.cpuSpanTexts[i] = formatMsCompact(this.cpuSpanMs[i]);
        }

        // Rebuild cached display strings
        rebuildFormattedStrings();
    }

    private void refreshGpuPasses(Renderer renderer) {
        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        if (profiler == null && renderer != null) {
            profiler = renderer.getGpuPassProfiler();
        }

        this.gpuProfilerSupported = profiler != null && profiler.isSupported();
        this.activeGpuPassCount = 0;
        this.standardTopPassCount = 0;
        this.gpuPassSumMs = 0.0f;
        this.maxActivePassMs = 0.0f;

        if (!this.gpuProfilerSupported) {
            this.gpuStackedTotalMs = 0.0f;
            return;
        }

        boolean showCloudDetail = HybridConfig.PROFILE_ATMO_DETAIL || HybridConfig.PROFILE_OVERLAP_DETAIL;
        float gpuRefMs = this.summary.avgGpuMs;
        if (gpuRefMs <= 0.01f) {
            double totalAvg = profiler.getAverageMs(GpuPassProfiler.Pass.FRAME_TOTAL);
            gpuRefMs = (totalAvg > 0.01) ? (float) totalAvg : 0.0f;
        }

        int count = 0;
        float nonNestedSum = 0.0f;

        for (int i = 0; i < PASS_COUNT; i++) {
            GpuPassProfiler.Pass pass = ALL_PASSES[i];
            if (pass == GpuPassProfiler.Pass.FRAME_TOTAL) {
                continue;
            }
            if ((pass == GpuPassProfiler.Pass.CLOUD_MARCH || pass == GpuPassProfiler.Pass.CLOUD_RESOLVE)
                    && !showCloudDetail) {
                continue;
            }
            if (!this.hybridEnabled && isHybridOnlyPass(pass)) {
                continue;
            }
            if (!profiler.isPassFresh(pass)) {
                continue;
            }

            float avg = (float) profiler.getAverageMs(pass);
            if (!Float.isFinite(avg) || avg <= 0.0f) {
                continue;
            }
            float last = (float) profiler.getLastSampleMs(pass);
            if (!Float.isFinite(last) || last < 0.0f) {
                last = 0.0f;
            }

            boolean nested = isNestedPass(pass);
            FrameMetricsRing.GpuPassGroup group = groupForPass(pass);

            GpuPassEntry entry = this.activeGpuPasses[count++];
            entry.pass = pass;
            entry.label = (!this.hybridEnabled && pass == GpuPassProfiler.Pass.GBUFFER)
                    ? "World"
                    : displayNameForPass(pass);
            entry.group = group;
            entry.color = group.argbColor;
            entry.avgMs = avg;
            entry.lastMs = last;
            entry.nested = nested;
            entry.pctOfTotal = 0.0f;

            if (!nested) {
                nonNestedSum += avg;
            }
        }

        // Zero-allocation insertion sort descending by avgMs
        for (int i = 1; i < count; i++) {
            GpuPassEntry key = this.activeGpuPasses[i];
            float keyMs = key.avgMs;
            int j = i - 1;
            while (j >= 0 && this.activeGpuPasses[j].avgMs < keyMs) {
                this.activeGpuPasses[j + 1] = this.activeGpuPasses[j];
                j--;
            }
            this.activeGpuPasses[j + 1] = key;
        }

        this.activeGpuPassCount = count;
        this.gpuPassSumMs = nonNestedSum;
        float pctDenom = (gpuRefMs > 0.01f) ? gpuRefMs : Math.max(nonNestedSum, 0.01f);

        int maxStd = this.hybridEnabled ? 5 : 2;
        int stdCount = 0;

        for (int i = 0; i < count; i++) {
            GpuPassEntry e = this.activeGpuPasses[i];
            e.pctOfTotal = Math.min(999.0f, (e.avgMs / pctDenom) * 100.0f);
            if (e.avgMs > this.maxActivePassMs) {
                this.maxActivePassMs = e.avgMs;
            }
            this.passLabels[i] = e.label;
            this.passMsTexts[i] = formatFixed2Ms(e.avgMs);
            this.passShortMsTexts[i] = formatMsCompact(e.avgMs);
            this.passPctTexts[i] = formatPct2(e.pctOfTotal);

            if (!e.nested && stdCount < maxStd) {
                this.standardTopPassIndices[stdCount++] = i;
            }
        }
        this.standardTopPassCount = stdCount;

        float groupSum = 0.0f;
        for (int g = 0; g < FrameMetricsRing.GPU_GROUP_COUNT; g++) {
            groupSum += this.summary.avgGpuGroupMs[g];
        }
        this.gpuStackedTotalMs = Math.max(Math.max(gpuRefMs, groupSum), 0.01f);
    }

    private void rebuildFormattedStrings() {
        FrameMetricsRing.SummaryStats s = this.summary;
        StringBuilder sb = this.fmtBuf;

        // Status accent & FPS color
        if (s.sampleCount == 0 || s.avgFps <= 0.0f) {
            this.statusAccentColor = COLOR_SLATE;
            this.fpsTextColor = 0xFFF1F5F9;
            this.fpsMainText = "-- FPS";
            this.fpsSubText = "collecting...";
            this.compactSubText = "-- ms";
        } else {
            if (s.avgFps >= 70.0f) {
                this.statusAccentColor = COLOR_GOOD;
                this.fpsTextColor = COLOR_GOOD;
            } else if (s.avgFps >= 50.0f) {
                this.statusAccentColor = COLOR_WARN;
                this.fpsTextColor = COLOR_WARN;
            } else {
                this.statusAccentColor = COLOR_BAD;
                this.fpsTextColor = COLOR_BAD;
            }

            int roundedFps = Math.round(s.avgFps);
            int low1 = Math.round(s.onePercentLowFps);
            int low01 = Math.round(s.pointOnePercentLowFps);

            sb.setLength(0);
            sb.append(roundedFps).append(" FPS");
            this.fpsMainText = sb.toString();

            sb.setLength(0);
            appendFixed1(sb, s.avgFrameMs);
            sb.append("ms  1%:").append(low1);
            this.compactSubText = sb.toString();

            sb.setLength(0);
            appendFixed1(sb, s.avgFrameMs);
            sb.append("ms \u00B1");
            appendFixed1(sb, s.jitterSigmaMs);
            sb.append("  1%:").append(low1).append("  0.1%:").append(low01);
            this.fpsSubText = sb.toString();
        }

        // Bottleneck badge
        switch (s.bottleneck) {
            case GPU_BOUND -> {
                this.bottleneckBadge = "[GPU]";
                this.bottleneckColor = COLOR_WARN;
            }
            case CPU_BOUND -> {
                this.bottleneckBadge = "[CPU]";
                this.bottleneckColor = COLOR_CYAN;
            }
            case VSYNC_CAP -> {
                this.bottleneckBadge = "[VSYNC]";
                this.bottleneckColor = COLOR_VIOLET;
            }
            default -> {
                this.bottleneckBadge = "[BAL]";
                this.bottleneckColor = COLOR_GOOD;
            }
        }

        // Mode badge & header detail
        if (this.hybridEnabled) {
            this.modeBadge = "[PT]";
            this.modeBadgeColor = COLOR_CYAN;
            String shortUp = shortenUpscalerInfo(this.upscalerInfo);
            sb.setLength(0);
            if (this.renderWidth > 0 && this.displayWidth > 0) {
                if (this.renderWidth != this.displayWidth || this.renderHeight != this.displayHeight) {
                    sb.append(this.renderWidth).append('x').append(this.renderHeight)
                            .append("->").append(this.displayWidth).append('x').append(this.displayHeight)
                            .append("  ").append(shortUp).append("  RT:").append(this.rtModeLabel);
                } else {
                    sb.append(this.displayWidth).append('x').append(this.displayHeight)
                            .append("  ").append(shortUp).append("  RT:").append(this.rtModeLabel);
                }
            } else {
                sb.append(shortUp).append("  RT:").append(this.rtModeLabel);
            }
            this.headerDetailText = sb.toString();
        } else {
            this.modeBadge = "[RASTER]";
            this.modeBadgeColor = COLOR_SLATE;
            if (this.displayWidth > 0 && this.displayHeight > 0) {
                sb.setLength(0);
                sb.append(this.displayWidth).append('x').append(this.displayHeight).append("  Native");
                if (this.vsyncEnabled) {
                    sb.append("  VSync");
                }
                this.headerDetailText = sb.toString();
            } else {
                this.headerDetailText = this.vsyncEnabled ? "Native  VSync" : "Native";
            }
        }

        // Graph scale label
        sb.setLength(0);
        appendFixed1(sb, s.yAxisMaxMs);
        sb.append("ms");
        this.graphMaxLabel = sb.toString();

        // GPU total & overlap note
        if (this.gpuProfilerSupported && s.gpuSampleCount > 0) {
            sb.setLength(0);
            sb.append("GPU ");
            appendFixed2(sb, s.avgGpuMs);
            sb.append("ms");
            this.gpuTotalLabel = sb.toString();
            if (this.gpuPassSumMs > s.avgGpuMs * 1.03f && s.avgGpuMs > 0.1f) {
                float ratio = this.gpuPassSumMs / s.avgGpuMs;
                sb.setLength(0);
                sb.append("(sum ");
                appendFixed1(sb, this.gpuPassSumMs);
                sb.append("ms / ");
                appendFixed2(sb, ratio);
                sb.append("x)");
                this.gpuOverlapNote = sb.toString();
            } else {
                this.gpuOverlapNote = "";
            }
        } else {
            this.gpuTotalLabel = this.gpuProfilerSupported ? "GPU --" : "GPU N/A";
            this.gpuOverlapNote = "";
        }

        // CPU summary label (for Detailed CPU section header)
        float waitMs = s.avgFenceWaitMs + s.avgPacingMs + s.avgAcquireMs;
        sb.setLength(0);
        sb.append("Act ");
        appendFixed1(sb, s.avgCpuActiveMs);
        sb.append("ms  Wait ");
        appendFixed1(sb, waitMs);
        sb.append("ms");
        this.cpuSummaryLabel = sb.toString();

        // VRAM formatting & bar color
        int vramBudget = (this.vram.budgetMB > 0) ? this.vram.budgetMB : this.vram.heapTotalMB;
        String vramTag = this.vram.exactBudget ? "EXT" : "VMA";
        if (vramBudget > 0) {
            float usedGb = this.vram.usageMB / 1024.0f;
            float budgetGb = vramBudget / 1024.0f;
            this.vramFraction = Math.max(0.0f, Math.min(1.0f, (float) this.vram.usageMB / vramBudget));

            sb.setLength(0);
            sb.append("VRAM ");
            appendFixed1(sb, usedGb);
            sb.append('/');
            appendFixed1(sb, budgetGb);
            sb.append(" GB (").append(vramTag).append(')');
            this.vramLineText = sb.toString();

            sb.setLength(0);
            sb.append("VRAM ");
            appendFixed1(sb, usedGb);
            sb.append('/');
            appendFixed1(sb, budgetGb);
            sb.append("G (").append(vramTag).append(')');
            this.vramShortText = sb.toString();
        } else {
            this.vramFraction = 0.0f;
            sb.setLength(0);
            sb.append("VRAM ").append(this.vram.usageMB).append(" MB (").append(vramTag).append(')');
            this.vramLineText = sb.toString();

            sb.setLength(0);
            sb.append("VRAM ").append(this.vram.usageMB).append("M (").append(vramTag).append(')');
            this.vramShortText = sb.toString();
        }
        if (this.vramFraction > 0.92f) {
            this.vramBarColor = COLOR_BAD;
        } else if (this.vramFraction > 0.80f) {
            this.vramBarColor = COLOR_WARN;
        } else {
            this.vramBarColor = COLOR_CYAN;
        }

        // Java Heap formatting & bar color
        if (this.heapMaxMB > 0) {
            float usedGb = this.heapUsedMB / 1024.0f;
            float maxGb = this.heapMaxMB / 1024.0f;
            this.heapFraction = Math.max(0.0f, Math.min(1.0f, (float) this.heapUsedMB / this.heapMaxMB));
            sb.setLength(0);
            sb.append("Heap ");
            appendFixed1(sb, usedGb);
            sb.append('/');
            appendFixed1(sb, maxGb);
            sb.append(" GB");
            this.heapLineText = sb.toString();
        } else {
            this.heapFraction = 0.0f;
            this.heapLineText = "Heap --";
        }
        if (this.heapFraction > 0.92f) {
            this.heapBarColor = COLOR_BAD;
        } else if (this.heapFraction > 0.80f) {
            this.heapBarColor = COLOR_WARN;
        } else {
            this.heapBarColor = COLOR_INDIGO;
        }

        // Compact bottom strip
        sb.setLength(0);
        if (this.gpuProfilerSupported && s.gpuSampleCount > 0) {
            sb.append("GPU ");
            appendFixed1(sb, s.avgGpuMs);
            sb.append("ms | ");
        }
        sb.append("CPU ");
        appendFixed1(sb, s.avgCpuActiveMs);
        sb.append("ms | VRAM ");
        if (vramBudget > 0) {
            appendFixed1(sb, this.vram.usageMB / 1024.0f);
            sb.append('/');
            appendFixed1(sb, vramBudget / 1024.0f);
            sb.append('G');
        } else {
            sb.append(this.vram.usageMB).append('M');
        }
        this.compactBottomText = sb.toString();

        // Histogram bucket labels + percentages
        int totalSamples = s.sampleCount;
        for (int b = 0; b < FrameMetricsRing.HISTOGRAM_BUCKET_COUNT; b++) {
            int pct = (totalSamples > 0)
                    ? Math.round((s.histogramBuckets[b] * 100.0f) / totalSamples)
                    : 0;
            sb.setLength(0);
            sb.append(HIST_BUCKET_LABELS[b]).append(' ').append(pct).append('%');
            this.histBucketTexts[b] = sb.toString();
        }

        // Scene & Engine lines
        String builders = this.builderStatsSummary.isEmpty() ? "--" : this.builderStatsSummary;
        if (this.hybridEnabled) {
            sb.setLength(0);
            sb.append("Sec ").append(this.visibleSections)
                    .append("  BLAS ").append(this.activeBlas)
                    .append(" TLAS ").append(this.tlasInstances)
                    .append("  Lgt ").append(this.activeLights)
                    .append("  Cld ").append(this.cloudQualityLabel);
            this.sceneLine1 = sb.toString();

            sb.setLength(0);
            sb.append("Sec ").append(this.visibleSections)
                    .append("  BLAS ").append(this.activeBlas)
                    .append(" TLAS ").append(this.tlasInstances)
                    .append("  Lgt ").append(this.activeLights)
                    .append("  Shd ");
            if (this.shadowRes > 0) {
                sb.append(this.shadowRes);
            } else if (this.shadowFarActive) {
                sb.append("FAR");
            } else {
                sb.append("OFF");
            }
            sb.append("  Cld ").append(this.cloudQualityLabel);
            this.sceneLine2 = sb.toString();

            sb.setLength(0);
            sb.append("VB ").append(this.chunkMem.vbUsedMB).append('/').append(this.chunkMem.vbSizeMB)
                    .append(" IB ").append(this.chunkMem.ibUsedMB).append('/').append(this.chunkMem.ibSizeMB)
                    .append(" Frag ").append(this.chunkMem.fragMB).append("M (")
                    .append(this.chunkMem.allocatedAreas).append("A) | ").append(builders);
            this.engineLine1 = sb.toString();

            sb.setLength(0);
            sb.append("Dyn ").append(this.dynamicLights)
                    .append(" Cap ").append(this.dynamicCapsules)
                    .append(" OBB ").append(this.entityObbs)
                    .append(" Fwd ").append(this.forwardDraws)
                    .append(" | Vox ").append(this.voxelBatch).append('/').append(this.voxelUploads)
                    .append(" | Exp ");
            appendFixed2(sb, this.adaptedExposure);
            sb.append(" L ");
            appendFixed2(sb, this.avgLum);
            this.engineLine2 = sb.toString();
        } else {
            sb.setLength(0);
            sb.append("Sec ").append(this.visibleSections)
                    .append("  VB ").append(this.chunkMem.vbUsedMB).append('/').append(this.chunkMem.vbSizeMB)
                    .append("M IB ").append(this.chunkMem.ibUsedMB).append('/').append(this.chunkMem.ibSizeMB)
                    .append("M  ").append(builders);
            this.sceneLine1 = sb.toString();
            this.sceneLine2 = this.sceneLine1;

            sb.setLength(0);
            sb.append("VB ").append(this.chunkMem.vbUsedMB).append('/').append(this.chunkMem.vbSizeMB)
                    .append(" IB ").append(this.chunkMem.ibUsedMB).append('/').append(this.chunkMem.ibSizeMB)
                    .append(" Frag ").append(this.chunkMem.fragMB).append("M (")
                    .append(this.chunkMem.allocatedAreas).append("A) | ").append(builders);
            this.engineLine1 = sb.toString();
            this.engineLine2 = "";
        }

        this.gpuNameLine = truncate(this.gpuName, 54);
    }

    private void resetChunkMem() {
        this.chunkMem.vbUsedMB = 0;
        this.chunkMem.vbSizeMB = 0;
        this.chunkMem.ibUsedMB = 0;
        this.chunkMem.ibSizeMB = 0;
        this.chunkMem.fragMB = 0;
        this.chunkMem.allocatedAreas = 0;
    }

    private static boolean isNestedPass(GpuPassProfiler.Pass pass) {
        return pass == GpuPassProfiler.Pass.WINDOW_A
                || pass == GpuPassProfiler.Pass.WINDOW_B
                || pass == GpuPassProfiler.Pass.CLOUD_MARCH
                || pass == GpuPassProfiler.Pass.CLOUD_RESOLVE;
    }

    private static boolean isHybridOnlyPass(GpuPassProfiler.Pass pass) {
        return pass != GpuPassProfiler.Pass.FRAME_TOTAL
                && pass != GpuPassProfiler.Pass.GBUFFER;
    }

    public static FrameMetricsRing.GpuPassGroup groupForPass(GpuPassProfiler.Pass pass) {
        return switch (pass) {
            case SHADOW_MAP -> FrameMetricsRing.GpuPassGroup.SHADOW;
            case GBUFFER, TRANSLUCENT, FORWARD_ENTITY, HAND_PASS -> FrameMetricsRing.GpuPassGroup.GEOMETRY;
            case VOXEL_UPLOAD, LIGHT_GRID, RT_AS_BUILD, TLAS_BUILD -> FrameMetricsRing.GpuPassGroup.WORLD_RT_AS;
            case ATMO_LUTS, DIRECT_LIGHT, WINDOW_A, WINDOW_B, SIGMA_SUN -> FrameMetricsRing.GpuPassGroup.DIRECT_ATMO;
            case DIFFUSE_GI, SVGF_DENOISE -> FrameMetricsRing.GpuPassGroup.GI_SVGF;
            case RT_SPECULAR -> FrameMetricsRing.GpuPassGroup.RT_SPECULAR;
            case CLOUDS_FOG, CLOUD_MARCH, CLOUD_RESOLVE, RAIN_SIM, RAIN_RENDER -> FrameMetricsRing.GpuPassGroup.VOL_RAIN;
            case UPSCALER, TONEMAP_HUD, FRAME_TOTAL -> FrameMetricsRing.GpuPassGroup.UPSCALE_POST;
        };
    }

    public static String displayNameForPass(GpuPassProfiler.Pass pass) {
        return switch (pass) {
            case FRAME_TOTAL -> "Frame Total";
            case DIRECT_LIGHT -> "Direct+WinA/B";
            case WINDOW_A -> "Window A";
            case WINDOW_B -> "Window B";
            case SIGMA_SUN -> "SIGMA Sun";
            case DIFFUSE_GI -> "Diffuse GI";
            case SVGF_DENOISE -> "SVGF Denoise";
            case RT_SPECULAR -> "RT Specular";
            case GBUFFER -> "G-Buffer";
            case SHADOW_MAP -> "Shadow Map";
            case UPSCALER -> "Upscaler";
            case TONEMAP_HUD -> "Tonemap+HUD";
            case CLOUDS_FOG -> "Clouds/Fog";
            case CLOUD_MARCH -> "Cloud March";
            case CLOUD_RESOLVE -> "Cloud Res";
            case TRANSLUCENT -> "Translucent";
            case FORWARD_ENTITY -> "Fwd Entity";
            case HAND_PASS -> "Hand Pass";
            case TLAS_BUILD -> "TLAS Build";
            case RT_AS_BUILD -> "RT AS Build";
            case ATMO_LUTS -> "Atmo LUTs";
            case VOXEL_UPLOAD -> "Voxel Upload";
            case LIGHT_GRID -> "Light Grid";
            case RAIN_SIM -> "Rain Sim";
            case RAIN_RENDER -> "Rain Render";
        };
    }

    private static String shortenUpscalerInfo(String info) {
        if (info == null || info.isBlank()) {
            return "None";
        }
        String trimmed = info.trim();
        if (trimmed.equalsIgnoreCase("BilinearFallback")) {
            return "Bilinear";
        }
        int paren = trimmed.indexOf('(');
        if (paren > 0) {
            trimmed = trimmed.substring(0, paren).trim();
        }
        return truncate(trimmed, 10);
    }

    private static String formatRtModeShort(HybridConfig.RtMode mode) {
        if (mode == null) {
            return "OFF";
        }
        return switch (mode) {
            case OFF -> "OFF";
            case HYBRID -> "HYB";
            case FULL -> "FULL";
        };
    }

    private static String formatCloudQualityShort(HybridConfig.CloudQuality quality) {
        if (quality == null) {
            return "BAL";
        }
        return switch (quality) {
            case PERFORMANCE -> "PERF";
            case BALANCED -> "BAL";
            case HIGH -> "HIGH";
        };
    }

    private String formatMsCompact(float ms) {
        StringBuilder sb = this.fmtBuf;
        sb.setLength(0);
        if (ms >= 10.0f) {
            appendFixed1(sb, ms);
        } else {
            appendFixed2(sb, ms);
        }
        sb.append("ms");
        return sb.toString();
    }

    private String formatFixed2Ms(float ms) {
        StringBuilder sb = this.fmtBuf;
        sb.setLength(0);
        appendFixed2(sb, ms);
        sb.append("ms");
        return sb.toString();
    }

    private String formatPct2(float pct) {
        int rounded = Float.isFinite(pct) ? Math.round(pct) : 0;
        StringBuilder sb = this.fmtBuf;
        sb.setLength(0);
        if (rounded >= 0 && rounded < 10) {
            sb.append(' ');
        }
        sb.append(rounded).append('%');
        return sb.toString();
    }

    private static void appendFixed1(StringBuilder sb, float v) {
        if (!Float.isFinite(v)) {
            sb.append("0.0");
            return;
        }
        long tenths = Math.round(v * 10.0);
        if (tenths < 0L) {
            sb.append('-');
            tenths = -tenths;
        }
        sb.append(tenths / 10L).append('.').append(tenths % 10L);
    }

    private static void appendFixed2(StringBuilder sb, float v) {
        if (!Float.isFinite(v)) {
            sb.append("0.00");
            return;
        }
        long hundredths = Math.round(v * 100.0);
        if (hundredths < 0L) {
            sb.append('-');
            hundredths = -hundredths;
        }
        long whole = hundredths / 100L;
        long frac = hundredths % 100L;
        sb.append(whole).append('.');
        if (frac < 10L) {
            sb.append('0');
        }
        sb.append(frac);
    }

    private static String truncate(String s, int maxLen) {
        if (s == null) {
            return "";
        }
        if (s.length() <= maxLen) {
            return s;
        }
        return (maxLen > 2) ? (s.substring(0, maxLen - 2) + "..") : s.substring(0, maxLen);
    }
}
