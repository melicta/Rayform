package net.vulkanmod.render.profiling.hud;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.navigation.ScreenRectangle;
import net.vulkanmod.vulkan.GpuPassProfiler;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix3x2f;
import org.joml.Matrix3x2fStack;

import java.util.Objects;

/**
 * Modern dark-glass real-time Performance Metrics HUD overlay supporting
 * {@link PerfHudMode#COMPACT}, {@link PerfHudMode#STANDARD}, and {@link PerfHudMode#DETAILED}
 * layouts in both Hybrid Path Tracing and Raster modes.
 *
 * <p>All panel backgrounds, borders, dividers, graphs, bars, and histograms are batched into
 * a single {@link MetricsBatchRenderer} pass (1 Vulkan draw call) before rendering pre-formatted
 * text with explicit non-zero ARGB alpha. Steady-state frames between {@link PerfHudConfig#REFRESH_MS}
 * ticks perform zero heap allocations.</p>
 */
public final class PerfHudOverlay {

    public static PerfHudOverlay INSTANCE;

    private static final float SCREEN_MARGIN = 6.0f;

    private static final float COMPACT_W = 232.0f;
    private static final float COMPACT_H = 82.0f;
    private static final float STANDARD_W = 304.0f;
    private static final float DETAILED_W = 344.0f;

    // Dark-glass palette (all text colors carry explicit non-zero ARGB alpha)
    private static final int BG_BASE_RGB = 0x0B0E14;
    private static final int GRAPH_BG_RGB = 0x06080C;
    private static final int BORDER_COLOR = 0x28FFFFFF;
    private static final int GRAPH_BORDER_COLOR = 0x22FFFFFF;
    private static final int DIVIDER_COLOR = 0x20FFFFFF;
    private static final int BAR_TRACK_COLOR = 0x5518202C;

    private static final int TEXT_PRIMARY = 0xFFF1F5F9;
    private static final int TEXT_SECONDARY = 0xFFB8C2D1;
    private static final int TEXT_MUTED = 0xFF8A95A8;
    private static final int TEXT_NESTED = 0xFF94A3B8;
    private static final int TEXT_GRAPH_LABEL = 0xBB94A3B8;

    private static final int CURVE_FRAME_AREA_TOP = 0x4238BDF8;
    private static final int CURVE_FRAME_AREA_BOT = 0x080B1220;
    private static final int CURVE_FRAME_LINE = 0xFFF1F5F9;
    private static final int CURVE_SPIKE_PIP = 0xFFF87171;
    private static final int CURVE_GPU_LINE = 0xFFFBBF24;
    private static final int CURVE_CPU_LINE = 0xFF38BDF8;
    private static final int REF_70_FPS_COLOR = 0x664ADE80;
    private static final int REF_60_FPS_COLOR = 0x66FBBF24;

    private static final int CPU_BAR_ACTIVE_COLOR = 0xFF38BDF8;
    private static final int CPU_BAR_WAIT_COLOR = 0xFFA78BFA;
    private static final int CPU_BAR_PACING_COLOR = 0xFF4DB6AC;

    private static final int[] GPU_GROUP_COLORS = new int[FrameMetricsRing.GPU_GROUP_COUNT];
    static {
        for (int i = 0; i < FrameMetricsRing.GPU_GROUP_COUNT; i++) {
            GPU_GROUP_COLORS[i] = FrameMetricsRing.GpuPassGroup.VALUES[i].argbColor;
        }
    }

    private static final int[] HIST_BUCKET_COLORS = {
            0xFF34D399, // <8ms
            0xFF4ADE80, // 8-14.3ms
            0xFFFBBF24, // 14.3-16.7ms
            0xFFFB923C, // 16.7-25ms
            0xFFF87171  // >25ms
    };

    private final Minecraft minecraft;
    private final MetricsBatchRenderer batch = new MetricsBatchRenderer();
    private final MetricsSnapshot snapshot = new MetricsSnapshot();

    // T5-P3: Cached static/throttled HUD geometry mesh rebuilt only on MetricsSnapshot refresh
    // or layout/pose/opacity/scissor changes (GuiRenderer merges consecutive GUI QUADS elements
    // into the same Vulkan draw call as the live timeline curves).
    private final MetricsQuadMeshState staticMesh = new MetricsQuadMeshState(512);
    private final Matrix3x2f cachedStaticPose = new Matrix3x2f();
    private @Nullable ScreenRectangle cachedStaticScissor = null;
    private PerfHudMode cachedStaticMode = null;
    private float cachedStaticW = -1f;
    private float cachedStaticH = -1f;
    private int cachedStaticBgAlpha = -1;
    private boolean hasStaticMesh = false;

    // T5-P3: Cached font.width() results updated only when MetricsSnapshot refreshes or Font/mode changes.
    private @Nullable Font cachedWidthFont = null;
    private int cachedFpsMainW;
    private int cachedCompactSubW;
    private int cachedModeBadgeW;
    private int cachedBottleneckW;
    private int cachedGraphMaxW;
    private int cachedGpuTotalW;
    private int cachedGpuPassesLabelW;
    private int cachedCpuSummaryW;
    private final int[] cachedPassMsW = new int[GpuPassProfiler.Pass.values().length];
    private final int[] cachedPassShortMsW = new int[GpuPassProfiler.Pass.values().length];
    private final int[] cachedPassPctW = new int[GpuPassProfiler.Pass.values().length];
    private final int[] cachedCpuSpanW = new int[CpuFrameTimings.SPAN_COUNT];
    private final int[] cachedHistBucketW = new int[FrameMetricsRing.HISTOGRAM_BUCKET_COUNT];

    public PerfHudOverlay(Minecraft minecraft) {
        this.minecraft = minecraft;
    }

    public static void createInstance(Minecraft minecraft) {
        INSTANCE = new PerfHudOverlay(minecraft);
    }

    public MetricsSnapshot getSnapshot() {
        return this.snapshot;
    }

    public void render(GuiGraphics guiGraphics) {
        PerfHudMode mode = PerfHudConfig.MODE;
        if (mode == PerfHudMode.OFF || PerfHudConfig.isSuppressedByBench() || guiGraphics == null) {
            return;
        }

        Font font = (this.minecraft != null) ? this.minecraft.font : null;
        if (font == null) {
            return;
        }

        boolean snapshotRefreshed = this.snapshot.updateIfDue(this.minecraft);
        if (snapshotRefreshed || font != this.cachedWidthFont) {
            refreshCachedFontWidths(font);
        }

        float panelW = computePanelWidth(mode);
        float panelH = computePanelHeight(mode);

        int guiW = guiGraphics.guiWidth();
        int guiH = guiGraphics.guiHeight();
        float scale = PerfHudConfig.SCALE_PERCENT / 100.0f;

        // Shrink gracefully if the viewport is smaller than the scaled panel
        float maxW = Math.max(64.0f, guiW - SCREEN_MARGIN * 2.0f);
        float maxH = Math.max(64.0f, guiH - SCREEN_MARGIN * 2.0f);
        if (panelW * scale > maxW) {
            scale = maxW / panelW;
        }
        if (panelH * scale > maxH) {
            scale = Math.min(scale, maxH / panelH);
        }

        float scaledW = panelW * scale;
        float scaledH = panelH * scale;

        float panelX;
        if (PerfHudConfig.CORNER == PerfHudCorner.TOP_RIGHT) {
            panelX = Math.max(SCREEN_MARGIN, guiW - SCREEN_MARGIN - scaledW);
        } else {
            panelX = SCREEN_MARGIN;
        }
        panelX = Math.max(SCREEN_MARGIN, Math.min(panelX, Math.max(SCREEN_MARGIN, guiW - SCREEN_MARGIN - scaledW)));
        float panelY = SCREEN_MARGIN;

        int bgAlpha = Math.round(PerfHudConfig.OPACITY * 2.55f);
        int panelBg = MetricsBatchRenderer.withAlpha(BG_BASE_RGB, bgAlpha);
        int graphBg = MetricsBatchRenderer.withAlpha(GRAPH_BG_RGB, Math.min(240, bgAlpha + 26));

        Matrix3x2fStack pose = guiGraphics.pose();
        pose.pushMatrix();
        pose.translate(panelX, panelY);
        pose.scale(scale, scale);

        // Pass 1a: Static/throttled HUD vector geometry (rebuilt only when snapshot refreshes or layout changes)
        ScreenRectangle scissor = guiGraphics.scissorStack.peek();
        boolean needStaticRebuild = snapshotRefreshed
                || !this.hasStaticMesh
                || mode != this.cachedStaticMode
                || bgAlpha != this.cachedStaticBgAlpha
                || panelW != this.cachedStaticW
                || panelH != this.cachedStaticH
                || !samePose2D(pose, this.cachedStaticPose)
                || !Objects.equals(scissor, this.cachedStaticScissor);
        if (needStaticRebuild) {
            this.staticMesh.reset(pose, scissor);
            switch (mode) {
                case COMPACT -> emitCompactStaticGeometry(panelW, panelH, panelBg, graphBg);
                case STANDARD -> emitStandardStaticGeometry(panelW, panelH, panelBg, graphBg);
                case DETAILED -> emitDetailedStaticGeometry(panelW, panelH, panelBg, graphBg);
                default -> {
                }
            }
            this.staticMesh.finishBounds();
            this.cachedStaticPose.set(pose);
            this.cachedStaticScissor = scissor;
            this.cachedStaticMode = mode;
            this.cachedStaticW = panelW;
            this.cachedStaticH = panelH;
            this.cachedStaticBgAlpha = bgAlpha;
            this.hasStaticMesh = true;
        }
        if (!this.staticMesh.isEmpty() && this.staticMesh.bounds() != null) {
            guiGraphics.guiRenderState.submitGuiElement(this.staticMesh);
        }

        // Pass 1b: Live scrolling timeline curves (merged with Pass 1a into 1 GUI QUADS draw call)
        this.batch.begin(guiGraphics);
        switch (mode) {
            case COMPACT -> emitCompactLiveCurves(panelW);
            case STANDARD -> emitStandardLiveCurves(panelW);
            case DETAILED -> emitDetailedLiveCurves(panelW);
            default -> {
            }
        }
        this.batch.flush(guiGraphics);

        // Pass 2: Crisp pre-formatted text drawn on top of the vector layer (zero per-frame font.width() calls)
        switch (mode) {
            case COMPACT -> emitCompactText(guiGraphics, font, panelW);
            case STANDARD -> emitStandardText(guiGraphics, font, panelW);
            case DETAILED -> emitDetailedText(guiGraphics, font, panelW);
            default -> {
            }
        }

        pose.popMatrix();
    }

    private void refreshCachedFontWidths(Font font) {
        MetricsSnapshot s = this.snapshot;
        this.cachedWidthFont = font;
        this.cachedFpsMainW = font.width(s.fpsMainText);
        this.cachedCompactSubW = font.width(s.compactSubText);
        this.cachedModeBadgeW = font.width(s.modeBadge);
        this.cachedBottleneckW = font.width(s.bottleneckBadge);
        this.cachedGraphMaxW = font.width(s.graphMaxLabel);
        this.cachedGpuTotalW = font.width(s.gpuTotalLabel);
        this.cachedGpuPassesLabelW = font.width("GPU Passes");
        this.cachedCpuSummaryW = font.width(s.cpuSummaryLabel);

        int passCount = Math.min(s.activeGpuPassCount, this.cachedPassMsW.length);
        for (int i = 0; i < passCount; i++) {
            this.cachedPassMsW[i] = font.width(s.passMsTexts[i]);
            this.cachedPassShortMsW[i] = font.width(s.passShortMsTexts[i]);
            this.cachedPassPctW[i] = font.width(s.passPctTexts[i]);
        }
        for (int i = 0; i < CpuFrameTimings.SPAN_COUNT; i++) {
            this.cachedCpuSpanW[i] = font.width(s.cpuSpanTexts[i]);
        }
        for (int b = 0; b < FrameMetricsRing.HISTOGRAM_BUCKET_COUNT; b++) {
            this.cachedHistBucketW[b] = font.width(s.histBucketTexts[b]);
        }
    }

    private static boolean samePose2D(Matrix3x2f a, Matrix3x2f b) {
        return Float.floatToRawIntBits(a.m00()) == Float.floatToRawIntBits(b.m00())
                && Float.floatToRawIntBits(a.m01()) == Float.floatToRawIntBits(b.m01())
                && Float.floatToRawIntBits(a.m10()) == Float.floatToRawIntBits(b.m10())
                && Float.floatToRawIntBits(a.m11()) == Float.floatToRawIntBits(b.m11())
                && Float.floatToRawIntBits(a.m20()) == Float.floatToRawIntBits(b.m20())
                && Float.floatToRawIntBits(a.m21()) == Float.floatToRawIntBits(b.m21());
    }

    // -------------------------------------------------------------------------
    // Dynamic Panel Sizing
    // -------------------------------------------------------------------------

    private float computePanelWidth(PerfHudMode mode) {
        return switch (mode) {
            case COMPACT -> COMPACT_W;
            case STANDARD -> STANDARD_W;
            case DETAILED -> DETAILED_W;
            default -> 0.0f;
        };
    }

    private float computePanelHeight(PerfHudMode mode) {
        return switch (mode) {
            case COMPACT -> COMPACT_H;
            case STANDARD -> computeStandardHeight();
            case DETAILED -> computeDetailedHeight();
            default -> 0.0f;
        };
    }

    private float computeStandardHeight() {
        float y = 34.0f; // top accent + 2 header rows + divider
        y += 52.0f + 6.0f; // timeline graph + gap

        if (this.snapshot.gpuProfilerSupported) {
            y += 12.0f; // GPU Pipeline header
            y += 7.0f + 4.0f; // stacked bar + gap
            y += this.snapshot.standardTopPassCount * 11.0f;
            y += 6.0f; // divider + gap
        }

        // Memory (VRAM + Heap) + Scene summary + bottom padding
        y += 11.0f + 11.0f + 11.0f + 6.0f;
        return y;
    }

    private float computeDetailedHeight() {
        float y = 34.0f; // top accent + 2 header rows + divider
        y += 44.0f + 6.0f; // timeline graph + gap

        if (this.snapshot.gpuProfilerSupported) {
            y += 11.0f; // GPU Passes header
            y += 6.0f + 4.0f; // stacked bar + gap
            int passRows = (this.snapshot.activeGpuPassCount + 1) >>> 1;
            y += passRows * 10.0f;
            y += 6.0f; // divider + gap
        }

        // CPU stages (header + 2-column rows + divider)
        int cpuRows = (CpuFrameTimings.SPAN_COUNT + 1) >>> 1;
        y += 11.0f + cpuRows * 10.0f + 6.0f;

        // Frametime histogram (header + 16px bars + 10px labels + divider)
        y += 10.0f + 16.0f + 11.0f + 6.0f;

        // Memory side-by-side (VRAM left, Heap right: text + bar + divider)
        y += 10.0f + 6.0f + 6.0f;

        // Engine / Hybrid telemetry footer
        y += 10.0f; // sceneLine2
        y += 10.0f; // engineLine1
        if (this.snapshot.hybridEnabled && !this.snapshot.engineLine2.isEmpty()) {
            y += 10.0f;
        }
        if (!this.snapshot.gpuNameLine.isEmpty()) {
            y += 10.0f;
        }
        y += 5.0f; // bottom padding
        return y;
    }

    // -------------------------------------------------------------------------
    // COMPACT Layout (232 x 82)
    // -------------------------------------------------------------------------

    private void emitCompactStaticGeometry(float w, float h, int panelBg, int graphBg) {
        MetricsSnapshot s = this.snapshot;

        addStaticPanel(0f, 0f, w, h, panelBg, BORDER_COLOR, s.statusAccentColor, 2f);

        float gx = 7f;
        float gy = 20f;
        float gw = w - 14f;
        float gh = 42f;
        float maxY = Math.max(1.0f, s.summary.yAxisMaxMs);

        addStaticRect(gx, gy, gw, gh, graphBg);
        addStaticOutline(gx, gy, gw, gh, 1f, GRAPH_BORDER_COLOR);

        emitStaticReferenceLines(gx + 1f, gy + 1f, gw - 2f, gh - 2f, maxY);
    }

    private void emitCompactLiveCurves(float w) {
        FrameMetricsRing ring = FrameMetricsRing.getInstance();
        int cpuCount = ring.getCpuCount();
        if (cpuCount < 2) {
            return;
        }
        float gx = 7f;
        float gy = 20f;
        float gw = w - 14f;
        float gh = 42f;
        float maxY = Math.max(1.0f, this.snapshot.summary.yAxisMaxMs);
        float[] frameRing = ring.getFrameTimeRing();
        int cpuCur = ring.getCpuCursor();
        this.batch.addAreaFill(
                frameRing, cpuCount, cpuCur,
                gx + 1f, gy + 1f, gw - 2f, gh - 2f,
                maxY, CURVE_FRAME_AREA_TOP, CURVE_FRAME_AREA_BOT
        );
        this.batch.addPolyline(
                frameRing, cpuCount, cpuCur,
                gx + 1f, gy + 1f, gw - 2f, gh - 2f,
                maxY, 1.3f, CURVE_FRAME_LINE, CURVE_SPIKE_PIP
        );
    }

    private void emitCompactText(GuiGraphics g, Font font, float w) {
        MetricsSnapshot s = this.snapshot;

        // Header row: FPS + ms/1% + [BOTTLENECK] [MODE]
        g.drawString(font, s.fpsMainText, 7, 6, s.fpsTextColor, false);
        int subX = 7 + this.cachedFpsMainW + 5;
        g.drawString(font, s.compactSubText, subX, 6, TEXT_SECONDARY, false);

        int modeX = (int) w - 7 - this.cachedModeBadgeW;
        g.drawString(font, s.modeBadge, modeX, 6, s.modeBadgeColor, false);

        int bnX = modeX - this.cachedBottleneckW - 3;
        if (bnX > subX + this.cachedCompactSubW + 2) {
            g.drawString(font, s.bottleneckBadge, bnX, 6, s.bottleneckColor, false);
        }

        // Graph top-right Y max scale label
        g.drawString(font, s.graphMaxLabel, (int) w - 9 - this.cachedGraphMaxW, 22, TEXT_GRAPH_LABEL, false);

        // Bottom strip
        g.drawString(font, s.compactBottomText, 7, 67, TEXT_SECONDARY, false);
    }

    // -------------------------------------------------------------------------
    // STANDARD Layout (304 x dynamic ~182..224)
    // -------------------------------------------------------------------------

    private void emitStandardStaticGeometry(float w, float h, int panelBg, int graphBg) {
        MetricsSnapshot s = this.snapshot;

        float pad = 8f;
        float iw = w - pad * 2f;

        addStaticPanel(0f, 0f, w, h, panelBg, BORDER_COLOR, s.statusAccentColor, 2f);
        addStaticRect(pad, 30f, iw, 1f, DIVIDER_COLOR);

        // Dual-curve timeline graph frame & reference rules
        float gy = 34f;
        float gh = 52f;
        emitStaticTimelineFrame(pad, gy, iw, gh, graphBg, Math.max(1.0f, s.summary.yAxisMaxMs));

        // Inline legend color dots inside top-left of graph
        addStaticColorDot(pad + 6f, gy + 6f, 2f, CURVE_FRAME_LINE);
        addStaticColorDot(pad + 34f, gy + 6f, 2f, CURVE_GPU_LINE);
        addStaticColorDot(pad + 64f, gy + 6f, 2f, CURVE_CPU_LINE);

        float y = gy + gh + 6f;

        // GPU Pipeline section
        if (s.gpuProfilerSupported) {
            y += 12f; // header text row
            addStaticStackedBar(
                    pad, y, iw, 7f,
                    s.summary.avgGpuGroupMs, GPU_GROUP_COLORS,
                    FrameMetricsRing.GPU_GROUP_COUNT, s.gpuStackedTotalMs, BAR_TRACK_COLOR
            );
            y += 11f;

            float barScale = Math.max(Math.max(s.summary.avgGpuMs, s.maxActivePassMs), 0.1f);
            float barX = pad + 98f;
            float barW = 104f;
            for (int i = 0; i < s.standardTopPassCount; i++) {
                int idx = s.standardTopPassIndices[i];
                MetricsSnapshot.GpuPassEntry entry = s.activeGpuPasses[idx];
                addStaticColorDot(pad + 3f, y + 4f, 2.2f, entry.color);
                addStaticProgressBar(barX, y + 2f, barW, 5f, entry.avgMs / barScale, BAR_TRACK_COLOR, entry.color);
                y += 11f;
            }
            addStaticRect(pad, y + 2f, iw, 1f, DIVIDER_COLOR);
            y += 6f;
        }

        // Memory progress bars (right side of VRAM & Heap rows)
        float memBarX = pad + 174f;
        float memBarW = iw - 174f;
        addStaticProgressBar(memBarX, y + 2f, memBarW, 5.5f, s.vramFraction, BAR_TRACK_COLOR, s.vramBarColor);
        y += 11f;
        addStaticProgressBar(memBarX, y + 2f, memBarW, 5.5f, s.heapFraction, BAR_TRACK_COLOR, s.heapBarColor);
    }

    private void emitStandardLiveCurves(float w) {
        float pad = 8f;
        emitTimelineCurvesOnly(
                FrameMetricsRing.getInstance(),
                pad, 34f, w - pad * 2f, 52f,
                Math.max(1.0f, this.snapshot.summary.yAxisMaxMs)
        );
    }

    private void emitStandardText(GuiGraphics g, Font font, float w) {
        MetricsSnapshot s = this.snapshot;
        int pad = 8;
        int right = (int) w - pad;

        // Header row 1
        g.drawString(font, s.fpsMainText, pad, 6, s.fpsTextColor, false);
        int subX = pad + this.cachedFpsMainW + 6;
        g.drawString(font, s.fpsSubText, subX, 6, TEXT_SECONDARY, false);
        g.drawString(font, s.modeBadge, right - this.cachedModeBadgeW, 6, s.modeBadgeColor, false);

        // Header row 2
        g.drawString(font, s.bottleneckBadge, pad, 18, s.bottleneckColor, false);
        int detX = pad + this.cachedBottleneckW + 5;
        g.drawString(font, s.headerDetailText, detX, 18, TEXT_MUTED, false);

        // Graph legend & Y-scale label
        g.drawString(font, "Frm", pad + 10, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, "GPU", pad + 38, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, "CPU", pad + 68, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, s.graphMaxLabel, right - 2 - this.cachedGraphMaxW, 36, TEXT_GRAPH_LABEL, false);

        int y = 92;

        // GPU Pipeline section
        if (s.gpuProfilerSupported) {
            g.drawString(font, "GPU Pipeline", pad, y, TEXT_MUTED, false);
            g.drawString(font, s.gpuTotalLabel, right - this.cachedGpuTotalW, y, CURVE_GPU_LINE, false);
            y += 23; // 12 header + 7 stacked bar + 4 gap

            for (int i = 0; i < s.standardTopPassCount; i++) {
                int idx = s.standardTopPassIndices[i];
                g.drawString(font, s.passLabels[idx], pad + 9, y, TEXT_PRIMARY, false);

                int pctX = right - this.cachedPassPctW[idx];
                g.drawString(font, s.passPctTexts[idx], pctX, y, TEXT_MUTED, false);

                int msX = right - 26 - this.cachedPassMsW[idx];
                g.drawString(font, s.passMsTexts[idx], msX, y, TEXT_SECONDARY, false);
                y += 11;
            }
            y += 6;
        }

        // Memory rows
        g.drawString(font, s.vramLineText, pad, y, TEXT_PRIMARY, false);
        y += 11;
        g.drawString(font, s.heapLineText, pad, y, TEXT_SECONDARY, false);
        y += 11;

        // Scene summary line
        g.drawString(font, s.sceneLine1, pad, y, TEXT_MUTED, false);
    }

    // -------------------------------------------------------------------------
    // DETAILED Layout (344 x dynamic up to ~366)
    // -------------------------------------------------------------------------

    private void emitDetailedStaticGeometry(float w, float h, int panelBg, int graphBg) {
        MetricsSnapshot s = this.snapshot;

        float pad = 8f;
        float iw = w - pad * 2f;
        float colGap = 8f;
        float colW = (iw - colGap) * 0.5f; // 160px per column
        float col0X = pad;
        float col1X = pad + colW + colGap;

        addStaticPanel(0f, 0f, w, h, panelBg, BORDER_COLOR, s.statusAccentColor, 2f);
        addStaticRect(pad, 30f, iw, 1f, DIVIDER_COLOR);

        // Dual-curve timeline graph frame & reference rules
        float gy = 34f;
        float gh = 44f;
        emitStaticTimelineFrame(pad, gy, iw, gh, graphBg, Math.max(1.0f, s.summary.yAxisMaxMs));
        addStaticColorDot(pad + 6f, gy + 6f, 2f, CURVE_FRAME_LINE);
        addStaticColorDot(pad + 34f, gy + 6f, 2f, CURVE_GPU_LINE);
        addStaticColorDot(pad + 64f, gy + 6f, 2f, CURVE_CPU_LINE);

        float y = gy + gh + 6f;

        // Full 2-column GPU pass matrix
        if (s.gpuProfilerSupported) {
            y += 11f; // section header
            addStaticStackedBar(
                    pad, y, iw, 6f,
                    s.summary.avgGpuGroupMs, GPU_GROUP_COLORS,
                    FrameMetricsRing.GPU_GROUP_COUNT, s.gpuStackedTotalMs, BAR_TRACK_COLOR
            );
            y += 10f;

            float barScale = Math.max(Math.max(s.summary.avgGpuMs, s.maxActivePassMs), 0.1f);
            int passCount = s.activeGpuPassCount;
            int passRows = (passCount + 1) >>> 1;
            for (int r = 0; r < passRows; r++) {
                float rowY = y + r * 10f;
                int leftIdx = r * 2;
                emitDetailedPassCellGeo(col0X, rowY, s.activeGpuPasses[leftIdx], barScale);
                int rightIdx = leftIdx + 1;
                if (rightIdx < passCount) {
                    emitDetailedPassCellGeo(col1X, rowY, s.activeGpuPasses[rightIdx], barScale);
                }
            }
            y += passRows * 10f;
            addStaticRect(pad, y + 2f, iw, 1f, DIVIDER_COLOR);
            y += 6f;
        }

        // CPU Stage Breakdown (2 columns x cpuRows rows)
        y += 11f; // header row
        float cpuBarScale = Math.max(s.summary.avgFrameMs, 1.0f);
        int cpuCount = CpuFrameTimings.SPAN_COUNT;
        int cpuRows = (cpuCount + 1) >>> 1;
        for (int r = 0; r < cpuRows; r++) {
            float rowY = y + r * 10f;
            emitCpuSpanBar(col0X, rowY, r, s.cpuSpanMs[r], cpuBarScale);
            int rightIdx = r + cpuRows;
            if (rightIdx < cpuCount) {
                emitCpuSpanBar(col1X, rowY, rightIdx, s.cpuSpanMs[rightIdx], cpuBarScale);
            }
        }
        y += cpuRows * 10f;
        addStaticRect(pad, y + 2f, iw, 1f, DIVIDER_COLOR);
        y += 6f;

        // Frametime distribution histogram (5 buckets)
        y += 10f; // header
        addStaticHistogram(
                s.summary.histogramBuckets, s.summary.sampleCount, HIST_BUCKET_COLORS,
                pad, y, iw, 16f, BAR_TRACK_COLOR
        );
        y += 16f + 11f; // bars + bucket labels
        addStaticRect(pad, y + 2f, iw, 1f, DIVIDER_COLOR);
        y += 6f;

        // Memory side-by-side (VRAM left, Heap right)
        y += 10f; // text labels row
        addStaticProgressBar(col0X, y, colW, 5f, s.vramFraction, BAR_TRACK_COLOR, s.vramBarColor);
        addStaticProgressBar(col1X, y, colW, 5f, s.heapFraction, BAR_TRACK_COLOR, s.heapBarColor);
        y += 6f;
        addStaticRect(pad, y + 2f, iw, 1f, DIVIDER_COLOR);
    }

    private void emitDetailedLiveCurves(float w) {
        float pad = 8f;
        emitTimelineCurvesOnly(
                FrameMetricsRing.getInstance(),
                pad, 34f, w - pad * 2f, 44f,
                Math.max(1.0f, this.snapshot.summary.yAxisMaxMs)
        );
    }

    private void emitDetailedPassCellGeo(float cellX, float rowY, MetricsSnapshot.GpuPassEntry entry, float barScale) {
        int color = entry.nested ? MetricsBatchRenderer.withAlpha(entry.color, 175) : entry.color;
        addStaticColorDot(cellX + 2.5f, rowY + 4f, 1.8f, color);
        addStaticProgressBar(cellX + 82f, rowY + 2.5f, 40f, 4f, entry.avgMs / barScale, BAR_TRACK_COLOR, color);
    }

    private void emitCpuSpanBar(float cellX, float rowY, int spanIdx, float ms, float scale) {
        CpuFrameTimings.CpuSpan span = CpuFrameTimings.CpuSpan.VALUES[spanIdx];
        int color = (span == CpuFrameTimings.CpuSpan.PACING)
                ? CPU_BAR_PACING_COLOR
                : (span.activeCpu ? CPU_BAR_ACTIVE_COLOR : CPU_BAR_WAIT_COLOR);
        addStaticProgressBar(cellX + 56f, rowY + 2.5f, 66f, 4f, ms / scale, BAR_TRACK_COLOR, color);
    }

    private void emitDetailedText(GuiGraphics g, Font font, float w) {
        MetricsSnapshot s = this.snapshot;
        int pad = 8;
        int right = (int) w - pad;
        int iw = (int) w - pad * 2;
        int colGap = 8;
        int colW = (iw - colGap) / 2; // 160
        int col0X = pad;
        int col1X = pad + colW + colGap;

        // Header row 1
        g.drawString(font, s.fpsMainText, pad, 6, s.fpsTextColor, false);
        int subX = pad + this.cachedFpsMainW + 6;
        g.drawString(font, s.fpsSubText, subX, 6, TEXT_SECONDARY, false);
        g.drawString(font, s.modeBadge, right - this.cachedModeBadgeW, 6, s.modeBadgeColor, false);

        // Header row 2
        g.drawString(font, s.bottleneckBadge, pad, 18, s.bottleneckColor, false);
        int detX = pad + this.cachedBottleneckW + 5;
        g.drawString(font, s.headerDetailText, detX, 18, TEXT_MUTED, false);

        // Graph legend & Y-scale
        g.drawString(font, "Frm", pad + 10, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, "GPU", pad + 38, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, "CPU", pad + 68, 36, TEXT_GRAPH_LABEL, false);
        g.drawString(font, s.graphMaxLabel, right - 2 - this.cachedGraphMaxW, 36, TEXT_GRAPH_LABEL, false);

        int y = 84;

        // GPU pass matrix
        if (s.gpuProfilerSupported) {
            g.drawString(font, "GPU Passes", pad, y, TEXT_MUTED, false);
            if (!s.gpuOverlapNote.isEmpty()) {
                int ovX = pad + this.cachedGpuPassesLabelW + 5;
                g.drawString(font, s.gpuOverlapNote, ovX, y, TEXT_NESTED, false);
            }
            g.drawString(font, s.gpuTotalLabel, right - this.cachedGpuTotalW, y, CURVE_GPU_LINE, false);
            y += 21; // 11 header + 6 stacked bar + 4 gap

            int passCount = s.activeGpuPassCount;
            int passRows = (passCount + 1) >>> 1;
            for (int r = 0; r < passRows; r++) {
                int rowY = y + r * 10;
                int leftIdx = r * 2;
                emitDetailedPassCellText(g, font, col0X, colW, rowY, leftIdx);
                int rightIdx = leftIdx + 1;
                if (rightIdx < passCount) {
                    emitDetailedPassCellText(g, font, col1X, colW, rowY, rightIdx);
                }
            }
            y += passRows * 10 + 6;
        }

        // CPU stages
        g.drawString(font, "CPU Stages", pad, y, TEXT_MUTED, false);
        g.drawString(font, s.cpuSummaryLabel, right - this.cachedCpuSummaryW, y, CURVE_CPU_LINE, false);
        y += 11;

        int cpuCount = CpuFrameTimings.SPAN_COUNT;
        int cpuRows = (cpuCount + 1) >>> 1;
        for (int r = 0; r < cpuRows; r++) {
            int rowY = y + r * 10;
            emitCpuSpanText(g, font, col0X, colW, rowY, r);
            int rightIdx = r + cpuRows;
            if (rightIdx < cpuCount) {
                emitCpuSpanText(g, font, col1X, colW, rowY, rightIdx);
            }
        }
        y += cpuRows * 10 + 6;

        // Frametime distribution histogram
        g.drawString(font, "Frametime Distribution", pad, y, TEXT_MUTED, false);
        y += 10 + 17; // header + 16px bars + 1px gap

        int bucketCount = FrameMetricsRing.HISTOGRAM_BUCKET_COUNT;
        float histGap = 2.0f;
        float barW = (iw - histGap * (bucketCount - 1)) / bucketCount;
        for (int b = 0; b < bucketCount; b++) {
            String lbl = s.histBucketTexts[b];
            float centerX = pad + b * (barW + histGap) + barW * 0.5f;
            int tx = Math.round(centerX - this.cachedHistBucketW[b] * 0.5f);
            g.drawString(font, lbl, tx, y, HIST_BUCKET_COLORS[b], false);
        }
        y += 10 + 6;

        // Memory side-by-side labels
        g.drawString(font, s.vramShortText, col0X, y, TEXT_PRIMARY, false);
        g.drawString(font, s.heapLineText, col1X, y, TEXT_SECONDARY, false);
        y += 10 + 6 + 6;

        // Engine / Hybrid telemetry footer
        g.drawString(font, s.sceneLine2, pad, y, TEXT_SECONDARY, false);
        y += 10;
        g.drawString(font, s.engineLine1, pad, y, TEXT_MUTED, false);
        y += 10;
        if (s.hybridEnabled && !s.engineLine2.isEmpty()) {
            g.drawString(font, s.engineLine2, pad, y, TEXT_MUTED, false);
            y += 10;
        }
        if (!s.gpuNameLine.isEmpty()) {
            g.drawString(font, s.gpuNameLine, pad, y, TEXT_NESTED, false);
        }
    }

    private void emitDetailedPassCellText(GuiGraphics g, Font font, int cellX, int colW, int rowY, int idx) {
        MetricsSnapshot s = this.snapshot;
        boolean nested = s.activeGpuPasses[idx].nested;
        int nameColor = nested ? TEXT_NESTED : TEXT_PRIMARY;
        g.drawString(font, s.passLabels[idx], cellX + 7, rowY, nameColor, false);

        int msX = cellX + colW - this.cachedPassShortMsW[idx];
        g.drawString(font, s.passShortMsTexts[idx], msX, rowY, nested ? TEXT_MUTED : TEXT_SECONDARY, false);
    }

    private void emitCpuSpanText(GuiGraphics g, Font font, int cellX, int colW, int rowY, int spanIdx) {
        MetricsSnapshot s = this.snapshot;
        boolean active = CpuFrameTimings.CpuSpan.VALUES[spanIdx].activeCpu;
        g.drawString(font, MetricsSnapshot.CPU_SHORT_LABELS[spanIdx], cellX, rowY, active ? TEXT_PRIMARY : TEXT_NESTED, false);

        int msX = cellX + colW - this.cachedCpuSpanW[spanIdx];
        g.drawString(font, s.cpuSpanTexts[spanIdx], msX, rowY, TEXT_SECONDARY, false);
    }

    // -------------------------------------------------------------------------
    // Shared Graph & Static-Mesh Helpers
    // -------------------------------------------------------------------------

    private void emitStaticTimelineFrame(float x, float y, float w, float h, int graphBg, float maxY) {
        addStaticRect(x, y, w, h, graphBg);
        addStaticOutline(x, y, w, h, 1f, GRAPH_BORDER_COLOR);
        emitStaticReferenceLines(x + 1f, y + 1f, w - 2f, h - 2f, maxY);
    }

    private void emitStaticReferenceLines(float x, float y, float w, float h, float maxY) {
        // 14.3ms (~70 FPS target)
        if (14.3f <= maxY) {
            float y70 = y + h * (1.0f - (14.3f / maxY));
            addStaticDashedHLine(x, y70, w, 4f, 3f, 1f, REF_70_FPS_COLOR);
        }
        // 16.7ms (~60 FPS target)
        if (16.7f <= maxY) {
            float y60 = y + h * (1.0f - (16.7f / maxY));
            addStaticDashedHLine(x, y60, w, 4f, 3f, 1f, REF_60_FPS_COLOR);
        }
    }

    private void emitTimelineCurvesOnly(
            FrameMetricsRing ring,
            float x, float y, float w, float h,
            float maxY
    ) {
        float ix = x + 1f;
        float iy = y + 1f;
        float iw = w - 2f;
        float ih = h - 2f;

        int cpuCount = ring.getCpuCount();
        if (cpuCount >= 2) {
            float[] frameRing = ring.getFrameTimeRing();
            float[] cpuRing = ring.getCpuActiveRing();
            int cpuCur = ring.getCpuCursor();

            this.batch.addAreaFill(
                    frameRing, cpuCount, cpuCur,
                    ix, iy, iw, ih,
                    maxY, CURVE_FRAME_AREA_TOP, CURVE_FRAME_AREA_BOT
            );
            this.batch.addPolyline(
                    cpuRing, cpuCount, cpuCur,
                    ix, iy, iw, ih,
                    maxY, 1.15f, CURVE_CPU_LINE, 0
            );
            this.batch.addPolyline(
                    frameRing, cpuCount, cpuCur,
                    ix, iy, iw, ih,
                    maxY, 1.3f, CURVE_FRAME_LINE, CURVE_SPIKE_PIP
            );
        }

        int gpuCount = ring.getGpuCount();
        if (gpuCount >= 2) {
            this.batch.addPolyline(
                    ring.getGpuTotalRing(), gpuCount, ring.getGpuCursor(),
                    ix, iy, iw, ih,
                    maxY, 1.2f, CURVE_GPU_LINE, 0
            );
        }
    }

    private void addStaticRect(float x, float y, float w, float h, int argb) {
        if (w <= 0f || h <= 0f || (argb >>> 24) == 0) {
            return;
        }
        float x1 = x + w;
        float y1 = y + h;
        this.staticMesh.addQuad(x, y, argb, x, y1, argb, x1, y1, argb, x1, y, argb);
    }

    private void addStaticOutline(float x, float y, float w, float h, float thickness, int argb) {
        if (w <= 0f || h <= 0f || thickness <= 0f || (argb >>> 24) == 0) {
            return;
        }
        if (thickness * 2f >= w || thickness * 2f >= h) {
            addStaticRect(x, y, w, h, argb);
            return;
        }
        addStaticRect(x, y, w, thickness, argb);
        addStaticRect(x, y + h - thickness, w, thickness, argb);
        float innerH = h - 2f * thickness;
        addStaticRect(x, y + thickness, thickness, innerH, argb);
        addStaticRect(x + w - thickness, y + thickness, thickness, innerH, argb);
    }

    private void addStaticPanel(
            float x, float y, float w, float h,
            int bgArgb, int borderArgb, int topAccentArgb, float accentHeight
    ) {
        if (w <= 0f || h <= 0f) {
            return;
        }
        addStaticRect(x, y, w, h, bgArgb);
        addStaticOutline(x, y, w, h, 1f, borderArgb);
        if (accentHeight > 0f && (topAccentArgb >>> 24) != 0) {
            addStaticRect(x, y, w, Math.min(accentHeight, h), topAccentArgb);
        }
    }

    private void addStaticDashedHLine(
            float x, float y, float width,
            float dashLen, float gapLen, float thickness, int argb
    ) {
        if (width <= 0f || thickness <= 0f || dashLen <= 0f || (argb >>> 24) == 0) {
            return;
        }
        if (gapLen <= 0f) {
            addStaticRect(x, y, width, thickness, argb);
            return;
        }
        float curX = x;
        float endX = x + width;
        float step = dashLen + gapLen;
        while (curX < endX) {
            float segW = Math.min(dashLen, endX - curX);
            addStaticRect(curX, y, segW, thickness, argb);
            curX += step;
        }
    }

    private void addStaticColorDot(float cx, float cy, float radius, int argb) {
        if (radius <= 0f || (argb >>> 24) == 0) {
            return;
        }
        float size = radius * 2f;
        addStaticRect(cx - radius, cy - radius, size, size, argb);
    }

    private void addStaticProgressBar(
            float x, float y, float w, float h,
            float fraction, int trackArgb, int fillArgb
    ) {
        if (w <= 0f || h <= 0f) {
            return;
        }
        addStaticRect(x, y, w, h, trackArgb);
        float f = (!Float.isFinite(fraction) || fraction <= 0f) ? 0f : Math.min(fraction, 1f);
        if (f > 0f) {
            addStaticRect(x, y, w * f, h, fillArgb);
        }
    }

    private void addStaticStackedBar(
            float x, float y, float w, float h,
            float[] values, int[] colors, int count,
            float totalScale, int trackArgb
    ) {
        if (w <= 0f || h <= 0f) {
            return;
        }
        addStaticRect(x, y, w, h, trackArgb);
        if (values == null || colors == null || count <= 0 || !(totalScale > 0f)) {
            return;
        }
        int n = Math.min(count, Math.min(values.length, colors.length));
        float curX = x;
        float maxX = x + w;
        float invScale = w / totalScale;
        for (int i = 0; i < n && curX < maxX; i++) {
            float v = values[i];
            if (!(v > 0f) || !Float.isFinite(v)) {
                continue;
            }
            float segW = Math.min(v * invScale, maxX - curX);
            if (segW > 0f) {
                addStaticRect(curX, y, segW, h, colors[i]);
                curX += segW;
            }
        }
    }

    private void addStaticHistogram(
            int[] buckets, int totalSamples, int[] colors,
            float x, float y, float w, float h, int trackArgb
    ) {
        if (buckets == null || colors == null || w <= 0f || h <= 0f) {
            return;
        }
        int n = Math.min(buckets.length, colors.length);
        if (n <= 0) {
            return;
        }
        float gap = (n > 1) ? (w >= n * 4f ? 2f : 1f) : 0f;
        float barW = (w - gap * (n - 1)) / (float) n;
        if (barW <= 0f) {
            return;
        }
        float invTotal = (totalSamples > 0) ? (1.0f / (float) totalSamples) : 0f;
        for (int i = 0; i < n; i++) {
            float bx = x + i * (barW + gap);
            addStaticRect(bx, y, barW, h, trackArgb);
            int count = buckets[i];
            if (totalSamples > 0 && count > 0) {
                float frac = Math.min(1f, Math.max(0f, count * invTotal));
                float barH = Math.min(h, Math.max(1f, frac * h));
                addStaticRect(bx, y + h - barH, barW, barH, colors[i]);
            }
        }
    }
}
