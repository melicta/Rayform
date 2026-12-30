package net.vulkanmod.render.profiling.hud;

import net.vulkanmod.vulkan.memory.MemoryManager;

import java.util.Arrays;

/**
 * Zero-allocation per-frame CPU phase timing accumulator and EMA smoother.
 * Feeds wall frame time, active CPU time, fence wait, pacing sleep, acquire wait, and VRAM usage
 * into {@link FrameMetricsRing} when {@link PerfHudConfig#isCollecting()} is enabled.
 */
public final class CpuFrameTimings {

    public enum CpuSpan {
        FENCE_WAIT("Fence Wait", false),
        PACING("Pacing", false),
        ACQUIRE("Acquire", false),
        UPLOADS("Uploads", true),
        TICK_AND_CULL("Tick/Cull", true),
        HYBRID_PREP("Hybrid Prep", true),
        GBUFFER_RECORD("GBuffer Rec", true),
        TLAS_AND_PARAMS("TLAS/Params", true),
        COMPUTE_RECORD("Compute Rec", true),
        POST_HAND_HUD("Post/HUD", true),
        SUBMIT_PRESENT("Submit/Pres", true);

        public static final CpuSpan[] VALUES = values();

        public final String label;
        public final boolean activeCpu;

        CpuSpan(String label, boolean activeCpu) {
            this.label = label;
            this.activeCpu = activeCpu;
        }
    }

    public static final int SPAN_COUNT = CpuSpan.VALUES.length;
    private static final float EMA_ALPHA = 0.15f;
    private static final int VRAM_POLL_INTERVAL = 15;

    public static final CpuFrameTimings INSTANCE = new CpuFrameTimings();

    private final long[] currentAccumNs = new long[SPAN_COUNT];
    private final long[] activeStartNs = new long[SPAN_COUNT];
    private final float[] lastMs = new float[SPAN_COUNT];
    private final float[] emaMs = new float[SPAN_COUNT];
    private boolean hasEmaSample = false;

    private long prevFrameStartNs = 0L;
    private float lastWallFrameMs = 0.0f;
    private float lastCpuActiveMs = 0.0f;
    private float lastPacingSleepMs = 0.0f;

    private final MemoryManager.VramStats vramStatsScratch = new MemoryManager.VramStats();
    private int vramPollCounter = 0;
    private float cachedVramUsedMb = 0.0f;

    public static CpuFrameTimings getInstance() {
        return INSTANCE;
    }

    public static void beginFrame() {
        INSTANCE.beginFrameWall();
    }

    public static void begin(CpuSpan span) {
        INSTANCE.beginSpan(span);
    }

    public static void end(CpuSpan span) {
        INSTANCE.endSpan(span);
    }

    public void beginFrameWall() {
        if (!PerfHudConfig.isCollecting()) {
            if (this.prevFrameStartNs != 0L || this.hasEmaSample) {
                clear();
            }
            return;
        }

        long nowNs = System.nanoTime();
        if (this.prevFrameStartNs != 0L) {
            float wallMs = (float) ((nowNs - this.prevFrameStartNs) * 1e-6);
            float cpuActive = 0.0f;
            for (int i = 0; i < SPAN_COUNT; i++) {
                float ms = (float) (this.currentAccumNs[i] * 1e-6);
                this.lastMs[i] = ms;
                this.emaMs[i] = this.hasEmaSample
                        ? (this.emaMs[i] + EMA_ALPHA * (ms - this.emaMs[i]))
                        : ms;
                if (CpuSpan.VALUES[i].activeCpu) {
                    cpuActive += ms;
                }
            }
            this.hasEmaSample = true;

            if (this.vramPollCounter <= 0) {
                this.vramPollCounter = VRAM_POLL_INTERVAL;
                MemoryManager memMgr = MemoryManager.getInstance();
                if (memMgr != null) {
                    memMgr.readVramStats(this.vramStatsScratch);
                    this.cachedVramUsedMb = this.vramStatsScratch.usageMB;
                }
            } else {
                this.vramPollCounter--;
            }

            if (Float.isFinite(wallMs) && wallMs > 0.05f && wallMs < 5000.0f) {
                this.lastWallFrameMs = wallMs;
                this.lastCpuActiveMs = cpuActive;
                FrameMetricsRing.getInstance().recordCpuFrame(
                        wallMs,
                        cpuActive,
                        this.lastMs[CpuSpan.FENCE_WAIT.ordinal()],
                        this.lastMs[CpuSpan.PACING.ordinal()],
                        this.lastMs[CpuSpan.ACQUIRE.ordinal()],
                        this.cachedVramUsedMb
                );
            }
        }

        this.prevFrameStartNs = nowNs;
        Arrays.fill(this.currentAccumNs, 0L);
        Arrays.fill(this.activeStartNs, 0L);
    }

    public void beginSpan(CpuSpan span) {
        if (!PerfHudConfig.isCollecting() || span == null) {
            return;
        }
        this.activeStartNs[span.ordinal()] = System.nanoTime();
    }

    public void endSpan(CpuSpan span) {
        if (!PerfHudConfig.isCollecting() || span == null) {
            return;
        }
        int idx = span.ordinal();
        long start = this.activeStartNs[idx];
        if (start != 0L) {
            long delta = System.nanoTime() - start;
            if (delta > 0L) {
                this.currentAccumNs[idx] += delta;
            }
            this.activeStartNs[idx] = 0L;
        }
    }

    public void addSpanNs(CpuSpan span, long deltaNs) {
        if (!PerfHudConfig.isCollecting() || span == null || deltaNs <= 0L) {
            return;
        }
        this.currentAccumNs[span.ordinal()] += deltaNs;
    }

    public float getLastMs(CpuSpan span) {
        return span != null ? this.lastMs[span.ordinal()] : 0.0f;
    }

    public float getSmoothedMs(CpuSpan span) {
        return span != null ? this.emaMs[span.ordinal()] : 0.0f;
    }

    public float getLastWallFrameMs() {
        return this.lastWallFrameMs;
    }

    public float getLastCpuActiveMs() {
        return this.lastCpuActiveMs;
    }

    public float getLastPacingSleepMs() {
        return this.lastPacingSleepMs;
    }

    public void setLastPacingSleepMs(float ms) {
        this.lastPacingSleepMs = ms;
    }

    /**
     * Records low-latency pacing sleep into both {@link #lastPacingSleepMs} and the dedicated
     * non-active {@link CpuSpan#PACING} wait bucket so the Perf HUD separates intentional
     * Reflex JIT pacing sleep from true {@code vkWaitForFences} stalls while keeping
     * {@code Act + Wait} reconciled with wall-clock {@code Avg Frm}.
     */
    public void recordPacingSleepNs(long sleepNs) {
        if (sleepNs <= 0L) {
            this.lastPacingSleepMs = 0.0f;
            return;
        }
        this.lastPacingSleepMs = (float) (sleepNs * 1e-6);
        addSpanNs(CpuSpan.PACING, sleepNs);
    }

    public void clear() {
        Arrays.fill(this.currentAccumNs, 0L);
        Arrays.fill(this.activeStartNs, 0L);
        Arrays.fill(this.lastMs, 0.0f);
        Arrays.fill(this.emaMs, 0.0f);
        this.hasEmaSample = false;
        this.prevFrameStartNs = 0L;
        this.lastWallFrameMs = 0.0f;
        this.lastCpuActiveMs = 0.0f;
        this.lastPacingSleepMs = 0.0f;
        this.vramPollCounter = 0;
        this.cachedVramUsedMb = 0.0f;
    }
}
