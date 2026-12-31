package net.vulkanmod.render.profiling.hud;

import java.util.Arrays;

/**
 * Zero-allocation ring buffer of recent frame CPU/GPU timing telemetry,
 * percentile statistics, bottleneck classification, and hysteresis Y-axis scaling.
 */
public final class FrameMetricsRing {

    public static final int CAPACITY = 240;
    public static final int PERCENTILE_CAPACITY = 1000;
    public static final int GPU_GROUP_COUNT = 8;
    public static final int HISTOGRAM_BUCKET_COUNT = 5;

    private static final float[] Y_AXIS_STEPS = {16.7f, 25.0f, 33.3f, 50.0f, 100.0f};
    private static final int STEP_DOWN_REQUIRED_SAMPLES = 120;

    public enum GpuPassGroup {
        SHADOW("Shadow", 0xFFE5C07B),
        GEOMETRY("Geometry", 0xFF61AFEF),
        WORLD_RT_AS("World/AS", 0xFF56B6C2),
        DIRECT_ATMO("Direct/Atmo", 0xFFE06C75),
        GI_SVGF("GI/SVGF", 0xFFC678DD),
        RT_SPECULAR("RT Spec", 0xFFD19A66),
        VOL_RAIN("Vol/Rain", 0xFF98C379),
        UPSCALE_POST("Up/Post", 0xFFABB2BF);

        public static final GpuPassGroup[] VALUES = values();

        public final String label;
        public final int argbColor;

        GpuPassGroup(String label, int argbColor) {
            this.label = label;
            this.argbColor = argbColor;
        }
    }

    public enum Bottleneck {
        BALANCED,
        GPU_BOUND,
        CPU_BOUND,
        VSYNC_CAP
    }

    public static final class SummaryStats {
        public float avgFrameMs;
        public float avgFps;
        public float onePercentLowFps;
        public float pointOnePercentLowFps;
        public float medianFrameMs;
        public float p99FrameMs;
        public float maxFrameMs;
        public float jitterSigmaMs;
        public float avgGpuMs;
        public float avgCpuActiveMs;
        public float avgFenceWaitMs;
        public float avgPacingMs;
        public float avgAcquireMs;
        public float lastVramUsedMb;
        public float yAxisMaxMs = Y_AXIS_STEPS[0];
        public int sampleCount;
        public int gpuSampleCount;
        public Bottleneck bottleneck = Bottleneck.BALANCED;
        public final int[] histogramBuckets = new int[HISTOGRAM_BUCKET_COUNT];
        public final float[] avgGpuGroupMs = new float[GPU_GROUP_COUNT];

        public void reset() {
            this.avgFrameMs = 0.0f;
            this.avgFps = 0.0f;
            this.onePercentLowFps = 0.0f;
            this.pointOnePercentLowFps = 0.0f;
            this.medianFrameMs = 0.0f;
            this.p99FrameMs = 0.0f;
            this.maxFrameMs = 0.0f;
            this.jitterSigmaMs = 0.0f;
            this.avgGpuMs = 0.0f;
            this.avgCpuActiveMs = 0.0f;
            this.avgFenceWaitMs = 0.0f;
            this.avgPacingMs = 0.0f;
            this.avgAcquireMs = 0.0f;
            this.lastVramUsedMb = 0.0f;
            this.yAxisMaxMs = Y_AXIS_STEPS[0];
            this.sampleCount = 0;
            this.gpuSampleCount = 0;
            this.bottleneck = Bottleneck.BALANCED;
            Arrays.fill(this.histogramBuckets, 0);
            Arrays.fill(this.avgGpuGroupMs, 0.0f);
        }
    }

    private static final FrameMetricsRing INSTANCE = new FrameMetricsRing();

    public static FrameMetricsRing getInstance() {
        return INSTANCE;
    }

    private final float[] frameTimeMs = new float[CAPACITY];
    private final float[] cpuActiveMs = new float[CAPACITY];
    private final float[] fenceWaitMs = new float[CAPACITY];
    private final float[] pacingMs = new float[CAPACITY];
    private final float[] acquireMs = new float[CAPACITY];
    private final float[] vramUsedMb = new float[CAPACITY];

    private final float[] gpuTotalMs = new float[CAPACITY];
    private final float[][] gpuGroupMs = new float[GPU_GROUP_COUNT][CAPACITY];

    private final float[] sortScratch = new float[CAPACITY];
    private final float[] percentileFrameTimeMs = new float[PERCENTILE_CAPACITY];
    private final float[] percentileSortScratch = new float[PERCENTILE_CAPACITY];

    private int cpuCursor = 0;
    private int cpuCount = 0;
    private int percentileCursor = 0;
    private int percentileCount = 0;
    private int gpuCursor = 0;
    private int gpuCount = 0;

    private int yScaleIndex = 0;
    private int belowPrevStepStreak = 0;
    private long totalCpuFramesRecorded = 0L;
    private long lastScaleUpdateCpuFrames = 0L;

    public FrameMetricsRing() {
    }

    public void recordCpuFrame(float frameMs, float cpuActiveMs, float fenceWaitMs, float acquireMs, float vramMb) {
        recordCpuFrame(frameMs, cpuActiveMs, fenceWaitMs, 0.0f, acquireMs, vramMb);
    }

    public void recordCpuFrame(
            float frameMs,
            float cpuActiveMs,
            float fenceWaitMs,
            float pacingMs,
            float acquireMs,
            float vramMb
    ) {
        int idx = this.cpuCursor;
        float sanitizedFrameMs = sanitizePositive(frameMs);
        this.frameTimeMs[idx] = sanitizedFrameMs;
        this.cpuActiveMs[idx] = sanitizePositive(cpuActiveMs);
        this.fenceWaitMs[idx] = sanitizePositive(fenceWaitMs);
        this.pacingMs[idx] = sanitizePositive(pacingMs);
        this.acquireMs[idx] = sanitizePositive(acquireMs);
        this.vramUsedMb[idx] = sanitizePositive(vramMb);
        this.cpuCursor = (idx + 1) % CAPACITY;
        if (this.cpuCount < CAPACITY) {
            this.cpuCount++;
        }

        int pIdx = this.percentileCursor;
        this.percentileFrameTimeMs[pIdx] = sanitizedFrameMs;
        this.percentileCursor = (pIdx + 1) % PERCENTILE_CAPACITY;
        if (this.percentileCount < PERCENTILE_CAPACITY) {
            this.percentileCount++;
        }

        this.totalCpuFramesRecorded++;
    }

    public void recordGpuFrame(float gpuTotalMs, float[] groupMs8) {
        int idx = this.gpuCursor;
        this.gpuTotalMs[idx] = sanitizePositive(gpuTotalMs);
        for (int g = 0; g < GPU_GROUP_COUNT; g++) {
            float v = (groupMs8 != null && g < groupMs8.length) ? sanitizePositive(groupMs8[g]) : 0.0f;
            this.gpuGroupMs[g][idx] = v;
        }
        this.gpuCursor = (idx + 1) % CAPACITY;
        if (this.gpuCount < CAPACITY) {
            this.gpuCount++;
        }
    }

    public void recordAlignedFrame(
            float frameMs,
            float gpuTotalMs,
            float[] groupMs8,
            float cpuActiveMs,
            float fenceWaitMs,
            float acquireMs,
            float vramMb
    ) {
        recordCpuFrame(frameMs, cpuActiveMs, fenceWaitMs, acquireMs, vramMb);
        recordGpuFrame(gpuTotalMs, groupMs8);
    }

    public int getCpuCount() {
        return this.cpuCount;
    }

    public int getPercentileCount() {
        return this.percentileCount;
    }

    public int getGpuCount() {
        return this.gpuCount;
    }

    public int getCount() {
        return this.cpuCount;
    }

    public float[] getFrameTimeRing() {
        return this.frameTimeMs;
    }

    public float[] getCpuActiveRing() {
        return this.cpuActiveMs;
    }

    public float[] getGpuTotalRing() {
        return this.gpuTotalMs;
    }

    public int getCpuCursor() {
        return this.cpuCursor;
    }

    public int getGpuCursor() {
        return this.gpuCursor;
    }

    public float getFrameTimeMs(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.frameTimeMs[slot] : 0.0f;
    }

    public float getCpuActiveMs(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.cpuActiveMs[slot] : 0.0f;
    }

    public float getFenceWaitMs(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.fenceWaitMs[slot] : 0.0f;
    }

    public float getPacingMs(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.pacingMs[slot] : 0.0f;
    }

    public float getAcquireMs(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.acquireMs[slot] : 0.0f;
    }

    public float getVramUsedMb(int chronologicalIdx) {
        int slot = mapIndex(this.cpuCursor, this.cpuCount, chronologicalIdx);
        return slot >= 0 ? this.vramUsedMb[slot] : 0.0f;
    }

    public float getGpuTotalMs(int chronologicalIdx) {
        int slot = mapIndex(this.gpuCursor, this.gpuCount, chronologicalIdx);
        return slot >= 0 ? this.gpuTotalMs[slot] : 0.0f;
    }

    public float getGpuGroupMs(int groupIdx, int chronologicalIdx) {
        if (groupIdx < 0 || groupIdx >= GPU_GROUP_COUNT) {
            return 0.0f;
        }
        int slot = mapIndex(this.gpuCursor, this.gpuCount, chronologicalIdx);
        return slot >= 0 ? this.gpuGroupMs[groupIdx][slot] : 0.0f;
    }

    public float getGpuGroupMs(GpuPassGroup group, int chronologicalIdx) {
        return group != null ? getGpuGroupMs(group.ordinal(), chronologicalIdx) : 0.0f;
    }

    public float getLastFrameTimeMs() {
        return this.cpuCount > 0 ? this.frameTimeMs[(this.cpuCursor + CAPACITY - 1) % CAPACITY] : 0.0f;
    }

    public float getLastGpuTotalMs() {
        return this.gpuCount > 0 ? this.gpuTotalMs[(this.gpuCursor + CAPACITY - 1) % CAPACITY] : 0.0f;
    }

    public float getLastVramUsedMb() {
        return this.cpuCount > 0 ? this.vramUsedMb[(this.cpuCursor + CAPACITY - 1) % CAPACITY] : 0.0f;
    }

    public float getCurrentYAxisScale() {
        return Y_AXIS_STEPS[this.yScaleIndex];
    }

    public float updateYAxisScale(float p99Ms) {
        return updateYAxisScale(p99Ms, 1);
    }

    public float updateYAxisScale(float p99Ms, int elapsedFrames) {
        float val = sanitizePositive(p99Ms);
        int step = Math.max(1, elapsedFrames);
        if (this.yScaleIndex < Y_AXIS_STEPS.length - 1 && val > Y_AXIS_STEPS[this.yScaleIndex] * 0.95f) {
            while (this.yScaleIndex < Y_AXIS_STEPS.length - 1 && val > Y_AXIS_STEPS[this.yScaleIndex] * 0.95f) {
                this.yScaleIndex++;
            }
            this.belowPrevStepStreak = 0;
        } else if (this.yScaleIndex > 0 && val < Y_AXIS_STEPS[this.yScaleIndex - 1] * 0.70f) {
            this.belowPrevStepStreak += step;
            if (this.belowPrevStepStreak >= STEP_DOWN_REQUIRED_SAMPLES) {
                this.yScaleIndex--;
                this.belowPrevStepStreak = 0;
            }
        } else {
            this.belowPrevStepStreak = 0;
        }
        return Y_AXIS_STEPS[this.yScaleIndex];
    }

    public void computeStats(SummaryStats out, boolean vsyncEnabled, int fpsCap) {
        if (out == null) {
            return;
        }
        out.reset();
        out.sampleCount = this.cpuCount;
        out.gpuSampleCount = this.gpuCount;

        if (this.cpuCount > 0) {
            int n = this.cpuCount;
            double sumFrame = 0.0;
            double sumCpuActive = 0.0;
            double sumFenceWait = 0.0;
            double sumPacing = 0.0;
            double sumAcquire = 0.0;

            for (int i = 0; i < n; i++) {
                int slot = mapIndex(this.cpuCursor, n, i);
                float ft = this.frameTimeMs[slot];
                this.sortScratch[i] = ft;
                sumFrame += ft;
                sumCpuActive += this.cpuActiveMs[slot];
                sumFenceWait += this.fenceWaitMs[slot];
                sumPacing += this.pacingMs[slot];
                sumAcquire += this.acquireMs[slot];

                if (ft < 8.0f) {
                    out.histogramBuckets[0]++;
                } else if (ft < 14.3f) {
                    out.histogramBuckets[1]++;
                } else if (ft < 16.7f) {
                    out.histogramBuckets[2]++;
                } else if (ft < 25.0f) {
                    out.histogramBuckets[3]++;
                } else {
                    out.histogramBuckets[4]++;
                }
            }

            Arrays.sort(this.sortScratch, 0, n);

            float avgFrame = (float) (sumFrame / n);
            out.avgFrameMs = avgFrame;
            out.avgFps = (avgFrame > 0.001f) ? (1000.0f / avgFrame) : 0.0f;

            if ((n & 1) == 1) {
                out.medianFrameMs = this.sortScratch[n >>> 1];
            } else {
                out.medianFrameMs = 0.5f * (this.sortScratch[(n >>> 1) - 1] + this.sortScratch[n >>> 1]);
            }

            int graphP99Idx = Math.min(n - 1, Math.max(0, (int) Math.ceil(n * 0.99) - 1));
            float graphP99Ms = this.sortScratch[graphP99Idx];
            out.maxFrameMs = this.sortScratch[n - 1];

            int pn = this.percentileCount;
            if (pn > 0) {
                System.arraycopy(this.percentileFrameTimeMs, 0, this.percentileSortScratch, 0, pn);
                Arrays.sort(this.percentileSortScratch, 0, pn);

                int p99Idx = Math.min(pn - 1, Math.max(0, (int) Math.ceil(pn * 0.99) - 1));
                out.p99FrameMs = this.percentileSortScratch[p99Idx];

                int p999Idx = Math.min(pn - 1, Math.max(0, (int) Math.ceil(pn * 0.999) - 1));
                float p999Ms = this.percentileSortScratch[p999Idx];

                out.onePercentLowFps = (out.p99FrameMs > 0.001f) ? (1000.0f / out.p99FrameMs) : 0.0f;
                out.pointOnePercentLowFps = (p999Ms > 0.001f) ? (1000.0f / p999Ms) : 0.0f;
            }

            double sumSqDiff = 0.0;
            for (int i = 0; i < n; i++) {
                double diff = this.sortScratch[i] - avgFrame;
                sumSqDiff += diff * diff;
            }
            out.jitterSigmaMs = (float) Math.sqrt(sumSqDiff / n);

            out.avgCpuActiveMs = (float) (sumCpuActive / n);
            out.avgFenceWaitMs = (float) (sumFenceWait / n);
            out.avgPacingMs = (float) (sumPacing / n);
            out.avgAcquireMs = (float) (sumAcquire / n);
            out.lastVramUsedMb = getLastVramUsedMb();
            long deltaFrames = this.totalCpuFramesRecorded - this.lastScaleUpdateCpuFrames;
            this.lastScaleUpdateCpuFrames = this.totalCpuFramesRecorded;
            int elapsedFrames = (int) Math.min(CAPACITY, Math.max(1L, deltaFrames));
            out.yAxisMaxMs = updateYAxisScale(graphP99Ms, elapsedFrames);
        } else {
            out.yAxisMaxMs = getCurrentYAxisScale();
        }

        if (this.gpuCount > 0) {
            int gn = this.gpuCount;
            double sumGpu = 0.0;
            for (int i = 0; i < gn; i++) {
                int slot = mapIndex(this.gpuCursor, gn, i);
                sumGpu += this.gpuTotalMs[slot];
            }
            out.avgGpuMs = (float) (sumGpu / gn);

            for (int g = 0; g < GPU_GROUP_COUNT; g++) {
                double sumGroup = 0.0;
                float[] series = this.gpuGroupMs[g];
                for (int i = 0; i < gn; i++) {
                    int slot = mapIndex(this.gpuCursor, gn, i);
                    sumGroup += series[slot];
                }
                out.avgGpuGroupMs[g] = (float) (sumGroup / gn);
            }
        }

        out.bottleneck = classifyBottleneck(out, vsyncEnabled, fpsCap);
    }

    public void clear() {
        this.cpuCursor = 0;
        this.cpuCount = 0;
        this.percentileCursor = 0;
        this.percentileCount = 0;
        this.gpuCursor = 0;
        this.gpuCount = 0;
        this.yScaleIndex = 0;
        this.belowPrevStepStreak = 0;
        this.totalCpuFramesRecorded = 0L;
        this.lastScaleUpdateCpuFrames = 0L;
        Arrays.fill(this.frameTimeMs, 0.0f);
        Arrays.fill(this.percentileFrameTimeMs, 0.0f);
        Arrays.fill(this.cpuActiveMs, 0.0f);
        Arrays.fill(this.fenceWaitMs, 0.0f);
        Arrays.fill(this.pacingMs, 0.0f);
        Arrays.fill(this.acquireMs, 0.0f);
        Arrays.fill(this.vramUsedMb, 0.0f);
        Arrays.fill(this.gpuTotalMs, 0.0f);
        for (int g = 0; g < GPU_GROUP_COUNT; g++) {
            Arrays.fill(this.gpuGroupMs[g], 0.0f);
        }
    }

    private static Bottleneck classifyBottleneck(SummaryStats stats, boolean vsyncEnabled, int fpsCap) {
        if (stats.sampleCount == 0 || stats.avgFrameMs <= 0.001f) {
            return Bottleneck.BALANCED;
        }
        float frameMs = stats.avgFrameMs;
        float gpuMs = stats.avgGpuMs;
        float cpuMs = stats.avgCpuActiveMs;
        float gpuWaitMs = stats.avgFenceWaitMs + stats.avgPacingMs;
        float acqMs = stats.avgAcquireMs;

        boolean hasFiniteFpsCap = fpsCap > 0 && fpsCap < 260;
        if (vsyncEnabled && acqMs > frameMs * 0.20f && gpuMs < frameMs * 0.85f && cpuMs < frameMs * 0.85f) {
            return Bottleneck.VSYNC_CAP;
        }
        if (hasFiniteFpsCap
                && Math.abs(stats.avgFps - fpsCap) <= Math.max(2.0f, fpsCap * 0.05f)
                && gpuMs < frameMs * 0.80f
                && cpuMs < frameMs * 0.80f) {
            return Bottleneck.VSYNC_CAP;
        }

        if (stats.gpuSampleCount > 0) {
            if (gpuMs >= frameMs * 0.82f || (gpuMs > cpuMs * 1.15f && gpuWaitMs > frameMs * 0.12f)) {
                return Bottleneck.GPU_BOUND;
            }
            if (cpuMs >= frameMs * 0.82f || (cpuMs > gpuMs * 1.15f && gpuWaitMs < frameMs * 0.08f)) {
                return Bottleneck.CPU_BOUND;
            }
            return Bottleneck.BALANCED;
        }

        if (cpuMs >= frameMs * 0.85f) {
            return Bottleneck.CPU_BOUND;
        }
        if (gpuWaitMs >= frameMs * 0.25f) {
            return Bottleneck.GPU_BOUND;
        }
        return Bottleneck.BALANCED;
    }

    private static int mapIndex(int cursor, int count, int chronologicalIdx) {
        if (chronologicalIdx < 0 || chronologicalIdx >= count) {
            return -1;
        }
        int start = (count == CAPACITY) ? cursor : 0;
        return (start + chronologicalIdx) % CAPACITY;
    }

    private static float sanitizePositive(float value) {
        return (Float.isFinite(value) && value >= 0.0f) ? value : 0.0f;
    }
}
