package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.InactivityFpsLimit;
import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.boss.enderdragon.EndCrystal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.AbstractFurnaceBlock;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.CampfireBlock;
import net.minecraft.world.level.block.DirectionalBlock;
import net.minecraft.world.level.block.LanternBlock;
import net.minecraft.world.level.block.LeavesBlock;
import net.minecraft.world.level.block.LiquidBlock;
import net.minecraft.world.level.block.MultifaceBlock;
import net.minecraft.world.level.block.NetherPortalBlock;
import net.minecraft.world.level.block.RedstoneLampBlock;
import net.minecraft.world.level.block.RedstoneTorchBlock;
import net.minecraft.world.level.block.SlabBlock;
import net.minecraft.world.level.block.SnowLayerBlock;
import net.minecraft.world.level.block.StairBlock;
import net.minecraft.world.level.block.VineBlock;
import net.minecraft.world.level.block.WallTorchBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.SlabType;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.level.levelgen.Heightmap;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.ChunkArea;
import net.vulkanmod.render.chunk.ChunkAreaManager;
import net.vulkanmod.render.chunk.ChunkStatusMap;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.profiling.hud.CpuFrameTimings;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.memory.MemoryManager;
import org.joml.Vector3d;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Opt-in benchmark scene setup helper activated only when {@code -Dvulkanmod.hybrid.benchScene=...}
 * is specified. Configures deterministic camera/lighting/world geometry for 3440x1440 profiling.
 */
public final class HybridBenchmarkHelper {

    private static final int DEFAULT_WARMUP_FRAMES = 90;
    private static final int MAX_STEADY_SAMPLES = 4096;
    private static final int BENCH_WARMUP_FRAMES = Math.max(
            10,
            Integer.getInteger("vulkanmod.hybrid.benchWarmupFrames", DEFAULT_WARMUP_FRAMES)
    );
    private static final int BENCH_SAMPLE_FRAMES_DEFAULT = 180;
    private static final boolean HAS_CUSTOM_SAMPLE_FRAMES =
            System.getProperty("vulkanmod.hybrid.benchSampleFrames") != null;
    private static final int BENCH_SAMPLE_FRAMES = Math.clamp(
            Integer.getInteger("vulkanmod.hybrid.benchSampleFrames", BENCH_SAMPLE_FRAMES_DEFAULT),
            30,
            MAX_STEADY_SAMPLES
    );
    private static final int STRESS_STREAM_WARMUP_FRAMES = 30;
    private static final int STRESS_STREAM_SAMPLE_FRAMES = 360;
    private static final int STRESS_PAN_SAMPLE_FRAMES = 240;
    private static final double BENCH_MIN_WAIT_SEC = parseDoubleProperty(
            "vulkanmod.hybrid.benchMinWaitSec", 2.5, 0.0, 60.0
    );
    private static final double BENCH_MAX_WAIT_SEC = Math.max(
            BENCH_MIN_WAIT_SEC,
            parseDoubleProperty("vulkanmod.hybrid.benchMaxWaitSec", 12.0, 1.0, 120.0)
    );
    private static final int CHUNK_STABLE_FRAMES_REQUIRED = 15;
    private static final int BENCH_RENDER_DISTANCE = Integer.getInteger("vulkanmod.hybrid.benchRenderDistance", -1);
    private static final boolean BENCH_ORBIT = Boolean.getBoolean("vulkanmod.hybrid.benchOrbit");
    private static final String BENCH_SUMMARY_JSON = System.getProperty("vulkanmod.hybrid.benchSummaryJson", "").trim();
    private static final int VRAM_POLL_INTERVAL = 30;
    private static final Pattern PASS_REPORT_PATTERN = Pattern.compile("\\b([A-Z0-9_]+)=([0-9]+(?:\\.[0-9]+)?)ms\\b");

    private static final AtomicBoolean sceneScheduled = new AtomicBoolean(false);
    private static final AtomicBoolean crossDimTeleportIssued = new AtomicBoolean(false);
    private static final AtomicBoolean deathKillIssued = new AtomicBoolean(false);
    private static final AtomicBoolean deathRespawnIssued = new AtomicBoolean(false);
    private static final AtomicBoolean dynamicLampOnIssued = new AtomicBoolean(false);
    private static final AtomicBoolean dynamicLampOffIssued = new AtomicBoolean(false);
    private static volatile boolean sceneBuilt = false;
    private static volatile boolean crossDimActive = false;
    private static volatile boolean farTeleportPending = false;
    private static int deathRespawnTick = 0;
    private static boolean terrainReady = false;
    private static long terrainWaitStartNs = 0L;
    private static int lastVisibleSections = -1;
    private static int lastNonEmptyVisibleSections = -1;
    private static int stableVisibleFrames = 0;
    private static int sceneReadyWorldFrame = -1;
    private static boolean statsReset = false;
    private static boolean summaryLogged = false;
    private static boolean autoQuitIssued = false;
    private static final double[] steadyWallMs = new double[MAX_STEADY_SAMPLES];
    private static final int[] steadyWorldFrame = new int[MAX_STEADY_SAMPLES];
    private static final double[] steadyGpuMs = new double[MAX_STEADY_SAMPLES];
    private static final double[] steadyRtAsMs = new double[MAX_STEADY_SAMPLES];
    private static final double[] steadyTlasMs = new double[MAX_STEADY_SAMPLES];
    private static int steadySampleCount = 0;
    private static long lastSteadyFrameNs = 0L;
    private static long lastSteadyWallCompletedFrame = -1L;
    private static long lastStressMoveNs = 0L;
    private static double stressDistTraveled = 0.0;
    private static float stressPanYawAccum = 0.0f;
    private static int stressServerSyncCounter = 0;
    private static boolean stressShot1Queued = false;
    private static boolean stressShot2Queued = false;
    private static volatile String pendingMidFlightScreenshotPath = null;
    private static final MemoryManager.VramStats vramScratch = new MemoryManager.VramStats();
    private static int peakVramUsedMb = 0;
    private static int lastVramPollSample = -VRAM_POLL_INTERVAL;
    private static boolean optionsSaved = false;
    private static boolean savedPauseOnLostFocus = false;
    private static boolean savedVsync = false;
    private static int savedFramerateLimit = 120;
    private static InactivityFpsLimit savedInactivityFpsLimit = InactivityFpsLimit.AFK;
    private static boolean renderDistanceSaved = false;
    private static int savedRenderDistance = 12;
    private static volatile boolean autoLoadInProgress = false;
    private static volatile double targetX = 0.5;
    private static volatile double targetY = 80.0;
    private static volatile double targetZ = 0.5;
    private static volatile float targetYaw = 0.0f;
    private static volatile float targetPitch = 5.0f;
    private static volatile long lockedDayTime = 3500L;
    private static volatile float activeSceneRain = -1.0f;
    private static volatile float activeSceneThunder = -1.0f;
    private static volatile int activeSceneMoonPhase = -1;
    private static volatile float activeSceneCloudCoverage = -1.0f;
    private static volatile float activeSceneCloudType = -1.0f;
    private static volatile float activeSceneWindSpeed = -1.0f;

    private HybridBenchmarkHelper() {
    }

    public static void setAutoLoadInProgress(boolean active) {
        autoLoadInProgress = active;
    }

    public static boolean isAutoLoadInProgress() {
        return autoLoadInProgress;
    }

    private static boolean isNetherScene(String scene) {
        return "nether".equals(scene) || "gp_nether_wastes".equals(scene);
    }

    private static boolean isEndScene(String scene) {
        return "end".equals(scene) || "gp_end_island".equals(scene);
    }

    private static boolean isCrossDimScene(String scene) {
        return isNetherScene(scene) || isEndScene(scene);
    }

    private static double parseDoubleProperty(String key, double fallback, double minVal, double maxVal) {
        String raw = System.getProperty(key);
        if (raw == null || raw.isBlank()) {
            return fallback;
        }
        try {
            double val = Double.parseDouble(raw.trim());
            if (!Double.isFinite(val)) {
                return fallback;
            }
            return Math.max(minVal, Math.min(maxVal, val));
        } catch (NumberFormatException ignored) {
            return fallback;
        }
    }

    static int getVisibleSectionsSafe() {
        WorldRenderer wr = WorldRenderer.getInstance();
        if (wr == null || wr.getSectionGrid() == null) {
            return 0;
        }
        try {
            return wr.getVisibleSectionsCount();
        } catch (NullPointerException ignored) {
            return 0;
        }
    }

    static int getNonEmptyVisibleSectionsSafe() {
        WorldRenderer wr = WorldRenderer.getInstance();
        if (wr == null) {
            return 0;
        }
        ChunkAreaManager cam = wr.getChunkAreaManager();
        if (cam == null) {
            return 0;
        }
        int count = 0;
        for (int i = 0; i < cam.size; i++) {
            ChunkArea area = cam.getChunkArea(i);
            if (area != null) {
                count += area.sectionQueue.size();
            }
        }
        return count;
    }

    static boolean isTargetAreaReadySafe(Minecraft mc) {
        if (mc == null || mc.level == null || mc.player == null) {
            return false;
        }
        WorldRenderer wr = WorldRenderer.getInstance();
        if (wr == null || wr.getSectionGrid() == null) {
            return false;
        }
        double refX = mc.player.getX();
        double refY = mc.player.getY();
        double refZ = mc.player.getZ();

        // Ensure WorldRenderer.setupRenderer has actually rendered at the teleported player position
        // (prevents stale pre-teleport camera/section counts from satisfying Terrain ready).
        Vector3d camPos = WorldRenderer.getCameraPos();
        if (camPos == null || Math.hypot(camPos.x - refX, camPos.z - refZ) >= 2.0) {
            return false;
        }

        int bx = (int) Math.floor(refX);
        int bz = (int) Math.floor(refZ);
        int cx = bx >> 4;
        int cz = bz >> 4;
        ChunkStatusMap statusMap = ChunkStatusMap.INSTANCE;
        if (statusMap == null || !statusMap.chunkRenderReady(cx, cz)) {
            return false;
        }

        int minY = mc.level.getMinY();
        int maxY = mc.level.getMaxY() - 1;
        int by = Math.clamp((int) Math.floor(refY), minY, maxY);
        RenderSection targetSec = wr.getSectionGrid().getSectionAtBlockPos(bx, by, bz);
        if (targetSec == null) {
            return false;
        }
        return (targetSec.xOffset() >> 4) == cx
                && (targetSec.zOffset() >> 4) == cz
                && targetSec.isCompiled()
                && !targetSec.isDirty();
    }

    public static boolean isBenchSceneActive() {
        return !HybridConfig.BENCH_SCENE.isBlank() && !"death_respawn".equals(HybridConfig.BENCH_SCENE);
    }

    private static boolean isStressStreamScene(String scene) {
        return "stress_stream_flythrough".equals(scene);
    }

    private static boolean isStressPanScene(String scene) {
        return "stress_pan_360".equals(scene);
    }

    private static int effectiveSampleFrames(String scene) {
        if (HAS_CUSTOM_SAMPLE_FRAMES) {
            return BENCH_SAMPLE_FRAMES;
        }
        if (isStressStreamScene(scene)) {
            return STRESS_STREAM_SAMPLE_FRAMES;
        }
        if (isStressPanScene(scene)) {
            return STRESS_PAN_SAMPLE_FRAMES;
        }
        return BENCH_SAMPLE_FRAMES;
    }

    public static boolean isReadyForCapture() {
        if (!isBenchSceneActive()) {
            return true;
        }
        if (HybridTourRunner.isTourActive()) {
            return false;
        }
        return terrainReady && statsReset && steadySampleCount >= effectiveSampleFrames(HybridConfig.BENCH_SCENE);
    }

    public static String consumePendingMidFlightScreenshotPath() {
        if (HybridTourRunner.isTourActive()) {
            return HybridTourRunner.consumePendingScreenshotPath();
        }
        String p = pendingMidFlightScreenshotPath;
        if (p != null) {
            pendingMidFlightScreenshotPath = null;
        }
        return p;
    }

    public static void notifyMidFlightScreenshotTaken() {
        // Reset wall-time delta anchor so synchronous PNG disk I/O never creates a synthetic hitch sample.
        lastSteadyFrameNs = 0L;
        lastSteadyWallCompletedFrame = -1L;
        lastStressMoveNs = 0L;
        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        if (profiler != null) {
            profiler.resetWallAnchor();
        }
        HybridTourRunner.onScreenshotTriggered();
    }

    public static void notifyMidFlightScreenshotFinalized() {
        lastSteadyFrameNs = 0L;
        lastSteadyWallCompletedFrame = -1L;
        lastStressMoveNs = 0L;
        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        if (profiler != null) {
            profiler.resetWallAnchor();
        }
        HybridTourRunner.onScreenshotFinalized();
    }

    static String appendSuffixToPath(String basePath, String suffix) {
        if (basePath == null || basePath.isBlank()) {
            return null;
        }
        int dot = basePath.lastIndexOf('.');
        int slash = Math.max(basePath.lastIndexOf('/'), basePath.lastIndexOf('\\'));
        if (dot > 0 && dot > slash) {
            return basePath.substring(0, dot) + suffix + basePath.substring(dot);
        }
        return basePath + suffix;
    }

    private static int effectiveWarmupFrames() {
        if (isStressStreamScene(HybridConfig.BENCH_SCENE)) {
            return STRESS_STREAM_WARMUP_FRAMES;
        }
        int warmup = BENCH_WARMUP_FRAMES;
        if (HybridConfig.BENCH_SCENE.isBlank()
                && (!HybridConfig.AUTO_SCREENSHOT.isBlank() || HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0)) {
            int maxWarmup = Math.max(10, HybridConfig.AUTO_SCREENSHOT_FRAMES - 20);
            if (warmup > maxWarmup) {
                warmup = Math.max(10, HybridConfig.AUTO_SCREENSHOT_FRAMES / 2);
            }
        }
        return warmup;
    }

    public static float getActiveSceneRain() {
        return activeSceneRain;
    }

    public static float getActiveSceneThunder() {
        return activeSceneThunder;
    }

    public static int getActiveSceneMoonPhase() {
        return activeSceneMoonPhase;
    }

    public static float getActiveSceneCloudCoverage() {
        return activeSceneCloudCoverage;
    }

    public static float getActiveSceneCloudType() {
        return activeSceneCloudType;
    }

    public static float getActiveSceneWindSpeed() {
        return activeSceneWindSpeed;
    }

    static void setActiveTourEnvironment(
            float rain, float thunder, float cloudCoverage, float cloudType, float windSpeed, int moonPhase) {
        activeSceneRain = rain;
        activeSceneThunder = thunder;
        activeSceneCloudCoverage = cloudCoverage;
        activeSceneCloudType = cloudType;
        activeSceneWindSpeed = windSpeed;
        activeSceneMoonPhase = moonPhase;
    }

    static String getBenchSummaryJsonPath() {
        return BENCH_SUMMARY_JSON;
    }

    public static void reset() {
        boolean tourPreserved = HybridTourRunner.onLevelUnload();
        sceneScheduled.set(false);
        crossDimTeleportIssued.set(false);
        crossDimActive = false;
        deathKillIssued.set(false);
        deathRespawnIssued.set(false);
        dynamicLampOnIssued.set(false);
        dynamicLampOffIssued.set(false);
        deathRespawnTick = 0;
        sceneBuilt = false;
        farTeleportPending = false;
        terrainReady = false;
        terrainWaitStartNs = 0L;
        lastVisibleSections = -1;
        lastNonEmptyVisibleSections = -1;
        stableVisibleFrames = 0;
        sceneReadyWorldFrame = -1;
        statsReset = false;
        summaryLogged = false;
        autoQuitIssued = false;
        steadySampleCount = 0;
        lastSteadyFrameNs = 0L;
        lastSteadyWallCompletedFrame = -1L;
        lastStressMoveNs = 0L;
        stressDistTraveled = 0.0;
        stressPanYawAccum = 0.0f;
        stressServerSyncCounter = 0;
        stressShot1Queued = false;
        stressShot2Queued = false;
        pendingMidFlightScreenshotPath = null;
        peakVramUsedMb = 0;
        lastVramPollSample = -VRAM_POLL_INTERVAL;
        if (!tourPreserved) {
            activeSceneRain = -1.0f;
            activeSceneThunder = -1.0f;
            activeSceneMoonPhase = -1;
            activeSceneCloudCoverage = -1.0f;
            activeSceneCloudType = -1.0f;
            activeSceneWindSpeed = -1.0f;
            restoreOptionsIfSaved();
        }
    }

    static void restoreOptionsIfSaved() {
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.options == null) {
            return;
        }
        if (optionsSaved) {
            mc.options.pauseOnLostFocus = savedPauseOnLostFocus;
            mc.options.enableVsync().set(savedVsync);
            Vulkan.setVsync(savedVsync);
            mc.options.framerateLimit().set(savedFramerateLimit);
            mc.options.inactivityFpsLimit().set(savedInactivityFpsLimit);
            optionsSaved = false;
        }
        if (renderDistanceSaved) {
            mc.options.renderDistance().set(savedRenderDistance);
            renderDistanceSaved = false;
        }
    }

    private static void applyRenderDistanceIfNeeded(Minecraft mc, String scene) {
        if (mc == null || mc.options == null) {
            return;
        }
        int desired = -1;
        if (BENCH_RENDER_DISTANCE >= 2) {
            desired = Math.clamp(BENCH_RENDER_DISTANCE, 2, 64);
        } else if ("stress_stream_flythrough".equals(scene)) {
            if (mc.options.renderDistance().get() < 20) {
                desired = 24;
            }
        } else if ("stress_pan_360".equals(scene)) {
            if (mc.options.renderDistance().get() < 20) {
                desired = 20;
            }
        } else if ("gp_mountain_peak".equals(scene)) {
            if (mc.options.renderDistance().get() < 24) {
                desired = 32;
            }
        } else if ("forest".equals(scene) || "day".equals(scene) || "diag_porch_fog".equals(scene)
                || "visual_audit_tour".equals(scene) || scene.startsWith("gp_")) {
            if (mc.options.renderDistance().get() < 16) {
                desired = 16;
            }
        }
        if (desired > 0 && mc.options.renderDistance().get() != desired) {
            if (!renderDistanceSaved) {
                savedRenderDistance = mc.options.renderDistance().get();
                renderDistanceSaved = true;
            }
            mc.options.renderDistance().set(desired);
        }
    }

    private static void tickSteadyStateAndAutoQuit(Minecraft mc, HybridWorldRenderer hybrid, String scene) {
        if (hybrid == null) {
            return;
        }
        int worldFrame = hybrid.getWorldFrameCounter();

        if (!terrainReady) {
            long nowNs = System.nanoTime();
            if (terrainWaitStartNs == 0L) {
                terrainWaitStartNs = nowNs;
            }
            double waitSec = (nowNs - terrainWaitStartNs) * 1e-9;
            int visibleSections = getVisibleSectionsSafe();
            int nonEmptyVisibleSections = getNonEmptyVisibleSectionsSafe();
            boolean targetAreaReady = isTargetAreaReadySafe(mc);
            if (isStressStreamScene(scene)) {
                // stress_stream_flythrough intentionally does NOT wait for stableVisibleFrames;
                // it starts recording after a short 30-frame boot settle while chunks actively stream.
                if ((!targetAreaReady || nonEmptyVisibleSections <= 0) && waitSec < 2.0) {
                    return;
                }
                terrainReady = true;
                sceneReadyWorldFrame = worldFrame;
                int warmup = effectiveWarmupFrames();
                Initializer.LOGGER.info(
                        "[HybridBench] Stream stress boot ready (visibleSections={}, nonEmpty={}, targetReady={}, waitSec={}); starting {} settle frames",
                        visibleSections,
                        nonEmptyVisibleSections,
                        targetAreaReady,
                        String.format(Locale.ROOT, "%.2f", waitSec),
                        warmup
                );
                return;
            }
            // Scenes pitched steeply upward into pure sky (e.g. night_full_moon -66 deg) may have 0
            // terrain sections in the frustum; all normal scenes must wait for non-empty terrain sections
            // at the target chunk so stale/uncompiled BFS nodes never trigger an empty-sky capture.
            float effPitch = (mc.player != null) ? mc.player.getXRot() : targetPitch;
            boolean hasRenderedGeometry = (effPitch < -35.0f) || (nonEmptyVisibleSections > 0);
            if (targetAreaReady
                    && hasRenderedGeometry
                    && visibleSections > 0
                    && visibleSections == lastVisibleSections
                    && nonEmptyVisibleSections == lastNonEmptyVisibleSections) {
                stableVisibleFrames++;
            } else {
                lastVisibleSections = visibleSections;
                lastNonEmptyVisibleSections = nonEmptyVisibleSections;
                stableVisibleFrames = 0;
            }

            boolean stabilized = targetAreaReady
                    && hasRenderedGeometry
                    && visibleSections > 0
                    && waitSec >= BENCH_MIN_WAIT_SEC
                    && stableVisibleFrames >= CHUNK_STABLE_FRAMES_REQUIRED;
            boolean maxWaitReached = waitSec >= BENCH_MAX_WAIT_SEC;
            if (!stabilized && !maxWaitReached) {
                return;
            }

            terrainReady = true;
            sceneReadyWorldFrame = worldFrame;
            int warmup = effectiveWarmupFrames();
            Initializer.LOGGER.info(
                    "[HybridBench] Terrain ready (visibleSections={}, nonEmpty={}, targetReady={}, farTp={}, waitSec={}); starting {} warmup frames",
                    visibleSections,
                    nonEmptyVisibleSections,
                    targetAreaReady,
                    farTeleportPending,
                    String.format(Locale.ROOT, "%.2f", waitSec),
                    warmup
            );
            return;
        }

        if (sceneReadyWorldFrame < 0) {
            sceneReadyWorldFrame = worldFrame;
        }
        int framesInScene = Math.max(0, worldFrame - sceneReadyWorldFrame);
        int warmup = effectiveWarmupFrames();

        if (!statsReset && framesInScene >= warmup) {
            statsReset = true;
            steadySampleCount = 0;
            lastSteadyFrameNs = System.nanoTime();
            lastStressMoveNs = lastSteadyFrameNs;
            stressDistTraveled = 0.0;
            stressPanYawAccum = 0.0f;
            stressServerSyncCounter = 0;
            stressShot1Queued = false;
            stressShot2Queued = false;
            pendingMidFlightScreenshotPath = null;
            peakVramUsedMb = 0;
            lastVramPollSample = -VRAM_POLL_INTERVAL;
            GpuPassProfiler profiler = GpuPassProfiler.getInstance();
            if (profiler != null) {
                profiler.resetBenchStats();
                lastSteadyWallCompletedFrame = profiler.getLastWallCompletedFrame();
            } else {
                lastSteadyWallCompletedFrame = -1L;
            }
            Initializer.LOGGER.info(
                    "[HybridBench] Warmup complete at worldFrame={} (sceneFrames={}); recording steady-state metrics for '{}'",
                    worldFrame, framesInScene, scene.isBlank() ? "custom" : scene
            );
            return;
        }

        if (statsReset) {
            int sampleTarget = effectiveSampleFrames(scene);
            // Stop recording wall-frame metrics once the steady-state sample window completes so
            // subsequent synchronous PNG screenshot disk writes (e.g. 5-frame t0..t4 burst) never
            // pollute Avg FPS or P99 ms in BENCH_SUMMARY / summary.md.
            if (steadySampleCount < sampleTarget && steadySampleCount < MAX_STEADY_SAMPLES) {
                long nowNs = System.nanoTime();
                double renderWallMs = (lastSteadyFrameNs != 0L) ? ((nowNs - lastSteadyFrameNs) * 1e-6) : 0.0;
                lastSteadyFrameNs = nowNs;

                // Record post-vkWaitForFences cadence (true GPU-present cadence + real CPU/pacing/GC
                // GPU bubbles without differentiating 20 Hz Minecraft.tick() internal phase shifts).
                GpuPassProfiler profiler = GpuPassProfiler.getInstance();
                double dtMs = 0.0;
                if (profiler != null && profiler.isSupported()) {
                    long wallFrame = profiler.getLastWallCompletedFrame();
                    double postFenceMs = profiler.getLastWallMs();
                    if (wallFrame > 0L
                            && wallFrame != lastSteadyWallCompletedFrame
                            && postFenceMs > 0.05
                            && postFenceMs < 5000.0) {
                        dtMs = postFenceMs;
                        lastSteadyWallCompletedFrame = wallFrame;
                    }
                } else {
                    double cpuWallMs = CpuFrameTimings.getInstance().getLastWallFrameMs();
                    dtMs = (cpuWallMs > 0.05 && cpuWallMs < 5000.0) ? cpuWallMs : renderWallMs;
                }

                if (dtMs > 0.05 && dtMs < 5000.0) {
                    int idx = steadySampleCount++;
                    steadyWallMs[idx] = dtMs;
                    steadyWorldFrame[idx] = Math.max(0, worldFrame - 1);
                    if (profiler != null) {
                        steadyGpuMs[idx] = profiler.getLastSampleMs(GpuPassProfiler.Pass.FRAME_TOTAL);
                        steadyRtAsMs[idx] = profiler.getLastSampleMs(GpuPassProfiler.Pass.RT_AS_BUILD);
                        steadyTlasMs[idx] = profiler.getLastSampleMs(GpuPassProfiler.Pass.TLAS_BUILD);
                    } else {
                        steadyGpuMs[idx] = 0.0;
                        steadyRtAsMs[idx] = 0.0;
                        steadyTlasMs[idx] = 0.0;
                    }
                }

                // Mid-flight / mid-pan screenshots for stress benchmarks (t1 & t2)
                if (!HybridConfig.AUTO_SCREENSHOT.isBlank()) {
                    if (isStressStreamScene(scene)) {
                        int shot1Sample = Math.min(150, sampleTarget / 2);
                        int shot2Sample = Math.min(300, Math.max(shot1Sample + 30, sampleTarget - 45));
                        if (!stressShot1Queued && steadySampleCount >= shot1Sample) {
                            stressShot1Queued = true;
                            pendingMidFlightScreenshotPath = appendSuffixToPath(HybridConfig.AUTO_SCREENSHOT, "_t1");
                        } else if (!stressShot2Queued && (stressDistTraveled >= 132.0 || steadySampleCount >= shot2Sample)) {
                            stressShot2Queued = true;
                            pendingMidFlightScreenshotPath = appendSuffixToPath(HybridConfig.AUTO_SCREENSHOT, "_t2");
                        }
                    } else if (isStressPanScene(scene)) {
                        int shot1Sample = Math.min(80, sampleTarget / 3);
                        int shot2Sample = Math.min(180, (sampleTarget * 3) / 4);
                        if (!stressShot1Queued && steadySampleCount >= shot1Sample) {
                            stressShot1Queued = true;
                            pendingMidFlightScreenshotPath = appendSuffixToPath(HybridConfig.AUTO_SCREENSHOT, "_t1");
                        } else if (!stressShot2Queued && steadySampleCount >= shot2Sample) {
                            stressShot2Queued = true;
                            pendingMidFlightScreenshotPath = appendSuffixToPath(HybridConfig.AUTO_SCREENSHOT, "_t2");
                        }
                    }
                }

                if (steadySampleCount - lastVramPollSample >= VRAM_POLL_INTERVAL) {
                    lastVramPollSample = steadySampleCount;
                    MemoryManager memMgr = MemoryManager.getInstance();
                    if (memMgr != null) {
                        memMgr.readVramStats(vramScratch);
                        if (vramScratch.usageMB > peakVramUsedMb) {
                            peakVramUsedMb = vramScratch.usageMB;
                        }
                    }
                }
            }

            if (HybridConfig.AUTO_QUIT
                    && !autoQuitIssued
                    && HybridConfig.AUTO_SCREENSHOT.isBlank()
                    && HybridConfig.AUTO_SCREENSHOT_BURST_COUNT <= 0
                    && steadySampleCount >= sampleTarget) {
                autoQuitIssued = true;
                logBenchmarkSummaryIfEnabled();
                GpuPassProfiler profiler = GpuPassProfiler.getInstance();
                if (profiler != null) {
                    Initializer.LOGGER.info("[GpuPassProfiler] {}", profiler.getSummary());
                }
                Initializer.LOGGER.info(
                        "[HybridBench] autoQuit=true (no screenshot, steadyFrames={}) -> stopping Minecraft cleanly.",
                        steadySampleCount
                );
                mc.stop();
            }
        }
    }

    public static void onRenderLevelHead(HybridWorldRenderer hybrid) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer clientPlayer = mc.player;
        if (clientPlayer == null) {
            return;
        }

        if (!HybridConfig.BENCH_SCENE.isBlank() || HybridConfig.AUTO_QUIT) {
            if (!optionsSaved) {
                savedPauseOnLostFocus = mc.options.pauseOnLostFocus;
                savedVsync = mc.options.enableVsync().get();
                savedFramerateLimit = mc.options.framerateLimit().get();
                savedInactivityFpsLimit = mc.options.inactivityFpsLimit().get();
                optionsSaved = true;
            }
            mc.options.pauseOnLostFocus = false;
            boolean isDeathTest = "death_respawn".equals(HybridConfig.BENCH_SCENE);
            if (mc.screen != null && !(isDeathTest && deathKillIssued.get() && !deathRespawnIssued.get())) {
                mc.setScreen(null);
            }
            if (mc.options.enableVsync().get()) {
                mc.options.enableVsync().set(false);
                Vulkan.setVsync(false);
            }
            if (mc.options.framerateLimit().get() < 260) {
                mc.options.framerateLimit().set(260);
            }
            if (mc.options.inactivityFpsLimit().get() != InactivityFpsLimit.MINIMIZED) {
                mc.options.inactivityFpsLimit().set(InactivityFpsLimit.MINIMIZED);
            }
            if (mc.getFramerateLimitTracker() != null) {
                mc.getFramerateLimitTracker().onInputReceived();
            }
            if (Renderer.getInstance().getSwapChain().isVsync()) {
                Vulkan.setVsync(false);
            }
        }

        if (HybridConfig.BENCH_SCENE.isBlank()) {
            if (HybridConfig.AUTO_QUIT && HybridConfig.AUTO_SCREENSHOT.isBlank()
                    && HybridConfig.AUTO_SCREENSHOT_BURST_COUNT <= 0) {
                tickSteadyStateAndAutoQuit(mc, hybrid, "custom");
            }
            return;
        }

        String activeScene = HybridConfig.BENCH_SCENE;

        if (HybridTourRunner.isTourScene(activeScene)) {
            applyRenderDistanceIfNeeded(mc, activeScene);
            HybridTourRunner.onRenderLevelHead(mc, hybrid, activeScene);
            return;
        }

        if (isCrossDimScene(activeScene)) {
            boolean inDest = crossDimActive && mc.level != null
                    && ((isNetherScene(activeScene) && mc.level.dimension() == Level.NETHER)
                    || (isEndScene(activeScene) && mc.level.dimension() == Level.END));
            if (inDest) {
                float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
                float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
                double px = targetX;
                double py = targetY;
                double pz = targetZ;
                if (BENCH_ORBIT && hybrid != null) {
                    float t = hybrid.getWorldFrameCounter() * 0.015f;
                    px = targetX + Math.sin(t) * 2.5;
                    if (Float.isNaN(HybridConfig.TEST_YAW)) {
                        yaw = targetYaw + (float) (Math.sin(t) * 14.0);
                    }
                }
                clientPlayer.setPos(px, py, pz);
                clientPlayer.xo = px;
                clientPlayer.yo = py;
                clientPlayer.zo = pz;
                clientPlayer.setDeltaMovement(0.0, 0.0, 0.0);
                clientPlayer.setYRot(yaw);
                clientPlayer.yRotO = yaw;
                clientPlayer.setXRot(pitch);
                clientPlayer.xRotO = pitch;
                clientPlayer.getAbilities().flying = true;
                tickSteadyStateAndAutoQuit(mc, hybrid, activeScene);
                return;
            }
        }

        MinecraftServer server = mc.getSingleplayerServer();
        if (server == null) {
            return;
        }

        if ("death_respawn".equals(activeScene)) {
            if (hybrid != null && hybrid.getWorldFrameCounter() >= 30 && deathKillIssued.compareAndSet(false, true)) {
                server.execute(() -> {
                    if (!server.getPlayerList().getPlayers().isEmpty()) {
                        ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                        ServerLevel sl = sp.level();
                        sp.setGameMode(GameType.SURVIVAL);
                        sp.kill(sl);
                        Initializer.LOGGER.info("[HybridBench] death_respawn: killed player on server in {}", sl.dimension());
                    }
                });
            }
            if (deathKillIssued.get() && !deathRespawnIssued.get()) {
                deathRespawnTick++;
                if (deathRespawnTick >= 20 && clientPlayer.isDeadOrDying()
                        && deathRespawnIssued.compareAndSet(false, true)) {
                    Initializer.LOGGER.info("[HybridBench] death_respawn: triggering client respawn() from {}",
                            mc.level != null ? mc.level.dimension() : "null");
                    clientPlayer.respawn();
                }
            }
            return;
        }

        if (isCrossDimScene(activeScene) && crossDimTeleportIssued.compareAndSet(false, true)) {
            applyRenderDistanceIfNeeded(mc, activeScene);
            server.execute(() -> setupCrossDimensionScene(server, activeScene));
            return;
        }

        if (mc.level != null && mc.level.dimension() != Level.OVERWORLD) {
            if (crossDimTeleportIssued.compareAndSet(false, true)) {
                server.execute(() -> {
                    ServerLevel overworld = server.getLevel(Level.OVERWORLD);
                    if (overworld == null || server.getPlayerList().getPlayers().isEmpty()) {
                        crossDimTeleportIssued.set(false);
                        return;
                    }
                    ServerPlayer player = server.getPlayerList().getPlayers().get(0);
                    if (player.level().dimension() != Level.OVERWORLD) {
                        player.setGameMode(GameType.CREATIVE);
                        player.getAbilities().mayfly = true;
                        player.getAbilities().flying = true;
                        player.onUpdateAbilities();
                        player.teleportTo(overworld, 0.5, 110.0, 0.5, Set.of(), 0.0f, 0.0f, false);
                        Initializer.LOGGER.info("[HybridBench] Returned player from {} to Overworld for scene '{}'",
                                player.level().dimension(), activeScene);
                    }
                });
            }
            return;
        }

        if (sceneScheduled.compareAndSet(false, true)) {
            applyRenderDistanceIfNeeded(mc, activeScene);
            server.execute(() -> setupSceneOnServer(server, activeScene));
        }

        if (sceneBuilt) {
            float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
            float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
            double px = targetX;
            double py = targetY;
            double pz = targetZ;
            int worldFrame = hybrid != null ? hybrid.getWorldFrameCounter() : 0;
            int framesInScene = (sceneReadyWorldFrame >= 0) ? Math.max(0, worldFrame - sceneReadyWorldFrame) : 0;

            if ("rain_motion".equals(activeScene) && hybrid != null) {
                float t = worldFrame * 0.035f;
                px = targetX + Math.sin(t) * 4.5;
                pz = targetZ + Math.cos(t * 0.5) * 1.8 - 1.8;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 28.0);
                }
            } else if ("gp_storm_motion".equals(activeScene) && hybrid != null) {
                float t = worldFrame * 0.030f;
                px = targetX + Math.sin(t) * 5.0;
                pz = targetZ + Math.sin(t * 2.0) * 2.0;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 26.0);
                }
                if (Float.isNaN(HybridConfig.TEST_PITCH)) {
                    pitch = targetPitch + (float) (Math.cos(t * 0.7) * 4.0);
                }
            } else if ("diag_camera_pan_disocclusion".equals(activeScene) && hybrid != null) {
                // Deterministic smooth horizontal orbit revealing occluded armored entity & lantern behind pillar.
                float t = framesInScene * 0.040f;
                double sweepX = Math.sin(t) * 4.8;
                px = targetX + sweepX;
                pz = targetZ + (1.0 - Math.cos(t)) * 0.75;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    double dx = 0.5 - px;
                    double dz = 5.5 - pz;
                    yaw = (float) Math.toDegrees(Math.atan2(-dx, dz));
                }
            } else if ("cloud_fast_wind".equals(activeScene) && hybrid != null) {
                float t = worldFrame * 0.025f;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 32.0);
                }
            } else if ("stress_stream_flythrough".equals(activeScene) && hybrid != null) {
                // Fly ~160-180 blocks (~10-11 chunks, ~26 b/s) crossing 16m Voxel/LightGrid,
                // 32m TLAS snap, 64m TLAS anchor, and 128m ChunkArea borders with +-55 deg sweeps
                // + one smooth 360 deg turn (~140 deg/s, well below the 105 deg/frame cut).
                if (statsReset) {
                    long nowNs = System.nanoTime();
                    double dtSec = (lastStressMoveNs != 0L)
                            ? Math.clamp((nowNs - lastStressMoveNs) * 1e-9, 0.008, 0.05)
                            : (1.0 / 60.0);
                    lastStressMoveNs = nowNs;
                    double step = Math.clamp(dtSec * 26.0, 0.45, 0.65);
                    stressDistTraveled += step;
                }
                int f = steadySampleCount;
                px = targetX + stressDistTraveled * 0.18;
                pz = targetZ + stressDistTraveled;
                py = targetY + Math.sin(f * 0.04) * 3.0;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    if (f < 80) {
                        yaw = targetYaw + (float) (Math.sin(f * (2.0 * Math.PI / 80.0)) * 55.0);
                    } else if (f < 240) {
                        float u = (f - 80) / 160.0f;
                        yaw = targetYaw + u * 360.0f;
                    } else {
                        yaw = targetYaw + (float) (Math.sin((f - 240) * (2.0 * Math.PI / 120.0)) * 55.0);
                    }
                }
                if (Float.isNaN(HybridConfig.TEST_PITCH)) {
                    pitch = targetPitch + (float) (Math.sin(f * 0.05) * 4.0);
                }
                // CRITICAL: Every 4 ticks/frames sync server player position so integrated server
                // actively loads/generates incoming chunks and unloads trailing chunks!
                if (statsReset && (++stressServerSyncCounter & 3) == 0) {
                    final double fpx = px;
                    final double fpy = py;
                    final double fpz = pz;
                    server.execute(() -> {
                        if (!server.getPlayerList().getPlayers().isEmpty()) {
                            ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                            sp.setPos(fpx, fpy, fpz);
                            sp.level().getChunkSource().move(sp);
                        }
                    });
                }
            } else if ("stress_pan_360".equals(activeScene) && hybrid != null) {
                // Continuous 360-deg camera rotation: 150 deg/s for first half, 260 deg/s for second half.
                if (statsReset) {
                    long nowNs = System.nanoTime();
                    double dtSec = (lastStressMoveNs != 0L)
                            ? Math.clamp((nowNs - lastStressMoveNs) * 1e-9, 0.008, 0.05)
                            : (1.0 / 60.0);
                    lastStressMoveNs = nowNs;
                    int halfSamples = effectiveSampleFrames(activeScene) / 2;
                    float degPerSec = (steadySampleCount < halfSamples) ? 150.0f : 260.0f;
                    stressPanYawAccum += (float) (degPerSec * dtSec);
                }
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + stressPanYawAccum;
                }
                if (Float.isNaN(HybridConfig.TEST_PITCH)) {
                    pitch = targetPitch + (float) (Math.sin(Math.toRadians(stressPanYawAccum * 2.0)) * 4.0);
                }
            } else if ("cloud_flythrough".equals(activeScene) && hybrid != null) {
                float t = worldFrame * 0.018f;
                py = 360.0 + Math.sin(t) * 180.0;
                px = targetX + Math.sin(t * 0.45) * 48.0;
                pz = targetZ + t * 22.0;
            } else if (BENCH_ORBIT && activeScene.startsWith("gp_") && hybrid != null) {
                float t = worldFrame * 0.015f;
                px = targetX + Math.sin(t) * 2.5;
                if (Float.isNaN(HybridConfig.TEST_YAW)) {
                    yaw = targetYaw + (float) (Math.sin(t) * 12.0);
                }
            }

            if ("diag_dynamic_light_step".equals(activeScene) && hybrid != null) {
                int warmup = effectiveWarmupFrames();
                int onFrame = warmup + 30;
                int offFrame = warmup + 90;
                if (framesInScene >= onFrame && dynamicLampOnIssued.compareAndSet(false, true)) {
                    int wf = worldFrame;
                    server.execute(() -> setDynamicStepLampState(server, true, wf));
                } else if (framesInScene >= offFrame && dynamicLampOffIssued.compareAndSet(false, true)) {
                    int wf = worldFrame;
                    server.execute(() -> setDynamicStepLampState(server, false, wf));
                }
            }

            clientPlayer.setPos(px, py, pz);
            clientPlayer.xo = px;
            clientPlayer.yo = py;
            clientPlayer.zo = pz;
            clientPlayer.setDeltaMovement(0.0, 0.0, 0.0);
            clientPlayer.setYRot(yaw);
            clientPlayer.yRotO = yaw;
            clientPlayer.setXRot(pitch);
            clientPlayer.xRotO = pitch;
            clientPlayer.getAbilities().flying = true;

            tickSteadyStateAndAutoQuit(mc, hybrid, activeScene);
        }
    }

    static double percentile(double[] sorted, double p) {
        if (sorted == null || sorted.length == 0) {
            return 0.0;
        }
        if (sorted.length == 1) {
            return sorted[0];
        }
        double idx = (sorted.length - 1) * p;
        int lo = (int) Math.floor(idx);
        int hi = Math.min(sorted.length - 1, lo + 1);
        double frac = idx - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }

    static String escapeJson(String s) {
        if (s == null) {
            return "";
        }
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    public static void logBenchmarkSummaryIfEnabled() {
        if (HybridTourRunner.isTourActive()) {
            return;
        }
        if (HybridConfig.BENCH_SCENE.isBlank() && !HybridConfig.BENCH_LOG_FRAMES) {
            return;
        }
        if (summaryLogged) {
            return;
        }
        summaryLogged = true;

        String label = HybridConfig.BENCH_SCENE.isBlank() ? "custom" : HybridConfig.BENCH_SCENE;
        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        String profilerReport = null;
        if (profiler != null) {
            profilerReport = profiler.formatBenchReport(label);
            Initializer.LOGGER.info("{}", profilerReport);
        }

        HybridWorldRenderer hybrid = Renderer.getInstance() != null ? Renderer.getInstance().getHybridWorldRenderer() : null;
        PostProcessManager pp = hybrid != null ? hybrid.getPostProcessManager() : null;
        double adaptedExp = pp != null ? pp.getLastAdaptedExposure() : 0.0;
        double avgLum = pp != null ? pp.getLastAvgLum() : 0.0;
        if (pp != null) {
            Initializer.LOGGER.info("[HybridExposure] adaptedExp={}, rawAvgLum={}",
                    String.format(Locale.ROOT, "%.3f", adaptedExp),
                    String.format(Locale.ROOT, "%.4f", avgLum));
        }

        // Compute exact Avg / P50 / P95 / P99 / P99.9 / Max frame ms, FPS, and hitch counts
        int frames = steadySampleCount;
        double avgMs = 0.0;
        double p50Ms = 0.0;
        double p95Ms = 0.0;
        double p99Ms = 0.0;
        double p999Ms = 0.0;
        double maxMs = 0.0;
        int hitches20ms = 0;
        int hitches33ms = 0;
        if (frames > 0) {
            double[] sorted = Arrays.copyOf(steadyWallMs, frames);
            Arrays.sort(sorted);
            double sum = 0.0;
            for (double v : sorted) {
                sum += v;
                if (v > 20.0) {
                    hitches20ms++;
                }
                if (v > 33.333) {
                    hitches33ms++;
                }
            }
            avgMs = sum / sorted.length;
            p50Ms = percentile(sorted, 0.50);
            p95Ms = percentile(sorted, 0.95);
            p99Ms = percentile(sorted, 0.99);
            p999Ms = percentile(sorted, 0.999);
            maxMs = sorted[sorted.length - 1];

            // Log Top-5 worst frame spikes for hitch attribution
            int topK = Math.min(5, frames);
            int[] topIdx = new int[topK];
            Arrays.fill(topIdx, -1);
            for (int i = 0; i < frames; i++) {
                double v = steadyWallMs[i];
                for (int r = 0; r < topK; r++) {
                    if (topIdx[r] < 0 || v > steadyWallMs[topIdx[r]]) {
                        for (int s = topK - 1; s > r; s--) {
                            topIdx[s] = topIdx[s - 1];
                        }
                        topIdx[r] = i;
                        break;
                    }
                }
            }
            for (int r = 0; r < topK; r++) {
                int idx = topIdx[r];
                if (idx >= 0) {
                    Initializer.LOGGER.info(
                            "[BENCH_HITCH] frame={} wall_ms={} gpu_ms={} rt_as={} tlas={}",
                            steadyWorldFrame[idx],
                            String.format(Locale.ROOT, "%.3f", steadyWallMs[idx]),
                            String.format(Locale.ROOT, "%.3f", steadyGpuMs[idx]),
                            String.format(Locale.ROOT, "%.3f", steadyRtAsMs[idx]),
                            String.format(Locale.ROOT, "%.3f", steadyTlasMs[idx])
                    );
                }
            }
        }
        double fpsAvg = avgMs > 0.0 ? (1000.0 / avgMs) : 0.0;
        double fps1Pct = p99Ms > 0.0 ? (1000.0 / p99Ms) : 0.0;
        double fps01Pct = p999Ms > 0.0 ? (1000.0 / p999Ms) : 0.0;

        // Read live VRAM usage/budget via MemoryManager
        MemoryManager memMgr = MemoryManager.getInstance();
        int vramUsedMb = 0;
        int vramBudgetMb = 0;
        int vramHeapMb = 0;
        int vramVmaMb = 0;
        boolean exactBudget = false;
        if (memMgr != null) {
            memMgr.readVramStats(vramScratch);
            vramUsedMb = vramScratch.usageMB;
            vramBudgetMb = vramScratch.budgetMB > 0 ? vramScratch.budgetMB : vramScratch.heapTotalMB;
            vramHeapMb = vramScratch.heapTotalMB;
            vramVmaMb = vramScratch.vmaAllocatedMB;
            exactBudget = vramScratch.exactBudget;
            if (vramUsedMb > peakVramUsedMb) {
                peakVramUsedMb = vramUsedMb;
            }
        }

        // Extract all steady-state GPU pass averages from profilerReport (or rolling avg fallback)
        Map<String, Double> passMs = new LinkedHashMap<>();
        if (profilerReport != null) {
            Matcher m = PASS_REPORT_PATTERN.matcher(profilerReport);
            while (m.find()) {
                passMs.put(m.group(1), Double.parseDouble(m.group(2)));
            }
        }
        if (passMs.isEmpty() && profiler != null) {
            for (GpuPassProfiler.Pass pass : GpuPassProfiler.Pass.values()) {
                double ms = profiler.getAverageMs(pass);
                if (ms > 0.0) {
                    passMs.put(pass.name(), ms);
                }
            }
        }

        StringBuilder passesCompact = new StringBuilder(256);
        passesCompact.append('{');
        boolean firstPass = true;
        for (Map.Entry<String, Double> e : passMs.entrySet()) {
            if (!firstPass) {
                passesCompact.append(',');
            }
            firstPass = false;
            passesCompact.append(e.getKey()).append('=')
                    .append(String.format(Locale.ROOT, "%.3f", e.getValue()));
        }
        passesCompact.append('}');

        Initializer.LOGGER.info(
                "[BENCH_SUMMARY] scene={} frames={} fps_avg={} fps_1pct={} frame_ms_avg={} frame_ms_p50={} frame_ms_p95={} frame_ms_p99={} p999_ms={} max_ms={} hitches_20ms={} hitches_33ms={} vram_used_mib={} vram_peak_mib={} vram_budget_mib={} vram_heap_mib={} vram_vma_mib={} adapted_exp={} avg_lum={} passes={}",
                label,
                frames,
                String.format(Locale.ROOT, "%.2f", fpsAvg),
                String.format(Locale.ROOT, "%.2f", fps1Pct),
                String.format(Locale.ROOT, "%.3f", avgMs),
                String.format(Locale.ROOT, "%.3f", p50Ms),
                String.format(Locale.ROOT, "%.3f", p95Ms),
                String.format(Locale.ROOT, "%.3f", p99Ms),
                String.format(Locale.ROOT, "%.3f", p999Ms),
                String.format(Locale.ROOT, "%.3f", maxMs),
                hitches20ms,
                hitches33ms,
                vramUsedMb,
                peakVramUsedMb,
                vramBudgetMb,
                vramHeapMb,
                vramVmaMb,
                String.format(Locale.ROOT, "%.4f", adaptedExp),
                String.format(Locale.ROOT, "%.5f", avgLum),
                passesCompact.toString()
        );

        if (!BENCH_SUMMARY_JSON.isBlank()) {
            writeSummaryJson(
                    Path.of(BENCH_SUMMARY_JSON),
                    label, frames, fpsAvg, fps1Pct, fps01Pct, avgMs, p50Ms, p95Ms, p99Ms,
                    p999Ms, maxMs, hitches20ms, hitches33ms,
                    vramUsedMb, peakVramUsedMb, vramBudgetMb, vramHeapMb, vramVmaMb, exactBudget,
                    adaptedExp, avgLum, passMs
            );
        }

        restoreOptionsIfSaved();
    }

    private static void writeSummaryJson(
            Path outPath,
            String scene,
            int frames,
            double fpsAvg,
            double fps1Pct,
            double fps01Pct,
            double avgMs,
            double p50Ms,
            double p95Ms,
            double p99Ms,
            double p999Ms,
            double maxMs,
            int hitches20ms,
            int hitches33ms,
            int vramUsedMb,
            int vramPeakMb,
            int vramBudgetMb,
            int vramHeapMb,
            int vramVmaMb,
            boolean exactBudget,
            double adaptedExp,
            double avgLum,
            Map<String, Double> passMs
    ) {
        try {
            Minecraft mc = Minecraft.getInstance();
            int rd = (mc != null && mc.options != null) ? mc.options.renderDistance().get() : 0;
            int winW = (Renderer.getInstance() != null && Renderer.getInstance().getSwapChain() != null)
                    ? Renderer.getInstance().getSwapChain().getWidth() : 0;
            int winH = (Renderer.getInstance() != null && Renderer.getInstance().getSwapChain() != null)
                    ? Renderer.getInstance().getSwapChain().getHeight() : 0;

            StringBuilder json = new StringBuilder(1024);
            json.append("{\n");
            json.append("  \"scene\": \"").append(escapeJson(scene)).append("\",\n");
            json.append("  \"frames\": ").append(frames).append(",\n");
            json.append("  \"warmup_frames\": ").append(effectiveWarmupFrames()).append(",\n");
            json.append("  \"window_width\": ").append(winW).append(",\n");
            json.append("  \"window_height\": ").append(winH).append(",\n");
            json.append("  \"render_scale\": ").append(String.format(Locale.ROOT, "%.3f", HybridConfig.RENDER_SCALE)).append(",\n");
            json.append("  \"upscaler\": \"").append(escapeJson(HybridConfig.UPSCALER_MODE.name())).append("\",\n");
            json.append("  \"rt_mode\": \"").append(escapeJson(HybridConfig.RT_MODE.name())).append("\",\n");
            json.append("  \"rt_radius\": ").append(HybridConfig.RT_RADIUS_CHUNKS).append(",\n");
            json.append("  \"cloud_quality\": \"").append(escapeJson(HybridConfig.CLOUD_QUALITY.name())).append("\",\n");
            json.append("  \"shadow_resolution\": ").append(HybridConfig.SHADOW_RESOLUTION).append(",\n");
            json.append("  \"render_distance\": ").append(rd).append(",\n");
            json.append("  \"fps_avg\": ").append(String.format(Locale.ROOT, "%.3f", fpsAvg)).append(",\n");
            json.append("  \"fps_1pct\": ").append(String.format(Locale.ROOT, "%.3f", fps1Pct)).append(",\n");
            json.append("  \"fps_01pct\": ").append(String.format(Locale.ROOT, "%.3f", fps01Pct)).append(",\n");
            json.append("  \"frame_ms_avg\": ").append(String.format(Locale.ROOT, "%.4f", avgMs)).append(",\n");
            json.append("  \"frame_ms_p50\": ").append(String.format(Locale.ROOT, "%.4f", p50Ms)).append(",\n");
            json.append("  \"frame_ms_p95\": ").append(String.format(Locale.ROOT, "%.4f", p95Ms)).append(",\n");
            json.append("  \"frame_ms_p99\": ").append(String.format(Locale.ROOT, "%.4f", p99Ms)).append(",\n");
            json.append("  \"frame_ms_p999\": ").append(String.format(Locale.ROOT, "%.4f", p999Ms)).append(",\n");
            json.append("  \"frame_ms_max\": ").append(String.format(Locale.ROOT, "%.4f", maxMs)).append(",\n");
            json.append("  \"hitches_20ms\": ").append(hitches20ms).append(",\n");
            json.append("  \"hitches_33ms\": ").append(hitches33ms).append(",\n");
            json.append("  \"vram_used_mib\": ").append(vramUsedMb).append(",\n");
            json.append("  \"vram_peak_mib\": ").append(vramPeakMb).append(",\n");
            json.append("  \"vram_budget_mib\": ").append(vramBudgetMb).append(",\n");
            json.append("  \"vram_heap_mib\": ").append(vramHeapMb).append(",\n");
            json.append("  \"vram_vma_mib\": ").append(vramVmaMb).append(",\n");
            json.append("  \"vram_exact_budget\": ").append(exactBudget).append(",\n");
            json.append("  \"adapted_exp\": ").append(String.format(Locale.ROOT, "%.4f", adaptedExp)).append(",\n");
            json.append("  \"avg_lum\": ").append(String.format(Locale.ROOT, "%.5f", avgLum)).append(",\n");
            json.append("  \"passes_ms\": {\n");
            int idx = 0;
            int total = passMs.size();
            for (Map.Entry<String, Double> e : passMs.entrySet()) {
                idx++;
                json.append("    \"").append(escapeJson(e.getKey())).append("\": ")
                        .append(String.format(Locale.ROOT, "%.4f", e.getValue()))
                        .append(idx < total ? ",\n" : "\n");
            }
            json.append("  }\n");
            json.append("}\n");

            if (outPath.getParent() != null) {
                Files.createDirectories(outPath.getParent());
            }
            Path tmp = outPath.resolveSibling(outPath.getFileName().toString() + ".tmp");
            Files.writeString(tmp, json.toString(), StandardCharsets.UTF_8);
            Files.move(tmp, outPath, StandardCopyOption.REPLACE_EXISTING);
            Initializer.LOGGER.info("[HybridBench] Wrote JSON summary -> {}", outPath.toAbsolutePath());
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridBench] Failed to write JSON summary: {}", outPath, e);
        }
    }

    private static void setupSceneOnServer(MinecraftServer server, String scene) {
        ServerLevel level = server.getLevel(Level.OVERWORLD);
        if (level == null || level.dimension() != Level.OVERWORLD || server.getPlayerList().getPlayers().isEmpty()) {
            sceneScheduled.set(false);
            return;
        }
        ServerPlayer player = server.getPlayerList().getPlayers().get(0);
        if (player.level().dimension() != Level.OVERWORLD) {
            Initializer.LOGGER.info("[HybridBench] Skipping Overworld scene '{}' because player is in {}",
                    scene, player.level().dimension());
            sceneScheduled.set(false);
            return;
        }
        player.setGameMode(GameType.CREATIVE);
        player.getAbilities().mayfly = true;
        player.getAbilities().flying = true;
        player.onUpdateAbilities();

        boolean isRainScene = scene.startsWith("rain_") || "gp_storm_motion".equals(scene);
        boolean isWeatherCloudScene = isRainScene
                || scene.startsWith("sky_")
                || scene.startsWith("cloud_")
                || scene.startsWith("weather_")
                || "cave_sealed".equals(scene)
                || "specular_suite".equals(scene)
                || "night_full_moon".equals(scene)
                || "night_crescent_clouds".equals(scene)
                || "gp_jungle".equals(scene)
                || "gp_ice_spikes".equals(scene)
                || "gp_mountain_peak".equals(scene)
                || "gp_ocean_water".equals(scene)
                || "gp_village_night".equals(scene);
        if (!isWeatherCloudScene || isRainScene) {
            activeSceneMoonPhase = -1;
            activeSceneCloudCoverage = -1.0f;
            activeSceneCloudType = -1.0f;
            activeSceneWindSpeed = -1.0f;
        }
        if (HybridConfig.TEST_RAIN > 0.01f || HybridConfig.TEST_THUNDER > 0.01f) {
            boolean thunder = HybridConfig.TEST_THUNDER > 0.01f;
            level.setWeatherParameters(0, 12000, true, thunder);
            level.setRainLevel(HybridConfig.TEST_RAIN > 0.01f ? HybridConfig.TEST_RAIN : 1.0f);
            level.setThunderLevel(thunder ? HybridConfig.TEST_THUNDER : 0.0f);
        } else if (!isWeatherCloudScene) {
            activeSceneRain = -1.0f;
            activeSceneThunder = -1.0f;
            level.setWeatherParameters(12000, 0, false, false);
            if (HybridConfig.TEST_RAIN >= 0.0f) {
                level.setRainLevel(0.0f);
            }
            if (HybridConfig.TEST_THUNDER >= 0.0f) {
                level.setThunderLevel(0.0f);
            }
        }

        switch (scene) {
            case "hall" -> setupHallScene(level, player);
            case "sunroom" -> setupSunroomScene(level, player);
            case "cave" -> setupCaveScene(level, player, false);
            case "cave_far" -> setupCaveScene(level, player, true);
            case "cave_leak" -> setupCaveLeakScene(level, player);
            case "cave_sealed" -> setupCaveSealedScene(level, player);
            case "shifted_panel" -> setupShiftedPanelScene(level, player);
            case "specular_suite" -> setupSpecularSuiteScene(level, player);
            case "water_optics_transition" -> setupWaterOpticsTransitionScene(level, player);
            case "partial" -> setupPartialScene(level, player);
            case "showcase" -> setupShowcaseScene(level, player, false);
            case "underwater" -> setupShowcaseScene(level, player, true);
            case "night" -> setupNightScene(level, player);
            case "forest" -> setupForestScene(level, player);
            case "day" -> setupDayScene(level, player);
            case "rain_normal" -> setupRainCourtyardScene(level, 0.65f, 0.0f, false, 4500L);
            case "rain_heavy" -> setupRainCourtyardScene(level, 1.0f, 0.0f, false, 5000L);
            case "rain_storm" -> setupRainCourtyardScene(level, 1.0f, 1.0f, false, 6000L);
            case "rain_shelter" -> setupRainCourtyardScene(level, 1.0f, 0.85f, true, 5200L);
            case "rain_motion" -> setupRainCourtyardScene(level, 1.0f, 0.85f, false, 5200L);
            case "sky_clear" -> setupSkyCloudScene(level, player, 0.0f, 0.15f, 8.0f, -1, 0.0f, 0.0f, 3500L, 15.0f, -12.0f, 12.0);
            case "sky_clear_sun" -> setupSkyCloudScene(level, player, 0.0f, 0.5f, 8.0f, -1, 0.0f, 0.0f, 3500L, -70.13f, -46.79f, 12.0);
            case "cloud_ref_clear" -> setupCloudRefScene(level, 0.0f, 0.0f, 3500L, 15.0f, -14.0f);
            case "cloud_ref_rain" -> setupCloudRefScene(level, 1.0f, 0.0f, 4500L, 15.0f, -14.0f);
            case "cloud_ref_thunder" -> setupCloudRefScene(level, 1.0f, 1.0f, 6000L, 15.0f, -14.0f);
            case "cloud_partly" -> setupSkyCloudScene(level, player, 0.45f, 0.25f, 10.0f, -1, 0.0f, 0.0f, 3200L, 15.0f, -14.0f, 12.0);
            case "cloud_overcast" -> setupSkyCloudScene(level, player, 0.90f, 0.55f, 12.0f, -1, 0.2f, 0.0f, 4500L, 15.0f, -10.0f, 12.0);
            case "cloud_cb_anvil" -> setupSkyCloudScene(level, player, 0.42f, 0.95f, 16.0f, -1, 0.0f, 0.35f, 2200L, 15.0f, -10.0f, 12.0);
            case "weather_thunderstorm" -> {
                applyCloudOverrides(0.95f, 0.95f, 28.0f, -1);
                setupRainCourtyardScene(level, 1.0f, 1.0f, false, 6500L);
                targetPitch = -8.0f;
            }
            case "sky_sunset_after_rain" -> {
                applyCloudOverrides(0.55f, 0.35f, 11.0f, -1);
                setupRainCourtyardScene(level, 0.15f, 0.0f, false, 12150L);
                targetX = 0.5;
                targetY = 123.5;
                targetZ = 4.0;
                targetYaw = 90.0f;
                targetPitch = -14.0f;
            }
            // Moon dir at dayTime=18000, phase=0 is (-0.1425, 0.9810, -0.1318) -> yaw=132.78, pitch=-78.81; frame in upper center at pitch=-66.0
            case "night_full_moon" -> setupSkyCloudScene(level, player, 0.20f, 0.20f, 7.0f, 0, 0.0f, 0.0f, 18000L, 132.78f, -66.0f, 12.0);
            // Moon dir at dayTime=18500, phase=3 is (-0.1699, 0.9357, -0.3091) -> yaw=151.21, pitch=-69.35; frame in upper center at pitch=-56.0
            case "night_crescent_clouds" -> setupSkyCloudScene(level, player, 0.55f, 0.30f, 9.0f, 3, 0.0f, 0.0f, 18500L, 151.21f, -56.0f, 12.0);
            case "cloud_fast_wind" -> setupSkyCloudScene(level, player, 0.60f, 0.40f, 42.0f, -1, 0.0f, 0.0f, 3800L, 15.0f, -16.0f, 12.0);
            case "cloud_flythrough" -> setupSkyCloudScene(level, player, 0.68f, 0.45f, 12.0f, -1, 0.0f, 0.0f, 3500L, 0.0f, -4.0f, 12.0);
            // Real-Gameplay Biome & Lighting Suite (gp_*)
            case "gp_forest" -> setupGpForestScene(level);
            case "gp_jungle" -> setupGpJungleScene(level);
            case "gp_ice_spikes" -> setupGpIceSpikesScene(level);
            case "gp_mountain_peak" -> setupGpMountainPeakScene(level);
            case "gp_deep_cave" -> setupGpDeepCaveScene(level);
            case "gp_ocean_water" -> setupGpOceanWaterScene(level);
            case "gp_village_night" -> setupGpVillageNightScene(level);
            case "gp_storm_motion" -> setupGpStormMotionScene(level);
            // P1-E Diagnostic GI & Temporal Validation Suite (diag_*)
            case "diag_single_emitter" -> setupDiagSingleEmitterScene(level);
            case "diag_multibounce_corridor" -> setupDiagMultibounceCorridorScene(level);
            case "diag_dynamic_light_step" -> setupDiagDynamicLightStepScene(level);
            case "diag_camera_pan_disocclusion" -> setupDiagCameraPanDisocclusionScene(level);
            case "diag_porch_fog" -> setupDiagPorchFogScene(level);
            case "diag_dark_hall_lights" -> setupDiagDarkHallLightsScene(level);
            // Dynamic Chunk-Streaming & 360-deg Camera-Pan Stress Benchmarks (stress_*)
            case "stress_stream_flythrough" -> setupStressStreamFlythroughScene(level, player);
            case "stress_pan_360" -> setupStressPan360Scene(level);
            default -> setupDayScene(level, player);
        }

        if (HybridConfig.TEST_DAY_TIME >= 0L) {
            lockedDayTime = HybridConfig.TEST_DAY_TIME;
        }
        level.setDayTime(lockedDayTime);
        float yaw = Float.isNaN(HybridConfig.TEST_YAW) ? targetYaw : HybridConfig.TEST_YAW;
        float pitch = Float.isNaN(HybridConfig.TEST_PITCH) ? targetPitch : HybridConfig.TEST_PITCH;
        double prevX = player.getX();
        double prevY = player.getY();
        double prevZ = player.getZ();
        double teleportDist = Math.hypot(Math.hypot(targetX - prevX, targetY - prevY), targetZ - prevZ);
        if (player.level().dimension() != Level.OVERWORLD) {
            player.teleportTo(level, targetX, targetY, targetZ, Set.of(), yaw, pitch, false);
        } else {
            player.connection.teleport(targetX, targetY, targetZ, yaw, pitch);
        }
        level.getChunkSource().move(player);
        farTeleportPending = (teleportDist > 48.0);
        sceneBuilt = true;
        Initializer.LOGGER.info("[HybridBench] Scene '{}' prepared at ({}, {}, {}), yaw={}, pitch={}, dayTime={}, farTp={}",
                scene, targetX, targetY, targetZ, yaw, pitch, lockedDayTime, farTeleportPending);
    }

    private static void setupHallScene(ServerLevel level, ServerPlayer player) {
        final int minX = -19, maxX = 19;
        final int minY = 110, maxY = 119;
        final int minZ = -19, maxZ = 19;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState deepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY);
                    if (isFloor) {
                        boolean stripe = ((x + z) & 3) == 0;
                        level.setBlock(pos, stripe ? deepslate : stoneBricks, 2);
                    } else if (isRoof || isWall) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Two 2x8x2 stone-brick pillars in mid-hall casting shadows toward the 34m far wall.
        buildPillar(level, -5, 2, minY + 1, maxY - 1, stoneBricks);
        buildPillar(level, 5, 2, minY + 1, maxY - 1, stoneBricks);

        // Distant glowstone & sea lanterns on far wall (~33m away) and side walls (~25m away).
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        BlockState seaLantern = Blocks.SEA_LANTERN.defaultBlockState();
        level.setBlock(new BlockPos(-12, 114, 18), glowstone, 2);
        level.setBlock(new BlockPos(-12, 115, 18), glowstone, 2);
        level.setBlock(new BlockPos(0, 114, 18), seaLantern, 2);
        level.setBlock(new BlockPos(12, 114, 18), glowstone, 2);
        level.setBlock(new BlockPos(12, 115, 18), glowstone, 2);
        level.setBlock(new BlockPos(-18, 114, 8), glowstone, 2);
        level.setBlock(new BlockPos(18, 114, 8), seaLantern, 2);
        // Side-front key light so pillars cast clear shadows across the hall floor and far wall.
        level.setBlock(new BlockPos(-13, 114, -4), glowstone, 2);
        level.setBlock(new BlockPos(-13, 115, -4), glowstone, 2);

        targetX = 0.5;
        targetY = 112.0;
        targetZ = -15.0;
        targetYaw = 0.0f;
        targetPitch = 2.0f;
        lockedDayTime = 18000L;
    }

    private static void setupSunroomScene(ServerLevel level, ServerPlayer player) {
        // 24x9x24 stone-brick room with a large sunlit east doorway/window (+X) onto a bright sandstone floor
        // and zero emissive lights, testing pure sunlit multi-bounce GI onto shaded indoor walls & ceiling.
        final int minX = -12, maxX = 12;
        final int minY = 110, maxY = 118;
        final int minZ = -12, maxZ = 12;

        for (int cz = -2; cz <= 3; cz++) {
            for (int cx = -2; cx <= 3; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState sandstone = Blocks.SMOOTH_SANDSTONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY);
                    // Sunlit 8x6 opening on +X wall (morning sun at dayTime=1500 shines from +X onto sandstone floor)
                    boolean isOpening = (x == maxX && z >= -2 && z <= 6 && y >= minY + 1 && y <= minY + 6);
                    if (isOpening) {
                        level.setBlock(pos, air, 2);
                    } else if (isFloor) {
                        level.setBlock(pos, sandstone, 2);
                    } else if (isRoof || isWall) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }
        // Clear exterior directly outside the +X opening so morning sun enters unobstructed
        for (int y = minY; y <= maxY + 10; y++) {
            for (int z = -12; z <= 14; z++) {
                for (int x = maxX + 1; x <= maxX + 24; x++) {
                    level.setBlock(pos.set(x, y, z), (y == minY) ? sandstone : air, 2);
                }
            }
        }

        targetX = -9.0;
        targetY = 112.5;
        targetZ = -9.0;
        targetYaw = -40.0f;
        targetPitch = 0.0f;
        lockedDayTime = 1500L;
    }

    private static void setupCaveScene(ServerLevel level, ServerPlayer player, boolean farView) {
        clearBenchWeather(level);
        // 30x14x30 natural stone & dirt cave with a 4x4 roof skylight shaft at dayTime=4500.
        // Also places glowstone directly behind the 1-block-thick back wall (+Z) to verify 0 light leaks.
        final int minX = -15, maxX = 12;
        final int minY = 104, maxY = 117;
        final int minZ = -16, maxZ = 12;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState deepslate = Blocks.DEEPSLATE.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY + 24; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean inShaft = (x >= -2 && x <= 1 && z >= 2 && z <= 5 && y >= maxY);
                    if (y > maxY) {
                        level.setBlock(pos, air, 2);
                        continue;
                    }
                    boolean isWall = (x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean isFloor = (y == minY);
                    boolean isRoof = (y == maxY && !inShaft);
                    // Stepped natural stone/dirt cave ledge: upper sunlit stone blocks + shaded lower/adjacent stone & dirt 1-2m away
                    boolean isUpperLedge = (x >= -11 && x <= -5 && z >= -2 && z <= 5 && y <= minY + 6);
                    boolean isLowerStep = (x >= -4 && x <= -2 && z >= -3 && z <= 5 && y <= minY + 2);
                    boolean isSideStep = (x >= -11 && x <= -5 && z >= -5 && z <= -3 && y <= minY + 4);
                    if (inShaft) {
                        level.setBlock(pos, air, 2);
                    } else if (isUpperLedge) {
                        level.setBlock(pos, (y >= minY + 4) ? stone : dirt, 2);
                    } else if (isLowerStep || isSideStep) {
                        level.setBlock(pos, (y >= minY + 2) ? stone : dirt, 2);
                    } else if (isFloor) {
                        level.setBlock(pos, ((x + z) & 2) == 0 ? dirt : deepslate, 2);
                    } else if (isRoof || isWall) {
                        boolean dirtPatch = (((x * 3 + y * 5 + z * 7) & 7) == 0);
                        level.setBlock(pos, dirtPatch ? dirt : stone, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Place bright glowstone directly behind the 1-block-thick back wall (z = maxZ + 1) to test 0% wall leak
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        for (int y = minY + 2; y <= minY + 5; y++) {
            for (int x = -8; x <= -4; x++) {
                level.setBlock(pos.set(x, y, maxZ + 1), glowstone, 2);
            }
        }

        // Discard any stray entities/dropped emissive items (e.g. lanterns/torches from prior scenes) inside the cave
        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 4, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        if (farView) {
            targetX = 9.0;
            targetY = 107.0;
            targetZ = -13.0;
            targetYaw = 42.0f;
            targetPitch = 4.0f;
        } else {
            targetX = 5.5;
            targetY = 107.0;
            targetZ = -6.0;
            targetYaw = 50.0f;
            targetPitch = 4.0f;
        }
        lockedDayTime = 4500L;
    }

    private static void setupShowcaseScene(ServerLevel level, ServerPlayer player, boolean underwater) {
        clearBenchWeather(level);
        final int minX = -14, maxX = 14;
        final int minY = 108, maxY = 120;
        final int minZ = -14, maxZ = 14;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState smoothStone = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();

        // Clear existing non-player mobs in box so repeated runs don't duplicate zombies/spiders
        for (Mob mob : level.getEntitiesOfClass(Mob.class, new AABB(minX - 4, minY - 4, minZ - 4, maxX + 4, maxY + 8, maxZ + 4))) {
            mob.discard();
        }

        for (int y = minY; y <= maxY + 12; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    if (y > maxY) {
                        level.setBlock(pos, air, 2);
                        continue;
                    }
                    // Water pool on the right side (x in [3, 10], z in [-5, 4], y in [minY+1, minY+3])
                    boolean inPool = (x >= 3 && x <= 10 && z >= -5 && z <= 4 && y >= minY + 1 && y <= minY + 3);
                    boolean isPoolFloor = (x >= 2 && x <= 11 && z >= -6 && z <= 5 && y == minY);
                    if (y == minY) {
                        level.setBlock(pos, isPoolFloor ? smoothStone : (((x + z) & 1) == 0 ? stoneBricks : smoothStone), 2);
                    } else if (inPool) {
                        level.setBlock(pos, water, 2);
                    } else if (z == maxZ && y <= minY + 6) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else if (x == minX && y <= minY + 6) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Pool rim & underwater sea lanterns
        for (int z = -6; z <= 5; z++) {
            for (int x = 2; x <= 11; x++) {
                boolean rim = (x == 2 || x == 11 || z == -6 || z == 5);
                if (rim) {
                    level.setBlock(pos.set(x, minY + 1, z), stoneBricks, 2);
                    level.setBlock(pos.set(x, minY + 2, z), stoneBricks, 2);
                    level.setBlock(pos.set(x, minY + 3, z), stoneBricks, 2);
                }
            }
        }
        level.setBlock(pos.set(5, minY, -2), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(8, minY, 1), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(6, minY, 2), Blocks.GLOWSTONE.defaultBlockState(), 2);

        // Emissive wall showcase on left-back (13+ distinct emitters close together to stress LightGrid 15 + AgX + Bloom)
        BlockState[] emitters = new BlockState[] {
                Blocks.SEA_LANTERN.defaultBlockState(),
                Blocks.GLOWSTONE.defaultBlockState(),
                Blocks.OCHRE_FROGLIGHT.defaultBlockState(),
                Blocks.VERDANT_FROGLIGHT.defaultBlockState(),
                Blocks.PEARLESCENT_FROGLIGHT.defaultBlockState(),
                Blocks.CRYING_OBSIDIAN.defaultBlockState(),
                Blocks.MAGMA_BLOCK.defaultBlockState(),
                Blocks.JACK_O_LANTERN.defaultBlockState(),
                Blocks.REDSTONE_LAMP.defaultBlockState().setValue(RedstoneLampBlock.LIT, true),
                Blocks.SHROOMLIGHT.defaultBlockState()
        };
        for (int i = 0; i < emitters.length; i++) {
            int ex = -12 + i;
            int ey = minY + 2 + ((i & 1) * 2);
            level.setBlock(pos.set(ex, ey, maxZ - 1), emitters[i], 2);
        }
        // Additional torches / soul lanterns / end rods for LightGrid 15 density
        BlockState wallTorchNorth = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.NORTH);
        level.setBlock(pos.set(-11, minY + 3, maxZ - 2), wallTorchNorth, 2);
        level.setBlock(pos.set(-9, minY + 3, maxZ - 2), Blocks.SOUL_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(-7, minY + 3, maxZ - 2), Blocks.END_ROD.defaultBlockState(), 2);
        level.setBlock(pos.set(-5, minY + 1, maxZ - 2), Blocks.SOUL_CAMPFIRE.defaultBlockState(), 2);
        level.setBlock(pos.set(-4, minY + 2, maxZ - 2), Blocks.LANTERN.defaultBlockState(), 2);

        // Nether portal (3x4 interior) on back-center (x in [-1, 1], y in [minY+2..minY+5], z = 9)
        BlockState obsidian = Blocks.OBSIDIAN.defaultBlockState();
        BlockState portal = Blocks.NETHER_PORTAL.defaultBlockState().setValue(NetherPortalBlock.AXIS, Direction.Axis.X);
        for (int y = minY + 1; y <= minY + 6; y++) {
            for (int x = -2; x <= 2; x++) {
                boolean frame = (x == -2 || x == 2 || y == minY + 1 || y == minY + 6);
                if (frame) {
                    level.setBlock(pos.set(x, y, 9), obsidian, 2);
                }
            }
        }
        for (int y = minY + 2; y <= minY + 5; y++) {
            for (int x = -1; x <= 1; x++) {
                level.setBlock(pos.set(x, y, 9), portal, 18);
            }
        }

        // Stained glass wall in front of the Nether portal (z = 6) + overhead colored stained glass canopy
        level.setBlock(pos.set(-1, minY + 2, 6), Blocks.RED_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 2, 6), Blocks.BLUE_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(1, minY + 2, 6), Blocks.LIME_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, minY + 3, 6), Blocks.MAGENTA_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 3, 6), Blocks.CYAN_STAINED_GLASS.defaultBlockState(), 2);
        level.setBlock(pos.set(1, minY + 3, 6), Blocks.YELLOW_STAINED_GLASS.defaultBlockState(), 2);

        // Overhead colored glass canopy casting colored sun shadows onto the courtyard
        for (int x = -7; x <= -2; x++) {
            for (int z = 0; z <= 3; z++) {
                BlockState glass = (x < -5) ? Blocks.RED_STAINED_GLASS.defaultBlockState()
                        : ((x < -3) ? Blocks.BLUE_STAINED_GLASS.defaultBlockState() : Blocks.LIME_STAINED_GLASS.defaultBlockState());
                level.setBlock(pos.set(x, minY + 7, z), glass, 2);
            }
        }

        // Ice, Slime, Honey blocks on sunlit clean stone in front-center
        level.setBlock(pos.set(-2, minY + 1, -2), Blocks.SLIME_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, minY + 1, -2), Blocks.HONEY_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 1, -2), Blocks.ICE.defaultBlockState(), 2);
        level.setBlock(pos.set(0, minY + 2, -2), Blocks.ICE.defaultBlockState(), 2);

        // Spawn Zombie (with helmet so it doesn't burn) and Spider
        Mob zombie = EntityType.ZOMBIE.create(level, EntitySpawnReason.COMMAND);
        if (zombie != null) {
            zombie.setPos(-4.5, minY + 1.0, -1.5);
            zombie.setYRot(170.0f);
            zombie.setYHeadRot(170.0f);
            zombie.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.IRON_HELMET));
            zombie.setNoAi(true);
            zombie.setPersistenceRequired();
            zombie.setInvulnerable(true);
            zombie.setRemainingFireTicks(0);
            level.addFreshEntity(zombie);
        }
        Mob spider = EntityType.SPIDER.create(level, EntitySpawnReason.COMMAND);
        if (spider != null) {
            spider.setPos(-6.5, minY + 1.0, 2.5);
            spider.setYRot(165.0f);
            spider.setYHeadRot(165.0f);
            spider.setNoAi(true);
            spider.setPersistenceRequired();
            spider.setInvulnerable(true);
            level.addFreshEntity(spider);
        }

        if (underwater) {
            targetX = 6.5;
            targetY = minY + 2.1;
            targetZ = -4.0;
            targetYaw = 0.0f;
            targetPitch = 14.0f;
            lockedDayTime = 4500L;
        } else {
            targetX = -1.5;
            targetY = minY + 4.2;
            targetZ = -9.5;
            targetYaw = -8.0f;
            targetPitch = 16.0f;
            lockedDayTime = 4500L;
        }
    }

    private static void setupPartialScene(ServerLevel level, ServerPlayer player) {
        final int minX = -12, maxX = 12;
        final int minY = 110, maxY = 118;
        final int minZ = -12, maxZ = 12;

        for (int cz = -2; cz <= 2; cz++) {
            for (int cx = -2; cx <= 2; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState smoothStone = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY + 12; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    if (y == minY) {
                        level.setBlock(pos, ((x + z) & 1) == 0 ? stoneBricks : smoothStone, 2);
                    } else if (z == maxZ && y <= minY + 5) {
                        // Back wall to mount wall torches cleanly
                        level.setBlock(pos, stoneBricks, 2);
                    } else if (x >= 2 && z >= -2 && y == minY + 6) {
                        // Overhang on the right (+X) half so both sunlit and shaded partial blocks appear
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Wall torches mounted on back wall (facing NORTH = -Z toward camera)
        BlockState wallTorchNorth = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.NORTH);
        level.setBlock(pos.set(-5, minY + 3, maxZ - 1), wallTorchNorth, 2);
        level.setBlock(pos.set(5, minY + 3, maxZ - 1), wallTorchNorth, 2);

        // Floor torch and hanging/standing lanterns
        level.setBlock(pos.set(0, minY + 1, 2), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(4, minY + 1, 1), Blocks.LANTERN.defaultBlockState(), 2);

        // 1-layer snow strips near torch & sunlight
        BlockState snow1 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        for (int x = -7; x <= -2; x++) {
            for (int z = -2; z <= 3; z++) {
                level.setBlock(pos.set(x, minY + 1, z), snow1, 2);
            }
        }
        for (int x = 2; x <= 6; x++) {
            level.setBlock(pos.set(x, minY + 1, 3), snow1, 2);
        }

        // Oak fences, slabs, stairs, and carpet
        BlockState fence = Blocks.OAK_FENCE.defaultBlockState();
        for (int x = -6; x <= 6; x += 2) {
            level.setBlock(pos.set(x, minY + 1, 5), fence, 2);
            level.setBlock(pos.set(x, minY + 2, 5), fence, 2);
        }
        BlockState bottomSlab = Blocks.STONE_BRICK_SLAB.defaultBlockState().setValue(SlabBlock.TYPE, SlabType.BOTTOM);
        BlockState topSlab = Blocks.STONE_BRICK_SLAB.defaultBlockState().setValue(SlabBlock.TYPE, SlabType.TOP);
        BlockState stairNorth = Blocks.STONE_BRICK_STAIRS.defaultBlockState().setValue(StairBlock.FACING, Direction.SOUTH);
        for (int x = -3; x <= 3; x++) {
            level.setBlock(pos.set(x, minY + 1, -1), bottomSlab, 2);
            level.setBlock(pos.set(x, minY + 2, 8), topSlab, 2);
        }
        for (int x = -2; x <= 2; x++) {
            level.setBlock(pos.set(x, minY + 1, 7), stairNorth, 2);
        }
        level.setBlock(pos.set(2, minY + 1, 0), Blocks.WHITE_CARPET.defaultBlockState(), 2);
        level.setBlock(pos.set(3, minY + 1, 0), Blocks.WHITE_CARPET.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = minY + 3.2;
        targetZ = -7.5;
        targetYaw = 0.0f;
        targetPitch = 15.0f;
        lockedDayTime = 3500L;
    }

    private static void setupCaveLeakScene(ServerLevel level, ServerPlayer player) {
        setupCaveScene(level, player, true);
        // Stand in open cave air at z=7.5 (past the z<=5 ledge) aiming straight at the 1-block stone back wall (z=12)
        // directly in front of the hidden 4x4 glowstone cluster at z=13.
        targetX = -5.5;
        targetY = 107.5;
        targetZ = 7.5;
        targetYaw = 0.0f;
        targetPitch = 0.0f;
        lockedDayTime = 4500L;
    }

    private static void setupCaveSealedScene(ServerLevel level, ServerPlayer player) {
        // 100% enclosed 0-lux deep chamber at Y = 16 during noon thunderstorm (rain=1, thunder=1)
        // with zero interior lights to verify 0% sky/atmosphere/wetness/puddle-sparkle/dynamic-fog leak.
        applyCloudOverrides(-1.0f, -1.0f, -1.0f, -1);
        float effRain = HybridConfig.TEST_RAIN >= 0.0f ? HybridConfig.TEST_RAIN : 1.0f;
        float effThunder = HybridConfig.TEST_THUNDER >= 0.0f ? HybridConfig.TEST_THUNDER : 1.0f;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        level.setWeatherParameters(0, 12000, effRain > 0.01f, effThunder > 0.01f);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        final int minX = -10, maxX = 10;
        final int minY = 13, maxY = 23;
        final int minZ = -10, maxZ = 10;
        for (int cz = -1; cz <= 1; cz++) {
            for (int cx = -1; cx <= 1; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState deepslate = Blocks.DEEPSLATE.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState polishedDeepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState ironBlock = Blocks.IRON_BLOCK.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        // 2-block-thick solid enclosure around interior [-8..8] x [15..21] x [-8..8]
        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1 && Math.abs(x) <= 7 && Math.abs(z) <= 7) {
                        // Mix matte, polished, and metallic floor strips to catch any leaked wetness/env specular.
                        BlockState floorBlock = (x >= -2 && x <= 0) ? polishedDeepslate
                                : ((x >= 1 && x <= 3) ? ironBlock : deepslate);
                        level.setBlock(pos.set(x, y, z), floorBlock, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), (((x + y + z) & 1) == 0) ? deepslate : stone, 2);
                    }
                }
            }
        }

        // Clear any stray entities/mobs/dropped items (e.g. spiders with glowing red eyes) inside the 0-lux chamber
        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        targetX = 0.5;
        targetY = 16.5;
        targetZ = -5.5;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 6000L;
    }

    private static void setupShiftedPanelScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        // Dark enclosed chamber with directional wall/ceiling emissive panels and lit furnaces
        // to verify face-local emission centroids, forward hemisphere falloff, and dark backfaces.
        final int minX = -10, maxX = 10;
        final int minY = 110, maxY = 118;
        final int minZ = -10, maxZ = 10;

        for (int cz = -1; cz <= 1; cz++) {
            for (int cx = -1; cx <= 1; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState deepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean shell = (x == minX || x == maxX || y == minY || y == maxY || z == minZ || z == maxZ);
                    if (shell) {
                        level.setBlock(pos.set(x, y, z), (y == minY) ? deepslate : stoneBricks, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }

        // Center divider wall (x = 0, z in [1..9], y in [minY+1..maxY-1]) separating left/right emitter bays
        for (int y = minY + 1; y <= maxY - 1; y++) {
            for (int z = 1; z <= 9; z++) {
                level.setBlock(pos.set(0, y, z), stoneBricks, 2);
            }
        }

        // Left bay: lit furnace facing NORTH (-Z toward camera) on back wall + lit smoker facing EAST on left wall
        BlockState litFurnaceNorth = Blocks.FURNACE.defaultBlockState()
                .setValue(AbstractFurnaceBlock.FACING, Direction.NORTH)
                .setValue(AbstractFurnaceBlock.LIT, true);
        BlockState litSmokerEast = Blocks.SMOKER.defaultBlockState()
                .setValue(AbstractFurnaceBlock.FACING, Direction.EAST)
                .setValue(AbstractFurnaceBlock.LIT, true);
        level.setBlock(pos.set(-4, minY + 2, maxZ - 1), litFurnaceNorth, 2);
        level.setBlock(pos.set(minX + 1, minY + 2, 4), litSmokerEast, 2);

        // Right bay: lit furnace facing SOUTH (away from camera, backface should stay dark!) + blast furnace facing WEST
        BlockState litFurnaceSouth = Blocks.FURNACE.defaultBlockState()
                .setValue(AbstractFurnaceBlock.FACING, Direction.SOUTH)
                .setValue(AbstractFurnaceBlock.LIT, true);
        BlockState litBlastWest = Blocks.BLAST_FURNACE.defaultBlockState()
                .setValue(AbstractFurnaceBlock.FACING, Direction.WEST)
                .setValue(AbstractFurnaceBlock.LIT, true);
        level.setBlock(pos.set(4, minY + 2, 5), litFurnaceSouth, 2);
        level.setBlock(pos.set(maxX - 1, minY + 2, 4), litBlastWest, 2);

        // Thin directional wall & ceiling emissive panels (glow lichen flush on back wall and ceiling)
        BlockState lichenSouth = Blocks.GLOW_LICHEN.defaultBlockState()
                .setValue(MultifaceBlock.getFaceProperty(Direction.SOUTH), true);
        BlockState lichenUp = Blocks.GLOW_LICHEN.defaultBlockState()
                .setValue(MultifaceBlock.getFaceProperty(Direction.UP), true);
        for (int x = -6; x <= -2; x++) {
            level.setBlock(pos.set(x, minY + 5, maxZ - 1), lichenSouth, 2);
        }
        for (int x = 3; x <= 6; x++) {
            level.setBlock(pos.set(x, maxY - 1, 3), lichenUp, 2);
        }

        // Directional ceiling end rods & hanging lantern
        BlockState endRodDown = Blocks.END_ROD.defaultBlockState()
                .setValue(DirectionalBlock.FACING, Direction.DOWN);
        level.setBlock(pos.set(-4, maxY - 1, 2), endRodDown, 2);
        level.setBlock(pos.set(5, maxY - 1, 2),
                Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true), 2);

        targetX = 0.5;
        targetY = minY + 2.5;
        targetZ = -7.5;
        targetYaw = 0.0f;
        targetPitch = 4.0f;
        lockedDayTime = 18000L;
    }

    private static void setupSpecularSuiteScene(ServerLevel level, ServerPlayer player) {
        // Outdoor specular & reflection regression suite: smooth/rough metals, polished stone,
        // water pool, stained glass backed by an opaque wall, rain puddles, thin bars/flowers, and distant torches.
        applyCloudOverrides(0.45f, 0.30f, 10.0f, -1);
        float effRain = HybridConfig.TEST_RAIN >= 0.0f ? HybridConfig.TEST_RAIN : 0.85f;
        float effThunder = HybridConfig.TEST_THUNDER >= 0.0f ? HybridConfig.TEST_THUNDER : 0.0f;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        level.setWeatherParameters(0, 12000, effRain > 0.01f, effThunder > 0.01f);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        final int minX = -16, maxX = 16;
        final int floorY = 116;
        final int minZ = -14, maxZ = 24;

        for (int cz = -1; cz <= 2; cz++) {
            for (int cx = -1; cx <= 1; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState polishedDeepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState polishedGranite = Blocks.POLISHED_GRANITE.defaultBlockState();
        BlockState polishedDiorite = Blocks.POLISHED_DIORITE.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                for (int y = floorY; y <= floorY + 18; y++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
                boolean inPool = (x >= 2 && x <= 10 && z >= 0 && z <= 9);
                if (inPool) {
                    level.setBlock(pos.set(x, floorY - 3, z), polishedDeepslate, 2);
                    level.setBlock(pos.set(x, floorY - 2, z), water, 2);
                    level.setBlock(pos.set(x, floorY - 1, z), water, 2);
                } else {
                    BlockState tile = (((x + z) & 1) == 0) ? stoneBricks : polishedDeepslate;
                    level.setBlock(pos.set(x, floorY - 1, z), tile, 2);
                }
            }
        }

        // Underwater accents in pool
        level.setBlock(pos.set(4, floorY - 3, 4), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(8, floorY - 3, 6), Blocks.SEA_LANTERN.defaultBlockState(), 2);

        // Metal & polished stone material showcase gallery on left (-X) side
        BlockState[] gallery = {
                Blocks.IRON_BLOCK.defaultBlockState(),
                Blocks.GOLD_BLOCK.defaultBlockState(),
                Blocks.COPPER_BLOCK.defaultBlockState(),
                Blocks.EXPOSED_COPPER.defaultBlockState(),
                Blocks.WEATHERED_COPPER.defaultBlockState(),
                Blocks.NETHERITE_BLOCK.defaultBlockState(),
                polishedGranite,
                polishedDiorite,
                Blocks.POLISHED_ANDESITE.defaultBlockState()
        };
        for (int i = 0; i < gallery.length; i++) {
            int gx = -10 + i;
            for (int dy = 0; dy < 3; dy++) {
                level.setBlock(pos.set(gx, floorY + dy, 4), gallery[i], 2);
            }
            // Floor strip in front for grazing reflections
            level.setBlock(pos.set(gx, floorY - 1, 2), gallery[i], 2);
            level.setBlock(pos.set(gx, floorY - 1, 3), gallery[i], 2);
        }

        // Stained glass wall directly against an opaque backing wall (z = 11 backed by stone at z = 12)
        BlockState[] stainedGlass = {
                Blocks.RED_STAINED_GLASS.defaultBlockState(),
                Blocks.BLUE_STAINED_GLASS.defaultBlockState(),
                Blocks.LIME_STAINED_GLASS.defaultBlockState(),
                Blocks.CYAN_STAINED_GLASS.defaultBlockState()
        };
        for (int x = -6; x <= 6; x++) {
            for (int dy = 0; dy < 4; dy++) {
                level.setBlock(pos.set(x, floorY + dy, 12), stoneBricks, 2);
                if (x >= -4 && x <= 3 && dy < 3) {
                    level.setBlock(pos.set(x, floorY + dy, 11), stainedGlass[(x + 4) & 3], 2);
                }
            }
        }

        // Thin alpha-tested / fine geometry near puddles (iron bars + flowers on grass pad)
        for (int x = -3; x <= 0; x++) {
            level.setBlock(pos.set(x, floorY, 6), Blocks.IRON_BARS.defaultBlockState(), 2);
            level.setBlock(pos.set(x, floorY + 1, 6), Blocks.IRON_BARS.defaultBlockState(), 2);
        }
        level.setBlock(pos.set(-2, floorY - 1, 1), Blocks.GRASS_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(-2, floorY, 1), Blocks.POPPY.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, floorY - 1, 1), Blocks.GRASS_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, floorY, 1), Blocks.DANDELION.defaultBlockState(), 2);

        // Distant small torches on stone posts (18..22m away) for temporal specular stability
        int[][] torchPosts = {{-8, 18}, {0, 20}, {8, 18}, {-4, 22}, {4, 22}};
        for (int[] tp : torchPosts) {
            level.setBlock(pos.set(tp[0], floorY, tp[1]), stoneBricks, 2);
            level.setBlock(pos.set(tp[0], floorY + 1, tp[1]), stoneBricks, 2);
            level.setBlock(pos.set(tp[0], floorY + 2, tp[1]), Blocks.TORCH.defaultBlockState(), 2);
        }

        targetX = 0.0;
        targetY = floorY + 2.4;
        targetZ = -6.5;
        targetYaw = 0.0f;
        targetPitch = 14.0f;
        lockedDayTime = 3500L;
    }

    private static void setupWaterOpticsTransitionScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        // Deep sunlit water basin framing the air/water boundary, Beer-Lambert absorption depth,
        // and the ~48.6-degree underwater Snell's window total-internal-reflection cone overhead.
        final int minX = -14, maxX = 14;
        final int floorY = 108;
        final int waterTopY = 114;
        final int minZ = -14, maxZ = 14;

        for (int cz = -1; cz <= 1; cz++) {
            for (int cx = -1; cx <= 1; cx++) {
                level.getChunk(cx, cz);
            }
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState sandstone = Blocks.SMOOTH_SANDSTONE.defaultBlockState();
        BlockState prismarine = Blocks.PRISMARINE_BRICKS.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();

        for (int y = floorY; y <= waterTopY + 12; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    pos.set(x, y, z);
                    boolean rim = (x == minX || x == maxX || z == minZ || z == maxZ);
                    if (y == floorY) {
                        level.setBlock(pos, (((x + z) & 2) == 0) ? sandstone : prismarine, 2);
                    } else if (y <= waterTopY) {
                        level.setBlock(pos, rim ? stoneBricks : water, 2);
                    } else if (y == waterTopY + 1 && rim) {
                        level.setBlock(pos, stoneBricks, 2);
                    } else {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Stepped half-submerged sandstone pier crossing the air/water boundary + underwater sea lanterns
        for (int y = floorY + 1; y <= waterTopY + 2; y++) {
            for (int x = -2; x <= 2; x++) {
                level.setBlock(pos.set(x, y, 8), (y <= waterTopY) ? prismarine : sandstone, 2);
            }
        }
        level.setBlock(pos.set(-3, floorY, 3), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(3, floorY, 3), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(0, floorY, 6), Blocks.GLOWSTONE.defaultBlockState(), 2);

        // Camera slightly beneath water surface looking upward at -24 deg to capture Snell's window + surface boundary
        targetX = 0.5;
        targetY = waterTopY - 0.85;
        targetZ = -2.5;
        targetYaw = 0.0f;
        targetPitch = -24.0f;
        lockedDayTime = 4500L;
    }

    private static void buildPillar(ServerLevel level, int x0, int z0, int y0, int y1, BlockState state) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int y = y0; y <= y1; y++) {
            for (int dz = 0; dz < 2; dz++) {
                for (int dx = 0; dx < 2; dx++) {
                    level.setBlock(pos.set(x0 + dx, y, z0 + dz), state, 2);
                }
            }
        }
    }

    private static void setupNightScene(ServerLevel level, ServerPlayer player) {
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max((int) Math.floor(player.getY()),
                level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        clearHeadroom(level, bx, camSurfaceY, bz);

        // Place distant emissive light beacons 22m, 30m, 38m along +Z so LightGrid & ReSTIR DI illuminate trees/ground.
        placeLightPost(level, bx - 5, bz + 22, Blocks.GLOWSTONE.defaultBlockState());
        placeLightPost(level, bx + 5, bz + 30, Blocks.SEA_LANTERN.defaultBlockState());
        placeLightPost(level, bx, bz + 38, Blocks.GLOWSTONE.defaultBlockState());

        targetX = bx + 0.5;
        targetY = camSurfaceY + 2.5;
        targetZ = bz + 0.5;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 18000L;
    }

    private static void placeLightPost(ServerLevel level, int x, int z, BlockState lightBlock) {
        level.getChunk(x >> 4, z >> 4);
        int y = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x, z);
        if (y <= level.getMinY() + 1) {
            y = 64;
        }
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        level.setBlock(new BlockPos(x, y, z), cobble, 2);
        level.setBlock(new BlockPos(x, y + 1, z), cobble, 2);
        level.setBlock(new BlockPos(x, y + 2, z), lightBlock, 2);
        level.setBlock(new BlockPos(x, y + 3, z), lightBlock, 2);
    }

    private static void setupRainCourtyardScene(ServerLevel level, float rainLevel, float thunderLevel,
                                                boolean shelterCamera, long dayTime) {
        final int minX = -18, maxX = 18;
        final int minZ = -18, maxZ = 18;
        final int clearMinX = Math.min(minX, -26), clearMaxX = Math.max(maxX, 26);
        final int clearMinZ = Math.min(minZ, -26), clearMaxZ = Math.max(maxZ, 26);
        final int floorY = 120;
        final int clearTopY = Math.max(floorY + 68, 192);

        ensureChunksLoaded(level, clearMinX, clearMaxX, clearMinZ, clearMaxZ);

        float effRain = HybridConfig.TEST_RAIN >= 0.0f ? HybridConfig.TEST_RAIN : rainLevel;
        float effThunder = HybridConfig.TEST_THUNDER >= 0.0f ? HybridConfig.TEST_THUNDER : thunderLevel;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        level.setWeatherParameters(0, 12000, effRain > 0.01f, effThunder > 0.01f);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stoneBrick = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState darkStone = Blocks.DEEPSLATE_TILES.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState log = Blocks.OAK_LOG.defaultBlockState();
        BlockState leaves = Blocks.OAK_LEAVES.defaultBlockState();
        BlockState lantern = Blocks.LANTERN.defaultBlockState();
        BlockState glow = Blocks.GLOWSTONE.defaultBlockState();

        // Clear any leftover elevated structures from earlier scenes (e.g. gp_mountain_peak at
        // y=144..185, radius=26) so skylight & precipitation reach the courtyard unobstructed.
        for (int z = clearMinZ; z <= clearMaxZ; z++) {
            for (int x = clearMinX; x <= clearMaxX; x++) {
                for (int y = floorY; y <= clearTopY; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Build base floor + shallow water pool across courtyard.
        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                boolean inner = Math.abs(x) <= 13 && Math.abs(z) <= 13;
                boolean isPool = (x >= -4 && x <= 4 && z >= 2 && z <= 9);
                boolean border = (Math.abs(x) == 13 || Math.abs(z) == 13) && inner;
                if (isPool) {
                    level.setBlock(pos.set(x, floorY - 2, z), darkStone, 2);
                    level.setBlock(pos.set(x, floorY - 1, z), water, 2);
                } else if (border) {
                    level.setBlock(pos.set(x, floorY - 1, z), darkStone, 2);
                } else if (inner) {
                    level.setBlock(pos.set(x, floorY - 1, z), ((x + z) & 1) == 0 ? stoneBrick : cobble, 2);
                } else {
                    level.setBlock(pos.set(x, floorY - 1, z), grass, 2);
                }
            }
        }

        // Open-front stone pavilion & wide porch overhang (south side: z = -12..-5).
        for (int z = -12; z <= -5; z++) {
            for (int x = -6; x <= 6; x++) {
                level.setBlock(pos.set(x, floorY + 4, z), darkStone, 2);
                boolean backWall = (z == -12 && Math.abs(x) <= 6);
                boolean sideWall = (Math.abs(x) == 6 && z <= -7);
                if (backWall || sideWall) {
                    for (int y = floorY; y <= floorY + 3; y++) {
                        level.setBlock(pos.set(x, y, z), stoneBrick, 2);
                    }
                }
            }
        }
        // Corner pillars at porch edge
        for (int y = floorY; y <= floorY + 3; y++) {
            level.setBlock(pos.set(-6, y, -5), stoneBrick, 2);
            level.setBlock(pos.set(6, y, -5), stoneBrick, 2);
        }

        // Two oak trees framing the courtyard for under-tree occlusion & depth layering.
        int[][] trees = {{-10, 5}, {10, 6}, {-8, 12}, {9, 13}};
        for (int[] tree : trees) {
            int tx = tree[0], tz = tree[1];
            for (int y = floorY; y <= floorY + 5; y++) {
                level.setBlock(pos.set(tx, y, tz), log, 2);
            }
            for (int dy = 4; dy <= 7; dy++) {
                int r = (dy == 7) ? 1 : (dy == 6 ? 2 : 3);
                for (int dz = -r; dz <= r; dz++) {
                    for (int dx = -r; dx <= r; dx++) {
                        if (dx * dx + dz * dz <= r * r + 1) {
                            level.setBlock(pos.set(tx + dx, floorY + dy, tz + dz), leaves, 2);
                        }
                    }
                }
            }
        }

        // Warm lantern posts around pool and pavilion so LightGrid rain illumination pops.
        int[][] posts = {{-5, 1}, {5, 1}, {-5, 10}, {5, 10}, {-4, -4}, {4, -4}};
        for (int[] p : posts) {
            level.setBlock(pos.set(p[0], floorY, p[1]), cobble, 2);
            level.setBlock(pos.set(p[0], floorY + 1, p[1]), cobble, 2);
            level.setBlock(pos.set(p[0], floorY + 2, p[1]), lantern, 2);
        }
        // Subtle recessed warm glowstone inside pavilion back wall
        level.setBlock(pos.set(0, floorY + 2, -12), glow, 2);

        if (shelterCamera) {
            // Stand well inside the pavilion looking straight out across the rainy courtyard & trees.
            targetX = 0.5;
            targetY = floorY + 1.9;
            targetZ = -9.5;
            targetYaw = 0.0f;
            targetPitch = 4.0f;
        } else {
            // Open courtyard view framing rain against dark trees, stone walls, water pool & lanterns.
            targetX = 0.5;
            targetY = floorY + 2.4;
            targetZ = -4.2;
            targetYaw = 0.0f;
            targetPitch = 6.0f;
        }
        lockedDayTime = dayTime;
    }

    private static void clearBenchWeather(ServerLevel level) {
        applyCloudOverrides(-1.0f, -1.0f, -1.0f, -1);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : 0.0f;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : 0.0f;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);
    }

    private static void setupForestScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max((int) Math.floor(player.getY()),
                level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + 12.0;
        targetZ = bz + 0.5;
        targetYaw = 15.0f;
        targetPitch = 14.0f;
        lockedDayTime = 2500L;
    }

    private static void applyCloudOverrides(float coverage, float cloudType, float windSpeed, int moonPhase) {
        activeSceneCloudCoverage = (HybridConfig.TEST_CLOUD_COVERAGE >= 0.0f) ? HybridConfig.TEST_CLOUD_COVERAGE : coverage;
        activeSceneCloudType = (HybridConfig.TEST_CLOUD_TYPE >= 0.0f) ? HybridConfig.TEST_CLOUD_TYPE : cloudType;
        activeSceneWindSpeed = (HybridConfig.TEST_WIND_SPEED >= 0.0f) ? HybridConfig.TEST_WIND_SPEED : windSpeed;
        activeSceneMoonPhase = (HybridConfig.TEST_MOON_PHASE >= 0) ? HybridConfig.TEST_MOON_PHASE : moonPhase;
    }

    private static void setupCloudRefScene(ServerLevel level, float rain, float thunder,
                                           long dayTime, float yaw, float pitch) {
        applyCloudOverrides(-1.0f, -1.0f, -1.0f, -1);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : rain;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : thunder;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        level.getChunk(0, 0);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState stone = Blocks.STONE.defaultBlockState();
        for (int dz = -1; dz <= 1; dz++) {
            for (int dx = -1; dx <= 1; dx++) {
                level.setBlock(pos.set(dx, 138, dz), stone, 2);
            }
        }
        targetX = 0.5;
        targetY = 140.0;
        targetZ = 0.5;
        targetYaw = yaw;
        targetPitch = pitch;
        lockedDayTime = dayTime;
    }

    private static void setupSkyCloudScene(ServerLevel level, ServerPlayer player,
                                           float coverage, float cloudType, float windSpeed,
                                           int moonPhase, float rain, float thunder,
                                           long dayTime, float yaw, float pitch, double elevOffset) {
        applyCloudOverrides(coverage, cloudType, windSpeed, moonPhase);
        float effRain = (HybridConfig.TEST_RAIN >= 0.0f) ? HybridConfig.TEST_RAIN : rain;
        float effThunder = (HybridConfig.TEST_THUNDER >= 0.0f) ? HybridConfig.TEST_THUNDER : thunder;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        boolean raining = effRain > 0.01f;
        boolean thundering = effThunder > 0.01f;
        level.setWeatherParameters(raining ? 0 : 12000, raining ? 12000 : 0, raining, thundering);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max(64, level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + elevOffset;
        targetZ = bz + 0.5;
        targetYaw = yaw;
        targetPitch = pitch;
        lockedDayTime = dayTime;
    }

    private static void setupDayScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        int bx = (int) Math.floor(player.getX());
        int bz = (int) Math.floor(player.getZ());
        level.getChunk(bx >> 4, bz >> 4);
        int camSurfaceY = Math.max(64, level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz));
        targetX = bx + 0.5;
        targetY = camSurfaceY + 12.0;
        targetZ = bz + 0.5;
        targetYaw = 15.0f;
        targetPitch = 10.0f;
        lockedDayTime = 3500L;
    }

    private static void setupCrossDimensionScene(MinecraftServer server, String scene) {
        if (server.getPlayerList().getPlayers().isEmpty()) {
            crossDimTeleportIssued.set(false);
            return;
        }
        ServerPlayer player = server.getPlayerList().getPlayers().get(0);
        boolean isNether = isNetherScene(scene);
        ServerLevel dest = server.getLevel(isNether ? Level.NETHER : Level.END);
        if (dest == null) {
            Initializer.LOGGER.error("[HybridBench] Destination level missing for '{}'", scene);
            return;
        }
        player.setGameMode(GameType.CREATIVE);
        player.getAbilities().mayfly = true;
        player.getAbilities().flying = true;
        player.onUpdateAbilities();

        if ("gp_nether_wastes".equals(scene)) {
            setupGpNetherWastesScene(dest);
            farTeleportPending = true;
            crossDimActive = true;
            player.teleportTo(dest, targetX, targetY, targetZ, Set.of(), targetYaw, targetPitch, false);
            dest.getChunkSource().move(player);
            Initializer.LOGGER.info("[HybridBench] Teleported player to {} for scene '{}' at ({}, {}, {})",
                    dest.dimension(), scene, targetX, targetY, targetZ);
            return;
        }
        if ("gp_end_island".equals(scene)) {
            setupGpEndIslandScene(dest);
            farTeleportPending = true;
            crossDimActive = true;
            player.teleportTo(dest, targetX, targetY, targetZ, Set.of(), targetYaw, targetPitch, false);
            dest.getChunkSource().move(player);
            Initializer.LOGGER.info("[HybridBench] Teleported player to {} for scene '{}' at ({}, {}, {})",
                    dest.dimension(), scene, targetX, targetY, targetZ);
            return;
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        if (isNether) {
            int cx = 0, cy = 70, cz = 0;
            for (int dz = -1; dz <= 1; dz++) {
                for (int dx = -1; dx <= 1; dx++) {
                    dest.getChunk(dx, dz);
                }
            }
            BlockState netherrack = Blocks.NETHERRACK.defaultBlockState();
            BlockState air = Blocks.AIR.defaultBlockState();
            for (int y = cy - 1; y <= cy + 9; y++) {
                for (int z = cz - 8; z <= cz + 12; z++) {
                    for (int x = cx - 8; x <= cx + 8; x++) {
                        boolean wall = (y == cy - 1 || y == cy + 9 || x == cx - 8 || x == cx + 8 || z == cz - 8 || z == cz + 12);
                        dest.setBlock(pos.set(x, y, z), wall ? netherrack : air, 2);
                    }
                }
            }
            // Small lava pool + fire + soul fire + glowstone + shroomlight + Nether portal
            for (int z = cz + 3; z <= cz + 7; z++) {
                for (int x = cx - 4; x <= cx - 1; x++) {
                    dest.setBlock(pos.set(x, cy - 1, z), Blocks.LAVA.defaultBlockState(), 2);
                }
            }
            dest.setBlock(pos.set(cx + 2, cy - 1, cz + 4), Blocks.NETHERRACK.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 2, cy, cz + 4), Blocks.FIRE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy - 1, cz + 4), Blocks.SOUL_SOIL.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy, cz + 4), Blocks.SOUL_FIRE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx - 5, cy + 4, cz + 8), Blocks.GLOWSTONE.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 5, cy + 4, cz + 8), Blocks.SHROOMLIGHT.defaultBlockState(), 2);
            BlockState obsidian = Blocks.OBSIDIAN.defaultBlockState();
            BlockState portal = Blocks.NETHER_PORTAL.defaultBlockState().setValue(NetherPortalBlock.AXIS, Direction.Axis.X);
            for (int y = cy; y <= cy + 4; y++) {
                for (int x = cx - 2; x <= cx + 1; x++) {
                    boolean frame = (y == cy || y == cy + 4 || x == cx - 2 || x == cx + 1);
                    dest.setBlock(pos.set(x, y, cz + 10), frame ? obsidian : portal, 2);
                }
            }
            targetX = cx + 0.5;
            targetY = cy + 2.2;
            targetZ = cz - 5.5;
            targetYaw = 0.0f;
            targetPitch = 10.0f;
        } else {
            // End dimension: showcase End stone floor, obsidian pillar, end rod, end gateway, and open End sky
            int cx = 0, cy = 64, cz = 0;
            dest.getChunk(0, 0);
            dest.getChunk(0, 1);
            BlockState endStone = Blocks.END_STONE.defaultBlockState();
            BlockState air = Blocks.AIR.defaultBlockState();
            for (int z = cz - 6; z <= cz + 12; z++) {
                for (int x = cx - 8; x <= cx + 8; x++) {
                    dest.setBlock(pos.set(x, cy - 1, z), endStone, 2);
                    for (int y = cy; y <= cy + 6; y++) {
                        dest.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
            for (int y = cy; y <= cy + 12; y++) {
                for (int z = cz + 8; z <= cz + 10; z++) {
                    for (int x = cx - 4; x <= cx - 2; x++) {
                        dest.setBlock(pos.set(x, y, z), Blocks.OBSIDIAN.defaultBlockState(), 2);
                    }
                }
            }
            dest.setBlock(pos.set(cx + 2, cy, cz + 6), Blocks.END_STONE_BRICKS.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 2, cy + 1, cz + 6), Blocks.END_ROD.defaultBlockState(), 2);
            dest.setBlock(pos.set(cx + 4, cy + 2, cz + 8), Blocks.END_GATEWAY.defaultBlockState(), 2);
            targetX = cx + 0.5;
            targetY = cy + 2.5;
            targetZ = cz - 4.5;
            targetYaw = 0.0f;
            targetPitch = -4.0f;
        }

        farTeleportPending = true;
        crossDimActive = true;
        player.teleportTo(dest, targetX, targetY, targetZ, Set.of(), targetYaw, targetPitch, false);
        dest.getChunkSource().move(player);
        Initializer.LOGGER.info("[HybridBench] Teleported player to {} for scene '{}' at ({}, {}, {})",
                dest.dimension(), scene, targetX, targetY, targetZ);
    }

    private static void clearHeadroom(ServerLevel level, int cx, int baseY, int cz) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        for (int y = baseY + 1; y <= baseY + 6; y++) {
            for (int dz = -2; dz <= 2; dz++) {
                for (int dx = -2; dx <= 2; dx++) {
                    level.setBlock(pos.set(cx + dx, y, cz + dz), air, 2);
                }
            }
        }
    }

    // =========================================================================
    // Real-Gameplay Biome & Lighting Benchmark Suite (10 gp_* scenes)
    // =========================================================================

    private static int detHash(int x, int z) {
        int h = x * 374761393 + z * 668265263;
        h = (h ^ (h >>> 13)) * 1274126177;
        return h ^ (h >>> 16);
    }

    private static void ensureChunksLoaded(ServerLevel level, int minX, int maxX, int minZ, int maxZ) {
        for (int cz = (minZ >> 4); cz <= (maxZ >> 4); cz++) {
            for (int cx = (minX >> 4); cx <= (maxX >> 4); cx++) {
                level.getChunk(cx, cz);
            }
        }
    }

    private static void buildDeterministicTree(ServerLevel level, int tx, int baseY, int tz,
                                               int trunkH, BlockState log, BlockState leaves, int crownRadius) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int dy = 0; dy < trunkH; dy++) {
            level.setBlock(pos.set(tx, baseY + dy, tz), log, 2);
        }
        int crownBottom = Math.max(2, trunkH - 3);
        int crownTop = trunkH + 2;
        for (int dy = crownBottom; dy <= crownTop; dy++) {
            int r = (dy == crownTop) ? Math.max(1, crownRadius - 2)
                    : (dy >= trunkH ? Math.max(1, crownRadius - 1) : crownRadius);
            for (int dz = -r; dz <= r; dz++) {
                for (int dx = -r; dx <= r; dx++) {
                    if (dx == 0 && dz == 0 && dy < trunkH) {
                        continue;
                    }
                    int distSq = dx * dx + dz * dz;
                    if (distSq <= r * r + (dy < trunkH ? 1 : 0)) {
                        level.setBlock(pos.set(tx + dx, baseY + dy, tz + dz), leaves, 2);
                    }
                }
            }
        }
    }

    /**
     * {@code gp_forest}: Dense Oak/Birch canopy with cutout foliage overdraw, dappled morning
     * sun shafts, mossy undergrowth, shallow forest stream, and camp lantern.
     */
    private static void setupGpForestScene(ServerLevel level) {
        clearBenchWeather(level);
        applyCloudOverrides(0.32f, 0.28f, 9.0f, -1);

        final int radius = 34;
        final int baseY = 106;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState moss = Blocks.MOSS_BLOCK.defaultBlockState();
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState oakLog = Blocks.OAK_LOG.defaultBlockState();
        BlockState birchLog = Blocks.BIRCH_LOG.defaultBlockState();
        BlockState oakLeaves = Blocks.OAK_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState birchLeaves = Blocks.BIRCH_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState shortGrass = Blocks.SHORT_GRASS.defaultBlockState();
        BlockState fern = Blocks.FERN.defaultBlockState();
        BlockState poppy = Blocks.POPPY.defaultBlockState();
        BlockState dandelion = Blocks.DANDELION.defaultBlockState();

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                int hill = (int) Math.round(Math.sin(x * 0.14) * 1.4 + Math.cos(z * 0.12) * 1.4);
                int sy = baseY + hill;
                double streamCenter = Math.sin(z * 0.16) * 4.0 + 3.0;
                boolean inStream = Math.abs(x - streamCenter) < 2.2 && z >= -18 && z <= 28;
                if (inStream) {
                    sy = baseY - 1;
                }
                for (int y = baseY - 4; y <= baseY + 24; y++) {
                    if (y < sy - 1) {
                        level.setBlock(pos.set(x, y, z), dirt, 2);
                    } else if (y == sy - 1) {
                        level.setBlock(pos.set(x, y, z), inStream ? cobble : dirt, 2);
                    } else if (y == sy) {
                        if (inStream) {
                            level.setBlock(pos.set(x, y, z), water, 2);
                        } else {
                            level.setBlock(pos.set(x, y, z), ((detHash(x, z) & 7) == 0) ? moss : grass, 2);
                        }
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
                if (!inStream && (Math.abs(x) > 3 || Math.abs(z + 18) > 3)) {
                    int h = detHash(x * 3, z * 5) & 31;
                    if (h < 6) {
                        level.setBlock(pos.set(x, sy + 1, z), shortGrass, 2);
                    } else if (h == 6 || h == 7) {
                        level.setBlock(pos.set(x, sy + 1, z), fern, 2);
                    } else if (h == 8) {
                        level.setBlock(pos.set(x, sy + 1, z), poppy, 2);
                    } else if (h == 9) {
                        level.setBlock(pos.set(x, sy + 1, z), dandelion, 2);
                    }
                }
            }
        }

        // Dense grid of deterministic oak & birch trees framing a sunlit glade
        for (int gz = -26; gz <= 28; gz += 6) {
            for (int gx = -26; gx <= 26; gx += 6) {
                int jx = gx + ((detHash(gx, gz) & 3) - 1);
                int jz = gz + (((detHash(gx, gz) >>> 4) & 3) - 1);
                if (Math.abs(jx) <= 3 && jz >= -22 && jz <= -10) {
                    continue; // keep camera corridor clear
                }
                double streamCenter = Math.sin(jz * 0.16) * 4.0 + 3.0;
                if (Math.abs(jx - streamCenter) < 3.0) {
                    continue;
                }
                int hill = (int) Math.round(Math.sin(jx * 0.14) * 1.4 + Math.cos(jz * 0.12) * 1.4);
                int sy = baseY + hill + 1;
                boolean birch = ((detHash(jx, jz) >>> 8) & 3) == 0;
                int h = 6 + ((detHash(jx, jz) >>> 12) & 3);
                buildDeterministicTree(level, jx, sy, jz, h, birch ? birchLog : oakLog, birch ? birchLeaves : oakLeaves, 3);
            }
        }

        // Forest camp post with lantern & campfire for subtle warm/cool light contrast
        int cy = baseY + 1;
        level.setBlock(pos.set(-3, cy, -4), Blocks.OAK_FENCE.defaultBlockState(), 2);
        level.setBlock(pos.set(-3, cy + 1, -4), Blocks.OAK_FENCE.defaultBlockState(), 2);
        level.setBlock(pos.set(-3, cy + 2, -4), Blocks.LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(-1, cy, -2), Blocks.CAMPFIRE.defaultBlockState().setValue(CampfireBlock.LIT, true), 2);

        targetX = 0.5;
        targetY = baseY + 3.6;
        targetZ = -18.5;
        targetYaw = -4.0f;
        targetPitch = 6.0f;
        lockedDayTime = 2200L;
    }

    /**
     * {@code gp_jungle}: Dense tropical multi-tier jungle canopy with 2x2 giant jungle trees,
     * hanging vines, bamboo thickets, high cutout overdraw, and humid atmosphere.
     */
    private static void setupGpJungleScene(ServerLevel level) {
        applyCloudOverrides(0.52f, 0.42f, 8.0f, -1);
        float effRain = HybridConfig.TEST_RAIN >= 0.0f ? HybridConfig.TEST_RAIN : 0.0f;
        float effThunder = HybridConfig.TEST_THUNDER >= 0.0f ? HybridConfig.TEST_THUNDER : 0.0f;
        activeSceneRain = effRain;
        activeSceneThunder = effThunder;
        level.setWeatherParameters(12000, 0, false, false);
        level.setRainLevel(effRain);
        level.setThunderLevel(effThunder);

        final int radius = 34;
        final int baseY = 106;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState moss = Blocks.MOSS_BLOCK.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState jungleLog = Blocks.JUNGLE_LOG.defaultBlockState();
        BlockState jungleLeaves = Blocks.JUNGLE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState bamboo = Blocks.BAMBOO.defaultBlockState();
        BlockState fern = Blocks.FERN.defaultBlockState();
        BlockState vineNorth = Blocks.VINE.defaultBlockState().setValue(VineBlock.NORTH, true);
        BlockState vineSouth = Blocks.VINE.defaultBlockState().setValue(VineBlock.SOUTH, true);

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                int hill = (int) Math.round(Math.sin(x * 0.16) * 1.5 + Math.cos(z * 0.14) * 1.5);
                int sy = baseY + hill;
                boolean pond = (x >= -5 && x <= 6 && z >= 2 && z <= 12);
                if (pond) {
                    sy = baseY - 1;
                }
                for (int y = baseY - 4; y <= baseY + 30; y++) {
                    if (y < sy - 1) {
                        level.setBlock(pos.set(x, y, z), dirt, 2);
                    } else if (y == sy - 1) {
                        level.setBlock(pos.set(x, y, z), pond ? moss : dirt, 2);
                    } else if (y == sy) {
                        level.setBlock(pos.set(x, y, z), pond ? water : (((detHash(x, z) & 3) == 0) ? moss : grass), 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
                if (!pond && (Math.abs(x) > 3 || z > -12)) {
                    int h = detHash(x * 7, z * 11) & 31;
                    if (h < 7) {
                        level.setBlock(pos.set(x, sy + 1, z), fern, 2);
                    } else if (h == 7) {
                        level.setBlock(pos.set(x, sy + 1, z), Blocks.MELON.defaultBlockState(), 2);
                    } else if (h == 8 || h == 9) {
                        int bh = 5 + (detHash(x, z) & 7);
                        for (int dy = 1; dy <= bh; dy++) {
                            level.setBlock(pos.set(x, sy + dy, z), bamboo, 2);
                        }
                    }
                }
            }
        }

        // Giant 2x2 jungle trees with multi-tier canopies and hanging vine curtains
        int[][] giants = {{-14, 4}, {13, 6}, {-12, 20}, {12, 22}, {0, 26}, {-22, -6}, {22, -4}};
        for (int[] g : giants) {
            int gx = g[0], gz = g[1];
            int trunkH = 16 + (Math.abs(detHash(gx, gz)) % 7);
            for (int dy = 0; dy < trunkH; dy++) {
                level.setBlock(pos.set(gx, baseY + dy, gz), jungleLog, 2);
                level.setBlock(pos.set(gx + 1, baseY + dy, gz), jungleLog, 2);
                level.setBlock(pos.set(gx, baseY + dy, gz + 1), jungleLog, 2);
                level.setBlock(pos.set(gx + 1, baseY + dy, gz + 1), jungleLog, 2);
            }
            // Two canopy tiers for heavy cutout depth overdraw
            int[] tiers = {trunkH - 6, trunkH - 1};
            for (int tierY : tiers) {
                for (int dy = 0; dy <= 2; dy++) {
                    int r = (dy == 2) ? 3 : 5;
                    for (int dz = -r; dz <= r + 1; dz++) {
                        for (int dx = -r; dx <= r + 1; dx++) {
                            if (dx * dx + dz * dz <= r * r + 2) {
                                level.setBlock(pos.set(gx + dx, baseY + tierY + dy, gz + dz), jungleLeaves, 2);
                            }
                        }
                    }
                }
                // Hanging vines around canopy edge
                for (int dx = -4; dx <= 4; dx += 2) {
                    int vlen = 4 + (Math.abs(detHash(gx + dx, gz + tierY)) % 5);
                    for (int vy = 1; vy <= vlen; vy++) {
                        level.setBlock(pos.set(gx + dx, baseY + tierY - vy, gz - 5), vineSouth, 2);
                        level.setBlock(pos.set(gx + dx, baseY + tierY - vy, gz + 6), vineNorth, 2);
                    }
                }
            }
        }

        // Dense mid-story jungle bushes & trees
        for (int gz = -14; gz <= 24; gz += 7) {
            for (int gx = -22; gx <= 22; gx += 7) {
                if (Math.abs(gx) <= 5 && gz <= 10) {
                    continue;
                }
                buildDeterministicTree(level, gx, baseY + 1, gz, 5 + (detHash(gx, gz) & 3), jungleLog, jungleLeaves, 3);
            }
        }

        targetX = 0.5;
        targetY = baseY + 4.5;
        targetZ = -18.0;
        targetYaw = 0.0f;
        targetPitch = 2.0f;
        lockedDayTime = 3200L;
    }

    /**
     * {@code gp_ice_spikes}: High-albedo snow plains with tapered packed/blue ice spires and
     * frozen mirror pond stressing RT specular reflections and bright exposure stability.
     */
    private static void setupGpIceSpikesScene(ServerLevel level) {
        applyCloudOverrides(0.18f, 0.20f, 11.0f, -1);
        clearBenchWeather(level);

        final int radius = 36;
        final int baseY = 108;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState snowBlock = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState snow1 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        BlockState snow3 = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 3);
        BlockState packedIce = Blocks.PACKED_ICE.defaultBlockState();
        BlockState blueIce = Blocks.BLUE_ICE.defaultBlockState();
        BlockState ice = Blocks.ICE.defaultBlockState();

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                int drift = (int) Math.round(Math.sin(x * 0.11) * 1.2 + Math.cos(z * 0.13) * 1.2);
                int sy = baseY + drift;
                boolean frozenPond = (x >= -8 && x <= 8 && z >= -2 && z <= 12);
                if (frozenPond) {
                    sy = baseY - 1;
                }
                for (int y = baseY - 4; y <= baseY + 32; y++) {
                    if (y < sy) {
                        level.setBlock(pos.set(x, y, z), frozenPond ? packedIce : snowBlock, 2);
                    } else if (y == sy) {
                        level.setBlock(pos.set(x, y, z), frozenPond ? (((x + z) & 2) == 0 ? blueIce : ice) : snowBlock, 2);
                    } else if (y == sy + 1 && !frozenPond && (detHash(x, z) & 3) == 0) {
                        level.setBlock(pos.set(x, y, z), ((detHash(x, z) & 4) == 0) ? snow1 : snow3, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }

        // 14 tapered packed-ice & blue-ice spires
        int[][] spikes = {
                {-12, 4, 22, 3}, {12, 6, 25, 3}, {-6, 16, 28, 4}, {7, 18, 24, 3},
                {-20, 12, 18, 3}, {20, 14, 20, 3}, {0, 26, 30, 4}, {-15, 24, 22, 3},
                {16, 25, 21, 3}, {-24, -4, 15, 2}, {23, -2, 16, 2}, {-9, -6, 13, 2},
                {10, -5, 14, 2}, {2, 14, 17, 2}
        };
        for (int[] sp : spikes) {
            int sx = sp[0], sz = sp[1], sh = sp[2], baseR = sp[3];
            for (int dy = 0; dy < sh; dy++) {
                float frac = 1.0f - ((float) dy / (float) sh);
                int r = Math.max(0, Math.round(baseR * frac));
                for (int dz = -r; dz <= r; dz++) {
                    for (int dx = -r; dx <= r; dx++) {
                        if (dx * dx + dz * dz <= r * r + (r > 0 ? 1 : 0)) {
                            boolean coreBlue = (dy % 4 == 0) || (dx == 0 && dz == 0 && dy > sh / 2);
                            level.setBlock(pos.set(sx + dx, baseY + dy, sz + dz), coreBlue ? blueIce : packedIce, 2);
                        }
                    }
                }
            }
        }

        targetX = 0.5;
        targetY = baseY + 5.5;
        targetZ = -20.0;
        targetYaw = 0.0f;
        targetPitch = 2.0f;
        lockedDayTime = 5200L;
    }

    /**
     * {@code gp_mountain_peak}: High-altitude alpine summit (Y=176+) overlooking long-range
     * terrain, clouds, aerial perspective, and far shadows / RT horizon.
     */
    private static void setupGpMountainPeakScene(ServerLevel level) {
        applyCloudOverrides(0.48f, 0.35f, 12.0f, -1);
        clearBenchWeather(level);

        final int radius = 26;
        final int peakY = 176;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState calcite = Blocks.CALCITE.defaultBlockState();
        BlockState snow = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState spruceLog = Blocks.SPRUCE_LOG.defaultBlockState();
        BlockState spruceLeaves = Blocks.SPRUCE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);

        // Conical rocky & snow-capped peak with open overlook toward +Z
        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                double dist = Math.sqrt(x * x + (z + 6) * (z + 6));
                int topY = (int) Math.round(peakY - dist * 0.85 + Math.sin(x * 0.25) * 1.5);
                if (z > 6) {
                    topY -= (z - 6); // steep cliff drop-off opening the panoramic vista
                }
                int minFillY = Math.max(peakY - 26, topY - 4);
                for (int y = minFillY; y <= peakY + 8; y++) {
                    if (y > topY) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == topY && topY >= peakY - 5) {
                        level.setBlock(pos.set(x, y, z), snow, 2);
                    } else if (y >= topY - 2 && topY >= peakY - 10) {
                        level.setBlock(pos.set(x, y, z), ((x + y + z) & 2) == 0 ? calcite : stone, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    }
                }
            }
        }

        // Alpine spruce trees on lower flanks + summit lantern beacon
        int[][] spruces = {{-14, 2}, {14, 2}, {-18, 10}, {18, 10}, {-10, 12}, {11, 12}};
        for (int[] sp : spruces) {
            int sx = sp[0], sz = sp[1];
            double dist = Math.sqrt(sx * sx + (sz + 6) * (sz + 6));
            int topY = (int) Math.round(peakY - dist * 0.85);
            if (sz > 6) {
                topY -= (sz - 6);
            }
            buildDeterministicTree(level, sx, topY + 1, sz, 7, spruceLog, spruceLeaves, 2);
        }
        level.setBlock(pos.set(3, peakY + 1, -2), Blocks.COBBLESTONE.defaultBlockState(), 2);
        level.setBlock(pos.set(3, peakY + 2, -2), Blocks.LANTERN.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = peakY + 4.0;
        targetZ = -6.0;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 2600L;
    }

    /**
     * {@code gp_deep_cave}: Deep underground deepslate cavern at Y=-30 with 0% skylight,
     * lava pools, miner torches, glow lichen, amethyst accents, and multi-emitter GI.
     */
    private static void setupGpDeepCaveScene(ServerLevel level) {
        clearBenchWeather(level);

        final int minX = -24, maxX = 24;
        final int minY = -39, maxY = -16;
        final int minZ = -20, maxZ = 30;
        ensureChunksLoaded(level, minX - 4, maxX + 4, minZ - 4, maxZ + 4);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState deepslate = Blocks.DEEPSLATE.defaultBlockState();
        BlockState cobbledDeepslate = Blocks.COBBLED_DEEPSLATE.defaultBlockState();
        BlockState tuff = Blocks.TUFF.defaultBlockState();
        BlockState lava = Blocks.LAVA.defaultBlockState();
        BlockState ironOre = Blocks.DEEPSLATE_IRON_ORE.defaultBlockState();
        BlockState goldOre = Blocks.DEEPSLATE_GOLD_ORE.defaultBlockState();
        BlockState amethyst = Blocks.AMETHYST_BLOCK.defaultBlockState();

        // Carve natural-looking sealed underground cavern (solid >= 4-block thick roof)
        for (int y = minY; y <= maxY + 4; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    double nx = x / 19.0;
                    double nz = (z - 5.0) / 22.0;
                    double ny = (y + 28.0) / 9.0;
                    double wobble = 0.14 * Math.sin(x * 0.25) * Math.cos(z * 0.22);
                    boolean insideCavern = (nx * nx + nz * nz + ny * ny) < (1.0 + wobble)
                            && y >= minY + 3 && y <= maxY - 2;
                    boolean isLavaBasin = (y <= minY + 3 && y >= minY + 2
                            && x >= -8 && x <= 10 && z >= 6 && z <= 20
                            && (x * x + (z - 13) * (z - 13)) <= 64);

                    if (isLavaBasin) {
                        level.setBlock(pos.set(x, y, z), lava, 2);
                    } else if (insideCavern) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else {
                        int h = detHash(x * 3 + y, z * 5 - y) & 31;
                        BlockState rock;
                        if (x >= 10 && z >= 0 && z <= 10 && y >= -33 && y <= -24 && h < 8) {
                            rock = amethyst;
                        } else if (h == 0) {
                            rock = goldOre;
                        } else if (h == 1 || h == 2) {
                            rock = ironOre;
                        } else if (h < 8) {
                            rock = tuff;
                        } else if (h < 14) {
                            rock = cobbledDeepslate;
                        } else {
                            rock = deepslate;
                        }
                        level.setBlock(pos.set(x, y, z), rock, 2);
                    }
                }
            }
        }

        // Stalactite/stalagmite pillars + miner walkway & scattered torches/glow lichen
        buildPillar(level, -7, 4, minY + 3, maxY - 3, cobbledDeepslate);
        buildPillar(level, 7, 10, minY + 3, maxY - 3, deepslate);
        for (int z = -12; z <= 4; z++) {
            for (int x = -2; x <= 2; x++) {
                // Non-flammable Nether planks prevent lava-basin ignition during benchmark runs.
                level.setBlock(pos.set(x, -34, z), Blocks.CRIMSON_PLANKS.defaultBlockState(), 2);
                for (int y = -33; y <= -27; y++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
            }
        }
        level.setBlock(pos.set(-2, -33, -8), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(2, -33, -2), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(-2, -33, 4), Blocks.SOUL_LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(-6, -31, 4), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(6, -30, 10), Blocks.TORCH.defaultBlockState(), 2);
        BlockState lichenDown = Blocks.GLOW_LICHEN.defaultBlockState()
                .setValue(MultifaceBlock.getFaceProperty(Direction.DOWN), true);
        for (int x = -10; x <= -4; x += 2) {
            level.setBlock(pos.set(x, -35, -2), lichenDown, 2);
        }

        targetX = 0.5;
        targetY = -31.5;
        targetZ = -11.5;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 6000L; // noon outside -> proves 0% Overworld skylight leak in deep cave!
    }

    /**
     * {@code gp_nether_wastes}: Open Nether Wastes vista (dimMode=1) with lava lake, netherrack,
     * basalt columns, glowstone clusters, crimson fungi + shroomlights, and dense Nether fog.
     */
    private static void setupGpNetherWastesScene(ServerLevel dest) {
        final int minX = -26, maxX = 26;
        final int minY = 58, maxY = 82;
        final int minZ = -22, maxZ = 30;
        ensureChunksLoaded(dest, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState netherrack = Blocks.NETHERRACK.defaultBlockState();
        BlockState basalt = Blocks.SMOOTH_BASALT.defaultBlockState();
        BlockState blackstone = Blocks.BLACKSTONE.defaultBlockState();
        BlockState soulSand = Blocks.SOUL_SAND.defaultBlockState();
        BlockState lava = Blocks.LAVA.defaultBlockState();
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        BlockState shroomlight = Blocks.SHROOMLIGHT.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean shell = (y == maxY || x == minX || x == maxX || z == minZ || z == maxZ);
                    boolean southLedge = (z <= -2 && y <= 65);
                    boolean sideIsland = (Math.abs(x) >= 12 && z >= 0 && z <= 22 && y <= 64);
                    if (shell) {
                        dest.setBlock(pos.set(x, y, z), ((detHash(x, z) & 3) == 0) ? blackstone : netherrack, 2);
                    } else if (y <= 60) {
                        dest.setBlock(pos.set(x, y, z), (southLedge || sideIsland) ? netherrack : lava, 2);
                    } else if (southLedge || sideIsland) {
                        BlockState top = (z >= -4 && z <= -2) ? blackstone : (((detHash(x, z) & 5) == 0) ? soulSand : netherrack);
                        dest.setBlock(pos.set(x, y, z), top, 2);
                    } else {
                        dest.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }

        // Basalt columns rising out of lava + hanging glowstone clusters
        int[][] cols = {{-8, 8}, {9, 10}, {-4, 18}, {6, 20}};
        for (int[] c : cols) {
            buildPillar(dest, c[0], c[1], 60, 77, basalt);
        }
        int[][] clusters = {{-10, 12}, {0, 16}, {10, 14}, {-5, 22}, {5, 24}};
        for (int[] cl : clusters) {
            for (int dy = 0; dy < 3; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    dest.setBlock(pos.set(cl[0] + dx, maxY - 1 - dy, cl[1]), glowstone, 2);
                }
            }
        }

        // Crimson fungus trees with shroomlights on the side islands
        int[][] fungi = {{-16, 6}, {15, 8}, {-16, 16}, {16, 18}};
        BlockState stem = Blocks.CRIMSON_STEM.defaultBlockState();
        BlockState wart = Blocks.NETHER_WART_BLOCK.defaultBlockState();
        for (int[] f : fungi) {
            buildDeterministicTree(dest, f[0], 65, f[1], 6, stem, wart, 2);
            dest.setBlock(pos.set(f[0] + 1, 69, f[1]), shroomlight, 2);
            dest.setBlock(pos.set(f[0] - 1, 69, f[1]), shroomlight, 2);
        }

        // Foreground fire & soul-fire braziers
        dest.setBlock(pos.set(-5, 66, -4), Blocks.FIRE.defaultBlockState(), 2);
        dest.setBlock(pos.set(5, 65, -4), Blocks.SOUL_SOIL.defaultBlockState(), 2);
        dest.setBlock(pos.set(5, 66, -4), Blocks.SOUL_FIRE.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = 68.5;
        targetZ = -13.5;
        targetYaw = 0.0f;
        targetPitch = 8.0f;
    }

    /**
     * {@code gp_end_island}: The End main island arena (dimMode=2) with End stone terrain,
     * towering obsidian pillars topped with End Crystals, End rods, Purpur arch, and void sky.
     */
    private static void setupGpEndIslandScene(ServerLevel dest) {
        final int radius = 28;
        final int baseY = 64;
        ensureChunksLoaded(dest, -radius, radius, -radius, radius);

        // Clean existing EndCrystals to prevent duplicates across repeated runs
        for (EndCrystal crystal : dest.getEntitiesOfClass(
                EndCrystal.class, new AABB(-radius - 4, baseY - 4, -radius - 4, radius + 4, baseY + 36, radius + 4))) {
            crystal.discard();
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState endStone = Blocks.END_STONE.defaultBlockState();
        BlockState endBricks = Blocks.END_STONE_BRICKS.defaultBlockState();
        BlockState obsidian = Blocks.OBSIDIAN.defaultBlockState();
        BlockState bedrock = Blocks.BEDROCK.defaultBlockState();

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                double d2 = x * x + z * z;
                boolean onIsland = d2 <= (radius - 2) * (radius - 2);
                for (int y = baseY - 3; y <= baseY + 30; y++) {
                    if (onIsland && y < baseY) {
                        dest.setBlock(pos.set(x, y, z), (y == baseY - 1 && ((Math.abs(x) <= 2 && z >= -14 && z <= 14))) ? endBricks : endStone, 2);
                    } else {
                        dest.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }

        // 4 obsidian pillars topped with real EndCrystal entities
        int[][] pillars = {{-12, 8, 16}, {12, 8, 18}, {-9, 20, 21}, {9, 20, 19}};
        for (int[] p : pillars) {
            int px = p[0], pz = p[1], ph = p[2];
            for (int y = baseY; y < baseY + ph; y++) {
                for (int dz = -1; dz <= 1; dz++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        dest.setBlock(pos.set(px + dx, y, pz + dz), obsidian, 2);
                    }
                }
            }
            dest.setBlock(pos.set(px, baseY + ph, pz), bedrock, 2);
            EndCrystal crystal = new EndCrystal(dest, px + 0.5, baseY + ph + 1.0, pz + 0.5);
            crystal.setShowBottom(true);
            crystal.setInvulnerable(true);
            dest.addFreshEntity(crystal);
        }

        // End rod walkway + central End gateway shrine
        for (int z = -10; z <= 12; z += 4) {
            dest.setBlock(pos.set(-3, baseY, z), endBricks, 2);
            dest.setBlock(pos.set(-3, baseY + 1, z), Blocks.END_ROD.defaultBlockState(), 2);
            dest.setBlock(pos.set(3, baseY, z), endBricks, 2);
            dest.setBlock(pos.set(3, baseY + 1, z), Blocks.END_ROD.defaultBlockState(), 2);
        }
        dest.setBlock(pos.set(0, baseY + 2, 12), Blocks.END_GATEWAY.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = baseY + 4.5;
        targetZ = -18.5;
        targetYaw = 0.0f;
        targetPitch = -8.0f;
    }

    /**
     * {@code gp_ocean_water}: Sunlit open ocean cove & wooden pier with deep water refraction,
     * grazing specular reflections, underwater prismarine ruins, sea lanterns, and kelp beds.
     */
    private static void setupGpOceanWaterScene(ServerLevel level) {
        applyCloudOverrides(0.30f, 0.25f, 10.0f, -1);
        clearBenchWeather(level);

        final int radius = 32;
        final int waterY = 114;
        final int seabedY = 104;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState sand = Blocks.SAND.defaultBlockState();
        BlockState sandstone = Blocks.SANDSTONE.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState gravel = Blocks.GRAVEL.defaultBlockState();
        BlockState prismarine = Blocks.PRISMARINE_BRICKS.defaultBlockState();
        BlockState kelp = Blocks.KELP_PLANT.defaultBlockState();
        BlockState seagrass = Blocks.SEAGRASS.defaultBlockState();

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                boolean isOuterRim = (Math.abs(x) == radius || Math.abs(z) == radius);
                // Sandy shore on south side (z < -12) sloping down into deep ocean (+Z)
                int floorY = (z < -10) ? Math.min(waterY + 2, waterY - (z + 12) / 2)
                        : Math.max(seabedY, waterY - 2 - (z + 10) / 3);
                for (int y = seabedY - 2; y <= waterY + 14; y++) {
                    if (isOuterRim && y <= waterY) {
                        // Non-falling retaining wall so water cannot cascade and sand cannot spawn FallingBlockEntities
                        level.setBlock(pos.set(x, y, z), (y == waterY) ? sandstone : stone, 2);
                    } else if (y < floorY) {
                        // Solid non-falling sub-base beneath sand/gravel seabed
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    } else if (y == floorY) {
                        level.setBlock(pos.set(x, y, z), ((detHash(x, z) & 7) == 0) ? gravel : sand, 2);
                    } else if (y <= waterY) {
                        level.setBlock(pos.set(x, y, z), water, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
                // Underwater kelp & seagrass beds
                if (!isOuterRim && floorY <= waterY - 4 && (detHash(x * 5, z * 3) & 15) == 0) {
                    int kh = Math.min(waterY - floorY - 2, 3 + (detHash(x, z) & 3));
                    for (int dy = 1; dy <= kh; dy++) {
                        level.setBlock(pos.set(x, floorY + dy, z), kelp, 2);
                    }
                } else if (!isOuterRim && floorY <= waterY - 2 && (detHash(x * 3, z * 7) & 15) == 1) {
                    level.setBlock(pos.set(x, floorY + 1, z), seagrass, 2);
                }
            }
        }

        // Wooden pier jutting out over the water with warm lanterns
        for (int z = -18; z <= 0; z++) {
            for (int x = -2; x <= 2; x++) {
                level.setBlock(pos.set(x, waterY + 1, z), Blocks.OAK_PLANKS.defaultBlockState(), 2);
            }
            if ((z & 3) == 0) {
                for (int y = seabedY; y <= waterY + 1; y++) {
                    level.setBlock(pos.set(-2, y, z), Blocks.OAK_LOG.defaultBlockState(), 2);
                    level.setBlock(pos.set(2, y, z), Blocks.OAK_LOG.defaultBlockState(), 2);
                }
                level.setBlock(pos.set(-2, waterY + 2, z), Blocks.OAK_FENCE.defaultBlockState(), 2);
                level.setBlock(pos.set(2, waterY + 2, z), Blocks.OAK_FENCE.defaultBlockState(), 2);
            }
        }
        level.setBlock(pos.set(-2, waterY + 3, 0), Blocks.LANTERN.defaultBlockState(), 2);
        level.setBlock(pos.set(2, waterY + 3, 0), Blocks.LANTERN.defaultBlockState(), 2);

        // Submerged prismarine ruins with sea lanterns glowing through Beer-Lambert water
        int[][] ruins = {{-8, 10}, {8, 10}, {0, 18}, {-12, 22}, {12, 22}};
        for (int[] r : ruins) {
            for (int y = seabedY; y <= waterY - 2; y++) {
                level.setBlock(pos.set(r[0], y, r[1]), prismarine, 2);
            }
            level.setBlock(pos.set(r[0], waterY - 1, r[1]), Blocks.SEA_LANTERN.defaultBlockState(), 2);
        }

        targetX = 0.5;
        targetY = waterY + 3.4;
        targetZ = -14.5;
        targetYaw = 0.0f;
        targetPitch = 14.0f;
        lockedDayTime = 4200L;
    }

    /**
     * {@code gp_village_night}: Nighttime multi-emitter village plaza under full moonlight with
     * timber cottages, glowing windows, street lanterns, torches, campfire, and stationary mobs.
     */
    private static void setupGpVillageNightScene(ServerLevel level) {
        applyCloudOverrides(0.24f, 0.22f, 8.0f, 0);
        clearBenchWeather(level);

        final int radius = 26;
        final int floorY = 110;
        ensureChunksLoaded(level, -radius, radius, -radius, radius);

        for (Mob mob : level.getEntitiesOfClass(Mob.class,
                new AABB(-radius - 4, floorY - 4, -radius - 4, radius + 4, floorY + 14, radius + 4))) {
            mob.discard();
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState dirtPath = Blocks.DIRT_PATH.defaultBlockState();
        BlockState oakLog = Blocks.OAK_LOG.defaultBlockState();
        BlockState oakPlanks = Blocks.OAK_PLANKS.defaultBlockState();
        BlockState glass = Blocks.GLASS.defaultBlockState();
        BlockState glow = Blocks.GLOWSTONE.defaultBlockState();
        BlockState litLamp = Blocks.REDSTONE_LAMP.defaultBlockState().setValue(RedstoneLampBlock.LIT, true);

        for (int z = -radius; z <= radius; z++) {
            for (int x = -radius; x <= radius; x++) {
                for (int y = floorY; y <= floorY + 18; y++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
                boolean plaza = Math.abs(x) <= 7 && z >= -16 && z <= 14;
                boolean crossPath = Math.abs(z - 2) <= 2 && Math.abs(x) <= 20;
                BlockState ground = plaza ? (((x + z) & 1) == 0 ? cobble : dirtPath)
                        : (crossPath ? dirtPath : grass);
                level.setBlock(pos.set(x, floorY - 1, z), ground, 2);
            }
        }

        // 4 timber-framed village cottages with glowing interior lamps behind glass windows
        int[][] houses = {{-15, -6}, {8, -6}, {-15, 7}, {8, 7}};
        for (int i = 0; i < houses.length; i++) {
            int hx = houses[i][0], hz = houses[i][1];
            int w = 7, d = 7, h = 5;
            for (int dy = 0; dy < h; dy++) {
                for (int dz = 0; dz < d; dz++) {
                    for (int dx = 0; dx < w; dx++) {
                        boolean corner = (dx == 0 || dx == w - 1) && (dz == 0 || dz == d - 1);
                        boolean wall = (dx == 0 || dx == w - 1 || dz == 0 || dz == d - 1);
                        boolean roof = (dy == h - 1);
                        if (corner) {
                            level.setBlock(pos.set(hx + dx, floorY + dy, hz + dz), oakLog, 2);
                        } else if (roof) {
                            level.setBlock(pos.set(hx + dx, floorY + dy, hz + dz), cobble, 2);
                        } else if (wall) {
                            boolean window = (dy == 2 && (dx == 3 || dz == 3));
                            level.setBlock(pos.set(hx + dx, floorY + dy, hz + dz), window ? glass : (dy == 0 ? cobble : oakPlanks), 2);
                        } else if (dy == 2 && dx == 3 && dz == 3) {
                            level.setBlock(pos.set(hx + dx, floorY + dy, hz + dz), (i & 1) == 0 ? glow : litLamp, 2);
                        }
                    }
                }
            }
            // Pitched timber roof ridge
            for (int dz = 0; dz < d; dz++) {
                for (int dx = 1; dx < w - 1; dx++) {
                    level.setBlock(pos.set(hx + dx, floorY + h, hz + dz), oakPlanks, 2);
                }
                for (int dx = 2; dx < w - 2; dx++) {
                    level.setBlock(pos.set(hx + dx, floorY + h + 1, hz + dz), oakPlanks, 2);
                }
            }
            // Porch wall torch facing into the plaza
            int torchX = (hx < 0) ? (hx + w) : (hx - 1);
            Direction dir = (hx < 0) ? Direction.EAST : Direction.WEST;
            level.setBlock(pos.set(torchX, floorY + 2, hz + 3),
                    Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, dir), 2);
        }

        // Streetlamp posts (hanging lanterns) + central campfire + hay bales
        int[][] lamps = {{-6, -10}, {6, -10}, {-6, 0}, {6, 0}, {-6, 10}, {6, 10}, {0, 15}};
        BlockState hangingLantern = Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true);
        for (int[] lp : lamps) {
            level.setBlock(pos.set(lp[0], floorY, lp[1]), cobble, 2);
            level.setBlock(pos.set(lp[0], floorY + 1, lp[1]), Blocks.OAK_FENCE.defaultBlockState(), 2);
            level.setBlock(pos.set(lp[0], floorY + 2, lp[1]), Blocks.OAK_FENCE.defaultBlockState(), 2);
            level.setBlock(pos.set(lp[0], floorY + 3, lp[1]), Blocks.OAK_FENCE.defaultBlockState(), 2);
            int armDx = lp[0] <= 0 ? 1 : -1;
            level.setBlock(pos.set(lp[0] + armDx, floorY + 3, lp[1]), Blocks.OAK_FENCE.defaultBlockState(), 2);
            level.setBlock(pos.set(lp[0] + armDx, floorY + 2, lp[1]), hangingLantern, 2);
        }
        level.setBlock(pos.set(0, floorY, 2), Blocks.CAMPFIRE.defaultBlockState().setValue(CampfireBlock.LIT, true), 2);
        level.setBlock(pos.set(-4, floorY, 5), Blocks.HAY_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(4, floorY, 6), Blocks.HAY_BLOCK.defaultBlockState(), 2);

        // Stationary Villagers & Iron Golem for nighttime entity lighting + shadows
        Mob villager = EntityType.VILLAGER.create(level, EntitySpawnReason.COMMAND);
        if (villager != null) {
            villager.setPos(-2.5, floorY, 1.5);
            villager.setYRot(140.0f);
            villager.setYHeadRot(140.0f);
            villager.setNoAi(true);
            villager.setPersistenceRequired();
            villager.setInvulnerable(true);
            level.addFreshEntity(villager);
        }
        Mob golem = EntityType.IRON_GOLEM.create(level, EntitySpawnReason.COMMAND);
        if (golem != null) {
            golem.setPos(3.0, floorY, 3.5);
            golem.setYRot(195.0f);
            golem.setYHeadRot(195.0f);
            golem.setNoAi(true);
            golem.setPersistenceRequired();
            golem.setInvulnerable(true);
            level.addFreshEntity(golem);
        }

        targetX = 0.5;
        targetY = floorY + 3.2;
        targetZ = -16.5;
        targetYaw = 0.0f;
        targetPitch = 10.0f;
        lockedDayTime = 18000L;
    }

    /**
     * {@code gp_storm_motion}: Heavy thunderstorm with rain streaks, puddles, lanterns, water canal,
     * and deterministic figure-8 camera motion stressing temporal stability & rain rendering.
     */
    private static void setupGpStormMotionScene(ServerLevel level) {
        applyCloudOverrides(0.92f, 0.88f, 26.0f, -1);
        setupRainCourtyardScene(level, 1.0f, 1.0f, false, 6200L);
        targetX = 0.5;
        targetY = 123.0;
        targetZ = -6.0;
        targetYaw = 0.0f;
        targetPitch = 8.0f;
    }

    // =========================================================================
    // P1-E Diagnostic GI & Temporal Validation Suite (4 diag_* scenes)
    // =========================================================================

    /**
     * {@code diag_single_emitter}: Dark 2-block-thick sealed calibration chamber with 1 single
     * hanging lantern on the left and 1 floor torch + occluder pillar on the right (1/r^2,
     * cage shadow, 0% double-counting).
     */
    private static void setupDiagSingleEmitterScene(ServerLevel level) {
        clearBenchWeather(level);

        final int minX = -10, maxX = 10;
        final int minY = 109, maxY = 119;
        final int minZ = -10, maxZ = 10;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState wall = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState floor = Blocks.SMOOTH_STONE.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1) {
                        level.setBlock(pos.set(x, y, z), floor, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), wall, 2);
                    }
                }
            }
        }

        // Center divider separating the single hanging lantern (left) and single floor torch (right)
        for (int y = minY + 2; y <= maxY - 2; y++) {
            for (int z = 0; z <= maxZ - 2; z++) {
                level.setBlock(pos.set(0, y, z), wall, 2);
            }
        }

        // Left bay: exactly 1 hanging lantern at (-4, 116, 4)
        level.setBlock(pos.set(-4, maxY - 2, 4),
                Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true), 2);

        // Right bay: exactly 1 floor torch at (4, 111, 3) + 1x3 shadow-casting pillar at (4, 111..113, 5)
        level.setBlock(pos.set(4, minY + 2, 3), Blocks.TORCH.defaultBlockState(), 2);
        for (int y = minY + 2; y <= minY + 4; y++) {
            level.setBlock(pos.set(4, y, 5), wall, 2);
        }

        // Discard stray mobs / dropped items inside the sealed chamber for deterministic measurements
        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        targetX = 0.5;
        targetY = minY + 4.2;
        targetZ = -6.5;
        targetYaw = 0.0f;
        targetPitch = 10.0f;
        lockedDayTime = 18000L;
    }

    /**
     * {@code diag_multibounce_corridor}: 2-block-thick sealed Z-shaped corridor with two 90-degree
     * bends and a red terracotta bounce wall so segment 3 receives pure 3-5+ bounce indirect GI.
     */
    private static void setupDiagMultibounceCorridorScene(ServerLevel level) {
        clearBenchWeather(level);

        final int minX = -14, maxX = 14;
        final int minY = 109, maxY = 117;
        final int minZ = -12, maxZ = 16;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.SMOOTH_STONE.defaultBlockState();
        BlockState redWall = Blocks.RED_TERRACOTTA.defaultBlockState();
        BlockState glow = Blocks.GLOWSTONE.defaultBlockState();

        // Fill solid block first, then carve 3-segment Z-corridor
        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    level.setBlock(pos.set(x, y, z), stone, 2);
                }
            }
        }
        // Segment 1 (bright emitter bay): x in [4..10], z in [6..12], y in [minY+2..maxY-2]
        // Segment 2 (middle bend corridor): x in [-6..8], z in [2..6], y in [minY+2..maxY-2]
        // Segment 3 (camera viewing bay, 2nd 90-deg bend): x in [-10..-4], z in [-8..4], y in [minY+2..maxY-2]
        for (int y = minY + 2; y <= maxY - 2; y++) {
            for (int z = 6; z <= 12; z++) {
                for (int x = 4; x <= 10; x++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
            }
            for (int z = 2; z <= 6; z++) {
                for (int x = -6; x <= 8; x++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
            }
            for (int z = -8; z <= 4; z++) {
                for (int x = -10; x <= -4; x++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
            }
        }

        // Red terracotta bounce wall at the first 90-deg corner (z = 1) to test multi-bounce color bleed
        for (int y = minY + 2; y <= maxY - 2; y++) {
            for (int x = -4; x <= 8; x++) {
                level.setBlock(pos.set(x, y, 1), redWall, 2);
            }
        }
        // Bright glowstone wall at the far end of Segment 1 (z = 13, hidden around two 90-deg corners)
        for (int y = minY + 3; y <= maxY - 3; y++) {
            for (int x = 5; x <= 9; x++) {
                level.setBlock(pos.set(x, y, 13), glow, 2);
            }
        }

        targetX = -7.0;
        targetY = minY + 3.6;
        targetZ = -6.5;
        targetYaw = -12.0f;
        targetPitch = 4.0f;
        lockedDayTime = 18000L;
    }

    /**
     * {@code diag_dynamic_light_step}: Sealed chamber with a 3-block Redstone Lamp bar that starts
     * OFF, switches ON at {@code warmup + 30}, and switches OFF at {@code warmup + 90} to measure
     * T90 settling time and O(1) incremental LightGrid updates.
     */
    private static void setupDiagDynamicLightStepScene(ServerLevel level) {
        clearBenchWeather(level);
        dynamicLampOnIssued.set(false);
        dynamicLampOffIssued.set(false);

        final int minX = -9, maxX = 9;
        final int minY = 109, maxY = 118;
        final int minZ = -9, maxZ = 9;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState wall = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState floor = Blocks.POLISHED_DEEPSLATE.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1) {
                        level.setBlock(pos.set(x, y, z), floor, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), wall, 2);
                    }
                }
            }
        }

        // Redstone lamp bar initially OFF (toggled ON/OFF deterministically in onRenderLevelHead)
        BlockState unlitLamp = Blocks.REDSTONE_LAMP.defaultBlockState().setValue(RedstoneLampBlock.LIT, false);
        for (int x = -1; x <= 1; x++) {
            level.setBlock(pos.set(x, 114, 4), unlitLamp, 2);
        }
        // Baseline reference torch tucked in far left corner so auto-exposure stays stable
        level.setBlock(pos.set(-6, 111, 6), Blocks.TORCH.defaultBlockState(), 2);

        targetX = 0.5;
        targetY = 112.8;
        targetZ = -5.5;
        targetYaw = 0.0f;
        targetPitch = 4.0f;
        lockedDayTime = 18000L;
    }

    private static void setDynamicStepLampState(MinecraftServer server, boolean lit, int worldFrame) {
        ServerLevel level = server.getLevel(Level.OVERWORLD);
        if (level == null) {
            return;
        }
        BlockState lamp = Blocks.REDSTONE_LAMP.defaultBlockState().setValue(RedstoneLampBlock.LIT, lit);
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int x = -1; x <= 1; x++) {
            level.setBlock(pos.set(x, 114, 4), lamp, 3);
        }
        Initializer.LOGGER.info("[HybridBench] diag_dynamic_light_step: lamp={} at worldFrame={}",
                lit ? "ON" : "OFF", worldFrame);
    }

    /**
     * {@code diag_camera_pan_disocclusion}: Smooth horizontal camera pan around a foreground stone
     * pillar revealing a metallic-armored entity and hanging lantern behind it (tests G-Buffer MV,
     * SVGF/ReBLUR disocclusion wake, and FSR3/DLSS reactive mask).
     */
    private static void setupDiagCameraPanDisocclusionScene(ServerLevel level) {
        clearBenchWeather(level);

        final int minX = -14, maxX = 14;
        final int floorY = 112;
        final int minZ = -12, maxZ = 16;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        for (Mob mob : level.getEntitiesOfClass(Mob.class,
                new AABB(minX - 4, floorY - 4, minZ - 4, maxX + 4, floorY + 12, maxZ + 4))) {
            mob.discard();
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState deepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                for (int y = floorY; y <= floorY + 16; y++) {
                    level.setBlock(pos.set(x, y, z), air, 2);
                }
                level.setBlock(pos.set(x, floorY - 1, z), (((x + z) & 1) == 0) ? stoneBricks : deepslate, 2);
                if (z == maxZ && Math.abs(x) <= 10) {
                    for (int y = floorY; y <= floorY + 6; y++) {
                        level.setBlock(pos.set(x, y, z), stoneBricks, 2);
                    }
                }
            }
        }

        // Foreground occluder pillar at x in [0..1], z in [1..2]
        buildPillar(level, 0, 1, floorY, floorY + 6, stoneBricks);
        // Backlit lantern and iron-armored Zombie behind the pillar at z = 5..7
        level.setBlock(pos.set(0, floorY, 7), Blocks.IRON_BLOCK.defaultBlockState(), 2);
        level.setBlock(pos.set(0, floorY + 1, 7), Blocks.LANTERN.defaultBlockState(), 2);

        Mob armored = EntityType.ZOMBIE.create(level, EntitySpawnReason.COMMAND);
        if (armored != null) {
            armored.setPos(0.5, floorY, 5.5);
            armored.setYRot(180.0f);
            armored.setYHeadRot(180.0f);
            armored.setItemSlot(EquipmentSlot.HEAD, new ItemStack(Items.IRON_HELMET));
            armored.setItemSlot(EquipmentSlot.CHEST, new ItemStack(Items.IRON_CHESTPLATE));
            armored.setItemSlot(EquipmentSlot.LEGS, new ItemStack(Items.IRON_LEGGINGS));
            armored.setItemSlot(EquipmentSlot.FEET, new ItemStack(Items.IRON_BOOTS));
            armored.setNoAi(true);
            armored.setPersistenceRequired();
            armored.setInvulnerable(true);
            armored.setRemainingFireTicks(0);
            level.addFreshEntity(armored);
        }

        targetX = 0.5;
        targetY = floorY + 2.3;
        targetZ = -5.5;
        targetYaw = 0.0f;
        targetPitch = 6.0f;
        lockedDayTime = 3500L;
    }

    /**
     * {@code diag_porch_fog}: Camera stands under a covered wooden porch overhang (low eyeSkyLight,
     * camAirSkyOpen == 0) overlooking a foreground snow-capped spruce grove (z=24..48) and a distant
     * snowy spruce forest ridge (z=112..204) in the aerial perspective &amp; border fog transition zone.
     * Reproduces and regression-tests the binary snow-vs-trunk distant fog silhouette bug.
     */
    private static void setupDiagPorchFogScene(ServerLevel level) {
        clearBenchWeather(level);
        applyCloudOverrides(0.35f, 0.25f, 9.0f, -1);

        final int porchFloorY = 130;
        ensureChunksLoaded(level, -16, 16, -16, 56);
        ensureChunksLoaded(level, -48, 48, 108, 212);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState sprucePlanks = Blocks.SPRUCE_PLANKS.defaultBlockState();
        BlockState spruceLog = Blocks.SPRUCE_LOG.defaultBlockState();
        BlockState spruceFence = Blocks.SPRUCE_FENCE.defaultBlockState();
        BlockState spruceLeaves = Blocks.SPRUCE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState snowBlock = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState snowLayer = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        BlockState stone = Blocks.STONE.defaultBlockState();

        // Covered cabin porch (x in [-7..7], z in [-9..1], floor y=130, 2-block roof y=136..137)
        for (int z = -10; z <= 4; z++) {
            for (int x = -8; x <= 8; x++) {
                for (int y = porchFloorY - 2; y <= porchFloorY + 9; y++) {
                    boolean inPorchXZ = (x >= -7 && x <= 7 && z >= -9 && z <= 1);
                    if (!inPorchXZ) {
                        if (y >= porchFloorY) {
                            level.setBlock(pos.set(x, y, z), air, 2);
                        }
                        continue;
                    }
                    boolean isRoof = (y == porchFloorY + 6 || y == porchFloorY + 7);
                    boolean isFloor = (y == porchFloorY);
                    boolean isBackOrSide = (z == -9 || x == -7 || x == 7) && (y > porchFloorY && y < porchFloorY + 6);
                    boolean isFrontCornerPost = (z == 1 && (x == -7 || x == 7 || x == -3 || x == 3))
                            && (y > porchFloorY && y < porchFloorY + 6);
                    boolean isRailing = (z == 1 && y == porchFloorY + 1 && x > -7 && x < 7);
                    if (y < porchFloorY) {
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    } else if (isFloor || isRoof) {
                        level.setBlock(pos.set(x, y, z), sprucePlanks, 2);
                    } else if (isFrontCornerPost) {
                        level.setBlock(pos.set(x, y, z), spruceLog, 2);
                    } else if (isBackOrSide) {
                        level.setBlock(pos.set(x, y, z), sprucePlanks, 2);
                    } else if (isRailing) {
                        level.setBlock(pos.set(x, y, z), spruceFence, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }
        // Warm porch lantern hanging on left post + glass pane beside porch edge
        level.setBlock(pos.set(-3, porchFloorY + 5, 0),
                Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true), 2);
        for (int y = porchFloorY + 2; y <= porchFloorY + 4; y++) {
            level.setBlock(pos.set(5, y, 1), Blocks.GLASS.defaultBlockState(), 2);
            level.setBlock(pos.set(6, y, 1), Blocks.GLASS.defaultBlockState(), 2);
        }

        // Foreground snowy slope & snow-capped spruces (z = 22..46)
        for (int z = 18; z <= 50; z++) {
            for (int x = -14; x <= 14; x++) {
                int groundY = porchFloorY - 12 - (z - 18) / 4;
                for (int y = groundY - 2; y <= groundY + 16; y++) {
                    if (y < groundY) {
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    } else if (y == groundY) {
                        level.setBlock(pos.set(x, y, z), snowBlock, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }
        int[][] fgTrees = {{-8, 28}, {9, 30}, {0, 34}, {-11, 42}, {11, 44}};
        for (int[] t : fgTrees) {
            int gy = porchFloorY - 12 - (t[1] - 18) / 4;
            buildSnowySpruceTree(level, t[0], gy + 1, t[1], 10, spruceLog, spruceLeaves, snowLayer);
        }

        // Distant snowy spruce forest ridge at z = 112..204 (inside AP + border fog zone at RD >= 16)
        for (int z = 112; z <= 204; z++) {
            for (int x = -46; x <= 46; x++) {
                double ridgeProfile = Math.sin((z - 112) * 0.045) * 14.0 + Math.cos(x * 0.08) * 5.0;
                int topY = (int) Math.round(118.0 + ridgeProfile + (z - 112) * 0.14);
                for (int y = topY - 3; y <= topY + 18; y++) {
                    if (y < topY) {
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    } else if (y == topY) {
                        level.setBlock(pos.set(x, y, z), snowBlock, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }
        for (int tz = 116; tz <= 198; tz += 9) {
            for (int tx = -40; tx <= 40; tx += 8) {
                int jx = tx + ((detHash(tx, tz) & 3) - 1);
                int jz = tz + (((detHash(tx, tz) >>> 4) & 3) - 1);
                double ridgeProfile = Math.sin((jz - 112) * 0.045) * 14.0 + Math.cos(jx * 0.08) * 5.0;
                int topY = (int) Math.round(118.0 + ridgeProfile + (jz - 112) * 0.14);
                int h = 9 + (Math.abs(detHash(jx, jz)) % 5);
                buildSnowySpruceTree(level, jx, topY + 1, jz, h, spruceLog, spruceLeaves, snowLayer);
            }
        }

        targetX = 0.5;
        targetY = porchFloorY + 2.5;
        targetZ = -5.0;
        targetYaw = 0.0f;
        targetPitch = 4.0f;
        lockedDayTime = 2800L;
    }

    private static void buildSnowySpruceTree(ServerLevel level, int tx, int baseY, int tz,
                                             int trunkH, BlockState log, BlockState leaves, BlockState snowLayer) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int dy = 0; dy < trunkH; dy++) {
            level.setBlock(pos.set(tx, baseY + dy, tz), log, 2);
        }
        // Conical spruce canopy with snow cap on every sky-exposed leaf block (surfSkyLight=15/15 on snow, <=12/15 on trunk/under-canopy)
        for (int dy = 3; dy <= trunkH + 1; dy++) {
            int r = (dy >= trunkH) ? 1 : ((dy >= trunkH - 3) ? 2 : 3);
            for (int dz = -r; dz <= r; dz++) {
                for (int dx = -r; dx <= r; dx++) {
                    if (dx == 0 && dz == 0 && dy < trunkH) {
                        continue;
                    }
                    if (Math.abs(dx) + Math.abs(dz) <= r + 1 && dx * dx + dz * dz <= r * r + 1) {
                        level.setBlock(pos.set(tx + dx, baseY + dy, tz + dz), leaves, 2);
                    }
                }
            }
        }
        level.setBlock(pos.set(tx, baseY + trunkH + 2, tz), leaves, 2);
        level.setBlock(pos.set(tx, baseY + trunkH + 3, tz), snowLayer, 2);
        for (int dz = -2; dz <= 2; dz++) {
            for (int dx = -2; dx <= 2; dx++) {
                if (dx == 0 && dz == 0) {
                    continue;
                }
                int sy = (Math.abs(dx) <= 1 && Math.abs(dz) <= 1) ? (baseY + trunkH + 2) : (baseY + trunkH - 1);
                if (level.getBlockState(pos.set(tx + dx, sy - 1, tz + dz)).is(Blocks.SPRUCE_LEAVES)
                        && level.getBlockState(pos.set(tx + dx, sy, tz + dz)).isAir()) {
                    level.setBlock(pos.set(tx + dx, sy, tz + dz), snowLayer, 2);
                }
            }
        }
    }

    /**
     * {@code diag_dark_hall_lights}: 2-block-thick sealed dark sandstone hall with 28+ lanterns,
     * campfires, wall torches, glowstone &amp; sea lantern alcoves (&gt;32 emissive light patches)
     * and cut-sandstone pillars stressing ReSTIR DI / ReGIR / SHaRC convergence in dark interiors.
     */
    private static void setupDiagDarkHallLightsScene(ServerLevel level) {
        clearBenchWeather(level);

        final int minX = -16, maxX = 16;
        final int minY = 109, maxY = 121;
        final int minZ = -16, maxZ = 20;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState sandstone = Blocks.SANDSTONE.defaultBlockState();
        BlockState smoothSandstone = Blocks.SMOOTH_SANDSTONE.defaultBlockState();
        BlockState cutSandstone = Blocks.CUT_SANDSTONE.defaultBlockState();
        BlockState hangingLantern = Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true);
        BlockState floorLantern = Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, false);
        BlockState soulLantern = Blocks.SOUL_LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true);
        BlockState litCampfire = Blocks.CAMPFIRE.defaultBlockState().setValue(CampfireBlock.LIT, true);
        BlockState glowstone = Blocks.GLOWSTONE.defaultBlockState();
        BlockState seaLantern = Blocks.SEA_LANTERN.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1) {
                        boolean checker = (((x >> 1) + (z >> 1)) & 1) == 0;
                        level.setBlock(pos.set(x, y, z), checker ? smoothSandstone : cutSandstone, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), sandstone, 2);
                    }
                }
            }
        }

        // 4 shadow-casting 2x2 cut-sandstone pillars down the hall
        int[][] pillars = {{-6, -2}, {5, -2}, {-6, 9}, {5, 9}};
        for (int[] p : pillars) {
            buildPillar(level, p[0], p[1], minY + 2, maxY - 2, cutSandstone);
        }

        // 8 hanging ceiling lanterns along both aisles
        int[] aisleZ = {-8, 0, 8, 15};
        for (int az : aisleZ) {
            level.setBlock(pos.set(-9, maxY - 2, az), hangingLantern, 2);
            level.setBlock(pos.set(9, maxY - 2, az), hangingLantern, 2);
        }
        // 4 hanging soul lanterns down the central nave
        for (int az : aisleZ) {
            level.setBlock(pos.set(0, maxY - 2, az), soulLantern, 2);
        }
        // 6 floor lanterns on plinths + 4 lit campfires
        int[][] floorLights = {{-11, -5}, {11, -5}, {-11, 5}, {11, 5}, {-4, 15}, {4, 15}};
        for (int[] fl : floorLights) {
            level.setBlock(pos.set(fl[0], minY + 2, fl[1]), cutSandstone, 2);
            level.setBlock(pos.set(fl[0], minY + 3, fl[1]), floorLantern, 2);
        }
        int[][] campfires = {{-3, 3}, {3, 3}, {-3, 12}, {3, 12}};
        for (int[] cf : campfires) {
            level.setBlock(pos.set(cf[0], minY + 2, cf[1]), litCampfire, 2);
        }
        // 4 wall torches on east/west walls + 2 glowstone/sea-lantern far-wall alcoves
        BlockState wallTorchEast = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.EAST);
        BlockState wallTorchWest = Blocks.WALL_TORCH.defaultBlockState().setValue(WallTorchBlock.FACING, Direction.WEST);
        level.setBlock(pos.set(minX + 2, minY + 5, -4), wallTorchEast, 2);
        level.setBlock(pos.set(minX + 2, minY + 5, 11), wallTorchEast, 2);
        level.setBlock(pos.set(maxX - 2, minY + 5, -4), wallTorchWest, 2);
        level.setBlock(pos.set(maxX - 2, minY + 5, 11), wallTorchWest, 2);
        level.setBlock(pos.set(-7, minY + 5, maxZ - 1), glowstone, 2);
        level.setBlock(pos.set(7, minY + 5, maxZ - 1), glowstone, 2);
        level.setBlock(pos.set(0, minY + 5, maxZ - 1), seaLantern, 2);

        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        targetX = 0.5;
        targetY = minY + 4.0;
        targetZ = -12.5;
        targetYaw = 0.0f;
        targetPitch = 4.0f;
        lockedDayTime = 18000L;
    }

    /**
     * {@code stress_stream_flythrough}: Dynamic Overworld chunk-streaming flight stress test at RD>=20.
     * Starts at an elevated vantage above natural Overworld terrain and flies ~160-180 blocks (~10-11 chunks)
     * across 16m Voxel/LightGrid, 32m TLAS snap, 64m TLAS anchor, and 128m ChunkArea borders while the
     * integrated server actively loads incoming chunks and unloads trailing chunks.
     */
    private static void setupStressStreamFlythroughScene(ServerLevel level, ServerPlayer player) {
        clearBenchWeather(level);
        applyCloudOverrides(0.42f, 0.30f, 10.0f, -1);

        int startBx = (int) Math.floor(player.getX());
        int startBz = Math.floorDiv((int) Math.floor(player.getZ()), 128) * 128 + 32;
        level.getChunk(startBx >> 4, startBz >> 4);
        int surfaceY = Math.max(64, level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, startBx, startBz));

        targetX = startBx + 0.5;
        targetY = Math.max(112.0, surfaceY + 26.0);
        targetZ = startBz + 0.5;
        targetYaw = 0.0f;
        targetPitch = 14.0f;
        lockedDayTime = 3500L;
    }

    /**
     * {@code stress_pan_360}: Continuous 360-degree camera-pan stress test overlooking dense forest
     * and natural terrain (150 deg/s then 260 deg/s) to expose disocclusion shattering and
     * {@code SectionGraph} BFS / chunk-upload hitches.
     */
    private static void setupStressPan360Scene(ServerLevel level) {
        setupGpForestScene(level);
        targetX = 0.5;
        targetY = 114.5;
        targetZ = 0.5;
        targetYaw = 0.0f;
        targetPitch = 14.0f;
        lockedDayTime = 3000L;
    }

    // =========================================================================
    // Wave Q5A: Automated Visual & Perf Regression Tour Arenas (visual_audit_tour)
    // Built in a dedicated Overworld corridor (Z = -660..-368, X = -12..912)
    // so they never overlap gameplay_tour, radiante_tour, or existing bench scenes.
    // =========================================================================

    static void prepareVisualAuditWaypoint(ServerLevel level, String waypointId) {
        if (level == null || waypointId == null) {
            return;
        }
        switch (waypointId) {
            case "va01_underwater_lanterns" -> setupVa01UnderwaterLanterns(level);
            case "va02_dock_water_overhang" -> setupVa02DockWaterOverhang(level);
            case "va03_puddle_shoreline" -> setupVa03PuddleShoreline(level);
            case "va04_ice_ring_reflections" -> setupVa04IceRingReflections(level);
            case "va05_grass_entity_shadows" -> setupVa05GrassEntityShadows(level);
            case "va06_day_clouds_foliage" -> setupVa06DayCloudsFoliage(level);
            case "va07_competing_torches_room" -> setupVa07CompetingTorchesRoom(level);
            case "va08_lime_glass_room" -> setupVa08LimeGlassRoom(level);
            case "va09_overhang_distant_ap" -> setupVa09OverhangDistantAp(level);
            case "va10_nether_lava_contrast" -> setupVa10NetherLavaContrast(level);
            default -> Initializer.LOGGER.warn("[HybridBench] Unknown visual_audit_tour waypoint '{}'", waypointId);
        }
    }

    private static void spawnStationaryMob(
            ServerLevel level, EntityType<? extends Mob> type, double x, double y, double z, float yaw) {
        Mob mob = type.create(level, EntitySpawnReason.COMMAND);
        if (mob != null) {
            mob.setPos(x, y, z);
            mob.setYRot(yaw);
            mob.setYHeadRot(yaw);
            mob.setNoAi(true);
            mob.setPersistenceRequired();
            mob.setInvulnerable(true);
            mob.setRemainingFireTicks(0);
            level.addFreshEntity(mob);
        }
    }

    /**
     * {@code va01_underwater_lanterns}: Submerged sunlit basin with waterlogged lanterns,
     * sea lanterns, and kelp beds (catches dim underwater lanterns &amp; underwater Window B RT shaft perf).
     */
    private static void setupVa01UnderwaterLanterns(ServerLevel level) {
        final int cx = 0, cz = -512;
        final int minX = cx - 12, maxX = cx + 12;
        final int minZ = cz - 12, maxZ = cz + 12;
        final int seabedY = 108;
        final int waterTopY = 116;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState sand = Blocks.SAND.defaultBlockState();
        BlockState prismarine = Blocks.PRISMARINE_BRICKS.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState seaLantern = Blocks.SEA_LANTERN.defaultBlockState();
        BlockState waterLantern = Blocks.LANTERN.defaultBlockState()
                .setValue(LanternBlock.HANGING, false)
                .setValue(LanternBlock.WATERLOGGED, true);
        BlockState hangingWaterLantern = Blocks.LANTERN.defaultBlockState()
                .setValue(LanternBlock.HANGING, true)
                .setValue(LanternBlock.WATERLOGGED, true);
        BlockState hangingWaterSoulLantern = Blocks.SOUL_LANTERN.defaultBlockState()
                .setValue(LanternBlock.HANGING, true)
                .setValue(LanternBlock.WATERLOGGED, true);
        BlockState kelpPlant = Blocks.KELP_PLANT.defaultBlockState();
        BlockState kelpTop = Blocks.KELP.defaultBlockState();
        BlockState seagrass = Blocks.SEAGRASS.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                boolean rim = (x == minX || x == maxX || z == minZ || z == maxZ);
                level.setBlock(pos.set(x, seabedY - 1, z), stone, 2);
                level.setBlock(pos.set(x, seabedY, z),
                        (rim || (((x + z) & 2) == 0)) ? prismarine : sand, 2);
                for (int y = seabedY + 1; y <= waterTopY; y++) {
                    level.setBlock(pos.set(x, y, z), rim ? prismarine : water, 2);
                }
                for (int y = waterTopY + 1; y <= waterTopY + 12; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Submerged prismarine arch at z = cz (9m ahead of camera) with hanging waterlogged lanterns
        for (int y = seabedY + 1; y <= seabedY + 6; y++) {
            level.setBlock(pos.set(cx - 2, y, cz), prismarine, 2);
            level.setBlock(pos.set(cx + 2, y, cz), prismarine, 2);
        }
        for (int x = cx - 2; x <= cx + 2; x++) {
            level.setBlock(pos.set(x, seabedY + 6, cz), prismarine, 2);
        }
        level.setBlock(pos.set(cx - 1, seabedY + 5, cz), hangingWaterLantern, 2);
        level.setBlock(pos.set(cx, seabedY + 5, cz), hangingWaterSoulLantern, 2);
        level.setBlock(pos.set(cx + 1, seabedY + 5, cz), hangingWaterLantern, 2);

        // Standing waterlogged lanterns on prismarine pedestals at 5m & 10m
        int[][] lanternPosts = {
                {cx - 3, seabedY + 1, cz - 4}, {cx + 3, seabedY + 1, cz - 4},
                {cx - 3, seabedY + 2, cz + 2}, {cx + 3, seabedY + 2, cz + 2}
        };
        for (int[] lp : lanternPosts) {
            for (int y = seabedY + 1; y <= lp[1]; y++) {
                level.setBlock(pos.set(lp[0], y, lp[2]), prismarine, 2);
            }
            level.setBlock(pos.set(lp[0], lp[1] + 1, lp[2]), waterLantern, 2);
        }

        // Sea lanterns along the seabed and far wall for side-by-side underwater intensity comparison
        level.setBlock(pos.set(cx - 4, seabedY + 1, cz - 2), seaLantern, 2);
        level.setBlock(pos.set(cx + 4, seabedY + 1, cz - 2), seaLantern, 2);
        level.setBlock(pos.set(cx, seabedY + 1, cz + 4), seaLantern, 2);
        level.setBlock(pos.set(cx - 3, seabedY + 2, cz + 7), prismarine, 2);
        level.setBlock(pos.set(cx - 3, seabedY + 3, cz + 7), seaLantern, 2);
        level.setBlock(pos.set(cx + 3, seabedY + 2, cz + 7), prismarine, 2);
        level.setBlock(pos.set(cx + 3, seabedY + 3, cz + 7), seaLantern, 2);

        // Kelp columns & seagrass framing left, right, and midground (leaving camera lane clear)
        int[][] kelpCols = {
                {cx - 6, cz - 6, 5}, {cx + 6, cz - 6, 5}, {cx - 5, cz - 3, 6}, {cx + 5, cz - 3, 6},
                {cx - 7, cz + 1, 6}, {cx + 7, cz + 1, 5}, {cx - 4, cz + 4, 5}, {cx + 4, cz + 4, 6},
                {cx - 6, cz + 7, 6}, {cx + 6, cz + 7, 6}, {cx - 2, cz + 8, 5}, {cx + 2, cz + 8, 5}
        };
        for (int[] kc : kelpCols) {
            int kx = kc[0], kz = kc[1], kh = kc[2];
            for (int dy = 1; dy < kh; dy++) {
                level.setBlock(pos.set(kx, seabedY + dy, kz), kelpPlant, 2);
            }
            level.setBlock(pos.set(kx, seabedY + kh, kz), kelpTop, 2);
        }
        for (int z = cz - 5; z <= cz + 8; z += 2) {
            for (int x = cx - 8; x <= cx + 8; x += 3) {
                if (Math.abs(x - cx) <= 1 && z <= cz - 2) {
                    continue;
                }
                if (level.getBlockState(pos.set(x, seabedY + 1, z)).is(Blocks.WATER)) {
                    level.setBlock(pos, seagrass, 2);
                }
            }
        }
    }

    /**
     * {@code va02_dock_water_overhang}: Standing under a low wooden dock roof looking out across
     * open water toward a distant wooden boathouse (catches warped dock streaks &amp; translucent water perf).
     */
    private static void setupVa02DockWaterOverhang(ServerLevel level) {
        final int cx = 128, cz = -512;
        final int minX = cx - 18, maxX = cx + 18;
        final int minZ = cz - 18, maxZ = cz + 26;
        final int seabedY = 107;
        final int waterY = 112;
        final int deckY = 113;
        final int roofY = 116;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState sand = Blocks.SAND.defaultBlockState();
        BlockState sandstone = Blocks.SANDSTONE.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState oakPlanks = Blocks.OAK_PLANKS.defaultBlockState();
        BlockState oakLog = Blocks.OAK_LOG.defaultBlockState();
        BlockState oakFence = Blocks.OAK_FENCE.defaultBlockState();
        BlockState sprucePlanks = Blocks.SPRUCE_PLANKS.defaultBlockState();
        BlockState spruceTopSlab = Blocks.SPRUCE_SLAB.defaultBlockState().setValue(SlabBlock.TYPE, SlabType.TOP);
        BlockState oakLeaves = Blocks.OAK_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState hangingLantern = Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true);

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                boolean rim = (x == minX || x == maxX || z == minZ || z == maxZ);
                level.setBlock(pos.set(x, seabedY - 1, z), stone, 2);
                level.setBlock(pos.set(x, seabedY, z), rim ? stone : sand, 2);
                for (int y = seabedY + 1; y <= waterY; y++) {
                    level.setBlock(pos.set(x, y, z), rim ? (y == waterY ? sandstone : stone) : water, 2);
                }
                for (int y = waterY + 1; y <= waterY + 18; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Covered wooden dock at south end (z in [cz-16..cz-6], x in [cx-6..cx+6])
        for (int z = cz - 16; z <= cz - 6; z++) {
            for (int x = cx - 6; x <= cx + 6; x++) {
                level.setBlock(pos.set(x, deckY, z), oakPlanks, 2);
                level.setBlock(pos.set(x, roofY, z), sprucePlanks, 2);
            }
        }
        // Low overhanging eaves extending 2 blocks over the water edge
        for (int x = cx - 6; x <= cx + 6; x++) {
            level.setBlock(pos.set(x, roofY, cz - 5), sprucePlanks, 2);
            level.setBlock(pos.set(x, roofY, cz - 4), spruceTopSlab, 2);
        }
        // Dock support pilings into water & corner posts supporting the low roof
        int[][] dockPosts = {
                {cx - 6, cz - 16}, {cx + 6, cz - 16},
                {cx - 6, cz - 11}, {cx + 6, cz - 11},
                {cx - 6, cz - 6}, {cx + 6, cz - 6}
        };
        for (int[] dp : dockPosts) {
            for (int y = seabedY; y <= roofY - 1; y++) {
                level.setBlock(pos.set(dp[0], y, dp[1]), oakLog, 2);
            }
        }
        // Hanging lanterns under the low eaves
        level.setBlock(pos.set(cx - 4, roofY - 1, cz - 6), hangingLantern, 2);
        level.setBlock(pos.set(cx + 4, roofY - 1, cz - 6), hangingLantern, 2);

        // Side wooden finger pier jutting out over water so pilings & beams reflect at grazing angles
        for (int z = cz - 5; z <= cz + 8; z++) {
            for (int x = cx - 8; x <= cx - 6; x++) {
                level.setBlock(pos.set(x, deckY, z), oakPlanks, 2);
            }
            if ((z & 3) == 0) {
                for (int y = seabedY; y <= deckY; y++) {
                    level.setBlock(pos.set(cx - 8, y, z), oakLog, 2);
                    level.setBlock(pos.set(cx - 6, y, z), oakLog, 2);
                }
                level.setBlock(pos.set(cx - 8, deckY + 1, z), oakFence, 2);
            }
        }
        level.setBlock(pos.set(cx - 8, deckY + 2, cz + 8), Blocks.LANTERN.defaultBlockState(), 2);

        // Far shore timber boathouse & oak trees (z = cz+20..cz+25) for rich water reflections
        for (int z = cz + 20; z <= cz + 25; z++) {
            for (int x = cx - 16; x <= cx + 16; x++) {
                level.setBlock(pos.set(x, deckY, z), Blocks.GRASS_BLOCK.defaultBlockState(), 2);
            }
        }
        for (int y = deckY + 1; y <= deckY + 5; y++) {
            for (int z = cz + 21; z <= cz + 24; z++) {
                for (int x = cx - 4; x <= cx + 4; x++) {
                    boolean shell = (x == cx - 4 || x == cx + 4 || z == cz + 21 || z == cz + 24 || y == deckY + 5);
                    if (shell) {
                        boolean corner = (x == cx - 4 || x == cx + 4) && (z == cz + 21 || z == cz + 24);
                        level.setBlock(pos.set(x, y, z), corner ? oakLog : (y == deckY + 5 ? sprucePlanks : oakPlanks), 2);
                    }
                }
            }
        }
        buildDeterministicTree(level, cx - 11, deckY + 1, cz + 22, 6, oakLog, oakLeaves, 3);
        buildDeterministicTree(level, cx + 11, deckY + 1, cz + 22, 7, oakLog, oakLeaves, 3);
    }

    /**
     * {@code va03_puddle_shoreline}: Heavy-rain flat stone/grass shoreline platform viewed at a
     * grazing angle toward the low morning sun (catches jagged black-rimmed puddles &amp; texture sharpness).
     */
    private static void setupVa03PuddleShoreline(ServerLevel level) {
        final int cx = 256, cz = -640;
        final int minX = cx - 17, maxX = cx + 17;
        final int minZ = cz - 17, maxZ = cz + 17;
        final int floorY = 112;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState cobble = Blocks.COBBLESTONE.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState coarseDirt = Blocks.COARSE_DIRT.defaultBlockState();
        BlockState gravel = Blocks.GRAVEL.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState oakFence = Blocks.OAK_FENCE.defaultBlockState();
        BlockState lantern = Blocks.LANTERN.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                // Solid stone sub-base so gravel never falls
                level.setBlock(pos.set(x, floorY - 1, z), stone, 2);
                boolean waterRim = (z == maxZ || x == minX || x == maxX);
                boolean inShoreWater = (z >= cz + 11 && z <= maxZ - 1 && x >= minX + 1 && x <= maxX - 1);
                BlockState top;
                if (inShoreWater) {
                    top = water;
                } else if (waterRim && z >= cz + 10) {
                    top = cobble;
                } else if (z <= cz - 6) {
                    top = ((detHash(x, z) & 3) == 0) ? coarseDirt : grass;
                } else if (z <= cz + 1) {
                    top = (((x + z) & 1) == 0) ? stoneBricks : cobble;
                } else if (z <= cz + 7) {
                    top = ((detHash(x * 3, z * 5) & 3) == 0) ? gravel : stone;
                } else {
                    top = ((x & 1) == 0) ? cobble : gravel;
                }
                level.setBlock(pos.set(x, floorY, z), top, 2);

                for (int y = floorY + 1; y <= floorY + 18; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Far shoreline posts & lanterns along +X edge for grazing puddle reflections
        int[][] posts = {{cx + 12, cz - 5}, {cx + 12, cz + 5}, {cx + 14, cz}};
        for (int[] p : posts) {
            level.setBlock(pos.set(p[0], floorY + 1, p[1]), cobble, 2);
            level.setBlock(pos.set(p[0], floorY + 2, p[1]), oakFence, 2);
            level.setBlock(pos.set(p[0], floorY + 3, p[1]), lantern, 2);
        }
    }

    /**
     * {@code va04_ice_ring_reflections}: Frozen ice lake viewed at a grazing angle with nearby
     * spruce trees &amp; high-contrast blocks (catches ice shadow punch-through, circular ring, reflection cutoff).
     */
    private static void setupVa04IceRingReflections(ServerLevel level) {
        final int cx = 256, cz = -512;
        final int minX = cx - 22, maxX = cx + 22;
        final int minZ = cz - 22, maxZ = cz + 22;
        final int seabedY = 109;
        final int iceY = 112;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState water = Blocks.WATER.defaultBlockState();
        BlockState ice = Blocks.ICE.defaultBlockState();
        BlockState packedIce = Blocks.PACKED_ICE.defaultBlockState();
        BlockState blueIce = Blocks.BLUE_ICE.defaultBlockState();
        BlockState snowBlock = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState snowLayer = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        BlockState spruceLog = Blocks.SPRUCE_LOG.defaultBlockState();
        BlockState spruceLeaves = Blocks.SPRUCE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);
        BlockState bricks = Blocks.BRICKS.defaultBlockState();
        BlockState redWool = Blocks.RED_WOOL.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                boolean onLake = (x >= cx - 16 && x <= cx + 16 && z >= cz - 16 && z <= cz + 16);
                level.setBlock(pos.set(x, seabedY, z), stone, 2);
                if (onLake) {
                    level.setBlock(pos.set(x, seabedY + 1, z), water, 2);
                    level.setBlock(pos.set(x, seabedY + 2, z), water, 2);
                    BlockState iceBlock;
                    if (x >= cx - 11 && x <= cx - 9) {
                        iceBlock = packedIce;
                    } else if (x >= cx + 9 && x <= cx + 11) {
                        iceBlock = blueIce;
                    } else {
                        iceBlock = ice;
                    }
                    level.setBlock(pos.set(x, iceY, z), iceBlock, 2);
                } else {
                    level.setBlock(pos.set(x, seabedY + 1, z), stone, 2);
                    level.setBlock(pos.set(x, seabedY + 2, z), stone, 2);
                    level.setBlock(pos.set(x, iceY, z), snowBlock, 2);
                }
                for (int y = iceY + 1; y <= iceY + 22; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // East-bank spruce trees & tall pillars (+X) casting long morning shadows across the ice
        int[][] trees = {
                {cx + 18, cz - 8}, {cx + 18, cz + 2}, {cx + 18, cz + 12},
                {cx - 18, cz - 4}, {cx - 18, cz + 10},
                {cx - 8, cz + 18}, {cx + 8, cz + 18}, {cx, cz + 19}
        };
        for (int[] t : trees) {
            buildSnowySpruceTree(level, t[0], iceY + 1, t[1], 10, spruceLog, spruceLeaves, snowLayer);
        }
        // High-contrast blocks on east & north banks for sharp reflection & shadow punch-through checks
        for (int y = iceY + 1; y <= iceY + 6; y++) {
            level.setBlock(pos.set(cx + 17, y, cz - 3), bricks, 2);
            level.setBlock(pos.set(cx + 17, y, cz + 7), redWool, 2);
            level.setBlock(pos.set(cx - 4, y, cz + 17), bricks, 2);
            level.setBlock(pos.set(cx + 4, y, cz + 17), stoneBricks, 2);
        }
    }

    /**
     * {@code va05_grass_entity_shadows}: Low-sun flat grass meadow with stationary sheep &amp; mobs
     * at 8m, 20m, and 35m (catches entity &amp; grass shadow distance cutoffs).
     */
    private static void setupVa05GrassEntityShadows(ServerLevel level) {
        final int cx = 384, cz = -512;
        final int minX = cx - 18, maxX = cx + 18;
        final int minZ = cz - 8, maxZ = cz + 48;
        final int floorY = 112;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        // Clear any prior entities in the meadow so repeated runs stay deterministic
        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX - 2, floorY - 2, minZ - 2, maxX + 2, floorY + 16, maxZ + 2),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState shortGrass = Blocks.SHORT_GRASS.defaultBlockState();
        BlockState fern = Blocks.FERN.defaultBlockState();
        BlockState poppy = Blocks.POPPY.defaultBlockState();
        BlockState dandelion = Blocks.DANDELION.defaultBlockState();

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                level.setBlock(pos.set(x, floorY - 1, z), dirt, 2);
                level.setBlock(pos.set(x, floorY, z), grass, 2);
                for (int y = floorY + 1; y <= floorY + 16; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
                // Scatter grass tufts across the meadow while keeping immediate entity pads clean
                boolean nearCam = (Math.abs(x - cx) <= 2 && z <= cz - 2);
                boolean nearEntityBand = (Math.abs(x - cx) <= 6
                        && (Math.abs(z - (cz + 4)) <= 1 || Math.abs(z - (cz + 16)) <= 1 || Math.abs(z - (cz + 31)) <= 1));
                if (!nearCam && !nearEntityBand) {
                    int h = detHash(x * 7, z * 11) & 15;
                    if (h < 5) {
                        level.setBlock(pos.set(x, floorY + 1, z), shortGrass, 2);
                    } else if (h == 5) {
                        level.setBlock(pos.set(x, floorY + 1, z), fern, 2);
                    } else if (h == 6) {
                        level.setBlock(pos.set(x, floorY + 1, z), poppy, 2);
                    } else if (h == 7) {
                        level.setBlock(pos.set(x, floorY + 1, z), dandelion, 2);
                    }
                }
            }
        }

        // Camera is at (cx + 0.5, 114.2, cz - 4.5) = (384.5, 114.2, -516.5) looking +Z:
        // 8m -> z = -508.5 (cz + 3.5); 20m -> z = -496.5 (cz + 15.5); 35m -> z = -481.5 (cz + 30.5)
        double ey = floorY + 1.0;
        // 8m row
        spawnStationaryMob(level, EntityType.SHEEP, cx - 1.5, ey, cz + 3.5, 165.0f);
        spawnStationaryMob(level, EntityType.SHEEP, cx + 2.5, ey, cz + 3.5, 195.0f);
        // 20m row
        spawnStationaryMob(level, EntityType.SHEEP, cx - 2.5, ey, cz + 15.5, 170.0f);
        spawnStationaryMob(level, EntityType.COW, cx + 0.5, ey, cz + 15.5, 180.0f);
        spawnStationaryMob(level, EntityType.SHEEP, cx + 3.5, ey, cz + 15.5, 190.0f);
        // 35m row
        spawnStationaryMob(level, EntityType.SHEEP, cx - 3.0, ey, cz + 30.5, 175.0f);
        spawnStationaryMob(level, EntityType.IRON_GOLEM, cx + 0.5, ey, cz + 30.5, 180.0f);
        spawnStationaryMob(level, EntityType.SHEEP, cx + 4.0, ey, cz + 30.5, 185.0f);
    }

    /**
     * {@code va06_day_clouds_foliage}: Midday ({@code time=5000}) spruce forest glade looking across
     * spruce canopies and bright cumulus sky (catches grey clouds &amp; foliage shadow quality).
     */
    private static void setupVa06DayCloudsFoliage(ServerLevel level) {
        final int cx = 512, cz = -512;
        final int minX = cx - 28, maxX = cx + 28;
        final int minZ = cz - 20, maxZ = cz + 38;
        final int baseY = 112;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState dirt = Blocks.DIRT.defaultBlockState();
        BlockState grass = Blocks.GRASS_BLOCK.defaultBlockState();
        BlockState podzol = Blocks.PODZOL.defaultBlockState();
        BlockState moss = Blocks.MOSS_BLOCK.defaultBlockState();
        BlockState fern = Blocks.FERN.defaultBlockState();
        BlockState shortGrass = Blocks.SHORT_GRASS.defaultBlockState();
        BlockState spruceLog = Blocks.SPRUCE_LOG.defaultBlockState();
        BlockState spruceLeaves = Blocks.SPRUCE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);

        for (int z = minZ; z <= maxZ; z++) {
            for (int x = minX; x <= maxX; x++) {
                int hill = (int) Math.round(Math.sin((x - cx) * 0.14) * 1.2 + Math.cos((z - cz) * 0.12) * 1.2);
                int sy = baseY + hill;
                level.setBlock(pos.set(x, sy - 2, z), dirt, 2);
                level.setBlock(pos.set(x, sy - 1, z), dirt, 2);
                int h = detHash(x, z) & 7;
                level.setBlock(pos.set(x, sy, z), (h < 2) ? podzol : (h == 2 ? moss : grass), 2);
                for (int y = sy + 1; y <= baseY + 26; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
                if (z > cz - 14 && (detHash(x * 3, z * 5) & 15) < 3) {
                    level.setBlock(pos.set(x, sy + 1, z), ((detHash(x, z) & 1) == 0) ? fern : shortGrass, 2);
                }
            }
        }

        // Dense deterministic spruce forest with a clean central viewing glade
        for (int tz = cz - 8; tz <= cz + 32; tz += 7) {
            for (int tx = cx - 24; tx <= cx + 24; tx += 7) {
                int jx = tx + ((detHash(tx, tz) & 3) - 1);
                int jz = tz + (((detHash(tx, tz) >>> 4) & 3) - 1);
                if (Math.abs(jx - cx) <= 4 && jz <= cz + 2) {
                    continue;
                }
                int hill = (int) Math.round(Math.sin((jx - cx) * 0.14) * 1.2 + Math.cos((jz - cz) * 0.12) * 1.2);
                int sy = baseY + hill + 1;
                int trunkH = 9 + (Math.abs(detHash(jx, jz)) % 5);
                buildSpruceTreeNoSnow(level, jx, sy, jz, trunkH, spruceLog, spruceLeaves);
            }
        }
    }

    private static void buildSpruceTreeNoSnow(
            ServerLevel level, int tx, int baseY, int tz, int trunkH, BlockState log, BlockState leaves) {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        for (int dy = 0; dy < trunkH; dy++) {
            level.setBlock(pos.set(tx, baseY + dy, tz), log, 2);
        }
        for (int dy = 3; dy <= trunkH + 1; dy++) {
            int r = (dy >= trunkH) ? 1 : ((dy >= trunkH - 3) ? 2 : 3);
            for (int dz = -r; dz <= r; dz++) {
                for (int dx = -r; dx <= r; dx++) {
                    if (dx == 0 && dz == 0 && dy < trunkH) {
                        continue;
                    }
                    if (Math.abs(dx) + Math.abs(dz) <= r + 1 && dx * dx + dz * dz <= r * r + 1) {
                        level.setBlock(pos.set(tx + dx, baseY + dy, tz + dz), leaves, 2);
                    }
                }
            }
        }
        level.setBlock(pos.set(tx, baseY + trunkH + 2, tz), leaves, 2);
    }

    /**
     * {@code va07_competing_torches_room}: Sealed 2-block-thick white-concrete room with polished
     * deepslate floor and exactly 1 soul torch + 1 normal torch + 1 redstone torch (catches
     * cyan/orange SVGF blotches, floor specular, redstone 4m circle, and normal torch square seam).
     */
    private static void setupVa07CompetingTorchesRoom(ServerLevel level) {
        final int cx = 640, cz = -512;
        final int minX = cx - 10, maxX = cx + 10;
        final int minY = 111, maxY = 121;
        final int minZ = cz - 10, maxZ = cz + 12;
        ensureChunksLoaded(level, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState whiteConcrete = Blocks.WHITE_CONCRETE.defaultBlockState();
        BlockState polishedDeepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1) {
                        level.setBlock(pos.set(x, y, z), polishedDeepslate, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), whiteConcrete, 2);
                    }
                }
            }
        }

        // Discard stray entities inside the sealed chamber
        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        // Exactly 3 competing torches on the polished deepslate floor (y = 113)
        level.setBlock(pos.set(cx - 5, minY + 2, cz + 4), Blocks.SOUL_TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(cx + 1, minY + 2, cz + 8), Blocks.TORCH.defaultBlockState(), 2);
        level.setBlock(pos.set(cx + 6, minY + 2, cz + 2),
                Blocks.REDSTONE_TORCH.defaultBlockState().setValue(RedstoneTorchBlock.LIT, true), 2);
    }

    /**
     * {@code va08_lime_glass_room}: Enclosed white-concrete sunlit room with large east lime
     * stained-glass windows and a polished floor strip (catches lime GI bounce &amp; indoor stained-glass reflections).
     */
    private static void setupVa08LimeGlassRoom(ServerLevel level) {
        final int cx = 768, cz = -640;
        final int minX = cx - 9, maxX = cx + 9;
        final int minY = 111, maxY = 120;
        final int minZ = cz - 8, maxZ = cz + 8;
        ensureChunksLoaded(level, minX, maxX + 24, minZ - 2, maxZ + 2);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState whiteConcrete = Blocks.WHITE_CONCRETE.defaultBlockState();
        BlockState polishedDeepslate = Blocks.POLISHED_DEEPSLATE.defaultBlockState();
        BlockState smoothQuartz = Blocks.SMOOTH_QUARTZ.defaultBlockState();
        BlockState limeGlass = Blocks.LIME_STAINED_GLASS.defaultBlockState();

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean isWindow = (x >= maxX - 1 && z >= cz - 4 && z <= cz + 4 && z != cz
                            && y >= minY + 2 && y <= maxY - 3);
                    boolean interior = (x >= minX + 2 && x <= maxX - 2
                            && y >= minY + 2 && y <= maxY - 2
                            && z >= minZ + 2 && z <= maxZ - 2);
                    if (isWindow) {
                        // Single-layer lime stained glass at x = maxX - 1, clear air at x = maxX
                        level.setBlock(pos.set(x, y, z), (x == maxX - 1) ? limeGlass : air, 2);
                    } else if (interior) {
                        level.setBlock(pos.set(x, y, z), air, 2);
                    } else if (y == minY + 1) {
                        BlockState floorBlock;
                        if (x >= minX + 2 && x <= minX + 4) {
                            floorBlock = polishedDeepslate;
                        } else if (x == minX + 5) {
                            floorBlock = smoothQuartz;
                        } else {
                            floorBlock = whiteConcrete;
                        }
                        level.setBlock(pos.set(x, y, z), floorBlock, 2);
                    } else {
                        level.setBlock(pos.set(x, y, z), whiteConcrete, 2);
                    }
                }
            }
        }

        // Clear exterior east of the lime windows so morning sun (dayTime=1500) pours in unobstructed
        for (int z = minZ - 2; z <= maxZ + 2; z++) {
            for (int x = maxX + 1; x <= maxX + 22; x++) {
                level.setBlock(pos.set(x, minY, z), whiteConcrete, 2);
                for (int y = minY + 1; y <= maxY + 12; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        for (Entity e : level.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }
    }

    /**
     * {@code va09_overhang_distant_ap}: Standing on a floating platform at {@code Y=90} under a
     * 6-block-thick floating roof looking out at a distant terrain ridge &amp; sky (catches
     * floating-structure atmosphere/cave-guard artifacts &amp; distant aerial perspective).
     */
    private static void setupVa09OverhangDistantAp(ServerLevel level) {
        final int cx = 768, cz = -512;
        final int floorY = 89;
        ensureChunksLoaded(level, cx - 18, cx + 18, cz - 14, cz + 36);
        ensureChunksLoaded(level, cx - 48, cx + 48, cz + 92, cz + 144);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState stoneBricks = Blocks.STONE_BRICKS.defaultBlockState();
        BlockState deepslateBricks = Blocks.DEEPSLATE_BRICKS.defaultBlockState();
        BlockState oakFence = Blocks.OAK_FENCE.defaultBlockState();
        BlockState stone = Blocks.STONE.defaultBlockState();
        BlockState snowBlock = Blocks.SNOW_BLOCK.defaultBlockState();
        BlockState snowLayer = Blocks.SNOW.defaultBlockState().setValue(SnowLayerBlock.LAYERS, 1);
        BlockState spruceLog = Blocks.SPRUCE_LOG.defaultBlockState();
        BlockState spruceLeaves = Blocks.SPRUCE_LEAVES.defaultBlockState().setValue(LeavesBlock.PERSISTENT, true);

        // Clear immediate surroundings around and in front of the floating overhang
        for (int z = cz - 12; z <= cz + 32; z++) {
            for (int x = cx - 16; x <= cx + 16; x++) {
                for (int y = floorY - 4; y <= floorY + 26; y++) {
                    pos.set(x, y, z);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 2);
                    }
                }
            }
        }

        // Small floating platform at Y=89 (player feet at Y=90.0) + front railing
        for (int z = cz - 5; z <= cz + 4; z++) {
            for (int x = cx - 5; x <= cx + 5; x++) {
                level.setBlock(pos.set(x, floorY, z), stoneBricks, 2);
            }
        }
        for (int x = cx - 5; x <= cx + 5; x++) {
            level.setBlock(pos.set(x, floorY + 1, cz + 4), oakFence, 2);
        }
        // Two thin rear corner pillars connecting platform to the 6-block-thick floating roof
        for (int y = floorY + 1; y <= floorY + 4; y++) {
            level.setBlock(pos.set(cx - 5, y, cz - 5), deepslateBricks, 2);
            level.setBlock(pos.set(cx + 5, y, cz - 5), deepslateBricks, 2);
        }

        // 6-block-thick solid floating roof directly overhead (Y = 94..99)
        for (int y = floorY + 5; y <= floorY + 10; y++) {
            BlockState layerBlock = (y == floorY + 5 || y == floorY + 10) ? deepslateBricks : stoneBricks;
            for (int z = cz - 10; z <= cz + 8; z++) {
                for (int x = cx - 12; x <= cx + 12; x++) {
                    level.setBlock(pos.set(x, y, z), layerBlock, 2);
                }
            }
        }

        // Deterministic distant alpine ridge in the AP zone (z = cz+96..cz+136 -> 96..136m away)
        for (int z = cz + 96; z <= cz + 136; z++) {
            for (int x = cx - 44; x <= cx + 44; x++) {
                double dx = (x - cx) * 0.08;
                double dz = (z - (cz + 96)) * 0.075;
                int topY = (int) Math.round(96.0 + Math.sin(dz) * 14.0 + Math.cos(dx) * 6.0);
                for (int y = topY - 3; y <= topY + 12; y++) {
                    if (y < topY) {
                        level.setBlock(pos.set(x, y, z), stone, 2);
                    } else if (y == topY) {
                        level.setBlock(pos.set(x, y, z), (topY >= 103) ? snowBlock : stone, 2);
                    } else {
                        pos.set(x, y, z);
                        if (!level.getBlockState(pos).isAir()) {
                            level.setBlock(pos, air, 2);
                        }
                    }
                }
            }
        }
        for (int tz = cz + 100; tz <= cz + 132; tz += 10) {
            for (int tx = cx - 36; tx <= cx + 36; tx += 10) {
                double dx = (tx - cx) * 0.08;
                double dz = (tz - (cz + 96)) * 0.075;
                int topY = (int) Math.round(96.0 + Math.sin(dz) * 14.0 + Math.cos(dx) * 6.0);
                buildSnowySpruceTree(level, tx, topY + 1, tz, 9, spruceLog, spruceLeaves, snowLayer);
            }
        }
    }

    /**
     * {@code va10_nether_lava_contrast}: Sealed 2-block-thick dark basalt/netherrack cavern in
     * {@link Level#OVERWORLD} (zero sky light -> {@code adapted_exp ~ 1.8-2.2}) with a sunken lava
     * pool and stepped flowing/falling lava cascade (catches washed-out flat AgX lava contrast
     * without triggering a cross-dimension reload during {@code visual_audit_tour}).
     */
    private static void setupVa10NetherLavaContrast(ServerLevel dest) {
        final int cx = 896, cy = 113, cz = -512;
        final int baseY = cy - 4;
        final int minX = cx - 12, maxX = cx + 12;
        final int minY = baseY - 1, maxY = cy + 10;
        final int minZ = cz - 11, maxZ = cz + 15;
        ensureChunksLoaded(dest, minX, maxX, minZ, maxZ);

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        BlockState air = Blocks.AIR.defaultBlockState();
        BlockState netherrack = Blocks.NETHERRACK.defaultBlockState();
        BlockState smoothBasalt = Blocks.SMOOTH_BASALT.defaultBlockState();
        BlockState polishedBasalt = Blocks.POLISHED_BASALT.defaultBlockState();
        BlockState blackstone = Blocks.BLACKSTONE.defaultBlockState();
        BlockState lavaSource = Blocks.LAVA.defaultBlockState();
        BlockState lavaFlow2 = Blocks.LAVA.defaultBlockState().setValue(LiquidBlock.LEVEL, 2);
        BlockState lavaFlow4 = Blocks.LAVA.defaultBlockState().setValue(LiquidBlock.LEVEL, 4);
        BlockState lavaFall = Blocks.LAVA.defaultBlockState().setValue(LiquidBlock.LEVEL, 8);

        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    boolean shell = (x <= minX + 1 || x >= maxX - 1
                            || z <= minZ + 1 || z >= maxZ - 1
                            || y <= minY + 1 || y >= maxY - 1);
                    boolean inPool = (x >= cx - 6 && x <= cx + 6 && z >= cz && z <= cz + 10);
                    if (shell) {
                        dest.setBlock(pos.set(x, y, z), ((detHash(x, z) & 3) == 0) ? blackstone : netherrack, 2);
                    } else if (y == baseY + 1) {
                        dest.setBlock(pos.set(x, y, z), netherrack, 2);
                    } else if (y == baseY + 2) {
                        dest.setBlock(pos.set(x, y, z), inPool ? lavaSource : smoothBasalt, 2);
                    } else if (y == baseY + 3 && !inPool) {
                        BlockState rim = (z == cz - 1 || Math.abs(x - cx) == 7) ? blackstone
                                : (((detHash(x, z) & 1) == 0) ? smoothBasalt : netherrack);
                        dest.setBlock(pos.set(x, y, z), rim, 2);
                    } else {
                        dest.setBlock(pos.set(x, y, z), air, 2);
                    }
                }
            }
        }

        // Discard stray entities inside the sealed cavern
        for (Entity e : dest.getEntitiesOfClass(Entity.class,
                new AABB(minX, minY, minZ, maxX + 1, maxY + 1, maxZ + 1),
                ent -> !(ent instanceof Player))) {
            e.discard();
        }

        // Stepped basalt/netherrack spillway on back wall (z = cz+11..cz+13) for flowing lava cascade
        for (int x = cx - 4; x <= cx + 4; x++) {
            for (int y = baseY + 2; y <= baseY + 7; y++) {
                dest.setBlock(pos.set(x, y, cz + 13), netherrack, 2);
            }
            for (int y = baseY + 2; y <= baseY + 6; y++) {
                dest.setBlock(pos.set(x, y, cz + 12), smoothBasalt, 2);
            }
            for (int y = baseY + 2; y <= baseY + 4; y++) {
                dest.setBlock(pos.set(x, y, cz + 11), blackstone, 2);
            }
        }

        // Deterministic flowing lava cascade: source -> sloped flow -> falling curtain into pool
        for (int x = cx - 1; x <= cx + 1; x++) {
            dest.setBlock(pos.set(x, baseY + 8, cz + 13), lavaSource, 2);
            dest.setBlock(pos.set(x, baseY + 7, cz + 12), lavaFlow2, 2);
            dest.setBlock(pos.set(x, baseY + 6, cz + 11), lavaFall, 2);
            dest.setBlock(pos.set(x, baseY + 5, cz + 11), lavaFlow2, 2);
            dest.setBlock(pos.set(x, baseY + 4, cz + 10), lavaFall, 2);
            dest.setBlock(pos.set(x, baseY + 3, cz + 10), lavaFall, 2);
        }
        // Lateral sloped lava tongues over the dark basalt step for multi-level brightness contrast
        dest.setBlock(pos.set(cx - 2, baseY + 5, cz + 11), lavaFlow4, 2);
        dest.setBlock(pos.set(cx + 2, baseY + 5, cz + 11), lavaFlow4, 2);

        // Framing dark polished basalt columns beside the lava pool
        buildPillar(dest, cx - 8, cz + 4, baseY + 4, cy + 8, polishedBasalt);
        buildPillar(dest, cx + 7, cz + 4, baseY + 4, cy + 8, polishedBasalt);
    }
}
