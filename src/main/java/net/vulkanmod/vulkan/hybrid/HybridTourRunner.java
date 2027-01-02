package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.Level;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.profiling.hud.CpuFrameTimings;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.memory.MemoryManager;

import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Continuous multi-waypoint benchmark tour runner ({@code radiante_tour}, {@code gameplay_tour},
 * and {@code visual_audit_tour}) with zero screenshot timing pollution, per-waypoint + full-tour
 * Wall/GPU/GC/CPU/Top-10-spike forensics, and deterministic time/weather/cloud lock.
 *
 * <p>{@code radiante_tour} and {@code gameplay_tour} are strictly non-destructive (never call
 * {@code setBlock}); {@code visual_audit_tour} builds tiny self-contained deterministic regression
 * arenas in a dedicated corridor away from all existing tours. Every waypoint follows:
 * {@code TELEPORT_SETTLE} -&gt; (optional {@code PRE_TURN}) -&gt; {@code ARRIVAL_CAPTURE} (unmeasured)
 * -&gt; {@code PRE_MEASURE_COOLDOWN} (2f) -&gt; {@code MEASURE} (100% screenshot-free &amp; disk-I/O-free)
 * -&gt; {@code STEADY_CAPTURE} (unmeasured).
 */
public final class HybridTourRunner {

    public enum MotionMode {
        STATIC,
        TURN_180,
        WALK_LEG,
        FLY_LEG
    }

    private enum Phase {
        IDLE,
        TELEPORT_SETTLE,
        PRE_TURN,
        ARRIVAL_CAPTURE,
        PRE_MEASURE_COOLDOWN,
        MEASURE,
        STEADY_CAPTURE,
        DONE
    }

    private static final int DEFAULT_STATIC_WARMUP = Math.max(
            10, Integer.getInteger("vulkanmod.hybrid.tourStaticWarmupFrames", 45));
    private static final int DEFAULT_MOTION_WARMUP = Math.max(
            10, Integer.getInteger("vulkanmod.hybrid.tourMotionWarmupFrames", 25));
    private static final int DEFAULT_STATIC_SAMPLES = Math.clamp(
            Integer.getInteger("vulkanmod.hybrid.tourStaticSampleFrames", 90), 30, 1024);
    private static final int DEFAULT_MOTION_SAMPLES = Math.clamp(
            Integer.getInteger("vulkanmod.hybrid.tourMotionSampleFrames", 120), 30, 1024);
    private static final int DEFAULT_FLY_SAMPLES = Math.clamp(
            Integer.getInteger("vulkanmod.hybrid.tourFlySampleFrames", 180), 60, 1024);

    private static final int CHUNK_STABLE_FRAMES_REQUIRED = 12;
    private static final int NEAR_SETTLE_FRAMES = 10;
    private static final int POST_SCREENSHOT_COOLDOWN_FRAMES = 2;
    private static final int DAY_TIME_RELOCK_INTERVAL = 15;
    private static final int VRAM_POLL_INTERVAL = 30;
    private static final int TOP_SPIKE_LIMIT = 10;
    private static final double HITCH_70FPS_MS = 14.29;
    private static final double HITCH_20MS = 20.0;
    private static final double HITCH_33MS = 33.333;
    private static final int MAX_WP_SAMPLES = 2048;

    private static final GarbageCollectorMXBean[] GC_BEANS = selectStwGcBeans();

    private static GarbageCollectorMXBean[] selectStwGcBeans() {
        List<GarbageCollectorMXBean> all = ManagementFactory.getGarbageCollectorMXBeans();
        List<GarbageCollectorMXBean> stwOnly = new ArrayList<>(all.size());
        for (GarbageCollectorMXBean bean : all) {
            String lower = bean.getName() != null ? bean.getName().toLowerCase(Locale.ROOT) : "";
            if (lower.contains("cycles") || lower.contains("concurrent")) {
                continue;
            }
            stwOnly.add(bean);
        }
        return (stwOnly.isEmpty() ? all : stwOnly).toArray(new GarbageCollectorMXBean[0]);
    }

    private static final String CONFIGURED_GC_MODE =
            System.getProperty("vulkanmod.bench.gc", "default").trim().toLowerCase(Locale.ROOT);

    private record Waypoint(
            String id,
            MotionMode mode,
            double startX,
            double startY,
            double startZ,
            double endX,
            double endY,
            double endZ,
            float preTurnYaw,
            int preTurnFrames,
            float yaw,
            float pitch,
            long dayTime,
            float rain,
            float thunder,
            float cloudCoverage,
            float cloudType,
            boolean captureT0T5,
            int warmupFrames,
            int sampleFrames,
            double flySpeedBps,
            double flyDirX,
            double flyDirY,
            double flyDirZ,
            ResourceKey<Level> dimension,
            boolean prepareArena
    ) {
        static Waypoint staticWp(
                String id, double x, double y, double z, float yaw, float pitch,
                long dayTime, float rain, float thunder, float cov, float cloudType, boolean captureT0T5) {
            return new Waypoint(
                    id, MotionMode.STATIC, x, y, z, x, y, z,
                    yaw, 0, yaw, pitch,
                    dayTime, rain, thunder, cov, cloudType, captureT0T5,
                    DEFAULT_STATIC_WARMUP, DEFAULT_STATIC_SAMPLES, 0.0, 0.0, 0.0, 0.0,
                    Level.OVERWORLD, false
            );
        }

        static Waypoint auditStaticWp(
                String id, double x, double y, double z, float yaw, float pitch,
                long dayTime, float rain, float thunder, float cov, float cloudType) {
            return auditStaticWp(id, x, y, z, yaw, pitch, dayTime, rain, thunder, cov, cloudType, Level.OVERWORLD);
        }

        static Waypoint auditStaticWp(
                String id, double x, double y, double z, float yaw, float pitch,
                long dayTime, float rain, float thunder, float cov, float cloudType, ResourceKey<Level> dimension) {
            return new Waypoint(
                    id, MotionMode.STATIC, x, y, z, x, y, z,
                    yaw, 0, yaw, pitch,
                    dayTime, rain, thunder, cov, cloudType, false,
                    DEFAULT_STATIC_WARMUP, DEFAULT_STATIC_SAMPLES, 0.0, 0.0, 0.0, 0.0,
                    dimension, true
            );
        }

        static Waypoint turn180Wp(
                String id, double x, double y, double z, float preTurnYaw, int preTurnFrames,
                float yaw, float pitch, long dayTime, float rain, float thunder,
                float cov, float cloudType, boolean captureT0T5) {
            return new Waypoint(
                    id, MotionMode.TURN_180, x, y, z, x, y, z,
                    preTurnYaw, preTurnFrames, yaw, pitch,
                    dayTime, rain, thunder, cov, cloudType, captureT0T5,
                    DEFAULT_STATIC_WARMUP, DEFAULT_STATIC_SAMPLES, 0.0, 0.0, 0.0, 0.0,
                    Level.OVERWORLD, false
            );
        }

        static Waypoint walkWp(
                String id, double sx, double sy, double sz, double ex, double ey, double ez,
                float yaw, float pitch, long dayTime, float rain, float thunder,
                float cov, float cloudType, boolean captureT0T5) {
            return new Waypoint(
                    id, MotionMode.WALK_LEG, sx, sy, sz, ex, ey, ez,
                    yaw, 0, yaw, pitch,
                    dayTime, rain, thunder, cov, cloudType, captureT0T5,
                    DEFAULT_MOTION_WARMUP, DEFAULT_MOTION_SAMPLES, 0.0, 0.0, 0.0, 0.0,
                    Level.OVERWORLD, false
            );
        }

        static Waypoint flyWp(
                String id, double sx, double sy, double sz, double dirX, double dirY, double dirZ,
                double speedBps, float yaw, float pitch, long dayTime, float rain, float thunder,
                float cov, float cloudType, boolean captureT0T5, int sampleFrames) {
            return new Waypoint(
                    id, MotionMode.FLY_LEG, sx, sy, sz, sx, sy, sz,
                    yaw, 0, yaw, pitch,
                    dayTime, rain, thunder, cov, cloudType, captureT0T5,
                    DEFAULT_MOTION_WARMUP, sampleFrames, speedBps, dirX, dirY, dirZ,
                    Level.OVERWORLD, false
            );
        }
    }

    private static final class SpikeRecord {
        final String waypointId;
        final int worldFrame;
        final double wallMs;
        final double gpuMs;
        final double rtAsMs;
        final double tlasMs;
        final long gcDeltaMs;
        final long gcDeltaCount;
        final int heapUsedMb;
        final double fenceWaitMs;
        final double pacingMs;
        final double acquireMs;
        final double uploadsMs;
        final double tickCullMs;
        final double hybridPrepMs;
        final double tlasParamsMs;
        final double gbufferRecMs;
        final double computeRecMs;
        final double postHandHudMs;
        final double submitPresentMs;
        final String cause;

        SpikeRecord(
                String waypointId, int worldFrame, double wallMs, double gpuMs,
                double rtAsMs, double tlasMs, long gcDeltaMs, long gcDeltaCount, int heapUsedMb,
                double fenceWaitMs, double pacingMs, double acquireMs, double uploadsMs, double tickCullMs,
                double hybridPrepMs, double tlasParamsMs, double gbufferRecMs, double computeRecMs,
                double postHandHudMs, double submitPresentMs, String cause) {
            this.waypointId = waypointId;
            this.worldFrame = worldFrame;
            this.wallMs = wallMs;
            this.gpuMs = gpuMs;
            this.rtAsMs = rtAsMs;
            this.tlasMs = tlasMs;
            this.gcDeltaMs = gcDeltaMs;
            this.gcDeltaCount = gcDeltaCount;
            this.heapUsedMb = heapUsedMb;
            this.fenceWaitMs = fenceWaitMs;
            this.pacingMs = pacingMs;
            this.acquireMs = acquireMs;
            this.uploadsMs = uploadsMs;
            this.tickCullMs = tickCullMs;
            this.hybridPrepMs = hybridPrepMs;
            this.tlasParamsMs = tlasParamsMs;
            this.gbufferRecMs = gbufferRecMs;
            this.computeRecMs = computeRecMs;
            this.postHandHudMs = postHandHudMs;
            this.submitPresentMs = submitPresentMs;
            this.cause = cause;
        }
    }

    private static final class WaypointResult {
        final String id;
        final String mode;
        final int frames;
        final double fpsAvg;
        final double fps1Pct;
        final double fps01Pct;
        final double wallAvgMs;
        final double wallP50Ms;
        final double wallP95Ms;
        final double wallP99Ms;
        final double wallP999Ms;
        final double wallMaxMs;
        final double renderWallP99Ms;
        final double gpuAvgMs;
        final double gpuP50Ms;
        final double gpuP99Ms;
        final double gpuP999Ms;
        final double gpuMaxMs;
        final int hitches14_3ms;
        final int hitches20ms;
        final int hitches33ms;
        final long gcCount;
        final long gcTimeMs;
        final long gcMaxPauseMs;
        final int gcFrames;
        final int heapPeakMb;
        final int vramUsedMb;
        final int vramPeakMb;
        final double adaptedExp;
        final double avgLum;
        final double cpuFenceWaitMs;
        final double cpuPacingMs;
        final double cpuAcquireMs;
        final double cpuUploadsMs;
        final double cpuTickCullMs;
        final double cpuHybridPrepMs;
        final double cpuTlasParamsMs;
        final double cpuGbufferRecMs;
        final double cpuComputeRecMs;
        final double cpuPostHandHudMs;
        final double cpuSubmitPresentMs;
        final Map<String, Double> passesMs;

        WaypointResult(
                String id, String mode, int frames,
                double fpsAvg, double fps1Pct, double fps01Pct,
                double wallAvgMs, double wallP50Ms, double wallP95Ms, double wallP99Ms, double wallP999Ms, double wallMaxMs,
                double renderWallP99Ms,
                double gpuAvgMs, double gpuP50Ms, double gpuP99Ms, double gpuP999Ms, double gpuMaxMs,
                int hitches14_3ms, int hitches20ms, int hitches33ms,
                long gcCount, long gcTimeMs, long gcMaxPauseMs, int gcFrames, int heapPeakMb,
                int vramUsedMb, int vramPeakMb, double adaptedExp, double avgLum,
                double cpuFenceWaitMs, double cpuPacingMs, double cpuAcquireMs, double cpuUploadsMs,
                double cpuTickCullMs, double cpuHybridPrepMs, double cpuTlasParamsMs,
                double cpuGbufferRecMs, double cpuComputeRecMs,
                double cpuPostHandHudMs, double cpuSubmitPresentMs,
                Map<String, Double> passesMs) {
            this.id = id;
            this.mode = mode;
            this.frames = frames;
            this.fpsAvg = fpsAvg;
            this.fps1Pct = fps1Pct;
            this.fps01Pct = fps01Pct;
            this.wallAvgMs = wallAvgMs;
            this.wallP50Ms = wallP50Ms;
            this.wallP95Ms = wallP95Ms;
            this.wallP99Ms = wallP99Ms;
            this.wallP999Ms = wallP999Ms;
            this.wallMaxMs = wallMaxMs;
            this.renderWallP99Ms = renderWallP99Ms;
            this.gpuAvgMs = gpuAvgMs;
            this.gpuP50Ms = gpuP50Ms;
            this.gpuP99Ms = gpuP99Ms;
            this.gpuP999Ms = gpuP999Ms;
            this.gpuMaxMs = gpuMaxMs;
            this.hitches14_3ms = hitches14_3ms;
            this.hitches20ms = hitches20ms;
            this.hitches33ms = hitches33ms;
            this.gcCount = gcCount;
            this.gcTimeMs = gcTimeMs;
            this.gcMaxPauseMs = gcMaxPauseMs;
            this.gcFrames = gcFrames;
            this.heapPeakMb = heapPeakMb;
            this.vramUsedMb = vramUsedMb;
            this.vramPeakMb = vramPeakMb;
            this.adaptedExp = adaptedExp;
            this.avgLum = avgLum;
            this.cpuFenceWaitMs = cpuFenceWaitMs;
            this.cpuPacingMs = cpuPacingMs;
            this.cpuAcquireMs = cpuAcquireMs;
            this.cpuUploadsMs = cpuUploadsMs;
            this.cpuTickCullMs = cpuTickCullMs;
            this.cpuHybridPrepMs = cpuHybridPrepMs;
            this.cpuTlasParamsMs = cpuTlasParamsMs;
            this.cpuGbufferRecMs = cpuGbufferRecMs;
            this.cpuComputeRecMs = cpuComputeRecMs;
            this.cpuPostHandHudMs = cpuPostHandHudMs;
            this.cpuSubmitPresentMs = cpuSubmitPresentMs;
            this.passesMs = passesMs;
        }
    }

    // Verified 3D-air non-destructive waypoints for radiante_tour (RadianteSmokeSuite (1.21.11))
    private static final Waypoint[] RADIANTE_TOUR = new Waypoint[]{
            Waypoint.turn180Wp("wp01_subfloor_dark_turn", 233.5, 0.0, -18.0, -90.0f, 30, 90.0f, 5.8f, 18000L, 0.0f, 0.0f, 0.25f, 0.25f, true),
            Waypoint.staticWp("wp02_subfloor_glass", 250.5, 0.0, -0.5, -180.0f, 7.1f, 18000L, 0.0f, 0.0f, 0.25f, 0.25f, false),
            Waypoint.walkWp("wp03_subfloor_main_walk", 20.0, 0.0, -12.0, 9.5, 0.0, -12.0, 90.0f, 8.0f, 18000L, 0.0f, 0.0f, 0.25f, 0.25f, true),
            Waypoint.staticWp("wp04_emissive_row", 231.5, 4.0, -8.5, 0.0f, 5.3f, 18000L, 0.0f, 0.0f, 0.25f, 0.25f, false),
            Waypoint.staticWp("wp05_glass_portal", 264.5, 4.0, -15.5, -180.0f, 1.1f, 6000L, 0.0f, 0.0f, 0.35f, 0.25f, false),
            Waypoint.staticWp("wp06_clear_tinted_glass", 231.5, 4.0, -15.5, -180.0f, 4.4f, 3500L, 0.0f, 0.0f, 0.35f, 0.25f, false),
            Waypoint.staticWp("wp07_cobweb_lantern", 252.5, 4.0, -7.5, 51.3f, 14.4f, 18000L, 0.0f, 0.0f, 0.25f, 0.25f, false),
            Waypoint.staticWp("wp08_white_box_sun_face", 119.5, 5.0, 5.5, -92.6f, 0.6f, 1200L, 0.0f, 0.0f, 0.20f, 0.25f, false),
            Waypoint.turn180Wp("wp09_white_box_sun_away", 128.5, 5.0, 7.5, -51.3f, 20, 128.7f, 12.4f, 1200L, 0.0f, 0.0f, 0.20f, 0.25f, true),
            Waypoint.staticWp("wp10_sunken_white_box", 142.5, -2.0, 7.0, 0.0f, -25.8f, 5500L, 0.0f, 0.0f, 0.25f, 0.25f, false),
            Waypoint.staticWp("wp11_clouds_high_sky", 180.5, 55.0, 40.5, -35.0f, -16.0f, 1100L, 0.0f, 0.0f, 0.58f, 0.45f, false),
            Waypoint.staticWp("wp12_cloud_shadows_bsm", 180.5, 55.0, 40.5, -35.0f, 28.0f, 1100L, 0.0f, 0.0f, 0.58f, 0.45f, false)
    };

    // Verified 3D-air non-destructive waypoints for gameplay_tour (HybridBench)
    private static final Waypoint[] GAMEPLAY_TOUR = new Waypoint[]{
            Waypoint.walkWp("wp01_village_walk", -1246.7, 84.0, 5535.4, -1266.0, 81.5, 5534.0, 115.0f, 15.0f, 13500L, 0.0f, 0.0f, 0.40f, 0.30f, true),
            Waypoint.staticWp("wp02_village_street", -1272.5, 77.0, 5533.5, -90.0f, -5.5f, 13500L, 0.0f, 0.0f, 0.40f, 0.30f, false),
            Waypoint.staticWp("wp03_ice_lake_grazing", -1252.5, 63.0, 5596.5, 107.3f, -6.0f, 1500L, 0.0f, 0.0f, 0.45f, 0.30f, false),
            Waypoint.walkWp("wp04_rain_village_lights", -315.5, 66.0, 5115.5, -302.0, 66.0, 5130.0, 51.5f, 6.0f, 14000L, 1.0f, 0.3f, 0.80f, 0.55f, true),
            Waypoint.walkWp("wp05_forest_walk", -2250.5, 69.0, 3750.5, -2265.0, 69.0, 3760.0, 63.6f, -2.0f, 3500L, 0.0f, 0.0f, 0.30f, 0.25f, false),
            Waypoint.flyWp("wp06_stream_flythrough", -1250.0, 108.0, 5550.0, 0.0, 0.0, -1.0, 26.0, 180.0f, 12.0f, 3500L, 0.0f, 0.0f, 0.35f, 0.30f, true, DEFAULT_FLY_SAMPLES)
    };

    // Wave Q5A visual & perf regression audit tour (self-contained deterministic test arenas in a
    // dedicated corridor far away from gameplay_tour, radiante_tour, and existing bench scenes)
    private static final Waypoint[] VISUAL_AUDIT_TOUR = new Waypoint[]{
            Waypoint.auditStaticWp("va01_underwater_lanterns", 0.5, 111.5, -521.0, 0.0f, 8.0f, 4500L, 0.0f, 0.0f, 0.30f, 0.25f),
            Waypoint.auditStaticWp("va02_dock_water_overhang", 128.5, 113.8, -522.5, 0.0f, 10.0f, 2400L, 0.0f, 0.0f, 0.35f, 0.25f),
            Waypoint.auditStaticWp("va03_puddle_shoreline", 244.5, 113.0, -640.5, -90.0f, 18.0f, 1400L, 1.0f, 0.25f, 0.72f, 0.45f),
            Waypoint.auditStaticWp("va04_ice_ring_reflections", 256.5, 113.0, -526.5, 0.0f, 12.0f, 1600L, 0.0f, 0.0f, 0.35f, 0.25f),
            Waypoint.auditStaticWp("va05_grass_entity_shadows", 384.5, 114.2, -516.5, 0.0f, 10.0f, 1100L, 0.0f, 0.0f, 0.25f, 0.20f),
            Waypoint.auditStaticWp("va06_day_clouds_foliage", 512.5, 117.5, -527.5, 0.0f, -8.0f, 5000L, 0.0f, 0.0f, 0.52f, 0.25f),
            Waypoint.auditStaticWp("va07_competing_torches_room", 640.5, 114.2, -518.5, 0.0f, 10.0f, 18000L, 0.0f, 0.0f, 0.20f, 0.25f),
            Waypoint.auditStaticWp("va08_lime_glass_room", 762.5, 113.8, -645.0, -38.0f, 6.0f, 1500L, 0.0f, 0.0f, 0.25f, 0.25f),
            Waypoint.auditStaticWp("va09_overhang_distant_ap", 768.5, 90.0, -513.5, 0.0f, -2.0f, 2600L, 0.0f, 0.0f, 0.38f, 0.30f),
            Waypoint.auditStaticWp("va10_nether_lava_contrast", 896.5, 113.0, -518.5, 0.0f, 14.0f, 18000L, 0.0f, 0.0f, 0.0f, 0.0f)
    };

    private static final AtomicBoolean overworldReturnIssued = new AtomicBoolean(false);

    private static String activeTourName = "";
    private static Waypoint[] activeWaypoints = null;
    private static int waypointIndex = -1;
    private static Phase phase = Phase.IDLE;

    private static volatile boolean waypointServerTeleported = false;
    private static final AtomicBoolean waypointTeleportScheduled = new AtomicBoolean(false);
    private static volatile int waypointTeleportGen = 0;
    private static long settleStartNs = 0L;
    private static int settleFrames = 0;
    private static int lastVisibleSections = -1;
    private static int stableVisibleFrames = 0;
    private static boolean farTeleportPending = true;
    private static volatile boolean crossDimTransitionPending = false;

    private static int phaseFrame = 0;
    private static int cooldownFramesRemaining = 0;
    private static int postScreenshotCooldown = 0;
    private static boolean t0Queued = false;
    private static boolean t5Queued = false;
    private static boolean steadyShotQueued = false;
    private static volatile boolean awaitingScreenshotFinalize = false;
    private static volatile boolean readyToAdvanceWaypoint = false;
    private static volatile String pendingScreenshotPath = null;

    private static double curX = 0.5;
    private static double curY = 80.0;
    private static double curZ = 0.5;
    private static float curYaw = 0.0f;
    private static float curPitch = 0.0f;
    private static double prevWpX = Double.NaN;
    private static double prevWpY = Double.NaN;
    private static double prevWpZ = Double.NaN;
    private static ResourceKey<Level> prevWpDim = null;

    private static double flyDistTraveled = 0.0;
    private static long lastMoveNs = 0L;
    private static int serverSyncCounter = 0;
    private static int dayTimeLockCounter = 0;

    // Per-waypoint measurement arrays (zeroed before each MEASURE phase)
    private static final double[] wpWallMs = new double[MAX_WP_SAMPLES];
    private static final double[] wpRenderWallMs = new double[MAX_WP_SAMPLES];
    private static final double[] wpGpuMs = new double[MAX_WP_SAMPLES];
    private static final double[] wpRtAsMs = new double[MAX_WP_SAMPLES];
    private static final double[] wpTlasMs = new double[MAX_WP_SAMPLES];
    private static int wpSampleCount = 0;
    private static int wpRenderWallCount = 0;
    private static long lastMeasureWallNs = 0L;
    private static long lastMeasureWallFrame = -1L;

    // Per-waypoint GC & CPU accumulators
    private static long wpGcStartCount = 0L;
    private static long wpGcStartTimeMs = 0L;
    private static long prevFrameGcCount = 0L;
    private static long prevFrameGcTimeMs = 0L;
    private static long wpGcMaxPauseMs = 0L;
    private static int wpGcFrames = 0;
    private static int wpHeapPeakMb = 0;
    private static int wpPeakVramMb = 0;
    private static int wpLastVramPollSample = -VRAM_POLL_INTERVAL;

    private static double wpCpuFenceSum = 0.0;
    private static double wpCpuPacingSum = 0.0;
    private static double wpCpuAcquireSum = 0.0;
    private static double wpCpuUploadsSum = 0.0;
    private static double wpCpuTickCullSum = 0.0;
    private static double wpCpuHybridPrepSum = 0.0;
    private static double wpCpuTlasParamsSum = 0.0;
    private static double wpCpuGbufferRecSum = 0.0;
    private static double wpCpuComputeRecSum = 0.0;
    private static double wpCpuPostHandHudSum = 0.0;
    private static double wpCpuSubmitPresentSum = 0.0;

    // Tour-wide accumulators (populated strictly during MEASURE phases)
    private static final List<WaypointResult> waypointResults = new ArrayList<>();
    private static final List<Double> tourWallSamples = new ArrayList<>(2048);
    private static final List<Double> tourRenderWallSamples = new ArrayList<>(2048);
    private static final List<Double> tourGpuSamples = new ArrayList<>(2048);
    private static final List<SpikeRecord> topSpikes = new ArrayList<>(TOP_SPIKE_LIMIT + 1);
    private static long tourGcTotalCount = 0L;
    private static long tourGcTotalTimeMs = 0L;
    private static long tourGcMaxPauseMs = 0L;
    private static int tourGcFrames = 0;
    private static int tourHeapPeakMb = 0;
    private static int tourPeakVramMb = 0;
    private static final MemoryManager.VramStats vramScratch = new MemoryManager.VramStats();

    private static boolean reportWritten = false;
    private static boolean autoQuitIssued = false;

    private HybridTourRunner() {
    }

    public static boolean isTourScene(String scene) {
        if (scene == null || scene.isBlank()) {
            return false;
        }
        String s = scene.trim().toLowerCase(Locale.ROOT);
        return "radiante_tour".equals(s) || "gameplay_tour".equals(s) || "visual_audit_tour".equals(s);
    }

    public static boolean isTourActive() {
        return isTourScene(HybridConfig.BENCH_SCENE);
    }

    private static boolean shouldPreserveActiveTourAcrossLevelChange() {
        if (!isTourActive() || activeWaypoints == null) {
            return false;
        }
        if (phase == Phase.IDLE || phase == Phase.DONE) {
            return false;
        }
        if (waypointIndex < 0 || waypointIndex >= activeWaypoints.length) {
            return false;
        }
        if (!crossDimTransitionPending) {
            return false;
        }
        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.level == null) {
            return false;
        }
        if (!mc.level.dimension().equals(activeWaypoints[waypointIndex].dimension)) {
            return false;
        }
        MinecraftServer server = mc.getSingleplayerServer();
        return server != null && !server.isStopped();
    }

    /**
     * Called on client level change/unload. Preserves an active tour when an expected
     * cross-dimension waypoint teleport is in flight so dimension switches never restart
     * the tour from waypoint 0; resets fully on normal world unload or disconnect.
     *
     * @return {@code true} if an active cross-dimension tour was preserved
     */
    public static boolean onLevelUnload() {
        if (shouldPreserveActiveTourAcrossLevelChange()) {
            lastVisibleSections = -1;
            stableVisibleFrames = 0;
            settleFrames = 0;
            settleStartNs = System.nanoTime();
            lastMeasureWallNs = 0L;
            lastMeasureWallFrame = -1L;
            lastMoveNs = 0L;
            Waypoint wp = activeWaypoints[waypointIndex];
            HybridBenchmarkHelper.setActiveTourEnvironment(
                    wp.rain, wp.thunder, wp.cloudCoverage, wp.cloudType, 0.0f, 0
            );
            Initializer.LOGGER.info(
                    "[HybridTour] Preserving active tour '{}' at [{}/{}] '{}' across dimension change -> {}",
                    activeTourName, waypointIndex + 1, activeWaypoints.length, wp.id, wp.dimension
            );
            return true;
        }
        forceReset();
        return false;
    }

    public static void reset() {
        onLevelUnload();
    }

    public static void forceReset() {
        overworldReturnIssued.set(false);
        activeTourName = "";
        activeWaypoints = null;
        waypointIndex = -1;
        phase = Phase.IDLE;
        waypointServerTeleported = false;
        waypointTeleportScheduled.set(false);
        waypointTeleportGen++;
        settleStartNs = 0L;
        settleFrames = 0;
        lastVisibleSections = -1;
        stableVisibleFrames = 0;
        farTeleportPending = true;
        crossDimTransitionPending = false;
        phaseFrame = 0;
        cooldownFramesRemaining = 0;
        postScreenshotCooldown = 0;
        t0Queued = false;
        t5Queued = false;
        steadyShotQueued = false;
        awaitingScreenshotFinalize = false;
        readyToAdvanceWaypoint = false;
        pendingScreenshotPath = null;
        prevWpX = Double.NaN;
        prevWpY = Double.NaN;
        prevWpZ = Double.NaN;
        prevWpDim = null;
        flyDistTraveled = 0.0;
        lastMoveNs = 0L;
        serverSyncCounter = 0;
        dayTimeLockCounter = 0;
        wpSampleCount = 0;
        wpRenderWallCount = 0;
        lastMeasureWallNs = 0L;
        lastMeasureWallFrame = -1L;
        wpGcStartCount = 0L;
        wpGcStartTimeMs = 0L;
        prevFrameGcCount = 0L;
        prevFrameGcTimeMs = 0L;
        wpGcMaxPauseMs = 0L;
        wpGcFrames = 0;
        wpHeapPeakMb = 0;
        wpPeakVramMb = 0;
        wpLastVramPollSample = -VRAM_POLL_INTERVAL;
        waypointResults.clear();
        tourWallSamples.clear();
        tourRenderWallSamples.clear();
        tourGpuSamples.clear();
        topSpikes.clear();
        tourGcTotalCount = 0L;
        tourGcTotalTimeMs = 0L;
        tourGcMaxPauseMs = 0L;
        tourGcFrames = 0;
        tourHeapPeakMb = 0;
        tourPeakVramMb = 0;
        reportWritten = false;
        autoQuitIssued = false;
    }

    public static String consumePendingScreenshotPath() {
        String p = pendingScreenshotPath;
        if (p != null) {
            pendingScreenshotPath = null;
        }
        return p;
    }

    public static void onScreenshotTriggered() {
        lastMeasureWallNs = 0L;
        lastMeasureWallFrame = -1L;
        lastMoveNs = 0L;
        postScreenshotCooldown = Math.max(postScreenshotCooldown, POST_SCREENSHOT_COOLDOWN_FRAMES);
    }

    public static void onScreenshotFinalized() {
        lastMeasureWallNs = 0L;
        lastMeasureWallFrame = -1L;
        lastMoveNs = 0L;
        postScreenshotCooldown = Math.max(postScreenshotCooldown, POST_SCREENSHOT_COOLDOWN_FRAMES);
        awaitingScreenshotFinalize = false;

        if (!isTourActive() || activeWaypoints == null) {
            return;
        }
        if (phase == Phase.STEADY_CAPTURE) {
            if (waypointIndex >= activeWaypoints.length - 1) {
                finishTourAndQuit(Minecraft.getInstance());
            } else {
                readyToAdvanceWaypoint = true;
            }
        }
    }

    public static void onRenderLevelHead(Minecraft mc, HybridWorldRenderer hybrid, String tourName) {
        if (mc == null || mc.player == null || hybrid == null) {
            return;
        }
        LocalPlayer clientPlayer = mc.player;
        MinecraftServer server = mc.getSingleplayerServer();
        if (server == null) {
            return;
        }

        // Ensure player starts in Overworld before beginning any tour
        if (activeWaypoints == null && mc.level != null && mc.level.dimension() != Level.OVERWORLD) {
            if (overworldReturnIssued.compareAndSet(false, true)) {
                server.execute(() -> {
                    ServerLevel overworld = server.getLevel(Level.OVERWORLD);
                    if (overworld == null || server.getPlayerList().getPlayers().isEmpty()) {
                        overworldReturnIssued.set(false);
                        return;
                    }
                    ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                    if (sp.level().dimension() != Level.OVERWORLD) {
                        sp.setGameMode(GameType.CREATIVE);
                        sp.getAbilities().mayfly = true;
                        sp.getAbilities().flying = true;
                        sp.onUpdateAbilities();
                        sp.teleportTo(overworld, 0.5, 110.0, 0.5, Set.of(), 0.0f, 0.0f, false);
                    }
                });
            }
            return;
        }

        if (phase == Phase.DONE) {
            applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);
            return;
        }

        if (activeWaypoints == null) {
            String normalizedTour = tourName.trim().toLowerCase(Locale.ROOT);
            activeTourName = normalizedTour;
            activeWaypoints = switch (normalizedTour) {
                case "radiante_tour" -> RADIANTE_TOUR;
                case "visual_audit_tour" -> VISUAL_AUDIT_TOUR;
                default -> GAMEPLAY_TOUR;
            };
            waypointIndex = -1;
            Initializer.LOGGER.info(
                    "[HybridTour] Starting '{}' ({} waypoints, gc={})",
                    activeTourName, activeWaypoints.length, CONFIGURED_GC_MODE
            );
            beginWaypoint(server, 0);
        }

        if (readyToAdvanceWaypoint) {
            readyToAdvanceWaypoint = false;
            int nextIdx = waypointIndex + 1;
            if (nextIdx >= activeWaypoints.length) {
                finishTourAndQuit(mc);
                return;
            }
            beginWaypoint(server, nextIdx);
        }

        Waypoint wp = activeWaypoints[waypointIndex];
        int worldFrame = hybrid.getWorldFrameCounter();

        // Periodically re-lock dayTime on server so sun angle never drifts over a 90s tour
        if (waypointServerTeleported && wp.dimension == Level.OVERWORLD
                && (++dayTimeLockCounter % DAY_TIME_RELOCK_INTERVAL) == 0) {
            final long lockedTime = wp.dayTime;
            server.execute(() -> {
                ServerLevel lvl = server.getLevel(Level.OVERWORLD);
                if (lvl != null) {
                    lvl.setDayTime(lockedTime);
                }
            });
        }

        switch (phase) {
            case TELEPORT_SETTLE -> tickTeleportSettle(mc, server, wp, clientPlayer);
            case PRE_TURN -> tickPreTurn(wp, clientPlayer);
            case ARRIVAL_CAPTURE -> tickArrivalCapture(wp, clientPlayer);
            case PRE_MEASURE_COOLDOWN -> tickPreMeasureCooldown(wp, clientPlayer);
            case MEASURE -> tickMeasure(mc, server, wp, clientPlayer, worldFrame);
            case STEADY_CAPTURE -> tickSteadyCapture(mc, wp, clientPlayer);
            default -> applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);
        }
    }

    private static void beginWaypoint(MinecraftServer server, int idx) {
        waypointIndex = idx;
        Waypoint wp = activeWaypoints[idx];

        Minecraft mc = Minecraft.getInstance();
        ResourceKey<Level> currentClientDim = (mc != null && mc.level != null) ? mc.level.dimension() : prevWpDim;
        boolean dimChanged = (currentClientDim != null && !currentClientDim.equals(wp.dimension))
                || (prevWpDim != null && !prevWpDim.equals(wp.dimension));
        double distFromPrev = (Double.isNaN(prevWpX) || dimChanged)
                ? Double.POSITIVE_INFINITY
                : Math.hypot(Math.hypot(wp.startX - prevWpX, wp.startY - prevWpY), wp.startZ - prevWpZ);
        farTeleportPending = (idx == 0) || dimChanged || wp.prepareArena || (distFromPrev > 48.0);
        crossDimTransitionPending = dimChanged;

        curX = wp.startX;
        curY = wp.startY;
        curZ = wp.startZ;
        curYaw = (wp.mode == MotionMode.TURN_180) ? wp.preTurnYaw : wp.yaw;
        curPitch = wp.pitch;

        waypointServerTeleported = false;
        waypointTeleportScheduled.set(false);
        waypointTeleportGen++;
        settleStartNs = System.nanoTime();
        settleFrames = 0;
        lastVisibleSections = -1;
        stableVisibleFrames = 0;
        phaseFrame = 0;
        cooldownFramesRemaining = 0;
        t0Queued = false;
        t5Queued = false;
        steadyShotQueued = false;
        awaitingScreenshotFinalize = false;
        readyToAdvanceWaypoint = false;
        pendingScreenshotPath = null;
        flyDistTraveled = 0.0;
        lastMoveNs = 0L;
        serverSyncCounter = 0;
        dayTimeLockCounter = 0;
        phase = Phase.TELEPORT_SETTLE;

        // Lock client weather/cloud/moon overrides deterministically (windSpeed = 0.0f)
        HybridBenchmarkHelper.setActiveTourEnvironment(
                wp.rain, wp.thunder, wp.cloudCoverage, wp.cloudType, 0.0f, 0
        );

        scheduleWaypointServerTeleport(server, wp, curYaw, curPitch);
        Initializer.LOGGER.info(
                "[HybridTour] [{}/{}] Entering '{}' (mode={}, pos=({},{},{}), yaw={}, pitch={}, dayTime={}, rain={}, cov={}, farTp={})",
                idx + 1, activeWaypoints.length, wp.id, wp.mode,
                String.format(Locale.ROOT, "%.1f", wp.startX),
                String.format(Locale.ROOT, "%.1f", wp.startY),
                String.format(Locale.ROOT, "%.1f", wp.startZ),
                String.format(Locale.ROOT, "%.1f", wp.yaw),
                String.format(Locale.ROOT, "%.1f", wp.pitch),
                wp.dayTime,
                String.format(Locale.ROOT, "%.2f", wp.rain),
                String.format(Locale.ROOT, "%.2f", wp.cloudCoverage),
                farTeleportPending
        );
    }

    private static void scheduleWaypointServerTeleport(MinecraftServer server, Waypoint wp, float initYaw, float initPitch) {
        if (!waypointTeleportScheduled.compareAndSet(false, true)) {
            return;
        }
        final int gen = waypointTeleportGen;
        server.execute(() -> {
            try {
                if (gen != waypointTeleportGen) {
                    return;
                }
                ServerLevel level = server.getLevel(wp.dimension);
                if (level == null || server.getPlayerList().getPlayers().isEmpty()) {
                    waypointTeleportScheduled.set(false);
                    return;
                }
                ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                sp.setGameMode(GameType.CREATIVE);
                sp.getAbilities().mayfly = true;
                sp.getAbilities().flying = true;
                sp.onUpdateAbilities();

                if (wp.dimension == Level.OVERWORLD) {
                    boolean isRain = wp.rain > 0.01f;
                    boolean isThunder = wp.thunder > 0.01f;
                    if (isRain || isThunder) {
                        level.setWeatherParameters(0, 24000, true, isThunder);
                    } else {
                        level.setWeatherParameters(24000, 0, false, false);
                    }
                    level.setRainLevel(wp.rain);
                    level.setThunderLevel(wp.thunder);
                    level.setDayTime(wp.dayTime);
                }

                if (wp.prepareArena) {
                    HybridBenchmarkHelper.prepareVisualAuditWaypoint(level, wp.id);
                } else {
                    // Read-only chunk load around waypoint (strictly non-destructive: zero setBlock calls!)
                    int cx = ((int) Math.floor(wp.startX)) >> 4;
                    int cz = ((int) Math.floor(wp.startZ)) >> 4;
                    level.getChunk(cx, cz);
                }

                if (!sp.level().dimension().equals(wp.dimension)) {
                    sp.teleportTo(level, wp.startX, wp.startY, wp.startZ, Set.of(), initYaw, initPitch, false);
                } else {
                    sp.connection.teleport(wp.startX, wp.startY, wp.startZ, initYaw, initPitch);
                }
                level.getChunkSource().move(sp);
                if (gen == waypointTeleportGen) {
                    waypointServerTeleported = true;
                }
            } catch (Throwable t) {
                Initializer.LOGGER.error("[HybridTour] Server teleport failed for '{}', will retry", wp.id, t);
                if (gen == waypointTeleportGen) {
                    waypointTeleportScheduled.set(false);
                }
            }
        });
    }

    private static void tickTeleportSettle(Minecraft mc, MinecraftServer server, Waypoint wp, LocalPlayer clientPlayer) {
        double waitSec = (System.nanoTime() - settleStartNs) * 1e-9;
        boolean inTargetDim = (mc.level != null && mc.level.dimension().equals(wp.dimension));
        if (inTargetDim) {
            applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);
        }
        if (!waypointServerTeleported || !inTargetDim) {
            if (!waypointTeleportScheduled.get()) {
                scheduleWaypointServerTeleport(server, wp, curYaw, curPitch);
            }
            if (waitSec < 15.0 || !inTargetDim) {
                return;
            }
            Initializer.LOGGER.warn(
                    "[HybridTour] Server teleport settle timed out after {}s for '{}' — proceeding with client camera lock",
                    String.format(Locale.ROOT, "%.1f", waitSec), wp.id
            );
            waypointServerTeleported = true;
        }
        crossDimTransitionPending = false;
        settleFrames++;
        int visibleSections = HybridBenchmarkHelper.getVisibleSectionsSafe();

        boolean ready;
        if (!farTeleportPending) {
            ready = (visibleSections > 0 && settleFrames >= NEAR_SETTLE_FRAMES) || waitSec >= 2.5;
        } else if (wp.mode == MotionMode.FLY_LEG) {
            // FLY_LEG intentionally streams chunks; wait briefly for initial chunks around start.
            ready = (visibleSections > 0 && waitSec >= 1.5) || waitSec >= 5.0;
        } else if (wp.prepareArena) {
            int nonEmptySections = HybridBenchmarkHelper.getNonEmptyVisibleSectionsSafe();
            boolean targetReady = HybridBenchmarkHelper.isTargetAreaReadySafe(mc);
            if (targetReady && nonEmptySections > 0 && visibleSections > 0 && visibleSections == lastVisibleSections) {
                stableVisibleFrames++;
            } else {
                lastVisibleSections = visibleSections;
                stableVisibleFrames = 0;
            }
            double minWait = (waypointIndex == 0) ? 2.5 : 2.0;
            double maxWait = (waypointIndex == 0) ? 10.0 : 8.0;
            ready = (targetReady && nonEmptySections > 0 && visibleSections > 0
                    && waitSec >= minWait && stableVisibleFrames >= CHUNK_STABLE_FRAMES_REQUIRED)
                    || waitSec >= maxWait;
        } else {
            if (visibleSections > 0 && visibleSections == lastVisibleSections) {
                stableVisibleFrames++;
            } else {
                lastVisibleSections = visibleSections;
                stableVisibleFrames = 0;
            }
            double minWait = (waypointIndex == 0) ? 2.5 : 1.5;
            double maxWait = (waypointIndex == 0) ? 10.0 : 6.0;
            ready = (visibleSections > 0 && waitSec >= minWait && stableVisibleFrames >= CHUNK_STABLE_FRAMES_REQUIRED)
                    || waitSec >= maxWait;
        }

        if (!ready) {
            return;
        }

        phaseFrame = 0;
        if (wp.mode == MotionMode.TURN_180 && wp.preTurnFrames > 0) {
            phase = Phase.PRE_TURN;
        } else {
            curYaw = wp.yaw;
            curPitch = wp.pitch;
            phase = Phase.ARRIVAL_CAPTURE;
        }
    }

    private static void tickPreTurn(Waypoint wp, LocalPlayer clientPlayer) {
        curX = wp.startX;
        curY = wp.startY;
        curZ = wp.startZ;
        curYaw = wp.preTurnYaw;
        curPitch = wp.pitch;
        applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);

        phaseFrame++;
        if (phaseFrame >= wp.preTurnFrames) {
            // Snap cleanly to target yaw on next arrival frame (Frame 0 after snap)
            curYaw = wp.yaw;
            curPitch = wp.pitch;
            phaseFrame = 0;
            phase = Phase.ARRIVAL_CAPTURE;
        }
    }

    private static void tickArrivalCapture(Waypoint wp, LocalPlayer clientPlayer) {
        curX = wp.startX;
        curY = wp.startY;
        curZ = wp.startZ;
        curYaw = wp.yaw;
        curPitch = wp.pitch;
        applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);

        if (awaitingScreenshotFinalize) {
            return;
        }

        boolean shotsEnabled = !HybridConfig.AUTO_SCREENSHOT.isBlank();
        if (wp.captureT0T5 && shotsEnabled) {
            if (phaseFrame == 0 && !t0Queued) {
                t0Queued = true;
                queueWaypointScreenshot(wp, "_t0");
                phaseFrame++;
                return;
            }
            if (phaseFrame == 5 && !t5Queued) {
                t5Queued = true;
                queueWaypointScreenshot(wp, "_t5f");
                phaseFrame++;
                return;
            }
        }

        phaseFrame++;
        if (phaseFrame >= wp.warmupFrames) {
            cooldownFramesRemaining = Math.max(POST_SCREENSHOT_COOLDOWN_FRAMES, postScreenshotCooldown);
            postScreenshotCooldown = 0;
            phase = Phase.PRE_MEASURE_COOLDOWN;
        }
    }

    private static void tickPreMeasureCooldown(Waypoint wp, LocalPlayer clientPlayer) {
        applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);
        if (awaitingScreenshotFinalize) {
            return;
        }
        if (cooldownFramesRemaining > 0) {
            cooldownFramesRemaining--;
            return;
        }

        // Start 100% screenshot-free & disk-I/O-free MEASURE window
        Arrays.fill(wpWallMs, 0.0);
        Arrays.fill(wpRenderWallMs, 0.0);
        Arrays.fill(wpGpuMs, 0.0);
        Arrays.fill(wpRtAsMs, 0.0);
        Arrays.fill(wpTlasMs, 0.0);
        wpSampleCount = 0;
        wpRenderWallCount = 0;
        long nowNs = System.nanoTime();
        lastMeasureWallNs = nowNs;
        lastMoveNs = nowNs;
        flyDistTraveled = 0.0;
        serverSyncCounter = 0;

        long gcCount = readTotalGcCount();
        long gcTime = readTotalGcTimeMs();
        wpGcStartCount = gcCount;
        wpGcStartTimeMs = gcTime;
        prevFrameGcCount = gcCount;
        prevFrameGcTimeMs = gcTime;
        wpGcMaxPauseMs = 0L;
        wpGcFrames = 0;
        wpHeapPeakMb = readHeapUsedMb();
        wpPeakVramMb = 0;
        wpLastVramPollSample = -VRAM_POLL_INTERVAL;

        wpCpuFenceSum = 0.0;
        wpCpuPacingSum = 0.0;
        wpCpuAcquireSum = 0.0;
        wpCpuUploadsSum = 0.0;
        wpCpuTickCullSum = 0.0;
        wpCpuHybridPrepSum = 0.0;
        wpCpuTlasParamsSum = 0.0;
        wpCpuGbufferRecSum = 0.0;
        wpCpuComputeRecSum = 0.0;
        wpCpuPostHandHudSum = 0.0;
        wpCpuSubmitPresentSum = 0.0;

        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        if (profiler != null) {
            profiler.resetBenchStats();
            lastMeasureWallFrame = profiler.getLastWallCompletedFrame();
        } else {
            lastMeasureWallFrame = -1L;
        }
        phase = Phase.MEASURE;
    }

    private static void tickMeasure(
            Minecraft mc, MinecraftServer server, Waypoint wp, LocalPlayer clientPlayer, int worldFrame) {
        // Advance motion for WALK_LEG / FLY_LEG during MEASURE
        if (wp.mode == MotionMode.WALK_LEG) {
            double denom = Math.max(1, wp.sampleFrames - 1);
            double u = Math.clamp(wpSampleCount / denom, 0.0, 1.0);
            curX = wp.startX + (wp.endX - wp.startX) * u;
            curY = wp.startY + (wp.endY - wp.startY) * u;
            curZ = wp.startZ + (wp.endZ - wp.startZ) * u;
            syncServerPlayerEvery4Frames(server, curX, curY, curZ);
        } else if (wp.mode == MotionMode.FLY_LEG) {
            long nowMoveNs = System.nanoTime();
            double dtSec = (lastMoveNs != 0L)
                    ? Math.clamp((nowMoveNs - lastMoveNs) * 1e-9, 0.005, 0.05)
                    : (1.0 / 60.0);
            lastMoveNs = nowMoveNs;
            flyDistTraveled += Math.clamp(dtSec * wp.flySpeedBps, 0.25, 0.85);
            curX = wp.startX + wp.flyDirX * flyDistTraveled;
            curY = wp.startY + wp.flyDirY * flyDistTraveled;
            curZ = wp.startZ + wp.flyDirZ * flyDistTraveled;
            syncServerPlayerEvery4Frames(server, curX, curY, curZ);
        }
        applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);

        // Record pure measurement sample (zero screenshots or disk writes in this phase).
        // Primary wall cadence uses post-vkWaitForFences delta (GpuPassProfiler.getLastWallMs()),
        // eliminating phantom 20 Hz Minecraft.tick() phase differentiation while aligning 1:1
        // with CpuFrameTimings.getLastMs(...) from the exact same completed frame window.
        long nowNs = System.nanoTime();
        double renderWallMs = (lastMeasureWallNs != 0L) ? ((nowNs - lastMeasureWallNs) * 1e-6) : 0.0;
        lastMeasureWallNs = nowNs;

        if (wpSampleCount < wp.sampleFrames && wpSampleCount < MAX_WP_SAMPLES) {
            GpuPassProfiler profiler = GpuPassProfiler.getInstance();
            CpuFrameTimings cpu = CpuFrameTimings.getInstance();
            double dtMs = 0.0;
            if (profiler != null && profiler.isSupported()) {
                long wallFrame = profiler.getLastWallCompletedFrame();
                double postFenceMs = profiler.getLastWallMs();
                if (wallFrame > 0L
                        && wallFrame != lastMeasureWallFrame
                        && postFenceMs > 0.05
                        && postFenceMs < 5000.0) {
                    dtMs = postFenceMs;
                    lastMeasureWallFrame = wallFrame;
                }
            } else {
                double cpuWallMs = cpu.getLastWallFrameMs();
                dtMs = (cpuWallMs > 0.05 && cpuWallMs < 5000.0) ? cpuWallMs : renderWallMs;
            }

            if (dtMs > 0.05 && dtMs < 5000.0) {
                int idx = wpSampleCount++;
                wpWallMs[idx] = dtMs;
                if (renderWallMs > 0.05 && renderWallMs < 5000.0 && wpRenderWallCount < MAX_WP_SAMPLES) {
                    wpRenderWallMs[wpRenderWallCount++] = renderWallMs;
                    tourRenderWallSamples.add(renderWallMs);
                }

                double gpuMs = profiler != null ? profiler.getLastSampleMs(GpuPassProfiler.Pass.FRAME_TOTAL) : 0.0;
                double rtAsMs = profiler != null ? profiler.getLastSampleMs(GpuPassProfiler.Pass.RT_AS_BUILD) : 0.0;
                double tlasMs = profiler != null ? profiler.getLastSampleMs(GpuPassProfiler.Pass.TLAS_BUILD) : 0.0;
                wpGpuMs[idx] = gpuMs;
                wpRtAsMs[idx] = rtAsMs;
                wpTlasMs[idx] = tlasMs;

                tourWallSamples.add(dtMs);
                if (gpuMs > 0.0) {
                    tourGpuSamples.add(gpuMs);
                }

                // GC & heap telemetry
                long curGcCount = readTotalGcCount();
                long curGcTime = readTotalGcTimeMs();
                long gcDeltaCount = Math.max(0L, curGcCount - prevFrameGcCount);
                long gcDeltaMs = Math.max(0L, curGcTime - prevFrameGcTimeMs);
                prevFrameGcCount = curGcCount;
                prevFrameGcTimeMs = curGcTime;
                if (gcDeltaCount > 0L || gcDeltaMs > 0L) {
                    wpGcFrames++;
                    tourGcFrames++;
                    if (gcDeltaMs > wpGcMaxPauseMs) {
                        wpGcMaxPauseMs = gcDeltaMs;
                    }
                    if (gcDeltaMs > tourGcMaxPauseMs) {
                        tourGcMaxPauseMs = gcDeltaMs;
                    }
                }
                int heapMb = readHeapUsedMb();
                if (heapMb > wpHeapPeakMb) {
                    wpHeapPeakMb = heapMb;
                }
                if (heapMb > tourHeapPeakMb) {
                    tourHeapPeakMb = heapMb;
                }

                // CPU phase timings from CpuFrameTimings (exact same completed frame window as dtMs)
                double fenceWaitMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.FENCE_WAIT);
                double pacingMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.PACING);
                double acquireMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.ACQUIRE);
                double uploadsMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.UPLOADS);
                double tickCullMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.TICK_AND_CULL);
                double hybridPrepMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.HYBRID_PREP);
                double tlasParamsMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.TLAS_AND_PARAMS);
                double gbufferRecMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.GBUFFER_RECORD);
                double computeRecMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.COMPUTE_RECORD);
                double postHandHudMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.POST_HAND_HUD);
                double submitPresentMs = cpu.getLastMs(CpuFrameTimings.CpuSpan.SUBMIT_PRESENT);

                wpCpuFenceSum += fenceWaitMs;
                wpCpuPacingSum += pacingMs;
                wpCpuAcquireSum += acquireMs;
                wpCpuUploadsSum += uploadsMs;
                wpCpuTickCullSum += tickCullMs;
                wpCpuHybridPrepSum += hybridPrepMs;
                wpCpuTlasParamsSum += tlasParamsMs;
                wpCpuGbufferRecSum += gbufferRecMs;
                wpCpuComputeRecSum += computeRecMs;
                wpCpuPostHandHudSum += postHandHudMs;
                wpCpuSubmitPresentSum += submitPresentMs;

                // Track Tour-wide Top-10 worst wall-time spikes
                considerTopSpike(
                        wp.id, Math.max(0, worldFrame - 1), dtMs, gpuMs, rtAsMs, tlasMs,
                        gcDeltaMs, gcDeltaCount, heapMb,
                        fenceWaitMs, pacingMs, acquireMs, uploadsMs, tickCullMs,
                        hybridPrepMs, tlasParamsMs, gbufferRecMs, computeRecMs,
                        postHandHudMs, submitPresentMs
                );

                // Periodic VRAM poll
                if (wpSampleCount - wpLastVramPollSample >= VRAM_POLL_INTERVAL) {
                    wpLastVramPollSample = wpSampleCount;
                    pollVram();
                }
            }
        }

        if (wpSampleCount >= wp.sampleFrames) {
            // Finalize waypoint metrics BEFORE any screenshot disk I/O!
            WaypointResult res = snapshotWaypointResult(wp);
            waypointResults.add(res);
            prevWpX = curX;
            prevWpY = curY;
            prevWpZ = curZ;
            prevWpDim = wp.dimension;

            Initializer.LOGGER.info(
                    "[HybridTour] Waypoint '{}' DONE: frames={}, wall_avg={}ms ({} FPS), 1%low={} ({}ms), gpu_avg={}ms, >14.3ms={}, >20ms={}, >33ms={}, gc={} ({}ms)",
                    res.id, res.frames,
                    fmt(res.wallAvgMs, "%.2f"), fmt(res.fpsAvg, "%.1f"),
                    fmt(res.fps1Pct, "%.1f"), fmt(res.wallP99Ms, "%.2f"),
                    fmt(res.gpuAvgMs, "%.2f"),
                    res.hitches14_3ms, res.hitches20ms, res.hitches33ms,
                    res.gcCount, res.gcTimeMs
            );

            phase = Phase.STEADY_CAPTURE;
            if (!HybridConfig.AUTO_SCREENSHOT.isBlank()) {
                steadyShotQueued = true;
                queueWaypointScreenshot(wp, "_steady");
            } else {
                if (waypointIndex >= activeWaypoints.length - 1) {
                    finishTourAndQuit(mc);
                } else {
                    readyToAdvanceWaypoint = true;
                }
            }
        }
    }

    private static void tickSteadyCapture(Minecraft mc, Waypoint wp, LocalPlayer clientPlayer) {
        applyClientCamera(clientPlayer, curX, curY, curZ, curYaw, curPitch);
        if (!steadyShotQueued && !awaitingScreenshotFinalize) {
            if (waypointIndex >= activeWaypoints.length - 1) {
                finishTourAndQuit(mc);
            } else {
                readyToAdvanceWaypoint = true;
            }
        }
    }

    private static void queueWaypointScreenshot(Waypoint wp, String suffix) {
        String path = HybridBenchmarkHelper.appendSuffixToPath(
                HybridConfig.AUTO_SCREENSHOT, "_" + wp.id + suffix);
        if (path != null && !path.isBlank()) {
            pendingScreenshotPath = path;
            awaitingScreenshotFinalize = true;
        }
    }

    private static void syncServerPlayerEvery4Frames(MinecraftServer server, double px, double py, double pz) {
        if ((++serverSyncCounter & 3) != 0) {
            return;
        }
        server.execute(() -> {
            if (!server.getPlayerList().getPlayers().isEmpty()) {
                ServerPlayer sp = server.getPlayerList().getPlayers().get(0);
                sp.setPos(px, py, pz);
                sp.level().getChunkSource().move(sp);
            }
        });
    }

    private static void applyClientCamera(LocalPlayer player, double x, double y, double z, float yaw, float pitch) {
        float effYaw = Float.isNaN(HybridConfig.TEST_YAW) ? yaw : HybridConfig.TEST_YAW;
        float effPitch = Float.isNaN(HybridConfig.TEST_PITCH) ? pitch : HybridConfig.TEST_PITCH;
        player.setPos(x, y, z);
        player.xo = x;
        player.yo = y;
        player.zo = z;
        player.setDeltaMovement(0.0, 0.0, 0.0);
        player.setYRot(effYaw);
        player.yRotO = effYaw;
        player.setXRot(effPitch);
        player.xRotO = effPitch;
        player.getAbilities().mayfly = true;
        player.getAbilities().flying = true;
    }

    private static void pollVram() {
        MemoryManager memMgr = MemoryManager.getInstance();
        if (memMgr != null) {
            memMgr.readVramStats(vramScratch);
            if (vramScratch.usageMB > wpPeakVramMb) {
                wpPeakVramMb = vramScratch.usageMB;
            }
            if (vramScratch.usageMB > tourPeakVramMb) {
                tourPeakVramMb = vramScratch.usageMB;
            }
        }
    }

    private static long readTotalGcCount() {
        long total = 0L;
        for (GarbageCollectorMXBean bean : GC_BEANS) {
            long c = bean.getCollectionCount();
            if (c > 0L) {
                total += c;
            }
        }
        return total;
    }

    private static long readTotalGcTimeMs() {
        long total = 0L;
        for (GarbageCollectorMXBean bean : GC_BEANS) {
            long t = bean.getCollectionTime();
            if (t > 0L) {
                total += t;
            }
        }
        return total;
    }

    private static int readHeapUsedMb() {
        Runtime rt = Runtime.getRuntime();
        return (int) Math.max(0L, (rt.totalMemory() - rt.freeMemory()) >> 20);
    }

    private static String classifySpike(
            double wallMs, double gpuMs, double rtAsMs, double tlasMs,
            long gcDeltaMs, long gcDeltaCount,
            double fenceWaitMs, double acquireMs, double uploadsMs, double tickCullMs) {
        if (gcDeltaMs >= 4L || (gcDeltaCount > 0L && gcDeltaMs >= wallMs * 0.25)) {
            return "GC_PAUSE";
        }
        if (rtAsMs >= 3.0 && rtAsMs >= wallMs * 0.20) {
            return "RT_AS_BUILD";
        }
        if (tlasMs >= 2.0 && tlasMs >= wallMs * 0.15) {
            return "TLAS_BUILD";
        }
        if (uploadsMs >= 3.0 && uploadsMs >= wallMs * 0.20) {
            return "CPU_UPLOADS";
        }
        if (tickCullMs >= 4.0 && tickCullMs >= wallMs * 0.25) {
            return "CPU_TICK_CULL";
        }
        if (acquireMs >= 4.0 && acquireMs >= wallMs * 0.25) {
            return "ACQUIRE_VSYNC";
        }
        if (gpuMs >= wallMs * 0.65 || (fenceWaitMs >= wallMs * 0.35 && gpuMs >= 10.0)) {
            return "GPU_BOUND";
        }
        return "OTHER";
    }

    private static void considerTopSpike(
            String waypointId, int worldFrame, double wallMs, double gpuMs,
            double rtAsMs, double tlasMs, long gcDeltaMs, long gcDeltaCount, int heapUsedMb,
            double fenceWaitMs, double pacingMs, double acquireMs, double uploadsMs, double tickCullMs,
            double hybridPrepMs, double tlasParamsMs, double gbufferRecMs, double computeRecMs,
            double postHandHudMs, double submitPresentMs) {
        if (topSpikes.size() >= TOP_SPIKE_LIMIT
                && wallMs <= topSpikes.get(topSpikes.size() - 1).wallMs) {
            return;
        }
        String cause = classifySpike(
                wallMs, gpuMs, rtAsMs, tlasMs, gcDeltaMs, gcDeltaCount,
                fenceWaitMs, acquireMs, uploadsMs, tickCullMs
        );
        SpikeRecord rec = new SpikeRecord(
                waypointId, worldFrame, wallMs, gpuMs, rtAsMs, tlasMs,
                gcDeltaMs, gcDeltaCount, heapUsedMb,
                fenceWaitMs, pacingMs, acquireMs, uploadsMs, tickCullMs,
                hybridPrepMs, tlasParamsMs, gbufferRecMs, computeRecMs,
                postHandHudMs, submitPresentMs, cause
        );
        int pos = topSpikes.size();
        while (pos > 0 && wallMs > topSpikes.get(pos - 1).wallMs) {
            pos--;
        }
        topSpikes.add(pos, rec);
        if (topSpikes.size() > TOP_SPIKE_LIMIT) {
            topSpikes.remove(TOP_SPIKE_LIMIT);
        }
    }

    private static WaypointResult snapshotWaypointResult(Waypoint wp) {
        int n = wpSampleCount;
        double[] wallSorted = Arrays.copyOf(wpWallMs, n);
        Arrays.sort(wallSorted);

        double wallSum = 0.0;
        int h14 = 0;
        int h20 = 0;
        int h33 = 0;
        for (double v : wallSorted) {
            wallSum += v;
            if (v > HITCH_70FPS_MS) {
                h14++;
            }
            if (v > HITCH_20MS) {
                h20++;
            }
            if (v > HITCH_33MS) {
                h33++;
            }
        }
        double wallAvg = n > 0 ? wallSum / n : 0.0;
        double wallP50 = HybridBenchmarkHelper.percentile(wallSorted, 0.50);
        double wallP95 = HybridBenchmarkHelper.percentile(wallSorted, 0.95);
        double wallP99 = HybridBenchmarkHelper.percentile(wallSorted, 0.99);
        double wallP999 = HybridBenchmarkHelper.percentile(wallSorted, 0.999);
        double wallMax = n > 0 ? wallSorted[n - 1] : 0.0;

        double renderWallP99 = 0.0;
        if (wpRenderWallCount > 0) {
            double[] renderSorted = Arrays.copyOf(wpRenderWallMs, wpRenderWallCount);
            Arrays.sort(renderSorted);
            renderWallP99 = HybridBenchmarkHelper.percentile(renderSorted, 0.99);
        }

        double[] gpuValid = new double[n];
        int gpuCount = 0;
        double gpuSum = 0.0;
        for (int i = 0; i < n; i++) {
            if (wpGpuMs[i] > 0.0) {
                gpuValid[gpuCount++] = wpGpuMs[i];
                gpuSum += wpGpuMs[i];
            }
        }
        double gpuAvg = 0.0, gpuP50 = 0.0, gpuP99 = 0.0, gpuP999 = 0.0, gpuMax = 0.0;
        if (gpuCount > 0) {
            double[] gpuSorted = Arrays.copyOf(gpuValid, gpuCount);
            Arrays.sort(gpuSorted);
            gpuAvg = gpuSum / gpuCount;
            gpuP50 = HybridBenchmarkHelper.percentile(gpuSorted, 0.50);
            gpuP99 = HybridBenchmarkHelper.percentile(gpuSorted, 0.99);
            gpuP999 = HybridBenchmarkHelper.percentile(gpuSorted, 0.999);
            gpuMax = gpuSorted[gpuCount - 1];
        }

        long wpGcCount = Math.max(0L, readTotalGcCount() - wpGcStartCount);
        long wpGcTime = Math.max(0L, readTotalGcTimeMs() - wpGcStartTimeMs);
        tourGcTotalCount += wpGcCount;
        tourGcTotalTimeMs += wpGcTime;

        pollVram();
        int vramUsed = vramScratch.usageMB;

        HybridWorldRenderer hybrid = Renderer.getInstance() != null
                ? Renderer.getInstance().getHybridWorldRenderer() : null;
        PostProcessManager pp = hybrid != null ? hybrid.getPostProcessManager() : null;
        double adaptedExp = pp != null ? pp.getLastAdaptedExposure() : 0.0;
        double avgLum = pp != null ? pp.getLastAvgLum() : 0.0;

        GpuPassProfiler profiler = GpuPassProfiler.getInstance();
        Map<String, Double> passMs = profiler != null
                ? profiler.snapshotBenchPassAverages()
                : new LinkedHashMap<>();

        double invN = n > 0 ? (1.0 / n) : 0.0;
        return new WaypointResult(
                wp.id, wp.mode.name(), n,
                wallAvg > 0.0 ? 1000.0 / wallAvg : 0.0,
                wallP99 > 0.0 ? 1000.0 / wallP99 : 0.0,
                wallP999 > 0.0 ? 1000.0 / wallP999 : 0.0,
                wallAvg, wallP50, wallP95, wallP99, wallP999, wallMax,
                renderWallP99,
                gpuAvg, gpuP50, gpuP99, gpuP999, gpuMax,
                h14, h20, h33,
                wpGcCount, wpGcTime, wpGcMaxPauseMs, wpGcFrames, wpHeapPeakMb,
                vramUsed, wpPeakVramMb, adaptedExp, avgLum,
                wpCpuFenceSum * invN, wpCpuPacingSum * invN, wpCpuAcquireSum * invN,
                wpCpuUploadsSum * invN, wpCpuTickCullSum * invN, wpCpuHybridPrepSum * invN,
                wpCpuTlasParamsSum * invN, wpCpuGbufferRecSum * invN, wpCpuComputeRecSum * invN,
                wpCpuPostHandHudSum * invN, wpCpuSubmitPresentSum * invN,
                passMs
        );
    }

    private static void finishTourAndQuit(Minecraft mc) {
        phase = Phase.DONE;
        if (!reportWritten) {
            reportWritten = true;
            writeTourOutputs();
        }
        HybridBenchmarkHelper.restoreOptionsIfSaved();
        if (HybridConfig.AUTO_QUIT && !autoQuitIssued) {
            autoQuitIssued = true;
            GpuPassProfiler profiler = GpuPassProfiler.getInstance();
            if (profiler != null) {
                Initializer.LOGGER.info("[GpuPassProfiler] {}", profiler.getSummary());
            }
            Initializer.LOGGER.info(
                    "[HybridTour] Tour '{}' completed ({} waypoints, {} frames); autoQuit=true -> stopping Minecraft cleanly.",
                    activeTourName, waypointResults.size(), tourWallSamples.size()
            );
            if (mc != null) {
                mc.stop();
            }
        }
    }

    private static void writeTourOutputs() {
        int totalFrames = tourWallSamples.size();
        double[] wallSorted = new double[totalFrames];
        double wallSum = 0.0;
        int totalH14 = 0, totalH20 = 0, totalH33 = 0;
        for (int i = 0; i < totalFrames; i++) {
            double v = tourWallSamples.get(i);
            wallSorted[i] = v;
            wallSum += v;
            if (v > HITCH_70FPS_MS) {
                totalH14++;
            }
            if (v > HITCH_20MS) {
                totalH20++;
            }
            if (v > HITCH_33MS) {
                totalH33++;
            }
        }
        Arrays.sort(wallSorted);
        double wallAvg = totalFrames > 0 ? wallSum / totalFrames : 0.0;
        double wallP50 = HybridBenchmarkHelper.percentile(wallSorted, 0.50);
        double wallP95 = HybridBenchmarkHelper.percentile(wallSorted, 0.95);
        double wallP99 = HybridBenchmarkHelper.percentile(wallSorted, 0.99);
        double wallP999 = HybridBenchmarkHelper.percentile(wallSorted, 0.999);
        double wallMax = totalFrames > 0 ? wallSorted[totalFrames - 1] : 0.0;
        double fpsAvg = wallAvg > 0.0 ? 1000.0 / wallAvg : 0.0;
        double fps1Pct = wallP99 > 0.0 ? 1000.0 / wallP99 : 0.0;
        double fps01Pct = wallP999 > 0.0 ? 1000.0 / wallP999 : 0.0;

        double renderWallP99 = 0.0;
        int rwN = tourRenderWallSamples.size();
        if (rwN > 0) {
            double[] rwSorted = new double[rwN];
            for (int i = 0; i < rwN; i++) {
                rwSorted[i] = tourRenderWallSamples.get(i);
            }
            Arrays.sort(rwSorted);
            renderWallP99 = HybridBenchmarkHelper.percentile(rwSorted, 0.99);
        }

        int gpuN = tourGpuSamples.size();
        double[] gpuSorted = new double[gpuN];
        double gpuSum = 0.0;
        for (int i = 0; i < gpuN; i++) {
            double v = tourGpuSamples.get(i);
            gpuSorted[i] = v;
            gpuSum += v;
        }
        Arrays.sort(gpuSorted);
        double gpuAvg = gpuN > 0 ? gpuSum / gpuN : 0.0;
        double gpuP50 = HybridBenchmarkHelper.percentile(gpuSorted, 0.50);
        double gpuP99 = HybridBenchmarkHelper.percentile(gpuSorted, 0.99);
        double gpuP999 = HybridBenchmarkHelper.percentile(gpuSorted, 0.999);
        double gpuMax = gpuN > 0 ? gpuSorted[gpuN - 1] : 0.0;

        // Frame-weighted average of GPU passes across all waypoints
        Map<String, Double> passWeightedSum = new LinkedHashMap<>();
        Map<String, Integer> passWeight = new LinkedHashMap<>();
        for (WaypointResult wr : waypointResults) {
            int w = Math.max(1, wr.frames);
            for (Map.Entry<String, Double> e : wr.passesMs.entrySet()) {
                passWeightedSum.merge(e.getKey(), e.getValue() * w, Double::sum);
                passWeight.merge(e.getKey(), w, Integer::sum);
            }
        }
        Map<String, Double> tourPassesMs = new LinkedHashMap<>();
        for (Map.Entry<String, Double> e : passWeightedSum.entrySet()) {
            int w = passWeight.getOrDefault(e.getKey(), 1);
            tourPassesMs.put(e.getKey(), e.getValue() / w);
        }

        // VRAM snapshot
        int vramUsedMb = 0, vramBudgetMb = 0, vramHeapMb = 0, vramVmaMb = 0;
        boolean exactBudget = false;
        MemoryManager memMgr = MemoryManager.getInstance();
        if (memMgr != null) {
            memMgr.readVramStats(vramScratch);
            vramUsedMb = vramScratch.usageMB;
            vramBudgetMb = vramScratch.budgetMB > 0 ? vramScratch.budgetMB : vramScratch.heapTotalMB;
            vramHeapMb = vramScratch.heapTotalMB;
            vramVmaMb = vramScratch.vmaAllocatedMB;
            exactBudget = vramScratch.exactBudget;
            if (vramUsedMb > tourPeakVramMb) {
                tourPeakVramMb = vramUsedMb;
            }
        }

        // Log Top-10 spikes via [BENCH_HITCH] and standard [BENCH_SUMMARY] line
        for (SpikeRecord sp : topSpikes) {
            Initializer.LOGGER.info(
                    "[BENCH_HITCH] wp={} frame={} wall_ms={} gpu_ms={} rt_as={} tlas={} gc_ms={} cause={}",
                    sp.waypointId, sp.worldFrame,
                    fmt(sp.wallMs, "%.3f"), fmt(sp.gpuMs, "%.3f"),
                    fmt(sp.rtAsMs, "%.3f"), fmt(sp.tlasMs, "%.3f"),
                    sp.gcDeltaMs, sp.cause
            );
        }

        StringBuilder passesCompact = new StringBuilder(256);
        passesCompact.append('{');
        boolean firstPass = true;
        for (Map.Entry<String, Double> e : tourPassesMs.entrySet()) {
            if (!firstPass) {
                passesCompact.append(',');
            }
            firstPass = false;
            passesCompact.append(e.getKey()).append('=').append(fmt(e.getValue(), "%.3f"));
        }
        passesCompact.append('}');

        Initializer.LOGGER.info(
                "[BENCH_SUMMARY] scene={} frames={} fps_avg={} fps_1pct={} frame_ms_avg={} frame_ms_p50={} frame_ms_p95={} frame_ms_p99={} p999_ms={} max_ms={} hitches_14_3ms={} hitches_20ms={} hitches_33ms={} vram_used_mib={} vram_peak_mib={} vram_budget_mib={} vram_heap_mib={} vram_vma_mib={} passes={}",
                activeTourName, totalFrames,
                fmt(fpsAvg, "%.2f"), fmt(fps1Pct, "%.2f"),
                fmt(wallAvg, "%.3f"), fmt(wallP50, "%.3f"), fmt(wallP95, "%.3f"),
                fmt(wallP99, "%.3f"), fmt(wallP999, "%.3f"), fmt(wallMax, "%.3f"),
                totalH14, totalH20, totalH33,
                vramUsedMb, tourPeakVramMb, vramBudgetMb, vramHeapMb, vramVmaMb,
                passesCompact.toString()
        );

        String summaryJsonStr = HybridBenchmarkHelper.getBenchSummaryJsonPath();
        if (!summaryJsonStr.isBlank()) {
            Path jsonPath = Path.of(summaryJsonStr);
            writeTourJson(
                    jsonPath, totalFrames, fpsAvg, fps1Pct, fps01Pct,
                    wallAvg, wallP50, wallP95, wallP99, wallP999, wallMax, renderWallP99,
                    gpuAvg, gpuP50, gpuP99, gpuP999, gpuMax,
                    totalH14, totalH20, totalH33,
                    vramUsedMb, tourPeakVramMb, vramBudgetMb, vramHeapMb, vramVmaMb, exactBudget,
                    tourPassesMs
            );

            Path mdDir = (jsonPath.getParent() != null)
                    ? jsonPath.getParent().resolve(activeTourName + "_tour")
                    : Path.of(activeTourName + "_tour");
            writeTourMarkdown(
                    mdDir.resolve("tour_report.md"), totalFrames, fpsAvg, fps1Pct, fps01Pct,
                    wallAvg, wallP50, wallP95, wallP99, wallP999, wallMax,
                    gpuAvg, gpuP50, gpuP99, gpuP999, gpuMax,
                    totalH14, totalH20, totalH33,
                    vramUsedMb, tourPeakVramMb, vramBudgetMb, tourPassesMs
            );
        }
    }

    private static void writeTourJson(
            Path outPath,
            int totalFrames, double fpsAvg, double fps1Pct, double fps01Pct,
            double wallAvg, double wallP50, double wallP95, double wallP99, double wallP999, double wallMax,
            double renderWallP99,
            double gpuAvg, double gpuP50, double gpuP99, double gpuP999, double gpuMax,
            int totalH14, int totalH20, int totalH33,
            int vramUsedMb, int vramPeakMb, int vramBudgetMb, int vramHeapMb, int vramVmaMb, boolean exactBudget,
            Map<String, Double> tourPassesMs) {
        try {
            Minecraft mc = Minecraft.getInstance();
            int rd = (mc != null && mc.options != null) ? mc.options.renderDistance().get() : 0;
            int winW = (Renderer.getInstance() != null && Renderer.getInstance().getSwapChain() != null)
                    ? Renderer.getInstance().getSwapChain().getWidth() : 0;
            int winH = (Renderer.getInstance() != null && Renderer.getInstance().getSwapChain() != null)
                    ? Renderer.getInstance().getSwapChain().getHeight() : 0;

            StringBuilder json = new StringBuilder(8192);
            json.append("{\n");
            json.append("  \"scene\": \"").append(HybridBenchmarkHelper.escapeJson(activeTourName)).append("\",\n");
            json.append("  \"tour\": true,\n");
            json.append("  \"waypoint_count\": ").append(waypointResults.size()).append(",\n");
            json.append("  \"frames\": ").append(totalFrames).append(",\n");
            json.append("  \"window_width\": ").append(winW).append(",\n");
            json.append("  \"window_height\": ").append(winH).append(",\n");
            json.append("  \"render_scale\": ").append(fmt(HybridConfig.RENDER_SCALE, "%.3f")).append(",\n");
            json.append("  \"upscaler\": \"").append(HybridBenchmarkHelper.escapeJson(HybridConfig.UPSCALER_MODE.name())).append("\",\n");
            json.append("  \"rt_mode\": \"").append(HybridBenchmarkHelper.escapeJson(HybridConfig.RT_MODE.name())).append("\",\n");
            json.append("  \"rt_radius\": ").append(HybridConfig.RT_RADIUS_CHUNKS).append(",\n");
            json.append("  \"cloud_quality\": \"").append(HybridBenchmarkHelper.escapeJson(HybridConfig.CLOUD_QUALITY.name())).append("\",\n");
            json.append("  \"shadow_resolution\": ").append(HybridConfig.SHADOW_RESOLUTION).append(",\n");
            json.append("  \"render_distance\": ").append(rd).append(",\n");
            json.append("  \"fps_avg\": ").append(fmt(fpsAvg, "%.3f")).append(",\n");
            json.append("  \"fps_1pct\": ").append(fmt(fps1Pct, "%.3f")).append(",\n");
            json.append("  \"fps_01pct\": ").append(fmt(fps01Pct, "%.3f")).append(",\n");
            json.append("  \"frame_ms_avg\": ").append(fmt(wallAvg, "%.4f")).append(",\n");
            json.append("  \"frame_ms_p50\": ").append(fmt(wallP50, "%.4f")).append(",\n");
            json.append("  \"frame_ms_p95\": ").append(fmt(wallP95, "%.4f")).append(",\n");
            json.append("  \"frame_ms_p99\": ").append(fmt(wallP99, "%.4f")).append(",\n");
            json.append("  \"frame_ms_p999\": ").append(fmt(wallP999, "%.4f")).append(",\n");
            json.append("  \"frame_ms_max\": ").append(fmt(wallMax, "%.4f")).append(",\n");
            json.append("  \"render_wall_p99\": ").append(fmt(renderWallP99, "%.4f")).append(",\n");
            json.append("  \"gpu_ms_avg\": ").append(fmt(gpuAvg, "%.4f")).append(",\n");
            json.append("  \"gpu_ms_p50\": ").append(fmt(gpuP50, "%.4f")).append(",\n");
            json.append("  \"gpu_ms_p99\": ").append(fmt(gpuP99, "%.4f")).append(",\n");
            json.append("  \"gpu_ms_p999\": ").append(fmt(gpuP999, "%.4f")).append(",\n");
            json.append("  \"gpu_ms_max\": ").append(fmt(gpuMax, "%.4f")).append(",\n");
            json.append("  \"hitches_14_3ms\": ").append(totalH14).append(",\n");
            json.append("  \"hitches_20ms\": ").append(totalH20).append(",\n");
            json.append("  \"hitches_33ms\": ").append(totalH33).append(",\n");
            json.append("  \"vram_used_mib\": ").append(vramUsedMb).append(",\n");
            json.append("  \"vram_peak_mib\": ").append(vramPeakMb).append(",\n");
            json.append("  \"vram_budget_mib\": ").append(vramBudgetMb).append(",\n");
            json.append("  \"vram_heap_mib\": ").append(vramHeapMb).append(",\n");
            json.append("  \"vram_vma_mib\": ").append(vramVmaMb).append(",\n");
            json.append("  \"vram_exact_budget\": ").append(exactBudget).append(",\n");

            // GC summary object
            json.append("  \"gc\": {\n");
            json.append("    \"mode\": \"").append(HybridBenchmarkHelper.escapeJson(CONFIGURED_GC_MODE)).append("\",\n");
            json.append("    \"collectors\": [");
            for (int i = 0; i < GC_BEANS.length; i++) {
                if (i > 0) {
                    json.append(", ");
                }
                json.append('"').append(HybridBenchmarkHelper.escapeJson(GC_BEANS[i].getName())).append('"');
            }
            json.append("],\n");
            json.append("    \"total_count\": ").append(tourGcTotalCount).append(",\n");
            json.append("    \"total_time_ms\": ").append(tourGcTotalTimeMs).append(",\n");
            json.append("    \"max_pause_ms\": ").append(tourGcMaxPauseMs).append(",\n");
            json.append("    \"frames_with_gc\": ").append(tourGcFrames).append(",\n");
            json.append("    \"heap_peak_mib\": ").append(tourHeapPeakMb).append("\n");
            json.append("  },\n");

            // Top-10 worst spikes
            json.append("  \"top_spikes\": [\n");
            for (int i = 0; i < topSpikes.size(); i++) {
                SpikeRecord sp = topSpikes.get(i);
                json.append("    {\n");
                json.append("      \"rank\": ").append(i + 1).append(",\n");
                json.append("      \"waypoint\": \"").append(HybridBenchmarkHelper.escapeJson(sp.waypointId)).append("\",\n");
                json.append("      \"frame\": ").append(sp.worldFrame).append(",\n");
                json.append("      \"wall_ms\": ").append(fmt(sp.wallMs, "%.3f")).append(",\n");
                json.append("      \"gpu_ms\": ").append(fmt(sp.gpuMs, "%.3f")).append(",\n");
                json.append("      \"rt_as_ms\": ").append(fmt(sp.rtAsMs, "%.3f")).append(",\n");
                json.append("      \"tlas_ms\": ").append(fmt(sp.tlasMs, "%.3f")).append(",\n");
                json.append("      \"gc_ms\": ").append(sp.gcDeltaMs).append(",\n");
                json.append("      \"gc_count\": ").append(sp.gcDeltaCount).append(",\n");
                json.append("      \"heap_mib\": ").append(sp.heapUsedMb).append(",\n");
                json.append("      \"fence_wait_ms\": ").append(fmt(sp.fenceWaitMs, "%.3f")).append(",\n");
                json.append("      \"pacing_ms\": ").append(fmt(sp.pacingMs, "%.3f")).append(",\n");
                json.append("      \"acquire_ms\": ").append(fmt(sp.acquireMs, "%.3f")).append(",\n");
                json.append("      \"uploads_ms\": ").append(fmt(sp.uploadsMs, "%.3f")).append(",\n");
                json.append("      \"tick_cull_ms\": ").append(fmt(sp.tickCullMs, "%.3f")).append(",\n");
                json.append("      \"hybrid_prep_ms\": ").append(fmt(sp.hybridPrepMs, "%.3f")).append(",\n");
                json.append("      \"tlas_params_ms\": ").append(fmt(sp.tlasParamsMs, "%.3f")).append(",\n");
                json.append("      \"gbuffer_rec_ms\": ").append(fmt(sp.gbufferRecMs, "%.3f")).append(",\n");
                json.append("      \"compute_rec_ms\": ").append(fmt(sp.computeRecMs, "%.3f")).append(",\n");
                json.append("      \"post_hand_hud_ms\": ").append(fmt(sp.postHandHudMs, "%.3f")).append(",\n");
                json.append("      \"submit_present_ms\": ").append(fmt(sp.submitPresentMs, "%.3f")).append(",\n");
                json.append("      \"cause\": \"").append(HybridBenchmarkHelper.escapeJson(sp.cause)).append("\"\n");
                json.append(i + 1 < topSpikes.size() ? "    },\n" : "    }\n");
            }
            json.append("  ],\n");

            // Frame-weighted tour GPU passes
            json.append("  \"passes_ms\": {\n");
            int pIdx = 0;
            int pTotal = tourPassesMs.size();
            for (Map.Entry<String, Double> e : tourPassesMs.entrySet()) {
                pIdx++;
                json.append("    \"").append(HybridBenchmarkHelper.escapeJson(e.getKey())).append("\": ")
                        .append(fmt(e.getValue(), "%.4f"))
                        .append(pIdx < pTotal ? ",\n" : "\n");
            }
            json.append("  },\n");

            // Per-waypoint array
            json.append("  \"waypoints\": [\n");
            for (int i = 0; i < waypointResults.size(); i++) {
                WaypointResult wr = waypointResults.get(i);
                json.append("    {\n");
                json.append("      \"id\": \"").append(HybridBenchmarkHelper.escapeJson(wr.id)).append("\",\n");
                json.append("      \"mode\": \"").append(HybridBenchmarkHelper.escapeJson(wr.mode)).append("\",\n");
                json.append("      \"frames\": ").append(wr.frames).append(",\n");
                json.append("      \"fps_avg\": ").append(fmt(wr.fpsAvg, "%.3f")).append(",\n");
                json.append("      \"fps_1pct\": ").append(fmt(wr.fps1Pct, "%.3f")).append(",\n");
                json.append("      \"fps_01pct\": ").append(fmt(wr.fps01Pct, "%.3f")).append(",\n");
                json.append("      \"frame_ms_avg\": ").append(fmt(wr.wallAvgMs, "%.4f")).append(",\n");
                json.append("      \"frame_ms_p50\": ").append(fmt(wr.wallP50Ms, "%.4f")).append(",\n");
                json.append("      \"frame_ms_p95\": ").append(fmt(wr.wallP95Ms, "%.4f")).append(",\n");
                json.append("      \"frame_ms_p99\": ").append(fmt(wr.wallP99Ms, "%.4f")).append(",\n");
                json.append("      \"frame_ms_p999\": ").append(fmt(wr.wallP999Ms, "%.4f")).append(",\n");
                json.append("      \"frame_ms_max\": ").append(fmt(wr.wallMaxMs, "%.4f")).append(",\n");
                json.append("      \"render_wall_p99\": ").append(fmt(wr.renderWallP99Ms, "%.4f")).append(",\n");
                json.append("      \"gpu_ms_avg\": ").append(fmt(wr.gpuAvgMs, "%.4f")).append(",\n");
                json.append("      \"gpu_ms_p50\": ").append(fmt(wr.gpuP50Ms, "%.4f")).append(",\n");
                json.append("      \"gpu_ms_p99\": ").append(fmt(wr.gpuP99Ms, "%.4f")).append(",\n");
                json.append("      \"gpu_ms_p999\": ").append(fmt(wr.gpuP999Ms, "%.4f")).append(",\n");
                json.append("      \"gpu_ms_max\": ").append(fmt(wr.gpuMaxMs, "%.4f")).append(",\n");
                json.append("      \"hitches_14_3ms\": ").append(wr.hitches14_3ms).append(",\n");
                json.append("      \"hitches_20ms\": ").append(wr.hitches20ms).append(",\n");
                json.append("      \"hitches_33ms\": ").append(wr.hitches33ms).append(",\n");
                json.append("      \"gc_count\": ").append(wr.gcCount).append(",\n");
                json.append("      \"gc_time_ms\": ").append(wr.gcTimeMs).append(",\n");
                json.append("      \"gc_max_pause_ms\": ").append(wr.gcMaxPauseMs).append(",\n");
                json.append("      \"gc_frames\": ").append(wr.gcFrames).append(",\n");
                json.append("      \"heap_peak_mib\": ").append(wr.heapPeakMb).append(",\n");
                json.append("      \"vram_used_mib\": ").append(wr.vramUsedMb).append(",\n");
                json.append("      \"vram_peak_mib\": ").append(wr.vramPeakMb).append(",\n");
                json.append("      \"adapted_exp\": ").append(fmt(wr.adaptedExp, "%.4f")).append(",\n");
                json.append("      \"avg_lum\": ").append(fmt(wr.avgLum, "%.5f")).append(",\n");
                json.append("      \"cpu_ms\": {\n");
                json.append("        \"FENCE_WAIT\": ").append(fmt(wr.cpuFenceWaitMs, "%.4f")).append(",\n");
                json.append("        \"PACING\": ").append(fmt(wr.cpuPacingMs, "%.4f")).append(",\n");
                json.append("        \"ACQUIRE\": ").append(fmt(wr.cpuAcquireMs, "%.4f")).append(",\n");
                json.append("        \"UPLOADS\": ").append(fmt(wr.cpuUploadsMs, "%.4f")).append(",\n");
                json.append("        \"TICK_AND_CULL\": ").append(fmt(wr.cpuTickCullMs, "%.4f")).append(",\n");
                json.append("        \"HYBRID_PREP\": ").append(fmt(wr.cpuHybridPrepMs, "%.4f")).append(",\n");
                json.append("        \"TLAS_AND_PARAMS\": ").append(fmt(wr.cpuTlasParamsMs, "%.4f")).append(",\n");
                json.append("        \"GBUFFER_RECORD\": ").append(fmt(wr.cpuGbufferRecMs, "%.4f")).append(",\n");
                json.append("        \"COMPUTE_RECORD\": ").append(fmt(wr.cpuComputeRecMs, "%.4f")).append(",\n");
                json.append("        \"POST_HAND_HUD\": ").append(fmt(wr.cpuPostHandHudMs, "%.4f")).append(",\n");
                json.append("        \"SUBMIT_PRESENT\": ").append(fmt(wr.cpuSubmitPresentMs, "%.4f")).append("\n");
                json.append("      },\n");
                json.append("      \"passes_ms\": {\n");
                int wpPIdx = 0;
                int wpPTotal = wr.passesMs.size();
                for (Map.Entry<String, Double> e : wr.passesMs.entrySet()) {
                    wpPIdx++;
                    json.append("        \"").append(HybridBenchmarkHelper.escapeJson(e.getKey())).append("\": ")
                            .append(fmt(e.getValue(), "%.4f"))
                            .append(wpPIdx < wpPTotal ? ",\n" : "\n");
                }
                json.append("      }\n");
                json.append(i + 1 < waypointResults.size() ? "    },\n" : "    }\n");
            }
            json.append("  ]\n");
            json.append("}\n");

            writeAtomic(outPath, json.toString());
            Initializer.LOGGER.info("[HybridTour] Wrote tour JSON summary -> {}", outPath.toAbsolutePath());
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridTour] Failed to write tour JSON summary: {}", outPath, e);
        }
    }

    private static void writeTourMarkdown(
            Path outPath,
            int totalFrames, double fpsAvg, double fps1Pct, double fps01Pct,
            double wallAvg, double wallP50, double wallP95, double wallP99, double wallP999, double wallMax,
            double gpuAvg, double gpuP50, double gpuP99, double gpuP999, double gpuMax,
            int totalH14, int totalH20, int totalH33,
            int vramUsedMb, int vramPeakMb, int vramBudgetMb,
            Map<String, Double> tourPassesMs) {
        try {
            StringBuilder md = new StringBuilder(4096);
            md.append("# VulkanMod Hybrid Tour Report: `").append(activeTourName).append("`\n\n");
            md.append("## Full-Tour Summary\n\n");
            md.append("- **Waypoints:** `").append(waypointResults.size()).append("` | **Measured Frames:** `").append(totalFrames).append("` (100% screenshot-free)\n");
            md.append("- **Wall FPS:** Avg `").append(fmt(fpsAvg, "%.1f")).append("` | 1% Low `").append(fmt(fps1Pct, "%.1f")).append("` | 0.1% Low `").append(fmt(fps01Pct, "%.1f")).append("`\n");
            md.append("- **Wall Frame Time (ms):** Avg `").append(fmt(wallAvg, "%.2f")).append("` | P50 `").append(fmt(wallP50, "%.2f")).append("` | P95 `").append(fmt(wallP95, "%.2f")).append("` | P99 `").append(fmt(wallP99, "%.2f")).append("` | P99.9 `").append(fmt(wallP999, "%.2f")).append("` | Max `").append(fmt(wallMax, "%.2f")).append("`\n");
            md.append("- **GPU Frame Time (ms):** Avg `").append(fmt(gpuAvg, "%.2f")).append("` | P50 `").append(fmt(gpuP50, "%.2f")).append("` | P99 `").append(fmt(gpuP99, "%.2f")).append("` | P99.9 `").append(fmt(gpuP999, "%.2f")).append("` | Max `").append(fmt(gpuMax, "%.2f")).append("`\n");
            md.append("- **Hitches:** `>14.29ms (<70 FPS)`: `").append(totalH14).append("` | `>20ms`: `").append(totalH20).append("` | `>33.3ms`: `").append(totalH33).append("`\n");
            md.append("- **GC (`").append(CONFIGURED_GC_MODE).append("`):** Count `").append(tourGcTotalCount).append("` | Total `").append(tourGcTotalTimeMs).append(" ms` | Max Pause `").append(tourGcMaxPauseMs).append(" ms` | Frames w/ GC `").append(tourGcFrames).append("` | Peak Heap `").append(tourHeapPeakMb).append(" MiB`\n");
            md.append("- **VRAM:** End `").append(vramUsedMb).append(" MiB` | Peak `").append(vramPeakMb).append(" MiB` | Budget `").append(vramBudgetMb).append(" MiB`\n\n");

            md.append("## Per-Waypoint Breakdown\n\n");
            md.append("| Waypoint | Mode | Frames | Avg FPS | 1% Low | 0.1% Low | Wall Avg | Wall P50 | Wall P99 | Wall Max | GPU Avg | GPU P99 | >14.3ms | >20ms | >33ms | GC (cnt/ms) | Peak Heap |\n");
            md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|\n");
            for (WaypointResult wr : waypointResults) {
                md.append("| `").append(wr.id).append("` | ").append(wr.mode)
                        .append(" | ").append(wr.frames)
                        .append(" | ").append(fmt(wr.fpsAvg, "%.1f"))
                        .append(" | ").append(fmt(wr.fps1Pct, "%.1f"))
                        .append(" | ").append(fmt(wr.fps01Pct, "%.1f"))
                        .append(" | ").append(fmt(wr.wallAvgMs, "%.2f"))
                        .append(" | ").append(fmt(wr.wallP50Ms, "%.2f"))
                        .append(" | ").append(fmt(wr.wallP99Ms, "%.2f"))
                        .append(" | ").append(fmt(wr.wallMaxMs, "%.2f"))
                        .append(" | ").append(fmt(wr.gpuAvgMs, "%.2f"))
                        .append(" | ").append(fmt(wr.gpuP99Ms, "%.2f"))
                        .append(" | ").append(wr.hitches14_3ms)
                        .append(" | ").append(wr.hitches20ms)
                        .append(" | ").append(wr.hitches33ms)
                        .append(" | ").append(wr.gcCount).append('/').append(wr.gcTimeMs).append("ms")
                        .append(" | ").append(wr.heapPeakMb).append(" MiB |\n");
            }

            if (!topSpikes.isEmpty()) {
                md.append("\n## Top-10 Worst Wall-Time Spikes\n\n");
                md.append("| # | Waypoint | Frame | Wall ms | GPU ms | RT_AS | TLAS | GC ms | Fence | Acq | Upl | Tick/Cull | TLAS/P | GBufRec | CompRec | Heap | Cause |\n");
                md.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
                for (int i = 0; i < topSpikes.size(); i++) {
                    SpikeRecord sp = topSpikes.get(i);
                    md.append("| ").append(i + 1)
                            .append(" | `").append(sp.waypointId).append("` | ").append(sp.worldFrame)
                            .append(" | ").append(fmt(sp.wallMs, "%.2f"))
                            .append(" | ").append(fmt(sp.gpuMs, "%.2f"))
                            .append(" | ").append(fmt(sp.rtAsMs, "%.2f"))
                            .append(" | ").append(fmt(sp.tlasMs, "%.2f"))
                            .append(" | ").append(sp.gcDeltaMs)
                            .append(" | ").append(fmt(sp.fenceWaitMs, "%.2f"))
                            .append(" | ").append(fmt(sp.acquireMs, "%.2f"))
                            .append(" | ").append(fmt(sp.uploadsMs, "%.2f"))
                            .append(" | ").append(fmt(sp.tickCullMs, "%.2f"))
                            .append(" | ").append(fmt(sp.tlasParamsMs, "%.2f"))
                            .append(" | ").append(fmt(sp.gbufferRecMs, "%.2f"))
                            .append(" | ").append(fmt(sp.computeRecMs, "%.2f"))
                            .append(" | ").append(sp.heapUsedMb)
                            .append(" | **").append(sp.cause).append("** |\n");
                }
            }

            if (!tourPassesMs.isEmpty()) {
                md.append("\n## Frame-Weighted Tour GPU Passes (ms)\n\n");
                md.append("| Pass | Avg ms |\n|---|---:|\n");
                for (Map.Entry<String, Double> e : tourPassesMs.entrySet()) {
                    md.append("| `").append(e.getKey()).append("` | ").append(fmt(e.getValue(), "%.3f")).append(" |\n");
                }
            }

            writeAtomic(outPath, md.toString());
            Initializer.LOGGER.info("[HybridTour] Wrote tour Markdown report -> {}", outPath.toAbsolutePath());
        } catch (Exception e) {
            Initializer.LOGGER.error("[HybridTour] Failed to write tour Markdown report: {}", outPath, e);
        }
    }

    private static void writeAtomic(Path outPath, String content) throws Exception {
        if (outPath.getParent() != null) {
            Files.createDirectories(outPath.getParent());
        }
        Path tmp = outPath.resolveSibling(outPath.getFileName().toString() + ".tmp");
        Files.writeString(tmp, content, StandardCharsets.UTF_8);
        Files.move(tmp, outPath, StandardCopyOption.REPLACE_EXISTING);
    }

    private static String fmt(double val, String spec) {
        return String.format(Locale.ROOT, spec, Double.isFinite(val) ? val : 0.0);
    }
}
