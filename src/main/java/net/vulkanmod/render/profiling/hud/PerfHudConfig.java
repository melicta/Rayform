package net.vulkanmod.render.profiling.hud;

import net.vulkanmod.Initializer;
import net.vulkanmod.config.Config;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridTourRunner;

/**
 * Runtime configuration for the Performance Metrics HUD.
 * Values initialize from {@link Initializer#CONFIG} (when available) and are overridden
 * by {@code -Dvulkanmod.perfHud.*} JVM system properties.
 */
public final class PerfHudConfig {

    public static final int MIN_OPACITY = 30;
    public static final int MAX_OPACITY = 95;
    public static final int DEFAULT_OPACITY = 75;

    public static final int MIN_SCALE_PERCENT = 60;
    public static final int MAX_SCALE_PERCENT = 120;
    public static final int DEFAULT_SCALE_PERCENT = 85;

    public static final int MIN_REFRESH_MS = 100;
    public static final int MAX_REFRESH_MS = 500;
    public static final int DEFAULT_REFRESH_MS = 200;

    private static final Config STARTUP_CONFIG = Initializer.CONFIG;

    public static volatile PerfHudMode MODE = PerfHudMode.fromString(
            resolveString(
                    "vulkanmod.perfHud.mode",
                    STARTUP_CONFIG != null ? STARTUP_CONFIG.perfHudMode : "OFF",
                    "OFF"
            )
    );

    public static volatile PerfHudCorner CORNER = PerfHudCorner.fromString(
            resolveString(
                    "vulkanmod.perfHud.corner",
                    STARTUP_CONFIG != null ? STARTUP_CONFIG.perfHudCorner : "TOP_LEFT",
                    "TOP_LEFT"
            )
    );

    public static volatile int OPACITY = parseIntClamped(
            "vulkanmod.perfHud.opacity",
            STARTUP_CONFIG != null ? STARTUP_CONFIG.perfHudOpacity : DEFAULT_OPACITY,
            DEFAULT_OPACITY,
            MIN_OPACITY,
            MAX_OPACITY
    );

    public static volatile int SCALE_PERCENT = parseIntClamped(
            "vulkanmod.perfHud.scale",
            STARTUP_CONFIG != null ? STARTUP_CONFIG.perfHudScale : DEFAULT_SCALE_PERCENT,
            DEFAULT_SCALE_PERCENT,
            MIN_SCALE_PERCENT,
            MAX_SCALE_PERCENT
    );

    public static volatile int REFRESH_MS = parseIntClamped(
            "vulkanmod.perfHud.refreshMs",
            STARTUP_CONFIG != null ? STARTUP_CONFIG.perfHudRefreshMs : DEFAULT_REFRESH_MS,
            DEFAULT_REFRESH_MS,
            MIN_REFRESH_MS,
            MAX_REFRESH_MS
    );

    public static volatile boolean SHOW_IN_F3 = parseBooleanProperty(
            "vulkanmod.perfHud.showInF3",
            STARTUP_CONFIG != null && STARTUP_CONFIG.perfHudShowInF3
    );

    public static volatile boolean FORCE_IN_BENCH = parseBooleanProperty(
            "vulkanmod.perfHud.forceInBench",
            false
    );

    private static volatile PerfHudMode lastActiveMode =
            (MODE != PerfHudMode.OFF) ? MODE : PerfHudMode.STANDARD;

    private PerfHudConfig() {
    }

    public static boolean isSuppressedByBench() {
        if (FORCE_IN_BENCH) {
            return false;
        }
        return (HybridConfig.AUTO_SCREENSHOT != null && !HybridConfig.AUTO_SCREENSHOT.isBlank())
                || (HybridConfig.AUTO_SCREENSHOT_2 != null && !HybridConfig.AUTO_SCREENSHOT_2.isBlank())
                || HybridConfig.AUTO_SCREENSHOT_BURST_COUNT > 0
                || (HybridConfig.BENCH_SCENE != null && !HybridConfig.BENCH_SCENE.isBlank());
    }

    public static boolean isVisible(boolean f3Open) {
        return MODE != PerfHudMode.OFF && !isSuppressedByBench() && (!f3Open || SHOW_IN_F3);
    }

    public static boolean isCollecting() {
        return (MODE != PerfHudMode.OFF && !isSuppressedByBench())
                || HybridTourRunner.isTourScene(HybridConfig.BENCH_SCENE);
    }

    public static PerfHudMode getLastActiveMode() {
        return lastActiveMode;
    }

    public static void setMode(PerfHudMode mode, boolean persist) {
        PerfHudMode prev = MODE;
        PerfHudMode resolved = (mode != null) ? mode : PerfHudMode.OFF;
        if (resolved != PerfHudMode.OFF) {
            lastActiveMode = resolved;
        }
        MODE = resolved;
        if (prev == PerfHudMode.OFF && resolved != PerfHudMode.OFF) {
            CpuFrameTimings.getInstance().clear();
            FrameMetricsRing.getInstance().clear();
        }
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudMode = resolved.toConfigString();
            if (persist) {
                cfg.write();
            }
        }
    }

    public static void setMode(PerfHudMode mode) {
        setMode(mode, false);
    }

    public static PerfHudMode toggle() {
        PerfHudMode next = (MODE == PerfHudMode.OFF) ? lastActiveMode : PerfHudMode.OFF;
        setMode(next, false);
        return next;
    }

    public static PerfHudMode toggleAndSave() {
        PerfHudMode next = (MODE == PerfHudMode.OFF) ? lastActiveMode : PerfHudMode.OFF;
        setMode(next, true);
        return next;
    }

    public static PerfHudMode cycleMode() {
        PerfHudMode next = MODE.nextCycle();
        setMode(next, false);
        return next;
    }

    public static PerfHudMode cycleModeAndSave() {
        PerfHudMode next = MODE.nextCycle();
        setMode(next, true);
        return next;
    }

    public static void setCorner(PerfHudCorner corner) {
        PerfHudCorner resolved = (corner != null) ? corner : PerfHudCorner.TOP_LEFT;
        CORNER = resolved;
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudCorner = resolved.toConfigString();
        }
    }

    public static void setOpacity(int opacity) {
        int clamped = clampInt(opacity, MIN_OPACITY, MAX_OPACITY);
        OPACITY = clamped;
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudOpacity = clamped;
        }
    }

    public static void setScalePercent(int scalePercent) {
        int clamped = clampInt(scalePercent, MIN_SCALE_PERCENT, MAX_SCALE_PERCENT);
        SCALE_PERCENT = clamped;
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudScale = clamped;
        }
    }

    public static void setRefreshMs(int refreshMs) {
        int clamped = clampInt(refreshMs, MIN_REFRESH_MS, MAX_REFRESH_MS);
        REFRESH_MS = clamped;
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudRefreshMs = clamped;
        }
    }

    public static void setShowInF3(boolean showInF3) {
        SHOW_IN_F3 = showInF3;
        Config cfg = Initializer.CONFIG;
        if (cfg != null) {
            cfg.perfHudShowInF3 = showInF3;
        }
    }

    public static void reloadFromConfig(Config cfg) {
        MODE = PerfHudMode.fromString(
                resolveString("vulkanmod.perfHud.mode", cfg != null ? cfg.perfHudMode : "OFF", "OFF")
        );
        if (MODE != PerfHudMode.OFF) {
            lastActiveMode = MODE;
        }
        CORNER = PerfHudCorner.fromString(
                resolveString("vulkanmod.perfHud.corner", cfg != null ? cfg.perfHudCorner : "TOP_LEFT", "TOP_LEFT")
        );
        OPACITY = parseIntClamped(
                "vulkanmod.perfHud.opacity",
                cfg != null ? cfg.perfHudOpacity : DEFAULT_OPACITY,
                DEFAULT_OPACITY,
                MIN_OPACITY,
                MAX_OPACITY
        );
        SCALE_PERCENT = parseIntClamped(
                "vulkanmod.perfHud.scale",
                cfg != null ? cfg.perfHudScale : DEFAULT_SCALE_PERCENT,
                DEFAULT_SCALE_PERCENT,
                MIN_SCALE_PERCENT,
                MAX_SCALE_PERCENT
        );
        REFRESH_MS = parseIntClamped(
                "vulkanmod.perfHud.refreshMs",
                cfg != null ? cfg.perfHudRefreshMs : DEFAULT_REFRESH_MS,
                DEFAULT_REFRESH_MS,
                MIN_REFRESH_MS,
                MAX_REFRESH_MS
        );
        SHOW_IN_F3 = parseBooleanProperty(
                "vulkanmod.perfHud.showInF3",
                cfg != null && cfg.perfHudShowInF3
        );
        FORCE_IN_BENCH = parseBooleanProperty(
                "vulkanmod.perfHud.forceInBench",
                false
        );
    }

    private static String resolveString(String prop, String configVal, String fallback) {
        String sys = System.getProperty(prop);
        if (sys != null && !sys.isBlank()) {
            return sys.trim();
        }
        if (configVal != null && !configVal.isBlank()) {
            return configVal.trim();
        }
        return fallback;
    }

    private static int parseIntClamped(String prop, int configVal, int fallback, int min, int max) {
        String sys = System.getProperty(prop);
        if (sys != null && !sys.isBlank()) {
            try {
                return clampInt(Integer.parseInt(sys.trim()), min, max);
            } catch (NumberFormatException ignored) {
                return clampInt(fallback, min, max);
            }
        }
        return clampInt(configVal, min, max);
    }

    private static boolean parseBooleanProperty(String prop, boolean defaultVal) {
        String sys = System.getProperty(prop);
        if (sys == null || sys.isBlank()) {
            return defaultVal;
        }
        return Boolean.parseBoolean(sys.trim());
    }

    private static int clampInt(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }
}
