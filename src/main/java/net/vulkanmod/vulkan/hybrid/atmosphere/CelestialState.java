package net.vulkanmod.vulkan.hybrid.atmosphere;

import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.joml.Vector3f;

/**
 * Single source of truth for Sun/Moon ephemeris, lunar phase illumination,
 * Hillaire EGSR 2020 analytic sea-level transmittance, and clamped shadow-light direction.
 *
 * <p>Preserves {@code ShadowMap}'s nominal-20-TPS smooth {@code smoothDayTime} PLL so
 * shadow texel snapping and sky motion remain free of 20 Hz partial-tick jitter.
 * All vectors are pre-allocated and mutated in-place (zero per-frame heap allocations).
 */
public final class CelestialState {

    private static final long TICK_IDLE_THRESHOLD_NS = 250_000_000L;
    private static final double TICKS_PER_DAY = 24000.0;
    private static final long TICKS_PER_DAY_LONG = 24000L;
    private static final double TWO_PI = Math.PI * 2.0;

    // Hillaire EGSR 2020 + 32-lambda spectral atmosphere constants (km, km^-1)
    private static final double PLANET_BOTTOM_RADIUS_KM = 6360.0;
    private static final double PLANET_TOP_RADIUS_KM = 6460.0;
    private static final double OBSERVER_RADIUS_KM = 6360.2;
    private static final double RAYLEIGH_SCALE_HEIGHT_KM = 8.0;
    private static final double MIE_SCALE_HEIGHT_KM = 1.2;
    private static final double OZONE_CENTER_KM = 25.0;
    private static final double OZONE_HALF_WIDTH_KM = 15.0;
    private static final int TRANSMITTANCE_STEPS = 24;

    // Brion/Daumont/Malicet 300 DU Chappuis ozone peak absorption @ 25 km tent (km^-1)
    // at 32 wavelengths: 388.125 .. 736.875 nm (dw = 11.25 nm); matches atmo_transmittance.comp identically.
    private static final double[] O3_32 = {
            0.000002, 0.000006, 0.000009, 0.000019,
            0.000051, 0.000092, 0.000164, 0.000242,
            0.000379, 0.000484, 0.000702, 0.000927,
            0.001147, 0.001491, 0.001748, 0.002101,
            0.002481, 0.002533, 0.002477, 0.002737,
            0.002542, 0.002136, 0.001766, 0.001441,
            0.001156, 0.000910, 0.000722, 0.000576,
            0.000441, 0.000354, 0.000286, 0.000227
    };

    // ASTM E-490 AM0 solar-weighted CIE 1931 2-deg -> Linear Rec.709 transmittance weights
    // (exact per-channel sum == (1, 1, 1); matches atmo_transmittance.comp identically).
    private static final double[][] RGB_W32 = {
            {-0.000397,  0.000035,  0.001637}, // 388.125 nm
            { 0.000321, -0.000492,  0.005592}, // 399.375 nm
            { 0.004770, -0.003399,  0.022793}, // 410.625 nm
            { 0.011788, -0.011299,  0.085994}, // 421.875 nm
            { 0.019252, -0.022096,  0.183258}, // 433.125 nm
            { 0.024292, -0.025296,  0.219607}, // 444.375 nm
            { 0.008111, -0.016770,  0.221485}, // 455.625 nm
            {-0.012562, -0.000954,  0.183134}, // 466.875 nm
            {-0.027525,  0.019046,  0.112065}, // 478.125 nm
            {-0.046541,  0.043458,  0.057140}, // 489.375 nm
            {-0.066836,  0.073921,  0.025212}, // 500.625 nm
            {-0.084066,  0.112606,  0.004689}, // 511.875 nm
            {-0.091440,  0.150537, -0.009138}, // 523.125 nm
            {-0.073050,  0.165378, -0.016292}, // 534.375 nm
            {-0.032783,  0.161540, -0.018994}, // 545.625 nm
            { 0.023836,  0.144235, -0.019018}, // 556.875 nm
            { 0.089822,  0.116110, -0.017248}, // 568.125 nm
            { 0.154775,  0.081392, -0.014340}, // 579.375 nm
            { 0.205502,  0.044483, -0.010716}, // 590.625 nm
            { 0.230494,  0.012503, -0.007103}, // 601.875 nm
            { 0.219528, -0.007155, -0.004255}, // 613.125 nm
            { 0.177929, -0.013868, -0.002385}, // 624.375 nm
            { 0.124036, -0.012296, -0.001316}, // 635.625 nm
            { 0.074700, -0.007685, -0.000756}, // 646.875 nm
            { 0.038897, -0.003521, -0.000457}, // 658.125 nm
            { 0.017477, -0.001031, -0.000278}, // 669.375 nm
            { 0.006740,  0.000006, -0.000160}, // 680.625 nm
            { 0.002204,  0.000245, -0.000085}, // 691.875 nm
            { 0.000593,  0.000196, -0.000040}, // 703.125 nm
            { 0.000122,  0.000106, -0.000017}, // 714.375 nm
            { 0.000014,  0.000047, -0.000006}, // 725.625 nm
            {-0.000003,  0.000018, -0.000002}  // 736.875 nm
    };

    // Unit-luma ASTM E-490 AM0 solar RGB & Apollo-16/ROLO lunar RGB (matches AtmosphereManager).
    private static final float AM0_SOLAR_R = 1.08932f;
    private static final float AM0_SOLAR_G = 0.97913f;
    private static final float AM0_SOLAR_B = 0.94373f;
    private static final float ROLO_LUNAR_R = 1.20086f;
    private static final float ROLO_LUNAR_G = 0.96054f;
    private static final float ROLO_LUNAR_B = 0.79945f;

    private static final float MIN_SHADOW_ELEVATION = 0.14f;
    private static final float RT_MIN_SHADOW_ELEVATION = 0.015f;
    private static final float SUN_BASE_ANGULAR_RADIUS_DEG = 0.2665f;
    private static final float MOON_BASE_ANGULAR_RADIUS_DEG = 0.26f;

    // PLL state
    private long lastDayTime = Long.MIN_VALUE;
    private long lastDayTimeAdvanceNs = 0L;
    private boolean daylightAdvancing = false;
    private double smoothDayTime = 0.0;
    private boolean timeJumpedThisFrame = false;

    // Reusable celestial vectors (zero allocations per frame)
    private final Vector3f visualSunDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f visualMoonDir = new Vector3f(0.0f, -1.0f, 0.0f);
    private final Vector3f moonRight = new Vector3f(1.0f, 0.0f, 0.0f);
    private final Vector3f moonUp = new Vector3f(0.0f, 0.0f, 1.0f);
    private final Vector3f moonSunLightDir = new Vector3f(0.0f, 1.0f, 0.0f);

    private final Vector3f directSunColor = new Vector3f(1.0f, 1.0f, 1.0f);
    private final Vector3f directMoonColor = new Vector3f(1.0f, 1.0f, 1.0f);

    private final Vector3f shadowLightDir = new Vector3f(0.0f, 1.0f, 0.0f);
    private final Vector3f shadowLightColor = new Vector3f(1.0f, 1.0f, 1.0f);

    // Scratch vectors for tangent-basis math
    private final Vector3f scratchRight = new Vector3f();
    private final Vector3f scratchUp = new Vector3f();

    // Scalar state
    private float sunElevation = 1.0f;
    private float moonElevation = -1.0f;
    private int moonPhaseIndex = 0;
    private float moonPhaseAngleRad = 0.0f;
    private float moonPhaseFactor = 1.0f;
    private float directSunIntensity = 0.0f;
    private float directMoonIntensity = 0.0f;
    private float shadowLightIntensity = 0.0f;
    private boolean isMoonActive = false;
    private float sunAngularRadiusRad = computeSunAngularRadiusRad(1.8f);
    private float moonAngularRadiusRad = computeMoonAngularRadiusRad(1.8f);
    private float mieTurbidity = 1.0f;
    private float earthshineIntensity = 1.0f;
    private float rainLevel = 0.0f;
    private float thunderLevel = 0.0f;

    public void reset() {
        this.lastDayTime = Long.MIN_VALUE;
        this.lastDayTimeAdvanceNs = 0L;
        this.daylightAdvancing = false;
        this.smoothDayTime = 0.0;
        this.timeJumpedThisFrame = false;

        this.visualSunDir.set(0.0f, 1.0f, 0.0f);
        this.visualMoonDir.set(0.0f, -1.0f, 0.0f);
        this.moonRight.set(1.0f, 0.0f, 0.0f);
        this.moonUp.set(0.0f, 0.0f, 1.0f);
        this.moonSunLightDir.set(0.0f, 1.0f, 0.0f);

        this.directSunColor.set(1.0f, 1.0f, 1.0f);
        this.directMoonColor.set(1.0f, 1.0f, 1.0f);
        this.shadowLightDir.set(0.0f, 1.0f, 0.0f);
        this.shadowLightColor.set(1.0f, 1.0f, 1.0f);

        this.sunElevation = 1.0f;
        this.moonElevation = -1.0f;
        this.moonPhaseIndex = 0;
        this.moonPhaseAngleRad = 0.0f;
        this.moonPhaseFactor = 1.0f;
        this.directSunIntensity = 0.0f;
        this.directMoonIntensity = 0.0f;
        this.shadowLightIntensity = 0.0f;
        this.isMoonActive = false;
        this.sunAngularRadiusRad = computeSunAngularRadiusRad(1.8f);
        this.moonAngularRadiusRad = computeMoonAngularRadiusRad(1.8f);
        this.mieTurbidity = 1.0f;
        this.earthshineIntensity = 1.0f;
        this.rainLevel = 0.0f;
        this.thunderLevel = 0.0f;
    }

    /**
     * Disables celestial direct lighting for sky-less dimensions (Nether, End)
     * while keeping all directions finite and unit length.
     */
    public void setNoSky() {
        this.directSunColor.zero();
        this.directMoonColor.zero();
        this.shadowLightColor.zero();
        this.directSunIntensity = 0.0f;
        this.directMoonIntensity = 0.0f;
        this.shadowLightIntensity = 0.0f;
        this.earthshineIntensity = 0.0f;
        this.sunElevation = -1.0f;
        this.moonElevation = -1.0f;
        this.isMoonActive = false;
        this.visualSunDir.set(0.0f, -1.0f, 0.0f);
        this.visualMoonDir.set(0.0f, -1.0f, 0.0f);
        this.shadowLightDir.set(0.0f, 1.0f, 0.0f);
        this.daylightAdvancing = false;
    }

    /**
     * Single source of truth for atmospheric Mie turbidity shared by CPU ephemeris and GPU LUTs.
     */
    public static float computeMieTurbidity(float rain, float thunder, float weatherHumidity) {
        float r = clamp01(rain);
        float th = clamp01(thunder);
        float hum = Float.isFinite(weatherHumidity) ? Math.max(0.0f, weatherHumidity - 0.50f) * 0.85f : 0.0f;
        return Math.clamp(0.42f + hum + r * 1.35f + th * 0.85f, 0.35f, 5.5f);
    }

    public void update(
            ClientLevel level,
            double dtSec,
            boolean paused,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale,
            int moonPhaseOverride
    ) {
        update(level, dtSec, paused, rainLevel, thunderLevel, sunAngularScale, moonPhaseOverride, 0.5f);
    }

    public void update(
            ClientLevel level,
            double dtSec,
            boolean paused,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale,
            int moonPhaseOverride,
            float weatherHumidity
    ) {
        if (level == null) {
            return;
        }
        long dayTime = (HybridConfig.TEST_DAY_TIME >= 0L)
                ? HybridConfig.TEST_DAY_TIME
                : level.getDayTime();
        long nowNs = System.nanoTime();
        double safeDt = Double.isFinite(dtSec) ? Math.clamp(dtSec, 0.0, 0.5) : 0.0;

        if (this.lastDayTime == Long.MIN_VALUE) {
            this.lastDayTime = dayTime;
            this.lastDayTimeAdvanceNs = nowNs;
            this.daylightAdvancing = false;
            this.smoothDayTime = (double) dayTime;
        } else if (paused) {
            this.lastDayTimeAdvanceNs = nowNs;
            if (dayTime != this.lastDayTime) {
                long delta = dayTime - this.lastDayTime;
                if (Math.abs(delta) > 200L) {
                    this.timeJumpedThisFrame = true;
                }
                this.lastDayTime = dayTime;
                this.smoothDayTime = (double) dayTime;
            }
        } else {
            long delta = dayTime - this.lastDayTime;
            if (delta > 0L && delta <= 2L) {
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = true;
            } else if (delta != 0L) {
                if (Math.abs(delta) > 200L) {
                    this.timeJumpedThisFrame = true;
                }
                this.lastDayTime = dayTime;
                this.lastDayTimeAdvanceNs = nowNs;
                this.daylightAdvancing = false;
                this.smoothDayTime = (double) dayTime;
            } else if ((nowNs - this.lastDayTimeAdvanceNs) > TICK_IDLE_THRESHOLD_NS) {
                this.daylightAdvancing = false;
            }

            if (this.daylightAdvancing && safeDt > 0.0) {
                this.smoothDayTime += safeDt * 20.0;
                double drift = ((double) dayTime + 0.5) - this.smoothDayTime;
                if (Math.abs(drift) > 160.0) {
                    this.timeJumpedThisFrame = true;
                    this.smoothDayTime = (double) dayTime;
                } else {
                    double nudgeAlpha = 1.0 - Math.exp(-1.5 * safeDt);
                    this.smoothDayTime += drift * nudgeAlpha;
                }
            }
        }

        // MC 1.21.11 removed Level.getMoonPhase(); MoonPhase.PHASE_LENGTH == 24000 (0=Full .. 4=New .. 7=Waxing Gibbous).
        int rawPhase = (moonPhaseOverride >= 0)
                ? (moonPhaseOverride & 7)
                : (int) (Math.floorDiv(dayTime, TICKS_PER_DAY_LONG) & 7L);

        updateMath(this.smoothDayTime, rawPhase, rainLevel, thunderLevel, sunAngularScale, weatherHumidity);
    }

    /**
     * Pure celestial math update (no {@link ClientLevel} required, suitable for unit tests).
     */
    public void updateMath(
            double smoothDayTime,
            int moonPhaseIndex,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale
    ) {
        updateMath(smoothDayTime, moonPhaseIndex, rainLevel, thunderLevel, sunAngularScale, 0.5f);
    }

    /**
     * Pure celestial math update with explicit weather humidity (no {@link ClientLevel} required).
     */
    public void updateMath(
            double smoothDayTime,
            int moonPhaseIndex,
            float rainLevel,
            float thunderLevel,
            float sunAngularScale,
            float weatherHumidity
    ) {
        double safeDayTime = Double.isFinite(smoothDayTime) ? smoothDayTime : 0.0;
        this.smoothDayTime = safeDayTime;
        this.rainLevel = clamp01(rainLevel);
        this.thunderLevel = clamp01(thunderLevel);

        // Unclamped Sun direction (0=sunrise/+X, 6000=noon/+Y, 12000=sunset/-X, 18000=midnight/-Y).
        double dayFraction = Mth.frac(safeDayTime / TICKS_PER_DAY - 0.25);
        double sunAngle = dayFraction * TWO_PI;
        this.visualSunDir.set((float) (-Math.sin(sunAngle)), (float) Math.cos(sunAngle), 0.22f).normalize();
        this.sunElevation = this.visualSunDir.y;

        // Continuous lunar phase cycle: 0=Full, 2=Third Quarter, 4=New, 6=First Quarter.
        int phaseIdx = moonPhaseIndex & 7;
        this.moonPhaseIndex = phaseIdx;
        double cycleFrac = ((double) phaseIdx + Mth.frac(safeDayTime / TICKS_PER_DAY)) / 8.0;
        double phi = cycleFrac * TWO_PI;
        double alpha = (phi <= Math.PI) ? phi : (TWO_PI - phi);
        this.moonPhaseAngleRad = (float) alpha;

        float cosAlpha = (float) Math.cos(alpha);
        float sinAlpha = (float) Math.sin(alpha);
        float phaseCurve = 0.5f * (1.0f + cosAlpha)
                * (0.62f + 0.38f * (float) Math.exp(-3.2 * alpha / Math.PI));
        this.moonPhaseFactor = clamp01(phaseCurve);

        // Smooth Moon direction: antipodal -visualSunDir with continuous tangent-space orbital offset.
        // ref = (0, 0, 1) is never parallel to -visualSunDir (|antiSun.z| <= 0.22), avoiding pole flips.
        float ax = -this.visualSunDir.x;
        float ay = -this.visualSunDir.y;
        float az = -this.visualSunDir.z;
        this.scratchRight.set(-ay, ax, 0.0f);
        if (this.scratchRight.lengthSquared() < 1e-8f) {
            this.scratchRight.set(1.0f, 0.0f, 0.0f);
        } else {
            this.scratchRight.normalize();
        }
        this.scratchUp.set(
                ay * this.scratchRight.z - az * this.scratchRight.y,
                az * this.scratchRight.x - ax * this.scratchRight.z,
                ax * this.scratchRight.y - ay * this.scratchRight.x
        ).normalize();
        float azimOff = 0.03f * (float) Math.sin(phi);
        float inclOff = 0.06f * (float) Math.cos(phi);
        this.visualMoonDir.set(
                ax + this.scratchRight.x * azimOff + this.scratchUp.x * inclOff,
                ay + this.scratchRight.y * azimOff + this.scratchUp.y * inclOff,
                az + this.scratchRight.z * azimOff + this.scratchUp.z * inclOff
        ).normalize();
        this.moonElevation = this.visualMoonDir.y;

        // Orthonormal basis around visualMoonDir for sphere shading and billboard orientation.
        float mx = this.visualMoonDir.x;
        float my = this.visualMoonDir.y;
        float mz = this.visualMoonDir.z;
        float refX = 0.0f;
        float refY = Math.abs(my) < 0.92f ? 1.0f : 0.0f;
        float refZ = Math.abs(my) < 0.92f ? 0.0f : 1.0f;
        this.moonRight.set(refY * mz - refZ * my, refZ * mx - refX * mz, refX * my - refY * mx).normalize();
        this.moonUp.set(
                my * this.moonRight.z - mz * this.moonRight.y,
                mz * this.moonRight.x - mx * this.moonRight.z,
                mx * this.moonRight.y - my * this.moonRight.x
        ).normalize();

        // World-space direction from Moon center toward Sun matching the lunar phase terminator.
        float sinSign = (phi <= Math.PI) ? -1.0f : 1.0f;
        float sinTerm = sinAlpha * sinSign;
        this.moonSunLightDir.set(
                this.moonRight.x * sinTerm - mx * cosAlpha,
                this.moonRight.y * sinTerm - my * cosAlpha,
                this.moonRight.z * sinTerm - mz * cosAlpha
        ).normalize();

        // Weather turbidity and fallback cloud attenuation (BSM handles cloud occlusion when enabled)
        this.mieTurbidity = computeMieTurbidity(this.rainLevel, this.thunderLevel, weatherHumidity);
        float weatherAttenT = clamp01(this.rainLevel * 0.5f + this.thunderLevel * 0.5f);
        float fallbackWeatherAtten = HybridConfig.CLOUD_SHADOWS_ENABLED
                ? 1.0f
                : Mth.lerp(weatherAttenT, 1.0f, 0.45f);

        // Spectral colors & intensities via 32-lambda Beer-Lambert transmittance (locked to SUN/MOON_RADIANCE_SCALE / pi)
        evalApproxTransmittance(Math.max(this.sunElevation, 0.005f), this.mieTurbidity, this.rainLevel, this.directSunColor);
        this.directSunColor.mul(AM0_SOLAR_R, AM0_SOLAR_G, AM0_SOLAR_B);
        this.directSunIntensity = (AtmosphereManager.SUN_RADIANCE_SCALE / (float) Math.PI)
                * smoothstep(-0.02f, 0.08f, this.sunElevation) * fallbackWeatherAtten;

        evalApproxTransmittance(Math.max(this.moonElevation, 0.005f), this.mieTurbidity, this.rainLevel, this.directMoonColor);
        this.directMoonColor.mul(ROLO_LUNAR_R, ROLO_LUNAR_G, ROLO_LUNAR_B);
        this.isMoonActive = this.sunElevation < -0.025f;
        float nightMoonRamp = 1.0f - smoothstep(-0.14f, -0.025f, this.sunElevation);
        this.directMoonIntensity = (AtmosphereManager.MOON_RADIANCE_SCALE / (float) Math.PI)
                * (0.04f + 0.96f * this.moonPhaseFactor)
                * smoothstep(0.0f, 0.10f, this.moonElevation) * nightMoonRamp * fallbackWeatherAtten;

        // Active shadow-casting light: clamp to 0.14 strictly for raster Near CSM stability,
        // bypassing the clamp when hardware RT Cone-Sun is active so sunrise/sunset shadows stay physically grounded.
        if (!this.isMoonActive) {
            this.shadowLightDir.set(this.visualSunDir);
            this.shadowLightColor.set(this.directSunColor);
            this.shadowLightIntensity = this.directSunIntensity;
        } else {
            this.shadowLightDir.set(this.visualMoonDir);
            this.shadowLightColor.set(this.directMoonColor);
            this.shadowLightIntensity = this.directMoonIntensity;
        }
        float minElev = HybridConfig.isRtConeSunActive() ? RT_MIN_SHADOW_ELEVATION : MIN_SHADOW_ELEVATION;
        if (this.shadowLightDir.y < minElev) {
            float horizLen = (float) Math.hypot(this.shadowLightDir.x, this.shadowLightDir.z);
            float targetHoriz = (float) Math.sqrt(1.0f - minElev * minElev);
            if (horizLen > 1e-6f) {
                float scale = targetHoriz / horizLen;
                this.shadowLightDir.x *= scale;
                this.shadowLightDir.z *= scale;
                this.shadowLightDir.y = minElev;
            } else {
                this.shadowLightDir.set(targetHoriz, minElev, 0.0f);
            }
        }

        // Angular radii (ART-21: physical 0.2666 deg Sun / 0.2590 deg Moon by default;
        // opt-in legacy enlarged Minecraft discs when HybridConfig.PHYSICAL_CELESTIAL_SCALE == false)
        this.sunAngularRadiusRad = computeSunAngularRadiusRad(sunAngularScale);
        this.moonAngularRadiusRad = computeMoonAngularRadiusRad(sunAngularScale);
        this.earthshineIntensity = 1.0f;
    }

    private static float computeSunAngularRadiusRad(float sunAngularScale) {
        if (HybridConfig.PHYSICAL_CELESTIAL_SCALE) {
            return (float) Math.toRadians(HybridConfig.PHYSICAL_SUN_ANGULAR_RADIUS_DEG);
        }
        float safeScale = Float.isFinite(sunAngularScale) ? Math.clamp(sunAngularScale, 1.0f, 3.0f) : 1.8f;
        return (float) (Math.toRadians(SUN_BASE_ANGULAR_RADIUS_DEG) * safeScale * 1.95f);
    }

    private static float computeMoonAngularRadiusRad(float sunAngularScale) {
        if (HybridConfig.PHYSICAL_CELESTIAL_SCALE) {
            return (float) Math.toRadians(HybridConfig.PHYSICAL_MOON_ANGULAR_RADIUS_DEG);
        }
        float safeScale = Float.isFinite(sunAngularScale) ? Math.clamp(sunAngularScale, 1.0f, 3.0f) : 1.8f;
        return (float) (Math.toRadians(MOON_BASE_ANGULAR_RADIUS_DEG) * Math.max(2.6f, safeScale * 2.5f));
    }

    /**
     * Exact 32-lambda spectral sea-level transmittance integral matching {@code atmo_transmittance.comp}
     * (dry Mie Ångström exponent). Mutates {@code out} in-place with values in {@code [0, 1]}.
     */
    public static void evalApproxTransmittance(float elev, float turbidity, Vector3f out) {
        evalApproxTransmittance(elev, turbidity, 0.0f, out);
    }

    /**
     * Exact 32-lambda spectral Beer-Lambert transmittance integral matching {@code atmo_transmittance.comp}
     * (24-step quadratic midpoint march, 300 DU Chappuis ozone tent, hygroscopic Ångström Mie exponent).
     * Mutates {@code out} in-place with values in {@code [0, 1]}.
     */
    public static void evalApproxTransmittance(float elev, float turbidity, float wetness, Vector3f out) {
        double mu = Float.isFinite(elev) ? Math.clamp((double) elev, 0.002, 1.0) : 0.002;
        double safeTurb = Float.isFinite(turbidity) ? Math.max((double) turbidity, 0.1) : 1.0;
        double wet = Float.isFinite(wetness) ? Math.clamp((double) wetness, 0.0, 1.0) : 0.0;
        double alpha = 1.15 * (1.0 - wet) + 0.15 * wet;

        double r = OBSERVER_RADIUS_KM;
        double b = r * mu;
        double c = r * r - PLANET_TOP_RADIUS_KM * PLANET_TOP_RADIUS_KM;
        double disc = Math.max(0.0, b * b - c);
        double tMax = -b + Math.sqrt(disc);
        double invSteps = 1.0 / (double) TRANSMITTANCE_STEPS;

        double colR = 0.0;
        double colM = 0.0;
        double colO = 0.0;

        for (int i = 0; i < TRANSMITTANCE_STEPS; i++) {
            double u0 = (double) i * invSteps;
            double u1 = (double) (i + 1) * invSteps;
            double s0 = u0 * u0 * tMax;
            double s1 = u1 * u1 * tMax;
            double dt = s1 - s0;
            double t = 0.5 * (s0 + s1);
            double sampleR = Math.sqrt(r * r + t * t + 2.0 * r * t * mu);
            double alt = Math.max(0.0, sampleR - PLANET_BOTTOM_RADIUS_KM);
            colR += Math.exp(-alt / RAYLEIGH_SCALE_HEIGHT_KM) * dt;
            colM += Math.exp(-alt / MIE_SCALE_HEIGHT_KM) * dt;
            colO += Math.max(0.0, 1.0 - Math.abs(alt - OZONE_CENTER_KM) / OZONE_HALF_WIDTH_KM) * dt;
        }

        double tr = 0.0;
        double tg = 0.0;
        double tb = 0.0;

        for (int idx = 0; idx < 32; idx++) {
            double w = 388.125 + 11.25 * (double) idx;
            double ratio = 550.0 / w;
            double rayI = 0.011487 * Math.pow(ratio, 4.10);
            double mieI = 4.40e-3 * safeTurb * Math.pow(ratio, alpha);
            double tau = rayI * colR + mieI * colM + O3_32[idx] * colO;
            double tI = Math.exp(-tau);
            double[] rgbW = RGB_W32[idx];
            tr += rgbW[0] * tI;
            tg += rgbW[1] * tI;
            tb += rgbW[2] * tI;
        }

        out.set(
                Double.isFinite(tr) ? (float) Math.clamp(tr, 0.0, 1.0) : 0.0f,
                Double.isFinite(tg) ? (float) Math.clamp(tg, 0.0, 1.0) : 0.0f,
                Double.isFinite(tb) ? (float) Math.clamp(tb, 0.0, 1.0) : 0.0f
        );
    }

    private static float clamp01(float v) {
        return Float.isFinite(v) ? Mth.clamp(v, 0.0f, 1.0f) : 0.0f;
    }

    private static float smoothstep(float edge0, float edge1, float x) {
        float t = Mth.clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    public Vector3f getVisualSunDir() {
        return this.visualSunDir;
    }

    public float getSunElevation() {
        return this.sunElevation;
    }

    public Vector3f getVisualMoonDir() {
        return this.visualMoonDir;
    }

    public float getMoonElevation() {
        return this.moonElevation;
    }

    public Vector3f getMoonRight() {
        return this.moonRight;
    }

    public Vector3f getMoonUp() {
        return this.moonUp;
    }

    public Vector3f getMoonSunLightDir() {
        return this.moonSunLightDir;
    }

    public int getMoonPhaseIndex() {
        return this.moonPhaseIndex;
    }

    public float getMoonPhaseAngleRad() {
        return this.moonPhaseAngleRad;
    }

    public float getMoonPhaseFactor() {
        return this.moonPhaseFactor;
    }

    public Vector3f getShadowLightDir() {
        return this.shadowLightDir;
    }

    public Vector3f getShadowLightColor() {
        return this.shadowLightColor;
    }

    public float getShadowLightIntensity() {
        return this.shadowLightIntensity;
    }

    public Vector3f getDirectSunColor() {
        return this.directSunColor;
    }

    public float getDirectSunIntensity() {
        return this.directSunIntensity;
    }

    public Vector3f getDirectMoonColor() {
        return this.directMoonColor;
    }

    public float getDirectMoonIntensity() {
        return this.directMoonIntensity;
    }

    public boolean isMoonActive() {
        return this.isMoonActive;
    }

    public float getSunAngularRadiusRad() {
        return this.sunAngularRadiusRad;
    }

    public float getMoonAngularRadiusRad() {
        return this.moonAngularRadiusRad;
    }

    public float getMieTurbidity() {
        return this.mieTurbidity;
    }

    public float getEarthshineIntensity() {
        return this.earthshineIntensity;
    }

    public double getSmoothDayTime() {
        return this.smoothDayTime;
    }

    public boolean isDaylightAdvancing() {
        return this.daylightAdvancing;
    }

    /**
     * Returns {@code true} once if an abrupt {@code dayTime} discontinuity (e.g. {@code /time set})
     * occurred since the last consumption, then clears the flag.
     */
    public boolean consumeTimeJump() {
        boolean jumped = this.timeJumpedThisFrame;
        this.timeJumpedThisFrame = false;
        return jumped;
    }

    public float getRainLevel() {
        return this.rainLevel;
    }

    public float getThunderLevel() {
        return this.thunderLevel;
    }
}
