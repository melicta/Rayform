package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import org.joml.Vector3f;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CelestialStateTest {

    private static void assertFinite(Vector3f v, String label) {
        assertTrue(Float.isFinite(v.x) && Float.isFinite(v.y) && Float.isFinite(v.z),
                label + " must be finite, got " + v);
    }

    private static void assertUnit(Vector3f v, String label) {
        assertFinite(v, label);
        assertEquals(1.0f, v.length(), 1e-4f, label + " must be unit length, got " + v.length());
    }

    @Test
    void sunElevationCrossesZeroSmoothlyAtSunriseAndSunset() {
        CelestialState state = new CelestialState();

        // Sunrise: dayTime = 0 -> rawY = 0, rawX = +1
        state.updateMath(0.0, 0, 0.0f, 0.0f, 1.8f);
        assertEquals(0.0f, state.getSunElevation(), 1e-4f);
        assertEquals(0.0f, state.getVisualSunDir().y, 1e-4f);
        assertTrue(state.getVisualSunDir().x > 0.9f);
        assertUnit(state.getVisualSunDir(), "visualSunDir@0");

        // Just before and after sunrise cross zero smoothly
        state.updateMath(23900.0, 0, 0.0f, 0.0f, 1.8f);
        float beforeSunrise = state.getSunElevation();
        state.updateMath(100.0, 0, 0.0f, 0.0f, 1.8f);
        float afterSunrise = state.getSunElevation();
        assertTrue(beforeSunrise < 0.0f && afterSunrise > 0.0f,
                "Sun must cross 0 upward at sunrise: before=" + beforeSunrise + " after=" + afterSunrise);

        // Noon: dayTime = 6000 -> highest positive elevation
        state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
        assertTrue(state.getSunElevation() > 0.95f);
        assertFalse(state.isMoonActive());

        // Sunset: dayTime = 12000 -> rawY = 0, rawX = -1
        state.updateMath(12000.0, 0, 0.0f, 0.0f, 1.8f);
        assertEquals(0.0f, state.getSunElevation(), 1e-4f);
        assertTrue(state.getVisualSunDir().x < -0.9f);

        state.updateMath(11900.0, 0, 0.0f, 0.0f, 1.8f);
        float beforeSunset = state.getSunElevation();
        state.updateMath(12100.0, 0, 0.0f, 0.0f, 1.8f);
        float afterSunset = state.getSunElevation();
        assertTrue(beforeSunset > 0.0f && afterSunset < 0.0f,
                "Sun must cross 0 downward at sunset: before=" + beforeSunset + " after=" + afterSunset);

        // Midnight: dayTime = 18000 -> lowest negative elevation
        state.updateMath(18000.0, 0, 0.0f, 0.0f, 1.8f);
        assertTrue(state.getSunElevation() < -0.95f);
        assertTrue(state.isMoonActive());
    }

    @Test
    void shadowLightDirectionAlwaysStaysAboveMinElevation() {
        CelestialState state = new CelestialState();
        for (int t = 0; t < 24000; t += 250) {
            state.updateMath(t, (t / 3000) & 7, 0.0f, 0.0f, 1.8f);
            assertUnit(state.getShadowLightDir(), "shadowLightDir@" + t);
            assertTrue(state.getShadowLightDir().y >= 0.14f - 1e-5f,
                    "shadowLightDir.y fell below 0.14 at dayTime=" + t + ": " + state.getShadowLightDir().y);
        }
    }

    @Test
    void moonPhasesMatchExpectedIlluminationAndTerminatorDirections() {
        CelestialState state = new CelestialState();
        Vector3f toCam = new Vector3f();
        Vector3f q2Dir = new Vector3f();
        Vector3f q6Dir = new Vector3f();
        Vector3f q2Right = new Vector3f();
        Vector3f q6Right = new Vector3f();

        for (int phase = 0; phase < 8; phase++) {
            state.updateMath(0.0, phase, 0.0f, 0.0f, 1.8f);
            toCam.set(state.getVisualMoonDir()).negate();
            float sunDotToCam = state.getMoonSunLightDir().dot(toCam);

            assertUnit(state.getVisualMoonDir(), "visualMoonDir phase=" + phase);
            assertUnit(state.getMoonSunLightDir(), "moonSunLightDir phase=" + phase);
            assertTrue(state.getMoonPhaseFactor() >= 0.0f && state.getMoonPhaseFactor() <= 1.0f);

            if (phase == 0) {
                assertEquals(1.0f, state.getMoonPhaseFactor(), 1e-4f, "Full moon phaseFactor");
                assertEquals(1.0f, sunDotToCam, 1e-4f, "Full moon lit from camera side");
            } else if (phase == 4) {
                assertEquals(0.0f, state.getMoonPhaseFactor(), 1e-4f, "New moon phaseFactor");
                assertEquals(-1.0f, sunDotToCam, 1e-4f, "New moon lit from behind");
            } else if (phase == 2) {
                assertEquals(0.0f, sunDotToCam, 1e-4f, "Third quarter perpendicular to view");
                q2Dir.set(state.getMoonSunLightDir());
                q2Right.set(state.getMoonRight());
                assertEquals(-1.0f, q2Dir.dot(q2Right), 1e-4f, "Third quarter lit from -moonRight");
            } else if (phase == 6) {
                assertEquals(0.0f, sunDotToCam, 1e-4f, "First quarter perpendicular to view");
                q6Dir.set(state.getMoonSunLightDir());
                q6Right.set(state.getMoonRight());
                assertEquals(1.0f, q6Dir.dot(q6Right), 1e-4f, "First quarter lit from +moonRight");
            }
        }
    }

    @Test
    void moonBasisIsOrthonormalAcrossAllTimesAndPhases() {
        CelestialState state = new CelestialState();
        Vector3f toCam = new Vector3f();

        for (int phase = 0; phase < 8; phase++) {
            for (int t = 0; t < 24000; t += 500) {
                state.updateMath(t, phase, 0.0f, 0.0f, 1.8f);
                Vector3f r = state.getMoonRight();
                Vector3f u = state.getMoonUp();
                toCam.set(state.getVisualMoonDir()).negate();

                assertUnit(r, "moonRight");
                assertUnit(u, "moonUp");
                assertUnit(toCam, "-visualMoonDir");

                assertEquals(0.0f, r.dot(u), 1e-4f, "moonRight . moonUp");
                assertEquals(0.0f, r.dot(toCam), 1e-4f, "moonRight . (-visualMoonDir)");
                assertEquals(0.0f, u.dot(toCam), 1e-4f, "moonUp . (-visualMoonDir)");
            }
        }
    }

    @Test
    void analyticTransmittanceIsFiniteAndReddensAtHorizon() {
        Vector3f noon = new Vector3f();
        Vector3f horizon = new Vector3f();
        Vector3f stormyNoon = new Vector3f();

        CelestialState.evalApproxTransmittance(0.95f, 1.0f, noon);
        CelestialState.evalApproxTransmittance(0.02f, 1.0f, horizon);
        CelestialState.evalApproxTransmittance(0.95f, 3.2f, stormyNoon);

        assertFinite(noon, "noon");
        assertFinite(horizon, "horizon");
        assertFinite(stormyNoon, "stormyNoon");

        assertTrue(noon.x > 0.0f && noon.x <= 1.0f);
        assertTrue(noon.y > 0.0f && noon.y <= 1.0f);
        assertTrue(noon.z > 0.0f && noon.z <= 1.0f);
        assertTrue(noon.z > 0.6f, "Noon blue transmission should remain high, got " + noon.z);

        assertTrue(horizon.x > 0.0f && horizon.x <= 1.0f);
        assertTrue(horizon.y > 0.0f && horizon.y <= 1.0f);
        // 32-lambda CIE Rec.709 projection at 1.1 deg horizon clips slightly negative blue to 0.0, matching atmo_transmittance.comp.
        assertTrue(horizon.z >= 0.0f && horizon.z <= 1.0f);
        assertTrue(horizon.x > horizon.y && horizon.y > horizon.z,
                "Horizon transmittance must redden (r > g > b), got " + horizon);

        assertTrue(stormyNoon.x < noon.x && stormyNoon.y < noon.y && stormyNoon.z < noon.z,
                "Higher turbidity must reduce transmittance");
    }

    @Test
    void noNaNOrInfAcrossAllTimesPhasesAndWeather() {
        CelestialState state = new CelestialState();
        float[] weather = {0.0f, 0.5f, 1.0f};
        float[] scales = {1.0f, 1.8f, 3.0f, Float.NaN};

        for (float rain : weather) {
            for (float thunder : weather) {
                for (float scale : scales) {
                    for (int phase = 0; phase < 8; phase++) {
                        for (int t = 0; t < 24000; t += 1000) {
                            state.updateMath(t, phase, rain, thunder, scale);

                            assertUnit(state.getVisualSunDir(), "visualSunDir");
                            assertUnit(state.getVisualMoonDir(), "visualMoonDir");
                            assertUnit(state.getMoonRight(), "moonRight");
                            assertUnit(state.getMoonUp(), "moonUp");
                            assertUnit(state.getMoonSunLightDir(), "moonSunLightDir");
                            assertUnit(state.getShadowLightDir(), "shadowLightDir");

                            assertFinite(state.getDirectSunColor(), "directSunColor");
                            assertFinite(state.getDirectMoonColor(), "directMoonColor");
                            assertFinite(state.getShadowLightColor(), "shadowLightColor");

                            assertTrue(Float.isFinite(state.getSunElevation()));
                            assertTrue(Float.isFinite(state.getMoonElevation()));
                            assertTrue(Float.isFinite(state.getMoonPhaseAngleRad()));
                            assertTrue(Float.isFinite(state.getMoonPhaseFactor()));
                            assertTrue(Float.isFinite(state.getDirectSunIntensity()));
                            assertTrue(Float.isFinite(state.getDirectMoonIntensity()));
                            assertTrue(Float.isFinite(state.getShadowLightIntensity()));
                            assertTrue(Float.isFinite(state.getSunAngularRadiusRad()));
                            assertTrue(Float.isFinite(state.getMoonAngularRadiusRad()));
                            assertTrue(Float.isFinite(state.getMieTurbidity()));
                            assertTrue(Float.isFinite(state.getEarthshineIntensity()));
                        }
                    }
                }
            }
        }
    }

    @Test
    void setNoSkyZerosLightingAndKeepsValidDirections() {
        CelestialState state = new CelestialState();
        state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
        state.setNoSky();

        assertEquals(-1.0f, state.getSunElevation());
        assertEquals(-1.0f, state.getMoonElevation());
        assertFalse(state.isMoonActive());
        assertEquals(0.0f, state.getDirectSunIntensity());
        assertEquals(0.0f, state.getDirectMoonIntensity());
        assertEquals(0.0f, state.getShadowLightIntensity());
        assertEquals(0.0f, state.getEarthshineIntensity());
        assertEquals(0.0f, state.getDirectSunColor().length());
        assertEquals(0.0f, state.getDirectMoonColor().length());
        assertEquals(0.0f, state.getShadowLightColor().length());
        assertUnit(state.getShadowLightDir(), "shadowLightDir@noSky");
    }

    @Test
    void computeMieTurbidityIsMonotonicAndClamped() {
        float clearDry = CelestialState.computeMieTurbidity(0.0f, 0.0f, 0.5f);
        float clearHumid = CelestialState.computeMieTurbidity(0.0f, 0.0f, 0.9f);
        float rainOnly = CelestialState.computeMieTurbidity(1.0f, 0.0f, 0.5f);
        float stormHumid = CelestialState.computeMieTurbidity(1.0f, 1.0f, 1.0f);
        float nanHum = CelestialState.computeMieTurbidity(0.0f, 0.0f, Float.NaN);
        float hugeHum = CelestialState.computeMieTurbidity(1.0f, 1.0f, 100.0f);
        float negInputs = CelestialState.computeMieTurbidity(-1.0f, -1.0f, -10.0f);

        assertEquals(0.42f, clearDry, 1e-5f);
        assertEquals(0.42f, nanHum, 1e-5f);
        assertEquals(0.42f, negInputs, 1e-5f);
        assertTrue(clearHumid > clearDry, "Higher humidity must raise turbidity");
        assertTrue(rainOnly > clearDry, "Rain must raise turbidity");
        assertTrue(stormHumid > rainOnly, "Storm + humidity must raise turbidity above rain alone");
        assertEquals(5.5f, hugeHum, 1e-5f, "Turbidity must clamp at 5.5");
        assertTrue(clearDry >= 0.35f && stormHumid <= 5.5f);
    }

    @Test
    void radiometricLockMatchesAtmosphereScaleOverPi() {
        CelestialState state = new CelestialState();
        float expectedSun = AtmosphereManager.SUN_RADIANCE_SCALE / (float) Math.PI;
        float expectedMoon = AtmosphereManager.MOON_RADIANCE_SCALE / (float) Math.PI;

        // Noon clear sky -> full SUN_RADIANCE_SCALE / pi
        state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f, 0.5f);
        assertEquals(expectedSun, state.getDirectSunIntensity(), 1e-4f, "Noon sun intensity must lock to E0/pi");
        assertEquals(expectedSun, state.getShadowLightIntensity(), 1e-4f);
        assertEquals(0.0f, state.getDirectMoonIntensity(), 1e-6f);

        // Midnight clear sky, full moon (phase 0, dayTime = 18000 -> cycleFrac = 0.75/8, slight phase drop from 0)
        // Use dayTime = 18000 with phase 0 and verify exact ratio against (0.04 + 0.96 * moonPhaseFactor)
        state.updateMath(18000.0, 0, 0.0f, 0.0f, 1.8f, 0.5f);
        float expectedPhaseMoon = expectedMoon * (0.04f + 0.96f * state.getMoonPhaseFactor());
        assertTrue(state.isMoonActive());
        assertEquals(0.0f, state.getDirectSunIntensity(), 1e-6f);
        assertEquals(expectedPhaseMoon, state.getDirectMoonIntensity(), 1e-4f,
                "Midnight moon intensity must lock to (E0_moon/pi) * (0.04 + 0.96 * phase)");
        assertEquals(expectedPhaseMoon, state.getShadowLightIntensity(), 1e-4f);
    }

    @Test
    void zeroTwilightShadowSnapAtMoonHandoff() {
        CelestialState state = new CelestialState();
        // Scan finely across sunset where sunElevation crosses -0.025f
        boolean sawSunSide = false;
        boolean sawMoonSide = false;
        for (double t = 12000.0; t <= 12300.0; t += 1.0) {
            state.updateMath(t, 0, 0.0f, 0.0f, 1.8f, 0.5f);
            float elev = state.getSunElevation();
            if (Math.abs(elev - (-0.025f)) < 0.002f) {
                assertEquals(0.0f, state.getDirectSunIntensity(), 1e-6f,
                        "Sun intensity must be 0 at handoff elev=" + elev);
                assertTrue(state.getDirectMoonIntensity() < 1e-4f,
                        "Moon intensity must ramp smoothly from 0 at handoff elev=" + elev + ", got " + state.getDirectMoonIntensity());
                assertTrue(state.getShadowLightIntensity() < 1e-4f,
                        "Shadow light intensity must have zero snap at handoff elev=" + elev);
                if (!state.isMoonActive()) {
                    sawSunSide = true;
                } else {
                    sawMoonSide = true;
                }
            }
        }
        assertTrue(sawSunSide && sawMoonSide, "Test sweep must bracket sunElevation == -0.025f");
    }

    @Test
    void wetAngstromTransmittanceIsMoreSpectrallyNeutralThanDry() {
        Vector3f dry = new Vector3f();
        Vector3f wet = new Vector3f();

        // Equal elevated turbidity at moderate elevation: wet alpha=0.15 attenuates R/G/B more evenly
        // than dry alpha=1.15 (which attenuates blue much harder than red).
        CelestialState.evalApproxTransmittance(0.25f, 2.5f, 0.0f, dry);
        CelestialState.evalApproxTransmittance(0.25f, 2.5f, 1.0f, wet);

        assertFinite(dry, "dry");
        assertFinite(wet, "wet");
        assertTrue(dry.x > 0.0f && dry.z > 0.0f && wet.x > 0.0f && wet.z > 0.0f);

        float dryRedToBlue = dry.x / dry.z;
        float wetRedToBlue = wet.x / wet.z;
        assertTrue(wetRedToBlue < dryRedToBlue,
                "Wet Angstrom exponent (alpha=0.15) must be more spectrally neutral than dry (alpha=1.15): dry R/B="
                        + dryRedToBlue + " wet R/B=" + wetRedToBlue);
    }

    @Test
    void physicalCelestialScaleTogglesPhysicalVsLegacyDiscRadii() {
        CelestialState state = new CelestialState();
        boolean prev = HybridConfig.PHYSICAL_CELESTIAL_SCALE;
        try {
            HybridConfig.PHYSICAL_CELESTIAL_SCALE = true;
            state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
            float physSun = state.getSunAngularRadiusRad();
            float physMoon = state.getMoonAngularRadiusRad();
            assertEquals((float) Math.toRadians(0.2666), physSun, 1e-5f,
                    "Physical Sun angular radius should be ~0.2666 deg");
            assertEquals((float) Math.toRadians(0.2590), physMoon, 1e-5f,
                    "Physical Moon angular radius should be ~0.2590 deg");
            float eclipseRatio = physMoon / physSun;
            assertTrue(eclipseRatio > 0.95f && eclipseRatio < 1.03f,
                    "Physical Moon/Sun angular ratio must stay within ~3% eclipse match, got " + eclipseRatio);

            HybridConfig.PHYSICAL_CELESTIAL_SCALE = false;
            state.updateMath(6000.0, 0, 0.0f, 0.0f, 1.8f);
            float legacySun = state.getSunAngularRadiusRad();
            float legacyMoon = state.getMoonAngularRadiusRad();
            assertEquals((float) (Math.toRadians(0.2665) * 1.8 * 1.95), legacySun, 1e-5f,
                    "Legacy Sun angular radius should preserve enlarged disc at scale=1.8");
            assertEquals((float) (Math.toRadians(0.26) * 4.5), legacyMoon, 1e-5f,
                    "Legacy Moon angular radius should preserve enlarged disc at scale=1.8");
            assertTrue(legacySun > physSun * 3.0f && legacyMoon > physMoon * 4.0f);
        } finally {
            HybridConfig.PHYSICAL_CELESTIAL_SCALE = prev;
        }
    }
}
