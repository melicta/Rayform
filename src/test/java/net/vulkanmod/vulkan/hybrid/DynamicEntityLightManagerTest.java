package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DynamicEntityLightManagerTest {

    @Test
    void bufferByteSizesMatchStd430Contracts() {
        assertEquals(32, DynamicEntityLightManager.MAX_DYNAMIC_LIGHTS);
        assertEquals(48, DynamicEntityLightManager.LIGHT_STRIDE_BYTES);
        assertEquals(1552, DynamicEntityLightManager.LIGHTS_BUFFER_BYTES);

        assertEquals(32, DynamicEntityLightManager.MAX_CAPSULES);
        assertEquals(32, DynamicEntityLightManager.CAPSULE_STRIDE_BYTES);
        assertEquals(1040, DynamicEntityLightManager.CAPSULES_BUFFER_BYTES);
    }

    @Test
    void smoothWindowedAttenuationIsMonotonicAndZeroAtRadius() {
        float radius = 14.0f;
        float atZero = DynamicEntityLightManager.evalDynamicLightAtten(0.0f, radius);
        float atHalf = DynamicEntityLightManager.evalDynamicLightAtten((0.5f * radius) * (0.5f * radius), radius);
        float atRadius = DynamicEntityLightManager.evalDynamicLightAtten(radius * radius, radius);
        float beyondRadius = DynamicEntityLightManager.evalDynamicLightAtten((radius + 1.0f) * (radius + 1.0f), radius);

        // d = 0 -> win = 1.0 -> 1.0 / 0.35
        assertEquals(1.0f / 0.35f, atZero, 1e-4f);
        // d = 0.5*R -> ratio2 = 0.25 -> win = 1 - 0.0625 = 0.9375
        float expectedHalf = (0.9375f * 0.9375f) / (49.0f + 0.35f);
        assertEquals(expectedHalf, atHalf, 1e-5f);
        assertTrue(atZero > atHalf && atHalf > 0.0f, "Attenuation must decrease monotonically with distance");
        assertEquals(0.0f, atRadius, 0.0f);
        assertEquals(0.0f, beyondRadius, 0.0f);
    }

    @Test
    void capsuleIndirectVisibilityOccludesFloorBelowMobAndGuardsSelfOcclusion() {
        // Upright humanoid capsule centered at (0, 0.3..1.5, -2.0), radius 0.30, strength 0.85
        float[] cap = new float[]{
                0.0f, 0.30f, -2.0f, 0.30f,
                0.0f, 1.50f, -2.0f, 0.85f
        };

        // Floor directly underneath mob (facing +Y toward capsule): occluded, clamped >= 0.28
        float floorVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(
                0.0f, 0.0f, -2.0f,
                0.0f, 1.0f, 0.0f,
                false, cap, 1
        );
        assertTrue(floorVis < 0.85f, "Floor under mob must receive noticeable soft AO: " + floorVis);
        assertTrue(floorVis >= 0.28f, "Capsule indirect visibility must never drop below 0.28: " + floorVis);

        // Ceiling / downward normal (dot(N, d) <= 0): completely unoccluded (1.0)
        float backFacingVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(
                0.0f, 0.0f, -2.0f,
                0.0f, -1.0f, 0.0f,
                false, cap, 1
        );
        assertEquals(1.0f, backFacingVis, 1e-6f);

        // Self-occlusion guard for entity pixels (isEntity == true) within r * 1.35: skipped -> 1.0
        float selfVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(
                0.28f, 0.90f, -2.0f,
                -1.0f, 0.0f, 0.0f,
                true, cap, 1
        );
        assertEquals(1.0f, selfVis, 1e-6f);

        // Multiple overlapping capsules still clamp to >= 0.28 (1.0 - 0.72)
        float[] denseCaps = new float[8 * 4];
        for (int i = 0; i < 4; i++) {
            int o = i * 8;
            denseCaps[o] = 0.0f; denseCaps[o + 1] = 0.25f; denseCaps[o + 2] = -2.0f; denseCaps[o + 3] = 0.35f;
            denseCaps[o + 4] = 0.0f; denseCaps[o + 5] = 1.60f; denseCaps[o + 6] = -2.0f; denseCaps[o + 7] = 0.90f;
        }
        float clampedVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(
                0.0f, 0.0f, -2.0f,
                0.0f, 1.0f, 0.0f,
                false, denseCaps, 4
        );
        assertEquals(0.28f, clampedVis, 1e-5f);
    }

    @Test
    void capsuleDirectionalShadowStaysWithinBoundsAndShadowsAlongSunRay() {
        // Capsule standing at (0, 0.35..1.65, -4.0), radius 0.35, strength 0.85
        float[] cap = new float[]{
                0.0f, 0.35f, -4.0f, 0.35f,
                0.0f, 1.65f, -4.0f, 0.85f
        };
        float invSqrt2 = (float) (1.0 / Math.sqrt(2.0));
        // Sun direction (+X, +Y) at 45 deg; sample point at (-1.0, 0.0, -4.0) lies directly in capsule's shadow
        float inShadow = DynamicEntityLightManager.evalCapsuleDirectionalShadow(
                -1.0f, 0.0f, -4.0f,
                invSqrt2, invSqrt2, 0.0f,
                0.06f, cap, 1
        );
        assertTrue(inShadow >= 0.25f && inShadow < 0.75f, "Point behind capsule along sun ray must be shadowed in [0.25, 0.75): " + inShadow);

        // Point on the sunlit side (+1.5, 1.0, -4.0): capsule is behind ray (t < 0) -> 1.0
        float sunlit = DynamicEntityLightManager.evalCapsuleDirectionalShadow(
                1.5f, 1.0f, -4.0f,
                invSqrt2, invSqrt2, 0.0f,
                0.06f, cap, 1
        );
        assertEquals(1.0f, sunlit, 1e-6f);

        // Point far laterally off-axis -> 1.0
        float offAxis = DynamicEntityLightManager.evalCapsuleDirectionalShadow(
                -1.0f, 0.0f, -10.0f,
                invSqrt2, invSqrt2, 0.0f,
                0.06f, cap, 1
        );
        assertEquals(1.0f, offAxis, 1e-6f);

        // Multiple capsules along the ray still stay clamped >= 0.25
        float[] stack = new float[8 * 3];
        for (int i = 0; i < 3; i++) {
            int o = i * 8;
            stack[o] = 0.0f + i * 0.5f; stack[o + 1] = 0.35f + i * 0.5f; stack[o + 2] = -4.0f; stack[o + 3] = 0.40f;
            stack[o + 4] = 0.0f + i * 0.5f; stack[o + 5] = 1.65f + i * 0.5f; stack[o + 6] = -4.0f; stack[o + 7] = 0.90f;
        }
        float clamped = DynamicEntityLightManager.evalCapsuleDirectionalShadow(
                -1.0f, 0.0f, -4.0f,
                invSqrt2, invSqrt2, 0.0f,
                0.06f, stack, 3
        );
        assertTrue(clamped >= 0.25f && clamped <= 1.0f, "Directional shadow must stay within [0.25, 1.0]: " + clamped);
    }

    @Test
    void firstPersonCameraBasisMatchesMinecraftHandednessAndYawPitchConventions() {
        float[] b = new float[9];

        // yaw = 0, pitch = 0 -> looking South (+Z); right hand is West (-X); up is +Y
        DynamicEntityLightManager.computeCameraBasis(0.0f, 0.0f, b);
        assertEquals(0.0f, b[0], 1e-5f); assertEquals(0.0f, b[1], 1e-5f); assertEquals(1.0f, b[2], 1e-5f);
        assertEquals(-1.0f, b[3], 1e-5f); assertEquals(0.0f, b[4], 1e-5f); assertEquals(0.0f, b[5], 1e-5f);
        assertEquals(0.0f, b[6], 1e-5f); assertEquals(1.0f, b[7], 1e-5f); assertEquals(0.0f, b[8], 1e-5f);

        // yaw = 90, pitch = 0 -> looking West (-X); right hand is North (-Z); up is +Y
        DynamicEntityLightManager.computeCameraBasis(90.0f, 0.0f, b);
        assertEquals(-1.0f, b[0], 1e-5f); assertEquals(0.0f, b[1], 1e-5f); assertEquals(0.0f, b[2], 1e-5f);
        assertEquals(0.0f, b[3], 1e-5f); assertEquals(0.0f, b[4], 1e-5f); assertEquals(-1.0f, b[5], 1e-5f);
        assertEquals(0.0f, b[6], 1e-5f); assertEquals(1.0f, b[7], 1e-5f); assertEquals(0.0f, b[8], 1e-5f);

        // yaw = 37, pitch = +45 (looking down): orthonormal right-handed screen basis with fwd.y < 0 and up.y > 0
        DynamicEntityLightManager.computeCameraBasis(37.0f, 45.0f, b);
        assertTrue(b[1] < -0.70f, "Positive pitch must look downward (-Y)");
        assertTrue(b[7] > 0.70f, "Up vector Y must remain positive at pitch=45");
        // Verify orthogonality: dot(fwd, right) == 0, dot(fwd, up) == 0, dot(right, up) == 0
        assertEquals(0.0f, b[0] * b[3] + b[1] * b[4] + b[2] * b[5], 1e-5f);
        assertEquals(0.0f, b[0] * b[6] + b[1] * b[7] + b[2] * b[8], 1e-5f);
        assertEquals(0.0f, b[3] * b[6] + b[4] * b[7] + b[5] * b[8], 1e-5f);
        // Verify cross(right, fwd) == up
        float cx = b[4] * b[2] - b[5] * b[1];
        float cy = b[5] * b[0] - b[3] * b[2];
        float cz = b[3] * b[1] - b[4] * b[0];
        assertEquals(b[6], cx, 1e-5f);
        assertEquals(b[7], cy, 1e-5f);
        assertEquals(b[8], cz, 1e-5f);
    }

    @Test
    void enchantedIridescentColorCyclesSmoothlyWithinVioletMagentaCyanPalette() {
        float[] rgb = new float[3];
        float minR = 1.0f, maxR = 0.0f;
        float minG = 1.0f, maxG = 0.0f;
        float minB = 1.0f, maxB = 0.0f;
        for (int i = 0; i < 200; i++) {
            float t = i * 0.1f;
            DynamicEntityLightManager.evalEnchantedIridescentRgb(t, 0.37f, rgb);
            assertTrue(Float.isFinite(rgb[0]) && Float.isFinite(rgb[1]) && Float.isFinite(rgb[2]));
            assertTrue(rgb[0] >= 0.29f && rgb[0] <= 0.87f, "Red out of palette bounds: " + rgb[0]);
            assertTrue(rgb[1] >= 0.23f && rgb[1] <= 0.63f, "Green out of palette bounds: " + rgb[1]);
            assertTrue(rgb[2] >= 0.93f && rgb[2] <= 1.01f, "Blue out of palette bounds: " + rgb[2]);
            minR = Math.min(minR, rgb[0]); maxR = Math.max(maxR, rgb[0]);
            minG = Math.min(minG, rgb[1]); maxG = Math.max(maxG, rgb[1]);
            minB = Math.min(minB, rgb[2]); maxB = Math.max(maxB, rgb[2]);
        }
        assertTrue(maxR - minR > 0.20f, "Iridescent red must visibly shift between violet, magenta, and cyan-indigo");
        assertTrue(maxG - minG > 0.10f, "Iridescent green must shift smoothly into soft cyan-indigo");
    }

    @Test
    void slimeCapsuleStrengthAndNearFieldEyePriorityStayBalanced() {
        assertEquals(0.28f, DynamicEntityLightManager.SLIME_CAPSULE_STRENGTH, 1e-6f);

        // Translucent slime capsule (0.28) casts a far softer floor AO than an opaque mob (0.85)
        float[] opaqueCap = new float[]{0.0f, 0.50f, -2.0f, 0.50f, 0.0f, 1.50f, -2.0f, 0.85f};
        float[] slimeCap = new float[]{0.0f, 0.50f, -2.0f, 0.50f, 0.0f, 1.50f, -2.0f, DynamicEntityLightManager.SLIME_CAPSULE_STRENGTH};
        float opaqueVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(0, 0, -2, 0, 1, 0, false, opaqueCap, 1);
        float slimeVis = DynamicEntityLightManager.evalCapsuleIndirectVisibility(0, 0, -2, 0, 1, 0, false, slimeCap, 1);
        assertTrue(slimeVis > opaqueVis + 0.15f,
                "Slime floor visibility (" + slimeVis + ") must be much brighter than opaque mob (" + opaqueVis + ")");

        // Emissive mob pulses stay strictly positive and physically bounded
        for (int i = 0; i < 64; i++) {
            float t = i * 0.15f;
            float warden = DynamicEntityLightManager.evalWardenPulsePower(t, 0.5f);
            float creeper = DynamicEntityLightManager.evalCreeperIgnitedPower(t);
            assertTrue(warden >= 0.30f && warden <= 0.55f, "Warden pulse out of bounds: " + warden);
            assertTrue(creeper >= 0.40f && creeper <= 0.80f, "Creeper ignite pulse out of bounds: " + creeper);
        }

        // Priority invariant: a real torch (emission 14 -> power 1.96) at 6 m strictly outscores
        // a subtle eye light (power 0.24 * NEAR_FIELD_SCORE_WEIGHT) even at 1 m.
        float torchScoreAt6m = (14.0f * 0.14f) / (36.0f + 1.0f);
        float eyeScoreAt1m = (0.24f / (1.0f + 1.0f)) * DynamicEntityLightManager.NEAR_FIELD_SCORE_WEIGHT;
        assertTrue(torchScoreAt6m > eyeScoreAt1m,
                "Real lights must strictly outscore subtle eye lights so eye lights never evict real emitters");
    }

    @Test
    void xpOrbShimmerChaoticallySpansVanillaGreenToYellowOrangeAndDiffersAcrossEntityIds() {
        float[] rgbA = new float[3];
        float[] rgbB = new float[3];
        float minR = Float.MAX_VALUE, maxR = -Float.MAX_VALUE;
        float minG = Float.MAX_VALUE, maxG = -Float.MAX_VALUE;
        float minB = Float.MAX_VALUE, maxB = -Float.MAX_VALUE;
        float minMul = Float.MAX_VALUE, maxMul = -Float.MAX_VALUE;
        boolean hitBrightGreen = false;
        boolean hitYellowOrange = false;
        int distinctFromNeighbor = 0;

        for (int i = 0; i < 400; i++) {
            float t = i * 0.05f;
            DynamicEntityLightManager.evalXpOrbShimmerRgb(t, 101, rgbA);
            DynamicEntityLightManager.evalXpOrbShimmerRgb(t, 102, rgbB);
            float mul = DynamicEntityLightManager.evalXpOrbShimmerMultiplier(t, 101);

            for (int c = 0; c < 3; c++) {
                assertTrue(Float.isFinite(rgbA[c]) && rgbA[c] >= 0.0f && rgbA[c] <= 1.0f,
                        "XP orb RGB channel must stay finite in [0, 1], got " + rgbA[c]);
            }
            assertTrue(Float.isFinite(mul) && mul >= 0.80f && mul <= 1.25f,
                    "XP orb shimmer multiplier must stay in [0.80, 1.25], got " + mul);

            minR = Math.min(minR, rgbA[0]); maxR = Math.max(maxR, rgbA[0]);
            minG = Math.min(minG, rgbA[1]); maxG = Math.max(maxG, rgbA[1]);
            minB = Math.min(minB, rgbA[2]); maxB = Math.max(maxB, rgbA[2]);
            minMul = Math.min(minMul, mul); maxMul = Math.max(maxMul, mul);

            if (rgbA[0] < 0.28f && rgbA[1] > 0.95f) {
                hitBrightGreen = true;
            }
            if (rgbA[0] > 0.90f && rgbA[1] < 0.72f) {
                hitYellowOrange = true;
            }
            float diff = Math.abs(rgbA[0] - rgbB[0]) + Math.abs(rgbA[1] - rgbB[1]);
            if (diff > 0.15f) {
                distinctFromNeighbor++;
            }
        }

        assertTrue(hitBrightGreen, "XP orb shimmer must reach vivid bright green (minR=" + minR + ", maxG=" + maxG + ")");
        assertTrue(hitYellowOrange, "XP orb shimmer must reach warm yellow-orange (maxR=" + maxR + ", minG=" + minG + ")");
        assertTrue(minB >= 0.039f && maxB <= 0.081f, "XP orb blue channel must stay strictly in vanilla [0.04, 0.08]");
        assertTrue(maxMul - minMul > 0.25f, "XP orb brightness shimmer must visibly twinkle over time");
        assertTrue(distinctFromNeighbor > 150,
                "Consecutive XP orb entity IDs must shimmer independently, distinct samples=" + distinctFromNeighbor);

        // Verify vanilla tempo correlation: at sin(10*t) == +1 (t = pi/20) average R across IDs
        // should be strongly warmer than at sin(10*t) == -1 (t = 3*pi/20).
        float warmRSum = 0.0f;
        float greenRSum = 0.0f;
        float tWarm = (float) (Math.PI / 20.0);
        float tGreen = (float) (3.0 * Math.PI / 20.0);
        for (int id = 1; id <= 64; id++) {
            DynamicEntityLightManager.evalXpOrbShimmerRgb(tWarm, id, rgbA);
            warmRSum += rgbA[0];
            DynamicEntityLightManager.evalXpOrbShimmerRgb(tGreen, id, rgbA);
            greenRSum += rgbA[0];
        }
        assertTrue((warmRSum - greenRSum) / 64.0f > 0.40f,
                "XP orb shimmer must track vanilla 10 rad/s carrier phase");

        // Non-finite time safety
        DynamicEntityLightManager.evalXpOrbShimmerRgb(Float.NaN, 101, rgbA);
        assertTrue(Float.isFinite(rgbA[0]) && Float.isFinite(rgbA[1]) && Float.isFinite(rgbA[2]));
        assertEquals(1.0f, DynamicEntityLightManager.evalXpOrbShimmerMultiplier(Float.POSITIVE_INFINITY, 101), 1e-6f);
    }

    @Test
    void glowSquidGlowFactorMatchesVanillaDarkTicksBehavior() {
        assertEquals(1.0f, DynamicEntityLightManager.evalGlowSquidGlowFactor(0), 1e-6f);
        assertEquals(1.0f, DynamicEntityLightManager.evalGlowSquidGlowFactor(-5), 1e-6f);
        assertEquals(0.5f, DynamicEntityLightManager.evalGlowSquidGlowFactor(5), 1e-6f);
        assertEquals(0.1f, DynamicEntityLightManager.evalGlowSquidGlowFactor(9), 1e-6f);
        assertEquals(0.0f, DynamicEntityLightManager.evalGlowSquidGlowFactor(10), 1e-6f);
        assertEquals(0.0f, DynamicEntityLightManager.evalGlowSquidGlowFactor(100), 1e-6f);
    }
}
