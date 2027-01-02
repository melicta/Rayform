package net.vulkanmod.vulkan.hybrid;

import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SpriteEmissiveAndLabPbrTest {

    private static int argb(int a, int r, int g, int b) {
        return ((a & 0xFF) << 24) | ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF);
    }

    @Test
    void labPbrDecodesNonEmissiveVsEmissiveAlphaMetalAndPorositySssChannels() {
        // LabPBR 1.3: A == 255 means NON-emissive; G < 230 dielectric; B <= 64 porosity.
        int[] nonEmissiveDielectric = new int[16];
        Arrays.fill(nonEmissiveDielectric, argb(255, 128, 10, 32));
        LabPbrAtlasLoader.LabPbrSpriteData dielectric =
                LabPbrAtlasLoader.decodeSpecularPixels(nonEmissiveDielectric, 4, 4);

        assertTrue(dielectric.hasSpecularMap);
        assertFalse(dielectric.hasNormalMap);
        assertFalse(dielectric.hasEmissive, "A=255 must decode as non-emissive per LabPBR 1.3");
        assertEquals(0.0f, dielectric.avgEmissive, 1e-6f);
        assertEquals(0.0f, dielectric.maxEmissive, 1e-6f);
        assertEquals(0.0f, dielectric.sampleEmissive(0.5f, 0.5f), 1e-6f);
        assertEquals(128.0f / 255.0f, dielectric.avgSmoothness, 1e-5f);
        assertEquals(10.0f / 255.0f, dielectric.avgF0, 1e-5f);
        assertEquals(0.0f, dielectric.metallicFraction, 1e-6f);
        assertEquals(32.0f / 64.0f, dielectric.avgPorosity, 1e-5f);
        assertEquals(0.0f, dielectric.avgSss, 1e-6f);

        // LabPBR 1.3: A == 0 is also zero emission; G >= 230 is metal; B >= 65 is SSS.
        int[] metalWithEmissiveStrip = new int[16];
        Arrays.fill(metalWithEmissiveStrip, argb(0, 204, 240, 160));
        // Rightmost column (x == 3) emits with A = 127 (0.5) and A = 254 (1.0)
        metalWithEmissiveStrip[3] = argb(127, 204, 240, 160);
        metalWithEmissiveStrip[7] = argb(254, 204, 240, 160);
        metalWithEmissiveStrip[11] = argb(127, 204, 240, 160);
        metalWithEmissiveStrip[15] = argb(254, 204, 240, 160);

        LabPbrAtlasLoader.LabPbrSpriteData metal =
                LabPbrAtlasLoader.decodeSpecularPixels(metalWithEmissiveStrip, 4, 4);
        assertTrue(metal.hasSpecularMap);
        assertTrue(metal.hasEmissive, "A in 1..254 must decode as emissive per LabPBR 1.3");
        assertEquals(1.0f, metal.metallicFraction, 1e-6f, "G >= 230 must classify as metal");
        assertEquals(0.0f, metal.avgPorosity, 1e-6f, "B >= 65 must decode as SSS, not porosity");
        assertEquals((160.0f - 65.0f) / 190.0f, metal.avgSss, 1e-5f);
        assertEquals(0.75f, metal.avgEmissive, 1e-5f);
        assertEquals(1.0f, metal.maxEmissive, 1e-5f);
        assertEquals(0.25f, metal.emissiveCoverage, 1e-5f);
        assertEquals(0.75f, metal.uMin, 1e-5f);
        assertEquals(1.0f, metal.uMax, 1e-5f);
        assertEquals(0.0f, metal.sampleEmissive(0.1f, 0.5f), 1e-6f);
        assertEquals(0.5f, metal.sampleEmissive(0.85f, 0.05f), 1e-5f);
        assertEquals(1.0f, metal.sampleEmissive(0.85f, 0.30f), 1e-5f);

        // Cross-resolution sampling (4x4 _s.png sampled at 16x16 diffuse pixel coordinates)
        assertEquals(0.0f, metal.sampleEmissiveAtDiffusePixel(2, 2, 16, 16), 1e-6f);
        assertEquals(0.5f, metal.sampleEmissiveAtDiffusePixel(14, 1, 16, 16), 1e-5f);
        assertEquals(1.0f, metal.sampleEmissiveAtDiffusePixel(14, 5, 16, 16), 1e-5f);

        // Combined _s + _n decoding
        int[] normPixels = new int[4];
        Arrays.fill(normPixels, argb(200, 128, 128, 255));
        LabPbrAtlasLoader.LabPbrSpriteData combined =
                LabPbrAtlasLoader.decodeCombinedPixels(nonEmissiveDielectric, 4, 4, normPixels, 2, 2);
        assertTrue(combined.hasSpecularMap && combined.hasNormalMap);
        assertEquals(1.0f, combined.avgAo, 1e-5f);
        assertEquals(200.0f / 255.0f, combined.avgHeight, 1e-5f);
        assertEquals(0.0f, combined.normalVariance, 1e-5f);
    }

    @Test
    void spriteEmissiveAnalyzerDetectsShiftedPanelUvCentroidStrictly() {
        final int w = 16;
        final int h = 16;
        int darkCasing = argb(255, 32, 32, 36);
        int brightPanel = argb(255, 255, 180, 64);

        // Left-shifted emissive strip: x in [0..3]
        int[] leftPixels = new int[w * h];
        Arrays.fill(leftPixels, darkCasing);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < 4; x++) {
                leftPixels[y * w + x] = brightPanel;
            }
        }
        SpriteEmissiveAnalyzer.SpriteEmitInfo leftInfo =
                SpriteEmissiveAnalyzer.analyzePixels(leftPixels, w, h, null);

        // Right-shifted emissive strip: x in [12..15]
        int[] rightPixels = new int[w * h];
        Arrays.fill(rightPixels, darkCasing);
        for (int y = 0; y < h; y++) {
            for (int x = 12; x < 16; x++) {
                rightPixels[y * w + x] = brightPanel;
            }
        }
        SpriteEmissiveAnalyzer.SpriteEmitInfo rightInfo =
                SpriteEmissiveAnalyzer.analyzePixels(rightPixels, w, h, null);

        assertTrue(leftInfo.analyzedFromPixels && rightInfo.analyzedFromPixels);
        assertTrue(leftInfo.isPartialEmissive, "Left shifted panel on dark casing must be partial emissive");
        assertTrue(rightInfo.isPartialEmissive, "Right shifted panel on dark casing must be partial emissive");

        float leftCenterU = 0.5f * (leftInfo.uMin + leftInfo.uMax);
        float rightCenterU = 0.5f * (rightInfo.uMin + rightInfo.uMax);
        assertEquals(0.0f, leftInfo.uMin, 1e-5f);
        assertEquals(0.25f, leftInfo.uMax, 1e-5f);
        assertEquals(0.75f, rightInfo.uMin, 1e-5f);
        assertEquals(1.0f, rightInfo.uMax, 1e-5f);
        assertTrue(rightCenterU > leftCenterU + 0.5f,
                "Shifted panel centroid must move strictly with emissive pixels: left=" + leftCenterU + ", right=" + rightCenterU);
        assertEquals((short) 0x1111, leftInfo.emitMask16, "Left column bits (col 0) must be set");
        assertEquals((short) 0x8888, rightInfo.emitMask16, "Right column bits (col 3) must be set");

        // Top vs Bottom shifted strips move V centroid strictly downward
        int[] topPixels = new int[w * h];
        int[] bottomPixels = new int[w * h];
        Arrays.fill(topPixels, darkCasing);
        Arrays.fill(bottomPixels, darkCasing);
        for (int y = 0; y < 4; y++) {
            for (int x = 0; x < w; x++) {
                topPixels[y * w + x] = brightPanel;
                bottomPixels[(12 + y) * w + x] = brightPanel;
            }
        }
        SpriteEmissiveAnalyzer.SpriteEmitInfo topInfo =
                SpriteEmissiveAnalyzer.analyzePixels(topPixels, w, h, null);
        SpriteEmissiveAnalyzer.SpriteEmitInfo bottomInfo =
                SpriteEmissiveAnalyzer.analyzePixels(bottomPixels, w, h, null);
        assertTrue(topInfo.isPartialEmissive && bottomInfo.isPartialEmissive);
        float topCenterV = 0.5f * (topInfo.vMin + topInfo.vMax);
        float bottomCenterV = 0.5f * (bottomInfo.vMin + bottomInfo.vMax);
        assertTrue(bottomCenterV > topCenterV + 0.5f,
                "Vertical shifted panel centroid must move strictly with emissive pixels");
    }

    @Test
    void uniformLuminousTextureIsNonPartialAndLabPbrOverridesDiffuse() {
        final int w = 16;
        final int h = 16;
        int[] uniformGlow = new int[w * h];
        Arrays.fill(uniformGlow, argb(255, 255, 212, 120));

        SpriteEmissiveAnalyzer.SpriteEmitInfo uniformInfo =
                SpriteEmissiveAnalyzer.analyzePixels(uniformGlow, w, h, null);
        assertTrue(uniformInfo.analyzedFromPixels);
        assertFalse(uniformInfo.hasLabPbrEmissive);
        assertFalse(uniformInfo.isPartialEmissive, "Uniformly luminous sprite must not be classified as partial");
        assertEquals(1.0f, uniformInfo.emissiveCoverage, 1e-5f);
        assertEquals(0.0f, uniformInfo.uMin, 1e-5f);
        assertEquals(0.0f, uniformInfo.vMin, 1e-5f);
        assertEquals(1.0f, uniformInfo.uMax, 1e-5f);
        assertEquals(1.0f, uniformInfo.vMax, 1e-5f);
        assertEquals((short) 0xFFFF, uniformInfo.emitMask16);

        // LabPBR _s.png localized emissive strip overrides uniform diffuse texture cleanly
        int[] spec = new int[w * h];
        Arrays.fill(spec, argb(255, 100, 10, 0)); // A=255 non-emissive
        for (int y = 0; y < h; y++) {
            for (int x = 12; x < 16; x++) {
                spec[y * w + x] = argb(200, 100, 10, 0);
            }
        }
        LabPbrAtlasLoader.LabPbrSpriteData labPbr = LabPbrAtlasLoader.decodeSpecularPixels(spec, w, h);
        SpriteEmissiveAnalyzer.SpriteEmitInfo pbrInfo =
                SpriteEmissiveAnalyzer.analyzePixels(uniformGlow, w, h, labPbr);
        assertTrue(pbrInfo.analyzedFromPixels);
        assertTrue(pbrInfo.hasLabPbrEmissive);
        assertTrue(pbrInfo.isPartialEmissive);
        assertEquals(0.75f, pbrInfo.uMin, 1e-5f);
        assertEquals(1.0f, pbrInfo.uMax, 1e-5f);
        assertEquals(0.25f, pbrInfo.emissiveCoverage, 1e-5f);

        // Exact IEC 61966-2-1 sRGB <-> linear roundtrip across all 256 byte values
        for (int i = 0; i < 256; i++) {
            float lin = SpriteEmissiveAnalyzer.srgb8ToLinear(i);
            assertEquals(i, SpriteEmissiveAnalyzer.linearToSrgb8(lin), "sRGB8 roundtrip mismatch at " + i);
        }
    }

    @Test
    void vanillaLavaLeavesMaterialAtlasAlphaZeroWhileLabPbrOverridePreservesMask() {
        final int w = 4;
        final int h = 4;
        int[] lavaDiffuse = new int[w * h];
        Arrays.fill(lavaDiffuse, argb(255, 220, 90, 15));
        lavaDiffuse[0] = argb(255, 255, 235, 110);

        // Vanilla lava (no LabPBR _s): uMaterialAtlas.a stays 0 so terrain_gbuffer*.fsh runs live animated curve
        assertFalse(LabPbrAtlasLoader.classifyVanillaBlockMaterial("block/lava_still").knownEmissive());
        assertFalse(LabPbrAtlasLoader.classifyVanillaBlockMaterial("block/lava_flow").knownEmissive());

        byte[] stillMask = SpriteEmissiveAnalyzer.computePerPixelEmissiveMask(lavaDiffuse, w, h, null, "block/lava_still");
        byte[] flowMask = SpriteEmissiveAnalyzer.computePerPixelEmissiveMask(lavaDiffuse, w, h, null, "block/lava_flow");
        assertEquals(w * h, stillMask.length);
        assertEquals(w * h, flowMask.length);
        for (int i = 0; i < w * h; i++) {
            assertEquals(0, stillMask[i] & 0xFF, "Vanilla lava_still mask must stay 0");
            assertEquals(0, flowMask[i] & 0xFF, "Vanilla lava_flow mask must stay 0");
        }

        // Explicit LabPBR _s override on lava_still still populates non-zero mask
        int[] spec = new int[w * h];
        Arrays.fill(spec, argb(255, 64, 10, 0));
        spec[0] = argb(200, 64, 10, 0);
        LabPbrAtlasLoader.LabPbrSpriteData labPbr = LabPbrAtlasLoader.decodeSpecularPixels(spec, w, h);
        byte[] pbrMask = SpriteEmissiveAnalyzer.computePerPixelEmissiveMask(lavaDiffuse, w, h, labPbr, "block/lava_still");
        assertTrue((pbrMask[0] & 0xFF) > 0, "Explicit LabPBR _s emissive on lava_still must take precedence");
        assertEquals(0, pbrMask[1] & 0xFF);
    }
}
