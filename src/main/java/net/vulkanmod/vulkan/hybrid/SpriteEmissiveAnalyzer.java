package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.ResourceManager;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Reload-cached per-sprite emissive region & linear chromaticity analyzer.
 *
 * <p>For any {@link TextureAtlasSprite} (and optional {@link LabPbrAtlasLoader.LabPbrSpriteData}
 * {@code *_s.png} emissive mask), scans frame-0 pixels once per resource reload and caches a compact
 * {@link SpriteEmitInfo} containing:
 * <ul>
 *   <li>exact IEC 61966-2-1 sRGB-to-linear emitting RGB chromaticity</li>
 *   <li>fractional emissive coverage {@code [0..1]}</li>
 *   <li>dominant sprite-local emitting sub-rect UV {@code (uMin, vMin, uMax, vMax)}</li>
 *   <li>4x4 emitting cell bitmask {@code emitMask16}</li>
 * </ul>
 * When no LabPBR {@code _s.png} mask is present, distinguishes localized bright/saturated emitting
 * islands (e.g., flame, hearth opening, indicator LED on a dark casing) from uniformly luminous
 * textures (glowstone, sea lantern, redstone lamp).</p>
 */
public final class SpriteEmissiveAnalyzer {

    private static final float[] SRGB_TO_LINEAR = new float[256];
    static {
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            SRGB_TO_LINEAR[i] = (float) (c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4));
        }
    }

    private static final ConcurrentHashMap<Identifier, SpriteEmitInfo> CACHE = new ConcurrentHashMap<>(512);

    private SpriteEmissiveAnalyzer() {
    }

    /**
     * Normalized sprite-local UV sub-rectangle decomposed from a 4x4 {@code emitMask16} bitmask
     * (shared by GPU {@code uMaterialAtlas} synthesis and Light BVH area-patch emitters).
     */
    public static final class SubRect {
        public final float uMin;
        public final float vMin;
        public final float uMax;
        public final float vMax;
        public final float areaFraction;

        public SubRect(float uMin, float vMin, float uMax, float vMax) {
            this.uMin = uMin;
            this.vMin = vMin;
            this.uMax = uMax;
            this.vMax = vMax;
            this.areaFraction = Math.max(0.0f, uMax - uMin) * Math.max(0.0f, vMax - vMin);
        }
    }

    /**
     * Immutable cached per-sprite emission metadata.
     */
    public static final class SpriteEmitInfo {
        /** Sentinel when a sprite has no opaque/emitting pixels. */
        public static final SpriteEmitInfo NONE = new SpriteEmitInfo(
                false, false, false,
                0.0f,
                0.0f, 0.0f, 0.0f, 0x000000,
                0.0f, 0.0f, 0.0f, 0.0f,
                (short) 0,
                0.0f, 0.0f, 0.0f
        );

        /** Graceful fallback when sprite pixels cannot be read (e.g., runtime-generated mod sprite). */
        public static final SpriteEmitInfo UNIFORM_FALLBACK = new SpriteEmitInfo(
                false, false, false,
                1.0f,
                1.0f, 1.0f, 1.0f, 0xFFFFFF,
                0.0f, 0.0f, 1.0f, 1.0f,
                (short) 0xFFFF,
                0.0f, 0.5f, 0.5f
        );

        public final boolean analyzedFromPixels;
        public final boolean hasLabPbrEmissive;
        public final boolean isPartialEmissive;
        public final float emissiveCoverage;
        public final float avgLinearR;
        public final float avgLinearG;
        public final float avgLinearB;
        public final int avgSrgb24;
        public final float uMin;
        public final float vMin;
        public final float uMax;
        public final float vMax;
        public final short emitMask16;
        public final float labPbrStrength;
        public final float peakEmissiveScore;
        public final float meanEmissiveScore;
        private final List<SubRect> cachedSubRects;

        public SpriteEmitInfo(
                boolean analyzedFromPixels,
                boolean hasLabPbrEmissive,
                boolean isPartialEmissive,
                float emissiveCoverage,
                float avgLinearR,
                float avgLinearG,
                float avgLinearB,
                int avgSrgb24,
                float uMin,
                float vMin,
                float uMax,
                float vMax,
                short emitMask16,
                float labPbrStrength,
                float peakEmissiveScore,
                float meanEmissiveScore
        ) {
            this.analyzedFromPixels = analyzedFromPixels;
            this.hasLabPbrEmissive = hasLabPbrEmissive;
            this.isPartialEmissive = isPartialEmissive;
            this.emissiveCoverage = emissiveCoverage;
            this.avgLinearR = avgLinearR;
            this.avgLinearG = avgLinearG;
            this.avgLinearB = avgLinearB;
            this.avgSrgb24 = avgSrgb24;
            this.uMin = uMin;
            this.vMin = vMin;
            this.uMax = uMax;
            this.vMax = vMax;
            this.emitMask16 = emitMask16;
            this.labPbrStrength = labPbrStrength;
            this.peakEmissiveScore = peakEmissiveScore;
            this.meanEmissiveScore = meanEmissiveScore;
            this.cachedSubRects = Collections.unmodifiableList(decomposeEmitMask16(emitMask16));
        }

        public int activeCellCount() {
            return Integer.bitCount(this.emitMask16 & 0xFFFF);
        }

        public List<SubRect> decomposeSubRects() {
            return this.cachedSubRects;
        }
    }

    /**
     * Returns the 4x4 emitting-cell bitmask ({@code emitMask16}) for {@code sprite}.
     */
    public static short getEmitMask16(@Nullable TextureAtlasSprite sprite) {
        return analyze(sprite).emitMask16;
    }

    /**
     * Greedily decomposes a 4x4 {@code emitMask16} bitmask (bit {@code y * 4 + x}) into disjoint
     * maximal normalized UV {@link SubRect}s covering all set cells with zero overlap.
     */
    public static List<SubRect> decomposeEmitMask16(short emitMask16) {
        int remaining = emitMask16 & 0xFFFF;
        if (remaining == 0) {
            return Collections.emptyList();
        }
        if (remaining == 0xFFFF) {
            return List.of(new SubRect(0.0f, 0.0f, 1.0f, 1.0f));
        }
        List<SubRect> rects = new ArrayList<>(4);
        while (remaining != 0) {
            int firstBit = Integer.numberOfTrailingZeros(remaining);
            int x0 = firstBit & 3;
            int y0 = firstBit >>> 2;

            // Expand horizontally on row y0
            int x1 = x0;
            while (x1 + 1 < 4 && (remaining & (1 << (y0 * 4 + (x1 + 1)))) != 0) {
                x1++;
            }
            int rowMask = 0;
            for (int x = x0; x <= x1; x++) {
                rowMask |= (1 << x);
            }

            // Expand vertically while every cell in [x0..x1] is set
            int y1 = y0;
            while (y1 + 1 < 4) {
                int nextRowBits = (remaining >>> ((y1 + 1) * 4)) & 0xF;
                if ((nextRowBits & rowMask) != rowMask) {
                    break;
                }
                y1++;
            }

            for (int y = y0; y <= y1; y++) {
                remaining &= ~(rowMask << (y * 4));
            }
            rects.add(new SubRect(x0 * 0.25f, y0 * 0.25f, (x1 + 1) * 0.25f, (y1 + 1) * 0.25f));
        }
        return rects;
    }

    private static boolean isLavaSprite(@Nullable String spritePath) {
        if (spritePath == null || spritePath.isEmpty()) {
            return false;
        }
        String p = spritePath.toLowerCase(Locale.ROOT);
        int slash = p.lastIndexOf('/');
        String name = (slash >= 0) ? p.substring(slash + 1) : p;
        if (name.endsWith(".png")) {
            name = name.substring(0, name.length() - 4);
        }
        return name.equals("lava_still") || name.equals("lava_flow");
    }

    /**
     * Computes a per-texel normalized emission mask ({@code 0..255} unsigned byte per pixel) for
     * {@code argbPixels}, using LabPBR 1.3 {@code _s.a} when present or the same island/uniform
     * detector as {@link #analyzePixels}. Used to populate {@code uMaterialAtlas.a}.
     */
    public static byte[] computePerPixelEmissiveMask(
            int[] argbPixels,
            int width,
            int height,
            @Nullable LabPbrAtlasLoader.LabPbrSpriteData labPbr
    ) {
        return computePerPixelEmissiveMask(argbPixels, width, height, labPbr, null);
    }

    /**
     * Computes a per-texel normalized emission mask ({@code 0..255} unsigned byte per pixel) for
     * {@code argbPixels}, optionally applying sprite-specific contrast curves (e.g. molten lava crust
     * vs. glowing veins) when no explicit LabPBR 1.3 {@code _s.a} mask is present.
     */
    public static byte[] computePerPixelEmissiveMask(
            int[] argbPixels,
            int width,
            int height,
            @Nullable LabPbrAtlasLoader.LabPbrSpriteData labPbr,
            @Nullable String spritePath
    ) {
        if (argbPixels == null || width <= 0 || height <= 0 || argbPixels.length < width * height) {
            return new byte[0];
        }
        int total = width * height;
        byte[] out = new byte[total];

        if (labPbr != null && labPbr.hasEmissive) {
            for (int y = 0; y < height; y++) {
                int row = y * width;
                for (int x = 0; x < width; x++) {
                    int a = (argbPixels[row + x] >>> 24) & 0xFF;
                    if (a < 16) {
                        continue;
                    }
                    float em = labPbr.sampleEmissiveAtDiffusePixel(x, y, width, height);
                    if (em > 0.0f) {
                        out[row + x] = (byte) Math.clamp(Math.round(em * 255.0f), 1, 255);
                    }
                }
            }
            return out;
        }

        // Animated vanilla lava sprites (lava_still / lava_flow) must not bake a static frame-0
        // mask into uMaterialAtlas.a: leave all zeros when no explicit LabPBR _s.png is present so
        // terrain_gbuffer*.fsh evaluates the live animated molten blackbody curve instead.
        if (isLavaSprite(spritePath)) {
            return out;
        }

        int opaqueCount = 0;
        double sumScore = 0.0;
        double sumScoreSq = 0.0;
        float minScore = Float.MAX_VALUE;
        float maxScore = 0.0f;
        float[] scores = new float[total];
        for (int i = 0; i < total; i++) {
            int argb = argbPixels[i];
            int a = (argb >>> 24) & 0xFF;
            if (a < 32) {
                scores[i] = -1.0f;
                continue;
            }
            float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
            float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
            float b = SRGB_TO_LINEAR[argb & 0xFF];
            float score = computeEmissiveScore(r, g, b);
            scores[i] = score;
            opaqueCount++;
            sumScore += score;
            sumScoreSq += (double) score * score;
            if (score < minScore) minScore = score;
            if (score > maxScore) maxScore = score;
        }
        if (opaqueCount == 0) {
            return out;
        }

        float meanScore = (float) (sumScore / opaqueCount);
        float variance = (float) Math.max(0.0, (sumScoreSq / opaqueCount) - (double) meanScore * meanScore);
        float stdScore = (float) Math.sqrt(variance);
        boolean hasIslandContrast = maxScore > 0.14f
                && (maxScore - minScore) > 0.16f
                && stdScore > 0.075f;

        if (hasIslandContrast) {
            float threshold = Math.max(meanScore + 0.65f * stdScore, maxScore * 0.42f);
            int emitCount = 0;
            double emitScoreSum = 0.0;
            for (int i = 0; i < total; i++) {
                float s = scores[i];
                if (s < 0.0f) continue;
                int argb = argbPixels[i];
                float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
                float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
                float b = SRGB_TO_LINEAR[argb & 0xFF];
                float maxCh = Math.max(r, Math.max(g, b));
                if (s >= threshold && maxCh >= 0.10f) {
                    emitCount++;
                    emitScoreSum += s;
                }
            }
            float emitRatio = (float) emitCount / (float) opaqueCount;
            float emitMeanScore = emitCount > 0 ? (float) (emitScoreSum / emitCount) : 0.0f;
            if (emitCount > 0 && emitRatio < 0.72f && emitMeanScore >= meanScore * 1.40f) {
                float invSpan = 1.0f / Math.max(maxScore - threshold * 0.85f, 0.05f);
                for (int i = 0; i < total; i++) {
                    float s = scores[i];
                    if (s < threshold) continue;
                    int argb = argbPixels[i];
                    float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
                    float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
                    float b = SRGB_TO_LINEAR[argb & 0xFF];
                    float maxCh = Math.max(r, Math.max(g, b));
                    if (maxCh >= 0.10f) {
                        float strength = Math.clamp((s - threshold * 0.85f) * invSpan, 0.35f, 1.0f);
                        out[i] = (byte) Math.clamp(Math.round(strength * 255.0f), 1, 255);
                    }
                }
                return out;
            }
        }

        // Uniformly luminous sprite: every opaque pixel emits at full mask (255).
        for (int i = 0; i < total; i++) {
            if (scores[i] >= 0.0f) {
                out[i] = (byte) 0xFF;
            }
        }
        return out;
    }

    public static void clearCache() {
        CACHE.clear();
    }

    public static float srgb8ToLinear(int channel8) {
        return SRGB_TO_LINEAR[channel8 & 0xFF];
    }

    public static int linearToSrgb8(float linear) {
        if (!Float.isFinite(linear) || linear <= 0.0f) {
            return 0;
        }
        if (linear >= 1.0f) {
            return 255;
        }
        double srgb = (linear <= 0.0031308)
                ? (linear * 12.92)
                : (1.055 * Math.pow(linear, 1.0 / 2.4) - 0.055);
        return Math.clamp((int) Math.round(srgb * 255.0), 0, 255);
    }

    public static int linearRgbToSrgb24(float linR, float linG, float linB) {
        return (linearToSrgb8(linR) << 16) | (linearToSrgb8(linG) << 8) | linearToSrgb8(linB);
    }

    /**
     * Returns the reload-cached {@link SpriteEmitInfo} for {@code sprite}.
     * Steady-state calls hit {@link #CACHE} with zero allocations.
     */
    public static SpriteEmitInfo analyze(@Nullable TextureAtlasSprite sprite) {
        if (sprite == null) {
            return SpriteEmitInfo.UNIFORM_FALLBACK;
        }
        SpriteContents contents = sprite.contents();
        if (contents == null) {
            return SpriteEmitInfo.UNIFORM_FALLBACK;
        }
        Identifier spriteId = contents.name();
        if (spriteId == null) {
            return SpriteEmitInfo.UNIFORM_FALLBACK;
        }
        SpriteEmitInfo cached = CACHE.get(spriteId);
        if (cached != null) {
            return cached;
        }

        ResourceManager rm = LabPbrAtlasLoader.resolveResourceManager();
        if (rm == null) {
            return SpriteEmitInfo.UNIFORM_FALLBACK;
        }

        int frameW = contents.width();
        int frameH = contents.height();
        LabPbrAtlasLoader.LabPbrSpriteData labPbr = LabPbrAtlasLoader.get(spriteId, frameW, frameH);
        Identifier diffuseId = LabPbrAtlasLoader.buildCompanionTextureId(spriteId, "");
        LabPbrAtlasLoader.DecodedFrame frame = LabPbrAtlasLoader.readFrame0Argb(rm, diffuseId, frameW, frameH);

        SpriteEmitInfo computed;
        if (frame != null) {
            computed = analyzePixels(frame.argb, frame.width, frame.height, labPbr);
        } else if (labPbr.hasEmissive) {
            computed = new SpriteEmitInfo(
                    false, true, labPbr.emissiveCoverage < 0.72f,
                    labPbr.emissiveCoverage,
                    1.0f, 1.0f, 1.0f, 0xFFFFFF,
                    labPbr.uMin, labPbr.vMin, labPbr.uMax, labPbr.vMax,
                    labPbr.emitMask16,
                    labPbr.avgEmissive,
                    labPbr.maxEmissive,
                    labPbr.avgEmissive
            );
        } else {
            computed = SpriteEmitInfo.UNIFORM_FALLBACK;
        }

        SpriteEmitInfo existing = CACHE.putIfAbsent(spriteId, computed);
        return existing != null ? existing : computed;
    }

    /**
     * Pure-static pixel analyzer operating on ARGB ({@code 0xAARRGGBB}) frame-0 pixels and optional
     * {@link LabPbrAtlasLoader.LabPbrSpriteData}. Safe to invoke from headless JUnit tests.
     */
    public static SpriteEmitInfo analyzePixels(
            int[] argbPixels,
            int width,
            int height,
            @Nullable LabPbrAtlasLoader.LabPbrSpriteData labPbr
    ) {
        if (argbPixels == null || width <= 0 || height <= 0 || argbPixels.length < width * height) {
            return SpriteEmitInfo.NONE;
        }
        int totalPixels = width * height;

        // Path A: Explicit LabPBR 1.3 _s.png emissive channel
        if (labPbr != null && labPbr.hasEmissive) {
            double weightSum = 0.0;
            double linRSum = 0.0, linGSum = 0.0, linBSum = 0.0;
            int emitCount = 0;
            int opaqueCount = 0;
            int minX = width, maxX = -1, minY = height, maxY = -1;
            int maskBits = 0;
            float peakScore = 0.0f;
            double scoreSum = 0.0;

            for (int y = 0; y < height; y++) {
                int row = y * width;
                int cellY = Math.min(3, (y * 4) / height);
                for (int x = 0; x < width; x++) {
                    int argb = argbPixels[row + x];
                    int a = (argb >>> 24) & 0xFF;
                    if (a < 16) {
                        continue;
                    }
                    opaqueCount++;
                    float em = labPbr.sampleEmissiveAtDiffusePixel(x, y, width, height);
                    if (em <= 0.0f) {
                        continue;
                    }
                    float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
                    float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
                    float b = SRGB_TO_LINEAR[argb & 0xFF];
                    weightSum += em;
                    linRSum += r * em;
                    linGSum += g * em;
                    linBSum += b * em;
                    emitCount++;
                    scoreSum += em;
                    if (em > peakScore) {
                        peakScore = em;
                    }
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    int cellX = Math.min(3, (x * 4) / width);
                    maskBits |= 1 << (cellY * 4 + cellX);
                }
            }

            if (emitCount > 0 && weightSum > 1e-6) {
                float avgR = (float) (linRSum / weightSum);
                float avgG = (float) (linGSum / weightSum);
                float avgB = (float) (linBSum / weightSum);
                float cov = (float) emitCount / (float) totalPixels;
                float opaqueRatio = opaqueCount > 0 ? ((float) emitCount / (float) opaqueCount) : 1.0f;
                return new SpriteEmitInfo(
                        true,
                        true,
                        opaqueRatio < 0.78f,
                        cov,
                        avgR, avgG, avgB,
                        linearRgbToSrgb24(avgR, avgG, avgB),
                        (float) minX / (float) width,
                        (float) minY / (float) height,
                        (float) (maxX + 1) / (float) width,
                        (float) (maxY + 1) / (float) height,
                        (short) maskBits,
                        (float) (weightSum / emitCount),
                        peakScore,
                        opaqueCount > 0 ? (float) (scoreSum / opaqueCount) : 0.0f
                );
            }
            return SpriteEmitInfo.NONE;
        }

        // Path B: Universal heuristic analysis (no LabPBR _s.png)
        int opaqueCount = 0;
        double sumScore = 0.0;
        double sumScoreSq = 0.0;
        float minScore = Float.MAX_VALUE;
        float maxScore = 0.0f;

        double allLinR = 0.0, allLinG = 0.0, allLinB = 0.0;
        int opMinX = width, opMaxX = -1, opMinY = height, opMaxY = -1;
        int opMaskBits = 0;

        for (int y = 0; y < height; y++) {
            int row = y * width;
            int cellY = Math.min(3, (y * 4) / height);
            for (int x = 0; x < width; x++) {
                int argb = argbPixels[row + x];
                int a = (argb >>> 24) & 0xFF;
                if (a < 32) {
                    continue;
                }
                float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
                float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
                float b = SRGB_TO_LINEAR[argb & 0xFF];
                float score = computeEmissiveScore(r, g, b);

                opaqueCount++;
                sumScore += score;
                sumScoreSq += (double) score * score;
                if (score < minScore) minScore = score;
                if (score > maxScore) maxScore = score;

                allLinR += r;
                allLinG += g;
                allLinB += b;
                if (x < opMinX) opMinX = x;
                if (x > opMaxX) opMaxX = x;
                if (y < opMinY) opMinY = y;
                if (y > opMaxY) opMaxY = y;
                int cellX = Math.min(3, (x * 4) / width);
                opMaskBits |= 1 << (cellY * 4 + cellX);
            }
        }

        if (opaqueCount == 0) {
            return SpriteEmitInfo.NONE;
        }

        float meanScore = (float) (sumScore / opaqueCount);
        float variance = (float) Math.max(0.0, (sumScoreSq / opaqueCount) - (double) meanScore * meanScore);
        float stdScore = (float) Math.sqrt(variance);

        // Detect distinct bright/saturated emitting islands (e.g., flame, hearth opening, indicator LED
        // on dark casing) while keeping uniformly luminous textures (glowstone, sea lantern, lamp) intact.
        boolean hasIslandContrast = maxScore > 0.14f
                && (maxScore - minScore) > 0.16f
                && stdScore > 0.075f;

        if (hasIslandContrast) {
            float threshold = Math.max(meanScore + 0.65f * stdScore, maxScore * 0.42f);
            int emitCount = 0;
            double emitScoreSum = 0.0;
            double emitWeightSum = 0.0;
            double linRSum = 0.0, linGSum = 0.0, linBSum = 0.0;
            int minX = width, maxX = -1, minY = height, maxY = -1;
            int maskBits = 0;

            for (int y = 0; y < height; y++) {
                int row = y * width;
                int cellY = Math.min(3, (y * 4) / height);
                for (int x = 0; x < width; x++) {
                    int argb = argbPixels[row + x];
                    int a = (argb >>> 24) & 0xFF;
                    if (a < 32) {
                        continue;
                    }
                    float r = SRGB_TO_LINEAR[(argb >>> 16) & 0xFF];
                    float g = SRGB_TO_LINEAR[(argb >>> 8) & 0xFF];
                    float b = SRGB_TO_LINEAR[argb & 0xFF];
                    float maxCh = Math.max(r, Math.max(g, b));
                    float score = computeEmissiveScore(r, g, b);
                    if (score >= threshold && maxCh >= 0.10f) {
                        float w = score;
                        emitCount++;
                        emitScoreSum += score;
                        emitWeightSum += w;
                        linRSum += r * w;
                        linGSum += g * w;
                        linBSum += b * w;
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                        int cellX = Math.min(3, (x * 4) / width);
                        maskBits |= 1 << (cellY * 4 + cellX);
                    }
                }
            }

            float emitRatio = (float) emitCount / (float) opaqueCount;
            float emitMeanScore = emitCount > 0 ? (float) (emitScoreSum / emitCount) : 0.0f;
            if (emitCount > 0 && emitRatio < 0.72f && emitMeanScore >= meanScore * 1.40f && emitWeightSum > 1e-6) {
                float avgR = (float) (linRSum / emitWeightSum);
                float avgG = (float) (linGSum / emitWeightSum);
                float avgB = (float) (linBSum / emitWeightSum);
                return new SpriteEmitInfo(
                        true,
                        false,
                        true,
                        (float) emitCount / (float) totalPixels,
                        avgR, avgG, avgB,
                        linearRgbToSrgb24(avgR, avgG, avgB),
                        (float) minX / (float) width,
                        (float) minY / (float) height,
                        (float) (maxX + 1) / (float) width,
                        (float) (maxY + 1) / (float) height,
                        (short) maskBits,
                        0.0f,
                        maxScore,
                        meanScore
                );
            }
        }

        // Uniformly luminous sprite (glowstone, sea lantern, redstone lamp, shroomlight, froglight, etc.)
        float avgR = (float) (allLinR / opaqueCount);
        float avgG = (float) (allLinG / opaqueCount);
        float avgB = (float) (allLinB / opaqueCount);
        float cov = (float) opaqueCount / (float) totalPixels;
        boolean alphaCropped = (opMinX > 0 || opMinY > 0 || opMaxX < width - 1 || opMaxY < height - 1);
        return new SpriteEmitInfo(
                true,
                false,
                alphaCropped && cov < 0.78f,
                cov,
                avgR, avgG, avgB,
                linearRgbToSrgb24(avgR, avgG, avgB),
                (float) opMinX / (float) width,
                (float) opMinY / (float) height,
                (float) (opMaxX + 1) / (float) width,
                (float) (opMaxY + 1) / (float) height,
                (short) opMaskBits,
                0.0f,
                maxScore,
                meanScore
        );
    }

    private static float computeEmissiveScore(float linR, float linG, float linB) {
        float lum = 0.2126f * linR + 0.7152f * linG + 0.0722f * linB;
        float maxC = Math.max(linR, Math.max(linG, linB));
        float minC = Math.min(linR, Math.min(linG, linB));
        float chroma = maxC - minC;
        return 0.55f * lum + 0.30f * maxC + 0.25f * chroma;
    }
}
