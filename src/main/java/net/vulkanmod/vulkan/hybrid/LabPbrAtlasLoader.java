package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import org.jetbrains.annotations.Nullable;

import java.io.InputStream;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Reload-safe LabPBR 1.3 companion texture loader ({@code *_s.png} and {@code *_n.png}) for
 * block/item/entity sprites.
 *
 * <p>LabPBR 1.3 channel conventions:
 * <ul>
 *   <li>{@code *_s.png}: R = perceptual smoothness {@code [0..255]}, G = F0 ({@code 0..229}) or
 *       metal ({@code 230..255}), B = porosity ({@code 0..64}) / subsurface scattering ({@code 65..255}),
 *       A = emissive ({@code 0..254} maps linearly to {@code [0..1]}, {@code 255} means non-emissive).</li>
 *   <li>{@code *_n.png}: R, G = tangent-space normal XY, B = ambient occlusion, A = heightmap.</li>
 * </ul>
 * Gracefully falls back to {@link LabPbrSpriteData#ABSENT} when no PBR resource pack is installed.</p>
 */
public final class LabPbrAtlasLoader {

    private static final ConcurrentHashMap<Identifier, LabPbrSpriteData> CACHE = new ConcurrentHashMap<>(512);
    private static final AtomicLong RELOAD_EPOCH = new AtomicLong(1L);

    private static volatile ResourceManager activeResourceManager;
    private static volatile boolean anySpecularMapsPresent;
    private static volatile boolean scannedPackPresence;

    private LabPbrAtlasLoader() {
    }

    /**
     * Immutable per-sprite LabPBR 1.3 summary and optional per-pixel emissive mask.
     */
    public static final class LabPbrSpriteData {
        public static final LabPbrSpriteData ABSENT = new LabPbrSpriteData(
                false, false, false,
                0.0f, 0.04f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 1.0f, 1.0f,
                (short) 0,
                0.0f, 1.0f, 1.0f,
                0, 0, null
        );

        public final boolean hasSpecularMap;
        public final boolean hasNormalMap;
        public final boolean hasEmissive;

        // Specular (_s.png) summary
        public final float avgSmoothness;
        public final float avgF0;
        public final float metallicFraction;
        public final float avgPorosity;
        public final float avgSss;

        // Emissive (alpha 0..254 in _s.png) summary
        public final float avgEmissive;
        public final float maxEmissive;
        public final float emissiveCoverage;
        public final float uMin;
        public final float vMin;
        public final float uMax;
        public final float vMax;
        public final short emitMask16;

        // Normal (_n.png) summary
        public final float normalVariance;
        public final float avgAo;
        public final float avgHeight;

        // Frame-0 dimensions & optional per-pixel LabPBR emissive values (0..254, 0 = non-emissive)
        public final int width;
        public final int height;
        @Nullable private final byte[] perPixelEmissive;

        public LabPbrSpriteData(
                boolean hasSpecularMap,
                boolean hasNormalMap,
                boolean hasEmissive,
                float avgSmoothness,
                float avgF0,
                float metallicFraction,
                float avgPorosity,
                float avgSss,
                float avgEmissive,
                float maxEmissive,
                float emissiveCoverage,
                float uMin,
                float vMin,
                float uMax,
                float vMax,
                short emitMask16,
                float normalVariance,
                float avgAo,
                float avgHeight,
                int width,
                int height,
                @Nullable byte[] perPixelEmissive
        ) {
            this.hasSpecularMap = hasSpecularMap;
            this.hasNormalMap = hasNormalMap;
            this.hasEmissive = hasEmissive;
            this.avgSmoothness = avgSmoothness;
            this.avgF0 = avgF0;
            this.metallicFraction = metallicFraction;
            this.avgPorosity = avgPorosity;
            this.avgSss = avgSss;
            this.avgEmissive = avgEmissive;
            this.maxEmissive = maxEmissive;
            this.emissiveCoverage = emissiveCoverage;
            this.uMin = uMin;
            this.vMin = vMin;
            this.uMax = uMax;
            this.vMax = vMax;
            this.emitMask16 = emitMask16;
            this.normalVariance = normalVariance;
            this.avgAo = avgAo;
            this.avgHeight = avgHeight;
            this.width = width;
            this.height = height;
            this.perPixelEmissive = perPixelEmissive;
        }

        /**
         * Samples the normalized LabPBR 1.3 emissive strength {@code [0..1]} at normalized sprite-local
         * UV {@code (u, v) in [0..1]^2}. Returns {@code 0.0f} when absent or non-emissive.
         */
        public float sampleEmissive(float u, float v) {
            byte[] mask = this.perPixelEmissive;
            if (!this.hasEmissive || mask == null || this.width <= 0 || this.height <= 0) {
                return 0.0f;
            }
            int x = Math.clamp((int) Math.floor(u * this.width), 0, this.width - 1);
            int y = Math.clamp((int) Math.floor(v * this.height), 0, this.height - 1);
            int raw = mask[y * this.width + x] & 0xFF;
            return raw * (1.0f / 254.0f);
        }

        /**
         * Samples the normalized LabPBR 1.3 emissive strength {@code [0..1]} at integer texel coords
         * of a diffuse sprite of size {@code (diffuseW, diffuseH)}, scaling cleanly when {@code _s.png}
         * has a different resolution than the diffuse texture.
         */
        public float sampleEmissiveAtDiffusePixel(int px, int py, int diffuseW, int diffuseH) {
            byte[] mask = this.perPixelEmissive;
            if (!this.hasEmissive || mask == null || this.width <= 0 || this.height <= 0
                    || diffuseW <= 0 || diffuseH <= 0) {
                return 0.0f;
            }
            int sx = (this.width == diffuseW) ? px : Math.min(this.width - 1, (px * this.width) / diffuseW);
            int sy = (this.height == diffuseH) ? py : Math.min(this.height - 1, (py * this.height) / diffuseH);
            if (sx < 0 || sy < 0 || sx >= this.width || sy >= this.height) {
                return 0.0f;
            }
            int raw = mask[sy * this.width + sx] & 0xFF;
            return raw * (1.0f / 254.0f);
        }

        public float avgLinearRoughness() {
            float r = 1.0f - Math.clamp(this.avgSmoothness, 0.0f, 1.0f);
            return r * r;
        }
    }

    /**
     * Hook invoked on resource pack reload to clear cached LabPBR & sprite emissive analyses and
     * re-detect whether any PBR {@code *_s.png} textures exist in the active packs.
     */
    public static void onResourceReload(@Nullable ResourceManager resourceManager) {
        activeResourceManager = resourceManager;
        CACHE.clear();
        scannedPackPresence = false;
        anySpecularMapsPresent = false;
        RELOAD_EPOCH.incrementAndGet();
        SpriteEmissiveAnalyzer.clearCache();
        VoxelBlockClassifier.clearCache();
        if (resourceManager != null) {
            detectSpecularPackPresence(resourceManager);
        }
    }

    public static void clearCache() {
        CACHE.clear();
        scannedPackPresence = false;
        anySpecularMapsPresent = false;
        RELOAD_EPOCH.incrementAndGet();
    }

    public static long getReloadEpoch() {
        return RELOAD_EPOCH.get();
    }

    /**
     * Fast lock-free check used by {@code BlockRenderer} to skip LabPBR lookups completely on
     * non-emissive blocks when no LabPBR resource pack is installed (zero hot-path overhead).
     */
    public static boolean hasAnySpecularMaps() {
        if (!scannedPackPresence) {
            ResourceManager rm = resolveResourceManager();
            if (rm != null) {
                detectSpecularPackPresence(rm);
            }
        }
        return anySpecularMapsPresent;
    }

    private static void detectSpecularPackPresence(ResourceManager rm) {
        boolean found = false;
        try {
            // Check block textures folder for any *_s.png companion file.
            var foundMap = rm.listResources("textures/block", id -> id.getPath().endsWith("_s.png"));
            found = foundMap != null && !foundMap.isEmpty();
        } catch (Throwable ignored) {
            found = false;
        }
        anySpecularMapsPresent = found;
        scannedPackPresence = true;
    }

    /**
     * Returns cached LabPBR 1.3 data for a {@link TextureAtlasSprite}, loading and decoding
     * optional {@code *_s.png} and {@code *_n.png} companion textures at most once per reload.
     */
    public static LabPbrSpriteData get(@Nullable TextureAtlasSprite sprite) {
        if (sprite == null) {
            return LabPbrSpriteData.ABSENT;
        }
        SpriteContents contents = sprite.contents();
        if (contents == null) {
            return LabPbrSpriteData.ABSENT;
        }
        return get(contents.name(), contents.width(), contents.height());
    }

    /**
     * Returns cached LabPBR 1.3 data for a sprite {@link Identifier} (e.g. {@code minecraft:block/redstone_lamp_on}).
     */
    public static LabPbrSpriteData get(@Nullable Identifier spriteId) {
        return get(spriteId, 0, 0);
    }

    /**
     * Returns cached LabPBR 1.3 data for a sprite {@link Identifier} with optional frame-0 target dimensions
     * (used to crop animated sprite strips cleanly to frame 0).
     */
    public static LabPbrSpriteData get(@Nullable Identifier spriteId, int expectedFrameW, int expectedFrameH) {
        if (spriteId == null) {
            return LabPbrSpriteData.ABSENT;
        }
        LabPbrSpriteData cached = CACHE.get(spriteId);
        if (cached != null) {
            return cached;
        }
        ResourceManager rm = resolveResourceManager();
        if (rm == null) {
            return LabPbrSpriteData.ABSENT;
        }
        LabPbrSpriteData loaded = loadFromResourceManager(rm, spriteId, expectedFrameW, expectedFrameH);
        LabPbrSpriteData existing = CACHE.putIfAbsent(spriteId, loaded);
        return existing != null ? existing : loaded;
    }

    /**
     * Fast helper: returns {@code true} iff {@code sprite} has a loaded LabPBR {@code _s.png}
     * containing at least one emissive pixel ({@code alpha in [1..254]}).
     */
    public static boolean hasSpriteEmissive(@Nullable TextureAtlasSprite sprite) {
        if (sprite == null || !hasAnySpecularMaps()) {
            return false;
        }
        return get(sprite).hasEmissive;
    }

    /**
     * Builds the companion texture resource path for a sprite {@link Identifier}.
     * Handles both bare sprite names ({@code block/glowstone}) and full texture paths
     * ({@code textures/block/glowstone.png}).
     */
    public static Identifier buildCompanionTextureId(Identifier spriteId, String suffix) {
        String path = spriteId.getPath();
        if (path.endsWith(".png")) {
            path = path.substring(0, path.length() - 4);
        }
        if (!path.startsWith("textures/")) {
            path = "textures/" + path;
        }
        return Identifier.fromNamespaceAndPath(spriteId.getNamespace(), path + suffix + ".png");
    }

    /**
     * Pure-static LabPBR 1.3 {@code _s.png} decoder operating on ARGB ({@code 0xAARRGGBB}) pixels
     * (exact output format of MC 1.21.11 {@link NativeImage#getPixel(int, int)}).
     */
    public static LabPbrSpriteData decodeSpecularPixels(int[] argbPixels, int width, int height) {
        return decodeCombinedPixels(argbPixels, width, height, null, 0, 0);
    }

    /**
     * Pure-static combined LabPBR 1.3 {@code _s.png} + {@code _n.png} decoder operating on ARGB
     * ({@code 0xAARRGGBB}) pixel arrays. Safe to invoke from headless JUnit tests.
     */
    public static LabPbrSpriteData decodeCombinedPixels(
            @Nullable int[] specArgb, int specW, int specH,
            @Nullable int[] normArgb, int normW, int normH
    ) {
        boolean hasSpec = specArgb != null && specW > 0 && specH > 0 && specArgb.length >= specW * specH;
        boolean hasNorm = normArgb != null && normW > 0 && normH > 0 && normArgb.length >= normW * normH;
        if (!hasSpec && !hasNorm) {
            return LabPbrSpriteData.ABSENT;
        }

        float avgSmoothness = 0.0f;
        float avgF0 = 0.04f;
        float metallicFraction = 0.0f;
        float avgPorosity = 0.0f;
        float avgSss = 0.0f;

        boolean hasEmissive = false;
        float avgEmissive = 0.0f;
        float maxEmissive = 0.0f;
        float emissiveCoverage = 0.0f;
        float uMin = 0.0f, vMin = 0.0f, uMax = 1.0f, vMax = 1.0f;
        short emitMask16 = 0;
        byte[] perPixelEmissive = null;

        if (hasSpec) {
            int total = specW * specH;
            double sumSmooth = 0.0;
            double sumF0 = 0.0;
            int dielectricCount = 0;
            int metalCount = 0;
            double sumPorosity = 0.0;
            int porosityCount = 0;
            double sumSss = 0.0;
            int sssCount = 0;

            int emitCount = 0;
            double sumEmit = 0.0;
            int maxEmitRaw = 0;
            int minEx = specW, maxEx = -1, minEy = specH, maxEy = -1;
            int maskBits = 0;
            byte[] emitBytes = new byte[total];

            for (int y = 0; y < specH; y++) {
                int rowOff = y * specW;
                int cellY = Math.min(3, (y * 4) / specH);
                for (int x = 0; x < specW; x++) {
                    int argb = specArgb[rowOff + x];
                    int a = (argb >>> 24) & 0xFF;
                    int r = (argb >>> 16) & 0xFF;
                    int g = (argb >>> 8) & 0xFF;
                    int b = argb & 0xFF;

                    sumSmooth += r * (1.0 / 255.0);
                    if (g >= 230) {
                        metalCount++;
                    } else {
                        sumF0 += g * (1.0 / 255.0);
                        dielectricCount++;
                    }
                    if (b <= 64) {
                        sumPorosity += b * (1.0 / 64.0);
                        porosityCount++;
                    } else {
                        sumSss += (b - 65) * (1.0 / 190.0);
                        sssCount++;
                    }

                    // LabPBR 1.3 spec: A == 255 means NO emission; A in 1..254 is linear emissive (A / 254).
                    // A == 0 is also zero emission.
                    if (a > 0 && a < 255) {
                        emitBytes[rowOff + x] = (byte) a;
                        emitCount++;
                        sumEmit += a * (1.0 / 254.0);
                        if (a > maxEmitRaw) {
                            maxEmitRaw = a;
                        }
                        if (x < minEx) minEx = x;
                        if (x > maxEx) maxEx = x;
                        if (y < minEy) minEy = y;
                        if (y > maxEy) maxEy = y;
                        int cellX = Math.min(3, (x * 4) / specW);
                        maskBits |= 1 << (cellY * 4 + cellX);
                    }
                }
            }

            avgSmoothness = (float) (sumSmooth / total);
            metallicFraction = (float) metalCount / (float) total;
            avgF0 = dielectricCount > 0 ? Math.clamp((float) (sumF0 / dielectricCount), 0.0f, 1.0f) : 0.04f;
            avgPorosity = porosityCount > 0 ? (float) (sumPorosity / porosityCount) : 0.0f;
            avgSss = sssCount > 0 ? (float) (sumSss / sssCount) : 0.0f;

            if (emitCount > 0) {
                hasEmissive = true;
                avgEmissive = (float) (sumEmit / emitCount);
                maxEmissive = maxEmitRaw * (1.0f / 254.0f);
                emissiveCoverage = (float) emitCount / (float) total;
                uMin = (float) minEx / (float) specW;
                vMin = (float) minEy / (float) specH;
                uMax = (float) (maxEx + 1) / (float) specW;
                vMax = (float) (maxEy + 1) / (float) specH;
                emitMask16 = (short) maskBits;
                perPixelEmissive = emitBytes;
            }
        }

        float normalVariance = 0.0f;
        float avgAo = 1.0f;
        float avgHeight = 1.0f;
        if (hasNorm) {
            int total = normW * normH;
            double sumNx = 0.0, sumNy = 0.0;
            double sumNx2 = 0.0, sumNy2 = 0.0;
            double sumAo = 0.0;
            double sumH = 0.0;
            for (int i = 0; i < total; i++) {
                int argb = normArgb[i];
                int a = (argb >>> 24) & 0xFF;
                int r = (argb >>> 16) & 0xFF;
                int g = (argb >>> 8) & 0xFF;
                int b = argb & 0xFF;
                double nx = r * (2.0 / 255.0) - 1.0;
                double ny = g * (2.0 / 255.0) - 1.0;
                sumNx += nx;
                sumNy += ny;
                sumNx2 += nx * nx;
                sumNy2 += ny * ny;
                sumAo += b * (1.0 / 255.0);
                sumH += a * (1.0 / 255.0);
            }
            double meanNx = sumNx / total;
            double meanNy = sumNy / total;
            double var = Math.max(0.0, (sumNx2 / total - meanNx * meanNx) + (sumNy2 / total - meanNy * meanNy));
            normalVariance = (float) var;
            avgAo = (float) (sumAo / total);
            avgHeight = (float) (sumH / total);
        }

        return new LabPbrSpriteData(
                hasSpec, hasNorm, hasEmissive,
                avgSmoothness, avgF0, metallicFraction, avgPorosity, avgSss,
                avgEmissive, maxEmissive, emissiveCoverage,
                uMin, vMin, uMax, vMax, emitMask16,
                normalVariance, avgAo, avgHeight,
                hasSpec ? specW : normW,
                hasSpec ? specH : normH,
                perPixelEmissive
        );
    }

    private static LabPbrSpriteData loadFromResourceManager(
            ResourceManager rm,
            Identifier spriteId,
            int expectedFrameW,
            int expectedFrameH
    ) {
        int[] specPixels = null;
        int specW = 0, specH = 0;
        int[] normPixels = null;
        int normW = 0, normH = 0;

        Identifier specId = buildCompanionTextureId(spriteId, "_s");
        DecodedFrame specFrame = readFrame0Argb(rm, specId, expectedFrameW, expectedFrameH);
        if (specFrame != null) {
            specPixels = specFrame.argb;
            specW = specFrame.width;
            specH = specFrame.height;
            anySpecularMapsPresent = true;
        }

        Identifier normId = buildCompanionTextureId(spriteId, "_n");
        DecodedFrame normFrame = readFrame0Argb(rm, normId, expectedFrameW, expectedFrameH);
        if (normFrame != null) {
            normPixels = normFrame.argb;
            normW = normFrame.width;
            normH = normFrame.height;
        }

        if (specPixels == null && normPixels == null) {
            return LabPbrSpriteData.ABSENT;
        }
        return decodeCombinedPixels(specPixels, specW, specH, normPixels, normW, normH);
    }

    static final class DecodedFrame {
        final int[] argb;
        final int width;
        final int height;

        DecodedFrame(int[] argb, int width, int height) {
            this.argb = argb;
            this.width = width;
            this.height = height;
        }
    }

    @Nullable
    static DecodedFrame readFrame0Argb(
            ResourceManager rm,
            Identifier textureId,
            int expectedFrameW,
            int expectedFrameH
    ) {
        try {
            Optional<Resource> opt = rm.getResource(textureId);
            if (opt.isEmpty()) {
                return null;
            }
            try (InputStream is = opt.get().open();
                 NativeImage img = NativeImage.read(is)) {
                int imgW = img.getWidth();
                int imgH = img.getHeight();
                if (imgW <= 0 || imgH <= 0) {
                    return null;
                }
                int frameH = imgH;
                if (expectedFrameW > 0 && expectedFrameH > 0) {
                    // Scale expected aspect ratio cleanly for animated strips (e.g. 16x512 -> 16x16, or 64x2048 -> 64x64)
                    int scaledH = (int) Math.round((double) imgW * expectedFrameH / expectedFrameW);
                    if (scaledH > 0 && scaledH < imgH) {
                        frameH = scaledH;
                    }
                } else if (imgH > imgW && (imgH % imgW) == 0) {
                    // Heuristic animated square strip fallback when frame size isn't provided
                    frameH = imgW;
                }
                int[] pixels = new int[imgW * frameH];
                for (int y = 0; y < frameH; y++) {
                    int row = y * imgW;
                    for (int x = 0; x < imgW; x++) {
                        pixels[row + x] = img.getPixel(x, y);
                    }
                }
                return new DecodedFrame(pixels, imgW, frameH);
            }
        } catch (Throwable ignored) {
            return null;
        }
    }

    @Nullable
    static ResourceManager resolveResourceManager() {
        ResourceManager rm = activeResourceManager;
        if (rm != null) {
            return rm;
        }
        try {
            Minecraft mc = Minecraft.getInstance();
            if (mc != null) {
                rm = mc.getResourceManager();
                if (rm != null) {
                    activeResourceManager = rm;
                }
                return rm;
            }
        } catch (Throwable ignored) {
        }
        return null;
    }
}
