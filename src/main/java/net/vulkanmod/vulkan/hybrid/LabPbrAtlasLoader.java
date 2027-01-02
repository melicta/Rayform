package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.platform.NativeImage;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.SpriteContents;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.vulkan.memory.buffer.StagingBuffer;
import net.vulkanmod.vulkan.texture.ImageUtil;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfoKHR;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkImageMemoryBarrier2KHR;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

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

    /**
     * LabPBR 1.3 canonical hardcoded metal spectral F0 values (linear RGB) for G bytes {@code 230..237}:
     * Iron (230), Gold (231), Aluminum (232), Chrome (233), Copper (234), Lead (235), Platinum (236), Silver (237).
     */
    public static final float[][] HARDCODED_METAL_F0 = new float[][]{
            {0.562f, 0.565f, 0.578f}, // 230: Iron (Fe)
            {1.000f, 0.782f, 0.344f}, // 231: Gold (Au)
            {0.913f, 0.922f, 0.924f}, // 232: Aluminum (Al)
            {0.550f, 0.556f, 0.554f}, // 233: Chrome (Cr)
            {0.955f, 0.638f, 0.538f}, // 234: Copper (Cu)
            {0.632f, 0.626f, 0.641f}, // 235: Lead (Pb)
            {0.673f, 0.637f, 0.585f}, // 236: Platinum (Pt)
            {0.972f, 0.960f, 0.915f}  // 237: Silver (Ag)
    };

    private static final int DEFAULT_MAT_ROUGH_BYTE = 200; // ~0.784 linear roughness
    private static final int DEFAULT_MAT_F0_BYTE = 10;     // ~0.039 dielectric F0
    private static final int DEFAULT_MAT_POROSITY_BYTE = 54; // ~0.844 porosity

    private static volatile ResourceManager activeResourceManager;
    private static volatile boolean anySpecularMapsPresent;
    private static volatile boolean scannedPackPresence;

    // Render-thread GPU block material atlas state (uMaterialAtlas, 1:1 UV with TextureAtlas.LOCATION_BLOCKS)
    private static VulkanImage defaultMaterialAtlas;
    private static VulkanImage materialAtlasImage;
    private static long builtAtlasEpoch = -1L;
    private static long builtAtlasVkId = 0L;
    private static int builtAtlasW = 0;
    private static int builtAtlasH = 0;
    private static volatile boolean materialAtlasDirty = true;

    private LabPbrAtlasLoader() {
    }

    /**
     * Synthesized per-sprite vanilla PBR material defaults (used when no LabPBR {@code _s.png} exists).
     */
    public record VanillaBlockMaterial(int roughByte, int labPbrGByte, int porSssByte, boolean knownEmissive) {
    }

    /**
     * Returns the LabPBR 1.3 linear RGB F0 for a hardcoded metal byte {@code gByte in [230..237]},
     * or {@code null} for dielectrics ({@code < 230}) and custom/albedo metals ({@code 238..255}).
     */
    @Nullable
    public static float[] getLabPbrHardcodedMetalF0(int gByte) {
        if (gByte >= 230 && gByte <= 237) {
            return HARDCODED_METAL_F0[gByte - 230];
        }
        return null;
    }

    /**
     * Immutable per-sprite LabPBR 1.3 summary and optional per-pixel emissive mask.
     */
    public static final class LabPbrSpriteData {
        public static final LabPbrSpriteData ABSENT = new LabPbrSpriteData(
                false, false, false,
                0.0f, 1.0f, 0.04f, 0.0f, 0, 0.0f, 0.0f,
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
        /** Exact mean linear roughness {@code E[(1 - smooth)^2]} (avoids Jensen's inequality error). */
        public final float avgLinearRoughness;
        public final float avgF0;
        public final float metallicFraction;
        /** Dominant LabPBR 1.3 metal byte ({@code 230..255}) when metallic pixels exist, else {@code 0}. */
        public final int dominantMetalId;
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
            this(
                    hasSpecularMap, hasNormalMap, hasEmissive,
                    avgSmoothness,
                    (1.0f - Math.clamp(avgSmoothness, 0.0f, 1.0f)) * (1.0f - Math.clamp(avgSmoothness, 0.0f, 1.0f)),
                    avgF0, metallicFraction, metallicFraction > 0.0f ? 255 : 0, avgPorosity, avgSss,
                    avgEmissive, maxEmissive, emissiveCoverage,
                    uMin, vMin, uMax, vMax, emitMask16,
                    normalVariance, avgAo, avgHeight,
                    width, height, perPixelEmissive
            );
        }

        public LabPbrSpriteData(
                boolean hasSpecularMap,
                boolean hasNormalMap,
                boolean hasEmissive,
                float avgSmoothness,
                float avgLinearRoughness,
                float avgF0,
                float metallicFraction,
                int dominantMetalId,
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
            this.avgLinearRoughness = avgLinearRoughness;
            this.avgF0 = avgF0;
            this.metallicFraction = metallicFraction;
            this.dominantMetalId = dominantMetalId;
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

        /**
         * Returns exact mean linear roughness {@code E[(1 - smooth)^2]} computed per texel.
         */
        public float avgLinearRoughness() {
            return this.avgLinearRoughness;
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
        materialAtlasDirty = true;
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
        materialAtlasDirty = true;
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
        float avgLinearRoughness = 1.0f;
        float avgF0 = 0.04f;
        float metallicFraction = 0.0f;
        int dominantMetalId = 0;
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
            double sumLinRough = 0.0;
            double sumF0 = 0.0;
            int dielectricCount = 0;
            int metalCount = 0;
            int[] metalHistogram = new int[26]; // G in [230..255]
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

                    double smooth = r * (1.0 / 255.0);
                    double oneMinusS = 1.0 - smooth;
                    sumSmooth += smooth;
                    sumLinRough += oneMinusS * oneMinusS;
                    if (g >= 230) {
                        metalCount++;
                        metalHistogram[g - 230]++;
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
            avgLinearRoughness = Math.clamp((float) (sumLinRough / total), 0.0f, 1.0f);
            metallicFraction = (float) metalCount / (float) total;
            if (metalCount > 0) {
                int bestCount = 0;
                int bestIdx = 25;
                for (int i = 0; i < metalHistogram.length; i++) {
                    if (metalHistogram[i] > bestCount) {
                        bestCount = metalHistogram[i];
                        bestIdx = i;
                    }
                }
                dominantMetalId = 230 + bestIdx;
            }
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
                avgSmoothness, avgLinearRoughness, avgF0, metallicFraction, dominantMetalId, avgPorosity, avgSss,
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

    /**
     * Synthesizes physically grounded vanilla PBR defaults for a block sprite path (e.g. {@code block/iron_block})
     * when no LabPBR 1.3 {@code *_s.png} companion texture is provided by the active resource pack.
     *
     * <p>Output channel packing matches {@code uMaterialAtlas} ({@code R8G8B8A8_UNORM}):
     * {@code R = linearRoughness * 255}, {@code G = LabPBR F0/metal byte (0..255)},
     * {@code B = LabPBR porosity (0..64) / SSS (65..255)}.</p>
     */
    public static VanillaBlockMaterial classifyVanillaBlockMaterial(@Nullable String spritePath) {
        if (spritePath == null || spritePath.isEmpty()) {
            return new VanillaBlockMaterial(DEFAULT_MAT_ROUGH_BYTE, DEFAULT_MAT_F0_BYTE, DEFAULT_MAT_POROSITY_BYTE, false);
        }
        String p = spritePath.toLowerCase(Locale.ROOT);
        int slash = p.lastIndexOf('/');
        String name = (slash >= 0) ? p.substring(slash + 1) : p;
        if (name.endsWith(".png")) {
            name = name.substring(0, name.length() - 4);
        }

        boolean knownEmissive = isKnownVanillaEmissiveSprite(name);

        // 1. Vanilla Metals (LabPBR 1.3 hardcoded metal IDs 230..237 + custom 255)
        if (name.equals("iron_block")) {
            return new VanillaBlockMaterial(36, 230, 15, knownEmissive); // Fe, r=0.14
        }
        if (name.equals("raw_iron_block") || name.equals("iron_bars") || name.startsWith("iron_door")
                || name.equals("iron_trapdoor") || name.contains("anvil") || name.startsWith("cauldron")
                || name.startsWith("hopper") || name.equals("chain") || name.equals("heavy_weighted_pressure_plate")
                || name.startsWith("rail") || name.startsWith("powered_rail")
                || name.startsWith("detector_rail") || name.startsWith("activator_rail")
                || name.equals("piston_top") || name.equals("piston_top_sticky")) {
            return new VanillaBlockMaterial(71, 230, 15, knownEmissive); // Fe hardware, r=0.28
        }
        if (name.equals("gold_block") || name.equals("light_weighted_pressure_plate")) {
            return new VanillaBlockMaterial(31, 231, 15, knownEmissive); // Au, r=0.12
        }
        if (name.equals("raw_gold_block") || name.startsWith("bell")) {
            return new VanillaBlockMaterial(61, 231, 15, knownEmissive); // Au raw/bell, r=0.24
        }
        if (name.contains("copper") && !name.contains("ore")) {
            if (name.contains("oxidized_")) {
                return new VanillaBlockMaterial(189, 12, 48, knownEmissive); // Verdigris patina dielectric
            }
            if (name.contains("weathered_")) {
                return new VanillaBlockMaterial(143, 234, 32, knownEmissive); // Weathered Cu, r=0.56
            }
            if (name.contains("exposed_")) {
                return new VanillaBlockMaterial(87, 234, 20, knownEmissive); // Exposed Cu, r=0.34
            }
            return new VanillaBlockMaterial(41, 234, 15, knownEmissive); // Clean Cu, r=0.16
        }
        if (name.equals("lightning_rod") || name.equals("lightning_rod_on")) {
            return new VanillaBlockMaterial(41, 234, 15, knownEmissive); // Cu
        }
        if (name.equals("netherite_block") || name.startsWith("lodestone")) {
            return new VanillaBlockMaterial(51, 255, 15, knownEmissive); // Dark alloy (albedo metal), r=0.20
        }

        // 2. Gems, Crystals, Obsidian, Ice, Glass, Water
        if (name.equals("diamond_block")) {
            return new VanillaBlockMaterial(31, 43, 10, knownEmissive); // Diamond F0=0.17, r=0.12
        }
        if (name.equals("emerald_block")) {
            return new VanillaBlockMaterial(41, 20, 10, knownEmissive); // Emerald F0=0.078, r=0.16
        }
        if (name.contains("amethyst")) {
            return new VanillaBlockMaterial(46, 16, 12, knownEmissive); // Crystal, r=0.18
        }
        if (name.equals("lapis_block") || name.equals("redstone_block")) {
            return new VanillaBlockMaterial(82, 14, 16, knownEmissive); // Polished mineral, r=0.32
        }
        if (name.equals("obsidian") || name.equals("crying_obsidian") || name.startsWith("respawn_anchor")) {
            return new VanillaBlockMaterial(46, 14, 12, knownEmissive); // Volcanic glass, r=0.18
        }
        if (name.equals("water_still") || name.equals("water_flow")) {
            return new VanillaBlockMaterial(10, 5, 0, false); // Water F0=0.02
        }
        if (name.equals("ice") || name.startsWith("frosted_ice")) {
            return new VanillaBlockMaterial(56, 5, 10, false); // Glacial ice F0=0.02, r=0.22
        }
        if (name.equals("packed_ice") || name.equals("blue_ice")) {
            return new VanillaBlockMaterial(56, 8, 12, false); // Dense ice, r=0.22
        }
        if (name.contains("glass")) {
            return new VanillaBlockMaterial(15, 10, 0, false); // Glass F0=0.04, r=0.06
        }
        if (name.equals("slime_block") || name.startsWith("honey_block")) {
            return new VanillaBlockMaterial(36, 10, 96, false); // Gel r=0.14 + SSS
        }

        // 3. Polished Stone, Ceramics, Quartz, Smooth Masonry
        if (name.startsWith("polished_") || name.contains("glazed_terracotta") || name.startsWith("quartz_")
                || name.equals("beacon") || name.equals("sea_lantern")) {
            return new VanillaBlockMaterial(61, 13, 16, knownEmissive); // Polished r=0.24, porosity 0.25
        }
        if (name.startsWith("smooth_") || name.endsWith("_bricks") || name.endsWith("_tiles")
                || name.startsWith("purpur_") || name.startsWith("chiseled_") || name.startsWith("prismarine")) {
            return new VanillaBlockMaterial(148, 11, 42, knownEmissive); // Dressed stone r=0.58
        }

        // 4. Vegetation / Foliage / Leaves (LabPBR SSS B >= 65)
        if (name.contains("leaves") || name.contains("grass") || name.contains("fern")
                || name.contains("vine") || name.contains("sapling") || name.contains("flower")
                || name.contains("tulip") || name.contains("orchid") || name.contains("poppy")
                || name.contains("dandelion") || name.contains("moss") || name.contains("azalea")
                || name.contains("kelp") || name.contains("seagrass") || name.contains("petals")
                || name.contains("lily_pad") || name.contains("sugar_cane") || name.contains("bamboo")
                || name.contains("wheat") || name.contains("carrots") || name.contains("potatoes")
                || name.contains("beetroots") || name.contains("mushroom") || name.contains("roots")
                || name.contains("sprouts") || name.contains("fungus") || name.contains("wart_block")) {
            return new VanillaBlockMaterial(184, 10, 145, knownEmissive); // Foliage r=0.72, SSS=0.42
        }

        // 5. Snow, Wool, Soil, Sand, Wood, Default Matte Stone
        if (name.contains("snow")) {
            return new VanillaBlockMaterial(194, 8, 120, false); // Snow r=0.76, subtle SSS
        }
        if (name.contains("wool") || name.contains("carpet") || name.contains("hay_block") || name.contains("sponge")) {
            return new VanillaBlockMaterial(235, 8, 64, false); // High-roughness porous fabric r=0.92
        }
        if (name.contains("sand") || name.contains("gravel") || name.contains("dirt") || name.contains("mud")
                || name.contains("clay") || name.contains("soul_soil") || name.contains("podzol")
                || name.contains("mycelium") || name.contains("farmland")) {
            return new VanillaBlockMaterial(224, 9, 60, false); // Granular porous soil r=0.88
        }
        if (name.contains("planks") || name.contains("log") || name.contains("wood") || name.contains("stem")
                || name.contains("hyphae") || name.contains("barrel") || name.contains("bookshelf")
                || name.contains("crafting_table") || name.contains("door") || name.contains("trapdoor")) {
            return new VanillaBlockMaterial(199, 10, 52, knownEmissive); // Timber r=0.78
        }

        return new VanillaBlockMaterial(209, 10, DEFAULT_MAT_POROSITY_BYTE, knownEmissive);
    }

    private static boolean isKnownVanillaEmissiveSprite(String name) {
        // Animated vanilla lava_still / lava_flow are intentionally omitted here so uMaterialAtlas.a
        // stays 0 when no explicit LabPBR _s.png is present, letting terrain_gbuffer*.fsh evaluate
        // the live animated molten blackbody curve instead of a frame-0 baked mask.
        return name.equals("glowstone")
                || name.equals("sea_lantern")
                || name.equals("shroomlight")
                || name.contains("froglight")
                || name.equals("redstone_lamp_on")
                || name.startsWith("fire_")
                || name.startsWith("soul_fire_")
                || name.equals("torch")
                || name.equals("soul_torch")
                || name.equals("redstone_torch")
                || name.equals("lantern")
                || name.equals("soul_lantern")
                || name.equals("campfire_log_lit")
                || name.equals("soul_campfire_log_lit")
                || name.equals("campfire_fire")
                || name.equals("soul_campfire_fire")
                || name.equals("magma")
                || name.equals("crying_obsidian")
                || name.startsWith("respawn_anchor_top")
                || name.equals("furnace_front_on")
                || name.equals("blast_furnace_front_on")
                || name.equals("smoker_front_on")
                || name.equals("jack_o_lantern")
                || name.equals("redstone_ore")
                || name.equals("deepslate_redstone_ore")
                || name.startsWith("sculk_catalyst")
                || name.startsWith("sculk_sensor")
                || name.startsWith("sculk_shrieker")
                || name.contains("copper_bulb_lit")
                || name.startsWith("cave_vines_lit")
                || name.equals("glow_lichen")
                || name.equals("sea_pickle")
                || name.equals("amethyst_cluster")
                || name.equals("nether_portal")
                || name.equals("beacon")
                || name.equals("end_rod")
                || name.equals("conduit");
    }

    /**
     * Returns the current GPU block material atlas ({@code VK_FORMAT_R8G8B8A8_UNORM}, 1:1 UV with
     * {@link TextureAtlas#LOCATION_BLOCKS}), falling back cleanly to the 1x1 default material image
     * (always in {@code SHADER_READ_ONLY_OPTIMAL}) during startup or headless frames.
     *
     * <p>Exposed publicly so {@code terrain_gbuffer*.fsh}, {@code terrain_translucent.fsh}, and
     * downstream RT hit-fetch passes can bind the exact same {@code uMaterialAtlas}.</p>
     */
    public static VulkanImage getMaterialAtlasImage() {
        if (materialAtlasImage != null) {
            return materialAtlasImage;
        }
        if (defaultMaterialAtlas != null) {
            return defaultMaterialAtlas;
        }
        return SharedDummyResources.getBlack2D();
    }

    /**
     * Render-thread hook (must be called OUTSIDE active render passes, e.g. at the start of
     * {@code HybridWorldRenderer.beginShadowAndGbuffer}) that ensures the 1x1 fallback is uploaded
     * and lazily builds/uploads the full block {@code uMaterialAtlas} once per resource reload or
     * block atlas resize. Steady-state frames execute an O(1) fast-path check with zero allocations.
     */
    public static void ensureMaterialAtlasUploaded(@Nullable VkCommandBuffer cmd) {
        if (cmd == null) {
            return;
        }
        ensureDefaultMaterialAtlas(cmd);

        Minecraft mc = Minecraft.getInstance();
        if (mc == null || mc.getTextureManager() == null) {
            return;
        }
        TextureManager texMgr = mc.getTextureManager();
        AbstractTexture abstractTex = texMgr.getTexture(TextureAtlas.LOCATION_BLOCKS);
        if (!(abstractTex instanceof TextureAtlas blockAtlas)) {
            return;
        }
        var texView = blockAtlas.getTextureView();
        if (texView == null || !(texView.texture() instanceof VkGpuTexture gpuTex)) {
            return;
        }
        VulkanImage blockAtlasImg = gpuTex.getVulkanImage();
        if (blockAtlasImg == null || blockAtlasImg.width <= 1 || blockAtlasImg.height <= 1) {
            return;
        }

        long currEpoch = RELOAD_EPOCH.get();
        long currVkId = blockAtlasImg.getId();
        int atlasW = blockAtlasImg.width;
        int atlasH = blockAtlasImg.height;
        if (!materialAtlasDirty
                && materialAtlasImage != null
                && builtAtlasEpoch == currEpoch
                && builtAtlasVkId == currVkId
                && builtAtlasW == atlasW
                && builtAtlasH == atlasH) {
            return;
        }

        ResourceManager rm = resolveResourceManager();
        if (rm == null) {
            return;
        }

        try {
            byte[] rgba = synthesizeMaterialAtlasPixels(blockAtlas, rm, atlasW, atlasH);
            int maxDimMips = 32 - Integer.numberOfLeadingZeros(Math.max(1, Math.min(atlasW, atlasH)));
            int mipLevels = Math.min(5, Math.max(1, maxDimMips));
            VulkanImage newAtlas = VulkanImage.builder(atlasW, atlasH)
                    .setName("Hybrid BlockMaterialAtlas")
                    .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                    .setMipLevels(mipLevels)
                    .setUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                    .setLinearFiltering(false)
                    .setClamp(true)
                    .createVulkanImage();
            uploadRgba8ImageMipmapped(cmd, newAtlas, rgba, atlasW, atlasH, mipLevels);

            materialAtlasImage = HybridResourceUtil.freeImage(materialAtlasImage);
            materialAtlasImage = newAtlas;
            builtAtlasEpoch = currEpoch;
            builtAtlasVkId = currVkId;
            builtAtlasW = atlasW;
            builtAtlasH = atlasH;
            materialAtlasDirty = false;
        } catch (Throwable t) {
            Initializer.LOGGER.warn("[LabPbrAtlasLoader] Failed to synthesize block uMaterialAtlas ({}x{}): {}",
                    atlasW, atlasH, t.toString());
            materialAtlasDirty = false;
        }
    }

    /**
     * Frees GPU resources owned by {@link LabPbrAtlasLoader} (called on hybrid renderer cleanup / toggle).
     */
    public static void cleanUpGpuResources() {
        materialAtlasImage = HybridResourceUtil.freeImage(materialAtlasImage);
        defaultMaterialAtlas = HybridResourceUtil.freeImage(defaultMaterialAtlas);
        builtAtlasEpoch = -1L;
        builtAtlasVkId = 0L;
        builtAtlasW = 0;
        builtAtlasH = 0;
        materialAtlasDirty = true;
    }

    private static void ensureDefaultMaterialAtlas(VkCommandBuffer cmd) {
        if (defaultMaterialAtlas != null) {
            return;
        }
        VulkanImage fallback = VulkanImage.builder(1, 1)
                .setName("Hybrid DefaultMaterialAtlas1x1")
                .setFormat(VK_FORMAT_R8G8B8A8_UNORM)
                .setUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        byte[] pixel = new byte[]{
                (byte) DEFAULT_MAT_ROUGH_BYTE,
                (byte) DEFAULT_MAT_F0_BYTE,
                (byte) DEFAULT_MAT_POROSITY_BYTE,
                0
        };
        uploadRgba8Image(cmd, fallback, pixel, 1, 1);
        defaultMaterialAtlas = fallback;
    }

    private static byte[] synthesizeMaterialAtlasPixels(
            TextureAtlas blockAtlas,
            ResourceManager rm,
            int atlasW,
            int atlasH
    ) {
        int totalPixels = atlasW * atlasH;
        byte[] rgba = new byte[totalPixels * 4];
        for (int i = 0; i < totalPixels; i++) {
            int o = i * 4;
            rgba[o] = (byte) DEFAULT_MAT_ROUGH_BYTE;
            rgba[o + 1] = (byte) DEFAULT_MAT_F0_BYTE;
            rgba[o + 2] = (byte) DEFAULT_MAT_POROSITY_BYTE;
            rgba[o + 3] = 0;
        }

        boolean packHasSpec = hasAnySpecularMaps();
        TextureAtlasSprite missing = blockAtlas.missingSprite();
        Map<Identifier, Resource> blockTextures = rm.listResources(
                "textures/block",
                id -> {
                    String path = id.getPath();
                    return path.endsWith(".png") && !path.endsWith("_s.png") && !path.endsWith("_n.png");
                }
        );

        for (Identifier resId : blockTextures.keySet()) {
            String path = resId.getPath();
            if (!path.startsWith("textures/") || !path.endsWith(".png")) {
                continue;
            }
            String spritePath = path.substring("textures/".length(), path.length() - 4);
            Identifier spriteId = Identifier.fromNamespaceAndPath(resId.getNamespace(), spritePath);
            TextureAtlasSprite sprite = blockAtlas.getSprite(spriteId);
            if (sprite == null || sprite == missing) {
                continue;
            }
            SpriteContents contents = sprite.contents();
            if (contents == null) {
                continue;
            }
            int x0 = sprite.getX();
            int y0 = sprite.getY();
            int sw = contents.width();
            int sh = contents.height();
            if (sw <= 0 || sh <= 0 || x0 < 0 || y0 < 0 || x0 + sw > atlasW || y0 + sh > atlasH) {
                continue;
            }

            DecodedFrame specFrame = null;
            if (packHasSpec) {
                Identifier specId = buildCompanionTextureId(spriteId, "_s");
                specFrame = readFrame0Argb(rm, specId, sw, sh);
            }

            if (specFrame != null && specFrame.width > 0 && specFrame.height > 0) {
                int specW = specFrame.width;
                int specH = specFrame.height;
                int[] specArgb = specFrame.argb;
                for (int py = 0; py < sh; py++) {
                    int sy = (specH == sh) ? py : Math.min(specH - 1, (py * specH) / sh);
                    int srcRow = sy * specW;
                    int dstRow = (y0 + py) * atlasW + x0;
                    for (int px = 0; px < sw; px++) {
                        int sx = (specW == sw) ? px : Math.min(specW - 1, (px * specW) / sw);
                        int argb = specArgb[srcRow + sx];
                        int a = (argb >>> 24) & 0xFF;
                        int r = (argb >>> 16) & 0xFF;
                        int g = (argb >>> 8) & 0xFF;
                        int b = argb & 0xFF;

                        // Convert LabPBR perceptual smoothness -> exact linear roughness (1 - s)^2
                        float oneMinusS = 1.0f - (r * (1.0f / 255.0f));
                        int roughByte = Math.clamp(Math.round(oneMinusS * oneMinusS * 255.0f), 0, 255);
                        int emitByte = (a > 0 && a < 255) ? Math.clamp(Math.round(a * (255.0f / 254.0f)), 1, 255) : 0;

                        int o = (dstRow + px) * 4;
                        rgba[o] = (byte) roughByte;
                        rgba[o + 1] = (byte) g;
                        rgba[o + 2] = (byte) b;
                        rgba[o + 3] = (byte) emitByte;
                    }
                }
            } else {
                VanillaBlockMaterial vMat = classifyVanillaBlockMaterial(spritePath);
                byte[] emitMask = null;
                int emitW = 0;
                int emitH = 0;
                if (vMat.knownEmissive()) {
                    DecodedFrame diffFrame = readFrame0Argb(rm, resId, sw, sh);
                    if (diffFrame != null && diffFrame.width > 0 && diffFrame.height > 0) {
                        emitMask = SpriteEmissiveAnalyzer.computePerPixelEmissiveMask(
                                diffFrame.argb, diffFrame.width, diffFrame.height, null, spritePath);
                        emitW = diffFrame.width;
                        emitH = diffFrame.height;
                    }
                }
                byte rB = (byte) Math.clamp(vMat.roughByte(), 0, 255);
                byte gB = (byte) Math.clamp(vMat.labPbrGByte(), 0, 255);
                byte bB = (byte) Math.clamp(vMat.porSssByte(), 0, 255);
                for (int py = 0; py < sh; py++) {
                    int dstRow = (y0 + py) * atlasW + x0;
                    int eRow = (emitMask != null && emitH > 0)
                            ? (((emitH == sh) ? py : Math.min(emitH - 1, (py * emitH) / sh)) * emitW)
                            : -1;
                    for (int px = 0; px < sw; px++) {
                        byte aB = 0;
                        if (eRow >= 0 && emitW > 0) {
                            int ex = (emitW == sw) ? px : Math.min(emitW - 1, (px * emitW) / sw);
                            aB = emitMask[eRow + ex];
                        }
                        int o = (dstRow + px) * 4;
                        rgba[o] = rB;
                        rgba[o + 1] = gB;
                        rgba[o + 2] = bB;
                        rgba[o + 3] = aB;
                    }
                }
            }
        }
        return rgba;
    }

    private static byte[] downsampleLabPbrMip(byte[] src, int srcW, int srcH, int dstW, int dstH) {
        byte[] dst = new byte[dstW * dstH * 4];
        for (int dy = 0; dy < dstH; dy++) {
            int sy0 = dy << 1;
            int sy1 = Math.min(sy0 + 1, srcH - 1);
            int row0 = sy0 * srcW;
            int row1 = sy1 * srcW;
            int dstRow = dy * dstW;
            for (int dx = 0; dx < dstW; dx++) {
                int sx0 = dx << 1;
                int sx1 = Math.min(sx0 + 1, srcW - 1);

                int o0 = (row0 + sx0) * 4;
                int o1 = (row0 + sx1) * 4;
                int o2 = (row1 + sx0) * 4;
                int o3 = (row1 + sx1) * 4;

                int r = ((src[o0] & 0xFF) + (src[o1] & 0xFF) + (src[o2] & 0xFF) + (src[o3] & 0xFF) + 2) >>> 2;
                int a0 = src[o0 + 3] & 0xFF;
                int a1 = src[o1 + 3] & 0xFF;
                int a2 = src[o2 + 3] & 0xFF;
                int a3 = src[o3 + 3] & 0xFF;
                int aAvg = (a0 + a1 + a2 + a3 + 2) >>> 2;
                int aMax = Math.max(Math.max(a0, a1), Math.max(a2, a3));
                // Max-preserving blend for A (emissive mask) so compact glowing panes (e.g. lantern windows
                // surrounded by dark 0-alpha iron bars) stay bright at mip 1-2 (10-25m).
                int a = (aMax == 0) ? 0 : Math.clamp(Math.round(0.35f * aAvg + 0.65f * aMax), 0, 255);

                // LabPBR 1.3 G channel: never average metal IDs (>= 230) with dielectrics (< 230) or across metal IDs.
                int g0 = src[o0 + 1] & 0xFF;
                int g1 = src[o1 + 1] & 0xFF;
                int g2 = src[o2 + 1] & 0xFF;
                int g3 = src[o3 + 1] & 0xFF;
                int metalCount = 0;
                int metalRep = 0;
                int dielSum = 0;
                int dielCount = 0;
                if (g0 >= 230) { metalCount++; metalRep = g0; } else { dielSum += g0; dielCount++; }
                if (g1 >= 230) { metalCount++; if (metalRep == 0) metalRep = g1; } else { dielSum += g1; dielCount++; }
                if (g2 >= 230) { metalCount++; if (metalRep == 0) metalRep = g2; } else { dielSum += g2; dielCount++; }
                if (g3 >= 230) { metalCount++; if (metalRep == 0) metalRep = g3; } else { dielSum += g3; dielCount++; }
                int g;
                if (metalCount >= 2) {
                    if (g0 >= 230 && (g0 == g1 || g0 == g2 || g0 == g3)) {
                        g = g0;
                    } else if (g1 >= 230 && (g1 == g2 || g1 == g3)) {
                        g = g1;
                    } else if (g2 >= 230 && g2 == g3) {
                        g = g2;
                    } else {
                        g = metalRep;
                    }
                } else {
                    g = Math.clamp((dielSum + (dielCount >>> 1)) / Math.max(1, dielCount), 0, 229);
                }

                // LabPBR 1.3 B channel: never blend across porosity (0..64) / SSS (65..255) boundary.
                int b0 = src[o0 + 2] & 0xFF;
                int b1 = src[o1 + 2] & 0xFF;
                int b2 = src[o2 + 2] & 0xFF;
                int b3 = src[o3 + 2] & 0xFF;
                int sssSum = 0;
                int sssCount = 0;
                int porSum = 0;
                int porCount = 0;
                if (b0 >= 65) { sssSum += b0; sssCount++; } else { porSum += b0; porCount++; }
                if (b1 >= 65) { sssSum += b1; sssCount++; } else { porSum += b1; porCount++; }
                if (b2 >= 65) { sssSum += b2; sssCount++; } else { porSum += b2; porCount++; }
                if (b3 >= 65) { sssSum += b3; sssCount++; } else { porSum += b3; porCount++; }
                int b = (sssCount >= 2)
                        ? Math.clamp((sssSum + (sssCount >>> 1)) / sssCount, 65, 255)
                        : Math.clamp((porSum + (porCount >>> 1)) / Math.max(1, porCount), 0, 64);

                int dstOff = (dstRow + dx) * 4;
                dst[dstOff] = (byte) r;
                dst[dstOff + 1] = (byte) g;
                dst[dstOff + 2] = (byte) b;
                dst[dstOff + 3] = (byte) a;
            }
        }
        return dst;
    }

    private static void uploadRgba8ImageMipmapped(
            VkCommandBuffer cmd,
            VulkanImage targetImage,
            byte[] mip0Bytes,
            int width,
            int height,
            int mipLevels
    ) {
        int levels = Math.max(1, mipLevels);
        byte[][] mips = new byte[levels][];
        int[] mipW = new int[levels];
        int[] mipH = new int[levels];
        int[] mipOffsets = new int[levels];
        mips[0] = mip0Bytes;
        mipW[0] = width;
        mipH[0] = height;
        long totalBytes = (long) width * height * 4L;
        for (int m = 1; m < levels; m++) {
            mipW[m] = Math.max(1, mipW[m - 1] >>> 1);
            mipH[m] = Math.max(1, mipH[m - 1] >>> 1);
            mipOffsets[m] = (int) totalBytes;
            mips[m] = downsampleLabPbrMip(mips[m - 1], mipW[m - 1], mipH[m - 1], mipW[m], mipH[m]);
            totalBytes += (long) mipW[m] * mipH[m] * 4L;
        }

        StagingBuffer staging = new StagingBuffer(totalBytes);
        ByteBuffer dst = MemoryUtil.memByteBuffer(staging.getDataPtr(), (int) totalBytes);
        for (int m = 0; m < levels; m++) {
            dst.put(mipOffsets[m], mips[m], 0, mips[m].length);
        }

        try (MemoryStack stack = stackPush()) {
            VkImageMemoryBarrier2KHR.Buffer toDst = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VkImageMemoryBarrier2 b0 = toDst.get(0);
            b0.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR)
                    .srcAccessMask(0L)
                    .dstStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .oldLayout(VK_IMAGE_LAYOUT_UNDEFINED)
                    .newLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(targetImage.getId());
            b0.subresourceRange()
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(levels)
                    .baseArrayLayer(0)
                    .layerCount(1);
            VkDependencyInfoKHR dep0 = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toDst);
            vkCmdPipelineBarrier2KHR(cmd, dep0);

            for (int m = 0; m < levels; m++) {
                ImageUtil.copyBufferToImageCmd(
                        stack, cmd, staging.getId(), targetImage.getId(),
                        0, m, mipW[m], mipH[m], 0, 0, mipOffsets[m], mipW[m], mipH[m]
                );
            }

            VkImageMemoryBarrier2KHR.Buffer toRead = VkImageMemoryBarrier2KHR.calloc(1, stack);
            VkImageMemoryBarrier2 b1 = toRead.get(0);
            b1.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .oldLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                    .newLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .image(targetImage.getId());
            b1.subresourceRange()
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(levels)
                    .baseArrayLayer(0)
                    .layerCount(1);
            VkDependencyInfoKHR dep1 = VkDependencyInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(toRead);
            vkCmdPipelineBarrier2KHR(cmd, dep1);
            targetImage.setCurrentLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        } finally {
            staging.scheduleFree();
        }
    }

    private static void uploadRgba8Image(
            VkCommandBuffer cmd,
            VulkanImage targetImage,
            byte[] rgbaBytes,
            int width,
            int height
    ) {
        uploadRgba8ImageMipmapped(cmd, targetImage, rgbaBytes, width, height, 1);
    }
}
