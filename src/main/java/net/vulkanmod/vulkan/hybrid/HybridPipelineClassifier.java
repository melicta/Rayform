package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import net.minecraft.resources.Identifier;
import org.jetbrains.annotations.Nullable;

import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Classifies vanilla and modded {@link RenderPipeline} instances for hybrid MRT wrapping,
 * forward HDR deferral, entity pixel-art anti-aliasing, and depth-bias parity.
 *
 * <p>Supports a zero-config {@code VertexFormat} element fallback (F-19) so modded world
 * entity/BlockEntity pipelines whose shader/pipeline paths do not match vanilla segment names
 * still receive entity MRT motion/normal/emissive wrapping and pixel-art AA cleanly.
 */
public final class HybridPipelineClassifier {

    private static final Set<String> MRT_LINES_SEGMENTS = Set.of(
            "lines",
            "rendertype_lines"
    );

    private static final Set<String> MRT_EXCLUDED_SEGMENTS = Set.of(
            "gui",
            "gui_invert",
            "gui_nausea_overlay",
            "gui_opaque_textured_background",
            "gui_text",
            "gui_text_highlight",
            "gui_text_intensity",
            "gui_textured",
            "gui_textured_premultiplied_alpha",
            "animate_sprite",
            "animate_sprite_blit",
            "animate_sprite_interpolate",
            "blit_screen",
            "tracy_blit",
            "entity_outline_blit",
            "lightmap",
            "panorama",
            "sky",
            "end_sky",
            "stars",
            "celestial",
            "sunrise_sunset",
            "sunrise",
            "sunset",
            "sun",
            "moon",
            "clouds",
            "flat_clouds",
            "rendertype_clouds",
            "water_mask",
            "rendertype_water_mask",
            "outline_cull",
            "outline_no_cull",
            "secondary_block_outline",
            "rendertype_outline",
            "world_border",
            "rendertype_world_border"
    );

    private static final Set<String> MRT_ENTITY_SHADOW_SEGMENTS = Set.of(
            "entity_shadow",
            "rendertype_entity_shadow"
    );

    private static final Set<String> MRT_PARTICLE_SEGMENTS = Set.of(
            "particle",
            "opaque_particle",
            "translucent_particle"
    );

    private static final Set<String> MRT_ENTITY_SEGMENTS = Set.of(
            "entity",
            "entity_solid",
            "entity_solid_offset_forward",
            "entity_solid_z_offset_forward",
            "entity_cutout",
            "entity_cutout_no_cull",
            "entity_cutout_no_cull_z_offset",
            "entity_smooth_cutout",
            "entity_no_outline",
            "entity_translucent",
            "entity_translucent_emissive",
            "entity_decal",
            "armor_cutout_no_cull",
            "armor_decal_cutout_no_cull",
            "armor_translucent",
            "breeze_wind",
            "energy_swirl",
            "eyes",
            "item_entity_translucent_cull",
            "rendertype_entity_decal",
            "rendertype_item_entity_translucent_cull",
            "rendertype_entity_alpha",
            "rendertype_leash",
            "leash"
    );

    private static final Set<String> MRT_FULL_EMISSIVE_SEGMENTS = Set.of(
            "end_portal",
            "rendertype_end_portal",
            "end_gateway",
            "beacon_beam_opaque",
            "beacon_beam_translucent",
            "rendertype_beacon_beam",
            "lightning",
            "rendertype_lightning"
    );

    private static final Set<String> MRT_ARMOR_SEGMENTS = Set.of(
            "armor_cutout_no_cull",
            "armor_decal_cutout_no_cull",
            "armor_translucent",
            "armor_entity_glint"
    );

    private static final Set<String> FWD_GLINT_SEGMENTS = Set.of(
            "glint",
            "armor_entity_glint",
            "entity_glint",
            "glint_translucent"
    );

    private static final Set<String> FWD_EYES_SEGMENTS = Set.of(
            "eyes",
            "rendertype_eyes"
    );

    private static final Set<String> FWD_OVERLAY_SEGMENTS = Set.of(
            "eyes",
            "rendertype_eyes",
            "entity_translucent_emissive",
            "energy_swirl",
            "breeze_wind",
            "armor_translucent",
            "entity_no_outline"
    );

    private static final Set<String> FWD_TEXT_SEGMENTS = Set.of(
            "text",
            "text_background",
            "text_intensity",
            "text_polygon_offset",
            "text_see_through",
            "text_background_see_through",
            "text_intensity_see_through",
            "rendertype_text",
            "rendertype_text_background",
            "rendertype_text_intensity",
            "rendertype_text_see_through",
            "rendertype_text_background_see_through",
            "rendertype_text_intensity_see_through"
    );

    private static final Set<String> FWD_ITEM_ENTITY_SEGMENTS = Set.of(
            "item_entity_translucent_cull",
            "rendertype_item_entity_translucent_cull"
    );

    private static final Set<String> FWD_DEFER_EXCLUDED_SEGMENTS = Set.of(
            "entity_shadow",
            "rendertype_entity_shadow",
            "weather_depth_write",
            "weather_no_depth_write",
            "weather",
            "debug_points",
            "debug_filled_box",
            "debug_quads",
            "debug_triangle_fan",
            "wireframe"
    );

    private static final ConcurrentHashMap<RenderPipeline, Boolean> DEFER_TO_FORWARD_CACHE = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<RenderPipeline, Boolean> ENTITY_PIXEL_ART_CACHE = new ConcurrentHashMap<>();

    private HybridPipelineClassifier() {
    }

    public static void clearCaches() {
        DEFER_TO_FORWARD_CACHE.clear();
        ENTITY_PIXEL_ART_CACHE.clear();
    }

    public static boolean hasAnySegment(String path, Set<String> segments) {
        if (path == null || path.isEmpty()) {
            return false;
        }
        String lower = path.toLowerCase(Locale.ROOT);
        int start = 0;
        int len = lower.length();
        while (start < len) {
            int slash = lower.indexOf('/', start);
            int end = (slash >= 0) ? slash : len;
            if (end > start && segments.contains(lower.substring(start, end))) {
                return true;
            }
            if (slash < 0) {
                break;
            }
            start = slash + 1;
        }
        return false;
    }

    public static boolean isExcludedFromMrt(RenderPipeline renderPipeline, Identifier fragId) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        return hasAnySegment(pipePath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, MRT_EXCLUDED_SEGMENTS);
    }

    public static boolean isParticlePipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, MRT_PARTICLE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_PARTICLE_SEGMENTS);
    }

    public static boolean isEntityShadowPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, MRT_ENTITY_SHADOW_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SHADOW_SEGMENTS);
    }

    public static boolean isFullEmissivePipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, MRT_FULL_EMISSIVE_SEGMENTS)
                || hasAnySegment(fragPath, MRT_FULL_EMISSIVE_SEGMENTS);
    }

    public static boolean isLinesPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, MRT_LINES_SEGMENTS)
                || hasAnySegment(fragPath, MRT_LINES_SEGMENTS);
    }

    public static boolean isArmorPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, MRT_ARMOR_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ARMOR_SEGMENTS);
    }

    public static boolean isEyesPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, FWD_EYES_SEGMENTS)
                || hasAnySegment(fragPath, FWD_EYES_SEGMENTS);
    }

    public static boolean isTextPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, FWD_TEXT_SEGMENTS)
                || hasAnySegment(fragPath, FWD_TEXT_SEGMENTS);
    }

    public static boolean isItemEntityPipeline(String pipePath, String fragPath) {
        return hasAnySegment(pipePath, FWD_ITEM_ENTITY_SEGMENTS)
                || hasAnySegment(fragPath, FWD_ITEM_ENTITY_SEGMENTS);
    }

    /**
     * Returns {@code true} for vanilla or generic modded world entity/BlockEntity pipelines.
     *
     * <p>When a modded {@link RenderPipeline}'s path does not match vanilla {@code MRT_ENTITY_SEGMENTS},
     * falls back to inspecting {@link com.mojang.blaze3d.vertex.VertexFormat} attributes: a non-excluded
     * world pipeline carrying {@code Position}, {@code Normal}, and either {@code UV1} (overlay) or
     * {@code UV2} (lightmap) without {@code LineWidth} is treated as an entity/BlockEntity pipeline (F-19).
     */
    public static boolean isEntityPipeline(RenderPipeline renderPipeline, Identifier fragId) {
        if (renderPipeline == null) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        if (hasAnySegment(pipePath, MRT_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, MRT_EXCLUDED_SEGMENTS)
                || isParticlePipeline(pipePath, fragPath)
                || isEntityShadowPipeline(pipePath, fragPath)) {
            return false;
        }
        if (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS)) {
            return true;
        }
        if (isLinesPipeline(pipePath, fragPath)
                || isTextPipeline(pipePath, fragPath)
                || isFullEmissivePipeline(pipePath, fragPath)
                || isHybridGlintPipeline(renderPipeline)
                || hasAnySegment(pipePath, FWD_DEFER_EXCLUDED_SEGMENTS)
                || hasAnySegment(fragPath, FWD_DEFER_EXCLUDED_SEGMENTS)) {
            return false;
        }
        List<String> attrs = renderPipeline.getVertexFormat().getElementAttributeNames();
        return !attrs.contains("LineWidth")
                && attrs.contains("Position")
                && attrs.contains("Normal")
                && (attrs.contains("UV1") || attrs.contains("UV2"));
    }

    /**
     * Returns {@code true} for enchantment glint pipelines ({@code core/glint},
     * {@code BlendFunction.GLINT}).
     */
    public static boolean isHybridGlintPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        return hasAnySegment(pipePath, FWD_GLINT_SEGMENTS)
                || hasAnySegment(fragPath, FWD_GLINT_SEGMENTS);
    }

    /**
     * Returns {@code true} for world-pass entity/armor glint {@code RenderType} names whose base
     * geometry wrote {@code gDepth} with {@code HYBRID_ENTITY_DEPTH_BIAS} ({@code -1.0, -8.0}),
     * as opposed to item glints ({@code glint}, {@code glint_translucent}) whose base
     * {@code ITEM_ENTITY_TRANSLUCENT_CULL} mesh writes unbiased {@code gDepth} ({@code 0.0, 0.0}).
     */
    public static boolean isHybridEntityGlintRenderType(@Nullable String renderTypeName) {
        return "armor_entity_glint".equals(renderTypeName)
                || "entity_glint".equals(renderTypeName);
    }

    /**
     * Returns {@code true} for LEQUAL coplanar blended/emissive entity overlay pipelines replayed in
     * {@code ForwardEntityPassManager} onto {@code gDepth} (such as {@code EYES},
     * {@code ENTITY_TRANSLUCENT_EMISSIVE}, {@code ENERGY_SWIRL}, {@code ARMOR_TRANSLUCENT},
     * {@code BREEZE_WIND}) that need negative depth bias to clear the biased opaque body.
     */
    public static boolean isHybridForwardOverlayPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null || renderPipeline.getBlendFunction().isEmpty()) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        if (hasAnySegment(pipePath, FWD_OVERLAY_SEGMENTS)
                || hasAnySegment(fragPath, FWD_OVERLAY_SEGMENTS)) {
            return true;
        }
        // F-19: Support modded coplanar non-depth-writing emissive/eye overlays.
        if (!renderPipeline.isWriteDepth() && isEntityPipeline(renderPipeline, renderPipeline.getFragmentShader())) {
            String lowerPipe = pipePath.toLowerCase(Locale.ROOT);
            String lowerFrag = fragPath.toLowerCase(Locale.ROOT);
            return lowerPipe.contains("emissive") || lowerPipe.contains("eyes")
                    || lowerFrag.contains("emissive") || lowerFrag.contains("eyes");
        }
        return false;
    }

    /**
     * Returns {@code true} if a blended world-pass pipeline should be deferred into
     * {@code ForwardEntityPassManager} and replayed onto linear HDR {@code hdrColor}
     * after {@code TranslucentPassManager} (solving MRT blended {@code writeExtraMrt=false} dropout).
     */
    public static boolean shouldDeferToForwardPass(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        Boolean cached = DEFER_TO_FORWARD_CACHE.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = computeShouldDeferToForwardPass(renderPipeline);
        DEFER_TO_FORWARD_CACHE.putIfAbsent(renderPipeline, result);
        return result;
    }

    private static boolean computeShouldDeferToForwardPass(RenderPipeline renderPipeline) {
        if (renderPipeline.getBlendFunction().isEmpty()) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = renderPipeline.getFragmentShader().getPath();
        return !hasAnySegment(pipePath, MRT_EXCLUDED_SEGMENTS)
                && !hasAnySegment(fragPath, MRT_EXCLUDED_SEGMENTS)
                && !hasAnySegment(pipePath, FWD_DEFER_EXCLUDED_SEGMENTS)
                && !hasAnySegment(fragPath, FWD_DEFER_EXCLUDED_SEGMENTS);
    }

    /**
     * Returns {@code true} for entity pipelines rendered through the hybrid MRT pass that sample
     * {@code Sampler0} with pixel-art anti-aliasing ({@code _hybridSampleEntityTex}), matching
     * {@code terrain_gbuffer.fsh}'s {@code sampleNearestUV} so FSR 3 / DLSS can super-resolve
     * entity textures cleanly at half render scale instead of seeing NEAREST stair-stepping.
     */
    public static boolean isHybridEntityPixelArtPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null) {
            return false;
        }
        Boolean cached = ENTITY_PIXEL_ART_CACHE.get(renderPipeline);
        if (cached != null) {
            return cached;
        }
        boolean result = computeIsHybridEntityPixelArtPipeline(renderPipeline);
        ENTITY_PIXEL_ART_CACHE.putIfAbsent(renderPipeline, result);
        return result;
    }

    private static boolean computeIsHybridEntityPixelArtPipeline(RenderPipeline renderPipeline) {
        Identifier fragId = renderPipeline.getFragmentShader();
        if (!isEntityPipeline(renderPipeline, fragId)) {
            return false;
        }
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        if (hasAnySegment(pipePath, MRT_ENTITY_SEGMENTS)
                || hasAnySegment(fragPath, MRT_ENTITY_SEGMENTS)) {
            return true;
        }
        // Modded entity pipeline: only enable linear-filtered pixel-art AA if it actually samples Sampler0 with UV0.
        return renderPipeline.getVertexFormat().getElementAttributeNames().contains("UV0")
                && renderPipeline.getSamplers().contains("Sampler0");
    }

    /**
     * Returns {@code true} for opaque depth-writing entity pipelines (such as {@code entity_solid},
     * {@code entity_cutout}, {@code entity_cutout_no_cull}, armor cutout passes, and generic modded
     * opaque entity pipelines) that benefit from a tiny negative depth bias during the hybrid MRT
     * pass to prevent coplanar Z-fighting against terrain block faces.
     */
    public static boolean isHybridOpaqueEntityPipeline(RenderPipeline renderPipeline) {
        if (renderPipeline == null
                || renderPipeline.getBlendFunction().isPresent()
                || !renderPipeline.isWriteDepth()) {
            return false;
        }
        return isEntityPipeline(renderPipeline, renderPipeline.getFragmentShader());
    }
}
