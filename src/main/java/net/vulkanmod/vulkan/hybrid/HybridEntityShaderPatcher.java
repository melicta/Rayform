package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.pipeline.RenderPipeline;
import net.minecraft.resources.Identifier;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.shader.layout.AlignedStruct;
import net.vulkanmod.vulkan.shader.layout.Uniform;
import org.jetbrains.annotations.Nullable;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Patches vanilla and modded entity/BlockEntity/particle GLSL shaders into hybrid MRT G-Buffer
 * and Forward Linear-HDR variants using externalized classpath GLSL templates
 * ({@code entity_mrt_template.glsl} and {@code entity_fwd_template.glsl}).
 */
public final class HybridEntityShaderPatcher {

    private static final String MRT_TEMPLATE_RESOURCE = "/assets/vulkanmod/shaders/include/hybrid/entity_mrt_template.glsl";
    private static final String FWD_TEMPLATE_RESOURCE = "/assets/vulkanmod/shaders/include/hybrid/entity_fwd_template.glsl";

    private static final String MRT_TEMPLATE_GLSL = loadTemplate(MRT_TEMPLATE_RESOURCE);
    private static final String FWD_TEMPLATE_GLSL = loadTemplate(FWD_TEMPLATE_RESOURCE);

    public static final int HYBRID_ENTITY_CAM_UBO_BYTES =
            3 * 64 // InvCurrMVP, CurrUnjitteredVP, PrevUnjitteredVP
                    + 3 * 16 // HybridCamDelta4, HybridRenderSize4, HybridMovingEntityMeta
                    + 96 * 16 // HybridMovingEntities[96]
                    + ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES // HybridPartPrevMats[576]
                    + ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 16 // HybridPartSelfLit[3]
                    + ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 16 // HybridPartMetallic[3]
                    + 7 * 16; // HybridForwardSunDir/SunCol/SkyAmb/DynPos/DynCol/BlockCol/BlockPos

    private static final String HYBRID_ENTITY_CAM_UBO = """
            layout(std140) uniform HybridEntityCam {
                mat4 InvCurrMVP;
                mat4 CurrUnjitteredVP;
                mat4 PrevUnjitteredVP;
                vec4 HybridCamDelta4;
                vec4 HybridRenderSize4;
                vec4 HybridMovingEntityMeta;
                vec4 HybridMovingEntities[96];
                vec4 HybridPartPrevMats[576];
                vec4 HybridPartSelfLit[3];
                vec4 HybridPartMetallic[3];
                vec4 HybridForwardSunDir;
                vec4 HybridForwardSunCol;
                vec4 HybridForwardSkyAmb;
                vec4 HybridForwardDynPos;
                vec4 HybridForwardDynCol;
                vec4 HybridForwardBlockCol;
                vec4 HybridForwardBlockPos;
            };
            """;

    private static final String HYBRID_SAMPLE_ENTITY_TEX_GLSL = """
            vec4 _hybridSampleEntityTex(sampler2D _s, vec2 _uv) {
                vec2 _texSize = vec2(max(textureSize(_s, 0), ivec2(1)));
                vec2 _pixelSize = 1.0 / _texSize;
                vec2 _du = dFdx(_uv);
                vec2 _dv = dFdy(_uv);
                vec2 _foot = max(sqrt(_du * _du + _dv * _dv), vec2(1e-6));
                vec2 _tc = _uv * _texSize;
                vec2 _center = round(_tc) - 0.5;
                vec2 _off = clamp(((_tc - _center) - 0.5) * _pixelSize / _foot + 0.5, 0.0, 1.0);
                vec2 _snappedUV = (_center + _off) * _pixelSize;
                vec4 _lin = textureGrad(_s, _snappedUV, _du, _dv);
            #if defined(ALPHA_CUTOUT) && defined(HYBRID_OPAQUE_ALPHA)
                if (_lin.a < 0.99) {
                    ivec2 _tsI = max(textureSize(_s, 0), ivec2(1));
                    vec2 _uvPt = (any(lessThan(_uv, vec2(0.0))) || any(greaterThan(_uv, vec2(1.0)))) ? fract(_uv) : _uv;
                    ivec2 _pt = clamp(ivec2(floor(_uvPt * vec2(_tsI))), ivec2(0), _tsI - ivec2(1));
                    return texelFetch(_s, _pt, 0);
                }
            #endif
                return _lin;
            }
            """;

    private static final Pattern VERSION_LINE_PATTERN =
            Pattern.compile("^\\s*#version\\s+(\\d+)([^\\r\\n]*)", Pattern.MULTILINE);
    private static final Pattern VOID_MAIN_PATTERN =
            Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)\\s*\\{");
    // F-19: Tolerate arbitrary single fragment color output names (e.g. out vec4 fragColor;,
    // layout(location = 0) out vec4 outColor;, out vec4 FragColor;).
    private static final Pattern OUT_VEC4_PATTERN =
            Pattern.compile("(?:\\blayout\\s*\\([^)]*\\)\\s*)?\\bout\\s+vec4\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*;");
    private static final Pattern IN_LIGHTMAP_COLOR_PATTERN =
            Pattern.compile("\\bin\\s+vec4\\s+lightMapColor\\s*;");
    private static final Pattern MUL_LIGHTMAP_PATTERN =
            Pattern.compile("\\bcolor\\s*\\*=\\s*lightMapColor\\s*;");
    private static final Pattern IN_UV2_PATTERN =
            Pattern.compile("\\bin\\s+ivec2\\s+UV2\\s*;");
    private static final Pattern IN_NORMAL_PATTERN =
            Pattern.compile("\\bin\\s+vec3\\s+Normal\\s*;");
    private static final Pattern NORMAL_IDENT_PATTERN =
            Pattern.compile("\\bNormal\\b(?!\\s*\\.)");
    private static final Pattern IN_COLOR_PATTERN =
            Pattern.compile("\\bin\\s+vec4\\s+Color\\s*;");
    private static final Pattern IN_POSITION_PATTERN =
            Pattern.compile("\\bin\\s+vec3\\s+Position\\s*;");
    private static final Pattern IN_OVERLAY_COLOR_PATTERN =
            Pattern.compile("\\bin\\s+vec4\\s+overlayColor\\s*;");
    private static final Pattern SAMPLER0_DECL_PATTERN =
            Pattern.compile("\\buniform\\s+sampler2D\\s+Sampler0\\s*;");
    private static final Pattern MODEL_OFFSET_PATTERN =
            Pattern.compile("\\bModelOffset\\b");
    private static final Pattern CHUNK_OFFSET_PATTERN =
            Pattern.compile("\\b(ChunkOffset|ChunkPosition)\\b");
    private static final Pattern COLOR_MODULATOR_PATTERN =
            Pattern.compile("\\bColorModulator\\b");
    private static final Pattern BAKED_LIGHT_VS_PATTERN =
            Pattern.compile("\\b(minecraft_mix_light|minecraft_mix_light_separate|minecraft_sample_lightmap|Sampler2)\\b");
    private static final Pattern ENTITY_SAMPLER0_CALL_PATTERN =
            Pattern.compile("\\btexture\\s*\\(\\s*Sampler0\\s*,\\s*texCoord0\\s*\\)");

    public record PatchedShaders(
            String vshSrc,
            String fshSrc,
            @Nullable String mrtFshSrc,
            @Nullable String fwdFshSrc
    ) {
    }

    private record ColorOutputDecl(int start, int end, String name) {
    }

    private HybridEntityShaderPatcher() {
    }

    private static String loadTemplate(String resourcePath) {
        try (InputStream in = HybridEntityShaderPatcher.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                throw new IllegalStateException("Missing hybrid entity shader template on classpath: " + resourcePath);
            }
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("Failed to load hybrid entity shader template: " + resourcePath, e);
        }
    }

    public static PatchedShaders patchIfEligible(
            RenderPipeline renderPipeline,
            Identifier fragmentShaderLocation,
            String vshSrc,
            String fshSrc
    ) {
        ColorOutputDecl fragOut = findSingleColorOutput(fshSrc);
        if (!shouldWrapMrt(renderPipeline, fragmentShaderLocation, fshSrc, fragOut)) {
            return new PatchedShaders(vshSrc, fshSrc, null, null);
        }

        List<String> attrNames = renderPipeline.getVertexFormat().getElementAttributeNames();
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragmentShaderLocation.getPath();
        boolean isParticle = HybridPipelineClassifier.isParticlePipeline(pipePath, fragPath);
        boolean isEntityShadow = HybridPipelineClassifier.isEntityShadowPipeline(pipePath, fragPath);
        boolean isFullEmissive = HybridPipelineClassifier.isFullEmissivePipeline(pipePath, fragPath);
        boolean isLines = HybridPipelineClassifier.isLinesPipeline(pipePath, fragPath);
        boolean isGlint = HybridPipelineClassifier.isHybridGlintPipeline(renderPipeline);
        boolean isEntity = HybridPipelineClassifier.isEntityPipeline(renderPipeline, fragmentShaderLocation);

        int[] vsMainSpan = findUncommented(vshSrc, VOID_MAIN_PATTERN);
        boolean hasVsMain = vsMainSpan != null;
        String vsMainBody = hasVsMain ? vshSrc.substring(vsMainSpan[1]) : "";
        boolean hasUv2SkyLight = hasVsMain
                && attrNames.contains("UV2")
                && hasUncommented(vshSrc, IN_UV2_PATTERN);
        boolean hasVertexNormal = hasVsMain
                && !isLines
                && !attrNames.contains("LineWidth")
                && attrNames.contains("Normal")
                && hasUncommented(vshSrc, IN_NORMAL_PATTERN);
        boolean hasRawColor = hasVsMain
                && attrNames.contains("Color")
                && hasUncommented(vshSrc, IN_COLOR_PATTERN);
        boolean hasCamRelPos = hasVsMain
                && (isEntity || isParticle || isGlint)
                && attrNames.contains("Position")
                && hasUncommented(vshSrc, IN_POSITION_PATTERN)
                && !hasUncommented(vsMainBody, MODEL_OFFSET_PATTERN)
                && !hasUncommented(vsMainBody, CHUNK_OFFSET_PATTERN);
        boolean stripBakedVertexLighting = hasRawColor
                && !isParticle
                && !isFullEmissive
                && !hasUncommented(vsMainBody, COLOR_MODULATOR_PATTERN)
                && hasUncommented(vsMainBody, BAKED_LIGHT_VS_PATTERN);
        boolean emitRawColorVs = stripBakedVertexLighting
                || (hasRawColor && isParticle && hasUncommented(vsMainBody, BAKED_LIGHT_VS_PATTERN));

        String mrtFshSrc = buildMrtFragmentShader(
                renderPipeline,
                fragmentShaderLocation,
                fshSrc,
                fragOut,
                hasUv2SkyLight,
                hasVertexNormal,
                stripBakedVertexLighting,
                hasCamRelPos
        );
        String fwdFshSrc = buildForwardHdrFragmentShader(
                renderPipeline,
                fragmentShaderLocation,
                fshSrc,
                fragOut,
                hasUv2SkyLight,
                hasVertexNormal,
                emitRawColorVs,
                hasCamRelPos
        );
        String patchedFsh = injectHybridCamKeepAlive(fshSrc, fragOut.name());
        String patchedVsh = vshSrc;
        if (hasUv2SkyLight || hasVertexNormal || emitRawColorVs || hasCamRelPos) {
            patchedVsh = injectHybridVertexOutputs(
                    vshSrc,
                    hasUv2SkyLight,
                    hasVertexNormal,
                    emitRawColorVs,
                    hasCamRelPos
            );
        }
        return new PatchedShaders(patchedVsh, patchedFsh, mrtFshSrc, fwdFshSrc);
    }

    private static boolean shouldWrapMrt(
            RenderPipeline renderPipeline,
            Identifier fragId,
            String fshSrc,
            @Nullable ColorOutputDecl fragOut
    ) {
        if (!DeviceManager.hybridSupported
                || fragOut == null
                || !hasUncommented(fshSrc, VOID_MAIN_PATTERN)) {
            return false;
        }
        return !HybridPipelineClassifier.isExcludedFromMrt(renderPipeline, fragId);
    }

    @Nullable
    private static ColorOutputDecl findSingleColorOutput(String fshSrc) {
        boolean[] masked = computeCommentMask(fshSrc);
        Matcher m = OUT_VEC4_PATTERN.matcher(fshSrc);
        ColorOutputDecl found = null;
        while (m.find()) {
            if (masked[m.start()]) {
                continue;
            }
            if (found != null) {
                // Multi-output shader (already MRT or custom G-buffer): do not overwrite outputs.
                return null;
            }
            found = new ColorOutputDecl(m.start(), m.end(), m.group(1));
        }
        return found;
    }

    private static boolean[] computeCommentMask(String src) {
        int len = src.length();
        boolean[] masked = new boolean[len];
        boolean inLine = false;
        boolean inBlock = false;
        for (int i = 0; i < len; i++) {
            char c = src.charAt(i);
            char next = (i + 1 < len) ? src.charAt(i + 1) : '\0';
            if (inLine) {
                masked[i] = true;
                if (c == '\n') {
                    inLine = false;
                }
            } else if (inBlock) {
                masked[i] = true;
                if (c == '*' && next == '/') {
                    masked[i + 1] = true;
                    i++;
                    inBlock = false;
                }
            } else if (c == '/' && next == '/') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inLine = true;
            } else if (c == '/' && next == '*') {
                masked[i] = true;
                masked[i + 1] = true;
                i++;
                inBlock = true;
            }
        }
        return masked;
    }

    private static int[] findUncommented(String src, Pattern pattern) {
        boolean[] masked = computeCommentMask(src);
        Matcher m = pattern.matcher(src);
        while (m.find()) {
            if (!masked[m.start()]) {
                return new int[]{m.start(), m.end()};
            }
        }
        return null;
    }

    private static boolean hasUncommented(String src, Pattern pattern) {
        return findUncommented(src, pattern) != null;
    }

    private static String replaceUncommentedAll(String src, Pattern pattern, String replacement) {
        boolean[] masked = computeCommentMask(src);
        Matcher m = pattern.matcher(src);
        StringBuilder out = null;
        int lastEnd = 0;
        while (m.find()) {
            if (masked[m.start()]) {
                continue;
            }
            if (out == null) {
                out = new StringBuilder(src.length() + replacement.length());
            }
            out.append(src, lastEnd, m.start()).append(replacement);
            lastEnd = m.end();
        }
        if (out == null) {
            return src;
        }
        return out.append(src, lastEnd, src.length()).toString();
    }

    private static String insertAfterVersion(String src, String insertion, boolean bumpTo450) {
        Matcher m = VERSION_LINE_PATTERN.matcher(src);
        if (!m.find()) {
            return insertion + "\n" + src;
        }
        int lineEnd = m.end();
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\r') {
            lineEnd++;
        }
        if (lineEnd < src.length() && src.charAt(lineEnd) == '\n') {
            lineEnd++;
        }
        String versionLine = src.substring(0, lineEnd);
        if (bumpTo450) {
            int ver = Integer.parseInt(m.group(1));
            if (ver < 450) {
                String trailing = m.group(2);
                int commentIdx = trailing.indexOf("//");
                String suffix = commentIdx >= 0 ? " " + trailing.substring(commentIdx) : "";
                versionLine = src.substring(0, m.start()) + "#version 450" + suffix + "\n";
            }
        }
        return versionLine + insertion + src.substring(lineEnd);
    }

    private static String injectHybridVertexOutputs(
            String vshSrc,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean hasRawColor,
            boolean hasCamRelPos
    ) {
        String patched = vshSrc;
        if (hasVertexNormal) {
            int[] normSpan = findUncommented(patched, IN_NORMAL_PATTERN);
            if (normSpan != null) {
                String head = patched.substring(0, normSpan[0]) + "in vec4 Normal;";
                String tail = replaceUncommentedAll(patched.substring(normSpan[1]), NORMAL_IDENT_PATTERN, "(Normal.xyz)");
                patched = head + tail;
            } else {
                hasVertexNormal = false;
            }
        }

        StringBuilder outs = new StringBuilder();
        StringBuilder assigns = new StringBuilder();
        if (hasUv2SkyLight && !patched.contains("_hybridSkyLight")) {
            outs.append("out float _hybridSkyLight;\n");
            outs.append("out float _hybridBlockLight;\n");
            assigns.append("    _hybridSkyLight = clamp(float(UV2.y) * (1.0 / 240.0), 0.0, 1.0);\n");
            assigns.append("    _hybridBlockLight = clamp(float(UV2.x) * (1.0 / 240.0), 0.0, 1.0);\n");
        }
        if (hasVertexNormal && !patched.contains("_hybridWorldNormal")) {
            outs.append("out vec3 _hybridWorldNormal;\n");
            outs.append("flat out uint _hybridPartSlot;\n");
            assigns.append("    vec3 _hNorm3 = Normal.xyz;\n");
            assigns.append("    float _hNormLen = length(_hNorm3);\n");
            assigns.append("    _hybridWorldNormal = (_hNormLen > 1e-5) ? (_hNorm3 / _hNormLen) : vec3(0.0);\n");
            assigns.append("    int _hRawTag = int(round(Normal.w * 127.0));\n");
            assigns.append("    _hybridPartSlot = (_hRawTag >= 0) ? uint(_hRawTag) : uint(_hRawTag + 255);\n");
        }
        if (hasRawColor && !patched.contains("_hybridRawColor")) {
            outs.append("out vec4 _hybridRawColor;\n");
            assigns.append("    _hybridRawColor = Color;\n");
        }
        if (hasCamRelPos && !patched.contains("_hybridCamRelPos")) {
            outs.append("out vec3 _hybridCamRelPos;\n");
            assigns.append("    _hybridCamRelPos = Position;\n");
        }
        if (outs.isEmpty()) {
            return vshSrc;
        }

        String withOut = insertAfterVersion(patched, outs.toString(), false);
        int[] mainSpan = findUncommented(withOut, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return vshSrc;
        }
        String renamed = withOut.substring(0, mainSpan[0])
                + "void _hybrid_orig_vs_main() {"
                + withOut.substring(mainSpan[1]);
        return renamed + "\nvoid main() {\n"
                + assigns
                + "    _hybrid_orig_vs_main();\n"
                + "}\n";
    }

    private static String injectHybridCamKeepAlive(String fshSrc, String outColorName) {
        String withUbo = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO, false);
        int[] mainSpan = findUncommented(withUbo, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return fshSrc;
        }
        String renamed = withUbo.substring(0, mainSpan[0])
                + "void _orig_main() {"
                + withUbo.substring(mainSpan[1]);
        return renamed + "\nvoid main() {\n"
                + "    _orig_main();\n"
                + "    if (HybridRenderSize4.x < -1.0) {\n"
                + "        " + outColorName + ".r += HybridCamDelta4.x + HybridMovingEntityMeta.x + HybridMovingEntities[0].x\n"
                + "                + HybridPartPrevMats[0].x + HybridPartSelfLit[0].x + HybridPartMetallic[0].x\n"
                + "                + HybridForwardSunDir.x + HybridForwardSunCol.x + HybridForwardSkyAmb.x\n"
                + "                + HybridForwardDynPos.x + HybridForwardDynCol.x\n"
                + "                + HybridForwardBlockCol.x + HybridForwardBlockPos.x;\n"
                + "    }\n"
                + "}\n";
    }

    private static String buildMrtFragmentShader(
            RenderPipeline renderPipeline,
            Identifier fragId,
            String fshSrc,
            ColorOutputDecl origFragOut,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean stripBakedVertexLighting,
            boolean hasCamRelPos
    ) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        boolean isEntityShadow = HybridPipelineClassifier.isEntityShadowPipeline(pipePath, fragPath);
        boolean hasLightMap = hasUncommented(fshSrc, IN_LIGHTMAP_COLOR_PATTERN);
        boolean hasOverlayColor = hasUncommented(fshSrc, IN_OVERLAY_COLOR_PATTERN);
        boolean isFullEmissive = HybridPipelineClassifier.isFullEmissivePipeline(pipePath, fragPath);
        boolean isParticle = HybridPipelineClassifier.isParticlePipeline(pipePath, fragPath);
        boolean isEntity = HybridPipelineClassifier.isEntityPipeline(renderPipeline, fragId);
        boolean isArmor = !isParticle && !isEntityShadow
                && HybridPipelineClassifier.isArmorPipeline(pipePath, fragPath);
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        defines.append("#define _HYBRID_FRAG_OUT ").append(origFragOut.name()).append('\n');
        appendCommonFragmentDefines(defines, hasUv2SkyLight, hasVertexNormal, stripBakedVertexLighting,
                hasCamRelPos, hasOverlayColor, hasLightMap, isFullEmissive, isParticle, isEntity,
                isArmor, forceOpaqueAlpha, isEntityShadow);

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        ColorOutputDecl fragOut = findSingleColorOutput(src);
        if (fragOut != null) {
            src = src.substring(0, fragOut.start())
                    + "vec4 " + fragOut.name() + ";\n"
                    + "layout(location = 0) out vec4 _mrtAlbedo;\n"
                    + "layout(location = 1) out vec4 _mrtNormalMat;\n"
                    + "layout(location = 2) out vec2 _mrtMotion;\n"
                    + "layout(location = 3) out vec4 _mrtEmissive;\n"
                    + src.substring(fragOut.end());
        }
        src = replaceUncommentedAll(src, MUL_LIGHTMAP_PATTERN, "/* hybrid: unlit */");

        boolean enableAa = isEntity && !isEntityShadow && !isParticle;
        return wrapOrigMainAndAppendTemplate(src, stripBakedVertexLighting, enableAa, MRT_TEMPLATE_GLSL);
    }

    /**
     * Builds the companion linear-HDR forward fragment shader ({@code targetSignature == 3}) used by
     * {@code ForwardEntityPassManager} (blended/emissive entities, eyes, glint, lightning, sign text,
     * translucent particles) and the native-resolution HDR first-person hand pass ({@code upscaledHdr}).
     */
    private static String buildForwardHdrFragmentShader(
            RenderPipeline renderPipeline,
            Identifier fragId,
            String fshSrc,
            ColorOutputDecl origFragOut,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean stripBakedVertexLighting,
            boolean hasCamRelPos
    ) {
        String pipePath = renderPipeline.getLocation().getPath();
        String fragPath = fragId.getPath();
        boolean isEntityShadow = HybridPipelineClassifier.isEntityShadowPipeline(pipePath, fragPath);
        boolean hasLightMap = hasUncommented(fshSrc, IN_LIGHTMAP_COLOR_PATTERN);
        boolean hasOverlayColor = hasUncommented(fshSrc, IN_OVERLAY_COLOR_PATTERN);
        boolean hasSampler0 = hasUncommented(fshSrc, SAMPLER0_DECL_PATTERN);
        boolean isFullEmissive = HybridPipelineClassifier.isFullEmissivePipeline(pipePath, fragPath);
        boolean isEyes = HybridPipelineClassifier.isEyesPipeline(pipePath, fragPath);
        boolean isGlint = HybridPipelineClassifier.isHybridGlintPipeline(renderPipeline);
        boolean isText = HybridPipelineClassifier.isTextPipeline(pipePath, fragPath);
        boolean isLines = HybridPipelineClassifier.isLinesPipeline(pipePath, fragPath);
        boolean isParticle = HybridPipelineClassifier.isParticlePipeline(pipePath, fragPath);
        boolean isArmor = !isParticle && !isEntityShadow
                && HybridPipelineClassifier.isArmorPipeline(pipePath, fragPath);
        boolean isItemEntity = !isParticle && !isEntityShadow
                && HybridPipelineClassifier.isItemEntityPipeline(pipePath, fragPath);
        boolean isEntity = HybridPipelineClassifier.isEntityPipeline(renderPipeline, fragId);
        boolean forceOpaqueAlpha = renderPipeline.getBlendFunction().isEmpty();

        StringBuilder defines = new StringBuilder();
        defines.append("#define _HYBRID_FRAG_OUT ").append(origFragOut.name()).append('\n');
        appendCommonFragmentDefines(defines, hasUv2SkyLight, hasVertexNormal, stripBakedVertexLighting,
                hasCamRelPos, hasOverlayColor, hasLightMap, isFullEmissive, isParticle, isEntity,
                isArmor, forceOpaqueAlpha, isEntityShadow);
        if (hasSampler0) {
            defines.append("#define HYBRID_HAS_SAMPLER0 1\n");
        }
        if (isEyes) {
            defines.append("#define HYBRID_IS_EYES 1\n");
        }
        if (isGlint) {
            defines.append("#define HYBRID_IS_GLINT 1\n");
        }
        if (isText) {
            defines.append("#define HYBRID_IS_TEXT 1\n");
        }
        if (isLines) {
            defines.append("#define HYBRID_IS_LINES 1\n");
        }
        if (isItemEntity) {
            defines.append("#define HYBRID_IS_ITEM_ENTITY 1\n");
        }

        String src = insertAfterVersion(fshSrc, HYBRID_ENTITY_CAM_UBO + defines, true);
        ColorOutputDecl fragOut = findSingleColorOutput(src);
        if (fragOut != null) {
            src = src.substring(0, fragOut.start())
                    + "vec4 " + fragOut.name() + ";\n"
                    + "layout(location = 0) out vec4 _fwdHdrColor;\n"
                    + src.substring(fragOut.end());
        }
        src = replaceUncommentedAll(src, MUL_LIGHTMAP_PATTERN, "/* hybrid: unlit */");

        boolean enableAa = isEntity && !isEntityShadow && !isParticle && !isGlint;
        return wrapOrigMainAndAppendTemplate(src, stripBakedVertexLighting, enableAa, FWD_TEMPLATE_GLSL);
    }

    private static void appendCommonFragmentDefines(
            StringBuilder defines,
            boolean hasUv2SkyLight,
            boolean hasVertexNormal,
            boolean stripBakedVertexLighting,
            boolean hasCamRelPos,
            boolean hasOverlayColor,
            boolean hasLightMap,
            boolean isFullEmissive,
            boolean isParticle,
            boolean isEntity,
            boolean isArmor,
            boolean forceOpaqueAlpha,
            boolean isEntityShadow
    ) {
        if (hasUv2SkyLight) {
            defines.append("#define HYBRID_HAS_UV2_SKYLIGHT 1\n");
            defines.append("in float _hybridSkyLight;\n");
            defines.append("in float _hybridBlockLight;\n");
        }
        if (hasVertexNormal) {
            defines.append("#define HYBRID_HAS_VERTEX_NORMAL 1\n");
            defines.append("in vec3 _hybridWorldNormal;\n");
            defines.append("flat in uint _hybridPartSlot;\n");
        }
        if (stripBakedVertexLighting) {
            defines.append("#define HYBRID_HAS_RAW_COLOR 1\n");
            defines.append("in vec4 _hybridRawColor;\n");
        }
        if (hasCamRelPos) {
            defines.append("#define HYBRID_HAS_CAMREL_POS 1\n");
            defines.append("in vec3 _hybridCamRelPos;\n");
        }
        if (hasOverlayColor) {
            defines.append("#define HYBRID_HAS_OVERLAY_COLOR 1\n");
        }
        if (hasLightMap) {
            defines.append("#define HYBRID_HAS_LIGHTMAP 1\n");
        }
        if (isFullEmissive) {
            defines.append("#define HYBRID_FULL_EMISSIVE 1\n");
        }
        if (isParticle) {
            defines.append("#define HYBRID_IS_PARTICLE 1\n");
        }
        if (isEntity) {
            defines.append("#define HYBRID_IS_ENTITY 1\n");
        }
        if (isArmor) {
            defines.append("#define HYBRID_IS_ARMOR 1\n");
        }
        if (forceOpaqueAlpha) {
            defines.append("#define HYBRID_OPAQUE_ALPHA 1\n");
        }
        if (isEntityShadow) {
            defines.append("#define HYBRID_DISCARD_SHADOW 1\n");
        }
    }

    private static String wrapOrigMainAndAppendTemplate(
            String src,
            boolean stripBakedVertexLighting,
            boolean enableEntityPixelArtAa,
            String templateGlsl
    ) {
        int[] mainSpan = findUncommented(src, VOID_MAIN_PATTERN);
        if (mainSpan == null) {
            return src;
        }
        StringBuilder preMainMacros = new StringBuilder();
        preMainMacros.append("#define apply_fog(inC, sd, cd, es, ee, rs, re, fc) ((fc.a < -10.0) ? vec4(sd + cd + es + ee + rs + re) : (inC))\n");
        if (stripBakedVertexLighting) {
            preMainMacros.append("#define vertexColor _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorFront _hybridRawColor\n");
            preMainMacros.append("#define vertexPerFaceColorBack _hybridRawColor\n");
        }
        String mainBody = src.substring(mainSpan[1]);
        if (enableEntityPixelArtAa && hasUncommented(mainBody, ENTITY_SAMPLER0_CALL_PATTERN)) {
            preMainMacros.append(HYBRID_SAMPLE_ENTITY_TEX_GLSL);
            mainBody = replaceUncommentedAll(mainBody, ENTITY_SAMPLER0_CALL_PATTERN, "_hybridSampleEntityTex(Sampler0, texCoord0)");
        }
        String wrapped = src.substring(0, mainSpan[0]) + preMainMacros + "void _orig_main() {" + mainBody;
        String postMainUndefs = stripBakedVertexLighting
                ? "\n#undef vertexColor\n#undef vertexPerFaceColorFront\n#undef vertexPerFaceColorBack\n"
                : "\n";
        return wrapped + postMainUndefs + templateGlsl;
    }

    public static void patchHybridEntityCamUbo(List<UBO> ubos) {
        for (int i = 0; i < ubos.size(); i++) {
            UBO ubo = ubos.get(i);
            if ("HybridEntityCam".equals(ubo.name)) {
                AlignedStruct.Builder camStruct = new AlignedStruct.Builder();
                String[][] fields = {
                        {"mat4", "InvCurrMVP"},
                        {"mat4", "CurrUnjitteredVP"},
                        {"mat4", "PrevUnjitteredVP"},
                        {"vec4", "HybridCamDelta4"},
                        {"vec4", "HybridRenderSize4"}
                };
                for (String[] f : fields) {
                    Uniform.Info info = Uniform.createUniformInfo(f[0], f[1]);
                    info.setupSupplier();
                    camStruct.addUniform(info);
                }
                Uniform.Info metaInfo = Uniform.createUniformInfo("vec4", "HybridMovingEntityMeta");
                metaInfo.setupSupplier();
                camStruct.addUniform(metaInfo);
                Uniform.Info entInfo = Uniform.createUniformInfoArray("vec4", "HybridMovingEntities", 4, 96 * 4);
                entInfo.setupSupplier();
                camStruct.addUniform(entInfo);
                Uniform.Info partMatsInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartPrevMats", 4, ModelPartMotionTracker.PART_MATS_FLOAT_COUNT);
                partMatsInfo.setupSupplier();
                camStruct.addUniform(partMatsInfo);
                Uniform.Info partSelfLitInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartSelfLit", 4, ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4);
                partSelfLitInfo.setupSupplier();
                camStruct.addUniform(partSelfLitInfo);
                Uniform.Info partMetallicInfo = Uniform.createUniformInfoArray(
                        "vec4", "HybridPartMetallic", 4, ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4);
                partMetallicInfo.setupSupplier();
                camStruct.addUniform(partMetallicInfo);
                String[][] fwdFields = {
                        {"vec4", "HybridForwardSunDir"},
                        {"vec4", "HybridForwardSunCol"},
                        {"vec4", "HybridForwardSkyAmb"},
                        {"vec4", "HybridForwardDynPos"},
                        {"vec4", "HybridForwardDynCol"},
                        {"vec4", "HybridForwardBlockCol"},
                        {"vec4", "HybridForwardBlockPos"}
                };
                for (String[] f : fwdFields) {
                    Uniform.Info info = Uniform.createUniformInfo(f[0], f[1]);
                    info.setupSupplier();
                    camStruct.addUniform(info);
                }
                ubos.set(i, camStruct.buildUBO("HybridEntityCam", ubo.getBinding(), ubo.getStages()));
                return;
            }
        }
    }
}
