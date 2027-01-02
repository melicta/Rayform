package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.pipeline.BlendFunction;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.minecraft.resources.Identifier;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.framebuffer.MrtGbuffer;
import net.vulkanmod.vulkan.hybrid.atmosphere.AtmosphereManager;
import net.vulkanmod.vulkan.hybrid.atmosphere.WeatherSimulationManager;
import net.vulkanmod.vulkan.hybrid.rt.RtSpecularManager;
import net.vulkanmod.vulkan.hybrid.rt.SectionVertexMetaBuffer;
import net.vulkanmod.vulkan.hybrid.rt.SharcRadianceCache;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ShaderContractTest {

    private static final Path HYBRID_SHADERS_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/hybrid");
    private static final Path HYBRID_INCLUDES_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders/include/hybrid");
    private static final Path PARAMS_GLSL = HYBRID_INCLUDES_DIR.resolve("params.glsl");
    private static final Path CONSTANTS_GLSL = HYBRID_INCLUDES_DIR.resolve("constants.glsl");

    private static final Pattern INCLUDE_PATTERN = Pattern.compile("(?m)^\\s*#include\\s+\"([^\"]+)\"");
    private static final Pattern FIELD_PATTERN = Pattern.compile("\\b(mat4|vec4|ivec4|uvec4|float|int|uint)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*;");
    private static final Pattern R11_IMAGE_DECL_PATTERN = Pattern.compile(
            "layout\\s*\\([^)]*\\br11f_g11f_b10f\\b[^)]*\\)[^;]*\\bimage(?:1D|2D|3D|Cube|2DArray)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*;"
    );
    private static final Pattern IMAGE_STORE_PATTERN = Pattern.compile("\\bimageStore\\s*\\(\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*,");
    private static final Pattern MAIN_DECL_PATTERN = Pattern.compile("\\bvoid\\s+main\\s*\\(\\s*\\)");
    private static final Pattern CONST_ZERO_VEC4_PATTERN = Pattern.compile(
            "^vec4\\s*\\(\\s*0(?:\\.0*)?f?\\s*(?:,\\s*0(?:\\.0*)?f?\\s*,\\s*0(?:\\.0*)?f?\\s*(?:,\\s*(?:0|1)(?:\\.0*)?f?\\s*)?)?\\)$"
    );
    private static final Pattern FLOAT_CLAMP_UPPER_PATTERN = Pattern.compile(
            "\\bclamp\\s*\\([^,]+,[^,]+,\\s*(?:vec[234]\\s*\\(\\s*)?([0-9]+\\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)f?\\s*\\)?"
    );
    private static final Pattern FLOAT_MIN_UPPER_PATTERN = Pattern.compile(
            "\\bmin\\s*\\([^,]+,\\s*(?:vec[234]\\s*\\(\\s*)?([0-9]+\\.[0-9]*(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)f?\\s*\\)?"
    );
    private static final Pattern SANITIZE_RGB_CALL_PATTERN = Pattern.compile("\\bsanitizeRgb\\s*\\(");
    private static final Pattern IDENTIFIER_PATTERN = Pattern.compile("\\b([A-Za-z_][A-Za-z0-9_]*)\\b");
    private static final Pattern NUMERIC_LITERAL_PATTERN = Pattern.compile(
            "^\\s*([0-9]+(?:\\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|\\.[0-9]+(?:[eE][+-]?[0-9]+)?)[fF]?\\s*$"
    );
    private static final Pattern REVERSED_SMOOTHSTEP_PATTERN = Pattern.compile(
            "\\bsmoothstep\\s*\\(\\s*([+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)[fF]?\\s*,"
                    + "\\s*([+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)[fF]?\\s*,"
    );
    private static final Path ALL_SHADERS_DIR = Path.of("src/main/resources/assets/vulkanmod/shaders");
    /** Max finite value of the 10-bit (5e5m) B channel of B10G11R11_UFLOAT_PACK32 (R/G 11-bit: 65024.0). */
    private static final double B10G11R11_MAX_FINITE = 64512.0;
    private static final String B10G11R11_MAX_SAFE_NAME = "B10G11R11_MAX_SAFE";

    @Test
    void allHybridIncludesResolveViaSpirvCompilerClasspath() throws IOException {
        int checkedIncludes = 0;

        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh");
             Stream<Path> includeFiles = listMatching(HYBRID_INCLUDES_DIR, ".glsl")) {
            List<Path> allFiles = Stream.concat(shaderFiles, includeFiles).toList();
            assertFalse(allFiles.isEmpty(), "Expected hybrid shader/include files to exist");

            for (Path file : allFiles) {
                String src = Files.readString(file);
                Matcher m = INCLUDE_PATTERN.matcher(src);
                while (m.find()) {
                    String target = m.group(1);
                    String resourcePath = "/assets/vulkanmod/shaders/include/" + target;
                    try (InputStream in = SpirvCompiler.class.getResourceAsStream(resourcePath)) {
                        assertNotNull(
                                in,
                                () -> "Missing classpath include " + resourcePath + " referenced by " + file
                        );
                    }
                    checkedIncludes++;
                }
            }
        }

        assertTrue(checkedIncludes > 0, "Expected at least one #include directive in hybrid shaders");
    }

    @Test
    void deadShadersDoNotExist() {
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("step1_test.comp")), "step1_test.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("tonemap.comp")), "tonemap.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("weather_sim.comp")), "weather_sim.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_macro_update.comp")), "cloud_macro_update.comp must remain deleted");
        assertFalse(Files.exists(HYBRID_SHADERS_DIR.resolve("cloud_shadow_bsm.comp")), "cloud_shadow_bsm.comp must remain deleted");
    }

    @Test
    void allHybridShadersCompileToValidSpirv() throws IOException {
        int compiled = 0;
        try (Stream<Path> shaderFiles = listMatching(HYBRID_SHADERS_DIR, ".comp", ".vsh", ".fsh")) {
            List<Path> sorted = shaderFiles.sorted().toList();
            assertFalse(sorted.isEmpty(), "Expected hybrid shader files to exist");

            for (Path file : sorted) {
                String name = file.getFileName().toString();
                SpirvCompiler.ShaderKind kind;
                if (name.endsWith(".comp")) {
                    kind = SpirvCompiler.ShaderKind.COMPUTE_SHADER;
                } else if (name.endsWith(".vsh")) {
                    kind = SpirvCompiler.ShaderKind.VERTEX_SHADER;
                } else {
                    kind = SpirvCompiler.ShaderKind.FRAGMENT_SHADER;
                }
                String src = Files.readString(file);
                if (src.contains("SVGF_STREAM") && src.contains("ATROUS_STEP")) {
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "0", "ATROUS_STEP", "1"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "0", "ATROUS_STEP", "2"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "0", "ATROUS_STEP", "4"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "1", "ATROUS_STEP", "1"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "1", "ATROUS_STEP", "2"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "1", "ATROUS_STEP", "4"));
                    compiled += 6;
                } else if (src.contains("SVGF_STREAM")) {
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "0"));
                    compileAndAssertValid(name, src, kind, Map.of("SVGF_STREAM", "1"));
                    compiled += 2;
                } else if (src.contains("HYBRID_COMPOSITE_WET")) {
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_COMPOSITE_WET", "0"));
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_COMPOSITE_WET", "1"));
                    compiled += 2;
                } else if (src.contains("HYBRID_USE_RT")) {
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "0"));
                    compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "0"));
                    compiled += 2;
                    if (src.contains("HYBRID_RT_POSITION_FETCH")) {
                        compileAndAssertValid(name, src, kind, Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1"));
                        compiled++;
                    }
                    if (src.contains("HYBRID_SHARC_INT64_ATOMICS")) {
                        compileAndAssertValid(
                                name, src, kind,
                                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1", "HYBRID_SHARC_INT64_ATOMICS", "1")
                        );
                        compiled++;
                    }
                    if (src.contains("HYBRID_RT_FULL_SUN")) {
                        compileAndAssertValid(
                                name, src, kind,
                                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1", "HYBRID_RT_FULL_SUN", "1")
                        );
                        compiled++;
                    }
                    if (src.contains("HYBRID_SIGMA_SUN")) {
                        compileAndAssertValid(
                                name, src, kind,
                                Map.of("HYBRID_USE_RT", "0", "HYBRID_SIGMA_SUN", "1")
                        );
                        compileAndAssertValid(
                                name, src, kind,
                                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "0", "HYBRID_SIGMA_SUN", "1")
                        );
                        compileAndAssertValid(
                                name, src, kind,
                                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1", "HYBRID_SIGMA_SUN", "1")
                        );
                        compiled += 3;
                    }
                } else {
                    compileAndAssertValid(name, src, kind, null);
                    compiled++;
                    if (src.contains("HYBRID_SHARC_INT64_ATOMICS")) {
                        compileAndAssertValid(name, src, kind, Map.of("HYBRID_SHARC_INT64_ATOMICS", "1"));
                        compiled++;
                    }
                }
            }
        }
        assertTrue(compiled > 0, "Expected at least one hybrid shader compilation");
    }

    @Test
    void terrainTranslucentCompilesWithoutDualSrcBlend() throws IOException {
        Path translucent = HYBRID_SHADERS_DIR.resolve("terrain_translucent.fsh");
        assertTrue(Files.isRegularFile(translucent), "Missing shader: " + translucent);
        String src = Files.readString(translucent);
        assertTrue(src.contains("HYBRID_DUAL_SRC_BLEND"), "terrain_translucent.fsh must guard dual-src output with HYBRID_DUAL_SRC_BLEND");

        compileAndAssertValid(
                "terrain_translucent.fsh", src, SpirvCompiler.ShaderKind.FRAGMENT_SHADER,
                Map.of("HYBRID_USE_RT", "0", "HYBRID_DUAL_SRC_BLEND", "0")
        );
        compileAndAssertValid(
                "terrain_translucent.fsh", src, SpirvCompiler.ShaderKind.FRAGMENT_SHADER,
                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "0", "HYBRID_DUAL_SRC_BLEND", "0")
        );
        compileAndAssertValid(
                "terrain_translucent.fsh", src, SpirvCompiler.ShaderKind.FRAGMENT_SHADER,
                Map.of("HYBRID_USE_RT", "1", "HYBRID_RT_POSITION_FETCH", "1", "HYBRID_DUAL_SRC_BLEND", "0")
        );
    }

    @Test
    void hybridEntityShaderPatcherCompilesVanillaAndModdedShadersToSpirv() {
        String vanillaVsh = """
                #version 450
                layout(std140) uniform Globals {
                    mat4 ProjMat;
                    mat4 ModelViewMat;
                    vec4 Light0_Direction;
                    vec4 Light1_Direction;
                };
                in vec3 Position;
                in vec4 Color;
                in vec2 UV0;
                in ivec2 UV1;
                in ivec2 UV2;
                in vec3 Normal;
                out vec4 vertexColor;
                out vec4 lightMapColor;
                out vec4 overlayColor;
                out vec2 texCoord0;
                vec4 minecraft_mix_light(vec3 d0, vec3 d1, vec3 n, vec4 c) {
                    return c * max(0.4, dot(n, d0) * 0.5 + 0.5);
                }
                void main() {
                    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);
                    vertexColor = minecraft_mix_light(Light0_Direction.xyz, Light1_Direction.xyz, Normal, Color);
                    lightMapColor = vec4(vec3(float(UV2.x) / 240.0, float(UV2.y) / 240.0, float(UV2.y) / 240.0), 1.0);
                    overlayColor = vec4(float(UV1.x), float(UV1.y), 0.0, 1.0);
                    texCoord0 = UV0;
                }
                """;
        String vanillaFsh = """
                #version 450
                uniform sampler2D Sampler0;
                in vec4 vertexColor;
                in vec4 lightMapColor;
                in vec4 overlayColor;
                in vec2 texCoord0;
                out vec4 fragColor;
                void main() {
                    vec4 color = texture(Sampler0, texCoord0);
                    if (color.a < 0.1) {
                        discard;
                    }
                    color *= vertexColor;
                    color *= lightMapColor;
                    color.rgb = mix(overlayColor.rgb, color.rgb, overlayColor.a);
                    fragColor = color;
                }
                """;
        String moddedVsh = """
                #version 450
                layout(std140) uniform ModGlobals {
                    mat4 ProjMat;
                    mat4 ModelViewMat;
                };
                in vec3 Position;
                in vec4 Color;
                in vec2 UV0;
                in ivec2 UV2;
                in vec3 Normal;
                out vec4 modColor;
                out vec2 texCoord0;
                void main() {
                    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);
                    modColor = Color;
                    texCoord0 = UV0;
                }
                """;
        String moddedFsh = """
                #version 450
                uniform sampler2D Sampler0;
                in vec4 modColor;
                in vec2 texCoord0;
                layout(location = 0) out vec4 outColor;
                void main() {
                    vec4 sampled = texture(Sampler0, texCoord0) * modColor;
                    if (sampled.a < 0.05) {
                        discard;
                    }
                    outColor = sampled;
                }
                """;

        RenderPipeline vanillaPipeline = RenderPipeline.builder()
                .withLocation(Identifier.withDefaultNamespace("pipeline/entity_cutout"))
                .withVertexShader(Identifier.withDefaultNamespace("core/entity"))
                .withFragmentShader(Identifier.withDefaultNamespace("core/entity"))
                .withSampler("Sampler0")
                .withVertexFormat(DefaultVertexFormat.NEW_ENTITY, VertexFormat.Mode.QUADS)
                .build();

        RenderPipeline moddedPipeline = RenderPipeline.builder()
                .withLocation(Identifier.fromNamespaceAndPath("testmod", "pipeline/custom_mob_translucent"))
                .withVertexShader(Identifier.fromNamespaceAndPath("testmod", "core/custom_mob"))
                .withFragmentShader(Identifier.fromNamespaceAndPath("testmod", "core/custom_mob"))
                .withSampler("Sampler0")
                .withBlend(BlendFunction.TRANSLUCENT)
                .withVertexFormat(DefaultVertexFormat.NEW_ENTITY, VertexFormat.Mode.QUADS)
                .build();

        boolean prevSupported = DeviceManager.hybridSupported;
        DeviceManager.hybridSupported = true;
        try {
            HybridEntityShaderPatcher.PatchedShaders vanillaPatched = HybridEntityShaderPatcher.patchIfEligible(
                    vanillaPipeline,
                    Identifier.withDefaultNamespace("core/entity"),
                    vanillaVsh,
                    vanillaFsh
            );
            assertNotNull(vanillaPatched.mrtFshSrc(), "Vanilla entity MRT shader must be generated");
            assertNotNull(vanillaPatched.fwdFshSrc(), "Vanilla entity Forward HDR shader must be generated");
            assertTrue(vanillaPatched.mrtFshSrc().contains("_mrtAlbedo"));
            assertTrue(vanillaPatched.fwdFshSrc().contains("_fwdHdrColor"));
            assertTrue(vanillaPatched.mrtFshSrc().contains("_hybridSampleEntityTex"));

            compileAndAssertValid("synthetic_vanilla_entity.vsh", vanillaPatched.vshSrc(), SpirvCompiler.ShaderKind.VERTEX_SHADER, null);
            compileAndAssertValid("synthetic_vanilla_entity.fsh", vanillaPatched.fshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);
            compileAndAssertValid("synthetic_vanilla_entity_mrt.fsh", vanillaPatched.mrtFshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);
            compileAndAssertValid("synthetic_vanilla_entity_fwd.fsh", vanillaPatched.fwdFshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);

            HybridEntityShaderPatcher.PatchedShaders moddedPatched = HybridEntityShaderPatcher.patchIfEligible(
                    moddedPipeline,
                    Identifier.fromNamespaceAndPath("testmod", "core/custom_mob"),
                    moddedVsh,
                    moddedFsh
            );
            assertNotNull(moddedPatched.mrtFshSrc(), "Modded custom outColor MRT shader must be generated");
            assertNotNull(moddedPatched.fwdFshSrc(), "Modded custom outColor Forward HDR shader must be generated");
            assertTrue(moddedPatched.mrtFshSrc().contains("#define _HYBRID_FRAG_OUT outColor"));
            assertTrue(moddedPatched.fwdFshSrc().contains("#define _HYBRID_FRAG_OUT outColor"));

            compileAndAssertValid("synthetic_modded_entity.vsh", moddedPatched.vshSrc(), SpirvCompiler.ShaderKind.VERTEX_SHADER, null);
            compileAndAssertValid("synthetic_modded_entity.fsh", moddedPatched.fshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);
            compileAndAssertValid("synthetic_modded_entity_mrt.fsh", moddedPatched.mrtFshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);
            compileAndAssertValid("synthetic_modded_entity_fwd.fsh", moddedPatched.fwdFshSrc(), SpirvCompiler.ShaderKind.FRAGMENT_SHADER, null);
        } finally {
            DeviceManager.hybridSupported = prevSupported;
        }
    }

    private static void compileAndAssertValid(
            String name,
            String src,
            SpirvCompiler.ShaderKind kind,
            Map<String, String> defines
    ) {
        SpirvCompiler.SPIRV spirv = (defines == null)
                ? SpirvCompiler.compileShader(name, src, kind)
                : SpirvCompiler.compileShader(name, src, kind, defines);
        try {
            assertNotNull(spirv, () -> "Null SPIRV returned for " + name + " defines=" + defines);
            assertNotNull(spirv.bytecode(), () -> "Null SPIRV bytecode for " + name + " defines=" + defines);
            assertTrue(spirv.bytecode().remaining() > 0, () -> "Empty SPIRV bytecode for " + name + " defines=" + defines);
        } finally {
            if (spirv != null) {
                spirv.free();
            }
        }
    }

    @Test
    void b10g11r11WritersSanitizeBeforeImageStore() throws IOException {
        List<String> checkedShaders = new ArrayList<>();
        try (Stream<Path> compFiles = listMatching(HYBRID_SHADERS_DIR, ".comp")) {
            List<Path> sorted = compFiles.sorted().toList();
            assertFalse(sorted.isEmpty(), "Expected compute shaders to exist");

            for (Path path : sorted) {
                String rawSrc = Files.readString(path);
                String src = stripGlslComments(rawSrc);
                if (!src.contains("r11f_g11f_b10f")) {
                    continue;
                }
                String name = path.getFileName().toString();
                checkedShaders.add(name);

                Set<String> r11Images = new HashSet<>();
                Matcher declMatcher = R11_IMAGE_DECL_PATTERN.matcher(src);
                while (declMatcher.find()) {
                    r11Images.add(declMatcher.group(1));
                }
                assertFalse(r11Images.isEmpty(), name + " declares r11f_g11f_b10f but no matching image variable was parsed");

                Matcher mainMatcher = MAIN_DECL_PATTERN.matcher(src);
                int mainIdx = mainMatcher.find() ? mainMatcher.start() : 0;

                int r11StoreCount = 0;
                Matcher storeMatcher = IMAGE_STORE_PATTERN.matcher(src);
                while (storeMatcher.find()) {
                    String imgName = storeMatcher.group(1);
                    if (!r11Images.contains(imgName)) {
                        continue;
                    }
                    r11StoreCount++;

                    int openParen = src.indexOf('(', storeMatcher.start());
                    int closeParen = findMatchingParen(src, openParen);
                    assertTrue(closeParen > openParen, name + " has malformed imageStore call for " + imgName);

                    String callArgs = src.substring(openParen + 1, closeParen);
                    String valueArg = extractThirdArgument(callArgs).trim();
                    if (CONST_ZERO_VEC4_PATTERN.matcher(valueArg).matches()) {
                        continue;
                    }

                    int scopeStart = (storeMatcher.start() >= mainIdx) ? mainIdx : 0;
                    String scope = src.substring(scopeStart, storeMatcher.start());
                    boolean ok = isB10G11R11SafeStoreValue(valueArg, scope);

                    assertTrue(
                            ok,
                            () -> name + " must sanitize the imageStore value to r11f_g11f_b10f image '" + imgName
                                    + "' at the store (or in the immediately preceding assignment of the stored variable) via "
                                    + "sanitizeRgb(v, B10G11R11_MAX_SAFE | literal <= 64512.0) or isnan/isinf + upper clamp "
                                    + "<= 64512.0 (arg: " + valueArg + ")"
                    );
                }

                assertTrue(r11StoreCount > 0, name + " declares r11f_g11f_b10f image(s) " + r11Images + " but has no imageStore");
            }
        }

        assertTrue(
                checkedShaders.size() >= 6,
                () -> "Expected at least 6 r11f_g11f_b10f compute shaders, found " + checkedShaders.size() + ": " + checkedShaders
        );
        assertTrue(
                checkedShaders.contains("bloom_downsample.comp"),
                () -> "Expected bloom_downsample.comp in r11f_g11f_b10f shader list: " + checkedShaders
        );
        assertTrue(
                checkedShaders.contains("bloom_upsample.comp"),
                () -> "Expected bloom_upsample.comp in r11f_g11f_b10f shader list: " + checkedShaders
        );
    }

    @Test
    void b10g11r11MaxSafeConstantIsBelowTenBitMaxFinite() throws IOException {
        String src = stripGlslComments(Files.readString(HYBRID_INCLUDES_DIR.resolve("common.glsl")));
        Matcher m = Pattern.compile("\\bconst\\s+float\\s+" + B10G11R11_MAX_SAFE_NAME
                + "\\s*=\\s*([0-9]+(?:\\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)[fF]?\\s*;").matcher(src);
        assertTrue(m.find(), "common.glsl must define const float " + B10G11R11_MAX_SAFE_NAME);
        double val = Double.parseDouble(m.group(1));
        assertTrue(val > 0.0 && val < B10G11R11_MAX_FINITE,
                B10G11R11_MAX_SAFE_NAME + " must be strictly below the 10-bit B max finite 64512.0, got " + val);
    }

    @Test
    void noReversedLiteralSmoothstepBounds() throws IOException {
        // GLSL 4.50 §8.3: smoothstep(edge0, edge1, x) is undefined if edge0 >= edge1.
        List<String> violations = new ArrayList<>();
        int scanned = 0;
        try (Stream<Path> files = Files.walk(ALL_SHADERS_DIR)) {
            List<Path> sorted = files.filter(Files::isRegularFile).filter(p -> {
                String n = p.getFileName().toString();
                return n.endsWith(".comp") || n.endsWith(".vsh") || n.endsWith(".fsh") || n.endsWith(".glsl");
            }).sorted().toList();
            for (Path path : sorted) {
                scanned++;
                String src = stripGlslComments(Files.readString(path));
                Matcher m = REVERSED_SMOOTHSTEP_PATTERN.matcher(src);
                while (m.find()) {
                    double edge0 = Double.parseDouble(m.group(1));
                    double edge1 = Double.parseDouble(m.group(2));
                    if (edge0 >= edge1) {
                        int line = 1;
                        for (int i = 0; i < m.start(); i++) {
                            if (src.charAt(i) == '\n') {
                                line++;
                            }
                        }
                        violations.add(ALL_SHADERS_DIR.relativize(path) + ":" + line + " " + m.group());
                    }
                }
            }
        }
        assertTrue(scanned > 0, "Expected shader files to scan under " + ALL_SHADERS_DIR);
        assertTrue(violations.isEmpty(),
                () -> "Reversed literal smoothstep(edge0 >= edge1) is UB (use 1.0 - smoothstep(lo, hi, x)): " + violations);
    }

    @Test
    void rtCommonDefinesMaskConstantsWithoutRayQueryParameterBug() throws IOException {
        Path rtCommon = HYBRID_INCLUDES_DIR.resolve("rt_common.glsl");
        assertTrue(Files.isRegularFile(rtCommon), "Missing header: " + rtCommon);
        String src = Files.readString(rtCommon);
        assertTrue(src.contains("RT_MASK_SOLID"), "rt_common.glsl must define RT_MASK_SOLID");
        assertTrue(src.contains("RT_MASK_LEAVES"), "rt_common.glsl must define RT_MASK_LEAVES");
        assertTrue(src.contains("RT_MASK_GLASS"), "rt_common.glsl must define RT_MASK_GLASS");
        assertTrue(src.contains("RT_MASK_ENTITY"), "rt_common.glsl must define RT_MASK_ENTITY");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*accelerationStructureEXT").matcher(src).find(),
                "rt_common.glsl must reference global tlas instead of passing accelerationStructureEXT as a parameter"
        );
    }

    @Test
    void rtHitFetchDefinesBdaContractsWithoutRayQueryParameterBug() throws IOException {
        Path rtHitFetch = HYBRID_INCLUDES_DIR.resolve("rt_hit_fetch.glsl");
        assertTrue(Files.isRegularFile(rtHitFetch), "Missing header: " + rtHitFetch);
        String src = Files.readString(rtHitFetch);
        assertTrue(src.contains("RtSectionVertexMeta"), "rt_hit_fetch.glsl must define RtSectionVertexMeta");
        assertTrue(src.contains("RtTerrainVertexWords"), "rt_hit_fetch.glsl must define RtTerrainVertexWords");
        assertTrue(src.contains("rtTraceDetailedOpaque"), "rt_hit_fetch.glsl must define rtTraceDetailedOpaque");
        assertTrue(src.contains("rtSampleDistantSurface"), "rt_hit_fetch.glsl must define rtSampleDistantSurface");
        assertTrue(src.contains("RT_META_BINDING"), "rt_hit_fetch.glsl must use RT_META_BINDING");
        assertTrue(
                src.contains("RT_MAX_META_SLOTS = " + SectionVertexMetaBuffer.MAX_SLOTS + "u"),
                "rt_hit_fetch.glsl RT_MAX_META_SLOTS must match SectionVertexMetaBuffer.MAX_SLOTS"
        );
        assertTrue(
                src.contains("RT_INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFFu"),
                "rt_hit_fetch.glsl must define RT_INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFFu (bit 23 clear)"
        );
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float)\\s+rt[A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                "rt_hit_fetch.glsl must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
        );
    }

    @Test
    void phase4SpecularAndSharcContractsAreValid() throws IOException {
        List<String> headers = List.of("specular_common.glsl", "sharc_common.glsl");
        for (String name : headers) {
            Path path = HYBRID_INCLUDES_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing header: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        List<String> shaders = List.of(
                "rt_specular_half.comp",
                "spec_ssr_half.comp",
                "spec_rt_trace_shade.comp",
                "specular_denoise.comp",
                "sharc_update.comp",
                "sharc_resolve.comp",
                "hiz_build_p1.comp",
                "hiz_build_p2.comp",
                "spec_tile_classify.comp",
                "ref_pathtracer.comp",
                "regir_cell_update.comp",
                "direct_sun_rt.comp",
                "sigma_sun_denoise.comp"
        );
        for (String name : shaders) {
            Path path = HYBRID_SHADERS_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing shader: " + path);
            String src = Files.readString(path);
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rain_streak.fsh", "rain_splash_drop.fsh", "rain_splash_jet.fsh", "rain_splash_sub.fsh", "rain_sim.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            assertFalse(
                    Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                    name + " must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
            );
        }

        for (String name : List.of("rt_specular_half.comp", "spec_ssr_half.comp", "spec_rt_trace_shade.comp", "specular_denoise.comp", "direct_sun_rt.comp", "sigma_sun_denoise.comp")) {
            String src = Files.readString(HYBRID_SHADERS_DIR.resolve(name));
            int sanitizeIdx = src.indexOf("sanitizeRgb(");
            int lastStoreIdx = src.lastIndexOf("imageStore(");
            assertTrue(sanitizeIdx >= 0, name + " must call sanitizeRgb");
            assertTrue(lastStoreIdx >= 0, name + " must call imageStore");
            assertTrue(sanitizeIdx < lastStoreIdx, name + " must sanitize RGB before imageStore");
        }

        // Wave 0C contracts: 524288 world-locked 6-face SHaRC & rain RT moved out of rain_streak.vsh into rain_sim.comp
        assertEquals(524288, SharcRadianceCache.CAPACITY, "SharcRadianceCache.CAPACITY must be 524288");
        String rainStreakSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("rain_streak.vsh")));
        assertFalse(rainStreakSrc.contains("GL_EXT_ray_query"),
                "rain_streak.vsh must not trace ray queries in vertex shader (moved to rain_sim.comp)");
        assertFalse(rainStreakSrc.contains("accelerationStructureEXT"),
                "rain_streak.vsh must not bind TLAS in vertex shader");
        String sharcCommonSrc = stripGlslComments(Files.readString(HYBRID_INCLUDES_DIR.resolve("sharc_common.glsl")));
        assertTrue(sharcCommonSrc.contains("sharcComputeWorldKey"),
                "sharc_common.glsl must define world-locked key helper sharcComputeWorldKey");
        assertTrue(sharcCommonSrc.contains("encodeFace6"),
                "sharc_common.glsl must encode 6-face normals via encodeFace6");
        assertTrue(sharcCommonSrc.contains("HYBRID_SHARC_INT64_ATOMICS"),
                "sharc_common.glsl must gate 64-bit atomic CAS behind HYBRID_SHARC_INT64_ATOMICS");
    }

    @Test
    void reblurDualHistoryMomentsUseRgba16fContracts() throws IOException {
        String svgfTempSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("svgf_temporal.comp")));
        assertTrue(svgfTempSrc.contains("layout (binding = 11, rgba16f) uniform writeonly image2D outMomentsCurr"),
                "svgf_temporal.comp must store ReBLUR dual-history moments in RGBA16F at binding 11");
        assertFalse(svgfTempSrc.contains("maxAllowedLum"),
                "svgf_temporal.comp must never clamp current radiance down to stale history");

        String specDenoiseSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("specular_denoise.comp")));
        assertTrue(specDenoiseSrc.contains("layout (binding = 9, rgba16f) uniform writeonly image2D outSpecMoments"),
                "specular_denoise.comp must store ReBLUR specular moments in RGBA16F");
        assertTrue(specDenoiseSrc.contains("passIdx == 2"),
                "specular_denoise.comp must support 2-pass spatial lobe-footprint filtering");

        String svgfMgrSrc = Files.readString(Path.of("src/main/java/net/vulkanmod/vulkan/hybrid/SvgfDenoiserManager.java"));
        assertFalse(svgfMgrSrc.contains("VK_FORMAT_R32G32_SFLOAT"),
                "SvgfDenoiserManager must allocate moments in VK_FORMAT_R16G16B16A16_SFLOAT");

        String specMgrSrc = Files.readString(Path.of("src/main/java/net/vulkanmod/vulkan/hybrid/rt/RtSpecularManager.java"));
        assertFalse(specMgrSrc.contains("VK_FORMAT_R32G32_SFLOAT"),
                "RtSpecularManager must allocate specularMoments in VK_FORMAT_R16G16B16A16_SFLOAT");
    }

    @Test
    void entityLightingHeaderDefinesCanonicalContractsWithoutRayQueryParameterBug() throws IOException {
        Path entityLighting = HYBRID_INCLUDES_DIR.resolve("entity_lighting.glsl");
        assertTrue(Files.isRegularFile(entityLighting), "Missing header: " + entityLighting);
        String src = Files.readString(entityLighting);
        assertTrue(src.contains("HYBRID_DECLARE_DYN_LIGHTS_SSBO"), "entity_lighting.glsl must define HYBRID_DECLARE_DYN_LIGHTS_SSBO");
        assertTrue(src.contains("HYBRID_DECLARE_ENTITY_CAPSULES_SSBO"), "entity_lighting.glsl must define HYBRID_DECLARE_ENTITY_CAPSULES_SSBO");
        assertTrue(src.contains("evalDynamicLightAtten"), "entity_lighting.glsl must define evalDynamicLightAtten");
        assertTrue(src.contains("evalCapsuleIndirectVisibility"), "entity_lighting.glsl must define evalCapsuleIndirectVisibility");
        assertTrue(src.contains("evalCapsuleDirectionalShadow"), "entity_lighting.glsl must define evalCapsuleDirectionalShadow");
        assertFalse(
                Pattern.compile("\\b(bool|vec3|void|float|uvec2)\\s+[A-Za-z_][A-Za-z0-9_]*\\s*\\([^)]*(accelerationStructureEXT|rayQueryEXT)").matcher(src).find(),
                "entity_lighting.glsl must never pass accelerationStructureEXT or rayQueryEXT as function parameters"
        );
    }

    @Test
    void paramsGlslMacroByteSizesMatchJavaManagerConstants() throws IOException {
        String src = Files.readString(PARAMS_GLSL);
        int giPrefilterParamsBytes = readStaticInt(GiManager.class, "PREFILTER_PARAMS_BYTES");
        assertEquals(32, giPrefilterParamsBytes, "GiManager.PREFILTER_PARAMS_BYTES must be 32 bytes");

        Map<String, Integer> expected = Map.ofEntries(
                Map.entry("HYBRID_DIRECT_LIGHT_PARAMS_FIELDS", DirectLightManager.PARAMS_BYTES),
                Map.entry("HYBRID_GI_PARAMS_FIELDS", GiManager.PARAMS_BYTES),
                Map.entry("HYBRID_GI_PREFILTER_PARAMS_FIELDS", giPrefilterParamsBytes),
                Map.entry("HYBRID_VOLUMETRIC_PARAMS_FIELDS", VolumetricManager.PARAMS_BYTES),
                Map.entry("HYBRID_SVGF_PARAMS_FIELDS", SvgfDenoiserManager.PARAMS_BYTES),
                Map.entry("HYBRID_UPSCALER_PARAMS_FIELDS", PostProcessManager.PARAMS_BYTES),
                Map.entry("HYBRID_SPECULAR_PARAMS_FIELDS", RtSpecularManager.PARAMS_BYTES),
                Map.entry("HYBRID_SHARC_PARAMS_FIELDS", SharcRadianceCache.PARAMS_BYTES),
                Map.entry("HYBRID_RAIN_PARAMS_FIELDS", RainParticleManager.PARAMS_BYTES),
                Map.entry("HYBRID_ATMOSPHERE_PARAMS_FIELDS", AtmosphereManager.PARAMS_BYTES),
                Map.entry("HYBRID_WEATHER_PARAMS_FIELDS", WeatherSimulationManager.PARAMS_BYTES),
                Map.entry("HYBRID_REGIR_PARAMS_FIELDS", LightGridManager.REGIR_PARAMS_BYTES)
        );

        for (Map.Entry<String, Integer> entry : expected.entrySet()) {
            String macroName = entry.getKey();
            int javaBytes = entry.getValue();
            int glslBytes = computeMacroByteSize(src, macroName);
            assertEquals(javaBytes, glslBytes, "std430 byte size mismatch for " + macroName);
        }

        String exposureSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("exposure_adapt.comp")));
        assertTrue(exposureSrc.contains("#include \"hybrid/params.glsl\""),
                "exposure_adapt.comp must include hybrid/params.glsl");
        assertTrue(exposureSrc.contains("HYBRID_UPSCALER_PARAMS_FIELDS"),
                "exposure_adapt.comp must use HYBRID_UPSCALER_PARAMS_FIELDS");

        String prefilterSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("gi_prefilter.comp")));
        assertTrue(prefilterSrc.contains("#include \"hybrid/params.glsl\""),
                "gi_prefilter.comp must include hybrid/params.glsl");
        assertTrue(prefilterSrc.contains("HYBRID_GI_PREFILTER_PARAMS_FIELDS"),
                "gi_prefilter.comp must use HYBRID_GI_PREFILTER_PARAMS_FIELDS");

        String regirSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("regir_cell_update.comp")));
        assertTrue(regirSrc.contains("#include \"hybrid/params.glsl\""),
                "regir_cell_update.comp must include hybrid/params.glsl");
        assertTrue(regirSrc.contains("HYBRID_REGIR_PARAMS_FIELDS"),
                "regir_cell_update.comp must use HYBRID_REGIR_PARAMS_FIELDS");
    }

    @Test
    void emissiveLightStructIsCanonical64BytesDefinedOnceInLightCommon() throws IOException {
        int words = readStaticInt(LightGridManager.class, "LIGHT_STRUCT_WORDS");
        int bytes = readStaticInt(LightGridManager.class, "LIGHT_STRUCT_BYTES");
        assertEquals(16, words, "LightGridManager.LIGHT_STRUCT_WORDS must be 16 (64 B EmissiveLightPatch)");
        assertEquals(64, bytes, "LightGridManager.LIGHT_STRUCT_BYTES must be 64");

        Pattern structDef = Pattern.compile("\\bstruct\\s+EmissiveLight\\s*\\{([^}]*)\\}");
        List<String> definingFiles = new ArrayList<>();
        String canonicalBody = null;
        try (Stream<Path> files = Files.walk(ALL_SHADERS_DIR)) {
            List<Path> sorted = files.filter(Files::isRegularFile).filter(p -> {
                String n = p.getFileName().toString();
                return n.endsWith(".comp") || n.endsWith(".vsh") || n.endsWith(".fsh") || n.endsWith(".glsl");
            }).sorted().toList();
            for (Path p : sorted) {
                String stripped = stripGlslComments(Files.readString(p));
                Matcher m = structDef.matcher(stripped);
                while (m.find()) {
                    String rel = ALL_SHADERS_DIR.relativize(p).toString().replace('\\', '/');
                    definingFiles.add(rel);
                    canonicalBody = m.group(1);
                }
            }
        }
        assertEquals(
                List.of("include/hybrid/light_common.glsl"),
                definingFiles,
                "struct EmissiveLight must have exactly one canonical definition in include/hybrid/light_common.glsl"
        );
        assertNotNull(canonicalBody);

        int structBytes = 0;
        Matcher fieldMatcher = FIELD_PATTERN.matcher(canonicalBody);
        while (fieldMatcher.find()) {
            String type = fieldMatcher.group(1);
            structBytes += switch (type) {
                case "mat4" -> 64;
                case "vec4", "ivec4", "uvec4" -> 16;
                case "float", "int", "uint" -> 4;
                default -> throw new IllegalStateException("Unsupported type in EmissiveLight: " + type);
            };
        }
        assertEquals(64, structBytes, "Canonical struct EmissiveLight std430 size must equal 64 bytes");
    }

    @Test
    void environmentStateHasZeroHotPathAsFloatBufferCalls() throws IOException {
        Path envStatePath = Path.of("src/main/java/net/vulkanmod/vulkan/hybrid/EnvironmentState.java");
        assertTrue(Files.isRegularFile(envStatePath), "Missing source file: " + envStatePath);
        String stripped = stripGlslComments(Files.readString(envStatePath));
        assertFalse(
                stripped.contains(".asFloatBuffer("),
                "EnvironmentState.java must not allocate FloatBuffer views via .asFloatBuffer() on hot paths"
        );
    }

    @Test
    void upscalerAndPostProcessParamSizesMatch() {
        int upscalerParamsBytes = readStaticInt(UpscalerManager.class, "PARAMS_BYTES");
        assertEquals(
                PostProcessManager.PARAMS_BYTES,
                upscalerParamsBytes,
                "UpscalerManager.PARAMS_BYTES must match PostProcessManager.PARAMS_BYTES"
        );
    }

    @Test
    void constantsGlslMatchesJavaLimits() throws IOException {
        assertTrue(Files.isRegularFile(CONSTANTS_GLSL), "Missing header: " + CONSTANTS_GLSL);
        String src = stripGlslComments(Files.readString(CONSTANTS_GLSL));

        assertEquals(HybridConfig.VOXEL_VOLUME_DIM, parseGlslIntConst(src, "VOXEL_VOLUME_DIM"),
                "constants.glsl VOXEL_VOLUME_DIM must match HybridConfig.VOXEL_VOLUME_DIM");
        assertEquals(HybridConfig.VOXEL_VOLUME_DIM - 1, parseGlslIntConst(src, "VOXEL_VOLUME_MASK"),
                "constants.glsl VOXEL_VOLUME_MASK must match HybridConfig.VOXEL_VOLUME_DIM - 1");
        assertEquals(DynamicEntityLightManager.MAX_DYNAMIC_LIGHTS, parseGlslIntConst(src, "MAX_DYN_LIGHTS"),
                "constants.glsl MAX_DYN_LIGHTS must match DynamicEntityLightManager.MAX_DYNAMIC_LIGHTS");
        assertEquals(SharcRadianceCache.CAPACITY, parseGlslIntConst(src, "SHARC_TABLE_CAPACITY"),
                "constants.glsl SHARC_TABLE_CAPACITY must match SharcRadianceCache.CAPACITY");
        assertEquals(readStaticFloat(VolumetricManager.class, "FROXEL_NEAR"), parseGlslFloatConst(src, "FROXEL_NEAR_M"), 1e-5f,
                "constants.glsl FROXEL_NEAR_M must match VolumetricManager.FROXEL_NEAR");
        assertEquals(readStaticFloat(VolumetricManager.class, "FROXEL_FAR"), parseGlslFloatConst(src, "FROXEL_FAR_M"), 1e-4f,
                "constants.glsl FROXEL_FAR_M must match VolumetricManager.FROXEL_FAR");
        assertEquals(2048.0f, parseGlslFloatConst(src, "AP_MAX_DIST_M"), 1e-4f,
                "constants.glsl AP_MAX_DIST_M must match expected aerial perspective max distance (2048.0m)");
        assertEquals(ShadowMap.FAR_RESOLUTION, parseGlslIntConst(src, "SHADOW_FAR_RES"),
                "constants.glsl SHADOW_FAR_RES must match ShadowMap.FAR_RESOLUTION");

        assertEquals(0, parseGlslIntConst(src, "GBUF_MAT_SKY"),
                "constants.glsl GBUF_MAT_SKY must be 0u (clear value vec4(0.0) decodes cleanly as sky)");
        assertEquals(14, parseGlslIntConst(src, "GBUF_MAT_PARTICLE"),
                "constants.glsl GBUF_MAT_PARTICLE must be 14u (disjoint from GBUF_MAT_SKY == 0u)");
        assertEquals(HybridConfig.MAT_SOLID, parseGlslIntConst(src, "GBUF_MAT_SOLID"));
        assertEquals(HybridConfig.MAT_LEAVES, parseGlslIntConst(src, "GBUF_MAT_LEAVES"));
        assertEquals(HybridConfig.MAT_WATER, parseGlslIntConst(src, "GBUF_MAT_WATER"));
        assertEquals(HybridConfig.MAT_EMISSIVE, parseGlslIntConst(src, "GBUF_MAT_EMISSIVE"));
        assertEquals(HybridConfig.MAT_FOLIAGE, parseGlslIntConst(src, "GBUF_MAT_FOLIAGE"));
        assertEquals(HybridConfig.MAT_ENTITY, parseGlslIntConst(src, "GBUF_MAT_ENTITY"));
        assertEquals(HybridConfig.MAT_ENTITY_METAL, parseGlslIntConst(src, "GBUF_MAT_ENTITY_METAL"));
        assertEquals(HybridConfig.MAT_GBUF_POLISHED, parseGlslIntConst(src, "GBUF_MAT_POLISHED"));
        assertEquals(HybridConfig.MAT_GBUF_METAL, parseGlslIntConst(src, "GBUF_MAT_METAL"));
    }

    @Test
    void restirTemporalAndDirectShareLightEval() throws IOException {
        Path lightCommon = HYBRID_INCLUDES_DIR.resolve("light_common.glsl");
        Path temporal = HYBRID_SHADERS_DIR.resolve("restir_di_temporal.comp");
        Path direct = HYBRID_SHADERS_DIR.resolve("direct_lighting.comp");

        assertTrue(Files.isRegularFile(lightCommon), "Missing header: " + lightCommon);
        assertTrue(Files.isRegularFile(temporal), "Missing shader: " + temporal);
        assertTrue(Files.isRegularFile(direct), "Missing shader: " + direct);

        String lightCommonSrc = stripGlslComments(Files.readString(lightCommon));
        String temporalSrc = stripGlslComments(Files.readString(temporal));
        String directSrc = stripGlslComments(Files.readString(direct));

        assertTrue(
                Pattern.compile("\\b(?:void|float|vec[234]|bool)\\s+evalRestirLightContribAndPdf\\s*\\(")
                        .matcher(lightCommonSrc)
                        .find(),
                "light_common.glsl must define evalRestirLightContribAndPdf(...)"
        );
        assertTrue(
                temporalSrc.contains("evalRestirLightContribAndPdf("),
                "restir_di_temporal.comp must call evalRestirLightContribAndPdf("
        );
        assertTrue(
                directSrc.contains("evalRestirLightContribAndPdf("),
                "direct_lighting.comp must call evalRestirLightContribAndPdf("
        );
    }

    @Test
    void terrainShadersAndPipelineConfigsUseIvec2TextureSize() throws IOException {
        List<String> terrainShaders = List.of(
                "terrain_gbuffer.fsh",
                "terrain_gbuffer_solid.fsh",
                "shadow_terrain.fsh"
        );
        Pattern ivec2TextureSize = Pattern.compile("\\bivec2\\s+TextureSize\\s*;");
        Pattern vec2TextureSize = Pattern.compile("\\bvec2\\s+TextureSize\\s*;");

        for (String name : terrainShaders) {
            Path path = HYBRID_SHADERS_DIR.resolve(name);
            assertTrue(Files.isRegularFile(path), "Missing shader: " + path);
            String src = stripGlslComments(Files.readString(path));
            assertTrue(
                    ivec2TextureSize.matcher(src).find(),
                    name + " must declare `ivec2 TextureSize;` to match VRenderSystem.setTextureSize() int32 bytes"
            );
            assertFalse(
                    vec2TextureSize.matcher(src).find(),
                    name + " must not declare `vec2 TextureSize;` (reinterprets int32 atlas dims as subnormal floats)"
            );
        }

        Path pipelineConfigs = Path.of("src/main/java/net/vulkanmod/render/shader/PipelineConfigs.java");
        assertTrue(Files.isRegularFile(pipelineConfigs), "Missing source file: " + pipelineConfigs);
        String pcSrc = stripGlslComments(Files.readString(pipelineConfigs));
        assertTrue(
                Pattern.compile("\\.addUniform\\(\\s*\"ivec2\"\\s*,\\s*\"TextureSize\"\\s*\\)").matcher(pcSrc).find(),
                "PipelineConfigs.java must declare .addUniform(\"ivec2\", \"TextureSize\")"
        );
        assertFalse(
                Pattern.compile("\\.addUniform\\(\\s*\"vec2\"\\s*,\\s*\"TextureSize\"\\s*\\)").matcher(pcSrc).find(),
                "PipelineConfigs.java must not declare .addUniform(\"vec2\", \"TextureSize\")"
        );
    }

    @Test
    void wave1aGNormalMatUnorm16AndMaterialAtlasContractsAreValid() throws IOException {
        assertEquals(
                org.lwjgl.vulkan.VK10.VK_FORMAT_R16G16B16A16_UNORM,
                MrtGbuffer.NORMAL_MAT_FORMAT,
                "MrtGbuffer.NORMAL_MAT_FORMAT must be VK_FORMAT_R16G16B16A16_UNORM for bit-exact UNORM16 gNormalMat"
        );

        String commonSrc = stripGlslComments(Files.readString(HYBRID_INCLUDES_DIR.resolve("common.glsl")));
        for (String helper : List.of(
                "octEncode(", "octDecode(",
                "packGNormalMatUnorm16(", "unpackGNormalMatUnorm16(",
                "unpackGNormalMatValid(", "unpackGNormalMatNormal(",
                "unpackGNormalMatId(", "unpackGNormalMatSky(", "unpackGNormalMatPbr("
        )) {
            assertTrue(commonSrc.contains(helper), "common.glsl must define " + helper);
        }

        String specCommonSrc = stripGlslComments(Files.readString(HYBRID_INCLUDES_DIR.resolve("specular_common.glsl")));
        assertTrue(specCommonSrc.contains("evalLabPbrF0Metallic("),
                "specular_common.glsl must define evalLabPbrF0Metallic for LabPBR 1.3 metals 230..255");
        assertTrue(specCommonSrc.contains("evalSpecularMaterialPbrWet("),
                "specular_common.glsl must define evalSpecularMaterialPbrWet");

        String specDenoiseSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("specular_denoise.comp")));
        assertTrue(specDenoiseSrc.contains("shared uvec2 sNormMat["),
                "specular_denoise.comp must store gNormalMat in shared uvec2 via packUnorm2x16 (never f16vec4)");
        assertFalse(specDenoiseSrc.contains("shared f16vec4 sNormMat["),
                "specular_denoise.comp must not store UNORM16 gNormalMat in f16vec4 SMEM");

        // Block uMaterialAtlas binding lockstep
        for (String terrainShader : List.of("terrain_gbuffer.fsh", "terrain_gbuffer_solid.fsh", "terrain_translucent.fsh")) {
            String tSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve(terrainShader)));
            assertTrue(tSrc.contains("uniform sampler2D uMaterialAtlas;"),
                    terrainShader + " must bind uniform sampler2D uMaterialAtlas;");
        }
        String pcSrc = stripGlslComments(Files.readString(Path.of("src/main/java/net/vulkanmod/render/shader/PipelineConfigs.java")));
        assertTrue(pcSrc.contains("\"uMaterialAtlas\""), "PipelineConfigs.java must bind uMaterialAtlas on terrain G-buffer pipelines");

        // Zero stale length(nm.rgb) sky checks or matId == 0u particle checks on gNormalMat readers
        Pattern staleLenNm = Pattern.compile("\\blength\\s*\\(\\s*[A-Za-z0-9_]*[Nn]m[A-Za-z0-9_]*\\.rgb\\s*\\)");
        Pattern staleMatZero = Pattern.compile("\\b(?:matId|currMatId|myMatId|mId|gMatId|candMatId|nbMatId|prevMatId)\\s*[!=]=\\s*0u\\b");
        List<String> gbufReaders = List.of(
                "direct_lighting.comp", "restir_di_temporal.comp", "diffuse_gi_dda.comp",
                "gi_prefilter.comp", "sharc_update.comp", "spec_tile_classify.comp",
                "rt_specular_half.comp", "specular_denoise.comp", "svgf_temporal.comp",
                "svgf_atrous.comp", "volumetric_composite.comp", "extract_reactive.comp",
                "gbuffer_debug.fsh"
        );
        for (String name : gbufReaders) {
            String s = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve(name)));
            assertFalse(staleLenNm.matcher(s).find(), name + " must not use stale length(*nm.rgb) sky checks on UNORM16 gNormalMat");
            assertFalse(staleMatZero.matcher(s).find(), name + " must use GBUF_MAT_SKY / GBUF_MAT_PARTICLE instead of raw == 0u / != 0u");
        }

        // LabPbrAtlasLoader Jensen's inequality fix & hardcoded metals 230..237
        int[] halfSmoothHalfRough = new int[4];
        halfSmoothHalfRough[0] = (255 << 24) | (0 << 16) | (231 << 8) | 15;   // smooth=0 -> linRough=1.0, Gold (231)
        halfSmoothHalfRough[1] = (255 << 24) | (0 << 16) | (231 << 8) | 15;
        halfSmoothHalfRough[2] = (255 << 24) | (255 << 16) | (231 << 8) | 15; // smooth=1 -> linRough=0.0, Gold (231)
        halfSmoothHalfRough[3] = (255 << 24) | (255 << 16) | (231 << 8) | 15;
        LabPbrAtlasLoader.LabPbrSpriteData mixed = LabPbrAtlasLoader.decodeSpecularPixels(halfSmoothHalfRough, 2, 2);
        assertEquals(0.5f, mixed.avgLinearRoughness(), 1e-5f,
                "avgLinearRoughness() must compute E[(1 - s)^2] = 0.50 (not biased (1 - E[s])^2 = 0.25)");
        assertEquals(231, mixed.dominantMetalId, "LabPBR 1.3 Gold (231) must be recorded as dominantMetalId");
        assertNotNull(LabPbrAtlasLoader.getLabPbrHardcodedMetalF0(231), "Gold (231) must expose hardcoded spectral F0");

        // SpriteEmissiveAnalyzer.decomposeEmitMask16 disjoint maximal-rect coverage
        List<SpriteEmissiveAnalyzer.SubRect> rects = SpriteEmissiveAnalyzer.decomposeEmitMask16((short) 0x0660); // central 2x2
        assertEquals(1, rects.size(), "Central 2x2 emitMask16 (0x0660) must decompose into 1 maximal sub-rect");
        assertEquals(0.25f, rects.get(0).uMin, 1e-5f);
        assertEquals(0.25f, rects.get(0).vMin, 1e-5f);
        assertEquals(0.75f, rects.get(0).uMax, 1e-5f);
        assertEquals(0.75f, rects.get(0).vMax, 1e-5f);
        assertEquals(0.25f, rects.get(0).areaFraction, 1e-5f);
    }

    @Test
    void wave1cSplitSvgfStbnAndUnifiedTileClassifyContracts() throws IOException {
        // 1. 128x128x64 3D STBN generator + common helper + consumer wiring
        Path stbnInit = HYBRID_SHADERS_DIR.resolve("stbn_init.comp");
        assertTrue(Files.isRegularFile(stbnInit), "Missing shader: " + stbnInit);
        String stbnInitSrc = stripGlslComments(Files.readString(stbnInit));
        assertTrue(stbnInitSrc.contains("image3D outStbn3D"), "stbn_init.comp must write outStbn3D");
        assertEquals(128, StbnManager.DIM_XY, "StbnManager.DIM_XY must be 128");
        assertEquals(64, StbnManager.DIM_Z, "StbnManager.DIM_Z must be 64");

        String commonSrc = stripGlslComments(Files.readString(HYBRID_INCLUDES_DIR.resolve("common.glsl")));
        assertTrue(commonSrc.contains("sampleStbn4("), "common.glsl must define sampleStbn4(sampler3D, ivec2, uint)");

        for (String stbnConsumer : List.of(
                "diffuse_gi_dda.comp", "froxel_inject.comp", "cloud_raymarch.comp",
                "direct_lighting.comp", "restir_di_temporal.comp", "rt_specular_half.comp"
        )) {
            String s = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve(stbnConsumer)));
            assertTrue(s.contains("sampleStbn4("), stbnConsumer + " must sample 3D STBN via sampleStbn4(");
        }

        // 2. GI (8,4,1) workgroup + pure XOR Owen-Sobol + no pre-SVGF kneeStart clamp + prevGiMoments adaptive SPP
        String giSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("diffuse_gi_dda.comp")));
        assertTrue(giSrc.contains("local_size_x = 8, local_size_y = 4, local_size_z = 1"),
                "diffuse_gi_dda.comp must use (8, 4, 1) single-warp workgroup");
        assertFalse(giSrc.contains("bnShift"),
                "diffuse_gi_dda.comp must use pure integer XOR Owen-scrambling instead of float Cranley-Patterson bnShift");
        assertFalse(giSrc.contains("kneeStart"),
                "diffuse_gi_dda.comp must not apply biased pre-SVGF kneeStart clamp");
        assertTrue(giSrc.contains("prevGiMoments"),
                "diffuse_gi_dda.comp must read prevGiMoments for adaptive 1/2-SPP allocation");
        assertTrue(giSrc.contains("subgroupBallot"),
                "diffuse_gi_dda.comp must coordinate 2-SPP warp work via subgroupBallot");

        // 3. Split SVGF: Full-Res ReLAX Direct (SVGF_STREAM=0) + Half-Res ReBLUR GI (SVGF_STREAM=1)
        String svgfTempSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("svgf_temporal.comp")));
        assertTrue(svgfTempSrc.contains("SVGF_STREAM"), "svgf_temporal.comp must specialize on SVGF_STREAM");
        assertTrue(svgfTempSrc.contains("planeErr") && svgfTempSrc.contains("planeThresh"),
                "svgf_temporal.comp must perform point-to-plane disocclusion");
        assertFalse(svgfTempSrc.contains("-1.0hf"), "svgf_temporal.comp must enforce strict foliage normal check (not -1.0)");

        String svgfAtrousSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("svgf_atrous.comp")));
        assertTrue(svgfAtrousSrc.contains("SVGF_STREAM"), "svgf_atrous.comp must specialize on SVGF_STREAM");
        assertTrue(svgfAtrousSrc.contains("shared uint sGeom[TILE_SIZE]") && svgfAtrousSrc.contains("const int TILE_SIZE = 384;"),
                "svgf_atrous.comp ATROUS_STEP==4 must pack normal+mat+dist into shared uint sGeom[384] (4,608 B/WG)");
        assertTrue(svgfAtrousSrc.contains("inMoments"), "svgf_atrous.comp must read inMoments for histLen-adaptive filtering");

        // 4. All 3 Split SVGF consumers read both denoisedDirect and denoisedGiHalf
        String compSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("volumetric_composite.comp")));
        assertTrue(compSrc.contains("denoisedDirect") && compSrc.contains("denoisedGiHalf")
                && compSrc.contains("jointBilateralUpsampleGi("),
                "volumetric_composite.comp must read denoisedDirect and joint-bilateral upsample denoisedGiHalf");

        String specSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("rt_specular_half.comp")));
        assertTrue(specSrc.contains("denoisedDirect") && specSrc.contains("denoisedGiHalf"),
                "rt_specular_half.comp must combine denoisedDirect + denoisedGiHalf on SSR hits");

        String dbgSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("gbuffer_debug.fsh")));
        assertTrue(dbgSrc.contains("GDenoisedLight") && dbgSrc.contains("GDenoisedGi"),
                "gbuffer_debug.fsh must combine GDenoisedLight + GDenoisedGi");

        // 5. Pre-WinA 1b Unified tile_classify -> cloud_raymarch cave skip
        String tileSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("spec_tile_classify.comp")));
        assertTrue(tileSrc.contains("atomicOr(sTileExtraFlags, 4u)"),
                "spec_tile_classify.comp must publish TILE_FLAG_CLOUD_VISIBLE (bit 2 = 4u)");
        String cloudSrc = stripGlslComments(Files.readString(HYBRID_SHADERS_DIR.resolve("cloud_raymarch.comp")));
        assertTrue(cloudSrc.contains("tileFlags.flags") && cloudSrc.contains("4u"),
                "cloud_raymarch.comp must skip enclosed cave tiles via Pre-WinA 1b tileFlags bit 2");
    }

    private static int parseGlslIntConst(String glslSource, String constName) {
        Pattern p = Pattern.compile("\\bconst\\s+(?:int|uint)\\s+" + Pattern.quote(constName) + "\\s*=\\s*([0-9]+)[uU]?\\s*;");
        Matcher m = p.matcher(glslSource);
        assertTrue(m.find(), "Integer constant " + constName + " not found in " + CONSTANTS_GLSL);
        return Integer.parseInt(m.group(1));
    }

    private static float parseGlslFloatConst(String glslSource, String constName) {
        Pattern p = Pattern.compile("\\bconst\\s+float\\s+" + Pattern.quote(constName)
                + "\\s*=\\s*([0-9]+(?:\\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)[fF]?\\s*;");
        Matcher m = p.matcher(glslSource);
        assertTrue(m.find(), "Float constant " + constName + " not found in " + CONSTANTS_GLSL);
        return Float.parseFloat(m.group(1));
    }

    private static int readStaticInt(Class<?> owner, String fieldName) {
        try {
            Field field = owner.getDeclaredField(fieldName);
            field.setAccessible(true);
            return field.getInt(null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError("Failed to read int constant " + owner.getSimpleName() + "." + fieldName, e);
        }
    }

    private static float readStaticFloat(Class<?> owner, String fieldName) {
        try {
            Field field = owner.getDeclaredField(fieldName);
            field.setAccessible(true);
            return field.getFloat(null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError("Failed to read float constant " + owner.getSimpleName() + "." + fieldName, e);
        }
    }

    private static int computeMacroByteSize(String glslSource, String macroName) {
        Pattern macroPattern = Pattern.compile("(?m)^#define\\s+" + Pattern.quote(macroName) + "\\s*\\\\\\R((?:.*\\\\\\R)*.*)");
        Matcher m = macroPattern.matcher(glslSource);
        assertTrue(m.find(), "Macro " + macroName + " not found in " + PARAMS_GLSL);
        String body = m.group(1);

        int totalBytes = 0;
        Matcher fieldMatcher = FIELD_PATTERN.matcher(body);
        while (fieldMatcher.find()) {
            String type = fieldMatcher.group(1);
            totalBytes += switch (type) {
                case "mat4" -> 64;
                case "vec4", "ivec4", "uvec4" -> 16;
                case "float", "int", "uint" -> 4;
                default -> throw new IllegalStateException("Unsupported type in " + macroName + ": " + type);
            };
        }
        assertTrue(totalBytes > 0, "Parsed 0 bytes for macro " + macroName);
        return totalBytes;
    }

    private static String stripGlslComments(String src) {
        return src.replaceAll("(?s)/\\*.*?\\*/", " ").replaceAll("(?m)//.*$", "");
    }

    private static int findMatchingParen(String src, int openIdx) {
        if (openIdx < 0 || openIdx >= src.length() || src.charAt(openIdx) != '(') {
            return -1;
        }
        int depth = 0;
        for (int i = openIdx; i < src.length(); i++) {
            char c = src.charAt(i);
            if (c == '(') {
                depth++;
            } else if (c == ')') {
                depth--;
                if (depth == 0) {
                    return i;
                }
            }
        }
        return -1;
    }

    private static String extractThirdArgument(String args) {
        int depth = 0;
        int argIdx = 0;
        int start = 0;
        for (int i = 0; i < args.length(); i++) {
            char c = args.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                depth++;
            } else if (c == ')' || c == ']' || c == '}') {
                depth--;
            } else if (c == ',' && depth == 0) {
                argIdx++;
                if (argIdx == 2) {
                    start = i + 1;
                } else if (argIdx == 3) {
                    return args.substring(start, i);
                }
            }
        }
        return (argIdx >= 2) ? args.substring(start) : "";
    }

    /**
     * A B10G11R11 store value is safe when the imageStore expression itself sanitizes, or when a variable
     * referenced by it was sanitized in its immediately preceding assignment (no later reassignment, including
     * compound ops), or when the expression applies an upper clamp and the variable carries a NaN/Inf guard
     * from an earlier assignment in the same scope.
     */
    private static boolean isB10G11R11SafeStoreValue(String valueExpr, String scopeBeforeStore) {
        if (isSanitizedB10G11R11Expr(valueExpr)) {
            return true;
        }
        boolean exprHasUpperClamp = hasFloatUpperClampAtMost(valueExpr, B10G11R11_MAX_FINITE);
        Set<String> seen = new HashSet<>();
        Matcher idm = IDENTIFIER_PATTERN.matcher(valueExpr);
        while (idm.find()) {
            String var = idm.group(1);
            if (!seen.add(var)) {
                continue;
            }
            List<String> assigns = findAssignmentStatements(scopeBeforeStore, var);
            if (assigns.isEmpty()) {
                continue;
            }
            if (isSanitizedB10G11R11Expr(assigns.get(assigns.size() - 1))) {
                return true;
            }
            if (exprHasUpperClamp) {
                for (String a : assigns) {
                    if (hasNanInfGuard(a)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static boolean isSanitizedB10G11R11Expr(String expr) {
        if (hasBoundedSanitizeRgb(expr)) {
            return true;
        }
        boolean rawNanInf = expr.contains("sanitizeFloat(") || (expr.contains("isnan(") && expr.contains("isinf("));
        return rawNanInf && hasFloatUpperClampAtMost(expr, B10G11R11_MAX_FINITE);
    }

    private static boolean hasNanInfGuard(String expr) {
        return SANITIZE_RGB_CALL_PATTERN.matcher(expr).find()
                || expr.contains("sanitizeFloat(")
                || (expr.contains("isnan(") && expr.contains("isinf("));
    }

    /** True if expr contains sanitizeRgb(v, bound) with bound == B10G11R11_MAX_SAFE or a literal <= 64512.0. */
    private static boolean hasBoundedSanitizeRgb(String expr) {
        Matcher m = SANITIZE_RGB_CALL_PATTERN.matcher(expr);
        while (m.find()) {
            int open = expr.indexOf('(', m.start());
            int close = findMatchingParen(expr, open);
            if (close < 0) {
                continue;
            }
            String bound = extractSecondArgument(expr.substring(open + 1, close)).trim();
            if (bound.equals(B10G11R11_MAX_SAFE_NAME)) {
                return true;
            }
            Matcher lit = NUMERIC_LITERAL_PATTERN.matcher(bound);
            if (lit.matches()) {
                double v = Double.parseDouble(lit.group(1));
                if (v >= 0.0 && v <= B10G11R11_MAX_FINITE) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Returns the full text of every (plain or compound) assignment statement to var, in source order. */
    private static List<String> findAssignmentStatements(String code, String var) {
        List<String> out = new ArrayList<>();
        Matcher m = Pattern.compile("(?<![A-Za-z0-9_.])" + Pattern.quote(var) + "\\s*(?:[-+*/]?=)(?!=)").matcher(code);
        while (m.find()) {
            int end = code.indexOf(';', m.end());
            if (end < 0) {
                end = code.length();
            }
            out.add(code.substring(m.start(), end));
        }
        return out;
    }

    private static String extractSecondArgument(String args) {
        int depth = 0;
        int argIdx = 0;
        int start = 0;
        for (int i = 0; i < args.length(); i++) {
            char c = args.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                depth++;
            } else if (c == ')' || c == ']' || c == '}') {
                depth--;
            } else if (c == ',' && depth == 0) {
                argIdx++;
                if (argIdx == 1) {
                    start = i + 1;
                } else if (argIdx == 2) {
                    return args.substring(start, i);
                }
            }
        }
        return (argIdx >= 1) ? args.substring(start) : "";
    }

    private static boolean hasFloatUpperClampAtMost(String code, double maxAllowed) {
        return matchesFloatAtMost(FLOAT_CLAMP_UPPER_PATTERN, code, maxAllowed)
                || matchesFloatAtMost(FLOAT_MIN_UPPER_PATTERN, code, maxAllowed);
    }

    private static boolean matchesFloatAtMost(Pattern pattern, String code, double maxAllowed) {
        Matcher m = pattern.matcher(code);
        while (m.find()) {
            try {
                double val = Double.parseDouble(m.group(1));
                if (val >= 0.0 && val <= maxAllowed) {
                    return true;
                }
            } catch (NumberFormatException ignored) {
                // Skip non-numeric matches
            }
        }
        return false;
    }

    private static Stream<Path> listMatching(Path dir, String... extensions) throws IOException {
        return Files.list(dir).filter(p -> {
            if (!Files.isRegularFile(p)) {
                return false;
            }
            String name = p.getFileName().toString();
            for (String ext : extensions) {
                if (name.endsWith(ext)) {
                    return true;
                }
            }
            return false;
        });
    }
}
