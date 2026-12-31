#version 450
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/common.glsl"
#include "hybrid/light_common.glsl"

layout (early_fragment_tests) in;

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D uMaterialAtlas;

layout (binding = 1) uniform UB1 {
    vec4 FogColor;
    float FogEnvironmentalStart;
    float FogEnvironmentalEnd;
    float FogRenderDistanceStart;
    float FogRenderDistanceEnd;
    float FogSkyEnd;
    float FogCloudsEnd;
    float AlphaCutout;
    ivec2 TextureSize;
    vec2 TexelSize;
    int UseRgss;
};

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec2 currUnjitUVClip;
layout (location = 4) in vec3 prevUnjitUVClip;
layout (location = 5) in flat uint materialAttr;
layout (location = 6) in float skyLightNorm;
layout (location = 7) in flat float fadeFactor;

layout (location = 0) out vec4 gAlbedo;
layout (location = 1) out vec4 gNormalMat;
layout (location = 2) out vec2 gMotion;
layout (location = 3) out vec4 gEmissive;

const uint MAT_SOLID = 1u;
const uint MAT_EMISSIVE = 4u;
const uint MAT_FOLIAGE = 5u;
const uint MAT_EMISSIVE_WARM = 11u;
const uint MAT_EMISSIVE_WARM_FOLIAGE = 12u;
const uint MAT_EMISSIVE_CYAN = 13u;
const uint MAT_EMISSIVE_PURPLE = 14u;
const uint MAT_SPECULAR = 15u;
const uint MAT_GBUF_POLISHED = 11u;
const uint MAT_GBUF_METAL = 15u;

float evalEmissionMask(uint matId, vec3 texRgb) {
    if (matId == MAT_EMISSIVE_WARM || matId == MAT_EMISSIVE_WARM_FOLIAGE) {
        return smoothstep(0.18, 0.40, texRgb.r - texRgb.b)
             * smoothstep(0.50, 0.80, texRgb.r)
             * smoothstep(-0.04, 0.04, texRgb.r - texRgb.g);
    }
    if (matId == MAT_EMISSIVE_CYAN) {
        return smoothstep(0.14, 0.35, min(texRgb.g, texRgb.b) - texRgb.r)
             * smoothstep(0.32, 0.62, max(texRgb.g, texRgb.b));
    }
    if (matId == MAT_EMISSIVE_PURPLE) {
        return smoothstep(0.10, 0.30, min(texRgb.r, texRgb.b) - texRgb.g)
             * smoothstep(0.35, 0.65, max(texRgb.r, texRgb.b));
    }
    return 1.0;
}

// Fast cubic sRGB -> linear (0 SFU ops, max error 0.00167 < 0.43 LSB in R8G8B8A8_UNORM).
vec3 fastSrgbToLinear(vec3 c) {
    c = max(c, vec3(0.0));
    return c * (c * (c * 0.305306 + 0.682171) + 0.012523);
}

vec4 sampleTerrainRaw(vec2 uv, bool farFromCam, out vec2 outFinalUV) {
    vec2 du = dFdx(uv);
    vec2 dv = dFdy(uv);
    vec2 finalUV = uv;
    // Beyond 24m, 16x16 block texels are ~1px or sub-pixel at internal res: skip pixel-art snap
    // ALU while keeping unconditional quad derivatives to avoid non-uniform derivative UB.
    if (!farFromCam) {
        vec2 texSize = max(vec2(TextureSize), vec2(1.0));
        vec2 safePixelSize = max(TexelSize, vec2(1e-6));
        vec2 uvTexelCoords = uv * texSize;
        vec2 texelCenter = round(uvTexelCoords) - 0.5;
        vec2 texelOffset = uvTexelCoords - texelCenter;

        vec2 invFootprint = inversesqrt(max(du * du + dv * dv, vec2(1e-12)));
        texelOffset = clamp((texelOffset - 0.5) * safePixelSize * invFootprint + 0.5, 0.0, 1.0);
        finalUV = (texelCenter + texelOffset) * safePixelSize;
    }
    outFinalUV = finalUV;
    return textureGrad(Sampler0, finalUV, du, dv);
}

void main() {
    // gl_FragCoord.w == 1.0 / clip.w == 1.0 / eyeDepth -> eyeDepth > 24.0 iff gl_FragCoord.w < 1/24.
    bool farFromCam = (gl_FragCoord.w < (1.0 / 24.0));
    vec2 finalUV;
    vec4 texSample = sampleTerrainRaw(texCoord0, farFromCam, finalUV);
    // Keep vertexColor in raw sRGB across VS->FS interpolation so AO corners match exact sRGB
    // shading, while untinted non-emissive fragments (~70-85% of solid terrain) bypass all conversion ops.
    bool isUntinted = (min(vertexColor.r, min(vertexColor.g, vertexColor.b)) >= 0.996);
    vec3 texLin = isUntinted ? vec3(0.0) : fastSrgbToLinear(texSample.rgb);
    vec3 albedoSrgb = isUntinted ? texSample.rgb : linearToSrgb(texLin * fastSrgbToLinear(vertexColor.rgb));
    float albedoAlpha = texSample.a * vertexColor.a;

    // terrain_gbuffer.vsh already outputs unit normals; flat block faces stay unit-length across interpolation.
    float nLenSq = dot(worldNormal, worldNormal);
    vec3 normal = (abs(nLenSq - 1.0) <= 1e-3)
        ? worldNormal
        : ((nLenSq > 1e-12) ? (worldNormal * inversesqrt(nLenSq)) : vec3(0.0, 1.0, 0.0));

    uint materialId = materialAttr & 0xFu;
    if (materialId == 0u) {
        materialId = 1u;
    }
    uint emissionLevel = (materialAttr >> 4) & 0xFu;

    vec2 currUV = currUnjitUVClip * gl_FragCoord.w;
    vec2 motion;
    if (prevUnjitUVClip.z > 1e-4) {
        vec2 prevUV = prevUnjitUVClip.xy / prevUnjitUVClip.z;
        motion = clamp(currUV - prevUV, vec2(-16.0), vec2(16.0));
    } else {
        motion = vec2(2.0, 2.0); // off-screen sentinel for behind-camera vertices
    }

    float emissionStrength = (materialId == MAT_SPECULAR) ? 0.0 : float(emissionLevel) / 15.0;
    if (materialId == MAT_EMISSIVE && emissionLevel == 0u) {
        emissionStrength = 1.0;
    }

    // Mipmapped & distance-gated LabPBR uMaterialAtlas fetch:
    //   - <24m (!farFromCam): all materials
    //   - 24..64m: MAT_SPECULAR (polished/metal) and emissive blocks
    //   - >64m: emissive blocks only
    // Sample via full-rate textureLod (avoids half-rate TXD on NEAREST sampler across 5 LabPBR mip levels).
    bool nearMatAtlas = !farFromCam
            || (emissionStrength > 0.0)
            || (materialId == MAT_SPECULAR && gl_FragCoord.w >= (1.0 / 64.0));
    bool hasMaterialAtlas = nearMatAtlas && (textureSize(uMaterialAtlas, 0).x > 1);
    vec4 matSample = hasMaterialAtlas ? textureLod(uMaterialAtlas, finalUV, farFromCam ? 1.0 : 0.0) : vec4(0.0);
    float effEmission = 0.0;
    vec3 emissiveColor = vec3(0.0);
    if (emissionStrength > 0.0) {
        float mask = (hasMaterialAtlas && matSample.a > 0.002)
                ? matSample.a
                : evalEmissionMask(materialId, texSample.rgb);
        effEmission = emissionStrength * mask;
        if (effEmission > 0.001) {
            vec3 emitTexLin = isUntinted ? srgbToLinear(texSample.rgb) : texLin;
            emissiveColor = emitTexLin * (effEmission * HYBRID_EMISSIVE_RADIANCE_SCALE);
        }
    } else if (hasMaterialAtlas && matSample.a > 0.002) {
        // Explicit LabPBR 1.3 _s.a per-texel emission on blocks with MC lightLevel == 0
        effEmission = matSample.a;
        vec3 emitTexLin = isUntinted ? srgbToLinear(texSample.rgb) : texLin;
        emissiveColor = emitTexLin * (effEmission * HYBRID_EMISSIVE_RADIANCE_SCALE);
    }

    uint outMatId = materialId;
    if (materialId == MAT_EMISSIVE_WARM_FOLIAGE) {
        outMatId = MAT_FOLIAGE;
    } else if (materialId == MAT_EMISSIVE_WARM || materialId == MAT_EMISSIVE_CYAN || materialId == MAT_EMISSIVE_PURPLE) {
        outMatId = (effEmission > 0.05) ? MAT_EMISSIVE : MAT_SOLID;
    } else if (materialId == MAT_SPECULAR) {
        outMatId = (emissionLevel == 2u) ? MAT_GBUF_METAL : MAT_GBUF_POLISHED;
    }

    float dryRough;
    uint labPbrG;
    float porSss;
    if (hasMaterialAtlas) {
        dryRough = matSample.r;
        labPbrG = uint(round(clamp(matSample.g, 0.0, 1.0) * 255.0));
        porSss = matSample.b;
    } else if (outMatId == MAT_GBUF_METAL) {
        dryRough = 0.14;
        labPbrG = 255u;
        porSss = 15.0 / 255.0;
    } else if (outMatId == MAT_GBUF_POLISHED) {
        dryRough = 0.22;
        labPbrG = 13u;
        porSss = 16.0 / 255.0;
    } else if (outMatId == GBUF_MAT_LEAVES || outMatId == MAT_FOLIAGE) {
        dryRough = 0.72;
        labPbrG = 10u;
        porSss = 145.0 / 255.0;
    } else {
        dryRough = 0.78;
        labPbrG = 10u;
        porSss = 54.0 / 255.0;
    }

    gAlbedo = vec4(albedoSrgb, albedoAlpha * fadeFactor);
    gNormalMat = packGNormalMatUnorm16(normal, dryRough, labPbrG, outMatId, skyLightNorm, porSss);
    gMotion = motion;
    gEmissive = vec4(emissiveColor, effEmission);
}
