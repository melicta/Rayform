#ifndef HYBRID_LIGHT_COMMON_GLSL
#define HYBRID_LIGHT_COMMON_GLSL

#include "hybrid/common.glsl"

// Geometry-aware EmissiveLightPatch flags (matches VoxelSectionData.PATCH_FLAG_*).
const uint EMISSIVE_FLAG_PLANAR_ONE_SIDED = 1u;
const uint EMISSIVE_FLAG_DOUBLE_SIDED     = 2u;
const uint EMISSIVE_FLAG_OMNI_SMALL       = 4u;

#ifndef HYBRID_EMISSIVE_LIGHT_STRUCT_DEFINED
#define HYBRID_EMISSIVE_LIGHT_STRUCT_DEFINED
// Canonical 64-byte std430 EmissiveLight (EmissiveLightPatch) shared by all LightGrid SSBO readers.
struct EmissiveLight {
    vec4 posAndRadius;     // xyz = grid-rel exact patch center, w = radius (evalEmissiveLightRadius)
    vec4 colorAndPower;    // rgb = linear exitance * color, w = effective power/flux (scales with area)
    vec4 normalAndArea;    // xyz = unit outward normal (0 for omni), w = emitting area A [m^2]
    uvec4 tangentExtFlags; // x = packHalf2x16(tangent.xy), y = packHalf2x16(tangent.z, hx),
                           // z = packHalf2x16(hy, fogStrength), w = flags | (fogRadiusQ88 << 16)
};
#endif

uint matClassOf(uint matId) {
    if (matId == GBUF_MAT_PARTICLE) return 0u;                            // sky / particles
    if (matId == GBUF_MAT_LEAVES || matId == GBUF_MAT_FOLIAGE) return 1u; // leaves / foliage
    if (matId == GBUF_MAT_WATER) return 2u;                               // water
    if (isEntityMat(matId)) return 4u;                                    // moving entities (organic + metallic)
    return 3u;                                                            // solid / other
}

bool sameMatClass(uint a, uint b) {
    if (a == GBUF_MAT_PARTICLE || b == GBUF_MAT_PARTICLE) {
        return false;
    }
    bool aEnt = isEntityMat(a);
    bool bEnt = isEntityMat(b);
    if (aEnt != bEnt) {
        return false;
    }
    bool aFol = (a == GBUF_MAT_FOLIAGE || a == GBUF_MAT_LEAVES);
    bool bFol = (b == GBUF_MAT_FOLIAGE || b == GBUF_MAT_LEAVES);
    return aFol == bFol;
}

uint getEmissiveLightFlags(EmissiveLight l) {
    return l.tangentExtFlags.w & 0xFFFFu;
}

bool isEmissiveAreaPatch(uint flags) {
    return (flags & (EMISSIVE_FLAG_PLANAR_ONE_SIDED | EMISSIVE_FLAG_DOUBLE_SIDED)) != 0u;
}

vec2 unpackEmissiveFog(EmissiveLight l) {
    float strength = unpackHalf2x16(l.tangentExtFlags.z).y;
    float radius = float(l.tangentExtFlags.w >> 16u) * (1.0 / 256.0);
    return vec2(max(strength, 0.0), radius);
}

void unpackEmissiveTangentExtents(EmissiveLight l, out vec3 outT, out float outHx, out float outHy) {
    vec2 txy = unpackHalf2x16(l.tangentExtFlags.x);
    vec2 tzhx = unpackHalf2x16(l.tangentExtFlags.y);
    vec2 hyFog = unpackHalf2x16(l.tangentExtFlags.z);
    outT = vec3(txy.x, txy.y, tzhx.x);
    outHx = max(tzhx.y, 0.0);
    outHy = max(hyFog.x, 0.0);
}

// Explicit 6-direction & arbitrary-normal emitter cosine weight replacing legacy fract() heuristic.
float evalPatchDirectionWeight(vec3 patchNormal, uint flags, vec3 toTargetDir) {
    if ((flags & EMISSIVE_FLAG_OMNI_SMALL) != 0u || dot(patchNormal, patchNormal) < 0.25) {
        return 1.0;
    }
    float cosThetaE = dot(patchNormal, toTargetDir);
    if ((flags & EMISSIVE_FLAG_DOUBLE_SIDED) != 0u) {
        return clamp(abs(cosThetaE), 0.0, 1.0);
    }
    return clamp(cosThetaE, 0.0, 1.0);
}

// Checks 6-bit cardinal emissive face mask packed in uVoxelOccupancy for VOXEL_TYPE_EMISSIVE (4).
// bit0=+X, bit1=-X, bit2=+Y, bit3=-Y, bit4=+Z, bit5=-Z (matches VoxelSectionData.FACE_MASK_*).
bool isVoxelEmissiveFaceLit(uint occ, vec3 hitNormal) {
    uint vtype = occ >> 28u;
    if (vtype != 4u) {
        return true;
    }
    uint faceMask = occ & 0x3Fu;
    if (faceMask == 0x3Fu) {
        return true;
    }
    if (faceMask == 0u) {
        return false;
    }
    vec3 an = abs(hitNormal);
    uint bit;
    if (an.x >= an.y && an.x >= an.z) {
        bit = (hitNormal.x >= 0.0) ? (1u << 0u) : (1u << 1u);
    } else if (an.y >= an.z) {
        bit = (hitNormal.y >= 0.0) ? (1u << 2u) : (1u << 3u);
    } else {
        bit = (hitNormal.z >= 0.0) ? (1u << 4u) : (1u << 5u);
    }
    return (faceMask & bit) != 0u;
}

// Sample a jittered point on an EmissiveLight patch in LightGrid-local space.
// Planar one-sided patches are lifted +N * 0.02 so rtClipTMaxToAreaSample clips cleanly outside the emitting quad.
vec3 sampleEmissivePatchPoint(EmissiveLight l, vec2 xi) {
    vec3 P = l.posAndRadius.xyz;
    uint flags = getEmissiveLightFlags(l);
    vec3 T;
    float hx, hy;
    unpackEmissiveTangentExtents(l, T, hx, hy);

    if ((flags & EMISSIVE_FLAG_OMNI_SMALL) != 0u || dot(l.normalAndArea.xyz, l.normalAndArea.xyz) < 0.25) {
        float r = min(max(hx, hy), 0.35);
        if (r <= 0.02) {
            return P;
        }
        float z = xi.x * 2.0 - 1.0;
        float phi = 6.2831853 * xi.y;
        float sinT = sqrt(max(0.0, 1.0 - z * z));
        return P + vec3(sinT * cos(phi), z, sinT * sin(phi)) * (r * 0.55);
    }

    vec3 N = normalize(l.normalAndArea.xyz);
    float tLen2 = dot(T, T);
    if (tLen2 > 1e-4) {
        T *= inversesqrt(tLen2);
    } else {
        T = (abs(N.y) < 0.9) ? normalize(vec3(N.z, 0.0, -N.x)) : vec3(1.0, 0.0, 0.0);
    }
    vec3 B = cross(N, T);
    vec2 o = (xi - 0.5) * 2.0;
    float lift = ((flags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? 0.02 : 0.0;
    return P + T * (o.x * hx) + B * (o.y * hy) + N * lift;
}

// Canonical emissive light radius matching LightGridManager.evalEmissiveLightRadius().
float evalEmissiveLightRadius(float power) {
    float p = max(power, 0.0);
    return min(32.0, min(8.0, 2.0 + p * 2.0) + p * 1.6);
}

// Area-aware solid-angle direct irradiance & ReSTIR target PDF evaluation.
vec4 evalAreaLightContribAndPdf(
    vec3 surfPos,
    vec3 N,
    uint matId,
    vec3 lightPosCamRel,
    vec3 patchNormal,
    float patchArea,
    uint patchFlags,
    vec3 lightColor,
    float power,
    float radius
) {
    vec3 toLight = lightPosCamRel - surfPos;
    float dist2 = dot(toLight, toLight);
    if (dist2 > radius * radius) {
        return vec4(0.0);
    }
    float dist = sqrt(max(dist2, 1e-4));
    vec3 L = toLight / dist;

    float rawNdotL = dot(N, L);
    float ndotl = (matId == GBUF_MAT_FOLIAGE || matId == GBUF_MAT_LEAVES)
            ? (max(rawNdotL, 0.0) * 0.65 + max(-rawNdotL, 0.0) * 0.35)
            : max(rawNdotL, 0.0);
    if (ndotl <= 0.0) {
        return vec4(0.0);
    }
    float dirW = evalPatchDirectionWeight(patchNormal, patchFlags, -L);
    if (dirW <= 0.001) {
        return vec4(0.0);
    }

    float rRatio = dist / max(radius, 1.0);
    float r4 = rRatio * rRatio * rRatio * rRatio;
    float window = clamp(1.0 - r4, 0.0, 1.0);
    window *= window;

    float denom = dist2 + max(patchArea * 0.31831, 0.04) + 0.25;
    float atten = (power * 0.25) / denom * window * dirW;
    vec3 rad = lightColor * (atten * ndotl);
    float lum = max(dot(lightColor, vec3(0.2126, 0.7152, 0.0722)), 0.05);
    float pdf = lum * atten * ndotl;
    return vec4(rad, pdf);
}

// Canonical ReSTIR DI target PDF & unshadowed irradiance evaluation shared by
// restir_di_temporal.comp (uses .w) and direct_lighting.comp (uses .rgb and .w).
vec4 evalRestirLightContribAndPdf(
    vec3 surfPos,
    vec3 N,
    uint matId,
    vec3 lightPosCamRel,
    vec3 patchNormal,
    float patchArea,
    uint patchFlags,
    vec3 lightColor,
    float power,
    float radius
) {
    return evalAreaLightContribAndPdf(
        surfPos, N, matId, lightPosCamRel,
        patchNormal, patchArea, patchFlags,
        lightColor, power, radius
    );
}

// Octahedral unit-vector encode/decode for compact 10-bit (5+5, [0..30]) patch normal storage
// with exact round-trip on all 6 cardinal axes (+-X, +-Y, +-Z).
vec2 octEncodeUnit(vec3 n) {
    float invL1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    vec2 p = n.xz * invL1;
    if (n.y < 0.0) {
        vec2 s = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * s;
    }
    return p;
}

vec3 octDecodeUnit(vec2 e) {
    vec3 v = vec3(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (v.y < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.z >= 0.0 ? 1.0 : -1.0);
        v.xz = (1.0 - abs(v.zx)) * s;
    }
    return normalize(v);
}

// Packs FP16 reservoir weight W (low 16 bits) + area-patch metadata (high 16 bits) into resStats.y:
//   bits 0..15:  FP16(W)
//   bits 16..17: mode (0=OMNI, 1=PLANAR_ONE_SIDED, 2=DOUBLE_SIDED)
//   bits 18..22: octX in [0..30]
//   bits 23..27: octY in [0..30]
//   bits 28..31: areaQ in [0..15] (area = (areaQ / 15)^2 * 2.0)
uint packRestirStatsY(float W, vec3 patchNormal, float patchArea, uint patchFlags) {
    uint w16 = packHalf2x16(vec2(clamp(W, 0.0, 65000.0), 0.0)) & 0xFFFFu;
    uint mode = 0u;
    uint octX = 15u;
    uint octY = 15u;
    if ((patchFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u && dot(patchNormal, patchNormal) > 0.25) {
        mode = 1u;
        vec2 oct = octEncodeUnit(normalize(patchNormal));
        octX = uint(clamp(round((oct.x * 0.5 + 0.5) * 30.0), 0.0, 30.0));
        octY = uint(clamp(round((oct.y * 0.5 + 0.5) * 30.0), 0.0, 30.0));
    } else if ((patchFlags & EMISSIVE_FLAG_DOUBLE_SIDED) != 0u && dot(patchNormal, patchNormal) > 0.25) {
        mode = 2u;
        vec2 oct = octEncodeUnit(normalize(patchNormal));
        octX = uint(clamp(round((oct.x * 0.5 + 0.5) * 30.0), 0.0, 30.0));
        octY = uint(clamp(round((oct.y * 0.5 + 0.5) * 30.0), 0.0, 30.0));
    }
    uint areaQ = uint(clamp(round(sqrt(clamp(patchArea * 0.5, 0.0, 1.0)) * 15.0), 0.0, 15.0));
    uint meta16 = mode | (octX << 2u) | (octY << 7u) | (areaQ << 12u);
    return w16 | (meta16 << 16u);
}

void unpackRestirStatsY(
    uint packedY,
    out float outW,
    out vec3 outPatchNormal,
    out float outPatchArea,
    out uint outPatchFlags
) {
    outW = unpackHalf2x16(packedY & 0xFFFFu).x;
    if (isnan(outW) || isinf(outW) || outW < 0.0) {
        outW = 0.0;
    }
    uint meta16 = packedY >> 16u;
    uint mode = meta16 & 3u;
    uint octX = min((meta16 >> 2u) & 31u, 30u);
    uint octY = min((meta16 >> 7u) & 31u, 30u);
    uint areaQ = (meta16 >> 12u) & 15u;
    float aNorm = float(areaQ) * (1.0 / 15.0);
    outPatchArea = aNorm * aNorm * 2.0;
    if (mode == 1u) {
        outPatchFlags = EMISSIVE_FLAG_PLANAR_ONE_SIDED;
        outPatchNormal = octDecodeUnit(vec2(float(octX), float(octY)) * (1.0 / 15.0) - 1.0);
    } else if (mode == 2u) {
        outPatchFlags = EMISSIVE_FLAG_DOUBLE_SIDED;
        outPatchNormal = octDecodeUnit(vec2(float(octX), float(octY)) * (1.0 / 15.0) - 1.0);
    } else {
        outPatchFlags = EMISSIVE_FLAG_OMNI_SMALL;
        outPatchNormal = vec3(0.0);
    }
}

// Balance-heuristic MIS weight for secondary BSDF/sphere hits on LightGrid-covered emissive blocks.
// Eliminates double-counting between ReSTIR DI / LightGrid NEE and secondary GI/IRC/SHaRC hits beyond ~1 m
// while preserving crisp near-field contact bleed and full emission outside LightGrid coverage.
float evalSecondaryEmitMisWeight(float hitDist, float pdfBsdf, float cosThetaE, uint originCellLightCount) {
    if (originCellLightCount == 0u) {
        return 1.0;
    }
    float d = max(hitDist, 0.15);
    float effArea = 0.55;
    float pdfNee = (d * d) / max(effArea * max(cosThetaE, 0.15) * float(min(originCellLightCount, 15u)), 0.05);
    float misW = pdfBsdf / max(pdfBsdf + pdfNee, 1e-5);
    float nearKeep = 1.0 - smoothstep(0.45, 1.15, hitDist);
    return mix(misW, 1.0, nearKeep * 0.65);
}

// Q8.8 fixed-point reservoir packing anchored to lightGridOriginBlock - 64.
uvec4 packResState(vec3 lightPosCamRel, float power, vec3 lightGridCamOffset) {
    if (power <= 0.0) {
        return uvec4(0u);
    }
    vec3 gridPos = lightPosCamRel + lightGridCamOffset + vec3(64.0);
    uvec3 q = uvec3(clamp(round(gridPos * 256.0), 0.0, 65535.0));
    uint p = uint(clamp(round(power * 256.0), 1.0, 65535.0));
    return uvec4(q, p);
}

bool unpackResState(uvec4 raw, ivec3 originDeltaBlocks, vec3 lightGridCamOffset, out vec3 lightPosCamRel, out float power) {
    if (raw.w == 0u) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    ivec3 q = ivec3(raw.xyz) - originDeltaBlocks * 256;
    if (any(lessThan(q, ivec3(0))) || any(greaterThan(q, ivec3(65535)))) {
        lightPosCamRel = vec3(0.0);
        power = 0.0;
        return false;
    }
    lightPosCamRel = vec3(q) * (1.0 / 256.0) - vec3(64.0) - lightGridCamOffset;
    power = float(raw.w) * (1.0 / 256.0);
    return true;
}

vec3 bounceReflectance(vec3 albedo) {
    return clamp(albedo, vec3(0.0), vec3(0.95));
}

// Shared sky-exit shadow map test (matches evalSunShadowFast in diffuse_gi_dda.comp / irc_update.comp).
// Pass useSkyLightFallback = true in diffuse_gi_dda, false (with skyLight = 0.0) in irc_update.
float isPointLitInShadowMap(
    sampler2D shadowMapTex,
    mat4 shadowVP,
    int dimMode,
    float sunIntensity,
    vec3 camRelPos,
    vec3 hitNormal,
    float skyLight,
    bool useSkyLightFallback
) {
    if (dimMode != 0 || sunIntensity <= 0.001) {
        return 0.0;
    }
    vec4 sc = shadowVP * vec4(camRelPos + hitNormal * 0.06, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(lessThan(suv, vec2(0.0))) || any(greaterThan(suv, vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) {
        return useSkyLightFallback ? smoothstep(0.15, 0.70, skyLight) : 0.0;
    }
    float mapDepth = texture(shadowMapTex, suv).r;
    if (mapDepth >= 0.99999) {
        if (!useSkyLightFallback) {
            return 0.0;
        }
        if (skyLight < 0.15) {
            return smoothstep(0.05, 0.45, skyLight);
        }
    }
    return ((ndc.z - 0.00065) <= mapDepth) ? 1.0 : 0.0;
}

#endif
