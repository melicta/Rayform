#ifndef HYBRID_LIGHT_COMMON_GLSL
#define HYBRID_LIGHT_COMMON_GLSL

#include "hybrid/common.glsl"

// Geometry-aware EmissiveLightPatch flags (matches VoxelSectionData.PATCH_FLAG_*).
const uint EMISSIVE_FLAG_PLANAR_ONE_SIDED = 1u;
const uint EMISSIVE_FLAG_DOUBLE_SIDED     = 2u;
const uint EMISSIVE_FLAG_OMNI_SMALL       = 4u;

// Canonical exitant linear radiance L_e [W/(sr*m^2)] per unit normalized emission (emissionLevel / 15.0).
// Unified across G-Buffer gEmissive, GI bounce hits, RT specular hits, SHaRC/IRC, translucent reflections,
// forward emissives, and LightGrid direct NEE (Lambertian irradiance E/PI = L_e * A * G / PI).
const float HYBRID_EMISSIVE_RADIANCE_SCALE = 7.0;
const float HYBRID_EMISSIVE_NEE_SCALE = HYBRID_EMISSIVE_RADIANCE_SCALE / (15.0 * 3.14159265);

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
    return min(32.0, 1.0 + 7.0 * sqrt(p));
}

// Evaluates physical area-patch Lambertian irradiance contribution (E / PI) from an EmissiveLight.
// EmissiveLight.colorAndPower.w stores power = A * emission = 15 * A * emitStrength, so:
//   (L_e * A) / PI = lightColor * (power / 15.0) * (HYBRID_EMISSIVE_RADIANCE_SCALE / PI)
// Uses single physical finite-disc solid-angle regularization d^2 + max(A / PI, 0.02)
// so as d -> 0 against a large patch, E/PI -> L_e * ndotl * dirW (exact BSDF hit match),
// with Frostbite C1-smooth quartic cutoff window (1 - (d/R)^4)^2 (zero hard ring).
vec3 evalEmissivePatchRadiance(
    vec3 lightColor,
    float power,
    float patchArea,
    float dist2,
    float radius,
    float dirW,
    float ndotl
) {
    float r2 = max(radius * radius, 1.0);
    float u2 = dist2 / r2;
    float w = clamp(1.0 - u2 * u2, 0.0, 1.0);
    float window = w * w;

    float denom = dist2 + max(patchArea * 0.31830989, 0.02);
    float atten = (power * HYBRID_EMISSIVE_NEE_SCALE) / denom * window * dirW;
    return lightColor * (atten * ndotl);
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

    vec3 rad = evalEmissivePatchRadiance(lightColor, power, patchArea, dist2, radius, dirW, ndotl);
    float pdf = max(dot(rad, vec3(0.2126, 0.7152, 0.0722)), max(rad.r, max(rad.g, rad.b)) * 0.25);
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

// Symmetric Veach MIS weight for secondary BSDF hits on static emissive blocks.
// NEE (ReSTIR DI / LightGrid) evaluates every cell-resident emitter with w_NEE = 1.0:
//   - originCellLightCount == 0: emitter is not covered by NEE -> w_BSDF = 1.0.
//   - 0 < originCellLightCount < 15: cell is unsaturated, so all in-range emitters are covered
//     by NEE (w_NEE = 1.0) -> strict w_BSDF = 0.0 (eliminates 1.43x-2.0x double-counting).
//   - originCellLightCount >= 15: cell saturated (evictions possible) -> pure Power Heuristic
//     with zero artificial nearKeep floor.
float evalSecondaryEmitMisWeight(float hitDist, float pdfBsdf, float cosThetaE, uint originCellLightCount) {
    if (originCellLightCount == 0u) {
        return 1.0;
    }
    if (originCellLightCount < 15u) {
        return 0.0;
    }
    float d = max(hitDist, 0.15);
    float effArea = 0.55;
    float pdfNee = (d * d) / max(effArea * max(cosThetaE, 0.15) * 15.0, 0.05);
    float pB2 = pdfBsdf * pdfBsdf;
    float pN2 = pdfNee * pdfNee;
    return pB2 / max(pB2 + pN2, 1e-6);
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

// ============================================================================
// O(1) Walker/Vose Alias Table (16 B/entry = {prob, aliasIdx, pdfSelf, pdfAlias})
// + P2-A Two-Level Light BVH (32 B/node) + Compact 2-Cascade ReGIR
// + Unified Static+Dynamic lightId ReSTIR DI Reservoir Packing
// ============================================================================
const uint LIGHT_ALIAS_MAGIC          = 0x4C414C53u; // "LALS" packed Alias Table header magic
const uint LIGHT_ALIAS_MAX_COUNT      = 16384u;
const uint LIGHT_BVH_LEAF_BIT         = 0x80000000u;
const uint LIGHT_BVH_MAGIC            = 0x4C425648u; // "LBVH" packed header magic
const uint LIGHT_BVH_MAX_NODES        = 16384u;
const uint RESTIR_LIGHT_DYNAMIC_BIT   = 0x80000000u;
const uint RESTIR_LIGHT_INVALID       = 0x7FFFFFFFu;

const uint RESTIR_FLAG_STATIC_IDS_VALID    = 1u;
const uint RESTIR_FLAG_REGIR_ACTIVE        = 2u;
const uint RESTIR_FLAG_SIGMA_HISTORY_VALID = 4u;

// Validates and unpacks the 32 B Vose Alias Table header (hdr0 = uvec4(magic, count, floatBits(totalFlux), 0)).
bool unpackLightAliasHeader(uvec4 hdr0, int totalLights, out uint outCount, out float outTotalFlux) {
    if (hdr0.x == LIGHT_ALIAS_MAGIC && hdr0.y > 0u && hdr0.y <= LIGHT_ALIAS_MAX_COUNT
            && int(hdr0.y) == totalLights) {
        outCount = hdr0.y;
        outTotalFlux = uintBitsToFloat(hdr0.z);
        return (outTotalFlux > 0.0) && !isnan(outTotalFlux) && !isinf(outTotalFlux);
    }
    outCount = 0u;
    outTotalFlux = 0.0;
    return false;
}

// Branchless O(1) Vose Alias Table entry decode:
//   entry.x = floatBits(prob), entry.y = aliasIdx, entry.z = floatBits(pdfSelf), entry.w = floatBits(pdfAlias)
void decodeLightAliasEntry(uvec4 entry, uint bin, float u2, out uint outIdx, out float outInvPdf) {
    float prob = uintBitsToFloat(entry.x);
    bool takeSelf = (u2 < prob);
    outIdx = takeSelf ? bin : entry.y;
    float pdf = uintBitsToFloat(takeSelf ? entry.z : entry.w);
    outInvPdf = 1.0 / max(pdf, 1e-7);
}

const uint REGIR_L0_XZ          = 64u;
const uint REGIR_L0_Y           = 32u;
const uint REGIR_L0_CELLS       = 131072u; // 64 * 32 * 64 @ 2 m
const uint REGIR_L1_XZ          = 32u;
const uint REGIR_L1_Y           = 32u;
const uint REGIR_L1_CELLS       = 32768u;  // 32 * 32 * 32 @ 8 m (covers +-128 m vertical)
const uint REGIR_TOTAL_CELLS    = 163840u;
const uint REGIR_SLOTS_PER_CELL = 8u;

struct LightBvhNode {
    vec4 bminAndFlux; // xyz = grid-rel AABB min, w = total effective flux (> 0)
    vec4 bmaxAndMeta; // xyz = grid-rel AABB max, w = uintBitsToFloat(meta)
};

// Validates and unpacks the 32 B LightBVH header stored at index 0 of the packed LightBVH SSBO.
bool unpackLightBvhHeader(LightBvhNode hdr, int totalLights, out int outNodeCount, out int outRootIdx) {
    uint hNodes  = floatBitsToUint(hdr.bminAndFlux.x);
    uint hRoot   = floatBitsToUint(hdr.bminAndFlux.y);
    uint hLights = floatBitsToUint(hdr.bminAndFlux.z);
    uint hMagic  = floatBitsToUint(hdr.bminAndFlux.w);
    if (hMagic == LIGHT_BVH_MAGIC && hNodes > 0u && hNodes <= LIGHT_BVH_MAX_NODES
            && hRoot < hNodes && int(hLights) == totalLights) {
        outNodeCount = int(hNodes);
        outRootIdx = int(hRoot);
        return true;
    }
    outNodeCount = 0;
    outRootIdx = -1;
    return false;
}

// Conservative per-pixel surface-aware LightBVH node importance (NVIDIA RTXDI / Conty & Kulla style).
// Uses exact surface position surfPosGrid (grid-local) and unit normal surfN so every pixel traverses
// the continuous LightBVH independently with zero 2m x 2m world-cell correlation:
//   - Prunes nodes strictly beyond MAX_EMISSIVE_RADIUS (32 m) + patch extent margin (34 m).
//   - Prunes nodes whose entire padded AABB lies strictly behind the surface tangent plane
//     (dot(surfN, furthestCorner - surfPosGrid) <= -0.05) on one-sided opaque surfaces.
//   - Weights remaining nodes by nodeFlux * hemisphereWeight / (d^2 + 0.5) * smoothWindow.
float evalLightBvhNodeImportance(LightBvhNode node, vec3 surfPosGrid, vec3 surfN, uint matId) {
    float flux = node.bminAndFlux.w;
    if (flux <= 1e-6) {
        return 0.0;
    }
    vec3 bmin = node.bminAndFlux.xyz;
    vec3 bmax = node.bmaxAndMeta.xyz;

    vec3 closest = clamp(surfPosGrid, bmin, bmax);
    vec3 diffClosest = closest - surfPosGrid;
    float d2 = dot(diffClosest, diffClosest);
    const float BVH_MAX_REACH = 34.0;
    const float BVH_MAX_REACH_SQ = BVH_MAX_REACH * BVH_MAX_REACH;
    if (d2 > BVH_MAX_REACH_SQ) {
        return 0.0;
    }

    float hemiWeight = 1.0;
    bool twoSided = (matId == GBUF_MAT_FOLIAGE || matId == GBUF_MAT_LEAVES);
    if (!twoSided && dot(surfN, surfN) > 0.25) {
        // Pad AABB by 0.75 m to conservatively bound patch half-extents (<= 0.71 m) + 0.02 m planar lift.
        vec3 padMin = bmin - vec3(0.75);
        vec3 padMax = bmax + vec3(0.75);
        vec3 maxCorner = mix(padMin, padMax, greaterThanEqual(surfN, vec3(0.0)));
        float maxHeight = dot(surfN, maxCorner - surfPosGrid);
        if (maxHeight <= -0.05) {
            return 0.0;
        }
        vec3 toMax = maxCorner - surfPosGrid;
        float maxCos = clamp(maxHeight * inversesqrt(max(dot(toMax, toMax), 1e-6)), 0.0, 1.0);
        vec3 toCenter = 0.5 * (bmin + bmax) - surfPosGrid;
        float centerCos = clamp(dot(surfN, toCenter) * inversesqrt(max(dot(toCenter, toCenter), 1e-6)), 0.0, 1.0);
        hemiWeight = max(mix(centerCos, maxCos, 0.5), 0.15);
    }

    float u2 = d2 / BVH_MAX_REACH_SQ;
    float win = clamp(1.0 - u2 * u2, 0.0, 1.0);
    return (flux * hemiWeight / (d2 + 0.5)) * (win * win + 0.02);
}

bool regirLookupCellBase(vec3 posGridLocal, out uint outCellBase, out bool outIsL1) {
    ivec3 relL0 = ivec3(floor(posGridLocal * 0.5));
    if (all(greaterThanEqual(relL0, ivec3(0))) && all(lessThan(relL0, ivec3(64, 32, 64)))) {
        uint flatIdx = (uint(relL0.y) * REGIR_L0_XZ + uint(relL0.z)) * REGIR_L0_XZ + uint(relL0.x);
        outCellBase = flatIdx * REGIR_SLOTS_PER_CELL;
        outIsL1 = false;
        return true;
    }
    ivec3 relL1 = ivec3(floor((posGridLocal - vec3(-64.0, -96.0, -64.0)) * 0.125));
    if (all(greaterThanEqual(relL1, ivec3(0))) && all(lessThan(relL1, ivec3(32, 32, 32)))) {
        uint flatIdx = REGIR_L0_CELLS + (uint(relL1.y) * REGIR_L1_XZ + uint(relL1.z)) * REGIR_L1_XZ + uint(relL1.x);
        outCellBase = flatIdx * REGIR_SLOTS_PER_CELL;
        outIsL1 = true;
        return true;
    }
    outCellBase = 0u;
    outIsL1 = false;
    return false;
}

uint packRegirWeightFlags(float W, uint flags16) {
    uint w16 = packHalf2x16(vec2(clamp(sanitizeFloat(W), 0.0, 65000.0), 0.0)) & 0xFFFFu;
    return w16 | ((flags16 & 0xFFFFu) << 16u);
}

void unpackRegirReservoir(uvec2 raw, out uint outLightId, out float outW, out uint outFlags) {
    outLightId = raw.x;
    outW = unpackHalf2x16(raw.y & 0xFFFFu).x;
    if (isnan(outW) || isinf(outW) || outW < 0.0) {
        outW = 0.0;
    }
    outFlags = raw.y >> 16u;
}

// IEEE shared-exponent RGB9_E5 (B=15, N=9, max=65408.0) for HDR emissive/dynamic reservoir colors.
uint packR9G9B9E5(vec3 rgb) {
    vec3 c = clamp(sanitizeRgb(rgb, 65408.0), vec3(0.0), vec3(65408.0));
    float maxC = max(c.r, max(c.g, c.b));
    if (maxC <= 1e-10) {
        return 0u;
    }
    int expShared = max(-16, int(floor(log2(maxC)))) + 16;
    float denom = exp2(float(expShared - 24));
    int maxM = int(floor(maxC / denom + 0.5));
    if (maxM >= 512) {
        expShared = min(expShared + 1, 31);
        denom *= 2.0;
    }
    uint e = uint(clamp(expShared, 0, 31));
    uvec3 m = uvec3(clamp(floor(c / denom + 0.5), vec3(0.0), vec3(511.0)));
    return m.r | (m.g << 9u) | (m.b << 18u) | (e << 27u);
}

vec3 unpackR9G9B9E5(uint p) {
    if (p == 0u) {
        return vec3(0.0);
    }
    int e = int((p >> 27u) & 31u);
    float scale = exp2(float(e - 24));
    return vec3(float(p & 511u), float((p >> 9u) & 511u), float((p >> 18u) & 511u)) * scale;
}

// Unified 128-bit ReSTIR DI reservoir packing across resState (RGBA16UI) + resStats (RG32UI):
//   resStats.x = lightId (bit 31 = dynamic flag, bits 0..30 = static patch index; RESTIR_LIGHT_INVALID = empty)
//   resStats.y = floatBitsToUint(W) (full FP32 unbiased reservoir weight)
//   resState.x = patchUV (u8 | (v8 << 8))
//   resState.y = M (bits 0..7, 0..255) | (flags << 8, bit0=valid, bit1=dynSkipEntitySelfShadow)
//   resState.z = packR9G9B9E5(color) & 0xFFFFu
//   resState.w = packR9G9B9E5(color) >> 16u
uvec4 packUnifiedResState(vec2 patchUV, float M, uint flags, vec3 colorRgb) {
    uint u8 = uint(clamp(round(clamp(patchUV.x, 0.0, 1.0) * 255.0), 0.0, 255.0));
    uint v8 = uint(clamp(round(clamp(patchUV.y, 0.0, 1.0) * 255.0), 0.0, 255.0));
    uint m8 = uint(clamp(round(max(M, 0.0)), 0.0, 255.0));
    uint colPacked = packR9G9B9E5(colorRgb);
    return uvec4(
        u8 | (v8 << 8u),
        m8 | ((flags & 0xFFu) << 8u),
        colPacked & 0xFFFFu,
        colPacked >> 16u
    );
}

uvec4 packUnifiedResStats(uint lightId, float W) {
    float safeW = clamp(sanitizeFloat(W), 0.0, 1024.0);
    return uvec4(lightId, floatBitsToUint(safeW), 0u, 0u);
}

bool unpackUnifiedReservoir(
    uvec4 stateRaw,
    uvec2 statsRaw,
    out uint outLightId,
    out float outW,
    out vec2 outPatchUV,
    out float outM,
    out uint outFlags,
    out vec3 outColorRgb
) {
    outLightId = statsRaw.x;
    outW = sanitizeFloat(uintBitsToFloat(statsRaw.y));
    if (outW < 0.0) {
        outW = 0.0;
    }
    outPatchUV = vec2(float(stateRaw.x & 0xFFu), float((stateRaw.x >> 8u) & 0xFFu)) * (1.0 / 255.0);
    outM = float(stateRaw.y & 0xFFu);
    outFlags = (stateRaw.y >> 8u) & 0xFFu;
    uint colPacked = (stateRaw.z & 0xFFFFu) | ((stateRaw.w & 0xFFFFu) << 16u);
    outColorRgb = unpackR9G9B9E5(colPacked);
    return (outLightId != RESTIR_LIGHT_INVALID) && ((outFlags & 1u) != 0u) && (outM > 0.0);
}

#endif
