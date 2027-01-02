#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef HYBRID_TRANSLUCENT_GLASS_ONLY
#define HYBRID_TRANSLUCENT_GLASS_ONLY 0
#endif
#ifndef HYBRID_TRANSLUCENT_NO_WATER
#define HYBRID_TRANSLUCENT_NO_WATER 0
#endif
#if HYBRID_TRANSLUCENT_GLASS_ONLY && !HYBRID_TRANSLUCENT_NO_WATER
#undef HYBRID_TRANSLUCENT_NO_WATER
#define HYBRID_TRANSLUCENT_NO_WATER 1
#endif
#if defined(HYBRID_SHARC_INT64_ATOMICS) && HYBRID_SHARC_INT64_ATOMICS
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
#endif
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
#extension GL_EXT_ray_query : require
#if !HYBRID_TRANSLUCENT_NO_WATER
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
#extension GL_EXT_ray_tracing_position_fetch : require
#endif
#endif
layout (binding = 17) uniform accelerationStructureEXT tlas;
#if !HYBRID_TRANSLUCENT_NO_WATER
#define RT_META_BINDING 18
#endif
#define SHARC_KEYS_BINDING 26
#define SHARC_RESOLVED_BINDING 27
#include "hybrid/sharc_common.glsl"
#endif

#include "hybrid/rt_common.glsl"
#if !HYBRID_TRANSLUCENT_NO_WATER
#include "hybrid/rt_hit_fetch.glsl"
#endif
#include "hybrid/common.glsl"
#include "hybrid/voxel_geom.glsl"
#include "hybrid/light_common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/atmosphere_physical.glsl"
#include "hybrid/clouds_common.glsl"
#include "hybrid/specular_common.glsl"
#if !HYBRID_TRANSLUCENT_NO_WATER
#include "hybrid/translucent_water_waves.glsl"
#endif
#include "hybrid/translucent_water_optics.glsl"
#if !HYBRID_TRANSLUCENT_NO_WATER
#define RAIN_RIPPLE_READ_BINDING 19
#include "hybrid/rain_ripples.glsl"
#endif
#define HYBRID_DYN_LIGHTS_BINDING 23
#include "hybrid/entity_lighting.glsl"

layout (binding = 0) uniform TranslucentUB {
    mat4 MVP;
    mat4 ShadowVP;
    mat4 InvCurrMVP;
    vec4 SunColorAndElev;
    vec4 TranslucentSunDir4;    // xyz = sunDir, w = isUnderwater
    vec4 TranslucentCamTime4;   // xyz = mod1024 camPos, w = timeSec
    vec4 TranslucentRenderSize4;// xy = renderSize, z = hasColoredShadow, w = eyeSkyLight
    vec4 VoxelCamOffset;
    vec4 VoxelOriginMod;
    vec4 LightGridCamOffset;
    vec4 LightGridOriginInfo;
    mat4 ModelViewMat;
    vec4 TranslucentEnvFog4;    // rgb = envFogColor (sRGB), w = nightVisionScale
    vec4 TranslucentEnvMeta4;   // x = dimMode (bits 0..3) | camAirSkyOpen (16) | camOverburdenGe6 (32) | useFarCsm (64) | hasSkyColBuf (128) | hasDynLights (256), y = fogMode, z = hasSkyLight, w = renderDistBlocks
    vec4 TranslucentBlockFog4;  // xyz = blockFogAnchor, w = calibration (0 when inactive)
    vec4 TranslucentTlasOffset4;// xyz = tlasCamOffset, w = float(rtFlags)
    vec4 TranslucentRainRipple4;// x = rainLevel, y = rippleGridActive, zw = visualSunDir.xz
    mat4 CloudShadowVP;
    vec4 CloudShadowBounds;     // x = originX, y = originZ, z = halfExtent, w = active
    vec4 TranslucentCloudMeta4; // x = cloudsEnabled, y = camWorldY, zw = jitterUvOffset
    vec4 TranslucentTlasAnchor4;// xyz = world block coords of TLAS anchor, w = sharcFrameId
};

layout (binding = 3) uniform sampler2D Sampler0;
layout (binding = 4) uniform sampler2D HdrOpaqueBg;
layout (binding = 5) uniform sampler2D GDepth;
layout (binding = 6) uniform sampler2D ShadowMap;
layout (binding = 7) uniform sampler2D ColoredShadowMap;
layout (binding = 8) uniform sampler3D InIrc;
layout (binding = 11) uniform sampler3D FroxelAccum;
layout (binding = 12) uniform sampler2D SkyViewLUT;
layout (binding = 13) uniform usampler3D VoxelOccupancy;
layout (binding = 14) uniform sampler2D BlockFogHalf;
layout (binding = 15) uniform sampler3D VoxelAlbedoEmit;
layout (binding = 16) uniform sampler2D uMaterialAtlas;
layout (binding = 20) uniform sampler2D SkyCloudEnvLUT;
layout (binding = 21) uniform sampler3D AerialPerspectiveLUT;
layout (binding = 22) uniform sampler2D BeerShadowMap;
layout (binding = 24) uniform sampler2D CloudResolved;
layout (binding = 25) uniform sampler2D CloudMeta;
layout (binding = 28) uniform sampler2D HizDepth;

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
layout (binding = 9, std430) readonly buffer EmissiveLightsBuf {
    EmissiveLight lights[];
};

layout (binding = 10, std430) readonly buffer LightGridBuf {
    uint cells[];
};
#endif

layout (binding = 29, std430) readonly buffer VoxelSkyColumnBuf {
    uvec4 cols[];
} voxelSkyColumns;

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec3 camRelPos;
layout (location = 4) in flat uint materialAttr;
layout (location = 5) in float skyLightNorm;
layout (location = 6) in flat float fadeFactor;

#ifndef HYBRID_DUAL_SRC_BLEND
#define HYBRID_DUAL_SRC_BLEND 1
#endif

layout (location = 0, index = 0) out vec4 outHdrAdd;
#if HYBRID_DUAL_SRC_BLEND
layout (location = 0, index = 1) out vec4 outHdrMul;
#endif

const uint MAT_WATER = 3u;
const uint MAT_EMISSIVE = 4u;
const uint MAT_STAINED_GLASS = 6u;
const uint MAT_TRANSLUCENT_GEL = 7u;
const uint MAT_SLIME = 9u;
const uint MAT_HONEY = 10u;

const float HDR_CLAMP_MAX = 60000.0;
float gCachedPathSkyOpen = -1.0;
float gCachedPathExitsOpenSky = -1.0;

int getTranslucentDimMode() {
    return int(round(TranslucentEnvMeta4.x)) & 15;
}

float getTranslucentCamAirSkyOpen() {
    return ((int(round(TranslucentEnvMeta4.x)) & 16) != 0) ? 1.0 : 0.0;
}

bool getTranslucentCamOverburdenGe6() {
    return (int(round(TranslucentEnvMeta4.x)) & 32) != 0;
}

bool getTranslucentHasFarCsm() {
    return (int(round(TranslucentEnvMeta4.x)) & 64) != 0;
}

bool getTranslucentHasSkyColBuf() {
    return (int(round(TranslucentEnvMeta4.x)) & 128) != 0;
}

bool getTranslucentHasDynLights() {
    return (int(round(TranslucentEnvMeta4.x)) & 256) != 0;
}

uint skyColWordMask(uint a, uint b, uint wBase) {
    if (b < wBase || a > wBase + 31u) {
        return 0u;
    }
    uint lo = (a > wBase) ? (a - wBase) : 0u;
    uint hi = (b < wBase + 31u) ? (b - wBase) : 31u;
    uint n = hi - lo + 1u;
    uint m = (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    return m << lo;
}

uvec4 buildSkyColMask128(uint startBit, uint count) {
    uint endExcl = startBit + count;
    uint b0 = min(endExcl, 128u) - 1u;
    uvec4 m = uvec4(
        skyColWordMask(startBit, b0, 0u),
        skyColWordMask(startBit, b0, 32u),
        skyColWordMask(startBit, b0, 64u),
        skyColWordMask(startBit, b0, 96u)
    );
    if (endExcl > 128u) {
        uint b1 = endExcl - 129u;
        m.x |= skyColWordMask(0u, b1, 0u);
        m.y |= skyColWordMask(0u, b1, 32u);
        m.z |= skyColWordMask(0u, b1, 64u);
        m.w |= skyColWordMask(0u, b1, 96u);
    }
    return m;
}

void emitTranslucentOutput(vec3 addRgb, float reactiveAlpha, vec3 mulRgb) {
    vec3 safeAdd = sanitizeRgb(addRgb, HDR_CLAMP_MAX);
    vec3 safeMul = sanitizeMul(mulRgb);
#if HYBRID_DUAL_SRC_BLEND
    outHdrAdd = vec4(safeAdd, clamp(reactiveAlpha, 0.0, 1.0));
    outHdrMul = vec4(safeMul, 1.0);
#else
    // PA-06: Standard premultiplied alpha fallback (ONE, ONE_MINUS_SRC_ALPHA) when dualSrcBlend is unsupported.
    outHdrAdd = vec4(safeAdd, clamp(1.0 - dot(safeMul, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0));
#endif
}

vec3 getEnvFogLinear() {
    return srgbToLinear(clamp(TranslucentEnvFog4.rgb, vec3(0.0), vec3(1.0)));
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
bool isVoxelWater(vec3 posCamRel, bool fallbackUnderwater) {
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return fallbackUnderwater;
    }
    ivec3 tc = (ivec3(floor(p)) + ivec3(VoxelOriginMod.xyz)) & 127;
    return isVoxelWaterOcc(texelFetch(VoxelOccupancy, tc, 0).r);
}
#endif

// Verifies whether a 3D air sample inside the 128^3 voxel window has an unobstructed ceiling above it
// (strictly 0.0 under any solid/partial cave roof; returns 1.0 outside the 128^3 voxel window).
// Uses L2-resident 128x128 RGBA32UI VoxelSkyColumnBuf (1 load vs 28..84 random 3D VoxelOccupancy fetches;
// tests EVERY Y slice in [vy0 + 1, vy0 + maxDy], preserving 0% cave_leak invariant).
float evalTranslucentVoxelAirSkyOpen(vec3 posCamRel) {
    if (TranslucentCamTime4.y + posCamRel.y >= 320.0) {
        return 1.0;
    }
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return 1.0;
    }
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    int tx = (int(floor(p.x)) + originMod.x) & 127;
    int vy0 = int(floor(p.y));
    int tz = (int(floor(p.z)) + originMod.z) & 127;
    int maxDy = min(56, 127 - vy0);
    if (maxDy <= 0) {
        return 1.0;
    }
    if (getTranslucentHasSkyColBuf()) {
        uint tyStart = uint((vy0 + 1 + originMod.y) & 127);
        uvec4 col = voxelSkyColumns.cols[(uint(tz) << 7u) | uint(tx)];
        uvec4 hit = col & buildSkyColMask128(tyStart, uint(maxDy));
        return ((hit.x | hit.y | hit.z | hit.w) != 0u) ? 0.0 : 1.0;
    }
    for (int dy = 1; dy <= maxDy; dy += (dy < 16 ? 1 : (dy < 36 ? 2 : 4))) {
        int ty = (vy0 + dy + originMod.y) & 127;
        uint occ = texelFetch(VoxelOccupancy, ivec3(tx, ty, tz), 0).r;
        if (occ != 0u && ((0x132u & (1u << (occ >> 28u))) != 0u)) {
            return 0.0;
        }
    }
    return 1.0;
}

float evalTranslucentVoxelAirSkyOpenSmooth(vec3 posCamRel) {
    if (TranslucentCamTime4.y + posCamRel.y >= 320.0) {
        return 1.0;
    }
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    vec3 edgeDist = min(p, vec3(128.0) - p);
    float minEdge = min(edgeDist.x, min(edgeDist.y, edgeDist.z));
    if (minEdge <= 0.0) {
        return 1.0;
    }
    float rawOpen = evalTranslucentVoxelAirSkyOpen(posCamRel);
    float edgeFade = 1.0 - smoothstep(0.0, 4.0, minEdge);
    return mix(rawOpen, 1.0, edgeFade);
}

float evalTranslucentOpenCamW(float eyeSky) {
    float eyeW = smoothstep(0.50, 0.85, eyeSky);
    if (eyeW <= 0.001) {
        return 0.0;
    }
    return eyeW * getTranslucentCamAirSkyOpen();
}

bool evalTranslucentCamOverburdenGe6() {
    return getTranslucentCamOverburdenGe6();
}

float evalTranslucentVoxelPathSkyOpen(vec3 rayDir, float dist) {
    if (gCachedPathSkyOpen >= 0.0) {
        return gCachedPathSkyOpen;
    }
    // AP is identically 0 below 28m and border fog is 0 below 16m; skip upward probes at short range.
    if (dist < 16.0) {
        gCachedPathSkyOpen = 0.0;
        return 0.0;
    }
    float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    float openCamW = evalTranslucentOpenCamW(eyeSky);
    if (openCamW >= 0.999) {
        gCachedPathSkyOpen = 1.0;
        return 1.0;
    }
    // Lean 3-tap smooth fraction with 128^3 box-edge fade (eliminates binary overhang walls & box seams).
    float maxProbe = min(dist, 54.0);
    float o0 = evalTranslucentVoxelAirSkyOpenSmooth(rayDir * (maxProbe * 0.25));
    float o1 = evalTranslucentVoxelAirSkyOpenSmooth(rayDir * (maxProbe * 0.58));
    float o2 = evalTranslucentVoxelAirSkyOpenSmooth(rayDir * (maxProbe * 0.90));
    float pathOpen = (o0 + o1 + o2) * (1.0 / 3.0);
    gCachedPathSkyOpen = mix(pathOpen, 1.0, openCamW);
    return gCachedPathSkyOpen;
}

// Strictly 0.0 inside cave_leak / cave_sealed (solid rock overburden covers camera or midAir/nearSurfAir),
// returns 1.0 when a distant ray (>64m) exits a porch/window/balcony/overhang into open sunlit outdoor air.
// For distant outdoor targets (dist > 64m, surfSky > 0.15, surfWorldY >= 56.0), bypasses camOverburdenGe6
// and probes near the outer 128^3 voxel-window rim (min(dist - 1.5, 62.0)) so wide (>60m) floating islands
// overhead do not block distant mountain/ocean aerial perspective.
float evalTranslucentPathExitsToOpenSky(vec3 rayDir, float dist, float surfSky, float surfWorldY) {
    if (gCachedPathExitsOpenSky >= 0.0) {
        return gCachedPathExitsOpenSky;
    }
    if (dist <= 64.0) {
        gCachedPathExitsOpenSky = 0.0;
        return 0.0;
    }
    float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    if (evalTranslucentOpenCamW(eyeSky) >= 0.999) {
        gCachedPathExitsOpenSky = 1.0;
        return 1.0;
    }
    bool distantOutdoorTarget = (surfSky > 0.15 && surfWorldY >= 56.0);
    if (!distantOutdoorTarget && eyeSky < 0.05 && evalTranslucentCamOverburdenGe6()) {
        gCachedPathExitsOpenSky = 0.0;
        return 0.0;
    }
    float midOpen = evalTranslucentVoxelAirSkyOpen(rayDir * min(dist * 0.5, 44.0));
    if (midOpen > 0.5) {
        float nearOpen = evalTranslucentVoxelAirSkyOpen(rayDir * max(min(dist - 1.5, 56.0), 1.0));
        if (nearOpen > 0.5 || !distantOutdoorTarget) {
            gCachedPathExitsOpenSky = nearOpen;
            return gCachedPathExitsOpenSky;
        }
    } else if (!distantOutdoorTarget) {
        gCachedPathExitsOpenSky = 0.0;
        return 0.0;
    }
    float nearOpenRim = evalTranslucentVoxelAirSkyOpen(rayDir * max(min(dist - 1.5, 56.0), 1.0));
    float rimOpen = evalTranslucentVoxelAirSkyOpenSmooth(rayDir * max(min(dist - 1.5, 62.0), 1.0));
    gCachedPathExitsOpenSky = max(nearOpenRim, rimOpen);
    return gCachedPathExitsOpenSky;
}

#if !HYBRID_TRANSLUCENT_NO_WATER
vec3 sampleIrcAir(vec3 posCamRel, vec3 N);
#endif
vec3 sampleSkyCloudEnv(vec3 dir);
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse, float surfDist, float maxVisDist);
vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse, float surfDist);
#endif
#if !HYBRID_TRANSLUCENT_NO_WATER
vec3 evalLightGridUnshadowed(vec3 posCamRel, vec3 N);

// 24-step 3D voxel DDA / adaptive-range RT reflection fallback when SSR misses; skips startVoxel
// unconditionally to prevent self-hits on waterlogged partial blocks (vtype 5/6/8).
// lightGridMode: 0 = skip, 1 = fast unshadowed LightGrid (0 RT rays), 2 = shadowed LightGrid.
vec3 traceWaterVoxelRefl(vec3 originCamRel, vec3 R, float dayFactor, float skyLight, float surfDist, float maxRtDist, int lightGridMode, out float voxelSkyVis) {
    int dimMode = getTranslucentDimMode();
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        vec3 eyeCamRel = extractEyeCamRel(InvCurrMVP);
        vec3 toEyeVec = eyeCamRel - originCamRel;
        float origDist = length(toEyeVec);
        vec3 toCam = toEyeVec / max(origDist, 1e-4);
        vec3 rtOrigCamRel = originCamRel + toCam * 0.015;
        vec3 originTlas = rtOrigCamRel + TranslucentTlasOffset4.xyz;
        RtHitInfo hit;
        if (rtTraceDetailedOpaque(originTlas, R, 0.005, maxRtDist,
                RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY, hit)) {
            voxelSkyVis = 0.0;
            vec3 hitCamRel = rtOrigCamRel + R * hit.hitT;
            vec3 hitWin = hitCamRel + VoxelCamOffset.xyz;
            float amb = 0.055 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.008;
            bool hasSun = (TranslucentEnvMeta4.z > 0.5 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001);
            vec3 sunDir = hasSun ? normalize(TranslucentSunDir4.xyz) : vec3(0.0, 1.0, 0.0);
            bool useRtFullSun = ((rtFlags & RT_FLAG_FULL_SUN) != 0u);
            bool inNearCsm = (!useRtFullSun) && (max(abs(hitCamRel.x), abs(hitCamRel.z)) < 60.0) && (abs(hitCamRel.y) < 96.0);
            // Live sky-hemisphere ambient for distant (>64m) & IRC-empty leaf hits (strictly 0.0 in caves via evalSkyGate).
            float hitSkyGate = (dimMode == 0) ? evalSkyGate(skyLight) : 0.0;
            vec3 skyHemiAmb = (hitSkyGate > 0.001)
                    ? (sampleSkyCloudEnv(normalize(vec3(hit.normal.x, max(hit.normal.y, 0.15), hit.normal.z))) * (0.42 * hitSkyGate))
                    : vec3(0.0);
            if (rtIsEntityHit(hit.customIndex)) {
                vec3 entAlb;
                float entEmit;
                bool entGlossy;
                rtUnpackEntityPart(hit.customIndex, entAlb, entEmit, entGlossy);
                vec3 irc = sampleIrcAir(hitCamRel, hit.normal);
                if (any(lessThan(hitWin, vec3(0.5))) || any(greaterThanEqual(hitWin, vec3(127.5)))) {
                    irc = skyHemiAmb;
                }
                vec3 entSun = vec3(0.0);
                if (hasSun) {
                    float ndotl = max(dot(hit.normal, sunDir), 0.0);
                    if (ndotl > 0.0) {
                        float vis = inNearCsm
                                ? isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0, hitCamRel, hit.normal, skyLight, false)
                                : smoothstep(0.05, 0.55, skyLight);
                        if (vis > 0.001 && CloudShadowBounds.w > 0.5) {
                            vis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds);
                        }
                        entSun = SunColorAndElev.rgb * (ndotl * vis);
                    }
                }
                return entAlb * (amb + irc + entSun) + entAlb * entEmit;
            }
            if (all(greaterThanEqual(hitWin, vec3(0.5))) && all(lessThan(hitWin, vec3(127.5)))) {
                vec3 sampleBlockWin = clamp(hitWin - hit.normal * 0.08, vec3(0.0), vec3(127.999));
                ivec3 tc = (ivec3(floor(sampleBlockWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                uint hitOcc = texelFetch(VoxelOccupancy, tc, 0).r;
                vec3 hitAlb;
                float hitEmit;
                uint hitMatId;
                float mipLod = clamp(log2(max(hit.hitT * 0.5, 1.0)), 0.0, 3.0);
                // Lean hit shade in lightGridMode == 0 (glass & distant water RT refl): skip uMaterialAtlas.
                bool sampledHit = (lightGridMode == 0)
                        ? rtSampleDistantSurface(hit, Sampler0, mipLod, hitAlb, hitEmit, hitMatId)
                        : rtSampleDistantSurface(hit, Sampler0, uMaterialAtlas, mipLod, hitAlb, hitEmit, hitMatId);
                if (!sampledHit) {
                    vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                    hitAlb = srgbToLinear(ae.rgb);
                    hitEmit = ae.a;
                }
                if (!isVoxelEmissiveFaceLit(hitOcc, hit.normal)) {
                    hitEmit = 0.0;
                }
                vec3 irc = vec3(0.0);
                float sharcSunHint = 1.0;
                if ((rtFlags & RT_FLAG_SHARC_ACTIVE) != 0u) {
                    if (lightGridMode == 0 && hitSkyGate > 0.5) {
                        irc = skyHemiAmb;
                    } else {
                        vec3 sharcRad;
                        float sharcConf;
                        if (sharcQuery(
                                ivec3(round(TranslucentTlasAnchor4.xyz)),
                                hitCamRel + TranslucentTlasOffset4.xyz,
                                hit.normal,
                                length(hitCamRel),
                                uint(round(TranslucentTlasAnchor4.w)) & SHARC_FRAME_MASK,
                                sharcRad, sharcConf)) {
                            irc = sharcRad;
                            if (sharcConf >= 2.0) {
                                float sharcLum = dot(sharcRad, vec3(0.2126, 0.7152, 0.0722));
                                sharcSunHint = smoothstep(mix(0.003, 0.015, dayFactor), mix(0.02, 0.14, dayFactor), sharcLum);
                            }
                        }
                    }
                } else {
                    irc = sampleIrcAir(hitCamRel, hit.normal);
                }
                bool isLeafHit = (hit.layer == 1u);
                vec3 nearSun = vec3(0.0);
                if (hasSun) {
                    float ndotl = isLeafHit
                        ? (max(dot(hit.normal, sunDir), 0.0) * 0.72 + max(-dot(hit.normal, sunDir), 0.0) * 0.28)
                        : max(dot(hit.normal, sunDir), 0.0);
                    if (ndotl > 0.0) {
                        // Zero secondary sun RT rays in full-res fragment pass:
                        // use Near CSM when active, else SHaRC-guided hitSkyGate (0% cave_leak).
                        vec3 csmPos = isLeafHit ? (hitCamRel + sunDir * 0.45) : hitCamRel;
                        float vis = inNearCsm
                                ? isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0, csmPos, hit.normal, skyLight, false)
                                : (hitSkyGate * sharcSunHint);
                        if (vis > 0.001 && CloudShadowBounds.w > 0.5) {
                            vis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds);
                        }
                        nearSun = SunColorAndElev.rgb * (ndotl * vis);
                    }
                }
                // Zero secondary LightGrid RT rays on reflection hits: fast unshadowed LightGrid + World-Locked SHaRC.
                vec3 nearBlock = (lightGridMode > 0) ? evalLightGridUnshadowed(hitCamRel, hit.normal) : vec3(0.0);
                if (isLeafHit && dot(irc, vec3(0.2126, 0.7152, 0.0722)) < 0.02) {
                    irc = max(irc, skyHemiAmb);
                }
                return hitAlb * (amb + nearSun + nearBlock + irc) + hitAlb * (hitEmit * HYBRID_EMISSIVE_RADIANCE_SCALE);
            }
            // Distant off-screen terrain (> +-64m): BDA + optional uMaterialAtlas + World-Locked SHaRC (0 secondary RT rays).
            vec3 distAlb = vec3(0.28, 0.34, 0.42);
            float distEmit = 0.0;
            uint distMatId = 1u;
            float distLod = clamp(log2(max(hit.hitT * 0.5, 1.0)), 0.5, 3.0);
            if (lightGridMode == 0) {
                rtSampleDistantSurface(hit, Sampler0, distLod, distAlb, distEmit, distMatId);
            } else {
                rtSampleDistantSurface(hit, Sampler0, uMaterialAtlas, distLod, distAlb, distEmit, distMatId);
            }
            bool isDistLeaf = (hit.layer == 1u);
            vec3 distSun = vec3(0.0);
            if (hasSun && hitSkyGate > 0.001) {
                float ndotl = isDistLeaf
                    ? (max(dot(hit.normal, sunDir), 0.0) * 0.72 + max(-dot(hit.normal, sunDir), 0.0) * 0.28)
                    : max(dot(hit.normal, sunDir), 0.0);
                if (ndotl > 0.0) {
                    float vis = inNearCsm
                            ? isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0,
                                    isDistLeaf ? (hitCamRel + sunDir * 0.45) : hitCamRel, hit.normal, skyLight, false)
                            : hitSkyGate;
                    if (vis > 0.001 && CloudShadowBounds.w > 0.5) {
                        vis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds);
                    }
                    distSun = SunColorAndElev.rgb * (ndotl * vis);
                }
            }
            vec3 distIrc = (lightGridMode == 0 && hitSkyGate > 0.5) ? skyHemiAmb : sampleIrcAir(hitCamRel, hit.normal);
            return distAlb * (amb + max(skyHemiAmb, distIrc) + distSun) + distAlb * (distEmit * HYBRID_EMISSIVE_RADIANCE_SCALE);
        }
        voxelSkyVis = 1.0;
        return vec3(0.0);
    }
#endif
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    vec3 p = originCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        voxelSkyVis = 1.0;
        return vec3(0.0);
    }
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, R, voxel, stepDir, tMax, tDelta);
    ivec3 startVoxel = voxel;
    vec3 hitN = -R;
    float hitT = 0.0;

    for (int i = 0; i < 24; ++i) {
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) {
            break;
        }
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype != 3u && vtype != 7u) {
                    vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                    ae.rgb = srgbToLinear(ae.rgb);
                    voxelSkyVis = 0.0;
                    vec3 hitCamRel = originCamRel + R * hitT;
                    vec3 voxSun = vec3(0.0);
                    if (TranslucentEnvMeta4.z > 0.5 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001) {
                        vec3 sunDir = normalize(TranslucentSunDir4.xyz);
                        float ndotl = (vtype == 2u)
                                ? (max(dot(hitN, sunDir), 0.0) * 0.72 + max(-dot(hitN, sunDir), 0.0) * 0.28)
                                : max(dot(hitN, sunDir), 0.0);
                        if (ndotl > 0.0) {
                            float vis = isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0, hitCamRel, hitN, skyLight, false);
                            if (vis > 0.001 && CloudShadowBounds.w > 0.5) {
                                vis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds);
                            }
                            voxSun = SunColorAndElev.rgb * (ndotl * vis);
                        }
                    }
                    vec3 voxBlock = (lightGridMode == 2)
                            ? evalLightGrid(hitCamRel, hitN, false, surfDist + hitT)
                            : ((lightGridMode == 1) ? evalLightGridUnshadowed(hitCamRel, hitN) : vec3(0.0));
                    vec3 irc = sampleIrcAir(hitCamRel, hitN);
                    float amb = 0.045 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.006;
                    float effEmit = isVoxelEmissiveFaceLit(occ, hitN) ? ae.a : 0.0;
                    return ae.rgb * (amb + voxSun + voxBlock + irc) + ae.rgb * (effEmit * HYBRID_EMISSIVE_RADIANCE_SCALE);
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { hitT = tMax.x; hitN = vec3(float(-stepDir.x), 0.0, 0.0); voxel.x += stepDir.x; tMax.x += tDelta.x; }
        else if (tMax.y <= tMax.z) { hitT = tMax.y; hitN = vec3(0.0, float(-stepDir.y), 0.0); voxel.y += stepDir.y; tMax.y += tDelta.y; }
        else { hitT = tMax.z; hitN = vec3(0.0, 0.0, float(-stepDir.z)); voxel.z += stepDir.z; tMax.z += tDelta.z; }
    }
    voxelSkyVis = 1.0;
    return vec3(0.0);
}
#endif

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
// Pure 20-step 3D voxel DDA visibility check (zero hardware RT rays) for secondary water specular.
#if !HYBRID_TRANSLUCENT_NO_WATER
float traceWaterVoxelVisDdaOnly(vec3 startCamRel, vec3 targetCamRel, vec3 patchNormal, uint patchFlags) {
    vec3 delta = targetCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.15) return 1.0;
    bool isAreaPatch = isEmissiveAreaPatch(patchFlags);
    vec3 p = startCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) return 1.0;

    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, delta / totalDist, voxel, stepDir, tMax, tDelta);
    ivec3 startVoxel = voxel;
    vec3 targetWin = targetCamRel
            - (((patchFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? patchNormal * 0.04 : vec3(0.0))
            + VoxelCamOffset.xyz;
    ivec3 targetVoxel = ivec3(floor(targetWin));
    float targetDist = totalDist - (isAreaPatch ? 0.04 : 0.1);
    float vis = 1.0;
    float t = 0.0;

    for (int i = 0; i < 20; ++i) {
        if (voxel == targetVoxel || t >= targetDist) return vis;
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) return vis;
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype == 2u) {
                    vis *= 0.45;
                    if (vis < 0.05) return 0.0;
                } else if (vtype != 3u && vtype != 6u && vtype != 7u) {
                    return 0.0;
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { t = tMax.x; voxel.x += stepDir.x; tMax.x += tDelta.x; }
        else if (tMax.y <= tMax.z) { t = tMax.y; voxel.y += stepDir.y; tMax.y += tDelta.y; }
        else { t = tMax.z; voxel.z += stepDir.z; tMax.z += tDelta.z; }
    }
    return vis;
}
#endif

// Fast 28-step 3D voxel DDA visibility check for translucent LightGrid specular/diffuse.
float traceWaterVoxelVis(vec3 startCamRel, vec3 targetCamRel, vec3 patchNormal, uint patchFlags) {
    vec3 delta = targetCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.15) return 1.0;
    bool isAreaPatch = isEmissiveAreaPatch(patchFlags);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        if (gl_HelperInvocation) return 1.0;
        float origDist = length(startCamRel);
        vec3 toCam = -startCamRel / max(origDist, 1e-4);
        vec3 rtOrigCamRel = startCamRel + toCam * 0.015;
        vec3 rayDelta = targetCamRel - rtOrigCamRel;
        float rayDist = length(rayDelta);
        if (rayDist <= 0.10) return 1.0;
        vec3 dir = rayDelta / rayDist;
        vec3 originWin = rtOrigCamRel + VoxelCamOffset.xyz;
        vec3 targetWin = targetCamRel + VoxelCamOffset.xyz;
        float tMax = isAreaPatch
                ? rtClipTMaxToAreaSample(rayDist, true)
                : rtClipTMaxToTargetVoxel(originWin, dir, targetWin, rayDist - 0.05);
        if (tMax <= 0.002) return 1.0;
        vec3 originTlas = rtOrigCamRel + TranslucentTlasOffset4.xyz;
        return rtIsOccludedOpaque(originTlas, dir, 0.005, tMax,
                RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY) ? 0.0 : 1.0;
    }
#endif
    vec3 p = startCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) return 1.0;

    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, delta / totalDist, voxel, stepDir, tMax, tDelta);
    ivec3 startVoxel = voxel;
    vec3 targetWin = targetCamRel
            - (((patchFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? patchNormal * 0.04 : vec3(0.0))
            + VoxelCamOffset.xyz;
    ivec3 targetVoxel = ivec3(floor(targetWin));
    float targetDist = totalDist - (isAreaPatch ? 0.04 : 0.1);
    float vis = 1.0;
    float t = 0.0;

    for (int i = 0; i < 28; ++i) {
        if (voxel == targetVoxel || t >= targetDist) return vis;
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) return vis;
        if (voxel != startVoxel) {
            ivec3 tc = (voxel + originMod) & 127;
            uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
            if (occ != 0u) {
                uint vtype = occ >> 28u;
                if (vtype == 2u) {
                    vis *= 0.45;
                    if (vis < 0.05) return 0.0;
                } else if (vtype != 3u && vtype != 6u && vtype != 7u) {
                    return 0.0;
                }
            }
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) { t = tMax.x; voxel.x += stepDir.x; tMax.x += tDelta.x; }
        else if (tMax.y <= tMax.z) { t = tMax.y; voxel.y += stepDir.y; tMax.y += tDelta.y; }
        else { t = tMax.z; voxel.z += stepDir.z; tMax.z += tDelta.z; }
    }
    return vis;
}
#endif

#if !HYBRID_TRANSLUCENT_NO_WATER
// Continuous 8-step Amanatides-Woo 3D DDA water-thickness probe for vertical waterfall columns
// (returns exact exit distance along -V with zero integer-step circular depth cones).
float probeWaterfallThickness(vec3 posCamRel, vec3 rawN, vec3 V) {
    vec3 p = posCamRel - rawN * 0.01 + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return 0.8;
    }
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    ivec3 voxel, stepDir;
    vec3 tMax, tDelta;
    initWaterDda(p, -V, voxel, stepDir, tMax, tDelta);
    float t = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(128)))) {
            return clamp(max(t, 0.8), 0.05, 8.0);
        }
        ivec3 tc = (voxel + originMod) & 127;
        if (!isVoxelWaterOcc(texelFetch(VoxelOccupancy, tc, 0).r)) {
            break;
        }
        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
            t = tMax.x;
            voxel.x += stepDir.x;
            tMax.x += tDelta.x;
        } else if (tMax.y <= tMax.z) {
            t = tMax.y;
            voxel.y += stepDir.y;
            tMax.y += tDelta.y;
        } else {
            t = tMax.z;
            voxel.z += stepDir.z;
            tMax.z += tDelta.z;
        }
        if (t >= 8.0) {
            return 8.0;
        }
    }
    return clamp(t, 0.05, 8.0);
}
#endif

float traceTranslucentDynLightVis(vec3 startCamRel, vec3 surfN, vec3 lightPosCamRel, uint dlFlags) {
    vec3 delta = lightPosCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.20) {
        return 1.0;
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        if (gl_HelperInvocation) {
            return 1.0;
        }
        bool skipEnt = (dlFlags & (DYN_LIGHT_FLAG_PLAYER_HELD | DYN_LIGHT_FLAG_ENTITY_EMITTER)) != 0u;
        vec3 origTlas = startCamRel + surfN * 0.06 + TranslucentTlasOffset4.xyz;
        vec3 rtDelta = (lightPosCamRel + TranslucentTlasOffset4.xyz) - origTlas;
        float rtDist = length(rtDelta);
        float tMax = rtDist - (skipEnt ? 0.15 : 0.35);
        if (tMax <= 0.02) {
            return 1.0;
        }
        uint occMask = RT_MASK_SOLID | RT_MASK_LEAVES
                | ((!skipEnt && (rtFlags & RT_FLAG_HAS_ENTITIES) != 0u) ? RT_MASK_ENTITY : 0u);
        return rtIsOccludedOpaque(origTlas, rtDelta / max(rtDist, 1e-4), 0.02, tMax, occMask) ? 0.0 : 1.0;
    }
#endif
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    return traceWaterVoxelVis(startCamRel + surfN * 0.08, lightPosCamRel, vec3(0.0), EMISSIVE_FLAG_OMNI_SMALL);
#else
    return 1.0;
#endif
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
vec3 evalTranslucentDynamicLightsDiffuseShadowed(vec3 posCamRel, vec3 shadeN, vec3 visN, uint matId, uint maxLights) {
    if (!getTranslucentHasDynLights()) {
        return vec3(0.0);
    }
    uint cnt = min(dynLights.meta.x, min(maxLights, 32u));
    if (cnt == 0u) {
        return vec3(0.0);
    }
    vec3 bestCand = vec3(0.0);
    vec3 bestPos = vec3(0.0);
    uint bestFlags = 0u;
    float bestLum = 0.002;
    for (uint i = 0u; i < cnt; ++i) {
        DynamicLight dl = dynLights.lights[i];
        vec3 toL = dl.posCamRelAndRadius.xyz - posCamRel;
        float dist2 = dot(toL, toL);
        float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
        if (atten <= 0.0) {
            continue;
        }
        vec3 L = toL * inversesqrt(max(dist2, 1e-6));
        float ndotl = evalDynamicLightNdotL(shadeN, L, matId);
        if (ndotl <= 0.0) {
            continue;
        }
        vec3 cand = dl.colorAndPower.rgb * (dl.colorAndPower.w * atten * ndotl);
        float candLum = max(dot(cand, vec3(0.2126, 0.7152, 0.0722)), max(cand.r, max(cand.g, cand.b)) * 0.25);
        if (candLum > bestLum) {
            bestCand = cand;
            bestPos = dl.posCamRelAndRadius.xyz;
            bestFlags = uint(dl.fogAndFlags.w + 0.5);
            bestLum = candLum;
        }
    }
    if (bestLum <= 0.002) {
        return vec3(0.0);
    }
    return bestCand * traceTranslucentDynLightVis(posCamRel, visN, bestPos, bestFlags);
}
#if !HYBRID_TRANSLUCENT_NO_WATER
// Unshadowed dynamic light diffuse for water volume scatter (0 RT rays; water diffuse scatter is subtle).
vec3 evalTranslucentDynamicLightsDiffuseUnshadowed(vec3 posCamRel, vec3 shadeN, uint matId, uint maxLights) {
    if (!getTranslucentHasDynLights()) {
        return vec3(0.0);
    }
    uint cnt = min(dynLights.meta.x, min(maxLights, 32u));
    if (cnt == 0u) {
        return vec3(0.0);
    }
    vec3 sum = vec3(0.0);
    for (uint i = 0u; i < cnt; ++i) {
        DynamicLight dl = dynLights.lights[i];
        vec3 toL = dl.posCamRelAndRadius.xyz - posCamRel;
        float dist2 = dot(toL, toL);
        float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
        if (atten <= 0.0) {
            continue;
        }
        vec3 L = toL * inversesqrt(max(dist2, 1e-6));
        float ndotl = evalDynamicLightNdotL(shadeN, L, matId);
        if (ndotl <= 0.0) {
            continue;
        }
        sum += dl.colorAndPower.rgb * (dl.colorAndPower.w * atten * ndotl);
    }
    return sum;
}
#endif
#endif

vec3 evalTranslucentDynamicLightsSpecularShadowed(vec3 posCamRel, vec3 specN, vec3 visN, vec3 V, float roughness, vec3 F0, uint maxLights) {
    if (!getTranslucentHasDynLights()) {
        return vec3(0.0);
    }
    uint cnt = min(dynLights.meta.x, min(maxLights, 32u));
    if (cnt == 0u) {
        return vec3(0.0);
    }
    vec3 bestCand = vec3(0.0);
    vec3 bestPos = vec3(0.0);
    uint bestFlags = 0u;
    float bestLum = 0.002;
    for (uint i = 0u; i < cnt; ++i) {
        DynamicLight dl = dynLights.lights[i];
        vec3 toL = dl.posCamRelAndRadius.xyz - posCamRel;
        float dist2 = dot(toL, toL);
        float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
        if (atten <= 0.0) {
            continue;
        }
        vec3 L = toL * inversesqrt(max(dist2, 1e-6));
        if (dot(specN, L) <= 0.0) {
            continue;
        }
        vec3 cand = dl.colorAndPower.rgb * (dl.colorAndPower.w * 3.14159265 * atten)
                * evalGgxDirectSpecular(specN, V, L, roughness, F0);
        float candLum = max(dot(cand, vec3(0.2126, 0.7152, 0.0722)), max(cand.r, max(cand.g, cand.b)) * 0.25);
        if (candLum > bestLum) {
            bestCand = cand;
            bestPos = dl.posCamRelAndRadius.xyz;
            bestFlags = uint(dl.fogAndFlags.w + 0.5);
            bestLum = candLum;
        }
    }
    if (bestLum <= 0.002) {
        return vec3(0.0);
    }
    return bestCand * traceTranslucentDynLightVis(posCamRel, visN, bestPos, bestFlags);
}

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
// TLAS-exit Far CSM query (matching direct_sun_rt.comp:sampleFarCsmAtExit):
// Reuses ShadowMap (binding 6) + ShadowVP (with farCamOffset pre-baked) when RT skips Near CSM.
float sampleTranslucentFarCsmAtExit(vec3 exitPos) {
    int resFar = max(textureSize(ShadowMap, 0).x, 1);
    vec4 sc = ShadowVP * vec4(exitPos, 1.0);
    if (sc.w <= 1e-5) {
        return 1.0;
    }
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    vec2 baseUV = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float refZ = ndc.z - 0.0004;
    vec2 shadowPx = baseUV * float(resFar) - 0.5;
    ivec2 basePx = ivec2(floor(shadowPx));
    vec2 frac = shadowPx - vec2(basePx);
    ivec2 maxPx = ivec2(resFar - 1);
    float m00 = texelFetch(ShadowMap, clamp(basePx, ivec2(0), maxPx), 0).r;
    float m10 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 0), ivec2(0), maxPx), 0).r;
    float m01 = texelFetch(ShadowMap, clamp(basePx + ivec2(0, 1), ivec2(0), maxPx), 0).r;
    float m11 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 1), ivec2(0), maxPx), 0).r;
    float vis = mix(
        mix((refZ <= m00) ? 1.0 : 0.0, (refZ <= m10) ? 1.0 : 0.0, frac.x),
        mix((refZ <= m01) ? 1.0 : 0.0, (refZ <= m11) ? 1.0 : 0.0, frac.x),
        frac.y
    );
    float zEdge = max(smoothstep(0.92, 1.0, ndc.z), 1.0 - smoothstep(0.0, 0.08, ndc.z));
    float borderBlend = max(smoothstep(0.88, 1.0, edgeDist), zEdge);
    return mix(vis, 1.0, borderBlend);
}

// Surface Far CSM fallback beyond TLAS edge (cave-safe via skyLight <= 0.01 check).
float sampleTranslucentFarCsmSurface(vec3 posCamRel, vec3 N, vec3 sunDir, float surfDist, float skyLight, float fallback) {
    int resFar = max(textureSize(ShadowMap, 0).x, 1);
    float ndotl = max(dot(N, sunDir), 0.0);
    float farScaleXY = length(vec3(ShadowVP[0][0], ShadowVP[1][0], ShadowVP[2][0]));
    float farTexelWorld = (farScaleXY > 1e-6) ? (2.0 / (farScaleXY * float(resFar))) : 0.5;
    float farBiasDist = (farTexelWorld * 0.85 + 0.0005 * surfDist) * (1.25 - 0.55 * ndotl);
    vec4 sc = ShadowVP * vec4(posCamRel + N * farBiasDist, 1.0);
    if (sc.w <= 1e-5) {
        return fallback;
    }
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return fallback;
    }
    vec2 baseUV = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float bias = max(0.00055 * (1.0 - ndotl), 0.00020);
    float refZ = ndc.z - bias;
    vec2 shadowPx = baseUV * float(resFar) - 0.5;
    ivec2 basePx = ivec2(floor(shadowPx));
    vec2 frac = shadowPx - vec2(basePx);
    ivec2 maxPx = ivec2(resFar - 1);
    float m00 = texelFetch(ShadowMap, clamp(basePx, ivec2(0), maxPx), 0).r;
    float m10 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 0), ivec2(0), maxPx), 0).r;
    float m01 = texelFetch(ShadowMap, clamp(basePx + ivec2(0, 1), ivec2(0), maxPx), 0).r;
    float m11 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 1), ivec2(0), maxPx), 0).r;
    if (max(max(m00, m10), max(m01, m11)) >= 0.99999 && skyLight < 0.15) {
        return smoothstep(0.05, 0.45, skyLight);
    }
    float vis = mix(
        mix((refZ <= m00) ? 1.0 : 0.0, (refZ <= m10) ? 1.0 : 0.0, frac.x),
        mix((refZ <= m01) ? 1.0 : 0.0, (refZ <= m11) ? 1.0 : 0.0, frac.x),
        frac.y
    );
    float zEdge = max(smoothstep(0.92, 1.0, ndc.z), 1.0 - smoothstep(0.0, 0.08, ndc.z));
    float borderBlend = max(smoothstep(0.88, 1.0, edgeDist), zEdge);
    return mix(vis, fallback, borderBlend);
}

// Applies exact direct_sun_rt.comp ray-cylinder exit Far CSM handoff so mountains beyond TLAS
// cast shadows onto translucent surfaces inside the RT cylinder.
float applyTranslucentTlasExitFarCsm(vec3 posCamRel, vec3 sunDir, float rtMaxDist, float rtSunTMax, float rtVis) {
    if (rtVis <= 0.01) {
        return rtVis;
    }
    float worldY = TranslucentCamTime4.y + posCamRel.y;
    float tWorldTop = (sunDir.y > 0.02) ? max((320.0 - worldY) / sunDir.y, 0.0) : 512.0;
    float exitRad = max(rtMaxDist - 16.0, 0.0);
    float a = dot(sunDir.xz, sunDir.xz);
    float b = dot(posCamRel.xz, sunDir.xz);
    float c = dot(posCamRel.xz, posCamRel.xz) - exitRad * exitRad;
    float tExit;
    if (c >= 0.0) {
        tExit = 0.0;
    } else if (a > 1e-6) {
        float disc = max(b * b - a * c, 0.0);
        tExit = max((-b + sqrt(disc)) / a, 0.0);
    } else {
        tExit = 1e9;
    }
    tExit = min(tExit, rtSunTMax);
    if (tExit < tWorldTop) {
        vec3 exitPos = posCamRel + sunDir * max(tExit - 2.0, 0.0);
        float exitFarVis = sampleTranslucentFarCsmAtExit(exitPos);
        float exitWeight = smoothstep(0.0, 16.0, tWorldTop - tExit);
        rtVis = min(rtVis, mix(1.0, exitFarVis, exitWeight));
    }
    return rtVis;
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
float evalTranslucentRtSunWithFade(
    vec3 posCamRel, vec3 N, vec3 rtOrigTlas, vec3 sunDir, float surfDist,
    float rtMaxDist, float rtSunTMax, uint rtFlags, bool allowCutoutAlpha, float skyLight, float fallback, out vec3 outColorTint
) {
    outColorTint = vec3(1.0);
    if (gl_HelperInvocation) {
        return fallback;
    }
    bool hasFarCsm = getTranslucentHasFarCsm();
    float rXZ = length(posCamRel.xz);
    if (rXZ >= rtMaxDist) {
        return hasFarCsm ? sampleTranslucentFarCsmSurface(posCamRel, N, sunDir, surfDist, skyLight, fallback) : fallback;
    }
    float rtVis = rtEvalSunShadowTuring(
        VoxelOccupancy, VoxelAlbedoEmit, rtOrigTlas, sunDir, 0.002, rtSunTMax, rtFlags,
        VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz), allowCutoutAlpha, outColorTint);
    if (hasFarCsm) {
        rtVis = applyTranslucentTlasExitFarCsm(posCamRel, sunDir, rtMaxDist, rtSunTMax, rtVis);
    }
    float edgeFade = smoothstep(max(rtMaxDist - 40.0, 0.0), rtMaxDist, rXZ);
    if (edgeFade > 0.001) {
        float farFallback = hasFarCsm
                ? sampleTranslucentFarCsmSurface(posCamRel, N, sunDir, surfDist, skyLight, fallback)
                : fallback;
        outColorTint = mix(outColorTint, vec3(1.0), edgeFade);
        return mix(rtVis, farFallback, edgeFade);
    }
    return rtVis;
}
#endif

// Single fixed-function opaque RT sun shadow ray for MAT_WATER & MAT_TRANSLUCENT_GEL (ice):
// 320m reach, helper-invocation guarded, eliminates >64m RT_MASK_LEAVES grass-ridge light leaks
// and 8-iter closest-hit overhead, with optional TLAS-exit Far CSM handoff (skipped on glass).
float evalTranslucentFastRtSunWithFade(
    vec3 posCamRel, vec3 N, vec3 rtOrigTlas, vec3 sunDir, float surfDist,
    float rtMaxDist, float tMin, uint effRtFlags, float skyLight, float fallback, bool allowExitFarCsm
) {
    if (gl_HelperInvocation) {
        return fallback;
    }
    bool hasFarCsm = getTranslucentHasFarCsm();
    float rXZ = length(posCamRel.xz);
    float edgeFade = smoothstep(max(rtMaxDist - 40.0, 0.0), rtMaxDist, rXZ);
    float rtVis = 0.0;
    if (rXZ < rtMaxDist) {
        uint sunMask = RT_MASK_SOLID | RT_MASK_LEAVES
                | (((effRtFlags & RT_FLAG_HAS_ENTITIES) != 0u) ? RT_MASK_ENTITY : 0u);
        rtVis = rtIsOccludedOpaque(rtOrigTlas, sunDir, tMin, 320.0, sunMask) ? 0.0 : 1.0;
        if (hasFarCsm && allowExitFarCsm) {
            rtVis = applyTranslucentTlasExitFarCsm(posCamRel, sunDir, rtMaxDist, 320.0, rtVis);
        }
        if (edgeFade <= 0.001) {
            return rtVis;
        }
    }
    float farFallback = hasFarCsm
            ? sampleTranslucentFarCsmSurface(posCamRel, N, sunDir, surfDist, skyLight, fallback)
            : fallback;
    return (rXZ >= rtMaxDist) ? farFallback : mix(rtVis, farFallback, edgeFade);
}
#endif

float evalSunShadow(vec3 posCamRel, vec3 N, vec3 toCam, float skyLight, bool allowGlassTint, bool isWater, bool isIce, bool isStainedGlass, float surfDist, out vec3 colorTint) {
    colorTint = vec3(1.0);
    if (TranslucentEnvMeta4.z < 0.5) return 0.0;
    if (dot(SunColorAndElev.rgb, vec3(1.0)) <= 0.001) return 0.0;
    float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    float outdoorEyeW = smoothstep(0.45, 0.85, eyeSky);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    bool rtActive = ((rtFlags & RT_FLAG_ACTIVE) != 0u);
#else
    bool rtActive = false;
#endif
    // Under high outdoor floating islands, angled sun can still hit water with skyLight == 0;
    // sealed caves have outdoorEyeW == 0.0 and stay strictly 0.0.
    bool allowUnderIslandRtSun = (skyLight <= 0.01) && (outdoorEyeW > 0.5) && rtActive;
    if (skyLight <= 0.01 && !allowUnderIslandRtSun) return 0.0;
    float fallback = (skyLight <= 0.01) ? 0.0 : smoothstep(0.08, 0.65, skyLight);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint effRtFlags = allowGlassTint ? rtFlags : (rtFlags & ~RT_FLAG_HAS_COLORED_GLASS);
    if (SunColorAndElev.w < 0.0 || surfDist > 40.0) {
        effRtFlags &= ~RT_FLAG_HAS_ENTITIES;
    }
    // Issue #9 & multi-layer glass perf: switch MAT_WATER, MAT_STAINED_GLASS (no glass-on-glass tint),
    // and MAT_TRANSLUCENT_GEL (ice when no colored glass or surfDist > 24m) to 1-shot fixed-function
    // rtIsOccludedOpaque (avoids 8-iter cutout-alpha rayQuery on stacked glass & >64m grass light leaks).
    bool useFastOpaqueSun = isWater || isStainedGlass || (isIce && (((rtFlags & RT_FLAG_HAS_COLORED_GLASS) == 0u) || (surfDist > 24.0)));
    bool allowCutoutAlpha = !useFastOpaqueSun;
    float rtMaxDist = (VoxelOriginMod.w > 1.0) ? VoxelOriginMod.w : 256.0;
    float rtSunTMax = useFastOpaqueSun ? 320.0 : max(256.0, rtMaxDist * 1.5);
    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    vec3 rtBiasDir = (dot(N, sunDir) >= 0.0) ? N : sunDir;
    // Distance-scaled camPull + rtNormalBias matching direct_sun_rt.comp (eliminates grazing-angle self-shadow bands).
    float camPull = clamp(0.008 + surfDist * 0.00025, 0.008, 0.08);
    float rtNormalBias = clamp(0.02 + surfDist * 0.00025, 0.02, 0.08);
    vec3 rtOrigTlas = posCamRel + rtBiasDir * rtNormalBias + toCam * camPull + TranslucentTlasOffset4.xyz;
#if HYBRID_TRANSLUCENT_GLASS_ONLY && defined(HYBRID_USE_RT) && HYBRID_USE_RT
    // Single-call-site fast RT sun path for GLASS_ONLY so shaderc -O2 never duplicates
    // evalTranslucentFastRtSunWithFade + sampleTranslucentFarCsmSurface 3x (keeps VGPRs minimal).
    bool needFastRtSun = false;
    float vis = fallback;
    float borderBlend = 1.0;
    if (((effRtFlags & RT_FLAG_FULL_SUN) != 0u) || allowUnderIslandRtSun) {
        needFastRtSun = true;
    } else {
        vec4 sc = ShadowVP * vec4(posCamRel + N * 0.05, 1.0);
        vec3 ndc = sc.xyz / sc.w;
        float edgeDist = max(abs(ndc.x), abs(ndc.y));
        if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
            if ((effRtFlags & RT_FLAG_ACTIVE) != 0u) {
                needFastRtSun = true;
            } else {
                return fallback;
            }
        } else {
            vec2 texSize = vec2(max(textureSize(ShadowMap, 0), ivec2(1)));
            vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            vec2 fCoord = suv * texSize - 0.5;
            ivec2 basePx = ivec2(floor(fCoord));
            vec2 frac = fCoord - vec2(basePx);
            ivec2 maxPx = ivec2(texSize) - ivec2(1);
            float refZ = ndc.z - 0.00065;
            float m00 = texelFetch(ShadowMap, clamp(basePx, ivec2(0), maxPx), 0).r;
            float m10 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 0), ivec2(0), maxPx), 0).r;
            float m01 = texelFetch(ShadowMap, clamp(basePx + ivec2(0, 1), ivec2(0), maxPx), 0).r;
            float m11 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 1), ivec2(0), maxPx), 0).r;
            if (max(max(m00, m10), max(m01, m11)) >= 0.99999 && skyLight < 0.15) return smoothstep(0.05, 0.45, skyLight);
            vis = mix(
                mix((refZ <= m00) ? 1.0 : 0.0, (refZ <= m10) ? 1.0 : 0.0, frac.x),
                mix((refZ <= m01) ? 1.0 : 0.0, (refZ <= m11) ? 1.0 : 0.0, frac.x),
                frac.y
            );
            float zEdge = max(smoothstep(0.92, 1.0, ndc.z), 1.0 - smoothstep(0.0, 0.08, ndc.z));
            borderBlend = max(smoothstep(0.88, 1.0, edgeDist), zEdge);
            if ((effRtFlags & RT_FLAG_ACTIVE) != 0u) {
                if (borderBlend > 0.001) {
                    needFastRtSun = true;
                }
                if (!gl_HelperInvocation && borderBlend < 0.999 && vis > 0.01 && (effRtFlags & RT_FLAG_HAS_ENTITIES) != 0u
                        && SunColorAndElev.w >= 0.0 && surfDist <= 40.0
                        && rtIsEntityOccluded(rtOrigTlas, sunDir, 0.02, 96.0)) {
                    vis = 0.0;
                }
            } else {
                return mix(vis, fallback, borderBlend);
            }
        }
    }
    if (needFastRtSun) {
        float rtVis = evalTranslucentFastRtSunWithFade(
            posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, 0.02, effRtFlags, skyLight, fallback, false);
        vis = (borderBlend >= 0.999) ? rtVis : mix(vis, rtVis, borderBlend);
    }
    return vis;
#else
    if (((effRtFlags & RT_FLAG_FULL_SUN) != 0u) || allowUnderIslandRtSun) {
        if (useFastOpaqueSun) {
            return evalTranslucentFastRtSunWithFade(
                posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, isWater ? 0.05 : 0.02, effRtFlags, skyLight, fallback, !isStainedGlass);
        }
        return evalTranslucentRtSunWithFade(
            posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, rtSunTMax, effRtFlags, allowCutoutAlpha, skyLight, fallback, colorTint);
    }
#endif
#endif
#if !(HYBRID_TRANSLUCENT_GLASS_ONLY && defined(HYBRID_USE_RT) && HYBRID_USE_RT)
    vec4 sc = ShadowVP * vec4(posCamRel + N * 0.05, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if ((effRtFlags & RT_FLAG_ACTIVE) != 0u) {
            if (useFastOpaqueSun) {
                return evalTranslucentFastRtSunWithFade(
                    posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, isWater ? 0.05 : 0.02, effRtFlags, skyLight, fallback, !isStainedGlass);
            }
            return evalTranslucentRtSunWithFade(
                posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, rtSunTMax, effRtFlags, allowCutoutAlpha, skyLight, fallback, colorTint);
        }
#endif
        return fallback;
    }

    vec2 texSize = vec2(max(textureSize(ShadowMap, 0), ivec2(1)));
    vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    vec2 fCoord = suv * texSize - 0.5;
    ivec2 basePx = ivec2(floor(fCoord));
    vec2 frac = fCoord - vec2(basePx);
    ivec2 maxPx = ivec2(texSize) - ivec2(1);
    float refZ = ndc.z - 0.00065;
    float m00 = texelFetch(ShadowMap, clamp(basePx, ivec2(0), maxPx), 0).r;
    float m10 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 0), ivec2(0), maxPx), 0).r;
    float m01 = texelFetch(ShadowMap, clamp(basePx + ivec2(0, 1), ivec2(0), maxPx), 0).r;
    float m11 = texelFetch(ShadowMap, clamp(basePx + ivec2(1, 1), ivec2(0), maxPx), 0).r;
    if (max(max(m00, m10), max(m01, m11)) >= 0.99999 && skyLight < 0.15) return smoothstep(0.05, 0.45, skyLight);
    float vis = mix(
        mix((refZ <= m00) ? 1.0 : 0.0, (refZ <= m10) ? 1.0 : 0.0, frac.x),
        mix((refZ <= m01) ? 1.0 : 0.0, (refZ <= m11) ? 1.0 : 0.0, frac.x),
        frac.y
    );
    float zEdge = max(smoothstep(0.92, 1.0, ndc.z), 1.0 - smoothstep(0.0, 0.08, ndc.z));
    float borderBlend = max(smoothstep(0.88, 1.0, edgeDist), zEdge);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((effRtFlags & RT_FLAG_ACTIVE) != 0u) {
        bool hasGlassTint = false;
        float borderTarget = vis;
        if (borderBlend > 0.001) {
            if (useFastOpaqueSun) {
                borderTarget = evalTranslucentFastRtSunWithFade(
                    posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, isWater ? 0.05 : 0.02, effRtFlags, skyLight, fallback, !isStainedGlass);
            } else {
                vec3 borderTint;
                borderTarget = evalTranslucentRtSunWithFade(
                    posCamRel, N, rtOrigTlas, sunDir, surfDist, rtMaxDist, rtSunTMax, effRtFlags, allowCutoutAlpha, skyLight, fallback, borderTint);
                if (borderTarget > 0.001) {
                    colorTint = borderTint;
                    hasGlassTint = true;
                }
            }
        }
        if (!gl_HelperInvocation && borderBlend < 0.999 && vis > 0.01 && (effRtFlags & RT_FLAG_HAS_ENTITIES) != 0u
                && SunColorAndElev.w >= 0.0 && surfDist <= 40.0
                && rtIsEntityOccluded(rtOrigTlas, sunDir, 0.02, 96.0)) {
            vis = 0.0;
        }
        if (!gl_HelperInvocation && allowGlassTint && !hasGlassTint && vis > 0.01 && (effRtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) {
            colorTint = rtEvalGlassSunTint(
                VoxelAlbedoEmit, rtOrigTlas, sunDir, 0.002, 256.0,
                VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz));
        }
        if (borderBlend > 0.001) {
            vis = mix(vis, borderTarget, borderBlend);
        }
    } else
#endif
    {
        vis = mix(vis, fallback, borderBlend);
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
        if (allowGlassTint && TranslucentRenderSize4.z > 0.5 && vis > 0.01) {
            colorTint = mix(texture(ColoredShadowMap, suv).rgb, vec3(1.0), borderBlend);
        }
#endif
    }
    return vis;
#endif
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
uint getLightGridCellBase(vec3 posCamRel, out int totalLights, out uint count) {
    totalLights = int(LightGridOriginInfo.w + 0.5);
    count = 0u;
    if (totalLights <= 0) return 0u;
    ivec3 relCell = ivec3(floor((posCamRel + LightGridCamOffset.xyz) * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) return 0u;
    ivec3 originCell = ivec3(LightGridOriginInfo.xyz);
    uint cellFlat = (uint((originCell.y + relCell.y) & 31) * 64u + uint((originCell.z + relCell.z) & 63)) * 64u
            + uint((originCell.x + relCell.x) & 63);
    uint cellBase = cellFlat * 16u;
    count = min(cells[cellBase], 15u);
    return cellBase;
}

vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse, float surfDist, float maxVisDist) {
    int totalLights;
    uint count;
    uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
    if (count == 0u) return vec3(0.0);
    vec3 accum = vec3(0.0);
    float visFade = 1.0 - smoothstep(max(maxVisDist - 6.0, 0.0), maxVisDist, surfDist);
    bool allowVisRays = (visFade > 0.001);
    vec3 top0Contrib = vec3(0.0);
    vec3 top0Pos = vec3(0.0);
    vec3 top0Norm = vec3(0.0);
    uint top0Flags = 0u;
    float top0Max = 0.0;
    vec3 top1Contrib = vec3(0.0);
    vec3 top1Pos = vec3(0.0);
    vec3 top1Norm = vec3(0.0);
    uint top1Flags = 0u;
    float top1Max = 0.0;
    uint checks = min(count, 4u);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= 4u) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        uint lFlags = getEmissiveLightFlags(l);
        float lift = ((lFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? 0.02 : 0.0;
        vec3 lPosCamRel = l.posAndRadius.xyz + l.normalAndArea.xyz * lift - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float rawNdotL = dot(N, L);
        float ndotl = wrapDiffuse ? clamp((rawNdotL + 0.35) / 1.8225, 0.0, 1.0) : max(rawNdotL, 0.0);
        if (ndotl <= 0.0) continue;
        float dirW = evalPatchDirectionWeight(l.normalAndArea.xyz, lFlags, -L);
        if (dirW <= 0.001) continue;
        vec3 contrib = evalEmissivePatchRadiance(
                l.colorAndPower.rgb, l.colorAndPower.w, l.normalAndArea.w,
                dist2, radius, dirW, ndotl);
        float cMax = max(contrib.r, max(contrib.g, contrib.b));
        // F-15/Q12: cap RT/voxel visibility checks to at most 2 dominant lights within 24m (cMax >= 0.04).
        if (!allowVisRays || cMax < 0.04) {
            accum += contrib;
        } else if (cMax > top0Max) {
            if (top1Max > 0.0) accum += top1Contrib;
            top1Contrib = top0Contrib;
            top1Pos = top0Pos;
            top1Norm = top0Norm;
            top1Flags = top0Flags;
            top1Max = top0Max;
            top0Contrib = contrib;
            top0Pos = lPosCamRel;
            top0Norm = l.normalAndArea.xyz;
            top0Flags = lFlags;
            top0Max = cMax;
        } else if (cMax > top1Max) {
            if (top1Max > 0.0) accum += top1Contrib;
            top1Contrib = contrib;
            top1Pos = lPosCamRel;
            top1Norm = l.normalAndArea.xyz;
            top1Flags = lFlags;
            top1Max = cMax;
        } else {
            accum += contrib;
        }
    }
    vec3 visOrig = posCamRel + N * 0.08;
    if (top0Max > 0.0) {
        float v0 = mix(1.0, traceWaterVoxelVis(visOrig, top0Pos, top0Norm, top0Flags), visFade);
        accum += top0Contrib * v0;
    }
    if (top1Max > 0.0) {
        float v1 = mix(1.0, traceWaterVoxelVis(visOrig, top1Pos, top1Norm, top1Flags), visFade);
        accum += top1Contrib * v1;
    }
    return accum * ((count > 4u) ? (float(count) * 0.25) : 1.0);
}

vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse, float surfDist) {
    return evalLightGrid(posCamRel, N, wrapDiffuse, surfDist, 24.0);
}
#endif

#if !HYBRID_TRANSLUCENT_NO_WATER
// Fast unshadowed single-cell LightGrid diffuse lookup (0 RT rays) for water RT reflection hits.
vec3 evalLightGridUnshadowed(vec3 posCamRel, vec3 N) {
    int totalLights;
    uint count;
    uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
    if (count == 0u) return vec3(0.0);
    vec3 accum = vec3(0.0);
    uint checks = min(count, 4u);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= 4u) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        uint lFlags = getEmissiveLightFlags(l);
        float lift = ((lFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? 0.02 : 0.0;
        vec3 lPosCamRel = l.posAndRadius.xyz + l.normalAndArea.xyz * lift - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float ndotl = max(dot(N, L), 0.0);
        if (ndotl <= 0.0) continue;
        float dirW = evalPatchDirectionWeight(l.normalAndArea.xyz, lFlags, -L);
        if (dirW <= 0.001) continue;
        accum += evalEmissivePatchRadiance(
                l.colorAndPower.rgb, l.colorAndPower.w, l.normalAndArea.w,
                dist2, radius, dirW, ndotl);
    }
    return accum * ((count > 4u) ? (float(count) * 0.25) : 1.0);
}

// Unified water analytical specular (LightGrid + Dynamic Lights):
// Picks the single dominant LightGrid light (up to 6 candidates, zero cell-index popping) and
// the single dominant dynamic light, tracing AT MOST 1 hardware RT visibility ray per pixel
// (secondary light uses 0-RT-ray voxel DDA) and using a bounded (1 - ssrAlpha * 0.35) blend (#10/#22).
vec3 evalWaterLocalSpecular(vec3 posCamRel, vec3 rawN, vec3 Nw, vec3 V, float ssrAlpha, float surfDist, float roughness) {
    vec3 lgBestContrib = vec3(0.0);
    vec3 lgBestPos = vec3(0.0);
    vec3 lgBestNorm = vec3(0.0);
    uint lgBestFlags = 0u;
    float lgBestLum = 0.0;
    float lgDistFade = 1.0 - smoothstep(30.0, 40.0, surfDist);
    if (lgDistFade > 0.001) {
        int totalLights;
        uint count;
        uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
        uint checks = min(count, 6u);
        for (uint i = 0u; i < checks; ++i) {
            uint lightIdx = cells[cellBase + 1u + ((count <= 6u) ? i : ((i * 5u) % count))];
            if (int(lightIdx) >= totalLights) continue;
            EmissiveLight l = lights[lightIdx];
            uint lFlags = getEmissiveLightFlags(l);
            float lift = ((lFlags & EMISSIVE_FLAG_PLANAR_ONE_SIDED) != 0u) ? 0.02 : 0.0;
            vec3 lPosCamRel = l.posAndRadius.xyz + l.normalAndArea.xyz * lift - LightGridCamOffset.xyz;
            vec3 toL = lPosCamRel - posCamRel;
            float dist2 = dot(toL, toL);
            float radius = l.posAndRadius.w;
            if (dist2 > radius * radius) continue;
            float dist = sqrt(max(dist2, 0.25));
            vec3 L = toL / dist;
            if (dot(Nw, L) <= 0.0) continue;
            float dirW = evalPatchDirectionWeight(l.normalAndArea.xyz, lFlags, -L);
            if (dirW <= 0.001) continue;
            float ggx = evalWaterSunGGX(Nw, V, L, roughness);
            if (ggx <= 0.001) continue;
            vec3 E_inc = evalEmissivePatchRadiance(
                    l.colorAndPower.rgb, l.colorAndPower.w, l.normalAndArea.w,
                    dist2, radius, dirW, 1.0) * 3.14159265;
            vec3 rawContrib = E_inc * min(ggx, 8.0) * lgDistFade;
            float candLum = max(rawContrib.r, max(rawContrib.g, rawContrib.b));
            if (candLum > lgBestLum) {
                lgBestLum = candLum;
                lgBestContrib = rawContrib;
                lgBestPos = lPosCamRel;
                lgBestNorm = l.normalAndArea.xyz;
                lgBestFlags = lFlags;
            }
        }
    }

    vec3 dynBestContrib = vec3(0.0);
    vec3 dynBestPos = vec3(0.0);
    uint dynBestFlags = 0u;
    float dynBestLum = 0.0;
    if (getTranslucentHasDynLights()) {
        uint cnt = min(dynLights.meta.x, 8u);
        for (uint i = 0u; i < cnt; ++i) {
            DynamicLight dl = dynLights.lights[i];
            vec3 toL = dl.posCamRelAndRadius.xyz - posCamRel;
            float dist2 = dot(toL, toL);
            float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
            if (atten <= 0.0) continue;
            vec3 L = toL * inversesqrt(max(dist2, 1e-6));
            if (dot(Nw, L) <= 0.0) continue;
            vec3 cand = dl.colorAndPower.rgb * (dl.colorAndPower.w * 3.14159265 * atten)
                    * evalGgxDirectSpecular(Nw, V, L, roughness, vec3(WATER_F0));
            float candLum = max(dot(cand, vec3(0.2126, 0.7152, 0.0722)), max(cand.r, max(cand.g, cand.b)) * 0.25);
            if (candLum > dynBestLum) {
                dynBestLum = candLum;
                dynBestContrib = cand;
                dynBestPos = dl.posCamRelAndRadius.xyz;
                dynBestFlags = uint(dl.fogAndFlags.w + 0.5);
            }
        }
    }

    vec3 visOrig = posCamRel + rawN * 0.08;
    vec3 totalSpec = vec3(0.0);
    if (lgBestLum >= dynBestLum) {
        if (lgBestLum >= 0.020) {
            float lgVis = traceWaterVoxelVis(visOrig, lgBestPos, lgBestNorm, lgBestFlags);
            totalSpec += lgBestContrib * lgVis;
        }
        if (dynBestLum >= 0.020) {
            float dynVis = (surfDist < 18.0)
                    ? traceWaterVoxelVisDdaOnly(visOrig, dynBestPos, vec3(0.0), EMISSIVE_FLAG_OMNI_SMALL)
                    : 1.0;
            totalSpec += dynBestContrib * dynVis;
        }
    } else {
        if (dynBestLum >= 0.020) {
            float dynVis = traceTranslucentDynLightVis(posCamRel, rawN, dynBestPos, dynBestFlags);
            totalSpec += dynBestContrib * dynVis;
        }
        if (lgBestLum >= 0.020) {
            float lgVis = (surfDist < 18.0)
                    ? traceWaterVoxelVisDdaOnly(visOrig, lgBestPos, lgBestNorm, lgBestFlags)
                    : 1.0;
            totalSpec += lgBestContrib * lgVis;
        }
    }
    return totalSpec * (1.0 - ssrAlpha * 0.35);
}

// Return zero outside the 128^3 IRC volume instead of clamping to the boundary (>64m leak fix).
// In RT+SHaRC mode, queries world-locked 6-face SHaRC directly (zero InIrc read).
vec3 sampleIrcAir(vec3 posCamRel, vec3 N) {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) == (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) {
        vec3 sharcRad;
        float sharcConf;
        if (sharcQuery(
                ivec3(round(TranslucentTlasAnchor4.xyz)),
                posCamRel + TranslucentTlasOffset4.xyz,
                N,
                length(posCamRel),
                uint(round(TranslucentTlasAnchor4.w)) & SHARC_FRAME_MASK,
                sharcRad, sharcConf)) {
            return sharcRad;
        }
        return vec3(0.0);
    }
#endif
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) return vec3(0.0);
    vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}
#endif

vec3 evalOpenSkyIrcFallback(float skyLight, int dimMode, vec3 envFogLin) {
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * 0.30;
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.25;
    }
    float sg = evalSkyGate(skyLight);
    if (sg <= 0.001) return vec3(0.0);
    // Live SkyCloudEnvLUT hemisphere average matching irc_update.comp across day/dusk/night
    // (strictly 0.0 in sealed caves because sg == 0.0 when skyLight <= 0.14).
    vec3 skyZenith = sampleSkyCloudEnv(vec3(0.0, 1.0, 0.0));
    vec3 skyMidE = sampleSkyCloudEnv(vec3(0.835, 0.550, 0.0));
    vec3 skyMidW = sampleSkyCloudEnv(vec3(-0.835, 0.550, 0.0));
    vec3 skyHemiAvg = skyZenith * 0.40 + (skyMidE + skyMidW) * 0.30;
    return skyHemiAvg * (0.5 * sg);
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
// Air-only IRC / SHaRC lookup for non-water translucents (ice/glass/slime/honey):
// smoothly blends low-weight solid-neighbor-contaminated IRC texels into live open-sky fallback
// strictly when skyLight > 0.65 (eliminates frozen-ocean IRC seams); when dimMode == 0 && skyLight <= 0.65,
// stays strictly cave-safe to preserve 0% cave_leak.
vec3 sampleIrcAirSmooth(vec3 posCamRel, vec3 N, float skyLight, float surfDist, int dimMode, vec3 envFogLin, bool isGlass) {
    // Glass diffuse weight is only 2.5% * (1 - fresnel) (< 1/255 sRGB): NEVER run 2x 4-way
    // random SSBO SHaRC probes or 3D InIrc lookups on glass; use cave-safe sky hemi + 0 floor (0% cave_leak).
    if (isGlass) {
        return evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) == (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) {
        // Smoothly blend SHaRC into open-sky fallback over 6..14m (no binary 8m cutoff on ice).
        float openSkyDistFade = (dimMode == 0 && skyLight >= 0.90) ? smoothstep(6.0, 14.0, surfDist) : 0.0;
        if (openSkyDistFade >= 0.999) {
            return evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
        }
        vec3 sharcRad;
        float sharcConf;
        bool hitSharc = sharcQuery(
                ivec3(round(TranslucentTlasAnchor4.xyz)),
                posCamRel + TranslucentTlasOffset4.xyz,
                N,
                surfDist,
                uint(round(TranslucentTlasAnchor4.w)) & SHARC_FRAME_MASK,
                sharcRad, sharcConf);
        if (dimMode == 0 && skyLight <= 0.65) {
            return hitSharc ? sharcRad : vec3(0.0);
        }
        vec3 fallback = evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
        vec3 blended = hitSharc ? mix(fallback, sharcRad, smoothstep(0.0, 4.0, sharcConf)) : fallback;
        return (openSkyDistFade > 0.001) ? mix(blended, fallback, openSkyDistFade) : blended;
    }
#endif
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (all(greaterThanEqual(winPos, vec3(0.0))) && all(lessThan(winPos, vec3(128.0)))) {
        vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
        if (dimMode == 0 && skyLight <= 0.65) {
            return (val.a > 0.005) ? (val.rgb / val.a) : vec3(0.0);
        }
        if (val.a >= 0.55) {
            return val.rgb / val.a;
        }
        float w = smoothstep(0.05, 0.55, val.a);
        vec3 fallback = evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
        return mix(fallback, val.rgb / max(val.a, 0.005), w);
    }
    return evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
}
#endif

vec4 sampleFroxelFog(vec2 uv, float dist, int froxelZ, float sliceBiasWeight) {
    float invZ = 1.0 / float(max(froxelZ, 1));
    float minW = 0.5 * invZ;
    float maxW = 1.0 - minW;
    float rawW = sqrt(clamp((dist - 0.5) / (320.0 - 0.5), 0.0, 1.0));
    float fogW = clamp(max(rawW - (0.5 * sliceBiasWeight) * invZ, minW), minW, maxW);
    vec4 fog = texture(FroxelAccum, vec3(uv, fogW));
    float nearFade = smoothstep(0.0, minW, rawW);
    return mix(vec4(0.0, 0.0, 0.0, 1.0), fog, nearFade);
}

vec4 sampleFroxelFog(vec2 uv, float dist, int froxelZ) {
    return sampleFroxelFog(uv, dist, froxelZ, 1.0);
}

vec3 evalFroxelTransRgb(float scalarTrans, int dimMode, int fogMode, bool isUnderwater) {
    float t = clamp(scalarTrans, 0.0, 1.0);
    if (dimMode == 0 && fogMode == 0 && !isUnderwater && t < 0.995) {
        return pow(vec3(max(t, 1e-5)), evalFroxelSpectralExtRatios(TranslucentRainRipple4.x));
    }
    return vec3(t);
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
// Depth-aware 2x2 upsample of BlockFogHalf.
// When allowBeyondRef == false (front block fog on translucent surfaces), applies the Wave 1
// behind-wall guard (s.a <= refDist + 0.75 for scaledSum, never scaling up taps that marched
// past the translucent surface into an interior lava pocket).
vec3 sampleBlockFogHalfDepthAware(vec2 uv, float surfDist, bool allowBeyondRef) {
    vec2 halfSize = vec2(max(textureSize(BlockFogHalf, 0), ivec2(1)));
    vec2 hp = uv * halfSize - 0.5;
    ivec2 base = ivec2(floor(hp));
    f16vec2 f = f16vec2(hp - vec2(base));
    ivec2 maxTap = ivec2(halfSize) - ivec2(1);
    float refDist = min(surfDist, 32.0);
    f16vec3 weightedSum = f16vec3(0.0hf);
    float16_t wSum = 0.0hf;
    if (allowBeyondRef) {
        for (int dy = 0; dy < 2; ++dy) {
            float16_t fy = (dy == 0) ? (1.0hf - f.y) : f.y;
            for (int dx = 0; dx < 2; ++dx) {
                vec4 s = texelFetch(BlockFogHalf, clamp(base + ivec2(dx, dy), ivec2(0), maxTap), 0);
                float16_t bl = ((dx == 0) ? (1.0hf - f.x) : f.x) * fy;
                float16_t dw = (s.a + 0.35 >= refDist) ? 1.0hf : float16_t(exp(-(refDist - s.a) * 1.6));
                float16_t w = bl * dw;
                weightedSum += f16vec3(s.rgb) * w;
                wSum += w;
            }
        }
        return (wSum > 1e-4hf) ? sanitizeRgb(vec3(weightedSum / wSum), HDR_CLAMP_MAX) : vec3(0.0);
    }
    f16vec3 scaledSum = f16vec3(0.0hf);
    float16_t scaledWeight = 0.0hf;
    for (int dy = 0; dy < 2; ++dy) {
        float16_t fy = (dy == 0) ? (1.0hf - f.y) : f.y;
        for (int dx = 0; dx < 2; ++dx) {
            vec4 s = texelFetch(BlockFogHalf, clamp(base + ivec2(dx, dy), ivec2(0), maxTap), 0);
            f16vec3 sRgb = f16vec3(s.rgb);
            float16_t bl = ((dx == 0) ? (1.0hf - f.x) : f.x) * fy;
            float depthDiff = abs(s.a - refDist);
            float16_t dw = float16_t((s.a <= refDist + 0.55)
                    ? exp(-depthDiff * 1.15)
                    : exp(-depthDiff * 2.2));
            float16_t w = bl * dw;
            weightedSum += sRgb * w;
            wSum += w;
            if (s.a <= refDist + 0.75) {
                float16_t ratio = float16_t(clamp(refDist / max(s.a, 0.20), 0.0, 1.0));
                scaledSum += (sRgb * ratio) * bl;
                scaledWeight += bl;
            }
        }
    }
    f16vec3 scaled = (scaledWeight > 1e-4hf) ? (scaledSum / scaledWeight) : f16vec3(0.0hf);
    float16_t matchConf = float16_t(smoothstep(0.05, 0.35, float(wSum)));
    f16vec3 matched = (wSum > 1e-4hf) ? (weightedSum / wSum) : f16vec3(0.0hf);
    return sanitizeRgb(vec3(mix(scaled, matched, matchConf)), HDR_CLAMP_MAX);
}

// Fast half-res lookup replacing 16-32 tap full-res 3D BlockFogVolume march per translucent pixel.
vec3 sampleFrontBlockFog(vec2 uv, float surfDist, int dimMode, int fogMode, bool isUnderwater) {
    if (TranslucentBlockFog4.w <= 0.001
            || (!isUnderwater && LightGridOriginInfo.w <= 0.5 && !getTranslucentHasDynLights())
            || fogMode >= 2 || (isUnderwater && dimMode != 0) || surfDist <= 0.05) {
        return vec3(0.0);
    }
    return sampleBlockFogHalfDepthAware(uv, surfDist, false);
}
#endif

// 1-tap depth-guarded BlockFogHalf lookup for MAT_STAINED_GLASS (eliminates 4x exp() bilateral on stacked glass
// while preserving the exact behind-wall guard s.a <= refDist + 0.75).
vec3 sampleFrontBlockFogFast(vec2 uv, float surfDist, int dimMode, int fogMode, bool isUnderwater) {
    if (TranslucentBlockFog4.w <= 0.001
            || (!isUnderwater && LightGridOriginInfo.w <= 0.5 && !getTranslucentHasDynLights())
            || fogMode >= 2 || (isUnderwater && dimMode != 0) || surfDist <= 0.05) {
        return vec3(0.0);
    }
    ivec2 halfSize = max(textureSize(BlockFogHalf, 0), ivec2(1));
    ivec2 tap = clamp(ivec2(uv * vec2(halfSize)), ivec2(0), halfSize - ivec2(1));
    vec4 s = texelFetch(BlockFogHalf, tap, 0);
    float refDist = min(surfDist, 32.0);
    if (s.a > refDist + 0.75) {
        return vec3(0.0);
    }
    float ratio = clamp(refDist / max(s.a, 0.20), 0.0, 1.0);
    return sanitizeRgb(s.rgb * ratio, HDR_CLAMP_MAX);
}

vec3 sampleSkyCloudEnv(vec3 dir) {
    return sanitizeRgb(textureLod(SkyCloudEnvLUT, atmoOctEncodeHemi(dir), 0.0).rgb, HDR_CLAMP_MAX);
}

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
vec3 sampleTranslucentSkyView(vec3 dir) {
    vec2 sXZ = TranslucentRainRipple4.zw;
    vec3 visSun = (dot(sXZ, sXZ) > 1e-6) ? vec3(sXZ.x, 0.0, sXZ.y) : vec3(0.0, 0.0, 1.0);
    vec2 uvSky = atmoSkyViewUvFromDir(dir, visSun, ATMO_BOTTOM_RADIUS_KM + 0.2);
    return sanitizeRgb(textureLod(SkyViewLUT, uvSky, 0.0).rgb, 64.0);
}
#endif

#if !HYBRID_TRANSLUCENT_NO_WATER
// Overworld sky sourced directly from SkyCloudEnvLUT (includes 6-step macro clouds from atmo_env_oct.comp);
// cloud transmittance comes from the Beer Shadow Map (reusing cached bsmTrans when precomputedBsm >= 0.0).
vec3 evalWaterSkyAndCloudsFromEnv(
    vec3 R, vec3 sunDir, float rawElev,
    int dimMode, vec3 envFogLin, vec3 worldPos, float timeSec, float skyGate,
    bool brightSnell, float precomputedBsm, out float cloudTrans
) {
    cloudTrans = 1.0;
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.85;
    }
    if (skyGate <= 0.001) {
        return vec3(0.0);
    }
    vec3 sky = sampleSkyCloudEnv(R);
    if (precomputedBsm >= 0.0) {
        cloudTrans = precomputedBsm;
    } else if (CloudShadowBounds.w > 0.5) {
        float bsmAltGate = 1.0 - smoothstep(190.0, 305.0, worldPos.y);
        if (bsmAltGate > 0.001) {
            cloudTrans = mix(1.0, sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds), bsmAltGate);
        }
    }
    return sky * skyGate;
}
#endif

// Sentinel-safe cloud sampler mirroring volumetric_composite.comp:sampleCloudResolvedSafe.
// Prevents bilinear filtering from blending -1.0 terrain-occluded sentinels into valid cloud texels.
vec4 sampleCloudResolvedTranslucent(vec2 cloudUv, out float outHitKm) {
    outHitKm = 0.0;
    ivec2 cSize = max(textureSize(CloudResolved, 0), ivec2(1));
    vec4 a4 = textureGather(CloudResolved, cloudUv, 3);
    float minA = min(min(a4.x, a4.y), min(a4.z, a4.w));
    if (!any(isnan(a4)) && !any(isinf(a4)) && minA >= 0.0) {
        vec4 s = textureLod(CloudResolved, cloudUv, 0.0);
        float safeA = clamp(s.a, 0.0, 1.0);
        ivec2 px = clamp(ivec2(floor(cloudUv * vec2(cSize))), ivec2(0), cSize - 1);
        float hitKm = texelFetch(CloudMeta, px, 0).r;
        outHitKm = (!isnan(hitKm) && !isinf(hitKm) && hitKm > 0.0 && safeA < 0.995) ? hitKm : 0.0;
        return vec4(sanitizeRgb(s.rgb, 32.0), safeA);
    }

    vec2 f = cloudUv * vec2(cSize) - 0.5;
    ivec2 base = ivec2(floor(f));
    f16vec2 frac = f16vec2(clamp(f - vec2(base), vec2(0.0), vec2(1.0)));
    float16_t wts[4] = float16_t[4](
        (1.0hf - frac.x) * (1.0hf - frac.y),
        frac.x * (1.0hf - frac.y),
        (1.0hf - frac.x) * frac.y,
        frac.x * frac.y
    );
    ivec2 offs[4] = ivec2[4](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1));
    f16vec4 sum = f16vec4(0.0hf);
    float hitSum = 0.0;
    float hitWSum = 0.0;
    float16_t wSum = 0.0hf;
    for (int i = 0; i < 4; ++i) {
        ivec2 p = clamp(base + offs[i], ivec2(0), cSize - 1);
        vec4 s = texelFetch(CloudResolved, p, 0);
        if (!any(isnan(s)) && !any(isinf(s)) && s.a >= 0.0) {
            float16_t wi = wts[i];
            float16_t safeA = float16_t(clamp(s.a, 0.0, 1.0));
            sum += f16vec4(f16vec3(sanitizeRgb(s.rgb, 32.0)), safeA) * wi;
            float hk = texelFetch(CloudMeta, p, 0).r;
            if (!isnan(hk) && !isinf(hk) && hk > 0.0 && safeA < 0.995hf) {
                hitSum += hk * float(wi);
                hitWSum += float(wi);
            }
            wSum += wi;
        }
    }
    if (wSum > 1e-4hf) {
        outHitKm = (hitWSum > 1e-4) ? (hitSum / hitWSum) : 0.0;
        return vec4(sum / wSum);
    }
    return vec4(0.0, 0.0, 0.0, -1.0);
}

vec3 evalOverworldBorderFogColor(vec2 uv, vec3 rayDir, float farFade, float fgCloudBlend, out float outBgCloudHitKm, out float outBgCloudTrans) {
    outBgCloudHitKm = 0.0;
    outBgCloudTrans = 1.0;
    vec2 sXZ = TranslucentRainRipple4.zw;
    vec3 visSunXZ = (dot(sXZ, sXZ) > 1e-6) ? vec3(sXZ.x, 0.0, sXZ.y) : vec3(0.0, 0.0, 1.0);
    float camAltKm = clamp(
        0.20 + (TranslucentCamTime4.y - 62.0) * 0.001 + max(TranslucentCamTime4.y - 175.0, 0.0) * 0.0115,
        0.05,
        99.9
    );
    float camR = ATMO_BOTTOM_RADIUS_KM + camAltKm;
    bool cloudsOn = (TranslucentCloudMeta4.x > 0.5);
    if (cloudsOn && fgCloudBlend < 0.001 && rayDir.y > 0.0) {
        vec2 cloudUv = clamp(uv + TranslucentCloudMeta4.zw, vec2(0.0), vec2(1.0));
        float bgHitKm = 0.0;
        vec4 bgCloud = sampleCloudResolvedTranslucent(cloudUv, bgHitKm);
        if (bgCloud.a >= 0.0) {
            float bgA = clamp(bgCloud.a, 0.0, 1.0);
            vec3 borderSky = sanitizeRgb(
                textureLod(SkyViewLUT, atmoSkyViewUvFromDir(rayDir, visSunXZ, camR), 0.0).rgb,
                64.0
            );
            outBgCloudHitKm = bgHitKm;
            outBgCloudTrans = bgA;
            return borderSky * bgA + bgCloud.rgb;
        }
    }
    return evalOverworldBorderFogColorWithClouds(
        rayDir,
        visSunXZ,
        camR,
        SunColorAndElev.w,
        TranslucentRainRipple4.x,
        farFade,
        cloudsOn,
        TranslucentCloudMeta4.y,
        fgCloudBlend,
        SkyViewLUT,
        SkyCloudEnvLUT
    );
}

float evalTranslucentOverworldBorderGate(
    vec3 rayDir, float dist, float surfSky, float eyeSky, float aboveCloudBorderGate
) {
    float surfWorldY = TranslucentCamTime4.y + camRelPos.y;
    float openCamW = evalTranslucentOpenCamW(eyeSky);
    float surfTerm = smoothstep(0.15, 0.65, surfSky);
    float eyeTerm = smoothstep(0.20, 0.70, eyeSky);
    float sharedSky = (surfTerm * surfTerm) * (eyeTerm * eyeTerm);
    float outdoorEyeGate = smoothstep(0.35, 0.75, eyeSky);
    float openOverhangFloor = smoothstep(54.0, 60.0, surfWorldY) * smoothstep(0.05, 0.25, surfSky);
    float caveOutBorder = smoothstep(0.20, 0.55, surfSky);
    float borderPathBase = max(max(sharedSky, outdoorEyeGate), aboveCloudBorderGate);
    if (borderPathBase > caveOutBorder + 0.001 && openCamW < 0.999) {
        borderPathBase *= max(evalTranslucentVoxelPathSkyOpen(rayDir, dist), openOverhangFloor);
    }
    float skyBorderGate = max(borderPathBase, caveOutBorder);
    if (dist > 64.0 && skyBorderGate < 0.999) {
        skyBorderGate = max(skyBorderGate, evalTranslucentPathExitsToOpenSky(rayDir, dist, surfSky, surfWorldY) * smoothstep(64.0, 80.0, dist));
    }
    return skyBorderGate;
}

void evalAerialPerspectiveTranslucent(
    vec2 uv, float dist, int dimMode, int fogMode, bool isUnderwater,
    out vec3 apScatter, out vec3 apTrans
) {
    apScatter = vec3(0.0);
    apTrans = vec3(1.0);
    if (dimMode != 0 || fogMode != 0 || isUnderwater) {
        return;
    }
    float apDistOnset = smoothstep(28.0, 88.0, dist);
    if (apDistOnset <= 0.001) {
        return;
    }
    float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    float surfSky = clamp(skyLightNorm, 0.0, 1.0);
    float surfWorldY = TranslucentCamTime4.y + camRelPos.y;
    float openCamW = evalTranslucentOpenCamW(eyeSky);
    float surfTerm = smoothstep(0.15, 0.65, surfSky);
    float eyeTerm = smoothstep(0.20, 0.70, eyeSky);
    float sharedSky = (surfTerm * surfTerm) * (eyeTerm * eyeTerm);
    float outdoorAirGate = smoothstep(0.35, 0.75, eyeSky);
    float openOverhangFloor = smoothstep(54.0, 60.0, surfWorldY) * smoothstep(0.05, 0.25, surfSky);
    float caveOutView = smoothstep(0.20, 0.55, surfSky) * smoothstep(64.0, 128.0, dist);
    float apPathBase = max(sharedSky, outdoorAirGate);
    vec3 rayDir = camRelPos / max(dist, 1e-4);
    if (apPathBase > caveOutView + 0.001 && openCamW < 0.999) {
        apPathBase *= max(evalTranslucentVoxelPathSkyOpen(rayDir, dist), openOverhangFloor);
    }
    float apPreOnset = max(apPathBase, caveOutView);
    if (dist > 64.0 && apPreOnset < 0.999) {
        apPreOnset = max(apPreOnset, evalTranslucentPathExitsToOpenSky(rayDir, dist, surfSky, surfWorldY) * smoothstep(64.0, 128.0, dist));
    }
    float apGate = apPreOnset * apDistOnset;
    if (apGate <= 0.001) {
        return;
    }
    float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
    float apMaxDistM = max(round(renderDistBlocks * 1.42), 96.0);
    vec3 rawScatter;
    vec3 rawTrans;
    atmoSampleAerialPerspective(AerialPerspectiveLUT, uv, dist, apMaxDistM, rawScatter, rawTrans);
    float distSunlitAir = smoothstep(96.0, 192.0, dist);
    float apScatterMod = mix(0.35 + 0.65 * surfTerm, 1.0, distSunlitAir);
    apScatter = rawScatter * (apGate * apScatterMod);
    apTrans = mix(vec3(1.0), rawTrans, apGate);
}

float evalDistanceHorizonFade(vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, bool isUnderwater, float uwDist, float precomputedOwFarFade, float fgCloudBlend, out vec3 haze) {
    if (fogMode == 2) { haze = max(envFogLin * 1.4, vec3(0.45, 0.09, 0.015)); return exp(-max(dist - 1.5, 0.0) * 0.45); }
    if (fogMode == 3) { haze = mix(vec3(0.42, 0.54, 0.68), envFogLin * 1.25, 0.5); return exp(-max(dist - 2.0, 0.0) * 0.30); }
    if (fogMode == 4) { haze = vec3(0.002, 0.002, 0.003); return exp(-max(dist - 2.5, 0.0) * 0.42); }
    if (fogMode == 5) { haze = vec3(0.004, 0.005, 0.008); return exp(-max(dist - 6.0, 0.0) * 0.16); }
    if (isUnderwater) {
        float absDist = (dimMode == 0) ? uwDist : dist;
        float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
        float fogEnd = max(renderDistBlocks - min(36.0, renderDistBlocks * 0.25), 32.0);
        float uwFogEnd = min(fogEnd, 88.0);
        float uwFade = exp(-max(absDist - 18.0, 0.0) * 0.038)
                * (1.0 - smoothstep(uwFogEnd * 0.45, uwFogEnd, length(camRelPos.xz)));
        if (uwFade >= 0.999) {
            haze = vec3(0.0);
            return 1.0;
        }
        float maxFroxelW = 1.0 - 0.5 / float(max(froxelZ, 1));
        vec4 skyFog = texture(FroxelAccum, vec3(uv, maxFroxelW));
#if HYBRID_TRANSLUCENT_GLASS_ONLY
        vec3 uwBlockFog = vec3(0.0);
#else
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, absDist, true) : vec3(0.0);
#endif
        haze = (dimMode == 0)
                ? (skyFog.rgb + uwBlockFog)
                : ((getDimBackdrop(dimMode, envFogLin) * 0.6) * skyFog.a + skyFog.rgb);
        return uwFade;
    }
    float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
    if (dimMode == 1 || dimMode == 2) {
        float fogEnd = max(renderDistBlocks - 20.0, 32.0);
        float cylDist = max(length(camRelPos.xz), abs(camRelPos.y));
        float fogStart = (dimMode == 1) ? (fogEnd * 0.40) : (fogEnd * 0.55);
        if (cylDist <= fogStart) { haze = vec3(0.0); return 1.0; }
        float t = clamp((cylDist - fogStart) / max(fogEnd - fogStart, 1.0), 0.0, 1.0);
        float s = t * t * (3.0 - 2.0 * t);
        float farFade = (1.0 - s) * (1.0 - s * 0.35);
        vec4 skyFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(max(froxelZ, 1))));
        haze = getDimBackdrop(dimMode, envFogLin) * skyFog.a + skyFog.rgb;
        return farFade;
    }
    // Overworld single-count border fog matching volumetric_composite.comp (NO AP on top of borderFogColor).
    // All Overworld non-underwater callers precompute cachedOwFarFade >= 0.0 in main().
    float farFade = (precomputedOwFarFade >= 0.0) ? precomputedOwFarFade : 1.0;
    if (farFade >= 0.9999) { haze = vec3(0.0); return 1.0; }
    vec3 rayDir = camRelPos / max(dist, 1e-4);
    float bgHitKm = 0.0;
    float bgTrans = 1.0;
    vec3 borderFogColor = evalOverworldBorderFogColor(uv, rayDir, farFade, fgCloudBlend, bgHitKm, bgTrans);
    float skyFogDist = min(320.0, renderDistBlocks);
    if (bgHitKm > 0.0) {
        skyFogDist = mix(skyFogDist, min(skyFogDist, bgHitKm * 1000.0), 1.0 - bgTrans);
    }
    vec4 skyFog = sampleFroxelFog(uv, skyFogDist, froxelZ, 0.0);
    vec3 skyFogTrans = evalFroxelTransRgb(skyFog.a, dimMode, fogMode, false);
    haze = borderFogColor * skyFogTrans + skyFog.rgb;
    return farFade;
}

vec3 applyDistanceHorizonFade(vec3 col, vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, bool isUnderwater, float uwDist, float fgCloudBlend) {
    vec3 apScatter;
    vec3 apTrans;
    evalAerialPerspectiveTranslucent(uv, dist, dimMode, fogMode, isUnderwater, apScatter, apTrans);
    col = col * apTrans + apScatter;
    vec3 haze = vec3(0.0);
    float farFade = evalDistanceHorizonFade(uv, dist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, -1.0, fgCloudBlend, haze);
    return mix(haze, col, farFade);
}

// Footprint-aware atlas sampling for non-water translucents: crisp pixel-art close up,
// smoothly transitioning to linear/anisotropic mipmaps as footprint approaches 1 texel.
vec4 sampleTranslucentAtlasAA(vec2 uv, vec2 du, vec2 dv, float eyeDepth) {
    // textureGrad bypasses VkSamplerCreateInfo.mipLodBias; unpack exp2(mipBias) from TranslucentEnvMeta4.x bits 9..16.
    int gradByte = (int(round(TranslucentEnvMeta4.x)) >> 9) & 255;
    float gradScale = (gradByte > 0) ? (float(gradByte) * (1.0 / 255.0)) : 1.0;
    vec2 duScaled = du * gradScale;
    vec2 dvScaled = dv * gradScale;
    // Beyond 40m, snapWeight is identically 0.0: skip textureSize/log2/smoothstep ALU immediately.
    if (eyeDepth >= 40.0) {
        return textureGrad(Sampler0, uv, duScaled, dvScaled);
    }
    vec2 atlasSize = vec2(max(textureSize(Sampler0, 0), ivec2(1)));
    vec2 texelSize = 1.0 / atlasSize;
    vec2 duTex = duScaled * atlasSize;
    vec2 dvTex = dvScaled * atlasSize;
    float maxDerivSq = max(dot(duTex, duTex), dot(dvTex, dvTex));
    float lod = max(0.0, 0.5 * log2(max(maxDerivSq, 1e-12)));
    float snapWeight = (1.0 - smoothstep(0.15, 0.85, lod)) * (1.0 - smoothstep(28.0, 40.0, eyeDepth));
    if (snapWeight <= 0.001) {
        return textureGrad(Sampler0, uv, duScaled, dvScaled);
    }
    vec2 uvTexelCoords = uv * atlasSize;
    vec2 texelCenter = round(uvTexelCoords) - 0.5;
    vec2 texelOffset = uvTexelCoords - texelCenter;
    vec2 invFootprint = inversesqrt(max(duScaled * duScaled + dvScaled * dvScaled, vec2(1e-12)));
    texelOffset = clamp((texelOffset - 0.5) * texelSize * invFootprint + 0.5, 0.0, 1.0);
    vec2 snappedUV = (texelCenter + texelOffset) * texelSize;
    vec2 finalUV = mix(uv, snappedUV, snapWeight);
    return textureGrad(Sampler0, finalUV, duScaled, dvScaled);
}

void main() {
    // Compute quad derivatives unconditionally before any discard or material branch.
    vec2 atlasDu = dFdx(texCoord0);
    vec2 atlasDv = dFdy(texCoord0);

    uint matId = materialAttr & 0xFu;
#if HYBRID_TRANSLUCENT_GLASS_ONLY
    if (matId != MAT_STAINED_GLASS) discard;
#elif HYBRID_TRANSLUCENT_NO_WATER
    if (matId == MAT_WATER) discard;
#endif
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    bool isClosedGel = (matId == MAT_TRANSLUCENT_GEL || matId == MAT_SLIME || matId == MAT_HONEY);
#endif
    bool isUnderwater = (TranslucentSunDir4.w > 0.5);

    // Hoist back-face / underside-water discards BEFORE any texture fetches or MVP reconstruction.
    // SPEC-14: use exact view-bobbed camera eye position from InvCurrMVP.
    vec3 eyeCamRel = extractEyeCamRel(InvCurrMVP);
    vec3 toEye = eyeCamRel - camRelPos;
    float surfDist = length(toEye);
    float rawNLen = length(worldNormal);
    vec3 rawN = (rawNLen > 1e-6) ? (worldNormal / rawNLen) : vec3(0.0, 1.0, 0.0);
    vec3 V = (surfDist > 1e-6) ? (toEye / surfDist) : vec3(0.0, 0.0, 1.0);
#if !HYBRID_TRANSLUCENT_NO_WATER
    if (matId == MAT_WATER && (dot(rawN, V) < 0.0 || (!isUnderwater && ((materialAttr & 0x20u) != 0u)))) discard;
#endif
#if HYBRID_TRANSLUCENT_GLASS_ONLY
    if (dot(rawN, V) < 0.0) discard;
#else
    if ((isClosedGel || matId == MAT_STAINED_GLASS) && dot(rawN, V) < 0.0) discard;
#endif

    vec4 tex = vec4(1.0);
#if !HYBRID_TRANSLUCENT_NO_WATER
    if (matId != MAT_WATER)
#endif
    {
        tex = sampleTranslucentAtlasAA(texCoord0, atlasDu, atlasDv, surfDist) * vertexColor;
        if (tex.a < 0.01) discard;
    }

    vec2 uv = clamp(gl_FragCoord.xy / max(TranslucentRenderSize4.xy, vec2(1.0)), vec2(0.001), vec2(0.999));

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    bool isInnerCore = ((materialAttr & 0x10u) != 0u);
#endif
    float eyeSkyLight = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    vec3 N = (dot(rawN, V) < 0.0) ? -rawN : rawN;

    float skyLight = clamp(skyLightNorm, 0.0, 1.0);
    float sunDirLen = length(TranslucentSunDir4.xyz);
    vec3 sunDir = (sunDirLen > 1e-6) ? (TranslucentSunDir4.xyz / sunDirLen) : vec3(0.0, 1.0, 0.0);
#if !HYBRID_TRANSLUCENT_NO_WATER
    vec2 visSunXZ = TranslucentRainRipple4.zw;
    float visSunY = clamp(SunColorAndElev.w, -1.0, 1.0);
    float visXZLen = length(visSunXZ);
    float visHoriz = sqrt(max(1.0 - visSunY * visSunY, 0.0));
    vec3 visualSunDir = (visXZLen > 1e-5)
            ? normalize(vec3(visSunXZ.x * (visHoriz / visXZLen), visSunY, visSunXZ.y * (visHoriz / visXZLen)))
            : sunDir;
    float timeSec = TranslucentCamTime4.w;
#endif
    vec3 worldPos = TranslucentCamTime4.xyz + camRelPos;
    vec3 envFogLin = getEnvFogLinear();
    int dimMode = getTranslucentDimMode();
    int fogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
    int froxelZ = max(textureSize(FroxelAccum, 0).z, 1);

    float waterSurfaceY = VoxelCamOffset.w;
    float uwDist = surfDist;
    if (isUnderwater && dimMode == 0 && worldPos.y > waterSurfaceY && (-V.y) > 1e-4) {
        uwDist = min(surfDist, max(waterSurfaceY - TranslucentCamTime4.y, 0.0) / (-V.y));
    }
    vec3 uwAbs = (isUnderwater && fogMode < 2)
            ? exp(-WATER_SIGMA_T * ((dimMode == 0) ? uwDist : surfDist))
            : vec3(1.0);

    // Foreground volumetric cloud occlusion (fixes water/translucents bleeding through clouds when camera is above clouds).
    // Cave-guarded via cloudCaveGate so high-altitude mountain caves (Y > 175) stay 0% leak-free.
    bool hasFgCloud = false;
    float fgBlend = 0.0;
    float fgT = 1.0;
    float fgHitM = surfDist;
    vec3 fgRgb = vec3(0.0);
    float camAboveCloudGate = smoothstep(0.75, 0.92, eyeSkyLight) * smoothstep(175.0, 192.0, TranslucentCloudMeta4.y);
    float cloudCaveGate = max(evalOverworldBorderGate(skyLight, eyeSkyLight, worldPos.y), camAboveCloudGate);
    if (TranslucentCloudMeta4.x > 0.5 && cloudCaveGate > 0.001 && dimMode == 0 && fogMode == 0 && !isUnderwater
            && surfDist > 4.0 && max(TranslucentCloudMeta4.y, worldPos.y) > 175.0) {
        vec2 cloudUv = clamp(uv + TranslucentCloudMeta4.zw, vec2(0.0), vec2(1.0));
        float fgHitKm = 0.0;
        vec4 fgCloud = sampleCloudResolvedTranslucent(cloudUv, fgHitKm);
        if (fgCloud.a >= 0.0 && fgCloud.a < 0.999 && fgHitKm > 0.0 && fgHitKm * 1000.0 < surfDist) {
            fgHitM = fgHitKm * 1000.0;
            fgBlend = smoothstep(0.0, 12.0, surfDist - fgHitM) * cloudCaveGate;
            if (fgBlend > 0.001) {
                fgT = mix(1.0, clamp(fgCloud.a, 0.0, 1.0), fgBlend);
                fgRgb = sanitizeRgb(fgCloud.rgb, 32.0) * fgBlend;
                hasFgCloud = true;
            }
        }
    }

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    if (matId == MAT_EMISSIVE) {
        vec3 texLin = srgbToLinear(tex.rgb);
        vec3 frontBf = sampleFrontBlockFog(uv, surfDist, dimMode, fogMode, isUnderwater);
        vec3 portalGlow = texLin * (HYBRID_EMISSIVE_RADIANCE_SCALE * (1.0 + 0.45 * dot(texLin, vec3(0.2126, 0.7152, 0.0722))));
        vec4 emFog = vec4(0.0, 0.0, 0.0, 1.0);
        vec3 emFogTrans = vec3(1.0);
        if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
            float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
            float fogEnd = max(renderDistBlocks - min(36.0, renderDistBlocks * 0.25), 32.0);
            float skyFogDist = min(320.0, renderDistBlocks);
            float farFade = 1.0;
            vec3 rayDir = vec3(0.0, 0.0, 1.0);
            if (surfDist >= 0.42 * fogEnd) {
                float aboveCloudBorderGate = camAboveCloudGate * (1.0 - smoothstep(168.0, 185.0, worldPos.y));
                rayDir = camRelPos / max(surfDist, 1e-4);
                float skyBorderGate = evalTranslucentOverworldBorderGate(rayDir, surfDist, skyLight, eyeSkyLight, aboveCloudBorderGate);
                farFade = evalOverworldBorderFogTrans(camRelPos, rayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
            }
            vec3 apScatter;
            vec3 apTrans;
            evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, false, apScatter, apTrans);
            portalGlow = portalGlow * apTrans + apScatter;
            float borderSkyFogDist = skyFogDist;
            if (farFade < 0.9999) {
                float bgHitKm = 0.0;
                float bgTrans = 1.0;
                vec3 borderFogCol = evalOverworldBorderFogColor(uv, rayDir, farFade, fgBlend, bgHitKm, bgTrans);
                if (bgHitKm > 0.0) {
                    borderSkyFogDist = mix(skyFogDist, min(skyFogDist, bgHitKm * 1000.0), 1.0 - bgTrans);
                }
                portalGlow = mix(borderFogCol, portalGlow, farFade);
            }
            float effFogDist = mix(borderSkyFogDist, min(surfDist, skyFogDist), farFade);
            if (hasFgCloud) {
                effFogDist = mix(effFogDist, min(effFogDist, fgHitM), 1.0 - fgT);
            }
            emFog = sampleFroxelFog(uv, effFogDist, froxelZ, farFade);
            emFogTrans = evalFroxelTransRgb(emFog.a, dimMode, fogMode, isUnderwater);
            portalGlow = portalGlow * emFogTrans + emFog.rgb + frontBf;
        } else {
            emFog = sampleFroxelFog(uv, surfDist, froxelZ);
            emFogTrans = vec3(clamp(emFog.a, 0.0, 1.0));
            portalGlow = applyDistanceHorizonFade(portalGlow * uwAbs * emFog.a + emFog.rgb + frontBf, uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, fgBlend);
        }
        float a = clamp(tex.a, 0.45, 0.90) * fadeFactor;
        vec3 emAdd = portalGlow * a;
        if (hasFgCloud) {
            emAdd = emAdd * fgT + (fgRgb * emFogTrans + emFog.rgb * (1.0 - fgT)) * a;
        }
        emitTranslucentOutput(emAdd, 0.85 * fadeFactor * fgT, vec3(1.0 - a));
        return;
    }
#endif

    // Hoisted past MAT_EMISSIVE (Nether portals never read GDepth or reconstruct background position).
    // Stained glass & slime/honey only need scalar thickness (never bgCamRel): derive exact ray-aligned
    // thickness from infinite-far linear-Z ratio without a mat4 reconstructCamRelPos multiply.
    float bgDepth = texture(GDepth, uv).r;
    float thickness = 8.0;
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    vec3 bgCamRel = camRelPos;
#endif
    if (bgDepth < 0.999999) {
#if HYBRID_TRANSLUCENT_GLASS_ONLY
        thickness = clamp(surfDist * max(bgDepth - gl_FragCoord.z, 0.0) / max(1.0 - bgDepth, 1e-6), 0.0, 48.0);
#else
        if (matId == MAT_STAINED_GLASS || matId == MAT_SLIME || matId == MAT_HONEY) {
            thickness = clamp(surfDist * max(bgDepth - gl_FragCoord.z, 0.0) / max(1.0 - bgDepth, 1e-6), 0.0, 48.0);
        } else {
            bgCamRel = reconstructCamRelPos(InvCurrMVP, uv, bgDepth);
            thickness = clamp(length(bgCamRel - eyeCamRel) - surfDist, 0.0, 48.0);
        }
#endif
    }

#if !HYBRID_TRANSLUCENT_NO_WATER
    // Underwater water exits BEFORE evalSunShadow (avoids 5 unused shadow fetches).
    if (matId == MAT_WATER && isUnderwater) {
        vec3 Nw = evalWaveNormalAnalytical(worldPos, rawN, V, timeSec, surfDist, true);
        if (dimMode == 0 && rawN.y < -0.7 && skyLight > 0.55 && surfDist < 18.0 && TranslucentRainRipple4.y > 0.5) {
            vec2 rainRip = evalRainImpactRippleGrad(mod(worldPos.xz, 1024.0), worldPos.y, timeSec, true)
                    * (1.0 - smoothstep(12.0, 17.5, surfDist))
                    * smoothstep(0.55, 0.85, skyLight);
            Nw = normalize(vec3(Nw.x + rainRip.x * 0.44, Nw.y, Nw.z + rainRip.y * 0.44));
        }
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        float refrThickness = thickness;
        vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
        vec2 candUV = clamp(uv + vec2(dNView.x, -dNView.y) * (0.045 / (surfDist + 1.5)), vec2(0.002), vec2(0.998));
        float candD = texture(GDepth, candUV).r;
        bool acceptCand = (candD >= gl_FragCoord.z) && ((bgDepth >= 0.999999) == (candD >= 0.999999));
        float candDist = surfDist + thickness;
        if (acceptCand && bgDepth < 0.999999) {
            candDist = length(reconstructCamRelPos(InvCurrMVP, candUV, candD));
            acceptCand = abs(candDist - length(bgCamRel)) <= 1.5;
        }
        if (acceptCand) {
            refrUV = candUV;
            refrDepth = candD;
            if (candD < 0.999999) {
                refrThickness = clamp(candDist - surfDist, 0.0, 48.0);
            }
        }
        vec3 refrDir = (dot(Nw, V) > 0.001) ? refract(-V, Nw, WATER_IOR) : vec3(0.0);
        vec4 farUwFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(froxelZ)));
        vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, surfDist, true) : vec3(0.0);
        vec3 uwHorizonCol = (dimMode == 0)
                ? farUwFog.rgb
                : ((getDimBackdrop(dimMode, envFogLin) * 0.6) * farUwFog.a + farUwFog.rgb);
        vec3 R_tir = reflect(-V, Nw);
        if (rawN.y < -0.5) R_tir.y = min(R_tir.y, -0.02);
        R_tir = normalize(R_tir);

        vec3 winLit = vec3(0.0);
        float tirMix = 1.0;
        if (length(refrDir) > 0.5) {
            vec3 refrNorm = normalize(refrDir);
            if (refrDepth < 0.999999) {
                winLit = texture(HdrOpaqueBg, refrUV).rgb;
            } else {
                float cloudTrans;
                vec3 winCol = evalWaterSkyAndCloudsFromEnv(refrNorm, visualSunDir, SunColorAndElev.w,
                        dimMode, envFogLin, worldPos, timeSec, skyGate, true, -1.0, cloudTrans);
                if (dimMode == 0 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001) {
                    vec3 snellSunGgx = evalGgxDirectSpecular(refrNorm, refrNorm, visualSunDir, 0.045, vec3(1.0));
                    winCol += (SunColorAndElev.rgb * 3.14159265) * snellSunGgx * (0.35 * cloudTrans * skyGate);
                }
                winLit = winCol * exp(-WATER_SIGMA_T * surfDist) * surfFog.a + surfFog.rgb + uwBlockFog;
            }
            float cosT = max(dot(refrNorm, -Nw), 0.0);
            tirMix = clamp(WATER_F0 + (1.0 - WATER_F0) * fresnelPow5(cosT), 0.0, 1.0);
        }
        vec3 tirCol = vec3(0.0);
        if (tirMix > 0.01) {
            vec4 ssr = (!gl_HelperInvocation && surfDist <= 44.0)
                    ? traceWaterSSRHiZ(HizDepth, GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.04, R_tir, surfDist, gl_FragCoord.xy, uv, TranslucentRenderSize4.xy, 16)
                    : vec4(0.0);
            float ssrDistFade = exp2(-surfDist * 0.032) * (1.0 - smoothstep(32.0, 44.0, surfDist));
            vec3 tirBase = mix(uwHorizonCol, ssr.rgb, ssr.a * ssrDistFade);
            float missW = 1.0 - ssr.a * ssrDistFade;
            tirCol = tirBase * mix(1.0, surfFog.a, missW * 0.5) + surfFog.rgb * (missW * 0.5) + uwBlockFog * mix(0.35, 1.0, missW);
        }
        vec3 waterCol = (tirMix >= 0.999) ? tirCol : ((tirMix > 0.01) ? mix(winLit, tirCol, tirMix) : winLit);
        float uwRenderDist = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
        float uwFogEnd = min(max(uwRenderDist - min(36.0, uwRenderDist * 0.25), 32.0), 88.0);
        float uwFade = exp(-max(surfDist - 18.0, 0.0) * 0.038)
                * (1.0 - smoothstep(uwFogEnd * 0.45, uwFogEnd, length(camRelPos.xz)));
        waterCol = mix(uwHorizonCol + uwBlockFog, waterCol, uwFade);

        float shoreAlpha = smoothstep(0.0, 0.06, refrThickness) * fadeFactor;
        float uwWaveVel = length(Nw.xz - rawN.xz);
        float uwReactive = clamp((0.10 + uwWaveVel * 1.45) * shoreAlpha, 0.0, 0.55);
        emitTranslucentOutput(waterCol * shoreAlpha, uwReactive, vec3(1.0 - shoreAlpha));
        return;
    }
#endif

    float surfFogDist = surfDist;
    float cachedOwFarFade = -1.0;
    if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
        float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
        float fogEnd = max(renderDistBlocks - min(36.0, renderDistBlocks * 0.25), 32.0);
        float skyFogDist = min(320.0, renderDistBlocks);
        // Border fog starts at >= 0.44 * fogEnd; skip border-gate & VoxelSkyColumn probes below 0.42 * fogEnd.
        if (surfDist < 0.42 * fogEnd) {
            cachedOwFarFade = 1.0;
            surfFogDist = min(surfDist, skyFogDist);
        } else {
            float aboveCloudBorderGate = camAboveCloudGate * (1.0 - smoothstep(168.0, 185.0, worldPos.y));
            vec3 owRayDir = camRelPos / max(surfDist, 1e-4);
            float skyBorderGate = evalTranslucentOverworldBorderGate(owRayDir, surfDist, skyLight, eyeSkyLight, aboveCloudBorderGate);
            cachedOwFarFade = evalOverworldBorderFogTrans(camRelPos, owRayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
            surfFogDist = mix(skyFogDist, min(surfDist, skyFogDist), cachedOwFarFade);
        }
        if (hasFgCloud) {
            surfFogDist = mix(surfFogDist, min(surfFogDist, fgHitM), 1.0 - fgT);
        }
    }
    float surfFogBias = (cachedOwFarFade >= 0.0) ? cachedOwFarFade : 1.0;
    vec4 surfFog = sampleFroxelFog(uv, surfFogDist, froxelZ, surfFogBias);
    vec3 surfFogTrans = evalFroxelTransRgb(surfFog.a, dimMode, fogMode, isUnderwater);
    vec3 sunColorTint = vec3(1.0);
    float cachedBsmTrans = 1.0;

#if !HYBRID_TRANSLUCENT_NO_WATER
    if (matId == MAT_WATER) {
        float waterRoughness = 0.036;
        vec3 Nw = evalWaveNormalAndRoughness(worldPos, rawN, V, timeSec, surfDist, false, waterRoughness);
        if (dimMode == 0 && !isUnderwater && rawN.y > 0.7 && skyLight > 0.65 && surfDist < 18.0 && TranslucentRainRipple4.y > 0.5) {
            vec2 rainRip = evalRainImpactRippleGrad(mod(worldPos.xz, 1024.0), worldPos.y, timeSec, true)
                    * (1.0 - smoothstep(12.0, 17.5, surfDist))
                    * smoothstep(0.65, 0.90, skyLight);
            Nw = normalize(vec3(Nw.x - rainRip.x * 0.42, Nw.y, Nw.z - rainRip.y * 0.42));
        }
        float outdoorEyeW = (dimMode == 0) ? smoothstep(0.45, 0.85, eyeSkyLight) : 0.0;
        bool hasDirectSun = (TranslucentEnvMeta4.z > 0.5 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001);
        float waterSunGgx = (dimMode == 0 && hasDirectSun)
                ? evalWaterSunGGX(Nw, V, sunDir, waterRoughness)
                : 0.0;
        float sunVis;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        // Water Far-CSM sun handoff > 48m on sunlit open ocean when outside solar GGX highlight
        // (avoids 320m full-res fragment RT sun rays on distant open ocean; 0% cave leak via skyLight>=0.95 & outdoorEyeW>0.85).
        if (hasDirectSun && skyLight >= 0.95 && outdoorEyeW > 0.85 && surfDist > 48.0
                && waterSunGgx < 0.001 && getTranslucentHasFarCsm()) {
            sunVis = sampleTranslucentFarCsmSurface(camRelPos, N, sunDir, surfDist, skyLight, 1.0);
        } else
#endif
        {
            sunVis = evalSunShadow(camRelPos, N, V, skyLight, false, true, false, false, surfDist, sunColorTint);
        }
        if (sunVis > 0.001 && CloudShadowBounds.w > 0.5) {
            float bsmAltGate = 1.0 - smoothstep(190.0, 305.0, worldPos.y);
            if (bsmAltGate > 0.001) {
                cachedBsmTrans = mix(1.0, sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds), bsmAltGate);
                sunVis *= cachedBsmTrans;
            }
        }
        vec3 frontBf = sampleFrontBlockFog(uv, surfDist, dimMode, fogMode, isUnderwater);
        bool isHoriz = (abs(rawN.y) > 0.5);
        float skyCurve = curveSkyLight(skyLight);
        float skyGate = evalSkyGate(skyLight);
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);

        vec2 refrUV = uv;
        float refrDepth = bgDepth;
        vec3 refrBgCamRel = bgCamRel;
        float refrThickness = thickness;
        bool usedRefractedUV = false;
        if (isHoriz && !(hasFgCloud && fgBlend > 0.01 && fgT < 0.85)) {
            ivec2 gSize = max(textureSize(GDepth, 0), ivec2(1));
            ivec2 maxG = gSize - 1;
            vec3 dNView = mat3(ModelViewMat) * (Nw - rawN);
            vec2 candUV = clamp(uv + vec2(dNView.x, -dNView.y) * (clamp(thickness, 0.0, 1.0) * 0.28 / (surfDist + 1.0)), vec2(0.002), vec2(0.998));
            ivec2 candPx = ivec2(candUV * vec2(gSize));
            if (candPx != ivec2(gl_FragCoord.xy)) {
                float candD = texture(GDepth, candUV).r;
                bool acceptCand = (candD >= gl_FragCoord.z) && ((bgDepth >= 0.999999) == (candD >= 0.999999));
                vec3 candCamRel = bgCamRel;
                float candDist = surfDist + thickness;
                if (acceptCand && bgDepth < 0.999999) {
                    candCamRel = reconstructCamRelPos(InvCurrMVP, candUV, candD);
                    candDist = length(candCamRel);
                    acceptCand = (length(bgCamRel) - candDist) <= max(1.0, 0.15 * thickness);
                }
                if (acceptCand) {
                    float dMin = min(
                        min(texelFetch(GDepth, clamp(candPx + ivec2(-1, 0), ivec2(0), maxG), 0).r,
                            texelFetch(GDepth, clamp(candPx + ivec2(1, 0), ivec2(0), maxG), 0).r),
                        min(texelFetch(GDepth, clamp(candPx + ivec2(0, -1), ivec2(0), maxG), 0).r,
                            texelFetch(GDepth, clamp(candPx + ivec2(0, 1), ivec2(0), maxG), 0).r)
                    );
                    acceptCand = (dMin >= gl_FragCoord.z);
                }
                if (acceptCand) {
                    refrUV = candUV;
                    refrDepth = candD;
                    refrBgCamRel = candCamRel;
                    refrThickness = (candD < 0.999999) ? clamp(candDist - surfDist, 0.0, 48.0) : 8.0;
                    usedRefractedUV = true;
                }
            }
        }
        if (!isHoriz) refrThickness = min(refrThickness, probeWaterfallThickness(camRelPos, rawN, V));

        // When refrUV == uv, exact 1:1 texelFetch avoids both bilinear silhouette bleed and a 4-tap GDepth check.
        vec3 bg = usedRefractedUV
                ? texture(HdrOpaqueBg, refrUV).rgb
                : texelFetch(HdrOpaqueBg, clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(textureSize(HdrOpaqueBg, 0), ivec2(1)) - 1), 0).rgb;
        float subDepth = (isHoriz && refrDepth < 0.999999) ? max(camRelPos.y - refrBgCamRel.y, 0.0) : 0.0;
        // Exact Snell-refracted downwelling solar path (always >= subDepth) with WATER_IOR = 1.333.
        float sinSun2 = max(1.0 - max(sunDir.y, 0.0) * max(sunDir.y, 0.0), 0.0);
        float cosThetaT = sqrt(max(1.0 - sinSun2 / (WATER_IOR * WATER_IOR), 0.0625));
        float lightPath = subDepth / max(cosThetaT, 0.25);
        f16vec3 biomeTint = f16vec3(clamp(srgbToLinear(max(vertexColor.rgb, vec3(0.08))), vec3(0.05), vec3(1.0)));
        // Biome-responsive Jerlov II/coastal modulation: warm/tropical oceans retain clear turquoise
        // while temperate rivers, lakes, cold oceans, and swamps shift to natural blue-green/teal/olive.
        f16vec3 sigmaScale = clamp(
            f16vec3(1.0hf) + (f16vec3(0.08hf, 0.22hf, 0.68hf) - biomeTint) * f16vec3(0.40hf, 0.75hf, 0.85hf),
            f16vec3(0.55hf),
            f16vec3(1.75hf)
        );
        f16vec3 sigmaT = f16vec3(WATER_SIGMA_T) * sigmaScale;
        // Single-counted Beer-Lambert: downTrans attenuates downwelling sun, viewTrans attenuates upwelling view path.
        f16vec3 downTrans = f16vec3(exp(-vec3(sigmaT) * lightPath));
        f16vec3 viewTrans = f16vec3(exp(-vec3(sigmaT) * refrThickness));
        f16vec3 waterIrc = (dimMode == 0 && (skyCurve < 0.45 || surfDist < 32.0))
                ? f16vec3(min(sampleIrcAir(camRelPos, rawN), vec3(60000.0)))
                : f16vec3(0.0hf);
        // Subtract caveDark floor (~0.005 luma) so sealed dark Overworld caves stay strictly 0.0.
        float16_t indirectWaterLit = clamp(max(dot(waterIrc, f16vec3(0.2126hf, 0.7152hf, 0.0722hf)) - 0.012hf, 0.0hf) * 1.4hf, 0.0hf, 0.75hf);
        float16_t dayFactor16 = float16_t(dayFactor);
        float16_t skyCurve16 = float16_t(skyCurve);
        float16_t effScatterSkyCurve16 = max(skyCurve16, float16_t(0.06 * outdoorEyeW));
        // Physical night sky/moon scatter scaling from live SkyCloudEnvLUT zenith luminance (strictly skyCurve-gated).
        float skyZenithLum = (dimMode == 0 && (skyCurve > 0.001 || outdoorEyeW > 0.001))
                ? dot(sampleSkyCloudEnv(vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722))
                : 0.0;
        float16_t nightScatterScale = float16_t(clamp(skyZenithLum * 10.0, 0.075, 0.18));
        float16_t scatterDayScale = mix(nightScatterScale, 1.0hf, dayFactor16);
        float16_t scatterAmb = 0.036hf * max(scatterDayScale * effScatterSkyCurve16, indirectWaterLit * 0.35hf);
        float16_t scatterSun = 0.048hf * float16_t(max(dot(-V, sunDir), 0.0) * sunVis) * mix(0.25hf, 1.0hf, dayFactor16) * scatterDayScale * skyCurve16;
        f16vec3 scatterCol = mix(f16vec3(0.035hf, 0.26hf, 0.48hf), biomeTint, 0.58hf) * (scatterAmb + scatterSun);
        if (dimMode == 0 && skyCurve16 > 0.001hf && skyLight > 0.02) {
            scatterCol += f16vec3(vec3(0.035, 0.16, 0.30) * (0.0022 * skyCurve * (1.0 - dayFactor)));
        }
        vec3 waterMoonScatter = (dimMode == 0 && sunVis > 0.001)
                ? (SunColorAndElev.rgb * (0.045 * max(sunDir.y, 0.0) * sunVis * skyCurve))
                : vec3(0.0);
        // Zero RT rays for water volume diffuse scatter (near-zero diffuse albedo; SHaRC/IRC + unshadowed LightGrid/dyn).
        vec3 waterLocalLit = (surfDist < 24.0)
                ? (evalLightGridUnshadowed(camRelPos, vec3(0.0, 1.0, 0.0))
                   + evalTranslucentDynamicLightsDiffuseUnshadowed(camRelPos, vec3(0.0, 1.0, 0.0), 8u, 4u))
                : vec3(0.0);
        scatterCol += f16vec3(min(mix(vec3(0.04, 0.26, 0.45), vec3(biomeTint), 0.50) * (waterLocalLit * 0.22 + waterMoonScatter), vec3(60000.0)));

        vec3 apScatter;
        vec3 apTrans;
        evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, false, apScatter, apTrans);
        vec3 waterHaze;
        float waterFarFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, false, surfDist, cachedOwFarFade, fgBlend, waterHaze);

        vec3 bgNoFront = max(bg - frontBf, vec3(0.0));
        vec3 rawBg = hasFgCloud
                ? ((fgT > 0.08) ? max((bgNoFront - surfFog.rgb - fgRgb * surfFogTrans) / fgT + surfFog.rgb, vec3(0.0)) : vec3(0.0))
                : bgNoFront;
        vec3 bgAirInscatter = (dimMode == 0 && fogMode == 0 && !isUnderwater)
                ? mix(waterHaze, apScatter * surfFogTrans + surfFog.rgb, waterFarFade)
                : surfFog.rgb;
        vec3 rawBed = max(rawBg - bgAirInscatter, vec3(0.0));
        float rawBedLum = dot(rawBed, vec3(0.2126, 0.7152, 0.0722));
        float bgSun = (TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02 && (skyLight > 0.01 || outdoorEyeW > 0.5) && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001)
                ? sunVis : 0.0;
        bool needBedShadow = (bgSun > 0.001) && (refrThickness >= 2.5) && (refrDepth < 0.999999);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if ((uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_FULL_SUN) != 0u) {
            needBedShadow = false;
        }
#endif
        if (needBedShadow) {
            bgSun = isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0, refrBgCamRel, vec3(0.0, 1.0, 0.0), skyLight, true);
            if (bgSun > 0.001 && CloudShadowBounds.w > 0.5) {
                float bedBsmAltGate = 1.0 - smoothstep(190.0, 305.0, TranslucentCamTime4.y + refrBgCamRel.y);
                if (bedBsmAltGate > 0.001) {
                    bgSun *= mix(1.0, sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, refrBgCamRel, CloudShadowBounds), bedBsmAltGate);
                }
            }
        }
        // Only downwelling sun/sky light traveled from surface->bed; underwater emissives & local underwater blockLight
        // originate underwater and only experience upwelling viewTrans (no double downTrans!).
        // Decoupled from shadowed surface bgSun*skyCurve so shaded outdoor seabeds still get full Beer-Lambert downTrans,
        // while underwater sea lanterns (rawBedLum >> downSunSkyCap) and sealed cave pools remain exempt.
        float sunLumaAtSurf = dot(SunColorAndElev.rgb, vec3(0.2126, 0.7152, 0.0722)) * max(sunDir.y, 0.0);
        float directSunCap = (dimMode == 0) ? (sunLumaAtSurf * bgSun * max(skyCurve, outdoorEyeW)) : 0.0;
        float waterLocalLitLum = dot(waterLocalLit, vec3(0.2126, 0.7152, 0.0722));
        float outdoorDownCap = max(sunLumaAtSurf + 0.35 * dayFactor, mix(0.15, 1.2, dayFactor));
        float downSkyGate = (dimMode == 0) ? smoothstep(0.0, 0.08, max(skyLight, outdoorEyeW)) : 0.0;
        float downSunSkyCap = (downSkyGate > 0.001)
                ? (max(outdoorDownCap - waterLocalLitLum, 0.0) * downSkyGate)
                : 0.0;
        float downLitShare = (dimMode == 0 && rawBedLum > 1e-5 && downSunSkyCap > 1e-5)
                ? clamp(downSunSkyCap / max(rawBedLum, downSunSkyCap), 0.0, 1.0)
                : 0.0;
        vec3 litBed = rawBed * mix(vec3(1.0), vec3(downTrans), downLitShare);
        float caustDistFade = 1.0 - smoothstep(20.0, 30.0, surfDist);
        float caustDepth = smoothstep(0.95, 2.60, refrThickness) * exp(-max(refrThickness - 2.60, 0.0) * 0.18) * caustDistFade;
        if (caustDepth > 0.001 && refrDepth < 0.999999 && bgSun > 0.01 && directSunCap > 1e-4) {
            vec3 rawRefr = refract(-sunDir, vec3(0.0, 1.0, 0.0), 1.0 / WATER_IOR);
            vec3 refrSun = (length(rawRefr) > 0.1) ? normalize(rawRefr) : -sunDir;
            vec3 bedWorld = TranslucentCamTime4.xyz + refrBgCamRel;
            float caustFocusDepth = isHoriz ? subDepth : refrThickness;
            vec2 caustCoord = bedWorld.xz - (refrSun.xz / max(-refrSun.y, 0.25)) * caustFocusDepth;
            vec3 caustRgb = evalFastWaterCausticsRgb(caustCoord, caustFocusDepth, timeSec);
            // Modulate ONLY the direct-sun seabed fraction (never underwater emissives or GI).
            float directSunShare = clamp(directSunCap / max(rawBedLum, directSunCap), 0.0, 1.0);
            vec3 caustMod = clamp(vec3(1.0) + (caustRgb - vec3(0.22)) * caustDepth * bgSun * 0.65, vec3(0.80), vec3(1.75));
            litBed *= mix(vec3(1.0), caustMod, directSunShare);
        }

        // Algebraically closed fog-matched single-counted Beer-Lambert refraction:
        // litBed * viewTrans + (1 - viewTrans) * scatter, preserving exact camera->water air fog.
        vec3 foggedScatter = mix(waterHaze, (vec3(scatterCol) * apTrans + apScatter) * surfFogTrans + surfFog.rgb, waterFarFade);
        vec3 litBgFogMatched = litBed + bgAirInscatter;
        vec3 refrCol = mix(foggedScatter, litBgFogMatched, vec3(viewTrans));

        // Unified reflection normal for Hi-Z SSR & RT fallback (#10): eliminates abrupt Nw vs NwRt
        // jumps across SSR/RT transitions and keeps distant dock/shore reflections calm.
        vec3 NwRefl = normalize(mix(Nw, rawN, smoothstep(12.0, 64.0, surfDist) * 0.65));
        vec3 R = reflect(-V, NwRefl);
        vec3 R_flat = reflect(-V, rawN);
        float waterF = evalWaterFresnel(NwRefl, V, vec3(0.0), vec3(0.0));
        float flatWaterF = evalWaterFresnel(rawN, V, vec3(0.0), vec3(0.0));
        // 7-mip Hi-Z SSR extended to 72..104m with mip-accelerated stepping (#12);
        // un-feathered 16m/18m hard gates removed.
        vec4 ssr = vec4(0.0);
        if (!gl_HelperInvocation && surfDist <= 104.0 && R_flat.y <= 0.88) {
            int ssrSteps = (surfDist <= 32.0) ? 20 : ((surfDist <= 64.0) ? 14 : 10);
            ssr = traceWaterSSRHiZ(HizDepth, GDepth, HdrOpaqueBg, MVP, InvCurrMVP,
                    camRelPos + rawN * 0.03, R, surfDist, gl_FragCoord.xy, uv, TranslucentRenderSize4.xy, ssrSteps);
            ssr.a *= (1.0 - smoothstep(72.0, 104.0, surfDist));
        }
        float cloudTrans = 1.0;
        float voxelSkyVis = 1.0;
        float reflSkyGate = skyGate * smoothstep(-0.08, 0.08, R.y);
        // HdrOpaqueBg already has aerial perspective + froxel fog applied; never double-fog water SSR.
        vec3 ssrFogged = ssr.rgb;
        vec3 foggedRefl = ssrFogged;
        if (ssr.a < 0.98) {
            // Single unified RT reflection / sky-escape ray (max 1 RT ray/px; never traces both
            // detailed RT reflection and separate sky-escape rays on the same pixel).
            bool openOceanCtx = (skyLight >= 0.90 && outdoorEyeW > 0.85);
            bool lowSkyContext = (skyLight < 0.25 && outdoorEyeW < 0.5);
            bool skipDetailedRtRefl = gl_HelperInvocation || (surfDist > 24.0)
                    || (flatWaterF < 0.04 && openOceanCtx);
            vec3 waterRtOrig = camRelPos + rawN * 0.025;
            vec3 voxRefl = vec3(0.0);
            float rtMaxDist = (VoxelOriginMod.w > 1.0) ? VoxelOriginMod.w : 128.0;
            float rtTlasFade = 1.0 - smoothstep(max(rtMaxDist - 24.0, 16.0), max(rtMaxDist - 8.0, 24.0), length(camRelPos.xz));
            float escRangeFade = (1.0 - smoothstep(96.0, 136.0, surfDist)) * rtTlasFade;
            float hitBlendWeight = 1.0;
            bool rtVerifiedSkyEscape = false;
            if (!skipDetailedRtRefl) {
                float waterRtMax = min(rtMaxDist, lowSkyContext ? 128.0 : 96.0);
                voxRefl = traceWaterVoxelRefl(waterRtOrig, R, dayFactor, skyLight, surfDist, waterRtMax, (surfDist > 14.0) ? 0 : 1, voxelSkyVis);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
                uint rtFlagsW = uint(TranslucentTlasOffset4.w + 0.5);
                if (dimMode == 0 && (rtFlagsW & RT_FLAG_ACTIVE) != 0u && voxelSkyVis > 0.5 && R.y > 0.01 && rtTlasFade > 0.001) {
                    if (lowSkyContext) {
                        // Zero-ray VoxelSkyColumnBuf roof check preserves 0% cave_leak without a 2nd RT ray.
                        vec3 probePos = waterRtOrig + R * min(waterRtMax * 0.5, 54.0);
                        float probeWorldY = TranslucentCamTime4.y + probePos.y;
                        bool endOpenSky = (probeWorldY >= 320.0) || (evalTranslucentVoxelAirSkyOpen(probePos) > 0.5);
                        if (!endOpenSky || (eyeSkyLight < 0.05 && skyLight < 0.05 && evalTranslucentCamOverburdenGe6())) {
                            voxelSkyVis = 0.0;
                            voxRefl = vec3(waterIrc) * 0.28;
                        } else {
                            rtVerifiedSkyEscape = true;
                        }
                    } else {
                        rtVerifiedSkyEscape = true;
                    }
                }
#endif
            } else {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
                uint rtFlagsW = uint(TranslucentTlasOffset4.w + 0.5);
                bool rtActiveW = (rtFlagsW & RT_FLAG_ACTIVE) != 0u;
                bool escRayEligible = !gl_HelperInvocation && dimMode == 0 && rtActiveW
                        && (R.y > 0.005 && escRangeFade > 0.001)
                        && !(openOceanCtx && (R.y > 0.48 || flatWaterF < 0.03));
                if (escRayEligible) {
                    float checkDist = lowSkyContext
                            ? min(144.0, max(rtMaxDist - 20.0 - length(waterRtOrig.xz), 16.0))
                            : min(144.0, rtMaxDist);
                    vec3 escOrigTlas = waterRtOrig + TranslucentTlasOffset4.xyz;
                    float escHitT;
                    if (rtTraceClosestOpaque(escOrigTlas, R, 0.04, checkDist, RT_MASK_SOLID | RT_MASK_LEAVES, escHitT)) {
                        voxelSkyVis = 0.0;
                        hitBlendWeight = escRangeFade;
                        // Shaded voxel / horizon-tinted distant terrain fallback (#12) instead of dark silhouette.
                        vec3 hitCamRel = waterRtOrig + R * escHitT;
                        vec3 hitWin = hitCamRel + VoxelCamOffset.xyz;
                        vec3 hitSkyHemi = (skyGate > 0.001)
                                ? (sampleSkyCloudEnv(vec3(0.0, 0.45, 0.0)) * (0.42 * skyGate))
                                : vec3(0.0);
                        vec3 horizonTint = (skyGate > 0.001)
                                ? (sampleSkyCloudEnv(normalize(vec3(R.x, max(R.y, 0.08), R.z))) * skyGate)
                                : vec3(0.0);
                        if (all(greaterThanEqual(hitWin, vec3(0.5))) && all(lessThan(hitWin, vec3(127.5)))) {
                            vec3 insideWin = clamp(hitWin + R * 0.08, vec3(0.0), vec3(127.999));
                            ivec3 tc = (ivec3(floor(insideWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                            vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                            vec3 hitAlb = srgbToLinear(ae.rgb);
                            vec3 cellRel = insideWin - (floor(insideWin) + 0.5);
                            vec3 absRel = abs(cellRel);
                            vec3 hitN = (absRel.x >= absRel.y && absRel.x >= absRel.z)
                                    ? vec3(cellRel.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0)
                                    : ((absRel.y >= absRel.z)
                                        ? vec3(0.0, cellRel.y >= 0.0 ? 1.0 : -1.0, 0.0)
                                        : vec3(0.0, 0.0, cellRel.z >= 0.0 ? 1.0 : -1.0));
                            if (dot(hitN, -R) < 0.0) hitN = -hitN;
                            vec3 hitSun = vec3(0.0);
                            if (hasDirectSun && skyGate > 0.001) {
                                float ndotl = max(dot(hitN, sunDir), 0.0) * 0.78 + 0.14;
                                float vis = skyGate * cachedBsmTrans;
                                hitSun = SunColorAndElev.rgb * (ndotl * vis);
                            }
                            vec3 hitAmb = max(hitSkyHemi, vec3(waterIrc) * 0.65);
                            float distHaze = smoothstep(48.0, 128.0, escHitT);
                            voxRefl = mix(hitAlb * (hitAmb + hitSun) + hitAlb * (ae.a * HYBRID_EMISSIVE_RADIANCE_SCALE),
                                    horizonTint * 0.55 + hitSkyHemi * 0.45, distHaze * 0.65);
                        } else {
                            float distHaze = smoothstep(48.0, 136.0, escHitT);
                            vec3 distTerrainBase = vec3(0.18, 0.24, 0.22) * (hitSkyHemi + (hasDirectSun ? (SunColorAndElev.rgb * (0.35 * skyGate * cachedBsmTrans)) : vec3(0.0)));
                            voxRefl = mix(max(distTerrainBase, vec3(waterIrc) * 0.28), horizonTint * 0.72, distHaze);
                        }
                    } else if (lowSkyContext) {
                        vec3 probePos = waterRtOrig + R * min(checkDist * 0.5, 54.0);
                        float probeWorldY = TranslucentCamTime4.y + probePos.y;
                        bool endOpenSky = (probeWorldY >= 320.0) || (evalTranslucentVoxelAirSkyOpen(probePos) > 0.5);
                        if (!endOpenSky || (eyeSkyLight < 0.05 && skyLight < 0.05 && evalTranslucentCamOverburdenGe6())) {
                            voxelSkyVis = 0.0;
                            voxRefl = vec3(waterIrc) * 0.28;
                        } else {
                            rtVerifiedSkyEscape = true;
                        }
                    } else {
                        rtVerifiedSkyEscape = true;
                    }
                } else if (dimMode == 0 && skyLight < 0.25 && eyeSkyLight < 0.15) {
                    // Sealed cave water outside Fresnel/distance RT window: strictly 0 sky leak.
                    voxelSkyVis = 0.0;
                    voxRefl = vec3(waterIrc) * 0.28;
                }
#endif
            }
            vec3 fallbackCol;
            if (voxelSkyVis > 0.5) {
                float effReflSkyGate = reflSkyGate;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
                if (rtVerifiedSkyEscape && R.y > 0.01) {
                    float rtOpenSkyGate = smoothstep(0.01, 0.10, R.y) * escRangeFade;
                    effReflSkyGate = max(reflSkyGate, rtOpenSkyGate);
                }
#endif
                vec3 skyCol = (dimMode != 0 || effReflSkyGate > 0.001)
                        ? evalWaterSkyAndCloudsFromEnv(R, sunDir, SunColorAndElev.w,
                                dimMode, envFogLin, worldPos, timeSec, effReflSkyGate, false, cachedBsmTrans, cloudTrans)
                        : vec3(0.0);
                vec3 ircFallback = (dimMode == 0 && effReflSkyGate < 0.99)
                        ? (vec3(waterIrc) * (0.28 * (1.0 - effReflSkyGate)))
                        : vec3(0.0);
                fallbackCol = skyCol + ircFallback;
            } else if (hitBlendWeight < 0.999) {
                vec3 skyCol = (dimMode != 0 || reflSkyGate > 0.001)
                        ? evalWaterSkyAndCloudsFromEnv(R, sunDir, SunColorAndElev.w,
                                dimMode, envFogLin, worldPos, timeSec, reflSkyGate, false, cachedBsmTrans, cloudTrans)
                        : vec3(0.0);
                vec3 ircFallback = (dimMode == 0 && reflSkyGate < 0.99)
                        ? (vec3(waterIrc) * (0.28 * (1.0 - reflSkyGate)))
                        : vec3(0.0);
                fallbackCol = mix(skyCol + ircFallback, voxRefl, hitBlendWeight);
            } else {
                fallbackCol = voxRefl;
            }
            vec3 foggedFallback = (fallbackCol * apTrans + apScatter) * surfFogTrans + surfFog.rgb;
            foggedRefl = mix(foggedFallback, ssrFogged, ssr.a);
        }
        vec3 borderFoggedRefl = mix(waterHaze, foggedRefl, waterFarFade);

        float localLightRoughness = max(waterRoughness, 0.095);
        vec3 sunGlint = (dimMode == 0 && hasDirectSun && skyGate > 0.001 && voxelSkyVis > 0.5 && sunVis > 0.001)
                ? ((SunColorAndElev.rgb * 3.14159265) * (waterSunGgx * sunVis * skyGate * cloudTrans * (1.0 - ssr.a)))
                : vec3(0.0);
        vec3 localWaterGlint = evalWaterLocalSpecular(camRelPos, rawN, NwRefl, V, ssr.a, surfDist, localLightRoughness);
        vec3 foggedGlints = (sunGlint + localWaterGlint) * (apTrans * surfFogTrans);
        vec3 waterCol = mix(refrCol, borderFoggedRefl, waterF) + foggedGlints * waterFarFade;
        if (hasFgCloud) {
            waterCol = max(waterCol - surfFog.rgb, vec3(0.0)) * fgT + fgRgb * surfFogTrans + surfFog.rgb;
        }
        waterCol += frontBf;

        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        float waveMotion = length(Nw.xz - rawN.xz);
        float specReflReactive = clamp(waterF * 0.55 + waveMotion * 1.85 + ssr.a * 0.22, 0.0, 0.72);
        float waterReactive = clamp((0.10 + specReflReactive) * shoreAlpha * mix(1.0, fgT, fgBlend), 0.0, 0.72);
        emitTranslucentOutput(waterCol * shoreAlpha, waterReactive, vec3(1.0 - shoreAlpha));
        return;
    }
#endif

    vec3 texLin = srgbToLinear(tex.rgb);
#if HYBRID_TRANSLUCENT_GLASS_ONLY
    float surfF0Scalar = 0.04;
    float surfRough = 0.06;
#else
    bool isSlimeOrHoney = (matId == MAT_SLIME || matId == MAT_HONEY);
    bool isIce = (matId == MAT_TRANSLUCENT_GEL);
    bool isGlass = (matId == MAT_STAINED_GLASS);
    // Physical dielectric F0: Ice n=1.309 -> F0=0.0179; Soda-lime glass/slime/honey n~1.50 -> F0=0.04
    // When block uMaterialAtlas is active, honor LabPBR 1.3 per-texel roughness, F0, and emissive.
    float surfF0Scalar = isIce ? 0.0179 : 0.04;
    float surfRough = isSlimeOrHoney ? 0.14 : (isIce ? 0.24 : 0.06);
#endif
    vec3 translucentLabEmit = vec3(0.0);
    if (textureSize(uMaterialAtlas, 0).x > 1) {
        vec4 matSample = textureLod(uMaterialAtlas, texCoord0, 0.0);
        surfRough = clamp(matSample.r, 0.03, 0.95);
        uint matLabG = uint(round(clamp(matSample.g, 0.0, 1.0) * 255.0));
        if (matLabG > 0u && matLabG < 230u) {
            surfF0Scalar = clamp(float(matLabG) * (1.0 / 255.0), 0.015, 0.90);
        }
        if (matSample.a > 0.002) {
            translucentLabEmit = texLin * (matSample.a * HYBRID_EMISSIVE_RADIANCE_SCALE);
        }
    }

    float rawSunNdotL = dot(N, sunDir);
    bool hasDirectSun = (TranslucentEnvMeta4.z > 0.5 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001);
    vec3 glassPreGgx = vec3(0.0);
    float sunVis;
#if HYBRID_TRANSLUCENT_GLASS_ONLY
    if (rawSunNdotL <= 0.0 || !hasDirectSun) {
        sunVis = 0.0;
    } else {
        glassPreGgx = (dimMode == 0) ? evalGgxDirectSpecular(N, V, sunDir, surfRough, vec3(surfF0Scalar)) : vec3(0.0);
        sunVis = evalSunShadow(camRelPos, N, V, skyLight, false, false, false, true, surfDist, sunColorTint);
    }
#else
    if (isGlass) {
        if (rawSunNdotL <= 0.0 || !hasDirectSun) {
            sunVis = 0.0;
        } else {
            glassPreGgx = (dimMode == 0) ? evalGgxDirectSpecular(N, V, sunDir, surfRough, vec3(surfF0Scalar)) : vec3(0.0);
            sunVis = evalSunShadow(camRelPos, N, V, skyLight, false, false, false, true, surfDist, sunColorTint);
        }
    } else {
        sunVis = evalSunShadow(camRelPos, N, V, skyLight, true, false, isIce, false, surfDist, sunColorTint);
    }
#endif
    if (sunVis > 0.001 && CloudShadowBounds.w > 0.5) {
        float bsmAltGate = 1.0 - smoothstep(190.0, 305.0, worldPos.y);
        if (bsmAltGate > 0.001) {
            cachedBsmTrans = mix(1.0, sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds), bsmAltGate);
            sunVis *= cachedBsmTrans;
        }
    }
#if HYBRID_TRANSLUCENT_GLASS_ONLY
    vec3 frontBf = sampleFrontBlockFogFast(uv, surfDist, dimMode, fogMode, isUnderwater);
    vec3 ircIrr = evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
    float sunNdotL = max(rawSunNdotL, 0.0);
    vec3 sunIrr = SunColorAndElev.rgb * (sunNdotL * sunVis);
#else
    vec3 frontBf = isGlass
            ? sampleFrontBlockFogFast(uv, surfDist, dimMode, fogMode, isUnderwater)
            : sampleFrontBlockFog(uv, surfDist, dimMode, fogMode, isUnderwater);

    vec3 ircIrr = sampleIrcAirSmooth(camRelPos, N, skyLight, surfDist, dimMode, envFogLin, isGlass);
    float sunNdotL = isSlimeOrHoney
            ? clamp((rawSunNdotL + 0.35) / 1.8225, 0.0, 1.0)
            : (isIce ? clamp((rawSunNdotL + 0.10) / 1.21, 0.0, 1.0) : max(rawSunNdotL, 0.0));
    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * (sunNdotL * sunVis);
    // Stained glass diffuse weight is 2.5% (0.025 * (1 - fresnel)); skip expensive RT LightGrid & dynLight rays and use ircIrr alone.
    // Smooth LightGrid RT visibility fade 18..24m for ice, slime, and honey (#3/#4).
    vec3 blockIrr = isGlass
            ? vec3(0.0)
            : (evalLightGrid(camRelPos, N, isSlimeOrHoney || isIce, surfDist, 24.0)
               + evalTranslucentDynamicLightsDiffuseShadowed(camRelPos, N, N, (isSlimeOrHoney || isIce) ? 8u : 1u, 8u));
#endif
    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    vec3 reflDir = reflect(-V, N);
    float fresnel = clamp(surfF0Scalar + (1.0 - surfF0Scalar) * fresnelPow5(ndotv), surfF0Scalar, 1.0);

    vec3 skyRefl;
    if (dimMode == 1) {
        skyRefl = getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(reflDir.y * 0.5 + 0.5, 0.0, 1.0));
    } else if (dimMode == 2) {
        skyRefl = getDimBackdrop(2, envFogLin) * 0.85;
    } else {
        float reflGate = evalSkyGate(skyLight);
        if (reflGate > 0.001) {
#if !HYBRID_TRANSLUCENT_GLASS_ONLY
            if (isIce) {
                // Issue #9: replace raw 64x64 octahedral SkyCloudEnvLUT mirror on rough ice with
                // smooth 192x108 SkyViewLUT blended with low-contrast hemisphere average so 45-deg
                // octahedral cloud texels never stamp blurry sawtooth smudges onto flat ice.
                vec3 smoothSky = sampleTranslucentSkyView(reflDir);
                vec3 skyHemiAvg = sampleSkyCloudEnv(vec3(0.0, 1.0, 0.0)) * 0.40
                        + (sampleSkyCloudEnv(vec3(0.835, 0.550, 0.0)) + sampleSkyCloudEnv(vec3(-0.835, 0.550, 0.0))) * 0.30;
                float roughBlur = clamp(surfRough * 2.2, 0.25, 0.72);
                skyRefl = mix(smoothSky, skyHemiAvg, roughBlur) * reflGate;
            } else
#endif
            {
                skyRefl = sampleSkyCloudEnv(reflDir) * reflGate;
            }
        } else {
            skyRefl = vec3(0.0);
        }
    }
    if (isUnderwater && dimMode == 0) {
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        float uwLitMask = max(evalSkyGate(skyLight), smoothstep(0.05, 0.45, eyeSkyLight));
        vec3 uwReflFallback = vec3(0.008, 0.055, 0.110) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask);
        skyRefl = mix(uwReflFallback, skyRefl * vec3(0.32, 0.78, 1.00), smoothstep(0.0, 0.45, reflDir.y));
    }
    float glintSkyGate = evalSkyGate(skyLight);
    vec3 directSunGlint = (dimMode == 0 && sunVis > 0.001 && glintSkyGate > 0.001 && hasDirectSun)
            ? ((SunColorAndElev.rgb * sunColorTint * 3.14159265)
#if HYBRID_TRANSLUCENT_GLASS_ONLY
                * glassPreGgx
#else
                * (isGlass ? glassPreGgx : evalGgxDirectSpecular(N, V, sunDir, surfRough, vec3(surfF0Scalar)))
#endif
                * (sunVis * glintSkyGate))
            : vec3(0.0);
    vec3 dynGlassGlint = evalTranslucentDynamicLightsSpecularShadowed(camRelPos, N, N, V, surfRough, vec3(surfF0Scalar), 8u);
    vec3 apScatter;
    vec3 apTrans;
    evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, isUnderwater, apScatter, apTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, cachedOwFarFade, fgBlend, horizonHaze);

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    if (matId == MAT_STAINED_GLASS)
#endif
    {
        bool isClearGlass = ((materialAttr & 0x10u) != 0u);
        f16vec3 T;
        vec3 glassIrc = ircIrr;
        float clearAlpha = 1.0;
        bool glassSkyOccluded = false;
        bool glassRtActive = false;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        uint glassRtFlags = uint(TranslucentTlasOffset4.w + 0.5);
        glassRtActive = ((glassRtFlags & RT_FLAG_ACTIVE) != 0u);
        // 1-shot indoor sky-occlusion ray on glass (#21): stops outdoor skyCloudEnvLUT from
        // reflecting straight through indoor walls/ceilings while keeping GLASS_ONLY SPIR-V lean.
        if (glassRtActive && !gl_HelperInvocation && dimMode == 0 && !isUnderwater
                && dot(skyRefl, vec3(1.0)) > 1e-4) {
            float glassCamPull = clamp(0.008 + surfDist * 0.00025, 0.008, 0.08);
            float glassNormBias = clamp(0.02 + surfDist * 0.00025, 0.02, 0.08);
            vec3 glassReflOrigTlas = camRelPos + N * glassNormBias + V * glassCamPull + TranslucentTlasOffset4.xyz;
            glassSkyOccluded = rtIsOccludedOpaque(
                    glassReflOrigTlas, reflDir, 0.06, 64.0, RT_MASK_SOLID | RT_MASK_LEAVES);
        }
#endif
        if (isClearGlass) {
            // Surviving clear-glass border/shine texels (transparent interior discarded at tex.a < 0.01):
            clearAlpha = clamp(tex.a, 0.0, 1.0);
            T = f16vec3(vec3(1.0 - clearAlpha * 0.90));
        } else {
            // Physical Beer-Lambert optical absorption across stained glass panes & blocks:
            // exp(-sigmaGlass * glassPath) deepens saturation naturally at oblique viewing angles.
            float glassPath = clamp(min(thickness, 1.0 / max(ndotv, 0.38)), 0.15, 1.65);
            vec3 safeGlassTint = clamp(texLin, vec3(0.03), vec3(0.99));
            vec3 sigmaGlass = -log(safeGlassTint) * clamp(tex.a * 1.35, 0.15, 1.15);
            T = f16vec3(exp(-sigmaGlass * glassPath));
        }
        // Single shared SHaRC / InIrc query for clear-glass frames and RT-occluded indoor glass reflections.
        if (isClearGlass || glassSkyOccluded) {
            bool usedSharc = false;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
            if ((glassRtFlags & (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) == (RT_FLAG_ACTIVE | RT_FLAG_SHARC_ACTIVE)) {
                usedSharc = true;
                float clearOpenFade = (!glassSkyOccluded && dimMode == 0 && skyLight >= 0.90)
                        ? smoothstep(6.0, 14.0, surfDist)
                        : 0.0;
                if (clearOpenFade < 0.999) {
                    vec3 sharcRad;
                    float sharcConf;
                    bool hitSharc = sharcQuery(
                            ivec3(round(TranslucentTlasAnchor4.xyz)),
                            camRelPos + TranslucentTlasOffset4.xyz,
                            N,
                            surfDist,
                            uint(round(TranslucentTlasAnchor4.w)) & SHARC_FRAME_MASK,
                            sharcRad, sharcConf);
                    if (glassSkyOccluded) {
                        glassIrc = hitSharc ? sharcRad : ((dimMode == 0 && skyLight <= 0.65) ? vec3(0.0) : (ircIrr * 0.35));
                    } else if (dimMode == 0 && skyLight <= 0.65) {
                        glassIrc = hitSharc ? sharcRad : vec3(0.0);
                    } else if (hitSharc) {
                        vec3 sharcBlended = mix(ircIrr, sharcRad, smoothstep(0.0, 4.0, sharcConf));
                        glassIrc = mix(sharcBlended, ircIrr, clearOpenFade);
                    }
                }
            }
#endif
            if (!usedSharc) {
                vec3 winPos = camRelPos + VoxelCamOffset.xyz + N * 0.65;
                if (all(greaterThanEqual(winPos, vec3(0.0))) && all(lessThan(winPos, vec3(128.0)))) {
                    vec4 ircVal = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
                    if (ircVal.a > 0.005) {
                        vec3 volIrc = ircVal.rgb / ircVal.a;
                        if (glassSkyOccluded || (dimMode == 0 && skyLight <= 0.65)) {
                            glassIrc = volIrc;
                        } else if (ircVal.a >= 0.55) {
                            glassIrc = volIrc;
                        } else {
                            glassIrc = mix(ircIrr, volIrc, smoothstep(0.05, 0.55, ircVal.a));
                        }
                    } else if (glassSkyOccluded && dimMode == 0 && skyLight <= 0.65) {
                        glassIrc = vec3(0.0);
                    }
                }
            }
        }

        float glassSkyGate = (dimMode == 0) ? evalSkyGate(skyLight) : 1.0;
        vec3 effGlassSkyRefl = glassSkyOccluded ? (glassIrc * 0.35) : skyRefl;
        vec3 glassEnvFallback = effGlassSkyRefl
                + ((dimMode == 0 && !glassSkyOccluded) ? (glassIrc * (0.45 * (1.0 - glassSkyGate))) : vec3(0.0));
        vec4 glassSsr = vec4(0.0);
#if !HYBRID_TRANSLUCENT_GLASS_ONLY || !(defined(HYBRID_USE_RT) && HYBRID_USE_RT)
        if (!glassRtActive && !gl_HelperInvocation && surfDist < 44.0) {
            glassSsr = traceWaterSSRHiZ(HizDepth, GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + N * 0.04, reflDir, surfDist, gl_FragCoord.xy, uv, TranslucentRenderSize4.xy, 20);
            glassSsr.a *= (1.0 - smoothstep(30.0, 44.0, surfDist));
        }
#endif
        vec3 glassRefl = mix(glassEnvFallback, glassSsr.rgb, glassSsr.a);
        float extraIrcW = (glassSsr.a > 0.5 || glassSkyOccluded) ? 0.0 : (0.25 * glassSkyGate * (1.0 - glassSsr.a));
        // Energy conservation (E-18): transmitted background T is attenuated by (1 - fresnel).
        float effF = isClearGlass ? (fresnel * clearAlpha) : fresnel;
        float16_t f16 = float16_t(effF);
        f16vec3 effTrans = T * (1.0hf - f16);
        f16vec3 oneMinusEff = f16vec3(1.0hf) - effTrans;
        vec3 glassDiff = isClearGlass
                ? (texLin * (sunIrr + glassIrc) * (0.55 * clearAlpha * (1.0 - fresnel)))
                : (texLin * (sunIrr + ircIrr) * (0.025 * (1.0 - fresnel)));
        vec3 glassSpec = (glassRefl + glassIrc * extraIrcW) * effF
                + (directSunGlint + dynGlassGlint) * clearAlpha;
        vec3 apLit = ((glassDiff + glassSpec + translucentLabEmit) * uwAbs) * apTrans + apScatter * vec3(oneMinusEff);
        vec3 add = apLit * surfFogTrans + (surfFog.rgb + frontBf) * vec3(oneMinusEff);
        f16vec3 M = mix(f16vec3(1.0hf), effTrans, float16_t(fadeFactor));
        vec3 safeM = sanitizeMul(vec3(M));
        vec3 outAdd = add * (fadeFactor * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - vec3(M)));
        float outReact = clamp(0.58 * fadeFactor * farFade, 0.0, 1.0);
        if (hasFgCloud) {
            vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - safeM);
            outAdd = outAdd * fgT + fgComp;
            outReact *= fgT;
        }
        emitTranslucentOutput(outAdd, outReact, safeM);
        return;
    }

#if !HYBRID_TRANSLUCENT_GLASS_ONLY
    if (isSlimeOrHoney) {
        bool isHoney = (matId == MAT_HONEY);
        f16vec3 gelTrans = f16vec3(exp(-(isHoney ? vec3(0.55, 1.25, 2.85) : vec3(1.85, 0.65, 2.15)) * (isInnerCore ? 1.65 : clamp(thickness, 0.35, 1.15))));
        float effF = isInnerCore ? (fresnel * 0.25) : fresnel;
        vec3 refl = isInnerCore
                ? (skyRefl * effF)
                : (skyRefl * effF + directSunGlint + dynGlassGlint);
        vec3 sss = texLin * (SunColorAndElev.rgb * sunColorTint * ((pow(clamp(dot(V, -sunDir), 0.0, 1.0), 4.0) * 0.65 + 0.18) * sunVis * (isInnerCore ? 0.40 : 0.65)));
        vec3 diffuseLit = (texLin * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.005)) * (isInnerCore ? 0.95 : 0.62) + sss) * (1.0 - effF);
        f16vec3 effTrans = gelTrans * float16_t(1.0 - effF);
        f16vec3 oneMinusEff = f16vec3(1.0hf) - effTrans;
        vec3 apLit = ((diffuseLit + refl + translucentLabEmit) * uwAbs) * apTrans + apScatter * vec3(oneMinusEff);
        vec3 add = apLit * surfFogTrans + (surfFog.rgb + frontBf) * vec3(oneMinusEff);
        float gelFade = (isInnerCore ? (isHoney ? 0.88 : 0.84) : (isHoney ? 0.62 : 0.58)) * fadeFactor;
        f16vec3 M = mix(f16vec3(1.0hf), effTrans, float16_t(gelFade));
        vec3 safeM = sanitizeMul(vec3(M));
        vec3 outAdd = add * (gelFade * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - vec3(M)));
        float outReact = clamp(0.54 * gelFade * farFade, 0.0, 1.0);
        if (hasFgCloud) {
            vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - safeM);
            outAdd = outAdd * fgT + fgComp;
            outReact *= fgT;
        }
        emitTranslucentOutput(outAdd, outReact, safeM);
        return;
    }

    // MAT_TRANSLUCENT_GEL (ice / frosted ice): optically turbid glacial ice (F0 = 0.0179, n = 1.309).
    bool isVertIce = abs(rawN.y) < 0.5;
    bool adjIsWater = isVertIce && isVoxelWater(camRelPos + rawN * 0.25, false);
    bool horizFarWaterFallback = (!isVertIce && rawN.y > 0.5 && !isUnderwater)
            && (bgDepth >= 0.999999 || ((camRelPos.y - 1.0) - bgCamRel.y > 1.2));
    bool waterBelow = isVertIce
            ? isVoxelWater(camRelPos - rawN * 0.5 - vec3(0.0, 1.0, 0.0), false)
            : isVoxelWater(camRelPos - vec3(0.0, 1.5, 0.0), horizFarWaterFallback);

    float submergedMask = 0.0;
    vec3 subWaterAtten = vec3(1.0);
    if (isVertIce && !isUnderwater && adjIsWater) {
        bool adjAboveIsWater = isVoxelWater(camRelPos + rawN * 0.25 + vec3(0.0, 1.0, 0.0), false);
        float localFracY = fract(worldPos.y);
        submergedMask = adjAboveIsWater ? 1.0 : (1.0 - smoothstep(0.870, 0.8889, localFracY));
        if (submergedMask > 0.001) {
            float subVertDepth = adjAboveIsWater ? (1.8889 - localFracY) : max(0.8889 - localFracY, 0.0);
            float submergedDepth = subVertDepth + subVertDepth / max(V.y, 0.35);
            subWaterAtten = mix(vec3(1.0), exp(-WATER_SIGMA_T * max(submergedDepth, 0.5)), submergedMask);
        }
    }

    f16vec3 iceExt = clamp(
        f16vec3(1.10hf) - f16vec3(texLin) * 0.62hf,
        isVertIce ? f16vec3(0.85hf) : f16vec3(0.50hf),
        f16vec3(1.05hf)
    );
    f16vec3 preAbsGelTrans;
    if (waterBelow && !isUnderwater && !isVertIce) {
        float iceThick = clamp(1.0 / max(ndotv, 0.55), 1.0, 1.82);
        // Translucent glacial scattering (#2): lower preAbsGelTrans cap (0.40 -> 0.28) softens hard-shadowed seabed punch-through.
        preAbsGelTrans = min(f16vec3(exp(-vec3(iceExt) * iceThick)), f16vec3(0.28hf));
    } else {
        float iceThick = isVertIce ? clamp(thickness * 0.95, 1.8, 2.8) : clamp(thickness * 0.85, 0.85, 1.85);
        preAbsGelTrans = min(f16vec3(exp(-vec3(iceExt) * iceThick)), isVertIce ? f16vec3(0.12hf) : f16vec3(0.15hf));
        if (isVertIce && isUnderwater) {
            // Underwater vertical ice faces look into air/unloaded horizon above water; damp transmission further.
            preAbsGelTrans *= 0.45hf;
        }
    }

    f16vec3 gelTrans = preAbsGelTrans;
    vec3 underIceWaterInscatter = vec3(0.0);
    float waterColWeight = 1.0 - submergedMask;
    if (waterBelow && !isUnderwater && waterColWeight > 0.001) {
        float subWaterDepth = (bgDepth < 0.999999) ? max((camRelPos.y - 1.0) - bgCamRel.y, 0.0) : 24.0;
        float waterPath = (bgDepth < 0.999999) ? max(thickness - 1.0 / max(ndotv, 0.25), 0.0) : 24.0;
        float dayFactorIce = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        // Match MAT_WATER downLitShare guard (#2) so underwater emitters/block-lit seabeds are not double-attenuated.
        vec3 iceBgRaw = max(
                texelFetch(HdrOpaqueBg, clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(textureSize(HdrOpaqueBg, 0), ivec2(1)) - 1), 0).rgb
                - frontBf - surfFog.rgb,
                vec3(0.0));
        float iceBedLum = dot(iceBgRaw, vec3(0.2126, 0.7152, 0.0722));
        float iceOutdoorEyeW = (dimMode == 0) ? smoothstep(0.45, 0.85, eyeSkyLight) : 0.0;
        float iceSunLuma = dot(SunColorAndElev.rgb, vec3(0.2126, 0.7152, 0.0722)) * max(sunDir.y, 0.0);
        float iceLocalLitLum = dot(blockIrr, vec3(0.2126, 0.7152, 0.0722));
        float iceOutdoorDownCap = max(iceSunLuma + 0.35 * dayFactorIce, mix(0.15, 1.2, dayFactorIce));
        float iceDownSkyGate = (dimMode == 0) ? smoothstep(0.0, 0.08, max(skyLight, iceOutdoorEyeW)) : 0.0;
        float iceDownSunSkyCap = (iceDownSkyGate > 0.001)
                ? (max(iceOutdoorDownCap - iceLocalLitLum, 0.0) * iceDownSkyGate)
                : 0.0;
        float iceDownLitShare = (dimMode == 0 && iceBedLum > 1e-5 && iceDownSunSkyCap > 1e-5)
                ? clamp(iceDownSunSkyCap / max(iceBedLum, iceDownSunSkyCap), 0.0, 1.0)
                : 0.0;
        vec3 downTrans = mix(vec3(1.0), exp(-WATER_SIGMA_T * subWaterDepth), iceDownLitShare);
        vec3 viewTrans = exp(-WATER_SIGMA_T * waterPath);
        vec3 waterTrans = (bgDepth < 0.999999) ? (downTrans * viewTrans) : vec3(0.0);
        vec3 viewTransEff = (bgDepth < 0.999999) ? viewTrans : vec3(0.0);
        float iceSkyCurve = curveSkyLight(skyLight);
        float iceIndirectLit = (dimMode == 0)
                ? clamp(max(dot(ircIrr, vec3(0.2126, 0.7152, 0.0722)) - 0.012, 0.0) * 1.4, 0.0, 0.75)
                : 0.0;
        float iceZenithLum = (dimMode == 0 && iceSkyCurve > 0.001)
                ? dot(sampleSkyCloudEnv(vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722))
                : 0.0;
        float iceNightScale = clamp(iceZenithLum * 10.0, 0.075, 0.18);
        float iceScatterDayScale = mix(iceNightScale, 1.0, dayFactorIce);
        float iceScatterAmb = 0.036 * max(iceScatterDayScale * iceSkyCurve, iceIndirectLit * 0.35);
        float iceScatterSun = 0.048 * max(dot(-V, sunDir), 0.0) * sunVis * mix(0.25, 1.0, dayFactorIce) * iceScatterDayScale * iceSkyCurve;
        vec3 iceWaterScatter = vec3(0.035, 0.26, 0.48) * (iceScatterAmb + iceScatterSun)
                + vec3(0.04, 0.26, 0.45) * (blockIrr * 0.22);
        if (dimMode == 0 && iceSkyCurve > 0.001 && skyLight > 0.02) {
            iceWaterScatter += vec3(0.035, 0.16, 0.30) * (0.0022 * iceSkyCurve * (1.0 - dayFactorIce));
        }
        if (dimMode == 0 && sunVis > 0.001) {
            iceWaterScatter += vec3(0.04, 0.26, 0.45) * (SunColorAndElev.rgb * (0.045 * max(sunDir.y, 0.0) * sunVis * iceSkyCurve));
        }
        underIceWaterInscatter = vec3(preAbsGelTrans) * (vec3(1.0) - viewTransEff) * iceWaterScatter * waterColWeight;
        gelTrans = preAbsGelTrans * f16vec3(mix(vec3(1.0), waterTrans, waterColWeight));
    }
    if (submergedMask > 0.001) {
        gelTrans *= f16vec3(subWaterAtten);
    }

    // Smooth Fresnel-ramped Hi-Z SSR + shaded RT reflection fallback (#3/#4/#5):
    // eliminates the binary iceRoughF > 0.10 player-attached ring and dark ircIrr * 0.30 silhouette cliff.
    // Submerged ice-water interface has near-zero Fresnel (n_ice=1.309 vs n_water=1.333 -> F0~8e-5).
    float iceRoughF = (surfF0Scalar + (max(1.0 - surfRough, surfF0Scalar) - surfF0Scalar) * fresnelPow5(ndotv))
            * (1.0 - submergedMask);
    float reflTraceWeight = smoothstep(0.02, 0.12, iceRoughF);
    vec3 iceSkyRefl = skyRefl;
    if (!gl_HelperInvocation && !isUnderwater && reflTraceWeight > 0.001) {
        vec4 iceSsr = vec4(0.0);
        if (surfDist < 72.0) {
            int iceSsrSteps = (surfDist > 36.0) ? 14 : 20;
            iceSsr = traceWaterSSRHiZ(HizDepth, GDepth, HdrOpaqueBg, MVP, InvCurrMVP,
                    camRelPos + N * 0.03, reflDir, surfDist, gl_FragCoord.xy, uv, TranslucentRenderSize4.xy, iceSsrSteps);
            iceSsr.a *= (1.0 - smoothstep(52.0, 72.0, surfDist));
        }
        vec3 iceHitShade = iceSsr.rgb;
        float iceHitWeight = iceSsr.a;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if (iceSsr.a < 0.98) {
            uint iceRtFlags = uint(TranslucentTlasOffset4.w + 0.5);
            if ((iceRtFlags & RT_FLAG_ACTIVE) != 0u) {
                float iceCamPull = clamp(0.008 + surfDist * 0.00025, 0.008, 0.08);
                float iceNormBias = clamp(0.02 + surfDist * 0.00025, 0.02, 0.08);
                vec3 iceReflOrigTlas = camRelPos + N * iceNormBias + V * iceCamPull + TranslucentTlasOffset4.xyz;
                float rtMaxDistIce = (VoxelOriginMod.w > 1.0) ? min(VoxelOriginMod.w, 128.0) : 128.0;
                float iceHitT;
                if (rtTraceClosestOpaque(iceReflOrigTlas, reflDir, 0.06, rtMaxDistIce,
                        RT_MASK_SOLID | RT_MASK_LEAVES, iceHitT)) {
                    vec3 hitCamRel = camRelPos + N * iceNormBias + V * iceCamPull + reflDir * iceHitT;
                    vec3 hitWin = hitCamRel + VoxelCamOffset.xyz;
                    float hitSkyGate = (dimMode == 0) ? evalSkyGate(skyLight) : 0.0;
                    vec3 hitSkyHemi = (hitSkyGate > 0.001)
                            ? (sampleSkyCloudEnv(vec3(0.0, 0.45, 0.0)) * (0.42 * hitSkyGate))
                            : vec3(0.0);
                    vec3 rtShade;
                    if (all(greaterThanEqual(hitWin, vec3(0.5))) && all(lessThan(hitWin, vec3(127.5)))) {
                        vec3 insideWin = clamp(hitWin + reflDir * 0.08, vec3(0.0), vec3(127.999));
                        ivec3 tc = (ivec3(floor(insideWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                        uint hitOcc = texelFetch(VoxelOccupancy, tc, 0).r;
                        if (hitOcc == 0u) {
                            insideWin = clamp(hitWin + reflDir * 0.25, vec3(0.0), vec3(127.999));
                            tc = (ivec3(floor(insideWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                            hitOcc = texelFetch(VoxelOccupancy, tc, 0).r;
                        }
                        vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                        vec3 hitAlb = srgbToLinear(ae.rgb);
                        uint hitVtype = hitOcc >> 28u;
                        vec3 cellRel = insideWin - (floor(insideWin) + 0.5);
                        vec3 absRel = abs(cellRel);
                        vec3 hitN = (absRel.x >= absRel.y && absRel.x >= absRel.z)
                                ? vec3(cellRel.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0)
                                : ((absRel.y >= absRel.z)
                                    ? vec3(0.0, cellRel.y >= 0.0 ? 1.0 : -1.0, 0.0)
                                    : vec3(0.0, 0.0, cellRel.z >= 0.0 ? 1.0 : -1.0));
                        if (dot(hitN, -reflDir) < 0.0) hitN = -hitN;
                        vec3 hitIrc = hitSkyHemi;
                        if ((iceRtFlags & RT_FLAG_SHARC_ACTIVE) != 0u) {
                            vec3 sRad;
                            float sConf;
                            if (sharcQuery(
                                    ivec3(round(TranslucentTlasAnchor4.xyz)),
                                    hitCamRel + TranslucentTlasOffset4.xyz,
                                    hitN,
                                    length(hitCamRel),
                                    uint(round(TranslucentTlasAnchor4.w)) & SHARC_FRAME_MASK,
                                    sRad, sConf)) {
                                hitIrc = max(sRad, hitSkyHemi * 0.55);
                            }
                        } else if (dimMode == 0 && skyLight <= 0.65) {
                            vec4 iv = texture(InIrc, (hitWin + VoxelOriginMod.xyz) / 128.0);
                            hitIrc = (iv.a > 0.005) ? (iv.rgb / iv.a) : vec3(0.0);
                        }
                        vec3 hitSun = vec3(0.0);
                        if (hasDirectSun && hitSkyGate > 0.001) {
                            float ndotl = (hitVtype == 2u)
                                    ? (max(dot(hitN, sunDir), 0.0) * 0.72 + max(-dot(hitN, sunDir), 0.0) * 0.28)
                                    : max(dot(hitN, sunDir), 0.0);
                            if (ndotl > 0.0) {
                                bool inNearCsm = ((iceRtFlags & RT_FLAG_FULL_SUN) == 0u)
                                        && (max(abs(hitCamRel.x), abs(hitCamRel.z)) < 60.0)
                                        && (abs(hitCamRel.y) < 96.0);
                                float vis = inNearCsm
                                        ? isPointLitInShadowMap(ShadowMap, ShadowVP, dimMode, 1.0, hitCamRel, hitN, skyLight, false)
                                        : hitSkyGate;
                                if (vis > 0.001 && CloudShadowBounds.w > 0.5) {
                                    vis *= sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds);
                                }
                                hitSun = SunColorAndElev.rgb * (ndotl * vis);
                            }
                        }
                        float hitEmit = isVoxelEmissiveFaceLit(hitOcc, hitN) ? ae.a : 0.0;
                        rtShade = hitAlb * (hitIrc + hitSun) + hitAlb * (hitEmit * HYBRID_EMISSIVE_RADIANCE_SCALE);
                    } else {
                        // Distant cliff/snowbank/tree hit beyond 128^3: smooth hazy terrain reflection (0% cave leak).
                        float distHaze = smoothstep(48.0, rtMaxDistIce, iceHitT);
                        vec3 distTerrain = vec3(0.24, 0.28, 0.30) * (hitSkyHemi + (hasDirectSun ? (SunColorAndElev.rgb * (0.35 * hitSkyGate * cachedBsmTrans)) : vec3(0.0)));
                        rtShade = mix(max(distTerrain, ircIrr * 0.35), skyRefl * 0.75, distHaze);
                    }
                    float rtDistFade = 1.0 - smoothstep(rtMaxDistIce * 0.65, rtMaxDistIce, iceHitT);
                    iceHitShade = mix(rtShade, iceSsr.rgb, iceSsr.a);
                    iceHitWeight = mix(rtDistFade, 1.0, iceSsr.a);
                }
            }
        }
#endif
        float roughReflMix = clamp(1.0 - surfRough * 0.55, 0.60, 0.95);
        iceSkyRefl = mix(skyRefl, iceHitShade, reflTraceWeight * iceHitWeight * roughReflMix);
    }
    f16vec3 effTrans = gelTrans * float16_t(1.0 - iceRoughF);
    f16vec3 oneMinusEff = f16vec3(1.0hf) - effTrans;
    float preTransLuma = dot(vec3(preAbsGelTrans), vec3(0.2126, 0.7152, 0.0722));
    float gelDiffWeight = clamp(1.0 - preTransLuma * 0.85, 0.55, 1.0);
    vec3 iceAlbedo = mix(texLin, texLin * vec3(0.86, 0.94, 1.04), 0.15);
    float iceBacklitSun = pow(clamp(dot(V, -sunDir), 0.0, 1.0), 4.0) * mix(0.45, 1.0, smoothstep(0.05, 0.35, ndotv));
    vec3 iceFrostScatter = iceAlbedo * (blockIrr * 0.16 + SunColorAndElev.rgb * sunColorTint * (iceBacklitSun * 0.18 * sunVis));
    vec3 iceSubmergedAtten = subWaterAtten * mix(1.0, 0.45, submergedMask);
    vec3 gelDiffuse = ((iceAlbedo * gelDiffWeight * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.0025)) * 0.48 + iceFrostScatter) * iceSubmergedAtten
            + underIceWaterInscatter * subWaterAtten) * (1.0 - iceRoughF);
    vec3 iceGlints = (directSunGlint + dynGlassGlint) * (1.0 - submergedMask);
    vec3 uwIceFog = (isUnderwater && dimMode == 0 && fogMode < 2)
            ? (sampleBlockFogHalfDepthAware(uv, uwDist, true) * clamp(uwDist / 16.0, 0.0, 1.0))
            : vec3(0.0);
    vec3 apLit = ((gelDiffuse + iceSkyRefl * iceRoughF + iceGlints + translucentLabEmit) * uwAbs) * apTrans + apScatter * vec3(oneMinusEff);
    vec3 add = apLit * surfFogTrans + (surfFog.rgb + max(frontBf, uwIceFog)) * vec3(oneMinusEff);
    f16vec3 M = mix(f16vec3(1.0hf), effTrans, float16_t(fadeFactor));
    vec3 safeM = sanitizeMul(vec3(M));
    vec3 outAdd = add * (fadeFactor * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - vec3(M)));
    float outReact = clamp(0.54 * fadeFactor * farFade, 0.0, 1.0);
    if (hasFgCloud) {
        vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - safeM);
        outAdd = outAdd * fgT + fgComp;
        outReact *= fgT;
    }
    emitTranslucentOutput(outAdd, outReact, safeM);
#endif
}
