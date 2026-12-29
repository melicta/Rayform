#version 460
#extension GL_GOOGLE_include_directive : enable
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
#extension GL_EXT_ray_tracing_position_fetch : require
#endif
layout (binding = 17) uniform accelerationStructureEXT tlas;
#define RT_META_BINDING 18
#endif

#include "hybrid/rt_common.glsl"
#include "hybrid/rt_hit_fetch.glsl"
#include "hybrid/common.glsl"
#include "hybrid/voxel_geom.glsl"
#include "hybrid/light_common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/atmosphere_physical.glsl"
#include "hybrid/clouds_common.glsl"
#include "hybrid/translucent_water_waves.glsl"
#include "hybrid/translucent_water_optics.glsl"
#define RAIN_RIPPLE_READ_BINDING 19
#include "hybrid/rain_ripples.glsl"
#define HYBRID_DYN_LIGHTS_BINDING 23
#include "hybrid/entity_lighting.glsl"

struct EmissiveLight {
    vec4 posAndRadius;
    vec4 colorAndPower;
};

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
    vec4 TranslucentEnvMeta4;   // x = dimMode (0=OW,1=Nether,2=End), y = fogMode, z = hasSkyLight, w = renderDistBlocks
    vec4 TranslucentBlockFog4;  // xyz = blockFogAnchor, w = calibration (0 when inactive)
    vec4 TranslucentTlasOffset4;// xyz = tlasCamOffset, w = float(rtFlags)
    vec4 TranslucentRainRipple4;// x = rainLevel, y = rippleGridActive, zw = visualSunDir.xz
    mat4 CloudShadowVP;
    vec4 CloudShadowBounds;     // x = originX, y = originZ, z = halfExtent, w = active
    vec4 TranslucentCloudMeta4; // x = cloudsEnabled, y = camWorldY, zw = jitterUvOffset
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
layout (binding = 20) uniform sampler2D SkyCloudEnvLUT;
layout (binding = 21) uniform sampler3D AerialPerspectiveLUT;
layout (binding = 22) uniform sampler2D BeerShadowMap;
layout (binding = 24) uniform sampler2D CloudResolved;
layout (binding = 25) uniform sampler2D CloudMeta;

layout (binding = 9, std430) readonly buffer EmissiveLightsBuf {
    EmissiveLight lights[];
};

layout (binding = 10, std430) readonly buffer LightGridBuf {
    uint cells[];
};

layout (location = 0) in vec4 vertexColor;
layout (location = 1) in vec2 texCoord0;
layout (location = 2) in vec3 worldNormal;
layout (location = 3) in vec3 camRelPos;
layout (location = 4) in flat uint materialAttr;
layout (location = 5) in float skyLightNorm;
layout (location = 6) in flat float fadeFactor;

layout (location = 0, index = 0) out vec4 outHdrAdd;
layout (location = 0, index = 1) out vec4 outHdrMul;

const uint MAT_WATER = 3u;
const uint MAT_EMISSIVE = 4u;
const uint MAT_STAINED_GLASS = 6u;
const uint MAT_TRANSLUCENT_GEL = 7u;
const uint MAT_SLIME = 9u;
const uint MAT_HONEY = 10u;

const float HDR_CLAMP_MAX = 60000.0;

vec3 getEnvFogLinear() {
    return pow(clamp(TranslucentEnvFog4.rgb, vec3(0.0), vec3(1.0)), vec3(2.2));
}

bool isVoxelWater(vec3 posCamRel, bool fallbackUnderwater) {
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return fallbackUnderwater;
    }
    ivec3 tc = (ivec3(floor(p)) + ivec3(VoxelOriginMod.xyz)) & 127;
    return isVoxelWaterOcc(texelFetch(VoxelOccupancy, tc, 0).r);
}

// Verifies whether a 3D air sample inside the 128^3 voxel window has an unobstructed ceiling above it
// (strictly 0.0 under any solid/partial cave roof; returns 1.0 outside the 128^3 voxel window).
float evalTranslucentVoxelAirSkyOpen(vec3 posCamRel) {
    vec3 p = posCamRel + VoxelCamOffset.xyz;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(128.0)))) {
        return 1.0;
    }
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    int vx = int(floor(p.x));
    int vy0 = int(floor(p.y));
    int vz = int(floor(p.z));
    for (int dy = 1; dy <= 56; dy += (dy < 24 ? 1 : 2)) {
        int vy = vy0 + dy;
        if (vy >= 128) {
            break;
        }
        ivec3 tc = (ivec3(vx, vy, vz) + originMod) & 127;
        uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
        if (occ != 0u) {
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return 0.0;
            }
        }
    }
    return 1.0;
}

float evalTranslucentVoxelPathSkyOpen(vec3 rayDir, float dist) {
    vec3 midAir = rayDir * min(dist * 0.5, 48.0);
    float midOpen = evalTranslucentVoxelAirSkyOpen(midAir);
    if (midOpen <= 0.5) {
        return 0.0;
    }
    vec3 nearSurfAir = rayDir * max(min(dist - 1.5, 56.0), 1.0);
    return evalTranslucentVoxelAirSkyOpen(nearSurfAir);
}

vec3 sampleIrcAir(vec3 posCamRel, vec3 N);

// 24-step 3D voxel DDA / adaptive-range RT reflection fallback when SSR misses; skips startVoxel
// unconditionally to prevent self-hits on waterlogged partial blocks (vtype 5/6/8).
vec3 traceWaterVoxelRefl(vec3 originCamRel, vec3 R, float dayFactor, float skyLight, float surfDist, float maxRtDist, out float voxelSkyVis) {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        float origDist = length(originCamRel);
        vec3 toCam = -originCamRel / max(origDist, 1e-4);
        vec3 rtOrigCamRel = originCamRel + toCam * 0.015;
        vec3 originTlas = rtOrigCamRel + TranslucentTlasOffset4.xyz;
        RtHitInfo hit;
        if (rtTraceDetailedOpaque(originTlas, R, 0.005, maxRtDist,
                RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY, hit)) {
            voxelSkyVis = 0.0;
            vec3 hitCamRel = rtOrigCamRel + R * hit.hitT;
            vec3 hitWin = hitCamRel + VoxelCamOffset.xyz;
            float amb = 0.055 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.008;
            if (rtIsEntityHit(hit.customIndex)) {
                vec3 entAlb;
                float entEmit;
                bool entGlossy;
                rtUnpackEntityPart(hit.customIndex, entAlb, entEmit, entGlossy);
                vec3 irc = sampleIrcAir(hitCamRel, hit.normal);
                vec3 entSun = vec3(0.0);
                if (TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.15) {
                    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
                    float ndotl = max(dot(hit.normal, sunDir), 0.0);
                    if (ndotl > 0.0) {
                        if (surfDist > 40.0) {
                            float approxVis = smoothstep(0.15, 0.75, skyLight) * 0.75;
                            if (approxVis > 0.001) {
                                float bsm = (CloudShadowBounds.w > 0.5)
                                        ? sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds)
                                        : 1.0;
                                entSun = SunColorAndElev.rgb * (ndotl * 0.55 * approxVis * bsm);
                            }
                        } else if (!rtIsOccludedOpaque(
                                originTlas + R * hit.hitT + hit.normal * 0.06,
                                sunDir, 0.02, 384.0, RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY)) {
                            float bsm = (CloudShadowBounds.w > 0.5)
                                    ? sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds)
                                    : 1.0;
                            entSun = SunColorAndElev.rgb * (ndotl * 0.55 * bsm);
                        }
                    }
                }
                vec3 entDyn = evalDynamicLightsDiffuseMax(hitCamRel, hit.normal, 8u, 4u) * 0.65;
                return entAlb * (amb + irc * 0.85 + entSun + entDyn) + entAlb * entEmit;
            }
            if (all(greaterThanEqual(hitWin, vec3(0.5))) && all(lessThan(hitWin, vec3(127.5)))) {
                vec3 sampleBlockWin = clamp(hitWin - hit.normal * 0.08, vec3(0.0), vec3(127.999));
                ivec3 tc = (ivec3(floor(sampleBlockWin)) + ivec3(VoxelOriginMod.xyz)) & 127;
                vec4 ae = texelFetch(VoxelAlbedoEmit, tc, 0);
                vec3 irc = sampleIrcAir(hitCamRel, hit.normal);
                vec3 dynHit = evalDynamicLightsDiffuseMax(hitCamRel, hit.normal, 1u, 4u) * 0.65;
                return ae.rgb * (amb + irc * 0.85 + dynHit) + ae.rgb * (ae.a * 1.4);
            }
            // Distant off-screen terrain (> +-64m): fetch atlas color & emission via BDA metadata table.
            vec3 distAlb = vec3(0.28, 0.34, 0.42);
            float distEmit = 0.0;
            uint distMatId = 1u;
            rtSampleDistantSurface(hit, Sampler0, distAlb, distEmit, distMatId);
            vec3 distSun = vec3(0.0);
            if (TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.15) {
                vec3 sunDir = normalize(TranslucentSunDir4.xyz);
                float ndotl = (hit.layer == 1u)
                    ? (max(dot(hit.normal, sunDir), 0.0) * 0.80 + max(-dot(hit.normal, sunDir), 0.0) * 0.18)
                    : max(dot(hit.normal, sunDir), 0.0);
                if (ndotl > 0.0) {
                    if (surfDist > 40.0) {
                        float approxVis = smoothstep(0.15, 0.75, skyLight) * 0.78;
                        if (approxVis > 0.001) {
                            float bsm = (CloudShadowBounds.w > 0.5)
                                    ? sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, hitCamRel, CloudShadowBounds)
                                    : 1.0;
                            distSun = SunColorAndElev.rgb * (ndotl * 0.45 * approxVis * bsm);
                        }
                    } else if (!rtIsOccludedOpaque(originTlas + R * hit.hitT + hit.normal * 0.10,
                            sunDir, 0.01, 384.0, RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY)) {
                        distSun = SunColorAndElev.rgb * (ndotl * 0.45);
                    }
                }
            }
            return distAlb * (amb + distSun) + distAlb * (distEmit * 1.4);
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
                    voxelSkyVis = 0.0;
                    vec3 hitCamRel = originCamRel + R * hitT;
                    vec3 irc = sampleIrcAir(hitCamRel, hitN);
                    vec3 dynHit = evalDynamicLightsDiffuseMax(hitCamRel, hitN, 1u, 4u) * 0.65;
                    float amb = 0.045 * mix(0.12, 1.0, dayFactor) * smoothstep(0.0, 0.45, skyLight) + 0.006;
                    return ae.rgb * (amb + irc * 0.85 + dynHit) + ae.rgb * (ae.a * 1.4);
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

// Fast 28-step 3D voxel DDA visibility check for water LightGrid specular glints.
float traceWaterVoxelVis(vec3 startCamRel, vec3 targetCamRel) {
    vec3 delta = targetCamRel - startCamRel;
    float totalDist = length(delta);
    if (totalDist <= 0.2) return 1.0;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        float origDist = length(startCamRel);
        vec3 toCam = -startCamRel / max(origDist, 1e-4);
        vec3 rtOrigCamRel = startCamRel + toCam * 0.015;
        vec3 rayDelta = targetCamRel - rtOrigCamRel;
        float rayDist = length(rayDelta);
        if (rayDist <= 0.15) return 1.0;
        vec3 dir = rayDelta / rayDist;
        vec3 originWin = rtOrigCamRel + VoxelCamOffset.xyz;
        vec3 targetWin = targetCamRel + VoxelCamOffset.xyz;
        float tMax = rtClipTMaxToTargetVoxel(originWin, dir, targetWin, rayDist - 0.05);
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
    ivec3 targetVoxel = ivec3(floor(targetCamRel + VoxelCamOffset.xyz));
    float targetDist = totalDist - 0.1;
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

// 6-step voxel water-thickness probe for vertical waterfall columns (uses water bit 0).
float probeWaterfallThickness(vec3 posCamRel, vec3 V) {
    float thick = 0.0;
    ivec3 originMod = ivec3(VoxelOriginMod.xyz);
    for (int k = 0; k < 6; ++k) {
        vec3 sp = posCamRel - V * (0.35 + float(k)) + VoxelCamOffset.xyz;
        if (any(lessThan(sp, vec3(0.0))) || any(greaterThanEqual(sp, vec3(128.0)))) { thick += 0.8; break; }
        if (isVoxelWaterOcc(texelFetch(VoxelOccupancy, (ivec3(floor(sp)) + originMod) & 127, 0).r)) thick += 1.0;
        else break;
    }
    return max(thick, 0.45);
}

vec3 evalTranslucentDynamicLightsSpecularMax(vec3 camRelPos, vec3 N, vec3 V, float roughness, vec3 F0, uint maxLights) {
    uint cnt = min(dynLights.meta.x, min(maxLights, 32u));
    if (cnt == 0u) {
        return vec3(0.0);
    }
    float NdotV = max(dot(N, V), 1e-4);
    float r = clamp(roughness, 0.04, 1.0);
    float a = r * r;
    float a2 = a * a;
    float k = ((r + 1.0) * (r + 1.0)) * 0.125;
    float denomV = NdotV * (1.0 - k) + k;

    vec3 accum = vec3(0.0);
    for (uint i = 0u; i < cnt; ++i) {
        DynamicLight dl = dynLights.lights[i];
        vec3 toL = dl.posCamRelAndRadius.xyz - camRelPos;
        float dist2 = dot(toL, toL);
        float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
        if (atten <= 0.0) {
            continue;
        }
        vec3 L = toL * inversesqrt(max(dist2, 1e-6));
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL <= 0.0) {
            continue;
        }
        vec3 hRaw = V + L;
        float hLen2 = dot(hRaw, hRaw);
        if (hLen2 <= 1e-8) {
            continue;
        }
        vec3 H = hRaw * inversesqrt(hLen2);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);

        float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
        float D = a2 / max(3.14159265 * dDenom * dDenom, 1e-5);
        float denomL = NdotL * (1.0 - k) + k;
        float visNdotL = NdotL / max(4.0 * denomV * denomL, 1e-5);

        float c = clamp(1.0 - VdotH, 0.0, 1.0);
        float c2 = c * c;
        vec3 F = F0 + (vec3(1.0) - F0) * (c2 * c2 * c);
        float specScalar = clamp(D * visNdotL, 0.0, 12.0);
        accum += dl.colorAndPower.rgb * (dl.colorAndPower.w * atten * specScalar) * F;
    }
    return accum;
}

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
float evalTranslucentRtSunWithFade(
    vec3 posCamRel, vec3 rtOrigTlas, vec3 sunDir,
    float rtMaxDist, float rtSunTMax, uint rtFlags, float fallback, out vec3 outColorTint
) {
    outColorTint = vec3(1.0);
    float rXZ = length(posCamRel.xz);
    if (rXZ >= rtMaxDist) {
        return fallback;
    }
    float rtVis = rtEvalSunShadowTuring(
        VoxelOccupancy, VoxelAlbedoEmit, rtOrigTlas, sunDir, 0.002, rtSunTMax, rtFlags,
        VoxelCamOffset.xyz, TranslucentTlasOffset4.xyz, ivec3(VoxelOriginMod.xyz), outColorTint);
    float edgeFade = smoothstep(max(rtMaxDist - 40.0, 0.0), rtMaxDist, rXZ);
    if (edgeFade > 0.001) {
        outColorTint = mix(outColorTint, vec3(1.0), edgeFade);
    }
    return mix(rtVis, fallback, edgeFade);
}
#endif

float evalSunShadow(vec3 posCamRel, vec3 N, float skyLight, out vec3 colorTint) {
    colorTint = vec3(1.0);
    if (TranslucentEnvMeta4.z < 0.5) return 0.0;
    if (skyLight <= 0.01) return 0.0;
    if (dot(SunColorAndElev.rgb, vec3(1.0)) <= 0.001) return 0.0;
    float fallback = (skyLight <= 0.01) ? 0.0 : smoothstep(0.08, 0.65, skyLight);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    uint rtFlags = uint(TranslucentTlasOffset4.w + 0.5);
    float rtMaxDist = (VoxelOriginMod.w > 1.0) ? VoxelOriginMod.w : 256.0;
    float rtSunTMax = max(256.0, rtMaxDist * 1.5);
    vec3 sunDir = normalize(TranslucentSunDir4.xyz);
    vec3 rtBiasDir = (dot(N, sunDir) >= 0.0) ? N : sunDir;
    vec3 rtOrigTlas = posCamRel + rtBiasDir * 0.04 + TranslucentTlasOffset4.xyz;
    if ((rtFlags & RT_FLAG_FULL_SUN) != 0u) {
        return evalTranslucentRtSunWithFade(
            posCamRel, rtOrigTlas, sunDir, rtMaxDist, rtSunTMax, rtFlags, fallback, colorTint);
    }
#endif
    vec4 sc = ShadowVP * vec4(posCamRel + N * 0.05, 1.0);
    vec3 ndc = sc.xyz / sc.w;
    float edgeDist = max(abs(ndc.x), abs(ndc.y));
    if (edgeDist >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
            return evalTranslucentRtSunWithFade(
                posCamRel, rtOrigTlas, sunDir, rtMaxDist, rtSunTMax, rtFlags, fallback, colorTint);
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
    if ((rtFlags & RT_FLAG_ACTIVE) != 0u) {
        bool hasGlassTint = false;
        float borderTarget = vis;
        if (borderBlend > 0.001) {
            vec3 borderTint;
            borderTarget = evalTranslucentRtSunWithFade(
                posCamRel, rtOrigTlas, sunDir, rtMaxDist, rtSunTMax, rtFlags, fallback, borderTint);
            if (borderTarget > 0.001) {
                colorTint = borderTint;
                hasGlassTint = true;
            }
        }
        if (borderBlend < 0.999 && vis > 0.01 && (rtFlags & RT_FLAG_HAS_ENTITIES) != 0u && length(posCamRel) < 72.0
                && rtIsEntityOccluded(rtOrigTlas, sunDir, 0.02, 96.0)) {
            vis = 0.0;
        }
        if (!hasGlassTint && vis > 0.01 && (rtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) {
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
        if (TranslucentRenderSize4.z > 0.5 && vis > 0.01) {
            colorTint = mix(texture(ColoredShadowMap, suv).rgb, vec3(1.0), borderBlend);
        }
    }
    return vis;
}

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

vec3 evalLightGrid(vec3 posCamRel, vec3 N, bool wrapDiffuse) {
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
        vec3 toL = (l.posAndRadius.xyz - LightGridCamOffset.xyz) - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        float rawNdotL = dot(N, L);
        float ndotl = wrapDiffuse ? clamp((rawNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawNdotL, 0.0);
        if (ndotl <= 0.0) continue;
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) continue;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        accum += l.colorAndPower.rgb * (l.colorAndPower.w * 0.28 * ndotl * win * win * dirW / max(dist2, 0.5));
    }
    return accum * ((count > 4u) ? (float(count) * 0.25) : 1.0);
}

vec3 evalWaterLightGridSpec(vec3 posCamRel, vec3 rawN, vec3 Nw, vec3 V, float ssrAlpha, float surfDist, float roughness) {
    if (surfDist > 40.0) return vec3(0.0);
    int totalLights;
    uint count;
    uint cellBase = getLightGridCellBase(posCamRel, totalLights, count);
    if (count == 0u) return vec3(0.0);
    vec3 accum = vec3(0.0);
    uint checks = min(count, 2u);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((i == 0u) ? 0u : (count >> 1u))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - LightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.25));
        vec3 L = toL / dist;
        if (dot(Nw, L) <= 0.0) continue;
        float dirW = evalDirectionalEmitterWeight(l.posAndRadius.xyz, -L);
        if (dirW <= 0.001) continue;
        float ggx = evalWaterSunGGX(Nw, V, L, roughness);
        if (ggx <= 0.001) continue;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        vec3 rawContrib = l.colorAndPower.rgb * (l.colorAndPower.w * dirW * win * win * min(ggx, 8.0) * 0.065 / (dist2 + 0.65));
        if (max(rawContrib.r, max(rawContrib.g, rawContrib.b)) < 0.025) continue;
        float vis = traceWaterVoxelVis(posCamRel + rawN * 0.08, lPosCamRel);
        if (vis <= 0.001) continue;
        accum += rawContrib * vis;
    }
    return accum * (((count > 2u) ? min(float(count) * 0.5, 2.5) : 1.0) * (1.0 - ssrAlpha * 0.85));
}

// Return zero outside the 128^3 IRC volume instead of clamping to the boundary (>64m leak fix).
vec3 sampleIrcAir(vec3 posCamRel, vec3 N) {
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) return vec3(0.0);
    vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}

vec3 evalOpenSkyIrcFallback(float skyLight, int dimMode, vec3 envFogLin) {
    if (dimMode == 1) {
        return getDimBackdrop(1, envFogLin) * 0.30;
    }
    if (dimMode == 2) {
        return getDimBackdrop(2, envFogLin) * 0.25;
    }
    float sg = evalSkyGate(skyLight);
    if (sg <= 0.001) return vec3(0.0);
    float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
    // Matches irc_update.comp open-sky hemisphere average (strictly 0.0 in sealed caves).
    return mix(vec3(0.065, 0.095, 0.175), vec3(0.28, 0.40, 0.62), dayFactor) * (0.55 * sg);
}

// Alpha-blended IRC lookup for non-water translucents (ice/glass/slime/honey):
// eliminates the 1-pixel step-function cliff across 4x4x4 culled IRC brick boundaries.
vec3 sampleIrcAirSmooth(vec3 posCamRel, vec3 N, float skyLight, int dimMode, vec3 envFogLin) {
    vec3 skyAmb = evalOpenSkyIrcFallback(skyLight, dimMode, envFogLin);
    vec3 winPos = posCamRel + VoxelCamOffset.xyz + N * 0.65;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) return skyAmb;
    vec4 val = texture(InIrc, (winPos + VoxelOriginMod.xyz) / 128.0);
    vec3 ircVal = (val.a > 0.02) ? (val.rgb / val.a) : skyAmb;
    return mix(skyAmb, ircVal, smoothstep(0.05, 0.70, val.a));
}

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
    if (dimMode == 0 && fogMode == 0 && !isUnderwater && t < 0.9999) {
        return pow(vec3(max(t, 1e-5)), evalFroxelSpectralExtRatios(TranslucentRainRipple4.x));
    }
    return vec3(t);
}

// Depth-aware 2x2 upsample of BlockFogHalf.
// When allowBeyondRef == false (front block fog on translucent surfaces), applies the Wave 1
// behind-wall guard (s.a <= refDist + 0.75 for scaledSum, never scaling up taps that marched
// past the translucent surface into an interior lava pocket).
vec3 sampleBlockFogHalfDepthAware(vec2 uv, float surfDist, bool allowBeyondRef) {
    vec2 halfSize = vec2(max(textureSize(BlockFogHalf, 0), ivec2(1)));
    vec2 hp = uv * halfSize - 0.5;
    ivec2 base = ivec2(floor(hp));
    vec2 f = hp - vec2(base);
    ivec2 maxTap = ivec2(halfSize) - ivec2(1);
    float refDist = min(surfDist, 32.0);
    vec3 weightedSum = vec3(0.0);
    float wSum = 0.0;
    if (allowBeyondRef) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                vec4 s = texelFetch(BlockFogHalf, clamp(base + ivec2(dx, dy), ivec2(0), maxTap), 0);
                float bl = ((dx == 0) ? (1.0 - f.x) : f.x) * ((dy == 0) ? (1.0 - f.y) : f.y);
                float dw = (s.a + 0.35 >= refDist) ? 1.0 : exp(-(refDist - s.a) * 1.6);
                weightedSum += s.rgb * (bl * dw);
                wSum += bl * dw;
            }
        }
        return (wSum > 1e-4) ? sanitizeRgb(weightedSum / wSum, HDR_CLAMP_MAX) : vec3(0.0);
    }
    vec3 scaledSum = vec3(0.0);
    float scaledWeight = 0.0;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            vec4 s = texelFetch(BlockFogHalf, clamp(base + ivec2(dx, dy), ivec2(0), maxTap), 0);
            float bl = ((dx == 0) ? (1.0 - f.x) : f.x) * ((dy == 0) ? (1.0 - f.y) : f.y);
            float depthDiff = abs(s.a - refDist);
            float dw = (s.a <= refDist + 0.55)
                    ? exp(-depthDiff * 1.15)
                    : exp(-depthDiff * 2.2);
            weightedSum += s.rgb * (bl * dw);
            wSum += bl * dw;
            if (s.a <= refDist + 0.75) {
                float ratio = clamp(refDist / max(s.a, 0.20), 0.0, 1.0);
                scaledSum += (s.rgb * ratio) * bl;
                scaledWeight += bl;
            }
        }
    }
    vec3 scaled = (scaledWeight > 1e-4) ? (scaledSum / scaledWeight) : vec3(0.0);
    float matchConf = smoothstep(0.05, 0.35, wSum);
    vec3 matched = (wSum > 1e-4) ? (weightedSum / wSum) : vec3(0.0);
    return sanitizeRgb(mix(scaled, matched, matchConf), HDR_CLAMP_MAX);
}

// Fast half-res lookup replacing 16-32 tap full-res 3D BlockFogVolume march per translucent pixel.
vec3 sampleFrontBlockFog(vec2 uv, float surfDist, int dimMode, int fogMode, bool isUnderwater) {
    if (TranslucentBlockFog4.w <= 0.001 || fogMode >= 2 || (isUnderwater && dimMode != 0) || surfDist <= 0.05) {
        return vec3(0.0);
    }
    return sampleBlockFogHalfDepthAware(uv, surfDist, false);
}

vec3 sampleSkyCloudEnv(vec3 dir) {
    return sanitizeRgb(textureLod(SkyCloudEnvLUT, atmoOctEncodeHemi(dir), 0.0).rgb, HDR_CLAMP_MAX);
}

vec3 sampleTranslucentSkyView(vec3 dir) {
    vec2 sXZ = TranslucentRainRipple4.zw;
    vec3 visSun = (dot(sXZ, sXZ) > 1e-6) ? vec3(sXZ.x, 0.0, sXZ.y) : vec3(0.0, 0.0, 1.0);
    vec2 uvSky = atmoSkyViewUvFromDir(dir, visSun, ATMO_BOTTOM_RADIUS_KM + 0.2);
    return sanitizeRgb(textureLod(SkyViewLUT, uvSky, 0.0).rgb, 64.0);
}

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
    vec2 frac = clamp(f - vec2(base), vec2(0.0), vec2(1.0));
    float wts[4] = float[4](
        (1.0 - frac.x) * (1.0 - frac.y),
        frac.x * (1.0 - frac.y),
        (1.0 - frac.x) * frac.y,
        frac.x * frac.y
    );
    ivec2 offs[4] = ivec2[4](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1));
    vec4 sum = vec4(0.0);
    float hitSum = 0.0;
    float hitWSum = 0.0;
    float wSum = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 p = clamp(base + offs[i], ivec2(0), cSize - 1);
        vec4 s = texelFetch(CloudResolved, p, 0);
        if (!any(isnan(s)) && !any(isinf(s)) && s.a >= 0.0) {
            float wi = wts[i];
            float safeA = clamp(s.a, 0.0, 1.0);
            sum += vec4(sanitizeRgb(s.rgb, 32.0), safeA) * wi;
            float hk = texelFetch(CloudMeta, p, 0).r;
            if (!isnan(hk) && !isinf(hk) && hk > 0.0 && safeA < 0.995) {
                hitSum += hk * wi;
                hitWSum += wi;
            }
            wSum += wi;
        }
    }
    if (wSum > 1e-5) {
        outHitKm = (hitWSum > 1e-4) ? (hitSum / hitWSum) : 0.0;
        return sum / wSum;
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

void evalAerialPerspectiveTranslucent(
    vec2 uv, float dist, int dimMode, int fogMode, bool isUnderwater,
    out vec3 apScatter, out vec3 apTrans
) {
    apScatter = vec3(0.0);
    apTrans = vec3(1.0);
    if (dimMode != 0 || fogMode != 0 || isUnderwater) {
        return;
    }
    float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    float surfSky = clamp(skyLightNorm, 0.0, 1.0);
    float surfWorldY = TranslucentCamTime4.y + camRelPos.y;
    float apGate = evalOverworldApGate(surfSky, eyeSky, dist, surfWorldY);
    if (apGate > 0.001 && (eyeSky < 0.85 || surfSky < 0.35)) {
        vec3 rayDir = camRelPos / max(dist, 1e-4);
        apGate *= evalTranslucentVoxelPathSkyOpen(rayDir, dist);
    }
    if (apGate <= 0.001) {
        return;
    }
    float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
    float apMaxDistM = max(round(renderDistBlocks * 1.42), 96.0);
    vec3 rawScatter;
    vec3 rawTrans;
    atmoSampleAerialPerspective(AerialPerspectiveLUT, uv, dist, apMaxDistM, rawScatter, rawTrans);
    apScatter = rawScatter * apGate;
    apTrans = mix(vec3(1.0), rawTrans, apGate);
}

float evalDistanceHorizonFade(vec2 uv, float dist, int froxelZ, int dimMode, int fogMode, vec3 sunDir, vec3 envFogLin, bool isUnderwater, float uwDist, float precomputedOwFarFade, float fgCloudBlend, out vec3 haze) {
    if (fogMode == 2) { haze = max(envFogLin * 1.4, vec3(0.45, 0.09, 0.015)); return exp(-max(dist - 1.5, 0.0) * 0.45); }
    if (fogMode == 3) { haze = mix(vec3(0.42, 0.54, 0.68), envFogLin * 1.25, 0.5); return exp(-max(dist - 2.0, 0.0) * 0.30); }
    if (fogMode == 4) { haze = vec3(0.002, 0.002, 0.003); return exp(-max(dist - 2.5, 0.0) * 0.42); }
    if (fogMode == 5) { haze = vec3(0.004, 0.005, 0.008); return exp(-max(dist - 6.0, 0.0) * 0.16); }
    if (isUnderwater) {
        float tailBlend = smoothstep(24.0, 48.0, uwDist);
        if (tailBlend <= 0.0) { haze = vec3(0.0); return 1.0; }
        float dayFactor = clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0);
        float uwLitMask = max(evalSkyGate(clamp(skyLightNorm, 0.0, 1.0)), smoothstep(0.05, 0.45, clamp(TranslucentRenderSize4.w, 0.0, 1.0)));
        vec3 abyss = (dimMode == 0)
                ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask))
                : (getDimBackdrop(dimMode, envFogLin) * 0.45);
        vec3 uwSunScatter = (dimMode == 0)
                ? (vec3(0.035, 0.145, 0.245) * mix(0.15, 1.0, dayFactor) * uwLitMask)
                : vec3(0.0);
        vec4 skyFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(max(froxelZ, 1))));
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, uwDist, true) : vec3(0.0);
        haze = (abyss + uwSunScatter) * skyFog.a + skyFog.rgb + uwBlockFog;
        float tailTrans = exp(-max(uwDist - 24.0, 0.0) * 0.035);
        return mix(1.0, tailTrans, tailBlend);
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
    float fogEnd = max(renderDistBlocks - 8.0, 32.0);
    vec3 rayDir = camRelPos / max(dist, 1e-4);
    float farFade = precomputedOwFarFade;
    if (farFade < 0.0) {
        float eyeSky = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
        float surfSky = clamp(skyLightNorm, 0.0, 1.0);
        float surfWorldY = TranslucentCamTime4.y + camRelPos.y;
        float camAboveCloudGate = smoothstep(0.75, 0.92, eyeSky) * smoothstep(175.0, 192.0, TranslucentCloudMeta4.y);
        float aboveCloudBorderGate = camAboveCloudGate * (1.0 - smoothstep(168.0, 185.0, surfWorldY));
        float skyBorderGate = max(evalOverworldBorderGate(surfSky, eyeSky, surfWorldY), aboveCloudBorderGate);
        if (skyBorderGate > 0.001 && (eyeSky < 0.85 || surfSky < 0.35)) {
            skyBorderGate *= evalTranslucentVoxelPathSkyOpen(rayDir, dist);
        }
        farFade = evalOverworldBorderFogTrans(camRelPos, rayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
    }
    if (farFade >= 0.9999) { haze = vec3(0.0); return 1.0; }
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

void main() {
    uint matId = materialAttr & 0xFu;
    bool isClosedGel = (matId == MAT_TRANSLUCENT_GEL || matId == MAT_SLIME || matId == MAT_HONEY);
    bool isUnderwater = (TranslucentSunDir4.w > 0.5);

    // Hoist back-face / underside-water discards BEFORE any texture fetches or MVP reconstruction.
    float surfDist = length(camRelPos);
    float rawNLen = length(worldNormal);
    vec3 rawN = (rawNLen > 1e-6) ? (worldNormal / rawNLen) : vec3(0.0, 1.0, 0.0);
    vec3 V = (surfDist > 1e-6) ? (-camRelPos / surfDist) : vec3(0.0, 0.0, 1.0);
    if (matId == MAT_WATER && (dot(rawN, V) < 0.0 || (!isUnderwater && ((materialAttr & 0x20u) != 0u)))) discard;
    if (isClosedGel && dot(rawN, V) < 0.0) discard;

    vec4 tex = vec4(1.0);
    if (matId != MAT_WATER) {
        tex = texture(Sampler0, texCoord0) * vertexColor;
        if (tex.a < 0.01) discard;
    }

    vec2 uv = clamp(gl_FragCoord.xy / max(TranslucentRenderSize4.xy, vec2(1.0)), vec2(0.001), vec2(0.999));
    float bgDepth = texture(GDepth, uv).r;
    float thickness = 8.0;
    vec3 bgCamRel = camRelPos;
    if (bgDepth < 0.999999) {
        bgCamRel = reconstructCamRelPos(InvCurrMVP, uv, bgDepth);
        thickness = clamp(length(bgCamRel) - surfDist, 0.0, 48.0);
    }

    bool isInnerCore = ((materialAttr & 0x10u) != 0u);
    float eyeSkyLight = clamp(TranslucentRenderSize4.w, 0.0, 1.0);
    vec3 N = (dot(rawN, V) < 0.0) ? -rawN : rawN;

    float skyLight = clamp(skyLightNorm, 0.0, 1.0);
    float sunDirLen = length(TranslucentSunDir4.xyz);
    vec3 sunDir = (sunDirLen > 1e-6) ? (TranslucentSunDir4.xyz / sunDirLen) : vec3(0.0, 1.0, 0.0);
    float timeSec = TranslucentCamTime4.w;
    vec3 worldPos = TranslucentCamTime4.xyz + camRelPos;
    vec3 envFogLin = getEnvFogLinear();
    int dimMode = int(floor(TranslucentEnvMeta4.x + 0.5));
    int fogMode = int(floor(TranslucentEnvMeta4.y + 0.5));
    int froxelZ = max(textureSize(FroxelAccum, 0).z, 1);

    float waterSurfaceY = VoxelCamOffset.w;
    float uwDist = surfDist;
    if (isUnderwater && dimMode == 0 && worldPos.y > waterSurfaceY && (-V.y) > 1e-4) {
        uwDist = min(surfDist, max(waterSurfaceY - TranslucentCamTime4.y, 0.0) / (-V.y));
    }
    vec3 uwAbs = (isUnderwater && fogMode < 2)
            ? pow(vec3(0.10, 0.56, 0.94), vec3(((dimMode == 0) ? uwDist : surfDist) * 0.045))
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

    if (matId == MAT_EMISSIVE) {
        vec3 texLin = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));
        vec3 frontBf = sampleFrontBlockFog(uv, surfDist, dimMode, fogMode, isUnderwater);
        vec3 portalGlow = texLin * (2.60 + 1.40 * dot(texLin, vec3(0.2126, 0.7152, 0.0722)));
        vec4 emFog = vec4(0.0, 0.0, 0.0, 1.0);
        vec3 emFogTrans = vec3(1.0);
        if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
            float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
            float fogEnd = max(renderDistBlocks - 8.0, 32.0);
            float skyFogDist = min(320.0, renderDistBlocks);
            float aboveCloudBorderGate = camAboveCloudGate * (1.0 - smoothstep(168.0, 185.0, worldPos.y));
            float skyBorderGate = max(evalOverworldBorderGate(skyLight, eyeSkyLight, worldPos.y), aboveCloudBorderGate);
            vec3 rayDir = camRelPos / max(surfDist, 1e-4);
            if (skyBorderGate > 0.001 && (eyeSkyLight < 0.85 || skyLight < 0.35)) {
                skyBorderGate *= evalTranslucentVoxelPathSkyOpen(rayDir, surfDist);
            }
            float farFade = evalOverworldBorderFogTrans(camRelPos, rayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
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
        outHdrAdd = vec4(sanitizeRgb(emAdd, HDR_CLAMP_MAX), clamp(0.85 * fadeFactor * fgT, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - a)), 1.0);
        return;
    }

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
        vec3 refrDir = (dot(Nw, V) > 0.001) ? refract(-V, Nw, 1.2) : vec3(0.0);
        vec4 farUwFog = texture(FroxelAccum, vec3(uv, 1.0 - 0.5 / float(froxelZ)));
        vec4 surfFog = sampleFroxelFog(uv, surfDist, froxelZ);
        vec3 uwBlockFog = (dimMode == 0) ? sampleBlockFogHalfDepthAware(uv, surfDist, true) : vec3(0.0);
        float uwLitMask = max(skyGate, smoothstep(0.05, 0.45, eyeSkyLight));
        vec3 uwAbyss = (dimMode == 0)
                ? (vec3(0.005, 0.044, 0.092) * mix(0.20, 1.0, dayFactor) * mix(0.002, 1.0, uwLitMask))
                : (getDimBackdrop(dimMode, envFogLin) * 0.45);
        vec3 uwSunScatter = (dimMode == 0)
                ? (vec3(0.035, 0.145, 0.245) * mix(0.15, 1.0, dayFactor) * uwLitMask)
                : vec3(0.0);
        vec3 uwHorizonCol = (uwAbyss + uwSunScatter) * farUwFog.a + farUwFog.rgb;
        vec3 R_tir = reflect(-V, Nw);
        if (rawN.y < -0.5) R_tir.y = min(R_tir.y, -0.02);
        R_tir = normalize(R_tir);

        vec3 winLit = vec3(0.0);
        float tirMix = 1.0;
        if (length(refrDir) > 0.5) {
            if (refrDepth < 0.999999) {
                winLit = texture(HdrOpaqueBg, refrUV).rgb;
            } else {
                float cloudTrans;
                vec3 winCol = evalWaterSkyAndCloudsFromEnv(refrDir, sunDir, SunColorAndElev.w,
                        dimMode, envFogLin, worldPos, timeSec, skyGate, true, -1.0, cloudTrans);
                if (dimMode == 0 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001) {
                    float sa = max(dot(normalize(refrDir), sunDir), 0.0);
                    winCol += SunColorAndElev.rgb * ((pow(sa, 48.0) * 0.45 + pow(sa, 512.0) * 14.0) * 0.35 * cloudTrans * skyGate);
                }
                winLit = winCol * pow(vec3(0.32, 0.78, 1.00), vec3(surfDist * 0.035)) * surfFog.a + surfFog.rgb + uwBlockFog;
            }
            float cosT = max(dot(normalize(refrDir), -Nw), 0.0);
            tirMix = clamp(0.02 + 0.98 * fresnelPow5(cosT), 0.0, 1.0);
        }
        vec3 tirCol = vec3(0.0);
        if (tirMix > 0.01) {
            vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.04, R_tir, surfDist, gl_FragCoord.xy, uv);
            float ssrDistFade = exp2(-surfDist * 0.032);
            vec3 tirBase = mix(uwHorizonCol, ssr.rgb, ssr.a * ssrDistFade);
            float missW = 1.0 - ssr.a * ssrDistFade;
            tirCol = tirBase * mix(1.0, surfFog.a, missW * 0.5) + surfFog.rgb * (missW * 0.5) + uwBlockFog * mix(0.35, 1.0, missW);
        }
        vec3 waterCol = (tirMix >= 0.999) ? tirCol : ((tirMix > 0.01) ? mix(winLit, tirCol, tirMix) : winLit);

        float shoreAlpha = smoothstep(0.0, 0.06, refrThickness) * fadeFactor;
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), clamp(0.70 * shoreAlpha, 0.0, 1.0));
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    float surfFogDist = surfDist;
    float cachedOwFarFade = -1.0;
    if (dimMode == 0 && fogMode == 0 && !isUnderwater) {
        float renderDistBlocks = (TranslucentEnvMeta4.w > 16.0) ? TranslucentEnvMeta4.w : 256.0;
        float fogEnd = max(renderDistBlocks - 8.0, 32.0);
        float skyFogDist = min(320.0, renderDistBlocks);
        float aboveCloudBorderGate = camAboveCloudGate * (1.0 - smoothstep(168.0, 185.0, worldPos.y));
        float skyBorderGate = max(evalOverworldBorderGate(skyLight, eyeSkyLight, worldPos.y), aboveCloudBorderGate);
        vec3 owRayDir = camRelPos / max(surfDist, 1e-4);
        if (skyBorderGate > 0.001 && (eyeSkyLight < 0.85 || skyLight < 0.35)) {
            skyBorderGate *= evalTranslucentVoxelPathSkyOpen(owRayDir, surfDist);
        }
        cachedOwFarFade = evalOverworldBorderFogTrans(camRelPos, owRayDir, fogEnd, TranslucentRainRipple4.x, skyBorderGate);
        surfFogDist = mix(skyFogDist, min(surfDist, skyFogDist), cachedOwFarFade);
        if (hasFgCloud) {
            surfFogDist = mix(surfFogDist, min(surfFogDist, fgHitM), 1.0 - fgT);
        }
    }
    float surfFogBias = (cachedOwFarFade >= 0.0) ? cachedOwFarFade : 1.0;
    vec4 surfFog = sampleFroxelFog(uv, surfFogDist, froxelZ, surfFogBias);
    vec3 surfFogTrans = evalFroxelTransRgb(surfFog.a, dimMode, fogMode, isUnderwater);
    vec3 sunColorTint;
    float sunVis = evalSunShadow(camRelPos, N, skyLight, sunColorTint);
    float cachedBsmTrans = 1.0;
    if (sunVis > 0.001 && CloudShadowBounds.w > 0.5) {
        float bsmAltGate = 1.0 - smoothstep(190.0, 305.0, worldPos.y);
        if (bsmAltGate > 0.001) {
            cachedBsmTrans = mix(1.0, sampleBeerShadowMap(BeerShadowMap, CloudShadowVP, camRelPos, CloudShadowBounds), bsmAltGate);
            sunVis *= cachedBsmTrans;
        }
    }
    vec3 frontBf = sampleFrontBlockFog(uv, surfDist, dimMode, fogMode, isUnderwater);

    if (matId == MAT_WATER) {
        float waterRoughness = 0.036;
        vec3 Nw = evalWaveNormalAndRoughness(worldPos, rawN, V, timeSec, surfDist, false, waterRoughness);
        if (dimMode == 0 && !isUnderwater && rawN.y > 0.7 && skyLight > 0.65 && surfDist < 18.0 && TranslucentRainRipple4.y > 0.5) {
            vec2 rainRip = evalRainImpactRippleGrad(mod(worldPos.xz, 1024.0), worldPos.y, timeSec, true)
                    * (1.0 - smoothstep(12.0, 17.5, surfDist))
                    * smoothstep(0.65, 0.90, skyLight);
            Nw = normalize(vec3(Nw.x - rainRip.x * 0.42, Nw.y, Nw.z - rainRip.y * 0.42));
        }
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
        if (!isHoriz) refrThickness = min(refrThickness, probeWaterfallThickness(camRelPos, V));

        // When refrUV == uv, exact 1:1 texelFetch avoids both bilinear silhouette bleed and a 4-tap GDepth check.
        vec3 bg = usedRefractedUV
                ? texture(HdrOpaqueBg, refrUV).rgb
                : texelFetch(HdrOpaqueBg, clamp(ivec2(gl_FragCoord.xy), ivec2(0), max(textureSize(HdrOpaqueBg, 0), ivec2(1)) - 1), 0).rgb;
        float subDepth = (isHoriz && refrDepth < 0.999999) ? max(camRelPos.y - refrBgCamRel.y, 0.0) : 0.0;
        float lightPath = subDepth * mix(1.45, 0.85, dayFactor);
        float optDepth = refrThickness + lightPath;
        vec3 biomeTint = clamp(pow(max(vertexColor.rgb, vec3(0.08)), vec3(2.2)), vec3(0.15), vec3(1.0));
        vec3 waterAbs = pow(mix(vec3(0.20, 0.50, 0.65), biomeTint, 0.16), vec3(optDepth * 0.30));
        float vis = exp2(-optDepth * 0.22);
        vec3 waterIrc = (dimMode == 0) ? sampleIrcAir(camRelPos, rawN) : vec3(0.0);
        // Subtract caveDark floor (~0.005 luma) so sealed dark Overworld caves stay strictly 0.0.
        float indirectWaterLit = clamp(max(dot(waterIrc, vec3(0.2126, 0.7152, 0.0722)) - 0.012, 0.0) * 1.4, 0.0, 0.75);
        float scatterAmb = 0.036 * mix(0.10, 1.0, dayFactor) * max(skyCurve, indirectWaterLit);
        float scatterSun = 0.048 * max(dot(-V, sunDir), 0.0) * sunVis * mix(0.25, 1.0, dayFactor) * mix(0.10, 1.0, dayFactor) * skyCurve;
        vec3 scatterCol = mix(vec3(0.04, 0.48, 0.84), biomeTint, 0.22) * (scatterAmb + scatterSun);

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
        vec3 litBed = max(rawBg - bgAirInscatter, vec3(0.0)) * waterAbs;
        float caustDistFade = 1.0 - smoothstep(20.0, 30.0, surfDist);
        float caustDepth = smoothstep(0.95, 2.60, refrThickness) * exp(-max(refrThickness - 2.60, 0.0) * 0.18) * caustDistFade;
        if (caustDepth > 0.001 && refrDepth < 0.999999 && TranslucentEnvMeta4.z > 0.5 && SunColorAndElev.w > -0.02 && skyLight > 0.01 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001) {
            float bgSun = sunVis;
            bool needBedShadow = (refrThickness >= 2.5);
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
            if (bgSun > 0.01) {
                vec3 rawRefr = refract(-sunDir, vec3(0.0, 1.0, 0.0), 1.0 / 1.2);
                vec3 refrSun = (length(rawRefr) > 0.1) ? normalize(rawRefr) : -sunDir;
                vec3 bedWorld = TranslucentCamTime4.xyz + refrBgCamRel;
                float caustFocusDepth = isHoriz ? subDepth : refrThickness;
                vec2 caustCoord = bedWorld.xz - (refrSun.xz / max(-refrSun.y, 0.25)) * caustFocusDepth;
                vec3 caustRgb = evalFastWaterCausticsRgb(caustCoord, caustFocusDepth, timeSec);
                litBed *= clamp(vec3(1.0) + (caustRgb - vec3(0.22)) * caustDepth * bgSun * 0.65, vec3(0.80), vec3(1.75));
            }
        }

        // Algebraically closed fog-matched refraction: bgAirInscatter was stripped before
        // waterAbs & caustics so camera->water fog is never darkened/tinted cyan, then restored cleanly.
        vec3 foggedScatter = mix(waterHaze, (scatterCol * apTrans + apScatter) * surfFogTrans + surfFog.rgb, waterFarFade);
        vec3 litBgFogMatched = litBed + bgAirInscatter;
        vec3 refrCol = mix(foggedScatter, litBgFogMatched, vis);

        vec3 R = reflect(-V, Nw);
        float fEst = clamp(0.02 + 0.98 * fresnelPow5(max(dot(Nw, V), 0.001)), 0.02, 1.0);
        vec4 ssr = traceWaterSSR(GDepth, HdrOpaqueBg, MVP, InvCurrMVP, camRelPos + rawN * 0.03, R, surfDist, gl_FragCoord.xy, uv);
        float cloudTrans = 1.0;
        float voxelSkyVis = 1.0;
        float reflSkyGate = skyGate * smoothstep(-0.08, 0.08, R.y);
        vec3 ssrFogged = ssr.rgb * surfFogTrans + surfFog.rgb;
        vec3 foggedRefl = ssrFogged;
        if (ssr.a < 0.99) {
            bool skipRtRefl = (fEst < 0.05) || (surfDist > 76.0);
            vec3 voxRefl = vec3(0.0);
            if (!skipRtRefl) {
                vec3 NwRt = normalize(mix(Nw, rawN, smoothstep(10.0, 44.0, surfDist) * 0.78));
                vec3 R_rt = reflect(-V, NwRt);
                float waterRtMax = (surfDist < 32.0) ? 64.0 : 40.0;
                voxRefl = traceWaterVoxelRefl(camRelPos + rawN * 0.08, R_rt, dayFactor, skyLight, surfDist, waterRtMax, voxelSkyVis);
            }
            float rtFarFade = 1.0 - smoothstep(56.0, 76.0, surfDist);
            vec3 fallbackCol;
            if (voxelSkyVis > 0.5 || rtFarFade < 0.999) {
                float effReflSkyGate = reflSkyGate;
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
                if (!skipRtRefl && voxelSkyVis > 0.5 && (uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_ACTIVE) != 0u && R.y > 0.0) {
                    float rtOpenSkyGate = max(reflSkyGate, smoothstep(0.0, 0.06, max(skyLight, eyeSkyLight)) * smoothstep(-0.02, 0.08, R.y));
                    effReflSkyGate = rtOpenSkyGate;
                }
#endif
                vec3 skyCol = (dimMode != 0 || effReflSkyGate > 0.001)
                        ? evalWaterSkyAndCloudsFromEnv(R, sunDir, SunColorAndElev.w,
                                dimMode, envFogLin, worldPos, timeSec, effReflSkyGate, false, cachedBsmTrans, cloudTrans)
                        : vec3(0.0);
                vec3 ircFallback = (dimMode == 0 && effReflSkyGate < 0.99)
                        ? (waterIrc * (0.28 * (1.0 - effReflSkyGate)))
                        : vec3(0.0);
                vec3 envFallback = skyCol + ircFallback;
                fallbackCol = (voxelSkyVis > 0.5) ? envFallback : mix(envFallback, voxRefl, rtFarFade);
            } else {
                fallbackCol = voxRefl;
            }
            vec3 foggedFallback = (fallbackCol * apTrans + apScatter) * surfFogTrans + surfFog.rgb;
            foggedRefl = mix(foggedFallback, ssrFogged, ssr.a);
        }
        vec3 borderFoggedRefl = mix(waterHaze, foggedRefl, waterFarFade);

        float localLightRoughness = max(waterRoughness, 0.055);
        vec3 sunGlint = (dimMode == 0 && dot(SunColorAndElev.rgb, vec3(1.0)) > 0.001 && skyGate > 0.001 && voxelSkyVis > 0.5 && sunVis > 0.001)
                ? (SunColorAndElev.rgb * (evalWaterSunGGX(Nw, V, sunDir, waterRoughness) * sunVis * skyGate * cloudTrans * (1.0 - ssr.a) * 1.35))
                : vec3(0.0);
        vec3 dynWaterGlint = evalTranslucentDynamicLightsSpecularMax(camRelPos, Nw, V, localLightRoughness, vec3(1.0), 8u) * (0.28 * (1.0 - ssr.a * 0.70));
        vec3 foggedGlints = (sunGlint + evalWaterLightGridSpec(camRelPos, rawN, Nw, V, ssr.a, surfDist, localLightRoughness) + dynWaterGlint) * (apTrans * surfFogTrans);
        vec3 waterCol = mix(refrCol, borderFoggedRefl, evalWaterFresnel(Nw, V, refrCol, borderFoggedRefl)) + foggedGlints * waterFarFade;
        if (hasFgCloud) {
            waterCol = max(waterCol - surfFog.rgb, vec3(0.0)) * fgT + fgRgb * surfFogTrans + surfFog.rgb;
        }
        waterCol += frontBf;

        float shoreAlpha = smoothstep(0.0, 0.08, refrThickness) * fadeFactor;
        float waterReactive = clamp(0.70 * shoreAlpha * mix(1.0, fgT, fgBlend), 0.0, 1.0);
        outHdrAdd = vec4(sanitizeRgb(waterCol * shoreAlpha, HDR_CLAMP_MAX), waterReactive);
        outHdrMul = vec4(sanitizeMul(vec3(1.0 - shoreAlpha)), 1.0);
        return;
    }

    vec3 texLin = pow(max(tex.rgb, vec3(0.0)), vec3(2.2));
    vec3 ircIrr = sampleIrcAirSmooth(camRelPos, N, skyLight, dimMode, envFogLin);
    bool isSlimeOrHoney = (matId == MAT_SLIME || matId == MAT_HONEY);
    float rawSunNdotL = dot(N, sunDir);
    vec3 sunIrr = SunColorAndElev.rgb * sunColorTint * ((isSlimeOrHoney ? clamp((rawSunNdotL + 0.35) / 1.35, 0.0, 1.0) : max(rawSunNdotL, 0.0)) * sunVis);
    vec3 blockIrr = evalLightGrid(camRelPos, N, isSlimeOrHoney) + evalDynamicLightsDiffuseMax(camRelPos, N, isSlimeOrHoney ? 8u : 1u, 8u);
    float ndotv = max(dot(N, V), 0.001);
    vec3 reflDir = reflect(-V, N);
    vec3 skyRefl;
    if (dimMode == 1) {
        skyRefl = getDimBackdrop(1, envFogLin) * mix(1.05, 0.55, clamp(reflDir.y * 0.5 + 0.5, 0.0, 1.0));
    } else if (dimMode == 2) {
        skyRefl = getDimBackdrop(2, envFogLin) * 0.85;
    } else {
        float reflGate = evalSkyGate(skyLight);
        if (reflGate > 0.001) {
            vec3 envSky = sampleSkyCloudEnv(reflDir);
            float sunCos = max(dot(reflDir, sunDir), 0.0);
            float sc2 = sunCos * sunCos;
            float sc4 = sc2 * sc2;
            float sc8 = sc4 * sc4;
            float sc16 = sc8 * sc8;
            float sc32 = sc16 * sc16;
            float sc64 = sc32 * sc32;
            float sc128 = sc64 * sc64;
            float sunGlint = (sc128 * sc128) * 6.0 + sc32 * 0.15;
            float hasLightCol = step(0.001, dot(SunColorAndElev.rgb, vec3(1.0)));
            skyRefl = (envSky + SunColorAndElev.rgb * (sunGlint * sunVis * hasLightCol)) * reflGate;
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
    skyRefl += evalTranslucentDynamicLightsSpecularMax(camRelPos, N, V, isSlimeOrHoney ? 0.14 : 0.10, vec3(1.0), 8u) * 0.35;
    vec3 apScatter;
    vec3 apTrans;
    evalAerialPerspectiveTranslucent(uv, surfDist, dimMode, fogMode, isUnderwater, apScatter, apTrans);
    vec3 horizonHaze;
    float farFade = evalDistanceHorizonFade(uv, surfDist, froxelZ, dimMode, fogMode, sunDir, envFogLin, isUnderwater, uwDist, cachedOwFarFade, fgBlend, horizonHaze);

    if (matId == MAT_STAINED_GLASS) {
        vec3 T = mix(vec3(1.0), texLin, clamp(tex.a * 1.15, 0.30, 0.90));
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
        if ((uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_ACTIVE) != 0u && fresnel > 0.22 && surfDist < 48.0) {
            float gelSkyVis;
            vec3 gelRtRefl = traceWaterVoxelRefl(camRelPos + N * 0.06, reflDir, clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0), skyLight, surfDist, 64.0, gelSkyVis);
            if (gelSkyVis < 0.5) {
                float gelRtFade = 1.0 - smoothstep(34.0, 48.0, surfDist);
                skyRefl = mix(skyRefl, gelRtRefl, 0.72 * gelRtFade);
            }
        }
#endif
        vec3 apLit = ((texLin * (sunIrr + blockIrr + ircIrr) * 0.14 + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * uwAbs) * apTrans + apScatter * (vec3(1.0) - T);
        vec3 add = apLit * surfFogTrans + (surfFog.rgb + frontBf) * (vec3(1.0) - T);
        vec3 M = mix(vec3(1.0), T, fadeFactor);
        outHdrAdd = vec4(
            sanitizeRgb(add * (fadeFactor * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - M)), HDR_CLAMP_MAX),
            clamp(0.40 * fadeFactor * farFade, 0.0, 1.0)
        );
        outHdrMul = vec4(sanitizeMul(M), 1.0);
        if (hasFgCloud) {
            vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - outHdrMul.rgb);
            outHdrAdd.rgb = sanitizeRgb(outHdrAdd.rgb * fgT + fgComp, HDR_CLAMP_MAX);
            outHdrAdd.a *= fgT;
        }
        return;
    }

    if (isSlimeOrHoney) {
        bool isHoney = (matId == MAT_HONEY);
        vec3 gelTrans = exp(-(isHoney ? vec3(0.55, 1.25, 2.85) : vec3(1.85, 0.65, 2.15)) * (isInnerCore ? 1.65 : clamp(thickness, 0.35, 1.15)));
        float fresnel = 0.04 + 0.96 * fresnelPow5(ndotv);
        vec3 hRaw = V + sunDir;
        float ndoth = (length(hRaw) > 1e-5) ? max(dot(N, normalize(hRaw)), 0.0) : 0.0;
        float clearcoat = (pow(ndoth, 48.0) * 0.45 + pow(ndoth, 160.0) * 1.15) * sunVis;
        vec3 refl = isInnerCore ? (skyRefl * 0.12)
                : (skyRefl * clamp(fresnel, 0.06, 0.65) + SunColorAndElev.rgb * sunColorTint * (clearcoat * (0.45 + 0.55 * fresnel)));
        vec3 sss = texLin * (SunColorAndElev.rgb * sunColorTint * ((pow(clamp(dot(V, -sunDir), 0.0, 1.0), 4.0) * 0.65 + 0.18) * sunVis * (isInnerCore ? 0.40 : 0.65)));
        vec3 diffuseLit = texLin * (sunIrr + blockIrr + ircIrr * 0.95 + vec3(0.005)) * (isInnerCore ? 0.95 : 0.62) + sss;
        vec3 apLit = ((diffuseLit + refl) * uwAbs) * apTrans + apScatter * (vec3(1.0) - gelTrans);
        vec3 add = apLit * surfFogTrans + (surfFog.rgb + frontBf) * (vec3(1.0) - gelTrans);
        float gelFade = (isInnerCore ? (isHoney ? 0.88 : 0.84) : (isHoney ? 0.62 : 0.58)) * fadeFactor;
        vec3 M = mix(vec3(1.0), gelTrans, gelFade);
        outHdrAdd = vec4(
            sanitizeRgb(add * (gelFade * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - M)), HDR_CLAMP_MAX),
            clamp(0.45 * gelFade * farFade, 0.0, 1.0)
        );
        outHdrMul = vec4(sanitizeMul(M), 1.0);
        if (hasFgCloud) {
            vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - outHdrMul.rgb);
            outHdrAdd.rgb = sanitizeRgb(outHdrAdd.rgb * fgT + fgComp, HDR_CLAMP_MAX);
            outHdrAdd.a *= fgT;
        }
        return;
    }

    // MAT_TRANSLUCENT_GEL (ice / frosted ice): crisp cool refraction & reflection.
    // Vertical ice faces sit directly at the water/air interface with no water surface behind them;
    // keep them properly frosted/semi-opaque so air, distant terrain, and unloaded chunks do not
    // show straight through like clear window glass.
    bool isVertIce = abs(rawN.y) < 0.5;
    vec3 iceExt = clamp(vec3(1.0) - texLin, isVertIce ? vec3(0.62) : vec3(0.28), vec3(0.95));
    float iceThick = isVertIce ? clamp(thickness * 0.95, 2.35, 3.2) : clamp(thickness * 0.95, 1.15, 2.2);
    vec3 gelTrans = exp(-iceExt * iceThick);
    if (isVertIce && isUnderwater) {
        // Underwater vertical ice faces look into air/unloaded horizon above water; damp transmission further.
        gelTrans *= 0.45;
    }
    float fresnel = 0.045 + 0.955 * fresnelPow5(ndotv);
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(TranslucentTlasOffset4.w + 0.5) & RT_FLAG_ACTIVE) != 0u && fresnel > 0.22 && surfDist < 48.0) {
        float gelSkyVis;
        vec3 gelRtRefl = traceWaterVoxelRefl(camRelPos + N * 0.06, reflDir, clamp((SunColorAndElev.w + 0.08) * 2.5, 0.0, 1.0), skyLight, surfDist, 64.0, gelSkyVis);
        if (gelSkyVis < 0.5) {
            float gelRtFade = 1.0 - smoothstep(34.0, 48.0, surfDist);
            skyRefl = mix(skyRefl, gelRtRefl, 0.72 * gelRtFade);
        }
    }
#endif
    vec3 gelDiffWeight = clamp(vec3(1.0) - gelTrans * 0.55, vec3(0.35), vec3(1.0));
    vec3 gelDiffuse = texLin * gelDiffWeight * (sunIrr + blockIrr + ircIrr * 0.90 + vec3(0.005)) * (isVertIce ? 0.62 : 0.52);
    vec3 uwIceFog = (isUnderwater && dimMode == 0 && fogMode < 2)
            ? (sampleBlockFogHalfDepthAware(uv, uwDist, true) * clamp(uwDist / 16.0, 0.0, 1.0))
            : vec3(0.0);
    vec3 apLit = ((gelDiffuse + (skyRefl + ircIrr * 0.25) * clamp(fresnel, 0.04, 0.65)) * uwAbs) * apTrans + apScatter * (vec3(1.0) - gelTrans);
    vec3 add = apLit * surfFogTrans + (surfFog.rgb + max(frontBf, uwIceFog)) * (vec3(1.0) - gelTrans);
    float gelFade = (isVertIce ? clamp(tex.a * 1.25 + 0.20, 0.88, 0.97) : clamp(tex.a * 1.1, 0.55, 0.94)) * fadeFactor;
    vec3 M = mix(vec3(1.0), gelTrans, gelFade);
    outHdrAdd = vec4(
        sanitizeRgb(add * (gelFade * farFade) + horizonHaze * ((1.0 - farFade) * (vec3(1.0) - M)), HDR_CLAMP_MAX),
        clamp(0.45 * gelFade * farFade, 0.0, 1.0)
    );
    outHdrMul = vec4(sanitizeMul(M), 1.0);
    if (hasFgCloud) {
        vec3 fgComp = (fgRgb * surfFogTrans + surfFog.rgb * (1.0 - fgT)) * (vec3(1.0) - outHdrMul.rgb);
        outHdrAdd.rgb = sanitizeRgb(outHdrAdd.rgb * fgT + fgComp, HDR_CLAMP_MAX);
        outHdrAdd.a *= fgT;
    }
}
