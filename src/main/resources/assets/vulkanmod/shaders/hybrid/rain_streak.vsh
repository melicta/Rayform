#version 460
#extension GL_GOOGLE_include_directive : enable
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
#extension GL_EXT_ray_query : require
layout (binding = 11) uniform accelerationStructureEXT tlas;
#endif

#include "hybrid/rt_common.glsl"
#include "hybrid/params.glsl"
#include "hybrid/common.glsl"
#include "hybrid/light_common.glsl"
#include "hybrid/atmosphere.glsl"
#include "hybrid/atmosphere_physical.glsl"
#include "hybrid/rain_common.glsl"
#define HYBRID_DYN_LIGHTS_BINDING 15
#include "hybrid/entity_lighting.glsl"

const float HDR_CLAMP_MAX = 24.0;

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 1, std430) readonly buffer RainParticlesBuf {
    RainParticle rainParticles[];
};

layout (binding = 2, std430) readonly buffer VisibleRainIndicesBuf {
    uint visibleRainIndices[];
};

layout (binding = 4) uniform sampler2D ShadowMap;
layout (binding = 5) uniform sampler3D InIrc;
layout (binding = 6) uniform sampler3D FroxelAccum;
layout (binding = 9) uniform sampler2D ShadowMapFar;
layout (binding = 10) uniform usampler3D VoxelOccupancy;
layout (binding = 13) uniform sampler3D BlockFogVolume;
layout (binding = 14) uniform sampler2D skyCloudEnvLUT;

layout (binding = 7, std430) readonly buffer EmissiveLightsBuf {
    EmissiveLight lights[];
};

layout (binding = 8, std430) readonly buffer LightGridBuf {
    uint cells[];
};

layout (location = 0) out vec2 vUv;            // x in [-1, 1], y in [0, 1] (0=tail, 1=head)
layout (location = 1) flat out vec4 vDropShape;  // x = diamNorm, y = oscPhase, z = seedNorm, w = float(lod)
layout (location = 2) flat out vec4 vDropOptics; // x = alphaScale, y = effectiveSide, z = refractShadowScale, w = uwScale (<0 above water)
layout (location = 3) flat out vec4 vRefrParams; // xy = perpScreenUv, z = refrW, w = refrShift
layout (location = 4) flat out vec4 vBaseSkyBody;// rgb = baseSkyBodyNoShadow, a = fogTrans
layout (location = 5) flat out vec4 vLocalBody;  // rgb = localBody * 0.88
layout (location = 6) flat out vec4 vGlintConst; // rgb = constant glint radiance before soft knee
layout (location = 7) flat out vec4 vGlintNode;  // rgb = glintNode-scaled radiance before soft knee
layout (location = 8) flat out vec4 vFogAdd;     // rgb = fogRgb + frontBf

// Two triangles forming a quad (u in [-1,1], v in [0,1]).
// Provoking vertices (Vulkan FIRST_VERTEX_CONVENTION) are indices 0 and 3.
const vec2 QUAD_CORNERS[6] = vec2[6](
    vec2(-1.0, 0.0),
    vec2( 1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 0.0),
    vec2( 1.0, 1.0),
    vec2(-1.0, 1.0)
);

vec3 sampleIrcAirLod(vec3 posCamRel) {
    vec3 winPos = posCamRel + params.voxelCamOffset.xyz;
    if (any(lessThan(winPos, vec3(0.0))) || any(greaterThanEqual(winPos, vec3(128.0)))) {
        return vec3(0.0);
    }
    vec4 val = textureLod(InIrc, (winPos + vec3(params.voxelOriginMod.xyz)) / 128.0, 0.0);
    return (val.a > 0.02) ? (val.rgb / val.a) : vec3(0.0);
}

vec3 sampleBlockFogFieldLod(vec3 bfAnchor, vec3 posCamRel) {
    vec3 margin = vec3(29.0, 13.5, 29.0) - abs(posCamRel);
    float edgeFade = smoothstep(0.0, 4.0, min(margin.x, min(margin.y, margin.z)));
    if (edgeFade <= 0.0) {
        return vec3(0.0);
    }
    vec3 q = bfAnchor + posCamRel * 2.0;
    vec3 bfUv = vec3(q.x * (1.0 / 128.0), q.y * (1.0 / 64.0), q.z * (1.0 / 128.0));
    vec3 col = textureLod(BlockFogVolume, bfUv, 0.0).rgb;
    if (any(isnan(col)) || any(isinf(col))) {
        return vec3(0.0);
    }
    return max(col, vec3(0.0)) * edgeFade;
}

vec3 marchFrontBlockFogLod(
    vec3 bfAnchor,
    float calib,
    vec3 rayOrigin,
    vec3 rayDir,
    float dist,
    float camWorldY,
    int taps
) {
    if (calib <= 0.0 || dist <= 0.05) {
        return vec3(0.0);
    }
    float tEnd = min(dist, 32.0);
    int n = max(taps, 1);
    float dt = tEnd / float(n);
    float inv4Pi = 0.0795774715;
    float omega0 = clamp(calib * (1.0 / 40.0), 0.0, 0.95);
    vec3 accum = vec3(0.0);
    float transmittance = 1.0;
    for (int i = 0; i < n; i++) {
        vec3 p = rayOrigin + rayDir * ((float(i) + 0.5) * dt);
        float worldY = camWorldY + p.y;
        float density = clamp(0.00010 + 0.00090 * params.camForwardAndRain.w, 0.00008, 0.015)
                      * exp2(-max(worldY - 66.0, 0.0) / 36.0);
        vec3 field = sampleBlockFogFieldLod(bfAnchor, p);
        accum += transmittance * field * (density * dt * inv4Pi * omega0);
        transmittance *= exp(-density * dt);
    }
    return accum;
}

// Fast voxel visibility check preventing indoor torches/lanterns from lighting outdoor rain through walls.
// Uses lifted emitter target and exact sub-AABB / octant checks to prevent pit-lip & partial-block self-occlusion.
float evalVoxelLightVis(vec3 startCamRel, vec3 endCamRel, bool fastOneTap) {
    vec3 visEnd = endCamRel;
    if (startCamRel.y > endCamRel.y + 0.15) {
        visEnd.y += min(0.46, (startCamRel.y - endCamRel.y) * 0.40);
    }
    ivec3 startVoxel = ivec3(floor(startCamRel + params.voxelCamOffset.xyz));
    ivec3 targetVoxel = ivec3(floor(endCamRel + params.voxelCamOffset.xyz));
    float vis = 1.0;
    int tapCount = fastOneTap ? 1 : 3;
    for (int i = 0; i < tapCount; ++i) {
        float t = fastOneTap ? 0.50 : ((i == 0) ? 0.22 : ((i == 1) ? 0.48 : 0.72));
        vec3 sampleWinPos = mix(startCamRel, visEnd, t) + params.voxelCamOffset.xyz;
        if (any(lessThan(sampleWinPos, vec3(0.0))) || any(greaterThanEqual(sampleWinPos, vec3(128.0)))) {
            continue;
        }
        ivec3 sv = ivec3(floor(sampleWinPos));
        if (all(equal(sv, startVoxel)) || all(equal(sv, targetVoxel))) {
            continue;
        }
        ivec3 tc = (sv + params.voxelOriginMod.xyz) & 127;
        uint occ = texelFetch(VoxelOccupancy, tc, 0).r;
        if (occ == 0u) {
            continue;
        }
        uint vtype = occ >> 28u;
        if (vtype == 2u) {
            vis *= 0.50;
            if (vis < 0.08) return 0.0;
        } else if (vtype == 1u) {
            return 0.0;
        } else if (vtype == 5u) {
            vec3 aabbMin = vec3(
                float(occ & 0xFu),
                float((occ >> 4u) & 0xFu),
                float((occ >> 8u) & 0xFu)
            ) * (1.0 / 16.0);
            vec3 aabbMax = vec3(
                float(((occ >> 12u) & 0xFu) + 1u),
                float(((occ >> 16u) & 0xFu) + 1u),
                float(((occ >> 20u) & 0xFu) + 1u)
            ) * (1.0 / 16.0);
            vec3 localP = fract(sampleWinPos);
            if (all(greaterThanEqual(localP, aabbMin)) && all(lessThanEqual(localP, aabbMax))) {
                return 0.0;
            }
        } else if (vtype == 8u) {
            vec3 localP = fract(sampleWinPos);
            ivec3 oct = ivec3(greaterThanEqual(localP, vec3(0.5)));
            if (((occ >> uint(oct.x | (oct.y << 1) | (oct.z << 2))) & 1u) != 0u) {
                return 0.0;
            }
        }
    }
    return vis;
}

float evalRainFarShadow(vec3 posCamRel, vec3 sunDir) {
    if (params.farShadowCamOffset.w > 0.5) {
        vec4 sc = params.shadowVP_far * vec4(posCamRel + params.farShadowCamOffset.xyz, 1.0);
        if (sc.w > 1e-4) {
            vec3 ndc = sc.xyz / sc.w;
            if (max(abs(ndc.x), abs(ndc.y)) < 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
                vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                float mapZ = textureLod(ShadowMapFar, suv, 0.0).r;
                if (mapZ < 0.99999) {
                    return (ndc.z - 0.00065 <= mapZ) ? 1.0 : 0.0;
                }
            }
        }
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(params.tlasCamOffset.w + 0.5) & RT_FLAG_ACTIVE) != 0u) {
        return rtIsOccludedOpaque(
            posCamRel + params.tlasCamOffset.xyz, sunDir, 0.05, 384.0,
            RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY) ? 0.0 : 1.0;
    }
#endif
    return 0.50;
}

// Accurate sun/moon shadow visibility across all LODs and RT modes (RT FULL, RT HYBRID, CSM-only).
float evalRainSunVis(vec3 posCamRel, vec3 sunDir) {
    if (params.sunColorAndIntensity.w <= 0.001) {
        return 0.0;
    }
#if defined(HYBRID_USE_RT) && HYBRID_USE_RT
    if ((uint(params.tlasCamOffset.w + 0.5) & RT_FLAG_FULL_SUN) != 0u) {
        return rtIsOccludedOpaque(
            posCamRel + params.tlasCamOffset.xyz, sunDir, 0.05, 384.0,
            RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY) ? 0.0 : 1.0;
    }
#endif
    if (params.flagsAndFrame.y != 0) {
        vec4 sc = params.shadowVP * vec4(posCamRel, 1.0);
        if (sc.w > 1e-4) {
            vec3 ndc = sc.xyz / sc.w;
            if (max(abs(ndc.x), abs(ndc.y)) < 0.99 && ndc.z > 0.0 && ndc.z < 1.0) {
                vec2 suv = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                float mapZ = textureLod(ShadowMap, suv, 0.0).r;
                if (mapZ < 0.99999) {
                    return (ndc.z - 0.00085 <= mapZ) ? 1.0 : 0.0;
                }
            }
        }
    }
    return evalRainFarShadow(posCamRel, sunDir);
}

// 3-lobe LightGrid illumination with body/glint split, dominant light direction, and hue-preserving knee.
void evalRainLightGrid(
    vec3 posCamRel,
    vec3 dirCamToDrop,
    int maxChecks,
    bool isFar,
    out vec3 outLocalBody,
    out vec3 outLocalGlint,
    out vec3 outDomLightDir
) {
    outLocalBody = vec3(0.0);
    outLocalGlint = vec3(0.0);
    outDomLightDir = vec3(0.0);
    int totalLights = params.lightGridOriginCell.w;
    if (totalLights <= 0 || maxChecks <= 0) {
        return;
    }
    ivec3 relCell = ivec3(floor((posCamRel + params.lightGridCamOffset.xyz) * 0.5));
    if (any(lessThan(relCell, ivec3(0))) || any(greaterThanEqual(relCell, ivec3(64, 32, 64)))) {
        return;
    }
    ivec3 originCell = params.lightGridOriginCell.xyz;
    uint cellFlat = (uint((originCell.y + relCell.y) & 31) * 64u + uint((originCell.z + relCell.z) & 63)) * 64u
            + uint((originCell.x + relCell.x) & 63);
    uint cellBase = cellFlat * 16u;
    uint count = min(cells[cellBase], 15u);
    if (count == 0u) {
        return;
    }
    uint checks = min(count, uint(maxChecks));
    vec3 bodyRaw = vec3(0.0);
    vec3 glintRaw = vec3(0.0);
    vec3 domLightDir = vec3(0.0);
    for (uint i = 0u; i < checks; ++i) {
        uint lightIdx = cells[cellBase + 1u + ((count <= checks) ? i : ((i * 3u) % count))];
        if (int(lightIdx) >= totalLights) continue;
        EmissiveLight l = lights[lightIdx];
        vec3 lPosCamRel = l.posAndRadius.xyz - params.lightGridCamOffset.xyz;
        vec3 toL = lPosCamRel - posCamRel;
        float dist2 = dot(toL, toL);
        float radius = l.posAndRadius.w;
        if (dist2 > radius * radius) continue;
        float dist = sqrt(max(dist2, 0.04));
        vec3 L = toL / dist;
        float dirW = evalPatchDirectionWeight(l.normalAndArea.xyz, getEmissiveLightFlags(l), -L);
        if (dirW <= 0.001) continue;
        float rRatio = dist / max(radius, 1.0);
        float r4 = rRatio * rRatio * rRatio * rRatio;
        float win = clamp(1.0 - r4, 0.0, 1.0);
        float vis = (dist > 1.25) ? evalVoxelLightVis(posCamRel, lPosCamRel, isFar) : 1.0;
        if (vis <= 0.02) continue;

        // Full 3-lobe spherical water-drop phase per light (dirCamToDrop = camera -> drop, L = drop -> light).
        float cosVL = dot(dirCamToDrop, L);
        float p1Fwd = min(12.56637 * phaseHG(cosVL, 0.58), 4.0);
        float dxD = (cosVL + 0.749) / 0.025;
        float p2Descartes = exp(-(dxD * dxD)) * 1.25;
        float negCos = max(-cosVL, 0.0);
        float p0Fresnel = 0.35 + 0.40 * (negCos * negCos);

        float denom = dist2 + max(l.normalAndArea.w * 0.31831, 0.04) + 0.60;
        float atten = l.colorAndPower.w * vis * win * win * dirW / denom;
        vec3 col = l.colorAndPower.rgb;
        bodyRaw += col * (atten * (0.55 + 0.30 * p1Fwd + 0.25 * p2Descartes));
        glintRaw += col * (atten * (0.45 + 0.65 * p1Fwd + 0.90 * p2Descartes + 0.65 * p0Fresnel));
        float lw = atten * dot(col, vec3(0.2126, 0.7152, 0.0722));
        domLightDir += L * lw;
    }
    float normCount = (count > checks) ? (float(count) / float(checks)) : 1.0;
    bodyRaw *= normCount;
    glintRaw *= normCount;
    outLocalBody = rainSoftKnee(bodyRaw * 0.22, 0.28);
    outLocalGlint = rainSoftKnee(glintRaw * 0.28, 0.16);
    outDomLightDir = domLightDir;
}

void evalRainDynamicLights(
    vec3 posCamRel,
    vec3 dirCamToDrop,
    bool isFar,
    inout vec3 ioLocalBody,
    inout vec3 ioLocalGlint,
    inout vec3 ioDomLightDir
) {
    uint dynCnt = min(dynLights.meta.x, isFar ? 4u : 8u);
    if (dynCnt == 0u) {
        return;
    }
    vec3 bodyRaw = vec3(0.0);
    vec3 glintRaw = vec3(0.0);
    for (uint i = 0u; i < dynCnt; ++i) {
        DynamicLight dl = dynLights.lights[i];
        vec3 toL = dl.posCamRelAndRadius.xyz - posCamRel;
        float dist2 = dot(toL, toL);
        float atten = evalDynamicLightAtten(dist2, dl.posCamRelAndRadius.w);
        if (atten <= 0.0) {
            continue;
        }
        float dist = sqrt(max(dist2, 0.04));
        vec3 L = toL / dist;
        float vis = (dist > 1.25) ? evalVoxelLightVis(posCamRel, dl.posCamRelAndRadius.xyz, isFar) : 1.0;
        if (vis <= 0.02) {
            continue;
        }
        float cosVL = dot(dirCamToDrop, L);
        float p1Fwd = min(12.56637 * phaseHG(cosVL, 0.58), 4.0);
        float dxD = (cosVL + 0.749) / 0.025;
        float p2Descartes = exp(-(dxD * dxD)) * 1.25;
        float negCos = max(-cosVL, 0.0);
        float p0Fresnel = 0.35 + 0.40 * (negCos * negCos);

        // power in DynamicLight is emission*0.25; multiply by 4.0 to match LightGrid emission scale
        float effAtten = (dl.colorAndPower.w * 4.0) * vis * atten;
        vec3 col = dl.colorAndPower.rgb;
        bodyRaw += col * (effAtten * (0.55 + 0.30 * p1Fwd + 0.25 * p2Descartes));
        glintRaw += col * (effAtten * (0.45 + 0.65 * p1Fwd + 0.90 * p2Descartes + 0.65 * p0Fresnel));
        float lw = effAtten * dot(col, vec3(0.2126, 0.7152, 0.0722));
        ioDomLightDir += L * lw;
    }
    if (dot(bodyRaw, vec3(1.0)) > 1e-6) {
        ioLocalBody = rainSoftKnee(ioLocalBody + rainSoftKnee(bodyRaw * 0.22, 0.28), 0.32);
        ioLocalGlint = rainSoftKnee(ioLocalGlint + rainSoftKnee(glintRaw * 0.28, 0.16), 0.20);
    }
}

void main() {
    uint particleIdx = visibleRainIndices[gl_InstanceIndex];
    RainParticle p = rainParticles[particleIdx];

    vec3 centerPos = p.posAndDiam.xyz;
    float diamMm = p.posAndDiam.w;
    vec3 velWorld = p.velAndPhase.xyz;
    float oscPhase = p.velAndPhase.w;
    float seedNorm = p.auxAndState.z;
    uint lod = rainDecodeLod(p.auxAndState.w);

    vec3 eyePos = params.eyeCamRelAndFov.xyz;
    vec3 toCam = eyePos - centerPos;
    float viewDist = max(length(toCam), 0.25);
    vec3 dirDropToCam = toCam / viewDist;
    vec3 dirCamToDrop = -dirDropToCam;

    // Camera-motion parallax (0.60 factor keeps wind slant readable while moving).
    vec3 relVel = velWorld - params.camVelAndShutter.xyz * 0.60;
    float speed = length(relVel);
    vec3 streakDir = (speed > 0.05) ? (relVel / speed) : vec3(0.0, -1.0, 0.0);

    // Camera-facing velocity-aligned billboard basis with robust degenerate fallback
    // when looking straight up/down along the streak direction.
    float alignAbs = abs(dot(dirDropToCam, streakDir));
    vec3 side = cross(dirDropToCam, streakDir);
    float sideLen = length(side);
    if (sideLen < 0.05) {
        vec3 fallback = params.camRightAndNear.xyz;
        side = cross(fallback, streakDir);
        sideLen = length(side);
        if (sideLen < 1e-4) {
            side = params.camRightAndNear.xyz;
        } else {
            side /= sideLen;
        }
    } else {
        side /= sideLen;
    }

    float storm = params.windBaseAndStorm.w;
    float shutterSec = params.camVelAndShutter.w;

    // Natural motion-blur streak length + slight per-drop variation + LOD scaling.
    float lodLenScale = (lod == 0u) ? 1.05 : ((lod == 1u) ? 1.30 : 1.95);
    float dropVar = mix(0.80, 1.26, seedNorm);
    float rawLen = speed * shutterSec * mix(2.10, 2.80, storm) * lodLenScale * dropVar;
    float minLen = (lod == 2u) ? 0.55 : ((lod == 1u) ? 0.24 : 0.16);
    float maxLen = (lod == 2u) ? 1.55 : ((lod == 1u) ? 0.92 : 0.62);
    // Keep overhead drops readable when looking straight up into the sky.
    float headOnScale = mix(0.45, 1.0, clamp(1.0 - alignAbs * alignAbs, 0.0, 1.0));
    float streakLen = clamp(rawLen, minLen, maxLen) * headOnScale;
    streakLen = max(streakLen, mix(0.10, 0.30, float(lod) * 0.5));

    // Native display-resolution pixel-calibrated droplet width (post-upscale pass).
    float physHalfWidth = (diamMm * 0.00110) * mix(1.0, 1.50, float(lod) * 0.5);
    float tanHalfFovY = max(params.eyeCamRelAndFov.w, 0.1);
    float displayH = max(params.displaySizeAndJitter.y, 1.0);
    float pixelWorldSize = (2.0 * viewDist * tanHalfFovY) / displayH;
    float minHalfWidth = pixelWorldSize * ((lod == 0u) ? 1.05 : ((lod == 1u) ? 0.95 : 1.00));
    float halfWidth = max(physHalfWidth, minHalfWidth);

    vec2 corner = QUAD_CORNERS[gl_VertexIndex];
    vec3 worldOffset = side * (corner.x * halfWidth) + streakDir * ((corner.y - 0.5) * streakLen);
    vec3 vertCamRel = centerPos + worldOffset;
    gl_Position = params.currUnjitteredVP * vec4(vertCamRel, 1.0);
    vUv = corner;

    // Initialize flat outputs (only provoking vertices 0 and 3 are read by the rasterizer).
    vDropShape = vec4(0.0);
    vDropOptics = vec4(0.0, 0.0, 0.0, -1.0);
    vRefrParams = vec4(1.0, 0.0, 0.0, 0.0);
    vBaseSkyBody = vec4(0.0, 0.0, 0.0, 1.0);
    vLocalBody = vec4(0.0);
    vGlintConst = vec4(0.0);
    vGlintNode = vec4(0.0);
    vFogAdd = vec4(0.0);

    // Evaluate all low-frequency per-drop lighting & screen-space basis ONLY on the 2 provoking vertices (0 and 3).
    if (gl_VertexIndex == 0 || gl_VertexIndex == 3) {
        bool isFar = (lod == 2u);
        bool isMid = (lod == 1u);
        float diamNorm = clamp((diamMm - 0.45) / 3.8, 0.0, 1.0);
        vDropShape = vec4(diamNorm, oscPhase, seedNorm, float(lod));

        bool camUnderwater = rainIsCameraUnderwater(params.flagsAndFrame);
        float snellVis = 1.0;
        if (camUnderwater) {
            // Aligned with WATER_IOR = 1.333 Snell critical angle (cosThetaC = 0.6612).
            snellVis = smoothstep(0.62, 0.70, dirCamToDrop.y);
            if (snellVis <= 0.005) {
                vDropOptics = vec4(0.0, 0.0, 0.0, 0.0);
                return;
            }
        }

        // Distance shell fade (eliminates popping at shell boundaries).
        float nearFade = smoothstep(0.60, 1.65, viewDist);
        float farFade = isFar
            ? (1.0 - smoothstep(32.0, 54.0, viewDist))
            : (isMid ? (1.0 - smoothstep(19.5, 28.5, viewDist)) : (1.0 - smoothstep(9.2, 13.0, viewDist)));
        float innerShellFade = isFar ? smoothstep(13.0, 18.0, viewDist) : (isMid ? smoothstep(5.0, 8.2, viewDist) : 1.0);
        float distFade = nearFade * farFade * innerShellFade;

        // Exact energy-conserving geometric pixel coverage (no 0.48/0.586 artificial inflation floor).
        float coverage = min(physHalfWidth / max(halfWidth, 1e-6), 1.0);

        // Center screen UV (reused for both perpScreenUv orientation and FroxelAccum lookup).
        vec4 ctrClip = params.currUnjitteredVP * vec4(centerPos, 1.0);
        vec2 ctrUv = vec2(0.5);
        if (ctrClip.w > 1e-4) {
            vec2 ctrNdc = ctrClip.xy / ctrClip.w;
            ctrUv = vec2(ctrNdc.x * 0.5 + 0.5, 0.5 - ctrNdc.y * 0.5);
        }

        // Refraction parameters (only used for close LOD0 drops).
        float refrW = (1.0 - smoothstep(6.5, 11.0, viewDist)) * step(float(lod), 0.5);
        float refrShift = 0.0085 * refrW * (0.65 + 0.35 * clamp(diamMm, 0.45, 3.0) * 0.33);
        vec2 perpScreenUv = vec2(1.0, 0.0);
        if (refrW > 0.01) {
            vec4 headClip = params.currUnjitteredVP * vec4(centerPos + streakDir * (0.5 * streakLen), 1.0);
            vec4 tailClip = params.currUnjitteredVP * vec4(centerPos - streakDir * (0.5 * streakLen), 1.0);
            if (headClip.w > 1e-4 && tailClip.w > 1e-4) {
                vec2 headNdc = headClip.xy / headClip.w;
                vec2 tailNdc = tailClip.xy / tailClip.w;
                vec2 headUv = vec2(headNdc.x * 0.5 + 0.5, 0.5 - headNdc.y * 0.5);
                vec2 tailUv = vec2(tailNdc.x * 0.5 + 0.5, 0.5 - tailNdc.y * 0.5);
                vec2 deltaUv = headUv - tailUv;
                float deltaLen = length(deltaUv);
                if (deltaLen > 1e-6) {
                    vec2 dirUv = deltaUv / deltaLen;
                    perpScreenUv = vec2(-dirUv.y, dirUv.x);
                    vec4 sideClip = params.currUnjitteredVP * vec4(centerPos + side * halfWidth, 1.0);
                    if (ctrClip.w > 1e-4 && sideClip.w > 1e-4) {
                        vec2 sideNdc = sideClip.xy / sideClip.w;
                        vec2 sideUv = vec2(sideNdc.x * 0.5 + 0.5, 0.5 - sideNdc.y * 0.5);
                        if (dot(perpScreenUv, sideUv - ctrUv) < 0.0) {
                            perpScreenUv = -perpScreenUv;
                        }
                    }
                }
            }
        }
        vRefrParams = vec4(perpScreenUv, refrW, refrShift);

        float rainStrength = params.camForwardAndRain.w;
        vec3 sunDir = normalize(params.sunDirAndElev.xyz);
        float sunSide = clamp(dot(side, sunDir), -1.0, 1.0);
        vec3 sunCol = params.sunColorAndIntensity.rgb * params.sunColorAndIntensity.w;
        float rawElev = params.sunDirAndElev.w;
        float dayFactor = clamp((rawElev + 0.08) * 3.0, 0.0, 1.0);

        vec3 skyDayAmb = textureLod(skyCloudEnvLUT, atmoOctEncodeHemi(vec3(0.0, 0.55, 0.0)), 0.0).rgb;
        float skyDayLum = dot(skyDayAmb, vec3(0.2126, 0.7152, 0.0722));
        skyDayAmb = mix(skyDayAmb, vec3(skyDayLum * 0.80, skyDayLum * 0.86, skyDayLum * 0.96), mix(0.35, 0.70, storm));
        skyDayAmb *= mix(0.82, 0.55, storm);

        float eyeSky = float(params.flagsAndFrame.w & 0xFF) / 255.0;
        vec3 nightSkyAmb = vec3(0.068, 0.095, 0.160) * (0.40 + 0.60 * eyeSky);
        vec3 skyAmb = mix(nightSkyAmb, skyDayAmb, dayFactor);

        float sunVis = evalRainSunVis(centerPos, sunDir);
        float cosFwd = dot(dirCamToDrop, sunDir);

        // p=1 forward Mie transmission lobe
        float p1Fwd = min(12.56637 * phaseHG(cosFwd, 0.60), 4.2);
        // p=2 physical ~2-deg primary Descartes rainbow around 42 deg with R/G/B dispersion
        vec3 dRain = (vec3(cosFwd) + vec3(0.7396, 0.7490, 0.7593)) / 0.023;
        vec3 p2Descartes = exp(-(dRain * dRain)) * 1.35;
        // p=0 all-angle spherical Fresnel external reflection
        float backAmt = max(-cosFwd, 0.0);
        float p0Fresnel = 0.30 + 0.45 * (backAmt * backAmt);

        float alignProj = dot(dirCamToDrop, streakDir);
        float perpSpec = sqrt(max(1.0 - alignProj * alignProj, 0.10));
        float motionGlint = mix(0.92, 1.22, clamp(speed / 12.0, 0.0, 1.0));

        vec3 ircCol = sampleIrcAirLod(centerPos);
        int lightChecks = isFar ? 2 : (isMid ? 4 : 6);
        vec3 localBody;
        vec3 localGlint;
        vec3 domLightDir;
        evalRainLightGrid(centerPos, dirCamToDrop, lightChecks, isFar, localBody, localGlint, domLightDir);
        evalRainDynamicLights(centerPos, dirCamToDrop, isFar, localBody, localGlint, domLightDir);
        if (params.blockFogAnchorAndCalib.w > 0.0) {
            vec3 bfRaw = sampleBlockFogFieldLod(params.blockFogAnchorAndCalib.xyz, centerPos);
            vec3 bfAtDrop = rainSoftKnee(bfRaw, 0.35);
            localBody = max(localBody, bfAtDrop * 0.46);
            localGlint = max(localGlint, bfAtDrop * 0.42);
        }

        // Orient specular filament and refractive shadow toward dominant local light when it outweighs sun/moon.
        float localLum = dot(localGlint + localBody, vec3(0.2126, 0.7152, 0.0722));
        float sunLum = dot(sunCol, vec3(0.2126, 0.7152, 0.0722)) * sunVis;
        float effectiveSide = sunSide;
        if (dot(domLightDir, domLightDir) > 1e-6 && localLum > sunLum * 0.35) {
            float localSide = clamp(dot(normalize(domLightDir), normalize(params.camRightAndNear.xyz)), -1.0, 1.0);
            effectiveSide = mix(sunSide, localSide, clamp(localLum / (localLum + sunLum * 0.6 + 0.15), 0.0, 0.85));
        }

        vec3 waterTint = mix(vec3(0.76, 0.86, 0.98), vec3(0.90, 0.95, 1.0), seedNorm);
        // Single overcast cloud attenuation (CPU double-dimming removed in RainParticleManager.java).
        float overcastDirect = mix(1.0, 0.45, clamp(rainStrength * 0.50 + storm * 0.50, 0.0, 1.0));
        float skyGlintSuppress = 1.0 / (1.0 + localLum * 2.5);

        float skyAmbWeight = mix(0.34, 0.24, dayFactor);
        vec3 mildBodySun = sunCol * (sunVis * overcastDirect * (0.06 + 0.07 * p1Fwd) * perpSpec);
        vec3 baseSkyBodyNoShadow = (skyAmb * (skyAmbWeight * mix(0.42, 1.0, skyGlintSuppress)) + ircCol * 0.38 + mildBodySun) * waterTint;
        float refractShadowScale = mix(0.42, 0.25, sunVis);

        // Reflected droplet radiance budget (energy-conserving Fresnel blend F*L_refl + (1-F)*L_refr in FS).
        vec3 causticSun = sunCol * (sunVis * overcastDirect * (p0Fresnel * 0.85 + p2Descartes * 1.20 + vec3(p1Fwd * 0.45)) * perpSpec * motionGlint);
        vec3 skyReflEnv = (skyAmb + ircCol * 0.35) * waterTint;
        vec3 glintConst = causticSun * waterTint + skyReflEnv * 0.65 + localGlint * 0.80;
        vec3 glintNodeTerm = skyReflEnv * 0.35 + localGlint * 0.45;

        // Per-drop opacity scale (everything independent of vUv / depthVis / skyBoost).
        float diamOpacity = mix(0.58, 0.96, diamNorm);
        float lodOpacity = isFar ? 0.36 : (isMid ? 0.54 : 0.78);
        float weatherOpacity = mix(0.75, 1.05, rainStrength) * mix(0.95, 1.18, storm);
        float litLift = localLum / (localLum + 0.45);
        float dayAlphaScale = mix(mix(0.65, 1.0, litLift), 1.0, dayFactor);
        float alphaScale = coverage * distFade * diamOpacity * lodOpacity * weatherOpacity * dayAlphaScale * 0.92;
        if (camUnderwater) {
            alphaScale *= snellVis * 0.75;
        }

        // Volumetric fog attenuation (FroxelAccum) + front BlockFog haze at drop center.
        float fogW = clamp(sqrt(clamp((viewDist - 0.5) / 319.5, 0.0, 1.0)), 0.01, 0.99);
        vec4 froxel = textureLod(FroxelAccum, vec3(clamp(ctrUv, vec2(0.001), vec2(0.999)), fogW), 0.0);
        float fogTrans = clamp(froxel.a, 0.20, 1.0);
        vec3 fogRgb = sanitizeRgb(froxel.rgb, HDR_CLAMP_MAX);
        vec3 frontBf = vec3(0.0);
        if (params.blockFogAnchorAndCalib.w > 0.0 && !camUnderwater) {
            int bfTaps = (viewDist > 12.0) ? 3 : 2;
            frontBf = marchFrontBlockFogLod(
                params.blockFogAnchorAndCalib.xyz,
                params.blockFogAnchorAndCalib.w,
                eyePos,
                dirCamToDrop,
                viewDist,
                params.camWorldPosAndTime.y,
                bfTaps
            );
        }

        vDropOptics = vec4(alphaScale, effectiveSide, refractShadowScale, camUnderwater ? (0.55 * snellVis) : -1.0);
        vBaseSkyBody = vec4(baseSkyBodyNoShadow, fogTrans);
        vLocalBody = vec4(localBody * 0.88, 0.0);
        vGlintConst = vec4(glintConst, 0.0);
        vGlintNode = vec4(glintNodeTerm, 0.0);
        vFogAdd = vec4(fogRgb + frontBf, 0.0);
    }
}
