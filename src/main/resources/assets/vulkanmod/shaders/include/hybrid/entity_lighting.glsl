#ifndef HYBRID_ENTITY_LIGHTING_GLSL
#define HYBRID_ENTITY_LIGHTING_GLSL
#extension GL_GOOGLE_include_directive : enable

// Shared dynamic entity lights (DynamicLightsBuf, 1552 B) and analytical entity occlusion
// capsules (EntityCapsulesBuf, 1040 B) math helpers.
// Pure leaf helpers — never pass accelerationStructureEXT or rayQueryEXT as function parameters.

const uint DYN_LIGHT_FLAG_PLAYER_HELD    = 1u;
const uint DYN_LIGHT_FLAG_ENTITY_EMITTER = 2u;

struct DynamicLight {
    vec4 posCamRelAndRadius; // xyz = cam-rel pos, w = effective radius (10..18 blocks)
    vec4 colorAndPower;      // rgb = linear RGB, w = calibrated luminous power (emission * 0.14)
    vec4 fogAndFlags;        // x = fogStrength, y = fogRadius, z = shadowPriority, w = flags
};

struct EntityCapsule {
    vec4 p0AndRadius;        // xyz = bottom sphere center (cam-rel), w = radius
    vec4 p1AndStrength;      // xyz = top sphere center (cam-rel), w = occlusionStrength
};

#define HYBRID_DECLARE_DYN_LIGHTS_SSBO(bindingIdx) \
    layout (binding = bindingIdx, std430) readonly buffer DynamicLightsBuf { \
        uvec4 meta; \
        DynamicLight lights[32]; \
    } dynLights;

#define HYBRID_DECLARE_ENTITY_CAPSULES_SSBO(bindingIdx) \
    layout (binding = bindingIdx, std430) readonly buffer EntityCapsulesBuf { \
        uvec4 meta; \
        EntityCapsule capsules[32]; \
    } entityCapsules;

float evalDynamicLightAtten(float dist2, float radius) {
    float r2 = radius * radius;
    if (dist2 >= r2 || r2 <= 1e-4) {
        return 0.0;
    }
    float ratio2 = dist2 / r2;
    float win = max(0.0, 1.0 - ratio2 * ratio2);
    return (win * win) / (dist2 + 0.35);
}

float evalDynamicLightNdotL(vec3 N, vec3 L, uint matId) {
    float raw = dot(N, L);
    if (matId == 2u || matId == 5u) {
        return max(raw, 0.0) * 0.65 + max(-raw, 0.0) * 0.35;
    }
    if (matId == 8u) {
        // Energy-conserving wrap diffuse (wrap = 0.25) for soft organic skin/fur/fabric
        return clamp((raw + 0.25) / 1.5625, 0.0, 1.0);
    }
    return max(raw, 0.0);
}

#ifdef HYBRID_DYN_LIGHTS_BINDING
HYBRID_DECLARE_DYN_LIGHTS_SSBO(HYBRID_DYN_LIGHTS_BINDING)

vec3 evalDynamicLightsDiffuseMax(vec3 camRelPos, vec3 N, uint matId, uint maxLights) {
    uint cnt = min(dynLights.meta.x, min(maxLights, 32u));
    if (cnt == 0u) {
        return vec3(0.0);
    }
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
        float ndotl = evalDynamicLightNdotL(N, L, matId);
        if (ndotl <= 0.0) {
            continue;
        }
        accum += dl.colorAndPower.rgb * (dl.colorAndPower.w * atten * ndotl);
    }
    return accum;
}
#endif // HYBRID_DYN_LIGHTS_BINDING

#ifdef HYBRID_ENTITY_CAPSULES_BINDING
HYBRID_DECLARE_ENTITY_CAPSULES_SSBO(HYBRID_ENTITY_CAPSULES_BINDING)

float evalCapsuleIndirectVisibility(vec3 camRelPos, vec3 N, bool isEntity) {
    uint cnt = min(entityCapsules.meta.x, 32u);
    float camDist2 = dot(camRelPos, camRelPos);
    if (cnt == 0u || camDist2 > 1764.0) {
        return 1.0;
    }
    float sumOcc = 0.0;
    for (uint i = 0u; i < cnt; ++i) {
        EntityCapsule cap = entityCapsules.capsules[i];
        vec3 p0 = cap.p0AndRadius.xyz;
        vec3 p1 = cap.p1AndStrength.xyz;
        vec3 ab = p1 - p0;
        float ab2 = dot(ab, ab);
        float tSeg = (ab2 > 1e-6) ? clamp(dot(camRelPos - p0, ab) / ab2, 0.0, 1.0) : 0.0;
        vec3 C = p0 + ab * tSeg;
        vec3 di = C - camRelPos;
        float d2 = dot(di, di);
        float r = cap.p0AndRadius.w;
        float r2 = r * r;
        // Self-occlusion guard prevents mobs from darkening themselves
        if (isEntity && d2 < (r * 1.35) * (r * 1.35)) {
            continue;
        }
        if (d2 > r2 * 49.0) {
            continue;
        }
        float invD = inversesqrt(max(d2, 1e-4));
        float nl = max(0.0, dot(N, di * invD));
        if (nl <= 0.0) {
            continue;
        }
        float fade = 1.0 - smoothstep(r2 * 9.0, r2 * 49.0, d2);
        float occ = nl * (r2 / max(d2 + r2 * 0.35, 1e-4)) * cap.p1AndStrength.w * fade;
        sumOcc += occ;
    }
    float camFade = 1.0 - smoothstep(1024.0, 1764.0, camDist2);
    return 1.0 - min(sumOcc * camFade, 0.72);
}

// Wright (SIGGRAPH 2015) directional cone-capsule shadow for volumetric fog god-rays.
float evalCapsuleDirectionalShadow(vec3 camRelPos, vec3 lightDir, float tanHalfAngle) {
    uint cnt = min(entityCapsules.meta.x, 32u);
    float camDist2 = dot(camRelPos, camRelPos);
    if (cnt == 0u || camDist2 > 1764.0) {
        return 1.0;
    }
    float vis = 1.0;
    for (uint i = 0u; i < cnt; ++i) {
        EntityCapsule cap = entityCapsules.capsules[i];
        vec3 p0 = cap.p0AndRadius.xyz;
        vec3 p1 = cap.p1AndStrength.xyz;
        float r = cap.p0AndRadius.w;
        vec3 ab = p1 - p0;
        vec3 ao = camRelPos - p0;
        float ab2 = dot(ab, ab);
        float dAb = dot(lightDir, ab);
        float dAo = dot(lightDir, ao);
        float abAo = dot(ab, ao);
        float denom = ab2 - dAb * dAb;
        float s;
        if (ab2 <= 1e-6) {
            s = 0.0;
        } else if (denom <= 1e-4) {
            s = (dAb >= 0.0) ? 1.0 : 0.0;
        } else {
            s = clamp((abAo - dAb * dAo) / denom, 0.0, 1.0);
        }
        vec3 C = p0 + ab * s;
        vec3 oc = C - camRelPos;
        float t = dot(oc, lightDir);
        if (t <= 0.15) {
            continue;
        }
        vec3 perp = oc - lightDir * t;
        float distToRay = length(perp);
        float coneR = t * tanHalfAngle;
        float shadowTerm = smoothstep(-r, r, distToRay - coneR);
        float capVis = mix(1.0, shadowTerm, cap.p1AndStrength.w);
        vis *= capVis;
        if (vis <= 0.25) {
            vis = 0.25;
            break;
        }
    }
    float camFade = 1.0 - smoothstep(1024.0, 1764.0, camDist2);
    return mix(1.0, max(vis, 0.25), camFade);
}
#endif // HYBRID_ENTITY_CAPSULES_BINDING

#endif // HYBRID_ENTITY_LIGHTING_GLSL
