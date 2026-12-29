#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/params.glsl"
#include "hybrid/common.glsl"
#include "hybrid/rain_common.glsl"

const float HDR_CLAMP_MAX = 24.0;

layout (binding = 0, std430) readonly buffer RainParamsBuf {
    HYBRID_RAIN_PARAMS_FIELDS
} params;

layout (binding = 3) uniform sampler2D GDepth;
layout (binding = 12) uniform sampler2D HdrSceneBg;

layout (location = 0) in vec2 vUv;             // x in [-1, 1], y in [0, 1]
layout (location = 1) flat in vec4 vDropShape; // x = diamNorm, y = oscPhase, z = seedNorm, w = float(lod)
layout (location = 2) flat in vec4 vDropOptics;// x = alphaScale, y = effectiveSide, z = refractShadowScale, w = uwScale (<0 above water)
layout (location = 3) flat in vec4 vRefrParams;// xy = perpScreenUv, z = refrW, w = refrShift
layout (location = 4) flat in vec4 vBaseSkyBody;// rgb = baseSkyBodyNoShadow, a = fogTrans
layout (location = 5) flat in vec4 vLocalBody; // rgb = localBody * 0.88
layout (location = 6) flat in vec4 vGlintConst;// rgb = constant glint radiance before soft knee
layout (location = 7) flat in vec4 vGlintNode; // rgb = glintNode-scaled radiance before soft knee
layout (location = 8) flat in vec4 vFogAdd;    // rgb = fogRgb + frontBf

layout (location = 0) out vec4 outColor;

void main() {
    float alphaScale = vDropOptics.x;
    if (alphaScale <= 0.0001) {
        discard;
    }

    // 1. Jitter-aligned 2x2 depth gather occlusion BEFORE shading (native display resolution vs internal gDepth).
    vec2 screenUv = gl_FragCoord.xy / max(params.displaySizeAndJitter.xy, vec2(1.0));
    float nearP = max(params.camRightAndNear.w, 0.02);
    float fragViewZ = rainLinearViewZ(gl_FragCoord.z, nearP);
    float sceneZ = 1e6;
    float depthVis = rainSampleDepthGatherVisibility(
        GDepth, screenUv, vec2(params.renderAndPoolSize.xy), params.displaySizeAndJitter.zw,
        fragViewZ, nearP, 0.25, sceneZ
    );
    if (depthVis <= 0.005) {
        discard;
    }
    bool isSkyBg = (sceneZ >= 1e5);

    float diamNorm = vDropShape.x;
    float oscPhase = vDropShape.y;
    float seedNorm = vDropShape.z;
    float lodF = vDropShape.w;
    bool isFar = (lodF > 1.5);
    bool isMid = (lodF > 0.5 && lodF <= 1.5);

    // 2. Cylindrical glass water cross-section & Garg & Nayar (2006) oscillatory streak profile.
    float ux = abs(vUv.x);
    float vy = vUv.y;

    float bodyCore = exp(-3.2 * ux * ux);

    float tailFade = smoothstep(0.0, isFar ? 0.24 : 0.18, vy);
    float headFade = 1.0 - smoothstep(isFar ? 0.74 : 0.89, 1.0, vy);
    float longEnv = tailFade * headFade;
    float dyLead = (vy - 0.84) / 0.11;
    float leadBead = exp(-(dyLead * dyLead)) * 0.85;

    float oscFreq = mix(8.5, 21.0, seedNorm);
    float oscWave = sin(vy * oscFreq + oscPhase) * 0.65
            + cos(vy * (oscFreq * 1.93) - oscPhase * 0.8) * 0.35;
    float bodyShimmer = clamp(0.76 + 0.24 * mix(0.35, 1.0, diamNorm) * oscWave, 0.42, 1.20);
    // Crisp oscillatory caustic nodes alternating with dark refractive glass troughs.
    float ow = max(oscWave, 0.0);
    float glintNode = (ow * ow * ow) * mix(0.45, 1.25, diamNorm);

    float crossProfile = bodyCore;
    if (isFar) {
        float strand = 0.68 + 0.32 * sin(vUv.x * 7.5 + seedNorm * 19.0 + vy * 2.0);
        crossProfile *= strand;
    }

    float shapeCore = crossProfile * longEnv * (0.78 + leadBead * 0.36) * bodyShimmer;
    if (shapeCore <= 0.012) {
        discard;
    }

    // 3. Per-pixel opacity using precomputed per-drop alphaScale.
    float skyBoost = isSkyBg ? 1.15 : 1.0;
    float alphaBody = shapeCore * depthVis * skyBoost * alphaScale;
    alphaBody = clamp(alphaBody, 0.0, isFar ? 0.22 : (isMid ? 0.32 : 0.44));
    if (alphaBody <= 0.0002) {
        discard;
    }

    // 4. Per-pixel asymmetric specular filament, refractive shadow, and depth-validated background refraction.
    float effectiveSide = vDropOptics.y;
    float specOffset = vUv.x - effectiveSide * 0.28;
    float specFilament = exp(-specOffset * specOffset * (isFar ? 7.5 : 16.0));
    float refractOffset = vUv.x + effectiveSide * 0.30;
    float refractShadow = exp(-refractOffset * refractOffset * 9.0) * 0.42;

    float refrW = vRefrParams.z;
    float refrValid = 0.0;
    vec3 refrBg = vec3(0.0);
    if (refrW > 0.01) {
        float refrShift = vRefrParams.w;
        vec2 refrUv = clamp(screenUv + vRefrParams.xy * (vUv.x * refrShift) + vec2(0.0, -refrShift * 0.45), vec2(0.002), vec2(0.998));
        float refrSceneZ = 1e6;
        float refrDepthVis = rainSampleDepthGatherVisibility(
            GDepth, refrUv, vec2(params.renderAndPoolSize.xy), params.displaySizeAndJitter.zw,
            fragViewZ, nearP, 0.25, refrSceneZ
        );
        float depthDeltaOk = (isSkyBg && refrSceneZ >= 1e5)
            ? 1.0
            : (1.0 - smoothstep(0.6, 2.5, abs(refrSceneZ - sceneZ) / max(min(sceneZ, refrSceneZ), 1.0)));
        refrValid = refrW * step(0.5, refrDepthVis) * depthDeltaOk;
        if (refrValid > 0.01) {
            refrBg = min(sanitizeRgb(texture(HdrSceneBg, refrUv).rgb, 8.0), vec3(4.5));
        }
    }

    // Strictly energy-conserving water droplet Fresnel shading: F * L_refl + (1 - F) * L_refr (IOR = 1.333).
    float cosThetaI = sqrt(max(1.0 - min(ux * ux, 1.0), 0.0));
    float omc = 1.0 - cosThetaI;
    float omc2 = omc * omc;
    float fresnel = clamp(0.02037 + (1.0 - 0.02037) * (omc2 * omc2 * omc), 0.0, 1.0);

    vec3 baseSkyBody = vBaseSkyBody.rgb * (1.0 - refractShadow * vDropOptics.z);
    vec3 L_refr = mix(baseSkyBody, refrBg, refrValid * 0.70) + vLocalBody.rgb;
    vec3 glintRad = rainSoftKnee(vGlintConst.rgb + vGlintNode.rgb * glintNode, 0.08);
    float specMask = clamp(0.35 + 0.65 * specFilament * (0.55 + 0.45 * leadBead), 0.0, 1.0);
    vec3 L_refl = glintRad * specMask;
    vec3 L_drop = mix(L_refr, L_refl, fresnel);

    if (vDropOptics.w >= 0.0) {
        vec3 uwTint = vec3(0.45, 0.78, 0.95) * vDropOptics.w;
        L_drop *= uwTint;
    }

    // 5. Apply precomputed FroxelAccum attenuation + front BlockFog haze.
    float fogTrans = vBaseSkyBody.a;
    L_drop = L_drop * fogTrans + vFogAdd.rgb;

    outColor = vec4(sanitizeRgb(L_drop * alphaBody, HDR_CLAMP_MAX), clamp(alphaBody, 0.0, 0.55));
}
