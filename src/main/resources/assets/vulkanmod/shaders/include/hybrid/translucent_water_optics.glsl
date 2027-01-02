#ifndef HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL
#define HYBRID_TRANSLUCENT_WATER_OPTICS_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere.glsl"

// Jerlov II / coastal optical water constants (589 nm IOR = 1.333, F0 = 0.02037).
const float WATER_IOR = 1.333;
const float WATER_F0 = 0.02037;
const vec3 WATER_SIGMA_T = vec3(0.34, 0.14, 0.11);

float curveSkyLight(float s) {
    return pow(smoothstep(0.02, 0.90, clamp(s, 0.0, 1.0)), 1.5);
}

float evalSkyGate(float skyLight) {
    float s = clamp(skyLight, 0.0, 1.0);
    return pow(smoothstep(0.14, 0.88, s), 1.35);
}

float fresnelPow5(float ndotv) {
    float f = 1.0 - ndotv;
    float f2 = f * f;
    return f2 * f2 * f;
}

vec3 sanitizeMul(vec3 m) {
    return vec3(
        (isnan(m.r) || isinf(m.r)) ? 1.0 : clamp(m.r, 0.0, 1.0),
        (isnan(m.g) || isinf(m.g)) ? 1.0 : clamp(m.g, 0.0, 1.0),
        (isnan(m.b) || isinf(m.b)) ? 1.0 : clamp(m.b, 0.0, 1.0)
    );
}

#if !defined(HYBRID_TRANSLUCENT_NO_WATER) || !HYBRID_TRANSLUCENT_NO_WATER
// Height-correlated Smith GGX sparkle BRDF * NdotL for water surface glints (pure dielectric WATER_F0).
float evalWaterSunGGX(vec3 N, vec3 V, vec3 L, float roughness) {
    float ndotl = max(dot(N, L), 0.0);
    if (ndotl <= 0.0) {
        return 0.0;
    }
    vec3 hRaw = V + L;
    float hLen = length(hRaw);
    if (hLen <= 1e-5) {
        return 0.0;
    }
    vec3 H = hRaw / hLen;
    float ndotv = max(dot(N, V), 0.001);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);
    float r = clamp(roughness, 0.03, 1.0);
    float a = r * r;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * denom * denom, 1e-6);
    float lambdaV = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    float lambdaL = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    float vis = 0.5 / max(lambdaV + lambdaL, 1e-5);
    float F = WATER_F0 + (1.0 - WATER_F0) * fresnelPow5(vdoth);
    return min(D * vis * F * ndotl, 24.0);
}

// Pure dielectric Schlick Fresnel for air-water interface (WATER_F0 = 0.02037, [0.0, 1.0], no contrast warp).
float evalWaterFresnel(vec3 Nw, vec3 V, vec3 refrCol, vec3 refl) {
    float ndotv = clamp(dot(Nw, V), 0.0, 1.0);
    return clamp(WATER_F0 + (1.0 - WATER_F0) * fresnelPow5(ndotv), 0.0, 1.0);
}
#endif

#if !defined(HYBRID_TRANSLUCENT_GLASS_ONLY) || !HYBRID_TRANSLUCENT_GLASS_ONLY
void initWaterDda(vec3 p, vec3 dir, out ivec3 voxel, out ivec3 stepDir, out vec3 tMax, out vec3 tDelta) {
    voxel = ivec3(floor(p));
    stepDir = ivec3(dir.x >= 0.0 ? 1 : -1, dir.y >= 0.0 ? 1 : -1, dir.z >= 0.0 ? 1 : -1);
    vec3 invDir = vec3(
        abs(dir.x) > 1e-5 ? (1.0 / dir.x) : 1e30,
        abs(dir.y) > 1e-5 ? (1.0 / dir.y) : 1e30,
        abs(dir.z) > 1e-5 ? (1.0 / dir.z) : 1e30
    );
    vec3 nextB = vec3(
        dir.x >= 0.0 ? float(voxel.x + 1) : float(voxel.x),
        dir.y >= 0.0 ? float(voxel.y + 1) : float(voxel.y),
        dir.z >= 0.0 ? float(voxel.z + 1) : float(voxel.z)
    );
    tMax = vec3(
        abs(dir.x) > 1e-5 ? (nextB.x - p.x) * invDir.x : 1e30,
        abs(dir.y) > 1e-5 ? (nextB.y - p.y) * invDir.y : 1e30,
        abs(dir.z) > 1e-5 ? (nextB.z - p.z) * invDir.z : 1e30
    );
    tDelta = vec3(
        abs(dir.x) > 1e-5 ? abs(invDir.x) : 1e30,
        abs(dir.y) > 1e-5 ? abs(invDir.y) : 1e30,
        abs(dir.z) > 1e-5 ? abs(invDir.z) : 1e30
    );
}
#endif

#if !defined(HYBRID_TRANSLUCENT_NO_WATER) || !HYBRID_TRANSLUCENT_NO_WATER
// Analytical wave-Hessian Jacobian caustics with depth-focused chromatic dispersion.
vec3 evalFastWaterCausticsRgb(vec2 xz, float depthM, float timeSec) {
    return evalWaveHessianCausticsRgb(xz, depthM, timeSec);
}
#endif

#if (!defined(HYBRID_TRANSLUCENT_GLASS_ONLY) || !HYBRID_TRANSLUCENT_GLASS_ONLY) || !(defined(HYBRID_USE_RT) && HYBRID_USE_RT)
// Screen-space perspective-correct linear + binary-search SSR using already-bound GDepth & HdrOpaqueBg.
// Continues marching past foreground occluders instead of terminating on the first failed thickness check.
vec4 traceWaterSSR(
    sampler2D gDepthTex, sampler2D hdrOpaqueBgTex, mat4 mvp, mat4 invCurrMVP,
    vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0
) {
    // Immediate early-out when reflection points backward toward camera or steeply into zenith sky.
    vec3 eyeCamRel = extractEyeCamRel(invCurrMVP);
    vec3 toEyeVec = eyeCamRel - originCamRel;
    float origLen = length(toEyeVec);
    vec3 toCam = (origLen > 1e-4) ? (toEyeVec / origLen) : vec3(0.0, 0.0, 1.0);
    float rDotCam = dot(R, toCam);
    if (rDotCam > 0.60 || R.y > 0.90) {
        return vec4(0.0);
    }
    float backRayFade = 1.0 - smoothstep(0.25, 0.60, rDotCam);

    vec4 clip0 = mvp * vec4(originCamRel, 1.0);
    if (clip0.w <= 0.05) {
        return vec4(0.0);
    }
    vec4 clipDir = mvp * vec4(R, 0.0);
    // Reject rays whose initial step crosses behind the near plane (clip w <= 0).
    if ((clip0.w + clipDir.w * 0.25) <= 0.05) {
        return vec4(0.0);
    }
    float tFar = 220.0;
    if (clipDir.w < -1e-5) {
        tFar = min(tFar, (0.15 - clip0.w) / clipDir.w);
        if (tFar <= 0.05) {
            return vec4(0.0);
        }
    }
    vec4 clipEnd = clip0 + clipDir * tFar;
    float invW0 = 1.0 / clip0.w;
    float invW1 = 1.0 / clipEnd.w;
    float z0 = clip0.z * invW0;
    float z1 = clipEnd.z * invW1;
    vec2 uvStart = vec2(clip0.x * invW0 * 0.5 + 0.5, 0.5 - clip0.y * invW0 * 0.5);
    vec2 uvEnd = vec2(clipEnd.x * invW1 * 0.5 + 0.5, 0.5 - clipEnd.y * invW1 * 0.5);
    vec2 duv = uvEnd - uvStart;
    if (dot(duv, duv) < 1e-8) {
        return vec4(0.0);
    }

    float sMax = 1.0;
    if (duv.x > 1e-6) sMax = min(sMax, (0.999 - uvStart.x) / duv.x);
    else if (duv.x < -1e-6) sMax = min(sMax, (0.001 - uvStart.x) / duv.x);
    if (duv.y > 1e-6) sMax = min(sMax, (0.999 - uvStart.y) / duv.y);
    else if (duv.y < -1e-6) sMax = min(sMax, (0.001 - uvStart.y) / duv.y);
    if (sMax <= 1e-4) {
        return vec4(0.0);
    }
    vec2 uvSpan = duv * sMax;
    if (dot(uvSpan, uvSpan) < 1e-6) {
        return vec4(0.0);
    }

    const int STEPS = 10;
    float jitter = ignHash(fragCoord);
    float sPrev = 0.0;
    float tPrev = 0.0;
    int refineBudget = 2;

    for (int i = 0; i < STEPS; ++i) {
        float u = (float(i) + 0.35 + 0.65 * jitter) / float(STEPS);
        float sCurr = sMax * (u * u * 0.72 + u * 0.28);
        vec2 suv = uvStart + duv * sCurr;
        float rayZ = mix(z0, z1, sCurr);
        if (rayZ <= 0.0 || rayZ >= 0.999999) {
            break;
        }
        float invW = mix(invW0, invW1, sCurr);
        float tCurr = (sCurr * tFar * invW1) / max(invW, 1e-6);
        float sceneD = textureLod(gDepthTex, suv, 0.0).r;
        if (sceneD < 0.999999 && rayZ >= sceneD) {
            float stepWorld = max(tCurr - tPrev, 0.25);
            float rayDistC = length((originCamRel + R * tCurr) - eyeCamRel);
            float sceneDistC = length(reconstructCamRelPos(invCurrMVP, suv, sceneD) - eyeCamRel);
            float coarseTol = max(1.2, min(tCurr * 0.28 + stepWorld * 1.1, 14.0));
            if ((rayDistC - sceneDistC) <= coarseTol && refineBudget > 0) {
                float lo = sPrev;
                float hi = sCurr;
                vec2 hitUV = suv;
                float hitD = sceneD;
                for (int b = 0; b < 3; ++b) {
                    float mid = 0.5 * (lo + hi);
                    vec2 uvm = uvStart + duv * mid;
                    float zm = mix(z0, z1, mid);
                    float dm = textureLod(gDepthTex, clamp(uvm, vec2(0.001), vec2(0.999)), 0.0).r;
                    if (dm < 0.999999 && zm >= dm) {
                        hi = mid;
                        hitUV = uvm;
                        hitD = dm;
                    } else {
                        lo = mid;
                    }
                }
                if (dot(hitUV - uv0, hitUV - uv0) >= 2.5e-7) {
                    float invWHit = mix(invW0, invW1, hi);
                    float tHit = (hi * tFar * invW1) / max(invWHit, 1e-6);
                    float rayDist = length((originCamRel + R * tHit) - eyeCamRel);
                    float sceneDist = length(reconstructCamRelPos(invCurrMVP, hitUV, hitD) - eyeCamRel);
                    float thicknessTol = max(0.45, min(tHit * 0.14 + stepWorld * 0.25, 3.5));
                    float deltaD = rayDist - sceneDist;
                    if (rayDist >= sceneDist - 0.18 && deltaD < thicknessTol) {
                        float edge = min(min(hitUV.x, 1.0 - hitUV.x), min(hitUV.y, 1.0 - hitUV.y));
                        float thickFade = 1.0 - smoothstep(thicknessTol * 0.65, thicknessTol, deltaD);
                        return vec4(textureLod(hdrOpaqueBgTex, hitUV, 0.0).rgb, smoothstep(0.0, 0.16, edge) * thickFade * backRayFade);
                    }
                    // Fallback: if sPrev was behind a foreground occluder, check if coarse endpoint sCurr itself is a tight hit
                    float fineTolC = max(0.45, min(tCurr * 0.14 + stepWorld * 0.25, 3.5));
                    float deltaDC = rayDistC - sceneDistC;
                    if (dot(suv - uv0, suv - uv0) >= 2.5e-7 && rayDistC >= sceneDistC - 0.18 && deltaDC < fineTolC) {
                        float edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
                        float thickFadeC = 1.0 - smoothstep(fineTolC * 0.65, fineTolC, deltaDC);
                        return vec4(textureLod(hdrOpaqueBgTex, suv, 0.0).rgb, smoothstep(0.0, 0.16, edge) * thickFadeC * backRayFade);
                    }
                    // Only spend refineBudget when refinement failed on a non-foreground candidate;
                    // foreground occluder rejections (ray passed behind a closer object) never exhaust budget.
                    if (deltaD < thicknessTol) {
                        refineBudget--;
                    }
                }
            }
            // Never abort on foreground occluders / failed thickness: continue marching!
        }
        sPrev = sCurr;
        tPrev = tCurr;
    }
    return vec4(0.0);
}

// 7-mip hierarchical Hi-Z SSR against hizDepth (mips 0..6) with full-res GDepth sub-pixel verification.
// Automatically falls back to traceWaterSSR(...) when hizDepthTex is a 1x1 dummy (e.g. underwater or specular OFF).
vec4 traceWaterSSRHiZ(
    sampler2D hizDepthTex, sampler2D gDepthTex, sampler2D hdrOpaqueBgTex,
    mat4 mvp, mat4 invCurrMVP,
    vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0, vec2 renderSizeF, int maxSteps
) {
    ivec2 hizSize = textureSize(hizDepthTex, 0);
    if (hizSize.x <= 1 || hizSize.y <= 1) {
        return traceWaterSSR(gDepthTex, hdrOpaqueBgTex, mvp, invCurrMVP, originCamRel, R, surfDist, fragCoord, uv0);
    }

    vec3 eyeCamRel = extractEyeCamRel(invCurrMVP);
    vec3 toEyeVec = eyeCamRel - originCamRel;
    float origLen = length(toEyeVec);
    vec3 toCam = (origLen > 1e-4) ? (toEyeVec / origLen) : vec3(0.0, 0.0, 1.0);
    float rDotCam = dot(R, toCam);
    if (rDotCam > 0.65 || R.y > 0.92) {
        return vec4(0.0);
    }
    float backRayFade = 1.0 - smoothstep(0.28, 0.65, rDotCam);

    vec4 startClip = mvp * vec4(originCamRel, 1.0);
    if (startClip.w <= 0.05) {
        return vec4(0.0);
    }
    float maxWorldT = 160.0;
    vec4 endClip = mvp * vec4(originCamRel + R * maxWorldT, 1.0);
    if (endClip.w <= 0.05) {
        float denom = endClip.w - startClip.w;
        if (abs(denom) < 1e-6) {
            return vec4(0.0);
        }
        // Solve for targetW strictly above the 0.05 guard to eliminate 50/50 FP32 rounding stipple dropouts.
        float targetW = (startClip.w > 0.16) ? 0.15 : (0.5 * (startClip.w + 0.05));
        maxWorldT = maxWorldT * max((targetW - startClip.w) / denom, 0.0);
        if (maxWorldT <= 0.05) {
            return vec4(0.0);
        }
        endClip = mvp * vec4(originCamRel + R * maxWorldT, 1.0);
        if (endClip.w <= 0.05) {
            return vec4(0.0);
        }
    }

    vec3 startNdc = startClip.xyz / startClip.w;
    vec3 endNdc = endClip.xyz / endClip.w;
    vec3 s0 = vec3(startNdc.x * 0.5 + 0.5, 0.5 - startNdc.y * 0.5, startNdc.z);
    vec3 s1 = vec3(endNdc.x * 0.5 + 0.5, 0.5 - endNdc.y * 0.5, endNdc.z);
    vec3 sd = s1 - s0;

    float aMin = 0.0;
    float aMax = 1.0;
    if (abs(sd.x) > 1e-6) {
        float tx0 = (0.0 - s0.x) / sd.x;
        float tx1 = (1.0 - s0.x) / sd.x;
        aMin = max(aMin, min(tx0, tx1));
        aMax = min(aMax, max(tx0, tx1));
    } else if (s0.x < 0.0 || s0.x > 1.0) {
        return vec4(0.0);
    }
    if (abs(sd.y) > 1e-6) {
        float ty0 = (0.0 - s0.y) / sd.y;
        float ty1 = (1.0 - s0.y) / sd.y;
        aMin = max(aMin, min(ty0, ty1));
        aMax = min(aMax, max(ty0, ty1));
    } else if (s0.y < 0.0 || s0.y > 1.0) {
        return vec4(0.0);
    }
    if (abs(sd.z) > 1e-6) {
        float tz0 = (0.0 - s0.z) / sd.z;
        float tz1 = (1.0 - s0.z) / sd.z;
        aMin = max(aMin, min(tz0, tz1));
        aMax = min(aMax, max(tz0, tz1));
    } else if (s0.z < 0.0 || s0.z > 1.0) {
        return vec4(0.0);
    }
    if (aMax <= aMin) {
        return vec4(0.0);
    }

    // Re-parameterize the screen-clipped segment [aMin, aMax] into t in [0, 1] before stepping
    // so near-plane rays with tiny aMax never teleport past cells.
    vec3 sc0 = s0 + sd * aMin;
    vec3 sc1 = s0 + sd * aMax;
    vec3 scd = sc1 - sc0;

    ivec2 renderSize = max(ivec2(round(renderSizeF)), ivec2(1));
    ivec2 halfSize = max(renderSize / 2, ivec2(1));
    vec2 hizScale = vec2(halfSize) / vec2(hizSize);
    vec3 h0 = vec3(sc0.xy * hizScale, sc0.z);
    vec3 hd = vec3(scd.xy * hizScale, scd.z);

    float pxLen = max(abs(hd.x) * float(hizSize.x), abs(hd.y) * float(hizSize.y));
    if (pxLen < 0.75) {
        return vec4(0.0);
    }
    float invPxLen = 1.0 / max(pxLen, 1.0);
    float minStepT = 0.25 * invPxLen;
    float epsStepT = 0.02 * invPxLen;
    float jitter = ignHash(fragCoord);
    float t = (1.25 + 0.5 * jitter) * invPxLen;
    if (t >= 1.0) {
        return vec4(0.0);
    }

    ivec2 startPx = clamp(ivec2(fragCoord), ivec2(0), renderSize - 1);
    int mip = (surfDist > 60.0) ? 3 : ((surfDist > 32.0) ? 2 : 1);

    for (int iter = 0; iter < maxSteps; ++iter) {
        if (t >= 1.0) {
            break;
        }
        vec2 currHizUV = h0.xy + hd.xy * t;
        if (any(lessThan(currHizUV, vec2(0.0))) || any(greaterThanEqual(currHizUV, hizScale))) {
            break;
        }

        ivec2 mipResI = max(hizSize >> mip, ivec2(1));
        vec2 mipRes = vec2(mipResI);
        ivec2 cell = clamp(ivec2(floor(currHizUV * mipRes)), ivec2(0), mipResI - 1);
        float cellMinZ = texelFetch(hizDepthTex, cell, mip).r;

        vec2 nextBound = vec2(
            hd.x >= 0.0 ? float(cell.x + 1) : float(cell.x),
            hd.y >= 0.0 ? float(cell.y + 1) : float(cell.y)
        ) / mipRes;
        float tx = (abs(hd.x) > 1e-7) ? ((nextBound.x - h0.x) / hd.x) : 1e30;
        float ty = (abs(hd.y) > 1e-7) ? ((nextBound.y - h0.y) / hd.y) : 1e30;
        float tCellExit = min(tx, ty);
        float tExitClamped = min(tCellExit, 1.0);

        float rayZEntry = h0.z + hd.z * t;
        float rayZExit = h0.z + hd.z * tExitClamped;
        float rayZMax = max(rayZEntry, rayZExit);

        if (rayZMax < cellMinZ) {
            float dtCell = max(tCellExit - t, 0.0);
            t += max(dtCell, minStepT) + epsStepT;
            mip = min(mip + 1, 6);
            continue;
        }

        if (hd.z > 0.0 && rayZEntry < cellMinZ && cellMinZ <= rayZExit) {
            float tCross = (cellMinZ - h0.z) / hd.z;
            if (tCross > t && tCross < tExitClamped) {
                t = tCross;
                rayZEntry = cellMinZ;
            }
        }

        if (mip > 0) {
            mip--;
            continue;
        }

        // At mip == 0, test entry and midpoint full-res depth texels along the half-res cell.
        float subTs[2] = float[2](t, 0.5 * (t + tExitClamped));
        ivec2 prevSubPx = ivec2(-1);
        for (int sub = 0; sub < 2; ++sub) {
            float subT = subTs[sub];
            vec2 sUV = clamp((h0.xy + hd.xy * subT) / hizScale, vec2(0.0), vec2(1.0));
            ivec2 sPx = clamp(ivec2(sUV * vec2(renderSize)), ivec2(0), renderSize - 1);
            if (sPx == startPx || sPx == prevSubPx) {
                continue;
            }
            prevSubPx = sPx;
            float sDepth = texelFetch(gDepthTex, sPx, 0).r;
            if (sDepth < 0.999999 && rayZMax >= sDepth) {
                vec2 hitCenterUV = (vec2(sPx) + 0.5) / vec2(renderSize);
                if (dot(hitCenterUV - uv0, hitCenterUV - uv0) < 2.5e-7) {
                    continue;
                }
                vec3 hitPos = reconstructCamRelPos(invCurrMVP, hitCenterUV, sDepth);
                vec3 hitRel = hitPos - originCamRel;
                float hitT = dot(hitRel, R);
                if (hitT > 0.05 && hitT <= 165.0) {
                    // Reject behind-glass / off-ray depth spikes via 3D perpendicular distance error.
                    vec3 perpVec = hitRel - R * hitT;
                    float maxPerp = clamp(0.12 + hitT * 0.04, 0.12, 1.8);
                    if (dot(perpVec, perpVec) > maxPerp * maxPerp) {
                        continue;
                    }
                    float tCross = (abs(hd.z) > 1e-6)
                            ? clamp((sDepth - h0.z) / hd.z, t, tExitClamped)
                            : subT;
                    vec2 sUVCross = clamp((h0.xy + hd.xy * tCross) / hizScale, vec2(0.0), vec2(1.0));
                    float zCross = clamp(h0.z + hd.z * tCross, 0.0, 0.99999);
                    vec3 rayPos = reconstructCamRelPos(invCurrMVP, sUVCross, zCross);
                    float deltaD = length(rayPos - eyeCamRel) - length(hitPos - eyeCamRel);
                    float maxThick = clamp(0.18 + hitT * 0.04, 0.18, 2.2);
                    if (deltaD >= -0.08 && deltaD <= maxThick) {
                        float edge = min(min(hitCenterUV.x, 1.0 - hitCenterUV.x), min(hitCenterUV.y, 1.0 - hitCenterUV.y));
                        float edgeFade = smoothstep(0.0, 0.16, edge);
                        float thickFade = 1.0 - smoothstep(maxThick * 0.65, maxThick, deltaD);
                        float alpha = edgeFade * thickFade * backRayFade;
                        if (alpha > 0.001) {
                            return vec4(textureLod(hdrOpaqueBgTex, hitCenterUV, 0.0).rgb, alpha);
                        }
                    }
                }
            }
        }

        float dtCell = max(tCellExit - t, 0.0);
        t += max(dtCell, minStepT) + epsStepT;
    }

    return vec4(0.0);
}

vec4 traceWaterSSRHiZ(
    sampler2D hizDepthTex, sampler2D gDepthTex, sampler2D hdrOpaqueBgTex,
    mat4 mvp, mat4 invCurrMVP,
    vec3 originCamRel, vec3 R, float surfDist, vec2 fragCoord, vec2 uv0, vec2 renderSizeF
) {
    return traceWaterSSRHiZ(
            hizDepthTex, gDepthTex, hdrOpaqueBgTex, mvp, invCurrMVP,
            originCamRel, R, surfDist, fragCoord, uv0, renderSizeF, 24);
}
#endif

#endif
