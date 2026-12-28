#ifndef HYBRID_ATMOSPHERE_PHYSICAL_GLSL
#define HYBRID_ATMOSPHERE_PHYSICAL_GLSL

#include "hybrid/common.glsl"

// Hillaire (EGSR 2020) "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique" planetary geometry, participating media, LUT UV mappings,
// and analytical celestial disc evaluation.
// Pure leaf math + LUT sampling helpers (no imageStore or hard-coded bindings).

const float ATMO_PI = 3.14159265359;
const float ATMO_INV_PI = 0.31830988618;
const float ATMO_TAU = 6.28318530718;

const float ATMO_BOTTOM_RADIUS_KM = 6360.0;
const float ATMO_TOP_RADIUS_KM = 6460.0;
const float ATMO_HEIGHT_KM = ATMO_TOP_RADIUS_KM - ATMO_BOTTOM_RADIUS_KM;

// Rayleigh scattering at sea level (km^-1), scale height 8.0 km
const vec3 ATMO_RAYLEIGH_SCAT = vec3(5.802e-3, 13.558e-3, 33.1e-3);
const float ATMO_RAYLEIGH_H_KM = 8.0;

// Mie scattering & absorption at sea level (km^-1), scale height 1.2 km
// True Hillaire EGSR 2020: sigma_ext = 4.40e-3 = 3.996e-3 + 0.404e-3 (omega0 = 0.908)
const float ATMO_MIE_SCAT_BASE = 3.996e-3;
const float ATMO_MIE_ABS_BASE = 0.404e-3;
const float ATMO_MIE_H_KM = 1.2;
const float ATMO_MIE_G = 0.80;

// Ozone absorption (km^-1), tent profile centered at 25.0 km, half-width 15.0 km
const vec3 ATMO_OZONE_ABS = vec3(0.650e-3, 1.881e-3, 0.085e-3);
const float ATMO_OZONE_CENTER_KM = 25.0;
const float ATMO_OZONE_HALF_WIDTH_KM = 15.0;

// Calibrates solar disc center peak to ~5.5x sunRadiance so disc sits cleanly in
// AgX HDR range alongside the diffraction solar corona and Bloom knee.
const float ATMO_SUN_DISC_PEAK_SCALE = 5.5;

struct AtmoMedium {
    vec3 rayleighScat;
    float mieScat;
    vec3 extinction;
};

AtmoMedium sampleAtmoMedium(float altitudeKm, float turbidity) {
    float h = max(altitudeKm, 0.0);
    float dR = exp(-h / ATMO_RAYLEIGH_H_KM);
    float dM = exp(-h / ATMO_MIE_H_KM);
    float dO = 0.0082 * (12.5 * exp(-h / 8.0) + 30.0 * exp(-((h - 18.0)*(h - 18.0)) / 80.0)
                       + 75.0 * exp(-((h - 23.5)*(h - 23.5)) / 50.0) + 50.0 * exp(-((h - 30.0)*(h - 30.0)) / 150.0));

    float turb = clamp(turbidity, 0.5, 6.0);
    AtmoMedium m;
    m.rayleighScat = ATMO_RAYLEIGH_SCAT * dR;
    m.mieScat = ATMO_MIE_SCAT_BASE * turb * dM;
    float mieAbs = ATMO_MIE_ABS_BASE * turb * dM;
    vec3 ozoneAbs = ATMO_OZONE_ABS * dO;
    m.extinction = m.rayleighScat + vec3(m.mieScat + mieAbs) + ozoneAbs;
    return m;
}

// Nearest non-negative intersection distance with a sphere centered at origin, or -1.0.
float atmoRaySphereNearest(vec3 ro, vec3 rd, float rad) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - rad * rad;
    float disc = b * b - c;
    if (disc < 0.0) {
        return -1.0;
    }
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    if (t0 >= 0.0) {
        return t0;
    }
    return (t1 >= 0.0) ? t1 : -1.0;
}

float atmoRayleighPhase(float cosTheta) {
    return (3.0 / (16.0 * ATMO_PI)) * (1.0 + cosTheta * cosTheta);
}

// Cornette-Shanks phase function normalized over the sphere.
float atmoMiePhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    float num = 3.0 * (1.0 - g2) * (1.0 + cosTheta * cosTheta);
    float den = 8.0 * ATMO_PI * (2.0 + g2) * denom * sqrt(denom);
    return num / max(den, 1e-6);
}

// Per-channel Cornette-Shanks phase for subtle chromatic Mie aureole.
vec3 atmoMiePhaseRgb(float cosTheta, vec3 gRgb) {
    return vec3(
        atmoMiePhase(cosTheta, gRgb.r),
        atmoMiePhase(cosTheta, gRgb.g),
        atmoMiePhase(cosTheta, gRgb.b)
    );
}

// Soft cool-steel overcast palette shared across sky-view and aerial perspective LUTs.
// Monotonic darkening: Clear 1.0 -> Rain ~0.28 -> Rain+Thunder ~0.174 (no storm double-crush).
vec3 applyAtmoWeatherPalette(vec3 col, float rain, float thunder, float storm, float sunElev) {
    float r = clamp(rain, 0.0, 1.0);
    float t = clamp(thunder, 0.0, 1.0);
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float desat = clamp(r * 0.72 + t * 0.22, 0.0, 0.88);
    vec3 overcastTint = mix(vec3(0.84, 0.90, 0.98), vec3(0.70, 0.78, 0.90), t);
    vec3 weatherTint = mix(vec3(1.0), overcastTint, clamp(r + t * 0.5, 0.0, 1.0));
    vec3 res = mix(col, vec3(lum) * weatherTint, desat);
    float darkScale = mix(1.0, 0.28, r) * mix(1.0, 0.62, t);
    res *= darkScale;
    return max(res, vec3(0.0));
}

// Natural golden-hour warmth and blue-hour twilight lift shared across sky/aerial LUTs.
vec3 applyAtmoArtisticTint(vec3 sky, float sunElev, float rain, bool isClassic) {
    float bhDelta = sunElev + 0.065;
    float blueHour = exp(-160.0 * bhDelta * bhDelta);
    if (isClassic) {
        float goldenW = clamp(1.0 - abs(sunElev - 0.14) / 0.30, 0.0, 1.0);
        goldenW *= goldenW;
        sky = mix(sky, sky * vec3(1.08, 0.97, 0.88), 0.25 * goldenW * (1.0 - rain * 0.7));
        sky *= 1.0 + 0.55 * blueHour;
        float luma = dot(sky, vec3(0.2126, 0.7152, 0.0722));
        float satBoost = 1.0 + (0.14 + 0.16 * blueHour) * (1.0 - rain * 0.85);
        sky = mix(vec3(luma), sky, satBoost);
    } else {
        float twilightW = exp(-95.0 * (sunElev - 0.025) * (sunElev - 0.025)) * (1.0 - rain * 0.75);
        sky = mix(sky, sky * vec3(1.04, 0.95, 0.90), 0.18 * twilightW);
        sky *= 1.0 + 0.32 * blueHour;
        float luma = dot(sky, vec3(0.2126, 0.7152, 0.0722));
        float satBoost = 1.0 + (0.08 + 0.10 * blueHour) * (1.0 - rain * 0.85);
        sky = mix(vec3(luma), sky, satBoost);
    }
    return max(sky, vec3(0.0));
}

vec3 applyAtmoArtisticTint(vec3 sky, float sunElev, float rain) {
    return applyAtmoArtisticTint(sky, sunElev, rain, true);
}

vec2 atmoUnitToSubUv(vec2 unitUv, vec2 res) {
    vec2 safeRes = max(res, vec2(1.0));
    return (clamp(unitUv, vec2(0.0), vec2(1.0)) * (safeRes - 1.0) + 0.5) / safeRes;
}

vec2 atmoSubUvToUnit(vec2 subUv, vec2 res) {
    vec2 denom = max(res - 1.0, vec2(1.0));
    return clamp((subUv * res - 0.5) / denom, vec2(0.0), vec2(1.0));
}

// Bruneton 2008 / Hillaire 2020 horizon-free Transmittance LUT parameterization.
vec2 atmoTransmittanceUvFromRMu(float r, float mu) {
    float rB = ATMO_BOTTOM_RADIUS_KM;
    float rT = ATMO_TOP_RADIUS_KM;
    float rSafe = clamp(r, rB, rT);
    float muSafe = clamp(mu, -1.0, 1.0);

    float H = sqrt(max(rT * rT - rB * rB, 0.0));
    float rho = sqrt(max(rSafe * rSafe - rB * rB, 0.0));

    float disc = rSafe * rSafe * (muSafe * muSafe - 1.0) + rT * rT;
    float d = max(0.0, -rSafe * muSafe + sqrt(max(disc, 0.0)));

    float dMin = rT - rSafe;
    float dMax = rho + H;
    float u = (d - dMin) / max(dMax - dMin, 1e-6);
    float v = rho / max(H, 1e-6);
    return clamp(vec2(u, v), vec2(0.0), vec2(1.0));
}

void atmoRMuFromTransmittanceUv(vec2 uv, out float r, out float mu) {
    float rB = ATMO_BOTTOM_RADIUS_KM;
    float rT = ATMO_TOP_RADIUS_KM;
    vec2 uvc = clamp(uv, vec2(0.0), vec2(1.0));

    float H = sqrt(max(rT * rT - rB * rB, 0.0));
    float rho = H * uvc.y;
    r = sqrt(rho * rho + rB * rB);

    float dMin = rT - r;
    float dMax = rho + H;
    float d = dMin + uvc.x * (dMax - dMin);
    mu = (d <= 1e-6) ? 1.0 : (H * H - rho * rho - d * d) / (2.0 * r * d);
    mu = clamp(mu, -1.0, 1.0);
}

vec3 atmoSampleTransmittance(sampler2D transLUT, float r, float mu) {
    vec2 unitUv = atmoTransmittanceUvFromRMu(r, mu);
    vec2 uv = atmoUnitToSubUv(unitUv, vec2(textureSize(transLUT, 0)));
    return sanitizeRgb(textureLod(transLUT, uv, 0.0).rgb, 1.0);
}

// Multi-scattering LUT parameterization: u maps cos(sunZenith) [-1,1], v maps altitude [0,H].
vec2 atmoMultiScatUvFromRMu(float r, float muS) {
    float u = clamp(0.5 + 0.5 * muS, 0.0, 1.0);
    float v = clamp((r - ATMO_BOTTOM_RADIUS_KM) / ATMO_HEIGHT_KM, 0.0, 1.0);
    return vec2(u, v);
}

vec3 atmoSampleMultiScat(sampler2D msLUT, float r, float muS) {
    vec2 unitUv = atmoMultiScatUvFromRMu(r, muS);
    vec2 uv = atmoUnitToSubUv(unitUv, vec2(textureSize(msLUT, 0)));
    return sanitizeRgb(textureLod(msLUT, uv, 0.0).rgb, 10.0);
}

void atmoSkyViewBasis(vec3 sunDir, out vec3 fwdXZ, out vec3 rightXZ) {
    vec2 sXZ = vec2(sunDir.x, sunDir.z);
    float sLen = length(sXZ);
    if (sLen > 1e-4) {
        fwdXZ = vec3(sXZ.x / sLen, 0.0, sXZ.y / sLen);
    } else {
        fwdXZ = vec3(0.0, 0.0, 1.0);
    }
    rightXZ = vec3(-fwdXZ.z, 0.0, fwdXZ.x);
}

// Sky-View LUT UV mapping: full [-PI, PI] azimuth centered at u=0.5 along sunDir XZ
// (seam-free around the solar aureole and asymmetric-moon safe), non-linear latitude
// concentrating texels near the horizon.
vec2 atmoSkyViewUvFromDir(vec3 dir, vec3 sunDir, float r) {
    float dLen = length(dir);
    vec3 d = (dLen > 1e-6) ? (dir / dLen) : vec3(0.0, 1.0, 0.0);
    vec3 fwdXZ, rightXZ;
    atmoSkyViewBasis(sunDir, fwdXZ, rightXZ);
    float c = dot(d, fwdXZ);
    float s = dot(d, rightXZ);
    float phi = (abs(c) + abs(s) > 1e-6) ? atan(s, c) : 0.0;
    float u = clamp(phi / ATMO_TAU + 0.5, 0.0, 1.0);
    float l = asin(clamp(d.y, -1.0, 1.0));
    float v = 0.5 + 0.5 * sign(l) * sqrt(abs(l) / (0.5 * ATMO_PI));
    return clamp(vec2(u, v), vec2(0.0), vec2(1.0));
}

vec3 atmoDirFromSkyViewUv(vec2 uv, vec3 sunDir) {
    vec2 uvc = clamp(uv, vec2(0.0), vec2(1.0));
    float phi = (uvc.x - 0.5) * ATMO_TAU;
    float nv = (uvc.y - 0.5) * 2.0;
    float l = sign(nv) * nv * nv * (0.5 * ATMO_PI);
    float cosL = cos(l);
    float sinL = sin(l);
    vec3 fwdXZ, rightXZ;
    atmoSkyViewBasis(sunDir, fwdXZ, rightXZ);
    return normalize(fwdXZ * (cosL * cos(phi)) + rightXZ * (cosL * sin(phi)) + vec3(0.0, sinL, 0.0));
}

// Wrap-free hemisphere octahedral encoding covering y in [-0.15, 1.0]
// for skyCloudEnvLUT (horizon + grazing water wave reflections).
// Exact inverse pair with atmoOctDecodeHemi.
vec2 atmoOctEncodeHemi(vec3 dir) {
    float dLen = length(dir);
    vec3 d = (dLen > 1e-6) ? (dir / dLen) : vec3(0.0, 1.0, 0.0);

    float t = clamp((d.y + 0.15) / 1.15, 0.0, 1.0);
    float rh = sqrt(max(1.0 - t * t, 0.0));
    vec2 dXZ = vec2(d.x, d.z);
    float xzLen = length(dXZ);
    vec2 hXZ = (xzLen > 1e-6) ? (dXZ * (rh / xzLen)) : vec2(0.0);
    vec3 h = vec3(hXZ.x, t, hXZ.y);

    float invL1 = 1.0 / max(abs(h.x) + abs(h.y) + abs(h.z), 1e-6);
    vec2 p = vec2(h.x, h.z) * invL1;
    vec2 uv = vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
    return clamp(uv, vec2(0.0), vec2(1.0));
}

vec3 atmoOctDecodeHemi(vec2 uv) {
    vec2 n = clamp(uv, vec2(0.0), vec2(1.0)) * 2.0 - 1.0;
    float px = (n.x + n.y) * 0.5;
    float pz = (n.x - n.y) * 0.5;
    float py = max(1.0 - abs(px) - abs(pz), 0.0);
    vec3 h = normalize(vec3(px, py, pz));

    float t = clamp(h.y, 0.0, 1.0);
    float dy = t * 1.15 - 0.15;
    float rd = sqrt(max(1.0 - dy * dy, 0.0));
    vec2 hXZ = vec2(h.x, h.z);
    float xzLen = length(hXZ);
    vec2 dXZ = (xzLen > 1e-6) ? (hXZ * (rd / xzLen)) : vec2(0.0);
    return normalize(vec3(dXZ.x, dy, dXZ.y));
}

// Sharp pixel-locked solar & lunar Mie aureole evaluated analytically using true unwarped rayDir.
// Kept out of skyViewLUT so distant terrain fog and water reflections stay free of false glare spots
// while sky pixels receive seamless, seam-free solar/lunar glare attenuated cleanly by clouds.
vec3 evalPhysicalCelestialAureole(
    vec3 rayDir,
    vec3 sunDir,
    vec3 moonDir,
    vec3 sunRad,
    vec3 moonRad,
    float sunElev,
    float moonPhaseFactor,
    float rain,
    float thunder,
    float cloudCover,
    sampler2D transLUT,
    float camR
) {
    float rLen = length(rayDir);
    if (rLen < 1e-6) {
        return vec3(0.0);
    }
    vec3 d = rayDir / rLen;

    float horizonFade = smoothstep(-0.012, 0.018, d.y);
    if (horizonFade <= 1e-5) {
        return vec3(0.0);
    }

    float r = clamp(rain, 0.0, 1.0);
    float th = clamp(thunder, 0.0, 1.0);
    float cc = clamp(cloudCover, 0.0, 1.0);
    float weatherAtten = (1.0 - 0.85 * r) * (1.0 - 0.55 * th) * (1.0 - 0.45 * smoothstep(0.65, 1.0, cc));
    if (weatherAtten <= 1e-5) {
        return vec3(0.0);
    }

    // Slant Mie optical depth along the viewing ray (smooth near horizon without blowing up).
    float mieTau = (ATMO_MIE_SCAT_BASE * ATMO_MIE_H_KM) / (max(d.y, 0.0) + 0.065);
    vec3 viewHorizonTrans = mix(vec3(1.0), atmoSampleTransmittance(transLUT, camR, max(d.y, 0.002)), 0.30);
    vec3 aureole = vec3(0.0);

    float sLen = length(sunDir);
    if (sLen > 1e-6 && sunElev > -0.10) {
        vec3 s = sunDir / sLen;
        float cosSun = dot(d, s);
        float fwdMask = smoothstep(0.0, 0.25, cosSun);
        float sunVis = smoothstep(-0.08, 0.02, sunElev);
        if (fwdMask > 1e-5 && sunVis > 1e-5) {
            vec3 pMSun = atmoMiePhaseRgb(cosSun, vec3(0.84, 0.855, 0.87));
            vec3 sunTrans = atmoSampleTransmittance(transLUT, camR, max(s.y, 0.002));
            aureole += max(sunRad, vec3(0.0)) * sunTrans * viewHorizonTrans * pMSun * (mieTau * 0.52 * sunVis * fwdMask);
        }
    }

    float nightWeight = 1.0 - smoothstep(-0.14, -0.01, sunElev);
    float mLen = length(moonDir);
    if (mLen > 1e-6 && nightWeight > 1e-4 && moonDir.y > -0.08) {
        vec3 m = moonDir / mLen;
        float cosMoon = dot(d, m);
        float fwdMaskM = smoothstep(0.0, 0.25, cosMoon);
        float moonVis = nightWeight * smoothstep(-0.06, 0.02, m.y);
        if (fwdMaskM > 1e-5 && moonVis > 1e-5) {
            vec3 pMMoon = atmoMiePhaseRgb(cosMoon, vec3(0.86, 0.87, 0.88));
            vec3 moonTrans = atmoSampleTransmittance(transLUT, camR, max(m.y, 0.002));
            vec3 moonEffRad = max(moonRad, vec3(0.0))
                            * vec3(0.86, 0.84, 1.16)
                            * (0.18 + 0.82 * clamp(moonPhaseFactor, 0.0, 1.0));
            aureole += moonEffRad * moonTrans * viewHorizonTrans * pMMoon * (mieTau * 2.4 * moonVis * fwdMaskM);
        }
    }

    aureole = max(aureole * (horizonFade * weatherAtten), vec3(0.0));
    // Luminance-preserving soft peak compression (avoids flat per-channel RGB clipping).
    float lum = dot(aureole, vec3(0.2126, 0.7152, 0.0722));
    if (lum > 1e-6) {
        aureole /= (1.0 + lum / 32.0);
    }
    return sanitizeRgb(aureole, 32.0);
}

// Analytical anti-aliased solar disc with physical power-law limb darkening and tight diffraction corona.
vec3 evalPhysicalSunDisc(
    vec3 rayDir,
    vec3 sunDir,
    float sunAngularRad,
    vec3 sunRadiance,
    sampler2D transLUT,
    float camR
) {
    float rLen = length(rayDir);
    float sLen = length(sunDir);
    if (rLen < 1e-6 || sLen < 1e-6) {
        return vec3(0.0);
    }
    vec3 d = rayDir / rLen;
    vec3 s = sunDir / sLen;
    if (dot(d, s) <= 0.0) {
        return vec3(0.0);
    }

    float dipY = -sqrt(max(2.0 * max(camR - ATMO_BOTTOM_RADIUS_KM, 0.002) / ATMO_BOTTOM_RADIUS_KM, 0.0));
    float horizonClip = smoothstep(dipY - 0.028, dipY + 0.008, d.y);
    if (horizonClip <= 1e-5) {
        return vec3(0.0);
    }

    float chord = length(d - s);
    float edgeChord = max(2.0 * sin(0.5 * max(sunAngularRad, 1e-4)), 1e-5);
    float rNorm = chord / edgeChord;
    if (rNorm >= 2.8) {
        return vec3(0.0);
    }

    float edge = 1.0 - smoothstep(0.97, 1.02, rNorm);
    vec3 discCol = vec3(0.0);
    if (rNorm <= 1.02) {
        float mu = sqrt(max(1.0 - min(rNorm * rNorm, 1.0), 0.0));
        vec3 limb = pow(vec3(max(mu, 1e-4)), vec3(0.429, 0.522, 0.614));
        discCol = limb * (edge * ATMO_SUN_DISC_PEAK_SCALE);
    }

    // Tight warm diffraction solar corona around disc rim (rNorm in [1.0, 2.6]).
    float corona = exp(-max(rNorm - 1.0, 0.0) * 4.2) * 0.30 * (1.0 - smoothstep(2.0, 2.6, rNorm)) * (1.0 - edge);

    vec3 trans = atmoSampleTransmittance(transLUT, camR, max(d.y, 0.002));
    vec3 sunOut = max(sunRadiance * (discCol + vec3(1.0, 0.94, 0.84) * corona) * trans * horizonClip, vec3(0.0));
    float sunLum = dot(sunOut, vec3(0.2126, 0.7152, 0.0722));
    if (sunLum > 48.0) {
        sunOut *= (48.0 / sunLum);
    }
    return sanitizeRgb(sunOut, 128.0);
}

// Analytical lunar sphere with procedural albedo/normal/cavity map,
// Lommel-Seeliger BRDF + Hapke opposition surge, lit-side rim glow, and Earthshine bounce.
vec3 evalPhysicalMoonDisc(
    vec3 rayDir,
    vec3 moonDir,
    vec3 moonRight,
    vec3 moonUp,
    vec3 moonSunLightDir,
    float moonAngularRad,
    float moonPhaseAngleRad,
    vec3 moonRadiance,
    float earthshineIntensity,
    sampler2D lunarMap2D,
    sampler2D transLUT,
    float camR,
    out float outMoonMask
) {
    outMoonMask = 0.0;
    float rLen = length(rayDir);
    float mLen = length(moonDir);
    if (rLen < 1e-6 || mLen < 1e-6) {
        return vec3(0.0);
    }
    vec3 d = rayDir / rLen;
    vec3 mDir = moonDir / mLen;
    if (dot(d, mDir) <= 0.0) {
        return vec3(0.0);
    }

    float dipY = -sqrt(max(2.0 * max(camR - ATMO_BOTTOM_RADIUS_KM, 0.002) / ATMO_BOTTOM_RADIUS_KM, 0.0));
    float horizonClip = smoothstep(dipY - 0.028, dipY + 0.008, d.y);
    if (horizonClip <= 1e-5) {
        return vec3(0.0);
    }

    float sinRad = max(sin(max(moonAngularRad, 1e-4)), 1e-5);
    vec3 right = normalize(moonRight);
    vec3 up = normalize(moonUp);
    vec3 towardCam = -mDir;

    float px = dot(d, right) / sinRad;
    float py = dot(d, up) / sinRad;
    float r2 = px * px + py * py;
    if (r2 >= 1.0) {
        return vec3(0.0);
    }

    float rim = 1.0 - smoothstep(0.94, 1.0, r2);
    outMoonMask = rim * horizonClip;
    float pz = sqrt(max(1.0 - r2, 0.0));

    vec2 luv = clamp(vec2(px, py) * 0.5 + 0.5, vec2(0.0), vec2(1.0));
    vec4 lSample = textureLod(lunarMap2D, luv, 0.0);

    float albedo = mix(0.05, 0.18, clamp(lSample.r, 0.0, 1.0));
    vec2 tPerturb = (lSample.gb * 2.0 - 1.0) * 0.55;
    float cavity = mix(0.82, 1.08, clamp(lSample.a, 0.0, 1.0));

    vec3 geomWorldN = normalize(right * px + up * py + towardCam * pz);
    vec3 localN = normalize(vec3(px + tPerturb.x, py + tPerturb.y, pz));
    vec3 worldN = normalize(right * localN.x + up * localN.y + towardCam * localN.z);

    vec3 lDir = normalize(moonSunLightDir);
    float muI = max(dot(worldN, lDir), 0.0);
    float muV = max(dot(worldN, -d), 0.0);
    float geomMuI = dot(geomWorldN, lDir);
    float terminatorMask = smoothstep(-0.04, 0.06, geomMuI);

    // Lommel-Seeliger BRDF + Hapke opposition surge (B0 = 0.85, hs = 0.06)
    float halfPhase = min(max(moonPhaseAngleRad, 0.0) * 0.5, 1.50);
    float opposition = 1.0 + 0.85 / (1.0 + tan(halfPhase) / 0.06);
    float ls = (muI / (muI + muV + 1e-4)) * opposition * terminatorMask;
    float edgeGlow = mix(1.0, 1.0 + 1.8 * (r2 * r2 * r2), terminatorMask);

    // Earthshine on shadowed hemisphere so the dark side of a crescent stays faintly visible
    float earthPhase = ATMO_PI - clamp(moonPhaseAngleRad, 0.0, ATMO_PI);
    float earthLam = (sin(earthPhase) + (ATMO_PI - earthPhase) * cos(earthPhase)) * ATMO_INV_PI;
    vec3 earthshine = albedo * vec3(0.58, 0.74, 1.0)
                    * (max(earthLam, 0.0) * 0.028 * max(earthshineIntensity, 0.0)
                    * (muV / (muV + 0.45)));

    vec3 lit = (vec3(albedo * ls * edgeGlow) + earthshine) * cavity * (moonRadiance * 22.0);
    vec3 trans = atmoSampleTransmittance(transLUT, camR, max(d.y, 0.002));
    return sanitizeRgb(lit * trans * outMoonMask, 24.0);
}

vec3 evalPhysicalMoonDisc(
    vec3 rayDir,
    vec3 moonDir,
    vec3 moonRight,
    vec3 moonUp,
    vec3 moonSunLightDir,
    float moonAngularRad,
    float moonPhaseAngleRad,
    vec3 moonRadiance,
    float earthshineIntensity,
    sampler2D lunarMap2D,
    sampler2D transLUT,
    float camR
) {
    float moonMask;
    return evalPhysicalMoonDisc(
        rayDir, moonDir, moonRight, moonUp, moonSunLightDir,
        moonAngularRad, moonPhaseAngleRad, moonRadiance, earthshineIntensity,
        lunarMap2D, transLUT, camR, moonMask
    );
}

vec3 evalLightningSkyDomeSlot(vec3 dir, vec4 slot) {
    if (slot.w <= 0.001) {
        return vec3(0.0);
    }
    vec3 toL = slot.xyz;
    float d = max(length(toL), 1.0);
    vec3 lDir = toL / d;
    float align = max(dot(dir, lDir), 0.0);
    float align2 = align * align;
    float align6 = align2 * align2 * align2;
    float cone = align6 * 1.85 + align2 * 0.55 + 0.22;
    float atten = slot.w / (1.0 + d * 0.0016);
    return vec3(0.68, 0.84, 1.0) * (atten * cone * 2.4);
}

// Broad directional lightning sky-dome glow across the 4-slot cam-rel pool.
vec3 evalLightningSkyDome(vec3 dir, vec4 l0, vec4 l1, vec4 l2, vec4 l3) {
    vec3 d = (length(dir) > 1e-5) ? normalize(dir) : vec3(0.0, 1.0, 0.0);
    vec3 glow = evalLightningSkyDomeSlot(d, l0)
              + evalLightningSkyDomeSlot(d, l1)
              + evalLightningSkyDomeSlot(d, l2)
              + evalLightningSkyDomeSlot(d, l3);
    return sanitizeRgb(glow, 24.0);
}

vec3 evalLightningSurfaceBounceSlot(vec3 n, vec4 slot) {
    if (slot.w <= 0.001) {
        return vec3(0.0);
    }
    vec3 toL = slot.xyz;
    float d = max(length(toL), 1.0);
    vec3 lDir = toL / d;
    float wrap = clamp(dot(n, lDir) * 0.45 + 0.55, 0.0, 1.0);
    float upBias = 0.55 + 0.45 * clamp(n.y, 0.0, 1.0);
    float atten = slot.w / (1.0 + d * 0.0016);
    return vec3(0.68, 0.84, 1.0) * (atten * wrap * upBias * 0.38);
}

// Smooth upward-biased ambient lightning bounce (no sharp dot(N, L)^6 rims on vertical normals).
vec3 evalLightningSurfaceBounce(vec3 N, vec4 l0, vec4 l1, vec4 l2, vec4 l3) {
    vec3 n = (length(N) > 1e-5) ? normalize(N) : vec3(0.0, 1.0, 0.0);
    vec3 bounce = evalLightningSurfaceBounceSlot(n, l0)
                + evalLightningSurfaceBounceSlot(n, l1)
                + evalLightningSurfaceBounceSlot(n, l2)
                + evalLightningSurfaceBounceSlot(n, l3);
    return sanitizeRgb(bounce, 16.0);
}

void accumLightningSurfaceSlot(
    vec3 camRelPos, vec3 N, vec3 V, float specPow, float wetSpecMask, vec4 slot,
    inout vec3 diff, inout vec3 spec
) {
    if (slot.w <= 0.001) {
        return;
    }
    vec3 toL = slot.xyz - camRelPos;
    float d = max(length(toL), 1.0);
    vec3 L = toL / d;
    float atten = slot.w / (1.0 + d * 0.0020);
    float ndotl = clamp(dot(N, L) * 0.45 + 0.55, 0.0, 1.0);
    diff += vec3(0.66, 0.82, 1.0) * (atten * ndotl * 1.85);
    if (wetSpecMask > 0.01) {
        vec3 hRaw = L + V;
        float hLen = length(hRaw);
        if (hLen > 1e-5) {
            float ndoth = max(dot(N, hRaw / hLen), 0.0);
            spec += vec3(0.74, 0.88, 1.0) * (atten * pow(ndoth, specPow) * wetSpecMask * 2.2);
        }
    }
}

// Instantaneous diffuse + wet-surface specular flash from the 4-slot lightning pool.
vec3 evalLightningSurfaceDirect(
    vec3 camRelPos, vec3 N, vec3 V, float rough, float wetSpecMask,
    vec4 l0, vec4 l1, vec4 l2, vec4 l3,
    out vec3 outSpec
) {
    vec3 diff = vec3(0.0);
    vec3 spec = vec3(0.0);
    float specPow = mix(24.0, 140.0, clamp(1.0 - rough, 0.0, 1.0));
    accumLightningSurfaceSlot(camRelPos, N, V, specPow, wetSpecMask, l0, diff, spec);
    accumLightningSurfaceSlot(camRelPos, N, V, specPow, wetSpecMask, l1, diff, spec);
    accumLightningSurfaceSlot(camRelPos, N, V, specPow, wetSpecMask, l2, diff, spec);
    accumLightningSurfaceSlot(camRelPos, N, V, specPow, wetSpecMask, l3, diff, spec);
    outSpec = sanitizeRgb(spec, 16.0);
    return sanitizeRgb(diff, 16.0);
}

// Canonical Overworld radial chunk-border fog transmittance shared by
// volumetric_composite.comp and terrain_translucent.fsh:
// - Uses true horizontal radial distance matching Minecraft's cylindrical chunk loading.
// - Smooth 2-stage atmospheric boundary curve reaching strictly 0.0 by dNorm = 0.995.
// - Preserves mountain ridge contrast over [0.55, 0.84], tapering completely to 0.0 by dNorm = 0.95.
// - 100% cave-guarded via skyBorderGate; never erases loaded ground directly beneath high-flying players.
float evalOverworldBorderFogTrans(
    vec3 camRelPos,
    vec3 rayDir,
    float fogEnd,
    float rainLevel,
    float skyBorderGate
) {
    if (skyBorderGate <= 0.001) {
        return 1.0;
    }
    float distXZ = length(camRelPos.xz);
    float dNorm = clamp(distXZ / max(fogEnd, 32.0), 0.0, 1.25);
    float dStart = mix(0.66, 0.54, clamp(rainLevel, 0.0, 1.0));
    float t = smoothstep(dStart, 1.0, dNorm);
    float tailTrans = exp(-3.4 * t * t) * (1.0 - smoothstep(0.86, 0.995, dNorm));
    // Mountain ridge silhouette preservation across [0.55, 0.84], tapered strictly to 0 by dNorm = 0.95.
    float elevM = clamp(rayDir.y * 5.0, 0.0, 1.0);
    float mntKeep = 0.55 * elevM * (2.0 - elevM) * (1.0 - smoothstep(0.74, 0.95, dNorm));
    tailTrans = mix(tailTrans, 1.0, mntKeep);
    return mix(1.0, tailTrans, skyBorderGate);
}

// Canonical glare-free, cloud-free Overworld border fog color sampled exclusively from skyViewLUT.
// Preserves exact azimuth so terrain dissolves into warm sunset gold toward the sun and cool
// rose/indigo opposite, while pulling upward mountain rays and steep downward altitude rays
// smoothly toward the horizon band at intermediate distances and converging identically to
// skyViewLUT(rayDir) as farFade -> 0 (0% seam at chunk borders from any altitude).
vec3 evalOverworldBorderFogColor(
    vec3 rayDir,
    vec3 sunDirXZ,
    float camR,
    float sunElev,
    float rainLevel,
    float farFade,
    sampler2D skyViewLUT
) {
    float rLen = length(rayDir);
    vec3 d = (rLen > 1e-6) ? (rayDir / rLen) : vec3(0.0, 0.0, 1.0);
    float xzLen = length(d.xz);
    vec2 horizXZ = (xzLen > 1e-5) ? (d.xz / xzLen) : vec2(1.0, 0.0);

    float clampedEvalY;
    if (d.y >= 0.0) {
        clampedEvalY = mix(d.y, min(d.y, 0.12) * 0.65, smoothstep(0.06, 0.35, d.y));
    } else {
        // C1-continuous monotonic horizon-band clamp for downward rays from high altitude.
        clampedEvalY = d.y / (1.0 - d.y * 12.5);
    }
    float liftW = smoothstep(0.0, 0.35, clamp(farFade, 0.0, 1.0));
    float minElev = 0.032 * (1.0 - clamp(rainLevel, 0.0, 1.0));
    float liftedClampedY = clampedEvalY + minElev * (1.0 - smoothstep(0.0, 0.14, abs(clampedEvalY)));
    float evalY = mix(d.y, liftedClampedY, liftW);
    float horizScale = sqrt(max(1.0 - evalY * evalY, 0.0));
    vec3 evalDir = normalize(vec3(horizXZ.x * horizScale, evalY, horizXZ.y * horizScale));
    return sanitizeRgb(
        textureLod(skyViewLUT, atmoSkyViewUvFromDir(evalDir, sunDirXZ, camR), 0.0).rgb,
        64.0
    );
}

#endif
