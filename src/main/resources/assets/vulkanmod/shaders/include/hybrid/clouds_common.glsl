#ifndef HYBRID_CLOUDS_COMMON_GLSL
#define HYBRID_CLOUDS_COMMON_GLSL

#include "hybrid/common.glsl"
#include "hybrid/atmosphere_physical.glsl"

// Photon v1.4-inspired 5-layer volumetric cloud math, spherical/cylindrical shell
// intersection, Klein-Nishina + HG phase functions, strictly convergent 8-octave
// multi-scattering cascade, aerial perspective, and warped Beer Shadow Map sampling.
// Pure leaf functions: NO bindings, NO imageStore, NO global SSBO references.

const float CLOUD_SCALE = 10.0;
const float CLOUD_SEA_LEVEL_Y = 63.0;
const float CLOUD_PLANET_RADIUS_M = 6360000.0;
const float CLOUD_COVERAGE_MAP_SCALE = 150000.0;
const float CLOUD_COVERAGE_MAP_DISTORTION = 0.8;

struct CloudLayerResult {
    vec3 scattering;
    float ambientScatter;
    float transmittance;
    float apparentDistM;
};

CloudLayerResult makeEmptyCloudResult() {
    CloudLayerResult r;
    r.scattering = vec3(0.0);
    r.ambientScatter = 0.0;
    r.transmittance = 1.0;
    r.apparentDistM = 1e6;
    return r;
}

CloudLayerResult blendCloudLayers(CloudLayerResult oldL, CloudLayerResult newL) {
    bool newInFront = newL.apparentDistM < oldL.apparentDistM;

    vec3 scatBehind = newInFront ? oldL.scattering : newL.scattering;
    vec3 scatFront  = newInFront ? newL.scattering : oldL.scattering;
    float ambBehind = newInFront ? oldL.ambientScatter : newL.ambientScatter;
    float ambFront  = newInFront ? newL.ambientScatter : oldL.ambientScatter;
    float tFront    = newInFront ? newL.transmittance : oldL.transmittance;

    CloudLayerResult outR;
    outR.scattering     = scatFront + tFront * scatBehind;
    outR.ambientScatter = ambFront + tFront * ambBehind;
    outR.transmittance  = oldL.transmittance * newL.transmittance;
    float tBehind = newInFront ? oldL.transmittance : newL.transmittance;
    float wFront  = clamp(1.0 - tFront, 0.0, 1.0);
    float wBehind = tFront * clamp(1.0 - tBehind, 0.0, 1.0);
    float wSum    = wFront + wBehind;
    float dFront  = newInFront ? newL.apparentDistM : oldL.apparentDistM;
    float dBehind = newInFront ? oldL.apparentDistM : newL.apparentDistM;
    outR.apparentDistM = (wSum > 1e-4) ? ((wFront * dFront + wBehind * dBehind) / wSum) : 1e6;
    return outR;
}

// ---------- Photon Shaping Primitives ----------

float cloudLinearStep(float edge0, float edge1, float x) {
    float denom = edge1 - edge0;
    if (abs(denom) < 1e-6) {
        return (x >= edge1) ? 1.0 : 0.0;
    }
    return clamp((x - edge0) / denom, 0.0, 1.0);
}

float cloudDampen(float x) {
    x = clamp(x, 0.0, 1.0);
    return x * (2.0 - x);
}

float cloudLift(float x, float amount) {
    x = max(x, 0.0);
    return (x + x * amount) / (1.0 + x * amount);
}

float cloudCubicSmooth(float x) {
    x = clamp(x, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

vec2 cloudRot2D(vec2 p, float c, float s) {
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

// Analytical 2D Perlin gradient & curl (Inigo Quilez / Photon curl2D).
vec2 cloudHash22(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p)));
    uint h0 = hashUint(q.x * 0x9E3779B9u ^ hashUint(q.y * 0x85EBCA6Bu + 17u));
    uint h1 = hashUint(h0 + 0xC2B2AE35u);
    vec2 r = vec2(h0 & 0x00FFFFFFu, h1 & 0x00FFFFFFu) * (1.0 / 16777216.0);
    return r * 2.0 - 1.0;
}

// Spec-safe Euclidean modulo without negative-operand OpSRem (Vulkan UB without maintenance8).
int cloudWrapMod(int a, int period) {
    uint p = uint(period);
    if (a >= 0) {
        return int(uint(a) % p);
    }
    uint r = uint(-a) % p;
    return (r == 0u) ? 0 : int(p - r);
}

vec2 cloudPerlinGrad2D(vec2 coord, int period) {
    vec2 i = floor(coord);
    vec2 f = fract(coord);

    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 u  = f3 * f * (35.0 + f * (-84.0 + f * (70.0 - 20.0 * f)));
    vec2 omf = 1.0 - f;
    vec2 du = 140.0 * f3 * (omf * omf * omf);

    ivec2 ip = ivec2(i);
    int x0 = (period > 0) ? cloudWrapMod(ip.x, period) : ip.x;
    int y0 = (period > 0) ? cloudWrapMod(ip.y, period) : ip.y;
    int x1 = (period > 0) ? ((x0 + 1 >= period) ? 0 : (x0 + 1)) : (ip.x + 1);
    int y1 = (period > 0) ? ((y0 + 1 >= period) ? 0 : (y0 + 1)) : (ip.y + 1);

    vec2 g0 = cloudHash22(vec2(float(x0), float(y0)));
    vec2 g1 = cloudHash22(vec2(float(x1), float(y0)));
    vec2 g2 = cloudHash22(vec2(float(x0), float(y1)));
    vec2 g3 = cloudHash22(vec2(float(x1), float(y1)));

    float v0 = dot(g0, f - vec2(0.0, 0.0));
    float v1 = dot(g1, f - vec2(1.0, 0.0));
    float v2 = dot(g2, f - vec2(0.0, 1.0));
    float v3 = dot(g3, f - vec2(1.0, 1.0));

    return g0
         + u.x * (g1 - g0)
         + u.y * (g2 - g0)
         + u.x * u.y * (g0 - g1 - g2 + g3)
         + du * (u.yx * (v0 - v1 - v2 + v3) + vec2(v1, v2) - v0);
}

vec2 cloudCurl2D(vec2 coord, int period) {
    vec2 gradient = cloudPerlinGrad2D(coord, period);
    return vec2(gradient.y, -gradient.x);
}

vec2 cloudCurl2DRot(vec2 coord, float c, float s, vec2 phase, int period) {
    vec2 g = cloudPerlinGrad2D(cloudRot2D(coord, c, s) + phase, period);
    return cloudRot2D(vec2(g.y, -g.x), c, -s);
}

// ---------- Phase Functions & Scattering ----------

float phaseKleinNishina(float cosTheta, float e) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    float eSafe = max(e, 1e-3);
    return eSafe / (2.0 * ATMO_PI * max(eSafe - eSafe * mu + 1.0, 1e-4) * log(2.0 * eSafe + 1.0));
}

float evalCloudPhaseSingle(float cosTheta) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    // Exact unit-integral convex combination (0.48 + 0.30 + 0.22 == 1.00).
    return 0.48 * phaseKleinNishina(mu, 2600.0)
         + 0.30 * phaseHG(mu, 0.80)
         + 0.22 * phaseHG(mu, -0.35);
}

float evalCloudPhaseMulti(float cosTheta, vec3 g) {
    float mu = clamp(cosTheta, -1.0, 1.0);
    return 0.65 * phaseHG(mu, g.x)
         + 0.10 * phaseHG(mu, g.y)
         + 0.25 * phaseHG(mu, -g.z);
}

#ifdef HYBRID_CLOUDS_FP16
float16_t phaseHG16(float16_t mu, float16_t g) {
    float16_t g2 = g * g;
    float16_t denom = max(1.0hf + g2 - 2.0hf * g * mu, 1e-3hf);
    float16_t invS = inversesqrt(denom);
    return (1.0hf - g2) * (invS * invS * invS) * float16_t(1.0 / (4.0 * 3.14159265));
}

float16_t evalCloudPhaseMulti16(float16_t mu, f16vec3 g) {
    return 0.65hf * phaseHG16(mu, g.x)
         + 0.10hf * phaseHG16(mu, g.y)
         + 0.25hf * phaseHG16(mu, -g.z);
}
#endif

// Strictly energy-conserving Nubis-style powder suppression factor in [0.0, 1.0].
float evalCloudPowder(float dEff, float cosTheta) {
    float d = max(dEff, 0.0);
    float powder = clamp(1.0 - exp(-2.0 * d), 0.0, 1.0);
    float f = clamp(cosTheta * 0.5 + 0.5, 0.0, 1.0);
    return mix(powder, 1.0, 0.72 * f * f);
}

// Energy-conserving 8-octave multi-scattering cascade:
// - Optically thin limit (tau -> 0): converges strictly to 1.0x single-scattering.
// - Optically thick limit (tau -> inf): normalized octave partition ensures albedo <= omega0 <= 1.0.
vec2 evalCloudScattering8OctPrecomp(
    float density,
    float tauLight,
    float tauSky,
    float tauGround,
    float extCoeff,
    float scatCoeff,
    float stepT,
    float cosTheta,
    float bouncedLight,
    float l0Shadow,
    float stratusBlend,
    float anisoDecay,
    float extDecay,
    float octScale,
    float basePhase
) {
    float omega0 = clamp(scatCoeff / max(extCoeff, 1e-4), 0.0, 1.0);
    float oneMinusT = 1.0 - clamp(stepT, 0.0, 1.0);
    if (omega0 <= 1e-5 || oneMinusT <= 1e-6) {
        return vec2(0.0);
    }

    float negExtLog2 = -1.44269504 * max(extCoeff, 0.0);
    float dEff = density + density * max(stratusBlend, 0.0);
    float mu = clamp(cosTheta, -1.0, 1.0);
    float powder = evalCloudPowder(dEff, mu);
    float ambPowder = evalCloudPowder(dEff, 0.0);

    const float isoPhase = 1.0 / (4.0 * ATMO_PI);
    // Physical multi-scattering reflectance lift: Octave 0 stays exact 1.0x single-scattering,
    // while octaves k=1..7 normalize toward conservative semi-infinite cloud diffuse reflectance
    // ~0.86/PI (3.45 * isoPhase) and ambient sky hemisphere bounce ~4.20x so sunlit cumulus tops
    // reach ~0.80-0.92 diffuse albedo instead of collapsing to ~12% charcoal grey.
    const float MS_DIR_GAIN = 3.45;
    const float MS_AMB_GAIN = 4.20;
    vec3 tLKG = max(vec3(tauLight, tauSky, tauGround), vec3(0.0));
    float shadowMix = clamp(l0Shadow, 0.0, 1.0);
    float directWeight = 1.0 - 0.70 * shadowMix;
    float groundWeight = isoPhase * bouncedLight;
    float skyShadowWeight = isoPhase * shadowMix * 0.35;
    // Open fair-weather cumulus undersides couple to atmospheric horizon/side sky via tauGround;
    // solid overcast stratus & storm decks suppress side-sky fill to keep storm bellies moody.
    float baseSkyFrac = mix(0.55, 0.18, clamp(max(stratusBlend, shadowMix), 0.0, 1.0));

    // Octave 0: exact single-scattering (converges to 1.0x as tau -> 0).
    vec3 eLKG0 = exp2(negExtLog2 * tLKG);
    vec2 scattering = vec2(
        eLKG0.x * basePhase * directWeight + eLKG0.z * groundWeight + eLKG0.y * skyShadowWeight,
        eLKG0.y + baseSkyFrac * eLKG0.z
    );

    // Multi-scattering gate: vanishes cleanly as density -> 0 & tau -> 0 (optically thin wisps stay
    // exact 1.0x single-scattering), while allowing dense sunlit cloud tops (small tauLight, high
    // local bulk density) to attain full semi-infinite multi-scatter reflectance without rim inversion.
    float localBulkGate = clamp(1.0 - exp(-3.2 * max(dEff, 0.0)), 0.0, 1.0);
    vec3 msGateLKG = max(vec3(1.0) - eLKG0, vec3(localBulkGate));
    float r = clamp(octScale, 0.0, 0.55) * omega0;
    if (r > 1e-4) {
        float r2 = r * r;
        float r4 = r2 * r2;
        float r7 = r4 * r2 * r;
        float invGeom1to7 = (1.0 - r) / max(r * (1.0 - r7), 1e-6);

        float wOct = r * invGeom1to7;
        float msNegExtLog2 = negExtLog2 * extDecay;
#ifdef HYBRID_CLOUDS_FP16
        float16_t mu16 = float16_t(mu);
        float16_t omega0_16 = float16_t(omega0);
        float16_t r16 = float16_t(r);
        float16_t anisoDecay16 = float16_t(anisoDecay);
        float16_t directW16 = float16_t(directWeight);
        float16_t groundW16 = float16_t(groundWeight);
        float16_t skyShadW16 = float16_t(skyShadowWeight);
        float16_t baseSkyFrac16 = float16_t(baseSkyFrac);
        float16_t msDirGain16 = float16_t(MS_DIR_GAIN);
        float16_t msAmbGain16 = float16_t(MS_AMB_GAIN);
        float16_t wOct16 = float16_t(wOct);
        f16vec3 msGate16 = f16vec3(msGateLKG);
        f16vec3 phaseG16 = f16vec3(exp2(vec3(-0.73696559, -0.15200309, -1.73696559) * (1.0 + min(tLKG.x, 32.0))));
        float16_t phase16 = evalCloudPhaseMulti16(mu16, phaseG16);
        float16_t pDir16 = float16_t(powder);
        float16_t pAmb16 = float16_t(ambPowder);
        f16vec2 msAccum16 = f16vec2(0.0hf);

        for (int i = 1; i < 5; ++i) {
            f16vec3 expArg16 = f16vec3(max(msNegExtLog2 * tLKG, vec3(-14.0)));
            f16vec3 eLKG16 = exp2(expArg16) * msGate16;
            // Restrict powder darkening strictly to low order (k=1); high-order isotropic
            // multi-scattering (k=2..7) stays uncrushed for full conservative cloud reflectance.
            float16_t ordDirP16 = (i == 1) ? pDir16 : 1.0hf;
            float16_t ordAmbP16 = (i == 1) ? pAmb16 : 1.0hf;
            float16_t dirW16 = wOct16 * omega0_16 * msDirGain16 * ordDirP16;
            float16_t ambW16 = wOct16 * omega0_16 * msAmbGain16 * ordAmbP16;
            msAccum16.x += dirW16 * (eLKG16.x * phase16 * directW16
                                   + eLKG16.z * groundW16
                                   + eLKG16.y * skyShadW16);
            msAccum16.y += ambW16 * (eLKG16.y + baseSkyFrac16 * eLKG16.z);

            wOct16 *= r16;
            msNegExtLog2 *= extDecay;
            if (i < 4) {
                phaseG16 *= anisoDecay16;
                phase16 = evalCloudPhaseMulti16(mu16, phaseG16);
            }
        }

        // Closed-form tail folding octaves 5..7 (exact geometric complement of octaves 1..4).
        float tailGeom = 1.0 + r + r2;
        float rExt = r * extDecay;
        float tailExtScale = (1.0 + rExt + rExt * rExt) / max(tailGeom, 1e-6);
        f16vec3 eTail16 = exp2(f16vec3(max((msNegExtLog2 * tailExtScale) * tLKG, vec3(-14.0)))) * msGate16;
        float16_t tailWeight16 = wOct16 * float16_t(tailGeom) * omega0_16;
        float16_t tailPhase16 = mix(float16_t(isoPhase), phase16, anisoDecay16 * 0.85hf);
        msAccum16.x += (tailWeight16 * msDirGain16) * (eTail16.x * tailPhase16 * directW16
                                                     + eTail16.z * groundW16
                                                     + eTail16.y * skyShadW16);
        msAccum16.y += (tailWeight16 * msAmbGain16) * (eTail16.y + baseSkyFrac16 * eTail16.z);
        scattering += vec2(msAccum16);
#else
        vec3 phaseG = exp2(vec3(-0.73696559, -0.15200309, -1.73696559) * (1.0 + tLKG.x));
        float phase = evalCloudPhaseMulti(mu, phaseG);

        for (int i = 1; i < 5; ++i) {
            vec3 eLKG = exp2(msNegExtLog2 * tLKG) * msGateLKG;
            float ordDirP = (i == 1) ? powder : 1.0;
            float ordAmbP = (i == 1) ? ambPowder : 1.0;
            float dirW = wOct * omega0 * MS_DIR_GAIN * ordDirP;
            float ambW = wOct * omega0 * MS_AMB_GAIN * ordAmbP;
            scattering.x += dirW * (eLKG.x * phase * directWeight
                                  + eLKG.z * groundWeight
                                  + eLKG.y * skyShadowWeight);
            scattering.y += ambW * (eLKG.y + baseSkyFrac * eLKG.z);

            wOct *= r;
            msNegExtLog2 *= extDecay;
            if (i < 4) {
                phaseG *= anisoDecay;
                phase = evalCloudPhaseMulti(mu, phaseG);
            }
        }

        // Closed-form tail folding octaves 5..7 (exact geometric complement of octaves 1..4).
        float tailGeom = 1.0 + r + r2;
        float rExt = r * extDecay;
        float tailExtScale = (1.0 + rExt + rExt * rExt) / max(tailGeom, 1e-6);
        vec3 eTail = exp2((msNegExtLog2 * tailExtScale) * tLKG) * msGateLKG;
        float tailWeight = wOct * tailGeom * omega0;
        float tailPhase = mix(isoPhase, phase, anisoDecay * 0.85);
        scattering.x += (tailWeight * MS_DIR_GAIN) * (eTail.x * tailPhase * directWeight
                                                    + eTail.z * groundWeight
                                                    + eTail.y * skyShadowWeight);
        scattering.y += (tailWeight * MS_AMB_GAIN) * (eTail.y + baseSkyFrac * eTail.z);
#endif
    }

    scattering.y *= isoPhase;
    return scattering * (omega0 * oneMinusT);
}

// Lightweight 2-octave energy-conserving scattering fast-path for dark overcast storm nights
// (sunElev < -0.06 && lightLum < 0.12 && rain > 0.4): exact Octave 0 single-scattering + closed-form
// multi-scatter octave folding the geometric pool k=1..7, preserving ambientScatter (.y) for lightning.
vec2 evalCloudScattering2OctFast(
    float density,
    float tauLight,
    float tauSky,
    float tauGround,
    float extCoeff,
    float scatCoeff,
    float stepT,
    float cosTheta,
    float bouncedLight,
    float l0Shadow,
    float stratusBlend,
    float extDecay,
    float octScale,
    float basePhase
) {
    float omega0 = clamp(scatCoeff / max(extCoeff, 1e-4), 0.0, 1.0);
    float oneMinusT = 1.0 - clamp(stepT, 0.0, 1.0);
    if (omega0 <= 1e-5 || oneMinusT <= 1e-6) {
        return vec2(0.0);
    }

    float negExtLog2 = -1.44269504 * max(extCoeff, 0.0);
    float dEff = density + density * max(stratusBlend, 0.0);
    float mu = clamp(cosTheta, -1.0, 1.0);
    float powder = evalCloudPowder(dEff, mu);
    float ambPowder = evalCloudPowder(dEff, 0.0);

    const float isoPhase = 1.0 / (4.0 * ATMO_PI);
    const float MS_DIR_GAIN = 3.45;
    const float MS_AMB_GAIN = 4.20;
    vec3 tLKG = max(vec3(tauLight, tauSky, tauGround), vec3(0.0));
    float shadowMix = clamp(l0Shadow, 0.0, 1.0);
    float directWeight = 1.0 - 0.70 * shadowMix;
    float groundWeight = isoPhase * bouncedLight;
    float skyShadowWeight = isoPhase * shadowMix * 0.35;
    float baseSkyFrac = mix(0.55, 0.18, clamp(max(stratusBlend, shadowMix), 0.0, 1.0));

    // Octave 0: exact single-scattering (converges to 1.0x as tau -> 0).
    vec3 eLKG0 = exp2(negExtLog2 * tLKG);
    vec2 scattering = vec2(
        eLKG0.x * basePhase * directWeight + eLKG0.z * groundWeight + eLKG0.y * skyShadowWeight,
        eLKG0.y + baseSkyFrac * eLKG0.z
    );

    // Octave 1: closed-form multi-scattering pool with effective geometric extinction scale.
    float localBulkGate = clamp(1.0 - exp(-3.2 * max(dEff, 0.0)), 0.0, 1.0);
    vec3 msGateLKG = max(vec3(1.0) - eLKG0, vec3(localBulkGate));
    float r = clamp(octScale, 0.0, 0.55) * omega0;
    if (r > 1e-4) {
        float msExtScale = extDecay * (1.0 - r) / max(1.0 - r * extDecay, 1e-4);
        vec3 eMs = exp2(max((negExtLog2 * msExtScale) * tLKG, vec3(-14.0))) * msGateLKG;
        float pDirMs = mix(powder, 1.0, 0.65);
        float pAmbMs = mix(ambPowder, 1.0, 0.65);
        float msPhase = mix(isoPhase, basePhase, 0.22);
        scattering.x += (omega0 * MS_DIR_GAIN * pDirMs) * (eMs.x * msPhase * directWeight
                                                         + eMs.z * groundWeight
                                                         + eMs.y * skyShadowWeight);
        scattering.y += (omega0 * MS_AMB_GAIN * pAmbMs) * (eMs.y + baseSkyFrac * eMs.z);
    }

    scattering.y *= isoPhase;
    return scattering * (omega0 * oneMinusT);
}

vec2 evalCloudScattering8Oct(
    float density,
    float tauLight,
    float tauSky,
    float tauGround,
    float extCoeff,
    float scatCoeff,
    float stepT,
    float cosTheta,
    float bouncedLight,
    float l0Shadow,
    float stratusBlend,
    float anisoDecay,
    float extDecay,
    float octScale
) {
    float basePhase = evalCloudPhaseSingle(clamp(cosTheta, -1.0, 1.0));
    return evalCloudScattering8OctPrecomp(
        density, tauLight, tauSky, tauGround,
        extCoeff, scatCoeff, stepT, cosTheta, bouncedLight,
        l0Shadow, stratusBlend, anisoDecay, extDecay, octScale, basePhase
    );
}

// ---------- Cloud-Space Geometry Intersection (Meters, Planet-Centered) ----------

// Numerically stable Lagrange-identity sphere intersection for R ~ 6.36e6 m in float32.
bool intersectCloudSphereM(vec3 roM, vec3 rd, float radM, out float t0, out float t1) {
    float b = dot(roM, rd);
    vec3 perp = roM - b * rd;
    float dPerp = length(perp);
    float diff = radM - dPerp;
    if (diff < 0.0) {
        t0 = -1.0;
        t1 = -1.0;
        return false;
    }
    float s = sqrt(max(diff * (radM + dPerp), 0.0));
    t0 = -b - s;
    t1 = -b + s;
    return (t1 >= 0.0);
}

bool intersectCloudShellM(
    vec3 roM,
    vec3 rd,
    float rBotM,
    float rTopM,
    out float tNearM,
    out float tFarM
) {
    tNearM = 0.0;
    tFarM = 0.0;

    float tTop0, tTop1;
    if (!intersectCloudSphereM(roM, rd, rTopM, tTop0, tTop1)) {
        return false;
    }

    float tBot0, tBot1;
    bool hitBot = intersectCloudSphereM(roM, rd, rBotM, tBot0, tBot1);
    float r = length(roM);
    float b = dot(roM, rd);

    if (r < rBotM) {
        // Below shell: enter bottom sphere going outward, exit top sphere.
        tNearM = max(tBot1, 0.0);
        tFarM = tTop1;
        return tFarM > tNearM;
    } else if (r <= rTopM) {
        // Inside shell: exit bottom sphere if looking down into it, else top sphere.
        tNearM = 0.0;
        if (hitBot && tBot0 >= 0.0 && b < 0.0) {
            tFarM = tBot0;
        } else {
            tFarM = tTop1;
        }
        return tFarM > 0.0;
    } else {
        // Above shell: enter top sphere, exit bottom sphere (if hit) or far top sphere.
        if (tTop0 <= 0.0) {
            return false;
        }
        tNearM = tTop0;
        if (hitBot && tBot0 > 0.0) {
            tFarM = tBot0;
        } else {
            tFarM = tTop1;
        }
        return tFarM > tNearM;
    }
}

// Dual-segment spherical shell intersection returning 0, 1, or 2 disjoint forward segments.
// Handles downward-grazing rays starting inside or above the shell that exit rBotM without
// hitting rPlanetM and re-enter the far side of the shell [tBot1, tTop1].
int intersectCloudShellDualM(
    vec3 roM,
    vec3 rd,
    float rBotM,
    float rTopM,
    float rPlanetM,
    out float tNear0,
    out float tFar0,
    out float tNear1,
    out float tFar1
) {
    tNear0 = 0.0;
    tFar0 = 0.0;
    tNear1 = 0.0;
    tFar1 = 0.0;

    float tTop0, tTop1;
    if (!intersectCloudSphereM(roM, rd, rTopM, tTop0, tTop1)) {
        return 0;
    }

    float tBot0, tBot1;
    bool hitBot = intersectCloudSphereM(roM, rd, rBotM, tBot0, tBot1);
    float tP0, tP1;
    bool hitPlanet = intersectCloudSphereM(roM, rd, rPlanetM, tP0, tP1);
    bool blocksBelow = hitPlanet && tP0 > 0.0;
    float r = length(roM);
    float b = dot(roM, rd);

    if (r < rBotM) {
        if (blocksBelow) {
            return 0;
        }
        tNear0 = max(tBot1, 0.0);
        tFar0 = tTop1;
        return (tFar0 > tNear0) ? 1 : 0;
    } else if (r <= rTopM) {
        if (hitBot && tBot0 >= 0.0 && b < 0.0) {
            if (tBot0 <= 1e-3) {
                if (!blocksBelow && tTop1 > tBot1) {
                    tNear0 = max(tBot1, 0.0);
                    tFar0 = tTop1;
                    return (tFar0 > tNear0) ? 1 : 0;
                }
                return 0;
            }
            tNear0 = 0.0;
            if (!blocksBelow && tTop1 > tBot1) {
                if (tBot1 > tBot0 + 1e-3) {
                    tFar0 = tBot0;
                    tNear1 = tBot1;
                    tFar1 = tTop1;
                    return 2;
                }
                tFar0 = tTop1;
                return (tFar0 > 0.0) ? 1 : 0;
            }
            tFar0 = tBot0;
            return (tFar0 > 0.0) ? 1 : 0;
        }
        tNear0 = 0.0;
        tFar0 = tTop1;
        return (tFar0 > 0.0) ? 1 : 0;
    } else {
        if (tTop0 <= 0.0) {
            return 0;
        }
        tNear0 = tTop0;
        if (hitBot && tBot0 > tTop0) {
            if (!blocksBelow && tTop1 > tBot1) {
                if (tBot1 > tBot0 + 1e-3) {
                    tFar0 = tBot0;
                    tNear1 = tBot1;
                    tFar1 = tTop1;
                    return 2;
                }
                tFar0 = tTop1;
                return (tFar0 > tNear0) ? 1 : 0;
            }
            tFar0 = tBot0;
            return (tFar0 > tNear0) ? 1 : 0;
        }
        tFar0 = tTop1;
        return (tFar0 > tNear0) ? 1 : 0;
    }
}

bool intersectCylinderShellM(
    vec3 roM,
    vec3 rd,
    float rInnerM,
    float rOuterM,
    out float tNearM,
    out float tFarM
) {
    tNearM = 0.0;
    tFarM = 0.0;

    float a = dot(rd.xz, rd.xz);
    float rXZ = length(roM.xz);
    if (a < 1e-8) {
        if (rXZ >= rInnerM && rXZ <= rOuterM) {
            tNearM = 0.0;
            tFarM = 1e6;
            return true;
        }
        return false;
    }

    float invA = 1.0 / a;
    float b = dot(roM.xz, rd.xz);
    float discOut = b * b - a * (rXZ - rOuterM) * (rXZ + rOuterM);
    if (discOut < 0.0) {
        return false;
    }
    float sOut = sqrt(max(discOut, 0.0));
    float tOut0 = (-b - sOut) * invA;
    float tOut1 = (-b + sOut) * invA;
    if (tOut1 <= 0.0) {
        return false;
    }

    float discIn = b * b - a * (rXZ - rInnerM) * (rXZ + rInnerM);
    bool hitIn = (discIn >= 0.0);
    float sIn = hitIn ? sqrt(max(discIn, 0.0)) : 0.0;
    float tIn0 = (-b - sIn) * invA;
    float tIn1 = (-b + sIn) * invA;

    if (rXZ < rInnerM) {
        tNearM = max(tIn1, 0.0);
        tFarM = tOut1;
        return tFarM > tNearM;
    } else if (rXZ <= rOuterM) {
        tNearM = 0.0;
        tFarM = (hitIn && tIn0 > 0.0) ? tIn0 : tOut1;
        return tFarM > 0.0;
    } else {
        if (tOut0 <= 0.0) {
            return false;
        }
        tNearM = tOut0;
        tFarM = (hitIn && tIn0 > 0.0) ? tIn0 : tOut1;
        return tFarM > tNearM;
    }
}

// ---------- Coverage Map Projection ----------

vec2 projectCumulusCoverageMap(vec3 posCloud) {
    vec2 p = posCloud.xz / (0.5 * CLOUD_COVERAGE_MAP_SCALE);
    p /= CLOUD_COVERAGE_MAP_DISTORTION * length(p) + (1.0 - CLOUD_COVERAGE_MAP_DISTORTION);
    return p * 0.5 + 0.5;
}

vec2 unprojectCumulusCoverageMap(vec2 uv) {
    vec2 p = uv * 2.0 - 1.0;
    float d = CLOUD_COVERAGE_MAP_DISTORTION;
    float denom = max(1.0 - length(p) * d, 0.02);
    p *= (1.0 - d) / denom;
    return p * (0.5 * CLOUD_COVERAGE_MAP_SCALE);
}

// ---------- 5-Layer Cloud Density Evaluators ----------

float evalCumulusLocalCoverage(
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    sampler2D noise2D,
    float midBankAmt
) {
    // Differential wind: 0.50x macro front, 1.00x cloud complexes (exact M=4e6 / 2e6 wrapping)
    vec2 pMacro = posXZ + camCloudXZ + 0.50 * advectL0XZ;
    vec2 p = posXZ + camCloudXZ + advectL0XZ;

    // 2-stage strong anti-tiling domain warp
    float warp1X = textureLod(noise2D, fract(pMacro * 0.0000040 + vec2(0.31, 0.73)), 0.0).r - 0.5; // exact 2e6->8, 4e6->16
    float warp1Z = textureLod(noise2D, fract(pMacro * 0.0000040 + vec2(0.67, 0.19)), 0.0).r - 0.5;
    vec2 warp1 = vec2(warp1X, warp1Z) * 11000.0;

    vec2 pW2 = cloudRot2D(p, -21.0 / 29.0, 20.0 / 29.0) * 0.0000145; // exact M=4e6 wrap (-42, 40)
    float warp2X = textureLod(noise2D, fract(pW2 + vec2(0.13, 0.59)), 0.0).r - 0.5;
    float warp2Z = textureLod(noise2D, fract(pW2 + vec2(0.79, 0.23)), 0.0).r - 0.5;
    vec2 warp2 = vec2(warp2X, warp2Z) * 4800.0;
    vec2 pw = p + warp1 + warp2;

    // Macro weather front: creates sweeping cloud complexes and wide crisp blue clearings
    float nF1 = textureLod(noise2D, fract(cloudRot2D(pMacro,   5.0 / 13.0, 12.0 / 13.0) * 0.0000065 + vec2(0.11, 0.47)), 0.0).r; // exact 2e6->(5,12)
    float nF2 = textureLod(noise2D, fract(cloudRot2D(pMacro, -12.0 / 13.0,  5.0 / 13.0) * 0.0000130 + vec2(0.37, 0.19)), 0.0).a; // exact 2e6->(-24,10)
    float macroFront = cloudLinearStep(0.24, 0.76, 0.60 * nF1 + 0.40 * nF2);

    // Non-tiling shape field (coprime ratio 1.912x, zero Worley-5 dot grid)
    float nC1 = textureLod(noise2D, fract(cloudRot2D(pw, -15.0 / 17.0,  8.0 / 17.0) * 0.0000170 + vec2(0.23, 0.61)), 0.0).a; // exact M=4e6 wrap (-60, 32)
    float nC2 = textureLod(noise2D, fract(cloudRot2D(pw,   5.0 / 13.0, 12.0 / 13.0) * 0.0000325 + vec2(0.53, 0.17)), 0.0).a; // exact M=4e6 wrap (50, 120)
    float shapeField = 0.58 * nC1 + 0.42 * nC2;

    float stratusBlend = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float covCu = 0.0;
    float covSt = 0.0;

    if (stratusBlend < 0.999) {
        float cBase = mix(l0CoverageAndBlend.x, l0CoverageAndBlend.y, macroFront);
        covCu = cloudLinearStep(1.0 - cBase, 1.0, shapeField);
        float mb = clamp(midBankAmt, 0.0, 1.0);
        if (mb > 1e-3) {
            float bankZone = smoothstep(0.30, 0.72, macroFront);
            float cBank = clamp(cBase * mix(0.16, 1.95, bankZone), 0.0, 0.96);
            float covBank = cloudLinearStep(1.0 - cBank, 1.0, 0.66 * nC1 + 0.34 * nC2);
            covCu = mix(covCu, covBank, mb);
        }
    }
    if (stratusBlend > 0.001) {
        float nStorm = textureLod(noise2D, fract(cloudRot2D(pw, 7.0 / 25.0, 24.0 / 25.0) * 0.0000250 + vec2(0.41, 0.71)), 0.0).r; // exact M=4e6 wrap (28, 96)
        float baseSt = cloudCubicSmooth(cloudLinearStep(
            0.82 - l0CoverageAndBlend.x * 0.68,
            1.05,
            1.35 * (0.45 + 0.55 * macroFront) * l0CoverageAndBlend.y
        ));
        float stormField = 0.48 * nC1 + 0.32 * nC2 + 0.20 * nStorm;
        float undulation = mix(0.05, 1.0, cloudLinearStep(0.28, 0.80, stormField));
        covSt = clamp(baseSt * undulation, 0.0, 1.0);
        // Maintain cohesive overcast at high rain/thunder while keeping strong core-vs-break relief
        covSt = mix(covSt, clamp(0.02 + 0.98 * covSt, 0.0, 1.0), smoothstep(0.76, 0.97, l0CoverageAndBlend.x));
    }

    return mix(covCu, covSt, stratusBlend);
}

float evalCumulusLocalCoverage(
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    sampler2D noise2D
) {
    return evalCumulusLocalCoverage(posXZ, camCloudXZ, advectL0XZ, l0CoverageAndBlend, noise2D, 0.0);
}

// ---------- Soft Cloud Shadow Helpers (BSM Task B only; visual raymarching untouched) ----------

float evalCloudShadowTransmittance(float tau, float scatterLobe, float multiScale) {
    float t = max(tau, 0.0);
    float tDirect = exp(-t);
    float tMulti  = exp(-t * multiScale);
    return mix(tDirect, tMulti, scatterLobe);
}

struct CumulusShadowPrecomp {
    vec2 baseWarpedXZ;
    float stBlend;
    float cuThresh;
    float midBankAmt;
    float bankThresh;
    float baseSt;
    float overcastMix;
};

CumulusShadowPrecomp evalCumulusShadowCoveragePrecomp(
    vec2 centerPosXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    sampler2D noise2D,
    float midBankAmt
) {
    CumulusShadowPrecomp pre;
    vec2 pMacro = centerPosXZ + camCloudXZ + 0.50 * advectL0XZ;
    vec2 p = centerPosXZ + camCloudXZ + advectL0XZ;

    float warp1X = textureLod(noise2D, fract(pMacro * 0.0000040 + vec2(0.31, 0.73)), 0.0).r - 0.5;
    float warp1Z = textureLod(noise2D, fract(pMacro * 0.0000040 + vec2(0.67, 0.19)), 0.0).r - 0.5;
    vec2 warp1 = vec2(warp1X, warp1Z) * 11000.0;

    vec2 pW2 = cloudRot2D(p, -21.0 / 29.0, 20.0 / 29.0) * 0.0000145;
    float warp2X = textureLod(noise2D, fract(pW2 + vec2(0.13, 0.59)), 0.0).r - 0.5;
    float warp2Z = textureLod(noise2D, fract(pW2 + vec2(0.79, 0.23)), 0.0).r - 0.5;
    vec2 warp2 = vec2(warp2X, warp2Z) * 4800.0;
    pre.baseWarpedXZ = p + warp1 + warp2;

    float nF1 = textureLod(noise2D, fract(cloudRot2D(pMacro,   5.0 / 13.0, 12.0 / 13.0) * 0.0000065 + vec2(0.11, 0.47)), 0.0).r;
    float nF2 = textureLod(noise2D, fract(cloudRot2D(pMacro, -12.0 / 13.0,  5.0 / 13.0) * 0.0000130 + vec2(0.37, 0.19)), 0.0).a;
    float macroFront = cloudLinearStep(0.24, 0.76, 0.60 * nF1 + 0.40 * nF2);

    pre.stBlend = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float cBase = mix(l0CoverageAndBlend.x, l0CoverageAndBlend.y, macroFront);
    pre.cuThresh = 1.0 - cBase;
    pre.midBankAmt = clamp(midBankAmt, 0.0, 1.0);
    float bankZone = smoothstep(0.30, 0.72, macroFront);
    float cBank = clamp(cBase * mix(0.16, 1.95, bankZone), 0.0, 0.96);
    pre.bankThresh = 1.0 - cBank;

    if (pre.stBlend > 0.001) {
        pre.baseSt = cloudCubicSmooth(cloudLinearStep(
            0.82 - l0CoverageAndBlend.x * 0.68,
            1.05,
            1.35 * (0.45 + 0.55 * macroFront) * l0CoverageAndBlend.y
        ));
        pre.overcastMix = smoothstep(0.76, 0.97, l0CoverageAndBlend.x);
    } else {
        pre.baseSt = 0.0;
        pre.overcastMix = 0.0;
    }
    return pre;
}

CumulusShadowPrecomp evalCumulusShadowCoveragePrecomp(
    vec2 centerPosXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    sampler2D noise2D
) {
    return evalCumulusShadowCoveragePrecomp(centerPosXZ, camCloudXZ, advectL0XZ, l0CoverageAndBlend, noise2D, 0.0);
}

float evalCumulusShadowCoverageTap(
    CumulusShadowPrecomp pre,
    vec2 offsetXZ,
    sampler2D noise2D
) {
    vec2 pw = pre.baseWarpedXZ + offsetXZ;
    float nC1 = textureLod(noise2D, fract(cloudRot2D(pw, -15.0 / 17.0,  8.0 / 17.0) * 0.0000170 + vec2(0.23, 0.61)), 0.0).a;
    float nC2 = textureLod(noise2D, fract(cloudRot2D(pw,   5.0 / 13.0, 12.0 / 13.0) * 0.0000325 + vec2(0.53, 0.17)), 0.0).a;
    float shapeField = 0.58 * nC1 + 0.42 * nC2;

    float covCu = 0.0;
    float covSt = 0.0;

    if (pre.stBlend < 0.999) {
        covCu = cloudLinearStep(pre.cuThresh, 1.0, shapeField);
        if (pre.midBankAmt > 1e-3) {
            float covBank = cloudLinearStep(pre.bankThresh, 1.0, 0.66 * nC1 + 0.34 * nC2);
            covCu = mix(covCu, covBank, pre.midBankAmt);
        }
    }
    if (pre.stBlend > 0.001) {
        float nStorm = textureLod(noise2D, fract(cloudRot2D(pw, 7.0 / 25.0, 24.0 / 25.0) * 0.0000250 + vec2(0.41, 0.71)), 0.0).r;
        float stormField = 0.48 * nC1 + 0.32 * nC2 + 0.20 * nStorm;
        float undulation = mix(0.05, 1.0, cloudLinearStep(0.28, 0.80, stormField));
        covSt = clamp(pre.baseSt * undulation, 0.0, 1.0);
        covSt = mix(covSt, clamp(0.02 + 0.98 * covSt, 0.0, 1.0), pre.overcastMix);
    }

    return mix(covCu, covSt, pre.stBlend);
}

float evalCumulusShadowDensityFromCov(float rawCov, float stratusBlend) {
    float c = clamp(rawCov, 0.0, 1.0);
    float s = smoothstep(0.0, 0.85, c);
    return s * mix(s, 1.0, 0.35 + 0.30 * clamp(stratusBlend, 0.0, 1.0));
}

struct AltocumulusShadowPrecomp {
    vec2 baseAdvXZ;
    float sb;
    float acEdge0;
    float acAltSub;
    float acAltMul;
    float asBase;
    float asAltProf;
    float topRamp;
};

AltocumulusShadowPrecomp evalAltocumulusShadowPrecomp(
    vec3 centerPosCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    sampler2D noise2D
) {
    AltocumulusShadowPrecomp pre;
    float r = length(centerPosCloud);
    float dynThick = mix(0.5, 1.0, smoothstep(0.4, 0.6, l1Params.y));
    float altFrac = 0.8 * clamp((r - rBot) / max(thick * dynThick, 1.0), 0.0, 1.25);

    pre.baseAdvXZ = centerPosCloud.xz + camCloudXZ + advectL1XZ;
    float nCov = textureLod(noise2D, fract(pre.baseAdvXZ * 0.000005 + 0.01), 0.0).r;
    pre.sb = clamp(l1Params.z, 0.0, 1.0);

    float covAc = mix(l1Params.x, l1Params.y, cloudDampen(nCov));
    float oneMinusD = 1.0 - covAc;
    pre.acEdge0 = oneMinusD * oneMinusD;
    pre.acAltSub = smoothstep(0.2, 1.0, altFrac) * 0.6;
    pre.acAltMul = smoothstep(0.0, 0.2, altFrac);

    if (pre.sb > 0.001) {
        pre.asBase = cloudCubicSmooth(cloudLinearStep(
            0.9 - l1Params.x,
            1.0,
            2.0 * nCov * l1Params.y
        ));
        pre.asAltProf = cloudDampen(
            clamp(2.0 * altFrac, 0.0, 1.0)
            * cloudLinearStep(0.0, 0.1, altFrac)
            * cloudLinearStep(0.0, 0.6, 1.0 - altFrac)
        );
    } else {
        pre.asBase = 0.0;
        pre.asAltProf = 0.0;
    }
    pre.topRamp = 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return pre;
}

float evalAltocumulusShadowDensityTap(
    AltocumulusShadowPrecomp pre,
    vec2 offsetXZ,
    sampler2D noise2D
) {
    vec2 pXZ = pre.baseAdvXZ + offsetXZ;
    vec2 nAR = textureLod(noise2D, fract((cloudRot2D(pXZ, 5.0 / 13.0, 12.0 / 13.0) * vec2(1.5, 0.75)) * 0.0000260 + 0.30), 0.0).ar; // exact M=4e6 wrap (60,144; 30,72)

    float dAc = 0.0;
    if (pre.sb < 0.999) {
        dAc = cloudLinearStep(pre.acEdge0, 1.0, nAR.x);
        if (dAc > 1e-4) {
            float nDet = textureLod(noise2D, fract((cloudRot2D(pXZ, -15.0 / 17.0, 8.0 / 17.0) * vec2(1.5, 0.75)) * 0.0000510 + 0.60), 0.0).a; // exact M=4e6 wrap (-270,144; -135,72)
            float oneMinusDet = 1.0 - nDet;
            dAc -= 1.9 * (oneMinusDet * oneMinusDet) * cloudDampen(clamp(1.0 - dAc, 0.0, 1.0));
            dAc -= pre.acAltSub;
            dAc *= pre.acAltMul;
        }
    }

    float dAs = 0.0;
    if (pre.sb > 0.001) {
        dAs = pre.asBase;
        dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.6, nAR.x);
        dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.7, nAR.y);
        dAs = dAs / (dAs + 1.0);
        dAs = clamp(dAs * pre.asAltProf, 0.0, 1.0);
    }

    float density = mix(dAc, dAs, pre.sb);
    if (density <= 1e-4) {
        return 0.0;
    }
    // Smooth C^1 ramp without harsh cloudLift cliff
    float s = clamp(density * 1.45, 0.0, 1.0);
    float softD = s * s * (3.0 - 2.0 * s) * pre.topRamp;
    return sanitizeFloatMax(softD, 1.0);
}

float evalCumulusAltShaping(float density, float altFrac, float stratusBlend) {
    float sb = clamp(stratusBlend, 0.0, 1.0);
    if (sb > 1e-3) {
        float stProf = cloudDampen(
            clamp(2.0 * altFrac, 0.0, 1.0)
            * cloudLinearStep(0.0, 0.1, altFrac)
            * cloudLinearStep(0.0, 0.6, 1.0 - altFrac)
        );
        density = mix(density, clamp(density * stProf, 0.0, 1.0), sb);
    }
    density -= smoothstep(0.2, 1.0, altFrac) * (0.42 - 0.22 * sb);
    density *= mix(1.0 + 0.42 * smoothstep(0.32, 0.78, altFrac), 1.0, sb);
    density *= smoothstep(0.0, 0.2, altFrac);
    density *= (1.0 - smoothstep(0.72, 1.0, altFrac));
    return min(density, 0.90);
}

float evalCumulusDensitySimple(
    vec3 posCloud,
    vec4 l0CoverageAndBlend,
    float rBot,
    float thick,
    sampler2D covMap,
    float midBankAmt,
    vec2 windDir
) {
    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }
    float rawAltFrac = clamp((r - rBot) / max(thick, 1.0), 0.0, 1.0);
    vec2 shearXZ = -windDir * (240.0 * rawAltFrac);
    vec2 covUv = projectCumulusCoverageMap(vec3(posCloud.x + shearXZ.x, posCloud.y, posCloud.z + shearXZ.y));
    if (covUv.x < 0.0 || covUv.x > 1.0 || covUv.y < 0.0 || covUv.y > 1.0) {
        return 0.0;
    }

    float density = textureLod(covMap, covUv, 0.0).r;
    float covRaw = density;
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float mb = clamp(midBankAmt, 0.0, 1.0);
    float localTopFrac = mix(1.0, mix(0.55, 1.0, smoothstep(0.18, 0.68, covRaw)), mb);
    float localAlt = rawAltFrac / max(localTopFrac, 0.25);
    if (localAlt >= 1.0) {
        return 0.0;
    }
    float altFrac = localAlt;
    density = evalCumulusAltShaping(density, altFrac, sb);
    if (mb > 1e-3 && covRaw > 0.20) {
        float bankShoulder = smoothstep(0.24, 0.50, rawAltFrac)
                           * (1.0 - smoothstep(0.56, 0.80, rawAltFrac))
                           * 0.18 * mb * smoothstep(0.22, 0.62, covRaw) * (1.0 - 0.7 * sb);
        density = clamp(density + bankShoulder, 0.0, 0.90);
    }
    if (density <= 1e-4) {
        return 0.0;
    }

    const float w0 = 0.5;
    const float w1 = 0.5;
    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.60;
    float edge = cloudDampen(clamp(1.0 - density, 0.0, 1.0));
    density -= 0.22 * (w0 * w0) * edge;
    density -= 0.14 * (w1 * w1) * edge * detailFade;

    density = max(density, 0.0);
    density = cloudLift(density, mix(3.0, 12.0, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    density *= (1.0 - smoothstep(0.84, 1.0, localAlt));
    return sanitizeFloatMax(density, 1.0);
}

float evalCumulusDensitySimple(
    vec3 posCloud,
    vec4 l0CoverageAndBlend,
    float rBot,
    float thick,
    sampler2D covMap,
    float midBankAmt
) {
    return evalCumulusDensitySimple(posCloud, l0CoverageAndBlend, rBot, thick, covMap, midBankAmt, vec2(0.8660254, 0.5));
}

float evalCumulusDensitySimple(
    vec3 posCloud,
    vec4 l0CoverageAndBlend,
    float rBot,
    float thick,
    sampler2D covMap
) {
    return evalCumulusDensitySimple(posCloud, l0CoverageAndBlend, rBot, thick, covMap, 0.0, vec2(0.8660254, 0.5));
}

float applyCumulusCarveAndLift(
    float density,
    float altFrac,
    float sb,
    float worley0,
    float worley1,
    float w1Fade,
    vec4 l0DetailAndSharp
) {
    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.60;
    float edge = cloudDampen(clamp(1.0 - density, 0.0, 1.0));
    density -= l0DetailAndSharp.x * (worley0 * worley0) * edge;
    density -= l0DetailAndSharp.y * (worley1 * worley1) * edge * detailFade * w1Fade;

    density = max(density, 0.0);
    float liftAmt = mix(l0DetailAndSharp.z, l0DetailAndSharp.w, altFrac);
    liftAmt *= mix(1.0, 0.30, sb * (1.0 - smoothstep(0.0, 0.65, altFrac)));
    density = cloudLift(density, liftAmt);
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    return sanitizeFloatMax(density, 1.0);
}

// Optical-depth coarse cumulus density: keeps low-freq worleyBubbly3D (w0), skips worleySwirley3D (w1).
float evalCumulusDensityCoarse(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    float midBankAmt,
    vec2 windDir
) {
    float r = length(posCloud);
    float effThick = (l0CoverageAndBlend.w > 1e-6) ? clamp(0.8 / l0CoverageAndBlend.w, 0.45 * thick, thick) : thick;
    if (r < rBot || r > rBot + effThick) {
        return 0.0;
    }
    float rawAltFrac = clamp((r - rBot) / max(effThick, 1.0), 0.0, 1.0);
    vec2 shearXZ = -windDir * (240.0 * rawAltFrac);
    vec2 covUv = projectCumulusCoverageMap(vec3(posCloud.x + shearXZ.x, posCloud.y, posCloud.z + shearXZ.y));
    if (covUv.x < 0.0 || covUv.x > 1.0 || covUv.y < 0.0 || covUv.y > 1.0) {
        return 0.0;
    }

    float density = textureLod(covMap, covUv, 0.0).r;
    float covRaw = density;
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float mb = clamp(midBankAmt, 0.0, 1.0);
    float localTopFrac = mix(1.0, mix(0.55, 1.0, smoothstep(0.18, 0.68, covRaw)), mb);
    float localAlt = rawAltFrac / max(localTopFrac, 0.25);
    if (localAlt >= 1.0) {
        return 0.0;
    }
    float baseLift = (1.0 - clamp(covRaw, 0.0, 1.0)) * 0.36 * mix(0.25, 1.0, sb);
    float altFrac = clamp(localAlt - baseLift, 0.0, 1.0);
    density = evalCumulusAltShaping(density, altFrac, sb);
    if (mb > 1e-3 && covRaw > 0.20) {
        float bankShoulder = smoothstep(0.24, 0.50, rawAltFrac)
                           * (1.0 - smoothstep(0.56, 0.80, rawAltFrac))
                           * 0.18 * mb * smoothstep(0.22, 0.62, covRaw) * (1.0 - 0.7 * sb);
        density = clamp(density + bankShoulder, 0.0, 0.90);
    }
    if (density <= 1e-4) {
        return 0.0;
    }

    float altM = max(r - rBot, 0.0);
    vec3 samplePos = vec3(
        posCloud.x + shearXZ.x + camCloudXZ.x + advectL0XZ.x,
        altM,
        posCloud.z + shearXZ.y + camCloudXZ.y + advectL0XZ.y
    );
    vec3 w0Pos = samplePos + vec3(0.65 * advectL0XZ.x, 0.0, 0.65 * advectL0XZ.y);
    vec2 w0WarpedXZ = w0Pos.xz + (vec2(covRaw - 0.5, 0.5 - covRaw) * 280.0 + (1.0 - altFrac) * vec2(180.0, -140.0));
    vec2 w0RotXZ = cloudRot2D(w0WarpedXZ, 0.8, 0.6); // exact M=4e6 wrap (1.65x -> 2904, 2178)
    float worley0 = textureLod(worleyBubbly, fract(vec3(w0RotXZ.x, altM, w0RotXZ.y) * 0.00055), 0.0).r;
    worley0 = mix(worley0, smoothstep(0.06, 0.92, worley0), 0.35);

    float dOut = applyCumulusCarveAndLift(density, altFrac, sb, worley0, 0.0, 0.0, l0DetailAndSharp);
    return sanitizeFloatMax(dOut * (1.0 - smoothstep(0.84, 1.0, localAlt)), 1.0);
}

float evalCumulusDensityCoarse(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    float midBankAmt
) {
    return evalCumulusDensityCoarse(
        posCloud, camCloudXZ, advectL0XZ, l0CoverageAndBlend, l0DetailAndSharp,
        rBot, thick, covMap, worleyBubbly, midBankAmt, vec2(0.8660254, 0.5)
    );
}

float evalCumulusDensityCoarse(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly
) {
    return evalCumulusDensityCoarse(
        posCloud, camCloudXZ, advectL0XZ, l0CoverageAndBlend, l0DetailAndSharp,
        rBot, thick, covMap, worleyBubbly, 0.0, vec2(0.8660254, 0.5)
    );
}

float evalCumulusSliceDensity3DPair(
    float covRaw,
    float rawAltFrac,
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float effThick,
    sampler3D worleyBubbly,
    float midBankAmt,
    vec2 windDir,
    out float outSoftDensity
) {
    outSoftDensity = 0.0;
    float density = clamp(covRaw, 0.0, 1.0);
    if (density <= 1e-4) {
        return 0.0;
    }
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float mb = clamp(midBankAmt, 0.0, 1.0);
    float localTopFrac = mix(1.0, mix(0.55, 1.0, smoothstep(0.18, 0.68, density)), mb);
    float localAlt = rawAltFrac / max(localTopFrac, 0.25);
    if (localAlt >= 1.0) {
        return 0.0;
    }
    float baseLift = (1.0 - density) * 0.36 * mix(0.25, 1.0, sb);
    float altFrac = clamp(localAlt - baseLift, 0.0, 1.0);
    density = evalCumulusAltShaping(density, altFrac, sb);
    if (mb > 1e-3 && covRaw > 0.20) {
        float bankShoulder = smoothstep(0.24, 0.50, rawAltFrac)
                           * (1.0 - smoothstep(0.56, 0.80, rawAltFrac))
                           * 0.18 * mb * smoothstep(0.22, 0.62, covRaw) * (1.0 - 0.7 * sb);
        density = clamp(density + bankShoulder, 0.0, 0.90);
    }
    if (density <= 1e-4) {
        return 0.0;
    }
    float altM = max(rawAltFrac * effThick, 0.0);
    vec2 shearXZ = -windDir * (240.0 * rawAltFrac);
    vec3 samplePos = vec3(
        posXZ.x + shearXZ.x + camCloudXZ.x + advectL0XZ.x,
        altM,
        posXZ.y + shearXZ.y + camCloudXZ.y + advectL0XZ.y
    );
    vec3 w0Pos = samplePos + vec3(0.65 * advectL0XZ.x, 0.0, 0.65 * advectL0XZ.y);
    vec2 w0WarpedXZ = w0Pos.xz + (vec2(covRaw - 0.5, 0.5 - covRaw) * 280.0 + (1.0 - altFrac) * vec2(180.0, -140.0));
    vec2 w0RotXZ = cloudRot2D(w0WarpedXZ, 0.8, 0.6);
    float worley0 = textureLod(worleyBubbly, fract(vec3(w0RotXZ.x, altM, w0RotXZ.y) * 0.00055), 0.0).r;
    worley0 = mix(worley0, smoothstep(0.06, 0.92, worley0), 0.35);

    float distFromCamM = length(posXZ);
    float w1Fade = (1.0 - smoothstep(2400.0, 9500.0, distFromCamM))
                 * (1.0 - smoothstep(1500.0, 6000.0, distFromCamM));
    float topFade = 1.0 - smoothstep(0.84, 1.0, localAlt);

    float dRays = applyCumulusCarveAndLift(density, altFrac, sb, worley0, 0.45, w1Fade, l0DetailAndSharp);
    vec4 softDetailAndSharp = vec4(
        l0DetailAndSharp.xy,
        min(l0DetailAndSharp.z, 2.4),
        min(l0DetailAndSharp.w, 3.0)
    );
    float dSoft = applyCumulusCarveAndLift(density, altFrac, sb, worley0, 0.45, w1Fade, softDetailAndSharp);
    outSoftDensity = sanitizeFloatMax(dSoft * topFade, 1.0);
    return sanitizeFloatMax(dRays * topFade, 1.0);
}

float evalCumulusSliceDensity3D(
    float covRaw,
    float rawAltFrac,
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float effThick,
    sampler3D worleyBubbly,
    float midBankAmt,
    vec2 windDir
) {
    float unusedSoft;
    return evalCumulusSliceDensity3DPair(
        covRaw, rawAltFrac, posXZ, camCloudXZ, advectL0XZ,
        l0CoverageAndBlend, l0DetailAndSharp, effThick, worleyBubbly,
        midBankAmt, windDir, unusedSoft
    );
}

float evalCumulusSliceDensity3D(
    float covRaw,
    float rawAltFrac,
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float effThick,
    sampler3D worleyBubbly,
    float midBankAmt
) {
    return evalCumulusSliceDensity3D(
        covRaw, rawAltFrac, posXZ, camCloudXZ, advectL0XZ,
        l0CoverageAndBlend, l0DetailAndSharp, effThick, worleyBubbly,
        midBankAmt, vec2(0.8660254, 0.5)
    );
}

float evalCumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    sampler3D worleySwirley,
    float midBankAmt,
    vec2 windDir
) {
    float r = length(posCloud);
    float effThick = (l0CoverageAndBlend.w > 1e-6) ? clamp(0.8 / l0CoverageAndBlend.w, 0.45 * thick, thick) : thick;
    if (r < rBot || r > rBot + effThick) {
        return 0.0;
    }
    float rawAltFrac = clamp((r - rBot) / max(effThick, 1.0), 0.0, 1.0);
    vec2 shearXZ = -windDir * (240.0 * rawAltFrac);
    vec2 covUv = projectCumulusCoverageMap(vec3(posCloud.x + shearXZ.x, posCloud.y, posCloud.z + shearXZ.y));
    if (covUv.x < 0.0 || covUv.x > 1.0 || covUv.y < 0.0 || covUv.y > 1.0) {
        return 0.0;
    }

    float density = textureLod(covMap, covUv, 0.0).r;
    float covRaw = density;
    float sb = clamp(l0CoverageAndBlend.z, 0.0, 1.0);
    float mb = clamp(midBankAmt, 0.0, 1.0);
    float localTopFrac = mix(1.0, mix(0.55, 1.0, smoothstep(0.18, 0.68, covRaw)), mb);
    float localAlt = rawAltFrac / max(localTopFrac, 0.25);
    if (localAlt >= 1.0) {
        return 0.0;
    }
    float baseLift = (1.0 - clamp(covRaw, 0.0, 1.0)) * 0.36 * mix(0.25, 1.0, sb);
    float altFrac = clamp(localAlt - baseLift, 0.0, 1.0);
    density = evalCumulusAltShaping(density, altFrac, sb);
    if (mb > 1e-3 && covRaw > 0.20) {
        float bankShoulder = smoothstep(0.24, 0.50, rawAltFrac)
                           * (1.0 - smoothstep(0.56, 0.80, rawAltFrac))
                           * 0.18 * mb * smoothstep(0.22, 0.62, covRaw) * (1.0 - 0.7 * sb);
        density = clamp(density + bankShoulder, 0.0, 0.90);
    }
    if (density <= 1e-4) {
        return 0.0;
    }

    float altM = max(r - rBot, 0.0);
    // Differential advection: NO camXZ mixed into advect!
    vec3 samplePos = vec3(
        posCloud.x + shearXZ.x + camCloudXZ.x + advectL0XZ.x,
        altM,
        posCloud.z + shearXZ.y + camCloudXZ.y + advectL0XZ.y
    );
    vec3 w0Pos = samplePos + vec3(0.65 * advectL0XZ.x, 0.0, 0.65 * advectL0XZ.y);
    vec3 w1Pos = samplePos + vec3(0.4 * advectL0XZ.x, 0.0, 0.4 * advectL0XZ.y);
    vec2 w0WarpedXZ = w0Pos.xz + (vec2(covRaw - 0.5, 0.5 - covRaw) * 280.0 + (1.0 - altFrac) * vec2(180.0, -140.0));
    vec2 w0RotXZ = cloudRot2D(w0WarpedXZ, 0.8, 0.6); // exact M=4e6 wrap (1.65x -> 2904, 2178)
    float worley0 = textureLod(worleyBubbly, fract(vec3(w0RotXZ.x, altM, w0RotXZ.y) * 0.00055), 0.0).r;
    worley0 = mix(worley0, smoothstep(0.06, 0.92, worley0), 0.35);

    float distFromCamM = length(posCloud.xz);
    float w1Fade = (1.0 - smoothstep(2400.0, 9500.0, distFromCamM))
                 * (1.0 - smoothstep(1500.0, 6000.0, distFromCamM));
    float worley1 = 0.0;
    if (w1Fade > 1e-3 && l0DetailAndSharp.y > 1e-4) {
        vec2 w1RotXZ = cloudRot2D(w1Pos.xz, -0.28, 0.96); // exact M=4e6 wrap (-5600, 19200)
        worley1 = textureLod(worleySwirley, fract(vec3(w1RotXZ.x, altM, w1RotXZ.y) * 0.005), 0.0).r;
        worley1 = mix(worley1, smoothstep(0.08, 0.90, worley1), 0.40);
    }

    float dOut = applyCumulusCarveAndLift(density, altFrac, sb, worley0, worley1, w1Fade, l0DetailAndSharp);
    return sanitizeFloatMax(dOut * (1.0 - smoothstep(0.84, 1.0, localAlt)), 1.0);
}

float evalCumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    sampler3D worleySwirley,
    float midBankAmt
) {
    return evalCumulusDensity(
        posCloud, camCloudXZ, advectL0XZ, l0CoverageAndBlend, l0DetailAndSharp,
        rBot, thick, covMap, worleyBubbly, worleySwirley, midBankAmt, vec2(0.8660254, 0.5)
    );
}

float evalCumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL0XZ,
    vec4 l0CoverageAndBlend,
    vec4 l0DetailAndSharp,
    float rBot,
    float thick,
    sampler2D covMap,
    sampler3D worleyBubbly,
    sampler3D worleySwirley
) {
    return evalCumulusDensity(
        posCloud, camCloudXZ, advectL0XZ, l0CoverageAndBlend, l0DetailAndSharp,
        rBot, thick, covMap, worleyBubbly, worleySwirley, 0.0, vec2(0.8660254, 0.5)
    );
}

float evalAltocumulusBaseDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    sampler2D noise2D,
    out float outAltFrac,
    out vec2 outAdvPosXZ
) {
    outAltFrac = 0.0;
    outAdvPosXZ = vec2(0.0);

    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }

    float dynThick = mix(0.5, 1.0, smoothstep(0.4, 0.6, l1Params.y));
    float altFrac = clamp((r - rBot) / max(thick * dynThick, 1.0), 0.0, 1.0);
    outAltFrac = altFrac;

    vec2 pXZ = posCloud.xz + camCloudXZ + advectL1XZ;
    outAdvPosXZ = pXZ;

    float nCov = textureLod(noise2D, fract(pXZ * 0.000005 + 0.01), 0.0).r;
    vec2 nAR = textureLod(noise2D, fract((cloudRot2D(pXZ, 5.0 / 13.0, 12.0 / 13.0) * vec2(1.5, 0.75)) * 0.0000260 + 0.30), 0.0).ar; // exact M=4e6 wrap (60,144; 30,72)

    float sb = clamp(l1Params.z, 0.0, 1.0);

    // Altocumulus
    float dAc = 0.0;
    if (sb < 0.999) {
        dAc = mix(l1Params.x, l1Params.y, cloudDampen(nCov));
        float oneMinusD = 1.0 - dAc;
        dAc = cloudLinearStep(oneMinusD * oneMinusD, 1.0, nAR.x);
        if (dAc > 1e-4) {
            float nDet = textureLod(noise2D, fract((cloudRot2D(pXZ, -15.0 / 17.0, 8.0 / 17.0) * vec2(1.5, 0.75)) * 0.0000510 + 0.60), 0.0).a; // exact M=4e6 wrap (-270,144; -135,72)
            float oneMinusDet = 1.0 - nDet;
            dAc -= 1.9 * (oneMinusDet * oneMinusDet) * cloudDampen(clamp(1.0 - dAc, 0.0, 1.0));
            dAc -= smoothstep(0.2, 1.0, altFrac) * 0.6;
            dAc *= smoothstep(0.0, 0.2, altFrac);
            dAc *= (1.0 - smoothstep(0.74, 1.0, altFrac));
        }
    }

    // Altostratus
    float dAs = 0.0;
    if (sb > 0.001) {
        dAs = cloudCubicSmooth(cloudLinearStep(
            0.9 - l1Params.x,
            1.0,
            2.0 * nCov * l1Params.y
        ));
        dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.6, nAR.x);
        dAs = 0.5 * dAs + dAs * cloudLinearStep(0.3, 0.7, nAR.y);
        dAs = dAs / (dAs + 1.0);
        dAs *= cloudDampen(
            clamp(2.0 * altFrac, 0.0, 1.0)
            * cloudLinearStep(0.0, 0.1, altFrac)
            * cloudLinearStep(0.0, 0.6, 1.0 - altFrac)
        );
        dAs = clamp(dAs, 0.0, 1.0);
    }

    return mix(dAc, dAs, sb);
}

float evalAltocumulusDensitySimple(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    sampler2D noise2D
) {
    float altFrac;
    vec2 advXZ;
    float density = evalAltocumulusBaseDensity(
        posCloud, camCloudXZ, advectL1XZ, l1Params, rBot, thick, noise2D, altFrac, advXZ
    );
    if (density <= 1e-4) {
        return 0.0;
    }

    float sb = clamp(l1Params.z, 0.0, 1.0);
    const float worley = 0.5;
    density -= 0.2 * (worley * worley) * cloudDampen(clamp(1.0 - density, 0.0, 1.0)) * (1.0 - 0.85 * sb);

    vec2 sharp = mix(vec2(3.0, 14.0), vec2(2.0, 7.0), sb);
    density = max(density, 0.0);
    density = cloudLift(density, mix(sharp.x, sharp.y, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    vec2 topWaveXZ = cloudRot2D(advXZ, 3.0 / 5.0, 4.0 / 5.0) * 0.000035;
    float topWave = textureLod(noise2D, fract(topWaveXZ + vec2(0.17, 0.43)), 0.0).r;
    float topHeight = mix(1.0, mix(0.64, 0.98, topWave), sb);
    density *= (1.0 - smoothstep(topHeight - 0.16, topHeight, altFrac));
    return sanitizeFloatMax(density, 1.0);
}

float evalAltocumulusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectL1XZ,
    vec4 l1Params,
    float rBot,
    float thick,
    float rain,
    sampler2D noise2D,
    sampler3D worleySwirley
) {
    float altFrac;
    vec2 advXZ;
    float density = evalAltocumulusBaseDensity(
        posCloud, camCloudXZ, advectL1XZ, l1Params, rBot, thick, noise2D, altFrac, advXZ
    );
    if (density <= 1e-4) {
        return 0.0;
    }

    float sb = clamp(l1Params.z, 0.0, 1.0);
    float altM = max(length(posCloud) - rBot, 0.0);
    vec3 wPos = vec3(advXZ.x + 0.2 * advectL1XZ.x, altM, advXZ.y + 0.2 * advectL1XZ.y);
    float worley = textureLod(worleySwirley, fract(wPos * 0.003), 0.0).r;
    float detailStr = mix(1.0, 0.70, clamp(rain, 0.0, 1.0));
    density -= (0.2 * detailStr) * (worley * worley)
             * cloudDampen(clamp(1.0 - density, 0.0, 1.0))
             * (1.0 - 0.85 * sb);

    vec2 sharp = mix(vec2(3.0, 14.0), vec2(2.0, 7.0), sb);
    density = max(density, 0.0);
    density = cloudLift(density, mix(sharp.x, sharp.y, altFrac));
    density *= 0.1 + 0.9 * smoothstep(0.2, 0.7, altFrac);
    vec2 topWaveXZ = cloudRot2D(advXZ, 3.0 / 5.0, 4.0 / 5.0) * 0.000035;
    float topWave = textureLod(noise2D, fract(topWaveXZ + vec2(0.17, 0.43)), 0.0).r;
    float topHeight = mix(1.0, mix(0.62, 0.98, 0.55 * topWave + 0.45 * (1.0 - worley)), sb);
    density *= (1.0 - smoothstep(topHeight - 0.16, topHeight, altFrac));
    return sanitizeFloatMax(density, 1.0);
}

// Zero-3D-Worley congestus density for far optical-depth & sky shadow taps (preserves tower & anvil profile).
float evalCongestusDensitySimple(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectCongXZ,
    vec2 windCongXZ,
    float congBlend,
    float rBot,
    float thick,
    sampler2D noise2D
) {
    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }

    float altFrac = (r - rBot) / max(thick, 1.0);
    float distFrac = cloudLinearStep(30000.0, 50000.0, length(posCloud.xz));

    vec2 baseXZ = posCloud.xz + camCloudXZ + advectCongXZ + windCongXZ * (50.0 * altFrac * altFrac);
    float noise = textureLod(noise2D, fract(baseXZ * 0.000003), 0.0).a;

    float cb = clamp(congBlend, 0.0, 1.0);
    float cov = cloudLinearStep(0.75 - 0.15 * cb, 1.0, sqrt(max(noise, 0.0)));
    float density = 1.5 * cov * cov;

    float eggCarve = cloudLinearStep(0.3, 1.0, altFrac);
    density -= (eggCarve * eggCarve) * clamp(1.0 - 0.2 * cb, 0.0, 1.0);
    density *= smoothstep(0.0, 0.1, altFrac);
    density *= smoothstep(0.0, 0.1, 1.0 - altFrac);
    density *= 4.0 * distFrac * (1.0 - distFrac);
    density *= cloudLinearStep(0.0, 0.3, cb);
    if (density <= 1e-4) {
        return 0.0;
    }

    const float w0 = 0.5;
    const float w1 = 0.5;
    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.80;
    float invD = clamp(1.0 - density, 0.0, 1.0);
    density -= 7.0 * (invD * invD) * (w0 * w0 * w0) * (altFrac * altFrac);
    density -= 0.2 * (w1 * w1) * cloudDampen(invD)
             * cloudDampen(cloudDampen(clamp(detailFade + 0.5 * altFrac * altFrac, 0.0, 1.0)));

    density = max(density, 0.0);
    density = cloudLift(clamp(density, 0.0, 1.0), mix(2.0, 10.0, altFrac));
    float botRamp = cloudLinearStep(0.0, 0.5, altFrac);
    density *= botRamp * botRamp;
    return sanitizeFloatMax(density, 1.0);
}

float evalCongestusDensity(
    vec3 posCloud,
    vec2 camCloudXZ,
    vec2 advectCongXZ,
    vec2 windCongXZ,
    float congBlend,
    float rBot,
    float thick,
    sampler2D noise2D,
    sampler3D worleySwirley
) {
    float r = length(posCloud);
    float rTop = rBot + thick;
    if (r < rBot || r > rTop) {
        return 0.0;
    }

    float altFrac = (r - rBot) / max(thick, 1.0);
    float distFrac = cloudLinearStep(30000.0, 50000.0, length(posCloud.xz));

    // Wind-sheared vertical towers leaning into upper-level wind.
    vec2 baseXZ = posCloud.xz + camCloudXZ + advectCongXZ + windCongXZ * (50.0 * altFrac * altFrac);
    float noise = textureLod(noise2D, fract(baseXZ * 0.000003), 0.0).a;

    float cb = clamp(congBlend, 0.0, 1.0);
    float cov = cloudLinearStep(0.75 - 0.15 * cb, 1.0, sqrt(max(noise, 0.0)));
    float density = 1.5 * cov * cov;

    float eggCarve = cloudLinearStep(0.3, 1.0, altFrac);
    density -= (eggCarve * eggCarve) * clamp(1.0 - 0.2 * cb, 0.0, 1.0);
    density *= smoothstep(0.0, 0.1, altFrac);
    density *= smoothstep(0.0, 0.1, 1.0 - altFrac);
    density *= 4.0 * distFrac * (1.0 - distFrac);
    density *= cloudLinearStep(0.0, 0.3, cb);
    if (density <= 1e-4) {
        return 0.0;
    }

    vec3 advPos = vec3(posCloud.x + camCloudXZ.x + advectCongXZ.x, posCloud.y, posCloud.z + camCloudXZ.y + advectCongXZ.y);
    float w0 = textureLod(worleySwirley, (advPos + vec3(0.2 * advectCongXZ.x, 0.0, 0.2 * advectCongXZ.y)) * 0.00005, 0.0).r;
    float w1 = textureLod(worleySwirley, (advPos + vec3(0.4 * advectCongXZ.x, 0.0, 0.4 * advectCongXZ.y)) * 0.00023, 0.0).r;

    float detailFade = 0.20 * smoothstep(0.85, 1.0, 1.0 - altFrac)
                     - 0.35 * smoothstep(0.05, 0.50, altFrac) + 0.80;
    float invD = clamp(1.0 - density, 0.0, 1.0);
    density -= 7.0 * (invD * invD) * (w0 * w0 * w0) * (altFrac * altFrac);
    density -= 0.2 * (w1 * w1) * cloudDampen(invD)
             * cloudDampen(cloudDampen(clamp(detailFade + 0.5 * altFrac * altFrac, 0.0, 1.0)));

    density = max(density, 0.0);
    density = cloudLift(clamp(density, 0.0, 1.0), mix(2.0, 10.0, altFrac));
    float botRamp = cloudLinearStep(0.0, 0.5, altFrac);
    density *= botRamp * botRamp;
    return sanitizeFloatMax(density, 1.0);
}

// Curl-free cirrus/cirrocumulus density for optical-depth marches & soft BSM .b shadows.
float evalCirrusDensitySimple(
    vec2 posXZ,
    float altFrac,
    vec2 camCloudXZ,
    vec2 advectL2XZ,
    vec2 windL2XZ,
    float cirrusAmount,
    float ccAmount,
    float dayFactor,
    sampler2D noise2D
) {
    vec2 coord = posXZ + camCloudXZ + advectL2XZ;
    float heightShaping = 1.0 - abs(1.0 - 2.0 * clamp(altFrac, 0.0, 1.0));

    float dCi = 0.0;
    if (cirrusAmount > 1e-4) {
        vec2 rot0 = cloudRot2D(coord, 3.0 / 5.0, 4.0 / 5.0);
        float n0 = textureLod(noise2D, fract(rot0 * 0.0000025), 0.0).r; // exact M=4e6 wrap (6, 8)
        float n1 = textureLod(noise2D, fract(rot0 * 0.0000125), 0.0).r; // exact M=4e6 wrap (30, 40)
        dCi = cloudLinearStep(0.72 - cirrusAmount, 1.0, 0.65 * n0 + 0.35 * n1);
        if (dCi > 0.0) {
            // Calibrated to match mean 3-octave anisotropic fibrous erosion + dark flow lane carve (~0.220)
            float cPos = max(dCi - 0.220, 0.0);
            dCi = mix(1.0, 0.75, clamp(dayFactor, 0.0, 1.0)) * (cPos * cPos * cPos) * (heightShaping * heightShaping);
        }
    }

    float dCc = 0.0;
    if (ccAmount > 1e-4) {
        float ccCov = textureLod(noise2D, fract(0.0000025 * coord + 0.25), 0.0).a;
        ccCov = 5.0 * cloudLinearStep(0.25, 0.90, ccAmount * ccCov);
        if (ccCov > 0.0) {
            dCc = cloudDampen(textureLod(noise2D, fract(0.000025 * coord), 0.0).a);
            dCc = cloudLinearStep(1.0 - ccCov, 1.0, dCc);
            if (dCc > 0.0) {
                // Calibrated for mean 3-octave g^2 erosion: 0.25 * (1.0 + 0.5 + 0.1) = 0.40
                dCc = max(dCc - 0.40, 0.0);
                float d2 = dCc * dCc;
                dCc = 0.25 * (d2 * d2) * heightShaping;
            }
        }
    }

    return sanitizeFloatMax(dCi + dCc, 2.0);
}

float evalCirrusDensity(
    vec2 posXZ,
    float altFrac,
    vec2 camCloudXZ,
    vec2 advectL2XZ,
    vec2 windL2XZ,
    float cirrusAmount,
    float ccAmount,
    float dayFactor,
    sampler2D noise2D
) {
    vec2 coord = posXZ + camCloudXZ + advectL2XZ;

    // 3-octave analytical curl field (decorrelated rotated/phase-offset octaves, exact M=4e6 wrap)
    vec2 curl = cloudCurl2D(0.00002 * coord + vec2(0.19, 0.53), 80) * 0.50
              + cloudCurl2DRot(0.00005 * coord,  3.0 / 5.0, 4.0 / 5.0, vec2(0.37, 0.61), 40) * 0.25
              + cloudCurl2DRot(0.00010 * coord, -4.0 / 5.0, 3.0 / 5.0, vec2(0.73, 0.29), 80) * 0.125;

    float heightShaping = 1.0 - abs(1.0 - 2.0 * clamp(altFrac, 0.0, 1.0));

    // IterationRP fibrous anisotropic cirrus wisps with progressive Pythagorean stretch + warp-coupled dark flow lanes
    float dCi = 0.0;
    if (cirrusAmount > 1e-4) {
        vec2 rot0 = cloudRot2D(coord, 3.0 / 5.0, 4.0 / 5.0); // stretch (1.0, 1.0)
        float n0 = textureLod(noise2D, fract(rot0 * 0.0000025 + 0.006 * curl), 0.0).r; // exact M=4e6 wrap (6, 8)
        float n1 = textureLod(noise2D, fract(rot0 * 0.0000125 + 0.012 * curl), 0.0).r; // exact M=4e6 wrap (30, 40)
        dCi = cloudLinearStep(0.72 - cirrusAmount, 1.0, 0.65 * n0 + 0.35 * n1);

        if (dCi > 0.0) {
            // 3 progressive anisotropic fibrous octaves (exact M=4e6 multiples of 100/4e6 & 500/4e6)
            float f0 = textureLod(noise2D, fract(rot0 * 0.000025 + 0.06 * curl), 0.0).r; // (60, 80)
            vec2 flowShift = vec2(f0 - 0.5, 0.5 - f0) * 0.14;

            vec2 rot1 = cloudRot2D(coord, -4.0 / 5.0, 3.0 / 5.0) * vec2(0.75, 1.10);
            float f1 = textureLod(noise2D, fract(rot1 * 0.000050 + 0.12 * curl + flowShift), 0.0).r; // (-120,90; -176,132)

            vec2 rot2 = cloudRot2D(coord, 7.0 / 25.0, 24.0 / 25.0) * vec2(0.50, 1.20);
            float f2 = textureLod(noise2D, fract(rot2 * 0.000125 + 0.24 * curl + flowShift * 1.8), 0.0).r; // (70,240; 168,576)

            float wispErode = f0 * 0.18 + f1 * 0.13 + f2 * 0.08;
            float laneCarve = (1.0 - smoothstep(0.0, 0.38, abs(0.55 * f0 + 0.45 * f1 - 0.5))) * 0.10;
            float cPos = max(dCi - wispErode - laneCarve, 0.0);
            dCi = mix(1.0, 0.75, clamp(dayFactor, 0.0, 1.0)) * (cPos * cPos * cPos) * (heightShaping * heightShaping);
        }
    }

    // Cirrocumulus ripples
    float dCc = 0.0;
    if (ccAmount > 1e-4) {
        float ccCov = textureLod(noise2D, fract(0.0000025 * coord + 0.25), 0.0).a; // exact M=4e6 wrap (10)
        ccCov = 5.0 * cloudLinearStep(0.25, 0.90, ccAmount * ccCov);

        if (ccCov > 0.0) {
            dCc = cloudDampen(textureLod(noise2D, fract(0.000025 * coord + 0.033 * curl), 0.0).a);
            dCc = cloudLinearStep(1.0 - ccCov, 1.0, dCc);

            if (dCc > 0.0) {
                vec2 curlCc = cloudCurl2D(0.001 * coord, 4000);
                float g0 = textureLod(noise2D, fract(coord * 0.00005 + 0.003 * curlCc), 0.0).g;
                float g1 = textureLod(noise2D, fract(coord * 0.00020 + 0.007 * curlCc), 0.0).g;
                float g2 = textureLod(noise2D, fract(coord * 0.00080 + 0.030 * curlCc), 0.0).g;
                dCc -= g0 * g0 * 1.0 + g1 * g1 * 0.5 + g2 * g2 * 0.1;

                dCc = max(dCc, 0.0);
                float d2 = dCc * dCc;
                dCc = 0.25 * (d2 * d2) * heightShaping;
            }
        }
    }

    return sanitizeFloatMax(dCi + dCc, 2.0);
}

float evalNoctilucentDensity(
    vec2 posXZ,
    vec2 camCloudXZ,
    vec2 advectL2XZ,
    float nlcAmount,
    sampler2D noise2D
) {
    vec2 coord = (posXZ + camCloudXZ + advectL2XZ * 1.0) * 0.25;

    vec2 curl = cloudCurl2D(0.00002 * coord + vec2(0.19, 0.53), 20) * 0.50
              + cloudCurl2DRot(0.00005 * coord,  3.0 / 5.0, 4.0 / 5.0, vec2(0.37, 0.61), 10) * 0.25
              + cloudCurl2DRot(0.00010 * coord, -4.0 / 5.0, 3.0 / 5.0, vec2(0.73, 0.29), 20) * 0.125;

    float density = cloudDampen(textureLod(noise2D, fract(0.000001 * coord + 0.02 * curl), 0.0).g); // exact M=1e6 wrap (1)
    const vec2 NLC_ROT[4] = vec2[4](
        vec2( 3.0 / 5.0,  4.0 / 5.0),
        vec2(-4.0 / 5.0,  3.0 / 5.0),
        vec2(-3.0 / 5.0, -4.0 / 5.0),
        vec2( 4.0 / 5.0, -3.0 / 5.0)
    );
    float detailAmp = 0.30;
    float detailFreq = 0.00001;
    float curlStr = 0.05;
    for (int i = 0; i < 4; ++i) {
        vec2 octCoord = cloudRot2D(coord, NLC_ROT[i].x, NLC_ROT[i].y); // exact M=1e6 wrap (10..80 * 1/5 = int)
        float detail = textureLod(noise2D, fract(octCoord * detailFreq + curl * min(curlStr, 0.85)), 0.0).g;
        density += detail * detailAmp;
        detailAmp *= 0.5;
        detailFreq *= 2.0;
        curlStr *= 2.0;
    }

    vec2 rotHl0 = cloudRot2D(coord, -4.0 / 5.0, 3.0 / 5.0);
    vec2 rotHl1 = cloudRot2D(coord,  3.0 / 5.0, 4.0 / 5.0);
    float hl = cloudDampen(textureLod(noise2D, fract(0.000005 * rotHl0 + 0.02 * curl), 0.0).g); // exact M=1e6 wrap (-4, 3)
    hl -= (1.0 - textureLod(noise2D, fract(0.000015 * rotHl1 + 0.05 * curl), 0.0).g) * 0.15;    // exact M=1e6 wrap (9, 12)
    float h = max(hl, 0.0);
    float h2 = h * h;
    float h4 = h2 * h2;
    density += 2.0 * (h4 * h4);

    float dPos = max(density, 0.0);
    return sanitizeFloatMax(dPos * dPos * max(nlcAmount, 0.0), 4.0);
}

// ---------- Aerial Perspective ----------

vec3 evalCloudAerialPerspective(
    vec3 cloudScat,
    float cloudTrans,
    vec3 roCloudM,
    vec3 rayEndCloudM,
    vec3 rayDir,
    vec3 clearSky,
    float turbidity,
    float rain
) {
    float r0Km = max(length(roCloudM), CLOUD_PLANET_RADIUS_M) * 0.001;
    float r1Km = max(length(rayEndCloudM), CLOUD_PLANET_RADIUS_M) * 0.001;
    float distKm = length(rayEndCloudM - roCloudM) * 0.001;
    if (distKm <= 1e-5) {
        return cloudScat;
    }
    float h0Km = max(r0Km - ATMO_BOTTOM_RADIUS_KM, 0.0);
    float h1Km = max(r1Km - ATMO_BOTTOM_RADIUS_KM, 0.0);
    float turb = clamp(turbidity, 0.30, 6.0);
    float rainC = clamp(rain, 0.0, 1.0);

    AtmoSpec8MiePrecomp miePre = makeAtmoSpec8MiePrecomp(turb, rainC);

    vec4 tauLo = vec4(0.0);
    vec4 tauHi = vec4(0.0);
    if (abs(h1Km - h0Km) <= 10.0) {
        // Exact symmetric 3-point 8-band Simpson chord (error < 0.004 across L0/L1/Cong/L2, grazing & r0 > r1).
        float rMidKm = max(length(0.5 * (roCloudM + rayEndCloudM)) * 0.001, ATMO_BOTTOM_RADIUS_KM);
        float hMidKm = max(rMidKm - ATMO_BOTTOM_RADIUS_KM, 0.0);
        AtmoMediumSpec8 m0 = sampleAtmoMediumSpec8Precomp(h0Km, miePre);
        AtmoMediumSpec8 mM = sampleAtmoMediumSpec8Precomp(hMidKm, miePre);
        AtmoMediumSpec8 m1 = sampleAtmoMediumSpec8Precomp(h1Km, miePre);
        tauLo = (m0.extinction.lo + 4.0 * mM.extinction.lo + m1.extinction.lo) * (distKm / 6.0);
        tauHi = (m0.extinction.hi + 4.0 * mM.extinction.hi + m1.extinction.hi) * (distKm / 6.0);
    } else {
        // 4-step quadratic 8-band chord anchored at lower-altitude endpoint (resolves sea-level Mie spike for 80 km NLC).
        vec3 pLow = (r0Km <= r1Km) ? roCloudM : rayEndCloudM;
        vec3 pDelta = (r0Km <= r1Km) ? (rayEndCloudM - roCloudM) : (roCloudM - rayEndCloudM);
        for (int i = 0; i < 4; ++i) {
            float u0 = float(i) * 0.25;
            float u1 = float(i + 1) * 0.25;
            float s0 = u0 * u0;
            float s1 = u1 * u1;
            float dsKm = (s1 - s0) * distKm;
            vec3 pMid = pLow + pDelta * (0.5 * (s0 + s1));
            float hMidKm = max(length(pMid) * 0.001 - ATMO_BOTTOM_RADIUS_KM, 0.0);
            AtmoMediumSpec8 m = sampleAtmoMediumSpec8Precomp(hMidKm, miePre);
            tauLo += m.extinction.lo * dsKm;
            tauHi += m.extinction.hi * dsKm;
        }
    }
    // Match terrain/horizon aerosol perspective on tropospheric cloud chords while keeping
    // steep overhead clouds and high-altitude mesospheric NLCs (deltaH > 10 km) crisp 1.0x.
    float troposphereGate = 1.0 - smoothstep(8.0, 20.0, abs(h1Km - h0Km));
    float horizWeight = (1.0 - smoothstep(0.06, 0.42, abs(rayDir.y))) * troposphereGate;
    float hazeScale = mix(1.0, mix(2.35, 3.10, rainC), horizWeight);
    tauLo *= hazeScale;
    tauHi *= hazeScale;

    vec3 airTrans = clamp(atmoSpec8ToTransRgb(exp(-tauLo), exp(-tauHi)), vec3(0.0), vec3(1.0));
    // Smooth low-elevation atmospheric horizon blend into skyViewLUT for rayDir.y in [0.0, 0.16]
    // so distant horizon clouds dissolve naturally into blue/golden haze instead of dark slabs.
    float lowElev = 1.0 - smoothstep(0.0, 0.16, max(rayDir.y, 0.0));
    float lowFade = lowElev
                  * smoothstep(3.5, 16.0, distKm)
                  * (1.0 - smoothstep(2.5, 5.5, h0Km))
                  * troposphereGate;
    airTrans *= (1.0 - 0.72 * lowFade * lowFade);
    return mix((1.0 - clamp(cloudTrans, 0.0, 1.0)) * clearSky, cloudScat, airTrans);
}

// ---------- Warped Beer Shadow Map Sampling ----------

// 4-tap hardware bilinear Cubic B-Spline filter (C^2 smooth, strictly convex/non-ringing).
float sampleBsmCubicBSplineAlpha(sampler2D bsmTex, vec2 uv) {
    vec2 texSize = max(vec2(textureSize(bsmTex, 0)), vec2(1.0));
    vec2 invTexSize = 1.0 / texSize;
    vec2 tc = uv * texSize - 0.5;
    vec2 f = fract(tc);
    vec2 tcBase = tc - f;

    vec2 f2 = f * f;
    vec2 f3 = f2 * f;
    vec2 omf = 1.0 - f;
    vec2 w0 = (omf * omf * omf) * (1.0 / 6.0);
    vec2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    vec2 w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
    vec2 w3 = f3 * (1.0 / 6.0);

    vec2 g0 = w0 + w1;
    vec2 g1 = w2 + w3;
    vec2 h0 = (w1 / g0) - 0.5;
    vec2 h1 = (w3 / g1) + 1.5;

    vec2 uv0 = (tcBase + h0) * invTexSize;
    vec2 uv1 = (tcBase + h1) * invTexSize;

    float s00 = textureLod(bsmTex, vec2(uv0.x, uv0.y), 0.0).a;
    float s10 = textureLod(bsmTex, vec2(uv1.x, uv0.y), 0.0).a;
    float s01 = textureLod(bsmTex, vec2(uv0.x, uv1.y), 0.0).a;
    float s11 = textureLod(bsmTex, vec2(uv1.x, uv1.y), 0.0).a;
    return mix(mix(s11, s01, g0.x), mix(s10, s00, g0.x), g0.y);
}

float sampleBeerShadowMapInternal(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds, bool cumulusOnly) {
    if (bsmBounds.w < 0.5) {
        return 1.0;
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return 1.0;
    }
    vec2 ndcXY = clip.xy / clip.w;
    vec2 warped = ndcXY / (1.0 + length(ndcXY));
    float r = length(warped);
    if (r >= 0.95) {
        return 1.0;
    }
    // Inverted-Y Vulkan viewport convention
    vec2 uv = vec2(warped.x * 0.5 + 0.5, 0.5 - warped.y * 0.5);
    float rawTrans = cumulusOnly
        ? textureLod(bsmTex, uv, 0.0).r
        : sampleBsmCubicBSplineAlpha(bsmTex, uv);
    float safeTrans = (isnan(rawTrans) || isinf(rawTrans)) ? 1.0 : clamp(rawTrans, 0.02, 1.0);
    float edgeMask = 1.0 - smoothstep(0.88, 0.95, r);
    return mix(1.0, safeTrans, edgeMask);
}

float sampleBeerShadowMap(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    return sampleBeerShadowMapInternal(bsmTex, bsmVP, camRelPos, bsmBounds, false);
}

float sampleBeerShadowMapCumulus(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    return sampleBeerShadowMapInternal(bsmTex, bsmVP, camRelPos, bsmBounds, true);
}

// Single-fetch volumetric BSM sample returning vec2(cumulusRaysR, altocumulusSoftG)
// for crisp cloud-gap crepuscular shafts in froxel_inject.comp.
vec2 sampleBeerShadowMapVolumetric(sampler2D bsmTex, mat4 bsmVP, vec3 camRelPos, vec4 bsmBounds) {
    if (bsmBounds.w < 0.5) {
        return vec2(1.0);
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (abs(clip.w) < 1e-6) {
        return vec2(1.0);
    }
    vec2 ndcXY = clip.xy / clip.w;
    vec2 warped = ndcXY / (1.0 + length(ndcXY));
    float r = length(warped);
    if (r >= 0.95) {
        return vec2(1.0);
    }
    // Inverted-Y Vulkan viewport convention
    vec2 uv = vec2(warped.x * 0.5 + 0.5, 0.5 - warped.y * 0.5);
    vec2 rg = textureLod(bsmTex, uv, 0.0).rg;
    float safeR = (isnan(rg.r) || isinf(rg.r)) ? 1.0 : clamp(rg.r, 0.02, 1.0);
    float safeG = (isnan(rg.g) || isinf(rg.g)) ? 1.0 : clamp(rg.g, 0.02, 1.0);
    float edgeMask = 1.0 - smoothstep(0.88, 0.95, r);
    return mix(vec2(1.0), vec2(safeR, safeG), edgeMask);
}

vec3 sampleBeerShadowMapVolumetricWithFade(
    sampler2D bsmTex,
    mat4 bsmVP,
    vec3 camRelPos,
    vec4 bsmBounds,
    out float outEdgeFade
) {
    outEdgeFade = 0.0;
    if (bsmBounds.w < 0.5) {
        return vec3(1.0);
    }
    vec4 clip = bsmVP * vec4(camRelPos, 1.0);
    if (clip.w <= 1e-4) {
        return vec3(1.0);
    }
    vec2 ndcXY = clip.xy / clip.w;
    vec2 warped = ndcXY / (1.0 + length(ndcXY));
    float r = length(warped);
    if (r >= 0.92) {
        return vec3(1.0);
    }
    vec2 uv = vec2(warped.x * 0.5 + 0.5, 0.5 - warped.y * 0.5);
    vec3 rgb = clamp(textureLod(bsmTex, uv, 0.0).rgb, vec3(0.02), vec3(1.0));
    outEdgeFade = 1.0 - smoothstep(0.74, 0.92, r);
    return rgb;
}

#endif
