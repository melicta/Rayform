#ifndef HYBRID_COMMON_GLSL
#define HYBRID_COMMON_GLSL

#include "hybrid/constants.glsl"

uint hashUint(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

float nextRand(inout uint state) {
    state = hashUint(state);
    return float(state & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float ignHash(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    float invSqrt = inversesqrt(max(denom, 1e-6));
    return (1.0 - g2) * (invSqrt * invSqrt * invSqrt) * (1.0 / (4.0 * 3.14159265));
}

float sanitizeFloat(float v) {
    return (isnan(v) || isinf(v)) ? 0.0 : v;
}

float sanitizeFloatMax(float v, float maxVal) {
    return (isnan(v) || isinf(v)) ? 0.0 : clamp(v, 0.0, maxVal);
}

vec3 sanitizeRgb(vec3 v, float maxVal) {
    return vec3(
        sanitizeFloatMax(v.r, maxVal),
        sanitizeFloatMax(v.g, maxVal),
        sanitizeFloatMax(v.b, maxVal)
    );
}

// Safe upper clamp for every imageStore to r11f_g11f_b10f (B10G11R11_UFLOAT_PACK32).
// The 10-bit B channel (5e5m) max finite is 64512.0 (R/G 11-bit: 65024.0); anything above rounds
// to +Inf on store. Keep a margin below 64512.0 so rounding never produces Inf.
// Usage: imageStore(img, px, vec4(sanitizeRgb(v, B10G11R11_MAX_SAFE), a));
const float B10G11R11_MAX_SAFE = 64000.0;

// Exact IEC 61966-2-1 sRGB EOTF (piecewise; NOT the pow(c, 2.2) approximation).
vec3 srgbToLinear(vec3 c) {
    c = max(c, vec3(0.0));
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

// Exact IEC 61966-2-1 inverse sRGB EOTF (linear -> sRGB-encoded).
vec3 linearToSrgb(vec3 c) {
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

vec3 reconstructCamRelPos(mat4 invCurrMVP, vec2 uv, float depth) {
    vec2 ndcXY = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float oneMinusD = 1.0 - depth;
    vec4 farH = invCurrMVP[0] * ndcXY.x + invCurrMVP[1] * ndcXY.y + (invCurrMVP[2] + invCurrMVP[3]);
    vec4 worldH = farH - invCurrMVP[2] * oneMinusD;
    return (abs(worldH.w) > 1e-6) ? (worldH.xyz / worldH.w) : vec3(0.0);
}

// Extracts the exact view-bobbed camera eye position in camRel space from invCurrMVP.
// Since P * (0,0,0,1)^T = (0,0,P[3][2],0)^T for any perspective matrix P,
// invCurrMVP * (0,0,1,0)^T = invCurrMVP[2] is proportional to (eyeCamRel, 1).
vec3 extractEyeCamRel(mat4 invCurrMVP) {
    vec4 eyeH = invCurrMVP[2];
    return (abs(eyeH.w) > 1e-6) ? (eyeH.xyz / eyeH.w) : vec3(0.0);
}

// Reconstructs a normalized world-space sky ray safely under an infinite far plane.
// Uses z=0.0 and z=0.5 (never z=1.0, where w == 0 produces NaN).
vec3 reconstructSkyRay(mat4 invCurrMVP, vec2 uv) {
    vec2 ndcXY = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 nearH = invCurrMVP * vec4(ndcXY, 0.0, 1.0);
    vec4 midH = invCurrMVP * vec4(ndcXY, 0.5, 1.0);
    vec3 nearP = nearH.xyz / (abs(nearH.w) > 1e-6 ? nearH.w : 1.0);
    vec3 midP = midH.xyz / (abs(midH.w) > 1e-6 ? midH.w : 1.0);
    vec3 rawRay = midP - nearP;
    float rawRayLen = length(rawRay);
    return (rawRayLen > 1e-6) ? (rawRay / rawRayLen) : vec3(0.0, 1.0, 0.0);
}

uint unpackMatId(float nmAlpha) {
    return uint(floor(nmAlpha + 0.001));
}

bool isEntityMat(uint matId) {
    return matId == GBUF_MAT_ENTITY || matId == GBUF_MAT_ENTITY_METAL;
}

float unpackSkyLight(float nmAlpha) {
    return fract(nmAlpha) * (16.0 / 15.0);
}

// Exact normalized C1 analytical AgX hyperbolic sigmoid (Quasi / Blender AgX).
// Satisfies f(0) = 0, f(x0) = y0, f(1) = 1 with continuous slope s = 2.45 at fulcrum x0 = 10 / 16.5.
vec3 agxDefaultContrastApprox(vec3 x) {
    const float x0 = 10.0 / 16.5;
    const float y0 = 0.45866;
    const float s = 2.45;
    const float pt = 1.5;
    const float ps = 1.65;
    const float sx0 = s * x0;
    const float sx1 = s * (1.0 - x0);
    float kt = sx0 / pow(max(pow(sx0 / y0, pt) - 1.0, 1e-6), 1.0 / pt);
    float ks = sx1 / pow(max(pow(sx1 / (1.0 - y0), ps) - 1.0, 1e-6), 1.0 / ps);

    vec3 t = clamp(x, vec3(0.0), vec3(1.0));
    vec3 dToe = max(vec3(x0) - t, vec3(0.0));
    vec3 dSh = max(t - vec3(x0), vec3(0.0));
    vec3 fToe = vec3(y0) - (s * dToe) / pow(vec3(1.0) + pow(max((s * dToe) / kt, vec3(1e-6)), vec3(pt)), vec3(1.0 / pt));
    vec3 fSh = vec3(y0) + (s * dSh) / pow(vec3(1.0) + pow(max((s * dSh) / ks, vec3(1e-6)), vec3(ps)), vec3(1.0 / ps));
    return mix(fToe, fSh, greaterThan(t, vec3(x0)));
}

vec3 agxTonemap(vec3 val) {
    const mat3 agx_mat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agx_mat_inv = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    const float min_ev = -12.4739311883324;

    val = agx_mat * max(val, vec3(1e-6));
    val = clamp((log2(max(val, vec3(1e-6))) - min_ev) / 16.5, 0.0, 1.0);
    val = agxDefaultContrastApprox(val);
    val = agx_mat_inv * val;
    return clamp(val, 0.0, 1.0);
}

vec3 agxTonemapScenic(vec3 hdr, bool isOverworld, bool hasSky) {
    vec3 safeHdr = max(hdr, vec3(0.0));
    // Subtle Photon-inspired Purkinje rod-vision shift in very dark moonlit Overworld exteriors.
    // Preserves warm blocklight colors (torches/lava/lanterns where R >> B).
    if (isOverworld && hasSky) {
        float lum = dot(safeHdr, vec3(0.2126, 0.7152, 0.0722));
        float warmProtect = clamp((safeHdr.r - safeHdr.b) / max(safeHdr.r + 1e-4, 0.02), 0.0, 1.0);
        float rodWeight = exp(-lum * 45.0) * (1.0 - smoothstep(0.02, 0.08, lum)) * (1.0 - warmProtect * 0.85) * 0.28;
        vec3 rodColor = vec3(lum) * (vec3(0.72, 0.84, 1.0) * 1.15);
        safeHdr = mix(safeHdr, rodColor, rodWeight);
    }

    vec3 col = agxTonemap(safeHdr);

    // Preserve photographic sunset amber/rose chroma (countering AgX's subtle green-drift on saturated
    // red-orange highlights) and cerulean/twilight sky crispness without shifting neutrals or foliage.
    float baseLum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float hiRoll = 1.0 - smoothstep(0.78, 0.96, baseLum);
    float amberRoseMask = clamp((col.r - col.g) * 2.4, 0.0, 1.0);
    float warmDiff = smoothstep(0.02, 0.25, col.r - col.b);
    col.g *= (1.0 - 0.04 * amberRoseMask * warmDiff * hiRoll);

    float outLum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float skyMask = clamp((col.b - col.r) * 2.5, 0.0, 1.0);
    float warmMask = clamp((col.r - col.b) * 2.0 * smoothstep(0.05, 0.5, col.g), 0.0, 1.0);
    float satBoost = 1.0 + (0.08 * skyMask + 0.06 * warmMask + 0.07 * amberRoseMask) * hiRoll;
    col = mix(vec3(outLum), col, satBoost);

    return clamp(col, 0.0, 1.0);
}

#endif
