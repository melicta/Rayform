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

// Samples the shared 128x128x64 RGBA8_UNORM 3D Spatiotemporal Blue Noise (STBN) texture
// (.rg = 2D vector STBN, .b/.a = 2 independent scalar STBN channels). Uses power-of-2 bitmasks
// (zero OpSRem/OpSMod) and falls back cleanly to IGN if a 1x1x2 dummy is ever bound.
vec4 sampleStbn4(sampler3D stbnTex, ivec2 px, uint frame) {
    ivec3 sz = textureSize(stbnTex, 0);
    if (sz.x <= 1) {
        vec2 p = vec2(px);
        float f = float(frame & 63u);
        return vec4(
            ignHash(p + vec2(f * 5.588238, 0.0)),
            ignHash(p + vec2(f * 7.213 + 17.3, 31.7)),
            ignHash(p + vec2(f * 3.17 + 43.1, 11.9)),
            ignHash(p + vec2(f * 9.41 + 7.7, 53.3))
        );
    }
    return texelFetch(stbnTex, ivec3(px.x & (sz.x - 1), px.y & (sz.y - 1), int(frame) & (sz.z - 1)), 0);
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
    vec4 nearH = invCurrMVP[0] * ndcXY.x + invCurrMVP[1] * ndcXY.y + invCurrMVP[3];
    vec4 midH = nearH + invCurrMVP[2] * 0.5;
    vec3 nearP = nearH.xyz / (abs(nearH.w) > 1e-6 ? nearH.w : 1.0);
    vec3 midP = midH.xyz / (abs(midH.w) > 1e-6 ? midH.w : 1.0);
    vec3 rawRay = midP - nearP;
    float rawRayLen = length(rawRay);
    return (rawRayLen > 1e-6) ? (rawRay / rawRayLen) : vec3(0.0, 1.0, 0.0);
}

// ============================================================================
// Bit-Exact R16G16B16A16_UNORM gNormalMat Encoding / Decoding (P1-B)
//   R, G (2x UNORM16): Cigolle et al. (2014) branchless octahedral unit normal
//                      mapped [-1, 1] -> [0, 65534/65535] so 0.0 lands on exact
//                      integer 32767 (0.000000 deg error on all 6 cardinal axes,
//                      <= 0.0036 deg max across the entire unit sphere).
//   B    (UNORM16):    bits 0..7  = dry linear roughness byte (0..255)
//                      bits 8..15 = LabPBR 1.3 F0 / metal byte (0..255)
//   A    (UNORM16):    bits 0..3  = matId (0u = GBUF_MAT_SKY, 14u = GBUF_MAT_PARTICLE)
//                      bits 4..9  = skyLight6 (0..63; 0 is exact 0.0 for 0% cave_leak)
//                      bits 10..15 = porSss6 (0..15 = porosity 0..64/255,
//                                             16..63 = SSS 65..255/255; zero boundary bleed)
// Clear value vec4(0.0) decodes cleanly to matId == GBUF_MAT_SKY (0u).
// ============================================================================
vec2 octWrap(vec2 v) {
    return (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 octEncode(vec3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    vec3 nn = (l1 > 1e-6) ? (n / l1) : vec3(0.0, 1.0, 0.0);
    vec2 p = nn.xy;
    if (nn.z < 0.0) {
        p = octWrap(p);
    }
    const float halfScale = 32767.0 / 65535.0;
    return clamp(p * halfScale + halfScale, vec2(0.0), vec2(1.0));
}

vec3 octDecode(vec2 f) {
    vec2 p = clamp(f * (65535.0 / 32767.0) - 1.0, vec2(-1.0), vec2(1.0));
    vec3 n = vec3(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float len2 = dot(n, n);
    return (len2 > 1e-12) ? (n * inversesqrt(len2)) : vec3(0.0, 1.0, 0.0);
}

vec4 packGNormalMatUnorm16(vec3 N, float rough, uint labPbrG, uint matId, float skyNorm, float porSss) {
    vec2 oct = octEncode(N);
    uint r8 = uint(clamp(round(clamp(rough, 0.0, 1.0) * 255.0), 0.0, 255.0));
    uint g8 = labPbrG & 0xFFu;
    uint b16 = r8 | (g8 << 8u);

    uint m4 = matId & 0xFu;
    uint sky6 = uint(clamp(round(clamp(skyNorm, 0.0, 1.0) * 63.0), 0.0, 63.0));
    float pClamped = clamp(porSss, 0.0, 1.0);
    uint por6;
    if (pClamped <= (64.5 / 255.0)) {
        por6 = min(15u, uint(round(pClamped * (255.0 / 64.0) * 15.0)));
    } else {
        por6 = 16u + min(47u, uint(round(clamp((pClamped * 255.0 - 65.0) * (1.0 / 190.0), 0.0, 1.0) * 47.0)));
    }
    uint a16 = m4 | (sky6 << 4u) | (por6 << 10u);
    return vec4(oct, float(b16) * (1.0 / 65535.0), float(a16) * (1.0 / 65535.0));
}

uint unpackGNormalMatId(vec4 g) {
    return uint(round(clamp(g.a, 0.0, 1.0) * 65535.0)) & 0xFu;
}

bool unpackGNormalMatValid(vec4 g) {
    return unpackGNormalMatId(g) != GBUF_MAT_SKY;
}

vec3 unpackGNormalMatNormal(vec4 g) {
    return unpackGNormalMatValid(g) ? octDecode(g.xy) : vec3(0.0, 1.0, 0.0);
}

float unpackGNormalMatSky(vec4 g) {
    uint a16 = uint(round(clamp(g.a, 0.0, 1.0) * 65535.0));
    return float((a16 >> 4u) & 0x3Fu) * (1.0 / 63.0);
}

void unpackGNormalMatPbr(vec4 g, out float rough, out uint labPbrG, out float porSss) {
    uint b16 = uint(round(clamp(g.b, 0.0, 1.0) * 65535.0));
    rough = float(b16 & 0xFFu) * (1.0 / 255.0);
    labPbrG = (b16 >> 8u) & 0xFFu;
    uint a16 = uint(round(clamp(g.a, 0.0, 1.0) * 65535.0));
    uint por6 = (a16 >> 10u) & 0x3Fu;
    porSss = (por6 <= 15u)
            ? (float(por6) * (64.0 / (15.0 * 255.0)))
            : ((65.0 + float(por6 - 16u) * (190.0 / 47.0)) * (1.0 / 255.0));
}

void unpackGNormalMatUnorm16(
    vec4 g,
    out vec3 N,
    out float rough,
    out uint labPbrG,
    out uint matId,
    out float skyNorm,
    out float porSss
) {
    uint a16 = uint(round(clamp(g.a, 0.0, 1.0) * 65535.0));
    matId = a16 & 0xFu;
    skyNorm = float((a16 >> 4u) & 0x3Fu) * (1.0 / 63.0);
    uint por6 = (a16 >> 10u) & 0x3Fu;
    porSss = (por6 <= 15u)
            ? (float(por6) * (64.0 / (15.0 * 255.0)))
            : ((65.0 + float(por6 - 16u) * (190.0 / 47.0)) * (1.0 / 255.0));
    uint b16 = uint(round(clamp(g.b, 0.0, 1.0) * 65535.0));
    rough = float(b16 & 0xFFu) * (1.0 / 255.0);
    labPbrG = (b16 >> 8u) & 0xFFu;
    N = (matId != GBUF_MAT_SKY) ? octDecode(g.xy) : vec3(0.0, 1.0, 0.0);
}

uint unpackMatId(float nmAlpha) {
    return uint(round(clamp(nmAlpha, 0.0, 1.0) * 65535.0)) & 0xFu;
}

bool isEntityMat(uint matId) {
    return matId == GBUF_MAT_ENTITY || matId == GBUF_MAT_ENTITY_METAL;
}

float unpackSkyLight(float nmAlpha) {
    uint a16 = uint(round(clamp(nmAlpha, 0.0, 1.0) * 65535.0));
    return float((a16 >> 4u) & 0x3Fu) * (1.0 / 63.0);
}

// Exact normalized C1 analytical AgX hyperbolic sigmoid (Quasi / Blender AgX).
// Satisfies f(0) = 0, f(x0) = y0, f(1) = 1 with continuous slope s = 2.45 at fulcrum x0 = 10 / 16.5.
// T5-P1: Precomputed kt/ks constants and per-channel parameter selection before pow() halve 12 -> 6 pow().
vec3 agxDefaultContrastApprox(vec3 x) {
    const float x0 = 10.0 / 16.5;
    const float y0 = 0.45866;
    const float s = 2.45;
    const float pt = 1.5;
    const float ps = 1.65;
    const float invPt = 1.0 / pt;
    const float invPs = 1.0 / ps;
    const float kt = 0.520025357; // sx0 / pow(pow(sx0 / y0, pt) - 1.0, 1.0 / pt)
    const float ks = 0.726932054; // sx1 / pow(pow(sx1 / (1.0 - y0), ps) - 1.0, 1.0 / ps)

    vec3 t = clamp(x, vec3(0.0), vec3(1.0));
    bvec3 isSh = greaterThan(t, vec3(x0));
    vec3 d = max(mix(vec3(x0) - t, t - vec3(x0), isSh), vec3(0.0));
    vec3 k = mix(vec3(kt), vec3(ks), isSh);
    vec3 p = mix(vec3(pt), vec3(ps), isSh);
    vec3 invP = mix(vec3(invPt), vec3(invPs), isSh);
    vec3 sgn = mix(vec3(-1.0), vec3(1.0), isSh);
    vec3 sd = s * d;
    return vec3(y0) + sgn * (sd / pow(vec3(1.0) + pow(max(sd / k, vec3(1e-6)), p), invP));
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
