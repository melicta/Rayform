#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#include "hybrid/common.glsl"
#include "hybrid/params.glsl"

layout (binding = 0, std430) readonly buffer TonemapParams {
    HYBRID_UPSCALER_PARAMS_FIELDS
} params;

layout (binding = 1) uniform sampler2D InUpscaledHdr;
layout (binding = 2) uniform sampler2D InBloom;
layout (binding = 3, std430) readonly buffer ExposureState {
    vec4 state;
} exposureIn;

layout (location = 0) in vec2 inUV;
layout (location = 0) out vec4 fragColor;

// P4.4: Packed FP16 AgX contrast curve, forward/inverse matrices, grading, and sRGB EOTF
// for 2x throughput across all 4.95M native display pixels on Turing/Ada.
f16vec3 agxDefaultContrastApprox16(f16vec3 x) {
    const float16_t x0 = float16_t(10.0 / 16.5);
    const float16_t y0 = 0.45866hf;
    const float16_t s = 2.45hf;
    const float16_t pt = 1.5hf;
    const float16_t ps = 1.65hf;
    const float16_t invPt = float16_t(1.0 / 1.5);
    const float16_t invPs = float16_t(1.0 / 1.65);
    const float16_t kt = 0.520025357hf;
    const float16_t ks = 0.726932054hf;

    f16vec3 t = clamp(x, f16vec3(0.0hf), f16vec3(1.0hf));
    bvec3 isSh = greaterThan(t, f16vec3(x0));
    f16vec3 d = max(mix(f16vec3(x0) - t, t - f16vec3(x0), isSh), f16vec3(0.0hf));
    f16vec3 k = mix(f16vec3(kt), f16vec3(ks), isSh);
    f16vec3 p = mix(f16vec3(pt), f16vec3(ps), isSh);
    f16vec3 invP = mix(f16vec3(invPt), f16vec3(invPs), isSh);
    f16vec3 sgn = mix(f16vec3(-1.0hf), f16vec3(1.0hf), isSh);
    f16vec3 sd = s * d;
    return f16vec3(y0) + sgn * (sd / pow(f16vec3(1.0hf) + pow(max(sd / k, f16vec3(1e-4hf)), p), invP));
}

f16vec3 agxTonemap16(f16vec3 val) {
    const f16mat3 agx_mat = f16mat3(
        0.84247906hf, 0.04232824hf, 0.04237565hf,
        0.07843360hf, 0.87846864hf, 0.07843360hf,
        0.07922375hf, 0.07916613hf, 0.87914297hf
    );
    const f16mat3 agx_mat_inv = f16mat3(
        1.19687901hf, -0.05289685hf, -0.05297164hf,
        -0.09802088hf, 1.15190313hf, -0.09804345hf,
        -0.09902974hf, -0.09896118hf, 1.15107367hf
    );
    const float16_t min_ev = -12.473931hf;
    const float16_t inv_ev_range = float16_t(1.0 / 16.5);

    // 1e-4hf is normal FP16 (> 6.1e-5) and below 2^min_ev (~1.76e-4), avoiding subnormal log2.
    val = agx_mat * max(val, f16vec3(1e-4hf));
    val = clamp((log2(max(val, f16vec3(1e-4hf))) - min_ev) * inv_ev_range, f16vec3(0.0hf), f16vec3(1.0hf));
    val = agxDefaultContrastApprox16(val);
    val = agx_mat_inv * val;
    return clamp(val, f16vec3(0.0hf), f16vec3(1.0hf));
}

f16vec3 agxTonemapScenic16(f16vec3 hdr, bool isOverworld, bool hasSky) {
    f16vec3 safeHdr = max(hdr, f16vec3(0.0hf));
    if (isOverworld && hasSky) {
        float16_t lum = dot(safeHdr, f16vec3(0.2126hf, 0.7152hf, 0.0722hf));
        if (lum < 0.08hf) {
            float16_t warmProtect = clamp((safeHdr.r - safeHdr.b) / max(safeHdr.r + 1e-4hf, 0.02hf), 0.0hf, 1.0hf);
            float16_t rodWeight = exp(-lum * 45.0hf) * (1.0hf - smoothstep(0.02hf, 0.08hf, lum))
                    * (1.0hf - warmProtect * 0.85hf) * 0.28hf;
            f16vec3 rodColor = f16vec3(lum) * (f16vec3(0.72hf, 0.84hf, 1.0hf) * 1.15hf);
            safeHdr = mix(safeHdr, rodColor, rodWeight);
        }
    }

    f16vec3 col = agxTonemap16(safeHdr);

    float16_t baseLum = dot(col, f16vec3(0.2126hf, 0.7152hf, 0.0722hf));
    float16_t hiRoll = 1.0hf - smoothstep(0.78hf, 0.96hf, baseLum);
    float16_t amberRoseMask = clamp((col.r - col.g) * 2.4hf, 0.0hf, 1.0hf);
    float16_t warmDiff = smoothstep(0.02hf, 0.25hf, col.r - col.b);
    col.g *= (1.0hf - 0.04hf * amberRoseMask * warmDiff * hiRoll);

    float16_t outLum = dot(col, f16vec3(0.2126hf, 0.7152hf, 0.0722hf));
    float16_t skyMask = clamp((col.b - col.r) * 2.5hf, 0.0hf, 1.0hf);
    float16_t warmMask = clamp((col.r - col.b) * 2.0hf * smoothstep(0.05hf, 0.5hf, col.g), 0.0hf, 1.0hf);
    float16_t satBoost = 1.0hf + (0.08hf * skyMask + 0.06hf * warmMask + 0.07hf * amberRoseMask) * hiRoll;
    col = mix(f16vec3(outLum), col, satBoost);

    return clamp(col, f16vec3(0.0hf), f16vec3(1.0hf));
}

f16vec3 srgbToLinear16(f16vec3 c) {
    c = max(c, f16vec3(0.0hf));
    return mix(c * float16_t(1.0 / 12.92), pow((c + 0.055hf) * float16_t(1.0 / 1.055), f16vec3(2.4hf)),
            step(f16vec3(0.04045hf), c));
}

// Perceptual Reinhard-sqrt domain [0, 1) for halo-free HDR CAS (FP32 for high-radiance accuracy).
vec3 casEncode(vec3 x) {
    x = max(x, vec3(0.0));
    return sqrt(x / (1.0 + x));
}

vec3 casDecode(vec3 p) {
    vec3 m = min(p * p, vec3(0.999983));
    return m / (1.0 - m);
}

void main() {
    vec3 hdr32 = sanitizeRgb(texture(InUpscaledHdr, inUV).rgb, 60000.0);

    // POST-02: unified EV100 auto-exposure [0.04, 16.0]
    float rawExposure = exposureIn.state.x;
    bool expValid = (exposureIn.state.z > 0.5 && !isnan(rawExposure) && !isinf(rawExposure));
    float exposure = expValid
            ? clamp(rawExposure, 0.04, 16.0)
            : clamp(params.exposureParams.z, 0.04, 16.0);

    // Zero-cost 5-tap AMD FidelityFX CAS for DLSS (bits 24..31 of swapchainFlags.w).
    // Uniform branch: skips all 4 neighbor fetches when inactive (FSR 3 / native / sharpness=0).
    float casSharp = float((uint(params.swapchainFlags.w) >> 24u) & 0xFFu) * (1.0 / 255.0);
    if (casSharp > 0.005) {
        vec3 pc = casEncode(hdr32 * exposure);
        vec3 pn = casEncode(sanitizeRgb(textureLodOffset(InUpscaledHdr, inUV, 0.0, ivec2( 0, -1)).rgb, 60000.0) * exposure);
        vec3 ps = casEncode(sanitizeRgb(textureLodOffset(InUpscaledHdr, inUV, 0.0, ivec2( 0,  1)).rgb, 60000.0) * exposure);
        vec3 pe = casEncode(sanitizeRgb(textureLodOffset(InUpscaledHdr, inUV, 0.0, ivec2( 1,  0)).rgb, 60000.0) * exposure);
        vec3 pw = casEncode(sanitizeRgb(textureLodOffset(InUpscaledHdr, inUV, 0.0, ivec2(-1,  0)).rgb, 60000.0) * exposure);

        vec3 mn = min(pc, min(min(pn, ps), min(pe, pw)));
        vec3 mx = max(pc, max(max(pn, ps), max(pe, pw)));
        vec3 amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, vec3(1e-5)), vec3(0.0), vec3(1.0)));
        // Subtle negative lobe (max -0.08 at sharpness=1.0) + strict [min, max] anti-ringing clamp.
        vec3 w = (-0.08 * casSharp) * amp;
        vec3 sharpP = clamp((pc + w * (pn + ps + pe + pw)) / (1.0 + 4.0 * w), mn, mx);
        hdr32 = clamp(casDecode(sharpP) / exposure, vec3(0.0), vec3(60000.0));
    }

    f16vec3 hdr = f16vec3(hdr32);

    f16vec3 bloom = f16vec3(sanitizeRgb(texture(InBloom, inUV).rgb, 60000.0));
    // POST-01: energy-conserving linear optical PSF convolution (no additive glow or storm boost)
    hdr = mix(hdr, bloom, 0.04hf);

    bool isOverworld = (params.swapchainFlags.z == 0);
    bool hasSky = (params.swapchainFlags.y != 0);
    if (isOverworld && hasSky) {
        // Physically motivated CIE scotopic/mesopic Purkinje rod-vision shift on pre-exposure radiance:
        // inactive in daylight (sceneLum > 0.075) and around warm blocklights (preLum > 0.045);
        // preserves energy ceiling (dot(rodTint, lumaW) <= 1.0) so sealed dark caves remain untouched.
        float16_t preLum = dot(hdr, f16vec3(0.2126hf, 0.7152hf, 0.0722hf));
        float rawSceneLum = exposureIn.state.y;
        float16_t sceneLum = (expValid && !isnan(rawSceneLum) && !isinf(rawSceneLum))
                ? float16_t(clamp(rawSceneLum, 0.0, 60000.0))
                : preLum;
        float16_t scotopicScene = 1.0hf - smoothstep(0.012hf, 0.075hf, sceneLum);
        float16_t scotopicPixel = 1.0hf - smoothstep(0.004hf, 0.045hf, preLum);
        float16_t warmProtect = clamp((hdr.r - hdr.b) / max(hdr.r + 0.01hf, 0.02hf), 0.0hf, 1.0hf);
        float16_t purkinjeW = scotopicScene * scotopicPixel * (1.0hf - warmProtect * 0.65hf) * 0.38hf;
        if (purkinjeW > 1e-4hf) {
            float16_t rodLum = dot(hdr, f16vec3(0.062hf, 0.608hf, 0.330hf));
            f16vec3 rodColor = f16vec3(rodLum) * f16vec3(0.76hf, 0.88hf, 1.08hf);
            hdr = mix(hdr, rodColor, purkinjeW);
        }
    }

    // Multiply in FP32 and clamp <= 60000 before FP16 AgX so bright HDR * 16.0 exposure never overflows FP16.
    f16vec3 hdrExp = f16vec3(clamp(vec3(hdr) * exposure, vec3(0.0), vec3(60000.0)));

    // POST-03: pure physical agxTonemap by default; opt-in scenic grading via swapchainFlags.w bit 16
    bool useScenic = ((params.swapchainFlags.w >> 16) & 1) != 0;
    f16vec3 srgb = useScenic
            ? agxTonemapScenic16(hdrExp, isOverworld, hasSky)
            : agxTonemap16(hdrExp);
    float ign0 = ignHash(gl_FragCoord.xy);
    float ign1 = ignHash(gl_FragCoord.xy + vec2(17.0, 31.0));
    srgb = clamp(srgb + float16_t((ign0 - ign1) * (1.0 / 255.0)), f16vec3(0.0hf), f16vec3(1.0hf));
    if (params.swapchainFlags.x != 0) {
        srgb = srgbToLinear16(srgb);
    }
    fragColor = vec4(vec3(srgb), 1.0);
}
