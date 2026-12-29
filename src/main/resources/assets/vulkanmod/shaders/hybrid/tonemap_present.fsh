#version 450
#extension GL_GOOGLE_include_directive : enable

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

void main() {
    vec3 hdr = sanitizeRgb(texture(InUpscaledHdr, inUV).rgb, 60000.0);

    vec3 bloom = sanitizeRgb(texture(InBloom, inUV).rgb, B10G11R11_MAX_SAFE);
    // POST-01: energy-conserving linear optical PSF convolution (no additive glow or storm boost)
    hdr = mix(hdr, bloom, 0.04);

    // POST-02: apply unified auto-exposure directly (safety guard [0.15, 2.35] only)
    float rawExposure = exposureIn.state.x;
    float exposure = (exposureIn.state.z > 0.5 && !isnan(rawExposure) && !isinf(rawExposure))
            ? clamp(rawExposure, 0.15, 2.35)
            : params.exposureParams.z;
    hdr *= exposure;

    // POST-03: pure physical agxTonemap by default; opt-in scenic grading via swapchainFlags.w bit 16
    bool useScenic = ((params.swapchainFlags.w >> 16) & 1) != 0;
    vec3 srgb = useScenic
            ? agxTonemapScenic(hdr, params.swapchainFlags.z == 0, params.swapchainFlags.y != 0)
            : agxTonemap(hdr);
    float ign0 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ign1 = fract(52.9829189 * fract(dot(gl_FragCoord.xy + vec2(17.0, 31.0), vec2(0.06711056, 0.00583715))));
    srgb = clamp(srgb + (ign0 - ign1) * (1.0 / 255.0), 0.0, 1.0);
    if (params.swapchainFlags.x != 0) {
        srgb = clamp(srgb, 0.0, 1.0);
        vec3 lo = srgb / 12.92;
        vec3 hi = pow((srgb + 0.055) / 1.055, vec3(2.4));
        srgb = mix(lo, hi, step(vec3(0.04045), srgb));
    }
    fragColor = vec4(srgb, 1.0);
}
