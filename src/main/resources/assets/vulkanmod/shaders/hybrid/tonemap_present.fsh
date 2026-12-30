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

    // POST-02: apply unified EV100 auto-exposure [0.04, 16.0] + subtle Purkinje mesopic/scotopic shift
    float rawExposure = exposureIn.state.x;
    bool expValid = (exposureIn.state.z > 0.5 && !isnan(rawExposure) && !isinf(rawExposure));
    float exposure = expValid
            ? clamp(rawExposure, 0.04, 16.0)
            : clamp(params.exposureParams.z, 0.04, 16.0);

    bool isOverworld = (params.swapchainFlags.z == 0);
    bool hasSky = (params.swapchainFlags.y != 0);
    if (isOverworld && hasSky) {
        // Physically motivated CIE scotopic/mesopic Purkinje rod-vision shift on pre-exposure radiance:
        // inactive in daylight (sceneLum > 0.075) and around warm blocklights (preLum > 0.045);
        // preserves energy ceiling (dot(rodTint, lumaW) <= 1.0) so sealed dark caves remain untouched.
        float preLum = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
        float rawSceneLum = exposureIn.state.y;
        float sceneLum = (expValid && !isnan(rawSceneLum) && !isinf(rawSceneLum))
                ? max(rawSceneLum, 0.0)
                : preLum;
        float scotopicScene = 1.0 - smoothstep(0.012, 0.075, sceneLum);
        float scotopicPixel = 1.0 - smoothstep(0.004, 0.045, preLum);
        float warmProtect = clamp((hdr.r - hdr.b) / max(hdr.r + 0.01, 0.02), 0.0, 1.0);
        float purkinjeW = scotopicScene * scotopicPixel * (1.0 - warmProtect * 0.65) * 0.38;
        if (purkinjeW > 1e-4) {
            float rodLum = dot(hdr, vec3(0.062, 0.608, 0.330));
            vec3 rodColor = vec3(rodLum) * vec3(0.76, 0.88, 1.08);
            hdr = mix(hdr, rodColor, purkinjeW);
        }
    }

    hdr *= exposure;

    // POST-03: pure physical agxTonemap by default; opt-in scenic grading via swapchainFlags.w bit 16
    bool useScenic = ((params.swapchainFlags.w >> 16) & 1) != 0;
    vec3 srgb = useScenic
            ? agxTonemapScenic(hdr, isOverworld, hasSky)
            : agxTonemap(hdr);
    float ign0 = ignHash(gl_FragCoord.xy);
    float ign1 = ignHash(gl_FragCoord.xy + vec2(17.0, 31.0));
    srgb = clamp(srgb + (ign0 - ign1) * (1.0 / 255.0), 0.0, 1.0);
    if (params.swapchainFlags.x != 0) {
        srgb = srgbToLinear(srgb);
    }
    fragColor = vec4(srgb, 1.0);
}
