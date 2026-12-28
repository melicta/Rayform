#ifndef HYBRID_ATMOSPHERE_GLSL
#define HYBRID_ATMOSPHERE_GLSL

const mat2 HYBRID_CAUSTIC_ROT = mat2(-0.73736888, 0.67549029, -0.67549029, -0.73736888);

vec3 getDimBackdrop(int dimMode, vec3 envFogLin) {
    if (dimMode == 1) {
        return max(envFogLin * 1.15, vec3(0.085, 0.018, 0.012));
    }
    if (dimMode == 2) {
        return max(envFogLin * 0.85, vec3(0.018, 0.012, 0.032));
    }
    return vec3(0.0);
}

vec3 evalOverworldSkyColor(vec3 rayDir, vec3 sunDir, vec3 sunColor, float rawElev, float sunIntensity) {
    float dayFactor = clamp((rawElev + 0.08) * 2.5, 0.0, 1.0);

    vec3 horizon = mix(vec3(0.03, 0.045, 0.11), vec3(0.55, 0.72, 0.94), dayFactor);
    vec3 zenith = mix(vec3(0.012, 0.02, 0.065), vec3(0.18, 0.42, 0.88), dayFactor);
    float upMask = clamp(rayDir.y, 0.0, 1.0);
    vec3 procSky = mix(horizon, zenith, pow(upMask, 0.58));

    // Blend subtle sunset warm horizon band when sun is near horizon
    float twilight = clamp(1.0 - abs(rawElev) * 4.0, 0.0, 1.0);
    float sunAlign = max(dot(rayDir, sunDir), 0.0);
    procSky += vec3(0.85, 0.38, 0.14) * (twilight * pow(sunAlign, 4.0) * pow(1.0 - upMask, 2.5) * 0.65);

    // Sun Mie glow & solar disc (or subtle procedural moon disc at night)
    if (rawElev > -0.05) {
        float sunGlow = pow(sunAlign, 48.0) * 0.45 + pow(sunAlign, 512.0) * 14.0;
        procSky += sunColor * (sunIntensity * sunGlow * 0.35);
    } else if (rawElev < -0.02) {
        float moonDisc = smoothstep(0.9991, 0.9996, sunAlign) * 1.35 + pow(sunAlign, 96.0) * 0.14;
        procSky += sunColor * (sunIntensity * moonDisc);
    }
    return procSky;
}

vec2 causticHash22(ivec2 p) {
    uvec2 q = uvec2(p) * uvec2(1597334673u, 3812015801u);
    q = (q.x ^ q.y) * uvec2(1597334673u, 3812015801u);
    return vec2(q & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float voronoiCaustic(vec2 p, float t) {
    ivec2 n = ivec2(floor(p));
    vec2 f = p - vec2(n);
    float md = 1.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 g = ivec2(i, j);
            vec2 h = causticHash22(n + g);
            vec2 o = 0.5 + 0.42 * sin(t * 1.15 + 6.2831853 * h);
            vec2 r = vec2(g) + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

// Analytical 3-wave Hessian Jacobian caustics with depth-dependent focal length & subtle RGB dispersion.
vec3 evalWaveHessianCausticsRgb(vec2 xz, float depthM, float timeSec) {
    vec2 p = mod(xz, 2048.0);

    // 3 non-orthogonal wave components (0 deg, 53 deg, 119 deg), |k| = 1.85, 2.65, 3.55,
    // curvature amplitudes C = 0.72, 0.58, 0.44 (sum = 1.74), speeds w = 2.1, 2.6, 3.1.
    const vec2 u0 = vec2(1.0, 0.0);
    const vec2 u1 = vec2(0.60181502, 0.79863551);
    const vec2 u2 = vec2(-0.48480962, 0.87461971);

    float s0 = -sin(dot(1.85 * u0, p) - 2.1 * timeSec);
    float s1 = -sin(dot(2.65 * u1, p) - 2.6 * timeSec);
    float s2 = -sin(dot(3.55 * u2, p) - 3.1 * timeSec);

    float c0 = 0.72 * s0;
    float c1 = 0.58 * s1;
    float c2 = 0.44 * s2;

    float Hxx = c0 * (u0.x * u0.x) + c1 * (u1.x * u1.x) + c2 * (u2.x * u2.x);
    float Hxy = c0 * (u0.x * u0.y) + c1 * (u1.x * u1.y) + c2 * (u2.x * u2.y);
    float Hyy = c0 * (u0.y * u0.y) + c1 * (u1.y * u1.y) + c2 * (u2.y * u2.y);

    float fBase = clamp(depthM * 0.22, 0.10, 1.35);
    vec3 fRgb = fBase * vec3(0.95, 1.00, 1.06);
    vec3 det = (vec3(1.0) + fRgb * Hxx) * (vec3(1.0) + fRgb * Hyy) - (fRgb * Hxy) * (fRgb * Hxy);
    return clamp(vec3(1.0) / max(abs(det), vec3(0.22)) - vec3(0.85), vec3(0.0), vec3(2.6));
}

float evalSurfaceCaustics(vec2 xz, float timeSec) {
    return dot(evalWaveHessianCausticsRgb(xz, 2.0, timeSec), vec3(0.2126, 0.7152, 0.0722));
}

#endif
