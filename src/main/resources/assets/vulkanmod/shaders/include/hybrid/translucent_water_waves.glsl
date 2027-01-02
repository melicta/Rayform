#ifndef HYBRID_TRANSLUCENT_WATER_WAVES_GLSL
#define HYBRID_TRANSLUCENT_WATER_WAVES_GLSL

float waterHash21(ivec2 p) {
    uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

// Single-pass quintic value noise returning vec3(value, dVal/dx, dVal/dy).
vec3 waterNoise2DGrad(vec2 p) {
    ivec2 i = ivec2(floor(p));
    vec2 f = p - vec2(i);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float a = waterHash21(i);
    float b = waterHash21(i + ivec2(1, 0));
    float c = waterHash21(i + ivec2(0, 1));
    float d = waterHash21(i + ivec2(1, 1));
    float k0 = b - a;
    float k1 = c - a;
    float k2 = a - b - c + d;
    float val = a + k0 * u.x + k1 * u.y + k2 * u.x * u.y;
    vec2 grad = du * vec2(k0 + k2 * u.y, k1 + k2 * u.x);
    return vec3(val, grad);
}

// Smooth C-infinity rounded trochoid crest shaping (IterationT AlmostIdentity ridge analog).
// Normalized by (sqrt(1 + m^2) - m) so val spans [0, 1] smoothly without endpoint clamping kinks.
// Returns vec2(value, dValue/dn).
vec2 ridgeShapeGrad(float n, float m) {
    float t = 2.0 * n - 1.0;
    float r = sqrt(t * t + m * m);
    float invDen = 1.0 / (sqrt(1.0 + m * m) - m);
    float val = clamp(1.0 - (r - m) * invDen, 0.0, 1.0);
    float dval = -(t / r) * (2.0 * invDen);
    return vec2(val, dval);
}

// Single-pass analytical-gradient 4-octave anisotropic sheared wave normal with:
// - Reverse octave evaluation (low-freq swells 4 -> 3 first with slow wave-group envelope)
// - Crest-clustering domain-pull on high-freq detail octaves (2 -> 1)
// - Purely analytical LEAN/Toksvig sub-pixel slope variance roughness AA (zero dFdx/dFdy)
vec3 evalWaveNormalAndRoughness(
    vec3 worldPos, vec3 rawN, vec3 V, float timeSec, float surfDist, bool isUnderwater,
    out float outRoughness
) {
    float wt = timeSec * 0.32;
    bool isHoriz = (abs(rawN.y) > 0.5);
    float ndotvGeo = max(dot(rawN, V), 0.0);
    float effDist = surfDist / max(ndotvGeo, 0.14);
    float waveAmp = isHoriz ? (isUnderwater ? 0.16 : 0.18) : 0.18;
    float flatWeight = isUnderwater
        ? mix(0.14, 0.42, smoothstep(10.0, 65.0, effDist))
        : mix(0.07, 0.22, smoothstep(20.0, 90.0, surfDist));

    if (!isHoriz) {
        // Vertical flowing waterfall face: calm downward-scrolling anisotropic ripples in face tangent space.
        vec3 tangentRaw = cross(vec3(0.0, 1.0, 0.0), rawN);
        float tLen = length(tangentRaw);
        vec3 tangent = (tLen > 1e-5) ? (tangentRaw / tLen) : vec3(1.0, 0.0, 0.0);
        float u = dot(worldPos.xz, tangent.xz);
        vec2 p1 = vec2(u * 1.15, worldPos.y * 0.55 + timeSec * 1.35);
        vec2 p2 = vec2(u * 2.10 + 3.7, worldPos.y * 1.05 + timeSec * 2.10);
        vec3 n1 = waterNoise2DGrad(p1);
        vec3 n2 = waterNoise2DGrad(p2);
        vec2 g = n1.yz * vec2(1.15, 0.55) * 0.65 + n2.yz * vec2(2.10, 1.05) * 0.35;
        vec3 Nw = normalize(rawN - (tangent * g.x + vec3(0.0, 1.0, 0.0) * g.y) * waveAmp);
        float varSubVert = smoothstep(14.0, 110.0, effDist) * 0.038 + (1.0 - clamp(ndotvGeo, 0.0, 1.0)) * 0.012;
        outRoughness = clamp(sqrt(0.036 * 0.036 + varSubVert), 0.036, 0.36);
        return normalize(Nw + rawN * (flatWeight / (ndotvGeo + 0.001)));
    }

    float hiFade = 1.0 - smoothstep(6.0, 22.0, effDist);
    float midFade = 1.0 - smoothstep(16.0, 46.0, effDist);

    // Horizontal water (top, floating bottom, or underwater underside):
    // 4 anisotropic sheared octaves (4 near <22m, 3 mid 22..46m, 2 far >46m) with rounded ridge
    // sharpening on the two swell octaves and preserved total weight (7.5 + 21.5 + 30 + 20 = 79).
    vec2 p1 = (worldPos.xz - worldPos.y) * 1.14;
    p1.x = -p1.x;
    p1 += vec2(-3.319 * wt, -9.591 * wt);
    mat2 P1 = mat2(-1.14, 0.0, 0.0, 1.14);

    vec2 p2 = p1 * 0.52 + vec2(2.6 * wt, 0.0);
    mat2 P2 = P1 * 0.52;

    vec2 p3 = p2 * 0.405 + vec2(1.0 * wt, 0.0);
    mat2 P3 = P2 * 0.405;

    vec2 p4 = p3 * 0.50 + vec2(1.0 * wt, 0.0);
    mat2 P4 = P3 * 0.50;

    // Slow swell wave-group envelope modulating primary & cross swells.
    float groupEnv = 0.72 + 0.28 * sin(dot(worldPos.xz, vec2(0.09, 0.06)) - timeSec * 0.55);
    vec2 gradLow = vec2(0.0);

    // Octave 4 (weight 20): cross swell (always active), shear +1.7, soft rounded crest
    {
        mat2 M = mat2(1.0, 1.7, 0.0, 0.8);
        vec3 n = waterNoise2DGrad(M * p4);
        vec2 sh = ridgeShapeGrad(n.x, 0.40);
        mat2 MP = M * P4;
        gradLow += (20.0 / 79.0) * groupEnv * sh.y * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 3 (weight 30): primary swell (always active), shear -1.7, soft rounded crest
    {
        mat2 M = mat2(1.0, -1.7, 0.0, 0.8);
        vec3 n = waterNoise2DGrad(M * p3);
        vec2 sh = ridgeShapeGrad(n.x, 0.40);
        mat2 MP = M * P3;
        gradLow += (30.0 / 79.0) * groupEnv * sh.y * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }

    // Domain-pull higher-frequency detail octaves along low-freq swell gradient so ripples cluster on crests.
    vec2 p1Pulled = p1 + gradLow * 0.28;
    vec2 p2Pulled = p2 + gradLow * (0.28 * 0.52);
    vec2 grad = gradLow;

    // Octave 2 (weight 21.5): mid anisotropic ripples (<46m), cross shear +1.45
    if (midFade > 0.01) {
        mat2 M = mat2(1.0, 1.45, 0.0, 0.85);
        vec3 n = waterNoise2DGrad(M * p2Pulled);
        mat2 MP = M * P2;
        grad += (21.5 * midFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }
    // Octave 1 (weight 7.5): near capillary ripples (<22m), shear -2.1
    if (hiFade > 0.01) {
        mat2 M = mat2(2.0, -2.1, 0.0, 1.4);
        vec3 n = waterNoise2DGrad(M * p1Pulled);
        mat2 MP = M * P1;
        grad += (7.5 * hiFade / 79.0) * vec2(dot(MP[0], n.yz), dot(MP[1], n.yz));
    }

    // Purely analytical LEAN/Toksvig sub-pixel slope variance mapped to GGX roughness (zero dFdx/dFdy).
    float varSub = (1.0 - hiFade) * 0.022
            + (1.0 - midFade) * 0.032
            + smoothstep(14.0, 110.0, effDist) * 0.038
            + (1.0 - clamp(ndotvGeo, 0.0, 1.0)) * 0.012;
    outRoughness = clamp(sqrt(0.036 * 0.036 + varSub), 0.036, 0.36);

    float signY = (rawN.y >= 0.0) ? 1.0 : -1.0;
    vec3 Nw = normalize(vec3(-signY * grad.x * waveAmp, signY, -signY * grad.y * waveAmp));
    // Grazing-angle horizon flattening (IterationT Water_FS.glsl:186): prevents inverted rays & aliasing.
    return normalize(Nw + rawN * (flatWeight / (ndotvGeo + 0.001)));
}

vec3 evalWaveNormalAnalytical(vec3 worldPos, vec3 rawN, vec3 V, float timeSec, float surfDist, bool isUnderwater) {
    float dummyRough;
    return evalWaveNormalAndRoughness(worldPos, rawN, V, timeSec, surfDist, isUnderwater, dummyRough);
}

#endif
