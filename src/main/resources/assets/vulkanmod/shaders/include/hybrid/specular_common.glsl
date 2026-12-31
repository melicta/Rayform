#ifndef HYBRID_SPECULAR_COMMON_GLSL
#define HYBRID_SPECULAR_COMMON_GLSL

const uint SPEC_MAT_SKY = 0u;
const uint SPEC_MAT_ENTITY = 8u;
const uint SPEC_MAT_ENTITY_METAL = 9u;
const uint SPEC_MAT_POLISHED = 11u;
const uint SPEC_MAT_PARTICLE = 14u;
const uint SPEC_MAT_METAL = 15u;

// Evaluates LabPBR 1.3 F0 & metallic from the G byte (0..255):
// - 0..229: dielectric F0 = G / 255 (G == 0 falls back to standard dielectric 0.04)
// - 230..237: LabPBR 1.3 canonical hardcoded metals (Fe, Au, Al, Cr, Cu, Pb, Pt, Ag)
// - 238..255: albedo-tinted metal (F0 = max(albedoLin, 0.04))
void evalLabPbrF0Metallic(uint labPbrG, vec3 albedoLin, out vec3 outF0, out float outMetallic) {
    if (labPbrG >= 230u) {
        outMetallic = 1.0;
        if (labPbrG == 230u) {
            outF0 = vec3(0.562, 0.565, 0.578); // Iron (Fe)
        } else if (labPbrG == 231u) {
            outF0 = vec3(1.000, 0.782, 0.344); // Gold (Au)
        } else if (labPbrG == 232u) {
            outF0 = vec3(0.913, 0.922, 0.924); // Aluminum (Al)
        } else if (labPbrG == 233u) {
            outF0 = vec3(0.550, 0.556, 0.554); // Chrome (Cr)
        } else if (labPbrG == 234u) {
            outF0 = vec3(0.955, 0.638, 0.538); // Copper (Cu)
        } else if (labPbrG == 235u) {
            outF0 = vec3(0.632, 0.626, 0.641); // Lead (Pb)
        } else if (labPbrG == 236u) {
            outF0 = vec3(0.673, 0.637, 0.585); // Platinum (Pt)
        } else if (labPbrG == 237u) {
            outF0 = vec3(0.972, 0.960, 0.915); // Silver (Ag)
        } else {
            outF0 = max(albedoLin, vec3(0.04)); // 238..255 custom / albedo metal
        }
        return;
    }
    outMetallic = 0.0;
    float f0s = (labPbrG == 0u) ? 0.04 : max(float(labPbrG) * (1.0 / 255.0), 0.02);
    outF0 = vec3(f0s);
}

// Fast predicate for dry pixels that require half-res specular tracing (shared by tile classify, trace, denoise, composite).
bool isDryPbrSpecular(uint matId, float dryRough, uint labPbrG) {
    if (matId == SPEC_MAT_SKY || matId == SPEC_MAT_PARTICLE) {
        return false;
    }
    return (matId == SPEC_MAT_METAL || matId == SPEC_MAT_POLISHED || matId == SPEC_MAT_ENTITY_METAL)
            || (labPbrG >= 230u)
            || (dryRough <= 0.35);
}

// Kaplanyan (2016) geometric specular anti-aliasing from screen-space normal derivatives (~6 ALU).
float applyGeometricSpecularAA(float roughness, vec3 N, vec3 Nx, vec3 Ny) {
    vec3 dNx = Nx - N;
    vec3 dNy = Ny - N;
    float variance = 0.15 * (dot(dNx, dNx) + dot(dNy, dNy));
    float r = clamp(roughness, 0.02, 1.0);
    return sqrt(clamp(r * r + min(2.0 * variance, 0.18), 0.004, 1.0));
}

float specularHash21(vec2 p) {
    vec2 q = fract((p + vec2(17.31, 41.17)) * vec2(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

float specularPeriodicNoise(vec2 p, float period) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * (3.0 - 2.0 * f);
    float invPeriod = 1.0 / period;
    vec2 i0 = i - period * floor(i * invPeriod);
    vec2 ip1 = i + 1.0;
    vec2 i1 = ip1 - period * floor(ip1 * invPeriod);
    float a = specularHash21(vec2(i0.x, i0.y));
    float b = specularHash21(vec2(i1.x, i0.y));
    float c = specularHash21(vec2(i0.x, i1.y));
    float d = specularHash21(vec2(i1.x, i1.y));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

vec3 wetNoise2DGrad(vec2 p, float period) {
    vec2 i = floor(p);
    vec2 f = p - i;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float invPeriod = 1.0 / period;
    vec2 i0 = i - period * floor(i * invPeriod);
    vec2 ip1 = i + 1.0;
    vec2 i1 = ip1 - period * floor(ip1 * invPeriod);
    float a = specularHash21(vec2(i0.x, i0.y));
    float b = specularHash21(vec2(i1.x, i0.y));
    float c = specularHash21(vec2(i0.x, i1.y));
    float d = specularHash21(vec2(i1.x, i1.y));
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    float val = a + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    vec2 grad = vec2(k1 + k3 * u.y, k2 + k3 * u.x) * du;
    return vec3(val, grad);
}

// Evaluates both the domain-warped 3-octave puddle basin value (.x in [0, 1]) and its exact
// analytical world-space gradient (.yz = d(basin)/d(worldXZ)) in a single 5-octave pass (20 hashes)
// via chain-ruled wetNoise2DGrad (replaces 3x finite-difference evalRainPuddleMask = 60 hashes/px).
vec3 evalRainPuddleMaskGrad(vec2 worldXZ) {
    if (any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return vec3(0.0);
    }
    vec2 wrapped = mod(worldXZ, 1024.0);
    const float sWarp = 64.0 / 1024.0;
    vec3 wx = wetNoise2DGrad(wrapped * sWarp + vec2(11.0, 3.0), 64.0);
    vec3 wz = wetNoise2DGrad(wrapped * sWarp + vec2(37.0, 29.0), 64.0);
    vec2 warp = vec2(wx.x, wz.x) - 0.5;
    vec2 p = wrapped + warp * 3.5;

    const float s1 = 96.0 / 1024.0;
    const float s2 = 224.0 / 1024.0;
    const float s3 = 480.0 / 1024.0;
    vec3 n1 = wetNoise2DGrad(p * s1, 96.0);
    vec3 n2 = wetNoise2DGrad(p * s2 + vec2(17.0, 41.0), 224.0);
    vec3 n3 = wetNoise2DGrad(p * s3 + vec2(61.0, 13.0), 480.0);

    float val = clamp(n1.x * 0.55 + n2.x * 0.30 + n3.x * 0.15, 0.0, 1.0);
    vec2 gradP = n1.yz * (0.55 * s1) + n2.yz * (0.30 * s2) + n3.yz * (0.15 * s3);
    vec2 gradW = gradP + (gradP.x * wx.yz + gradP.y * wz.yz) * (3.5 * sWarp);
    return vec3(val, gradW);
}

float evalRainPuddleMask(vec2 worldXZ) {
    return evalRainPuddleMaskGrad(worldXZ).x;
}

vec3 sampleRainPuddleMaskGradLut(sampler2D puddleLut, vec2 worldXZ) {
    if (any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return vec3(0.0);
    }
    vec3 s = textureLod(puddleLut, worldXZ * (1.0 / 32.0), 0.0).rgb;
    return vec3(s.r, (s.gb * 2.0 - 1.0) * 0.75);
}

struct WetSurfaceState {
    float dampFilm;
    float meniscus;
    float puddle;
    float puddleDepth;
    vec2 edgeGrad;
    float porosity;
};

WetSurfaceState evalWetSurfaceStateFromBasin(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec3 basinValGrad,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock,
    bool computeEdgeGrad
) {
    WetSurfaceState ws;
    ws.dampFilm = 0.0;
    ws.meniscus = 0.0;
    ws.puddle = 0.0;
    ws.puddleDepth = 0.0;
    ws.edgeGrad = vec2(0.0);
    ws.porosity = 0.0;

    if (dimMode != 0 || !(rainWetness > 0.02) || voxelRoofBlock > 0.5
            || any(isnan(albedoLin)) || any(isinf(albedoLin))) {
        return ws;
    }

    // Lagarde rain wetness on entities (matId 8u organic / 9u metal): strictly skyLight-gated (0% cave_leak).
    if (matId == SPEC_MAT_ENTITY || matId == SPEC_MAT_ENTITY_METAL) {
        if (skyLight > 0.55 && N.y > -0.15) {
            float wetMask = rainWetness
                    * smoothstep(0.55, 0.92, skyLight)
                    * smoothstep(-0.15, 0.45, N.y);
            ws.dampFilm = wetMask;
            // Porosity 0.72 yields mix(1.0, 0.74, wetMask) organic darkening; 0.0 keeps wet metal bright.
            ws.porosity = (matId == SPEC_MAT_ENTITY_METAL) ? 0.0 : 0.72;
        }
        return ws;
    }

    if (!(matId == 1u || matId == SPEC_MAT_POLISHED || matId == SPEC_MAT_METAL)
            || !(skyLight > 0.58) || !(N.y > 0.35)) {
        return ws;
    }

    float albLuma = dot(albedoLin, vec3(0.2126, 0.7152, 0.0722));
    float microCrevice = (clamp(albLuma, 0.0, 0.85) - 0.30) * 0.040;

    if (matId == SPEC_MAT_METAL) {
        ws.porosity = 0.06;
    } else if (matId == SPEC_MAT_POLISHED) {
        ws.porosity = 0.25;
    } else {
        ws.porosity = 0.85;
    }

    float basin = basinValGrad.x;
    float localWater = basin - microCrevice + clamp(voxelPoolBias, 0.0, 0.09);

    ws.dampFilm = rainWetness
            * smoothstep(0.58, 0.88, skyLight)
            * smoothstep(0.35, 0.90, N.y)
            * smoothstep(0.20, 0.52, localWater);

    if ((matId == 1u || matId == SPEC_MAT_POLISHED) && N.y > 0.92 && skyLight > 0.72) {
        float thresh = 0.52;
        float puddleEnv = rainWetness
                * smoothstep(0.76, 0.95, skyLight)
                * smoothstep(0.92, 0.98, N.y);
        ws.puddle = smoothstep(thresh, thresh + 0.045, localWater) * puddleEnv;
        ws.puddleDepth = smoothstep(thresh, thresh + 0.22, localWater) * ws.puddle;
        float dShore = (localWater - (thresh - 0.010)) / 0.026;
        ws.meniscus = exp(-dShore * dShore) * puddleEnv;
        if (computeEdgeGrad && ws.meniscus > 0.06) {
            vec2 g = basinValGrad.yz * 0.14;
            float gl = length(g);
            ws.edgeGrad = (gl > 1e-4) ? (g / max(gl, 0.02)) : vec2(0.0);
        }
    }

    return ws;
}

WetSurfaceState evalWetSurfaceStateFromBasin(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec3 basinValGrad,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock,
    bool computeEdgeGrad,
    float gbufPorSss
) {
    WetSurfaceState ws = evalWetSurfaceStateFromBasin(
        matId, albedoLin, N, skyLight, rainWetness, basinValGrad, dimMode,
        voxelPoolBias, voxelRoofBlock, computeEdgeGrad);
    if (gbufPorSss > 1e-4) {
        if (gbufPorSss <= (64.5 / 255.0)) {
            ws.porosity = clamp(gbufPorSss * (255.0 / 64.0), 0.0, 1.0);
        } else {
            ws.porosity = 0.0;
        }
    }
    return ws;
}

WetSurfaceState evalWetSurfaceState(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock,
    bool computeEdgeGrad
) {
    vec3 basinValGrad = vec3(0.0);
    if (dimMode == 0 && (rainWetness > 0.02) && !(voxelRoofBlock > 0.5)
            && !any(isnan(albedoLin)) && !any(isinf(albedoLin))
            && (matId == 1u || matId == SPEC_MAT_POLISHED || matId == SPEC_MAT_METAL)
            && (skyLight > 0.58) && (N.y > 0.35)) {
        basinValGrad = computeEdgeGrad
                ? evalRainPuddleMaskGrad(worldXZ)
                : vec3(evalRainPuddleMask(worldXZ), 0.0, 0.0);
    }
    return evalWetSurfaceStateFromBasin(
        matId, albedoLin, N, skyLight, rainWetness, basinValGrad, dimMode,
        voxelPoolBias, voxelRoofBlock, computeEdgeGrad);
}

WetSurfaceState evalWetSurfaceState(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock,
    bool computeEdgeGrad,
    float gbufPorSss
) {
    WetSurfaceState ws = evalWetSurfaceState(
        matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode,
        voxelPoolBias, voxelRoofBlock, computeEdgeGrad);
    if (gbufPorSss > 1e-4) {
        if (gbufPorSss <= (64.5 / 255.0)) {
            ws.porosity = clamp(gbufPorSss * (255.0 / 64.0), 0.0, 1.0);
        } else {
            ws.porosity = 0.0;
        }
    }
    return ws;
}

WetSurfaceState evalWetSurfaceState(
    uint matId,
    vec3 albedoLin,
    vec3 N,
    float skyLight,
    float rainWetness,
    vec2 worldXZ,
    int dimMode,
    float voxelPoolBias,
    float voxelRoofBlock
) {
    return evalWetSurfaceState(
        matId, albedoLin, N, skyLight, rainWetness, worldXZ, dimMode,
        voxelPoolBias, voxelRoofBlock, true);
}

void evalVoxelPuddleCues(
    usampler3D voxelOcc,
    vec3 camRelPos,
    vec3 voxelCamOffset,
    ivec3 voxelOriginMod,
    vec3 N,
    bool evalCurbNeighbors,
    out float outPoolBias,
    out float outRoofBlock
) {
    outPoolBias = 0.0;
    outRoofBlock = 0.0;
    if (!(N.y > 0.92)) {
        return;
    }
    vec3 win = camRelPos + voxelCamOffset + N * 0.25;
    if (any(isnan(win)) || any(isinf(win))
            || any(lessThan(win, vec3(1.0))) || any(greaterThanEqual(win, vec3(127.0)))) {
        return;
    }
    ivec3 baseAir = ivec3(floor(win));
    uint occCenter = texelFetch(voxelOcc, (baseAir + voxelOriginMod) & 127, 0).r;
    uint vtypeC = occCenter >> 28u;
    if (vtypeC == 1u || vtypeC == 2u) {
        outRoofBlock = 1.0;
        return;
    }
    if (!evalCurbNeighbors) {
        return;
    }

    vec2 fracXZ = fract(win.xz);
    float curbWeight = 0.0;
    const ivec3 offs[4] = ivec3[4](
        ivec3(-1, 0, 0),
        ivec3(1, 0, 0),
        ivec3(0, 0, -1),
        ivec3(0, 0, 1)
    );
    float weights[4] = float[4](
        1.0 - smoothstep(0.0, 0.50, fracXZ.x),
        smoothstep(0.50, 1.0, fracXZ.x),
        1.0 - smoothstep(0.0, 0.50, fracXZ.y),
        smoothstep(0.50, 1.0, fracXZ.y)
    );
    for (int i = 0; i < 4; ++i) {
        uint occ = texelFetch(voxelOcc, (baseAir + offs[i] + voxelOriginMod) & 127, 0).r;
        uint vtype = occ >> 28u;
        if (vtype == 1u || vtype == 2u || vtype == 5u || vtype == 6u) {
            curbWeight += weights[i];
        }
    }
    outPoolBias = min(curbWeight * 0.035, 0.065);
}

void evalVoxelPuddleCues(
    usampler3D voxelOcc,
    vec3 camRelPos,
    vec3 voxelCamOffset,
    ivec3 voxelOriginMod,
    vec3 N,
    out float outPoolBias,
    out float outRoofBlock
) {
    evalVoxelPuddleCues(voxelOcc, camRelPos, voxelCamOffset, voxelOriginMod, N, true, outPoolBias, outRoofBlock);
}

vec3 evalWetMicroBumpNormal(
    vec2 worldXZ,
    vec3 albedoLin,
    vec3 N,
    float dampFilm,
    float puddle,
    float worldDist
) {
    float distFade = 1.0 - smoothstep(10.0, 22.0, worldDist);
    if (dampFilm <= 0.05 || puddle >= 0.85 || distFade <= 0.001
            || any(isnan(worldXZ)) || any(isinf(worldXZ))) {
        return N;
    }
    vec2 w = mod(worldXZ, 1024.0);
    vec2 g = wetNoise2DGrad(w * 4.0, 4096.0).yz * 0.25;
    float strength = 0.042 * dampFilm * (1.0 - puddle) * distFade;
    vec3 p = N + vec3(-g.x, 0.0, -g.y) * strength;
    float pLen = length(p);
    return (pLen > 1e-5 && !isnan(pLen) && !isinf(pLen)) ? (p / pLen) : N;
}

vec2 evalRainRippleLayerGrad(vec2 wrappedXZ, float scale, float period, float timeSec, float rate, vec2 seedOffset) {
    vec2 p = wrappedXZ * scale + seedOffset;
    vec2 f = floor(p);
    float invPeriod = 1.0 / period;
    vec2 cell = f - period * floor(f * invPeriod);
    vec2 local = p - f;

    float seed = specularHash21(cell);
    float jitterX = specularHash21(cell + vec2(17.1, 31.7));
    float jitterZ = specularHash21(cell + vec2(59.3, 13.9));
    // Cell center strictly in [0.30, 0.70] so rings with max radius <= 0.28 NEVER clip cell borders.
    vec2 center = vec2(0.30 + 0.40 * jitterX, 0.30 + 0.40 * jitterZ);

    vec2 d = local - center;
    float dist = length(d);
    if (dist >= 0.28) {
        return vec2(0.0);
    }

    float phase = fract(timeSec * rate + seed);
    float r = phase * 0.22;
    float dr = dist - r;
    float env = exp(-dr * dr * 220.0);
    // Normalized C1 Gaussian-enveloped wave derivative (14.8324 = sqrt(220.0), peak ~+-0.86, zero cusp).
    float dWave = -2.0 * dr * 14.8324 * env * cos(dr * 36.0);
    float lifeEnv = (1.0 - phase) * smoothstep(0.0, 0.10, phase);
    float cellWindow = 1.0 - smoothstep(0.20, 0.28, dist);
    vec2 dir = (dist > 1e-4) ? (d / dist) : vec2(0.0);
    return dir * (dWave * lifeEnv * cellWindow * smoothstep(0.0, 0.012, dist));
}

vec2 evalRainDropGrad(vec2 wrappedXZ, float timeSec, float rainWetness, float puddle, float worldDist) {
    float dropFade = 1.0 - smoothstep(14.0, 36.0, worldDist);
    if (rainWetness <= 0.001 || dropFade <= 0.001) {
        return vec2(0.0);
    }
    vec2 rawDrop = evalRainRippleLayerGrad(wrappedXZ, 1.0, 1024.0, timeSec, 0.78, vec2(0.0))
                 + evalRainRippleLayerGrad(wrappedXZ, 1.75, 1792.0, timeSec, 0.92, vec2(37.5, 19.5));
    float dLen = length(rawDrop);
    if (isnan(dLen) || isinf(dLen)) {
        return vec2(0.0);
    }
    if (dLen > 2.0) {
        rawDrop *= (2.0 / dLen);
    }
    return rawDrop * (0.16 * rainWetness * smoothstep(0.02, 0.30, puddle) * dropFade);
}

vec2 evalRainWindGrad(vec2 wrappedXZ, float timeSec, float puddle) {
    vec2 wind = vec2(0.8, 0.6) * (timeSec * 0.55);
    vec2 wp1 = wrappedXZ * 0.5 + wind * 0.5;
    vec2 g1 = wetNoise2DGrad(wp1, 512.0).yz;
    vec2 wp2 = wrappedXZ * 1.0 + wind * 1.15 + vec2(23.0, 47.0);
    vec2 g2 = wetNoise2DGrad(wp2, 1024.0).yz;
    return (g1 * (0.18 * 0.6) + g2 * (0.16 * 0.4)) * (0.065 * smoothstep(0.04, 0.38, puddle));
}

vec2 evalRainRippleGrad(
    vec2 worldXZ,
    float timeSec,
    float rainWetness,
    float puddle,
    float worldDist
) {
    if (puddle <= 0.02
            || any(isnan(worldXZ)) || any(isinf(worldXZ))
            || isnan(timeSec) || isinf(timeSec)
            || isnan(worldDist) || isinf(worldDist)) {
        return vec2(0.0);
    }

    vec2 wrapped = mod(worldXZ, 1024.0);
    vec2 dropGrad = evalRainDropGrad(wrapped, timeSec, rainWetness, puddle, worldDist);
    vec2 windGrad = evalRainWindGrad(wrapped, timeSec, puddle);

    vec2 totalGrad = dropGrad + windGrad;
    float gLen = length(totalGrad);
    if (isnan(gLen) || isinf(gLen)) {
        return vec2(0.0);
    }
    if (gLen > 0.5) {
        totalGrad *= (0.5 / gLen);
    }
    return totalGrad;
}

vec3 evalRainRippleNormal(
    vec2 worldXZ,
    float timeSec,
    float rainWetness,
    float puddle,
    float puddleDepth,
    float worldDist
) {
    vec2 totalGrad = evalRainRippleGrad(worldXZ, timeSec, rainWetness, puddle, worldDist);
    return normalize(vec3(-totalGrad.x, 1.0, -totalGrad.y));
}

vec3 evalRainRippleNormal(vec2 worldXZ, float timeSec, float rainWetness, float puddle, float worldDist) {
    return evalRainRippleNormal(worldXZ, timeSec, rainWetness, puddle, puddle, worldDist);
}

// P5.2B: Smoothly fade rain-puddle mirror RT/SSR specular activation out over 18..26m
// (matching composite ripple fade) so distant rain puddles do not activate RT specular tiles.
const float SPEC_PUDDLE_FADE_START = 18.0;
const float SPEC_PUDDLE_FADE_END   = 26.0;

float evalRainPuddleSpecDistFade(float camDist) {
    return 1.0 - smoothstep(SPEC_PUDDLE_FADE_START, SPEC_PUDDLE_FADE_END, camDist);
}

bool evalSpecularMaterialPbrWet(
    uint matId,
    vec3 albedoLin,
    float dryRough,
    uint labPbrG,
    WetSurfaceState ws,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    if (matId == SPEC_MAT_SKY || matId == SPEC_MAT_PARTICLE) {
        outRoughness = 0.0;
        outF0 = vec3(0.0);
        outMetallic = 0.0;
        outSpecWeight = 0.0;
        return false;
    }

    vec3 baseF0;
    float baseMetallic;
    evalLabPbrF0Metallic(labPbrG, albedoLin, baseF0, baseMetallic);
    float safeDryRough = clamp(dryRough, 0.03, 0.98);

    if (matId == SPEC_MAT_ENTITY_METAL) {
        outMetallic = 0.78;
        outRoughness = mix(safeDryRough, min(safeDryRough, 0.10), ws.dampFilm);
        outF0 = (labPbrG >= 230u && labPbrG <= 237u)
                ? baseF0
                : mix(vec3(0.04), max(albedoLin, vec3(0.12)), outMetallic);
        outSpecWeight = 1.0;
        return true;
    }
    if (matId == SPEC_MAT_ENTITY) {
        if (ws.dampFilm > 0.08) {
            outMetallic = 0.0;
            outRoughness = mix(safeDryRough, 0.14, ws.dampFilm);
            outF0 = vec3(0.035);
            outSpecWeight = smoothstep(0.08, 0.45, ws.dampFilm) * 0.85;
            return true;
        }
        outRoughness = 0.0;
        outF0 = vec3(0.0);
        outMetallic = 0.0;
        outSpecWeight = 0.0;
        return false;
    }
    if (baseMetallic > 0.5 || matId == SPEC_MAT_METAL) {
        if (labPbrG >= 230u && labPbrG <= 237u) {
            outMetallic = 0.95;
            outF0 = baseF0;
        } else {
            outMetallic = 0.85;
            outF0 = mix(vec3(0.05), max(albedoLin, vec3(0.18)), outMetallic);
        }
        outRoughness = mix(safeDryRough, min(safeDryRough, 0.08), ws.dampFilm);
        outSpecWeight = 1.0;
        return true;
    }
    if ((matId == SPEC_MAT_POLISHED || safeDryRough <= 0.35) && ws.puddle > 0.02) {
        outMetallic = 0.0;
        outRoughness = mix(min(safeDryRough, 0.35), 0.028, ws.puddle);
        outF0 = mix(baseF0, vec3(0.022), ws.puddle);
        outSpecWeight = mix(0.92, 0.98, ws.puddle);
        return true;
    }
    if (matId == 1u && ws.puddle > 0.02) {
        outMetallic = 0.0;
        outRoughness = mix(0.075, 0.022, ws.puddle);
        outF0 = vec3(0.020);
        outSpecWeight = smoothstep(0.02, 0.28, ws.puddle) * 0.98;
        return true;
    }
    if (matId == SPEC_MAT_POLISHED || safeDryRough <= 0.35) {
        outMetallic = 0.0;
        outRoughness = clamp(safeDryRough, 0.03, 0.35);
        outF0 = baseF0;
        outSpecWeight = (matId == SPEC_MAT_POLISHED) ? 0.92 : ((1.0 - smoothstep(0.22, 0.38, safeDryRough)) * 0.92);
        return true;
    }
    outRoughness = 0.0;
    outF0 = vec3(0.0);
    outMetallic = 0.0;
    outSpecWeight = 0.0;
    return false;
}

bool evalSpecularMaterialPbrWetDist(
    uint matId,
    vec3 albedoLin,
    float dryRough,
    uint labPbrG,
    WetSurfaceState ws,
    float camDist,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    ws.puddle *= evalRainPuddleSpecDistFade(camDist);
    return evalSpecularMaterialPbrWet(
            matId, albedoLin, dryRough, labPbrG, ws,
            outRoughness, outF0, outMetallic, outSpecWeight);
}

bool evalSpecularMaterialWet(
    uint matId,
    vec3 albedoLin,
    WetSurfaceState ws,
    out float outRoughness,
    out vec3 outF0,
    out float outMetallic,
    out float outSpecWeight
) {
    float defaultRough = (matId == SPEC_MAT_METAL) ? 0.14
            : ((matId == SPEC_MAT_POLISHED) ? 0.22
            : ((matId == SPEC_MAT_ENTITY_METAL) ? 0.26 : 0.78));
    uint defaultG = (matId == SPEC_MAT_METAL || matId == SPEC_MAT_ENTITY_METAL) ? 255u
            : ((matId == SPEC_MAT_POLISHED) ? 13u : 10u);
    return evalSpecularMaterialPbrWet(matId, albedoLin, defaultRough, defaultG, ws, outRoughness, outF0, outMetallic, outSpecWeight);
}

// Karis (2014) / Lazarov (2013) analytical split-sum GGX directional albedo (scale, bias).
vec2 evalGgxEnvBrdfApprox(float roughness, float NdotV) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
    vec4 r = clamp(roughness, 0.02, 1.0) * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * clamp(NdotV, 0.0, 1.0))) * r.x + r.y;
    vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
    return clamp(ab, vec2(0.0), vec2(1.0));
}

// Kulla & Conty (2017) analytical hemispherical average GGX albedo E_avg(r) matching Karis/Lazarov.
float evalGgxEnergyAvg(float roughness) {
    return clamp(1.0 - 0.55 * clamp(roughness, 0.02, 1.0), 0.15, 0.999);
}

// Kulla & Conty (2017) symmetric multi-scattering GGX BRDF lobe f_ms(V, L).
// Strictly satisfies Helmholtz reciprocity f_ms(V, L) == f_ms(L, V) and energy conservation.
vec3 evalSymmetricMsComp(vec3 F0, float NdotV, float NdotL, float r) {
    vec2 dfgV = evalGgxEnvBrdfApprox(r, NdotV);
    vec2 dfgL = evalGgxEnvBrdfApprox(r, NdotL);
    float eV = clamp(dfgV.x + dfgV.y, 0.05, 1.0);
    float eL = clamp(dfgL.x + dfgL.y, 0.05, 1.0);
    float eAvg = evalGgxEnergyAvg(r);
    float oneMinusEAvg = max(1.0 - eAvg, 1e-4);
    float fMsGeom = ((1.0 - eV) * (1.0 - eL)) / (3.14159265 * oneMinusEAvg);
    vec3 fAvg = F0 * (20.0 / 21.0) + vec3(1.0 / 21.0);
    vec3 fMsColor = (fAvg * fAvg * eAvg) / max(vec3(1.0) - fAvg * oneMinusEAvg, vec3(1e-4));
    return fMsColor * fMsGeom;
}

// Kulla-Conty directional multi-scattering energy compensation multiplier for IBL / VNDF reflections.
vec3 evalGgxMultiScatterComp(vec3 F0, float roughness, float NdotV) {
    vec2 dfg = evalGgxEnvBrdfApprox(roughness, NdotV);
    float ess = clamp(dfg.x + dfg.y, 0.15, 1.0);
    vec3 fAvg = F0 * (20.0 / 21.0) + vec3(1.0 / 21.0);
    return vec3(1.0) + fAvg * ((1.0 / ess) - 1.0);
}

// Computes exact Fresnel * Kulla-Conty multi-scattering multiplier for a VNDF-weighted (G2/G1)
// reflection sample, and outputs the total directional specular reflectance for energy-conserving kD.
vec3 evalGgxVndfCompositeWeight(float NdotV, vec3 F0, float roughness, out vec3 outTotalRefl) {
    vec2 dfg = evalGgxEnvBrdfApprox(roughness, NdotV);
    float ess = clamp(dfg.x + dfg.y, 0.15, 1.0);
    vec3 fSingle = F0 * dfg.x + vec3(dfg.y);
    vec3 fAvg = F0 * (20.0 / 21.0) + vec3(1.0 / 21.0);
    vec3 msComp = vec3(1.0) + fAvg * ((1.0 / ess) - 1.0);
    outTotalRefl = clamp(fSingle * msComp, vec3(0.0), vec3(1.0));
    return (fSingle / ess) * msComp;
}

vec3 evalFresnelSchlick(float cosTheta, vec3 F0) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (vec3(1.0) - F0) * (c2 * c2 * c);
}

vec3 evalFresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float c = clamp(1.0 - cosTheta, 0.0, 1.0);
    float c2 = c * c;
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * (c2 * c2 * c);
}

// Fresnel-less height-correlated Smith GGX (D * vis * NdotL) for reflection buffers whose Fresnel
// multiplier is applied once at composite time (eliminates 1/compFWeight amplification blow-ups).
float evalGgxDirectNdfVis(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    vec3 hRaw = V + L;
    float hLen2 = dot(hRaw, hRaw);
    if (hLen2 <= 1e-8 || isnan(hLen2) || isinf(hLen2)) {
        return 0.0;
    }
    vec3 H = hRaw * inversesqrt(hLen2);
    float NdotH = max(dot(N, H), 0.0);

    float r = clamp(roughness, 0.03, 1.0);
    float a = r * r;
    float a2 = a * a;
    float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dDenom * dDenom, 1e-6);

    float lambdaV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float lambdaL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    float vis = 0.5 / max(lambdaV + lambdaL, 1e-5);
    return sanitizeFloatMax(D * vis * NdotL, 24.0);
}

// Unified height-correlated Smith GGX direct specular BRDF * NdotL with symmetric Kulla-Conty
// multi-scattering compensation (strictly satisfies Helmholtz reciprocity).
// Multiply the returned value by perpendicular incident irradiance E (where E = PI * (E/PI)).
vec3 evalGgxDirectSpecular(vec3 N, vec3 V, vec3 L, float roughness, vec3 F0) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    vec3 hRaw = V + L;
    float hLen2 = dot(hRaw, hRaw);
    if (hLen2 <= 1e-8 || isnan(hLen2) || isinf(hLen2)) {
        return vec3(0.0);
    }
    vec3 H = hRaw * inversesqrt(hLen2);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float r = clamp(roughness, 0.03, 1.0);
    float a = r * r;
    float a2 = a * a;
    float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dDenom * dDenom, 1e-6);

    // Height-correlated Smith GGX visibility: G2(V, L) / (4 * NdotV * NdotL)
    float lambdaV = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float lambdaL = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    float vis = 0.5 / max(lambdaV + lambdaL, 1e-5);

    vec3 F = evalFresnelSchlick(VdotH, F0);
    vec3 fSingle = F * (D * vis);
    vec3 fMulti = (max(F0.r, max(F0.g, F0.b)) > 0.12) ? evalSymmetricMsComp(F0, NdotV, NdotL, r) : vec3(0.0);
    vec3 res = (fSingle + fMulti) * NdotL;
    return sanitizeRgb(res, 24.0);
}

float evalWetGgxSunGlint(vec3 N, vec3 V, vec3 L, float roughness) {
    return evalGgxDirectSpecular(N, V, L, roughness, vec3(0.02037)).r;
}

void buildSpecularOnb(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

// Exact solid-angle PDF of Eto & Tokuyoshi (2023) Bounded VNDF for direction L (for MIS).
float evalGgxBoundedVndfPdf(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotL = dot(N, L);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 1e-4) {
        return 0.0;
    }
    vec3 hRaw = V + L;
    float hLen2 = dot(hRaw, hRaw);
    if (hLen2 <= 1e-8) {
        return 0.0;
    }
    vec3 H = hRaw * inversesqrt(hLen2);
    float NdotH = max(dot(N, H), 0.0);

    float r = clamp(roughness, 0.02, 1.0);
    float alpha = max(r * r, 4e-4);
    float a2 = alpha * alpha;
    float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dDenom * dDenom, 1e-6);

    float sinV = sqrt(max(1.0 - NdotV * NdotV, 0.0));
    float s = 1.0 + sinV;
    float s2 = s * s;
    float k = (1.0 - a2) * s2 / max(s2 + a2 * NdotV * NdotV, 1e-6);
    float vLen = sqrt(a2 * (1.0 - NdotV * NdotV) + NdotV * NdotV);
    return D / max(2.0 * (k * NdotV + vLen), 1e-6);
}

// Eto & Tokuyoshi (2023) Bounded VNDF importance sampling for Smith-GGX reflections.
// Returns reflected ray R, unbiased importance weight w = (G2(V,R)/G1(V)) * (1+k*Vh.z)/(1+Vh.z),
// and exact solid-angle PDF p_bounded(R) for two-sided MIS.
vec3 sampleGgxVndf(vec3 N, vec3 V, float roughness, vec2 xi, out float outWeight, out float outPdf) {
    float r = clamp(roughness, 0.02, 1.0);
    float alpha = max(r * r, 4e-4);
    float a2 = alpha * alpha;

    vec3 t, b;
    buildSpecularOnb(N, t, b);
    float NdotV = max(dot(N, V), 1e-4);
    vec3 Ve = vec3(dot(V, t), dot(V, b), NdotV);
    vec3 vRaw = vec3(alpha * Ve.x, alpha * Ve.y, Ve.z);
    float vLen = max(length(vRaw), 1e-5);
    vec3 Vh = vRaw / vLen;

    // Eto & Tokuyoshi (2023) Eq. (5) isotropic spherical-cap bound k in [0, 1].
    float s = 1.0 + length(Ve.xy);
    float s2 = s * s;
    float k = (1.0 - a2) * s2 / max(s2 + a2 * NdotV * NdotV, 1e-6);
    float zMin = -k * Vh.z;

    float phi = 6.2831853 * xi.x;
    float z = fma(1.0 - clamp(xi.y, 0.0, 0.99999), 1.0 - zMin, zMin);
    float sinTheta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    vec3 c = vec3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    vec3 hStd = c + Vh;

    vec3 hLocal = normalize(vec3(alpha * hStd.x, alpha * hStd.y, max(hStd.z, 1e-5)));
    vec3 H = t * hLocal.x + b * hLocal.y + N * hLocal.z;
    float hLen = length(H);
    H = (hLen > 1e-5) ? (H / hLen) : N;

    vec3 R = reflect(-V, H);
    float rLen = length(R);
    R = (rLen > 1e-5) ? (R / rLen) : reflect(-V, N);

    float NdotR = dot(N, R);
    if (NdotR <= 1e-4) {
        outWeight = 0.0;
        outPdf = 0.0;
        return R;
    }

    float rLenEllip = sqrt(a2 * max(1.0 - NdotR * NdotR, 0.0) + NdotR * NdotR);
    float lambdaV = 0.5 * (vLen / NdotV - 1.0);
    float lambdaR = 0.5 * (rLenEllip / NdotR - 1.0);
    float capRatio = (1.0 + k * Vh.z) / max(1.0 + Vh.z, 1e-5);
    outWeight = clamp(capRatio * (1.0 + lambdaV) / max(1.0 + lambdaV + lambdaR, 1e-5), 0.0, 1.0);

    float NdotH = max(dot(N, H), 0.0);
    float dDenom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dDenom * dDenom, 1e-6);
    outPdf = D / max(2.0 * (k * NdotV + vLen), 1e-6);
    return R;
}

vec3 sampleGgxVndf(vec3 N, vec3 V, float roughness, vec2 xi, out float outWeight) {
    float pdf;
    return sampleGgxVndf(N, V, roughness, xi, outWeight, pdf);
}

vec3 sampleGgxReflection(vec3 N, vec3 V, float roughness, vec2 xi) {
    float w;
    float pdf;
    return sampleGgxVndf(N, V, roughness, xi, w, pdf);
}

#endif
