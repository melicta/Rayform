#ifndef HYBRID_SHARC_COMMON_GLSL
#define HYBRID_SHARC_COMMON_GLSL

// NOTE: Shaders compiled with HYBRID_SHARC_INT64_ATOMICS=1 MUST enable
// `#extension GL_ARB_gpu_shader_int64 : require` and
// `#extension GL_EXT_shader_atomic_int64 : require` at the top of the shader
// before any non-preprocessor tokens.

const uint SHARC_CAPACITY = 524288u; // 1 << 19
const uint SHARC_MASK = 524287u;
const uint SHARC_BUCKET_MASK = SHARC_MASK & ~3u; // 4-way set-associative 32-byte L2 sector buckets
const uint SHARC_PROBE_LEN = 4u;
const float SHARC_FIXED_SCALE = 1024.0;

const uint SHARC_FRAME_MASK = 0xFFFFFFu;
const uint SHARC_MAX_AGE_FRAMES = 120u;

struct SharcResolvedEntry {
    vec3 rad;
    uint meta; // (frameId & 0xFFFFFFu) | (min(conf8, 255u) << 24u)
};

// Self-contained avalanche hash so sharc_common.glsl has no hidden include-order dependency.
uint sharcHashU(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Dominant-axis 6-face quantization (+X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5).
// Strictly separates opposite faces of 1-block cave walls.
uint encodeFace6(vec3 n) {
    vec3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) {
        return (n.x >= 0.0) ? 0u : 1u;
    } else if (a.y >= a.z) {
        return (n.y >= 0.0) ? 2u : 3u;
    } else {
        return (n.z >= 0.0) ? 4u : 5u;
    }
}

uint sharcSelectLod(float camDist) {
    return (camDist < 24.0) ? 0u : ((camDist < 64.0) ? 1u : ((camDist < 128.0) ? 2u : 3u));
}

float sharcCellSize(uint lod) {
    return 0.5 * float(1u << lod);
}

void sharcBuildTangentBasis(vec3 n, out vec3 t, out vec3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

uint sharcPackMeta(uint frameId, uint conf8) {
    return (frameId & SHARC_FRAME_MASK) | (min(conf8, 255u) << 24u);
}

uint sharcUnpackFrameId(uint meta) {
    return meta & SHARC_FRAME_MASK;
}

uint sharcUnpackConf8(uint meta) {
    return (meta >> 24u) & 0xFFu;
}

bool sharcIsExpired(uint lastFrameId, uint currFrameId) {
    return ((currFrameId - lastFrameId) & SHARC_FRAME_MASK) > SHARC_MAX_AGE_FRAMES;
}

// Distance-adaptive world-locked 6-face hash key from exact integer world block + [0,1) frac.
// Invariant to 64-block TLAS anchor shifts with zero FP32 drift at large world coordinates.
// Key low word is always non-zero (| 1u) so 0 marks empty slots.
uvec2 sharcComputeWorldKey(ivec3 worldBlock, vec3 localFrac, vec3 N, uint lod) {
    ivec3 cell;
    if (lod == 0u) {
        cell = (worldBlock << 1) + ivec3(greaterThanEqual(localFrac, vec3(0.5)));
    } else if (lod == 1u) {
        cell = worldBlock;
    } else if (lod == 2u) {
        cell = worldBlock >> 1;
    } else {
        cell = worldBlock >> 2;
    }
    uint face = encodeFace6(N);

    uint cx = uint(cell.x);
    uint cy = uint(cell.y);
    uint cz = uint(cell.z);
    uint h1 = sharcHashU(
            cx * 0x8da6b343u ^ cy * 0xd8163841u ^ cz * 0xcb1ab31fu
            ^ (lod * 0x9e3779b9u) ^ (face * 0x85ebca6bu));
    uint h2 = sharcHashU(
            cx * 0x27d4eb2du ^ cy * 0x165667b1u ^ cz * 0xd3a2646cu
            ^ (lod * 0xc2b2ae35u) ^ (face * 0x2545f491u) ^ h1);
    return uvec2(h1 | 1u, h2 | 1u);
}

// Normal-biased world-locked key at explicit LOD: offsetting posTlas along surface normal
// by max(0.02, 0.02 * cellSize) into the air-side of exact integer Minecraft block faces
// (e.g. 64.000000) eliminates the 50/50 FP32 floor()-split miss bug across writes and queries.
uvec2 sharcComputeWorldKeyAtLod(ivec3 tlasAnchorBlock, vec3 posTlas, vec3 normal, uint lod) {
    float cellSize = sharcCellSize(lod);
    float nLen2 = dot(normal, normal);
    vec3 safeN = (nLen2 > 1e-8) ? (normal * inversesqrt(nLen2)) : vec3(0.0, 1.0, 0.0);
    vec3 biasedPos = posTlas + safeN * max(0.02, 0.02 * cellSize);
    ivec3 relBlock = ivec3(floor(biasedPos));
    vec3 localFrac = biasedPos - vec3(relBlock);
    return sharcComputeWorldKey(tlasAnchorBlock + relBlock, localFrac, safeN, lod);
}

uvec2 sharcComputeWorldKeyFromTlas(ivec3 tlasAnchorBlock, vec3 posTlas, vec3 normal, float camDist) {
    return sharcComputeWorldKeyAtLod(tlasAnchorBlock, posTlas, normal, sharcSelectLod(camDist));
}

#ifdef SHARC_KEYS_BINDING
#if defined(HYBRID_SHARC_INT64_ATOMICS) && HYBRID_SHARC_INT64_ATOMICS
#ifdef SHARC_ACCUM_BINDING
layout (binding = SHARC_KEYS_BINDING, std430) coherent buffer SharcKeysBuf {
    uint64_t sharcKeys[];
};
#else
layout (binding = SHARC_KEYS_BINDING, std430) readonly buffer SharcKeysBuf {
    uint64_t sharcKeys[];
};
#endif
#else
#ifdef SHARC_ACCUM_BINDING
layout (binding = SHARC_KEYS_BINDING, std430) coherent buffer SharcKeysBuf {
    uvec2 sharcKeys[];
};
#else
layout (binding = SHARC_KEYS_BINDING, std430) readonly buffer SharcKeysBuf {
    uvec2 sharcKeys[];
};
#endif
#endif
#endif

#ifdef SHARC_ACCUM_BINDING
layout (binding = SHARC_ACCUM_BINDING, std430) coherent buffer SharcAccumBuf {
    uvec4 sharcAccum[];
};
#endif

#ifdef SHARC_RESOLVED_BINDING
#ifdef SHARC_RESOLVE_WRITE
layout (binding = SHARC_RESOLVED_BINDING, std430) buffer SharcResolvedBuf {
    SharcResolvedEntry sharcResolved[];
};
#else
layout (binding = SHARC_RESOLVED_BINDING, std430) readonly buffer SharcResolvedBuf {
    SharcResolvedEntry sharcResolved[];
};
#endif
#endif

#if defined(SHARC_KEYS_BINDING) && defined(SHARC_RESOLVED_BINDING)
bool sharcLookupKey(uvec2 key2, uint currFrameId, out vec3 outRad, out float outConf) {
    outRad = vec3(0.0);
    outConf = 0.0;
    uint baseSlot = key2.x & SHARC_BUCKET_MASK;
#if defined(HYBRID_SHARC_INT64_ATOMICS) && HYBRID_SHARC_INT64_ATOMICS
    uint64_t key64 = (uint64_t(key2.y) << 32ul) | uint64_t(key2.x);
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        if (sharcKeys[slot] == key64) {
            SharcResolvedEntry v = sharcResolved[slot];
            uint conf8 = sharcUnpackConf8(v.meta);
            if (conf8 > 0u
                    && !sharcIsExpired(sharcUnpackFrameId(v.meta), currFrameId)
                    && !any(isnan(v.rad)) && !any(isinf(v.rad))) {
                outRad = max(v.rad, vec3(0.0));
                outConf = float(conf8);
                return true;
            }
            return false;
        }
    }
#else
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        uvec2 k = sharcKeys[slot];
        if (k.x == key2.x && k.y == key2.y) {
            SharcResolvedEntry v = sharcResolved[slot];
            uint conf8 = sharcUnpackConf8(v.meta);
            if (conf8 > 0u
                    && !sharcIsExpired(sharcUnpackFrameId(v.meta), currFrameId)
                    && !any(isnan(v.rad)) && !any(isinf(v.rad))) {
                outRad = max(v.rad, vec3(0.0));
                outConf = float(conf8);
                return true;
            }
            return false;
        }
    }
#endif
    return false;
}

// NVIDIA SHaRC query with optional stochastic tangent-plane jitter (jitter in [-0.5, 0.5]^2 ->
// +-0.35 * cellSize strictly perpendicular to normal, zero wall light-leaking) and Cross-LOD
// fallback (probing lod + 1 up to LOD 3 when baseLod misses or has conf < 2.0).
bool sharcQueryJittered(
    ivec3 tlasAnchorBlock,
    vec3 posTlas,
    vec3 normal,
    float camDist,
    uint currFrameId,
    vec2 jitter,
    out vec3 outRad,
    out float outConf
) {
    outRad = vec3(0.0);
    outConf = 0.0;
    if (any(isnan(posTlas)) || any(isnan(normal)) || isnan(camDist)
            || any(isinf(posTlas)) || any(isinf(normal)) || isinf(camDist)) {
        return false;
    }
    float nLen2 = dot(normal, normal);
    vec3 safeN = (nLen2 > 1e-8) ? (normal * inversesqrt(nLen2)) : vec3(0.0, 1.0, 0.0);
    uint baseLod = sharcSelectLod(camDist);

    // Restrict primary tangent-plane jitter strictly to baseLod <= 1 (<= 0.35m < 1 block) so
    // coarser LODs (>= 2m) can never jitter across a 1-block wall into exterior sunlit/glowstone cells.
    bool usePrimaryJitter = (baseLod <= 1u) && ((abs(jitter.x) + abs(jitter.y)) > 1e-5);
    vec3 t = vec3(1.0, 0.0, 0.0);
    vec3 b = vec3(0.0, 0.0, 1.0);
    vec2 jClamped = vec2(0.0);
    if (usePrimaryJitter) {
        sharcBuildTangentBasis(safeN, t, b);
        jClamped = clamp(jitter, vec2(-0.5), vec2(0.5));
    }

    vec3 bestRad = vec3(0.0);
    float bestConf = 0.0;
    bool found = false;
    uvec2 jKey = uvec2(0u);

    // G4 hot-path: single probe when converged (conf >= 2.0 returns immediately, skipping baseLod & fbLod).
    if (usePrimaryJitter) {
        vec3 jitteredPos = posTlas + (t * jClamped.x + b * jClamped.y) * (0.70 * sharcCellSize(baseLod));
        jKey = sharcComputeWorldKeyAtLod(tlasAnchorBlock, jitteredPos, safeN, baseLod);
        vec3 r;
        float c;
        if (sharcLookupKey(jKey, currFrameId, r, c)) {
            bestRad = r;
            bestConf = c;
            found = true;
            if (c >= 2.0) {
                outRad = r;
                outConf = c;
                return true;
            }
        }
    }

    {
        uvec2 baseKey = sharcComputeWorldKeyAtLod(tlasAnchorBlock, posTlas, safeN, baseLod);
        // Skip duplicate 4-way bucket probe when tangent jitter stayed inside the same SHaRC cell.
        if (!usePrimaryJitter || baseKey.x != jKey.x || baseKey.y != jKey.y) {
            vec3 r;
            float c;
            if (sharcLookupKey(baseKey, currFrameId, r, c) && c > bestConf) {
                bestRad = r;
                bestConf = c;
                found = true;
                if (c >= 2.0) {
                    outRad = r;
                    outConf = c;
                    return true;
                }
            }
        }
    }

    // Single-step unjittered cross-LOD fallback (0->1, 1->2, 2->3 only; NEVER 0->2 or 0->3):
    // keeps baseLod==0 capped at LOD 1 (1.0m <= 1 block) and prevents cross-wall cave light leaks.
    if (baseLod < 3u) {
        uint fbLod = baseLod + 1u;
        uvec2 fbUnjKey = sharcComputeWorldKeyAtLod(tlasAnchorBlock, posTlas, safeN, fbLod);
        vec3 r;
        float c;
        if (sharcLookupKey(fbUnjKey, currFrameId, r, c) && c > bestConf) {
            bestRad = r;
            bestConf = c;
            found = true;
        }
    }

    if (found) {
        outRad = bestRad;
        outConf = bestConf;
        return true;
    }
    return false;
}

bool sharcQuery(
    ivec3 tlasAnchorBlock,
    vec3 posTlas,
    vec3 normal,
    float camDist,
    uint currFrameId,
    out vec3 outRad,
    out float outConf
) {
    return sharcQueryJittered(
            tlasAnchorBlock, posTlas, normal, camDist, currFrameId, vec2(0.0), outRad, outConf);
}
#endif

#if defined(SHARC_KEYS_BINDING) && defined(SHARC_ACCUM_BINDING)
void sharcAccumulateAtLod(ivec3 tlasAnchorBlock, vec3 posTlas, vec3 normal, uint lod, uvec3 q) {
    uvec2 key2 = sharcComputeWorldKeyAtLod(tlasAnchorBlock, posTlas, normal, lod);
    uint baseSlot = key2.x & SHARC_BUCKET_MASK;
#if defined(HYBRID_SHARC_INT64_ATOMICS) && HYBRID_SHARC_INT64_ATOMICS
    uint64_t key64 = (uint64_t(key2.y) << 32ul) | uint64_t(key2.x);
    // Pass 1: coherent L2-cached scan across the 4-way bucket (zero RMW traffic on hits).
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        if (sharcKeys[slot] == key64) {
            atomicAdd(sharcAccum[slot].x, q.x);
            atomicAdd(sharcAccum[slot].y, q.y);
            atomicAdd(sharcAccum[slot].z, q.z);
            atomicAdd(sharcAccum[slot].w, 1u);
            return;
        }
    }
    // Pass 2: single-instruction 64-bit atomic CAS claim on the first empty slot.
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        uint64_t prev = atomicCompSwap(sharcKeys[slot], 0ul, key64);
        if (prev == 0ul || prev == key64) {
            atomicAdd(sharcAccum[slot].x, q.x);
            atomicAdd(sharcAccum[slot].y, q.y);
            atomicAdd(sharcAccum[slot].z, q.z);
            atomicAdd(sharcAccum[slot].w, 1u);
            return;
        }
    }
#else
    // Pass 1: coherent load across the 4-way bucket (1 L2 sector, zero atomicOr RMW traffic).
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        uvec2 k = sharcKeys[slot];
        if (k.x == key2.x && k.y == key2.y) {
            atomicAdd(sharcAccum[slot].x, q.x);
            atomicAdd(sharcAccum[slot].y, q.y);
            atomicAdd(sharcAccum[slot].z, q.z);
            atomicAdd(sharcAccum[slot].w, 1u);
            return;
        }
    }
    // Pass 2: 2x32-bit atomicCompSwap fallback when GL_EXT_shader_atomic_int64 is unavailable.
    for (uint i = 0u; i < SHARC_PROBE_LEN; ++i) {
        uint slot = baseSlot + i;
        uint prevX = atomicCompSwap(sharcKeys[slot].x, 0u, key2.x);
        if (prevX == 0u || prevX == key2.x) {
            uint prevY = atomicCompSwap(sharcKeys[slot].y, 0u, key2.y);
            if (prevY == 0u || prevY == key2.y) {
                atomicAdd(sharcAccum[slot].x, q.x);
                atomicAdd(sharcAccum[slot].y, q.y);
                atomicAdd(sharcAccum[slot].z, q.z);
                atomicAdd(sharcAccum[slot].w, 1u);
                return;
            }
        }
    }
#endif
}

void sharcAccumulate(ivec3 tlasAnchorBlock, vec3 posTlas, vec3 normal, float camDist, vec3 radiance) {
    if (any(isnan(posTlas)) || any(isnan(normal)) || isnan(camDist)
            || any(isinf(posTlas)) || any(isinf(normal)) || isinf(camDist)
            || any(isnan(radiance)) || any(isinf(radiance))) {
        return;
    }
    vec3 clamped = clamp(max(radiance, vec3(0.0)), vec3(0.0), vec3(256.0));
    uvec3 q = uvec3(clamped * SHARC_FIXED_SCALE + 0.5);
    uint lod = sharcSelectLod(camDist);
    sharcAccumulateAtLod(tlasAnchorBlock, posTlas, normal, lod, q);
    // Also populate lod + 1 (4x coarser, 4x faster convergence) so Cross-LOD fallback always
    // finds converged coarser cells across 24m/64m/128m transitions and sparse 0.5m LOD 0 cells.
    if (lod < 3u) {
        sharcAccumulateAtLod(tlasAnchorBlock, posTlas, normal, lod + 1u, q);
    }
}
#endif

#endif // HYBRID_SHARC_COMMON_GLSL
