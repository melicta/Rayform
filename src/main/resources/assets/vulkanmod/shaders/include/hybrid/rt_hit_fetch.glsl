#ifndef HYBRID_RT_HIT_FETCH_GLSL
#define HYBRID_RT_HIT_FETCH_GLSL

#include "hybrid/common.glsl"

// NOTE: Shaders including this header with HYBRID_USE_RT=1 MUST:
//   1. Enable GL_EXT_ray_query, GL_EXT_buffer_reference, GL_EXT_buffer_reference_uvec2
//      (and GL_EXT_ray_tracing_position_fetch when HYBRID_RT_POSITION_FETCH == 1).
//   2. Declare global `uniform accelerationStructureEXT tlas;` before #include.
//   3. Define `RT_META_BINDING` to the SSBO binding index for SectionVertexMetaBuffer.

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT

#ifndef RT_META_BINDING
#error "RT_META_BINDING must be defined before including hybrid/rt_hit_fetch.glsl"
#endif

const uint RT_MAX_META_SLOTS = 16384u;
const uint RT_INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFFu;
#ifndef HYBRID_RT_ENTITY_INDEX_BIT_DEFINED
#define HYBRID_RT_ENTITY_INDEX_BIT_DEFINED
const uint RT_ENTITY_INDEX_BIT = 0x00800000u;
#endif
#ifndef HYBRID_RT_TERRAIN_PACK_DEFINED
#define HYBRID_RT_TERRAIN_PACK_DEFINED
const uint RT_TERRAIN_SLOT_MASK   = 0x3FFFu;
const uint RT_TERRAIN_LAYER_SHIFT = 14u;
const uint RT_TERRAIN_LAYER_MASK  = 3u;
#endif
const uint RT_ENTITY_CUSTOM_INDEX = 0x00FFFFFFu;
const uint RT_META_FLAG_FAR_2X2X2 = 0x8u;

// Outward unit-cube face normals indexed by (primIndex >> 1u), matching TlasBuilder.UNIT_CUBE_INDICES:
//   0: -Z (prim 0..1), 1: +Z (prim 2..3), 2: -X (prim 4..5),
//   3: +X (prim 6..7), 4: -Y (prim 8..9), 5: +Y (prim 10..11)
const vec3 RT_UNIT_CUBE_FACE_NORMALS[6] = vec3[6](
    vec3( 0.0,  0.0, -1.0),
    vec3( 0.0,  0.0,  1.0),
    vec3(-1.0,  0.0,  0.0),
    vec3( 1.0,  0.0,  0.0),
    vec3( 0.0, -1.0,  0.0),
    vec3( 0.0,  1.0,  0.0)
);

bool rtIsEntityHit(uint customIndex) {
    return (customIndex & RT_ENTITY_INDEX_BIT) != 0u;
}

bool rtIsValidTerrainCustomIndex(uint customIndex) {
    return (customIndex & RT_ENTITY_INDEX_BIT) == 0u
        && customIndex != RT_INVALID_TERRAIN_CUSTOM_INDEX
        && (customIndex & RT_TERRAIN_SLOT_MASK) < RT_MAX_META_SLOTS;
}

void rtUnpackEntityPart(uint customIndex, out vec3 albedoLin, out float emitStrength, out bool glossy) {
    vec3 srgb = vec3(
        float(customIndex & 0x3Fu),
        float((customIndex >> 6u) & 0x3Fu),
        float((customIndex >> 12u) & 0x3Fu)
    ) * (1.0 / 63.0);
    albedoLin = srgbToLinear(srgb);
    emitStrength = float((customIndex >> 18u) & 0xFu) * (3.0 / 15.0);
    glossy = ((customIndex >> 22u) & 1u) != 0u;
}

layout (buffer_reference, std430, buffer_reference_align = 4) readonly buffer RtTerrainVertexWords {
    uint words[];
};

struct RtSectionVertexMeta {
    uvec4 addrAndMeta; // xy = uint64 vertDevAddr (lo, hi), z = firstVert (geom 0), w = flags (bits 0..1 = layer, bit 3 = far 2x2x2, bits 16..29 = extSlot)
    ivec4 secOrigin;   // 1x1x1: xyz = section coords, w = alphaFirstVert (geom 1 for 2-geom cutout); 2x2x2: xyzw = firstVert[1..4]
};

layout (binding = RT_META_BINDING, std430) readonly buffer RtSectionMetaBuf {
    RtSectionVertexMeta sectionMeta[];
};

uint rtGetMetaBaseVert(RtSectionVertexMeta meta, uint geomIndex) {
    if ((meta.addrAndMeta.w & RT_META_FLAG_FAR_2X2X2) == 0u) {
        return (geomIndex == 1u) ? uint(meta.secOrigin.w) : meta.addrAndMeta.z;
    }
    if (geomIndex == 0u) return meta.addrAndMeta.z;
    if (geomIndex == 1u) return uint(meta.secOrigin.x);
    if (geomIndex == 2u) return uint(meta.secOrigin.y);
    if (geomIndex == 3u) return uint(meta.secOrigin.z);
    if (geomIndex == 4u) return uint(meta.secOrigin.w);
    uint extSlot = (meta.addrAndMeta.w >> 16u) & RT_TERRAIN_SLOT_MASK;
    RtSectionVertexMeta ext = sectionMeta[extSlot];
    if (geomIndex == 5u) return ext.addrAndMeta.x;
    if (geomIndex == 6u) return ext.addrAndMeta.y;
    return ext.addrAndMeta.z;
}

float rtEvalEmissionMask(uint matId, vec3 texRgb) {
    if (matId == 11u || matId == 12u) {
        return smoothstep(0.18, 0.40, texRgb.r - texRgb.b)
             * smoothstep(0.50, 0.80, texRgb.r)
             * smoothstep(-0.04, 0.04, texRgb.r - texRgb.g);
    }
    if (matId == 13u) {
        return smoothstep(0.14, 0.35, min(texRgb.g, texRgb.b) - texRgb.r)
             * smoothstep(0.32, 0.62, max(texRgb.g, texRgb.b));
    }
    if (matId == 14u) {
        return smoothstep(0.10, 0.30, min(texRgb.r, texRgb.b) - texRgb.g)
             * smoothstep(0.35, 0.65, max(texRgb.r, texRgb.b));
    }
    return 1.0;
}

struct RtHitInfo {
    float hitT;
    vec3 normal;
    uint customIndex;
    uint primIndex;
    vec2 bary;
    uint layer;
    uint geomIndex;
};

// Detailed opaque closest-hit query with geometric/vertex normal extraction.
bool rtTraceDetailedOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    out RtHitInfo hit
) {
    hit.hitT = tMax;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.customIndex = RT_INVALID_TERRAIN_CUSTOM_INDEX;
    hit.primIndex = 0u;
    hit.bary = vec2(0.0);
    hit.layer = 0xFFu;
    hit.geomIndex = 0u;

    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        return false;
    }

    hit.hitT = rayQueryGetIntersectionTEXT(rq, true);
    hit.customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    hit.primIndex = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    hit.geomIndex = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
    hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    hit.layer = rtIsValidTerrainCustomIndex(hit.customIndex)
            ? ((hit.customIndex >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK)
            : 0xFFu;

    vec3 outN = -normalize(dir);
    if (rtIsEntityHit(hit.customIndex)) {
        vec3 objFaceN = RT_UNIT_CUBE_FACE_NORMALS[min(hit.primIndex >> 1u, 5u)];
        mat4x3 objToWorld = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        vec3 worldN = mat3(objToWorld) * objFaceN;
        float wnLen = length(worldN);
        if (wnLen > 1e-6) {
            worldN /= wnLen;
            outN = (dot(worldN, dir) > 0.0) ? -worldN : worldN;
        }
    } else {
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
        vec3 triPos[3];
        rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triPos);
        vec3 geoN = cross(triPos[1] - triPos[0], triPos[2] - triPos[0]);
        float geoLen = length(geoN);
        if (geoLen > 1e-6) {
            geoN /= geoLen;
            outN = (dot(geoN, dir) > 0.0) ? -geoN : geoN;
        }
#else
        if (rtIsValidTerrainCustomIndex(hit.customIndex)) {
            RtSectionVertexMeta meta = sectionMeta[hit.customIndex & RT_TERRAIN_SLOT_MASK];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) != 0u) {
                RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
                uint v0 = rtGetMetaBaseVert(meta, hit.geomIndex) + (hit.primIndex >> 1u) * 4u;
                uint packedAttr = vbuf.words[v0 * 5u + 4u];
                vec3 n = unpackSnorm4x8(packedAttr).xyz;
                float nLen = length(n);
                if (nLen > 1e-4) {
                    n /= nLen;
                    outN = (dot(n, dir) > 0.0) ? -n : n;
                }
            }
        }
#endif
    }
    hit.normal = outN;
    return true;
}

vec2 rtInterpolateVertexUv(RtSectionVertexMeta meta, uint geomIndex, uint primIndex, vec2 bary) {
    RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
    uint qBase = rtGetMetaBaseVert(meta, geomIndex) + (primIndex >> 1u) * 4u;
    uint i0 = qBase;
    uint i1 = qBase + ((primIndex & 1u) == 0u ? 1u : 2u);
    uint i2 = qBase + ((primIndex & 1u) == 0u ? 2u : 3u);

    uint uv0Packed = vbuf.words[i0 * 5u + 2u];
    uint uv1Packed = vbuf.words[i1 * 5u + 2u];
    uint uv2Packed = vbuf.words[i2 * 5u + 2u];

    const float uvInv = 1.0 / 32768.0;
    vec2 uv0 = vec2(float(uv0Packed & 0xFFFFu), float(uv0Packed >> 16u)) * uvInv;
    vec2 uv1 = vec2(float(uv1Packed & 0xFFFFu), float(uv1Packed >> 16u)) * uvInv;
    vec2 uv2 = vec2(float(uv2Packed & 0xFFFFu), float(uv2Packed >> 16u)) * uvInv;

    float b1 = clamp(bary.x, 0.0, 1.0);
    float b2 = clamp(bary.y, 0.0, 1.0);
    float b0 = max(1.0 - b1 - b2, 0.0);
    return uv0 * b0 + uv1 * b1 + uv2 * b2;
}

vec2 rtInterpolateVertexUv(RtSectionVertexMeta meta, uint primIndex, vec2 bary) {
    return rtInterpolateVertexUv(meta, 0u, primIndex, bary);
}

// Distance-gated detailed alpha-tested closest-hit query: alpha-tests LAYER_CUTOUT candidates
// only in [tMin, min(tMax, alphaMaxDist)]; on near miss traces [alphaMaxDist, tMax] with
// gl_RayFlagsOpaqueEXT so Turing RT cores never bounce distant cutout hits back to the SM.
bool rtTraceDetailedAlphaTestedNear(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    sampler2D blockAtlas,
    float alphaMaxDist,
    out RtHitInfo hit
) {
    hit.hitT = tMax;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.customIndex = RT_INVALID_TERRAIN_CUSTOM_INDEX;
    hit.primIndex = 0u;
    hit.bary = vec2(0.0);
    hit.layer = 0xFFu;
    hit.geomIndex = 0u;

    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }
    if (alphaMaxDist <= tMin) {
        return rtTraceDetailedOpaque(originTlas, dir, tMin, tMax, mask, hit);
    }

    float nearMax = min(tMax, alphaMaxDist);
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsCullBackFacingTrianglesEXT,
        mask, originTlas, tMin, dir, nearMax
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint cIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            if (!rtIsValidTerrainCustomIndex(cIdx)
                    || ((cIdx >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK) != 1u) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            RtSectionVertexMeta meta = sectionMeta[cIdx & RT_TERRAIN_SLOT_MASK];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u || (meta.addrAndMeta.w & 3u) != 1u) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            uint pIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            uint gIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
            vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            vec2 uv = rtInterpolateVertexUv(meta, gIdx, pIdx, b);
            if (textureLod(blockAtlas, uv, 0.0).a >= 0.5) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        if (nearMax < tMax) {
            return rtTraceDetailedOpaque(originTlas, dir, max(nearMax - 1e-4, tMin), tMax, mask, hit);
        }
        return false;
    }

    hit.hitT = rayQueryGetIntersectionTEXT(rq, true);
    hit.customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    hit.primIndex = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    hit.geomIndex = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
    hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    hit.layer = rtIsValidTerrainCustomIndex(hit.customIndex)
            ? ((hit.customIndex >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK)
            : 0xFFu;

    vec3 outN = -normalize(dir);
    if (rtIsEntityHit(hit.customIndex)) {
        vec3 objFaceN = RT_UNIT_CUBE_FACE_NORMALS[min(hit.primIndex >> 1u, 5u)];
        mat4x3 objToWorld = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        vec3 worldN = mat3(objToWorld) * objFaceN;
        float wnLen = length(worldN);
        if (wnLen > 1e-6) {
            worldN /= wnLen;
            outN = (dot(worldN, dir) > 0.0) ? -worldN : worldN;
        }
    } else {
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
        vec3 triPos[3];
        rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triPos);
        vec3 geoN = cross(triPos[1] - triPos[0], triPos[2] - triPos[0]);
        float geoLen = length(geoN);
        if (geoLen > 1e-6) {
            geoN /= geoLen;
            outN = (dot(geoN, dir) > 0.0) ? -geoN : geoN;
        }
#else
        if (rtIsValidTerrainCustomIndex(hit.customIndex)) {
            RtSectionVertexMeta meta = sectionMeta[hit.customIndex & RT_TERRAIN_SLOT_MASK];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) != 0u) {
                RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
                uint v0 = rtGetMetaBaseVert(meta, hit.geomIndex) + (hit.primIndex >> 1u) * 4u;
                uint packedAttr = vbuf.words[v0 * 5u + 4u];
                vec3 n = unpackSnorm4x8(packedAttr).xyz;
                float nLen = length(n);
                if (nLen > 1e-4) {
                    n /= nLen;
                    outN = (dot(n, dir) > 0.0) ? -n : n;
                }
            }
        }
#endif
    }
    hit.normal = outN;
    return true;
}

// Overload with voxelOccupancy fast-confirm + opaque split:
//   - Auto-confirms vtype == 1u (grass_block/solid cutout), 2u (leaves), and 4u (emissive) via
//     L1-resident voxelOccupancy without BDA/atlas fetches.
//   - Splits traversal into [tMin, min(tMax, alphaMaxDist)] non-opaque -> on miss [alphaMaxDist, tMax]
//     with gl_RayFlagsOpaqueEXT so Turing RT cores never bounce distant cutout hits back to the SM.
bool rtTraceDetailedAlphaTestedNear(
    usampler3D voxelOccupancy,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    sampler2D blockAtlas,
    float alphaMaxDist,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    out RtHitInfo hit
) {
    hit.hitT = tMax;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.customIndex = RT_INVALID_TERRAIN_CUSTOM_INDEX;
    hit.primIndex = 0u;
    hit.bary = vec2(0.0);
    hit.layer = 0xFFu;
    hit.geomIndex = 0u;

    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || tMax <= max(tMin, 1e-4)) {
        return false;
    }
    if (alphaMaxDist <= tMin) {
        return rtTraceDetailedOpaque(originTlas, dir, tMin, tMax, mask, hit);
    }

    float nearMax = min(tMax, alphaMaxDist);
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsCullBackFacingTrianglesEXT,
        mask, originTlas, tMin, dir, nearMax
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            float candT = rayQueryGetIntersectionTEXT(rq, false);
            uint cIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            if (!rtIsValidTerrainCustomIndex(cIdx)
                    || ((cIdx >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK) != 1u) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            vec3 candWin = originWin + dir * (candT + 0.001);
            if (all(greaterThanEqual(candWin, vec3(0.0))) && all(lessThan(candWin, vec3(128.0)))) {
                uint candVType = texelFetch(voxelOccupancy, (ivec3(floor(candWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                if (candVType == 1u || candVType == 2u || candVType == 4u) {
                    rayQueryConfirmIntersectionEXT(rq);
                    continue;
                }
                if (candVType == 0u) {
                    vec3 candBackWin = originWin + dir * max(candT - 0.001, tMin);
                    if (all(greaterThanEqual(candBackWin, vec3(0.0))) && all(lessThan(candBackWin, vec3(128.0)))) {
                        uint candBackType = texelFetch(voxelOccupancy, (ivec3(floor(candBackWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                        if (candBackType == 1u || candBackType == 2u || candBackType == 4u) {
                            rayQueryConfirmIntersectionEXT(rq);
                            continue;
                        }
                    }
                }
            }
            RtSectionVertexMeta meta = sectionMeta[cIdx & RT_TERRAIN_SLOT_MASK];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u || (meta.addrAndMeta.w & 3u) != 1u) {
                rayQueryConfirmIntersectionEXT(rq);
                continue;
            }
            uint pIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            uint gIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
            vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            vec2 uv = rtInterpolateVertexUv(meta, gIdx, pIdx, b);
            if (textureLod(blockAtlas, uv, 0.0).a >= 0.5) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        if (nearMax < tMax) {
            return rtTraceDetailedOpaque(originTlas, dir, max(nearMax - 1e-4, tMin), tMax, mask, hit);
        }
        return false;
    }

    hit.hitT = rayQueryGetIntersectionTEXT(rq, true);
    hit.customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
    hit.primIndex = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
    hit.geomIndex = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
    hit.bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    hit.layer = rtIsValidTerrainCustomIndex(hit.customIndex)
            ? ((hit.customIndex >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK)
            : 0xFFu;

    vec3 outN = -normalize(dir);
    if (rtIsEntityHit(hit.customIndex)) {
        vec3 objFaceN = RT_UNIT_CUBE_FACE_NORMALS[min(hit.primIndex >> 1u, 5u)];
        mat4x3 objToWorld = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        vec3 worldN = mat3(objToWorld) * objFaceN;
        float wnLen = length(worldN);
        if (wnLen > 1e-6) {
            worldN /= wnLen;
            outN = (dot(worldN, dir) > 0.0) ? -worldN : worldN;
        }
    } else {
#if defined(HYBRID_RT_POSITION_FETCH) && HYBRID_RT_POSITION_FETCH
        vec3 triPos[3];
        rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triPos);
        vec3 geoN = cross(triPos[1] - triPos[0], triPos[2] - triPos[0]);
        float geoLen = length(geoN);
        if (geoLen > 1e-6) {
            geoN /= geoLen;
            outN = (dot(geoN, dir) > 0.0) ? -geoN : geoN;
        }
#else
        if (rtIsValidTerrainCustomIndex(hit.customIndex)) {
            RtSectionVertexMeta meta = sectionMeta[hit.customIndex & RT_TERRAIN_SLOT_MASK];
            if ((meta.addrAndMeta.x | meta.addrAndMeta.y) != 0u) {
                RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
                uint v0 = rtGetMetaBaseVert(meta, hit.geomIndex) + (hit.primIndex >> 1u) * 4u;
                uint packedAttr = vbuf.words[v0 * 5u + 4u];
                vec3 n = unpackSnorm4x8(packedAttr).xyz;
                float nLen = length(n);
                if (nLen > 1e-4) {
                    n /= nLen;
                    outN = (dot(n, dir) > 0.0) ? -n : n;
                }
            }
        }
#endif
    }
    hit.normal = outN;
    return true;
}

// Detailed alpha-tested closest-hit query with candidate cutout alpha test and normal extraction.
bool rtTraceDetailedAlphaTested(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    sampler2D blockAtlas,
    out RtHitInfo hit
) {
    return rtTraceDetailedAlphaTestedNear(originTlas, dir, tMin, tMax, mask, blockAtlas, tMax + 1.0, hit);
}

// Fetch linear albedo, emission level [0..1], and material ID from COMPRESSED_TERRAIN_HYBRID (20 B/vert) via BDA.
// When a valid GPU uMaterialAtlas (> 1x1) is supplied, per-texel LabPBR/synthesized emission matches G-buffer PBR.
bool rtSampleDistantSurface(
    RtHitInfo hit,
    sampler2D blockAtlas,
    sampler2D materialAtlas,
    float mipLod,
    out vec3 outAlbedoLinear,
    out float outEmitNorm,
    out uint outMatId
) {
    outAlbedoLinear = vec3(0.0);
    outEmitNorm = 0.0;
    outMatId = 1u;

    if (!rtIsValidTerrainCustomIndex(hit.customIndex)) {
        return false;
    }
    RtSectionVertexMeta meta = sectionMeta[hit.customIndex & RT_TERRAIN_SLOT_MASK];
    if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u) {
        return false;
    }

    vec2 uv = rtInterpolateVertexUv(meta, hit.geomIndex, hit.primIndex, hit.bary);

    RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
    uint i0 = rtGetMetaBaseVert(meta, hit.geomIndex) + (hit.primIndex >> 1u) * 4u;
    vec3 vtxCol = unpackUnorm4x8(vbuf.words[i0 * 5u + 3u]).rgb;
    uint packedAttr = vbuf.words[i0 * 5u + 4u];
    uint rawMatId = (packedAttr >> 24u) & 0xFu;
    if (rawMatId == 0u) {
        rawMatId = 1u;
    }
    uint emitLevel = (packedAttr >> 28u) & 0xFu;

    vec3 texCol = textureLod(blockAtlas, uv, mipLod).rgb;
    bool hasMaterialAtlas = (textureSize(materialAtlas, 0).x > 1);
    float matEmit = hasMaterialAtlas ? textureLod(materialAtlas, uv, mipLod).a : 0.0;

    float baseEmit = (rawMatId == 15u) ? 0.0 : float(emitLevel) * (1.0 / 15.0);
    if (rawMatId == 4u && emitLevel == 0u) {
        baseEmit = 1.0;
    }
    if (baseEmit > 0.0) {
        float mask = (hasMaterialAtlas && matEmit > 0.002)
                ? matEmit
                : rtEvalEmissionMask(rawMatId, texCol);
        outEmitNorm = baseEmit * mask;
    } else if (hasMaterialAtlas && matEmit > 0.002) {
        outEmitNorm = matEmit;
    } else {
        outEmitNorm = 0.0;
    }

    if (rawMatId == 12u) {
        outMatId = 5u;
    } else if (rawMatId == 11u || rawMatId == 13u || rawMatId == 14u) {
        outMatId = (outEmitNorm > 0.05) ? 4u : 1u;
    } else if (rawMatId == 15u) {
        outMatId = (emitLevel == 2u) ? 15u : 11u;
    } else {
        outMatId = rawMatId;
    }

    outAlbedoLinear = srgbToLinear(texCol * vtxCol);
    return true;
}

bool rtSampleDistantSurface(
    RtHitInfo hit,
    sampler2D blockAtlas,
    float mipLod,
    out vec3 outAlbedoLinear,
    out float outEmitNorm,
    out uint outMatId
) {
    outAlbedoLinear = vec3(0.0);
    outEmitNorm = 0.0;
    outMatId = 1u;

    if (!rtIsValidTerrainCustomIndex(hit.customIndex)) {
        return false;
    }
    RtSectionVertexMeta meta = sectionMeta[hit.customIndex & RT_TERRAIN_SLOT_MASK];
    if ((meta.addrAndMeta.x | meta.addrAndMeta.y) == 0u) {
        return false;
    }

    vec2 uv = rtInterpolateVertexUv(meta, hit.geomIndex, hit.primIndex, hit.bary);

    RtTerrainVertexWords vbuf = RtTerrainVertexWords(meta.addrAndMeta.xy);
    uint i0 = rtGetMetaBaseVert(meta, hit.geomIndex) + (hit.primIndex >> 1u) * 4u;
    vec3 vtxCol = unpackUnorm4x8(vbuf.words[i0 * 5u + 3u]).rgb;
    uint packedAttr = vbuf.words[i0 * 5u + 4u];
    uint rawMatId = (packedAttr >> 24u) & 0xFu;
    if (rawMatId == 0u) {
        rawMatId = 1u;
    }
    uint emitLevel = (packedAttr >> 28u) & 0xFu;

    vec3 texCol = textureLod(blockAtlas, uv, mipLod).rgb;
    float baseEmit = (rawMatId == 15u) ? 0.0 : float(emitLevel) * (1.0 / 15.0);
    if (rawMatId == 4u && emitLevel == 0u) {
        baseEmit = 1.0;
    }
    outEmitNorm = (baseEmit > 0.0) ? (baseEmit * rtEvalEmissionMask(rawMatId, texCol)) : 0.0;

    if (rawMatId == 12u) {
        outMatId = 5u;
    } else if (rawMatId == 11u || rawMatId == 13u || rawMatId == 14u) {
        outMatId = (outEmitNorm > 0.05) ? 4u : 1u;
    } else if (rawMatId == 15u) {
        outMatId = (emitLevel == 2u) ? 15u : 11u;
    } else {
        outMatId = rawMatId;
    }

    outAlbedoLinear = srgbToLinear(texCol * vtxCol);
    return true;
}

bool rtSampleDistantSurface(
    RtHitInfo hit,
    sampler2D blockAtlas,
    out vec3 outAlbedoLinear,
    out float outEmitNorm,
    out uint outMatId
) {
    return rtSampleDistantSurface(hit, blockAtlas, 3.0, outAlbedoLinear, outEmitNorm, outMatId);
}

#endif // defined(HYBRID_USE_RT) && HYBRID_USE_RT

#endif // HYBRID_RT_HIT_FETCH_GLSL
