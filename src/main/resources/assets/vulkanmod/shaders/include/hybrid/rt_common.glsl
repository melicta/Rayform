#ifndef HYBRID_RT_COMMON_GLSL
#define HYBRID_RT_COMMON_GLSL

#include "hybrid/common.glsl"

// NOTE: Shaders that compile with HYBRID_USE_RT=1 MUST enable GL_EXT_ray_query and
// declare global `uniform accelerationStructureEXT tlas;` BEFORE including this header
// so we never pass accelerationStructureEXT as a function parameter (avoids a known
// glslang/shaderc SPIR-V pointer-type mismatch validation error).

// Instance culling masks (shared between RT=0 and RT=1 builds).
const uint RT_MASK_SOLID  = 0x01u;
const uint RT_MASK_LEAVES = 0x02u;
const uint RT_MASK_GLASS  = 0x04u;
const uint RT_MASK_ENTITY = 0x08u;
const uint RT_MASK_WATER  = 0x10u;

#ifndef HYBRID_RT_ENTITY_INDEX_BIT_DEFINED
#define HYBRID_RT_ENTITY_INDEX_BIT_DEFINED
const uint RT_ENTITY_INDEX_BIT = 0x00800000u;
#endif
const uint RT_ENTITY_GLASS_BIT = 0x00200000u;

#ifndef HYBRID_RT_TERRAIN_PACK_DEFINED
#define HYBRID_RT_TERRAIN_PACK_DEFINED
const uint RT_TERRAIN_SLOT_MASK   = 0x3FFFu;
const uint RT_TERRAIN_LAYER_SHIFT = 14u;
const uint RT_TERRAIN_LAYER_MASK  = 3u;
#endif

// Runtime feature/status flags packed into tlasCamOffset.w / TranslucentTlasOffset4.w.
const uint RT_FLAG_ACTIVE            = 1u;
const uint RT_FLAG_POSITION_FETCH    = 2u;
const uint RT_FLAG_HAS_COLORED_GLASS = 4u;
const uint RT_FLAG_USE_OMM           = 8u;
const uint RT_FLAG_FULL_SUN          = 16u;
const uint RT_FLAG_SHARC_ACTIVE      = 32u;
const uint RT_FLAG_HAS_ENTITIES      = 64u;
const uint RT_FLAG_SIGMA_SUN         = 128u;

#if defined(HYBRID_USE_RT) && HYBRID_USE_RT

// Pure opaque any-hit query: zero candidate loop, terminates on first hit in RT cores.
bool rtIsOccludedOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return false;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Pure opaque hardware entity shadow query (RT_MASK_ENTITY only, terminates on first hit).
bool rtIsEntityOccluded(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax
) {
    return rtIsOccludedOpaque(originTlas, dir, tMin, tMax, RT_MASK_ENTITY);
}

// Single-ray opaque occlusion check for secondary bounce LightGrid visibility
// (replaces 2..10-traversal rtTraceVisibilityTuring with 1 hardware RT core query).
bool rtIsFastSecondaryOccluded(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax
) {
    return rtIsOccludedOpaque(
        originTlas, dir, tMin, tMax,
        RT_MASK_SOLID | RT_MASK_LEAVES | RT_MASK_ENTITY
    );
}

// Pure opaque closest-hit query: empty proceed loop compiles to fixed-function RT core traversal.
bool rtTraceClosestOpaque(
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint mask,
    out float hitT
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        hitT = tMax;
        return false;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, tlas,
        gl_RayFlagsOpaqueEXT,
        mask, originTlas, tMin, dir, tMax
    );
    while (rayQueryProceedEXT(rq)) {}
    if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
        hitT = rayQueryGetIntersectionTEXT(rq, true);
        return true;
    }
    hitT = tMax;
    return false;
}

// Clip ray tMax to just outside the target emitter's voxel AABB so emissive geometry
// never self-occludes rays terminating at its light center.
float rtClipTMaxToTargetVoxel(vec3 originWin, vec3 rayDir, vec3 lightPosWin, float currentTMax) {
    vec3 bmin = floor(lightPosWin);
    vec3 bmax = bmin + vec3(1.0);
    vec3 t0, t1;

    if (abs(rayDir.x) > 1e-6) {
        float invX = 1.0 / rayDir.x;
        float ta = (bmin.x - originWin.x) * invX;
        float tb = (bmax.x - originWin.x) * invX;
        t0.x = min(ta, tb);
        t1.x = max(ta, tb);
    } else {
        if (originWin.x < bmin.x || originWin.x > bmax.x) {
            return currentTMax;
        }
        t0.x = -1e30;
        t1.x = 1e30;
    }

    if (abs(rayDir.y) > 1e-6) {
        float invY = 1.0 / rayDir.y;
        float ta = (bmin.y - originWin.y) * invY;
        float tb = (bmax.y - originWin.y) * invY;
        t0.y = min(ta, tb);
        t1.y = max(ta, tb);
    } else {
        if (originWin.y < bmin.y || originWin.y > bmax.y) {
            return currentTMax;
        }
        t0.y = -1e30;
        t1.y = 1e30;
    }

    if (abs(rayDir.z) > 1e-6) {
        float invZ = 1.0 / rayDir.z;
        float ta = (bmin.z - originWin.z) * invZ;
        float tb = (bmax.z - originWin.z) * invZ;
        t0.z = min(ta, tb);
        t1.z = max(ta, tb);
    } else {
        if (originWin.z < bmin.z || originWin.z > bmax.z) {
            return currentTMax;
        }
        t0.z = -1e30;
        t1.z = 1e30;
    }

    float tEnter = max(t0.x, max(t0.y, t0.z));
    float tExit = min(t1.x, min(t1.y, t1.z));
    if (tExit < max(tEnter, 0.0)) {
        return currentTMax;
    }
    if (tEnter <= 0.0) {
        return 0.0;
    }
    return min(currentTMax, max(tEnter - 0.005, 0.0));
}

// Clip ray tMax for a surface-positioned area patch sample (P_sample + N_e * 0.02) so opaque
// casings, cages, or brackets inside the emitter's own voxel accurately occlude (F-04).
float rtClipTMaxToAreaSample(float dist, bool isAreaPatch) {
    return isAreaPatch ? max(dist - 0.015, 0.0) : max(dist - 0.05, 0.0);
}

// Classify RT_MASK_LEAVES hits against voxelOccupancy so solid cutouts (grass_block, doors,
// trapdoors, hoppers, mangrove_roots, etc.) hard-block while foliage attenuates and glass tints.
vec3 rtEvalCutoutTransmittance(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    if (!(tMax > max(tMin, 1e-4))) {
        return vec3(1.0);
    }
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    vec3 transmittance = vec3(1.0);
    bool cleared = false;

    for (int iter = 0; iter < 4; ++iter) {
        float hitT;
        if (!rtTraceClosestOpaque(originTlas, dir, tCur, tMax, RT_MASK_LEAVES, hitT)) {
            cleared = true;
            break;
        }
        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            ivec3 tc = (vCoord + voxelOriginMod) & 127;
            uint occ = texelFetch(voxelOccupancy, tc, 0).r;
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return vec3(0.0);
            }
            if (vtype == 0u || vtype == 3u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        return vec3(0.0);
                    }
                }
            }
            if (vtype == 0u) {
                tCur = hitT + 0.004;
            } else {
                if (vtype == 2u) {
                    transmittance *= 0.45;
                    if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.04) {
                        return vec3(0.0);
                    }
                } else if (vtype == 7u) {
                    vec3 glassCol = srgbToLinear(texelFetch(voxelAlbedoEmit, tc, 0).rgb);
                    if (max(glassCol.r, max(glassCol.g, glassCol.b)) < 0.01) {
                        return vec3(0.0);
                    }
                    transmittance *= mix(vec3(1.0), glassCol, 0.82);
                    if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.04) {
                        return vec3(0.0);
                    }
                }
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    cleared = true;
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        return vec3(0.0);
                    } else if (nextType == 0u) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            transmittance *= 0.45;
            if (max(transmittance.r, max(transmittance.g, transmittance.b)) < 0.04) {
                return vec3(0.0);
            }
            tCur = hitT + 0.55;
        }
        if (tCur >= tMax) {
            cleared = true;
            break;
        }
    }

    return cleared ? transmittance : vec3(0.0);
}

// Fast single-loop binary occlusion check against solidMask plus opaque cutout vtypes in RT_MASK_LEAVES.
// Open-sky misses and solid/entity hits finish in 1 TLAS traversal instead of 2.
// Distant cutout/leaves hits outside [0, 128)^3 are treated as non-solid (fixes seabed kelp false-roof)
// while solidMask hits still occlude at any distance.
bool rtIsSolidOrOpaqueCutoutOccluded(
    usampler3D voxelOccupancy,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint solidMask,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return false;
    }
    uint mask = solidMask | RT_MASK_LEAVES;
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    bool cleared = false;

    for (int iter = 0; iter < 6; ++iter) {
        rayQueryEXT rq;
        rayQueryInitializeEXT(
            rq, tlas,
            gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
            mask, originTlas, tCur, dir, tMax
        );
        while (rayQueryProceedEXT(rq)) {}
        if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            cleared = true;
            break;
        }

        float hitT = rayQueryGetIntersectionTEXT(rq, true);
        uint sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
        if (sbtOffset != 1u) {
            // Solid terrain or entity hit -> immediate occlusion (1 traversal).
            return true;
        }

        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            uint occ = texelFetch(voxelOccupancy, (vCoord + voxelOriginMod) & 127, 0).r;
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return true;
            }
            if (vtype == 0u || vtype == 3u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        return true;
                    }
                }
            }
            if (vtype == 0u) {
                tCur = hitT + 0.004;
            } else {
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    cleared = true;
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        return true;
                    } else if (nextType == 0u) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            // Distant cutout/leaves hit outside [0, 128)^3: treat as non-solid so kelp/seagrass/foliage
            // never acts as a false solid roof while preserving solidMask occlusion at any distance.
            bool movingAway =
                (hitWin.x < 0.0 && dir.x <= 0.0) || (hitWin.x >= 128.0 && dir.x >= 0.0) ||
                (hitWin.y < 0.0 && dir.y <= 0.0) || (hitWin.y >= 128.0 && dir.y >= 0.0) ||
                (hitWin.z < 0.0 && dir.z <= 0.0) || (hitWin.z >= 128.0 && dir.z >= 0.0);
            if (movingAway) {
                mask &= ~RT_MASK_LEAVES;
                tCur = hitT + 0.001;
            } else {
                tCur = hitT + 0.25;
            }
        }
        if (tCur >= tMax) {
            cleared = true;
            break;
        }
    }

    if (!cleared && (mask & RT_MASK_LEAVES) == 0u && tCur < tMax) {
        return rtIsOccludedOpaque(originTlas, dir, tCur, tMax, solidMask);
    }
    return !cleared;
}

// Secondary sun-shadow visibility query with translucent foliage/leaf attenuation:
//   - Solid terrain/entities (sbtOffset != 1u) and solid cutouts (vtype 1, 4, 5, 8) hard-block (0.0).
//   - Leaves (vtype == 2u) attenuate vis *= 0.30 once per 1 m voxel, advancing cleanly past tExit.
//   - Transparent/glass/air cutouts (vtype 0, 3, 7) advance past the voxel without blocking.
//   - Distant cutout/leaves hits outside [0, 128)^3 attenuate vis *= 0.35 and step +0.35 m.
//   - If the 6-iteration loop exhausts while tCur < tMax, runs a final 1-shot solidMask check so
//     solid walls behind thick canopies never leak sunlight.
float rtEvalSecondarySunVis(
    usampler3D voxelOccupancy,
    vec3 origTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint solidMask,
    vec3 tlasToVoxelOffset,
    ivec3 voxelOriginMod
) {
    if (any(isnan(origTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return 1.0;
    }
    uint mask = solidMask | RT_MASK_LEAVES;
    vec3 originWin = origTlas + tlasToVoxelOffset;
    float tCur = tMin;
    float vis = 1.0;
    ivec3 lastLeafVoxel = ivec3(-999999);
    bool cleared = false;

    for (int iter = 0; iter < 6; ++iter) {
        rayQueryEXT rq;
        rayQueryInitializeEXT(
            rq, tlas,
            gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
            mask, origTlas, tCur, dir, tMax
        );
        while (rayQueryProceedEXT(rq)) {}
        if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
            cleared = true;
            break;
        }

        float hitT = rayQueryGetIntersectionTEXT(rq, true);
        uint sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
        if (sbtOffset != 1u) {
            // Solid terrain or entity hit -> immediate occlusion.
            return 0.0;
        }

        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            uint occ = texelFetch(voxelOccupancy, (vCoord + voxelOriginMod) & 127, 0).r;
            uint vtype = occ >> 28u;
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                return 0.0;
            }
            if (vtype == 0u || vtype == 3u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        return 0.0;
                    }
                }
            }
            if (vtype == 2u && vCoord != lastLeafVoxel) {
                vis *= 0.30;
                lastLeafVoxel = vCoord;
                if (vis < 0.08) {
                    return 0.0;
                }
            }
            if (vtype == 0u) {
                tCur = hitT + 0.004;
            } else {
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    cleared = true;
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        return 0.0;
                    } else if (nextType == 0u || tExit <= 0.003) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            // Distant cutout/leaves hit outside [0, 128)^3: attenuate and step forward.
            vis *= 0.35;
            if (vis < 0.08) {
                return 0.0;
            }
            tCur = hitT + 0.35;
        }
        if (tCur >= tMax) {
            cleared = true;
            break;
        }
    }

    if (!cleared && tCur < tMax) {
        return rtIsOccludedOpaque(origTlas, dir, tCur, tMax, solidMask) ? 0.0 : vis;
    }
    return vis;
}

float rtEvalSecondarySunVis(
    usampler3D voxelOccupancy,
    vec3 origTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint solidMask,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    return rtEvalSecondarySunVis(
        voxelOccupancy, origTlas, dir, tMin, tMax, solidMask,
        voxelCamOffset - tlasCamOffset, voxelOriginMod);
}

// Evaluates transmittance through up to 3 stacked RT_MASK_GLASS hits (stained glass terrain OR
// translucent entity OBBs such as Slimes). For entity hits (bit 23 set in customIndex),
// unpacks RGB666 directly from customIndex without touching voxelAlbedoEmit.
vec3 rtEvalColoredGlassTransmittance(
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    float glassTintStrength
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return vec3(1.0);
    }
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    vec3 totalTrans = vec3(1.0);
    int glassHits = 0;
    ivec3 lastGlassVoxel = ivec3(-999999);

    for (int iter = 0; iter < 6 && glassHits < 3; ++iter) {
        bool hasHit = false;
        float glassT = 0.0;
        uint customIndex = 0u;
        {
            rayQueryEXT rq;
            rayQueryInitializeEXT(
                rq, tlas,
                gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                RT_MASK_GLASS, originTlas, tCur, dir, tMax
            );
            while (rayQueryProceedEXT(rq)) {}
            if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                hasHit = true;
                glassT = rayQueryGetIntersectionTEXT(rq, true);
                customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
            }
        }
        if (!hasHit) {
            break;
        }
        if ((customIndex & RT_ENTITY_INDEX_BIT) != 0u) {
            vec3 srgb = vec3(
                float(customIndex & 0x3Fu),
                float((customIndex >> 6u) & 0x3Fu),
                float((customIndex >> 12u) & 0x3Fu)
            ) * (1.0 / 63.0);
            vec3 entColLin = srgbToLinear(srgb);
            bool denseCore = ((customIndex >> 22u) & 1u) != 0u;
            vec3 trans = denseCore
                ? (mix(vec3(1.0), entColLin, 0.68) * 0.44)
                : (mix(vec3(1.0), entColLin, 0.55) * 0.62);
            // When hitting an outer translucent slime shell, do one local continuation check for the
            // denser inner core cube so the shadow has a soft emerald rim and slightly deeper emerald core.
            float tInnerMin = glassT + 0.02;
            float tInnerMax = min(tMax, glassT + 2.2);
            if (!denseCore && tInnerMax > tInnerMin) {
                rayQueryEXT rqInner;
                rayQueryInitializeEXT(
                    rqInner, tlas,
                    gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                    RT_MASK_GLASS, originTlas, tInnerMin, dir, tInnerMax
                );
                while (rayQueryProceedEXT(rqInner)) {}
                if (rayQueryGetIntersectionTypeEXT(rqInner, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    uint innerIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rqInner, true);
                    if ((innerIdx & RT_ENTITY_INDEX_BIT) != 0u && ((innerIdx >> 22u) & 1u) != 0u) {
                        vec3 coreSrgb = vec3(
                            float(innerIdx & 0x3Fu),
                            float((innerIdx >> 6u) & 0x3Fu),
                            float((innerIdx >> 12u) & 0x3Fu)
                        ) * (1.0 / 63.0);
                        trans *= mix(vec3(1.0), srgbToLinear(coreSrgb), 0.45) * 0.68;
                    }
                }
            }
            totalTrans *= trans;
            break;
        }

        // Nudge +0.001 into the hit voxel so +X/+Y/+Z glass faces do not round into adjacent air.
        vec3 hitWin = originWin + dir * (glassT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 glassVoxel = ivec3(floor(hitWin));
            if (glassVoxel != lastGlassVoxel) {
                vec3 rawCol = texelFetch(
                    voxelAlbedoEmit,
                    (glassVoxel + voxelOriginMod) & 127,
                    0
                ).rgb;
                // Skip air exit faces (voxelAlbedoEmit == 0 in air, non-zero in all stained/tinted glass).
                if (max(rawCol.r, max(rawCol.g, rawCol.b)) > 0.01) {
                    vec3 glassCol = srgbToLinear(rawCol);
                    if (max(glassCol.r, max(glassCol.g, glassCol.b)) < 0.01) {
                        return vec3(0.0);
                    }
                    totalTrans *= mix(vec3(1.0), glassCol, glassTintStrength);
                    lastGlassVoxel = glassVoxel;
                    glassHits++;
                    if (max(totalTrans.r, max(totalTrans.g, totalTrans.b)) < 0.04) {
                        break;
                    }
                }
            }
        } else {
            glassHits++;
        }
        tCur = glassT + 0.01;
        if (tCur >= tMax) {
            break;
        }
    }

    return totalTrans;
}

// Overload with voxelOccupancy verification (vtype == 7u) and caller-configurable
// iteration/pane caps for callers that already bind voxelOccupancy.
vec3 rtEvalColoredGlassTransmittance(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    float glassTintStrength,
    int maxIters,
    int maxPanes
) {
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return vec3(1.0);
    }
    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    vec3 totalTrans = vec3(1.0);
    int glassHits = 0;
    ivec3 lastGlassVoxel = ivec3(-999999);

    for (int iter = 0; iter < maxIters && glassHits < maxPanes; ++iter) {
        bool hasHit = false;
        float glassT = 0.0;
        uint customIndex = 0u;
        {
            rayQueryEXT rq;
            rayQueryInitializeEXT(
                rq, tlas,
                gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                RT_MASK_GLASS, originTlas, tCur, dir, tMax
            );
            while (rayQueryProceedEXT(rq)) {}
            if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                hasHit = true;
                glassT = rayQueryGetIntersectionTEXT(rq, true);
                customIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
            }
        }
        if (!hasHit) {
            break;
        }
        if ((customIndex & RT_ENTITY_INDEX_BIT) != 0u) {
            vec3 srgb = vec3(
                float(customIndex & 0x3Fu),
                float((customIndex >> 6u) & 0x3Fu),
                float((customIndex >> 12u) & 0x3Fu)
            ) * (1.0 / 63.0);
            vec3 entColLin = srgbToLinear(srgb);
            bool denseCore = ((customIndex >> 22u) & 1u) != 0u;
            vec3 trans = denseCore
                ? (mix(vec3(1.0), entColLin, 0.68) * 0.44)
                : (mix(vec3(1.0), entColLin, 0.55) * 0.62);
            float tInnerMin = glassT + 0.02;
            float tInnerMax = min(tMax, glassT + 2.2);
            if (!denseCore && tInnerMax > tInnerMin) {
                rayQueryEXT rqInner;
                rayQueryInitializeEXT(
                    rqInner, tlas,
                    gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                    RT_MASK_GLASS, originTlas, tInnerMin, dir, tInnerMax
                );
                while (rayQueryProceedEXT(rqInner)) {}
                if (rayQueryGetIntersectionTypeEXT(rqInner, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    uint innerIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rqInner, true);
                    if ((innerIdx & RT_ENTITY_INDEX_BIT) != 0u && ((innerIdx >> 22u) & 1u) != 0u) {
                        vec3 coreSrgb = vec3(
                            float(innerIdx & 0x3Fu),
                            float((innerIdx >> 6u) & 0x3Fu),
                            float((innerIdx >> 12u) & 0x3Fu)
                        ) * (1.0 / 63.0);
                        trans *= mix(vec3(1.0), srgbToLinear(coreSrgb), 0.45) * 0.68;
                    }
                }
            }
            totalTrans *= trans;
            break;
        }

        vec3 hitWin = originWin + dir * (glassT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 glassVoxel = ivec3(floor(hitWin));
            if (glassVoxel != lastGlassVoxel) {
                ivec3 glassTc = (glassVoxel + voxelOriginMod) & 127;
                uint glassVtype = texelFetch(voxelOccupancy, glassTc, 0).r >> 28u;
                if (glassVtype == 1u || glassVtype == 4u) {
                    return vec3(0.0);
                }
                if (glassVtype == 7u) {
                    vec3 glassCol = srgbToLinear(texelFetch(voxelAlbedoEmit, glassTc, 0).rgb);
                    if (max(glassCol.r, max(glassCol.g, glassCol.b)) < 0.01) {
                        return vec3(0.0);
                    }
                    totalTrans *= mix(vec3(1.0), glassCol, glassTintStrength);
                    lastGlassVoxel = glassVoxel;
                    glassHits++;
                    if (max(totalTrans.r, max(totalTrans.g, totalTrans.b)) < 0.04) {
                        break;
                    }
                }
            }
        } else {
            glassHits++;
        }
        tCur = glassT + 0.01;
        if (tCur >= tMax) {
            break;
        }
    }

    return totalTrans;
}

// Overload with voxelOccupancy verification (vtype == 7u) for callers that already bind voxelOccupancy.
vec3 rtEvalColoredGlassTransmittance(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    float glassTintStrength
) {
    return rtEvalColoredGlassTransmittance(
        voxelOccupancy, voxelAlbedoEmit, originTlas, dir, tMin, tMax,
        voxelCamOffset, tlasCamOffset, voxelOriginMod, glassTintStrength, 6, 3);
}

// Fused single-loop closest-hit visibility & glass transmittance query:
//   - Uses TlasBuilder sbtOffset (0 = solid terrain / opaque entity, 1 = cutout/leaves, 2 = glass / translucent entity)
//     so unoccluded misses and opaque hits complete in 1 TLAS traversal instead of 2..3.
//   - Preserves exact cutoutTrans and glassTint separation for both rtTraceVisibilityTuring and rtEvalSunShadowTuring.
bool rtTraceVisibilityCombined(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    float glassTintStrength,
    bool allowCutoutAlpha,
    out vec3 outCutoutTrans,
    out vec3 outGlassTint
) {
    outCutoutTrans = vec3(1.0);
    outGlassTint = vec3(1.0);
    if (any(isnan(originTlas)) || any(isnan(dir)) || dot(dir, dir) < 1e-8 || !(tMax > max(tMin, 1e-4))) {
        return true;
    }

    uint mask = RT_MASK_SOLID | RT_MASK_LEAVES
        | (((rtFlags & RT_FLAG_HAS_ENTITIES) != 0u) ? RT_MASK_ENTITY : 0u)
        | (((rtFlags & RT_FLAG_HAS_COLORED_GLASS) != 0u) ? RT_MASK_GLASS : 0u);

    vec3 originWin = (originTlas - tlasCamOffset) + voxelCamOffset;
    float tCur = tMin;
    int glassHits = 0;
    ivec3 lastGlassVoxel = ivec3(-999999);
    bool cleared = false;

#ifdef RT_CUTOUT_ALPHA_TEST
    // Keep pixel-exact cutout/leaf alpha-testing nearby (12m local lights, 24m sun/long rays),
    // while skipping BDA+atlas fetches on vtype 1 (grass_block) and 4 (emissive),
    // and splitting [tCur, alphaEnd] non-opaque -> [alphaEnd, tMax] pure opaque for Turing RT cores.
    const float cutoutAlphaMaxDist = (tMax > 32.0) ? 24.0 : 12.0;
#endif

    for (int iter = 0; iter < 8; ++iter) {
        bool hasHit = false;
        float hitT = tMax;
        uint sbtOffset = 0u;
        uint hitCustomIndex = 0u;

#ifdef RT_CUTOUT_ALPHA_TEST
        if (allowCutoutAlpha && tCur < cutoutAlphaMaxDist) {
            float alphaEnd = min(tMax, cutoutAlphaMaxDist);
            {
                rayQueryEXT rq;
                rayQueryInitializeEXT(
                    rq, tlas,
                    gl_RayFlagsCullBackFacingTrianglesEXT,
                    mask, originTlas, tCur, dir, alphaEnd
                );
                while (rayQueryProceedEXT(rq)) {
                    if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                        uint cIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                        if (!rtIsValidTerrainCustomIndex(cIdx)
                                || ((cIdx >> RT_TERRAIN_LAYER_SHIFT) & RT_TERRAIN_LAYER_MASK) != 1u) {
                            rayQueryConfirmIntersectionEXT(rq);
                            continue;
                        }
                        // Check L1-resident voxelOccupancy BEFORE BDA/atlas fetches:
                        // vtype 1 (solid grass_block) and 4 (emissive) never need per-texel alpha.
                        float candT = rayQueryGetIntersectionTEXT(rq, false);
                        vec3 candWin = originWin + dir * (candT + 0.001);
                        if (all(greaterThanEqual(candWin, vec3(0.0))) && all(lessThan(candWin, vec3(128.0)))) {
                            uint candVType = texelFetch(voxelOccupancy, (ivec3(floor(candWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                            if (candVType == 1u || candVType == 4u) {
                                rayQueryConfirmIntersectionEXT(rq);
                                continue;
                            }
                            if (candVType == 0u) {
                                vec3 candBackWin = originWin + dir * max(candT - 0.001, tCur);
                                if (all(greaterThanEqual(candBackWin, vec3(0.0))) && all(lessThan(candBackWin, vec3(128.0)))) {
                                    uint candBackType = texelFetch(voxelOccupancy, (ivec3(floor(candBackWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                                    if (candBackType == 1u || candBackType == 4u) {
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
                        uint gIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
                        if (gIdx == 0u && uint(meta.secOrigin.w) != meta.addrAndMeta.z) {
                            // 2-geometry LAYER_CUTOUT split: geom 0 is opaque cutout geometry (grass_block);
                            // skip BDA/blockAtlas fetch while preserving all-alpha single-geom sections (secOrigin.w == firstVert).
                            rayQueryConfirmIntersectionEXT(rq);
                            continue;
                        }
                        uint pIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                        vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                        vec2 uv = rtInterpolateVertexUv(meta, gIdx, pIdx, b);
                        if (textureLod(blockAtlas, uv, 0.0).a >= 0.5) {
                            rayQueryConfirmIntersectionEXT(rq);
                        }
                    }
                }
                if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    hasHit = true;
                    hitT = rayQueryGetIntersectionTEXT(rq, true);
                    sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
                    hitCustomIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
                }
            }
            if (!hasHit && alphaEnd < tMax) {
                rayQueryEXT rqFar;
                rayQueryInitializeEXT(
                    rqFar, tlas,
                    gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                    mask, originTlas, alphaEnd, dir, tMax
                );
                while (rayQueryProceedEXT(rqFar)) {}
                if (rayQueryGetIntersectionTypeEXT(rqFar, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                    hasHit = true;
                    hitT = rayQueryGetIntersectionTEXT(rqFar, true);
                    sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rqFar, true);
                    hitCustomIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rqFar, true);
                }
            }
        } else {
            rayQueryEXT rq;
            rayQueryInitializeEXT(
                rq, tlas,
                gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                mask, originTlas, tCur, dir, tMax
            );
            while (rayQueryProceedEXT(rq)) {}
            if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                hasHit = true;
                hitT = rayQueryGetIntersectionTEXT(rq, true);
                sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
                hitCustomIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
            }
        }
#else
        {
            rayQueryEXT rq;
            rayQueryInitializeEXT(
                rq, tlas,
                gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                mask, originTlas, tCur, dir, tMax
            );
            while (rayQueryProceedEXT(rq)) {}
            if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                hasHit = true;
                hitT = rayQueryGetIntersectionTEXT(rq, true);
                sbtOffset = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
                hitCustomIndex = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
            }
        }
#endif
        if (!hasHit) {
            cleared = true;
            break;
        }

        // sbtOffset == 0u: SOLID terrain or OPAQUE entity -> immediate hard occlusion (1 traversal).
        if (sbtOffset == 0u) {
            outCutoutTrans = vec3(0.0);
            return false;
        }

        // sbtOffset == 2u: Colored glass terrain or translucent entity (e.g. Slime).
        // Allow up to 3 stacked stained-glass hits (multiplicative Beer-Lambert tinting),
        // skipping same-voxel exit faces and non-glass air exits to avoid double-tinting.
        if (sbtOffset == 2u) {
            uint customIndex = hitCustomIndex;
            if ((customIndex & RT_ENTITY_INDEX_BIT) != 0u) {
                vec3 srgb = vec3(
                    float(customIndex & 0x3Fu),
                    float((customIndex >> 6u) & 0x3Fu),
                    float((customIndex >> 12u) & 0x3Fu)
                ) * (1.0 / 63.0);
                vec3 entColLin = srgbToLinear(srgb);
                bool denseCore = ((customIndex >> 22u) & 1u) != 0u;
                vec3 entTrans = denseCore
                    ? (mix(vec3(1.0), entColLin, 0.68) * 0.44)
                    : (mix(vec3(1.0), entColLin, 0.55) * 0.62);
                float tInnerMin = hitT + 0.02;
                float tInnerMax = min(tMax, hitT + 2.2);
                if (!denseCore && tInnerMax > tInnerMin) {
                    rayQueryEXT rqInner;
                    rayQueryInitializeEXT(
                        rqInner, tlas,
                        gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT,
                        RT_MASK_GLASS, originTlas, tInnerMin, dir, tInnerMax
                    );
                    while (rayQueryProceedEXT(rqInner)) {}
                    if (rayQueryGetIntersectionTypeEXT(rqInner, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
                        uint innerIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rqInner, true);
                        if ((innerIdx & RT_ENTITY_INDEX_BIT) != 0u && ((innerIdx >> 22u) & 1u) != 0u) {
                            vec3 coreSrgb = vec3(
                                float(innerIdx & 0x3Fu),
                                float((innerIdx >> 6u) & 0x3Fu),
                                float((innerIdx >> 12u) & 0x3Fu)
                            ) * (1.0 / 63.0);
                            entTrans *= mix(vec3(1.0), srgbToLinear(coreSrgb), 0.45) * 0.68;
                        }
                    }
                }
                outGlassTint *= entTrans;
                // Closed translucent entity OBBs (Slimes) handle outer+inner shell in one shot; clear mask to avoid exit-face double-tint.
                glassHits = 3;
            } else {
                vec3 hitWinGlass = originWin + dir * (hitT + 0.001);
                if (all(greaterThanEqual(hitWinGlass, vec3(0.0))) && all(lessThan(hitWinGlass, vec3(128.0)))) {
                    ivec3 glassVoxel = ivec3(floor(hitWinGlass));
                    if (glassVoxel != lastGlassVoxel) {
                        ivec3 glassTc = (glassVoxel + voxelOriginMod) & 127;
                        uint glassVtype = texelFetch(voxelOccupancy, glassTc, 0).r >> 28u;
                        if (glassVtype == 1u || glassVtype == 4u) {
                            outCutoutTrans = vec3(0.0);
                            outGlassTint = vec3(0.0);
                            return false;
                        }
                        if (glassVtype == 7u) {
                            vec3 glassCol = srgbToLinear(texelFetch(voxelAlbedoEmit, glassTc, 0).rgb);
                            if (max(glassCol.r, max(glassCol.g, glassCol.b)) < 0.01) {
                                outCutoutTrans = vec3(0.0);
                                outGlassTint = vec3(0.0);
                                return false;
                            }
                            outGlassTint *= mix(vec3(1.0), glassCol, glassTintStrength);
                            lastGlassVoxel = glassVoxel;
                            glassHits++;
                        }
                    }
                } else {
                    glassHits++;
                }
            }
            if (max(outGlassTint.r, max(outGlassTint.g, outGlassTint.b)) < 0.04) {
                outCutoutTrans = vec3(0.0);
                return false;
            }
            if (glassHits >= 3) {
                mask &= ~RT_MASK_GLASS;
            }
            tCur = hitT + 0.01;
            if (tCur >= tMax) {
                cleared = true;
                break;
            }
            continue;
        }

        // sbtOffset == 1u: CUTOUT/LEAVES terrain -> alpha-tested within cutoutAlphaMaxDist (when RT_CUTOUT_ALPHA_TEST is enabled),
        // falling back to voxelOccupancy classification beyond cutoutAlphaMaxDist or for dappled leaves.
        vec3 hitWin = originWin + dir * (hitT + 0.001);
        if (all(greaterThanEqual(hitWin, vec3(0.0))) && all(lessThan(hitWin, vec3(128.0)))) {
            ivec3 vCoord = ivec3(floor(hitWin));
            ivec3 tc = (vCoord + voxelOriginMod) & 127;
            uint occ = texelFetch(voxelOccupancy, tc, 0).r;
            uint vtype = occ >> 28u;
#ifdef RT_CUTOUT_ALPHA_TEST
            if (allowCutoutAlpha && hitT < cutoutAlphaMaxDist) {
                uint effType = vtype;
                if (effType == 0u) {
                    vec3 backWinA = originWin + dir * max(hitT - 0.001, tCur);
                    if (all(greaterThanEqual(backWinA, vec3(0.0))) && all(lessThan(backWinA, vec3(128.0)))) {
                        uint backTypeA = texelFetch(voxelOccupancy, (ivec3(floor(backWinA)) + voxelOriginMod) & 127, 0).r >> 28u;
                        if (backTypeA == 7u) {
                            effType = 7u;
                        }
                    }
                }
                if (effType != 7u) {
                    // Opaque alpha-tested leaf/cutout texel (leaves, iron bars, sunflower, cobweb, doors, trapdoors, grates, etc.).
                    outCutoutTrans = vec3(0.0);
                    return false;
                }
            }
#endif
            if (vtype == 1u || vtype == 4u || vtype == 5u || vtype == 8u) {
                outCutoutTrans = vec3(0.0);
                return false;
            }
            if (vtype == 0u || vtype == 3u) {
                vec3 backWin = originWin + dir * max(hitT - 0.001, tCur);
                if (all(greaterThanEqual(backWin, vec3(0.0))) && all(lessThan(backWin, vec3(128.0)))) {
                    uint backType = texelFetch(voxelOccupancy, (ivec3(floor(backWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (backType == 1u || backType == 4u || backType == 5u || backType == 8u) {
                        outCutoutTrans = vec3(0.0);
                        return false;
                    }
                }
            }
            if (vtype == 0u) {
                tCur = hitT + 0.004;
            } else {
                if (vtype == 2u) {
                    outCutoutTrans *= 0.45;
                    if (max(outCutoutTrans.r, max(outCutoutTrans.g, outCutoutTrans.b)) < 0.04) {
                        outCutoutTrans = vec3(0.0);
                        return false;
                    }
                } else if (vtype == 7u) {
                    vec3 glassCol = srgbToLinear(texelFetch(voxelAlbedoEmit, tc, 0).rgb);
                    if (max(glassCol.r, max(glassCol.g, glassCol.b)) < 0.01) {
                        outCutoutTrans = vec3(0.0);
                        return false;
                    }
                    outCutoutTrans *= mix(vec3(1.0), glassCol, 0.82);
                    if (max(outCutoutTrans.r, max(outCutoutTrans.g, outCutoutTrans.b)) < 0.04) {
                        outCutoutTrans = vec3(0.0);
                        return false;
                    }
                }
                vec3 nextPlane = vec3(vCoord) + vec3(greaterThanEqual(dir, vec3(0.0)));
                float tx = (abs(dir.x) > 1e-6) ? ((nextPlane.x - hitWin.x) / dir.x) : 1e6;
                float ty = (abs(dir.y) > 1e-6) ? ((nextPlane.y - hitWin.y) / dir.y) : 1e6;
                float tz = (abs(dir.z) > 1e-6) ? ((nextPlane.z - hitWin.z) / dir.z) : 1e6;
                float tExit = max(min(tx, min(ty, tz)), 0.0);
                float tStepPast = hitT + 0.001 + tExit + 0.001;
                if (tStepPast >= tMax) {
                    cleared = true;
                    break;
                }
                vec3 nextWin = originWin + dir * tStepPast;
                if (all(greaterThanEqual(nextWin, vec3(0.0))) && all(lessThan(nextWin, vec3(128.0)))) {
                    uint nextType = texelFetch(voxelOccupancy, (ivec3(floor(nextWin)) + voxelOriginMod) & 127, 0).r >> 28u;
                    if (nextType == 1u || nextType == 4u) {
                        outCutoutTrans = vec3(0.0);
                        return false;
                    } else if (nextType == 0u) {
                        tCur = tStepPast;
                    } else {
                        tCur = hitT + 0.001 + max(tExit - 0.002, 0.001);
                    }
                } else {
                    tCur = tStepPast;
                }
            }
        } else {
            outCutoutTrans *= 0.45;
            if (max(outCutoutTrans.r, max(outCutoutTrans.g, outCutoutTrans.b)) < 0.04) {
                outCutoutTrans = vec3(0.0);
                return false;
            }
            tCur = hitT + 0.55;
        }
        if (tCur >= tMax) {
            cleared = true;
            break;
        }
    }

    if (!cleared) {
        outCutoutTrans = vec3(0.0);
        return false;
    }
    return true;
}

// Backwards-compatible overload defaulting allowCutoutAlpha = true.
bool rtTraceVisibilityCombined(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    float glassTintStrength,
    out vec3 outCutoutTrans,
    out vec3 outGlassTint
) {
    return rtTraceVisibilityCombined(
        voxelOccupancy, voxelAlbedoEmit, originTlas, dir, tMin, tMax, rtFlags,
        voxelCamOffset, tlasCamOffset, voxelOriginMod, glassTintStrength, true,
        outCutoutTrans, outGlassTint);
}

// Fused visibility query matching voxel DDA attenuation semantics in 1 TLAS traversal for misses/opaque hits.
vec3 rtTraceVisibilityTuring(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    bool allowCutoutAlpha
) {
    vec3 cutoutTrans;
    vec3 glassTint;
    if (!rtTraceVisibilityCombined(
            voxelOccupancy, voxelAlbedoEmit, originTlas, dir, tMin, tMax, rtFlags,
            voxelCamOffset, tlasCamOffset, voxelOriginMod, 0.82, allowCutoutAlpha, cutoutTrans, glassTint)) {
        return vec3(0.0);
    }
    return cutoutTrans * glassTint;
}

vec3 rtTraceVisibilityTuring(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 originTlas,
    vec3 dir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    return rtTraceVisibilityTuring(
        voxelOccupancy, voxelAlbedoEmit, originTlas, dir, tMin, tMax, rtFlags,
        voxelCamOffset, tlasCamOffset, voxelOriginMod, true);
}

// Single closest-hit stained-glass / translucent-entity tint lookup along the sun ray.
vec3 rtEvalGlassSunTint(
    sampler3D voxelAlbedoEmit,
    vec3 origTlas,
    vec3 sunDir,
    float tMin,
    float tMax,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod
) {
    return rtEvalColoredGlassTransmittance(
        voxelAlbedoEmit, origTlas, sunDir, tMin, tMax,
        voxelCamOffset, tlasCamOffset, voxelOriginMod, 0.85);
}

// Fused sun shadow query (replaces far CSM and ColoredShadowMap; full sun replaces near CSM too)
// in 1 TLAS traversal for misses and opaque hits.
float rtEvalSunShadowTuring(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 origTlas,
    vec3 sunDir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    bool allowCutoutAlpha,
    out vec3 outColorTint
) {
    outColorTint = vec3(1.0);
    vec3 cutoutTrans;
    vec3 glassTint;
    if (!rtTraceVisibilityCombined(
            voxelOccupancy, voxelAlbedoEmit, origTlas, sunDir, tMin, tMax, rtFlags,
            voxelCamOffset, tlasCamOffset, voxelOriginMod, 0.85, allowCutoutAlpha, cutoutTrans, glassTint)) {
        return 0.0;
    }
    float vis = max(cutoutTrans.r, max(cutoutTrans.g, cutoutTrans.b));
    if (vis <= 0.0) {
        return 0.0;
    }
    outColorTint = (cutoutTrans / vis) * glassTint;
    return vis;
}

float rtEvalSunShadowTuring(
    usampler3D voxelOccupancy,
    sampler3D voxelAlbedoEmit,
    vec3 origTlas,
    vec3 sunDir,
    float tMin,
    float tMax,
    uint rtFlags,
    vec3 voxelCamOffset,
    vec3 tlasCamOffset,
    ivec3 voxelOriginMod,
    out vec3 outColorTint
) {
    return rtEvalSunShadowTuring(
        voxelOccupancy, voxelAlbedoEmit, origTlas, sunDir, tMin, tMax, rtFlags,
        voxelCamOffset, tlasCamOffset, voxelOriginMod, true, outColorTint);
}

#endif // defined(HYBRID_USE_RT) && HYBRID_USE_RT

#endif // HYBRID_RT_COMMON_GLSL