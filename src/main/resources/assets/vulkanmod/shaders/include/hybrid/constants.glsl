#ifndef HYBRID_CONSTANTS_GLSL
#define HYBRID_CONSTANTS_GLSL

const uint GBUF_MAT_SKY           = 0u;
const uint GBUF_MAT_SOLID         = 1u;
const uint GBUF_MAT_LEAVES        = 2u;
const uint GBUF_MAT_WATER         = 3u;
const uint GBUF_MAT_EMISSIVE      = 4u;
const uint GBUF_MAT_FOLIAGE       = 5u;
const uint GBUF_MAT_ENTITY        = 8u;
const uint GBUF_MAT_ENTITY_METAL  = 9u;
const uint GBUF_MAT_POLISHED      = 11u;
const uint GBUF_MAT_PARTICLE      = 14u;
const uint GBUF_MAT_METAL         = 15u;

const uint VTYPE_AIR              = 0u;
const uint VTYPE_SOLID            = 1u;
const uint VTYPE_LEAVES           = 2u;
const uint VTYPE_TRANSPARENT      = 3u;
const uint VTYPE_EMISSIVE         = 4u;
const uint VTYPE_PARTIAL_SOLID    = 5u;
const uint VTYPE_PARTIAL_EMISSIVE = 6u;
const uint VTYPE_COLORED_GLASS    = 7u;
const uint VTYPE_PARTIAL_OCTANT   = 8u;

const int VOXEL_VOLUME_DIM        = 128;
const int VOXEL_VOLUME_MASK       = 127;
const int VOXEL_SUPERMASK_DIM     = 32;
const int VOXEL_SUPERMASK_MASK    = 31;
const int LIGHT_GRID_XZ           = 64;
const int LIGHT_GRID_Y            = 32;
const uint MAX_DYN_LIGHTS         = 32u;
const uint SHARC_TABLE_CAPACITY   = 524288u;
const float FROXEL_NEAR_M         = 0.5;
const float FROXEL_FAR_M          = 320.0;
const float AP_MAX_DIST_M         = 2048.0;
const int SHADOW_FAR_RES          = 2048;

#endif
