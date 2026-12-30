#version 460
#extension GL_GOOGLE_include_directive : enable

#include "hybrid/terrain_vertex.glsl"

layout (binding = 0) uniform UB0 {
    mat4 MVP;
    mat4 CurrUnjitteredVP;
    mat4 PrevUnjitteredVP;
    vec3 CameraDelta;
    int CurrentTime;
};

layout (binding = 2) uniform SectionData {
    ivec4 SectionOffsets[128];
    vec4 SectionFadeFactors[128];
};

layout (push_constant) uniform pushConstant {
    vec3 ModelOffset;
};

layout (location = 0) in ivec4 Position;
layout (location = 1) in uvec2 UV0;
layout (location = 2) in uint PackedColor;
layout (location = 3) in uint PackedAttr;

layout (location = 0) out vec4 vertexColor;
layout (location = 1) out vec2 texCoord0;
layout (location = 2) out vec3 worldNormal;
layout (location = 3) out vec2 currUnjitUVClip;
layout (location = 4) out vec3 prevUnjitUVClip;
layout (location = 5) out flat uint materialAttr;
layout (location = 6) out float skyLightNorm;
layout (location = 7) out flat float fadeFactor;

void main() {
    const vec3 pos = getTerrainVertexPosition(
        Position.xyz,
        SectionOffsets[gl_InstanceIndex >> 2][gl_InstanceIndex & 3],
        ModelOffset
    );

    // Jittered clip position for Halton subpixel G-Buffer rasterization
    vec4 clipPos = MVP * vec4(pos, 1.0);
    gl_Position = clipPos;

    // Derive unjittered UV-scaled clip coords directly from MVP - CurrUnjitteredVP (uniform across
    // the draw call, eliminating a full mat4*vec4 per vertex; currUV = currUnjitUVClip * gl_FragCoord.w).
    vec4 wRow = vec4(CurrUnjitteredVP[0][3], CurrUnjitteredVP[1][3], CurrUnjitteredVP[2][3], CurrUnjitteredVP[3][3]);
    vec4 dRowX = vec4(MVP[0][0] - CurrUnjitteredVP[0][0], MVP[1][0] - CurrUnjitteredVP[1][0],
                      MVP[2][0] - CurrUnjitteredVP[2][0], MVP[3][0] - CurrUnjitteredVP[3][0]);
    vec4 dRowY = vec4(MVP[0][1] - CurrUnjitteredVP[0][1], MVP[1][1] - CurrUnjitteredVP[1][1],
                      MVP[2][1] - CurrUnjitteredVP[2][1], MVP[3][1] - CurrUnjitteredVP[3][1]);
    float wDenom = dot(wRow, wRow);
    vec2 ndcJitter = (wDenom > 1e-8) ? (vec2(dot(dRowX, wRow), dot(dRowY, wRow)) / wDenom) : vec2(0.0);
    vec2 currUnjitXY = fma(-ndcJitter, vec2(clipPos.w), clipPos.xy);
    float halfCurrW = 0.5 * clipPos.w;
    currUnjitUVClip = vec2(fma(0.5, currUnjitXY.x, halfCurrW), fma(-0.5, currUnjitXY.y, halfCurrW));

    // Previous unjittered UV-scaled clip position (xy = uv*w, z = w) for motion vector derivation
    vec4 prevClip = PrevUnjitteredVP * vec4(pos + CameraDelta, 1.0);
    float halfPrevW = 0.5 * prevClip.w;
    prevUnjitUVClip = vec3(fma(0.5, prevClip.x, halfPrevW), fma(-0.5, prevClip.y, halfPrevW), prevClip.w);

    vertexColor = unpackUnorm4x8(PackedColor);
    texCoord0 = vec2(UV0) * HYBRID_UV_INV;

    vec3 decodedNormal = unpackSnorm4x8(PackedAttr).xyz;
    float normalLen = length(decodedNormal);
    worldNormal = normalLen > 0.001 ? (decodedNormal / normalLen) : vec3(0.0, 1.0, 0.0);

    materialAttr = (PackedAttr >> 24) & 0xFFu;
    skyLightNorm = unpackTerrainSkyLight(Position.a);
    fadeFactor = SectionFadeFactors[gl_InstanceIndex >> 2][gl_InstanceIndex & 3];
}
