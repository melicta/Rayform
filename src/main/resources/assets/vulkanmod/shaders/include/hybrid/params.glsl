#ifndef HYBRID_PARAMS_GLSL
#define HYBRID_PARAMS_GLSL

// Canonical std430 SSBO parameter block field definitions.
// Keep byte offsets in lockstep with the Java manager PARAMS_BYTES constants.

// DirectLightManager.PARAMS_BYTES = 544
// entityShadowMask: xy = 64-bit 8x8 near-CSM opaque entity mask,
//                   z  = restirFlags (bit0=staticIdsValid, bit1=regirActive, bit2=sigmaHistValid, bits8..15=dynLightCount),
//                   w  = floatBitsToUint(celestialAngularRadiusRad)
// glassSphere:      xyz = TLAS-space colored-glass bounding sphere center, w = radius (<0 unbounded, 0 none, >0 tight)
#define HYBRID_DIRECT_LIGHT_PARAMS_FIELDS \
    mat4 invCurrMVP; \
    mat4 shadowVP; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 cameraDeltaAndLightCnt; \
    vec4 voxelCamOffset; \
    vec4 lightGridCamOffset; \
    ivec4 voxelOriginMod; \
    ivec4 lightGridOriginCell; \
    ivec4 renderSize; \
    ivec4 prevLightGridOriginDelta; \
    mat4 shadowVP_far; \
    vec4 farShadowCamOffset; \
    vec4 tlasCamOffset; \
    mat4 cloudShadowVP; \
    vec4 cloudShadowBounds; \
    mat4 currJitteredVP; \
    uvec4 entityShadowMask; \
    vec4 glassSphere;

// GiManager.PARAMS_BYTES = 368
#define HYBRID_GI_PARAMS_FIELDS \
    mat4 invCurrMVP; \
    mat4 currJitteredVP; \
    mat4 shadowVP; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 voxelCamOffset; \
    vec4 lightGridCamOffset; \
    vec4 worldPhase; \
    ivec4 voxelOriginMod; \
    ivec4 lightGridOriginCell; \
    ivec4 renderAndGiSize; \
    ivec4 originSecDelta; \
    vec4 tlasCamOffset; \
    ivec4 tlasAnchorBlock;

// GiManager.PREFILTER_PARAMS_BYTES = 32
#define HYBRID_GI_PREFILTER_PARAMS_FIELDS \
    ivec4 renderAndGiSize; \
    ivec4 flags;

// VolumetricManager.PARAMS_BYTES = 544
// fogParams: x = FROXEL_FAR, y = volumetricRaysIntensity [0..3], z = coldBiomeWeight [0..1], w = isUnderwater
#define HYBRID_VOLUMETRIC_PARAMS_FIELDS \
    mat4 invCurrMVP; \
    mat4 prevUnjitteredVP; \
    mat4 shadowVP; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 camWorldPosAndTime; \
    vec4 lightGridCamOffset; \
    vec4 cameraDeltaAndNear; \
    vec4 fogParams; \
    ivec4 lightGridOriginCell; \
    ivec4 renderAndGiSize; \
    ivec4 froxelSize; \
    vec4 voxelCamOffset; \
    ivec4 voxelOriginMod; \
    ivec4 blockFogCamCell; \
    vec4 blockFogAnchor; \
    vec4 blockFogFrac; \
    vec4 blockFogParams; \
    vec4 envFogColorAndStrength; \
    mat4 shadowVP_far; \
    vec4 farShadowCamOffset; \
    vec4 tlasCamOffset;

// SvgfDenoiserManager.PARAMS_BYTES = 128
#define HYBRID_SVGF_PARAMS_FIELDS \
    ivec4 renderAndGiSize; \
    ivec4 flags; \
    vec4 cameraDelta; \
    mat4 invCurrMVP; \
    vec4 jitterDelta;

// UpscalerManager.PARAMS_BYTES = 48
#define HYBRID_UPSCALER_PARAMS_FIELDS \
    ivec4 displayAndRenderSize; \
    vec4 exposureParams; \
    ivec4 swapchainFlags;

// RtSpecularManager.PARAMS_BYTES = 400
#define HYBRID_SPECULAR_PARAMS_FIELDS \
    mat4 invCurrMVP; \
    mat4 currJitteredVP; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 voxelCamOffset; \
    vec4 lightGridCamOffset; \
    vec4 tlasCamOffset; \
    vec4 camWorldPosAndTime; \
    ivec4 voxelOriginMod; \
    ivec4 lightGridOriginCell; \
    ivec4 renderAndHalfSize; \
    vec4 jitterDeltaAndEnv; \
    mat4 prevUnjitteredVP; \
    ivec4 hizSizeAndFlags; \
    vec4 cameraDeltaAndPad; \
    ivec4 tlasAnchorBlock;

// SharcRadianceCache.PARAMS_BYTES = 272
#define HYBRID_SHARC_PARAMS_FIELDS \
    mat4 invCurrMVP; \
    mat4 shadowVP; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 voxelCamOffset; \
    vec4 lightGridCamOffset; \
    vec4 tlasCamOffset; \
    ivec4 voxelOriginMod; \
    ivec4 lightGridOriginCell; \
    ivec4 renderSize; \
    ivec4 tlasAnchorBlock;

// RainParticleManager.PARAMS_BYTES = 624
#define HYBRID_RAIN_PARAMS_FIELDS \
    mat4 currJitteredVP; \
    mat4 shadowVP; \
    vec4 camWorldPosAndTime; \
    vec4 camDeltaAndDt; \
    vec4 camVelAndShutter; \
    vec4 eyeCamRelAndFov; \
    vec4 camRightAndNear; \
    vec4 camForwardAndRain; \
    vec4 windBaseAndStorm; \
    vec4 weatherRatesAndTurb; \
    vec4 sunDirAndElev; \
    vec4 sunColorAndIntensity; \
    vec4 voxelCamOffset; \
    vec4 lightGridCamOffset; \
    vec4 envFogColorAndStrength; \
    ivec4 voxelOriginMod; \
    ivec4 lightGridOriginCell; \
    ivec4 heightmapOriginAndSize; \
    ivec4 renderAndPoolSize; \
    ivec4 flagsAndFrame; \
    mat4 shadowVP_far; \
    vec4 farShadowCamOffset; \
    vec4 tlasCamOffset; \
    mat4 currUnjitteredVP; \
    vec4 displaySizeAndJitter; \
    vec4 blockFogAnchorAndCalib; \
    ivec4 tlasAnchorBlock;

// AtmosphereManager.PARAMS_BYTES = 512
#define HYBRID_ATMOSPHERE_PARAMS_FIELDS \
    mat4 invCurrUnjitteredVP; \
    mat4 currUnjitteredVP; \
    mat4 prevUnjitteredVP; \
    mat4 cloudShadowVP; \
    vec4 visualSunDirAndElev; \
    vec4 visualMoonDirAndPhase; \
    vec4 moonRightAndScale; \
    vec4 moonUpAndSunRadius; \
    vec4 moonSunLightDirAndInt; \
    vec4 sunRadianceAndTurb; \
    vec4 moonRadianceAndEarth; \
    vec4 camWorldPosAndTime; \
    vec4 groundAlbedoAndPlanetH; \
    vec4 weatherGlobal; \
    vec4 cloudShadowBounds; \
    vec4 lightning0; \
    vec4 lightning1; \
    vec4 lightning2; \
    vec4 lightning3; \
    ivec4 atmoFlagsAndFrame;

// WeatherSimulationManager.PARAMS_BYTES = 256
#define HYBRID_WEATHER_PARAMS_FIELDS \
    vec4 simTimeAndDt; \
    vec4 camCloudPosAndScale; \
    vec4 windL0AndL1XZ; \
    vec4 windL2AndCongestusXZ; \
    vec4 advectL0AndL1XZ; \
    vec4 advectL2AndCongestusXZ; \
    vec4 weatherAxesAndDay; \
    vec4 l0CoverageAndBlend; \
    vec4 l0DetailAndSharp; \
    vec4 l0OpticsAndShadow; \
    vec4 l1Params; \
    vec4 highCloudAmounts; \
    vec4 windBaseAndStorm; \
    vec4 layerRadiiM; \
    vec4 highRadiiM; \
    ivec4 weatherFlagsAndFrame;

// LightGridManager.REGIR_PARAMS_BYTES = 64
#define HYBRID_REGIR_PARAMS_FIELDS \
    ivec4 gridOriginCellAndLightCnt; \
    ivec4 bvhRootAndFrame; \
    vec4 camOffsetAndDynCnt; \
    ivec4 l1OriginBlockAndPad;

#endif
