# AGENTS.md — VulkanMod Hybrid Path Tracer Guardrails

> Read first before editing lighting, shaders, Vulkan barriers, formats, or native upscaler code.
> Deep reference: [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md).
> Rules & skills: `.agents/rules/` (`agent-workflow.md`, `vulkanmod-standards.md`, `vulkan-shader-rt-pitfalls.md`); `.agents/skills/` (`hybrid-shader-verification`, `multi-agent-perf-audit`).

## 1. Repo Scope & Hard Rules

- **Project:** VulkanMod fork for **MC `1.21.11`**, branch `hybrid-path-tracer` (hybrid ON by default, live-toggleable).
- **Perf target:** `70+ FPS @ 3440×1440` RTX 2070 Super (`0.5×` → `1720×720` internal).
- **Upscalers:** Pure-FOSS AMD FSR 3.1.4 (`libvulkanmod_upscaler.so`/`vulkanmod_upscaler.dll`, default); optional external DLSS plugin (`libvulkanmod_dlss_plugin.so`/`vulkanmod_dlss_plugin.dll`, `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON`, **never** in JAR; discovered in `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`).
- **Hard constraints:**
  - **NEVER** edit sibling `Radiante/` (read-only) or delete `native/upscaler/build/`.
  - **NEVER** run two `./gradlew runClient` concurrently (`run/` lock & GPU contention).
  - **ALWAYS** GPG-sign commits (`git commit -S`, `commit.gpgsign=true`; never `--no-gpg-sign`).
  - **NEVER** break Overworld (`dimMode == 0`) **0% cave light-leak invariant** (`benchScene=cave_leak`).
  - CLI `-Dvulkanmod.hybrid.*` overrides `vulkanmod_settings.json` (`Options -> Path Tracing`).

## 2. Lighting Pipeline & Zero-Cost Performance Guardrails

```text
2-Cascade Amortized D16_UNORM CSM (2048² hybrid / 4096² RT-OFF near + 2048² far /4f + cond. 1024² colored; shadow_proxy.vsh, shadow_terrain_solid.vsh)
→ MrtGbuffer (1720×720: gAlbedo, gNormalMat[0/1], gMotion [+STORAGE], gEmissive, gDepth)
→ Pre-WinA 1a (ATMO_LUTS): dirty trans/atmo_multiscat.comp → atmo_irradiance.comp; atmo_skyview.comp
→ Pre-WinA 1b (ATMO_LUTS): cloud_prep.comp (512² cloudCoverageMap + beerShadowMap) | atmo_env_oct.comp (skyCloudEnvLUT→GENERAL)
→ Window A (1 batched pre-barrier: AS_BUILD→COMPUTE|FRAGMENT + skyCloudEnvLUT readInFragment=true + prior ResetEvent2; NO intra-window barriers):
    restir_di_temporal | froxel_inject | block_fog_volume_update | sharc_update | cloud_raymarch | atmo_aerial_lut | hiz_build_p1 + spec_tile_classify
    → SetEvent2(winAEvent) → irc_update.comp (overlaps WinA tail + WinB!)
→ Window B (WaitEvents2(winAEvent) split-barrier; ircVolume stays GENERAL):
    direct_lighting | froxel_raymarch | block_fog_march | cloud_temporal_resolve | sharc_resolve | hiz_build_p2
→ Post-WinB barrier (readInFragment=true: ircVolume, froxelAccum, aerialPerspectiveLUT, outCloud, outCloudMeta)
→ diffuse_gi_dda (half) → gi_prefilter (half) → svgf_temporal → 3× svgf_atrous (step=1,2,4; 1 pipeline)
→ rt_specular_half → 3-pass specular_denoise → volumetric_composite (hdrColor + reactive .a + depthR32f + sky/cloud gMotion)
→ TranslucentPassManager (1-pass dual-src / premult fallback → hdrColor; VTextureSelector 0..15/24)
→ ForwardEntityPassManager (blended/emissive entities, overlays, glint, signs, particles → hdrColor+gDepth, sig==3)
→ UpscalerManager (extract_reactive R8 + FSR3/DLSS/upscale_fallback → 3440×1440)
→ RainParticleManager (PrecipitationHeightmapCache + rain_sim + rain_streak/rain_splash_* indirect → upscaledHdr)
→ Native-Res 1st-Person Hand (renderItemInHand → upscaledHdr+handDepth, sig==3)
→ PostProcessManager (5-pass Bloom via 2 pipelines + exposure_adapt + tonemap_present) + HUD
```

- **Window A/B overlap (`HybridWorldRenderer.java`):**
  - Reset `winAEvents[frame]` (`DEVICE_ONLY_BIT`) via `vkCmdResetEvent2KHR` **before** WinA pre-barrier (merges `AS_BUILD→COMPUTE|FRAGMENT` via `consumePendingAsReadBarrier()`).
  - Dispatch `irc_update.comp` right **after** `vkCmdSetEvent2KHR(winAEvent)` (`ircVolume` in `GENERAL`); `vkCmdWaitEvents2KHR(winAEvent)` (identical `VkDependencyInfoKHR`) starts WinB without draining `irc_update.comp`.
  - `atmo_env_oct.comp` leaves `skyCloudEnvLUT` in `GENERAL` for WinA pre-barrier (`readInFragment=true`, not Post-WinB). `diffuse_gi_dda.comp` reads `sunIrradiance`, `blockIrradiance`, `ircVolume`, `skyCloudEnvLUT`.
  - Post-WinB barrier **MUST** set `readInFragment=true` for `ircVolume`, `froxelAccum`, `aerialPerspectiveLUT`, `outCloud`, `outCloudMeta` (`TranslucentPassManager`). WAR barriers (`VulkanImage.srcStageForLayout`, `LightGridManager`, `ShadowMap`) **MUST** include `VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR` (`rain_streak.vsh`).
  - `cloud_halfres.comp` is deleted (`cloud_raymarch` + `cloud_temporal_resolve`). **NO** intra-WinA/WinB barriers or reordering (`-19%..-26%` GPU gain).
- **Frame pacing, stutter & RT AS:**
  - `Renderer.beginFrame()`: Reflex JIT (`-Dvulkanmod.lowLatencyPacing=false`) + post-fence `glfwPollEvents()` **before** `vkAcquireNextImageKHR` (never after).
  - `UploadManager.submitUploads(!useRtAsyncBuild())` GPU semaphores; `StagingBuffers.rotateOverflow()` rotates 64 MiB buffers (no `flushCmds()`); `SwapChain` prefers `FIFO_RELAXED` on VSync; `SectionGraph.scheduleRebuilds()` (`16` sec/`1.8 ms`/f); `AreaBuffer` `+50%` (cap `16 MiB`); `VkCommandEncoder` 2-slot `VkRenderPass` pool; `PipelineState` `SCRATCH_STATE`.
  - `SectionBlasPool`: gates builds & `blasChangeGen` to `RT_RADIUS_CHUNKS+1`, `32 MiB` pages (VMA `preferredLargeHeapBlockSize`), batched compaction (`max(2,framesNum)`), `4096`-slot async destroy ring.
  - `TlasBuilder`: caches terrain prefix/slot; pads entity tails with **active degenerate** instances (`entityBoxBlasDevAddr`, `mask=0`, zero scale — never `ref==0`, which violates `MODE_UPDATE_KHR`).
- **Zero-cost lighting & profiling:** Prefer BRDF/phase/reprojection/reservoir math fixes & resource reuse over new passes, full-res marches, extra A-Trous/Bloom, or `B10G11R11`→`RGBA16F`. Profile via `GpuPassProfiler` (`benchLogFrames=true`, **`24` passes / `48` queries/FIF** incl. `RT_AS_BUILD`, `TLAS_BUILD`, `ATMO_LUTS` [1a+1b], `WINDOW_A`, `WINDOW_B`, `RT_SPECULAR`, `CLOUD_MARCH`/`CLOUD_RESOLVE` [`profileAtmoDetail=true`], `FORWARD_ENTITY`, `HAND_PASS`, `RAIN_SIM`, `RAIN_RENDER`) or Perf HUD (`Alt+F9`/`Alt+Shift+F9`, 1-draw `GUI` `QUADS`, opt. `VK_EXT_memory_budget`).

## 3. Non-Negotiable Format, Alpha & Bit-Packing Contracts

| Resource | Format | Critical Contract |
| --- | --- | --- |
| `gAlbedo` | `R8G8B8A8_UNORM` | `.rgb`=sRGB albedo×vcol; `.a`=alpha×fade |
| `gNormalMat` | `R16G16B16A16_UNORM` `[0/1]` | Ping-ponged (`NEAREST`, bit-exact). `.rg`=Oct16+16 unit normal; `.b`=`r8\|(labPbrG<<8)`; `.a`=`matId4\|(sky6<<4)\|(porSss6<<10)` (`0`=sky/empty, `14`=`GBUF_MAT_PARTICLE`, `8`=entity, `9`=`MAT_ENTITY_METAL`) |
| `uMaterialAtlas` | `R8G8B8A8_UNORM` (block atlas) | LabPBR 1.3 / vanilla synthesized block PBR (`R=roughness`, `G=F0/metal 0..255`, `B=porSss`, `A=emitMask16`), bound at `VTextureSelector` slot `16` |
| `stbn3D` | `R8G8B8A8_UNORM` (`128×128×64`) | `StbnManager` (`4.0 MiB`, `stbn_init.comp`): `.rg`=2D vector STBN, `.ba`=scalar STBN |
| `gMotion` | `R16G16_SFLOAT` | Unjittered `currUV-prevUV` (`prevUV=currUV-gMotion.xy`); `+STORAGE_BIT` for sky/cloud motion |
| `gEmissive` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** (`.a=emissionStrength`) |
| `uVoxelOccupancy` | `R32_UINT` (`128³`) | bits `28..31`=`vtype 0..8`; `0..23`=1/16 AABB (`5/6`) or `2×2×2` octant (`8=PARTIAL_OCTANT`); `vtype 3` bit `0`=water (`FULL_AABB\|1`, `isVoxelWaterOcc`) |
| `uVoxelAlbedoEmit` | `R8G8B8A8_UNORM` (`128³`) | Linear RGB + `emission/15.0` (NOT `RGBA16F`) |
| `uVoxelSupermask` | `R32_UINT` (`32³`) | bits `0..8`=present `vtype` (`bit0`=non-air≠`3`, `bit8`=`PARTIAL_OCTANT`); **`nonAirCount << 16u`** (NOT `<< 8u`) |
| `EmissiveLightsBuf` | `64B` `EmissiveLight` | `EmissiveLightPatch` `emitMask16` sub-quad patches (`MAX_EMISSIVE_LIGHTS=16384`) + Two-Level `LightBvhBuf` + Pre-WinA 1b Compact 2-Cascade `RegirCellsBuf` (`10.0 MiB`) |
| `DynamicLightsBuf`/`EntityCapsulesBuf` | Ring `HOST_MEM` (`1552`/`1040B`) | `DynamicEntityLightManager` (+ `RayformDynamicLightProvider` API, `EntityVisualTraits`): ≤`32` lights + `32` capsules; `PLAYER_HELD\|ENTITY_EMITTER` skip `RT_MASK_ENTITY` |
| `HybridEntityCam` UBO | `11200B` (`<12KiB`) | Entity cam + `192` `ModelPartMotionTracker` (`253`=1st-f, `254`=static BE) + `MovingEntityTracker` (`32`) + `SelfLit`/`Metal` bitsets (`HybridUniformBank`) |
| `SectionVertexMetaBuffer`/`TlasBuilder` | `16384` terrain / `512` OBBs | `INVALID_TERRAIN_CUSTOM_INDEX=0x007FFFFF` (≠`RT_ENTITY_INDEX_BIT=0x00800000`); `EntityPartProxyCollector` (`ModelPart.Cube`, 1st-person, offscreen mobs, `MASK_COLORED_GLASS` Slimes) |
| `blockIrradiance`, `sunIrradiance`, `giDiffuseHalf`, `giPrefilteredHalf`, `blockFogVolume`, `bloomMip0..2/Up0..1` | `B10G11R11_UFLOAT_PACK32` | Unsigned — **always sanitize NaN/Inf/negatives & clamp `<=64512` (`B10G11R11_MAX_SAFE=64000`) before `imageStore`** |
| `resState[0/1]` | `R16G16B16A16_UINT` | Unified static+dynamic `lightId` ReSTIR DI (`patchUV` + `R9G9B9E5` + Pairwise MIS; no `Tmp`) |
| `resStats[0/1]` | `R32G32_UINT` | Packed ReSTIR DI stats |
| `sigmaSunVis[0/1]` | `R16G16_SFLOAT` (`9.45 MiB`) | Split-overlap 1-SPP Cone-RT Sun (`direct_sun_rt.comp`, `0..320m`) + Stage-10 `sigma_sun_denoise.comp` (`.r=vis,.g=hitDist`) |
| `restirGiReservoirs[0/1]` | `32B` SSBO (`19.8 MiB`) | Half-res ReSTIR GI (`gi_initial_sample` → `gi_restir_temporal` → `gi_restir_spatial` w/ mandatory RT validation ray) |
| `distHistory[0/1]` | `R32_SFLOAT` | Camera distance history |
| `ircVolume` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — solids `.a=0`; `sampleIrcAirOnly` divides by `.a` (no 1-blk leaks) |
| `froxelRaw[0/1]`, `froxelAccum` | `R16G16B16A16_SFLOAT` | `128×64×64` (`FROXEL_NEAR=0.5`, `FROXEL_FAR=320.0`) |
| `BlockFogManager.halfFog` | `R16G16B16A16_SFLOAT` | **MUST stay `RGBA16F`** — `.a=min(sceneDepth,32.0)` for `2×2` depth upsample |
| `SvgfDenoiserManager` | Direct `RGBA16F`/`B10G11R11` + Half-Res GI `RGBA16F` | Split SVGF: full-res ReLAX Direct (`SVGF_STREAM=0`, steps `{1,2}`) + half-res ReBLUR GI (`SVGF_STREAM=1`, steps `{1,2}` w/ ReSTIR GI or `{1,2,4}`; packed SMEM `4608B`) |
| `RtSpecularManager` (`specularMoments[0/1]`, `specularFiltered`) | `R16G16B16A16_SFLOAT`, `RGBA16F` | Hybrid Semi-Wavefront (`spec_ssr_half` → `SpecMissRayQueue` → `spec_rt_trace_shade` w/ `prevHdrColor` 2-bounce & `MAT_WATER`) + ReBLUR `specular_denoise.comp` (`uvec2` SMEM) |
| `hdrColor` | `R16G16B16A16_SFLOAT` | **`.a`=FSR3 reactive!** `volumetric_composite`=`0` (opaque & `8u/9u`); `TranslucentPassManager` dual-src blends `.a`; `ForwardEntityPassManager` (`sig==3`, `MAX`/alpha) preserves `.a`; `extract_reactive` writes `reactiveMask` + `transparencyCompMask` (`R8_UNORM`) |
| `handDepth` | `D32_SFLOAT` | Native-res depth for 1st-person hand (`upscaledHdr+handDepth`, `sig==3`) |
| `depthR32f` | `R32_SFLOAT` | Written by `volumetric_composite.comp` for FSR 3 |
| `lunarMap2D` | `R8G8B8A8_UNORM` (`256²`) | One-time lunar albedo/normal (`atmo_lunar_init.comp`) |
| `transmittanceLUT`, `transSpecLo/Hi`, `multiScatSpecLo/Hi/2ndMom`, `skyIrradianceLUT` | `R16G16B16A16_SFLOAT` (`256×64`, `32²`, `64×16`) | Hillaire 2020 spectral atmosphere & irradiance LUTs (`RGBA16F`); dirty-rebuilt on turbidity/albedo change |
| `skyViewLUT`, `skyCloudEnvLUT` | `R16G16B16A16_SFLOAT` (`192×108`, `64×64`) | Sky-view & octahedral env LUTs; **keep `skyCloudEnvLUT` behind cave guards** |
| `aerialPerspectiveLUT` | `R16G16B16A16_SFLOAT` (`32×32×64`) | Frustum aerial perspective (WinA); **gate behind cave guards** |
| `cloudCoverageMap` | `R16_SFLOAT` (`512²`) | Radial-distorted local cloud coverage (`cloud_prep.comp`) |
| `worleyBubbly3D`, `worleySwirley3D`, `cloudNoise2D` | `R8_UNORM` (`64³`×2), `RGBA8_UNORM` (`512²`) | One-time F1 Worley bubbly/swirley 3D (`cloud_noise_init`) & 2D + Blue Noise `.b` (`cloud_noise_init_2d`) |
| `beerShadowMap` | `R8G8B8A8_UNORM` (`512²`) | BSM (`cloud_prep`): `.r`=tight cumulus; `.a`=soft cloud-space penumbra + dual-lobe multi-scatter |
| `cloudRaw`, `cloudAux`, `cloudHist[0/1]`, `cloudMeta[0/1]` | `RGBA16F`, `RG16F`, `RGBA16F`, `RGBA16F` | `CloudQuality`: `PERFORMANCE(2,2,24,false)`, `BALANCED(1,2,32,true)`, `HIGH(1,2,48,true)` (`2×2` checker, `48` steps, congestus). `cloudMeta`: `.r=hitKm,.g=age/20,.b=ambLuma,.a=disocc` |
| `exposureStateBuffer` | `16B` SSBO | `PostProcessManager`; GPU-only reset (`pendingExposureReset`) — **NEVER CPU-write in flight** |
| `Position.a` (vertex) | `INT16` | Smooth 8-bit skyLight: `clamp(float((uint(Position.a)>>8)&0xFFu)/240.0,0,1)` (NOT `>>12&0xF`); `_hybridSkyLight` unused in primary FS |

Canonical `PARAMS_BYTES` (`shaders/include/hybrid/params.glsl`, `ParamWriter.finish`, `ShaderContractTest`):
`DirectLightManager=544` (`cloudShadowVP`@`368`, `cloudShadowBounds`@`432`, `currJitteredVP`@`448`, `entityShadowMask`@`512`, `glassSphere`@`528`), `LightGridManager.REGIR=64`, `GiManager=368` (`PREFILTER=32`, `RESTIR_GI=208`), `VolumetricManager=544`, `SvgfDenoiserManager=128`, `PostProcessManager`/`UpscalerManager=48` (`UPSCALER`), `RtSpecularManager=400` (`SPECULAR`), `SharcRadianceCache=272` (`SHARC`, `524288` slots, `atomic64` when enabled), `RainParticleManager=624` (`RAIN`), `AtmosphereManager=512` (`ATMOSPHERE`), `WeatherSimulationManager=256` (`WEATHER`), `ReferencePathTracer=352` (`HYBRID_<NAME>_PARAMS_FIELDS`).

## 4. Occupied Packed UBO / SSBO Slots (DO NOT OVERWRITE)

| Buffer | Offset | Field | Meaning |
| --- | --- | --- | --- |
| `DirectLightParams` (`544B`) | `188` | `voxelCamOffset.w` | `jitterDeltaX` |
| `DirectLightParams` | `204` | `lightGridCamOffset.w` | `jitterDeltaY` |
| `DirectLightParams` | `256` | `prevLightGridOriginDelta` | `.xyz`=origin shift (`Q8.8` `resState`); `.w`(@`268`)=`(RT_RADIUS_CHUNKS+1)*16` TLAS radius |
| `DirectLightParams` | `272` | `shadowVP_far` | Far CSM VP (`mat4`) |
| `DirectLightParams` | `336` | `farShadowCamOffset` | `.xyz=currCam-farCam`, `.w=hasFarCascade` |
| `DirectLightParams` | `352` | `tlasCamOffset` | `.xyz=currCam-tlasAnchor`, `.w=float(rtFlags)` |
| `DirectLightParams` | `368` | `cloudShadowVP` | BSM ortho VP (`mat4`) |
| `DirectLightParams` | `432` | `cloudShadowBounds` | `(bsmOriginX, bsmOriginZ, bsmHalfExtent, active)` |
| `DirectLightParams` | `448` | `currJitteredVP` | Jittered VP for contact shadows (`mat4`) |
| `DirectLightParams` | `512` | `entityShadowMask` | `uvec4`: `.xy`=64-bit (`8×8` near-CSM cell) opaque-entity mask, `.z`=restirFlags, `.w`=`floatBitsToUint(celestialAngularRadiusRad)` |
| `DirectLightParams` | `528` | `glassSphere` | TLAS-space colored-glass bounding sphere (`.xyz`=center, `.w`=radius: `<0` unbounded, `0` none, `>0` tight) |
| `AtmosphereParams` (`512B`) | `320`/`352` | `moonSunLightDirAndInt.w`/`moonRadianceAndEarth` | Phase factor (`.w`); un-phased lunar radiance (`.rgb`) |
| `AtmosphereParams` | `416`/`432..495`/`496` | `cloudShadowBounds`/`lightning0..3`/`atmoFlagsAndFrame` | BSM bounds; 4-slot lightning; `ivec4(dimMode,atmoFlags,frame,apMaxDistBlocks)` (`max(96,round(rdBlocks*1.42))`) |
| `WeatherParams` (`256B`) | `96`/`112`/`128`/`144`/`240` | `weatherAxesAndDay`/`l0CoverageAndBlend`/`l0DetailAndSharp`/`l0OpticsAndShadow`/`weatherFlagsAndFrame` | 3-axis weather+day; L0 cov/stratus; detail/edge; optics/shadow; flags/frame |
| `GiParams` (`368B`) | `268` | `worldPhase.w` | `dimMode + clamp(nightVisionScale,0,1)*0.5` |
| `GiParams` | `320` | `originSecDelta` | Toroidal voxel section shift |
| `GiParams` | `336` | `tlasCamOffset` | `.xyz=currCam-tlasAnchor`, `.w=float(rtFlags)` |
| `VolumetricParams` (`544B`) | `348` | `voxelCamOffset.w` | `waterSurfaceY` (CPU world water Y) |
| `VolumetricParams` | `364` | `voxelOriginMod.w` | `dimMode \| (fogMode<<4) \| (cloudsEnabled?0x100:0)` |
| `VolumetricParams` | `412` | `blockFogFrac.w` | `rainWetness` (`[0,1]`) |
| `VolumetricParams` | `416` | `blockFogParams.x` | `BLOCK_FOG_CALIBRATION` (`40.0`) |
| `VolumetricParams` | `428` | `blockFogParams.w` | `eyeSkyLight` |
| `VolumetricParams` | `432` | `envFogColorAndStrength` | `.rgb=shaderFogColor`, `.w=nightVisionScale` |
| `VolumetricParams` | `448` | `shadowVP_far` | Far CSM VP (`mat4`) |
| `VolumetricParams` | `512` | `farShadowCamOffset` | `.xyz=currCam-farCam`, `.w=hasFarCascade` |
| `VolumetricParams` | `528` | `tlasCamOffset` | `.xyz=currCam-tlasAnchor`, `.w=float(rtFlags)` |
| `PostProcess`/`UpscalerParams` (`48B`) | `32..44` | `swapchainFlags` | `ivec4(isSrgbSwapchain,hasSkyLight,dimMode,stormByte\|(eyeSkyByte<<8)\|(scenicTonemap<<16))` (**`.w` OCCUPIED**) |
| `TranslucentUB` | — | `VoxelCamOffset.w` | `waterSurfaceY` |
| `TranslucentUB` | — | `VoxelOriginMod.w` | `(RT_RADIUS_CHUNKS+1)*16` RT TLAS radius |
| `TranslucentUB` | — | `TranslucentSunDir4.w` | `isUnderwater` (Snell's window) |
| `TranslucentUB` | — | `TranslucentRenderSize4.w` | `eyeSkyLight` |
| `TranslucentUB` | — | `TranslucentEnvFog4` | `(rgb, nightVisionScale)` |
| `TranslucentUB` | — | `TranslucentEnvMeta4` | `(dimMode, fogMode, hasSkyLight, renderDistBlocks)` |
| `TranslucentUB` | — | `TranslucentBlockFog4` | `(blockFogAnchor.xyz, calibration)` (`0`=inactive) |
| `TranslucentUB` | — | `TranslucentTlasOffset4` | `(tlasCamOffset.xyz, float(rtFlags))` |
| `TranslucentUB` | — | `TranslucentRainRipple4.zw` | `visualSunDir.xz` (`SkyViewLUT` slot 7 / binding 12) |

## 5. Core Math, Shadow, Voxel, Dimension & Vulkan Contracts

> Extended pitfalls: `.agents/rules/vulkan-shader-rt-pitfalls.md`.

- **Inverted-Y & Jitter:** `y=height, height=-height` → `ndc→uv=(ndc.x*0.5+0.5, 0.5-ndc.y*0.5)`. **Verified `+` jitter delta:** `prevUV = uv - motion + vec2(currJx-prevJx, currJy-prevJy)/vec2(size)` (`ndcJitter=(-2*jx/W,+2*jy/H)`).
- **Infinite far plane (`GameRendererMixin`):** `@Redirect` overrides `getDepthFar()` only in `getProjectionMatrix`. `depth>=0.999999` is sky; reconstruct sky rays with `z=0.0`/`0.5` (**never `1.0`**→`NaN`). `Matrix4d` `invCurrMVP`; `reconstructCamRelPos` uses `1.0-depth`.
- **2-Cascade `D16_UNORM` CSM (`ShadowMap`):** `SHADOW_RESOLUTION=2048` hybrid default (`4096` when `RT_MODE==OFF`), `2048²` far /4f (or `>64m`; `FAR_DISTANCE=256`/`512` `farShadowsInRt`), cond. `1024²` colored (skipped in RT). Near Z `-192..112` (**`SHADOW_Z_RANGE=304`**, NOT `256` — rescale bias in `direct_lighting`/`evalSunShadowFast`); far `-320..280`. Snap `outView.m32` to `D16` `(zFar-zNear)/65535`; `depthClamp` only on depth-only shadow pass (`SHADOW_MAP && colorFormats.length==0`). `shadowSampler`=`CLAMP_TO_EDGE`/`NEAREST`; `atlasCutoutSampler`=`REPEAT`. `SOLID`: `shadow_terrain_solid.vsh` + `disableCull()`; `CUTOUT`: backface-culled; 64-blk anchor (`>128m` hyst), `up=(0,0,1)`, `smoothDayTime` (`nanoTime()`), entities/BEs via `shadow_proxy.vsh`.
- **Dimensions, Exposure & Cave Isolation (`EnvironmentState`):** Owns `DIM_*`/`FOG_*`/queries (not `ShadowMap`). MC `1.21.11` sets `has_skylight: true` on End — check `NETHER`/`hasCeiling()` & `END` **before** `hasSkyLight()`. Moon phase (`CelestialState`): `(int)(Math.floorDiv(dayTime,24000L)&7L)`. Physical EV100 non-Karis metering (`bloomMetering RG16F`, clamped `[0.04, 16.0]` outdoors with sealed-cave cap `2.25` + Purkinje rod shift): Overworld (`0`) `ambientIrr=0.005`, **0% cave leaks** (`aerialPerspectiveLUT`/`skyCloudEnvLUT` behind cave guards); Nether (`1`, `maxExp=2.80`) & End (`2`, `maxExp=3.20`). Opt-in `SCENIC_TONEMAP=false` & `PHYSICAL_CELESTIAL_SCALE=true`.
- **Voxel DDA & `LightGrid`:** `traceVoxelVisibility` skips `startVoxel`; `diffuse_gi_dda` starts at `t=0.06` (not `1.45`); `Blocks.LIGHT`=`vtype==3u`, `em>0`; 6-neighbor enclosed lava culled; `LightGridManager` distance-sorts `activeEmissiveSections`. LabPBR 1.3 (`LabPbrAtlasLoader`) + `SpriteEmissiveAnalyzer` auto-extract PBR/emissive maps.
- **Vulkan / MRT / Descriptors / Lifecycle:**
  - `maxFragmentDualSrcAttachments==1`: translucent binds 1 target (`hdrColor`), `VTextureSelector` `0..15`/`24` (premult alpha fallback when `!dualSrcBlendSupported`); blended MRT forces `writeExtraMrt=false` & `depthWriteEnable(false)`. Particles `_matId=14u` (`GBUF_MAT_PARTICLE`; `0u`=`GBUF_MAT_SKY`); `dFdx/dFdy` in `HybridEntityShaderPatcher` **MUST** precede `discard`.
  - `GuiRendererMixin` scales `indexCount*2/3` when `Mode!=TRIANGLES`: 2D HUD **MUST** use `RenderPipelines.GUI` (`QUADS`) or `GUI_TRIANGLES` (`TRIANGLES`); `drawString` needs non-zero ARGB alpha.
  - `DeviceManager.hybridSupported`: `shaderStorageImageExtendedFormats`+`shaderFloat16` (fallback `ENABLED=false`); opt. `dualSrcBlend`/`VK_EXT_memory_budget`.
  - Live toggle (`scheduleHybridToggle`→`applyPendingHybridToggle()` in `beginFrame()`, `recursion<=1`): frame boundary after `submitUploads()`/`waitFences()`/`waitIdle()`/`usedPipelines` reset; terrain format/`shouldWrapMrt()`/`useFormatKey` stay keyed on `hybridSupported`.
  - `DescriptorSets`: immutable compute cache (`buffers.isEmpty()`, **0 `vkUpdateDescriptorSets`/f**); no hidden `readOnlyLayout()` during dynamic rendering; `SpirvCompiler` JAR-safe `#include`.
  - Re-entrant `runTick(false)` closes `VkCommandBuffer` (`!isRecording()`, guarded in `MinecraftMixin`/`HybridWorldRenderer`); dim/teleport resets volumes (`pendingVolumeClear=true`, `clearedOnce=false`).

## 6. Verification Quick-Ref

> Full `glslangValidator` loop, offline `compile_hybrid_shaders.py`, all `33` `benchScene` names, and VVL/bench templates: `.agents/skills/hybrid-shader-verification/`.

- **Shaders (`62`: `40 .comp`, `11 .vsh`, `11 .fsh`, `77` variants + `18` headers):** `glslangValidator -V --target-env vulkan1.2 -S <stage> -Isrc/main/resources/assets/vulkanmod/shaders/include -o /dev/null <file>` or `compile_hybrid_shaders.py` (`0` errors, no stray `.spv`).
- **Build & Tests (`16` JUnit 5 classes incl. `RenderRegionBuilderTest`):** `./gradlew --console=plain build`.
- **Runtime VVL & Bench (`33` `benchScene`s; never concurrent):** `./gradlew --console=plain runClient -Dvulkanmod.validation=<true|false> -Dvulkanmod.hybrid=true -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 -Dvulkanmod.hybrid.benchScene=<scene> -Dvulkanmod.hybrid.benchLogFrames=true -Dvulkanmod.hybrid.autoQuit=true` (full templates + `testWindowSize`/`autoScreenshot*` in skill).

## 7. Development & Maintainability Rules

1. **Ownership:** `EnvironmentState`, `FrameLightingContext`, `HybridUniformBank`, `PrecipitationHeightmapCache`, `HybridEntityShaderPatcher`, `HybridPipelineClassifier`, `EntityVisualTraits`, `LabPbrAtlasLoader`, `SpriteEmissiveAnalyzer`, `api/RayformDynamicLightProvider`, `atmosphere/*`, `rt/*`, `RainParticleManager`, `PostProcessManager`, `ForwardEntityPassManager`, `MovingEntityTracker`/`ModelPartMotionTracker`, `EntityPartProxyCollector`, `DynamicEntityLightManager`, `HybridScreenshotHelper`, `UpscalerManager`; keep helpers/static `MappedBuffer`s in `HybridUniformBank` (never `HybridWorldRenderer`/`ShadowMap`/`TranslucentPassManager`).
2. **Java ↔ GLSL Lockstep:** Write SSBOs via `PerFrameParamBuffer` + `ParamWriter.finish(PARAMS_BYTES)` with `shaders/include/hybrid/params.glsl` macros (no truncated copies); sync `ParamWriterTest`, `ShaderContractTest`, and §4 together.
3. **GLSL Sharing & Safety:** Leaf math/RNG/sanitization/atmosphere/water/sub-voxel live in `shaders/include/hybrid/*.glsl` (`#ifndef` + `GL_GOOGLE_include_directive`); keep outer DDA loops separate (no heavy nested hit-shading); **always** sanitize NaN/Inf/negatives & clamp `<=64512` (`B10G11R11_MAX_SAFE=64000`) before `imageStore` to `B10G11R11_UFLOAT_PACK32`.
4. **Sync2 & Lifecycle:** Use `VulkanImage` Sync2 batch helpers; never call `waitIdle()`/`onResize()` in UI callbacks/active passes (`scheduleRenderScaleResize()`/`scheduleHybridToggle()`); never CPU-write single-buffered SSBOs in flight (`pendingExposureReset`); preserve WinA/B overlap, `readInFragment=true`, `0` compute descriptor churn, and `try/finally` state/profiler brackets.
5. **C++ ABI:** Decouple `upscaler_types.hpp`/`volk_loader_util.hpp`; hold lifecycle mutex in `dispatch()`; check `volk` init; bump `VKMOD_DLSS_PLUGIN_ABI_VERSION` + `struct_size` (`dlss_plugin_api.h`) on ABI edits; rebuild via `cmake --build native/upscaler/build` (`0` `-Wall -Wextra`).
6. **Zero Per-Frame Allocs & Gate:** No hot-path `.asFloatBuffer()`, `memFloatBuffer()`, varargs `new VulkanImage[1]`/`new int[4]`, or per-frame `new Vector3d`/`Entry`. Before `git commit -S`, pass §6 (`62` shaders/`77` variants, `16` tests, `0` VVL, `cave_leak` `0%`).
