# VulkanMod Hybrid Path Tracer — Full Technical Documentation for Developers and AI Agents

> **Purpose of this document:** an exhaustive architecture and low-level reference for the hybrid path tracer built on a `VulkanMod` fork (Minecraft `1.21.11`, branch `hybrid-path-tracer`). It is written so that an agent with zero prior context can immediately understand every pass, buffer format, bit packing, workaround for Mojang/Vulkan/NGX limitations, pitfalls, and verification commands.
>
> **Current status (pre-release):** Implemented on Minecraft `1.21.11` with `Options -> Path Tracing` UI backed by `Config`/`vulkanmod_settings.json` (enabled by default, live ON/OFF runtime toggle via `Renderer.scheduleHybridToggle`), cross-platform pure-FOSS FSR 3.1.4 core upscaler (`libvulkanmod_upscaler.so` / `vulkanmod_upscaler.dll`) with optional external DLSS dynamic plugin (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`, auto-discovered from `config/vulkanmod/dlss/`), 2-cascade amortized `D16_UNORM` CSM (`2048²` hybrid default / `4096²` RT-OFF near + `2048²` far), Vulkan RT acceleration via `VK_KHR_ray_query` (`rt/*`: BLAS/TLAS with 0-lag post-GBUFFER articulated entity OBBs, `SHaRC` radiance cache, half-res `Hi-Z SSR`/`RT` specular reflections with `specularMoments` `R32G32_SFLOAT` + `specularFiltered`), physically-based entity rendering (`HybridEntityShaderPatcher`, `HybridPipelineClassifier`, `EntityVisualTraits`, `ModelPartMotionTracker`, `EntityPartProxyCollector`, `DynamicEntityLightManager`, `RayformDynamicLightProvider`, `ForwardEntityPassManager`, `MAT_ENTITY_METAL`, native-res HDR 1st-person hand pass), LabPBR 1.3 (`LabPbrAtlasLoader`) + `SpriteEmissiveAnalyzer`, Hillaire 2020 physical sky/atmosphere/irradiance/lunar/aerial-perspective LUTs (`atmosphere/AtmosphereManager`, `atmosphere/CelestialState`), 3-axis weather + unified `512²` `cloud_prep.comp` coverage/Beer Shadow Map (`atmosphere/WeatherSimulationManager`, `VolumetricManager`), overlapped compute Windows A/B, single-pass dual-source translucent blending (`VTextureSelector` slots `0..15` / `24`, with premultiplied alpha fallback when `!dualSrcBlendSupported`) + `R8_UNORM` FSR reactive mask, post-upscale GPU-driven rain/splashes/ripples (`RainParticleManager` + `PrecipitationHeightmapCache`), `PostProcessManager` (5-pass Bloom from `upscaledHdr` + physical EV100 `exposure_adapt` + `tonemap_present.fsh`), `HybridUniformBank` lifecycle-managed off-heap uniforms, `2×2×2` partial octant voxel mask (`vtype = 8`), canonical GLSL parameter headers (`shaders/include/hybrid/`), disk-backed `PIPELINE_CACHE`, and Overworld/Nether/End dimension support. For a concise agent guardrail checklist and development rules, see [AGENTS.md](AGENTS.md).

---

## 1. Overview, repository layout and invariants

### Targets and hardware profile
- **Target:** `70+ FPS` at `3440×1440` on an NVIDIA RTX 2070 Super using hardware RT cores via `VK_KHR_ray_query` (`RT_MODE = HYBRID` by default, with automatic Voxel DDA fallback when `RT_MODE = OFF` or on non-RT GPUs).
- **Render pipeline:** rasterized G-Buffer at reduced resolution (`RENDER_SCALE = 0.5`, i.e. `1720×720` for `3440×1440`) + 2-cascade `D16_UNORM` CSM (`2048²` hybrid default / `4096²` RT-OFF near + `2048²` amortized far + conditional `1024²` colored) + Vulkan `VK_KHR_ray_query` BLAS/TLAS (`RtAccelerationManager`, with 0-lag post-GBUFFER articulated entity OBBs via `EntityPartProxyCollector`) + `128³` toroidal voxel grid (including `2×2×2` octant masks `vtype = 8` and water-tagged `vtype = 3`) + `LightGrid` (`15` lights/cell, `64 B` `EmissiveLightPatch` entries) + `DynamicEntityLightManager` (`DynamicLightsBuf` + `EntityCapsulesBuf`) + Pre-Window A 1a/1b (`atmo_skyview`, `atmo_irradiance`, unified `cloud_prep`, `atmo_env_oct`) + overlapped compute **Windows A/B** (`ReSTIR DI`, `3D IRC`, `128×64×64` `Froxel` inject/raymarch, `BlockFogManager`, `SHaRC`, split `cloud_raymarch` / `cloud_temporal_resolve`, `atmo_aerial_lut`, `Hi-Z` / `spec_tile_classify`) + half-res `Diffuse GI DDA` + `SVGF` (steps `{1, 2, 5}`) + half-res `rt_specular_half` / `specular_denoise` + fused `volumetric_composite.comp` (`hdrColor` + reactive alpha + `depthR32f` + sky/cloud `gMotion`) + single-pass dual-source blended Forward-Lit `Translucent` pass (with premultiplied alpha fallback) + `ForwardEntityPassManager` (deferred blended/emissive entities, glint, overlays, sign text, translucent particles onto `hdrColor` + `gDepth` via `targetSignature == 3`) + `R8_UNORM` reactive mask + single temporal upscale (`UpscalerManager`: pure-FOSS `FSR 3.1.4` core by default, optional separate `dlopen` `DLSS 3` plugin, or `upscale_fallback.comp`) + post-upscale GPU `RainParticleManager` (`PrecipitationHeightmapCache` + `rain_sim.comp` + indirect streak/splash draws onto `upscaledHdr`) + native-res HDR 1st-person hand pass (`upscaledHdr + handDepth`, `targetSignature == 3`) + `PostProcessManager` (5-pass `Bloom` from `upscaledHdr` + `exposure_adapt.comp` + `tonemap_present.fsh`) + native HUD at `3440×1440`.

### Git branches and directory boundaries
- **Working repository:** this `VulkanMod` fork.
  - Upstream: `origin -> https://github.com/xCollateral/VulkanMod.git` (branch `dev`, base commit `087ef24`).
  - Hybrid development: branch `hybrid-path-tracer` (`75c7c07` → `8e74490`, 93 commits).
  - `.gitignore` excludes `native/upscaler/build*/`, `hybrid_ngx_cache/`, and `cache/`. When `native/upscaler/build/libvulkanmod_upscaler.so` or `native/upscaler/build-win64/vulkanmod_upscaler.dll` exist, `build.gradle` conditionally bundles them under `natives/linux-x64/` and `natives/windows-x64/` inside the mod JAR (never the proprietary DLSS plugin).
  - `native/upscaler/third_party/vulkan-headers` is pinned as a gitlink (`160000`) to `KhronosGroup/Vulkan-Headers` (see `.gitmodules`).
- **DO NOT MODIFY:** the sibling `Radiante/` checkout — it is **read-only** and used by `native/upscaler/CMakeLists.txt` as the source of external SDKs (`FidelityFX-SDK`, `volk`, `DLSS`).

### Build, JDK and CLI flag forwarding
- **Toolchain:** Fabric Loom `1.14-SNAPSHOT`, Minecraft `1.21.11`, Mojang official mappings, Fabric Loader `0.18.4`, Fabric API `0.140.0+1.21.11`, Java `21` (`options.release = 21`), LWJGL `3.3.3` (`vulkan`, `vma`, `shaderc`, `spvc`), JOML `1.10.4`, Gradle `9.2.1`.
- **Required JDK for Gradle:** JDK 21 or newer.
- **Propagating `-Dvulkanmod.*` flags (`build.gradle`):** every Gradle system property starting with `vulkanmod.` is automatically forwarded to all `JavaExec` tasks (including `./gradlew runClient`).
- **Shader & header layout:** **`62`** hybrid shaders under `src/main/resources/assets/vulkanmod/shaders/hybrid/` (`40` `.comp` incl. `atmo_irradiance.comp`, `11` `.vsh`, `11` `.fsh`) + **`18`** shared headers under `src/main/resources/assets/vulkanmod/shaders/include/hybrid/` (`atmosphere.glsl`, `atmosphere_physical.glsl`, `clouds_common.glsl`, `common.glsl`, `constants.glsl`, `entity_lighting.glsl`, `light_common.glsl`, `params.glsl`, `rain_common.glsl`, `rain_ripples.glsl`, `rt_common.glsl`, `rt_hit_fetch.glsl`, `sharc_common.glsl`, `specular_common.glsl`, `terrain_vertex.glsl`, `translucent_water_optics.glsl`, `translucent_water_waves.glsl`, `voxel_geom.glsl`).

### Complete list of CLI flags (`HybridConfig`, `Vulkan`)
| Flag | Default | Purpose |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=<bool>` | `true` | Enables the hybrid renderer (`Config.hybridEnabled = true`, live-toggleable via `Options -> Path Tracing`) |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan Validation Layers (`Vulkan.ENABLE_VALIDATION_LAYERS`) |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale `[0.25, 1.0]` (`0.5` = `1720×720` at `3440×1440`) |
| `-Dvulkanmod.hybrid.shadowResolution=<n>` | `2048` (RT) / `4096` (RT-OFF) | Near shadow map resolution clamped to `[1024, 8192]` (`Config.hybridShadowResolution = 0` selects RT-dependent auto default) |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss` (`dlss3`), `none` (`off`/`bilinear`) |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.dlssLibDir=<path>` | `""` (auto) | Extra search path for `libnvidia-ngx-dlss.so*` / `nvngx_dlss.dll` (falls back to `vulkanmod_settings.json`, `VULKANMOD_DLSS_LIB_DIR`, plugin parent dir, and `config/vulkanmod/dlss/`) |
| `-Dvulkanmod.hybrid.dlssPluginPath=<path>` | `""` (auto) | Path to optional externally built `libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll` (falls back to `vulkanmod_settings.json`, `VULKANMOD_DLSS_PLUGIN_PATH`, and `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`) |
| `-Dvulkanmod.hybrid.nativeLibPath=<path>` | `""` | Explicit path to the pure-FOSS `libvulkanmod_upscaler.so` / `vulkanmod_upscaler.dll` |
| `-Dvulkanmod.hybrid.ngxDebugLogging=true` | `false` | Enables verbose NVIDIA NGX debug logging in the optional DLSS plugin |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.jitter=<bool>` | `upscaler != none` | Halton(2,3) subpixel projection jitter |
| `-Dvulkanmod.hybrid.blockFog=<bool>` | `true` | World-anchored near-field block-light volumetric field (`BlockFogManager`); `false` skips both block-fog passes and contributes zero |
| `-Dvulkanmod.hybrid.blockFogCalibration=<f>` | `40.0` | Global calibration scalar for block-fog in-scatter radiance (`[0, 1024]`) |
| `-Dvulkanmod.hybrid.cloudQuality=<q>` | `balanced` | `HybridConfig.CloudQuality`: `performance` (`1/2`, `2×2` checker, `24` steps, no congestus), `balanced` (`1/1`, `2×2` checker, `32` steps, congestus), `high` (`1/1`, `2×2` checker, `48` steps, congestus) |
| `-Dvulkanmod.hybrid.skyPalette=<p>` | `natural` | Sky palette preset: `natural` or `classic` (`legacy`/`old`) |
| `-Dvulkanmod.hybrid.dynamicWeather=<bool>` | `true` | Enables 3-axis CPU dynamic weather evolution (`WeatherSimulationManager` + unified `cloud_prep.comp`) |
| `-Dvulkanmod.hybrid.cloudCoverageBias=<f>` | `0.0` | Cloud coverage bias (`[-0.5, 0.5]`) |
| `-Dvulkanmod.hybrid.sunAngularScale=<f>` | `1.8` | Solar angular radius multiplier (`[1.0, 3.0]`) when `physicalCelestialScale=false` |
| `-Dvulkanmod.hybrid.cloudShadows=<bool>` | `true` | Enables `512²` Beer Shadow Map in unified `cloud_prep.comp` |
| `-Dvulkanmod.hybrid.volumetricRaysIntensity=<f>` | `1.5` | Volumetric god-rays intensity scalar (`[0.0, 3.0]`) |
| `-Dvulkanmod.hybrid.scenicTonemap=<bool>` | `false` | Opt-in artistic scenic tonemap grade (`false` = pure physical `agxTonemap`) |
| `-Dvulkanmod.hybrid.physicalCelestialScale=<bool>` | `true` | Physical celestial discs (Sun `0.2665°` / Moon `0.259°` angular radius); `false` = legacy enlarged discs |
| `-Dvulkanmod.hybrid.atmoAsync=<bool>` | `false` | `@Deprecated` reserved no-op flag retained for config compatibility |
| `-Dvulkanmod.hybrid.testMoonPhase=<n>` | `-1` | Overrides lunar phase `[0..7]` (`-1` = auto from `Math.floorDiv(dayTime, 24000L) & 7L`) |
| `-Dvulkanmod.hybrid.testCloudCoverage=<f>` | `-1.0` | Overrides mean cloud coverage `[0, 1]` |
| `-Dvulkanmod.hybrid.testCloudType=<f>` | `-1.0` | Overrides cloud type `[0, 1]` |
| `-Dvulkanmod.hybrid.testCloudBanks=<f>` | `-1.0` | Overrides mid-altitude cloud banks `[0, 1]` |
| `-Dvulkanmod.hybrid.testWindSpeed=<f>` | `-1.0` | Overrides wind speed m/s `[0, 50]` |
| `-Dvulkanmod.hybrid.testRain=<f>` / `testThunder=<f>` | `-1.0` | Overrides MC rain / thunder intensity `[0, 1]` |
| `-Dvulkanmod.hybrid.gpuRain=<bool>` / `rainSplashes=<bool>` / `rainDensity=<f>` | `true`/`true`/`1.0` | GPU-driven rain streaks, splashes, and density (`[0.25, 1.5]`) |
| `-Dvulkanmod.hybrid.rtMode=<m>` | `hybrid` | `off`, `hybrid`, `full` (Vulkan `VK_KHR_ray_query` RT shadows/GI/reflections when HW-supported) |
| `-Dvulkanmod.hybrid.rtRadius=<n>` | `12` | TLAS/BLAS chunk radius `[6, 20]` |
| `-Dvulkanmod.hybrid.farShadowsInRt=<bool>` | `false` | Keeps the amortized `2048²` Far CSM shadow map active beyond the RT radius (up to 32 chunks / `512 m`) in `HYBRID`/`FULL` RT modes |
| `-Dvulkanmod.hybrid.rtPositionFetch=<bool>` / `rtOmm=<m>` / `rtAsyncBuild=<bool>` | `true`/`auto`/`false` | RT position fetch, opacity micromaps, async BLAS builds |
| `-Dvulkanmod.hybrid.rtSpecular=<bool>` / `rtSharc=<bool>` / `rtRainPuddles=<bool>` | `true`/`true`/`true` | Half-res SSR/RT specular, SHaRC radiance cache, 4-zone rain puddles |
| `-Dvulkanmod.hybrid.profileAtmoDetail=true` | `false` | Enables opt-in `CLOUD_MARCH` and `CLOUD_RESOLVE` timestamps inside `DIRECT_LIGHT` |
| `-Dvulkanmod.hybrid.profileOverlapDetail=true` | `false` | Enables opt-in `WINDOW_A` / `WINDOW_B` detailed overlap timestamps |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit(0)`, `quad(1)`, `albedo(2)`, `normal(3)`, `motion(4)`, `emissive(5)`, `shadow(6)`, `voxel(7)`, `gi(8)`, `sun(9)` |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | unset | Forces a borderless window of the requested size (e.g. `3440x1440`) |
| `-Dvulkanmod.hybrid.benchScene=<s>` | `""` | Auto-builds a test scene (`HybridBenchmarkHelper`) + disables VSync + raises the FPS cap |
| `-Dvulkanmod.hybrid.benchLogFrames=true` | `false` | Verbose per-frame logging and FPS / `1% low` statistics |
| `-Dvulkanmod.hybrid.autoLoadWorld=<name>` | `""` | Automatically loads the named singleplayer world at startup |
| `-Dvulkanmod.hybrid.testPitch=<f>` / `testYaw=<f>` | `NaN` | Overrides camera angles on top of the scene |
| `-Dvulkanmod.hybrid.testDayTime=<long>` | `-1` | Hard-pins time of day (overrides the scene's `lockedDayTime`) |
| `-Dvulkanmod.hybrid.autoScreenshot=<path>` | `""` | Screenshot path (plus `autoScreenshotFrames`, default `180`) |
| `-Dvulkanmod.hybrid.autoScreenshot2=<path>` | `""` | Second screenshot (`autoScreenshotFrames2`, default `+10`) |
| `-Dvulkanmod.hybrid.autoScreenshotBurst=N:prefix` | `""` | Burst of `N` (`1..16`) consecutive frames `prefix_00.png`.. |
| `-Dvulkanmod.hybrid.autoQuit=true` | `false` | Quits automatically after the last screenshot and benchmark printout |
| `-Dvulkanmod.lowLatencyPacing=<bool>` | `true` | Enables Reflex-style adaptive JIT frame pacing + post-fence `glfwPollEvents()` in `Renderer.beginFrame()` |
| `-Dvulkanmod.perfHud.mode=<m>` | `off` | Performance Metrics HUD preset: `off`, `compact`, `standard`, `detailed` (hotkeys: `Alt+F9`, `Alt+Shift+F9`; settings in `Options -> Other`) |
| `-Dvulkanmod.perfHud.corner=<c>` | `top_left` | HUD pinned corner: `top_left`, `top_right` |
| `-Dvulkanmod.perfHud.opacity=<n>` | `75` | Panel background opacity percentage `[30, 95]` |
| `-Dvulkanmod.perfHud.scale=<n>` | `85` | Panel scale percentage `[60, 120]` |
| `-Dvulkanmod.perfHud.refreshMs=<n>` | `200` | Text refresh interval in ms `[100, 500]` (graphs update every frame) |
| `-Dvulkanmod.perfHud.showInF3=<bool>` | `false` | Keeps the Performance Metrics HUD visible when F3 debug screen is open |
| `-Dvulkanmod.perfHud.forceInBench=<bool>` | `false` | Overrides automatic HUD suppression during `benchScene` / `autoScreenshot` |

Environment variable: `ENABLE_VULKAN_RENDERDOC_CAPTURE=1` enables debug markers and RenderDoc capture support in `Vulkan.java`.

---

## 2. Core Vulkan infrastructure and extensions

### Extensions and features (`Vulkan.java`, `DeviceManager.java`, `SwapChain.java`)
- **Required device extensions:** `VK_KHR_dynamic_rendering`, `VK_KHR_synchronization2`, `VK_KHR_swapchain`.
- **Conditional extensions and features when `DeviceManager.hybridSupported`:**
  - `DeviceManager.supportsHybrid(Device)` checks `shaderStorageImageExtendedFormats` and `shaderFloat16`. GPUs lacking these features are not rejected at startup; instead `HybridConfig.ENABLED` falls back to `false` and the UI toggle is disabled.
  - On hybrid-capable GPUs, all hybrid Vulkan features and upscaler extensions are enabled at device creation regardless of whether `HybridConfig.ENABLED` starts `true` or `false`, enabling live runtime toggling (`Renderer.scheduleHybridToggle` → `applyPendingHybridToggle()` at the frame boundary in `Renderer.beginFrame()`).
  - `VkPhysicalDeviceSynchronization2FeaturesKHR.synchronization2 = true` (`pNext` chain).
  - `independentBlend = true` — **critical** for the MRT G-Buffer (different blend state and `colorWriteMask` for `location 0` and `1..3`).
  - `shaderStorageImageWriteWithoutFormat`, `shaderStorageImageExtendedFormats`, `shaderInt16`, `shaderFloat16` (checked in `DeviceManager`).
  - `dualSrcBlend` (optional, required for single-pass dual-source translucent blending; constrained to `maxFragmentDualSrcAttachments == 1`).
  - `depthClamp` (optional, `DeviceManager.depthClampSupported`; enabled strictly on depth-only shadow passes in `GraphicsPipeline` to prevent sunward mountain clipping).
  - `VK_EXT_memory_budget` (optional, enables `VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT` in `Vulkan.createVma()` for exact process OS/driver VRAM usage & budget telemetry in `MemoryManager.readVramStats`, with graceful VMA fallback).
  - When `UPSCALER_MODE != NONE`: adds `VK_KHR_push_descriptor`, plus the extensions reported by `NativeUpscaler.getRequiredInstanceExtensions` / `getRequiredDeviceExtensions`.
  - When `UPSCALER_MODE == DLSS`: enables `bufferDeviceAddress`.
- **VMA (`Vulkan.createVma`):** `preferredLargeHeapBlockSize = 32 MiB` (aligned with `SectionBlasPool.PAGE_SIZE = 32 MiB`) to reduce fragmentation and eliminate dedicated `64 MiB` kernel allocations.
- **SwapChain & Frame Pacing (`SwapChain.java`, `Renderer.java`, `UploadManager.java`):** adds `VK_IMAGE_USAGE_TRANSFER_SRC_BIT` and `VK_IMAGE_USAGE_TRANSFER_DST_BIT` for copies/screenshots, prefers `VK_PRESENT_MODE_FIFO_RELAXED_KHR` over strict `FIFO` when VSync is enabled (with tight image count), runs Reflex-style adaptive JIT pacing + post-fence `glfwPollEvents()` in `Renderer.beginFrame()`, submits `UploadManager` chunk uploads via GPU semaphores on the default path, and chains pooled `StagingBuffer`s on 64 MiB overflow instead of calling `flushCmds()`.

### `VulkanImage` and 3D textures (`MemoryManager.java`, `VulkanImage.java`)
- Added support for `depth > 1` (`VK_IMAGE_TYPE_3D`, `VK_IMAGE_VIEW_TYPE_3D`, `VulkanImage.builder(w, h, d)`).
- Extended `formatSize` table: `B8G8R8A8_UNORM/SRGB`, `R32_UINT`, `R32_SINT`, `R16G16_SFLOAT` (4 bytes), and `R32G32B32A32_SFLOAT` (16 bytes).
- **Sync2 batching:** `VulkanImage.batchTransitionCompute(...)` and `transitionLayout2(...)` emit `VkImageMemoryBarrier2KHR` via `vkCmdPipelineBarrier2KHR` (`KHRSynchronization2`) and update `currentLayout` automatically.
- **Pitfall:** after calling `NativeUpscaler.dispatch(...)`, Java's `currentLayout` tracker does not know about transitions performed inside FFX/NGX — so `UpscalerManager` explicitly sets `VK_IMAGE_LAYOUT_GENERAL` before transitioning back to `SHADER_READ_ONLY_OPTIMAL`. Do not allow hidden `image.readOnlyLayout()` transitions onto `ImageUploadHelper` during active dynamic rendering.

### `Pipeline`, `ComputePipeline`, `GraphicsPipeline`, `DescriptorSets`, `SpirvCompiler`, `GpuPassProfiler`
- **`PipelineState.targetSignature`:** the `VkPipeline` cache key includes the render target signature:
  - `0` — regular Swapchain / `MainPass` (or GUI);
  - `1` — `MrtGbuffer` (`4` color attachments + `D32_SFLOAT`);
  - `2` — `ShadowMap` (`0` color attachments + `D16_UNORM`, or `ColoredShadowMap` with `explicitMrt`);
  - `3` — Linear-HDR forward entity / 1st-person hand pass (`1` `R16G16B16A16_SFLOAT` color attachment + `D32_SFLOAT`, used by `ForwardEntityPassManager` onto `hdrColor + gDepth` and the native-res 1st-person hand pass onto `upscaledHdr + handDepth`).
- **`Pipeline` (`PIPELINE_CACHE`):** disk-backed `VkPipelineCache` shared across `GraphicsPipeline` and `ComputePipeline`.
- **`GraphicsPipeline`:** supports `explicitMrt` (`colorAttachmentFormats`, `depthAttachmentFormat`), `mrtFragShaderModule` (`targetSignature == 1`), `fwdFragShaderModule` (`targetSignature == 3`, with `VK_BLEND_OP_MAX` for additive / `ONE, ONE_MINUS_SRC_ALPHA` for alpha blend to preserve/raise FSR3 reactive alpha in `hdrColor.a`), dual-source color blending (`VK_BLEND_FACTOR_SRC1_COLOR`), and a `VK_FORMAT_R32_UINT` vertex attribute (`GENERIC UINT x1`) for `ELEMENT_PACKED_ATTR`.
- **`ComputePipeline` & `StorageBuffer` / `StorageBufferDescriptor`:** unified builder for compute pipelines (`.comp` → SPIR-V via `SpirvCompiler` / Shaderc `VK12`), sorts descriptors by binding, supports `StorageBuffer`, `StorageImage`, `CombinedImageSampler`, `UBO`, `PushConstants`.
- **`SpirvCompiler`:** JAR-safe classpath `getResourceAsStream` `#include` loader (search root `/assets/vulkanmod/shaders/include`), returning structured error results instead of throwing exceptions across native C callbacks, and compiling sources via off-heap `memUTF8` `ByteBuffer` (avoiding the 64 KiB LWJGL `MemoryStack` limit for large shaders).
- **`DescriptorSets`:** maintains an immutable per-slot cache for compute pipelines where `pipeline.buffers.isEmpty()`, achieving **0 `vkUpdateDescriptorSets`/frame** in steady state.
- **`PerFrameParamBuffer` & `ParamWriter`:** typed per-frame SSBO writers validated against exact `PARAMS_BYTES` constants via `.finish(PARAMS_BYTES)`, cross-checked by `ParamWriterTest` and `ShaderContractTest`.
- **`GpuPassProfiler` & Performance Metrics HUD (`net.vulkanmod.render.profiling.hud.*`):** **`22` timestamp passes** (`FRAME_TOTAL`, `GBUFFER`, `SHADOW_MAP`, `VOXEL_UPLOAD`, `LIGHT_GRID`, `RT_AS_BUILD`, `TLAS_BUILD`, `ATMO_LUTS`, `DIRECT_LIGHT`, `WINDOW_A`, `WINDOW_B`, `DIFFUSE_GI`, `SVGF_DENOISE`, `RT_SPECULAR`, `CLOUDS_FOG`, `CLOUD_MARCH`, `CLOUD_RESOLVE`, `TRANSLUCENT`, `RAIN_SIM`, `RAIN_RENDER`, `UPSCALER`, `TONEMAP_HUD` → **`44` queries per in-flight frame**). `ATMO_LUTS` strictly wraps Pre-Window A 1a + 1b outside `DIRECT_LIGHT`; `CLOUD_MARCH` and `CLOUD_RESOLVE` are opt-in via `-Dvulkanmod.hybrid.profileAtmoDetail=true`. Reads `vkGetQueryPoolResults` **without `VK_QUERY_RESULT_WAIT_BIT`**, resets rolling stats on live hybrid toggle (`resetRollingStats()`), accumulates up to `4096` wall-frame samples for `FPS_avg`, `1% low` (`p99`), and feeds `FrameMetricsRing` (`240`-frame primitive ring buffer) + `CpuFrameTimings` (`10` zero-alloc `System.nanoTime()` CPU spans) + `MetricsSnapshot` (throttled view-model) + `PerfHudOverlay` (batched 1-draw-call `RenderPipelines.GUI` `QUADS` charts, stacked GPU bars, histogram, VRAM/Heap bars, and 3 presets `COMPACT`/`STANDARD`/`DETAILED`).

### Modular helper classes (`net.vulkanmod.vulkan.hybrid`)
- **`EnvironmentState`:** owns `DIM_OVERWORLD/NETHER/END`, `FOG_NONE/WATER/LAVA/POWDER_SNOW/BLINDNESS/DARKNESS`, `getDimensionMode(Level)`, `getFogMode(Minecraft)`, `getNightVisionScale(Minecraft)`, and `readEnvFogColor(int, float[])`.
- **`FrameLightingContext`:** reusable zero-allocation per-frame context populated in two explicit phases (`populatePreShadow` before `ShadowMap.render()`, `populateShadowOutputs` immediately after `ShadowMap.render()`, and `populatePostGbuffer` before compute Windows A/B) so all 50+ fields (frame identity, dimensions, camera/jitter, matrices, voxel/lightGrid origins, sun/moon/far-cascade/colored-shadow, biome, eyeSkyLight, wetness, environment) are valid across every pass.
- **`HybridUniformBank`:** centralized lifecycle-managed owner of all 37 off-heap `MappedBuffer`s backing hybrid graphics uniforms (`registerUniforms()`, `ensureAllocated()`, `free()`).
- **`atmosphere/CelestialState`:** single source of truth for Sun/Moon ephemeris, continuous lunar phase illumination (`(int) (Math.floorDiv(dayTime, 24000L) & 7L)` because MC `1.21.11` removed `Level.getMoonPhase()`), 12-step Hillaire analytic sea-level transmittance, smooth `smoothDayTime` PLL, and clamped shadow-light direction.
- **`atmosphere/AtmosphereManager` (`PARAMS_BYTES = 512`):** owns `lunarMap2D` (`256²` `R8G8B8A8_UNORM`), dirty-rebuilt `transmittanceLUT` (`256×64` `RGBA16F`), `multiScatSpecLo/Hi/2ndMom` (`32²` `RGBA16F`), `skyIrradianceLUT` (`64×16` `RGBA16F`), per-frame `skyViewLUT` (`192×108` `RGBA16F`), `skyCloudEnvLUT` (`64×64` `RGBA16F` octahedral sky/cloud env), and `aerialPerspectiveLUT` (`32×32×64` `RGBA16F` frustum volume).
- **`atmosphere/WeatherSimulationManager` (`PARAMS_BYTES = 256`):** owns procedural cloud noise LUTs (`worleyBubbly3D` `64³` `R8_UNORM`, `worleySwirley3D` `64³` `R8_UNORM`, `cloudNoise2D` `512²` `RGBA8_UNORM` + blue noise `.b`), unified per-frame `cloud_prep.comp` (`512²` `cloudCoverageMap` `R16F` + `512²` `beerShadowMap` `RGBA8_UNORM`), 3-axis weather evolution, and zero-alloc CPU wind/storm/4-slot lightning flash pool.
- **`rt/*`:** Vulkan RT subsystem (`RtCapabilities`, `RtAccelerationManager` with split pre-GBUFFER `updateBlas` & post-GBUFFER 0-lag `buildTlas`, `SectionBlasPool`, `SectionVertexMetaBuffer` [`MAX_SLOTS = 16384`, `INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFF`], `ColoredGlassBlasBuffer`, `TlasBuilder` [`MAX_ENTITY_PROXIES = 512`, `ALLOW_DATA_ACCESS_KHR`, `MASK_COLORED_GLASS` for translucent entities], `RtSpecularManager` [`PARAMS_BYTES = 384`, `specularMoments` `R32G32_SFLOAT` + `specularFiltered`], `SharcRadianceCache` [`PARAMS_BYTES = 256`]).
- **`RainParticleManager` (`PARAMS_BYTES = 608`), `PrecipitationHeightmapCache` & `RainPhysicsModel`:** GPU-driven rain simulation (`rain_sim.comp`: `32,768` rain drops + `4,096` ring-buffered splashes + `144 KB` world-space ripple grid + `128×128` toroidal precipitation heightmap cache extracted into `PrecipitationHeightmapCache`) and vertexless indirect draws (`rain_streak`, `rain_splash_drop`, `rain_splash_jet`, `rain_splash_sub`) onto native-res `upscaledHdr`.
- **`HybridEntityShaderPatcher`, `HybridPipelineClassifier`, `EntityVisualTraits`, `LabPbrAtlasLoader`, `SpriteEmissiveAnalyzer`, `api/RayformDynamicLightProvider`:** modularized entity shader patching & pipeline classification (extracted from `VkGpuDevice`), unified mob self-lit/metallic/translucent trait rules, LabPBR 1.3 (`_s`/`_n`) resource-pack atlas loader, sprite emissive analyzer, and public Fabric mod dynamic-light provider SPI.
- **`MovingEntityTracker`:** rigid-body fallback tracker for up to **`MAX_TRACKED_ENTITIES = 32`** moving entities within `48 m` (using `xOld/yOld/zOld`, tick-freeze-aware `partialTick`, yaw delta, distance sort, and `Squid` tentacle padding).
- **`ModelPartMotionTracker`:** zero-alloc per-limb articulated motion tracker storing up to **`192`** affine `currToPrev` matrices in `HybridEntityCam` (`11200 B < 12 KiB`), packed into byte 3 of `Normal` (`SLOT_FIRST_FRAME = 253`, `SLOT_STATIC_BLOCK_ENTITY = 254`), with nearest-128 eviction, multi-layer overlay reuse, `Squid` tentacle matching, and per-slot `HybridPartSelfLit` / `HybridPartMetal` bitsets.
- **`EntityPartProxyCollector`:** captures up to **`512`** oriented bounding boxes (`384` live `ModelPart.Cube` + articulated 1st-person player with neck-pivoted head + offscreen/mid-range yaw-rotated OBBs across Overworld/Nether/End) into the post-GBUFFER 0-lag TLAS (and `48 B` oriented CSM `shadow_proxy.vsh` fallback when RT is off), packing 24-bit `customIndex` (`RT_ENTITY_INDEX_BIT | RGB666 | emit4 | glossy1`) and tagging translucent Slimes with `MASK_COLORED_GLASS`.
- **`DynamicEntityLightManager`:** ring-buffered `HOST_MEM` `DynamicLightsBuf` (`1552 B`, up to `32` lights) and `EntityCapsulesBuf` (`1040 B`, up to `32` analytical AO capsules) feeding `direct_lighting`, `diffuse_gi_dda`, `irc_update`, `block_fog_march`, `froxel_inject`, `volumetric_composite`, `rt_specular_half`, `terrain_translucent`, and `rain_streak` via `shaders/include/hybrid/entity_lighting.glsl`. Covers held items (main/offhand + left-hand support), burning/self-lit mobs (`GlowSquid` respecting `getDarkTicksRemaining()`), projectiles, dropped items, near-field mob eyes/emissive body parts, iridescent enchanted gear/items, and vanilla-tempo (`10 rad/s`) chaotically shimmering `ExperienceOrb` lights.
- **`ForwardEntityPassManager`:** zero-alloc native staging arena + pooled `DeferredDraw` queue that defers world-pass blended/emissive entities (Slime outer gel, Spider/Enderman/Phantom/Warden/Drowned/Breeze eyes, enchantment glint, banners, sign text, XP orbs, translucent particles) from the MRT G-Buffer and replays them onto linear `hdrColor + gDepth` via `targetSignature == 3` after `TranslucentPassManager`.
- **`PostProcessManager` (`PARAMS_BYTES = 48`):** owns `exposureStateBuffer`, `bloomMip0..2` / `bloomUp1..0` (seeded directly from `upscaledHdr` after the native-res hand pass), `exposure_adapt.comp`, `bloom_downsample.comp`, `bloom_upsample.comp`, and `tonemap_present.fsh`.
- **`HybridScreenshotHelper`:** encapsulates screenshot scheduling, swapchain copy recording, PNG saving, and auto-quit handling.

---

## 3. Vertex formats, G-Buffer, 3D voxels and `LightGrid`

### Vertex format `COMPRESSED_TERRAIN_HYBRID` (`20` bytes instead of `16`)
Files: `CustomVertexFormat.java`, `VertexBuilder.java`, `TerrainBufferBuilder.java`, `TerrainBuilder.java`, `BlockRenderer.java`, `FluidRenderer.java`.

| Offset | Field | Type / Format | Contents |
| --- | --- | --- | --- |
| `0..5` | `Position.xyz` | `3 × INT16` | `short(pos * 2048 - 4 * 2048)` |
| `6..7` | `Position.a` | `INT16` | Packed light; smooth 8-bit sky light `skyLightNorm = clamp(float((uint(Position.a) >> 8) & 0xFFu) * (1.0 / 240.0), 0.0, 1.0)` (`_hybridSkyLight` is intentionally unused in the primary fragment shader) |
| `8..11` | `UV0` | `2 × UINT16` | `u * 32768`, `v * 32768` |
| `12..15` | `PackedColor` | `UINT32` | RGBA8888 (biome tint / quad color) |
| `16..19` | `PackedAttr` | `UINT32` | `0..23`: normal `Snorm8×3`; `24..27`: `materialId (1..15)`; `28..31`: `lightEmission (0..15)` (or `SPEC_SUBTYPE_*` when `materialId == 15`) |

**Material identifiers (`HybridConfig.MAT_*`, 4-bit slots `1..15`, slot `0` = particles):**
- `1` = `MAT_SOLID` (regular opaque and partial blocks)
- `2` = `MAT_LEAVES` (`BlockTags.LEAVES`)
- `3` = `MAT_WATER` (`FluidTags.WATER`)
- `4` = `MAT_EMISSIVE` (generic emissive / lava)
- `5` = `MAT_FOLIAGE` (non-occluding flowers, saplings, crops, grass, vines)
- `6` = `MAT_STAINED_GLASS` (`StainedGlassBlock`, `StainedGlassPaneBlock`, `TINTED_GLASS`)
- `7` = `MAT_TRANSLUCENT_GEL` (`ICE`, `FROSTED_ICE`, translucent gel)
- `8` = `MAT_ENTITY` (organic world entities tagged by `HybridEntityShaderPatcher`)
- `9` = `MAT_SLIME` (`SLIME_BLOCK` in translucent terrain) / **`MAT_ENTITY_METAL`** (metallic armor, Iron Golem, Minecart, metallic entities in opaque G-Buffer — metallic diffuse attenuation + glossy specular)
- `10` = `MAT_HONEY` (`HONEY_BLOCK`, translucent pass only)
- `11` = `MAT_EMISSIVE_WARM` (opaque vertex pre-remap) / **`MAT_GBUF_POLISHED`** (resolved polished surface in opaque G-Buffer from `MAT_SPECULAR` + `SPEC_SUBTYPE_POLISHED = 1`)
- `12` = `MAT_EMISSIVE_WARM_FOLIAGE` (remapped to `MAT_FOLIAGE`)
- `13` = `MAT_EMISSIVE_CYAN` (opaque vertex pre-remap)
- `14` = `MAT_EMISSIVE_PURPLE` (opaque vertex pre-remap)
- `15` = `MAT_SPECULAR` (opaque vertex pre-remap with `SPEC_SUBTYPE_POLISHED = 1` / `SPEC_SUBTYPE_METAL = 2`) / **`MAT_GBUF_METAL`** (resolved metallic surface in opaque G-Buffer)

### `MrtGbuffer` layout (render-res, `VK_KHR_dynamic_rendering`)
- `gAlbedo` (`R8G8B8A8_UNORM`): `.rgb` = sRGB albedo × `vertexColor`, `.a` = alpha × `fadeFactor`.
- `gNormalMat[0/1]` (`R16G16B16A16_SFLOAT`, ping-ponged for `extract_reactive.comp` disocclusion wake):
  - `.rgb` = unit world normal `[-1, 1]`;
  - `.a` = **`float(materialId) + clamp(skyLightNorm, 0.0, 1.0) * (15.0 / 16.0)`** — `floor(nm.a + 0.001)` yields `matId` (`1..15`, `0` = particles), `fract(nm.a) * (16.0 / 15.0)` yields `skyLight ∈ [0, 1]`.
- `gMotion` (`R16G16_SFLOAT`, **`VK_IMAGE_USAGE_STORAGE_BIT` enabled when supported**): `currUV - prevUV` from unjittered clip coordinates; reprojection is `prevUV = currUV - gMotion.xy`. `volumetric_composite.comp` writes unjittered sky/cloud motion directly via `outMotion` (`rg16f`).
- `gEmissive` (`R16G16B16A16_SFLOAT`):
  - `.rgb` = texture-modulated linear HDR emission;
  - `.a` = `emissionStrength ∈ [0, 1]`.
- `gDepth` (`D32_SFLOAT`).

### 3D voxel volume (`128×128×128`) and sub-voxel AABB / water-tag packing
Files: `BuildTask.java`, `VoxelSectionData.java`, `VoxelBlockClassifier.java`, `VoxelWorldManager.java`, `voxel_upload_section.comp`, `voxel_supermask.comp`, `shaders/include/hybrid/voxel_geom.glsl`.
- The `128³` voxel window is toroidally anchored to `16×16×16` sections (`originSec = floorDiv(camBlock - 56, 16)`). At most `32` non-empty sections are uploaded per frame (`MAX_BATCH_SECTIONS = 128`).
- **Voxel types (`vtype`, bits `28..31`):**
  `0 = AIR`, `1 = SOLID`, `2 = LEAVES`, `3 = TRANSPARENT` (water, clear glass, grass/flowers without collision), `4 = EMISSIVE`, `5 = PARTIAL` (fences, snow, slabs, stairs, carpets, chests, doors), `6 = PARTIAL_EMISSIVE` (torches, wall torches, lanterns, candles, Nether portal, end rods, amethyst), `7 = COLORED_GLASS` (stained and tinted glass), `8 = PARTIAL_OCTANT` (`2×2×2` 8-bit octant occupancy mask for complex partial shapes such as stairs).
- **Zero-extra-VRAM packing in `uVoxelOccupancy` (`R32_UINT`):**
  - Color is read from `uVoxelAlbedoEmit` (`R8G8B8A8_UNORM`, linear RGB + `emission/15`).
  - For `vtype == 5`, `6`, or `8`: `occVal = (packed & 0xFF000000u) | (aabb24 & 0x00FFFFFFu)` (`1/16`-block quantized AABB with `FULL_AABB = 0x00FFF000`, or 8-bit octant mask for `vtype == 8`).
  - For `vtype == 3` (`TRANSPARENT`): `VoxelBlockClassifier` tags water as `FULL_AABB | 1`; `voxel_upload_section.comp` writes `occVal = (packed & 0xFF000000u) | (aabb24 & 1u)`; shaders test water via `isVoxelWaterOcc(occ)` in `voxel_geom.glsl`.
  - `Blocks.LIGHT` is classified as `vtype == 3u` with `em > 0`. Enclosed 6-neighbor lava voxels are culled during upload.
- **Explicit emitter overrides & fog profiles (`VoxelBlockClassifier`):**
  - **`71`** explicit entries in `EMISSIVE_COLOR_OVERRIDES` (including lava, glowstone, sea lantern, shroomlight, froglights, portals, candles, copper bulbs, sculk blocks, etc.).
  - **`29`** explicit entries in `FOG_PROFILES` (plus lava via `isLava` and candles via `AbstractCandleBlock`).
  - `Blocks.SNOW` / `SNOW_BLOCK` → `0xF2F6FC`; `Blocks.GRASS_BLOCK` blended `55%` toward dirt `0x79553A`.
- **`uVoxelSupermask` (`32³`, `4×4×4` bricks):**
  - `bits 0..8`: bitmask of present `vtype`s (`bit 0` = any non-air except `vtype == 3u`, `bit 8` = `VOXEL_TYPE_PARTIAL_OCTANT`); `bits 16..` (`nonAirCount << 16u`): count of non-empty voxels (`0..64`).

### `LightGrid` (`64×32×64` toroidal cells of `2×2×2` blocks, `8 MB` SSBO)
Files: `LightGridManager.java`, `light_grid_build.comp`.
- Covers `128×64×128` blocks; gathers up to `MAX_EMISSIVE_LIGHTS = 4096` sources in 2 rings (`< 40 m` first, then farther ones). `LightGridManager` distance-sorts `activeEmissiveSections` so Nether lava oceans do not starve nearby torches.
- **16 `uint`s (`64` bytes) per cell:** `cells[base + 0] = count (0..15)`, `cells[base + 1..15]` = indices of the top **15** lights (sorted by `power / (dist² + 0.5)`).
- Rebuilt only when an `FNV-1a` signature changes (cell position or emitter-section revisions); costs `0.00 ms` in static scenes.

---

## 4. Exact frame pipeline

1. **Camera matrices, jitter & entity tracking (`GameRendererMixin`, `HybridWorldRenderer`, `ModelPartMotionTracker`, `MovingEntityTracker`, `DynamicEntityLightManager`):**
   - `saveUnjitteredAndApplyJitter`: saves `currUnjitteredProj` and applies a 16-point Halton(2,3) sequence (`translateLocal(-(jx*2)/W, +(jy*2)/H, 0)`).
   - `ModelPartMotionTracker` (`192` per-limb affine slots) + `MovingEntityTracker` (`32` rigid-body fallback slots) + `DynamicEntityLightManager` (`32` dynamic entity lights + `32` analytical AO capsules).
   - `FrameLightingContext` collects frame dimensions, camera deltas, matrices, and `EnvironmentState` metadata once per frame.
2. **Updating `VoxelWorldManager` and `LightGridManager`:**
   - Dispatch `voxel_upload_section.comp` → `VkMemoryBarrier2` → `voxel_supermask.comp` → `SHADER_READ_ONLY`.
   - When the signature changes — dispatch `light_grid_build.comp` `(16, 8, 16)` → `VkMemoryBarrier2`.
3. **Pass 3 — 2-Cascade `ShadowMap` (`D16_UNORM`, `shadowSampler` = `CLAMP_TO_EDGE`/`NEAREST`, `atlasCutoutSampler` = `REPEAT`):**
   - **Near cascade:** `2048×2048` hybrid RT default (`4096×4096` when `RT_MODE == OFF`, `-Dvulkanmod.hybrid.shadowResolution` `[1024, 8192]`), `SHADOW_DISTANCE = 64.0`, asymmetric depth range **`SHADOW_Z_NEAR = -192.0` .. `SHADOW_Z_FAR = 112.0` (range `304`)**.
   - **Far cascade:** `2048×2048`, `FAR_DISTANCE = 256.0` (`FAR_Z_NEAR = -320.0`, `FAR_Z_FAR = 280.0`), amortized every 4th frame (`(farFrameCounter & 3) == 0` or `farCamOffset.lengthSquared() > 64.0f`). Optionally kept active in RT modes via `-Dvulkanmod.hybrid.farShadowsInRt=true` (`FAR_DISTANCE_EXTENDED = 512.0` with dynamic Z bounds) for seamless RT → Far CSM handoff beyond `RT_RADIUS_CHUNKS`.
   - **64-block snapped hysteresis anchor** (updated when `> 128 m` away), constant `up = (0, 0, 1)`, `D16_UNORM` light-space Z-snapping (`m32`), optional `depthClamp` on depth-only shadow passes, and `smoothDayTime` driven by `System.nanoTime()`.
   - `SOLID` renders with depth-only **`shadow_terrain_solid.vsh`** and **`VRenderSystem.disableCull()`** (cave ceilings and interior walls cast shadows); `CUTOUT` uses backface culling (`shadow_terrain.fsh`). Entities and BlockEntities cast shadows via instanced **`shadow_proxy.vsh`**.
   - **Conditional `ColoredShadowMap` (`1024×1024`, `R8G8B8A8_UNORM`):** only runs if sections with `hasColoredGlass` exist within shadow range.
   - Dimension mode is resolved by **`EnvironmentState.getDimensionMode()`**, checking `Level.NETHER` / `hasCeiling()` and `Level.END` before `hasSkyLight()`.
4. **Pass 4 — `MrtGbuffer` (render-res `1720×720`) + Post-GBUFFER 0-Lag TLAS (`RtAccelerationManager`):**
   - Vanilla `FrameGraphBuilder.execute(...)` renders `SOLID`, `CUTOUT`, opaque `Entities`, `BlockEntities`, and the sky. **`TRANSLUCENT` is skipped** in `LevelRendererMixin.renderSectionLayer`, and blended/emissive world entities (Slimes, eyes, glint, banners, sign text, XP orbs, translucent particles) are captured into `ForwardEntityPassManager`.
   - `EntityPartProxyCollector` captures up to `512` live articulated OBBs (including 1st-person player with neck-pivoted head), and `RtAccelerationManager.buildTlas` updates the TLAS immediately post-GBUFFER with 0-frame lag and zero extra barriers.
5. **Pre-Window A (`ATMO_LUTS`) & Overlapped compute Windows A & B (`HybridWorldRenderer`, `AtmosphereManager`, `WeatherSimulationManager`, `DirectLightManager`, `GiManager`, `VolumetricManager`, `BlockFogManager`, `RtSpecularManager`, `SharcRadianceCache`):**
   - **Pre-Window A 1a (`ATMO_LUTS`):** `atmo_skyview.comp` (plus dirty-rebuilt `atmo_transmittance.comp` / `atmo_multiscat.comp` on turbidity/ground-albedo change).
   - **Pre-Window A 1b (`ATMO_LUTS`):** unified `cloud_prep.comp` (`512²` `cloudCoverageMap` `R16F` + `512²` `beerShadowMap` `RGBA8_UNORM` with physically-scaled sun/moon-aligned elliptical cloud-space penumbra & dual-lobe multi-scattering transmittance in `.a`, tighter cumulus rays in `.r`, and blue-noise dither), and `atmo_env_oct.comp` (leaves `skyCloudEnvLUT` in `GENERAL` so it piggybacks onto Window A's pre-barrier with `readInFragment = true` at zero extra barrier cost).
   - **Window A** (`vkCmdResetEvent2KHR(winAEvent)` before Window A's 1 batched `VulkanImage.batchTransitionCompute` pre-barrier with merged `AS_BUILD → COMPUTE | FRAGMENT` memory barrier, zero barriers between dispatches): `restir_di_temporal.comp`, `froxel_inject.comp` (using `geomSunVis` before BSM, `shadowMapFar` inside 256m in `HYBRID`, and tile-culled entity capsules), `block_fog_volume_update.comp` (when active; hoisted solid check + 4×4×4 empty-brick jump), `sharc_update.comp` (when RT+SHaRC active; skips `isEntityMat` screen probes), `cloud_raymarch.comp` (optional `CLOUD_MARCH` timing; simplified shadow/sky marches + 5-octave folded tail + coarse-to-fine empty-space stepping), `atmo_aerial_lut.comp` (Overworld only), and `hiz_build_p1.comp` + `spec_tile_classify.comp` (when specular active). Immediately after `vkCmdSetEvent2KHR(winAEvent, winABDepInfo)`, `irc_update.comp` is dispatched with `ircVolume` in `GENERAL` so it overlaps both Window A's tail and all of Window B.
   - **Window B** (`vkCmdWaitEvents2KHR(winAEvent, winABDepInfo)` split-barrier): `direct_lighting.comp` (row-interleaved 5×5 tent gather, fused glass+entity sun ray, single-traversal held torches, zero-light ReSTIR guard, 2-barrier tile cull, fast linear-Z contact shadow pre-check), `froxel_raymarch.comp`, `block_fog_march.comp` (when active; solid early-break + tile dynamic-light cull), `cloud_temporal_resolve.comp` (optional `CLOUD_RESOLVE` timing; terrain-tile SMEM skip + stationary `!isCurrSample` fast path + const weight LUT), `sharc_resolve.comp` (when RT+SHaRC active), and `hiz_build_p2.comp` (when specular active), followed by a single post-Window B batched barrier with `readInFragment = true` for `ircVolume`, `froxelAccum`, `aerialPerspectiveLUT`, `outCloud`, and `outCloudMeta` (`skyCloudEnvLUT` is transitioned in Window A's pre-barrier with `readInFragment = true`).
   - `restir_di_temporal.comp` (`DirectLightParams = 512 B`, including `mat4 cloudShadowVP` @ `368`, `vec4 cloudShadowBounds` @ `432`, and `mat4 currJitteredVP` @ `448`): per `LightGrid` cell, temporal reuse `prevM <= 16.0`, using `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)`. Stores `resState[0/1/Tmp]` (**`R16G16B16A16_UINT`**, fixed-point `Q8.8` anchored to `lightGridOriginBlock - 64`, reprojected via `prevLightGridOriginDelta`), `resStats` (`R32G32_UINT`), and `distHistory` (`R32_SFLOAT`).
   - `direct_lighting.comp`: 2 spatial ReSTIR neighbours, 1 Voxel DDA / RT ray (`96` steps) with `vec3 transmittance` (`startVoxel` skipped), dynamic entity lights from `DynamicLightsBuf` (up to `2` shadow rays; `PLAYER_HELD | ENTITY_EMITTER` skip `RT_MASK_ENTITY` self-shadowing), **`5×5` tent PCF** (via 9 tiled `2×2` `textureGather` calls) for the near cascade + hardware `RT_MASK_ENTITY` sun shadows when RT is active, **`3×3` far PCF** (`sampleShadowFar3x3`), 5-tap screen-space contact shadows on terrain (`!isEntityMat`), and Beer Shadow Map transmittance attenuation. Outputs `blockIrradiance` + `sunIrradiance` (`B10G11R11_UFLOAT_PACK32`, metallic diffuse attenuation for `MAT_ENTITY_METAL = 9u`).
6. **Pass 6 — `GiManager` (`GiParams = 352 B`):**
   - `irc_update.comp` (`128³`, `8×8×4`, checkerboard `1/4` air voxels/frame): `ircVolume` (`R16G16B16A16_SFLOAT`) stores `vec4(0.0)` for solids and `vec4(rad, 1.0)` for air.
   - `diffuse_gi_dda.comp` (half-res → `giDiffuseHalf`, `B10G11R11_UFLOAT_PACK32`): reads `sunIrradiance`, `blockIrradiance`, `ircVolume`, and `skyCloudEnvLUT`; 2 stratified QMC rays, 6 SST steps + 64 Voxel DDA steps starting at **`t = 0.06`**, `sampleIrcAirOnly` at the hit point (plus SHaRC / RT fallback when enabled).
   - `gi_prefilter.comp`: `5×5` bilateral prefilter at half res → `giPrefilteredHalf` (`B10G11R11_UFLOAT_PACK32`).
   - *(Note: `specular_hybrid.comp`, `step1_test.comp`, and `cloud_halfres.comp` have been removed.)*
7. **Pass 7 — `SvgfDenoiserManager` (`PARAMS_BYTES = 128`, render-res) + `RtSpecularManager` (`PARAMS_BYTES = 384`, half-res):**
   - `svgf_temporal.comp`: bilateral GI upsample + sum with `directIrradiance` (demodulated SVGF), `5×5 stride-2` variance clamp using **`R32G32_SFLOAT` moments**.
   - `svgf_atrous.comp`: `3` iterations **`{1, 2, 5}`** through **1 unified compute pipeline** with 16 B push constant `ivec4(w, h, stepSize, 0)`, bindings `0..3`, and `shared f16vec4 sNormMat[100]`.
   - `rt_specular_half.comp` → `specular_denoise.comp` (when active): Hi-Z SSR with hardware-RT or voxel DDA fallback + temporal variance denoising + post-temporal spatial filter (`specularRawHalf`, `specularHistory[0/1]`, `specularMoments[0/1]` `R32G32_SFLOAT`, `specularFiltered` `RGBA16F`).
8. **Pass 8 — `VolumetricManager` (`PARAMS_BYTES = 544`) + `AtmosphereManager` (`512 B`) + `WeatherSimulationManager` (`256 B`) + `BlockFogManager`:**
   - **Volumetric clouds (split Window A/B):** `cloud_raymarch.comp` writes `cloudRawCurr` (`RGBA16F`) and `cloudAuxCurr` (`RG16F`); `cloud_temporal_resolve.comp` writes `cloudHistory[0/1]` (`RGBA16F`) and `cloudMeta[0/1]` (`RGBA16F`). Targets scale dynamically with `HybridConfig.CloudQuality` (`PERFORMANCE`: `1/2` `2×2` checker, `24` steps; `BALANCED`: `1/1` `2×2` checker, `32` steps; `HIGH`: `1/1` `2×2` checker, `48` steps).
   - `froxel_inject.comp` + `froxel_raymarch.comp`: **`128×64×64`** froxel grid (`FROXEL_NEAR = 0.5`, `FROXEL_FAR = 320.0`), quadratic depth, sun shadow + far cascade + BSM + voxel/RT fallback + dynamic entity light scattering, ambient sky haze via `skyCloudEnvLUT`, underwater density `0.020`.
   - **`BlockFogManager`:**
     - `block_fog_volume_update.comp`: `128×64×128` cells of `0.5` blocks (`±32` XZ, `±16` Y) in **`B10G11R11_UFLOAT_PACK32`** (`GENERAL`) + `R32_UINT` metadata image, updating `1/16` of world cells/frame in place using deterministic top-4 `LightGrid` emitters, `R3` sub-cell jitter, EMA `0.25`, and `tanh` compression.
     - `block_fog_march.comp` (half res → `BlockFogManager.halfFog`, `R16G16B16A16_SFLOAT` with `.a = tEnd`): deterministic `16`-step midpoint quadrature up to `min(sceneDepth, 32)` blocks plus analytical `DynamicLightsBuf` in-scatter, `BLOCK_FOG_CALIBRATION = 40.0` in air, underwater **`UNDERWATER_CALIBRATION = 0.85`** (with underwater god-rays stopped cleanly at the water surface).
     - `-Dvulkanmod.hybrid.blockFog=false` skips both passes and contributes zero.
   - `volumetric_composite.comp`: combines opaque `hdrColor` (Overworld `ambientIrr = 0.005`, isolated Nether/End floors via `dimMode`, analytical `EntityCapsulesBuf` ambient occlusion), applies Hillaire `skyViewLUT` / `lunarMap2D` / clouds / gated `aerialPerspectiveLUT` / `skyCloudEnvLUT` sheen, froxel fog + depth-aware `2×2` upsampled block fog, **writes `depthR32f` directly**, **writes unjittered sky/cloud `gMotion`**, and writes **FSR3 reactive alpha** (`0.0` for opaque terrain and tracked entities `matId 8u/9u`) to `hdrColor.a`.
9. **Pass 9 — `TranslucentPassManager` + `ForwardEntityPassManager` (`renderWidth × renderHeight`, onto `hdrColor`):**
   - `TranslucentPassManager` snapshots `hdrColor → hdrOpaqueBg` and renders `TerrainRenderType.TRANSLUCENT` in a **single pass using dual-source blending** (`VK_BLEND_FACTOR_ONE`, `VK_BLEND_FACTOR_SRC1_COLOR`, writing HDR rgb + reactive alpha in `outHdrAdd.a`; falls back to premultiplied alpha `HYBRID_DUAL_SRC_BLEND = 0` when `!dualSrcBlendSupported`) with `depthTest = LEQUAL`, `depthWrite = false`, binding `VTextureSelector` slots `0..15` (ceiling `24`, slot `7` = `skyViewLUT`, slot `15` = `CloudMeta`).
   - `ForwardEntityPassManager` replays deferred blended/emissive world entities (Slime outer gel, mob eyes, enchantment glint, banners, sign text, XP orbs, translucent particles) onto `hdrColor + gDepth` via `targetSignature == 3`.
10. **Pass 10 — `UpscalerManager.upscale` (`1720×720 → 3440×1440`):**
    - `extract_reactive.comp` (with 16 B `jitterDelta` push constant): outputs `R8_UNORM` reactive mask (`0.0` on tracked `matId 8u/9u` interiors, `0.35` on disoccluded entity silhouettes, `0.85` on disoccluded terrain wakes) for both FSR 3 and DLSS.
    - `FSR3` (default, `libvulkanmod_upscaler.so`): consumes `depthR32f` produced by `volumetric_composite.comp`.
    - `DLSS` (optional external `dlopen` plugin `libvulkanmod_dlss_plugin.so`): dispatches NGX in `GENERAL` layout.
    - `NONE` / fallback: `upscale_fallback.comp` (bilinear, uses `UpscalerManager.PARAMS_BYTES = 48`).
11. **Pass 10b — `RainParticleManager` (`PARAMS_BYTES = 608`) & Pass 10c — Native-Res 1st-Person Hand Pass (onto `upscaledHdr`):**
    - `RAIN_SIM` / `RAIN_RENDER`: simulates up to `32,768` rain drops + `4,096` splashes + `144 KB` ripple grid and draws streaks/splashes (lit by `DynamicLightsBuf`) onto `upscaledHdr`.
    - **Native-Res 1st-Person Hand Pass:** renders `renderItemInHand` in linear HDR onto `upscaledHdr + handDepth` (`targetSignature == 3`) before bloom/tonemap so held tools, torches, and enchanted weapons are sharp at native display resolution with HDR bloom.
12. **Pass 11 — `PostProcessManager` (`PARAMS_BYTES = 48`):**
    - **5-pass Bloom** (`bloomMip0..2` downsample from `upscaledHdr` + `bloomUp1..0` tent upsample on `B10G11R11_UFLOAT_PACK32`) via **2 unified pipelines** (`bloom_downsample.comp`, `bloom_upsample.comp`).
    - `exposure_adapt.comp`: FPS-independent EMA into GPU-owned `exposureStateBuffer` (reset only via `pendingExposureReset`, never CPU-written in flight), using physical EV100 middle-gray metering (`clamp(0.18 / max(sceneLum, 0.015), 0.15, maxExp)`: Overworld `maxExp = 2.35`, Nether `1.65`, End `1.80`). `swapchainFlags.w` packs `stormByte | (eyeSkyByte << 8) | (scenicTonemap << 16)`.
    - **`tonemap_present.fsh`** (fullscreen fragment shader directly to the Swapchain, replacing the deleted `tonemap.comp` / `ldrDisplay`): `hdr + bloom` → adapted exposure → pure physical **AgX** (or opt-in `SCENIC_TONEMAP`) → handles SRGB swapchains via `swapchainFlags.x`. All `B10G11R11_UFLOAT_PACK32` compute writers clamp `<= 64512` (`B10G11R11_MAX_SAFE = 64000.0`).
13. **Pass 12 — native HUD / Debug:** drawn directly over the Swapchain at `3440×1440`.

---

## 5. Physically-Based Entity Rendering, MRT/Forward Wrappers & Native-Res Hand (`VkGpuDevice`, `ModelPartMotionTracker`, `EntityPartProxyCollector`, `DynamicEntityLightManager`, `ForwardEntityPassManager`)

Vanilla MC 1.21.11 entity shaders output a single `out vec4 fragColor;` with baked directional shading, flat lightmap, and fog. The hybrid renderer transforms entity rendering through a four-stage architecture:

### Stage 1 — Exact Per-Limb Motion, True Normals, Unlit Albedo & Jitter-Free UBOs
- **`ModelPartMotionTracker` + `ModelPartM` + `BufferBuilderM` + `I32_SNorm`:** Every `ModelPart.compile` stamps its per-limb slot (`0..191`, `SLOT_FIRST_FRAME = 253`, `SLOT_STATIC_BLOCK_ENTITY = 254`) into the unused 4th byte of packed vertex `Normal` (`BufferBuilderM` zeros byte 3 for non-`ModelPart` vertices). `HybridEntityCam` (`11200 B`) uploads per-slot affine `currToPrev` transforms plus `HybridPartSelfLit` / `HybridPartMetal` bitsets.
- **`VkGpuDevice` VS/FS wrapping:** Preserves true per-vertex world normals (`_hybridWorldNormal` + `gl_FrontFacing` flip), strips vanilla baked `minecraft_mix_light` / lightmap shading via `_hybridRawColor`, applies anti-aliased pixel-art filtering (`_hybridSampleEntityTex` with `LINEAR` sampler in world pass), and applies negative hardware `depthBias` (`-1.0, -8.0`) on opaque entities to prevent foot Z-fighting on terrain.
- **Zero-jitter single-buffered UBOs & fences (`VkGpuBuffer`, `UBO`, `VkCommandEncoder`):** Small (`<= 4096 B`) single-buffered `USAGE_UNIFORM | USAGE_COPY_DST` buffers (notably MC's `Projection` UBO) maintain a `cpuShadow` snapshot copied into per-frame `globalUB`, eliminating async `transferQueue` DMA races with Frame `N+1`'s Halton jitter; `VkCommandEncoder.createFence` tracks real frame-serial completion.
- **Clean FSR3 / DLSS reactive handling (`extract_reactive.comp`, `volumetric_composite.comp`):** Tracked entity interiors (`matId 8u/9u`) output `0.0` reactive alpha so temporal upscalers lock cleanly onto exact per-limb motion vectors (`0.35` on disoccluded entity silhouettes, `0.85` on disoccluded terrain wakes), with a 16 B `jitterDelta` push constant preventing stationary-silhouette jitter halos.

### Stage 2 — Articulated Entity OBB Proxies & 0-Lag Hardware RT Shadows / GI / Reflections
- **`EntityPartProxyCollector` + `RtAccelerationManager` + `TlasBuilder`:** Captures up to `512` oriented bounding boxes (`384` live `ModelPart.Cube` + articulated 1st-person player with neck-pivoted head + offscreen yaw-rotated OBBs). `RtAccelerationManager` splits pre-GBUFFER `updateBlas` from post-GBUFFER/pre-`ATMO_LUTS` `buildTlas` so entity proxies have **0-frame lag** with zero extra barriers.
- **Hardware RT sun shadows & colored entity bounce:** When RT is active, `direct_lighting.comp` traces `RT_MASK_ENTITY` directly for crisp articulated sun shadows (including 1st-person player shadows), `ShadowMap` skips near-CSM entity proxies, and `SubmitNodeCollectionMixin` skips vanilla flat `entity_shadow` blobs. Each entity OBB packs `RT_ENTITY_INDEX_BIT | RGB666 | emit4 | glossy1` into `instanceCustomIndex` for colored GI bounce and glossy reflections; translucent Slimes use `MASK_COLORED_GLASS` for tinted translucent shadows. When RT is off, `shadow_proxy.vsh` draws `48 B` oriented multi-part OBBs into CSM.
- **Cave-leak isolation (`SectionVertexMetaBuffer`):** `MAX_SLOTS = 16384` matches `SectionBlasPool.MAX_ENTRIES`, and `INVALID_TERRAIN_CUSTOM_INDEX = 0x007FFFFF` strictly prevents unallocated terrain slots from colliding with `RT_ENTITY_INDEX_BIT (0x00800000)`.

### Stage 3 — Entity-to-Lighting Influence (`DynamicEntityLightManager`, `entity_lighting.glsl`)
- **`DynamicLightsBuf` (`1552 B`, `32` lights) + `EntityCapsulesBuf` (`1040 B`, `32` AO capsules):** Ring-buffered `HOST_MEM` SSBOs sampled across `direct_lighting`, `diffuse_gi_dda`, `irc_update`, `block_fog_march`, `froxel_inject`, `volumetric_composite`, `rt_specular_half`, `terrain_translucent`, and `rain_streak`.
- **Supported emitters:** Held items (main/offhand + left-hand support), burning mobs, self-lit mobs (`Blaze`, `MagmaCube`, `GlowSquid` respecting `getDarkTicksRemaining()`, `Allay`, `Vex`), projectiles, dropped emissive/enchanted items, near-field mob eyes/emissive body parts, iridescent enchanted armor/gear, and `ExperienceOrb` lights synchronized to vanilla's `10.0 rad/s` (`(tickCount + pt) / 2.0f`) cadence with chaotic bright-green ↔ yellow-orange per-orb shimmer.
- **Self-shadow & contact shadow guardrails:** `traceDynamicLightVisibility` excludes `RT_MASK_ENTITY` for `DYN_LIGHT_FLAG_PLAYER_HELD | DYN_LIGHT_FLAG_ENTITY_EMITTER` (`stopShort = 0.15`) so self-lit mobs cast crisp shadows around cave walls without self-shadowing from their own body/tentacle OBBs. Actively glowing self-lit mobs skip dark AO capsules. Direct sun lighting adds 5-tap screen-space contact shadows on terrain (`!isEntityMat`) for crisp foot grounding without limb flicker.

### Stage 4 — Entity PBR (`MAT_ENTITY_METAL`), Forward Translucent/Emissive Pass & Native-Res HDR Hand
- **`VkGpuDevice` compiles 3 shader modules per eligible vanilla `RenderPipeline`:**
  1. **Base (`targetSignature == 0`):** GUI/HUD/inventory with `HYBRID_ENTITY_CAM_UBO` layout keep-alive.
  2. **MRT (`targetSignature == 1`):** Opaque entities (`matId = 8u` organic Burley diffuse, `matId = 9u` `MAT_ENTITY_METAL` metallic armor/golems/minecarts, `_isSelfLit` bioluminescent form/speckle contrast).
  3. **Forward HDR (`targetSignature == 3`, `buildForwardHdrFragmentShader`):** Used by `ForwardEntityPassManager` (replaying deferred blended/emissive world entities onto `hdrColor + gDepth` after `TranslucentPassManager`) and the native-res 1st-person hand pass (`renderItemInHand` onto `upscaledHdr + handDepth` before `PostProcessManager`). Handles `HYBRID_IS_EYES` (Spider/Enderman/Phantom/Warden/Drowned/Breeze), `HYBRID_IS_GLINT` (`VK_COMPARE_OP_EQUAL` with `RenderType`-matched `depthBias` and `sqrt` compensation for `(SRC_COLOR, ONE)`), directional subsurface scattering & Fresnel wet-gel optics on Slimes (`HybridForwardBlockPos`), luminous `ExperienceOrb` sprites, banners, sign text, and translucent particles.

### Known nuances
- **String-substitution coupling to vanilla MC GLSL:** `VkGpuDevice` relies on MC 1.21.11 core shader patterns (`"out vec4 fragColor;"`, `"color *= lightMapColor;"`, `"#version 330"`, `void main() {`, `apply_fog(...)`), verified across all patched variants whenever MC updates.

---

## 6. Native upscaler `native/upscaler/` (pure-FOSS FSR 3.1.4 core + optional DLSS dynamic plugin)

Files: `native/upscaler/CMakeLists.txt`, `cmake/ffx_sc_wrapper.py`, `src/{upscaler_jni,fsr3_backend,dlss_backend,dlss_plugin,ffx_provider_minimal}.{cpp,hpp}`, `src/dlss_plugin_api.h`, `src/upscaler_types.hpp`, `src/volk_loader_util.hpp`, `NativeUpscaler.java`, `UpscalerManager.java`.

- **Core library (`libvulkanmod_upscaler.so` on Linux x64 / `vulkanmod_upscaler.dll` on Windows x64):** Pure FOSS (AMD FidelityFX FSR 3.1.4 + `volk`, LGPL-3.0 + MIT). Conditionally bundled into the mod JAR under `natives/linux-x64/` and `natives/windows-x64/` when built; extracted with SHA-256 content caching to `<gameDir>/cache/vulkanmod/natives/<platform>/` to avoid Windows DLL file-locking issues. Override via `-Dvulkanmod.hybrid.nativeLibPath=<path>`.
- **Optional DLSS plugin (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`):** Built only with `-DVULKANMOD_BUILD_DLSS_PLUGIN=ON` and **never** bundled in the JAR. Loaded via `dlopen` (Linux) or `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` (Windows) when `upscaler=dlss`. Plugin path & runtime library directory (`libnvidia-ngx-dlss.so*` / `nvngx_dlss.dll`) are resolved in order: CLI `-D` → `vulkanmod_settings.json` → env vars (`VULKANMOD_DLSS_PLUGIN_PATH` / `VULKANMOD_DLSS_LIB_DIR`) → auto-discovery in `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`. Plugin ABI version: `VKMOD_DLSS_PLUGIN_ABI_VERSION = 2u` with `struct_size` validation.

### Commands to build the native libraries

**Linux x86_64:**
```bash
# Pure-FOSS FSR 3.1.4 core
cmake -S native/upscaler -B native/upscaler/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/upscaler/build

# Optional external DLSS plugin (requires your own NVIDIA DLSS SDK)
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_BUILD_DLSS_PLUGIN=ON
cmake --build native/upscaler/build
```

**Windows x86_64 (MSVC, from `x64 Native Tools Command Prompt for VS 2022`):**
```bat
REM Pure-FOSS FSR 3.1.4 core (auto-fetches volk + FidelityFX-SDK v1.1.4)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_FETCH_DEPS=ON
cmake --build native/upscaler/build-win64

REM Optional external DLSS plugin (links nvsdk_ngx_s.lib with matching /MT runtime)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DVULKANMOD_FETCH_DEPS=ON ^
  -DVULKANMOD_BUILD_DLSS_PLUGIN=ON -DVULKANMOD_DLSS_DIR=C:\path\to\DLSS
cmake --build native/upscaler/build-win64
```
On Windows, copy both `vulkanmod_dlss_plugin.dll` and `nvngx_dlss.dll` (from `DLSS\lib\Windows_x86_64\rel\`) into `.minecraft\config\vulkanmod\dlss\`.

### Key notes and pitfalls
1. **4 MiB large-stack worker for DLSS (`dlss_backend.cpp`, `runOnLargeStack`):** NGX calls overflow the default 1 MiB thread stack; a dedicated 4 MiB worker thread (`pthread_create` on Linux, `CreateThread` with `STACK_SIZE_PARAM_IS_A_RESERVATION` on Windows) runs init/create/resize/destroy calls.
2. **DLSS presets (`v310.9.16`):** `Preset C = 3` is selected for `"auto"` when `libnvidia-ngx-dlss.so.3.*` (Linux) or `nvngx_dlss.dll` with file version `3.x` where `x < 10` (Windows `GetFileVersionInfoW`) is found (else `E`), with fallback to `Default`.
3. **CMake shader compiler (`FidelityFX_SC`):** On Linux, `ffx_sc_wrapper.py` groups repeated `-DKEY=VAL` defines as `-DKEY={v1,v2,...}` for `FidelityFX_SC`. On Windows, `CMakeLists.txt` invokes `FidelityFX_SC.exe` directly.
4. **Vulkan format and layout contracts:**
   - **FSR 3** reads `depthR32f` (`R32_SFLOAT`, written directly by `volumetric_composite.comp`) and `reactiveMask` (`R8_UNORM`, written by `extract_reactive.comp`) in `SHADER_READ_ONLY_OPTIMAL`.
   - **DLSS** requires `hdrColor`, `gDepth`, `gMotion`, and `output` in `VK_IMAGE_LAYOUT_GENERAL`; `UpscalerManager` manually syncs `setCurrentLayout(GENERAL)` after dispatch.
   - **Infinite far plane & jitter:** passes `cameraNear = 0.05f`, `cameraFar = Float.MAX_VALUE`, `mvScale = (-renderWidth, -renderHeight)`, `jitter = (-currJitterX, -currJitterY)`.

---

## 7. Critical math invariants, optimizations and known nuances

1. **Vulkan viewport inverted along Y (`y = height, height = -height`):**
   - `ndc → uv`: `vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)`
   - `uv → ndc`: `vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0)`
   - Verified temporal jitter UV delta sign: `prevUV = uv - motion + vec2(currJx - prevJx, currJy - prevJy) / vec2(size)`.
2. **Infinite far plane (`GameRendererMixin`):**
   - `@Redirect` only overrides `getDepthFar()` **inside `getProjectionMatrix`**; `getDepthFar()` itself stays finite.
   - Sky ray reconstruction must sample **`z = 0.0` and `z = 0.5`**, never `z = 1.0` (`w == 0 → NaN`).
3. **Shadow stability and cave isolation (`ShadowMap.java`, `EnvironmentState.java`):**
   - `smoothDayTime` advances via `System.nanoTime()` (decoupled from 20 Hz `partialTick`).
   - **64-block snapped hysteresis anchor** (updated when `> 128 m` away) eliminates float32 drift.
   - **`disableCull()`** on `SOLID` (depth-only `shadow_terrain_solid.vsh`) is required for self-shadowing cave ceilings and interior walls.
   - **Depth bias** scales with **`SHADOW_Z_RANGE = 304`** (`-192..112`); recalculate bias in `direct_lighting.comp` and `evalSunShadowFast` if changed.
4. **IRC and Diffuse GI cleanliness:**
   - Solid blocks in IRC store `alpha = 0.0` (`sampleIrcAirOnly` divides by `ircVal.a`) — prevents 1-block wall leaks.
   - `Diffuse GI DDA` starts at **`t = 0.06`**, not at the end of SST (`1.45`).
   - `traceVoxelVisibility` skips `vCoord == startVoxel`.
5. **Float32 precision errors far from spawn:** water waves and cloud noise are wrapped relative to `camPos mod 64.0` / `mod 1024.0`.
6. **Resolved debug-view bug:** `gbuffer_debug.fsh:sampleLightGridCount` uses stride `cells[cellFlat * 16u]`.
7. **Porting checklist for Minecraft `26.1.2`:**
   - Adapt mixins (`LevelRendererMixin`, `GameRendererMixin`, `WindowMixin`, `DebugEntrySystemSpecsM`) and `BuildTask` / `WorldRenderer` / `FogType`.
   - Verify `VkGpuDevice.buildMrtFragmentShader` against updated vanilla GLSL.

---

## 8. Verification and benchmark reproduction commands

Canonical parameter block sizes (`shaders/include/hybrid/params.glsl` ↔ Java `PARAMS_BYTES`):
- `DirectLightManager.PARAMS_BYTES = 512` (`mat4 cloudShadowVP` @ `368`, `vec4 cloudShadowBounds` @ `432`, `mat4 currJitteredVP` @ `448`)
- `GiManager.PARAMS_BYTES = 352` (`GiManager.PREFILTER_PARAMS_BYTES = 32` via `HYBRID_GI_PREFILTER_PARAMS_FIELDS`)
- `VolumetricManager.PARAMS_BYTES = 544`
- `SvgfDenoiserManager.PARAMS_BYTES = 128`
- `PostProcessManager.PARAMS_BYTES = 48` / `UpscalerManager.PARAMS_BYTES = 48`
- `RtSpecularManager.PARAMS_BYTES = 384`
- `SharcRadianceCache.PARAMS_BYTES = 256`
- `RainParticleManager.PARAMS_BYTES = 608`
- `AtmosphereManager.PARAMS_BYTES = 512`
- `WeatherSimulationManager.PARAMS_BYTES = 256`

All commands are run from the repository root (`VulkanMod`):

```bash
# 1. Validate all 62 hybrid GLSL shaders (40 .comp, 11 .vsh, 11 .fsh; + 18 headers in include/hybrid/; 0 errors, no stray .spv)
for f in src/main/resources/assets/vulkanmod/shaders/hybrid/*.{comp,vsh,fsh}; do
  case "$f" in
    *.comp) stage=comp ;;
    *.vsh)  stage=vert ;;
    *.fsh)  stage=frag ;;
  esac
  glslangValidator -V --target-env vulkan1.2 -S "$stage" \
    -Isrc/main/resources/assets/vulkanmod/shaders/include \
    -o /dev/null "$f" || exit 1
done

# 2. Build the mod & run all 16+ JUnit 5 test classes
#    (CelestialStateTest, DynamicEntityLightManagerTest, EntityPartProxyCollectorTest,
#     FrameMetricsRingTest, GpuPassProfilerMathTest, HybridConfigTest, ModelPartMotionTrackerTest,
#     ParamWriterTest, PerfHudConfigTest, Phase4EntityPbrTest, RainPhysicsTest,
#     RenderRegionBuilderTest, RtTransformMathTest, ShaderContractTest, VoxelSectionDataTest,
#     WeatherPhysicsTest)
./gradlew --console=plain build

# 3. Run with Vulkan Validation Layers (e.g. showcase or cave_far scene)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=true \
  -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 \
  -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=showcase \
  -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify_showcase.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=180 \
  -Dvulkanmod.hybrid.autoQuit=true

# 4. Measure FPS at 3440x1440 (FSR 3.1.4, validation off) for a given scene
# Available benchScene values (33):
#   Original (14):  showcase, underwater, cave_far, cave_leak, cave, partial, sunroom, hall,
#                   night, forest, day, nether, end, death_respawn
#   Rain (5):       rain_normal, rain_heavy, rain_storm, rain_shelter, rain_motion
#   Sky/Cloud (14): sky_clear, sky_clear_sun, cloud_ref_clear, cloud_ref_rain,
#                   cloud_ref_thunder, cloud_partly, cloud_overcast, cloud_cb_anvil,
#                   weather_thunderstorm, sky_sunset_after_rain, night_full_moon,
#                   night_crescent_clouds, cloud_fast_wind, cloud_flythrough
# To override time of day add: -Dvulkanmod.hybrid.testDayTime=1000 (or 6000 / 11400 / 12000 / 18000)
./gradlew --console=plain runClient \
  -Dvulkanmod.validation=false \
  -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 \
  -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=forest \
  -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/bench_forest.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=200 \
  -Dvulkanmod.hybrid.autoQuit=true
```
