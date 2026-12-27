# VulkanMod Hybrid Path Tracer

> An experimental fork of [VulkanMod](https://github.com/xCollateral/VulkanMod) that renders Minecraft with a hybrid path tracer — no `VK_KHR_ray_tracing_pipeline`, no RT cores required.

The renderer rasterizes the world into a half-resolution G-buffer, then does the expensive lighting work in compute shaders: a toroidal `128³` voxel grid, 2-cascade amortized `D16_UNORM` shadow maps, ReSTIR DI for emissive blocks, one-bounce IRC and half-res diffuse GI traced with DDA, SVGF denoising, NUBIS-style clouds, `128×64×64` froxel fog, near-field block fog with underwater god-rays, a single-pass dual-source translucent pass, and a single upscale to native resolution with FSR 3.1.4 or DLSS 3. The final image goes through 5-pass bloom, adaptive exposure, and AgX tonemapping directly to the swapchain.

![license](https://img.shields.io/badge/license-LGPL--3.0-blue)
![minecraft](https://img.shields.io/badge/minecraft-1.21.11-green)

**Status:** active development on Minecraft `1.21.11` (`hybrid-path-tracer` branch). The target is 70+ FPS at 3440×1440 on an RTX 2070 Super. Expect occasional rough edges as features continue to evolve.

## Features

- **Half-res G-buffer** (`0.5` scale by default, e.g. `1720×720` → `3440×1440`) with albedo, normal + material IDs + skylight, exact per-limb entity motion vectors, emissive and depth.
- **Physically-based entity rendering** — per-`ModelPart` affine motion vectors (`192` limb slots) & anti-aliased skin sampling, articulated entity/1st-person player OBB shadows (hardware RT when available, oriented CSM proxies otherwise), dynamic entity lighting (held torches/items, burning & self-lit mobs, mob eyes, iridescent enchanted gear, vanilla-tempo shimmering XP orbs) and analytical AO capsules, metallic entity PBR (`MAT_ENTITY_METAL`), deferred forward-HDR translucent/emissive replay (Slime gel SSS, glowing eyes, enchantment glint, sign text), and a native-resolution linear-HDR 1st-person hand pass.
- **2-cascade shadow maps (`D16_UNORM`) + optional Vulkan RT** — `4096²` near cascade (configurable `1024..8192`) + `2048²` amortized far cascade (every 4th frame) + conditional `1024²` colored shadow map for stained glass, plus optional hardware RT acceleration (`rt/*`: BLAS/TLAS, `SHaRC` radiance cache, half-res `Hi-Z SSR`/`RT` specular reflections).
- **Voxel world** — `128³` toroidal grid with 8 voxel types (plus `2×2×2` octant masks `vtype = 8` and water-tagged `vtype = 3`). Fences, slabs, torches and other partial blocks store a `1/16`-precision AABB packed into 24 bits, so they cost no extra VRAM.
- **Light grid** — `64×32×64` cells, up to 15 emitters per cell (`71` explicit emissive color overrides), rebuilt only when the world signature changes.
- **Direct lighting** — ReSTIR DI over emissive blocks, dynamic entity lights with RT/voxel shadows, `5×5` tent PCF near sun shadows (`textureGather`), `3×3` far-cascade PCF, and screen-space contact shadows.
- **Global illumination** — one-bounce IRC in the voxel grid and half-res diffuse GI with screen-space tracing, both sampled through the same voxel DDA (with optional SHaRC/RT bounce).
- **SVGF denoiser** — temporal accumulation and three à-trous passes (`step = 1, 2, 5`) at render resolution.
- **Physical atmosphere, clouds, weather & GPU rain** — Hillaire 2020 sky/aerial/lunar LUTs, 3-axis weather + split volumetric cloud raymarch/resolve + `512²` Beer Shadow Map, `128×64×64` froxel fog, world-anchored `128×64×128` near-field block fog with underwater absorption/caustics/god-rays, and post-upscale GPU-driven rain streaks/splashes/ripples.
- **Translucent pass** — single-pass dual-source blended water refraction, stained glass tinting, ice/slime/honey volumetric absorption, and Nether portal glow on top of the opaque HDR buffer.
- **Upscaling** — pure-FOSS FSR 3.1.4 core upscaler by default (Linux & Windows x64), optional separate DLSS 3 dynamic plugin (with automatic discovery in `config/vulkanmod/dlss/`), bilinear fallback, and an `R8_UNORM` reactive mask.
- **Post-processing** — 5-pass bloom (`bloom_downsample` / `bloom_upsample` from `upscaledHdr`), GPU-owned adaptive exposure (`exposure_adapt.comp`), and AgX tonemapping via `tonemap_present.fsh`, with the HUD drawn at native resolution.
- **In-game UI & Performance Metrics HUD** — Path Tracing settings page at `Options -> Path Tracing`, persisted in `vulkanmod_settings.json`, supporting live ON/OFF toggling at runtime and overridable with `-Dvulkanmod.hybrid.*` flags; plus a built-in pinned top-corner **Performance Metrics HUD** (`Alt+F9` to toggle, `Alt+Shift+F9` to cycle `Compact / Standard / Detailed`, configurable under `Options -> Other`) displaying live FPS (`Avg / 1% / 0.1% low / σ`), bottleneck detection, real-time frametime/GPU/CPU graphs, 22-pass GPU breakdown, CPU stage timings, frametime histogram, and `VK_EXT_memory_budget` VRAM telemetry.
- **Low-latency frame pacing** — Reflex-style adaptive JIT pacing with post-fence input polling (`-Dvulkanmod.lowLatencyPacing=false` to disable), `FIFO_RELAXED` adaptive VSync support, GPU-semaphore chunk uploads, and budgeted chunk rebuild scheduling to eliminate micro-stutters.
- **Dimensions** — Overworld, Nether, and End lighting/fog/exposure support.
- **Debug views** — albedo, normals, motion, emissive, shadow, voxel occupancy, GI and sun.

## Requirements

| Component | Version / note |
| --- | --- |
| Minecraft | `1.21.11` |
| Fabric Loader | `0.18.4` or newer |
| Fabric API | `0.140.0+1.21.11` |
| Java | 21 |
| GPU | Vulkan 1.2+ capable. RT cores are **not** required |
| OS | Linux x86_64 and Windows x86_64 supported for the native upscaler |
| DLSS | NVIDIA RTX GPU with a recent driver + optional external DLSS plugin (`vulkanmod_dlss_plugin.dll` / `libvulkanmod_dlss_plugin.so`) |

## Quick start

### Build the mod

Gradle requires **JDK 21** (newer JDKs such as JDK 27 are not supported by Gradle 9.2.1's Groovy compiler). Point `JAVA_HOME` at JDK 21 if your default JDK is different:

```bash
JAVA_HOME=/path/to/jdk-21 ./gradlew build
```

The jar ends up in `build/libs/`. Drop it into `.minecraft/mods` together with Fabric Loader and Fabric API.

### Run from source

Hybrid Path Tracing is **enabled by default** (`hybridEnabled = true` in `vulkanmod_settings.json`) and can be toggled on/off live in-game under **`Options -> Path Tracing`**:

```bash
JAVA_HOME=/path/to/jdk-21 ./gradlew runClient
```

To force stock VulkanMod at startup, pass `-Dvulkanmod.hybrid=false` (or disable **Hybrid Path Tracing** in `Options -> Path Tracing`). All `-Dvulkanmod.*` properties are forwarded to every `JavaExec` task by `build.gradle`, so the same flags work for `runClient` and for a packaged jar.

## Configuration

Most path-tracing settings can be changed in-game under **`Options -> Path Tracing`** (stored in `vulkanmod_settings.json`). Any `-Dvulkanmod.hybrid.*` JVM flag overrides the saved config value at startup.

| Flag | Default | Description |
| --- | --- | --- |
| `-Dvulkanmod.hybrid=<bool>` | `true` | Enables the hybrid renderer (live-toggleable in `Options -> Path Tracing`; auto-disabled if GPU lacks required Vulkan 1.2 features) |
| `-Dvulkanmod.hybrid.scale=<f>` | `0.5` | Render scale in `[0.25, 1.0]` |
| `-Dvulkanmod.hybrid.shadowResolution=<n>` | `4096` | Near shadow map resolution in `[1024, 8192]` |
| `-Dvulkanmod.hybrid.upscaler=<m>` | `fsr3` | `fsr3`, `dlss`/`dlss3`, `none`/`off`/`bilinear` |
| `-Dvulkanmod.hybrid.dlssPreset=<p>` | `auto` | `auto`, `c`, `e`, `f`, `j`, `k` |
| `-Dvulkanmod.hybrid.dlssPluginPath=<path>` | auto | Optional override path to `libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll` (also auto-discovered in `config/vulkanmod/dlss/`, `config/vulkanmod/`, `mods/`, `natives/`) |
| `-Dvulkanmod.hybrid.dlssLibDir=<path>` | auto | Optional override directory for `libnvidia-ngx-dlss.so*` / `nvngx_dlss.dll` (auto-discovered alongside the plugin and in `config/vulkanmod/dlss/`) |
| `-Dvulkanmod.hybrid.nativeLibPath=<path>` | none | Explicit path to `libvulkanmod_upscaler.so` / `vulkanmod_upscaler.dll` |
| `-Dvulkanmod.hybrid.ngxDebugLogging=true` | `false` | Enables verbose NVIDIA NGX debug logging in the optional DLSS plugin |
| `-Dvulkanmod.hybrid.sharpness=<f>` | `0.2` | Upscaler sharpness in `[0.0, 1.0]` |
| `-Dvulkanmod.hybrid.blockFog=<bool>` | `true` | Enables the world-anchored near-field block-light volumetric field |
| `-Dvulkanmod.hybrid.blockFogCalibration=<f>` | `40.0` | Global calibration scalar for block-fog in-scatter radiance in `[0, 1024]` |
| `-Dvulkanmod.hybrid.debugView=<v>` | `lit` | `lit`, `quad`, `albedo`, `normal`, `motion`, `emissive`, `shadow`, `voxel`, `gi`, `sun` |
| `-Dvulkanmod.validation=true` | `false` | Enables Vulkan validation layers |
| `-Dvulkanmod.hybrid.benchScene=<s>` | none | Builds a benchmark scene and removes the FPS cap |
| `-Dvulkanmod.hybrid.testWindowSize=WxH` | none | Forces a borderless window of the given size |
| `-Dvulkanmod.hybrid.autoScreenshot=<path>` | none | Saves a screenshot after a fixed number of frames |
| `-Dvulkanmod.hybrid.autoQuit=true` | `false` | Quits after the last screenshot and benchmark printout |
| `-Dvulkanmod.hybrid.benchLogFrames=true` | `false` | Logs per-frame timings (`22` profiler passes), average FPS and 1% low |
| `-Dvulkanmod.lowLatencyPacing=<bool>` | `true` | Reflex-style adaptive JIT pacing + post-fence input polling |
| `-Dvulkanmod.perfHud.mode=<m>` | `off` | Performance HUD preset: `off`, `compact`, `standard`, `detailed` (`Alt+F9` / `Alt+Shift+F9`) |
| `-Dvulkanmod.perfHud.corner=<c>` | `top_left` | Performance HUD corner: `top_left`, `top_right` |
| `-Dvulkanmod.perfHud.opacity=<n>` | `75` | Background opacity `[30, 95]`% (`scale` `[60, 120]`%, `refreshMs` `[100, 500]`, `showInF3`) |

The complete list — including camera overrides and screenshot bursts — is in the architecture document linked below. For optional DLSS support without CLI flags, place the separately built plugin (`vulkanmod_dlss_plugin.dll` on Windows or `libvulkanmod_dlss_plugin.so` on Linux) — plus `nvngx_dlss.dll` on Windows — into `.minecraft/config/vulkanmod/dlss/` and select **DLSS 3** in `Options -> Path Tracing`.

## How it works

1. Camera matrices are jittered with a Halton(2,3) sequence, per-`ModelPart` entity motion (`192` slots) and dynamic entity lights/capsules (`32`/`32`) are gathered, and the voxel grid / light grid / RT BLASes are updated.
2. A 2-cascade `D16_UNORM` sun shadow map is rendered (`4096²` near + `2048²` amortized far, culling disabled for solid cave ceilings), optionally with a `1024²` colored shadow map.
3. The opaque world and opaque entities are rasterized into the half-res MRT G-buffer (translucent terrain and blended/emissive entities are deferred), followed by the 0-lag post-GBUFFER TLAS build (including up to `512` articulated entity/player OBB proxies).
4. Pre-Window A (`atmo_skyview`, `cloud_prep`, `atmo_env_oct`) and overlapped compute Windows A/B run ReSTIR DI, IRC (`1/4` air voxels/frame), `128×64×64` froxel inject/raymarch, block fog update/march, SHaRC, split cloud raymarch/resolve, aerial perspective LUT, Hi-Z/specular classification, and direct lighting (`5×5` tent PCF near + `3×3` far + RT entity shadows + dynamic entity lights + terrain SSCS).
5. Half-res diffuse GI is traced and prefiltered, SVGF temporally accumulates and runs three à-trous passes (`1, 2, 5`), and half-res specular reflections are traced and denoised.
6. Volumetric composite combines opaque lighting, sky/clouds, froxel fog, and block fog while writing `depthR32f`, sky/cloud motion, and initial reactive alpha.
7. The single-pass dual-source translucent pass draws water, stained glass, gel and portals onto `hdrColor`, followed by `ForwardEntityPassManager` replaying deferred blended/emissive entities (Slime gel, glowing eyes, enchantment glint, sign text, XP orbs, particles) onto `hdrColor + gDepth`.
8. `extract_reactive.comp` produces the `R8_UNORM` reactive mask and FSR 3.1.4 (or DLSS 3) upscales to native resolution.
9. `RainParticleManager` draws GPU-simulated rain streaks/splashes onto `upscaledHdr`, followed by the native-resolution linear-HDR 1st-person hand pass (`upscaledHdr + handDepth`).
10. `PostProcessManager` runs 5-pass bloom from `upscaledHdr`, adaptive exposure, and AgX tonemapping via `tonemap_present.fsh`, then the HUD and debug views are drawn at native resolution.

The full breakdown — buffer layouts, bit packing, shader invariants, and the entity rendering pipeline — is in [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md). Concise contributor/agent guardrails are in [AGENTS.md](AGENTS.md).

Use the [Graphify code map](graphify-out/GRAPH_REPORT.md) to trace a rendering pass from its Java manager to its GLSL shaders or follow an upscaler call into native code.

## Benchmarks

`HybridBenchmarkHelper` supports 33 reproducible scenes across original lighting (14), rain (5), and sky/cloud/weather (14) presets (see [HYBRID_PATH_TRACER_ARCHITECTURE.md](HYBRID_PATH_TRACER_ARCHITECTURE.md) for the full list).

```bash
./gradlew runClient \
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

Add `-Dvulkanmod.hybrid.testDayTime=1000` (or `6000`, `11400`, `12000`, `18000`) to pin the time of day.

## Building the native upscaler

The core native library (`libvulkanmod_upscaler.so` on Linux / `vulkanmod_upscaler.dll` on Windows) is **pure FOSS** (AMD FidelityFX FSR 3.1.4 + `volk`, LGPL-3.0 + MIT) and contains **no proprietary NVIDIA DLSS SDK code**. When present at build time, Gradle bundles them into the mod JAR under `natives/linux-x64/` and `natives/windows-x64/`. You can also override the path at runtime with `-Dvulkanmod.hybrid.nativeLibPath=<path>`.

The optional NVIDIA DLSS backend is isolated in a **separate dynamic plugin** (`libvulkanmod_dlss_plugin.so` / `vulkanmod_dlss_plugin.dll`) that is **never** bundled in the mod JAR.

### Linux x86_64

Prerequisites: CMake 3.21+, Ninja, GCC/Clang, JDK 21 (JNI headers), Python 3, and either local `FidelityFX-SDK` + `volk` checkouts (or `-DVULKANMOD_FETCH_DEPS=ON`).

```bash
# Pure-FOSS core (FSR 3.1.4 + volk)
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADIANTE_EXTERN_DIR=/path/to/extern   # or -DVULKANMOD_FETCH_DEPS=ON
cmake --build native/upscaler/build

# With optional external DLSS plugin (requires your own NVIDIA DLSS SDK)
cmake -S native/upscaler -B native/upscaler/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVULKANMOD_BUILD_DLSS_PLUGIN=ON \
  -DVULKANMOD_DLSS_DIR=/path/to/DLSS      # or -DRADIANTE_EXTERN_DIR=/path/to/extern
cmake --build native/upscaler/build
```

Place `native/upscaler/build/libvulkanmod_dlss_plugin.so` into `.minecraft/config/vulkanmod/dlss/` (or pass `-Dvulkanmod.hybrid.dlssPluginPath=<path>` / `VULKANMOD_DLSS_PLUGIN_PATH`).

### Windows x86_64 (MSVC)

Native Windows builds require **MSVC** (MinGW cross-compilation is not supported for NVIDIA's MSVC-built `nvsdk_ngx_*.lib` static libraries).

Prerequisites:
- **Visual Studio 2022 Build Tools** (Desktop development with C++ + Ninja)
- **LunarG Vulkan SDK** (sets `VULKAN_SDK`)
- **JDK 21** (`JAVA_HOME` pointing to JDK 21)
- **CMake 3.21+**
- *(Optional, for DLSS)* Official **[NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS)** cloned locally (contains `include/nvsdk_ngx*.h`, `lib/Windows_x86_64/x64/nvsdk_ngx_s.lib`, and `lib/Windows_x86_64/rel/nvngx_dlss.dll`)

Open **`x64 Native Tools Command Prompt for VS 2022`** in the repository root:

```bat
REM 1. Pure-FOSS core (FSR 3.1.4 + volk -> native\upscaler\build-win64\vulkanmod_upscaler.dll)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DVULKANMOD_FETCH_DEPS=ON
cmake --build native/upscaler/build-win64

REM 2. Optional: also build the external DLSS plugin (vulkanmod_dlss_plugin.dll)
cmake -S native/upscaler -B native/upscaler/build-win64 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DVULKANMOD_FETCH_DEPS=ON ^
  -DVULKANMOD_BUILD_DLSS_PLUGIN=ON ^
  -DVULKANMOD_DLSS_DIR=C:\path\to\DLSS
cmake --build native/upscaler/build-win64

REM 3. Build the mod JAR (automatically bundles build-win64\vulkanmod_upscaler.dll, never the DLSS plugin)
set JAVA_HOME=C:\path\to\jdk-21
gradlew.bat build
```

**Enabling DLSS on Windows without CLI flags:**
1. Copy `build\libs\VulkanMod-*.jar` into `.minecraft\mods\` (together with Fabric Loader + Fabric API).
2. Copy **both** of the following files into `.minecraft\config\vulkanmod\dlss\` (also searched in `config\vulkanmod\`, `mods\`, `natives\`):
   - `native\upscaler\build-win64\vulkanmod_dlss_plugin.dll`
   - `C:\path\to\DLSS\lib\Windows_x86_64\rel\nvngx_dlss.dll`
3. Launch Minecraft, open **`Options -> Video Settings -> Path Tracing`**, set **Upscaler** to **DLSS 3**, click **Apply**, and restart once.

## Tests

Run all 15 JUnit 5 test classes (`CelestialStateTest`, `DynamicEntityLightManagerTest`, `EntityPartProxyCollectorTest`, `FrameMetricsRingTest`, `GpuPassProfilerMathTest`, `HybridConfigTest`, `ModelPartMotionTrackerTest`, `ParamWriterTest`, `PerfHudConfigTest`, `Phase4EntityPbrTest`, `RainPhysicsTest`, `RtTransformMathTest`, `ShaderContractTest`, `VoxelSectionDataTest`, `WeatherPhysicsTest`) and full build with:

```bash
JAVA_HOME=/path/to/jdk-21 ./gradlew test build
```

## Known limitations

- The entity/block-entity MRT wrapper derives normals from `dFdx`/`dFdy`, so models get flat per-triangle normals and no normal maps. Reactive mask wake rejection mitigates ghosting on moving mobs.
- That wrapper patches vanilla shader source with string replacements. A Minecraft update that changes the shader sources will break it until the patterns are updated.
- Native upscaler binaries target Linux x86_64 and Windows x86_64. Other platforms (macOS/ARM) fall back to bilinear (`-Dvulkanmod.hybrid.upscaler=none`).
- Rebuilding the pure-FOSS core library requires `FidelityFX-SDK` and `volk` (auto-fetched with `-DVULKANMOD_FETCH_DEPS=ON`). Building the optional DLSS plugin additionally requires the proprietary NVIDIA DLSS SDK.
- There is no hardware ray tracing, so reflections and off-screen lighting are approximations.

## License

This fork is distributed under the **GNU Lesser General Public License v3.0**, the same license as upstream VulkanMod. See [LICENSE](LICENSE).

Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

- [VulkanMod](https://github.com/xCollateral/VulkanMod) by Collateral and contributors — the renderer this fork is built on.
- [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) for FSR 3.1.4.
- [NVIDIA DLSS SDK](https://developer.nvidia.com/rtx) for the optional DLSS backend.
- [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers).
