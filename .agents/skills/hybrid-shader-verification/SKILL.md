---
name: hybrid-shader-verification
description: >-
  Runs offline Vulkan 1.2 / SPIR-V 1.5 shader compilation across all 62 VulkanMod
  hybrid shaders (77 macro variants), scans cloud/atmosphere/froxel SPIR-V for
  OpSRem/OpSMod, performs Java/LWJGL static pre-handoff checks and offline Python
  numerical forensics, and provides host Gradle, glslangValidator, VVL, cloud
  harness, and benchScene verification commands. Use this skill whenever modifying
  GLSL shaders, Vulkan/LWJGL rendering code, UBO/SSBO parameter layouts, or
  preparing a GPU verification and signed git commit handoff.
---

# Hybrid Shader & Pre-Handoff Verification

Run this runbook after editing any shader under `src/main/resources/assets/vulkanmod/shaders/hybrid/` or `include/hybrid/`, or any Java/Vulkan rendering pass, before handing off to the user for host GPU testing and `git commit -S`.

## 1. Offline Vulkan 1.2 / SPIR-V 1.5 Compilation & `OpSRem`/`OpSMod` Scan

Execute the bundled compiler wrapper (pure Python 3 stdlib + `ctypes`, auto-discovers LWJGL's `libshaderc.so` from `--shaderc` / `SHADERC_LIB` → `build/processIncludeJars/lwjgl-shaderc-*-natives-linux.jar` → `~/.gradle/caches`):

```bash
python3 .agents/skills/hybrid-shader-verification/scripts/compile_hybrid_shaders.py
```

Expected passing summary:

```text
Compiled 62 shaders / 77 variants: 0 errors, 0 warnings
```

- **Exact 77 variants (mirrors `ShaderContractTest.java`):**
  - Default (`[]` or `HYBRID_USE_RT=0`) for all **62** shaders (`40 .comp`, `11 .vsh`, `11 .fsh`).
  - `HYBRID_USE_RT=1, HYBRID_RT_POSITION_FETCH=0` for the **10** RT-capable shaders.
  - `HYBRID_USE_RT=1, HYBRID_RT_POSITION_FETCH=1` for the **5** position-fetch shaders.
- **SPIR-V signed modulo audit (`cloud_*.comp`, `atmo_*.comp`, `froxel_*.comp`):**
  - Fails on **any** `OpSRem` (`138`) (NVIDIA UB on negative operands without `VK_KHR_maintenance8` → 90° sky seams).
  - Fails on **any** `OpSMod` (`139`) outside the single known-benign allowlisted site: `cloud_temporal_resolve.comp:311` (`tPx % checkerDim`, where `tPx = ivec2(gl_GlobalInvocationID.xy) >= 0` and `checkerDim = clamp(pc.z, 1, 4)`).
- Useful flags:
  - Fast targeted check: `python3 .agents/skills/hybrid-shader-verification/scripts/compile_hybrid_shaders.py cloud_*.comp`
  - Optimized compile pass: `--optimize`
  - Zero-allowlist check: `--strict-opsrem`
  - Report all 62 shaders' opcode counts: `--scan-all`

## 2. Offline Java / LWJGL / GLSL Static Pre-Handoff Checklist

Run these static checks in the workspace before declaring code ready for host compilation:

```bash
# 1. LWJGL Sync2 KHR buffer .get() returns non-KHR Vulkan 1.3 base types (VkDependencyInfo, VkImageMemoryBarrier2, VkBufferMemoryBarrier2)
rg -n 'Vk(DependencyInfo|ImageMemoryBarrier2|BufferMemoryBarrier2)KHR\s+[A-Za-z0-9_]+\s*=.*\.get\(' src/main/java

# 2. Invalid Vulkan enum & FastUtil Stack traps (it.unimi.dsi.fastutil.Stack has no .size())
rg -n 'VK_COMPARE_OP_LEQUAL' src/main/java
rg -n '\bStack\b.*\.size\(\)|stack\.size\(\)' src/main/java

# 3. GLSL UB: smoothstep(edge0, edge1, x) with numeric literal edge0 >= edge1
python3 -c '
import re, pathlib
pat = re.compile(r"smoothstep\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,")
for p in sorted(pathlib.Path("src/main/resources/assets/vulkanmod/shaders").rglob("*")):
    if p.suffix in {".comp", ".vsh", ".fsh", ".glsl"}:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m in pat.finditer(line):
                if float(m.group(1)) >= float(m.group(2)):
                    print(f"{p}:{i}: reversed smoothstep({m.group(1)}, {m.group(2)}, ...)")
'

# 4. B10G11R11 (r11f_g11f_b10f) writers must sanitize NaN/Inf/negatives and clamp <= 65024.0 (e.g. <= 65000.0 / sanitizeRgb)
rg -n 'r11f_g11f_b10f' src/main/resources/assets/vulkanmod/shaders/hybrid/
```

Additional mandatory static verifications:
- **MC `1.21.11` & LWJGL `3.3.3` signatures:** Whenever calling a non-trivial Minecraft or LWJGL method, verify exact descriptors against cached JARs with `javap`:
  ```bash
  javap -cp build/processIncludeJars/lwjgl-vulkan-3.3.3.jar org.lwjgl.vulkan.KHRDynamicRendering
  ```
- **UBO/SSBO lockstep:** If any parameter struct or `PARAMS_BYTES` changed, verify all 5 sites match in the same change:
  1. [params.glsl](file:///home/quartix/Projects/mc-vk-path-tracer/VulkanMod/src/main/resources/assets/vulkanmod/shaders/include/hybrid/params.glsl)
  2. Java Manager (`PerFrameParamBuffer` + `ParamWriter.finish(PARAMS_BYTES)`)
  3. [ParamWriterTest.java](file:///home/quartix/Projects/mc-vk-path-tracer/VulkanMod/src/test/java/net/vulkanmod/vulkan/hybrid/ParamWriterTest.java)
  4. [ShaderContractTest.java](file:///home/quartix/Projects/mc-vk-path-tracer/VulkanMod/src/test/java/net/vulkanmod/vulkan/hybrid/ShaderContractTest.java)
  5. `AGENTS.md` §3–§4

## 3. Offline Quantitative Python Forensics Pattern

When diagnosing visual or numerical GPU artifacts in an offline sandbox (no Vulkan GPU), verify hypotheses quantitatively in Python before editing shaders:

- **Screenshot inspection (RGB / luminance / 2D-FFT):** Load user-provided PNGs with `PIL`/`numpy` to measure per-channel min/max/percentiles, detect fireflies (`> 99.9th` percentile spikes), check checkerboard / Bayer / temporal striping via 2D FFT peak ratios, or measure sky/horizon seam discontinuity at exact pixel rows/columns.
- **AgX tonemap & FWHM simulation:** Replicate `tonemap_present.fsh` AgX curve + exposure bounds in Python to predict post-tonemap contrast, rain streak FWHM (`>= 0.5–0.7 px`), or cloud highlight rolloff before touching GLSL constants.
- **Bit-packing & precision sweeps:** Simulate FP16 (`np.float16`), `B10G11R11` (`max = 65024.0`, 5-bit exponent / 6-6-5 mantissa), `Q8.8` `resState` bounds, and `gNormalMat.a = float(matId) + skyLightNorm * (15.0 / 16.0)` round-trip error across edge values (`0.0`, `1.0`, `matId = 0..15`) to confirm zero quantization bleed or overflow.

## 4. Host Build, Shader, VVL & Benchmark Commands

Provide raw copy-pasteable `bash` commands (never blockquote-prefixed). Always set `JAVA_HOME=/usr/lib/jvm/java-21-openjdk` on the host (default host JVM is JDK 27, which breaks Gradle 9.2.1 Groovy on `build.gradle`). **Never run two `./gradlew runClient` instances concurrently.**

### 4.1 Full `glslangValidator` Loop (62 shaders + 18 headers)

```bash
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
```

### 4.2 Host Build & JUnit 5 Suite (16 Test Classes)

```bash
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew --console=plain build
```

Test classes verified by `build` / `test`:
`RenderRegionBuilderTest`, `FrameMetricsRingTest`, `PerfHudConfigTest`, `CelestialStateTest`, `DynamicEntityLightManagerTest`, `EntityPartProxyCollectorTest`, `GpuPassProfilerMathTest`, `HybridConfigTest`, `ModelPartMotionTrackerTest`, `ParamWriterTest`, `Phase4EntityPbrTest`, `RainPhysicsTest`, `RtTransformMathTest`, `ShaderContractTest`, `VoxelSectionDataTest`, `WeatherPhysicsTest`.

### 4.3 Vulkan Validation Layers (VVL) Check

```bash
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew --console=plain runClient \
  -Dvulkanmod.validation=true -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=showcase -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/verify.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=180 -Dvulkanmod.hybrid.autoQuit=true
```

- Enforce **0 runtime VVL errors**.
- Filter the pre-existing MC `1.21.11` Blaze3D shutdown warning (`VUID-vkDestroyDevice-device-05137`: ~1347 vanilla buffers freed after `Vulkan.cleanUp()`) separately from runtime validation checks.

### 4.4 Fast Cloud & Atmosphere Harness

```bash
JAVA_HOME=/usr/lib/jvm/java-21-openjdk scripts/verify_clouds.sh --quick --skip-build
```

- Flags: `--quick` | `--full`, `--skip-build`, `--skip-vvl`, `--world <name>`, `--out-dir <dir>`.

### 4.5 Steady-State Performance & Visual Benchmark (`33` Valid `benchScene` Values)

```bash
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew --console=plain runClient \
  -Dvulkanmod.validation=false -Dvulkanmod.hybrid=true \
  -Dvulkanmod.hybrid.scale=0.5 -Dvulkanmod.hybrid.upscaler=fsr3 \
  -Dvulkanmod.hybrid.testWindowSize=3440x1440 \
  -Dvulkanmod.hybrid.benchScene=forest -Dvulkanmod.hybrid.benchLogFrames=true \
  -Dvulkanmod.hybrid.autoScreenshot=/tmp/bench_forest.png \
  -Dvulkanmod.hybrid.autoScreenshotFrames=200 -Dvulkanmod.hybrid.autoQuit=true
```

Valid `-Dvulkanmod.hybrid.benchScene=<name>` values (**33** total):
- **Original (14):** `showcase`, `forest`, `day`, `night`, `hall`, `sunroom`, `cave`, `cave_far`, `cave_leak` *(0% Overworld leak invariant)*, `partial`, `underwater`, `nether`, `end`, `death_respawn`
- **Rain (5):** `rain_normal`, `rain_heavy`, `rain_storm`, `rain_shelter`, `rain_motion`
- **Sky/Cloud (14):** `sky_clear`, `sky_clear_sun`, `cloud_ref_clear`, `cloud_ref_rain`, `cloud_ref_thunder`, `cloud_partly`, `cloud_overcast`, `cloud_cb_anvil`, `weather_thunderstorm`, `sky_sunset_after_rain`, `night_full_moon`, `night_crescent_clouds`, `cloud_fast_wind`, `cloud_flythrough`

Always verify `benchScene=cave_leak` preserves the **0% Overworld cave light-leak invariant** after lighting, sky, atmosphere, RT, or voxel edits.

## 5. Doc-Sync & Atomic GPG-Signed Commit Handoff

Only after the user confirms host GPU verification passed:
1. Confirm docs are synced (`HYBRID_PATH_TRACER_ARCHITECTURE.md`, `AGENTS.md` §3–§4 if contracts changed, and `README.md` if user-facing behavior changed).
2. Inspect `git status` to ensure zero `__pycache__/`, `.spv`, or untracked scratch files are staged.
3. Provide an atomic GPG-signed commit command naming the exact modified files (**never** `--no-gpg-sign`):

```bash
git add <exact-file-1> <exact-file-2> && git commit -S -m "<concise commit message>"
```
