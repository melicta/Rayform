---
description: VulkanMod Hybrid Path Tracer hardware target, physical rendering standards, host build constraints, and lockstep contracts.
---

# VulkanMod Hybrid Path Tracer — Engineering Standards

## 1. Hardware Priority & Performance Gating
- Primary optimization target: **NVIDIA Turing (`RTX 2070 Super`) @ `3440×1440` (`0.5×` internal), `RD = 32` (`512 m`), `RT Radius = 20` (`336 m` TLAS), `RT_MODE = HYBRID`**.
- Before implementing major features, quantify expected GPU ms, CPU ms, VRAM MB, `1% low` risk, and FPS delta; evaluate RT-core offload opportunities where beneficial.
- Gate heavy optional features (`> 1–2%` FPS cost) behind opt-in settings/CLI toggles.

## 2. Physical Rendering Discipline (Zero Artistic Crutches)
- Never implement atmosphere, aerial perspective, volumetric fog, crepuscular shafts, or clouds as screen-space hacks or artistic RGB color-blending tints (no hardcoded sunset/overcast tints, no soot storm albedo, no `^1.35` distortion, no red-channel monochrome copies, no double-counted rain extinction).
- Enforce radiative transfer invariants: unit-normalized phase ($\int_{4\pi} P\,d\Omega = 1$), per-channel energy conservation ($\sigma_s(\lambda) = \omega_0 \sigma_t(\lambda)$, $\omega_0 \le 1$; cloud liquid water $\omega_0 \in [0.98, 0.999]$ darkened via $\tau$ + upper-deck shading), exact `ATMO_SPEC_UNIT_RGB` normalization when round-tripping Rec.709 RGB through 8-band spectral, and gapless non-overlapping volumetric domains (`[0.5..froxelSkyEnd]` vs `[froxelSkyEnd..cloudBase]`).
- Match vanilla gameplay animation tempos (`(entity.tickCount + pt) * 0.05f` so effects freeze on pause / `/tick freeze`).
- Treat `run/references/` shaders strictly as read-only study material; never copy blindly or redistribute private references.

## 3. Host Build, Runtime, Lockstep & Diagnostics Constraints
- **JDK 27 Host Trap:** Host default JVM is JDK 27 (crashes Gradle 9.2.1 Groovy on `build.gradle` recompilation). Direct `./gradlew` invocations MUST set `JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew ...`; `scripts/verify_clouds.sh` auto-detects JDK 21 automatically when `JAVA_HOME` is unset. **Never edit `build.gradle`** just to pass launch args (use `-Dvulkanmod.hybrid.autoLoadWorld=<save>` instead).
- **Verification Baseline & UBO/SSBO Lockstep:** Keep all `62` hybrid shaders (`77` variants) compiling cleanly to Vulkan 1.2 SPIR-V and all `16` JUnit test classes passing. Every `PARAMS_BYTES` or field change MUST update `params.glsl`, the Java Manager (`ParamWriter.finish`), `ParamWriterTest.java`, `ShaderContractTest.java`, and `AGENTS.md` §4 in the same change.
- **VVL Baseline:** MC `1.21.11` Blaze3D frees ~1347 vanilla buffers after `Vulkan.cleanUp()` (`VUID-vkDestroyDevice-device-05137`); filter that shutdown warning separately and enforce **0 runtime VVL errors**.
- **Native Upscaler / DLSS:** Never `Files.deleteIfExists()` loaded Windows `.dll`s (cache in `cache/vulkanmod/natives/`); DLSS requires both `libvulkanmod_dlss_plugin` and NGX runtime in `config/vulkanmod/dlss/` plus full-internal-res `reactiveMask` (never `1×1`).
- **Debug Views & Profiling:** `Debug View = GI` shows only bounced GI + block light (use `Debug View = SUN` for CSM/RT sun shadows). Never let `benchLogFrames=true` alone force-close `mc.setScreen(null)` (gate on `benchScene`/`autoQuit`).
