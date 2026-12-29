---
name: multi-agent-perf-audit
description: >-
  Executes a 7-track parallel performance, architecture ("костыли"/hardcodes),
  and RT-core offload audit of the VulkanMod Hybrid Path Tracer targeting
  RD=32 / RT=20 / 3440x1440 on an RTX 2070 Super, producing a ranked Performance
  Impact Table before user approval, disjoint implementation waves, and per-wave
  independent verification. Use this skill when the user requests a full
  performance audit, FPS/stutter investigation, architecture cleanup pass, or
  RT-core offload analysis.
---

# Multi-Agent Performance, Architecture & RT-Core Audit

Use this structured 5-stage playbook to audit the VulkanMod Hybrid Path Tracer end-to-end without missing cross-pass regressions, Sync2 hazards, or hidden tech debt.

## Target Hardware & Baseline Envelope

Anchor every estimate and recommendation to the project's primary target:
- **GPU:** NVIDIA Turing **RTX 2070 Super** (hardware `VK_KHR_ray_query`, no software OMM).
- **Resolution:** `3440×1440` output, `RENDER_SCALE = 0.5` (`1720×720` internal), target **`70+ FPS`** (`<= 14.3 ms` frame budget).
- **Runtime settings:** `RD = 32` (`512 m`), `RT Radius = 20` (`336 m` TLAS), `RT_MODE = HYBRID`.
- **Non-negotiable invariants:** Window A/B `VkEvent` overlap preserved, `0%` Overworld `cave_leak`, `0` compute `DescriptorSets` steady-state churn, `0` per-frame hot-path heap allocations, physical RTE discipline (no artistic hacks).

## Stage 1 — Launch 7 Parallel `research` Audit Tracks

Launch all 7 read-only `research` subagents in a single turn with disjoint scopes. **Never interrupt, rush, or prematurely kill** a running audit subagent — end the turn and wait for reactive wakeups.

| Track | Subsystem Scope | Audit Focus |
| --- | --- | --- |
| **1. Direct Light & Window A/B** | `HybridWorldRenderer` Window A/B, `DirectLightManager`, `restir_di_temporal`, `direct_lighting`, `froxel_*`, `block_fog_*`, `irc_update`, `hiz_build_*`, `spec_tile_classify` | Split-barrier overlap, register pressure, subgroup/SMEM reuse, contact-shadow & ReSTIR DI sample efficiency, redundant texture fetches, RT-core shadow offload opportunities |
| **2. Atmosphere & Clouds** | `AtmosphereManager`, `WeatherSimulationManager`, `CelestialState`, `atmo_*`, `cloud_prep`, `cloud_raymarch`, `cloud_temporal_resolve`, `volumetric_composite` | LUT rebuild frequency, checkerboard fast-paths, early terrain occlusion exits, raymarch step budget, spectral quadrature cost, `OpSRem`/`OpSMod` safety |
| **3. GI, SVGF, RT Specular & SHaRC** | `GiManager`, `SvgfDenoiserManager`, `RtSpecularManager`, `SharcRadianceCache`, `diffuse_gi_dda`, `gi_prefilter`, `svgf_*`, `rt_specular_half`, `specular_denoise`, `sharc_*` | Half-res DDA vs `rayQueryEXT` RT-core offload, Turing warp divergence, roughness/puddle fast-paths, `B10G11R11` bandwidth, SHaRC hash collisions & eviction cost |
| **4. CSM, Voxel Grid & RT AS** | `ShadowMap`, `VoxelWorldManager`, `LightGridManager`, `SectionBlasPool`, `TlasBuilder`, `SectionVertexMetaBuffer`, `shadow_*`, `voxel_*` | Far-cascade amortization, BLAS build/compaction/paging spikes (`1% low`), TLAS instance cache & degenerate padding, `GPU_MEM` vs `HOST_MEM` PCIe reads, emissive culling |
| **5. Translucent, Entities, Rain & Post** | `TranslucentPassManager`, `ForwardEntityPassManager`, `EntityPartProxyCollector`, `DynamicEntityLightManager`, `ModelPartMotionTracker`, `RainParticleManager`, `UpscalerManager`, `PostProcessManager` | Dual-source blend bandwidth, entity OBB/capsule count scaling, rain GPU sim/indirect draw overdraw, reactive mask cost, 5-pass bloom & exposure cost |
| **6. Vulkan Core, Sync2 & Pacing** | `Renderer`, `UploadManager`, `StagingBuffers`, `SectionGraph`, `AreaBuffer`, `VkCommandEncoder`, `PipelineState`, `DescriptorSets`, `VulkanImage`, `GpuPassProfiler` | Redundant pipeline barriers / layout transitions, queue stalls, staging overflow flushes, section rebuild spikes, per-frame GC allocations, Reflex-style JIT pacing |
| **7. Architecture, "Костыли" & Hardcodes** | Cross-cutting Java & GLSL (`params.glsl`, `constants.glsl`, `HybridConfig`, managers, mixins) | Duplicated constants/math, UBO/SSBO drift, magic numbers, dead branches/files, artistic hacks violating RTE, missing opt-in gates (`> 1–2%` FPS cost), module boundary violations |

Instruct every track to return:
1. Verified file paths + line numbers + concrete code evidence.
2. Root cause & mechanism (GPU ALU / bandwidth / occupancy / RT core / CPU / GC / Sync2 stall).
3. Clearly separated **facts** vs. **estimated** GPU ms, CPU ms, VRAM MB, `1% low` risk, and FPS % impact at `RD=32 / RT=20 / 3440×1440 / RTX 2070 Super`.
4. RT-core offload viability (where ALU/DDA loops can move to Turing RT cores, or vice versa when RT divergence hurts).

## Stage 2 — Synthesize the Performance Impact Table

Merge and deduplicate all 7 track reports into a single ranked artifact containing:

1. **Executive Summary:** Total recoverable GPU ms, CPU ms, VRAM MB, and `1% low` stutter fixes, grouped by priority (`P0` Quick Wins, `P1` High-Impact Refactors, `P2` Opt-In / Architectural Cleanups).
2. **Performance Impact Table (`RD=32 / RT=20 / 3440×1440 / RTX 2070 Super`):**

| ID | Track | Finding / Proposal | Files | Est. GPU Δ (ms) | Est. CPU Δ (ms) | VRAM Δ (MB) | `1% Low` Risk | Est. FPS Δ (%) | Gate | Basis |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `OPT-1` | T1 | ... | `...` | `-0.8` | `0.0` | `0` | Low | `+5.5%` | Always-on | Est. |

3. **RT-Core Offload Assessment:** Explicit keep-on-RT vs. offload-to-RT vs. keep-on-ALU decisions for Turing (`RTX 2070 Super`), flagging divergence or alpha-cutout penalties.
4. **Architecture & Tech-Debt Backlog:** Concrete "костыли"/hardcodes with clean zero-debt replacements.
5. **Proposed Disjoint Implementation Waves:** Non-overlapping file ownership map so sibling implementers never conflict.

## Stage 3 — User Approval Gate

Present the ranked table and proposed wave plan to the user. **Do not edit code** until the user approves:
- Which items enter the implementation scope.
- Which heavy items (`> 1–2%` FPS cost or visual trade-offs) require opt-in `HybridConfig` / CLI toggles.
- Wave execution order.

## Stage 4 — Disjoint Implementation Waves

Execute approved changes wave by wave:
1. Run an independent **Plan Critic** (`research`) on non-trivial waves before editing to catch Sync2, math, UBO/SSBO, or `cave_leak` bugs.
2. Spawn parallel `self` implementers per wave, each owning a **strictly disjoint** set of files (never assign the same Java manager or GLSL header to two concurrent implementers).
3. Enforce lockstep updates (`params.glsl`, Java Manager, `ParamWriterTest`, `ShaderContractTest`, `AGENTS.md` §4) inside the same wave.

## Stage 5 — Per-Wave Independent Verification

At the end of **every** wave (before launching the next wave):
1. Spawn an independent **Verifier** (`research` subagent) to review the full `git diff` against Window A/B barrier invariants, `B10G11R11` sanitization, `OpSRem` safety, zero per-frame allocations, and `cave_leak` guards.
2. Run the `hybrid-shader-verification` skill offline checks (`compile_hybrid_shaders.py` + static Java/LWJGL greps).
3. After the final wave, hand off copy-pasteable host Gradle (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk`), `GpuPassProfiler` before/after benchmark (`-Dvulkanmod.hybrid.benchLogFrames=true`), VVL, and `cave_leak` verification commands — and only propose atomic `git commit -S` commands once the user confirms GPU results.
