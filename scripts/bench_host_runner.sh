#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VulkanMod Hybrid Path Tracer — Host GPU Benchmark Runner & File-Queue Daemon
# ==============================================================================
# Runs deterministic multi-scene benchmarks, VVL validation, and Gradle/native
# builds on the Linux host (RTX 2070 Super / 3440x1440), with:
#   - Automatic JDK 21 detection (avoids Gradle 9.2.1 crash on JDK 26/27)
#   - Exclusive flock lock so two ./gradlew runClient processes NEVER overlap
#   - 100% source-verified launch flags (-Dvulkanmod.hybrid.autoLoadWorld=...)
#   - Per-scene timeout watchdog with hang/TitleScreen diagnostics
#   - Strict-whitelist --watch daemon watching build/bench-queue/request.json
#     so AI agents inside Docker Sandboxes (sbx) can trigger host GPU runs safely
#     with ZERO arbitrary command execution!
#
# Quick start on host:
#   # One-shot quick suite:
#   ./scripts/bench_host_runner.sh --suite quick --tag baseline
#
#   # Run as a live host daemon in a terminal tab (Ctrl+C to stop):
#   ./scripts/bench_host_runner.sh --watch
#
#   # Or install as a systemd --user service:
#   ./scripts/bench_host_runner.sh --print-systemd-unit > ~/.config/systemd/user/vulkanmod-bench-daemon.service
#   systemctl --user daemon-reload && systemctl --user enable --now vulkanmod-bench-daemon.service
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

QUEUE_DIR="$REPO_ROOT/build/bench-queue"
ARCHIVE_DIR="$QUEUE_DIR/archive"
RESULTS_ROOT="$REPO_ROOT/build/bench-results"
LOCK_FILE="$QUEUE_DIR/.runclient.lock"
DAEMON_STATUS_FILE="$QUEUE_DIR/daemon.status"
REQUEST_FILE="$QUEUE_DIR/request.json"

# Defaults
MODE="run"              # run | watch | print-systemd
SUITE="quick"           # quick | gameplay | diagnostic | vvl | full
CUSTOM_SCENES=""
TAG="manual"
COMPARE_DIR=""
BENCH_WORLD="HybridBench"
SCALE="0.5"
UPSCALER="fsr3"
WINDOW_SIZE="3440x1440"
WARMUP_FRAMES="90"
SAMPLE_FRAMES="180"
TIMEOUT_SEC="240"
BUILD_FIRST=0
VALIDATION="false"
RT_MODE=""
RT_RADIUS=""
CLOUD_QUALITY=""
RENDER_DISTANCE=""
GC_MODE=""
HDR_DUMP=0
POLL_INTERVAL="2"
RUN_ID_OVERRIDE=""

# Scene suites (all verified in HybridBenchmarkHelper.java)
SUITE_QUICK=(
  gp_forest
  gp_deep_cave
  cave_leak
  gp_nether_wastes
  showcase
)

SUITE_GAMEPLAY=(
  gp_forest
  gp_jungle
  gp_ice_spikes
  gp_mountain_peak
  gp_deep_cave
  gp_nether_wastes
  gp_end_island
  gp_ocean_water
  gp_village_night
  gp_storm_motion
)

SUITE_DIAGNOSTIC=(
  cave_leak
  cave_sealed
  diag_single_emitter
  diag_multibounce_corridor
  diag_dynamic_light_step
  diag_camera_pan_disocclusion
  hall
  sunroom
  shifted_panel
  specular_suite
  water_optics_transition
  partial
)

SUITE_VVL=(
  showcase
  gp_forest
  gp_deep_cave
  gp_nether_wastes
  gp_end_island
  cave_leak
)

SUITE_FULL=(
  "${SUITE_GAMEPLAY[@]}"
  "${SUITE_DIAGNOSTIC[@]}"
  showcase
  forest
)

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Modes:
  --suite <name>        Suite: quick | gameplay | diagnostic | vvl | full (default: quick)
  --scenes <s1,s2,...>  Comma-separated custom scene list (overrides --suite)
  --watch               Run strict-whitelist file-queue host daemon watching build/bench-queue/request.json
  --print-systemd-unit  Print a systemd --user service unit for --watch mode and exit

Options:
  --tag <label>             Run tag label (saves into build/bench-results/<timestamp>_<tag>/)
  --compare <baseline_dir>  Compare results against baseline dir via scripts/bench_analyze.py
  --world <save_name>       Singleplayer save folder in run/saves/ (default: HybridBench)
  --scale <float>           Render scale in [0.25, 1.0] (default: 0.5)
  --upscaler <mode>         fsr3 | dlss | none (default: fsr3)
  --window-size <WxH>       Test window resolution (default: 3440x1440)
  --warmup-frames <int>     Warmup frames before steady-state profiling (default: 90)
  --sample-frames <int>     Steady-state frames to measure (default: 180)
  --rt-mode <mode>          Optional override: off | hybrid | full
  --rt-radius <chunks>      Optional override: 6..20
  --cloud-quality <q>       Optional override: performance | balanced | high
  --render-distance <rd>    Optional override: 2..64
  --gc <mode>               Optional JVM GC override: g1 | zgc
  --hdr-dump                Also dump linear HDR PFM (hdr/<scene>.pfm) when supported
  --validation              Enable Vulkan Validation Layers (-Dvulkanmod.validation=true)
  --build-first             Run ./gradlew --console=plain build before launching scenes
  --timeout <sec>           Per-scene watchdog timeout in seconds (default: 240; 360 for VVL)
  --poll-interval <sec>     Poll interval for --watch daemon in seconds (default: 2)
  -h, --help                Show this help
EOF
}

print_systemd_unit() {
  local script_abs="$REPO_ROOT/scripts/bench_host_runner.sh"
  cat <<EOF
[Unit]
Description=VulkanMod Hybrid Path Tracer Host GPU Benchmark Daemon
After=graphical-session.target

[Service]
Type=simple
WorkingDirectory=$REPO_ROOT
ExecStart=$script_abs --watch --poll-interval 2
Restart=on-failure
RestartSec=5
Environment=DISPLAY=${DISPLAY:-:0}
Environment=WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-}
Environment=XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/%U}

[Install]
WantedBy=default.target
EOF
}

detect_java21() {
  local candidate ver
  # Prefer existing JAVA_HOME if valid JDK 21..25
  if [[ -n "${JAVA_HOME:-}" && -x "$JAVA_HOME/bin/java" ]]; then
    ver="$("$JAVA_HOME/bin/java" -version 2>&1 | head -n1 | sed -n 's/.*"\([0-9][0-9]*\).*/\1/p')"
    if [[ -n "$ver" && "$ver" -ge 21 && "$ver" -le 25 ]]; then
      export PATH="$JAVA_HOME/bin:$PATH"
      return 0
    fi
  fi

  for candidate in \
    /usr/lib/jvm/java-21-openjdk \
    /usr/lib/jvm/java-21-openjdk-amd64 \
    /usr/lib/jvm/java-1.21.0-openjdk-amd64 \
    /usr/lib/jvm/jdk-21* \
    /usr/lib/jvm/temurin-21* \
    /usr/lib/jvm/zulu-21* \
    /usr/lib/jvm/java-25* \
    /usr/lib/jvm/java-25-openjdk-amd64; do
    if [[ -d "$candidate" && -x "$candidate/bin/java" ]]; then
      ver="$("$candidate/bin/java" -version 2>&1 | head -n1 | sed -n 's/.*"\([0-9][0-9]*\).*/\1/p')"
      if [[ -n "$ver" && "$ver" -ge 21 && "$ver" -le 25 ]]; then
        export JAVA_HOME="$candidate"
        export PATH="$JAVA_HOME/bin:$PATH"
        return 0
      fi
    fi
  done

  if command -v java >/dev/null 2>&1; then
    ver="$(java -version 2>&1 | head -n1 | sed -n 's/.*"\([0-9][0-9]*\).*/\1/p')"
    if [[ -n "$ver" && "$ver" -ge 21 && "$ver" -le 25 ]]; then
      return 0
    fi
    echo "ERROR: Default java is version ${ver:-unknown} (Gradle 9.2.1 requires JDK 21..25) and no JDK 21 was found in /usr/lib/jvm/." >&2
    return 1
  fi
  echo "ERROR: No Java runtime found. Install OpenJDK 21 and set JAVA_HOME=/usr/lib/jvm/java-21-openjdk." >&2
  return 1
}

validate_label() {
  local val="$1" name="$2"
  if [[ ! "$val" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    echo "ERROR: Invalid $name '$val' (must match ^[A-Za-z0-9._-]{1,64}$)" >&2
    exit 2
  fi
}

validate_scenes_csv() {
  local val="$1"
  if [[ ! "$val" =~ ^[a-z0-9_,]+$ ]]; then
    echo "ERROR: Invalid --scenes '$val' (must match ^[a-z0-9_,]+$)" >&2
    exit 2
  fi
}

write_daemon_status() {
  local state="$1"
  local current_run_id="${2:-}"
  mkdir -p "$QUEUE_DIR"
  local tmp="$DAEMON_STATUS_FILE.tmp.$$"
  python3 - "$tmp" "$state" "$$" "$current_run_id" "${JAVA_HOME:-}" "$REPO_ROOT" <<'PY'
import json, os, socket, sys, time
out_path, state, pid, run_id, java_home, repo_root = sys.argv[1:7]
payload = {
    "state": state,
    "pid": int(pid),
    "host": socket.gethostname(),
    "epoch": int(time.time()),
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "current_run_id": run_id or None,
    "java_home": java_home or None,
    "repo_root": repo_root,
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
PY
  mv -f "$tmp" "$DAEMON_STATUS_FILE"
}

write_done_json() {
  local out_dir="$1"
  local run_id="$2"
  local action="$3"
  local status="$4"
  local exit_code="$5"
  local started_at="$6"
  local finished_at="$7"
  local duration_sec="$8"
  local error_msg="${9:-}"
  mkdir -p "$out_dir"
  local tmp="$out_dir/done.json.tmp.$$"
  python3 - "$tmp" "$out_dir" "$run_id" "$action" "$status" "$exit_code" "$started_at" "$finished_at" "$duration_sec" "$error_msg" <<'PY'
import json, os, sys
tmp, out_dir, run_id, action, status, rc, started, finished, dur, err = sys.argv[1:11]
report_json = os.path.join(out_dir, "report.json")
summary_md = os.path.join(out_dir, "summary.md")
logs_dir = os.path.join(out_dir, "logs")
payload = {
    "run_id": run_id,
    "action": action,
    "status": status,
    "exit_code": int(rc),
    "started_at": started,
    "finished_at": finished,
    "duration_sec": int(dur),
    "result_dir": out_dir,
    "report_json": report_json if os.path.isfile(report_json) else None,
    "summary_md": summary_md if os.path.isfile(summary_md) else None,
    "logs_dir": logs_dir if os.path.isdir(logs_dir) else None,
    "error": err or None,
}
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
PY
  mv -f "$tmp" "$out_dir/done.json"
}

verify_save_exists() {
  local save_name="$1"
  local save_dir="$REPO_ROOT/run/saves/$save_name"
  if [[ ! -f "$save_dir/level.dat" ]]; then
    echo "ERROR: World save '$save_name' not found at '$save_dir/level.dat'." >&2
    echo "Available saves in $REPO_ROOT/run/saves/:" >&2
    ls -1 "$REPO_ROOT/run/saves/" 2>/dev/null || echo "  (none)" >&2
    return 1
  fi
  return 0
}

diagnose_hang() {
  local log_path="$1"
  local scene="$2"
  local mc_log_path="${3:-}"
  local inspect_files=("$log_path")
  if [[ -n "$mc_log_path" && -f "$mc_log_path" ]]; then
    inspect_files+=("$mc_log_path")
  elif [[ -f "$REPO_ROOT/run/logs/latest.log" ]]; then
    inspect_files+=("$REPO_ROOT/run/logs/latest.log")
  fi
  echo "[WATCHDOG] TIMEOUT running scene '$scene' — inspecting ${inspect_files[*]}" | tee -a "$log_path"
  if grep -q "VK_ERROR_DEVICE_LOST" "${inspect_files[@]}" 2>/dev/null; then
    echo "[WATCHDOG] DIAGNOSIS: Vulkan GPU hang / VK_ERROR_DEVICE_LOST detected." | tee -a "$log_path"
  elif grep -q "Vulkan\.cleanUp\|Stopping!\|autoQuit=true" "${inspect_files[@]}" 2>/dev/null; then
    echo "[WATCHDOG] DIAGNOSIS: Scene reached shutdown/autoQuit but JVM hung during exit (check non-daemon threads)." | tee -a "$log_path"
  elif ! grep -q "Auto-loading singleplayer world" "${inspect_files[@]}" 2>/dev/null; then
    echo "[WATCHDOG] DIAGNOSIS: Client never left TitleScreen / auto-load did not trigger (check -Dvulkanmod.hybrid.autoLoadWorld and AccessibilityOnboardingScreen)." | tee -a "$log_path"
  elif ! grep -q "\[HybridBench\] Scene\|\[HybridBench\] Teleported\|\[HybridTour\]" "${inspect_files[@]}" 2>/dev/null; then
    echo "[WATCHDOG] DIAGNOSIS: World load started but benchScene setup never completed (check save upgrade dialog or world load error)." | tee -a "$log_path"
  else
    echo "[WATCHDOG] DIAGNOSIS: Scene entered world but did not hit autoQuit within timeout (check frame count / swapchain TRANSFER_SRC / terrain readiness)." | tee -a "$log_path"
  fi
}

run_gradle_build() {
  local log_path="$1"
  mkdir -p "$(dirname "$log_path")"
  echo "=== Running Gradle build & JUnit 5 tests -> $log_path ==="
  (
    flock -x 9
    # Close flock FD 9 in child so Gradle/daemon processes never inherit or hold the lock.
    ./gradlew --console=plain build 9>&- </dev/null
  ) 9>"$LOCK_FILE" >"$log_path" 2>&1
}

run_native_build() {
  local log_path="$1"
  mkdir -p "$(dirname "$log_path")"
  echo "=== Running native upscaler build -> $log_path ==="
  (
    flock -x 9
    cmake --build "$REPO_ROOT/native/upscaler/build" 9>&- </dev/null
  ) 9>"$LOCK_FILE" >"$log_path" 2>&1
}

run_single_scene() {
  local scene="$1"
  local out_dir="$2"
  local vvl_flag="$3"
  local timeout_s="$4"

  local eff_sc_timeout="$timeout_s"
  if [[ "$scene" == *_tour && "$eff_sc_timeout" -lt 480 ]]; then
    eff_sc_timeout=480
  fi

  local png_path="$out_dir/screenshots/${scene}.png"
  local summary_json="$out_dir/summaries/${scene}.json"
  local log_path="$out_dir/logs/${scene}.log"
  local mc_latest_log="$REPO_ROOT/run/logs/latest.log"
  local mc_log_dest="$out_dir/logs/${scene}_mc.log"
  mkdir -p "$out_dir/screenshots" "$out_dir/summaries" "$out_dir/logs"
  rm -f "$mc_log_dest"

  # Use --no-daemon for runClient so no orphaned Gradle daemon inherits stdout/flock FDs or
  # hangs waiting on Loom's stream pumper after Minecraft autoQuit calls Runtime.halt(0).
  local gradle_args=(
    ./gradlew --no-daemon --console=plain runClient
    "-Dvulkanmod.hybrid.autoLoadWorld=$BENCH_WORLD"
    "-Dvulkanmod.validation=$vvl_flag"
    "-Dvulkanmod.hybrid=true"
    "-Dvulkanmod.hybrid.scale=$SCALE"
    "-Dvulkanmod.hybrid.upscaler=$UPSCALER"
    "-Dvulkanmod.hybrid.testWindowSize=$WINDOW_SIZE"
    "-Dvulkanmod.hybrid.benchScene=$scene"
    "-Dvulkanmod.hybrid.benchLogFrames=true"
    "-Dvulkanmod.hybrid.profileAtmoDetail=true"
    "-Dvulkanmod.hybrid.benchWarmupFrames=$WARMUP_FRAMES"
    "-Dvulkanmod.hybrid.benchSampleFrames=$SAMPLE_FRAMES"
    "-Dvulkanmod.hybrid.benchSummaryJson=$summary_json"
    "-Dvulkanmod.hybrid.autoScreenshot=$png_path"
    "-Dvulkanmod.hybrid.autoQuit=true"
  )

  if [[ -n "$RT_MODE" ]]; then
    gradle_args+=("-Dvulkanmod.hybrid.rtMode=$RT_MODE")
  fi
  if [[ -n "$RT_RADIUS" ]]; then
    gradle_args+=("-Dvulkanmod.hybrid.rtRadius=$RT_RADIUS")
  fi
  if [[ -n "$CLOUD_QUALITY" ]]; then
    gradle_args+=("-Dvulkanmod.hybrid.cloudQuality=$CLOUD_QUALITY")
  fi
  if [[ -n "$RENDER_DISTANCE" ]]; then
    gradle_args+=("-Dvulkanmod.hybrid.benchRenderDistance=$RENDER_DISTANCE")
  fi
  if [[ -n "$GC_MODE" ]]; then
    gradle_args+=("-Dvulkanmod.bench.gc=$GC_MODE")
  fi
  if [[ "$HDR_DUMP" -eq 1 ]]; then
    mkdir -p "$out_dir/hdr"
    gradle_args+=("-Dvulkanmod.hybrid.autoHdrDump=$out_dir/hdr/${scene}.pfm")
  fi

  local rc=0
  (
    flock -x 9
    local before_stat="missing"
    if [[ -f "$mc_latest_log" ]]; then
      before_stat="$(stat -c '%i:%Y:%y:%s' "$mc_latest_log" 2>/dev/null || echo 'exists')"
    fi
    # Run in timeout's isolated process group and close flock FD 9 in child so neither Gradle
    # nor Minecraft can inherit the lock or stall subshell exit after Runtime.halt(0).
    local sub_rc=0
    timeout --signal=TERM --kill-after=10s "${eff_sc_timeout}s" "${gradle_args[@]}" 9>&- </dev/null || sub_rc=$?
    if [[ -f "$mc_latest_log" ]]; then
      local after_stat
      after_stat="$(stat -c '%i:%Y:%y:%s' "$mc_latest_log" 2>/dev/null || echo 'exists')"
      if [[ "$after_stat" != "$before_stat" ]]; then
        cp -f "$mc_latest_log" "$mc_log_dest"
      fi
    fi
    exit "$sub_rc"
  ) 9>"$LOCK_FILE" >"$log_path" 2>&1 || rc=$?

  if [[ "$rc" -eq 124 || "$rc" -eq 137 ]]; then
    diagnose_hang "$log_path" "$scene" "$mc_log_dest"
    return 124
  fi
  return "$rc"
}

resolve_scene_list() {
  local -n _out_arr=$1
  _out_arr=()
  if [[ -n "$CUSTOM_SCENES" ]]; then
    IFS=',' read -r -a _out_arr <<<"$CUSTOM_SCENES"
    return 0
  fi
  case "$SUITE" in
    quick)      _out_arr=("${SUITE_QUICK[@]}") ;;
    gameplay)   _out_arr=("${SUITE_GAMEPLAY[@]}") ;;
    diagnostic) _out_arr=("${SUITE_DIAGNOSTIC[@]}") ;;
    vvl)        _out_arr=("${SUITE_VVL[@]}") ;;
    full)       _out_arr=("${SUITE_FULL[@]}") ;;
    *)
      echo "ERROR: Unknown suite '$SUITE' (expected: quick | gameplay | diagnostic | vvl | full)" >&2
      return 2
      ;;
  esac
}

execute_bench_run() {
  local run_id="$1"
  local action_label="$2"
  local out_dir="$RESULTS_ROOT/$run_id"
  mkdir -p "$out_dir/logs" "$out_dir/screenshots" "$out_dir/summaries" "$QUEUE_DIR"

  local started_at started_epoch finished_at finished_epoch duration
  started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  started_epoch="$(date +%s)"

  local overall_rc=0
  local err_msg=""

  if ! verify_save_exists "$BENCH_WORLD"; then
    finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    finished_epoch="$(date +%s)"
    write_done_json "$out_dir" "$run_id" "$action_label" "failed" 2 "$started_at" "$finished_at" "$((finished_epoch - started_epoch))" "World save '$BENCH_WORLD' not found in run/saves/"
    return 2
  fi

  if [[ "$BUILD_FIRST" -eq 1 ]]; then
    if ! run_gradle_build "$out_dir/logs/build.log"; then
      overall_rc=$?
      err_msg="Gradle build failed (see logs/build.log)"
      finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      finished_epoch="$(date +%s)"
      write_done_json "$out_dir" "$run_id" "$action_label" "failed" "$overall_rc" "$started_at" "$finished_at" "$((finished_epoch - started_epoch))" "$err_msg"
      return "$overall_rc"
    fi
  fi

  local scenes=()
  resolve_scene_list scenes

  local vvl_flag="$VALIDATION"
  local eff_timeout="$TIMEOUT_SEC"
  if [[ "$SUITE" == "vvl" || "$action_label" == "vvl" ]]; then
    vvl_flag="true"
    if [[ "$eff_timeout" -lt 360 ]]; then
      eff_timeout=360
    fi
  fi

  echo "=== VulkanMod Host Benchmark Run: $run_id ==="
  echo "  Action:   $action_label (suite=$SUITE, vvl=$vvl_flag)"
  echo "  World:    $BENCH_WORLD | Window: $WINDOW_SIZE | Scale: $SCALE | Upscaler: $UPSCALER${GC_MODE:+ | GC: $GC_MODE}"
  echo "  Frames:   warmup=$WARMUP_FRAMES + sample=$SAMPLE_FRAMES (timeout=${eff_timeout}s/scene)"
  echo "  Scenes:   ${scenes[*]}"
  echo "  Output:   $out_dir"

  local idx=0
  local total=${#scenes[@]}
  local failed_scenes=()
  for sc in "${scenes[@]}"; do
    idx=$((idx + 1))
    echo "[$idx/$total] Running scene '$sc' (vvl=$vvl_flag)..."
    local sc_rc=0
    run_single_scene "$sc" "$out_dir" "$vvl_flag" "$eff_timeout" || sc_rc=$?
    if [[ "$sc_rc" -ne 0 ]]; then
      echo "  WARN: Scene '$sc' exited with code $sc_rc (see $out_dir/logs/${sc}.log)"
      failed_scenes+=("$sc(rc=$sc_rc)")
      overall_rc=1
    fi
  done

  echo "--- Analyzing benchmark results via scripts/bench_analyze.py ---"
  local analyze_args=(python3 "$REPO_ROOT/scripts/bench_analyze.py" "$out_dir")
  if [[ -n "$COMPARE_DIR" ]]; then
    analyze_args+=(--compare "$COMPARE_DIR")
  fi
  local analyze_rc=0
  "${analyze_args[@]}" || analyze_rc=$?
  if [[ "$analyze_rc" -ne 0 ]]; then
    overall_rc=1
    err_msg="Analysis / invariant check failed (rc=$analyze_rc)"
  fi
  if [[ "${#failed_scenes[@]}" -gt 0 ]]; then
    err_msg="Scene failures: ${failed_scenes[*]}${err_msg:+; $err_msg}"
  fi

  finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  finished_epoch="$(date +%s)"
  duration=$((finished_epoch - started_epoch))
  local final_status="ok"
  if [[ "$overall_rc" -ne 0 ]]; then
    final_status="failed"
  fi
  write_done_json "$out_dir" "$run_id" "$action_label" "$final_status" "$overall_rc" "$started_at" "$finished_at" "$duration" "$err_msg"
  echo "=== Run '$run_id' finished: status=$final_status (${duration}s) -> $out_dir/summary.md ==="
  return "$overall_rc"
}

# ==============================================================================
# Strict-Whitelist File-Queue Host Daemon (--watch)
# ==============================================================================

process_queue_request() {
  local req_file="$1"
  local ts
  ts="$(date -u +%Y%m%d_%H%M%S)"

  # Atomically claim the request immediately so it can never be double-processed
  mkdir -p "$ARCHIVE_DIR"
  local claimed="$ARCHIVE_DIR/claimed_${ts}_$$.json"
  mv -f "$req_file" "$claimed"

  # Strictly parse & validate EVERY field in Python (zero eval, zero untrusted shell expansion!)
  local parsed_output
  if ! parsed_output="$(python3 - "$claimed" "$REPO_ROOT" "$ts" <<'PY'
import json, os, re, sys

req_path, repo_root, ts = sys.argv[1:4]
ALLOWED_KEYS = {
    "action", "run_id", "suite", "scenes", "build_first", "scale", "upscaler",
    "validation", "tag", "compare", "world", "window_size", "warmup_frames",
    "sample_frames", "rt_mode", "rt_radius", "cloud_quality", "render_distance",
    "gc", "hdr_dump", "timeout_sec"
}
ALLOWED_ACTIONS = {"build", "native_build", "bench", "vvl"}
ALLOWED_SUITES = {"quick", "gameplay", "diagnostic", "vvl", "full"}
ALLOWED_UPSCALERS = {"fsr3", "dlss", "none"}
ALLOWED_RT_MODES = {"off", "hybrid", "full"}
ALLOWED_CLOUD_Q = {"performance", "balanced", "high"}
ALLOWED_GC_MODES = {"g1", "zgc"}
ALLOWED_WORLDS = {"HybridBench", "RadianteSmokeSuite (1.21.11)"}

def fail(msg):
    sys.stderr.write(f"VALIDATION_ERROR: {msg}\n")
    sys.exit(2)

try:
    with open(req_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
except Exception as exc:
    fail(f"invalid JSON: {exc}")

if not isinstance(data, dict):
    fail("request must be a JSON object")

unknown = set(data.keys()) - ALLOWED_KEYS
if unknown:
    fail(f"disallowed keys: {sorted(unknown)}")

action = data.get("action")
if action not in ALLOWED_ACTIONS:
    fail(f"invalid action '{action}' (allowed: {sorted(ALLOWED_ACTIONS)})")

tag = data.get("tag", action)
if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,48}", tag):
    fail(f"invalid tag '{tag}'")

run_id = data.get("run_id") or f"{ts}_{tag}"
if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", run_id):
    fail(f"invalid run_id '{run_id}'")

suite = data.get("suite", "vvl" if action == "vvl" else "quick")
if suite not in ALLOWED_SUITES:
    fail(f"invalid suite '{suite}'")

scenes_raw = data.get("scenes", "")
scenes_csv = ""
if isinstance(scenes_raw, list):
    if len(scenes_raw) > 40:
        fail("too many scenes (max 40)")
    for s in scenes_raw:
        if not isinstance(s, str) or not re.fullmatch(r"[a-z0-9_]{1,48}", s):
            fail(f"invalid scene '{s}'")
    scenes_csv = ",".join(scenes_raw)
elif isinstance(scenes_raw, str):
    if scenes_raw:
        parts = scenes_raw.split(",")
        if len(parts) > 40:
            fail("too many scenes (max 40)")
        for s in parts:
            if not re.fullmatch(r"[a-z0-9_]{1,48}", s):
                fail(f"invalid scene '{s}'")
        scenes_csv = ",".join(parts)
else:
    fail("scenes must be a string or list of strings")

build_first = data.get("build_first", False)
if not isinstance(build_first, bool):
    fail("build_first must be boolean")

scale = data.get("scale", 0.5)
if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not (0.25 <= float(scale) <= 1.0):
    fail(f"invalid scale '{scale}' (must be in [0.25, 1.0])")

upscaler = str(data.get("upscaler", "fsr3")).lower()
if upscaler not in ALLOWED_UPSCALERS:
    fail(f"invalid upscaler '{upscaler}'")

validation = data.get("validation", action == "vvl")
if not isinstance(validation, bool):
    fail("validation must be boolean")

world = data.get("world", "HybridBench")
if not isinstance(world, str) or world not in ALLOWED_WORLDS:
    fail(f"invalid world '{world}' (allowed: {sorted(ALLOWED_WORLDS)})")

window_size = data.get("window_size", "3440x1440")
if not isinstance(window_size, str) or not re.fullmatch(r"[0-9]{3,4}x[0-9]{3,4}", window_size):
    fail(f"invalid window_size '{window_size}'")

warmup_frames = data.get("warmup_frames", 90)
if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or not (10 <= warmup_frames <= 600):
    fail(f"invalid warmup_frames '{warmup_frames}'")

sample_frames = data.get("sample_frames", 180)
if isinstance(sample_frames, bool) or not isinstance(sample_frames, int) or not (30 <= sample_frames <= 1200):
    fail(f"invalid sample_frames '{sample_frames}'")

has_tour_scene = any(s.endswith("_tour") for s in scenes_csv.split(",") if s)
default_timeout = 480 if has_tour_scene else (360 if (action == "vvl" or validation) else 240)
timeout_sec = data.get("timeout_sec", default_timeout)
if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int) or not (60 <= timeout_sec <= 1200):
    fail(f"invalid timeout_sec '{timeout_sec}'")
if has_tour_scene and timeout_sec < 480:
    timeout_sec = 480

rt_mode = data.get("rt_mode", "")
if rt_mode != "" and (not isinstance(rt_mode, str) or rt_mode.lower() not in ALLOWED_RT_MODES):
    fail(f"invalid rt_mode '{rt_mode}'")
rt_mode = rt_mode.lower() if rt_mode else ""

rt_radius = data.get("rt_radius", "")
if rt_radius != "":
    if isinstance(rt_radius, bool) or not isinstance(rt_radius, int) or not (6 <= rt_radius <= 20):
        fail(f"invalid rt_radius '{rt_radius}'")
    rt_radius = str(rt_radius)

cloud_quality = data.get("cloud_quality", "")
if cloud_quality != "" and (not isinstance(cloud_quality, str) or cloud_quality.lower() not in ALLOWED_CLOUD_Q):
    fail(f"invalid cloud_quality '{cloud_quality}'")
cloud_quality = cloud_quality.lower() if cloud_quality else ""

render_distance = data.get("render_distance", "")
if render_distance != "":
    if isinstance(render_distance, bool) or not isinstance(render_distance, int) or not (2 <= render_distance <= 64):
        fail(f"invalid render_distance '{render_distance}'")
    render_distance = str(render_distance)

gc_mode = data.get("gc", "")
if gc_mode != "" and (not isinstance(gc_mode, str) or gc_mode.lower() not in ALLOWED_GC_MODES):
    fail(f"invalid gc '{gc_mode}' (allowed: {sorted(ALLOWED_GC_MODES)})")
gc_mode = gc_mode.lower() if gc_mode else ""

hdr_dump = data.get("hdr_dump", False)
if not isinstance(hdr_dump, bool):
    fail("hdr_dump must be boolean")

compare_dir = data.get("compare", "")
if compare_dir:
    if not isinstance(compare_dir, str) or os.path.isabs(compare_dir) or ".." in compare_dir.split("/"):
        fail(f"invalid compare path '{compare_dir}' (must be relative under build/bench-results/)")
    results_root = os.path.realpath(os.path.join(repo_root, "build", "bench-results"))
    # Allow either "<baseline_id>" or "build/bench-results/<baseline_id>"
    if compare_dir.startswith("build/bench-results/"):
        cand = os.path.realpath(os.path.join(repo_root, compare_dir))
    else:
        cand = os.path.realpath(os.path.join(results_root, compare_dir))
    if not (cand == results_root or cand.startswith(results_root + os.sep)):
        fail(f"compare path escapes build/bench-results/: '{compare_dir}'")
    compare_dir = cand

# Emit strict key=value lines (safe: every value was validated against strict allowlists above)
out = {
    "REQ_ACTION": action,
    "REQ_RUN_ID": run_id,
    "REQ_SUITE": suite,
    "REQ_SCENES": scenes_csv,
    "REQ_BUILD_FIRST": "1" if build_first else "0",
    "REQ_SCALE": f"{float(scale):.3f}",
    "REQ_UPSCALER": upscaler,
    "REQ_VALIDATION": "true" if validation else "false",
    "REQ_TAG": tag,
    "REQ_COMPARE": compare_dir,
    "REQ_WORLD": world,
    "REQ_WINDOW_SIZE": window_size,
    "REQ_WARMUP_FRAMES": str(warmup_frames),
    "REQ_SAMPLE_FRAMES": str(sample_frames),
    "REQ_TIMEOUT_SEC": str(timeout_sec),
    "REQ_RT_MODE": rt_mode,
    "REQ_RT_RADIUS": rt_radius,
    "REQ_CLOUD_QUALITY": cloud_quality,
    "REQ_RENDER_DISTANCE": render_distance,
    "REQ_GC": gc_mode,
    "REQ_HDR_DUMP": "1" if hdr_dump else "0",
}
for k, v in out.items():
    print(f"{k}\t{v}")
PY
  2>&1)"; then
    echo "[DAEMON] Rejected invalid request $claimed: $parsed_output" >&2
    local rej_id="${ts}_rejected"
    local now_ts
    now_ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    mv -f "$claimed" "$ARCHIVE_DIR/${rej_id}.json"
    write_done_json "$RESULTS_ROOT/$rej_id" "$rej_id" "rejected" "failed" 2 "$now_ts" "$now_ts" 0 "$parsed_output"
    return 0
  fi

  local REQ_ACTION="" REQ_RUN_ID="" REQ_SUITE="" REQ_SCENES="" REQ_BUILD_FIRST="0"
  local REQ_SCALE="0.5" REQ_UPSCALER="fsr3" REQ_VALIDATION="false" REQ_TAG=""
  local REQ_COMPARE="" REQ_WORLD="HybridBench" REQ_WINDOW_SIZE="3440x1440"
  local REQ_WARMUP_FRAMES="90" REQ_SAMPLE_FRAMES="180" REQ_TIMEOUT_SEC="240"
  local REQ_RT_MODE="" REQ_RT_RADIUS="" REQ_CLOUD_QUALITY="" REQ_RENDER_DISTANCE="" REQ_GC="" REQ_HDR_DUMP="0"

  while IFS=$'\t' read -r k v; do
    case "$k" in
      REQ_ACTION)          REQ_ACTION="$v" ;;
      REQ_RUN_ID)          REQ_RUN_ID="$v" ;;
      REQ_SUITE)           REQ_SUITE="$v" ;;
      REQ_SCENES)          REQ_SCENES="$v" ;;
      REQ_BUILD_FIRST)     REQ_BUILD_FIRST="$v" ;;
      REQ_SCALE)           REQ_SCALE="$v" ;;
      REQ_UPSCALER)        REQ_UPSCALER="$v" ;;
      REQ_VALIDATION)      REQ_VALIDATION="$v" ;;
      REQ_TAG)             REQ_TAG="$v" ;;
      REQ_COMPARE)         REQ_COMPARE="$v" ;;
      REQ_WORLD)           REQ_WORLD="$v" ;;
      REQ_WINDOW_SIZE)     REQ_WINDOW_SIZE="$v" ;;
      REQ_WARMUP_FRAMES)   REQ_WARMUP_FRAMES="$v" ;;
      REQ_SAMPLE_FRAMES)   REQ_SAMPLE_FRAMES="$v" ;;
      REQ_TIMEOUT_SEC)     REQ_TIMEOUT_SEC="$v" ;;
      REQ_RT_MODE)         REQ_RT_MODE="$v" ;;
      REQ_RT_RADIUS)       REQ_RT_RADIUS="$v" ;;
      REQ_CLOUD_QUALITY)   REQ_CLOUD_QUALITY="$v" ;;
      REQ_RENDER_DISTANCE) REQ_RENDER_DISTANCE="$v" ;;
      REQ_GC)              REQ_GC="$v" ;;
      REQ_HDR_DUMP)        REQ_HDR_DUMP="$v" ;;
    esac
  done <<<"$parsed_output"

  mv -f "$claimed" "$ARCHIVE_DIR/${REQ_RUN_ID}.json"
  write_daemon_status "running" "$REQ_RUN_ID"
  echo "[DAEMON] Executing action='$REQ_ACTION' run_id='$REQ_RUN_ID'"

  local started_at started_epoch finished_at finished_epoch rc=0
  started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  started_epoch="$(date +%s)"
  local out_dir="$RESULTS_ROOT/$REQ_RUN_ID"
  mkdir -p "$out_dir/logs"

  case "$REQ_ACTION" in
    build)
      run_gradle_build "$out_dir/logs/build.log" || rc=$?
      finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      finished_epoch="$(date +%s)"
      write_done_json "$out_dir" "$REQ_RUN_ID" "build" "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" \
        "$started_at" "$finished_at" "$((finished_epoch - started_epoch))" "$([[ $rc -eq 0 ]] && echo '' || echo 'Gradle build failed (see logs/build.log)')"
      ;;
    native_build)
      run_native_build "$out_dir/logs/native_build.log" || rc=$?
      finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      finished_epoch="$(date +%s)"
      write_done_json "$out_dir" "$REQ_RUN_ID" "native_build" "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" \
        "$started_at" "$finished_at" "$((finished_epoch - started_epoch))" "$([[ $rc -eq 0 ]] && echo '' || echo 'CMake native build failed (see logs/native_build.log)')"
      ;;
    bench|vvl)
      # Run in subshell so globals stay isolated per job
      (
        SUITE="$REQ_SUITE"
        CUSTOM_SCENES="$REQ_SCENES"
        BUILD_FIRST="$REQ_BUILD_FIRST"
        SCALE="$REQ_SCALE"
        UPSCALER="$REQ_UPSCALER"
        VALIDATION="$REQ_VALIDATION"
        TAG="$REQ_TAG"
        COMPARE_DIR="$REQ_COMPARE"
        BENCH_WORLD="$REQ_WORLD"
        WINDOW_SIZE="$REQ_WINDOW_SIZE"
        WARMUP_FRAMES="$REQ_WARMUP_FRAMES"
        SAMPLE_FRAMES="$REQ_SAMPLE_FRAMES"
        TIMEOUT_SEC="$REQ_TIMEOUT_SEC"
        RT_MODE="$REQ_RT_MODE"
        RT_RADIUS="$REQ_RT_RADIUS"
        CLOUD_QUALITY="$REQ_CLOUD_QUALITY"
        RENDER_DISTANCE="$REQ_RENDER_DISTANCE"
        GC_MODE="$REQ_GC"
        HDR_DUMP="$REQ_HDR_DUMP"
        execute_bench_run "$REQ_RUN_ID" "$REQ_ACTION"
      ) || rc=$?
      ;;
  esac

  write_daemon_status "idle" ""
  echo "[DAEMON] Finished run_id='$REQ_RUN_ID' (rc=$rc)"
}

watch_loop() {
  mkdir -p "$QUEUE_DIR" "$ARCHIVE_DIR" "$RESULTS_ROOT"
  trap 'write_daemon_status "stopped" ""; exit 0' INT TERM
  echo "=== VulkanMod Host GPU Benchmark Daemon (--watch) ==="
  echo "  Repo:       $REPO_ROOT"
  echo "  JAVA_HOME:  ${JAVA_HOME:-default}"
  echo "  Queue:      $REQUEST_FILE"
  echo "  Status:     $DAEMON_STATUS_FILE"
  echo "  Results:    $RESULTS_ROOT"
  echo "  Actions:    build | native_build | bench | vvl (strict whitelist)"
  echo "  Press Ctrl+C to stop."

  while true; do
    write_daemon_status "idle" ""
    if [[ -f "$REQUEST_FILE" ]]; then
      process_queue_request "$REQUEST_FILE" || true
    fi
    sleep "$POLL_INTERVAL"
  done
}

# ==============================================================================
# CLI Argument Parsing
# ==============================================================================

while [[ $# -gt 0 ]]; do
  case "$1" in
    --watch)
      MODE="watch"
      shift
      ;;
    --print-systemd-unit)
      MODE="print-systemd"
      shift
      ;;
    --suite)
      [[ $# -ge 2 ]] || { echo "ERROR: --suite requires an argument" >&2; exit 2; }
      SUITE="$2"
      shift 2
      ;;
    --scenes)
      [[ $# -ge 2 ]] || { echo "ERROR: --scenes requires a comma-separated scene list" >&2; exit 2; }
      validate_scenes_csv "$2"
      CUSTOM_SCENES="$2"
      shift 2
      ;;
    --tag)
      [[ $# -ge 2 ]] || { echo "ERROR: --tag requires a label" >&2; exit 2; }
      validate_label "$2" "--tag"
      TAG="$2"
      shift 2
      ;;
    --run-id)
      [[ $# -ge 2 ]] || { echo "ERROR: --run-id requires an id" >&2; exit 2; }
      validate_label "$2" "--run-id"
      RUN_ID_OVERRIDE="$2"
      shift 2
      ;;
    --compare)
      [[ $# -ge 2 ]] || { echo "ERROR: --compare requires a baseline directory" >&2; exit 2; }
      COMPARE_DIR="$2"
      shift 2
      ;;
    --world)
      [[ $# -ge 2 ]] || { echo "ERROR: --world requires a save name" >&2; exit 2; }
      BENCH_WORLD="$2"
      shift 2
      ;;
    --scale)
      [[ $# -ge 2 ]] || { echo "ERROR: --scale requires a float" >&2; exit 2; }
      SCALE="$2"
      shift 2
      ;;
    --upscaler)
      [[ $# -ge 2 ]] || { echo "ERROR: --upscaler requires fsr3|dlss|none" >&2; exit 2; }
      UPSCALER="$2"
      shift 2
      ;;
    --window-size)
      [[ $# -ge 2 ]] || { echo "ERROR: --window-size requires WxH" >&2; exit 2; }
      WINDOW_SIZE="$2"
      shift 2
      ;;
    --warmup-frames)
      [[ $# -ge 2 ]] || { echo "ERROR: --warmup-frames requires an integer" >&2; exit 2; }
      WARMUP_FRAMES="$2"
      shift 2
      ;;
    --sample-frames)
      [[ $# -ge 2 ]] || { echo "ERROR: --sample-frames requires an integer" >&2; exit 2; }
      SAMPLE_FRAMES="$2"
      shift 2
      ;;
    --rt-mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --rt-mode requires off|hybrid|full" >&2; exit 2; }
      RT_MODE="$2"
      shift 2
      ;;
    --rt-radius)
      [[ $# -ge 2 ]] || { echo "ERROR: --rt-radius requires 6..20" >&2; exit 2; }
      RT_RADIUS="$2"
      shift 2
      ;;
    --cloud-quality)
      [[ $# -ge 2 ]] || { echo "ERROR: --cloud-quality requires performance|balanced|high" >&2; exit 2; }
      CLOUD_QUALITY="$2"
      shift 2
      ;;
    --render-distance)
      [[ $# -ge 2 ]] || { echo "ERROR: --render-distance requires 2..64" >&2; exit 2; }
      RENDER_DISTANCE="$2"
      shift 2
      ;;
    --gc)
      [[ $# -ge 2 ]] || { echo "ERROR: --gc requires g1|zgc" >&2; exit 2; }
      case "${2,,}" in
        g1|zgc) GC_MODE="${2,,}" ;;
        *) echo "ERROR: Invalid --gc '$2' (expected: g1 | zgc)" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --hdr-dump)
      HDR_DUMP=1
      shift
      ;;
    --validation)
      VALIDATION="true"
      shift
      ;;
    --build-first)
      BUILD_FIRST=1
      shift
      ;;
    --timeout)
      [[ $# -ge 2 ]] || { echo "ERROR: --timeout requires seconds" >&2; exit 2; }
      TIMEOUT_SEC="$2"
      shift 2
      ;;
    --poll-interval)
      [[ $# -ge 2 ]] || { echo "ERROR: --poll-interval requires seconds" >&2; exit 2; }
      POLL_INTERVAL="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$MODE" == "print-systemd" ]]; then
  print_systemd_unit
  exit 0
fi

mkdir -p "$QUEUE_DIR" "$ARCHIVE_DIR" "$RESULTS_ROOT"
detect_java21

if [[ "$MODE" == "watch" ]]; then
  watch_loop
  exit 0
fi

RUN_ID="${RUN_ID_OVERRIDE:-$(date -u +%Y%m%d_%H%M%S)_${TAG}}"
ACTION_NAME="bench"
if [[ "$SUITE" == "vvl" || "$VALIDATION" == "true" ]]; then
  ACTION_NAME="vvl"
fi
execute_bench_run "$RUN_ID" "$ACTION_NAME"
