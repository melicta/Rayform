#!/usr/bin/env python3
"""Cross-scene benchmark, VVL, cave-leak, and linear HDR PFM analyzer for VulkanMod Hybrid Path Tracer.

Pure Python 3 standard library (zero required third-party dependencies).

Usage:
    # Analyze a single benchmark result directory (writes report.json & summary.md)
    python3 scripts/bench_analyze.py build/bench-results/<run_id>

    # Compare candidate run against a baseline run
    python3 scripts/bench_analyze.py build/bench-results/<candidate> --compare build/bench-results/<baseline>

    # Compare two linear HDR Portable FloatMap (.pfm) dumps (rMSE, SMAPE, log-PSNR)
    python3 scripts/bench_analyze.py --compare-pfm ref.pfm cand.pfm

    # White Furnace energy-conservation check on a linear HDR .pfm dump
    python3 scripts/bench_analyze.py --white-furnace furnace.pfm --expected 1.0

    # Temporal flicker index across a sequence of PFM or PNG burst frames
    python3 scripts/bench_analyze.py --temporal-flicker frame0.pfm frame1.pfm frame2.pfm ...
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VRAM_TARGET_MIB = 8192.0  # RTX 2070 Super 8 GiB VRAM budget
GBUFFER_MIN_NON_SKY_MS = 0.03
SKY_ONLY_SCENES = frozenset({
    "weather_thunderstorm",
    "night_full_moon",
    "night_crescent_clouds",
})


def _is_sky_scene(scene_name: str) -> bool:
    s = scene_name.lower()
    return s.startswith("sky_") or s.startswith("cloud_") or s in SKY_ONLY_SCENES

ALL_PASSES: Tuple[str, ...] = (
    "FRAME_TOTAL",
    "GBUFFER",
    "SHADOW_MAP",
    "VOXEL_UPLOAD",
    "LIGHT_GRID",
    "RT_AS_BUILD",
    "TLAS_BUILD",
    "ATMO_LUTS",
    "DIRECT_LIGHT",
    "WINDOW_A",
    "WINDOW_B",
    "SIGMA_SUN",
    "DIFFUSE_GI",
    "SVGF_DENOISE",
    "RT_SPECULAR",
    "CLOUDS_FOG",
    "CLOUD_MARCH",
    "CLOUD_RESOLVE",
    "TRANSLUCENT",
    "FORWARD_ENTITY",
    "RAIN_SIM",
    "RAIN_RENDER",
    "UPSCALER",
    "HAND_PASS",
    "TONEMAP_HUD",
)

KEY_SUMMARY_PASSES: Tuple[str, ...] = (
    "FRAME_TOTAL",
    "GBUFFER",
    "SHADOW_MAP",
    "WINDOW_A",
    "WINDOW_B",
    "SIGMA_SUN",
    "DIRECT_LIGHT",
    "DIFFUSE_GI",
    "SVGF_DENOISE",
    "RT_SPECULAR",
    "CLOUDS_FOG",
    "TRANSLUCENT",
    "UPSCALER",
    "TONEMAP_HUD",
)

VVL_RE = re.compile(
    r"(Validation Error|VUID-[A-Za-z0-9_\-]+|doesn't match the VkImageView|does not match the VkImageView)"
)
SHUTDOWN_VVL_RE = re.compile(r"VUID-vkDestroyDevice-device-05137")
DEVICE_LOST_RE = re.compile(r"(VK_ERROR_DEVICE_LOST|VulkanDeviceLostException)")
BENCH_SUMMARY_RE = re.compile(r"\[BENCH_SUMMARY\]\s+(.*)")
BENCH_HITCH_RE = re.compile(r"\[BENCH_HITCH\]\s+(.*)")
BENCH_LINE_RE = re.compile(r"\[Bench:([^\]]+)\]\s*(.*)")
GPU_PROFILER_LINE_RE = re.compile(r"\[GpuPassProfiler\]\s*(?:\(60f avg\)\s*)?(.*)")
EXPOSURE_RE = re.compile(r"\[HybridExposure\]\s*adaptedExp=([0-9.\-]+),\s*rawAvgLum=([0-9.\-]+)")
DYNAMIC_LAMP_RE = re.compile(r"diag_dynamic_light_step:\s*lamp=(ON|OFF)\s+at\s+worldFrame=(\d+)")
FPS_AVG_RE = re.compile(r"\bFPS_avg=([0-9]+(?:\.[0-9]+)?)\s*\(([0-9]+(?:\.[0-9]+)?)ms\)")
FPS_1LOW_RE = re.compile(r"\bFPS_1%low=([0-9]+(?:\.[0-9]+)?)\s*\(([0-9]+(?:\.[0-9]+)?)ms\)")
FRAMES_RE = re.compile(r"\bframes=(\d+)")
FPS_FALLBACK_RE = re.compile(r"\bFPS=([0-9]+(?:\.[0-9]+)?)")
PASS_TIME_RE = re.compile(r"\b([A-Z0-9_]+)=([0-9]+(?:\.[0-9]+)?)ms\b")
KEY_VAL_RE = re.compile(r"([a-z0-9_]+)=([^\s]+)")
PASSES_BRACE_RE = re.compile(r"passes=\{([^}]*)\}")


def _luma(r: float, g: float, b: float) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_8bit(path: Path) -> Tuple[int, int, int, List[bytearray]]:
    """Decode an 8-bit RGB or RGBA non-interlaced PNG with filter types 0..4."""
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: invalid PNG signature")

    offset = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks: List[bytes] = []

    while offset + 8 <= len(data):
        length, chunk_type = struct.unpack(">I4s", data[offset : offset + 8])
        offset += 8
        chunk_data = data[offset : offset + length]
        offset += length + 4
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, compression, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if compression != 0 or flt != 0:
                raise ValueError(f"{path}: unsupported PNG compression/filter")
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0 or width <= 0 or height <= 0:
        raise ValueError(
            f"{path}: unsupported PNG format (w={width}, h={height}, depth={bit_depth}, type={color_type})"
        )
    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    if len(raw) < height * (stride + 1):
        raise ValueError(f"{path}: truncated IDAT stream")

    rows: List[bytearray] = []
    prev_row = bytearray(stride)
    pos = 0
    for _ in range(height):
        flt_type = raw[pos]
        pos += 1
        cur = bytearray(raw[pos : pos + stride])
        pos += stride
        if flt_type == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif flt_type == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev_row[i]) & 0xFF
        elif flt_type == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt_type == 4:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        elif flt_type != 0:
            raise ValueError(f"{path}: unsupported PNG filter {flt_type}")
        rows.append(cur)
        prev_row = cur
    return width, height, bpp, rows


def analyze_png(path: Path) -> Dict[str, Any]:
    width, height, bpp, rows = decode_png_8bit(path)
    inv255 = 1.0 / 255.0
    x_step = 4 if width >= 2000 else (2 if width >= 1000 else 1)
    y_step = 4 if height >= 1000 else (2 if height >= 500 else 1)

    top_end = max(1, int(height * 0.45))
    hud_top_y = int(height * 0.08)
    hud_top_x = int(width * 0.16)
    hud_bot_y = int(height * 0.88)
    top_lums: List[float] = []
    sum_r = sum_b = 0.0
    clipped = 0
    for y in range(0, top_end, y_step):
        row = rows[y]
        for x in range(0, width, x_step):
            if y < hud_top_y and x < hud_top_x:
                continue
            off = x * bpp
            r, g, b = row[off] * inv255, row[off + 1] * inv255, row[off + 2] * inv255
            top_lums.append(_luma(r, g, b))
            sum_r += r
            sum_b += b
            if max(r, g, b) > 0.96:
                clipped += 1
    top_lums.sort()
    n_top = len(top_lums)

    full_lums: List[float] = []
    full_r = full_b = 0.0
    for y in range(0, hud_bot_y, y_step):
        row = rows[y]
        for x in range(0, width, x_step):
            if y < hud_top_y and x < hud_top_x:
                continue
            off = x * bpp
            r, g, b = row[off] * inv255, row[off + 1] * inv255, row[off + 2] * inv255
            full_lums.append(_luma(r, g, b))
            full_r += r
            full_b += b
    full_lums.sort()
    n_full = len(full_lums)
    mean_r = full_r / n_full if n_full else 0.0
    mean_b = full_b / n_full if n_full else 0.0
    top_r = sum_r / n_top if n_top else 0.0
    top_b = sum_b / n_top if n_top else 0.0

    return {
        "file": path.name,
        "width": width,
        "height": height,
        "top_mean_lum": round(sum(top_lums) / n_top if n_top else 0.0, 5),
        "top_rb_ratio": round(top_r / top_b if top_b > 1e-6 else (999.0 if top_r > 1e-6 else 1.0), 4),
        "clipped_pct": round(100.0 * clipped / n_top if n_top else 0.0, 3),
        "full_mean_lum": round(sum(full_lums) / n_full if n_full else 0.0, 5),
        "p50_luma": round(_percentile(full_lums, 0.50), 5),
        "p95_luma": round(_percentile(full_lums, 0.95), 5),
        "p99_luma": round(_percentile(full_lums, 0.99), 5),
        "rb_ratio": round(mean_r / mean_b if mean_b > 1e-6 else (999.0 if mean_r > 1e-6 else 1.0), 4),
    }


# =============================================================================
# Linear HDR Portable FloatMap (.pfm) Reader & Quantitative Reference PT Metrics
# =============================================================================


def read_pfm(path: Path) -> Tuple[int, int, int, Tuple[float, ...]]:
    """Read a binary PFM (PF=RGB or Pf=grayscale) image into top-to-bottom float tuple."""
    data = path.read_bytes()
    nl1 = data.find(b"\n")
    nl2 = data.find(b"\n", nl1 + 1)
    nl3 = data.find(b"\n", nl2 + 1)
    if nl1 < 0 or nl2 < 0 or nl3 < 0:
        raise ValueError(f"{path}: invalid PFM header")
    magic = data[:nl1].decode("ascii").strip()
    if magic == "PF":
        channels = 3
    elif magic == "Pf":
        channels = 1
    else:
        raise ValueError(f"{path}: unsupported PFM magic '{magic}'")
    dims = data[nl1 + 1 : nl2].decode("ascii").strip().split()
    if len(dims) != 2:
        raise ValueError(f"{path}: invalid PFM dimensions '{dims}'")
    width, height = int(dims[0]), int(dims[1])
    scale = float(data[nl2 + 1 : nl3].decode("ascii").strip())
    if width <= 0 or height <= 0 or scale == 0.0:
        raise ValueError(f"{path}: invalid PFM metadata ({width}x{height}, scale={scale})")

    endian = "<" if scale < 0.0 else ">"
    payload = data[nl3 + 1 :]
    count = width * height * channels
    expected_bytes = count * 4
    if len(payload) < expected_bytes:
        raise ValueError(f"{path}: truncated PFM payload ({len(payload)} < {expected_bytes})")

    vals = struct.unpack(f"{endian}{count}f", payload[:expected_bytes])
    # PFM rows are stored bottom-to-top; flip to top-to-bottom for uniform indexing.
    row_len = width * channels
    top_down: List[float] = []
    for y in range(height - 1, -1, -1):
        start = y * row_len
        top_down.extend(vals[start : start + row_len])
    return width, height, channels, tuple(top_down)


def analyze_pfm_stats(path: Path) -> Dict[str, Any]:
    w, h, ch, vals = read_pfm(path)
    n_px = w * h
    nan_px = inf_px = neg_px = 0
    lums: List[float] = []
    for i in range(0, len(vals), ch):
        if ch == 3:
            r, g, b = vals[i], vals[i + 1], vals[i + 2]
            if math.isnan(r) or math.isnan(g) or math.isnan(b):
                nan_px += 1
                continue
            if math.isinf(r) or math.isinf(g) or math.isinf(b):
                inf_px += 1
                continue
            if r < -1e-6 or g < -1e-6 or b < -1e-6:
                neg_px += 1
            lums.append(_luma(r, g, b))
        else:
            v = vals[i]
            if math.isnan(v):
                nan_px += 1
                continue
            if math.isinf(v):
                inf_px += 1
                continue
            if v < -1e-6:
                neg_px += 1
            lums.append(v)

    lums.sort()
    mean_lum = sum(lums) / len(lums) if lums else 0.0
    return {
        "file": path.name,
        "width": w,
        "height": h,
        "channels": ch,
        "pixels": n_px,
        "nan_pixels": nan_px,
        "inf_pixels": inf_px,
        "neg_pixels": neg_px,
        "min_luma": round(lums[0], 6) if lums else 0.0,
        "mean_luma": round(mean_lum, 6),
        "p50_luma": round(_percentile(lums, 0.50), 6),
        "p95_luma": round(_percentile(lums, 0.95), 6),
        "p99_luma": round(_percentile(lums, 0.99), 6),
        "max_luma": round(lums[-1], 6) if lums else 0.0,
    }


def compare_pfm(ref_path: Path, cand_path: Path, eps: float = 1e-3) -> Dict[str, Any]:
    """Compute rMSE, SMAPE, log-PSNR, and NaN/Inf integrity between linear HDR PFM dumps."""
    rw, rh, rch, rvals = read_pfm(ref_path)
    cw, ch, cch, cvals = read_pfm(cand_path)
    if (rw, rh, rch) != (cw, ch, cch):
        raise ValueError(
            f"PFM dimension mismatch: ref={rw}x{rh}x{rch} vs cand={cw}x{ch}x{cch}"
        )

    rmse_sum = 0.0
    smape_sum = 0.0
    log_mse_sum = 0.0
    max_log_ref = 0.0
    valid = 0
    cand_nan = cand_inf = 0

    for rv, cv in zip(rvals, cvals):
        if math.isnan(cv):
            cand_nan += 1
            continue
        if math.isinf(cv):
            cand_inf += 1
            continue
        if math.isnan(rv) or math.isinf(rv):
            continue
        diff = cv - rv
        rmse_sum += (diff * diff) / (rv * rv + eps)
        smape_sum += (2.0 * abs(diff)) / (abs(cv) + abs(rv) + eps)
        lr = math.log(1.0 + max(0.0, rv))
        lc = math.log(1.0 + max(0.0, cv))
        ld = lc - lr
        log_mse_sum += ld * ld
        if lr > max_log_ref:
            max_log_ref = lr
        valid += 1

    if valid == 0:
        raise ValueError("No valid finite samples to compare")

    rel_mse = rmse_sum / valid
    smape = smape_sum / valid
    log_mse = log_mse_sum / valid
    peak = max(1.0, max_log_ref)
    log_psnr = 99.99 if log_mse <= 1e-12 else 10.0 * math.log10((peak * peak) / log_mse)

    return {
        "ref": str(ref_path),
        "cand": str(cand_path),
        "width": rw,
        "height": rh,
        "channels": rch,
        "valid_samples": valid,
        "cand_nan_samples": cand_nan,
        "cand_inf_samples": cand_inf,
        "rMSE": round(rel_mse, 6),
        "SMAPE": round(smape, 6),
        "SMAPE_pct": round(smape * 100.0, 3),
        "log_PSNR_db": round(log_psnr, 3),
    }


def evaluate_white_furnace(pfm_path: Path, expected: float = 1.0, tolerance: float = 0.05) -> Dict[str, Any]:
    """Verify energy conservation in a White Furnace test (no energy gain > 1+tol, no darkening)."""
    stats = analyze_pfm_stats(pfm_path)
    mean_l = float(stats["mean_luma"])
    max_l = float(stats["max_luma"])
    rel_err = abs(mean_l - expected) / max(1e-6, expected)
    energy_gain = max_l > expected * (1.0 + tolerance * 2.0)
    passed = (
        stats["nan_pixels"] == 0
        and stats["inf_pixels"] == 0
        and rel_err <= tolerance
        and not energy_gain
    )
    return {
        **stats,
        "expected": expected,
        "tolerance": tolerance,
        "relative_error": round(rel_err, 6),
        "energy_gain_detected": energy_gain,
        "status": "PASS" if passed else "FAIL",
    }


def compute_temporal_flicker(paths: Sequence[Path]) -> Dict[str, Any]:
    """Compute normalized frame-to-frame luminance RMS delta across PFM or PNG burst frames."""
    if len(paths) < 2:
        raise ValueError("Need at least 2 frames to compute temporal flicker index")

    frames_luma: List[List[float]] = []
    for p in paths:
        if p.suffix.lower() == ".pfm":
            w, h, ch, vals = read_pfm(p)
            stride = max(1, (w * h) // 65536)
            lums = []
            for idx in range(0, w * h, stride):
                off = idx * ch
                if ch == 3:
                    l = _luma(vals[off], vals[off + 1], vals[off + 2])
                else:
                    l = vals[off]
                lums.append(0.0 if (math.isnan(l) or math.isinf(l)) else l)
            frames_luma.append(lums)
        else:
            w, h, bpp, rows = decode_png_8bit(p)
            x_step = 4 if w >= 2000 else 2
            y_step = 4 if h >= 1000 else 2
            inv255 = 1.0 / 255.0
            lums = []
            for y in range(0, h, y_step):
                row = rows[y]
                for x in range(0, w, x_step):
                    off = x * bpp
                    lums.append(_luma(row[off] * inv255, row[off + 1] * inv255, row[off + 2] * inv255))
            frames_luma.append(lums)

    pair_indices: List[float] = []
    for a, b in zip(frames_luma[:-1], frames_luma[1:]):
        n = min(len(a), len(b))
        if n == 0:
            continue
        sq_diff = sum((b[i] - a[i]) ** 2 for i in range(n)) / n
        mean_l = sum(0.5 * (a[i] + b[i]) for i in range(n)) / n
        rms = math.sqrt(sq_diff)
        pair_indices.append(rms / max(mean_l, 1e-4))

    avg_flicker = sum(pair_indices) / len(pair_indices) if pair_indices else 0.0
    max_flicker = max(pair_indices) if pair_indices else 0.0
    return {
        "frames": len(paths),
        "flicker_index_avg": round(avg_flicker, 6),
        "flicker_index_max": round(max_flicker, 6),
        "per_step": [round(x, 6) for x in pair_indices],
    }


# =============================================================================
# Log & Summary JSON Parsing
# =============================================================================


def parse_scene_log(
    log_path: Path,
    summary_json_path: Optional[Path] = None,
    mc_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    gradle_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    mc_text = (
        mc_log_path.read_text(encoding="utf-8", errors="replace")
        if (mc_log_path is not None and mc_log_path.is_file())
        else ""
    )

    vvl_errors = 0
    vvl_samples: List[str] = []
    shutdown_vvl_leaks = 0
    device_lost = False
    timed_out = False
    main_menu_hang = False

    def _scan_vvl_lines(lines: Sequence[str], skip_if_in_text: str = "") -> None:
        nonlocal vvl_errors, shutdown_vvl_leaks, device_lost, timed_out, main_menu_hang
        for line in lines:
            if DEVICE_LOST_RE.search(line):
                device_lost = True
            if "[WATCHDOG] TIMEOUT" in line:
                timed_out = True
            if "never left TitleScreen" in line or "still on TitleScreen" in line:
                main_menu_hang = True

            is_shutdown = bool(SHUTDOWN_VVL_RE.search(line))
            is_vvl = (not is_shutdown) and bool(VVL_RE.search(line))
            if is_shutdown or is_vvl:
                stripped = line.strip()
                if skip_if_in_text and stripped and stripped in skip_if_in_text:
                    continue
                if is_shutdown:
                    shutdown_vvl_leaks += 1
                else:
                    vvl_errors += 1
                    if len(vvl_samples) < 5:
                        vvl_samples.append(stripped[:220])

    # Prefer ${scene}_mc.log (full Minecraft/VVL log from run/logs/latest.log) as primary source,
    # then inspect ${scene}.log for watchdog markers and any native stderr VVL lines not in _mc.log.
    if mc_text:
        _scan_vvl_lines(mc_text.splitlines())
        if gradle_text:
            _scan_vvl_lines(gradle_text.splitlines(), skip_if_in_text=mc_text)
    elif gradle_text:
        _scan_vvl_lines(gradle_text.splitlines())

    scene_stem = log_path.stem[:-3] if log_path.stem.endswith("_mc") else log_path.stem

    rec: Dict[str, Any] = {
        "scene": scene_stem,
        "log_file": log_path.name if log_path.is_file() else None,
        "mc_log_file": mc_log_path.name if (mc_log_path is not None and mc_log_path.is_file()) else None,
        "frames": 0,
        "fps_avg": None,
        "fps_1pct": None,
        "fps_01pct": None,
        "frame_ms_avg": None,
        "frame_ms_p50": None,
        "frame_ms_p95": None,
        "frame_ms_p99": None,
        "frame_ms_p999": None,
        "frame_ms_max": None,
        "hitches_20ms": None,
        "hitches_33ms": None,
        "hitches_top": [],
        "vram_used_mib": None,
        "vram_peak_mib": None,
        "vram_budget_mib": None,
        "vram_heap_mib": None,
        "vram_vma_mib": None,
        "adapted_exp": None,
        "avg_lum": None,
        "passes_ms": {},
        "vvl_errors": vvl_errors,
        "vvl_samples": vvl_samples,
        "shutdown_vvl_leaks": shutdown_vvl_leaks,
        "device_lost": device_lost,
        "timed_out": timed_out,
        "main_menu_hang": main_menu_hang,
        "empty_sky_warning": False,
        "lamp_events": [],
    }

    # 1. Load structured summary JSON if written directly by HybridBenchmarkHelper
    if summary_json_path is not None and summary_json_path.is_file():
        try:
            j = json.loads(summary_json_path.read_text(encoding="utf-8"))
            for key in (
                "scene",
                "frames",
                "fps_avg",
                "fps_1pct",
                "fps_01pct",
                "frame_ms_avg",
                "frame_ms_p50",
                "frame_ms_p95",
                "frame_ms_p99",
                "frame_ms_p999",
                "frame_ms_max",
                "gpu_ms_avg",
                "gpu_ms_p50",
                "gpu_ms_p99",
                "gpu_ms_p999",
                "gpu_ms_max",
                "hitches_14_3ms",
                "hitches_20ms",
                "hitches_33ms",
                "vram_used_mib",
                "vram_peak_mib",
                "vram_budget_mib",
                "vram_heap_mib",
                "vram_vma_mib",
                "adapted_exp",
                "avg_lum",
                "render_scale",
                "upscaler",
                "rt_mode",
                "rt_radius",
                "cloud_quality",
                "render_distance",
                "tour",
                "waypoint_count",
                "gc",
                "top_spikes",
                "waypoints",
            ):
                if key in j and j[key] is not None:
                    rec[key] = j[key]
            if isinstance(j.get("passes_ms"), dict):
                rec["passes_ms"].update({k: float(v) for k, v in j["passes_ms"].items()})
        except Exception:
            pass

    # Ordered log texts: prefer _mc.log, fall back to .log
    ordered_texts = [t for t in (mc_text, gradle_text) if t]

    def _find_preferred(pattern: re.Pattern[str]) -> List[Any]:
        for t in ordered_texts:
            hits = pattern.findall(t)
            if hits:
                return hits
        return []

    # 2. Parse [BENCH_SUMMARY] marker line(s) from log (preferring _mc.log)
    summary_matches = _find_preferred(BENCH_SUMMARY_RE)
    if summary_matches:
        payload = summary_matches[-1]
        pb = PASSES_BRACE_RE.search(payload)
        if pb:
            for item in pb.group(1).split(","):
                item = item.strip()
                if "=" in item:
                    pk, pv = item.split("=", 1)
                    try:
                        rec["passes_ms"][pk.strip()] = float(pv.strip())
                    except ValueError:
                        pass
            payload_no_passes = payload[: pb.start()] + payload[pb.end() :]
        else:
            payload_no_passes = payload

        for k, v in KEY_VAL_RE.findall(payload_no_passes):
            if k == "scene":
                rec["scene"] = v
            elif k in (
                "frames",
                "hitches_20ms",
                "hitches_33ms",
                "vram_used_mib",
                "vram_peak_mib",
                "vram_budget_mib",
                "vram_heap_mib",
                "vram_vma_mib",
            ):
                try:
                    if rec[k] in (None, 0):
                        rec[k] = int(v)
                except ValueError:
                    pass
            elif k in (
                "fps_avg",
                "fps_1pct",
                "fps_01pct",
                "frame_ms_avg",
                "frame_ms_p50",
                "frame_ms_p95",
                "frame_ms_p99",
                "frame_ms_p999",
                "frame_ms_max",
                "adapted_exp",
                "avg_lum",
            ):
                try:
                    if rec[k] is None:
                        rec[k] = float(v)
                except ValueError:
                    pass
            elif k == "p999_ms":
                try:
                    if rec["frame_ms_p999"] is None:
                        rec["frame_ms_p999"] = float(v)
                except ValueError:
                    pass
            elif k == "max_ms":
                try:
                    if rec["frame_ms_max"] is None:
                        rec["frame_ms_max"] = float(v)
                except ValueError:
                    pass

    # 2b. Parse optional [BENCH_HITCH] top worst frame spikes
    for hitch_payload in _find_preferred(BENCH_HITCH_RE):
        hrec: Dict[str, Any] = {}
        for k, v in KEY_VAL_RE.findall(hitch_payload):
            if k == "frame":
                try:
                    hrec[k] = int(v)
                except ValueError:
                    pass
            else:
                try:
                    hrec[k] = float(v)
                except ValueError:
                    hrec[k] = v
        if hrec:
            rec["hitches_top"].append(hrec)

    # 3. Backwards-compatible fallback: [Bench:<scene>] lines (preferring _mc.log)
    bench_lines = _find_preferred(BENCH_LINE_RE)
    if bench_lines:
        _, payload = bench_lines[-1]
        mf = FRAMES_RE.search(payload)
        if mf and not rec["frames"]:
            rec["frames"] = int(mf.group(1))
        m_avg = FPS_AVG_RE.search(payload)
        if m_avg:
            if rec["fps_avg"] is None:
                rec["fps_avg"] = float(m_avg.group(1))
            if rec["frame_ms_avg"] is None:
                rec["frame_ms_avg"] = float(m_avg.group(2))
        m_1low = FPS_1LOW_RE.search(payload)
        if m_1low:
            if rec["fps_1pct"] is None:
                rec["fps_1pct"] = float(m_1low.group(1))
            if rec["frame_ms_p99"] is None:
                rec["frame_ms_p99"] = float(m_1low.group(2))
        for pname, pval in PASS_TIME_RE.findall(payload):
            if pname in ALL_PASSES and pname not in rec["passes_ms"]:
                rec["passes_ms"][pname] = float(pval)

    # 4. Fallback: [GpuPassProfiler] (60f avg) lines (preferring _mc.log)
    if rec["fps_avg"] is None:
        m_all = _find_preferred(FPS_FALLBACK_RE)
        if m_all:
            rec["fps_avg"] = float(m_all[-1])
            if rec["fps_avg"] > 0.0 and rec["frame_ms_avg"] is None:
                rec["frame_ms_avg"] = 1000.0 / rec["fps_avg"]
    if not rec["passes_ms"]:
        gp_lines = _find_preferred(GPU_PROFILER_LINE_RE)
        if gp_lines:
            for pname, pval in PASS_TIME_RE.findall(gp_lines[-1]):
                if pname in ALL_PASSES:
                    rec["passes_ms"][pname] = float(pval)

    # 5. Exposure & dynamic lamp markers (preferring _mc.log)
    exp_matches = _find_preferred(EXPOSURE_RE)
    if exp_matches:
        if rec["adapted_exp"] is None:
            rec["adapted_exp"] = float(exp_matches[-1][0])
        if rec["avg_lum"] is None:
            rec["avg_lum"] = float(exp_matches[-1][1])

    for state, wf in _find_preferred(DYNAMIC_LAMP_RE):
        rec["lamp_events"].append({"state": state, "world_frame": int(wf)})

    # Derive missing frame_ms_avg from fps_avg or vice versa
    if rec["frame_ms_avg"] is None and rec["fps_avg"] and rec["fps_avg"] > 0:
        rec["frame_ms_avg"] = 1000.0 / rec["fps_avg"]
    if rec["fps_avg"] is None and rec["frame_ms_avg"] and rec["frame_ms_avg"] > 0:
        rec["fps_avg"] = 1000.0 / rec["frame_ms_avg"]
    if rec["frame_ms_p99"] is None and rec["fps_1pct"] and rec["fps_1pct"] > 0:
        rec["frame_ms_p99"] = 1000.0 / rec["fps_1pct"]
    if rec["fps_01pct"] is None and rec["frame_ms_p999"] and rec["frame_ms_p999"] > 0:
        rec["fps_01pct"] = 1000.0 / rec["frame_ms_p999"]
    if rec["frame_ms_p999"] is None and rec["fps_01pct"] and rec["fps_01pct"] > 0:
        rec["frame_ms_p999"] = 1000.0 / rec["fps_01pct"]

    gbuf_ms = rec["passes_ms"].get("GBUFFER")
    if (
        not _is_sky_scene(str(rec["scene"]))
        and gbuf_ms is not None
        and float(gbuf_ms) < GBUFFER_MIN_NON_SKY_MS
    ):
        rec["empty_sky_warning"] = True

    return rec


def load_run_dir(run_dir: Path) -> Dict[str, Any]:
    logs_dir = run_dir / "logs" if (run_dir / "logs").is_dir() else run_dir
    shots_dir = run_dir / "screenshots"
    hdr_dir = run_dir / "hdr"
    summaries_dir = run_dir / "summaries"

    scene_names: set[str] = set()
    for lp in sorted(logs_dir.glob("*.log")):
        if lp.stem in ("build", "native_build"):
            continue
        base = lp.stem[:-3] if lp.stem.endswith("_mc") else lp.stem
        if base in ("build", "native_build"):
            continue
        scene_names.add(base)

    if summaries_dir.is_dir():
        for sj in sorted(summaries_dir.glob("*.json")):
            scene_names.add(sj.stem)

    scenes: Dict[str, Dict[str, Any]] = {}
    for name in sorted(scene_names):
        lp = logs_dir / f"{name}.log"
        mc_lp = logs_dir / f"{name}_mc.log"
        sj = summaries_dir / f"{name}.json" if summaries_dir.is_dir() else None
        scenes[name] = parse_scene_log(lp, sj, mc_log_path=mc_lp)

    images: Dict[str, Dict[str, Any]] = {}
    if shots_dir.is_dir():
        for pp in sorted(shots_dir.glob("*.png")):
            try:
                images[pp.stem] = analyze_png(pp)
            except Exception as exc:
                images[pp.stem] = {"file": pp.name, "error": str(exc)}

    hdr_dumps: Dict[str, Dict[str, Any]] = {}
    if hdr_dir.is_dir():
        for fp in sorted(hdr_dir.glob("*.pfm")):
            try:
                hdr_dumps[fp.stem] = analyze_pfm_stats(fp)
            except Exception as exc:
                hdr_dumps[fp.stem] = {"file": fp.name, "error": str(exc)}

    return {
        "run_dir": str(run_dir),
        "scenes": scenes,
        "images": images,
        "hdr_dumps": hdr_dumps,
    }


def evaluate_invariants(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    scenes: Dict[str, Dict[str, Any]] = run["scenes"]
    images: Dict[str, Dict[str, Any]] = run["images"]
    hdr_dumps: Dict[str, Dict[str, Any]] = run["hdr_dumps"]
    checks: List[Dict[str, Any]] = []

    def add(name: str, passed: Optional[bool], detail: str) -> None:
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        checks.append({"name": name, "status": status, "detail": detail})

    if scenes:
        total_vvl = sum(int(s.get("vvl_errors", 0)) for s in scenes.values())
        total_shutdown = sum(int(s.get("shutdown_vvl_leaks", 0)) for s in scenes.values())
        add(
            "vvl_zero_runtime_errors",
            total_vvl == 0,
            f"runtime_vvl_errors={total_vvl} (ignored_shutdown_05137={total_shutdown})",
        )

        failed_exec = [
            k for k, s in scenes.items()
            if s.get("device_lost") or s.get("timed_out") or s.get("main_menu_hang")
        ]
        add(
            "no_device_lost_or_hang",
            len(failed_exec) == 0,
            "all scenes completed cleanly" if not failed_exec else f"failed={','.join(failed_exec)}",
        )

        vram_peaks = [
            (k, int(s["vram_peak_mib"] or s["vram_used_mib"]))
            for k, s in scenes.items()
            if (s.get("vram_peak_mib") or s.get("vram_used_mib"))
        ]
        if vram_peaks:
            worst_scene, worst_mib = max(vram_peaks, key=lambda item: item[1])
            pct = 100.0 * worst_mib / VRAM_TARGET_MIB
            add(
                "vram_within_8gib_budget",
                worst_mib <= VRAM_TARGET_MIB,
                f"peak={worst_mib} MiB ({pct:.1f}% of {int(VRAM_TARGET_MIB)} MiB) in '{worst_scene}'",
            )
        else:
            add("vram_within_8gib_budget", None, "no VRAM telemetry recorded")

        empty_sky_scenes = [
            f"{k}(GBUFFER={float(s['passes_ms']['GBUFFER']):.3f}ms)"
            for k, s in sorted(scenes.items())
            if s.get("empty_sky_warning")
        ]
        if empty_sky_scenes:
            checks.append({
                "name": "terrain_gbuffer_non_sky",
                "status": "WARN",
                "detail": f"EMPTY-SKY CAPTURE WARNING (GBUFFER < {GBUFFER_MIN_NON_SKY_MS:.2f}ms): {', '.join(empty_sky_scenes)}",
            })
        else:
            non_sky_with_gbuf = [
                k for k, s in scenes.items()
                if not _is_sky_scene(str(s.get("scene", k))) and "GBUFFER" in s.get("passes_ms", {})
            ]
            if non_sky_with_gbuf:
                add(
                    "terrain_gbuffer_non_sky",
                    True,
                    f"all {len(non_sky_with_gbuf)} non-sky scenes have GBUFFER >= {GBUFFER_MIN_NON_SKY_MS:.2f}ms",
                )
    else:
        add("vvl_zero_runtime_errors", None, "no scene logs found")
        add("no_device_lost_or_hang", None, "no scene logs found")

    # Cave light-leak invariants (non-negotiable Overworld 0% leak contract)
    if "cave_leak" in images and "error" not in images["cave_leak"]:
        im = images["cave_leak"]
        rb = float(im["top_rb_ratio"])
        tm = float(im["top_mean_lum"])
        hdr_ok = True
        hdr_detail = ""
        if "cave_leak" in hdr_dumps and "error" not in hdr_dumps["cave_leak"]:
            h_mean = float(hdr_dumps["cave_leak"].get("mean_lum", 0.0))
            hdr_ok = (h_mean < 0.04)
            hdr_detail = f", hdr_mean_lum={h_mean:.5f}"
        add(
            "cave_leak_zero_wall_leak",
            (rb < 1.05 and tm < 0.24 and hdr_ok),
            f"top_rb_ratio={rb:.4f}, top_mean_lum={tm:.5f}{hdr_detail}",
        )
    if "cave_sealed" in images and "error" not in images["cave_sealed"]:
        im = images["cave_sealed"]
        p99 = float(im["p99_luma"])
        fm = float(im["full_mean_lum"])
        tm = float(im["top_mean_lum"])
        hdr_ok = True
        hdr_detail = ""
        if "cave_sealed" in hdr_dumps and "error" not in hdr_dumps["cave_sealed"]:
            h_p99 = float(hdr_dumps["cave_sealed"].get("p99_lum", 0.0))
            h_mean = float(hdr_dumps["cave_sealed"].get("mean_lum", 0.0))
            hdr_ok = (h_p99 < 0.005 and h_mean < 0.002)
            hdr_detail = f", hdr_mean={h_mean:.6f}, hdr_p99={h_p99:.6f}"
        add(
            "cave_sealed_zero_skylight_leak",
            (p99 < 0.05 and fm < 0.025 and tm < 0.025 and hdr_ok),
            f"p99_luma={p99:.5f}, full_mean_lum={fm:.5f}, top_mean_lum={tm:.5f}{hdr_detail}",
        )

    if hdr_dumps:
        bad_hdr = [
            f"{k}(nan={v.get('nan_pixels', 0)},inf={v.get('inf_pixels', 0)})"
            for k, v in hdr_dumps.items()
            if "error" in v or v.get("nan_pixels", 0) > 0 or v.get("inf_pixels", 0) > 0
        ]
        add(
            "hdr_pfm_zero_nan_inf",
            len(bad_hdr) == 0,
            f"checked {len(hdr_dumps)} PFM dumps cleanly" if not bad_hdr else f"corrupt={','.join(bad_hdr)}",
        )

    return checks


def compare_runs(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    abs_ms_thresh: float = 0.25,
    pct_thresh: float = 5.0,
) -> Dict[str, Any]:
    b_scenes = baseline["scenes"]
    c_scenes = candidate["scenes"]
    common = sorted(set(b_scenes.keys()) & set(c_scenes.keys()))

    scene_deltas: List[Dict[str, Any]] = []
    pass_regressions: List[Dict[str, Any]] = []
    regressions: List[str] = []

    for sc in common:
        bs = b_scenes[sc]
        cs = c_scenes[sc]
        b_ms = bs.get("frame_ms_avg")
        c_ms = cs.get("frame_ms_avg")
        d_ms = (c_ms - b_ms) if (b_ms is not None and c_ms is not None) else None
        d_pct = (100.0 * d_ms / b_ms) if (d_ms is not None and b_ms and b_ms > 0) else None
        b_fps = bs.get("fps_avg")
        c_fps = cs.get("fps_avg")
        d_fps = (c_fps - b_fps) if (b_fps is not None and c_fps is not None) else None
        b_vram = bs.get("vram_peak_mib") or bs.get("vram_used_mib")
        c_vram = cs.get("vram_peak_mib") or cs.get("vram_used_mib")
        d_vram = (c_vram - b_vram) if (b_vram is not None and c_vram is not None) else None

        is_reg = bool(
            (d_ms is not None and d_ms > abs_ms_thresh)
            or (d_pct is not None and d_pct > pct_thresh)
            or (int(cs.get("vvl_errors", 0)) > int(bs.get("vvl_errors", 0)))
        )
        if is_reg:
            regressions.append(
                f"{sc}: {b_ms:.2f}ms -> {c_ms:.2f}ms ({d_ms:+.2f}ms / {d_pct:+.1f}%)"
                if d_ms is not None and d_pct is not None
                else f"{sc}: VVL/runtime regression"
            )

        # Per-pass deltas for this scene
        b_passes = bs.get("passes_ms", {})
        c_passes = cs.get("passes_ms", {})
        pass_deltas: Dict[str, Dict[str, float]] = {}
        for p in ALL_PASSES:
            if p in b_passes and p in c_passes:
                bp, cp = float(b_passes[p]), float(c_passes[p])
                dp = cp - bp
                dp_pct = (100.0 * dp / bp) if bp > 0.05 else 0.0
                pass_deltas[p] = {
                    "base_ms": round(bp, 3),
                    "cand_ms": round(cp, 3),
                    "delta_ms": round(dp, 3),
                    "delta_pct": round(dp_pct, 2),
                }
                if dp > abs_ms_thresh or (bp >= 0.4 and dp_pct > pct_thresh):
                    pass_regressions.append({
                        "scene": sc,
                        "pass": p,
                        "base_ms": round(bp, 3),
                        "cand_ms": round(cp, 3),
                        "delta_ms": round(dp, 3),
                        "delta_pct": round(dp_pct, 2),
                    })

        scene_deltas.append({
            "scene": sc,
            "base_ms": round(b_ms, 3) if b_ms is not None else None,
            "cand_ms": round(c_ms, 3) if c_ms is not None else None,
            "delta_ms": round(d_ms, 3) if d_ms is not None else None,
            "delta_pct": round(d_pct, 2) if d_pct is not None else None,
            "base_fps": round(b_fps, 2) if b_fps is not None else None,
            "cand_fps": round(c_fps, 2) if c_fps is not None else None,
            "delta_fps": round(d_fps, 2) if d_fps is not None else None,
            "delta_vram_mib": d_vram,
            "regressed": is_reg,
            "passes": pass_deltas,
        })

    # Optional automatic HDR PFM comparison if both runs have hdr/<scene>.pfm
    pfm_comparisons: Dict[str, Any] = {}
    b_hdr_dir = Path(baseline["run_dir"]) / "hdr"
    c_hdr_dir = Path(candidate["run_dir"]) / "hdr"
    if b_hdr_dir.is_dir() and c_hdr_dir.is_dir():
        for bp in sorted(b_hdr_dir.glob("*.pfm")):
            cp = c_hdr_dir / bp.name
            if cp.is_file():
                try:
                    pfm_comparisons[bp.stem] = compare_pfm(bp, cp)
                except Exception as exc:
                    pfm_comparisons[bp.stem] = {"error": str(exc)}

    return {
        "baseline_dir": baseline["run_dir"],
        "candidate_dir": candidate["run_dir"],
        "thresholds": {"abs_ms": abs_ms_thresh, "pct": pct_thresh},
        "scene_deltas": scene_deltas,
        "pass_regressions": pass_regressions,
        "regressions": regressions,
        "pfm_comparisons": pfm_comparisons,
    }


def _fmt(val: Optional[float], spec: str = ".2f") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "-"
    return format(val, spec)


def render_markdown(
    run: Dict[str, Any],
    checks: List[Dict[str, Any]],
    comparison: Optional[Dict[str, Any]] = None,
) -> str:
    scenes = run["scenes"]
    lines: List[str] = [
        "# VulkanMod Hybrid Benchmark Report",
        "",
        f"- **Run Directory:** `{run['run_dir']}`",
        f"- **Scenes Analyzed:** `{len(scenes)}`",
        f"- **Target VRAM Budget:** `{int(VRAM_TARGET_MIB)} MiB` (RTX 2070 Super)",
        "",
        "## Invariant & Gate Checks",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for chk in checks:
        lines.append(f"| `{chk['name']}` | **{chk['status']}** | {chk['detail']} |")

    empty_sky_warnings = [
        (name, float(s["passes_ms"]["GBUFFER"]))
        for name, s in sorted(scenes.items())
        if s.get("empty_sky_warning")
    ]
    if empty_sky_warnings:
        warn_list = ", ".join(f"`{name}` (GBUFFER={ms:.3f}ms)" for name, ms in empty_sky_warnings)
        lines.extend([
            "",
            f"> **WARNING — EMPTY-SKY CAPTURE DETECTED:** Non-sky scene(s) recorded `GBUFFER < {GBUFFER_MIN_NON_SKY_MS:.2f} ms`: {warn_list}. "
            "Chunks likely had not finished loading before warmup/capture!",
        ])

    has_hitch_metrics = any(
        s.get("frame_ms_p999") is not None
        or s.get("frame_ms_max") is not None
        or s.get("hitches_20ms") is not None
        or s.get("hitches_33ms") is not None
        for s in scenes.values()
    )
    if has_hitch_metrics:
        lines.extend([
            "",
            "## Per-Scene Frame Time, FPS, Tail/Hitches & VRAM",
            "",
            "| Scene | Frames | Avg FPS | 1% Low | 0.1% Low | Avg ms | P50 ms | P95 ms | P99 ms | P99.9 ms | Max ms | >20ms | >33ms | VRAM (MiB) | Budget% | VVL | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
    else:
        lines.extend([
            "",
            "## Per-Scene Frame Time, FPS & VRAM",
            "",
            "| Scene | Frames | Avg FPS | 1% Low | Avg ms | P50 ms | P95 ms | P99 ms | VRAM (MiB) | Budget% | VVL | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
    for name in sorted(scenes.keys()):
        s = scenes[name]
        vram = s.get("vram_peak_mib") or s.get("vram_used_mib")
        vram_str = str(vram) if vram is not None else "-"
        pct_str = f"{100.0 * vram / VRAM_TARGET_MIB:.1f}%" if vram else "-"
        status = "OK"
        if s.get("device_lost"):
            status = "DEVICE_LOST"
        elif s.get("timed_out") or s.get("main_menu_hang"):
            status = "TIMEOUT/HANG"
        elif int(s.get("vvl_errors", 0)) > 0:
            status = "VVL_ERR"
        elif s.get("empty_sky_warning"):
            status = "WARN_EMPTY_SKY"
        elif s.get("fps_avg") is None:
            status = "NO_DATA"
        if has_hitch_metrics:
            h20 = str(s["hitches_20ms"]) if s.get("hitches_20ms") is not None else "-"
            h33 = str(s["hitches_33ms"]) if s.get("hitches_33ms") is not None else "-"
            lines.append(
                f"| `{name}` | {s.get('frames', 0)} | {_fmt(s.get('fps_avg'), '.1f')} | "
                f"{_fmt(s.get('fps_1pct'), '.1f')} | {_fmt(s.get('fps_01pct'), '.1f')} | "
                f"{_fmt(s.get('frame_ms_avg'))} | {_fmt(s.get('frame_ms_p50'))} | "
                f"{_fmt(s.get('frame_ms_p95'))} | {_fmt(s.get('frame_ms_p99'))} | "
                f"{_fmt(s.get('frame_ms_p999'))} | {_fmt(s.get('frame_ms_max'))} | "
                f"{h20} | {h33} | {vram_str} | {pct_str} | "
                f"{s.get('vvl_errors', 0)} | {status} |"
            )
        else:
            lines.append(
                f"| `{name}` | {s.get('frames', 0)} | {_fmt(s.get('fps_avg'), '.1f')} | "
                f"{_fmt(s.get('fps_1pct'), '.1f')} | {_fmt(s.get('frame_ms_avg'))} | "
                f"{_fmt(s.get('frame_ms_p50'))} | {_fmt(s.get('frame_ms_p95'))} | "
                f"{_fmt(s.get('frame_ms_p99'))} | {vram_str} | {pct_str} | "
                f"{s.get('vvl_errors', 0)} | {status} |"
            )

    # Aggregate cross-scene summary
    valid_fps = [float(s["fps_avg"]) for s in scenes.values() if s.get("fps_avg") is not None]
    valid_ms = [float(s["frame_ms_avg"]) for s in scenes.values() if s.get("frame_ms_avg") is not None]
    if valid_fps and valid_ms:
        lines.extend([
            "",
            f"**Cross-Scene Summary:** Mean FPS = `{statistics.mean(valid_fps):.1f}` "
            f"(min `{min(valid_fps):.1f}`, max `{max(valid_fps):.1f}`), "
            f"Mean Frame Time = `{statistics.mean(valid_ms):.2f} ms` "
            f"(median `{statistics.median(valid_ms):.2f} ms`, worst `{max(valid_ms):.2f} ms`).",
        ])

    # Full 24-pass GPU breakdown (only columns present in >=1 scene)
    active_passes = [p for p in ALL_PASSES if any(p in s.get("passes_ms", {}) for s in scenes.values())]
    if active_passes:
        lines.extend(["", "## GPU Pass Breakdown (ms)", ""])
        lines.append("| Scene | " + " | ".join(active_passes) + " |")
        lines.append("|---|" + "|".join("---:" for _ in active_passes) + "|")
        for name in sorted(scenes.keys()):
            pm = scenes[name].get("passes_ms", {})
            vals = [_fmt(pm.get(p)) for p in active_passes]
            lines.append(f"| `{name}` | " + " | ".join(vals) + " |")

    # Per-waypoint tour breakdowns (when any scene is a multi-waypoint tour)
    for name in sorted(scenes.keys()):
        s = scenes[name]
        wps = s.get("waypoints")
        if not isinstance(wps, list) or not wps:
            continue
        lines.extend(["", f"## Tour Breakdown: `{name}`", ""])
        gc = s.get("gc")
        if isinstance(gc, dict):
            lines.append(
                f"- **GC (`{gc.get('mode', 'default')}`):** "
                f"count=`{gc.get('total_count', 0)}`, total=`{gc.get('total_time_ms', 0)} ms`, "
                f"max_pause=`{gc.get('max_pause_ms', 0)} ms`, frames_with_gc=`{gc.get('frames_with_gc', 0)}`, "
                f"heap_peak=`{gc.get('heap_peak_mib', 0)} MiB`"
            )
            lines.append("")
        lines.extend([
            "| Waypoint | Mode | Frames | Avg FPS | 1% Low | Wall Avg | Wall P99 | Wall Max | GPU Avg | GPU P99 | >14.3ms | >20ms | >33ms | GC |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for wp in wps:
            if not isinstance(wp, dict):
                continue
            lines.append(
                f"| `{wp.get('id', '?')}` | {wp.get('mode', '-')} | {wp.get('frames', 0)} | "
                f"{_fmt(wp.get('fps_avg'), '.1f')} | {_fmt(wp.get('fps_1pct'), '.1f')} | "
                f"{_fmt(wp.get('frame_ms_avg'))} | {_fmt(wp.get('frame_ms_p99'))} | "
                f"{_fmt(wp.get('frame_ms_max'))} | {_fmt(wp.get('gpu_ms_avg'))} | "
                f"{_fmt(wp.get('gpu_ms_p99'))} | {wp.get('hitches_14_3ms', '-')} | "
                f"{wp.get('hitches_20ms', '-')} | {wp.get('hitches_33ms', '-')} | "
                f"{wp.get('gc_count', 0)}/{wp.get('gc_time_ms', 0)}ms |"
            )
        spikes = s.get("top_spikes")
        if isinstance(spikes, list) and spikes:
            lines.extend([
                "",
                f"### Top-{len(spikes)} Worst Spikes (`{name}`)",
                "",
                "| # | Waypoint | Frame | Wall ms | GPU ms | RT_AS | TLAS | GC ms | Uploads | Tick/Cull | Cause |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ])
            for sp in spikes:
                if not isinstance(sp, dict):
                    continue
                lines.append(
                    f"| {sp.get('rank', '-')} | `{sp.get('waypoint', '?')}` | {sp.get('frame', 0)} | "
                    f"{_fmt(sp.get('wall_ms'))} | {_fmt(sp.get('gpu_ms'))} | "
                    f"{_fmt(sp.get('rt_as_ms'))} | {_fmt(sp.get('tlas_ms'))} | "
                    f"{sp.get('gc_ms', 0)} | {_fmt(sp.get('uploads_ms'))} | "
                    f"{_fmt(sp.get('tick_cull_ms'))} | **{sp.get('cause', 'OTHER')}** |"
                )

    if comparison is not None:
        lines.extend([
            "",
            "## Baseline vs Candidate Comparison",
            "",
            f"- **Baseline:** `{comparison['baseline_dir']}`",
            f"- **Candidate:** `{comparison['candidate_dir']}`",
            f"- **Regression Threshold:** `> +{comparison['thresholds']['abs_ms']:.2f} ms` or `> +{comparison['thresholds']['pct']:.1f}%`",
            "",
            "| Scene | Base ms | Cand ms | Delta ms | Delta % | Base FPS | Cand FPS | VRAM Delta | Flag |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in comparison["scene_deltas"]:
            d_ms_str = f"{row['delta_ms']:+.2f}" if row["delta_ms"] is not None else "-"
            d_pct_str = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "-"
            dv_str = f"{row['delta_vram_mib']:+d}" if row["delta_vram_mib"] is not None else "-"
            flag = "REGRESSION" if row["regressed"] else (
                "FASTER" if (row["delta_ms"] is not None and row["delta_ms"] < -0.25) else "OK"
            )
            lines.append(
                f"| `{row['scene']}` | {_fmt(row['base_ms'])} | {_fmt(row['cand_ms'])} | "
                f"{d_ms_str} | {d_pct_str} | {_fmt(row['base_fps'], '.1f')} | "
                f"{_fmt(row['cand_fps'], '.1f')} | {dv_str} | **{flag}** |"
            )

        if comparison["pass_regressions"]:
            lines.extend([
                "",
                "### Per-Pass Regressions",
                "",
                "| Scene | Pass | Base ms | Cand ms | Delta ms | Delta % |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for pr in comparison["pass_regressions"]:
                lines.append(
                    f"| `{pr['scene']}` | `{pr['pass']}` | {pr['base_ms']:.2f} | "
                    f"{pr['cand_ms']:.2f} | {pr['delta_ms']:+.2f} | {pr['delta_pct']:+.1f}% |"
                )

        if comparison["pfm_comparisons"]:
            lines.extend([
                "",
                "### Linear HDR PFM Diff (Candidate vs Baseline)",
                "",
                "| Scene | rMSE | SMAPE % | log-PSNR (dB) | NaN | Inf |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for sc, pm in sorted(comparison["pfm_comparisons"].items()):
                if "error" in pm:
                    lines.append(f"| `{sc}` | ERR | - | - | - | {pm['error']} |")
                else:
                    lines.append(
                        f"| `{sc}` | {pm['rMSE']:.6f} | {pm['SMAPE_pct']:.3f}% | "
                        f"{pm['log_PSNR_db']:.2f} | {pm['cand_nan_samples']} | {pm['cand_inf_samples']} |"
                    )

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze VulkanMod Hybrid benchmark runs, compare baselines, and compute HDR PFM metrics."
    )
    parser.add_argument("run_dir", nargs="?", type=Path, help="Benchmark result directory")
    parser.add_argument("--compare", type=Path, help="Baseline benchmark directory to compare against")
    parser.add_argument("--abs-thresh", type=float, default=0.25, help="Regression absolute threshold in ms (default: 0.25)")
    parser.add_argument("--pct-thresh", type=float, default=5.0, help="Regression percent threshold (default: 5.0)")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit non-zero if performance regression detected")
    parser.add_argument("--compare-pfm", nargs=2, metavar=("REF_PFM", "CAND_PFM"), type=Path, help="Compare two linear HDR PFM files")
    parser.add_argument("--white-furnace", type=Path, metavar="PFM", help="Run White Furnace energy conservation check on PFM")
    parser.add_argument("--expected", type=float, default=1.0, help="Expected White Furnace radiance (default: 1.0)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="White Furnace relative error tolerance (default: 0.05)")
    parser.add_argument("--temporal-flicker", nargs="+", type=Path, metavar="FRAME", help="Compute temporal flicker index across PFM/PNG frames")
    args = parser.parse_args(argv)

    if args.compare_pfm:
        res = compare_pfm(args.compare_pfm[0], args.compare_pfm[1])
        print(json.dumps(res, indent=2))
        return 0 if (res["cand_nan_samples"] == 0 and res["cand_inf_samples"] == 0) else 1

    if args.white_furnace:
        res = evaluate_white_furnace(args.white_furnace, expected=args.expected, tolerance=args.tolerance)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1

    if args.temporal_flicker:
        res = compute_temporal_flicker(args.temporal_flicker)
        print(json.dumps(res, indent=2))
        return 0

    if args.run_dir is None:
        parser.print_help()
        return 2
    if not args.run_dir.is_dir():
        print(f"ERROR: run directory not found: {args.run_dir}", file=sys.stderr)
        return 2

    run = load_run_dir(args.run_dir)
    checks = evaluate_invariants(run)
    comparison = None
    if args.compare is not None:
        if not args.compare.is_dir():
            print(f"ERROR: baseline directory not found: {args.compare}", file=sys.stderr)
            return 2
        baseline = load_run_dir(args.compare)
        comparison = compare_runs(baseline, run, abs_ms_thresh=args.abs_thresh, pct_thresh=args.pct_thresh)

    report = {
        "run": run,
        "checks": checks,
        "comparison": comparison,
    }
    report_json_path = args.run_dir / "report.json"
    summary_md_path = args.run_dir / "summary.md"
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown(run, checks, comparison)
    summary_md_path.write_text(md_text, encoding="utf-8")
    print(md_text)

    for name, s in sorted(run["scenes"].items()):
        if s.get("empty_sky_warning"):
            gbuf_ms = float(s["passes_ms"]["GBUFFER"])
            print(
                f"WARNING: [EMPTY_SKY_CAPTURE] Non-sky scene '{name}' has GBUFFER={gbuf_ms:.4f} ms "
                f"(< {GBUFFER_MIN_NON_SKY_MS:.2f} ms) — chunks likely did not load before capture!",
                file=sys.stderr,
            )

    failed_checks = [c for c in checks if c["status"] == "FAIL"]
    has_regressions = bool(comparison and comparison["regressions"])
    if failed_checks or (args.fail_on_regression and has_regressions):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
