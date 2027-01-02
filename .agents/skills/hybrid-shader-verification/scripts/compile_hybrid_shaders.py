#!/usr/bin/env python3
"""Offline Vulkan 1.2 / SPIR-V 1.5 compiler & OpSRem/OpSMod auditor for VulkanMod hybrid shaders.

Uses LWJGL's bundled libshaderc.so via ctypes (pure Python 3 stdlib, no external tools required).
Mirrors ShaderContractTest.java: compiles all hybrid shaders across all macro variants and
scans cloud/atmosphere/froxel/stbn SPIR-V binaries for signed remainder/modulo opcodes (OpSRem/OpSMod).
"""

from __future__ import annotations

import argparse
import ctypes
import fnmatch
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import zipfile

# Shaderc C API constants (from org.lwjgl.util.shaderc.Shaderc / LWJGL 3.3.3)
SHADERC_TARGET_ENV_VULKAN = 0
SHADERC_ENV_VERSION_VULKAN_1_2 = 4202496  # (1 << 22) | (2 << 12)
SHADERC_SPIRV_VERSION_1_5 = 66816         # 0x00010500

SHADERC_GLSL_VERTEX_SHADER = 0
SHADERC_GLSL_FRAGMENT_SHADER = 1
SHADERC_GLSL_COMPUTE_SHADER = 2

SHADERC_COMPILATION_STATUS_SUCCESS = 0
SHADERC_OPTIMIZATION_LEVEL_ZERO = 0
SHADERC_OPTIMIZATION_LEVEL_PERFORMANCE = 2

SHADERC_INCLUDE_TYPE_RELATIVE = 0
SHADERC_INCLUDE_TYPE_STANDARD = 1

# SPIR-V binary constants & signed remainder/modulo opcodes
SPIRV_MAGIC = 0x07230203
OP_SREM = 138  # OpSRem (GLSL signed `%` - NVIDIA UB on negative operands without VK_KHR_maintenance8)
OP_SMOD = 139  # OpSMod

# Shaders audited for signed modulo/remainder (sky/cloud/froxel/stbn seams)
OPSREM_AUDIT_GLOBS = ("cloud_*.comp", "atmo_*.comp", "froxel_*.comp", "stbn_*.comp")

# Pre-existing benign OpSMod (139) allowlist: filename -> (max_expected_count, reason).
# OpSRem (138) is NEVER allowlisted; any OpSMod outside this map or above max_expected_count fails.
KNOWN_BENIGN_OPSMOD: dict[str, tuple[int, str]] = {
    "cloud_temporal_resolve.comp": (
        1,
        "line 311 `(tPx % checkerDim)`: non-negative gl_GlobalInvocationID.xy % clamp(pc.z, 1, 4)",
    ),
}

JAR_SO_MEMBER = "linux/x64/org/lwjgl/shaderc/libshaderc.so"


class ShadercIncludeResult(ctypes.Structure):
    _fields_ = [
        ("source_name", ctypes.c_char_p),
        ("source_name_length", ctypes.c_size_t),
        ("content", ctypes.c_char_p),
        ("content_length", ctypes.c_size_t),
        ("user_data", ctypes.c_void_p),
    ]


INCLUDE_RESOLVE_FN = ctypes.CFUNCTYPE(
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_size_t,
)

INCLUDE_RELEASE_FN = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
)


def find_repo_root() -> Path:
    """Locate VulkanMod repo root from CWD or script path."""
    candidates = [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
    for cand in candidates:
        if (cand / "src/main/resources/assets/vulkanmod/shaders/hybrid").is_dir():
            return cand
    raise FileNotFoundError(
        "Could not locate VulkanMod repo root (missing src/main/resources/assets/vulkanmod/shaders/hybrid)."
    )


def extract_so_from_jar(jar_path: Path) -> Path:
    """Extract libshaderc.so from an LWJGL natives JAR into a reusable temp cache."""
    stat = jar_path.stat()
    cache_key = hashlib.sha256(
        f"{jar_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / f"vulkanmod-shaderc-{cache_key}"
    cached_so = cache_dir / "libshaderc.so"
    if cached_so.is_file() and cached_so.stat().st_size > 0:
        return cached_so

    cache_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(jar_path, "r") as zf:
        if JAR_SO_MEMBER not in zf.namelist():
            raise FileNotFoundError(f"{jar_path} does not contain {JAR_SO_MEMBER}")
        data = zf.read(JAR_SO_MEMBER)

    tmp_so = cache_dir / f".libshaderc.so.{os.getpid()}.tmp"
    tmp_so.write_bytes(data)
    os.chmod(tmp_so, 0o755)
    os.replace(tmp_so, cached_so)
    return cached_so


def discover_shaderc_lib(repo_root: Path, cli_arg: str | None) -> Path:
    """Discover libshaderc.so: --shaderc / SHADERC_LIB -> build/processIncludeJars -> ~/.gradle/caches."""
    explicit = cli_arg or os.environ.get("SHADERC_LIB")
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            if p.suffix == ".jar":
                return extract_so_from_jar(p)
            return p
        raise FileNotFoundError(f"Explicit shaderc path not found: {p}")

    # 1. Local Gradle processed include JARs
    include_jars_dir = repo_root / "build/processIncludeJars"
    if include_jars_dir.is_dir():
        jars = sorted(include_jars_dir.glob("lwjgl-shaderc-*-natives-linux.jar"), reverse=True)
        for jar in jars:
            return extract_so_from_jar(jar)

    # 2. Fallback: ~/.gradle/caches
    gradle_caches = Path.home() / ".gradle/caches"
    if gradle_caches.is_dir():
        matches = sorted(
            gradle_caches.rglob("lwjgl-shaderc-*-natives-linux.jar"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for jar in matches:
            return extract_so_from_jar(jar)

    raise FileNotFoundError(
        "Could not locate libshaderc.so. Checked --shaderc, SHADERC_LIB, "
        f"{include_jars_dir}/lwjgl-shaderc-*-natives-linux.jar, and ~/.gradle/caches."
    )


def load_shaderc(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.shaderc_compiler_initialize.argtypes = []
    lib.shaderc_compiler_initialize.restype = ctypes.c_void_p

    lib.shaderc_compiler_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_compiler_release.restype = None

    lib.shaderc_compile_options_initialize.argtypes = []
    lib.shaderc_compile_options_initialize.restype = ctypes.c_void_p

    lib.shaderc_compile_options_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_compile_options_release.restype = None

    lib.shaderc_compile_options_set_target_env.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.shaderc_compile_options_set_target_env.restype = None

    lib.shaderc_compile_options_set_target_spirv.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.shaderc_compile_options_set_target_spirv.restype = None

    lib.shaderc_compile_options_set_optimization_level.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.shaderc_compile_options_set_optimization_level.restype = None

    lib.shaderc_compile_options_set_auto_bind_uniforms.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.shaderc_compile_options_set_auto_bind_uniforms.restype = None

    lib.shaderc_compile_options_set_auto_map_locations.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.shaderc_compile_options_set_auto_map_locations.restype = None

    lib.shaderc_compile_options_add_macro_definition.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.shaderc_compile_options_add_macro_definition.restype = None

    lib.shaderc_compile_options_set_include_callbacks.argtypes = [
        ctypes.c_void_p,
        INCLUDE_RESOLVE_FN,
        INCLUDE_RELEASE_FN,
        ctypes.c_void_p,
    ]
    lib.shaderc_compile_options_set_include_callbacks.restype = None

    lib.shaderc_compile_into_spv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.shaderc_compile_into_spv.restype = ctypes.c_void_p

    lib.shaderc_result_release.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_release.restype = None

    lib.shaderc_result_get_compilation_status.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_compilation_status.restype = ctypes.c_int

    lib.shaderc_result_get_num_warnings.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_num_warnings.restype = ctypes.c_size_t

    lib.shaderc_result_get_num_errors.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_num_errors.restype = ctypes.c_size_t

    lib.shaderc_result_get_error_message.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_error_message.restype = ctypes.c_char_p

    lib.shaderc_result_get_length.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_length.restype = ctypes.c_size_t

    lib.shaderc_result_get_bytes.argtypes = [ctypes.c_void_p]
    lib.shaderc_result_get_bytes.restype = ctypes.c_void_p

    return lib


class IncludeHandler:
    """Keeps ctypes buffers alive between shaderc resolve and release callbacks."""

    def __init__(self, include_root: Path, shader_root: Path) -> None:
        self.include_root = include_root
        self.shader_root = shader_root
        self._live: dict[int, tuple[ShadercIncludeResult, bytes, bytes]] = {}
        self.resolve_cb = INCLUDE_RESOLVE_FN(self._resolve)
        self.release_cb = INCLUDE_RELEASE_FN(self._release)

    def _resolve(
        self,
        _user_data: int,
        requested_source: bytes,
        include_type: int,
        requesting_source: bytes,
        _include_depth: int,
    ):
        req = requested_source.decode("utf-8")
        requester = requesting_source.decode("utf-8") if requesting_source else ""

        candidate_paths: list[Path] = []
        if include_type == SHADERC_INCLUDE_TYPE_RELATIVE and requester:
            req_path = Path(requester)
            if req_path.is_file():
                candidate_paths.append(req_path.parent / req)
            else:
                candidate_paths.append(self.include_root / Path(requester).parent / req)
                candidate_paths.append(self.shader_root / req)
        candidate_paths.append(self.include_root / req)
        candidate_paths.append(self.shader_root / req)

        resolved: Path | None = None
        for cand in candidate_paths:
            if cand.is_file():
                resolved = cand
                break

        res = ShadercIncludeResult()
        if resolved is None:
            name_bytes = b""
            content_bytes = f"Include file not found: {req}".encode("utf-8")
        else:
            name_bytes = str(resolved).encode("utf-8")
            content_bytes = resolved.read_bytes()

        res.source_name = name_bytes
        res.source_name_length = len(name_bytes)
        res.content = content_bytes
        res.content_length = len(content_bytes)
        res.user_data = None

        addr = ctypes.addressof(res)
        self._live[addr] = (res, name_bytes, content_bytes)
        return addr

    def _release(self, _user_data: int, include_result: int) -> None:
        if include_result:
            self._live.pop(include_result, None)


def shader_kind_for_path(path: Path) -> int:
    if path.suffix == ".comp":
        return SHADERC_GLSL_COMPUTE_SHADER
    if path.suffix == ".vsh":
        return SHADERC_GLSL_VERTEX_SHADER
    if path.suffix == ".fsh":
        return SHADERC_GLSL_FRAGMENT_SHADER
    raise ValueError(f"Unsupported shader extension: {path}")


def variants_for_shader(src: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return exact macro variants matching ShaderContractTest.java."""
    if "SVGF_STREAM" in src and "ATROUS_STEP" in src:
        return [
            ("SVGF_STREAM=0,ATROUS_STEP=1", [("SVGF_STREAM", "0"), ("ATROUS_STEP", "1")]),
            ("SVGF_STREAM=0,ATROUS_STEP=2", [("SVGF_STREAM", "0"), ("ATROUS_STEP", "2")]),
            ("SVGF_STREAM=0,ATROUS_STEP=4", [("SVGF_STREAM", "0"), ("ATROUS_STEP", "4")]),
            ("SVGF_STREAM=1,ATROUS_STEP=1", [("SVGF_STREAM", "1"), ("ATROUS_STEP", "1")]),
            ("SVGF_STREAM=1,ATROUS_STEP=2", [("SVGF_STREAM", "1"), ("ATROUS_STEP", "2")]),
            ("SVGF_STREAM=1,ATROUS_STEP=4", [("SVGF_STREAM", "1"), ("ATROUS_STEP", "4")]),
        ]
    if "SVGF_STREAM" in src:
        return [
            ("SVGF_STREAM=0", [("SVGF_STREAM", "0")]),
            ("SVGF_STREAM=1", [("SVGF_STREAM", "1")]),
        ]
    if "HYBRID_COMPOSITE_WET" in src:
        return [
            ("HYBRID_COMPOSITE_WET=0", [("HYBRID_COMPOSITE_WET", "0")]),
            ("HYBRID_COMPOSITE_WET=1", [("HYBRID_COMPOSITE_WET", "1")]),
            ("HYBRID_COMPOSITE_WET=2", [("HYBRID_COMPOSITE_WET", "2")]),
        ]
    if "HYBRID_USE_RT" in src:
        variants: list[tuple[str, list[tuple[str, str]]]] = [
            ("HYBRID_USE_RT=0", [("HYBRID_USE_RT", "0")]),
            (
                "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=0",
                [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "0")],
            ),
        ]
        if "HYBRID_RT_POSITION_FETCH" in src:
            variants.append(
                (
                    "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1",
                    [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "1")],
                )
            )
        if "HYBRID_SHARC_INT64_ATOMICS" in src:
            variants.append(
                (
                    "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_SHARC_INT64_ATOMICS=1",
                    [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "1"), ("HYBRID_SHARC_INT64_ATOMICS", "1")],
                )
            )
        if "HYBRID_RT_FULL_SUN" in src:
            variants.append(
                (
                    "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_RT_FULL_SUN=1",
                    [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "1"), ("HYBRID_RT_FULL_SUN", "1")],
                )
            )
        if "HYBRID_TRANSLUCENT_NO_WATER" in src:
            variants.append(
                (
                    "HYBRID_USE_RT=0,HYBRID_TRANSLUCENT_NO_WATER=1",
                    [("HYBRID_USE_RT", "0"), ("HYBRID_TRANSLUCENT_NO_WATER", "1")],
                )
            )
            variants.append(
                (
                    "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=0,HYBRID_TRANSLUCENT_NO_WATER=1",
                    [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "0"), ("HYBRID_TRANSLUCENT_NO_WATER", "1")],
                )
            )
            if "HYBRID_RT_POSITION_FETCH" in src:
                variants.append(
                    (
                        "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_TRANSLUCENT_NO_WATER=1",
                        [("HYBRID_USE_RT", "1"), ("HYBRID_RT_POSITION_FETCH", "1"), ("HYBRID_TRANSLUCENT_NO_WATER", "1")],
                    )
                )
            if "HYBRID_SHARC_INT64_ATOMICS" in src:
                variants.append(
                    (
                        "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_SHARC_INT64_ATOMICS=1,HYBRID_TRANSLUCENT_NO_WATER=1",
                        [
                            ("HYBRID_USE_RT", "1"),
                            ("HYBRID_RT_POSITION_FETCH", "1"),
                            ("HYBRID_SHARC_INT64_ATOMICS", "1"),
                            ("HYBRID_TRANSLUCENT_NO_WATER", "1"),
                        ],
                    )
                )
        if "HYBRID_TRANSLUCENT_GLASS_ONLY" in src:
            variants.append(
                (
                    "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=0,HYBRID_TRANSLUCENT_NO_WATER=1,HYBRID_TRANSLUCENT_GLASS_ONLY=1",
                    [
                        ("HYBRID_USE_RT", "1"),
                        ("HYBRID_RT_POSITION_FETCH", "0"),
                        ("HYBRID_TRANSLUCENT_NO_WATER", "1"),
                        ("HYBRID_TRANSLUCENT_GLASS_ONLY", "1"),
                    ],
                )
            )
            if "HYBRID_RT_POSITION_FETCH" in src:
                variants.append(
                    (
                        "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_TRANSLUCENT_NO_WATER=1,HYBRID_TRANSLUCENT_GLASS_ONLY=1",
                        [
                            ("HYBRID_USE_RT", "1"),
                            ("HYBRID_RT_POSITION_FETCH", "1"),
                            ("HYBRID_TRANSLUCENT_NO_WATER", "1"),
                            ("HYBRID_TRANSLUCENT_GLASS_ONLY", "1"),
                        ],
                    )
                )
            if "HYBRID_SHARC_INT64_ATOMICS" in src:
                variants.append(
                    (
                        "HYBRID_USE_RT=1,HYBRID_RT_POSITION_FETCH=1,HYBRID_SHARC_INT64_ATOMICS=1,HYBRID_TRANSLUCENT_NO_WATER=1,HYBRID_TRANSLUCENT_GLASS_ONLY=1",
                        [
                            ("HYBRID_USE_RT", "1"),
                            ("HYBRID_RT_POSITION_FETCH", "1"),
                            ("HYBRID_SHARC_INT64_ATOMICS", "1"),
                            ("HYBRID_TRANSLUCENT_NO_WATER", "1"),
                            ("HYBRID_TRANSLUCENT_GLASS_ONLY", "1"),
                        ],
                    )
                )
        return variants
    if "HYBRID_SHARC_INT64_ATOMICS" in src:
        return [
            ("default", []),
            ("HYBRID_SHARC_INT64_ATOMICS=1", [("HYBRID_SHARC_INT64_ATOMICS", "1")]),
        ]
    return [("default", [])]


def scan_spirv_opcodes(spv_bytes: bytes) -> dict[int, int]:
    """Scan SPIR-V binary instructions and count OpSRem (138) and OpSMod (139)."""
    if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
        raise ValueError(f"Invalid SPIR-V bytecode length: {len(spv_bytes)}")

    word_count_total = len(spv_bytes) // 4
    words = struct.unpack(f"<{word_count_total}I", spv_bytes)
    if words[0] != SPIRV_MAGIC:
        raise ValueError(f"Invalid SPIR-V magic: 0x{words[0]:08x}")

    counts = {OP_SREM: 0, OP_SMOD: 0}
    idx = 5  # Skip 5-word SPIR-V header
    while idx < word_count_total:
        inst = words[idx]
        wc = inst >> 16
        op = inst & 0xFFFF
        if wc == 0:
            raise ValueError(f"Malformed SPIR-V instruction with word count 0 at word {idx}")
        if op in counts:
            counts[op] += 1
        idx += wc
    return counts


def is_opsrem_audited(filename: str) -> bool:
    return any(fnmatch.fnmatch(filename, pat) for pat in OPSREM_AUDIT_GLOBS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile all VulkanMod hybrid shaders to Vulkan 1.2 / SPIR-V 1.5 and scan for OpSRem/OpSMod."
    )
    parser.add_argument(
        "--shaderc",
        help="Path to libshaderc.so or lwjgl-shaderc-*-natives-linux.jar (overrides SHADERC_LIB and auto-discovery).",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Enable shaderc performance optimization (default: off, matching ShaderContractTest reflection compile).",
    )
    parser.add_argument(
        "--strict-opsrem",
        action="store_true",
        help="Fail on ANY OpSRem (138) or OpSMod (139) in audited shaders, including known benign allowlisted cases.",
    )
    parser.add_argument(
        "--scan-all",
        action="store_true",
        help="Report OpSRem (138) / OpSMod (139) counts across all compiled shaders (informational outside audited globs).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every compiled shader variant.",
    )
    parser.add_argument(
        "filters",
        nargs="*",
        help="Optional shader filename globs or exact names (default: all 62 hybrid shaders).",
    )
    args = parser.parse_args()

    repo_root = find_repo_root()
    shader_dir = repo_root / "src/main/resources/assets/vulkanmod/shaders/hybrid"
    include_dir = repo_root / "src/main/resources/assets/vulkanmod/shaders/include"

    lib_path = discover_shaderc_lib(repo_root, args.shaderc)
    lib = load_shaderc(lib_path)

    shader_files = sorted(
        p for p in shader_dir.iterdir() if p.is_file() and p.suffix in {".comp", ".vsh", ".fsh"}
    )
    if args.filters:
        shader_files = [
            p
            for p in shader_files
            if any(fnmatch.fnmatch(p.name, f) or p.name == f for f in args.filters)
        ]
        if not shader_files:
            print(f"ERROR: No hybrid shaders matched filters: {args.filters}", file=sys.stderr)
            return 2

    compiler = lib.shaderc_compiler_initialize()
    if not compiler:
        print("ERROR: shaderc_compiler_initialize() returned NULL", file=sys.stderr)
        return 1

    includer = IncludeHandler(include_dir, shader_dir)
    total_shaders = len(shader_files)
    total_variants = 0
    total_errors = 0
    total_warnings = 0
    opcode_failures: list[str] = []
    opcode_notes: list[str] = []

    try:
        for shader_path in shader_files:
            src_text = shader_path.read_text(encoding="utf-8")
            src_bytes = src_text.encode("utf-8")
            kind = shader_kind_for_path(shader_path)
            variants = variants_for_shader(src_text)

            for label, defines in variants:
                total_variants += 1
                opts = lib.shaderc_compile_options_initialize()
                if not opts:
                    print(f"ERROR: shaderc_compile_options_initialize() failed for {shader_path.name}", file=sys.stderr)
                    return 1
                try:
                    lib.shaderc_compile_options_set_target_env(
                        opts, SHADERC_TARGET_ENV_VULKAN, SHADERC_ENV_VERSION_VULKAN_1_2
                    )
                    lib.shaderc_compile_options_set_target_spirv(opts, SHADERC_SPIRV_VERSION_1_5)
                    lib.shaderc_compile_options_set_optimization_level(
                        opts,
                        SHADERC_OPTIMIZATION_LEVEL_PERFORMANCE
                        if args.optimize
                        else SHADERC_OPTIMIZATION_LEVEL_ZERO,
                    )
                    lib.shaderc_compile_options_set_auto_bind_uniforms(opts, True)
                    lib.shaderc_compile_options_set_auto_map_locations(opts, True)
                    lib.shaderc_compile_options_set_include_callbacks(
                        opts, includer.resolve_cb, includer.release_cb, None
                    )
                    for k, v in defines:
                        kb = k.encode("utf-8")
                        vb = v.encode("utf-8")
                        lib.shaderc_compile_options_add_macro_definition(opts, kb, len(kb), vb, len(vb))

                    result = lib.shaderc_compile_into_spv(
                        compiler,
                        src_bytes,
                        len(src_bytes),
                        kind,
                        shader_path.name.encode("utf-8"),
                        b"main",
                        opts,
                    )
                    if not result:
                        total_errors += 1
                        print(f"ERROR: {shader_path.name} [{label}]: null shaderc result", file=sys.stderr)
                        continue
                    try:
                        status = lib.shaderc_result_get_compilation_status(result)
                        num_warns = int(lib.shaderc_result_get_num_warnings(result))
                        num_errs = int(lib.shaderc_result_get_num_errors(result))
                        msg_raw = lib.shaderc_result_get_error_message(result)
                        msg = msg_raw.decode("utf-8", errors="replace").strip() if msg_raw else ""

                        total_warnings += num_warns
                        if status != SHADERC_COMPILATION_STATUS_SUCCESS:
                            total_errors += max(num_errs, 1)
                            print(f"FAIL {shader_path.name} [{label}]:\n{msg}", file=sys.stderr)
                            continue
                        if num_warns > 0 and msg:
                            print(f"WARN {shader_path.name} [{label}]:\n{msg}", file=sys.stderr)

                        spv_len = int(lib.shaderc_result_get_length(result))
                        spv_ptr = lib.shaderc_result_get_bytes(result)
                        if spv_len <= 0 or not spv_ptr:
                            total_errors += 1
                            print(f"FAIL {shader_path.name} [{label}]: empty SPIR-V output", file=sys.stderr)
                            continue

                        spv_bytes = ctypes.string_at(spv_ptr, spv_len)
                        audited = is_opsrem_audited(shader_path.name)
                        if audited or args.scan_all:
                            counts = scan_spirv_opcodes(spv_bytes)
                            srem = counts[OP_SREM]
                            smod = counts[OP_SMOD]
                            if srem > 0 or smod > 0:
                                desc = f"{shader_path.name} [{label}]: OpSRem(138)={srem}, OpSMod(139)={smod}"
                                if audited:
                                    benign = KNOWN_BENIGN_OPSMOD.get(shader_path.name)
                                    if (
                                        benign is not None
                                        and not args.strict_opsrem
                                        and srem == 0
                                        and smod <= benign[0]
                                    ):
                                        if args.verbose or args.scan_all:
                                            opcode_notes.append(f"ALLOWLISTED {desc} ({benign[1]})")
                                    else:
                                        opcode_failures.append(desc)
                                else:
                                    opcode_notes.append(f"INFO {desc}")

                        if args.verbose:
                            print(f"OK   {shader_path.name} [{label}] ({spv_len} B)")
                    finally:
                        lib.shaderc_result_release(result)
                finally:
                    lib.shaderc_compile_options_release(opts)
    finally:
        lib.shaderc_compiler_release(compiler)

    for note in opcode_notes:
        print(note)
    for fail in opcode_failures:
        print(f"OPCODE ERROR: {fail}", file=sys.stderr)

    print(
        f"Compiled {total_shaders} shaders / {total_variants} variants: "
        f"{total_errors} errors, {total_warnings} warnings"
    )
    if total_errors > 0 or opcode_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
