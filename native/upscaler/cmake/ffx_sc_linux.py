#!/usr/bin/env python3
"""
Pure-Python Linux FidelityFX Shader Compiler (FidelityFX_SC) compatible driver
for GLSL -> Vulkan SPIR-V shader permutation header generation.

Uses system glslangValidator and built-in SPIR-V reflection (zero external
Python dependencies) so Linux builds with -DVULKANMOD_FETCH_DEPS=ON do not
require a prebuilt Windows-only FidelityFX_SC binary.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# SPIR-V binary reflection (matches SPIRV-Reflect + FFX GLSLCompiler mapping)
# ---------------------------------------------------------------------------

SPV_MAGIC = 0x07230203

OP_NAME = 5
OP_ENTRY_POINT = 15
OP_TYPE_IMAGE = 25
OP_TYPE_SAMPLER = 26
OP_TYPE_SAMPLED_IMAGE = 27
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_CONSTANT = 43
OP_VARIABLE = 59
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_TYPE_ACCELERATION_STRUCTURE_KHR = 5341

DEC_BLOCK = 2
DEC_BUFFER_BLOCK = 3
DEC_NON_WRITABLE = 24
DEC_BINDING = 33
DEC_DESCRIPTOR_SET = 34

SC_UNIFORM_CONSTANT = 0
SC_UNIFORM = 2
SC_STORAGE_BUFFER = 12


@dataclass(frozen=True)
class ResourceInfo:
    name: str
    binding: int
    count: int
    space: int


@dataclass
class ReflectionData:
    constant_buffers: List[ResourceInfo] = field(default_factory=list)
    srv_textures: List[ResourceInfo] = field(default_factory=list)
    uav_textures: List[ResourceInfo] = field(default_factory=list)
    srv_buffers: List[ResourceInfo] = field(default_factory=list)
    uav_buffers: List[ResourceInfo] = field(default_factory=list)
    samplers: List[ResourceInfo] = field(default_factory=list)
    rt_accel_structs: List[ResourceInfo] = field(default_factory=list)


def _decode_spv_string(words: Tuple[int, ...]) -> str:
    raw = struct.pack(f"<{len(words)}I", *words)
    nul = raw.find(b"\x00")
    if nul != -1:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="replace")


def reflect_spirv(spv_bytes: bytes) -> ReflectionData:
    if len(spv_bytes) < 20 or len(spv_bytes) % 4 != 0:
        raise ValueError(f"Invalid SPIR-V blob size: {len(spv_bytes)}")

    word_count_total = len(spv_bytes) // 4
    words = struct.unpack(f"<{word_count_total}I", spv_bytes)
    if words[0] != SPV_MAGIC:
        raise ValueError(f"Invalid SPIR-V magic: 0x{words[0]:08x}")

    names: Dict[int, str] = {}
    sets: Dict[int, int] = {}
    bindings: Dict[int, int] = {}
    non_writable: Set[int] = set()
    block_structs: Set[int] = set()
    buffer_block_structs: Set[int] = set()
    member_non_writable: Dict[int, Set[int]] = {}

    constants: Dict[int, int] = {}
    type_image: Dict[int, Tuple[int, int]] = {}  # id -> (dim, sampled)
    type_sampler: Set[int] = set()
    type_sampled_image: Set[int] = set()
    type_array: Dict[int, Tuple[int, int]] = {}  # id -> (elem_type, len_const_id)
    type_runtime_array: Dict[int, int] = {}  # id -> elem_type
    type_struct: Dict[int, List[int]] = {}  # id -> member_types
    type_pointer: Dict[int, Tuple[int, int]] = {}  # id -> (storage_class, pointee)
    type_accel_struct: Set[int] = set()
    variables: List[Tuple[int, int, int]] = []  # (var_id, ptr_type_id, storage_class)

    idx = 5
    while idx < word_count_total:
        first = words[idx]
        wlen = first >> 16
        opcode = first & 0xFFFF
        if wlen == 0 or idx + wlen > word_count_total:
            raise ValueError(f"Corrupt SPIR-V instruction at word {idx}")

        if opcode == OP_NAME and wlen >= 3:
            names[words[idx + 1]] = _decode_spv_string(words[idx + 2 : idx + wlen])
        elif opcode == OP_DECORATE and wlen >= 3:
            tid, dec = words[idx + 1], words[idx + 2]
            if dec == DEC_DESCRIPTOR_SET and wlen >= 4:
                sets[tid] = words[idx + 3]
            elif dec == DEC_BINDING and wlen >= 4:
                bindings[tid] = words[idx + 3]
            elif dec == DEC_NON_WRITABLE:
                non_writable.add(tid)
            elif dec == DEC_BLOCK:
                block_structs.add(tid)
            elif dec == DEC_BUFFER_BLOCK:
                buffer_block_structs.add(tid)
        elif opcode == OP_MEMBER_DECORATE and wlen >= 4:
            sid, midx, dec = words[idx + 1], words[idx + 2], words[idx + 3]
            if dec == DEC_NON_WRITABLE:
                member_non_writable.setdefault(sid, set()).add(midx)
        elif opcode == OP_CONSTANT and wlen >= 4:
            constants[words[idx + 2]] = words[idx + 3]
        elif opcode == OP_TYPE_IMAGE and wlen >= 9:
            # res_id, sampled_type, dim, depth, arrayed, ms, sampled, format
            type_image[words[idx + 1]] = (words[idx + 3], words[idx + 7])
        elif opcode == OP_TYPE_SAMPLER and wlen >= 2:
            type_sampler.add(words[idx + 1])
        elif opcode == OP_TYPE_SAMPLED_IMAGE and wlen >= 3:
            type_sampled_image.add(words[idx + 1])
        elif opcode == OP_TYPE_ARRAY and wlen >= 4:
            type_array[words[idx + 1]] = (words[idx + 2], words[idx + 3])
        elif opcode == OP_TYPE_RUNTIME_ARRAY and wlen >= 3:
            type_runtime_array[words[idx + 1]] = words[idx + 2]
        elif opcode == OP_TYPE_STRUCT and wlen >= 2:
            type_struct[words[idx + 1]] = list(words[idx + 2 : idx + wlen])
        elif opcode == OP_TYPE_POINTER and wlen >= 4:
            type_pointer[words[idx + 1]] = (words[idx + 2], words[idx + 3])
        elif opcode == OP_TYPE_ACCELERATION_STRUCTURE_KHR and wlen >= 2:
            type_accel_struct.add(words[idx + 1])
        elif opcode == OP_VARIABLE and wlen >= 4:
            variables.append((words[idx + 2], words[idx + 1], words[idx + 3]))

        idx += wlen

    # Collect descriptor variables sorted by (set, binding) to match spvReflectEnumerateDescriptorSets
    descriptor_vars: List[Tuple[int, int, int, int, int]] = []
    for var_id, ptr_type_id, storage_class in variables:
        if var_id not in sets or var_id not in bindings:
            continue
        if storage_class not in (SC_UNIFORM_CONSTANT, SC_UNIFORM, SC_STORAGE_BUFFER):
            continue
        descriptor_vars.append((sets[var_id], bindings[var_id], var_id, ptr_type_id, storage_class))

    descriptor_vars.sort(key=lambda item: (item[0], item[1]))

    refl = ReflectionData()
    for desc_set, desc_binding, var_id, ptr_type_id, storage_class in descriptor_vars:
        if ptr_type_id not in type_pointer:
            continue
        _, base_type = type_pointer[ptr_type_id]

        count = 1
        while True:
            if base_type in type_array:
                elem_type, len_id = type_array[base_type]
                count *= constants.get(len_id, 1)
                base_type = elem_type
            elif base_type in type_runtime_array:
                count = 0
                base_type = type_runtime_array[base_type]
            else:
                break

        var_name = names.get(var_id, "")
        type_name = names.get(base_type, "")
        res_name = var_name if var_name else type_name
        info = ResourceInfo(name=res_name, binding=desc_binding, count=count, space=desc_set)

        if storage_class == SC_UNIFORM:
            if base_type in buffer_block_structs:
                members = type_struct.get(base_type, [])
                nw_members = member_non_writable.get(base_type, set())
                is_srv = (var_id in non_writable) or (
                    len(members) > 0 and len(nw_members) >= len(members)
                )
                if is_srv:
                    refl.srv_buffers.append(info)
                else:
                    refl.uav_buffers.append(info)
            else:
                refl.constant_buffers.append(info)
        elif storage_class == SC_STORAGE_BUFFER:
            members = type_struct.get(base_type, [])
            nw_members = member_non_writable.get(base_type, set())
            is_srv = (var_id in non_writable) or (
                len(members) > 0 and len(nw_members) >= len(members)
            )
            if is_srv:
                refl.srv_buffers.append(info)
            else:
                refl.uav_buffers.append(info)
        elif storage_class == SC_UNIFORM_CONSTANT:
            if base_type in type_image:
                dim, sampled = type_image[base_type]
                if dim == 5:
                    raise RuntimeError(f"Unsupported texel buffer resource: {res_name}")
                if sampled == 1:
                    refl.srv_textures.append(info)
                elif sampled == 2:
                    refl.uav_textures.append(info)
                else:
                    raise RuntimeError(f"Unsupported image sampled mode {sampled}: {res_name}")
            elif base_type in type_sampler:
                refl.samplers.append(info)
            elif base_type in type_accel_struct:
                refl.rt_accel_structs.append(info)
            else:
                raise RuntimeError(f"Unsupported UniformConstant descriptor type for {res_name}")

    return refl


# ---------------------------------------------------------------------------
# Permutation expansion, dependency collection & header emission
# ---------------------------------------------------------------------------

@dataclass
class PermutationOption:
    definition: str
    values: List[str]
    num_bits: int
    is_numeric: bool
    found_in_shader: bool = False


@dataclass
class Permutation:
    key: int = 0
    defines: List[str] = field(default_factory=list)
    identical_to: Optional[int] = None
    hash_digest: str = ""
    name: str = ""
    header_filename: str = ""
    spirv: bytes = b""
    reflection: Optional[ReflectionData] = None


def _collapse_split_defines(raw_args: List[str]) -> List[str]:
    """Collapse consecutive -DKEY=v0 -DKEY=v1 into -DKEY={v0,v1} (matches ffx_sc_wrapper.py)."""
    collapsed: List[str] = []
    i = 0
    while i < len(raw_args):
        arg = raw_args[i]
        if arg.startswith("-D") and "=" in arg and "{" not in arg:
            key = arg.split("=", 1)[0]
            vals = [arg.split("=", 1)[1]]
            j = i + 1
            while j < len(raw_args) and raw_args[j].startswith(key + "="):
                vals.append(raw_args[j].split("=", 1)[1])
                j += 1
            if len(vals) > 1:
                collapsed.append(f"{key}={{{','.join(vals)}}}")
                i = j
                continue
        collapsed.append(arg)
        i += 1
    return collapsed


def _find_include_path(inc_file: str, search_paths: List[Path], cur_dir: Optional[Path] = None) -> Optional[Path]:
    local = Path(inc_file)
    if local.is_file():
        return local.resolve()
    if cur_dir is not None:
        rel = cur_dir / local
        if rel.is_file():
            return rel.resolve()
    for sp in search_paths:
        cand = sp / local
        if cand.is_file():
            return cand.resolve()
    return None


INCLUDE_RE = re.compile(r'^\s*#include\s+[<"]([^>"]+)[>"]')


def _collect_dependencies_and_scan(
    shader_path: Path,
    search_paths: List[Path],
    options: List[PermutationOption],
) -> Set[str]:
    deps: Set[str] = set()
    visited: Set[Path] = set()
    stack: List[Path] = [shader_path.resolve()]

    while stack:
        cur = stack.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        try:
            text = cur.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for line in text.splitlines():
            m = INCLUDE_RE.match(line)
            if m:
                inc_path = _find_include_path(m.group(1), search_paths, cur.parent)
                if inc_path is not None:
                    deps.add(inc_path.as_posix())
                    if inc_path not in visited:
                        stack.append(inc_path)
            for opt in options:
                if not opt.found_in_shader and opt.definition in line:
                    opt.found_in_shader = True

    return deps


def _generate_permutations(options: List[PermutationOption]) -> List[Permutation]:
    perms: List[Permutation] = []

    def rec(idx: int, cur_bit: int, cur_key: int, cur_defs: List[str], ident_to: Optional[int]) -> None:
        if idx == len(options):
            perms.append(Permutation(key=cur_key, defines=list(cur_defs), identical_to=ident_to))
            return
        opt = options[idx]
        for i, val in enumerate(opt.values):
            next_ident = ident_to
            if not opt.found_in_shader and next_ident is None and i != 0:
                next_ident = cur_key
            next_defs = list(cur_defs)
            if not val.startswith("-"):
                if opt.is_numeric:
                    next_defs.append(f"-D{opt.definition}={val}")
                else:
                    next_defs.append(f"-D{val}")
            rec(idx + 1, cur_bit + opt.num_bits, cur_key | (i << cur_bit), next_defs, next_ident)

    rec(0, 0, 0, [], None)
    return perms


def _format_resource_arrays(perm_name: str, res_list: List[ResourceInfo], kind: str) -> str:
    if not res_list:
        return ""
    names = " ".join(f'"{r.name}",' for r in res_list)
    binds = " ".join(f"{r.binding}," for r in res_list)
    counts = " ".join(f"{r.count}," for r in res_list)
    sets = " ".join(f"{r.space}," for r in res_list)
    return (
        f"static const char* g_{perm_name}_{kind}ResourceNames[] = {{  {names} }};\n"
        f"static const uint32_t g_{perm_name}_{kind}ResourceBindings[] = {{  {binds} }};\n"
        f"static const uint32_t g_{perm_name}_{kind}ResourceCounts[] = {{  {counts} }};\n"
        f"static const uint32_t g_{perm_name}_{kind}ResourceSets[] = {{  {sets} }};\n\n"
    )


def _format_perm_info_field(perm_name: str, res_list: List[ResourceInfo], kind: str) -> str:
    if not res_list:
        return "0, 0, 0, 0, 0, "
    return (
        f"{len(res_list)}, "
        f"g_{perm_name}_{kind}ResourceNames, "
        f"g_{perm_name}_{kind}ResourceBindings, "
        f"g_{perm_name}_{kind}ResourceCounts, "
        f"g_{perm_name}_{kind}ResourceSets, "
    )


def _write_binary_header(output_dir: Path, perm: Permutation, generate_reflection: bool) -> None:
    parts: List[str] = [
        f"// {perm.name}.h.\n",
        "// Auto generated by FidelityFX-SC.\n\n",
    ]
    if generate_reflection and perm.reflection is not None:
        r = perm.reflection
        parts.append(_format_resource_arrays(perm.name, r.constant_buffers, "CBV"))
        parts.append(_format_resource_arrays(perm.name, r.srv_textures, "TextureSRV"))
        parts.append(_format_resource_arrays(perm.name, r.uav_textures, "TextureUAV"))
        parts.append(_format_resource_arrays(perm.name, r.srv_buffers, "BufferSRV"))
        parts.append(_format_resource_arrays(perm.name, r.uav_buffers, "BufferUAV"))
        parts.append(_format_resource_arrays(perm.name, r.samplers, "Sampler"))
        parts.append(_format_resource_arrays(perm.name, r.rt_accel_structs, "RTAccelerationStructure"))

    spv = perm.spirv
    parts.append(f"static const uint32_t g_{perm.name}_size = {len(spv)};\n\n")
    parts.append(f"static const unsigned char g_{perm.name}_data[] = {{\n")
    hex_bytes = [f"0x{b:02x}" for b in spv]
    lines = [",".join(hex_bytes[i : i + 16]) for i in range(0, len(hex_bytes), 16)]
    parts.append(",\n".join(lines))
    parts.append("\n};\n\n")

    (output_dir / perm.header_filename).write_text("".join(parts), encoding="utf-8")


def _write_permutations_header(
    output_dir: Path,
    shader_name: str,
    options: List[PermutationOption],
    unique_perms: List[Permutation],
    key_to_index: Dict[int, int],
    generate_reflection: bool,
) -> Path:
    parts: List[str] = []
    for p in unique_perms:
        parts.append(f'#include "{p.header_filename}"\n')
    parts.append("\n")

    for opt in options:
        if not opt.is_numeric:
            enum_upper = opt.definition.upper()
            parts.append(f"typedef enum {opt.definition} {{\n")
            for j, val in enumerate(opt.values):
                comma = "," if j < len(opt.values) - 1 else ""
                parts.append(f"    OPT_{enum_upper}_{val.upper()} = {j}{comma}\n")
            parts.append(f"}} {opt.definition};\n\n")

    union_name = f"{shader_name}_PermutationKey"
    parts.append(f"typedef union {union_name} {{\n")
    parts.append("    struct {\n")
    for opt in options:
        parts.append(f"        uint32_t {opt.definition} : {opt.num_bits};\n")
    parts.append("    };\n")
    parts.append("    uint32_t index;\n")
    parts.append(f"}} {union_name};\n\n")

    parts.append(f"typedef struct {shader_name}_PermutationInfo {{\n")
    parts.append("    const uint32_t       blobSize;\n")
    parts.append("    const unsigned char* blobData;\n\n")
    if generate_reflection:
        parts.append(
            "\n"
            "    const uint32_t  numConstantBuffers;\n"
            "    const char**    constantBufferNames;\n"
            "    const uint32_t* constantBufferBindings;\n"
            "    const uint32_t* constantBufferCounts;\n"
            "    const uint32_t* constantBufferSpaces;\n\n"
            "    const uint32_t  numSRVTextures;\n"
            "    const char**    srvTextureNames;\n"
            "    const uint32_t* srvTextureBindings;\n"
            "    const uint32_t* srvTextureCounts;\n"
            "    const uint32_t* srvTextureSpaces;\n\n"
            "    const uint32_t  numUAVTextures;\n"
            "    const char**    uavTextureNames;\n"
            "    const uint32_t* uavTextureBindings;\n"
            "    const uint32_t* uavTextureCounts;\n"
            "    const uint32_t* uavTextureSpaces;\n\n"
            "    const uint32_t  numSRVBuffers;\n"
            "    const char**    srvBufferNames;\n"
            "    const uint32_t* srvBufferBindings;\n"
            "    const uint32_t* srvBufferCounts;\n"
            "    const uint32_t* srvBufferSpaces;\n\n"
            "    const uint32_t  numUAVBuffers;\n"
            "    const char**    uavBufferNames;\n"
            "    const uint32_t* uavBufferBindings;\n"
            "    const uint32_t* uavBufferCounts;\n"
            "    const uint32_t* uavBufferSpaces;\n\n"
            "    const uint32_t  numSamplers;\n"
            "    const char**    samplerNames;\n"
            "    const uint32_t* samplerBindings;\n"
            "    const uint32_t* samplerCounts;\n"
            "    const uint32_t* samplerSpaces;\n\n"
            "    const uint32_t  numRTAccelerationStructures;\n"
            "    const char**    rtAccelerationStructureNames;\n"
            "    const uint32_t* rtAccelerationStructureBindings;\n"
            "    const uint32_t* rtAccelerationStructureCounts;\n"
            "    const uint32_t* rtAccelerationStructureSpaces;\n"
        )
    parts.append(f"}} {shader_name}_PermutationInfo;\n\n")

    used_bits = sum(opt.num_bits for opt in options)
    total_possible = 1 << used_bits
    parts.append(f"static const uint32_t g_{shader_name}_IndirectionTable[] = {{\n")
    for k in range(total_possible):
        parts.append(f"    {key_to_index.get(k, 0)},\n")
    parts.append("};\n\n")

    parts.append(f"static const {shader_name}_PermutationInfo g_{shader_name}_PermutationInfo[] = {{\n")
    for p in unique_perms:
        row = f"    {{ g_{p.name}_size, g_{p.name}_data, "
        if generate_reflection and p.reflection is not None:
            r = p.reflection
            row += _format_perm_info_field(p.name, r.constant_buffers, "CBV")
            row += _format_perm_info_field(p.name, r.srv_textures, "TextureSRV")
            row += _format_perm_info_field(p.name, r.uav_textures, "TextureUAV")
            row += _format_perm_info_field(p.name, r.srv_buffers, "BufferSRV")
            row += _format_perm_info_field(p.name, r.uav_buffers, "BufferUAV")
            row += _format_perm_info_field(p.name, r.samplers, "Sampler")
            row += _format_perm_info_field(p.name, r.rt_accel_structs, "RTAccelerationStructure")
        row += "},\n"
        parts.append(row)
    parts.append("};\n\n")

    out_path = output_dir / f"{shader_name}_permutations.h"
    out_path.write_text("".join(parts), encoding="utf-8")
    return out_path


def main(argv: List[str]) -> int:
    args = _collapse_split_defines(argv)

    glslang_exe = "glslangValidator"
    output_dir_str = ""
    shader_name = ""
    deps_mode = ""
    generate_reflection = False
    debug_compile = False
    num_threads = 0
    options: List[PermutationOption] = []
    compiler_args: List[str] = []
    include_paths: List[Path] = []
    input_file = ""

    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--glslang="):
            glslang_exe = arg.split("=", 1)[1]
        elif arg.startswith("-glslangexe="):
            glslang_exe = arg.split("=", 1)[1]
        elif arg.startswith("-output="):
            output_dir_str = arg.split("=", 1)[1]
        elif arg.startswith("-name="):
            shader_name = arg.split("=", 1)[1]
        elif arg.startswith("-deps="):
            deps_mode = arg.split("=", 1)[1]
        elif arg.startswith("-compiler="):
            comp = arg.split("=", 1)[1]
            if comp != "glslang":
                raise RuntimeError(f"Unsupported compiler '{comp}' (only glslang is supported on Linux)")
        elif arg.startswith("-num-threads="):
            num_threads = int(arg.split("=", 1)[1])
        elif arg == "-reflection":
            generate_reflection = True
        elif arg == "-debugcompile":
            debug_compile = True
        elif arg in ("-embed-arguments", "-print-arguments", "-disable-logs"):
            pass
        elif arg.startswith("-D") and "{" in arg and "}" in arg:
            body = arg[2:]
            eq = body.find("=")
            if eq == -1:
                raise RuntimeError(f"Malformed permutation option: {arg}")
            defn = body[:eq]
            val_part = body[eq + 1 :]
            lbrace = val_part.find("{")
            rbrace = val_part.rfind("}")
            raw_vals = [v.strip() for v in val_part[lbrace + 1 : rbrace].split(",") if v.strip() != ""]
            is_num = all(v.isdigit() for v in raw_vals)
            num_bits = max(1, (len(raw_vals) - 1).bit_length())
            options.append(PermutationOption(definition=defn, values=raw_vals, num_bits=num_bits, is_numeric=is_num))
        elif arg == "-I" and i + 1 < len(args):
            inc = args[i + 1]
            include_paths.append(Path(inc))
            compiler_args.append(f"-I{inc}")
            i += 1
        elif arg.startswith("-I"):
            inc = arg[2:].strip()
            include_paths.append(Path(inc))
            compiler_args.append(f"-I{inc}")
        elif not arg.startswith("-") and i == len(args) - 1:
            input_file = arg
        elif arg in ("-e", "--target-env", "-S", "--client", "-V") and i + 1 < len(args) and not args[i + 1].startswith("-"):
            compiler_args.extend([arg, args[i + 1]])
            i += 1
        else:
            compiler_args.append(arg)
        i += 1

    if not input_file:
        raise RuntimeError("Missing input shader file")
    shader_path = Path(input_file).resolve()
    if not shader_path.is_file():
        raise RuntimeError(f"Input shader file not found: {shader_path}")

    if not shader_name:
        shader_name = shader_path.stem
    output_dir = Path(output_dir_str).resolve() if output_dir_str else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    deps = _collect_dependencies_and_scan(shader_path, include_paths, options)

    # Match ffx_sc.cpp: stable-partition options appearing in shader/includes first.
    options = [o for o in options if o.found_in_shader] + [o for o in options if not o.found_in_shader]
    perms = _generate_permutations(options)

    real_perms = [p for p in perms if p.identical_to is None]
    alias_perms = [p for p in perms if p.identical_to is not None]

    base_cmd = [glslang_exe]
    if debug_compile:
        base_cmd.extend(["-g", "-gVS", "-Od"])
    base_cmd.extend(compiler_args)

    workers = num_threads if num_threads > 0 else max(1, min(len(real_perms), os.cpu_count() or 1))

    with tempfile.TemporaryDirectory(prefix=f"{shader_name}_spv_") as tmp_dir:
        tmp_root = Path(tmp_dir)

        def compile_one(perm: Permutation) -> Permutation:
            spv_out = tmp_root / f"{perm.key}.spv"
            cmd = base_cmd + perm.defines + ["-o", str(spv_out), str(shader_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                msg = (proc.stdout + "\n" + proc.stderr).strip()
                raise RuntimeError(f"glslangValidator failed for {shader_path.name}[{perm.key}]:\n{msg}")
            spv_bytes = spv_out.read_bytes()
            perm.spirv = spv_bytes
            perm.hash_digest = hashlib.md5(spv_bytes).hexdigest()
            perm.name = f"{shader_name}_{perm.hash_digest}"
            perm.header_filename = f"{perm.name}.h"
            if generate_reflection:
                perm.reflection = reflect_spirv(spv_bytes)
            return perm

        if workers == 1:
            compiled = [compile_one(p) for p in real_perms]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                compiled = list(pool.map(compile_one, real_perms))

    # Deduplicate by MD5 hash in deterministic key order
    hash_to_index: Dict[str, int] = {}
    key_to_index: Dict[int, int] = {}
    unique_perms: List[Permutation] = []

    for perm in compiled:
        idx = hash_to_index.get(perm.hash_digest)
        if idx is None:
            idx = len(unique_perms)
            hash_to_index[perm.hash_digest] = idx
            unique_perms.append(perm)
            _write_binary_header(output_dir, perm, generate_reflection)
            perm.spirv = b""  # free memory after writing
        key_to_index[perm.key] = idx

    for perm in alias_perms:
        assert perm.identical_to is not None
        key_to_index[perm.key] = key_to_index[perm.identical_to]

    perm_header_path = _write_permutations_header(
        output_dir, shader_name, options, unique_perms, key_to_index, generate_reflection
    )

    if deps_mode == "gcc":
        dep_list = " ".join(sorted(deps))
        dep_content = f"{perm_header_path.as_posix()}: {dep_list}" if dep_list else f"{perm_header_path.as_posix()}:"
        (output_dir / f"{shader_name}_permutations.h.d").write_text(dep_content, encoding="utf-8")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:
        print(f"ffx_sc_linux.py failed: {exc}", file=sys.stderr)
        sys.exit(1)
