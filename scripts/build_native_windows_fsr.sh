#!/usr/bin/env bash
# Cross-compile the pure-FOSS FSR 3 upscaler DLL for Windows x64 from Linux
# using MinGW-w64. DLSS is explicitly disabled (NVIDIA NGX requires MSVC).
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/build_native_windows_fsr.sh [options]

Cross-compiles native/upscaler/build-win64/vulkanmod_upscaler.dll (pure-FOSS FSR 3.1.4)
from Linux using MinGW-w64 and verifies PE imports/exports.

Options:
  --clean             Remove build-win64 before configuring
  --ffx-dir <path>    Path to FidelityFX-SDK root (default: $RADIANTE_EXTERN/FidelityFX-SDK)
  --volk-dir <path>   Path to volk directory containing volk.c/volk.h (optional)
  -h, --help          Show this help message
EOF
}

CLEAN=0
FFX_DIR_ARG=""
VOLK_DIR_ARG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --clean)
            CLEAN=1
            shift
            ;;
        --ffx-dir)
            [[ $# -ge 2 ]] || { echo "error: --ffx-dir requires a path" >&2; exit 1; }
            FFX_DIR_ARG="$2"
            shift 2
            ;;
        --volk-dir)
            [[ $# -ge 2 ]] || { echo "error: --volk-dir requires a path" >&2; exit 1; }
            VOLK_DIR_ARG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/native/upscaler/build-win64"
DEPS_DIR="$ROOT/native/upscaler/build-win64-deps"
RADIANTE_EXTERN="${RADIANTE_EXTERN:-$ROOT/../Radiante/native/extern}"
FFX_SRC="${FFX_DIR_ARG:-$RADIANTE_EXTERN/FidelityFX-SDK}"
VOLK_SRC="${VOLK_DIR_ARG:-$RADIANTE_EXTERN/volk}"
HOST_SC="$FFX_SRC/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC"
JAVA_INCLUDE="${WIN_JAVA_INCLUDE:-/usr/lib/jvm/java-21-openjdk/include}"
JAVA_HOME_DIR="$(dirname "$JAVA_INCLUDE")"

for tool in \
    x86_64-w64-mingw32-gcc x86_64-w64-mingw32-g++ \
    x86_64-w64-mingw32-windres x86_64-w64-mingw32-ar \
    cmake ninja python3; do
    command -v "$tool" >/dev/null || {
        echo "error: missing required tool: $tool" >&2
        exit 1
    }
done
[[ -d "$FFX_SRC/sdk" ]] || { echo "error: FidelityFX-SDK not found at $FFX_SRC" >&2; exit 1; }
[[ -x "$HOST_SC" ]] || { echo "error: host FidelityFX_SC not found at $HOST_SC" >&2; exit 1; }
[[ -f "$JAVA_INCLUDE/jni.h" ]] || { echo "error: jni.h not found in $JAVA_INCLUDE (set WIN_JAVA_INCLUDE)" >&2; exit 1; }

if [[ "$CLEAN" -eq 1 ]]; then
    echo "[clean] Removing $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

rm -rf "$DEPS_DIR"
mkdir -p "$DEPS_DIR/jni-win32" "$DEPS_DIR/lib"

# Windows x64 JNI machine-dependent header. Using the Linux JDK jni_md.h here
# would make jlong 32-bit under LLP64 and break the Java ABI.
cat > "$DEPS_DIR/jni-win32/jni_md.h" <<'EOF'
#ifndef _JAVASOFT_JNI_MD_H_
#define _JAVASOFT_JNI_MD_H_

#define JNIEXPORT __declspec(dllexport)
#define JNIIMPORT __declspec(dllimport)
#define JNICALL __stdcall

typedef long jint;
typedef __int64 jlong;
typedef signed char jbyte;

#endif
EOF

# Writable shadow copy of the read-only FidelityFX SDK with minimal MinGW
# cross-compile compatibility patches (never modify Radiante itself).
cp -a --reflink=auto "$FFX_SRC" "$DEPS_DIR/FidelityFX-SDK"
python3 - "$DEPS_DIR/FidelityFX-SDK" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

toolchain = root / "sdk/toolchain.cmake"
text = toolchain.read_text()
old = "\tif (WIN32)\n\t\tset(CMAKE_SYSTEM_NAME WINDOWS)\n\t\tset(CMAKE_SYSTEM_VERSION 10.0)"
new = "\tif (WIN32 AND NOT CMAKE_CROSSCOMPILING)\n\t\tset(CMAKE_SYSTEM_NAME WINDOWS)\n\t\tset(CMAKE_SYSTEM_VERSION 10.0)"
if new not in text and "CMAKE_GENERATOR MATCHES" not in text:
    if old not in text:
        raise SystemExit("error: unexpected FidelityFX SDK toolchain.cmake layout")
    toolchain.write_text(text.replace(old, new, 1))

provider = root / "ffx-api/src/ffx_provider_fsr3upscale.cpp"
text = provider.read_text()
if "0xF5A5'CA1Eui64" in text:
    provider.write_text(text.replace("0xF5A5'CA1Eui64", "0xF5A5CA1EULL", 1))
PY

# FidelityFX SDK hardcodes tools/binary_store/FidelityFX_SC.exe on WIN32.
# Replace it in the shadow copy with a host wrapper around the existing Linux
# shader compiler (SPIR-V output is target-independent).
cat > "$DEPS_DIR/FidelityFX-SDK/sdk/tools/binary_store/FidelityFX_SC.exe" <<EOF
#!/bin/sh
exec python3 "$ROOT/native/upscaler/cmake/ffx_sc_wrapper.py" "$HOST_SC" "\$@"
EOF
chmod +x "$DEPS_DIR/FidelityFX-SDK/sdk/tools/binary_store/FidelityFX_SC.exe"

# The Vulkan loader is not actually referenced (FFX uses volk), but the SDK
# target links Vulkan::Vulkan; the Linux libvulkan.so is unusable for MinGW.
x86_64-w64-mingw32-ar rcs "$DEPS_DIR/lib/libvulkan_stub.a"

VOLK_CMAKE_ARGS=()
if [[ -f "$VOLK_SRC/volk.c" ]]; then
    VOLK_CMAKE_ARGS+=(-DVULKANMOD_VOLK_DIR="$VOLK_SRC" -DVULKANMOD_FETCH_DEPS=OFF)
else
    VOLK_CMAKE_ARGS+=(-DVULKANMOD_FETCH_DEPS=ON)
fi

cmake -S "$ROOT/native/upscaler" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_SYSTEM_NAME=Windows \
    -DCMAKE_SYSTEM_PROCESSOR=x86_64 \
    -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc \
    -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ \
    -DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres \
    -DCMAKE_BUILD_TYPE=Release \
    -DVULKANMOD_BUILD_DLSS_PLUGIN=OFF \
    -DVULKANMOD_FFX_DIR="$DEPS_DIR/FidelityFX-SDK" \
    "${VOLK_CMAKE_ARGS[@]}" \
    -DVulkan_INCLUDE_DIR="$ROOT/native/upscaler/third_party/vulkan-headers/include" \
    -DVulkan_LIBRARY="$DEPS_DIR/lib/libvulkan_stub.a" \
    -DJAVA_INCLUDE_PATH="$JAVA_INCLUDE" \
    -DJAVA_INCLUDE_PATH2="$DEPS_DIR/jni-win32" \
    -DJAVA_JVM_LIBRARY="$JAVA_HOME_DIR/lib/server/libjvm.so" \
    -DJAVA_AWT_LIBRARY="$JAVA_HOME_DIR/lib/libjawt.so"

cmake --build "$BUILD_DIR" --target vulkanmod_upscaler --parallel "$(nproc)"

OUT_DLL="$BUILD_DIR/vulkanmod_upscaler.dll"
[[ -f "$OUT_DLL" ]] || { echo "error: expected output DLL missing at $OUT_DLL" >&2; exit 1; }

# Verify PE exports (exactly the 8 JNI functions, zero leaked ffx* exports) and imports.
if command -v x86_64-w64-mingw32-objdump >/dev/null 2>&1; then
    OBJDUMP_OUT="$(x86_64-w64-mingw32-objdump -p "$OUT_DLL")"
    python3 - "$OUT_DLL" "$OBJDUMP_OUT" <<'PY'
import re
import sys

dll_path, text = sys.argv[1], sys.argv[2]

expected_exports = sorted([
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredInstanceExtensions",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredDeviceExtensions",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nCreateContext",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveMode",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveInfo",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDispatch",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nResizeContext",
    "Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDestroyContext",
])

imports = sorted(set(re.findall(r"^\s*DLL Name:\s+(\S+)", text, re.MULTILINE)))
exports = []
in_export_table = False
for line in text.splitlines():
    if "[Ordinal/Name Pointer] Table" in line:
        in_export_table = True
        continue
    if in_export_table:
        m = re.match(r"^\s*\[\s*\d+\]\s+(?:\+base\[\s*\d+\]\s+[0-9A-Fa-f]+\s+)?(\S+)", line)
        if m:
            exports.append(m.group(1))
        elif line.strip() == "" and exports:
            break

exports.sort()
print(f"[verify] PE imports ({len(imports)}): {', '.join(imports)}")
print(f"[verify] PE exports ({len(exports)}): {', '.join(exports)}")

forbidden_re = re.compile(r"^(vcruntime140|msvcp140|concrt140|libwinpthread|libstdc\+\+|libgcc_s)", re.I)
bad_imports = [d for d in imports if forbidden_re.match(d)]
if bad_imports:
    raise SystemExit(f"error: forbidden DLL imports in {dll_path}: {bad_imports}")

if exports != expected_exports:
    missing = sorted(set(expected_exports) - set(exports))
    unexpected = sorted(set(exports) - set(expected_exports))
    raise SystemExit(
        f"error: PE export mismatch in {dll_path} (missing={missing}, unexpected={unexpected})"
    )
PY
else
    echo "[warn] x86_64-w64-mingw32-objdump not found; skipping objdump export verification." >&2
fi

echo "Built: $OUT_DLL"
