cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()
project(vulkanmod_upscaler LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(VULKANMOD_BUILD_DLSS_PLUGIN "Build optional proprietary DLSS plugin (.so / .dll)" OFF)
option(VULKANMOD_FETCH_DEPS "Fetch volk & FidelityFX-SDK via FetchContent when local dirs are absent" OFF)

if(VULKANMOD_BUILD_DLSS_PLUGIN AND WIN32 AND NOT MSVC)
    message(FATAL_ERROR
        "VULKANMOD_BUILD_DLSS_PLUGIN=ON on Windows requires MSVC (Visual Studio 2022): "
        "NVIDIA NGX static libraries (nvsdk_ngx_s.lib / nvsdk_ngx_d.lib) require the MSVC C++ ABI and CRT "
        "and cannot be linked with MinGW. Use scripts/build_windows.ps1 -BuildDlssPlugin on Windows, "
        "or pass -DVULKANMOD_BUILD_DLSS_PLUGIN=OFF.")
endif()

set(VULKANMOD_FFX_DIR "" CACHE PATH "Path to FidelityFX-SDK root directory")
set(VULKANMOD_VOLK_DIR "" CACHE PATH "Path to volk directory containing volk.c/volk.h")
set(VULKANMOD_DLSS_DIR "" CACHE PATH "Path to optional NVIDIA DLSS SDK directory")
set(RADIANTE_EXTERN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../Radiante/native/extern"
    CACHE PATH "Optional fallback path to external SDKs (read-only)")

if(EXISTS "${RADIANTE_EXTERN_DIR}")
    get_filename_component(RADIANTE_EXTERN_DIR "${RADIANTE_EXTERN_DIR}" REALPATH)
endif()

if(NOT Vulkan_INCLUDE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include")
    set(Vulkan_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-headers/include"
        CACHE PATH "Path to Vulkan-Headers include directory" FORCE)
endif()
if(NOT Vulkan_LIBRARY AND EXISTS "/usr/lib/libvulkan.so")
    set(Vulkan_LIBRARY "/usr/lib/libvulkan.so" CACHE FILEPATH "Path to libvulkan.so" FORCE)
endif()

find_package(Vulkan REQUIRED)
find_package(JNI REQUIRED)
find_package(Threads REQUIRED)

function(_vkmod_write_if_changed file_path new_content)
    set(_needs_write TRUE)
    if(EXISTS "${file_path}")
        file(READ "${file_path}" _existing_content)
        if(_existing_content STREQUAL "${new_content}")
            set(_needs_write FALSE)
        endif()
    endif()
    if(_needs_write)
        get_filename_component(_parent_dir "${file_path}" DIRECTORY)
        file(MAKE_DIRECTORY "${_parent_dir}")
        file(WRITE "${file_path}" "${new_content}")
    endif()
endfunction()

# Idempotent configure-time patch for FetchContent-populated FidelityFX-SDK v1.1.4.
# Operates strictly inside ${sdk_dir} under the build tree (NEVER touches Radiante/ or user FFX dirs).
function(_vkmod_patch_fetched_ffx_sdk sdk_dir)
    # (a) Ensure sdk/src/backends/vk/ffx_vk.cpp includes <volk.h> before any Vulkan headers
    #     so FFX uses volk function pointers instead of conflicting with vulkan-1.lib / libvulkan.so.
    set(_ffx_vk_cpp "${sdk_dir}/sdk/src/backends/vk/ffx_vk.cpp")
    if(EXISTS "${_ffx_vk_cpp}")
        file(READ "${_ffx_vk_cpp}" _txt)
        string(FIND "${_txt}" "<volk.h>" _has_volk)
        if(_has_volk EQUAL -1)
            string(FIND "${_txt}" "#include" _first_inc)
            if(NOT _first_inc EQUAL -1)
                string(SUBSTRING "${_txt}" 0 ${_first_inc} _head)
                string(SUBSTRING "${_txt}" ${_first_inc} -1 _tail)
                set(_txt "${_head}#include <volk.h>\n${_tail}")
            else()
                set(_txt "#include <volk.h>\n${_txt}")
            endif()
            _vkmod_write_if_changed("${_ffx_vk_cpp}" "${_txt}")
        endif()
    endif()

    # (b) Ensure *PERMUTATION_OUTPUTS marker files exist for Ninja without bumping mtimes on reconfigure.
    set(_vk_cmake "${sdk_dir}/sdk/src/backends/vk/CMakeLists.txt")
    if(EXISTS "${_vk_cmake}")
        file(READ "${_vk_cmake}" _txt)
        string(FIND "${_txt}" "FSR3UPSCALER_PERMUTATION_OUTPUTS" _has_touch_block)
        if(_has_touch_block EQUAL -1)
            set(_marker_block
                "foreach(marker\n"
                "        FSR2_PERMUTATION_OUTPUTS\n"
                "        FSR3UPSCALER_PERMUTATION_OUTPUTS\n"
                "        FRAMEINTERPOLATION_PERMUTATION_OUTPUTS\n"
                "        OPTICALFLOW_PERMUTATION_OUTPUTS\n"
                "        CLASSIFIER_PERMUTATION_OUTPUTS\n"
                "        CAS_PERMUTATION_OUTPUTS\n"
                "        DENOISER_PERMUTATION_OUTPUTS\n"
                "        LPM_PERMUTATION_OUTPUTS\n"
                "        BRIXELIZER_PERMUTATION_OUTPUTS\n"
                "        BRIXELIZER_GI_PERMUTATION_OUTPUTS\n"
                "        SPD_PERMUTATION_OUTPUTS\n"
                "        SSSR_PERMUTATION_OUTPUTS)\n"
                "    if(NOT EXISTS \"\${CMAKE_CURRENT_BINARY_DIR}/\${marker}\")\n"
                "        file(TOUCH \"\${CMAKE_CURRENT_BINARY_DIR}/\${marker}\")\n"
                "    endif()\n"
                "endforeach()\n\n"
            )
            string(CONCAT _marker_str ${_marker_block})
            set(_anchor "include(\"\${FFX_GPU_PATH}/CMakeCompileShaders.txt\")")
            string(FIND "${_txt}" "${_anchor}" _anchor_pos)
            if(NOT _anchor_pos EQUAL -1)
                string(REPLACE "${_anchor}" "${_marker_str}${_anchor}" _txt "${_txt}")
                _vkmod_write_if_changed("${_vk_cmake}" "${_txt}")
            endif()
        endif()
    endif()

    # (c) Guard sdk/toolchain.cmake Visual Studio generator overrides so Ninja / cross-builds
    #     and incremental reconfigures do not fail, while preserving VS 2022 -A x64 behavior.
    set(_toolchain_cmake "${sdk_dir}/sdk/toolchain.cmake")
    if(EXISTS "${_toolchain_cmake}")
        file(READ "${_toolchain_cmake}" _txt)
        string(FIND "${_txt}" "CMAKE_GENERATOR MATCHES" _has_gen_guard)
        if(_has_gen_guard EQUAL -1)
            string(REGEX REPLACE
                "([ \t]*)if[ ]*\\(WIN32\\)(\r?\n[ \t]*set\\(CMAKE_SYSTEM_NAME WINDOWS\\))"
                "\\1if (WIN32 AND MSVC AND CMAKE_GENERATOR MATCHES \"^Visual Studio\")\\2"
                _txt "${_txt}")
            _vkmod_write_if_changed("${_toolchain_cmake}" "${_txt}")
        endif()
    endif()

    # (d) Allow empty CMAKE_GENERATOR_PLATFORM (Ninja / Makefiles) and Linux FFX_SC target in sdk/CMakeLists.txt.
    set(_sdk_cmake "${sdk_dir}/sdk/CMakeLists.txt")
    if(EXISTS "${_sdk_cmake}")
        file(READ "${_sdk_cmake}" _txt)
        set(_orig "${_txt}")
        string(FIND "${_txt}" "NOT DEFINED CMAKE_GENERATOR_PLATFORM" _has_empty_plat)
        if(_has_empty_plat EQUAL -1)
            string(REGEX REPLACE
                "([ \t]*)else\\(\\)(\r?\n[ \t]*message\\(FATAL_ERROR \"Unsupported target platform)"
                "\\1elseif((NOT DEFINED CMAKE_GENERATOR_PLATFORM) OR (CMAKE_GENERATOR_PLATFORM STREQUAL \"\"))\n\\1\tif (CMAKE_SIZEOF_VOID_P EQUAL 8)\n\\1\t\tset(FFX_PLATFORM_NAME x64)\n\\1\telse()\n\\1\t\tset(FFX_PLATFORM_NAME x86)\n\\1\tendif()\n\\1else()\\2"
                _txt "${_txt}")
        endif()
        string(FIND "${_txt}" "TARGET FidelityFX_SC" _has_sc_target)
        if(_has_sc_target EQUAL -1)
            set(_sc_old "set(FFX_SC_EXECUTABLE \${CMAKE_CURRENT_SOURCE_DIR}/tools/binary_store/FidelityFX_SC.exe)")
            set(_sc_new
                "if (UNIX AND NOT WIN32)\n"
                "    if(NOT TARGET FidelityFX_SC)\n"
                "        add_subdirectory(tools/ffx_shader_compiler)\n"
                "    endif()\n"
                "    set(FFX_SC_EXECUTABLE \$<TARGET_FILE:FidelityFX_SC>)\n"
                "else()\n"
                "    set(FFX_SC_EXECUTABLE \${CMAKE_CURRENT_SOURCE_DIR}/tools/binary_store/FidelityFX_SC.exe)\n"
                "endif()"
            )
            string(CONCAT _sc_new_str ${_sc_new})
            string(REPLACE "${_sc_old}" "${_sc_new_str}" _txt "${_txt}")
        endif()
        if(NOT _txt STREQUAL "${_orig}")
            _vkmod_write_if_changed("${_sdk_cmake}" "${_txt}")
        endif()
    endif()

    # (e) Replace MSVC-only ui64 literal suffix so GCC/Clang/MinGW compile ffx_provider_fsr3upscale.cpp cleanly.
    set(_provider_cpp "${sdk_dir}/ffx-api/src/ffx_provider_fsr3upscale.cpp")
    if(EXISTS "${_provider_cpp}")
        file(READ "${_provider_cpp}" _txt)
        string(FIND "${_txt}" "0xF5A5'CA1Eui64" _has_ui64)
        if(NOT _has_ui64 EQUAL -1)
            string(REPLACE "0xF5A5'CA1Eui64" "0xF5A5CA1EULL" _txt "${_txt}")
            _vkmod_write_if_changed("${_provider_cpp}" "${_txt}")
        endif()
    endif()

    # (f) Non-MSVC Linux portability shims for upstream FidelityFX-SDK v1.1.4 headers/sources.
    set(_ffx_util_h "${sdk_dir}/sdk/include/FidelityFX/host/ffx_util.h")
    if(EXISTS "${_ffx_util_h}")
        file(READ "${_ffx_util_h}" _txt)
        string(FIND "${_txt}" "ffx_wcscpy_s_impl" _has_compat)
        if(_has_compat EQUAL -1)
            set(_compat_shim
                "\n#if !defined(_MSC_VER)\n"
                "#include <wchar.h>\n"
                "#include <string.h>\n"
                "#include <stdio.h>\n"
                "#ifndef _countof\n"
                "#define _countof(arr) (sizeof(arr) / sizeof((arr)[0]))\n"
                "#endif\n"
                "#ifndef wcscpy_s\n"
                "static inline void ffx_wcscpy_s_impl(wchar_t* dest, size_t destSize, const wchar_t* src)\n"
                "{\n"
                "    if (!dest || destSize == 0) { return; }\n"
                "    if (!src) { dest[0] = L'\\0'; return; }\n"
                "    wcsncpy(dest, src, destSize - 1);\n"
                "    dest[destSize - 1] = L'\\0';\n"
                "}\n"
                "#define wcscpy_s(dest, src) ffx_wcscpy_s_impl((dest), _countof(dest), (src))\n"
                "#endif\n"
                "#ifndef swprintf_s\n"
                "#define swprintf_s swprintf\n"
                "#endif\n"
                "#ifndef sprintf_s\n"
                "#define sprintf_s(dest, size, ...) snprintf((dest), (size), __VA_ARGS__)\n"
                "#endif\n"
                "#endif\n"
            )
            string(CONCAT _compat_str ${_compat_shim})
            set(_anchor "#include <FidelityFX/host/ffx_types.h>")
            string(FIND "${_txt}" "${_anchor}" _pos)
            if(NOT _pos EQUAL -1)
                string(REPLACE "${_anchor}" "${_anchor}${_compat_str}" _txt "${_txt}")
                _vkmod_write_if_changed("${_ffx_util_h}" "${_txt}")
            endif()
        endif()
    endif()

    set(_ffx_assert_h "${sdk_dir}/sdk/include/FidelityFX/host/ffx_assert.h")
    if(EXISTS "${_ffx_assert_h}")
        file(READ "${_ffx_assert_h}" _txt)
        string(FIND "${_txt}" "#define FFX_DEBUG_BREAK __debugbreak();" _has_dbgbrk)
        string(FIND "${_txt}" "#ifdef _WIN32" _has_win32_guard)
        if(NOT _has_dbgbrk EQUAL -1 AND _has_win32_guard EQUAL -1)
            string(REPLACE
                "#define FFX_DEBUG_BREAK __debugbreak();"
                "#ifdef _WIN32\n#define FFX_DEBUG_BREAK __debugbreak();\n#else\n#define FFX_DEBUG_BREAK { }\n#endif"
                _txt "${_txt}")
            _vkmod_write_if_changed("${_ffx_assert_h}" "${_txt}")
        endif()
    endif()

    set(_ffx_message_cpp "${sdk_dir}/sdk/src/shared/ffx_message.cpp")
    if(EXISTS "${_ffx_message_cpp}")
        file(READ "${_ffx_message_cpp}" _txt)
        string(FIND "${_txt}" "#ifdef _WIN32" _has_win32)
        if(_has_win32 EQUAL -1)
            set(_msg_patched
                "#include <FidelityFX/host/ffx_message.h>\n"
                "#include <FidelityFX/host/ffx_util.h>\n"
                "#ifdef _WIN32\n"
                "#ifndef WIN32_LEAN_AND_MEAN\n"
                "#define WIN32_LEAN_AND_MEAN\n"
                "#endif\n"
                "#include <windows.h>\n"
                "#else\n"
                "#include <stdio.h>\n"
                "#include <wchar.h>\n"
                "#endif\n"
                "static ffxMessageCallback s_messageCallback;\n"
                "static uint32_t s_debugLevel;\n"
                "void ffxSetPrintMessageCallback(ffxMessageCallback callback, uint32_t debugLevel) {\n"
                "    s_messageCallback = callback;\n"
                "    s_debugLevel = debugLevel;\n"
                "}\n"
                "void ffxPrintMessage(uint32_t type, const wchar_t* message) {\n"
                "    if (s_messageCallback) { s_messageCallback(type, message); return; }\n"
                "#ifdef _WIN32\n"
                "    wchar_t buffer[512];\n"
                "    if (type == FFX_MESSAGE_TYPE_ERROR) { swprintf_s(buffer, 512, L\"FSR_API_DEBUG_ERROR: %ls\\n\", message); }\n"
                "    else if (type == FFX_MESSAGE_TYPE_WARNING) { swprintf_s(buffer, 512, L\"FSR_API_DEBUG_WARNING: %ls\\n\", message); }\n"
                "    else { swprintf_s(buffer, 512, L\"FSR_API_DEBUG_INFO: %ls\\n\", message); }\n"
                "    OutputDebugStringW(buffer);\n"
                "#else\n"
                "    if (message) { fwprintf(stderr, L\"[FFX] %ls\\n\", message); fflush(stderr); }\n"
                "#endif\n"
                "}\n"
            )
            string(CONCAT _msg_str ${_msg_patched})
            _vkmod_write_if_changed("${_ffx_message_cpp}" "${_msg_str}")
        endif()
    endif()

    set(_backends_cpp "${sdk_dir}/ffx-api/src/backends.cpp")
    if(EXISTS "${_backends_cpp}")
        file(READ "${_backends_cpp}" _txt)
        set(_orig "${_txt}")
        string(FIND "${_txt}" "<volk.h>" _has_volk)
        if(_has_volk EQUAL -1)
            string(FIND "${_txt}" "#include" _first_inc)
            if(NOT _first_inc EQUAL -1)
                string(SUBSTRING "${_txt}" 0 ${_first_inc} _head)
                string(SUBSTRING "${_txt}" ${_first_inc} -1 _tail)
                set(_txt "${_head}#include <volk.h>\n${_tail}")
            endif()
        endif()
        string(FIND "${_txt}" "#include <windows.h>" _has_winh)
        string(FIND "${_txt}" "#ifdef _WIN32" _has_w32)
        if(NOT _has_winh EQUAL -1 AND _has_w32 EQUAL -1)
            string(REPLACE "#include <windows.h>" "#ifdef _WIN32\n#include <windows.h>\n#endif" _txt "${_txt}")
        endif()
        if(NOT _txt STREQUAL "${_orig}")
            _vkmod_write_if_changed("${_backends_cpp}" "${_txt}")
        endif()
    endif()
endfunction()

# Resolve VOLK_DIR
if(VULKANMOD_VOLK_DIR AND EXISTS "${VULKANMOD_VOLK_DIR}/volk.c")
    get_filename_component(VOLK_DIR "${VULKANMOD_VOLK_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/volk/volk.c")
    set(VOLK_DIR "${RADIANTE_EXTERN_DIR}/volk")
elseif(VULKANMOD_FETCH_DEPS)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
        vkmod_volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG vulkan-sdk-1.3.296.0
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(vkmod_volk)
    if(NOT vkmod_volk_POPULATED)
        FetchContent_Populate(vkmod_volk)
    endif()
    set(VOLK_DIR "${vkmod_volk_SOURCE_DIR}")
else()
    message(FATAL_ERROR
        "volk not found. Set -DVULKANMOD_VOLK_DIR=<path> or enable -DVULKANMOD_FETCH_DEPS=ON.")
endif()

# Resolve FFX_ROOT
set(_ffx_fetched FALSE)
if(VULKANMOD_FFX_DIR AND EXISTS "${VULKANMOD_FFX_DIR}/sdk/CMakeLists.txt")
    get_filename_component(FFX_ROOT "${VULKANMOD_FFX_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/FidelityFX-SDK/sdk/CMakeLists.txt")
    set(FFX_ROOT "${RADIANTE_EXTERN_DIR}/FidelityFX-SDK")
elseif(VULKANMOD_FETCH_DEPS)
    include(FetchContent)
    if(POLICY CMP0169)
        cmake_policy(SET CMP0169 OLD)
    endif()
    FetchContent_Declare(
        vkmod_ffx_sdk
        GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git
        GIT_TAG v1.1.4
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(vkmod_ffx_sdk)
    if(NOT vkmod_ffx_sdk_POPULATED)
        FetchContent_Populate(vkmod_ffx_sdk)
    endif()
    set(FFX_ROOT "${vkmod_ffx_sdk_SOURCE_DIR}")
    set(_ffx_fetched TRUE)
else()
    message(FATAL_ERROR
        "FidelityFX-SDK not found. Set -DVULKANMOD_FFX_DIR=<path> or enable -DVULKANMOD_FETCH_DEPS=ON.")
endif()

if(_ffx_fetched)
    _vkmod_patch_fetched_ffx_sdk("${FFX_ROOT}")
endif()

# Resolve optional DLSS_DIR
if(VULKANMOD_DLSS_DIR AND EXISTS "${VULKANMOD_DLSS_DIR}")
    get_filename_component(DLSS_DIR "${VULKANMOD_DLSS_DIR}" REALPATH)
elseif(EXISTS "${RADIANTE_EXTERN_DIR}/DLSS")
    set(DLSS_DIR "${RADIANTE_EXTERN_DIR}/DLSS")
else()
    set(DLSS_DIR "")
endif()

set(FFX_API_DIR "${FFX_ROOT}/ffx-api")

if(NOT TARGET FidelityFX_SC)
    if(WIN32)
        if(EXISTS "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC.exe")
            set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC.exe")
        elseif(EXISTS "${FFX_ROOT}/sdk/tools/binary_store/FidelityFX_SC.exe")
            set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/binary_store/FidelityFX_SC.exe")
        else()
            set(FFX_SC_BIN "")
        endif()

        if(FFX_SC_BIN)
            add_executable(FidelityFX_SC IMPORTED GLOBAL)
            set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_BIN}")
        else()
            find_program(FFX_SC_SYSTEM_BIN FidelityFX_SC)
            if(FFX_SC_SYSTEM_BIN)
                add_executable(FidelityFX_SC IMPORTED GLOBAL)
                set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_SYSTEM_BIN}")
            else()
                message(FATAL_ERROR "Prebuilt FidelityFX_SC.exe not found under ${FFX_ROOT}/sdk/tools or in PATH")
            endif()
        endif()
    else()
        set(FFX_SC_BIN "${FFX_ROOT}/sdk/tools/ffx_shader_compiler/bin/FidelityFX_SC")
        set(FFX_SC_WRAPPER "${CMAKE_CURRENT_BINARY_DIR}/ffx_sc_launch.sh")
        if(EXISTS "${FFX_SC_BIN}")
            find_program(VKMOD_PYTHON3 python3 REQUIRED)
            _vkmod_write_if_changed("${FFX_SC_WRAPPER}"
                "#!/bin/sh\nexec \"${VKMOD_PYTHON3}\" \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/ffx_sc_wrapper.py\" \"${FFX_SC_BIN}\" \"$@\"\n")
            file(CHMOD "${FFX_SC_WRAPPER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
            add_executable(FidelityFX_SC IMPORTED GLOBAL)
            set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_WRAPPER}")
        else()
            find_program(FFX_SC_SYSTEM_BIN FidelityFX_SC)
            if(FFX_SC_SYSTEM_BIN)
                find_program(VKMOD_PYTHON3 python3 REQUIRED)
                _vkmod_write_if_changed("${FFX_SC_WRAPPER}"
                    "#!/bin/sh\nexec \"${VKMOD_PYTHON3}\" \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/ffx_sc_wrapper.py\" \"${FFX_SC_SYSTEM_BIN}\" \"$@\"\n")
                file(CHMOD "${FFX_SC_WRAPPER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
                add_executable(FidelityFX_SC IMPORTED GLOBAL)
                set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_WRAPPER}")
            else()
                # Self-contained Linux fallback for -DVULKANMOD_FETCH_DEPS=ON:
                # upstream FidelityFX-SDK v1.1.4 does not ship a prebuilt Linux FidelityFX_SC binary.
                find_program(VKMOD_PYTHON3 python3 REQUIRED)
                find_program(VKMOD_GLSLANG_VALIDATOR glslangValidator REQUIRED)
                message(STATUS "Using built-in Linux FFX shader compiler driver (cmake/ffx_sc_linux.py + ${VKMOD_GLSLANG_VALIDATOR})")
                _vkmod_write_if_changed("${FFX_SC_WRAPPER}"
                    "#!/bin/sh\nexec \"${VKMOD_PYTHON3}\" \"${CMAKE_CURRENT_SOURCE_DIR}/cmake/ffx_sc_linux.py\" \"--glslang=${VKMOD_GLSLANG_VALIDATOR}\" \"$@\"\n")
                file(CHMOD "${FFX_SC_WRAPPER}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
                add_executable(FidelityFX_SC IMPORTED GLOBAL)
                set_target_properties(FidelityFX_SC PROPERTIES IMPORTED_LOCATION "${FFX_SC_WRAPPER}")
            endif()
        endif()
    endif()
endif()

# Link static CRT (/MT in Release, /MTd in Debug) across FidelityFX-SDK, ffx_api_upscale_vk,
# and vulkanmod_upscaler so vulkanmod_upscaler.dll has zero VCRUNTIME140.dll / MSVCP140.dll
# dependency on clean Windows installations.
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(FFX_API_BACKEND VK_X64 CACHE STRING "FidelityFX API backend" FORCE)
set(FFX_ALL OFF CACHE BOOL "Build all FFX components" FORCE)
set(FFX_DENOISER OFF CACHE BOOL "Build FFX Denoiser" FORCE)
set(FFX_SSSR OFF CACHE BOOL "Build FFX SSSR" FORCE)
set(FFX_FSR1 OFF CACHE BOOL "Build FFX FSR1" FORCE)
set(FFX_FSR2 OFF CACHE BOOL "Build FFX FSR2" FORCE)
set(FFX_FSR3 OFF CACHE BOOL "Build FFX FSR3" FORCE)
set(FFX_FSR3UPSCALER ON CACHE BOOL "Build FFX FSR3 Upscaler" FORCE)
set(FFX_FI OFF CACHE BOOL "Build FFX Frame Interpolation" FORCE)
set(FFX_OF OFF CACHE BOOL "Build FFX Optical Flow" FORCE)
set(FFX_CAS OFF CACHE BOOL "Build FFX CAS" FORCE)
set(FFX_SPD OFF CACHE BOOL "Build FFX SPD" FORCE)
set(FFX_LPM OFF CACHE BOOL "Build FFX LPM" FORCE)
set(FFX_DOF OFF CACHE BOOL "Build FFX DOF" FORCE)
set(FFX_LENS OFF CACHE BOOL "Build FFX Lens" FORCE)
set(FFX_BLUR OFF CACHE BOOL "Build FFX Blur" FORCE)
set(FFX_BREADCRUMBS OFF CACHE BOOL "Build FFX Breadcrumbs" FORCE)
set(FFX_BRIXELIZER OFF CACHE BOOL "Build FFX Brixelizer" FORCE)
set(FFX_BRIXELIZER_GI OFF CACHE BOOL "Build FFX Brixelizer GI" FORCE)
set(FFX_CLASSIFIER OFF CACHE BOOL "Build FFX Classifier" FORCE)
set(FFX_BUILD_AS_DLL OFF CACHE BOOL "Build FFX as static lib" FORCE)
set(FFX_AUTO_COMPILE_SHADERS ON CACHE BOOL "Compile FFX shaders automatically" FORCE)
set(FFX_BIN_PATH "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk" CACHE STRING "FFX binary output path" FORCE)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk_build/src/backends/shaders/vk")

if(CMAKE_GENERATOR MATCHES "Ninja")
    set(_ffx_vk_bin_dir "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk_build/src/backends/vk")
    file(MAKE_DIRECTORY "${_ffx_vk_bin_dir}")
    foreach(_marker
            FSR2_PERMUTATION_OUTPUTS
            FSR3UPSCALER_PERMUTATION_OUTPUTS
            FRAMEINTERPOLATION_PERMUTATION_OUTPUTS
            OPTICALFLOW_PERMUTATION_OUTPUTS
            CLASSIFIER_PERMUTATION_OUTPUTS
            CAS_PERMUTATION_OUTPUTS
            DENOISER_PERMUTATION_OUTPUTS
            LPM_PERMUTATION_OUTPUTS
            BRIXELIZER_PERMUTATION_OUTPUTS
            BRIXELIZER_GI_PERMUTATION_OUTPUTS
            SPD_PERMUTATION_OUTPUTS
            SSSR_PERMUTATION_OUTPUTS)
        if(NOT EXISTS "${_ffx_vk_bin_dir}/${_marker}")
            file(TOUCH "${_ffx_vk_bin_dir}/${_marker}")
        endif()
    endforeach()
endif()

add_subdirectory("${FFX_ROOT}/sdk" "${CMAKE_CURRENT_BINARY_DIR}/ffx_sdk_build" EXCLUDE_FROM_ALL)

if(TARGET ffx_backend_vk_x64)
    target_include_directories(ffx_backend_vk_x64 PRIVATE
        "${VOLK_DIR}"
        "${Vulkan_INCLUDE_DIR}"
    )
endif()

# On Windows, ffx_api.h unconditionally defines FFX_API_ENTRY as __declspec(dllexport),
# which embeds /EXPORT:ffx* directives into ffx_api.obj even in a static library and causes
# those 5 internal symbols to leak into vulkanmod_upscaler.dll's export table. Stage a
# build-tree copy of ffx-api/include with FFX_API_ENTRY empty so only vulkanmod_upscaler.def's
# 8 JNI symbols are exported (never modifying Radiante/ or FFX_ROOT).
if(WIN32)
    set(_ffx_api_include_dir "${CMAKE_CURRENT_BINARY_DIR}/ffx_api_include")
    file(GLOB_RECURSE _ffx_api_hdrs RELATIVE "${FFX_API_DIR}/include" "${FFX_API_DIR}/include/*")
    foreach(_rel_hdr IN LISTS _ffx_api_hdrs)
        set(_src_hdr "${FFX_API_DIR}/include/${_rel_hdr}")
        set(_dst_hdr "${_ffx_api_include_dir}/${_rel_hdr}")
        if(NOT IS_DIRECTORY "${_src_hdr}")
            file(READ "${_src_hdr}" _hdr_content)
            if(_rel_hdr STREQUAL "ffx_api/ffx_api.h")
                string(REPLACE "#define FFX_API_ENTRY __declspec(dllexport)" "#define FFX_API_ENTRY" _hdr_content "${_hdr_content}")
            endif()
            _vkmod_write_if_changed("${_dst_hdr}" "${_hdr_content}")
        endif()
    endforeach()
else()
    set(_ffx_api_include_dir "${FFX_API_DIR}/include")
endif()

add_library(ffx_api_upscale_vk STATIC
    "${FFX_API_DIR}/src/ffx_api.cpp"
    "${FFX_API_DIR}/src/backends.cpp"
    "${FFX_API_DIR}/src/validation.cpp"
    "${FFX_API_DIR}/src/ffx_provider_fsr3upscale.cpp"
    src/ffx_provider_minimal.cpp
)

target_compile_definitions(ffx_api_upscale_vk PRIVATE
    FFX_BACKEND_VK
    FFXDLL_VERSION_API=VK
    FFXDLL_VERSION_MAJOR=1
    FFXDLL_VERSION_MINOR=0
    FFXDLL_VERSION_PATCH=1
    CI_PIPELINE_ID=0
)
if(MSVC)
    target_compile_definitions(ffx_api_upscale_vk PRIVATE
        _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR
    )
endif()

target_include_directories(ffx_api_upscale_vk PUBLIC
    "${_ffx_api_include_dir}"
)

target_include_directories(ffx_api_upscale_vk PRIVATE
    "${FFX_API_DIR}/src"
    "${FFX_ROOT}/sdk/include"
    "${VOLK_DIR}"
    "${Vulkan_INCLUDE_DIR}"
)

target_link_libraries(ffx_api_upscale_vk PRIVATE
    ffx_fsr3upscaler_x64
    ffx_backend_vk_x64
    Vulkan::Headers
)

add_library(vulkanmod_upscaler SHARED
    src/upscaler_jni.cpp
    src/fsr3_backend.cpp
    "${VOLK_DIR}/volk.c"
)

if(WIN32)
    target_sources(vulkanmod_upscaler PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.def"
    )
    set_target_properties(vulkanmod_upscaler PROPERTIES
        PREFIX ""
        OUTPUT_NAME "vulkanmod_upscaler"
    )
else()
    set_target_properties(vulkanmod_upscaler PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "vulkanmod_upscaler"
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.map"
    )
endif()

target_compile_definitions(vulkanmod_upscaler PRIVATE
    VK_NO_PROTOTYPES
)
if(WIN32)
    target_compile_definitions(vulkanmod_upscaler PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()
if(MSVC)
    target_compile_definitions(vulkanmod_upscaler PRIVATE
        _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR
    )
endif()

if(MSVC)
    target_compile_options(vulkanmod_upscaler PRIVATE
        /W4
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        /utf-8
    )
    target_link_options(vulkanmod_upscaler PRIVATE
        /IGNORE:4197
    )
elseif(WIN32)
    target_compile_options(vulkanmod_upscaler PRIVATE
        -Wall
        -Wextra
        -ffunction-sections
        -fdata-sections
        -fvisibility=hidden
        $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
    )
    target_link_options(vulkanmod_upscaler PRIVATE
        -static
        -static-libstdc++
        -static-libgcc
        -Wl,--exclude-libs,ALL
        -Wl,--gc-sections
        $<$<CONFIG:Release>:-Wl,-s>
    )
else()
    target_compile_options(vulkanmod_upscaler PRIVATE
        -Wall
        -Wextra
        -ffunction-sections
        -fdata-sections
        -fvisibility=hidden
        $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
    )

    target_link_options(vulkanmod_upscaler PRIVATE
        -static-libstdc++
        -static-libgcc
        -Wl,--as-needed
        -Wl,--gc-sections
        -Wl,-z,relro,-z,now
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/vulkanmod_upscaler.map"
        $<$<CONFIG:Release>:-Wl,-s>
    )
endif()

target_include_directories(vulkanmod_upscaler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_include_directories(vulkanmod_upscaler SYSTEM PRIVATE
    "${VOLK_DIR}"
    "${Vulkan_INCLUDE_DIR}"
    "${_ffx_api_include_dir}"
    ${JNI_INCLUDE_DIRS}
)

target_link_libraries(vulkanmod_upscaler PRIVATE
    ffx_api_upscale_vk
    ffx_fsr3upscaler_x64
    ffx_backend_vk_x64
    Threads::Threads
)
if(NOT WIN32)
    target_link_libraries(vulkanmod_upscaler PRIVATE
        ${CMAKE_DL_LIBS}
    )
endif()

if(VULKANMOD_BUILD_DLSS_PLUGIN)
    set(_dlss_found FALSE)
    if(DLSS_DIR AND EXISTS "${DLSS_DIR}/include/nvsdk_ngx.h")
        if(WIN32)
            set(_ngx_lib_dir "")
            foreach(_cand_dir "${DLSS_DIR}/lib/Windows_x86_64/x64" "${DLSS_DIR}/lib/Windows_x86_64")
                if(EXISTS "${_cand_dir}/nvsdk_ngx_s.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_s_dbg.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_d.lib"
                   OR EXISTS "${_cand_dir}/nvsdk_ngx_d_dbg.lib")
                    set(_ngx_lib_dir "${_cand_dir}")
                    break()
                endif()
            endforeach()

            if(_ngx_lib_dir)
                if(EXISTS "${_ngx_lib_dir}/nvsdk_ngx_s.lib" OR EXISTS "${_ngx_lib_dir}/nvsdk_ngx_s_dbg.lib")
                    set(_ngx_use_static_crt TRUE)
                    set(_ngx_lib_rel "${_ngx_lib_dir}/nvsdk_ngx_s.lib")
                    set(_ngx_lib_dbg "${_ngx_lib_dir}/nvsdk_ngx_s_dbg.lib")
                else()
                    set(_ngx_use_static_crt FALSE)
                    set(_ngx_lib_rel "${_ngx_lib_dir}/nvsdk_ngx_d.lib")
                    set(_ngx_lib_dbg "${_ngx_lib_dir}/nvsdk_ngx_d_dbg.lib")
                endif()
                if(NOT EXISTS "${_ngx_lib_rel}")
                    set(_ngx_lib_rel "${_ngx_lib_dbg}")
                endif()
                if(NOT EXISTS "${_ngx_lib_dbg}")
                    set(_ngx_lib_dbg "${_ngx_lib_rel}")
                endif()
                set(_dlss_found TRUE)
            endif()
        elseif(EXISTS "${DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a")
            set(_dlss_found TRUE)
        endif()
    endif()

    if(_dlss_found)
        add_library(vulkanmod_dlss_plugin SHARED
            src/dlss_plugin.cpp
            src/dlss_backend.cpp
            "${VOLK_DIR}/volk.c"
        )

        if(WIN32)
            target_sources(vulkanmod_dlss_plugin PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/dlss_plugin.def"
            )
            set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                PREFIX ""
                OUTPUT_NAME "vulkanmod_dlss_plugin"
            )
            if(MSVC)
                if(_ngx_use_static_crt)
                    set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
                    )
                else()
                    set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
                    )
                endif()
            endif()
        else()
            set_target_properties(vulkanmod_dlss_plugin PROPERTIES
                PREFIX "lib"
                OUTPUT_NAME "vulkanmod_dlss_plugin"
                LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/dlss_plugin.map"
            )
        endif()

        target_compile_definitions(vulkanmod_dlss_plugin PRIVATE
            VK_NO_PROTOTYPES
            VKMOD_DLSS_PLUGIN_BUILD
        )
        if(WIN32)
            target_compile_definitions(vulkanmod_dlss_plugin PRIVATE
                NOMINMAX
                WIN32_LEAN_AND_MEAN
                _CRT_SECURE_NO_WARNINGS
            )
        endif()
        if(MSVC)
            target_compile_definitions(vulkanmod_dlss_plugin PRIVATE
                _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR
            )
        endif()

        if(MSVC)
            target_compile_options(vulkanmod_dlss_plugin PRIVATE
                /W4
                $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
                /utf-8
            )
            target_link_options(vulkanmod_dlss_plugin PRIVATE
                /IGNORE:4197
            )
        else()
            target_compile_options(vulkanmod_dlss_plugin PRIVATE
                -Wall
                -Wextra
                -ffunction-sections
                -fdata-sections
                -fvisibility=hidden
                $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
                "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
            )

            target_link_options(vulkanmod_dlss_plugin PRIVATE
                -static-libstdc++
                -static-libgcc
                -Wl,--as-needed
                -Wl,--gc-sections
                -Wl,-z,relro,-z,now
                "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/dlss_plugin.map"
                $<$<CONFIG:Release>:-Wl,-s>
            )
        endif()

        # src/ includes src/prism/all_extern.hpp, a minimal header shim forwarding
        # to <volk.h> for the patched NGX headers in the read-only Radiante checkout.
        target_include_directories(vulkanmod_dlss_plugin PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
        )

        target_include_directories(vulkanmod_dlss_plugin SYSTEM PRIVATE
            "${VOLK_DIR}"
            "${Vulkan_INCLUDE_DIR}"
            "${DLSS_DIR}/include"
        )

        if(WIN32)
            target_link_libraries(vulkanmod_dlss_plugin PRIVATE
                "$<$<CONFIG:Debug>:${_ngx_lib_dbg}>$<$<NOT:$<CONFIG:Debug>>:${_ngx_lib_rel}>"
                Threads::Threads
                advapi32
                version
                shell32
                ole32
                shlwapi
                user32
            )
        else()
            target_link_libraries(vulkanmod_dlss_plugin PRIVATE
                "${DLSS_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a"
                Threads::Threads
                ${CMAKE_DL_LIBS}
            )
        endif()
    else()
        message(WARNING
            "VULKANMOD_BUILD_DLSS_PLUGIN=ON but DLSS SDK was not found (checked '${DLSS_DIR}'). "
            "Set -DVULKANMOD_DLSS_DIR=<path> to build vulkanmod_dlss_plugin.")
    endif()
endif()
