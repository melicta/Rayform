# Canonical native Windows x64 MSVC build script for VulkanMod Hybrid Path Tracer.
# Compatible with Windows PowerShell 5.1+ and PowerShell 7+ (pwsh).
[CmdletBinding()]
param(
    [ValidateSet('Release', 'Debug', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$BuildType = 'Release',
    [switch]$BuildDlssPlugin = $false,
    [string]$DlssSdkDir = '',
    [string]$FfxDir = '',
    [string]$VolkDir = '',
    [switch]$SkipGradle = $false,
    [switch]$Clean = $false
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Fail {
    param([string]$Message)
    Write-Error -Message $Message
    exit 1
}

function Invoke-Capture {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $FilePath @Arguments 2>&1
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    $lines = @()
    if ($null -ne $output) {
        $lines = @($output | ForEach-Object { "$_" })
    }
    return [PSCustomObject]@{
        ExitCode = $code
        Lines    = $lines
    }
}

function Find-VsWhere {
    $candidates = New-Object System.Collections.Generic.List[string]
    if (${env:ProgramFiles(x86)}) {
        $candidates.Add((Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'))
    }
    if ($env:ProgramFiles) {
        $candidates.Add((Join-Path $env:ProgramFiles 'Microsoft Visual Studio\Installer\vswhere.exe'))
    }
    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path -LiteralPath $cand -PathType Leaf)) {
            return $cand
        }
    }
    $cmd = Get-Command vswhere.exe -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    Fail 'vswhere.exe not found. Install Visual Studio 2022 (or Visual Studio 2022 Build Tools) with the "Desktop development with C++" workload.'
}

function Find-Dumpbin {
    param([string]$VsInstallPath)
    $msvcRoot = Join-Path $VsInstallPath 'VC\Tools\MSVC'
    if (Test-Path -LiteralPath $msvcRoot -PathType Container) {
        $versionDirs = Get-ChildItem -LiteralPath $msvcRoot -Directory | Sort-Object {
            try { [version]$_.Name } catch { [version]'0.0' }
        } -Descending
        foreach ($vDir in $versionDirs) {
            foreach ($rel in @('bin\Hostx64\x64\dumpbin.exe', 'bin\Hostx86\x64\dumpbin.exe')) {
                $cand = Join-Path $vDir.FullName $rel
                if (Test-Path -LiteralPath $cand -PathType Leaf) {
                    return $cand
                }
            }
        }
    }
    $cmd = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    Fail "dumpbin.exe not found under '$msvcRoot'. Ensure the MSVC v143 x64/x86 build tools component is installed."
}

function Get-PeDependents {
    param(
        [string]$DumpbinExe,
        [string]$DllPath
    )
    $res = Invoke-Capture -FilePath $DumpbinExe -Arguments @('/nologo', '/dependents', $DllPath)
    if ($res.ExitCode -ne 0) {
        Fail "dumpbin /dependents failed (exit $($res.ExitCode)) for '$DllPath':`n$($res.Lines -join "`n")"
    }
    $deps = New-Object System.Collections.Generic.List[string]
    $inSection = $false
    foreach ($line in $res.Lines) {
        if ($line -match 'Image has the following dependencies:') {
            $inSection = $true
            continue
        }
        if ($inSection) {
            if ($line -match '^\s*Summary\b') {
                break
            }
            if ($line -match '^\s*([A-Za-z0-9._+-]+\.dll)\s*$') {
                $deps.Add($Matches[1])
            }
        }
    }
    return @($deps)
}

function Get-PeExports {
    param(
        [string]$DumpbinExe,
        [string]$DllPath
    )
    $res = Invoke-Capture -FilePath $DumpbinExe -Arguments @('/nologo', '/exports', $DllPath)
    if ($res.ExitCode -ne 0) {
        Fail "dumpbin /exports failed (exit $($res.ExitCode)) for '$DllPath':`n$($res.Lines -join "`n")"
    }
    $exports = New-Object System.Collections.Generic.List[string]
    $inTable = $false
    foreach ($line in $res.Lines) {
        if (-not $inTable) {
            if ($line -match '^\s*ordinal\s+hint\s+RVA\s+name\s*$') {
                $inTable = $true
            }
            continue
        }
        if ($line -match '^\s*Summary\b') {
            break
        }
        if ($line -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)') {
            $exports.Add($Matches[1])
        } elseif ($line -match '^\s*\d+\s+[0-9A-Fa-f]+\s+(\S+)\s+\(forwarded') {
            $exports.Add($Matches[1])
        }
    }
    return @($exports)
}

function Assert-DllExports {
    param(
        [string]$DumpbinExe,
        [string]$DllPath,
        [string[]]$ExpectedExports
    )
    $actual = @(Get-PeExports -DumpbinExe $DumpbinExe -DllPath $DllPath | Sort-Object)
    $expected = @($ExpectedExports | Sort-Object)

    $missing = @($expected | Where-Object { $actual -notcontains $_ })
    $unexpected = @($actual | Where-Object { $expected -notcontains $_ })

    Write-Host "[verify] Exports of $(Split-Path -Leaf $DllPath) ($($actual.Count)):"
    foreach ($sym in $actual) {
        Write-Host "           $sym"
    }

    if ($missing.Count -gt 0 -or $unexpected.Count -gt 0 -or $actual.Count -ne $expected.Count) {
        $msg = "PE export verification FAILED for '$DllPath'."
        if ($missing.Count -gt 0) {
            $msg += "`n  Missing exports ($($missing.Count)): $($missing -join ', ')"
        }
        if ($unexpected.Count -gt 0) {
            $msg += "`n  Unexpected exports ($($unexpected.Count)): $($unexpected -join ', ')"
        }
        Fail $msg
    }
}

$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$nativeSrcDir = Join-Path $repoRoot 'native\upscaler'
$buildDir = Join-Path $nativeSrcDir 'build-win64'
$dlssBuildDir = Join-Path $nativeSrcDir 'build-win64-dlss'

Write-Host '=== VulkanMod Windows x64 MSVC Build ==='
Write-Host "Repo root : $repoRoot"
Write-Host "Build type: $BuildType"

# 1. Validate JDK 21 (JAVA_HOME / java -version)
$javaHome = $env:JAVA_HOME
if (-not $javaHome) {
    $javaCmd = Get-Command java.exe -ErrorAction SilentlyContinue
    if ($javaCmd) {
        $javaHome = Split-Path -Parent (Split-Path -Parent $javaCmd.Source)
        $env:JAVA_HOME = $javaHome
    }
}
if (-not $javaHome -or -not (Test-Path -LiteralPath $javaHome -PathType Container)) {
    Fail 'JAVA_HOME is not set and java.exe was not found in PATH. Install JDK 21 and set JAVA_HOME.'
}
$javaExe = Join-Path $javaHome 'bin\java.exe'
$jniHeader = Join-Path $javaHome 'include\jni.h'
$jniMdHeader = Join-Path $javaHome 'include\win32\jni_md.h'
if (-not (Test-Path -LiteralPath $javaExe -PathType Leaf)) {
    Fail "java.exe not found under JAVA_HOME ('$javaHome')."
}
if (-not (Test-Path -LiteralPath $jniHeader -PathType Leaf) -or -not (Test-Path -LiteralPath $jniMdHeader -PathType Leaf)) {
    Fail "JDK headers (include\\jni.h, include\\win32\\jni_md.h) not found under JAVA_HOME ('$javaHome'). Install a full JDK 21 (not a JRE)."
}
$javaVerRes = Invoke-Capture -FilePath $javaExe -Arguments @('-version')
if ($javaVerRes.ExitCode -ne 0) {
    Fail "Failed to execute '$javaExe -version'."
}
$javaVerText = $javaVerRes.Lines -join "`n"
if ($javaVerText -notmatch 'version\s+"(\d+)(?:\.(\d+))?') {
    Fail "Could not parse Java version from:`n$javaVerText"
}
$javaMajor = [int]$Matches[1]
if ($javaMajor -ne 21) {
    Fail "JDK 21 is required (found Java $javaMajor at '$javaHome'). Set JAVA_HOME to a JDK 21 installation."
}
Write-Host "[ok] JDK 21       : $javaHome"

# 2. Validate CMake >= 3.24
$cmakeCmd = Get-Command cmake.exe -ErrorAction SilentlyContinue
if (-not $cmakeCmd) {
    Fail 'cmake.exe not found in PATH. Install CMake 3.24 or newer.'
}
$cmakeVerRes = Invoke-Capture -FilePath $cmakeCmd.Source -Arguments @('--version')
if ($cmakeVerRes.ExitCode -ne 0) {
    Fail 'Failed to run cmake --version.'
}
$cmakeVerText = $cmakeVerRes.Lines -join "`n"
if ($cmakeVerText -notmatch 'cmake version\s+(\d+\.\d+(?:\.\d+)?)') {
    Fail "Could not parse CMake version from:`n$cmakeVerText"
}
$cmakeVersion = [version]$Matches[1]
if ($cmakeVersion -lt [version]'3.24.0') {
    Fail "CMake >= 3.24 is required (found $cmakeVersion at '$($cmakeCmd.Source)')."
}
Write-Host "[ok] CMake        : $cmakeVersion ($($cmakeCmd.Source))"

# 3. Validate VULKAN_SDK
$vulkanSdk = $env:VULKAN_SDK
if (-not $vulkanSdk -or -not (Test-Path -LiteralPath $vulkanSdk -PathType Container)) {
    Fail 'VULKAN_SDK environment variable is not set or does not exist. Install the LunarG Vulkan SDK (>= 1.3.250).'
}
if (-not (Test-Path -LiteralPath (Join-Path $vulkanSdk 'Include\vulkan\vulkan.h') -PathType Leaf)) {
    Fail "Vulkan headers not found under VULKAN_SDK ('$vulkanSdk\\Include\\vulkan\\vulkan.h')."
}
if (-not (Test-Path -LiteralPath (Join-Path $vulkanSdk 'Lib\vulkan-1.lib') -PathType Leaf)) {
    Fail "vulkan-1.lib not found under VULKAN_SDK ('$vulkanSdk\\Lib\\vulkan-1.lib')."
}
Write-Host "[ok] Vulkan SDK   : $vulkanSdk"

# 4. Validate Visual Studio 2022 + dumpbin.exe via vswhere.exe
$vswhereExe = Find-VsWhere
$vsRes = Invoke-Capture -FilePath $vswhereExe -Arguments @(
    '-version', '[17.0,18.0)',
    '-products', '*',
    '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
    '-latest',
    '-property', 'installationPath'
)
if ($vsRes.ExitCode -ne 0) {
    Fail "vswhere.exe failed (exit $($vsRes.ExitCode))."
}
$vsInstallPath = ($vsRes.Lines | Where-Object { $_.Trim().Length -gt 0 } | Select-Object -First 1)
if ($vsInstallPath) {
    $vsInstallPath = $vsInstallPath.Trim()
}
if (-not $vsInstallPath -or -not (Test-Path -LiteralPath $vsInstallPath -PathType Container)) {
    Fail 'Visual Studio 2022 with x64 MSVC C++ build tools (Microsoft.VisualStudio.Component.VC.Tools.x86.x64) was not found.'
}
$dumpbinExe = Find-Dumpbin -VsInstallPath $vsInstallPath
Write-Host "[ok] VS 2022      : $vsInstallPath"
Write-Host "[ok] dumpbin.exe  : $dumpbinExe"

# Resolve optional local SDK overrides
$commonDepArgs = New-Object System.Collections.Generic.List[string]
$needFetchDeps = $false

if ($FfxDir) {
    $ffxResolved = (Resolve-Path -LiteralPath $FfxDir).Path
    if (-not (Test-Path -LiteralPath (Join-Path $ffxResolved 'sdk\CMakeLists.txt') -PathType Leaf)) {
        Fail "FidelityFX-SDK sdk\\CMakeLists.txt not found under -FfxDir '$ffxResolved'."
    }
    $commonDepArgs.Add("-DVULKANMOD_FFX_DIR=$ffxResolved")
} else {
    $needFetchDeps = $true
}

if ($VolkDir) {
    $volkResolved = (Resolve-Path -LiteralPath $VolkDir).Path
    if (-not (Test-Path -LiteralPath (Join-Path $volkResolved 'volk.c') -PathType Leaf)) {
        Fail "volk.c not found under -VolkDir '$volkResolved'."
    }
    $commonDepArgs.Add("-DVULKANMOD_VOLK_DIR=$volkResolved")
} else {
    $needFetchDeps = $true
}

if ($needFetchDeps) {
    $commonDepArgs.Add('-DVULKANMOD_FETCH_DEPS=ON')
} else {
    $commonDepArgs.Add('-DVULKANMOD_FETCH_DEPS=OFF')
}

# 5. Configure and build pure-FOSS FSR 3 upscaler DLL (vulkanmod_upscaler.dll)
if ($Clean -and (Test-Path -LiteralPath $buildDir)) {
    Write-Host "[clean] Removing $buildDir"
    Remove-Item -LiteralPath $buildDir -Recurse -Force
}

$cmakeConfigArgs = @(
    '-S', $nativeSrcDir,
    '-B', $buildDir,
    '-G', 'Visual Studio 17 2022',
    '-A', 'x64',
    '-DVULKANMOD_BUILD_DLSS_PLUGIN=OFF'
) + $commonDepArgs.ToArray()

Write-Host "`n--- Configuring vulkanmod_upscaler ---"
& $cmakeCmd.Source @cmakeConfigArgs
if ($LASTEXITCODE -ne 0) {
    Fail "CMake configure failed for vulkanmod_upscaler (exit $LASTEXITCODE)."
}

Write-Host "`n--- Building vulkanmod_upscaler ($BuildType) ---"
& $cmakeCmd.Source --build $buildDir --config $BuildType --target vulkanmod_upscaler --parallel
if ($LASTEXITCODE -ne 0) {
    Fail "CMake build failed for vulkanmod_upscaler (exit $LASTEXITCODE)."
}

$upscalerDll = Join-Path $buildDir "$BuildType\vulkanmod_upscaler.dll"
if (-not (Test-Path -LiteralPath $upscalerDll -PathType Leaf)) {
    $fallbackDll = Join-Path $buildDir 'vulkanmod_upscaler.dll'
    if (Test-Path -LiteralPath $fallbackDll -PathType Leaf) {
        $upscalerDll = $fallbackDll
    } else {
        Fail "Expected output DLL not found at '$upscalerDll'."
    }
}
$upscalerDll = (Resolve-Path -LiteralPath $upscalerDll).Path
Write-Host "[ok] Built DLL    : $upscalerDll"

# 6. Verify PE imports (/MT static CRT: zero VCRUNTIME140 / MSVCP140 / libwinpthread) and exact 8 JNI exports
Write-Host "`n--- Verifying PE imports & exports via dumpbin ---"
$deps = @(Get-PeDependents -DumpbinExe $dumpbinExe -DllPath $upscalerDll)
Write-Host "[verify] Dependencies of vulkanmod_upscaler.dll ($($deps.Count)):"
foreach ($d in $deps) {
    Write-Host "           $d"
}
$forbiddenDepPattern = '^(vcruntime140|msvcp140|concrt140|libwinpthread|libstdc\+\+|libgcc_s)'
$badDeps = @($deps | Where-Object { $_ -match $forbiddenDepPattern })
if ($badDeps.Count -gt 0) {
    Fail "PE dependency verification FAILED for '$upscalerDll'. Forbidden runtime DLL imports found: $($badDeps -join ', ')."
}

$expectedUpscalerExports = @(
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredInstanceExtensions',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetRequiredDeviceExtensions',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nCreateContext',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveMode',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nGetActiveInfo',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDispatch',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nResizeContext',
    'Java_net_vulkanmod_vulkan_hybrid_NativeUpscaler_nDestroyContext'
)
Assert-DllExports -DumpbinExe $dumpbinExe -DllPath $upscalerDll -ExpectedExports $expectedUpscalerExports
Write-Host '[ok] PE verification passed (0 forbidden CRT/pthread imports, exact 8 JNI exports).'

# 7. Optional external DLSS plugin build (separate build dir; NEVER bundled in mod JAR)
$dlssDll = ''
if ($BuildDlssPlugin) {
    if ($Clean -and (Test-Path -LiteralPath $dlssBuildDir)) {
        Write-Host "[clean] Removing $dlssBuildDir"
        Remove-Item -LiteralPath $dlssBuildDir -Recurse -Force
    }

    $dlssConfigArgs = @(
        '-S', $nativeSrcDir,
        '-B', $dlssBuildDir,
        '-G', 'Visual Studio 17 2022',
        '-A', 'x64',
        '-DVULKANMOD_BUILD_DLSS_PLUGIN=ON'
    ) + $commonDepArgs.ToArray()

    if ($DlssSdkDir) {
        $dlssResolved = (Resolve-Path -LiteralPath $DlssSdkDir).Path
        if (-not (Test-Path -LiteralPath (Join-Path $dlssResolved 'include\nvsdk_ngx.h') -PathType Leaf)) {
            Fail "nvsdk_ngx.h not found under -DlssSdkDir '$dlssResolved'."
        }
        $dlssConfigArgs += "-DVULKANMOD_DLSS_DIR=$dlssResolved"
    }

    Write-Host "`n--- Configuring optional vulkanmod_dlss_plugin ---"
    & $cmakeCmd.Source @dlssConfigArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "CMake configure failed for vulkanmod_dlss_plugin (exit $LASTEXITCODE)."
    }

    Write-Host "`n--- Building optional vulkanmod_dlss_plugin ($BuildType) ---"
    & $cmakeCmd.Source --build $dlssBuildDir --config $BuildType --target vulkanmod_dlss_plugin --parallel
    if ($LASTEXITCODE -ne 0) {
        Fail "CMake build failed for vulkanmod_dlss_plugin (exit $LASTEXITCODE)."
    }

    $dlssDll = Join-Path $dlssBuildDir "$BuildType\vulkanmod_dlss_plugin.dll"
    if (-not (Test-Path -LiteralPath $dlssDll -PathType Leaf)) {
        $fallbackDlssDll = Join-Path $dlssBuildDir 'vulkanmod_dlss_plugin.dll'
        if (Test-Path -LiteralPath $fallbackDlssDll -PathType Leaf) {
            $dlssDll = $fallbackDlssDll
        } else {
            Fail "Expected DLSS plugin DLL not found at '$dlssDll'. Verify -DlssSdkDir points to a valid NVIDIA DLSS SDK."
        }
    }
    $dlssDll = (Resolve-Path -LiteralPath $dlssDll).Path
    Assert-DllExports -DumpbinExe $dumpbinExe -DllPath $dlssDll -ExpectedExports @('vkmod_dlss_get_api')
    Write-Host "[ok] Built DLSS plugin: $dlssDll"
    Write-Host ''
    Write-Host '=== Optional DLSS Plugin Install Instructions ==='
    Write-Host 'NOTE: vulkanmod_dlss_plugin.dll is NEVER bundled into the mod JAR.'
    Write-Host 'To enable DLSS at runtime on Windows, place BOTH files in:'
    Write-Host '  <minecraft_game_dir>\config\vulkanmod\dlss\'
    Write-Host "    1. $dlssDll"
    Write-Host '    2. nvngx_dlss.dll (from NVIDIA DLSS SDK lib\Windows_x86_64\rel\nvngx_dlss.dll)'
    Write-Host '(VulkanMod also checks config\vulkanmod\, mods\, and natives\ as fallback search directories.)'
}

# 8. Gradle mod build & verification (unless -SkipGradle)
if (-not $SkipGradle) {
    $gradlewBat = Join-Path $repoRoot 'gradlew.bat'
    if (-not (Test-Path -LiteralPath $gradlewBat -PathType Leaf)) {
        Fail "gradlew.bat not found at '$gradlewBat'."
    }
    Write-Host "`n--- Running Gradle build with required Windows native DLL ---"
    Push-Location $repoRoot
    try {
        & $gradlewBat --console=plain build "-Pvulkanmod.winUpscalerDll=$upscalerDll" '-Pvulkanmod.requireWinNative=true'
        if ($LASTEXITCODE -ne 0) {
            Fail "gradlew.bat build failed (exit $LASTEXITCODE)."
        }
    } finally {
        Pop-Location
    }
    Write-Host '[ok] Gradle build & verifyJar succeeded.'
} else {
    Write-Host "`n[skip] Skipping Gradle build (-SkipGradle specified)."
}

Write-Host "`n=== Build Complete ==="
Write-Host "FSR 3 DLL : $upscalerDll"
if ($dlssDll) {
    Write-Host "DLSS DLL  : $dlssDll (external, not bundled in JAR)"
}
