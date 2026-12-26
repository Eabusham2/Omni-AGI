param(
  [string]$Python = "python",
  [string]$NativeArm64DependencyReceipt = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Worker = Join-Path $RepoRoot "engine\\worker.py"
$DistRoot = Join-Path $RepoRoot "engine-dist"
$WorkRoot = Join-Path $RepoRoot ".engine-build"
$LockInstaller = Join-Path $RepoRoot "scripts\install-engine-lock.py"
$MiniCudaBuilder = Join-Path $RepoRoot "scripts\build-mini-cuda-kernel.py"
$EngineBuildProfile = if ($env:OMNI_ENGINE_BUILD_PROFILE) { $env:OMNI_ENGINE_BUILD_PROFILE } else { "default" }

if (-not (Test-Path $Worker)) {
  throw "OmniCortex worker not found at $Worker"
}

if (-not (Test-Path $LockInstaller)) {
  throw "Engine dependency lock installer not found at $LockInstaller"
}

$MiniCudaVerifyOptions = @("--expect-absent")
if ($EngineBuildProfile -ceq "cuda128") {
  if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() -ne "X64") {
    throw "The cuda128 worker build requires a native Windows x64 host."
  }
  & $Python $MiniCudaBuilder --check-toolkit "12.8"
  if ($LASTEXITCODE -ne 0) { throw "The cuda128 worker requires the CUDA Toolkit 12.8 nvcc compiler." }
  $MiniCudaVerifyOptions = @("--require-toolkit", "12.8")
} elseif ($EngineBuildProfile -cne "default") {
  throw "OMNI_ENGINE_BUILD_PROFILE must be default or cuda128."
}

if ($NativeArm64DependencyReceipt) {
  if ($EngineBuildProfile -cne "default") { throw "Native ARM64 candidate freeze and a release worker profile cannot be combined." }
  & $Python -I (Join-Path $RepoRoot "scripts\build-windows-arm64-frozen-candidate.py") `
    --verify-scratch --dependency-receipt $NativeArm64DependencyReceipt
  if ($LASTEXITCODE -ne 0) { throw "The isolated native ARM64 runtime and source snapshot did not qualify." }
  $env:OMNI_BUILD_WINDOWS_ARM64_FROZEN_CANDIDATE = "1"
}
elseif ($env:OMNI_SKIP_BUILD_DEPENDENCY_INSTALL -eq "1") {
  & $Python $LockInstaller --profile $EngineBuildProfile --verify-only
  if ($LASTEXITCODE -ne 0) {
    throw "The existing Python environment does not match the reviewed engine release lock."
  }
}
else {
  & $Python $LockInstaller --profile $EngineBuildProfile
  if ($LASTEXITCODE -ne 0) {
    throw "Installing the reviewed engine release lock failed with exit code $LASTEXITCODE"
  }
}

& $Python (Join-Path $RepoRoot "scripts\build-native-kernels.py")
if ($LASTEXITCODE -ne 0) { throw "Native packed kernel build failed" }
& $Python (Join-Path $RepoRoot "scripts\build-ultra-native-kernels.py")
if ($LASTEXITCODE -ne 0) { throw "Ultra packed26 kernel build failed" }
& $Python (Join-Path $RepoRoot "scripts\build-basic-family-native-kernels.py") --output-directory (Join-Path $RepoRoot "engine\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Basic CPU ABI3/4/5/6 kernel build failed" }
& $Python (Join-Path $RepoRoot "scripts\build-basic-vision-native-kernels.py") --output-directory (Join-Path $RepoRoot "engine\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Foreign Basic vision artifact staging check failed" }
& $Python (Join-Path $RepoRoot "scripts\build-basic-cpu-worker-kernel.py") --engine-build --output-directory (Join-Path $RepoRoot "engine\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Foreign Basic CPU worker artifact staging check failed" }
& $Python (Join-Path $RepoRoot "scripts\build-mini-native-kernels.py") --output-directory (Join-Path $RepoRoot "engine\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Mini LittleBit CPU kernel build failed" }
if (-not $NativeArm64DependencyReceipt) {
  & $Python (Join-Path $RepoRoot "scripts\build-packed-device-kernels.py") --if-available
  if ($LASTEXITCODE -ne 0) { throw "Optional packed device kernel build failed" }
}
$VulkanBuildArguments = if ($NativeArm64DependencyReceipt -or $env:GITHUB_ACTIONS -ceq "true") { @() } else { @("--if-available") }
& $Python (Join-Path $RepoRoot "scripts\build-packed-vulkan-kernels.py") @VulkanBuildArguments
if ($LASTEXITCODE -ne 0) { throw "Packed Vulkan kernel build failed" }

if (Test-Path $DistRoot) {
  Remove-Item -Recurse -Force $DistRoot
}
if (Test-Path $WorkRoot) {
  Remove-Item -Recurse -Force $WorkRoot
}
$MiniCudaStage = Join-Path $WorkRoot "mini-cuda-artifact"
$MiniCudaData = @()
if ($EngineBuildProfile -ceq "cuda128") {
  & $Python $MiniCudaBuilder --require-toolkit "12.8" --output-directory $MiniCudaStage
  if ($LASTEXITCODE -ne 0) { throw "The selected Mini CUDA kernel build failed" }
  # Keep the exact compiler bytes; this optional library is digest-bound.
  $MiniCudaData = @("--add-data", "$MiniCudaStage;omni_core/native")
}

# Classify the actual Windows frozen stdio boundary before the large neural
# freeze. This distinct, stdlib-only probe cannot satisfy real worker health.
$ProbeRoot = Join-Path $WorkRoot "stdio-probe"
& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --name omni-stdio-probe `
  --distpath (Join-Path $ProbeRoot "dist") `
  --workpath (Join-Path $ProbeRoot "work") `
  --specpath $ProbeRoot `
  --runtime-hook (Join-Path $RepoRoot "scripts\pyinstaller-worker-fault-hook.py") `
  --runtime-hook (Join-Path $RepoRoot "scripts\pyinstaller-worker-startup-hook.py") `
  --paths (Join-Path $RepoRoot "engine") `
  (Join-Path $RepoRoot "tests\checks\windows-stdio-probe.py")
if ($LASTEXITCODE -ne 0) {
  throw "The stdlib-only Windows stdio probe build failed with exit code $LASTEXITCODE"
}
Write-Host "Checking frozen Windows stdio transport (no neural runtime)."
& (Join-Path $RepoRoot "tests\checks\smoke-engine.ps1") `
  -Executable (Join-Path $ProbeRoot "dist\omni-stdio-probe\omni-stdio-probe.exe") `
  -HealthOnly -StdioProbe

& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --name omni-engine `
  --distpath $DistRoot `
  --workpath $WorkRoot `
  --specpath $WorkRoot `
  --runtime-hook (Join-Path $RepoRoot "scripts\pyinstaller-worker-fault-hook.py") `
  --runtime-hook (Join-Path $RepoRoot "scripts\pyinstaller-worker-startup-hook.py") `
  --paths (Join-Path $RepoRoot "engine") `
  --additional-hooks-dir (Join-Path $RepoRoot "scripts\pyinstaller-hooks") `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\native');omni_core/native" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\kernels');omni_core/kernels" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\metal_compile_mode.py');omni_core" `
  --add-data "$(Join-Path $RepoRoot 'engine\cache_auth_bootstrap.py');." `
  --add-data "$(Join-Path $RepoRoot 'engine\cuda-torch-wheels.json');." `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\persistent_cache_auth.py');omni_core" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\authenticated_prefix_index.py');omni_core" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\ultra_workstation_readiness.json');omni_core" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\standard_readiness.json');omni_core" `
  --add-data "$(Join-Path $RepoRoot 'engine\omni_core\basic_readiness.json');omni_core" `
  --collect-all torch `
  --collect-all safetensors `
  --collect-all imageio_ffmpeg `
  --collect-all soundfile `
  --collect-all jsonschema `
  --collect-all jsonschema_specifications `
  --collect-all referencing `
  --collect-all attrs `
  --collect-all rpds `
  @MiniCudaData `
  $Worker
if ($LASTEXITCODE -ne 0) {
  throw "PyInstaller failed with exit code $LASTEXITCODE"
}

& $Python (Join-Path $RepoRoot "scripts\engine-source-contract.py") `
  --engine-root (Join-Path $RepoRoot "engine") --worker-root (Join-Path $DistRoot "omni-engine")
if ($LASTEXITCODE -ne 0) {
  throw "Packaged worker source-contract verification failed with exit code $LASTEXITCODE"
}

& $Python (Join-Path $RepoRoot "scripts\build-mini-native-kernels.py") --verify-worker-root (Join-Path $DistRoot "omni-engine")
if ($LASTEXITCODE -ne 0) { throw "Packaged Mini LittleBit CPU kernel verification failed" }
& $Python $MiniCudaBuilder `
  --verify-worker-root (Join-Path $DistRoot "omni-engine") --staged-directory $MiniCudaStage @MiniCudaVerifyOptions
if ($LASTEXITCODE -ne 0) { throw "Packaged Mini CUDA artifact receipt verification failed" }

# Keep imageio-ffmpeg's BSD wrapper, but do not convey the separately licensed
# wheel-provided FFmpeg executable without complete corresponding source and
# build material. The verifier also rejects a binary moved elsewhere.
Get-ChildItem -LiteralPath (Join-Path $DistRoot "omni-engine") -Recurse -File |
  Where-Object {
    $_.FullName -match '[\\/]imageio_ffmpeg[\\/]binaries[\\/]' -and
    $_.Name -match '^ffmpeg(?:[-.]|$)' -and
    $_.Extension -notin @('.py', '.pyc', '.pyo', '.md', '.txt')
  } |
  ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }

& $Python (Join-Path $RepoRoot "scripts\build-basic-family-native-kernels.py") --verify-only --output-directory (Join-Path $DistRoot "omni-engine\_internal\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Packaged Basic CPU ABI3/4/5/6 verification failed" }
& $Python (Join-Path $RepoRoot "scripts\build-basic-vision-native-kernels.py") --verify-only --output-directory (Join-Path $DistRoot "omni-engine\_internal\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Packaged worker contains foreign Basic vision artifacts" }
& $Python (Join-Path $RepoRoot "scripts\build-basic-cpu-worker-kernel.py") --verify-only --output-directory (Join-Path $DistRoot "omni-engine\_internal\omni_core\native")
if ($LASTEXITCODE -ne 0) { throw "Packaged worker contains foreign Basic CPU worker artifacts" }

& node (Join-Path $RepoRoot "tests\checks\verify-packaged-compliance.mjs") `
  --repo-root $RepoRoot `
  --engine-dir (Join-Path $DistRoot "omni-engine")
if ($LASTEXITCODE -ne 0) {
  throw "Packaged worker compliance verification failed with exit code $LASTEXITCODE"
}

$Executable = Join-Path $DistRoot "omni-engine\\omni-engine.exe"
if (-not (Test-Path $Executable)) {
  throw "Engine packaging completed without producing $Executable"
}

& $Executable --check-cuda-package
if ($LASTEXITCODE -ne 0) { throw "Packaged CUDA PyTorch setup is missing or invalid." }

# Retain only the distributable. The PyInstaller analysis cache is
# reproducible and can otherwise exhaust the 14 GB native runner while
# electron-builder creates both NSIS and ZIP outputs.
if (Test-Path $WorkRoot) {
  Remove-Item -Recurse -Force $WorkRoot
}

Write-Host "Packaged OmniCortex worker: $Executable"
