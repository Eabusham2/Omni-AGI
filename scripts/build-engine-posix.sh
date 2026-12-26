#!/usr/bin/env bash
set -euo pipefail

EXPECTED_PLATFORM="${1:-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKER="${REPO_ROOT}/engine/worker.py"
DIST_ROOT="${REPO_ROOT}/engine-dist"
WORK_ROOT="${REPO_ROOT}/.engine-build"
PYTHON_BIN="${OMNI_BUILD_PYTHON:-python3}"
LOCK_INSTALLER="${REPO_ROOT}/scripts/install-engine-lock.py"
MINI_CUDA_BUILDER="${REPO_ROOT}/scripts/build-mini-cuda-kernel.py"
ENGINE_BUILD_PROFILE="${OMNI_ENGINE_BUILD_PROFILE:-default}"

case "$(uname -s)" in
  Darwin) HOST_PLATFORM="mac" ;;
  Linux) HOST_PLATFORM="linux" ;;
  *)
    echo "The POSIX worker builder supports macOS and Linux hosts." >&2
    exit 2
    ;;
esac

if [[ -n "${EXPECTED_PLATFORM}" && "${EXPECTED_PLATFORM}" != "${HOST_PLATFORM}" ]]; then
  echo "Requested ${EXPECTED_PLATFORM} worker build on ${HOST_PLATFORM}." >&2
  exit 2
fi

if [[ ! -f "${WORKER}" ]]; then
  echo "OmniCortex worker not found at ${WORKER}" >&2
  exit 2
fi

if [[ ! -f "${LOCK_INSTALLER}" ]]; then
  echo "Engine dependency lock installer not found at ${LOCK_INSTALLER}" >&2
  exit 2
fi

case "${ENGINE_BUILD_PROFILE}" in
  default) ;;
  cuda128)
    if [[ "${HOST_PLATFORM}" != "linux" || "$(uname -m)" != "x86_64" ]]; then
      echo "The cuda128 worker build requires a native Linux x86_64 host." >&2
      exit 2
    fi
    "${PYTHON_BIN}" "${MINI_CUDA_BUILDER}" --check-toolkit 12.8
    ;;
  *)
    echo "OMNI_ENGINE_BUILD_PROFILE must be default or cuda128." >&2
    exit 2
    ;;
esac

if [[ "${OMNI_SKIP_BUILD_DEPENDENCY_INSTALL:-0}" == "1" ]]; then
  "${PYTHON_BIN}" "${LOCK_INSTALLER}" --profile "${ENGINE_BUILD_PROFILE}" --verify-only || {
    echo "The existing Python environment does not match the reviewed engine release lock." >&2
    exit 1
  }
else
  "${PYTHON_BIN}" "${LOCK_INSTALLER}" --profile "${ENGINE_BUILD_PROFILE}"
fi

# These are fixed, repository-local build directories rather than user paths.
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-native-kernels.py"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-ultra-native-kernels.py"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-family-native-kernels.py" \
  --output-directory "${REPO_ROOT}/engine/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-vision-native-kernels.py" \
  --output-directory "${REPO_ROOT}/engine/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-cpu-worker-kernel.py" --engine-build \
  --output-directory "${REPO_ROOT}/engine/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-mini-native-kernels.py" \
  --output-directory "${REPO_ROOT}/engine/omni_core/native" --include-intel-metal
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-standard-cpu-swiglu-kernel.py" \
  --output-directory "${REPO_ROOT}/engine/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-packed-device-kernels.py" --if-available
if [[ "${HOST_PLATFORM}" == "linux" && "${GITHUB_ACTIONS:-}" == "true" ]]; then
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-packed-vulkan-kernels.py"
else
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-packed-vulkan-kernels.py" --if-available
fi
rm -rf -- "${DIST_ROOT}" "${WORK_ROOT}"
MINI_CUDA_STAGE="${WORK_ROOT}/mini-cuda-artifact"
if [[ "${ENGINE_BUILD_PROFILE}" == "cuda128" ]]; then
  "${PYTHON_BIN}" "${MINI_CUDA_BUILDER}" --require-toolkit 12.8 --output-directory "${MINI_CUDA_STAGE}"
fi

COPY_MODULE="$("${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-native-draft-copy.py" \
  --output "${WORK_ROOT}/native-modules/_native_draft_copy.so")"
ZIG_PCM24_MODULE="$("${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-native-zig-pcm24.py" \
  --output "${WORK_ROOT}/native-modules/_native_zig_pcm24.so")"
COLUMN_BATCH_MODULE="$("${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-standard-column-batch.py" \
  --output "${WORK_ROOT}/native-modules/_standard_column_batch.so")"
TILED_I8_MODULE="$("${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-standard-cpu-tiled-i8-kernel.py" \
  --output "${WORK_ROOT}/native-modules/omni_standard_cpu_tiled_i8.dylib")"
set --
if [[ "${ENGINE_BUILD_PROFILE}" == "cuda128" ]]; then
  # Preserve the exact compiler bytes for the worker's runtime receipt.
  set -- "$@" --add-data "${MINI_CUDA_STAGE}:omni_core/native"
fi
if [[ -n "${COPY_MODULE}" ]]; then
  set -- "$@" --add-binary "${COPY_MODULE}:omni_core"
fi
if [[ -n "${ZIG_PCM24_MODULE}" ]]; then
  set -- "$@" --add-binary "${ZIG_PCM24_MODULE}:omni_core" \
    --add-data "${WORK_ROOT}/native-modules/_native_zig_pcm24.json:omni_core"
fi
if [[ -n "${COLUMN_BATCH_MODULE}" ]]; then
  set -- "$@" --add-binary "${COLUMN_BATCH_MODULE}:omni_core"
fi
if [[ -n "${TILED_I8_MODULE}" ]]; then
  set -- "$@" --add-binary "${TILED_I8_MODULE}:omni_core"
fi

"${PYTHON_BIN}" -m PyInstaller \
  --noconfirm \
  --clean \
  --onedir \
  --name omni-engine \
  --distpath "${DIST_ROOT}" \
  --workpath "${WORK_ROOT}" \
  --specpath "${WORK_ROOT}" \
  --paths "${REPO_ROOT}/engine" \
  --additional-hooks-dir "${REPO_ROOT}/scripts/pyinstaller-hooks" \
  --add-data "${REPO_ROOT}/engine/omni_core/native:omni_core/native" \
  --add-data "${REPO_ROOT}/engine/omni_core/kernels:omni_core/kernels" \
  --add-data "${REPO_ROOT}/engine/omni_core/metal_compile_mode.py:omni_core" \
  --add-data "${REPO_ROOT}/engine/cache_auth_bootstrap.py:." \
  --add-data "${REPO_ROOT}/engine/cuda-torch-wheels.json:." \
  --add-data "${REPO_ROOT}/engine/omni_core/persistent_cache_auth.py:omni_core" \
  --add-data "${REPO_ROOT}/engine/omni_core/authenticated_prefix_index.py:omni_core" \
  --add-data "${REPO_ROOT}/engine/omni_core/ultra_workstation_readiness.json:omni_core" \
  --add-data "${REPO_ROOT}/engine/omni_core/standard_readiness.json:omni_core" \
  --add-data "${REPO_ROOT}/engine/omni_core/basic_readiness.json:omni_core" \
  --collect-all torch \
  --collect-all safetensors \
  --collect-all imageio_ffmpeg \
  --collect-all soundfile \
  --collect-all jsonschema \
  --collect-all jsonschema_specifications \
  --collect-all referencing \
  --collect-all attrs \
  --collect-all rpds \
  "$@" \
  "${WORKER}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/engine-source-contract.py" \
  --engine-root "${REPO_ROOT}/engine" --worker-root "${DIST_ROOT}/omni-engine"

# Mach-O relocation/signing changes final bytes after the compiler manifest.
# Reseal only if its compiled machine payload, source and architecture agree;
# runtime still verifies the exact complete packaged file hash.
if [[ "${HOST_PLATFORM}" == "mac" ]]; then
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/finalize-native-kernel-manifest.py" \
    --worker-root "${DIST_ROOT}/omni-engine"
fi
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-mini-native-kernels.py" \
  --verify-worker-root "${DIST_ROOT}/omni-engine"
if [[ "${ENGINE_BUILD_PROFILE}" == "cuda128" ]]; then
  "${PYTHON_BIN}" "${MINI_CUDA_BUILDER}" --require-toolkit 12.8 \
    --verify-worker-root "${DIST_ROOT}/omni-engine" --staged-directory "${MINI_CUDA_STAGE}"
else
  "${PYTHON_BIN}" "${MINI_CUDA_BUILDER}" --expect-absent \
    --verify-worker-root "${DIST_ROOT}/omni-engine" --staged-directory "${MINI_CUDA_STAGE}"
fi
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-standard-cpu-swiglu-kernel.py" --verify-if-present \
  --output-directory "${DIST_ROOT}/omni-engine/_internal/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-family-native-kernels.py" --verify-only \
  --output-directory "${DIST_ROOT}/omni-engine/_internal/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-vision-native-kernels.py" --verify-only \
  --output-directory "${DIST_ROOT}/omni-engine/_internal/omni_core/native"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/build-basic-cpu-worker-kernel.py" --verify-only \
  --output-directory "${DIST_ROOT}/omni-engine/_internal/omni_core/native"

# Keep imageio-ffmpeg's BSD wrapper, but do not convey the separately licensed
# wheel-provided FFmpeg executable without complete corresponding source and
# build material. Fail closed if PyInstaller placed another FFmpeg executable
# anywhere in the worker distribution.
while IFS= read -r -d '' PACKAGED_FFMPEG; do
  rm -f -- "${PACKAGED_FFMPEG}"
done < <(
  find "${DIST_ROOT}/omni-engine" -type f \
    -path '*/imageio_ffmpeg/binaries/ffmpeg*' \
    ! -name '*.py' ! -name '*.pyc' ! -name '*.pyo' \
    ! -name '*.md' ! -name '*.txt' -print0
)
node "${REPO_ROOT}/tests/checks/verify-packaged-compliance.mjs" \
  --repo-root "${REPO_ROOT}" \
  --engine-dir "${DIST_ROOT}/omni-engine"

EXECUTABLE="${DIST_ROOT}/omni-engine/omni-engine"
if [[ ! -x "${EXECUTABLE}" ]]; then
  echo "Engine packaging completed without producing executable ${EXECUTABLE}" >&2
  exit 1
fi

if [[ "${HOST_PLATFORM}" == "linux" ]]; then
  "${EXECUTABLE}" --check-cuda-package
fi

# PyInstaller's analysis cache can be larger than the worker itself. Native
# GitHub runners only provide 14 GB of storage, so retain the distributable and
# remove the reproducible intermediate directory before electron-builder makes
# three Linux artifacts or two macOS artifacts.
rm -rf -- "${WORK_ROOT}"

echo "Packaged OmniCortex worker: ${EXECUTABLE}"
