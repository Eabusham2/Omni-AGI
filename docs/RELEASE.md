# Stable releases

Omni AGI Studio releases are built from an immutable `vMAJOR.MINOR.PATCH` tag
whose value exactly matches `package.json`. The tagged commit must be contained
in `main`; release jobs deliberately reject tags cut from another branch.

## Required native artifacts

| Platform | Architectures | Formats | Worker |
| --- | --- | --- | --- |
| Windows | x64, ARM64 | NSIS, ZIP | native |
| macOS | Intel x64, Apple Silicon ARM64 | DMG, ZIP | native |
| Linux | x64, ARM64 | AppImage, DEB, tar.gz | native |
| Android | API 26+ | debug-signed APK, release unsigned APK | same desktop brain over the paired gateway |
| iOS/iPadOS | current Xcode device target | unsigned IPA | same desktop brain over the paired gateway |

Mobile marketing versions exactly match `package.json`. Android `versionCode`
and iOS `CURRENT_PROJECT_VERSION` share the stable numeric mapping
`MAJOR * 10000 + MINOR * 100 + PATCH`; release `3.0.0` uses build number
`30000` on both platforms.

Electron Builder uses target-native x64 suffixes on Linux: `x86_64` for
AppImage, `amd64` for DEB, and `x64` for tar.gz. The package smoke, upload
patterns, and release verifier share one naming helper so these are not
mistaken for missing artifacts.

The final publish gate replaces spaces in package filenames with periods before
writing release metadata or uploading assets. This matches GitHub's public
asset-name rules, so every entry in `SHA256SUMS.txt` and
`RELEASE-MANIFEST.json` is the exact downloadable filename.

Each native-host job checks Python syntax and focused Node/UI contract suites,
builds the Electron application and PyInstaller brain worker, verifies their
machine architectures, checks packaged-worker health without creating a brain,
and opens the packaged desktop shell without training. Neural learning,
retention, generated media, and installed-app restart remain separate live
acceptance gates; CI packaging success does not prove them. The macOS job
validates the DMG and extracts the ZIP. The Linux job independently extracts
the AppImage, DEB, and tarball and checks their desktop and worker machine
types. The Windows job expands the ZIP and silently installs NSIS before
checking both layouts. A workflow file or locally produced archive is not
release evidence by itself.

The full Node suite, Python neural suite, and 10k-row stress fixtures
remain available for manual or dedicated acceptance runs, but are not hosted
package-CI prerequisites. Package CI runs an explicit fast code, security,
release-integrity, and UI-contract selection on each desktop platform. This
is a documented coverage boundary, not a claim that large-scale training,
retention, or every application feature has passed live acceptance.

Before cutting a tag, run `npm run test:training:simulated` with `OMNI_PYTHON`
pointing to the release-lock Python environment. Its fixed Mini 0.10/0.30/0.55,
Basic, Standard and Ultra sweep has a 55-second total limit. It exercises real
initialization/task/progress orchestration, SQLite quota checks and simulated
save/retry/finishing-replay flows. Neural updates, residency observations and
origin ownership are simulated; it neither trains a model nor validates actual
private neural checkpoints, numerical learning or device performance.

The Android release job runs unit tests and a host-backed API 35 emulator test
that pairs, streams a visible chat turn, and streams a 2 MiB attachment. It
publishes the verified installable debug-signed APK and a separately named
unsigned release APK for custom signing. The iOS release job runs its native
unit/UI suite against the same gateway protocol and publishes an unsigned IPA
for inspection or later custom signing. The unsigned mobile packages are never
described as directly installable or signed. Both mobile jobs bind their
package hashes, variant, emulator evidence, and observed signing state into
records consumed by the final release verifier.

The six desktop labels are listed in GitHub's current
[hosted-runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
Each job records its actual platform and architecture in its package evidence.
Windows ARM64 uses a native Electron shell, CPython worker, packed CPU/Vulkan
libraries, and native RTX Spark CUDA sidecar by default. The ordinary Windows
and stable workflows call `scripts/prepare-windows-arm64-runtime.py` in the
same checked-out source job. `npm run package:win:arm64` selects this recipe
automatically when no explicit sealed-worker qualification input is supplied.

The recipe uses the exact upstream and build-tool wheel hashes in
`engine/locks/windows-arm64-candidate-*.lock`: native PyTorch, NumPy 2.4.6,
ijson 3.6.0, imageio-ffmpeg 0.8.2, and SoundFile 0.14.0 with ARM64 libsndfile.
It builds PyArrow 26.0.1 from the pinned Apache source archive with native
ARM64 MSVC, repairs the resulting wheel, and adds that wheel's actual SHA-256
to the resolved runtime lock. A private native Python environment freezes
the worker in a separate source snapshot; no x64 worker or DLL is substituted.
The imageio-ffmpeg wheel's FFmpeg executable remains excluded from packages.

Packaging rechecks the sealed worker/source inventories and ARM64 PE machine
types in both ZIP and NSIS layouts, plus the separately compiled native CUDA
and Vulkan files. Signing follows the normal Windows policy and does not
modify the sealed worker. The package record includes the dependency receipt
and resolved lock, which the final release verifier checks against the exact
tagged sources. Device-specific CUDA admission, exactness, and timing remain
runtime decisions rather than prerequisites for selecting the native worker.

The separate [Windows ARM64 qualification and reviewed-bundle handoff](v2/windows-arm64-native-qualification.md)
remains available. A registered, independently reviewed prebuilt bundle can
replace the same-source native build for its exact tag and commit. Its stricter
installed-codec and physical RTX Spark review requirements apply only to that
optional intake route. Missing registration selects the native source recipe,
not emulation; an explicitly selected invalid bundle still stops the release.

The Intel macOS runtime remains on PyTorch 2.2.2, the last native Intel wheel.
Transformers, Accelerate, Tokenizers, and the retired external-foundation loader
are not worker dependencies. Every desktop job runs `pip check`, imports the
native OmniCortex runtime against its pinned PyTorch/NumPy/safetensors stack,
and checks the packaged worker's health response without neural training.

Desktop worker packages use a reviewed CPython 3.11 patch and one target lock
from `engine/locks`. Linux x64/ARM64 uses 3.11.16; macOS Intel/Apple Silicon
and both Windows workers use 3.11.9,
the final macOS/Windows 3.11 binary published in setup-python's manifest. The
installer rejects a different patch release so the interpreter cannot drift.
Every runtime dependency, applicable transitive dependency, platform helper,
and PyInstaller is an exact version bound to the SHA-256 of one reviewed binary
wheel; unpinned source distributions are disabled. Windows ARM64's one
source-built PyArrow wheel is sealed by its recipe above. `scripts/install-engine-lock.py`
validates each target-specific closure, selects the lock from the interpreter's
actual OS and architecture, force-reinstalls only those hashed wheels, checks
the installed versions, and runs `pip check`. The ordinary engine build scripts
call that installer before PyInstaller; the ARM64 snapshot build instead verifies
its sealed native dependency receipt. `OMNI_SKIP_BUILD_DEPENDENCY_INSTALL=1` is
safe only after the same lock was provisioned: skip mode still rejects Python
versions or installed distributions that differ from it.

macOS Intel additionally pins NumPy 1.26.4 and PyArrow 17.0.0 because newer
reviewed releases no longer publish the required Intel CPython 3.11 wheel.
The default Linux and Windows locks select `2.10.0+cpu` from PyTorch's CPU
index; macOS locks select their native Torch wheels from PyPI. Hash checking
applies to both indexes.

The packed CPU library is compiled for the selected Python process. On Windows,
the builder discovers Visual Studio's C++ tools and initializes the matching
host and target, including native ARM64 for its source-build recipe. A separate stdlib-only
process loads the built library, verifies its ABI and required exports, and exits
before the library is adopted. The worker health check also verifies its packed
library. These checks do not create a brain or run neural training.

### Windows encoded microphone checks

Windows CI and stable-release jobs require
`python -I tests/checks/run-windows-live-audio-tests.py` after installing the CPU
worker lock. The synthetic WebM/Opus clip goes through a real fixture FFmpeg
and Win32 subprocess pipes; the test checks the full decoded PCM and tail,
exact codec reuse, deadline retirement, and refusal of incomplete input. A
skipped case fails the gate. The ARM64 job uses its native Python worker.
This check uses no brain, renderer, or microphone and does
not validate the packaged app or the provisioned production FFmpeg download.

Optional physical acceptance, on a Windows machine with an existing
audio-capable, disposable Connected Mini test instance and a consenting
operator. Neural capture updates the test instance.

1. In **Camera & screen**, choose **Microphone → Neural → Stream**, then press
   **Start** and grant access. Use a short, non-sensitive sound. If prompted,
   approve the app-managed verified codec; a PATH FFmpeg alone does not
   qualify this session. Wait for **Accepted** under **Quality, snapshots &
   activity** to increase while Chat is idle.
2. Without restarting capture, send an ordinary chat message and check that
   a complete clip pauses the active reply. Select **Resume** and verify that
   the same reply continues. A reply that finishes before a clip arrives is
   inconclusive.
3. Press **Stop** and confirm that the capture status turns off and Windows's
   microphone-use indicator clears. Record the app version, OS and worker
   architecture, and outcomes; do not retain or share audio.

### CUDA PyTorch in standard Windows and Linux desktop packages

Both worker builders include the CUDA bootstrap and SHA-256-pinned wheel inventory,
then run the frozen executable with `--check-cuda-package`. This checks the target
and manifest without needing a GPU, downloading libraries or running a model.
The self-contained CPU worker remains the first-run and offline fallback.
The complete upstream CUDA Torch wheel and Linux NVIDIA/Triton dependencies are
installed in a separate application cache on eligible NVIDIA hosts, not duplicated
inside each installer or published as oversized GitHub assets.

Windows x64 and Linux x64/ARM64 use Torch 2.10.0+cu128. The Windows ARM64 recipe
uses NVIDIA's native Torch 2.14.0+cu134 distribution and needs compatible vendor
libraries. When the driver identifies integrated CUDA memory, retain the direct
Mini route instead of treating shared memory as independent VRAM. Custom Python
environments and packaged-worker-only release checks do not trigger automatic setup.

### Mini CUDA in standard Windows and Linux desktop packages

The normal Windows x64 and Linux x64/ARM64 CI and stable-release jobs build a
small direct Mini CUDA library from the checked-in kernel using the [pinned
NVIDIA CUDA 12.8 Update 1 compiler and runtime archives](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json).
On Linux ARM64, the native Ubuntu runner uses NVIDIA's `linux-sbsa` archives.
For Windows ARM64, the same native ARM64 source job compiles the RTX Spark
sidecar with the hash-pinned native NVIDIA CUDA 13.4.3 components.
RTX Spark needs a compatible NVIDIA Windows driver.
The CUDA Runtime is linked into that library. The installer keeps the original
CPU Torch worker alongside the CUDA bootstrap; it does not install GPU drivers.
The package carries the same sealed library and manifest in the frozen and
source worker trees, plus the supplied NVIDIA license. The Windows ZIP and
NSIS install, and the Linux AppImage, DEB, and tarball, must all verify these
bytes before an official release can publish. macOS is unchanged.

End users do not build the kernel or install the CUDA Toolkit. This path is
only for Mini Chat projections: it runs beside CPU Torch, identifies the
NVIDIA device by CUDA UUID, and uses NVIDIA's driver-supplied NVML to measure
dedicated capacity. On Linux, explicitly driver-identified integrated devices
such as [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) use
measured host availability and a lease in the existing system RAM pool. On
[RTX Spark](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html),
Mini also checks the live WDDM local budget of the exact CUDA adapter and
charges it to the same host RAM pool. GPU execution needs a compatible driver,
admitted memory, and successful exactness and timing checks; otherwise Mini
keeps CPU execution. The CUDA 12.8 builds cover Pascal through Blackwell and
include a PTX fallback. The separate RTX Spark sidecar targets SM 12.1.
These are build targets, not physically validated devices:
artifact checks and worker-health smoke do not establish GPU correctness or speed.

### Mini Vulkan in standard Windows and Linux packages

Packaging installs build-time shader inputs and compiles the Mini Vulkan
bridge for the actual worker architecture. Smoke checks verify the exact
compiled bridge and shader in both the packaged source and frozen worker.
The Vulkan loader and GPU driver come from the host, not the installer.
Windows ARM64 uses its native worker and requires a driver that can load Vulkan
for that worker. A Vulkan implementation without a compatible compute queue
and measurable physical memory remains CPU-only for Mini.

### Optional developer CUDA-Torch worker

The standalone worker builders still default to CPU Torch. For a source build on
native Linux x86_64 or Windows x64, set `OMNI_ENGINE_BUILD_PROFILE=cuda128`
before invoking the existing worker builder. Use the same platform-specific
CPython patch as above, a separate Python environment, a CUDA 12.8 Toolkit
with `nvcc` and its host compiler, and the toolkit's normal build-time library
search path. The worker builders replace their repository-local `engine-dist`
and `.engine-build` directories as usual.

```sh
OMNI_ENGINE_BUILD_PROFILE=cuda128 OMNI_BUILD_PYTHON=python3.11 bash scripts/build-engine-posix.sh linux
```

```powershell
$env:OMNI_ENGINE_BUILD_PROFILE = "cuda128"
.\scripts\build-engine.ps1 -Python python
```

This selects the [official PyTorch CUDA 12.8 wheels](https://download.pytorch.org/whl/cu128/torch/)
for `torch==2.10.0+cu128`, with a separate hashed Windows lock and a hashed Linux
lock that also pins the NVIDIA/CUDA and Triton dependencies. A CUDA build needs
the real Mini kernel compiler output, the unchanged frozen artifact receipt,
and the CUDA Torch libraries; it cannot quietly produce a CPU worker. The same
profile must be used for any preprovisioned environment in dependency-skip mode
(`scripts/install-engine-lock.py --profile cuda128`). This multi-gigabyte profile
is distinct from the small direct sidecar staged into official desktop packages.

A built CUDA worker still needs a compatible NVIDIA driver/device and the
engine's normal live allocation, exactness, and timing checks. The developer
profile is not a redistribution review or hardware-validation result.

## Publication gate

Run `npm run verify:release` before creating a new tag, then
`npm run verify:release -- --tag v3.0.0` once that exact tag exists. Pushing
that tag starts `.github/workflows/release.yml`; it rebuilds every required
artifact rather than reusing an unverified local package. Publication stops if
one expected artifact is missing, duplicated, empty, has a hash that disagrees
with its smoke record, lacks passing smoke evidence, or if any unexpected file
is present. Each individual GitHub release asset must be under 2 GiB.
Publication waits for all six desktop architecture jobs plus the
Android and iOS emulator/package gates. Official GitHub actions are pinned to
reviewed commit SHAs and only the final publish job receives `contents: write`.

The publish job writes:

- `SHA256SUMS.txt`, covering every package and smoke record.
- `RELEASE-MANIFEST.json`, recording the product, version, tag, artifact count,
  names, byte sizes, SHA-256 values, native worker architectures, and observed
  signing/notarization state, including explicit mobile debug-signed and
  unsigned-signed-ready labels.

Version-specific public notes in `docs/releases/<tag>.md` accompany generated
GitHub notes. They describe source/package evidence separately from deferred
trained-native behavior. Private transcripts and local audit materials are not
release source or package assets.

Windows signing uses `WINDOWS_CSC_LINK` and
`WINDOWS_CSC_KEY_PASSWORD` when configured (forwarded to electron-builder as
`WIN_CSC_LINK` and `WIN_CSC_KEY_PASSWORD`). macOS signing uses
`MACOS_CSC_LINK` and `MACOS_CSC_KEY_PASSWORD`; electron-builder notarizes when
either `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID` or the
three App Store Connect API-key secrets are also configured. The
`APPLE_API_KEY` GitHub secret contains the raw or base64-encoded `.p8` private
key, not a runner-local path; the release job writes it to a mode-`0600`
temporary file, gives electron-builder that path, and removes the file when
packaging exits. Partial credential sets fail before packaging. Configured
signing is forced rather than silently falling back, and the smoke gate independently inspects
Authenticode signatures, macOS certificate authorities, and stapled
notarization tickets. Without those secrets, keychain discovery is disabled
and the same gates produce artifacts explicitly recorded as
`unsigned-signed-ready`; they must not be described as signed.

Windows ZIP and installed NSIS layouts also contain a portable-runtime receipt.
The release gate verifies the actual packaged ASAR hash, application version,
desktop/worker architectures and source commit. The source commit must match
the verified release commit in both layouts. These receipts describe the
packaged launcher; selected-instance transfer, destination reservation and
neural acceptance remain separate checks.

Commit verified release work to `main` and tag that exact commit before
publication. After the release is green and published, remove obsolete
branches and verify the final branch state. Branch deletion is a separate
repository-maintenance action and is never performed by a package job.
