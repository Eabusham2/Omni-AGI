"""Pinned CUDA Torch wheels for the normal frozen Windows/Linux worker.

Only the dedicated setup process downloads files. A neural worker can activate
one already-published, versioned runtime *before* its first import of torch.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
import zipfile


MANIFEST = Path(__file__).with_name("cuda-torch-wheels.json")
MANIFEST_SHA256 = "efa6d2a55699550f5a2cd792ea01735057f1850f0a04e15a19954284cd338384"
HOSTS = {"download-r2.pytorch.org", "files.pythonhosted.org", "pypi.nvidia.com"}
CHUNK = 1024 * 1024


def plan():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("CUDA manifest mismatch")
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}[platform.machine().lower()]
    target = sys.platform + "-" + arch
    if sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32:
        raise ValueError("CUDA requires the packaged CPython 3.11 worker")
    recipe = json.loads(raw)[target]
    return target, recipe


def driver_available():
    """No context, tensor allocation or CUDA toolkit needed to identify a candidate."""
    try:
        driver = (ctypes.WinDLL("nvcuda.dll", winmode=0x800) if sys.platform == "win32"
                  else ctypes.CDLL("libcuda.so.1"))
        count = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
            return False
        # CU_DEVICE_ATTRIBUTE_INTEGRATED (18). Do not turn unified memory
        # into a second RAM pool or replace the existing WDDM/Spark route.
        for ordinal in range(count.value):
            device, integrated = ctypes.c_int(), ctypes.c_int(-1)
            if (driver.cuDeviceGet(ctypes.byref(device), ordinal)
                    or driver.cuDeviceGetAttribute(ctypes.byref(integrated), 18, device)
                    or integrated.value != 0):
                return False
        return True
    except (OSError, AttributeError):
        return False


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def download(item, path, progress):
    url = urlsplit(item["url"])
    if (url.scheme != "https" or url.netloc not in HOSTS or not url.path.endswith(".whl")
            or url.query or url.fragment):
        raise ValueError("Unexpected CUDA package host")
    digest = hashlib.sha256()
    received = 0
    with build_opener(_NoRedirect()).open(item["url"], timeout=90) as response, path.open("xb") as out:
        if response.status != 200:
            raise ValueError("Incomplete CUDA response")
        while block := response.read(CHUNK):
            received += len(block)
            if received > item["bytes"]:
                raise ValueError("CUDA wheel exceeds pinned size")
            out.write(block)
            digest.update(block)
            progress(received)
    if received != item["bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("CUDA wheel failed integrity check")


def unpack(path, site):
    """Wheels are pinned binary distributions. Install no scripts or .pth hooks."""
    with zipfile.ZipFile(path) as wheel:
        required = sum(entry.file_size for entry in wheel.infolist())
        if required > 12 * 1024**3 or required + 128 * CHUNK > shutil.disk_usage(site).free:
            raise OSError("Insufficient space for CUDA files")
        for entry in wheel.infolist():
            parts = PurePosixPath(entry.filename).parts
            mode = entry.external_attr >> 16
            if (not parts or parts[0] == "/" or ".." in parts or "\\" in entry.filename or
                    ":" in entry.filename or stat.S_ISLNK(mode)):
                raise ValueError("Unsafe CUDA wheel path")
            if entry.is_dir():
                continue
            if parts[0].endswith(".data"):
                if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
                    continue
                parts = parts[2:]
            dest = site.joinpath(*parts)
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if dest.exists():
                # Several NVIDIA wheels provide the same namespace marker.
                if dest.name != "__init__.py" or entry.file_size > 65536 or dest.read_bytes() != wheel.read(entry):
                    raise ValueError("Conflicting CUDA packages")
                continue
            with wheel.open(entry) as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out, CHUNK)
            if mode & 0o111 and os.name != "nt":
                dest.chmod(0o700)


def check_and_import(site, recipe):
    if ("torch" in sys.modules or site.is_symlink() or not site.is_dir()
            or (site / "torch").is_symlink() or (site / "torch" / "__init__.py").is_symlink()):
        raise RuntimeError("CUDA must be loaded by a fresh worker")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(site))
    import torch
    if (Path(torch.__file__).resolve() != site / "torch" / "__init__.py"
            or torch.__version__ != recipe["torch"] or torch.version.cuda != recipe["cuda"]
            or not torch.cuda.is_available()):
        raise RuntimeError("CUDA Torch is not usable on this host")


def runtime_path(root, target):
    if not root.is_absolute() or root.is_symlink():
        raise ValueError("Expected an application-owned CUDA cache")
    return root.resolve() / (target + "-" + MANIFEST_SHA256[:16])


def activate(root):
    target, recipe = plan()
    path = runtime_path(root, target)
    if path.is_symlink() or (path / "ready").read_text(encoding="ascii") != MANIFEST_SHA256:
        raise ValueError("No verified CUDA runtime")
    check_and_import(path / "site", recipe)


def prepare(root, report):
    target, recipe = plan()
    if not driver_available():
        report("unavailable", 0)
        return
    path = runtime_path(root, target)
    if path.exists():
        activate(root)
        report("ready", 100)
        return
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    total = sum(item["bytes"] for item in recipe["wheels"])
    # One compressed wheel at a time. Recheck its actual expanded size before extraction.
    if shutil.disk_usage(root).free < 2 * total + 512 * CHUNK:
        raise OSError("Insufficient space to install CUDA PyTorch")
    with tempfile.TemporaryDirectory(dir=root, prefix=".install-") as temp:
        stage = Path(temp) / "runtime"
        site = stage / "site"
        site.mkdir(parents=True, mode=0o700)
        wheel = Path(temp) / "download.whl"
        done = 0
        for item in recipe["wheels"]:
            download(item, wheel, lambda n: report("downloading", (done + n) * 100 // total))
            unpack(wheel, site)
            wheel.unlink()
            done += item["bytes"]
        if not (site / "torch" / "__init__.py").is_file():
            raise ValueError("CUDA Torch package is incomplete")
        # Publish all verified wheel bytes atomically. DLLs may lock their
        # containing directory on Windows, so probe after the final rename.
        (stage / "ready").write_text(MANIFEST_SHA256, encoding="ascii")
        try:
            stage.rename(path)
        except OSError:
            if not path.is_dir():
                raise
    report("checking", 100)
    activate(root)
    report("ready", 100)


def setup_main(root):
    last = None

    def report(state, percent):
        nonlocal last
        if (state, percent) != last:
            print(json.dumps({"state": state, "percent": percent}), flush=True)
            last = (state, percent)

    try:
        prepare(Path(root), report)
    except Exception as error:
        report("space" if isinstance(error, OSError) and (error.errno == 28 or "Insufficient space" in str(error))
               else "failed", 0)
        print("CUDA setup:", type(error).__name__, str(error)[:400], file=sys.stderr)
        return 1
    return 0
