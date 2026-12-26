"""No network, models or GPU required. Use real wheel validation with inert bytes."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[2] / "engine"
spec = importlib.util.spec_from_file_location("cuda_torch_runtime", ROOT / "cuda_torch_runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class CudaRuntimeTest(unittest.TestCase):
    def test_wheel_manifest_matches_reviewed_torch_locks(self):
        data = runtime.MANIFEST.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(data).hexdigest(), runtime.MANIFEST_SHA256)
        targets = json.loads(data)
        self.assertEqual(set(targets), {"linux-x64", "linux-arm64", "win32-x64", "win32-arm64"})
        for target, recipe in targets.items():
            wheels = recipe["wheels"]
            self.assertEqual(len(wheels), 19 if target.startswith("linux") else 1)
            for item in wheels:
                self.assertIn(runtime.urlsplit(item["url"]).netloc, runtime.HOSTS)
                self.assertEqual(len(bytes.fromhex(item["sha256"])), 32)
                self.assertGreater(item["bytes"], 0)
            if target.endswith("-x64"):
                os_name = "linux" if target.startswith("linux") else "windows"
                lock = (ROOT / "locks" / f"{os_name}-x86_64-cuda128-py311.lock").read_text()
                for wheel in wheels:
                    self.assertIn(wheel["sha256"], lock)

    def test_unsafe_wheel_never_escapes(self):
        with tempfile.TemporaryDirectory() as root:
            site = Path(root) / "site"
            site.mkdir()
            wheel = Path(root) / "bad.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("../foreign", "invalid")
            with self.assertRaises(ValueError):
                runtime.unpack(wheel, site)
            self.assertFalse((Path(root) / "foreign").exists())

    def test_pinned_download_rejects_wrong_bytes_then_publishes_once(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("torch/__init__.py", "# inert")
        data = payload.getvalue()
        item = dict(url="https://files.pythonhosted.org/fixture.whl", bytes=len(data), sha256="0" * 64)
        recipe = {"wheels": [item]}
        with tempfile.TemporaryDirectory() as root, patch.object(runtime, "plan", return_value=("linux-x64", recipe)), \
                patch.object(runtime, "driver_available", return_value=True), patch.object(runtime, "build_opener") as network, \
                patch.object(runtime, "check_and_import") as probe:
            def respond(*_args, **_kwargs):
                response = io.BytesIO(data)
                response.status = 200
                return response
            network.return_value.open.side_effect = respond
            reports = []
            def report(state, percent):
                reports.append(state)
            with self.assertRaisesRegex(ValueError, "integrity"):
                runtime.prepare(Path(root), report)
            self.assertEqual(list(Path(root).iterdir()), [])
            probe.assert_not_called()
            item["sha256"] = hashlib.sha256(data).hexdigest()
            runtime.prepare(Path(root), report)
            self.assertEqual(reports[-1], "ready")
            self.assertEqual((probe.call_args.args[0] / "torch" / "__init__.py").read_text(), "# inert")
            runtime.prepare(Path(root), report)
            self.assertEqual(network.call_count, 2)
            self.assertEqual(probe.call_count, 2)


if __name__ == "__main__":
    unittest.main()
