"""Exercise the actual launcher without network access, credentials, or GPU charges."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location("modal_host", Path(__file__).resolve().parents[2] / "scripts/modal-host.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class ModalHostTest(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.args = SimpleNamespace(product="omni-agi-studio", version="3.0.8", gpu="L4", minutes=60,
                                    ram=16, stop=None, package="package.deb")
        self.token = "a" * 43
        self.url = "https://session.w.modal.host"
        self.sandbox = self.sdk.Sandbox.create.return_value
        self.sandbox.object_id = "sb-example"
        self.sandbox.tunnels.return_value = {7821: SimpleNamespace(url=self.url)}
        self.sdk.Sandbox.from_name.return_value = self.sandbox

    def test_launch_and_stop_same_session(self):
        compile(host.BOOT, "sandbox-entrypoint", "exec")
        with patch.object(host, "image_for"), patch.object(host, "await_host") as ready:
            result = host.session(self.sdk, self.args, self.token)
        ready.assert_called_once_with(self.sandbox, self.url, self.token, self.args.version)
        self.assertEqual(result, {"id": "sb-example", "endpoint": self.url})
        command, options = self.sdk.Sandbox.create.call_args
        self.assertNotIn(self.token, " ".join(command))
        self.sdk.Secret.from_dict.assert_called_once_with({"STUDIO_SESSION_TOKEN": self.token})
        self.assertEqual((options["gpu"], options["memory"], options["timeout"]), ("L4", 16384, 3600))
        self.assertEqual(options["encrypted_ports"], [7821])
        self.args.stop = self.url
        self.assertEqual(host.session(self.sdk, self.args, self.token), {"stopped": True})
        self.sdk.Sandbox.from_name.assert_called_once_with("omni-agi-studio-gpu-host", options["name"])
        self.sandbox.terminate.assert_called_once_with(wait=True)

    def test_no_cross_session_stop(self):
        self.args.stop = "https://other.w.modal.host"
        with self.assertRaises(ValueError):
            host.session(self.sdk, self.args, self.token)
        self.sandbox.terminate.assert_not_called()

    def test_failed_handshake_stops_new_session(self):
        self.args.product = "mangum-si"
        self.sandbox.poll.return_value = None
        with patch.object(host, "image_for"), patch.object(host.http.client, "HTTPSConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"format":"omni-full-host","protocolVersion":1,"appVersion":"wrong"}'
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                host.session(self.sdk, self.args, self.token)
            conn.return_value.request.assert_called_once_with("GET", "/v1/health",
                                                             headers={"Authorization": "Bearer " + self.token})
        self.sandbox.terminate.assert_called_once_with(wait=True)


if __name__ == "__main__":
    unittest.main()
