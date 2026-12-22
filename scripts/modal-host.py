"""Launch a time-limited Modal GPU host. Only the selected Linux package is uploaded."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit


PORT = 7821
GPUS = ("L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200")
PRODUCTS = ("omni-agi-studio", "mangum-si")

# The desktop gateway remains on 127.0.0.1. The encrypted tunnel terminates
# at a streaming reverse proxy, not at an unauthenticated worker endpoint.
PROXY = """
worker_processes 1;
pid /tmp/host-proxy.pid;
error_log stderr warn;
events { worker_connections 512; }
http {
  access_log off;
  client_body_temp_path /tmp/host-body;
  proxy_temp_path /tmp/host-proxy;
  fastcgi_temp_path /tmp/host-fastcgi;
  uwsgi_temp_path /tmp/host-uwsgi;
  scgi_temp_path /tmp/host-scgi;
  server {
    listen 7821;
    client_max_body_size 0;
    location /v1/ {
      proxy_pass http://127.0.0.1:7820;
      proxy_set_header Host 127.0.0.1:7820;
      proxy_set_header Authorization $http_authorization;
      proxy_http_version 1.1;
      proxy_set_header Connection "";
      proxy_buffering off;
      proxy_request_buffering off;
      proxy_next_upstream off;
      proxy_read_timeout 24h;
      proxy_send_timeout 24h;
    }
    location / { return 404; }
  }
}
"""

BOOT = r"""
import os, pwd, subprocess, sys
from pathlib import Path
account = pwd.getpwnam("studio")
os.initgroups(account.pw_name, account.pw_gid)
os.setgid(account.pw_gid)
os.setuid(account.pw_uid)
os.umask(0o077)
os.chdir(account.pw_dir)
os.environ.update(HOME=account.pw_dir, USER="studio", LOGNAME="studio")
token = os.environ.pop("STUDIO_SESSION_TOKEN")
key = Path("/home/studio/host-token")
with key.open("x") as out:
    out.write(token)
os.environ.update(OMNI_REMOTE_HOST="1", OMNI_REMOTE_HOST_PORT="7820", OMNI_REMOTE_HOST_TOKEN_FILE=str(key))
executables = list(Path("/opt").glob("*/" + sys.argv[1]))
if len(executables) != 1:
    raise SystemExit("Expected one installed Studio executable")
Path("proxy.conf").write_text(sys.argv[2])
proxy = subprocess.Popen(["/usr/sbin/nginx", "-e", "stderr", "-c", "/home/studio/proxy.conf", "-g", "daemon off;"])
app = subprocess.Popen(["xvfb-run", "-a", "dbus-run-session", "--", str(executables[0]), "--disable-dev-shm-usage"])
os.wait()
raise SystemExit("Studio or its proxy exited")
"""


def endpoint_for(sandbox):
    url = sandbox.tunnels(timeout=90)[PORT].url
    parsed = urlsplit(url)
    if (not re.fullmatch(r"https://(?:[a-z0-9-]+\.)+modal\.host(?::443)?/?", url, re.I)
            or not parsed.hostname):
        raise ValueError("Unexpected Modal tunnel")
    return "https://" + parsed.hostname


def image_for(modal, package, product, version):
    path = Path(package)
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".deb":
        raise ValueError("Choose a regular Linux amd64 Debian package")
    if product not in PRODUCTS or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Invalid product or version")
    return (modal.Image.from_registry("ubuntu:24.04", add_python="3.11")
            .apt_install("python3", "xvfb", "xauth", "dbus-x11", "nginx", "libsecret-1-0",
                         "libnss3", "libgbm1", "libxss1", "libasound2t64", "libx11-xcb1",
                         "libnotify4", "libxtst6", "libdrm2", "libvulkan1",
                         "fonts-liberation", "ca-certificates")
            .add_local_file(str(path.resolve()), "/tmp/studio.deb", copy=True)
            .run_commands(
                'test "$(dpkg-deb -f /tmp/studio.deb Architecture)" = amd64',
                f'test "$(dpkg-deb -f /tmp/studio.deb Package)" = {product}',
                f'test "$(dpkg-deb -f /tmp/studio.deb Version)" = {version}',
                "apt-get update",
                "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /tmp/studio.deb",
                "useradd --create-home --shell /bin/bash studio"))


def await_host(sandbox, endpoint, token, version):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and sandbox.poll() is None:
        connection = http.client.HTTPSConnection(urlsplit(endpoint).hostname, timeout=5)
        try:
            connection.request("GET", "/v1/health", headers={"Authorization": "Bearer " + token})
            response = connection.getresponse()
            if response.status == 200:
                health = json.loads(response.read(65536))
                if (health.get("format") != "omni-full-host" or health.get("protocolVersion") != 1
                        or health.get("appVersion") != version):
                    raise RuntimeError("Incompatible remote host")
                return
            if response.status in (401, 403):
                raise RuntimeError("Remote host refused authentication")
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(1)
    raise RuntimeError("Modal host failed to become ready")


def session(modal, args, token):
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        raise ValueError("Invalid session credential")
    app_name = args.product + "-gpu-host"
    name = "studio-" + hashlib.sha256(token.encode()).hexdigest()[:32]
    if args.stop:
        sandbox = modal.Sandbox.from_name(app_name, name)
        if endpoint_for(sandbox) != args.stop:
            raise ValueError("Refusing to stop a different session")
        sandbox.terminate(wait=True)
        return {"stopped": True}
    image = image_for(modal, args.package, args.product, args.version)
    app = modal.App.lookup(app_name, create_if_missing=True)
    sandbox = modal.Sandbox.create(
        "/usr/bin/python3", "-c", BOOT, args.product, PROXY, app=app, image=image, name=name,
        gpu=args.gpu, cpu=2, memory=args.ram * 1024, timeout=args.minutes * 60,
        encrypted_ports=[PORT], secrets=[modal.Secret.from_dict({"STUDIO_SESSION_TOKEN": token})])
    try:
        endpoint = endpoint_for(sandbox)
        await_host(sandbox, endpoint, token, args.version)
        return {"endpoint": endpoint, "id": sandbox.object_id}
    except BaseException:
        sandbox.terminate(wait=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True, choices=PRODUCTS)
    parser.add_argument("--version", required=True)
    parser.add_argument("--gpu", choices=GPUS, default="L4")
    parser.add_argument("--minutes", type=int, choices=(15, 30, 60, 120, 240, 480, 720, 1440), default=60)
    parser.add_argument("--ram", type=int, choices=(8, 16, 32, 64, 128), default=16)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--package")
    actions.add_argument("--stop")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.apply:
        print("Plan only: stop session" if args.stop else
              f"Plan only: {args.product} {args.version}, {args.gpu}, {args.ram} GiB, {args.minutes} minutes")
        return
    try:
        import modal
    except ImportError:
        sys.exit(3)
    try:
        response = session(modal, args, sys.stdin.readline(128).strip())
        print(json.dumps(response), flush=True)
    except Exception:
        # SDK errors can contain credentials or local paths. Never echo them.
        sys.exit(4)


if __name__ == "__main__":
    main()
