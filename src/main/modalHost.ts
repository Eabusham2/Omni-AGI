import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import { isAbsolute } from "node:path";
import { isModalTunnel, MODAL_GPUS, MODAL_MINUTES, MODAL_RAM_GIB, type ModalHostRequest,
  type RemoteHostProfile, type RemoteHostSaveRequest } from "../shared/remoteHosting";

export function checkedModalRequest(value: ModalHostRequest): ModalHostRequest {
  if (!value || Object.keys(value).sort().join(",") !== "gpu,minutes,ram" ||
      !MODAL_GPUS.some(gpu => gpu === value.gpu) || !MODAL_RAM_GIB.some(ram => ram === value.ram) ||
      !MODAL_MINUTES.some(minutes => minutes === value.minutes)) throw new Error("Invalid Modal rental settings.");
  return { gpu: value.gpu, ram: value.ram, minutes: value.minutes };
}

type Runner = (args: string[], token: string) => Promise<{ endpoint?: string; id?: string; stopped?: boolean }>;

/** Local SDK only. No shell, user-supplied commands, CLI secrets, or raw child output in IPC errors. */
export function modalRunner(helper: string, product: string, version: string): Runner {
  return (args, token) => new Promise((resolve, reject) => {
    const configured = process.env.OMNI_MODAL_PYTHON;
    if (configured && !isAbsolute(configured)) throw new Error("OMNI_MODAL_PYTHON must be an absolute path.");
    const python = configured || (process.platform === "win32" ? "python.exe" : "python3");
    const child = execFile(python, ["-I", helper, "--apply", "--product", product, "--version", version, ...args],
      { encoding: "utf8", windowsHide: true, maxBuffer: 1024 * 1024, timeout: 20 * 60_000 },
      (error, output) => {
        if (error) {
          reject(new Error(error.code === 3 || error.code === "ENOENT"
            ? "Install the Modal Python SDK and run modal setup first."
            : "Modal did not confirm the operation. Check your Modal dashboard before retrying."));
          return;
        }
        try { resolve(JSON.parse(output.trim().split("\n").at(-1)!)); }
        catch { reject(new Error("Modal did not return a valid session receipt. Check your dashboard.")); }
      });
    child.stdin?.on("error", () => {}).end(token + "\n");
  });
}

export async function startModalHost(request: ModalHostRequest, packagePath: string, run: Runner,
  save: (profile: RemoteHostSaveRequest) => Promise<RemoteHostProfile>): Promise<RemoteHostProfile> {
  const { gpu, minutes, ram } = checkedModalRequest(request);
  if (!isAbsolute(packagePath) || !/\.deb$/i.test(packagePath)) throw new Error("Choose a Linux amd64 .deb package.");
  const token = randomBytes(32).toString("base64url");
  const result = await run(["--package", packagePath, "--gpu", gpu, "--minutes", String(minutes), "--ram", String(ram)], token);
  const endpoint = result?.endpoint;
  if (typeof endpoint !== "string" || !isModalTunnel(endpoint)) throw new Error("Invalid Modal endpoint. Check your dashboard.");
  try {
    const id = result.id;
    if (typeof id !== "string" || !/^sb-[a-zA-Z0-9_-]{1,90}$/.test(id)) throw new Error("Invalid Modal session.");
    return await save({ name: `Modal ${gpu} · ${id}`, endpoint, token });
  } catch {
    await stopModalHost({ endpoint, token }, run);
    throw new Error("The server profile could not be saved. The new Modal session was stopped.");
  }
}

export async function stopModalHost(host: { endpoint: string; token: string }, run: Runner): Promise<void> {
  if (!isModalTunnel(host.endpoint) || !/^[A-Za-z0-9_-]{43}$/.test(host.token))
    throw new Error("This is not a managed Modal session.");
  if ((await run(["--stop", host.endpoint], host.token))?.stopped !== true)
    throw new Error("Stop was not confirmed. Check your Modal dashboard.");
}
