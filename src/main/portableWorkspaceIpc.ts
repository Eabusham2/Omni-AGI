import { checkedPortablePresentation, type PortableWorkspaceCreateResult } from "../shared/portableWorkspace";
import { checkedIncludeRawHistory } from "../shared/brainExportDisclosure";
import type { BrainStorageOperationHooks, BrainStorageOperationSession } from "./brainStorageOperations";
import type { PortableWorkspaceService, VerifiedPortableRuntime } from "./portableWorkspaceService";

export type WithVerifiedPortableRuntime = (version: string, operation: BrainStorageOperationHooks,
  use: (selection: { runtimeDirectory: string; verifiedRuntime: VerifiedPortableRuntime }) => Promise<PortableWorkspaceCreateResult>
) => Promise<PortableWorkspaceCreateResult>;

interface PortableCreateHost {
  portable: Pick<PortableWorkspaceService, "create">;
  brain(brainId: string): Promise<{ id: string; name: string }>;
  confirm(name: string, updateVersion: string | undefined, includeRawHistory: boolean): Promise<boolean>;
  chooseRuntime(): Promise<string | null>;
  withVerifiedRuntime?: WithVerifiedPortableRuntime;
  chooseDestination(name: string, updateVersion?: string): Promise<string | null>;
  session(requestId: string, brainId: string): Pick<BrainStorageOperationSession, "hooks" | "complete" | "fail">;
  finish(requestId: string): void;
}
function identity(value: unknown): string {
  if (typeof value !== "string" || /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.exec(value)?.[0] !== value) throw new Error("Invalid portable instance/request identity.");
  return value;
}

/** Renderer supplies only typed intent. Native dialogs own both filesystem paths. */
export async function createPortableWorkspaceFromIntent(host: PortableCreateHost, input: unknown): Promise<PortableWorkspaceCreateResult | null> {
  const keys = input && typeof input === "object" && !Array.isArray(input) ? Object.keys(input) : [];
  const required = ["brainId", "presentation", "requestId"];
  if (required.some(key => !keys.includes(key)) || keys.some(key => !required.includes(key) && key !== "includeRawHistory" && key !== "updateVersion"))
    throw new Error("Portable creation accepts only a selected instance, request ID, ordinary presentation settings, a raw history choice and an optional verified update version.");
  const row = input as Record<string, unknown>, brainId = identity(row.brainId), requestId = identity(row.requestId);
  const includeRawHistory = checkedIncludeRawHistory(row.includeRawHistory);
  const presentation = checkedPortablePresentation(row.presentation);
  const withUpdate = keys.includes("updateVersion");
  const updateVersion = withUpdate ? row.updateVersion : undefined;
  if (withUpdate && (typeof updateVersion !== "string" || /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$/.exec(updateVersion)?.[0] !== updateVersion ||
      !host.withVerifiedRuntime)) throw new Error("Select an exact verified update from this desktop.");
  const version = updateVersion as string | undefined;
  const brain = await host.brain(brainId);
  if (brain.id !== brainId) throw new Error("Portable source belongs to another instance.");
  if (!await host.confirm(brain.name, version, includeRawHistory)) return null;
  const runtimeDirectory = version ? undefined : await host.chooseRuntime();
  if (!version && !runtimeDirectory) return null;
  const destination = await host.chooseDestination(brain.name, version); if (!destination) return null;
  const session = host.session(requestId, brainId);
  try {
    const create = (runtime: { runtimeDirectory: string; verifiedRuntime?: VerifiedPortableRuntime }) =>
      host.portable.create({ brainId, requestId, presentation, ...runtime, destination }, { ...session.hooks, includeRawHistory });
    const result = version ? await host.withVerifiedRuntime!(version, session.hooks, create) : await create({ runtimeDirectory: runtimeDirectory! });
    session.complete(); return result;
  } catch (error) { session.fail(error); throw error; }
  finally { host.finish(requestId); }
}
