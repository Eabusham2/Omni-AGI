import type { BrainService } from "./brainService";
import type { PluginService } from "./pluginService";
import type { PluginRuntimeService } from "./pluginRuntimeService";
import type { PluginRuntimeSession, PluginRuntimeToolDefinition } from "../shared/pluginRuntime";
import type { ToolPermissionLevel } from "../shared/types";
import { pluginToolId } from "../shared/plugins";
import { runtimeHash, runtimeJson } from "./pluginRuntimeValidation";

interface InheritancePorts {
  service: Pick<BrainService, "listToolPermissions" | "reconcileToolPermissionCeiling">;
  plugins: Pick<PluginService, "list" | "instance" | "package">;
  runtime: Pick<PluginRuntimeService, "list" | "activate" | "stop" | "describeTool">;
}
const rank: Record<ToolPermissionLevel, number> = { off: 0, ask: 1, auto: 2, full: 3 };

export function inheritedRuntimeToolId(brainId: string, session: Pick<PluginRuntimeSession, "pluginId" | "moduleId" | "contentSha256">,
  definition: PluginRuntimeToolDefinition): string {
  return `extension.${runtimeHash(runtimeJson({ brainId, pluginId: session.pluginId, moduleId: session.moduleId,
    contentSha256: session.contentSha256, definition }))}`;
}

/** Recreate callable modules under the child's existing RCC; never copy a live
 * process, approval token or parent-scoped dynamic-tool identity. */
export async function prepareInheritedPluginRuntimeTools(ports: InheritancePorts, childId: string, parentId: string,
  signal: AbortSignal, requireCurrent: () => Promise<void> = async () => undefined,
  inheritedTool?: (toolId: string, parentToolId: string, session: PluginRuntimeSession) => void): Promise<void> {
  if (childId === parentId) throw new Error("Plugin agent preparation requires a distinct parent and child.");
  const current = async () => { signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted(); };
  const sessions = async (brainId: string): Promise<PluginRuntimeSession[]> => {
    const result: PluginRuntimeSession[] = [], seen = new Set<number>(); let afterRowid: number | undefined;
    do {
      await current(); const page = await ports.runtime.list(brainId, { ...(afterRowid === undefined ? {} : { afterRowid }), maxBytes: 262144 });
      await current(); result.push(...page.sessions); afterRowid = page.nextRowid;
      if (afterRowid !== undefined && seen.has(afterRowid)) throw new Error("Plugin runtime metadata repeated a pagination cursor.");
      if (afterRowid !== undefined) seen.add(afterRowid);
    } while (afterRowid !== undefined);
    return result;
  };
  await current();
  const parentSessions = (await sessions(parentId)).filter(session => session.brainId === parentId && session.state === "active" && !session.purpose);
  if (!parentSessions.length) return;
  const prior = new Set((await sessions(childId)).map(session => session.sessionId)), started: string[] = [];
  try {
    for (const session of parentSessions) {
      await current();
      const selected = async () => {
        const entry = (await ports.plugins.list()).find(entry => entry.pluginId === session.pluginId);
        const parent = await ports.plugins.instance(parentId, session.pluginId), child = await ports.plugins.instance(childId, session.pluginId);
        await current();
        if (!entry?.enabled || entry.activeContentSha256 !== session.contentSha256 || entry.revision !== session.catalogRevision ||
            !parent?.enabled || parent.contentSha256 !== session.contentSha256 || parent.revision !== session.instanceRevision ||
            !child?.enabled || child.contentSha256 !== session.contentSha256) return undefined;
        return { entry, child };
      };
      let access = await selected(); if (!access) continue;
      const packageValue = await ports.plugins.package(session.pluginId, session.contentSha256); await current();
      if (!packageValue.manifest.runtimeModules?.some(module => module.id === session.moduleId)) continue;
      const parentPermissions = await ports.service.listToolPermissions(parentId); await current();
      const inherited: Array<{ parent: string; child: string; level: ToolPermissionLevel }> = [];
      for (const permission of parentPermissions) {
        if (!permission.toolId.startsWith("extension.")) continue;
        const tool = ports.runtime.describeTool(permission.toolId);
        if (!tool || inheritedRuntimeToolId(parentId, session, tool.definition) !== permission.toolId) continue;
        const childToolId = inheritedRuntimeToolId(childId, session, tool.definition);
        inheritedTool?.(childToolId, permission.toolId, session);
        inherited.push({ parent: permission.toolId, child: childToolId, level: permission.level });
        const existing = (await ports.service.listToolPermissions(childId)).find(row => row.toolId === childToolId); await current();
        await ports.service.reconcileToolPermissionCeiling(childId, childToolId, permission.level,
          `fork-plugin-ceiling-${runtimeHash(runtimeJson([childId, permission.toolId, permission.level, permission.revision ?? 0, existing?.revision ?? 0]))}`,
          permission.label);
        await current();
      }
      const checkParent = async () => {
        await current();
        const fresh = await ports.service.listToolPermissions(parentId); await current();
        if (inherited.some(row => fresh.find(permission => permission.toolId === row.parent)?.level !== row.level) ||
            !(await sessions(parentId)).some(row => row.sessionId === session.sessionId && row.state === "active"))
          throw new Error("Parent plugin tools changed during agent preparation.");
        access = await selected(); if (!access) throw new Error("Parent or child plugin access changed during agent preparation.");
      };
      await checkParent();
      const activated = await ports.runtime.activate({ brainId: childId, pluginId: session.pluginId, moduleId: session.moduleId,
        contentSha256: session.contentSha256, expectedCatalogRevision: access!.entry.revision, expectedInstanceRevision: access!.child.revision,
        requestId: `fork-plugin-${runtimeHash(runtimeJson([parentId, childId, session.sessionId, access!.entry.revision, access!.child.revision]))}` });
      if (!prior.has(activated.sessionId)) started.push(activated.sessionId);
      if (activated.brainId !== childId || activated.state !== "active") throw new Error("Child plugin runtime did not acknowledge its active owner.");
      await checkParent();
    }
  } catch (error) {
    // Join only modules started here; retain pre-existing child work/handles.
    for (const sessionId of started.reverse()) await ports.runtime.stop(childId, sessionId);
    throw error;
  }
}

interface InheritedPluginBinding {
  parentId: string; parentToolId: string; pluginId: string; contentSha256: string; moduleId?: string;
}
type PolicyPorts = InheritancePorts & { plugins: InheritancePorts["plugins"] & Pick<PluginService, "portable">;
  runtime: InheritancePorts["runtime"] & Partial<Pick<PluginRuntimeService, "activeToolSession">>;
  /** Trusted installation-owned native-fork relation, never package/export data. */
  parentFor?(brainId: string): string | undefined | Promise<string | undefined> };

/** Current parent policy is a ceiling, never a substitute for the child's own
 * permission. Bindings are rebuilt from trusted clone metadata each task. */
export class InheritedPluginToolPolicy {
  private readonly bindings = new Map<string, Map<string, InheritedPluginBinding>>();
  constructor(private readonly ports: PolicyPorts) {}
  private async restoreBindings(childId: string, parentId: string, toolId?: string): Promise<void> {
    if (childId === parentId) throw new Error("Inherited plugin permission ancestry contains a cycle.");
    const selections = await this.ports.plugins.portable(childId), catalog = await this.ports.plugins.list();
    const bindings = this.bindings.get(childId) ?? new Map<string, InheritedPluginBinding>();
    if ([...bindings.values()].some(binding => binding.parentId !== parentId)) throw new Error("Inherited plugin permission owner changed.");
    this.bindings.set(childId, bindings);
    for (const selection of selections) {
      if (selection.sourceBrainId !== parentId) continue;
      const entry = catalog.find(row => row.pluginId === selection.pluginId), child = await this.ports.plugins.instance(childId, selection.pluginId);
      // Archives can retain multiple old hashes under the same static tool ID.
      // Only the child's current immutable selection can establish that binding.
      // Disabled parents remain bound so a restart cannot turn revocation into
      // an untracked, apparently child-owned tool.
      if (!child || child.contentSha256 !== selection.contentSha256 || entry?.activeContentSha256 !== selection.contentSha256) continue;
      const packageValue = await this.ports.plugins.package(selection.pluginId, selection.contentSha256);
      for (const tool of packageValue.manifest.tools) {
        const id = pluginToolId(selection.pluginId, tool.id);
        bindings.set(id, { parentId, parentToolId: id, pluginId: selection.pluginId, contentSha256: selection.contentSha256 });
      }
      if (!toolId?.startsWith("extension.")) continue;
      const tool = this.ports.runtime.describeTool(toolId); if (!tool) continue;
      for (const module of packageValue.manifest.runtimeModules ?? []) {
        const source = { pluginId: selection.pluginId, moduleId: module.id, contentSha256: selection.contentSha256 };
        if (inheritedRuntimeToolId(childId, source, tool.definition) !== toolId) continue;
        bindings.set(toolId, { parentId, parentToolId: inheritedRuntimeToolId(parentId, source, tool.definition), ...source });
      }
    }
  }
  async prepare(childId: string, parentId: string, signal: AbortSignal, requireCurrent: () => Promise<void> = async () => undefined): Promise<void> {
    const current = async () => { signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted(); };
    await current(); await this.restoreBindings(childId, parentId); await current();
    const bindings = this.bindings.get(childId)!;
    await prepareInheritedPluginRuntimeTools(this.ports, childId, parentId, signal, requireCurrent, (toolId, parentToolId, session) => {
      bindings.set(toolId, { parentId, parentToolId, pluginId: session.pluginId, contentSha256: session.contentSha256, moduleId: session.moduleId });
    });
  }
  async permission(childId: string, toolId: string): Promise<{ level: ToolPermissionLevel; revision: string } | undefined> {
    if (!toolId.startsWith("plugin.") && !toolId.startsWith("extension.")) return undefined;
    return this.permissionInAncestry(childId, toolId, new Set());
  }
  private async permissionInAncestry(childId: string, toolId: string, seen: Set<string>): Promise<{ level: ToolPermissionLevel; revision: string } | undefined> {
    const identity = runtimeJson([childId, toolId]);
    if (seen.has(identity)) throw new Error("Inherited plugin permission ancestry contains a cycle.");
    seen.add(identity);
    if (!this.bindings.get(childId)?.has(toolId) && this.ports.parentFor) {
      const parentId = await this.ports.parentFor(childId);
      if (parentId) await this.restoreBindings(childId, parentId, toolId);
    }
    const binding = this.bindings.get(childId)?.get(toolId); if (!binding) return undefined;
    const entry = (await this.ports.plugins.list()).find(row => row.pluginId === binding.pluginId);
    const parent = await this.ports.plugins.instance(binding.parentId, binding.pluginId), child = await this.ports.plugins.instance(childId, binding.pluginId);
    const permission = (await this.ports.service.listToolPermissions(binding.parentId)).find(row => row.toolId === binding.parentToolId);
    let available = !!entry?.enabled && entry.activeContentSha256 === binding.contentSha256 &&
      !!parent?.enabled && parent.contentSha256 === binding.contentSha256 && !!child?.enabled && child.contentSha256 === binding.contentSha256;
    if (available) {
      available = child!.capabilities.every(capability => !capability.enabled || parent!.capabilities.some(source => source.enabled && source.toolId === capability.toolId &&
        capability.actions.every(action => source.actions.includes(action))));
    }
    let active: PluginRuntimeSession | undefined;
    if (available && binding.moduleId) {
      const matches = (session: PluginRuntimeSession) => session.brainId === binding.parentId && session.pluginId === binding.pluginId && session.contentSha256 === binding.contentSha256 &&
        session.moduleId === binding.moduleId && session.state === "active" && !session.purpose && session.catalogRevision === entry!.revision && session.instanceRevision === parent!.revision;
      if (this.ports.runtime.activeToolSession) {
        const session = this.ports.runtime.activeToolSession(binding.parentId, binding.parentToolId);
        if (session && matches(session)) active = session;
      } else {
        // Compatibility for injected component doubles; production uses the live map above.
        const seen = new Set<number>(); let afterRowid: number | undefined;
        do {
          const page = await this.ports.runtime.list(binding.parentId, { ...(afterRowid === undefined ? {} : { afterRowid }), maxBytes: 262144 });
          active = page.sessions.find(matches); if (active) break;
          afterRowid = page.nextRowid;
          if (afterRowid !== undefined && seen.has(afterRowid)) throw new Error("Parent plugin runtime repeated a pagination cursor.");
          if (afterRowid !== undefined) seen.add(afterRowid);
        } while (afterRowid !== undefined);
      }
      available = !!active;
    }
    const upstream = await this.permissionInAncestry(binding.parentId, binding.parentToolId, seen);
    let level = available ? permission?.level ?? "off" : "off";
    if (upstream && rank[upstream.level] < rank[level]) level = upstream.level;
    return { level,
      revision: runtimeHash(runtimeJson({ binding, available, permission: permission ?? null, catalog: entry?.revision ?? null,
        parentAccess: parent?.revision ?? null, childAccess: child?.revision ?? null, parentSession: active?.sessionId ?? null, upstream: upstream ?? null })) };
  }
  forget(childId: string): void { this.bindings.delete(childId); }
  affected(parentId: string, parentToolId: string): Array<{ brainId: string; toolId: string }> {
    if (!parentToolId.startsWith("plugin.") && !parentToolId.startsWith("extension.")) return [];
    return [...this.bindings].flatMap(([brainId, bindings]) => [...bindings].flatMap(([toolId, binding]) =>
      binding.parentId === parentId && binding.parentToolId === parentToolId ? [{ brainId, toolId }] : []));
  }
  affectedPlugin(parentId: string | undefined, pluginId: string, moduleId?: string): Array<{ brainId: string; toolId: string }> {
    return [...this.bindings].flatMap(([brainId, bindings]) => [...bindings].flatMap(([toolId, binding]) =>
      (parentId === undefined || binding.parentId === parentId) && binding.pluginId === pluginId &&
      (moduleId === undefined || binding.moduleId === moduleId) ? [{ brainId, toolId }] : []));
  }
}
