import type { ChatResult } from "../shared/types";
import { checkedChatOutputDesktopReceipt, type ChatOutputDesktopReceipt } from "../shared/chatOutputDesktop";

/** One exact presentation owner per brain, with explicit discard only when
 * this renderer has no use for the actual already-admitted terminal copy. */
export class DesktopHostChatResultRouter {
  private readonly owners = new Map<string, (result: ChatResult) => void>();
  constructor(private readonly discard: (receipt: Readonly<ChatOutputDesktopReceipt>) => Promise<void>,
    private readonly notice: (error: unknown) => void = console.warn) {}
  subscribe(brainId: string, listener: (result: ChatResult) => void): () => void {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId)) throw new Error("Invalid host chat brain owner.");
    if (this.owners.has(brainId)) throw new Error("This brain already has a terminal host result owner.");
    this.owners.set(brainId, listener);
    return () => { if (this.owners.get(brainId) === listener) this.owners.delete(brainId); };
  }
  receive(value: unknown): void {
    if (!value || typeof value !== "object") throw new Error("Invalid host chat envelope.");
    const envelope = value as { format?: unknown; version?: unknown; result?: ChatResult; receipt?: unknown };
    if (envelope.version !== 1 || !["omni-desktop-chat-result", "omni-host-legacy-chat-result"].includes(String(envelope.format)) ||
        !envelope.result || typeof envelope.result !== "object") throw new Error("Invalid host chat envelope.");
    const receipt = envelope.format === "omni-desktop-chat-result" ? checkedChatOutputDesktopReceipt(envelope.receipt) : undefined;
    if (receipt && envelope.result.brain?.id !== receipt.brainId) throw new Error("Host chat copy belongs to another brain.");
    const owner = this.owners.get(envelope.result.brain.id);
    if (owner) {
      try { owner(receipt ? { ...envelope.result, desktopOutputCopy: receipt } : envelope.result); }
      catch (error) { this.report(error); } // Unknown adoption remains owned by Main.
    } else if (receipt) void this.discard(receipt).catch(error => this.report(error));
  }
  private report(error: unknown): void { try { this.notice(error); } catch { /* Diagnostics are not adoption. */ } }
}
