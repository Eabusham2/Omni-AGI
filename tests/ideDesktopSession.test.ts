import { describe, expect, it, vi } from "vitest";
import { ChatActionController } from "../src/main/chatActionController";
import { DesktopHostChatResultRouter } from "../src/preload/hostChatResultRouter";
import type { ChatResult, ChatStreamEvent } from "../src/shared/types";

describe("IDE desktop session adoption", () => {
  it("never turns a late IDE direction into a standalone chat", async () => {
    const chat = vi.fn(async () => { throw new Error("unexpected chat"); });
    const controller = new ChatActionController({ chat }, { execute: vi.fn(), cancel: () => 0 }, { start: vi.fn() });
    await expect(controller.sendIdeTurn("brain", "Change course", "next", "ended")).rejects.toThrow(/no longer available/);
    expect(chat).not.toHaveBeenCalled();
  });

  it("reviews exact ended desktop proposals through IDE authority without granting mobile ownership", async () => {
    const action = { kind: "tool" as const, source: "brain" as const, toolId: "system.files", action: "read", arguments: { path: "example.ts" } };
    const time = new Date().toISOString();
    const controller = new ChatActionController({ chat: async () => ({ brain: { id: "brain", messages: [] },
      humanMessage: { id: "human", role: "human", content: "Read my code", createdAt: time, turnId: "desktop" },
      brainMessage: { id: "reply", role: "brain", content: "I can inspect that file", createdAt: time, turnId: "desktop" },
      trace: { id: "trace" }, proposedActions: [action] }) as unknown as ChatResult }, {
      execute: async () => ({ id: "execution", toolId: "system.files", action: "read", state: "approval-required" as const,
        startedAt: time, approvalToken: "host-only-token", approvalExpiresAt: new Date(Date.now() + 60_000).toISOString() }),
      cancel: () => 0
    }, { start: vi.fn() });
    const result = await controller.send("brain", "Read my code", undefined, "desktop");
    const eventId = result.actionEvents![0]!.id;
    expect(controller.mobileActionReview("brain", "desktop", eventId)).toBeUndefined();
    const review = controller.ideActionReview("brain", "desktop", eventId)!;
    expect(review).toMatchObject({ actionEventId: eventId, toolId: "system.files" });
    expect(review.argumentDetails).not.toContain("host-only-token");
    await expect(controller.resolveIdeActionReview("brain", "desktop", eventId, "wrong-review", "approve", {
      revision: "pairing", signal: new AbortController().signal, assertCurrent: async () => undefined
    })).rejects.toThrow(/exact tool review/);
    expect(await controller.resolveIdeActionReview("brain", "desktop", eventId, review.reviewId, "decline", {
      revision: "pairing", signal: new AbortController().signal, assertCurrent: async () => undefined
    })).toBe("stopped");
    expect(controller.ideActionReview("brain", "desktop", eventId)).toBeUndefined();
  });

  it("uses exact trusted Main provenance only for IDE turns, with ordinary manual streams unchanged", async () => {
    const controller = new ChatActionController({ chat: async (_brain, _input, signal) => new Promise<never>((_resolve, reject) => {
      signal?.addEventListener("abort", () => reject(new Error("stopped")), { once: true });
    }) }, { execute: vi.fn(), cancel: () => 0 }, { start: vi.fn() });
    const events: ChatStreamEvent[] = []; controller.on("stream", event => events.push(event));
    const ide = controller.sendIdeTurn("brain", "Fix my function", "from-ide").catch(() => undefined);
    await vi.waitFor(() => expect(events.some(event => event.type === "chat-state" && event.state === "started")).toBe(true));
    expect(events.find(event => event.type === "chat-state" && event.state === "started")).toMatchObject({ hostInitiated: "ide" });
    controller.cancel("brain", "from-ide"); await ide;
    events.length = 0;
    const manual = controller.send("brain", "Ordinary chat", undefined, "manual").catch(() => undefined);
    await vi.waitFor(() => expect(events.some(event => event.type === "chat-state" && event.state === "started")).toBe(true));
    expect(events.find(event => event.type === "chat-state" && event.state === "started")).not.toHaveProperty("hostInitiated");
    controller.cancel("brain", "manual"); await manual;
  });

  it("routes one actual terminal envelope to its exact brain owner and leaves adoption to that owner", () => {
    const discarded: string[] = [], accepted: ChatResult[] = [];
    const router = new DesktopHostChatResultRouter(async receipt => { discarded.push(receipt.sinkId); });
    const receipt = { format: "omni-desktop-chat-copy", version: 1, sinkId: "sink", brainId: "brain", turnId: "turn",
      resultSha256: "a".repeat(64), nonce: "b".repeat(64) };
    const envelope = { format: "omni-desktop-chat-result", version: 1, receipt,
      result: { brain: { id: "brain" }, brainMessage: { turnId: "turn" } } };
    const unsubscribe = router.subscribe("brain", result => { accepted.push(result); });
    expect(() => router.subscribe("brain", () => undefined)).toThrow(/already/);
    router.receive(envelope);
    expect(accepted[0]?.desktopOutputCopy).toEqual(receipt); expect(discarded).toEqual([]);
    unsubscribe(); router.receive(envelope);
    expect(discarded).toEqual(["sink"]);
    expect(() => router.receive({ ...envelope, result: { brain: { id: "other" } } })).toThrow(/another brain/);
  });
});
