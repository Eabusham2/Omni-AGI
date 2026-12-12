import type { CognitionProgress } from "./cognition";
import type { MobileToolReview } from "./mobileToolReview";

/** Native paired IDE protocol. These are display projections, never host grants. */
export interface IdeCapabilities {
  protocolVersion: 1;
  product: string;
  version: string;
  capabilities: { session: true; events: true; chat: true; stop: true; pause: boolean; steer: true;
    bestWork: boolean; approve: boolean; workspace: boolean; resume: false };
}
export type IdeTurnState = "pending" | "started" | "queued" | "completed" | "failed" | "cancelled" | "paused";
export interface IdeActionProjection {
  id: string;
  turnId: string;
  kind: string;
  state: string;
  toolId?: string;
  action?: string;
  label?: string;
  review?: MobileToolReview;
}
export interface IdeActiveTurn {
  turnId: string;
  state: IdeTurnState;
  createdAt: string;
  text?: string;
  textTruncated?: boolean;
  progress?: CognitionProgress;
  actions?: IdeActionProjection[];
}
export interface IdeSessionSnapshot {
  protocolVersion: 1;
  brainId: string;
  sequence: number;
  activeTurns: IdeActiveTurn[];
  pendingActions: IdeActionProjection[];
  historyPath: string;
}
interface IdeEventBase { protocolVersion: 1; brainId: string; sequence: number; createdAt: string; turnId?: string; }
export type IdeSessionEvent = IdeEventBase & (
  | { type: "input"; input: string }
  | { type: "token"; delta: string; outputTokens?: number; outputElapsedMs?: number; tokensPerSecond?: number }
  | { type: "cognition"; progress: CognitionProgress }
  | { type: "state"; state: IdeTurnState; nativeState?: string }
  | { type: "action"; action: IdeActionProjection }
  | { type: "commit"; humanMessageId: string; brainMessageId: string }
  | { type: "resync"; reason: "replay-gap"; sessionPath: string }
);
export interface IdeChatRequest { input: string; turnId: string; replacesTurnId?: string; }
export interface IdeChatAcknowledgement { protocolVersion: 1; brainId: string; turnId: string; accepted: true; duplicate: boolean; }
export type IdeControlRequest =
  | { action: "stop" | "pause"; turnId: string }
  | { action: "steer"; turnId: string; newTurnId: string; input: string }
  | { action: "best-work"; turnId: string; episodeId: string; text: string; branchIndex?: number }
  | { action: "approve"; turnId: string; actionEventId: string; reviewId: string; choice: "approve" | "decline" };
export interface IdeWorkspaceRegistration { id: string; label: string; url: string; bearerToken: string; }
export interface IdeWorkspaceAcknowledgement { protocolVersion: 1; brainId: string; id: string; serverId: string;
  scope: "instance"; toolIds: string[]; permissions: Array<{ toolId: string; level: string }>;
}
