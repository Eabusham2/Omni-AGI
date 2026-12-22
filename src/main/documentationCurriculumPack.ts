import { createHash } from "node:crypto";
import userGuide from "../../docs/v2/USER_GUIDE.md?raw";
import integrations from "../../docs/v2/INTEGRATIONS.md?raw";
import plugins from "../../docs/v2/plugins.md?raw";
import htmlArtifacts from "../../docs/v2/html-artifacts.md?raw";
import executableTrainingParsers from "../../docs/v2/executable-training-parsers.md?raw";
import managedEnvironments from "../../docs/v2/managed-environments.md?raw";
import clipboard from "../../docs/v2/clipboard.md?raw";
import apiTeacherModelDiscovery from "../../docs/v2/api-teacher-model-discovery.md?raw";
import adobeConnectedApps from "../../docs/v2/adobe-connected-apps.md?raw";
import administratorAccess from "../../docs/v2/administrator-access.md?raw";
import modelCatalog from "../../docs/v2/model-catalog.md?raw";

import brainAbilities from "../../docs/v2/brain-abilities.md?raw";
import training from "../../docs/TRAINING.md?raw";
import learning from "../../docs/v2/learning.md?raw";
import navigation from "../../docs/v2/navigation.md?raw";
import portableWorkspaces from "../../docs/v2/portable-workspaces.md?raw";
import skillLearning from "../../docs/v2/skill-learning.md?raw";
import userProfile from "../../docs/v2/USER_PROFILE.md?raw";
import agentForks from "../../docs/v2/agent-forks.md?raw";
import agentModelConnections from "../../docs/v2/agents-and-model-connections.md?raw";
import remoteHosting from "../../docs/v2/remote-hosting.md?raw";
import calendars from "../../docs/v2/calendars.md?raw";
import everydayUtilities from "../../docs/v2/everyday-utilities.md?raw";
import mobileCompanions from "../../docs/v2/mobile-companions.md?raw";
import backendAddons from "../../docs/v2/trusted-backend-addons.md?raw";
import mcp from "../../docs/v2/mcp.md?raw";
import cloudTpu from "../../docs/v2/google-cloud-tpu.md?raw";
import integratedAccelerators from "../../docs/v2/integrated-accelerators.md?raw";
import fullAppPlugins from "../../docs/v2/full-app-plugins.md?raw";
import cooperativeProjection from "../../docs/v2/cooperative-projection.md?raw";
import eventTriggers from "../../docs/v2/event-triggers.md?raw";
import appSettings from "../../docs/v2/app-settings.md?raw";

const PACK_ID = "omni-v2-user-documentation-35";
const PACK_VERSION = 52;
const LICENSE = "PolyForm-Noncommercial-1.0.0-or-commercial-license";
const REPOSITORY = "https://github.com/Eabusham2/Omni-AGI";

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>)
        .sort(([left], [right]) => left < right ? -1 : left > right ? 1 : 0)
        .map(([key, child]) => [key, canonical(child)])
    );
  }
  return value;
}

function normalizedDocument(value: string): string {
  return `${value.replace(/\r\n?/g, "\n").trim()}\n`;
}

const documents = [
  {
    id: "user-guide",
    name: "Omni AGI Studio v2 user guide",
    path: "docs/v2/USER_GUIDE.md",
    content: normalizedDocument(userGuide)
  },
  {
    id: "integrations",
    name: "Omni AGI Studio v2 integrations reference",
    path: "docs/v2/INTEGRATIONS.md",
    content: normalizedDocument(integrations)
  },
  {
    id: "plugins",
    name: "Omni AGI Studio v2 plugin and custom-tool SDK",
    path: "docs/v2/plugins.md",
    content: normalizedDocument(plugins)
  },
  { id: "app-settings", name: "Omni AGI Studio settings through chat", path: "docs/v2/app-settings.md", content: normalizedDocument(appSettings) },
  {
    id: "html-artifacts",
    name: "Omni AGI Studio v2 saved HTML artifact reference",
    path: "docs/v2/html-artifacts.md",
    content: normalizedDocument(htmlArtifacts)
  },
  {
    id: "executable-training-parsers",
    name: "Omni AGI Studio v2 executable training parser reference",
    path: "docs/v2/executable-training-parsers.md",
    content: normalizedDocument(executableTrainingParsers)
  },
  {
    id: "managed-environments",
    name: "Omni AGI Studio v2 managed sandbox and VM reference",
    path: "docs/v2/managed-environments.md",
    content: normalizedDocument(managedEnvironments)
  },
  {
    id: "clipboard",
    name: "Omni AGI Studio v2 instance and host clipboard reference",
    path: "docs/v2/clipboard.md",
    content: normalizedDocument(clipboard)
  },
  {
    id: "api-teacher-model-discovery",
    name: "Omni AGI Studio v2 API teacher model discovery reference",
    path: "docs/v2/api-teacher-model-discovery.md",
    content: normalizedDocument(apiTeacherModelDiscovery)
  },
  {
    id: "adobe-connected-apps",
    name: "Omni AGI Studio v2 Adobe account and document reference",
    path: "docs/v2/adobe-connected-apps.md",
    content: normalizedDocument(adobeConnectedApps)
  },
  {
    id: "administrator-access",
    name: "Omni AGI Studio v2 administrator access reference",
    path: "docs/v2/administrator-access.md",
    content: normalizedDocument(administratorAccess)
  },
  {
    id: "model-catalog",
    name: "Omni AGI Studio v2 maintained model catalog reference",
    path: "docs/v2/model-catalog.md",
    content: normalizedDocument(modelCatalog)
  },
  {
    id: "brain-abilities",
    name: "Omni AGI Studio v2 connected brain abilities and action pathways",
    path: "docs/v2/brain-abilities.md",
    content: normalizedDocument(brainAbilities)
  },
  {
    id: "training",
    name: "Omni AGI Studio v2 source learning and training guide",
    path: "docs/TRAINING.md",
    content: normalizedDocument(training)
  },
  {
    id: "learning",
    name: "Omni AGI Studio v2 learning tasks and evidence guide",
    path: "docs/v2/learning.md",
    content: normalizedDocument(learning)
  },
  {
    id: "navigation",
    name: "Omni AGI Studio v2 workspace navigation guide",
    path: "docs/v2/navigation.md",
    content: normalizedDocument(navigation)
  },
  {
    id: "portable-workspaces",
    name: "Omni AGI Studio portable workspace and update guide",
    path: "docs/v2/portable-workspaces.md",
    content: normalizedDocument(portableWorkspaces)
  },
  {
    id: "skill-learning",
    name: "Omni AGI Studio v2 skill material learning guide",
    path: "docs/v2/skill-learning.md",
    content: normalizedDocument(skillLearning)
  },
  {
    id: "user-profile",
    name: "Omni AGI Studio v2 optional user profile guide",
    path: "docs/v2/USER_PROFILE.md",
    content: normalizedDocument(userProfile)
  },
  {
    id: "agent-forks",
    name: "Omni AGI Studio v2 agent forks and allocation guide",
    path: "docs/v2/agent-forks.md",
    content: normalizedDocument(agentForks)
  },
  {
    id: "agent-model-connections",
    name: "Omni AGI Studio agents and model connections guide",
    path: "docs/v2/agents-and-model-connections.md",
    content: normalizedDocument(agentModelConnections)
  },
  {
    id: "remote-hosting",
    name: "Omni AGI Studio v2 remote execution host guide",
    path: "docs/v2/remote-hosting.md",
    content: normalizedDocument(remoteHosting)
  },
  {
    id: "google-cloud-tpu",
    name: "Omni AGI Studio v2 Google Cloud TPU hosting guide",
    path: "docs/v2/google-cloud-tpu.md",
    content: normalizedDocument(cloudTpu)
  },
  {
    id: "integrated-accelerators",
    name: "Omni AGI Studio v2 built-in NPU and APU co-processor guide",
    path: "docs/v2/integrated-accelerators.md",
    content: normalizedDocument(integratedAccelerators)
  },
  {
    id: "calendars",
    name: "Omni AGI Studio v2 calendar connection guide",
    path: "docs/v2/calendars.md",
    content: normalizedDocument(calendars)
  },
  {
    id: "everyday-utilities",
    name: "Omni AGI Studio v2 time location and utility guide",
    path: "docs/v2/everyday-utilities.md",
    content: normalizedDocument(everydayUtilities)
  },
  {
    id: "mobile-companions",
    name: "Omni AGI Studio v2 phone and tablet companion guide",
    path: "docs/v2/mobile-companions.md",
    content: normalizedDocument(mobileCompanions)
  },
  {
    id: "trusted-backend-addons",
    name: "Omni AGI Studio v2 native AI backend extension guide",
    path: "docs/v2/trusted-backend-addons.md",
    content: normalizedDocument(backendAddons)
  },
  {
    id: "full-app-plugins",
    name: "Omni AGI Studio v2 full application plugin SDK",
    path: "docs/v2/full-app-plugins.md",
    content: normalizedDocument(fullAppPlugins)
  },
  {
    id: "cooperative-projection",
    name: "Omni AGI Studio v2 cooperative CPU GPU and accelerator operations",
    path: "docs/v2/cooperative-projection.md",
    content: normalizedDocument(cooperativeProjection)
  },
  {
    id: "mcp",
    name: "Omni AGI Studio v2 connected apps and MCP guide",
    path: "docs/v2/mcp.md",
    content: normalizedDocument(mcp)
  },
  {
    id: "event-triggers",
    name: "Omni AGI Studio v2 authored event watches and same-brain wakeups guide",
    path: "docs/v2/event-triggers.md",
    content: normalizedDocument(eventTriggers)
  }
] as const;

const declaration = {
  format: "omni-ordinary-document-curriculum",
  version: PACK_VERSION,
  id: PACK_ID,
  sourceKind: "project-authored-user-documentation",
  ordinaryNeuralLearning: true,
  hiddenPrompt: false,
  behavioralPersona: false,
  preferenceLabels: false,
  rewardModel: false,
  executedHostActions: false,
  license: LICENSE,
  repository: REPOSITORY,
  records: documents.map((document) => ({
    id: document.id,
    name: document.name,
    path: document.path,
    bytes: Buffer.byteLength(document.content),
    contentSha256: sha256(document.content),
    provenanceUrl: `${REPOSITORY}/blob/main/${document.path}`
  }))
} as const;

export type DocumentationCurriculumPack = ReturnType<
  typeof declaredDocumentationCurriculumPack
>;

export interface DocumentationCurriculumReceipt {
  format: "omni-documentation-curriculum-receipt";
  version: 1;
  packId: string;
  packVersion: number;
  packSha256: string;
  complete: true;
  records: Array<{
    id: string;
    contentSha256: string;
    trainingSourceId: string;
    duplicate: boolean;
    parametersChanged: boolean;
    learnedParameterSteps: number;
  }>;
}

/**
 * Versioned ordinary corpus material. This is intentionally separate from the
 * frozen origin-v3 action curriculum and contains no executable action target
 * or claim that a host tool succeeded.
 */
export function declaredDocumentationCurriculumPack() {
  const body = {
    ...declaration,
    records: declaration.records.map((record, index) => ({
      ...record,
      content: documents[index]!.content
    }))
  };
  return {
    ...body,
    sha256: sha256(JSON.stringify(canonical(declaration)))
  };
}
