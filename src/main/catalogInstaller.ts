import { createHash } from "node:crypto";
import {
  createPresetConfig,
  type ArchitecturePreset,
  type BrainConfig,
  type BuildRecipe,
  type HardwareTier,
  type ModalityKind,
  type ToolPermissionLevel
} from "../shared/types";

const MAX_RECIPE_BYTES = 1024 * 1024;
const SAFE_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sha256(value: Buffer | Uint8Array | string): string {
  return createHash("sha256").update(value).digest("hex");
}

function boundedText(value: unknown, label: string, maximum = 4_000): string {
  if (typeof value !== "string") throw new Error(`${label} must be a string.`);
  const clean = value.replace(/\0/g, "").trim();
  if (!clean || clean.length > maximum) throw new Error(`${label} has an invalid length.`);
  return clean;
}

function optionalHttpsUrl(value: unknown, label: string): string | undefined {
  if (value === undefined) return undefined;
  const text = boundedText(value, label, 8_192);
  const url = new URL(text);
  if (url.protocol !== "https:") throw new Error(`${label} must use HTTPS.`);
  url.username = "";
  url.password = "";
  return url.toString();
}

function assertOnlyKeys(
  value: Record<string, unknown>,
  allowed: readonly string[],
  label: string
): void {
  const permitted = new Set(allowed);
  const unexpected = Object.keys(value).filter((key) => !permitted.has(key));
  if (unexpected.length) {
    throw new Error(`${label} contains unsupported field ${unexpected[0]}.`);
  }
}

function booleanValue(
  value: Record<string, unknown>,
  key: string,
  fallback: boolean
): boolean {
  if (value[key] === undefined) return fallback;
  if (typeof value[key] !== "boolean") throw new Error(`${key} must be boolean.`);
  return value[key];
}

function integerValue(
  value: unknown,
  label: string,
  minimum: number,
  maximum: number
): number {
  if (!Number.isInteger(value) || Number(value) < minimum || Number(value) > maximum) {
    throw new Error(`${label} must be an integer from ${minimum} to ${maximum}.`);
  }
  return Number(value);
}

function recipeMemory(
  value: unknown
): Pick<BrainConfig, "memoryRecipe" | "retainSourceText"> {
  const imported = String(value);
  if (
    ![
      "adaptive-retention",
      "human",
      "human-consolidation",
      "total-recall",
      "synapses-only"
    ].includes(imported)
  ) {
    throw new Error("Recipe memoryRecipe is invalid.");
  }
  const memoryRecipe: BrainConfig["memoryRecipe"] =
    imported === "human" || imported === "human-consolidation"
      ? "adaptive-retention"
      : imported as BrainConfig["memoryRecipe"];
  return {
    memoryRecipe,
    retainSourceText: memoryRecipe === "total-recall"
  };
}

function recipeModalities(value: unknown): ModalityKind[] {
  if (value === undefined) return [];
  if (!isRecord(value)) throw new Error("Recipe architecture.modalities must be an object.");
  assertOnlyKeys(value, ["vision", "imageGeneration", "audio", "video"], "Recipe modalities");
  const selected: ModalityKind[] = [];
  if (booleanValue(value, "vision", false)) selected.push("vision");
  if (booleanValue(value, "imageGeneration", false)) selected.push("image");
  if (booleanValue(value, "audio", false)) selected.push("audio");
  if (booleanValue(value, "video", false)) selected.push("video");
  return selected;
}

function allToolPermissions(level: ToolPermissionLevel): BuildRecipe["toolPermissions"] {
  return [
    "system.files",
    "system.shell",
    "code.execute",
    "rag",
    "web.search",
    "web.fetch",
    "browser.automation",
    "modality.imagine",
    "brain.history",
    "brain.weights",
    "agent.fork",
    "source.self-modify"
  ].map((toolId) => ({ toolId, level }));
}

export function validateBuildRecipe(
  contents: Buffer,
  source = "local recipe"
): BuildRecipe {
  if (!contents.byteLength || contents.byteLength > MAX_RECIPE_BYTES) {
    throw new Error("A build recipe must be a non-empty JSON file no larger than 1 MB.");
  }
  let document: unknown;
  try {
    document = JSON.parse(contents.toString("utf8")) as unknown;
  } catch {
    throw new Error("The build recipe is not valid JSON.");
  }
  if (!isRecord(document)) throw new Error("The build recipe must be a JSON object.");
  assertOnlyKeys(
    document,
    [
      "schemaVersion",
      "id",
      "name",
      "description",
      "origin",
      "hardwareProfile",
      "architecture",
      "memoryRecipe",
      "toolPermission",
      "license",
      "provenanceUrl"
    ],
    "Build recipe"
  );
  if (document.schemaVersion !== 1) throw new Error("Unsupported build recipe schema.");
  const id = boundedText(document.id, "Recipe id", 128);
  if (!SAFE_ID.test(id)) throw new Error("Recipe id contains unsupported characters.");
  const name = boundedText(document.name, "Recipe name", 200);
  const description = boundedText(document.description, "Recipe description", 4_000);
  if (!isRecord(document.architecture)) throw new Error("Recipe architecture must be an object.");
  const architecture = document.architecture;
  assertOnlyKeys(
    architecture,
    ["preset", "text", "spiking", "liquid", "ideas", "modalities"],
    "Recipe architecture"
  );
  if (
    !["whole-brain", "ternary", "neuromorphic", "liquid", "symbolic", "custom"].includes(
      String(architecture.preset)
    )
  ) {
    throw new Error("Recipe architecture preset is invalid.");
  }
  const preset = architecture.preset as ArchitecturePreset;

  if (architecture.text !== undefined) {
    if (!isRecord(architecture.text)) throw new Error("Recipe text settings must be an object.");
    assertOnlyKeys(
      architecture.text,
      ["vocabularySize", "contextLength", "dimension", "layers", "heads", "ternary"],
      "Recipe text settings"
    );
    // Shape settings are validated for forward compatibility. Hardware profiling owns
    // their final resolution; no code or command from the recipe is executed.
    if (architecture.text.vocabularySize !== undefined) {
      integerValue(architecture.text.vocabularySize, "vocabularySize", 259, 1_000_000);
    }
    if (architecture.text.contextLength !== undefined) {
      integerValue(architecture.text.contextLength, "contextLength", 16, 1_048_576);
    }
    if (architecture.text.dimension !== undefined) {
      integerValue(architecture.text.dimension, "dimension", 8, 65_536);
    }
    if (architecture.text.layers !== undefined) {
      integerValue(architecture.text.layers, "layers", 1, 1_024);
    }
    if (architecture.text.heads !== undefined) {
      integerValue(architecture.text.heads, "heads", 1, 1_024);
    }
    if (architecture.text.ternary !== undefined) {
      booleanValue(architecture.text, "ternary", true);
    }
  }

  if (architecture.spiking !== undefined) {
    if (!isRecord(architecture.spiking)) {
      throw new Error("Recipe spiking settings must be an object.");
    }
    assertOnlyKeys(
      architecture.spiking,
      ["enabled", "neurons", "stdp", "metaplasticity", "structuralGrowth"],
      "Recipe spiking settings"
    );
    if (architecture.spiking.neurons !== undefined) {
      integerValue(architecture.spiking.neurons, "spiking neurons", 16, 100_000_000);
    }
    for (const key of ["enabled", "stdp", "metaplasticity"] as const) {
      if (architecture.spiking[key] !== undefined) {
        booleanValue(architecture.spiking, key, true);
      }
    }
    const growth = architecture.spiking.structuralGrowth;
    if (growth !== undefined && !["fixed", "elastic", "unbounded"].includes(String(growth))) {
      throw new Error("Recipe structuralGrowth is invalid.");
    }
  }

  if (architecture.liquid !== undefined) {
    if (!isRecord(architecture.liquid)) throw new Error("Recipe liquid settings must be an object.");
    assertOnlyKeys(architecture.liquid, ["enabled", "kind", "units"], "Recipe liquid settings");
    if (
      architecture.liquid.kind !== undefined &&
      !["cfc", "ltc"].includes(String(architecture.liquid.kind))
    ) {
      throw new Error("Recipe liquid kind is invalid.");
    }
    if (architecture.liquid.units !== undefined) {
      integerValue(architecture.liquid.units, "liquid units", 1, 1_000_000);
    }
    if (architecture.liquid.enabled !== undefined) {
      booleanValue(architecture.liquid, "enabled", true);
    }
  }

  if (architecture.ideas !== undefined) {
    if (!isRecord(architecture.ideas)) throw new Error("Recipe ideas settings must be an object.");
    assertOnlyKeys(
      architecture.ideas,
      ["enabled", "hypervectorDimensions"],
      "Recipe idea settings"
    );
    if (architecture.ideas.hypervectorDimensions !== undefined) {
      integerValue(
        architecture.ideas.hypervectorDimensions,
        "hypervectorDimensions",
        64,
        1_048_576
      );
    }
    if (architecture.ideas.enabled !== undefined) {
      booleanValue(architecture.ideas, "enabled", true);
    }
  }

  const config: BrainConfig = {
    ...createPresetConfig(preset, name),
    description,
    ...recipeMemory(document.memoryRecipe)
  };
  const modalities = recipeModalities(architecture.modalities);
  const origin = document.origin;
  if (origin !== "ground-up") {
    throw new Error(
      "Build recipes must initialize OmniCortex locally; only portable native OmniCortex instances use Import."
    );
  }
  if (
    !["micro", "personal", "gpu", "workstation"].includes(String(document.hardwareProfile))
  ) {
    throw new Error("Recipe hardwareProfile is invalid.");
  }
  if (!["off", "ask", "auto", "full"].includes(String(document.toolPermission))) {
    throw new Error("Recipe toolPermission is invalid.");
  }
  const license =
    document.license === undefined
      ? "Undeclared; verify before use or redistribution"
      : boundedText(document.license, "Recipe license", 2_000);
  return {
    schemaVersion: 1,
    id,
    name,
    description,
    source,
    sha256: sha256(contents),
    license,
    provenanceUrl: optionalHttpsUrl(document.provenanceUrl, "Recipe provenanceUrl"),
    origin,
    hardwareTier: document.hardwareProfile as HardwareTier,
    modalities,
    toolPermissions: allToolPermissions(document.toolPermission as ToolPermissionLevel),
    config
  };
}
