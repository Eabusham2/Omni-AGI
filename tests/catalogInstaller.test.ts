import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { validateBuildRecipe } from "../src/main/catalogInstaller";

describe("declarative catalog installers", () => {
  it("maps the bundled recipes into complete build requests without executing code", async () => {
    const micro = validateBuildRecipe(
      await readFile(join(process.cwd(), "catalog", "recipes", "whole-brain-micro.json")),
      "catalog:whole-brain-micro"
    );
    expect(micro).toMatchObject({
      id: "whole-brain-micro",
      origin: "ground-up",
      hardwareTier: "micro",
      modalities: ["vision", "image", "audio", "video"],
      config: {
        preset: "whole-brain",
        memoryRecipe: "adaptive-retention"
      }
    });
    expect(micro.config).not.toHaveProperty("ternaryWeights");
    expect(micro.config).not.toHaveProperty("noise");
    expect(micro.config).not.toHaveProperty("maxSynapses");
    expect(micro.toolPermissions.every((entry) => entry.level === "ask")).toBe(true);
    expect(micro.toolPermissions.find(entry => entry.toolId === "brain.weights")?.level).toBe("ask");

    const plastic = validateBuildRecipe(
      await readFile(join(process.cwd(), "catalog", "recipes", "plastic-synapse-lab.json"))
    );
    expect(plastic.config).toMatchObject({
      preset: "neuromorphic",
      memoryRecipe: "synapses-only",
      retainSourceText: false
    });
    expect(plastic.config).not.toHaveProperty("initialNeuronBudget");
    expect(plastic.config).not.toHaveProperty("growthPolicy");
    expect(plastic.modalities).toEqual([]);
    expect(plastic.toolPermissions.find(entry => entry.toolId === "rag")?.level).toBe("off");
  });

  it("rejects executable hooks, legacy origins, Starter URLs, and oversized JSON", () => {
    const base = {
      schemaVersion: 1,
      id: "unsafe",
      name: "Unsafe",
      description: "Must not load",
      origin: "ground-up",
      hardwareProfile: "micro",
      architecture: { preset: "whole-brain" },
      memoryRecipe: "human-consolidation",
      toolPermission: "ask"
    };
    expect(
      validateBuildRecipe(Buffer.from(JSON.stringify(base))).config.memoryRecipe
    ).toBe("adaptive-retention");
    expect(() =>
      validateBuildRecipe(Buffer.from(JSON.stringify({ ...base, setup: "powershell evil.ps1" })))
    ).toThrow(/unsupported field setup/i);
    expect(() =>
      validateBuildRecipe(
        Buffer.from(
          JSON.stringify({
            ...base,
            origin: "starter",
          })
        )
      )
    ).toThrow(/initialize OmniCortex locally/i);
    expect(() =>
      validateBuildRecipe(
        Buffer.from(
          JSON.stringify({
            ...base,
            starterUrl: "https://example.com/brain.omni"
          })
        )
      )
    ).toThrow(/unsupported field starterUrl/i);
    expect(() => validateBuildRecipe(Buffer.alloc(1024 * 1024 + 1, 0x20))).toThrow(
      /no larger than 1 MB/i
    );
  });
});
