import { describe, expect, it } from "vitest";
import { brainExportConfirmation } from "../src/shared/brainExportDisclosure";

describe("desktop .omni confirmation", () => {
  it("uses the same history choice for the disclosure and the exported copy", () => {
    const full = brainExportConfirmation(), limited = brainExportConfirmation(false);
    expect(full).toEqual(brainExportConfirmation(true));
    expect(full.includeRawHistory).toBe(true);
    expect(full.message).toMatch(/includes raw chat history/i);
    expect(limited.includeRawHistory).toBe(false);
    expect(limited.message).toMatch(/excludes raw chat history/i);
    expect(limited.detail).toMatch(/recovery copies/i);
    expect(limited.detail).toMatch(/learned memory/i);
    expect(limited.detail).toMatch(/not anonymous/i);
  });

  it("rejects malformed flags instead of silently including private history", () => {
    for (const flag of [null, 0, 1, "false", [], {}]) {
      expect(() => brainExportConfirmation(flag)).toThrow(/history/i);
    }
  });
});
