import { basename, dirname, resolve } from "node:path";
import { realpathSync } from "node:fs";

export const COPIED_SFT_ERROR = "Copied SFT cannot resume from relocated data. Resume in the original app and finish before copying.";

export function isSftSelectionId(id: string): boolean {
  return /^sft-[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(id);
}

export function isSftFilename(name: string): boolean {
  return name.endsWith(".jsonl") && isSftSelectionId(name.slice(0, -6));
}

/** Ordinary JSONL, including an identically named user file, keeps its original objective. */
export function isStagedSft(path: string, directory?: string): boolean {
  if (!directory || !isSftFilename(basename(path))) return false;
  // Manifest traversal resolves filesystem aliases (e.g. /var → /private/var
  // on macOS). Match that canonical directory, never just the filename.
  const parent = dirname(resolve(path));
  if (parent === resolve(directory)) return true;
  try { return parent === realpathSync(directory); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
    throw error;
  }
}
