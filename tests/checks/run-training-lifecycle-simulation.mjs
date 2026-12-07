/** Fixed, test-only six-tier lifecycle sweep. No neural runtime is permitted. */
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";

if (process.argv.length !== 2) throw new Error("The bounded simulation accepts no test selection or production flags.");
const root = fileURLToPath(new URL("../../", import.meta.url));
const started = performance.now();
const result = spawnSync(process.execPath, ["node_modules/vitest/vitest.mjs", "run",
  "tests/trainingLifecycleSimulation.test.ts", "--maxWorkers=1", "--no-file-parallelism"], {
  cwd: root, encoding: "utf8", shell: false, timeout: 55_000,
  env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1", NO_COLOR: "1" },
  maxBuffer: 4 * 1024 * 1024
});
process.stdout.write(result.stdout || "");
process.stderr.write(result.stderr || "");
if (result.error) throw result.error;
const elapsedSeconds = Number(((performance.now() - started) / 1000).toFixed(3));
const rows = [...(result.stdout || "").matchAll(/^SIMULATED_TRAINING_CASE (\{[^\n]+\})$/gm)].map(match => JSON.parse(match[1]));
const tiers = ["Mini 0.10", "Mini 0.30", "Mini 0.55", "Basic", "Standard", "Ultra"];
const passed = result.status === 0 && elapsedSeconds < 55 && rows.length === 6 &&
  tiers.every(tier => rows.filter(row => row.tier === tier).length === 1) &&
  rows.every(row => row.foundationRecords === 67 && row.finalReplayRecords === 67 &&
    row.retryAttempt === 2 && row.readyAfterSaveOnly === true && row.neuralTrainingPerformed === false);
console.log("SIMULATED_TRAINING_SWEEP " + JSON.stringify({ passed, elapsedSeconds, cases: rows.length,
  scope: "real-lifecycle-orchestration-with-test-only-simulated-neural-backend",
  neuralRuntimeImportsAllowed: false, neuralTrainingPerformed: false, privateNeuralCheckpointsExercised: false,
  authenticNeuralOriginExercised: false, selectedMaterials: "synthetic-temporary-fixture-only" }));
process.exit(passed ? 0 : result.status || 1);
