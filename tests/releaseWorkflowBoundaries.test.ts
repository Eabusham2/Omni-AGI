import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, it } from "vitest";

it("keeps package CI on fixed source contracts and health-only worker paths", async () => {
  const root = resolve("."), script = join(root, "tests/checks/run-python-contracts.mjs");
  const listed = spawnSync(process.execPath, [script, "--list"], { cwd: root, encoding: "utf8", shell: false, timeout: 15_000 });
  expect(listed.status, listed.stderr).toBe(0);
  const manifest = JSON.parse(listed.stdout) as { files: Array<{ path: string; sha256: string }> };
  expect(manifest).toMatchObject({ fullTestDiscovery: false, neuralRuntimeImportsAllowed: false, brainCreated: false, trainingPerformed: false });
  expect(manifest.files.map(value => value.path)).toEqual([
    "tests/engine/test_native_compute_tensor_bytes.py",
    "tests/engine/test_manual_regional_execution.py",
    "tests/engine/test_manual_regional_boundaries.py",
    "tests/engine/test_whole_path_memory_scheduler.py",
    "tests/engine/test_reply_execution_planner.py",
    "tests/engine/test_mixed_region_schedule.py",
    "tests/engine/test_outer_learning_pipeline.py",
    "tests/engine/test_native_kernel_packaging_integrity.py",
    "tests/engine/test_engine_schema_lock_contract.py",
    "tests/engine/test_retained_context_capacity.py",
    "tests/engine/test_ponder_episode_provenance.py",
    "tests/engine/test_stdio_shutdown_reserve.py",
    "tests/engine/test_live_sensory_handoff.py",
    "tests/engine/test_teach_fact.py",
    "tests/engine/test_initial_curriculum_progress.py",
    "tests/engine/test_initial_curriculum_replay.py"
  ]);
  expect(manifest.files.every(value => /^[a-f0-9]{64}$/.test(value.sha256))).toBe(true);
  for (const name of ["windows", "macos", "linux", "release"]) {
    const workflow = await readFile(join(root, `.github/workflows/${name}.yml`), "utf8");
    expect(workflow.match(/^        run: npm run test:python:ci:contracts$/gm)).toHaveLength(name === "release" ? 3 : 1);
    expect(workflow).not.toMatch(/^\s*run: npm run test:python(?:\s|$)/m);
    expect(workflow).not.toMatch(/^\s*run: .*unittest discover/m);
  }
  const posix = await readFile(join(root, "tests/checks/smoke-posix-package.mjs"), "utf8");
  expect(posix).toContain('"--health-only"');
  const windows = await readFile(join(root, "tests/checks/smoke-windows-package.ps1"), "utf8");
  expect(windows.match(/-HealthOnly\b/g)).toHaveLength(2);
  const rejected = spawnSync(process.execPath, [script, "tests/engine/test_chat_single_pass.py"], { cwd: root, encoding: "utf8", shell: false, timeout: 15_000 });
  expect(rejected.status).not.toBe(0);
  expect(rejected.stderr).toContain("fixed selection");
});

it("does not skip the sidecar compiler on the Linux ARM64 package runner", async () => {
  const action = await readFile(resolve(".github/actions/stage-mini-cuda-sidecar/action.yml"), "utf8");
  expect(action.match(/^    - if: runner\.os == 'Linux'.*$/gm)).toEqual(["    - if: runner.os == 'Linux'"]);
});

it("refuses to package a Linux ARM64 CI build without its staged CUDA artifact", () => {
  const absent = spawnSync(process.execPath, ["-e",
    "const { Arch } = require('builder-util'); require('./scripts/portable-runtime-after-pack.cjs')({ electronPlatformName: 'linux', arch: Arch.arm64 });"
  ], { cwd: resolve("."), encoding: "utf8", timeout: 15_000,
    env: { ...process.env, GITHUB_ACTIONS: "true", OMNI_MINI_CUDA_SIDECAR_STAGE: "", OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE: "" } });
  expect(absent.status).not.toBe(0);
  expect(absent.stderr).toContain("The linux-arm64 CI package needs its compiled Mini CUDA sidecar stage.");
});

it("runs retained Node coverage once with bounded workers and no legacy selector chain", async () => {
  const document = JSON.parse(await readFile(resolve("package.json"), "utf8")) as { scripts: Record<string, string> };
  const command = document.scripts["test:node:ci"]!;
  expect(command).toMatch(/^vitest run\s/);
  expect(command).toContain("--maxWorkers=");
  expect(command).toContain("--testTimeout=");
  expect(command).not.toMatch(/npm run|test:python|unittest|engine\/tests/);
});

it("does not persist the release write credential and retains exact repository/tag binding", async () => {
  const workflow = await readFile(resolve(".github/workflows/release.yml"), "utf8"), publish = workflow.split("\n  publish:\n")[1]!;
  expect(publish).toContain("persist-credentials: false");
  expect(publish).toContain("ref: ${{ needs.verify.outputs.commit }}");
  expect(publish).toContain("pattern: omni-release-*"); expect(workflow).not.toContain("omni-v1-");
  expect(publish).toContain('GIT_CONFIG_KEY_0="http.${GITHUB_SERVER_URL%/}/.extraheader"');
  expect(publish).toContain('GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $omni_release_git_auth"');
  expect(publish).toContain('omni_release_expected_origin="${GITHUB_SERVER_URL%/}/$GITHUB_REPOSITORY"');
  expect(publish).toContain('test "$(git rev-parse --verify "$RELEASE_TAG^{commit}")" = "$RELEASE_COMMIT"');
  expect(publish).not.toMatch(/git config.*(?:token|extraheader|credential\.helper)/i);
  const directory = await mkdtemp(join(tmpdir(), "omni-release-runtime-auth-"));
  try {
    const initialized = spawnSync("git", ["init", "--quiet", directory], { encoding: "utf8", shell: false, timeout: 10_000 });
    expect(initialized.status, initialized.stderr).toBe(0);
    const key = "http.https://github.com/.extraheader", fake = "AUTHORIZATION: basic OWNED_INERT_FIXTURE_NOT_A_CREDENTIAL";
    const transient = spawnSync("git", ["config", "--get", key], { cwd: directory, encoding: "utf8", shell: false, timeout: 10_000,
      env: { ...process.env, GIT_CONFIG_COUNT: "1", GIT_CONFIG_KEY_0: key, GIT_CONFIG_VALUE_0: fake } });
    expect(transient.status, transient.stderr).toBe(0); expect(transient.stdout.trim()).toBe(fake);
    expect(await readFile(join(directory, ".git/config"), "utf8")).not.toContain(fake);
    const persisted = spawnSync("git", ["config", "--local", "--get", key], { cwd: directory, encoding: "utf8", shell: false, timeout: 10_000,
      env: { ...process.env, GIT_CONFIG_COUNT: "0" } });
    expect(persisted.status).toBe(1);
  } finally { await rm(directory, { recursive: true, force: true }); }
});
