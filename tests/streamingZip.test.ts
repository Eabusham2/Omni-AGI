import { mkdir, mkdtemp, readFile, readdir, rename, rm, statfs, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ensureDiskReserve,
  extractStreamingZip,
  writeStreamingZip,
  type StreamingZipSource
} from "../src/main/streamingZip";

vi.mock("node:fs/promises", async original => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual, statfs: vi.fn(actual.statfs) };
});

describe("streaming ZIP/ZIP64 container", () => {
  const roots: string[] = [];

  afterEach(async () => {
    await Promise.all(
      roots.splice(0).map((root) => rm(root, { recursive: true, force: true }))
    );
  });

  // Catches the retired implicit 2 GiB/percentage floor rejecting tiny writes.
  it("admits projected writes below 1 GiB free without inventing a leftover-space reserve", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-disk-write-fit-"));
    roots.push(root);
    const actual = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
    const measured = await actual.statfs(root, { bigint: true });
    vi.mocked(statfs).mockResolvedValueOnce({ ...measured, blocks: 512n * 1024n ** 3n,
      bavail: 1024n ** 3n, bsize: 1n });
    await expect(ensureDiskReserve(root, 65536)).resolves.toBeUndefined();
  });

  it("admits an exact write fit but refuses writes exceeding actual free bytes", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-disk-exact-fit-"));
    roots.push(root);
    const actual = await vi.importActual<typeof import("node:fs/promises")>("node:fs/promises");
    const measured = { ...await actual.statfs(root, { bigint: true }), blocks: 512n * 1024n ** 3n,
      bavail: 1024n ** 3n, bsize: 1n };
    vi.mocked(statfs).mockResolvedValueOnce(measured);
    await expect(ensureDiskReserve(root, 1024n ** 3n)).resolves.toBeUndefined();
    vi.mocked(statfs).mockResolvedValueOnce(measured);
    await expect(ensureDiskReserve(root, 1024n ** 3n + 1n)).rejects.toThrow();
    vi.mocked(statfs).mockResolvedValueOnce(measured);
    await expect(ensureDiskReserve(root, -1n)).rejects.toThrow();
  });

  it("keeps a caller-selected reserve refusal authoritative before writing an archive", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-disk-selected-reserve-"));
    roots.push(root);
    await expect(writeStreamingZip(join(root, "refused.omni"), [{ name: "data.txt", contents: Buffer.from("fixture") }], {
      checkDisk: async () => { throw new Error("explicit user reserve cannot be preserved"); }
    })).rejects.toThrow("explicit user reserve cannot be preserved");
    expect(await readdir(root)).toEqual([]);
  });

  it("streams more entries than the retired 4,096-file archive ceiling", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-streaming-zip-"));
    roots.push(root);
    const archivePath = join(root, "many.omni");
    const sources: StreamingZipSource[] = Array.from(
      { length: 4_105 },
      (_, index) => ({
        name: `shards/${index.toString().padStart(5, "0")}.json`,
        contents: Buffer.from(`${index}\n`)
      })
    );

    await writeStreamingZip(archivePath, sources);
    const extracted = await extractStreamingZip(
      archivePath,
      join(root, "extract")
    );
    expect(extracted.entries.size).toBe(sources.length);
    await expect(
      readFile(extracted.entries.get("shards/04104.json")!.path, "utf8")
    ).resolves.toBe("4104\n");
  // This deliberately performs 8,210 small-file operations. It completes in a
  // few seconds in isolation, but the full suite runs other filesystem-heavy
  // coverage tests concurrently on shared CI disks.
  }, 90_000);

  it("streams file payloads and rejects duplicate or symbolic-link-style paths", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-streaming-file-"));
    roots.push(root);
    const sourceDirectory = join(root, "source");
    await mkdir(sourceDirectory);
    const payload = join(sourceDirectory, "payload.bin");
    await writeFile(payload, Buffer.alloc(3 * 1024 * 1024, 0x5a));
    const archivePath = join(root, "payload.omni");

    await writeStreamingZip(archivePath, [
      { name: "tensors/core.safetensors", sourcePath: payload }
    ]);
    const extracted = await extractStreamingZip(
      archivePath,
      join(root, "extract")
    );
    expect(
      extracted.entries.get("tensors/core.safetensors")?.uncompressedBytes
    ).toBe(3 * 1024 * 1024);
    await expect(
      writeStreamingZip(join(root, "duplicate.omni"), [
        { name: "same.bin", contents: Buffer.from([1]) },
        { name: "same.bin", contents: Buffer.from([2]) }
      ])
    ).rejects.toThrow(/Duplicate path/);
    await expect(
      writeStreamingZip(join(root, "traversal.omni"), [
        { name: "../outside.bin", contents: Buffer.from([1]) }
      ])
    ).rejects.toThrow(/Unsafe path/);
  });

  it("keeps archive bytes identical across streamed CRC blocks and a short tail", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-streaming-checksum-"));
    roots.push(root);
    const payload = Buffer.alloc(256 * 1024 + 23);
    for (let i = 0; i < payload.length; i++) payload[i] = ((37 * i) ^ (i >>> 7)) & 0xff;
    const sourcePath = join(root, "payload.bin");
    await writeFile(sourcePath, payload);
    const streamedPath = join(root, "streamed.omni");
    const inMemoryPath = join(root, "in-memory.omni");
    await writeStreamingZip(streamedPath, [{ name: "data.bin", sourcePath }]);
    await writeStreamingZip(inMemoryPath, [{ name: "data.bin", contents: payload }]);
    expect((await readFile(streamedPath)).equals(await readFile(inMemoryPath))).toBe(true);
    const extracted = await extractStreamingZip(streamedPath, join(root, "extracted"));
    expect((await readFile(extracted.entries.get("data.bin")!.path)).equals(payload)).toBe(true);
  });

  it("retires its private export folder when the output file cannot be opened", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-streaming-open-error-"));
    roots.push(root);
    const destination = join(root, "x".repeat(277) + ".omni");
    await expect(writeStreamingZip(destination, [{ name: "source.txt", contents: Buffer.from("fixture") }]))
      .rejects.toThrow();
    expect(await readdir(root)).toEqual([]);
  });

  it("retires its private import folder when the selected archive disappears before opening", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-streaming-input-open-error-"));
    roots.push(root);
    const chosen = join(root, "chosen.omni");
    const moved = join(root, "moved.omni");
    const staging = join(root, "extract");
    await writeStreamingZip(chosen, [{ name: "source.txt", contents: Buffer.from("fixture") }]);
    await expect(extractStreamingZip(chosen, staging, {
      checkDisk: async () => { await rename(chosen, moved); }
    })).rejects.toMatchObject({ code: "ENOENT" });
    expect(await readdir(staging)).toEqual([]);
    expect(await readFile(moved)).not.toHaveLength(0);
  });

  it("reads a ZIP64 end record without materializing a central directory", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip64-"));
    roots.push(root);
    const archivePath = join(root, "empty-zip64.omni");
    const zip64End = Buffer.alloc(56);
    zip64End.writeUInt32LE(0x06064b50, 0);
    zip64End.writeBigUInt64LE(44n, 4);
    zip64End.writeUInt16LE(45, 12);
    zip64End.writeUInt16LE(45, 14);
    const locator = Buffer.alloc(20);
    locator.writeUInt32LE(0x07064b50, 0);
    locator.writeBigUInt64LE(0n, 8);
    locator.writeUInt32LE(1, 16);
    const end = Buffer.alloc(22);
    end.writeUInt32LE(0x06054b50, 0);
    end.writeUInt16LE(0xffff, 8);
    end.writeUInt16LE(0xffff, 10);
    end.writeUInt32LE(0xffff_ffff, 12);
    end.writeUInt32LE(0xffff_ffff, 16);
    await writeFile(archivePath, Buffer.concat([zip64End, locator, end]));

    const extracted = await extractStreamingZip(
      archivePath,
      join(root, "extract")
    );
    expect(extracted.entries.size).toBe(0);
  });
});
