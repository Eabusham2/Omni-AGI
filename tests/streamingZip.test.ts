import { mkdir, mkdtemp, readFile, readdir, rename, rm, statfs, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { zipSync } from "fflate";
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

function zipEnd(entries: number, centralBytes: number): Buffer {
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries, 8);
  end.writeUInt16LE(entries, 10);
  end.writeUInt32LE(centralBytes, 12);
  return end;
}

function centralDirectoryOnly(names: string[]): Buffer {
  const records = names.map((name) => {
    const encoded = Buffer.from(name, "utf8");
    const record = Buffer.alloc(46 + encoded.byteLength);
    record.writeUInt32LE(0x02014b50, 0);
    record.writeUInt16LE(encoded.byteLength, 28);
    encoded.copy(record, 46);
    return record;
  });
  const central = Buffer.concat(records);
  return Buffer.concat([central, zipEnd(names.length, central.byteLength)]);
}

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

  it.each([
    ["entry count", zipEnd(50_001, 0)],
    ["central directory", zipEnd(0, 32 * 1024 * 1024 + 1)]
  ] as const)("rejects an excessive %s declaration before staging", async (label, archive) => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-structure-limit-"));
    roots.push(root);
    const archivePath = join(root, `${label.replace(" ", "-")}.omni`);
    const checkDisk = vi.fn(async () => undefined);
    await writeFile(archivePath, archive);

    await expect(extractStreamingZip(archivePath, join(root, "extract"), { checkDisk }))
      .rejects.toThrow(/structural limits/);
    expect(checkDisk).not.toHaveBeenCalled();
    expect(await readdir(root)).toEqual([`${label.replace(" ", "-")}.omni`]);
  });

  it("uses the active metadata budget for large names and paths before staging", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-path-limits-"));
    roots.push(root);
    const cumulativePath = join(root, "cumulative.omni");
    const deepPath = join(root, "deep.omni");
    const objectsPath = join(root, "objects.omni");
    const longNames = Array.from(
      { length: 2_049 },
      (_, index) => `${index.toString().padStart(4, "0")}-${"x".repeat(4_090)}`
    );
    await writeFile(cumulativePath, centralDirectoryOnly(longNames));
    await writeFile(deepPath, centralDirectoryOnly([Array.from({ length: 65 }, () => "x").join("/")]));
    await writeFile(objectsPath, centralDirectoryOnly(Array.from(
      { length: 1_563 },
      (_, index) => [index.toString().padStart(4, "0"), ...Array.from(
        { length: 63 },
        (__, depth) => depth.toString().padStart(2, "0")
      )].join("/")
    )));

    for (const file of [cumulativePath, deepPath, objectsPath]) {
      await expect(extractStreamingZip(file, join(root, "blocked"), {
        admitMetadata: bytes => { if (bytes > 64 * 1024) throw new Error("RCC refused index"); }
      })).rejects.toThrow("RCC refused index");
    }
    expect((await readdir(root)).sort()).toEqual([
      "cumulative.omni",
      "deep.omni",
      "objects.omni"
    ]);
  });

  it("admits 50,001 records when memory permits and rejects the same inventory under a smaller RCC budget", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-dynamic-"));
    roots.push(root);
    const sources = Array.from({ length: 50_001 }, (_, index) => ({ name: "parts/" + index, contents: Buffer.alloc(0) }));
    const checkDisk = async () => { throw new Error("reached disk admission"); };
    for (const budget of [128 * 1024, 256 * 1024 ** 2]) {
      await expect(writeStreamingZip(join(root, "large.omni"), sources, {
        admitMetadata: bytes => { if (bytes > budget) throw new Error("RCC refused index"); }, checkDisk
      })).rejects.toThrow(budget < 1024 ** 2 ? "RCC refused index" : "reached disk admission");
    }
    expect(await readdir(root)).toEqual([]);
  });

  it("verifies the brain header before creating payload files, then checks each streamed digest", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-inspect-"));
    roots.push(root);
    const file = join(root, "inspect.omni"), parent = join(root, "unpack");
    await writeStreamingZip(file, [{ name: "weights.bin", contents: Buffer.from("test") },
      { name: "manifest.json", contents: Buffer.from("{}") }]);
    await expect(extractStreamingZip(file, parent, { inspectBrain: async (entries, read) => {
      expect(entries.get("weights.bin")).toBe(4);
      expect((await read("manifest.json")).toString()).toBe("{}");
      expect(await readdir(parent)).toEqual([]);
      throw new Error("Not an actual brain");
    } })).rejects.toThrow("Not an actual brain");
    await expect(extractStreamingZip(file, parent, {
      inspectBrain: async () => new Map([["weights.bin", "0".repeat(64)]])
    })).rejects.toThrow(/checksum/i);
    expect(await readdir(parent)).toEqual([]);
  });

  it("charges actual expanded bytes against disk admission and stops an overstated compression claim", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-meter-"));
    roots.push(root);
    const path = join(root, "sample.omni"), parent = join(root, "unpack");
    const fixture = Buffer.from(zipSync({ "ordinary.bin": Buffer.alloc(8192) }));
    await writeFile(path, fixture);
    await expect(extractStreamingZip(path, parent, { checkDisk: async (_path, bytes) => {
      if (bytes >= 8192) throw new Error("destination budget refused");
    } })).rejects.toThrow("destination budget refused");
    expect(await readdir(parent)).toEqual([]);
    const record = fixture.readUInt32LE(fixture.length - 6);
    fixture.writeUInt32LE(1024, record + 24);
    await writeFile(path, fixture);
    await expect(extractStreamingZip(path, parent)).rejects.toThrow(/expands beyond/);
    expect(await readdir(parent)).toEqual([]);
  });

  it("charges filesystem metadata while preserving ordinary empty-file extraction", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-zip-empty-file-"));
    roots.push(root);
    const archivePath = join(root, "empty.omni");
    const checkDisk = vi.fn(async (_path: string, _bytes: number) => undefined);
    await writeStreamingZip(archivePath, [
      { name: "nested/empty.txt", contents: Buffer.alloc(0) }
    ]);

    const extracted = await extractStreamingZip(archivePath, join(root, "extract"), { checkDisk });
    const unit = Math.max(4096, (await statfs(root)).bsize);
    expect(checkDisk.mock.calls[0]?.[1]).toBe(3 * unit);
    await expect(readFile(extracted.entries.get("nested/empty.txt")!.path)).resolves.toHaveLength(0);
  });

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
