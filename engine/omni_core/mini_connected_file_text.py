"""Encode bounded local text and structured records on the leased Mini graph."""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
import codecs
from hashlib import sha256
import io
import math
import os
from pathlib import Path
import re
import stat
import time

import torch

from .datasets import DatasetCoverage, _iter_delimited_stream, _iter_jsonl_stream, _iter_text_stream
from .mini_connected_arrow_records import arrow_records as _arrow_records, replay_held_document, verify_held_document
from .mini_connected_file_media import _file_media_saved_activations
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph, _pair_objective, _replay_publications, _text_objective
from .mini_connected_parquet_records import (
    MAX_PARQUET_COUNT, parquet_records as _parquet_records, replay_parquet_source, verify_parquet_bytes,
)
from .mini_connected_pdf_records import pdf_records as _pdf_records
from .mini_connected_sqlite_records import require_standalone_sqlite_path, sqlite_records as _sqlite_records
from .text_spool import INLINE_TEXT_BYTES, TEXT_BLOCK_CHARS, TextPayload, parser_admission, parser_cancellation
from .ultra_whole_brain_catalog import _identity
from .working_attention_paging import _scoped_resident_saved_activation_hooks


_EXTENSIONS = {".txt", ".md", ".markdown"}
_BLOCK = 65536
_RECORD_CHARS = 32768  # The stock plain-text parser's logical record extent.
_UTF8_ERROR = "Connected Mini text requires strict UTF-8 without embedded NULs"
_GEOMETRY = ("sourceBytes", "records", "windows")
_DIALOGUE_GEOMETRY = ("dialogueRecords", "dialoguePairs", "targetWindows", "targetTokens")
_SEEKABLE_KINDS = ("parquet", "arrow", "pdf", "sqlite")
_DIALOGUE_KINDS = ("jsonl", "parquet", "arrow")
_FILE_LABEL = {"text": "text", "csv": "CSV", "jsonl": "JSONL", "parquet": "Parquet", "arrow": "Arrow", "pdf": "PDF", "sqlite": "SQLite"}
_TRACE_SUFFIX = {"text": "plain-text-v1", "csv": "csv-rows-v1", "jsonl": "json-lines-v1", "parquet": "parquet-rows-v1",
                 "arrow": "arrow-ipc-rows-v1", "pdf": "pdf-text-pages-v1", "sqlite": "sqlite-inline-rows-v1"}
_FILE_EXTENTS = {"text": (_EXTENSIONS, ".txt, .md, or .markdown"), "csv": ({".csv"}, ".csv"),
                 "jsonl": ({".jsonl", ".ndjson"}, ".jsonl or .ndjson"), "parquet": ({".parquet"}, ".parquet"),
                 "arrow": ({".arrow", ".feather", ".ipc"}, ".arrow, .feather, or .ipc"), "pdf": ({".pdf"}, ".pdf"),
                 "sqlite": ({".sqlite", ".sqlite3", ".db"}, ".sqlite, .sqlite3, or .db")}
_PREPARED_ABIS = {"omni-wasm-record-stream-1": ("wasm-stream", "plugin-parser"),
                  "omni-runtime-record-stream-1": ("runtime-stream", "plugin-runtime-parser")}


def checked_mini_connected_parser_alias(value, kind):
    error = "Connected Mini alias requires its exact reviewed built-in parser binding"
    if type(value) is not dict or value.keys() != {"binding", "parserBindingSha256"}:
        raise ValueError(error)
    binding = value["binding"]
    fields = {"catalogRevision", "contentSha256", "formatId", "instanceRevision", "parserFormat", "pluginId"}
    if type(binding) is not dict or binding.keys() not in (fields, fields | {"inputMediaType"}):
        raise ValueError(error)
    mime = binding.get("inputMediaType")
    if (kind not in (*_FILE_EXTENTS, "image", "audio", "video") or binding["parserFormat"] != kind
            or not is_mini_connected_digest(binding["contentSha256"])
            or any(type(binding[key]) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", binding[key])
                   for key in ("pluginId", "formatId"))
            or any(type(binding[key]) is not int or not 0 < binding[key] < (1 << 53) for key in ("catalogRevision", "instanceRevision"))
            or "inputMediaType" in binding and (type(mime) is not str or not 0 < len(mime) <= 255
                or not re.fullmatch(r"[a-z0-9!#$&^_.+\-]+/[a-z0-9!#$&^_.+\-]+", mime))):
        raise ValueError(error)
    expected = ("omni-plugin-parser-binding-v2" if mime else "omni-plugin-parser-binding-v1",
                binding["pluginId"], binding["contentSha256"], binding["formatId"], kind, *((mime,) if mime else ()))
    if value["parserBindingSha256"] != sha256("\0".join(expected).encode("ascii")).hexdigest():
        raise ValueError(error)
    return {"parserBindingSha256": value["parserBindingSha256"], "binding": dict(binding)}


def checked_mini_connected_prepared_jsonl(value, original_sha256):
    """Carry only the reviewed JSONL execution identity; it is not a parser grant."""
    error = "Connected Mini prepared JSON Lines needs exact reviewed parser provenance and nonempty output"
    if type(value) is not dict or value.keys() != {"parserBindingSha256", "parserExecution"}:
        raise ValueError(error)
    run = value["parserExecution"]
    fields = {"abi", "complete", "format", "formatId", "moduleId", "moduleSha256", "outputBytes",
              "outputRecords", "outputSha256", "packageSha256", "pluginId", "sourceBytes", "sourceSha256", "version"}
    if type(run) is not dict or run.keys() not in (fields, fields | {"inputMediaType"}):
        raise ValueError(error)
    abi, mime = run["abi"], run.get("inputMediaType")
    if (type(abi) is not str or abi not in _PREPARED_ABIS or run["format"] != "omni-plugin-parser-execution"
            or type(run["version"]) is not int or run["version"] != 1 or run["complete"] is not True
            or "inputMediaType" in run and (type(mime) is not str or not 0 < len(mime) <= 255
                or not re.fullmatch(r"[a-z0-9!#$&^_.+\-]+/[a-z0-9!#$&^_.+\-]+", mime))
            or any(type(run[key]) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run[key])
                   for key in ("pluginId", "formatId", "moduleId"))
            or any(not is_mini_connected_digest(run[key]) for key in ("packageSha256", "moduleSha256", "outputSha256", "sourceSha256"))
            or run["sourceSha256"] != original_sha256
            or any(type(run[key]) is not int or not 0 < run[key] < (1 << 53) for key in ("sourceBytes", "outputBytes", "outputRecords"))
            or run["outputRecords"] > run["outputBytes"]):
        raise ValueError(error)
    kind, _ = _PREPARED_ABIS[abi]
    binding = ("omni-plugin-parser-binding-v3" if mime else "omni-plugin-parser-binding-v2", run["pluginId"], run["packageSha256"],
               run["formatId"], "jsonl", *((mime,) if mime else ()), kind, run["moduleId"], run["moduleSha256"], abi, "jsonl")
    if value["parserBindingSha256"] != sha256("\0".join(binding).encode("ascii")).hexdigest():
        raise ValueError(error)
    return {"parserBindingSha256": value["parserBindingSha256"], "parserExecution": dict(run)}


def require_mini_connected_prepared_jsonl_path(path, storage, transaction, prepared):
    _, directory = _PREPARED_ABIS[prepared["parserExecution"]["abi"]]
    if (type(storage) is not str or not Path(storage).is_absolute() or "\0" in storage
            or path != str(Path(storage) / "datasets" / directory / (transaction + ".jsonl"))):
        raise ValueError("Connected Mini prepared JSON Lines must be its original transaction's owned parser output")


class _TrainingRead(io.RawIOBase):
    """Hash exactly the bytes delivered to the stock strict text reader."""

    def __init__(self, raw, check):
        super().__init__()
        self.raw, self.check, self.digest, self.extent = raw, check, sha256(), 0

    def readable(self):
        return True

    def readinto(self, buffer):
        self.check()
        view = memoryview(buffer)[:_BLOCK]
        count = self.raw.readinto(view)
        if count:
            self.digest.update(view[:count])
            self.extent += count
        return count


@contextmanager
def _held_record_file(path, policy, *, kind="text", sole_link=False, native_alias=False):
    label = _FILE_LABEL[kind]
    extensions, suffix = _FILE_EXTENTS[kind]
    changed = f"Connected Mini {label} source identity changed before Root publication"
    local = Path(path)
    if not local.is_absolute() or (not native_alias and local.suffix.lower() not in extensions):
        raise ValueError(f"Connected Mini {label} needs its original local {suffix} file")
    try:
        before = local.lstat()
        if (not stat.S_ISREG(before.st_mode) or local.resolve(strict=True) != local or before.st_size < 1
                or sole_link and before.st_nlink != 1):
            raise ValueError(f"Connected Mini {label} needs a nonempty regular unlinked local source")
        fd = os.open(local, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                     getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    except OSError as error:
        raise ValueError(f"Connected Mini {label} could not hold its original regular local source") from error
    stamp, size = _identity(before), before.st_size
    try:
        def require_source():
            try:
                if (_identity(os.fstat(fd)) != stamp or _identity(local.lstat()) != stamp
                        or local.resolve(strict=True) != local):
                    raise ValueError(changed)
                if kind == "sqlite":
                    require_standalone_sqlite_path(local)
            except OSError as error:
                raise ValueError(changed) from error

        require_source()
        # CSV also holds the stock scanner's short list of Unicode scalars,
        # their escaped form, and one normalized inline row. A row spill is
        # separately refused before the stock builder allocates a file.
        amount = 8 * _BLOCK + (32 * _RECORD_CHARS if kind == "text" else 144 * TEXT_BLOCK_CHARS + 12 * INLINE_TEXT_BYTES
                               if kind == "csv" else 128 * INLINE_TEXT_BYTES)
        with (policy.reserve_ram(amount, f"Connected Mini verified {label} parser windows"),
              os.fdopen(fd, "rb", buffering=0, closefd=False) as raw):
            yield raw, size, require_source
    finally:
        os.close(fd)


@contextmanager
def _replay_binary_stream(raw, size, expected, require_source, check, label):
    require_source()
    raw.seek(0)
    reader = _TrainingRead(raw, check)

    def require_consumed():
        require_source()
        if reader.extent != size or reader.digest.hexdigest() != expected:
            raise ValueError(f"Connected Mini {label} bytes do not match the declared source identity")

    with io.BufferedReader(reader, buffer_size=_BLOCK) as stream:
        yield stream, require_consumed


@contextmanager
def _replay_utf8_stream(raw, size, expected, require_source, check, label):
    with _replay_binary_stream(raw, size, expected, require_source, check, label) as (binary, consumed):
        try:
            with io.TextIOWrapper(binary, encoding="utf-8", errors="strict", newline="") as stream:
                yield stream, consumed
        except UnicodeDecodeError:
            raise ValueError(f"Connected Mini {label} requires strict UTF-8 without embedded NULs") from None


@contextmanager
def _verified_text(path, expected, policy, check, *, native_alias=False):
    with _held_record_file(path, policy, native_alias=native_alias) as (raw, size, require_source):
        digest, extent, usable = sha256(), 0, False
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        try:
            while True:
                check()
                block = raw.read(_BLOCK)
                if not block:
                    break
                digest.update(block)
                extent += len(block)
                piece = decoder.decode(block)
                if "\0" in piece:
                    raise ValueError(_UTF8_ERROR)
                usable = usable or bool(piece.strip())
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            raise ValueError(_UTF8_ERROR) from None
        if extent != size or digest.hexdigest() != expected:
            raise ValueError("Connected Mini text bytes do not match the declared source identity")
        if not usable:
            raise ValueError("Connected Mini text has no usable plain-text record")
        del block, piece, decoder
        with _replay_utf8_stream(raw, size, expected, require_source, check, "text") as (stream, require_consumed):
            yield stream, size, require_source, require_consumed


def _csv_records(stream, coverage, working):
    def admit(stage, ram, disk):
        if disk:
            working._pause("Connected Mini CSV requires an unadmitted row spool; no source data was spilled",
                           requiredCsvRowSpoolBytes=disk)
        if ram:
            # The current scanner's inline buffers are already charged. An
            # unknown extra phase must obtain a distinct selected admission.
            working._pause("Connected Mini CSV requires an unadmitted parser phase",
                           requiredCsvParserRamBytes=ram, parserStage=stage)

    with parser_admission(admit), closing(_iter_delimited_stream(
            stream, "verified CSV", ",", coverage, strict_csv=True)) as rows:
        for record in rows:
            payload = record.text_payload
            if (record.kind != "text" or type(payload) is not TextPayload or payload.path or payload.dialogue is not None
                    or not 2 <= payload.bytes <= INLINE_TEXT_BYTES or record.text is not payload.text):
                raise ValueError("Connected Mini CSV did not produce an owned inline normalized row")
            yield record


def _jsonl_records(stream, coverage, working):
    def admit(stage, ram, disk):
        if ram or disk:
            working._pause("Connected Mini JSONL requires an unadmitted parser phase", parserStage=stage,
                           requiredJsonlParserRamBytes=ram, requiredJsonlSpoolBytes=disk)

    with parser_admission(admit), closing(_iter_jsonl_stream(stream, "verified JSONL", None, coverage,
            _strict_inline_connected=True)) as rows:
        for record in rows:
            if record.kind != "text" or record.text_payload is not None or not record.text:
                raise ValueError("Connected Mini JSONL needs one original inline text or typed dialogue row")
            yield record


_ROW_READERS = {"csv": _csv_records, "jsonl": _jsonl_records, "parquet": _parquet_records,
                "arrow": _arrow_records, "pdf": _pdf_records, "sqlite": _sqlite_records}


def _typed_row(record, order, reading_sha, *, sft=False):
    from .brain import AdaptiveBrain

    dialogue = record.provenance.get("format") == "typed-dialogue"
    if sft:
        pairs = [(pair["human"], pair["brain"]) for pair in record.provenance["dialoguePairs"]]
    else:
        pairs = AdaptiveBrain._typed_dialogue_pairs(record.provenance)
    order.update(b"\1" if dialogue else b"\0")
    order.update(reading_sha)
    order.update(len(pairs).to_bytes(8, "big"))
    targets = 0
    for human, response in pairs:
        assistant = response.encode("utf-8")
        order.update(sha256(human.encode("utf-8")).digest())
        order.update(sha256(assistant).digest())
        targets += len(assistant) + 1
    return int(dialogue), pairs, targets


def _source_rows(kind, stream, coverage, working, check, sft_id):
    if sft_id:
        from .sft import iter_sft_records
        return iter_sft_records(stream, sft_id, coverage, policy=working.resource_policy, check=check, expected_id=sft_id)
    return _ROW_READERS[kind](stream, coverage, working)


@contextmanager
def _verified_record_source(path, expected, working, check, *, kind, sole_link=False, native_alias=False, sft_id=None):
    if kind == "text":
        with _verified_text(path, expected, working.resource_policy, check, native_alias=native_alias) as selected:
            yield (*selected, None)
        return
    label = _FILE_LABEL[kind]
    restore = {"csv": _replay_utf8_stream, "jsonl": _replay_binary_stream, "parquet": replay_parquet_source}.get(kind, replay_held_document)
    with _held_record_file(path, working.resource_policy, kind=kind, sole_link=sole_link, native_alias=native_alias) as (raw, size, require_source):
        if kind == "parquet":
            verify_parquet_bytes(raw, size, expected, require_source, check)
        elif kind in _SEEKABLE_KINDS:
            verify_held_document(raw, size, expected, require_source, check, label)
        # Verify complete syntax, row/spill admissibility and exact raw bytes
        # before any original regional owner can change.
        with restore(raw, size, expected, require_source, check, label) as (stream, consumed):
            coverage = DatasetCoverage()
            normalized, order = 0, sha256()
            typed, pair_count, targets = 0, 0, 0
            with parser_cancellation(check), closing(_source_rows(kind, stream, coverage, working, check, sft_id)) as source:
                for record in source:
                    if kind in _DIALOGUE_KINDS:
                        reading = record.text.encode("utf-8")
                        normalized += len(reading)
                        is_dialogue, pairs, row_targets = _typed_row(record, order, sha256(reading).digest(), sft=bool(sft_id))
                        typed += is_dialogue
                        pair_count += len(pairs)
                        targets += row_targets
                    elif kind in ("pdf", "sqlite"):
                        reading = record.text.encode("utf-8")
                        normalized += len(reading)
                        order.update(sha256(reading).digest())
                    else:
                        normalized += record.text_payload.bytes
                        order.update(bytes.fromhex(record.text_payload.sha256))
            consumed()
            records = coverage.processed_records
            if not records:
                raise ValueError(f"Connected Mini {label} has no usable normalized rows")
            if (coverage.processed_bytes != size or coverage.rejected_records
                    or not _valid_geometry(kind, size, records, records, normalized)):
                raise ValueError(f"Connected Mini {label} could not prove its complete original row coverage")
            census = (records, normalized, order.digest())
            if kind in _DIALOGUE_KINDS:
                census += (typed, pair_count, targets)
        options = {"rehash": True} if kind in _SEEKABLE_KINDS else {}
        with restore(raw, size, expected, require_source, check, label, **options) as (stream, consumed):
            yield stream, size, require_source, consumed, census


def _assembly_fields(content, kind):
    suffix = {"csv": "csv-record", "jsonl": "json-lines-record", "parquet": "parquet-record", "arrow": "arrow-record",
              "pdf": "pdf-record", "sqlite": "sqlite-record", "text": "record"}[kind]
    reference = sha256(f"sensory:document:{content}:{suffix}".encode("ascii")).hexdigest()
    local = sha256(("assembly:" + reference).encode("ascii")).hexdigest()[:24]
    return local, reference, f"dataset-{kind}-sha256:" + content, suffix


def _regions(brain, content, kind):
    local, _, _, _ = _assembly_fields(content, kind)
    return [{"regionId": region.identity.region_id,
             "wholeRecordAssemblyId": region.identity.region_id + "/" + local} for region in brain.decoder.regions]


def _require_assemblies(brain, regions, content, kind):
    _local, fingerprint, label, _ = _assembly_fields(content, kind)
    if regions != _regions(brain, content, kind):
        raise ValueError("Connected Mini text completion lost its source-bound regional assemblies")
    for region in regions:
        with brain.memory._owned_chat_assembly(region["wholeRecordAssemblyId"]) as (owner, assembly):
            if (owner != region["regionId"] or assembly.get("kind") != "document" or assembly.get("source") != "dataset"
                    or assembly.get("source_label") != label or assembly.get("fingerprint") != fingerprint
                    or assembly.get("child_assembly_ids") != [] or "source_text" in assembly):
                raise ValueError("Connected Mini text completion cannot borrow another regional assembly")


def _valid_geometry(kind, extent, records, windows, normalized, *, sft=False):
    if sft and (kind != "jsonl" or windows != 0):
        return False
    if kind in _SEEKABLE_KINDS:
        return (all(type(value) is int and 0 < value <= MAX_PARQUET_COUNT for value in (extent, records, windows, normalized))
                and records <= normalized and records <= windows <= normalized + 2 * records)
    if type(records) is not int or not 0 < records <= extent or type(windows) is not int or (not sft and windows < records):
        return False
    if kind in ("csv", "jsonl"):
        minimum = 2 * records if kind == "csv" else records
        if type(normalized) is not int or not minimum <= normalized <= 8 * (extent + records):
            return False
    else:
        normalized = extent
    return windows <= normalized + 2 * records


def _geometry_fields(kind):
    fields = (*_GEOMETRY, "normalizedBytes") if kind != "text" else _GEOMETRY
    return (*fields, *_DIALOGUE_GEOMETRY) if kind in _DIALOGUE_KINDS else fields


def _valid_dialogue_geometry(records, normalized, typed, pairs, target_windows, targets):
    return (all(type(value) is int for value in (typed, pairs, target_windows, targets))
            and 0 <= typed <= records and 0 <= pairs <= target_windows <= targets
            and 2 * pairs <= targets <= normalized + pairs
            and (pairs > 0 and typed > 0 or pairs == target_windows == targets == 0))


def _matches_dialogue_receipt(receipt, census, kind, *, sft=False):
    typed, pairs, target_windows, targets = (receipt[key] for key in _DIALOGUE_GEOMETRY)
    if sft and not (kind == "jsonl" and receipt["windows"] == 0 and typed == pairs == receipt["records"]):
        return False
    return ((typed, pairs, targets) == census[3:] and _valid_dialogue_geometry(
        receipt["records"], receipt["normalizedBytes"], typed, pairs, target_windows, targets)
        and (kind not in _SEEKABLE_KINDS or max(targets, receipt["windows"] + pairs) <= MAX_PARQUET_COUNT))


def _completed_file(brain, trace_id, content, name_sha, transaction, extent, kind, census, prepared_plugin=None, parser_alias=None, *, sft=False):
    row = brain.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        ("trace:" + trace_id,)).fetchone()
    if row is None:
        return None
    limit = _BLOCK + 512 * len(brain.decoder.regions)
    if type(row[0]) is not int or not 0 < row[0] <= limit:
        raise ValueError("Connected Mini text completion exceeds its selected receipt extent")
    with brain.resource_policy.reserve_ram(_BLOCK + 8 * row[0], "Connected Mini selected text completion read"):
        trace = brain.conversation.payload_by_id("trace", trace_id)
        receipt = trace.get(kind + "Ingestion") if type(trace) is dict else None
        fields = {"transactionKey", "contentSha256", "sourceNameSha256", "loss", "regions", *_geometry_fields(kind)}
        if prepared_plugin is not None:
            fields.add("preparedPlugin")
        if parser_alias is not None:
            fields.add("parserAlias")
        if (type(receipt) is not dict or trace.get("id") != trace_id
                or trace.get("kind") != f"connected-mini-file-{kind}-ingestion" or receipt.keys() != fields
                or receipt.get("preparedPlugin") != prepared_plugin
                or receipt.get("parserAlias") != parser_alias
                or (receipt["transactionKey"], receipt["contentSha256"], receipt["sourceNameSha256"]) != (transaction, content, name_sha)
                or type(receipt["sourceBytes"]) is not int or receipt["sourceBytes"] != extent
                or not _valid_geometry(kind, extent, receipt["records"], receipt["windows"], receipt.get("normalizedBytes"), sft=sft)
                or (census is not None and (receipt["records"], receipt["normalizedBytes"]) != census[:2])
                or (kind in _DIALOGUE_KINDS and not _matches_dialogue_receipt(receipt, census, kind, sft=sft))
                or type(receipt["loss"]) is not float or not math.isfinite(receipt["loss"]) or receipt["loss"] <= 0):
            raise ValueError(f"Connected Mini {kind} transaction conflicts with its exact completed source coverage")
        _require_assemblies(brain, receipt["regions"], content, kind)
    return receipt


def _response(brain, mount, trace_id, receipt, kind, *, retry):
    records, windows = receipt["records"], receipt["windows"]
    # Empty whitespace-only separators are not learnable records; their
    # physical bytes are nevertheless witnessed by both passes.
    coverage = {"discoveredFiles": 1, "completedFiles": 1, "processedFiles": 1, "rejectedFiles": 0,
                "discoveredRecords": records, "processedRecords": records, "rejectedRecords": 0,
                "processedBytes": receipt["sourceBytes"], "errorCount": 0, "errors": [], "complete": True}
    geometry = _geometry_fields(kind)
    return {"format": f"omni-mini-connected-file-{kind}", "formatVersion": 1, "brainId": brain.brain_id, "committed": True,
            "transactionKey": receipt["transactionKey"], "idempotentCompletion": retry, "duplicate": retry,
            **({"preparedPlugin": receipt["preparedPlugin"]} if "preparedPlugin" in receipt else {}),
            **({"parserAlias": receipt["parserAlias"]} if "parserAlias" in receipt else {}),
            "selectedRootSha256": mount.root_sha256, "modalityLoss": receipt["loss"], "coverage": coverage,
            kind + "Coverage": {key: receipt[key] for key in geometry},
            "regionalAssemblies": receipt["regions"],
            "source": {"id": trace_id, "kind": "json" if kind == "jsonl" else kind, "policy": "encode",
                       "content_hash": receipt["contentSha256"], "count": records, "modality_trained": True,
                       "parameter_update_steps": windows + receipt.get("dialoguePairs", 0),
                       "parameter_checksum_changed": True, "raw_text_retained": False, "coverage": coverage}}


def ingest_mini_connected_text(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None):
    return _encode_records(worker, brain, path, kind="text", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias)


def ingest_mini_connected_csv(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None):
    return _encode_records(worker, brain, path, kind="csv", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias)


def ingest_mini_connected_jsonl(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="",
                                prepared_plugin=None, parser_alias=None, supervised_fine_tuning=False):
    return _encode_records(worker, brain, path, kind="jsonl", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, prepared_plugin=prepared_plugin, parser_alias=parser_alias,
                           sft=supervised_fine_tuning)


def ingest_mini_connected_parquet(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None):
    return _encode_records(worker, brain, path, kind="parquet", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias)


def ingest_mini_connected_arrow(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None):
    return _encode_records(worker, brain, path, kind="arrow", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias)


def ingest_mini_connected_pdf(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None):
    return _encode_records(worker, brain, path, kind="pdf", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias)


def ingest_mini_connected_sqlite(worker, brain, path, *, source_name, content_sha256, transaction_key, cancelled=None, job_id="", parser_alias=None,
                                 committed_sqlite_snapshot=False):
    return _encode_records(worker, brain, path, kind="sqlite", source_name=source_name, content_sha256=content_sha256,
                           transaction_key=transaction_key, cancelled=cancelled, job_id=job_id, parser_alias=parser_alias,
                           committed_sqlite_snapshot=committed_sqlite_snapshot)


def _train_file_pair(brain, mount, hosts, human, response, limit, boundary, label):
    from .unlearning_fence import reject_source

    literal_targets = len(response.encode("utf-8")) + 1
    reject_source(brain, hashes=(sha256(human.encode("utf-8")).hexdigest(), sha256(response.encode("utf-8")).hexdigest()))
    cue = brain.memory.vector_for_text(human)
    if not bool(torch.isfinite(cue).all()):
        raise ValueError(f"Connected Mini {label} requires its original finite regional dialogue cue")
    working = brain.working_attention_pager
    resident = (_scoped_resident_saved_activation_hooks((working,), brain.resource_policy,
        lambda pager: _file_media_saved_activations(pager, "text", _relay_nested=True))
        if not working.scratch_budget_bytes else nullcontext())
    with torch.enable_grad(), resident:
        measured = _pair_objective(brain, hosts, mount.checkpoint.links, human, response, cue, limit, boundary)
    if (measured["target_tokens"] != literal_targets or measured["optimizer_steps"] != 1
            or not 0 < measured["target_windows"] <= literal_targets or not math.isfinite(measured["loss"])):
        raise RuntimeError(f"Connected Mini {label} lost its exact supervised response bytes, EOS or optimizer step")
    return measured


def _encode_records(worker, brain, path, *, kind, source_name, content_sha256, transaction_key, cancelled,
                    prepared_plugin=None, parser_alias=None, committed_sqlite_snapshot=False, sft=False, job_id=""):
    """Apply all verified records; expose only one observed native Root."""
    from .brain import _iso_now
    from .unlearning_fence import reject_source

    mount, hosts = _mounted_graph(brain)
    label = _FILE_LABEL[kind]
    if (worker is not mount.request.worker or not is_mini_connected_digest(content_sha256)
            or not is_mini_connected_digest(transaction_key) or type(source_name) is not str
            or not 0 < len(source_name) <= 1024 or not 0 < len(source_name.encode("utf-8")) <= 1024
            or source_name != source_name.strip() or "\0" in source_name
            or cancelled is not None and not callable(cancelled)):
        raise ValueError(f"Connected Mini {label} needs its exact owner, source identity and transaction key")
    suffix = _TRACE_SUFFIX[kind]
    trace_id = sha256((brain.brain_id + "\0" + transaction_key + "\0" + suffix).encode("utf-8")).hexdigest()
    mount.require_checkpoint_authority(worker, brain, trace_id)
    execution = None
    if parser_alias is not None:
        if prepared_plugin is not None or Path(path).name != source_name:
            raise ValueError("Connected Mini document alias requires its original untransformed source")
        parser_alias = checked_mini_connected_parser_alias(parser_alias, kind)
    if prepared_plugin is not None:
        if kind != "jsonl":
            raise ValueError("Connected Mini prepared JSON Lines cannot substitute a different native learner")
        prepared_plugin = checked_mini_connected_prepared_jsonl(prepared_plugin, content_sha256)
        execution = prepared_plugin["parserExecution"]
    output_sha256 = execution["outputSha256"] if execution is not None else content_sha256
    reject_source(brain, hashes=(content_sha256, output_sha256) if execution is not None else (content_sha256,))
    name_sha = sha256(source_name.encode("utf-8")).hexdigest()

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def check():
        if stopped():
            raise InterruptedError(f"Connected Mini {label} Encode stopped before Root publication")

    check()
    working = brain.working_attention_pager
    sft_id = Path(path).stem if sft else None
    with _verified_record_source(path, output_sha256, working, check, kind=kind, sft_id=sft_id, sole_link=sft or execution is not None or committed_sqlite_snapshot,
                                 native_alias=parser_alias is not None) as (
            stream, extent, require_source, require_consumed, census):
        if execution is not None and (extent != execution["outputBytes"] or census[0] != execution["outputRecords"]):
            raise ValueError("Connected Mini prepared JSON Lines differs from the reviewed output byte extent or row count")
        def boundary(label):
            check()
            require_source()
            brain._check_neural_learning_boundary(label)

        def checkpoint_cancelled():
            if stopped():
                return True
            require_source()
            return False

        if sft and (kind != "jsonl" or not census or not census[0] == census[3] == census[4]):
            raise ValueError("Connected Mini SFT requires a user and assistant pair in every record")
        prior = _completed_file(brain, trace_id, content_sha256, name_sha, transaction_key, extent, kind, census,
                                prepared_plugin, parser_alias, sft=sft)
        if prior is not None:
            check()
            require_source()
            return _response(brain, mount, trace_id, prior, kind, retry=True)
        token_limit = min(brain.config.max_seq_len, brain._runtime_training_max_seq_len,
                          *(region.decoder.maximum_forward_tokens(1) for region in brain.decoder.regions))
        if token_limit < 2:
            brain.working_attention_pager._pause("Connected Mini text needs a selected training token window",
                                                 maximumForwardTokens=token_limit)
        dialogue_limit = None
        if kind in _DIALOGUE_KINDS and census[4]:
            dialogue_limit = min(token_limit, brain.decoder.maximum_forward_tokens(1))
            if dialogue_limit < 8:
                working._pause(f"Connected Mini {label} needs a selected assistant target window",
                               maximumForwardTokens=dialogue_limit)
        regional_working = tuple(region.decoder.working_attention_pager for region in brain.decoder.regions)
        owners_before = tuple(_replay_publications((host,)) for host in hosts)
        started = False
        regions = _regions(brain, content_sha256, kind)
        boundary("Connected Mini text parser admission")
        with (brain.resource_policy.reserve_ram(_BLOCK + 16 * brain.memory.dimensions + 256 * token_limit + 512 * len(hosts),
                                               "Connected Mini text loss and regional cue state"),
              torch.inference_mode(False), torch.no_grad()):
            try:
                coverage = DatasetCoverage()
                weighted_cue = torch.zeros(brain.memory.dimensions, dtype=torch.float32, device="cpu")
                windows, records, learned_bytes, weighted_loss = 0, 0, 0, 0.
                typed, pair_count, target_windows, targets = 0, 0, 0, 0
                ordered_rows = sha256() if census is not None else None
                started_at = time.monotonic()
                last_report = started_at
                goal = None if census is None else (0 if sft else census[1] + census[0]) + (
                    census[5] if kind in _DIALOGUE_KINDS else 0)
                rows = (_iter_text_stream(stream, "verified text", coverage, _RECORD_CHARS) if kind == "text"
                        else _source_rows(kind, stream, coverage, working, check, sft_id))
                with parser_cancellation(check), closing(rows) as source:
                    for record in source:
                        boundary("Connected Mini text record admission")
                        text = record.text
                        literal = text.encode("utf-8")
                        source_sha, count = sha256(literal).digest(), len(literal)
                        del literal
                        pairs = ()
                        if kind == "csv":
                            payload = record.text_payload
                            if count != payload.bytes or source_sha.hex() != payload.sha256:
                                raise ValueError("Connected Mini CSV changed its normalized row before learning")
                            ordered_rows.update(source_sha)
                        elif kind in _DIALOGUE_KINDS:
                            is_dialogue, pairs, _row_targets = _typed_row(record, ordered_rows, source_sha, sft=sft)
                            typed += is_dialogue
                            if sft and (len(pairs) != 1 or record.provenance.get("omniSft") != Path(source_name).stem):
                                raise ValueError("Connected Mini SFT record does not belong to this selection")
                        elif kind in ("pdf", "sqlite"):
                            ordered_rows.update(source_sha)
                        reject_source(brain, hashes=(source_sha.hex(),))
                        cue = brain.memory.vector_for_text(text)
                        if not bool(torch.isfinite(cue).all()):
                            raise ValueError("Connected Mini text requires its original finite regional cue")
                        boundary("Connected Mini text record learning")
                        resident = (_scoped_resident_saved_activation_hooks(regional_working, brain.resource_policy,
                            lambda working: _file_media_saved_activations(working, "text", _relay_nested=True))
                            if not brain.working_attention_pager.scratch_budget_bytes else nullcontext())
                        # SFT uses the native masked pair objective below. The full
                        # prompt/reply transcript must not also train as plain text.
                        started = True
                        if not sft:
                            with resident:
                                measured, steps = _text_objective(brain, hosts, text, cue, token_limit, 1,
                                                                 stopped, boundary, source_sha)
                            if steps != (count + token_limit - 1) // (token_limit - 1):
                                raise RuntimeError("Connected Mini text lost a native byte-token training window")
                            weighted_loss += measured["loss"] * steps
                            windows += steps
                        weighted_cue.add_(cue, alpha=count)
                        learned_bytes += count
                        records += 1
                        for human, response in pairs:
                            boundary(f"Connected Mini {label} supervised response")
                            measured = _train_file_pair(brain, mount, hosts, human, response, dialogue_limit, boundary, label)
                            pair_count += 1
                            target_windows += measured["target_windows"]
                            targets += measured["target_tokens"]
                            weighted_loss += measured["loss"]
                        # Each region consumes the same targets. Count the
                        # normalized sequence once, never once per region.
                        trained = targets + (0 if sft else learned_bytes + records)
                        now = time.monotonic()
                        if job_id and (records == 1 or now - last_report >= .25):
                            last_report = now
                            live = coverage.as_dict()
                            live.update(trainedTokens=trained, tokenTimeMs=round((now - started_at) * 1000))
                            if goal is not None:
                                live["tokenGoal"] = goal
                            worker.notify("job-progress", brain_id=brain.brain_id, job_id=job_id,
                                progress=min(.99, coverage.processed_bytes / max(1, extent)),
                                message=f"Learning {label} record {records}",
                                data={"datasetProgress": {"currentRecord": records, "coverage": live}})
                if kind not in _SEEKABLE_KINDS:
                    require_consumed()
                consumed_census = None if ordered_rows is None else (records, learned_bytes, ordered_rows.digest())
                if kind in _DIALOGUE_KINDS:
                    consumed_census += (typed, pair_count, targets)
                if (not 0 < records == coverage.processed_records or coverage.processed_bytes != extent
                        or not _valid_geometry(kind, extent, records, windows, learned_bytes, sft=sft)
                        or consumed_census != census
                        or (kind in _DIALOGUE_KINDS and not _valid_dialogue_geometry(
                            records, learned_bytes, typed, pair_count, target_windows, targets))
                        or (kind in _SEEKABLE_KINDS and max(targets, windows + pair_count) > MAX_PARQUET_COUNT)
                        or not math.isfinite(weighted_loss)
                        or weighted_loss <= 0 or not bool(torch.isfinite(weighted_cue).all())
                        or any(before == _replay_publications((host,)) for before, host in zip(owners_before, hosts, strict=True))):
                    raise ValueError("Connected Mini text did not learn each original region over its complete source")
                boundary("Connected Mini whole text source association")
                local, _, source_label, assembly_suffix = _assembly_fields(content_sha256, kind)
                for host, vector in zip(hosts, (weighted_cue / learned_bytes).split(brain._mini_connected_cortex.vsa_widths), strict=True):
                    boundary("Connected Mini regional text source association")
                    assembly = host.memory.learn_vector(vector, fingerprint=content_sha256 + ":" + assembly_suffix,
                                                        kind="document", source="dataset", source_label=source_label, importance=.82)
                    if assembly["assembly_id"] != local:
                        raise ValueError("Connected Mini text association lost its original source identity")
                _require_assemblies(brain, regions, content_sha256, kind)
                receipt = {"transactionKey": transaction_key, "contentSha256": content_sha256, "sourceNameSha256": name_sha,
                           "sourceBytes": extent, "loss": weighted_loss / (windows + pair_count),
                           "records": records, "windows": windows,
                           "regions": regions}
                if kind != "text":
                    receipt["normalizedBytes"] = learned_bytes
                if kind in _DIALOGUE_KINDS:
                    receipt.update(zip(_DIALOGUE_GEOMETRY, (typed, pair_count, target_windows, targets), strict=True))
                if prepared_plugin is not None:
                    receipt["preparedPlugin"] = prepared_plugin
                if parser_alias is not None:
                    receipt["parserAlias"] = parser_alias
                brain.counters["training_steps"] += windows + pair_count
                brain.conversation.append("trace", [{"id": trace_id, "kind": f"connected-mini-file-{kind}-ingestion",
                    "created_at": _iso_now(), "attention_epoch": brain._attention_epoch(), kind + "Ingestion": receipt}])
                boundary("Connected Mini text native checkpoint")
                if kind in _SEEKABLE_KINDS:
                    require_consumed()  # Rehash the original held inode immediately before selecting the Root.
                mount.commit_checkpoint(worker, brain, trace_id, cancelled=checkpoint_cancelled)
            except BaseException:
                if started:
                    mount.retiring = True
                raise
        result = _response(brain, mount, trace_id, receipt, kind, retry=False)
        # Timing is observational, not part of the sealed native receipt.
        result["trainingTokens"] = {"trainedTokens": trained, "tokenGoal": trained,
                                    "tokenTimeMs": round((now - started_at) * 1000)}
        return result
