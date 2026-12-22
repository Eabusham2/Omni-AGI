"""Reader for app-staged, single-pair JSONL. Never fall back to general text."""

from contextlib import ExitStack, closing
import hashlib
import json
import re

from .datasets import DatasetCoverage, DatasetRecord
from .text_spool import INLINE_TEXT_BYTES


def _unique_object(fields):
    value = dict(fields)
    if len(value) != len(fields):
        raise ValueError("duplicate SFT field")
    return value


def _record(raw, name, ordinal, expected_id):
    try:
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if (type(row) is not dict or set(row) != {"omniSft", "messages"} or row["omniSft"] != expected_id
                or type(row["messages"]) is not list or len(row["messages"]) != 2):
            raise ValueError
        for message, role in zip(row["messages"], ("user", "assistant")):
            if (type(message) is not dict or set(message) != {"role", "content"} or message["role"] != role
                    or type(message["content"]) is not str or not message["content"].strip()
                    or "\x00" in message["content"]):
                raise ValueError
            message["content"].encode("utf-8", "strict")
    except (ValueError, RecursionError):
        raise ValueError("SFT row %d needs the staged selection's exact user/assistant pair" % ordinal) from None
    human, answer = (message["content"] for message in row["messages"])
    # The joined view is used only for Connected Mini's source geometry and
    # order witness. Both learners read the exact, untrimmed pair below.
    return DatasetRecord("human: %s\nbrain: %s" % (human, answer), "%s#line-%d" % (name, ordinal), len(raw),
        provenance={"format": "typed-dialogue", "omniSft": expected_id,
                    "dialoguePairs": [{"human": human, "brain": answer}]})


def iter_sft_records(stream, name, coverage, *, policy, check, expected_id, digest=None):
    """One admitted pair at a time, also on non-seekable verified streams.

    Large rows stay in their staged source until each further block has
    room for the JSON buffer, Unicode strings, joined view and UTF-8 copies.
    Keep all grants through consumption of that row's native exact windows.
    """
    if not re.fullmatch(r"sft-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", expected_id):
        raise ValueError("invalid SFT selection identity")
    coverage.discovered_files += 1
    ordinal = 0
    block = INLINE_TEXT_BYTES
    with policy.reserve_ram(32 * block, "SFT typed pair parser"):
        while True:
            check()
            piece = stream.readline(block)
            if not piece:
                break
            ordinal += 1
            with ExitStack() as extra:
                raw = bytearray(piece)
                while len(piece) == block and not piece.endswith(b"\n"):
                    check()
                    extra.enter_context(policy.reserve_ram(32 * block, "SFT oversized typed pair"))
                    piece = stream.readline(block)
                    raw.extend(piece)
                if digest is not None:
                    digest.update(raw)
                record = _record(raw, name, ordinal, expected_id)
                del raw
                coverage.discovered_records += 1
                coverage.processed_records += 1
                coverage.processed_bytes += record.bytes_read
                coverage.modality_counts["text"] = coverage.modality_counts.get("text", 0) + 1
                yield record
                del record
    if not ordinal:
        raise ValueError("SFT selection contains no pairs")
    coverage.completed_files += 1


def preflight_sft(path, policy, check):
    """Validate the entire selection during the mandatory pre-learning hash."""
    coverage, digest = DatasetCoverage(), hashlib.sha256()
    target_tokens = 0
    with path.open("rb") as stream, closing(iter_sft_records(
            stream, path.name, coverage, policy=policy, check=check, expected_id=path.stem, digest=digest)) as records:
        for record in records:
            target_tokens += len(record.provenance["dialoguePairs"][0]["brain"].encode("utf-8")) + 1
            del record
    return digest.hexdigest(), coverage.processed_records, target_tokens


def validate_ultra_resume(brain):
    """Ultra commits its cursor with the complete native host, not legacy shards."""
    from .ultra_complete_state import owned_complete_state, validate_ingestion_joint, validate_parent
    from .ultra_whole_brain_catalog import _Scratch
    from .whole_brain_catalog import read_owned_json

    owner = owned_complete_state(brain)
    with _Scratch(owner.resources, owner._retain) as scratch:
        metadata, _ = read_owned_json(brain.engine_path, "brain.json", admit=scratch.admit)
        pointer, body = validate_parent(metadata, brain.brain_id)
        saved = owner.host_store.load(pointer, lazy=True)
        binding = saved["binding"]
        if (metadata["ultra_state"] != brain.ultra_state_manifest or saved["brainId"] != brain.brain_id
                or saved["metadata"] != body or body.get("ingestion_joint_generation") != brain.ingestion_joint_generation
                or binding["neural"] != brain.mutable_state_manifest or binding["memory"] != brain.memory.persistence_manifest
                or binding["parameterChecksum"] != brain.parameter_checksum()):
            raise ValueError("SFT cursor does not match the current complete Ultra checkpoint")
        validate_ingestion_joint(brain, body, binding)
