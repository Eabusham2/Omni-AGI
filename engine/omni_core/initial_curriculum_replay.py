"""One exact, ordinary-learning tail pass without replacing the frozen origin.

The existing capability RPC, owner, Save and failure recovery own this operation.
The declaration identifies source DATA; it cannot supply replacement examples.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Mapping

from .ground_up import (
    GROUND_UP_ACTION_EXAMPLES,
    GROUND_UP_TOOL_NEGATIVE_EXAMPLES,
    GROUND_UP_TOOL_TRAJECTORIES,
    current_ground_up_curriculum_manifest,
    resolve_ground_up_curriculum_manifest,
)


REPLAY_FORMAT = "omni-native-origin-curriculum-replay"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(_canonical(value).encode("utf8")).hexdigest()


def _is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _action_training_applied(action):
    # All four native trainers use this success envelope. Calibration is a
    # measured confidence margin, not evidence that an optimizer update ran.
    return (isinstance(action, Mapping)
            and action.get("examples") == len(GROUND_UP_ACTION_EXAMPLES)
            and type(action.get("steps")) is int and action["steps"] > 0
            and action.get("applied") is True and action.get("rolledBack") is False
            and "failure" not in action and "failureType" not in action)


def _tool_training_applied(tool):
    if not isinstance(tool, Mapping):
        return False
    route, arguments = tool.get("routeHeadTraining"), tool.get("argumentSyntaxTraining")

    def executed(result):
        # Route/argument trainers report executed steps, not an applied flag.
        # Their ready fields measure confidence and are deliberately not gates.
        return (isinstance(result, Mapping)
                and type(result.get("steps")) is int and result["steps"] > 0
                and result.get("applied", True) is True and result.get("rolledBack", False) is False
                and all(key not in result for key in ("reason", "failure", "failureType")))

    return (tool.get("recordsVisited") == len(GROUND_UP_TOOL_TRAJECTORIES) + len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)
            and tool.get("perActionCoverage") is True
            and executed(route)
            and route.get("records") == len(GROUND_UP_TOOL_TRAJECTORIES) + len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)
            and executed(arguments) and type(arguments.get("records")) is int
            and 0 < arguments["records"] <= len(GROUND_UP_TOOL_TRAJECTORIES))


def declared_initial_curriculum_replay():
    curriculum = current_ground_up_curriculum_manifest()
    groups = []
    for name, rows in (("action-examples", GROUND_UP_ACTION_EXAMPLES),
                       ("tool-trajectories", GROUND_UP_TOOL_TRAJECTORIES),
                       ("negative-tool-examples", GROUND_UP_TOOL_NEGATIVE_EXAMPLES)):
        payload = "\n".join(_canonical(row) for row in rows).encode("utf8")
        groups.append({"id": name, "records": len(rows), "bytes": len(payload),
                       "sha256": hashlib.sha256(payload).hexdigest()})
    body = {"format": REPLAY_FORMAT, "version": 1, "id": "omni-native-origin-final-replay-1",
            "sourceKind": "project-authored-declared-examples", "executedHostActions": False,
            "preferenceLabels": False, "rewardModel": False,
            "curriculumId": curriculum["id"], "curriculumSha256": curriculum["sha256"],
            "sourceGroups": groups, "recordsExpected": sum(row["records"] for row in groups)}
    return {**body, "sha256": _sha(body)}


def _validate_receipt(receipt, pack, manifest):
    groups = {"actionExamples": len(GROUND_UP_ACTION_EXAMPLES),
              "toolTrajectories": len(GROUND_UP_TOOL_TRAJECTORIES),
              "negativeToolExamples": len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)}
    if (not isinstance(receipt, Mapping)
            or receipt.get("format") != "omni-supplementary-capability-receipt"
            or receipt.get("version") != 1 or receipt.get("packId") != pack["id"]
            or receipt.get("packSha256") != pack["sha256"]
            or receipt.get("curriculumSha256") != pack["curriculumSha256"]
            or receipt.get("originTrainingManifestSha256") != manifest.get("contentSha256")
            or not _is_sha(receipt.get("originTrainingManifestSha256"))
            or receipt.get("recordsVisited") != pack["recordsExpected"]
            or receipt.get("recordGroupsVisited") != groups
            or receipt.get("sourceGroups") != pack["sourceGroups"]
            or receipt.get("fullCurriculumReplay") is not True
            or receipt.get("headOnlyMaintenance") is not False
            or receipt.get("ordinaryMemoryAndCorticalLearning") is not True
            or not _action_training_applied(receipt.get("actionTraining"))
            or not _tool_training_applied(receipt.get("toolCurriculum"))
            or receipt.get("frozenOriginReplaced") is not False
            or receipt.get("complete") is not True
            or receipt.get("executedHostActions") is not False
            or receipt.get("groundingEnabledByDeclaration") is not False
            or _sha({key: value for key, value in receipt.items() if key != "sha256"}) != receipt.get("sha256")):
        raise ValueError("saved exact initial-curriculum replay receipt failed validation")


def teach_initial_curriculum_replay(brain: Any, pack, *, cancel_check=None, commit):
    expected = declared_initial_curriculum_replay()
    if not isinstance(pack, Mapping) or dict(pack) != expected:
        raise ValueError("exact initial-curriculum replay declaration failed integrity validation")
    manifest = brain.ground_up_training_manifest
    resolved = resolve_ground_up_curriculum_manifest(manifest)
    if (brain.config.origin_kind != "ground-up" or resolved is None
            or not _is_sha(manifest.get("contentSha256"))
            or resolved["id"] != expected["curriculumId"]
            or resolved["sha256"] != expected["curriculumSha256"]
            or not brain._verify_ground_up_action_origin()):
        raise RuntimeError("exact initial-curriculum replay requires its authenticated original native origin")
    receipts = brain.supplementary_capability_receipts
    prior = receipts.get(pack["sha256"])
    if prior is not None:
        _validate_receipt(prior, pack, manifest)
        return {**copy.deepcopy(prior), "duplicate": True}

    def boundary():
        if cancel_check is not None and cancel_check():
            raise InterruptedError("exact initial-curriculum replay stopped before its final checkpoint")

    boundary()
    before = brain.parameter_checksum()
    before_steps = int(brain.counters.get("training_steps", 0))
    tool = brain._train_starter_tool_curriculum(
        source="built-in-tool-curriculum", source_label=expected["curriculumId"],
        kind_prefix="initial-final-replay", trajectories=GROUND_UP_TOOL_TRAJECTORIES,
        negative_examples=GROUND_UP_TOOL_NEGATIVE_EXAMPLES, files_tool_id="system.files")
    boundary()
    if not _tool_training_applied(tool):
        raise RuntimeError("exact initial-curriculum replay tool route/argument training was not applied to its available records")
    action = brain._train_starter_action_policy()
    boundary()
    if (tool.get("recordsVisited") != len(GROUND_UP_TOOL_TRAJECTORIES) + len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)
            or tool.get("perActionCoverage") is not True or action.get("examples") != len(GROUND_UP_ACTION_EXAMPLES)):
        raise RuntimeError("exact initial-curriculum replay did not visit every original record")
    if not _action_training_applied(action):
        raise RuntimeError("exact initial-curriculum replay action training was not applied without rollback or failure")
    after = brain.parameter_checksum()
    steps = max(0, int(brain.counters.get("training_steps", 0)) - before_steps)
    receipt = {"format": "omni-supplementary-capability-receipt", "version": 1,
               "packId": pack["id"], "packSha256": pack["sha256"],
               "curriculumSha256": expected["curriculumSha256"],
               "originTrainingManifestSha256": manifest.get("contentSha256"),
               "recordsVisited": expected["recordsExpected"],
               "recordGroupsVisited": {"actionExamples": len(GROUND_UP_ACTION_EXAMPLES),
                   "toolTrajectories": len(GROUND_UP_TOOL_TRAJECTORIES),
                   "negativeToolExamples": len(GROUND_UP_TOOL_NEGATIVE_EXAMPLES)},
               "sourceGroups": expected["sourceGroups"], "toolCurriculum": tool, "actionTraining": action,
               "parameterSteps": steps, "candidateAccepted": True, "protectedOwners": [],
               "parameterChecksumBefore": before, "parameterChecksumAfter": after,
               "parametersChanged": before != after, "ordinaryMemoryAndCorticalLearning": True,
               "corticalLearningEnabled": bool(brain.config.online_learning),
               "fullCurriculumReplay": True, "headOnlyMaintenance": False,
               "frozenOriginReplaced": False, "complete": True,
               "executedHostActions": False, "groundingEnabledByDeclaration": False,
               "capabilityOutcomeVerified": False, "readinessQuizExecuted": False,
               "sameBrain": True, "sourceKind": expected["sourceKind"],
               "preferenceLabels": False, "rewardModel": False, "hiddenPrompt": False}
    receipt["sha256"] = _sha(receipt)
    _validate_receipt(receipt, pack, manifest)
    brain.supplementary_capability_receipts = {**receipts, pack["sha256"]: receipt}
    try:
        # The same ordinary Save publishes learned state and its duplicate gate.
        commit(receipt)
    except BaseException:
        # The RPC owner reloads the actual committed generation, including an
        # acknowledgement lost after publication. Never retain an unsaved gate.
        brain.supplementary_capability_receipts = receipts
        raise
    return {**copy.deepcopy(receipt), "duplicate": False}
