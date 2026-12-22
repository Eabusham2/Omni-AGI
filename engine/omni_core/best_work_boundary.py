"""Private candidates hand off at the first proposed executable action."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import re
from weakref import ref

from .native_action_protocol import action_fingerprint
from .utf8_text_boundary import Utf8TextBoundary


_DEFERRED_HANDOFF = ContextVar("omni_best_work_deferred_handoff", default=False)
_DEFERRED_START = ContextVar("omni_best_work_deferred_start", default=False)
_CONNECTED_MINI_SPAWN = ContextVar("omni_best_work_connected_mini_spawn", default=False)
_NATIVE_SPAWN_SOURCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_NATIVE_START_ARGUMENTS = {"objective", "workers", "bestWorkEnabled", "assemblyIds", "assemblyIdPage",
    "assemblyIdView", "sourceTurnId", "organic"}


@contextmanager
def best_work_deferred_handoff_scope(enabled, *, start_enabled=False, connected_mini_spawn=False):
    """The real chat owner must be able to release its writer at the checkpoint."""
    token = _DEFERRED_HANDOFF.set(enabled is True)
    start_token = _DEFERRED_START.set(start_enabled is True)
    mini_token = _CONNECTED_MINI_SPAWN.set(connected_mini_spawn is True)
    try:
        yield
    finally:
        _CONNECTED_MINI_SPAWN.reset(mini_token)
        _DEFERRED_START.reset(start_token)
        _DEFERRED_HANDOFF.reset(token)


def best_work_deferred_start_enabled():
    return _DEFERRED_START.get()


def best_work_deferred_request_flags(params):
    spawn, start = (params.get(name, False) for name in ("bestWorkDeferredHandoff", "bestWorkDeferredStart"))
    if type(spawn) is not bool or type(start) is not bool:
        raise ValueError("params.bestWorkDeferredHandoff and params.bestWorkDeferredStart must be boolean")
    return spawn, start


def best_work_episode_id(turn_id, *parts):
    return "best-work-" + hashlib.sha256(repr((turn_id, *parts)).encode("utf-8")).hexdigest()[:32]


def executable_action(action):
    kind = action.get("kind")
    return kind in {"tool", "imagine", "agent", "evolve"} or (
        kind == "learn" and action.get("arguments", {}).get("inputs") is not None)


def best_work_queued_neural_recipe(arguments):
    if arguments.get("candidateKind") == "neural" and "sourceEdits" not in arguments:
        if arguments.get("practice") is True and arguments.get("nap", False) is False:
            return "practice"
        if arguments.get("nap") is True and arguments.get("practice", False) is False:
            return "nap"
    return None


def best_work_inline_protocol(action):
    """Only routes that can return without reentering the active parent writer."""
    kind = action.get("kind")
    arguments = action.get("arguments", {})
    if kind == "agent" and (action.get("toolId"), action.get("action")) == ("agent.fork", "start") \
            and arguments.get("backend") == "helper":
        return "agent.fork", "start"
    if kind == "learn" and arguments.get("inputs") is not None:
        return "data.learn", "start"
    if kind == "evolve" and action.get("action") == "propose" and isinstance(arguments, dict):
        # These exact tools return an immutable job receipt without entering
        # the writer. The queued job waits for this same reply to commit.
        objective = arguments.get("objective")
        if not isinstance(objective, str) or not objective.strip() or "\x00" in objective:
            return None
        if action.get("toolId") == "brain.weights" and isinstance(arguments.get("weightPatch"), dict):
            return "brain.weights", "propose"
        if action.get("toolId") == "source.self-modify" and best_work_queued_neural_recipe(arguments) is not None:
            return "source.self-modify", "propose"
    return None


def best_work_deferred_protocol(action):
    if not isinstance(action, dict) or (action.get("kind"), action.get("toolId")) != ("agent", "agent.fork"):
        return None
    operation = action.get("action")
    arguments = action.get("arguments")
    if not isinstance(arguments, dict):
        return None
    objective = arguments.get("objective")
    if not isinstance(objective, str) or "\x00" in objective or not objective.strip():
        return None
    if operation == "spawn" and arguments.get("backend") in (None, "native"):
        return "agent.fork", "spawn"
    if operation != "start" or set(arguments) - _NATIVE_START_ARGUMENTS or not objective.replace("\ufeff", "").strip():
        return None
    try:
        objective.encode("utf-8")
    except UnicodeError:
        return None
    workers = arguments.get("workers", 1)
    if (type(workers) not in (int, float) or not 1 <= workers <= (1 << 53) - 1 or workers != int(workers)
            or type(arguments.get("bestWorkEnabled", False)) is not bool):
        return None
    return "agent.fork", "start"


def best_work_deferred_action_enabled(action, *, spawn, start, connected_mini_spawn=False):
    protocol = best_work_deferred_protocol(action)
    if connected_mini_spawn and protocol == ("agent.fork", "spawn") and "forkFromAgentId" in action["arguments"]:
        source = action["arguments"]["forkFromAgentId"]
        return spawn and type(source) is str and _NATIVE_SPAWN_SOURCE.fullmatch(source) is not None and not source.startswith("sidechat-")
    return protocol is not None and (spawn if protocol[1] == "spawn" else start)


def pending_best_work_deferred_action(worker_state):
    """Read the single unresolved, originally emitted handoff from a sealed worker frontier."""
    inbox = worker_state.get("inbox") or {}
    awaiting, expected = inbox.get("awaiting", ()), inbox.get("expected", {})
    pending = None
    for action in worker_state.get("actions", ()):
        if action.get("bestWorkDeferredResult") is not True:
            continue
        identifier, protocol = action.get("actionId"), best_work_deferred_protocol(action)
        if (type(identifier) is not str or not re.fullmatch(r"[a-f0-9]{32}", identifier)
                or protocol is None or action.get("bestWorkInlineResult") is True
                or expected.get(identifier) != list(protocol)):
            raise ValueError("saved Best Work handoff lost its exact selected action/inbox ownership")
        if identifier in awaiting:
            if pending is not None:
                raise ValueError("one saved Best Work frontier cannot await multiple handoffs")
            pending = identifier
    return pending


# Stock operations whose reply comes from a host effect, not the held
# brain writer. Undeclared extensions keep their existing bounded behavior.
_SELECTED_HOST_RESULT_ROUTES = {
    "system.files": frozenset({"list", "list-next", "read", "read-segment", "read-all", "read-next",
        "search", "search-next", "close", "write"}),
    "system.shell": frozenset({"run", "capabilities"}),
    "web.search": frozenset({"search"}),
    "web.fetch": frozenset({"fetch"}),
    "rag": frozenset({"folder", "page", "search"}),
    "task.attachments": frozenset({"list", "read", "inspect"}),
    "utility.calculate": frozenset({"evaluate"}),
    "system.time": frozenset({"now"}),
}


def best_work_requires_live_host_result(tool_id, action):
    tool_id = {"windows.files": "system.files", "windows.powershell": "system.shell"}.get(tool_id, tool_id)
    return action in _SELECTED_HOST_RESULT_ROUTES.get(tool_id, ())


def best_work_waits_for_action(action):
    kind = action.get("kind")
    if kind == "tool":
        # Native unlearning receipts cannot be fed into the same turn.
        tool_id, operation = action.get("toolId"), action.get("action")
        if (tool_id == "brain.weights" and operation in {"unlearn", "unlearn-status", "unlearn-stop"}
                or (tool_id, operation) == ("studio.activity", "set")):
            return False
        if best_work_requires_live_host_result(tool_id, operation):
            action["bestWorkInlineResult"] = True
        return True
    if kind == "imagine":
        return True
    if best_work_inline_protocol(action) is not None:
        action["bestWorkInlineResult"] = True
        return True
    if best_work_deferred_action_enabled(action, spawn=_DEFERRED_HANDOFF.get(), start=_DEFERRED_START.get(),
                                         connected_mini_spawn=_CONNECTED_MINI_SPAWN.get()):
        action["bestWorkDeferredResult"] = True
        return True
    return False


class PrivateEffectBoundary:
    def __init__(self, action=None):
        self.action = action

    def __call__(self, action):
        if self.action is None and executable_action(action):
            self.action = action
        return self.action is not None


_PONDER_ID_FIELDS = ("actionId", "selectionStep", "selectionPhase", "selectionDecision")
_PONDER_POINT_FIELDS = {*_PONDER_ID_FIELDS, "cueSha256", "inputLength", "emissionStart", "tail"}


def _ponder_identity(value):
    if type(value) is not dict:
        return None
    identifier, step, phase, decision = (value.get(key) for key in _PONDER_ID_FIELDS)
    if (type(identifier) is not str or re.fullmatch(r"[a-f0-9]{32}", identifier) is None
            or type(step) is not int or step < 0
            or type(phase) is not str or phase != ("mid-generation" if step else "pre-speech")
            or type(decision) is not int or decision < 0):
        return None
    return identifier, step, phase, decision


def _valid_ponder_position(input_length, emission_start, step):
    return (type(input_length) is int and input_length > 0 and type(emission_start) is int
        and type(step) is int and step >= 0 and emission_start >= input_length
        and 0 <= input_length + step - emission_start <= 3)


def _valid_ponder_tail(tail):
    if (type(tail) not in (list, tuple) or len(tail) > 3
            or any(type(value) is not int or not 0 <= value <= 255 for value in tail)):
        return False
    if not tail:
        return True
    wire = Utf8TextBoundary()
    try:
        for byte in tail:
            wire.accept(byte + wire.byte_offset)
            if wire.complete:
                return False
    except ValueError:
        return False
    return True


def _unpublished_ponder_tail(generated, emission_start, input_length, step):
    import torch

    if (not _valid_ponder_position(input_length, emission_start, step)
            or type(generated) is not torch.Tensor or generated.dtype != torch.long
            or generated.layout != torch.strided or generated.device.type == "meta"
            or generated.shape != (1, input_length + step)):
        return None
    if emission_start == input_length + step:
        return []
    tail = [token - Utf8TextBoundary.byte_offset for token in generated[0, emission_start:].tolist()]
    return tail if _valid_ponder_tail(tail) else None


def _ponder_cue_sha256(cue):
    import torch

    if (type(cue) is not torch.Tensor or cue.layout != torch.strided or not cue.is_floating_point()
            or cue.device.type == "meta" or not cue.numel()):
        return None
    # Reinterpret the logical tensor as bytes (including BF16 and signed
    # zero), never cast its values to floats or stringify them.
    native = cue.detach().resolve_neg().cpu().contiguous().reshape(-1).view(torch.uint8)
    shape_and_type = json.dumps([str(cue.dtype), list(cue.shape)], separators=(",", ":")).encode("ascii")
    digest = hashlib.sha256(b"omni-best-work-ponder-cue-v1\0" + shape_and_type + b"\0")
    digest.update(memoryview(native.numpy()))
    return digest.hexdigest()


def capture_ponder_point(action, cue, generated, emission_start, input_length, step):
    """Seal one private Ponder checkpoint without retaining its cue or draft."""
    identity = _ponder_identity(action)
    if identity is None or action.get("kind") != "ponder" or type(step) is not int or identity[1] != step:
        return None
    tail = _unpublished_ponder_tail(generated, emission_start, input_length, step)
    if tail is None:
        return None
    digest = _ponder_cue_sha256(cue)
    if digest is None:
        return None
    return {**dict(zip(_PONDER_ID_FIELDS, identity)), "cueSha256": digest,
        "inputLength": input_length, "emissionStart": emission_start, "tail": tail}


def _copy_ponder_point(point):
    return {**point, "tail": list(point["tail"])}


def validate_ponder_points(values):
    """Return unaliased receipts in their original per-branch decision order."""
    if type(values) not in (tuple, list):
        raise ValueError("invalid saved Best Work Ponder checkpoints")
    checked, identifiers = [], set()
    for point in values:
        identity = _ponder_identity(point)
        if identity is None or set(point) != _PONDER_POINT_FIELDS:
            raise ValueError("invalid saved Best Work Ponder checkpoint identity")
        identifier, step, _, decision = identity
        input_length, emission_start, tail, digest = (point[key]
            for key in ("inputLength", "emissionStart", "tail", "cueSha256"))
        if (identifier in identifiers or not _valid_ponder_position(input_length, emission_start, step)
                or not _valid_ponder_tail(tail) or len(tail) != input_length + step - emission_start
                or type(digest) is not str or re.fullmatch(r"[a-f0-9]{64}", digest) is None):
            raise ValueError("invalid or ambiguous saved Best Work Ponder checkpoint")
        if checked:
            previous = checked[-1]
            if (decision <= previous["selectionDecision"] or step < previous["selectionStep"]
                    or input_length != previous["inputLength"] or emission_start < previous["emissionStart"]
                    or (emission_start == previous["emissionStart"] and
                        list(tail[:len(previous["tail"])]) != previous["tail"])
                    or previous["emissionStart"] < emission_start <= input_length + previous["selectionStep"]):
                raise ValueError("saved Best Work Ponder checkpoints changed native frontier order")
        checked.append(_copy_ponder_point(point))
        identifiers.add(identifier)
    return tuple(checked)


class SelectedReplayWitness:
    """Compare the private winner's exact public token prefix before exposing it.

    Borrow the selected tensor rather than copying a potentially long draft.
    Read small retained pages so replay on a device does not need a new
    device-to-host read of the expected prefix for every visible token.
    """
    _PAGE_TOKENS = 128

    def __init__(self, boundary, prompt, selected, *, equal, retained=None, emission_end=None):
        self._boundary = ref(boundary)
        self.selected = selected
        self.end = self.prompt_length = int(prompt.shape[1])
        self._page_start, self._page = -1, ()
        if selected.shape[1] < self.end or not equal(prompt, selected[:, :self.end]):
            raise RuntimeError("deterministic selected-branch replay diverged from the original prompt")
        if any(point["inputLength"] != self.prompt_length or point["emissionStart"] > selected.shape[1]
                for point in boundary._ponder_points):
            raise ValueError("Best Work Ponder checkpoint lies outside the chosen publication frontier")
        conditioned = boundary.ponder_conditioned_point
        if conditioned is not None:
            cut = conditioned["emissionStart"]
            step = conditioned["selectionStep"]
            if (retained is None or type(emission_end) is not int or not cut <= emission_end <= retained.shape[1]
                    or not equal(prompt, retained[:, :self.prompt_length])
                    or _unpublished_ponder_tail(retained[:, :self.prompt_length + step],
                        cut, self.prompt_length, step) != conditioned["tail"]):
                raise ValueError("Best Work replay lost its accepted Ponder frontier")
            self._record_retained(retained, cut)
        elif retained is not None and self.pinned:
            if type(emission_end) is not int or not self.end <= emission_end <= retained.shape[1]:
                raise ValueError("Best Work replay has an invalid retained publication frontier")
            self._record_retained(retained, emission_end)
        boundary.prefix_witness = self

    @property
    def pinned(self):
        boundary = self._boundary()
        return boundary is not None and not boundary.allows_changed_suffix

    def _record_retained(self, retained, emission_end):
        for start in range(self.end, emission_end, self._PAGE_TOKENS):
            end = min(start + self._PAGE_TOKENS, emission_end)
            self._record_visible(retained[0, start:end].tolist(), end - self.prompt_length - 1)

    def record_visible(self, token_ids, step):
        if self.pinned:
            self._record_visible(token_ids, step)

    def _record_visible(self, token_ids, step):
        end = self.prompt_length + int(step) + 1
        start = end - len(token_ids)
        if not token_ids or start != self.end or end > self.selected.shape[1]:
            raise RuntimeError("deterministic selected-branch replay diverged before publication")
        for offset, token in enumerate(token_ids, start):
            if not self._page_start <= offset < self._page_start + len(self._page):
                self._page_start = offset
                self._page = self.selected[0, offset:offset + self._PAGE_TOKENS].tolist()
            if token != self._page[offset - self._page_start]:
                raise RuntimeError("deterministic selected-branch replay diverged before publication")
        self.end = end

    def require_action_frontier(self):
        if self.pinned and self.end != self.selected.shape[1]:
            raise RuntimeError("Best Work selected replay did not publish its chosen prefix before action")


class SelectedEffectBoundary:
    """Validate the chosen frontier before the live owner can publish an effect."""
    def __init__(self, action, ponder_points=()):
        self.action = action
        self.crossed = False
        self.awaiting = None
        self.world_changed = False
        self.prefix_witness = None
        self._ponder_points = validate_ponder_points(ponder_points)
        self._ponder_by_id = {point["actionId"]: point for point in self._ponder_points}
        self._opened_ponder = self._conditioned_ponder = None

    @property
    def ponder_points(self):
        return tuple(_copy_ponder_point(point) for point in self._ponder_points)

    @property
    def ponder_conditioned_at(self):
        return None if self._conditioned_ponder is None else self._conditioned_ponder["selectionStep"]

    @property
    def ponder_conditioned_point(self):
        return None if self._conditioned_ponder is None else _copy_ponder_point(self._conditioned_ponder)

    @property
    def allows_changed_suffix(self):
        return self.crossed or self.world_changed or self._conditioned_ponder is not None

    def can_open_ponder(self, action, cue, frontier):
        """Only the selected, published and exact raw frontier can open search."""
        self._opened_ponder = None
        witness = self.prefix_witness
        if (not self._ponder_points or type(witness) is not SelectedReplayWitness
                or witness._boundary() is not self or not witness.pinned
                or type(frontier) is not tuple or len(frontier) != 4):
            return False
        identity = _ponder_identity(action)
        if identity is None or action.get("kind") != "ponder":
            return False
        point = self._ponder_by_id.get(identity[0])
        if (point is None or identity != _ponder_identity(point)
                or witness.prompt_length != point["inputLength"] or witness.end != point["emissionStart"]
                or capture_ponder_point(action, cue, *frontier) != point):
            return False
        self._opened_ponder = point, witness
        return True

    def accept_ponder_conditioning(self, step):
        """Only actual acceptance, not opening or attempting search, unpins replay."""
        if type(step) is int and step == self.ponder_conditioned_at:
            return  # Additional accepted phases belonging to this same live Ponder.
        opened, self._opened_ponder = self._opened_ponder, None
        if type(step) is not int or self.allows_changed_suffix or opened is None:
            raise ValueError("Best Work selected replay cannot accept unverified Ponder conditioning")
        point, witness = opened
        if (point["selectionStep"] != step or witness is not self.prefix_witness or not witness.pinned
                or witness.end != point["emissionStart"]):
            raise ValueError("Best Work selected replay cannot accept unverified Ponder conditioning")
        self._conditioned_ponder = point

    def check(self, action):
        if self.allows_changed_suffix or not executable_action(action):
            return
        if (self.action is None or action.get("selectionStep") != self.action.get("selectionStep")
                or action_fingerprint(action) != action_fingerprint(self.action)):
            raise RuntimeError("Best Work selected replay proposed a different executable action")
        if self.prefix_witness is not None:
            self.prefix_witness.require_action_frontier()
        self.crossed = True
        self.prefix_witness = None
        if best_work_waits_for_action(action):
            self.awaiting = action["actionId"]

    def take_wait(self):
        awaiting, self.awaiting = self.awaiting, None
        return awaiting

    def state(self):
        return {"action": self.action, "crossed": self.crossed, "awaiting": self.awaiting,
                "worldChanged": self.world_changed,
                **({"ponderPoints": list(self.ponder_points), "ponderConditionedAt": self.ponder_conditioned_at,
                    "ponderConditionedActionId": (None if self._conditioned_ponder is None
                        else self._conditioned_ponder["actionId"])} if self._ponder_points else {})}

    @classmethod
    def restore(cls, state):
        legacy = {"action", "crossed", "awaiting", "worldChanged"}
        if (type(state) is not dict or set(state) not in (legacy,
                    legacy | {"ponderPoints", "ponderConditionedAt", "ponderConditionedActionId"})
                or state["action"] is not None and (type(state["action"]) is not dict or not executable_action(state["action"]))
                or type(state["crossed"]) is not bool or type(state["worldChanged"]) is not bool
                or state["action"] is None and state["crossed"]
                or state["awaiting"] is not None and (not state["crossed"] or state["awaiting"] != state["action"].get("actionId"))):
            raise ValueError("Invalid selected Best Work effect continuation")
        result = cls(state["action"], ponder_points=state.get("ponderPoints", ()))
        result.crossed, result.awaiting, result.world_changed = state["crossed"], state["awaiting"], state["worldChanged"]
        if "ponderPoints" in state:
            step, identifier = state["ponderConditionedAt"], state["ponderConditionedActionId"]
            point = result._ponder_by_id.get(identifier) if type(identifier) is str else None
            if (not result._ponder_points or (step is not None or identifier is not None)
                    and (point is None or type(step) is not int or step != point["selectionStep"] or result.crossed)):
                raise ValueError("Invalid selected Best Work Ponder conditioning continuation")
            result._conditioned_ponder = point
        return result
