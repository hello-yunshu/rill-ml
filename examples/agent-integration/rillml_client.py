#!/usr/bin/env python3
"""Minimal JSONL client for the real `rill-adaptive serve` preview process.

Standard library only. One caller at a time owns one process and one fixed
scope (--client-name/--partition). This is not a Stable runtime IPC client and
does not perform authentication, sandboxing, tool execution or reward inference.

Wire quirks of the current preview binary are handled here:
- EvidenceState and QueryReceipt use camelCase; decide/feedback receipts are
  manually emitted with snake_case outer fields.
- Views/outcomes use scenarioId and actualCost/actualLatency/slaTimeout.
- predict returns a bare action id or null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

MAX_FRAME = 1024 * 1024
MAX_REQUEST_ID = 128
MAX_STATE_READ = 16 * 1024 * 1024
EVIDENCE_KEYS = {
    "modelIdentity",
    "decisionEpoch",
    "stateRevision",
    "learningUpdates",
    "durableSha256",
}
SCOPE_KEYS = {"clientIdentityName", "partitionKey"}


class RillError(Exception):
    """Base error. `unknown` means the operation may nevertheless have committed."""

    unknown = False

    def __init__(self, message: str, *, request_id: Optional[str] = None):
        super().__init__(message)
        self.request_id = request_id


class LocalValidationError(RillError):
    pass


class ProtocolError(RillError):
    pass


class TransportError(RillError):
    def __init__(self, message: str, *, request_id: Optional[str] = None, unknown: bool = False):
        super().__init__(message, request_id=request_id)
        self.unknown = unknown


class RequestUnknown(TransportError):
    """Timeout/EOF/framing failure after a request was sent; do not assume rejected."""


class RemoteError(RillError):
    def __init__(
        self,
        code: str,
        message: str,
        retryable: Optional[bool],
        *,
        request_id: Optional[str] = None,
        raw: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__(f"{code}: {message}", request_id=request_id)
        self.code = code
        self.retryable = retryable
        self.raw = dict(raw or {})
        # The Rust write-rename-fsync path can fail after a rename. A response
        # error therefore cannot prove that no snapshot became visible.
        self.unknown = code in {"durable_commit_failed", "unknown_commit"}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": str(self),
            "retryable": self.retryable,
            "unknown": self.unknown,
            "request_id": self.request_id,
        }


@dataclass
class PendingDecision:
    decision_id: str
    request_id: str
    action_id: str
    epoch: int
    decision_revision: int
    selected_features: list[float]
    status: str = "pending"
    feedback_request_id: Optional[str] = None


@dataclass
class ScopeState:
    client_name: str
    partition: str
    model_identity: Optional[str] = None
    epoch: Optional[int] = None
    revision: Optional[int] = None
    learning_updates: Optional[int] = None
    durable_sha256: Optional[str] = None
    decisions: Dict[str, PendingDecision] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str]:
        return (self.client_name, self.partition)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "scope": {"client_identity_name": self.client_name, "partition_key": self.partition},
            "model_identity": self.model_identity,
            "decision_epoch": self.epoch,
            "state_revision": self.revision,
            "learning_updates": self.learning_updates,
            "durable_sha256": self.durable_sha256,
            "decisions": {
                did: {
                    "decision_id": d.decision_id,
                    "request_id": d.request_id,
                    "action_id": d.action_id,
                    "epoch": d.epoch,
                    "decision_revision": d.decision_revision,
                    "selected_features": list(d.selected_features),
                    "status": d.status,
                    "feedback_request_id": d.feedback_request_id,
                }
                for did, d in self.decisions.items()
            },
        }


def _request_id(value: Optional[str]) -> str:
    rid = value or uuid.uuid4().hex
    if not isinstance(rid, str) or not rid or len(rid.encode("utf-8")) > MAX_REQUEST_ID:
        raise LocalValidationError("request_id must be a nonempty string of at most 128 UTF-8 bytes")
    return rid


def _committed_protocol_error(client: "RillAdaptiveClient", rid: str, message: str) -> RequestUnknown:
    """A valid mutation response with an unexpected schema may have committed."""
    client._unresolved = {
        "request_id": rid,
        "method": "mutation",
        "fields": {},
        "reason": "invalid_success_receipt",
    }
    client._recovery_required = True
    return RequestUnknown(message, request_id=rid)


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ProtocolError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def normalize_evidence(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != EVIDENCE_KEYS:
        raise ProtocolError(f"invalid EvidenceState fields: {sorted(raw) if isinstance(raw, dict) else raw!r}")
    digest = raw["durableSha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ProtocolError("invalid durableSha256")
    return {
        "model_identity": raw["modelIdentity"],
        "decision_epoch": _integer(raw["decisionEpoch"], "decisionEpoch", minimum=1),
        "state_revision": _integer(raw["stateRevision"], "stateRevision"),
        "learning_updates": _integer(raw["learningUpdates"], "learningUpdates"),
        "durable_sha256": digest,
    }


def wire_scope(scope: Any) -> Dict[str, str]:
    """Map a client, ScopeState or (client, partition) pair to wire scope."""
    if isinstance(scope, RillAdaptiveClient):
        client, partition = scope.client_name, scope.partition
    elif isinstance(scope, ScopeState):
        client, partition = scope.client_name, scope.partition
    elif isinstance(scope, Mapping):
        client = scope.get("clientIdentityName", scope.get("client_name"))
        partition = scope.get("partitionKey", scope.get("partition"))
    elif isinstance(scope, (tuple, list)) and len(scope) == 2:
        client, partition = scope
    else:
        raise LocalValidationError("scope must be a client, ScopeState, mapping or pair")
    if not isinstance(client, str) or not client or not isinstance(partition, str) or not partition:
        raise LocalValidationError("scope needs nonempty client identity and partition")
    return {"clientIdentityName": client, "partitionKey": partition}


def wire_view(view: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert host snake_case view to the current preview wire shape.

    A corpus-style scenario object is also accepted: scenarioId/scenario_id
    and id/allowed/features are extracted; oracle and provenance are dropped.
    """
    if not isinstance(view, Mapping):
        raise LocalValidationError("view must be an object")
    scenario = view.get("scenario_id", view.get("scenarioId"))
    candidates = view.get("candidates")
    if not isinstance(scenario, str) or not isinstance(candidates, list):
        raise LocalValidationError("view needs scenario_id and candidates")
    wire_candidates = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise LocalValidationError("candidate must be an object")
        try:
            cid = candidate["id"]
            allowed = candidate["allowed"]
            features = candidate["features"]
        except KeyError as exc:
            raise LocalValidationError(f"candidate missing {exc.args[0]}") from None
        if not isinstance(cid, str) or type(allowed) is not bool or not isinstance(features, list):
            raise LocalValidationError("candidate id/allowed/features have invalid types")
        wire_candidates.append({"id": cid, "allowed": allowed, "features": features})
    return {"scenarioId": scenario, "candidates": wire_candidates}


def wire_outcome(outcome: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(outcome, Mapping):
        raise LocalValidationError("outcome must be an object")
    result = {}
    for host_name, wire_name in (
        ("quality", "quality"),
        ("actual_cost", "actualCost"),
        ("actual_latency", "actualLatency"),
        ("sla_timeout", "slaTimeout"),
    ):
        if host_name not in outcome:
            raise LocalValidationError(f"outcome missing {host_name}")
        result[wire_name] = outcome[host_name]
    if type(result["slaTimeout"]) is not bool:
        raise LocalValidationError("sla_timeout must be bool")
    return result


def outcome_reward(outcome: Mapping[str, Any], features: Sequence[float]) -> float:
    """Host-side v4 routing utility for an actually observed selected action.

    The caller must supply real observations. Missing results must not call
    this function with zeroes. This formula does not create a model reward or
    infer outcomes for non-selected candidates.
    """
    quality = float(outcome["quality"])
    actual_cost = float(outcome["actual_cost"])
    actual_latency = float(outcome["actual_latency"])
    return quality * features[11] - features[5] * actual_cost - features[6] * actual_latency - 0.7 * max(0.0, features[1] - quality)


def state_file_sha256(path: os.PathLike[str] | str, *, max_bytes: int = MAX_STATE_READ) -> Optional[str]:
    """Hash the complete state file, distinct from Evidence.durable_sha256."""
    p = Path(path)
    try:
        if p.is_symlink() or not p.is_file():
            return None
        digest = hashlib.sha256()
        total = 0
        with p.open("rb") as handle:
            while True:
                chunk = handle.read(min(1024 * 1024, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ProtocolError(f"state file exceeds {max_bytes} bytes")
                digest.update(chunk)
        return digest.hexdigest()
    except FileNotFoundError:
        return None


def read_scope_audit(path: os.PathLike[str] | str, client_name: str, partition: str) -> Dict[str, Any]:
    """Independently read committed JSON state for one fixed scope.

    This is an audit helper, not a second learner and not a substitute for the
    runtime's checksum restoration. Do not edit this file while serving.
    """
    p = Path(path)
    chunks = []
    total = 0
    with p.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_STATE_READ:
                raise ProtocolError("state file exceeds bounded audit read")
            chunks.append(chunk)
    raw_bytes = b"".join(chunks)
    raw_file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    snapshot = json.loads(raw_bytes)
    matches = []
    for scope, partition_state in snapshot.get("partitions", []):
        if scope == {"clientIdentityName": client_name, "partitionKey": partition}:
            matches.append(partition_state)
    if len(matches) != 1:
        raise ProtocolError(f"expected one state partition for {client_name!r}/{partition!r}, found {len(matches)}")
    state = matches[0]
    learner = state["learner"]
    model = learner.get("model", {})
    inner = model.get("model", model)
    weights = inner.get("weights")
    optimizer = inner.get("optimizer")
    optimizer_samples = inner.get("samples_seen")
    if optimizer_samples is None and isinstance(optimizer, dict):
        sgd = optimizer.get("Sgd")
        if isinstance(sgd, dict):
            optimizer_samples = sgd.get("samples_seen")
    weights_digest = None
    if weights is not None:
        canonical = json.dumps(weights, separators=(",", ":"), allow_nan=False).encode()
        weights_digest = hashlib.sha256(canonical).hexdigest()
    return {
        "model_identity": snapshot.get("modelIdentity"),
        "feature_schema_hash": snapshot.get("featureSchemaHash"),
        "reward_spec": snapshot.get("rewardSpec"),
        "epoch": state["epoch"],
        "revision": state["revision"],
        "learning_updates": learner["learning_updates"],
        "decisions_seen": state.get("decisionsSeen"),
        "next_sequence": state.get("nextSequence"),
        "retained_floor": state.get("retainedFloor"),
        "pending_records": sum(1 for r in state.get("records", {}).values() if r.get("status") == "pending"),
        "request_index_entries": len(state.get("requests", {})),
        "durable_sha256": state.get("durableSha256"),
        "optimizer_samples": optimizer_samples,
        "weights_sha256": weights_digest,
        "state_file_sha256": raw_file_sha256,
    }


def _reader_thread(stream: Any, frames: "queue.Queue[Tuple[str, Any]]") -> None:
    try:
        while True:
            line = stream.readline(MAX_FRAME + 2)
            if not line:
                frames.put(("eof", None))
                return
            if len(line) > MAX_FRAME + 1 or not line.endswith(b"\n"):
                frames.put(("invalid_frame", {"length": len(line)}))
                return
            try:
                message = json.loads(line)
            except Exception as exc:  # malformed JSON from product process
                frames.put(("invalid_json", str(exc)))
                return
            frames.put(("message", message))
    except Exception as exc:
        frames.put(("io_error", str(exc)))


class RillAdaptiveClient:
    """Serialized owner of one `rill-adaptive serve` process and one scope."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        state: os.PathLike[str] | str,
        client_name: str = "agent-host",
        partition: str = "default",
        timeout: float = 15.0,
        stop_timeout: float = 5.0,
        stderr_path: Optional[os.PathLike[str] | str] = None,
        evidence_log: Optional[os.PathLike[str] | str] = None,
        trace_path: Optional[os.PathLike[str] | str] = None,
        env: Optional[Mapping[str, str]] = None,
        logical_clock: bool = False,
        logical_epoch_ms: Optional[int] = None,
        allow_request_scope: bool = False,
        autostart: bool = True,
    ):
        if not argv:
            raise LocalValidationError("argv must contain the runtime binary and model/config arguments")
        if timeout <= 0 or stop_timeout <= 0:
            raise LocalValidationError("timeouts must be positive")
        reserved = {
            "serve", "--state", "--client-name", "--partition", "--evidence-log",
            "--logical-clock", "--logical-epoch-ms", "--allow-request-scope",
        }
        for arg in argv[1:]:
            key = arg.split("=", 1)[0]
            if key in reserved:
                raise LocalValidationError(
                    f"{key} is managed by the client; pass the corresponding constructor argument"
                )
        self.argv = [str(x) for x in argv]
        self.state_path = Path(state).expanduser().absolute()
        self.client_name = client_name
        self.partition = partition
        self.timeout = float(timeout)
        self.stop_timeout = float(stop_timeout)
        self.stderr_path = Path(stderr_path).expanduser().absolute() if stderr_path else None
        self.evidence_log = Path(evidence_log).expanduser().absolute() if evidence_log else None
        self.trace_path = Path(trace_path).expanduser().absolute() if trace_path else None
        self.logical_clock = logical_clock
        self.logical_epoch_ms = logical_epoch_ms
        self.allow_request_scope = allow_request_scope
        if env is None:
            allowed = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "WINDIR")
            self.env = {k: os.environ[k] for k in allowed if k in os.environ}
        else:
            self.env = dict(env)
        self.process: Optional[subprocess.Popen[bytes]] = None
        self._recovery_required = False
        self._unresolved: Optional[Dict[str, str]] = None
        self._reconciled: set[str] = set()
        self.process_history: list[Dict[str, Any]] = []
        self.start_count = 0
        self.restart_count = 0
        self._frames: Optional["queue.Queue[Tuple[str, Any]]"] = None
        self._stderr_handle: Any = None
        # RLock lets restart() reuse call() while still serializing all requests.
        self._call_lock = threading.RLock()
        self.scope_state = ScopeState(client_name, partition)
        self._last_evidence: Optional[Dict[str, Any]] = None
        self._request_payloads: Dict[str, str] = {}
        if autostart:
            self.start()

    @property
    def scope(self) -> Dict[str, str]:
        return {"client_identity_name": self.client_name, "partition_key": self.partition}

    @property
    def pid(self) -> Optional[int]:
        return self.process.pid if self.process is not None and self.process.poll() is None else None

    def _command(self) -> list[str]:
        command = [
            self.argv[0], "serve", "--state", str(self.state_path),
            *self.argv[1:],
            "--client-name", self.client_name,
            "--partition", self.partition,
        ]
        if self.evidence_log is not None:
            command.extend(["--evidence-log", str(self.evidence_log)])
        if self.logical_clock:
            command.append("--logical-clock")
        if self.allow_request_scope:
            command.append("--allow-request-scope")
        if self.logical_epoch_ms is not None:
            command.extend(["--logical-epoch-ms", str(self.logical_epoch_ms)])
        return command

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            raise TransportError("runtime is already running")
        if self.stderr_path is not None:
            self.stderr_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.stderr_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            self._stderr_handle = os.fdopen(fd, "ab", buffering=0)
        stderr = self._stderr_handle if self._stderr_handle is not None else subprocess.DEVNULL
        if self.evidence_log is not None:
            self.evidence_log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.evidence_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.close(fd)
        self.process = subprocess.Popen(
            self._command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            env=self.env,
            bufsize=0,
        )
        self.start_count += 1
        # Do not clear _recovery_required here: restart alone cannot establish
        # whether a lost decide/feedback committed.
        self._frames = queue.Queue()
        thread = threading.Thread(
            target=_reader_thread,
            args=(self.process.stdout, self._frames),
            name=f"rill-adaptive-reader-{self.process.pid}",
            daemon=True,
        )
        thread.start()
        self.process_history.append({"event": "start", "pid": self.process.pid, "start_count": self.start_count})

    def _trace(self, event: Mapping[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        entry = dict(event)
        entry["pid"] = self.pid
        entry["unixMs"] = int(time.time() * 1000)
        fd = os.open(self.trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as handle:
            handle.write((json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n").encode())

    def _record_evidence(self, evidence: Mapping[str, Any]) -> Dict[str, Any]:
        current = dict(evidence)
        old_model = self.scope_state.model_identity
        if old_model is not None and current["model_identity"] != old_model:
            raise ProtocolError(f"model identity changed within scope: {old_model!r} -> {current['model_identity']!r}")
        if self.scope_state.epoch is not None and current["decision_epoch"] < self.scope_state.epoch:
            raise ProtocolError("decision epoch moved backwards; refusing to mix scope generations")
        if self.scope_state.revision is not None:
            if current["decision_epoch"] == self.scope_state.epoch and current["state_revision"] < self.scope_state.revision:
                raise ProtocolError("state revision moved backwards; refusing implicit reset")
            if (
                current["decision_epoch"] == self.scope_state.epoch
                and current["state_revision"] == self.scope_state.revision
                and current["durable_sha256"] != self.scope_state.durable_sha256
            ):
                raise ProtocolError("same epoch/revision has a different durable hash")
        self.scope_state.model_identity = current["model_identity"]
        self.scope_state.epoch = current["decision_epoch"]
        self.scope_state.revision = current["state_revision"]
        self.scope_state.learning_updates = current["learning_updates"]
        self.scope_state.durable_sha256 = current["durable_sha256"]
        self._last_evidence = current
        return current

    def call(
        self,
        method: str,
        fields: Optional[Mapping[str, Any]] = None,
        *,
        request_id: Optional[str] = None,
        timeout: Optional[float] = None,
        after_send: Optional[Any] = None,
        before_wait: Optional[Any] = None,
    ) -> Any:
        """Send one request and return its raw result.

        `after_send` is a test-only fault hook called immediately after flush;
        it can SIGKILL the child to exercise Unknown recovery. It is not needed
        by normal hosts. Do not issue another protocol call from the hook.
        """
        with self._call_lock:
            rid = _request_id(request_id)
            if self._recovery_required:
                unresolved_rid = self._unresolved["request_id"] if self._unresolved else None
                allowed_recovery = (
                    method in {"inspect", "query", "restart"}
                    or (rid == unresolved_rid and rid in self._reconciled)
                )
                if not allowed_recovery:
                    raise RequestUnknown(
                        "previous decide/feedback is unresolved; restart and reconcile its stable ID before new work",
                        request_id=rid,
                    )
            if self.process is None or self.process.poll() is not None or self._frames is None:
                raise TransportError("runtime is not running; call restart() before reconciliation or new work")
            request = {"request_id": rid, "method": method, **dict(fields or {})}
            try:
                raw = (json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise LocalValidationError(f"request is not finite JSON: {exc}") from None
            if len(raw) - 1 > MAX_FRAME:
                raise LocalValidationError(f"request JSON exceeds {MAX_FRAME} bytes")
            process = self.process
            frames = self._frames
            payload_hash = json.dumps(fields or {}, sort_keys=True, separators=(",", ":"), allow_nan=False)
            previous_payload = self._request_payloads.get(rid)
            if previous_payload is not None and previous_payload != payload_hash:
                raise LocalValidationError(f"request id {rid!r} was already used with a different payload")
            self._trace({"direction": "request", "request": request})
            self._request_payloads[rid] = payload_hash
            try:
                assert process.stdin is not None
                process.stdin.write(raw)
                process.stdin.flush()
                if after_send is not None:
                    after_send()
            except Exception as exc:
                self._trace({"direction": "write_error", "request_id": rid, "error": str(exc)})
                self._discard_after_unknown(rid, method, fields)
                raise RequestUnknown(f"{method} write/flush failed: {exc}; outcome unknown", request_id=rid) from exc
            if before_wait is not None:
                before_wait()
            deadline = self.timeout if timeout is None else timeout
            try:
                kind, value = frames.get(timeout=deadline)
            except queue.Empty:
                self._trace({"direction": "timeout", "request_id": rid})
                self._discard_after_unknown(rid, method, fields)
                raise RequestUnknown(
                    f"{method} timed out after {deadline}s; commit state is unknown and the connection is discarded",
                    request_id=rid,
                ) from None
            if kind != "message":
                self._trace({"direction": "transport_error", "request_id": rid, "kind": kind, "value": value})
                self._discard_after_unknown(rid, method, fields)
                raise RequestUnknown(
                    f"{method} transport failure ({kind}: {value}); commit state is unknown",
                    request_id=rid,
                )
            message = value
            if not isinstance(message, dict):
                self._discard_after_unknown(rid, method, fields)
                raise RequestUnknown(f"{method} response is not an object; outcome unknown", request_id=rid)
            keys = set(message)
            valid_envelope = (
                keys == {"request_id", "result"}
                or keys == {"request_id", "error"}
            )
            if not valid_envelope or message.get("request_id") != rid:
                self._discard_after_unknown(rid, method, fields)
                raise RequestUnknown(
                    f"{method} response envelope/request id mismatch: {message!r}",
                    request_id=rid,
                )
            if "error" in message:
                error = message["error"]
                if not isinstance(error, dict) or set(error) != {"code", "message", "retryable"}:
                    self._discard_after_unknown(rid, method, fields)
                    raise RequestUnknown(f"{method} malformed error envelope; outcome unknown", request_id=rid)
                self._trace({"direction": "response", "request_id": rid, "response": message})
                if error.get("code") in {"durable_commit_failed", "unknown_commit"}:
                    self._unresolved = {"request_id": rid, "method": method, "fields": dict(fields)}
                    self._recovery_required = True
                raise RemoteError(
                    error["code"], str(error["message"]), error["retryable"],
                    request_id=rid, raw=error,
                )
            try:
                file_hash: Any = state_file_sha256(self.state_path)
            except (OSError, ProtocolError) as exc:
                file_hash = {"error": str(exc)}
            try:
                self._trace({
                    "direction": "response",
                    "request_id": rid,
                    "response": message,
                    "stateFileSha256": file_hash,
                })
            except OSError:
                # A trace disk error after a committed response must not be
                # misreported as a rejected Runtime operation.
                pass
            return message["result"]

    def _discard_after_unknown(self, rid: str, method: str, fields: Mapping[str, Any]) -> None:
        """Kill a possibly desynchronized process and require reconciliation."""
        if self._unresolved is None and method in {"decide", "feedback"}:
            self._unresolved = {"request_id": rid, "method": method, "fields": dict(fields)}
        try:
            self.stop(graceful=False)
        finally:
            self._recovery_required = self._unresolved is not None

    def _scope_fields(self, scope: Any) -> Dict[str, Any]:
        return {} if scope is None else {"scope": wire_scope(scope)}

    def _is_own_scope(self, scope: Any) -> bool:
        return scope is None or wire_scope(scope) == {
            "clientIdentityName": self.client_name,
            "partitionKey": self.partition,
        }

    def inspect(
        self,
        *,
        scope: Any = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = self.call("inspect", self._scope_fields(scope), request_id=request_id)
        evidence = normalize_evidence(raw)
        return self._record_evidence(evidence) if self._is_own_scope(scope) else evidence

    def handshake(
        self,
        *,
        scope: Any = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = self.call("handshake", self._scope_fields(scope), request_id=request_id)
        if not isinstance(result, dict) or result.get("protocol") != "rill-adaptive-v1":
            raise ProtocolError(f"invalid handshake: {result!r}")
        expected = wire_scope(scope) if scope is not None else {
            "clientIdentityName": self.client_name,
            "partitionKey": self.partition,
        }
        if result.get("scope") != expected or result.get("featureCount") != 24:
            raise ProtocolError("handshake scope/feature identity mismatch")
        return result

    def health(
        self,
        *,
        scope: Any = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        result = self.call("health", self._scope_fields(scope), request_id=request_id)
        expected = wire_scope(scope) if scope is not None else {
            "clientIdentityName": self.client_name,
            "partitionKey": self.partition,
        }
        if (
            not isinstance(result, dict)
            or "healthy" not in result
            or result.get("scope") != expected
            or "revision" not in result
            or "epoch" not in result
        ):
            raise ProtocolError(f"invalid scope-specific health: {result!r}")
        return result

    def initialize_scope(
        self,
        scope: Any,
        *,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explicitly initialize another scope on a shared-state trusted host."""
        raw = self.call("initialize", self._scope_fields(scope), request_id=request_id)
        evidence = normalize_evidence(raw)
        return self._record_evidence(evidence) if self._is_own_scope(scope) else evidence

    def diagnostics(self, *, scope: Any = None, request_id: Optional[str] = None) -> Dict[str, Any]:
        result = self.call("diagnostics", self._scope_fields(scope), request_id=request_id)
        if not isinstance(result, dict) or "epoch" not in result or "revision" not in result:
            raise ProtocolError("diagnostics result shape")
        return result

    def predict(
        self,
        view: Mapping[str, Any],
        *,
        request_id: Optional[str] = None,
    ) -> Optional[str]:
        result = self.call("predict", {"view": wire_view(view)}, request_id=request_id)
        if result is not None and not isinstance(result, str):
            raise ProtocolError(f"predict must return action id or null, got {result!r}")
        return result

    def decide(
        self,
        view: Mapping[str, Any],
        *,
        now_ms: Optional[int] = None,
        probe_allowed: bool = False,
        scope: Any = None,
        request_id: Optional[str] = None,
        after_send: Optional[Any] = None,
        before_wait: Optional[Any] = None,
    ) -> Dict[str, Any]:
        rid = _request_id(request_id)
        wire = wire_view(view)
        fields: Dict[str, Any] = {"view": wire, "probe_allowed": bool(probe_allowed), **self._scope_fields(scope)}
        if now_ms is not None:
            if type(now_ms) is not int or now_ms < 0:
                raise LocalValidationError("now_ms must be a nonnegative integer")
            fields["now_ms"] = now_ms
        if self.logical_clock and now_ms is None:
            raise LocalValidationError("logical-clock decide requires explicit relative now_ms")
        raw = self.call("decide", fields, request_id=rid, after_send=after_send, before_wait=before_wait)
        if not isinstance(raw, dict) or set(raw) != {"action_id", "decision_id", "state", "decision_mode"}:
            raise _committed_protocol_error(self, rid, f"invalid decide receipt; commit unknown: {raw!r}")
        try:
            evidence = normalize_evidence(raw["state"])
            if self._is_own_scope(scope):
                evidence = self._record_evidence(evidence)
        except ProtocolError as exc:
            raise _committed_protocol_error(self, rid, f"invalid decide evidence; commit unknown: {exc}") from exc
        action = raw["action_id"]
        did = raw["decision_id"]
        mode = raw["decision_mode"]
        if action is not None and not isinstance(action, str):
            raise _committed_protocol_error(self, rid, "decide action_id type invalid; commit unknown")
        if did is not None and not isinstance(did, str):
            raise _committed_protocol_error(self, rid, "decision_id type invalid; commit unknown")
        if mode not in {"exploit", "probe", "defer"}:
            raise _committed_protocol_error(self, rid, f"unexpected decision_mode {mode!r}; commit unknown")
        allowed = {c["id"] for c in wire["candidates"] if c["allowed"]}
        if action is not None and action not in allowed:
            # The decision may be committed. Do not execute it; surface a
            # protocol/safety violation rather than pretending it is uncommitted.
            raise _committed_protocol_error(self, rid, f"runtime selected disallowed/unknown action {action!r}; do not execute")
        if (action is None) != (did is None):
            raise _committed_protocol_error(self, rid, "action/decision identity mismatch; commit unknown")
        if action is None and mode != "defer":
            raise _committed_protocol_error(self, rid, "null action requires defer mode; commit unknown")
        if action is not None:
            selected = next(c for c in wire["candidates"] if c["id"] == action)
            parts = did.split("-") if did else []
            sequence = int(parts[2]) if len(parts) == 4 and parts[0] == "d" and parts[2].isdigit() and len(parts[3]) == 32 else None
            if sequence is None or parts[1] != str(evidence["decision_epoch"]):
                raise _committed_protocol_error(self, rid, f"decision id {did!r} does not match evidence epoch; commit unknown")
            if self._is_own_scope(scope):
                self.scope_state.decisions[did] = PendingDecision(
                    decision_id=did,
                    request_id=rid,
                    action_id=action,
                    epoch=evidence["decision_epoch"],
                    decision_revision=evidence["state_revision"],
                    selected_features=list(selected["features"]),
                )
        return {
            "action_id": action,
            "decision_id": did,
            "state": evidence,
            "decision_mode": mode,
        }

    def feedback(
        self,
        decision_id: str,
        action_id: str,
        reward: float,
        now_ms: int,
        outcome: Mapping[str, Any],
        *,
        scope: Any = None,
        request_id: Optional[str] = None,
        after_send: Optional[Any] = None,
        before_wait: Optional[Any] = None,
    ) -> Dict[str, Any]:
        rid = _request_id(request_id)
        if not isinstance(decision_id, str) or not decision_id or not isinstance(action_id, str) or not action_id:
            raise LocalValidationError("decision_id/action_id must be nonempty strings")
        if type(now_ms) is not int or now_ms < 0:
            raise LocalValidationError("feedback now_ms is the nonnegative outcome timestamp in the active clock")
        try:
            reward = float(reward)
        except (TypeError, ValueError):
            raise LocalValidationError("reward must be numeric") from None
        raw = self.call(
            "feedback",
            {
                "decision_id": decision_id,
                "action_id": action_id,
                "reward": reward,
                "now_ms": now_ms,
                "outcome": wire_outcome(outcome),
                **self._scope_fields(scope),
            },
            request_id=rid,
            after_send=after_send,
            before_wait=before_wait,
        )
        if not isinstance(raw, dict) or set(raw) != {"status", "decision_id", "action_id", "state", "observation_status"}:
            raise _committed_protocol_error(self, rid, f"invalid feedback receipt; commit unknown: {raw!r}")
        try:
            evidence = normalize_evidence(raw["state"])
            if self._is_own_scope(scope):
                evidence = self._record_evidence(evidence)
        except ProtocolError as exc:
            raise _committed_protocol_error(self, rid, f"invalid feedback evidence; commit unknown: {exc}") from exc
        if raw["decision_id"] != decision_id or raw["action_id"] != action_id:
            raise _committed_protocol_error(self, rid, "feedback receipt does not match requested decision/action; commit unknown")
        pending = self.scope_state.decisions.get(decision_id) if self._is_own_scope(scope) else None
        if pending is not None:
            pending.status = "committed"
            pending.feedback_request_id = rid
        return {
            "status": raw["status"],
            "decision_id": raw["decision_id"],
            "action_id": raw["action_id"],
            "state": evidence,
            "observation_status": raw["observation_status"],
        }

    def cancel(
        self,
        decision_id: str,
        action_id: str,
        *,
        now_ms: Optional[int] = None,
        scope: Any = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Cancel a pending decision that the host will not execute.

        Cancellation is terminal and durable. A late feedback for the same
        decision is rejected and never becomes a learning update. Repeating the
        same cancellation request is idempotent within the retention window.
        """
        rid = _request_id(request_id)
        fields: Dict[str, Any] = {
            "decision_id": decision_id,
            "action_id": action_id,
            **self._scope_fields(scope),
        }
        if now_ms is not None:
            if type(now_ms) is not int or now_ms < 0:
                raise LocalValidationError("now_ms must be a nonnegative integer")
            fields["now_ms"] = now_ms
        raw = self.call("cancel", fields, request_id=rid)
        if not isinstance(raw, dict) or set(raw) != {"status", "decision_id", "action_id", "state"}:
            raise _committed_protocol_error(self, rid, f"invalid cancel receipt; commit unknown: {raw!r}")
        if raw["status"] not in ("cancelled", "already_cancelled"):
            raise ProtocolError(f"invalid cancel status: {raw['status']!r}")
        if raw["decision_id"] != decision_id or raw["action_id"] != action_id:
            raise _committed_protocol_error(self, rid, "cancel receipt identity mismatch; commit unknown")
        evidence = normalize_evidence(raw["state"])
        if self._is_own_scope(scope):
            evidence = self._record_evidence(evidence)
        pending = self.scope_state.decisions.get(decision_id) if self._is_own_scope(scope) else None
        if pending is not None:
            pending.status = "cancelled"
        return {
            "status": raw["status"],
            "decision_id": raw["decision_id"],
            "action_id": raw["action_id"],
            "state": evidence,
        }

    def query(
        self,
        *,
        decision_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        scope: Any = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Query decision record or stable request correlation.

        If both IDs are sent, decision_id takes precedence for lookup, while
        correlation_id still identifies the stable request. A correlation-only
        hit resolves the indexed decision/action and its ledger status when
        retained; a committed defer reports status ``deferred`` with null IDs.
        Unknown still cannot distinguish an uncommitted request from one whose
        reconciliation record was pruned.
        """
        if decision_id is None and correlation_id is None:
            raise LocalValidationError("query needs decision_id or correlation_id")
        fields: Dict[str, Any] = {}
        if decision_id is not None:
            fields["decision_id"] = decision_id
        if correlation_id is not None:
            fields["correlation_id"] = correlation_id
        fields.update(self._scope_fields(scope))
        raw = self.call("query", fields, request_id=request_id)
        if not isinstance(raw, dict) or set(raw) != {"status", "decisionId", "actionId", "state"}:
            raise ProtocolError(f"invalid query receipt: {raw!r}")
        evidence = normalize_evidence(raw["state"])
        if self._is_own_scope(scope):
            evidence = self._record_evidence(evidence)
        return {
            "status": raw["status"],
            "decision_id": raw["decisionId"],
            "action_id": raw["actionId"],
            "state": evidence,
        }

    def reconcile_decide(
        self,
        correlation_id: str,
        view: Mapping[str, Any],
        *,
        now_ms: Optional[int] = None,
        probe_allowed: bool = False,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Replay a lost decide only after correlation proves the original index.

        If correlation is unknown, no automatic new decision is created: the
        request may be uncommitted or pruned, which the current query cannot
        distinguish. In that case use a deterministic host fallback or stop.
        """
        rid = _request_id(request_id or correlation_id)
        if rid != correlation_id:
            raise LocalValidationError("replayed decide request_id must equal correlation_id")
        query = self.query(correlation_id=correlation_id)
        if query["status"] == "deferred":
            if self._unresolved and self._unresolved["request_id"] == rid:
                self._unresolved = None
                self._recovery_required = False
            return {
                "action_id": None, "decision_id": None, "decision_mode": "defer",
                "state": query["state"],
                "reconciliation": {"queried_status": query["status"], "replayed": False, "request_id": rid},
            }
        if query["status"] not in {"pending", "committed"}:
            raise RequestUnknown(
                f"decide correlation {correlation_id!r} is {query['status']!r}; execution replay blocked",
                request_id=rid,
            )
        if query["decision_id"] is None or query["action_id"] is None:
            raise RequestUnknown(
                f"decide correlation {correlation_id!r} has no retained decision receipt; replay blocked",
                request_id=rid,
            )
        self._reconciled.add(rid)
        try:
            receipt = self.decide(
                view, now_ms=now_ms, probe_allowed=probe_allowed, request_id=rid
            )
        finally:
            self._reconciled.discard(rid)
        if self._unresolved and self._unresolved["request_id"] == rid:
            self._unresolved = None
            self._recovery_required = False
        receipt["reconciliation"] = {"queried_status": query["status"], "replayed": True, "request_id": rid}
        return receipt

    def reconcile_feedback(
        self,
        decision_id: str,
        action_id: str,
        reward: float,
        now_ms: int,
        outcome: Mapping[str, Any],
        *,
        request_id: str,
    ) -> Dict[str, Any]:
        """Resolve a lost feedback response without duplicate learning.

        A committed decision is never resent. If the decision record is still
        pending, the original feedback has not committed in restored durable
        state and the same logical payload/request ID may be sent once more.
        Unknown/expired/pruned records stop for host investigation.
        """
        query = self.query(decision_id=decision_id)
        if query["status"] == "committed":
            pending = self.scope_state.decisions.get(decision_id)
            if pending is not None:
                pending.status = "committed"
                pending.feedback_request_id = request_id
            if self._unresolved and self._unresolved["request_id"] == request_id:
                self._unresolved = None
                self._recovery_required = False
            return {"action": "already_committed", "feedback": None, "query": query}
        if query["status"] != "pending":
            raise RequestUnknown(
                f"feedback reconciliation for {decision_id!r} found {query['status']!r}; retry blocked",
                request_id=request_id,
            )
        self._reconciled.add(request_id)
        try:
            receipt = self.feedback(
                decision_id, action_id, reward, now_ms, outcome, request_id=request_id
            )
        finally:
            self._reconciled.discard(request_id)
        if self._unresolved and self._unresolved["request_id"] == request_id:
            self._unresolved = None
            self._recovery_required = False
        return {"action": "replayed_pending", "feedback": receipt, "query": query}

    def kill(self) -> None:
        self.stop(graceful=False)

    def stop(self, *, graceful: bool = True) -> None:
        process = self.process
        if process is None:
            return
        if process.poll() is None:
            if graceful and process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if graceful:
                try:
                    process.wait(timeout=self.stop_timeout)
                except subprocess.TimeoutExpired:
                    process.kill()
            else:
                process.kill()
        try:
            process.wait(timeout=self.stop_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        rc = process.returncode
        self.process_history.append({"event": "stop", "pid": process.pid, "returncode": rc})
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except OSError:
                pass
            self._stderr_handle = None
        self.process = None
        self._frames = None

    def restart(
        self,
        *,
        graceful: bool = True,
        expected: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Stop/kill, reopen the same state, inspect and optionally compare."""
        with self._call_lock:
            before = expected
            if graceful and before is None and self.process is not None and self.process.poll() is None:
                before = self.inspect()
            self.stop(graceful=graceful)
            self.start()
            after = self.inspect()
            if before is not None and before != after:
                self.stop(graceful=False)
                raise ProtocolError(f"restart evidence mismatch: before={before!r} after={after!r}")
            # A restart alone does not prove the lost operation's outcome.
            # reconcile_decide/feedback must explicitly clear that obligation.
            self.restart_count += 1
            result = {
                "status": "restored",
                "before": before,
                "after": after,
                "start_count": self.start_count,
            }
            self._trace({"event": "restart", **result})
            return result

    def scope_snapshot(self) -> Dict[str, Any]:
        return self.scope_state.as_dict()

    def close(self) -> None:
        self.stop(graceful=True)

    def __enter__(self) -> "RillAdaptiveClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _load_json_arg(value: str) -> Dict[str, Any]:
    if value == "-":
        raw = sys.stdin.buffer.read(MAX_FRAME + 1)
        if len(raw) > MAX_FRAME:
            raise LocalValidationError("JSON input exceeds frame bound")
        return json.loads(raw)
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _add_asset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--binary", required=True, help="path to rill-adaptive")
    parser.add_argument("--model", required=True, help="signed .previewpack")
    parser.add_argument("--configuration", required=True)
    parser.add_argument(
        "--model-trust-key", action="append", default=[], metavar="ID=HEX",
        help="test public trust key; repeat for key IDs (never a signing seed)",
    )
    parser.add_argument("--handler", help="optional signed handler pack")
    parser.add_argument("--handler-trust-key", action="append", default=[], metavar="ID=HEX")


def _client_from_args(args: argparse.Namespace) -> RillAdaptiveClient:
    argv = [args.binary, "--model", args.model, "--configuration", args.configuration]
    for key in args.model_trust_key:
        argv.extend(["--model-trust-key", key])
    if args.handler:
        argv.extend(["--handler", args.handler])
    for key in args.handler_trust_key:
        argv.extend(["--handler-trust-key", key])
    return RillAdaptiveClient(
        argv,
        state=args.state,
        client_name=args.client_name,
        partition=args.partition,
        timeout=args.timeout,
        stderr_path=args.stderr_log,
        trace_path=args.trace,
        logical_clock=args.logical_clock,
        logical_epoch_ms=args.logical_epoch_ms,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_asset_arguments(parser)
    parser.add_argument("--state", required=True)
    parser.add_argument("--client-name", default="agent-host")
    parser.add_argument("--partition", default="default")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--stderr-log")
    parser.add_argument("--trace")
    parser.add_argument("--logical-clock", action="store_true", help="only for a test runtime started with the same flag")
    parser.add_argument("--logical-epoch-ms", type=int)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    sub.add_parser("diagnostics")
    predict = sub.add_parser("predict")
    predict.add_argument("--view", required=True, help="JSON file, corpus scenario, or -")
    predict.add_argument("--request-id")
    decide = sub.add_parser("decide")
    decide.add_argument("--view", required=True)
    decide.add_argument("--now-ms", type=int)
    decide.add_argument("--probe-allowed", action="store_true")
    decide.add_argument("--request-id")
    feedback = sub.add_parser("feedback")
    feedback.add_argument("--decision-id", required=True)
    feedback.add_argument("--action-id", required=True)
    feedback.add_argument("--reward", type=float, required=True)
    feedback.add_argument("--now-ms", type=int, required=True)
    feedback.add_argument("--outcome", required=True, help="JSON file with quality/actual_cost/actual_latency/sla_timeout")
    feedback.add_argument("--request-id")
    cancel = sub.add_parser("cancel")
    cancel.add_argument("--decision-id", required=True)
    cancel.add_argument("--action-id", required=True)
    cancel.add_argument("--now-ms", type=int)
    cancel.add_argument("--request-id")
    query = sub.add_parser("query")
    source = query.add_mutually_exclusive_group(required=True)
    source.add_argument("--decision-id")
    source.add_argument("--correlation-id")
    query.add_argument("--request-id")
    sub.add_parser("restart")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = None
    try:
        client = _client_from_args(args)
        if args.command == "inspect":
            result = client.inspect()
        elif args.command == "diagnostics":
            result = client.diagnostics()
        elif args.command == "predict":
            result = client.predict(_load_json_arg(args.view), request_id=args.request_id)
        elif args.command == "decide":
            result = client.decide(
                _load_json_arg(args.view), now_ms=args.now_ms,
                probe_allowed=args.probe_allowed, request_id=args.request_id,
            )
        elif args.command == "feedback":
            result = client.feedback(
                args.decision_id, args.action_id, args.reward, args.now_ms,
                _load_json_arg(args.outcome), request_id=args.request_id,
            )
        elif args.command == "cancel":
            result = client.cancel(
                args.decision_id, args.action_id,
                now_ms=args.now_ms, request_id=args.request_id,
            )
        elif args.command == "query":
            result = client.query(
                decision_id=args.decision_id, correlation_id=args.correlation_id,
                request_id=args.request_id,
            )
        elif args.command == "restart":
            result = client.restart()
        else:
            raise LocalValidationError(f"unsupported command {args.command}")
        sys.stdout.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        return 0
    except RemoteError as exc:
        sys.stderr.write(json.dumps(exc.as_dict(), ensure_ascii=False) + "\n")
        return 3 if exc.unknown else 2
    except RillError as exc:
        payload = {"type": type(exc).__name__, "message": str(exc), "unknown": exc.unknown, "request_id": exc.request_id}
        sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return 3 if exc.unknown else 2
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        sys.stderr.write(json.dumps({"type": type(exc).__name__, "message": str(exc)}) + "\n")
        return 2
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
