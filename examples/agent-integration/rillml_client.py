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
from collections import OrderedDict
import hashlib
import json
import math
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
MAX_JOURNAL_READ = 4 * 1024 * 1024
MUTATING_METHODS = {"decide", "feedback", "cancel"}
EVIDENCE_KEYS = {
    "modelIdentity",
    "decisionEpoch",
    "stateRevision",
    "learningUpdates",
    "durableSha256",
    "nextDecideRequestSequence",
}
EVIDENCE_OPTIONAL_KEYS = {
    "activeAssetIdentity",
    "activeExecutionMode",
    "activeProvenanceStatus",
    "lastRollbackPolicyRestored",
}
SCOPE_KEYS = {"clientIdentityName", "partitionKey"}


class RillError(Exception):
    """Base error. `unknown` means the operation may nevertheless have committed."""

    unknown = False
    request_state = "local_error"

    def __init__(
        self,
        message: str,
        *,
        request_id: Optional[str] = None,
        request_state: Optional[str] = None,
    ):
        super().__init__(message)
        self.request_id = request_id
        if request_state is not None:
            self.request_state = request_state

    def as_dict(self) -> Dict[str, Any]:
        return {
            "type": type(self).__name__,
            "message": str(self),
            "unknown": self.unknown,
            "request_id": self.request_id,
            "request_state": self.request_state,
        }


class LocalValidationError(RillError):
    pass


class ProtocolError(RillError):
    pass


class TransportError(RillError):
    def __init__(
        self,
        message: str,
        *,
        request_id: Optional[str] = None,
        unknown: bool = False,
        request_state: Optional[str] = None,
    ):
        super().__init__(
            message,
            request_id=request_id,
            request_state=request_state or ("sent_unknown" if unknown else "transport_unavailable"),
        )
        self.unknown = unknown


class RequestNotSent(LocalValidationError):
    """Local validation/admission failed before the request write attempt."""

    request_state = "not_sent"


class RequestUnknown(TransportError):
    """Timeout/EOF/framing failure after a write was attempted; outcome is unknown."""

    def __init__(
        self,
        message: str,
        *,
        request_id: Optional[str] = None,
        request_state: str = "sent_unknown",
    ):
        super().__init__(
            message, request_id=request_id, unknown=True, request_state=request_state,
        )


class DecisionNotRedeemable(RillError):
    """A historical decision exists, but is not new execution authorization."""

    def __init__(self, message: str, *, request_id: str, query: Mapping[str, Any]):
        status = str(query.get("status") or "unknown")
        request_state = (
            "history_unavailable" if status in {"unknown", "pruned"}
            else "decision_not_redeemable"
        )
        super().__init__(message, request_id=request_id, request_state=request_state)
        self.query = dict(query)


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
        self.code = code
        self.retryable = retryable
        self.raw = dict(raw or {})
        # The Rust write-rename-fsync path can fail after a rename. A response
        # error therefore cannot prove that no snapshot became visible.
        self.unknown = code in {"durable_commit_failed", "unknown_commit"}
        request_state = (
            "unknown_commit" if code == "unknown_commit"
            else "commit_failure_unknown" if code == "durable_commit_failed"
            else "remote_rejected"
        )
        super().__init__(
            f"{code}: {message}", request_id=request_id, request_state=request_state,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            **super().as_dict(),
            "code": self.code,
            "retryable": self.retryable,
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
    feedback_event_hash: Optional[str] = None
    terminal: bool = False

    def as_dict(self, *, include_features: bool = True) -> Dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "request_id": self.request_id,
            "action_id": self.action_id,
            "epoch": self.epoch,
            "decision_revision": self.decision_revision,
            "selected_features": list(self.selected_features) if include_features else [],
            "status": self.status,
            "feedback_request_id": self.feedback_request_id,
            "feedback_event_hash": self.feedback_event_hash,
            "terminal": self.terminal,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PendingDecision":
        try:
            value = cls(
                decision_id=str(raw["decision_id"]),
                request_id=str(raw["request_id"]),
                action_id=str(raw["action_id"]),
                epoch=int(raw["epoch"]),
                decision_revision=int(raw["decision_revision"]),
                selected_features=[float(x) for x in raw["selected_features"]],
                status=str(raw["status"]),
                feedback_request_id=raw.get("feedback_request_id"),
                feedback_event_hash=raw.get("feedback_event_hash"),
                terminal=bool(raw.get("terminal", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LocalValidationError("invalid decision record in request journal") from exc
        return value


@dataclass
class RequestRecord:
    """A bounded host-side stable-request record, not execution authorization."""

    request_id: str
    method: str
    scope: Dict[str, str]
    payload_hash: str
    status: str = "pending"
    # not_sent is only used before the first write attempt. Once a write has
    # been attempted, a crash/timeout is ambiguous even if status was pending.
    send_state: str = "not_sent"
    decision_id: Optional[str] = None
    epoch: Optional[int] = None
    action_id: Optional[str] = None
    decision: Optional[PendingDecision] = None
    pinned: bool = False
    now_ms: Optional[int] = None
    outcome_time_ms: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "method": self.method,
            "scope": self.scope,
            "payload_hash": self.payload_hash,
            "status": self.status,
            "send_state": self.send_state,
            "decision_id": self.decision_id,
            "epoch": self.epoch,
            "action_id": self.action_id,
            "decision": (
                self.decision.as_dict(include_features=False)
                if self.decision is not None else None
            ),
            "pinned": self.pinned,
            "now_ms": self.now_ms,
            "outcome_time_ms": self.outcome_time_ms,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RequestRecord":
        try:
            scope = raw["scope"]
            method = raw["method"]
            rid = raw["request_id"]
            if not isinstance(scope, dict):
                raise TypeError("scope must be an object")
            if method not in MUTATING_METHODS or not isinstance(rid, str):
                raise TypeError("unsupported request record")
            status = str(raw.get("status", "pending"))
            # Version-1 journals predate send_state. A pinned/pending record
            # from those versions may have crossed the wire, so fail closed.
            send_state = str(raw.get("send_state") or (
                "sent_unknown" if status in {"pending", "unknown", "unknown_commit"}
                else "sent"
            ))
            # sent_unknown also covers a definite unknown_commit response;
            # record.status preserves the more specific commit state.
            if send_state not in {"not_sent", "sending", "sent", "sent_unknown"}:
                raise ValueError("invalid request send_state")
            value = cls(
                request_id=rid,
                method=method,
                scope=dict(scope),
                payload_hash=str(raw["payload_hash"]),
                status=status,
                send_state=send_state,
                decision_id=raw.get("decision_id"),
                epoch=raw.get("epoch"),
                action_id=raw.get("action_id"),
                decision=(
                    PendingDecision.from_dict(raw["decision"])
                    if raw.get("decision") is not None else None
                ),
                pinned=bool(raw.get("pinned", False)),
                now_ms=raw.get("now_ms"),
                outcome_time_ms=raw.get("outcome_time_ms"),
            )
            if not value.payload_hash or len(value.payload_hash) != 64:
                raise ValueError("request payload hash mismatch")
        except (KeyError, TypeError, ValueError) as exc:
            raise LocalValidationError("invalid stable request record in journal") from exc
        return value


@dataclass
class ScopeState:
    client_name: str
    partition: str
    model_identity: Optional[str] = None
    asset_identity: Optional[str] = None
    epoch: Optional[int] = None
    revision: Optional[int] = None
    learning_updates: Optional[int] = None
    durable_sha256: Optional[str] = None
    next_decide_request_sequence: Optional[int] = None
    durable_next_decide_request_sequence: Optional[int] = None
    decisions: "OrderedDict[str, PendingDecision]" = field(default_factory=OrderedDict)

    @property
    def key(self) -> Tuple[str, str]:
        return (self.client_name, self.partition)

    def remember(self, decision: PendingDecision, *, limit: int, pinned: bool = False) -> None:
        decision.pinned = pinned or decision.status == "pending"
        self.decisions[decision.decision_id] = decision
        self.decisions.move_to_end(decision.decision_id)
        self.prune_decisions(limit=limit)

    def prune_decisions(self, *, limit: int) -> None:
        # Pending and Unknown reconciliation material is never evicted merely
        # to satisfy the cache bound. Terminal entries are oldest-first.
        removable = [
            did for did, decision in self.decisions.items()
            if decision.terminal and not decision.pinned and decision.status != "pending"
        ]
        excess = max(0, len(self.decisions) - limit)
        for did in removable[:excess]:
            self.decisions.pop(did, None)

    def as_dict(self) -> Dict[str, Any]:
        self.prune_decisions(limit=0)
        return {
            "scope": {"client_identity_name": self.client_name, "partition_key": self.partition},
            "model_identity": self.model_identity,
            "asset_identity": self.asset_identity,
            "decision_epoch": self.epoch,
            "state_revision": self.revision,
            "learning_updates": self.learning_updates,
            "durable_sha256": self.durable_sha256,
            "next_decide_request_sequence": self.next_decide_request_sequence,
            "durable_next_decide_request_sequence": self.durable_next_decide_request_sequence,
            "decisions": {did: decision.as_dict() for did, decision in self.decisions.items()},
        }


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False,
    )


def _ascii_digits(value: str) -> bool:
    return bool(value) and all(c in "0123456789" for c in value)


def request_payload_hash(method: str, scope: Mapping[str, Any], fields: Mapping[str, Any]) -> str:
    """Local conflict fingerprint; Rust remains authoritative for wire hashes.

    The client requires the caller to retry the identical request, including
    now_ms. New code should pass outcome_time_ms to separate stable observation
    time from delivery/retry time. Scope and method are part of the fingerprint.
    """
    # include_policy_diagnostics only changes the response projection; the
    # Runtime's decide-v2 request hash deliberately excludes it.
    ignored = {"scope", "include_policy_diagnostics"} if method == "decide" else {"scope"}
    stable_fields = {k: v for k, v in fields.items() if k not in ignored}
    return hashlib.sha256(
        canonical_json({"method": method, "scope": wire_scope(scope), "fields": stable_fields}).encode("utf-8")
    ).hexdigest()


def normalized_stored_outcome(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise LocalValidationError("stored outcome must be an object")
    if "actualCost" in value or "actualLatency" in value or "slaTimeout" in value:
        value = {
            "quality": value.get("quality"),
            "actual_cost": value.get("actualCost"),
            "actual_latency": value.get("actualLatency"),
            "sla_timeout": value.get("slaTimeout"),
        }
    return wire_outcome(value)


def feedback_event(
    decision_id: str,
    action_id: str,
    reward: float,
    outcome_time_ms: Optional[int],
    outcome: Mapping[str, Any],
    scope: Mapping[str, Any],
    epoch: int,
) -> Dict[str, Any]:
    return {
        "scope": wire_scope(scope),
        "epoch": epoch,
        "decision_id": decision_id,
        "action_id": action_id,
        "reward": reward,
        "outcome_time_ms": outcome_time_ms,
        "outcome": wire_outcome(outcome),
    }


def feedback_event_hash(event: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(event).encode("utf-8")).hexdigest()


def decision_scope_namespace(scope: Any) -> str:
    wire = wire_scope(scope)
    client = wire["clientIdentityName"]
    partition = wire["partitionKey"]
    encoded = canonical_json([
        len(client.encode("utf-8")), client,
        len(partition.encode("utf-8")), partition,
    ]).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def validate_decide_request_id(request_id: Any, epoch: int, scope: Any) -> int:
    if not isinstance(request_id, str):
        raise LocalValidationError("Decide request_id must be a string")
    parts = request_id.split("-")
    namespace = decision_scope_namespace(scope)
    if (
        len(parts) != 4 or parts[0] != "r"
        or parts[1] != str(epoch) or not _ascii_digits(parts[1])
        or not _ascii_digits(parts[2]) or int(parts[2]) == 0
        or parts[3] != namespace
    ):
        raise LocalValidationError(
            "new Decide request_id must be r-<current epoch>-<sequence>-<scope namespace>; "
            "opaque IDs are accepted only when retrying their original request"
        )
    if int(parts[2]) >= 2**64 - 1:
        raise LocalValidationError("Decide request sequence has no available successor")
    return int(parts[2])


def validate_decision_id(decision_id: Any, epoch: Optional[int], scope: Any) -> int:
    if not isinstance(decision_id, str):
        raise LocalValidationError("decision_id must be a string")
    parts = decision_id.split("-")
    namespace = decision_scope_namespace(scope)
    if (
        len(parts) != 4 or parts[0] != "d"
        or (epoch is not None and parts[1] != str(epoch))
        or not _ascii_digits(parts[1]) or int(parts[1]) == 0
        or not _ascii_digits(parts[2]) or int(parts[2]) == 0 or parts[3] != namespace
    ):
        raise LocalValidationError("decision ID does not match this scope/epoch namespace")
    return int(parts[2])


def _request_id(value: Optional[str]) -> str:
    rid = value or uuid.uuid4().hex
    if not isinstance(rid, str) or not rid or len(rid.encode("utf-8")) > MAX_REQUEST_ID:
        raise LocalValidationError("request_id must be a nonempty string of at most 128 UTF-8 bytes")
    return rid


def _committed_protocol_error(client: "RillAdaptiveClient", rid: str, message: str) -> RequestUnknown:
    """A valid mutation response with an unexpected schema may have committed."""
    record = client._unresolved if client._unresolved and client._unresolved.request_id == rid else next(
        (r for r in reversed(client._requests.values()) if r.request_id == rid),
        None,
    )
    if record is not None:
        record.status = "unknown"
        record.pinned = True
        if client._unresolved is None:
            client._unresolved = record
        client._recovery_required = True
        client._save_journal()
    return RequestUnknown(message, request_id=rid)


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ProtocolError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def normalize_evidence(raw: Any) -> Dict[str, Any]:
    if (
        not isinstance(raw, dict)
        or not EVIDENCE_KEYS.issubset(raw)
        or not set(raw).issubset(EVIDENCE_KEYS | EVIDENCE_OPTIONAL_KEYS)
    ):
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
        "next_decide_request_sequence": _integer(
            raw["nextDecideRequestSequence"], "nextDecideRequestSequence", minimum=1
        ),
    }


def wire_scope(scope: Any) -> Dict[str, str]:
    """Map a client, ScopeState or (client, partition) pair to wire scope."""
    if isinstance(scope, RillAdaptiveClient):
        client, partition = scope.client_name, scope.partition
    elif isinstance(scope, ScopeState):
        client, partition = scope.client_name, scope.partition
    elif isinstance(scope, Mapping):
        client = scope.get(
            "clientIdentityName",
            scope.get("client_identity_name", scope.get("client_name")),
        )
        partition = scope.get("partitionKey", scope.get("partition_key", scope.get("partition")))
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
    if set(outcome) == {"quality", "actualCost", "actualLatency", "slaTimeout"}:
        return {
            "quality": outcome["quality"],
            "actualCost": outcome["actualCost"],
            "actualLatency": outcome["actualLatency"],
            "slaTimeout": outcome["slaTimeout"],
        }
    if set(outcome) - {"quality", "actual_cost", "actual_latency", "sla_timeout"}:
        raise LocalValidationError("outcome has unsupported fields")
    result = {}
    for host_name, wire_name in (
        ("quality", "quality"),
        ("actual_cost", "actualCost"),
        ("actual_latency", "actualLatency"),
        ("sla_timeout", "slaTimeout"),
    ):
        if host_name not in outcome:
            raise LocalValidationError(f"outcome missing {host_name}")
        value = outcome[host_name]
        if host_name != "sla_timeout" and (
            type(value) not in (int, float) or not math.isfinite(float(value))
        ):
            raise LocalValidationError(f"{host_name} must be a finite number")
        result[wire_name] = value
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
                message = json.loads(
                    line,
                    parse_constant=lambda value: (_ for _ in ()).throw(
                        ValueError(f"non-finite JSON number {value}")
                    ),
                )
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
        trace_max_bytes: int = 8 * 1024 * 1024,
        trace_backups: int = 2,
        request_journal_path: Optional[os.PathLike[str] | str] = None,
        max_requests: int = 2048,
        max_decisions_per_scope: int = 512,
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
        for name, value, minimum in (
            ("trace_max_bytes", trace_max_bytes, 65536),
            ("trace_backups", trace_backups, 0),
            ("max_requests", max_requests, 64),
            ("max_decisions_per_scope", max_decisions_per_scope, 16),
        ):
            if type(value) is not int or value < minimum:
                raise LocalValidationError(f"{name} must be an integer >= {minimum}")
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
        self.trace_max_bytes = trace_max_bytes
        self.trace_backups = trace_backups
        self.request_journal_path = (
            Path(request_journal_path).expanduser().absolute() if request_journal_path else None
        )
        self.max_requests = max_requests
        self.max_decisions_per_scope = max_decisions_per_scope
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
        self._unresolved: Optional[RequestRecord] = None
        self._reconciled: set[str] = set()
        self.process_history: list[Dict[str, Any]] = []
        self.start_count = 0
        self.restart_count = 0
        self._frames: Optional["queue.Queue[Tuple[str, Any]]"] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_handle: Any = None
        # RLock lets restart() reuse call() while still serializing all requests.
        self._call_lock = threading.RLock()
        self.scope_state = ScopeState(client_name, partition)
        self._scopes: Dict[Tuple[str, str], ScopeState] = {
            (client_name, partition): self.scope_state,
        }
        self._last_evidence: Optional[Dict[str, Any]] = None
        self._requests: "OrderedDict[Tuple[str, str, str], RequestRecord]" = OrderedDict()
        self._journal_loaded = False
        if self.request_journal_path is not None:
            self._load_journal()
        if autostart:
            self.start()

    @staticmethod
    def _request_key(scope: Mapping[str, Any], rid: str) -> Tuple[str, str, str]:
        wire = wire_scope(scope)
        return (wire["clientIdentityName"], wire["partitionKey"], rid)

    def _scope_for(self, scope: Any = None) -> ScopeState:
        wire = wire_scope(scope) if scope else wire_scope(self.scope)
        key = (wire["clientIdentityName"], wire["partitionKey"])
        if key == self.scope_state.key:
            return self.scope_state
        state = self._scopes.get(key)
        if state is None:
            state = ScopeState(*key)
            self._scopes[key] = state
        return state

    def _load_journal(self) -> None:
        assert self.request_journal_path is not None
        path = self.request_journal_path
        try:
            if path.is_symlink() or not path.is_file():
                return
            if path.stat().st_size > MAX_JOURNAL_READ:
                raise LocalValidationError("request journal exceeds bounded read")
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        try:
            snapshot = json.loads(raw)
            records = snapshot["requests"]
            if snapshot.get("schema") != "rillml-request-journal-v1" or not isinstance(records, list):
                raise ValueError("schema/requests")
            for item in records[-self.max_requests:]:
                record = RequestRecord.from_dict(item)
                key = self._request_key(record.scope, record.request_id)
                self._requests[key] = record
                if record.method == "decide" and record.epoch is not None:
                    scope = self._scope_for(record.scope)
                    if scope.epoch is None or record.epoch >= scope.epoch:
                        scope.epoch = record.epoch
                    try:
                        sequence = validate_decide_request_id(
                            record.request_id, record.epoch, record.scope
                        )
                    except LocalValidationError:
                        pass
                    else:
                        scope.next_decide_request_sequence = max(
                            scope.next_decide_request_sequence or 1, sequence + 1
                        )
                if record.decision is not None:
                    scope = self._scope_for(record.scope)
                    record.decision.selected_features = []
                    scope.remember(
                        record.decision,
                        limit=self.max_decisions_per_scope,
                        pinned=record.decision.status == "pending",
                    )
                if record.status in {"pending", "unknown", "unknown_commit"}:
                    if record.send_state == "not_sent" and record.status == "pending":
                        # Crash between journal creation and the first write:
                        # no request was sent and no recovery obligation exists.
                        record.pinned = False
                        continue
                    if record.status != "unknown_commit":
                        record.status = "unknown"
                    record.send_state = "sent_unknown"
                    record.pinned = True
                    self._unresolved = record
                    self._recovery_required = True
            self._journal_loaded = True
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            if isinstance(exc, LocalValidationError):
                raise
            raise LocalValidationError(f"invalid request journal {path}: {exc}") from exc

    def _save_journal(self) -> None:
        if self.request_journal_path is None:
            return
        path = self.request_journal_path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Never persist views, outcomes, reward or features. Stable timestamps
        # are retained solely to replay the identical logical request; the
        # original payload remains in the host's task/execution record.
        records = [
            record.as_dict() for record in self._requests.values()
            if record.pinned or record.status in {"pending", "unknown", "committed_history"}
        ][-self.max_requests:]
        snapshot = {"schema": "rillml-request-journal-v1", "requests": records}
        raw = (json.dumps(snapshot, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(raw) > MAX_JOURNAL_READ:
            raise LocalValidationError("pinned request journal exceeds bound; resolve or prune records")
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with temporary.open("wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    def _remember_request(self, record: RequestRecord) -> None:
        key = self._request_key(record.scope, record.request_id)
        self._requests[key] = record
        self._requests.move_to_end(key)
        if len(self._requests) > self.max_requests:
            removable = [
                k for k, r in self._requests.items()
                if not r.pinned and (
                    r.status not in {"pending", "unknown"}
                    or (r.status == "pending" and r.send_state == "not_sent")
                )
            ]
            while len(self._requests) > self.max_requests and removable:
                self._requests.pop(removable.pop(0), None)
        if len(self._requests) > self.max_requests:
            raise LocalValidationError("too many pinned/unknown requests; reconcile before new work")
        self._save_journal()

    def _resolve_request(self, rid: str, scope: Any = None) -> None:
        wire = wire_scope(scope or self.scope)
        if (
            self._unresolved is not None
            and self._unresolved.request_id == rid
            and self._unresolved.scope == wire
        ):
            self._unresolved = None
        record = self._requests.get(self._request_key(wire, rid))
        if record is not None:
            record.pinned = False
            if record.status not in {"committed_history", "cancelled_history"}:
                record.status = "resolved"
        if self._unresolved is None:
            self._unresolved = next(
                (
                    r for r in self._requests.values()
                    if r.status in {"unknown", "unknown_commit"} and r.pinned
                ),
                None,
            )
        self._recovery_required = self._unresolved is not None
        self._save_journal()

    def _check_request_conflict(self, method: str, scope: Mapping[str, Any], fields: Mapping[str, Any], rid: str) -> RequestRecord:
        wire = wire_scope(scope)
        digest = request_payload_hash(method, wire, fields)
        key = (wire["clientIdentityName"], wire["partitionKey"], rid)
        previous = self._requests.get(key)
        if previous is not None:
            if previous.method != method or previous.payload_hash != digest:
                raise LocalValidationError(
                    f"request id {rid!r} was already used in this scope with different stable payload"
                )
            self._requests.move_to_end(key)
            if previous.status in {"rejected", "resolved"}:
                previous.status = "pending"
                previous.send_state = "not_sent"
                previous.pinned = True
            return previous
        # Request identity is scoped. The same random/correlation ID in two
        # different partitions is not a cross-scope payload conflict; scope is
        # always included in the local fingerprint and sent on the wire.
        record = RequestRecord(
            request_id=rid, method=method, scope=wire, payload_hash=digest,
            status="pending", pinned=True,
        )
        self._remember_request(record)
        return record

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
        self._reader_thread = thread
        thread.start()
        self.process_history.append({"event": "start", "pid": self.process.pid, "start_count": self.start_count})

    def _trace(self, event: Mapping[str, Any]) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        entry = dict(event)
        entry["pid"] = self.pid
        entry["unixMs"] = int(time.time() * 1000)
        line = (json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n").encode()
        try:
            size = self.trace_path.stat().st_size if self.trace_path.exists() else 0
            if size + len(line) > self.trace_max_bytes:
                for index in range(max(0, self.trace_backups - 1), 0, -1):
                    source = self.trace_path.with_name(self.trace_path.name + f".{index}")
                    target = self.trace_path.with_name(self.trace_path.name + f".{index + 1}")
                    if source.exists():
                        os.replace(source, target)
                if self.trace_backups:
                    os.replace(self.trace_path, self.trace_path.with_name(self.trace_path.name + ".1"))
                else:
                    self.trace_path.unlink(missing_ok=True)
            fd = os.open(self.trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as handle:
                handle.write(line)
        except OSError:
            # Observability must not turn a committed mutation into Unknown.
            return

    def _record_evidence(self, evidence: Mapping[str, Any], scope: Any = None) -> Dict[str, Any]:
        current = dict(evidence)
        state = self._scope_for(scope)
        old_model = state.model_identity
        if old_model is not None and current["model_identity"] != old_model:
            raise ProtocolError(f"model identity changed within scope: {old_model!r} -> {current['model_identity']!r}")
        if state.epoch is not None and current["decision_epoch"] < state.epoch:
            raise ProtocolError("decision epoch moved backwards; refusing to mix scope generations")
        if state.epoch is not None and current["decision_epoch"] > state.epoch:
            # An administrative fence intentionally resets request/revision
            # high-water marks. Do not apply same-epoch monotonic checks.
            state.next_decide_request_sequence = None
            state.durable_next_decide_request_sequence = None
        if (
            state.epoch == current["decision_epoch"]
            and state.durable_next_decide_request_sequence is not None
            and current["next_decide_request_sequence"]
            < state.durable_next_decide_request_sequence
        ):
            raise ProtocolError("durable Decide request sequence moved backwards within an epoch")
        if state.revision is not None:
            if current["decision_epoch"] == state.epoch and current["state_revision"] < state.revision:
                raise ProtocolError("state revision moved backwards; refusing implicit reset")
            if (
                current["decision_epoch"] == state.epoch
                and current["state_revision"] == state.revision
                and current["durable_sha256"] != state.durable_sha256
            ):
                raise ProtocolError("same epoch/revision has a different durable hash")
        state = self._scope_for(scope)
        state.model_identity = current["model_identity"]
        state.revision = current["state_revision"]
        state.learning_updates = current["learning_updates"]
        state.durable_sha256 = current["durable_sha256"]
        state.next_decide_request_sequence = max(
            state.next_decide_request_sequence or 1,
            current["next_decide_request_sequence"],
        )
        state.durable_next_decide_request_sequence = current["next_decide_request_sequence"]
        state.epoch = current["decision_epoch"]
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
            field_map = dict(fields or {})
            raw_scope = field_map.get("scope")
            scope = wire_scope(raw_scope if raw_scope is not None else self.scope)
            if self._recovery_required:
                unresolved = self._unresolved
                unresolved_rid = unresolved.request_id if unresolved else None
                allowed_recovery = (
                    method in {"inspect", "query", "restart"}
                    or (
                        unresolved is not None
                        and rid == unresolved_rid
                        and scope == unresolved.scope
                        and rid in self._reconciled
                    )
                )
                if not allowed_recovery:
                    raise RequestUnknown(
                        "previous mutation is unresolved; query/reconcile its original scope and stable ID before new work",
                        request_id=rid,
                        request_state=(
                            "unknown_commit" if unresolved is not None
                            and unresolved.status == "unknown_commit" else "sent_unknown"
                        ),
                    )
            if self.process is None or self.process.poll() is not None or self._frames is None:
                raise TransportError(
                    "runtime is not running; call restart() before reconciliation or new work",
                    request_id=rid,
                )
            if method in MUTATING_METHODS:
                request_record = self._check_request_conflict(method, scope, field_map, rid)
                request_record.decision_id = field_map.get("decision_id")
                request_record.action_id = field_map.get("action_id")
                if field_map.get("now_ms") is not None:
                    request_record.now_ms = field_map["now_ms"]
                if field_map.get("outcome_time_ms") is not None:
                    request_record.outcome_time_ms = field_map["outcome_time_ms"]
                scope_state = self._scopes.get((scope["clientIdentityName"], scope["partitionKey"]))
                if scope_state is not None:
                    request_record.epoch = scope_state.epoch
                    if request_record.decision_id in scope_state.decisions:
                        request_record.decision = scope_state.decisions[request_record.decision_id]
                self._save_journal()
            else:
                request_record = None
            request = {"request_id": rid, "method": method, **field_map}
            try:
                raw = (json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                if len(raw) - 1 > MAX_FRAME:
                    raise LocalValidationError(f"request JSON exceeds {MAX_FRAME} bytes")
            except (TypeError, ValueError, LocalValidationError) as exc:
                if request_record is not None:
                    request_record.status = "rejected"
                    request_record.send_state = "not_sent"
                    request_record.pinned = False
                    self._save_journal()
                if isinstance(exc, LocalValidationError):
                    raise RequestNotSent(str(exc), request_id=rid) from None
                raise RequestNotSent(f"request is not finite JSON: {exc}", request_id=rid) from None
            process = self.process
            frames = self._frames
            self._trace({"direction": "request", "request": request})
            if request_record is not None:
                # Persist the transition before touching stdin. A crash after
                # this point can no longer be classified as definitely unsent.
                request_record.send_state = "sending"
                self._save_journal()
            try:
                assert process.stdin is not None
                process.stdin.write(raw)
                process.stdin.flush()
                if after_send is not None:
                    after_send()
            except Exception as exc:
                self._trace({"direction": "write_error", "request_id": rid, "error": str(exc)})
                self._discard_after_unknown(rid, method, scope, request_record)
                raise RequestUnknown(f"{method} write/flush failed: {exc}; outcome unknown", request_id=rid) from exc
            if before_wait is not None:
                before_wait()
            deadline = self.timeout if timeout is None else timeout
            try:
                kind, value = frames.get(timeout=deadline)
            except queue.Empty:
                self._trace({"direction": "timeout", "request_id": rid})
                self._discard_after_unknown(rid, method, scope, request_record)
                raise RequestUnknown(
                    f"{method} timed out after {deadline}s; commit state is unknown and the connection is discarded",
                    request_id=rid,
                ) from None
            if kind != "message":
                self._trace({"direction": "transport_error", "request_id": rid, "kind": kind, "value": value})
                self._discard_after_unknown(rid, method, scope, request_record)
                raise RequestUnknown(
                    f"{method} transport failure ({kind}: {value}); commit state is unknown",
                    request_id=rid,
                )
            message = value
            if not isinstance(message, dict):
                self._discard_after_unknown(rid, method, scope, request_record)
                raise RequestUnknown(f"{method} response is not an object; outcome unknown", request_id=rid)
            keys = set(message)
            valid_envelope = (
                keys == {"request_id", "result"}
                or keys == {"request_id", "error"}
            )
            if not valid_envelope or message.get("request_id") != rid:
                self._discard_after_unknown(rid, method, scope, request_record)
                raise RequestUnknown(
                    f"{method} response envelope/request id mismatch: {message!r}",
                    request_id=rid,
                )
            if "error" in message:
                error = message["error"]
                if not isinstance(error, dict) or set(error) != {"code", "message", "retryable"}:
                    self._discard_after_unknown(rid, method, scope, request_record)
                    raise RequestUnknown(f"{method} malformed error envelope; outcome unknown", request_id=rid)
                self._trace({"direction": "response", "request_id": rid, "response": message})
                if error.get("code") in {"durable_commit_failed", "unknown_commit"}:
                    if request_record is not None:
                        request_record.status = (
                            "unknown_commit" if error.get("code") == "unknown_commit"
                            else "unknown"
                        )
                        # Transport phase stays sent_unknown; status retains
                        # the Runtime's definite unknown-commit error code.
                        request_record.send_state = "sent_unknown"
                        request_record.pinned = True
                        if self._unresolved is None:
                            self._unresolved = request_record
                    self._recovery_required = self._unresolved is not None
                    self._save_journal()
                elif request_record is not None and not error.get("unknown", False):
                    # A definite rejection did not commit this mutation.
                    request_record.status = "rejected"
                    request_record.send_state = "sent"
                    request_record.pinned = False
                    self._save_journal()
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

    def _discard_after_unknown(
        self,
        rid: str,
        method: str,
        scope: Mapping[str, Any],
        record: Optional[RequestRecord],
    ) -> None:
        """Kill a possibly desynchronized process and require reconciliation."""
        if method in MUTATING_METHODS and record is not None:
            record.status = "unknown"
            record.send_state = "sent_unknown"
            record.pinned = True
            if self._unresolved is None:
                self._unresolved = record
            self._save_journal()
        try:
            self.stop(graceful=False)
        finally:
            self._recovery_required = self._unresolved is not None

    def _scope_fields(self, scope: Any) -> Dict[str, Any]:
        if scope is None or self._is_own_scope(scope):
            return {}
        return {"scope": wire_scope(scope)}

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
        return self._record_evidence(evidence, scope)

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
        asset = result.get("assetIdentity")
        if asset is not None:
            if not isinstance(asset, str) or len(asset) != 64:
                raise ProtocolError("invalid handshake assetIdentity")
            state = self._scope_for(scope)
            if state.asset_identity is not None and state.asset_identity != asset:
                raise ProtocolError("signed asset identity changed within scope")
            state.asset_identity = asset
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
        return self._record_evidence(evidence, scope)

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

    def reserve_decide_request_id(self, *, scope: Any = None) -> str:
        """Reserve a new structured Decide correlation ID without sending it."""
        return self._decide_request_id(scope, None)

    def _decide_request_id(self, scope: Any, request_id: Optional[str]) -> str:
        wire = wire_scope(scope or self.scope)
        if request_id is not None:
            rid = _request_id(request_id)
            # A retained retry may predate the local journal high-water mark.
            # Exact payload checking and Runtime index lookup remain mandatory.
            if self._requests.get(self._request_key(wire, rid)) is not None:
                return rid
        state = self._scope_for(wire)
        if state.epoch is None:
            self.inspect(scope=wire)
        epoch = state.epoch
        if epoch is None:
            raise ProtocolError("inspect did not establish decision epoch")
        if request_id is None:
            sequence = state.next_decide_request_sequence or 1
            if sequence >= 2**64 - 1:
                raise LocalValidationError("Decide request sequence has no available successor")
            rid = f"r-{epoch}-{sequence}-{decision_scope_namespace(wire)}"
            # Reserve before send. A later Unknown/transport failure must not
            # reuse this sequence for a different logical decision.
            state.next_decide_request_sequence = sequence + 1
            return rid
        validate_decide_request_id(rid, epoch, wire)
        return rid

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
        include_policy_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        rid = self._decide_request_id(scope, request_id)
        wire = wire_view(view)
        fields: Dict[str, Any] = {"view": wire, "probe_allowed": bool(probe_allowed), **self._scope_fields(scope)}
        if include_policy_diagnostics:
            fields["include_policy_diagnostics"] = True
        if now_ms is not None:
            if type(now_ms) is not int or now_ms < 0:
                raise LocalValidationError("now_ms must be a nonnegative integer")
            fields["now_ms"] = now_ms
        if self.logical_clock and now_ms is None:
            raise LocalValidationError("logical-clock decide requires explicit relative now_ms")
        raw = self.call("decide", fields, request_id=rid, after_send=after_send, before_wait=before_wait)
        required_receipt = {"action_id", "decision_id", "state", "decision_mode"}
        receipt_keys = set(raw) if isinstance(raw, dict) else set()
        if (
            not isinstance(raw, dict)
            or receipt_keys not in (required_receipt, required_receipt | {"policy"})
            or ("policy" in raw and not isinstance(raw["policy"], dict))
        ):
            raise _committed_protocol_error(self, rid, f"invalid decide receipt; commit unknown: {raw!r}")
        try:
            evidence = normalize_evidence(raw["state"])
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
            try:
                validate_decision_id(did, evidence["decision_epoch"], scope or self.scope)
            except LocalValidationError as exc:
                raise _committed_protocol_error(self, rid, f"{exc}; commit unknown") from exc
        try:
            evidence = self._record_evidence(evidence, scope)
        except ProtocolError as exc:
            raise _committed_protocol_error(self, rid, f"inconsistent decide evidence; commit unknown: {exc}") from exc
        if action is not None:
            selected = next(c for c in wire["candidates"] if c["id"] == action)
            decision = PendingDecision(
                decision_id=did,
                request_id=rid,
                action_id=action,
                epoch=evidence["decision_epoch"],
                decision_revision=evidence["state_revision"],
                selected_features=list(selected["features"]),
            )
            self._scope_for(scope).remember(
                decision, limit=self.max_decisions_per_scope,
            )
        record = self._requests.get(self._request_key(scope or self.scope, rid))
        if record is not None:
            record.epoch = evidence["decision_epoch"]
            if action is not None:
                record.decision_id = did
                record.action_id = action
                record.decision = decision
            record.status = "committed_history" if action is not None else "deferred_history"
            record.pinned = False
            self._save_journal()
            self._resolve_request(rid, scope)
        receipt = {
            "action_id": action,
            "decision_id": did,
            "request_id": rid,
            "state": evidence,
            "decision_mode": mode,
        }
        if "policy" in raw:
            receipt["policy"] = raw["policy"]
        return receipt

    def feedback(
        self,
        decision_id: str,
        action_id: str,
        reward: float,
        now_ms: int,
        outcome: Mapping[str, Any],
        *,
        outcome_time_ms: Optional[int] = None,
        scope: Any = None,
        request_id: Optional[str] = None,
        after_send: Optional[Any] = None,
        before_wait: Optional[Any] = None,
    ) -> Dict[str, Any]:
        rid = _request_id(request_id)
        if not isinstance(decision_id, str) or not decision_id or not isinstance(action_id, str) or not action_id:
            raise LocalValidationError("decision_id/action_id must be nonempty strings")
        if type(now_ms) is not int or now_ms < 0:
            raise LocalValidationError("feedback now_ms must be a nonnegative active-clock value")
        if outcome_time_ms is not None and (
            type(outcome_time_ms) is not int or outcome_time_ms < 0
        ):
            raise LocalValidationError("outcome_time_ms must be a nonnegative active-clock value")
        try:
            reward = float(reward)
            if not math.isfinite(reward):
                raise ValueError("nonfinite reward")
        except (TypeError, ValueError):
            raise LocalValidationError("reward must be a finite number") from None
        wire_outcome_value = wire_outcome(outcome)
        fields: Dict[str, Any] = {
            "decision_id": decision_id,
            "action_id": action_id,
            "reward": reward,
            "now_ms": now_ms,
            "outcome": wire_outcome_value,
            **self._scope_fields(scope),
        }
        if outcome_time_ms is not None:
            fields["outcome_time_ms"] = outcome_time_ms
        raw = self.call(
            "feedback",
            fields,
            request_id=rid,
            after_send=after_send,
            before_wait=before_wait,
        )
        if not isinstance(raw, dict) or set(raw) != {"status", "decision_id", "action_id", "state", "observation_status"}:
            raise _committed_protocol_error(self, rid, f"invalid feedback receipt; commit unknown: {raw!r}")
        if raw["status"] not in {"learned", "accepted_no_update"}:
            raise _committed_protocol_error(self, rid, f"invalid feedback status {raw['status']!r}; commit unknown")
        if raw["observation_status"] != "committed":
            raise _committed_protocol_error(self, rid, "feedback observation is not committed; commit unknown")
        try:
            evidence = normalize_evidence(raw["state"])
        except ProtocolError as exc:
            raise _committed_protocol_error(self, rid, f"invalid feedback evidence; commit unknown: {exc}") from exc
        if raw["decision_id"] != decision_id or raw["action_id"] != action_id:
            raise _committed_protocol_error(self, rid, "feedback receipt does not match requested decision/action; commit unknown")
        state = self._scope_for(scope)
        expected_epoch = state.epoch
        try:
            validate_decision_id(decision_id, expected_epoch or evidence["decision_epoch"], scope or self.scope)
        except LocalValidationError as exc:
            raise _committed_protocol_error(self, rid, f"feedback scope/epoch mismatch: {exc}") from exc
        event_time = outcome_time_ms if outcome_time_ms is not None else (
            now_ms if self.logical_clock else None
        )
        if event_time is not None and self.logical_clock and self.logical_epoch_ms is not None:
            event_time = self.logical_epoch_ms + event_time
        event = feedback_event(
            decision_id, action_id, reward, event_time, wire_outcome_value,
            scope or self.scope, evidence["decision_epoch"],
        )
        try:
            evidence = self._record_evidence(evidence, scope)
        except ProtocolError as exc:
            raise _committed_protocol_error(self, rid, f"inconsistent feedback evidence; commit unknown: {exc}") from exc
        pending = state.decisions.get(decision_id)
        if pending is None:
            pending = PendingDecision(
                decision_id=decision_id, request_id=rid, action_id=action_id,
                epoch=evidence["decision_epoch"], decision_revision=evidence["state_revision"],
                selected_features=[],
            )
        if pending.action_id != action_id or pending.epoch != evidence["decision_epoch"]:
            raise _committed_protocol_error(self, rid, "feedback does not match cached decision action/epoch")
        pending.status = "committed"
        pending.terminal = True
        pending.feedback_request_id = rid
        pending.feedback_event_hash = feedback_event_hash(event)
        state.remember(pending, limit=self.max_decisions_per_scope)
        record = self._requests.get(self._request_key(scope or self.scope, rid))
        if record is not None:
            record.decision = pending
            record.epoch = evidence["decision_epoch"]
            record.status = "committed_history"
            record.pinned = False
        self._resolve_request(rid, scope)
        return {
            "status": raw["status"],
            "decision_id": raw["decision_id"],
            "action_id": raw["action_id"],
            "state": evidence,
            "observation_status": raw["observation_status"],
            "event_hash": feedback_event_hash(event),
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
        evidence = self._record_evidence(evidence, scope)
        pending = self._scope_for(scope).decisions.get(decision_id)
        if pending is not None:
            pending.status = "cancelled"
            pending.terminal = True
        record = self._requests.get(self._request_key(scope or self.scope, rid))
        if record is not None:
            record.status = "cancelled_history"
            record.pinned = False
        self._resolve_request(rid, scope)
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
        if not isinstance(raw, dict) or not {"status", "decisionId", "actionId", "state"} <= set(raw):
            raise ProtocolError(f"invalid query receipt: {raw!r}")
        status = raw["status"]
        if status not in {
            "pending", "committed", "cancelled", "expired", "deferred",
            "unknown", "rejected", "rejected_invalid_time", "pruned",
        }:
            raise ProtocolError(f"unexpected query status {status!r}")
        if raw["decisionId"] is not None and not isinstance(raw["decisionId"], str):
            raise ProtocolError("query decisionId type")
        if raw["actionId"] is not None and not isinstance(raw["actionId"], str):
            raise ProtocolError("query actionId type")
        evidence = normalize_evidence(raw["state"])
        state = self._scope_for(scope)
        if raw["decisionId"] is not None:
            validate_decision_id(raw["decisionId"], None, scope or self.scope)
        if (
            state.epoch is not None
            and evidence["decision_epoch"] != state.epoch
            and raw["decisionId"] is not None
        ):
            # Historical query in a fenced epoch: do not rewind the current
            # scope's revision/evidence high-water mark.
            historical_evidence = dict(evidence)
            evidence = historical_evidence
        else:
            evidence = self._record_evidence(evidence, scope)
        result = {
            "status": status,
            "decision_id": raw["decisionId"],
            "action_id": raw["actionId"],
            "state": evidence,
            # Query is historical evidence only. It never authorizes execution.
            "execution_authorized": False,
        }
        observation = raw.get("observation")
        if observation is not None:
            if not isinstance(observation, dict):
                raise ProtocolError("query observation must be an object")
            for wire_name, host_name in (
                ("reward", "reward"), ("outcomeTimeMs", "outcome_time_ms"),
                ("outcome", "outcome"),
                ("feedbackRequestId", "feedback_request_id"),
                ("learningUpdate", "learning_update"),
            ):
                if wire_name in observation:
                    result[host_name] = observation[wire_name]
        for wire_name, host_name in (
            ("reward", "reward"), ("outcomeTimeMs", "outcome_time_ms"),
            ("outcome", "outcome"), ("feedbackRequestId", "feedback_request_id"),
            ("requestHash", "request_hash"), ("feedbackHash", "feedback_hash"),
            ("eventHash", "event_hash"), ("epoch", "epoch"),
        ):
            if wire_name in raw:
                result[host_name] = raw[wire_name]
        return result

    def reconcile_decide(
        self,
        correlation_id: str,
        view: Mapping[str, Any],
        *,
        now_ms: Optional[int] = None,
        probe_allowed: bool = False,
        scope: Any = None,
        request_id: Optional[str] = None,
        allow_committed_replay: bool = False,
    ) -> Dict[str, Any]:
        """Reconcile a lost decide without granting new tool execution.

        Only an unexpired pending receipt may be replayed, and even that is the
        same logical decision, not permission to execute it a second time.
        committed/cancelled/expired/rejected/pruned are history and never an
        execution permit. ``allow_committed_replay`` is retained only for callers
        that explicitly need the original receipt; it still sets
        execution_authorized=False and must not run a tool.
        """
        rid = _request_id(request_id or correlation_id)
        wire = wire_scope(scope or self.scope)
        if rid != correlation_id:
            raise LocalValidationError("replayed decide request_id must equal correlation_id")
        local = self._requests.get((wire["clientIdentityName"], wire["partitionKey"], rid))
        if local is None or local.method != "decide":
            raise RequestUnknown(
                "no original stable decide record in this host; supply its durable task record and stop "
                "(a restarted client never invents a replacement decision)",
                request_id=rid,
            )
        if local.payload_hash != request_payload_hash(
            "decide", wire,
            {
                "view": wire_view(view), "probe_allowed": bool(probe_allowed),
                **({"now_ms": now_ms} if now_ms is not None else {}),
            },
        ):
            raise LocalValidationError("reconcile_decide payload differs from the original stable request")
        query = self.query(correlation_id=correlation_id, scope=wire)
        if query["status"] == "deferred":
            self._resolve_request(rid, wire)
            record = self._requests.get((wire["clientIdentityName"], wire["partitionKey"], rid))
            if record is not None:
                record.status = "deferred_history"
            return {
                "action_id": None, "decision_id": None, "decision_mode": "defer",
                "request_id": rid, "state": query["state"], "execution_authorized": False,
                "reconciliation": {"queried_status": query["status"], "replayed": False, "request_id": rid},
            }
        if query["status"] == "committed":
            self._resolve_request(rid, wire)
            if not allow_committed_replay:
                raise DecisionNotRedeemable(
                    "committed decide is historical feedback state, not a new execution authorization",
                    request_id=rid, query=query,
                )
            return {
                "action_id": query["action_id"], "decision_id": query["decision_id"],
                "request_id": rid, "decision_mode": "unknown_history", "state": query["state"],
                "execution_authorized": False,
                "reconciliation": {"queried_status": query["status"], "replayed": False, "request_id": rid},
            }
        if query["status"] != "pending":
            if query["status"] in {"cancelled", "expired", "rejected", "rejected_invalid_time"}:
                # The terminal record resolves the transport uncertainty, even
                # though it can never become a new execution permit.
                self._resolve_request(rid, wire)
            raise DecisionNotRedeemable(
                f"decide correlation {correlation_id!r} is {query['status']!r}; not redeemable for execution",
                request_id=rid, query=query,
            )
        if query["decision_id"] is None or query["action_id"] is None:
            raise RequestUnknown(
                f"decide correlation {correlation_id!r} has no retained decision receipt; replay blocked",
                request_id=rid,
            )
        validate_decision_id(query["decision_id"], query["state"]["decision_epoch"], wire)
        self._reconciled.add(rid)
        try:
            receipt = self.decide(
                view, now_ms=now_ms, probe_allowed=probe_allowed, scope=wire, request_id=rid,
            )
        finally:
            self._reconciled.discard(rid)
        receipt["execution_authorized"] = False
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
        outcome_time_ms: Optional[int] = None,
        scope: Any = None,
        epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resolve a lost feedback response without duplicate learning.

        ``committed`` alone is insufficient: scope/epoch/decision/action and
        the stable reward/outcome/time content must match. The same request ID
        is replayed so Rust can compare its authoritative request hash. A
        different committed event is a conflict, not an acknowledgement.
        """
        rid = _request_id(request_id)
        wire = wire_scope(scope or self.scope)
        state = self._scope_for(wire)
        expected_epoch = epoch if epoch is not None else state.epoch
        if expected_epoch is None:
            expected_epoch = self.query(decision_id=decision_id, scope=wire)["state"]["decision_epoch"]
        validate_decision_id(decision_id, expected_epoch, wire)
        reward_value = float(reward)
        key = (wire["clientIdentityName"], wire["partitionKey"], rid)
        local = self._requests.get(key)
        if local is None or local.method != "feedback":
            raise RequestUnknown(
                "no original stable feedback request in this host; restore its durable task record before retry",
                request_id=rid,
            )
        if local.decision_id not in (None, decision_id) or local.action_id not in (None, action_id):
            raise LocalValidationError("feedback reconciliation decision/action differs from original request")
        if local.epoch is not None and local.epoch != expected_epoch:
            raise LocalValidationError("feedback reconciliation epoch differs from original request")
        if local.now_ms is not None:
            now_ms = local.now_ms
        if outcome_time_ms is None and local.outcome_time_ms is not None:
            outcome_time_ms = local.outcome_time_ms
        event_time = outcome_time_ms if outcome_time_ms is not None else (
            now_ms if self.logical_clock else None
        )
        if event_time is not None and self.logical_clock and self.logical_epoch_ms is not None:
            event_time = self.logical_epoch_ms + event_time
        event = feedback_event(
            decision_id, action_id, reward_value, event_time, outcome, wire, expected_epoch,
        )
        digest = feedback_event_hash(event)
        replay_fields: Dict[str, Any] = {
            "decision_id": decision_id,
            "action_id": action_id,
            "reward": reward_value,
            "now_ms": now_ms,
            "outcome": wire_outcome(outcome),
        }
        if outcome_time_ms is not None:
            replay_fields["outcome_time_ms"] = outcome_time_ms
        if local.payload_hash != request_payload_hash("feedback", wire, replay_fields):
            raise LocalValidationError(
                "feedback reconciliation reward/outcome/time differs from the original stable request hash"
            )
        pending = state.decisions.get(decision_id)
        if pending is not None:
            if pending.action_id != action_id or pending.epoch != expected_epoch:
                raise LocalValidationError("feedback reconciliation does not match cached decision action/epoch")
            if pending.feedback_event_hash and pending.feedback_event_hash != digest:
                raise LocalValidationError("committed feedback content differs from original stable event")
        query = self.query(decision_id=decision_id, scope=wire)
        if query["action_id"] != action_id:
            raise LocalValidationError("query decision/action mismatch during feedback reconciliation")
        if query["state"]["decision_epoch"] != expected_epoch:
            raise LocalValidationError("query epoch mismatch during feedback reconciliation")
        if query["status"] == "committed":
            if query.get("reward") is not None and query["reward"] != reward_value:
                raise LocalValidationError("committed feedback reward conflict")
            if query.get("outcome") is not None and normalized_stored_outcome(query["outcome"]) != wire_outcome(outcome):
                raise LocalValidationError("committed structured outcome conflict")
            if (
                event_time is not None
                and query.get("outcome_time_ms") is not None
                and query["outcome_time_ms"] != event_time
            ):
                raise LocalValidationError("committed feedback outcome_time conflict")
            committed_rid = query.get("feedback_request_id")
            if committed_rid not in (None, rid):
                # A different request ID cannot be replayed as though it were
                # the original index entry. Exact local hash + available query
                # fields are sufficient for this read-only reconciliation.
                self._resolve_request(rid, wire)
                return {"action": "verified_committed_by_query", "feedback": None, "query": query}
            self._reconciled.add(rid)
            try:
                # Replay the same stable request even for committed history.
                # Rust verifies its request hash and exact committed content;
                # this prevents a bare status from acknowledging a conflict.
                receipt = self.feedback(
                    decision_id, action_id, reward_value, now_ms, outcome,
                    outcome_time_ms=outcome_time_ms, scope=wire, request_id=rid,
                )
            except RemoteError as exc:
                if exc.code in {"conflicting_duplicate", "conflicting_request", "decision_scope_mismatch", "stale_epoch_or_sequence"}:
                    raise LocalValidationError(f"committed feedback conflict: {exc}") from exc
                raise
            finally:
                self._reconciled.discard(rid)
            return {"action": "verified_committed", "feedback": receipt, "query": query}
        if query["status"] != "pending":
            if query["status"] in {"cancelled", "expired", "rejected", "rejected_invalid_time"}:
                self._resolve_request(rid, wire)
            raise DecisionNotRedeemable(
                f"feedback reconciliation for {decision_id!r} found {query['status']!r}; retry blocked",
                request_id=rid, query=query,
            )
        self._reconciled.add(rid)
        try:
            receipt = self.feedback(
                decision_id, action_id, reward_value, now_ms, outcome,
                outcome_time_ms=outcome_time_ms, scope=wire, request_id=rid,
            )
        finally:
            self._reconciled.discard(rid)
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
        reader = self._reader_thread
        if (
            reader is not None and reader.is_alive()
            and reader is not threading.current_thread()
        ):
            reader.join(timeout=1)
        if self._stderr_handle is not None:
            try:
                self._stderr_handle.close()
            except OSError:
                pass
            self._stderr_handle = None
        self.process = None
        self._frames = None
        self._reader_thread = None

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
        trace_max_bytes=args.trace_max_bytes,
        trace_backups=args.trace_backups,
        request_journal_path=args.request_journal,
        max_requests=args.max_requests,
        max_decisions_per_scope=args.max_decisions_per_scope,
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
    parser.add_argument("--trace-max-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--trace-backups", type=int, default=2)
    parser.add_argument("--request-journal", help="bounded IDs/hashes only; not a payload outbox")
    parser.add_argument("--max-requests", type=int, default=2048)
    parser.add_argument("--max-decisions-per-scope", type=int, default=512)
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
    feedback.add_argument("--now-ms", type=int, required=True, help="delivery/active-clock compatibility value")
    feedback.add_argument("--outcome-time-ms", type=int, help="stable observed completion time; defaults to now_ms on logical clock")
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
                _load_json_arg(args.outcome), outcome_time_ms=args.outcome_time_ms,
                request_id=args.request_id,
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
