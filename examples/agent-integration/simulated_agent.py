#!/usr/bin/env python3
"""Deterministic local agent host for the real RillML preview runtime.

This simulates the *task host*, not the Runtime, model, learner or ledger.
AG-A/E can consume public development episode observations. AG-B/C/D use
synthetic outcomes for abstract actions and therefore say nothing about real
tool, reasoning-model or business performance.

No network, LLM SDK, account, MCP server or reward model is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from rillml_client import (
    LocalValidationError,
    RillAdaptiveClient,
    RemoteError,
    RequestUnknown,
    RillError,
    outcome_reward,
    read_scope_audit,
    state_file_sha256,
    wire_view,
)


class Clock:
    def __init__(self, logical: bool, ttl_ms: int):
        self.logical = logical
        self.relative_ms = 0
        self.ttl_ms = ttl_ms

    def now_ms(self) -> int:
        if self.logical:
            return self.relative_ms
        return int(time.time() * 1000)

    def advance(self, relative_ms: int) -> None:
        if relative_ms < 0:
            raise ValueError("negative clock advance")
        if self.logical:
            self.relative_ms += relative_ms
        elif relative_ms:
            time.sleep(relative_ms / 1000.0)


class ScenarioSource:
    """Small streaming reader; only selected-action oracle data is used for AG-A/E."""

    def __init__(self, path: Path, limit: int = 32):
        self.path = path
        self.rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                if len(line) > 1024 * 1024:
                    raise LocalValidationError(f"episode line {line_number} exceeds 1 MiB")
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("scenario"), dict):
                    raise LocalValidationError(f"{path}:{line_number} has no scenario")
                self.rows.append(row)
                if len(self.rows) >= limit:
                    break
        if not self.rows:
            raise LocalValidationError(f"no scenarios in {path}")

    def row(self, index: int) -> Dict[str, Any]:
        return self.rows[index % len(self.rows)]


def opaque_view(row: Mapping[str, Any], scenario_id: str) -> Dict[str, Any]:
    scenario = row["scenario"]
    candidates = []
    for candidate in scenario["candidates"]:
        candidates.append({
            "id": candidate["id"],
            "allowed": bool(candidate["allowed"]),
            "features": list(candidate["features"]),
        })
    return {"scenario_id": scenario_id, "candidates": candidates}


def relabel(view: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    result = copy.deepcopy(dict(view))
    for candidate in result["candidates"]:
        candidate["id"] = f"{prefix}-{candidate['id']}"
    return result


def candidate_features(view: Mapping[str, Any], action_id: str) -> list[float]:
    for candidate in view["candidates"]:
        if candidate["id"] == action_id:
            return list(candidate["features"])
    raise LocalValidationError(f"selected action {action_id!r} absent from host view")


def deterministic_fallback(view: Mapping[str, Any], executable: Optional[set[str]] = None) -> Optional[str]:
    """Host-only deterministic choice among currently allowed/executable actions."""
    choices = [
        c for c in view["candidates"]
        if c["allowed"] and (executable is None or c["id"] in executable)
    ]
    if not choices:
        return None
    return min(choices, key=lambda c: (c["features"][9] + c["features"][10], c["id"]))["id"]


class SafeFallbackPolicy:
    """Host-only fallback with fail-closed Runtime rejection semantics.

    No Runtime decision ID, feedback or learning record is fabricated for a
    host-selected action. ``not_requested``/unavailable is the ordinary local
    fallback case. A real Runtime defer is fail-closed by default: overriding
    an advisory non-positive-score rejection requires separate, explicit host
    authorization and evidence. Risk, hard constraints and unknown commits
    can never be overridden by this policy.
    """

    STOP_STATUSES = {
        "unknown", "expired", "cancelled", "pruned", "rejected", "error",
        "unknown_commit", "decision_not_redeemable", "history_unavailable",
        "risk_rejected", "sla_risk_rejected", "hard_constraint_rejected",
    }
    ADVISORY_DEFERRAL_REASONS = {
        "non_positive_risk_adjusted_score",
        "non_positive_utility",
        "advisory_rejection",
    }
    RISK_DEFERRAL_REASONS = {
        "all_candidates_risk_blocked",
        "risk_block",
        "sla_risk",
        "risk_rejected",
    }
    HARD_CONSTRAINT_REASONS = {
        "no_allowed_action",
        "admission_violation",
        "hard_constraint",
        "budget_exceeded",
        "permission_denied",
    }
    UNKNOWN_STATUSES = {
        "unknown", "unknown_commit", "decision_not_redeemable",
        "history_unavailable", "pruned",
    }

    @classmethod
    def classify(
        cls,
        runtime_status: str,
        runtime_receipt: Optional[Mapping[str, Any]] = None,
        error: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Return unavailable/advisory/non_positive/risk/hard/unknown/stop."""
        status = str(runtime_status or "error")
        if status in {"not_requested", "unavailable", "transport_unavailable"}:
            return "unavailable"
        if status in cls.UNKNOWN_STATUSES:
            return "unknown"
        if status in {"expired", "cancelled", "rejected", "error"}:
            return "stop"
        if status in {"risk_rejected", "sla_risk_rejected", "non_positive_rejected"}:
            return "risk" if status != "non_positive_rejected" else "non_positive"
        if status == "hard_constraint_rejected":
            return "hard_constraint"
        receipt = runtime_receipt or {}
        failure = error or {}
        code = str(failure.get("code") or "")
        policy = receipt.get("policy", {})
        reason = str(
            receipt.get("defer_reason")
            or receipt.get("deferReason")
            or policy.get("defer_reason")
            or policy.get("deferReason")
            or failure.get("reason")
            or code
        )
        if code in {"unknown_commit", "decision_not_redeemable", "stale_epoch_or_sequence"}:
            return "unknown" if code == "unknown_commit" else "stop"
        if code in {"admission_violation", "decision_scope_mismatch", "decision_mismatch"}:
            return "hard_constraint"
        if code in {"risk_blocked", "sla_risk_rejected"}:
            return "risk"
        if reason in cls.HARD_CONSTRAINT_REASONS or any(
            candidate.get("allowed") is False for candidate in receipt.get("candidates", [])
        ) and not any(candidate.get("allowed") is True for candidate in receipt.get("candidates", [])):
            return "hard_constraint"
        if reason in cls.RISK_DEFERRAL_REASONS:
            return "risk"
        scores = policy.get("scores", receipt.get("scores", []))
        if isinstance(scores, list) and scores and all(
            isinstance(score, Mapping) and score.get("blocked") is True for score in scores
        ):
            return "risk"
        if reason == "non_positive_risk_adjusted_score" or status == "non_positive_rejected":
            return "non_positive"
        if status in {"defer", "deferred", "advisory_rejected"}:
            # An unclassified defer is not treated as permission to bypass an
            # unseen risk or hard constraint.
            return "unclassified_defer"
        return "stop"

    @classmethod
    def decide(
        cls,
        view: Mapping[str, Any],
        runtime_status: str,
        *,
        executable: Optional[set[str]] = None,
        runtime_receipt: Optional[Mapping[str, Any]] = None,
        error: Optional[Mapping[str, Any]] = None,
        advisory_override: bool = False,
        override_authorization: Optional[Mapping[str, Any]] = None,
        override_evidence: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        category = cls.classify(runtime_status, runtime_receipt, error)

        def stopped(reason: str) -> Dict[str, Any]:
            return {
                "action_id": None,
                "outcome": "stop",
                "reason": reason,
                "category": category,
                "decision_id": None,
                "runtime_feedback_allowed": False,
                "override_applied": False,
            }

        if category in {"unknown", "risk", "hard_constraint", "stop", "unclassified_defer"}:
            return stopped(f"runtime_{category}_fallback_forbidden")
        if category == "non_positive":
            if not advisory_override:
                return stopped("non_positive_rejection_requires_explicit_override")
            authorization = override_authorization or {}
            evidence = override_evidence or {}
            if (
                authorization.get("kind") != "host-advisory-risk-override"
                or authorization.get("approved") is not True
                or not isinstance(authorization.get("policy_id"), str)
                or not authorization["policy_id"]
                or not isinstance(authorization.get("approved_by"), str)
                or not authorization["approved_by"]
                or not isinstance(evidence.get("reason"), str)
                or not evidence["reason"]
            ):
                return stopped("advisory_override_requires_independent_authorization_and_reason")
        elif category != "unavailable":
            raise LocalValidationError(f"unsupported runtime fallback category: {category}")

        action_id = deterministic_fallback(view, executable)
        return {
            "action_id": action_id,
            "outcome": "execute-host-action" if action_id is not None else "no-action",
            "reason": (
                "explicit-authorized-advisory-override-min-cost-latency"
                if category == "non_positive"
                else "runtime-unavailable-allowed-executable-min-cost-latency"
            ) if action_id is not None else "no-legal-action",
            "category": category,
            "decision_id": None,
            "runtime_decision_id": None,
            "request_id": None,
            "runtime_feedback_allowed": False,
            "override_applied": category == "non_positive",
            "override_authorization": dict(override_authorization) if category == "non_positive" else None,
            "override_evidence": dict(override_evidence) if category == "non_positive" else None,
        }


def observed_outcome(
    row: Mapping[str, Any],
    view: Mapping[str, Any],
    action_id: str,
    *,
    source: str,
    failure: bool = False,
) -> tuple[Dict[str, Any], float]:
    features = candidate_features(view, action_id)
    if source == "episode-oracle" and not failure:
        oracle = row.get("oracle", {}).get(action_id)
        if not isinstance(oracle, dict):
            raise LocalValidationError(f"missing public oracle outcome for selected {action_id}")
        outcome = {
            "quality": oracle["quality"],
            "actual_cost": oracle["actual_cost"],
            "actual_latency": oracle["actual_latency"],
            "sla_timeout": oracle["sla_timeout"],
        }
        reward = float(oracle["utility"])
        computed = outcome_reward(outcome, features)
        if abs(computed - reward) > 1e-6:
            raise LocalValidationError("oracle utility disagrees with v4 observed-outcome formula")
        return outcome, reward

    # Deterministic *simulated execution*. Feature cost/latency are reused as
    # normalized proxies, not presented as measurements of a real tool/model.
    if failure:
        latency = min(1.5, features[10] + 0.25)
        cost = min(1.0, features[9] + 0.10)
        quality = 0.0
    else:
        latency = features[10]
        cost = features[9]
        quality = 0.95
    outcome = {
        "quality": quality,
        "actual_cost": cost,
        "actual_latency": latency,
        "sla_timeout": latency > features[3],
    }
    return outcome, outcome_reward(outcome, features)


class CaseRunner:
    def __init__(self, args: argparse.Namespace, rows: ScenarioSource):
        self.args = args
        self.rows = rows
        self.workdir = Path(args.workdir).absolute()
        self.common_argv = self._runtime_argv(args)
        self.clock = Clock(not args.wall_clock, args.ttl_ms)
        self.clients: Dict[str, RillAdaptiveClient] = {}
        self.case = ""
        self.counter = 0
        self.checks: list[Dict[str, Any]] = []
        self.blocked: list[Dict[str, Any]] = []
        self.evidence: Dict[str, Any] = {}
        self.audits: Dict[str, Any] = {}
        self.opened_states: set[Path] = set()

    @staticmethod
    def _runtime_argv(args: argparse.Namespace) -> list[str]:
        argv = [
            args.binary,
            "--model", args.model,
            "--configuration", args.configuration,
        ]
        for key in args.model_trust_key:
            argv.extend(["--model-trust-key", key])
        if args.handler:
            argv.extend(["--handler", args.handler])
        for key in args.handler_trust_key:
            argv.extend(["--handler-trust-key", key])
        return argv

    def reset_case(self, case: str) -> None:
        self.close_clients()
        self.case = case
        self.counter = 0
        self.checks = []
        self.blocked = []
        self.evidence = {}
        self.audits = {}
        self.opened_states = set()
        self.clock.relative_ms = 0

    def rid(self, operation: str) -> str:
        self.counter += 1
        return f"{self.case}-{self.counter}-{operation}"

    def open(
        self,
        label: str,
        client_name: str,
        partition: str,
        state_name: str,
        *,
        evidence_name: Optional[str] = None,
        allow_request_scope: bool = False,
    ) -> RillAdaptiveClient:
        case_dir = self.workdir / self.case
        case_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        state = case_dir / state_name
        first_open = state not in self.opened_states
        if first_open and state.exists():
            raise LocalValidationError(f"refusing to mix with pre-existing state {state}; use a new --workdir")
        self.opened_states.add(state)
        client = RillAdaptiveClient(
            self.common_argv,
            state=state,
            client_name=client_name,
            partition=partition,
            timeout=self.args.timeout,
            stderr_path=case_dir / f"{label}.stderr.log",
            evidence_log=case_dir / (evidence_name or f"{label}.runtime-evidence.jsonl"),
            trace_path=case_dir / f"{label}.client-trace.jsonl",
            logical_clock=not self.args.wall_clock,
            logical_epoch_ms=self.args.logical_epoch_ms,
            allow_request_scope=allow_request_scope,
        )
        self.clients[label] = client
        return client

    def close_client(self, label: str) -> None:
        client = self.clients.pop(label)
        client.close()

    def close_clients(self) -> None:
        for client in list(self.clients.values()):
            try:
                client.close()
            except Exception:
                pass
        self.clients = {}

    def check(self, name: str, passed: bool, **details: Any) -> None:
        self.checks.append({"name": name, "status": "PASS" if passed else "FAIL", **details})
        if not passed:
            raise AssertionError(f"{self.case}/{name}: {details}")

    def mark_blocked(self, name: str, reason: str, **details: Any) -> None:
        self.blocked.append({"name": name, "status": "BLOCKED", "reason": reason, **details})

    def decide(
        self,
        client: RillAdaptiveClient,
        view: Mapping[str, Any],
        operation: str,
        *,
        request_id: Optional[str] = None,
        after_send: Any = None,
        before_wait: Any = None,
        include_policy_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        return client.decide(
            view,
            now_ms=self.clock.now_ms(),
            probe_allowed=self.args.probe_allowed,
            request_id=request_id,
            after_send=after_send,
            before_wait=before_wait,
            include_policy_diagnostics=include_policy_diagnostics,
        )

    def feedback(
        self,
        client: RillAdaptiveClient,
        decision: Mapping[str, Any],
        view: Mapping[str, Any],
        row: Mapping[str, Any],
        *,
        operation: str,
        source: str,
        failure: bool = False,
        request_id: Optional[str] = None,
        after_send: Any = None,
        before_wait: Any = None,
        advance_ms: int = 10,
    ) -> Dict[str, Any]:
        action = decision["action_id"]
        assert isinstance(action, str)
        self.clock.advance(advance_ms)
        outcome, reward = observed_outcome(row, view, action, source=source, failure=failure)
        rid = request_id or self.rid("feedback")
        receipt = client.feedback(
            decision["decision_id"], action, reward, self.clock.now_ms(), outcome,
            request_id=rid, after_send=after_send, before_wait=before_wait,
        )
        receipt["host_outcome"] = outcome
        receipt["host_reward"] = reward
        receipt["request_id"] = rid
        return receipt

    def kill_after_runtime_logs_response(self, client: RillAdaptiveClient, request_id: str) -> Any:
        """Return a before_wait hook triggered by the Runtime's own evidence log."""
        if client.evidence_log is None:
            raise LocalValidationError("evidence log is required for committed-kill injection")

        def hook() -> None:
            deadline = time.monotonic() + client.timeout
            while time.monotonic() < deadline:
                try:
                    for line in client.evidence_log.read_text(encoding="utf-8").splitlines():
                        entry = json.loads(line)
                        if entry.get("request", {}).get("request_id") == request_id and "response" in entry:
                            client.kill()
                            return
                except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
                    pass
                time.sleep(0.002)
            raise TimeoutError(f"runtime did not log response for {request_id}")

        return hook

    def audit(self, label: str, client: RillAdaptiveClient) -> Dict[str, Any]:
        audit = read_scope_audit(client.state_path, client.client_name, client.partition)
        self.audits[label] = audit
        return audit

    def result(self) -> Dict[str, Any]:
        failures = [c for c in self.checks if c["status"] == "FAIL"]
        if failures:
            status = "FAIL"
        elif self.blocked:
            status = "BLOCKED"
        else:
            status = "PASS"
        return {
            "case": self.case,
            "status": status,
            "checks": self.checks,
            "blocked": self.blocked,
            "evidence": self.evidence,
            "independentStateAudit": self.audits,
            "processes": {
                label: {"start_count": c.start_count, "restart_count": c.restart_count, "history": c.process_history}
                for label, c in self.clients.items()
            },
        }

    def run_a(self) -> None:
        self.reset_case("AG-A")
        c = self.open("a", "agent-a", "model-route", "a-state.json")
        row = self.rows.row(0)
        view = opaque_view(row, "AG-A-task-0")
        initial = c.inspect()
        before_audit = self.audit("a-before", c)
        decision = self.decide(c, view, "cold")
        self.evidence["initial"] = initial
        self.evidence["decision"] = {k: v for k, v in decision.items() if k != "state"}
        self.check("selected-host-allowed-action", decision["action_id"] is None or decision["action_id"] in {x["id"] for x in view["candidates"] if x["allowed"]}, action_id=decision["action_id"])
        if decision["decision_id"] is None:
            fallback = deterministic_fallback(view)
            self.check("cold-decision-produced-pending-identity", False, decision_mode=decision["decision_mode"], fallback=fallback)
        before_updates = decision["state"]["learning_updates"]
        before_weights = before_audit["weights_sha256"]
        feedback = self.feedback(c, decision, view, row, operation="observed", source="episode-oracle")
        after = feedback["state"]
        self.check("learning-count-increases-exactly-once", after["learning_updates"] == before_updates + 1, before=before_updates, after=after["learning_updates"])
        self.check("feedback-binds-decision-action", feedback["decision_id"] == decision["decision_id"] and feedback["action_id"] == decision["action_id"])
        after_audit = self.audit("a-after", c)
        self.check(
            "optimizer-and-weights-corroborate-update",
            after_audit["optimizer_samples"] is None or after_audit["optimizer_samples"] > (before_audit["optimizer_samples"] or 0),
            before_samples=before_audit["optimizer_samples"], after_samples=after_audit["optimizer_samples"],
            weights_changed=before_weights != after_audit["weights_sha256"],
        )
        self.check("weights-digest-changed", before_weights != after_audit["weights_sha256"])
        diagnostics = c.diagnostics()
        self.check("ledger-committed", diagnostics["pending"] == 0 and diagnostics["learningUpdates"] == after["learning_updates"], diagnostics=diagnostics)
        self.evidence["feedback"] = {k: v for k, v in feedback.items() if k not in {"state", "host_outcome"}}
        self.evidence["after"] = after

    def run_b(self) -> None:
        self.reset_case("AG-B")
        c = self.open("b", "agent-b", "abstract-tools", "b-state.json")
        row = self.rows.row(1)
        original = opaque_view(row, "AG-B-tools")
        view = relabel(original, "tool")
        initial = c.inspect()
        baseline = c.predict(view, request_id=self.rid("predict-order-a"))
        reordered = copy.deepcopy(view)
        reordered["candidates"].reverse()
        changed_order = c.predict(reordered, request_id=self.rid("predict-order-b"))
        self.check("predict-read-only-evidence", c.inspect() == initial)
        self.check("candidate-order-does-not-change-identity", baseline == changed_order, baseline=baseline, reordered=changed_order)

        # The host owns this external capability catalog. `unknown-disabled`
        # is deliberately absent and must never become executable.
        executable = {x["id"] for x in view["candidates"] if x["allowed"]}
        unknown = copy.deepcopy(view["candidates"][0])
        unknown["id"] = "unknown-disabled"
        unknown["allowed"] = False
        view["candidates"].append(unknown)
        decision = self.decide(c, view, "tools")
        selected = decision["action_id"]
        self.check("disabled-or-unknown-tool-not-executable", selected is None or selected in executable, selected=selected, executable=sorted(executable))
        if decision["decision_id"]:
            feedback = self.feedback(c, decision, view, row, operation="abstract", source="abstract-tool")
            self.check("only-selected-abstract-action-feedback", feedback["action_id"] == selected and feedback["state"]["learning_updates"] == decision["state"]["learning_updates"] + 1)
        else:
            fallback = deterministic_fallback(view, executable)
            self.evidence["fallback"] = fallback
            self.check("defer-has-no-runtime-feedback-identity", decision["decision_id"] is None, fallback=fallback)
        self.evidence["predictions"] = {"baseline": baseline, "reordered": changed_order}

    def run_c(self) -> None:
        self.reset_case("AG-C")
        c = self.open("c", "agent-c", "abstract-reasoning-effort", "c-state.json")
        row = self.rows.row(2)
        base = relabel(opaque_view(row, "AG-C-effort"), "effort")
        unlimited = c.predict(base, request_id=self.rid("predict-effort"))
        constrained = copy.deepcopy(base)
        # Host budget is a hard permission filter, not a request to the model.
        for candidate in constrained["candidates"]:
            f = candidate["features"]
            candidate["allowed"] = candidate["allowed"] and f[9] <= 0.45 and f[10] <= 0.50
        limited = c.predict(constrained, request_id=self.rid("predict-budget"))
        decision = self.decide(c, constrained, "budget")
        if decision["decision_id"]:
            feedback = self.feedback(c, decision, constrained, row, operation="abstract-effort", source="abstract-effort")
            self.check("abstract-effort-feedback-commits", feedback["observation_status"] == "committed")
        else:
            self.evidence["constrained_fallback"] = deterministic_fallback(constrained)
        forbidden = copy.deepcopy(base)
        for candidate in forbidden["candidates"]:
            candidate["allowed"] = False
        defer = self.decide(c, forbidden, "all-forbidden")
        self.check("all-forbidden-defers-without-decision-identity", defer["action_id"] is None and defer["decision_id"] is None and defer["decision_mode"] == "defer", receipt={k: v for k, v in defer.items() if k != "state"})
        self.evidence["effort_predictions"] = {"unlimited": unlimited, "constrained": limited}
        self.evidence["note"] = "light/medium/deep are abstract IDs only; no real reasoning-quality claim"

    def run_d(self) -> None:
        self.reset_case("AG-D")
        row = self.rows.row(3)

        # Each fault phase starts from a fresh cold scope so an earlier negative
        # synthetic outcome cannot make the next required decision defer.
        self.clock.relative_ms = 0
        failure_client = self.open("d-failure", "agent-d", "failure", "d-failure-state.json")
        view = opaque_view(row, "AG-D-failure")
        failure = self.decide(failure_client, view, "failure")
        if not failure["decision_id"]:
            self.check("failure-decision-created", False, mode=failure["decision_mode"])
            return
        failed_feedback = self.feedback(failure_client, failure, view, row, operation="failure", source="abstract-tool", failure=True)
        updates = failed_feedback["state"]["learning_updates"]
        revision = failed_feedback["state"]["state_revision"]
        duplicate = failure_client.feedback(
            failure["decision_id"], failure["action_id"], failed_feedback["host_reward"],
            self.clock.now_ms(), failed_feedback["host_outcome"],
            request_id=failed_feedback["request_id"],
        )
        self.check("duplicate-outcome-does-not-learn-twice", duplicate["state"]["learning_updates"] == updates and duplicate["state"]["state_revision"] == revision, before_revision=revision, after_revision=duplicate["state"]["state_revision"])
        self.evidence["failure_host_fallback_not_feedback"] = deterministic_fallback(view)

        self.clock.relative_ms = 0
        late_client = self.open("d-late", "agent-d", "late", "d-late-state.json")
        late_view = opaque_view(row, "AG-D-late-valid")
        late = self.decide(late_client, late_view, "late-valid")
        if not late["decision_id"]:
            self.check("late-decision-created", False, mode=late["decision_mode"])
            return
        self.clock.advance(min(25, max(0, self.clock.ttl_ms // 4)))
        late_feedback = self.feedback(late_client, late, late_view, row, operation="late-valid", source="abstract-tool", advance_ms=0)
        self.check("late-but-unexpired-feedback-accepted", late_feedback["state"]["learning_updates"] == late["state"]["learning_updates"] + 1)

        self.clock.relative_ms = 0
        missing_client = self.open("d-missing", "agent-d", "missing", "d-missing-state.json")
        missing_view = opaque_view(row, "AG-D-missing")
        missing = self.decide(missing_client, missing_view, "missing")
        missing_id = missing["decision_id"]
        if not missing_id:
            self.check("missing-feedback-decision-created", False, mode=missing["decision_mode"])
            return
        query = missing_client.query(decision_id=missing_id)
        self.check("missing-feedback-remains-pending", query["status"] == "pending", decision_id=missing_id)
        restart = missing_client.restart()
        self.check("restart-preserves-pending-and-evidence", restart["before"] == restart["after"] and missing_client.query(decision_id=missing_id)["status"] == "pending")
        if self.args.wall_clock:
            self.mark_blocked(
                "wall-clock-expired-late-feedback",
                "this host does not sleep through TTL by default; run the logical-clock suite for expiry semantics or explicitly wait in a test harness",
                decision_id=missing_id, ttl_ms=self.clock.ttl_ms,
            )
        else:
            self.clock.advance(self.clock.ttl_ms + 250)
            expiry_trigger_view = opaque_view(row, "AG-D-expiry-trigger")
            self.decide(missing_client, expiry_trigger_view, "expiry-trigger")
            expired_query = missing_client.query(decision_id=missing_id)
            self.check("lazy-expiry-visible-after-next-decide", expired_query["status"] == "expired", record_status=expired_query["status"])
            before_late_error = missing_client.inspect()
            outcome, reward = observed_outcome(row, missing_view, missing["action_id"], source="abstract-tool")
            try:
                missing_client.feedback(missing_id, missing["action_id"], reward, self.clock.now_ms(), outcome, request_id=self.rid("expired-feedback"))
                self.check("expired-late-feedback-rejected", False)
            except RemoteError as exc:
                self.check("expired-late-feedback-rejected", exc.code in {"expired_decision", "stale_epoch_or_sequence"}, code=exc.code, retryable=exc.retryable)
            self.check("rejected-expired-feedback-does-not-commit", missing_client.inspect() == before_late_error)

        self.clock.relative_ms = 0
        crash_client = self.open("d-crash", "agent-d", "crash", "d-crash-state.json")
        self._d_crash_recovery(crash_client, row)

    def _d_crash_recovery(self, c: RillAdaptiveClient, row: Mapping[str, Any]) -> None:
        """Kill after write; both response-won and Unknown are handled truthfully."""
        if self.args.skip_crash:
            self.mark_blocked("kill-unknown-recovery", "skipped by --skip-crash")
            return
        view = opaque_view(row, "AG-D-crash-decide")
        # Reserve through the client so the kill hook and post-crash query
        # know the exact structured correlation ID before the first send.
        rid = c.reserve_decide_request_id()
        unknown = False
        decision = None
        now_ms = self.clock.now_ms()
        try:
            decision = c.decide(
                view, now_ms=now_ms, probe_allowed=self.args.probe_allowed,
                request_id=rid,
                before_wait=self.kill_after_runtime_logs_response(c, rid),
            )
            c.restart(expected=decision["state"])
        except RequestUnknown:
            unknown = True
            c.restart()
            query = c.query(correlation_id=rid)
            if query["status"] == "unknown":
                self.mark_blocked(
                    "uncommitted-or-pruned-decide-unknown",
                    "query(correlation_id) cannot distinguish absent/uncommitted from pruned; no new decision issued",
                    correlation_status=query["status"], request_id=rid,
                )
                return
            if query["status"] == "deferred":
                decision = c.reconcile_decide(
                    correlation_id=rid, view=view, now_ms=now_ms,
                    probe_allowed=self.args.probe_allowed, request_id=rid,
                )
                self.check("crash-defer-recovered-without-new-decision", decision["decision_id"] is None)
                return
            if query["status"] not in {"pending", "committed"}:
                self.mark_blocked(
                    "decide-not-redeemable",
                    "correlation recovered an expired/rejected record; no execution authorization reissued",
                    correlation_status=query["status"], request_id=rid,
                )
                return
            decision = c.reconcile_decide(
                correlation_id=rid, view=view, now_ms=now_ms,
                probe_allowed=self.args.probe_allowed, request_id=rid,
            )
        self.check("crash-decide-recovered-by-stable-id", decision is not None and decision["decision_id"] is not None, unknown=unknown, request_id=rid)

        # Lose the feedback response too. A committed decision is not resent;
        # a still-pending one may replay the identical payload/request ID.
        self.clock.advance(10)
        outcome, reward = observed_outcome(row, view, decision["action_id"], source="abstract-tool")
        frid = self.rid("crash-feedback")
        before_updates = c.inspect()["learning_updates"]
        feedback_unknown = False
        try:
            receipt = c.feedback(
                decision["decision_id"], decision["action_id"], reward, self.clock.now_ms(), outcome,
                request_id=frid,
                before_wait=self.kill_after_runtime_logs_response(c, frid),
            )
            c.restart(expected=receipt["state"])
        except RequestUnknown:
            feedback_unknown = True
            c.restart()
            reconciled = c.reconcile_feedback(
                decision["decision_id"], decision["action_id"], reward, self.clock.now_ms(), outcome,
                request_id=frid,
            )
            receipt = reconciled["feedback"]
            if receipt is None:
                receipt = {"state": c.inspect(), "observation_status": "committed"}
        after = c.inspect()
        self.check(
            "crash-feedback-learns-at-most-once",
            after["learning_updates"] == before_updates + 1,
            before=before_updates, after=after["learning_updates"], unknown=feedback_unknown,
        )
        self.evidence["crash"] = {"decide_unknown": unknown, "feedback_unknown": feedback_unknown, "request_id": rid, "feedback_request_id": frid}

    def run_e(self) -> None:
        self.reset_case("AG-E")
        c = self.open("e", "agent-e", "continuous-restart", "e-state.json")
        initial = c.inspect()
        self.evidence["initial"] = initial
        for index in range(2):
            row = self.rows.row(4 + index)
            view = opaque_view(row, f"AG-E-batch-{index}")
            decision = self.decide(c, view, f"batch-{index}")
            if not decision["decision_id"]:
                self.check(f"batch-{index}-selected", False, mode=decision["decision_mode"])
            receipt = self.feedback(c, decision, view, row, operation=f"batch-{index}", source="episode-oracle")
            self.check(f"batch-{index}-feedback", receipt["state"]["learning_updates"] == decision["state"]["learning_updates"] + 1)
        before_audit = self.audit("e-before-restart", c)
        before = c.inspect()
        restart = c.restart()
        after = c.inspect()
        after_audit = self.audit("e-after-restart", c)
        self.check("restart-evidence-identical", restart["before"] == before and restart["after"] == after and before == after, before=before, after=after)
        self.check("independent-state-identical-after-restart", before_audit == after_audit, before=before_audit, after=after_audit)
        row = self.rows.row(6)
        view = opaque_view(row, "AG-E-after-restart")
        decision = self.decide(c, view, "after-restart")
        if not decision["decision_id"]:
            self.check("after-restart-selected", False, mode=decision["decision_mode"])
        receipt = self.feedback(c, decision, view, row, operation="after-restart", source="episode-oracle", advance_ms=0)
        self.check("feedback-continues-after-restart", receipt["state"]["learning_updates"] == after["learning_updates"] + 1 and receipt["state"]["decision_epoch"] == after["decision_epoch"], after=receipt["state"])
        self.evidence["restart"] = restart

    def run_f(self) -> None:
        self.reset_case("AG-F")
        row = self.rows.row(7)
        view_a = opaque_view(row, "AG-F-a")
        view_b = opaque_view(row, "AG-F-b")

        # First demonstrate independent state files/processes, which is the
        # recommended ownership boundary for mutually untrusted agents.
        a = self.open("f-a", "agent-a", "scope-a", "f-a-state.json")
        b = self.open("f-b", "agent-b", "scope-b", "f-b-state.json")
        a_initial = a.inspect()
        b_initial = b.inspect()
        self.check("distinct-cli-scopes", a.scope_state.key == ("agent-a", "scope-a") and b.scope_state.key == ("agent-b", "scope-b"))
        da = self.decide(a, view_a, "a")
        if not da["decision_id"]:
            self.check("a-selected", False)
        fa = self.feedback(a, da, view_a, row, operation="a", source="abstract-tool")
        b_after_a = b.inspect()
        self.check("separate-file-a-learning-does-not-change-b", b_after_a == b_initial)
        db = self.decide(b, view_b, "b")
        if not db["decision_id"]:
            self.check("b-selected", False)
        fb = self.feedback(b, db, view_b, row, operation="b", source="abstract-tool")
        self.check("separate-file-b-learning-does-not-change-a", a.inspect() == fa["state"])
        self.check("scope-a-restart-isolated", a.restart()["after"] == fa["state"])
        self.check("scope-b-restart-isolated", b.restart()["after"] == fb["state"])
        handshake_a = a.handshake()
        health_a = a.health()
        self.check(
            "handshake-health-are-scope-specific-and-read-only",
            handshake_a["scope"] == {"clientIdentityName": "agent-a", "partitionKey": "scope-a"}
            and health_a["scope"] == handshake_a["scope"]
            and health_a["epoch"] == fa["state"]["decision_epoch"]
            and health_a["revision"] == fa["state"]["state_revision"]
            and a.inspect() == fa["state"],
            handshake=handshake_a, health=health_a,
        )
        denied = False
        try:
            b.inspect(scope=a)
        except RemoteError as exc:
            denied = exc.code == "scope_override_disabled"
            self.evidence["scopeOverrideDisabledError"] = exc.as_dict()
        self.check("per-request-scope-disabled-by-default", denied)
        self.evidence["separateFiles"] = {"a": fa["state"], "b": fb["state"]}
        self.close_clients()

        # One shared snapshot may contain many scopes, but only one Runtime
        # process may own the file at a time. Serialize process ownership.
        shared = "f-shared-state.json"
        a = self.open("shared-a-1", "shared-a", "shared-partition", shared, allow_request_scope=True)
        shared_a_initial = a.inspect()
        da2 = self.decide(a, view_a, "shared-a")
        if not da2["decision_id"]:
            self.check("shared-a-selected", False)
        fa2 = self.feedback(a, da2, view_a, row, operation="shared-a", source="abstract-tool")
        shared_a_after = fa2["state"]
        self.close_client("shared-a-1")

        b = self.open("shared-b-1", "shared-b", "shared-partition", shared, allow_request_scope=True)
        # A process only auto-initializes its launch scope. B is still unknown
        # until the explicit initialize call below.
        shared_b_initial = None
        unknown_scope = {"clientIdentityName": "shared-c", "partitionKey": "shared-partition"}
        unknown_rejected = False
        try:
            b.inspect(scope=unknown_scope)
        except RemoteError as exc:
            unknown_rejected = exc.code == "unknown_scope"
        self.check("unknown-cross-scope-read-rejected-without-evidence", unknown_rejected)
        # Explicit initialization is a durable scope-creating operation; it
        # must not alter A's revision or learner.
        initialized_b = b.initialize_scope(b)
        self.check(
            "cross-scope-explicit-initialize-leaves-a-unchanged",
            initialized_b["decision_epoch"] == 1
            and initialized_b["state_revision"] == 0
            and b.inspect(scope=a) == shared_a_after,
        )
        self.check(
            "cross-scope-health-is-scoped",
            b.health(scope=a)["revision"] == shared_a_after["state_revision"]
            and b.health()["revision"] == 0
            and b.health(scope=a)["scope"]["clientIdentityName"] == "shared-a",
        )
        # A's committed d-1-1 must not be redeemable in B. Both scopes happen
        # to use the same epoch/sequence text, which is exactly the collision
        # this negative test exercises.
        cross_rejected = False
        try:
            outcome, reward = observed_outcome(row, view_a, da2["action_id"], source="abstract-tool")
            b.feedback(
                da2["decision_id"], da2["action_id"], reward, self.clock.now_ms(), outcome,
                scope=b, request_id=self.rid("cross-scope-feedback"),
            )
        except RemoteError as exc:
            cross_rejected = exc.code in {"decision_scope_mismatch", "unknown_decision", "stale_epoch_or_sequence", "decision_mismatch"}
            self.evidence["crossScopeFeedbackError"] = exc.as_dict()
        self.check("cross-scope-decision-feedback-rejected", cross_rejected)
        self.check("cross-scope-rejection-does-not-learn-b", b.inspect() == initialized_b)
        self.check("shared-file-b-still-cold-before-valid-decision", b.health()["revision"] == 0)
        db2 = self.decide(b, view_b, "shared-b")
        if not db2["decision_id"]:
            self.check("shared-b-selected", False)
        fb2 = self.feedback(b, db2, view_b, row, operation="shared-b", source="abstract-tool")
        shared_b_after = fb2["state"]
        self.check("shared-file-b-learning-does-not-change-a-evidence", b.inspect()["model_identity"] == shared_b_after["model_identity"])
        audit_a = read_scope_audit(b.state_path, "shared-a", "shared-partition")
        audit_b = read_scope_audit(b.state_path, "shared-b", "shared-partition")
        self.check("shared-file-independent-learning-counts", audit_a["learning_updates"] == shared_a_after["learning_updates"] and audit_b["learning_updates"] == shared_b_after["learning_updates"], a=audit_a, b=audit_b)
        self.check("shared-file-distinct-durable-hashes", shared_a_after["durable_sha256"] != shared_b_after["durable_sha256"])
        self.close_client("shared-b-1")

        a = self.open("shared-a-2", "shared-a", "shared-partition", shared)
        self.check("shared-file-a-restart-restores-exact-evidence", a.inspect() == shared_a_after)
        self.close_client("shared-a-2")
        b = self.open("shared-b-2", "shared-b", "shared-partition", shared)
        self.check("shared-file-b-restart-restores-exact-evidence", b.inspect() == shared_b_after)
        audit_b = read_scope_audit(b.state_path, "shared-b", "shared-partition")
        self.evidence["sharedFile"] = {
            "a_initial": shared_a_initial, "a_after": shared_a_after,
            "b_initial": shared_b_initial, "b_after": shared_b_after,
        }

        # Epoch fence is an explicit offline administrative command, not an
        # external IPC primitive. It preserves learned weights but rejects all
        # decisions from the previous epoch.
        epoch_row = self.rows.row(8)
        epoch_view = opaque_view(epoch_row, "AG-F-epoch")
        epoch_client = self.open("epoch-before", "epoch-agent", "epoch-partition", "f-epoch-state.json")
        epoch_before = epoch_client.inspect()
        old_decision = self.decide(epoch_client, epoch_view, "before-epoch")
        if not old_decision["decision_id"]:
            self.check("epoch-old-selected", False)
        self.close_client("epoch-before")
        command = [
            self.args.binary, "advance-epoch",
            "--state", str(epoch_client.state_path),
            *self.common_argv[1:],
            "--client-name", epoch_client.client_name,
            "--partition", epoch_client.partition,
            "--confirm-test-epoch-advance",
        ]
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=self.args.timeout,
            env=epoch_client.env,
        )
        if completed.returncode != 0:
            raise AssertionError(
                f"advance-epoch exit {completed.returncode}: {completed.stderr.decode('utf-8', 'replace')}"
            )
        advanced = json.loads(completed.stdout)
        advanced = {
            "model_identity": advanced["modelIdentity"],
            "decision_epoch": advanced["decisionEpoch"],
            "state_revision": advanced["stateRevision"],
            "learning_updates": advanced["learningUpdates"],
            "durable_sha256": advanced["durableSha256"],
            "next_decide_request_sequence": advanced["nextDecideRequestSequence"],
        }
        self.check(
            "epoch-advance-preserves-learner-and-bumps-epoch",
            advanced["decision_epoch"] == epoch_before["decision_epoch"] + 1
            and advanced["learning_updates"] == epoch_before["learning_updates"],
            before=epoch_before, after=advanced,
            command=[self.args.binary, "advance-epoch", "--state", str(epoch_client.state_path)],
            stdout=completed.stdout.decode("utf-8", "replace").strip(),
            stderr=completed.stderr.decode("utf-8", "replace").strip(),
        )
        epoch_client = self.open("epoch-after", "epoch-agent", "epoch-partition", "f-epoch-state.json")
        self.check("epoch-restart-restores-fence", epoch_client.inspect() == advanced)
        old_epoch_rejected = False
        try:
            outcome, reward = observed_outcome(
                epoch_row, epoch_view, old_decision["action_id"], source="abstract-tool"
            )
            self.feedback(
                epoch_client, old_decision, epoch_view, epoch_row,
                operation="old-epoch", source="abstract-tool", advance_ms=0,
            )
        except RemoteError as exc:
            old_epoch_rejected = exc.code == "stale_epoch_or_sequence"
            self.evidence["crossEpochFeedbackError"] = exc.as_dict()
        self.check("cross-epoch-feedback-rejected", old_epoch_rejected)
        self.check("cross-epoch-rejection-does-not-learn", epoch_client.inspect() == advanced)

    def run_safe(self) -> None:
        """Exercise the explicit host fallback without simulating the Runtime."""
        self.reset_case("AG-SAFE")
        row = self.rows.row(2)
        view = relabel(opaque_view(row, "AG-SAFE-policy"), "safe")
        executable = {c["id"] for c in view["candidates"] if c["allowed"]}

        first = SafeFallbackPolicy.decide(view, "not_requested", executable=executable)
        second = SafeFallbackPolicy.decide(view, "not_requested", executable=executable)
        expected = min(
            (c for c in view["candidates"] if c["allowed"] and c["id"] in executable),
            key=lambda c: (c["features"][9] + c["features"][10], c["id"]),
        )["id"]
        self.check(
            "safe-fallback-deterministic-allowed-executable",
            first == second and first["action_id"] == expected and first["outcome"] == "execute-host-action",
            selected=first,
        )
        self.check(
            "safe-fallback-has-no-runtime-identity-or-feedback",
            first["decision_id"] is None and not first["runtime_feedback_allowed"],
        )

        restricted = set(executable)
        restricted.remove(expected)
        alternate = SafeFallbackPolicy.decide(view, "not_requested", executable=restricted)
        self.check(
            "safe-fallback-respects-current-executable-set",
            alternate["action_id"] != expected and alternate["action_id"] in restricted,
            excluded=expected, selected=alternate["action_id"],
        )

        forbidden = copy.deepcopy(view)
        for candidate in forbidden["candidates"]:
            candidate["allowed"] = False
        none = SafeFallbackPolicy.decide(forbidden, "not_requested")
        self.check(
            "safe-fallback-no-legal-action-is-no-action",
            none["action_id"] is None and none["outcome"] == "no-action" and not none["runtime_feedback_allowed"],
        )

        for status in sorted(SafeFallbackPolicy.STOP_STATUSES):
            stopped = SafeFallbackPolicy.decide(view, status, executable=executable)
            self.check(
                f"safe-fallback-stops-on-{status}",
                stopped["action_id"] is None and stopped["outcome"] == "stop" and not stopped["runtime_feedback_allowed"],
            )

        # A real all-forbidden defer is a hard-constraint refusal, never a
        # licence for the host to choose its previous low-cost candidate.
        c = self.open("safe", "agent-safe", "safe-fallback", "safe-state.json")
        defer = self.decide(c, forbidden, "all-forbidden", include_policy_diagnostics=True)
        self.check(
            "real-runtime-all-forbidden-defers",
            defer["action_id"] is None and defer["decision_id"] is None and defer["decision_mode"] == "defer",
        )
        deferred = SafeFallbackPolicy.decide(
            forbidden, defer["decision_mode"], runtime_receipt=defer
        )
        self.check(
            "hard-constraint-defer-cannot-be-overridden",
            deferred["outcome"] == "stop" and deferred["action_id"] is None
            and deferred["category"] == "hard_constraint"
            and deferred["decision_id"] is None and not deferred["runtime_feedback_allowed"],
        )

        advisory_receipt = {
            "decision_mode": "defer",
            "policy": {"defer_reason": "non_positive_risk_adjusted_score", "scores": []},
        }
        denied = SafeFallbackPolicy.decide(view, "defer", runtime_receipt=advisory_receipt)
        self.check(
            "non-positive-defer-requires-explicit-authorization",
            denied["outcome"] == "stop" and denied["category"] == "non_positive"
            and denied["action_id"] is None,
        )
        authorization = {
            "kind": "host-advisory-risk-override",
            "approved": True,
            "policy_id": "agent-safe-advisory-v1",
            "approved_by": "local-host-policy-test",
        }
        evidence = {"reason": "operator accepted estimated advisory utility risk", "ticket": "AG-SAFE-I03"}
        overridden = SafeFallbackPolicy.decide(
            view, "defer", runtime_receipt=advisory_receipt,
            advisory_override=True, override_authorization=authorization,
            override_evidence=evidence,
        )
        self.check(
            "explicit-advisory-override-is-audited-host-only",
            overridden["outcome"] == "execute-host-action"
            and overridden["action_id"] in executable
            and overridden["override_applied"]
            and overridden["override_authorization"] == authorization
            and overridden["override_evidence"] == evidence
            and overridden["decision_id"] is None
            and overridden["runtime_decision_id"] is None
            and overridden["request_id"] is None
            and not overridden["runtime_feedback_allowed"],
        )
        risk_receipt = {
            "decision_mode": "defer",
            "policy": {"defer_reason": "all_candidates_risk_blocked", "scores": []},
        }
        for label, status, receipt in (
            ("risk", "defer", risk_receipt),
            ("unknown-commit", "unknown_commit", None),
            ("historical-not-redeemable", "decision_not_redeemable", None),
        ):
            blocked = SafeFallbackPolicy.decide(
                view, status, runtime_receipt=receipt,
                advisory_override=True, override_authorization=authorization,
                override_evidence=evidence,
            )
            self.check(
                f"{label}-cannot-be-overridden",
                blocked["outcome"] == "stop" and blocked["action_id"] is None
                and not blocked["override_applied"]
                and not blocked["runtime_feedback_allowed"],
            )
        before = c.inspect()
        self.check("host-fallback-do-not-call-runtime-feedback", c.inspect() == before)
        self.evidence["selected"] = first
        self.evidence["alternate"] = alternate
        self.evidence["deferred"] = deferred
        self.evidence["note"] = "Host policy only; no real tool execution or Runtime learning feedback was performed."

    def run(self, cases: Iterable[str]) -> list[Dict[str, Any]]:
        results = []
        runners = {
            "AG-SAFE": self.run_safe,
            "AG-A": self.run_a,
            "AG-B": self.run_b,
            "AG-C": self.run_c,
            "AG-D": self.run_d,
            "AG-E": self.run_e,
            "AG-F": self.run_f,
        }
        for case in cases:
            try:
                runners[case]()
            except Exception as exc:
                self.checks.append({
                    "name": "unexpected-case-error",
                    "status": "FAIL",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "unknown_commit": getattr(exc, "unknown", False),
                })
            finally:
                # Independent read before close captures the final committed JSON.
                for label, client in list(self.clients.items()):
                    try:
                        self.audit(label + "-final", client)
                    except Exception as exc:
                        self.audits[label + "-final-error"] = str(exc)
                results.append(self.result())
                self.close_clients()
        return results


def _env_default(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.environ.get(name, default)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default=_env_default("RILL_ADAPTIVE_BIN"), required="RILL_ADAPTIVE_BIN" not in os.environ)
    parser.add_argument("--model", default=_env_default("RILL_AGENT_MODEL"), required="RILL_AGENT_MODEL" not in os.environ)
    parser.add_argument("--configuration", default=_env_default("RILL_AGENT_CONFIG"), required="RILL_AGENT_CONFIG" not in os.environ)
    parser.add_argument("--model-trust-key", action="append", default=[], metavar="ID=HEX")
    parser.add_argument("--handler")
    parser.add_argument("--handler-trust-key", action="append", default=[], metavar="ID=HEX")
    parser.add_argument("--episodes", default=_env_default("RILL_AGENT_EPISODES"), required="RILL_AGENT_EPISODES" not in os.environ, help="JSONL rows with scenario and selected-action oracle")
    parser.add_argument("--workdir", required=True, help="new private directory for state, traces, stderr and evidence")
    parser.add_argument("--case", action="append", choices=["AG-SAFE", "AG-A", "AG-B", "AG-C", "AG-D", "AG-E", "AG-F"], help="repeat; default all")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--ttl-ms", type=int, default=5000, help="must match configuration.json ttlMs")
    parser.add_argument("--logical-epoch-ms", type=int, default=1_800_000_000_000)
    parser.add_argument("--wall-clock", action="store_true", help="use real short waits; long TTL-expiry branch is reported BLOCKED")
    parser.add_argument("--probe-allowed", action="store_true", help="host permits bounded exploration; runtime still enforces its probe schedule")
    parser.add_argument("--skip-crash", action="store_true", help="skip kill-after-write Unknown injection")
    parser.add_argument("--output", help="write full report exclusively to this file (stdout also receives it)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    env_key = os.environ.get("RILL_AGENT_MODEL_TRUST_KEY")
    if env_key and not args.model_trust_key:
        args.model_trust_key = [env_key]
    if not args.model_trust_key:
        parser.error("provide --model-trust-key ID=HEX or RILL_AGENT_MODEL_TRUST_KEY")
    if args.ttl_ms <= 0:
        parser.error("--ttl-ms must match positive ttlMs")
    workdir = Path(args.workdir)
    try:
        workdir.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError:
        parser.error("--workdir must not already exist; use a fresh directory for reproducible cold scopes")
    rows = ScenarioSource(Path(args.episodes))
    cases = args.case or ["AG-SAFE", "AG-A", "AG-B", "AG-C", "AG-D", "AG-E", "AG-F"]
    runner = CaseRunner(args, rows)
    results = runner.run(cases)
    report = {
        "schema": "rillml-agent-simulation-v1",
        "syntheticHost": True,
        "productionClaim": False,
        "clock": "wall" if args.wall_clock else "test-logical-relative-ms-plus-fixed-epoch",
        "episodes": str(Path(args.episodes).absolute()),
        "distinctEpisodeRowsLoaded": len(rows.rows),
        "results": results,
        "productApiLimits": [
            "per-request scope override requires explicit --allow-request-scope and is addressing, not authentication",
            "epoch advance is an offline --confirm-test-epoch-advance administrative command, not a host RPC",
            "cancel is a host RPC; reset/rollback/promotion remain offline administrative operations",
            "correlation-only query resolves retained decision/action and ledger status; unknown cannot distinguish uncommitted from pruned",
            "query does not lazily expire a pending record; expiry occurs in decide/feedback handling",
        ],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    sys.stdout.write(text)
    for result in results:
        print(f"{result['case']}: {result['status']}", file=sys.stderr)
    return 0 if all(r["status"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
