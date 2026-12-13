#!/usr/bin/env python3
"""Tests for the agent integration client and optional real Runtime smoke.

Run unit-only:
    python3 -m unittest -v test_agent_integration.py

Run the real cold-process smoke by supplying:
    RILL_ADAPTIVE_BIN=/absolute/path/to/rill-adaptive
    RILL_AGENT_MODEL=/path/to/model.previewpack
    RILL_AGENT_CONFIG=/path/to/configuration.json
    RILL_AGENT_MODEL_TRUST_KEY=dev-preview-test=<64-hex-public-key>
    RILL_AGENT_EPISODES=/path/to/public-or-development-episodes.jsonl

The real test creates a new temporary state directory and never deletes or
resets an existing supplied state path. It does not run the full AG matrix.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from rillml_client import (
    DecisionNotRedeemable,
    LocalValidationError,
    ProtocolError,
    RequestNotSent,
    RequestUnknown,
    RillAdaptiveClient,
    RemoteError,
    canonical_json,
    decision_scope_namespace,
    normalize_evidence,
    outcome_reward,
    read_scope_audit,
    request_payload_hash,
    validate_decision_id,
    wire_outcome,
    wire_scope,
    wire_view,
)


ROOT = Path(__file__).resolve().parent


def make_client(**kwargs):
    client = object.__new__(RillAdaptiveClient)
    client.client_name = "agent-a"
    client.partition = "p"
    client.timeout = 0.01
    client.stop_timeout = 0.01
    client.state_path = Path("/nonexistent/state")
    client.trace_path = None
    client.trace_max_bytes = 65536
    client.trace_backups = 1
    client.request_journal_path = None
    client.max_requests = kwargs.pop("max_requests", 64)
    client.max_decisions_per_scope = kwargs.pop("max_decisions_per_scope", 16)
    client.logical_clock = True
    client.logical_epoch_ms = None
    client._call_lock = threading.RLock()
    client._recovery_required = False
    client._unresolved = None
    client._reconciled = set()
    client._requests = __import__("collections").OrderedDict()
    client._scopes = {}
    client._last_evidence = None
    client.process_history = []
    client.scope_state = __import__("rillml_client").ScopeState("agent-a", "p")
    client._scopes[client.scope_state.key] = client.scope_state
    client.process = mock.Mock()
    client.process.poll.return_value = None
    client.process.stdin = mock.Mock()
    client._frames = mock.Mock()
    client._trace = lambda event: None
    for key, value in kwargs.items():
        setattr(client, key, value)
    return client


def make_request(client, rid, method, fields, *, scope=None):
    from rillml_client import RequestRecord
    wire = wire_scope(scope or client.scope)
    record = RequestRecord(
        request_id=rid,
        method=method,
        scope=wire,
        payload_hash=request_payload_hash(method, wire, fields),
        now_ms=fields.get("now_ms"),
        outcome_time_ms=fields.get("outcome_time_ms"),
    )
    client._requests[client._request_key(wire, rid)] = record
    return record


def decision_id(epoch=1, sequence=1, scope=None):
    wire = scope or {"clientIdentityName": "agent-a", "partitionKey": "p"}
    return f"d-{epoch}-{sequence}-{decision_scope_namespace(wire)}"


def evidence(**overrides):
    value = {
        "modelIdentity": "test-model:1",
        "decisionEpoch": 1,
        "stateRevision": 0,
        "learningUpdates": 1725,
        "durableSha256": "0" * 64,
        "nextDecideRequestSequence": 1,
    }
    value.update(overrides)
    return value


class WireTests(unittest.TestCase):
    def test_evidence_normalization_is_exact(self):
        raw = evidence()
        normalized = normalize_evidence(raw)
        self.assertEqual(normalized["decision_epoch"], 1)
        self.assertEqual(normalized["durable_sha256"], "0" * 64)
        with self.assertRaises(ProtocolError):
            normalize_evidence({**raw, "extra": True})
        with self.assertRaises(ProtocolError):
            normalize_evidence(evidence(durableSha256="ABC"))

    def test_view_drops_oracle_and_maps_camel_case(self):
        row = {
            "scenario_id": "opaque-1",
            "oracle": {"secret": "must-not-leak"},
            "candidates": [{"id": "a", "allowed": True, "features": [0.0] * 24, "oracle": "x"}],
        }
        wire = wire_view(row)
        self.assertEqual(set(wire), {"scenarioId", "candidates"})
        self.assertEqual(set(wire["candidates"][0]), {"id", "allowed", "features"})

    def test_outcome_mapping_and_reward(self):
        features = [0.0] * 24
        features[1], features[5], features[6], features[11] = 0.8, 0.2, 0.3, 0.9
        outcome = {"quality": 0.8, "actual_cost": 0.1, "actual_latency": 0.2, "sla_timeout": False}
        self.assertEqual(
            wire_outcome(outcome),
            {"quality": 0.8, "actualCost": 0.1, "actualLatency": 0.2, "slaTimeout": False},
        )
        expected = 0.8 * 0.9 - 0.2 * 0.1 - 0.3 * 0.2
        self.assertAlmostEqual(outcome_reward(outcome, features), expected)
        with self.assertRaises(LocalValidationError):
            wire_outcome({"quality": 1})

    def test_decide_request_ids_are_scoped_monotonic_and_retryable(self):
        client = make_client()
        state = client.scope_state
        state.epoch = 1
        state.next_decide_request_sequence = 1

        first = client._decide_request_id(None, None)
        second = client._decide_request_id(None, None)
        namespace = decision_scope_namespace(client.scope)
        self.assertEqual(first, f"r-1-1-{namespace}")
        self.assertEqual(second, f"r-1-2-{namespace}")
        self.assertNotEqual(first, second)

        other = wire_scope(("agent-b", "p"))
        client._scope_for(other).epoch = 1
        other_first = client._decide_request_id(other, None)
        self.assertEqual(other_first, f"r-1-1-{decision_scope_namespace(other)}")

        with self.assertRaises(LocalValidationError):
            client._decide_request_id(None, "opaque-old-decide")
        with self.assertRaises(LocalValidationError):
            client._decide_request_id(None, f"r-2-3-{namespace}")

        from rillml_client import RequestRecord
        record = RequestRecord(
            request_id=first,
            method="decide",
            scope=wire_scope(client.scope),
            payload_hash="0" * 64,
            status="committed_history",
        )
        client._remember_request(record)
        self.assertEqual(client._decide_request_id(None, first), first)

    def test_stable_request_id_payload_conflict(self):
        client = make_client()
        fields = {"view": {"scenarioId": "s", "candidates": []}}
        client._requests[client._request_key(client.scope, "stable")] = make_request(
            client, "stable", "decide", fields,
        )
        with self.assertRaisesRegex(LocalValidationError, "different stable payload"):
            client.call(
                "decide",
                {"view": {"scenarioId": "changed", "candidates": []}},
                request_id="stable",
            )
        client.process.stdin.write.assert_not_called()

    def test_request_identity_includes_scope_method_and_semantics(self):
        a = wire_scope(("agent-a", "p"))
        b = wire_scope(("agent-b", "p"))
        fields = {"view": {"scenarioId": "s"}, "probe_allowed": False}
        self.assertNotEqual(
            request_payload_hash("decide", a, fields),
            request_payload_hash("decide", b, fields),
        )
        self.assertNotEqual(
            request_payload_hash("decide", a, fields),
            request_payload_hash("feedback", a, fields),
        )
        self.assertNotEqual(
            request_payload_hash("decide", a, fields),
            request_payload_hash("decide", a, {**fields, "probe_allowed": True}),
        )
        self.assertEqual(
            request_payload_hash("decide", a, {**fields, "scope": a}),
            request_payload_hash("decide", a, fields),
        )
        self.assertEqual(
            request_payload_hash(
                "decide", a, {**fields, "include_policy_diagnostics": True},
            ),
            request_payload_hash("decide", a, fields),
        )

    def test_decision_id_binds_scope_and_epoch(self):
        scope = {"clientIdentityName": "agent-a", "partitionKey": "p"}
        did = f"d-3-9-{decision_scope_namespace(scope)}"
        self.assertEqual(validate_decision_id(did, 3, scope), 9)
        with self.assertRaises(LocalValidationError):
            validate_decision_id(did, 4, scope)
        with self.assertRaises(LocalValidationError):
            validate_decision_id(did, 3, {"clientIdentityName": "agent-b", "partitionKey": "p"})

    def test_cli_help_and_compile_entrypoints(self):
        for script in ("rillml_client.py", "simulated_agent.py"):
            completed = subprocess.run(
                [sys.executable, str(ROOT / script), "--help"],
                text=True, capture_output=True, timeout=20, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("--help", completed.stdout)


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.client = make_client()
        self.view = {
            "scenario_id": "s",
            "candidates": [{"id": "a", "allowed": True, "features": [0.0] * 24}],
        }
        self.did = decision_id()
        self.outcome = {
            "quality": 0.8, "actual_cost": 0.1,
            "actual_latency": 0.2, "sla_timeout": False,
        }

    def test_reconcile_decide_committed_is_not_execution_permit(self):
        rid = "decide-1"
        fields = {"view": wire_view(self.view), "probe_allowed": False, "now_ms": 0}
        make_request(self.client, rid, "decide", fields)
        query = {
            "status": "committed", "decision_id": self.did, "action_id": "a",
            "state": normalize_evidence(evidence()), "execution_authorized": False,
        }
        self.client.query = mock.Mock(return_value=query)
        self.client.decide = mock.Mock()
        self.client._unresolved = self.client._requests[self.client._request_key(self.client.scope, rid)]
        self.client._unresolved.status = "unknown"
        self.client._recovery_required = True
        with self.assertRaises(DecisionNotRedeemable) as caught:
            self.client.reconcile_decide(rid, self.view, now_ms=0)
        self.assertEqual(caught.exception.query["status"], "committed")
        self.assertFalse(self.client._recovery_required)
        self.client.decide.assert_not_called()

    def test_reconcile_decide_terminal_statuses_never_replay(self):
        for status in ("expired", "cancelled", "pruned", "rejected_invalid_time"):
            with self.subTest(status=status):
                client = make_client()
                rid = f"decide-{status}"
                fields = {"view": wire_view(self.view), "probe_allowed": False}
                make_request(client, rid, "decide", fields)
                client.query = mock.Mock(return_value={
                    "status": status, "decision_id": self.did, "action_id": "a",
                    "state": normalize_evidence(evidence()),
                })
                client.decide = mock.Mock()
                with self.assertRaises(DecisionNotRedeemable):
                    client.reconcile_decide(rid, self.view)
                client.decide.assert_not_called()

    def test_restart_without_original_request_fails_closed(self):
        rid = "lost-decide"
        self.client.query = mock.Mock()
        with self.assertRaises(RequestUnknown):
            self.client.reconcile_decide(rid, self.view)
        self.client.query.assert_not_called()

    def test_reconcile_feedback_committed_conflict_is_not_acknowledged(self):
        rid = "feedback-1"
        fields = {
            "decision_id": self.did, "action_id": "a", "reward": 0.5,
            "now_ms": 10, "outcome": wire_outcome(self.outcome),
        }
        record = make_request(self.client, rid, "feedback", fields)
        record.epoch = 1
        record.decision_id = self.did
        record.action_id = "a"
        self.client.scope_state.epoch = 1
        self.client.query = mock.Mock(return_value={
            "status": "committed", "decision_id": self.did, "action_id": "a",
            "reward": 0.9, "outcome": wire_outcome(self.outcome),
            "outcome_time_ms": 10, "feedback_request_id": rid,
            "state": normalize_evidence(evidence()),
        })
        self.client.feedback = mock.Mock()
        with self.assertRaisesRegex(LocalValidationError, "differs from the original stable request hash|reward conflict"):
            self.client.reconcile_feedback(
                self.did, "a", 0.5, 999, self.outcome, request_id=rid,
            )
        self.client.feedback.assert_not_called()

    def test_reconcile_feedback_committed_replays_same_stable_request(self):
        rid = "feedback-1"
        fields = {
            "decision_id": self.did, "action_id": "a", "reward": 0.5,
            "now_ms": 10, "outcome": wire_outcome(self.outcome),
        }
        record = make_request(self.client, rid, "feedback", fields)
        record.epoch = 1
        record.decision_id = self.did
        record.action_id = "a"
        self.client.scope_state.epoch = 1
        self.client.query = mock.Mock(return_value={
            "status": "committed", "decision_id": self.did, "action_id": "a",
            "reward": 0.5, "outcome": wire_outcome(self.outcome),
            "outcome_time_ms": 10, "feedback_request_id": rid,
            "state": normalize_evidence(evidence(stateRevision=1)),
        })
        receipt = {"status": "learned", "state": normalize_evidence(evidence(stateRevision=1))}
        self.client.feedback = mock.Mock(return_value=receipt)
        result = self.client.reconcile_feedback(
            self.did, "a", 0.5, 999, self.outcome, request_id=rid,
        )
        self.assertEqual(result["action"], "verified_committed")
        self.assertEqual(self.client.feedback.call_args.args[3], 10)

    def test_request_cache_bound_preserves_unknown(self):
        client = make_client(max_requests=64)
        for index in range(80):
            rid = f"r-{index}"
            fields = {"view": {"scenarioId": str(index)}, "probe_allowed": False}
            record = make_request(client, rid, "decide", fields)
            record.pinned = False
            record.status = "committed_history"
            client._remember_request(record)
        self.assertLessEqual(len(client._requests), 64)
        unknown = make_request(client, "unknown", "feedback", {})
        unknown.pinned = True
        for index in range(80, 160):
            record = make_request(client, f"r-{index}", "decide", {})
            record.pinned = False
            record.status = "committed_history"
            client._remember_request(record)
        self.assertIn(client._request_key(client.scope, "unknown"), client._requests)
        unknown_commit = make_request(client, "unknown-commit", "decide", {})
        unknown_commit.status = "unknown_commit"
        unknown_commit.pinned = True
        client._unresolved = unknown
        client._recovery_required = True
        client._resolve_request("unknown")
        self.assertIs(client._unresolved, unknown_commit)
        self.assertTrue(client._recovery_required)

    def test_journal_restores_unknown_but_not_payload_or_features(self):
        with tempfile.TemporaryDirectory(prefix="rillml h13 ") as temporary:
            path = Path(temporary) / "request journal.json"
            client = make_client(request_journal_path=path)
            rid = "unknown-1"
            record = make_request(client, rid, "feedback", {"secret": "not-persisted"})
            record.pinned = True
            record.status = "unknown"
            record.epoch = 1
            client._unresolved = record
            client._recovery_required = True
            client._save_journal()
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("not-persisted", raw)
            self.assertNotIn("selected_features\":[0.125", raw)
            restored = RillAdaptiveClient.__new__(RillAdaptiveClient)
            restored.request_journal_path = path
            restored.max_requests = 64
            restored.max_decisions_per_scope = 16
            restored.client_name = "agent-a"
            restored.partition = "p"
            restored.scope_state = __import__("rillml_client").ScopeState("agent-a", "p")
            restored._scopes = {restored.scope_state.key: restored.scope_state}
            restored._requests = __import__("collections").OrderedDict()
            restored._unresolved = None
            restored._recovery_required = False
            restored._load_journal()
            self.assertTrue(restored._recovery_required)
            self.assertEqual(restored._unresolved.request_id, rid)

    def test_journal_distinguishes_crash_before_write_from_ambiguous_send(self):
        from rillml_client import RequestRecord

        with tempfile.TemporaryDirectory(prefix="rillml send states ") as temporary:
            path = Path(temporary) / "journal.json"
            client = make_client(request_journal_path=path)
            fields = {"view": {"scenarioId": "s", "candidates": []}}
            before_write = make_request(client, "before-write", "decide", fields)
            before_write.status = "pending"
            before_write.send_state = "not_sent"
            before_write.pinned = True
            after_write = make_request(client, "after-write", "decide", fields)
            after_write.status = "pending"
            after_write.send_state = "sending"
            after_write.pinned = True
            client._save_journal()

            restored = RillAdaptiveClient.__new__(RillAdaptiveClient)
            restored.request_journal_path = path
            restored.max_requests = 64
            restored.max_decisions_per_scope = 16
            restored.client_name = "agent-a"
            restored.partition = "p"
            restored.scope_state = __import__("rillml_client").ScopeState("agent-a", "p")
            restored._scopes = {restored.scope_state.key: restored.scope_state}
            restored._requests = __import__("collections").OrderedDict()
            restored._unresolved = None
            restored._recovery_required = False
            restored._load_journal()

            wire = wire_scope(client.scope)
            unsent = restored._requests[restored._request_key(wire, "before-write")]
            sent = restored._requests[restored._request_key(wire, "after-write")]
            self.assertFalse(unsent.pinned)
            self.assertNotEqual(unsent.status, "unknown")
            self.assertTrue(sent.pinned)
            self.assertEqual(sent.status, "unknown")
            self.assertEqual(sent.send_state, "sent_unknown")
            self.assertTrue(restored._recovery_required)
            self.assertEqual(restored._unresolved.request_id, "after-write")

    def test_recovered_unsent_records_do_not_exhaust_request_cache(self):
        from rillml_client import RequestRecord

        client = make_client(max_requests=64)
        fields = {"view": {"scenarioId": "s", "candidates": []}}
        for index in range(64):
            record = make_request(client, f"unsent-{index}", "decide", fields)
            record.status = "pending"
            record.send_state = "not_sent"
            record.pinned = False

        fresh = RequestRecord(
            request_id="fresh", method="decide",
            scope=wire_scope(client.scope), payload_hash="0" * 64,
        )
        client._remember_request(fresh)
        self.assertLessEqual(len(client._requests), 64)
        self.assertIn(client._request_key(client.scope, "fresh"), client._requests)
        self.assertNotIn(client._request_key(client.scope, "unsent-0"), client._requests)

    def test_trace_rotation_is_bounded(self):
        with tempfile.TemporaryDirectory(prefix="rillml trace ") as temporary:
            path = Path(temporary) / "trace.jsonl"
            client = make_client(trace_path=path, trace_max_bytes=65536, trace_backups=1)
            for _ in range(3000):
                client._trace({"direction": "request", "payload": "x" * 200})
            files = [path, path.with_name(path.name + ".1")]
            self.assertLessEqual(sum(p.stat().st_size for p in files if p.exists()), 65536 * 2 + 4096)


class FakeProcessTransportTests(unittest.TestCase):
    def test_stdio_roundtrip_and_stop_with_space_argv(self):
        with tempfile.TemporaryDirectory(prefix="rillml fake runtime ") as temporary:
            root = Path(temporary)
            script = root / "fake runtime.py"
            script.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "for line in sys.stdin:\n"
                "    req=json.loads(line)\n"
                "    if req['method']=='inspect':\n"
                "        result=" + repr(evidence()) + "\n"
                "    else:\n"
                "        result={'ok': True}\n"
                "    sys.stdout.write(json.dumps({'request_id':req['request_id'],'result':result})+'\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                # CreateProcess does not interpret a Unix shebang. Keep the
                # client's runtime argv[0] contract and forward all inserted
                # arguments through a quoted Windows command wrapper.
                fake = root / "fake runtime.cmd"
                fake.write_text(
                    f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
                    encoding="utf-8",
                )
            else:
                script.chmod(0o700)
                fake = script
            argv = [str(fake), "--asset", str(root / "asset with spaces")]
            client = RillAdaptiveClient(
                argv, state=root / "state.json", autostart=False,
                client_name="agent-a", partition="p", timeout=2,
                trace_path=root / "trace.jsonl", request_journal_path=root / "journal.json",
            )
            client.start()
            try:
                self.assertEqual(client.inspect()["decision_epoch"], 1)
                self.assertIsNotNone(client.pid)
            finally:
                client.stop()
            self.assertIsNone(client.pid)
            self.assertIsNone(client._reader_thread)

    def test_timeout_discards_process_reader_and_late_response(self):
        with tempfile.TemporaryDirectory(prefix="rillml timeout with spaces ") as temporary:
            root = Path(temporary)
            script = root / "slow runtime.py"
            marker = root / "first-request-started"
            script.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys, time\n"
                f"marker = {str(marker)!r}\n"
                "for line in sys.stdin:\n"
                "    req=json.loads(line)\n"
                "    if not os.path.exists(marker):\n"
                "        open(marker, 'w', encoding='utf-8').close()\n"
                "        time.sleep(0.5)\n"
                "    result=" + repr(evidence()) + "\n"
                "    sys.stdout.write(json.dumps({'request_id':req['request_id'],'result':result})+'\\n')\n"
                "    sys.stdout.flush()\n",
                encoding="utf-8",
            )
            if os.name == "nt":
                fake = root / "slow runtime.cmd"
                fake.write_text(
                    f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
                    encoding="utf-8",
                )
            else:
                script.chmod(0o700)
                fake = script
            client = RillAdaptiveClient(
                [str(fake)], state=root / "state.json", autostart=False,
                client_name="agent-a", partition="p", timeout=0.05,
                stop_timeout=2, trace_path=root / "trace.jsonl",
            )
            try:
                client.start()
                old_process = client.process
                with self.assertRaises(RequestUnknown):
                    client.inspect()
                self.assertIsNotNone(old_process)
                self.assertIsNotNone(old_process.returncode)
                self.assertIsNone(client.process)
                self.assertIsNone(client._frames)
                self.assertIsNone(client._reader_thread)
                before_restart = client.start_count
                client.timeout = 2.0
                restored = client.restart(graceful=False)
                self.assertEqual(restored["after"]["learning_updates"], 1725)
                self.assertEqual(client.start_count, before_restart + 1)
                self.assertIsNot(client.process, old_process)
            finally:
                client.stop()


class SafeFallbackPolicyTests(unittest.TestCase):
    def setUp(self):
        from simulated_agent import SafeFallbackPolicy

        self.policy = SafeFallbackPolicy
        self.view = {
            "scenario_id": "safe-j05",
            "candidates": [
                self.candidate("blocked-cheap", cost=0.10, latency=0.10),
                self.candidate("sla-blocked", cost=0.20, latency=0.20),
                self.candidate("hard-blocked", cost=0.30, latency=0.30),
                self.candidate("eligible", cost=0.40, latency=0.40),
                self.candidate("budget-only", cost=0.90, latency=0.20),
            ],
        }
        self.executable = {c["id"] for c in self.view["candidates"]}
        self.authorization = {
            "kind": "host-advisory-risk-override",
            "approved": True,
            "policy_id": "agent-safe-advisory-v1",
            "approved_by": "test-owner",
        }
        self.override_evidence = {"reason": "operator accepted advisory negative utility"}
        self.advisory = {
            "decision_mode": "defer",
            "policy": {
                "defer_reason": "non_positive_risk_adjusted_score",
                "scores": [
                    {"action_id": "blocked-cheap", "blocked": True,
                     "reason": "risk_block:timeout_rate=1"},
                    {"action_id": "sla-blocked", "blocked": True,
                     "reason": "sla_risk:latency"},
                    {"action_id": "hard-blocked", "blocked": False,
                     "reason": "admission_violation:budget"},
                    {"action_id": "eligible", "blocked": False,
                     "reason": "non_positive_score"},
                ],
            },
        }

    @staticmethod
    def candidate(action_id, *, cost, latency, allowed=True):
        features = [0.0] * 24
        features[2] = 1.0
        features[3] = 1.0
        features[9] = cost
        features[10] = latency
        return {"id": action_id, "allowed": allowed, "features": features}

    def overridden(self, **kwargs):
        return self.policy.decide(
            self.view, "defer", runtime_receipt=self.advisory,
            executable=self.executable, advisory_override=True,
            override_authorization=self.authorization,
            override_evidence=self.override_evidence, **kwargs,
        )

    def test_advisory_override_never_reinstates_blocked_candidates(self):
        denied = self.policy.decide(
            self.view, "defer", runtime_receipt=self.advisory,
            executable=self.executable,
        )
        self.assertEqual(denied["outcome"], "stop")
        self.assertEqual(denied["category"], "non_positive")

        partial_scores_only = {
            "policy": {
                "defer_reason": "non_positive_risk_adjusted_score",
                "scores": [{"action_id": "blocked-cheap", "blocked": True,
                             "reason": "risk_block:timeout"}],
            }
        }
        self.assertEqual(
            self.policy.classify("defer", partial_scores_only), "non_positive",
        )

        selected = self.overridden()
        self.assertEqual(selected["outcome"], "execute-host-action")
        self.assertEqual(selected["action_id"], "eligible")
        self.assertTrue(selected["override_applied"])
        self.assertEqual(selected["override_reason"], self.override_evidence["reason"])
        self.assertEqual(
            set(selected["blocked_candidates"]),
            {"blocked-cheap", "sla-blocked", "hard-blocked"},
        )
        self.assertIsNone(selected["decision_id"])
        self.assertIsNone(selected["runtime_decision_id"])
        self.assertIsNone(selected["request_id"])
        self.assertFalse(selected["runtime_feedback_allowed"])

        for blocked in selected["blocked_candidates"]:
            changed = self.overridden(
                blocked_actions={**selected["blocked_candidates"], blocked: "new_risk_block"},
            )
            self.assertNotEqual(changed["action_id"], blocked)
            self.assertNotIn(changed["action_id"], changed["blocked_candidates"])

        only_previously_blocked = {
            "scenario_id": "all-blocked",
            "candidates": [self.view["candidates"][0], self.view["candidates"][3]],
        }
        receipt = {
            "policy": {
                "defer_reason": "non_positive_risk_adjusted_score",
                "scores": [{"action_id": "blocked-cheap", "blocked": True,
                            "reason": "risk_block:timeout"}],
            }
        }
        stopped = self.policy.decide(
            only_previously_blocked, "defer", runtime_receipt=receipt,
            executable={"blocked-cheap", "eligible"}, advisory_override=True,
            override_authorization=self.authorization,
            override_evidence=self.override_evidence,
            blocked_actions={"eligible": "hard_constraint"},
        )
        self.assertEqual(stopped["outcome"], "stop")
        self.assertIsNone(stopped["action_id"])

    def test_request_state_transitions_never_treat_unknown_commit_as_outage(self):
        cases = {
            "not_requested": ("unavailable", "execute-host-action"),
            "not_sent": ("unavailable", "execute-host-action"),
            "transport_unavailable": ("unavailable", "execute-host-action"),
            "sent_unknown": ("unknown", "stop"),
            "unknown_commit": ("unknown", "stop"),
            "history_unavailable": ("unknown", "stop"),
            "decision_not_redeemable": ("unknown", "stop"),
        }
        for status, (category, outcome) in cases.items():
            with self.subTest(status=status):
                result = self.policy.decide(
                    self.view, status, executable=self.executable,
                    advisory_override=True, override_authorization=self.authorization,
                    override_evidence=self.override_evidence,
                )
                self.assertEqual(result["category"], category)
                self.assertEqual(result["outcome"], outcome)
                self.assertEqual(result["request_state"], status)
                self.assertIsNone(result["decision_id"])

        unknown = RequestUnknown("lost after write", request_id="r-1")
        from_error = self.policy.decide(
            self.view, "error", error=unknown, executable=self.executable,
        )
        self.assertEqual(from_error["category"], "unknown")
        self.assertEqual(from_error["request_state"], "sent_unknown")
        conflicting = self.policy.decide(
            self.view, "transport_unavailable",
            error={"code": "timeout", "unknown": True}, executable=self.executable,
        )
        self.assertEqual(conflicting["category"], "unknown")
        self.assertEqual(conflicting["outcome"], "stop")

        unavailable = RemoteError("runtime_unavailable", "down", True)
        unavailable.request_state = "transport_unavailable"
        explicit = self.policy.decide(
            self.view, "error", error=unavailable, executable=self.executable,
        )
        self.assertEqual(explicit["category"], "unavailable")
        not_sent = RequestNotSent("bad view", request_id="r-2")
        self.assertEqual(
            self.policy.decide(self.view, "error", error=not_sent)["outcome"],
            "execute-host-action",
        )

    def test_execution_recheck_stops_on_permission_budget_authorization_or_blocks(self):
        selected = self.overridden()
        current_receipt = json.loads(json.dumps(self.advisory))
        common = {
            "executable": self.executable,
            "runtime_receipt": current_receipt,
            "budget": {"max_cost": 1.0, "max_latency": 1.0},
            "execution_authorized": True,
            "override_authorization": self.authorization,
            "override_evidence": self.override_evidence,
        }
        passed = self.policy.recheck_execution(selected, self.view, **common)
        self.assertEqual(passed["outcome"], "execute-host-action")
        self.assertEqual(passed["execution_recheck"], "passed")
        self.assertFalse(passed["runtime_feedback_allowed"])

        missing_current_inputs = [
            {k: v for k, v in common.items() if k != "executable"},
            {k: v for k, v in common.items() if k != "budget"},
            {k: v for k, v in common.items() if k != "execution_authorized"},
            {k: v for k, v in common.items() if k != "runtime_receipt"},
        ]
        for index, kwargs in enumerate(missing_current_inputs):
            with self.subTest(missing=index):
                stopped = self.policy.recheck_execution(selected, self.view, **kwargs)
                self.assertEqual(stopped["outcome"], "stop")
                self.assertIsNone(stopped["action_id"])

        withdrawn = self.policy.recheck_execution(
            selected, self.view, **{**common, "execution_authorized": False},
        )
        self.assertEqual(withdrawn["reason"], "execution_authorization_withdrawn")

        reduced_executable = set(self.executable) - {"eligible"}
        stopped = self.policy.recheck_execution(
            selected, self.view, **{**common, "executable": reduced_executable},
        )
        self.assertEqual(stopped["reason"], "selected_action_no_longer_executable")

        disallowed_view = json.loads(json.dumps(self.view))
        for candidate in disallowed_view["candidates"]:
            if candidate["id"] == "eligible":
                candidate["allowed"] = False
        stopped = self.policy.recheck_execution(selected, disallowed_view, **common)
        self.assertEqual(stopped["reason"], "selected_action_no_longer_allowed")

        tight_budget = {"max_cost": 0.39, "max_latency": 1.0}
        stopped = self.policy.recheck_execution(
            selected, self.view, **{**common, "budget": tight_budget},
        )
        self.assertEqual(stopped["reason"], "selected_action_budget_insufficient")

        added_block = json.loads(json.dumps(current_receipt))
        added_block["policy"]["scores"][3]["blocked"] = True
        added_block["policy"]["scores"][3]["reason"] = "risk_block:new"
        stopped = self.policy.recheck_execution(
            selected, self.view, **{**common, "runtime_receipt": added_block},
        )
        self.assertEqual(
            stopped["reason"], "risk_or_hard_constraint_block_set_changed_before_execution",
        )

        stopped = self.policy.recheck_execution(
            selected, self.view,
            executable=self.executable, budget=common["budget"],
            execution_authorized=True,
        )
        self.assertEqual(
            stopped["reason"], "current_risk_block_set_unavailable_before_execution",
        )

        missing_override = self.policy.recheck_execution(
            selected, self.view,
            executable=self.executable, budget=common["budget"],
            execution_authorized=True, runtime_receipt=current_receipt,
        )
        self.assertEqual(
            missing_override["reason"],
            "current_advisory_override_authorization_and_reason_required",
        )
        revoked = self.policy.recheck_execution(
            selected, self.view, **{**common, "override_evidence": {"reason": ""}},
        )
        self.assertEqual(
            revoked["reason"], "advisory_override_authorization_or_reason_withdrawn",
        )

        forged = dict(selected)
        forged.update({
            "decision_id": "d-1-1-forged", "request_id": "r-forged",
            "feedback": {"learning_updates": 999}, "runtime_feedback_allowed": True,
            "learning_updates": 999,
        })
        passed_forged = self.policy.recheck_execution(forged, self.view, **common)
        self.assertNotIn("feedback", passed_forged)
        self.assertNotIn("learning_updates", passed_forged)
        self.assertIsNone(passed_forged["decision_id"])
        self.assertIsNone(passed_forged["request_id"])
        self.assertFalse(passed_forged["runtime_feedback_allowed"])

    def test_recheck_uses_current_global_defer_classification(self):
        selected = self.policy.decide(
            self.view, "not_requested", executable=self.executable,
            blocked_actions=set(),
        )
        for reason in ("all_candidates_risk_blocked", "no_allowed_action"):
            with self.subTest(reason=reason):
                current = {"policy": {"defer_reason": reason, "scores": []}}
                stopped = self.policy.recheck_execution(
                    selected, self.view, executable=self.executable, budget=None,
                    execution_authorized=True, runtime_receipt=current,
                )
                self.assertEqual(stopped["outcome"], "stop")
                self.assertIsNone(stopped["action_id"])

    def test_budget_filters_are_not_overrideable(self):
        selected = self.policy.decide(
            self.view, "not_requested", executable=self.executable,
            budget={"max_cost": 0.35, "max_latency": 1.0},
        )
        self.assertEqual(selected["action_id"], "blocked-cheap")
        only_expensive = {
            "scenario_id": "expensive", "candidates": [self.view["candidates"][4]],
        }
        result = self.policy.decide(
            only_expensive, "not_requested", executable={"budget-only"},
            budget={"max_cost": 0.5},
        )
        self.assertEqual(result["outcome"], "no-action")
        self.assertEqual(result["reason"], "no-budget-compliant-action")


class PublicRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT.parent.parent / "tools" / "rillml-run-public-episodes.py"
        spec = importlib.util.spec_from_file_location("public_episode_runner_tests", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(path)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_pack_manifest_validation_and_space_paths(self):
        with tempfile.TemporaryDirectory(prefix="rillml pack with spaces ") as temporary:
            root = Path(temporary) / "pack root v7.1"
            (root / "corpus").mkdir(parents=True)
            (root / "tools").mkdir()
            episodes = root / "corpus/episodes.jsonl"
            episodes.write_bytes(b'{"episode_id":"e"}\n')
            for rel in self.module.REQUIRED_PACK_FILES[2:]:
                (root / rel).write_text("# test only\n", encoding="utf-8")
            manifest = {
                "feature_id": "routing-features-v4-24",
                "files": {"episodes.jsonl": {"sha256": self.module.sha256(episodes)}},
            }
            (root / "corpus/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            result = self.module.validate_pack(root)
            self.assertEqual(result["episodes_sha256"], self.module.sha256(episodes))
            episodes.write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.module.validate_pack(root)

    def test_nonempty_workdir_is_refused(self):
        with tempfile.TemporaryDirectory(prefix="rillml workdir ") as temporary:
            work = Path(temporary) / "old state"
            work.mkdir()
            (work / "runtime-state.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                self.module.empty_directory(work, "--workdir")


@unittest.skipUnless(
    os.environ.get("RILL_ADAPTIVE_BIN")
    and os.environ.get("RILL_AGENT_MODEL")
    and os.environ.get("RILL_AGENT_CONFIG")
    and os.environ.get("RILL_AGENT_MODEL_TRUST_KEY")
    and os.environ.get("RILL_AGENT_EPISODES"),
    "set RILL_ADAPTIVE_BIN, RILL_AGENT_MODEL, RILL_AGENT_CONFIG, "
    "RILL_AGENT_MODEL_TRUST_KEY and RILL_AGENT_EPISODES for real Runtime smoke",
)
class RealRuntimeSmokeTests(unittest.TestCase):
    def test_cold_decide_feedback_duplicate_restart(self):
        from simulated_agent import ScenarioSource, opaque_view, observed_outcome

        binary = Path(os.environ["RILL_ADAPTIVE_BIN"]).expanduser().resolve()
        model = Path(os.environ["RILL_AGENT_MODEL"]).expanduser().resolve()
        config = Path(os.environ["RILL_AGENT_CONFIG"]).expanduser().resolve()
        episodes = Path(os.environ["RILL_AGENT_EPISODES"]).expanduser().resolve()
        for path in (binary, model, config, episodes):
            self.assertTrue(path.is_file(), path)
        argv = [
            str(binary), "--model", str(model), "--configuration", str(config),
            "--model-trust-key", os.environ["RILL_AGENT_MODEL_TRUST_KEY"],
        ]
        row = ScenarioSource(episodes, limit=1).row(0)
        with tempfile.TemporaryDirectory(prefix="rillml-agent-smoke-") as temporary:
            work = Path(temporary)
            state = work / "state.json"
            with RillAdaptiveClient(
                argv, state=state, client_name="unittest-agent", partition="cold-smoke",
                logical_clock=True, stderr_path=work / "stderr.log",
                evidence_log=work / "runtime-evidence.jsonl", trace_path=work / "trace.jsonl",
                timeout=30,
            ) as client:
                initial = client.inspect()
                self.assertEqual(initial["state_revision"], 0)
                view = opaque_view(row, "unittest-cold-0")
                decision = client.decide(view, now_ms=0, probe_allowed=True)
                if decision["decision_id"] is None:
                    self.skipTest(f"cold runtime deferred; no feedback identity: {decision['decision_mode']}")
                action = decision["action_id"]
                outcome, reward = observed_outcome(row, view, action, source="episode-oracle")
                feedback = client.feedback(
                    decision["decision_id"], action, reward, 10, outcome,
                    request_id="smoke-feedback-1",
                )
                self.assertEqual(feedback["state"]["learning_updates"], initial["learning_updates"] + 1)
                duplicate = client.feedback(
                    decision["decision_id"], action, reward, 10, outcome,
                    request_id="smoke-feedback-1",
                )
                self.assertEqual(duplicate["state"], feedback["state"])
                audit_before = read_scope_audit(state, "unittest-agent", "cold-smoke")
                restart = client.restart()
                self.assertEqual(restart["before"], feedback["state"])
                self.assertEqual(restart["after"], feedback["state"])
                audit_after = read_scope_audit(state, "unittest-agent", "cold-smoke")
                self.assertEqual(audit_before, audit_after)
                self.assertGreater(audit_after["learning_updates"], 0)
                self.assertIsNotNone(audit_after["weights_sha256"])
                self.assertEqual(len(audit_after["state_file_sha256"]), 64)
                query = client.query(decision_id=decision["decision_id"])
                self.assertEqual(query["status"], "committed")
                correlation = client.query(correlation_id=decision["request_id"])
                self.assertEqual(correlation["status"], "committed")
                self.assertEqual(correlation["decision_id"], decision["decision_id"])
                self.assertEqual(correlation["action_id"], action)


if __name__ == "__main__":
    unittest.main(verbosity=2)
