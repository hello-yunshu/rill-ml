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
    EVIDENCE_KEYS,
    LocalValidationError,
    ProtocolError,
    RillAdaptiveClient,
    normalize_evidence,
    outcome_reward,
    read_scope_audit,
    wire_outcome,
    wire_view,
)


ROOT = Path(__file__).resolve().parent


def evidence(**overrides):
    value = {
        "modelIdentity": "test-model:1",
        "decisionEpoch": 1,
        "stateRevision": 0,
        "learningUpdates": 1725,
        "durableSha256": "0" * 64,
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

    def test_stable_request_id_payload_conflict(self):
        client = object.__new__(RillAdaptiveClient)
        client._call_lock = threading.RLock()
        client._recovery_required = False
        client._unresolved = None
        client._reconciled = set()
        client._request_payloads = {}
        client.process = mock.Mock()
        client.process.poll.return_value = None
        client.process.stdin = mock.Mock()
        client._frames = mock.Mock()
        client._trace = lambda event: None
        client.state_path = Path("/nonexistent/state")
        client.timeout = 0.01
        fields = {"view": {"scenarioId": "s", "candidates": []}}
        client._request_payloads["stable"] = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        with self.assertRaisesRegex(LocalValidationError, "different payload"):
            client.call(
                "decide",
                {"view": {"scenarioId": "changed", "candidates": []}},
                request_id="stable",
            )
        client.process.stdin.write.assert_not_called()

    def test_cli_help_and_compile_entrypoints(self):
        for script in ("rillml_client.py", "simulated_agent.py"):
            completed = subprocess.run(
                [sys.executable, str(ROOT / script), "--help"],
                text=True, capture_output=True, timeout=20, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("--help", completed.stdout)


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
                decision = client.decide(view, now_ms=0, probe_allowed=True, request_id="smoke-decide-1")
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
                correlation = client.query(correlation_id="smoke-feedback-1")
                self.assertEqual(correlation["status"], "committed")
                self.assertEqual(correlation["decision_id"], decision["decision_id"])
                self.assertEqual(correlation["action_id"], action)


if __name__ == "__main__":
    unittest.main(verbosity=2)
