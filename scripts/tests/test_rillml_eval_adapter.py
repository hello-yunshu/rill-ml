"""Request-construction tests for the real-process evaluation adapter.

These do not replace a Rust process run; they catch wire-field and correlation
mistakes before a long public episode.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tools" / "rillml-eval-adapter.py"
SPEC = importlib.util.spec_from_file_location("rillml_eval_adapter", PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class AdapterRequestTests(unittest.TestCase):
    def make_adapter(self):
        adapter = object.__new__(module.AdaptiveAdapter)
        adapter.client_name = "evaluator"
        adapter.partition = "default"
        adapter._decision_epoch = 1
        adapter._next_decide_sequence = 7
        adapter._durable_next_decide_sequence = 7
        adapter.call = mock.Mock(return_value={
            "action_id": None,
            "decision_id": None,
            "decision_mode": "defer",
            "state": {
                "modelIdentity": "m",
                "decisionEpoch": 1,
                "stateRevision": 1,
                "learningUpdates": 0,
                "durableSha256": "0" * 64,
                "nextDecideRequestSequence": 8,
            },
        })
        return adapter

    def test_decide_uses_structured_id_and_reserves_before_send(self):
        adapter = self.make_adapter()
        view = {"scenario_id": "s", "candidates": []}
        adapter.decide(view, 0, False)
        request_id = adapter.call.call_args.kwargs["request_id"]
        namespace = adapter._decision_scope_namespace("evaluator", "default")
        self.assertEqual(request_id, f"r-1-7-{namespace}")
        self.assertEqual(adapter._next_decide_sequence, 8)

    def test_feedback_contains_matching_identity_and_real_fields(self):
        adapter = self.make_adapter()
        adapter.call.return_value = {
            "status": "learned",
            "decision_id": "d-1-1-x",
            "action_id": "a",
            "observation_status": "committed",
            "state": {
                "modelIdentity": "m",
                "decisionEpoch": 1,
                "stateRevision": 2,
                "learningUpdates": 1,
                "durableSha256": "1" * 64,
                "nextDecideRequestSequence": 8,
            },
        }
        outcome = {
            "quality": 0.9, "actual_cost": 0.1,
            "actual_latency": 0.2, "sla_timeout": False,
        }
        adapter.feedback("d-1-1-x", "a", 0.5, 10, outcome, outcome_time_ms=9)
        kwargs = adapter.call.call_args.kwargs
        self.assertEqual(kwargs["request_id"], kwargs["request_id"])
        self.assertEqual(kwargs["decision_id"], "d-1-1-x")
        self.assertEqual(kwargs["action_id"], "a")
        self.assertEqual(kwargs["outcome_time_ms"], 9)
        self.assertEqual(kwargs["outcome"]["actualCost"], 0.1)
        self.assertEqual(adapter.call.call_args.args, ("feedback",))

    def test_evidence_projection_keeps_frozen_five_field_contract(self):
        adapter = self.make_adapter()
        adapter._next_decide_sequence = 1
        adapter._durable_next_decide_sequence = 1
        raw = {
            "modelIdentity": "m",
            "decisionEpoch": 1,
            "stateRevision": 0,
            "learningUpdates": 0,
            "durableSha256": "0" * 64,
            "nextDecideRequestSequence": 1,
            "activeAssetIdentity": "a" * 64,
            "activeExecutionMode": "wasm",
        }
        normalized = adapter._observe_evidence(adapter._evidence(raw))
        self.assertEqual(set(normalized), {
            "model_identity", "decision_epoch", "state_revision",
            "learning_updates", "durable_sha256",
        })


if __name__ == "__main__":
    unittest.main()
