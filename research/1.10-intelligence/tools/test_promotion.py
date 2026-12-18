"""Promotion-qualification regressions for the v1.4 evidence builder.

The L2 gate, the freeze and the report share one decision. These tests pin the
negative cases the pack asks for: neural-only gains, a product miss, an
interval that crosses zero, missing seeds, a substituted model and a report
that does not prove the real process ran.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_evidence as builder  # noqa: E402


def neural(gain=0.06, wins=5, total=5, ci=0.02):
    return {
        "relative_gain": gain,
        "seed_wins": wins,
        "seed_total": total,
        "relative_ci_low": ci,
    }


def product(gain=0.06, wins=5, total=5, ci=0.02):
    return {
        "relative_delta": gain,
        "seed_wins": wins,
        "seed_total": total,
        "relative_ci_low": ci,
    }


def api(model="a" * 64, available=True):
    return {"available": available, "model_sha256": model}


def report(**overrides):
    payload = {
        "schema": "rillml-intelligence-product-integration-v1",
        "passed": True,
        "exit_code": 0,
        "command": "cargo test -p rill-runtime --test intelligence_runtime",
        "candidate": "tiny_mlp_residual",
        "candidate_mode": "residual",
        "candidate_hidden": 40,
        "candidate_config_sha256": "b" * 64,
        "model_sha256": "a" * 64,
        "ipc_available": True,
        "state_lifecycle_passed": True,
        "feedback_attack_passed": True,
        "isolation_passed": True,
        "resource_passed": True,
        "instances": 100,
        "tests": ["real_process_restart_preserves_learning"],
    }
    payload.update(overrides)
    return payload


class PromotionTest(unittest.TestCase):
    def test_promotion_passes_only_with_every_registered_condition(self) -> None:
        result = builder.qualify(neural(), product(), api(), 1, "a" * 64)
        self.assertTrue(result["promotion_eligible"], result)
        self.assertTrue(result["development_candidate_frozen"])
        self.assertFalse(result["independent_evaluation"])

    def test_l2_evidence_interval_key_is_accepted(self) -> None:
        cell = {
            "relative_gain": 0.06,
            "seed_wins": 5,
            "seed_total": 5,
            "ci_relative_low": 0.02,
        }
        result = builder.qualify(cell, product(), api(), 1, "a" * 64)
        self.assertTrue(result["promotion_eligible"], result)

    def test_neural_only_gain_does_not_promote(self) -> None:
        result = builder.qualify(neural(), product(gain=0.04), api(), 1, "a" * 64)
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("product relative gain >= 5%", result["failed"])

    def test_interval_crossing_zero_does_not_promote(self) -> None:
        result = builder.qualify(neural(ci=-0.001), product(), api(), 1, "a" * 64)
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("neural interval lower bound > 0", result["failed"])

    def test_missing_seed_does_not_promote(self) -> None:
        result = builder.qualify(neural(wins=4, total=4), product(), api(), 1, "a" * 64)
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("neural at least 4/5 seeds", result["failed"])

    def test_substituted_model_does_not_promote(self) -> None:
        result = builder.qualify(neural(), product(), api("c" * 64), 1, "a" * 64)
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("model matches the API report", result["failed"])

    def test_validation_round_overflow_does_not_promote(self) -> None:
        result = builder.qualify(neural(), product(), api(), 3, "a" * 64)
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("validation rounds within budget", result["failed"])

    def test_api_evidence_parses_the_real_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "integration.json"
            path.write_text(json.dumps(report()), encoding="utf-8")
            evidence = builder.product_api_evidence(path)
        self.assertTrue(evidence["available"], evidence)

    def test_api_evidence_rejects_a_failed_or_partial_report(self) -> None:
        for patch in (
            {"passed": False},
            {"exit_code": 1},
            {"candidate_mode": "direct"},
            {"candidate_hidden": 16},
            {"model_sha256": None},
            {"instances": 10},
            {"tests": []},
            {"ipc_available": False},
        ):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "integration.json"
                path.write_text(json.dumps(report(**patch)), encoding="utf-8")
                evidence = builder.product_api_evidence(path)
            self.assertFalse(evidence["available"], patch)

    def test_api_evidence_rejects_a_missing_report(self) -> None:
        evidence = builder.product_api_evidence(Path(tempfile.gettempdir()) / "absent.json")
        self.assertFalse(evidence["available"])
        self.assertIn("product API: integration report missing", evidence["problems"])


if __name__ == "__main__":
    unittest.main()
