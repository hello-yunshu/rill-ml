"""Regression tests for the independent v6 no-probe research track."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


def load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("rillml_v6_noprobe", "tools/rillml-v6-noprobe.py")
summary = load("rillml_v6_noprobe_summary", "tools/rillml-v6-noprobe-summary.py")


class NoProbeProtocolTests(unittest.TestCase):
    def test_true_protocol_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "allow_probes=false"):
            runner.validate_no_probe_protocol({
                "domain": "validation", "allow_probes": True,
            })

    def test_independent_freeze_changes_only_protocol(self):
        original = {
            "binary_sha256": "a" * 64,
            "model_sha256": "b" * 64,
            "configuration_sha256": "c" * 64,
            "training_manifest_sha256": "d" * 64,
            "protocol_sha256": "e" * 64,
            "initial_state_sha256": "f" * 64,
        }
        actual = {key: value for key, value in original.items()
                  if key != "protocol_sha256"}
        result = runner.project_freeze(original, actual, "0" * 64)
        self.assertEqual(result["protocol_sha256"], "0" * 64)
        for key in actual:
            self.assertEqual(result[key], original[key])

    def test_changed_model_identity_is_rejected(self):
        original = {key: char * 64 for key, char in zip(
            runner.FREEZE_KEYS, "abcdef")}
        actual = {key: original[key] for key in original
                  if key != "protocol_sha256"}
        actual["model_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            runner.project_freeze(original, actual, "0" * 64)


class NoProbeReportTests(unittest.TestCase):
    def report(self):
        return {
            "candidate": "shared",
            "domain": "episodes",
            "allow_probes": False,
            "report": {
                "episode-1-abrupt": {
                    "probes": 0,
                    "probe_cap": 0,
                    "steps": 2,
                    "trace": [{"mode": "exploit", "executed": True},
                              {"mode": "defer", "executed": False}],
                    "missing_selected_feedback": 0,
                    "feedback_delivered": 1,
                    "feedback_accepted": 1,
                    "receipts": [{"event": "initial"}],
                },
            },
        }

    def test_zero_probe_episode_is_accepted(self):
        summary.assert_no_probe_report(self.report(), "shared", "episodes")

    def test_true_report_is_rejected(self):
        doc = self.report()
        doc["allow_probes"] = True
        with self.assertRaisesRegex(ValueError, "allow_probes=false"):
            summary.assert_no_probe_report(doc, "shared", "episodes")

    def test_nonzero_probe_is_rejected_even_if_top_level_says_false(self):
        doc = self.report()
        doc["report"]["episode-1-abrupt"]["probes"] = 1
        with self.assertRaisesRegex(ValueError, "probes=0"):
            summary.assert_no_probe_report(doc, "shared", "episodes")

    def test_probe_trace_is_rejected_even_if_counter_is_zero(self):
        doc = self.report()
        doc["report"]["episode-1-abrupt"]["trace"].append({"mode": "probe"})
        with self.assertRaisesRegex(ValueError, "probe decision trace"):
            summary.assert_no_probe_report(doc, "shared", "episodes")

    def test_static_seed_set_must_match_manifest_exactly(self):
        doc = {"report": {"1": {}, "2": {}}}
        with self.assertRaisesRegex(ValueError, "seed identity mismatch"):
            summary.assert_report_seeds(doc, "test", [1, 3])

    def test_episode_seed_set_must_match_manifest_exactly(self):
        doc = self.report()
        with self.assertRaisesRegex(ValueError, "episode seed identity mismatch"):
            summary.assert_report_seeds(doc, "episodes", [2])


if __name__ == "__main__":
    unittest.main()
