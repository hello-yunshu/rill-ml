"""Threshold tests for no-probe v6 gate calculation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tools/rillml-v6-noprobe-gates.py"
SPEC = importlib.util.spec_from_file_location("noprobe_gates", PATH)
gates = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gates)


class ImprovementTests(unittest.TestCase):
    def test_near_zero_uses_absolute_point_zero_zero_two(self):
        delta, required, won = gates.improvement(0.009, 0.007)
        self.assertAlmostEqual(delta, 0.002)
        self.assertEqual(required, 0.002)
        self.assertTrue(won)

    def test_normal_baseline_uses_five_percent(self):
        delta, required, won = gates.improvement(0.1, 0.095)
        self.assertAlmostEqual(delta, 0.005)
        self.assertAlmostEqual(required, 0.005)
        self.assertTrue(won)

    def test_small_regression_is_not_a_win(self):
        _, _, won = gates.improvement(0.1, 0.1001)
        self.assertFalse(won)


class ContextGateTests(unittest.TestCase):
    def reference(self):
        reference_reports = {}
        for seed in range(5):
            for kind in gates.KINDS:
                reference_reports[f"episode-{seed}-{kind}"] = {
                    gates.BASELINE_BY_KIND[kind]: {
                        "mean_regret": 0.1, "coverage": 0.9,
                    },
                }
        return {"qualification": "synthetic", "reports": reference_reports}

    def episodes(self, wins):
        result = {}
        for seed in range(5):
            for kind in gates.KINDS:
                regret = (0.09 if seed < wins else 0.1) if kind == "context_drift" else 0.1
                result[str(seed), kind] = {
                    "mean_regret": regret,
                    "coverage": 0.9,
                    "admission_violations": 0,
                }
        return result

    def test_four_wins_pass_when_all_guards_hold(self):
        result = gates.contextual_for_candidate(
            self.episodes(4), [str(i) for i in range(5)], self.reference())
        self.assertEqual(result["status"], "PASS")
        context = next(row for row in result["byKind"] if row["kind"] == "context_drift")
        self.assertEqual(sum(row["won"] for row in context["perSeed"]), 4)

    def test_three_wins_fail(self):
        result = gates.contextual_for_candidate(
            self.episodes(3), [str(i) for i in range(5)], self.reference())
        self.assertEqual(result["status"], "FAIL")

    def test_four_wins_do_not_excuse_missing_mean_improvement(self):
        episodes = self.episodes(4)
        # One severe regression destroys the aggregate 5% improvement even
        # though four seeds individually clear the win threshold.
        episodes["4", "context_drift"]["mean_regret"] = 1.0
        result = gates.contextual_for_candidate(
            episodes, [str(i) for i in range(5)], self.reference())
        context = next(row for row in result["byKind"] if row["kind"] == "context_drift")
        self.assertEqual(sum(row["won"] for row in context["perSeed"]), 4)
        self.assertFalse(context["meanWon"])
        self.assertEqual(result["status"], "FAIL")

    def test_four_wins_do_not_excuse_coverage_guard_failure(self):
        episodes = self.episodes(4)
        episodes["0", "context_drift"]["coverage"] = 0.8
        result = gates.contextual_for_candidate(
            episodes, [str(i) for i in range(5)], self.reference())
        self.assertEqual(result["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
