#!/usr/bin/env python3
"""openwrt_replay.py 的纯合成回归测试（不读取任何真实数据）。

覆盖：boot 隔离、boot 内乱序拒绝、完整对象去重、reward 缺失保持 null（显式 0 才算
有效数值零）、失效无待决决策记为孤立、状态文件上下文级计数不重复累加。

运行::

    python3 -m unittest test_openwrt -v
"""

from __future__ import annotations

import unittest

import openwrt_replay as replay


def event(
    boot,
    t_ms,
    name,
    candidate=None,
    action=None,
    ok=None,
    state=None,
    generation=None,
    origin="persistent",
    **extra,
):
    payload = {
        "boot": boot,
        "t_ms": t_ms,
        "event": name,
        "origin": origin,
        "candidate": candidate,
        "action": action,
        "ok": ok,
        "state": state,
        "changed": None,
        "topologyGeneration": generation,
        "source": None,
        "mode": None,
        "confidence": None,
        "learningStage": None,
        "reason": None,
    }
    payload.update(extra)
    return payload


def commit(boot, t_ms, candidate, generation=1):
    return event(
        boot, t_ms, "transaction.commit", candidate=candidate,
        state="committed", generation=generation,
    )


def action(boot, t_ms, candidate, ok=True, **extra):
    return event(
        boot, t_ms, "conservative.action", candidate=candidate,
        action="nic.ring.floor", ok=ok, state="applied",
        origin="tmp", source="core-fallback", mode="conservative",
        confidence=0, learningStage="cold", reason="rill-incompatibleRuntime",
        **extra,
    )


class ReplayTest(unittest.TestCase):
    def report(self, events, state_rows=None):
        return replay.build_report(events, state_rows or [])

    def test_boot_isolation(self):
        events = [
            commit("B1", 0, "C1"),
            commit("B2", 0, "C1"),
            action("B2", 10, "C1"),
        ]
        report = self.report(events)
        self.assertEqual(report["dataset"]["boots"], 2)
        b1 = report["per_boot"]["B1"]
        b2 = report["per_boot"]["B2"]
        self.assertEqual(b1["counters"]["unpaired_commit"], 1)
        self.assertEqual(b1["counters"]["conservative_action"], 0)
        self.assertEqual(len(b1["pairs"]), 0)
        self.assertEqual(b2["counters"]["unpaired_commit"], 0)
        self.assertEqual(len(b2["pairs"]), 1)
        self.assertEqual(b2["pairs"][0]["latency_ms"], 10)
        # 跨 boot 未串时间：B1 的提交没有配到 B2 的动作
        self.assertEqual(report["totals"]["pairs"], 1)
        self.assertEqual(report["totals"]["orphan"], 0)

    def test_out_of_order_event_is_rejected(self):
        events = [
            commit("B1", 100, "C1"),
            commit("B1", 50, "C2"),
            action("B1", 200, "C1"),
        ]
        report = self.report(events)
        counters = report["per_boot"]["B1"]["counters"]
        self.assertEqual(counters["rejected_out_of_order"], 1)
        self.assertEqual(counters["transaction_commit"], 1)
        self.assertEqual(len(report["per_boot"]["B1"]["pairs"]), 1)
        self.assertEqual(report["per_boot"]["B1"]["pairs"][0]["commit_t_ms"], 100)
        self.assertIn("out_of_order_event_rejected", report["ambiguity_counts"])

    def test_duplicate_events_are_deduped(self):
        duplicated = commit("B1", 0, "C1")
        events = [duplicated, dict(duplicated), action("B1", 10, "C1")]
        report = self.report(events)
        self.assertEqual(report["dataset"]["events_raw"], 3)
        self.assertEqual(report["dataset"]["events_unique"], 2)
        self.assertEqual(report["dataset"]["duplicates_removed"], 1)
        self.assertEqual(report["per_boot"]["B1"]["counters"]["transaction_commit"], 1)
        self.assertEqual(len(report["per_boot"]["B1"]["pairs"]), 1)

    def test_conflicting_duplicate_identity_is_flagged(self):
        first = commit("B1", 0, "C1")
        conflicting = commit("B1", 0, "C1")
        conflicting["candidate"] = "C1"
        conflicting["changed"] = True  # 同身份不同载荷
        report = self.report([first, conflicting])
        self.assertEqual(
            report["ambiguity_counts"].get("conflicting_duplicate_identity"), 1
        )

    def test_missing_reward_stays_null(self):
        events = [commit("B1", 0, "C1"), action("B1", 10, "C1")]
        report = self.report(events)
        acceptance = report["acceptance"]
        self.assertTrue(acceptance["reward_is_null"])
        self.assertEqual(acceptance["valid_rewards"], 0)
        self.assertIsNone(report["per_boot"]["B1"]["pairs"][0]["reward"])
        self.assertEqual(report["reward_evidence"]["null_or_absent_episodes"], 1)

        # 显式数值零是有效奖励，必须保留 0 而不是 null
        events = [commit("B1", 0, "C1"), action("B1", 10, "C1", reward=0)]
        report = self.report(events)
        acceptance = report["acceptance"]
        self.assertFalse(acceptance["reward_is_null"])
        self.assertEqual(acceptance["valid_rewards"], 1)
        self.assertEqual(report["acceptance"]["reward_evidence"]["explicit_zero_values"], 1)
        self.assertEqual(report["per_boot"]["B1"]["pairs"][0]["reward"], 0)

    def test_action_success_is_not_a_reward(self):
        events = [
            commit("B1", 0, "C1"),
            action("B1", 10, "C1", ok=True),
            commit("B1", 20, "C2"),
            action("B1", 30, "C2", ok=False),
        ]
        report = self.report(events)
        self.assertEqual(report["per_boot"]["B1"]["counters"]["applied"], 1)
        self.assertEqual(report["per_boot"]["B1"]["counters"]["action_failed"], 1)
        self.assertEqual(report["acceptance"]["valid_rewards"], 0)
        self.assertTrue(report["acceptance"]["reward_is_null"])

    def test_invalidation_without_pending_is_orphan(self):
        events = [
            event("B7", 0, "topology.refresh", generation=1, origin="tmp"),
            event("B7", 10, "rill.runtime-decisions-invalidated", origin="tmp"),
        ]
        report = self.report(events)
        counters = report["per_boot"]["B7"]["counters"]
        self.assertEqual(counters["topology_refresh"], 1)
        self.assertEqual(counters["decision_invalidated"], 1)
        self.assertEqual(counters["orphan"], 1)
        self.assertEqual(report["per_boot"]["B7"]["orphans"][0]["kind"],
                         "invalidation_without_pending_decision")

    def test_rollback_event_is_counted(self):
        events = [
            commit("B1", 0, "C1"),
            action("B1", 10, "C1"),
            event("B1", 20, "transaction.rollback", candidate="C1", state="rolled_back"),
        ]
        report = self.report(events)
        self.assertEqual(report["per_boot"]["B1"]["counters"]["rollback"], 1)
        self.assertIn("rollback_event", report["ambiguity_counts"])

    def test_state_context_counters_are_not_double_counted(self):
        state_rows = [
            {
                "context": "X1", "candidate": "C1", "action": "nic.ring.floor",
                "validatedSamples": 3, "attemptCount": 1, "successCount": 1,
                "failureCount": 0, "rollbackCount": 0, "validatedOutcomeCount": 0,
            },
            {
                "context": "X1", "candidate": "C2", "action": "nic.ring.floor",
                "validatedSamples": 3, "attemptCount": 1, "successCount": 0,
                "failureCount": 1, "rollbackCount": 0, "validatedOutcomeCount": 0,
            },
            {
                "context": "X2", "candidate": "C1", "action": "nic.ring.floor",
                "validatedSamples": 0, "attemptCount": 1, "successCount": 1,
                "failureCount": 0, "rollbackCount": 0, "validatedOutcomeCount": 0,
            },
        ]
        report = self.report([commit("B1", 0, "C1"), action("B1", 10, "C1")], state_rows)
        totals = report["state"]["totals"]
        self.assertEqual(totals["contexts"], 2)
        self.assertEqual(totals["candidates"], 2)
        self.assertEqual(totals["validatedSamples_once_per_context"], 3)  # 不是 6
        self.assertEqual(totals["attemptCount"], 3)
        self.assertEqual(totals["failureCount"], 1)
        kinds = {item["kind"] for item in report["ambiguities"]}
        self.assertIn("context_level_counter_repeated_per_row", kinds)
        self.assertIn("candidate_spans_multiple_contexts", kinds)

    def test_schema_version_is_unavailable_not_fabricated(self):
        report = self.report([commit("B1", 0, "C1"), action("B1", 10, "C1")])
        acceptance = report["acceptance"]
        self.assertIsNone(acceptance["schema_version"])
        self.assertEqual(acceptance["schema_version_expected"], 3)
        self.assertFalse(report["state"]["schema_version_present"])
        self.assertIn("schema_version", acceptance["blocked_checks"])
        self.assertNotIn("schema_version", acceptance["failed_checks"])
        self.assertEqual(acceptance["status"], "blocked")
        self.assertTrue(acceptance["all_passed"])

        # 若导出中确有 schemaVersion=3，则该项通过
        state_rows = [
            {
                "schemaVersion": 3, "context": "X1", "candidate": "C1",
                "action": "nic.ring.floor", "validatedSamples": 0,
                "attemptCount": 1, "successCount": 1, "failureCount": 0,
                "rollbackCount": 0, "validatedOutcomeCount": 0,
            }
        ]
        report = self.report([commit("B1", 0, "C1"), action("B1", 10, "C1")], state_rows)
        self.assertEqual(report["acceptance"]["schema_version"], 3)
        self.assertTrue(report["acceptance"]["all_passed"])
        self.assertEqual(report["acceptance"]["status"], "passed")


if __name__ == "__main__":
    unittest.main()
