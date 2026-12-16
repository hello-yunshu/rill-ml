#!/usr/bin/env python3
"""Negative tests for the semantic evidence checker.

Each test builds a synthetic, otherwise-valid manifest, applies one defect and
asserts that the checker fails closed with a specific message.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import check_evidence as checker

SEEDS = [1101, 2202, 3303, 4404, 5505]


def evidence_for(gate: str) -> dict:
    base = _evidence_for(gate)
    base["gate"] = gate
    return base


def _evidence_for(gate: str) -> dict:
    if gate in {f"D{i}" for i in range(7)}:
        return {"completed": True}
    if gate in {f"D{i:02}" for i in range(1, 12)}:
        return {
            "trajectories": 1500,
            "steps": 576000,
            "checks": {"quality": True},
            "oracle_visible_to_training": False,
        }
    if gate in {f"C{i}" for i in range(1, 10)}:
        return {"passed": True, "measurements": {"gap": 0.12, "bounded": True}}
    if gate == "L1":
        return {
            "model_seeds": SEEDS,
            "steps": 6336000,
            "candidates": ["shared", "exp4"],
            "validation_rounds_used": 1,
            "three_fusions_delivered": True,
        }
    if gate == "L2":
        return {
            "model_seeds": SEEDS,
            "steps": 1584000,
            "candidates": ["tiny_mlp_residual"],
            "validation_rounds_used": 1,
            "relative_gain": 0.07,
            "seed_wins": 5,
            "ci_low": 0.02,
            "product_api_available": True,
        }
    if gate == "L3":
        return {"executed": True, "promoted": False}
    if gate == "INDEPENDENT":
        return {
            "access_count": 1,
            "executor_independent": True,
            "seed_commitment_sha256": "a" * 64,
            "candidate_freeze_sha256": "b" * 64,
        }
    if gate == "REAL_CONFIRM":
        return {"real_environment": True, "tasks": 20}
    if gate == "PRODUCT_PREFLIGHT":
        return {
            "behavior_related_tests_passed": True,
            "instances": 100,
            "state_lifecycle_passed": True,
            "feedback_attack_passed": True,
        }
    if gate == "S5":
        return {"frozen": True, "freeze_sha256": "c" * 64}
    if gate in {"S6", "CLOSURE"}:
        return {"source_sha": "d" * 40, "workflow_sha": "e" * 40, "version": "1.10.0"}
    if gate in {"PREPARE", "PUBLISH"}:
        return {
            "source_sha": "d" * 40,
            "workflow_sha": "e" * 40,
            "version": "1.10.0",
            "approvals": [{"approval_id": "a1"}, {"approval_id": "a2"}],
        }
    if gate == "PUBLIC":
        return {
            "source_sha": "d" * 40,
            "workflow_sha": "e" * 40,
            "version": "1.10.0",
            "assets": [{"name": "asset", "sha256": "f" * 64, "redownload_verified": True}],
        }
    return {"completed": True}


def build(root: Path, post: bool = True) -> list[dict]:
    gates = sorted(checker.REQUIRED_PRE | (checker.REQUIRED_POST if post else set()))
    records = []
    for gate in gates:
        path = root / "evidence" / f"{gate}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(evidence_for(gate)))
        records.append(
            {
                "id": gate,
                "status": "PASS",
                "path": f"evidence/{gate}.json",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "evidence": evidence_for(gate),
            }
        )
    return records


class CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def assert_fails(self, records: list[dict], needle: str, post: bool = True) -> None:
        errors = checker.check(self.root, records, post)
        self.assertTrue(errors, "checker must fail closed")
        self.assertTrue(
            any(needle in error for error in errors),
            f"expected {needle!r} in {errors}",
        )

    def test_valid_manifest_passes(self) -> None:
        records = build(self.root)
        self.assertEqual(checker.check(self.root, records, True), [])

    def test_missing_gate(self) -> None:
        records = build(self.root)
        records = [record for record in records if record["id"] != "C7"]
        self.assert_fails(records, "missing gates")

    def test_duplicate_gate(self) -> None:
        records = build(self.root)
        records.append(dict(records[0]))
        self.assert_fails(records, "duplicate gate id")

    def test_empty_evidence(self) -> None:
        records = build(self.root)
        (self.root / "evidence" / "S1.json").write_text("   \n")
        self.assert_fails(records, "empty evidence")

    def test_digest_mismatch(self) -> None:
        records = build(self.root)
        (self.root / "evidence" / "D03.json").write_text(json.dumps({"tampered": True}))
        self.assert_fails(records, "digest mismatch")

    def test_path_outside_root(self) -> None:
        records = build(self.root)
        outside = Path(self.tmp.name).parent / "outside-evidence.json"
        outside.write_text("{}")
        records[0]["path"] = str(outside)
        self.assert_fails(records, "outside repository root")

    def test_reused_evidence(self) -> None:
        records = build(self.root)
        for record in records:
            if record["id"] == "C2":
                record["path"] = "evidence/C1.json"
                record["sha256"] = hashlib.sha256(
                    (self.root / "evidence" / "C1.json").read_bytes()
                ).hexdigest()
        self.assert_fails(records, "reused")

    def test_failed_status(self) -> None:
        records = build(self.root)
        records[0]["status"] = "FAIL"
        self.assert_fails(records, "not PASS")

    def test_l2_gain_below_threshold(self) -> None:
        records = build(self.root)
        evidence = evidence_for("L2")
        evidence["relative_gain"] = 0.01
        path = self.root / "evidence" / "L2.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "L2":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "relative_gain")

    def test_holdout_accessed_twice(self) -> None:
        records = build(self.root)
        evidence = evidence_for("INDEPENDENT")
        evidence["access_count"] = 2
        path = self.root / "evidence" / "INDEPENDENT.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "INDEPENDENT":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "more than once")

    def test_holdout_executor_not_independent(self) -> None:
        records = build(self.root)
        evidence = evidence_for("INDEPENDENT")
        evidence["executor_independent"] = False
        path = self.root / "evidence" / "INDEPENDENT.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "INDEPENDENT":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "not independent")

    def test_required_gate_cannot_be_blocked(self) -> None:
        records = build(self.root)
        for record in records:
            if record["id"] == "D05":
                record["status"] = "BLOCKED"
                record["evidence"] = {"blocker": "no environment"}
        self.assert_fails(records, "cannot be BLOCKED")

    def test_missing_lifecycle_evidence(self) -> None:
        records = build(self.root)
        evidence = evidence_for("PRODUCT_PREFLIGHT")
        evidence.pop("state_lifecycle_passed")
        path = self.root / "evidence" / "PRODUCT_PREFLIGHT.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "PRODUCT_PREFLIGHT":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "state_lifecycle_passed")

    def test_oracle_visible_to_training(self) -> None:
        records = build(self.root)
        evidence = evidence_for("D04")
        evidence["oracle_visible_to_training"] = True
        path = self.root / "evidence" / "D04.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "D04":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "oracle must not be visible")

    def test_validation_rounds_exceeded(self) -> None:
        records = build(self.root)
        evidence = evidence_for("L1")
        evidence["validation_rounds_used"] = 3
        path = self.root / "evidence" / "L1.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "L1":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "two Validation rounds")

    def test_release_requires_two_approvals(self) -> None:
        records = build(self.root)
        evidence = evidence_for("PREPARE")
        evidence["approvals"] = [{"approval_id": "a1"}]
        path = self.root / "evidence" / "PREPARE.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "PREPARE":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "two protected approvals")

    def test_public_asset_requires_redownload(self) -> None:
        records = build(self.root)
        evidence = evidence_for("PUBLIC")
        evidence["assets"][0]["redownload_verified"] = False
        path = self.root / "evidence" / "PUBLIC.json"
        path.write_text(json.dumps(evidence))
        for record in records:
            if record["id"] == "PUBLIC":
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assert_fails(records, "redownload")

    def test_blocked_independent_allowed(self) -> None:
        records = build(self.root)
        for record in records:
            if record["id"] == "INDEPENDENT":
                evidence = {"blocker": "no independent executor available"}
                path = self.root / "evidence" / "INDEPENDENT.json"
                path.write_text(json.dumps(evidence))
                record["status"] = "BLOCKED"
                record["evidence"] = evidence
                record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        errors = checker.check(self.root, records, True)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
