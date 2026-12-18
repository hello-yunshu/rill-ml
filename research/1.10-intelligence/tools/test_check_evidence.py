#!/usr/bin/env python3
"""Negative and positive tests for the three-stage semantic evidence checker.

Every fixture is synthetic but otherwise valid: it writes real run artifacts,
real provenance files and real digests. Each negative test applies exactly one
defect and asserts that the checker fails closed with a specific message.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import content_digest
import check_evidence as checker

SEEDS = [1101, 2202, 3303, 4404, 5505]
FAMILIES = ["D02", "D03", "D04", "D06"]
BLOCKS = 5


def sha(path: Path) -> str:
    return content_digest.file(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_report(candidate: str, seed: int, steps: int, uplift: float) -> dict:
    families = []
    for index, family in enumerate(FAMILIES):
        base = 0.55 + index * 0.01
        blocks = [round((base + block * 0.002) * (1.0 + uplift), 6) for block in range(BLOCKS)]
        families.append({"family": family, "blocks": blocks})
    return {
        "schema": "rillml-intelligence-run-v1",
        "stage": "finalist",
        "split": "train",
        "candidate": candidate,
        "model_seed": seed,
        "budget_fraction": 1.0,
        "steps": steps,
        "families": families,
    }


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "evidence").mkdir(parents=True, exist_ok=True)
        manifest = {"schema": "corpus-manifest", "total_steps": checker.MIN_TRAIN_INTERACTIONS}
        self.dataset = root / "artifacts" / "dataset-manifest.json"
        write_json(self.dataset, manifest)
        self.log = root / "artifacts" / "formal.log"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.write_text("formal sweep log\n", encoding="utf-8")
        self.records: list[dict] = []

    def provenance(self, artifact_paths: list[Path]) -> dict:
        return {
            "source_sha": "d" * 40,
            "protocol_sha256": "a" * 64,
            "dataset_manifest": "artifacts/dataset-manifest.json",
            "dataset_manifest_sha256": sha(self.dataset),
            "command": "rillml-intelligence-suite run --seed 1101",
            "toolchain": "rustc 1.96.0",
            "exit_code": 0,
            "log_sha256": sha(self.log),
            "artifact_sha256": sha(artifact_paths[0]) if artifact_paths else "e" * 64,
        }

    def add_runs(
        self,
        gate: str,
        candidate: str,
        baseline: str,
        steps_each: int,
        uplift: float,
        baseline_uplift: float = 0.0,
    ) -> list[dict]:
        entries = []
        for name, bump in ((candidate, uplift), (baseline, baseline_uplift)):
            for seed in SEEDS:
                path = self.root / "artifacts" / gate / f"{name}-{seed}.json"
                write_json(path, run_report(name, seed, steps_each, bump))
                entries.append(
                    {
                        "path": f"artifacts/{gate}/{name}-{seed}.json",
                        "sha256": sha(path),
                    }
                )
        return entries

    def add(self, gate: str, evidence: dict, extra: list[Path] | None = None) -> None:
        path = self.root / "evidence" / f"{gate}.json"
        write_json(path, evidence)
        self.records.append(
            {
                "id": gate,
                "status": "PASS",
                "path": f"evidence/{gate}.json",
                "sha256": sha(path),
                "evidence": evidence,
            }
        )
        if extra:
            self.records[-1]["artifacts"] = [
                {"path": str(item.relative_to(self.root)), "sha256": sha(item)} for item in extra
            ]

    def build(self) -> list[dict]:
        for gate in (f"D{i}" for i in range(7)):
            self.add(gate, {"completed": True})
        for gate in (f"D{i:02}" for i in range(1, 12)):
            self.add(
                gate,
                {
                    "trajectories": 1500,
                    "steps": 576000,
                    "checks": {"quality": True},
                    "oracle_visible_to_training": False,
                },
            )
        for gate in (f"C{i}" for i in range(1, 10)):
            self.add(gate, {"passed": True, "measurements": {"gap": 0.12, "bounded": True}})
        for gate in (f"S{i}" for i in range(5)):
            self.add(gate, {"completed": True})

        l1_runs = self.add_runs("l1", "discounted_linucb", "strong_simple", 6336000, 0.02)
        l1 = {
            "candidate": "discounted_linucb",
            "baseline": "strong_simple",
            "model_seeds": SEEDS,
            "candidates": ["discounted_linucb", "strong_simple"],
            "steps": 6336000,
            "validation_rounds_used": 1,
            "three_fusions_delivered": True,
            "best_candidate": "discounted_linucb",
            "runs": l1_runs,
        }
        l1["provenance"] = self.provenance([self.root / "artifacts/l1/discounted_linucb-1101.json"])
        self.add("L1", l1)

        l2_runs = self.add_runs("l2", "tiny_mlp_residual", "discounted_linucb", 1584000, 0.07)
        l2 = {
            "candidate": "tiny_mlp_residual",
            "baseline": "discounted_linucb",
            "model_seeds": SEEDS,
            "candidates": ["discounted_linucb", "tiny_mlp_residual"],
            "steps": 1584000,
            "validation_rounds_used": 1,
            "runs": l2_runs,
        }
        l2["provenance"] = self.provenance([self.root / "artifacts/l2/tiny_mlp_residual-1101.json"])
        model = self.root / "artifacts/l2/model.json"
        write_json(model, {"candidate": "tiny_mlp_residual", "parameters": [0.1, 0.2]})
        l2["model_artifact"] = "artifacts/l2/model.json"
        l2["model_sha256"] = sha(model)
        l2["product_api_available"] = True
        computed = checker.recompute(l2, "L2", self.root, set(FAMILIES))
        for key in ("relative_gain", "seed_wins", "ci_low", "ci_high"):
            l2[key] = computed[key]
        self.add("L2", l2)

        l3_runs = self.add_runs("l3", "transformer_t3", "discounted_linucb", 1584000, -0.01)
        l3 = {
            "candidate": "transformer_t3",
            "baseline": "discounted_linucb",
            "model_seeds": SEEDS,
            "candidates": ["discounted_linucb", "transformer_t3"],
            "steps": 1584000,
            "validation_rounds_used": 1,
            "executed": True,
            "promoted": False,
            "runs": l3_runs,
            "experiments": {
                name: {"runs": 5, "result": "negative" if name.startswith("t") else "positive"}
                for name in (
                    "t0",
                    "t1",
                    "t2",
                    "t3",
                    "multi_objective",
                    "self_supervised",
                    "capacity",
                    "continual_learning",
                )
            },
        }
        l3["provenance"] = self.provenance([self.root / "artifacts/l3/transformer_t3-1101.json"])
        self.add("L3", l3)

        freeze = self.root / "evidence" / "S5-freeze.json"
        write_json(freeze, {"schema": "rillml-intelligence-freeze-v1", "holdout_started": False})
        self.add(
            "S5",
            {
                "frozen": True,
                "freeze_sha256": sha(freeze),
                "freeze_artifact": "evidence/S5-freeze.json",
                "holdout_started": False,
            },
        )
        self.add(
            "INDEPENDENT",
            {
                "access_count": 1,
                "executor_independent": True,
                "seed_commitment_sha256": "b" * 64,
                "candidate_freeze_sha256": sha(freeze),
            },
        )
        self.add("REAL_CONFIRM", {"real_environment": True, "tasks": 20, "synthetic_data": False})
        self.add(
            "PRODUCT_PREFLIGHT",
            {
                "behavior_related_tests_passed": True,
                "instances": 100,
                "state_lifecycle_passed": True,
                "feedback_attack_passed": True,
            },
        )
        for gate in ("S6", "CLOSURE"):
            self.add(gate, {"source_sha": "d" * 40, "workflow_sha": "e" * 40, "version": "1.10.0"})
        for gate in ("PREPARE", "PUBLISH"):
            self.add(
                gate,
                {
                    "source_sha": "d" * 40,
                    "workflow_sha": "e" * 40,
                    "version": "1.10.0",
                    "approvals": [{"approval_id": "a1"}, {"approval_id": "a2"}],
                },
            )
        self.add(
            "PUBLIC",
            {
                "source_sha": "d" * 40,
                "workflow_sha": "e" * 40,
                "version": "1.10.0",
                "assets": [{"name": "asset", "sha256": "f" * 64, "redownload_verified": True}],
            },
        )
        return self.records


def build(root: Path) -> list[dict]:
    return Fixture(root).build()


class CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def assert_fails(self, records: list[dict], needle: str, mode: str = "post") -> None:
        errors = checker.check(self.root, records, mode)
        self.assertTrue(errors, "checker must fail closed")
        self.assertTrue(
            any(needle in error for error in errors),
            f"expected {needle!r} in {errors}",
        )

    def record(self, records: list[dict], gate: str) -> dict:
        return next(item for item in records if item["id"] == gate)

    def rewrite(self, records: list[dict], gate: str, evidence: dict) -> None:
        record = self.record(records, gate)
        path = self.root / record["path"]
        write_json(path, evidence)
        record["evidence"] = evidence
        record["sha256"] = sha(path)

    def test_valid_post_manifest_passes(self) -> None:
        records = build(self.root)
        self.assertEqual(checker.check(self.root, records, "post"), [])

    def test_valid_pre_manifest_passes_without_post_gates(self) -> None:
        records = [item for item in build(self.root) if item["id"] not in checker.REQUIRED_POST]
        self.assertEqual(checker.check(self.root, records, "pre"), [])

    def test_research_mode_accepts_failed_and_blocked_records(self) -> None:
        records = [
            item
            for item in build(self.root)
            if item["id"] in checker.REQUIRED_RESEARCH
        ]
        for gate in ("L2", "C7"):
            record = self.record(records, gate)
            self.rewrite(records, gate, {"blocker": f"{gate} experiment regressed"})
            record["status"] = "FAIL"
        self.assertEqual(checker.check(self.root, records, "research"), [])

    def test_research_mode_does_not_require_later_stages(self) -> None:
        records = [item for item in build(self.root) if item["id"] in checker.REQUIRED_RESEARCH]
        self.assertEqual(checker.check(self.root, records, "research"), [])

    def test_research_mode_rejects_unknown_gate(self) -> None:
        records = [item for item in build(self.root) if item["id"] in checker.REQUIRED_RESEARCH]
        extra = dict(records[0])
        extra["id"] = "X99"
        records.append(extra)
        self.assert_fails(records, "unregistered gate id", mode="research")

    def test_missing_gate(self) -> None:
        records = [item for item in build(self.root) if item["id"] != "C7"]
        self.assert_fails(records, "missing gates")

    def test_duplicate_gate(self) -> None:
        records = build(self.root)
        records.append(dict(records[0]))
        self.assert_fails(records, "duplicate gate id")

    def test_empty_evidence(self) -> None:
        records = build(self.root)
        (self.root / "evidence" / "S1.json").write_text("   \n", encoding="utf-8")
        self.assert_fails(records, "empty evidence")

    def test_digest_mismatch(self) -> None:
        records = build(self.root)
        (self.root / "evidence" / "D03.json").write_text(json.dumps({"tampered": True}), encoding="utf-8")
        self.assert_fails(records, "digest mismatch")

    def test_path_outside_root(self) -> None:
        records = build(self.root)
        outside = Path(self.tmp.name).parent / "outside-evidence.json"
        outside.write_text("{}", encoding="utf-8")
        records[0]["path"] = str(outside)
        self.assert_fails(records, "outside repository root")

    def test_reused_evidence(self) -> None:
        records = build(self.root)
        target = self.record(records, "C2")
        target["path"] = "evidence/C1.json"
        target["sha256"] = sha(self.root / "evidence/C1.json")
        self.assert_fails(records, "reused")

    def test_failed_status_in_pre_mode(self) -> None:
        records = build(self.root)
        self.record(records, "D05")["status"] = "FAIL"
        self.assert_fails(records, "not PASS", mode="pre")

    def test_nan_rejected(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "C2")["evidence"]
        evidence["measurements"]["gap"] = float("nan")
        self.rewrite(records, "C2", evidence)
        # json.dumps writes NaN which json.loads accepts; the checker must not.
        self.assert_fails(records, "non-finite")

    def test_pseudo_boolean_rejected(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L1")["evidence"]
        evidence["three_fusions_delivered"] = "true"
        self.rewrite(records, "L1", evidence)
        self.assert_fails(records, "pseudo-booleans")

    def test_stale_protocol_rejected(self) -> None:
        records = build(self.root)
        errors = checker.check(self.root, records, "post", protocol_sha256="f" * 64)
        self.assertTrue(any("stale evidence" in error for error in errors), errors)

    def test_duplicate_seed_rejected(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L2")["evidence"]
        duplicate = dict(evidence["runs"][1])
        duplicate["path"] = evidence["runs"][0]["path"]
        duplicate["sha256"] = evidence["runs"][0]["sha256"]
        evidence["runs"][1] = duplicate
        self.rewrite(records, "L2", evidence)
        self.assert_fails(records, "duplicate candidate/seed")

    def test_missing_run_artifact_rejected(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L2")["evidence"]
        evidence["runs"][0]["path"] = "artifacts/l2/absent.json"
        self.rewrite(records, "L2", evidence)
        self.assert_fails(records, "file missing")

    def test_model_digest_swap_rejected(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L2")["evidence"]
        evidence["model_sha256"] = "0" * 64
        self.rewrite(records, "L2", evidence)
        self.assert_fails(records, "model digest")

    def test_reported_gain_must_match_recomputation(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L2")["evidence"]
        evidence["relative_gain"] = evidence["relative_gain"] + 0.01
        self.rewrite(records, "L2", evidence)
        self.assert_fails(records, "does not match recomputed")

    def test_l2_gain_below_threshold(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L2")["evidence"]
        evidence["relative_gain"] = 0.01
        self.rewrite(records, "L2", evidence)
        self.assert_fails(records, "relative_gain")

    def test_holdout_accessed_twice(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "INDEPENDENT")["evidence"]
        evidence["access_count"] = 2
        self.rewrite(records, "INDEPENDENT", evidence)
        self.assert_fails(records, "more than once")

    def test_holdout_executor_not_independent(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "INDEPENDENT")["evidence"]
        evidence["executor_independent"] = False
        self.rewrite(records, "INDEPENDENT", evidence)
        self.assert_fails(records, "not independent")

    def test_required_gate_cannot_be_blocked_in_pre_mode(self) -> None:
        records = build(self.root)
        record = self.record(records, "D05")
        self.rewrite(records, "D05", {"blocker": "no environment"})
        record["status"] = "BLOCKED"
        self.assert_fails(records, "not PASS", mode="pre")

    def test_blocked_independent_allowed_in_research_but_not_pre(self) -> None:
        records = build(self.root)
        record = self.record(records, "INDEPENDENT")
        self.rewrite(records, "INDEPENDENT", {"blocker": "no independent executor"})
        record["status"] = "BLOCKED"
        research = [
            item for item in records if item["id"] in checker.REQUIRED_RESEARCH
        ] + [item for item in records if item["id"] == "INDEPENDENT"]
        self.assertEqual(checker.check(self.root, research, "research"), [])
        self.assert_fails(records, "not PASS", mode="pre")

    def test_pre_accepts_deferred_release_gates(self) -> None:
        records = build(self.root)
        for gate in ("S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"):
            record = self.record(records, gate)
            self.rewrite(records, gate, {"blocker": f"{gate} pending the release"})
            record["status"] = "NOT_RUN" if gate == "CLOSURE" else "BLOCKED"
        self.assertEqual(checker.check(self.root, records, "pre"), [])

    def test_pre_rejects_deferred_release_gate_without_reason(self) -> None:
        records = build(self.root)
        record = self.record(records, "PREPARE")
        self.rewrite(records, "PREPARE", {"pending": True})
        record["status"] = "BLOCKED"
        self.assert_fails(records, "must name a blocker/reason", mode="pre")

    def test_pre_rejects_failed_release_gate(self) -> None:
        records = build(self.root)
        record = self.record(records, "PUBLISH")
        self.rewrite(records, "PUBLISH", {"blocker": "upload rejected"})
        record["status"] = "FAIL"
        self.assert_fails(records, "not PASS", mode="pre")

    def test_post_requires_release_gates_to_pass(self) -> None:
        records = build(self.root)
        record = self.record(records, "PUBLIC")
        self.rewrite(records, "PUBLIC", {"blocker": "not published"})
        record["status"] = "BLOCKED"
        self.assert_fails(records, "not PASS", mode="post")

    def test_missing_lifecycle_evidence(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "PRODUCT_PREFLIGHT")["evidence"]
        evidence.pop("state_lifecycle_passed")
        self.rewrite(records, "PRODUCT_PREFLIGHT", evidence)
        self.assert_fails(records, "state_lifecycle_passed")

    def test_oracle_visible_to_training(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "D04")["evidence"]
        evidence["oracle_visible_to_training"] = True
        self.rewrite(records, "D04", evidence)
        self.assert_fails(records, "oracle_visible_to_training=false")

    def test_validation_rounds_exceeded(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L1")["evidence"]
        evidence["validation_rounds_used"] = 3
        self.rewrite(records, "L1", evidence)
        self.assert_fails(records, "two Validation rounds")

    def test_release_requires_two_approvals(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "PREPARE")["evidence"]
        evidence["approvals"] = [{"approval_id": "a1"}]
        self.rewrite(records, "PREPARE", evidence)
        self.assert_fails(records, "two protected approvals")

    def test_l3_requires_every_sub_experiment(self) -> None:
        records = build(self.root)
        evidence = self.record(records, "L3")["evidence"]
        evidence["experiments"].pop("continual_learning")
        self.rewrite(records, "L3", evidence)
        self.assert_fails(records, "continual experiments missing")

    def test_recomputation_matches_hand_calculation(self) -> None:
        fixture = Fixture(self.root)
        runs = fixture.add_runs("calc", "candidate", "baseline", 1584000, 0.10)
        evidence = {
            "candidate": "candidate",
            "baseline": "baseline",
            "runs": runs,
        }
        computed = checker.recompute(evidence, "L2", self.root, set(FAMILIES))
        self.assertAlmostEqual(computed["relative_gain"], 0.10, places=4)
        self.assertEqual(computed["seed_wins"], 5)
        self.assertGreater(computed["ci_low"], 0.0)


class ContentDigestTest(unittest.TestCase):
    """One commit must hash identically on Windows (CRLF) and on POSIX (LF)."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary.name)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def payload(self, name: str, body: bytes) -> Path:
        path = self.root / name
        path.write_bytes(body)
        return path

    def test_crlf_and_lf_text_hash_equal(self) -> None:
        lf = self.payload("lf.json", b'{"record": 1}\n')
        crlf = self.payload("crlf.json", b'{"record": 1}\r\n')
        self.assertEqual(checker.digest(lf), checker.digest(crlf))

    def test_lone_cr_is_folded(self) -> None:
        cr = self.payload("cr.json", b"line\rnext")
        lf = self.payload("lf2.json", b"line\nnext")
        self.assertEqual(checker.digest(cr), checker.digest(lf))

    def test_binary_payload_stays_byte_exact(self) -> None:
        a = self.payload("a.bin", b"\x00\x01\r\n\xff")
        b = self.payload("b.bin", b"\x00\x01\n\xff")
        self.assertNotEqual(
            checker.digest(a), checker.digest(b), "binary bytes must not be folded"
        )

    def test_model_pin_uses_raw_bytes(self) -> None:
        # `--model-sha256` pins the file on disk, so that path must stay raw even
        # though the same JSON also has a normalized evidence digest.
        model = self.payload("model.json", b'{"schemaVersion": 2}\r\n')
        self.assertEqual(
            checker.raw_digest(model),
            content_digest.raw(model.read_bytes()),
        )
        self.assertNotEqual(checker.raw_digest(model), checker.digest(model))


if __name__ == "__main__":
    unittest.main()
