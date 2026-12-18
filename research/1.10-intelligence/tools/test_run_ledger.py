"""Regressions for the append-only run ledger and the dev2 development record.

The ledger replaces "infer the round from a file that exists": a run only counts
when a successful ledger record binds its digest, rounds are read from the
ledger, duplicate successes are refused and existing records are never
rewritten. The dev2 record keeps the v1.6 development round separate from the
historical 6.336M formal record.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
TOOLS = Path(__file__).resolve().parent.parent / "tools"
import sys

sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

import build_evidence as builder  # noqa: E402
import content_digest  # noqa: E402
import check_evidence as checker  # noqa: E402

PROTOCOL = Path(__file__).resolve().parent.parent / "protocol" / "protocol-dev-v16.json"
SEEDS = [1101, 2202, 3303, 4404, 5505]
SCREENING = list(builder.DEV2_SCREENING)
CAPACITY = list(builder.DEV2_CAPACITY)
GENERATOR = "c" * 64


def sha(path: Path) -> str:
    return content_digest.file(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record(
    experiment: str,
    candidate: str,
    seed: int,
    artifact: Path,
    protocol_sha: str,
    budget: int = 1_584_000,
    saw_results: bool = False,
    retry_of: str | None = None,
    outcome: str = "SUCCESS",
) -> dict:
    return {
        "experiment_id": experiment,
        "round": 1,
        "candidate": candidate,
        "data_version": builder.DEV2_DATA_VERSION,
        "generator_sha256": GENERATOR,
        "protocol_sha256": protocol_sha,
        "model_seed": seed,
        "purpose": builder.DEV2_PURPOSE,
        "budget": budget,
        "started_at": "2026-12-18T00:00:00Z",
        "finished_at": "2026-12-18T00:01:00Z",
        "saw_results": saw_results,
        "retry_of": retry_of,
        "artifact_sha256": sha(artifact) if artifact.is_file() else "",
        "outcome": outcome,
    }


class LedgerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.ledger = builder.ledger_path(self.artifacts)
        self.artifact = self.artifacts / "run.json"
        write_json(self.artifact, {"schema": "rillml-intelligence-run-v1"})

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_round_trip_and_round_from_ledger(self) -> None:
        self.assertEqual(builder.ledger_round(self.ledger, builder.DEV2_PURPOSE), 1)
        entry = record("dev2/a", "tiny_mlp_residual", 1101, self.artifact, "a" * 64)
        entries = builder.append_ledger(self.ledger, entry)
        self.assertEqual(len(entries), 1)
        self.assertEqual(builder.ledger_round(self.ledger, builder.DEV2_PURPOSE), 1)
        self.assertEqual(builder.read_ledger(self.ledger)[0]["experiment_id"], "dev2/a")
        summary = builder.ledger_summary(self.ledger)
        self.assertEqual((summary["entries"], summary["successful"], summary["failed"]), (1, 1, 0))

    def test_duplicate_success_is_refused_and_history_is_kept(self) -> None:
        entry = record("dev2/a", "tiny_mlp_residual", 1101, self.artifact, "a" * 64)
        builder.append_ledger(self.ledger, entry)
        before = self.ledger.read_bytes()
        with self.assertRaises(builder.LedgerError):
            builder.append_ledger(self.ledger, dict(entry))
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_failed_run_then_declared_retry_is_allowed(self) -> None:
        failed = record(
            "dev2/a",
            "tiny_mlp_residual",
            1101,
            self.artifact,
            "a" * 64,
            outcome="FAILED",
        )
        failed["artifact_sha256"] = ""
        failed["finished_at"] = ""
        builder.append_ledger(self.ledger, failed)
        retry = record(
            "dev2/a#2", "tiny_mlp_residual", 1101, self.artifact, "a" * 64, retry_of="dev2/a"
        )
        builder.append_ledger(self.ledger, retry)
        summary = builder.ledger_summary(self.ledger)
        self.assertEqual((summary["successful"], summary["failed"]), (1, 1))

    def test_truncated_or_edited_ledger_is_rejected(self) -> None:
        entry = record("dev2/a", "tiny_mlp_residual", 1101, self.artifact, "a" * 64)
        builder.append_ledger(self.ledger, entry)
        self.ledger.write_bytes(self.ledger.read_bytes().rstrip(b"\n"))
        with self.assertRaises(builder.LedgerError):
            builder.read_ledger(self.ledger)
        self.ledger.write_text("not json\n", encoding="utf-8")
        with self.assertRaises(builder.LedgerError):
            builder.read_ledger(self.ledger)

    def test_missing_fields_and_bad_digests_are_refused(self) -> None:
        entry = record("dev2/a", "tiny_mlp_residual", 1101, self.artifact, "a" * 64)
        for patch in ({"experiment_id": ""}, {"round": 0}, {"artifact_sha256": "short"}, {"saw_results": "true"}, {"outcome": "MAYBE"}):
            broken = dict(entry, **patch)
            with self.assertRaises(builder.LedgerError, msg=patch):
                builder.append_ledger(self.ledger, broken)
        self.assertEqual(builder.read_ledger(self.ledger), [])


class Dev2RecordTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.artifacts = self.repo / "artifacts"
        protocols = self.repo / "research" / "1.10-intelligence" / "protocol"
        protocols.mkdir(parents=True)
        shutil.copy(PROTOCOL, protocols / "protocol-dev-v16.json")
        self.protocol = protocols / "protocol-dev-v16.json"
        self.protocol_sha = sha(self.protocol)
        self.paths = builder.dev2_paths(self.artifacts)
        write_json(
            self.paths["corpus"] / "dev2" / "manifest-dev2.json",
            {"schema": "corpus-manifest", "generator_source_sha256": GENERATOR},
        )
        self.ledger = builder.ledger_path(self.artifacts)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def add_run(self, directory: Path, candidate: str, seed: int, split: str, steps: int) -> Path:
        path = directory / f"{candidate}-{seed}.json"
        write_json(
            path,
            {
                "schema": "rillml-intelligence-run-v1",
                "stage": stage_for(split),
                "split": split,
                "candidate": candidate,
                "model_seed": seed,
                "steps": steps,
                "families": [
                    {"family": family, "blocks": [0.5, 0.51, 0.52]} for family in ("D02", "D03")
                ],
            },
        )
        return path

    def add_analysis(self, screening: dict[str, float]) -> None:
        summaries = {
            name: {"relative_delta": gain, "seed_wins": 5, "relative_ci_low": 0.01}
            for name, gain in screening.items()
        }
        write_json(self.paths["analysis"] / "analysis-dev2-neural.json", {"summaries": summaries})

    def register(self, experiment: str, candidate: str, seed: int, artifact: Path, **extra) -> None:
        builder.append_ledger(
            self.ledger, record(experiment, candidate, seed, artifact, self.protocol_sha, **extra)
        )

    def screening_round(self) -> None:
        for name in SCREENING:
            for seed in SEEDS:
                path = self.add_run(self.paths["screening"], name, seed, "dev2", 1_584_000)
                self.register(f"dev2/screening/{name}/{seed}", name, seed, path)
        for name in CAPACITY:
            for seed in SEEDS:
                path = self.add_run(self.paths["capacity"], name, seed, "dev2", 1_584_000)
                self.register(f"dev2/capacity/{name}/{seed}", name, seed, path)
        self.add_analysis(
            {
                name: (0.07 if name == "tiny_mlp_residual" else 0.02)
                for name in SCREENING + CAPACITY
            }
        )

    def validation_round(self, selected: str) -> None:
        for seed in SEEDS:
            checkpoint = self.paths["models"] / f"{selected}-{seed}.json"
            write_json(checkpoint, {"candidate": selected, "model_seed": seed, "state": [0.1]})
            path = self.add_run(self.paths["finalist"], selected, seed, "dev2-validation", 1_267_200)
            self.register(
                f"dev2/validation/{selected}/{seed}",
                selected,
                seed,
                path,
                budget=1_267_200,
                saw_results=True,
            )
            for baseline in ("strong_simple", "discounted_linucb"):
                base = self.add_run(self.paths["finalist"], baseline, seed, "dev2-validation", 1_267_200)
                self.register(
                    f"dev2/validation/{baseline}/{seed}",
                    baseline,
                    seed,
                    base,
                    budget=1_267_200,
                    saw_results=True,
                )
        write_json(
            self.paths["models"] / f"{selected}-final-{SEEDS[0]}.export.json",
            {"schema": "rillml-intelligence-residual-export-v1"},
        )

    def build_complete_round(self) -> None:
        self.screening_round()
        self.validation_round("tiny_mlp_residual")
        # Data-quality reports, capacity analysis and the runtime diagnostic
        # export are part of a complete dev2 record.
        write_json(self.paths["corpus"] / "quality-dev2.json", {"passed": True, "families": []})
        write_json(
            self.paths["corpus"] / "quality-dev2-validation.json",
            {"passed": True, "families": []},
        )
        write_json(
            self.paths["analysis"] / "analysis-dev2-capacity.json",
            {
                "summaries": {
                    name: {
                        "relative_delta": 0.02,
                        "seed_wins": 5,
                        "seed_total": 5,
                        "relative_ci_low": 0.01,
                        "resource": {"decision_p95_us": 10.0, "learn_p95_us": 5.0},
                    }
                    for name in CAPACITY
                }
            },
        )
        export = self.paths["exports"] / "tiny_mlp_residual-1101.export.json"
        write_json(export, {"schema": "rillml-intelligence-residual-export-v1"})
        write_json(
            self.paths["exports"] / "tiny_mlp_residual-1101.conformance.json",
            {"decisions": []},
        )
        write_json(
            self.paths["root"] / "preflight-export.json",
            {
                "lifecycle": {"exported_model_loaded": True, "passed": True},
                "resources": {"passed": True, "results": []},
            },
        )

    def test_selection_is_frozen_before_the_validation_round(self) -> None:
        self.screening_round()
        result = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue((self.paths["freeze"] / "selection.json").is_file())
        self.assertEqual(result["selection"]["selected"], "tiny_mlp_residual")
        self.assertEqual(result["validation_rounds_used"], 0)
        self.assertIn("freeze list not written", result["blocker"])
        self.assertFalse(result["holdout_contacted"])

    def test_rebuild_keeps_the_same_decision(self) -> None:
        self.build_complete_round()
        first = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        second = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        self.assertEqual(first["status"], "PASS", first.get("blocker"))
        self.assertEqual(second["status"], "PASS", second.get("blocker"))
        self.assertEqual(first["freeze_list"]["sha256"], second["freeze_list"]["sha256"])
        self.assertEqual(first["selection"]["selected"], second["selection"]["selected"])

    def test_unregistered_artifacts_are_not_evidence(self) -> None:
        for name in SCREENING:
            for seed in SEEDS:
                self.add_run(self.paths["screening"], name, seed, "dev2", 1_584_000)
        self.add_analysis({name: 0.02 for name in SCREENING})
        result = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(len(result["unregistered"]), len(SCREENING) * len(SEEDS))
        self.assertIn("no candidate met the pre-registered selection rule", result["blocker"])

    def test_wrong_split_or_budget_is_rejected(self) -> None:
        for name in SCREENING:
            for seed in SEEDS:
                path = self.add_run(self.paths["screening"], name, seed, "train", 6_336_000)
                self.register(f"dev2/screening/{name}/{seed}", name, seed, path)
        result = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(any("no dev2 run" in item for item in result["blocker"].split("; ")))

    def test_complete_round_passes_and_separates_history(self) -> None:
        self.build_complete_round()
        result = builder.build_dev2(self.artifacts, self.repo, self.protocol)
        self.assertEqual(result["status"], "PASS", result.get("blocker"))
        self.assertEqual(result["data_version"], "dev2")
        self.assertEqual(result["round"], 1)
        self.assertTrue(result["historical"]["recomputed"] is False)
        self.assertEqual(result["historical"]["train_interactions"], 6_336_000)
        self.assertFalse(result["holdout_contacted"])
        self.assertEqual(result["selection"]["selected"], "tiny_mlp_residual")
        freeze = result["freeze_list"]
        self.assertEqual(freeze["sha256"], sha(self.paths["freeze"] / "freeze-list.json"))
        freeze_payload = json.loads((self.paths["freeze"] / "freeze-list.json").read_text(encoding="utf-8"))
        self.assertEqual(set(freeze_payload["checkpoints"]), {str(seed) for seed in SEEDS})
        self.assertEqual(result["validation_rounds_used"], 1)

    def test_generated_manifest_passes_the_dev2_checker(self) -> None:
        self.build_complete_round()
        builder.main_dev2(self.artifacts, self.repo, self.protocol)
        evidence = self.repo / "research" / "1.10-intelligence" / "evidence" / "dev2"
        manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
        errors = checker.check(
            evidence,
            manifest,
            "dev2",
            repo_root=self.repo,
            protocol_sha256=self.protocol_sha,
        )
        self.assertEqual(errors, [])
        record_ = manifest[0]
        self.assertEqual(record_["id"], "DEV2")
        self.assertEqual(record_["status"], "PASS")

    def test_checker_rejects_a_stale_or_historical_record(self) -> None:
        self.build_complete_round()
        builder.main_dev2(self.artifacts, self.repo, self.protocol)
        evidence = self.repo / "research" / "1.10-intelligence" / "evidence" / "dev2"
        manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
        stale = checker.check(evidence, manifest, "dev2", repo_root=self.repo, protocol_sha256="f" * 64)
        self.assertTrue(any("stale evidence" in error for error in stale), stale)
        record_ = json.loads((evidence / "DEV2.json").read_text(encoding="utf-8"))
        record_["data_version"] = "v1.2"
        (evidence / "DEV2.json").write_text(json.dumps(record_, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest = [
            {
                "id": "DEV2",
                "status": "PASS",
                "path": "DEV2.json",
                "sha256": sha(evidence / "DEV2.json"),
                "evidence": record_,
            }
        ]
        errors = checker.check(evidence, manifest, "dev2", repo_root=self.repo)
        self.assertTrue(any("dev2 data version" in error for error in errors), errors)


def stage_for(split: str) -> str:
    return "dev2-validation" if split == "dev2-validation" else "dev2-screening"


if __name__ == "__main__":
    unittest.main()
