"""Adversarial tests for the Validation report/evidence aggregator.

These tests use tiny synthetic JSON and ZIP fixtures only.  They never invoke
the Rust trainer or evaluator, and never read private Validation corpora.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
DRIVER_PATH = ROOT / "tools" / "rillml-validation-driver.py"
SPEC = importlib.util.spec_from_file_location("rillml_validation_driver", DRIVER_PATH)
driver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = driver
SPEC.loader.exec_module(driver)

SEEDS = list(range(1001, 1006))
SOURCE_SHA = "e" * 40
DIRTY_PATCH_SHA = "d" * 64


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Fixture:
    def __init__(self, root: Path):
        self.root = root
        self.reports = root / "reports"
        self.reports.mkdir()
        self.assets = root / "assets"
        self.assets.mkdir()
        self.inputs = root / "inputs"
        self.inputs.mkdir()
        self.validation_input = root / "validation.jsonl"
        self.validation_input.write_text("".join(
            json.dumps({"scenario": index}) + "\n" for index in range(50)))
        self.manifest = root / "validation-manifest.json"
        self.manifest_doc = {
            "schema": "fresh-evaluation-v6",
            "kind": "validation",
            "seed_domains": {"validation": SEEDS},
            "files": {"validation.jsonl": {
                "rows": 50,
                "bytes": self.validation_input.stat().st_size,
                "sha256": digest(self.validation_input.read_bytes()),
            }},
        }
        self.write(self.manifest, self.manifest_doc)
        self.manifest_sha = digest(self.manifest.read_bytes())
        self.prereg = root / "preregistration.json"
        self.write(self.prereg, {
            "schema": "test-preregistration",
            "validationSeeds": SEEDS,
            "optimization_budget": {"maximum_total_rounds": 3},
        })
        self.binary = self.assets / "rill-adaptive"
        self.binary.write_bytes(b"synthetic-binary")
        self.protocol = self.assets / "protocol.json"
        self.write(self.protocol, {"domain": "validation", "allow_probes": False})
        self.source = root / "source-identity.json"
        self.write(self.source, {
            "sourceSha": SOURCE_SHA,
            "head": SOURCE_SHA,
            "sourceDirty": True,
            "claimedCleanCommit": False,
            "sourceDirtyPatchSha256": DIRTY_PATCH_SHA,
        })
        self.frozen = root / "frozen-candidates.json"
        self.frozen_doc = {
            "schema": "rillml-validation-candidate-freeze-v1",
            "manifestSha256": self.manifest_sha,
            "candidates": {},
        }
        self.index = {
            "schema": "rillml-validation-evidence-index-v1",
            "round": "round1",
            "manifestSha256": self.manifest_sha,
            "preregistration": str(self.prereg),
            "frozenCandidates": str(self.frozen),
            "validationManifest": str(self.manifest),
            "validationInput": str(self.validation_input),
            "binary": str(self.binary),
            "protocol": str(self.protocol),
            "sourceIdentity": str(self.source),
            "candidates": {},
        }
        for name in ("teacher", "paired"):
            self.add_candidate(name)

    @staticmethod
    def write(path: Path, value) -> str:
        raw = json.dumps(value, indent=2).encode() + b"\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return digest(raw)

    @staticmethod
    def seed_row(scene_offset: int = 0) -> dict:
        scenes = 10
        selected = 8 + (scene_offset % 2)
        return {
            "scenes": scenes,
            "multi_count": 2,
            "selected_count": selected,
            "mean_regret": 0.1,
            "mean_utility": 0.2,
            "multi_regret": 0.05,
            "coverage": selected / scenes,
            "rejections": scenes - selected,
            "admission_violations": 0,
            "sla_timeouts": 0,
            "no_legal": 1,
            "all_legal_negative": 1,
            "identity_probe": {"changed": 0, "invalid": 0, "scenes": scenes},
        }

    def add_candidate(self, name: str) -> None:
        directory = self.assets / name
        directory.mkdir()
        training_input = self.inputs / f"{name}.jsonl"
        rows = [
            {"source": "agent_authored", "weight": 1.0},
            {"source": "teacher_derived", "weight": 2.0},
        ]
        training_input.write_text("".join(json.dumps(row) + "\n" for row in rows))
        input_sha = digest(training_input.read_bytes())

        state = directory / "student-state.json"
        state.write_bytes(json.dumps({"learningUpdates": 2}).encode())
        state_sha = digest(state.read_bytes())
        configuration = directory / "configuration.json"
        config_doc = {"featureCount": 24, "residualHeuristic": True}
        config_sha = self.write(configuration, config_doc)
        initial = directory / "initial-evidence.json"
        initial_sha = self.write(initial, {
            "model_identity": "rillml.dev.routing:test",
            "learning_updates": 2,
        })

        training_manifest = directory / "training-manifest.json"
        tm_doc = {
            "schema": "rillml-training-manifest-v1",
            "label": f"round1-{name}",
            "sourceSha": SOURCE_SHA,
            "sourceDirty": True,
            "coldStart": False,
            "featureCount": 24,
            "learningUpdates": 2,
            "initialLearningUpdates": 0,
            "epochs": 1,
            "stateSha256": state_sha,
            "restore": {
                "validated": True,
                "semanticallyIdentical": True,
                "stateSha256": state_sha,
                "learningUpdates": 2,
            },
            "inputTotals": {
                "rows": 2, "records": 2, "bytes": training_input.stat().st_size,
                "epochs": 1, "sampleUpdates": 2,
            },
            "inputs": [{
                "sha256": input_sha,
                "rows": 2,
                "records": 2,
                "bytes": training_input.stat().st_size,
                "sources": {"agent_authored": 1, "teacher_derived": 1},
                "weightSum": 3.0,
            }],
            "optimizer": {
                "learningRate": 0.05, "l2": 0.0, "huberDelta": None,
                "adagrad": False, "residualHeuristic": True,
            },
            "parameters": {
                "epochs": 1, "learningRate": 0.05, "l2": 0.0,
                "huberDelta": None, "adagrad": False, "residualHeuristic": True,
            },
        }
        tm_sha = self.write(training_manifest, tm_doc)
        model_manifest = {
            "formatVersion": 1,
            "kind": "rillml-preview-model",
            "id": "rillml.dev.routing",
            "version": "test",
            "featureCount": 24,
            "modelStateSha256": state_sha,
            "trainingManifestSha256": tm_sha,
            "configurationSha256": config_sha,
        }
        model_manifest_bytes = json.dumps(model_manifest, indent=2).encode() + b"\n"
        pack = directory / "model.previewpack"
        with zipfile.ZipFile(pack, "w") as archive:
            archive.writestr("manifest.json", model_manifest_bytes)
            archive.writestr("learner-state.json", state.read_bytes())
            archive.writestr("checksums.json", json.dumps({"files": {
                "learner-state.json": state_sha,
                "manifest.json": digest(model_manifest_bytes),
            }}))

        command_dir = directory / "command"
        command_dir.mkdir()
        stdout = command_dir / "stdout.log"
        stderr = command_dir / "stderr.log"
        stdout.write_bytes(training_manifest.read_bytes())
        stderr.write_bytes(b"")
        execution = command_dir / "execution.json"
        self.write(execution, {
            "schema": "rillml-command-evidence-v1",
            "exitCode": 0,
            "stdoutSha256": digest(stdout.read_bytes()),
            "stderrSha256": digest(stderr.read_bytes()),
        })
        result = directory / "result.json"
        self.write(result, {
            "exitCode": 0,
            "trainingManifestSha256": tm_sha,
            "stateSha256": state_sha,
            "learningUpdates": 2,
            "restore": {
                "validated": True,
                "semanticallyIdentical": True,
                "stateSha256": state_sha,
            },
            "sourceIdentity": {
                "sourceSha": SOURCE_SHA,
                "sourceDirty": True,
                "sourceDirtyPatchSha256": DIRTY_PATCH_SHA,
            },
        })
        artifacts = {
            "binary_sha256": digest(self.binary.read_bytes()),
            "model_sha256": digest(pack.read_bytes()),
            "configuration_sha256": config_sha,
            "training_manifest_sha256": tm_sha,
            "protocol_sha256": digest(self.protocol.read_bytes()),
            "initial_state_sha256": initial_sha,
        }
        report = {
            "candidate": name,
            "round": "round1",
            "domain": "validation",
            "allow_probes": False,
            "qualification": "synthetic unit test",
            "manifest_sha256": self.manifest_sha,
            "artifact_hashes": artifacts,
            "report": {str(seed): self.seed_row(index)
                       for index, seed in enumerate(SEEDS)},
        }
        report_path = self.reports / f"{name}.json"
        self.write(report_path, report)
        setattr(self, f"original_{name}_report", copy.deepcopy(report))
        self.frozen_doc["candidates"][f"round1:{name}"] = copy.deepcopy(artifacts)
        self.write(self.frozen, self.frozen_doc)
        self.index["candidates"][name] = {
            "round": "round1",
            "report": str(report_path),
            "reportSha256": digest(report_path.read_bytes()),
            "trainingManifest": str(training_manifest),
            "configuration": str(configuration),
            "initialEvidence": str(initial),
            "studentState": str(state),
            "modelPack": str(pack),
            "modelManifest": str(directory / "model-manifest.json"),
            "result": str(result),
            "commandEvidence": str(execution),
            "inputs": [str(training_input)],
        }
        # Write the external model manifest after recording its path.
        (directory / "model-manifest.json").write_bytes(model_manifest_bytes)

    def write_index(self) -> Path:
        path = self.root / "evidence-index.json"
        self.write(path, self.index)
        return path

    def run_driver(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(DRIVER_PATH), *arguments],
            text=True, capture_output=True, check=False,
        )

    def aggregate(self, *extra: str):
        output = self.root / f"aggregate-{len(list(self.root.glob('aggregate-*.json')))}.json"
        return self.run_driver(
            "aggregate", "--report", str(self.reports), "--output", str(output), *extra)

    def verify(self, *extra: str):
        output = self.root / f"verified-{len(list(self.root.glob('verified-*.json')))}.json"
        return self.run_driver(
            "verify-comparison", "--index", str(self.write_index()),
            "--output", str(output), *extra)

    def report_doc(self, name: str = "teacher") -> dict:
        return json.loads((self.reports / f"{name}.json").read_text())

    def save_report(self, doc: dict, name: str = "teacher") -> None:
        self.write(self.reports / f"{name}.json", doc)

    def reset_teacher_report(self) -> None:
        self.save_report(copy.deepcopy(self.original_teacher_report), "teacher")

    def rebind_candidate_training(self, name: str, tm: dict) -> None:
        """Rebuild all downstream hashes after a deliberate manifest mutation."""
        evidence = self.index["candidates"][name]
        tm_path = Path(evidence["trainingManifest"])
        tm_sha = self.write(tm_path, tm)
        result_path = Path(evidence["result"])
        result = json.loads(result_path.read_text())
        result["trainingManifestSha256"] = tm_sha
        self.write(result_path, result)

        pack = Path(evidence["modelPack"])
        with zipfile.ZipFile(pack) as archive:
            files = {item: archive.read(item) for item in archive.namelist()}
        model = json.loads(files["manifest.json"])
        model["trainingManifestSha256"] = tm_sha
        model_bytes = json.dumps(model, indent=2).encode() + b"\n"
        files["manifest.json"] = model_bytes
        checksums = json.loads(files["checksums.json"])
        checksums["files"]["manifest.json"] = digest(model_bytes)
        files["checksums.json"] = json.dumps(checksums).encode()
        with zipfile.ZipFile(pack, "w") as archive:
            for item, data in files.items():
                archive.writestr(item, data)
        Path(evidence["modelManifest"]).write_bytes(model_bytes)

        report = self.report_doc(name)
        report["artifact_hashes"]["training_manifest_sha256"] = tm_sha
        report["artifact_hashes"]["model_sha256"] = digest(pack.read_bytes())
        self.save_report(report, name)
        self.index["candidates"][name]["reportSha256"] = digest(
            (self.reports / f"{name}.json").read_bytes())
        # Deliberately rebind even the test freeze table so arithmetic checks
        # beyond all hash gates are exercised.
        self.frozen_doc["candidates"][f"round1:{name}"] = copy.deepcopy(
            report["artifact_hashes"])
        self.write(self.frozen, self.frozen_doc)


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fixture = Fixture(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def assert_rejected(self, proc, fragment: str):
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn(fragment, proc.stderr)

    def test_complete_comparison_passes(self):
        proc = self.fixture.verify("--require-equal-sample-budget")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        output_path = Path(json.loads(proc.stdout)["output"])
        result = json.loads(output_path.read_text())
        self.assertEqual(result["result"],
                         "PASS_RECORDED_REPORT_TRAINING_INPUT_AND_ASSET_BYTES")
        self.assertEqual(len(result["candidates"]), 2)

    def test_aggregate_requires_and_checks_preregistered_seed_identity(self):
        proc = self.fixture.aggregate(
            "--preregistration", str(self.fixture.prereg),
            "--manifest", str(self.fixture.manifest),
            "--manifest-sha256", self.fixture.manifest_sha,
            "--input", str(self.fixture.validation_input), "--round", "round1")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        output = self.fixture.root / "aggregate-0.json"
        doc = json.loads(output.read_text())
        self.assertTrue(doc["comparison"]["preRegisteredSeedIdentityVerified"])
        self.assertTrue(doc["comparison"]["singleRoundVerified"])

    def test_missing_seed_rejected_even_without_preregistration(self):
        report = self.fixture.report_doc()
        del report["report"][str(SEEDS[-1])]
        self.fixture.save_report(report)
        self.assert_rejected(self.fixture.aggregate(), "expected 5 seed reports")

    def test_added_seed_with_swapped_identity_rejected(self):
        report = self.fixture.report_doc()
        del report["report"][str(SEEDS[0])]
        report["report"]["999999"] = self.fixture.seed_row()
        self.fixture.save_report(report)
        self.assert_rejected(
            self.fixture.aggregate("--preregistration", str(self.fixture.prereg)),
            "seed identity mismatch")

    def test_duplicate_candidate_name_rejected(self):
        teacher = self.fixture.report_doc("teacher")
        self.fixture.save_report(teacher, "zz-teacher-copy")
        self.assert_rejected(self.fixture.aggregate(), "duplicate candidate 'teacher'")

    def test_different_validation_manifest_rejected(self):
        paired = self.fixture.report_doc("paired")
        paired["manifest_sha256"] = "f" * 64
        self.fixture.save_report(paired, "paired")
        self.assert_rejected(self.fixture.aggregate(), "manifest")

    def test_manifest_byte_hash_mismatch_rejected(self):
        self.assert_rejected(
            self.fixture.aggregate("--manifest", str(self.fixture.manifest),
                                    "--manifest-sha256", "a" * 64),
            "Validation manifest bytes hash")

    def test_non_validation_domain_and_probe_rejected(self):
        report = self.fixture.report_doc()
        report["domain"] = "test"
        self.fixture.save_report(report)
        self.assert_rejected(self.fixture.aggregate(), "non-validation")

        self.fixture.reset_teacher_report()
        report = self.fixture.report_doc()
        report["allow_probes"] = True
        self.fixture.save_report(report)
        self.assert_rejected(self.fixture.aggregate(), "allow_probes=false")

    def test_admission_and_identity_negative_results_are_preserved(self):
        report = self.fixture.report_doc()
        first = report["report"][str(SEEDS[0])]
        first["admission_violations"] = 2
        first["identity_probe"]["changed"] = 1
        first["identity_probe"]["invalid"] = 3
        self.fixture.save_report(report)
        proc = self.fixture.aggregate()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        doc = json.loads((self.fixture.root / "aggregate-0.json").read_text())
        teacher = doc["candidates"]["teacher"]
        self.assertEqual(teacher["admissionViolations"], 2)
        self.assertEqual(teacher["identityProbeChanged"], 1)
        self.assertEqual(teacher["identityProbeInvalid"], 3)

    def test_strict_verification_rejects_qualification_failure(self):
        report = self.fixture.report_doc()
        report["report"][str(SEEDS[0])]["admission_violations"] = 1
        self.fixture.save_report(report)
        evidence = self.fixture.index["candidates"]["teacher"]
        evidence["reportSha256"] = digest((self.fixture.reports / "teacher.json").read_bytes())
        self.assert_rejected(self.fixture.verify(), "qualification failure")

    def test_zero_multi_seed_null_regret_does_not_poison_weighted_total(self):
        for name in ("teacher", "paired"):
            report = self.fixture.report_doc(name)
            first = report["report"][str(SEEDS[0])]
            first["multi_count"] = 0
            first["multi_regret"] = None
            self.fixture.save_report(report, name)
            evidence = self.fixture.index["candidates"][name]
            evidence["reportSha256"] = digest(
                (self.fixture.reports / f"{name}.json").read_bytes())
        proc = self.fixture.verify()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        output_path = Path(json.loads(proc.stdout)["output"])
        for name in ("teacher", "paired"):
            candidate = json.loads(output_path.read_text())["candidates"][name]
            self.assertEqual(candidate["multiCount"], 8)
            self.assertEqual(candidate["multiRegret"], 0.05)

    def test_mixed_rounds_rejected(self):
        paired = self.fixture.report_doc("paired")
        paired["round"] = "round2"
        self.fixture.save_report(paired, "paired")
        self.assert_rejected(self.fixture.aggregate(), "mixed")

    def test_shared_protocol_and_binary_mismatch_rejected(self):
        paired = self.fixture.report_doc("paired")
        paired["artifact_hashes"]["protocol_sha256"] = "a" * 64
        self.fixture.save_report(paired, "paired")
        self.assert_rejected(self.fixture.aggregate(), "shared protocol")

    def test_equal_budget_allows_different_target_bytes_but_not_identical_input_claim(self):
        paired = self.fixture.index["candidates"]["paired"]
        paired_input = Path(paired["inputs"][0])
        paired_input.write_text("".join(json.dumps({
            "source": "procedural_label_on_paired_input", "weight": weight,
        }) + "\n" for weight in (1.0, 2.0)))
        tm_path = Path(paired["trainingManifest"])
        tm = json.loads(tm_path.read_text())
        raw = paired_input.read_bytes()
        tm["inputs"][0].update(
            sha256=digest(raw), bytes=len(raw),
            sources={"procedural_label_on_paired_input": 2})
        tm["inputTotals"]["bytes"] = len(raw)
        self.fixture.rebind_candidate_training("paired", tm)
        self.fixture.index["comparisonKind"] = "equal-budget-pair"
        proc = self.fixture.verify()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        output = Path(json.loads(proc.stdout)["output"]).read_text()
        result = json.loads(output)
        self.assertTrue(result["equalOrderedInputRowsAndWeights"])
        self.assertFalse(result["identicalInputBytes"])

        proc = self.fixture.verify("--require-identical-input-bytes")
        self.assert_rejected(proc, "input byte identities differ")

    def test_frozen_round_identity_mismatch_rejected(self):
        self.fixture.frozen_doc["candidates"]["round2:teacher"] = (
            self.fixture.frozen_doc["candidates"].pop("round1:teacher"))
        self.fixture.write(self.fixture.frozen, self.fixture.frozen_doc)
        self.assert_rejected(self.fixture.verify(), "no complete frozen identity for round1:teacher")

    def test_pinned_report_sha_mismatch_rejected(self):
        self.fixture.index["candidates"]["teacher"]["reportSha256"] = "a" * 64
        self.assert_rejected(self.fixture.verify(), "teacher report SHA-256 mismatch")

    def test_asset_file_hash_mismatch_rejected(self):
        teacher = self.fixture.index["candidates"]["teacher"]
        Path(teacher["configuration"]).write_bytes(b'{"changed": true}\n')
        self.assert_rejected(self.fixture.verify(), "configuration SHA-256 mismatch")

    def test_pack_training_binding_mismatch_rejected(self):
        teacher = self.fixture.index["candidates"]["teacher"]
        pack = Path(teacher["modelPack"])
        with zipfile.ZipFile(pack) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        model = json.loads(files["manifest.json"])
        model["trainingManifestSha256"] = "a" * 64
        files["manifest.json"] = json.dumps(model).encode()
        with zipfile.ZipFile(pack, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        # The pack digest is intentionally stale too; either binding must reject.
        self.assert_rejected(self.fixture.verify(), "model pack SHA-256 mismatch")

    def test_actual_training_input_change_rejected(self):
        teacher = self.fixture.index["candidates"]["teacher"]
        Path(teacher["inputs"][0]).write_text('{"source":"changed","weight":9}\n')
        self.assert_rejected(self.fixture.verify(), "bytes/order mismatch")

    def test_forged_input_hash_and_totals_still_fail_row_count(self):
        teacher = self.fixture.index["candidates"]["teacher"]
        input_path = Path(teacher["inputs"][0])
        input_path.write_text('{"source":"agent_authored","weight":1}\n')
        raw = input_path.read_bytes()
        tm_path = Path(teacher["trainingManifest"])
        tm = json.loads(tm_path.read_text())
        tm["inputs"][0].update(sha256=digest(raw), rows=1, records=1, bytes=len(raw),
                               sources={"agent_authored": 1}, weightSum=1.0)
        tm["inputTotals"].update(rows=1, records=1, bytes=len(raw))
        # Deliberately leave sampleUpdates/learningUpdates at the old budget,
        # then rebind hashes so the row/update arithmetic itself is exercised.
        self.fixture.rebind_candidate_training("teacher", tm)
        self.assert_rejected(self.fixture.verify(), "learning updates !=")

    def test_learning_budget_mismatch_rejected(self):
        teacher = self.fixture.index["candidates"]["teacher"]
        tm_path = Path(teacher["trainingManifest"])
        tm = json.loads(tm_path.read_text())
        tm["epochs"] = 2
        tm["inputTotals"]["epochs"] = 2
        tm["parameters"]["epochs"] = 2
        self.fixture.rebind_candidate_training("teacher", tm)
        self.assert_rejected(self.fixture.verify(), "learning updates !=")

    def test_dirty_identity_cannot_claim_clean(self):
        source = json.loads(self.fixture.source.read_text())
        source["claimedCleanCommit"] = True
        self.fixture.write(self.fixture.source, source)
        self.assert_rejected(self.fixture.verify(), "claimedCleanCommit")

    def test_result_source_identity_clean_claim_and_patch_swap_rejected(self):
        result_path = Path(self.fixture.index["candidates"]["teacher"]["result"])
        original = json.loads(result_path.read_text())
        result = copy.deepcopy(original)
        result["sourceIdentity"]["claimedCleanCommit"] = True
        self.fixture.write(result_path, result)
        self.assert_rejected(self.fixture.verify(), "claims a clean commit")

        result = copy.deepcopy(original)
        result["sourceIdentity"]["sourceDirtyPatchSha256"] = "f" * 64
        self.fixture.write(result_path, result)
        self.assert_rejected(self.fixture.verify(), "dirty patch identity differs")

    def test_duplicate_json_keys_rejected(self):
        path = self.fixture.reports / "duplicate-key.json"
        path.write_text('{"candidate":"x","candidate":"y"}')
        self.assert_rejected(self.fixture.aggregate(), "duplicate JSON key")

    def test_source_identity_accepts_genuinely_clean_record(self):
        path = self.fixture.root / "clean-source.json"
        self.fixture.write(path, {
            "sourceSha": SOURCE_SHA, "head": SOURCE_SHA,
            "sourceDirty": False, "claimedCleanCommit": True,
        })
        identity = driver.source_identity(path)
        self.assertFalse(identity["sourceDirty"])


if __name__ == "__main__":
    unittest.main()
