"""End-to-end fake-Holdout tests for the hardened one-shot entry point.

Every fixture is synthetic: a temporary artifacts root, a protected identity
JSON, a freeze list over five fake checkpoints and a runner that writes fake
holdout reports. The suite exercises the whole entry: one success, duplicate
refusal, missing identity, missing freeze list, pre-existing results and the
immutable failure trail. No real Holdout corpus or seed commitment is touched.
"""

import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import content_digest
import holdout_entry as entry

SEEDS = list(entry.SEEDS)


def sha(path: Path) -> str:
    return content_digest.file(path)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def future(days: int = 30) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.artifacts = root / "artifacts"
        self.repo = root / "repo"
        self.models = self.repo / "research" / "1.10-intelligence" / "artifacts" / "dev-v16" / "formal" / "models"
        self.identity = root / "identity.json"
        self.freeze = self.repo / "artifacts" / "dev-v16" / "freeze" / "freeze-list.json"
        self.protocol = self.repo / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
        write_json(self.protocol, {"schema": "rillml-intelligence-protocol-v1"})
        self.build()

    def build(self) -> None:
        checkpoints = {}
        for seed in SEEDS:
            path = self.models / f"tiny_mlp_residual-{seed}.json"
            write_json(path, {"candidate": "tiny_mlp_residual", "model_seed": seed, "state": [0.1]})
            checkpoints[str(seed)] = {"path": str(path), "sha256": sha(path)}
        delivered = self.models / "tiny_mlp_residual-final-1101.export.json"
        write_json(delivered, {"schema": "rillml-intelligence-residual-export-v1"})
        commitment = hashlib.sha256(
            json.dumps(
                {"candidate": "tiny_mlp_residual", "checkpoints": {key: value["sha256"] for key, value in checkpoints.items()}},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        write_json(
            self.freeze,
            {
                "schema": entry.FREEZE_SCHEMA,
                "created_at": "2026-12-18T00:00:00Z",
                "data_version": "dev2",
                "protocol": "research/1.10-intelligence/protocol/protocol-dev-v16.json",
                "protocol_sha256": "a" * 64,
                "selection_rule": "highest neural-domain relative gain that meets the registered gate",
                "selected_candidate": "tiny_mlp_residual",
                "model_seeds": SEEDS,
                "checkpoints": checkpoints,
                "delivered_model": {"path": str(delivered), "sha256": sha(delivered)},
                "seed_commitment_sha256": commitment,
            },
        )
        self.write_identity()

    def write_identity(self, **patch) -> None:
        payload = {
            "schema": "rillml-intelligence-holdout-identity-v1",
            "executor": "independent",
            "role": "independent-evaluator",
            "commitment_sha256": "b" * 64,
            "read_only": True,
            "expires_at": future(),
        }
        payload.update(patch)
        write_json(self.identity, payload)

    def enter(self, env=None, **overrides):
        options = {
            "artifacts": self.artifacts,
            "identity_path": self.identity,
            "freeze_path": self.freeze,
            "acknowledge": True,
            "runner": fake_runner,
            "env": {"RILLML_HOLDOUT_EXECUTOR": "independent"} if env is None else env,
            "repo_root": self.repo,
            "protocol_path": self.protocol,
        }
        options.update(overrides)
        return entry.enter(**options)


def fake_runner(results: Path, freeze: dict, identity: dict) -> dict:
    for seed in SEEDS:
        write_json(
            results / f"tiny_mlp_residual-{seed}.json",
            {
                "schema": "rillml-intelligence-run-v1",
                "candidate": "tiny_mlp_residual",
                "model_seed": seed,
                "stage": "holdout",
                "split": "holdout",
                "normalized_utility": 0.57,
            },
        )
    return {"runs": len(SEEDS)}


def failing_runner(results: Path, freeze: dict, identity: dict) -> dict:
    write_json(results / "partial.json", {"candidate": "tiny_mlp_residual"})
    raise RuntimeError("suite exited 3")


class HoldoutEntryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = Fixture(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_success_once_then_duplicate_is_refused(self) -> None:
        summary = self.fixture.enter()
        registration = self.fixture.artifacts / "holdout" / "registration" / entry.REGISTRATION_NAME
        results = self.fixture.artifacts / "holdout" / "results"
        self.assertTrue(registration.is_file())
        self.assertEqual(summary["access_count"], 1)
        self.assertEqual(summary["selected_candidate"], "tiny_mlp_residual")
        self.assertTrue(any(results.iterdir()))
        digest_before = sha(results / entry.RESULT_NAME)
        self.assertEqual(summary["result_sha256"], json.loads((results / entry.RESULT_NAME).read_text(encoding="utf-8"))["result_sha256"])
        log = [
            json.loads(line)
            for line in (self.fixture.artifacts / "holdout" / entry.ACCESS_LOG).read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([item["event"] for item in log], ["registration", "started", "result"])
        self.assertEqual(log[-1]["result_sha256"], summary["result_sha256"])
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()
        self.assertEqual(sha(results / entry.RESULT_NAME), digest_before)

    def test_environment_alone_never_authorises(self) -> None:
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter(identity_path=None)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter(freeze_path=None)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter(env={})
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter(acknowledge=False)
        self.assertFalse((self.fixture.artifacts / "holdout").exists())

    def test_identity_requirements(self) -> None:
        for patch in (
            {"executor": "self"},
            {"role": ""},
            {"commitment_sha256": "short"},
            {"read_only": False},
            {"expires_at": "2020-01-01T00:00:00Z"},
        ):
            self.fixture.write_identity(**patch)
            with self.assertRaises(entry.HoldoutRefused, msg=patch):
                self.fixture.enter()
        self.fixture.write_identity(executor="independent", read_only=True, expires_at=future())
        self.assertTrue(self.fixture.enter()["result_sha256"])

    def test_freeze_list_must_bind_five_checkpoints_and_the_delivered_model(self) -> None:
        payload = json.loads(self.fixture.freeze.read_text(encoding="utf-8"))
        broken = json.loads(json.dumps(payload))
        broken["checkpoints"].pop(str(SEEDS[-1]))
        write_json(self.fixture.freeze, broken)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()

        write_json(self.fixture.freeze, payload)
        (self.fixture.models / f"tiny_mlp_residual-{SEEDS[0]}.json").write_text('{"tampered": true}\n', encoding="utf-8")
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()

        self.fixture.build()
        broken = json.loads(json.dumps(payload))
        broken["delivered_model"]["sha256"] = "d" * 64
        write_json(self.fixture.freeze, broken)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()

        broken = json.loads(json.dumps(payload))
        broken["seed_commitment_sha256"] = "e" * 64
        write_json(self.fixture.freeze, broken)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()

        broken = json.loads(json.dumps(payload))
        broken["selection_rule"] = ""
        write_json(self.fixture.freeze, broken)
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()
        self.assertFalse((self.fixture.artifacts / "holdout").exists())

    def test_existing_results_are_refused_without_registering(self) -> None:
        results = self.fixture.artifacts / "holdout" / "results"
        write_json(results / "leftover.json", {"candidate": "tiny_mlp_residual"})
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()
        self.assertFalse((self.fixture.artifacts / "holdout" / "registration").exists())

    def test_pre_existing_registration_is_refused(self) -> None:
        write_json(
            self.fixture.artifacts / "holdout" / "registration" / entry.REGISTRATION_NAME,
            {"schema": "rillml-intelligence-holdout-registration-v1"},
        )
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()

    def test_failure_writes_an_immutable_trail(self) -> None:
        with self.assertRaises(entry.HoldoutFailed):
            self.fixture.enter(runner=failing_runner)
        trail = self.fixture.artifacts / "holdout" / entry.FAILURE_NAME
        self.assertTrue(trail.is_file())
        payload = json.loads(trail.read_text(encoding="utf-8"))
        self.assertIn("suite exited 3", payload["error"])
        self.assertEqual(payload["registration_sha256"], sha(self.fixture.artifacts / "holdout" / "registration" / entry.REGISTRATION_NAME))
        digest_before = sha(trail)
        log = [
            json.loads(line)
            for line in (self.fixture.artifacts / "holdout" / entry.ACCESS_LOG).read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([item["event"] for item in log], ["registration", "started", "failed"])
        with self.assertRaises(entry.HoldoutRefused):
            self.fixture.enter()
        self.assertEqual(sha(trail), digest_before)
        self.assertFalse((self.fixture.artifacts / "holdout" / "results" / entry.RESULT_NAME).exists())


if __name__ == "__main__":
    unittest.main()
