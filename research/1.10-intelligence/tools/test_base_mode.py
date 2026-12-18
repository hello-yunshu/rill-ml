"""Positive and negative checks for the stable-base acceptance gate.

The pack's own ``test_pack.py`` proves that a forged ledger or a lowered score
is rejected; these cases exercise the in-repo checker that the base edition's
independent path uses. The required items come from the reviewed specification
in ``check_evidence.BASE_*``, never from the record under test, so a manifest
that invents its own check list (the reproduced false-pass) must fail.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import base_acceptance  # noqa: E402
import check_evidence as checker  # noqa: E402

EVIDENCE = Path("research/1.10-intelligence/evidence/base")
PROTOCOL = Path("research/1.10-intelligence/protocol/protocol.json")


def cargo_check(name: str, tests: tuple[str, ...]) -> dict:
    commands = [
        f"cargo test -p rill-runtime --test intelligence_runtime {test} -- --exact"
        for test in tests
    ]
    return {
        "name": name,
        "passed": True,
        "commands": commands,
        "test_names": list(tests),
        "metrics": [
            {"exit_code": 0, "passed": 1, "failed": 0, "ignored": 0, "measured": 0, "filtered_out": 9}
            for _ in tests
        ],
    }


class BaseModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.repo = self.root / "repo"
        evidence = self.repo / EVIDENCE
        evidence.mkdir(parents=True)
        protocol = self.repo / PROTOCOL
        protocol.parent.mkdir(parents=True)
        protocol.write_text("{}\n", encoding="utf-8")
        preflight = evidence / "preflight.json"
        preflight.write_text(
            json.dumps(
                {
                    "schema": "rillml-intelligence-preflight-v1",
                    "lifecycle": {"passed": True},
                    "isolation": {"passed": True},
                    "feedback_attacks": {"passed": True},
                    "resources": {"passed": True},
                }
            ),
            encoding="utf-8",
        )
        (self.repo / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
        package = evidence / "stable-package.json"
        self.package_files = ["Cargo.toml", str(PROTOCOL), str(EVIDENCE / "preflight.json")]
        package.write_text(
            json.dumps(
                {
                    "schema": "rillml-stable-package-v1",
                    "files": [
                        {
                            "path": relative,
                            "sha256": checker.digest(self.repo / relative),
                            "bytes": (self.repo / relative).stat().st_size,
                        }
                        for relative in self.package_files
                    ],
                    "runtime_binary": {
                        "path": "target/debug/rill-intelligence-runtime",
                        "present": False,
                        "sha256": None,
                        "release_asset": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        self.record_path = evidence / "BASE.json"
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.repo, check=True)
        self.commit("base fixture")
        self.source = self.git("rev-parse", "HEAD")
        self.payload = {
            "schema": checker.BASE_SCHEMA,
            "gate": "base",
            "status": "PASS",
            "generated_at": "2026-12-18T08:00:00Z",
            "provenance": {
                "source_sha": self.source,
                "build_id": "base-fixture",
                "toolchain": "rustc 1.96.0",
                "platform": "x86_64-unknown-linux-gnu",
                "generated_at": "2026-12-18T08:00:00Z",
                "package": str(package.relative_to(self.repo)),
                "package_sha256": checker.digest(package),
                "code_tree_sha256": checker.code_tree_digest(self.repo),
            },
            "checks": [
                {
                    "name": "default_off",
                    "passed": True,
                    "arguments_complete": True,
                    "state_written": False,
                    "exit_code": 2,
                    "message": "error: intelligence runtime requires --enabled (explicit opt-in)",
                },
                *[cargo_check(name, tests) for name, tests in checker.BASE_CARGO_TESTS.items()],
                {
                    "name": "preflight",
                    "passed": True,
                    "path": str(preflight.relative_to(self.repo)),
                    "sha256": checker.digest(preflight),
                    "sections": {
                        "lifecycle": True,
                        "isolation": True,
                        "feedback_attacks": True,
                        "resources": True,
                    },
                    "reproduce": checker.BASE_PREFLIGHT_COMMAND,
                    "verifiable_without_private_inputs": True,
                    "inputs": {
                        "protocol": str(PROTOCOL),
                        "protocol_sha256": checker.digest(protocol),
                    },
                },
                {
                    "name": "no_experimental_model_shipped",
                    "passed": True,
                    "package": str(package.relative_to(self.repo)),
                    "package_sha256": checker.digest(package),
                    "files_scanned": len(self.package_files),
                    "experimental_weights": [],
                    "default_model_present": True,
                    "renamed_copy_rejected": True,
                    "extension_swap_rejected": True,
                },
                {
                    "name": "api_protocol_compat",
                    "passed": True,
                    "command": checker.BASE_REVIEWED_COMMANDS["api_protocol_compat"],
                    "exit_code": 0,
                    "output_digest": "a" * 64,
                },
                {
                    "name": "security_profile",
                    "passed": True,
                    "command": checker.BASE_REVIEWED_COMMANDS["security_profile"],
                    "exit_code": 0,
                    "output_digest": "b" * 64,
                },
            ],
        }

    def git(self, *arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments], cwd=self.repo, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    def commit(self, message: str) -> None:
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=ci@example.com",
                "-c",
                "user.name=ci",
                "commit",
                "-q",
                "-m",
                message,
            ],
            cwd=self.repo,
            check=True,
        )

    def write(self, payload, status: str = "PASS"):
        self.record_path.write_text(json.dumps(payload), encoding="utf-8")
        return [
            {
                "id": "base",
                "status": status,
                "path": self.record_path.name,
                "sha256": checker.digest(self.record_path),
                "evidence": payload,
            }
        ]

    def errors(self, payload, status: str = "PASS"):
        records = self.write(payload, status)
        return checker.check(self.record_path.parent, records, mode="base", repo_root=self.repo)

    def check_named(self, payload, name):
        return next(item for item in payload["checks"] if item["name"] == name)

    def test_valid_record_passes(self) -> None:
        self.assertEqual(self.errors(self.payload), [])

    def test_invented_check_list_is_rejected(self) -> None:
        # Reproduced false pass: the record replaces every reviewed item with a
        # made-up check and used to be accepted.
        payload = json.loads(json.dumps(self.payload))
        payload["checks"] = [{"name": "made_up", "passed": True}]
        errors = self.errors(payload)
        self.assertTrue(any("made_up" in error for error in errors), errors)

    def test_invented_check_with_recomputed_digest_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        payload["checks"] = [{"name": "made_up", "passed": True}]
        errors = self.errors(payload)
        self.assertNotEqual(errors, [])

    def test_duplicate_check_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        payload["checks"].append(dict(payload["checks"][0]))
        self.assertTrue(any("duplicate" in error for error in self.errors(payload)))

    def test_missing_check_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        payload["checks"] = [
            item for item in payload["checks"] if item["name"] != "security_profile"
        ]
        self.assertTrue(any("missing required" in error for error in self.errors(payload)))

    def test_failed_check_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "preflight")["passed"] = False
        self.assertTrue(any("check failed" in error for error in self.errors(payload)))

    def test_pseudo_boolean_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "api_protocol_compat")["passed"] = "true"
        self.assertTrue(any("check failed" in error for error in self.errors(payload)))

    def test_status_conflict_between_layers_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        payload["status"] = "FAIL"
        records = self.write(payload, "PASS")
        errors = checker.check(
            self.record_path.parent, records, mode="base", repo_root=self.repo
        )
        self.assertTrue(any("disagrees" in error for error in errors), errors)

    def test_inline_evidence_must_match_the_archive(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        records = self.write(payload)
        records[0]["evidence"] = json.loads(json.dumps(payload))
        records[0]["evidence"]["gate"] = "other"
        errors = checker.check(
            self.record_path.parent, records, mode="base", repo_root=self.repo
        )
        self.assertTrue(any("not the archived record" in error for error in errors), errors)

    def test_stale_source_sha_is_rejected(self) -> None:
        records = self.write(self.payload)
        errors = checker.check(
            self.record_path.parent,
            records,
            mode="base",
            repo_root=self.repo,
            expected_source_sha="0" * 40,
        )
        self.assertTrue(any("stale" in error for error in errors), errors)

    def test_missing_recorded_commit_names_the_shallow_clone_cause(self) -> None:
        # `pull_request` checks out a shallow synthetic merge commit; the
        # recorded SHA is then absent and "stale record" would hide the cause.
        payload = json.loads(json.dumps(self.payload))
        payload["provenance"]["source_sha"] = "1" * 40
        records = self.write(payload)
        errors = checker.check(
            self.record_path.parent,
            records,
            mode="base",
            repo_root=self.repo,
            expected_source_sha=self.git("rev-parse", "HEAD"),
        )
        self.assertTrue(any("not in this clone" in error for error in errors), errors)

    def test_source_sha_from_an_older_docs_commit_is_accepted(self) -> None:
        # The record cannot name the commit that contains it: an ancestor with an
        # unchanged code tree must still satisfy `--expect-source-sha HEAD`.
        records = self.write(self.payload)
        (self.repo / "NOTES.md").write_text("notes\n", encoding="utf-8")
        self.git("add", "-A")
        self.commit("docs")
        head = self.git("rev-parse", "HEAD")
        self.assertNotEqual(head, self.source)
        errors = checker.check(
            self.record_path.parent,
            records,
            mode="base",
            repo_root=self.repo,
            expected_source_sha=head,
        )
        self.assertEqual(errors, [])

    def test_source_sha_before_a_code_change_is_rejected(self) -> None:
        (self.repo / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
        self.git("add", "-A")
        self.commit("code")
        payload = json.loads(json.dumps(self.payload))
        # Keep the code-tree digest current so only the source-SHA rule can fail.
        payload["provenance"]["code_tree_sha256"] = checker.code_tree_digest(self.repo)
        records = self.write(payload)
        errors = checker.check(
            self.record_path.parent,
            records,
            mode="base",
            repo_root=self.repo,
            expected_source_sha=self.git("rev-parse", "HEAD"),
        )
        self.assertTrue(
            any("predates HEAD" in error for error in errors), errors
        )

    def test_stale_code_tree_is_rejected(self) -> None:
        records = self.write(self.payload)
        (self.repo / "Cargo.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
        errors = checker.check(
            self.record_path.parent, records, mode="base", repo_root=self.repo
        )
        self.assertTrue(any("shipped code changed" in error for error in errors), errors)

    def test_path_escape_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "preflight")["path"] = "../../../etc/passwd"
        self.assertTrue(any("outside repository root" in error for error in self.errors(payload)))

    def test_missing_digest_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "preflight")["sha256"] = ""
        self.assertNotEqual(self.errors(payload), [])

    def test_reused_artifact_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        package = self.check_named(payload, "no_experimental_model_shipped")
        preflight = self.check_named(payload, "preflight")
        package["package"] = preflight["path"]
        package["package_sha256"] = preflight["sha256"]
        self.assertTrue(any("reused" in error for error in self.errors(payload)))

    def test_unknown_platform_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        payload["provenance"]["platform"] = "mips-unknown-linux-gnu"
        self.assertTrue(any("unregistered platform" in error for error in self.errors(payload)))

    def test_reviewed_command_drift_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "security_profile")["command"] = "echo ok"
        self.assertTrue(any("reviewed" in error for error in self.errors(payload)))

    def test_cargo_test_name_drift_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        entry = self.check_named(payload, "legacy_state_migrates")
        entry["commands"] = [
            "cargo test -p rill-runtime --test intelligence_runtime made_up -- --exact"
        ] * len(entry["test_names"])
        self.assertTrue(any("reviewed invocation" in error for error in self.errors(payload)))

    def test_zero_match_cargo_summary_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        entry = self.check_named(payload, "legacy_state_migrates")
        entry["metrics"] = [
            {"exit_code": 0, "passed": 0, "failed": 0, "ignored": 0, "measured": 0, "filtered_out": 10}
        ] * len(entry["test_names"])
        self.assertTrue(any("exactly one passing test" in error for error in self.errors(payload)))

    def test_ignored_cargo_test_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        entry = self.check_named(payload, "restart_preserves_learning")
        entry["metrics"][0]["ignored"] = 1
        self.assertTrue(any("ignored" in error for error in self.errors(payload)))

    def test_experimental_weight_in_package_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "no_experimental_model_shipped")["experimental_weights"] = [
            "models/example-default/residual.dat"
        ]
        self.assertTrue(any("experimental weights" in error for error in self.errors(payload)))

    def test_missing_isolation_negative_case_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "no_experimental_model_shipped")[
            "extension_swap_rejected"
        ] = False
        self.assertTrue(any("negative case" in error for error in self.errors(payload)))

    def test_package_file_digest_drift_is_rejected(self) -> None:
        # The staged file list used to be recorded but never verified.
        package = self.repo / EVIDENCE / "stable-package.json"
        payload = json.loads(package.read_text(encoding="utf-8"))
        payload["files"][0]["sha256"] = "0" * 64
        package.write_text(json.dumps(payload), encoding="utf-8")
        self.payload["provenance"]["package_sha256"] = checker.digest(package)
        record = json.loads(json.dumps(self.payload))
        record["checks"] = [
            item
            for item in record["checks"]
            if item["name"] != "no_experimental_model_shipped"
        ]
        record["checks"].append(
            {
                "name": "no_experimental_model_shipped",
                "passed": True,
                "package": str((EVIDENCE / "stable-package.json")),
                "package_sha256": checker.digest(package),
                "files_scanned": len(self.package_files),
                "experimental_weights": [],
                "default_model_present": True,
                "renamed_copy_rejected": True,
                "extension_swap_rejected": True,
            }
        )
        errors = self.errors(record)
        self.assertTrue(
            any("package file digest mismatch" in error for error in errors), errors
        )

    def test_release_asset_binary_must_be_present(self) -> None:
        package = self.repo / EVIDENCE / "stable-package.json"
        payload = json.loads(package.read_text(encoding="utf-8"))
        payload["runtime_binary"]["release_asset"] = True
        package.write_text(json.dumps(payload), encoding="utf-8")
        record = json.loads(json.dumps(self.payload))
        record["provenance"]["package_sha256"] = checker.digest(package)
        self.check_named(record, "no_experimental_model_shipped")[
            "package_sha256"
        ] = checker.digest(package)
        errors = self.errors(record)
        self.assertTrue(
            any("release-asset binary must be present" in error for error in errors), errors
        )

    def test_runtime_binary_must_declare_release_asset(self) -> None:
        package = self.repo / EVIDENCE / "stable-package.json"
        payload = json.loads(package.read_text(encoding="utf-8"))
        payload["runtime_binary"].pop("release_asset")
        package.write_text(json.dumps(payload), encoding="utf-8")
        record = json.loads(json.dumps(self.payload))
        record["provenance"]["package_sha256"] = checker.digest(package)
        self.check_named(record, "no_experimental_model_shipped")[
            "package_sha256"
        ] = checker.digest(package)
        errors = self.errors(record)
        self.assertTrue(
            any("does not declare release_asset" in error for error in errors), errors
        )

    def test_absent_runtime_binary_with_digest_is_rejected(self) -> None:
        package = self.repo / EVIDENCE / "stable-package.json"
        payload = json.loads(package.read_text(encoding="utf-8"))
        payload["runtime_binary"]["sha256"] = "a" * 64
        package.write_text(json.dumps(payload), encoding="utf-8")
        self.payload["provenance"]["package_sha256"] = checker.digest(package)
        record = json.loads(json.dumps(self.payload))
        self.check_named(record, "no_experimental_model_shipped")[
            "package_sha256"
        ] = checker.digest(package)
        errors = self.errors(record)
        self.assertTrue(
            any("digest for an absent binary" in error for error in errors), errors
        )

    def test_private_preflight_dependency_is_rejected(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        self.check_named(payload, "preflight")["verifiable_without_private_inputs"] = False
        self.assertTrue(any("private inputs" in error for error in self.errors(payload)))

    def test_default_off_argument_error_is_not_accepted(self) -> None:
        payload = json.loads(json.dumps(self.payload))
        entry = self.check_named(payload, "default_off")
        entry["message"] = "error: the following required arguments were not provided"
        self.assertTrue(any("other than the missing opt-in" in error for error in self.errors(payload)))


class CargoOutputTest(unittest.TestCase):
    """A zero-match filter and a typo must not be read as a passing test."""

    def test_named_test_passes(self) -> None:
        output = (
            "running 1 test\n"
            "test bad_model_digest_fails_closed ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n"
        )
        metrics = base_acceptance.parse_cargo_test_output(
            output, "bad_model_digest_fails_closed"
        )
        self.assertEqual(metrics["passed"], 1)

    def test_mistyped_name_is_rejected(self) -> None:
        output = (
            "running 0 tests\n"
            "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out\n"
        )
        with self.assertRaises(base_acceptance.AcceptanceError):
            base_acceptance.parse_cargo_test_output(output, "bad_model_digest_fails_closd")

    def test_ignored_test_is_rejected(self) -> None:
        output = (
            "running 1 test\n"
            "test bad_model_digest_fails_closed ... ignored\n"
            "test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 9 filtered out\n"
        )
        with self.assertRaises(base_acceptance.AcceptanceError):
            base_acceptance.parse_cargo_test_output(
                output, "bad_model_digest_fails_closed"
            )

    def test_unparseable_output_is_rejected(self) -> None:
        with self.assertRaises(base_acceptance.AcceptanceError):
            base_acceptance.parse_cargo_test_output("error: no test target", "x")


if __name__ == "__main__":
    unittest.main()
