#!/usr/bin/env python3
"""End-to-end tests for the RillML 1.11 research CLI and unit ledger."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_cli as rc  # noqa: E402


def require_binary() -> Path:
    if not rc.DEFAULT_BINARY.exists():
        raise unittest.SkipTest(f"release binary not built: {rc.DEFAULT_BINARY}")
    return rc.DEFAULT_BINARY


class ResearchCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.binary = require_binary()
        self.protocol_path = rc.DEFAULT_PROTOCOL
        self.protocol = rc.load_protocol(self.protocol_path)
        self.hashes = rc.compute_hashes(self.protocol_path)
        self.tmp = Path(tempfile.mkdtemp(prefix="rill11-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tiny_spec(self, candidate: str = "B0", seed: int = 1101, **overrides):
        params = dict(
            stage="test",
            split="dev11-pilot",
            candidate=candidate,
            seed=seed,
            trajectories=1,
            steps=16,
            blocks=5,
            families=rc.ALL_MAIN_FAMILIES,
            research_families=[],
            learning_rate=0.01,
            protocol=self.protocol,
            hashes=self.hashes,
            binary=self.binary,
            protocol_path=self.protocol_path,
        )
        params.update(overrides)
        return rc.make_unit_spec(**params)

    def test_unit_identity_is_config_sensitive_and_deterministic(self) -> None:
        first = self.tiny_spec(candidate="B0")
        same = self.tiny_spec(candidate="B0")
        other = self.tiny_spec(candidate="B1")
        other_seed = self.tiny_spec(candidate="B0", seed=2202)
        self.assertEqual(first["unit_id"], same["unit_id"])
        self.assertNotEqual(first["unit_id"], other["unit_id"])
        self.assertNotEqual(first["unit_id"], other_seed["unit_id"])

    def test_done_marker_checksum_and_rerun(self) -> None:
        spec = self.tiny_spec()
        result = rc.run_unit(spec, self.tmp, timeout=120)
        self.assertEqual(result["status"], "completed")
        unit_dir = Path(result["unit_dir"])
        self.assertTrue((unit_dir / "DONE.json").exists())
        self.assertIsNotNone(rc.verify_done(unit_dir))
        report = json.loads((unit_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], "rillml-intelligence-research-run-v1")
        self.assertEqual(report["steps"], spec["expected_steps"])
        self.assertEqual(len(report["trace_sha256"]), 64)
        self.assertEqual(
            report["feedback"] + report["missing_feedback"], report["steps"]
        )
        # Tampering with the report invalidates the atomic completion marker.
        with (unit_dir / "report.json").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        self.assertIsNone(rc.verify_done(unit_dir))
        rerun = rc.run_unit(spec, self.tmp, timeout=120)
        self.assertEqual(rerun["status"], "completed")
        self.assertIsNotNone(rc.verify_done(unit_dir))
        skipped = rc.run_unit(spec, self.tmp, timeout=120)
        self.assertEqual(skipped["status"], "skipped_complete")

    def test_interrupted_unit_has_no_done_and_resumes(self) -> None:
        spec = self.tiny_spec(
            candidate="B2", trajectories=4, steps=384, stage="interrupt-test"
        )
        interrupted = rc.run_unit(spec, self.tmp, interrupt_after=0.08)
        self.assertEqual(interrupted["status"], "interrupted")
        unit_dir = Path(interrupted["unit_dir"])
        self.assertFalse((unit_dir / "DONE.json").exists())
        self.assertTrue((unit_dir / "INTERRUPTED.json").exists())
        resumed = rc.run_unit(spec, self.tmp, timeout=120)
        self.assertEqual(resumed["status"], "completed")
        report = json.loads((unit_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["steps"], 4 * 384 * 11)
        again = rc.run_unit(spec, self.tmp, timeout=120)
        self.assertEqual(again["status"], "skipped_complete")
        completed = list((self.tmp / "units").glob("*/DONE.json"))
        self.assertEqual(len(completed), 1)

    def test_screen_resume_skips_completed_without_double_counting(self) -> None:
        screen_dir = self.tmp / "screen-run"
        common = [
            "--out-dir",
            str(screen_dir),
            "--protocol",
            str(self.protocol_path),
            "--binary",
            str(self.binary),
            "--groups",
            "B0",
            "--seeds",
            "1101",
            "--budget",
            str(32 * 11),
            "--research-budget",
            str(32 * 4),
            "--steps",
            "32",
            "--max-seconds",
            "120",
        ]
        first = subprocess.run(
            [sys.executable, str(Path(rc.__file__)), "screen", *common],
            capture_output=True,
            text=True,
            cwd=str(rc.REPO_ROOT),
        )
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        manifest = json.loads(
            (screen_dir / "screen" / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["completed_this_invocation"], 2)
        self.assertEqual(len(manifest["pending"]), 0)
        second = subprocess.run(
            [sys.executable, str(Path(rc.__file__)), "resume", *common],
            capture_output=True,
            text=True,
            cwd=str(rc.REPO_ROOT),
        )
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        resumed = json.loads(
            (screen_dir / "screen" / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(resumed["completed_this_invocation"], 0)
        self.assertEqual(resumed["skipped_complete"], 2)
        self.assertEqual(resumed["failed"], 0)
        units = rc.collect_completed_units(screen_dir)
        self.assertEqual(len(units), 2)

    def test_report_generation_from_tiny_runs(self) -> None:
        out_dir = self.tmp / "report-run"
        results_dir = self.tmp / "results"
        report_dir = self.tmp / "report"
        command = [
            sys.executable,
            str(Path(rc.__file__)),
            "screen",
            "--out-dir",
            str(out_dir),
            "--protocol",
            str(self.protocol_path),
            "--binary",
            str(self.binary),
            "--groups",
            "B0,B1,B2",
            "--seeds",
            "1101",
            "--budget",
            str(32 * 11),
            "--research-budget",
            str(32 * 4),
            "--steps",
            "32",
            "--max-seconds",
            "180",
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=str(rc.REPO_ROOT)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report_cmd = [
            sys.executable,
            str(Path(rc.__file__)),
            "report",
            "--out-dir",
            str(out_dir),
            "--results-dir",
            str(results_dir),
            "--report-dir",
            str(report_dir),
            "--protocol",
            str(self.protocol_path),
            "--binary",
            str(self.binary),
        ]
        report_result = subprocess.run(
            report_cmd, capture_output=True, text=True, cwd=str(rc.REPO_ROOT)
        )
        self.assertEqual(
            report_result.returncode, 0, report_result.stdout + report_result.stderr
        )
        self.assertTrue((results_dir / "summary.json").exists())
        self.assertTrue((results_dir / "runs.csv").exists())
        self.assertTrue((results_dir / "per_family.csv").exists())
        self.assertTrue((report_dir / "REPORT.md").exists())
        text = (report_dir / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("RillML 1.11", text)
        self.assertIn("神经域", text)

    def test_old_command_compatibility_and_help(self) -> None:
        help_result = subprocess.run(
            [str(self.binary), "--help"],
            capture_output=True,
            text=True,
            cwd=str(rc.REPO_ROOT),
        )
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("research-run", help_result.stdout)
        old_out = self.tmp / "old.json"
        report = rc.old_run_report(
            self.binary,
            "strong_simple",
            old_out,
            self.tmp / "old.log",
            trajectories=1,
            steps=8,
            seed=1101,
        )
        self.assertEqual(report["schema"], "rillml-intelligence-run-v1")
        self.assertTrue(
            all(
                family["feedback"] + family["missing_feedback"] == family["steps"]
                for family in report["families"]
            )
        )

    def test_generator_rejection_cap_is_reported(self) -> None:
        out_path = self.tmp / "pilot.json"
        command = [
            str(self.binary),
            "research-pilot",
            "--protocol",
            str(self.protocol_path),
            "--split",
            "dev11",
            "--trajectories",
            "24",
            "--steps",
            "384",
            "--generator",
            self.protocol["dataset"]["generator"],
            "--families",
            ",".join(rc.ALL_MAIN_FAMILIES),
            "--research-families",
            "none",
            "--out",
            str(out_path),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=str(rc.REPO_ROOT), env=rc.base_env()
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertTrue(report["audit_cap_ok"])
        self.assertEqual(report["audit_cap"], 64)
        for family in report["families"]:
            audit = family["parameter_audit"]
            self.assertGreaterEqual(audit["attempts"], 1)
            self.assertLessEqual(audit["attempts"], audit["cap"])
            self.assertLessEqual(audit["rejected"], audit["cap"])
            if audit["attempts"] > 1:
                self.assertGreaterEqual(audit["rejected"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
