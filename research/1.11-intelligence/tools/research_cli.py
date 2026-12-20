#!/usr/bin/env python3
"""RillML 1.11 intelligence research runner: probe, smoke, screen, resume, report.

All large run artifacts and corpora live in a repository-external run directory
(default /workspace/rillml-1.11-runs or $RILLML_1_11_RUNS). Only small summary
CSV/JSON and REPORT.md are written back into research/1.11-intelligence/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROTOCOL = REPO_ROOT / "research/1.11-intelligence/protocol/protocol-dev-v18.json"
DEFAULT_BINARY = REPO_ROOT / "tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite"
DEFAULT_RUNS = Path(os.environ.get("RILLML_1_11_RUNS", "/workspace/rillml-1.11-runs"))
DEFAULT_RESULTS = REPO_ROOT / "research/1.11-intelligence/results"
DEFAULT_REPORT = REPO_ROOT / "research/1.11-intelligence/report"
OLD_PROTOCOL = REPO_ROOT / "research/1.10-intelligence/protocol/protocol-dev-v17.json"

ALL_MAIN_FAMILIES = [f"D{i:02d}" for i in range(1, 12)]
PRIMARY_FAMILIES = [f"D{i:02d}" for i in range(1, 10)]
NEURAL_FAMILIES = ["D02", "D03", "D04", "D06"]
RESEARCH_FAMILIES = ["T0", "T1", "T2", "T3"]
DEFAULT_GROUPS = ["B0", "B1", "B2", "B2R", "F", "M", "FM", "FMD"]
DEFAULT_SEEDS = [1101, 2202, 3303, 4404, 5505]
SUITE_SOURCES = [
    "tools/rillml-intelligence-suite/Cargo.toml",
    "tools/rillml-intelligence-suite/src/main.rs",
    "tools/rillml-intelligence-suite/src/env.rs",
    "tools/rillml-intelligence-suite/src/policy.rs",
    "tools/rillml-intelligence-suite/src/neural_policy.rs",
    "tools/rillml-intelligence-suite/src/protocol.rs",
    "tools/rillml-intelligence-suite/src/stats.rs",
    "tools/rillml-intelligence-suite/src/rng.rs",
    "tools/rillml-intelligence-suite/src/generate.rs",
    "tools/rillml-intelligence-suite/src/quality.rs",
    "tools/rillml-intelligence-suite/src/harness.rs",
    "tools/rillml-intelligence-suite/src/registry.rs",
    "tools/rillml-intelligence-suite/src/research_env.rs",
    "tools/rillml-intelligence-suite/src/research_policy.rs",
    "tools/rillml-intelligence-suite/src/research_harness.rs",
    "tools/rillml-intelligence-suite/src/research_pilot.rs",
    "tools/rillml-intelligence-suite/src/research_analysis.rs",
    "research/1.11-intelligence/tools/research_cli.py",
    "research/1.11-intelligence/protocol/protocol-dev-v18.json",
]
RUST_ENV = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def load_protocol(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_hashes(protocol_path: Path) -> dict[str, str]:
    entries = []
    for rel in sorted(SUITE_SOURCES):
        path = REPO_ROOT / rel
        if not path.exists():
            raise FileNotFoundError(f"missing hashed source {path}")
        entries.append({"path": rel, "sha256": sha256_file(path)})
    code_hash = sha256_bytes(canonical_json(entries).encode("utf-8"))
    protocol_sha = sha256_file(protocol_path)
    protocol = load_protocol(protocol_path)
    data_version = f"{protocol['dataset']['generator']}|{protocol_sha}"
    return {
        "code_hash": code_hash,
        "protocol_sha256": protocol_sha,
        "data_version": data_version,
        "binary_sha256": sha256_file(Path(DEFAULT_BINARY)) if DEFAULT_BINARY.exists() else "",
    }


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(RUST_ENV)
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/bin:" + env.get("PATH", "")
    return env


def run_process(
    command: list[str],
    log_path: Path,
    timeout: float | None = None,
    interrupt_after: float | None = None,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            env=base_env(),
            text=True,
        )
        interrupted = False
        timed_out = False
        try:
            if interrupt_after is not None:
                try:
                    proc.wait(timeout=interrupt_after)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    interrupted = True
            else:
                proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            timed_out = True
        elapsed = time.time() - started
        exit_code = proc.returncode
        log.write(f"\n[exit_code={exit_code} wall_seconds={elapsed:.3f} interrupted={interrupted} timed_out={timed_out}]\n")
    return {
        "exit_code": exit_code,
        "wall_seconds": elapsed,
        "interrupted": interrupted,
        "timed_out": timed_out,
    }


def make_unit_spec(
    *,
    stage: str,
    split: str,
    candidate: str,
    seed: int,
    trajectories: int,
    steps: int,
    blocks: int,
    families: list[str],
    research_families: list[str],
    learning_rate: float,
    protocol: dict[str, Any],
    hashes: dict[str, str],
    binary: Path,
    protocol_path: Path,
    freeze_weights: bool = False,
) -> dict[str, Any]:
    family_count = len(families) + len(research_families)
    if family_count == 0:
        raise ValueError("unit must include at least one family")
    expected_steps = trajectories * steps * family_count
    spec = {
        "candidate": candidate,
        "seed": seed,
        "stage": stage,
        "split": split,
        "trajectories": trajectories,
        "steps": steps,
        "blocks": blocks,
        "families": families,
        "research_families": research_families,
        "expected_steps": expected_steps,
        "learning_rate": learning_rate,
        "generator": protocol["dataset"]["generator"],
        "epsilon": protocol["exploration"]["epsilon"],
        "temperature": protocol["exploration"]["temperature"],
        "freeze_weights": freeze_weights,
        "code_hash": hashes["code_hash"],
        "protocol_sha256": hashes["protocol_sha256"],
        "data_version": hashes["data_version"],
        "binary": str(binary),
        "protocol_path": str(protocol_path),
    }
    spec["unit_id"] = sha256_bytes(canonical_json(spec).encode("utf-8"))
    return spec


def unit_name(spec: dict[str, Any]) -> str:
    return (
        f"{spec['stage']}-{spec['split']}-{spec['candidate']}-"
        f"s{spec['seed']}-n{spec['expected_steps']}-{spec['unit_id'][:12]}"
    )


def verify_done(unit_dir: Path, expected_spec_sha: str | None = None) -> dict[str, Any] | None:
    done_path = unit_dir / "DONE.json"
    if not done_path.exists():
        return None
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        spec = json.loads((unit_dir / "spec.json").read_text(encoding="utf-8"))
        report_path = unit_dir / "report.json"
        if not report_path.exists():
            return None
        if expected_spec_sha and done.get("spec_sha256") != expected_spec_sha:
            return None
        if done.get("spec_sha256") != sha256_bytes(canonical_json(spec).encode("utf-8")):
            return None
        if done.get("report_sha256") != sha256_file(report_path):
            return None
        if done.get("exit_code") != 0:
            return None
        return done
    except Exception:
        return None


def run_unit(
    spec: dict[str, Any],
    out_dir: Path,
    *,
    timeout: float | None = None,
    interrupt_after: float | None = None,
) -> dict[str, Any]:
    unit_dir = out_dir / "units" / unit_name(spec)
    unit_dir.mkdir(parents=True, exist_ok=True)
    spec_sha = sha256_bytes(canonical_json(spec).encode("utf-8"))
    done = verify_done(unit_dir, spec_sha)
    if done is not None:
        return {"status": "skipped_complete", "unit_dir": str(unit_dir), "done": done}
    atomic_write_json(unit_dir / "spec.json", spec)
    tmp_report = unit_dir / "report.json.tmp"
    if tmp_report.exists():
        tmp_report.unlink()
    command = [
        str(spec["binary"]),
        "research-run",
        "--protocol",
        spec["protocol_path"],
        "--candidate",
        spec["candidate"],
        "--stage",
        spec["stage"],
        "--split",
        spec["split"],
        "--trajectories",
        str(spec["trajectories"]),
        "--steps",
        str(spec["steps"]),
        "--blocks",
        str(spec["blocks"]),
        "--budget-fraction",
        "1.0",
        "--seed",
        str(spec["seed"]),
        "--learning-rate",
        str(spec["learning_rate"]),
        "--generator",
        spec["generator"],
        "--out",
        str(tmp_report),
    ]
    if spec["families"]:
        command += ["--families", ",".join(spec["families"])]
    else:
        command += ["--families", "none"]
    if spec["research_families"]:
        command += ["--research-families", ",".join(spec["research_families"])]
    if spec["freeze_weights"]:
        command.append("--freeze-weights")
    log_path = unit_dir / "run.log"
    started_at = now_iso()
    result = run_process(
        command,
        log_path,
        timeout=timeout,
        interrupt_after=interrupt_after,
    )
    finished_at = now_iso()
    if interrupt_after is not None and result["interrupted"]:
        atomic_write_json(
            unit_dir / "INTERRUPTED.json",
            {
                "unit_id": spec["unit_id"],
                "spec_sha256": spec_sha,
                "interrupted_at": finished_at,
                "wall_seconds": result["wall_seconds"],
                "command": command,
            },
        )
        return {
            "status": "interrupted",
            "unit_dir": str(unit_dir),
            "spec": spec,
            "result": result,
            "command": command,
        }
    if result["exit_code"] != 0 or not tmp_report.exists():
        atomic_write_json(
            unit_dir / "FAILED.json",
            {
                "unit_id": spec["unit_id"],
                "spec_sha256": spec_sha,
                "failed_at": finished_at,
                "exit_code": result["exit_code"],
                "timed_out": result["timed_out"],
                "wall_seconds": result["wall_seconds"],
                "command": command,
            },
        )
        return {
            "status": "failed",
            "unit_dir": str(unit_dir),
            "spec": spec,
            "result": result,
            "command": command,
        }
    try:
        report = json.loads(tmp_report.read_text(encoding="utf-8"))
    except Exception as exc:
        atomic_write_json(
            unit_dir / "FAILED.json",
            {
                "unit_id": spec["unit_id"],
                "spec_sha256": spec_sha,
                "failed_at": finished_at,
                "error": f"invalid report JSON: {exc}",
                "command": command,
            },
        )
        return {"status": "failed", "unit_dir": str(unit_dir), "spec": spec, "result": result, "command": command}
    if report.get("schema") != "rillml-intelligence-research-run-v1":
        raise RuntimeError(f"unexpected report schema in {tmp_report}")
    if report.get("steps") != spec["expected_steps"]:
        raise RuntimeError(
            f"step mismatch in {tmp_report}: {report.get('steps')} != {spec['expected_steps']}"
        )
    report_path = unit_dir / "report.json"
    os.replace(tmp_report, report_path)
    report_sha = sha256_file(report_path)
    done = {
        "unit_id": spec["unit_id"],
        "spec_sha256": spec_sha,
        "report_sha256": report_sha,
        "completed_at": finished_at,
        "started_at": started_at,
        "exit_code": 0,
        "wall_seconds": result["wall_seconds"],
        "command": command,
        "report_bytes": report_path.stat().st_size,
        "max_rss_kib": report.get("max_rss_kib", 0),
        "steps": report.get("steps", 0),
        "steps_per_second": report.get("steps_per_second", 0.0),
        "trace_sha256": report.get("trace_sha256", ""),
    }
    atomic_write_json(unit_dir / "DONE.json", done)
    if (unit_dir / "FAILED.json").exists():
        (unit_dir / "FAILED.json").unlink()
    return {"status": "completed", "unit_dir": str(unit_dir), "spec": spec, "done": done, "report": report}


def old_run_report(
    binary: Path,
    candidate: str,
    out_path: Path,
    log_path: Path,
    *,
    trajectories: int = 8,
    steps: int = 384,
    seed: int = 1101,
) -> dict[str, Any]:
    command = [
        str(binary),
        "run",
        "--protocol",
        str(OLD_PROTOCOL),
        "--candidate",
        candidate,
        "--stage",
        "probe-old",
        "--split",
        "smoke",
        "--trajectories",
        str(trajectories),
        "--steps",
        str(steps),
        "--blocks",
        "5",
        "--budget-fraction",
        "1.0",
        "--seed",
        str(seed),
        "--learning-rate",
        "0.01",
        "--out",
        str(out_path),
    ]
    result = run_process(command, log_path, timeout=300)
    if result["exit_code"] != 0 or not out_path.exists():
        raise RuntimeError(f"old baseline run failed for {candidate}: {result}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def cmd_probe(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = Path(args.protocol)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    binary = Path(args.binary)
    probe_dir = out_dir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema": "rillml-1.11-probe-v1",
        "created_at": now_iso(),
        "protocol_sha256": hashes["protocol_sha256"],
        "code_hash": hashes["code_hash"],
        "machine": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "loadavg": list(os.getloadavg()),
        },
    }

    # 1) Minimal baseline with the old v1.3 generator and old protocol/command.
    old_baselines = {}
    for candidate in ["strong_simple", "discounted_linucb", "mlp_capacity_small"]:
        report_path = probe_dir / f"old-baseline-{candidate}.json"
        report = old_run_report(
            binary,
            candidate,
            report_path,
            probe_dir / f"old-baseline-{candidate}.log",
        )
        per_family_gap = {}
        for family in report["families"]:
            gap = (family["oracle_sum"] - family["random_sum"]) / max(1, family["steps"])
            per_family_gap[family["family"]] = {
                "random_oracle_gap": gap,
                "normalized_utility": family["normalized_utility"],
                "steps": family["steps"],
                "feedback": family["feedback"],
                "missing_feedback": family["missing_feedback"],
                "duplicates_skipped": family["duplicates_skipped"],
            }
        feedback_ok = all(
            family["feedback"] + family["missing_feedback"] == family["steps"]
            for family in report["families"]
        )
        old_baselines[candidate] = {
            "steps": report["steps"],
            "primary_metric": report["primary_metric"],
            "neural_domain_metric": report["neural_domain_metric"],
            "feedback_accounting_ok": feedback_ok,
            "per_family": per_family_gap,
            "wall_ms": report["wall_ms"],
            "steps_per_second": report["steps_per_second"],
            "max_rss_kib": report["max_rss_kib"],
        }
    summary["old_baseline"] = old_baselines

    # 2) Minimal research sample per group to measure throughput and sizes.
    timing = {}
    for group in args.groups.split(","):
        group = group.strip()
        if not group:
            continue
        for label, split, families, research in [
            ("main", "dev11-pilot", ALL_MAIN_FAMILIES, []),
            ("research", "research-pilot", [], RESEARCH_FAMILIES),
        ]:
            spec = make_unit_spec(
                stage="probe",
                split=split,
                candidate=group,
                seed=1101,
                trajectories=8,
                steps=384,
                blocks=5,
                families=families,
                research_families=research,
                learning_rate=0.01,
                protocol=protocol,
                hashes=hashes,
                binary=binary,
                protocol_path=protocol_path,
            )
            result = run_unit(spec, probe_dir, timeout=120)
            if result["status"] == "failed":
                timing[f"{group}:{label}"] = {"status": "failed", "result": result["result"]}
                continue
            report = result.get("report") or json.loads(
                (Path(result["unit_dir"]) / "report.json").read_text(encoding="utf-8")
            )
            timing[f"{group}:{label}"] = {
                "status": result["status"],
                "steps": report["steps"],
                "wall_ms": report["wall_ms"],
                "steps_per_second": report["steps_per_second"],
                "max_rss_kib": report["max_rss_kib"],
                "report_bytes": (Path(result["unit_dir"]) / "report.json").stat().st_size,
                "state_bytes": report["state_bytes"],
                "export_bytes": report["export_bytes"],
            }
    summary["timing"] = timing
    # Estimate full screen: 5 seeds x groups x (1,584,000 main + 576,000 research).
    estimated_seconds = 0.0
    per_group_seconds = {}
    for group in args.groups.split(","):
        group = group.strip()
        if not group:
            continue
        seconds = 0.0
        for label, budget in [("main", 1_584_000), ("research", 576_000)]:
            entry = timing.get(f"{group}:{label}", {})
            rate = entry.get("steps_per_second", 0.0)
            if rate and rate > 0:
                seconds += 5 * budget / rate
        per_group_seconds[group] = seconds
        estimated_seconds += seconds
    summary["estimate_full_screen_seconds"] = estimated_seconds
    summary["estimate_per_group_seconds"] = per_group_seconds
    atomic_write_json(probe_dir / "probe.json", summary)
    print(json.dumps({"old_baseline_ok": all(v["feedback_accounting_ok"] for v in old_baselines.values()), "estimate_full_screen_seconds": estimated_seconds}, ensure_ascii=False))
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    protocol_path = Path(args.protocol)
    binary = Path(args.binary)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    pilot_dir = out_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    splits = [
        ("dev11-main", "dev11", ALL_MAIN_FAMILIES, []),
        ("dev11-validation-main", "dev11-validation", ALL_MAIN_FAMILIES, []),
        ("dev11-pilot-main", "dev11-pilot", ALL_MAIN_FAMILIES, []),
        ("research-dev11", "research-dev11", [], RESEARCH_FAMILIES),
        ("research-dev11-validation", "research-dev11-validation", [], RESEARCH_FAMILIES),
        ("research-pilot", "research-pilot", [], RESEARCH_FAMILIES),
    ]
    all_passed = True
    combined = {"schema": "rillml-1.11-pilot-bundle-v1", "created_at": now_iso(), "splits": {}}
    for label, split, families, research in splits:
        out_path = pilot_dir / f"{label}.json"
        command = [
            str(binary),
            "research-pilot",
            "--protocol",
            str(protocol_path),
            "--split",
            split,
            "--trajectories",
            str(args.trajectories),
            "--steps",
            str(args.steps),
            "--generator",
            protocol["dataset"]["generator"],
            "--out",
            str(out_path),
        ]
        command += ["--families", ",".join(families) if families else "none"]
        command += ["--research-families", ",".join(research) if research else "none"]
        result = run_process(command, pilot_dir / f"{label}.log", timeout=600)
        if result["exit_code"] != 0 or not out_path.exists():
            combined["splits"][label] = {"status": "failed", "result": result}
            all_passed = False
            continue
        report = json.loads(out_path.read_text(encoding="utf-8"))
        combined["splits"][label] = report
        all_passed &= bool(report.get("passed"))
        print(f"pilot {label}: passed={report.get('passed')} fallback={report.get('fallback_count')}")
    combined["passed"] = all_passed
    combined["protocol_sha256"] = hashes["protocol_sha256"]
    atomic_write_json(pilot_dir / "pilot.json", combined)
    return 0 if all_passed else 1


def cmd_quality(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    protocol_path = Path(args.protocol)
    binary = Path(args.binary)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    corpus_dir = out_dir / "corpus" / "dev11"
    quality_dir = out_dir / "quality"
    quality_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_dir / "manifest-dev11.json"
    if args.regenerate or not manifest_path.exists():
        command = [
            str(binary),
            "generate",
            "--protocol",
            str(protocol_path),
            "--split",
            "dev11",
            "--out",
            str(corpus_dir),
            "--trajectories",
            str(protocol["splits"]["dev11"]["trajectories_per_family"]),
            "--steps",
            str(protocol["splits"]["dev11"]["steps_per_trajectory"]),
            "--blocks",
            str(protocol["splits"]["dev11"]["blocks"]),
            "--shard-steps",
            "200000",
        ]
        result = run_process(command, quality_dir / "generate-dev11.log", timeout=1800)
        if result["exit_code"] != 0:
            print(f"generate failed: {result}")
            return 1
    quality_path = quality_dir / "dev11-quality.json"
    command = [
        str(binary),
        "quality",
        "--protocol",
        str(protocol_path),
        "--dataset",
        str(corpus_dir),
        "--split",
        "dev11",
        "--max-trajectories",
        "24",
        "--out",
        str(quality_path),
        "--strict",
    ]
    result = run_process(command, quality_dir / "quality-dev11.log", timeout=600)
    if result["exit_code"] != 0:
        print(f"quality failed: {result}")
        return 1
    report = json.loads(quality_path.read_text(encoding="utf-8"))
    # Add protocol/code hash record alongside the report.
    atomic_write_json(
        quality_dir / "quality-dev11-meta.json",
        {
            "protocol_sha256": hashes["protocol_sha256"],
            "code_hash": hashes["code_hash"],
            "generator": protocol["dataset"]["generator"],
            "passed": report.get("passed"),
            "corpus_manifest_sha256": sha256_file(manifest_path),
        },
    )
    print(f"quality dev11 passed={report.get('passed')}")
    return 0 if report.get("passed") else 1


def cmd_smoke(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    protocol_path = Path(args.protocol)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    binary = Path(args.binary)
    smoke_dir = out_dir / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    summary: dict[str, Any] = {
        "schema": "rillml-1.11-smoke-v1",
        "created_at": now_iso(),
        "protocol_sha256": hashes["protocol_sha256"],
        "code_hash": hashes["code_hash"],
        "seed": args.seed,
        "trajectories": args.trajectories,
        "steps": args.steps,
        "groups": groups,
    }

    # Old command compatibility check (tiny old-protocol run).
    old_out = smoke_dir / "old-command-smoke.json"
    try:
        old_report = old_run_report(
            binary,
            "strong_simple",
            old_out,
            smoke_dir / "old-command-smoke.log",
            trajectories=1,
            steps=16,
            seed=args.seed,
        )
        old_ok = (
            old_report.get("schema") == "rillml-intelligence-run-v1"
            and all(
                f["feedback"] + f["missing_feedback"] == f["steps"]
                for f in old_report.get("families", [])
            )
        )
        summary["old_command_compatibility"] = {
            "passed": old_ok,
            "steps": old_report.get("steps"),
            "primary_metric": old_report.get("primary_metric"),
        }
    except Exception as exc:
        summary["old_command_compatibility"] = {"passed": False, "error": str(exc)}
        old_ok = False

    # Determinism: run all groups and both family sets twice in separate dirs.
    run_sets = {"a": smoke_dir / "units-a", "b": smoke_dir / "units-b"}
    results: dict[str, dict[str, Any]] = {"a": {}, "b": {}}
    for label, base in run_sets.items():
        for group in groups:
            for kind, split, families, research in [
                ("main", "dev11-pilot", ALL_MAIN_FAMILIES, []),
                ("research", "research-pilot", [], RESEARCH_FAMILIES),
            ]:
                spec = make_unit_spec(
                    stage="smoke",
                    split=split,
                    candidate=group,
                    seed=args.seed,
                    trajectories=args.trajectories,
                    steps=args.steps,
                    blocks=5,
                    families=families,
                    research_families=research,
                    learning_rate=0.01,
                    protocol=protocol,
                    hashes=hashes,
                    binary=binary,
                    protocol_path=protocol_path,
                )
                result = run_unit(spec, base, timeout=120)
                if result["status"] not in {"completed", "skipped_complete"}:
                    raise RuntimeError(f"smoke run failed: {group} {kind} {result}")
                report = result.get("report") or json.loads(
                    (Path(result["unit_dir"]) / "report.json").read_text(encoding="utf-8")
                )
                results[label][f"{group}:{kind}"] = report

    def deterministic_view(report: dict[str, Any]) -> dict[str, Any]:
        keys = [
            "candidate",
            "seed",
            "steps",
            "decisions",
            "feedback",
            "duplicates_skipped",
            "missing_feedback",
            "utility_sum",
            "oracle_sum",
            "random_sum",
            "normalized_utility",
            "primary_metric",
            "neural_domain_metric",
            "per_family_metric",
            "trace_sha256",
            "drift_events_detected",
            "true_drift_events",
            "recovered_drift_events",
            "network_parameters",
            "parameter_count",
            "model_bytes",
            "state_bytes",
            "export_bytes",
        ]
        view = {key: report.get(key) for key in keys}
        view["families"] = [
            {
                key: family.get(key)
                for key in [
                    "family",
                    "steps",
                    "decisions",
                    "feedback",
                    "duplicates_skipped",
                    "missing_feedback",
                    "utility_sum",
                    "oracle_sum",
                    "random_sum",
                    "normalized_utility",
                    "blocks",
                    "drift_events_detected",
                    "true_drift_events",
                    "recovered_drift_events",
                    "recovery_steps_mean",
                ]
            }
            for family in report.get("families", [])
        ]
        return view

    mismatches = []
    for key in sorted(results["a"]):
        left = deterministic_view(results["a"][key])
        right = deterministic_view(results["b"][key])
        if left != right:
            mismatches.append(key)
    summary["repeat_determinism"] = {
        "passed": len(mismatches) == 0,
        "units_compared": len(results["a"]),
        "mismatches": mismatches,
        "trace_hashes": {
            key: results["a"][key]["trace_sha256"] for key in sorted(results["a"])
        },
    }

    # Interruption / resume test with a longer single unit.
    interrupt_base = smoke_dir / "interrupt"
    if interrupt_base.exists():
        shutil.rmtree(interrupt_base)
    fresh_base = smoke_dir / "interrupt-fresh"
    if fresh_base.exists():
        shutil.rmtree(fresh_base)
    interrupt_spec = make_unit_spec(
        stage="smoke-interrupt",
        split="dev11-pilot",
        candidate="B2",
        seed=args.seed,
        trajectories=32,
        steps=384,
        blocks=5,
        families=ALL_MAIN_FAMILIES,
        research_families=[],
        learning_rate=0.01,
        protocol=protocol,
        hashes=hashes,
        binary=binary,
        protocol_path=protocol_path,
    )
    interrupted = run_unit(interrupt_spec, interrupt_base, interrupt_after=0.25)
    unit_dir = Path(interrupted["unit_dir"])
    incomplete_after_kill = not (unit_dir / "DONE.json").exists()
    resumed = run_unit(interrupt_spec, interrupt_base, timeout=300)
    resumed_again = run_unit(interrupt_spec, interrupt_base, timeout=300)
    fresh = run_unit(interrupt_spec, fresh_base, timeout=300)
    resumed_report = resumed.get("report") or json.loads(
        (unit_dir / "report.json").read_text(encoding="utf-8")
    )
    fresh_report = fresh.get("report") or json.loads(
        (Path(fresh["unit_dir"]) / "report.json").read_text(encoding="utf-8")
    )
    completed_units = list((interrupt_base / "units").glob("*/DONE.json"))
    summary["interrupt_resume"] = {
        "passed": (
            interrupted["status"] == "interrupted"
            and incomplete_after_kill
            and resumed["status"] == "completed"
            and resumed_again["status"] == "skipped_complete"
            and resumed_report["trace_sha256"] == fresh_report["trace_sha256"]
            and len(completed_units) == 1
        ),
        "interrupted_status": interrupted["status"],
        "incomplete_after_kill": incomplete_after_kill,
        "interrupted_wall_seconds": interrupted.get("result", {}).get("wall_seconds"),
        "resume_status": resumed["status"],
        "resume_again_status": resumed_again["status"],
        "resumed_trace": resumed_report["trace_sha256"],
        "fresh_trace": fresh_report["trace_sha256"],
        "completed_units_after_resume": len(completed_units),
        "resumed_steps": resumed_report["steps"],
    }

    summary["passed"] = bool(
        old_ok
        and summary["repeat_determinism"]["passed"]
        and summary["interrupt_resume"]["passed"]
    )
    atomic_write_json(smoke_dir / "summary.json", summary)
    print(json.dumps({"smoke_passed": summary["passed"], "repeat": summary["repeat_determinism"]["passed"], "resume": summary["interrupt_resume"]["passed"], "old_command": old_ok}, ensure_ascii=False))
    return 0 if summary["passed"] else 1


def build_screen_specs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    protocol_path = Path(args.protocol)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    binary = Path(args.binary)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    steps = args.steps
    main_traj = args.budget // (steps * len(ALL_MAIN_FAMILIES))
    main_budget = main_traj * steps * len(ALL_MAIN_FAMILIES)
    research_traj = args.research_budget // (steps * len(RESEARCH_FAMILIES))
    research_budget = research_traj * steps * len(RESEARCH_FAMILIES)
    specs: list[dict[str, Any]] = []
    for group in groups:
        for seed in seeds:
            specs.append(
                make_unit_spec(
                    stage=args.stage,
                    split=args.split,
                    candidate=group,
                    seed=seed,
                    trajectories=main_traj,
                    steps=steps,
                    blocks=args.blocks,
                    families=ALL_MAIN_FAMILIES,
                    research_families=[],
                    learning_rate=args.learning_rate,
                    protocol=protocol,
                    hashes=hashes,
                    binary=binary,
                    protocol_path=protocol_path,
                )
            )
    if research_traj > 0:
        for group in groups:
            for seed in seeds:
                specs.append(
                    make_unit_spec(
                        stage=args.research_stage,
                        split=args.research_split,
                        candidate=group,
                        seed=seed,
                        trajectories=research_traj,
                        steps=steps,
                        blocks=args.blocks,
                        families=[],
                        research_families=RESEARCH_FAMILIES,
                        learning_rate=args.learning_rate,
                        protocol=protocol,
                        hashes=hashes,
                        binary=binary,
                        protocol_path=protocol_path,
                    )
                )
    meta = {
        "budget_requested": args.budget,
        "budget_actual": main_budget,
        "research_budget_requested": args.research_budget,
        "research_budget_actual": research_budget,
        "main_trajectories": main_traj,
        "research_trajectories": research_traj,
        "steps": steps,
        "blocks": args.blocks,
        "groups": groups,
        "seeds": seeds,
    }
    return specs, hashes, meta


def execute_screen(args: argparse.Namespace, resume: bool = False) -> int:
    out_dir = Path(args.out_dir)
    screen_dir = out_dir / "screen"
    screen_dir.mkdir(parents=True, exist_ok=True)
    specs, hashes, meta = build_screen_specs(args)
    start = time.time()
    completed = 0
    skipped = 0
    failed = 0
    pending: list[str] = []
    records: list[dict[str, Any]] = []
    max_seconds = args.max_seconds if args.max_seconds and args.max_seconds > 0 else None
    stop_reason = None
    for index, spec in enumerate(specs):
        name = unit_name(spec)
        if max_seconds is not None:
            elapsed = time.time() - start
            remaining = max_seconds - elapsed
            if remaining <= 2.0:
                stop_reason = "max_seconds_reached"
                pending = [unit_name(s) for s in specs[index:]]
                break
            timeout = remaining
        else:
            timeout = None
        result = run_unit(spec, out_dir, timeout=timeout)
        status = result["status"]
        if status == "skipped_complete":
            skipped += 1
        elif status == "completed":
            completed += 1
        else:
            failed += 1
        records.append(
            {
                "unit": name,
                "candidate": spec["candidate"],
                "seed": spec["seed"],
                "split": spec["split"],
                "stage": spec["stage"],
                "steps": spec["expected_steps"],
                "status": status,
                "wall_seconds": result.get("done", {}).get("wall_seconds")
                or result.get("result", {}).get("wall_seconds"),
            }
        )
        if status == "failed":
            if result.get("result", {}).get("timed_out"):
                stop_reason = "unit_timed_out"
                pending = [unit_name(s) for s in specs[index + 1 :]]
                break
        elapsed = time.time() - start
        print(
            f"[{index + 1}/{len(specs)}] {status:16s} {name} elapsed={elapsed:.1f}s",
            flush=True,
        )
    manifest = {
        "schema": "rillml-1.11-screen-manifest-v1",
        "created_at": now_iso(),
        "protocol_sha256": hashes["protocol_sha256"],
        "code_hash": hashes["code_hash"],
        "meta": meta,
        "resume_mode": resume,
        "completed_this_invocation": completed,
        "skipped_complete": skipped,
        "failed": failed,
        "pending": pending,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.time() - start,
        "records": records,
        "resume_command": "python3 research/1.11-intelligence/tools/research_cli.py resume "
        + " ".join(
            [
                f"--out-dir {args.out_dir}",
                f"--protocol {args.protocol}",
                f"--binary {args.binary}",
                f"--groups {args.groups}",
                f"--seeds {args.seeds}",
                f"--budget {args.budget}",
                f"--research-budget {args.research_budget}",
                f"--steps {args.steps}",
                f"--blocks {args.blocks}",
                f"--stage {args.stage}",
                f"--split {args.split}",
                f"--research-stage {args.research_stage}",
                f"--research-split {args.research_split}",
                f"--learning-rate {args.learning_rate}",
                f"--max-seconds {args.max_seconds}",
            ]
        ),
    }
    atomic_write_json(screen_dir / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "completed": completed,
                "skipped": skipped,
                "failed": failed,
                "pending": len(pending),
                "stop_reason": stop_reason,
                "elapsed_seconds": manifest["elapsed_seconds"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if failed == 0 and not pending else 2


def cmd_screen(args: argparse.Namespace) -> int:
    return execute_screen(args, resume=False)


def cmd_resume(args: argparse.Namespace) -> int:
    return execute_screen(args, resume=True)


def collect_completed_units(out_dir: Path) -> list[dict[str, Any]]:
    units_dir = out_dir / "units"
    entries = []
    if not units_dir.exists():
        return entries
    for unit_dir in sorted(units_dir.iterdir()):
        if not unit_dir.is_dir():
            continue
        done = verify_done(unit_dir)
        if done is None:
            continue
        spec = json.loads((unit_dir / "spec.json").read_text(encoding="utf-8"))
        report = json.loads((unit_dir / "report.json").read_text(encoding="utf-8"))
        entries.append({"unit_dir": unit_dir, "done": done, "spec": spec, "report": report})
    return entries


def run_research_analyze(
    binary: Path,
    protocol_path: Path,
    runs_dir: Path,
    baseline: str,
    families: list[str],
    split: str,
    out_path: Path,
) -> dict[str, Any]:
    command = [
        str(binary),
        "research-analyze",
        "--protocol",
        str(protocol_path),
        "--runs",
        str(runs_dir),
        "--baseline",
        baseline,
        "--families",
        ",".join(families),
        "--split",
        split,
        "--resamples",
        "10000",
        "--out",
        str(out_path),
    ]
    result = run_process(command, out_path.with_suffix(".log"), timeout=600)
    if result["exit_code"] != 0 or not out_path.exists():
        raise RuntimeError(f"research-analyze failed: {result}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def cmd_report(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)
    report_dir = Path(args.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = Path(args.protocol)
    protocol = load_protocol(protocol_path)
    hashes = compute_hashes(protocol_path)
    binary = Path(args.binary)

    units = collect_completed_units(out_dir)
    # Copy analysis inputs into clean per-split directories.
    analysis_dirs = out_dir / "analysis"
    for split in ["dev11", "research-dev11", "dev11-validation", "research-dev11-validation"]:
        split_dir = analysis_dirs / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        seen = set()
        for entry in units:
            spec = entry["spec"]
            if spec["split"] != split:
                continue
            key = (spec["candidate"], spec["seed"])
            if key in seen:
                continue
            seen.add(key)
            target = split_dir / f"{spec['candidate']}-{spec['seed']}.json"
            shutil.copy2(entry["unit_dir"] / "report.json", target)

    analyses: dict[str, Any] = {}
    analysis_plan = [
        ("dev11", "primary_vs_B0", "B0", PRIMARY_FAMILIES),
        ("dev11", "neural_vs_B1", "B1", NEURAL_FAMILIES),
        ("dev11", "all_vs_B2", "B2", ALL_MAIN_FAMILIES),
        ("research-dev11", "research_vs_B2", "B2", RESEARCH_FAMILIES),
        ("research-dev11", "research_vs_B0", "B0", RESEARCH_FAMILIES),
        ("research-dev11", "research_vs_B1", "B1", RESEARCH_FAMILIES),
        ("dev11-validation", "validation_primary_vs_B0", "B0", PRIMARY_FAMILIES),
        ("dev11-validation", "validation_neural_vs_B1", "B1", NEURAL_FAMILIES),
        ("dev11-validation", "validation_all_vs_B2", "B2", ALL_MAIN_FAMILIES),
        ("research-dev11-validation", "validation_research_vs_B2", "B2", RESEARCH_FAMILIES),
    ]
    for split, label, baseline, families in analysis_plan:
        split_dir = analysis_dirs / split
        if not any(split_dir.glob("*.json")):
            continue
        try:
            analysis = run_research_analyze(
                binary,
                protocol_path,
                split_dir,
                baseline,
                families,
                split,
                results_dir / f"analysis_{label}.json",
            )
            analyses[label] = analysis
        except Exception as exc:
            analyses[label] = {"error": str(exc)}

    # runs.csv
    runs_rows = []
    for entry in units:
        spec = entry["spec"]
        report = entry["report"]
        done = entry["done"]
        runs_rows.append(
            {
                "unit": unit_name(spec),
                "stage": spec["stage"],
                "split": spec["split"],
                "candidate": spec["candidate"],
                "seed": spec["seed"],
                "steps": report.get("steps"),
                "trajectories_per_family": spec["trajectories"],
                "steps_per_trajectory": spec["steps"],
                "blocks": spec["blocks"],
                "status": "completed",
                "wall_seconds": done.get("wall_seconds"),
                "steps_per_second": report.get("steps_per_second"),
                "max_rss_kib": report.get("max_rss_kib"),
                "network_parameters": report.get("network_parameters"),
                "parameter_count": report.get("parameter_count"),
                "model_bytes": report.get("model_bytes"),
                "state_bytes": report.get("state_bytes"),
                "export_bytes": report.get("export_bytes"),
                "decision_p50_us": report.get("decision_p50_us"),
                "decision_p95_us": report.get("decision_p95_us"),
                "learn_p50_us": report.get("learn_p50_us"),
                "learn_p95_us": report.get("learn_p95_us"),
                "normalized_utility": report.get("normalized_utility"),
                "primary_metric": report.get("primary_metric"),
                "neural_domain_metric": report.get("neural_domain_metric"),
                "drift_events_detected": report.get("drift_events_detected"),
                "true_drift_events": report.get("true_drift_events"),
                "recovery_steps_mean": report.get("recovery_steps_mean"),
                "recovery_steps_median": report.get("recovery_steps_median"),
                "trace_sha256": report.get("trace_sha256"),
                "report_sha256": done.get("report_sha256"),
            }
        )
    with (results_dir / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs_rows[0].keys()) if runs_rows else ["unit"])
        writer.writeheader()
        writer.writerows(runs_rows)

    # per_family.csv
    per_family_rows = []
    for label, analysis in analyses.items():
        if not isinstance(analysis, dict) or "candidates" not in analysis:
            continue
        for candidate, payload in analysis["candidates"].items():
            for family, breakdown in payload.get("family_breakdown", {}).items():
                per_family_rows.append(
                    {
                        "analysis": label,
                        "baseline": payload.get("baseline"),
                        "candidate": candidate,
                        "family": family,
                        "candidate_mean": breakdown.get("candidate_mean"),
                        "baseline_mean": breakdown.get("baseline_mean"),
                        "delta": breakdown.get("delta"),
                        "relative_delta": breakdown.get("relative_delta"),
                        "seed_wins": breakdown.get("seed_wins"),
                        "seed_total": breakdown.get("seed_total"),
                        "overall_relative_delta": payload.get("relative_delta"),
                        "overall_relative_ci_low": payload.get("relative_ci_low"),
                        "overall_seed_wins": payload.get("seed_wins"),
                        "overall_seed_total": payload.get("seed_total"),
                        "worst_family": payload.get("worst_family"),
                        "worst_family_delta": payload.get("worst_family_delta"),
                        "gate_passed": payload.get("gate_passed"),
                    }
                )
    with (results_dir / "per_family.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "analysis",
            "baseline",
            "candidate",
            "family",
            "candidate_mean",
            "baseline_mean",
            "delta",
            "relative_delta",
            "seed_wins",
            "seed_total",
            "overall_relative_delta",
            "overall_relative_ci_low",
            "overall_seed_wins",
            "overall_seed_total",
            "worst_family",
            "worst_family_delta",
            "gate_passed",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_family_rows)

    # Aggregate summary.json
    extras = {}
    for name, path in [
        ("probe", out_dir / "probe" / "probe.json"),
        ("pilot", out_dir / "pilot" / "pilot.json"),
        ("quality", out_dir / "quality" / "dev11-quality.json"),
        ("quality_meta", out_dir / "quality" / "quality-dev11-meta.json"),
        ("smoke", out_dir / "smoke" / "summary.json"),
        ("screen_manifest", out_dir / "screen" / "manifest.json"),
        ("tests", results_dir / "tests-summary.json"),
        ("environment", results_dir / "environment.json"),
    ]:
        if path.exists():
            extras[name] = json.loads(path.read_text(encoding="utf-8"))
    summary = {
        "schema": "rillml-1.11-summary-v1",
        "created_at": now_iso(),
        "protocol_sha256": hashes["protocol_sha256"],
        "code_hash": hashes["code_hash"],
        "data_version": hashes["data_version"],
        "binary_sha256": hashes["binary_sha256"],
        "completed_units": len(units),
        "analyses": analyses,
        "extras": extras,
    }
    atomic_write_json(results_dir / "summary.json", summary)
    write_report(report_dir / "REPORT.md", summary, units, results_dir)
    print(f"report written: {report_dir / 'REPORT.md'} units={len(units)} analyses={len(analyses)}")
    return 0


def fmt(value: Any, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        if signed:
            return f"{value:+.{digits}f}"
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: Any, digits: int = 2, signed: bool = True) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value * 100:+.{digits}f}%" if signed else f"{value * 100:.{digits}f}%"
    return str(value)


def analysis_table(analysis: dict[str, Any], candidate_filter: list[str] | None = None) -> list[str]:
    lines = []
    lines.append(
        "| 候选 | 均值(候选) | 均值(基线) | 绝对差 | 相对变化 | 95% 相对下界 | 配对胜出 | 最差族(Δ) | 门禁 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for candidate, payload in sorted(analysis.get("candidates", {}).items()):
        if candidate_filter is not None and candidate not in candidate_filter:
            continue
        lines.append(
            "| {c} | {mc} | {mb} | {md} | {rd} | {ci} | {wins}/{total} | {wf} ({wfd}) | {gate} |".format(
                c=candidate,
                mc=fmt(payload.get("mean_candidate")),
                mb=fmt(payload.get("mean_baseline")),
                md=fmt(payload.get("mean_delta"), signed=True),
                rd=pct(payload.get("relative_delta")),
                ci=pct(payload.get("relative_ci_low")),
                wins=payload.get("seed_wins"),
                total=payload.get("seed_total"),
                wf=payload.get("worst_family"),
                wfd=fmt(payload.get("worst_family_delta"), signed=True),
                gate="通过" if payload.get("gate_passed") else "未通过",
            )
        )
    return lines


def family_table(analysis: dict[str, Any], candidate: str) -> list[str]:
    payload = analysis.get("candidates", {}).get(candidate)
    if not payload:
        return []
    lines = [
        f"#### {candidate} 相对 {payload.get('baseline')} 分族",
        "",
        "| 任务族 | 候选均值 | 基线均值 | Δ | 相对变化 | 配对种子胜出 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family, row in sorted(payload.get("family_breakdown", {}).items()):
        lines.append(
            "| {f} | {cm} | {bm} | {d} | {rd} | {w}/{t} |".format(
                f=family,
                cm=fmt(row.get("candidate_mean")),
                bm=fmt(row.get("baseline_mean")),
                d=fmt(row.get("delta"), signed=True),
                rd=pct(row.get("relative_delta")),
                w=row.get("seed_wins"),
                t=row.get("seed_total"),
            )
        )
    return lines


def write_report(path: Path, summary: dict[str, Any], units: list[dict[str, Any]], results_dir: Path) -> None:
    analyses = summary.get("analyses", {})
    extras = summary.get("extras", {})
    lines: list[str] = []
    lines.append("# RillML 1.11 云端智能策略实验报告（中文）")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{summary.get('created_at')}")
    lines.append(f"- 协议文件：`research/1.11-intelligence/protocol/protocol-dev-v18.json`")
    lines.append(f"- 协议 SHA-256：`{summary.get('protocol_sha256')}`")
    lines.append(f"- 代码哈希：`{summary.get('code_hash')}`")
    lines.append(f"- 数据版本：`{summary.get('data_version')}`")
    lines.append(f"- 已完成实验单元数：{summary.get('completed_units')}")
    lines.append("")
    lines.append("## 1. 基线核对、环境与口径")
    lines.append("")
    env = extras.get("environment", {})
    if env:
        lines.append(f"- 机器：{env.get('machine', '见 environment.json')}")
        lines.append(f"- 资源实测：{json.dumps(env.get('resources', {}), ensure_ascii=False)}")
        lines.append(f"- 工具链：{json.dumps(env.get('toolchain', {}), ensure_ascii=False)}")
    lines.append("- 基线核对：现有克隆本地无 tag，HEAD 为单提交 `e5bfa50`（shallow，main）；远端 tag `v1.10.0` 指向 `9dc3dabb75883d13185e70b8f05d2a22b2c7b5fc`。两者差异仅 `.github/workflows/pipeline.yml` 5 行与 `research/1.10-intelligence/report/REPORT-dev3.md` 审计文档；未混用基线。")
    lines.append("- 工作分支：`research/1.11-intelligence`，基于 `v1.10.0`（`9dc3dabb...`）本地提交，未推送远端。")
    lines.append("- 旧命令基线测试：`cargo test --locked -p rill-intelligence -j 1` 61 passed；suite 的 `--locked` 因基线 `Cargo.lock` 记录 `rill-intelligence 0.1.0` 与 workspace `1.10.0` 不一致而失败（真实报错已记录），使用 `--offline` 临时更新路径包版本后 24 passed（含新增 10 个研究测试），最终未提交 lock 变更。")
    lines.append("- 链接器：系统 PATH 无 `cc`，使用用户目录隔离工具链 `/home/trae/bin/cc`（包装 sysroot gcc-12），未修改系统环境。")
    lines.append("- 统计口径：块 -> 任务族等权 -> 种子等权；分层配对 bootstrap 10,000 次；种子 1101/2202/3303/4404/5505；主预算 1,584,000 交互/策略/种子（D01–D11）；独立场景 T0–T3 预算 576,000 交互/策略/种子，单独报告且不计入旧口径主指标。")
    lines.append("- oracle 仅用于事后诊断、数据质量与漂移恢复度量，不进入策略决策。")
    lines.append("")

    lines.append("## 2. 预注册协议与实现")
    lines.append("")
    lines.append("- 分组：B0=`strong_simple`；B1=`discounted_linucb`（beta=0.5）；B2=`mlp_capacity_small`（h24 residual TinyMLP，seed^0x55）；B2R=同架构无增强对照（研究 WideMlp h24/24 输入）；F=变化率+缺失掩码+新鲜度（输入 38）；M=短/中/长 EMA+波动（输入 48）；FM=输入 62；FMD=FM+双侧 Page-Hinkley/CUSUM 漂移检测（64 样本参考窗，lambda=6.0，delta=0.5，冷却 64，遗忘收缩 0.5，单轨迹最多 8 次有界遗忘）。")
    lines.append("- 研究策略使用独立 `WideMlp`，保留原 18 维上下文与 6 维动作 one-hot 槽，不截断；单元测试验证 24 输入时与 1.10 `TinyMlp` 逐位一致，且 B2R 与 B2 决策/回报逐位一致。")
    lines.append("- 环境外生随机流由 split/family/block/trajectory 种子派生，与策略探索随机流（model_seed）分离；同种子跨策略共享探索随机流。")
    lines.append("- 每轨迹调用 `reset_trajectory` 清空时序 EMA/变化率/反馈新鲜度/PH 状态与去重环，保留已学参数以维持 1.584M 交互在线学习预算；状态固定大小，无无界回放。")
    lines.append("- 反馈规则沿用 1.10：决策时快照，按实际到达顺序处理，重复反馈跳过，丢弃反馈不投递，缺失奖励不更新，合法零奖励更新一次。")
    lines.append("- 生成器 v1.4：全部任务族使用独立固定 pilot 流（96×128）检查参数平衡，拒绝支配率 >0.70 或随机-oracle 差距 <0.105，最多 64 次确定性尝试并记录拒绝次数；正式 split 不择优重抽。")
    lines.append("")

    lines.append("## 3. 数据质量与参数平衡（预冻结检查）")
    lines.append("")
    quality = extras.get("quality")
    if quality:
        lines.append(f"- 旧质量检查（dev11，生成器 v1.4，24 轨迹/族）：passed=`{quality.get('passed')}`")
        lines.append("")
        lines.append("| 族 | 轨迹 | 步数 | oracle 均值 | random 均值 | 差距 | context_gain | history_gain | 有效反馈率 | 支配率 | 通过 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for family in quality.get("families", []):
            lines.append(
                "| {f} | {t} | {s} | {mo} | {mr} | {gap} | {cg} | {hg} | {fr} | {dom} | {ok} |".format(
                    f=family.get("family"),
                    t=family.get("trajectories"),
                    s=family.get("steps"),
                    mo=fmt(family.get("mean_oracle_utility")),
                    mr=fmt(family.get("mean_random_utility")),
                    gap=fmt(family.get("random_oracle_gap")),
                    cg=fmt(family.get("context_gain")),
                    hg=fmt(family.get("history_gain")),
                    fr=fmt(family.get("effective_feedback_rate")),
                    dom=fmt(family.get("dominant_action_share")),
                    ok="是" if family.get("checks") and all(family["checks"].values()) else "否",
                )
            )
    else:
        lines.append("- 未找到 quality 结果文件（尚未执行 `quality` 子命令）。")
    lines.append("")
    pilot = extras.get("pilot")
    if pilot:
        lines.append(f"- 参数平衡审计汇总：passed=`{pilot.get('passed')}`（含 dev11、dev11-validation、dev11-pilot、research-dev11、research-dev11-validation、research-pilot 全部族）。")
        lines.append("")
        lines.append("| split | 族 | 类型 | 尝试次数 | 拒绝次数 | 支配拒绝 | 差距拒绝 | 支配率 | 随机-oracle 差距 | 回退最优 | 通过 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for label, split_report in sorted(pilot.get("splits", {}).items()):
            if not isinstance(split_report, dict) or "families" not in split_report:
                continue
            for family in split_report["families"]:
                audit = family.get("parameter_audit", {})
                lines.append(
                    "| {split} | {f} | {k} | {att} | {rej} | {rd} | {rg} | {dom} | {gap} | {fb} | {ok} |".format(
                        split=label,
                        f=family.get("family"),
                        k=family.get("kind"),
                        att=audit.get("attempts"),
                        rej=audit.get("rejected"),
                        rd=audit.get("rejected_dominance"),
                        rg=audit.get("rejected_gap"),
                        dom=fmt(audit.get("dominance")),
                        gap=fmt(audit.get("random_oracle_gap")),
                        fb="是" if audit.get("fell_back_to_best") else "否",
                        ok="是" if family.get("passed") else "否",
                    )
                )
        # Research-only quality rows
        lines.append("")
        lines.append("研究专用场景质量（独立报告，不计入旧口径主指标）：")
        lines.append("")
        lines.append("| split | 族 | oracle 均值 | random 均值 | 差距 | context_gain | history_gain | 支配率 | 通过 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for label, split_report in sorted(pilot.get("splits", {}).items()):
            if not isinstance(split_report, dict) or "families" not in split_report:
                continue
            for family in split_report["families"]:
                if family.get("kind") != "research":
                    continue
                lines.append(
                    "| {split} | {f} | {mo} | {mr} | {gap} | {cg} | {hg} | {dom} | {ok} |".format(
                        split=label,
                        f=family.get("family"),
                        mo=fmt(family.get("mean_oracle_utility")),
                        mr=fmt(family.get("mean_random_utility")),
                        gap=fmt(family.get("random_oracle_gap")),
                        cg=fmt(family.get("context_gain")),
                        hg=fmt(family.get("history_gain")),
                        dom=fmt(family.get("dominant_action_share")),
                        ok="是" if family.get("passed") else "否",
                    )
                )
    else:
        lines.append("- 未找到 pilot 结果文件（尚未执行 `pilot` 子命令）。")
    lines.append("")

    lines.append("## 4. Probe 与旧命令最小基线")
    lines.append("")
    probe = extras.get("probe")
    if probe:
        lines.append("| 旧候选 | 步数 | primary | neural | 反馈记账一致 | 步/秒 | 峰值 RSS(KiB) |")
        lines.append("|---|---:|---:|---:|---|---:|---:|")
        for candidate, row in sorted(probe.get("old_baseline", {}).items()):
            lines.append(
                f"| {candidate} | {row.get('steps')} | {fmt(row.get('primary_metric'))} | {fmt(row.get('neural_domain_metric'))} | {'是' if row.get('feedback_accounting_ok') else '否'} | {fmt(row.get('steps_per_second'), 0)} | {row.get('max_rss_kib')} |"
            )
        lines.append("")
        lines.append(f"- 最小样本估算整轮时间：{fmt(probe.get('estimate_full_screen_seconds'), 1)} 秒（按各组实测吞吐线性外推）。")
        lines.append("- 旧生成器最小基线逐族 oracle 差距（诊断用）：")
        lines.append("")
        lines.append("| 候选 | " + " | ".join(ALL_MAIN_FAMILIES) + " |")
        lines.append("|---|" + "---:|" * len(ALL_MAIN_FAMILIES))
        for candidate, row in sorted(probe.get("old_baseline", {}).items()):
            values = [
                fmt(row.get("per_family", {}).get(f, {}).get("random_oracle_gap"), 3)
                for f in ALL_MAIN_FAMILIES
            ]
            lines.append(f"| {candidate} | " + " | ".join(values) + " |")
    else:
        lines.append("- 未找到 probe 结果文件。")
    lines.append("")

    lines.append("## 5. 主结果：神经域相对 B1、主任务族相对 B0、增强组相对 B2")
    lines.append("")
    if "neural_vs_B1" in analyses:
        lines.append("### 5.1 神经域 D02/D03/D04/D06 相对 B1（`discounted_linucb`）")
        lines.append("")
        lines.extend(analysis_table(analyses["neural_vs_B1"]))
        lines.append("")
    if "primary_vs_B0" in analyses:
        lines.append("### 5.2 原协议九个产品主任务族 D01–D09 相对 B0（`strong_simple`）")
        lines.append("")
        lines.extend(analysis_table(analyses["primary_vs_B0"]))
        lines.append("")
    if "all_vs_B2" in analyses:
        lines.append("### 5.3 全部 D01–D11 相对 B2（`mlp_capacity_small`）")
        lines.append("")
        lines.extend(analysis_table(analyses["all_vs_B2"]))
        lines.append("")
        for candidate in ["B2R", "F", "M", "FM", "FMD"]:
            if candidate in analyses["all_vs_B2"].get("candidates", {}):
                lines.extend(family_table(analyses["all_vs_B2"], candidate))
                lines.append("")
    else:
        lines.append("- 尚无正式 dev11 分析结果。")
    lines.append("")

    lines.append("## 6. 独立时序场景 T0–T3（单独报告，不计入旧口径主指标）")
    lines.append("")
    for label, title in [
        ("research_vs_B2", "相对 B2"),
        ("research_vs_B0", "相对 B0"),
        ("research_vs_B1", "相对 B1"),
    ]:
        if label in analyses:
            lines.append(f"### T0–T3 {title}")
            lines.append("")
            lines.extend(analysis_table(analyses[label]))
            lines.append("")
            for candidate in ["B2R", "F", "M", "FM", "FMD"]:
                if candidate in analyses[label].get("candidates", {}):
                    lines.extend(family_table(analyses[label], candidate))
                    lines.append("")
    # Drift recovery table from raw research reports
    lines.append("### 漂移恢复与误报（T0–T3，FMD 与其他组对比）")
    lines.append("")
    lines.append("| 候选 | T0 漂移触发(误报) | T1 触发 | T2 触发 | T2 真实漂移 | T2 恢复事件 | 恢复步数均值 | 恢复步数中位 | T3 触发 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    research_units = [
        e for e in units if e["spec"]["split"] == "research-dev11" and e["spec"]["stage"] == "dev11-research"
    ]
    if not research_units:
        research_units = [e for e in units if e["spec"]["split"] == "research-dev11"]
    per_candidate: dict[str, dict[str, list[float]]] = {}
    for entry in research_units:
        candidate = entry["spec"]["candidate"]
        for family in entry["report"].get("families", []):
            bucket = per_candidate.setdefault(candidate, {}).setdefault(
                family["family"],
                {
                    "drift": [],
                    "true": [],
                    "recovered": [],
                    "mean": [],
                    "median": [],
                },
            )
            bucket["drift"].append(family.get("drift_events_detected", 0))
            bucket["true"].append(family.get("true_drift_events", 0))
            bucket["recovered"].append(family.get("recovered_drift_events", 0))
            if family.get("true_drift_events", 0) > 0:
                bucket["mean"].append(family.get("recovery_steps_mean", 0.0))
                bucket["median"].append(family.get("recovery_steps_median", 0.0))
    for candidate in sorted(per_candidate):
        fam = per_candidate[candidate]

        def avg(family_name: str, key: str) -> str:
            values = fam.get(family_name, {}).get(key, [])
            return fmt(sum(values) / len(values), 2) if values else "—"

        def total(family_name: str, key: str) -> str:
            values = fam.get(family_name, {}).get(key, [])
            return str(int(sum(values))) if values else "—"

        lines.append(
            f"| {candidate} | {total('T0', 'drift')} | {total('T1', 'drift')} | {total('T2', 'drift')} | {total('T2', 'true')} | {total('T2', 'recovered')} | {avg('T2', 'mean')} | {avg('T2', 'median')} | {total('T3', 'drift')} |"
        )
    lines.append("")

    lines.append("## 7. 成本与资源（正式 dev11 报告均值/峰值）")
    lines.append("")
    lines.append("| 候选 | 网络参数 | 总参数 | model_bytes | state_bytes | export_bytes | 决策 P50(µs) | 决策 P95(µs) | 学习 P50(µs) | 学习 P95(µs) | 步/秒 | 峰值 RSS(KiB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    resource_rows: dict[str, list[dict[str, Any]]] = {}
    for entry in units:
        if entry["spec"]["split"] not in {"dev11", "research-dev11"}:
            continue
        if entry["spec"]["stage"] not in {"dev11", "dev11-research"}:
            continue
        resource_rows.setdefault(entry["spec"]["candidate"], []).append(entry["report"])
    for candidate in sorted(resource_rows):
        reports = resource_rows[candidate]
        def mean_key(key: str) -> str:
            return fmt(sum(float(r.get(key, 0.0)) for r in reports) / len(reports), 2)
        def max_key(key: str) -> str:
            return str(max(int(r.get(key, 0)) for r in reports))
        first = reports[0]
        lines.append(
            "| {c} | {np} | {pc} | {mb} | {sb} | {eb} | {dp50} | {dp95} | {lp50} | {lp95} | {sps} | {rss} |".format(
                c=candidate,
                np=first.get("network_parameters"),
                pc=first.get("parameter_count"),
                mb=first.get("model_bytes"),
                sb=first.get("state_bytes"),
                eb=first.get("export_bytes"),
                dp50=mean_key("decision_p50_us"),
                dp95=mean_key("decision_p95_us"),
                lp50=mean_key("learn_p50_us"),
                lp95=mean_key("learn_p95_us"),
                sps=mean_key("steps_per_second"),
                rss=max_key("max_rss_kib"),
            )
        )
    lines.append("")

    lines.append("## 8. Smoke、中断恢复与测试")
    lines.append("")
    smoke = extras.get("smoke")
    if smoke:
        lines.append(f"- smoke 总结果：`{smoke.get('passed')}`；重复确定性：`{smoke.get('repeat_determinism', {}).get('passed')}`（比较 {smoke.get('repeat_determinism', {}).get('units_compared')} 个单元，忽略计时）；中断恢复：`{smoke.get('interrupt_resume', {}).get('passed')}`；旧命令兼容：`{smoke.get('old_command_compatibility', {}).get('passed')}`。")
        ir = smoke.get("interrupt_resume", {})
        lines.append(f"- 中断证据：终止后无 DONE=`{ir.get('incomplete_after_kill')}`，中断墙钟 {fmt(ir.get('interrupted_wall_seconds'), 3)}s；恢复状态 `{ir.get('resume_status')}`；再次调用 `{ir.get('resume_again_status')}`；恢复与全新运行 trace 一致=`{ir.get('resumed_trace') == ir.get('fresh_trace')}`；完成单元数 {ir.get('completed_units_after_resume')}。")
    else:
        lines.append("- 未找到 smoke 结果文件。")
    tests = extras.get("tests")
    if tests:
        lines.append(f"- 测试汇总：通过 {tests.get('passed')}，失败 {tests.get('failed')}，跳过 {tests.get('skipped')}；详情见 `research/1.11-intelligence/results/tests-summary.json`。")
        for command_result in tests.get("commands", []):
            lines.append(
                f"  - `{command_result.get('command')}`：exit={command_result.get('exit_code')}，passed/failed/ignored={command_result.get('passed')}/{command_result.get('failed')}/{command_result.get('ignored')}"
            )
    else:
        lines.append("- 未找到 tests-summary.json。")
    lines.append("")

    lines.append("## 9. 候选冻结、独立验证与结论")
    lines.append("")
    passed_candidates = []
    for label in ["neural_vs_B1", "all_vs_B2"]:
        if label in analyses:
            for candidate, payload in analyses[label].get("candidates", {}).items():
                if payload.get("gate_passed") and candidate in {"B2R", "F", "M", "FM", "FMD"}:
                    passed_candidates.append((candidate, label))
    if "validation_all_vs_B2" in analyses or "validation_neural_vs_B1" in analyses:
        lines.append("- 已执行独立验证（dev11-validation / research-dev11-validation）：")
        if "validation_neural_vs_B1" in analyses:
            lines.extend(analysis_table(analyses["validation_neural_vs_B1"]))
        if "validation_all_vs_B2" in analyses:
            lines.extend(analysis_table(analyses["validation_all_vs_B2"]))
    else:
        if passed_candidates:
            lines.append(f"- dev11 中满足门禁的增强候选：{passed_candidates}；按预注册规则应冻结后再做独立验证（见后续命令）。")
        else:
            lines.append("- dev11 中无增强候选满足预注册全部门禁（相对 B1/B2 的神经域或全任务族增益、4/5 种子胜出、95% 下界 >0、成本门禁）。按预注册失败处理：记录阻断，不调阈值、不换种子、不择优重抽，因此未进入独立验证，未接触 holdout。")
    lines.append("- 本次为单机研究轮，未推广到设备端/运行时，未修改发布门禁、签名、SHA256 或 Release 资产；holdout 保持封存。")
    lines.append("")
    lines.append("## 10. 证据缺口与限制")
    lines.append("")
    lines.append("- 云端单机、合成任务族结果不能替代目标设备真实流量验证；`dev11` 与独立验证 split 参数分布不同但共享任务族机制，跨 split 泛化仍需谨慎。")
    lines.append("- 未做真实 GPU/NPU 或目标设备端时延；此处延迟为单核主机微基准，仅用于相对成本比较。")
    lines.append("- 研究策略使用独立 `WideMlp` 实现以容纳扩展输入；虽然 24 输入单元测试与 1.10 `TinyMlp` 逐位一致，但它不是生产导出格式，不能直接作为运行时导出文件发布。")
    lines.append("- 参数平衡检查在独立 pilot 流执行，仍可能对正式 split 的极端轨迹分布覆盖不足；已记录每族拒绝次数与上限。")
    lines.append("")
    lines.append("## 11. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("# 环境（用户目录隔离工具链；运行产物写入仓库外目录）")
    lines.append("export PATH=\"$HOME/.cargo/bin:$HOME/bin:$PATH\"")
    lines.append("export CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1")
    lines.append("")
    lines.append("# 测试（注意：基线 suite Cargo.lock 路径包版本过期，--locked 会报错；见 REPORT 第 1 节）")
    lines.append("cargo test --locked --offline -p rill-intelligence -j 1")
    lines.append("cargo test --offline --manifest-path tools/rillml-intelligence-suite/Cargo.toml -j 1")
    lines.append("python3 -m unittest discover -s research/1.11-intelligence/tools -p 'test_*.py' -v")
    lines.append("")
    lines.append("# 构建 release")
    lines.append("cargo build --release --offline --manifest-path tools/rillml-intelligence-suite/Cargo.toml -j 1")
    lines.append("")
    lines.append("# 质量与参数平衡（查看候选收益前完成并冻结协议哈希）")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py quality --out-dir /workspace/rillml-1.11-runs")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py pilot --out-dir /workspace/rillml-1.11-runs")
    lines.append("")
    lines.append("# Probe / Smoke / 正式筛选 / 续跑 / 报告")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py probe --out-dir /workspace/rillml-1.11-runs")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py smoke --out-dir /workspace/rillml-1.11-runs")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py screen --out-dir /workspace/rillml-1.11-runs --budget 1584000 --research-budget 576000")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py resume --out-dir /workspace/rillml-1.11-runs --budget 1584000 --research-budget 576000")
    lines.append("python3 research/1.11-intelligence/tools/research_cli.py report --out-dir /workspace/rillml-1.11-runs")
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_common(parser: argparse.ArgumentParser, *, budget: bool = False) -> None:
    parser.add_argument("--out-dir", default=str(DEFAULT_RUNS))
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--binary", default=str(DEFAULT_BINARY))
    if budget:
        parser.add_argument("--groups", default=",".join(DEFAULT_GROUPS))
        parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
        parser.add_argument("--budget", type=int, default=1_584_000)
        parser.add_argument("--research-budget", type=int, default=576_000)
        parser.add_argument("--steps", type=int, default=384)
        parser.add_argument("--blocks", type=int, default=5)
        parser.add_argument("--stage", default="dev11")
        parser.add_argument("--split", default="dev11")
        parser.add_argument("--research-stage", default="dev11-research")
        parser.add_argument("--research-split", default="research-dev11")
        parser.add_argument("--learning-rate", type=float, default=0.01)
        parser.add_argument("--max-seconds", type=float, default=7200.0)
        parser.add_argument("--jobs", type=int, default=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe")
    add_common(probe, budget=True)
    probe.set_defaults(func=cmd_probe)

    pilot = sub.add_parser("pilot")
    add_common(pilot)
    pilot.add_argument("--trajectories", type=int, default=24)
    pilot.add_argument("--steps", type=int, default=384)
    pilot.set_defaults(func=cmd_pilot)

    quality = sub.add_parser("quality")
    add_common(quality)
    quality.add_argument("--regenerate", action="store_true")
    quality.set_defaults(func=cmd_quality)

    smoke = sub.add_parser("smoke")
    add_common(smoke, budget=True)
    smoke.add_argument("--seed", type=int, default=1101)
    smoke.add_argument("--trajectories", type=int, default=2)
    smoke.set_defaults(func=cmd_smoke, steps=32)

    screen = sub.add_parser("screen")
    add_common(screen, budget=True)
    screen.set_defaults(func=cmd_screen)

    resume = sub.add_parser("resume")
    add_common(resume, budget=True)
    resume.set_defaults(func=cmd_resume)

    report = sub.add_parser("report")
    add_common(report)
    report.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    report.add_argument("--report-dir", default=str(DEFAULT_REPORT))
    report.set_defaults(func=cmd_report)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
