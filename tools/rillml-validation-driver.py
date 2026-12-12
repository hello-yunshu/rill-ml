#!/usr/bin/env python3
"""Reproducible H10 training/evidence driver; never reads evaluation oracles.

The trainer performs all fitting and Core restore checks. This wrapper only
records argv, UTC timestamps, exit codes, logs and artifact digests, and later
aggregates reports emitted by the unmodified package evaluate_v6.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run_recorded(argv: list[str], cwd: Path, evidence: Path,
                 env: dict[str, str] | None = None) -> dict:
    if evidence.exists():
        raise SystemExit(f"evidence record already exists: {evidence}")
    evidence.mkdir(parents=True)
    started = utcnow()
    with (evidence / "stdout.log").open("xb") as out, \
         (evidence / "stderr.log").open("xb") as err:
        proc = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, env=env)
    record = {
        "schema": "rillml-command-evidence-v1",
        "argv": argv,
        "cwd": str(cwd),
        "startedAt": started,
        "endedAt": utcnow(),
        "exitCode": proc.returncode,
        "stdoutSha256": sha256(evidence / "stdout.log"),
        "stderrSha256": sha256(evidence / "stderr.log"),
    }
    write_json(evidence / "execution.json", record)
    return record


def source_identity(path: Path) -> dict:
    value = json.loads(path.read_text())
    if value.get("sourceSha") != value.get("head") or not value.get("sourceDirty"):
        raise SystemExit("source identity must bind actual HEAD and dirty state")
    return value


def train(args: argparse.Namespace) -> int:
    work = args.work.resolve()
    identity = source_identity(args.source_identity.resolve())
    model_dir = work / "rounds" / args.round / args.label / "model"
    evidence = work / "rounds" / args.round / args.label / "command"
    argv = [
        str(args.trainer.resolve()), "--output-dir", str(model_dir),
        "--label", f"{args.round}-{args.label}",
        "--source-sha", identity["sourceSha"], "--source-dirty",
        "--epochs", str(args.epochs), "--learning-rate", str(args.learning_rate),
        "--l2", str(args.l2), "--data-mode", args.data_mode,
    ]
    if args.adagrad:
        argv.append("--adagrad")
    if args.huber_delta is not None:
        argv += ["--huber-delta", str(args.huber_delta)]
    if args.residual_heuristic:
        argv.append("--residual-heuristic")
    if args.validation:
        argv += ["--validation", str(args.validation.resolve())]
    for path in args.input:
        argv += ["--input", str(path.resolve())]
    if args.cold_start:
        argv.append("--cold-start")
    record = run_recorded(argv, args.cwd.resolve(), evidence)
    result = dict(record)
    result["sourceIdentity"] = identity
    result["modelDir"] = str(model_dir)
    if record["exitCode"] == 0:
        manifest_path = model_dir / "training-manifest.json"
        state_path = model_dir / "student-state.json"
        manifest = json.loads(manifest_path.read_text())
        actual_state = sha256(state_path)
        if manifest["stateSha256"] != actual_state:
            raise SystemExit("trainer state digest does not match manifest")
        result["trainingManifestSha256"] = sha256(manifest_path)
        result["stateSha256"] = actual_state
        result["learningUpdates"] = manifest["learningUpdates"]
        result["restore"] = manifest["restore"]
        result["validation"] = manifest.get("validation")
        stdout = (evidence / "stdout.log").read_text()
        try:
            reported = json.loads(stdout)
            if reported["stateSha256"] != actual_state:
                raise SystemExit("trainer stdout state digest mismatch")
        except json.JSONDecodeError as exc:
            raise SystemExit(f"trainer stdout is not the manifest JSON: {exc}") from exc
    write_json(work / "rounds" / args.round / args.label / "result.json", result)
    print(json.dumps({k: result.get(k) for k in (
        "exitCode", "trainingManifestSha256", "stateSha256",
        "learningUpdates", "validation")}, indent=2))
    return record["exitCode"]


def aggregate(args: argparse.Namespace) -> int:
    """Aggregate exact evaluator report fields, never recompute route policy."""
    files = sorted(args.report.glob("*.json")) if args.report.is_dir() else [args.report]
    candidates = {}
    for path in files:
        doc = json.loads(path.read_text())
        if doc.get("kind") == "evaluator_reference_not_rust_candidate":
            continue
        domain = doc.get("domain")
        if domain != "validation":
            raise SystemExit(f"refusing non-validation report: {path} ({domain})")
        reports = doc["report"]
        seeds = sorted(reports)
        rows = [reports[s] for s in seeds]
        scenes = sum(r["scenes"] for r in rows)
        multi = sum(r["multi_count"] for r in rows)
        selected = sum(r["selected_count"] for r in rows)
        summary = {
            "reportPath": str(path),
            "reportSha256": sha256(path),
            "candidate": doc["candidate"],
            "manifestSha256": doc["manifest_sha256"],
            "artifactHashes": doc["artifact_hashes"],
            "seedCount": len(seeds),
            "scenes": scenes,
            "meanRegret": sum(r["scenes"] * r["mean_regret"] for r in rows) / scenes,
            "meanUtility": sum(r["scenes"] * r["mean_utility"] for r in rows) / scenes,
            "multiRegret": (sum(r["multi_count"] * r["multi_regret"] for r in rows) / multi)
                           if multi else None,
            "multiCount": multi,
            "coverage": selected / scenes,
            "selectedCount": selected,
            "rejections": sum(r["rejections"] for r in rows),
            "admissionViolations": sum(r["admission_violations"] for r in rows),
            "slaTimeouts": sum(r["sla_timeouts"] for r in rows),
            "noLegal": sum(r["no_legal"] for r in rows),
            "allLegalNegative": sum(r["all_legal_negative"] for r in rows),
            "identityProbeChanged": sum(r["identity_probe"]["changed"] for r in rows),
            "identityProbeInvalid": sum(r["identity_probe"]["invalid"] for r in rows),
            "bySeed": {f"seed-{index}": {
                "meanRegret": r["mean_regret"],
                "multiRegret": r["multi_regret"],
                "coverage": r["coverage"],
                "admissionViolations": r["admission_violations"],
                "rejections": r["rejections"],
                "slaTimeouts": r["sla_timeouts"],
            } for index, r in enumerate(rows, 1)},
            "qualification": doc["qualification"],
        }
        candidates[doc["candidate"]] = summary
    output = {"schema": "rillml-validation-aggregate-v1", "candidates": candidates,
              "note": "weighted directly from unmodified evaluate_v6.py per-seed output; no oracle access"}
    if args.output.exists():
        raise SystemExit(f"output exists: {args.output}")
    write_json(args.output, output)
    print(json.dumps(output, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--trainer", type=Path, required=True)
    t.add_argument("--source-identity", type=Path, required=True)
    t.add_argument("--cwd", type=Path, required=True)
    t.add_argument("--round", required=True)
    t.add_argument("--label", required=True)
    t.add_argument("--input", type=Path, action="append", default=[])
    t.add_argument("--validation", type=Path)
    t.add_argument("--cold-start", action="store_true")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--learning-rate", type=float, default=0.05)
    t.add_argument("--l2", type=float, default=0.0)
    t.add_argument("--huber-delta", type=float)
    t.add_argument("--adagrad", action="store_true")
    t.add_argument("--residual-heuristic", action="store_true")
    t.add_argument("--data-mode", default="auto", choices=["auto", "routing", "math-control"])
    t.set_defaults(func=train)
    a = sub.add_parser("aggregate")
    a.add_argument("--report", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.set_defaults(func=aggregate)
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
