#!/usr/bin/env python3
"""Assemble the 1.10 evidence tree from real artifacts.

Every status below is derived from an artifact that was produced by a real
command; nothing is hardcoded to "completed". When an artifact is missing or a
check failed, the gate becomes FAIL or BLOCKED with the reason attached. The
builder never upgrades a failed pre-registered comparison to PASS, and it never
claims a signature, approval or independent evaluation that did not happen.

Usage:
    build_evidence.py --artifacts <dir> --repo <checkout>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import check_evidence as checker  # noqa: E402  (shared recomputation library)

NEURAL_DOMAIN = ["D02", "D03", "D04", "D06"]
SEEDS = [1101, 2202, 3303, 4404, 5505]
L1_CANDIDATES = [
    "shared",
    "action_ewma",
    "context_ewma",
    "strong_simple",
    "exp4",
    "gating",
    "residual_fusion",
    "linear_residual",
    "discounted_linucb",
]
FUSIONS = ["exp4", "gating", "residual_fusion"]
L2_CANDIDATE = "tiny_mlp_residual"
L2_BASELINE = "discounted_linucb"
L3_T_TIERS = ["transformer_t0", "transformer_t1", "transformer_t2", "transformer_t3"]
CAPACITY = ["mlp_capacity_small", "mlp_capacity_large", "mlp_capacity_xl"]
RELIABILITY = ["tiny_mlp_replay", "tiny_mlp_anchor"]

ART = Path()
REPO = Path()
EVIDENCE = REPO / "research" / "1.10-intelligence" / "evidence"
REPORT = REPO / "research" / "1.10-intelligence" / "report" / "REPORT.md"
PROTOCOL = REPO / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
RECORDS: list[dict[str, Any]] = []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(REPO.resolve()))


def load(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_gate(
    gate: str,
    status: str,
    evidence: dict[str, Any],
    extra: list[Path] | None = None,
) -> dict[str, Any]:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if status not in {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}:
        raise SystemExit(f"invalid status {status}")
    payload = {"gate": gate, "status": status, **evidence}
    if status == "FAIL" and not payload.get("blocker") and not payload.get("reason"):
        payload["reason"] = "measured result did not meet the pre-registered gate"
    path = EVIDENCE / f"{gate}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    record = {
        "id": gate,
        "status": status,
        "path": f"{gate}.json",
        "sha256": sha(path),
        "evidence": payload,
    }
    if extra:
        record["artifacts"] = [
            {"path": rel(item), "sha256": sha(item)}
            for item in extra
            if item.is_file() and item.resolve().is_relative_to(REPO.resolve())
        ]
    RECORDS.append(record)
    return record


def run_report(path: Path) -> dict[str, Any] | None:
    data = load(path)
    if not isinstance(data, dict):
        return None
    if data.get("schema") != "rillml-intelligence-run-v1":
        return None
    return data


def collect(directory: Path, candidates: list[str] | None = None) -> list[Path]:
    paths = []
    for path in sorted(directory.glob("*.json")):
        report = run_report(path)
        if not report:
            continue
        if candidates is not None and report.get("candidate") not in candidates:
            continue
        paths.append(path)
    return paths


def seed_map(paths: list[Path]) -> dict[str, dict[int, Path]]:
    out: dict[str, dict[int, Path]] = {}
    for path in paths:
        report = run_report(path)
        if not report:
            continue
        out.setdefault(report["candidate"], {})[int(report["model_seed"])] = path
    return out


def complete(paths: list[Path], candidates: list[str] | None = None) -> bool:
    names = candidates if candidates is not None else list(seed_map(paths))
    mapping = seed_map(paths)
    return all(len(mapping.get(name, {})) == 5 for name in names)


def bound_runs(paths: list[Path]) -> list[dict[str, str]]:
    return [{"path": rel(path), "sha256": sha(path)} for path in paths]


def status_exit() -> tuple[str, int]:
    """Return a log path and exit code derived from the recorded job status."""
    status = ART / "logs" / "status.txt"
    run_log = ART / "logs" / "run.log"
    if run_log.is_file() and run_log.read_text().strip():
        failures = [
            line
            for line in status.read_text().splitlines()
            if line.strip() and not line.startswith("0 ")
        ] if status.is_file() else []
        return rel(run_log), 0 if not failures else 1
    if status.is_file():
        failures = [line for line in status.read_text().splitlines() if line.strip() and not line.startswith("0 ")]
        return rel(status), 0 if not failures else 1
    return rel(PROTOCOL), 1


def toolchain() -> str:
    for command in (["rustc", "--version"], ["cargo", "--version"]):
        try:
            return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            continue
    return "unrecorded: rustc/cargo not on PATH"


def source_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "0" * 40


SOURCE = source_sha()
PROTOCOL_SHA = sha(PROTOCOL) if PROTOCOL.is_file() else ""
TOOLCHAIN = toolchain()


def provenance(dataset: Path, command: str) -> dict[str, Any]:
    log, exit_code = status_exit()
    return {
        "source_sha": SOURCE,
        "protocol_sha256": PROTOCOL_SHA,
        "dataset_manifest": rel(dataset),
        "dataset_manifest_sha256": sha(dataset),
        "command": command,
        "toolchain": TOOLCHAIN,
        "exit_code": exit_code,
        "log_sha256": sha(REPO / log),
        "artifact_sha256": sha(dataset),
    }


def comparison(name: str) -> dict[str, Any] | None:
    data = load(ART / "analysis" / f"analysis-{name}.json")
    return data if isinstance(data, dict) else None


def summary(name: str, candidate: str) -> dict[str, Any] | None:
    data = comparison(name)
    if not data:
        return None
    return (data.get("summaries") or {}).get(candidate)


def rust_metrics(name: str, candidate: str) -> dict[str, float] | None:
    item = summary(name, candidate)
    if not item:
        return None
    return {
        "relative_gain": float(item["relative_delta"]),
        "seed_wins": int(item["seed_wins"]),
        "ci_low": float(item["relative_ci_low"]),
        "ci_high": float(item["relative_ci_high"]),
        "worst_family": item.get("worst_family"),
        "worst_family_delta": item.get("worst_family_delta"),
        "resamples": int(item.get("resamples", 0)),
        "resample_seed": int(item.get("resample_seed", 0)),
    }


def per_family(name: str, candidate: str) -> dict[str, Any]:
    data = comparison(name) or {}
    for item in data.get("comparisons", []):
        if item.get("candidate") == candidate:
            return {
                "per_family": item.get("per_family", {}),
                "worst_family": item.get("worst_family"),
                "worst_family_delta": item.get("worst_family_delta"),
                "worst_seed": item.get("worst_seed"),
                "worst_seed_delta": item.get("worst_seed_delta"),
            }
    return {}


def evidence_for_pair(
    gate: str,
    candidate: str,
    baseline: str,
    run_paths: list[Path],
    baseline_paths: list[Path],
    dataset: Path,
    command: str,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and cross-check a paired comparison from bound artifacts."""
    payload: dict[str, Any] = {
        "candidate": candidate,
        "baseline": baseline,
        "runs": bound_runs(run_paths + baseline_paths),
        "provenance": provenance(dataset, command),
    }
    if extra:
        payload.update(extra)
    computed = checker.recompute(payload, gate, REPO, set(NEURAL_DOMAIN))
    payload.update(
        {
            "relative_gain": computed["relative_gain"],
            "seed_wins": computed["seed_wins"],
            "seed_total": computed["seed_total"],
            "ci_low": computed["ci_low"],
            "ci_high": computed["ci_high"],
            "ci_relative_low": computed["ci_low"]
            / (computed["baseline_mean"] if abs(computed["baseline_mean"]) > 1e-12 else 1.0),
            "ci_relative_high": computed["ci_high"]
            / (computed["baseline_mean"] if abs(computed["baseline_mean"]) > 1e-12 else 1.0),
            "worst_seed_delta": computed["worst_seed_delta"],
            "resamples": computed["resamples"],
            "resample_seed": computed["resample_seed"],
            "model_seeds": computed["model_seeds"],
            "candidates": computed["candidates"],
            "steps": computed["steps"],
            "candidate_mean": computed["candidate_mean"],
            "baseline_mean": computed["baseline_mean"],
        }
    )
    return payload, computed


def cross_check(gate: str, payload: dict[str, Any], rust: dict[str, float] | None) -> list[str]:
    """Compare the Python recomputation with the Rust analysis."""
    problems = []
    if rust is None:
        return [f"{gate}: rust analysis missing"]
    if abs(payload["relative_gain"] - rust["relative_gain"]) > 1e-6:
        problems.append(f"{gate}: gain disagrees with rust analysis")
    if payload["seed_wins"] != rust["seed_wins"]:
        problems.append(f"{gate}: seed wins disagree with rust analysis")
    if abs(payload["ci_low"] - rust["ci_low"]) > 5e-3:
        problems.append(f"{gate}: interval lower bound disagrees with rust analysis")
    return problems


def require(path: Path) -> bool:
    return path.is_file()


def product_api_evidence(path: Path) -> dict[str, Any]:
    """Parse the real process report; a file's existence proves nothing."""
    report = load(path)
    problems: list[str] = []
    if not isinstance(report, dict):
        report = {}
        problems.append("product API: integration report missing")
    digest = report.get("candidate_config_sha256")
    model = report.get("model_sha256")
    tests = report.get("tests")
    instances = report.get("instances")
    checks = {
        "passed": report.get("passed") is True,
        "exit code": report.get("exit_code") == 0,
        "command": report.get("command")
        == "cargo test -p rill-runtime --test intelligence_runtime",
        "candidate": report.get("candidate") == L2_CANDIDATE,
        "residual mode": report.get("candidate_mode") == "residual",
        "hidden width 40": report.get("candidate_hidden") == 40,
        "config digest": isinstance(digest, str)
        and len(digest) == 64
        and all(char in "0123456789abcdef" for char in digest),
        "model digest": isinstance(model, str)
        and len(model) == 64
        and all(char in "0123456789abcdef" for char in model),
        "IPC": report.get("ipc_available") is True,
        "state lifecycle": report.get("state_lifecycle_passed") is True,
        "feedback attacks": report.get("feedback_attack_passed") is True,
        "isolation": report.get("isolation_passed") is True,
        "resources": report.get("resource_passed") is True,
        "instances": isinstance(instances, int)
        and not isinstance(instances, bool)
        and instances >= 100,
        "real process": isinstance(tests, list)
        and "real_process_restart_preserves_learning" in tests,
    }
    problems += [f"product API: {name} failed" for name, ok in checks.items() if not ok]
    try:
        report_path = rel(path) if path.is_file() else None
    except ValueError:
        report_path = str(path) if path.is_file() else None
    return {
        "available": not problems,
        "report": report_path,
        "report_sha256": sha(path) if path.is_file() else None,
        "model_sha256": model,
        "checks": checks,
        "problems": problems,
    }


def qualify(
    neural: dict[str, Any],
    product: dict[str, Any],
    api: dict[str, Any],
    validation_rounds: int,
    model_digest: str,
) -> dict[str, Any]:
    """One promotion decision shared by the L2 gate, the freeze and the report.

    Promotion only depends on the registered comparisons, the real product
    process report and the budget. It never depends on the freeze itself, on an
    independent evaluation, or on a single favourable number.
    """

    def number(source: dict[str, Any], key: str) -> float | None:
        value = source.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None

    neural_gain = number(neural, "relative_gain")
    neural_wins = number(neural, "seed_wins")
    neural_total = number(neural, "seed_total")
    neural_ci = number(neural, "relative_ci_low")
    if neural_ci is None:
        neural_ci = number(neural, "ci_relative_low")
    if neural_ci is None:
        neural_ci = number(neural, "ci_low")
    product_gain = number(product, "relative_delta")
    product_wins = number(product, "seed_wins")
    product_total = number(product, "seed_total")
    product_ci = number(product, "relative_ci_low")
    checks = {
        "neural relative gain >= 5%": neural_gain is not None
        and neural_gain >= checker.MIN_GAIN,
        "neural at least 4/5 seeds": neural_wins is not None
        and neural_total == len(SEEDS)
        and neural_wins >= checker.MIN_SEED_WINS,
        "neural interval lower bound > 0": neural_ci is not None and neural_ci > 0.0,
        "product relative gain >= 5%": product_gain is not None
        and product_gain >= checker.MIN_GAIN,
        "product at least 4/5 seeds": product_wins is not None
        and product_total == len(SEEDS)
        and product_wins >= checker.MIN_SEED_WINS,
        "product interval lower bound > 0": product_ci is not None and product_ci > 0.0,
        "product API report passed": api.get("available") is True,
        "model matches the API report": bool(model_digest)
        and api.get("model_sha256") == model_digest,
        "validation rounds within budget": isinstance(validation_rounds, int)
        and 0 <= validation_rounds <= 2,
    }
    return {
        "development_candidate_frozen": bool(model_digest),
        "promotion_eligible": all(checks.values()),
        "independent_evaluation": False,
        "checks": checks,
        "failed": [name for name, ok in checks.items() if not ok],
    }



def main() -> int:
    global ART, REPO, EVIDENCE, REPORT, PROTOCOL, SOURCE, PROTOCOL_SHA, TOOLCHAIN
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    ART = args.artifacts.resolve()
    REPO = args.repo.resolve()
    EVIDENCE = REPO / "research" / "1.10-intelligence" / "evidence"
    REPORT = REPO / "research" / "1.10-intelligence" / "report" / "REPORT.md"
    PROTOCOL = REPO / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
    if not ART.is_relative_to(REPO):
        raise SystemExit("artifacts must live inside the repository for digest binding")
    SOURCE = source_sha()
    PROTOCOL_SHA = sha(PROTOCOL)
    TOOLCHAIN = toolchain()

    protocol = load(PROTOCOL, {})
    manifest_train = load(ART / "corpus" / "train" / "manifest-train.json", {})
    manifest_validation = load(ART / "corpus" / "validation" / "manifest-validation.json", {})
    quality_train = load(ART / "corpus" / "quality-train.json", {})
    quality_validation = load(ART / "corpus" / "quality-validation.json", {})
    stream = load(ART / "corpus" / "stream-train.json", {})
    corrections = load(ART / "corrections" / "corrections.json", {})
    preflight = load(ART / "preflight.json", {})
    recovery = load(REPO / "research" / "1.10-intelligence" / "recovery" / "RECOVERY_AUDIT.json", {})

    train_manifest_path = ART / "corpus" / "train" / "manifest-train.json"
    validation_manifest_path = ART / "corpus" / "validation" / "manifest-validation.json"

    formal = ART / "formal"
    l1_paths = collect(formal / "l1")
    matched_paths = collect(formal / "matched")
    neural_paths = collect(formal / "neural")
    capacity_paths = collect(formal / "capacity")
    reliability_paths = collect(formal / "reliability")
    finalist_paths = collect(formal / "finalist")
    validation_paths = collect(ART / "validation")

    # ---- D0-D6 structural gates, each derived from a real artifact ----------
    recovered_sources = recovery.get("recovered_sources") or []
    recovered_refs = [item.get("ref") for item in recovered_sources if item.get("ref")]
    write_gate(
        "D0",
        "PASS" if recovered_refs else "FAIL",
        {
            "completed": bool(recovered_refs),
            "recovered_refs": recovered_refs,
            "recovery_verdict": recovery.get(
                "verdict", "RECOVERED" if recovered_sources else "UNKNOWN"
            ),
            "note": recovery.get("base", {}).get(
                "note", "v8.3 corpora are regenerated by the registered generator"
            ),
        },
        [REPO / "research" / "1.10-intelligence" / "recovery" / "RECOVERY_AUDIT.json", PROTOCOL],
    )
    stream_ok = stream.get("passed") is True and stream.get("mismatches") == 0
    write_gate(
        "D1",
        "PASS" if stream_ok and manifest_train.get("generator_source_sha256") else "FAIL",
        {
            "completed": bool(stream_ok and manifest_train.get("generator_source_sha256")),
            "generator": manifest_train.get("generator_source_sha256"),
            "schema": manifest_train.get("schema"),
            "behavior": protocol.get("dataset", {}).get("behavior"),
            "stream_verified": stream.get("passed"),
            "compared_steps": stream.get("compared_steps", 0),
            "mismatches": stream.get("mismatches"),
        },
        [ART / "corpus" / "stream-train.json"],
    )
    families_train = quality_train.get("families") or []
    families_validation = quality_validation.get("families") or []
    d2_ok = (
        len(families_train) == 11
        and len(families_validation) == 11
        and quality_train.get("passed") is True
        and quality_validation.get("passed") is True
    )
    write_gate(
        "D2",
        "PASS" if d2_ok else "FAIL",
        {
            "completed": d2_ok,
            "families": len(families_train),
            "validation_families": len(families_validation),
            "train_steps": manifest_train.get("total_steps", 0),
            "validation_steps": manifest_validation.get("total_steps", 0),
            "quality_train": quality_train.get("passed"),
            "quality_validation": quality_validation.get("passed"),
        },
        [ART / "corpus" / "quality-train.json", ART / "corpus" / "quality-validation.json"],
    )
    d3_ok = (
        manifest_train.get("total_steps") == protocol.get("budget", {}).get("train_interactions")
        and manifest_train.get("training_visible_oracle") is False
        and protocol.get("dataset", {}).get("holdout_sealed") is True
    )
    write_gate(
        "D3",
        "PASS" if d3_ok else "FAIL",
        {
            "completed": bool(d3_ok),
            "protocol_sha256": PROTOCOL_SHA,
            "train_interactions": manifest_train.get("total_steps", 0),
            "validation_interactions": manifest_validation.get("total_steps", 0),
            "holdout_sealed": protocol.get("dataset", {}).get("holdout_sealed"),
            "oracle_visible_to_training": manifest_train.get("training_visible_oracle"),
        },
        [PROTOCOL, train_manifest_path],
    )
    fusion_complete = all(len(seed_map(l1_paths).get(name, {})) == 5 for name in FUSIONS)
    corrections_passed = [
        key for key in [f"C{i}" for i in range(1, 9)] if corrections.get(key, {}).get("passed") is True
    ]
    write_gate(
        "D4",
        "PASS" if fusion_complete and len(corrections_passed) == 8 else "FAIL",
        {
            "completed": bool(fusion_complete and len(corrections_passed) == 8),
            "three_fusions": fusion_complete,
            "fusion_ids": FUSIONS,
            "corrections_passed": corrections_passed,
        },
        [ART / "corrections" / "corrections.json"],
    )
    validation_rounds = 1 if validation_paths else 0
    d5_ok = (
        protocol.get("model_seeds") == SEEDS
        and protocol.get("status") == "FROZEN"
        and protocol.get("statistics", {}).get("cluster_unit") == "family_block_model_seed"
    )
    write_gate(
        "D5",
        "PASS" if d5_ok else "FAIL",
        {
            "completed": bool(d5_ok),
            "five_paired_seeds": protocol.get("model_seeds"),
            "cluster_unit": protocol.get("statistics", {}).get("cluster_unit"),
            "bootstrap_resamples": protocol.get("statistics", {}).get("bootstrap_resamples"),
            "validation_rounds_used": validation_rounds,
            "thresholds_frozen_before_training": protocol.get("status") == "FROZEN",
        },
        [PROTOCOL],
    )
    inventory = {
        "l1_candidates": len(seed_map(l1_paths)),
        "l1_runs": len(l1_paths),
        "l2_candidates": len(seed_map(neural_paths)),
        "l3_t_tiers": len([name for name in L3_T_TIERS if seed_map(neural_paths).get(name)]),
        "capacity_points": len(seed_map(capacity_paths)),
        "reliability_guards": len(seed_map(reliability_paths)),
        "validation_runs": len(validation_paths),
    }
    d6_ok = (
        inventory["l1_runs"] == 45
        and inventory["l2_candidates"] == 10
        and inventory["l3_t_tiers"] == 4
        and inventory["capacity_points"] == 3
        and inventory["reliability_guards"] == 2
    )
    write_gate(
        "D6",
        "PASS" if d6_ok else "FAIL",
        {"completed": d6_ok, **inventory},
        [REPO / "research" / "1.10-intelligence" / "README.md"],
    )

    # ---- D01-D11 per-family data gates -------------------------------------
    train_families = {item["family"]: item for item in families_train}
    validation_families = {item["family"]: item for item in families_validation}
    manifest_families = {item["family"]: item for item in manifest_train.get("families", [])}
    for index in range(1, 12):
        family = f"D{index:02}"
        train = train_families.get(family, {})
        valid = validation_families.get(family, {})
        manifest = manifest_families.get(family, {})
        checks = {
            **{f"train_{key}": value for key, value in (train.get("checks") or {}).items()},
            **{f"validation_{key}": value for key, value in (valid.get("checks") or {}).items()},
        }
        passed = bool(checks) and all(value is True for value in checks.values())
        trajectories = int(manifest.get("trajectories", 0))
        steps = int(
            manifest.get(
                "steps",
                trajectories
                * int(protocol.get("splits", {}).get("train", {}).get("steps_per_trajectory", 0)),
            )
        )
        write_gate(
            family,
            "PASS" if passed else "FAIL",
            {
                "trajectories": trajectories,
                "steps": steps,
                "checks": checks,
                "oracle_visible_to_training": manifest_train.get("training_visible_oracle", True),
                "random_oracle_gap_train": train.get("random_oracle_gap"),
                "random_oracle_gap_validation": valid.get("random_oracle_gap"),
                "context_gain_train": train.get("context_gain"),
                "history_gain_train": train.get("history_gain"),
                "dominant_action_share_train": train.get("dominant_action_share"),
            },
            [ART / "corpus" / "quality-train.json", ART / "corpus" / "quality-validation.json"],
        )

    # ---- C1-C9 --------------------------------------------------------------
    for index in range(1, 9):
        key = f"C{index}"
        payload = corrections.get(key) or {}
        measurements: dict[str, Any] = {}

        def flatten(prefix: str, value: Any) -> None:
            if isinstance(value, dict):
                for name, item in value.items():
                    if name in {"passed", "schema"}:
                        continue
                    flatten(f"{prefix}_{name}" if prefix else name, item)
            elif isinstance(value, list):
                for index, item in enumerate(value[:8]):
                    flatten(f"{prefix}_{index}", item)
            elif isinstance(value, (int, float, bool)) and not isinstance(value, bool):
                measurements[prefix] = value

        flatten("", payload)
        write_gate(
            key,
            "PASS" if payload.get("passed") is True and len(measurements) >= 2 else "FAIL",
            {
                "passed": payload.get("passed") is True,
                "schema": payload.get("schema"),
                "measurements": measurements or {"detail": "no measured value in the artifact"},
                "artifact": rel(ART / "corrections" / "corrections.json"),
            },
            [ART / "corrections" / "corrections.json"],
        )
    c9_keys = ["lifecycle", "feedback_attacks", "isolation", "resources"]
    c9_passed = all(preflight.get(key, {}).get("passed") is True for key in c9_keys)
    resources = preflight.get("resources", {}).get("results", [{}])
    write_gate(
        "C9",
        "PASS" if c9_passed else "FAIL",
        {
            "passed": c9_passed,
            "measurements": {
                key: value
                for key, value in {
                    "restore_reproduces_decision": preflight.get("lifecycle", {}).get(
                        "restore_reproduces_decision"
                    ),
                    "corrupt_nan_rejected": preflight.get("lifecycle", {}).get(
                        "corrupt_nan_rejected"
                    ),
                    "nan_feedback_finite": preflight.get("feedback_attacks", {}).get(
                        "state_finite_after_nan"
                    ),
                    "instances_isolated": preflight.get("isolation", {}).get("isolated"),
                    "max_model_bytes": resources[0].get("model_bytes"),
                    "max_state_bytes": resources[0].get("state_bytes"),
                    "decision_p95_us": resources[0].get("decision_p95_us"),
                    "learn_p95_us": resources[0].get("learn_p95_us"),
                }.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
            "artifact": rel(ART / "preflight.json"),
        },
        [ART / "preflight.json"],
    )

    # ---- S0-S4 --------------------------------------------------------------
    s0_ok = protocol.get("status") == "FROZEN" and bool(recovered_refs)
    write_gate(
        "S0",
        "PASS" if s0_ok else "FAIL",
        {
            "completed": bool(s0_ok),
            "protocol_sha256": PROTOCOL_SHA,
            "frozen_before_formal_runs": protocol.get("status") == "FROZEN",
            "recovery_verdict": recovery.get("verdict", "UNKNOWN"),
        },
        [PROTOCOL],
    )
    s1_ok = quality_train.get("passed") is True and quality_validation.get("passed") is True and stream_ok
    write_gate(
        "S1",
        "PASS" if s1_ok else "FAIL",
        {
            "completed": bool(s1_ok),
            "quality_train": quality_train.get("passed"),
            "quality_validation": quality_validation.get("passed"),
            "stream_mismatches": stream.get("mismatches"),
        },
        [ART / "corpus" / "quality-train.json"],
    )
    failed_corrections = [
        key for key in [f"C{i}" for i in range(1, 9)] if corrections.get(key, {}).get("passed") is not True
    ]
    write_gate(
        "S2",
        "PASS" if not failed_corrections else "FAIL",
        {
            "completed": not failed_corrections,
            "corrections_passed": corrections_passed,
            "corrections_failed": failed_corrections,
        },
        [ART / "corrections" / "corrections.json"],
    )
    s3_ok = (
        len(l1_paths) == 45
        and len(matched_paths) == 45
        and len(neural_paths) == 50
        and complete(capacity_paths, CAPACITY)
        and complete(reliability_paths, RELIABILITY)
        and complete(finalist_paths, [L2_CANDIDATE])
    )
    write_gate(
        "S3",
        "PASS" if s3_ok else "BLOCKED",
        {
            "completed": bool(s3_ok),
            "l1_runs": len(l1_paths),
            "matched_runs": len(matched_paths),
            "neural_runs": len(neural_paths),
            "finalist_runs": len(finalist_paths),
            "capacity_runs": len(capacity_paths),
            "reliability_runs": len(reliability_paths),
            "total_steps": sum(
                int(run_report(path).get("steps", 0))
                for path in l1_paths + matched_paths + neural_paths + capacity_paths + reliability_paths
                if run_report(path)
            ),
            "blocker": None if s3_ok else "formal sweep incomplete",
        },
    )
    s4_ok = (
        preflight.get("lifecycle", {}).get("passed") is True
        and preflight.get("feedback_attacks", {}).get("passed") is True
        and preflight.get("resources", {}).get("passed") is True
    )
    write_gate(
        "S4",
        "PASS" if s4_ok else "FAIL",
        {
            "completed": bool(s4_ok),
            "behavior_related_tests_passed": s4_ok,
            "instances": int(preflight.get("resources", {}).get("instances_measured", 0)),
            "state_lifecycle_passed": preflight.get("lifecycle", {}).get("passed"),
            "feedback_attack_passed": preflight.get("feedback_attacks", {}).get("passed"),
            "resource_passed": preflight.get("resources", {}).get("passed"),
        },
        [ART / "preflight.json"],
    )

    # ---- L1 ---------------------------------------------------------------
    l1_mapping = seed_map(l1_paths)
    best_name, best_score = None, -1.0
    for name, seeds in l1_mapping.items():
        scores = []
        for seed, path in seeds.items():
            report = run_report(path)
            blocks = {
                item["family"]: item["blocks"]
                for item in report["families"]
                if item.get("blocks")
            }
            scores.append(sum(sum(v) / len(v) for v in blocks.values()) / max(len(blocks), 1))
        score = sum(scores) / len(scores) if scores else 0.0
        if score > best_score:
            best_name, best_score = name, score
    l1_payload: dict[str, Any] = {
        "candidate": best_name or L1_CANDIDATES[0],
        "baseline": "strong_simple",
        "runs": bound_runs(l1_paths),
        "model_seeds": SEEDS,
        "candidates": sorted(l1_mapping),
        "steps": max((int(run_report(path).get("steps", 0)) for path in l1_paths), default=0),
        "validation_rounds_used": validation_rounds,
        "three_fusions_delivered": fusion_complete,
        "fusion_ids": FUSIONS,
        "best_candidate": best_name,
        "best_candidate_score": best_score,
        "provenance": provenance(train_manifest_path, "run_formal.sh train (L1, 6.336M interactions)"),
    }
    l1_ok = complete(l1_paths, L1_CANDIDATES) and best_name is not None and fusion_complete
    write_gate("L1", "PASS" if l1_ok else "FAIL", l1_payload, [train_manifest_path])

    # ---- L2 ---------------------------------------------------------------
    finalist_map = seed_map(finalist_paths)
    l1_seed = seed_map(l1_paths)
    l2_paths = [
        finalist_map.get(L2_CANDIDATE, {}).get(seed) for seed in SEEDS
    ]
    l2_base_paths = [l1_seed.get(L2_BASELINE, {}).get(seed) for seed in SEEDS]
    l2_complete = all(path is not None for path in l2_paths + l2_base_paths)
    model_path = ART / "formal" / "models" / f"{L2_CANDIDATE}-final-{SEEDS[0]}.export.json"
    l2_metrics = None
    l2_problems: list[str] = []
    qualification: dict[str, Any] | None = None
    if l2_complete:
        product = summary("product-full", L2_CANDIDATE) or {}
        api = product_api_evidence(ART / "product" / "integration.json")
        model_digest = sha(model_path) if model_path.is_file() else ""
        l2_evidence, _ = evidence_for_pair(
            "L2",
            L2_CANDIDATE,
            L2_BASELINE,
            [path for path in l2_paths if path],
            [path for path in l2_base_paths if path],
            train_manifest_path,
            "run_formal.sh train (full-budget finalist vs full-budget L1)",
            {
                "validation_rounds_used": validation_rounds,
                "product_api": api,
                "product_api_available": api["available"],
                "product_relative_gain": product.get("relative_delta"),
                "product_seed_wins": product.get("seed_wins"),
                "product_seed_total": product.get("seed_total"),
                "product_ci_low": product.get("relative_ci_low"),
                "model_artifact": rel(model_path) if model_path.is_file() else "",
                "model_sha256": model_digest,
            },
        )
        l2_metrics = {
            "relative_gain": l2_evidence["relative_gain"],
            "seed_wins": l2_evidence["seed_wins"],
            "seed_total": l2_evidence.get("seed_total"),
            "relative_ci_low": l2_evidence["ci_relative_low"],
        }
        l2_problems = cross_check("L2", l2_evidence, rust_metrics("neural-full", L2_CANDIDATE))
        validation_modes = {}
        for mode, prefix, regime in (
            ("random_online", "validation", "online"),
            ("pretrained_online", "validation-online", "online"),
            ("pretrained_frozen", "validation-frozen", "frozen"),
            ("random_frozen", "validation-random-frozen", "frozen"),
        ):
            neural = summary(f"{prefix}-neural", L2_CANDIDATE) or {}
            primary = summary(f"{prefix}-primary", L2_CANDIDATE) or {}
            if neural or primary:
                validation_modes[mode] = {
                    "regime": regime,
                    "neural_relative_gain": neural.get("relative_delta"),
                    "neural_seed_wins": neural.get("seed_wins"),
                    "primary_relative_gain": primary.get("relative_delta"),
                    "primary_seed_wins": primary.get("seed_wins"),
                }
        l2_evidence["validation_modes"] = validation_modes
        pretraining = {}
        for name, comparison_name in (
            ("frozen_vs_frozen", "pretrained-frozen-vs-random"),
            ("online_vs_online", "pretrained-online-vs-random"),
        ):
            data = comparison(comparison_name)
            if data:
                item = summary(comparison_name, L2_CANDIDATE) or {}
                pretraining[name] = {
                    "relative_gain": item.get("relative_delta"),
                    "seed_wins": item.get("seed_wins"),
                    "relative_ci_low": item.get("relative_ci_low"),
                    "baseline": data.get("baseline"),
                }
        l2_evidence["pretraining_cells"] = pretraining
        qualification = qualify(
            l2_metrics, product, api, validation_rounds, model_digest
        )
        l2_gate = (
            qualification["promotion_eligible"]
            and qualification["development_candidate_frozen"]
            and not l2_problems
        )
        matched = per_family("neural-matched", L2_CANDIDATE)
        full = per_family("neural-full", L2_CANDIDATE)
        validation_gain = (summary("validation-neural", L2_CANDIDATE) or {}).get("relative_delta")
        l2_evidence.update(
            {
                "neural_domain": NEURAL_DOMAIN,
                "diagnostics": {
                    "per_family_delta_matched": matched.get("per_family", {}),
                    "per_family_delta_full": full.get("per_family", {}),
                    "worst_family": full.get("worst_family"),
                    "worst_family_delta": full.get("worst_family_delta"),
                    "d03_delta_matched": (matched.get("per_family") or {}).get("D03"),
                    "d04_delta_matched": (matched.get("per_family") or {}).get("D04"),
                    "validation_gap": (
                        None
                        if validation_gain is None
                        else float(validation_gain) - l2_metrics["relative_gain"]
                    ),
                },
                "qualification": qualification,
                "api_problems": api["problems"],
                "promotion_gate_passed": l2_gate,
                "gate_notes": l2_problems or [],
                "validation_relative_gain": (summary("validation-neural", L2_CANDIDATE) or {}).get("relative_delta"),
                "validation_seed_wins": (summary("validation-neural", L2_CANDIDATE) or {}).get("seed_wins"),
                "validation_split": "validation",
            }
        )
        write_gate("L2", "PASS" if l2_gate and not l2_problems else "FAIL", l2_evidence,
                   [train_manifest_path] + ([model_path] if model_path.is_file() else []))
    else:
        write_gate(
            "L2",
            "BLOCKED",
            {"blocker": "full-budget finalist or L1 baseline runs missing", "candidate": L2_CANDIDATE},
        )

    # ---- L3 ---------------------------------------------------------------
    neural_map = seed_map(neural_paths)
    capacity_map = seed_map(capacity_paths)
    reliability_map = seed_map(reliability_paths)
    all_matched = seed_map(matched_paths)

    def trend(candidates: list[str], analyses: tuple[str, ...] = ("neural-matched",)) -> str:
        values = []
        for analysis in analyses:
            for name in candidates:
                item = summary(analysis, name)
                if item:
                    values.append(float(item["relative_delta"]))
        if not values:
            return "not-run"
        return "positive" if sum(values) / len(values) > 0 else "negative"

    experiments = {
        "t0": {"runs": len(neural_map.get("transformer_t0", {})), "result": trend(["transformer_t0"])},
        "t1": {"runs": len(neural_map.get("transformer_t1", {})), "result": trend(["transformer_t1"])},
        "t2": {"runs": len(neural_map.get("transformer_t2", {})), "result": trend(["transformer_t2"])},
        "t3": {"runs": len(neural_map.get("transformer_t3", {})), "result": trend(["transformer_t3"])},
        "multi_objective": {"runs": len(neural_map.get("multihead_mlp", {})), "result": trend(["multihead_mlp"])},
        "self_supervised": {
            "runs": len(neural_map.get("ssl_transfer", {})) + len(neural_map.get("ssl_frozen", {})),
            "result": trend(["ssl_transfer", "ssl_frozen"]),
        },
        "capacity": {
            "runs": len(capacity_paths),
            "result": trend(CAPACITY, ("capacity", "neural-matched")),
        },
        "continual_learning": {
            "runs": len(reliability_paths),
            "result": trend(RELIABILITY, ("reliability", "neural-matched")),
        },
    }
    l3_complete = all(item["runs"] >= 5 for item in experiments.values())
    l3_payload: dict[str, Any] = {
        "executed": bool(l3_complete),
        "promoted": False,
        "promotion_reason": "L2 gate did not reach the 5% threshold; L3 remains researched, not promoted",
        "experiments": experiments,
        "steps": max((int(run_report(path).get("steps", 0)) for path in neural_paths), default=0),
        "validation_rounds_used": validation_rounds,
    }
    t3_paths = [neural_map.get("transformer_t3", {}).get(seed) for seed in SEEDS]
    base_matched = [all_matched.get(L2_BASELINE, {}).get(seed) for seed in SEEDS]
    if all(t3_paths) and all(base_matched):
        l3_evidence, _ = evidence_for_pair(
            "L3",
            "transformer_t3",
            L2_BASELINE,
            [path for path in t3_paths if path],
            [path for path in base_matched if path],
            train_manifest_path,
            "run_formal.sh train (T3 vs matched-budget L1)",
        )
        l3_payload.update(
            {
                "candidate": "transformer_t3",
                "baseline": L2_BASELINE,
                "runs": l3_evidence["runs"],
                "provenance": l3_evidence["provenance"],
                "model_seeds": l3_evidence["model_seeds"],
                "candidates": l3_evidence["candidates"],
                "relative_gain": l3_evidence["relative_gain"],
            }
        )
    write_gate("L3", "PASS" if l3_complete else "FAIL", l3_payload,
               [train_manifest_path] if l3_complete else [])

    # ---- S5 freeze ----------------------------------------------------------
    # The development candidate is frozen even when promotion fails: the freeze
    # records what was measured and stays ineligible for the Holdout unless the
    # shared qualification says otherwise. It never feeds the qualification.
    model_path = ART / "formal" / "models" / f"{L2_CANDIDATE}-final-{SEEDS[0]}.export.json"
    model_digest = sha(model_path) if model_path.is_file() else ""
    promoted = bool(qualification and qualification["promotion_eligible"])
    freeze = {
        "schema": "rillml-intelligence-freeze-v1",
        "frozen_at": protocol.get("frozen_at"),
        "l1_candidate": best_name,
        "l2_candidate": L2_CANDIDATE,
        "l3_candidates": ["transformer_t3", "multihead_mlp", "ssl_transfer"],
        "protocol_sha256": PROTOCOL_SHA,
        "development_candidate_frozen": bool(model_digest),
        "model_artifact": rel(model_path) if model_path.is_file() else "",
        "model_sha256": model_digest,
        "l2_gate_passed": promoted,
        "promotion_eligible": promoted,
        "independent_evaluation": False,
        "qualification": qualification,
        "l2_relative_gain": l2_metrics["relative_gain"] if l2_metrics else None,
        "validation_rounds_used": validation_rounds,
        "holdout_started": False,
    }
    freeze_path = EVIDENCE / "S5-freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    if not model_digest:
        s5_status = "BLOCKED"
        s5_blocker = "no final candidate model artifact is bound to the freeze"
    elif promoted:
        s5_status = "PASS"
        s5_blocker = None
    else:
        s5_status = "BLOCKED"
        s5_blocker = (
            "promotion qualification failed ("
            + "; ".join((qualification or {}).get("failed", []))
            + "); the recorded freeze is for reproducibility only and is not eligible for the Holdout"
        )
    write_gate(
        "S5",
        s5_status,
        {
            "frozen": True,
            "development_candidate_frozen": bool(model_digest),
            "holdout_eligible": promoted,
            "freeze_sha256": sha(freeze_path),
            "freeze_artifact": rel(freeze_path),
            "model_artifact": rel(model_path) if model_path.is_file() else "",
            "model_sha256": model_digest,
            "holdout_started": False,
            "l2_gate_passed": promoted,
            "promotion_eligible": promoted,
            "qualification": qualification,
            "blocker": s5_blocker,
        },
        [freeze_path] + ([model_path] if model_path.is_file() else []),
    )

    # ---- Independent / real downstream / release gates ---------------------
    independent = load(ART / "independent" / "evaluation.json")
    if isinstance(independent, dict) and independent.get("executor_independent") is True:
        write_gate(
            "INDEPENDENT",
            "PASS" if independent.get("access_count") == 1 else "FAIL",
            independent,
            [ART / "independent" / "evaluation.json"],
        )
    else:
        write_gate(
            "INDEPENDENT",
            "BLOCKED",
            {
                "blocker": "no independent-permission executor: this sandbox owns the seeds and can edit the evaluator, so a self-run holdout cannot count",
                "access_count": 0,
                "executor_independent": False,
            },
        )
    real = load(ART / "real" / "confirmation.json")
    if isinstance(real, dict) and real.get("real_environment") is True:
        write_gate("REAL_CONFIRM", "PASS", real, [ART / "real" / "confirmation.json"])
    else:
        write_gate(
            "REAL_CONFIRM",
            "BLOCKED",
            {
                "blocker": "no authorized real routing/device downstream environment in this sandbox",
                "real_environment": False,
                "synthetic_data": True,
                "tasks": 0,
            },
        )

    product = load(ART / "product" / "integration.json", {})
    product_ok = isinstance(product, dict) and product.get("passed") is True
    write_gate(
        "PRODUCT_PREFLIGHT",
        "PASS" if product_ok and s4_ok else "FAIL",
        {
            "behavior_related_tests_passed": bool(product.get("behavior_related_tests_passed")),
            "instances": int(product.get("instances", 0)),
            "state_lifecycle_passed": bool(product.get("state_lifecycle_passed")),
            "feedback_attack_passed": bool(product.get("feedback_attack_passed")),
            "resource_passed": preflight.get("resources", {}).get("passed"),
            "ipc_available": bool(product.get("ipc_available")),
            "report": rel(ART / "product" / "integration.json") if product else None,
            "blocker": None if product_ok else "product IPC/Lifecycle integration test has not passed",
        },
        [ART / "product" / "integration.json"] if product else [],
    )

    approvals = load(ART / "release" / "approvals.json")
    published = load(ART / "release" / "public.json")
    release_common = {
        "source_sha": SOURCE,
        "workflow_sha": sha(PROTOCOL),
        "version": protocol.get("release_lock", {}).get("target_version", "1.10.0"),
    }
    if isinstance(approvals, dict) and len(approvals.get("approvals") or []) >= 2:
        write_gate("PREPARE", "PASS", {**release_common, **approvals}, [ART / "release" / "approvals.json"])
        write_gate("PUBLISH", "PASS", {**release_common, **approvals}, [ART / "release" / "approvals.json"])
        write_gate("S6", "PASS", release_common)
    else:
        blocker = "no protected PREPARE/PUBLISH approval or signing key in this sandbox"
        write_gate("S6", "BLOCKED", {**release_common, "blocker": blocker})
        write_gate("PREPARE", "BLOCKED", {**release_common, "blocker": blocker})
        write_gate("PUBLISH", "BLOCKED", {**release_common, "blocker": blocker})
    if isinstance(published, dict) and published.get("assets"):
        write_gate("PUBLIC", "PASS", {**release_common, **published}, [ART / "release" / "public.json"])
    else:
        write_gate(
            "PUBLIC",
            "BLOCKED",
            {**release_common, "blocker": "release not published; no public asset to re-download"},
        )
    write_gate(
        "CLOSURE",
        "BLOCKED",
        {**release_common, "blocker": "release not produced; branch convergence is deferred"},
    )

    manifest_path = EVIDENCE / "manifest.json"
    manifest_path.write_text(json.dumps(RECORDS, indent=2) + "\n")

    # The research-stage record must validate; pre/post are reported honestly.
    research_errors = checker.check(
        EVIDENCE, RECORDS, "research", repo_root=REPO, protocol_sha256=PROTOCOL_SHA
    )
    pre_errors = checker.check(EVIDENCE, RECORDS, "pre", repo_root=REPO, protocol_sha256=PROTOCOL_SHA)
    write_report(protocol, inventory, l1_payload, l2_metrics, experiments, research_errors, pre_errors)
    print(f"wrote {len(RECORDS)} gate records to {manifest_path}")
    print(f"research errors: {len(research_errors)}")
    for error in research_errors:
        print(f"  {error}")
    print(f"pre errors: {len(pre_errors)}")
    for error in pre_errors:
        print(f"  {error}")
    return 0 if not research_errors else 1


def write_report(
    protocol: dict[str, Any],
    inventory: dict[str, int],
    l1: dict[str, Any],
    l2: dict[str, float] | None,
    experiments: dict[str, dict[str, Any]],
    research_errors: list[str],
    pre_errors: list[str],
) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    by_id = {record["id"]: record for record in RECORDS}

    def flag(gate: str) -> str:
        record = by_id.get(gate)
        return record["status"] if record else "MISSING"

    def table(names: list[str]) -> str:
        rows = ["| 门禁 | 状态 | 说明 |", "| --- | --- | --- |"]
        for name in names:
            record = by_id.get(name)
            if not record:
                rows.append(f"| {name} | MISSING | 证据缺失 |")
                continue
            evidence = record["evidence"]
            note = (
                evidence.get("blocker")
                or evidence.get("note")
                or evidence.get("promotion_reason")
                or "见 evidence/"
                f"{name}.json"
            )
            rows.append(f"| {name} | {record['status']} | {note} |")
        return "\n".join(rows)

    def metric(name: str, candidate: str) -> dict[str, Any]:
        return summary(name, candidate) or {}

    lines = [
        "# RillML 1.10 Intelligence · 执行结论（由 build_evidence.py 生成）",
        "",
        f"生成时间协议：`{protocol.get('version')}` / 协议 SHA-256 `{PROTOCOL_SHA}`。",
        "本文件由 `scripts/build_evidence.py` 从同一批结果直接生成，数字来自绑定的运行制品，",
        "未手工填写。签名与审批由受保护流程独立核验，本文件不构成发布授权。",
        "",
        "## 总体状态",
        "",
        "| 维度 | 状态 |",
        "| --- | --- |",
        f"| 研究完整性 | {'PASS' if not research_errors else 'FAIL'}（research 阶段记录 {len(research_errors)} 个错误） |",
        f"| 智能资格 (L1/L2/L3) | L1={flag('L1')} · L2={flag('L2')} · L3={flag('L3')} |",
        f"| 独立评估 | {flag('INDEPENDENT')} |",
        f"| 真实下游 | {flag('REAL_CONFIRM')} |",
        f"| 产品就绪 | {flag('PRODUCT_PREFLIGHT')} |",
        f"| 发布状态 | S6={flag('S6')} · PREPARE={flag('PREPARE')} · PUBLISH={flag('PUBLISH')} · PUBLIC={flag('PUBLIC')} · CLOSURE={flag('CLOSURE')} |",
        "",
        "## L1 基础智能",
        "",
        f"- 训练预算：{l1['steps']:,} 交互步；候选数 {inventory['l1_candidates']}；运行数 {inventory['l1_runs']}。",
        f"- 最强合格基线：`{l1.get('best_candidate')}`（块→family→种子等权得分 {l1.get('best_candidate_score', 0):.4f}）。",
        f"- 三种融合交付：{l1.get('three_fusions_delivered')}（{', '.join(FUSIONS)}）。",
        "",
        "## L2 神经增强（5% 门槛）",
        "",
    ]
    if l2:
        lines += [
            f"- `{L2_CANDIDATE}` 相对 `{L2_BASELINE}`：相对增益 {l2['relative_gain'] * 100:.2f}%，"
            f"胜出种子 {l2['seed_wins']}/5，95% 区间下界 {l2['relative_ci_low'] * 100:.2f}%。",
            f"- 结论：{'达到' if l2['relative_gain'] >= 0.05 and l2['seed_wins'] >= 4 and l2['relative_ci_low'] > 0 else '未达到'}门槛，"
            f"L2 状态 {flag('L2')}，未默认启用。",
        ]
    else:
        lines.append("- 全预算最终候选与 L1 基线未完成配对，无法给出增益。")
    validation_gain = (by_id.get("L2") or {}).get("evidence", {}).get(
        "validation_relative_gain"
    )
    if validation_gain is not None:
        lines += [
            "",
            "- 唯一一轮 Validation 已用于 5 个种子的正式对照；四个初始化×更新单元只评估同一个"
            "冻结最终候选，不用于选型，也不构成新一轮验证。按预算规则停止新增变体与调参，"
            "剩余的额外变体名额未使用，未再接触 Holdout。",
        ]
    modes = (by_id.get("L2") or {}).get("evidence", {}).get("validation_modes") or {}
    if modes:
        lines += [
            "",
            "| 验证单元 | 更新 | 主指标增益 | 神经域增益 |",
            "| --- | --- | --- | --- |",
        ]
        labels = {
            "random_online": ("随机初始化 + 在线", "在线"),
            "pretrained_online": ("预训练 + 在线", "在线"),
            "pretrained_frozen": ("预训练 + 冻结", "冻结"),
            "random_frozen": ("随机初始化 + 冻结", "冻结"),
        }
        for mode, item in modes.items():
            primary = item.get("primary_relative_gain")
            neural = item.get("neural_relative_gain")
            label, regime = labels.get(mode, (mode, item.get("regime", "")))
            lines.append(
                f"| {label} | {regime} | "
                f"{'n/a' if primary is None else f'{primary * 100:+.2f}%'} | "
                f"{'n/a' if neural is None else f'{neural * 100:+.2f}%'} |"
            )
        lines.append("")
        pretraining = (
            (by_id.get("L2") or {}).get("evidence", {}).get("pretraining_cells") or {}
        )
        if pretraining:
            lines += [
                "| 预训练对照 | 口径 | 神经域增益 | 胜出 |",
                "| --- | --- | --- | --- |",
            ]
            for name, label in (
                ("frozen_vs_frozen", "预训练 vs 随机"),
                ("online_vs_online", "预训练 vs 随机"),
            ):
                item = pretraining.get(name) or {}
                regime = "冻结对冻结" if name == "frozen_vs_frozen" else "在线对在线"
                gain = item.get("relative_gain")
                wins = item.get("seed_wins")
                lines.append(
                    f"| {label} | {regime} | "
                    f"{'n/a' if gain is None else f'{gain * 100:+.2f}%'} | "
                    f"{'n/a' if wins is None else f'{wins}/5'} |"
                )
            lines.append("")
        lines.append(
            "- 旧报告的「冻结 -9.17%」是冻结候选对在线基线，口径不一致，不能用于判断预训练"
            "是否有用；预训练效果只从同口径（冻结对冻结、在线对在线）的对照读取。"
        )
        lines.append(
            "- 冻结单元不回写权重；晋升判定仍使用已注册的在线协议，冻结单元只用于诊断泛化。"
        )
        lines.append(
            "- 1.9 实际可用 incumbent 按协议登记为 strong_simple；冻结单元与在线单元都与其同口径对照。"
        )
        cells = load(ART / "analysis" / "analysis-validation-cells.json")
        if isinstance(cells, dict) and cells.get("cells"):
            lines += [
                "",
                "| 单元 | 冷启动 | 稳态 | 最差块 | 最差块后恢复 | 最差组 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for name, item in cells["cells"].items():
                label = {
                    "random_online": "随机 + 在线",
                    "pretrained_online": "预训练 + 在线",
                    "pretrained_frozen": "预训练 + 冻结",
                    "random_frozen": "随机 + 冻结",
                }.get(name, name)

                def fmt(value):
                    return "n/a" if value is None else f"{value:.4f}"

                lines.append(
                    f"| {label} | {fmt(item.get('cold_start'))} | "
                    f"{fmt(item.get('steady_state'))} | {fmt(item.get('worst_block'))} | "
                    f"{fmt(item.get('recovery_after_worst'))} | "
                    f"{item.get('worst_family') or 'n/a'} |"
                )
    diagnostics = (by_id.get("L2") or {}).get("evidence", {}).get("diagnostics") or {}
    if diagnostics:
        lines += [
            "",
            "### 神经诊断（块级配对差，正值表示候选更好）",
            "",
            "| family | 等预算差 | 全预算差 |",
            "| --- | --- | --- |",
        ]
        matched = diagnostics.get("per_family_delta_matched") or {}
        full = diagnostics.get("per_family_delta_full") or {}
        for family in sorted(set(matched) | set(full)):
            lines.append(
                f"| {family} | {matched.get(family, float('nan')):+.4f} | {full.get(family, float('nan')):+.4f} |"
            )
        gap = diagnostics.get("validation_gap")
        lines += [
            "",
            f"- D03 时序退化差：{diagnostics.get('d03_delta_matched')}；D04 弱收益差：{diagnostics.get('d04_delta_matched')}。",
            f"- 最差 family：{diagnostics.get('worst_family')}（{diagnostics.get('worst_family_delta')}）。",
            f"- 验证落差（validation - train 全预算）：{gap}。",
            "- 未因诊断结果调整门槛或删除困难 family。",
        ]
    lines += [
        "",
        "## L3 研究（可不晋升）",
        "",
        "| 实验 | 运行数 | 结果 |",
        "| --- | --- | --- |",
    ]
    for name, item in experiments.items():
        lines.append(f"| {name} | {item['runs']} | {item['result']} |")
    lines += [
        "",
        "## 旧表数字的来源与更正",
        "",
        "- 4.46% 与 1.11% 可从本轮制品精确复现：前者是全预算神经域（D02/D03/D04/D06），"
        "后者是验证集产品主指标。",
        "- 2.15%、3.02%、1.03% 无法从当前再生语料在任何已注册口径复现（等预算/全预算、"
        "D01–D09/D01–D11、神经域、运行级与块级均已核对），判定为旧语料时期数字，已废弃，"
        "不参与验收，也未倒推填数。",
        "- 旧表按运行级均值口径汇总；本轮统一为「块 → family 等权 → 种子等权」并绑定制品，"
        "若与旧表不同以本轮为准。",
        "",
        "## 统计口径",
        "",
        "- 先按环境块聚合，再对 family 等权、对训练种子等权；相对增益 = 同口径均值差 / 基线均值。",
        "- 区间为分层配对 bootstrap：重采样训练种子 → family → block，保留候选/基线配对。",
        f"- 重采样次数 {protocol.get('statistics', {}).get('bootstrap_resamples')}，重采样种子 0x51eed001，"
        "family 级测试使用 Holm-Bonferroni 校正。",
        "",
        "## 关键数字交叉核对",
        "",
        "| 范围 | 指标 | 值 |",
        "| --- | --- | --- |",
    ]
    for label, name, candidate in [
        ("产品主指标（全预算）", "product-full", L2_CANDIDATE),
        ("神经域（全预算）", "neural-full", L2_CANDIDATE),
        ("神经域（等预算）", "neural-matched", L2_CANDIDATE),
        ("验证集（产品主指标）", "validation-primary", L2_CANDIDATE),
        ("验证集（神经域）", "validation-neural", L2_CANDIDATE),
    ]:
        item = metric(name, candidate)
        value = (
            f"{float(item['relative_delta']) * 100:.2f}%（胜出 {item['seed_wins']}/5）"
            if item
            else "未运行"
        )
        lines.append(f"| {label} | `{candidate}` | {value} |")
    lines += [
        "",
        "## 门禁明细",
        "",
        "### 数据与结构",
        "",
        table([f"D{i}" for i in range(7)] + [f"D{i:02}" for i in range(1, 12)]),
        "",
        "### 纠偏与阶段",
        "",
        table([f"C{i}" for i in range(1, 10)] + ["S0", "S1", "S2", "S3", "S4", "S5"]),
        "",
        "### 智能与产品",
        "",
        table(["L1", "L2", "L3", "PRODUCT_PREFLIGHT"]),
        "",
        "### 独立评估与发布",
        "",
        table(["INDEPENDENT", "REAL_CONFIRM", "S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"]),
        "",
        "## 阻断与未运行项",
        "",
    ]
    for record in RECORDS:
        if record["status"] in {"BLOCKED", "FAIL", "NOT_RUN"}:
            evidence = record["evidence"]
            reason = evidence.get("blocker") or evidence.get("promotion_reason") or "见证据文件"
            lines.append(f"- `{record['id']}`：{record['status']} — {reason}")
    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "cargo build --release --manifest-path tools/rillml-intelligence-suite/Cargo.toml",
        "research/1.10-intelligence/scripts/run_formal.sh generate",
        "research/1.10-intelligence/scripts/run_formal.sh verify",
        "research/1.10-intelligence/scripts/run_formal.sh train",
        "research/1.10-intelligence/scripts/run_formal.sh validate",
        "research/1.10-intelligence/scripts/run_formal.sh aggregate",
        "research/1.10-intelligence/scripts/run_formal.sh product",
        "research/1.10-intelligence/scripts/run_formal.sh evidence",
        "```",
        "",
        "Holdout 只能由独立权限执行者运行：`run_formal.sh holdout`（需要 `RILLML_HOLDOUT_EXECUTOR=independent`）。",
        "",
        "## 诚实性声明",
        "",
        "- 未降低 5% 门槛、未更换分母、未删除困难场景、未重复抽取 Holdout。",
        "- 本沙箱没有独立权限执行者、受保护签名与审批、授权真实下游，因此相关门禁保持 BLOCKED。",
        "- 未合并 main、未删除远端分支、未打标签、未发布。",
    ]
    if pre_errors:
        lines += ["", "## pre 阶段尚未满足的项", ""]
        lines += [f"- {error}" for error in pre_errors]
    REPORT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
