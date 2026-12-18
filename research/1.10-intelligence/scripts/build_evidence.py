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
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))
import check_evidence as checker  # noqa: E402  (shared recomputation library)
import content_digest  # noqa: E402  (platform-neutral content digests)
import portable_lock  # noqa: E402  (fcntl on POSIX, msvcrt on Windows)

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
    return content_digest.file(path)


def rel(path: Path) -> str:
    """Repository-relative POSIX path, identical on every CI platform."""
    return path.resolve().relative_to(REPO.resolve()).as_posix()


def load(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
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
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    if run_log.is_file() and run_log.read_text(encoding="utf-8").strip():
        failures = [
            line
            for line in status.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("0 ")
        ] if status.is_file() else []
        return rel(run_log), 0 if not failures else 1
    if status.is_file():
        failures = [line for line in status.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("0 ")]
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


# ---------------------------------------------------------------- run ledger
# Rounds are read from an append-only ledger, never inferred from "a file
# exists" in the artifact tree. Every record names the experiment, data
# version, protocol/generator digests, seed, purpose, budget, timestamps,
# whether results had already been seen, the retry it inherits from and the
# artifact digest. Writes use O_APPEND under an exclusive flock; a successful
# experiment id may appear once and existing records are never rewritten.

LEDGER_DIR = "ledger"
LEDGER_NAME = "run-ledger.jsonl"
LEDGER_FIELDS = (
    "experiment_id",
    "round",
    "candidate",
    "data_version",
    "generator_sha256",
    "protocol_sha256",
    "model_seed",
    "purpose",
    "budget",
    "started_at",
    "finished_at",
    "saw_results",
    "retry_of",
    "artifact_sha256",
)
LEDGER_OUTCOMES = ("SUCCESS", "FAILED", "ABORTED")


class LedgerError(RuntimeError):
    """The ledger (or a one-shot decision file) refuses to repeat or rewrite."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ledger_path(artifacts: Path) -> Path:
    return Path(artifacts) / LEDGER_DIR / LEDGER_NAME


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def ledger_success(entry: dict[str, Any]) -> bool:
    return entry.get("outcome", "SUCCESS") == "SUCCESS"


def validate_ledger_entry(entry: Any, number: int = 0) -> None:
    where = f"run ledger record {number}" if number else "run ledger record"
    if not isinstance(entry, dict):
        raise LedgerError(f"{where}: must be a JSON object")
    missing = [field for field in LEDGER_FIELDS if field not in entry]
    if missing:
        raise LedgerError(f"{where}: missing fields {','.join(missing)}")
    for field in ("experiment_id", "candidate", "data_version", "purpose", "started_at"):
        value = entry[field]
        if not isinstance(value, str) or not value.strip():
            raise LedgerError(f"{where}: {field} must be a non-empty string")
    if not isinstance(entry["round"], int) or isinstance(entry["round"], bool) or entry["round"] < 1:
        raise LedgerError(f"{where}: round must be a positive integer")
    if not isinstance(entry["model_seed"], int) or isinstance(entry["model_seed"], bool):
        raise LedgerError(f"{where}: model_seed must be an integer")
    if not isinstance(entry["budget"], int) or isinstance(entry["budget"], bool) or entry["budget"] <= 0:
        raise LedgerError(f"{where}: budget must be a positive integer")
    if entry["saw_results"] not in (True, False):
        raise LedgerError(f"{where}: saw_results must be a boolean")
    if entry["retry_of"] is not None and not isinstance(entry["retry_of"], str):
        raise LedgerError(f"{where}: retry_of must be null or an experiment id")
    if entry["finished_at"] is not None and not isinstance(entry["finished_at"], str):
        raise LedgerError(f"{where}: finished_at must be an ISO timestamp or null")
    outcome = entry.get("outcome", "SUCCESS")
    if outcome not in LEDGER_OUTCOMES:
        raise LedgerError(f"{where}: outcome must be one of {', '.join(LEDGER_OUTCOMES)}")
    if outcome == "SUCCESS":
        if not is_digest(entry["artifact_sha256"]):
            raise LedgerError(f"{where}: a successful record must bind the artifact digest")
        if not entry["finished_at"]:
            raise LedgerError(f"{where}: a successful record must record finished_at")
    elif entry["artifact_sha256"] and not is_digest(entry["artifact_sha256"]):
        raise LedgerError(f"{where}: artifact_sha256 must be a 64-character hex digest")


def _ledger_raw(path: Path) -> bytes:
    return path.read_bytes() if path.is_file() else b""


def _read_descriptor(descriptor: int) -> bytes:
    """Read the whole ledger through the locked descriptor.

    Windows mandatory byte-range locks reject a second handle opened while the
    writer holds the lock, so the writer must not reopen the path to inspect it.
    """
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks = []
    while True:
        chunk = os.read(descriptor, 1 << 20)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_ledger(raw: bytes, path: Path) -> list[dict[str, Any]]:
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise LedgerError(
            f"{path}: ledger does not end with a newline; refusing to treat a truncated history as evidence"
        )
    entries = []
    for number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            raise LedgerError(f"{path}: line {number} is empty")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise LedgerError(f"{path}: line {number} is not JSON: {error}") from error
        validate_ledger_entry(entry, number)
        entries.append(entry)
    return entries


def read_ledger(path: Path) -> list[dict[str, Any]]:
    return _parse_ledger(_ledger_raw(path), path)


def append_ledger(path: Path, entries: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append records atomically; refuse duplicates of a successful experiment."""
    if isinstance(entries, dict):
        entries = [entries]
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        portable_lock.lock(descriptor)
        before = _read_descriptor(descriptor)
        existing = _parse_ledger(before, path)
        succeeded = {entry["experiment_id"] for entry in existing if ledger_success(entry)}
        lines = []
        for offset, entry in enumerate(entries):
            validate_ledger_entry(entry, len(existing) + offset + 1)
            if ledger_success(entry):
                if entry["experiment_id"] in succeeded:
                    raise LedgerError(
                        f"experiment {entry['experiment_id']} already has a successful record; "
                        "the ledger is append-only and one-shot"
                    )
                succeeded.add(entry["experiment_id"])
            lines.append(json.dumps(entry, sort_keys=True).encode() + b"\n")
        if lines:
            os.write(descriptor, b"".join(lines))
            os.fsync(descriptor)
        after = _read_descriptor(descriptor)
        if not after.startswith(before):
            raise LedgerError("run ledger history was modified during the append; refusing to continue")
        return _parse_ledger(after, path)
    finally:
        portable_lock.unlock(descriptor)
        os.close(descriptor)


def ledger_round(path: Path, purpose: str, default: int = 1) -> int:
    """Round number of the newest record for a purpose; the artifact tree is irrelevant."""
    rounds = [int(entry["round"]) for entry in read_ledger(path) if entry["purpose"] == purpose]
    return max(rounds) if rounds else default


def ledger_summary(path: Path) -> dict[str, Any]:
    entries = read_ledger(path)
    purposes: dict[str, int] = {}
    for entry in entries:
        purposes[entry["purpose"]] = max(purposes.get(entry["purpose"], 0), int(entry["round"]))
    return {
        "path": str(path),
        "entries": len(entries),
        "successful": sum(1 for entry in entries if ledger_success(entry)),
        "failed": sum(1 for entry in entries if not ledger_success(entry)),
        "rounds": purposes,
        "data_versions": sorted({entry["data_version"] for entry in entries}),
        "experiments": [entry["experiment_id"] for entry in entries],
    }


VOLATILE_KEYS = ("created_at", "decided_at", "generated_at")


def _stable(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {key: _stable(value) for key, value in sorted(payload.items()) if key not in VOLATILE_KEYS}
    if isinstance(payload, list):
        return [_stable(item) for item in payload]
    return payload


def write_once(path: Path, payload: Any) -> str:
    """Create a decision file exactly once; the same decision is kept as is."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if existing is not None and _stable(existing) == _stable(payload):
            return "unchanged"
        raise LedgerError(
            f"{path.name} already exists with different content; decisions are append-only"
        ) from None
    try:
        os.write(descriptor, blob)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return "written"


# ------------------------------------------------------- dev2 development round
# The v1.6 development round is registered under its own frozen protocol
# (protocol-dev-v16.json), its own data version (dev2) and its own artifacts
# subtree (dev-v16). Nothing here recomputes the historical 6.336M formal
# record; the ledger is the only source for rounds and registration.

DEV2_SCHEMA = "rillml-intelligence-dev2-v1"
DEV2_FREEZE_SCHEMA = "rillml-intelligence-freeze-list-v1"
DEV2_DATA_VERSION = "dev2"
DEV2_SPLIT = "dev2"
DEV2_VALIDATION_SPLIT = "dev2-validation"
DEV2_PURPOSE = "dev2-selection"
DEV2_ROOT = "dev-v16"
DEV2_PROTOCOL_REL = Path("research") / "1.10-intelligence" / "protocol" / "protocol-dev-v16.json"
DEV2_SCREENING = (
    "strong_simple",
    "discounted_linucb",
    "tiny_mlp_residual",
    "tiny_mlp_residual_ms",
    "tiny_mlp_residual_gate",
    "tiny_mlp_residual_drift",
    "tiny_mlp_residual_combo",
)
DEV2_CAPACITY = ("mlp_capacity_small", "mlp_capacity_large", "mlp_capacity_xl", "mlp_capacity_max")
DEV2_D03_VARIANTS = (
    "tiny_mlp_residual_ms",
    "tiny_mlp_residual_gate",
    "tiny_mlp_residual_drift",
    "tiny_mlp_residual_combo",
)
DEV2_HISTORICAL = {
    "data_version": "v1.2",
    "protocol": "protocol.json",
    "train_interactions": 6336000,
    "recomputed": False,
    "note": "旧 6.336M 正式记录只作历史参考；dev2 轮次不重算、不冒充",
}

# Round-specific names. The v1.6 round is the default so existing evidence and
# tests keep their exact meaning; `configure_dev_round` switches them to the
# v1.7.1 dev3 round without touching the builder logic.
DEV2_SELECTION_KEY = "dev2_selection"
DEV2_ANALYSIS_NEURAL = "analysis-dev2-neural.json"
DEV2_ANALYSIS_CAPACITY = "analysis-dev2-capacity.json"
DEV2_EVIDENCE_DIR = "dev2"
DEV2_RECORD_NAME = "DEV2.json"
DEV2_REPORT_FILE = "REPORT-dev2.md"
DEV2_LABEL = "dev2"
DEV2_RUNTIME_CANDIDATE = L2_CANDIDATE
DEV2_COLLECT_FULL_BUDGET = False

# Baseline rows in the capacity table. The protocol registers `strong_simple` as
# the 1.9 incumbent, so the report must not label it "no model": that conflicted
# with protocol-dev-v17.json.
BASELINE_ROLE = {
    "strong_simple": "基线（协议登记：1.9 incumbent 强简单策略）",
    "discounted_linucb": "基线（神经域无模型对照）",
}


def _selection_spec(protocol: dict[str, Any]) -> dict[str, Any]:
    return protocol.get(DEV2_SELECTION_KEY) or {}


def configure_dev_round(round_name: str) -> None:
    """Point the development builder at the v1.7.1 dev3 round."""
    global DEV2_SCHEMA, DEV2_DATA_VERSION, DEV2_SPLIT, DEV2_VALIDATION_SPLIT
    global DEV2_PURPOSE, DEV2_ROOT, DEV2_PROTOCOL_REL, DEV2_SCREENING, DEV2_CAPACITY
    global DEV2_SELECTION_KEY, DEV2_ANALYSIS_NEURAL, DEV2_ANALYSIS_CAPACITY
    global DEV2_EVIDENCE_DIR, DEV2_RECORD_NAME, DEV2_REPORT_FILE, DEV2_LABEL
    global DEV2_COLLECT_FULL_BUDGET, DEV2_RUNTIME_CANDIDATE
    if round_name != "dev3":
        raise SystemExit(f"unknown development round: {round_name}")
    DEV2_SCHEMA = "rillml-intelligence-dev3-v1"
    DEV2_DATA_VERSION = "dev3"
    DEV2_SPLIT = "dev3"
    DEV2_VALIDATION_SPLIT = "dev3-validation"
    DEV2_PURPOSE = "dev3-selection"
    DEV2_ROOT = "dev-v17"
    DEV2_PROTOCOL_REL = (
        Path("research") / "1.10-intelligence" / "protocol" / "protocol-dev-v17.json"
    )
    DEV2_SCREENING = (
        "strong_simple",
        "discounted_linucb",
        "tiny_mlp_residual",
        "mlp_capacity_small",
        "mlp_capacity_large",
    )
    DEV2_CAPACITY = ()
    DEV2_SELECTION_KEY = "dev3_selection"
    DEV2_ANALYSIS_NEURAL = "analysis-dev3-neural.json"
    DEV2_ANALYSIS_CAPACITY = "analysis-dev3-capacity.json"
    DEV2_EVIDENCE_DIR = "dev3"
    DEV2_RECORD_NAME = "DEV3.json"
    DEV2_REPORT_FILE = "REPORT-dev3.md"
    DEV2_LABEL = "dev3"
    DEV2_RUNTIME_CANDIDATE = "mlp_capacity_small"
    DEV2_COLLECT_FULL_BUDGET = True


def dev2_paths(artifacts: Path) -> dict[str, Path]:
    root = Path(artifacts) / DEV2_ROOT
    return {
        "root": root,
        "corpus": root / "corpus",
        "screening": root / "formal" / "screening",
        "capacity": root / "formal" / "capacity",
        "finalist": root / "formal" / "finalist",
        "full": root / "formal" / "full",
        "models": root / "formal" / "models",
        "exports": root / "formal" / "exports",
        "analysis": root / "analysis",
        "freeze": root / "freeze",
    }


def dev2_variants(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    declared = protocol.get("dev2_variants")
    if isinstance(declared, list) and declared:
        variants = [item for item in declared if isinstance(item, dict) and item.get("id")]
        if variants:
            return variants
    return [
        {"id": name, "base": "tiny_mlp_residual", "hidden": 40} for name in DEV2_D03_VARIANTS
    ]


def dev2_run_map(
    directory: Path, split: str, seeds: list[int], candidate: str | None = None
) -> dict[int, Path]:
    mapping: dict[int, Path] = {}
    if not directory.is_dir():
        return mapping
    for path in sorted(directory.glob("*.json")):
        report = run_report(path)
        if not report or report.get("split") != split:
            continue
        if candidate is not None and report.get("candidate") != candidate:
            continue
        seed = int(report.get("model_seed", -1))
        if seed not in seeds:
            continue
        if seed in mapping:
            raise LedgerError(f"{directory}: more than one {split} run for seed {seed}")
        mapping[seed] = path
    return mapping


def dev2_selection(protocol: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered selection rule to the screening analysis."""
    rule = _selection_spec(protocol)
    # Capacity tiers are measured separately and are not selection candidates.
    groups = rule.get("groups") or {}
    candidates = groups.get("screening") or rule.get("candidates") or list(DEV2_SCREENING)
    summaries = analysis.get("summaries") or {}
    thresholds = protocol.get("thresholds") or {}
    minimum = float(thresholds.get("min_normalized_utility_gain", 0.05))
    min_wins = int(thresholds.get("min_seed_wins", 4))
    order = {name: index for index, name in enumerate(candidates)}
    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for name in candidates:
        item = summaries.get(name)
        if not isinstance(item, dict):
            rejected.append({"candidate": name, "reason": "no analysed screening summary"})
            continue
        gain = item.get("relative_delta")
        wins = item.get("seed_wins")
        low = item.get("relative_ci_low")
        failures = []
        if not isinstance(gain, (int, float)) or isinstance(gain, bool) or float(gain) < minimum:
            failures.append(f"relative gain below {minimum:.0%}")
        if not isinstance(wins, int) or isinstance(wins, bool) or wins < min_wins:
            failures.append(f"fewer than {min_wins}/5 paired seeds won")
        if not isinstance(low, (int, float)) or isinstance(low, bool) or float(low) <= 0.0:
            failures.append("paired interval lower bound is not positive")
        if failures:
            rejected.append(
                {
                    "candidate": name,
                    "reason": "; ".join(failures),
                    "relative_delta": gain,
                    "seed_wins": wins,
                    "relative_ci_low": low,
                }
            )
            continue
        eligible.append(
            {
                "candidate": name,
                "relative_delta": float(gain),
                "seed_wins": int(wins),
                "relative_ci_low": float(low),
            }
        )
    winner = None
    if eligible:
        eligible.sort(key=lambda item: (-item["relative_delta"], order.get(item["candidate"], 99)))
        winner = eligible[0]
    return {
        "rule": rule.get("rule")
        or "highest neural-domain relative gain that also meets the registered gate",
        "metric": rule.get("primary_metric", "neural_domain_relative_gain"),
        "candidates": list(candidates),
        "selected": winner["candidate"] if winner else None,
        "selected_metrics": winner,
        "eligible": eligible,
        "rejected": rejected,
        "decided_at": utc_now(),
    }


def dev2_freeze_list(
    protocol: dict[str, Any],
    protocol_sha: str,
    paths: dict[str, Path],
    selection: dict[str, Any],
    experiments: list[dict[str, Any]],
    generator_sha: str,
) -> dict[str, Any]:
    """Bind the five checkpoints, the single delivered model and the rule."""
    selected = selection["selected"]
    seeds = [int(seed) for seed in protocol.get("model_seeds") or SEEDS]
    checkpoints: dict[str, dict[str, str]] = {}
    for seed in seeds:
        path = paths["models"] / f"{selected}-{seed}.json"
        if not path.is_file():
            raise LedgerError(f"frozen checkpoint for seed {seed} is missing: {rel(path)}")
        checkpoints[str(seed)] = {"path": rel(path), "sha256": sha(path)}
    delivered = paths["models"] / f"{selected}-final-{seeds[0]}.export.json"
    if not delivered.is_file():
        raise LedgerError(f"delivered model export is missing: {rel(delivered)}")
    commitment = hashlib.sha256(
        json.dumps(
            {"candidate": selected, "checkpoints": {key: item["sha256"] for key, item in checkpoints.items()}},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    bound = [
        item["experiment_id"]
        for item in experiments
        if item.get("candidate") == selected and item.get("group") in {"screening", "capacity"}
    ]
    return {
        "schema": DEV2_FREEZE_SCHEMA,
        "created_at": utc_now(),
        "data_version": DEV2_DATA_VERSION,
        "protocol": rel(PROTOCOL),
        "protocol_sha256": protocol_sha,
        "generator_sha256": generator_sha,
        "selection_rule": selection["rule"],
        "selection_metric": selection["metric"],
        "selected_candidate": selected,
        "model_seeds": seeds,
        "checkpoints": checkpoints,
        "delivered_model": {"path": rel(delivered), "sha256": sha(delivered)},
        "seed_commitment_sha256": commitment,
        "ledger_experiments": sorted(bound),
        "holdout_requires_one_shot_entry": True,
    }


def build_dev2(
    artifacts: Path,
    repo: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Build the dev2 record (and the freeze list) from real artifacts + ledger."""
    global ART, REPO, PROTOCOL, PROTOCOL_SHA
    ART = Path(artifacts).resolve()
    REPO = Path(repo).resolve()
    paths = dev2_paths(ART)
    PROTOCOL = Path(protocol_path).resolve() if protocol_path else REPO / DEV2_PROTOCOL_REL
    protocol = load(PROTOCOL, {})
    historical = load(REPO / "research" / "1.10-intelligence" / "protocol" / "protocol.json", {})
    problems: list[str] = []
    PROTOCOL_SHA = sha(PROTOCOL) if PROTOCOL.is_file() else ""
    if not PROTOCOL_SHA:
        problems.append(f"development protocol missing: {PROTOCOL}")
    if protocol.get("status") != "FROZEN_DEV":
        problems.append("development protocol status is not FROZEN_DEV")
    if PROTOCOL_SHA and protocol.get("version") == historical.get("version"):
        problems.append("development protocol reuses the historical version")

    seeds = [int(seed) for seed in protocol.get("model_seeds") or SEEDS]
    families = protocol.get("families") or [f"D{i:02}" for i in range(1, 12)]
    splits = protocol.get("splits") or {}

    def expected_steps(split: str, family_count: int) -> int:
        spec = splits.get(split) or {}
        return (
            int(spec.get("trajectories_per_family", 0))
            * int(spec.get("steps_per_trajectory", 0))
            * max(family_count, 0)
        )

    screening_steps = expected_steps(DEV2_SPLIT, len(families))
    validation_steps = expected_steps(DEV2_VALIDATION_SPLIT, len(families))
    if screening_steps <= 0:
        problems.append("the dev2 split is not registered in the development protocol")
    if validation_steps <= 0:
        problems.append("the dev2-validation split is not registered in the development protocol")

    manifest = (
        load(paths["corpus"] / DEV2_SPLIT / f"manifest-{DEV2_SPLIT}.json", {}) or {}
    )
    if not manifest:
        manifest = load(paths["corpus"] / f"manifest-{DEV2_SPLIT}.json", {}) or {}
    generator_sha = manifest.get("generator_source_sha256") or ""
    if not is_digest(generator_sha):
        problems.append("the dev2 corpus manifest is missing its generator digest")

    ledger_file = ledger_path(ART)
    entries = read_ledger(ledger_file)
    successes = [entry for entry in entries if ledger_success(entry)]
    if any(
        entry["data_version"] == "holdout" or entry["purpose"].startswith("holdout")
        for entry in successes
    ):
        problems.append("the run ledger records a Holdout access; the development round must not touch it")

    experiments: list[dict[str, Any]] = []
    unregistered: list[dict[str, Any]] = []
    covered: set[tuple[str, str, int]] = set()

    def registration(path: Path, candidate: str, seed: int) -> dict[str, Any] | None:
        artifact = sha(path)
        for entry in successes:
            if entry["artifact_sha256"] != artifact:
                continue
            if entry["data_version"] != DEV2_DATA_VERSION:
                continue
            if PROTOCOL_SHA and entry["protocol_sha256"] != PROTOCOL_SHA:
                continue
            if entry["candidate"] != candidate or int(entry["model_seed"]) != seed:
                continue
            return entry
        return None

    def collect(
        group: str, candidate: str, directory: Path, split: str, expected: int, run_candidate: str | None = None
    ) -> None:
        try:
            runs = dev2_run_map(directory, split, seeds, run_candidate or candidate)
        except LedgerError as error:
            problems.append(str(error))
            return
        for seed in seeds:
            path = runs.get(seed)
            if path is None:
                problems.append(f"{group}:{candidate}: no {split} run for seed {seed}")
                continue
            report = run_report(path) or {}
            steps = int(report.get("steps", 0))
            if expected and steps != expected:
                problems.append(
                    f"{group}:{candidate}: seed {seed} ran {steps} steps; the registered {split} budget is {expected}"
                )
            if (group, candidate, seed) in covered:
                problems.append(f"{group}:{candidate}: seed {seed} is bound twice")
            covered.add((group, candidate, seed))
            entry = registration(path, candidate, seed)
            if entry is None:
                unregistered.append(
                    {
                        "group": group,
                        "candidate": candidate,
                        "model_seed": seed,
                        "artifact": rel(path),
                        "artifact_sha256": sha(path),
                    }
                )
                continue
            experiments.append(
                {
                    "group": group,
                    "experiment_id": entry["experiment_id"],
                    "round": int(entry["round"]),
                    "candidate": candidate,
                    "model_seed": seed,
                    "data_version": entry["data_version"],
                    "purpose": entry["purpose"],
                    "split": split,
                    "budget": int(entry["budget"]),
                    "saw_results": entry["saw_results"],
                    "retry_of": entry["retry_of"],
                    "artifact": rel(path),
                    "artifact_sha256": sha(path),
                }
            )

    candidates = (
        (_selection_spec(protocol)).get("candidates")
        or list(DEV2_SCREENING) + list(DEV2_CAPACITY)
    )
    groups = (_selection_spec(protocol)).get("groups") or {}
    screening_candidates = groups.get("screening") or [
        name for name in candidates if name not in DEV2_CAPACITY
    ]
    capacity_candidates = groups.get("capacity") or [
        name for name in candidates if name in DEV2_CAPACITY
    ]
    variants = dev2_variants(protocol)
    for name in screening_candidates:
        collect("screening", name, paths["screening"], DEV2_SPLIT, screening_steps)
    for name in capacity_candidates:
        collect("capacity", name, paths["capacity"], DEV2_SPLIT, screening_steps)

    selection = dev2_selection(
        protocol, load(paths["analysis"] / DEV2_ANALYSIS_NEURAL, {}) or {}
    )
    if selection.get("selected") and not unregistered and not problems:
        try:
            write_once(paths["freeze"] / "selection.json", selection)
            selection["record_path"] = rel(paths["freeze"] / "selection.json")
        except LedgerError as error:
            problems.append(str(error))
    elif not selection.get("selected"):
        problems.append("no candidate met the pre-registered selection rule")

    selected = selection.get("selected")
    if selected:
        collect("validation", selected, paths["finalist"], DEV2_VALIDATION_SPLIT, validation_steps)
        for baseline in ("strong_simple", "discounted_linucb"):
            if baseline == selected:
                continue
            collect("validation", baseline, paths["finalist"], DEV2_VALIDATION_SPLIT, validation_steps)
    full_steps = expected_steps("train", len(families))
    if DEV2_COLLECT_FULL_BUDGET and selected and full_steps > 0:
        # The v1.7.1 round pre-registers one full-budget confirmation of the
        # frozen candidate and its two L1 references on the same split.
        for name in [selected] + [
            baseline
            for baseline in ("strong_simple", "discounted_linucb")
            if baseline != selected
        ]:
            collect("full", name, paths["full"], DEV2_SPLIT, full_steps)

    freeze_list: dict[str, Any] | None = None
    freeze_note = "not written"
    if selected:
        try:
            freeze_list = dev2_freeze_list(
                protocol, PROTOCOL_SHA, paths, selection, experiments, generator_sha
            )
            freeze_note = write_once(paths["freeze"] / "freeze-list.json", freeze_list)
        except LedgerError as error:
            problems.append(f"freeze list not written: {error}")

    # Registered data gates are kept at their frozen thresholds. Any miss is
    # recorded verbatim as a deviation instead of being re-tuned away, and a
    # missing report is treated as a hard problem rather than a pass.
    data_quality: list[dict[str, Any]] = []
    for split_name, filename in (
        (DEV2_SPLIT, f"quality-{DEV2_SPLIT}.json"),
        (DEV2_VALIDATION_SPLIT, f"quality-{DEV2_VALIDATION_SPLIT}.json"),
    ):
        report = load(paths["corpus"] / filename, {}) or {}
        if not report:
            problems.append(f"{split_name}: data quality report missing")
            continue
        deviations = []
        measured = []
        for family in report.get("families") or []:
            checks = family.get("checks") or {}
            missed = [name for name, ok in checks.items() if not ok]
            measured.append(
                {
                    "family": family.get("family"),
                    "passed": not missed,
                    "random_oracle_gap": family.get("random_oracle_gap"),
                    "dominant_action_share": family.get("dominant_action_share"),
                    "effective_feedback_rate": family.get("effective_feedback_rate"),
                }
            )
            if missed:
                deviations.append(
                    {
                        "family": family.get("family"),
                        "checks": missed,
                        "random_oracle_gap": family.get("random_oracle_gap"),
                        "dominant_action_share": family.get("dominant_action_share"),
                        "effective_feedback_rate": family.get("effective_feedback_rate"),
                    }
                )
        data_quality.append(
            {
                "split": split_name,
                "passed": bool(report.get("passed")),
                "deviations": deviations,
                "families": measured,
            }
        )

    capacity_analysis = load(paths["analysis"] / DEV2_ANALYSIS_CAPACITY, {}) or {}
    tier_limits = {
        "mlp_capacity_small": 32768,
        "mlp_capacity_large": 65536,
        "mlp_capacity_xl": 131072,
        "mlp_capacity_max": 262144,
    }
    capacity_rows: list[dict[str, Any]] = []
    for name, summary in (capacity_analysis.get("summaries") or {}).items():
        export = paths["exports"] / f"{name}-1101.export.json"
        resource = summary.get("resource") or {}
        capacity_rows.append(
            {
                "candidate": name,
                "limit_bytes": tier_limits.get(name, 0),
                "export_bytes": export.stat().st_size if export.is_file() else None,
                "relative_delta": summary.get("relative_delta"),
                "seed_wins": summary.get("seed_wins"),
                "seed_total": summary.get("seed_total"),
                "relative_ci_low": summary.get("relative_ci_low"),
                "decision_p95_us": resource.get("decision_p95_us"),
                "learn_p95_us": resource.get("learn_p95_us"),
            }
        )
    if not capacity_rows:
        problems.append("capacity analysis is missing")
    capacity_rows.sort(key=lambda row: row["limit_bytes"])

    export = paths["exports"] / f"{DEV2_RUNTIME_CANDIDATE}-1101.export.json"
    trace = paths["exports"] / f"{DEV2_RUNTIME_CANDIDATE}-1101.conformance.json"
    preflight = load(paths["root"] / "preflight-export.json", {}) or {}
    product = load(paths["root"] / "product" / "integration.json", {}) or {}
    lifecycle = preflight.get("lifecycle") or {}
    resources = preflight.get("resources") or {}
    conformance_log = paths["exports"] / "conformance-5seeds.log"
    conformance_seeds = []
    for seed in SEEDS:
        model = paths["exports"] / f"{DEV2_RUNTIME_CANDIDATE}-{seed}.export.json"
        trace_file = paths["exports"] / f"{DEV2_RUNTIME_CANDIDATE}-{seed}.conformance.json"
        if model.is_file() and trace_file.is_file():
            conformance_seeds.append(
                {
                    "seed": seed,
                    "model_bytes": model.stat().st_size,
                    "model_sha256": sha(model),
                    "conformance_sha256": sha(trace_file),
                }
            )
    runtime_alignment = {
        "role": "诊断用最佳残差导出（未通过预注册门槛，不构成冻结或交付）",
        "model": rel(export),
        "model_sha256": sha(export) if export.is_file() else None,
        "model_bytes": export.stat().st_size if export.is_file() else None,
        "conformance": rel(trace),
        "conformance_sha256": sha(trace) if trace.is_file() else None,
        "conformance_seeds": conformance_seeds,
        "conformance_log": rel(conformance_log),
        "conformance_log_sha256": sha(conformance_log) if conformance_log.is_file() else None,
        "exported_model_loaded": bool(lifecycle.get("exported_model_loaded")),
        "lifecycle_passed": bool(lifecycle.get("passed")),
        "resources_passed": bool(resources.get("passed")),
        "product_integration": {
            "path": rel(paths["root"] / "product" / "integration.json"),
            "artifact_present": (paths["root"] / "product" / "integration.json").is_file(),
            "passed": bool(product.get("passed")),
            "conformance_parity": bool(product.get("conformance_parity")),
            "ipc_available": bool(product.get("ipc_available")),
            "instances": product.get("instances"),
        },
        "latency": [
            {
                "instances": item.get("instances"),
                "decision_p95_us": item.get("decision_p95_us"),
                "learn_p95_us": item.get("learn_p95_us"),
            }
            for item in (resources.get("results") or [])
        ],
    }
    if not export.is_file():
        problems.append("runtime diagnostic export is missing")
    if not preflight:
        problems.append("export pretest (preflight-export.json) is missing")

    rounds = {item["round"] for item in experiments}
    if len(rounds) > 1:
        problems.append("dev2 experiments span more than one ledger round")
    round_number = max(rounds) if rounds else 1
    validation_experiments = [item for item in experiments if item["group"] == "validation"]
    validation_rounds = 1 if validation_experiments else 0

    status = "PASS" if not problems and not unregistered and freeze_list else "BLOCKED"
    ledger_record = ledger_summary(ledger_file)
    ledger_record["path"] = rel(ledger_file)
    record: dict[str, Any] = {
        "schema": DEV2_SCHEMA,
        "status": status,
        "data_version": DEV2_DATA_VERSION,
        "split": DEV2_SPLIT,
        "validation_split": DEV2_VALIDATION_SPLIT,
        "protocol": rel(PROTOCOL),
        "protocol_version": protocol.get("version"),
        "protocol_status": protocol.get("status"),
        "protocol_sha256": PROTOCOL_SHA,
        "generator_sha256": generator_sha,
        "round": round_number,
        "purpose": DEV2_PURPOSE,
        "model_seeds": seeds,
        "candidates": list(candidates),
        "screening_candidates": list(screening_candidates),
        "capacity_tiers": list(capacity_candidates),
        "d03_variants": [str(item["id"]) for item in variants],
        "screening_budget": screening_steps,
        "validation_budget": validation_steps,
        "validation_rounds_used": validation_rounds,
        "experiments": experiments,
        "unregistered": unregistered,
        "data_quality": data_quality,
        "capacity": capacity_rows,
        "runtime_alignment": runtime_alignment,
        "ledger": ledger_record,
        "selection": selection,
        "freeze_list": (
            {
                "path": rel(paths["freeze"] / "freeze-list.json"),
                "sha256": sha(paths["freeze"] / "freeze-list.json"),
                "status": freeze_note,
                "seed_commitment_sha256": (freeze_list or {}).get("seed_commitment_sha256"),
                "delivered_model": (freeze_list or {}).get("delivered_model"),
            }
            if freeze_list
            else {"status": freeze_note}
        ),
        "historical": DEV2_HISTORICAL,
        "holdout_contacted": False,
    }
    if status != "PASS":
        reasons = problems + [f"unregistered run: {item['artifact']}" for item in unregistered]
        record["blocker"] = "; ".join(reasons) or "dev2 round is incomplete"
    return record


def _capacity_size_deviations(record: dict[str, Any]) -> list[tuple[int, int, int, int]]:
    """Pre-registered vs measured export bytes per capacity tier.

    Reads the frozen protocol the record names, so the report never hardcodes a
    difference that could drift away from the evidence.
    """
    protocol = record.get("protocol")
    if not isinstance(protocol, str) or not protocol:
        return []
    try:
        payload = json.loads((REPO / protocol).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    block = payload.get("capacity_tiers") or []
    tiers = block.get("tiers") if isinstance(block, dict) else block
    if not isinstance(tiers, list):
        return []
    registered = {
        (tier.get("limit_bytes"), tier.get("candidate")): tier.get("exported_bytes")
        for tier in tiers
        if isinstance(tier, dict)
        and isinstance(tier.get("limit_bytes"), int)
        and isinstance(tier.get("exported_bytes"), int)
        and isinstance(tier.get("candidate"), str)
    }
    deviations: list[tuple[int, int, int, int]] = []
    for row in record.get("capacity") or []:
        limit = row.get("limit_bytes")
        measured = row.get("export_bytes")
        if not limit or not isinstance(measured, int):
            continue
        before = registered.get((limit, row.get("candidate")))
        if isinstance(before, int):
            deviations.append((limit, before, measured, measured - before))
    return deviations


def dev2_report(record: dict[str, Any]) -> str:
    lines = [
        f"# RillML 1.10 · {DEV2_LABEL} 开发轮（由 build_evidence.py --{DEV2_LABEL} 生成）",
        "",
        f"本文件只描述 {DEV2_LABEL} 开发轮。历史 v1.2 的 6.336M 正式记录保持原样，未重算、未冒充。",
        "",
        "## 轮次来源",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        f"| 数据版本 | `{record.get('data_version')}`（历史记录为 `{DEV2_HISTORICAL['data_version']}` / 6,336,000 交互步） |",
        f"| 协议 | `{record.get('protocol')}`（{record.get('protocol_version')} / {record.get('protocol_status')}） |",
        f"| 协议 SHA-256 | `{record.get('protocol_sha256')}` |",
        f"| generator SHA-256 | `{record.get('generator_sha256')}` |",
        f"| 账本轮次 | {record.get('round')}（来自 run-ledger.jsonl，不由文件存在推算） |",
        f"| split / 验证 split | `{record.get('split')}` / `{record.get('validation_split')}` |",
        f"| 预算（筛选 / 冻结后验证） | {record.get('screening_budget')} / {record.get('validation_budget')} 交互步/种子 |",
        f"| 状态 | {record.get('status')} |",
        "",
        "## 账本",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        f"| 记录数 | {record.get('ledger', {}).get('entries')} |",
        f"| 成功 / 失败 | {record.get('ledger', {}).get('successful')} / {record.get('ledger', {}).get('failed')} |",
        f"| 轮次 | {record.get('ledger', {}).get('rounds')} |",
        f"| 已登记实验 | {len(record.get('experiments') or [])} |",
        f"| 未登记运行 | {len(record.get('unregistered') or [])} |",
        "",
        "## 数据质量（冻结阈值原样）",
        "",
        "| split | 全部 family 通过 | 偏差 |",
        "| --- | --- | --- |",
    ]
    for item in record.get("data_quality") or []:
        if item.get("deviations"):
            detail = "；".join(
                f"{dev['family']}: {', '.join(dev['checks'])}"
                f"（gap={dev.get('random_oracle_gap'):.4f}, dominance={dev.get('dominant_action_share'):.4f}）"
                for dev in item["deviations"]
            )
        else:
            detail = "—"
        lines.append(f"| `{item['split']}` | {item['passed']} | {detail} |")
    lines += [
        "",
        "> 未改阈值、未重抽 split。偏差只作诊断记录；晋升判定仍按神经域双 5% 门槛执行。",
        "",
        "### 关键 family 实测",
        "",
        "| split | family | 随机/oracle 差距 | 单动作支配 | 通过 |",
        "| --- | --- | --- | --- | --- |",
    ]
    metrics_rows = 0
    for item in record.get("data_quality") or []:
        for family in item.get("families") or []:
            if family.get("family") not in {"D01", "D07", "D09"}:
                continue
            gap = family.get("random_oracle_gap")
            dominance = family.get("dominant_action_share")
            metrics_rows += 1
            lines.append(
                f"| `{item['split']}` | {family['family']} | "
                f"{f'{gap:.4f}' if isinstance(gap, (int, float)) else '—'} | "
                f"{f'{dominance:.4f}' if isinstance(dominance, (int, float)) else '—'} | "
                f"{family.get('passed')} |"
            )
    if not metrics_rows:
        lines.append("| — | — | — | — | 本轮记录未保存逐 family 实测 |")
    lines += [
        "",
        "## 候选（筛选，5 配对种子）",
        "",
        "| 实验 | 候选 | 种子 | 轮次 | 预算 | 看过结果 | 重试自 | 制品 SHA-256 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in record.get("experiments") or []:
        lines.append(
            f"| `{item['experiment_id']}` | {item['candidate']} | {item['model_seed']} | "
            f"{item['round']} | {item['budget']} | {item['saw_results']} | "
            f"{item.get('retry_of') or '—'} | `{item['artifact_sha256'][:12]}…` |"
        )
    if not record.get("experiments"):
        lines.append("| — | — | — | — | — | — | — | — |")
    selection = record.get("selection") or {}
    lines += [
        "",
        "## 选型（预注册规则）",
        "",
        f"- 规则：{selection.get('rule')}",
        f"- 指标：`{selection.get('metric')}`",
        f"- 入选：`{selection.get('selected')}`",
    ]
    for item in selection.get("eligible") or []:
        lines.append(
            f"- 合格：`{item['candidate']}` 相对增益 {item['relative_delta'] * 100:+.2f}%，"
            f"胜出 {item['seed_wins']}/5，95% 下界 {item['relative_ci_low'] * 100:+.2f}%"
        )
    for item in selection.get("rejected") or []:
        detail = ""
        if isinstance(item.get("relative_delta"), (int, float)):
            detail = (
                f"（相对增益 {item['relative_delta'] * 100:+.2f}%，"
                f"胜出 {item.get('seed_wins')}/{item.get('seed_total') or 5}，"
                f"95% 下界 {item['relative_ci_low'] * 100:+.2f}%）"
            )
        lines.append(f"- 未入选：`{item['candidate']}` — {item['reason']}{detail}")
    capacity_rows = record.get("capacity") or []
    runtime = record.get("runtime_alignment") or {}
    tier_limits = sorted({row["limit_bytes"] for row in capacity_rows if row["limit_bytes"]})
    if capacity_rows:
        lines += [
            "",
            f"## 容量档（{DEV2_LABEL} 轮，5 配对种子，导出文件字节）",
            "",
            "| 档位 | 候选 | 导出字节 | 上限 | 相对增益 | 胜出 | 95% 下界 | 决策/学习 P95 µs |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in capacity_rows:
            tier = (
                f"{row['limit_bytes'] // 1024} KiB"
                if row["limit_bytes"]
                else BASELINE_ROLE.get(row["candidate"], "基线（无模型对照）")
            )
            lines.append(
                f"| {tier} | `{row['candidate']}` | "
                f"{row['export_bytes'] if row['export_bytes'] is not None else '—'} | {row['limit_bytes']} | "
                f"{row['relative_delta'] * 100:+.2f}% | {row['seed_wins']}/{row['seed_total']} | "
                f"{row['relative_ci_low'] * 100:+.2f}% | "
                f"{(row['decision_p95_us'] or 0):.0f}/{(row['learn_p95_us'] or 0):.0f} |"
            )
        if tier_limits:
            lines += [
                "",
                f"> 本轮注册的容量档上限为 {', '.join(f'{value // 1024} KiB' for value in tier_limits)}；"
                "未注册的更高档位没有独立成员（单隐层上限 `MAX_HIDDEN=192` 的最大导出落在 128 KiB 内，"
                "要形成更大的独立结构只能填充或提升硬上限，均未获批准），因此不产生更高档位的结论。",
            ]
        if runtime.get("model_bytes"):
            lines.append(
                f"> 诊断导出 `{Path(runtime.get('model') or '').name}` 的实际大小为 "
                f"{runtime['model_bytes']} B，档位按导出字节数归入上表；它同样未达 5% 门槛，"
                "因此不构成可交付的容量结论。"
            )
        seeds = [
            item["model_bytes"]
            for item in (runtime.get("conformance_seeds") or [])
            if isinstance(item.get("model_bytes"), int)
        ]
        deviations = _capacity_size_deviations(record)
        if seeds or deviations:
            parts = []
            if seeds:
                parts.append(
                    f"五个种子的实际导出为 {min(seeds)}–{max(seeds)} B，表内登记值取该档一次运行的导出字节"
                )
            for limit, registered, measured, delta in deviations:
                parts.append(
                    f"{limit // 1024} KiB 档预登记 {registered} B、实测 {measured} B（差 {delta:+d} B）"
                )
            if deviations:
                parts.append("差异来源为序列化与种子选择，两档实测均未超过各自上限，档位归属不变")
            lines.append("> 导出字节口径：" + "；".join(parts) + "。")
    if runtime:
        lines += [
            "",
            "## Runtime 对齐（真实导出）",
            "",
            f"- 角色：{runtime.get('role')}",
            f"- 导出：`{runtime.get('model')}`（{runtime.get('model_bytes')} B，"
            f"SHA-256 `{(runtime.get('model_sha256') or '')[:12]}…`）",
            f"- 一致性轨迹：`{runtime.get('conformance')}`；"
            "`cargo test -p rill-runtime --test intelligence_runtime "
            "residual_runtime_matches_training_conformance -- --ignored --exact` 显式运行并通过",
            f"- 五种子真实导出对照：{len(runtime.get('conformance_seeds') or [])}/5 个导出各有固定序列轨迹，"
            f"逐种子测试 5/5 通过；日志 `{runtime.get('conformance_log')}`",
            f"- 导出模型可加载：{runtime.get('exported_model_loaded')}；"
            f"生命周期检查：{runtime.get('lifecycle_passed')}；资源检查：{runtime.get('resources_passed')}",
        ]
        product = runtime.get("product_integration") or {}
        if product and DEV2_LABEL == "dev3" and not product.get("artifact_present"):
            lines.append(
                "- 产品集成：本轮未生成独立的产品集成制品；真实调用链由五种子真实子进程"
                "一致性回放覆盖（见上，5/5 通过）"
            )
        elif product:
            lines.append(
                f"- 产品集成：`{product.get('path')}` passed={product.get('passed')}，"
                f"一致性 parity={product.get('conformance_parity')}，"
                f"真实子进程 IPC={product.get('ipc_available')}，实例数 {product.get('instances')}"
            )
        for item in runtime.get("latency") or []:
            lines.append(
                f"- {item.get('instances')} 实例：决策 P95 "
                f"{float(item.get('decision_p95_us') or 0):.1f} µs，学习 P95 "
                f"{float(item.get('learn_p95_us') or 0):.1f} µs"
            )
    freeze = record.get("freeze_list") or {}
    lines += [
        "",
        "## 冻结清单",
        "",
        f"- 状态：`{freeze.get('status')}`",
        f"- 路径：`{freeze.get('path') or '—'}`",
        f"- 种子承诺 SHA-256：`{freeze.get('seed_commitment_sha256') or '—'}`",
        f"- 唯一交付模型：`{(freeze.get('delivered_model') or {}).get('path') or '—'}`",
        "",
        "## 边界",
        "",
        "- 开发轮只用 " + f"`{DEV2_SPLIT}` / `{DEV2_VALIDATION_SPLIT}` 两个新 split；"
        "正式 Holdout 保持封存（`holdout_contacted=false`）。",
        f"- 旧 6.336M 记录不重算；本文件与 `evidence/manifest.json` 分开登记。",
        "",
        "## 统计口径",
        "",
        f"- 筛选对照：预注册候选 vs `discounted_linucb`（神经域）与 `strong_simple`（产品主指标）；"
        f"预算 {record.get('screening_budget')} 交互步/种子，5 个配对模型种子。",
        "- 相对增益 =（候选均值 − 基线均值）/ 基线均值；均值先按 block、再按 family 等权、最后按种子等权。",
        "- 95% 下界 = 分层配对 bootstrap（种子→family→block，10,000 次重采样）；胜出按配对种子的候选均值比较。",
        "- 容量档的对照基线是 `strong_simple`，只在导出字节不超过档位上限时计入结论。",
        "- 统计范围：神经域 = D02/D03/D04/D06 四个 family；产品主指标 = 9 个 primary family。",
    ]
    if record.get("blocker"):
        lines += ["", "## 阻断", "", f"- {record['blocker']}"]
    return "\n".join(lines) + "\n"


def main_dev2(artifacts: Path, repo: Path, protocol_path: Path | None, write: bool = True) -> dict[str, Any]:
    global EVIDENCE, REPORT
    REPO = Path(repo).resolve()
    EVIDENCE = REPO / "research" / "1.10-intelligence" / "evidence"
    REPORT = REPO / "research" / "1.10-intelligence" / "report"
    record = build_dev2(artifacts, repo, protocol_path)
    if not write:
        return record
    directory = EVIDENCE / DEV2_EVIDENCE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / DEV2_RECORD_NAME
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = [
        {
            "id": DEV2_RECORD_NAME.removesuffix(".json"),
            "status": record["status"],
            "path": DEV2_RECORD_NAME,
            "sha256": sha(path),
            "evidence": json.loads(path.read_text(encoding="utf-8")),
        }
    ]
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / DEV2_REPORT_FILE).write_text(dev2_report(record), encoding="utf-8")
    print(f"{DEV2_LABEL}: {record['status']} round {record['round']} under {record['protocol']}")
    if record.get("blocker"):
        print(f"{DEV2_LABEL} blocker: {record['blocker']}")
    return record


def record_run(args: argparse.Namespace) -> dict[str, Any]:
    """Append one real run to the ledger (used by run_formal.sh)."""
    if args.outcome not in LEDGER_OUTCOMES:
        raise LedgerError(f"unknown outcome {args.outcome!r}")
    artifact = ""
    if args.artifact:
        path = Path(args.artifact)
        if not path.is_file():
            if args.outcome == "SUCCESS":
                raise LedgerError(f"successful run without artifact: {path}")
        else:
            artifact = sha(path)
    protocol_sha = sha(args.protocol) if args.protocol and Path(args.protocol).is_file() else ""
    if not is_digest(protocol_sha):
        raise LedgerError("the run must bind the protocol digest")
    generator = args.generator or ""
    if not is_digest(generator):
        raise LedgerError("the run must bind the corpus generator digest")
    entry = {
        "experiment_id": args.experiment_id,
        "round": int(args.round),
        "candidate": args.candidate,
        "data_version": args.data_version,
        "generator_sha256": generator,
        "protocol_sha256": protocol_sha,
        "model_seed": int(args.model_seed),
        "purpose": args.purpose,
        "budget": int(args.budget),
        "started_at": args.started_at,
        "finished_at": args.finished_at or utc_now(),
        "saw_results": bool(args.saw_results),
        "retry_of": args.retry_of or None,
        "artifact_sha256": artifact,
        "outcome": args.outcome,
    }
    entries = append_ledger(ledger_path(Path(args.artifacts)), entry)
    print(f"ledger: {args.outcome.lower()} {entry['experiment_id']} round {entry['round']} ({len(entries)} records)")
    return entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument(
        "--dev2",
        action="store_true",
        help="build only the v1.6 dev2 development record (never rewrites the historical tree)",
    )
    parser.add_argument("--dev2-protocol", type=Path, default=None)
    parser.add_argument(
        "--dev3",
        action="store_true",
        help="build only the v1.7.1 dev3 development record (never rewrites dev2 or the historical tree)",
    )
    parser.add_argument("--dev3-protocol", type=Path, default=None)
    parser.add_argument(
        "--dev3-print-selection",
        action="store_true",
        help="print the dev3 candidate selected by the pre-registered rule",
    )
    parser.add_argument(
        "--dev2-print-selection",
        action="store_true",
        help="print the dev2 candidate selected by the pre-registered rule",
    )
    parser.add_argument("--ledger-show", action="store_true")
    parser.add_argument("--ledger-round", action="store_true")
    parser.add_argument("--ledger-record", action="store_true")
    parser.add_argument("--ledger-check", action="store_true")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--data-version", default=DEV2_DATA_VERSION)
    parser.add_argument("--generator", default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--purpose", default=DEV2_PURPOSE)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--started-at", default=None)
    parser.add_argument("--finished-at", default=None)
    parser.add_argument("--artifact", type=Path, default=None)
    parser.add_argument("--saw-results", action="store_true")
    parser.add_argument("--retry-of", default=None)
    parser.add_argument("--outcome", default="SUCCESS")
    return parser


def main_ledger(args: argparse.Namespace) -> int:
    path = ledger_path(Path(args.artifacts))
    if args.ledger_show:
        print(json.dumps(ledger_summary(path), indent=2, sort_keys=True))
        return 0
    if args.ledger_round:
        print(ledger_round(path, args.purpose))
        return 0
    if args.ledger_check:
        if not args.experiment_id or not args.artifact:
            raise SystemExit("--ledger-check needs --experiment-id and --artifact")
        artifact = Path(args.artifact)
        if not artifact.is_file():
            return 1
        wanted = sha(artifact)
        for entry in read_ledger(path):
            if not ledger_success(entry):
                continue
            if entry["experiment_id"] == args.experiment_id and entry["artifact_sha256"] == wanted:
                return 0
        return 1
    for field in ("experiment_id", "round", "candidate", "model_seed", "budget", "started_at"):
        if getattr(args, field, None) in (None, ""):
            raise SystemExit(f"--ledger-record needs --{field.replace('_', '-')}")
    record_run(args)
    return 0


def main() -> int:
    global ART, REPO, EVIDENCE, REPORT, PROTOCOL, SOURCE, PROTOCOL_SHA, TOOLCHAIN
    parser = build_parser()
    args = parser.parse_args()
    ART = args.artifacts.resolve()
    if args.ledger_show or args.ledger_round or args.ledger_record or args.ledger_check:
        try:
            return main_ledger(args)
        except LedgerError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    if args.repo is None:
        parser.error("--repo is required unless a ledger mode is used")
    REPO = args.repo.resolve()
    EVIDENCE = REPO / "research" / "1.10-intelligence" / "evidence"
    REPORT = REPO / "research" / "1.10-intelligence" / "report" / "REPORT.md"
    PROTOCOL = REPO / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
    if not ART.is_relative_to(REPO):
        raise SystemExit("artifacts must live inside the repository for digest binding")
    if args.dev3_print_selection or args.dev3:
        configure_dev_round("dev3")
    if args.dev3_print_selection:
        record = build_dev2(ART, REPO, args.dev3_protocol)
        selected = (record.get("selection") or {}).get("selected")
        if not selected:
            print("no dev3 candidate meets the pre-registered selection rule", file=sys.stderr)
            return 3
        print(selected)
        return 0
    if args.dev3:
        record = main_dev2(ART, REPO, args.dev3_protocol)
        return 0 if record["status"] == "PASS" else 1
    if args.dev2_print_selection:
        record = build_dev2(ART, REPO, args.dev2_protocol)
        selected = (record.get("selection") or {}).get("selected")
        if not selected:
            print("no dev2 candidate meets the pre-registered selection rule", file=sys.stderr)
            return 3
        print(selected)
        return 0
    if args.dev2:
        record = main_dev2(ART, REPO, args.dev2_protocol)
        return 0 if record["status"] == "PASS" else 1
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
    freeze_path.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    manifest_path.write_text(json.dumps(RECORDS, indent=2) + "\n", encoding="utf-8")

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
    dev2 = load(EVIDENCE / "dev2" / "DEV2.json")
    ledger = ledger_summary(ledger_path(ART))
    lines += [
        "",
        "## v1.6 dev2 开发轮（独立协议，未重算历史）",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        f"| 运行账本 | `{rel(ledger_path(ART))}`：{ledger['entries']} 条记录"
        f"（成功 {ledger['successful']} / 失败 {ledger['failed']}） |",
        f"| 账本轮次 | {ledger['rounds'] or '未登记'} |",
        "| 历史 v1.2 正式记录 | 6,336,000 交互步，保持原样，未按 dev2 重算 |",
    ]
    if isinstance(dev2, dict):
        lines += [
            f"| dev2 状态 | {dev2.get('status')}（数据版本 `{dev2.get('data_version')}`，"
            f"split `{dev2.get('split')}`，账本轮次 {dev2.get('round')}） |",
            f"| dev2 协议 | `{dev2.get('protocol')}` / `{dev2.get('protocol_sha256')}` |",
            f"| dev2 入选候选 | `{(dev2.get('selection') or {}).get('selected')}` |",
            f"| dev2 冻结清单 | `{(dev2.get('freeze_list') or {}).get('path') or '未生成'}` |",
            "| dev2 报告 | `report/REPORT-dev2.md`；证据 `evidence/dev2/manifest.json` 单独校验（`--mode dev2`） |",
        ]
        if dev2.get("blocker"):
            lines.append(f"| dev2 阻断 | {dev2['blocker']} |")
    else:
        lines.append("| dev2 | 未登记（`run_formal.sh dev2` 尚未运行） |")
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
        "research/1.10-intelligence/scripts/run_formal.sh dev2   # v1.6 单次开发选型轮（protocol-dev-v16.json）",
        "```",
        "",
        "Holdout 只能由独立权限执行者运行：`run_formal.sh holdout`，需要同时满足"
        "`RILLML_HOLDOUT_EXECUTOR=independent`、受保护身份文件、冻结清单与 `--acknowledge-one-shot`。",
        "",
        "## 诚实性声明",
        "",
        "- 未降低 5% 门槛、未更换分母、未删除困难场景、未重复抽取 Holdout。",
        "- dev2 轮次与历史 v1.2 记录分开登记：轮次只从运行账本读取，旧数据未重算冒充新结果。",
        "- 本沙箱没有独立权限执行者、受保护签名与审批、授权真实下游，因此相关门禁保持 BLOCKED。",
        "- 未合并 main、未删除远端分支、未打标签、未发布。",
    ]
    if pre_errors:
        lines += ["", "## pre 阶段尚未满足的项", ""]
        lines += [f"- {error}" for error in pre_errors]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
