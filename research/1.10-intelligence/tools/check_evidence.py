#!/usr/bin/env python3
"""Semantic evidence checker for RillML 1.10 Intelligence (v1.3).

Three stages, each with its own required set. A later stage never demands gates
from an earlier-but-unfinished stage:

* ``research``  — the complete research record is valid even when experiments
  failed or independent evaluation is blocked. Non-PASS records must name a
  blocker/reason.
* ``pre``       — every necessary research gate, the independent evaluation, the
  real downstream confirmation, the product preflight and the preparation gate
  must be PASS.
* ``post``      — additionally requires the actual publication, the public
  re-download verification and the archival closure.
* ``dev2``      — the v1.6 development record is valid on its own terms: every
  run is registered in the append-only run ledger under the dev2 data version
  and the development protocol, no run claims the historical 6.336M budget and
  the sealed Holdout was never contacted.

The checker is fail-closed. Besides structure it validates semantics:

* exactly one record per registered gate, unique non-empty evidence files that
  live inside the repository, matching SHA-256;
* no NaN/Inf, no pseudo-booleans (the string ``"true"`` is not ``True``);
* data gates carry registered split sizes and quality verdicts;
* training gates carry five paired model seeds, the registered budget and the
  bound run artifacts, from which the key numbers are *recomputed*;
* provenance binds source, protocol, data shard, command, toolchain, exit code,
  log and artifact digests; stale protocol digests are rejected;
* Validation records at most two rounds;
* Holdout records exactly one access by an independent executor;
* release gates bind source/workflow SHAs, approvals and asset digests.

It cannot prove that a signature or approval is genuine; the protected release
flow must verify that separately. Passing here is necessary, not sufficient.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REQUIRED_RESEARCH = {
    *(f"D{i}" for i in range(7)),
    *(f"D{i:02}" for i in range(1, 12)),
    *(f"C{i}" for i in range(1, 10)),
    *(f"S{i}" for i in range(5)),
    "L1",
    "L2",
    "L3",
}
REQUIRED_PRE = REQUIRED_RESEARCH | {
    "S5",
    "INDEPENDENT",
    "REAL_CONFIRM",
    "PRODUCT_PREFLIGHT",
}
REQUIRED_POST = {"S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"}
DEV2_GATE = "DEV2"
DEV2_SCHEMA = "rillml-intelligence-dev2-v1"
DEV2_DATA_VERSION = "dev2"
DEV2_SPLIT = "dev2"
DEV2_VALIDATION_SPLIT = "dev2-validation"
DEV2_PROTOCOL_NAME = "protocol-dev-v16.json"
DEV2_LABEL = "dev2"
FULL_BUDGET_ALLOWED = False


def configure_dev_round(round_name: str) -> None:
    """Validate the v1.7.1 dev3 record with the same checks and new names."""
    global DEV2_SCHEMA, DEV2_DATA_VERSION, DEV2_SPLIT, DEV2_VALIDATION_SPLIT
    global DEV2_PROTOCOL_NAME, DEV2_LABEL, FULL_BUDGET_ALLOWED, DEV2_GATE
    if round_name != "dev3":
        raise SystemExit(f"unknown development round: {round_name}")
    DEV2_SCHEMA = "rillml-intelligence-dev3-v1"
    DEV2_DATA_VERSION = "dev3"
    DEV2_SPLIT = "dev3"
    DEV2_VALIDATION_SPLIT = "dev3-validation"
    DEV2_PROTOCOL_NAME = "protocol-dev-v17.json"
    DEV2_LABEL = "dev3"
    DEV2_GATE = "DEV3"
    # The dev3 round pre-registers one full-budget (6.336M) confirmation of the
    # frozen candidate, so that budget is legitimate instead of a historical
    # claim. dev2 keeps the stricter default.
    FULL_BUDGET_ALLOWED = True
DEV2_PROTOCOL_NAME = "protocol-dev-v16.json"
DEV2_SEEDS = [1101, 2202, 3303, 4404, 5505]
KNOWN_GATES = REQUIRED_PRE | REQUIRED_POST | {"DEV2", "DEV3"}
MODES = ("research", "pre", "post", "dev2", "dev3", "base")
ALLOWED_STATUS = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
MIN_TRAIN_INTERACTIONS = 6_336_000
MIN_NEURAL_INTERACTIONS = 1_584_000
MIN_GAIN = 0.05
MIN_SEED_WINS = 4
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0x51EE_D001
TOLERANCE = 1e-6


class EvidenceError(Exception):
    pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_mode(mode: Any) -> str:
    """Accept the historical boolean flag as well as the new stage name."""
    if mode is True:
        return "post"
    if mode is False:
        return "pre"
    if mode in MODES:
        return mode
    raise EvidenceError(f"unknown stage {mode!r}; expected one of {', '.join(MODES)}")


def required_for(mode: str) -> set[str]:
    if mode == "base":
        return {"base"}
    if mode == "research":
        return set(REQUIRED_RESEARCH)
    if mode == "dev2":
        return {DEV2_GATE}
    if mode == "pre":
        return set(REQUIRED_PRE)
    return set(REQUIRED_PRE) | set(REQUIRED_POST)


def resolve_inside(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"{label}: path missing")
    candidate = Path(value)
    if candidate.is_absolute():
        # Absolute paths are only accepted when they live inside the root; this
        # keeps evidence portable and blocks path escape.
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise EvidenceError(f"{label}: outside repository root")
    if not resolved.is_file():
        raise EvidenceError(f"{label}: file missing: {value}")
    return resolved


def assert_finite(value: Any, path: str = "evidence") -> None:
    """Reject NaN/Inf anywhere in the evidence payload."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceError(f"{path}: non-finite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            assert_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_finite(item, f"{path}[{index}]")


def load_record(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    required = {"id", "status", "path", "sha256", "evidence"}
    missing = required - record.keys()
    if missing:
        raise EvidenceError(f"missing fields: {','.join(sorted(missing))}")
    path = resolve_inside(root, record["path"], "evidence")
    if not path.read_bytes().strip():
        raise EvidenceError("empty evidence file")
    if digest(path) != record["sha256"]:
        raise EvidenceError("evidence digest mismatch")
    evidence = record["evidence"]
    if not isinstance(evidence, dict) or not evidence:
        raise EvidenceError("evidence must be a non-empty object")
    assert_finite(evidence)
    return evidence


def assert_true(evidence: dict[str, Any], key: str, gate: str) -> None:
    value = evidence.get(key)
    if value is not True:
        raise EvidenceError(f"{gate}: expected {key}=true (pseudo-booleans rejected)")


def assert_false(evidence: dict[str, Any], key: str, gate: str) -> None:
    if evidence.get(key) is not False:
        raise EvidenceError(f"{gate}: expected {key}=false")


def assert_number(evidence: dict[str, Any], key: str, gate: str, minimum: float = 0.0) -> float:
    value = evidence.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise EvidenceError(f"{gate}: {key} must be numeric")
    if not math.isfinite(float(value)):
        raise EvidenceError(f"{gate}: {key} must be finite")
    if float(value) < minimum:
        raise EvidenceError(f"{gate}: {key} below required minimum")
    return float(value)


def assert_hex(value: Any, gate: str, key: str, lengths: tuple[int, ...] = (64,)) -> str:
    if not isinstance(value, str) or len(value) not in lengths:
        raise EvidenceError(f"{gate}: {key} must be a {lengths} hex digest")
    try:
        int(value, 16)
    except ValueError as error:
        raise EvidenceError(f"{gate}: {key} is not hexadecimal") from error
    return value


def check_provenance(evidence: dict[str, Any], gate: str, repo_root: Path, protocol_sha: str | None) -> None:
    provenance = evidence.get("provenance")
    if not isinstance(provenance, dict) or not provenance:
        raise EvidenceError(f"{gate}: provenance binding missing")
    assert_hex(provenance.get("source_sha"), gate, "source_sha", (40, 64))
    protocol = assert_hex(provenance.get("protocol_sha256"), gate, "protocol_sha256")
    if protocol_sha and protocol != protocol_sha:
        raise EvidenceError(f"{gate}: stale evidence (protocol digest changed)")
    if provenance.get("exit_code") != 0:
        raise EvidenceError(f"{gate}: command did not exit 0")
    for key in ("command", "toolchain"):
        if not provenance.get(key):
            raise EvidenceError(f"{gate}: {key} missing")
    assert_hex(provenance.get("log_sha256"), gate, "log_sha256")
    shard = resolve_inside(repo_root, provenance.get("dataset_manifest"), f"{gate}.dataset_manifest")
    if digest(shard) != assert_hex(provenance.get("dataset_manifest_sha256"), gate, "dataset_manifest_sha256"):
        raise EvidenceError(f"{gate}: dataset shard digest mismatch")
    assert_hex(provenance.get("artifact_sha256"), gate, "artifact_sha256")


def load_run(repo_root: Path, entry: Any, gate: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise EvidenceError(f"{gate}: run entry must be an object")
    path = resolve_inside(repo_root, entry.get("path"), f"{gate}.run")
    if digest(path) != assert_hex(entry.get("sha256"), gate, "run.sha256"):
        raise EvidenceError(f"{gate}: run digest mismatch")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvidenceError(f"{gate}: run artifact is not JSON") from error
    if report.get("schema") != "rillml-intelligence-run-v1":
        raise EvidenceError(f"{gate}: run artifact schema mismatch")
    assert_finite(report, f"{gate}.run")
    return report


def family_blocks(report: dict[str, Any], families: set[str]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for family in report.get("families", []):
        name = family.get("family")
        blocks = family.get("blocks")
        if name not in families or not isinstance(blocks, list) or not blocks:
            continue
        values = []
        for block in blocks:
            if not isinstance(block, (int, float)) or isinstance(block, bool):
                raise EvidenceError("block value must be numeric")
            if not math.isfinite(float(block)):
                raise EvidenceError("block value must be finite")
            values.append(float(block))
        result[name] = values
    return result


def run_score(blocks: dict[str, list[float]]) -> float:
    """Aggregate per block, then weight every family equally."""
    if not blocks:
        return 0.0
    return sum(sum(values) / len(values) for values in blocks.values()) / len(blocks)


def hierarchical_bootstrap(
    deltas: dict[int, dict[str, list[float]]],
    resamples: int,
    seed: int,
) -> tuple[list[float], list[float]]:
    """Paired bootstrap over seeds, then families, then environment blocks."""
    seeds = sorted(deltas)
    if not seeds:
        return [0.0], [0.0]
    state = seed & 0xFFFF_FFFF_FFFF_FFFF

    def below(bound: int) -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFF_FFFF_FFFF_FFFF
        return ((state >> 33) % bound) if bound else 0

    means = []
    for _ in range(resamples):
        total = 0.0
        count = 0
        for _ in range(len(seeds)):
            family_map = deltas[seeds[below(len(seeds))]]
            families = sorted(family_map)
            for _ in range(len(families)):
                blocks = family_map[families[below(len(families))]]
                subtotal = 0.0
                for _ in range(len(blocks)):
                    subtotal += blocks[below(len(blocks))]
                total += subtotal / len(blocks)
                count += 1
        means.append(total / count if count else 0.0)
    means.sort()
    return means, means


def percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = round((len(sorted_values) - 1) * fraction)
    return sorted_values[min(max(index, 0), len(sorted_values) - 1)]


def recompute(evidence: dict[str, Any], gate: str, repo_root: Path, families: set[str]) -> dict[str, Any]:
    """Recompute gain/seed wins/interval from the bound run artifacts."""
    runs = evidence.get("runs")
    if not isinstance(runs, list) or not runs:
        raise EvidenceError(f"{gate}: bound run artifacts missing")
    baseline_id = evidence.get("baseline")
    if not isinstance(baseline_id, str) or not baseline_id:
        raise EvidenceError(f"{gate}: baseline candidate missing")
    reports: dict[tuple[str, int, str, str, float], dict[str, Any]] = {}
    for entry in runs:
        report = load_run(repo_root, entry, gate)
        key = (
            str(report.get("candidate")),
            int(report.get("model_seed", -1)),
            str(report.get("stage")),
            str(report.get("split")),
            float(report.get("budget_fraction", 1.0)),
        )
        if key in reports:
            raise EvidenceError(f"{gate}: duplicate candidate/seed/budget/split run")
        reports[key] = report
    seeds = sorted({key[1] for key in reports})
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise EvidenceError(f"{gate}: exactly five paired model seeds required")
    candidate_ids = sorted({key[0] for key in reports})
    candidate_id = evidence.get("candidate")
    if candidate_id not in candidate_ids:
        raise EvidenceError(f"{gate}: candidate runs missing")
    if baseline_id not in candidate_ids:
        raise EvidenceError(f"{gate}: baseline runs missing")
    paired: dict[tuple[str, int], dict[str, Any]] = {}
    for key, report in reports.items():
        slot = (key[0], key[1])
        if slot in paired:
            raise EvidenceError(f"{gate}: ambiguous candidate/seed across scopes")
        paired[slot] = report

    deltas: dict[int, dict[str, list[float]]] = {}
    baseline_sum: list[float] = []
    candidate_sum: list[float] = []
    wins = 0
    for seed in seeds:
        cand = (candidate_id, seed)
        base = (baseline_id, seed)
        if cand not in paired or base not in paired:
            raise EvidenceError(f"{gate}: unpaired seed {seed}")
        cand_blocks = family_blocks(paired[cand], families)
        base_blocks = family_blocks(paired[base], families)
        if set(cand_blocks) != set(base_blocks) or not cand_blocks:
            raise EvidenceError(f"{gate}: family coverage differs for seed {seed}")
        per_family: dict[str, list[float]] = {}
        for family in sorted(cand_blocks):
            if len(cand_blocks[family]) != len(base_blocks[family]):
                raise EvidenceError(f"{gate}: block count differs for {family}")
            per_family[family] = [
                left - right
                for left, right in zip(cand_blocks[family], base_blocks[family])
            ]
            for value in per_family[family]:
                if not math.isfinite(value):
                    raise EvidenceError(f"{gate}: non-finite delta")
        deltas[seed] = per_family
        candidate_score = run_score(cand_blocks)
        baseline_score = run_score(base_blocks)
        candidate_sum.append(candidate_score)
        baseline_sum.append(baseline_score)
        if candidate_score > baseline_score:
            wins += 1
    if len(candidate_sum) != 5:
        raise EvidenceError(f"{gate}: five paired seeds required")
    candidate_mean = sum(candidate_sum) / len(candidate_sum)
    baseline_mean = sum(baseline_sum) / len(baseline_sum)
    if abs(baseline_mean) < 1e-12:
        raise EvidenceError(f"{gate}: baseline mean near zero; absolute threshold required")
    mean_delta = candidate_mean - baseline_mean
    relative = mean_delta / baseline_mean
    means, _ = hierarchical_bootstrap(deltas, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
    ci_low = percentile(means, 0.025) / baseline_mean
    ci_high = percentile(means, 0.975) / baseline_mean
    worst = min(
        sum(sum(values) / len(values) for values in per_family.values()) / len(per_family)
        for per_family in deltas.values()
    )
    return {
        "candidate_mean": candidate_mean,
        "baseline_mean": baseline_mean,
        "mean_delta": mean_delta,
        "relative_gain": relative,
        "seed_wins": wins,
        "seed_total": len(seeds),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "worst_seed_delta": worst,
        "resamples": BOOTSTRAP_RESAMPLES,
        "resample_seed": BOOTSTRAP_SEED,
        "steps": max(int(report.get("steps", 0)) for report in reports.values()),
        "model_seeds": seeds,
        "candidates": candidate_ids,
    }


def assert_close(gate: str, key: str, reported: Any, computed: float) -> None:
    if not isinstance(reported, (int, float)) or isinstance(reported, bool):
        raise EvidenceError(f"{gate}: {key} must be numeric")
    if not math.isfinite(float(reported)) or abs(float(reported) - computed) > TOLERANCE:
        raise EvidenceError(f"{gate}: {key} does not match recomputed value")


def check_data(evidence: dict[str, Any], gate: str, minimum_trajectories: int) -> None:
    trajectories = assert_number(evidence, "trajectories", gate, 1)
    assert_number(evidence, "steps", gate, 1)
    if trajectories < minimum_trajectories:
        raise EvidenceError(f"{gate}: fewer trajectories than the registered sample")
    checks = evidence.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise EvidenceError(f"{gate}: per-family quality checks missing")
    if not all(value is True for value in checks.values()):
        raise EvidenceError(f"{gate}: a quality check did not pass")
    assert_false(evidence, "oracle_visible_to_training", gate)


def check_correction(evidence: dict[str, Any], gate: str) -> None:
    assert_true(evidence, "passed", gate)
    measurements = evidence.get("measurements")
    if not isinstance(measurements, dict) or len(measurements) < 2:
        raise EvidenceError(f"{gate}: measured values missing")
    for value in measurements.values():
        if isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise EvidenceError(f"{gate}: measurement must be finite numeric or boolean")


def check_training(
    evidence: dict[str, Any],
    gate: str,
    minimum_steps: int,
    repo_root: Path,
    families: set[str],
    protocol_sha: str | None,
) -> dict[str, Any]:
    check_provenance(evidence, gate, repo_root, protocol_sha)
    computed = recompute(evidence, gate, repo_root, families)
    if computed["steps"] < minimum_steps:
        raise EvidenceError(f"{gate}: below the registered interaction budget")
    reported_seeds = evidence.get("model_seeds")
    if reported_seeds != computed["model_seeds"]:
        raise EvidenceError(f"{gate}: model seeds do not match the bound runs")
    if evidence.get("candidates") != computed["candidates"]:
        raise EvidenceError(f"{gate}: candidate list does not match the bound runs")
    if evidence.get("validation_rounds_used", 0) > 2:
        raise EvidenceError(f"{gate}: more than two Validation rounds")
    assert_number(evidence, "steps", gate, minimum_steps)
    if int(evidence["steps"]) != computed["steps"]:
        raise EvidenceError(f"{gate}: steps do not match the bound runs")
    return computed


def check_l2(
    evidence: dict[str, Any],
    repo_root: Path,
    families: set[str],
    protocol_sha: str | None,
    require_gate: bool,
) -> None:
    computed = check_training(
        evidence, "L2", MIN_NEURAL_INTERACTIONS, repo_root, families, protocol_sha
    )
    for key in ("relative_gain", "ci_low", "ci_high"):
        assert_close("L2", key, evidence.get(key), computed[key])
    if evidence.get("seed_wins") != computed["seed_wins"]:
        raise EvidenceError("L2: seed wins do not match the bound runs")
    assert_hex(evidence.get("model_sha256"), "L2", "model_sha256")
    model_path = resolve_inside(repo_root, evidence.get("model_artifact"), "L2.model_artifact")
    if digest(model_path) != evidence["model_sha256"]:
        raise EvidenceError("L2: model digest does not match the bound model")
    assert_true(evidence, "product_api_available", "L2")
    if require_gate:
        if computed["relative_gain"] < MIN_GAIN:
            raise EvidenceError("L2: relative gain below the 5% gate")
        if computed["seed_wins"] < MIN_SEED_WINS:
            raise EvidenceError("L2: fewer than four of five paired seeds won")
        if computed["ci_low"] <= 0.0:
            raise EvidenceError("L2: paired interval lower bound is not positive")


def check_l3(evidence: dict[str, Any], repo_root: Path, families: set[str], protocol_sha: str | None) -> None:
    assert_true(evidence, "executed", "L3")
    if evidence.get("promoted") not in (True, False):
        raise EvidenceError("L3: promotion decision missing")
    experiments = evidence.get("experiments")
    required = {
        "t0",
        "t1",
        "t2",
        "t3",
        "multi_objective",
        "self_supervised",
        "capacity",
        "continual_learning",
    }
    if not isinstance(experiments, dict) or not required <= experiments.keys():
        raise EvidenceError("L3: T0-T3/multi-objective/self-supervised/capacity/continual experiments missing")
    for name in sorted(required):
        item = experiments[name]
        if not isinstance(item, dict):
            raise EvidenceError(f"L3: experiment {name} must be an object")
        if not item.get("runs") or not item.get("result"):
            raise EvidenceError(f"L3: experiment {name} has no recorded result")
        if not isinstance(item.get("runs"), int) or item["runs"] < 1:
            raise EvidenceError(f"L3: experiment {name} run count invalid")
    # L3 binds its own evidence the same way as L1/L2 (negative results allowed).
    if evidence.get("runs"):
        check_training(
            evidence, "L3", MIN_NEURAL_INTERACTIONS, repo_root, families, protocol_sha
        )


def check_holdout(evidence: dict[str, Any], gate: str) -> None:
    access = assert_number(evidence, "access_count", gate, 0)
    if access > 1:
        raise EvidenceError("holdout accessed more than once")
    if evidence.get("executor_independent") is not True:
        raise EvidenceError("holdout executor is not independent")
    assert_hex(evidence.get("seed_commitment_sha256"), gate, "seed_commitment_sha256")
    assert_hex(evidence.get("candidate_freeze_sha256"), gate, "candidate_freeze_sha256")


def check_release(evidence: dict[str, Any], gate: str) -> None:
    for key in ("source_sha", "workflow_sha", "version"):
        if not evidence.get(key):
            raise EvidenceError(f"{gate}: {key} missing")
    if gate in {"PREPARE", "PUBLISH"}:
        approvals = evidence.get("approvals")
        if not isinstance(approvals, list) or len(approvals) < 2:
            raise EvidenceError(f"{gate}: two protected approvals required")
        if any(not item.get("approval_id") for item in approvals):
            raise EvidenceError(f"{gate}: approval id missing")
    if gate == "PUBLIC":
        assets = evidence.get("assets")
        if not isinstance(assets, list) or not assets:
            raise EvidenceError("PUBLIC: asset list missing")
        for asset in assets:
            assert_hex(asset.get("sha256"), "PUBLIC", "asset.sha256")
            if asset.get("redownload_verified") is not True:
                raise EvidenceError("PUBLIC: asset redownload not verified")


def check_dev2(evidence: dict[str, Any], gate: str, protocol_sha: str | None) -> None:
    """Validate the v1.6 development record against the run ledger it cites."""
    if evidence.get("schema") != DEV2_SCHEMA:
        raise EvidenceError(f"{gate}: development record schema mismatch")
    if evidence.get("data_version") != DEV2_DATA_VERSION:
        raise EvidenceError(f"{gate}: development runs must be registered under the dev2 data version")
    if evidence.get("split") != DEV2_SPLIT:
        raise EvidenceError(f"{gate}: development record must use the dev2 split")
    if evidence.get("validation_split") != DEV2_VALIDATION_SPLIT:
        raise EvidenceError(f"{gate}: development record must name the dev2-validation split")
    if DEV2_PROTOCOL_NAME not in str(evidence.get("protocol") or ""):
        raise EvidenceError(f"{gate}: development record must bind {DEV2_PROTOCOL_NAME}")
    if evidence.get("protocol_status") != "FROZEN_DEV":
        raise EvidenceError(f"{gate}: development protocol is not FROZEN_DEV")
    digest = assert_hex(evidence.get("protocol_sha256"), gate, "protocol_sha256")
    if protocol_sha and digest != protocol_sha:
        raise EvidenceError(f"{gate}: stale evidence (protocol digest changed)")
    round_number = evidence.get("round")
    if not isinstance(round_number, int) or isinstance(round_number, bool) or round_number < 1:
        raise EvidenceError(f"{gate}: ledger round must be a positive integer")
    if evidence.get("model_seeds") != DEV2_SEEDS:
        raise EvidenceError(f"{gate}: five paired model seeds required")
    if evidence.get("holdout_contacted") is not False:
        raise EvidenceError(f"{gate}: the development round must not contact the sealed Holdout")
    historical = evidence.get("historical")
    if not isinstance(historical, dict):
        raise EvidenceError(f"{gate}: historical record separation missing")
    if historical.get("recomputed") is not False:
        raise EvidenceError(f"{gate}: historical 6.336M records must not be recomputed as dev2")
    if historical.get("train_interactions") != MIN_TRAIN_INTERACTIONS:
        raise EvidenceError(f"{gate}: historical budget must stay the registered 6.336M interactions")
    if evidence.get("unregistered"):
        raise EvidenceError(f"{gate}: runs are missing from the append-only run ledger")
    ledger = evidence.get("ledger")
    if not isinstance(ledger, dict) or not isinstance(ledger.get("entries"), int):
        raise EvidenceError(f"{gate}: ledger summary missing")
    if ledger.get("entries", 0) < len(evidence.get("experiments") or []):
        raise EvidenceError(f"{gate}: ledger holds fewer records than the experiments it is said to register")

    candidates = evidence.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise EvidenceError(f"{gate}: registered candidate list missing")
    experiments = evidence.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise EvidenceError(f"{gate}: no registered development run")
    seen_ids: set[str] = set()
    slots: set[tuple[str, str, int]] = set()
    coverage: dict[str, set[int]] = {name: set() for name in candidates}
    by_group: dict[str, dict[str, set[int]]] = {}
    for item in experiments:
        if not isinstance(item, dict):
            raise EvidenceError(f"{gate}: run entry must be an object")
        required = (
            "group",
            "experiment_id",
            "round",
            "candidate",
            "model_seed",
            "data_version",
            "purpose",
            "split",
            "budget",
            "artifact",
            "artifact_sha256",
        )
        missing = [key for key in required if key not in item]
        if missing:
            raise EvidenceError(f"{gate}: run entry missing {','.join(missing)}")
        if item["data_version"] != DEV2_DATA_VERSION:
            raise EvidenceError(f"{gate}: run {item['experiment_id']} is not registered under dev2")
        if item["round"] != round_number:
            raise EvidenceError(f"{gate}: runs must not span ledger rounds")
        if item["split"] not in {DEV2_SPLIT, DEV2_VALIDATION_SPLIT}:
            raise EvidenceError(f"{gate}: run {item['experiment_id']} uses an unregistered split")
        if not isinstance(item["budget"], int) or isinstance(item["budget"], bool):
            raise EvidenceError(f"{gate}: run budget must be an integer")
        if item["budget"] >= MIN_TRAIN_INTERACTIONS and not FULL_BUDGET_ALLOWED:
            raise EvidenceError(f"{gate}: run claims the historical 6.336M budget")
        assert_hex(item["artifact_sha256"], gate, "artifact_sha256")
        if item["experiment_id"] in seen_ids:
            raise EvidenceError(f"{gate}: duplicate experiment id in the run ledger evidence")
        seen_ids.add(item["experiment_id"])
        slot = (str(item["group"]), str(item["candidate"]), int(item["model_seed"]))
        if slot in slots:
            raise EvidenceError(f"{gate}: duplicate successful run for {slot[1]}/seed {slot[2]}")
        slots.add(slot)
        if item["candidate"] not in coverage:
            raise EvidenceError(f"{gate}: run candidate {item['candidate']} is not pre-registered")
        if item["group"] != "validation":
            coverage[item["candidate"]].add(int(item["model_seed"]))
        by_group.setdefault(str(item["group"]), {}).setdefault(
            str(item["candidate"]), set()
        ).add(int(item["model_seed"]))

    for name in candidates:
        if coverage[name] != set(DEV2_SEEDS):
            raise EvidenceError(f"{gate}: {name} does not have five paired dev2 runs in the ledger")
    for variant in evidence.get("d03_variants") or []:
        if variant not in coverage:
            raise EvidenceError(f"{gate}: D03 mechanism variant {variant} is not registered")
    selection = evidence.get("selection")
    if not isinstance(selection, dict) or not selection.get("selected"):
        raise EvidenceError(f"{gate}: no candidate was selected by the pre-registered rule")
    if selection["selected"] not in candidates:
        raise EvidenceError(f"{gate}: selected candidate is not pre-registered")
    if not isinstance(selection.get("rule"), str) or not selection["rule"].strip():
        raise EvidenceError(f"{gate}: selection rule missing")
    validation = by_group.get("validation") or {}
    if evidence.get("validation_rounds_used") != 1:
        raise EvidenceError(f"{gate}: exactly one post-freeze development validation round is allowed")
    if set(validation.get(selection["selected"], set())) != set(DEV2_SEEDS):
        raise EvidenceError(f"{gate}: the frozen candidate has no five-seed dev2-validation round")
    if not {"strong_simple", "discounted_linucb"} & set(validation):
        raise EvidenceError(f"{gate}: dev2-validation has no same-budget L1 baseline")
    freeze = evidence.get("freeze_list")
    if not isinstance(freeze, dict):
        raise EvidenceError(f"{gate}: model freeze list missing")
    assert_hex(freeze.get("sha256"), gate, "freeze_list.sha256")
    assert_hex(freeze.get("seed_commitment_sha256"), gate, "seed_commitment_sha256")
    delivered = freeze.get("delivered_model")
    if not isinstance(delivered, dict) or not delivered.get("path"):
        raise EvidenceError(f"{gate}: the unique delivered model is not bound")
    assert_hex(delivered.get("sha256"), gate, "delivered_model.sha256")


def check_semantics(
    root: Path,
    gate: str,
    status: str,
    evidence: dict[str, Any],
    mode: str,
    repo_root: Path,
    families: set[str],
    protocol_sha: str | None,
) -> None:
    if status != "PASS":
        if mode in {"research", "dev2"}:
            reason = evidence.get("blocker") or evidence.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise EvidenceError(f"{gate}: {status} record must name a blocker/reason")
            return
        # Release gates are not required before the release exists: in the pre
        # stage they may be absent or explicitly deferred, but a deferral still
        # has to name a reason. A FAIL is never a deferral, and the post stage
        # requires every release gate to PASS.
        if mode == "pre" and gate in REQUIRED_POST and status in {"BLOCKED", "NOT_RUN"}:
            reason = evidence.get("blocker") or evidence.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise EvidenceError(f"{gate}: {status} record must name a blocker/reason")
            return
        raise EvidenceError("gate is not PASS")
    require_gate = mode in {"pre", "post"}
    if gate == DEV2_GATE:
        check_dev2(evidence, gate, protocol_sha)
        return
    if gate in {f"D{i}" for i in range(7)}:
        assert_true(evidence, "completed", gate)
        return
    if gate in {f"D{i:02}" for i in range(1, 12)}:
        check_data(evidence, gate, 1500)
        return
    if gate.startswith("C") and gate[1:].isdigit():
        check_correction(evidence, gate)
        return
    if gate == "L1":
        computed = check_training(
            evidence, gate, MIN_TRAIN_INTERACTIONS, repo_root, families, protocol_sha
        )
        assert_true(evidence, "three_fusions_delivered", gate)
        if evidence.get("best_candidate") not in computed["candidates"]:
            raise EvidenceError("L1: best candidate is not one of the bound runs")
        return
    if gate == "L2":
        check_l2(evidence, repo_root, families, protocol_sha, require_gate)
        return
    if gate == "L3":
        check_l3(evidence, repo_root, families, protocol_sha)
        return
    if gate == "INDEPENDENT":
        check_holdout(evidence, gate)
        if require_gate and access_count(evidence) != 1:
            raise EvidenceError("INDEPENDENT: evaluation was not executed")
        return
    if gate == "REAL_CONFIRM":
        if evidence.get("real_environment") is not True:
            raise EvidenceError("REAL_CONFIRM: synthetic data cannot stand in")
        assert_number(evidence, "tasks", gate, 20)
        assert_false(evidence, "synthetic_data", gate)
        return
    if gate == "PRODUCT_PREFLIGHT":
        assert_true(evidence, "behavior_related_tests_passed", gate)
        assert_number(evidence, "instances", gate, 100)
        assert_true(evidence, "state_lifecycle_passed", gate)
        assert_true(evidence, "feedback_attack_passed", gate)
        return
    if gate in {"S0", "S1", "S2", "S3", "S4"}:
        assert_true(evidence, "completed", gate)
        return
    if gate == "S5":
        if evidence.get("frozen") is not True:
            raise EvidenceError("S5: candidate freeze missing")
        freeze = assert_hex(evidence.get("freeze_sha256"), gate, "freeze_sha256")
        path = resolve_inside(repo_root, evidence.get("freeze_artifact"), "S5.freeze_artifact")
        if digest(path) != freeze:
            raise EvidenceError("S5: freeze digest does not match the artifact")
        return
    if gate in REQUIRED_POST:
        check_release(evidence, gate)


def access_count(evidence: dict[str, Any]) -> int:
    value = evidence.get("access_count", 0)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def check_base(records: list[dict[str, Any]], repo_root: Path) -> list[str]:
    """Validate the independent stable-base acceptance record."""
    errors: list[str] = []
    if len(records) != 1:
        return [f"base: expected exactly one record, found {len(records)}"]
    record = records[0]
    payload = record.get("evidence") if isinstance(record.get("evidence"), dict) else record
    if payload.get("schema") != "rillml-base-acceptance-v1":
        errors.append("base: unexpected schema")
    if payload.get("status") != "PASS":
        errors.append("base: acceptance did not pass")
    checks = payload.get("checks")
    if not isinstance(checks, list) or not checks:
        return errors + ["base: no checks recorded"]
    for item in checks:
        if not isinstance(item, dict) or item.get("passed") is not True:
            errors.append(f"base: check failed: {item.get('name') if isinstance(item, dict) else item}")
        if isinstance(item, dict) and item.get("sha256"):
            path = Path(item.get("path", ""))
            if not path.is_absolute():
                path = repo_root / path
            if not path.is_file() or digest(path) != item["sha256"]:
                errors.append(f"base: artifact digest mismatch for {item.get('name')}")
    return errors


def check(
    root: Path,
    records: list[dict[str, Any]],
    mode: Any = "pre",
    repo_root: Path | None = None,
    families: set[str] | None = None,
    protocol_sha256: str | None = None,
) -> list[str]:
    stage = normalize_mode(mode)
    if stage == "base":
        return check_base(records, (repo_root or root).resolve())
    required = required_for(stage)
    repo = (repo_root or root).resolve()
    family_set = set(families or [f"D{i:02}" for i in range(1, 12)])
    errors: list[str] = []
    seen: set[str] = set()
    paths: set[str] = set()
    for record in records:
        gate = record.get("id", "<missing>")
        try:
            if gate in seen:
                raise EvidenceError("duplicate gate id")
            seen.add(gate)
            if gate not in KNOWN_GATES:
                raise EvidenceError(f"unregistered gate id {gate}")
            status = record.get("status")
            if status not in ALLOWED_STATUS:
                raise EvidenceError("invalid status")
            evidence = load_record(root, record)
            resolved = str((root / record["path"]).resolve())
            if resolved in paths:
                raise EvidenceError("primary evidence reused by another gate")
            paths.add(resolved)
            check_semantics(
                root, gate, status, evidence, stage, repo, family_set, protocol_sha256
            )
        except EvidenceError as error:
            errors.append(f"{gate}: {error}")
        except (KeyError, TypeError, OSError, ValueError) as error:
            errors.append(f"{gate}: malformed record: {error}")
    missing = required - seen
    if missing:
        errors.append("missing gates: " + ",".join(sorted(missing)))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--post", action="store_true", help="legacy alias for --mode post")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--families", default="D02,D03,D04,D06")
    parser.add_argument("--protocol", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        print("manifest must be a list of gate records")
        return 2
    root = args.root if args.root is not None else args.manifest.parent
    mode = args.mode or ("post" if args.post else "pre")
    if mode == "dev3":
        configure_dev_round("dev3")
        mode = "dev2"
    protocol_sha = digest(args.protocol) if args.protocol and args.protocol.is_file() else None
    errors = check(
        root,
        manifest,
        mode,
        repo_root=args.repo_root,
        families=set(args.families.split(",")) if args.families else None,
        protocol_sha256=protocol_sha,
    )
    if errors:
        print("\n".join(errors))
        return 1
    print(
        f"{mode.upper()} RECORD VALID (structure + semantics; signatures and approvals are not verified)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
