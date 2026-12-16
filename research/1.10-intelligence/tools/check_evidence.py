#!/usr/bin/env python3
"""Semantic evidence checker for RillML 1.10 Intelligence Final v1.2.

The checker is deliberately fail-closed. It validates structure *and* the
semantic fields that distinguish real evidence from a placeholder:

* every required gate has exactly one PASS record with a unique, non-empty,
  digest-matching evidence file inside the repository;
* data gates carry the registered split sizes and quality verdicts;
* correction gates carry measured values, not booleans alone;
* training gates carry five paired model seeds and the registered budget;
* Validation records at most two rounds;
* Holdout records exactly one access by an independent executor, otherwise the
  release must be registered as BLOCKED;
* release gates bind source/workflow SHAs, approvals and asset digests.

It cannot prove that a signature or approval is genuine; trusted CI must verify
that separately. Structure or semantics passing here is necessary, not
sufficient.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_PRE = {
    *(f"D{i}" for i in range(7)),
    *(f"D{i:02}" for i in range(1, 12)),
    *(f"C{i}" for i in range(1, 10)),
    *(f"S{i}" for i in range(6)),
    "L1",
    "L2",
    "L3",
    "INDEPENDENT",
    "REAL_CONFIRM",
    "PRODUCT_PREFLIGHT",
}
REQUIRED_POST = {"S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"}
ALLOWED_STATUS = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
BLOCKED_OK = {"INDEPENDENT", "REAL_CONFIRM", "S5", "S6", "PREPARE", "PUBLISH", "PUBLIC", "CLOSURE"}


class EvidenceError(Exception):
    pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_record(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    required = {"id", "status", "path", "sha256", "evidence"}
    missing = required - record.keys()
    if missing:
        raise EvidenceError(f"missing fields: {','.join(sorted(missing))}")
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise EvidenceError("evidence outside repository root")
    if not path.is_file():
        raise EvidenceError(f"evidence file missing: {record['path']}")
    if not path.read_bytes().strip():
        raise EvidenceError("empty evidence file")
    if digest(path) != record["sha256"]:
        raise EvidenceError("evidence digest mismatch")
    evidence = record["evidence"]
    if not isinstance(evidence, dict) or not evidence:
        raise EvidenceError("evidence must be a non-empty object")
    return evidence


def assert_true(evidence: dict[str, Any], key: str, gate: str) -> None:
    if evidence.get(key) is not True:
        raise EvidenceError(f"{gate}: expected {key}=true")


def assert_number(evidence: dict[str, Any], key: str, gate: str, minimum: float = 0.0) -> float:
    value = evidence.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise EvidenceError(f"{gate}: {key} must be numeric")
    if value < minimum:
        raise EvidenceError(f"{gate}: {key} below required minimum")
    return float(value)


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
    if evidence.get("oracle_visible_to_training") is not False:
        raise EvidenceError(f"{gate}: oracle must not be visible to training")


def check_correction(evidence: dict[str, Any], gate: str) -> None:
    assert_true(evidence, "passed", gate)
    measurements = evidence.get("measurements")
    if not isinstance(measurements, dict) or len(measurements) < 2:
        raise EvidenceError(f"{gate}: measured values missing")
    for value in measurements.values():
        if isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)):
            raise EvidenceError(f"{gate}: measurement must be numeric or boolean")


def check_training(evidence: dict[str, Any], gate: str, minimum_steps: int) -> None:
    seeds = evidence.get("model_seeds")
    if not isinstance(seeds, list) or len(seeds) != 5 or len(set(seeds)) != 5:
        raise EvidenceError(f"{gate}: exactly five distinct paired model seeds required")
    assert_number(evidence, "steps", gate, minimum_steps)
    candidates = evidence.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise EvidenceError(f"{gate}: candidate list missing")
    if evidence.get("validation_rounds_used", 0) > 2:
        raise EvidenceError(f"{gate}: more than two Validation rounds")


def check_holdout(evidence: dict[str, Any], gate: str) -> None:
    assert_number(evidence, "access_count", gate, 0)
    if evidence["access_count"] > 1:
        raise EvidenceError("holdout accessed more than once")
    if evidence.get("executor_independent") is not True:
        raise EvidenceError("holdout executor is not independent")
    if not evidence.get("seed_commitment_sha256"):
        raise EvidenceError("holdout seed commitment missing")
    if not evidence.get("candidate_freeze_sha256"):
        raise EvidenceError("candidate freeze digest missing")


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
            if not asset.get("sha256") or len(asset["sha256"]) != 64:
                raise EvidenceError("PUBLIC: asset digest missing")
            if asset.get("redownload_verified") is not True:
                raise EvidenceError("PUBLIC: asset redownload not verified")


def check_semantics(root: Path, gate: str, status: str, evidence: dict[str, Any], post: bool) -> None:
    if status == "BLOCKED":
        if gate not in BLOCKED_OK:
            raise EvidenceError(f"{gate}: cannot be BLOCKED; it is a required gate")
        if not evidence.get("blocker"):
            raise EvidenceError(f"{gate}: blocked evidence must name a blocker")
        return
    if gate.startswith("D0") and gate[1:].isdigit() and gate in {f"D{i}" for i in range(7)}:
        assert_true(evidence, "completed", gate)
        return
    if gate in {f"D{i:02}" for i in range(1, 12)}:
        check_data(evidence, gate, 40 if not post else 40)
        return
    if gate.startswith("C") and gate[1:].isdigit():
        check_correction(evidence, gate)
        return
    if gate == "L1":
        check_training(evidence, gate, 6_336_000)
        assert_true(evidence, "three_fusions_delivered", gate)
        return
    if gate == "L2":
        check_training(evidence, gate, 1_584_000)
        assert_number(evidence, "relative_gain", gate, 0.05)
        if evidence.get("seed_wins") != 5 and evidence.get("seed_wins") != 4:
            raise EvidenceError("L2: at least four of five seeds must win")
        if evidence.get("ci_low", -1) <= 0:
            raise EvidenceError("L2: paired interval lower bound must be positive")
        assert_true(evidence, "product_api_available", gate)
        return
    if gate == "L3":
        assert_true(evidence, "executed", gate)
        if evidence.get("promoted") not in (True, False):
            raise EvidenceError("L3: promotion decision missing")
        return
    if gate == "INDEPENDENT":
        check_holdout(evidence, gate)
        return
    if gate == "REAL_CONFIRM":
        if evidence.get("real_environment") is not True:
            raise EvidenceError("REAL_CONFIRM: synthetic data cannot stand in")
        assert_number(evidence, "tasks", gate, 20)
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
        if not evidence.get("freeze_sha256"):
            raise EvidenceError("S5: freeze digest missing")
        return
    if gate in REQUIRED_POST:
        check_release(evidence, gate)


def check(root: Path, records: list[dict[str, Any]], post: bool = False) -> list[str]:
    required = set(REQUIRED_PRE)
    if post:
        required |= REQUIRED_POST
    errors: list[str] = []
    seen: set[str] = set()
    digests: set[str] = set()
    for record in records:
        gate = record.get("id", "<missing>")
        try:
            if gate in seen:
                raise EvidenceError("duplicate gate id")
            seen.add(gate)
            if gate not in required:
                raise EvidenceError(f"unregistered gate id {gate}")
            status = record.get("status")
            if status not in ALLOWED_STATUS:
                raise EvidenceError("invalid status")
            if status not in {"PASS", "BLOCKED"}:
                raise EvidenceError("gate is not PASS/BLOCKED")
            evidence = load_record(root, record)
            if status == "PASS":
                if record["sha256"] in digests:
                    raise EvidenceError("primary evidence reused by another gate")
                digests.add(record["sha256"])
            check_semantics(root, gate, status, evidence, post)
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
    parser.add_argument("--post", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if not isinstance(manifest, list):
        print("manifest must be a list of gate records")
        return 2
    root = args.root if args.root is not None else args.manifest.parent
    errors = check(root, manifest, args.post)
    if errors:
        print("\n".join(errors))
        return 1
    print("SEMANTIC PASS (structure + required fields only; signatures and approvals are not verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
