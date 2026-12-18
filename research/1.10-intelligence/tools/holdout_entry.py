#!/usr/bin/env python3
"""One-shot entry point for the sealed Holdout.

Four independent locks must all be satisfied before a single Holdout evaluation
may run; none of them is sufficient on its own and an environment variable by
itself never authorises anything:

1. ``RILLML_HOLDOUT_EXECUTOR=independent`` is set by the protected environment.
2. ``--holdout-identity`` names a protected identity file (JSON) that carries
   ``executor``, ``role``, ``commitment_sha256``, ``read_only=true`` and a
   future ``expires_at``.
3. ``--holdout-freeze-list`` names the model freeze list that binds the five
   seed checkpoints, the single delivered model digest and the selection rule.
4. ``--acknowledge-one-shot`` is passed explicitly.

Registration is atomic and one-shot: the registration file is created with
``O_CREAT|O_EXCL`` in ``artifacts/holdout/registration/``; if it (or any other
registration) already exists the entry refuses. An existing or non-empty
results directory is refused instead of overwritten. Every attempt, result
digest and failure is appended to the access log; failures are written to
``failure-trail.json`` which is never overwritten.

Usage:
    holdout_entry.py --artifacts <dir> --repo <checkout> \
        --holdout-identity <identity.json> --holdout-freeze-list <freeze.json> \
        --acknowledge-one-shot --suite <suite-binary> --protocol <protocol.json>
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
from typing import Any, Callable

import portable_lock

FREEZE_SCHEMA = "rillml-intelligence-freeze-list-v1"
REGISTRATION_NAME = "holdout-registration.json"
FAILURE_NAME = "failure-trail.json"
ACCESS_LOG = "access-log.jsonl"
RESULT_NAME = "heldout-result.json"
SEEDS = (1101, 2202, 3303, 4404, 5505)
REQUIRED_ENV = "RILLML_HOLDOUT_EXECUTOR"


class HoldoutRefused(RuntimeError):
    """The Holdout entry refused; nothing was evaluated."""


class HoldoutFailed(RuntimeError):
    """The Holdout run started and failed; a failure trail was written."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def load_json(path: Path, label: str) -> dict[str, Any]:
    if not isinstance(path, Path):
        raise HoldoutRefused(f"{label}: no path given")
    if not path.is_file():
        raise HoldoutRefused(f"{label}: file missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HoldoutRefused(f"{label}: unreadable JSON: {error}") from error
    if not isinstance(payload, dict):
        raise HoldoutRefused(f"{label}: must be a JSON object")
    return payload


def parse_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise HoldoutRefused(f"{label}: timestamp missing")
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as error:
        raise HoldoutRefused(f"{label}: timestamp is not ISO-8601") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def check_environment(env: dict[str, str]) -> None:
    """The environment variable is necessary and explicitly not sufficient."""
    if env.get(REQUIRED_ENV) != "independent":
        raise HoldoutRefused(
            f"holdout is sealed: {REQUIRED_ENV}=independent must be set by the protected environment"
        )


def check_identity(path: Path | None, now: datetime | None = None) -> dict[str, Any]:
    identity = load_json(Path(path) if path else Path(""), "holdout identity")
    if identity.get("executor") != "independent":
        raise HoldoutRefused("holdout identity: executor must be 'independent'")
    role = identity.get("role")
    if not isinstance(role, str) or not role.strip():
        raise HoldoutRefused("holdout identity: role missing")
    if not is_digest(identity.get("commitment_sha256")):
        raise HoldoutRefused("holdout identity: commitment_sha256 must be a 64-character hex digest")
    if identity.get("read_only") is not True:
        raise HoldoutRefused("holdout identity: read_only=true is required")
    expires = parse_timestamp(identity.get("expires_at"), "holdout identity")
    moment = now or datetime.now(timezone.utc)
    if expires <= moment:
        raise HoldoutRefused("holdout identity: the read-only commitment has expired")
    return {
        "executor": identity["executor"],
        "role": role.strip(),
        "commitment_sha256": identity["commitment_sha256"],
        "read_only": True,
        "expires_at": identity["expires_at"],
        "sha256": digest(Path(path)),
    }


def resolve_frozen(repo_root: Path | None, base: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise HoldoutRefused(f"{label}: path missing")
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = (repo_root or base) / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise HoldoutRefused(f"{label}: file missing: {value}")
    return candidate


def check_freeze_list(path: Path | None, repo_root: Path | None = None) -> dict[str, Any]:
    freeze_path = Path(path) if path else Path("")
    freeze = load_json(freeze_path, "model freeze list")
    if freeze.get("schema") != FREEZE_SCHEMA:
        raise HoldoutRefused("model freeze list: schema mismatch")
    if not is_digest(freeze.get("protocol_sha256")):
        raise HoldoutRefused("model freeze list: protocol_sha256 missing")
    rule = freeze.get("selection_rule")
    if not isinstance(rule, str) or not rule.strip():
        raise HoldoutRefused("model freeze list: selection rule missing")
    candidate = freeze.get("selected_candidate")
    if not isinstance(candidate, str) or not candidate.strip():
        raise HoldoutRefused("model freeze list: selected candidate missing")
    checkpoints = freeze.get("checkpoints")
    if not isinstance(checkpoints, dict):
        raise HoldoutRefused("model freeze list: per-seed checkpoints missing")
    resolved: dict[str, dict[str, str]] = {}
    for seed in SEEDS:
        entry = checkpoints.get(str(seed))
        if not isinstance(entry, dict):
            raise HoldoutRefused(f"model freeze list: checkpoint for seed {seed} missing")
        expected = entry.get("sha256")
        if not is_digest(expected):
            raise HoldoutRefused(f"model freeze list: checkpoint digest for seed {seed} missing")
        file = resolve_frozen(repo_root, freeze_path.parent, entry.get("path"), f"checkpoint {seed}")
        if digest(file) != expected:
            raise HoldoutRefused(f"model freeze list: checkpoint digest mismatch for seed {seed}")
        resolved[str(seed)] = {"path": str(file), "sha256": expected}
    if set(checkpoints) != {str(seed) for seed in SEEDS}:
        raise HoldoutRefused("model freeze list: exactly the five registered seeds are allowed")
    delivered = freeze.get("delivered_model")
    if not isinstance(delivered, dict):
        raise HoldoutRefused("model freeze list: the unique delivered model is missing")
    delivered_path = resolve_frozen(repo_root, freeze_path.parent, delivered.get("path"), "delivered model")
    if not is_digest(delivered.get("sha256")) or digest(delivered_path) != delivered["sha256"]:
        raise HoldoutRefused("model freeze list: delivered model digest mismatch")
    commitment = hashlib.sha256(
        json.dumps(
            {
                "candidate": candidate,
                "checkpoints": {key: item["sha256"] for key, item in resolved.items()},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if freeze.get("seed_commitment_sha256") != commitment:
        raise HoldoutRefused("model freeze list: seed commitment does not match the checkpoints")
    return {
        "candidate": candidate,
        "selection_rule": rule.strip(),
        "checkpoints": resolved,
        "delivered_model": {"path": str(delivered_path), "sha256": delivered["sha256"]},
        "seed_commitment_sha256": commitment,
        "protocol_sha256": freeze["protocol_sha256"],
        "sha256": digest(freeze_path),
        "path": str(freeze_path),
    }


def check_registration(registration_dir: Path) -> None:
    if registration_dir.exists():
        leftovers = sorted(item.name for item in registration_dir.iterdir())
        if leftovers:
            raise HoldoutRefused(
                "holdout is already registered (one-shot): "
                + ", ".join(leftovers)
                + "; a second evaluation is never allowed"
            )


def check_results(results_dir: Path) -> None:
    if results_dir.exists():
        if not results_dir.is_dir():
            raise HoldoutRefused(f"holdout results path is not a directory: {results_dir}")
        if any(results_dir.iterdir()):
            raise HoldoutRefused(
                "holdout results already exist; the evaluation is one-shot and results are never overwritten"
            )


def register(
    registration_dir: Path,
    identity: dict[str, Any],
    freeze: dict[str, Any],
    protocol_path: Path | None,
) -> dict[str, Any]:
    registration_dir.mkdir(parents=True, exist_ok=True)
    path = registration_dir / REGISTRATION_NAME
    payload = {
        "schema": "rillml-intelligence-holdout-registration-v1",
        "registered_at": utc_now(),
        "executor": identity["executor"],
        "role": identity["role"],
        "identity_sha256": identity["sha256"],
        "identity_commitment_sha256": identity["commitment_sha256"],
        "identity_expires_at": identity["expires_at"],
        "freeze_list": freeze["path"],
        "freeze_list_sha256": freeze["sha256"],
        "selected_candidate": freeze["candidate"],
        "seed_commitment_sha256": freeze["seed_commitment_sha256"],
        "delivered_model_sha256": freeze["delivered_model"]["sha256"],
        "protocol": str(protocol_path) if protocol_path else None,
        "protocol_sha256": digest(protocol_path) if protocol_path and protocol_path.is_file() else None,
        "acknowledged_one_shot": True,
        "access_count": 1,
    }
    blob = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise HoldoutRefused(
            "holdout is already registered (one-shot): the registration file exists"
        ) from None
    try:
        os.write(descriptor, blob)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return {"path": str(path), "sha256": digest(path), "payload": payload}


def append_access_log(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        portable_lock.lock(descriptor)
        os.write(descriptor, (json.dumps({"at": utc_now(), **entry}, sort_keys=True) + "\n").encode())
        os.fsync(descriptor)
    finally:
        portable_lock.unlock(descriptor)
        os.close(descriptor)


def write_failure_trail(holdout_dir: Path, payload: dict[str, Any]) -> Path:
    holdout_dir.mkdir(parents=True, exist_ok=True)
    path = holdout_dir / FAILURE_NAME
    blob = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise HoldoutRefused(
            "a failure trail is already recorded; the Holdout round stays closed"
        ) from None
    try:
        os.write(descriptor, blob)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path


def write_result(results_dir: Path, payload: dict[str, Any]) -> Path:
    path = results_dir / RESULT_NAME
    blob = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise HoldoutRefused(f"{RESULT_NAME} already exists; results are never overwritten") from None
    try:
        os.write(descriptor, blob)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path


Runner = Callable[[Path, dict[str, Any], dict[str, Any]], dict[str, Any]]


def enter(
    artifacts: Path,
    identity_path: Path | None,
    freeze_path: Path | None,
    acknowledge: bool,
    runner: Runner,
    env: dict[str, str] | None = None,
    repo_root: Path | None = None,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Run the one-shot Holdout entry; raise HoldoutRefused/HoldoutFailed."""
    art = Path(artifacts).resolve()
    holdout = art / "holdout"
    environment = dict(os.environ if env is None else env)
    check_environment(environment)
    if acknowledge is not True:
        raise HoldoutRefused("explicit --acknowledge-one-shot is required; the environment alone never unlocks the Holdout")
    identity = check_identity(identity_path)
    freeze = check_freeze_list(freeze_path, repo_root)
    registration_dir = holdout / "registration"
    results_dir = holdout / "results"
    check_registration(registration_dir)
    check_results(results_dir)
    registration = register(registration_dir, identity, freeze, protocol_path)
    log = holdout / ACCESS_LOG
    append_access_log(
        log,
        {
            "event": "registration",
            "registration": registration["path"],
            "registration_sha256": registration["sha256"],
            "identity_sha256": identity["sha256"],
            "freeze_list_sha256": freeze["sha256"],
        },
    )
    results_dir.mkdir(parents=True, exist_ok=False)
    append_access_log(
        log,
        {"event": "started", "candidate": freeze["candidate"], "results": str(results_dir)},
    )
    try:
        runner(results_dir, freeze, identity)
    except Exception as error:  # noqa: BLE001 - every failure must leave a trail
        trail = write_failure_trail(
            holdout,
            {
                "schema": "rillml-intelligence-holdout-failure-v1",
                "failed_at": utc_now(),
                "error": f"{type(error).__name__}: {error}",
                "registration": registration["path"],
                "registration_sha256": registration["sha256"],
                "identity_sha256": identity["sha256"],
                "freeze_list_sha256": freeze["sha256"],
                "results": str(results_dir),
            },
        )
        append_access_log(log, {"event": "failed", "failure_trail": str(trail), "error": str(error)})
        raise HoldoutFailed(f"holdout run failed: {error}") from error
    produced = {
        path.name: digest(path)
        for path in sorted(results_dir.rglob("*"))
        if path.is_file()
    }
    if not produced:
        trail = write_failure_trail(
            holdout,
            {
                "schema": "rillml-intelligence-holdout-failure-v1",
                "failed_at": utc_now(),
                "error": "the run produced no artifact",
                "registration": registration["path"],
                "registration_sha256": registration["sha256"],
                "results": str(results_dir),
            },
        )
        append_access_log(log, {"event": "failed", "failure_trail": str(trail), "error": "no artifact"})
        raise HoldoutFailed("holdout run produced no artifact")
    result_sha = hashlib.sha256(
        json.dumps(produced, sort_keys=True).encode()
    ).hexdigest()
    summary = {
        "schema": "rillml-intelligence-holdout-result-v1",
        "evaluated_at": utc_now(),
        "registration": registration["path"],
        "registration_sha256": registration["sha256"],
        "selected_candidate": freeze["candidate"],
        "selection_rule": freeze["selection_rule"],
        "identity_sha256": identity["sha256"],
        "freeze_list_sha256": freeze["sha256"],
        "seed_commitment_sha256": freeze["seed_commitment_sha256"],
        "access_count": 1,
        "results": produced,
        "result_sha256": result_sha,
    }
    path = write_result(results_dir, summary)
    append_access_log(
        log,
        {
            "event": "result",
            "result": str(path),
            "result_sha256": result_sha,
            "access_count": 1,
        },
    )
    return {**summary, "result_path": str(path)}


def run_suite(
    results_dir: Path,
    freeze: dict[str, Any],
    identity: dict[str, Any],
    suite: Path,
    protocol: Path,
    split: str = "holdout",
    trajectories: int = 600,
    steps: int = 512,
    baseline: str = "discounted_linucb",
) -> dict[str, Any]:
    """Production runner: real suite subprocesses over the sealed corpus."""
    if not Path(suite).is_file():
        raise RuntimeError(f"suite binary missing: {suite}")
    candidate = freeze["candidate"]
    runs = []
    for seed in SEEDS:
        checkpoint = Path(freeze["checkpoints"][str(seed)]["path"])
        expected = freeze["checkpoints"][str(seed)]["sha256"]
        if digest(checkpoint) != expected:
            raise RuntimeError(f"checkpoint for seed {seed} changed after the freeze")
        entries = [(candidate, ["--init-weights", str(checkpoint), "--hidden", "40", "--learning-rate", "0.1"])]
        if baseline != candidate:
            entries.append((baseline, []))
        for name, extra in entries:
            out = results_dir / f"{name}-{seed}.json"
            log = results_dir / f"{name}-{seed}.log"
            command = [
                str(suite),
                "run",
                "--protocol",
                str(protocol),
                "--candidate",
                name,
                "--stage",
                "holdout",
                "--split",
                split,
                "--trajectories",
                str(trajectories),
                "--steps",
                str(steps),
                "--blocks",
                "5",
                "--seed",
                str(seed),
                *extra,
                "--out",
                str(out),
            ]
            with log.open("wb") as handle:
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode != 0 or not out.is_file():
                raise RuntimeError(f"holdout run failed for {name} seed {seed} (exit {result.returncode})")
            runs.append({"candidate": name, "model_seed": seed})
    return {"runs": runs, "identity_role": identity["role"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--holdout-identity", type=Path, default=None)
    parser.add_argument("--holdout-freeze-list", type=Path, default=None)
    parser.add_argument("--acknowledge-one-shot", action="store_true")
    parser.add_argument("--suite", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--trajectories", type=int, default=600)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--baseline", default="discounted_linucb")
    args = parser.parse_args()
    repo = args.repo.resolve()
    suite = args.suite or repo / "tools" / "rillml-intelligence-suite" / "target" / "release" / "rillml-intelligence-suite"
    protocol = args.protocol or repo / "research" / "1.10-intelligence" / "protocol" / "protocol.json"
    runner = lambda results, freeze, identity: run_suite(  # noqa: E731
        results,
        freeze,
        identity,
        suite,
        protocol,
        split=args.split,
        trajectories=args.trajectories,
        steps=args.steps,
        baseline=args.baseline,
    )
    try:
        summary = enter(
            args.artifacts,
            args.holdout_identity,
            args.holdout_freeze_list,
            args.acknowledge_one_shot,
            runner,
            repo_root=repo,
            protocol_path=protocol,
        )
    except HoldoutRefused as error:
        print(f"holdout refused: {error}", file=sys.stderr)
        return 2
    except HoldoutFailed as error:
        print(f"holdout failed: {error} (failure trail recorded, round stays closed)", file=sys.stderr)
        return 1
    print(f"holdout: one evaluation recorded, result_sha256 {summary['result_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
