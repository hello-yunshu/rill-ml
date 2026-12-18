#!/usr/bin/env python3
"""Independent acceptance for the stable base edition.

The neural edition has its own promotion path (evidence/dev3). The stable base
edition must stay installable and safe with no experimental model at all, so
this entry point measures that path on its own instead of borrowing the neural
results:

* the runtime refuses to start without the explicit ``--enabled`` opt-in;
* a swapped/wrong model digest fails closed;
* legacy v2 state still migrates and restart preserves prior good state;
* the exported reliability preflight reports lifecycle, isolation, feedback
  attack and resource checks as passed.

Every check records the command and its exit code. Missing artifacts make the
record FAIL/BLOCKED; nothing is inferred.

Usage::

    base_acceptance.py --repo . --artifacts research-artifacts/1.10-intelligence \\
        --out research/1.10-intelligence/evidence/base/BASE.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "rillml-base-acceptance-v1"
RUNTIME = Path("target/debug/rill-intelligence-runtime")
CARGO_TESTS = {
    "bad_model_digest_fails_closed": "bad_model_digest_fails_closed",
    "legacy_state_migrates": "legacy_state_migrates_to_the_current_schema",
    "restart_preserves_learning": "real_process_restart_preserves_learning",
    "corrupt_state_keeps_previous_good": "corrupt_state_is_rejected_and_previous_good_is_kept",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], cwd: Path) -> dict:
    environment = dict(os.environ)
    environment.setdefault("CARGO_TERM_COLOR", "never")
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, env=environment, timeout=1800
    )
    return {
        "command": " ".join(command),
        "exit_code": completed.returncode,
        "passed": completed.returncode == 0,
        "output": (completed.stdout + completed.stderr).strip().splitlines()[-3:],
    }


def cargo_test(repo: Path, name: str, filter_: str) -> dict:
    result = run(
        [
            "cargo",
            "test",
            "-p",
            "rill-runtime",
            "--test",
            "intelligence_runtime",
            filter_,
            "--",
            "--exact",
        ],
        repo,
    )
    result["name"] = name
    return result


def default_off(repo: Path) -> dict:
    binary = repo / RUNTIME
    if not binary.is_file():
        return {
            "name": "default_off",
            "passed": False,
            "reason": f"runtime binary missing: {binary}",
        }
    completed = subprocess.run(
        [
            str(binary),
            "--model",
            str(repo / "does-not-exist.export.json"),
            "--model-sha256",
            "0" * 64,
            "--state-dir",
            str(repo / "does-not-exist-state"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    message = (completed.stdout + completed.stderr).strip()
    return {
        "name": "default_off",
        "passed": completed.returncode != 0 and "requires --enabled" in message,
        "exit_code": completed.returncode,
        "message": message.splitlines()[-1] if message else "",
    }


def preflight(artifacts: Path, repo: Path) -> dict:
    path = artifacts / "dev-v17" / "preflight-export.json"
    if not path.is_file():
        return {"name": "preflight", "passed": False, "reason": f"missing {path}"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    sections = {
        key: isinstance(payload.get(key), dict) and payload[key].get("passed") is True
        for key in ("lifecycle", "isolation", "feedback_attacks", "resources")
    }
    return {
        "name": "preflight",
        "passed": all(sections.values()),
        "sections": sections,
        "path": str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path),
        "sha256": sha(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--artifacts", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    checks = [default_off(repo)]
    for name, filter_ in CARGO_TESTS.items():
        checks.append(cargo_test(repo, name, filter_))
    checks.append(preflight(args.artifacts.resolve(), repo))
    # The base edition must not ship an experimental model.
    shipped = sorted(str(path.relative_to(repo)) for path in (repo / "models").rglob("*") if path.suffix == ".json")
    checks.append(
        {
            "name": "no_experimental_model_shipped",
            "passed": not any("export" in item or "intelligence" in item for item in shipped),
            "files": shipped[:10],
        }
    )
    record = {
        "schema": SCHEMA,
        "gate": "base",
        "status": "PASS" if all(item["passed"] for item in checks) else "FAIL",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": checks,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = [
        {
            "id": "base",
            "status": record["status"],
            "path": args.out.name,
            "sha256": sha(args.out),
            "evidence": record,
        }
    ]
    (args.out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"base acceptance: {record['status']} ({args.out})")
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
