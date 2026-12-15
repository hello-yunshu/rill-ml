#!/usr/bin/env python3
"""Fail-closed source lock for both public release entry points.

This is intentionally not an approval system.  U6 protected PREPARE/PUBLISH
attestations are separate; this lock only guarantees that ordinary development
checkouts and an accidentally dated changelog cannot trigger a release.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent))
from release_version import load_release_plan  # noqa: E402


SCHEMA = "rillml-release-control-v1"


def evaluate_lock(document: object, planned_version: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not isinstance(document, dict):
        return False, ["release control document must be a JSON object"]
    if document.get("schema") != SCHEMA:
        reasons.append(f"schema must be {SCHEMA}")
    enabled = document.get("release_enabled")
    if enabled is not True:
        reasons.append("release_enabled is not exactly true; public release is locked")
    if document.get("target_version") != planned_version:
        reasons.append(
            f"target_version {document.get('target_version')!r} does not match "
            f"release-plan stable version {planned_version!r}"
        )
    if document.get("protected_prepare_required") is not True:
        reasons.append("protected PREPARE requirement must remain enabled")
    if document.get("protected_publish_required") is not True:
        reasons.append("protected PUBLISH requirement must remain enabled")
    return not reasons, reasons


def check(root: Path) -> tuple[bool, list[str]]:
    path = root / "release-control.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"cannot read valid release-control.json: {exc}"]
    try:
        planned_version = load_release_plan(root)["stable"]["version"]
    except (OSError, ValueError, KeyError) as exc:
        return False, [f"cannot read release plan: {exc}"]
    return evaluate_lock(document, planned_version)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    admitted, reasons = check(args.root.resolve())
    if not admitted:
        for reason in reasons:
            print(f"RELEASE LOCKED: {reason}", file=sys.stderr)
        return 1
    print("Release source lock admits the planned version; protected approvals are still required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
