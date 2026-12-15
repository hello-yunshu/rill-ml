#!/usr/bin/env python3
"""Create and verify the immutable PREPARED_ASSETS binding.

The manifest contains no approval record or hash of itself. Approval records,
the independently frozen preflight snapshot and the PUBLISH dispatch input bind
this file by its own SHA-256 in the protected PUBLISH step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SCHEMA = "rillml-prepared-assets-v1"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SHA = re.compile(r"^[0-9a-f]{40}$")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build(root: Path, files: list[str], *, version: str, source_sha: str,
          workflow_sha: str, scope_sha256: str, workflow_scope_sha256: str,
          preflight_sha256: str) -> dict:
    if not SHA.fullmatch(source_sha) or not SHA.fullmatch(workflow_sha):
        raise ValueError("source and workflow SHA must be 40 lowercase hex characters")
    if not SHA256.fullmatch(scope_sha256):
        raise ValueError("scope SHA-256 must be 64 lowercase hex characters")
    if not SHA256.fullmatch(workflow_scope_sha256):
        raise ValueError("workflow scope SHA-256 must be 64 lowercase hex characters")
    if not SHA256.fullmatch(preflight_sha256):
        raise ValueError("preflight SHA-256 must be 64 lowercase hex characters")
    assets = []
    seen = set()
    for relative in sorted(set(files)):
        path = (root / relative).resolve()
        try:
            name = path.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"asset escapes staging root: {relative}") from exc
        if name in seen:
            raise ValueError(f"duplicate asset: {name}")
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty asset: {name}")
        seen.add(name)
        assets.append({
            "path": name,
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        })
    if not assets:
        raise ValueError("PREPARED_ASSETS requires at least one file")
    return {
        "schema": SCHEMA,
        "version": version,
        "release_source_sha": source_sha,
        "release_workflow_sha": workflow_sha,
        "scope_sha256": scope_sha256,
        "workflow_scope_sha256": workflow_scope_sha256,
        "preflight_sha256": preflight_sha256,
        "assets": assets,
    }


def verify(root: Path, manifest: dict, *, source_sha: str | None = None,
           workflow_sha: str | None = None, version: str | None = None,
           scope_sha256: str | None = None, workflow_scope_sha256: str | None = None,
           preflight_sha256: str | None = None) -> None:
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("unsupported PREPARED_ASSETS schema")
    preflight = manifest.get("preflight_sha256")
    if not isinstance(preflight, str) or not SHA256.fullmatch(preflight):
        raise ValueError("PREPARED_ASSETS lacks a valid preflight_sha256")
    workflow_scope = manifest.get("workflow_scope_sha256")
    if not isinstance(workflow_scope, str) or not SHA256.fullmatch(workflow_scope):
        raise ValueError("PREPARED_ASSETS lacks a valid workflow_scope_sha256")
    expected = {
        "release_source_sha": source_sha,
        "release_workflow_sha": workflow_sha,
        "version": version,
        "scope_sha256": scope_sha256,
        "workflow_scope_sha256": workflow_scope_sha256,
        "preflight_sha256": preflight_sha256,
    }
    for key, value in expected.items():
        if value is not None and manifest.get(key) != value:
            raise ValueError(f"{key} mismatch: expected {value}, got {manifest.get(key)}")
    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("PREPARED_ASSETS assets must be a non-empty list")
    seen = set()
    for asset in assets:
        if not isinstance(asset, dict):
            raise ValueError("asset entry must be an object")
        name = asset.get("path")
        if not isinstance(name, str) or not name or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"unsafe asset path: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate asset path: {name}")
        seen.add(name)
        path = (root / name).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"asset escapes staging root: {name}") from exc
        if not path.is_file():
            raise ValueError(f"missing prepared asset: {name}")
        actual_size = path.stat().st_size
        if asset.get("bytes") != actual_size:
            raise ValueError(f"size mismatch for {name}")
        actual = digest(path)
        if asset.get("sha256") != actual:
            raise ValueError(f"SHA-256 mismatch for {name}: expected {asset.get('sha256')}, got {actual}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-sha")
    parser.add_argument("--workflow-sha")
    parser.add_argument("--version")
    parser.add_argument("--scope-sha256")
    parser.add_argument("--workflow-scope-sha256")
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--write", action="store_true", help="create manifest from --files")
    parser.add_argument("--files", nargs="*", default=[])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.write:
        required = {
            "source_sha": args.source_sha,
            "workflow_sha": args.workflow_sha,
            "version": args.version,
            "scope_sha256": args.scope_sha256,
            "workflow_scope_sha256": args.workflow_scope_sha256,
            "preflight_sha256": args.preflight_sha256,
        }
        missing = [key for key, value in required.items() if not value]
        if missing:
            parser.error("--write requires " + ", ".join("--" + key.replace("_", "-") for key in missing))
        manifest = build(root, args.files, **required)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"PREPARED_ASSETS: {len(manifest['assets'])} files bound")
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        verify(root, manifest, source_sha=args.source_sha, workflow_sha=args.workflow_sha,
               version=args.version, scope_sha256=args.scope_sha256,
               workflow_scope_sha256=args.workflow_scope_sha256,
               preflight_sha256=args.preflight_sha256)
        print(f"PREPARED_ASSETS verified: {len(manifest['assets'])} files")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"PREPARED_ASSETS FAIL: {exc}")
        raise SystemExit(1)
