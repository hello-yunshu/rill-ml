#!/usr/bin/env python3
"""Collect exact third-party license notices for released Rust binaries.

The dependency graph comes from ``cargo metadata`` for the locked workspace.
Only packages reachable from ``rill-runtime`` with its release features are
included. This tool reads local Cargo registry sources and never downloads or
prints secret material.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = {
    "rill-runtime",
    "rill-runtime-protocol",
    "rill-handler-api",
    "rill-intelligence",
}
LICENSE_NAMES = (
    "LICENSE", "LICENSE-MIT", "LICENSE-APACHE", "LICENSE-APACHE.md",
    "LICENSE-APACHE.txt", "LICENSE-BSD", "LICENSE-BSD-3-CLAUSE",
    "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.md", "COPYING.txt",
    "COPYRIGHT", "AUTHORS", "NOTICE", "NOTICE.md", "NOTICE.txt",
    "COPYING.LESSER", "COPYING.LESSER.md", "COPYING.LESSER.txt",
)


def runtime_packages(metadata: dict) -> dict[str, dict]:
    packages = {p["id"]: p for p in metadata["packages"]}
    root = next(p for p in metadata["packages"] if p["name"] == "rill-runtime")
    resolve = metadata["resolve"]
    nodes = {n["id"]: n for n in resolve["nodes"]}
    # Follow normal dependency edges; build-only generators are not linked
    # into the distributed runtime binary. Cargo metadata resolves the default
    # `wasm` feature for this workspace.
    reachable = set()
    pending = [root["id"]]
    while pending:
        package_id = pending.pop()
        if package_id in reachable:
            continue
        reachable.add(package_id)
        node = nodes[package_id]
        for dependency in node.get("deps", []):
            kinds = dependency.get("dep_kinds", [])
            # Build-only tools (for example source generators) are not linked
            # into the distributed runtime binary.
            if any(k.get("kind") is None for k in kinds):
                pending.append(dependency["pkg"])
    selected = {}
    for package_id in reachable:
        package = packages[package_id]
        if package["name"] not in INTERNAL:
            selected[package["name"]] = package
    return selected


def license_files(package: dict) -> list[Path]:
    directory = Path(package["manifest_path"]).parent
    found = []
    for name in LICENSE_NAMES:
        path = directory / name
        if path.is_file() and path.stat().st_size:
            found.append(path)
    # Some crates keep license texts in a licenses/ directory.
    licenses = directory / "licenses"
    if licenses.is_dir():
        for path in sorted(licenses.iterdir()):
            if path.is_file() and path.stat().st_size:
                found.append(path)
    return sorted(set(found))


def upstream_files(package: dict) -> list[Path]:
    sources = json.loads(
        (ROOT / "scripts/release-licenses/UPSTREAM_SOURCES.json").read_text(encoding="utf-8")
    )["sources"]
    base = ROOT / "scripts/release-licenses"
    found = []
    for source in sources:
        if package["name"] not in source["applies_to"]:
            continue
        expected_version = source.get("versions", {}).get(package["name"])
        if expected_version is not None and expected_version != package["version"]:
            raise ValueError(
                f"upstream license source {source['id']} is pinned for "
                f"{package['name']} {expected_version}, got {package['version']}; "
                "review and update the exact upstream license before release"
            )
        if "file" in source:
            paths = [base / source["file"]]
        else:
            paths = [base / name for name in source["files"]]
        for path in paths:
            expected = source.get("sha256")
            if isinstance(expected, dict):
                expected = expected[path.relative_to(base).as_posix()]
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"upstream license digest mismatch for {path}")
            found.append(path)
    return found


def collect(metadata: dict, output: Path) -> dict:
    packages = runtime_packages(metadata)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    missing = []
    for name in sorted(packages):
        package = packages[name]
        files = license_files(package) or upstream_files(package)
        if not files:
            missing.append(f"{name}-{package['version']}")
            continue
        destination = output / f"{name}-{package['version']}"
        destination.mkdir(exist_ok=True)
        records = []
        for source in files:
            target = destination / source.name
            shutil.copyfile(source, target)
            records.append({
                "file": target.relative_to(output.parent).as_posix(),
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            })
        entries.append({
            "name": name,
            "version": package["version"],
            "license": package.get("license"),
            "source": package.get("source"),
            "repository": package.get("repository"),
            "files": records,
        })
    if missing:
        raise ValueError("missing license/notice texts: " + ", ".join(missing))
    manifest = {
        "schema": "rillml-runtime-licenses-v1",
        "release_crate": "rill-runtime",
        "release_features": ["wasm"],
        "package_count": len(entries),
        "packages": entries,
    }
    (output / "licenses.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, help="existing cargo metadata JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.metadata:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    else:
        result = subprocess.run(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        metadata = json.loads(result.stdout)
    manifest = collect(metadata, args.output.resolve())
    print(f"Collected license notices for {manifest['package_count']} runtime dependencies")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f"license collection failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
