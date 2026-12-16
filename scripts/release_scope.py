#!/usr/bin/env python3
"""Generate and verify the frozen release file scope for PREPARE/PUBLISH.

This is intentionally limited to facts already declared in the release plan,
platform support registry and workflow. It does not assert that evidence gates
passed; it freezes the exact file paths the release is allowed to contain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def release_files(version: str, crates: list[str], targets: list[dict]) -> list[dict]:
    """Return every expected PREPARED file, including non-Stable OHOS assets."""
    files: list[dict] = []

    def add(path: str, asset_id: str, *, github_release: bool) -> None:
        files.append({
            "path": path,
            "asset_id": asset_id,
            "github_release": github_release,
        })

    for crate in crates:
        add(f"crates/{crate}-{version}.crate", f"crate:{crate}", github_release=False)
    for target in targets:
        suffix = target["asset_suffix"]
        triple = target["triple"]
        add(
            f"rill-runtime-{version}-{suffix}",
            f"runtime:{triple}",
            github_release=True,
        )
    add(f"example-default-{version}.rillpack", "model:example-default", github_release=True)
    add(f"echo-handler-{version}.rillhandler", "handler:echo-handler", github_release=True)
    add("stable-index.json", "index:stable", github_release=True)
    add("ohos-index.json", "index:ohos", github_release=True)
    add(f"rill-ml-{version}.cdx.json", "sbom:cyclonedx", github_release=True)
    add(f"rill-ml-{version}.spdx.json", "sbom:spdx", github_release=True)
    add(
        f"rill-runtime-{version}-licenses.tar.gz",
        "licenses:runtime",
        github_release=True,
    )
    add(
        f"rill-runtime-{version}-macos-aarch64.unsigned.json",
        "metadata:macos-unsigned",
        github_release=True,
    )
    paths = [item["path"] for item in files]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate release file path")
    return files


def generate(version: str) -> dict:
    plan = tomllib.loads((ROOT / "release-plan.toml").read_text(encoding="utf-8"))
    platforms = tomllib.loads((ROOT / "platform-support.toml").read_text(encoding="utf-8"))
    stable = plan["stable"]
    if stable["version"] != version:
        raise ValueError(f"release-plan version {stable['version']} != {version}")
    targets = []
    for target in platforms["target"]:
        # OHOS is not a Stable runtime, but published_asset=true means the
        # release workflow actually builds and uploads it. Excluding it here
        # would let the technical manifest and public upload drift from the
        # independently frozen v9.1 scope.
        if not (target.get("release_asset") or target.get("published_asset")):
            continue
        targets.append({
            "triple": target["triple"],
            "asset_suffix": target["asset_suffix"],
            "runtime_features": target.get("runtime_features", "default"),
            "source_gate": target["source_gate"],
            "post_release_gate": target["post_release_gate"],
            "stable_runtime": bool(target.get("release_asset")),
            "published_asset": bool(target.get("published_asset") or target.get("release_asset")),
        })
    return {
        "schema": "rillml-release-scope-v1",
        "version": version,
        "status": "FROZEN",
        "stable_crates": stable["crates"],
        "adaptive": {"decision": "EXCLUDE_ALL_UNPUBLISHED_ADAPTIVE", "default": None},
        "zig": {
            "production_pack_impl": "rust",
            "full_cli": "rill-pack",
            "zig_tool": "rill-pack-zig",
            "public_binary_assets": False,
            "reason": "Zig is source-built and parity-verified; no separate public Zig upload step exists in the release workflow.",
        },
        "runtime_targets": targets,
        "release_files": release_files(version, stable["crates"], targets),
        "model_handler_assets": ["models/example-default", "handlers/echo-handler"],
        "release_indexes": ["stable-index.json", "ohos-index.json"],
        "macos_runtime_signing": "unsigned_not_notarized_frozen_policy",
        "channels": {
            "required": ["crates.io", "github-releases", "stable-index"],
            "not_applicable_for_this_stable_tag": [
                {"id": "python", "reason": "Preview version differs from Stable tag; workflow skips PyPI"},
                {"id": "wasm-npm", "reason": "Preview version differs from Stable tag; workflow skips npm"},
            ],
            "conditional": ["openwrt-feed-notification"],
        },
        "excluded": [
            "rill-intelligence and unpublished adaptive runtime entries",
            "new neural model weights and training claims",
            "research artifacts, private data, release tooling caches and Zig public binaries",
        ],
    }


def verify_prepared_files(scope: dict, root: Path, manifest_path: Path | None = None) -> None:
    """Require every frozen file and, when supplied, its manifest coverage."""
    expected = {item["path"]: item for item in scope["release_files"]}
    if len(expected) != len(scope["release_files"]):
        raise ValueError("duplicate path in generated release_files")
    for relative in expected:
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or empty frozen release file: {relative}")
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assets = manifest.get("assets")
        if not isinstance(assets, list):
            raise ValueError("PREPARED_ASSETS has no assets list")
        bound = {item.get("path") for item in assets if isinstance(item, dict)}
        missing = sorted(set(expected) - bound)
        if missing:
            raise ValueError(f"PREPARED_ASSETS lacks frozen files: {', '.join(missing)}")
        extra_bound = sorted(bound - set(expected))
        if extra_bound:
            raise ValueError(f"PREPARED_ASSETS contains non-release files: {', '.join(extra_bound)}")
    # The staging root may additionally contain the technical manifest and
    # the checked-in scope copy; it must not contain stray build intermediates.
    allowed_files = set(expected) | {"PREPARED_ASSETS.json", "scope/release-scope.json"}
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    extra_files = sorted(actual_files - allowed_files)
    if extra_files:
        raise ValueError(f"unexpected files in prepared staging root: {', '.join(extra_files)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-prepared", type=Path, metavar="ROOT")
    parser.add_argument("--prepared-manifest", type=Path)
    parser.add_argument("--github-upload-list", action="store_true")
    args = parser.parse_args()
    scope = generate(args.version)
    args.output.write_text(json.dumps(scope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.verify_prepared is not None:
        verify_prepared_files(scope, args.verify_prepared, args.prepared_manifest)
    if args.github_upload_list:
        for item in scope["release_files"]:
            if item["github_release"]:
                if "/" in item["path"]:
                    raise ValueError("GitHub Release upload paths must be flat")
                print(item["path"])
        print(hashlib.sha256(args.output.read_bytes()).hexdigest(), file=sys.stderr)
    else:
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
