#!/usr/bin/env python3
"""Generate the frozen release scope consumed by PREPARE admission.

This is intentionally limited to facts already declared in the release plan,
platform support registry and workflow. It does not assert that evidence gates
passed; it freezes what the release is allowed to contain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def generate(version: str) -> dict:
    plan = tomllib.loads((ROOT / "release-plan.toml").read_text(encoding="utf-8"))
    platforms = tomllib.loads((ROOT / "platform-support.toml").read_text(encoding="utf-8"))
    stable = plan["stable"]
    if stable["version"] != version:
        raise ValueError(f"release-plan version {stable['version']} != {version}")
    targets = []
    for target in platforms["target"]:
        if not target.get("release_asset"):
            continue
        targets.append({
            "triple": target["triple"],
            "asset_suffix": target["asset_suffix"],
            "runtime_features": target.get("runtime_features", "default"),
            "source_gate": target["source_gate"],
            "post_release_gate": target["post_release_gate"],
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
        "model_handler_assets": ["models/example-default", "handlers/echo-handler"],
        "release_indexes": ["stable-index.json", "ohos-index.json"],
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scope = generate(args.version)
    args.output.write_text(json.dumps(scope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
