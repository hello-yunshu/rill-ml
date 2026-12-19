#!/usr/bin/env python3
"""Verify immutable release files against an already-verified signed index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from platform_support import load_platforms


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    envelope = json.loads(args.index.read_text(encoding="utf-8"))
    expected = {
        PurePosixPath(urlparse(item["url"]).path).name: item
        for item in envelope["payload"]["artifacts"]
        if item["version"] == args.version
    }
    local = {
        path.name: path
        for pattern in ("rill-runtime-*", "*.rillpack", "*.rillhandler")
        for path in args.release_dir.glob(pattern)
        if path.is_file()
    }
    missing = sorted(set(expected) - set(local))
    # The current model can be absent from this version's index when an older
    # model supersedes it; it is still verified separately by rill-pack. No
    # Runtime binaries are allowed to bypass the Stable selection index only
    # when the machine-readable registry explicitly marks them as a published
    # non-Stable release surface. The macOS aarch64 unsigned sidecar is
    # publication metadata for the runtime asset, not a signed-index artifact.
    allowed_unindexed = {
        f"example-default-{args.version}.rillpack",
        f"rill-runtime-{args.version}-licenses.tar.gz",
        f"rill-runtime-{args.version}-macos-aarch64.unsigned.json",
    }
    root = Path(__file__).resolve().parents[1]
    for entry in load_platforms(root):
        if entry.get("published_asset"):
            allowed_unindexed.add(
                f"rill-runtime-{args.version}-{entry['asset_suffix']}"
            )
    unexpected = sorted(
        name for name in set(local) - set(expected) if name not in allowed_unindexed
    )
    if not expected or missing or unexpected:
        raise SystemExit(
            f"release asset set differs from signed index; "
            f"missing={missing}, unexpected={unexpected}"
        )

    for name, path in local.items():
        item = expected.get(name)
        if item is None:
            # The version's example model can be superseded in the stable index;
            # rill-pack verifies its own signature separately before publication.
            continue
        if path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise SystemExit(f"{name} differs from the signed immutable asset")


if __name__ == "__main__":
    main()
