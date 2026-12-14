#!/usr/bin/env python3
"""Archive portable no-probe evidence into research-artifacts/v83-intelligence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FILES = (
    "protocol.json",
    "registry/track.json",
    "registry/v6-freeze.json",
    "registry/freeze-binding.json",
    "registry/validation-seed-binding.json",
    "registry/validation-complete-attempt2.json",
    "registry/holdout-complete.json",
    "reports/validation/summary.json",
    "reports/holdout/summary.json",
    "reports/holdout/gates.json",
    "reports/holdout/reference-no-probe.json",
    "reports/execution-attempts.json",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83-noprobe"))
    parser.add_argument("--output", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/rill-ml/research-artifacts/v83-intelligence/noprobe-v6"))
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    index = {"schema": "rillml-v6-noprobe-archive-v1", "files": {}}
    for relative in FILES:
        source = root / relative
        if not source.is_file():
            raise SystemExit(f"required evidence missing: {source}")
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        index["files"][relative] = {
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
    extra_patterns = (
        "reports/validation/legacy-aggregate/*.json",
        "registry/validation-binding*.json",
        "registry/v6-registry.json",
        "logs/validation-legacy/*.log",
    )
    sources = []
    for pattern in extra_patterns:
        sources.extend(root.glob(pattern))
    for source in sorted(set(sources)):
        relative = str(source.relative_to(root))
        target = out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        index["files"][relative] = {
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
    (out / "SHA256SUMS.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "files": len(index["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
