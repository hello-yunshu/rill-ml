#!/usr/bin/env python3
"""Compute no-probe Python reference baselines for the frozen v6 episodes.

These are evaluator reference policies, not Rust candidates and not independent
learning evidence.  The input manifest is verified before running them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83-noprobe"))
    parser.add_argument("--pack", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83/pack/RillML_1.9_Intelligence_Expansion_Pack_v8.3"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    tools = args.pack.resolve() / "baseline_v71/tools"
    sys.path.insert(0, str(tools))
    import corpus_v4 as c  # noqa: PLC0415
    import evaluation_v6 as data  # noqa: PLC0415
    import episodes_v5 as ep  # noqa: PLC0415
    import online_v6 as online  # noqa: PLC0415

    completion_paths = sorted((root / "registry").glob("holdout-complete*.json"))
    require(completion_paths, "holdout is not complete")
    completion = json.loads(completion_paths[-1].read_text())
    manifest_path = Path(completion["manifest"])
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_sha != completion["manifest_sha256"]:
        raise ValueError("holdout manifest changed")
    rows, manifest = data.verify_input(
        manifest_path.parent / "episodes.jsonl", manifest_path, "episodes")
    seeds = manifest["seed_domains"]["episodes"]
    groups = {}
    for row in rows:
        groups.setdefault(row["episode_id"], []).append(row)
    if len(groups) != len(seeds) * len(ep.KINDS):
        raise ValueError("episode count mismatch")

    constructors = {
        "fixed": online.FixedBaseline,
        "recovery_ewma": online.RecoveryBaseline,
        "recovery_context": lambda: online.RecoveryBaseline(True),
        "ewma_no_probe": online.RecoveryBaseline,
    }
    output_rows = {}
    for episode_id, episode_rows in sorted(groups.items()):
        ep.validate_episode(episode_rows)
        output_rows[episode_id] = {}
        for name, constructor in constructors.items():
            report = online.run(episode_rows, constructor(), mode="reference",
                                allow_probes=False)
            if report["probes"] != 0 or report["probe_cap"] != 0:
                raise ValueError(f"{episode_id}/{name}: reference used a probe")
            report.pop("trace", None)
            report.pop("receipts", None)
            output_rows[episode_id][name] = report

    output = args.output or root / "reports/holdout/reference-no-probe.json"
    if output.exists():
        raise ValueError(f"output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rillml-v6-noprobe-reference-baselines-v1",
        "qualification": "Python reference policies only; not Rust product evidence",
        "allow_probes": False,
        "manifest_sha256": manifest_sha,
        "episodes": len(output_rows),
        "reports": output_rows,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "episodes": len(output_rows),
                      "manifest_sha256": manifest_sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
