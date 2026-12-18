#!/usr/bin/env python3
"""Summarize the four init/update validation cells.

Reads the run reports produced by `run_formal.sh validate` and reports, per
cell, the cold-start block, the steady-state block, the worst block, the
recovery after the worst block and the worst family. Values are normalized
utilities averaged over seeds and families; no seed filtering is applied.
"""

import argparse
import json
from pathlib import Path

CELLS = {
    "random_online": ("validation", "online"),
    "pretrained_online": ("validation-online", "online"),
    "pretrained_frozen": ("validation-frozen", "frozen"),
    "random_frozen": ("validation-random-frozen", "frozen"),
}
CANDIDATE = "tiny_mlp_residual"


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def load_cell(root: Path, directory: str, candidate: str):
    runs = sorted((root / directory).glob(f"{candidate}-*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in runs]


def profile(reports):
    seed_blocks, family_scores = [], {}
    for report in reports:
        families = report.get("families") or []
        blocks = []
        for family in families:
            values = family.get("blocks") or []
            if values:
                family_scores.setdefault(family["family"], []).append(mean(values))
        length = max((len(f.get("blocks") or []) for f in families), default=0)
        for index in range(length):
            column = [
                f["blocks"][index]
                for f in families
                if len(f.get("blocks") or []) > index
            ]
            blocks.append(mean(column))
        if blocks:
            seed_blocks.append(blocks)
    if not seed_blocks:
        return None
    length = min(len(blocks) for blocks in seed_blocks)
    averaged = [mean(blocks[index] for blocks in seed_blocks) for index in range(length)]
    worst_index = min(range(length), key=lambda index: averaged[index])
    recovery = mean(averaged[worst_index + 1 :]) if worst_index + 1 < length else None
    family_means = {name: mean(values) for name, values in family_scores.items()}
    worst_family = min(family_means, key=family_means.get) if family_means else None
    return {
        "runs": len(seed_blocks),
        "blocks": length,
        "cold_start": averaged[0],
        "steady_state": averaged[-1],
        "worst_block": averaged[worst_index],
        "worst_block_index": worst_index,
        "recovery_after_worst": recovery,
        "worst_family": worst_family,
        "worst_family_score": family_means.get(worst_family) if worst_family else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.artifacts)
    payload = {"schema": "rillml-intelligence-validation-cells-v1", "cells": {}}
    for name, (directory, regime) in CELLS.items():
        reports = load_cell(root, directory, CANDIDATE)
        summary = profile(reports)
        if summary:
            summary["regime"] = regime
            payload["cells"][name] = summary
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("cells:", ", ".join(sorted(payload["cells"])) or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
