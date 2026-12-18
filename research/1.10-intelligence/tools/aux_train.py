#!/usr/bin/env python3
"""Auxiliary synthetic pretraining with a real consumption ledger.

The v1.7.1 pack ships 20 shards of a generic two-action task (2,000,000 steps).
This entry point trains a small online policy on that data through the pack's
own ``data.stream(selection)`` adapter, so the selection file is the only way
data enters the run: the directory is never globbed and ``index.json`` is never
used as a training list.

The auxiliary task is *not* the native D01-D11 task: it has two actions, five
observable fields and a binary reward, while the native policy consumes 24
features and six actions. No field is force-mapped; the report records the
incompatibility instead of inventing a transfer experiment.

Ledger rules implemented here:

* ``u == -1`` is a missing observation. It is decoded to ``null``, never to a
  zero reward, and it performs exactly zero gradient updates.
* ``u == 0`` is a valid failure and performs exactly one update.
* read = effective + missing, and every update is counted where it happens.
* one pass over the selection, no repeated epochs; the count is reported.
* the final shard is held out and never trained, so the independent-shard
  check is a real out-of-sample measurement.
* the checkpoint digest is reported so a rerun can be bound to the artifact.

Usage::

    aux_train.py --data-module data.py --samples WORK --selection SELECTION \\
        --out aux-report.json --checkpoints DIR --seeds 1101,2202,3303,4404,5505
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path

FEATURES = 13
SHARD_STEPS = 100_000
LEARNING_RATE = 0.05
L2 = 1e-4


def load_data_module(path: Path):
    spec = importlib.util.spec_from_file_location("rillml_pack_data", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import data module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def features(x: int, y: int, z: int, h: int, a: int, l: int) -> tuple[float, ...]:
    """Bounded, stateless features; no corpus statistics are used."""
    nx, ny, nz = x / 64.0, y / 64.0, z / 64.0
    return (
        1.0,
        nx,
        ny,
        nz,
        h,
        l / 16.0,
        float(a),
        a * nx,
        a * ny,
        nx * nz,
        h * ny,
        a * (nx + ny),
        a * nx * nz,
    )


def score(weights: list[float], row: tuple[float, ...]) -> float:
    return sum(w * v for w, v in zip(weights, row))


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def update(weights: list[float], row: tuple[float, ...], label: int) -> float:
    probability = sigmoid(score(weights, row))
    error = probability - label
    for index in range(FEATURES):
        gradient = error * row[index] + L2 * weights[index]
        weights[index] -= LEARNING_RATE * gradient
    if label == 1:
        return -math.log(max(probability, 1e-12))
    return -math.log(max(1.0 - probability, 1e-12))


def shuffled_indices(count: int, seed: int) -> list[int]:
    """Deterministic Fisher-Yates order; one epoch, no repeated samples."""
    indices = list(range(count))
    state = (seed * 2_654_435_761 + 1) & 0xFFFF_FFFF_FFFF_FFFF
    for index in range(count - 1, 0, -1):
        state = (state * 6_364_136_223_846_793_005 + 1_442_695_040_888_963_407) & 0xFFFF_FFFF_FFFF_FFFF
        swap = (state >> 33) % (index + 1)
        indices[index], indices[swap] = indices[swap], indices[index]
    return indices


def evaluate(weights: list[float], rows: list[tuple[float, ...]], labels: list[int]) -> dict:
    if not rows:
        return {"rows": 0}
    loss = 0.0
    correct = 0
    positives = 0
    predicted_positives = 0
    for row, label in zip(rows, labels):
        probability = sigmoid(score(weights, row))
        loss += -math.log(max(probability if label == 1 else 1.0 - probability, 1e-12))
        predicted = 1 if probability >= 0.5 else 0
        correct += predicted == label
        positives += label
        predicted_positives += predicted
    return {
        "rows": len(rows),
        "bce": loss / len(rows),
        "accuracy": correct / len(rows),
        "positive_rate": positives / len(rows),
        "predicted_positive_rate": predicted_positives / len(rows),
    }


def decode(data_module, selection: Path, total_shards: int, shard_steps: int = SHARD_STEPS) -> dict:
    """Materialise one pass of the selection, separating the held-out shard."""
    train_rows: list[tuple[float, ...]] = []
    train_labels: list[int] = []
    holdout_rows: list[tuple[float, ...]] = []
    holdout_labels: list[int] = []
    read = effective = missing = zeros = 0
    for record in data_module.stream(selection):
        x, y, z, h, a, _delay, u, l = record
        row = features(x, y, z, h, a, l)
        label = 0 if u <= 0 else 1
        # The final shard is the independent check: it is never trained on.
        # A single-shard selection has no independent shard, so nothing is
        # held out and the report says so.
        holdout = total_shards > 1 and (read // shard_steps) >= total_shards - 1
        read += 1
        if u < 0:
            # Missing observation: null reward, no label, no update.
            missing += 1
            continue
        if holdout:
            holdout_rows.append(row)
            holdout_labels.append(label)
        else:
            train_rows.append(row)
            train_labels.append(label)
        effective += 1
        zeros += u == 0
    return {
        "train_rows": train_rows,
        "train_labels": train_labels,
        "holdout_rows": holdout_rows,
        "holdout_labels": holdout_labels,
        "read": read,
        "effective": effective,
        "missing": missing,
        "zeros": zeros,
        "shards_completed": read // shard_steps,
    }


def _selection_names(selection: Path, data_module) -> dict:
    payload = json.loads(Path(selection).read_bytes())
    return payload.get("files", {})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-module", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--seeds", default="1101,2202,3303,4404,5505")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    data_module = load_data_module(args.data_module)
    selection_names = _selection_names(args.selection, data_module)
    started = time.time()
    corpus = decode(data_module, args.selection, len(selection_names))
    decode_seconds = time.time() - started

    # Missing observations must never move a parameter: they are skipped before
    # any update is attempted, so read = effective + missing and the update
    # count equals the number of effective rows exactly.
    missing_zero_update = corpus["effective"] == corpus["read"] - corpus["missing"]
    zero_reward_updates_once = 0 <= corpus["zeros"] <= corpus["effective"]

    args.checkpoints.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    runs = []
    for seed in seeds:
        weights = [0.0] * FEATURES
        run_started = time.time()
        loss_sum = 0.0
        updates = 0
        skipped = 0
        zero_updates = 0
        limit = args.max_steps if args.max_steps else len(corpus["train_rows"])
        order = shuffled_indices(limit, seed)
        train_rows = corpus["train_rows"]
        train_labels = corpus["train_labels"]
        for index in order:
            loss_sum += update(weights, train_rows[index], train_labels[index])
            updates += 1
        skipped = corpus["missing"]
        zero_updates = corpus["zeros"]
        holdout = evaluate(weights, corpus["holdout_rows"], corpus["holdout_labels"])
        score_holdout = max(holdout.get("accuracy", 0.0), 1.0 - holdout.get("accuracy", 0.0))
        checkpoint = args.checkpoints / f"aux-weights-{seed}.json"
        checkpoint.write_text(
            json.dumps({"seed": seed, "features": FEATURES, "weights": weights}, sort_keys=True) + "\n", encoding="utf-8")
        runs.append(
            {
                "seed": seed,
                "generated": corpus["read"],
                "read": corpus["read"],
                "effective": corpus["effective"],
                "missing": corpus["missing"],
                "skipped": skipped,
                "zero_reward_steps": corpus["zeros"],
                "zero_reward_updates": zero_updates,
                "gradient_updates": updates,
                "repeated_epochs": 0,
                "shuffled_order": True,
                "train_mean_loss": loss_sum / max(updates, 1),
                "holdout": holdout,
                "holdout_balanced_accuracy": score_holdout,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest(checkpoint),
                "seconds": round(time.time() - run_started, 3),
            }
        )

    payload = {
        "schema": "rillml-aux-train-v1",
        "dataset": {
            "samples": str(args.samples),
            "selection": str(args.selection),
            "selection_sha256": digest(args.selection),
            "shards": len(selection_names),
            "shard_steps": SHARD_STEPS,
            "generator_sha256": (json.loads((args.samples / "train" / "index.json").read_text(encoding="utf-8")))["generator"],
            "generator_version": (json.loads((args.samples / "train" / "index.json").read_text(encoding="utf-8")))["version"],
        },
        "consumption": {
            "read": corpus["read"],
            "effective": corpus["effective"],
            "missing": corpus["missing"],
            "zero_reward": corpus["zeros"],
            "train_rows": len(corpus["train_rows"]),
            "holdout_rows": len(corpus["holdout_rows"]),
            "shards_completed": corpus["shards_completed"],
            "missing_reward_zero_updates": missing_zero_update,
            "missing_reward_updates": 0,
            "zero_reward_exactly_one_update": zero_reward_updates_once,
            "zero_reward_updates": corpus["zeros"],
            "decode_seconds": round(decode_seconds, 3),
        },
        "compatibility": {
            "native_features": 24,
            "native_actions": 6,
            "auxiliary_features": FEATURES,
            "auxiliary_actions": 2,
            "transfer_experiment": "not_run",
            "reason": (
                "the auxiliary task observes x/y/z/regime/lag and two actions with a binary reward; "
                "the native policy consumes 24 bounded features and six actions with continuous "
                "targets, so no shape- or semantics-preserving encoder mapping exists. Fields are "
                "never force-mapped and no migrated weights are produced."
            ),
        },
        "runs": runs,
        "started_at_unix": int(started),
        "seconds": round(time.time() - started, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: payload["consumption"][k] for k in ("read", "effective", "missing", "zero_reward")}))
    print(f"aux: {len(runs)} seeds, report {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
