#!/usr/bin/env python3
"""Host-provided synthetic 32-dimensional embedding -> canonical v4 projection.

This is an adapter example, not a neural encoder. The first 12 values are the
public routing-v4 base features and values 12..32 are deterministic synthetic
host context. The projected 24 values contain the required interaction terms;
the Runtime never sees the raw 32-dimensional host vector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from rillml_client import RillAdaptiveClient, outcome_reward

RAW_DIMENSIONS = 32
PROJECTION_ID = "synthetic-host-32-to-routing-v4-24-v1"


def projection_bytes() -> bytes:
    """Stable identity of this exact host projection, not of an ML model."""
    return PROJECTION_ID.encode("utf-8")


def projection_hash() -> str:
    return hashlib.sha256(projection_bytes()).hexdigest()


def project(raw: Sequence[float]) -> list[float]:
    if len(raw) != RAW_DIMENSIONS:
        raise ValueError(f"expected {RAW_DIMENSIONS} raw host values, got {len(raw)}")
    if any(type(x) not in (int, float) or not 0.0 <= x <= 1.0 for x in raw):
        raise ValueError("raw host values must be finite normalized numbers in [0,1]")
    base = [float(x) for x in raw[:12]]
    # Synthetic host context may modulate complexity and task type. This is
    # deliberately simple and inspectable; no learned projection is implied.
    base[0] = min(1.0, max(0.0, 0.85 * base[0] + 0.15 * raw[12]))
    base[4] = min(1.0, max(0.0, 0.85 * base[4] + 0.15 * raw[13]))
    d, q, _cb, _lb, t, cw, lw = base[:7]
    a, s, c, l, r = base[7:12]
    interactions = [
        d * a,
        t * s,
        cw * c,
        lw * l,
        q * a,
        a * r,
        t * a,
        t * s * r,
        d * r,
        q * s,
        d * s,
        a * a,
    ]
    return base + interactions


def project_view(raw_view: Mapping[str, Any]) -> dict[str, Any]:
    scenario = raw_view.get("scenario_id", raw_view.get("scenarioId"))
    candidates = raw_view.get("candidates")
    if not isinstance(scenario, str) or not isinstance(candidates, list):
        raise ValueError("raw view needs scenario_id and candidates")
    projected = []
    for candidate in candidates:
        raw = candidate.get("raw_embedding")
        if raw is None:
            raw = candidate.get("features")
        projected.append({
            "id": candidate["id"],
            "allowed": bool(candidate["allowed"]),
            "features": project(raw),
        })
    return {"scenario_id": scenario, "candidates": projected}


def _demo_raw_view() -> dict[str, Any]:
    # Base v4 values for two abstract candidates plus 20 synthetic context
    # values. Candidate b changes only advertised cost/latency proxies.
    a = [0.40, 0.82, 1.0, 0.90, 0.68, 0.20, 0.24, 0.78, 0.50, 0.18, 0.22, 0.93]
    b = [0.55, 0.76, 0.8, 0.85, 0.62, 0.30, 0.28, 0.86, 0.42, 0.24, 0.26, 0.90]
    context = [((i * 37) % 101) / 100.0 for i in range(20)]
    return {
        "scenario_id": "synthetic-host-projection-demo",
        "candidates": [
            {"id": "candidate-a", "allowed": True, "raw_embedding": a + context},
            {"id": "candidate-b", "allowed": True, "raw_embedding": b + context},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--model-trust-key", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--raw-view", help="optional JSON file containing raw 32-D candidates")
    args = parser.parse_args()

    raw_view = json.loads(Path(args.raw_view).read_text()) if args.raw_view else _demo_raw_view()
    projected = project_view(raw_view)
    argv = [
        args.binary,
        "--model", args.model,
        "--model-trust-key", args.model_trust_key,
        "--configuration", args.configuration,
    ]
    state = Path(args.state)
    if state.exists():
        raise SystemExit("use a fresh state path for the cold projection demo")
    with RillAdaptiveClient(
        argv,
        state=state,
        client_name="synthetic-host-encoder",
        partition="projection-demo",
        logical_clock=True,
        timeout=30,
    ) as runtime:
        initial = runtime.inspect()
        decision = runtime.decide(projected, now_ms=0, probe_allowed=False, request_id="projection-decide")
        if decision["decision_id"] is None:
            raise RuntimeError("demo unexpectedly deferred; choose a valid positive-utility fixture")
        action = decision["action_id"]
        selected = next(c for c in projected["candidates"] if c["id"] == action)
        # The simulated host outcome is derived from the projected advertised
        # values solely for this smoke test. It is not a real model/tool result.
        f = selected["features"]
        outcome = {
            "quality": f[1],
            "actual_cost": f[9],
            "actual_latency": f[10],
            "sla_timeout": f[10] > f[3],
        }
        reward = outcome_reward(outcome, f)
        receipt = runtime.feedback(
            decision["decision_id"], action, reward,
            now_ms=10, outcome=outcome, request_id="projection-feedback",
        )
        restart = runtime.restart()
        after = runtime.inspect()

    report = {
        "schema": "rillml-host-projection-example-v1",
        "qualification": "SYNTHETIC_HOST_ADAPTER_ONLY: no neural encoder or real embedding service",
        "rawDimensions": RAW_DIMENSIONS,
        "projectedDimensions": 24,
        "encoderId": "synthetic-host-32",
        "encoderVersion": "1",
        "projectionId": PROJECTION_ID,
        "projectionSha256": projection_hash(),
        "initial": initial,
        "decision": decision,
        "feedback": receipt,
        "restart": restart,
        "after": after,
        "rawViewDigest": hashlib.sha256(json.dumps(raw_view, sort_keys=True).encode()).hexdigest(),
        "projectedView": projected,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "projectionSha256": projection_hash(),
        "action": action,
        "learningUpdates": after["learning_updates"],
        "stateRevision": after["state_revision"],
        "restart": restart["status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
