#!/usr/bin/env python3
"""S1 strongRecovery parity and Rust-risk attribution, using real processes.

Neutral lane: visible-cost/latency outcomes make the existing Rust risk module
zero-valued. Python ``intelligence_eval.Reference`` and Rust ``strongRecovery``
then receive the same views, logical clock, host probe permission, delays,
missing outcomes and restarts. Action/mode plus EWMA/last-seen state are compared.

Risk lane: the same rewards are paired with adverse outcomes. Rust retains its
existing risk penalty/hard block; Python remains no-risk. This lane explains
differences; it is not an exact-parity target and does not disable safety.

Public lane: a few short development episodes only (default one per prefix,
first 48 steps). This is not the 90-episode evaluation or a qualification run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
PACK = Path("/Users/yunshu/Documents/GitHub/.rillml-v83/pack/RillML_1.9_Intelligence_Expansion_Pack_v8.3")
EVIDENCE = Path("/Users/yunshu/Documents/GitHub/.rillml-v83/evidence/s1")
SCHEMA = "rillml-v83-recovery-parity-v2"
FEATURE_SCHEMA = "dcf478173586d855e2cf1b467dc4742e4cbf1def5ce087cbc41cdca02535b2f4"
IDS = ("a", "b", "c")
PROFILES = {
    "fast": (100, 1_600, 1_600, 5_000),
    "agent": (10_000, 60_000, 300_000, 300_000),
    "long": (120_000, 900_000, 3_600_000, 3_600_000),
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return sha(path.read_bytes())


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def features(ctx: list[float], p: list[float]) -> list[float]:
    d, q, _cb, _lb, t, cw, lw = ctx
    a, s, c, l, r = p
    values = [d * a, t * s, cw * c, lw * l, q * a, a * r,
              t * a, t * s * r, d * r, q * s, d * s, a * a]
    return [*ctx, *p, *[round(x, 8) for x in values]]


def cand(aid: str, variant: int = 0, allowed: bool = True) -> dict[str, Any]:
    contexts = [
        [0.30, 0.80, 1.0, 1.0, 0.30, 0.20, 0.20],
        [0.72, 0.80, 1.0, 1.0, 0.76, 0.20, 0.20],
        [0.72, 0.80, 1.0, 1.0, 0.24, 0.20, 0.20],
        [0.28, 0.80, 1.0, 1.0, 0.74, 0.20, 0.20],
    ]
    profiles = {
        "a": [0.80, 0.50, 0.20, 0.20, 0.90],
        "b": [0.62, 0.70, 0.40, 0.40, 0.86],
        "c": [0.92, 0.88, 0.72, 0.72, 0.94],
    }
    return {"id": aid, "allowed": allowed,
            "features": features(contexts[variant % 4], profiles[aid])}


def neutral_outcome(aid: str, variant: int, adverse: bool) -> dict[str, Any]:
    action = cand(aid, variant)
    f = action["features"]
    return {
        "quality": 0.8,
        "actual_cost": min(1.0, f[9] + (0.5 if adverse else 0.0)),
        "actual_latency": min(1.5, f[10] + (0.8 if adverse else 0.0)),
        "sla_timeout": bool(adverse),
    }


def scenarios() -> dict[str, list[dict[str, Any]]]:
    def event(at: int, actions=("a", "b"), reward=0.35, **kw):
        return {"at": at, "actions": list(actions), "reward": reward, **kw}

    return {
        "tie": [
            event(0, ("a", "b", "c"), 0.4),
            event(100, ("a", "b", "c"), 0.4),
            event(1600, ("a", "b", "c"), -0.2),
            event(1700, ("a", "b", "c"), 0.4),
            event(3200, ("a", "b", "c"), 0.4),
        ],
        "probe_cadence": [
            event(i * 100, ("a", "b"), 0.35, permit=i % 16 == 0)
            for i in range(34)
        ],
        "probe_budget": [
            event(i * 100, ("a", "b"), -0.4, permit=True)
            for i in range(20)
        ],
        "missing": [
            event(0, reward=-0.4, missing=True),
            event(100, reward=-0.4, missing=True),
            event(1600, reward=0.4),
            event(3200, reward=0.4),
        ],
        "delayed": [
            event(0, reward=-0.5, delay=900),
            event(100, reward=0.5, delay=700),
            event(800, reward=0.2, delay=100),
            event(1000, reward=0.2),
            event(1700, reward=0.2),
            event(3400, reward=0.2),
        ],
        "out_of_order": [
            event(0, reward=0.8, delay=1200),
            event(100, reward=-0.6, delay=100),
            event(300, reward=-0.4),
            event(1400, reward=0.3),
            event(1800, reward=0.3),
        ],
        "restart": [
            event(0, reward=0.4),
            event(100, reward=-0.2),
            event(200, reward=0.3, delay=900),
            event(1000, reward=0.3, restart=True),
            event(1300, reward=0.3),
            event(3000, reward=0.3, restart=True),
        ],
        "context": [
            event(i * 100, ("a", "b"), 0.25 if i % 2 else -0.35,
                  variant=i % 4, permit=i % 16 == 0)
            for i in range(20)
        ],
        "mixed": [
            event(0, ("a", "b", "c"), 0.4),
            event(100, ("a", "b", "c"), -0.3, delay=800),
            event(900, ("a", "b"), 0.2),
            event(1600, ("a", "b", "c"), 0.2, restart=True),
            event(1700, ("b", "c"), -0.2, missing=True),
            event(3200, ("a", "b", "c"), 0.3),
            event(4800, ("a", "c"), 0.3, restart=True),
        ],
        "admission": [
            event(0, ("a", "b", "c"), 0.4, disallowed=("c",)),
            event(100, ("c",), 0.4),
            event(200, ("a", "c"), 0.4, disallowed=("a", "c")),
            event(1600, ("a", "b", "c"), 0.4, disallowed=("b",)),
        ],
        "risk_block": [
            event(i * 100, ("a", "b"), 0.35,
                  adverse_actions=("a",), permit=i % 16 == 0)
            for i in range(20)
        ],
    }


def learner_state(updates: int = 0) -> dict[str, Any]:
    return {
        "format_version": 1, "feature_count": 24,
        "model": {"format_version": 1, "model": {
            "feature_count": 24, "weights": [0.0] * 24, "intercept": 0.0,
            "optimizer": {"Sgd": {"feature_count": 24,
                "config": {"learning_rate": 0.05, "l2": 0.0},
                "samples_seen": updates}},
            "loss": {"Huber": {"delta": 1.0}}, "samples_seen": updates,
        }},
        "learning_updates": updates,
    }


class Assets:
    def __init__(self, root: Path, runtime: Path, context: bool,
                 temporal: str = "customV1", updates: int = 0):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.runtime = runtime
        self.seed = bytes([91] * 32).hex()
        self.env = dict(os.environ, RILL_PREVIEW_SIGNING_KEY_HEX=self.seed)
        self.context = context
        self.temporal = temporal
        self.updates = updates

    def make(self, name: str, step_ms: int, half: int, stale: int, ttl: int,
             initial: dict[str, Any] | None = None, mode: str = "strongRecovery"):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        state = initial if initial is not None else learner_state(self.updates)
        state_bytes = json.dumps(state, separators=(",", ":")).encode()
        state_path = directory / "initial-learner.json"
        state_path.write_bytes(state_bytes)
        config = {
            "featureCount": 24, "residualHeuristic": True,
            "learningMode": "adaptive", "valueMode": mode,
            "intelligence": ({"recoveryContext": self.context}
                             if mode == "strongRecovery" else None),
            "temporalProfile": self.temporal,
            "riskHalfLifeMs": half, "staleAfterMs": stale,
            "lateFeedbackBoost": 1.0, "ttlMs": ttl,
            "maxPending": 128, "maxRecords": 2048,
            "maxRequests": 8192, "requestRetention": 4096,
            "maxSnapshotBytes": 16 * 1024 * 1024,
            "maxFutureSkewMs": 250,
        }
        if self.temporal != "customV1":
            for key in ("riskHalfLifeMs", "staleAfterMs", "lateFeedbackBoost"):
                config.pop(key)
        if config["intelligence"] is None:
            del config["intelligence"]
        config_bytes = json.dumps(config, indent=2).encode() + b"\n"
        config_path = directory / "configuration.json"
        config_path.write_bytes(config_bytes)
        training_manifest_path = directory / "training-manifest.json"
        training_manifest_bytes = json.dumps({
            "schema": "rillml-v83-parity-diagnostic-training-provenance-v1",
            "note": "Synthetic parity diagnostic asset; not offline training evidence.",
            "name": name,
        }, sort_keys=True).encode() + b"\n"
        training_manifest_path.write_bytes(training_manifest_bytes)
        manifest = {
            "formatVersion": 1, "kind": "rillml-preview-model",
            "id": f"v83-{name}", "version": "1.9.0-rc.1",
            "minRuntimeVersion": "1.5.6", "publisherKeyId": "v83-parity-test",
            "capability": "rillml.preview.adaptive.decide.v1",
            "featureSchemaHash": FEATURE_SCHEMA, "featureCount": 24,
            "rewardSpec": "routing-utility-v4", "encoderId": "identity",
            "encoderVersion": "1", "projectionHash": "00" * 32,
            "modelStateSchema": 1, "modelStateSha256": sha(state_bytes),
            "trainingManifestSha256": sha(training_manifest_bytes),
            "configurationSha256": sha(config_bytes),
        }
        manifest_path = directory / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        pack = directory / "model.previewpack"
        signed = subprocess.run(
            [str(self.runtime), "sign-model", "--manifest", str(manifest_path),
             "--state", str(state_path),
             "--training-manifest", str(training_manifest_path),
             "--output", str(pack)],
            env=self.env, capture_output=True, text=True,
        )
        if signed.returncode:
            raise RuntimeError(signed.stderr)
        public = subprocess.run([str(self.runtime), "public-key"], env=self.env,
                                capture_output=True, text=True, check=True)
        return pack, config_path, f"v83-parity-test={public.stdout.strip()}"


class ParityAdapter:
    """Tool-local diagnostics opt-in; the frozen evaluator adapter is unchanged."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def decide(self, view, now_ms, probe_allowed):
        inner = self.inner
        if inner._decision_epoch is None:
            inner.inspect()
        sequence = inner._next_decide_sequence
        if sequence >= 2**64 - 1:
            raise ValueError("Decide request sequence exhausted")
        namespace = inner._decision_scope_namespace(inner.client_name, inner.partition)
        request_id = f"r-{inner._decision_epoch}-{sequence}-{namespace}"
        inner._next_decide_sequence = sequence + 1
        result = inner.call(
            "decide", request_id=request_id, view=inner._wire_view(view),
            now_ms=now_ms, probe_allowed=probe_allowed,
            include_policy_diagnostics=True,
        )
        expected = {"action_id", "decision_id", "state", "decision_mode", "policy"}
        if set(result) != expected:
            raise ValueError("parity decision receipt shape")
        result["state"] = inner._observe_evidence(inner._evidence(result["state"]))
        return result


class RustTrajectory:
    def __init__(self, adapter_cls, argv, work: Path):
        self.adapter = ParityAdapter(adapter_cls(argv, work, timeout=30))
        self.state_path = work / "runtime-state.json"
        self.last_decision = {}

    def inspect(self):
        return self.adapter.inspect()

    def restart(self):
        return self.adapter.restart()

    def decide(self, view, now, permit):
        receipt = self.adapter.decide(view, now, permit)
        if receipt["decision_id"]:
            self.last_decision[receipt["decision_id"]] = {
                "now": now, "action": receipt["action_id"],
                "features": next(a["features"] for a in view["candidates"]
                                 if a["id"] == receipt["action_id"]),
            }
        return receipt

    def feedback(self, item):
        return self.adapter.feedback(
            item["did"], item["aid"], item["reward"], item["due"],
            item["outcome"], outcome_time_ms=item["due"],
        )

    def snapshot(self) -> dict[str, Any]:
        return json.loads(self.state_path.read_text())

    def close(self):
        self.adapter.close()


class PythonTrajectory:
    def __init__(self, reference_cls, context: bool, half: int, stale: int):
        self.policy = reference_cls(context, half, stale)

    def inspect(self):
        return True

    def restart(self):
        return self.policy.restart()

    def decide(self, view, now, permit):
        return self.policy.decide(view, now, permit)

    def feedback(self, item):
        return self.policy.feedback(item["did"], item["aid"], item["reward"],
                                    item["due"], item["outcome"])


def run_pair(name: str, events: list[dict[str, Any]], rust: RustTrajectory,
             py: PythonTrajectory, context: bool, adverse: bool,
             reward_for: Callable[[dict[str, Any], str, int], float] | None = None,
             oracle_for: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
             steps_limit: int | None = None,
             risk_neutral: bool = True) -> dict[str, Any]:
    queues = {"rust": [], "python": []}
    traces = []
    counts = {"feedback": 0, "missing": 0, "restarts": 0,
              "pythonProbes": 0, "rustProbes": 0}
    max_steps = steps_limit if steps_limit is not None else len(events)

    def drain(side: str, now: int):
        queue = queues[side]
        queue.sort(key=lambda x: (x["due"], x["seq"]))
        while queue and queue[0]["due"] <= now:
            item = queue.pop(0)
            if side == "rust":
                receipt = rust.feedback(item)
                if receipt["observation_status"] != "committed":
                    raise AssertionError("observation not committed")
            else:
                if py.feedback(item) is not True:
                    raise AssertionError("reference feedback rejected")
            counts["feedback"] += 1

    def schedule(side: str, item: dict[str, Any]):
        queues[side].append(item)

    for index, event in enumerate(events[:max_steps]):
        now = event["at"]
        drain("rust", now)
        drain("python", now)
        if event.get("restart"):
            before = rust.inspect()
            ack = rust.restart()
            if ack["before"] != before or ack["after"] != before:
                raise AssertionError("Rust restart evidence changed")
            py.restart()
            counts["restarts"] += 1
        view = copy.deepcopy(event["view"]) if "view" in event else {
            "scenario_id": f"{name}-{index:03d}",
            "candidates": [
                cand(a, event.get("variant", 0),
                     allowed=a not in event.get("disallowed", ()))
                for a in event["actions"]
            ],
        }
        if "wire_candidates" in event:
            view["candidates"] = copy.deepcopy(event["wire_candidates"])
        if event.get("scenario_id"):
            view["scenario_id"] = event["scenario_id"]
        host_permit = bool(event.get("permit", index % 16 == 0))
        # The v6/v8 evaluator consumes at most 16 probes per 256 decision
        # steps before calling each policy. Apply the same external permission
        # independently after a risk-induced trajectory divergence.
        expected = py.decide(view, now, host_permit and counts["pythonProbes"] < 16)
        actual = rust.decide(view, now, host_permit and counts["rustProbes"] < 16)
        counts["pythonProbes"] += expected["decision_mode"] == "probe"
        counts["rustProbes"] += actual["decision_mode"] == "probe"
        permit = host_permit
        same = (expected["action_id"] == actual["action_id"]
                and expected["decision_mode"] == actual["decision_mode"])
        row = {
            "step": event.get("step", index), "nowMs": now, "permit": permit,
            "pythonAction": expected["action_id"], "pythonMode": expected["decision_mode"],
            "rustAction": actual["action_id"], "rustMode": actual["decision_mode"],
            "match": same,
            "rustDeferReason": actual.get("policy", {}).get("deferReason"),
            "rustRisk": [
                {"action": score["actionId"], "blocked": score["blocked"],
                 "penalty": score["riskPenalty"], "adjusted": score["riskAdjustedScore"],
                 "observations": score["observations"],
                 "effectiveObservations": score["effectiveObservations"]}
                for score in actual.get("policy", {}).get("scores", [])
            ],
        }
        traces.append(row)
        for side, decision in (("python", expected), ("rust", actual)):
            aid = decision["action_id"]
            if aid is None:
                continue
            if event.get("missing"):
                if side == "rust":
                    counts["missing"] += 1
                continue
            if oracle_for is not None:
                source_id = event["wire_to_original"][aid]
                oracle = oracle_for(event, source_id)
                reward = oracle["utility"]
                if risk_neutral:
                    # Preserve the oracle reward while removing only the
                    # independent risk penalty inputs. This is a synthetic
                    # counterfactual, not the episode's real outcome report.
                    f = next(a["features"] for a in view["candidates"] if a["id"] == aid)
                    outcome = {"quality": oracle["quality"],
                               "actual_cost": f[9], "actual_latency": f[10],
                               "sla_timeout": False}
                else:
                    outcome = {k: oracle[k] for k in
                               ("quality", "actual_cost", "actual_latency", "sla_timeout")}
            else:
                reward = (reward_for or (lambda e, a, i: e["reward"]))(event, aid, index)
                action_adverse = adverse and (
                    not event.get("adverse_actions")
                    or aid in event["adverse_actions"]
                )
                outcome = neutral_outcome(aid, event.get("variant", 0), action_adverse)
            did = actual["decision_id"] if side == "rust" else view["scenario_id"]
            if side == "python" and did != view["scenario_id"]:
                raise AssertionError("reference identity changed")
            schedule(side, {
                "due": now + int(event.get("delay", 0)), "seq": index,
                "did": did, "aid": aid, "reward": reward, "outcome": outcome,
            })
        # Reference pending is keyed by scenario ID; no aliasing is needed:
        # Python and Rust each keep their own decision identity.
        drain("rust", now)
        drain("python", now)
    drain("rust", 10**18)
    drain("python", 10**18)

    state = rust.snapshot()
    partition = state["partitions"][0][1]
    mismatches = [t for t in traces if not t["match"]]
    # State equality is meaningful only for identical selected trajectories.
    # After a risk-induced or tooling divergence, each side has different
    # pending/reward history, so report that separately rather than as an
    # EWMA implementation mismatch.
    value_diffs = compare_values(partition, py.policy, context) if not mismatches else []
    seen_diffs = compare_last_seen(partition, py.policy, context) if not mismatches else []
    risk_blocks = sum(1 for t in traces if t["rustMode"] == "defer"
                      and t["pythonAction"] is not None)
    first_divergence = next((t["step"] for t in traces if not t["match"]), None)
    root_cause = None
    if first_divergence is not None:
        first = next(t for t in traces if t["step"] == first_divergence)
        if first["rustDeferReason"] == "all_candidates_risk_blocked":
            root_cause = "hardRiskBlock"
        elif any(score["blocked"] for score in first["rustRisk"]):
            root_cause = "riskBlockedCandidateRemoved"
        elif any(score["penalty"] > 0 for score in first["rustRisk"]):
            root_cause = "riskPenaltyChangesScoreOrStalenessOrdering"
        else:
            root_cause = "divergentTrajectoryOrNonRiskSemantics"
    return {
        "steps": len(traces), "matched": len(traces) - len(mismatches),
        "mismatches": mismatches, "valueDiffs": value_diffs,
        "lastSeenDiffs": seen_diffs,
        "feedbackAccepted": counts["feedback"],
        "missingSelected": counts["missing"], "restarts": counts["restarts"],
        "riskAttributedDeferrals": risk_blocks if adverse else 0,
        "firstDivergenceStep": first_divergence,
        "firstDivergenceCause": root_cause,
        "divergenceNote": ("later mismatches may be downstream of different selected actions "
                           "and feedback histories; only the first divergence is a root-cause candidate"),
        "rustRecoveryUntil": partition.get("recoveryUntilDecision"),
        "rustProbes": partition.get("probesInWindow"),
        "trace": traces,
    }


def context_bits(f: list[float]) -> int:
    return (int(f[0] >= 0.5) << 1) | int(f[4] >= 0.5)


def compare_values(partition: dict[str, Any], reference, context: bool):
    # actionValues is a JSON map in the durable snapshot.
    actual = partition.get("actionValues", {})
    diffs = []
    expected = {}
    for key, mean in reference.means.items():
        if context:
            aid, hi, lo = key
            wire = f"{aid}\\u{(hi << 1) | lo}"
        else:
            aid = key
            wire = f"{aid}\\u0"
        expected[wire] = mean
    for wire, mean in expected.items():
        stat = actual.get(wire)
        if stat is None:
            diffs.append({"key": wire, "field": "missing", "python": mean})
        elif abs(stat["meanReward"] - mean) > 2e-12:
            diffs.append({"key": wire, "field": "mean", "python": mean,
                          "rust": stat["meanReward"]})
    for wire in actual.keys() - expected.keys():
        diffs.append({"key": wire, "field": "unexpectedRust",
                      "rust": actual[wire]["meanReward"]})
    return diffs


def compare_last_seen(partition: dict[str, Any], reference, context: bool):
    actual = partition.get("recoveryLastSeen", {})
    # The real CLI adds a fixed logical epoch to evaluator-relative time.
    epoch = 1_800_000_000_000
    expected = {}
    for key, last in reference.last.items():
        if context:
            aid, hi, lo = key
            wire = f"{aid}\\u{(hi << 1) | lo}"
        else:
            aid = key
            wire = f"{aid}\\u0"
        expected[wire] = last
    diffs = []
    for wire, at in expected.items():
        rust_at = actual.get(wire)
        relative = rust_at - epoch if isinstance(rust_at, int) and rust_at >= epoch else rust_at
        if relative != at:
            diffs.append({"key": wire, "python": at, "rust": relative,
                          "rustLogical": rust_at})
    for wire in actual.keys() - expected.keys():
        rust_at = actual[wire]
        diffs.append({"key": wire, "field": "unexpectedRust",
                      "rust": rust_at - epoch if rust_at >= epoch else rust_at})
    return diffs


def run_rust_only(name: str, events: list[dict[str, Any]], rust: RustTrajectory,
                  adverse: bool) -> dict[str, Any]:
    queue = []
    trace = []
    feedback = missing = 0

    def drain(now: int):
        nonlocal feedback
        queue.sort(key=lambda x: (x["due"], x["seq"]))
        while queue and queue[0]["due"] <= now:
            item = queue.pop(0)
            rust.feedback(item)
            feedback += 1

    for index, event in enumerate(events):
        now = event["at"]
        drain(now)
        if event.get("restart"):
            rust.restart()
        view = {
            "scenario_id": f"{name}-{index:03d}",
            "candidates": [cand(a, event.get("variant", 0),
                                allowed=a not in event.get("disallowed", ()))
                           for a in event["actions"]],
        }
        permit = bool(event.get("permit", index % 16 == 0))
        decision = rust.decide(view, now, permit)
        trace.append({"step": index, "action": decision["action_id"],
                      "mode": decision["decision_mode"]})
        aid = decision["action_id"]
        if aid is not None and not event.get("missing"):
            action_adverse = adverse and (
                not event.get("adverse_actions") or aid in event["adverse_actions"])
            queue.append({
                "due": now + int(event.get("delay", 0)), "seq": index,
                "did": decision["decision_id"], "aid": aid,
                "reward": event["reward"],
                "outcome": neutral_outcome(aid, event.get("variant", 0), action_adverse),
            })
        elif aid is not None:
            missing += 1
        drain(now)
    drain(10**18)
    return {
        "steps": len(trace),
        "executed": sum(t["action"] is not None for t in trace),
        "probes": sum(t["mode"] == "probe" for t in trace),
        "defers": sum(t["mode"] == "defer" for t in trace),
        "feedbackAccepted": feedback, "missingSelected": missing,
        "trace": trace,
    }


def run_public(pack: Path, prefix: str, per_kind: int, steps: int,
               assets: Assets, adapter_cls, reference_cls, work: Path,
               initial: dict[str, Any] | None, risk_neutral: bool = True):
    path = pack / "data" / f"episodes-{prefix}-public.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    groups = {}
    for row in rows:
        groups.setdefault(row["episode_id"], []).append(row)
    results = []
    work.mkdir(parents=True, exist_ok=True)
    for eid, episode_rows in list(groups.items())[:per_kind]:
        first = episode_rows[0]
        profile = ("agent" if first["kind"] == "time_agent"
                   else "long" if first["kind"] == "time_long" else "fast")
        step_ms, half, stale, ttl = PROFILES[profile]
        model, config, trust = assets.make(f"public-{profile}-{eid[-12:]}",
                                           step_ms, half, stale, ttl, initial)
        session = work / f"public-{eid}"
        session.mkdir()
        argv = [sys.executable, str(ROOT / "tools" / "rillml-eval-adapter.py"),
                "--runtime", str(assets.runtime), "--model", str(model),
                "--model-trust-key", trust, "--configuration", str(config),
                "--logical-clock"]
        rust = RustTrajectory(adapter_cls, argv, session)
        py = PythonTrajectory(reference_cls, True, half, stale)
        mapping = {a["id"]: sha(("s1-public:" + a["id"]).encode())[:32]
                   for row in episode_rows for a in row["view"]["candidates"]}
        try:
            for row in episode_rows[:steps]:
                row["at"] = row["now_ms"]
                row["restart"] = row["restart_before"]
                row["scenario_id"] = f"s1-public-{row['step']:03d}"
                row["wire_candidates"] = [
                    {**a, "id": mapping[a["id"]]} for a in row["view"]["candidates"]
                ]
                row["wire_to_original"] = {
                    mapping[a["id"]]: a["id"] for a in row["view"]["candidates"]
                }
            if initial is not None and rust.inspect()["learning_updates"] != initial["learning_updates"]:
                raise AssertionError("public initial learner update count mismatch")
            result = run_pair(
                eid, episode_rows, rust, py, True, False,
                oracle_for=lambda row, aid: row["oracle"][aid], steps_limit=steps,
                risk_neutral=risk_neutral,
            )
            result.update({"episodeId": eid, "kind": first["kind"],
                           "profile": profile, "source": path.name,
                           "riskLane": "neutralizedRiskInputs" if risk_neutral else "realOracleOutcomes",
                           "note": "first N public development rows, not full episode"})
            results.append(result)
            print(f"public {eid}: {result['matched']}/{result['steps']}", flush=True)
        finally:
            rust.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--contextual", action="store_true")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="fast")
    parser.add_argument("--risk-lane", action="store_true")
    parser.add_argument("--compare-modes", action="store_true",
                        help="run shared/action/context/blended/strongRecovery Rust-only controls")
    parser.add_argument("--public-diagnostic", action="store_true")
    parser.add_argument("--episodes-per-kind", type=int, default=1)
    parser.add_argument("--public-steps", type=int, default=48)
    parser.add_argument("--public-initial-state", type=Path,
                        help="optional SharedLearnerV1 JSON; synthetic zero state by default")
    parser.add_argument("--public-real-risk", action="store_true",
                        help="keep actual public cost/latency/timeout outcomes instead of neutralizing risk inputs")
    args = parser.parse_args()
    if not 1 <= args.episodes_per_kind <= 3 or not 1 <= args.public_steps <= 64:
        parser.error("short diagnostic limits: 1..3 episodes/kind and 1..64 steps")
    runtime = args.runtime.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f"output exists: {output}")
    pack = args.pack.resolve()
    baseline = pack / "baseline_v71" / "tools"
    sys.path.insert(0, str(baseline))
    sys.path.insert(0, str(pack / "tools"))
    intelligence_eval = load_module("s1_intelligence_eval", pack / "tools" / "intelligence_eval.py")
    adapter_mod = load_module("s1_adapter", ROOT / "tools" / "rillml-eval-adapter.py")
    reference_cls = intelligence_eval.Reference
    step_ms, half, stale, ttl = PROFILES[args.profile]
    if args.workdir:
        work = args.workdir.resolve()
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            parser.error("--workdir must be empty")
    else:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="parity-", dir=EVIDENCE))
    assets = Assets(work / "assets", runtime, args.contextual)
    model, config, trust = assets.make("synthetic", step_ms, half, stale, ttl)
    argv = [sys.executable, str(ROOT / "tools" / "rillml-eval-adapter.py"),
            "--runtime", str(runtime), "--model", str(model),
            "--model-trust-key", trust, "--configuration", str(config),
            "--logical-clock"]
    report: dict[str, Any] = {
        "schema": SCHEMA, "date": "2026-12-14",
        "qualification": "synthetic parity + short public development diagnostics; NOT full evaluation or equal-risk claim",
        "runtime": str(runtime), "runtimeSha256": file_sha(runtime),
        "adapterSha256": file_sha(ROOT / "tools" / "rillml-eval-adapter.py"),
        "pack": str(pack), "contextual": args.contextual,
        "profile": args.profile,
        "clock": {"stepMs": step_ms, "halfLifeMs": half,
                  "staleAfterMs": stale, "ttlMs": ttl},
        "reference": "tools/intelligence_eval.py Reference",
        "riskBoundary": "neutral outcomes zero Rust risk; risk lane keeps Rust penalties/blocks and Python no-risk reference",
        "workdir": str(work), "scenarios": {}, "riskScenarios": {},
        "modeComparison": {}, "publicDiagnostic": {},
    }
    scripts = scenarios()
    if args.profile != "fast":
        # Keep event ordering and the number of decisions identical while
        # scaling all relative clocks, delays and staleness thresholds.
        ratio = step_ms // 100
        for events in scripts.values():
            for event in events:
                event["at"] *= ratio
                if "delay" in event:
                    event["delay"] *= ratio
    try:
        for lane, adverse in (("neutral", False), ("risk", True)):
            if lane == "risk" and not args.risk_lane:
                continue
            for name, events in scripts.items():
                session = work / f"{lane}-{name}"
                session.mkdir()
                rust = RustTrajectory(adapter_mod.AdaptiveAdapter, argv, session)
                py = PythonTrajectory(reference_cls, args.contextual, half, stale)
                try:
                    result = run_pair(name, events, rust, py, args.contextual, adverse)
                    report["scenarios" if lane == "neutral" else "riskScenarios"][name] = result
                    print(f"{lane} {name}: {result['matched']}/{result['steps']} "
                          f"valueDiffs={len(result['valueDiffs'])} "
                          f"seenDiffs={len(result['lastSeenDiffs'])}", flush=True)
                finally:
                    rust.close()
        if args.compare_modes:
            for mode in ("shared", "actionEwma", "contextEwma", "blendedEwma", "strongRecovery"):
                mode_model, mode_config, mode_trust = assets.make(
                    f"compare-{mode}", step_ms, half, stale, ttl, mode=mode)
                mode_argv = [sys.executable, str(ROOT / "tools" / "rillml-eval-adapter.py"),
                             "--runtime", str(runtime), "--model", str(mode_model),
                             "--model-trust-key", mode_trust,
                             "--configuration", str(mode_config), "--logical-clock"]
                combined = {"steps": 0, "executed": 0, "probes": 0, "defers": 0,
                            "feedbackAccepted": 0, "scenarios": {}}
                for name, events in scripts.items():
                    session = work / f"compare-{mode}-{name}"
                    session.mkdir()
                    rust = RustTrajectory(adapter_mod.AdaptiveAdapter, mode_argv, session)
                    try:
                        result = run_rust_only(name, events, rust, adverse=False)
                    finally:
                        rust.close()
                    combined["scenarios"][name] = result
                    for field in ("steps", "executed", "probes", "defers", "feedbackAccepted"):
                        combined[field] += result[field]
                report["modeComparison"][mode] = combined
                print(f"mode {mode}: executed={combined['executed']}/{combined['steps']} "
                      f"probes={combined['probes']} defers={combined['defers']}", flush=True)
        if args.public_diagnostic:
            initial = None
            if args.public_initial_state:
                initial = json.loads(args.public_initial_state.read_text())
            for prefix in ("recover", "time", "compound"):
                report["publicDiagnostic"][prefix] = run_public(
                    pack, prefix, args.episodes_per_kind, args.public_steps,
                    assets, adapter_mod.AdaptiveAdapter, reference_cls,
                    work / "public", initial,
                    risk_neutral=not args.public_real_risk,
                )
        for lane, key in (("neutral", "scenarios"), ("risk", "riskScenarios")):
            results = report[key]
            total = sum(r["steps"] for r in results.values())
            matched = sum(r["matched"] for r in results.values())
            report.setdefault("summary", {})[lane] = {
                "scenarios": len(results), "steps": total, "matched": matched,
                "mismatched": total - matched,
                "parityRate": matched / total if total else None,
                "valueDiffs": sum(len(r["valueDiffs"]) for r in results.values()),
                "lastSeenDiffs": sum(len(r["lastSeenDiffs"]) for r in results.values()),
                "riskAttributedDeferrals": sum(r["riskAttributedDeferrals"] for r in results.values()),
            }
        temp = output.with_name(output.name + f".tmp-{os.getpid()}")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        os.replace(temp, output)
        print(json.dumps(report["summary"], indent=2))
        neutral = report["summary"]["neutral"]
        return 0 if neutral["mismatched"] == 0 and not neutral["valueDiffs"] and not neutral["lastSeenDiffs"] else 1
    finally:
        # Preserve real process state and adapter traces under the evidence dir.
        pass


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
