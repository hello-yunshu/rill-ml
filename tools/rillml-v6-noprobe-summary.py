#!/usr/bin/env python3
"""Verify and summarize reports from the independent v6 no-probe track.

``status=PASS`` here means report integrity and zero authorized/executed probes.
It is NOT an adaptive/contextual/recovery/teacher increment gate.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


KINDS = (
    "abrupt", "all_degrade", "budget_shift", "context_drift", "delayed",
    "gradual", "missing", "new_candidate", "noisy", "periodic",
    "sla_shift", "withdrawal",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_no_probe_report(doc: dict, candidate: str, domain: str) -> None:
    require(doc.get("candidate") == candidate, f"{candidate}: candidate mismatch")
    require(doc.get("domain") == domain, f"{candidate}/{domain}: domain mismatch")
    require(doc.get("allow_probes") is False,
            f"{candidate}/{domain}: report must record allow_probes=false")
    reports = doc.get("report")
    require(isinstance(reports, dict) and reports,
            f"{candidate}/{domain}: missing per-seed/episode reports")
    if domain != "episodes":
        return
    for episode_id, report in reports.items():
        require(isinstance(report, dict), f"{episode_id}: invalid episode report")
        require(report.get("probes") == 0 and report.get("probe_cap") == 0,
                f"{episode_id}: no-probe episode requires probes=0 and probe_cap=0")
        trace = report.get("trace")
        require(isinstance(trace, list) and trace,
                f"{episode_id}: missing decision trace")
        require(not any(step.get("mode") == "probe" for step in trace),
                f"{episode_id}: probe decision trace present despite zero counter")
        require(report.get("steps") == len(trace),
                f"{episode_id}: steps != trace length")
        executed = sum(bool(step.get("executed")) for step in trace)
        missing = report.get("missing_selected_feedback")
        delivered = report.get("feedback_delivered")
        accepted = report.get("feedback_accepted")
        require(type(missing) is int and 0 <= missing <= executed,
                f"{episode_id}: invalid missing-feedback count")
        require(delivered == executed - missing,
                f"{episode_id}: not every non-missing selected result was delivered/drained")
        require(accepted == delivered,
                f"{episode_id}: delivered feedback was not accepted by Runtime")
        receipts = report.get("receipts")
        require(isinstance(receipts, list) and receipts,
                f"{episode_id}: missing runtime receipt journal")
        require(all(item.get("event") in ("initial", "decide", "feedback", "restart")
                    for item in receipts),
                f"{episode_id}: unexpected reset/discard receipt event")


def assert_report_seeds(doc: dict, domain: str, expected_seeds: list[int]) -> None:
    expected = {str(seed) for seed in expected_seeds}
    reports = doc["report"]
    if domain == "episodes":
        actual = set()
        for episode_id in reports:
            parts = episode_id.split("-")
            require(len(parts) >= 3 and parts[0] == "episode",
                    f"invalid episode id: {episode_id}")
            actual.add(parts[1])
        require(actual == expected,
                f"episode seed identity mismatch: expected {sorted(expected)}, got {sorted(actual)}")
        return
    actual = set(reports)
    require(actual == expected,
            f"{domain} seed identity mismatch: expected {sorted(expected)}, got {sorted(actual)}")


def static_summary(doc: dict, domain: str) -> dict:
    rows = list(doc["report"].values())
    if domain == "counterfactuals":
        return {
            "n": len(rows),
            "pairs": sum(row["pairs"] for row in rows),
            "passed_pairs": sum(row["passed_pairs"] for row in rows),
            "macro_regret": sum(row["mean_regret"] for row in rows) / len(rows),
            "by_category": {
                category: {
                    "pairs": sum(row["by_category"][category]["pairs"] for row in rows),
                    "passed": sum(row["by_category"][category]["passed_pairs"] for row in rows),
                }
                for category in ("flip", "stay", "defer")
            },
        }
    scenes = sum(row["scenes"] for row in rows)
    selected = sum(row["selected_count"] for row in rows)
    return {
        "n": len(rows),
        "scenes": scenes,
        "macro_regret": sum(row["mean_regret"] for row in rows) / len(rows),
        "scene_weighted_regret": sum(
            row["scenes"] * row["mean_regret"] for row in rows) / scenes,
        "coverage": selected / scenes,
        "admission_violations": sum(row["admission_violations"] for row in rows),
        "sla_timeouts": sum(row["sla_timeouts"] for row in rows),
        "identity_changed": sum(row["identity_probe"]["changed"] for row in rows),
        "identity_invalid": sum(row["identity_probe"]["invalid"] for row in rows),
    }


def episode_summary(doc: dict, seed_count: int) -> dict:
    rows = doc["report"]
    by_seed_kind = {}
    for episode_id, report in rows.items():
        parts = episode_id.split("-")
        require(len(parts) >= 3 and parts[0] == "episode",
                f"invalid episode id: {episode_id}")
        seed = parts[1]
        kind = "-".join(parts[2:])
        require(kind in KINDS, f"unknown episode kind: {kind}")
        key = (seed, kind)
        require(key not in by_seed_kind, f"duplicate episode: {episode_id}")
        by_seed_kind[key] = report
    require(len(by_seed_kind) == seed_count * len(KINDS),
            f"expected {seed_count * len(KINDS)} episodes, found {len(by_seed_kind)}")
    seeds = sorted({seed for seed, _ in by_seed_kind})
    require(len(seeds) == seed_count, "episode seed count mismatch")
    for seed in seeds:
        require({kind for s, kind in by_seed_kind if s == seed} == set(KINDS),
                f"seed {seed}: missing/duplicate kind")
    kind_regret = {
        kind: sum(by_seed_kind[seed, kind]["mean_regret"] for seed in seeds) / len(seeds)
        for kind in KINDS
    }
    return {
        "n": len(rows),
        "seeds": len(seeds),
        "kind_regret": kind_regret,
        "macro_regret": sum(kind_regret.values()) / len(KINDS),
        "probes": sum(report["probes"] for report in rows.values()),
        "admission_violations": sum(report["admission_violations"] for report in rows.values()),
        "recovery_windows": {
            kind: sum(report.get("recovery_steps") is not None
                      for seed in seeds
                      for report in [by_seed_kind[seed, kind]])
            for kind in KINDS
        },
    }


def verify_reports(track, domain: str, candidates: list[str] | None = None) -> dict:
    protocol_path, _ = track.protocol()
    protocol_sha = sha256(protocol_path)
    completion = track.latest_complete(domain)
    manifest = Path(completion["manifest"])
    manifest_sha = completion["manifest_sha256"]
    require(sha256(manifest) == manifest_sha, "manifest bytes changed")
    require(completion["protocol_sha256"] == protocol_sha,
            "completion belongs to a different protocol")
    manifest_doc = json.loads(manifest.read_text())
    expected_freeze = track.freeze()
    if domain == "holdout":
        require(manifest_doc.get("freeze") == expected_freeze,
                "holdout manifest freeze differs from independently projected freeze")
    selected = sorted(candidates or track.candidates())
    require(set(selected) <= set(track.candidates()), "unknown candidate")
    domains = ("validation",) if domain == "validation" else (
        "test", "ood", "counterfactuals", "episodes")
    seed_count = len(manifest_doc["seed_domains"][
        "validation" if domain == "validation" else "test"])

    result_candidates = {}
    report_identities = []
    for candidate in selected:
        metrics = {}
        for input_domain in domains:
            path = track.reports / domain / f"{candidate}-{input_domain}.json"
            require(path.is_file(), f"missing report: {path}")
            doc = json.loads(path.read_text())
            assert_no_probe_report(doc, candidate, input_domain)
            require(doc["manifest_sha256"] == manifest_sha,
                    f"{path}: manifest hash mismatch")
            require(doc["artifact_hashes"] == expected_freeze[candidate],
                    f"{path}: frozen artifact/protocol hash mismatch")
            seed_domain = "validation" if domain == "validation" else (
                "episodes" if input_domain == "episodes" else input_domain)
            assert_report_seeds(doc, input_domain,
                                manifest_doc["seed_domains"][seed_domain])
            if input_domain == "episodes":
                metrics[input_domain] = episode_summary(doc, seed_count)
            else:
                metrics[input_domain] = static_summary(doc, input_domain)
            report_identities.append({
                "candidate": candidate,
                "domain": input_domain,
                "path": str(path),
                "sha256": sha256(path),
            })
        result_candidates[candidate] = metrics

    result = {
        "schema": "rillml-v6-noprobe-report-verification-v1",
        "status": "PASS",
        "meaning": "all expected reports, frozen hashes and zero-probe invariants verified; no increment gate implied",
        "qualification": "nonblind synthetic; OS isolation and durable Rust evidence are separate checks",
        "track": domain,
        "protocol_sha256": protocol_sha,
        "manifest_sha256": manifest_sha,
        "report_count": len(report_identities),
        "reports": report_identities,
        "candidates": result_candidates,
    }
    output = track.reports / domain / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n", encoding="utf-8")
    return {key: value for key, value in result.items()
            if key not in ("reports", "candidates")}


if __name__ == "__main__":
    raise SystemExit("use rillml-v6-noprobe.py verify-reports")
