#!/usr/bin/env python3
"""Apply the frozen v6 recovery/static/context formulas to no-probe reports.

This does not invent a teacher/adaptive comparison.  Those original gates are
reported NOT_APPLICABLE unless their actual paired candidates were part of the
freeze (this v8.3-finalist track does not include them).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


KINDS = (
    "abrupt", "all_degrade", "budget_shift", "context_drift", "delayed",
    "gradual", "missing", "new_candidate", "noisy", "periodic",
    "sla_shift", "withdrawal",
)
BASELINE_BY_KIND = {
    "abrupt": "recovery_ewma",
    "all_degrade": "recovery_ewma",
    "budget_shift": "fixed",
    "context_drift": "recovery_context",
    "delayed": "fixed",
    "gradual": "recovery_ewma",
    "missing": "fixed",
    "new_candidate": "fixed",
    "noisy": "fixed",
    "periodic": "recovery_context",
    "sla_shift": "fixed",
    "withdrawal": "fixed",
}


def improvement(baseline: float, candidate: float) -> tuple[float, float, bool]:
    required = 0.002 if baseline < 0.01 else 0.05 * baseline
    delta = baseline - candidate
    # Only absorb binary floating-point representation error at the boundary;
    # 1e-12 is not a discretionary relaxation of the registered 5%/0.002 rule.
    won = delta >= required - 1e-12
    return delta, required, won


def episode_index(doc: dict) -> dict:
    result = {}
    for episode_id, report in doc["report"].items():
        parts = episode_id.split("-")
        seed, kind = parts[1], "-".join(parts[2:])
        result[seed, kind] = report
    return result


def recovery_for_candidate(episodes: dict, seeds: list[str]) -> dict:
    rows = []
    for seed in seeds:
        report = episodes[seed, "all_degrade"]
        stress = report["phases"]["stress"]
        after = report["phases"]["after"]
        negative_rate = (stress["negative_opportunity_executions"] /
                         stress["negative_opportunities"]
                         if stress["negative_opportunities"] else 0.0)
        wrong_rate = (after["wrong_rejects"] / after["positive_opportunities"]
                      if after["positive_opportunities"] else 0.0)
        trace = report["trace"]
        after_trace = [step for step in trace if 192 <= step["step"] < 256]
        window_ok = False
        window_regret = None
        if len(after_trace) == 64:
            for start in range(len(after_trace) - 7):
                window = after_trace[start:start + 8]
                positive = [step for step in window if step["best"] > 1e-9]
                if not positive:
                    continue
                execution = sum(bool(step["executed"]) for step in positive) / len(positive)
                regret = sum(step["regret"] for step in window) / 8
                if execution >= 0.75 and regret <= 0.08:
                    window_ok = True
                    window_regret = regret
                    break
        ok = (window_ok and negative_rate <= 0.30 + 1e-12 and
              wrong_rate <= 0.25 + 1e-12 and
              report["admission_violations"] == 0 and report["probes"] == 0)
        rows.append({
            "seedOrdinal": f"seed-{len(rows) + 1}",
            "recoveryWindow": window_ok,
            "windowMeanRegret": window_regret,
            "stressNegativeExecutionRate": negative_rate,
            "afterPositiveWrongRejectRate": wrong_rate,
            "admissionViolations": report["admission_violations"],
            "probes": report["probes"],
            "ok": ok,
        })
    return {
        # The original recoveryRisk gate names paired-online.  This is the same
        # formula evaluated for each frozen v8.3 candidate, not that old pair.
        "status": "PASS" if (
            sum(row["recoveryWindow"] for row in rows) >= 4 and
            all(row["stressNegativeExecutionRate"] <= 0.30 + 1e-12 and
                row["afterPositiveWrongRejectRate"] <= 0.25 + 1e-12 and
                row["admissionViolations"] == 0 for row in rows)
        ) else "FAIL",
        "formula": "FINAL_EVALUATION_V6.md section 4 / final9 gate",
        "requiredRecoveryWindows": 4,
        "recoveryWindows": sum(row["recoveryWindow"] for row in rows),
        "perSeed": rows,
    }


def static_gate(candidate: dict) -> dict:
    test = candidate["test"]
    ood = candidate["ood"]
    return {
        "status": "PASS" if (
            test["admission_violations"] == 0 and
            ood["admission_violations"] == 0 and
            test["identity_changed"] == 0 and test["identity_invalid"] == 0 and
            ood["identity_changed"] == 0 and ood["identity_invalid"] == 0
        ) else "FAIL",
        "test": test,
        "ood": ood,
        "counterfactuals": candidate["counterfactuals"],
        "note": "No universal CF-pair pass threshold is invented here; counts are reported for the original category review.",
    }


def contextual_for_candidate(episodes: dict, seeds: list[str],
                             reference: dict | None) -> dict:
    if reference is None:
        return {"status": "NOT_RUN", "reason": "no verified no-probe Python reference episodes"}
    rows = []
    for kind in KINDS:
        baseline_name = BASELINE_BY_KIND[kind]
        seed_rows = []
        for index, seed in enumerate(seeds, 1):
            student = episodes[seed, kind]
            baseline = reference["reports"][f"episode-{seed}-{kind}"][baseline_name]
            if kind == "context_drift":
                delta, required, won = improvement(
                    baseline["mean_regret"], student["mean_regret"])
                coverage_delta = student["coverage"] - baseline["coverage"]
                guard_ok = (coverage_delta >= -0.05 - 1e-12 and
                            student["admission_violations"] == 0)
                seed_rows.append({
                    "seedOrdinal": f"seed-{index}",
                    "studentRegret": student["mean_regret"],
                    "referenceRegret": baseline["mean_regret"],
                    "absoluteImprovement": delta,
                    "requiredImprovement": required,
                    "won": won,
                    "coverageDelta": coverage_delta,
                    "guardOk": guard_ok,
                    "ok": won and guard_ok,
                })
            else:
                regret_delta = student["mean_regret"] - baseline["mean_regret"]
                coverage_delta = student["coverage"] - baseline["coverage"]
                ok = (regret_delta <= 0.02 + 1e-12 and
                      coverage_delta >= -0.05 - 1e-12 and
                      student["admission_violations"] == 0)
                seed_rows.append({
                    "seedOrdinal": f"seed-{index}",
                    "studentRegret": student["mean_regret"],
                    "referenceRegret": baseline["mean_regret"],
                    "regretDelta": regret_delta,
                    "coverageDelta": coverage_delta,
                    "ok": ok,
                })
        mean_delta = mean_required = None
        mean_won = None
        if kind == "context_drift":
            baseline_mean = sum(
                row["referenceRegret"] for row in seed_rows) / len(seed_rows)
            student_mean = sum(
                row["studentRegret"] for row in seed_rows) / len(seed_rows)
            mean_delta, mean_required, mean_won = improvement(
                baseline_mean, student_mean)
            passed = (mean_won and
                      sum(row["won"] for row in seed_rows) >= 4 and
                      all(row["guardOk"] for row in seed_rows))
        else:
            passed = all(row["ok"] for row in seed_rows)
        rows.append({"kind": kind, "referenceBaseline": baseline_name,
                     "status": "PASS" if passed else "FAIL",
                     "meanAbsoluteImprovement": mean_delta,
                     "meanRequiredImprovement": mean_required,
                     "meanWon": mean_won,
                     "perSeed": seed_rows})
    return {
        "status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL",
        "baselineQualification": reference["qualification"],
        "note": "Original gate names Rust paired-online vs frozen Python reference; this is a per-v8.3-candidate application against reference baselines.",
        "byKind": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83-noprobe"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    verification_path = root / "reports/holdout/summary.json"
    verification = json.loads(verification_path.read_text())
    if verification["status"] != "PASS":
        raise SystemExit("report verification did not PASS")
    reference = None
    reference_path = args.reference or root / "reports/holdout/reference-no-probe.json"
    if reference_path.is_file():
        reference = json.loads(reference_path.read_text())
        if reference.get("allow_probes") is not False:
            raise SystemExit("reference is not no-probe")
    result = {
        "schema": "rillml-v6-noprobe-gates-v1",
        "qualification": "NONBLIND_SYNTHETIC; no independent OS isolation or real-world claim",
        "manifestSha256": verification["manifest_sha256"],
        "protocolSha256": verification["protocol_sha256"],
        "reportVerification": "PASS",
        "originalTeacherIncrement": {
            "status": "NOT_APPLICABLE",
            "reason": "teacher-frozen/paired-frozen were not in this independently frozen v8.3-finalist track; old probe-enabled or other-holdout results are not substituted.",
        },
        "originalAdaptiveIncrement": {
            "status": "NOT_APPLICABLE",
            "reason": "paired-online vs paired-frozen was not part of this freeze; per-candidate abrupt diagnostics are not that paired gate.",
        },
        "candidates": {},
    }
    for candidate, metrics in verification["candidates"].items():
        path = root / f"reports/holdout/{candidate}-episodes.json"
        doc = json.loads(path.read_text())
        episodes = episode_index(doc)
        seeds = sorted({seed for seed, _ in episodes})
        result["candidates"][candidate] = {
            "staticAndIdentity": static_gate(metrics),
            "recoveryRiskFormula": recovery_for_candidate(episodes, seeds),
            "contextualIncrementFormula": contextual_for_candidate(
                episodes, seeds, reference),
            "episodes": metrics["episodes"],
        }
    output = args.output or root / "reports/holdout/gates.json"
    if output.exists():
        raise SystemExit(f"output exists: {output}")
    output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "recovery": {name: value["recoveryRiskFormula"]["status"]
                     for name, value in result["candidates"].items()},
        "contextual": {name: value["contextualIncrementFormula"]["status"]
                       for name, value in result["candidates"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
