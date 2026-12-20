//! Paired hierarchical analysis for 1.11 research reports. Reuses the frozen
//! 1.10 `stats::paired_bootstrap` aggregation (block -> equal-weight family ->
//! equal-weight seed) and adds per-family absolute means, relative changes and
//! seed-level paired wins.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::protocol::Protocol;
use crate::research_harness::ResearchRunReport;
use crate::stats::{BlockPoints, paired_bootstrap};

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn family_seed_mean(points: &BlockPoints, seed: u64, family: &str) -> Option<f64> {
    points
        .get(&seed)
        .and_then(|families| families.get(family))
        .map(|blocks| mean(blocks))
}

pub fn analyze_reports(
    protocol: &Protocol,
    reports: &[ResearchRunReport],
    baseline: &str,
    families: &[String],
    resamples: usize,
) -> Result<Value, String> {
    let mut points: BTreeMap<String, BlockPoints> = BTreeMap::new();
    let mut resources: BTreeMap<String, Value> = BTreeMap::new();
    for report in reports {
        let entry = points.entry(report.candidate.clone()).or_default();
        if entry.contains_key(&report.model_seed) {
            return Err(format!(
                "ambiguous report for candidate {} seed {} (mixed split/stage/budget)",
                report.candidate, report.model_seed
            ));
        }
        let mut family_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for family in &report.families {
            if families.contains(&family.family) && !family.blocks.is_empty() {
                family_map.insert(family.family.clone(), family.blocks.clone());
            }
        }
        entry.insert(report.model_seed, family_map);
        resources.insert(
            report.candidate.clone(),
            json!({
                "network_parameters": report.network_parameters,
                "parameter_count": report.parameter_count,
                "model_bytes": report.model_bytes,
                "state_bytes": report.state_bytes,
                "export_bytes": report.export_bytes,
                "decision_p50_us": report.decision_p50_us,
                "decision_p95_us": report.decision_p95_us,
                "learn_p50_us": report.learn_p50_us,
                "learn_p95_us": report.learn_p95_us,
                "steps_per_second": report.steps_per_second,
                "max_rss_kib": report.max_rss_kib,
                "steps": report.steps,
                "wall_ms": report.wall_ms,
                "trace_sha256": report.trace_sha256,
                "drift_events_detected": report.drift_events_detected,
                "true_drift_events": report.true_drift_events,
                "recovered_drift_events": report.recovered_drift_events,
                "recovery_steps_mean": report.recovery_steps_mean,
                "recovery_steps_median": report.recovery_steps_median,
                "recovery_steps_max": report.recovery_steps_max,
            }),
        );
    }
    let baseline_points = points
        .get(baseline)
        .ok_or_else(|| format!("baseline {baseline} missing"))?
        .clone();
    let mut candidates = BTreeMap::new();
    let mut family_tests = BTreeMap::new();
    for (candidate, candidate_points) in &points {
        if candidate == baseline {
            continue;
        }
        let comparison = paired_bootstrap(
            candidate,
            baseline,
            "normalized_block_utility",
            candidate_points,
            &baseline_points,
            resamples,
            0x51ee_d001,
        );
        let mut family_breakdown = BTreeMap::new();
        let mut family_seed_wins = BTreeMap::new();
        let mut worst_delta = f64::INFINITY;
        let mut worst_relative = f64::INFINITY;
        let mut worst_family = String::new();
        for family in families {
            let mut candidate_seed_means = Vec::new();
            let mut baseline_seed_means = Vec::new();
            let mut wins = 0usize;
            let mut seeds = 0usize;
            for (seed, _) in candidate_points {
                let Some(cand) = family_seed_mean(candidate_points, *seed, family) else {
                    continue;
                };
                let Some(base) = family_seed_mean(&baseline_points, *seed, family) else {
                    continue;
                };
                candidate_seed_means.push(cand);
                baseline_seed_means.push(base);
                seeds += 1;
                if cand > base {
                    wins += 1;
                }
            }
            if seeds == 0 {
                continue;
            }
            let cand_mean = mean(&candidate_seed_means);
            let base_mean = mean(&baseline_seed_means);
            let delta = cand_mean - base_mean;
            let relative = if base_mean.abs() <= 1e-12 {
                delta
            } else {
                delta / base_mean
            };
            if delta < worst_delta {
                worst_delta = delta;
                worst_family = family.clone();
            }
            if relative < worst_relative {
                worst_relative = relative;
            }
            family_breakdown.insert(
                family.clone(),
                json!({
                    "candidate_mean": cand_mean,
                    "baseline_mean": base_mean,
                    "delta": delta,
                    "relative_delta": relative,
                    "relative_interpretable": base_mean.abs() > 1e-12,
                    "seed_wins": wins,
                    "seed_total": seeds,
                }),
            );
            family_seed_wins.insert(family.clone(), json!({"wins": wins, "total": seeds}));
        }
        let gate = !comparison.abstained
            && if comparison.uses_absolute_threshold {
                comparison.relative_delta >= protocol.thresholds.min_information_gain
            } else {
                comparison.relative_delta >= protocol.thresholds.min_normalized_utility_gain
            }
            && comparison.seed_wins >= protocol.thresholds.min_seed_wins
            && comparison.relative_ci_low > protocol.thresholds.bootstrap_lower_bound_gt;
        candidates.insert(
            candidate.clone(),
            json!({
                "candidate": candidate,
                "baseline": baseline,
                "metric": comparison.metric,
                "families": comparison.families,
                "units": comparison.units,
                "mean_candidate": comparison.mean_candidate,
                "mean_baseline": comparison.mean_baseline,
                "mean_delta": comparison.mean_delta,
                "relative_delta": comparison.relative_delta,
                "relative_ci_low": comparison.relative_ci_low,
                "relative_ci_high": comparison.relative_ci_high,
                "ci_low": comparison.ci_low,
                "ci_high": comparison.ci_high,
                "p_value_one_sided": comparison.p_value_one_sided,
                "seed_wins": comparison.seed_wins,
                "seed_total": comparison.seed_total,
                "per_seed": comparison.per_seed,
                "per_family_delta": comparison.per_family,
                "worst_family": worst_family,
                "worst_family_delta": worst_delta,
                "worst_relative_delta": worst_relative,
                "worst_seed": comparison.worst_seed,
                "worst_seed_delta": comparison.worst_seed_delta,
                "family_breakdown": family_breakdown,
                "family_seed_wins": family_seed_wins,
                "resamples": comparison.resamples,
                "resample_seed": comparison.resample_seed,
                "uses_absolute_threshold": comparison.uses_absolute_threshold,
                "abstained": comparison.abstained,
                "gate_passed": gate,
                "resource": resources.get(candidate),
            }),
        );
        family_tests.insert(
            candidate.clone(),
            serde_json::to_value(crate::stats::family_tests(
                candidate_points,
                &baseline_points,
                resamples,
                0x51ee_d002,
            ))
            .map_err(|e| e.to_string())?,
        );
    }
    Ok(json!({
        "schema": "rillml-intelligence-research-analysis-v1",
        "baseline": baseline,
        "families": families,
        "resamples": resamples,
        "aggregation": "block -> equal-weight family -> equal-weight seed",
        "candidates": candidates,
        "family_tests": family_tests,
        "resources": resources,
    }))
}
