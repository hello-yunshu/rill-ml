//! Cluster bootstrap and Holm correction for pre-registered comparisons.
//!
//! Resampling units are `(family, environment block, model seed)` clusters, not
//! individual steps. Seeds are derived from the analysis seed so every report
//! is reproducible.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub candidate: String,
    pub baseline: String,
    pub metric: String,
    pub units: usize,
    pub mean_delta: f64,
    pub relative_delta: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub p_value_one_sided: f64,
    pub seed_wins: usize,
    pub seed_total: usize,
    pub per_seed: BTreeMap<String, f64>,
    pub abstained: bool,
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// Paired comparison on `(family, block)` clusters, stratified by model seed.
/// `candidate` and `baseline` map `(seed, family, block) -> normalized utility`.
pub fn paired_bootstrap(
    candidate: &str,
    baseline: &str,
    metric: &str,
    candidate_points: &BTreeMap<u64, Vec<f64>>,
    baseline_points: &BTreeMap<u64, Vec<f64>>,
    resamples: usize,
    analysis_seed: u64,
) -> Comparison {
    let mut per_seed = BTreeMap::new();
    let mut seed_wins = 0;
    let mut all_deltas = Vec::new();
    for (seed, values) in candidate_points {
        let Some(reference) = baseline_points.get(seed) else {
            continue;
        };
        if reference.len() != values.len() || values.is_empty() {
            continue;
        }
        let deltas: Vec<f64> = values
            .iter()
            .zip(reference.iter())
            .map(|(left, right)| left - right)
            .collect();
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        per_seed.insert(seed.to_string(), mean);
        if mean > 0.0 {
            seed_wins += 1;
        }
        all_deltas.push((*seed, deltas));
    }
    if all_deltas.is_empty() {
        return Comparison {
            candidate: candidate.into(),
            baseline: baseline.into(),
            metric: metric.into(),
            units: 0,
            mean_delta: 0.0,
            relative_delta: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            p_value_one_sided: 1.0,
            seed_wins: 0,
            seed_total: 0,
            per_seed,
            abstained: true,
        };
    }
    let mut rng = Rng::new(analysis_seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0;
        let mut count = 0usize;
        for _ in 0..all_deltas.len() {
            let (_, deltas) = &all_deltas[rng.below(all_deltas.len())];
            for _ in 0..deltas.len() {
                sum += deltas[rng.below(deltas.len())];
                count += 1;
            }
        }
        means.push(sum / count.max(1) as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_delta = all_deltas
        .iter()
        .map(|(_, deltas)| deltas.iter().sum::<f64>() / deltas.len() as f64)
        .sum::<f64>()
        / all_deltas.len() as f64;
    let baseline_mean = baseline_points
        .values()
        .flat_map(|values| values.iter())
        .sum::<f64>()
        / baseline_points
            .values()
            .map(|v| v.len())
            .sum::<usize>()
            .max(1) as f64;
    let p_value = means.iter().filter(|value| **value <= 0.0).count() as f64 / means.len() as f64;
    Comparison {
        candidate: candidate.into(),
        baseline: baseline.into(),
        metric: metric.into(),
        units: all_deltas.iter().map(|(_, deltas)| deltas.len()).sum(),
        mean_delta,
        relative_delta: if baseline_mean.abs() > 1e-12 {
            mean_delta / baseline_mean
        } else {
            0.0
        },
        ci_low: percentile(&means, 0.025),
        ci_high: percentile(&means, 0.975),
        p_value_one_sided: p_value,
        seed_wins,
        seed_total: all_deltas.len(),
        per_seed,
        abstained: false,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HolmResult {
    pub name: String,
    pub raw_p: f64,
    pub adjusted_p: f64,
    pub rejected: bool,
}

/// Holm-Bonferroni correction over pre-registered secondary tests.
pub fn holm(tests: &[(String, f64)], alpha: f64) -> Vec<HolmResult> {
    let mut ordered: Vec<(usize, String, f64)> = tests
        .iter()
        .enumerate()
        .map(|(index, (name, p))| (index, name.clone(), *p))
        .collect();
    ordered.sort_by(|left, right| left.2.partial_cmp(&right.2).unwrap());
    let total = ordered.len();
    let mut adjusted = vec![1.0; total];
    let mut running = 0.0f64;
    let mut results = Vec::with_capacity(total);
    for (position, (index, name, p)) in ordered.iter().enumerate() {
        let factor = (total - position) as f64;
        let value = (p * factor).min(1.0);
        running = running.max(value);
        adjusted[*index] = running;
        results.push(HolmResult {
            name: name.clone(),
            raw_p: *p,
            adjusted_p: running,
            rejected: running <= alpha,
        });
    }
    results.sort_by(|left, right| left.name.cmp(&right.name));
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_is_monotone_and_conservative() {
        let results = holm(
            &[("a".into(), 0.001), ("b".into(), 0.02), ("c".into(), 0.04)],
            0.05,
        );
        let a = results.iter().find(|r| r.name == "a").unwrap();
        let c = results.iter().find(|r| r.name == "c").unwrap();
        assert!(a.adjusted_p <= c.adjusted_p);
        assert!(a.rejected);
        assert!(c.adjusted_p >= c.raw_p);
    }

    #[test]
    fn bootstrap_detects_consistent_positive_delta() {
        let mut candidate = BTreeMap::new();
        let mut baseline = BTreeMap::new();
        for seed in 0..5u64 {
            candidate.insert(seed, vec![0.62, 0.63, 0.61, 0.64, 0.62]);
            baseline.insert(seed, vec![0.55, 0.56, 0.54, 0.55, 0.56]);
        }
        let comparison = paired_bootstrap(
            "candidate",
            "baseline",
            "normalized_utility",
            &candidate,
            &baseline,
            2000,
            7,
        );
        assert!(comparison.ci_low > 0.0);
        assert_eq!(comparison.seed_wins, 5);
        assert!(comparison.relative_delta > 0.05);
    }
}
