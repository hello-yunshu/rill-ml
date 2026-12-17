//! Hierarchical paired statistics for the pre-registered comparison.
//!
//! Aggregation order is fixed and shared by every report:
//!
//! 1. aggregate each environment block (the resampling unit) to a per-family score;
//! 2. average families with equal weight inside a model seed;
//! 3. average model seeds with equal weight.
//!
//! The relative gain is the same-scope mean difference divided by the baseline
//! mean of the same scope. Intervals come from a paired bootstrap that resamples
//! model seeds, then environment families, then blocks, always keeping the
//! candidate/baseline pairing inside a block.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

/// `(model seed, family, per-block score)`.
pub type BlockPoints = BTreeMap<u64, BTreeMap<String, Vec<f64>>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub candidate: String,
    pub baseline: String,
    pub metric: String,
    pub families: Vec<String>,
    pub units: usize,
    pub mean_candidate: f64,
    pub mean_baseline: f64,
    pub mean_delta: f64,
    pub relative_delta: f64,
    pub relative_ci_low: f64,
    pub relative_ci_high: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub p_value_one_sided: f64,
    pub seed_wins: usize,
    pub seed_total: usize,
    pub per_seed: BTreeMap<String, f64>,
    pub per_family: BTreeMap<String, f64>,
    pub worst_family: String,
    pub worst_family_delta: f64,
    pub worst_seed: u64,
    pub worst_seed_delta: f64,
    pub resamples: usize,
    pub resample_seed: u64,
    pub uses_absolute_threshold: bool,
    pub abstained: bool,
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn seed_score(families: &BTreeMap<String, Vec<f64>>) -> f64 {
    mean(
        &families
            .values()
            .map(|blocks| mean(blocks))
            .collect::<Vec<f64>>(),
    )
}

fn abstained_comparison(
    candidate: &str,
    baseline: &str,
    metric: &str,
    resamples: usize,
    analysis_seed: u64,
) -> Comparison {
    Comparison {
        candidate: candidate.into(),
        baseline: baseline.into(),
        metric: metric.into(),
        families: Vec::new(),
        units: 0,
        mean_candidate: 0.0,
        mean_baseline: 0.0,
        mean_delta: 0.0,
        relative_delta: 0.0,
        relative_ci_low: 0.0,
        relative_ci_high: 0.0,
        ci_low: 0.0,
        ci_high: 0.0,
        p_value_one_sided: 1.0,
        seed_wins: 0,
        seed_total: 0,
        per_seed: BTreeMap::new(),
        per_family: BTreeMap::new(),
        worst_family: String::new(),
        worst_family_delta: 0.0,
        worst_seed: 0,
        worst_seed_delta: 0.0,
        resamples,
        resample_seed: analysis_seed,
        uses_absolute_threshold: false,
        abstained: true,
    }
}

/// Paired comparison on `(seed, family, block)` clusters.
pub fn paired_bootstrap(
    candidate: &str,
    baseline: &str,
    metric: &str,
    candidate_points: &BlockPoints,
    baseline_points: &BlockPoints,
    resamples: usize,
    analysis_seed: u64,
) -> Comparison {
    let mut deltas: BTreeMap<u64, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut candidate_scores = Vec::new();
    let mut baseline_scores = Vec::new();
    let mut seeds = Vec::new();
    for (seed, families) in candidate_points {
        let Some(reference) = baseline_points.get(seed) else {
            continue;
        };
        let candidate_families: BTreeSet<&String> = families.keys().collect();
        let baseline_families: BTreeSet<&String> = reference.keys().collect();
        if candidate_families != baseline_families || candidate_families.is_empty() {
            continue;
        }
        let mut paired = true;
        let mut per_family: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (family, blocks) in families {
            let reference_blocks = &reference[family];
            if reference_blocks.len() != blocks.len() || blocks.is_empty() {
                paired = false;
                break;
            }
            per_family.insert(
                family.clone(),
                blocks
                    .iter()
                    .zip(reference_blocks.iter())
                    .map(|(left, right)| left - right)
                    .collect(),
            );
        }
        if !paired {
            continue;
        }
        deltas.insert(*seed, per_family);
        candidate_scores.push(seed_score(families));
        baseline_scores.push(seed_score(reference));
        seeds.push(*seed);
    }
    if deltas.is_empty() {
        return abstained_comparison(candidate, baseline, metric, resamples, analysis_seed);
    }

    let mean_candidate = mean(&candidate_scores);
    let mean_baseline = mean(&baseline_scores);
    let mean_delta = mean_candidate - mean_baseline;
    let uses_absolute_threshold = mean_baseline.abs() <= 1e-12;
    let relative_delta = if uses_absolute_threshold {
        mean_delta
    } else {
        mean_delta / mean_baseline
    };

    let mut per_seed = BTreeMap::new();
    let mut worst_seed = seeds[0];
    let mut worst_seed_delta = f64::INFINITY;
    for (seed, per_family) in &deltas {
        let score = mean(
            &per_family
                .values()
                .map(|blocks| mean(blocks))
                .collect::<Vec<f64>>(),
        );
        per_seed.insert(seed.to_string(), score);
        if score < worst_seed_delta {
            worst_seed_delta = score;
            worst_seed = *seed;
        }
    }
    let seed_wins = per_seed.values().filter(|value| **value > 0.0).count();

    // Equal-weight per-family delta over seeds, then blocks.
    let mut per_family = BTreeMap::new();
    let family_names: Vec<String> = deltas
        .values()
        .next()
        .map(|families| families.keys().cloned().collect())
        .unwrap_or_default();
    for family in &family_names {
        let seed_means: Vec<f64> = deltas
            .values()
            .filter_map(|families| families.get(family))
            .map(|blocks| mean(blocks))
            .collect();
        per_family.insert(family.clone(), mean(&seed_means));
    }
    let (worst_family, worst_family_delta) = per_family
        .iter()
        .min_by(|left, right| left.1.partial_cmp(right.1).unwrap())
        .map(|(family, value)| (family.clone(), *value))
        .unwrap_or_default();

    let seed_list: Vec<u64> = deltas.keys().copied().collect();
    let mut rng = Rng::new(analysis_seed);
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut total = 0.0;
        let mut count = 0usize;
        for _ in 0..seed_list.len() {
            let seed = seed_list[rng.below(seed_list.len())];
            let families = &deltas[&seed];
            let family_keys: Vec<&String> = families.keys().collect();
            for _ in 0..family_keys.len() {
                let blocks = &families[family_keys[rng.below(family_keys.len())]];
                for _ in 0..blocks.len() {
                    total += blocks[rng.below(blocks.len())];
                    count += 1;
                }
            }
        }
        means.push(total / count.max(1) as f64);
    }
    means.sort_by(|left, right| left.partial_cmp(right).unwrap());
    let ci_low = percentile(&means, 0.025);
    let ci_high = percentile(&means, 0.975);
    let p_value = means.iter().filter(|value| **value <= 0.0).count() as f64 / means.len() as f64;
    let units = deltas.values().map(|families| families.len()).sum();

    Comparison {
        candidate: candidate.into(),
        baseline: baseline.into(),
        metric: metric.into(),
        families: family_names,
        units,
        mean_candidate,
        mean_baseline,
        mean_delta,
        relative_delta,
        relative_ci_low: if uses_absolute_threshold {
            ci_low
        } else {
            ci_low / mean_baseline
        },
        relative_ci_high: if uses_absolute_threshold {
            ci_high
        } else {
            ci_high / mean_baseline
        },
        ci_low,
        ci_high,
        p_value_one_sided: p_value,
        seed_wins,
        seed_total: deltas.len(),
        per_seed,
        per_family,
        worst_family,
        worst_family_delta,
        worst_seed,
        worst_seed_delta,
        resamples,
        resample_seed: analysis_seed,
        uses_absolute_threshold,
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

/// Per-family paired p-values from seed-level resampling, then Holm correction.
pub fn family_tests(
    candidate_points: &BlockPoints,
    baseline_points: &BlockPoints,
    resamples: usize,
    analysis_seed: u64,
) -> Vec<HolmResult> {
    let mut per_family: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (seed, families) in candidate_points {
        let Some(reference) = baseline_points.get(seed) else {
            continue;
        };
        for (family, blocks) in families {
            let Some(reference_blocks) = reference.get(family) else {
                continue;
            };
            if reference_blocks.len() != blocks.len() || blocks.is_empty() {
                continue;
            }
            let delta = mean(
                &blocks
                    .iter()
                    .zip(reference_blocks.iter())
                    .map(|(left, right)| left - right)
                    .collect::<Vec<f64>>(),
            );
            per_family.entry(family.clone()).or_default().push(delta);
        }
    }
    let mut tests = Vec::new();
    for (family, deltas) in &per_family {
        let mut rng = Rng::new(analysis_seed ^ (family.bytes().map(u64::from).sum::<u64>()));
        let mut non_positive = 0usize;
        for _ in 0..resamples {
            let mut sum = 0.0;
            for _ in 0..deltas.len() {
                sum += deltas[rng.below(deltas.len())];
            }
            if sum / deltas.len() as f64 <= 0.0 {
                non_positive += 1;
            }
        }
        tests.push((family.clone(), non_positive as f64 / resamples as f64));
    }
    holm(&tests, 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(values: &[(u64, &str, &[f64])]) -> BlockPoints {
        let mut map: BlockPoints = BTreeMap::new();
        for (seed, family, blocks) in values {
            map.entry(*seed)
                .or_default()
                .insert((*family).to_string(), blocks.to_vec());
        }
        map
    }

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
        let mut candidate: BlockPoints = BTreeMap::new();
        let mut baseline: BlockPoints = BTreeMap::new();
        for seed in 0..5u64 {
            let mut cand = BTreeMap::new();
            let mut base = BTreeMap::new();
            cand.insert("D01".to_string(), vec![0.62, 0.63, 0.61, 0.64, 0.62]);
            base.insert("D01".to_string(), vec![0.55, 0.56, 0.54, 0.55, 0.56]);
            candidate.insert(seed, cand);
            baseline.insert(seed, base);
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
        assert_eq!(comparison.resamples, 2000);
        assert_eq!(comparison.resample_seed, 7);
    }

    #[test]
    fn families_are_weighted_equally_not_by_volume() {
        // A single heavy family must not dominate: score is the mean of family means.
        let candidate = points(&[
            (1, "D01", &[0.9, 0.9, 0.9, 0.9, 0.9]),
            (1, "D10", &[0.1]),
        ]);
        let baseline = points(&[
            (1, "D01", &[0.5, 0.5, 0.5, 0.5, 0.5]),
            (1, "D10", &[0.1]),
        ]);
        let comparison = paired_bootstrap("c", "b", "m", &candidate, &baseline, 200, 3);
        // Family means are 0.9 and 0.1 -> candidate score 0.5, baseline 0.3.
        assert!((comparison.mean_candidate - 0.5).abs() < 1e-12);
        assert!((comparison.mean_baseline - 0.3).abs() < 1e-12);
    }

    #[test]
    fn d10_only_change_leaves_primary_and_neural_scopes_unchanged() {
        let primary = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09"];
        let neural = ["D02", "D03", "D04", "D06"];
        let mut candidate = BTreeMap::new();
        let mut baseline = BTreeMap::new();
        for seed in 1..=5u64 {
            let mut cand = BTreeMap::new();
            let mut base = BTreeMap::new();
            for family in ["D02", "D03", "D04", "D06", "D10"] {
                cand.insert(family.to_string(), vec![0.6, 0.6, 0.6]);
                base.insert(family.to_string(), vec![0.5, 0.5, 0.5]);
            }
            // Only D10 moves; primary and neural scopes must not see it.
            cand.insert("D10".into(), vec![0.9, 0.9, 0.9]);
            candidate.insert(seed, cand);
            baseline.insert(seed, base);
        }
        let scope_score = |points: &BlockPoints, families: &[&str]| {
            let filtered: BlockPoints = points
                .iter()
                .map(|(seed, families_map)| {
                    (
                        *seed,
                        families_map
                            .iter()
                            .filter(|(family, _)| families.contains(&family.as_str()))
                            .map(|(family, blocks)| (family.clone(), blocks.clone()))
                            .collect(),
                    )
                })
                .collect();
            seed_score(
                filtered
                    .values()
                    .next()
                    .expect("seed"),
            )
        };
        let primary_delta = scope_score(&candidate, &primary) - scope_score(&baseline, &primary);
        let neural_delta = scope_score(&candidate, &neural) - scope_score(&baseline, &neural);
        let all_delta = scope_score(&candidate, &["D02", "D03", "D04", "D06", "D10"])
            - scope_score(&baseline, &["D02", "D03", "D04", "D06", "D10"]);
        assert!((primary_delta - 0.1).abs() < 1e-12);
        assert!((neural_delta - 0.1).abs() < 1e-12);
        assert!(all_delta > primary_delta);
    }
}
