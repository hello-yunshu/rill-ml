//! Online experiment harness with causal delayed feedback, idempotent
//! duplicates, calibration accounting and bounded resource measurement.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::env::{Family, Sim};
use crate::policy::{Decision, Feedback, Policy};
use crate::protocol::Protocol;
use crate::rng::{Rng, STREAM_EXPLORE, derive};

#[derive(Debug, Clone)]
pub struct RunSpec {
    pub stage: String,
    pub split: String,
    pub candidate: String,
    pub families: Vec<Family>,
    pub trajectories_per_family: u64,
    pub steps_per_trajectory: u64,
    pub blocks: u64,
    pub budget_fraction: f64,
    pub model_seed: u64,
    /// False for frozen-inference evaluation of a loaded checkpoint.
    pub learn: bool,
    /// Checkpoint path the policy was restored from, if any.
    pub init_source: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FamilyReport {
    pub family: String,
    pub steps: u64,
    pub decisions: u64,
    pub feedback: u64,
    pub duplicates_skipped: u64,
    pub missing_feedback: u64,
    pub utility_sum: f64,
    pub oracle_sum: f64,
    pub random_sum: f64,
    pub normalized_utility: f64,
    pub random_ratio: f64,
    pub regret: f64,
    pub risk_violations: u64,
    pub brier: Option<f64>,
    pub ece: Option<f64>,
    pub decision_p95_us: f64,
    pub learn_p95_us: f64,
    /// Per-block normalized utility (paired resampling unit).
    pub blocks: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    pub schema: String,
    pub stage: String,
    pub split: String,
    pub candidate: String,
    pub model_seed: u64,
    pub budget_fraction: f64,
    pub steps: u64,
    pub decisions: u64,
    pub feedback: u64,
    pub duplicates_skipped: u64,
    pub missing_feedback: u64,
    pub utility_sum: f64,
    pub oracle_sum: f64,
    pub random_sum: f64,
    pub normalized_utility: f64,
    pub random_ratio: f64,
    pub regret: f64,
    pub risk_violations: u64,
    pub brier: Option<f64>,
    pub ece: Option<f64>,
    pub model_bytes: u64,
    pub parameter_count: usize,
    pub decision_p95_us: f64,
    pub learn_p95_us: f64,
    pub wall_ms: u64,
    pub steps_per_second: f64,
    pub max_rss_kib: u64,
    pub families: Vec<FamilyReport>,
    pub primary_metric: f64,
    pub neural_domain_metric: f64,
    pub per_family_metric: std::collections::BTreeMap<String, f64>,
    #[serde(default)]
    pub frozen_weights: bool,
    #[serde(default)]
    pub initialized_from: Option<String>,
}

struct Histogram {
    buckets: Vec<u64>,
    total: u64,
}

impl Histogram {
    fn new() -> Self {
        Self {
            buckets: vec![0; 100_001],
            total: 0,
        }
    }

    fn record(&mut self, micros: f64) {
        let index = micros.max(0.0).min(100_000.0) as usize;
        self.buckets[index] += 1;
        self.total += 1;
    }

    fn p95(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let target = (self.total as f64 * 0.95).ceil() as u64;
        let mut seen = 0;
        for (index, count) in self.buckets.iter().enumerate() {
            seen += count;
            if seen >= target {
                return index as f64;
            }
        }
        100_000.0
    }
}

#[derive(Default)]
struct BinStats {
    predicted: f64,
    actual: f64,
    count: u64,
}

pub struct Calibration {
    bins: Vec<BinStats>,
    brier: f64,
    count: u64,
}

impl Calibration {
    pub fn new() -> Self {
        Self {
            bins: (0..10).map(|_| BinStats::default()).collect(),
            brier: 0.0,
            count: 0,
        }
    }

    pub fn record(&mut self, predicted: f64, actual: f64) {
        let bin = ((predicted.clamp(0.0, 1.0) * 10.0) as usize).min(9);
        self.bins[bin].predicted += predicted;
        self.bins[bin].actual += actual;
        self.bins[bin].count += 1;
        self.brier += (predicted - actual) * (predicted - actual);
        self.count += 1;
    }

    pub fn finish(&self) -> Option<(f64, f64)> {
        if self.count == 0 {
            return None;
        }
        let mut ece = 0.0;
        for bin in &self.bins {
            if bin.count == 0 {
                continue;
            }
            let predicted = bin.predicted / bin.count as f64;
            let actual = bin.actual / bin.count as f64;
            ece += (bin.count as f64 / self.count as f64) * (predicted - actual).abs();
        }
        Some((self.brier / self.count as f64, ece))
    }
}

fn max_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1).map(|v| v.parse().ok()))
                .flatten()
        })
        .unwrap_or(0)
}

pub fn run_candidate(
    protocol: &Protocol,
    spec: &RunSpec,
    policy: &mut dyn Policy,
) -> Result<RunReport, String> {
    let started = Instant::now();
    let mut explore_rng = Rng::new(derive(spec.model_seed, STREAM_EXPLORE, 1));
    let mut families = Vec::new();
    let mut total_steps = 0u64;
    let mut total_decisions = 0u64;
    let mut total_feedback = 0u64;
    let mut total_duplicates = 0u64;
    let mut total_missing = 0u64;
    let mut total_utility = 0.0;
    let mut total_oracle = 0.0;
    let mut total_random = 0.0;
    let mut total_violations = 0u64;
    let mut decision_histogram = Histogram::new();
    let mut learn_histogram = Histogram::new();
    let mut calibration = Calibration::new();
    let mut per_family_metric = std::collections::BTreeMap::new();

    for family in &spec.families {
        let family_index = protocol.family_index(family.name());
        let mut report = FamilyReport {
            family: family.name().to_string(),
            ..Default::default()
        };
        let target_steps =
            spec.steps_per_trajectory * spec.trajectories_per_family * spec.budget_fraction as u64;
        let mut family_step_budget = target_steps;
        let mut trajectory = 0u64;
        let mut block_utility = vec![0.0f64; spec.blocks.max(1) as usize];
        let mut block_oracle = vec![0.0f64; spec.blocks.max(1) as usize];
        while family_step_budget > 0 {
            let block = trajectory % spec.blocks.max(1);
            let index = trajectory / spec.blocks.max(1);
            let seed = protocol.trajectory_seed(&spec.split, family_index, block, index);
            let mut sim = Sim::new(*family, &spec.split, seed, &protocol.objective_weights)?;
            let mut pending: Vec<(u64, Decision, Feedback)> = Vec::new();
            let mut trajectory_utility = 0.0;
            let mut trajectory_oracle = 0.0;
            let steps_here = spec.steps_per_trajectory.min(family_step_budget);
            for t in 0..steps_here {
                let observation = sim.observe();
                let decide_started = Instant::now();
                let decision = policy.decide(&observation, &mut explore_rng, t);
                decision_histogram.record(decide_started.elapsed().as_secs_f64() * 1e6);
                let result = sim.step(decision.action)?;
                let feedback = Feedback {
                    utility: result.utility,
                    targets: result.targets,
                    decision_t: t,
                    arrival_t: t + result.delay,
                    duplicate: false,
                    next_context: result.observation.features[..18].try_into().unwrap(),
                };
                if result.dropped {
                    total_missing += 1;
                    report.missing_feedback += 1;
                } else {
                    pending.push((t + result.delay, decision.clone(), feedback.clone()));
                    if result.duplicate {
                        let mut duplicate = feedback;
                        duplicate.duplicate = true;
                        duplicate.arrival_t = t + result.delay + 1;
                        pending.push((t + result.delay + 1, decision.clone(), duplicate));
                    }
                }
                total_utility += result.utility;
                total_oracle += result.oracle_utility;
                trajectory_utility += result.utility;
                trajectory_oracle += result.oracle_utility;
                total_random += sim.random_expected_utility();
                report.utility_sum += result.utility;
                report.oracle_sum += result.oracle_utility;
                report.random_sum += sim.random_expected_utility();
                if result.risk > 0.5 {
                    total_violations += 1;
                    report.risk_violations += 1;
                }
                if let Some(heads) = decision.heads {
                    if let Some(success) = result.targets.success {
                        calibration.record(heads[0], success);
                    }
                }
                total_steps += 1;
                total_decisions += 1;
                report.steps += 1;
                report.decisions += 1;
                family_step_budget -= 1;

                let now = t + 1;
                let mut index = 0;
                while index < pending.len() {
                    if pending[index].0 <= now {
                        let (_, decision, feedback) = pending.remove(index);
                        if feedback.duplicate {
                            total_duplicates += 1;
                            report.duplicates_skipped += 1;
                        } else {
                            let learn_started = Instant::now();
                            if spec.learn {
                                policy.observe(&decision, &feedback);
                            }
                            learn_histogram.record(learn_started.elapsed().as_secs_f64() * 1e6);
                            total_feedback += 1;
                            report.feedback += 1;
                        }
                    } else {
                        index += 1;
                    }
                }
            }
            // Deliver any remaining causal feedback at the end of the
            // trajectory; it is still applied against its decision snapshot.
            while let Some((_, decision, feedback)) = pending.pop() {
                if feedback.duplicate {
                    total_duplicates += 1;
                    report.duplicates_skipped += 1;
                } else {
                    let learn_started = Instant::now();
                    if spec.learn {
                        policy.observe(&decision, &feedback);
                    }
                    learn_histogram.record(learn_started.elapsed().as_secs_f64() * 1e6);
                    total_feedback += 1;
                    report.feedback += 1;
                }
            }
            let block_slot = (block as usize).min(block_utility.len() - 1);
            block_utility[block_slot] += trajectory_utility;
            block_oracle[block_slot] += trajectory_oracle;
            trajectory += 1;
            if trajectory > 100_000 {
                break;
            }
        }
        report.normalized_utility = if report.oracle_sum > 0.0 {
            report.utility_sum / report.oracle_sum
        } else {
            0.0
        };
        report.random_ratio = if report.oracle_sum > 0.0 {
            report.random_sum / report.oracle_sum
        } else {
            0.0
        };
        report.regret =
            (report.oracle_sum - report.utility_sum).max(0.0) / report.steps.max(1) as f64;
        if let Some((brier, ece)) = calibration.finish() {
            report.brier = Some(brier);
            report.ece = Some(ece);
        }
        report.blocks = block_utility
            .iter()
            .zip(block_oracle.iter())
            .map(|(utility, oracle)| if *oracle > 0.0 { utility / oracle } else { 0.0 })
            .collect();
        report.decision_p95_us = decision_histogram.p95();
        report.learn_p95_us = learn_histogram.p95();
        per_family_metric.insert(family.name().to_string(), report.normalized_utility);
        families.push(report);
    }

    let (brier, ece) = match calibration.finish() {
        Some((brier, ece)) => (Some(brier), Some(ece)),
        None => (None, None),
    };
    let primary_families: Vec<&String> = families
        .iter()
        .filter(|report| protocol.primary_families.contains(&report.family))
        .map(|report| &report.family)
        .collect();
    let primary_metric = if primary_families.is_empty() {
        0.0
    } else {
        primary_families
            .iter()
            .map(|family| per_family_metric[*family])
            .sum::<f64>()
            / primary_families.len() as f64
    };
    let neural: Vec<&String> = families
        .iter()
        .filter(|report| protocol.neural_domain.contains(&report.family))
        .map(|report| &report.family)
        .collect();
    let neural_domain_metric = if neural.is_empty() {
        0.0
    } else {
        neural
            .iter()
            .map(|family| per_family_metric[*family])
            .sum::<f64>()
            / neural.len() as f64
    };
    let elapsed = started.elapsed().as_secs_f64();
    Ok(RunReport {
        schema: "rillml-intelligence-run-v1".into(),
        stage: spec.stage.clone(),
        split: spec.split.clone(),
        candidate: spec.candidate.clone(),
        model_seed: spec.model_seed,
        budget_fraction: spec.budget_fraction,
        steps: total_steps,
        decisions: total_decisions,
        feedback: total_feedback,
        duplicates_skipped: total_duplicates,
        missing_feedback: total_missing,
        utility_sum: total_utility,
        oracle_sum: total_oracle,
        random_sum: total_random,
        normalized_utility: if total_oracle > 0.0 {
            total_utility / total_oracle
        } else {
            0.0
        },
        random_ratio: if total_oracle > 0.0 {
            total_random / total_oracle
        } else {
            0.0
        },
        regret: (total_oracle - total_utility).max(0.0) / total_steps.max(1) as f64,
        risk_violations: total_violations,
        brier,
        ece,
        model_bytes: policy.model_bytes() as u64,
        parameter_count: policy.parameter_count(),
        decision_p95_us: decision_histogram.p95(),
        learn_p95_us: learn_histogram.p95(),
        wall_ms: (elapsed * 1000.0) as u64,
        steps_per_second: total_steps as f64 / elapsed.max(1e-9),
        max_rss_kib: max_rss_kib(),
        families,
        primary_metric,
        neural_domain_metric,
        per_family_metric,
        frozen_weights: !spec.learn,
        initialized_from: spec.init_source.clone(),
    })
}

/// Uniform random reference policy used by the no-signal negative control.
pub struct RandomPolicy;

impl Policy for RandomPolicy {
    fn id(&self) -> &'static str {
        "random"
    }

    fn parameter_count(&self) -> usize {
        0
    }

    fn model_bytes(&self) -> usize {
        0
    }

    fn decide(
        &mut self,
        observation: &crate::env::Observation,
        rng: &mut Rng,
        _step: u64,
    ) -> Decision {
        let legal = observation.legal_indices();
        let action = legal[rng.below(legal.len())];
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = 1.0 / legal.len() as f64;
        decision.features = observation.features.to_vec();
        decision
    }

    fn observe(&mut self, _decision: &Decision, _feedback: &Feedback) {}
}
