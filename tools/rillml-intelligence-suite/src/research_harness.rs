//! 1.11 research harness. It mirrors the frozen 1.10 feedback rules exactly
//! (decision-time snapshot, causal arrival order, duplicates skipped, dropped
//! rewards never delivered) while adding per-trajectory temporal-state reset,
//! research-only T0-T3 scenarios, drift-recovery diagnostics, P50/P95 latency,
//! state/export sizes and a deterministic action/utility trace digest.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::env::{Family, Observation, Sim, StepResult};
use crate::policy::{Decision, Feedback, Policy};
use crate::protocol::Protocol;
use crate::research_env::{ResearchFamily, ResearchSim};
use crate::rng::{Rng, STREAM_EXPLORE, derive};

#[derive(Debug, Clone)]
pub struct ResearchRunSpec {
    pub stage: String,
    pub split: String,
    pub candidate: String,
    pub families: Vec<Family>,
    pub research_families: Vec<ResearchFamily>,
    pub trajectories_per_family: u64,
    pub steps_per_trajectory: u64,
    pub blocks: u64,
    pub budget_fraction: f64,
    pub model_seed: u64,
    pub learn: bool,
    pub generator: String,
    pub init_source: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ResearchFamilyReport {
    pub family: String,
    pub kind: String,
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
    pub blocks: Vec<f64>,
    pub decision_p50_us: f64,
    pub decision_p95_us: f64,
    pub learn_p50_us: f64,
    pub learn_p95_us: f64,
    pub drift_events_detected: u64,
    pub true_drift_events: u64,
    pub recovered_drift_events: u64,
    pub recovery_steps_mean: f64,
    pub recovery_steps_median: f64,
    pub recovery_steps_max: f64,
    pub oracle_action_agreement: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResearchRunReport {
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
    pub network_parameters: usize,
    pub parameter_count: usize,
    pub model_bytes: u64,
    pub state_bytes: u64,
    pub export_bytes: u64,
    pub decision_p50_us: f64,
    pub decision_p95_us: f64,
    pub learn_p50_us: f64,
    pub learn_p95_us: f64,
    pub wall_ms: u64,
    pub steps_per_second: f64,
    pub max_rss_kib: u64,
    pub families: Vec<ResearchFamilyReport>,
    pub primary_metric: f64,
    pub neural_domain_metric: f64,
    pub per_family_metric: std::collections::BTreeMap<String, f64>,
    pub trace_sha256: String,
    pub drift_events_detected: u64,
    pub true_drift_events: u64,
    pub recovered_drift_events: u64,
    pub recovery_steps_mean: f64,
    pub recovery_steps_median: f64,
    pub recovery_steps_max: f64,
    pub frozen_weights: bool,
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

    fn quantile(&self, q: f64) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        let target = (self.total as f64 * q).ceil() as u64;
        let mut seen = 0;
        for (index, count) in self.buckets.iter().enumerate() {
            seen += count;
            if seen >= target {
                return index as f64;
            }
        }
        100_000.0
    }

    fn p50(&self) -> f64 {
        self.quantile(0.50)
    }

    fn p95(&self) -> f64 {
        self.quantile(0.95)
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

trait ResearchEnv {
    fn observe(&self) -> Observation;
    fn step(&mut self, action: usize) -> Result<StepResult, String>;
    fn random_expected_utility(&self) -> f64;
    fn drift_times(&self) -> &[u64] {
        &[]
    }
}

impl ResearchEnv for Sim {
    fn observe(&self) -> Observation {
        Sim::observe(self)
    }
    fn step(&mut self, action: usize) -> Result<StepResult, String> {
        Sim::step(self, action)
    }
    fn random_expected_utility(&self) -> f64 {
        Sim::random_expected_utility(self)
    }
}

impl ResearchEnv for ResearchSim {
    fn observe(&self) -> Observation {
        ResearchSim::observe(self)
    }
    fn step(&mut self, action: usize) -> Result<StepResult, String> {
        ResearchSim::step(self, action)
    }
    fn random_expected_utility(&self) -> f64 {
        ResearchSim::random_expected_utility(self)
    }
    fn drift_times(&self) -> &[u64] {
        ResearchSim::drift_times(self)
    }
}

struct DriftTracker {
    events: Vec<DriftEvent>,
}

struct DriftEvent {
    drift_t: u64,
    consecutive_correct: u32,
    recovered: bool,
    recovery_steps: Option<u64>,
}

impl DriftTracker {
    fn new() -> Self {
        Self { events: Vec::new() }
    }

    fn sync(&mut self, times: &[u64]) {
        for time in times {
            if !self.events.iter().any(|event| event.drift_t == *time) {
                self.events.push(DriftEvent {
                    drift_t: *time,
                    consecutive_correct: 0,
                    recovered: false,
                    recovery_steps: None,
                });
            }
        }
    }

    fn observe_step(&mut self, step: u64, correct: bool) {
        for event in &mut self.events {
            if event.recovered || step < event.drift_t {
                continue;
            }
            if correct {
                event.consecutive_correct += 1;
                if event.consecutive_correct >= 3 {
                    event.recovered = true;
                    event.recovery_steps = Some(step.saturating_sub(event.drift_t));
                }
            } else {
                event.consecutive_correct = 0;
            }
        }
    }

    fn finish(&mut self, steps_here: u64) -> (u64, u64, Vec<f64>) {
        let mut true_events = 0u64;
        let mut recovered = 0u64;
        let mut steps = Vec::new();
        for event in &mut self.events {
            if event.drift_t >= steps_here {
                continue;
            }
            true_events += 1;
            if event.recovered {
                recovered += 1;
                if let Some(value) = event.recovery_steps {
                    steps.push(value as f64);
                }
            } else {
                steps.push((steps_here.saturating_sub(event.drift_t)) as f64);
            }
        }
        (true_events, recovered, steps)
    }
}

fn summarize(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let max = *sorted.last().unwrap();
    (mean, median, max)
}

pub fn run_research(
    protocol: &Protocol,
    spec: &ResearchRunSpec,
    policy: &mut dyn Policy,
) -> Result<ResearchRunReport, String> {
    let started = Instant::now();
    let mut explore_rng = Rng::new(derive(spec.model_seed, STREAM_EXPLORE, 1));
    let mut trace = Sha256::new();
    trace.update(b"rillml-1.11-research-trace-v1");
    trace.update(spec.candidate.as_bytes());
    trace.update(spec.split.as_bytes());
    trace.update(spec.model_seed.to_le_bytes());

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
    let mut per_family_metric = std::collections::BTreeMap::new();
    let mut all_recovery_steps: Vec<f64> = Vec::new();
    let mut total_true_drift = 0u64;
    let mut total_recovered_drift = 0u64;

    // Main D01-D11 families first, then the separate T0-T3 scenarios.
    enum FamilySlot {
        Main(Family, usize),
        Research(ResearchFamily, usize),
    }
    let mut slots: Vec<FamilySlot> = Vec::new();
    for family in &spec.families {
        let index = protocol.family_index(family.name());
        slots.push(FamilySlot::Main(*family, index));
    }
    for family in &spec.research_families {
        let index = 11
            + match family {
                ResearchFamily::T0 => 0,
                ResearchFamily::T1 => 1,
                ResearchFamily::T2 => 2,
                ResearchFamily::T3 => 3,
            };
        slots.push(FamilySlot::Research(*family, index));
    }

    for slot in slots {
        let (family_name, kind, family_index) = match &slot {
            FamilySlot::Main(family, index) => (family.name().to_string(), "main", *index),
            FamilySlot::Research(family, index) => (family.name().to_string(), "research", *index),
        };
        let mut report = ResearchFamilyReport {
            family: family_name.clone(),
            kind: kind.into(),
            ..Default::default()
        };
        let target_steps =
            spec.steps_per_trajectory * spec.trajectories_per_family * spec.budget_fraction as u64;
        let mut family_step_budget = target_steps;
        let mut trajectory = 0u64;
        let mut block_utility = vec![0.0f64; spec.blocks.max(1) as usize];
        let mut block_oracle = vec![0.0f64; spec.blocks.max(1) as usize];
        let mut family_decision_histogram = Histogram::new();
        let mut family_learn_histogram = Histogram::new();
        let mut drift_detected_before = policy.drift_events();
        let mut oracle_agreement = 0u64;
        let mut family_recovery_steps: Vec<f64> = Vec::new();
        let mut family_true_drift = 0u64;
        let mut family_recovered_drift = 0u64;
        while family_step_budget > 0 {
            let block = trajectory % spec.blocks.max(1);
            let index = trajectory / spec.blocks.max(1);
            let seed = protocol.trajectory_seed(&spec.split, family_index, block, index);
            let mut env: Box<dyn ResearchEnv> = match &slot {
                FamilySlot::Main(family, _) => {
                    let (sim, _) = Sim::new_with_audit(
                        *family,
                        &spec.split,
                        seed,
                        &protocol.objective_weights,
                        &spec.generator,
                    )?;
                    Box::new(sim)
                }
                FamilySlot::Research(family, _) => {
                    let (sim, _) =
                        ResearchSim::new(*family, &spec.split, seed, &protocol.objective_weights)?;
                    Box::new(sim)
                }
            };
            policy.reset_trajectory();
            let mut pending: Vec<(u64, Decision, Feedback)> = Vec::new();
            let mut trajectory_utility = 0.0;
            let mut trajectory_oracle = 0.0;
            let steps_here = spec.steps_per_trajectory.min(family_step_budget);
            let mut drift_tracker = DriftTracker::new();
            for t in 0..steps_here {
                let observation = env.observe();
                let decide_started = Instant::now();
                let decision = policy.decide(&observation, &mut explore_rng, t);
                let decision_us = decide_started.elapsed().as_secs_f64() * 1e6;
                decision_histogram.record(decision_us);
                family_decision_histogram.record(decision_us);
                let result = env.step(decision.action)?;
                if decision.action == result.oracle_action {
                    oracle_agreement += 1;
                }
                drift_tracker.sync(env.drift_times());
                drift_tracker.observe_step(t, decision.action == result.oracle_action);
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
                let random_utility = env.random_expected_utility();
                total_random += random_utility;
                report.utility_sum += result.utility;
                report.oracle_sum += result.oracle_utility;
                report.random_sum += random_utility;
                if result.risk > 0.5 {
                    total_violations += 1;
                    report.risk_violations += 1;
                }
                trace.update(family_name.as_bytes());
                trace.update(trajectory.to_le_bytes());
                trace.update(t.to_le_bytes());
                trace.update((decision.action as u64).to_le_bytes());
                trace.update(result.utility.to_bits().to_le_bytes());
                trace.update(result.delay.to_le_bytes());
                trace.update([result.dropped as u8, result.duplicate as u8]);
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
                            let learn_us = learn_started.elapsed().as_secs_f64() * 1e6;
                            learn_histogram.record(learn_us);
                            family_learn_histogram.record(learn_us);
                            total_feedback += 1;
                            report.feedback += 1;
                        }
                    } else {
                        index += 1;
                    }
                }
            }
            while let Some((_, decision, feedback)) = pending.pop() {
                if feedback.duplicate {
                    total_duplicates += 1;
                    report.duplicates_skipped += 1;
                } else {
                    let learn_started = Instant::now();
                    if spec.learn {
                        policy.observe(&decision, &feedback);
                    }
                    let learn_us = learn_started.elapsed().as_secs_f64() * 1e6;
                    learn_histogram.record(learn_us);
                    family_learn_histogram.record(learn_us);
                    total_feedback += 1;
                    report.feedback += 1;
                }
            }
            let (true_events, recovered, steps) = drift_tracker.finish(steps_here);
            family_true_drift += true_events;
            family_recovered_drift += recovered;
            family_recovery_steps.extend(steps.iter().copied());
            all_recovery_steps.extend(steps);
            let block_slot = (block as usize).min(block_utility.len() - 1);
            block_utility[block_slot] += trajectory_utility;
            block_oracle[block_slot] += trajectory_oracle;
            trajectory += 1;
            if trajectory > 100_000 {
                break;
            }
        }
        let detected = policy.drift_events().saturating_sub(drift_detected_before);
        drift_detected_before += detected;
        report.drift_events_detected = detected;
        report.true_drift_events = family_true_drift;
        report.recovered_drift_events = family_recovered_drift;
        let (mean, median, max) = summarize(&family_recovery_steps);
        report.recovery_steps_mean = mean;
        report.recovery_steps_median = median;
        report.recovery_steps_max = max;
        report.oracle_action_agreement = if report.steps > 0 {
            oracle_agreement as f64 / report.steps as f64
        } else {
            0.0
        };
        total_true_drift += family_true_drift;
        total_recovered_drift += family_recovered_drift;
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
        report.blocks = block_utility
            .iter()
            .zip(block_oracle.iter())
            .map(|(utility, oracle)| if *oracle > 0.0 { utility / oracle } else { 0.0 })
            .collect();
        report.decision_p50_us = family_decision_histogram.p50();
        report.decision_p95_us = family_decision_histogram.p95();
        report.learn_p50_us = family_learn_histogram.p50();
        report.learn_p95_us = family_learn_histogram.p95();
        per_family_metric.insert(family_name, report.normalized_utility);
        families.push(report);
    }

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
    let export_bytes = policy
        .snapshot()
        .map(|value| serde_json::to_vec(&value).map(|bytes| bytes.len()).unwrap_or(0))
        .unwrap_or(0);
    let (rec_mean, rec_median, rec_max) = summarize(&all_recovery_steps);
    let elapsed = started.elapsed().as_secs_f64();
    let trace_sha256 = trace
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(ResearchRunReport {
        schema: "rillml-intelligence-research-run-v1".into(),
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
        network_parameters: policy.network_parameters(),
        parameter_count: policy.parameter_count(),
        model_bytes: policy.model_bytes() as u64,
        state_bytes: policy.state_bytes() as u64,
        export_bytes: export_bytes as u64,
        decision_p50_us: decision_histogram.p50(),
        decision_p95_us: decision_histogram.p95(),
        learn_p50_us: learn_histogram.p50(),
        learn_p95_us: learn_histogram.p95(),
        wall_ms: (elapsed * 1000.0) as u64,
        steps_per_second: total_steps as f64 / elapsed.max(1e-9),
        max_rss_kib: max_rss_kib(),
        families,
        primary_metric,
        neural_domain_metric,
        per_family_metric,
        trace_sha256,
        drift_events_detected: policy.drift_events(),
        true_drift_events: total_true_drift,
        recovered_drift_events: total_recovered_drift,
        recovery_steps_mean: rec_mean,
        recovery_steps_median: rec_median,
        recovery_steps_max: rec_max,
        frozen_weights: !spec.learn,
        initialized_from: spec.init_source.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Family;
    use crate::research_env::ResearchFamily;

    #[test]
    fn zero_reward_and_missing_feedback_are_handled_by_harness() {
        // A scripted policy checks the harness's delivery semantics.
        struct Counting {
            decisions: u64,
            observations: u64,
        }
        impl Policy for Counting {
            fn id(&self) -> &'static str {
                "counting"
            }
            fn parameter_count(&self) -> usize {
                0
            }
            fn model_bytes(&self) -> usize {
                0
            }
            fn decide(
                &mut self,
                observation: &Observation,
                rng: &mut Rng,
                _step: u64,
            ) -> Decision {
                let legal = observation.legal_indices();
                let action = legal[rng.below(legal.len())];
                self.decisions += 1;
                let mut decision = Decision::empty(observation.features);
                decision.action = action;
                decision.propensity = 1.0 / legal.len() as f64;
                decision
            }
            fn observe(&mut self, _decision: &Decision, _feedback: &Feedback) {
                self.observations += 1;
            }
        }
        let protocol: Protocol = serde_json::from_str(include_str!(
            "../../../research/1.11-intelligence/protocol/protocol-dev-v18.json"
        ))
        .expect("protocol");
        let spec = ResearchRunSpec {
            stage: "test".into(),
            split: "smoke".into(),
            candidate: "counting".into(),
            families: vec![Family::D07, Family::D11],
            research_families: vec![],
            trajectories_per_family: 2,
            steps_per_trajectory: 32,
            blocks: 1,
            budget_fraction: 1.0,
            model_seed: 1101,
            learn: true,
            generator: crate::env::GENERATOR_V14.into(),
            init_source: None,
        };
        let mut policy = Counting {
            decisions: 0,
            observations: 0,
        };
        let report = run_research(&protocol, &spec, &mut policy).unwrap();
        assert_eq!(report.steps, 2 * 32 * 2);
        assert_eq!(policy.decisions, report.steps);
        assert_eq!(report.feedback, policy.observations);
        assert_eq!(report.feedback + report.missing_feedback, report.steps);
        assert!(report.duplicates_skipped <= report.steps);
        assert!(report.trace_sha256.len() == 64);
    }

    #[test]
    fn research_families_are_separate_and_drift_is_diagnosed() {
        let protocol: Protocol = serde_json::from_str(include_str!(
            "../../../research/1.11-intelligence/protocol/protocol-dev-v18.json"
        ))
        .expect("protocol");
        let mut policy = crate::research_policy::make_research_policy(
            "FMD",
            1101,
            0.01,
            0.05,
            0.2,
        )
        .unwrap();
        let spec = ResearchRunSpec {
            stage: "test".into(),
            split: "research-smoke".into(),
            candidate: "FMD".into(),
            families: vec![],
            research_families: vec![ResearchFamily::T0, ResearchFamily::T2],
            trajectories_per_family: 2,
            steps_per_trajectory: 384,
            blocks: 1,
            budget_fraction: 1.0,
            model_seed: 1101,
            learn: true,
            generator: crate::env::GENERATOR_V14.into(),
            init_source: None,
        };
        let report = run_research(&protocol, &spec, policy.as_mut()).unwrap();
        assert_eq!(report.families.len(), 2);
        assert!(report.primary_metric == 0.0);
        let t2 = report
            .families
            .iter()
            .find(|family| family.family == "T2")
            .unwrap();
        assert!(t2.true_drift_events > 0);
        assert!(report.families.iter().all(|f| f.kind == "research"));
    }
}
