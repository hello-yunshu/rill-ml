//! Pre-freeze parameter-balance audits and quality diagnostics for D01-D11 and
//! the separate research scenarios T0-T3. Oracle values are used only for
//! these diagnostics and are never exposed to policies.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::env::{
    ACTIONS, Family, GENERATOR_V14, ParamAudit, Sim,
};
use crate::protocol::Protocol;
use crate::research_env::{ResearchFamily, ResearchSim};

fn summarize(
    protocol: &Protocol,
    oracle_sum: f64,
    random_sum: f64,
    no_history_sum: f64,
    steps: usize,
    action_sums: [f64; ACTIONS],
    action_steps: [usize; ACTIONS],
    oracle_by_action: [f64; ACTIONS],
    oracle_action_counts: [usize; ACTIONS],
) -> Value {
    let mean_oracle = oracle_sum / steps.max(1) as f64;
    let mean_random = random_sum / steps.max(1) as f64;
    let context_gain = (0..ACTIONS)
        .filter(|action| action_steps[*action] > 0)
        .map(|action| {
            oracle_by_action[action] / action_steps[action] as f64
                - action_sums[action] / action_steps[action] as f64
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let history_gain = mean_oracle - no_history_sum / steps.max(1) as f64;
    let dominance = oracle_action_counts.iter().copied().max().unwrap_or(0) as f64
        / steps.max(1) as f64;
    let gap = mean_oracle - mean_random;
    let mut checks = BTreeMap::new();
    checks.insert(
        "random_oracle_gap".to_string(),
        gap >= protocol.thresholds.min_random_oracle_gap,
    );
    checks.insert(
        "single_action_dominance".to_string(),
        dominance <= protocol.thresholds.max_single_action_dominance,
    );
    checks.insert(
        "context_gain".to_string(),
        context_gain >= protocol.thresholds.min_information_gain,
    );
    checks.insert(
        "difficulty_range".to_string(),
        (0.30..=0.97).contains(&mean_oracle),
    );
    json!({
        "mean_oracle_utility": mean_oracle,
        "mean_random_utility": mean_random,
        "random_oracle_gap": gap,
        "context_gain": context_gain,
        "history_gain": history_gain,
        "dominant_action_share": dominance,
        "checks": checks,
    })
}

pub fn pilot_report(
    protocol: &Protocol,
    main_families: &[Family],
    research_families: &[ResearchFamily],
    split: &str,
    trajectories: u64,
    steps: u64,
    generator: &str,
) -> Result<Value, String> {
    let mut audits: Vec<ParamAudit> = Vec::new();
    let mut families: Vec<Value> = Vec::new();
    let blocks = 5u64;
    let mut all_passed = true;

    for family in main_families {
        let audit = Sim::param_audit(*family, split, &protocol.objective_weights, generator)?;
        let family_index = protocol.family_index(family.name());
        let mut oracle_sum = 0.0;
        let mut random_sum = 0.0;
        let mut no_history_sum = 0.0;
        let mut steps_total = 0usize;
        let mut action_sums = [0.0; ACTIONS];
        let mut action_steps = [0usize; ACTIONS];
        let mut oracle_by_action = [0.0; ACTIONS];
        let mut oracle_action_counts = [0usize; ACTIONS];
        for trajectory in 0..trajectories {
            let block = trajectory % blocks;
            let index = trajectory / blocks;
            let seed = protocol.trajectory_seed(split, family_index, block, index);
            let (mut sim, _) = Sim::new_with_audit(
                *family,
                split,
                seed,
                &protocol.objective_weights,
                generator,
            )?;
            for _ in 0..steps {
                let (oracle_action, oracle_utility) = sim.oracle_action();
                let expected = sim.expected_utilities();
                let legal = sim.legal_mask();
                for action in 0..ACTIONS {
                    if legal[action] {
                        action_sums[action] += expected[action];
                        action_steps[action] += 1;
                        oracle_by_action[action] += oracle_utility;
                    }
                }
                oracle_action_counts[oracle_action] += 1;
                oracle_sum += oracle_utility;
                random_sum += sim.random_expected_utility();
                no_history_sum += sim
                    .expected_utilities_without_history()
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                steps_total += 1;
                sim.step(oracle_action)?;
            }
        }
        let mut metrics = summarize(
            protocol,
            oracle_sum,
            random_sum,
            no_history_sum,
            steps_total,
            action_sums,
            action_steps,
            oracle_by_action,
            oracle_action_counts,
        );
        let requires_history = matches!(family.name(), "D03" | "D11");
        if requires_history {
            let history_gain = metrics["history_gain"].as_f64().unwrap_or(0.0);
            let pass = history_gain >= protocol.thresholds.min_information_gain;
            metrics["checks"]["history_gain"] = json!(pass);
        }
        let passed = metrics["checks"]
            .as_object()
            .map(|checks| checks.values().all(|value| value == &json!(true)))
            .unwrap_or(false);
        all_passed &= passed;
        metrics["family"] = json!(family.name());
        metrics["kind"] = json!("main");
        metrics["passed"] = json!(passed);
        metrics["parameter_audit"] = serde_json::to_value(&audit).map_err(|e| e.to_string())?;
        families.push(metrics);
        audits.push(audit);
    }

    for (position, family) in research_families.iter().enumerate() {
        let audit = ResearchSim::param_audit(*family, split, &protocol.objective_weights)?;
        let family_index = 11 + position;
        let mut oracle_sum = 0.0;
        let mut random_sum = 0.0;
        let mut no_history_sum = 0.0;
        let mut steps_total = 0usize;
        let mut action_sums = [0.0; ACTIONS];
        let mut action_steps = [0usize; ACTIONS];
        let mut oracle_by_action = [0.0; ACTIONS];
        let mut oracle_action_counts = [0usize; ACTIONS];
        for trajectory in 0..trajectories {
            let block = trajectory % blocks;
            let index = trajectory / blocks;
            let seed = protocol.trajectory_seed(split, family_index, block, index);
            let (mut sim, _) =
                ResearchSim::new(*family, split, seed, &protocol.objective_weights)?;
            for _ in 0..steps {
                let (oracle_action, oracle_utility) = sim.oracle_action();
                let expected = sim.expected_utilities();
                for action in 0..ACTIONS {
                    action_sums[action] += expected[action];
                    action_steps[action] += 1;
                    oracle_by_action[action] += oracle_utility;
                }
                oracle_action_counts[oracle_action] += 1;
                oracle_sum += oracle_utility;
                random_sum += sim.random_expected_utility();
                no_history_sum += sim
                    .expected_utilities_without_history()
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                steps_total += 1;
                sim.step(oracle_action)?;
            }
        }
        let mut metrics = summarize(
            protocol,
            oracle_sum,
            random_sum,
            no_history_sum,
            steps_total,
            action_sums,
            action_steps,
            oracle_by_action,
            oracle_action_counts,
        );
        if matches!(family, ResearchFamily::T1) {
            let history_gain = metrics["history_gain"].as_f64().unwrap_or(0.0);
            let pass = history_gain >= protocol.thresholds.min_information_gain;
            metrics["checks"]["history_gain"] = json!(pass);
        }
        let passed = metrics["checks"]
            .as_object()
            .map(|checks| checks.values().all(|value| value == &json!(true)))
            .unwrap_or(false);
        all_passed &= passed;
        metrics["family"] = json!(family.name());
        metrics["kind"] = json!("research");
        metrics["passed"] = json!(passed);
        metrics["parameter_audit"] = serde_json::to_value(&audit).map_err(|e| e.to_string())?;
        families.push(metrics);
        audits.push(audit);
    }

    let audit_cap_ok = audits
        .iter()
        .all(|audit| audit.attempts >= 1 && audit.attempts <= audit.cap && audit.cap == 64);
    let fallbacks = audits.iter().filter(|audit| audit.fell_back_to_best).count();
    Ok(json!({
        "schema": "rillml-intelligence-research-pilot-v1",
        "split": split,
        "generator": generator,
        "sample_trajectories": trajectories,
        "sample_steps_per_trajectory": steps,
        "audit_cap": 64,
        "audit_cap_ok": audit_cap_ok,
        "fallback_count": fallbacks,
        "passed": all_passed && audit_cap_ok,
        "families": families,
    }))
}

pub fn default_generator() -> &'static str {
    GENERATOR_V14
}
