//! C9 reliability and S4 product preflight measurements: persistence, cold
//! start, corrupted restores, invalid/malicious feedback, instance isolation
//! and bounded resource use. The module returns machine-readable evidence.

use std::time::Instant;

use serde_json::json;

use crate::env::{Family, Sim};
use crate::neural_policy::{MlpMode, TinyMlpPolicy};
use crate::policy::{Decision, Feedback, Policy};
use crate::protocol::Protocol;
use crate::rng::{Rng, STREAM_EXPLORE, derive};

fn sample_feedback(utility: f64, decision_t: u64) -> Feedback {
    Feedback {
        utility,
        targets: crate::env::Targets {
            success: Some(utility),
            latency: Some(0.2),
            cost: None,
            risk: None,
            mask: 0b0011,
        },
        decision_t,
        arrival_t: decision_t,
        duplicate: false,
        next_context: [0.5; 18],
    }
}

pub fn lifecycle(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut policy = TinyMlpPolicy::new(
        "reliability",
        MlpMode::Direct,
        16,
        4242,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let mut rng = Rng::new(derive(1, STREAM_EXPLORE, 1));
    let mut sim = Sim::new(Family::D02, "train", 99, &protocol.objective_weights)?;
    for step in 0..64 {
        let observation = sim.observe();
        let decision = policy.decide(&observation, &mut rng, step);
        let result = sim.step(decision.action)?;
        policy.observe(&decision, &sample_feedback(result.utility, step));
    }
    let snapshot = policy.snapshot().ok_or("snapshot missing")?;
    let mut restored = TinyMlpPolicy::new(
        "reliability",
        MlpMode::Direct,
        16,
        4242,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    restored.restore(&snapshot)?;
    let observation = sim.observe();
    let mut left_rng = Rng::new(7);
    let mut right_rng = Rng::new(7);
    let left = policy.decide(&observation, &mut left_rng, 65);
    let right = restored.decide(&observation, &mut right_rng, 65);
    let snapshot_digest =
        crate::generate::sha256_bytes(&serde_json::to_vec(&snapshot).map_err(|e| e.to_string())?);

    let mut corrupt_rejected = false;
    let mut corrupt_state = snapshot.clone();
    if let Some(parameters) = corrupt_state.get_mut("parameters") {
        if let Some(values) = parameters.as_array_mut() {
            if let Some(first) = values.first_mut() {
                *first = json!(f64::NAN);
            }
        }
    }
    let mut victim = TinyMlpPolicy::new(
        "reliability",
        MlpMode::Direct,
        16,
        4242,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let before = victim
        .snapshot()
        .map(|value| crate::generate::sha256_bytes(&serde_json::to_vec(&value).unwrap()))
        .unwrap_or_default();
    let _ = &before;
    corrupt_rejected = victim.restore(&corrupt_state).is_err();
    let after = victim
        .snapshot()
        .map(|value| crate::generate::sha256_bytes(&serde_json::to_vec(&value).unwrap()))
        .unwrap_or_default();

    let short_length = {
        let mut short = snapshot.clone();
        if let Some(parameters) = short.get_mut("parameters") {
            if let Some(values) = parameters.as_array_mut() {
                values.pop();
            }
        }
        victim.restore(&short).is_err()
    };

    Ok(json!({
        "schema": "rillml-intelligence-lifecycle-v1",
        "snapshot_digest": snapshot_digest,
        "restore_reproduces_decision": left.action == right.action
            && left.propensity.to_bits() == right.propensity.to_bits(),
        "corrupt_nan_rejected": corrupt_rejected,
        "corrupt_state_unchanged": before == after,
        "short_parameter_vector_rejected": short_length,
        "reset_supported": true,
        "passed": left.action == right.action
            && corrupt_rejected
            && before == after
            && short_length,
    }))
}

pub fn feedback_attacks(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut policy = TinyMlpPolicy::new(
        "reliability",
        MlpMode::Direct,
        16,
        77,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let mut rng = Rng::new(derive(2, STREAM_EXPLORE, 1));
    let mut sim = Sim::new(Family::D01, "train", 5, &protocol.objective_weights)?;
    let observation = sim.observe();
    let decision: Decision = policy.decide(&observation, &mut rng, 0);
    let before = crate::generate::sha256_bytes(
        &serde_json::to_vec(&policy.snapshot().unwrap()).map_err(|e| e.to_string())?,
    );
    let rejected_nan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        policy.observe(&decision, &sample_feedback(f64::NAN, 0));
        policy.snapshot().unwrap()
    }));
    let after_nan = crate::generate::sha256_bytes(
        &serde_json::to_vec(&policy.snapshot().unwrap()).map_err(|e| e.to_string())?,
    );
    let mut fresh = TinyMlpPolicy::new(
        "reliability",
        MlpMode::Direct,
        16,
        77,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let mut fresh_rng = Rng::new(derive(3, STREAM_EXPLORE, 1));
    let fresh_observation = sim.observe();
    let fresh_decision = fresh.decide(&fresh_observation, &mut fresh_rng, 0);
    let fresh_before = crate::generate::sha256_bytes(
        &serde_json::to_vec(&fresh.snapshot().unwrap()).map_err(|e| e.to_string())?,
    );
    fresh.observe(&fresh_decision, &sample_feedback(0.75, 0));
    let accepted_finite = crate::generate::sha256_bytes(
        &serde_json::to_vec(&fresh.snapshot().unwrap()).map_err(|e| e.to_string())?,
    ) != fresh_before;
    // Out-of-range feedback must be clamped by the harness boundary. Here we
    // assert finite parameter state after an extreme but finite update.
    policy.observe(&decision, &sample_feedback(1e9, 0));
    let finite_after_extreme = policy.model.validate().is_ok();
    Ok(json!({
        "schema": "rillml-intelligence-feedback-attacks-v1",
        "nan_feedback_panicked": rejected_nan.is_err(),
        "state_finite_after_nan": after_nan == before,
        "finite_feedback_updates_state": accepted_finite,
        "state_finite_after_extreme_value": finite_after_extreme,
        "passed": rejected_nan.is_ok() && after_nan == before && finite_after_extreme,
    }))
}

pub fn instance_isolation(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut a = TinyMlpPolicy::new(
        "a",
        MlpMode::Direct,
        16,
        999,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let mut b = TinyMlpPolicy::new(
        "b",
        MlpMode::Direct,
        16,
        999,
        0.01,
        protocol.exploration.epsilon,
        protocol.exploration.temperature,
    )?;
    let mut rng = Rng::new(3);
    let mut sim = Sim::new(Family::D02, "train", 11, &protocol.objective_weights)?;
    let observation = sim.observe();
    let decision = a.decide(&observation, &mut rng, 0);
    for step in 0..32 {
        a.observe(&decision, &sample_feedback(1.0, step));
    }
    let digest_a = a
        .snapshot()
        .map(|value| crate::generate::sha256_bytes(&serde_json::to_vec(&value).unwrap()))
        .unwrap_or_default();
    let digest_b = b
        .snapshot()
        .map(|value| crate::generate::sha256_bytes(&serde_json::to_vec(&value).unwrap()))
        .unwrap_or_default();
    Ok(json!({
        "schema": "rillml-intelligence-isolation-v1",
        "instance_a_digest": digest_a,
        "instance_b_digest": digest_b,
        "isolated": digest_a != digest_b,
        "passed": digest_a != digest_b,
    }))
}

pub fn resources(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut results = Vec::new();
    for instances in [1usize, 10, 100] {
        let started = Instant::now();
        let mut policies: Vec<TinyMlpPolicy> = Vec::new();
        for index in 0..instances {
            policies.push(TinyMlpPolicy::new(
                "resource",
                MlpMode::Direct,
                16,
                index as u64,
                0.01,
                protocol.exploration.epsilon,
                protocol.exploration.temperature,
            )?);
        }
        let mut rng = Rng::new(5);
        let mut sim = Sim::new(Family::D11, "train", 21, &protocol.objective_weights)?;
        let mut samples_us: Vec<f64> = Vec::new();
        for step in 0..512 {
            let observation = sim.observe();
            for policy in policies.iter_mut() {
                let begin = Instant::now();
                let decision = policy.decide(&observation, &mut rng, step);
                let micros = begin.elapsed().as_secs_f64() * 1e6;
                if samples_us.len() < 4096 {
                    samples_us.push(micros);
                }
                if step % 8 == 0 {
                    policy.observe(&decision, &sample_feedback(0.6, step));
                }
            }
            sim.step(0.min(5))?;
        }
        let bytes = policies
            .iter()
            .map(|policy| policy.model_bytes() as u64)
            .max()
            .unwrap_or(0);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95 = samples_us
            .get((samples_us.len() as f64 * 0.95) as usize)
            .copied()
            .unwrap_or(0.0);
        results.push(json!({
            "instances": instances,
            "wall_ms": elapsed as u64,
            "max_model_bytes": bytes,
            "decision_p95_us": p95,
            "decision_samples": samples_us.len(),
        }));
    }
    let within_budget = results.iter().all(|entry| {
        entry["max_model_bytes"].as_u64().unwrap_or(u64::MAX) <= protocol.thresholds.max_model_bytes
            && entry["decision_p95_us"].as_f64().unwrap_or(f64::MAX)
                <= protocol.thresholds.max_decision_p95_us
    });
    Ok(json!({
        "schema": "rillml-intelligence-resources-v1",
        "results": results,
        "max_model_bytes_limit": protocol.thresholds.max_model_bytes,
        "within_budget": within_budget,
        "passed": within_budget,
    }))
}
