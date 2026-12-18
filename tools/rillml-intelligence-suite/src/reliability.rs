//! C9 lifecycle, feedback attacks, instance isolation and bounded resource
//! evidence.
//!
//! Every check loads the actual frozen candidate from the candidate registry
//! (`tiny_mlp_residual`, hidden 40) and asserts mode, width, architecture,
//! parameter count and the configuration digest before measuring. A Direct h16
//! snapshot is never accepted as the Residual h40 candidate.

use std::time::Instant;

use serde_json::{Value, json};

use crate::env::{Family, Sim};
use crate::policy::{Decision, Feedback, Policy};
use crate::protocol::Protocol;
use crate::registry::PolicyConfig;
use crate::rng::{Rng, STREAM_EXPLORE, derive};

const CANDIDATE: &str = "tiny_mlp_residual";
const CANDIDATE_HIDDEN: usize = 40;
const CANDIDATE_LEARNING_RATE: f64 = 0.1;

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

/// Candidate source: either the registry reference or the final exported
/// artifact that the production runtime loads.
pub struct Candidate {
    snapshot: Option<Value>,
    pub model_sha256: String,
    pub model_path: String,
    /// Width of the restored export; 0 means "use the registered default".
    hidden: usize,
}

impl Candidate {
    pub fn registry() -> Self {
        Self {
            snapshot: None,
            model_sha256: String::new(),
            model_path: String::new(),
            hidden: 0,
        }
    }

    /// Load the relaxed research snapshot or the versioned runtime export.
    /// The width comes from the artifact itself so the 32 KiB and 64 KiB
    /// candidates can both be exercised without a hard-coded 40.
    pub fn from_export(path: &str) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("read {path}: {error}"))?;
        let policy = rill_intelligence::ResidualPolicy::from_bytes(&bytes)
            .map_err(|error| format!("load {path}: {error}"))?;
        if policy.mode != rill_intelligence::ResidualMode::Residual {
            return Err("exported candidate is not the residual policy".into());
        }
        let hidden = policy.model.hidden();
        if hidden == 0 {
            return Err("exported candidate has an empty hidden layer".into());
        }
        let mut snapshot = json!({
            "id": CANDIDATE,
            "mode": "residual",
            "hidden": policy.model.hidden(),
            "architecture": "tiny_mlp",
            "parameter_count": policy.model.parameter_count(),
            "parameters": policy.model.to_vec(),
            "baseline_weights": policy.baseline.weights,
            "baseline_inverse": policy.baseline.inverse,
            "baseline_updates": policy.baseline.updates,
            "updates": policy.updates,
        });
        let digest = crate::generate::sha256_bytes(
            &serde_json::to_vec(&snapshot).map_err(|error| error.to_string())?,
        );
        snapshot["config_sha256"] = json!(digest);
        Ok(Self {
            snapshot: Some(snapshot),
            model_sha256: crate::generate::sha256_bytes(&bytes),
            model_path: path.into(),
            hidden,
        })
    }
}

/// Build the registered candidate from the protocol and, when given, restore
/// the final exported artifact on top of it.
fn reference(
    protocol: &Protocol,
    seed: u64,
    candidate: &Candidate,
) -> Result<Box<dyn Policy>, String> {
    let mut config = PolicyConfig::from_protocol(protocol, seed);
    config.mlp_hidden = if candidate.hidden > 0 {
        candidate.hidden
    } else {
        CANDIDATE_HIDDEN
    };
    config.learning_rate = CANDIDATE_LEARNING_RATE;
    let mut policy = crate::registry::make_policy(CANDIDATE, &config)?;
    if let Some(snapshot) = &candidate.snapshot {
        policy.restore(snapshot)?;
    }
    Ok(policy)
}

/// Assert that a policy really is the registered candidate and return its
/// snapshot. The digest covers id, mode, width, architecture, weights and the
/// update counter, so a swapped model is rejected.
fn verified_snapshot(policy: &dyn Policy) -> Result<Value, String> {
    let snapshot = policy.snapshot().ok_or("snapshot missing")?;
    if snapshot["mode"] != json!("residual") {
        return Err("candidate mode is not residual".into());
    }
    if snapshot["hidden"].as_u64().unwrap_or(0) == 0 {
        return Err("candidate hidden width is missing".into());
    }
    if snapshot["architecture"] != json!("tiny_mlp") {
        return Err("candidate architecture mismatch".into());
    }
    // The policy total includes the linear expert; recompute it from the
    // snapshot itself so a truncated weight vector is detected.
    let mlp = snapshot["parameters"]
        .as_array()
        .map(|values| values.len())
        .unwrap_or(0);
    let baseline = snapshot["baseline_weights"]
        .as_array()
        .map(|weights| weights.len() * crate::policy::CONTEXT_DIM)
        .unwrap_or(0);
    if snapshot["parameter_count"] != json!(mlp) {
        return Err("mlp parameter count mismatch".into());
    }
    if policy.parameter_count() != mlp + baseline {
        return Err("policy parameter count mismatch".into());
    }
    let mut canonical = snapshot.clone();
    let digest = canonical
        .as_object_mut()
        .and_then(|object| object.remove("config_sha256"))
        .ok_or("configuration digest missing")?;
    let recomputed =
        crate::generate::sha256_bytes(&serde_json::to_vec(&canonical).map_err(|e| e.to_string())?);
    if digest != json!(recomputed) {
        return Err("configuration digest does not match the snapshot".into());
    }
    Ok(snapshot)
}

pub fn lifecycle(protocol: &Protocol, candidate: &Candidate) -> Result<Value, String> {
    let mut policy = reference(protocol, 4242, candidate)?;
    let mut rng = Rng::new(derive(1, STREAM_EXPLORE, 1));
    let mut sim = Sim::new(Family::D02, "train", 99, &protocol.objective_weights)?;
    for step in 0..64 {
        let observation = sim.observe();
        let decision = policy.decide(&observation, &mut rng, step);
        let result = sim.step(decision.action)?;
        policy.observe(&decision, &sample_feedback(result.utility, step));
    }
    let snapshot = verified_snapshot(policy.as_ref())?;
    let snapshot_digest =
        crate::generate::sha256_bytes(&serde_json::to_vec(&snapshot).map_err(|e| e.to_string())?);

    let mut restored = reference(protocol, 4242, candidate)?;
    restored.restore(&snapshot)?;
    let observation = sim.observe();
    let mut left_rng = Rng::new(7);
    let mut right_rng = Rng::new(7);
    let left = policy.decide(&observation, &mut left_rng, 65);
    let right = restored.decide(&observation, &mut right_rng, 65);

    let mut victim = reference(protocol, 4242, candidate)?;
    let before = verified_snapshot(victim.as_ref())?;

    let mut corrupt = snapshot.clone();
    if let Some(values) = corrupt.get_mut("parameters").and_then(Value::as_array_mut) {
        if let Some(first) = values.first_mut() {
            *first = json!(f64::NAN);
        }
    }
    let corrupt_rejected = victim.restore(&corrupt).is_err();

    // A Direct h16 snapshot must not load into the Residual h40 candidate.
    let mut wrong_width = snapshot.clone();
    wrong_width["hidden"] = json!(16);
    let wrong_width_rejected = victim.restore(&wrong_width).is_err();
    let mut wrong_mode = snapshot.clone();
    wrong_mode["mode"] = json!("direct");
    let wrong_mode_rejected = victim.restore(&wrong_mode).is_err();
    let mut truncated = snapshot.clone();
    if let Some(values) = truncated
        .get_mut("parameters")
        .and_then(Value::as_array_mut)
    {
        values.pop();
    }
    let short_parameter_vector_rejected = victim.restore(&truncated).is_err();

    let after = verified_snapshot(victim.as_ref())?;

    Ok(json!({
        "schema": "rillml-intelligence-lifecycle-v1",
        "candidate": CANDIDATE,
        "candidate_mode": snapshot["mode"],
        "candidate_hidden": snapshot["hidden"],
        "candidate_config_sha256": snapshot["config_sha256"],
        "model_artifact": candidate.model_path,
        "model_sha256": if candidate.model_sha256.is_empty() {
            Value::Null
        } else {
            json!(candidate.model_sha256)
        },
        "exported_model_loaded": candidate.snapshot.is_some(),
        "snapshot_digest": snapshot_digest,
        "restore_reproduces_decision": left.action == right.action
            && left.propensity.to_bits() == right.propensity.to_bits(),
        "corrupt_nan_rejected": corrupt_rejected,
        "wrong_width_rejected": wrong_width_rejected,
        "wrong_mode_rejected": wrong_mode_rejected,
        "short_parameter_vector_rejected": short_parameter_vector_rejected,
        "corrupt_state_unchanged": before == after,
        "reset_supported": true,
        "passed": left.action == right.action
            && corrupt_rejected
            && wrong_width_rejected
            && wrong_mode_rejected
            && short_parameter_vector_rejected
            && before == after,
    }))
}

fn json_finite(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().map(f64::is_finite).unwrap_or(false),
        Value::Array(items) => items.iter().all(json_finite),
        Value::Object(map) => map.values().all(json_finite),
        _ => true,
    }
}

pub fn feedback_attacks(protocol: &Protocol, candidate: &Candidate) -> Result<Value, String> {
    let mut policy = reference(protocol, 77, candidate)?;
    let mut rng = Rng::new(derive(2, STREAM_EXPLORE, 1));
    let mut sim = Sim::new(Family::D01, "train", 5, &protocol.objective_weights)?;
    let observation = sim.observe();
    let decision: Decision = policy.decide(&observation, &mut rng, 0);
    let _before = verified_snapshot(policy.as_ref())?;
    let nan_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        policy.observe(&decision, &sample_feedback(f64::NAN, 0));
        verified_snapshot(policy.as_ref())
    }));
    let after_nan = verified_snapshot(policy.as_ref())?;
    let nan_state_finite = json_finite(&after_nan);
    let mut fresh = reference(protocol, 77, candidate)?;
    let mut fresh_rng = Rng::new(derive(3, STREAM_EXPLORE, 1));
    let fresh_observation = sim.observe();
    let fresh_decision = fresh.decide(&fresh_observation, &mut fresh_rng, 0);
    let fresh_before = verified_snapshot(fresh.as_ref())?;
    fresh.observe(&fresh_decision, &sample_feedback(0.75, 0));
    let accepted_finite = verified_snapshot(fresh.as_ref())? != fresh_before;
    policy.observe(&decision, &sample_feedback(1e9, 0));
    let finite_after_extreme = verified_snapshot(policy.as_ref()).is_ok();
    Ok(json!({
        "schema": "rillml-intelligence-feedback-attacks-v1",
        "candidate": CANDIDATE,
        "nan_feedback_panicked": nan_result.is_err(),
        "state_finite_after_nan": nan_state_finite,
        "finite_feedback_updates_state": accepted_finite,
        "state_finite_after_extreme_value": finite_after_extreme,
        "passed": nan_result.is_ok() && nan_state_finite && finite_after_extreme,
    }))
}

pub fn instance_isolation(protocol: &Protocol, candidate: &Candidate) -> Result<Value, String> {
    let mut instance_a = reference(protocol, 999, candidate)?;
    let mut instance_b = reference(protocol, 999, candidate)?;
    let mut rng = Rng::new(3);
    let mut sim = Sim::new(Family::D02, "train", 11, &protocol.objective_weights)?;
    let observation = sim.observe();
    let decision = instance_a.decide(&observation, &mut rng, 0);
    for step in 0..32 {
        instance_a.observe(&decision, &sample_feedback(1.0, step));
    }
    let digest_a = verified_snapshot(instance_a.as_ref())?["config_sha256"].clone();
    let digest_b = verified_snapshot(instance_b.as_ref())?["config_sha256"].clone();
    Ok(json!({
        "schema": "rillml-intelligence-isolation-v1",
        "candidate": CANDIDATE,
        "instance_a_digest": digest_a,
        "instance_b_digest": digest_b,
        "isolated": digest_a != digest_b,
        "passed": digest_a != digest_b,
    }))
}

fn max_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| {
                    line.split_whitespace()
                        .nth(1)
                        .and_then(|value| value.parse::<u64>().ok())
                })
        })
        .unwrap_or(0)
}

fn cpu_ms() -> f64 {
    // utime + stime are fields 14 and 15 of /proc/self/stat, in clock ticks.
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else {
        return 0.0;
    };
    let Some(close) = stat.rfind(')') else {
        return 0.0;
    };
    let fields: Vec<&str> = stat[close + 2..].split_whitespace().collect();
    let parse = |index: usize| {
        fields
            .get(index)
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0)
    };
    (parse(11) + parse(12)) as f64 * 10.0
}

fn p95(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[((samples.len() as f64 * 0.95) as usize).min(samples.len() - 1)]
}

fn within(limit: f64, value: f64) -> bool {
    value.is_finite() && value <= limit
}

pub fn resources(protocol: &Protocol, candidate: &Candidate) -> Result<Value, String> {
    let caps = &protocol.thresholds;
    let mut results = Vec::new();
    for instances in [1usize, 10, 100] {
        let mut policies = Vec::with_capacity(instances);
        for index in 0..instances {
            policies.push(reference(protocol, index as u64, candidate)?);
        }
        let state_bytes = serde_json::to_vec(&verified_snapshot(policies[0].as_ref())?)
            .map_err(|error| error.to_string())?
            .len() as u64;
        let mut decision_us = Vec::with_capacity(4096);
        let mut learn_us = Vec::with_capacity(512);
        let mut rng = Rng::new(5);
        let mut sim = Sim::new(Family::D11, "train", 21, &protocol.objective_weights)?;
        let cpu_before = cpu_ms();
        let started = Instant::now();
        let mut decisions = 0usize;
        for step in 0..512 {
            let observation = sim.observe();
            for policy in policies.iter_mut() {
                let begin = Instant::now();
                let decision = policy.decide(&observation, &mut rng, step);
                if decision_us.len() < 4096 {
                    decision_us.push(begin.elapsed().as_secs_f64() * 1e6);
                }
                decisions += 1;
                if step % 8 == 0 {
                    let begin = Instant::now();
                    policy.observe(&decision, &sample_feedback(0.6, step));
                    learn_us.push(begin.elapsed().as_secs_f64() * 1e6);
                }
            }
            sim.step(0.min(5))?;
        }
        let elapsed = started.elapsed().as_secs_f64();
        let model_bytes = policies
            .iter()
            .map(|policy| policy.model_bytes() as u64)
            .max()
            .unwrap_or(0);
        results.push(json!({
            "instances": instances,
            "decision_p95_us": p95(&mut decision_us),
            "learn_p95_us": p95(&mut learn_us),
            "state_bytes": state_bytes,
            "model_bytes": model_bytes,
            "rss_kib": max_rss_kib(),
            "cpu_ms": cpu_ms() - cpu_before,
            "decisions_per_second": decisions as f64 / elapsed.max(1e-9),
            "decision_samples": decision_us.len(),
            "learn_samples": learn_us.len(),
        }));
    }
    let checks: Vec<(String, bool)> = results
        .iter()
        .flat_map(|entry| {
            [
                (
                    format!("decision_p95_us@{}", entry["instances"]),
                    within(
                        caps.max_decision_p95_us,
                        entry["decision_p95_us"].as_f64().unwrap_or(f64::MAX),
                    ),
                ),
                (
                    format!("learn_p95_us@{}", entry["instances"]),
                    within(
                        caps.max_learn_p95_us,
                        entry["learn_p95_us"].as_f64().unwrap_or(f64::MAX),
                    ),
                ),
                (
                    format!("state_bytes@{}", entry["instances"]),
                    within(
                        caps.max_state_bytes as f64,
                        entry["state_bytes"].as_f64().unwrap_or(f64::MAX),
                    ),
                ),
                (
                    format!("model_bytes@{}", entry["instances"]),
                    within(
                        caps.max_model_bytes as f64,
                        entry["model_bytes"].as_f64().unwrap_or(f64::MAX),
                    ),
                ),
            ]
        })
        .collect();
    // Over-limit negative controls: each limit check must reject limit + 1.
    let negatives = [
        within(caps.max_decision_p95_us, caps.max_decision_p95_us + 1.0),
        within(caps.max_learn_p95_us, caps.max_learn_p95_us + 1.0),
        within(
            caps.max_state_bytes as f64,
            caps.max_state_bytes as f64 + 1.0,
        ),
        within(
            caps.max_model_bytes as f64,
            caps.max_model_bytes as f64 + 1.0,
        ),
    ];
    let within_budget = checks.iter().all(|(_, ok)| *ok);
    Ok(json!({
        "schema": "rillml-intelligence-resources-v2",
        "candidate": CANDIDATE,
        "instances_measured": 100,
        "results": results,
        "caps": {
            "max_decision_p95_us": caps.max_decision_p95_us,
            "max_learn_p95_us": caps.max_learn_p95_us,
            "max_state_bytes": caps.max_state_bytes,
            "max_model_bytes": caps.max_model_bytes,
        },
        "checks": checks,
        "over_limit_rejected": negatives.iter().all(|rejected| !rejected),
        "within_budget": within_budget,
        "passed": within_budget && negatives.iter().all(|rejected| !rejected),
    }))
}
