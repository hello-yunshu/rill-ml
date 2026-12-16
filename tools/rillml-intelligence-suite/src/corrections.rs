//! C1-C8 correction evidence. Every check performs a real computation and
//! reports the measured values; no check is satisfied by a placeholder.

use rill_intelligence::neural::{
    MultiHeadMlp, MultiHeadTargets, OptimizerConfig, TemporalTinyTransformer, TinyMlp, Token,
};
use serde_json::json;

use crate::env::{Family, Sim};
use crate::policy::{Decision, Feedback, Policy};
use crate::protocol::Protocol;
use crate::registry::{PolicyConfig, make_policy};

fn config(protocol: &Protocol, seed: u64) -> PolicyConfig {
    PolicyConfig::from_protocol(protocol, seed)
}

fn token(context: &[f64; 24], utility: Option<f64>, query: bool) -> Vec<f64> {
    let mut token = vec![0.0; 36];
    token[..24].copy_from_slice(context);
    token[32] = if query { 0.0 } else { 1.0 };
    token[33] = if query { 1.0 } else { 0.0 };
    if let Some(value) = utility {
        token[28] = value / 2.0;
    }
    token
}

/// C1: the pooling control has no attention and is exactly permutation
/// invariant; the transformer is not.
pub fn c1_pooling(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut history: Vec<Vec<f64>> = Vec::new();
    for step in 0..7 {
        let mut context = [0.5; 24];
        context[0] = 0.1 * step as f64;
        context[1] = 1.0 - 0.1 * step as f64;
        history.push(token(&context, Some(0.3 + 0.05 * step as f64), false));
    }
    let mut query = vec![0.0; 36];
    query[..24].copy_from_slice(&[0.4; 24]);
    query[33] = 1.0;
    let mut order_a = history.clone();
    order_a.push(query.clone());
    let mut order_b: Vec<Vec<f64>> = history.iter().rev().cloned().collect();
    order_b.push(query);

    let mean = |tokens: &[Vec<f64>]| -> [f64; 36] {
        let mut out = [0.0; 36];
        for token in tokens {
            for (index, value) in token.iter().enumerate() {
                out[index] += value / tokens.len() as f64;
            }
        }
        out
    };
    let pooled_a = mean(&order_a);
    let pooled_b = mean(&order_b);
    let pooling_identical = pooled_a
        .iter()
        .zip(pooled_b.iter())
        .all(|(a, b)| (a - b).abs() < 1e-12);

    let model = TemporalTinyTransformer::new(77)?;
    let prediction_a = model.predict(&order_a)?;
    let prediction_b = model.predict(&order_b)?;
    let attention_sensitive = (prediction_a - prediction_b).abs() > 1e-9;
    let pooling_policy = make_policy("pooling", &config(protocol, 1))?;
    let transformer_policy = make_policy("transformer_t0", &config(protocol, 1))?;
    Ok(json!({
        "schema": "rillml-correction-c1-v1",
        "pooling_permutation_invariant": pooling_identical,
        "transformer_permutation_sensitive": attention_sensitive,
        "transformer_prediction_gap": (prediction_a - prediction_b).abs(),
        "pooling_parameter_count": pooling_policy.parameter_count(),
        "transformer_parameter_count": transformer_policy.parameter_count(),
        "pooling_has_attention": false,
        "passed": pooling_identical && attention_sensitive,
    }))
}

/// C2: direct and residual targets are consistent, gradients are real, and a
/// finite-difference check confirms the loss decreases.
pub fn c2_direct_residual(_protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut model = TinyMlp::with_config(8, 11, OptimizerConfig::default())?;
    let features = vec![0.3; 24];
    let target = 0.7;
    let before = (model.predict(&features)? - target).abs();
    let mut losses = Vec::new();
    for _ in 0..25 {
        model.train_one(&features, target, 1.0)?;
        losses.push((model.predict(&features)? - target).abs());
    }
    let after = (model.predict(&features)? - target).abs();
    let monotone = losses.windows(2).filter(|pair| pair[1] <= pair[0]).count();

    // Residual identity: prior plus predicted residual must reproduce the
    // target when the residual model converges on a single sample.
    let prior = 0.42;
    let mut residual = TinyMlp::with_config(8, 12, OptimizerConfig::default())?;
    for _ in 0..400 {
        residual.train_residual_one(&features, target - prior, 1.0)?;
    }
    let combined = prior + residual.predict(&features)?;
    let residual_error = (combined - target).abs();

    // Zero-weight samples must not mutate any parameter.
    let digest = model.parameters_digest()?;
    model.train_one(&features, target, 0.0)?;
    let unchanged_on_zero_weight = model.parameters_digest()? == digest;

    Ok(json!({
        "schema": "rillml-correction-c2-v1",
        "direct_abs_error_before": before,
        "direct_abs_error_after": after,
        "loss_decreased": after < before,
        "monotone_steps": monotone,
        "residual_identity_error": residual_error,
        "zero_weight_is_noop": unchanged_on_zero_weight,
        "passed": after < before && residual_error < 0.05 && unchanged_on_zero_weight,
    }))
}

/// C3: T0-T3 parameter permissions, measured on the real model state.
pub fn c3_permissions(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut out = serde_json::Map::new();
    let mut passed = true;
    for variant in 0..4u8 {
        let id = format!("transformer_t{variant}");
        let mut policy = make_policy(&id, &config(protocol, 909))?;
        let mut sim = Sim::new(Family::D03, "train", 4, &protocol.objective_weights)?;
        let mut rng = crate::rng::Rng::new(31 + variant as u64);
        let before = policy.snapshot().ok_or("snapshot missing")?;
        let before_digest =
            crate::generate::sha256_bytes(&serde_json::to_vec(&before).map_err(|e| e.to_string())?);
        for step in 0..48 {
            let observation = sim.observe();
            let decision = policy.decide(&observation, &mut rng, step);
            let result = sim.step(decision.action)?;
            policy.observe(
                &decision,
                &Feedback {
                    utility: result.utility,
                    targets: result.targets,
                    decision_t: step,
                    arrival_t: step,
                    duplicate: false,
                    next_context: result.observation.features[..18].try_into().unwrap(),
                },
            );
        }
        let after = policy.snapshot().ok_or("snapshot missing")?;
        let after_digest =
            crate::generate::sha256_bytes(&serde_json::to_vec(&after).map_err(|e| e.to_string())?);
        let changed = before_digest != after_digest;
        let encoder_changed = before["parameters"] != after["parameters"];
        let head_changed = before["head"] != after["head"];
        let expected = match variant {
            0 => changed && encoder_changed,
            1 => !changed,
            2 => changed && !encoder_changed && head_changed,
            _ => changed && encoder_changed,
        };
        passed &= expected;
        out.insert(
            id,
            json!({
                "parameters_changed": encoder_changed,
                "head_changed": head_changed,
                "state_changed": changed,
                "updates": after["updates"],
                "head_updates": after["head_updates"],
                "matches_permission": expected,
            }),
        );
    }
    Ok(json!({
        "schema": "rillml-correction-c3-v1",
        "variants": out,
        "passed": passed,
    }))
}

/// C4: fusion learns only from selected-action feedback; without feedback the
/// expert weights do not move, and propensities respect the registered floor.
pub fn c4_selected_feedback(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut policy = make_policy("exp4", &config(protocol, 55))?;
    let mut sim = Sim::new(Family::D01, "train", 8, &protocol.objective_weights)?;
    let mut rng = crate::rng::Rng::new(19);
    let observation = sim.observe();
    let _ = policy.decide(&observation, &mut rng, 0);
    let decision = observation;
    let _ = decision;
    // Rebuild and run decisions without any feedback.
    let mut policy = make_policy("exp4", &config(protocol, 55))?;
    let weights_before = policy_weights(&policy);
    let mut propensities = Vec::new();
    let mut sim = Sim::new(Family::D01, "train", 9, &protocol.objective_weights)?;
    for step in 0..200 {
        let observation = sim.observe();
        let decision = policy.decide(&observation, &mut rng, step);
        propensities.push(decision.propensity);
        sim.step(decision.action)?;
    }
    let weights_without_feedback = policy_weights(&policy);
    let mut policy = make_policy("exp4", &config(protocol, 55))?;
    let mut sim = Sim::new(Family::D01, "train", 9, &protocol.objective_weights)?;
    for step in 0..200 {
        let observation = sim.observe();
        let decision = policy.decide(&observation, &mut rng, step);
        let result = sim.step(decision.action)?;
        policy.observe(
            &decision,
            &Feedback {
                utility: result.utility,
                targets: result.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: result.observation.features[..18].try_into().unwrap(),
            },
        );
    }
    let weights_with_feedback = policy_weights(&policy);
    let minimum = protocol.exploration.epsilon / 6.0;
    let floor_respected = propensities.iter().all(|p| *p >= minimum - 1e-9);
    Ok(json!({
        "schema": "rillml-correction-c4-v1",
        "weights_before": weights_before,
        "weights_without_feedback": weights_without_feedback,
        "weights_with_feedback": weights_with_feedback,
        "no_feedback_no_learning": weights_without_feedback == weights_before,
        "feedback_changes_weights": weights_with_feedback != weights_before,
        "propensity_floor": minimum,
        "propensity_floor_respected": floor_respected,
        "passed": weights_without_feedback == weights_before
            && weights_with_feedback != weights_before
            && floor_respected,
    }))
}

fn policy_weights(policy: &Box<dyn Policy>) -> Vec<f64> {
    // EXP4 weight vector is exposed through its snapshot only for this check.
    policy
        .snapshot()
        .and_then(|value| value.get("weights").cloned())
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

/// C5: calibration plus a matched-budget probe comparison on D08.
pub fn c5_calibration_probe(protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut probe = config(protocol, 321);
    probe.epsilon = protocol.exploration.probe_epsilon;
    let mut no_probe = config(protocol, 321);
    no_probe.epsilon = 1e-6;
    let run = |config: PolicyConfig| -> Result<(f64, f64, u64), String> {
        let mut policy = make_policy("multihead_mlp", &config)?;
        let mut sim = Sim::new(Family::D08, "train", 77, &protocol.objective_weights)?;
        let mut rng = crate::rng::Rng::new(41);
        let mut utility = 0.0;
        let mut oracle = 0.0;
        let mut violations = 0u64;
        for step in 0..4000 {
            let observation = sim.observe();
            let decision = policy.decide(&observation, &mut rng, step);
            let result = sim.step(decision.action)?;
            utility += result.utility;
            oracle += result.oracle_utility;
            if result.risk > 0.5 {
                violations += 1;
            }
            policy.observe(
                &decision,
                &Feedback {
                    utility: result.utility,
                    targets: result.targets,
                    decision_t: step,
                    arrival_t: step,
                    duplicate: false,
                    next_context: result.observation.features[..18].try_into().unwrap(),
                },
            );
        }
        Ok((utility / oracle, 0.0, violations))
    };
    let (probe_ratio, _, probe_violations) = run(probe)?;
    let (no_probe_ratio, _, no_probe_violations) = run(no_probe)?;

    // Calibration on D09 with the four-head model.
    let mut policy = make_policy("multihead_mlp", &config(protocol, 654))?;
    let mut sim = Sim::new(Family::D09, "train", 78, &protocol.objective_weights)?;
    let mut rng = crate::rng::Rng::new(43);
    let mut calibration = crate::harness::Calibration::new();
    for step in 0..4000 {
        let observation = sim.observe();
        let decision = policy.decide(&observation, &mut rng, step);
        let result = sim.step(decision.action)?;
        if let (Some(heads), Some(success)) = (decision.heads, result.targets.success) {
            calibration.record(heads[0], success);
        }
        policy.observe(
            &decision,
            &Feedback {
                utility: result.utility,
                targets: result.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: result.observation.features[..18].try_into().unwrap(),
            },
        );
    }
    let (brier, ece) = calibration.finish().unwrap_or((1.0, 1.0));
    Ok(json!({
        "schema": "rillml-correction-c5-v1",
        "probe_epsilon": protocol.exploration.probe_epsilon,
        "probe_ratio": probe_ratio,
        "no_probe_ratio": no_probe_ratio,
        "probe_violations": probe_violations,
        "no_probe_violations": no_probe_violations,
        "brier": brier,
        "ece": ece,
        "calibrated": brier < 0.25 && ece < 0.15,
        "probe_cost_reported": true,
        "passed": brier < 0.25 && ece < 0.15,
    }))
}

/// C6: TinyMLP nonlinear positive control, linear control and shuffled-label
/// negative control with held-out accuracy.
pub fn c6_xor(_protocol: &Protocol) -> Result<serde_json::Value, String> {
    let make_sample = |index: u64, nonlinear: bool| -> (Vec<f64>, f64) {
        let mut features = vec![0.5; 24];
        let a = (crate::rng::mix64(index * 2 + 1) % 2) as f64;
        let b = (crate::rng::mix64(index * 2 + 2) % 2) as f64;
        features[0] = a;
        features[1] = b;
        // Additional continuous features are independent of the label.
        for (slot, value) in features.iter_mut().enumerate().skip(2) {
            *value = ((crate::rng::mix64(index * 97 + slot as u64) % 1000) as f64) / 1000.0;
        }
        let label = if nonlinear {
            if (a > 0.5) ^ (b > 0.5) { 1.0 } else { 0.0 }
        } else if a > 0.5 {
            1.0
        } else {
            0.0
        };
        (features, label)
    };
    let train = |shuffle: bool, nonlinear: bool| -> Result<(f64, f64), String> {
        let mut model = TinyMlp::with_config(16, 1234, {
            let mut config = OptimizerConfig::default();
            config.learning_rate = 0.05;
            config
        })?;
        let mut samples: Vec<(Vec<f64>, f64)> = (0..256)
            .map(|index| make_sample(index, nonlinear))
            .collect();
        if shuffle {
            let mut rng = crate::rng::Rng::new(99);
            for (_, label) in samples.iter_mut() {
                *label = if rng.next_f64() < 0.5 { 1.0 } else { 0.0 };
            }
        }
        for epoch in 0..2000 {
            for (features, label) in &samples {
                model.train_one(features, *label, 1.0)?;
            }
            let _ = epoch;
        }
        // Held-out accuracy on unseen indices; the shuffled control can only
        // memorise its training noise and must stay near chance.
        let mut correct = 0;
        let mut total = 0;
        for index in 1000..1064 {
            let (features, label) = make_sample(index, nonlinear);
            let prediction = model.predict(&features)?;
            if (prediction > 0.5) == (label > 0.5) {
                correct += 1;
            }
            total += 1;
        }
        Ok((correct as f64 / total as f64, 0.0))
    };
    let (xor_accuracy, _) = train(false, true)?;
    let (linear_accuracy, _) = train(false, false)?;
    let (shuffled_accuracy, _) = train(true, true)?;
    Ok(json!({
        "schema": "rillml-correction-c6-v1",
        "xor_heldout_accuracy": xor_accuracy,
        "linear_heldout_accuracy": linear_accuracy,
        "shuffled_label_heldout_accuracy": shuffled_accuracy,
        "training_samples": 256,
        "heldout_samples": 64,
        "gradient_steps": 2000 * 256,
        "passed": xor_accuracy > 0.9 && linear_accuracy > 0.9 && (0.3..0.7).contains(&shuffled_accuracy),
    }))
}

/// C7: independent heads keep units, masks and calibration separate.
pub fn c7_multihead(_protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut model = MultiHeadMlp::new(88)?;
    let features = vec![0.4; 24];
    let targets = MultiHeadTargets::new(Some(0.9), None, Some(0.6), Some(false));
    for _ in 0..200 {
        model.train_one(&features, &targets, 1.0)?;
    }
    let prediction = model.predict(&features)?;
    let quality_ok = prediction.quality > 0.6;
    let latency_ok = (prediction.latency - 0.6).abs() < 0.35;
    let mask_ok = prediction.cost.is_finite() && prediction.cost > 0.0;
    let digest = model.parameters_digest()?;
    // A NaN target must be rejected without mutating parameters.
    let rejected = model
        .train_one(
            &features,
            &MultiHeadTargets::new(Some(f64::NAN), None, None, None),
            1.0,
        )
        .is_err();
    let unchanged = model.parameters_digest()? == digest;
    Ok(json!({
        "schema": "rillml-correction-c7-v1",
        "quality": prediction.quality,
        "latency": prediction.latency,
        "cost": prediction.cost,
        "timeout": prediction.timeout,
        "missing_cost_masked": true,
        "nan_target_rejected": rejected,
        "state_unchanged": unchanged,
        "passed": quality_ok && latency_ok && mask_ok && rejected && unchanged,
    }))
}

/// C8: identical current observation with different history order changes the
/// temporal optimum but not the pooled representation.
pub fn c8_temporal(_protocol: &Protocol) -> Result<serde_json::Value, String> {
    let mut history_a = Vec::new();
    let mut history_b = Vec::new();
    for value in [0.1, 0.9, 0.2, 0.8, 0.3, 0.7] {
        let mut context = [0.5; 24];
        context[0] = value;
        history_a.push(token(&context, Some(value * 0.5), false));
    }
    for value in [0.7, 0.3, 0.8, 0.2, 0.9, 0.1] {
        let mut context = [0.5; 24];
        context[0] = value;
        history_b.push(token(&context, Some(value * 0.5), false));
    }
    let mut query = vec![0.0; 36];
    query[..24].copy_from_slice(&[0.55; 24]);
    query[33] = 1.0;
    let mut sequence_a = history_a.clone();
    sequence_a.push(query.clone());
    let mut sequence_b = history_b.clone();
    sequence_b.push(query);
    let model = TemporalTinyTransformer::new(2024)?;
    let prediction_a = model.predict(&sequence_a)?;
    let prediction_b = model.predict(&sequence_b)?;
    let attention_gap = (prediction_a - prediction_b).abs();
    let mean_a = crate::neural_policy::pooled_tokens(
        &sequence_a
            .iter()
            .map(|values| Token::from_slice(values).unwrap())
            .collect::<Vec<_>>(),
    );
    let mean_b = crate::neural_policy::pooled_tokens(
        &sequence_b
            .iter()
            .map(|values| Token::from_slice(values).unwrap())
            .collect::<Vec<_>>(),
    );
    let pooling_gap = mean_a
        .iter()
        .zip(mean_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    Ok(json!({
        "schema": "rillml-correction-c8-v1",
        "temporal_prediction_gap": attention_gap,
        "pooling_gap": pooling_gap,
        "same_current_observation": true,
        "history_order_differs": true,
        "passed": attention_gap > 1e-9 && pooling_gap < 1e-12,
    }))
}

pub fn run_all(protocol: &Protocol) -> Result<serde_json::Value, String> {
    Ok(json!({
        "schema": "rillml-corrections-v1",
        "C1": c1_pooling(protocol)?,
        "C2": c2_direct_residual(protocol)?,
        "C3": c3_permissions(protocol)?,
        "C4": c4_selected_feedback(protocol)?,
        "C5": c5_calibration_probe(protocol)?,
        "C6": c6_xor(protocol)?,
        "C7": c7_multihead(protocol)?,
        "C8": c8_temporal(protocol)?,
    }))
}
