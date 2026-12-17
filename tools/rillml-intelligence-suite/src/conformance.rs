//! Deterministic inference/update conformance trace.
//!
//! The trace is produced from the trained residual policy and replayed against
//! the production IPC runtime. It contains only fixed synthetic feature vectors,
//! so it can be published next to the model without any evaluator data.

use serde_json::{Value, json};

use rill_intelligence::ResidualPolicy;
use rill_intelligence::residual::{ACTIONS, ACTION_SLOT, CONTEXT_DIM, FEATURES};

const REWARD: f64 = 0.8;

fn contexts() -> Vec<[f64; FEATURES]> {
    let mut contexts = Vec::with_capacity(8);
    for index in 0..8usize {
        let mut features = [0.0; FEATURES];
        for slot in 0..CONTEXT_DIM {
            features[slot] = (((index * CONTEXT_DIM + slot) as f64) * 0.017).sin() * 0.5 + 0.5;
        }
        contexts.push(features);
    }
    contexts
}

fn action_features(context: &[f64; FEATURES], action: usize) -> [f64; FEATURES] {
    let mut features = *context;
    for slot in ACTION_SLOT..FEATURES {
        features[slot] = 0.0;
    }
    features[ACTION_SLOT + action] = 1.0;
    features
}

fn argmax(scores: &[f64; ACTIONS]) -> usize {
    let mut selected = 0;
    for action in 1..ACTIONS {
        if scores[action] > scores[selected] {
            selected = action;
        }
    }
    selected
}

/// Build the conformance trace for one exported residual model.
pub fn trace(
    policy: &ResidualPolicy,
    export: &[u8],
) -> Result<Value, String> {
    let mut decisions = Vec::new();
    let mut selected_context: Option<([f64; FEATURES], [f64; ACTIONS], usize)> = None;
    for context in contexts() {
        let mut scores = [0.0; ACTIONS];
        let mut baselines = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            let features = action_features(&context, action);
            scores[action] = policy.score(&features)?[action];
            baselines[action] = policy.baseline_score(&features)[action];
        }
        let selected = argmax(&scores);
        if selected_context.is_none() {
            selected_context = Some((context, baselines, selected));
        }
        decisions.push(json!({
            "context": context.to_vec(),
            "scores": scores.to_vec(),
            "baseline": baselines.to_vec(),
            "selected": format!("a{selected}"),
        }));
    }
    let (context, baseline, selected) = selected_context.ok_or("no conformance context")?;
    let features = action_features(&context, selected);
    let mut updated = policy.clone();
    updated.update(&features, REWARD, &baseline)?;
    let mut after = [0.0; ACTIONS];
    for action in 0..ACTIONS {
        after[action] = updated.score(&action_features(&context, action))?[action];
    }
    Ok(json!({
        "schema": "rillml-intelligence-conformance-v1",
        "model_sha256": crate::generate::sha256_bytes(export),
        "actions": (0..ACTIONS).map(|index| format!("a{index}")).collect::<Vec<_>>(),
        "decisions": decisions,
        "update": {
            "context": context.to_vec(),
            "actionId": format!("a{selected}"),
            "reward": REWARD,
            "scoresAfter": after.to_vec(),
        },
        "policy_config_sha256": updated.config_sha256()?,
    }))
}
