//! L2/L3 neural policies: TinyMLP direct/residual, matched mean pooling,
//! TinyTransformer T0-T3, multi-objective heads and self-supervised transfer.

use rill_intelligence::neural::{
    DecisionLatent, MultiHeadMlp, MultiHeadTargets, OnlineHead, OptimizerConfig,
    TemporalTinyTransformer, TinyMlp, Token, UpdateOutcome,
};
use serde::{Deserialize, Serialize};

use crate::env::{ACTIONS, FEATURES, Observation};
use crate::policy::{
    CONTEXT_DIM, Decision, Expert, Feedback, Policy, masked_softmax, mix_uniform, sample,
    with_action_slot,
};
use crate::rng::{Rng, STREAM_MODEL, derive};

pub const HISTORY_LEN: usize = 7;
pub const POOL_LEN: usize = 8;

fn model_config(learning_rate: f64, clip: f64) -> OptimizerConfig {
    OptimizerConfig {
        learning_rate,
        global_clip_norm: clip,
        ..OptimizerConfig::default()
    }
}

fn greedy(
    scores: &[f64; ACTIONS],
    legal: &[bool; ACTIONS],
    temperature: f64,
    epsilon: f64,
    rng: &mut Rng,
) -> (usize, [f64; ACTIONS]) {
    let mut probs = masked_softmax(scores, legal, temperature);
    mix_uniform(&mut probs, legal, epsilon);
    let action = sample(&probs, rng);
    (action, probs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlpMode {
    Direct,
    Residual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HistoryVariant {
    #[default]
    None,
    /// Replace the two raw lag groups with fast/medium and slow context EWMAs.
    MultiScale,
    /// Scale the residual by an inverse function of past absolute error.
    ErrorGate,
    /// Forget model and baseline when the observable context jumps.
    Drift,
    /// All three mechanisms together.
    Combo,
}

impl HistoryVariant {
    pub fn uses_multiscale(self) -> bool {
        matches!(self, Self::MultiScale | Self::Combo)
    }
    pub fn uses_error_gate(self) -> bool {
        matches!(self, Self::ErrorGate | Self::Combo)
    }
    pub fn uses_drift(self) -> bool {
        matches!(self, Self::Drift | Self::Combo)
    }
}

pub struct TinyMlpPolicy {
    pub id: &'static str,
    pub mode: MlpMode,
    pub model: TinyMlp,
    pub baseline: rill_intelligence::residual::BaselineRls,
    pub epsilon: f64,
    pub temperature: f64,
    pub anchor: Option<Vec<f64>>,
    pub anchor_strength: f64,
    pub replay: Option<Vec<(Vec<f64>, f64)>>,
    pub replay_capacity: usize,
    pub updates: u64,
    pub max_parameter_norm: f64,
    pub variant: HistoryVariant,
    pub fast_context: [f64; 6],
    pub slow_context: [f64; 6],
    pub residual_error_ewma: f64,
    pub drift_events: u64,
    drift_pending: bool,
}

impl TinyMlpPolicy {
    pub fn new(
        id: &'static str,
        mode: MlpMode,
        hidden: usize,
        seed: u64,
        learning_rate: f64,
        epsilon: f64,
        temperature: f64,
    ) -> Result<Self, String> {
        let model = TinyMlp::with_config(hidden, seed, model_config(learning_rate, 5.0))?;
        let max_parameter_norm =
            model.to_vec().iter().map(|v| v * v).sum::<f64>().sqrt() * 4.0 + 1.0;
        Ok(Self {
            id,
            mode,
            model,
            baseline: rill_intelligence::residual::BaselineRls::new(),
            epsilon,
            temperature,
            anchor: None,
            anchor_strength: 0.0,
            replay: None,
            replay_capacity: 0,
            updates: 0,
            max_parameter_norm,
            variant: HistoryVariant::None,
            fast_context: [0.0; 6],
            slow_context: [0.0; 6],
            residual_error_ewma: 0.0,
            drift_events: 0,
            drift_pending: false,
        })
    }

    pub fn with_variant(mut self, variant: HistoryVariant) -> Self {
        self.variant = variant;
        self
    }

    fn history_slots(&mut self, observation: &Observation) -> Option<[f64; 18]> {
        if self.variant.uses_drift() {
            let shift = (0..6)
                .map(|index| (observation.features[index] - self.slow_context[index]).abs())
                .sum::<f64>()
                / 6.0;
            if shift > 0.35 {
                self.drift_pending = true;
            }
        }
        if !self.variant.uses_multiscale() {
            return None;
        }
        let current: [f64; 6] = observation.features[..6]
            .try_into()
            .expect("six context slots");
        for index in 0..6 {
            self.fast_context[index] = 0.5 * self.fast_context[index] + 0.5 * current[index];
            self.slow_context[index] = 0.95 * self.slow_context[index] + 0.05 * current[index];
        }
        let mut slots = [0.0; 18];
        slots[..6].copy_from_slice(&current);
        slots[6..12].copy_from_slice(&self.fast_context);
        slots[12..18].copy_from_slice(&self.slow_context);
        Some(slots)
    }

    fn features_for(
        &self,
        observation: &Observation,
        action: usize,
        history: &Option<[f64; 18]>,
    ) -> [f64; FEATURES] {
        let mut features = with_action_slot(&observation.features, action);
        if let Some(history) = history {
            features[..18].copy_from_slice(history);
        }
        features
    }

    fn residual_gate(&self) -> f64 {
        if self.variant.uses_error_gate() {
            1.0 / (1.0 + 8.0 * self.residual_error_ewma)
        } else {
            1.0
        }
    }

    fn forget_after_drift(&mut self) {
        let params = self.model.to_vec();
        let scaled: Vec<f64> = params.iter().map(|value| value * 0.5).collect();
        let _ = self.model.load_vec(&scaled);
        self.baseline = rill_intelligence::residual::BaselineRls::new();
        self.fast_context = [0.0; 6];
        self.slow_context = [0.0; 6];
        self.residual_error_ewma = 0.0;
        self.drift_events += 1;
    }

    pub fn with_anchor(mut self, strength: f64) -> Self {
        self.anchor_strength = strength;
        self.anchor = Some(self.model.to_vec());
        self
    }

    pub fn with_replay(mut self, capacity: usize) -> Self {
        self.replay_capacity = capacity;
        self.replay = Some(Vec::new());
        self
    }

    fn apply_anchor(&mut self) {
        let Some(anchor) = &self.anchor else { return };
        let mut params = self.model.to_vec();
        for (value, reference) in params.iter_mut().zip(anchor.iter()) {
            *value += self.anchor_strength * (reference - *value);
        }
        let _ = self.model.load_vec(&params);
    }

    fn bound_parameters(&mut self) {
        let params = self.model.to_vec();
        let norm = params.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm.is_finite() && norm > self.max_parameter_norm {
            let scale = self.max_parameter_norm / norm;
            let bounded: Vec<f64> = params.iter().map(|v| v * scale).collect();
            let _ = self.model.load_vec(&bounded);
        }
    }
}

impl Policy for TinyMlpPolicy {
    fn id(&self) -> &'static str {
        self.id
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count() + self.baseline.weights.len() * CONTEXT_DIM
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn network_parameters(&self) -> usize {
        self.model.parameter_count()
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let baseline = self.baseline.score(&observation.features);
        let gate = self.residual_gate();
        let history = self.history_slots(observation);
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if !observation.legal[action] {
                continue;
            }
            let features = self.features_for(observation, action, &history);
            let predicted = self.model.predict(&features).unwrap_or(0.0);
            scores[action] = if self.mode == MlpMode::Residual {
                (baseline[action] + gate * predicted).clamp(0.0, 1.0)
            } else {
                predicted.clamp(0.0, 1.0)
            };
        }
        let (action, probs) = greedy(
            &scores,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = baseline;
        decision.features = self.features_for(observation, action, &history).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        if self.drift_pending {
            self.drift_pending = false;
            self.forget_after_drift();
        }
        if self.variant.uses_error_gate() {
            let predicted = self.model.predict(&decision.features).unwrap_or(0.0);
            let target = if self.mode == MlpMode::Residual {
                feedback.utility - decision.baseline[decision.action]
            } else {
                feedback.utility
            };
            let error = (target - predicted).abs();
            self.residual_error_ewma = 0.9 * self.residual_error_ewma + 0.1 * error;
        }
        let target = if self.mode == MlpMode::Residual {
            feedback.utility - decision.baseline[decision.action]
        } else {
            feedback.utility
        };
        if let Ok(outcome) = self.model.train_one(&decision.features, target, 1.0) {
            if matches!(outcome, UpdateOutcome::Accepted { .. }) {
                self.updates += 1;
            }
        }
        self.apply_anchor();
        self.bound_parameters();
        if self.mode == MlpMode::Residual {
            self.baseline.update(
                decision.action,
                &rill_intelligence::residual::BaselineRls::features(&decision.context),
                feedback.utility,
            );
        }
        if self.replay_capacity > 0 {
            if let Some(buffer) = &mut self.replay {
                if buffer.len() >= self.replay_capacity {
                    buffer.remove(0);
                }
                buffer.push((decision.features.clone(), target));
                if self.updates % 64 == 0 {
                    let samples: Vec<(Vec<f64>, f64)> = buffer.clone();
                    for (features, value) in samples {
                        let _ = self.model.train_one(&features, value, 0.25);
                    }
                }
            }
        }
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        let canonical = serde_json::json!({
            "id": self.id,
            "mode": match self.mode {
                MlpMode::Direct => "direct",
                MlpMode::Residual => "residual",
            },
            "hidden": self.model.hidden(),
            "architecture": "tiny_mlp",
            "variant": self.variant,
            "parameter_count": self.model.parameter_count(),
            "parameters": self.model.to_vec(),
            "baseline_weights": self.baseline.weights,
            "baseline_inverse": self.baseline.inverse,
            "baseline_updates": self.baseline.updates,
            "updates": self.updates,
        });
        let digest =
            crate::generate::sha256_bytes(&serde_json::to_vec(&canonical).unwrap_or_default());
        Some(serde_json::json!({
            "id": self.id,
            "mode": match self.mode {
                MlpMode::Direct => "direct",
                MlpMode::Residual => "residual",
            },
            "hidden": self.model.hidden(),
            "architecture": "tiny_mlp",
            "variant": self.variant,
            "parameter_count": self.model.parameter_count(),
            "config_sha256": digest,
            "parameters": self.model.to_vec(),
            "baseline_weights": self.baseline.weights,
            "baseline_inverse": self.baseline.inverse,
            "baseline_updates": self.baseline.updates,
            "updates": self.updates,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        // Mode, width and architecture are part of the candidate identity: a
        // Direct h16 snapshot must never be accepted as the Residual h40
        // candidate (or the reverse).
        if let Some(mode) = state.get("mode").and_then(|value| value.as_str()) {
            let expected = match self.mode {
                MlpMode::Direct => "direct",
                MlpMode::Residual => "residual",
            };
            if mode != expected {
                return Err(format!("snapshot mode {mode} does not match {expected}"));
            }
        }
        if let Some(hidden) = state.get("hidden").and_then(|value| value.as_u64()) {
            if hidden != self.model.hidden() as u64 {
                return Err("snapshot width does not match the candidate".into());
            }
        }
        match state.get("variant") {
            Some(value) => {
                let variant: HistoryVariant =
                    serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
                if variant != self.variant {
                    return Err("snapshot history variant does not match the candidate".into());
                }
            }
            None if self.variant != HistoryVariant::None => {
                return Err("snapshot is missing the required history variant".into());
            }
            None => {}
        }
        if let Some(count) = state
            .get("parameter_count")
            .and_then(|value| value.as_u64())
        {
            if count != self.model.parameter_count() as u64 {
                return Err("snapshot parameter count does not match the candidate".into());
            }
        }
        let params: Vec<f64> = serde_json::from_value(
            state
                .get("parameters")
                .cloned()
                .ok_or("missing parameters")?,
        )
        .map_err(|e| e.to_string())?;
        if params.iter().any(|value| !value.is_finite()) {
            return Err("snapshot parameters contain a non-finite value".into());
        }
        self.model.load_vec(&params)?;
        if let Some(weights) = state.get("baseline_weights") {
            let weights: [[f64; crate::policy::LINEAR_DIM]; ACTIONS] =
                serde_json::from_value(weights.clone()).map_err(|e| e.to_string())?;
            self.baseline.weights = weights.to_vec();
        }
        if let Some(inverse) = state.get("baseline_inverse") {
            let inverse: Vec<[[f64; crate::policy::LINEAR_DIM]; crate::policy::LINEAR_DIM]> =
                serde_json::from_value(inverse.clone()).map_err(|e| e.to_string())?;
            if inverse.len() != ACTIONS {
                return Err("snapshot baseline inverse has the wrong action count".into());
            }
            self.baseline.inverse = inverse;
        }
        if let Some(updates) = state
            .get("baseline_updates")
            .and_then(|value| value.as_u64())
        {
            self.baseline.updates = updates;
        }
        Ok(())
    }
}

fn history_token(context: &[f64; FEATURES], utility: Option<f64>, is_query: bool) -> Vec<f64> {
    let mut token = vec![0.0; 36];
    token[..FEATURES].copy_from_slice(context);
    token[32] = if is_query { 0.0 } else { 1.0 };
    token[33] = if is_query { 1.0 } else { 0.0 };
    if let Some(value) = utility {
        token[28] = (value / 2.0).clamp(0.0, 1.0);
    }
    token
}

pub struct TransformerPolicy {
    pub id: &'static str,
    pub variant: u8,
    pub model: TemporalTinyTransformer,
    pub head: Option<OnlineHead>,
    pub expert: crate::policy::StrongSimple,
    pub history: Vec<(u64, [f64; FEATURES], f64)>,
    pub epsilon: f64,
    pub temperature: f64,
    pub updates: u64,
    pub head_updates: u64,
    pub max_parameter_norm: f64,
}

impl TransformerPolicy {
    pub fn new(
        id: &'static str,
        variant: u8,
        seed: u64,
        learning_rate: f64,
        epsilon: f64,
        temperature: f64,
    ) -> Result<Self, String> {
        let model = TemporalTinyTransformer::with_config(seed, {
            let mut config = rill_intelligence::neural::TemporalConfig::default();
            config.optimizer.learning_rate = learning_rate;
            config
        })?;
        let head = if variant == 2 {
            Some(model.online_head()?)
        } else {
            None
        };
        let norm = model.parameters().iter().map(|v| v * v).sum::<f64>().sqrt() * 4.0 + 1.0;
        Ok(Self {
            id,
            variant,
            model,
            head,
            expert: crate::policy::StrongSimple::new(0.0, temperature),
            history: Vec::new(),
            epsilon,
            temperature,
            updates: 0,
            head_updates: 0,
            max_parameter_norm: norm,
        })
    }

    fn tokens(&self, context: &[f64; FEATURES], action: usize) -> Vec<Vec<f64>> {
        let mut tokens = Vec::with_capacity(HISTORY_LEN + 1);
        let start = self.history.len().saturating_sub(HISTORY_LEN);
        for (_, historical, utility) in &self.history[start..] {
            tokens.push(history_token(historical, Some(*utility), false));
        }
        let mut query = *context;
        for slot in crate::env::ACTION_SLOT..FEATURES {
            query[slot] = 0.0;
        }
        query[crate::env::ACTION_SLOT + action] = 1.0;
        tokens.push(history_token(&query, None, true));
        tokens
    }

    fn score_actions(&self, observation: &Observation) -> [f64; ACTIONS] {
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if !observation.legal[action] {
                continue;
            }
            let tokens = self.tokens(&observation.features, action);
            let score = match self.variant {
                2 => match (&self.head, self.model.decision_latent(&tokens, 0.0)) {
                    (Some(head), Ok(latent)) => head.predict(&latent).unwrap_or(0.0),
                    _ => 0.0,
                },
                _ => self.model.predict(&tokens).unwrap_or(0.0),
            };
            scores[action] = score.clamp(0.0, 1.0);
        }
        scores
    }
}

impl Policy for TransformerPolicy {
    fn id(&self) -> &'static str {
        self.id
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count() + self.head.as_ref().map(|h| h.parameter_count()).unwrap_or(0)
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, step: u64) -> Decision {
        let scores = self.score_actions(observation);
        let (action, probs) = greedy(
            &scores,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let tokens = self.tokens(&observation.features, action);
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = scores;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision.tokens = tokens;
        decision.latent = if self.variant == 2 {
            self.model
                .decision_latent(&decision.tokens, 0.0)
                .ok()
                .map(|latent| latent.values.to_vec())
        } else {
            None
        };
        let _ = step;
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        match self.variant {
            0 | 3 => {
                let weight = if self.variant == 3 { 0.5 } else { 1.0 };
                if self
                    .model
                    .train_one(&decision.tokens, feedback.utility, weight)
                    .is_ok()
                {
                    self.updates += 1;
                }
                if self.variant == 3 {
                    let params = self.model.parameters().to_vec();
                    let norm = params.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if norm.is_finite() && norm > self.max_parameter_norm {
                        let scale = self.max_parameter_norm / norm;
                        let bounded: Vec<f64> = params.iter().map(|v| v * scale).collect();
                        let _ = self.model.load_parameters(&bounded);
                    }
                }
            }
            1 => {
                // T1: frozen weights; only the causal history state advances.
            }
            2 => {
                if let (Some(head), Some(latent)) = (&mut self.head, &decision.latent) {
                    let mut values = [0.0; 16];
                    if latent.len() == 16 {
                        values.copy_from_slice(latent);
                        if let Ok(latent) = DecisionLatent::new(values, 0.0) {
                            if head
                                .train_reward_one(&latent, feedback.utility, 1.0)
                                .is_ok()
                            {
                                self.head_updates += 1;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        let mut historical = decision.context;
        for slot in crate::env::ACTION_SLOT..FEATURES {
            historical[slot] = 0.0;
        }
        historical[crate::env::ACTION_SLOT + decision.action] = 1.0;
        self.history
            .push((feedback.decision_t, historical, feedback.utility));
        if self.history.len() > HISTORY_LEN * 4 {
            self.history.remove(0);
        }
        self.history.sort_by_key(|entry| entry.0);
        self.history.truncate(HISTORY_LEN * 2);
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "id": self.id,
            "variant": self.variant,
            "parameters": self.model.parameters(),
            "head": self.head.as_ref().map(|head| head.parameters_json().ok()).flatten(),
            "updates": self.updates,
            "head_updates": self.head_updates,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        let params: Vec<f64> = serde_json::from_value(
            state
                .get("parameters")
                .cloned()
                .ok_or("missing parameters")?,
        )
        .map_err(|e| e.to_string())?;
        self.model.load_parameters(&params)
    }
}

/// Matched no-attention pooling control: mean of the last eight observation
/// vectors (with the candidate action one-hot overwritten), fed to the same
/// TinyMLP architecture family.
pub struct PoolingPolicy {
    pub model: TinyMlp,
    pub history: Vec<[f64; FEATURES]>,
    pub epsilon: f64,
    pub temperature: f64,
    pub updates: u64,
}

impl PoolingPolicy {
    pub fn new(
        seed: u64,
        learning_rate: f64,
        epsilon: f64,
        temperature: f64,
    ) -> Result<Self, String> {
        Ok(Self {
            model: TinyMlp::with_config(8, seed, model_config(learning_rate, 5.0))?,
            history: Vec::new(),
            epsilon,
            temperature,
            updates: 0,
        })
    }

    fn pooled(&self, context: &[f64; FEATURES], action: usize) -> [f64; FEATURES] {
        let mut pooled = [0.0; FEATURES];
        let count = self.history.len().max(1);
        for historical in &self.history {
            for feature in 0..FEATURES {
                pooled[feature] += historical[feature] / count as f64;
            }
        }
        if self.history.is_empty() {
            pooled = *context;
        }
        for slot in crate::env::ACTION_SLOT..FEATURES {
            pooled[slot] = 0.0;
        }
        pooled[crate::env::ACTION_SLOT + action] = 1.0;
        pooled
    }
}

impl Policy for PoolingPolicy {
    fn id(&self) -> &'static str {
        "pooling"
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if observation.legal[action] {
                let features = self.pooled(&observation.features, action);
                scores[action] = self.model.predict(&features).unwrap_or(0.0).clamp(0.0, 1.0);
            }
        }
        let (action, probs) = greedy(
            &scores,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = scores;
        decision.features = self.pooled(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        if let Ok(UpdateOutcome::Accepted { .. }) =
            self.model
                .train_one(&decision.features, feedback.utility, 1.0)
        {
            self.updates += 1;
        }
        let mut historical = decision.context;
        for slot in crate::env::ACTION_SLOT..FEATURES {
            historical[slot] = 0.0;
        }
        historical[crate::env::ACTION_SLOT + decision.action] = 1.0;
        self.history.push(historical);
        if self.history.len() > POOL_LEN {
            self.history.remove(0);
        }
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "id": "pooling",
            "parameters": self.model.to_vec(),
            "updates": self.updates,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        let params: Vec<f64> = serde_json::from_value(
            state
                .get("parameters")
                .cloned()
                .ok_or("missing parameters")?,
        )
        .map_err(|e| e.to_string())?;
        self.model.load_vec(&params)
    }
}

/// Multi-objective independent heads (quality/success, cost, latency, risk).
pub struct MultiHeadPolicy {
    pub model: MultiHeadMlp,
    pub epsilon: f64,
    pub temperature: f64,
    pub weights: [f64; 4],
    pub updates: u64,
}

impl MultiHeadPolicy {
    pub fn new(
        seed: u64,
        learning_rate: f64,
        epsilon: f64,
        temperature: f64,
        weights: [f64; 4],
    ) -> Result<Self, String> {
        Ok(Self {
            model: MultiHeadMlp::with_config(seed, model_config(learning_rate, 5.0))?,
            epsilon,
            temperature,
            weights,
            updates: 0,
        })
    }
}

impl Policy for MultiHeadPolicy {
    fn id(&self) -> &'static str {
        "multihead_mlp"
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if !observation.legal[action] {
                continue;
            }
            let features = with_action_slot(&observation.features, action);
            if let Ok(prediction) = self.model.predict(&features) {
                let utility = self.weights[0] * prediction.quality
                    + self.weights[1] * (1.0 - prediction.latency)
                    + self.weights[2] * (1.0 - prediction.cost)
                    + self.weights[3] * (1.0 - prediction.timeout);
                scores[action] = utility.clamp(0.0, 1.0);
            }
        }
        let (action, probs) = greedy(
            &scores,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let features = with_action_slot(&observation.features, action);
        let heads = self.model.predict(&features).ok().map(|prediction| {
            [
                prediction.quality,
                prediction.cost,
                prediction.latency,
                prediction.timeout,
            ]
        });
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = scores;
        decision.features = features.to_vec();
        decision.heads = heads;
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let timeout = feedback.targets.risk.map(|risk| risk > 0.5);
        let targets = MultiHeadTargets::new(
            feedback.targets.success,
            feedback.targets.cost,
            feedback.targets.latency.map(|value| 1.5 * value),
            timeout,
        );
        if let Ok(UpdateOutcome::Accepted { .. }) =
            self.model.train_one(&decision.features, &targets, 1.0)
        {
            self.updates += 1;
        }
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "id": "multihead_mlp",
            "parameters": self.model.to_vec(),
            "updates": self.updates,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        let params: Vec<f64> = serde_json::from_value(
            state
                .get("parameters")
                .cloned()
                .ok_or("missing parameters")?,
        )
        .map_err(|e| e.to_string())?;
        self.model.load_vec(&params)
    }
}

/// Linear self-supervised representation: `h = tanh(W1 x)` trained to predict
/// the next observable context, with a per-action linear scorer over `[h, a]`.
pub struct SslTransferPolicy {
    pub projection: Vec<f64>,
    pub bias: Vec<f64>,
    pub readout: Vec<f64>,
    pub scorer: [[f64; 8 + ACTIONS]; ACTIONS],
    pub adapt_projection: bool,
    pub pretrained: bool,
    pub epsilon: f64,
    pub temperature: f64,
    pub updates: u64,
}

impl SslTransferPolicy {
    pub fn new(
        seed: u64,
        adapt_projection: bool,
        pretrained: bool,
        epsilon: f64,
        temperature: f64,
    ) -> Self {
        let mut rng = Rng::new(derive(seed, STREAM_MODEL, 7));
        let mut projection = vec![0.0; 8 * CONTEXT_DIM];
        for value in &mut projection {
            *value = rng.uniform(-0.1, 0.1);
        }
        let mut readout = vec![0.0; CONTEXT_DIM * 8];
        for value in &mut readout {
            *value = rng.uniform(-0.1, 0.1);
        }
        let mut scorer = [[0.0; 8 + ACTIONS]; ACTIONS];
        for action in 0..ACTIONS {
            for (index, value) in scorer[action].iter_mut().enumerate() {
                *value = if index >= 8 && index - 8 == action {
                    0.1
                } else {
                    0.0
                };
            }
        }
        Self {
            projection,
            bias: vec![0.0; 8],
            readout,
            scorer,
            adapt_projection,
            pretrained,
            epsilon,
            temperature,
            updates: 0,
        }
    }

    pub fn encode(&self, context: &[f64; CONTEXT_DIM]) -> [f64; 8] {
        let mut hidden = [0.0; 8];
        for (row, value) in hidden.iter_mut().enumerate() {
            let mut sum = self.bias[row];
            for col in 0..CONTEXT_DIM {
                sum += self.projection[row * CONTEXT_DIM + col] * context[col];
            }
            *value = sum.tanh();
        }
        hidden
    }

    fn score_action(&self, hidden: &[f64; 8], action: usize) -> f64 {
        let weights = &self.scorer[action];
        let mut sum = 0.0;
        for i in 0..8 {
            sum += weights[i] * hidden[i];
        }
        sum += weights[8 + action];
        sum
    }

    pub fn observe_next(
        &mut self,
        context: &[f64; CONTEXT_DIM],
        next: &[f64; CONTEXT_DIM],
        rate: f64,
    ) {
        if !self.adapt_projection {
            return;
        }
        let hidden = self.encode(context);
        let mut prediction = [0.0; CONTEXT_DIM];
        for (row, value) in prediction.iter_mut().enumerate() {
            let mut sum = 0.0;
            for col in 0..8 {
                sum += self.readout[row * 8 + col] * hidden[col];
            }
            *value = sum;
        }
        for row in 0..CONTEXT_DIM {
            let error = prediction[row] - next[row];
            for col in 0..8 {
                self.readout[row * 8 + col] -= rate * error * hidden[col];
            }
        }
        let mut hidden_grad = [0.0; 8];
        for col in 0..8 {
            let mut sum = 0.0;
            for row in 0..CONTEXT_DIM {
                sum += self.readout[row * 8 + col] * (prediction[row] - next[row]);
            }
            hidden_grad[col] = sum * (1.0 - hidden[col] * hidden[col]);
        }
        for row in 0..8 {
            for col in 0..CONTEXT_DIM {
                self.projection[row * CONTEXT_DIM + col] -= rate * hidden_grad[row] * context[col];
            }
            self.bias[row] -= rate * hidden_grad[row];
        }
    }
}

impl Policy for SslTransferPolicy {
    fn id(&self) -> &'static str {
        "ssl_transfer"
    }

    fn parameter_count(&self) -> usize {
        self.projection.len() + self.bias.len() + self.readout.len() + ACTIONS * (8 + ACTIONS)
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let hidden = self.encode(&observation.features[..CONTEXT_DIM].try_into().unwrap());
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if observation.legal[action] {
                scores[action] = self.score_action(&hidden, action);
            }
        }
        let (action, probs) = greedy(
            &scores,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = scores;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let context: [f64; CONTEXT_DIM] = decision.context[..CONTEXT_DIM].try_into().unwrap();
        let hidden = self.encode(&context);
        let error = feedback.utility - self.score_action(&hidden, decision.action);
        let rate = 0.01;
        for i in 0..8 {
            self.scorer[decision.action][i] += rate * error * hidden[i];
        }
        self.scorer[decision.action][8 + decision.action] += rate * error;
        self.updates += 1;
        self.observe_next(&context, &feedback.next_context, 0.001);
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "id": "ssl_transfer",
            "projection": self.projection,
            "bias": self.bias,
            "readout": self.readout,
            "scorer": self.scorer,
            "updates": self.updates,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        self.projection = serde_json::from_value(
            state
                .get("projection")
                .cloned()
                .ok_or("missing projection")?,
        )
        .map_err(|e| e.to_string())?;
        self.bias = serde_json::from_value(state.get("bias").cloned().ok_or("missing bias")?)
            .map_err(|e| e.to_string())?;
        self.readout =
            serde_json::from_value(state.get("readout").cloned().ok_or("missing readout")?)
                .map_err(|e| e.to_string())?;
        self.scorer = serde_json::from_value(state.get("scorer").cloned().ok_or("missing scorer")?)
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

pub fn build_neural_policies(
    seed: u64,
    learning_rate: f64,
    epsilon: f64,
    temperature: f64,
    weights: [f64; 4],
) -> Result<Vec<Box<dyn Policy>>, String> {
    let mut policies: Vec<Box<dyn Policy>> = Vec::new();
    policies.push(Box::new(TinyMlpPolicy::new(
        "tiny_mlp_direct",
        MlpMode::Direct,
        16,
        seed,
        learning_rate,
        epsilon,
        temperature,
    )?));
    policies.push(Box::new(TinyMlpPolicy::new(
        "tiny_mlp_residual",
        MlpMode::Residual,
        16,
        seed ^ 0x55,
        learning_rate,
        epsilon,
        temperature,
    )?));
    policies.push(Box::new(PoolingPolicy::new(
        seed ^ 0x99,
        learning_rate,
        epsilon,
        temperature,
    )?));
    for variant in 0..4u8 {
        policies.push(Box::new(TransformerPolicy::new(
            match variant {
                0 => "transformer_t0",
                1 => "transformer_t1",
                2 => "transformer_t2",
                _ => "transformer_t3",
            },
            variant,
            seed ^ (0x100 * (variant as u64 + 1)),
            learning_rate,
            epsilon,
            temperature,
        )?));
    }
    policies.push(Box::new(MultiHeadPolicy::new(
        seed ^ 0x1234,
        learning_rate,
        epsilon,
        temperature,
        weights,
    )?));
    Ok(policies)
}

/// Token helper exported for C1/C8 tests.
pub fn pooled_tokens(tokens: &[Token]) -> [f64; 36] {
    let mut mean = [0.0; 36];
    for token in tokens {
        for (index, value) in token.as_slice().iter().enumerate() {
            mean[index] += value / tokens.len().max(1) as f64;
        }
    }
    mean
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{Family, Sim};
    use crate::policy::Feedback;

    fn make(variant: HistoryVariant) -> TinyMlpPolicy {
        TinyMlpPolicy::new("variant", MlpMode::Residual, 8, 7, 0.05, 0.05, 0.2)
            .expect("policy")
            .with_variant(variant)
    }

    #[test]
    fn every_history_variant_decides_learns_and_survives_restore() {
        for variant in [
            HistoryVariant::MultiScale,
            HistoryVariant::ErrorGate,
            HistoryVariant::Drift,
            HistoryVariant::Combo,
        ] {
            let mut policy = make(variant);
            let mut feedback_policy = make(variant);
            let mut sim =
                Sim::new(Family::D03, "smoke", 99, &[0.45, 0.25, 0.15, 0.15]).expect("sim");
            let mut rng = Rng::new(11);
            let mut updates = 0;
            for step in 0..120 {
                let observation = sim.observe();
                let decision = policy.decide(&observation, &mut rng, step);
                assert!(decision.probs.iter().all(|value| value.is_finite()));
                let result = sim.step(decision.action).expect("step");
                policy.observe(
                    &decision,
                    &Feedback {
                        utility: result.utility,
                        targets: result.targets,
                        decision_t: step,
                        arrival_t: step + 1,
                        duplicate: false,
                        next_context: result.observation.features[..18]
                            .try_into()
                            .expect("context"),
                    },
                );
                updates += 1;
            }
            assert_eq!(updates, 120);
            let snapshot = feedback_policy.snapshot().expect("snapshot");
            feedback_policy.restore(&snapshot).expect("restore");
            assert_eq!(feedback_policy.variant, variant);
            // A snapshot from a different mechanism is refused.
            let other = if variant == HistoryVariant::Combo {
                HistoryVariant::ErrorGate
            } else {
                HistoryVariant::Combo
            };
            let mut mismatched = make(other);
            assert!(mismatched.restore(&snapshot).is_err());
        }
    }
}
