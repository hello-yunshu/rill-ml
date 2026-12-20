//! 1.11 research policies: an independent configurable-input residual MLP with
//! the same hidden width (24), one tanh hidden layer, Huber loss, AdaGrad
//! optimizer and forgetting-RLS baseline as B2 (`mlp_capacity_small`).
//!
//! The public 1.10 TinyMlp is fixed at 24 input slots. To test temporal
//! features without silently truncating or overwriting the original 18
//! context slots and 6 action one-hot slots, this research-only policy widens
//! the first layer and appends explicitly registered extra features. When no
//! extra feature is enabled it reproduces the 24-input architecture; `B2R`
//! is the same-architecture no-enhancement control.

use rill_intelligence::neural::common::{huber, huber_derivative};
use rill_intelligence::neural::{AdaGrad, OptimizerConfig, UpdateOutcome};
use rill_intelligence::residual::BaselineRls;
use rill_intelligence::tensor::xavier;
use serde::{Deserialize, Serialize};

use crate::env::{ACTIONS, ACTION_SLOT, FEATURES, Observation};
use crate::policy::{
    Decision, Feedback, LINEAR_DIM, Policy, masked_softmax, mix_uniform, sample, with_action_slot,
};
use crate::rng::Rng;

pub const BASE_FEATURES: usize = FEATURES;
pub const CHANGE_FEATURES: usize = 6;
pub const MASK_FEATURES: usize = 6;
pub const FRESHNESS_FEATURES: usize = 2;
pub const F_EXTRA: usize = CHANGE_FEATURES + MASK_FEATURES + FRESHNESS_FEATURES;
pub const EMA_FEATURES: usize = 18;
pub const VOLATILITY_FEATURES: usize = 6;
pub const M_EXTRA: usize = EMA_FEATURES + VOLATILITY_FEATURES;

pub const PH_MIN_SAMPLES: u64 = 64;
pub const PH_COOLDOWN: u64 = 64;
/// Two-sided Page-Hinkley / CUSUM on standardized residual errors. The first
/// 64 arrived residuals establish a fixed reference mean and standard deviation
/// (floored at 0.05); slack delta 0.5 and alarm threshold 6.0 avoid random-walk
/// false alarms on stationary residuals while triggering quickly on a shift.
pub const PH_LAMBDA: f64 = 6.0;
pub const PH_DELTA: f64 = 0.5;
pub const PH_MAX_FORGETS_PER_TRAJECTORY: u32 = 8;
pub const PH_SHRINK: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureSet {
    None,
    F,
    M,
    Fm,
    Fmd,
}

impl FeatureSet {
    pub fn uses_f(self) -> bool {
        matches!(self, Self::F | Self::Fm | Self::Fmd)
    }

    pub fn uses_m(self) -> bool {
        matches!(self, Self::M | Self::Fm | Self::Fmd)
    }

    pub fn uses_drift(self) -> bool {
        matches!(self, Self::Fmd)
    }

    pub fn extra_features(self) -> usize {
        let mut count = 0;
        if self.uses_f() {
            count += F_EXTRA;
        }
        if self.uses_m() {
            count += M_EXTRA;
        }
        count
    }

    pub fn input_dim(self) -> usize {
        BASE_FEATURES + self.extra_features()
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::F => "f",
            Self::M => "m",
            Self::Fm => "fm",
            Self::Fmd => "fmd",
        }
    }
}

#[derive(Debug, Clone)]
pub struct WideMlp {
    hidden: usize,
    input_dim: usize,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: [f64; 1],
    output_limit: f64,
    config: OptimizerConfig,
    optimizer: AdaGrad,
}

impl WideMlp {
    pub fn new(
        hidden: usize,
        input_dim: usize,
        seed: u64,
        config: OptimizerConfig,
    ) -> Result<Self, String> {
        if hidden == 0 || hidden > 192 {
            return Err("WideMlp hidden width must be in 1..=192".into());
        }
        if input_dim == 0 || input_dim > 256 {
            return Err("WideMlp input width must be in 1..=256".into());
        }
        config.validate()?;
        let w1 = xavier(hidden, input_dim, seed)?.data;
        let w2 = xavier(1, hidden, seed ^ 0xd1b5_4a32_d192_ed03)?.data;
        let len = hidden * input_dim + hidden + hidden + 1;
        Ok(Self {
            hidden,
            input_dim,
            w1,
            b1: vec![0.0; hidden],
            w2,
            b2: [0.0],
            output_limit: 4.0,
            config,
            optimizer: AdaGrad::new(len),
        })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn parameter_count(&self) -> usize {
        self.input_dim * self.hidden + 2 * self.hidden + 1
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    fn validate(&self) -> Result<(), String> {
        if self.w1.len() != self.hidden * self.input_dim
            || self.b1.len() != self.hidden
            || self.w2.len() != self.hidden
            || self.b2.len() != 1
        {
            return Err("invalid WideMlp parameter shapes".into());
        }
        if self.w1.iter().chain(&self.b1).chain(&self.w2).chain(&self.b2).any(|v| !v.is_finite()) {
            return Err("non-finite WideMlp parameter".into());
        }
        self.optimizer.validate_len(self.parameter_count())
    }

    fn forward(&self, x: &[f64]) -> Result<(f64, Vec<f64>), String> {
        if x.len() != self.input_dim {
            return Err(format!(
                "expected {} features, got {}",
                self.input_dim,
                x.len()
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("non-finite WideMlp input".into());
        }
        let h = self.hidden;
        let mut hidden = vec![0.0; h];
        for j in 0..h {
            let mut z = self.b1[j];
            for i in 0..self.input_dim {
                z += self.w1[j * self.input_dim + i] * x[i];
            }
            if !z.is_finite() {
                return Err("non-finite WideMlp hidden activation".into());
            }
            hidden[j] = z.tanh();
        }
        let mut y = self.b2[0];
        for j in 0..h {
            y += self.w2[j] * hidden[j];
        }
        if !y.is_finite() {
            return Err("non-finite WideMlp output".into());
        }
        Ok((y.clamp(-self.output_limit, self.output_limit), hidden))
    }

    pub fn predict(&self, features: &[f64]) -> Result<f64, String> {
        self.validate()?;
        Ok(self.forward(features)?.0)
    }

    pub fn train_one(
        &mut self,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        if !weight.is_finite() || weight < 0.0 {
            return Err("sample weight must be finite and non-negative".into());
        }
        if !target.is_finite() {
            return Err("target must be finite".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let (y, hidden) = self.forward(features)?;
        let error = y - target;
        let derivative = huber_derivative(error, self.config.huber_delta);
        let mut grad = vec![0.0; self.parameter_count()];
        let mut d_output = derivative * weight;
        if y.abs() >= self.output_limit {
            d_output = 0.0;
        }
        let h = self.hidden;
        let mut offset = 0;
        for j in 0..h {
            for i in 0..self.input_dim {
                grad[offset + j * self.input_dim + i] =
                    d_output * self.w2[j] * (1.0 - hidden[j] * hidden[j]) * features[i];
            }
        }
        offset += h * self.input_dim;
        for j in 0..h {
            grad[offset + j] = d_output * self.w2[j] * (1.0 - hidden[j] * hidden[j]);
        }
        offset += h;
        for j in 0..h {
            grad[offset + j] = d_output * hidden[j];
        }
        offset += h;
        grad[offset] = d_output;
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("non-finite WideMlp gradient".into());
        }
        let mut params = self.to_vec();
        let step = self.optimizer.step(&mut params, &grad, &self.config)?;
        self.load_vec(&params)?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.parameter_count());
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.extend_from_slice(&self.b2);
        out
    }

    pub fn load_vec(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != self.parameter_count() {
            return Err("WideMlp parameter vector length mismatch".into());
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("non-finite WideMlp parameters".into());
        }
        let h = self.hidden;
        let mut at = 0;
        self.w1.copy_from_slice(&values[at..at + h * self.input_dim]);
        at += h * self.input_dim;
        self.b1.copy_from_slice(&values[at..at + h]);
        at += h;
        self.w2.copy_from_slice(&values[at..at + h]);
        at += h;
        self.b2.copy_from_slice(&values[at..at + 1]);
        self.validate()
    }
}

#[derive(Debug, Clone)]
pub struct EnhancedResidualPolicy {
    pub id: &'static str,
    pub features: FeatureSet,
    pub model: WideMlp,
    pub baseline: BaselineRls,
    pub epsilon: f64,
    pub temperature: f64,
    pub updates: u64,
    pub max_parameter_norm: f64,
    last_context: Option<[f64; 6]>,
    ema_short: [f64; 6],
    ema_mid: [f64; 6],
    ema_long: [f64; 6],
    volatility: [f64; 6],
    change_rate: [f64; 6],
    last_feedback_decision_t: Option<u64>,
    last_feedback_arrival_t: Option<u64>,
    last_feedback_mask: u8,
    last_feedback_delay: f64,
    last_feedback_seen: bool,
    last_decision_step: u64,
    processed: [u64; 64],
    processed_len: usize,
    processed_next: usize,
    ph_n: u64,
    ph_sum: f64,
    ph_sum_sq: f64,
    ph_ref_mean: f64,
    ph_ref_std: f64,
    ph_sum_pos: f64,
    ph_sum_neg: f64,
    drift_events: u64,
    forgets_this_trajectory: u32,
    last_forget_step: Option<u64>,
    drift_steps: [u64; 32],
    drift_steps_len: usize,
    drift_steps_next: usize,
}

impl EnhancedResidualPolicy {
    pub fn new(
        id: &'static str,
        features: FeatureSet,
        hidden: usize,
        seed: u64,
        learning_rate: f64,
        epsilon: f64,
        temperature: f64,
    ) -> Result<Self, String> {
        let config = OptimizerConfig {
            learning_rate,
            global_clip_norm: 5.0,
            ..OptimizerConfig::default()
        };
        let model = WideMlp::new(hidden, features.input_dim(), seed, config)?;
        let max_parameter_norm =
            model.to_vec().iter().map(|v| v * v).sum::<f64>().sqrt() * 4.0 + 1.0;
        Ok(Self {
            id,
            features,
            model,
            baseline: BaselineRls::new(),
            epsilon,
            temperature,
            updates: 0,
            max_parameter_norm,
            last_context: None,
            ema_short: [0.0; 6],
            ema_mid: [0.0; 6],
            ema_long: [0.0; 6],
            volatility: [0.0; 6],
            change_rate: [0.0; 6],
            last_feedback_decision_t: None,
            last_feedback_arrival_t: None,
            last_feedback_mask: 0,
            last_feedback_delay: 0.0,
            last_feedback_seen: false,
            last_decision_step: 0,
            processed: [0; 64],
            processed_len: 0,
            processed_next: 0,
            ph_n: 0,
            ph_sum: 0.0,
            ph_sum_sq: 0.0,
            ph_ref_mean: 0.0,
            ph_ref_std: 0.0,
            ph_sum_pos: 0.0,
            ph_sum_neg: 0.0,
            drift_events: 0,
            forgets_this_trajectory: 0,
            last_forget_step: None,
            drift_steps: [0; 32],
            drift_steps_len: 0,
            drift_steps_next: 0,
        })
    }

    fn update_temporal(&mut self, observation: &Observation, step: u64) {
        let current: [f64; 6] = observation.features[..6]
            .try_into()
            .expect("six context slots");
        match self.last_context {
            Some(previous) => {
                for index in 0..6 {
                    let delta = current[index] - previous[index];
                    self.change_rate[index] = delta;
                    self.ema_short[index] = 0.5 * self.ema_short[index] + 0.5 * current[index];
                    self.ema_mid[index] = 0.15 * self.ema_mid[index] + 0.85 * current[index];
                    self.ema_long[index] = 0.03 * self.ema_long[index] + 0.97 * current[index];
                    self.volatility[index] =
                        0.9 * self.volatility[index] + 0.1 * delta.abs();
                }
            }
            None => {
                self.change_rate = [0.0; 6];
                self.ema_short = current;
                self.ema_mid = current;
                self.ema_long = current;
                self.volatility = [0.0; 6];
            }
        }
        self.last_context = Some(current);
        self.last_decision_step = step;
    }

    fn extra_features(&self, step: u64) -> Vec<f64> {
        let mut extras = Vec::with_capacity(self.features.extra_features());
        if self.features.uses_f() {
            extras.extend_from_slice(&self.change_rate);
            let mask = self.last_feedback_mask;
            extras.push(if mask & 0b0001 != 0 { 1.0 } else { 0.0 });
            extras.push(if mask & 0b0010 != 0 { 1.0 } else { 0.0 });
            extras.push(if mask & 0b0100 != 0 { 1.0 } else { 0.0 });
            extras.push(if mask & 0b1000 != 0 { 1.0 } else { 0.0 });
            extras.push(if self.last_feedback_seen { 0.0 } else { 1.0 });
            let stale = self
                .last_feedback_arrival_t
                .map(|arrival| step.saturating_sub(arrival) > 8)
                .unwrap_or(false);
            extras.push(if self.last_feedback_seen && stale { 1.0 } else { 0.0 });
            let age = self
                .last_feedback_arrival_t
                .map(|arrival| (step.saturating_sub(arrival) as f64 / 16.0).min(1.0))
                .unwrap_or(1.0);
            extras.push(age);
            extras.push(self.last_feedback_delay.clamp(0.0, 1.0));
        }
        if self.features.uses_m() {
            extras.extend_from_slice(&self.ema_short);
            extras.extend_from_slice(&self.ema_mid);
            extras.extend_from_slice(&self.ema_long);
            extras.extend_from_slice(&self.volatility);
        }
        debug_assert_eq!(extras.len(), self.features.extra_features());
        extras
    }

    fn features_for(&self, observation: &Observation, action: usize, extras: &[f64]) -> Vec<f64> {
        let base = with_action_slot(&observation.features, action);
        let mut features = Vec::with_capacity(self.features.input_dim());
        features.extend_from_slice(&base);
        features.extend_from_slice(extras);
        features
    }

    fn is_duplicate_decision(&self, decision_t: u64) -> bool {
        self.processed[..self.processed_len].contains(&decision_t)
    }

    fn mark_processed(&mut self, decision_t: u64) {
        self.processed[self.processed_next] = decision_t;
        self.processed_next = (self.processed_next + 1) % self.processed.len();
        if self.processed_len < self.processed.len() {
            self.processed_len += 1;
        }
    }

    fn ph_update(&mut self, error: f64, step: u64) -> bool {
        if self.ph_n < PH_MIN_SAMPLES {
            self.ph_n += 1;
            self.ph_sum += error;
            self.ph_sum_sq += error * error;
            if self.ph_n == PH_MIN_SAMPLES {
                let mean = self.ph_sum / self.ph_n as f64;
                let variance = (self.ph_sum_sq / self.ph_n as f64 - mean * mean).max(0.0);
                self.ph_ref_mean = mean;
                self.ph_ref_std = variance.sqrt().max(0.05);
            }
            return false;
        }
        let z = (error - self.ph_ref_mean) / self.ph_ref_std;
        self.ph_sum_pos = (self.ph_sum_pos + z - PH_DELTA).max(0.0);
        self.ph_sum_neg = (self.ph_sum_neg - z - PH_DELTA).max(0.0);
        let alarm = self.ph_sum_pos > PH_LAMBDA || self.ph_sum_neg > PH_LAMBDA;
        let cooldown_ok = self
            .last_forget_step
            .map(|last| step.saturating_sub(last) >= PH_COOLDOWN)
            .unwrap_or(true);
        alarm && cooldown_ok && self.forgets_this_trajectory < PH_MAX_FORGETS_PER_TRAJECTORY
    }

    fn forget_after_drift(&mut self, step: u64) {
        let params = self.model.to_vec();
        let scaled: Vec<f64> = params.iter().map(|value| value * PH_SHRINK).collect();
        let _ = self.model.load_vec(&scaled);
        self.baseline = BaselineRls::new();
        if let Some(current) = self.last_context {
            self.ema_short = current;
            self.ema_mid = current;
            self.ema_long = current;
            self.volatility = [0.0; 6];
        }
        self.ph_n = 0;
        self.ph_sum = 0.0;
        self.ph_sum_sq = 0.0;
        self.ph_ref_mean = 0.0;
        self.ph_ref_std = 0.0;
        self.ph_sum_pos = 0.0;
        self.ph_sum_neg = 0.0;
        self.drift_events += 1;
        self.forgets_this_trajectory += 1;
        self.last_forget_step = Some(step);
        self.drift_steps[self.drift_steps_next] = step;
        self.drift_steps_next = (self.drift_steps_next + 1) % self.drift_steps.len();
        if self.drift_steps_len < self.drift_steps.len() {
            self.drift_steps_len += 1;
        }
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

    pub fn drift_steps(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.drift_steps_len);
        let len = self.drift_steps.len();
        let start = if self.drift_steps_len < len {
            0
        } else {
            self.drift_steps_next
        };
        for offset in 0..self.drift_steps_len {
            out.push(self.drift_steps[(start + offset) % len]);
        }
        out
    }

    pub fn network_parameters(&self) -> usize {
        self.model.parameter_count()
    }
}

impl Policy for EnhancedResidualPolicy {
    fn id(&self) -> &'static str {
        self.id
    }

    fn network_parameters(&self) -> usize {
        self.model.parameter_count()
    }

    fn parameter_count(&self) -> usize {
        self.model.parameter_count() + ACTIONS * LINEAR_DIM
    }

    fn model_bytes(&self) -> usize {
        self.model.parameter_count() * 8
    }

    fn state_bytes(&self) -> usize {
        let network = self.model.parameter_count() * 8;
        let baseline = (ACTIONS * LINEAR_DIM + ACTIONS * LINEAR_DIM * LINEAR_DIM) * 8;
        // temporal arrays (5 x 6), feedback scalars, processed ring, PH state,
        // drift ring: fixed-size by construction.
        let temporal = (5 * 6 + 16 + 64 + 8 + 32) * 8;
        network + baseline + temporal
    }

    fn drift_events(&self) -> u64 {
        self.drift_events
    }

    fn reset_trajectory(&mut self) {
        self.last_context = None;
        self.ema_short = [0.0; 6];
        self.ema_mid = [0.0; 6];
        self.ema_long = [0.0; 6];
        self.volatility = [0.0; 6];
        self.change_rate = [0.0; 6];
        self.last_feedback_decision_t = None;
        self.last_feedback_arrival_t = None;
        self.last_feedback_mask = 0;
        self.last_feedback_delay = 0.0;
        self.last_feedback_seen = false;
        self.last_decision_step = 0;
        self.processed = [0; 64];
        self.processed_len = 0;
        self.processed_next = 0;
        self.ph_n = 0;
        self.ph_sum = 0.0;
        self.ph_sum_sq = 0.0;
        self.ph_ref_mean = 0.0;
        self.ph_ref_std = 0.0;
        self.ph_sum_pos = 0.0;
        self.ph_sum_neg = 0.0;
        self.forgets_this_trajectory = 0;
        self.last_forget_step = None;
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, step: u64) -> Decision {
        self.update_temporal(observation, step);
        let extras = self.extra_features(step);
        let baseline = self.baseline.score(&observation.features);
        let mut scores = [0.0; ACTIONS];
        let mut predicted = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if !observation.legal[action] {
                continue;
            }
            let features = self.features_for(observation, action, &extras);
            let prediction = self.model.predict(&features).unwrap_or(0.0);
            predicted[action] = prediction;
            scores[action] = (baseline[action] + prediction).clamp(0.0, 1.0);
        }
        let mut probs = masked_softmax(&scores, &observation.legal, self.temperature);
        mix_uniform(&mut probs, &observation.legal, self.epsilon);
        let action = sample(&probs, rng);
        let features = self.features_for(observation, action, &extras);
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = baseline;
        decision.features = features;
        decision.predicted = Some(predicted[action]);
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        if feedback.duplicate || !feedback.utility.is_finite() {
            return;
        }
        if self.is_duplicate_decision(feedback.decision_t) {
            return;
        }
        self.mark_processed(feedback.decision_t);
        self.last_feedback_decision_t = Some(feedback.decision_t);
        self.last_feedback_arrival_t = Some(feedback.arrival_t);
        self.last_feedback_mask = feedback.targets.mask;
        self.last_feedback_delay = (feedback.arrival_t.saturating_sub(feedback.decision_t) as f64
            / 6.0)
            .clamp(0.0, 1.0);
        self.last_feedback_seen = true;
        let target = feedback.utility - decision.baseline[decision.action];
        let predicted = decision
            .predicted
            .unwrap_or_else(|| self.model.predict(&decision.features).unwrap_or(0.0));
        let error = target - predicted;
        if self.features.uses_drift() && self.ph_update(error, feedback.arrival_t) {
            self.forget_after_drift(feedback.arrival_t);
        }
        if let Ok(UpdateOutcome::Accepted { .. }) =
            self.model.train_one(&decision.features, target, 1.0)
        {
            self.updates += 1;
        }
        self.bound_parameters();
        self.baseline.update(
            decision.action,
            &BaselineRls::features(&decision.context),
            feedback.utility,
        );
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "id": self.id,
            "features": self.features,
            "hidden": self.model.hidden(),
            "input_dim": self.model.input_dim(),
            "parameters": self.model.to_vec(),
            "baseline_weights": self.baseline.weights,
            "baseline_inverse": self.baseline.inverse,
            "baseline_updates": self.baseline.updates,
            "updates": self.updates,
            "drift_events": self.drift_events,
        }))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        let features: FeatureSet = serde_json::from_value(
            state
                .get("features")
                .cloned()
                .ok_or("missing features")?,
        )
        .map_err(|e| e.to_string())?;
        if features != self.features {
            return Err("snapshot feature set does not match the candidate".into());
        }
        if let Some(input_dim) = state.get("input_dim").and_then(|v| v.as_u64())
            && input_dim != self.model.input_dim() as u64
        {
            return Err("snapshot input width does not match the candidate".into());
        }
        let params: Vec<f64> = serde_json::from_value(
            state
                .get("parameters")
                .cloned()
                .ok_or("missing parameters")?,
        )
        .map_err(|e| e.to_string())?;
        self.model.load_vec(&params)?;
        if let Some(weights) = state.get("baseline_weights") {
            let weights: Vec<[f64; crate::policy::LINEAR_DIM]> =
                serde_json::from_value(weights.clone()).map_err(|e| e.to_string())?;
            if weights.len() != ACTIONS {
                return Err("snapshot baseline weights have the wrong action count".into());
            }
            self.baseline.weights = weights;
        }
        if let Some(inverse) = state.get("baseline_inverse") {
            let inverse: Vec<[[f64; crate::policy::LINEAR_DIM]; crate::policy::LINEAR_DIM]> =
                serde_json::from_value(inverse.clone()).map_err(|e| e.to_string())?;
            if inverse.len() != ACTIONS {
                return Err("snapshot baseline inverse has the wrong action count".into());
            }
            self.baseline.inverse = inverse;
        }
        if let Some(updates) = state.get("baseline_updates").and_then(|v| v.as_u64()) {
            self.baseline.updates = updates;
        }
        Ok(())
    }
}

/// Build one registered 1.11 research group. Existing 1.10 policies are reused
/// for B0/B1/B2 with the same hyperparameters and seed derivation as 1.10.
pub fn make_research_policy(id: &str, seed: u64, learning_rate: f64, epsilon: f64, temperature: f64) -> Result<Box<dyn Policy>, String> {
    use crate::neural_policy::{MlpMode, TinyMlpPolicy};
    use crate::policy::{DiscountedLinUcb, ExpertPolicy, StrongSimple};
    Ok(match id {
        "B0" => Box::new(ExpertPolicy::new(
            "B0",
            StrongSimple::new(epsilon, temperature),
            epsilon,
            temperature,
        )),
        "B1" => Box::new(DiscountedLinUcb::new(0.5, epsilon, temperature)),
        "B2" => Box::new(TinyMlpPolicy::new(
            "B2",
            MlpMode::Residual,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        "B2R" => Box::new(EnhancedResidualPolicy::new(
            "B2R",
            FeatureSet::None,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        "F" => Box::new(EnhancedResidualPolicy::new(
            "F",
            FeatureSet::F,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        "M" => Box::new(EnhancedResidualPolicy::new(
            "M",
            FeatureSet::M,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        "FM" => Box::new(EnhancedResidualPolicy::new(
            "FM",
            FeatureSet::Fm,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        "FMD" => Box::new(EnhancedResidualPolicy::new(
            "FMD",
            FeatureSet::Fmd,
            24,
            seed ^ 0x55,
            learning_rate,
            epsilon,
            temperature,
        )?),
        other => return Err(format!("unknown research group {other}")),
    })
}

pub fn research_group_ids() -> Vec<&'static str> {
    vec!["B0", "B1", "B2", "B2R", "F", "M", "FM", "FMD"]
}

/// Public helper for tests and reports.
pub fn wide_mlp_parameter_count(hidden: usize, input_dim: usize) -> usize {
    input_dim * hidden + 2 * hidden + 1
}

/// Keep the base feature layout explicit.
pub const _ACTION_SLOT_CHECK: usize = ACTION_SLOT;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{Family, Sim};
    use crate::neural_policy::{MlpMode, TinyMlpPolicy};

    fn weights() -> [f64; 4] {
        [0.45, 0.25, 0.15, 0.15]
    }

    #[test]
    fn wide_mlp_matches_1_10_tiny_mlp_bit_for_bit_at_24_inputs() {
        let seed = 1101u64 ^ 0x55;
        let config = OptimizerConfig {
            learning_rate: 0.01,
            global_clip_norm: 5.0,
            ..OptimizerConfig::default()
        };
        let mut wide = WideMlp::new(24, 24, seed, config).unwrap();
        let tiny = rill_intelligence::TinyMlp::with_config(24, seed, config).unwrap();
        assert_eq!(wide.parameter_count(), tiny.parameter_count());
        assert_eq!(wide.to_vec(), tiny.to_vec());
        let x: Vec<f64> = (0..24).map(|i| ((i * 7) % 23) as f64 / 23.0).collect();
        assert_eq!(wide.predict(&x).unwrap().to_bits(), tiny.predict(&x).unwrap().to_bits());
        wide.train_one(&x, 0.37, 1.0).unwrap();
        let mut tiny = tiny;
        tiny.train_one(&x, 0.37, 1.0).unwrap();
        assert_eq!(wide.to_vec(), tiny.to_vec());
    }

    #[test]
    fn future_perturbation_does_not_change_past_decisions() {
        let mut left = EnhancedResidualPolicy::new("FM", FeatureSet::Fm, 24, 7, 0.01, 0.05, 0.2).unwrap();
        let mut right = EnhancedResidualPolicy::new("FM", FeatureSet::Fm, 24, 7, 0.01, 0.05, 0.2).unwrap();
        let mut sim_left = Sim::new(Family::D03, "smoke", 99, &weights()).unwrap();
        let mut sim_right = Sim::new(Family::D03, "smoke", 99, &weights()).unwrap();
        let mut rng_left = Rng::new(11);
        let mut rng_right = Rng::new(11);
        for step in 0..80 {
            let obs_l = sim_left.observe();
            let obs_r = sim_right.observe();
            let d_l = left.decide(&obs_l, &mut rng_left, step);
            let d_r = right.decide(&obs_r, &mut rng_right, step);
            if step <= 60 {
                assert_eq!(d_l.action, d_r.action);
                assert_eq!(d_l.features, d_r.features);
            }
            let r_l = sim_left.step(d_l.action).unwrap();
            let r_r = sim_right.step(d_r.action).unwrap();
            let mut utility_r = r_r.utility;
            if step >= 60 {
                utility_r = (utility_r + 0.37).clamp(0.0, 1.0);
            }
            let feedback_l = Feedback {
                utility: r_l.utility,
                targets: r_l.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: r_l.observation.features[..18].try_into().unwrap(),
            };
            let feedback_r = Feedback {
                utility: utility_r,
                targets: r_r.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: r_r.observation.features[..18].try_into().unwrap(),
            };
            left.observe(&d_l, &feedback_l);
            right.observe(&d_r, &feedback_r);
        }
        // Past decisions matched above; also verify a fresh identical prefix
        // is unaffected by any future reward value.
        let mut a = EnhancedResidualPolicy::new("F", FeatureSet::F, 24, 9, 0.01, 0.05, 0.2).unwrap();
        let mut b = EnhancedResidualPolicy::new("F", FeatureSet::F, 24, 9, 0.01, 0.05, 0.2).unwrap();
        let mut sim = Sim::new(Family::D07, "smoke", 5, &weights()).unwrap();
        let mut rng_a = Rng::new(3);
        let mut rng_b = Rng::new(3);
        for step in 0..40 {
            let obs = sim.observe();
            let da = a.decide(&obs, &mut rng_a, step);
            let db = b.decide(&obs, &mut rng_b, step);
            if step <= 30 {
                assert_eq!(da.action, db.action);
            }
            let r = sim.step(da.action).unwrap();
            let fb = Feedback {
                utility: r.utility,
                targets: r.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: r.observation.features[..18].try_into().unwrap(),
            };
            a.observe(&da, &fb);
            if step < 30 {
                b.observe(&db, &fb);
            }
        }
    }

    #[test]
    fn missing_zero_duplicate_and_delayed_feedback_semantics() {
        let mut policy = EnhancedResidualPolicy::new("F", FeatureSet::F, 24, 5, 0.01, 0.05, 0.2).unwrap();
        let mut sim = Sim::new(Family::D07, "smoke", 17, &weights()).unwrap();
        let mut rng = Rng::new(13);
        let mut decisions = Vec::new();
        for step in 0..6 {
            let obs = sim.observe();
            let d = policy.decide(&obs, &mut rng, step);
            let r = sim.step(d.action).unwrap();
            decisions.push((d, r));
        }
        let (d0, r0) = decisions[0].clone();
        let fb0 = Feedback {
            utility: r0.utility,
            targets: r0.targets,
            decision_t: 0,
            arrival_t: 2,
            duplicate: false,
            next_context: r0.observation.features[..18].try_into().unwrap(),
        };
        let before = policy.updates;
        // Missing reward (NaN) must not update.
        let mut missing = fb0.clone();
        missing.utility = f64::NAN;
        policy.observe(&d0, &missing);
        assert_eq!(policy.updates, before);
        // Duplicate flag must not update.
        let mut dup = fb0.clone();
        dup.duplicate = true;
        policy.observe(&d0, &dup);
        assert_eq!(policy.updates, before);
        // Legal zero reward updates exactly once.
        let mut zero = fb0.clone();
        zero.utility = 0.0;
        policy.observe(&d0, &zero);
        assert_eq!(policy.updates, before + 1);
        // Re-delivered same decision_t must not update again.
        policy.observe(&d0, &zero);
        assert_eq!(policy.updates, before + 1);
        // A different decision with delayed arrival updates at its arrival.
        let (d1, r1) = decisions[1].clone();
        let fb1 = Feedback {
            utility: r1.utility,
            targets: r1.targets,
            decision_t: 1,
            arrival_t: 4,
            duplicate: false,
            next_context: r1.observation.features[..18].try_into().unwrap(),
        };
        policy.observe(&d1, &fb1);
        assert_eq!(policy.updates, before + 2);
        assert_eq!(policy.last_feedback_decision_t, Some(1));
    }

    #[test]
    fn trajectory_reset_clears_temporal_state_and_memory_is_bounded() {
        let mut policy = EnhancedResidualPolicy::new("FMD", FeatureSet::Fmd, 24, 21, 0.01, 0.05, 0.2).unwrap();
        let mut sim = Sim::new(Family::D05, "smoke", 31, &weights()).unwrap();
        let mut rng = Rng::new(17);
        let initial_bytes = policy.state_bytes();
        assert!(initial_bytes <= 262_144);
        for trajectory in 0..2 {
            policy.reset_trajectory();
            assert!(policy.last_context.is_none());
            assert_eq!(policy.processed_len, 0);
            assert_eq!(policy.ph_n, 0);
            let mut sim = Sim::new(Family::D05, "smoke", 31 + trajectory, &weights()).unwrap();
            for step in 0..500 {
                let obs = sim.observe();
                let d = policy.decide(&obs, &mut rng, step);
                let r = sim.step(d.action).unwrap();
                let fb = Feedback {
                    utility: r.utility,
                    targets: r.targets,
                    decision_t: step,
                    arrival_t: step,
                    duplicate: false,
                    next_context: r.observation.features[..18].try_into().unwrap(),
                };
                policy.observe(&d, &fb);
            }
            assert_eq!(policy.state_bytes(), initial_bytes);
            assert!(policy.state_bytes() <= 262_144);
        }
        let _ = &mut sim;
    }

    #[test]
    fn page_hinkley_detects_shift_and_stays_quiet_on_stable_residuals() {
        let mut stable = EnhancedResidualPolicy::new("FMD", FeatureSet::Fmd, 24, 3, 0.01, 0.05, 0.2).unwrap();
        let mut shifted = EnhancedResidualPolicy::new("FMD", FeatureSet::Fmd, 24, 3, 0.01, 0.05, 0.2).unwrap();
        let mut rng = Rng::new(5);
        for step in 0..600u64 {
            let obs = Observation {
                features: [0.5; FEATURES],
                legal: [true; ACTIONS],
            };
            let _ = stable.decide(&obs, &mut rng, step);
            let _ = shifted.decide(&obs, &mut rng, step);
        }
        // Direct detector-level test through synthetic residual errors.
        let mut detector = EnhancedResidualPolicy::new("FMD", FeatureSet::Fmd, 24, 3, 0.01, 0.05, 0.2).unwrap();
        for step in 0..200u64 {
            assert!(!detector.ph_update(0.01 * ((step % 3) as f64 - 1.0), step));
        }
        let mut triggered = false;
        for step in 200..600u64 {
            if detector.ph_update(0.45, step) {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "Page-Hinkley must trigger on a sustained residual shift");
        assert_eq!(detector.drift_events, 0, "trigger alone must not mutate state before forget");
    }

    #[test]
    fn b2r_matches_b2_through_the_research_factory() {
        let mut b2 = make_research_policy("B2", 1101, 0.01, 0.05, 0.2).unwrap();
        let mut b2r = make_research_policy("B2R", 1101, 0.01, 0.05, 0.2).unwrap();
        let mut sim_a = Sim::new(Family::D02, "smoke", 41, &weights()).unwrap();
        let mut sim_b = Sim::new(Family::D02, "smoke", 41, &weights()).unwrap();
        let mut rng_a = Rng::new(23);
        let mut rng_b = Rng::new(23);
        for step in 0..64 {
            let oa = sim_a.observe();
            let ob = sim_b.observe();
            let da = b2.decide(&oa, &mut rng_a, step);
            let db = b2r.decide(&ob, &mut rng_b, step);
            assert_eq!(da.action, db.action);
            assert_eq!(da.features, db.features);
            let ra = sim_a.step(da.action).unwrap();
            let rb = sim_b.step(db.action).unwrap();
            assert_eq!(ra.utility.to_bits(), rb.utility.to_bits());
            let fa = Feedback {
                utility: ra.utility,
                targets: ra.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: ra.observation.features[..18].try_into().unwrap(),
            };
            let fb = Feedback {
                utility: rb.utility,
                targets: rb.targets,
                decision_t: step,
                arrival_t: step,
                duplicate: false,
                next_context: rb.observation.features[..18].try_into().unwrap(),
            };
            b2.observe(&da, &fa);
            b2r.observe(&db, &fb);
        }
        let _ = MlpMode::Residual;
        let _ = TinyMlpPolicy::new("x", MlpMode::Residual, 24, 1, 0.01, 0.05, 0.2);
    }
}
