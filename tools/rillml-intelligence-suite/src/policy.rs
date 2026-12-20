//! L1 policies: shared/context/action baselines, three fusion mechanisms,
//! discounted LinUCB and linear residual candidates.
//!
//! Every policy observes only selected-action feedback. Unselected rewards,
//! simulator latents, family labels and phase labels never enter a decision.

use serde::{Deserialize, Serialize};

use crate::env::{ACTIONS, FEATURES, Observation, Targets};
use crate::rng::Rng;

pub const CONTEXT_DIM: usize = 18;
pub const LINEAR_DIM: usize = CONTEXT_DIM + 1;

#[derive(Debug, Clone)]
pub struct Feedback {
    pub utility: f64,
    pub targets: Targets,
    pub decision_t: u64,
    pub arrival_t: u64,
    pub duplicate: bool,
    pub next_context: [f64; CONTEXT_DIM],
}

#[derive(Debug, Clone)]
pub struct Decision {
    pub action: usize,
    pub propensity: f64,
    pub probs: [f64; ACTIONS],
    pub context: [f64; FEATURES],
    pub expert_q: [f64; 4],
    /// Per-action baseline scores at decision time (residual semantics).
    pub baseline: [f64; ACTIONS],
    /// Model input for the chosen action (24 features with action one-hot).
    pub features: Vec<f64>,
    /// Temporal token sequence for the chosen action, if used.
    pub tokens: Vec<Vec<f64>>,
    /// Decision-time latent for T2 head updates.
    pub latent: Option<Vec<f64>>,
    /// Multi-objective head predictions for the chosen action.
    pub heads: Option<[f64; 4]>,
    /// Decision-time residual prediction for the chosen action (research
    /// diagnostics / drift detectors only).
    pub predicted: Option<f64>,
}

impl Decision {
    pub fn empty(context: [f64; FEATURES]) -> Self {
        Self {
            action: 0,
            propensity: 1.0,
            probs: [0.0; ACTIONS],
            context,
            expert_q: [0.0; 4],
            baseline: [0.0; ACTIONS],
            features: Vec::new(),
            tokens: Vec::new(),
            latent: None,
            heads: None,
            predicted: None,
        }
    }
}

pub trait Policy {
    fn id(&self) -> &'static str;
    fn parameter_count(&self) -> usize;
    fn model_bytes(&self) -> usize;
    fn decide(&mut self, observation: &Observation, rng: &mut Rng, step: u64) -> Decision;
    fn observe(&mut self, decision: &Decision, feedback: &Feedback);
    fn snapshot(&self) -> Option<serde_json::Value> {
        None
    }
    fn restore(&mut self, _state: &serde_json::Value) -> Result<(), String> {
        Err("snapshot not supported".into())
    }
    /// Research harness hook: clear trajectory-scoped temporal state while
    /// preserving learned parameters across trajectories. Existing 1.10
    /// policies have no trajectory-scoped state, so the default is a no-op.
    fn reset_trajectory(&mut self) {}
    /// Fixed state footprint reported by the research harness.
    fn state_bytes(&self) -> usize {
        self.model_bytes()
    }
    /// Cumulative drift-detector triggers (zero for non-detector policies).
    fn drift_events(&self) -> u64 {
        0
    }
    /// Learned network parameter count (excluding lookup/baseline tables).
    fn network_parameters(&self) -> usize {
        self.parameter_count()
    }
}

pub fn with_action_slot(context: &[f64; FEATURES], action: usize) -> [f64; FEATURES] {
    let mut features = *context;
    for slot in ACTION_SLOT_RANGE {
        features[slot] = 0.0;
    }
    features[crate::env::ACTION_SLOT + action] = 1.0;
    features
}

const ACTION_SLOT_RANGE: std::ops::Range<usize> = crate::env::ACTION_SLOT..FEATURES;

pub fn masked_softmax(
    scores: &[f64; ACTIONS],
    legal: &[bool; ACTIONS],
    temperature: f64,
) -> [f64; ACTIONS] {
    let mut out = [0.0; ACTIONS];
    let mut max = f64::NEG_INFINITY;
    for action in 0..ACTIONS {
        if legal[action] {
            max = max.max(scores[action]);
        }
    }
    if !max.is_finite() {
        let count = legal.iter().filter(|x| **x).count().max(1) as f64;
        for action in 0..ACTIONS {
            if legal[action] {
                out[action] = 1.0 / count;
            }
        }
        return out;
    }
    let mut sum = 0.0;
    for action in 0..ACTIONS {
        if legal[action] {
            let value = ((scores[action] - max) / temperature)
                .clamp(-60.0, 0.0)
                .exp();
            out[action] = value;
            sum += value;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        let count = legal.iter().filter(|x| **x).count().max(1) as f64;
        for action in 0..ACTIONS {
            out[action] = if legal[action] { 1.0 / count } else { 0.0 };
        }
    } else {
        for value in &mut out {
            *value /= sum;
        }
    }
    out
}

pub fn mix_uniform(probs: &mut [f64; ACTIONS], legal: &[bool; ACTIONS], epsilon: f64) {
    let count = legal.iter().filter(|x| **x).count().max(1) as f64;
    for action in 0..ACTIONS {
        if !legal[action] {
            probs[action] = 0.0;
        } else {
            probs[action] = (1.0 - epsilon) * probs[action] + epsilon / count;
        }
    }
}

pub fn sample(probs: &[f64; ACTIONS], rng: &mut Rng) -> usize {
    let draw = rng.next_f64();
    let mut cumulative = 0.0;
    for action in 0..ACTIONS {
        cumulative += probs[action];
        if draw < cumulative {
            return action;
        }
    }
    probs.iter().rposition(|p| *p > 0.0).unwrap_or(0)
}

fn greedy_with_epsilon(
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

/// Expert interface used by the fusion policies.
pub trait Expert {
    fn score(&self, observation: &Observation) -> [f64; ACTIONS];
    fn learn(&mut self, decision: &Decision, feedback: &Feedback);
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SharedExpert {
    pub counts: [f64; ACTIONS],
    pub means: [f64; ACTIONS],
}

impl SharedExpert {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Expert for SharedExpert {
    fn score(&self, _observation: &Observation) -> [f64; ACTIONS] {
        self.means
    }

    fn learn(&mut self, decision: &Decision, feedback: &Feedback) {
        let action = decision.action;
        self.counts[action] += 1.0;
        let alpha = (1.0 / self.counts[action]).max(0.01);
        self.means[action] += alpha * (feedback.utility - self.means[action]);
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActionEwmaExpert {
    pub counts: [f64; ACTIONS],
    pub means: [f64; ACTIONS],
}

impl ActionEwmaExpert {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Expert for ActionEwmaExpert {
    fn score(&self, _observation: &Observation) -> [f64; ACTIONS] {
        self.means
    }

    fn learn(&mut self, decision: &Decision, feedback: &Feedback) {
        let action = decision.action;
        self.counts[action] += 1.0;
        let alpha = (1.0 / self.counts[action]).max(0.05);
        self.means[action] += alpha * (feedback.utility - self.means[action]);
    }
}

pub const CONTEXT_BUCKETS: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEwmaExpert {
    pub fast: Vec<[f64; ACTIONS]>,
    pub slow: Vec<[f64; ACTIONS]>,
    pub fast_err: Vec<[f64; ACTIONS]>,
    pub slow_err: Vec<[f64; ACTIONS]>,
}

impl Default for ContextEwmaExpert {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextEwmaExpert {
    pub fn new() -> Self {
        Self {
            fast: vec![[0.0; ACTIONS]; CONTEXT_BUCKETS],
            slow: vec![[0.0; ACTIONS]; CONTEXT_BUCKETS],
            fast_err: vec![[0.0; ACTIONS]; CONTEXT_BUCKETS],
            slow_err: vec![[0.0; ACTIONS]; CONTEXT_BUCKETS],
        }
    }

    pub fn bucket(observation: &Observation) -> usize {
        let mut bucket = 0usize;
        for feature in 0..4 {
            let bin = ((observation.features[feature] * 8.0) as usize).min(7);
            bucket = bucket * 8 + bin;
        }
        bucket % CONTEXT_BUCKETS
    }

    fn blended(&self, bucket: usize) -> [f64; ACTIONS] {
        let mut out = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            let fast_weight = 1.0 / (1.0 + self.fast_err[bucket][action].sqrt());
            let slow_weight = 1.0 / (1.0 + self.slow_err[bucket][action].sqrt());
            let total = fast_weight + slow_weight;
            out[action] = (fast_weight * self.fast[bucket][action]
                + slow_weight * self.slow[bucket][action])
                / total;
        }
        out
    }
}

impl Expert for ContextEwmaExpert {
    fn score(&self, observation: &Observation) -> [f64; ACTIONS] {
        self.blended(Self::bucket(observation))
    }

    fn learn(&mut self, decision: &Decision, feedback: &Feedback) {
        let bucket = Self::bucket(&Observation {
            features: decision.context,
            legal: [true; ACTIONS],
        });
        let action = decision.action;
        let fast_error = feedback.utility - self.fast[bucket][action];
        let slow_error = feedback.utility - self.slow[bucket][action];
        self.fast[bucket][action] += 0.25 * fast_error;
        self.slow[bucket][action] += 0.03 * slow_error;
        self.fast_err[bucket][action] +=
            0.05 * (fast_error * fast_error - self.fast_err[bucket][action]);
        self.slow_err[bucket][action] +=
            0.02 * (slow_error * slow_error - self.slow_err[bucket][action]);
    }
}

/// Recursive least squares with exponential forgetting, one model per action.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlsModel {
    pub weights: [[f64; LINEAR_DIM]; ACTIONS],
    pub inverse: Vec<[[f64; LINEAR_DIM]; LINEAR_DIM]>,
    pub updates: u64,
}

impl RlsModel {
    pub fn new() -> Self {
        let mut inverse = vec![[[0.0; LINEAR_DIM]; LINEAR_DIM]; ACTIONS];
        for action in 0..ACTIONS {
            for row in 0..LINEAR_DIM {
                inverse[action][row][row] = 1.0;
            }
        }
        Self {
            weights: [[0.0; LINEAR_DIM]; ACTIONS],
            inverse,
            updates: 0,
        }
    }

    pub fn features(observation: &Observation) -> [f64; LINEAR_DIM] {
        let mut x = [0.0; LINEAR_DIM];
        x[0] = 1.0;
        x[1..].copy_from_slice(&observation.features[..CONTEXT_DIM]);
        x
    }

    pub fn predict(&self, action: usize, x: &[f64; LINEAR_DIM]) -> f64 {
        let mut value = 0.0;
        for i in 0..LINEAR_DIM {
            value += self.weights[action][i] * x[i];
        }
        value
    }

    pub fn score(&self, observation: &Observation) -> [f64; ACTIONS] {
        let x = Self::features(observation);
        let mut out = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            out[action] = self.predict(action, &x).clamp(0.0, 1.0);
        }
        out
    }

    pub fn uncertainty(&self, action: usize, x: &[f64; LINEAR_DIM]) -> f64 {
        let mut value = 0.0;
        for row in 0..LINEAR_DIM {
            if x[row] == 0.0 {
                continue;
            }
            let mut inner = 0.0;
            for col in 0..LINEAR_DIM {
                inner += self.inverse[action][row][col] * x[col];
            }
            value += x[row] * inner;
        }
        value.max(0.0).sqrt()
    }

    pub fn update(&mut self, action: usize, x: &[f64; LINEAR_DIM], target: f64, forgetting: f64) {
        let mut px = [0.0; LINEAR_DIM];
        for row in 0..LINEAR_DIM {
            let mut sum = 0.0;
            for col in 0..LINEAR_DIM {
                sum += self.inverse[action][row][col] * x[col];
            }
            px[row] = sum;
        }
        let mut denom = forgetting;
        for i in 0..LINEAR_DIM {
            denom += x[i] * px[i];
        }
        if !denom.is_finite() || denom <= 1e-9 {
            return;
        }
        let prediction = self.predict(action, x);
        let error = (target - prediction).clamp(-4.0, 4.0);
        let mut gain = [0.0; LINEAR_DIM];
        for i in 0..LINEAR_DIM {
            gain[i] = px[i] / denom;
        }
        for i in 0..LINEAR_DIM {
            self.weights[action][i] += gain[i] * error;
        }
        for row in 0..LINEAR_DIM {
            for col in 0..LINEAR_DIM {
                self.inverse[action][row][col] =
                    (self.inverse[action][row][col] - px[row] * px[col] / denom) / forgetting;
            }
        }
        self.updates += 1;
        if self.updates % 4096 == 0 {
            self.sanitize(action);
        }
    }

    fn sanitize(&mut self, action: usize) {
        for row in 0..LINEAR_DIM {
            for col in row..LINEAR_DIM {
                let value = 0.5 * (self.inverse[action][row][col] + self.inverse[action][col][row]);
                self.inverse[action][row][col] = value;
                self.inverse[action][col][row] = value;
            }
            if !self.inverse[action][row][row].is_finite() || self.inverse[action][row][row] < 1e-6
            {
                self.inverse[action][row][row] = 1e-6;
            }
        }
    }
}

pub struct ExpertPolicy<E: Expert> {
    id: &'static str,
    pub expert: E,
    pub epsilon: f64,
    pub temperature: f64,
}

impl<E: Expert> ExpertPolicy<E> {
    pub fn new(id: &'static str, expert: E, epsilon: f64, temperature: f64) -> Self {
        Self {
            id,
            expert,
            epsilon,
            temperature,
        }
    }
}

impl<E: Expert + Send> Policy for ExpertPolicy<E> {
    fn id(&self) -> &'static str {
        self.id
    }

    fn parameter_count(&self) -> usize {
        // Baselines are counted as their stored mean/bucket tables.
        ACTIONS * (CONTEXT_BUCKETS * 4 + 2)
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let scores = self.expert.score(observation);
        let (action, probs) = greedy_with_epsilon(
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
        self.expert.learn(decision, feedback);
    }
}

pub struct StrongSimple {
    pub model: RlsModel,
    pub epsilon: f64,
    pub temperature: f64,
}

impl StrongSimple {
    pub fn new(epsilon: f64, temperature: f64) -> Self {
        Self {
            model: RlsModel::new(),
            epsilon,
            temperature,
        }
    }
}

impl Expert for StrongSimple {
    fn score(&self, observation: &Observation) -> [f64; ACTIONS] {
        self.model.score(observation)
    }

    fn learn(&mut self, decision: &Decision, feedback: &Feedback) {
        let x = RlsModel::features(&Observation {
            features: decision.context,
            legal: [true; ACTIONS],
        });
        self.model
            .update(decision.action, &x, feedback.utility, 0.99995);
    }
}

/// EXP4 over four experts. Mixture probabilities are recorded per decision and
/// delayed feedback is applied against the decision-time snapshot.
pub struct Exp4Fusion {
    pub experts: [Box<dyn Expert>; 4],
    pub weights: [f64; 4],
    pub epsilon: f64,
    pub temperature: f64,
    pub eta: f64,
    pub p_min: f64,
}

impl Exp4Fusion {
    pub fn new(
        experts: [Box<dyn Expert>; 4],
        epsilon: f64,
        temperature: f64,
        eta: f64,
        p_min: f64,
    ) -> Self {
        Self {
            experts,
            weights: [0.25; 4],
            epsilon,
            temperature,
            eta,
            p_min,
        }
    }

    fn expert_distributions(&self, observation: &Observation) -> [[f64; ACTIONS]; 4] {
        let mut out = [[0.0; ACTIONS]; 4];
        for (index, expert) in self.experts.iter().enumerate() {
            out[index] = masked_softmax(
                &expert.score(observation),
                &observation.legal,
                self.temperature,
            );
        }
        out
    }

    fn mixture(
        &self,
        distributions: &[[f64; ACTIONS]; 4],
        legal: &[bool; ACTIONS],
    ) -> [f64; ACTIONS] {
        let mut probs = [0.0; ACTIONS];
        let total: f64 = self.weights.iter().sum();
        for action in 0..ACTIONS {
            if !legal[action] {
                continue;
            }
            let mut value = 0.0;
            for index in 0..4 {
                value += self.weights[index] / total * distributions[index][action];
            }
            probs[action] = (1.0 - self.epsilon) * value;
        }
        mix_uniform(&mut probs, legal, self.epsilon);
        probs
    }
}

impl Policy for Exp4Fusion {
    fn id(&self) -> &'static str {
        "exp4"
    }

    fn parameter_count(&self) -> usize {
        4 * ACTIONS * (CONTEXT_BUCKETS + 2)
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let distributions = self.expert_distributions(observation);
        let probs = self.mixture(&distributions, &observation.legal);
        let action = sample(&probs, rng);
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action].max(1e-6);
        decision.probs = probs;
        for index in 0..4 {
            decision.expert_q[index] = distributions[index][action];
        }
        let scores = self.experts[3].score(observation);
        decision.baseline = scores;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn snapshot(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({"weights": self.weights}))
    }

    fn restore(&mut self, state: &serde_json::Value) -> Result<(), String> {
        self.weights =
            serde_json::from_value(state.get("weights").cloned().ok_or("missing weights")?)
                .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let p = decision.propensity.max(self.p_min);
        for index in 0..4 {
            let estimated = (decision.expert_q[index] * feedback.utility / p).clamp(0.0, 5.0);
            let loss = 1.0 - estimated.min(1.0);
            self.weights[index] *= (-self.eta * loss).exp();
        }
        let sum: f64 = self.weights.iter().sum();
        if !sum.is_finite() || sum <= 1e-12 {
            self.weights = [0.25; 4];
        } else {
            for weight in &mut self.weights {
                *weight /= sum;
            }
        }
        for expert in &mut self.experts {
            expert.learn(decision, feedback);
        }
    }
}

/// Context-gated mixture: gate weights per context bucket, updated only from
/// selected-action IPS estimates. No unselected reward is ever synthesised.
pub struct GatingFusion {
    pub experts: [Box<dyn Expert>; 4],
    pub gates: Vec<[f64; 4]>,
    pub epsilon: f64,
    pub temperature: f64,
    pub eta: f64,
    pub p_min: f64,
}

impl GatingFusion {
    pub fn new(
        experts: [Box<dyn Expert>; 4],
        epsilon: f64,
        temperature: f64,
        eta: f64,
        p_min: f64,
    ) -> Self {
        Self {
            experts,
            gates: vec![[0.25; 4]; CONTEXT_BUCKETS],
            epsilon,
            temperature,
            eta,
            p_min,
        }
    }

    fn bucket(observation: &Observation) -> usize {
        ContextEwmaExpert::bucket(observation)
    }

    fn gate_weights(&self, bucket: usize) -> [f64; 4] {
        let sum: f64 = self.gates[bucket].iter().sum();
        let mut out = [0.25; 4];
        if sum.is_finite() && sum > 1e-12 {
            for index in 0..4 {
                out[index] = self.gates[bucket][index] / sum;
            }
        }
        out
    }
}

impl Policy for GatingFusion {
    fn id(&self) -> &'static str {
        "gating"
    }

    fn parameter_count(&self) -> usize {
        4 * CONTEXT_BUCKETS + 4 * ACTIONS * CONTEXT_BUCKETS
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let bucket = Self::bucket(observation);
        let gates = self.gate_weights(bucket);
        let mut distributions = [[0.0; ACTIONS]; 4];
        for (index, expert) in self.experts.iter().enumerate() {
            distributions[index] = masked_softmax(
                &expert.score(observation),
                &observation.legal,
                self.temperature,
            );
        }
        let mut probs = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            if !observation.legal[action] {
                continue;
            }
            let mut value = 0.0;
            for index in 0..4 {
                value += gates[index] * distributions[index][action];
            }
            probs[action] = (1.0 - self.epsilon) * value;
        }
        mix_uniform(&mut probs, &observation.legal, self.epsilon);
        let action = sample(&probs, rng);
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action].max(1e-6);
        decision.probs = probs;
        for index in 0..4 {
            decision.expert_q[index] = distributions[index][action];
        }
        decision.baseline = self.experts[3].score(observation);
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let bucket = ContextEwmaExpert::bucket(&Observation {
            features: decision.context,
            legal: [true; ACTIONS],
        });
        let p = decision.propensity.max(self.p_min);
        for index in 0..4 {
            let estimated = (decision.expert_q[index] * feedback.utility / p).clamp(0.0, 5.0);
            let loss = 1.0 - estimated.min(1.0);
            self.gates[bucket][index] *= (-self.eta * loss).exp();
        }
        let sum: f64 = self.gates[bucket].iter().sum();
        if !sum.is_finite() || sum <= 1e-12 {
            self.gates[bucket] = [0.25; 4];
        } else {
            for weight in &mut self.gates[bucket] {
                *weight /= sum;
            }
        }
        for expert in &mut self.experts {
            expert.learn(decision, feedback);
        }
    }
}

/// Residual fusion: StrongSimple baseline plus a context-memory residual that
/// is trained on `utility - baseline_at_decision` and added back at inference.
pub struct ResidualFusion {
    pub baseline: StrongSimple,
    pub residual: ContextEwmaExpert,
    pub epsilon: f64,
    pub temperature: f64,
}

impl ResidualFusion {
    pub fn new(epsilon: f64, temperature: f64) -> Self {
        Self {
            baseline: StrongSimple::new(0.0, temperature),
            residual: ContextEwmaExpert::new(),
            epsilon,
            temperature,
        }
    }

    fn combined_scores(&self, observation: &Observation) -> ([f64; ACTIONS], [f64; ACTIONS]) {
        let base = self.baseline.score(observation);
        let residual = self.residual.score(observation);
        let mut combined = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            combined[action] = (base[action] + residual[action]).clamp(0.0, 1.0);
        }
        (base, combined)
    }
}

impl Policy for ResidualFusion {
    fn id(&self) -> &'static str {
        "residual_fusion"
    }

    fn parameter_count(&self) -> usize {
        ACTIONS * LINEAR_DIM * LINEAR_DIM + 4 * ACTIONS * CONTEXT_BUCKETS
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let (base, combined) = self.combined_scores(observation);
        let (action, probs) = greedy_with_epsilon(
            &combined,
            &observation.legal,
            self.temperature,
            self.epsilon,
            rng,
        );
        let mut decision = Decision::empty(observation.features);
        decision.action = action;
        decision.propensity = probs[action];
        decision.probs = probs;
        decision.baseline = base;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let baseline_value = decision.baseline[decision.action];
        self.baseline.learn(decision, feedback);
        let mut residual_feedback = feedback.clone();
        residual_feedback.utility = (feedback.utility - baseline_value).clamp(-1.0, 1.0);
        self.residual.learn(decision, &residual_feedback);
    }
}

pub struct LinearResidual {
    pub baseline: StrongSimple,
    pub model: RlsModel,
    pub epsilon: f64,
    pub temperature: f64,
}

impl LinearResidual {
    pub fn new(epsilon: f64, temperature: f64) -> Self {
        Self {
            baseline: StrongSimple::new(0.0, temperature),
            model: RlsModel::new(),
            epsilon,
            temperature,
        }
    }
}

impl Policy for LinearResidual {
    fn id(&self) -> &'static str {
        "linear_residual"
    }

    fn parameter_count(&self) -> usize {
        2 * ACTIONS * LINEAR_DIM + 2 * ACTIONS * LINEAR_DIM * LINEAR_DIM
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let base = self.baseline.score(observation);
        let residual = self.model.score(observation);
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            scores[action] = (base[action] + residual[action]).clamp(0.0, 1.0);
        }
        let (action, probs) = greedy_with_epsilon(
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
        decision.baseline = base;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let baseline_value = decision.baseline[decision.action];
        self.baseline.learn(decision, feedback);
        let x = RlsModel::features(&Observation {
            features: decision.context,
            legal: [true; ACTIONS],
        });
        self.model.update(
            decision.action,
            &x,
            (feedback.utility - baseline_value).clamp(-1.0, 1.0),
            0.99995,
        );
    }
}

/// Discounted LinUCB with per-action inverse covariance and an explicit
/// exploration bonus separated from the predicted mean.
pub struct DiscountedLinUcb {
    pub model: RlsModel,
    pub beta: f64,
    pub epsilon: f64,
    pub temperature: f64,
}

impl DiscountedLinUcb {
    pub fn new(beta: f64, epsilon: f64, temperature: f64) -> Self {
        Self {
            model: RlsModel::new(),
            beta,
            epsilon,
            temperature,
        }
    }
}

impl Policy for DiscountedLinUcb {
    fn id(&self) -> &'static str {
        "discounted_linucb"
    }

    fn parameter_count(&self) -> usize {
        ACTIONS * LINEAR_DIM * LINEAR_DIM
    }

    fn model_bytes(&self) -> usize {
        self.parameter_count() * 8
    }

    fn decide(&mut self, observation: &Observation, rng: &mut Rng, _step: u64) -> Decision {
        let x = RlsModel::features(observation);
        let mut scores = [0.0; ACTIONS];
        let mut means = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            let mean = self.model.predict(action, &x);
            means[action] = mean;
            scores[action] = mean + self.beta * self.model.uncertainty(action, &x);
        }
        let (action, probs) = greedy_with_epsilon(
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
        decision.baseline = means;
        decision.features = with_action_slot(&observation.features, action).to_vec();
        decision
    }

    fn observe(&mut self, decision: &Decision, feedback: &Feedback) {
        let x = RlsModel::features(&Observation {
            features: decision.context,
            legal: [true; ACTIONS],
        });
        self.model
            .update(decision.action, &x, feedback.utility, 0.995);
    }
}

pub fn build_l1_policies(
    epsilon: f64,
    temperature: f64,
    eta: f64,
    p_min: f64,
) -> Vec<Box<dyn Policy>> {
    let experts = || -> [Box<dyn Expert>; 4] {
        [
            Box::new(SharedExpert::new()),
            Box::new(ActionEwmaExpert::new()),
            Box::new(ContextEwmaExpert::new()),
            Box::new(StrongSimple::new(0.0, temperature)),
        ]
    };
    vec![
        Box::new(ExpertPolicy::new(
            "shared",
            SharedExpert::new(),
            epsilon,
            temperature,
        )),
        Box::new(ExpertPolicy::new(
            "action_ewma",
            ActionEwmaExpert::new(),
            epsilon,
            temperature,
        )),
        Box::new(ExpertPolicy::new(
            "context_ewma",
            ContextEwmaExpert::new(),
            epsilon,
            temperature,
        )),
        Box::new(ExpertPolicy::new(
            "strong_simple",
            StrongSimple::new(epsilon, temperature),
            epsilon,
            temperature,
        )),
        Box::new(Exp4Fusion::new(experts(), epsilon, temperature, eta, p_min)),
        Box::new(GatingFusion::new(
            experts(),
            epsilon,
            temperature,
            eta,
            p_min,
        )),
        Box::new(ResidualFusion::new(epsilon, temperature)),
        Box::new(LinearResidual::new(epsilon, temperature)),
        Box::new(DiscountedLinUcb::new(0.5, epsilon, temperature)),
    ]
}
