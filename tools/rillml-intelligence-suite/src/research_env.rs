//! 1.11 research-only temporal scenarios: T0 no-temporal control, T1 trend
//! reversal, T2 abrupt drift and T3 periodic recurrence.
//!
//! These environments keep the 24-feature contract (18 exogenous context slots
//! plus 6 action slots), the same action set and the same feedback rules as
//! D01-D11. They are reported separately and are never counted in the frozen
//! D01-D11 primary/neural metrics. Parameter selection uses the same
//! pre-registered independent-pilot balance rule as generator v1.4.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::env::{
    ACTIONS, ACTION_SLOT, FEATURES, Means, Observation, ParamAudit, StepResult, Targets,
    PARAM_AUDIT_CAP, PARAM_AUDIT_DOMINANCE_MAX, PARAM_AUDIT_GAP_MIN,
};
use crate::rng::{Rng, STREAM_ENV, STREAM_FEEDBACK, derive};

pub const RESEARCH_GENERATOR: &str = "rillml-intelligence-generator-v1.4";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResearchFamily {
    T0,
    T1,
    T2,
    T3,
}

impl ResearchFamily {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "T0" => Self::T0,
            "T1" => Self::T1,
            "T2" => Self::T2,
            "T3" => Self::T3,
            _ => return None,
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::T0 => "T0",
            Self::T1 => "T1",
            Self::T2 => "T2",
            Self::T3 => "T3",
        }
    }

    pub fn feedback_noise(&self) -> f64 {
        match self {
            Self::T0 | Self::T1 | Self::T2 | Self::T3 => 0.05,
        }
    }

    pub fn is_temporal(&self) -> bool {
        !matches!(self, Self::T0)
    }
}

#[derive(Clone, Debug)]
struct ResearchParams {
    mean: [f64; ACTIONS],
    weights: [[f64; 6]; ACTIONS],
    sign: [f64; ACTIONS],
    phase: [f64; ACTIONS],
    regime_bias: [[f64; ACTIONS]; 4],
    cost: [f64; ACTIONS],
    risk: [f64; ACTIONS],
}

impl ResearchParams {
    fn draw(rng: &mut Rng) -> Self {
        let mut mean = [0.0; ACTIONS];
        let mut weights = [[0.0; 6]; ACTIONS];
        let mut sign = [0.0; ACTIONS];
        let mut phase = [0.0; ACTIONS];
        let mut cost = [0.0; ACTIONS];
        let mut risk = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            mean[action] = rng.uniform(-1.0, 1.0);
            for feature in 0..6 {
                weights[action][feature] = rng.uniform(-1.0, 1.0);
            }
            sign[action] = if rng.chance(0.5) { -1.0 } else { 1.0 };
            phase[action] = rng.uniform(0.0, std::f64::consts::TAU);
            cost[action] = rng.uniform(0.0, 0.45);
            risk[action] = rng.uniform(0.0, 0.55);
        }
        let mut regime_bias = [[0.0; ACTIONS]; 4];
        for regime in &mut regime_bias {
            for action in regime.iter_mut() {
                *action = rng.uniform(-1.0, 1.0);
            }
        }
        Self {
            mean,
            weights,
            sign,
            phase,
            regime_bias,
            cost,
            risk,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResearchSim {
    family: ResearchFamily,
    seed: u64,
    t: u64,
    context: [f64; 6],
    lag1: [f64; 6],
    lag2: [f64; 6],
    params: ResearchParams,
    regime: usize,
    next_switch: u64,
    offset: [f64; 6],
    weights: [f64; 4],
    context_rng: Rng,
    regime_rng: Rng,
    initial_context: [f64; 6],
    drift_times: Vec<u64>,
}

impl ResearchSim {
    pub fn new(
        family: ResearchFamily,
        split: &str,
        seed: u64,
        weights: &[f64; 4],
    ) -> Result<(Self, ParamAudit), String> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("invalid objective weights".into());
        }
        let (params, audit) = Self::select_params_cached(family, split, weights);
        Ok((Self::assemble(family, seed, weights, params), audit))
    }

    pub fn param_audit(
        family: ResearchFamily,
        split: &str,
        weights: &[f64; 4],
    ) -> Result<ParamAudit, String> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("invalid objective weights".into());
        }
        Ok(Self::select_params_cached(family, split, weights).1)
    }

    fn select_params_cached(
        family: ResearchFamily,
        split: &str,
        weights: &[f64; 4],
    ) -> (ResearchParams, ParamAudit) {
        #[derive(Hash, Eq, PartialEq)]
        struct Key {
            family: ResearchFamily,
            split: String,
            weights: [u64; 4],
        }
        static CACHE: OnceLock<Mutex<HashMap<Key, (ResearchParams, ParamAudit)>>> = OnceLock::new();
        let key = Key {
            family,
            split: split.to_string(),
            weights: weights.map(f64::to_bits),
        };
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock()
            && let Some(hit) = guard.get(&key)
        {
            return hit.clone();
        }
        let value = Self::select_params(family, split, weights);
        if let Ok(mut guard) = cache.lock() {
            guard.insert(key, value.clone());
        }
        value
    }

    fn select_params(
        family: ResearchFamily,
        split: &str,
        weights: &[f64; 4],
    ) -> (ResearchParams, ParamAudit) {
        let salt = 0xa000 + family as u64;
        let mut best: Option<(f64, ResearchParams, ParamAudit)> = None;
        let mut rejected_dominance = 0u32;
        let mut rejected_gap = 0u32;
        for attempt in 0..PARAM_AUDIT_CAP {
            let mut param_rng = Rng::new(derive(
                split_hash(split),
                STREAM_ENV,
                salt.wrapping_add((attempt as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            ));
            let params = ResearchParams::draw(&mut param_rng);
            let (dominance, gap) = Self::pilot_metrics(family, params.clone(), weights);
            let dominance_bad = dominance > PARAM_AUDIT_DOMINANCE_MAX;
            let gap_bad = gap < PARAM_AUDIT_GAP_MIN;
            if !dominance_bad && !gap_bad {
                let audit = ParamAudit {
                    family: family.name().into(),
                    split: split.into(),
                    generator: RESEARCH_GENERATOR.into(),
                    attempts: attempt + 1,
                    rejected: attempt,
                    rejected_dominance,
                    rejected_gap,
                    cap: PARAM_AUDIT_CAP,
                    dominance,
                    random_oracle_gap: gap,
                    fell_back_to_best: false,
                };
                return (params, audit);
            }
            if dominance_bad {
                rejected_dominance += 1;
            }
            if gap_bad {
                rejected_gap += 1;
            }
            let score = (PARAM_AUDIT_DOMINANCE_MAX - dominance).min(gap - PARAM_AUDIT_GAP_MIN);
            let better = match &best {
                Some((value, _, _)) => score > *value,
                None => true,
            };
            if better {
                best = Some((
                    score,
                    params,
                    ParamAudit {
                        family: family.name().into(),
                        split: split.into(),
                        generator: RESEARCH_GENERATOR.into(),
                        attempts: attempt + 1,
                        rejected: attempt,
                        rejected_dominance,
                        rejected_gap,
                        cap: PARAM_AUDIT_CAP,
                        dominance,
                        random_oracle_gap: gap,
                        fell_back_to_best: true,
                    },
                ));
            }
        }
        match best {
            Some((_, params, mut audit)) => {
                audit.rejected = PARAM_AUDIT_CAP;
                audit.rejected_dominance = rejected_dominance;
                audit.rejected_gap = rejected_gap;
                audit.fell_back_to_best = true;
                (params, audit)
            }
            None => {
                let mut param_rng = Rng::new(derive(split_hash(split), STREAM_ENV, salt));
                let params = ResearchParams::draw(&mut param_rng);
                let (dominance, gap) = Self::pilot_metrics(family, params.clone(), weights);
                (
                    params,
                    ParamAudit {
                        family: family.name().into(),
                        split: split.into(),
                        generator: RESEARCH_GENERATOR.into(),
                        attempts: 1,
                        rejected: 0,
                        rejected_dominance: 0,
                        rejected_gap: 0,
                        cap: PARAM_AUDIT_CAP,
                        dominance,
                        random_oracle_gap: gap,
                        fell_back_to_best: true,
                    },
                )
            }
        }
    }

    fn pilot_metrics(
        family: ResearchFamily,
        params: ResearchParams,
        weights: &[f64; 4],
    ) -> (f64, f64) {
        let mut counts = [0usize; ACTIONS];
        let mut steps = 0usize;
        let mut oracle = 0.0;
        let mut random = 0.0;
        for index in 0..96u64 {
            let mut probe = Self::assemble(family, 0x5eed_0000 + index, weights, params.clone());
            for _ in 0..128 {
                let (action, utility) = probe.oracle_action();
                counts[action] += 1;
                steps += 1;
                oracle += utility;
                random += probe.random_expected_utility();
                probe.advance_context();
            }
        }
        let dominance = counts.iter().copied().max().unwrap_or(0) as f64 / steps.max(1) as f64;
        (
            dominance,
            oracle / steps.max(1) as f64 - random / steps.max(1) as f64,
        )
    }

    fn assemble(
        family: ResearchFamily,
        seed: u64,
        weights: &[f64; 4],
        params: ResearchParams,
    ) -> Self {
        let mut initial_rng = Rng::new(derive(seed, STREAM_ENV, 3));
        let mut initial_context = [0.0; 6];
        let mut offset = [0.0; 6];
        for (index, value) in initial_context.iter_mut().enumerate() {
            *value = initial_rng.uniform(0.2, 0.8);
            offset[index] = initial_rng.uniform(0.0, std::f64::consts::TAU);
        }
        let mut sim = Self {
            family,
            seed,
            t: 0,
            context: [0.5; 6],
            lag1: [0.5; 6],
            lag2: [0.5; 6],
            params,
            regime: 0,
            next_switch: 0,
            offset,
            weights: *weights,
            context_rng: Rng::new(derive(seed, STREAM_ENV, 2)),
            regime_rng: Rng::new(derive(seed, STREAM_ENV, 4)),
            initial_context,
            drift_times: Vec::new(),
        };
        sim.reset();
        sim
    }

    pub fn reset(&mut self) {
        self.t = 0;
        self.context = self.initial_context;
        self.lag1 = self.initial_context;
        self.lag2 = self.initial_context;
        self.regime = 0;
        self.next_switch = 72 + (self.seed % 33);
        self.context_rng = Rng::new(derive(self.seed, STREAM_ENV, 2));
        self.regime_rng = Rng::new(derive(self.seed, STREAM_ENV, 4));
        self.drift_times.clear();
    }

    pub fn family(&self) -> ResearchFamily {
        self.family
    }

    pub fn position(&self) -> u64 {
        self.t
    }

    pub fn drift_times(&self) -> &[u64] {
        &self.drift_times
    }

    pub fn observe(&self) -> Observation {
        let mut features = [0.0; FEATURES];
        features[0..6].copy_from_slice(&self.context);
        features[6..12].copy_from_slice(&self.lag1);
        features[12..18].copy_from_slice(&self.lag2);
        Observation {
            features,
            legal: [true; ACTIONS],
        }
    }

    pub fn legal_mask(&self) -> [bool; ACTIONS] {
        [true; ACTIONS]
    }

    fn trend_phase(&self) -> f64 {
        (self.t % 128) as f64 / 128.0
    }

    fn trend_level(&self) -> f64 {
        let p = self.trend_phase();
        if p < 0.5 {
            -1.0 + 4.0 * p
        } else {
            3.0 - 4.0 * p
        }
    }

    fn trend_direction(&self) -> f64 {
        if self.trend_phase() < 0.5 {
            1.0
        } else {
            -1.0
        }
    }

    pub fn means(&self, action: usize) -> Means {
        self.means_with_direction(action, None)
    }

    fn means_with_direction(&self, action: usize, direction_override: Option<f64>) -> Means {
        let c = self.context;
        let p = &self.params;
        let mut linear = 0.0;
        for i in 0..6 {
            linear += p.weights[action][i] * c[i];
        }
        let value = match self.family {
            ResearchFamily::T0 => 0.5 * p.mean[action] + 1.4 * linear,
            ResearchFamily::T1 => {
                1.7 * direction_override.unwrap_or_else(|| self.trend_direction())
                    * p.sign[action]
                    + 0.5 * p.mean[action]
                    + 0.5 * linear
            }
            ResearchFamily::T2 => {
                1.3 * p.regime_bias[self.regime][action] + 0.3 * p.mean[action] + 0.6 * linear
            }
            ResearchFamily::T3 => {
                let phase = 2.0 * std::f64::consts::PI * self.t as f64 / 96.0;
                1.4 * (phase - p.phase[action]).cos() + 0.3 * p.mean[action] + 0.5 * linear
            }
        };
        let success = sigmoid(value);
        let latency = (0.80 - 0.60 * success + 0.15 * p.cost[action]).clamp(0.0, 1.0);
        Means {
            success,
            latency,
            cost: p.cost[action],
            risk: p.risk[action],
        }
    }

    pub fn utility_of(&self, means: &Means) -> f64 {
        self.weights[0] * means.success
            + self.weights[1] * (1.0 - means.latency)
            + self.weights[2] * (1.0 - means.cost)
            + self.weights[3] * (1.0 - means.risk)
    }

    pub fn expected_utilities(&self) -> [f64; ACTIONS] {
        let mut out = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            out[action] = self.utility_of(&self.means(action));
        }
        out
    }

    pub fn expected_utilities_without_history(&self) -> [f64; ACTIONS] {
        if !matches!(self.family, ResearchFamily::T1) {
            return self.expected_utilities();
        }
        // T1 counterfactual: a policy that sees the current context level but
        // not the trend direction must average the two directions equally.
        let mut averaged = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            let plus = self.utility_of(&self.means_with_direction(action, Some(1.0)));
            let minus = self.utility_of(&self.means_with_direction(action, Some(-1.0)));
            averaged[action] = 0.5 * (plus + minus);
        }
        averaged
    }

    pub fn oracle_action(&self) -> (usize, f64) {
        let values = self.expected_utilities();
        let mut best = 0;
        let mut best_value = f64::NEG_INFINITY;
        for action in 0..ACTIONS {
            if values[action] > best_value {
                best = action;
                best_value = values[action];
            }
        }
        (best, best_value)
    }

    pub fn random_expected_utility(&self) -> f64 {
        let values = self.expected_utilities();
        values.iter().sum::<f64>() / ACTIONS as f64
    }

    pub fn step(&mut self, action: usize) -> Result<StepResult, String> {
        if action >= ACTIONS {
            return Err(format!("illegal action {action} at step {}", self.t));
        }
        let means = self.means(action);
        let (oracle_action, oracle_utility) = self.oracle_action();
        let expected_utility = self.expected_utilities();
        let expected_utility_without_history = self.expected_utilities_without_history();
        let random_utility = self.random_expected_utility();

        let mut noise_rng = Rng::new(derive(
            self.seed,
            STREAM_FEEDBACK,
            1000 + self.t.wrapping_mul(8) + action as u64,
        ));
        let sigma = self.family.feedback_noise();
        let targets = Targets {
            success: Some((means.success + sigma * noise_rng.normal()).clamp(0.0, 1.0)),
            latency: Some((means.latency + sigma * noise_rng.normal()).clamp(0.0, 1.0)),
            cost: None,
            risk: None,
            mask: 0b0011,
        };
        let realized = Means {
            success: targets.success.unwrap(),
            latency: targets.latency.unwrap(),
            cost: means.cost,
            risk: means.risk,
        };
        let utility = self.utility_of(&realized);
        self.advance_context();
        Ok(StepResult {
            observation: self.observe(),
            targets,
            utility,
            oracle_utility,
            oracle_action,
            expected_utility,
            expected_utility_without_history,
            random_utility,
            delay: 0,
            duplicate: false,
            dropped: false,
            risk: means.risk,
        })
    }

    fn advance_context(&mut self) {
        self.t += 1;
        self.lag2 = self.lag1;
        self.lag1 = self.context;
        let noise = 0.05;
        match self.family {
            ResearchFamily::T0 => {
                for value in &mut self.context {
                    *value = self.context_rng.uniform(0.05, 0.95);
                }
            }
            ResearchFamily::T1 => {
                let z = self.trend_level();
                let phase = self.t as f64 * 0.13;
                for i in 0..6 {
                    let direction = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let base = 0.5
                        + 0.35 * z * direction
                        + 0.08 * (phase + self.offset[i]).sin();
                    self.context[i] =
                        (base + noise * self.context_rng.normal()).clamp(0.0, 1.0);
                }
            }
            ResearchFamily::T2 => {
                if self.t >= self.next_switch {
                    self.regime = (self.regime + 1) % 4;
                    self.next_switch = self.t + 80 + self.regime_rng.below(41) as u64;
                    self.drift_times.push(self.t);
                }
                for i in 0..6 {
                    let frequency = 0.02 + 0.011 * i as f64;
                    let base = 0.5
                        + 0.35 * (frequency * self.t as f64 + self.offset[i]).sin();
                    self.context[i] =
                        (0.85 * base + 0.15 * self.context[i] + noise * self.context_rng.normal())
                            .clamp(0.0, 1.0);
                }
            }
            ResearchFamily::T3 => {
                let phase = 2.0 * std::f64::consts::PI * self.t as f64 / 96.0;
                for i in 0..6 {
                    let base = 0.5
                        + 0.35 * (phase + self.offset[i]).sin()
                        + 0.10 * (2.0 * phase + 0.5 * self.offset[i]).sin();
                    self.context[i] =
                        (base + noise * self.context_rng.normal()).clamp(0.0, 1.0);
                }
            }
        }
    }
}

fn split_hash(split: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in split.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// Keep ACTION_SLOT referenced so a future feature-layout change cannot
/// silently shift the action one-hot slots.
const _: () = assert!(ACTION_SLOT == 18);

#[cfg(test)]
mod tests {
    use super::*;

    fn weights() -> [f64; 4] {
        [0.45, 0.25, 0.15, 0.15]
    }

    #[test]
    fn research_scenarios_are_deterministic_and_bounded() {
        for family in [
            ResearchFamily::T0,
            ResearchFamily::T1,
            ResearchFamily::T2,
            ResearchFamily::T3,
        ] {
            let (mut left, audit) =
                ResearchSim::new(family, "research-smoke", 77, &weights()).unwrap();
            let (mut right, _) = ResearchSim::new(family, "research-smoke", 77, &weights()).unwrap();
            assert!(audit.attempts >= 1 && audit.attempts <= PARAM_AUDIT_CAP);
            for _ in 0..256 {
                let a = left.observe();
                let b = right.observe();
                assert_eq!(a.features, b.features);
                let action = left.oracle_action().0;
                assert_eq!(action, right.oracle_action().0);
                let l = left.step(action).unwrap();
                let r = right.step(action).unwrap();
                assert_eq!(l.utility.to_bits(), r.utility.to_bits());
                assert!(l.utility.is_finite());
            }
        }
    }

    #[test]
    fn t2_drift_times_are_monotone_and_triggered() {
        let (mut sim, _) = ResearchSim::new(ResearchFamily::T2, "research-dev11", 11, &weights()).unwrap();
        for _ in 0..384 {
            let action = sim.oracle_action().0;
            sim.step(action).unwrap();
        }
        let times = sim.drift_times().to_vec();
        assert!(!times.is_empty(), "T2 must contain abrupt drifts");
        assert!(times.windows(2).all(|pair| pair[0] < pair[1]));
    }
}
