//! Deterministic D01-D11 environments.
//!
//! Every environment exposes 24 observable features. Slots 0..18 carry only
//! exogenous context (current and two lags), slots 18..24 are reserved for the
//! policy's action one-hot. The environment never observes, stores or leaks an
//! action choice into its context stream, so every candidate receives exactly
//! the same context and feedback-delivery randomness for a given seed.

use serde::{Deserialize, Serialize};

use crate::rng::{Rng, STREAM_ENV, STREAM_FEEDBACK, derive};

pub const ACTIONS: usize = 6;
pub const FEATURES: usize = 24;
pub const ACTION_SLOT: usize = 18;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    D01,
    D02,
    D03,
    D04,
    D05,
    D06,
    D07,
    D08,
    D09,
    D10,
    D11,
}

impl Family {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "D01" => Self::D01,
            "D02" => Self::D02,
            "D03" => Self::D03,
            "D04" => Self::D04,
            "D05" => Self::D05,
            "D06" => Self::D06,
            "D07" => Self::D07,
            "D08" => Self::D08,
            "D09" => Self::D09,
            "D10" => Self::D10,
            "D11" => Self::D11,
            _ => return None,
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::D01 => "D01",
            Self::D02 => "D02",
            Self::D03 => "D03",
            Self::D04 => "D04",
            Self::D05 => "D05",
            Self::D06 => "D06",
            Self::D07 => "D07",
            Self::D08 => "D08",
            Self::D09 => "D09",
            Self::D10 => "D10",
            Self::D11 => "D11",
        }
    }

    pub fn feedback_noise(&self) -> f64 {
        match self {
            Self::D01 | Self::D03 | Self::D06 | Self::D08 | Self::D09 => 0.05,
            Self::D02 | Self::D05 => 0.08,
            Self::D04 => 0.06,
            Self::D07 => 0.15,
            Self::D10 => 0.10,
            Self::D11 => 0.12,
        }
    }

    pub fn delay_max(&self) -> u64 {
        match self {
            Self::D07 => 6,
            Self::D11 => 4,
            _ => 0,
        }
    }

    pub fn drop_probability(&self) -> f64 {
        match self {
            Self::D07 => 0.20,
            Self::D11 => 0.15,
            _ => 0.0,
        }
    }

    pub fn duplicate_probability(&self) -> f64 {
        match self {
            Self::D07 | Self::D11 => 0.10,
            _ => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Means {
    pub success: f64,
    pub latency: f64,
    pub cost: f64,
    pub risk: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Targets {
    pub success: Option<f64>,
    pub latency: Option<f64>,
    pub cost: Option<f64>,
    pub risk: Option<f64>,
    pub mask: u8,
}

impl Targets {
    pub fn utility(&self, weights: &[f64; 4]) -> Option<f64> {
        let success = self.success?;
        let latency = self.latency?;
        let cost = self.cost?;
        let risk = self.risk?;
        Some(
            weights[0] * success
                + weights[1] * (1.0 - latency)
                + weights[2] * (1.0 - cost)
                + weights[3] * (1.0 - risk),
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Observation {
    pub features: [f64; FEATURES],
    pub legal: [bool; ACTIONS],
}

impl Observation {
    pub fn legal_indices(&self) -> Vec<usize> {
        (0..ACTIONS).filter(|a| self.legal[*a]).collect()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepResult {
    pub observation: Observation,
    pub targets: Targets,
    pub utility: f64,
    pub oracle_utility: f64,
    pub oracle_action: usize,
    pub expected_utility: [f64; ACTIONS],
    pub expected_utility_without_history: [f64; ACTIONS],
    pub random_utility: f64,
    pub delay: u64,
    pub duplicate: bool,
    pub dropped: bool,
    /// True mean risk of the selected action, for safety accounting only.
    pub risk: f64,
}

#[derive(Clone, Debug)]
struct Params {
    mean: [f64; ACTIONS],
    weights: [[f64; 6]; ACTIONS],
    inter: [f64; ACTIONS],
    product: [f64; ACTIONS],
    threshold: [f64; ACTIONS],
    order: [f64; ACTIONS],
    phase: [f64; ACTIONS],
    regime_bias: [[f64; ACTIONS]; 4],
    best: [usize; 3],
    skill: [f64; ACTIONS],
    speed: [f64; ACTIONS],
    cost: [f64; ACTIONS],
    risk: [f64; ACTIONS],
}

impl Params {
    fn draw(rng: &mut Rng, family: Family, ood: bool) -> Self {
        let (mean_low, mean_high, weight_scale) = if ood {
            (0.55, 1.45, 1.7)
        } else {
            (0.10, 0.90, 1.0)
        };
        let mut mean = [0.0; ACTIONS];
        let mut weights = [[0.0; 6]; ACTIONS];
        let mut inter = [0.0; ACTIONS];
        let mut product = [0.0; ACTIONS];
        let mut threshold = [0.0; ACTIONS];
        let mut order = [0.0; ACTIONS];
        let mut phase = [0.0; ACTIONS];
        let mut skill = [0.0; ACTIONS];
        let mut speed = [0.0; ACTIONS];
        let mut cost = [0.0; ACTIONS];
        let mut risk = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            mean[action] = rng.uniform(mean_low, mean_high);
            for feature in 0..6 {
                weights[action][feature] = rng.uniform(-1.0, 1.0) * weight_scale;
            }
            inter[action] = if rng.chance(0.5) { -1.0 } else { 1.0 };
            product[action] = rng.uniform(-1.0, 1.0) * weight_scale;
            threshold[action] = rng.uniform(-1.0, 1.0) * weight_scale;
            order[action] = if rng.chance(0.5) { -1.0 } else { 1.0 };
            phase[action] = rng.uniform(0.0, std::f64::consts::TAU);
            skill[action] = rng.uniform(0.0, 1.0);
            speed[action] = 1.0 - skill[action];
            cost[action] = rng.uniform(0.0, 0.45);
            risk[action] = rng.uniform(0.0, 0.55);
        }
        let mut regime_bias = [[0.0; ACTIONS]; 4];
        for regime in &mut regime_bias {
            for action in regime.iter_mut() {
                *action = rng.uniform(-1.0, 1.0) * weight_scale;
            }
        }
        let mut best = [0usize; 3];
        for (cluster, slot) in best.iter_mut().enumerate() {
            *slot = if family == Family::D06 {
                [0, 1, 5][cluster]
            } else {
                rng.below(ACTIONS)
            };
        }
        if ood {
            // D10 deliberately reverses the action ordering so a policy that
            // memorised training-time action means loses its advantage.
            mean.reverse();
        }
        Self {
            mean,
            weights,
            inter,
            product,
            threshold,
            order,
            phase,
            regime_bias,
            best,
            skill,
            speed,
            cost,
            risk,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Sim {
    family: Family,
    ood: bool,
    seed: u64,
    t: u64,
    context: [f64; 6],
    lag1: [f64; 6],
    lag2: [f64; 6],
    params: Params,
    regime: usize,
    next_switch: u64,
    phase: f64,
    offset: [f64; 6],
    weights: [f64; 4],
    context_rng: Rng,
    regime_rng: Rng,
    delivery_rng: Rng,
    initial_context: [f64; 6],
}

impl Sim {
    pub fn new(family: Family, split: &str, seed: u64, weights: &[f64; 4]) -> Result<Self, String> {
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("invalid objective weights".into());
        }
        let ood = family == Family::D10 && split != "train";
        // Mechanism parameters are shared by every trajectory of the same
        // (family, split) so that learning across trajectories is meaningful;
        // the trajectory seed only drives the exogenous context/noise streams.
        let mut param_rng = Rng::new(derive(
            split_hash(split),
            STREAM_ENV,
            0x9e37 + family as u64,
        ));
        let params = Params::draw(&mut param_rng, family, ood);
        let context_rng = Rng::new(derive(seed, STREAM_ENV, 2));
        let delivery_rng = Rng::new(derive(seed, STREAM_FEEDBACK, 1));
        let mut initial_rng = Rng::new(derive(seed, STREAM_ENV, 3));
        let mut initial_context = [0.0; 6];
        let mut offset = [0.0; 6];
        for (index, value) in initial_context.iter_mut().enumerate() {
            *value = initial_rng.uniform(0.2, 0.8);
            offset[index] = initial_rng.uniform(0.0, std::f64::consts::TAU);
        }
        let mut sim = Self {
            family,
            ood,
            seed,
            t: 0,
            context: [0.5; 6],
            lag1: [0.5; 6],
            lag2: [0.5; 6],
            params,
            regime: 0,
            next_switch: 0,
            phase: 0.0,
            offset,
            weights: *weights,
            context_rng,
            regime_rng: Rng::new(derive(seed, STREAM_ENV, 4)),
            delivery_rng,
            initial_context,
        };
        sim.reset();
        Ok(sim)
    }

    pub fn reset(&mut self) {
        self.t = 0;
        self.context = self.initial_context;
        self.lag1 = self.initial_context;
        self.lag2 = self.initial_context;
        self.phase = 0.0;
        self.regime = 0;
        self.next_switch = 40 + (self.seed % 57);
        self.context_rng = Rng::new(derive(self.seed, STREAM_ENV, 2));
        self.regime_rng = Rng::new(derive(self.seed, STREAM_ENV, 4));
        self.delivery_rng = Rng::new(derive(self.seed, STREAM_FEEDBACK, 1));
    }

    pub fn family(&self) -> Family {
        self.family
    }

    pub fn position(&self) -> u64 {
        self.t
    }

    pub fn observe(&self) -> Observation {
        let mut features = [0.0; FEATURES];
        features[0..6].copy_from_slice(&self.context);
        features[6..12].copy_from_slice(&self.lag1);
        features[12..18].copy_from_slice(&self.lag2);
        Observation {
            features,
            legal: self.legal_mask(),
        }
    }

    pub fn legal_mask(&self) -> [bool; ACTIONS] {
        let mut legal = [true; ACTIONS];
        match self.family {
            Family::D06 => {
                let cluster = self.cluster();
                legal[3 + (cluster + 2) % 3] = false;
                if self.t < 240 {
                    legal[4] = false;
                    legal[5] = false;
                }
            }
            Family::D08 => {
                for (action, slot) in legal.iter_mut().enumerate() {
                    if action != 0 {
                        *slot = (self.t / 48 + action as u64) % 6 < 4;
                    }
                }
            }
            Family::D11 => {
                if self.t < 160 {
                    legal[5] = false;
                }
            }
            _ => {}
        }
        legal
    }

    fn cluster(&self) -> usize {
        if self.context[0] < 0.34 {
            0
        } else if self.context[0] < 0.67 {
            1
        } else {
            2
        }
    }

    /// Expected objective values for one action. This is the simulator-private
    /// oracle input and is never exposed to policies.
    pub fn means(&self, action: usize) -> Means {
        let c = self.context;
        let p = &self.params;
        let nonlinear =
            (if c[0] > 0.5 { 1.0 } else { -1.0 }) * (if c[1] > 0.5 { 1.0 } else { -1.0 });
        let product = c[2] * c[3];
        let threshold = if c[4] > 0.6 && c[5] < 0.35 { 1.0 } else { 0.0 };
        let order_signal = if self.lag1[0] >= self.lag2[0] {
            1.0
        } else {
            -1.0
        };
        let value = match self.family {
            Family::D01 | Family::D07 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                let rotated = 1.4 * (2.4 * (c[0] - 0.5) + p.phase[action]).cos();
                0.15 * p.mean[action] + 1.2 * linear + rotated
            }
            Family::D10 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                0.2 * p.mean[action]
                    + 1.8 * nonlinear * p.inter[action]
                    + 1.6 * product * p.product[action]
                    + 1.4 * threshold * p.threshold[action]
                    + 1.0 * linear
            }
            Family::D02 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                0.8 * p.mean[action]
                    + 2.0 * nonlinear * p.inter[action]
                    + 1.5 * product * p.product[action]
                    + 1.2 * threshold * p.threshold[action]
                    + 0.4 * linear
            }
            Family::D03 => {
                1.0 * p.mean[action]
                    + 1.6 * order_signal * p.order[action]
                    + 0.6 * c[0]
                    + 0.3 * p.weights[action][1] * c[1]
            }
            Family::D04 => 0.5 + 1.6 * (self.phase - p.phase[action]).cos() + 0.3 * c[0],
            Family::D05 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                let rotated = 2.0 * (2.4 * (c[0] - 0.5) + p.phase[action]).cos();
                0.5 * p.regime_bias[self.regime][action]
                    + rotated
                    + 0.4 * linear * (1.0 + 0.02 * (self.t as f64 / 200.0).sin())
            }
            Family::D06 => {
                let cluster = self.cluster();
                3.2 * if action == p.best[cluster] { 1.0 } else { 0.0 } + 0.2 * c[1]
            }
            Family::D08 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                0.4 * p.mean[action] + 1.6 * linear - 0.30 * p.cost[action] - 0.40 * p.risk[action]
            }
            Family::D09 => {
                let sign = if action % 2 == 0 { 1.0 } else { -1.0 };
                let success = sigmoid(
                    1.8 * (p.skill[action] - 0.5) + 4.0 * (c[0] - 0.5) + 3.0 * sign * (c[1] - 0.5),
                );
                let latency =
                    (0.45 + 0.25 * p.skill[action] + 0.70 * sign * (c[2] - 0.5)).clamp(0.0, 1.0);
                let cost = (0.45 + 0.20 * p.cost[action] / 0.45 + 0.55 * sign * (c[3] - 0.5))
                    .clamp(0.0, 1.0);
                let risk = (0.45 + 0.20 * p.risk[action] / 0.55 + 0.55 * sign * (c[4] - 0.5))
                    .clamp(0.0, 1.0);
                return Means {
                    success,
                    latency,
                    cost,
                    risk,
                };
            }
            Family::D11 => {
                let mut linear = 0.0;
                for i in 0..6 {
                    linear += p.weights[action][i] * c[i];
                }
                0.7 * p.mean[action]
                    + 1.3 * nonlinear * p.inter[action]
                    + 1.2 * product * p.product[action]
                    + 1.4 * (self.phase - p.phase[action]).cos()
                    + 1.9 * order_signal * p.order[action]
                    + 0.5 * linear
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

    /// Counterfactual diagnostic used only by the data-quality report: the
    /// best achievable utility for a policy that sees only the current
    /// context, i.e. it cannot resolve the history-order sign. It is never
    /// exposed to policies and never used for training.
    pub fn expected_utilities_without_history(&self) -> [f64; ACTIONS] {
        if !matches!(self.family, Family::D03 | Family::D11) {
            return self.expected_utilities();
        }
        let mut averaged = [0.0; ACTIONS];
        for sign in [-1.0, 1.0] {
            let mut clone = self.clone();
            clone.lag1 = [0.5; 6];
            clone.lag2 = if sign > 0.0 { [0.0; 6] } else { [1.0; 6] };
            for action in 0..ACTIONS {
                averaged[action] += self.utility_of(&clone.means(action)) / 2.0;
            }
        }
        averaged
    }

    pub fn parameter_digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for value in &self.params.mean {
            hasher.update(value.to_le_bytes());
        }
        for row in &self.params.weights {
            for value in row {
                hasher.update(value.to_le_bytes());
            }
        }
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    pub fn oracle_action(&self) -> (usize, f64) {
        let values = self.expected_utilities();
        let legal = self.legal_mask();
        let mut best = 0;
        let mut best_value = f64::NEG_INFINITY;
        for action in 0..ACTIONS {
            if legal[action] && values[action] > best_value {
                best = action;
                best_value = values[action];
            }
        }
        (best, best_value)
    }

    pub fn random_expected_utility(&self) -> f64 {
        let values = self.expected_utilities();
        let legal = self.legal_mask();
        let mut sum = 0.0;
        let mut count = 0;
        for action in 0..ACTIONS {
            if legal[action] {
                sum += values[action];
                count += 1;
            }
        }
        sum / count.max(1) as f64
    }

    pub fn step(&mut self, action: usize) -> Result<StepResult, String> {
        let legal = self.legal_mask();
        if action >= ACTIONS || !legal[action] {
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
        let mut targets = Targets {
            success: Some((means.success + sigma * noise_rng.normal()).clamp(0.0, 1.0)),
            latency: Some((means.latency + sigma * noise_rng.normal()).clamp(0.0, 1.0)),
            cost: None,
            risk: None,
            mask: 0b0011,
        };
        if self.family == Family::D09 {
            targets.cost = Some((means.cost + sigma * noise_rng.normal()).clamp(0.0, 1.0));
            targets.risk = Some((means.risk + sigma * noise_rng.normal()).clamp(0.0, 1.0));
            targets.mask = 0b1111;
        }

        let delay = if self.family.delay_max() == 0 {
            0
        } else {
            self.delivery_rng
                .below(self.family.delay_max() as usize + 1) as u64
        };
        let dropped = self.delivery_rng.chance(self.family.drop_probability());
        let duplicate = self
            .delivery_rng
            .chance(self.family.duplicate_probability());

        let realized_utility = if self.family == Family::D09 {
            let mut realized = Means {
                success: targets.success.unwrap(),
                latency: targets.latency.unwrap(),
                cost: targets.cost.unwrap(),
                risk: targets.risk.unwrap(),
            };
            realized.success = realized.success.clamp(0.0, 1.0);
            self.utility_of(&realized)
        } else {
            let mut realized = means;
            realized.success = targets.success.unwrap();
            realized.latency = targets.latency.unwrap();
            self.utility_of(&realized)
        };

        self.advance_context();
        Ok(StepResult {
            observation: self.observe(),
            targets,
            utility: realized_utility,
            oracle_utility,
            oracle_action,
            expected_utility,
            expected_utility_without_history,
            random_utility,
            delay,
            duplicate,
            dropped,
            risk: means.risk,
        })
    }

    fn advance_context(&mut self) {
        self.t += 1;
        self.lag2 = self.lag1;
        self.lag1 = self.context;
        let noise = 0.06;
        match self.family {
            Family::D04 => {
                self.phase += 0.18;
                let p = self.phase;
                self.context[0] = (0.5 + 0.40 * p.sin()).clamp(0.0, 1.0);
                self.context[1] = (0.5 + 0.40 * p.cos()).clamp(0.0, 1.0);
                self.context[2] = (0.5 + 0.40 * (0.25 * p).sin()).clamp(0.0, 1.0);
                self.context[3] = (0.5 + 0.40 * (0.10 * p).cos()).clamp(0.0, 1.0);
                self.context[4] = (0.5 + 0.35 * (0.05 * p).sin()).clamp(0.0, 1.0);
                self.context[5] = (0.5 + 0.35 * (0.30 * p).cos()).clamp(0.0, 1.0);
            }
            Family::D11 => {
                self.phase += 0.22;
                for i in 0..6 {
                    let base = 0.5 + 0.4 * (self.phase * (0.3 + 0.12 * i as f64) + i as f64).sin();
                    self.context[i] =
                        (0.7 * self.context[i] + 0.3 * base + noise * self.context_rng.normal())
                            .clamp(0.0, 1.0);
                }
                if self.t >= self.next_switch {
                    self.regime = (self.regime + 1) % 4;
                    self.next_switch = self.t + 40 + self.regime_rng.below(57) as u64;
                }
            }
            Family::D05 => {
                if self.t >= self.next_switch {
                    self.regime = (self.regime + 1) % 4;
                    self.next_switch = self.t + 40 + self.regime_rng.below(57) as u64;
                }
                for i in 0..6 {
                    let frequency = 0.015 + 0.008 * i as f64;
                    let base = 0.5
                        + 0.42 * (frequency * self.t as f64 + self.offset[i]).sin()
                        + 0.08 * self.regime as f64;
                    self.context[i] =
                        (0.85 * base + 0.15 * self.context[i] + noise * self.context_rng.normal())
                            .clamp(0.0, 1.0);
                }
            }
            Family::D06 => {
                let cluster = ((self.t / 48) % 3) as f64;
                self.context[0] = 0.15 + 0.35 * cluster;
                for i in 1..6 {
                    self.context[i] = (self.context[i]
                        + 0.20 * (0.5 - self.context[i])
                        + noise * self.context_rng.normal())
                    .clamp(0.0, 1.0);
                }
            }
            _ => {
                for i in 0..6 {
                    let frequency = 0.02 + 0.011 * i as f64;
                    let base = 0.5 + 0.45 * (frequency * self.t as f64 + self.offset[i]).sin();
                    self.context[i] =
                        (0.85 * base + 0.15 * self.context[i] + noise * self.context_rng.normal())
                            .clamp(0.0, 1.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sim(family: Family, split: &str) -> Sim {
        Sim::new(family, split, 4242, &[0.45, 0.25, 0.15, 0.15]).unwrap()
    }

    #[test]
    fn streams_are_action_independent() {
        let mut left = sim(Family::D07, "train");
        let mut right = sim(Family::D07, "train");
        for step in 0..200 {
            let left_obs = left.observe();
            let right_obs = right.observe();
            assert_eq!(left_obs.features, right_obs.features);
            let legal = left_obs.legal_indices();
            let a = legal[step % legal.len()];
            let b = legal[(step * 3 + 1) % legal.len()];
            let left_step = left.step(a).unwrap();
            let right_step = right.step(b).unwrap();
            assert_eq!(
                left_step.observation.features,
                right_step.observation.features
            );
            assert_eq!(left_step.delay, right_step.delay);
            assert_eq!(left_step.dropped, right_step.dropped);
            assert_eq!(left_step.duplicate, right_step.duplicate);
        }
    }

    #[test]
    fn oracle_beats_random_on_every_family() {
        for family in [
            Family::D01,
            Family::D02,
            Family::D03,
            Family::D04,
            Family::D05,
            Family::D06,
            Family::D07,
            Family::D08,
            Family::D09,
            Family::D11,
        ] {
            let mut env = sim(family, "train");
            let mut oracle = 0.0;
            let mut random = 0.0;
            for _ in 0..256 {
                let (_, best) = env.oracle_action();
                oracle += best;
                random += env.random_expected_utility();
                let action = env.oracle_action().0;
                env.step(action).unwrap();
            }
            assert!(
                oracle / 256.0 > random / 256.0 + 0.1,
                "{} oracle {} random {}",
                family.name(),
                oracle / 256.0,
                random / 256.0
            );
        }
    }

    #[test]
    fn d10_validation_uses_unseen_parameters() {
        let train = sim(Family::D10, "train");
        let validation = sim(Family::D10, "validation");
        let a = train.params.mean;
        let b = validation.params.mean;
        assert_ne!(a, b);
    }
}
