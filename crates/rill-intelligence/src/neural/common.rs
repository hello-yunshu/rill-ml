use serde::{Deserialize, Serialize};

pub const INPUT_DIM: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConfig {
    pub learning_rate: f64,
    pub epsilon: f64,
    pub global_clip_norm: f64,
    pub huber_delta: f64,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            epsilon: 1e-8,
            global_clip_norm: 5.0,
            huber_delta: 1.0,
        }
    }
}

impl OptimizerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err("learning_rate must be positive and finite".into());
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err("epsilon must be positive and finite".into());
        }
        if !self.global_clip_norm.is_finite() || self.global_clip_norm <= 0.0 {
            return Err("global_clip_norm must be positive and finite".into());
        }
        if !self.huber_delta.is_finite() || self.huber_delta <= 0.0 {
            return Err("huber_delta must be positive and finite".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaGrad {
    pub accumulators: Vec<f64>,
    pub accepted_steps: u64,
}

impl AdaGrad {
    pub fn new(len: usize) -> Self {
        Self {
            accumulators: vec![0.0; len],
            accepted_steps: 0,
        }
    }

    pub fn validate_len(&self, len: usize) -> Result<(), String> {
        if self.accumulators.len() != len {
            return Err("optimizer dimension mismatch".into());
        }
        if self.accumulators.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("invalid optimizer accumulator".into());
        }
        Ok(())
    }

    /// Apply one already-clipped dense gradient. Callers must ensure finite
    /// parameters and gradients and pass the same parameter layout as `grad`.
    pub fn step(
        &mut self,
        params: &mut [f64],
        grad: &[f64],
        config: &OptimizerConfig,
    ) -> Result<u64, String> {
        config.validate()?;
        if params.len() != grad.len() || self.accumulators.len() != params.len() {
            return Err("optimizer dimension mismatch".into());
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("non-finite gradient".into());
        }
        let norm = grad.iter().try_fold(0.0_f64, |sum, g| {
            let next = sum + g * g;
            if next.is_finite() {
                Ok(next)
            } else {
                Err("gradient norm overflow")
            }
        })?;
        let norm = norm.sqrt();
        if !norm.is_finite() {
            return Err("non-finite gradient norm".into());
        }
        let scale = if norm > config.global_clip_norm {
            config.global_clip_norm / norm
        } else {
            1.0
        };
        let mut next_acc = self.accumulators.clone();
        let mut next_params = params.to_vec();
        for i in 0..params.len() {
            let g = grad[i] * scale;
            let acc = self.accumulators[i] + g * g;
            if !acc.is_finite() || acc < 0.0 {
                return Err("invalid AdaGrad accumulator".into());
            }
            next_acc[i] = acc;
            next_params[i] -= config.learning_rate * g / (acc.sqrt() + config.epsilon);
            if !next_params[i].is_finite() {
                return Err("non-finite updated parameter".into());
            }
        }
        let next_steps = self
            .accepted_steps
            .checked_add(1)
            .ok_or("step counter overflow")?;
        self.accumulators = next_acc;
        params.copy_from_slice(&next_params);
        self.accepted_steps = next_steps;
        Ok(next_steps)
    }

    pub fn digest(&self) -> Result<String, String> {
        self.validate_len(self.accumulators.len())?;
        Ok(crate::neural::canonical::sha256_hex(
            &crate::neural::canonical::canonical_json(self)?,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum UpdateOutcome {
    Accepted { step: u64, effective_weight: f64 },
    ZeroWeight,
    NoTarget,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainEpochReport {
    pub samples: usize,
    pub accepted_samples: usize,
    pub zero_weight_samples: usize,
    pub no_target_samples: usize,
    pub rejected_samples: usize,
    pub accepted_steps: u64,
    pub steps_this_epoch: u64,
    pub mean_loss: f64,
}

pub fn huber(error: f64, delta: f64) -> f64 {
    let a = error.abs();
    if a <= delta {
        0.5 * error * error
    } else {
        delta * (a - 0.5 * delta)
    }
}

pub fn huber_derivative(error: f64, delta: f64) -> f64 {
    error.clamp(-delta, delta)
}

pub fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        let e = (-value).exp();
        1.0 / (1.0 + e)
    } else {
        let e = value.exp();
        e / (1.0 + e)
    }
}

pub fn require_finite_slice(values: &[f64], name: &str) -> Result<(), String> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!("{name} contains a non-finite value"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gradient_still_counts_as_accepted_optimizer_step() {
        let mut p = [1.0];
        let mut o = AdaGrad::new(1);
        let step = o.step(&mut p, &[0.0], &OptimizerConfig::default()).unwrap();
        assert_eq!(step, 1);
        assert_eq!(p, [1.0]);
        assert_eq!(o.accumulators, [0.0]);
    }

    #[test]
    fn rejects_bad_gradient_without_mutation() {
        let mut p = [1.0];
        let mut o = AdaGrad::new(1);
        let before = o.clone();
        assert!(
            o.step(&mut p, &[f64::NAN], &OptimizerConfig::default())
                .is_err()
        );
        assert_eq!(p, [1.0]);
        assert_eq!(o, before);
    }
}
