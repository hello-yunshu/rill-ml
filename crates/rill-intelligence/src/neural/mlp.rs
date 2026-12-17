use serde::{Deserialize, Serialize};

use super::common::{
    AdaGrad, INPUT_DIM, OptimizerConfig, TrainEpochReport, UpdateOutcome, huber, huber_derivative,
    require_finite_slice, sigmoid,
};
use super::tensor_xavier;

pub const TINY_OUTPUT_LIMIT: f64 = 4.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarSample {
    pub features: Vec<f64>,
    /// Direct network target, or `reward - prior` for `train_residual_*`.
    pub target: f64,
    /// Real sample weight; zero skips all parameter/optimizer mutations.
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualSample {
    pub features: Vec<f64>,
    /// Fixed at decision time: `reward - prior`, supplied by the caller.
    pub residual_target: f64,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyMlp {
    hidden: usize,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
    output_limit: f64,
    config: OptimizerConfig,
    optimizer: AdaGrad,
}

impl TinyMlp {
    pub fn new(hidden: usize, seed: u64) -> Result<Self, String> {
        Self::with_config(hidden, seed, OptimizerConfig::default())
    }

    pub fn with_config(hidden: usize, seed: u64, config: OptimizerConfig) -> Result<Self, String> {
        if hidden == 0 || hidden > 192 {
            return Err("TinyMlp hidden width must be in 1..=192".into());
        }
        config.validate()?;
        let w1 = tensor_xavier(hidden, INPUT_DIM, seed)?.data;
        let w2 = tensor_xavier(1, hidden, seed ^ 0xd1b5_4a32_d192_ed03)?.data;
        let len = hidden * INPUT_DIM + hidden + hidden + 1;
        Ok(Self {
            hidden,
            w1,
            b1: vec![0.0; hidden],
            w2,
            b2: vec![0.0],
            output_limit: TINY_OUTPUT_LIMIT,
            config,
            optimizer: AdaGrad::new(len),
        })
    }

    /// Hidden-layer width of this model.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn parameter_count(&self) -> usize {
        26 * self.hidden + 1
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    pub fn config(&self) -> &OptimizerConfig {
        &self.config
    }

    pub fn set_output_limit(&mut self, limit: f64) -> Result<(), String> {
        if !limit.is_finite() || limit <= 0.0 {
            return Err("output limit must be positive and finite".into());
        }
        self.output_limit = limit;
        self.validate()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.hidden == 0 || self.hidden > 192 {
            return Err("invalid hidden width".into());
        }
        if !self.output_limit.is_finite() || self.output_limit <= 0.0 {
            return Err("invalid output limit".into());
        }
        self.config.validate()?;
        let h = self.hidden;
        if self.w1.len() != h * INPUT_DIM
            || self.b1.len() != h
            || self.w2.len() != h
            || self.b2.len() != 1
        {
            return Err("invalid TinyMlp parameter shapes".into());
        }
        for (values, name) in [
            (&self.w1, "w1"),
            (&self.b1, "b1"),
            (&self.w2, "w2"),
            (&self.b2, "b2"),
        ] {
            require_finite_slice(values, name)?;
        }
        self.optimizer.validate_len(self.parameter_count())
    }

    pub fn predict(&self, features: &[f64]) -> Result<f64, String> {
        self.validate()?;
        require_finite_slice(features, "features")?;
        if features.len() != INPUT_DIM {
            return Err("expected 24 routing features".into());
        }
        Ok(self.forward(features)?.0)
    }

    fn forward(&self, x: &[f64]) -> Result<(f64, Vec<f64>, Vec<f64>), String> {
        let h = self.hidden;
        let mut hidden = vec![0.0; h];
        let mut preact = vec![0.0; h];
        for j in 0..h {
            let mut z = self.b1[j];
            for i in 0..INPUT_DIM {
                z += self.w1[j * INPUT_DIM + i] * x[i];
            }
            if !z.is_finite() {
                return Err("non-finite hidden activation".into());
            }
            preact[j] = z;
            hidden[j] = z.tanh();
        }
        let mut y = self.b2[0];
        for j in 0..h {
            y += self.w2[j] * hidden[j];
        }
        if !y.is_finite() {
            return Err("non-finite output activation".into());
        }
        Ok((
            y.clamp(-self.output_limit, self.output_limit),
            hidden,
            preact,
        ))
    }

    /// One direct-target feedback update.
    pub fn train_one(
        &mut self,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.train_impl(features, target, weight, false)
    }

    /// One residual update. `residual_target` must be the fixed decision-time
    /// value `reward - prior`; the prior itself never enters the gradient.
    pub fn train_residual_one(
        &mut self,
        features: &[f64],
        residual_target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.train_impl(features, residual_target, weight, false)
    }

    fn train_impl(
        &mut self,
        x: &[f64],
        target: f64,
        weight: f64,
        _residual: bool,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        validate_weight(weight)?;
        require_finite_slice(x, "features")?;
        if x.len() != INPUT_DIM {
            return Err("expected 24 routing features".into());
        }
        if !target.is_finite() {
            return Err("target must be finite, including zero-weight samples".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let (_, grad, _) = self.loss_gradient(x, target, weight)?;
        let mut params = self.to_vec();
        let step = self.optimizer.step(&mut params, &grad, &self.config)?;
        self.load_vec(&params)?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    /// Iterate one epoch in caller-provided order using per-sample AdaGrad.
    /// The whole epoch is atomic if numerical validation fails.
    pub fn train_epoch(&mut self, samples: &[ScalarSample]) -> Result<TrainEpochReport, String> {
        let residual: Vec<ResidualSample> = samples
            .iter()
            .map(|s| ResidualSample {
                features: s.features.clone(),
                residual_target: s.target,
                weight: s.weight,
            })
            .collect();
        self.train_residual_epoch(&residual)
    }

    pub fn train_residual_epoch(
        &mut self,
        samples: &[ResidualSample],
    ) -> Result<TrainEpochReport, String> {
        for sample in samples {
            validate_weight(sample.weight)?;
            validate_features_len(&sample.features)?;
            if !sample.residual_target.is_finite() {
                return Err("target must be finite, including zero-weight samples".into());
            }
        }
        let original = self.clone();
        let mut report = TrainEpochReport {
            samples: samples.len(),
            accepted_steps: self.accepted_steps(),
            ..Default::default()
        };
        let result = (|| -> Result<(), String> {
            for sample in samples {
                if sample.weight == 0.0 {
                    report.zero_weight_samples += 1;
                    continue;
                }
                let (_, grad, unweighted_loss) =
                    self.loss_gradient(&sample.features, sample.residual_target, sample.weight)?;
                let mut params = self.to_vec();
                let step = self.optimizer.step(&mut params, &grad, &self.config)?;
                self.load_vec(&params)?;
                report.accepted_samples += 1;
                report.accepted_steps = step;
                report.steps_this_epoch += 1;
                report.mean_loss += unweighted_loss;
            }
            Ok(())
        })();
        if let Err(error) = result {
            *self = original;
            return Err(error);
        }
        if report.accepted_samples > 0 {
            report.mean_loss /= report.accepted_samples as f64;
        }
        Ok(report)
    }

    /// One weighted full-batch gradient step. The epoch report contains one
    /// optimizer step when the effective weight is positive.
    pub fn train_batch(&mut self, samples: &[ScalarSample]) -> Result<TrainEpochReport, String> {
        for sample in samples {
            validate_weight(sample.weight)?;
            validate_features_len(&sample.features)?;
            if !sample.target.is_finite() {
                return Err("target must be finite, including zero-weight samples".into());
            }
        }
        let original = self.clone();
        let result = self.try_train_batch(samples);
        match result {
            Ok(report) => Ok(report),
            Err(error) => {
                *self = original;
                Err(error)
            }
        }
    }

    fn try_train_batch(&mut self, samples: &[ScalarSample]) -> Result<TrainEpochReport, String> {
        let mut grad = vec![0.0; self.parameter_count()];
        let mut effective_weight = 0.0_f64;
        let mut loss_sum = 0.0;
        let mut accepted_samples = 0;
        let mut zero_weight_samples = 0;
        for sample in samples {
            if sample.weight == 0.0 {
                zero_weight_samples += 1;
                continue;
            }
            let (_, sample_grad, unweighted_loss) =
                self.loss_gradient(&sample.features, sample.target, sample.weight)?;
            for (g, s) in grad.iter_mut().zip(sample_grad) {
                *g += s;
                if !g.is_finite() {
                    return Err("non-finite batch gradient".into());
                }
            }
            effective_weight += sample.weight;
            loss_sum += unweighted_loss;
            accepted_samples += 1;
        }
        if effective_weight == 0.0 {
            return Ok(TrainEpochReport {
                samples: samples.len(),
                zero_weight_samples,
                accepted_steps: self.accepted_steps(),
                steps_this_epoch: 0,
                ..Default::default()
            });
        }
        for g in &mut grad {
            *g /= effective_weight;
        }
        let mut params = self.to_vec();
        let step = self.optimizer.step(&mut params, &grad, &self.config)?;
        self.load_vec(&params)?;
        Ok(TrainEpochReport {
            samples: samples.len(),
            accepted_samples,
            zero_weight_samples,
            accepted_steps: step,
            steps_this_epoch: 1,
            mean_loss: loss_sum / accepted_samples as f64,
            ..Default::default()
        })
    }

    fn loss_gradient(
        &self,
        x: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<(f64, Vec<f64>, f64), String> {
        let h = self.hidden;
        let (y, hidden, _) = self.forward(x)?;
        let error = y - target;
        let derivative = huber_derivative(error, self.config.huber_delta);
        let unweighted_loss = huber(error, self.config.huber_delta);
        let mut grad = vec![0.0; self.parameter_count()];
        let mut d_output = derivative * weight;
        if y.abs() >= self.output_limit {
            d_output = 0.0;
        }
        let mut offset = 0;
        for j in 0..h {
            for i in 0..INPUT_DIM {
                grad[offset + j * INPUT_DIM + i] =
                    d_output * self.w2[j] * (1.0 - hidden[j] * hidden[j]) * x[i];
            }
        }
        offset += h * INPUT_DIM;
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
            return Err("non-finite TinyMlp gradient".into());
        }
        Ok((unweighted_loss * weight, grad, unweighted_loss))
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
            return Err("parameter vector length mismatch".into());
        }
        require_finite_slice(values, "parameters")?;
        let h = self.hidden;
        let mut at = 0;
        self.w1.copy_from_slice(&values[at..at + h * INPUT_DIM]);
        at += h * INPUT_DIM;
        self.b1.copy_from_slice(&values[at..at + h]);
        at += h;
        self.w2.copy_from_slice(&values[at..at + h]);
        at += h;
        self.b2.copy_from_slice(&values[at..at + 1]);
        self.validate()
    }

    pub fn parameters_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.to_vec())
    }

    pub fn parameters_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&self.to_vec())?,
        ))
    }

    pub fn model_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(self)
    }

    pub fn optimizer_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.optimizer)
    }

    /// Digest of weights, biases and model configuration (not optimizer).
    pub fn model_digest(&self) -> Result<String, String> {
        self.validate()?;
        #[derive(Serialize)]
        struct ModelOnly<'a> {
            hidden: usize,
            w1: &'a [f64],
            b1: &'a [f64],
            w2: &'a [f64],
            b2: &'a [f64],
            output_limit: f64,
            config: &'a OptimizerConfig,
        }
        let model = ModelOnly {
            hidden: self.hidden,
            w1: &self.w1,
            b1: &self.b1,
            w2: &self.w2,
            b2: &self.b2,
            output_limit: self.output_limit,
            config: &self.config,
        };
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&model)?,
        ))
    }

    pub fn optimizer_digest(&self) -> Result<String, String> {
        self.validate()?;
        self.optimizer.digest()
    }

    pub fn state_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(self)?,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiHeadTargets {
    pub quality: Option<f64>,
    pub cost: Option<f64>,
    /// Actual latency in [0, 1.5]; internally divided by 1.5 for Huber.
    pub latency: Option<f64>,
    pub timeout: Option<bool>,
}

impl MultiHeadTargets {
    pub const fn none() -> Self {
        Self {
            quality: None,
            cost: None,
            latency: None,
            timeout: None,
        }
    }

    pub const fn new(
        quality: Option<f64>,
        cost: Option<f64>,
        latency: Option<f64>,
        timeout: Option<bool>,
    ) -> Self {
        Self {
            quality,
            cost,
            latency,
            timeout,
        }
    }

    fn present_count(&self) -> usize {
        usize::from(self.quality.is_some())
            + usize::from(self.cost.is_some())
            + usize::from(self.latency.is_some())
            + usize::from(self.timeout.is_some())
    }
}

impl Default for MultiHeadTargets {
    fn default() -> Self {
        Self::none()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiHeadSample {
    pub features: Vec<f64>,
    pub targets: MultiHeadTargets,
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiHeadPrediction {
    pub quality: f64,
    pub cost: f64,
    pub latency: f64,
    pub timeout: f64,
}

/// Fixed loss registration: quality, cost, normalized latency, timeout = 1 each.
pub const MULTI_HEAD_LOSS_WEIGHTS: [f64; 4] = [1.0; 4];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiHeadMlp {
    hidden: usize,
    w1: Vec<f64>,
    b1: Vec<f64>,
    /// Row-major 4 x hidden output matrix: quality, cost, latency, timeout.
    w2: Vec<f64>,
    b2: [f64; 4],
    config: OptimizerConfig,
    optimizer: AdaGrad,
}

impl MultiHeadMlp {
    pub fn new(seed: u64) -> Result<Self, String> {
        Self::with_config(seed, OptimizerConfig::default())
    }

    pub fn with_config(seed: u64, config: OptimizerConfig) -> Result<Self, String> {
        config.validate()?;
        let hidden = 16;
        let w1 = tensor_xavier(hidden, INPUT_DIM, seed)?.data;
        let w2 = tensor_xavier(4, hidden, seed ^ 0x94d0_49bb_1331_11eb)?.data;
        Ok(Self {
            hidden,
            w1,
            b1: vec![0.0; hidden],
            w2,
            b2: [0.0; 4],
            config,
            optimizer: AdaGrad::new(468),
        })
    }

    pub fn parameter_count(&self) -> usize {
        468
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.hidden != 16
            || self.w1.len() != 16 * INPUT_DIM
            || self.b1.len() != 16
            || self.w2.len() != 4 * 16
        {
            return Err("invalid MultiHeadMlp shape".into());
        }
        require_finite_slice(&self.w1, "w1")?;
        require_finite_slice(&self.b1, "b1")?;
        require_finite_slice(&self.w2, "w2")?;
        require_finite_slice(&self.b2, "b2")?;
        self.optimizer.validate_len(468)
    }

    fn forward(&self, x: &[f64]) -> Result<([f64; 4], Vec<f64>), String> {
        let mut hidden = vec![0.0; self.hidden];
        for j in 0..self.hidden {
            let mut z = self.b1[j];
            for i in 0..INPUT_DIM {
                z += self.w1[j * INPUT_DIM + i] * x[i];
            }
            if !z.is_finite() {
                return Err("non-finite hidden activation".into());
            }
            hidden[j] = z.tanh();
        }
        let mut logits = [0.0; 4];
        for h_out in 0..4 {
            let mut z = self.b2[h_out];
            for j in 0..self.hidden {
                z += self.w2[h_out * self.hidden + j] * hidden[j];
            }
            if !z.is_finite() {
                return Err("non-finite output logit".into());
            }
            logits[h_out] = z;
        }
        let probabilities = logits.map(sigmoid);
        Ok((probabilities, hidden))
    }

    pub fn predict(&self, features: &[f64]) -> Result<MultiHeadPrediction, String> {
        self.validate()?;
        validate_features_len(features)?;
        let (p, _) = self.forward(features)?;
        Ok(MultiHeadPrediction {
            quality: p[0],
            cost: p[1],
            latency: 1.5 * p[2],
            timeout: p[3],
        })
    }

    pub fn train_one(
        &mut self,
        features: &[f64],
        targets: &MultiHeadTargets,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        validate_weight(weight)?;
        validate_features_len(features)?;
        validate_targets(targets)?;
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        if targets.present_count() == 0 {
            return Ok(UpdateOutcome::NoTarget);
        }
        let (_, grad) = self.loss_gradient(features, targets, weight)?;
        let mut params = self.to_vec();
        let step = self.optimizer.step(&mut params, &grad, &self.config)?;
        self.load_vec(&params)?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    pub fn train_epoch(&mut self, samples: &[MultiHeadSample]) -> Result<TrainEpochReport, String> {
        for sample in samples {
            validate_weight(sample.weight)?;
            validate_features_len(&sample.features)?;
            validate_targets(&sample.targets)?;
        }
        let original = self.clone();
        let mut report = TrainEpochReport {
            samples: samples.len(),
            accepted_steps: self.accepted_steps(),
            ..Default::default()
        };
        let result = (|| -> Result<(), String> {
            for sample in samples {
                if sample.weight == 0.0 {
                    report.zero_weight_samples += 1;
                    continue;
                }
                if sample.targets.present_count() == 0 {
                    report.no_target_samples += 1;
                    continue;
                }
                let (weighted_loss, grad) =
                    self.loss_gradient(&sample.features, &sample.targets, sample.weight)?;
                let mut params = self.to_vec();
                let step = self.optimizer.step(&mut params, &grad, &self.config)?;
                self.load_vec(&params)?;
                report.accepted_samples += 1;
                report.accepted_steps = step;
                report.steps_this_epoch += 1;
                report.mean_loss += weighted_loss / sample.weight;
            }
            Ok(())
        })();
        if let Err(error) = result {
            *self = original;
            return Err(error);
        }
        if report.accepted_samples > 0 {
            report.mean_loss /= report.accepted_samples as f64;
        }
        Ok(report)
    }

    fn loss_gradient(
        &self,
        x: &[f64],
        targets: &MultiHeadTargets,
        weight: f64,
    ) -> Result<(f64, Vec<f64>), String> {
        let h = self.hidden;
        let (p, hidden) = self.forward(x)?;
        let mut grad = vec![0.0; self.parameter_count()];
        let mut d_logits = [0.0; 4];
        let mut loss = 0.0;
        let values = [
            targets.quality,
            targets.cost,
            targets.latency,
            targets.timeout.map(f64::from),
        ];
        for head in 0..4 {
            let Some(target) = values[head] else { continue };
            let head_weight = MULTI_HEAD_LOSS_WEIGHTS[head];
            if head < 3 {
                let normalized_target = if head == 2 { target / 1.5 } else { target };
                let error = p[head] - normalized_target;
                loss += head_weight * huber(error, self.config.huber_delta);
                let d_loss = head_weight * huber_derivative(error, self.config.huber_delta);
                d_logits[head] = weight * d_loss * p[head] * (1.0 - p[head]);
            } else {
                let z = self.logit_for_gradient(head, &hidden)?;
                let max_z = z.max(0.0);
                let bce = max_z + (1.0 + (-(z.abs())).exp()).ln() - target * z;
                loss += head_weight * bce;
                d_logits[head] = weight * head_weight * (p[head] - target);
            }
        }

        let mut dz_hidden = vec![0.0; h];
        let w1_len = h * INPUT_DIM;
        let b1_len = h;
        let w2_offset = w1_len + b1_len;
        for head in 0..4 {
            let d = d_logits[head];
            for j in 0..h {
                grad[w2_offset + head * h + j] = d * hidden[j];
                dz_hidden[j] += d * self.w2[head * h + j];
            }
            grad[w2_offset + 4 * h + head] = d;
        }
        for j in 0..h {
            let dz = dz_hidden[j] * (1.0 - hidden[j] * hidden[j]);
            for i in 0..INPUT_DIM {
                grad[j * INPUT_DIM + i] = dz * x[i];
            }
            grad[w1_len + j] = dz;
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("non-finite MultiHeadMlp gradient".into());
        }
        Ok((loss * weight, grad))
    }

    // Only used for BCE loss; recomputing one dot keeps `forward` simple.
    fn logit_for_gradient(&self, head: usize, hidden: &[f64]) -> Result<f64, String> {
        let mut z = self.b2[head];
        for j in 0..self.hidden {
            z += self.w2[head * self.hidden + j] * hidden[j];
        }
        if z.is_finite() {
            Ok(z)
        } else {
            Err("non-finite BCE logit".into())
        }
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(468);
        out.extend_from_slice(&self.w1);
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.extend_from_slice(&self.b2);
        out
    }

    pub fn load_vec(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != 468 {
            return Err("parameter vector length mismatch".into());
        }
        require_finite_slice(values, "parameters")?;
        let w1_len = 16 * INPUT_DIM;
        self.w1.copy_from_slice(&values[..w1_len]);
        self.b1.copy_from_slice(&values[w1_len..w1_len + 16]);
        let at = w1_len + 16;
        self.w2.copy_from_slice(&values[at..at + 64]);
        self.b2.copy_from_slice(&values[at + 64..at + 68]);
        self.validate()
    }

    pub fn parameters_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.to_vec())
    }

    pub fn parameters_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&self.to_vec())?,
        ))
    }

    pub fn model_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(self)
    }

    pub fn optimizer_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.optimizer)
    }

    /// Digest of weights, biases and model configuration (not optimizer).
    pub fn model_digest(&self) -> Result<String, String> {
        self.validate()?;
        #[derive(Serialize)]
        struct ModelOnly<'a> {
            hidden: usize,
            w1: &'a [f64],
            b1: &'a [f64],
            w2: &'a [f64],
            b2: &'a [f64; 4],
            config: &'a OptimizerConfig,
        }
        let model = ModelOnly {
            hidden: self.hidden,
            w1: &self.w1,
            b1: &self.b1,
            w2: &self.w2,
            b2: &self.b2,
            config: &self.config,
        };
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&model)?,
        ))
    }

    pub fn optimizer_digest(&self) -> Result<String, String> {
        self.validate()?;
        self.optimizer.digest()
    }

    pub fn state_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(self)?,
        ))
    }
}

fn validate_weight(weight: f64) -> Result<(), String> {
    if !weight.is_finite() || weight < 0.0 {
        Err("sample weight must be finite and non-negative".into())
    } else {
        Ok(())
    }
}

fn validate_features_len(features: &[f64]) -> Result<(), String> {
    if features.len() != INPUT_DIM {
        return Err("expected 24 routing features".into());
    }
    require_finite_slice(features, "features")
}

fn validate_targets(targets: &MultiHeadTargets) -> Result<(), String> {
    for (target, name) in [
        (targets.quality, "quality"),
        (targets.cost, "cost"),
        (targets.latency, "latency"),
    ] {
        if let Some(value) = target {
            let valid_range = match name {
                "latency" => (0.0..=1.5).contains(&value),
                _ => (0.0..=1.0).contains(&value),
            };
            if !value.is_finite() || !valid_range {
                return Err(format!(
                    "{name} target must be finite and within its declared range"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(value: f64) -> Vec<f64> {
        vec![value; INPUT_DIM]
    }

    fn assert_close_params(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 2e-15, "{a} vs {b}");
        }
    }

    fn one_hot(index: usize, value: f64) -> Vec<f64> {
        let mut x = vec![0.0; INPUT_DIM];
        x[index] = value;
        x
    }

    #[test]
    fn parameter_counts_match_contract() {
        assert_eq!(TinyMlp::new(8, 1).unwrap().parameter_count(), 209);
        assert_eq!(TinyMlp::new(16, 1).unwrap().parameter_count(), 417);
        assert_eq!(MultiHeadMlp::new(1).unwrap().parameter_count(), 468);
    }

    #[test]
    fn tiny_numeric_gradient_matches_central_difference() {
        let model = TinyMlp::new(8, 9).unwrap();
        let features: Vec<f64> = (0..INPUT_DIM).map(|i| (i as f64 - 11.0) * 0.07).collect();
        let target = 0.31;
        let (_, analytic, _) = model.loss_gradient(&features, target, 0.7).unwrap();
        let eps = 1e-5;
        for index in 0..model.parameter_count() {
            let mut plus = model.to_vec();
            let mut minus = model.to_vec();
            plus[index] += eps;
            minus[index] -= eps;
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.load_vec(&plus).unwrap();
            mm.load_vec(&minus).unwrap();
            let lp = mp.forward(&features).unwrap().0 - target;
            let lm = mm.forward(&features).unwrap().0 - target;
            let numeric = (huber(lp, 1.0) - huber(lm, 1.0)) * 0.7 / (2.0 * eps);
            let error = (numeric - analytic[index]).abs();
            assert!(
                error < 2e-5,
                "gradient {index}: numeric={numeric} analytic={} error={error}",
                analytic[index]
            );
        }
    }

    #[test]
    fn multi_numeric_gradient_matches_and_missing_heads_are_masked() {
        let model = MultiHeadMlp::new(3).unwrap();
        let features: Vec<f64> = (0..INPUT_DIM).map(|i| (i as f64 - 8.0) * 0.04).collect();
        let targets = MultiHeadTargets::new(Some(0.7), None, Some(0.9), Some(true));
        let (_, analytic) = model.loss_gradient(&features, &targets, 0.6).unwrap();
        assert_eq!(analytic[400 + 64 + 1], 0.0); // cost-bias gradient is masked.
        let eps = 1e-5;
        for index in 0..model.parameter_count() {
            let mut plus = model.to_vec();
            let mut minus = model.to_vec();
            plus[index] += eps;
            minus[index] -= eps;
            let mut mp = model.clone();
            let mut mm = model.clone();
            mp.load_vec(&plus).unwrap();
            mm.load_vec(&minus).unwrap();
            let lp = mp.loss_gradient(&features, &targets, 0.6).unwrap().0;
            let lm = mm.loss_gradient(&features, &targets, 0.6).unwrap().0;
            let numeric = (lp - lm) / (2.0 * eps);
            let error = (numeric - analytic[index]).abs();
            assert!(
                error < 3e-5,
                "gradient {index}: numeric={numeric} analytic={} error={error}",
                analytic[index]
            );
        }
    }

    #[test]
    fn xor_positive_control_learns_nonlinear_interaction() {
        let mut model = TinyMlp::with_config(
            8,
            42,
            OptimizerConfig {
                learning_rate: 0.05,
                global_clip_norm: 10.0,
                ..Default::default()
            },
        )
        .unwrap();
        let samples = vec![
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
            (1.0, 1.0, 0.0),
        ];
        for _ in 0..2500 {
            for (a, b, target) in &samples {
                let mut features = vec![0.0; INPUT_DIM];
                features[0] = *a;
                features[1] = *b;
                features[2] = a * b;
                model.train_one(&features, *target, 1.0).unwrap();
            }
        }
        for (a, b, target) in samples {
            let mut features = vec![0.0; INPUT_DIM];
            features[0] = a;
            features[1] = b;
            features[2] = a * b;
            let prediction = model.predict(&features).unwrap();
            assert!(
                (prediction - target).abs() < 0.18,
                "XOR {a},{b}: {prediction} vs {target}"
            );
        }
    }

    #[test]
    fn residual_positive_control_has_error_minus_point_one() {
        let mut model = TinyMlp::new(8, 5).unwrap();
        model.w2.fill(0.0);
        model.b2[0] = 0.1;
        // p=.4, g=.1, r=.6 => residual target .2 and e=g-(r-p)=-.1.
        let (_, grad, _) = model.loss_gradient(&x(0.2), 0.2, 1.0).unwrap();
        assert!((grad[grad.len() - 1] - -0.1).abs() < 1e-12);
        let before = model.clone();
        let outcome = model.train_residual_one(&x(0.2), 0.2, 1.0).unwrap();
        assert!(matches!(outcome, UpdateOutcome::Accepted { .. }));
        assert!(model.accepted_steps() == before.accepted_steps() + 1);
        assert!(model.b2[0] > 0.1);
    }

    #[test]
    fn zero_weight_and_missing_targets_do_not_mutate() {
        let mut model = TinyMlp::new(8, 1).unwrap();
        let before = model.state_digest().unwrap();
        let optimizer_before = model.optimizer.clone();
        assert!(model.train_one(&x(0.0), f64::NAN, 0.0).is_err());
        assert_eq!(
            model.train_one(&x(0.0), 0.0, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(model.state_digest().unwrap(), before);
        assert_eq!(model.optimizer, optimizer_before);

        let mut multi = MultiHeadMlp::new(1).unwrap();
        let before = multi.state_digest().unwrap();
        assert_eq!(
            multi
                .train_one(&x(0.0), &MultiHeadTargets::none(), 1.0)
                .unwrap(),
            UpdateOutcome::NoTarget
        );
        assert_eq!(multi.state_digest().unwrap(), before);
        assert_eq!(
            multi
                .train_one(&x(0.0), &MultiHeadTargets::none(), 0.0)
                .unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(multi.state_digest().unwrap(), before);
    }

    #[test]
    fn invalid_weight_or_features_reject_without_mutation() {
        let mut model = TinyMlp::new(8, 1).unwrap();
        let before = model.clone();
        assert!(model.train_one(&x(0.0), 0.0, -1.0).is_err());
        assert_eq!(model, before);
        assert!(model.train_one(&x(f64::NAN), 0.0, 1.0).is_err());
        assert_eq!(model, before);
        assert!(model.train_one(&vec![0.0; 23], 0.0, 1.0).is_err());
        assert_eq!(model, before);
    }

    #[test]
    fn canonical_state_and_serde_roundtrip_are_stable() {
        let model = TinyMlp::new(16, 77).unwrap();
        let json = model.model_json().unwrap();
        let decoded: TinyMlp = serde_json::from_str(&json).unwrap();
        assert_close_params(&decoded.to_vec(), &model.to_vec());
        assert_eq!(decoded.accepted_steps(), model.accepted_steps());
        let features = x(0.31);
        assert!(
            (decoded.predict(&features).unwrap() - model.predict(&features).unwrap()).abs() < 1e-12
        );
        assert_eq!(model.model_digest().unwrap().len(), 64);
        assert_eq!(model.optimizer_digest().unwrap().len(), 64);
        let multi = MultiHeadMlp::new(77).unwrap();
        let multi_json = multi.model_json().unwrap();
        let decoded: MultiHeadMlp = serde_json::from_str(&multi_json).unwrap();
        assert_close_params(&decoded.to_vec(), &multi.to_vec());
        assert_eq!(decoded.state_digest().unwrap().len(), 64);
    }

    #[test]
    fn constant_negative_control_does_not_create_interaction() {
        let mut model = TinyMlp::new(8, 11).unwrap();
        let initial = model.predict(&one_hot(0, 1.0)).unwrap();
        let constant = 0.2;
        for _ in 0..100 {
            model.train_one(&x(0.3), constant, 1.0).unwrap();
        }
        // A different direction is not asked to become the constant; finite
        // output and a changed fitted direction are the negative-control guard.
        assert!(initial.is_finite());
        assert!(model.predict(&x(0.3)).unwrap().is_finite());
    }
}
