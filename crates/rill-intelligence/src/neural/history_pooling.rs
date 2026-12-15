use serde::{Deserialize, Serialize};

use super::common::{
    AdaGrad, OptimizerConfig, TrainEpochReport, UpdateOutcome, huber, huber_derivative,
    require_finite_slice,
};
use super::history::TOKEN_DIM;
use super::semantics::ResearchSemantics;
use super::tensor_xavier;

pub const PROJECTION_DIM: usize = 16;
pub const HEAD_HIDDEN_DIM: usize = 16;
pub const HEAD_INPUT_DIM: usize = 32;
pub const MAX_SEQ_LEN: usize = 16;
pub const PROJECTION_PARAMETER_COUNT: usize = 592;
pub const HEAD_PARAMETER_COUNT: usize = 545;
pub const PARAMETER_COUNT: usize = 1137;
pub const PW: usize = 0;
const PB: usize = 576;
const H1W: usize = 592;
const H1B: usize = 1104;
const H2W: usize = 1120;
const H2B: usize = 1136;
const OUTPUT_LIMIT: f64 = 4.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryPoolingConfig {
    pub optimizer: OptimizerConfig,
    pub output_limit: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantics: Option<ResearchSemantics>,
}

impl Default for HistoryPoolingConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerConfig {
                learning_rate: 0.01,
                ..Default::default()
            },
            output_limit: OUTPUT_LIMIT,
            semantics: None,
        }
    }
}

impl HistoryPoolingConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.optimizer.validate()?;
        if !self.output_limit.is_finite() || self.output_limit <= 0.0 {
            return Err("pooling output_limit must be positive and finite".into());
        }
        if let Some(semantics) = &self.semantics {
            semantics.validate()?;
            if semantics.architecture != "pooling" || semantics.representation != "noAttentionPool"
            {
                return Err("pooling semantics mismatch".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolingSample {
    /// Actual valid tokens including current query last; no padding.
    pub tokens: Vec<Vec<f64>>,
    pub target: f64,
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoolingEncoding {
    /// Mean of projected observed history; all zero when mask is false.
    pub history: [f64; PROJECTION_DIM],
    /// Projected current query.
    pub query: [f64; PROJECTION_DIM],
    /// Explicit observation mask; padding is never treated as history.
    pub history_mask: bool,
}

impl PoolingEncoding {
    pub fn head_input(&self) -> [f64; HEAD_INPUT_DIM] {
        let mut input = [0.0; HEAD_INPUT_DIM];
        input[..PROJECTION_DIM].copy_from_slice(&self.history);
        input[PROJECTION_DIM..].copy_from_slice(&self.query);
        input
    }
}

/// Independent no-attention history model. It has no Q/K/V parameters and
/// never invokes `TemporalTinyTransformer` or its encoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryPooling {
    config: HistoryPoolingConfig,
    params: Vec<f64>,
    optimizer: AdaGrad,
}

impl HistoryPooling {
    pub fn new(seed: u64) -> Result<Self, String> {
        Self::with_config(seed, HistoryPoolingConfig::default())
    }

    pub fn with_config(seed: u64, config: HistoryPoolingConfig) -> Result<Self, String> {
        config.validate()?;
        let mut params = vec![0.0; PARAMETER_COUNT];
        init_xavier(&mut params, PW, PROJECTION_DIM, TOKEN_DIM, seed)?;
        init_xavier(
            &mut params,
            H1W,
            HEAD_HIDDEN_DIM,
            HEAD_INPUT_DIM,
            seed ^ 0x504f_4f4c,
        )?;
        init_xavier(&mut params, H2W, 1, HEAD_HIDDEN_DIM, seed ^ 0x4845_4144)?;
        Ok(Self {
            config,
            params,
            optimizer: AdaGrad::new(PARAMETER_COUNT),
        })
    }

    pub fn parameter_count(&self) -> usize {
        PARAMETER_COUNT
    }

    pub fn projection_parameter_count(&self) -> usize {
        PROJECTION_PARAMETER_COUNT
    }

    pub fn head_parameter_count(&self) -> usize {
        HEAD_PARAMETER_COUNT
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn config(&self) -> &HistoryPoolingConfig {
        &self.config
    }

    pub fn parameters(&self) -> &[f64] {
        &self.params
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.params.len() != PARAMETER_COUNT {
            return Err("history pooling parameter count must be 1137".into());
        }
        require_finite_slice(&self.params, "history pooling parameters")?;
        self.optimizer.validate_len(PARAMETER_COUNT)
    }

    pub fn load_parameters(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != PARAMETER_COUNT {
            return Err("history pooling parameter vector length mismatch".into());
        }
        require_finite_slice(values, "parameters")?;
        let old = self.params.clone();
        self.params.copy_from_slice(values);
        if let Err(error) = self.validate() {
            self.params = old;
            return Err(error);
        }
        Ok(())
    }

    pub fn predict<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<f64, String> {
        Ok(self.forward_cache(tokens)?.output)
    }

    /// Predict from an encoding produced by `encode`, guaranteeing that the
    /// scored representation and exposed history representation are identical.
    pub fn predict_encoding(&self, encoding: &PoolingEncoding) -> Result<f64, String> {
        self.validate()?;
        let input = encoding.head_input();
        let p = &self.params;
        let mut hidden = [0.0; HEAD_HIDDEN_DIM];
        for o in 0..HEAD_HIDDEN_DIM {
            let mut value = p[H1B + o];
            for i in 0..HEAD_INPUT_DIM {
                value += p[H1W + o * HEAD_INPUT_DIM + i] * input[i];
            }
            hidden[o] = value.tanh();
        }
        let mut logit = p[H2B];
        for c in 0..HEAD_HIDDEN_DIM {
            logit += p[H2W + c] * hidden[c];
        }
        if !logit.is_finite() {
            return Err("non-finite pooling head logit".into());
        }
        Ok(logit.clamp(-self.config.output_limit, self.config.output_limit))
    }

    pub fn encode<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<PoolingEncoding, String> {
        let cache = self.forward_cache(tokens)?;
        Ok(cache.encoding)
    }

    pub fn train_one<T: AsRef<[f64]>>(
        &mut self,
        tokens: &[T],
        target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        validate_weight(weight)?;
        validate_sequence(tokens)?;
        if !target.is_finite() {
            return Err("target must be finite, including zero-weight samples".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let cache = self.forward_cache(tokens)?;
        let grad = self.backward(&cache, target, weight)?;
        let mut params = self.params.clone();
        let step = self
            .optimizer
            .step(&mut params, &grad, &self.config.optimizer)?;
        self.params = params;
        self.validate()?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    pub fn train_epoch(&mut self, samples: &[PoolingSample]) -> Result<TrainEpochReport, String> {
        for sample in samples {
            validate_weight(sample.weight)?;
            validate_raw_sequence(&sample.tokens)?;
            if !sample.target.is_finite() {
                return Err("target must be finite, including zero-weight samples".into());
            }
        }
        let original = self.clone();
        let mut report = TrainEpochReport {
            samples: samples.len(),
            accepted_steps: self.accepted_steps(),
            ..Default::default()
        };
        let result = (|| {
            for sample in samples {
                if sample.weight == 0.0 {
                    report.zero_weight_samples += 1;
                    continue;
                }
                let cache = self.forward_cache(&sample.tokens)?;
                let grad = self.backward(&cache, sample.target, sample.weight)?;
                let loss = huber(
                    cache.output - sample.target,
                    self.config.optimizer.huber_delta,
                );
                let mut params = self.params.clone();
                let step = self
                    .optimizer
                    .step(&mut params, &grad, &self.config.optimizer)?;
                self.params = params;
                report.accepted_samples += 1;
                report.accepted_steps = step;
                report.steps_this_epoch += 1;
                report.mean_loss += loss;
            }
            Ok::<(), String>(())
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

    fn forward_cache<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<ForwardCache, String> {
        self.validate()?;
        validate_sequence(tokens)?;
        let n = tokens.len();
        let p = &self.params;
        let mut token_inputs = Vec::with_capacity(n * TOKEN_DIM);
        for token in tokens {
            token_inputs.extend_from_slice(token.as_ref());
        }
        let mut projected = vec![0.0; n * PROJECTION_DIM];
        for r in 0..n {
            for o in 0..PROJECTION_DIM {
                let mut value = p[PB + o];
                for i in 0..TOKEN_DIM {
                    value += p[PW + o * TOKEN_DIM + i] * token_inputs[r * TOKEN_DIM + i];
                }
                projected[r * PROJECTION_DIM + o] = value.tanh();
            }
        }
        require_finite_slice(&projected, "pooling token projection")?;
        let history_count = n - 1;
        let history_mask = history_count > 0;
        let mut history = [0.0; PROJECTION_DIM];
        if history_mask {
            for r in 0..history_count {
                for c in 0..PROJECTION_DIM {
                    history[c] += projected[r * PROJECTION_DIM + c] / history_count as f64;
                }
            }
        }
        let mut query = [0.0; PROJECTION_DIM];
        query.copy_from_slice(&projected[history_count * PROJECTION_DIM..]);
        let encoding = PoolingEncoding {
            history,
            query,
            history_mask,
        };
        let input = encoding.head_input();
        let mut hidden = [0.0; HEAD_HIDDEN_DIM];
        for o in 0..HEAD_HIDDEN_DIM {
            let mut value = p[H1B + o];
            for i in 0..HEAD_INPUT_DIM {
                value += p[H1W + o * HEAD_INPUT_DIM + i] * input[i];
            }
            hidden[o] = value.tanh();
        }
        let mut logit = p[H2B];
        for c in 0..HEAD_HIDDEN_DIM {
            logit += p[H2W + c] * hidden[c];
        }
        if !logit.is_finite() {
            return Err("non-finite pooling head logit".into());
        }
        let output = logit.clamp(-self.config.output_limit, self.config.output_limit);
        Ok(ForwardCache {
            n,
            token_inputs,
            projected,
            encoding,
            input,
            hidden,
            output,
            pre_clamp_output: logit,
        })
    }

    fn backward(&self, cache: &ForwardCache, target: f64, weight: f64) -> Result<Vec<f64>, String> {
        let p = &self.params;
        let mut grad = vec![0.0; PARAMETER_COUNT];
        let error = cache.output - target;
        let mut d_output = huber_derivative(error, self.config.optimizer.huber_delta) * weight;
        if cache.pre_clamp_output.abs() >= self.config.output_limit {
            d_output = 0.0;
        }
        for c in 0..HEAD_HIDDEN_DIM {
            grad[H2W + c] = d_output * cache.hidden[c];
        }
        grad[H2B] = d_output;

        let mut d_hidden = [0.0; HEAD_HIDDEN_DIM];
        for o in 0..HEAD_HIDDEN_DIM {
            d_hidden[o] = d_output * p[H2W + o] * (1.0 - cache.hidden[o] * cache.hidden[o]);
            grad[H1B + o] += d_hidden[o];
            for i in 0..HEAD_INPUT_DIM {
                grad[H1W + o * HEAD_INPUT_DIM + i] += d_hidden[o] * cache.input[i];
            }
        }
        let mut d_input = [0.0; HEAD_INPUT_DIM];
        for i in 0..HEAD_INPUT_DIM {
            for o in 0..HEAD_HIDDEN_DIM {
                d_input[i] += d_hidden[o] * p[H1W + o * HEAD_INPUT_DIM + i];
            }
        }
        let history_count = cache.n - 1;
        let mut d_projected = vec![0.0; cache.n * PROJECTION_DIM];
        for c in 0..PROJECTION_DIM {
            d_projected[history_count * PROJECTION_DIM + c] += d_input[PROJECTION_DIM + c];
            if history_count > 0 {
                for r in 0..history_count {
                    d_projected[r * PROJECTION_DIM + c] += d_input[c] / history_count as f64;
                }
            }
        }

        // Recompute each query/history token's tanh derivative from its
        // projected value, then accumulate the shared 36->16 projection.
        let tokens = &cache.token_inputs;
        if tokens.len() != cache.n * TOKEN_DIM {
            return Err("pooling cache token input missing".into());
        }
        for r in 0..cache.n {
            for o in 0..PROJECTION_DIM {
                let projected = cache.projected[r * PROJECTION_DIM + o];
                let d_pre = d_projected[r * PROJECTION_DIM + o] * (1.0 - projected * projected);
                grad[PB + o] += d_pre;
                for i in 0..TOKEN_DIM {
                    grad[PW + o * TOKEN_DIM + i] += d_pre * tokens[r * TOKEN_DIM + i];
                }
            }
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("non-finite history pooling gradient".into());
        }
        Ok(grad)
    }

    pub fn parameters_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.params)
    }

    pub fn optimizer_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.optimizer)
    }

    pub fn parameters_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&self.params)?,
        ))
    }

    pub fn encoder_digest(&self) -> Result<String, String> {
        self.validate()?;
        let state = serde_json::json!({
            "architecture": "historyPooling",
            "architectureVersion": "history-pooling-v1",
            "representation": "noAttentionPool",
            "parameterCount": PROJECTION_PARAMETER_COUNT,
            "parameters": &self.params[..PROJECTION_PARAMETER_COUNT],
            "outputLimit": self.config.output_limit,
            "semantics": self.config.semantics,
        });
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&state)?,
        ))
    }

    pub fn head_parameters_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&self.params[PROJECTION_PARAMETER_COUNT..])?,
        ))
    }

    pub fn optimizer_digest(&self) -> Result<String, String> {
        self.validate()?;
        self.optimizer.digest()
    }

    pub fn model_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(self)
    }

    pub fn state_digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(self)?,
        ))
    }
}

struct ForwardCache {
    n: usize,
    token_inputs: Vec<f64>,
    projected: Vec<f64>,
    encoding: PoolingEncoding,
    input: [f64; HEAD_INPUT_DIM],
    hidden: [f64; HEAD_HIDDEN_DIM],
    output: f64,
    pre_clamp_output: f64,
}

fn init_xavier(
    params: &mut [f64],
    offset: usize,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<(), String> {
    let tensor = tensor_xavier(rows, cols, seed)?;
    let end = offset + rows * cols;
    if end > params.len() {
        return Err("pooling parameter layout overflow".into());
    }
    params[offset..end].copy_from_slice(&tensor.data);
    Ok(())
}

fn validate_weight(weight: f64) -> Result<(), String> {
    if !weight.is_finite() || weight < 0.0 {
        Err("sample weight must be finite and non-negative".into())
    } else {
        Ok(())
    }
}

fn validate_sequence<T: AsRef<[f64]>>(tokens: &[T]) -> Result<(), String> {
    validate_raw_sequence_generic(tokens)
}

fn validate_raw_sequence(tokens: &[Vec<f64>]) -> Result<(), String> {
    validate_raw_sequence_generic(tokens)
}

fn validate_raw_sequence_generic<T: AsRef<[f64]>>(tokens: &[T]) -> Result<(), String> {
    if tokens.is_empty() || tokens.len() > MAX_SEQ_LEN {
        return Err("pooling sequence must contain 1..=16 actual tokens".into());
    }
    for token in tokens {
        if token.as_ref().len() != TOKEN_DIM {
            return Err("pooling token must have 36 dimensions".into());
        }
        require_finite_slice(token.as_ref(), "token")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::temporal::TemporalTinyTransformer;

    fn token(seed: usize) -> Vec<f64> {
        (0..TOKEN_DIM)
            .map(|i| (((seed * 17 + i * 13) % 29) as f64 - 14.0) * 0.04)
            .collect()
    }

    fn sequence(n: usize) -> Vec<Vec<f64>> {
        (0..n).map(token).collect()
    }

    #[test]
    fn exact_layout_and_empty_history_mask() {
        let model = HistoryPooling::new(7).unwrap();
        assert_eq!(model.params.len(), 1137);
        assert_eq!(model.optimizer.accumulators.len(), 1137);
        let one = sequence(1);
        let encoding = model.encode(&one).unwrap();
        assert!(!encoding.history_mask);
        assert_eq!(encoding.history, [0.0; 16]);
        assert_ne!(encoding.query, [0.0; 16]);
        assert!(model.predict(&one).unwrap().is_finite());
        assert!(model.predict(&sequence(17)).is_err());
    }

    #[test]
    fn history_changes_prediction_but_temporal_qkv_does_not_exist_or_matter() {
        let model = HistoryPooling::new(11).unwrap();
        let empty = sequence(1);
        let with_history = sequence(3);
        let a = model.predict(&empty).unwrap();
        let b = model.predict(&with_history).unwrap();
        assert_ne!(a, b, "pooling must respond to observed history");

        let mut temporal = TemporalTinyTransformer::new(11).unwrap();
        let before = model.predict(&with_history).unwrap();
        // Q/K/V occupy [624,1440) in the independent temporal state.
        let mut changed = temporal.parameters().to_vec();
        for value in &mut changed[624..1440] {
            *value *= 3.0;
        }
        temporal.load_parameters(&changed).unwrap();
        let after = model.predict(&with_history).unwrap();
        assert_eq!(before, after);
        assert_eq!(model.parameter_count(), 1137);
        let state: serde_json::Value = serde_json::from_str(&model.model_json().unwrap()).unwrap();
        let mut keys = state
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(keys, ["config", "optimizer", "params"]);
    }

    #[test]
    fn independent_backprop_matches_numeric_gradient() {
        let mut model = HistoryPooling::new(19).unwrap();
        let tokens = sequence(3);
        let target = 0.27;
        let cache = model.forward_cache(&tokens).unwrap();
        let grad = model.backward(&cache, target, 0.65).unwrap();
        let eps = 1e-5;
        let mut worst = (0.0, 0usize);
        for index in 0..PARAMETER_COUNT {
            let mut changed = model.params.clone();
            changed[index] += eps;
            model.params = changed;
            let plus = model.forward_cache(&tokens).unwrap().output;
            model.params[index] -= 2.0 * eps;
            let minus = model.forward_cache(&tokens).unwrap().output;
            model.params[index] += eps;
            let numeric =
                0.65 * (huber(plus - target, 1.0) - huber(minus - target, 1.0)) / (2.0 * eps);
            let error = (numeric - grad[index]).abs();
            if error > worst.0 {
                worst = (error, index);
            }
            assert!(
                error < 3e-4,
                "gradient {index}: numeric={numeric} analytic={} error={error}",
                grad[index]
            );
        }
        eprintln!("pooling worst gradient error {worst:?}");
    }

    #[test]
    fn zero_weight_and_real_update_are_distinct() {
        let mut model = HistoryPooling::new(4).unwrap();
        let before = model.clone();
        assert_eq!(
            model.train_one(&sequence(2), 0.3, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(model, before);
        assert!(matches!(
            model.train_one(&sequence(2), 0.9, 1.0).unwrap(),
            UpdateOutcome::Accepted { step: 1, .. }
        ));
        assert_ne!(model.params, before.params);
        assert_eq!(model.accepted_steps(), 1);
        let json = model.model_json().unwrap();
        let restored: HistoryPooling = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, model);
    }
}
