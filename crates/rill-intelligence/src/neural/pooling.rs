//! True no-attention history pooling control (v8.4 I1-B).
//!
//! This model deliberately shares no parameter, state or code path with
//! [`super::temporal::TemporalTinyTransformer`]: there is no query/key/value
//! projection, no attention score and no transformer block. Every token is
//! projected independently, the observed history is averaged, and the current
//! query projection is concatenated with that average before two small dense
//! layers produce the scalar prediction.
//!
//! Layout (row-major, 1137 parameters):
//! * `W1` 16x36 + `b1` 16 = 592 (per-token projection, `tanh`)
//! * `W2` 16x32 + `b2` 16 = 528 (history mean + query -> hidden, `tanh`)
//! * `W3` 16x1  + `b3` 1  = 17  (scalar readout)
//!
//! The parameter count is intentionally not forced to equal the transformer's
//! 2833 parameters; data, ordering, weights, targets and accepted steps are
//! matched by the study plan and the parameter/FLOP difference is disclosed.

use serde::{Deserialize, Serialize};

use super::common::{
    AdaGrad, OptimizerConfig, UpdateOutcome, huber, huber_derivative, require_finite_slice,
};
use super::history::{TOKEN_DIM, Token};

pub const PROJECTION_DIM: usize = 16;
pub const FUSION_INPUT_DIM: usize = 2 * PROJECTION_DIM;
pub const FUSION_HIDDEN_DIM: usize = 16;
pub const OUTPUT_LIMIT: f64 = 4.0;

const W1: usize = 0;
const B1: usize = W1 + PROJECTION_DIM * TOKEN_DIM;
const W2: usize = B1 + PROJECTION_DIM;
const B2: usize = W2 + FUSION_HIDDEN_DIM * FUSION_INPUT_DIM;
const W3: usize = B2 + FUSION_HIDDEN_DIM;
const B3: usize = W3 + FUSION_HIDDEN_DIM;

pub const PARAMETER_COUNT: usize = B3 + 1;

/// Canonical representation identifier recorded in model/training manifests.
pub const REPRESENTATION: &str = "noAttentionPool";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoolingConfig {
    pub optimizer: OptimizerConfig,
    pub output_limit: f64,
}

impl Default for PoolingConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerConfig {
                learning_rate: 0.01,
                ..Default::default()
            },
            output_limit: OUTPUT_LIMIT,
        }
    }
}

impl PoolingConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.optimizer.validate()?;
        if !self.output_limit.is_finite() || self.output_limit <= 0.0 {
            return Err("output_limit must be positive and finite".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryPooler {
    config: PoolingConfig,
    params: Vec<f64>,
    optimizer: AdaGrad,
}

/// One pooling forward pass; kept so callers/tests can inspect the pieces.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolingForward {
    /// Number of observed history tokens, excluding the current query.
    pub history_tokens: usize,
    pub history_mean: [f64; PROJECTION_DIM],
    pub query_projection: [f64; PROJECTION_DIM],
    pub hidden: [f64; FUSION_HIDDEN_DIM],
    pub output: f64,
}

impl HistoryPooler {
    pub fn new(seed: u64) -> Result<Self, String> {
        Self::with_config(seed, PoolingConfig::default())
    }

    pub fn with_config(seed: u64, config: PoolingConfig) -> Result<Self, String> {
        config.validate()?;
        let mut params = vec![0.0; PARAMETER_COUNT];
        init_projection(&mut params, W1, PROJECTION_DIM, TOKEN_DIM, seed)?;
        init_projection(
            &mut params,
            W2,
            FUSION_HIDDEN_DIM,
            FUSION_INPUT_DIM,
            seed ^ 1,
        )?;
        init_projection(&mut params, W3, 1, FUSION_HIDDEN_DIM, seed ^ 2)?;
        let model = Self {
            config,
            params,
            optimizer: AdaGrad::new(PARAMETER_COUNT),
        };
        model.validate()?;
        Ok(model)
    }

    pub fn representation(&self) -> &'static str {
        REPRESENTATION
    }

    pub fn parameter_count(&self) -> usize {
        PARAMETER_COUNT
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    pub fn config(&self) -> &PoolingConfig {
        &self.config
    }

    pub fn parameters(&self) -> &[f64] {
        &self.params
    }

    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.params.len() != PARAMETER_COUNT {
            return Err("pooling parameter count must be 1137".into());
        }
        require_finite_slice(&self.params, "pooling parameters")?;
        self.optimizer.validate_len(PARAMETER_COUNT)
    }

    pub fn load_parameters(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != PARAMETER_COUNT {
            return Err("pooling parameter vector length mismatch".into());
        }
        require_finite_slice(values, "pooling parameters")?;
        let previous = self.params.clone();
        self.params.copy_from_slice(values);
        if let Err(error) = self.validate() {
            self.params = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn predict_tokens(&self, tokens: &[Token]) -> Result<f64, String> {
        Ok(self.forward(tokens)?.output)
    }

    pub fn predict<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<f64, String> {
        let owned = to_tokens(tokens)?;
        self.predict_tokens(&owned)
    }

    /// Pooling forward pass. The final row is always the current query; every
    /// preceding row is an observed history token. Empty history uses a fixed
    /// zero mean (masked, never a padding observation).
    pub fn forward(&self, tokens: &[Token]) -> Result<PoolingForward, String> {
        self.validate()?;
        validate_sequence(tokens)?;
        let query_index = tokens.len() - 1;
        let mut history_mean = [0.0; PROJECTION_DIM];
        for token in &tokens[..query_index] {
            let projection = self.project(token.as_slice(), &self.params);
            for (slot, value) in history_mean.iter_mut().zip(projection) {
                *slot += value / query_index as f64;
            }
        }
        let query_projection = self.project(tokens[query_index].as_slice(), &self.params);
        let mut fusion = [0.0; FUSION_INPUT_DIM];
        fusion[..PROJECTION_DIM].copy_from_slice(&history_mean);
        fusion[PROJECTION_DIM..].copy_from_slice(&query_projection);
        let mut hidden = [0.0; FUSION_HIDDEN_DIM];
        for (row, slot) in hidden.iter_mut().enumerate() {
            let mut sum = self.params[B2 + row];
            for (column, value) in fusion.iter().enumerate() {
                sum += self.params[W2 + row * FUSION_INPUT_DIM + column] * value;
            }
            *slot = sum.tanh();
        }
        let mut output = self.params[B3];
        for (column, value) in hidden.iter().enumerate() {
            output += self.params[W3 + column] * value;
        }
        require_finite_slice(&history_mean, "pooling history mean")?;
        require_finite_slice(&query_projection, "pooling query projection")?;
        require_finite_slice(&hidden, "pooling hidden")?;
        if !output.is_finite() {
            return Err("pooling output is not finite".into());
        }
        Ok(PoolingForward {
            history_tokens: query_index,
            history_mean,
            query_projection,
            hidden,
            output: output.clamp(-self.config.output_limit, self.config.output_limit),
        })
    }

    /// One online-scale update against a direct utility target.
    pub fn train_one(
        &mut self,
        tokens: &[Token],
        target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        if !target.is_finite() {
            return Err("target must be finite".into());
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err("sample weight must be finite and non-negative".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let observed = self.forward(tokens)?;
        let grad = self.backward(tokens, &observed, target, weight)?;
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

    /// Huber loss of one sample without touching any state (diagnostics/tests).
    pub fn loss(&self, tokens: &[Token], target: f64) -> Result<f64, String> {
        let output = self.forward(tokens)?.output;
        Ok(huber(output - target, self.config.optimizer.huber_delta))
    }

    fn project(&self, token: &[f64], params: &[f64]) -> [f64; PROJECTION_DIM] {
        let mut projected = [0.0; PROJECTION_DIM];
        for (row, slot) in projected.iter_mut().enumerate() {
            let mut sum = params[B1 + row];
            for (column, value) in token.iter().enumerate() {
                sum += params[W1 + row * TOKEN_DIM + column] * value;
            }
            *slot = sum.tanh();
        }
        projected
    }

    fn backward(
        &self,
        tokens: &[Token],
        forward: &PoolingForward,
        target: f64,
        weight: f64,
    ) -> Result<Vec<f64>, String> {
        let mut grad = vec![0.0; PARAMETER_COUNT];
        let error = forward.output - target;
        let d_output = huber_derivative(error, self.config.optimizer.huber_delta) * weight;
        for (column, hidden) in forward.hidden.iter().enumerate() {
            grad[W3 + column] += d_output * hidden;
        }
        grad[B3] += d_output;
        let mut d_fusion = [0.0; FUSION_INPUT_DIM];
        for (row, hidden) in forward.hidden.iter().enumerate() {
            let d_hidden = d_output * self.params[W3 + row] * (1.0 - hidden * hidden);
            grad[B2 + row] += d_hidden;
            for (column, value) in self
                .fusion(&forward.history_mean, &forward.query_projection)
                .iter()
                .enumerate()
            {
                grad[W2 + row * FUSION_INPUT_DIM + column] += d_hidden * value;
                d_fusion[column] += d_hidden * self.params[W2 + row * FUSION_INPUT_DIM + column];
            }
        }
        let query_index = tokens.len() - 1;
        let d_query = &d_fusion[PROJECTION_DIM..];
        accumulate_projection(
            &mut grad,
            tokens[query_index].as_slice(),
            &forward.query_projection,
            d_query,
        );
        if forward.history_tokens > 0 {
            let scale = 1.0 / forward.history_tokens as f64;
            for (position, token) in tokens[..query_index].iter().enumerate() {
                let projection = self.project(token.as_slice(), &self.params);
                let _ = position;
                let scaled: Vec<f64> = d_fusion[..PROJECTION_DIM]
                    .iter()
                    .map(|value| value * scale)
                    .collect();
                accumulate_projection(&mut grad, token.as_slice(), &projection, &scaled);
            }
        }
        require_finite_slice(&grad, "pooling gradient")?;
        Ok(grad)
    }

    fn fusion(
        &self,
        history_mean: &[f64; PROJECTION_DIM],
        query_projection: &[f64; PROJECTION_DIM],
    ) -> [f64; FUSION_INPUT_DIM] {
        let mut fusion = [0.0; FUSION_INPUT_DIM];
        fusion[..PROJECTION_DIM].copy_from_slice(history_mean);
        fusion[PROJECTION_DIM..].copy_from_slice(query_projection);
        fusion
    }

    pub fn parameters_json(&self) -> Result<String, String> {
        super::canonical::canonical_json_string(&self.params)
    }

    pub fn optimizer_json(&self) -> Result<String, String> {
        super::canonical::canonical_json_string(&self.optimizer)
    }

    pub fn state_digest(&self) -> Result<String, String> {
        self.validate()?;
        let bytes =
            super::canonical::canonical_json(&(REPRESENTATION, &self.params, &self.optimizer))?;
        Ok(super::canonical::sha256_hex(&bytes))
    }

    pub fn model_json(&self) -> Result<String, String> {
        super::canonical::canonical_json_string(self)
    }
}

fn accumulate_projection(
    grad: &mut [f64],
    token: &[f64],
    projection: &[f64; PROJECTION_DIM],
    upstream: &[f64],
) {
    for row in 0..PROJECTION_DIM {
        let d_pre = upstream[row] * (1.0 - projection[row] * projection[row]);
        grad[B1 + row] += d_pre;
        for (column, value) in token.iter().enumerate() {
            grad[W1 + row * TOKEN_DIM + column] += d_pre * value;
        }
    }
}

fn to_tokens<T: AsRef<[f64]>>(tokens: &[T]) -> Result<Vec<Token>, String> {
    tokens
        .iter()
        .map(|row| Token::from_slice(row.as_ref()))
        .collect()
}

fn validate_sequence(tokens: &[Token]) -> Result<(), String> {
    if tokens.is_empty() {
        return Err("pooling requires at least the current query token".into());
    }
    if tokens.len() > super::history::MAX_TOKENS_WITH_QUERY {
        return Err("history token bound exceeded".into());
    }
    for token in tokens {
        if token.as_slice().len() != TOKEN_DIM {
            return Err("token must have 36 dimensions".into());
        }
        require_finite_slice(token.as_slice(), "token")?;
    }
    Ok(())
}

fn init_projection(
    params: &mut [f64],
    offset: usize,
    rows: usize,
    columns: usize,
    seed: u64,
) -> Result<(), String> {
    let tensor = super::tensor_xavier(rows, columns, seed)?;
    let end = offset + rows * columns;
    if end > params.len() {
        return Err("pooling parameter layout overflow".into());
    }
    params[offset..end].copy_from_slice(&tensor.data);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_history(count: usize) -> Vec<Token> {
        let mut tokens = Vec::new();
        for index in 0..count {
            let mut values = [0.0; TOKEN_DIM];
            for (position, value) in values.iter_mut().enumerate() {
                *value = ((index * TOKEN_DIM + position) as f64 % 7.0) / 7.0;
            }
            tokens.push(Token(values));
        }
        let mut query = [0.0; TOKEN_DIM];
        for (position, value) in query.iter_mut().enumerate() {
            *value = ((position % 5) as f64) / 5.0;
        }
        tokens.push(Token(query));
        tokens
    }

    #[test]
    fn parameter_count_is_the_documented_budget() {
        let pooler = HistoryPooler::new(1).unwrap();
        assert_eq!(pooler.parameter_count(), 1137);
        assert_eq!(PARAMETER_COUNT, 592 + 528 + 17);
    }

    #[test]
    fn empty_history_is_a_zero_mean_mask() {
        let pooler = HistoryPooler::new(2).unwrap();
        let tokens = synthetic_history(0);
        let forward = pooler.forward(&tokens).unwrap();
        assert_eq!(forward.history_tokens, 0);
        assert_eq!(forward.history_mean, [0.0; PROJECTION_DIM]);
    }

    #[test]
    fn prediction_depends_on_observed_history() {
        let pooler = HistoryPooler::new(3).unwrap();
        let short = pooler.predict_tokens(&synthetic_history(0)).unwrap();
        let long = pooler.predict_tokens(&synthetic_history(3)).unwrap();
        assert!((short - long).abs() > 1e-9);
    }

    #[test]
    fn history_change_does_not_move_the_query_projection() {
        let pooler = HistoryPooler::new(4).unwrap();
        let first = pooler.forward(&synthetic_history(1)).unwrap();
        let second = pooler.forward(&synthetic_history(4)).unwrap();
        assert_eq!(first.query_projection, second.query_projection);
    }

    #[test]
    fn training_reduces_the_loss_on_a_fixed_sample() {
        let mut pooler = HistoryPooler::new(5).unwrap();
        let tokens = synthetic_history(2);
        let before = pooler.loss(&tokens, 0.25).unwrap();
        for _ in 0..64 {
            pooler.train_one(&tokens, 0.25, 1.0).unwrap();
        }
        let after = pooler.loss(&tokens, 0.25).unwrap();
        assert!(after < before, "loss did not decrease: {before} -> {after}");
        assert_eq!(pooler.accepted_steps(), 64);
    }

    #[test]
    fn zero_weight_does_not_update() {
        let mut pooler = HistoryPooler::new(6).unwrap();
        let tokens = synthetic_history(1);
        let before = pooler.state_digest().unwrap();
        assert_eq!(
            pooler.train_one(&tokens, 0.5, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(pooler.state_digest().unwrap(), before);
    }

    #[test]
    fn rejects_empty_and_oversized_sequences() {
        let pooler = HistoryPooler::new(7).unwrap();
        assert!(pooler.forward(&[]).is_err());
        let oversized = synthetic_history(super::super::history::MAX_TOKENS_WITH_QUERY);
        assert!(pooler.forward(&oversized).is_err());
    }

    #[test]
    fn trailing_row_is_the_query_and_is_never_averaged() {
        let pooler = HistoryPooler::new(8).unwrap();
        let tokens = synthetic_history(2);
        let forward = pooler.forward(&tokens).unwrap();
        let query = pooler
            .project(tokens[2].as_slice(), pooler.parameters())
            .to_vec();
        assert_eq!(forward.query_projection, query.as_slice());
        assert_eq!(forward.history_tokens, 2);
    }

    #[test]
    fn pooling_never_enters_the_attention_path() {
        let before = super::super::temporal::attention_forward_calls();
        let mut pooler = HistoryPooler::new(9).unwrap();
        let tokens = synthetic_history(3);
        pooler.forward(&tokens).unwrap();
        pooler.train_one(&tokens, 0.4, 1.0).unwrap();
        assert_eq!(
            super::super::temporal::attention_forward_calls(),
            before,
            "history pooling must not execute the transformer forward pass"
        );
    }
}
