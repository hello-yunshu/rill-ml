use serde::{Deserialize, Serialize};

use super::common::{
    AdaGrad, OptimizerConfig, TrainEpochReport, UpdateOutcome, huber, huber_derivative,
    require_finite_slice,
};
use super::history::{TOKEN_DIM, Token};
use super::tensor_xavier;

/// Instrumented attention-entry counter used by the v8.4 no-attention control
/// test. It counts every transformer forward pass so a pooling prediction can
/// prove it never entered an attention code path.
static ATTENTION_FORWARD_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total transformer (attention) forward passes executed in this process.
pub fn attention_forward_calls() -> u64 {
    ATTENTION_FORWARD_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

pub const MODEL_DIM: usize = 16;
pub const HEADS: usize = 2;
pub const HEAD_DIM: usize = 8;
pub const FFN_DIM: usize = 32;
pub const MAX_SEQ_LEN: usize = 16;
pub const PARAMETER_COUNT: usize = 2833;
pub const ENCODER_PARAMETER_COUNT: usize = 2816;
pub const HEAD_PARAMETER_COUNT: usize = 17;
const OUTPUT_LIMIT: f64 = 4.0;
const SQRT_HEAD_DIM: f64 = 2.8284271247461903;

// Fixed row-major parameter offsets. These are part of the canonical state
// layout; changing them requires a versioned migration.
const WE: usize = 0;
const BE: usize = 576;
const LN1_G: usize = 592;
const LN1_B: usize = 608;
const Q_W: usize = 624;
const Q_B: usize = 880;
const K_W: usize = 896;
const K_B: usize = 1152;
const V_W: usize = 1168;
const V_B: usize = 1424;
const O_W: usize = 1440;
const O_B: usize = 1696;
const LN2_G: usize = 1712;
const LN2_B: usize = 1728;
const F1_W: usize = 1744;
const F1_B: usize = 2256;
const F2_W: usize = 2288;
const F2_B: usize = 2800;
const HEAD_W: usize = 2816;
const HEAD_B: usize = 2832;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TemporalConfig {
    pub optimizer: OptimizerConfig,
    pub layer_norm_epsilon: f64,
    pub use_fixed_positions: bool,
    pub output_limit: f64,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerConfig {
                learning_rate: 0.01,
                ..Default::default()
            },
            layer_norm_epsilon: 1e-5,
            use_fixed_positions: true,
            output_limit: OUTPUT_LIMIT,
        }
    }
}

impl TemporalConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.optimizer.validate()?;
        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err("layer_norm_epsilon must be positive and finite".into());
        }
        if !self.output_limit.is_finite() || self.output_limit <= 0.0 {
            return Err("output_limit must be positive and finite".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalSample {
    /// Actual valid tokens only, including query last; no padding is needed.
    pub tokens: Vec<Vec<f64>>,
    /// Direct utility target, or fixed `reward - prior` for residual training.
    pub target: f64,
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoolMode {
    Query,
    Mean,
    LastHistory,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalEncoding {
    pub query: [f64; MODEL_DIM],
    pub mean: [f64; MODEL_DIM],
    /// Final history row, or the query itself when there is no history.
    pub last_history: [f64; MODEL_DIM],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalTinyTransformer {
    config: TemporalConfig,
    params: Vec<f64>,
    optimizer: AdaGrad,
}

impl TemporalTinyTransformer {
    pub fn new(seed: u64) -> Result<Self, String> {
        Self::with_config(seed, TemporalConfig::default())
    }

    pub fn with_config(seed: u64, config: TemporalConfig) -> Result<Self, String> {
        config.validate()?;
        let mut params = vec![0.0; PARAMETER_COUNT];
        init_xavier(&mut params, WE, MODEL_DIM, TOKEN_DIM, seed)?;
        init_xavier(&mut params, Q_W, MODEL_DIM, MODEL_DIM, seed ^ 1)?;
        init_xavier(&mut params, K_W, MODEL_DIM, MODEL_DIM, seed ^ 2)?;
        init_xavier(&mut params, V_W, MODEL_DIM, MODEL_DIM, seed ^ 3)?;
        init_xavier(&mut params, O_W, MODEL_DIM, MODEL_DIM, seed ^ 4)?;
        init_xavier(&mut params, F1_W, FFN_DIM, MODEL_DIM, seed ^ 5)?;
        init_xavier(&mut params, F2_W, MODEL_DIM, FFN_DIM, seed ^ 6)?;
        init_xavier(&mut params, HEAD_W, 1, MODEL_DIM, seed ^ 7)?;
        params[LN1_G..LN1_G + MODEL_DIM].fill(1.0);
        params[LN2_G..LN2_G + MODEL_DIM].fill(1.0);
        Ok(Self {
            config,
            params,
            optimizer: AdaGrad::new(PARAMETER_COUNT),
        })
    }

    pub fn parameter_count(&self) -> usize {
        PARAMETER_COUNT
    }

    pub fn encoder_parameter_count(&self) -> usize {
        ENCODER_PARAMETER_COUNT
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    pub fn config(&self) -> &TemporalConfig {
        &self.config
    }

    pub fn parameters(&self) -> &[f64] {
        &self.params
    }

    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.params.len() != PARAMETER_COUNT {
            return Err("temporal parameter count must be 2833".into());
        }
        require_finite_slice(&self.params, "temporal parameters")?;
        self.optimizer.validate_len(PARAMETER_COUNT)
    }

    pub fn load_parameters(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != PARAMETER_COUNT {
            return Err("temporal parameter vector length mismatch".into());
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

    pub fn predict_tokens(&self, tokens: &[Token]) -> Result<f64, String> {
        self.predict(tokens)
    }

    /// Return final query latent z (before the scalar head), pooled mean over
    /// all valid rows, and the last history-row latent.
    pub fn encode<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<TemporalEncoding, String> {
        let cache = self.forward_cache(tokens)?;
        let n = cache.n;
        let mut query = [0.0; MODEL_DIM];
        let mut last_history = [0.0; MODEL_DIM];
        query.copy_from_slice(&cache.z[(n - 1) * MODEL_DIM..n * MODEL_DIM]);
        let history_row = if n >= 2 { n - 2 } else { n - 1 };
        last_history
            .copy_from_slice(&cache.z[history_row * MODEL_DIM..(history_row + 1) * MODEL_DIM]);
        let mut mean = [0.0; MODEL_DIM];
        for row in 0..n {
            for c in 0..MODEL_DIM {
                mean[c] += cache.z[row * MODEL_DIM + c] / n as f64;
            }
        }
        require_finite_slice(&query, "query encoding")?;
        require_finite_slice(&mean, "mean encoding")?;
        require_finite_slice(&last_history, "history encoding")?;
        Ok(TemporalEncoding {
            query,
            mean,
            last_history,
        })
    }

    /// Expose all final rows for sequence/mask numerical tests and diagnostics.
    pub fn encode_all<T: AsRef<[f64]>>(
        &self,
        tokens: &[T],
    ) -> Result<Vec<[f64; MODEL_DIM]>, String> {
        let cache = self.forward_cache(tokens)?;
        let mut rows = Vec::with_capacity(cache.n);
        for r in 0..cache.n {
            let mut row = [0.0; MODEL_DIM];
            row.copy_from_slice(&cache.z[r * MODEL_DIM..(r + 1) * MODEL_DIM]);
            rows.push(row);
        }
        Ok(rows)
    }

    pub fn pooled_latent<T: AsRef<[f64]>>(
        &self,
        tokens: &[T],
        mode: PoolMode,
    ) -> Result<[f64; MODEL_DIM], String> {
        let encoding = self.encode(tokens)?;
        Ok(match mode {
            PoolMode::Query => encoding.query,
            PoolMode::Mean => encoding.mean,
            PoolMode::LastHistory => encoding.last_history,
        })
    }

    /// T2: capture the immutable decision-time query latent and fixed prior.
    /// This is a read-only encoder operation; callers persist the result with
    /// the pending receipt association. Never recompute it from new history.
    pub fn decision_latent<T: AsRef<[f64]>>(
        &self,
        tokens: &[T],
        prior: f64,
    ) -> Result<DecisionLatent, String> {
        if !prior.is_finite() {
            return Err("prior must be finite".into());
        }
        Ok(DecisionLatent {
            values: self.encode(tokens)?.query,
            prior,
        })
    }

    pub fn online_head(&self) -> Result<OnlineHead, String> {
        self.validate()?;
        let mut weights = [0.0; MODEL_DIM];
        weights.copy_from_slice(&self.params[HEAD_W..HEAD_W + MODEL_DIM]);
        Ok(OnlineHead {
            weights,
            bias: self.params[HEAD_B],
            output_limit: self.config.output_limit,
            config: self.config.optimizer,
            optimizer: AdaGrad::new(HEAD_PARAMETER_COUNT),
        })
    }

    /// T0 full-parameter update for one observed selected decision. The target
    /// is direct utility or fixed residual reward-prior (same gradient).
    pub fn train_one<T: AsRef<[f64]>>(
        &mut self,
        tokens: &[T],
        target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.train_impl(tokens, target, weight)
    }

    pub fn train_residual_one<T: AsRef<[f64]>>(
        &mut self,
        tokens: &[T],
        residual_target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.train_impl(tokens, residual_target, weight)
    }

    fn train_impl<T: AsRef<[f64]>>(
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
        let (_, grad, _) = self.backward(&cache, target, weight)?;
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

    /// One sequential T0 epoch in caller-provided episode-grouped order.
    /// On any failure the complete model/optimizer state is restored.
    pub fn train_epoch(&mut self, samples: &[TemporalSample]) -> Result<TrainEpochReport, String> {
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
                let (_, grad, unweighted_loss) =
                    self.backward(&cache, sample.target, sample.weight)?;
                let mut params = self.params.clone();
                let step = self
                    .optimizer
                    .step(&mut params, &grad, &self.config.optimizer)?;
                self.params = params;
                report.accepted_samples += 1;
                report.accepted_steps = step;
                report.steps_this_epoch += 1;
                report.mean_loss += unweighted_loss;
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
        ATTENTION_FORWARD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.validate()?;
        validate_sequence(tokens)?;
        let n = tokens.len();
        let p = &self.params;
        let mut x = Vec::with_capacity(n * TOKEN_DIM);
        for token in tokens {
            x.extend_from_slice(token.as_ref());
        }
        require_finite_slice(&x, "sequence")?;

        let mut e = vec![0.0; n * MODEL_DIM];
        for r in 0..n {
            for o in 0..MODEL_DIM {
                let mut value = p[BE + o];
                for i in 0..TOKEN_DIM {
                    value += p[WE + o * TOKEN_DIM + i] * x[r * TOKEN_DIM + i];
                }
                if self.config.use_fixed_positions {
                    value += fixed_position(r, o);
                }
                e[r * MODEL_DIM + o] = value;
            }
        }
        require_finite_slice(&e, "input projection")?;
        let (norm1, mean1, inv1) =
            layer_norm_forward(&e, p, LN1_G, LN1_B, n, self.config.layer_norm_epsilon)?;
        let q = linear_forward(&norm1, n, MODEL_DIM, MODEL_DIM, p, Q_W, Q_B)?;
        let k = linear_forward(&norm1, n, MODEL_DIM, MODEL_DIM, p, K_W, K_B)?;
        let v = linear_forward(&norm1, n, MODEL_DIM, MODEL_DIM, p, V_W, V_B)?;

        let mut weights = vec![0.0; HEADS * n * n];
        let mut attn_out = vec![0.0; n * MODEL_DIM];
        for h in 0..HEADS {
            for i in 0..n {
                let mut scores = vec![f64::NEG_INFINITY; i + 1];
                let mut max_score = f64::NEG_INFINITY;
                for j in 0..=i {
                    let mut score = 0.0;
                    for d in 0..HEAD_DIM {
                        score += q[i * MODEL_DIM + h * HEAD_DIM + d]
                            * k[j * MODEL_DIM + h * HEAD_DIM + d];
                    }
                    if !score.is_finite() {
                        return Err("non-finite attention score".into());
                    }
                    score /= SQRT_HEAD_DIM;
                    scores[j] = score;
                    max_score = max_score.max(score);
                }
                let mut sum = 0.0;
                for score in &mut scores {
                    *score = (*score - max_score).exp();
                    sum += *score;
                }
                if !sum.is_finite() || sum <= 0.0 {
                    return Err("invalid attention softmax denominator".into());
                }
                for j in 0..=i {
                    let probability = scores[j] / sum;
                    weights[(h * n + i) * n + j] = probability;
                    for d in 0..HEAD_DIM {
                        attn_out[i * MODEL_DIM + h * HEAD_DIM + d] +=
                            probability * v[j * MODEL_DIM + h * HEAD_DIM + d];
                    }
                }
            }
        }
        require_finite_slice(&attn_out, "attention output")?;
        let mha = linear_forward(&attn_out, n, MODEL_DIM, MODEL_DIM, p, O_W, O_B)?;
        let mut y = vec![0.0; n * MODEL_DIM];
        for i in 0..y.len() {
            y[i] = e[i] + mha[i];
        }
        let (norm2, mean2, inv2) =
            layer_norm_forward(&y, p, LN2_G, LN2_B, n, self.config.layer_norm_epsilon)?;
        let ffn1_pre = linear_forward(&norm2, n, MODEL_DIM, FFN_DIM, p, F1_W, F1_B)?;
        let mut ffn1 = vec![0.0; n * FFN_DIM];
        for i in 0..ffn1.len() {
            ffn1[i] = ffn1_pre[i].tanh();
        }
        let ffn2 = linear_forward(&ffn1, n, FFN_DIM, MODEL_DIM, p, F2_W, F2_B)?;
        let mut z = vec![0.0; n * MODEL_DIM];
        for i in 0..z.len() {
            z[i] = y[i] + ffn2[i];
        }
        require_finite_slice(&z, "block output")?;
        let last = (n - 1) * MODEL_DIM;
        let mut logit = p[HEAD_B];
        for c in 0..MODEL_DIM {
            logit += p[HEAD_W + c] * z[last + c];
        }
        if !logit.is_finite() {
            return Err("non-finite scalar head logit".into());
        }
        let output = logit.clamp(-self.config.output_limit, self.config.output_limit);
        Ok(ForwardCache {
            n,
            x,
            e,
            norm1,
            mean1,
            inv1,
            q,
            k,
            v,
            weights,
            attn_out,
            y,
            norm2,
            mean2,
            inv2,
            ffn1,
            z,
            output,
            pre_clamp_output: logit,
        })
    }

    fn backward(
        &self,
        cache: &ForwardCache,
        target: f64,
        weight: f64,
    ) -> Result<(f64, Vec<f64>, f64), String> {
        let n = cache.n;
        let p = &self.params;
        let mut grad = vec![0.0; PARAMETER_COUNT];
        let error = cache.output - target;
        let unweighted_loss = huber(error, self.config.optimizer.huber_delta);
        let mut d_output = huber_derivative(error, self.config.optimizer.huber_delta) * weight;
        if cache.pre_clamp_output.abs() >= self.config.output_limit {
            d_output = 0.0;
        }

        let mut dz = vec![0.0; n * MODEL_DIM];
        let last = (n - 1) * MODEL_DIM;
        for c in 0..MODEL_DIM {
            dz[last + c] = d_output * p[HEAD_W + c];
            grad[HEAD_W + c] = d_output * cache.z[last + c];
        }
        grad[HEAD_B] = d_output;

        // z = y + F2(tanh(F1(LN2(y))))
        let mut dffn2 = vec![0.0; n * MODEL_DIM];
        for i in 0..n * MODEL_DIM {
            dffn2[i] = dz[i];
        }
        let dffn1 = linear_backward(
            &cache.ffn1,
            n,
            FFN_DIM,
            MODEL_DIM,
            F2_W,
            F2_B,
            &dffn2,
            p,
            &mut grad,
        );
        let mut dz1 = vec![0.0; n * FFN_DIM];
        for i in 0..n * FFN_DIM {
            dz1[i] = dffn1[i] * (1.0 - cache.ffn1[i] * cache.ffn1[i]);
        }
        let dnorm2 = linear_backward(
            &cache.norm2,
            n,
            MODEL_DIM,
            FFN_DIM,
            F1_W,
            F1_B,
            &dz1,
            p,
            &mut grad,
        );
        let dln2 = layer_norm_backward(
            &dnorm2,
            &cache.y,
            &cache.norm2,
            &cache.mean2,
            &cache.inv2,
            p,
            LN2_G,
            LN2_B,
            n,
            &mut grad,
        )?;
        let mut dy = dz;
        for i in 0..dy.len() {
            dy[i] += dln2[i];
        }

        // y = e + O(attention(Q,K,V,LN1(e)))
        let dmha = dy.clone();
        let dao = linear_backward(
            &cache.attn_out,
            n,
            MODEL_DIM,
            MODEL_DIM,
            O_W,
            O_B,
            &dmha,
            p,
            &mut grad,
        );
        let mut dq = vec![0.0; n * MODEL_DIM];
        let mut dk = vec![0.0; n * MODEL_DIM];
        let mut dv = vec![0.0; n * MODEL_DIM];
        for h in 0..HEADS {
            for i in 0..n {
                let mut dw = vec![0.0; i + 1];
                let mut sum_dw = 0.0;
                for j in 0..=i {
                    for d in 0..HEAD_DIM {
                        dw[j] += dao[i * MODEL_DIM + h * HEAD_DIM + d]
                            * cache.v[j * MODEL_DIM + h * HEAD_DIM + d];
                    }
                    let w = cache.weights[(h * n + i) * n + j];
                    sum_dw += w * dw[j];
                }
                for j in 0..=i {
                    let w = cache.weights[(h * n + i) * n + j];
                    let ds = w * (dw[j] - sum_dw) / SQRT_HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        let channel = h * HEAD_DIM + d;
                        dq[i * MODEL_DIM + channel] += ds * cache.k[j * MODEL_DIM + channel];
                        dk[j * MODEL_DIM + channel] += ds * cache.q[i * MODEL_DIM + channel];
                        dv[j * MODEL_DIM + channel] += w * dao[i * MODEL_DIM + channel];
                    }
                }
            }
        }
        let dq_norm = linear_backward(
            &cache.norm1,
            n,
            MODEL_DIM,
            MODEL_DIM,
            Q_W,
            Q_B,
            &dq,
            p,
            &mut grad,
        );
        let dk_norm = linear_backward(
            &cache.norm1,
            n,
            MODEL_DIM,
            MODEL_DIM,
            K_W,
            K_B,
            &dk,
            p,
            &mut grad,
        );
        let dv_norm = linear_backward(
            &cache.norm1,
            n,
            MODEL_DIM,
            MODEL_DIM,
            V_W,
            V_B,
            &dv,
            p,
            &mut grad,
        );
        let mut dnorm1 = vec![0.0; n * MODEL_DIM];
        for i in 0..dnorm1.len() {
            dnorm1[i] = dq_norm[i] + dk_norm[i] + dv_norm[i];
        }
        let dln1 = layer_norm_backward(
            &dnorm1,
            &cache.e,
            &cache.norm1,
            &cache.mean1,
            &cache.inv1,
            p,
            LN1_G,
            LN1_B,
            n,
            &mut grad,
        )?;
        let mut de_upstream = dln1;
        for i in 0..de_upstream.len() {
            de_upstream[i] += dy[i];
        }
        let de = linear_backward(
            &cache.x,
            n,
            TOKEN_DIM,
            MODEL_DIM,
            WE,
            BE,
            &de_upstream,
            p,
            &mut grad,
        );
        debug_assert_eq!(de.len(), n * TOKEN_DIM);
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("non-finite temporal gradient".into());
        }
        Ok((unweighted_loss * weight, grad, unweighted_loss))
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

    /// Identity of the complete encoder computation, including normalization
    /// and position configuration as well as parameter values.
    pub fn encoder_digest(&self) -> Result<String, String> {
        self.validate()?;
        let state = serde_json::json!({
            "parameters": &self.params,
            "config": &self.config,
        });
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(&state)?,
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecisionLatent {
    pub values: [f64; MODEL_DIM],
    pub prior: f64,
}

impl DecisionLatent {
    pub fn new(values: [f64; MODEL_DIM], prior: f64) -> Result<Self, String> {
        if !prior.is_finite() {
            return Err("prior must be finite".into());
        }
        require_finite_slice(&values, "decision latent")?;
        Ok(Self { values, prior })
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.prior.is_finite() {
            return Err("prior must be finite".into());
        }
        require_finite_slice(&self.values, "decision latent")
    }
}

/// T2 mutable scalar head. The encoder is copied only into the immutable
/// `DecisionLatent`; updating this type cannot change encoder parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineHead {
    weights: [f64; MODEL_DIM],
    bias: f64,
    output_limit: f64,
    config: OptimizerConfig,
    optimizer: AdaGrad,
}

impl OnlineHead {
    pub fn new(seed: u64, config: OptimizerConfig) -> Result<Self, String> {
        config.validate()?;
        let tensor = tensor_xavier(1, MODEL_DIM, seed)?;
        let mut weights = [0.0; MODEL_DIM];
        weights.copy_from_slice(&tensor.data);
        Ok(Self {
            weights,
            bias: 0.0,
            output_limit: OUTPUT_LIMIT,
            config,
            optimizer: AdaGrad::new(HEAD_PARAMETER_COUNT),
        })
    }

    pub fn parameter_count(&self) -> usize {
        HEAD_PARAMETER_COUNT
    }

    pub fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    pub fn optimizer(&self) -> &AdaGrad {
        &self.optimizer
    }

    fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if !self.output_limit.is_finite() || self.output_limit <= 0.0 {
            return Err("invalid head output limit".into());
        }
        require_finite_slice(&self.weights, "head weights")?;
        if !self.bias.is_finite() {
            return Err("head bias must be finite".into());
        }
        self.optimizer.validate_len(HEAD_PARAMETER_COUNT)
    }

    pub fn predict(&self, decision: &DecisionLatent) -> Result<f64, String> {
        self.validate()?;
        decision.validate()?;
        let mut g = self.bias;
        for c in 0..MODEL_DIM {
            g += self.weights[c] * decision.values[c];
        }
        if !g.is_finite() {
            return Err("non-finite online head output".into());
        }
        Ok(g.clamp(-self.output_limit, self.output_limit))
    }

    pub fn predict_reward(&self, decision: &DecisionLatent) -> Result<f64, String> {
        Ok(decision.prior + self.predict(decision)?)
    }

    pub fn train_residual_one(
        &mut self,
        decision: &DecisionLatent,
        residual_target: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        decision.validate()?;
        validate_weight(weight)?;
        if !residual_target.is_finite() {
            return Err("residual target must be finite, including zero weight".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let pre_clamp = self.logit(&decision.values)?;
        let output = pre_clamp.clamp(-self.output_limit, self.output_limit);
        let error = output - residual_target;
        let mut d = huber_derivative(error, self.config.huber_delta) * weight;
        if pre_clamp.abs() >= self.output_limit {
            d = 0.0;
        }
        let mut grad = [0.0; HEAD_PARAMETER_COUNT];
        for c in 0..MODEL_DIM {
            grad[c] = d * decision.values[c];
        }
        grad[MODEL_DIM] = d;
        let mut params = self.to_vec();
        let step = self.optimizer.step(&mut params, &grad, &self.config)?;
        self.load_vec(&params)?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    /// Convenience direct-reward API; the fixed decision prior is subtracted
    /// exactly once before constructing the residual target.
    pub fn train_reward_one(
        &mut self,
        decision: &DecisionLatent,
        reward: f64,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        if !reward.is_finite() {
            return Err("reward must be finite".into());
        }
        self.train_residual_one(decision, reward - decision.prior, weight)
    }

    fn logit(&self, latent: &[f64; MODEL_DIM]) -> Result<f64, String> {
        let mut value = self.bias;
        for c in 0..MODEL_DIM {
            value += self.weights[c] * latent[c];
        }
        if value.is_finite() {
            Ok(value)
        } else {
            Err("non-finite head logit".into())
        }
    }

    fn to_vec(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(HEAD_PARAMETER_COUNT);
        out.extend_from_slice(&self.weights);
        out.push(self.bias);
        out
    }

    fn load_vec(&mut self, values: &[f64]) -> Result<(), String> {
        if values.len() != HEAD_PARAMETER_COUNT {
            return Err("head parameter length mismatch".into());
        }
        require_finite_slice(values, "head parameters")?;
        self.weights.copy_from_slice(&values[..MODEL_DIM]);
        self.bias = values[MODEL_DIM];
        self.validate()
    }

    pub fn parameters_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.to_vec())
    }

    pub fn optimizer_json(&self) -> Result<String, String> {
        self.validate()?;
        super::canonical::canonical_json_string(&self.optimizer)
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
    x: Vec<f64>,
    e: Vec<f64>,
    norm1: Vec<f64>,
    mean1: Vec<f64>,
    inv1: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    weights: Vec<f64>,
    attn_out: Vec<f64>,
    y: Vec<f64>,
    norm2: Vec<f64>,
    mean2: Vec<f64>,
    inv2: Vec<f64>,
    ffn1: Vec<f64>,
    z: Vec<f64>,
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
        return Err("parameter layout overflow".into());
    }
    params[offset..end].copy_from_slice(&tensor.data);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_forward(
    input: &[f64],
    params: &[f64],
    gamma_offset: usize,
    beta_offset: usize,
    n: usize,
    epsilon: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let mut norm = vec![0.0; n * MODEL_DIM];
    let mut means = vec![0.0; n];
    let mut invstds = vec![0.0; n];
    for r in 0..n {
        let row = &input[r * MODEL_DIM..(r + 1) * MODEL_DIM];
        let mean = row.iter().sum::<f64>() / MODEL_DIM as f64;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / MODEL_DIM as f64;
        let invstd = (variance + epsilon).sqrt().recip();
        if !mean.is_finite() || !invstd.is_finite() || invstd <= 0.0 {
            return Err("invalid LayerNorm statistics".into());
        }
        means[r] = mean;
        invstds[r] = invstd;
        for c in 0..MODEL_DIM {
            norm[r * MODEL_DIM + c] =
                (row[c] - mean) * invstd * params[gamma_offset + c] + params[beta_offset + c];
        }
    }
    require_finite_slice(&norm, "LayerNorm output")?;
    Ok((norm, means, invstds))
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_backward(
    upstream: &[f64],
    input: &[f64],
    _normalized: &[f64],
    means: &[f64],
    invstds: &[f64],
    params: &[f64],
    gamma_offset: usize,
    beta_offset: usize,
    n: usize,
    grad: &mut [f64],
) -> Result<Vec<f64>, String> {
    let mut dx = vec![0.0; n * MODEL_DIM];
    for r in 0..n {
        let mut sum_dnorm = 0.0;
        let mut sum_dnorm_xhat = 0.0;
        let mut dnorm_row = [0.0; MODEL_DIM];
        for c in 0..MODEL_DIM {
            let i = r * MODEL_DIM + c;
            let d = upstream[i];
            let xhat = (input[i] - means[r]) * invstds[r];
            let dnorm = d * params[gamma_offset + c];
            dnorm_row[c] = dnorm;
            sum_dnorm += dnorm;
            sum_dnorm_xhat += dnorm * xhat;
            grad[gamma_offset + c] += d * xhat;
            // Beta gradient lives immediately after gamma by layout contract.
            grad[beta_offset + c] += d;
        }
        for c in 0..MODEL_DIM {
            let i = r * MODEL_DIM + c;
            let xhat = (input[i] - means[r]) * invstds[r];
            dx[i] = invstds[r] / MODEL_DIM as f64
                * (MODEL_DIM as f64 * dnorm_row[c] - sum_dnorm - xhat * sum_dnorm_xhat);
        }
    }
    require_finite_slice(&dx, "LayerNorm gradient")?;
    Ok(dx)
}

fn linear_forward(
    input: &[f64],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    params: &[f64],
    weight_offset: usize,
    bias_offset: usize,
) -> Result<Vec<f64>, String> {
    let mut output = vec![0.0; rows * output_dim];
    for r in 0..rows {
        for o in 0..output_dim {
            let mut value = params[bias_offset + o];
            for i in 0..input_dim {
                value += params[weight_offset + o * input_dim + i] * input[r * input_dim + i];
            }
            if !value.is_finite() {
                return Err("non-finite linear activation".into());
            }
            output[r * output_dim + o] = value;
        }
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn linear_backward(
    input: &[f64],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    weight_offset: usize,
    bias_offset: usize,
    upstream: &[f64],
    params: &[f64],
    grad: &mut [f64],
) -> Vec<f64> {
    let mut dx = vec![0.0; rows * input_dim];
    for r in 0..rows {
        for o in 0..output_dim {
            let d = upstream[r * output_dim + o];
            grad[bias_offset + o] += d;
            for i in 0..input_dim {
                let index = weight_offset + o * input_dim + i;
                grad[index] += d * input[r * input_dim + i];
                dx[r * input_dim + i] += d * params[index];
            }
        }
    }
    dx
}

fn fixed_position(row: usize, channel: usize) -> f64 {
    let exponent = (2 * (channel / 2)) as f64 / MODEL_DIM as f64;
    let denominator = 10_000.0_f64.powf(exponent);
    let angle = row as f64 / denominator;
    if channel % 2 == 0 {
        angle.sin()
    } else {
        angle.cos()
    }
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
        return Err("sequence must contain 1..=16 actual tokens".into());
    }
    for token in tokens {
        if token.as_ref().len() != TOKEN_DIM {
            return Err("temporal token must have 36 dimensions".into());
        }
        require_finite_slice(token.as_ref(), "token")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(seed: usize) -> Vec<f64> {
        (0..TOKEN_DIM)
            .map(|i| (((seed * 17 + i * 13) % 29) as f64 - 14.0) * 0.025)
            .collect()
    }

    fn sequence(n: usize) -> Vec<Vec<f64>> {
        (0..n).map(token).collect()
    }

    #[test]
    fn exact_parameter_count_and_initialization() {
        let model = TemporalTinyTransformer::new(7).unwrap();
        assert_eq!(model.params.len(), 2833);
        assert_eq!(model.optimizer.accumulators.len(), 2833);
        assert!(model.params[LN1_G..LN1_G + 16].iter().all(|v| *v == 1.0));
        assert_eq!(HEAD_B, 2832);
    }

    #[test]
    fn finite_forward_empty_history_and_bounds() {
        let model = TemporalTinyTransformer::new(1).unwrap();
        let one = sequence(1);
        assert!(model.predict(&one).unwrap().is_finite());
        assert!(
            model
                .encode(&one)
                .unwrap()
                .mean
                .iter()
                .all(|v| v.is_finite())
        );
        let sixteen = sequence(16);
        assert!(model.predict(&sixteen).unwrap().is_finite());
        assert!(model.predict(&sequence(0)).is_err());
        assert!(model.predict(&sequence(17)).is_err());
        let mut bad = one.clone();
        bad[0][35] = f64::INFINITY;
        assert!(model.predict(&bad).is_err());
    }

    #[test]
    fn causal_mask_makes_early_rows_independent_of_future_tokens() {
        let model = TemporalTinyTransformer::new(2).unwrap();
        let mut a = sequence(4);
        let mut b = a.clone();
        b[3][0] += 5.0;
        b[2][1] -= 3.0;
        let rows_a = model.encode_all(&a).unwrap();
        let rows_b = model.encode_all(&b).unwrap();
        assert_eq!(rows_a[0], rows_b[0]);
        assert_eq!(rows_a[1], rows_b[1]);
        // Row 2 itself changes in b, and row 3 was deliberately mutated.
        assert_ne!(rows_a[2], rows_b[2]);
        a[3][0] += 1.0;
        let rows_c = model.encode_all(&a).unwrap();
        assert_eq!(rows_a[2], rows_c[2]);
    }

    #[test]
    fn stable_softmax_handles_extreme_logits() {
        let mut model = TemporalTinyTransformer::new(3).unwrap();
        // Large Q/K weights produce extreme scores without NaN. Stable max
        // subtraction must keep the query row finite.
        for i in 0..256 {
            model.params[Q_W + i] *= 1000.0;
            model.params[K_W + i] *= 1000.0;
        }
        let output = model.predict(&sequence(4)).unwrap();
        assert!(output.is_finite());
    }

    #[test]
    fn full_backprop_matches_numeric_gradient_on_all_parameters() {
        let mut model = TemporalTinyTransformer::new(19).unwrap();
        let tokens = sequence(3);
        let target = 0.27;
        let cache = model.forward_cache(&tokens).unwrap();
        let (_, analytic, _) = model.backward(&cache, target, 0.65).unwrap();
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
            let error = (numeric - analytic[index]).abs();
            if error > worst.0 {
                worst = (error, index);
            }
            assert!(
                error < 3e-4,
                "gradient {index}: numeric={numeric} analytic={} error={error}",
                analytic[index]
            );
        }
        eprintln!("temporal worst gradient error {worst:?}");
    }

    #[test]
    fn temporal_training_changes_encoder_and_head_and_zero_skips() {
        let mut model = TemporalTinyTransformer::new(4).unwrap();
        let before_encoder = model.params[..HEAD_W].to_vec();
        let before_head = model.params[HEAD_W..].to_vec();
        let tokens = sequence(3);
        assert_eq!(
            model.train_one(&tokens, 0.4, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(model.accepted_steps(), 0);
        let outcome = model.train_one(&tokens, 0.4, 1.0).unwrap();
        assert!(matches!(outcome, UpdateOutcome::Accepted { step: 1, .. }));
        assert_ne!(model.params[..HEAD_W], before_encoder);
        assert_ne!(model.params[HEAD_W..], before_head);
        assert_eq!(model.accepted_steps(), 1);
        assert!(model.params.iter().all(|v| v.is_finite()));
        assert!(
            model
                .optimizer
                .accumulators
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
    }

    #[test]
    fn decision_latent_is_frozen_and_online_head_only_changes_head() {
        let mut model = TemporalTinyTransformer::new(5).unwrap();
        let tokens = sequence(2);
        let decision = model.decision_latent(&tokens, 0.4).unwrap();
        let mut head = model.online_head().unwrap();
        let encoder_before = model.params[..HEAD_W].to_vec();
        let head_before = head.state_digest().unwrap();
        assert_eq!(
            head.train_residual_one(&decision, 0.2, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(head.state_digest().unwrap(), head_before);
        let prior = decision.prior;
        assert!(head.train_reward_one(&decision, 0.6, 1.0).is_ok());
        assert_eq!(model.params[..HEAD_W], encoder_before);
        assert_eq!(decision.prior, prior);
        assert_eq!(head.accepted_steps(), 1);
        let old_latent = decision.values;
        let _ = model.train_one(&tokens, 0.9, 1.0);
        // Existing pending latent remains exactly usable and unchanged after
        // encoder updates; no silent recomputation occurs in OnlineHead.
        assert_eq!(decision.values, old_latent);
        assert!(head.predict_reward(&decision).unwrap().is_finite());
    }

    #[test]
    fn epoch_restores_state_on_invalid_sample() {
        let mut model = TemporalTinyTransformer::new(6).unwrap();
        let before = model.clone();
        let samples = vec![
            TemporalSample {
                tokens: sequence(1),
                target: 0.2,
                weight: 1.0,
            },
            TemporalSample {
                tokens: vec![vec![0.0; 35]],
                target: 0.2,
                weight: 1.0,
            },
        ];
        assert!(model.train_epoch(&samples).is_err());
        assert_eq!(model, before);
    }

    #[test]
    fn serde_and_canonical_digest_roundtrip() {
        let model = TemporalTinyTransformer::new(8).unwrap();
        let json = model.model_json().unwrap();
        let decoded: TemporalTinyTransformer = serde_json::from_str(&json).unwrap();
        for (a, b) in decoded.params.iter().zip(&model.params) {
            assert!((a - b).abs() <= 2e-15);
        }
        assert_eq!(decoded.accepted_steps(), model.accepted_steps());
        let tokens = sequence(2);
        assert!(
            (decoded.predict(&tokens).unwrap() - model.predict(&tokens).unwrap()).abs() < 1e-12
        );
        assert_eq!(model.parameters_digest().unwrap().len(), 64);
        assert_eq!(model.optimizer_digest().unwrap().len(), 64);
    }
}
