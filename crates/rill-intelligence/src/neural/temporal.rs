use serde::{Deserialize, Serialize};

use super::common::{
    AdaGrad, OptimizerConfig, TrainEpochReport, UpdateOutcome, huber, huber_derivative,
    require_finite_slice,
};
use super::history::{TOKEN_DIM, Token};
use super::tensor_xavier;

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TemporalConfig {
    pub optimizer: OptimizerConfig,
    pub layer_norm_epsilon: f64,
    pub use_fixed_positions: bool,
    pub output_limit: f64,
    /// Representation used by prediction, decision latents and training.
    #[serde(default = "default_pool_mode")]
    pub representation: PoolMode,
    /// Canonical research contract. Runtime loading requires an exact match
    /// with the signed intelligence semantics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantics: Option<super::semantics::ResearchSemantics>,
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
            representation: PoolMode::Query,
            semantics: None,
        }
    }
}

fn default_pool_mode() -> PoolMode {
    PoolMode::Query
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
        if let Some(semantics) = &self.semantics {
            semantics.validate()?;
            if semantics.architecture != "temporal"
                || semantics.representation != self.representation.as_str()
            {
                return Err(
                    "temporal config representation does not match canonical semantics".into(),
                );
            }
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
#[serde(rename_all = "camelCase")]
pub enum PoolMode {
    Query,
    Mean,
    LastHistory,
}

impl PoolMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "query" => Ok(Self::Query),
            "mean" => Ok(Self::Mean),
            "lastHistory" => Ok(Self::LastHistory),
            other => Err(format!("unsupported temporal representation {other}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Mean => "mean",
            Self::LastHistory => "lastHistory",
        }
    }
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

    /// Bind the externally signed training contract after deserializing an
    /// encoder state. This changes metadata only; parameters and optimizer
    /// state are untouched. Callers must validate the semantics first.
    pub fn bind_semantics(&mut self, config: TemporalConfig) -> Result<(), String> {
        config.validate()?;
        self.config = config;
        self.validate()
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
        let cache = self.forward_cache(tokens)?;
        let latent = pool_rows(&cache.z, cache.n, self.config.representation)?;
        Ok(head_forward(&self.params, &latent, self.config.output_limit)?.0)
    }

    pub fn predict_tokens(&self, tokens: &[Token]) -> Result<f64, String> {
        self.predict(tokens)
    }

    /// Return final query latent z (before the scalar head), pooled mean over
    /// all valid rows, and the last history-row latent.
    pub fn encode<T: AsRef<[f64]>>(&self, tokens: &[T]) -> Result<TemporalEncoding, String> {
        let cache = self.forward_cache(tokens)?;
        let n = cache.n;
        let query = pool_rows(&cache.z, n, PoolMode::Query)?;
        let last_history = pool_rows(&cache.z, n, PoolMode::LastHistory)?;
        let mean = pool_rows(&cache.z, n, PoolMode::Mean)?;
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
        let values = self.pooled_latent(tokens, self.config.representation)?;
        match &self.config.semantics {
            Some(semantics) => DecisionLatent::canonical(values, prior, semantics),
            None => {
                if prior != 0.0 {
                    return Err("unbound temporal model cannot use a residual prior".into());
                }
                let mut latent = DecisionLatent::new(values, prior)?;
                latent.representation = self.config.representation.as_str().to_owned();
                Ok(latent)
            }
        }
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
        let (_, grad, _) =
            self.backward_representation(&cache, target, weight, self.config.representation)?;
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
                let (_, grad, unweighted_loss) = self.backward_representation(
                    &cache,
                    sample.target,
                    sample.weight,
                    self.config.representation,
                )?;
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
        })
    }

    fn backward_representation(
        &self,
        cache: &ForwardCache,
        target: f64,
        weight: f64,
        representation: PoolMode,
    ) -> Result<(f64, Vec<f64>, f64), String> {
        let n = cache.n;
        let p = &self.params;
        let mut grad = vec![0.0; PARAMETER_COUNT];
        let latent = pool_rows(&cache.z, n, representation)?;
        let (output, pre_clamp) = head_forward(p, &latent, self.config.output_limit)?;
        let error = output - target;
        let unweighted_loss = huber(error, self.config.optimizer.huber_delta);
        let mut d_output = huber_derivative(error, self.config.optimizer.huber_delta) * weight;
        if pre_clamp.abs() >= self.config.output_limit {
            d_output = 0.0;
        }

        let mut dz = vec![0.0; n * MODEL_DIM];
        let mut d_latent = [0.0; MODEL_DIM];
        for c in 0..MODEL_DIM {
            d_latent[c] = d_output * p[HEAD_W + c];
            grad[HEAD_W + c] = d_output * latent[c];
        }
        grad[HEAD_B] = d_output;
        pool_backward(&d_latent, n, representation, &mut dz);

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionLatent {
    pub values: [f64; MODEL_DIM],
    pub prior: f64,
    #[serde(default = "default_representation")]
    pub representation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
}

fn default_representation() -> String {
    "query".into()
}

impl DecisionLatent {
    pub fn new(values: [f64; MODEL_DIM], prior: f64) -> Result<Self, String> {
        if !prior.is_finite() {
            return Err("prior must be finite".into());
        }
        require_finite_slice(&values, "decision latent")?;
        Ok(Self {
            values,
            prior,
            representation: default_representation(),
            output_mode: None,
            prior_id: None,
            prior_sha256: None,
            decision_id: None,
            receipt_id: None,
            scope_key: None,
            epoch: None,
            sequence: None,
            created_at_ms: None,
            encoder_digest: None,
            model_version: None,
        })
    }

    pub fn canonical(
        values: [f64; MODEL_DIM],
        prior: f64,
        semantics: &super::semantics::ResearchSemantics,
    ) -> Result<Self, String> {
        semantics.validate()?;
        let mut latent = Self::new(values, prior)?;
        latent.representation = semantics.representation.clone();
        latent.output_mode = Some(semantics.output_mode.clone());
        latent.prior_id = semantics.prior_id.clone();
        latent.prior_sha256 = semantics.prior_sha256.clone();
        latent.validate()?;
        Ok(latent)
    }

    pub fn bind_decision(&mut self, binding: DecisionBinding) -> Result<(), String> {
        binding.validate()?;
        self.decision_id = Some(binding.decision_id);
        self.receipt_id = Some(binding.receipt_id);
        self.scope_key = Some(binding.scope_key);
        self.epoch = Some(binding.epoch);
        self.sequence = Some(binding.sequence);
        self.created_at_ms = Some(binding.created_at_ms);
        self.encoder_digest = Some(binding.encoder_digest);
        self.model_version = Some(binding.model_version);
        self.validate_bound()
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.prior.is_finite() {
            return Err("prior must be finite".into());
        }
        require_finite_slice(&self.values, "decision latent")?;
        match self.output_mode.as_deref() {
            None => {}
            Some("direct") => {
                if self.prior != 0.0 || self.prior_id.is_some() || self.prior_sha256.is_some() {
                    return Err("direct latent has a nonzero prior or prior identity".into());
                }
            }
            Some("residual") => {
                if self.prior_id.as_deref() != Some(super::semantics::PRIOR_HEURISTIC_V4)
                    || self.prior_sha256.as_deref()
                        != Some(super::semantics::PRIOR_HEURISTIC_V4_SHA256)
                {
                    return Err("residual latent prior contract mismatch".into());
                }
            }
            Some(other) => return Err(format!("invalid latent outputMode {other}")),
        }
        if self.representation.is_empty() || self.representation.len() > 64 {
            return Err("latent representation is invalid".into());
        }
        Ok(())
    }

    pub fn validate_bound(&self) -> Result<(), String> {
        self.validate()?;
        let fields = [
            self.decision_id.is_some(),
            self.receipt_id.is_some(),
            self.scope_key.is_some(),
            self.epoch.is_some(),
            self.sequence.is_some(),
            self.created_at_ms.is_some(),
            self.encoder_digest.is_some(),
            self.model_version.is_some(),
        ];
        if !fields.iter().all(|present| *present) {
            return Err("decision latent is missing durable decision/model binding".into());
        }
        if self.output_mode.is_none() {
            return Err("bound latent is missing canonical outputMode".into());
        }
        if self.decision_id.as_deref() != self.receipt_id.as_deref() {
            return Err("latent decision/receipt identity mismatch".into());
        }
        if self.sequence == Some(0) || self.epoch == Some(0) {
            return Err("latent epoch/sequence must be positive".into());
        }
        for digest in [self.encoder_digest.as_deref().unwrap_or("")] {
            if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err("latent encoderDigest must be 64 hex characters".into());
            }
        }
        Ok(())
    }

    pub fn reward_target(&self, reward: f64) -> Result<f64, String> {
        if !reward.is_finite() {
            return Err("reward must be finite".into());
        }
        match self.output_mode.as_deref() {
            Some("direct") => Ok(reward),
            Some("residual") | None => Ok(reward - self.prior),
            Some(other) => Err(format!("unsupported latent outputMode {other}")),
        }
    }

    pub fn predicted_reward(&self, learned: f64) -> Result<f64, String> {
        if !learned.is_finite() {
            return Err("learned output must be finite".into());
        }
        match self.output_mode.as_deref() {
            Some("direct") if self.prior != 0.0 => Err("direct latent cannot add prior".into()),
            Some("direct") => Ok(learned),
            Some("residual") | None => {
                let prediction = learned + self.prior;
                if prediction.is_finite() {
                    Ok(prediction)
                } else {
                    Err("prior addition overflow".into())
                }
            }
            Some(other) => Err(format!("unsupported latent outputMode {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionBinding {
    pub decision_id: String,
    pub receipt_id: String,
    pub scope_key: String,
    pub epoch: u64,
    pub sequence: u64,
    pub created_at_ms: u64,
    pub encoder_digest: String,
    pub model_version: String,
}

impl DecisionBinding {
    pub fn validate(&self) -> Result<(), String> {
        if self.decision_id.is_empty()
            || self.receipt_id.is_empty()
            || self.scope_key.is_empty()
            || self.model_version.is_empty()
            || self.epoch == 0
            || self.sequence == 0
            || self.encoder_digest.len() != 64
            || !self.encoder_digest.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid decision latent binding".into());
        }
        Ok(())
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
        decision.predicted_reward(self.predict(decision)?)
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
        self.train_residual_one(decision, decision.reward_target(reward)?, weight)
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
}

pub fn pool_rows(z: &[f64], n: usize, mode: PoolMode) -> Result<[f64; MODEL_DIM], String> {
    if n == 0 || z.len() != n * MODEL_DIM {
        return Err("pooling requires a nonempty complete encoder output".into());
    }
    let row = match mode {
        PoolMode::Query => n - 1,
        PoolMode::LastHistory if n >= 2 => n - 2,
        PoolMode::LastHistory => n - 1,
        PoolMode::Mean => {
            let mut mean = [0.0; MODEL_DIM];
            for r in 0..n {
                for c in 0..MODEL_DIM {
                    mean[c] += z[r * MODEL_DIM + c] / n as f64;
                }
            }
            require_finite_slice(&mean, "mean encoding")?;
            return Ok(mean);
        }
    };
    let mut values = [0.0; MODEL_DIM];
    values.copy_from_slice(&z[row * MODEL_DIM..(row + 1) * MODEL_DIM]);
    require_finite_slice(&values, "pooled encoding")?;
    Ok(values)
}

fn pool_backward(upstream: &[f64; MODEL_DIM], n: usize, mode: PoolMode, dz: &mut [f64]) {
    match mode {
        PoolMode::Query => {
            let row = (n - 1) * MODEL_DIM;
            for c in 0..MODEL_DIM {
                dz[row + c] += upstream[c];
            }
        }
        PoolMode::LastHistory => {
            let row = (if n >= 2 { n - 2 } else { n - 1 }) * MODEL_DIM;
            for c in 0..MODEL_DIM {
                dz[row + c] += upstream[c];
            }
        }
        PoolMode::Mean => {
            for r in 0..n {
                for c in 0..MODEL_DIM {
                    dz[r * MODEL_DIM + c] += upstream[c] / n as f64;
                }
            }
        }
    }
}

fn head_forward(
    params: &[f64],
    latent: &[f64; MODEL_DIM],
    output_limit: f64,
) -> Result<(f64, f64), String> {
    let mut logit = params[HEAD_B];
    for c in 0..MODEL_DIM {
        logit += params[HEAD_W + c] * latent[c];
    }
    if !logit.is_finite() {
        return Err("non-finite scalar head logit".into());
    }
    Ok((logit.clamp(-output_limit, output_limit), logit))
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
        let (_, analytic, _) = model
            .backward_representation(&cache, target, 0.65, PoolMode::Query)
            .unwrap();
        let eps = 1e-5;
        let mut worst = (0.0, 0usize);
        for index in 0..PARAMETER_COUNT {
            let mut changed = model.params.clone();
            changed[index] += eps;
            model.params = changed;
            let plus = model.predict(&tokens).unwrap();
            model.params[index] -= 2.0 * eps;
            let minus = model.predict(&tokens).unwrap();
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
        let semantics = super::super::semantics::ResearchSemantics::temporal(
            super::super::semantics::OutputMode::Residual,
            "query",
        )
        .unwrap();
        let mut config = model.config.clone();
        config.semantics = Some(semantics);
        model.config = config;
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
    fn residual_head_positive_control_error_and_direction() {
        let mut model = TemporalTinyTransformer::new(23).unwrap();
        let tokens = sequence(2);
        let mut params = model.parameters().to_vec();
        params[HEAD_W..HEAD_W + MODEL_DIM].fill(0.0);
        params[HEAD_B] = 0.1;
        model.load_parameters(&params).unwrap();
        let semantics = super::super::semantics::ResearchSemantics::temporal(
            super::super::semantics::OutputMode::Residual,
            "query",
        )
        .unwrap();
        let decision = DecisionLatent::canonical(
            model.pooled_latent(&tokens, PoolMode::Query).unwrap(),
            0.4,
            &semantics,
        )
        .unwrap();
        let mut head = model.online_head().unwrap();
        let before = head.predict(&decision).unwrap();
        assert!((before - 0.1).abs() < 1e-15);
        assert!((decision.reward_target(0.6).unwrap() - 0.2).abs() < 1e-15);
        let outcome = head.train_reward_one(&decision, 0.6, 1.0).unwrap();
        assert!(matches!(outcome, UpdateOutcome::Accepted { step: 1, .. }));
        let after = head.predict(&decision).unwrap();
        assert!(
            after > before,
            "negative error -.1 must increase g: {before} -> {after}"
        );
        assert_eq!(head.accepted_steps(), 1);
        assert_eq!(head.optimizer().accepted_steps, 1);
    }

    #[test]
    fn zero_weight_zero_gradient_and_no_target_are_distinct() {
        let mut model = TemporalTinyTransformer::new(37).unwrap();
        let tokens = sequence(2);
        let before = model.clone();
        assert_eq!(
            model.train_one(&tokens, 0.3, 0.0).unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(model, before);

        // Make the scalar output exactly equal to the target so the gradient
        // is a genuine zero vector, not a skipped sample.
        let latent = model.pooled_latent(&tokens, PoolMode::Query).unwrap();
        let mut params = model.parameters().to_vec();
        params[HEAD_W..HEAD_W + MODEL_DIM].fill(0.0);
        params[HEAD_B] = 0.25;
        model.load_parameters(&params).unwrap();
        let before_zero_gradient = model.clone();
        let outcome = model.train_one(&tokens, 0.25, 1.0).unwrap();
        assert!(matches!(outcome, UpdateOutcome::Accepted { step: 1, .. }));
        assert_eq!(model.accepted_steps(), 1);
        assert_eq!(model.params, before_zero_gradient.params);
        assert_ne!(model.optimizer, before_zero_gradient.optimizer);

        let mut head = model.online_head().unwrap();
        let before_head = head.clone();
        assert_eq!(
            head.train_residual_one(&DecisionLatent::new(latent, 0.0).unwrap(), 0.25, 0.0)
                .unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert_eq!(head, before_head);
    }

    #[test]
    fn mean_and_last_are_distinct_and_train_matching_representation() {
        let model = TemporalTinyTransformer::new(29).unwrap();
        let tokens = sequence(4);
        let query = model.pooled_latent(&tokens, PoolMode::Query).unwrap();
        let mean = model.pooled_latent(&tokens, PoolMode::Mean).unwrap();
        let last = model.pooled_latent(&tokens, PoolMode::LastHistory).unwrap();
        assert_ne!(query, mean);
        assert_ne!(query, last);
        assert_ne!(mean, last);
        for mode in [PoolMode::Mean, PoolMode::LastHistory] {
            let mut config = model.config.clone();
            config.representation = mode;
            let before = model.clone();
            let mut trained = model.clone();
            trained.config = config;
            assert!(matches!(
                trained.train_one(&tokens, 0.31, 1.0).unwrap(),
                UpdateOutcome::Accepted { step: 1, .. }
            ));
            assert_ne!(trained.params, before.params);
            assert_eq!(trained.config.representation, mode);
        }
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
