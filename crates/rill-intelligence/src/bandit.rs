//! Discounted shared-context linear bandit sufficient statistics.
//!
//! This module is a predictive/model primitive only. It has no arm catalog,
//! random tie-break, selection method, probe budget, or execution authority.
//! The host must decide which observed action was selected and may call
//! [`DiscountedLinUcb::update`] only for real, selected feedback.
//!
//! The internal context is the 24-feature v4 vector followed by one intercept:
//! `x = [features[0..24], 1]`. All actions share `A`, `B`, and `b`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::tensor::{cholesky, cholesky_solve, dot, sha256_hex};

/// Number of externally supplied context features.
pub const CONTEXT_FEATURES: usize = 24;
/// Internal dimension: 24 context features plus a constant intercept.
pub const MODEL_DIM: usize = CONTEXT_FEATURES + 1;
/// Stable serialized state version.
pub const STATE_VERSION: u16 = 1;
/// The tensor Cholesky implementation rejects pivots at or below this value.
const MIN_CHOLESKY_DIAGONAL: f64 = 1e-12;

/// Fixed prior and discount configuration.
///
/// `rho` is the retention factor after `time_unit_ms` milliseconds. For a
/// half-life `h`, use `rho = 0.5` and `time_unit_ms = h`. `rho = 1` disables
/// time forgetting; values in `(0, 1)` are the normal discounted case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BanditConfig {
    /// Ridge prior mass `lambda`, finite and greater than `1e-12`.
    pub lambda: f64,
    /// Retention per `time_unit_ms`, in `(0, 1]`.
    pub rho: f64,
    /// Event-time unit for `rho`, in milliseconds and greater than zero.
    pub time_unit_ms: u64,
    /// Fixed linear prior weights on the augmented 25-dimensional context.
    /// The last weight is the prior intercept.
    pub prior_weights: [f64; MODEL_DIM],
}

impl Default for BanditConfig {
    fn default() -> Self {
        Self {
            lambda: 1.0,
            rho: 0.995,
            time_unit_ms: 1_000,
            prior_weights: [0.0; MODEL_DIM],
        }
    }
}

impl BanditConfig {
    /// Validate configuration values independently of stored matrices.
    pub fn validate(&self) -> Result<(), String> {
        if !self.lambda.is_finite() || self.lambda <= MIN_CHOLESKY_DIAGONAL {
            return Err("bandit lambda must be finite and greater than 1e-12".into());
        }
        if !self.rho.is_finite() || self.rho <= 0.0 || self.rho > 1.0 {
            return Err("bandit rho must be finite and in (0, 1]".into());
        }
        if self.time_unit_ms == 0 {
            return Err("bandit time_unit_ms must be greater than zero".into());
        }
        if self.prior_weights.iter().any(|v| !v.is_finite()) {
            return Err("bandit prior weights must be finite".into());
        }
        Ok(())
    }
}

/// Non-mutating prediction diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BanditPrediction {
    /// Fixed prior value at this context.
    pub prior: f64,
    /// Learned residual value `x^T theta`.
    pub residual_mean: f64,
    /// `prior + x^T theta`.
    pub mean: f64,
    /// Discounted sandwich proxy `sqrt(x^T A^-1 B A^-1 x)`.
    ///
    /// This is an uncertainty scale, not a calibrated probability or interval.
    pub sigma: f64,
}

/// Result of attempting one selected-feedback update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BanditUpdateReport {
    /// True only when positive sample weight was applied and state committed.
    pub accepted: bool,
    /// `now_ms - event_time_ms` for this observation.
    pub age_ms: u64,
    /// Observation weight `rho^(age_ms / time_unit_ms)`.
    pub weight: f64,
}

/// Canonical digest and approximate storage information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BanditStateSummary {
    pub version: u16,
    pub updates: u64,
    pub clock_ms: Option<u64>,
    pub canonical_bytes: usize,
    pub state_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscountedLinUcb {
    version: u16,
    config: BanditConfig,
    /// Discounted design matrix `A`.
    a: Vec<Vec<f64>>,
    /// Second-moment matrix used by the sandwich uncertainty proxy.
    b: Vec<Vec<f64>>,
    /// Residual response vector; the contract calls this lowercase `b`.
    response: Vec<f64>,
    updates: u64,
    /// High-water event-time clock supplied by the host at accepted updates.
    clock_ms: Option<u64>,
    last_event_time_ms: Option<u64>,
}

/// Serde state uses the same field names as the serialized struct and is
/// validated before an instance can be deserialized.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DiscountedLinUcbState {
    version: u16,
    config: BanditConfig,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    response: Vec<f64>,
    updates: u64,
    clock_ms: Option<u64>,
    last_event_time_ms: Option<u64>,
}

impl DiscountedLinUcb {
    /// Construct the fixed-prior ridge prior `A = B = lambda I`, `response = 0`.
    pub fn new(config: BanditConfig) -> Result<Self, String> {
        config.validate()?;
        let mut a = vec![vec![0.0; MODEL_DIM]; MODEL_DIM];
        let mut b = vec![vec![0.0; MODEL_DIM]; MODEL_DIM];
        for i in 0..MODEL_DIM {
            a[i][i] = config.lambda;
            b[i][i] = config.lambda;
        }
        let model = Self {
            version: STATE_VERSION,
            config,
            a,
            b,
            response: vec![0.0; MODEL_DIM],
            updates: 0,
            clock_ms: None,
            last_event_time_ms: None,
        };
        model.validate()?;
        Ok(model)
    }

    /// Shared model dimension (always 25).
    pub const fn dimension(&self) -> usize {
        MODEL_DIM
    }

    /// Number of accepted, positive-weight updates.
    pub const fn updates(&self) -> u64 {
        self.updates
    }

    /// Last accepted host event-time high-water mark.
    pub const fn clock_ms(&self) -> Option<u64> {
        self.clock_ms
    }

    /// Latest outcome-visibility timestamp, which may be older than the clock.
    pub const fn last_event_time_ms(&self) -> Option<u64> {
        self.last_event_time_ms
    }

    pub const fn config(&self) -> &BanditConfig {
        &self.config
    }

    /// Borrow `A` for diagnostics. Call [`Self::validate`] for a full SPD check.
    pub fn a_matrix(&self) -> &[Vec<f64>] {
        &self.a
    }

    /// Borrow second-moment matrix `B` for diagnostics.
    pub fn b_matrix(&self) -> &[Vec<f64>] {
        &self.b
    }

    /// Explicit alias for [`Self::b_matrix`].
    pub fn second_moment_matrix(&self) -> &[Vec<f64>] {
        &self.b
    }

    /// Borrow the residual response vector `b` (serialized as `response`).
    pub fn b_vector(&self) -> &[f64] {
        &self.response
    }

    /// Alias for [`Self::b_vector`].
    pub fn response_vector(&self) -> &[f64] {
        &self.response
    }

    /// Number of stored model `f64` values: `A`, `B`, and response.
    pub const fn state_f64_count() -> usize {
        2 * MODEL_DIM * MODEL_DIM + MODEL_DIM
    }

    /// Validate dimensions, finite values, symmetry, and SPD `A`/`B`.
    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.version != STATE_VERSION {
            return Err(format!("unsupported bandit state version {}", self.version));
        }
        validate_matrix("A", &self.a)?;
        validate_matrix("B", &self.b)?;
        if self.response.len() != MODEL_DIM || self.response.iter().any(|v| !v.is_finite()) {
            return Err("bandit response vector has invalid length or non-finite values".into());
        }
        if (self.updates == 0) != self.clock_ms.is_none()
            || (self.updates == 0) != self.last_event_time_ms.is_none()
        {
            return Err("bandit update count and event timestamps are inconsistent".into());
        }
        match (self.clock_ms, self.last_event_time_ms) {
            (None, None) => {}
            (Some(clock), Some(last_event)) if last_event <= clock => {}
            _ => return Err("bandit event clocks are inconsistent".into()),
        }
        Ok(())
    }

    /// Predict using the model at its last accepted update clock.
    pub fn predict(&self, features: &[f64]) -> Result<BanditPrediction, String> {
        self.predict_at(features, self.clock_ms.unwrap_or(0))
    }

    /// Predict after conceptually decaying sufficient statistics to `now_ms`.
    ///
    /// This is read-only: the stored clock and matrices do not move. A future
    /// update at `now_ms` applies the same decay before adding its observation.
    pub fn predict_at(&self, features: &[f64], now_ms: u64) -> Result<BanditPrediction, String> {
        self.validate()?;
        let x = augment(features)?;
        let prior = dot(&self.config.prior_weights, &x)?;
        self.predict_augmented(&x, prior, now_ms)
    }

    /// Predict with a caller-supplied fixed prior value at this context.
    ///
    /// The same prior definition must be supplied to update calls for residual
    /// training. This supports a frozen nonlinear teacher/program prior.
    pub fn predict_with_prior(
        &self,
        features: &[f64],
        prior: f64,
    ) -> Result<BanditPrediction, String> {
        self.predict_with_prior_at(features, prior, self.clock_ms.unwrap_or(0))
    }

    /// [`Self::predict_with_prior`] at a read-only decayed clock.
    pub fn predict_with_prior_at(
        &self,
        features: &[f64],
        prior: f64,
        now_ms: u64,
    ) -> Result<BanditPrediction, String> {
        if !prior.is_finite() {
            return Err("prior value must be finite".into());
        }
        let x = augment(features)?;
        self.predict_augmented(&x, prior, now_ms)
    }

    /// Apply selected, actually observed feedback using the configured fixed
    /// linear prior. `event_time_ms` is outcome visibility time; `now_ms` is
    /// the trusted non-backwards event-time high-water mark.
    pub fn update(
        &mut self,
        features: &[f64],
        reward: f64,
        event_time_ms: u64,
        now_ms: u64,
    ) -> Result<BanditUpdateReport, String> {
        let x = augment(features)?;
        let prior = dot(&self.config.prior_weights, &x)?;
        self.update_augmented(&x, reward, prior, event_time_ms, now_ms)
    }

    /// Apply feedback relative to the same externally supplied fixed prior
    /// used at decision time. Only the selected action's real reward belongs
    /// here; this method neither knows nor checks evaluator/oracle access.
    pub fn update_with_prior(
        &mut self,
        features: &[f64],
        reward: f64,
        prior: f64,
        event_time_ms: u64,
        now_ms: u64,
    ) -> Result<BanditUpdateReport, String> {
        let x = augment(features)?;
        self.update_augmented(&x, reward, prior, event_time_ms, now_ms)
    }

    /// Canonical compact JSON with recursively sorted object keys.
    pub fn canonical_json(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        canonical_json_bytes(self)
    }

    /// Canonical JSON string.
    pub fn canonical_json_string(&self) -> Result<String, String> {
        String::from_utf8(self.canonical_json()?).map_err(|e| format!("bandit UTF-8: {e}"))
    }

    /// SHA-256 over canonical JSON bytes.
    pub fn canonical_sha256(&self) -> Result<String, String> {
        Ok(sha256_hex(&self.canonical_json()?))
    }

    /// Digest plus current encoded-state size.
    pub fn summary(&self) -> Result<BanditStateSummary, String> {
        let bytes = self.canonical_json()?;
        let state_sha256 = sha256_hex(&bytes);
        Ok(BanditStateSummary {
            version: self.version,
            updates: self.updates,
            clock_ms: self.clock_ms,
            canonical_bytes: bytes.len(),
            state_sha256,
        })
    }

    fn predict_augmented(
        &self,
        x: &[f64; MODEL_DIM],
        prior: f64,
        now_ms: u64,
    ) -> Result<BanditPrediction, String> {
        if let Some(clock) = self.clock_ms {
            if now_ms < clock {
                return Err("prediction clock precedes the bandit high-water mark".into());
            }
        }
        let elapsed = self
            .clock_ms
            .map_or(0, |clock| now_ms.saturating_sub(clock));
        let decay = self.decay(elapsed)?;
        let (a, b) = if elapsed == 0 || decay == 1.0 {
            (&self.a, &self.b)
        } else {
            // Read-only time decay. This allocation is confined to explicit
            // predictions at a newer clock; ordinary predictions do not copy.
            let reg = 1.0 - decay;
            let a = decayed_matrix(&self.a, decay, reg * self.config.lambda)?;
            let reg_b = 1.0 - decay * decay;
            let b = decayed_matrix(&self.b, decay * decay, reg_b * self.config.lambda)?;
            let response = self.decayed_response(decay)?;
            return self.solve_prediction(x, prior, &a, &b, &response);
        };
        self.solve_prediction(x, prior, a, b, &self.response)
    }

    fn decayed_response(&self, decay: f64) -> Result<Vec<f64>, String> {
        let response: Vec<f64> = self.response.iter().map(|v| decay * v).collect();
        if response.iter().all(|v| v.is_finite()) {
            Ok(response)
        } else {
            Err("non-finite decayed bandit response".into())
        }
    }

    fn solve_prediction(
        &self,
        x: &[f64],
        prior: f64,
        a: &[Vec<f64>],
        b: &[Vec<f64>],
        response: &[f64],
    ) -> Result<BanditPrediction, String> {
        let factor = cholesky(a, 0.0).map_err(|e| format!("bandit A SPD: {e}"))?;
        let theta =
            cholesky_solve(&factor, response).map_err(|e| format!("bandit theta solve: {e}"))?;
        let residual_mean = dot(&theta, x)?;
        let mean = prior + residual_mean;
        if !mean.is_finite() {
            return Err("bandit mean is non-finite".into());
        }

        let solved_x =
            cholesky_solve(&factor, x).map_err(|e| format!("bandit uncertainty solve: {e}"))?;
        let mut b_solved_x = vec![0.0; MODEL_DIM];
        for i in 0..MODEL_DIM {
            b_solved_x[i] = dot(&b[i], &solved_x)?;
        }
        let quad = dot(&solved_x, &b_solved_x)?;
        let scale = quad.abs().max(1.0);
        let quad_safe = if quad < 0.0 && -quad > 1e-10 * scale {
            return Err("bandit uncertainty quadratic form is materially negative".into());
        } else {
            quad.max(0.0)
        };
        let sigma = quad_safe.sqrt();
        if !sigma.is_finite() {
            return Err("bandit sigma is non-finite".into());
        }
        Ok(BanditPrediction {
            prior,
            residual_mean,
            mean,
            sigma,
        })
    }

    fn update_augmented(
        &mut self,
        x: &[f64; MODEL_DIM],
        reward: f64,
        prior: f64,
        event_time_ms: u64,
        now_ms: u64,
    ) -> Result<BanditUpdateReport, String> {
        self.validate()?;
        if !reward.is_finite() || !prior.is_finite() {
            return Err("bandit reward and prior must be finite".into());
        }
        if event_time_ms > now_ms {
            return Err("bandit event_time_ms cannot exceed now_ms".into());
        }
        if let Some(clock) = self.clock_ms {
            if now_ms < clock {
                return Err("bandit now_ms precedes its high-water mark".into());
            }
        }
        let age_ms = now_ms - event_time_ms;
        let weight = self.decay(age_ms)?;
        if weight == 0.0 {
            // Exact no-op: do not advance the clock or any sufficient statistic.
            return Ok(BanditUpdateReport {
                accepted: false,
                age_ms,
                weight,
            });
        }
        let residual = reward - prior;
        if !residual.is_finite() {
            return Err("bandit residual is non-finite".into());
        }

        let elapsed = self.clock_ms.map_or(0, |clock| now_ms - clock);
        let decay = if self.clock_ms.is_some() {
            self.decay(elapsed)?
        } else {
            1.0
        };
        let reg_a = if self.clock_ms.is_some() {
            1.0 - decay
        } else {
            0.0
        };
        let decay_b = decay * decay;
        let reg_b = if self.clock_ms.is_some() {
            1.0 - decay_b
        } else {
            0.0
        };
        let observation_b_weight = weight * weight;

        let mut next_a = vec![vec![0.0; MODEL_DIM]; MODEL_DIM];
        let mut next_b = vec![vec![0.0; MODEL_DIM]; MODEL_DIM];
        for i in 0..MODEL_DIM {
            for j in 0..=i {
                let outer = x[i] * x[j];
                let av = decay * self.a[i][j]
                    + if i == j {
                        reg_a * self.config.lambda
                    } else {
                        0.0
                    }
                    + weight * outer;
                let bv = decay_b * self.b[i][j]
                    + if i == j {
                        reg_b * self.config.lambda
                    } else {
                        0.0
                    }
                    + observation_b_weight * outer;
                if !av.is_finite() || !bv.is_finite() {
                    return Err("non-finite bandit matrix update".into());
                }
                next_a[i][j] = av;
                next_a[j][i] = av;
                next_b[i][j] = bv;
                next_b[j][i] = bv;
            }
        }
        let mut next_response = vec![0.0; MODEL_DIM];
        for i in 0..MODEL_DIM {
            let value = decay * self.response[i] + weight * x[i] * residual;
            if !value.is_finite() {
                return Err("non-finite bandit response update".into());
            }
            next_response[i] = value;
        }
        let next_updates = self
            .updates
            .checked_add(1)
            .ok_or_else(|| "bandit update counter overflow".to_owned())?;
        let next_last_event = Some(
            self.last_event_time_ms
                .map_or(event_time_ms, |old| old.max(event_time_ms)),
        );

        let candidate = Self {
            version: self.version,
            config: self.config.clone(),
            a: next_a,
            b: next_b,
            response: next_response,
            updates: next_updates,
            clock_ms: Some(now_ms),
            last_event_time_ms: next_last_event,
        };
        // Atomic commit gate: rejected overflow/degeneracy leaves `self` untouched.
        candidate.validate()?;
        *self = candidate;
        Ok(BanditUpdateReport {
            accepted: true,
            age_ms,
            weight,
        })
    }

    fn decay(&self, age_ms: u64) -> Result<f64, String> {
        if self.config.rho == 1.0 || age_ms == 0 {
            return Ok(1.0);
        }
        let exponent = -(age_ms as f64 / self.config.time_unit_ms as f64) * (-self.config.rho.ln());
        let weight = exponent.exp();
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            Err("bandit decay produced an invalid weight".into())
        } else {
            Ok(weight)
        }
    }
}

impl Default for DiscountedLinUcb {
    fn default() -> Self {
        Self::new(BanditConfig::default()).expect("default bandit config is valid")
    }
}

impl<'de> Deserialize<'de> for DiscountedLinUcb {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let state = DiscountedLinUcbState::deserialize(deserializer)?;
        let model = Self {
            version: state.version,
            config: state.config,
            a: state.a,
            b: state.b,
            response: state.response,
            updates: state.updates,
            clock_ms: state.clock_ms,
            last_event_time_ms: state.last_event_time_ms,
        };
        model.validate().map_err(serde::de::Error::custom)?;
        Ok(model)
    }
}

fn augment(features: &[f64]) -> Result<[f64; MODEL_DIM], String> {
    if features.len() != CONTEXT_FEATURES {
        return Err(format!(
            "bandit context must have {CONTEXT_FEATURES} features, got {}",
            features.len()
        ));
    }
    let mut x = [0.0; MODEL_DIM];
    for (i, &value) in features.iter().enumerate() {
        if !value.is_finite() {
            return Err("bandit context contains a non-finite value".into());
        }
        x[i] = value;
    }
    x[CONTEXT_FEATURES] = 1.0;
    Ok(x)
}

fn validate_matrix(name: &str, matrix: &[Vec<f64>]) -> Result<(), String> {
    if matrix.len() != MODEL_DIM || matrix.iter().any(|row| row.len() != MODEL_DIM) {
        return Err(format!("bandit {name} must be {MODEL_DIM}x{MODEL_DIM}"));
    }
    for row in matrix {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(format!("bandit {name} contains a non-finite value"));
        }
    }
    for i in 0..MODEL_DIM {
        for j in 0..i {
            let a = matrix[i][j];
            let b = matrix[j][i];
            let scale = a.abs().max(b.abs()).max(1.0);
            if (a - b).abs() > 1e-12 * scale {
                return Err(format!("bandit {name} is not symmetric at ({i}, {j})"));
            }
        }
    }
    cholesky(matrix, 0.0)
        .map_err(|e| format!("bandit {name} is not numerically positive definite: {e}"))?;
    Ok(())
}

fn decayed_matrix(matrix: &[Vec<f64>], decay: f64, diagonal: f64) -> Result<Vec<Vec<f64>>, String> {
    let mut out = vec![vec![0.0; MODEL_DIM]; MODEL_DIM];
    for i in 0..MODEL_DIM {
        for j in 0..=i {
            let value = decay * matrix[i][j] + if i == j { diagonal } else { 0.0 };
            if !value.is_finite() {
                return Err("non-finite decayed bandit matrix".into());
            }
            out[i][j] = value;
            out[j][i] = value;
        }
    }
    Ok(out)
}

fn canonical_json_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, String> {
    let value = serde_json::to_value(value).map_err(|e| format!("bandit JSON: {e}"))?;
    let value = sort_json(value);
    serde_json::to_vec(&value).map_err(|e| format!("bandit canonical JSON: {e}"))
}

fn sort_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> =
                map.into_iter().map(|(k, v)| (k, sort_json(v))).collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(values) => Value::Array(values.into_iter().map(sort_json).collect()),
        scalar => scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> BanditConfig {
        BanditConfig {
            lambda: 1.0,
            rho: 0.5,
            time_unit_ms: 1_000,
            prior_weights: [0.0; 25],
        }
    }

    fn context() -> [f64; CONTEXT_FEATURES] {
        let mut x = [0.0; CONTEXT_FEATURES];
        x[0] = 3.0;
        x[4] = 4.0;
        x
    }

    fn one_hot_context(index: usize, value: f64) -> [f64; CONTEXT_FEATURES] {
        let mut x = [0.0; CONTEXT_FEATURES];
        x[index] = value;
        x
    }

    #[test]
    fn initial_prior_and_sigma_match_ridge_identity() {
        let model = DiscountedLinUcb::new(config()).unwrap();
        let prediction = model.predict(&context()).unwrap();
        assert_eq!(prediction.prior, 0.0);
        assert_eq!(prediction.residual_mean, 0.0);
        assert_eq!(prediction.mean, 0.0);
        assert!((prediction.sigma - 26.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(DiscountedLinUcb::state_f64_count(), 1275);
        assert!(model.canonical_json().unwrap().len() < 64 * 1024);
    }

    #[test]
    fn fixed_prior_is_added_to_residual_prediction() {
        let mut cfg = config();
        cfg.prior_weights[0] = 0.25;
        cfg.prior_weights[24] = 0.5;
        let model = DiscountedLinUcb::new(cfg).unwrap();
        let p = model.predict(&context()).unwrap();
        assert!((p.prior - 1.25).abs() < 1e-12);
        assert!((p.mean - 1.25).abs() < 1e-12);

        let p = model.predict_with_prior(&context(), 2.0).unwrap();
        assert_eq!(p.prior, 2.0);
    }

    #[test]
    fn selected_update_writes_a_b_and_response() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        let x = context();
        let report = model.update(&x, 1.5, 10, 10).unwrap();
        assert!(report.accepted);
        assert_eq!(report.age_ms, 0);
        assert_eq!(model.updates(), 1);
        assert_eq!(model.clock_ms(), Some(10));

        let x = augment(&x).unwrap();
        for i in 0..MODEL_DIM {
            for j in 0..MODEL_DIM {
                let expected = if i == j { 1.0 } else { 0.0 } + x[i] * x[j];
                assert!((model.a[i][j] - expected).abs() < 1e-12);
                assert!((model.b[i][j] - expected).abs() < 1e-12);
            }
            assert!((model.response[i] - 1.5 * x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn elapsed_discount_and_late_age_weight_follow_definitions() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        let x = one_hot_context(0, 1.0);
        model.update(&x, 1.0, 0, 0).unwrap();
        let old_a = model.a.clone();
        let old_b = model.b.clone();
        let old_response = model.response.clone();

        let report = model.update(&x, 3.0, 500, 1_000).unwrap();
        assert_eq!(report.age_ms, 500);
        assert!((report.weight - 2.0_f64.powf(-0.5)).abs() < 1e-12);
        let w = report.weight;
        for i in 0..MODEL_DIM {
            for j in 0..MODEL_DIM {
                let outer = augment(&x).unwrap()[i] * augment(&x).unwrap()[j];
                let expected_a = 0.5 * old_a[i][j] + if i == j { 0.5 } else { 0.0 } + w * outer;
                let expected_b =
                    0.25 * old_b[i][j] + if i == j { 0.75 } else { 0.0 } + w * w * outer;
                assert!((model.a[i][j] - expected_a).abs() < 1e-10);
                assert!((model.b[i][j] - expected_b).abs() < 1e-10);
            }
            let expected_response = 0.5 * old_response[i] + w * augment(&x).unwrap()[i] * 3.0;
            assert!((model.response[i] - expected_response).abs() < 1e-10);
        }
        assert_eq!(model.last_event_time_ms(), Some(500));
    }

    #[test]
    fn zero_weight_is_an_exact_noop_even_for_clock() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        let x = one_hot_context(0, 1.0);
        model.update(&x, 1.0, 0, 0).unwrap();
        let before = model.canonical_sha256().unwrap();
        let report = model.update(&x, 9.0, 0, u64::MAX).unwrap();
        assert!(!report.accepted);
        assert_eq!(report.weight, 0.0);
        assert_eq!(model.canonical_sha256().unwrap(), before);
        assert_eq!(model.clock_ms(), Some(0));
        assert_eq!(model.updates(), 1);
    }

    #[test]
    fn learned_intercept_converges_to_residual() {
        let mut cfg = config();
        cfg.lambda = 0.1;
        let mut model = DiscountedLinUcb::new(cfg).unwrap();
        let x = [0.0; CONTEXT_FEATURES];
        for i in 0..200 {
            model.update(&x, 2.0, i, i).unwrap();
        }
        let p = model.predict(&x).unwrap();
        assert!((p.residual_mean - 2.0).abs() < 0.02, "mean={}", p.mean);
        assert!(p.sigma < 0.2);
    }

    #[test]
    fn predict_at_is_read_only_and_matches_later_decay_shape() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        let x = one_hot_context(0, 1.0);
        model.update(&x, 2.0, 0, 0).unwrap();
        let before = model.clone();
        let at = model.predict_at(&x, 1_000).unwrap();
        assert_eq!(model, before);
        assert!(at.sigma.is_finite());

        model.update(&x, 0.0, 1_000, 1_000).unwrap();
        let after = model.predict(&x).unwrap();
        // The new zero-reward observation changes b; compare only that the
        // read-only prediction was finite and the clock advanced atomically.
        assert_eq!(model.clock_ms(), Some(1_000));
        assert!(after.mean.is_finite());
    }

    #[test]
    fn rejects_bad_context_reward_and_backwards_clock_without_mutation() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        assert!(model.predict(&[0.0; 23]).is_err());
        assert!(model.predict(&[f64::NAN; 24]).is_err());
        assert!(model.update(&[0.0; 24], f64::INFINITY, 0, 0).is_err());
        assert!(model.update(&[0.0; 24], 1.0, 2, 1).is_err());
        model.update(&[0.0; 24], 1.0, 5, 10).unwrap();
        let before = model.canonical_sha256().unwrap();
        assert!(model.update(&[0.0; 24], 1.0, 1, 9).is_err());
        assert_eq!(model.canonical_sha256().unwrap(), before);
    }

    #[test]
    fn validate_detects_asymmetry_nonfinite_and_bad_config() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        model.a[0][1] = 0.25;
        assert!(model.validate().unwrap_err().contains("not symmetric"));

        let mut model = DiscountedLinUcb::new(config()).unwrap();
        model.b[2][2] = f64::NAN;
        assert!(model.validate().is_err());

        let mut cfg = config();
        cfg.lambda = 0.0;
        assert!(cfg.validate().is_err());
        cfg = config();
        cfg.rho = 0.0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn serde_roundtrip_validates_tampering_and_canonical_sorts_keys() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        model.update(&one_hot_context(4, 0.5), 1.25, 7, 9).unwrap();
        let value = serde_json::to_value(&model).unwrap();
        let restored: DiscountedLinUcb = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(restored, model);
        let digest = model.canonical_sha256().unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(digest, restored.canonical_sha256().unwrap());

        let mut reordered = serde_json::Map::new();
        let mut entries: Vec<_> = value.as_object().unwrap().iter().collect();
        entries.reverse();
        for (k, v) in entries {
            reordered.insert(k.clone(), v.clone());
        }
        let from_reordered: DiscountedLinUcb =
            serde_json::from_value(Value::Object(reordered)).unwrap();
        assert_eq!(from_reordered.canonical_sha256().unwrap(), digest);

        let mut tampered = value.clone();
        tampered["a"][0][1] = json!(10.0);
        assert!(serde_json::from_value::<DiscountedLinUcb>(tampered).is_err());
        let mut nonfinite = value;
        nonfinite["response"][0] = json!("not-a-number");
        assert!(serde_json::from_value::<DiscountedLinUcb>(nonfinite).is_err());
    }

    #[test]
    fn sigma_is_the_explicit_sandwich_quadratic_on_known_spd_matrices() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        model.a[0][0] = 4.0;
        model.a[24][24] = 9.0;
        model.b[0][0] = 16.0;
        model.b[24][24] = 36.0;
        model.response[0] = 16.0;
        model.validate().unwrap();

        let prediction = model.predict(&one_hot_context(0, 1.0)).unwrap();
        assert!((prediction.residual_mean - 4.0).abs() < 1e-12);
        assert!((prediction.sigma - (13.0_f64 / 9.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn predict_at_decays_response_as_well_as_matrices() {
        let mut model = DiscountedLinUcb::new(config()).unwrap();
        model.update(&[0.0; CONTEXT_FEATURES], 2.0, 0, 0).unwrap();
        let p = model.predict_at(&[0.0; CONTEXT_FEATURES], 1_000).unwrap();
        // Intercept scalar system: A=3/2, b_response=1, B=5/4.
        assert!((p.residual_mean - 2.0 / 3.0).abs() < 1e-12);
        assert!((p.sigma - 5.0_f64.sqrt() / 3.0).abs() < 1e-12);
    }

    #[test]
    fn summary_reports_encoded_size_and_changes_after_update() {
        let model = DiscountedLinUcb::new(config()).unwrap();
        let initial = model.summary().unwrap();
        assert_eq!(initial.version, STATE_VERSION);
        assert_eq!(initial.updates, 0);
        assert!(initial.canonical_bytes > 5_000);
        let mut model = model;
        model.update(&[0.0; 24], 1.0, 0, 0).unwrap();
        let next = model.summary().unwrap();
        assert_ne!(initial.state_sha256, next.state_sha256);
        assert_eq!(next.updates, 1);
    }
}
