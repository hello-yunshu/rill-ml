//! Reusable residual policy: a forgetting RLS baseline plus a bounded TinyMLP.
//!
//! The training suite and the production runtime share this type so that
//! inference and updates cannot drift between research and deployment. It owns
//! no file I/O, evaluator types or random sources: callers supply the 24-slot
//! feature vector (18 exogenous context slots plus a 6-slot action one-hot),
//! the decision-time baseline snapshot and the feedback reward.

use serde::{Deserialize, Serialize};

use crate::neural::canonical::{canonical_json_string, sha256_hex};
use crate::neural::{OptimizerConfig, TinyMlp, UpdateOutcome};

/// Number of actions in the registered environment.
pub const ACTIONS: usize = 6;
/// Exogenous context slots; the remaining slots encode the action one-hot.
pub const CONTEXT_DIM: usize = 18;
/// Total feature width expected by the policy.
pub const FEATURES: usize = 24;
/// Baseline linear feature width (intercept plus context).
pub const LINEAR_DIM: usize = CONTEXT_DIM + 1;
/// First action one-hot slot.
pub const ACTION_SLOT: usize = CONTEXT_DIM;
/// Forgetting factor used by the StrongSimple baseline.
pub const BASELINE_FORGETTING: f64 = 0.99995;
/// Export schema understood by [`ResidualPolicy::from_export`].
pub const EXPORT_SCHEMA: &str = "rillml-intelligence-residual";
/// Current export version. Version 1 omitted the RLS inverse; it migrates to an
/// identity inverse.
pub const EXPORT_VERSION: u32 = 2;
const MAX_HIDDEN: usize = 192;

/// Residual mode: the network predicts the reward directly or the residual over
/// the baseline snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualMode {
    Direct,
    Residual,
}

impl ResidualMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Residual => "residual",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "direct" => Ok(Self::Direct),
            "residual" => Ok(Self::Residual),
            other => Err(format!("unknown residual mode {other:?}")),
        }
    }
}

/// Per-action forgetting RLS used as the StrongSimple baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineRls {
    pub weights: Vec<[f64; LINEAR_DIM]>,
    pub inverse: Vec<[[f64; LINEAR_DIM]; LINEAR_DIM]>,
    pub updates: u64,
}

impl Default for BaselineRls {
    fn default() -> Self {
        Self::new()
    }
}

impl BaselineRls {
    pub fn new() -> Self {
        let mut inverse = vec![[[0.0; LINEAR_DIM]; LINEAR_DIM]; ACTIONS];
        for action in 0..ACTIONS {
            for row in 0..LINEAR_DIM {
                inverse[action][row][row] = 1.0;
            }
        }
        Self {
            weights: vec![[0.0; LINEAR_DIM]; ACTIONS],
            inverse,
            updates: 0,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.weights.len() != ACTIONS || self.inverse.len() != ACTIONS {
            return Err("baseline must hold one row per action".into());
        }
        for row in &self.weights {
            if row.iter().any(|value| !value.is_finite()) {
                return Err("baseline weights must be finite".into());
            }
        }
        for matrix in &self.inverse {
            for row in matrix {
                if row.iter().any(|value| !value.is_finite()) {
                    return Err("baseline inverse must be finite".into());
                }
            }
        }
        Ok(())
    }

    /// Baseline features: intercept plus the exogenous context slots.
    pub fn features(features: &[f64; FEATURES]) -> [f64; LINEAR_DIM] {
        let mut x = [0.0; LINEAR_DIM];
        x[0] = 1.0;
        x[1..].copy_from_slice(&features[..CONTEXT_DIM]);
        x
    }

    pub fn predict(&self, action: usize, x: &[f64; LINEAR_DIM]) -> f64 {
        let mut value = 0.0;
        for index in 0..LINEAR_DIM {
            value += self.weights[action][index] * x[index];
        }
        value
    }

    pub fn score(&self, features: &[f64; FEATURES]) -> [f64; ACTIONS] {
        let x = Self::features(features);
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            scores[action] = self.predict(action, &x).clamp(0.0, 1.0);
        }
        scores
    }

    pub fn update(&mut self, action: usize, x: &[f64; LINEAR_DIM], target: f64) {
        if action >= ACTIONS || !target.is_finite() {
            return;
        }
        let mut px = [0.0; LINEAR_DIM];
        for row in 0..LINEAR_DIM {
            let mut sum = 0.0;
            for col in 0..LINEAR_DIM {
                sum += self.inverse[action][row][col] * x[col];
            }
            px[row] = sum;
        }
        let mut denominator = BASELINE_FORGETTING;
        for index in 0..LINEAR_DIM {
            denominator += x[index] * px[index];
        }
        if !denominator.is_finite() || denominator <= 1e-9 {
            return;
        }
        let prediction = self.predict(action, x);
        let error = (target - prediction).clamp(-4.0, 4.0);
        let mut gain = [0.0; LINEAR_DIM];
        for index in 0..LINEAR_DIM {
            gain[index] = px[index] / denominator;
        }
        for index in 0..LINEAR_DIM {
            self.weights[action][index] += gain[index] * error;
        }
        for row in 0..LINEAR_DIM {
            for col in 0..LINEAR_DIM {
                self.inverse[action][row][col] = (self.inverse[action][row][col]
                    - px[row] * px[col] / denominator)
                    / BASELINE_FORGETTING;
            }
        }
        self.updates += 1;
        if self.updates.is_multiple_of(4096) {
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

/// Export payload for a residual policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaselineExport {
    pub weights: Vec<[f64; LINEAR_DIM]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse: Option<Vec<[[f64; LINEAR_DIM]; LINEAR_DIM]>>,
    #[serde(default)]
    pub updates: u64,
}

/// Versioned, self-describing model export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualExport {
    pub schema: String,
    pub schema_version: u32,
    pub kind: String,
    pub mode: String,
    pub hidden: usize,
    pub parameter_count: usize,
    pub parameters: Vec<f64>,
    pub baseline: BaselineExport,
    pub updates: u64,
    #[serde(default)]
    pub config_sha256: String,
}

/// A residual policy that can decide, learn, export and restore.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualPolicy {
    pub mode: ResidualMode,
    pub model: TinyMlp,
    pub baseline: BaselineRls,
    pub updates: u64,
    pub max_parameter_norm: f64,
}

impl ResidualPolicy {
    pub fn new(
        mode: ResidualMode,
        hidden: usize,
        seed: u64,
        learning_rate: f64,
        clip: f64,
    ) -> Result<Self, String> {
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err("residual hidden width must be in 1..=192".into());
        }
        let model = TinyMlp::with_config(
            hidden,
            seed,
            OptimizerConfig {
                learning_rate,
                global_clip_norm: clip,
                ..OptimizerConfig::default()
            },
        )?;
        let max_parameter_norm =
            model.to_vec().iter().map(|v| v * v).sum::<f64>().sqrt() * 4.0 + 1.0;
        Ok(Self {
            mode,
            model,
            baseline: BaselineRls::new(),
            updates: 0,
            max_parameter_norm,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        self.model.validate()?;
        self.baseline.validate()?;
        if !self.max_parameter_norm.is_finite() || self.max_parameter_norm <= 0.0 {
            return Err("max parameter norm must be positive and finite".into());
        }
        Ok(())
    }

    /// One-hot action index encoded in the feature vector.
    pub fn action_index(features: &[f64; FEATURES]) -> Result<usize, String> {
        let mut selected = None;
        for slot in ACTION_SLOT..FEATURES {
            let value = features[slot];
            if !value.is_finite() {
                return Err("action slot is not finite".into());
            }
            if value == 1.0 {
                if selected.is_some() {
                    return Err("action slot is not one-hot".into());
                }
                selected = Some(slot - ACTION_SLOT);
            } else if value != 0.0 {
                return Err("action slot is not one-hot".into());
            }
        }
        selected.ok_or_else(|| "action slot is empty".into())
    }

    /// Decision-time baseline snapshot, used as the residual reference.
    pub fn baseline_score(&self, features: &[f64; FEATURES]) -> [f64; ACTIONS] {
        self.baseline.score(features)
    }

    /// Score every registered action for one decision.
    pub fn score(&self, features: &[f64; FEATURES]) -> Result<[f64; ACTIONS], String> {
        let baseline = self.baseline.score(features);
        let predicted = self.model.predict(features)?;
        if !predicted.is_finite() {
            return Err("residual prediction is not finite".into());
        }
        let mut scores = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            scores[action] = match self.mode {
                ResidualMode::Residual => (baseline[action] + predicted).clamp(0.0, 1.0),
                ResidualMode::Direct => predicted.clamp(0.0, 1.0),
            };
        }
        Ok(scores)
    }

    /// Learn from delayed feedback using the decision-time baseline snapshot.
    pub fn update(
        &mut self,
        features: &[f64; FEATURES],
        reward: f64,
        baseline_at_decision: &[f64; ACTIONS],
    ) -> Result<UpdateOutcome, String> {
        if !reward.is_finite() {
            return Err("reward must be finite".into());
        }
        let action = Self::action_index(features)?;
        let target = match self.mode {
            ResidualMode::Residual => reward - baseline_at_decision[action],
            ResidualMode::Direct => reward,
        };
        let outcome = self.model.train_one(features, target, 1.0)?;
        if matches!(outcome, UpdateOutcome::Accepted { .. }) {
            self.updates += 1;
        }
        self.bound_parameters();
        if self.mode == ResidualMode::Residual {
            let x = BaselineRls::features(features);
            self.baseline.update(action, &x, reward);
        }
        Ok(outcome)
    }

    fn bound_parameters(&mut self) {
        let params = self.model.to_vec();
        let norm = params.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm.is_finite() && norm > self.max_parameter_norm {
            let scale = self.max_parameter_norm / norm;
            let bounded: Vec<f64> = params.iter().map(|v| v * scale).collect();
            let _ = self.model.load_vec(&bounded);
        }
    }

    fn digest_payload(&self) -> Result<String, String> {
        #[derive(Serialize)]
        struct Digest<'a> {
            mode: &'a str,
            hidden: usize,
            parameter_count: usize,
            parameters: &'a [f64],
            baseline_weights: &'a [[f64; LINEAR_DIM]],
            baseline_updates: u64,
            updates: u64,
        }
        canonical_json_string(&Digest {
            mode: self.mode.as_str(),
            hidden: self.model.hidden(),
            parameter_count: self.model.parameter_count(),
            parameters: &self.model.to_vec(),
            baseline_weights: &self.baseline.weights,
            baseline_updates: self.baseline.updates,
            updates: self.updates,
        })
    }

    /// Stable content digest of the policy (mode, weights, baseline, updates).
    pub fn config_sha256(&self) -> Result<String, String> {
        Ok(sha256_hex(self.digest_payload()?.as_bytes()))
    }

    pub fn to_export(&self) -> Result<ResidualExport, String> {
        self.validate()?;
        Ok(ResidualExport {
            schema: EXPORT_SCHEMA.into(),
            schema_version: EXPORT_VERSION,
            kind: "tiny_mlp_residual".into(),
            mode: self.mode.as_str().into(),
            hidden: self.model.hidden(),
            parameter_count: self.model.parameter_count(),
            parameters: self.model.to_vec(),
            baseline: BaselineExport {
                weights: self.baseline.weights.clone(),
                inverse: Some(self.baseline.inverse.clone()),
                updates: self.baseline.updates,
            },
            updates: self.updates,
            config_sha256: self.config_sha256()?,
        })
    }

    pub fn to_export_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(&self.to_export()?).map_err(|error| format!("export encode: {error}"))
    }

    pub fn from_export(export: &ResidualExport) -> Result<Self, String> {
        if export.schema != EXPORT_SCHEMA {
            return Err("not a residual model export".into());
        }
        if export.schema_version == 0 || export.schema_version > EXPORT_VERSION {
            return Err(format!(
                "unsupported residual export version {}",
                export.schema_version
            ));
        }
        if export.kind != "tiny_mlp_residual" {
            return Err("unexpected residual model kind".into());
        }
        let mode = ResidualMode::parse(&export.mode)?;
        if export.hidden == 0 || export.hidden > MAX_HIDDEN {
            return Err("invalid residual hidden width".into());
        }
        if export.parameters.len() != export.parameter_count {
            return Err("residual parameter count does not match the payload".into());
        }
        let mut model = TinyMlp::new(export.hidden, 0)?;
        if model.parameter_count() != export.parameter_count {
            return Err("residual parameter count does not match the architecture".into());
        }
        model.load_vec(&export.parameters)?;
        model.validate()?;
        let baseline = match &export.baseline.inverse {
            Some(inverse) => BaselineRls {
                weights: export.baseline.weights.clone(),
                inverse: inverse.clone(),
                updates: export.baseline.updates,
            },
            // Version 1 omitted the inverse: migrate with the identity prior.
            None => {
                let mut migrated = BaselineRls::new();
                migrated.weights = export.baseline.weights.clone();
                migrated.updates = export.baseline.updates;
                migrated
            }
        };
        let max_parameter_norm =
            model.to_vec().iter().map(|v| v * v).sum::<f64>().sqrt() * 4.0 + 1.0;
        let policy = Self {
            mode,
            model,
            baseline,
            updates: export.updates,
            max_parameter_norm,
        };
        policy.validate()?;
        if export.schema_version >= 2 && !export.config_sha256.is_empty() {
            let actual = policy.config_sha256()?;
            if actual != export.config_sha256 {
                return Err("residual config digest does not match the payload".into());
            }
        }
        Ok(policy)
    }

    /// Parse a versioned export or migrate a legacy `rillml-intelligence-model-v1`
    /// dump (`state` carries parameters and baseline weights, no inverse).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|error| format!("model is not JSON: {error}"))?;
        if value.get("schema").and_then(|item| item.as_str())
            == Some("rillml-intelligence-model-v1")
        {
            let state = value
                .get("state")
                .ok_or_else(|| "legacy model dump has no state".to_string())?;
            let export = ResidualExport {
                schema: EXPORT_SCHEMA.into(),
                schema_version: 1,
                kind: "tiny_mlp_residual".into(),
                mode: state
                    .get("mode")
                    .and_then(|item| item.as_str())
                    .unwrap_or("residual")
                    .into(),
                hidden: state
                    .get("hidden")
                    .and_then(|item| item.as_u64())
                    .ok_or_else(|| "legacy state has no hidden width".to_string())?
                    as usize,
                parameter_count: state
                    .get("parameter_count")
                    .and_then(|item| item.as_u64())
                    .ok_or_else(|| "legacy state has no parameter count".to_string())?
                    as usize,
                parameters: serde_json::from_value(
                    state
                        .get("parameters")
                        .cloned()
                        .ok_or_else(|| "legacy state has no parameters".to_string())?,
                )
                .map_err(|error| format!("legacy parameters: {error}"))?,
                baseline: BaselineExport {
                    weights: serde_json::from_value(
                        state
                            .get("baseline_weights")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                    .map_err(|error| format!("legacy baseline weights: {error}"))?,
                    inverse: None,
                    updates: 0,
                },
                updates: state
                    .get("updates")
                    .and_then(|item| item.as_u64())
                    .unwrap_or(0),
                config_sha256: String::new(),
            };
            return Self::from_export(&export);
        }
        let export: ResidualExport =
            serde_json::from_value(value).map_err(|error| format!("model fields: {error}"))?;
        Self::from_export(&export)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> ResidualPolicy {
        ResidualPolicy::new(ResidualMode::Residual, 40, 7, 0.1, 5.0).expect("policy")
    }

    fn features(action: usize) -> [f64; FEATURES] {
        let mut value = [0.0; FEATURES];
        for slot in 0..CONTEXT_DIM {
            value[slot] = (slot as f64) * 0.031;
        }
        value[ACTION_SLOT + action] = 1.0;
        value
    }

    #[test]
    fn export_round_trip_preserves_scores_and_digest() {
        let policy = policy();
        let export = policy.to_export().expect("export");
        let restored = ResidualPolicy::from_export(&export).expect("restore");
        let bytes = policy.to_export_bytes().unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let parsed: Vec<f64> = serde_json::from_value(value["parameters"].clone()).unwrap();
        let original = policy.model.to_vec();
        for (index, (left, right)) in parsed.iter().zip(original.iter()).enumerate() {
            if left.to_bits() != right.to_bits() {
                panic!("parameter {index}: parsed {left:?} original {right:?}");
            }
        }
        let from_bytes = ResidualPolicy::from_bytes(&bytes).expect("bytes");
        assert_eq!(
            policy.config_sha256().unwrap(),
            from_bytes.config_sha256().unwrap()
        );
        assert_eq!(
            policy.config_sha256().unwrap(),
            restored.config_sha256().unwrap()
        );
        for action in 0..ACTIONS {
            assert_eq!(
                policy.score(&features(action)).unwrap(),
                restored.score(&features(action)).unwrap()
            );
        }
    }

    #[test]
    fn version_one_export_migrates_with_an_identity_inverse() {
        let policy = policy();
        let mut export = policy.to_export().unwrap();
        export.schema_version = 1;
        export.config_sha256.clear();
        export.baseline.inverse = None;
        let restored = ResidualPolicy::from_export(&export).expect("migrate");
        assert_eq!(restored.baseline.weights, policy.baseline.weights);
        assert_eq!(restored.baseline.inverse, BaselineRls::new().inverse);
        assert_eq!(restored.updates, policy.updates);
    }

    #[test]
    fn invalid_payloads_are_rejected() {
        let policy = policy();
        let mut export = policy.to_export().unwrap();
        export.parameters[0] += 1.0;
        assert!(ResidualPolicy::from_export(&export).is_err());
        let mut export = policy.to_export().unwrap();
        export.mode = "other".into();
        assert!(ResidualPolicy::from_export(&export).is_err());
        let mut export = policy.to_export().unwrap();
        export.schema_version = 9;
        assert!(ResidualPolicy::from_export(&export).is_err());
    }

    #[test]
    fn update_uses_the_decision_snapshot() {
        let mut policy = policy();
        let decision = features(2);
        let snapshot = policy.baseline_score(&decision);
        let before = policy.baseline.weights.clone();
        policy.update(&decision, 0.9, &snapshot).expect("update");
        assert_ne!(before, policy.baseline.weights);
        assert_eq!(policy.updates, 1);
        assert!(policy.baseline.updates >= 1);
        assert_eq!(ResidualPolicy::action_index(&decision).unwrap(), 2);
        let mut ambiguous = decision;
        ambiguous[ACTION_SLOT] = 1.0;
        assert!(ResidualPolicy::action_index(&ambiguous).is_err());
    }
}
