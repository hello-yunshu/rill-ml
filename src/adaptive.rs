//! Shared, feature-agnostic reward-regression state for native and WASM.
//!
//! This is a thin versioned envelope around [`LinearRegression`]. It contains
//! no routing, agent, vendor, or task semantics. Both the offline trainer and
//! the online runtime use the same learn, predict and validated-restore path.

use crate::error::{RillError, checked_increment};
use crate::loss::{HuberLoss, RegressionLoss};
use crate::models::{LinearRegression, LinearRegressionConfig};
use crate::optim::{AdaGradConfig, Optimizer, SgdConfig};
use crate::persistence::Snapshot;
use crate::traits::OnlineRegressor;

/// Preview shared-learner state envelope version.
pub const SHARED_LEARNER_STATE_VERSION: u32 = 1;
/// Largest supported dense feature vector in this lightweight profile.
pub const MAX_SHARED_FEATURES: usize = 128;

/// Serializable shared learner state. The nested Core snapshot retains the
/// optimizer and sample count required for exact continued learning.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct SharedLearnerStateV1 {
    pub format_version: u32,
    pub feature_count: u32,
    pub model: Snapshot<LinearRegression>,
    pub learning_updates: u64,
}

/// Validate the fixed public v4 24-dimensional feature identity, including
/// interaction terms and the eight-decimal cross-language rounding bound.
/// Hosts remain responsible for admission (cost/latency allowlists).
pub fn validate_routing_features_v4(features: &[f64]) -> Result<(), RillError> {
    if features.len() != 24
        || features
            .iter()
            .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
    {
        return Err(RillError::InvalidState(
            "expected 24 finite normalized features in [0,1]".to_owned(),
        ));
    }
    let (d, q, _cb, _lb, t, cw, lw) = (
        features[0],
        features[1],
        features[2],
        features[3],
        features[4],
        features[5],
        features[6],
    );
    let (a, s, c, l, r) = (
        features[7],
        features[8],
        features[9],
        features[10],
        features[11],
    );
    let expected = [
        d * a,
        t * s,
        cw * c,
        lw * l,
        q * a,
        a * r,
        t * a,
        t * s * r,
        d * r,
        q * s,
        d * s,
        a * a,
    ];
    for (index, expected) in expected.into_iter().enumerate() {
        if (features[12 + index] - expected).abs() > 1.01e-8 {
            return Err(RillError::InvalidState(format!(
                "interaction feature {} does not match routing-features-v4-24",
                12 + index
            )));
        }
    }
    Ok(())
}

/// Configuration used to construct a shared learner. This is not persisted
/// separately: the optimizer and loss configuration live inside the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedLearnerConfigV1 {
    pub learning_rate: f64,
    pub l2: f64,
    pub huber_delta: Option<f64>,
    pub adagrad: bool,
}

impl Default for SharedLearnerConfigV1 {
    fn default() -> Self {
        Self {
            learning_rate: 0.05,
            l2: 0.0,
            huber_delta: Some(1.0),
            adagrad: false,
        }
    }
}

/// One mutable learner shared by training, native inference and WASM guests.
#[derive(Debug, Clone)]
pub struct SharedLearnerV1 {
    state: SharedLearnerStateV1,
    model: LinearRegression,
}

#[cfg(feature = "serde")]
impl serde::Serialize for SharedLearnerV1 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.state.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SharedLearnerV1 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let state = SharedLearnerStateV1::deserialize(deserializer)?;
        Self::from_state(state).map_err(serde::de::Error::custom)
    }
}

impl SharedLearnerV1 {
    pub fn new(feature_count: usize, config: SharedLearnerConfigV1) -> Result<Self, RillError> {
        if feature_count == 0 || feature_count > MAX_SHARED_FEATURES {
            return Err(RillError::InvalidParameter {
                name: "feature_count",
                value: feature_count as f64,
            });
        }
        let optimizer = if config.adagrad {
            Optimizer::adagrad(
                feature_count,
                AdaGradConfig {
                    learning_rate: config.learning_rate,
                    l2: config.l2,
                    epsilon: 1e-8,
                },
            )?
        } else {
            Optimizer::sgd(
                feature_count,
                SgdConfig {
                    learning_rate: config.learning_rate,
                    l2: config.l2,
                },
            )?
        };
        let loss = match config.huber_delta {
            Some(delta) => RegressionLoss::Huber(HuberLoss::new(delta)?),
            None => RegressionLoss::SquaredError,
        };
        let model =
            LinearRegression::new(feature_count, LinearRegressionConfig { optimizer, loss })?;
        Ok(Self {
            state: SharedLearnerStateV1 {
                format_version: SHARED_LEARNER_STATE_VERSION,
                feature_count: feature_count as u32,
                model: Snapshot::new(model.clone()),
                learning_updates: 0,
            },
            model,
        })
    }

    /// Restore and validate an untrusted state before it can be activated.
    pub fn from_state(state: SharedLearnerStateV1) -> Result<Self, RillError> {
        if state.format_version != SHARED_LEARNER_STATE_VERSION {
            return Err(RillError::IncompatibleStateVersion {
                expected: SHARED_LEARNER_STATE_VERSION,
                actual: state.format_version,
            });
        }
        let feature_count = usize::try_from(state.feature_count)
            .map_err(|_| RillError::InvalidState("feature count does not fit usize".to_owned()))?;
        if feature_count == 0 || feature_count > MAX_SHARED_FEATURES {
            return Err(RillError::InvalidState(
                "shared learner feature count is outside 1..=128".to_owned(),
            ));
        }
        if state.learning_updates != state.model.model.samples_seen() {
            return Err(RillError::InvalidState(
                "learning update count differs from optimizer sample count".to_owned(),
            ));
        }
        let model = state.model.clone().into_validated_model()?;
        if model.feature_count() != feature_count {
            return Err(RillError::InvalidState(
                "shared learner feature count does not match model".to_owned(),
            ));
        }
        if model.samples_seen() != model.optimizer_samples_seen() {
            return Err(RillError::InvalidState(
                "model sample count differs from optimizer sample count".to_owned(),
            ));
        }
        Ok(Self { state, model })
    }

    pub fn feature_count(&self) -> usize {
        self.model.feature_count()
    }

    pub fn learning_updates(&self) -> u64 {
        self.state.learning_updates
    }

    pub fn predict(&self, features: &[f64]) -> Result<f64, RillError> {
        self.model.predict(features)
    }

    /// Apply exactly one observed selected-action outcome. A failed update
    /// leaves the caller's previous model untouched when the caller clones or
    /// builds a prospective learner before committing it.
    pub fn learn(&mut self, features: &[f64], reward: f64) -> Result<(), RillError> {
        self.learn_weighted(features, reward, 1.0)
    }

    /// Apply one positive-weight outcome exactly once. A zero weight only
    /// validates the sample and leaves the complete serialized state intact.
    /// Every error is rejected before this learner is mutated.
    pub fn learn_weighted(
        &mut self,
        features: &[f64],
        reward: f64,
        weight: f64,
    ) -> Result<(), RillError> {
        if self.state.learning_updates != self.model.samples_seen()
            || self.model.samples_seen() != self.model.optimizer_samples_seen()
        {
            return Err(RillError::InvalidState(
                "shared learner update, model, and optimizer counts differ".to_owned(),
            ));
        }
        crate::weighted::validate_weight(weight)?;
        if weight == 0.0 {
            // The model performs the same feature/target validation as a
            // positive update without touching weights or either counter.
            return self.model.learn_weighted(features, reward, weight);
        }

        let previous_samples = self.model.samples_seen();
        let mut next_model = self.model.clone();
        next_model.learn_weighted(features, reward, weight)?;
        let next_samples = next_model.samples_seen();
        let expected_samples = checked_increment(previous_samples, "linear regression sample")?;
        let next_learning_updates = checked_increment(
            self.state.learning_updates,
            "shared learner learning update",
        )?;
        if next_samples != expected_samples
            || next_model.optimizer_samples_seen() != next_samples
            || next_learning_updates != next_samples
        {
            return Err(RillError::InvalidState(
                "shared learner update did not advance exactly one sample".to_owned(),
            ));
        }

        self.model = next_model;
        self.state.learning_updates = next_learning_updates;
        self.state.model = Snapshot::new(self.model.clone());
        Ok(())
    }

    pub fn export_state(&self) -> SharedLearnerStateV1 {
        SharedLearnerStateV1 {
            format_version: SHARED_LEARNER_STATE_VERSION,
            feature_count: self.state.feature_count,
            model: Snapshot::new(self.model.clone()),
            learning_updates: self.state.learning_updates,
        }
    }

    pub fn model(&self) -> &LinearRegression {
        &self.model
    }

    pub fn to_json(&self) -> Result<String, RillError> {
        serde_json::to_string(&self.export_state())
            .map_err(|error| RillError::InvalidState(error.to_string()))
    }

    pub fn from_json(json: &str) -> Result<Self, RillError> {
        if json.len() > 256 * 1024 {
            return Err(RillError::InvalidState(
                "shared learner JSON exceeds 256 KiB".to_owned(),
            ));
        }
        let state: SharedLearnerStateV1 = serde_json::from_str(json)
            .map_err(|error| RillError::InvalidState(error.to_string()))?;
        Self::from_state(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_and_roundtrips_optimizer_state() {
        let mut learner = SharedLearnerV1::new(3, SharedLearnerConfigV1::default()).unwrap();
        for i in 0..100 {
            let x = [0.2, 0.4, 0.6];
            let target = 0.3 + 0.5 * x[0] - 0.2 * x[1] + 0.1 * (i as f64 % 2.0);
            learner.learn(&x, target).unwrap();
        }
        let restored = SharedLearnerV1::from_json(&learner.to_json().unwrap()).unwrap();
        assert_eq!(restored.learning_updates(), 100);
        // serde_json's default float parser may differ by one ULP; the shared
        // Native/WASM contract permits this explicitly declared tolerance.
        for (left, right) in restored
            .model()
            .weights()
            .iter()
            .zip(learner.model().weights())
        {
            assert!((left - right).abs() <= 1e-12);
        }
        assert!(
            (restored.predict(&[0.2, 0.4, 0.6]).unwrap()
                - learner.predict(&[0.2, 0.4, 0.6]).unwrap())
            .abs()
                <= 1e-12
        );
    }

    #[test]
    fn rejects_dimension_and_count_tampering() {
        let learner = SharedLearnerV1::new(2, SharedLearnerConfigV1::default()).unwrap();
        let mut state = learner.export_state();
        state.feature_count = 3;
        assert!(SharedLearnerV1::from_state(state).is_err());
        let mut state = learner.export_state();
        state.learning_updates = 1;
        assert!(SharedLearnerV1::from_state(state).is_err());
    }

    fn assert_serialized_state_unchanged(
        learner: &SharedLearnerV1,
        expected_json: &str,
        expected_updates: u64,
        expected_samples: u64,
    ) {
        assert_eq!(
            learner.to_json().unwrap().as_bytes(),
            expected_json.as_bytes()
        );
        assert_eq!(
            serde_json::to_vec(&learner.state).unwrap(),
            expected_json.as_bytes(),
            "cached learner snapshot bytes changed"
        );
        assert_eq!(learner.learning_updates(), expected_updates);
        assert_eq!(learner.model().samples_seen(), expected_samples);
    }

    #[test]
    fn h08_zero_weight_is_byte_identical_and_invalid_inputs_are_atomic() {
        for adagrad in [false, true] {
            let config = SharedLearnerConfigV1 {
                adagrad,
                ..SharedLearnerConfigV1::default()
            };
            let mut learner = SharedLearnerV1::new(1, config).unwrap();
            learner.learn_weighted(&[0.25], 4.0, 0.75).unwrap();

            let before_json = learner.to_json().unwrap();
            let before_updates = learner.learning_updates();
            let before_samples = learner.model().samples_seen();
            let mut control = learner.clone();

            for weight in [0.0, -0.0] {
                learner.learn_weighted(&[0.5], -2.0, weight).unwrap();
                assert_serialized_state_unchanged(
                    &learner,
                    &before_json,
                    before_updates,
                    before_samples,
                );
            }

            let invalid_cases = [
                (vec![0.5], 1.0, -1.0),
                (vec![0.5], 1.0, f64::NAN),
                (vec![0.5], 1.0, f64::INFINITY),
                (vec![0.5], 1.0, f64::NEG_INFINITY),
                (vec![f64::NAN], 1.0, 0.0),
                (vec![f64::INFINITY], 1.0, 0.0),
                (vec![], 1.0, 0.0),
                (vec![0.5, 1.0], 1.0, 0.0),
                (vec![0.5], f64::NAN, 0.0),
                (vec![0.5], f64::INFINITY, 0.0),
                (vec![0.5], f64::NEG_INFINITY, 0.0),
                (vec![0.5], f64::NAN, 1.0),
            ];
            for (features, target, weight) in invalid_cases {
                assert!(
                    learner.learn_weighted(&features, target, weight).is_err(),
                    "invalid sample unexpectedly accepted: {features:?}, {target}, {weight}"
                );
                assert_serialized_state_unchanged(
                    &learner,
                    &before_json,
                    before_updates,
                    before_samples,
                );
            }

            learner.learn_weighted(&[0.5], -2.0, 0.5).unwrap();
            assert_eq!(learner.learning_updates(), before_updates + 1);
            assert_eq!(learner.model().samples_seen(), before_samples + 1);
            let after_json = learner.to_json().unwrap();
            assert_ne!(after_json, before_json);
            let restored = SharedLearnerV1::from_json(&after_json).unwrap();
            assert_eq!(restored.learning_updates(), before_updates + 1);
            assert_eq!(restored.model().samples_seen(), before_samples + 1);

            control.learn_weighted(&[0.5], -2.0, 0.5).unwrap();
            assert_eq!(learner.to_json().unwrap(), control.to_json().unwrap());
            assert_eq!(
                serde_json::to_vec(&learner.state).unwrap(),
                serde_json::to_vec(&control.state).unwrap()
            );
        }
    }

    fn json_with_counts(
        learner: &SharedLearnerV1,
        model_samples: u64,
        optimizer_samples: u64,
        learning_updates: u64,
    ) -> String {
        let mut state: serde_json::Value =
            serde_json::from_str(&learner.to_json().unwrap()).unwrap();
        state["learning_updates"] = serde_json::json!(learning_updates);
        let model = &mut state["model"]["model"];
        model["samples_seen"] = serde_json::json!(model_samples);
        let optimizer = model["optimizer"]
            .as_object_mut()
            .unwrap()
            .values_mut()
            .next()
            .unwrap();
        optimizer["samples_seen"] = serde_json::json!(optimizer_samples);
        state.to_string()
    }

    #[test]
    fn h08_overflow_and_numeric_failures_leave_state_byte_identical() {
        for adagrad in [false, true] {
            let config = SharedLearnerConfigV1 {
                huber_delta: None,
                adagrad,
                ..SharedLearnerConfigV1::default()
            };
            let mut learner = SharedLearnerV1::new(1, config).unwrap();
            learner.learn_weighted(&[0.5], 1.0, 0.25).unwrap();

            let overflow_json = json_with_counts(&learner, u64::MAX, u64::MAX, u64::MAX);
            let mut learner = SharedLearnerV1::from_json(&overflow_json).unwrap();
            let before_json = learner.to_json().unwrap();
            learner.learn_weighted(&[0.5], 1.0, 0.0).unwrap();
            assert_serialized_state_unchanged(&learner, &before_json, u64::MAX, u64::MAX);
            assert!(learner.learn_weighted(&[0.5], 1.0, 1.0).is_err());
            assert_serialized_state_unchanged(&learner, &before_json, u64::MAX, u64::MAX);

            let mut learner = SharedLearnerV1::new(1, config).unwrap();
            learner.learn_weighted(&[0.5], 1.0, 0.25).unwrap();
            let before_json = learner.to_json().unwrap();
            let before_updates = learner.learning_updates();
            let before_samples = learner.model().samples_seen();
            for (features, target, weight) in [
                (vec![f64::MAX], f64::MAX, 1.0),
                (vec![0.5], f64::MAX, f64::MAX),
            ] {
                assert!(learner.learn_weighted(&features, target, weight).is_err());
                assert_serialized_state_unchanged(
                    &learner,
                    &before_json,
                    before_updates,
                    before_samples,
                );
            }

            let optimizer_mismatch =
                json_with_counts(&learner, before_samples, before_samples - 1, before_updates);
            assert!(SharedLearnerV1::from_json(&optimizer_mismatch).is_err());

            learner.state.learning_updates += 1;
            let invalid_before_json = learner.to_json().unwrap();
            let invalid_before_updates = learner.learning_updates();
            assert!(learner.learn_weighted(&[0.5], 2.0, 1.0).is_err());
            assert_serialized_state_unchanged(
                &learner,
                &invalid_before_json,
                invalid_before_updates,
                before_samples,
            );
        }
    }

    #[test]
    fn h08_optimizer_overflow_leaves_shared_state_unchanged() {
        let config = SharedLearnerConfigV1 {
            learning_rate: f64::MAX,
            huber_delta: None,
            adagrad: false,
            ..SharedLearnerConfigV1::default()
        };
        let mut learner = SharedLearnerV1::new(1, config).unwrap();
        learner.learn_weighted(&[0.0], 1.0, 1.0).unwrap();
        assert!(learner.model().intercept().is_finite());

        let before_json = learner.to_json().unwrap();
        let before_updates = learner.learning_updates();
        let before_samples = learner.model().samples_seen();
        assert!(learner.learn_weighted(&[0.0], 1.0, 1.0).is_err());
        assert_serialized_state_unchanged(&learner, &before_json, before_updates, before_samples);
    }
}
