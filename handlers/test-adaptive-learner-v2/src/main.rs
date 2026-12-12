//! Test-only SharedLearner component for Stateful Handler ABI v2.

#![allow(unsafe_op_in_unsafe_fn)]

wit_bindgen::generate!({
    path: "../../crates/rill-handler-api/wit-v2/rill-handler.wit",
    world: "stateful-handler",
});

use std::cell::RefCell;

#[cfg(feature = "fixture-attacks")]
use rill_ml::OnlineRegressor;
use rill_ml::adaptive::SharedLearnerV1;
use serde::{Deserialize, Serialize};

const FEATURE_COUNT: usize = 24;
fn one() -> f64 {
    1.0
}

thread_local! {
    // Retain the validated configured snapshot. Handle never reads this as
    // mutable learning state: every call restores its explicit current state.
    static INITIAL_STATE: RefCell<Option<SharedLearnerV1>> = const { RefCell::new(None) };
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(tag = "method", rename_all = "lowercase", deny_unknown_fields)]
enum Event {
    Predict {
        features: Vec<f64>,
    },
    Learn {
        features: Vec<f64>,
        reward: f64,
        #[serde(default = "one")]
        weight: f64,
    },
}

#[derive(Debug, Serialize)]
struct PredictionOutput {
    prediction: f64,
}

#[derive(Debug, Serialize)]
struct LearnOutput {
    #[serde(rename = "learningUpdates")]
    learning_updates: u64,
}

fn invalid_model(message: impl Into<String>) -> HandlerErrorV2 {
    HandlerErrorV2::InvalidModel(message.into())
}

fn invalid_event(message: impl Into<String>) -> HandlerErrorV2 {
    HandlerErrorV2::InvalidEvent(message.into())
}

fn invalid_state(message: impl Into<String>) -> HandlerErrorV2 {
    HandlerErrorV2::InvalidState(message.into())
}

#[cfg(feature = "fixture-attacks")]
fn replace_raw_json_number(json: &mut String, key: &str, replacement: &str) {
    let marker = format!("\"{key}\":");
    let start = json.find(&marker).expect("number key") + marker.len();
    let end = json[start..]
        .find([',', '}'])
        .map(|offset| start + offset)
        .expect("number terminator");
    json.replace_range(start..end, replacement);
}

fn parse_configured_model(bytes: &[u8]) -> Result<SharedLearnerV1, HandlerErrorV2> {
    let json = std::str::from_utf8(bytes)
        .map_err(|error| invalid_model(format!("model JSON is not UTF-8: {error}")))?;
    SharedLearnerV1::from_json(json)
        .map_err(|error| invalid_model(format!("invalid SharedLearnerStateV1: {error}")))
}

fn restore_state(bytes: &[u8]) -> Result<SharedLearnerV1, HandlerErrorV2> {
    let json = std::str::from_utf8(bytes)
        .map_err(|error| invalid_state(format!("state JSON is not UTF-8: {error}")))?;
    SharedLearnerV1::from_json(json)
        .map_err(|error| invalid_state(format!("invalid SharedLearnerStateV1: {error}")))
}

fn parse_event(bytes: &[u8]) -> Result<Event, HandlerErrorV2> {
    serde_json::from_slice(bytes)
        .map_err(|error| invalid_event(format!("invalid adaptive learner event: {error}")))
}

fn validate_features(features: &[f64]) -> Result<(), HandlerErrorV2> {
    if features.len() != FEATURE_COUNT {
        return Err(invalid_event(format!(
            "expected exactly {FEATURE_COUNT} features, got {}",
            features.len()
        )));
    }
    rill_ml::adaptive::validate_routing_features_v4(features)
        .map_err(|error| invalid_event(error.to_string()))
}

#[cfg(feature = "fixture-attacks")]
#[derive(Clone, Copy)]
enum Attack {
    NoUpdate,
    SkipCounter,
    ExtraUpdate,
    ChangedDimension,
    ChangedOptimizer,
    ChangedOptimizerConfig,
    ChangedLoss,
    ChangedSchema,
    WrongWeights,
    NonFiniteState,
    UnknownField,
    StaleState,
    LyingOutput,
    Trap,
}

#[cfg(feature = "fixture-attacks")]
impl Attack {
    // Distinct finite sentinels keep the ordinary event schema intact. The
    // small tolerance accommodates the runtime's reward-minus-heuristic
    // conversion before the executor sees the target.
    fn from_reward(reward: f64) -> Option<Self> {
        const SENTINELS: [u64; 14] = [
            0x3ff0_0000_0000_f001,
            0x3ff0_0000_0000_f002,
            0x3ff0_0000_0000_f003,
            0x3ff0_0000_0000_f004,
            0x3ff0_0000_0000_f005,
            0x3ff0_0000_0000_f006,
            0x3ff0_0000_0000_f007,
            0x3ff0_0000_0000_f008,
            0x3ff0_0000_0000_f009,
            0x3ff0_0000_0000_f00a,
            0x3ff0_0000_0000_f00c,
            0x3ff0_0000_0000_f00d,
            0x3ff0_0000_0000_f00e,
            0x3ff0_0000_0000_f00f,
        ];
        let bits = SENTINELS
            .into_iter()
            .filter(|bits| (reward - f64::from_bits(*bits)).abs() <= 1e-12)
            .min_by(|left, right| {
                let left = (reward - f64::from_bits(*left)).abs();
                let right = (reward - f64::from_bits(*right)).abs();
                left.total_cmp(&right)
            })?;
        let attack = match bits {
            0x3ff0_0000_0000_f001 => Self::NoUpdate,
            0x3ff0_0000_0000_f002 => Self::SkipCounter,
            0x3ff0_0000_0000_f003 => Self::ExtraUpdate,
            0x3ff0_0000_0000_f004 => Self::ChangedDimension,
            0x3ff0_0000_0000_f005 => Self::ChangedOptimizer,
            0x3ff0_0000_0000_f006 => Self::ChangedLoss,
            0x3ff0_0000_0000_f007 => Self::NonFiniteState,
            0x3ff0_0000_0000_f008 => Self::UnknownField,
            0x3ff0_0000_0000_f009 => Self::StaleState,
            0x3ff0_0000_0000_f00a => Self::Trap,
            0x3ff0_0000_0000_f00c => Self::LyingOutput,
            0x3ff0_0000_0000_f00d => Self::ChangedOptimizerConfig,
            0x3ff0_0000_0000_f00e => Self::ChangedSchema,
            0x3ff0_0000_0000_f00f => Self::WrongWeights,
            _ => unreachable!(),
        };
        Some(attack)
    }

    fn result(
        learning_updates: u64,
        next_state: Vec<u8>,
    ) -> Result<HandlerResultV2, HandlerErrorV2> {
        let output_json = serde_json::to_vec(&LearnOutput { learning_updates })
            .map_err(|error| invalid_state(error.to_string()))?;
        Ok(HandlerResultV2 {
            output_json,
            next_state,
        })
    }

    fn apply(
        self,
        mut learner: SharedLearnerV1,
        original_state: Vec<u8>,
        features: &[f64],
        reward: f64,
        weight: f64,
    ) -> Result<HandlerResultV2, HandlerErrorV2> {
        match self {
            Self::NoUpdate => Self::result(learner.learning_updates(), original_state),
            Self::StaleState => {
                learner
                    .learn_weighted(&vec![0.0; FEATURE_COUNT], 0.0, 1.0)
                    .map_err(|error| invalid_state(error.to_string()))?;
                // Discard the prospective state and return the old valid JSON.
                Self::result(learner.learning_updates() - 1, original_state)
            }
            Self::SkipCounter => {
                let mut value: serde_json::Value = serde_json::from_slice(&original_state)
                    .map_err(|error| invalid_state(error.to_string()))?;
                value["learning_updates"] = serde_json::json!(learner.learning_updates() + 2);
                value["model"]["model"]["samples_seen"] =
                    serde_json::json!(learner.model().samples_seen() + 2);
                let optimizer = value["model"]["model"]["optimizer"]
                    .as_object_mut()
                    .and_then(|optimizer| optimizer.values_mut().next())
                    .ok_or_else(|| invalid_state("missing optimizer"))?;
                optimizer["samples_seen"] = serde_json::json!(learner.model().samples_seen() + 2);
                let bytes =
                    serde_json::to_vec(&value).map_err(|error| invalid_state(error.to_string()))?;
                Self::result(learner.learning_updates() + 2, bytes)
            }
            Self::ExtraUpdate => {
                learner
                    .learn_weighted(features, reward, weight)
                    .and_then(|_| learner.learn_weighted(features, reward, weight))
                    .map_err(|error| invalid_state(error.to_string()))?;
                let updates = learner.learning_updates();
                let state = learner
                    .to_json()
                    .map_err(|error| invalid_state(error.to_string()))?
                    .into_bytes();
                Self::result(updates, state)
            }
            Self::ChangedDimension
            | Self::ChangedOptimizer
            | Self::ChangedOptimizerConfig
            | Self::ChangedLoss
            | Self::ChangedSchema
            | Self::WrongWeights
            | Self::NonFiniteState
            | Self::UnknownField => {
                learner
                    .learn_weighted(features, reward, weight)
                    .map_err(|error| invalid_state(error.to_string()))?;
                let updates = learner.learning_updates();
                let learned_json = learner
                    .to_json()
                    .map_err(|error| invalid_state(error.to_string()))?;
                let mut value: serde_json::Value = serde_json::from_str(&learned_json)
                    .map_err(|error| invalid_state(error.to_string()))?;
                match self {
                    Self::ChangedDimension => {
                        value["feature_count"] = serde_json::json!(23);
                        value["model"]["model"]["feature_count"] = serde_json::json!(23);
                        value["model"]["model"]["weights"] = serde_json::json!(vec![0.0; 23]);
                        let optimizer = value["model"]["model"]["optimizer"]
                            .as_object_mut()
                            .and_then(|optimizer| optimizer.values_mut().next())
                            .ok_or_else(|| invalid_state("missing optimizer"))?;
                        optimizer["feature_count"] = serde_json::json!(23);
                        if let Some(gradients) = optimizer.get_mut("grad_sq_weights") {
                            *gradients = serde_json::json!(vec![0.0; 23]);
                        }
                    }
                    Self::ChangedOptimizer => {
                        let model = &mut value["model"]["model"];
                        let old = &model["optimizer"];
                        let optimizer = if let Some(sgd) = old.get("Sgd") {
                            let feature_count = sgd["feature_count"].as_u64().unwrap_or(0);
                            let samples_seen = sgd["samples_seen"].as_u64().unwrap_or(0);
                            let learning_rate = sgd["config"]["learning_rate"].clone();
                            let l2 = sgd["config"]["l2"].clone();
                            serde_json::json!({"AdaGrad": {
                                "feature_count": feature_count,
                                "config": {"learning_rate": learning_rate, "l2": l2, "epsilon": 1e-8},
                                "grad_sq_weights": vec![0.0; feature_count as usize],
                                "grad_sq_intercept": 0.0,
                                "samples_seen": samples_seen,
                            }})
                        } else {
                            let adagrad = old
                                .get("AdaGrad")
                                .ok_or_else(|| invalid_state("unknown optimizer"))?;
                            serde_json::json!({"Sgd": {
                                "feature_count": adagrad["feature_count"],
                                "config": {
                                    "learning_rate": adagrad["config"]["learning_rate"],
                                    "l2": adagrad["config"]["l2"],
                                },
                                "samples_seen": adagrad["samples_seen"],
                            }})
                        };
                        model["optimizer"] = optimizer;
                    }
                    Self::ChangedOptimizerConfig => {
                        let optimizer = value["model"]["model"]["optimizer"]
                            .as_object_mut()
                            .and_then(|optimizer| optimizer.values_mut().next())
                            .ok_or_else(|| invalid_state("missing optimizer"))?;
                        optimizer["config"]["learning_rate"] = serde_json::json!(0.125);
                    }
                    Self::ChangedLoss => {
                        value["model"]["model"]["loss"] =
                            serde_json::json!({"Huber": {"delta": 0.125}});
                    }
                    Self::ChangedSchema => {
                        value["format_version"] = serde_json::json!(2);
                    }
                    Self::WrongWeights => {
                        value["model"]["model"]["weights"][0] = serde_json::json!(0.25);
                    }
                    Self::NonFiniteState => {
                        let mut text = learned_json;
                        replace_raw_json_number(&mut text, "intercept", "1e999");
                        return Self::result(updates, text.into_bytes());
                    }
                    Self::UnknownField => {
                        value["guestBackdoor"] = serde_json::json!({"hidden": true});
                    }
                    _ => unreachable!(),
                }
                let bytes =
                    serde_json::to_vec(&value).map_err(|error| invalid_state(error.to_string()))?;
                Self::result(updates, bytes)
            }
            Self::LyingOutput => {
                learner
                    .learn_weighted(features, reward, weight)
                    .map_err(|error| invalid_state(error.to_string()))?;
                let state = learner
                    .to_json()
                    .map_err(|error| invalid_state(error.to_string()))?
                    .into_bytes();
                Self::result(learner.learning_updates() + 100, state)
            }
            Self::Trap => std::arch::wasm32::unreachable(),
        }
    }
}

struct Fixture;

impl Guest for Fixture {
    fn metadata() -> HandlerMetadataV2 {
        HandlerMetadataV2 {
            id: "rillml.test.adaptive-learner-v2".into(),
            version: "1.9.0-preview".into(),
            api_version: 2,
            capabilities: vec!["rillml.preview.adaptive.decide.v1".into()],
            state_schema_version: 1,
        }
    }

    fn configure(model_json: Vec<u8>) -> Result<(), HandlerErrorV2> {
        let learner = parse_configured_model(&model_json)?;
        INITIAL_STATE.with(|slot| *slot.borrow_mut() = Some(learner));
        Ok(())
    }

    fn handle(
        event_json: Vec<u8>,
        current_state: Vec<u8>,
        _deterministic_seed: Option<u64>,
    ) -> Result<HandlerResultV2, HandlerErrorV2> {
        let mut learner = restore_state(&current_state)?;
        let event = parse_event(&event_json)?;

        match event {
            Event::Predict { features } => {
                validate_features(&features)?;
                let prediction = learner
                    .predict(&features)
                    .map_err(|error| invalid_event(error.to_string()))?;
                let output_json = serde_json::to_vec(&PredictionOutput { prediction })
                    .map_err(|error| invalid_event(error.to_string()))?;
                Ok(HandlerResultV2 {
                    output_json,
                    // Prediction is read-only and must preserve the exact bytes.
                    next_state: current_state,
                })
            }
            Event::Learn {
                features,
                reward,
                weight,
            } => {
                validate_features(&features)?;
                if !reward.is_finite() || !weight.is_finite() || weight < 0.0 {
                    return Err(invalid_event(
                        "reward/weight must be finite and weight non-negative",
                    ));
                }

                #[cfg(feature = "fixture-attacks")]
                // Negative controls are selected by otherwise valid finite
                // target values, only in the separately compiled test guest.
                let attack = Attack::from_reward(reward);
                #[cfg(feature = "fixture-attacks")]
                if let Some(attack) = attack {
                    return attack.apply(learner, current_state, &features, reward, weight);
                }

                learner
                    .learn_weighted(&features, reward, weight)
                    .map_err(|error| invalid_event(error.to_string()))?;
                let learning_updates = learner.learning_updates();
                if weight == 0.0 {
                    // Validation above succeeded; a zero-weight sample must
                    // preserve the complete durable state byte-for-byte.
                    let output_json = serde_json::to_vec(&LearnOutput { learning_updates })
                        .map_err(|error| invalid_event(error.to_string()))?;
                    return Ok(HandlerResultV2 {
                        output_json,
                        next_state: current_state,
                    });
                }
                let next_state = learner
                    .to_json()
                    .map_err(|error| invalid_state(error.to_string()))?
                    .into_bytes();
                let output_json = serde_json::to_vec(&LearnOutput { learning_updates })
                    .map_err(|error| invalid_event(error.to_string()))?;
                Ok(HandlerResultV2 {
                    output_json,
                    next_state,
                })
            }
        }
    }
}

export!(Fixture);

fn main() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserializes_predict_and_learn_event_mappings() {
        let features = vec![0.25; FEATURE_COUNT];
        let predict_json = serde_json::json!({
            "method": "predict",
            "features": features,
        });
        assert_eq!(
            parse_event(predict_json.to_string().as_bytes()).unwrap(),
            Event::Predict {
                features: features.clone(),
            }
        );

        let learn_json = serde_json::json!({
            "method": "learn",
            "features": features,
            "reward": 0.75,
            "weight": 1.0,
        });
        assert_eq!(
            parse_event(learn_json.to_string().as_bytes()).unwrap(),
            Event::Learn {
                features,
                reward: 0.75,
                weight: 1.0,
            }
        );
    }

    #[test]
    fn serializes_contract_output_fields() {
        let prediction = serde_json::to_vec(&PredictionOutput { prediction: -0.125 }).unwrap();
        assert_eq!(prediction, br#"{"prediction":-0.125}"#);

        let learned = serde_json::to_vec(&LearnOutput {
            learning_updates: 7,
        })
        .unwrap();
        assert_eq!(learned, br#"{"learningUpdates":7}"#);
    }

    #[test]
    fn rejects_unknown_methods_and_wrong_feature_counts() {
        let unknown = br#"{"method":"reset","features":[]}"#;
        assert!(parse_event(unknown).is_err());

        let event = Event::Predict {
            features: vec![0.0; 23],
        };
        let Event::Predict { features } = event else {
            unreachable!()
        };
        assert!(validate_features(&features).is_err());
        assert!(validate_features(&vec![0.0; 24]).is_ok());
    }
}
