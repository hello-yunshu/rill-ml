//! Test-only SharedLearner component for Stateful Handler ABI v2.

#![allow(unsafe_op_in_unsafe_fn)]

wit_bindgen::generate!({
    path: "../../crates/rill-handler-api/wit-v2/rill-handler.wit",
    world: "stateful-handler",
});

use std::cell::RefCell;

use rill_ml::adaptive::SharedLearnerV1;
use serde::{Deserialize, Serialize};

const FEATURE_COUNT: usize = 24;
fn one() -> f64 { 1.0 }

thread_local! {
    // Retain the validated configured snapshot. Handle never reads this as
    // mutable learning state: every call restores its explicit current state.
    static INITIAL_STATE: RefCell<Option<SharedLearnerV1>> = const { RefCell::new(None) };
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(tag = "method", rename_all = "lowercase", deny_unknown_fields)]
enum Event {
    Predict { features: Vec<f64> },
    Learn { features: Vec<f64>, reward: f64, #[serde(default = "one")] weight: f64 },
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
            Event::Learn { features, reward, weight } => {
                validate_features(&features)?;
                if !reward.is_finite() || !weight.is_finite() || weight < 0.0 {
                    return Err(invalid_event("reward/weight must be finite and weight non-negative"));
                }
                learner
                    .learn_weighted(&features, reward, weight)
                    .map_err(|error| invalid_event(error.to_string()))?;
                let learning_updates = learner.learning_updates();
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
