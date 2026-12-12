//! Signed ABI2 component execution adapter for the shared learner.

use rill_ml::adaptive::SharedLearnerV1;
use rill_ml::traits::OnlineRegressor;
use serde_json::{Value, json};

use crate::{AdaptiveError, AdaptiveLearnerExecutorV1, StatefulHandlerV2, WasmStatefulHandlerV2};

/// WASM and Native use the same Rust arithmetic, but JSON round-trips and
/// libm implementations may differ by a few ULPs. Comparisons therefore use
/// `1e-12 + 1e-12 * |expected|` for learned floats. Counts, dimensions,
/// format versions and all optimizer/loss configuration remain exact.
const NUMERIC_ABS_TOLERANCE: f64 = 1e-12;
const NUMERIC_REL_TOLERANCE: f64 = 1e-12;

#[derive(Debug)]
pub struct WasmAdaptiveLearnerExecutorV1 {
    handler: WasmStatefulHandlerV2,
}

impl WasmAdaptiveLearnerExecutorV1 {
    pub fn new(handler: WasmStatefulHandlerV2) -> Self {
        Self { handler }
    }

    fn call(
        &self,
        learner: &SharedLearnerV1,
        event: serde_json::Value,
    ) -> Result<(serde_json::Value, Vec<u8>), AdaptiveError> {
        let state = learner
            .to_json()
            .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?;
        let event = serde_json::to_vec(&event)
            .map_err(|e| AdaptiveError::new("invalid_event", e.to_string(), false))?;
        let result = self
            .handler
            .handle(&event, state.as_bytes(), None)
            .map_err(|e| {
                AdaptiveError::new(
                    "wasm_learner_failed",
                    e.to_string(),
                    e.kind() == crate::StatefulHandlerErrorKindV2::Timeout,
                )
            })?;
        Ok((result.output, result.next_state))
    }
}

fn invalid_state(message: impl Into<String>) -> AdaptiveError {
    AdaptiveError::new("wasm_invalid_state", message.into(), false)
}

fn canonical_state(learner: &SharedLearnerV1) -> Result<(String, Value), AdaptiveError> {
    let json = learner
        .to_json()
        .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?;
    let value = serde_json::from_str(&json)
        .map_err(|e| invalid_state(format!("cannot serialize canonical state: {e}")))?;
    Ok((json, value))
}

fn model_object(state: &Value) -> Option<&Value> {
    state.get("model")?.get("model")
}

fn optimizer_object(state: &Value) -> Option<(&str, &Value)> {
    let optimizer = model_object(state)?.get("optimizer")?;
    let object = optimizer.as_object()?;
    if object.len() != 1 {
        return None;
    }
    let (variant, body) = object.iter().next()?;
    Some((variant.as_str(), body))
}

fn optimizer_samples(state: &Value) -> Option<u64> {
    optimizer_object(state)?.1.get("samples_seen")?.as_u64()
}

/// Reject unknown or defaulted/missing fields that typed serde restoration
/// might otherwise silently ignore. Object order and number representation
/// remain non-semantic; this checks the complete schema shape recursively.
fn same_json_shape(raw: &Value, restored: &Value, path: &str) -> Result<(), AdaptiveError> {
    match (raw, restored) {
        (Value::Object(raw), Value::Object(restored)) => {
            if raw.len() != restored.len()
                || raw.keys().any(|key| !restored.contains_key(key))
                || restored.keys().any(|key| !raw.contains_key(key))
            {
                return Err(invalid_state(format!(
                    "returned state fields differ from the strict SharedLearner schema at {path}"
                )));
            }
            for (key, raw_value) in raw {
                let next_path = format!("{path}.{key}");
                same_json_shape(
                    raw_value,
                    restored.get(key).expect("key checked above"),
                    &next_path,
                )?;
            }
        }
        (Value::Array(raw), Value::Array(restored)) => {
            if raw.len() != restored.len() {
                return Err(invalid_state(format!(
                    "returned state array length differs at {path}"
                )));
            }
            for (index, (raw_value, restored_value)) in raw.iter().zip(restored).enumerate() {
                same_json_shape(raw_value, restored_value, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn require_same_json(
    original: &Value,
    returned: &Value,
    pointer: &str,
) -> Result<(), AdaptiveError> {
    if original.pointer(pointer) != returned.pointer(pointer) {
        return Err(AdaptiveError::new(
            "wasm_config_mismatch",
            format!("WASM learner changed immutable state identity at {pointer}"),
            false,
        ));
    }
    Ok(())
}

fn validate_unchanged_configuration(
    original: &Value,
    returned: &Value,
) -> Result<(), AdaptiveError> {
    for pointer in [
        "/format_version",
        "/feature_count",
        "/model/format_version",
        "/model/model/feature_count",
        "/model/model/loss",
    ] {
        require_same_json(original, returned, pointer)?;
    }

    let (original_variant, original_optimizer) = optimizer_object(original)
        .ok_or_else(|| invalid_state("original optimizer shape is invalid"))?;
    let (returned_variant, returned_optimizer) = optimizer_object(returned)
        .ok_or_else(|| invalid_state("returned optimizer shape is invalid"))?;
    if original_variant != returned_variant {
        return Err(AdaptiveError::new(
            "wasm_config_mismatch",
            format!(
                "WASM learner changed optimizer type from {original_variant} to {returned_variant}"
            ),
            false,
        ));
    }
    for field in ["feature_count", "config"] {
        if original_optimizer.get(field) != returned_optimizer.get(field) {
            return Err(AdaptiveError::new(
                "wasm_config_mismatch",
                format!("WASM learner changed optimizer {field}"),
                false,
            ));
        }
    }
    Ok(())
}

fn float_matches(expected: f64, actual: f64) -> bool {
    if !expected.is_finite() || !actual.is_finite() {
        return false;
    }
    let tolerance = NUMERIC_ABS_TOLERANCE + NUMERIC_REL_TOLERANCE * expected.abs().max(1.0);
    (expected - actual).abs() <= tolerance
}

/// Compare every learned float to the Native reference. Counter and schema
/// integers are exact; all other numbers are model/optimizer parameters.
fn validate_native_numeric_equivalence(
    expected: &Value,
    actual: &Value,
    key: &str,
    path: &str,
) -> Result<(), AdaptiveError> {
    match (expected, actual) {
        (Value::Object(expected), Value::Object(actual)) => {
            if expected.len() != actual.len()
                || expected.keys().any(|field| !actual.contains_key(field))
            {
                return Err(invalid_state(format!(
                    "Native/WASM state schema differs at {path}"
                )));
            }
            for (field, expected_value) in expected {
                validate_native_numeric_equivalence(
                    expected_value,
                    actual.get(field).expect("key checked above"),
                    field,
                    &format!("{path}.{field}"),
                )?;
            }
        }
        (Value::Array(expected), Value::Array(actual)) => {
            if expected.len() != actual.len() {
                return Err(AdaptiveError::new(
                    "wasm_dimension_mismatch",
                    format!("Native/WASM array length differs at {path}"),
                    false,
                ));
            }
            for (index, (expected_value, actual_value)) in expected.iter().zip(actual).enumerate() {
                validate_native_numeric_equivalence(
                    expected_value,
                    actual_value,
                    key,
                    &format!("{path}[{index}]"),
                )?;
            }
        }
        (Value::Number(expected), Value::Number(actual)) => {
            if matches!(
                key,
                "samples_seen" | "learning_updates" | "feature_count" | "format_version"
            ) {
                if expected.as_u64() != actual.as_u64() {
                    return Err(AdaptiveError::new(
                        "wasm_count_mismatch",
                        format!("WASM learner counter/schema mismatch at {path}"),
                        false,
                    ));
                }
                return Ok(());
            }
            let expected = expected.as_f64().unwrap_or(f64::NAN);
            let actual = actual.as_f64().unwrap_or(f64::NAN);
            if !float_matches(expected, actual) {
                return Err(AdaptiveError::new(
                    "wasm_numeric_mismatch",
                    format!(
                        "WASM learner state differs from Native at {path}: {actual} vs {expected}"
                    ),
                    false,
                ));
            }
        }
        _ if expected == actual => {}
        _ => {
            return Err(AdaptiveError::new(
                "wasm_state_mismatch",
                format!("WASM learner state type/value differs at {path}"),
                false,
            ));
        }
    }
    Ok(())
}

fn validate_learn_output(output: &Value, expected_updates: u64) -> Result<(), AdaptiveError> {
    if output
        .as_object()
        .is_none_or(|object| object.len() != 1 || !object.contains_key("learningUpdates"))
    {
        return Err(AdaptiveError::new(
            "wasm_invalid_output",
            "learn output must contain exactly learningUpdates",
            false,
        ));
    }
    let reported = output
        .get("learningUpdates")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            AdaptiveError::new(
                "wasm_invalid_output",
                "learn output is missing unsigned learningUpdates",
                false,
            )
        })?;
    if reported != expected_updates {
        return Err(AdaptiveError::new(
            "wasm_count_mismatch",
            format!(
                "guest reported learningUpdates={reported}, validated state has {expected_updates}"
            ),
            false,
        ));
    }
    Ok(())
}

impl AdaptiveLearnerExecutorV1 for WasmAdaptiveLearnerExecutorV1 {
    fn predict(&self, learner: &SharedLearnerV1, features: &[f64]) -> Result<f64, AdaptiveError> {
        // Validate dimensions/features and obtain the independent Native
        // reference before executing the guest.
        let expected_prediction = learner
            .predict(features)
            .map_err(|e| AdaptiveError::new("prediction_failed", e.to_string(), false))?;
        let original_state = learner
            .to_json()
            .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?;
        let (output, next_state) =
            self.call(learner, json!({"method":"predict","features":features}))?;
        if next_state != original_state.as_bytes() {
            return Err(AdaptiveError::new(
                "wasm_state_mutation",
                "predict changed state bytes",
                false,
            ));
        }
        if output
            .as_object()
            .is_none_or(|object| object.len() != 1 || !object.contains_key("prediction"))
        {
            return Err(AdaptiveError::new(
                "wasm_invalid_output",
                "predict output must contain exactly prediction",
                false,
            ));
        }
        let prediction = output["prediction"]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                AdaptiveError::new("wasm_invalid_output", "missing finite prediction", false)
            })?;
        if !float_matches(expected_prediction, prediction) {
            return Err(AdaptiveError::new(
                "wasm_prediction_mismatch",
                format!("WASM prediction {prediction} differs from Native {expected_prediction}"),
                false,
            ));
        }
        Ok(prediction)
    }

    fn learn(
        &self,
        learner: &SharedLearnerV1,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<SharedLearnerV1, AdaptiveError> {
        let (_, original_value) = canonical_state(learner)?;

        // Compute the required postcondition before the call. This also
        // rejects invalid samples without invoking or committing anything.
        let mut native = learner.clone();
        native
            .learn_weighted(features, target, weight)
            .map_err(|e| AdaptiveError::new("learner_rejected", e.to_string(), false))?;
        let (_, native_value) = canonical_state(&native)?;

        let (output, next_state) = self.call(
            learner,
            json!({"method":"learn","features":features,"reward":target,"weight":weight}),
        )?;
        let json = std::str::from_utf8(&next_state)
            .map_err(|e| AdaptiveError::new("wasm_invalid_state", e.to_string(), false))?;
        let returned_value: Value = serde_json::from_str(json)
            .map_err(|e| invalid_state(format!("invalid returned JSON: {e}")))?;
        let learned = SharedLearnerV1::from_json(json)
            .map_err(|e| AdaptiveError::new("wasm_invalid_state", e.to_string(), false))?;
        let (_, learned_value) = canonical_state(&learned)?;

        // Unlike ordinary serde derivation, this rejects unknown fields in
        // nested optimizer/loss objects as well as missing defaulted fields.
        same_json_shape(&returned_value, &learned_value, "$")?;
        validate_unchanged_configuration(&original_value, &learned_value)?;

        let expected_updates = native.learning_updates();
        let expected_samples = native.model().samples_seen();
        let actual_updates = learned.learning_updates();
        let actual_samples = learned.model().samples_seen();
        let actual_optimizer_samples = optimizer_samples(&learned_value)
            .ok_or_else(|| invalid_state("returned optimizer sample count is missing"))?;
        if actual_updates != expected_updates
            || actual_samples != expected_samples
            || actual_optimizer_samples != expected_samples
        {
            return Err(AdaptiveError::new(
                "wasm_count_mismatch",
                format!(
                    "WASM counts updates={actual_updates}, samples={actual_samples}, optimizer={actual_optimizer_samples}; expected updates={expected_updates}, samples={expected_samples}",
                ),
                false,
            ));
        }

        if weight == 0.0 {
            // Zero weight is a validated no-op over the complete state, not
            // merely a state with unchanged weights and bumped counters.
            if next_state
                != learner
                    .to_json()
                    .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?
                    .as_bytes()
            {
                return Err(AdaptiveError::new(
                    "wasm_zero_weight_mutation",
                    "zero-weight learn did not preserve the original state bytes",
                    false,
                ));
            }
            if learned_value != original_value {
                return Err(AdaptiveError::new(
                    "wasm_zero_weight_mutation",
                    "zero-weight learn changed semantic learner state",
                    false,
                ));
            }
        } else {
            validate_native_numeric_equivalence(&native_value, &learned_value, "", "$")?;
        }
        validate_learn_output(&output, expected_updates)?;
        if weight == 0.0 {
            // Preserve the caller's exact in-memory floats as well as its
            // serialized bytes; restoration may reformat the same f64 via
            // serde_json and is not the state to commit for a no-op.
            return Ok(learner.clone());
        }
        Ok(learned)
    }
}
