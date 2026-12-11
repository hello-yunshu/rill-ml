//! Signed ABI2 component execution adapter for the shared learner.

use rill_ml::adaptive::SharedLearnerV1;
use serde_json::json;

use crate::{AdaptiveError, AdaptiveLearnerExecutorV1, StatefulHandlerV2, WasmStatefulHandlerV2};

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

impl AdaptiveLearnerExecutorV1 for WasmAdaptiveLearnerExecutorV1 {
    fn predict(&self, learner: &SharedLearnerV1, features: &[f64]) -> Result<f64, AdaptiveError> {
        let (output, next_state) =
            self.call(learner, json!({"method":"predict","features":features}))?;
        if next_state
            != learner
                .to_json()
                .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?
                .as_bytes()
        {
            return Err(AdaptiveError::new(
                "wasm_state_mutation",
                "predict changed state bytes",
                false,
            ));
        }
        output["prediction"]
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                AdaptiveError::new("wasm_invalid_output", "missing finite prediction", false)
            })
    }

    fn learn(
        &self,
        learner: &SharedLearnerV1,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<SharedLearnerV1, AdaptiveError> {
        let (_, next_state) = self.call(
            learner,
            json!({"method":"learn","features":features,"reward":target,"weight":weight}),
        )?;
        let json = std::str::from_utf8(&next_state)
            .map_err(|e| AdaptiveError::new("wasm_invalid_output", e.to_string(), false))?;
        SharedLearnerV1::from_json(json)
            .map_err(|e| AdaptiveError::new("wasm_invalid_state", e.to_string(), false))
    }
}
