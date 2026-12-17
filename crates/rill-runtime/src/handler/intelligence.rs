//! Explicit opt-in stateful intelligence handler.
//!
//! This adapter is the production bridge between the research policy in
//! `rill-intelligence` and the preview IPC v3 runtime. It is deliberately
//! opt-in: construction requires `enabled = true` **and** the SHA-256 digest of
//! the serialized policy, so a corrupted or substituted model cannot be loaded
//! silently. Signature verification remains the job of the protected model-pack
//! flow (`rill_runtime::TrustStore`); this adapter verifies the digest it was
//! pinned to.
//!
//! Decision, delayed feedback, duplicate/out-of-order rejection, persistence,
//! restart, migration and rollback are owned by
//! [`StatefulRuntimeEngineV3`](crate::StatefulRuntimeEngineV3). The handler only
//! proposes the next state and returns an explanation.

use rill_handler_api::v2::HANDLER_API_VERSION;
use rill_intelligence::bandit::{BanditConfig, DiscountedLinUcb};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::stateful::{
    StatefulHandlerErrorKindV2, StatefulHandlerErrorV2, StatefulHandlerMetadataV2,
    StatefulHandlerResultV2, StatefulHandlerV2,
};

/// Capability names exposed by the intelligence handler.
pub const INTELLIGENCE_CAPABILITIES: [&str; 2] = ["decide", "feedback"];
/// Stable handler id reported in the handshake.
pub const INTELLIGENCE_HANDLER_ID: &str = "rillml.intelligence.discounted-linucb";
/// State schema version written by this handler.
pub const INTELLIGENCE_STATE_SCHEMA_VERSION: u32 = 1;
/// Discovery bonus applied to the discounted LinUCB uncertainty scale.
pub const INTELLIGENCE_EXPLORATION_BONUS: f64 = 0.5;
/// Context features required by the research policy.
pub const INTELLIGENCE_CONTEXT_FEATURES: usize = 24;
const MAX_STATE_BYTES: usize = 262_144;
const MAX_ACTIONS: usize = 32;
const MAX_ACTION_FEATURES: usize = 32;

/// Opt-in configuration for [`IntelligenceHandler`].
#[derive(Debug, Clone)]
pub struct IntelligenceConfig {
    /// Must be `true`; a default runtime never loads this handler.
    pub enabled: bool,
    /// SHA-256 of the serialized policy bytes. Mismatch is rejected.
    pub expected_model_sha256: String,
    /// Serialized [`DiscountedLinUcb`] policy.
    pub model: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HandlerState {
    schema_version: u32,
    policy: DiscountedLinUcb,
    updates: u64,
    last_now_ms: u64,
}

/// Stateful intelligence handler.
#[derive(Debug, Clone)]
pub struct IntelligenceHandler {
    metadata: StatefulHandlerMetadataV2,
    model_sha256: String,
    /// State bytes for a fresh policy, derived from the loaded model.
    initial_state: Vec<u8>,
}

fn error(kind: StatefulHandlerErrorKindV2, detail: impl Into<String>) -> StatefulHandlerErrorV2 {
    StatefulHandlerErrorV2::with_detail(kind, detail)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn finite_features(value: &Value, label: &str) -> Result<Vec<f64>, StatefulHandlerErrorV2> {
    let array = value.as_array().ok_or_else(|| {
        error(
            StatefulHandlerErrorKindV2::InvalidEvent,
            format!("{label} is not an array"),
        )
    })?;
    if array.is_empty() || array.len() > MAX_ACTION_FEATURES {
        return Err(error(
            StatefulHandlerErrorKindV2::InvalidEvent,
            format!("{label} has an invalid length"),
        ));
    }
    let mut features = Vec::with_capacity(array.len());
    for item in array {
        let value = item.as_f64().ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                format!("{label} is not numeric"),
            )
        })?;
        if !value.is_finite() {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                format!("{label} contains a non-finite value"),
            ));
        }
        features.push(value);
    }
    Ok(features)
}

struct Action {
    id: String,
    features: Vec<f64>,
}

fn parse_actions(context: &Value) -> Result<Vec<Action>, StatefulHandlerErrorV2> {
    let actions = context
        .get("actions")
        .or_else(|| context.get("arms"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "context.actions missing",
            )
        })?;
    if actions.is_empty() || actions.len() > MAX_ACTIONS {
        return Err(error(
            StatefulHandlerErrorKindV2::InvalidEvent,
            "context.actions has an invalid length",
        ));
    }
    let mut parsed = Vec::with_capacity(actions.len());
    let mut seen = std::collections::BTreeSet::new();
    for action in actions {
        let id = action.get("id").and_then(Value::as_str).ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "action id missing",
            )
        })?;
        if id.is_empty() || id.len() > 96 || !seen.insert(id.to_string()) {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "action id is invalid or duplicated",
            ));
        }
        let features = finite_features(
            action.get("features").ok_or_else(|| {
                error(
                    StatefulHandlerErrorKindV2::InvalidEvent,
                    "action features missing",
                )
            })?,
            "action features",
        )?;
        if features.len() != INTELLIGENCE_CONTEXT_FEATURES {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "action features must match the 24-feature schema",
            ));
        }
        parsed.push(Action {
            id: id.to_string(),
            features,
        });
    }
    Ok(parsed)
}

impl IntelligenceHandler {
    /// Build the handler from an opt-in configuration.
    ///
    /// Fails closed on: opt-in disabled, malformed digest, digest mismatch or a
    /// policy that does not validate.
    pub fn load(config: IntelligenceConfig) -> Result<Self, StatefulHandlerErrorV2> {
        if !config.enabled {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidModel,
                "intelligence handler requires explicit opt-in",
            ));
        }
        let expected = config.expected_model_sha256.trim().to_ascii_lowercase();
        if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidModel,
                "a pinned model SHA-256 is required",
            ));
        }
        let actual = sha256_hex(&config.model);
        if actual != expected {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidModel,
                "model digest does not match the pinned digest",
            ));
        }
        let policy: DiscountedLinUcb = serde_json::from_slice(&config.model).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidModel,
                "model is not a policy",
            )
        })?;
        policy
            .validate()
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidModel, detail))?;
        let initial_state = serde_json::to_vec(&HandlerState {
            schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
            policy: policy.clone(),
            updates: 0,
            last_now_ms: 0,
        })
        .map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state encoding failed",
            )
        })?;
        Ok(Self {
            metadata: StatefulHandlerMetadataV2 {
                id: INTELLIGENCE_HANDLER_ID.into(),
                version: "1.0.0".into(),
                api_version: HANDLER_API_VERSION,
                capabilities: INTELLIGENCE_CAPABILITIES
                    .iter()
                    .map(|c| (*c).to_string())
                    .collect(),
                state_schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
            },
            model_sha256: actual,
            initial_state,
        })
    }

    /// Convenience constructor for a fresh policy under the same opt-in rules.
    pub fn fresh(enabled: bool, config: BanditConfig) -> Result<Self, StatefulHandlerErrorV2> {
        let policy = DiscountedLinUcb::new(config)
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidModel, detail))?;
        let model = serde_json::to_vec(&policy).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidModel,
                "policy encoding failed",
            )
        })?;
        Self::load(IntelligenceConfig {
            enabled,
            expected_model_sha256: sha256_hex(&model),
            model,
        })
    }

    /// Pinned model digest, exposed for the IPC handshake/explanation.
    pub fn model_sha256(&self) -> &str {
        &self.model_sha256
    }

    /// State bytes for a fresh policy derived from the pinned model.
    pub fn initial_state(&self) -> Vec<u8> {
        self.initial_state.clone()
    }

    fn encode(
        &self,
        policy: &DiscountedLinUcb,
        updates: u64,
        last_now_ms: u64,
    ) -> Result<Vec<u8>, StatefulHandlerErrorV2> {
        // `canonical_json` validates every matrix and clock first.
        let canonical = policy
            .canonical_json_string()
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?;
        let state = HandlerState {
            schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
            policy: policy.clone(),
            updates,
            last_now_ms,
        };
        let mut value = serde_json::to_value(&state).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state encoding failed",
            )
        })?;
        value["policyCanonicalSha256"] = Value::String(sha256_hex(canonical.as_bytes()));
        let bytes = serde_json::to_vec(&value).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state encoding failed",
            )
        })?;
        if bytes.len() > MAX_STATE_BYTES {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state exceeds the handler limit",
            ));
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<(DiscountedLinUcb, u64, u64), StatefulHandlerErrorV2> {
        if bytes.is_empty() || bytes.len() > MAX_STATE_BYTES {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state is empty or too large",
            ));
        }
        let value: Value = serde_json::from_slice(bytes).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state is not JSON",
            )
        })?;
        let version = value
            .get("schemaVersion")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if version != u64::from(INTELLIGENCE_STATE_SCHEMA_VERSION) {
            return Err(error(
                StatefulHandlerErrorKindV2::IncompatibleVersion,
                "state schema version is not supported",
            ));
        }
        let state: HandlerState = serde_json::from_value(value).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state is malformed",
            )
        })?;
        state
            .policy
            .validate()
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?;
        Ok((state.policy, state.updates, state.last_now_ms))
    }

    fn decide(
        &self,
        policy: &DiscountedLinUcb,
        context: &Value,
        now_ms: u64,
    ) -> Result<Value, StatefulHandlerErrorV2> {
        let actions = parse_actions(context)?;
        let mut best: Option<(String, f64)> = None;
        let mut scores = Vec::with_capacity(actions.len());
        for action in &actions {
            let prediction = policy
                .predict_at(&action.features, now_ms)
                .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidEvent, detail))?;
            let score = prediction.mean + INTELLIGENCE_EXPLORATION_BONUS * prediction.sigma;
            if !score.is_finite() {
                return Err(error(
                    StatefulHandlerErrorKindV2::InvalidEvent,
                    "score is not finite",
                ));
            }
            scores.push(json!({
                "actionId": action.id,
                "mean": prediction.mean,
                "sigma": prediction.sigma,
                "score": score,
            }));
            let better = match &best {
                None => true,
                Some((id, best_score)) => {
                    score > *best_score || (score == *best_score && action.id < *id)
                }
            };
            if better {
                best = Some((action.id.clone(), score));
            }
        }
        let (selected, selected_score) = best.expect("at least one action");
        Ok(json!({
            "selectedActionId": selected,
            "selectedScore": selected_score,
            "scores": scores,
            "explanation": {
                "policy": INTELLIGENCE_HANDLER_ID,
                "modelSha256": self.model_sha256,
                "rule": "highest discounted-UCB score with a bounded exploration bonus",
                "explorationBonus": INTELLIGENCE_EXPLORATION_BONUS,
            },
        }))
    }

    fn feedback(
        &self,
        event: &Value,
        policy: &mut DiscountedLinUcb,
        updates: u64,
        last_now_ms: u64,
    ) -> Result<(Value, u64, u64), StatefulHandlerErrorV2> {
        let reward = event.get("reward").and_then(Value::as_f64).ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "reward is missing",
            )
        })?;
        if !reward.is_finite() {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "reward is not finite",
            ));
        }
        let outcome_time_ms = event
            .get("outcomeTimeMs")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                error(
                    StatefulHandlerErrorKindV2::InvalidEvent,
                    "outcomeTimeMs is missing",
                )
            })?;
        // The runtime replays the exact decision-time feature vector; training on
        // a later observation that reused the same opaque action id is refused.
        let features = finite_features(
            event
                .get("decisionContext")
                .and_then(|value| value.get("selectedActionFeatures"))
                .ok_or_else(|| {
                    error(
                        StatefulHandlerErrorKindV2::InvalidEvent,
                        "decisionContext.selectedActionFeatures is missing",
                    )
                })?,
            "decisionContext.selectedActionFeatures",
        )?;
        if features.len() != INTELLIGENCE_CONTEXT_FEATURES {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "feedback context does not match the 24-feature schema",
            ));
        }
        let now_ms = last_now_ms.max(outcome_time_ms);
        let report = policy
            .update(&features, reward, outcome_time_ms, now_ms)
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidEvent, detail))?;
        if !report.accepted {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "feedback was rejected by the policy clock",
            ));
        }
        Ok((
            json!({
                "learned": true,
                "actionId": event.get("selectedActionId").cloned().unwrap_or(Value::Null),
                "updates": updates + 1,
                "weight": report.weight,
                "ageMs": report.age_ms,
                "explanation": {
                    "policy": INTELLIGENCE_HANDLER_ID,
                    "modelSha256": self.model_sha256,
                },
            }),
            updates + 1,
            now_ms,
        ))
    }

    fn inspect(
        &self,
        policy: &DiscountedLinUcb,
        updates: u64,
    ) -> Result<Value, StatefulHandlerErrorV2> {
        let summary = policy
            .summary()
            .map_err(|detail| error(StatefulHandlerErrorKindV2::Internal, detail))?;
        Ok(json!({
            "handler": INTELLIGENCE_HANDLER_ID,
            "modelSha256": self.model_sha256,
            "stateSchemaVersion": INTELLIGENCE_STATE_SCHEMA_VERSION,
            "updates": updates,
            "policyUpdates": summary.updates,
            "policyStateSha256": summary.state_sha256,
            "policyStateBytes": summary.canonical_bytes,
        }))
    }
}

impl StatefulHandlerV2 for IntelligenceHandler {
    fn metadata(&self) -> &StatefulHandlerMetadataV2 {
        &self.metadata
    }

    fn handle(
        &self,
        event_json: &[u8],
        current_state: &[u8],
        _deterministic_seed: Option<u64>,
    ) -> Result<StatefulHandlerResultV2, StatefulHandlerErrorV2> {
        let event: Value = serde_json::from_slice(event_json).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "event is not JSON",
            )
        })?;
        let method = event.get("method").and_then(Value::as_str).ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "event method missing",
            )
        })?;
        // Work on a private copy: the runtime commits `next_state` only after
        // every bound, schema and checksum check succeeds.
        let (mut policy, mut updates, mut clock) = Self::decode(current_state)?;
        let output = match method {
            "decide" => {
                let context = event.get("context").ok_or_else(|| {
                    error(StatefulHandlerErrorKindV2::InvalidEvent, "context missing")
                })?;
                self.decide(&policy, context, clock)?
            }
            "feedback" => {
                let (output, next_updates, next_clock) =
                    self.feedback(&event, &mut policy, updates, clock)?;
                updates = next_updates;
                clock = next_clock;
                output
            }
            "observe" => {
                let observed = event.get("event").ok_or_else(|| {
                    error(
                        StatefulHandlerErrorKindV2::InvalidEvent,
                        "observe.event missing",
                    )
                })?;
                let features = finite_features(
                    observed.get("features").ok_or_else(|| {
                        error(
                            StatefulHandlerErrorKindV2::InvalidEvent,
                            "observe.features missing",
                        )
                    })?,
                    "observe.features",
                )?;
                if features.len() != INTELLIGENCE_CONTEXT_FEATURES {
                    return Err(error(
                        StatefulHandlerErrorKindV2::InvalidEvent,
                        "observe.features must match the 24-feature schema",
                    ));
                }
                let prediction = policy
                    .predict_at(&features, clock)
                    .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidEvent, detail))?;
                json!({
                    "mean": prediction.mean,
                    "sigma": prediction.sigma,
                    "prior": prediction.prior,
                    "explanation": {"policy": INTELLIGENCE_HANDLER_ID, "updates": updates},
                })
            }
            "inspect" => self.inspect(&policy, updates)?,
            other => {
                return Err(error(
                    StatefulHandlerErrorKindV2::InvalidEvent,
                    format!("method {other} is handled by the runtime, not the handler"),
                ));
            }
        };
        Ok(StatefulHandlerResultV2 {
            output,
            next_state: self.encode(&policy, updates, clock)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn handler() -> IntelligenceHandler {
        IntelligenceHandler::fresh(true, BanditConfig::default()).expect("handler")
    }

    fn decide_event() -> Vec<u8> {
        let action = |name: &str, value: f64| {
            let mut features = vec![0.0; INTELLIGENCE_CONTEXT_FEATURES];
            features[0] = value;
            json!({"id": name, "features": features})
        };
        serde_json::to_vec(&json!({
            "method": "decide",
            "context": {"actions": [action("a", 0.1), action("b", 0.9)]},
        }))
        .unwrap()
    }

    #[test]
    fn opt_in_and_digest_are_required() {
        let model =
            serde_json::to_vec(&DiscountedLinUcb::new(BanditConfig::default()).unwrap()).unwrap();
        let disabled = IntelligenceHandler::load(IntelligenceConfig {
            enabled: false,
            expected_model_sha256: sha256_hex(&model),
            model: model.clone(),
        });
        assert_eq!(
            disabled.unwrap_err().kind(),
            StatefulHandlerErrorKindV2::InvalidModel
        );
        let swapped = IntelligenceHandler::load(IntelligenceConfig {
            enabled: true,
            expected_model_sha256: "0".repeat(64),
            model,
        });
        assert_eq!(
            swapped.unwrap_err().kind(),
            StatefulHandlerErrorKindV2::InvalidModel
        );
    }

    #[test]
    fn decide_then_feedback_updates_state() {
        let handler = handler();
        let state = handler.initial_state();
        let result = handler.handle(&decide_event(), &state, None).unwrap();
        assert!(result.output.get("selectedActionId").is_some());
        let feedback = serde_json::to_vec(&json!({
            "method": "feedback",
            "decisionId": "d1",
            "selectedActionId": result.output["selectedActionId"],
            "reward": 0.75,
            "outcomeTimeMs": 10,
            "generation": 1,
            "decisionContext": {"selectedActionFeatures": vec![0.9; INTELLIGENCE_CONTEXT_FEATURES]},
        }))
        .unwrap();
        let learned = handler.handle(&feedback, &result.next_state, None).unwrap();
        assert_eq!(learned.output["learned"], true);
        assert_eq!(learned.output["updates"], 1);
    }

    #[test]
    fn corrupt_state_and_schema_mismatch_fail_closed() {
        let handler = handler();
        let corrupt = br#"{"schemaVersion":1,"policy":{"bad":true}}"#;
        let error = handler.handle(&decide_event(), corrupt, None).unwrap_err();
        assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidState);
        let legacy = br#"{"schemaVersion":9}"#;
        let error = handler.handle(&decide_event(), legacy, None).unwrap_err();
        assert_eq!(
            error.kind(),
            StatefulHandlerErrorKindV2::IncompatibleVersion
        );
    }

    #[test]
    fn feedback_without_decision_context_is_rejected() {
        let handler = handler();
        let state = handler.initial_state();
        let feedback = serde_json::to_vec(&json!({
            "method": "feedback",
            "decisionId": "d1",
            "selectedActionId": "a",
            "reward": 0.5,
            "outcomeTimeMs": 10,
            "generation": 1,
        }))
        .unwrap();
        let error = handler.handle(&feedback, &state, None).unwrap_err();
        assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidEvent);
    }
}
