//! Explicit opt-in stateful intelligence handler.
//!
//! This adapter is the production bridge between the research policies in
//! `rill-intelligence` and the preview IPC v3 runtime. It is deliberately
//! opt-in: construction requires `enabled = true` **and** the SHA-256 digest of
//! the serialized model, so a corrupted or substituted model cannot be loaded
//! silently. Signature verification remains the job of the protected model-pack
//! flow (`rill_runtime::TrustStore`); this adapter verifies the digest it was
//! pinned to.
//!
//! Two model families are supported:
//!
//! * `discounted_linucb` — the original bandit model (unchanged default);
//! * `tiny_mlp_residual` — the versioned residual export produced by the
//!   research suite, loaded through the reusable `rill-intelligence` policy.
//!
//! The residual policy never learns without a decision-time baseline snapshot:
//! delayed feedback is applied against the snapshot recorded when the decision
//! was made, not against a later state.
//!
//! Decision, delayed feedback, duplicate/out-of-order rejection, persistence,
//! restart, migration and rollback are owned by
//! [`StatefulRuntimeEngineV3`](crate::StatefulRuntimeEngineV3). The handler only
//! proposes the next state and returns an explanation.

use rill_handler_api::v2::HANDLER_API_VERSION;
use rill_intelligence::ResidualPolicy;
use rill_intelligence::bandit::{BanditConfig, DiscountedLinUcb};
use rill_intelligence::residual::{ACTIONS, FEATURES};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::stateful::{
    StatefulHandlerErrorKindV2, StatefulHandlerErrorV2, StatefulHandlerMetadataV2,
    StatefulHandlerResultV2, StatefulHandlerV2,
};

/// Capability names exposed by the intelligence handler.
pub const INTELLIGENCE_CAPABILITIES: [&str; 2] = ["decide", "feedback"];
/// Stable handler id reported for the bandit model.
pub const INTELLIGENCE_HANDLER_ID: &str = "rillml.intelligence.discounted-linucb";
/// Stable handler id reported for the residual model.
pub(crate) const INTELLIGENCE_RESIDUAL_HANDLER_ID: &str = "rillml.intelligence.tiny-mlp-residual";
/// State schema version written by this handler. Version 1 (bandit only) and
/// version 2 (residual pending log) states are migrated on read.
pub const INTELLIGENCE_STATE_SCHEMA_VERSION: u32 = 3;
/// Discovery bonus applied to the discounted LinUCB uncertainty scale.
pub const INTELLIGENCE_EXPLORATION_BONUS: f64 = 0.5;
/// Context features required by the research policy.
pub const INTELLIGENCE_CONTEXT_FEATURES: usize = 24;
/// Stable, machine-readable description of the feature contract. The runtime
/// handshake hash is derived from exactly these bytes so a feature-order change
/// cannot be silent.
pub const INTELLIGENCE_FEATURE_SCHEMA: &str = "rillml.intelligence.features.v1|dims=24|context=0..18|action-one-hot=18..24|normalization=none";
const MAX_STATE_BYTES: usize = 262_144;
/// Stable model-size cap, matching the shipped protocol's `max_model_bytes`.
/// Enforced here so a pinned but oversized model is refused by the runtime
/// itself instead of only by the research tooling.
pub const MAX_MODEL_BYTES: usize = 65_536;
const MAX_ACTIONS: usize = 32;
const MAX_ACTION_FEATURES: usize = 32;
const MAX_PENDING: usize = 64;

/// Opt-in configuration for [`IntelligenceHandler`].
#[derive(Debug, Clone)]
pub struct IntelligenceConfig {
    /// Must be `true`; a default runtime never loads this handler.
    pub enabled: bool,
    /// SHA-256 of the serialized policy bytes. Mismatch is rejected.
    pub expected_model_sha256: String,
    /// Serialized bandit policy or versioned residual export.
    pub model: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PolicyState {
    DiscountedLinUcb { model: DiscountedLinUcb },
    Residual { model: ResidualPolicy },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PendingBaseline {
    features_sha256: String,
    selected_action: String,
    baseline: [f64; ACTIONS],
    at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    feedback_id: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FeedbackCounters {
    learned: u64,
    missing: u64,
    invalid: u64,
    incomplete: u64,
    rejected: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HandlerState {
    schema_version: u32,
    policy: PolicyState,
    updates: u64,
    last_now_ms: u64,
    #[serde(default)]
    pending: Vec<PendingBaseline>,
    #[serde(default)]
    feedback: FeedbackCounters,
}

/// Version-1 state: a bare bandit policy, migrated on read.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LegacyState {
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
    handler_id: &'static str,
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

fn features_digest(features: &[f64]) -> String {
    let bytes = serde_json::to_vec(features).unwrap_or_default();
    sha256_hex(&bytes)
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
    for action in actions {
        let id = action.get("id").and_then(Value::as_str).ok_or_else(|| {
            error(
                StatefulHandlerErrorKindV2::InvalidEvent,
                "action id missing",
            )
        })?;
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

fn features_array(features: &[f64]) -> Result<[f64; FEATURES], StatefulHandlerErrorV2> {
    features.try_into().map_err(|_| {
        error(
            StatefulHandlerErrorKindV2::InvalidEvent,
            "features must match the 24-feature schema",
        )
    })
}

fn parse_model(bytes: &[u8]) -> Result<(PolicyState, &'static str), StatefulHandlerErrorV2> {
    let value: Value = serde_json::from_slice(bytes).map_err(|_| {
        error(
            StatefulHandlerErrorKindV2::InvalidModel,
            "model is not JSON",
        )
    })?;
    let schema = value.get("schema").and_then(Value::as_str).unwrap_or("");
    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
    let residual = schema == "rillml-intelligence-residual"
        || schema == "rillml-intelligence-model-v1"
        || kind == "tiny_mlp_residual";
    if residual {
        let model = ResidualPolicy::from_bytes(bytes)
            .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidModel, detail))?;
        return Ok((
            PolicyState::Residual { model },
            INTELLIGENCE_RESIDUAL_HANDLER_ID,
        ));
    }
    let policy: DiscountedLinUcb = serde_json::from_value(value).map_err(|_| {
        error(
            StatefulHandlerErrorKindV2::InvalidModel,
            "model is not a supported policy",
        )
    })?;
    policy
        .validate()
        .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidModel, detail))?;
    Ok((
        PolicyState::DiscountedLinUcb { model: policy },
        INTELLIGENCE_HANDLER_ID,
    ))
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
        if config.model.len() > MAX_MODEL_BYTES {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidModel,
                format!("model exceeds the {MAX_MODEL_BYTES}-byte limit"),
            ));
        }
        let (policy, handler_id) = parse_model(&config.model)?;
        let initial_state = Self::encode_state(&HandlerState {
            schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
            policy: policy.clone(),
            updates: 0,
            last_now_ms: 0,
            pending: Vec::new(),
            feedback: FeedbackCounters::default(),
        })?;
        Ok(Self {
            metadata: StatefulHandlerMetadataV2 {
                id: handler_id.into(),
                version: "1.1.0".into(),
                api_version: HANDLER_API_VERSION,
                capabilities: INTELLIGENCE_CAPABILITIES
                    .iter()
                    .map(|c| (*c).to_string())
                    .collect(),
                state_schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
            },
            model_sha256: actual,
            handler_id,
            initial_state,
        })
    }

    /// Convenience constructor for a fresh bandit policy under the same opt-in rules.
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

    fn policy_digest(policy: &PolicyState) -> Result<String, StatefulHandlerErrorV2> {
        match policy {
            PolicyState::DiscountedLinUcb { model } => {
                let canonical = model
                    .canonical_json_string()
                    .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?;
                Ok(sha256_hex(canonical.as_bytes()))
            }
            PolicyState::Residual { model } => model
                .config_sha256()
                .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail)),
        }
    }

    fn encode_state(state: &HandlerState) -> Result<Vec<u8>, StatefulHandlerErrorV2> {
        let mut value = serde_json::to_value(state).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state encoding failed",
            )
        })?;
        value["policyCanonicalSha256"] = Value::String(Self::policy_digest(&state.policy)?);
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

    fn decode(bytes: &[u8]) -> Result<HandlerState, StatefulHandlerErrorV2> {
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
        if version == 1 {
            let legacy: LegacyState = serde_json::from_value(value).map_err(|_| {
                error(
                    StatefulHandlerErrorKindV2::InvalidState,
                    "legacy state is malformed",
                )
            })?;
            if legacy.schema_version != 1 {
                return Err(error(
                    StatefulHandlerErrorKindV2::IncompatibleVersion,
                    "state schema version is not supported",
                ));
            }
            legacy
                .policy
                .validate()
                .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?;
            return Ok(HandlerState {
                schema_version: INTELLIGENCE_STATE_SCHEMA_VERSION,
                policy: PolicyState::DiscountedLinUcb {
                    model: legacy.policy,
                },
                updates: legacy.updates,
                last_now_ms: legacy.last_now_ms,
                pending: Vec::new(),
                feedback: FeedbackCounters::default(),
            });
        }
        if version != 2 && version != u64::from(INTELLIGENCE_STATE_SCHEMA_VERSION) {
            return Err(error(
                StatefulHandlerErrorKindV2::IncompatibleVersion,
                "state schema version is not supported",
            ));
        }
        let mut value = value;
        // Migration tooling written before the residual model may emit the
        // current schema with an untagged bandit policy; tag it as the bandit
        // family so it migrates instead of being rejected.
        let untagged = value
            .get("policy")
            .map(|policy| policy.get("kind").is_none())
            .unwrap_or(false);
        if untagged {
            value["policy"] = json!({
                "kind": "discounted_lin_ucb",
                "model": value["policy"].clone(),
            });
        }
        let state: HandlerState = serde_json::from_value(value).map_err(|_| {
            error(
                StatefulHandlerErrorKindV2::InvalidState,
                "state is malformed",
            )
        })?;
        match &state.policy {
            PolicyState::DiscountedLinUcb { model } => model
                .validate()
                .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?,
            PolicyState::Residual { model } => model
                .validate()
                .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidState, detail))?,
        }
        if state.pending.len() > MAX_PENDING {
            return Err(error(
                StatefulHandlerErrorKindV2::InvalidState,
                "pending decision log exceeds the handler limit",
            ));
        }
        let mut state = state;
        if state.schema_version != INTELLIGENCE_STATE_SCHEMA_VERSION {
            state.schema_version = INTELLIGENCE_STATE_SCHEMA_VERSION;
        }
        Ok(state)
    }

    fn explain(&self, rule: &str) -> Value {
        json!({
            "policy": self.handler_id,
            "modelSha256": self.model_sha256,
            "rule": rule,
        })
    }

    fn decide(
        &self,
        state: &HandlerState,
        context: &Value,
        now_ms: u64,
        decision_id: Option<&str>,
    ) -> Result<(Value, Option<PendingBaseline>), StatefulHandlerErrorV2> {
        let actions = parse_actions(context)?;
        match &state.policy {
            PolicyState::DiscountedLinUcb { model } => {
                let mut best: Option<(String, f64)> = None;
                let mut scores = Vec::with_capacity(actions.len());
                for action in &actions {
                    let prediction =
                        model
                            .predict_at(&action.features, now_ms)
                            .map_err(|detail| {
                                error(StatefulHandlerErrorKindV2::InvalidEvent, detail)
                            })?;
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
                Ok((
                    json!({
                        "selectedActionId": selected,
                        "selectedScore": selected_score,
                        "scores": scores,
                        "explanation": self.explain(
                            "highest discounted-UCB score with a bounded exploration bonus"
                        ),
                    }),
                    None,
                ))
            }
            PolicyState::Residual { model } => {
                let mut best: Option<(String, f64)> = None;
                let mut scores = Vec::with_capacity(actions.len());
                let mut selected_features: Option<[f64; FEATURES]> = None;
                let mut selected_baseline = [0.0; ACTIONS];
                for action in &actions {
                    let features = features_array(&action.features)?;
                    let slot = ResidualPolicy::action_index(&features).map_err(|detail| {
                        error(StatefulHandlerErrorKindV2::InvalidEvent, detail)
                    })?;
                    let score = model.score(&features).map_err(|detail| {
                        error(StatefulHandlerErrorKindV2::InvalidEvent, detail)
                    })?[slot];
                    scores.push(json!({
                        "actionId": action.id,
                        "mean": score,
                        "sigma": 0.0,
                        "score": score,
                    }));
                    let better = match &best {
                        None => true,
                        Some((id, best_score)) => {
                            score > *best_score || (score == *best_score && action.id < *id)
                        }
                    };
                    if better {
                        selected_baseline = model.baseline_score(&features);
                        selected_features = Some(features);
                        best = Some((action.id.clone(), score));
                    }
                }
                let (selected, selected_score) = best.expect("at least one action");
                let features = selected_features.expect("selected action features");
                let pending = PendingBaseline {
                    features_sha256: features_digest(&features),
                    selected_action: selected.clone(),
                    baseline: selected_baseline,
                    at_ms: now_ms,
                    decision_id: decision_id.map(str::to_owned),
                    feedback_id: None,
                };
                Ok((
                    json!({
                        "selectedActionId": selected,
                        "selectedScore": selected_score,
                        "scores": scores,
                        "explanation": self.explain(
                            "residual baseline plus bounded TinyMLP prediction"
                        ),
                    }),
                    Some(pending),
                ))
            }
        }
    }

    fn feedback(
        &self,
        event: &Value,
        state: &mut HandlerState,
        last_now_ms: u64,
    ) -> Result<(Value, u64), StatefulHandlerErrorV2> {
        let validity = event
            .get("validity")
            .and_then(Value::as_str)
            .unwrap_or("valid");
        let reward = event.get("reward").and_then(Value::as_f64);
        // `null` is a missing observation and is never equivalent to a measured
        // zero reward. Missing/incomplete/invalid feedback never updates.
        if validity != "valid" || reward.is_none() {
            let outcome = match validity {
                "missing" => "missing",
                "incomplete" => "incomplete",
                "invalid" => "invalid",
                _ => "missing",
            };
            let decision_id = event.get("decisionId").and_then(Value::as_str);
            if let Some(decision_id) = decision_id {
                state
                    .pending
                    .retain(|entry| entry.decision_id.as_deref() != Some(decision_id));
            }
            return Ok((
                json!({
                    "learned": false,
                    "outcome": outcome,
                    "reason": if reward.is_none() && validity == "valid" {
                        "reward_missing"
                    } else {
                        "validity_not_trainable"
                    },
                    "retryable": outcome == "incomplete",
                    "actionId": event.get("selectedActionId").cloned().unwrap_or(Value::Null),
                    "decisionId": decision_id,
                    "updates": state.updates,
                    "explanation": self.explain("feedback retained without a learning update"),
                }),
                last_now_ms,
            ));
        }
        let reward = reward.expect("reward is present");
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
        match &mut state.policy {
            PolicyState::DiscountedLinUcb { model } => {
                let report = model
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
                        "outcome": "learned",
                        "actionId": event.get("selectedActionId").cloned().unwrap_or(Value::Null),
                        "decisionId": event.get("decisionId").cloned().unwrap_or(Value::Null),
                        "updates": state.updates + 1,
                        "weight": report.weight,
                        "ageMs": report.age_ms,
                        "explanation": self.explain("discounted LinUCB update"),
                    }),
                    now_ms,
                ))
            }
            PolicyState::Residual { model } => {
                let digest = features_digest(&features);
                let selected = event
                    .get("selectedActionId")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let decision_id = event.get("decisionId").and_then(Value::as_str);
                let index = decision_id
                    .and_then(|id| {
                        state
                            .pending
                            .iter()
                            .position(|entry| entry.decision_id.as_deref() == Some(id))
                    })
                    .or_else(|| {
                        state.pending.iter().position(|entry| {
                            entry.features_sha256 == digest && entry.selected_action == selected
                        })
                    })
                    .ok_or_else(|| {
                        error(
                            StatefulHandlerErrorKindV2::InvalidEvent,
                            "no decision-time baseline snapshot for this feedback",
                        )
                    })?;
                let snapshot = state.pending.remove(index);
                let features = features_array(&features)?;
                model
                    .update(&features, reward, &snapshot.baseline)
                    .map_err(|detail| error(StatefulHandlerErrorKindV2::InvalidEvent, detail))?;
                Ok((
                    json!({
                        "learned": true,
                        "outcome": "learned",
                        "actionId": event.get("selectedActionId").cloned().unwrap_or(Value::Null),
                        "decisionId": event.get("decisionId").cloned().unwrap_or(Value::Null),
                        "updates": state.updates + 1,
                        "baselineReference": snapshot.baseline.to_vec(),
                        "ageMs": now_ms.saturating_sub(snapshot.at_ms),
                        "explanation": self.explain("residual baseline plus TinyMLP update"),
                    }),
                    now_ms,
                ))
            }
        }
    }

    fn inspect(&self, state: &HandlerState) -> Result<Value, StatefulHandlerErrorV2> {
        match &state.policy {
            PolicyState::DiscountedLinUcb { model } => {
                let summary = model
                    .summary()
                    .map_err(|detail| error(StatefulHandlerErrorKindV2::Internal, detail))?;
                Ok(json!({
                    "handler": self.handler_id,
                    "modelSha256": self.model_sha256,
                    "stateSchemaVersion": INTELLIGENCE_STATE_SCHEMA_VERSION,
                    "updates": state.updates,
                    "policyUpdates": summary.updates,
                    "policyStateSha256": summary.state_sha256,
                    "policyStateBytes": summary.canonical_bytes,
                    "featureDimensions": INTELLIGENCE_CONTEXT_FEATURES,
                    "featureSchema": INTELLIGENCE_FEATURE_SCHEMA,
                    "actionEncoding": "one-hot slots 18..24, stable action ids",
                    "policySource": self.handler_id,
                    "modelSchema": "discounted_linucb",
                    "pending": state.pending.len(),
                    "feedback": state.feedback,
                }))
            }
            PolicyState::Residual { model } => Ok(json!({
                "handler": self.handler_id,
                "modelSha256": self.model_sha256,
                "stateSchemaVersion": INTELLIGENCE_STATE_SCHEMA_VERSION,
                "updates": state.updates,
                "policyUpdates": model.updates,
                "policyConfigSha256": model.config_sha256().map_err(|detail| {
                    error(StatefulHandlerErrorKindV2::Internal, detail)
                })?,
                "pending": state.pending.len(),
                "featureDimensions": INTELLIGENCE_CONTEXT_FEATURES,
                "featureSchema": INTELLIGENCE_FEATURE_SCHEMA,
                "actionEncoding": "one-hot slots 18..24, stable action ids",
                "policySource": self.handler_id,
                "modelSchema": "tiny_mlp_residual",
                "feedback": state.feedback,
            })),
        }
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
        let mut state = Self::decode(current_state)?;
        let output = match method {
            "decide" => {
                let context = event.get("context").ok_or_else(|| {
                    error(StatefulHandlerErrorKindV2::InvalidEvent, "context missing")
                })?;
                let decision_id = event.get("decisionId").and_then(Value::as_str);
                let (output, pending) =
                    self.decide(&state, context, state.last_now_ms, decision_id)?;
                if let Some(pending) = pending {
                    if state.pending.len() >= MAX_PENDING {
                        state.pending.remove(0);
                    }
                    state.pending.push(pending);
                }
                output
            }
            "feedback" => {
                let clock = state.last_now_ms;
                let (output, next_clock) = self.feedback(&event, &mut state, clock)?;
                match output.get("outcome").and_then(Value::as_str) {
                    Some("learned") => {
                        state.updates += 1;
                        state.feedback.learned += 1;
                    }
                    Some("missing") => state.feedback.missing += 1,
                    Some("invalid") => state.feedback.invalid += 1,
                    Some("incomplete") => state.feedback.incomplete += 1,
                    _ => state.feedback.rejected += 1,
                }
                state.last_now_ms = next_clock;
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
                match &state.policy {
                    PolicyState::DiscountedLinUcb { model } => {
                        let prediction =
                            model
                                .predict_at(&features, state.last_now_ms)
                                .map_err(|detail| {
                                    error(StatefulHandlerErrorKindV2::InvalidEvent, detail)
                                })?;
                        json!({
                            "mean": prediction.mean,
                            "sigma": prediction.sigma,
                            "prior": prediction.prior,
                            "explanation": {"policy": self.handler_id, "updates": state.updates},
                        })
                    }
                    PolicyState::Residual { .. } => {
                        return Err(error(
                            StatefulHandlerErrorKindV2::InvalidEvent,
                            "observe is not supported by the residual policy",
                        ));
                    }
                }
            }
            "inspect" => self.inspect(&state)?,
            other => {
                return Err(error(
                    StatefulHandlerErrorKindV2::InvalidEvent,
                    format!("method {other} is handled by the runtime, not the handler"),
                ));
            }
        };
        Ok(StatefulHandlerResultV2 {
            output,
            next_state: Self::encode_state(&state)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rill_intelligence::residual::ResidualMode;

    fn handler() -> IntelligenceHandler {
        IntelligenceHandler::fresh(true, BanditConfig::default()).expect("handler")
    }

    fn residual_handler() -> (IntelligenceHandler, ResidualPolicy) {
        let policy = ResidualPolicy::new(ResidualMode::Residual, 40, 7, 0.1, 5.0).expect("policy");
        let model = policy.to_export_bytes().expect("export");
        let handler = IntelligenceHandler::load(IntelligenceConfig {
            enabled: true,
            expected_model_sha256: sha256_hex(&model),
            model,
        })
        .expect("handler");
        (handler, policy)
    }

    fn residual_actions(context: &[f64; 18]) -> Value {
        let actions: Vec<Value> = (0..ACTIONS)
            .map(|action| {
                let mut features = vec![0.0; FEATURES];
                features[..18].copy_from_slice(context);
                features[18 + action] = 1.0;
                json!({"id": format!("a{action}"), "features": features})
            })
            .collect();
        json!({"actions": actions})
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
    fn residual_model_participates_in_decisions_and_updates() {
        let (handler, policy) = residual_handler();
        assert_eq!(handler.metadata().id, INTELLIGENCE_RESIDUAL_HANDLER_ID);
        let state = handler.initial_state();
        let context: [f64; 18] = std::array::from_fn(|slot| (slot as f64) * 0.03);
        let event = serde_json::to_vec(&json!({
            "method": "decide",
            "context": residual_actions(&context),
        }))
        .unwrap();
        let decoded = handler.handle(&event, &state, None).unwrap();
        let scores = decoded.output["scores"].as_array().expect("scores");
        let mut expected = [0.0; ACTIONS];
        for action in 0..ACTIONS {
            let mut features = [0.0; FEATURES];
            features[..18].copy_from_slice(&context);
            features[18 + action] = 1.0;
            expected[action] = policy.score(&features).unwrap()[action];
            assert!((scores[action]["score"].as_f64().unwrap() - expected[action]).abs() < 1e-12);
        }
        let selected = decoded.output["selectedActionId"]
            .as_str()
            .unwrap()
            .to_string();
        let slot: usize = selected.trim_start_matches('a').parse().unwrap();
        let mut features = [0.0; FEATURES];
        features[..18].copy_from_slice(&context);
        features[18 + slot] = 1.0;
        let feedback = serde_json::to_vec(&json!({
            "method": "feedback",
            "decisionId": "d1",
            "selectedActionId": selected,
            "reward": 0.8,
            "outcomeTimeMs": 10,
            "generation": 1,
            "decisionContext": {"selectedActionFeatures": features.to_vec()},
        }))
        .unwrap();
        let learned = handler
            .handle(&feedback, &decoded.next_state, None)
            .unwrap();
        assert_eq!(learned.output["learned"], true);
        assert_eq!(learned.output["updates"], 1);
        let inspect = serde_json::to_vec(&json!({"method": "inspect"})).unwrap();
        let summary = handler.handle(&inspect, &learned.next_state, None).unwrap();
        assert_eq!(summary.output["pending"], 0);
        assert_eq!(summary.output["policyUpdates"], 1);
    }

    #[test]
    fn residual_feedback_needs_a_decision_snapshot() {
        let (handler, _) = residual_handler();
        let state = handler.initial_state();
        let mut features = vec![0.0; FEATURES];
        features[18] = 1.0;
        let feedback = serde_json::to_vec(&json!({
            "method": "feedback",
            "decisionId": "d1",
            "selectedActionId": "a0",
            "reward": 0.5,
            "outcomeTimeMs": 10,
            "generation": 1,
            "decisionContext": {"selectedActionFeatures": features},
        }))
        .unwrap();
        let failure = handler.handle(&feedback, &state, None).unwrap_err();
        assert_eq!(failure.kind(), StatefulHandlerErrorKindV2::InvalidEvent);
    }

    #[test]
    fn version_one_state_migrates() {
        let handler = handler();
        let legacy = LegacyState {
            schema_version: 1,
            policy: DiscountedLinUcb::new(BanditConfig::default()).unwrap(),
            updates: 0,
            last_now_ms: 0,
        };
        let bytes = serde_json::to_vec(&serde_json::to_value(&legacy).unwrap()).unwrap();
        let result = handler.handle(&decide_event(), &bytes, None).unwrap();
        assert!(result.output.get("selectedActionId").is_some());
        let migrated: Value = serde_json::from_slice(&result.next_state).unwrap();
        assert_eq!(migrated["schemaVersion"], 3);
    }

    #[test]
    fn corrupt_state_and_schema_mismatch_fail_closed() {
        let handler = handler();
        let corrupt = br#"{"schemaVersion":2,"policy":{"bad":true}}"#;
        let error = handler.handle(&decide_event(), corrupt, None).unwrap_err();
        assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidState);
        let unknown = br#"{"schemaVersion":9}"#;
        let error = handler.handle(&decide_event(), unknown, None).unwrap_err();
        assert_eq!(
            error.kind(),
            StatefulHandlerErrorKindV2::IncompatibleVersion
        );
        let legacy_corrupt = br#"{"schemaVersion":1,"policy":{"bad":true}}"#;
        let error = handler
            .handle(&decide_event(), legacy_corrupt, None)
            .unwrap_err();
        assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidState);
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
