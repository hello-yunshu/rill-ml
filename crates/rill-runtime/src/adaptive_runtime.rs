//! Preview shared-learner decision ledger and durable runtime.
//!
//! Unlike the legacy generic stateful handler path, this profile understands
//! validated candidate features, selected-action identity, atomic scalar plus
//! observation feedback, epochs and monotonic decision sequences. It is
//! intentionally business-neutral: callers supply numeric features and a
//! scalar reward. The bundled v4 routing schema is only one optional profile.

use std::collections::BTreeMap;

use rill_intelligence::{
    MultiHeadMlp, TinyMlp,
    bandit::{BanditConfig, DiscountedLinUcb},
    memory::{MemoryConfig, MemoryObservation, MemoryUpdateStatus, MultiScaleMemory},
    neural::history::TimeEncoding,
    neural::{
        DecisionBinding, DecisionLatent, HistoryOutcome, HistoryPooling, HistorySelection,
        OnlineHead, OptimizerConfig, PendingLatentCache, PoolMode, ResearchSemantics,
        TemporalConfig, TemporalTinyTransformer, UpdateOutcome,
    },
};
use rill_ml::ValidateState;
use rill_ml::adaptive::SharedLearnerV1;
use rill_ml::drift::{DriftDetector, DriftLevel, PageHinkley, PageHinkleyConfig};
use rill_ml::traits::OnlineRegressor;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const ADAPTIVE_STATE_FORMAT_V1: u32 = 1;
pub const ADAPTIVE_CAPABILITY: &str = crate::preview_pack::PREVIEW_ADAPTIVE_CAPABILITY_V1;
pub const DEFAULT_DECISION_TTL_MS: u64 = 5_000;
pub const DEFAULT_MAX_PENDING: usize = 64;
pub const DEFAULT_MAX_RECORDS: usize = 512;
pub const DEFAULT_MAX_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;
/// Independent bound for request correlation entries. It is deliberately not
/// derived from decision sequence numbers: deferred requests consume a
/// correlation slot but never a decision/pending sequence.
pub const DEFAULT_MAX_REQUESTS: usize = 2_048;
/// Retain recent terminal request receipts for reconciliation. This is a
/// retention window, not a promise of permanent client-request deduplication.
pub const DEFAULT_REQUEST_RETENTION: usize = 1_024;
const MAX_ACTIONS: usize = 128;
const MAX_ACTION_ID: usize = 128;
const MAX_SCENARIO_ID: usize = 128;
const MAX_REQUEST_ID: usize = 128;
/// Separate from the decision-record cap: dynamic action IDs and contexts may
/// accumulate, but policy/risk state must remain bounded even after ledger
/// records are pruned.
const MAX_POLICY_ENTRIES: usize = 256;
const MAX_ADMIN_RECORDS: usize = 8;
const MAX_NEURAL_PENDING_LATENTS: usize = 32;
const PROBE_INTERVAL_DECISIONS: u64 = 16;
const PROBE_WINDOW_DECISIONS: u64 = 256;
const MAX_PROBES_PER_WINDOW: u32 = 16;
/// Frozen H05 estimator constants. These are normalized-v4 units, not a
/// learned probability or a retrospectively tuned acceptance threshold.
const RISK_HALF_LIFE_MS: f64 = 1_600.0;
const RISK_FULL_CONFIDENCE_OBSERVATIONS: f64 = 4.0;
const RISK_BLOCK_MIN_EFFECTIVE_OBSERVATIONS: f64 = 2.0;
const RISK_BLOCK_TIMEOUT_RATE: f64 = 0.75;
const RISK_TIMEOUT_PENALTY: f64 = 0.35;
const RISK_LATENCY_PENALTY: f64 = 0.20;
const RISK_COST_PENALTY: f64 = 0.10;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveScopeV1 {
    pub client_identity_name: String,
    pub partition_key: String,
}

impl AdaptiveScopeV1 {
    pub fn new(
        client: impl Into<String>,
        partition: impl Into<String>,
    ) -> Result<Self, AdaptiveError> {
        let scope = Self {
            client_identity_name: client.into(),
            partition_key: partition.into(),
        };
        if scope.client_identity_name.is_empty()
            || scope.client_identity_name.len() > 96
            || scope.partition_key.is_empty()
            || scope.partition_key.len() > 96
        {
            return Err(AdaptiveError::new(
                "invalid_scope",
                "invalid scope identity",
                false,
            ));
        }
        Ok(scope)
    }

    pub fn validate(&self) -> Result<(), AdaptiveError> {
        if self.client_identity_name.is_empty()
            || self.client_identity_name.len() > 96
            || self.partition_key.is_empty()
            || self.partition_key.len() > 96
        {
            return Err(AdaptiveError::new(
                "invalid_scope",
                "invalid scope identity",
                false,
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveCandidateV1 {
    pub id: String,
    pub allowed: bool,
    pub features: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveViewV1 {
    pub scenario_id: String,
    pub candidates: Vec<AdaptiveCandidateV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveOutcomeV1 {
    pub quality: f64,
    pub actual_cost: f64,
    pub actual_latency: f64,
    pub sla_timeout: bool,
}

#[derive(Debug, Clone)]
pub enum AdaptiveMethodV1 {
    Inspect,
    /// Read-only independent neural/history counters and canonical digests.
    InspectNeural,
    Handshake,
    Health,
    Diagnostics,
    Predict {
        view: AdaptiveViewV1,
    },
    Decide {
        view: AdaptiveViewV1,
        probe_allowed: bool,
    },
    Feedback {
        decision_id: String,
        action_id: String,
        reward: f64,
        outcome_time_ms: u64,
        outcome: AdaptiveOutcomeV1,
        /// Stable caller correlation id for unknown-commit reconciliation.
        request_id: String,
    },
    /// Host declined/failed to execute an issued decision. Cancellation is a
    /// durable terminal transition and can never produce a learning update.
    Cancel {
        decision_id: String,
        action_id: String,
    },
    /// Query a decision or correlation receipt without changing state.
    Query {
        decision_id: Option<String>,
        request_id: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NeuralEvidenceV1 {
    pub mlp_updates: u64,
    pub encoder_updates: u64,
    pub head_updates: u64,
    pub history_revision: u64,
    pub mlp_sha256: String,
    pub encoder_sha256: String,
    pub head_sha256: String,
    pub optimizer_sha256: String,
    pub history_sha256: String,
    pub durable_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvidenceStateV1 {
    pub model_identity: String,
    pub decision_epoch: u64,
    pub state_revision: u64,
    pub learning_updates: u64,
    pub durable_sha256: String,
    /// Next per-scope Decide authorization sequence. Persisted independently
    /// of the bounded request index so evicted IDs cannot become new permits.
    #[serde(default)]
    pub next_decide_request_sequence: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_asset_identity: Option<String>,
    #[serde(default = "legacy_execution_mode")]
    pub active_execution_mode: String,
    #[serde(default = "legacy_provenance_status")]
    pub active_provenance_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_rollback_policy_restored: Option<bool>,
}

/// Signed initialization for a research value mode. This is model initialization
/// data only: evaluator identities, oracle labels, families and evaluation seeds
/// are intentionally not accepted. The exact containing configuration bytes are
/// bound by the existing signed model manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IntelligenceConfigV1 {
    /// Deterministic model-initialization seed, never an episode/evaluation seed.
    #[serde(default = "default_intelligence_seed")]
    pub seed: u64,
    #[serde(default)]
    pub hidden: Option<usize>,
    /// Legacy scalar residual flag. For temporal/history modes it must agree
    /// exactly with canonical `semantics.outputMode`; it never adds a second
    /// prior operation.
    #[serde(default)]
    pub residual: bool,
    /// Required canonical research contract for temporal/historyPooling.
    #[serde(default)]
    pub semantics: Option<ResearchSemantics>,
    /// StrongRecovery only: use the same two visible context bits as the
    /// Python contextual comparator. Defaults to action-only keys.
    #[serde(default)]
    pub recovery_context: bool,
    /// OptimizerConfig JSON in either snake_case or camelCase field spelling.
    #[serde(default)]
    pub optimizer: Option<serde_json::Value>,
    /// TemporalConfig JSON in either snake_case or camelCase field spelling.
    #[serde(default)]
    pub temporal: Option<serde_json::Value>,
    #[serde(default)]
    pub bandit: Option<serde_json::Value>,
    #[serde(default)]
    pub memory: Option<serde_json::Value>,
    /// Complete signed initial model state for the selected mode.
    #[serde(default, alias = "model", alias = "initialModel")]
    pub initial_state: Option<serde_json::Value>,
    /// Complete initial temporal encoder state for T1/T2/pooling.
    #[serde(default)]
    pub encoder_state: Option<serde_json::Value>,
    /// Complete initial online-head state for T2.
    #[serde(default)]
    pub head_state: Option<serde_json::Value>,
    #[serde(default, alias = "weights")]
    pub parameters: Option<Vec<f64>>,
    #[serde(default)]
    pub encoder_parameters: Option<Vec<f64>>,
    #[serde(default)]
    pub head_parameters: Option<Vec<f64>>,
    #[serde(default)]
    pub pool_mode: Option<String>,
    /// Removed U1 path: T1/HistoryPooling are frozen controls. Any value other
    /// than absent/false is rejected before scope creation.
    #[serde(default)]
    pub online_head: Option<bool>,
    #[serde(default)]
    pub time_encoding: Option<String>,
    #[serde(default)]
    pub pending_capacity: Option<usize>,
}

impl Default for IntelligenceConfigV1 {
    fn default() -> Self {
        Self {
            seed: default_intelligence_seed(),
            hidden: None,
            residual: false,
            semantics: None,
            recovery_context: false,
            optimizer: None,
            temporal: None,
            bandit: None,
            memory: None,
            initial_state: None,
            encoder_state: None,
            head_state: None,
            parameters: None,
            encoder_parameters: None,
            head_parameters: None,
            pool_mode: None,
            online_head: None,
            time_encoding: None,
            pending_capacity: None,
        }
    }
}

fn default_intelligence_seed() -> u64 {
    0x8300_0001
}

fn intelligence_error(message: impl Into<String>) -> AdaptiveError {
    AdaptiveError::new("invalid_intelligence_config", message.into(), false)
}

fn parse_intelligence_config(
    value: Option<&serde_json::Value>,
) -> Result<IntelligenceConfigV1, AdaptiveError> {
    if let Some(value) = value {
        reject_evaluation_only_intelligence_fields(value)?;
        serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("intelligence: {e}")))
    } else {
        Ok(IntelligenceConfigV1::default())
    }
}

fn reject_evaluation_only_intelligence_fields(
    value: &serde_json::Value,
) -> Result<(), AdaptiveError> {
    const FORBIDDEN: &[&str] = &[
        "oracle",
        "oracleLabel",
        "family",
        "domain",
        "phase",
        "evaluationSeed",
        "episodeSeed",
        "scenarioSeed",
        "holdout",
        "private",
    ];
    match value {
        serde_json::Value::Object(object) => {
            for (key, child) in object {
                if FORBIDDEN.iter().any(|forbidden| {
                    key.eq_ignore_ascii_case(forbidden)
                        || key == "seed"
                            && matches!(
                                object.get("purpose").and_then(serde_json::Value::as_str),
                                Some("evaluation" | "episode" | "data")
                            )
                }) {
                    return Err(intelligence_error(format!(
                        "evaluation-only field {key} is not model initialization"
                    )));
                }
                reject_evaluation_only_intelligence_fields(child)?;
            }
        }
        serde_json::Value::Array(values) => {
            for child in values {
                reject_evaluation_only_intelligence_fields(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_optimizer(value: Option<&serde_json::Value>) -> Result<OptimizerConfig, AdaptiveError> {
    match value {
        None => Ok(OptimizerConfig::default()),
        Some(value) => {
            let mut value = value.clone();
            if let Some(object) = value.as_object_mut() {
                for (from, to) in [
                    ("learningRate", "learning_rate"),
                    ("globalClipNorm", "global_clip_norm"),
                    ("huberDelta", "huber_delta"),
                ] {
                    if let Some(entry) = object.remove(from) {
                        object.insert(to.into(), entry);
                    }
                }
            }
            serde_json::from_value(value)
                .map_err(|e| intelligence_error(format!("optimizer config: {e}")))
        }
    }
}

fn parse_temporal_with_semantics(
    value: Option<&serde_json::Value>,
    semantics: Option<&ResearchSemantics>,
) -> Result<TemporalConfig, AdaptiveError> {
    let mut normalized = match value {
        Some(value) => value.clone(),
        None => serde_json::to_value(TemporalConfig::default())
            .map_err(|e| intelligence_error(e.to_string()))?,
    };
    if let Some(object) = normalized.as_object_mut() {
        for (from, to) in [
            ("layerNormEpsilon", "layer_norm_epsilon"),
            ("useFixedPositions", "use_fixed_positions"),
            ("outputLimit", "output_limit"),
            ("poolMode", "representation"),
        ] {
            if let Some(entry) = object.remove(from) {
                object.insert(to.into(), entry);
            }
        }
        if let Some(semantics) = semantics {
            object.insert(
                "representation".into(),
                serde_json::Value::String(semantics.representation.clone()),
            );
            object.insert(
                "semantics".into(),
                serde_json::to_value(semantics).map_err(|e| intelligence_error(e.to_string()))?,
            );
        }
        if let Some(optimizer) = object.remove("optimizer") {
            let optimizer = parse_optimizer(Some(&optimizer))?;
            object.insert(
                "optimizer".into(),
                serde_json::to_value(optimizer).map_err(|e| intelligence_error(e.to_string()))?,
            );
        }
    }
    serde_json::from_value(normalized)
        .map_err(|e| intelligence_error(format!("temporal config: {e}")))
}

fn validate_intelligence_config(config: &AdaptiveRuntimeConfigV1) -> Result<(), AdaptiveError> {
    let Some(kind) = IntelligenceKind::parse(&config.value_mode) else {
        return if config.intelligence.is_some() {
            Err(intelligence_error(
                "intelligence is only valid with a v8.3 valueMode",
            ))
        } else {
            Ok(())
        };
    };
    if config.feature_count != 24 {
        return Err(intelligence_error("research modes require 24 features"));
    }
    if config.frozen_policy || !config.learning_enabled {
        return Err(intelligence_error(
            "research modes require learningMode=adaptive or weights",
        ));
    }
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    parse_optimizer(intelligence.optimizer.as_ref())?;
    if let Some(capacity) = intelligence.pending_capacity {
        if capacity == 0 || capacity > config.max_pending.min(MAX_NEURAL_PENDING_LATENTS) {
            return Err(intelligence_error(
                "pendingCapacity must be in 1..=min(maxPending,32)",
            ));
        }
    }
    if let Some(encoding) = intelligence.time_encoding.as_deref()
        && !matches!(encoding, "linear" | "log65")
    {
        return Err(intelligence_error("timeEncoding must be linear|log65"));
    }
    match kind {
        IntelligenceKind::TinyMlp => {
            if let Some(hidden) = intelligence.hidden
                && hidden != 8
                && hidden != 16
            {
                return Err(intelligence_error("tinyMlp hidden must be 8 or 16"));
            }
        }
        IntelligenceKind::HistoryPooling
        | IntelligenceKind::TemporalT1
        | IntelligenceKind::TemporalT2 => {
            if intelligence.semantics.is_none() && config.asset_identity.is_some() {
                return Err(intelligence_error(
                    "signed temporal/pooling assets require explicit canonical semantics",
                ));
            }
            let semantics = canonical_semantics(kind, &intelligence)?;
            if config.residual_heuristic != (semantics.output_mode == "residual") {
                return Err(intelligence_error(
                    "legacy residualHeuristic flag must agree with canonical outputMode; neither may add a second prior",
                ));
            }
            if intelligence.online_head.unwrap_or(false) {
                return Err(intelligence_error(
                    "onlineHead is removed for T1/historyPooling; only T2 may update its head",
                ));
            }
            if intelligence.head_state.is_some() || intelligence.head_parameters.is_some() {
                if kind == IntelligenceKind::TemporalT2 {
                    // Validated during state materialization below.
                } else {
                    return Err(intelligence_error(
                        "T1/historyPooling forbid online head initialization or updates",
                    ));
                }
            }
            if let Some(mode) = intelligence.pool_mode.as_deref() {
                let expected = semantics.representation.as_str();
                let aliases_ok = if kind == IntelligenceKind::HistoryPooling {
                    mode == expected
                } else {
                    mode == expected
                };
                if !aliases_ok {
                    return Err(intelligence_error(format!(
                        "poolMode/representation mismatch: canonical semantics requires {expected}"
                    )));
                }
            }
            if kind != IntelligenceKind::HistoryPooling {
                parse_temporal_with_semantics(intelligence.temporal.as_ref(), Some(&semantics))?;
            } else if intelligence.temporal.is_some() {
                return Err(intelligence_error(
                    "historyPooling must not load a Temporal encoder config",
                ));
            }
        }
        IntelligenceKind::DiscountedBandit => {
            if let Some(value) = &intelligence.bandit {
                serde_json::from_value::<BanditConfig>(normalize_camel(value.clone()))
                    .map_err(|e| intelligence_error(format!("bandit config: {e}")))?
                    .validate()
                    .map_err(intelligence_error)?;
            }
        }
        IntelligenceKind::AdaptiveMemory => {
            if let Some(value) = &intelligence.memory {
                serde_json::from_value::<MemoryConfig>(normalize_camel(value.clone()))
                    .map_err(|e| intelligence_error(format!("memory config: {e}")))?
                    .validate()
                    .map_err(intelligence_error)?;
            }
        }
        IntelligenceKind::StrongRecovery => {}
        _ => {}
    }
    // Materialize once during engine construction so malformed initial model
    // parameters fail before any scope or state file is created.
    new_intelligence_state(config)?;
    if kind == IntelligenceKind::TemporalT1 || kind == IntelligenceKind::TemporalT2 {
        load_temporal_encoder(config)?;
    }
    Ok(())
}

fn normalize_camel(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(object) = value.as_object_mut() {
        for (from, to) in [
            ("short_half_life_ms", "shortHalfLifeMs"),
            ("long_half_life_ms", "longHalfLifeMs"),
            ("prior_strength_k", "priorStrengthK"),
            ("max_buckets", "maxBuckets"),
            ("time_unit_ms", "timeUnitMs"),
            ("prior_weights", "priorWeights"),
        ] {
            if let Some(entry) = object.remove(from) {
                object.insert(to.into(), entry);
            }
        }
    }
    value
}

fn canonical_semantics(
    kind: IntelligenceKind,
    intelligence: &IntelligenceConfigV1,
) -> Result<ResearchSemantics, AdaptiveError> {
    let expected_representation = intelligence.pool_mode.as_deref().unwrap_or("query");
    let semantics = match intelligence.semantics.as_ref() {
        Some(semantics) => semantics.clone(),
        None => {
            // Legacy flags are accepted only as an exact, unambiguous shorthand
            // for a canonical direct/residual contract in unit/test configs.
            // Signed research assets should declare semantics explicitly.
            if intelligence.initial_state.is_some()
                || intelligence.encoder_state.is_some()
                || intelligence.parameters.is_some()
                || intelligence.encoder_parameters.is_some()
            {
                return Err(intelligence_error(
                    "trained temporal/pooling assets require explicit canonical semantics",
                ));
            }
            let output = if intelligence.residual {
                rill_intelligence::neural::OutputMode::Residual
            } else {
                rill_intelligence::neural::OutputMode::Direct
            };
            match kind {
                IntelligenceKind::HistoryPooling => {
                    if let Some(mode) = intelligence.pool_mode.as_deref()
                        && mode != "noAttentionPool"
                    {
                        return Err(intelligence_error(
                            "historyPooling representation must be noAttentionPool",
                        ));
                    }
                    ResearchSemantics::pooling(output)
                }
                IntelligenceKind::TemporalT1 | IntelligenceKind::TemporalT2 => {
                    ResearchSemantics::temporal(output, expected_representation)
                }
                _ => {
                    return Err(intelligence_error(
                        "canonical semantics requires a temporal/pooling mode",
                    ));
                }
            }
            .map_err(intelligence_error)?
        }
    };
    semantics.validate().map_err(intelligence_error)?;
    let architecture = match kind {
        IntelligenceKind::HistoryPooling => "pooling",
        IntelligenceKind::TemporalT1 | IntelligenceKind::TemporalT2 => "temporal",
        _ => unreachable!(),
    };
    if semantics.architecture != architecture {
        return Err(intelligence_error(format!(
            "valueMode {architecture} does not match semantics.architecture {}",
            semantics.architecture
        )));
    }
    let output = semantics.output_mode().map_err(intelligence_error)?;
    if intelligence.residual != (output == rill_intelligence::neural::OutputMode::Residual) {
        return Err(intelligence_error(
            "intelligence.residual and semantics.outputMode disagree; refusing ambiguous prior flags",
        ));
    }
    if kind == IntelligenceKind::HistoryPooling {
        if semantics.representation != "noAttentionPool" {
            return Err(intelligence_error(
                "historyPooling representation must be noAttentionPool",
            ));
        }
    } else if semantics.representation != "query" {
        // The neural crate has matching mean/last backward paths, but the
        // signed CLI trainer does not yet register those representations.
        // Fail closed instead of allowing an unregistered research mode.
        return Err(intelligence_error(
            "temporal representation is not enabled by the registered signed trainer; only query is currently supported",
        ));
    }
    if let Some(mode) = intelligence.pool_mode.as_deref()
        && mode != semantics.representation
    {
        return Err(intelligence_error(
            "poolMode does not match canonical semantics.representation",
        ));
    }
    if let Some(temporal) = intelligence.temporal.as_ref()
        && let Some(config_representation) = temporal
            .get("representation")
            .or_else(|| temporal.get("poolMode"))
    {
        let configured = config_representation
            .as_str()
            .ok_or_else(|| intelligence_error("temporal representation must be a JSON string"))?;
        let normalized = if configured == "poolMode" {
            configured
        } else {
            configured
        };
        if normalized != semantics.representation {
            return Err(intelligence_error(
                "temporal trainer config representation does not match canonical semantics",
            ));
        }
    }
    Ok(semantics)
}

fn neural_prior(engine: &AdaptiveRuntimeEngineV1, features: &[f64]) -> Result<f64, AdaptiveError> {
    match engine.config.research_semantics.as_ref() {
        Some(semantics) => semantics
            .prior(features, routing_heuristic_v4)
            .map_err(intelligence_error),
        None => Ok(0.0),
    }
}

fn new_history(intelligence: &IntelligenceConfigV1) -> HistorySelection {
    HistorySelection::new().with_time_encoding(match intelligence.time_encoding.as_deref() {
        Some("log65") => TimeEncoding::Log65,
        _ => TimeEncoding::Linear,
    })
}

fn load_temporal_encoder(
    config: &AdaptiveRuntimeConfigV1,
) -> Result<TemporalTinyTransformer, AdaptiveError> {
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let kind = IntelligenceKind::parse(&config.value_mode)
        .ok_or_else(|| intelligence_error("missing temporal kind"))?;
    let semantics = canonical_semantics(kind, &intelligence)?;
    let temporal = parse_temporal_with_semantics(intelligence.temporal.as_ref(), Some(&semantics))?;
    let mut model = match intelligence.encoder_state.as_ref() {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("encoderState: {e}")))?,
        None => TemporalTinyTransformer::with_config(intelligence.seed, temporal.clone())
            .map_err(|e| intelligence_error(e))?,
    };
    // `encoderState` may have been serialized by a trainer whose external
    // signed semantics are carried separately. Bind the freshly validated
    // contract into the restored config before comparing it; never infer or
    // rewrite the output mode from legacy flags here.
    let mut bound_config = temporal.clone();
    bound_config.semantics = Some(semantics.clone());
    model
        .bind_semantics(bound_config)
        .map_err(|e| intelligence_error(e))?;
    if let Some(parameters) = intelligence.encoder_parameters.as_deref() {
        if parameters.len() == 2816 {
            let mut all = model.parameters().to_vec();
            all[..2816].copy_from_slice(parameters);
            model.load_parameters(&all)
        } else {
            model.load_parameters(parameters)
        }
        .map_err(|e| intelligence_error(e))?;
    }
    model.validate().map_err(|e| intelligence_error(e))?;
    if model.config().representation.as_str() != semantics.representation
        || model.config().semantics.as_ref() != Some(&semantics)
    {
        return Err(intelligence_error(
            "loaded temporal state canonical semantics/representation mismatch",
        ));
    }
    Ok(model)
}

fn load_mlp(config: &AdaptiveRuntimeConfigV1) -> Result<TinyMlp, AdaptiveError> {
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let optimizer = parse_optimizer(intelligence.optimizer.as_ref())?;
    let hidden = intelligence.hidden.unwrap_or(8);
    let mut model = match intelligence.initial_state.as_ref() {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("initialState: {e}")))?,
        None => TinyMlp::with_config(hidden, intelligence.seed, optimizer)
            .map_err(|e| intelligence_error(e))?,
    };
    if let Some(parameters) = intelligence.parameters.as_deref() {
        model
            .load_vec(parameters)
            .map_err(|e| intelligence_error(e))?;
    }
    model.validate().map_err(|e| intelligence_error(e))?;
    Ok(model)
}

fn load_multihead(config: &AdaptiveRuntimeConfigV1) -> Result<MultiHeadMlp, AdaptiveError> {
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let optimizer = parse_optimizer(intelligence.optimizer.as_ref())?;
    let mut model = match intelligence.initial_state.as_ref() {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("initialState: {e}")))?,
        None => MultiHeadMlp::with_config(intelligence.seed, optimizer)
            .map_err(|e| intelligence_error(e))?,
    };
    if let Some(parameters) = intelligence.parameters.as_deref() {
        model
            .load_vec(parameters)
            .map_err(|e| intelligence_error(e))?;
    }
    model.validate().map_err(|e| intelligence_error(e))?;
    Ok(model)
}

fn load_pooling(config: &AdaptiveRuntimeConfigV1) -> Result<HistoryPooling, AdaptiveError> {
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let semantics = canonical_semantics(IntelligenceKind::HistoryPooling, &intelligence)?;
    let optimizer = parse_optimizer(intelligence.optimizer.as_ref())?;
    let pooling_config = rill_intelligence::neural::history_pooling::HistoryPoolingConfig {
        optimizer,
        output_limit: 4.0,
        semantics: Some(semantics.clone()),
    };
    let mut model = match intelligence
        .initial_state
        .as_ref()
        .or(intelligence.encoder_state.as_ref())
    {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("pooling initialState: {e}")))?,
        None => HistoryPooling::with_config(intelligence.seed, pooling_config)
            .map_err(intelligence_error)?,
    };
    if let Some(parameters) = intelligence
        .parameters
        .as_deref()
        .or(intelligence.encoder_parameters.as_deref())
    {
        model
            .load_parameters(parameters)
            .map_err(intelligence_error)?;
    }
    model.validate().map_err(intelligence_error)?;
    if model.config().semantics.as_ref() != Some(&semantics) {
        return Err(intelligence_error(
            "loaded pooling state canonical semantics mismatch",
        ));
    }
    Ok(model)
}

fn load_head(config: &AdaptiveRuntimeConfigV1) -> Result<OnlineHead, AdaptiveError> {
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let optimizer = parse_optimizer(intelligence.optimizer.as_ref())?;
    let mut head = match intelligence.head_state.as_ref() {
        Some(value) => serde_json::from_value(value.clone())
            .map_err(|e| intelligence_error(format!("headState: {e}")))?,
        None => OnlineHead::new(intelligence.seed ^ 0x8383, optimizer)
            .map_err(|e| intelligence_error(e))?,
    };
    if let Some(parameters) = intelligence.head_parameters.as_deref() {
        let mut temporal = load_temporal_encoder(config)?;
        temporal
            .load_parameters(&{
                let mut all = temporal.parameters().to_vec();
                if parameters.len() != 17 {
                    return Err(intelligence_error("headParameters requires 17 values"));
                }
                all[2816..2833].copy_from_slice(parameters);
                all
            })
            .map_err(|e| intelligence_error(e))?;
        head = temporal.online_head().map_err(|e| intelligence_error(e))?;
    }
    Ok(head)
}

fn new_intelligence_state(
    config: &AdaptiveRuntimeConfigV1,
) -> Result<Option<IntelligenceStateV1>, AdaptiveError> {
    let Some(kind) = IntelligenceKind::parse(&config.value_mode) else {
        return Ok(None);
    };
    let intelligence = parse_intelligence_config(config.intelligence.as_ref())?;
    let mut state = IntelligenceStateV1 {
        mlp: None,
        multihead: None,
        linear_multihead: None,
        bandit: None,
        memory: None,
        history: None,
        pooling: None,
        head: None,
        pending_latents: None,
    };
    match kind {
        IntelligenceKind::TinyMlp => state.mlp = Some(load_mlp(config)?),
        IntelligenceKind::TinyMlpMultiHead => state.multihead = Some(load_multihead(config)?),
        IntelligenceKind::LinearMultiHead => {
            let mut model = match intelligence.initial_state.as_ref() {
                Some(value) => serde_json::from_value(value.clone())
                    .map_err(|e| intelligence_error(format!("initialState: {e}")))?,
                None => LinearMultiHeadV1::new(parse_optimizer(intelligence.optimizer.as_ref())?)?,
            };
            if let Some(parameters) = intelligence.parameters.as_deref() {
                if parameters.len() != LinearMultiHeadV1::LEN {
                    return Err(intelligence_error(
                        "linear multihead requires 100 parameters",
                    ));
                }
                model.weights = parameters.to_vec();
            }
            model.validate().map_err(intelligence_error)?;
            state.linear_multihead = Some(model);
        }
        IntelligenceKind::DiscountedBandit => {
            state.bandit = Some(match intelligence.initial_state.as_ref() {
                Some(value) => serde_json::from_value(value.clone())
                    .map_err(|e| intelligence_error(format!("initialState: {e}")))?,
                None => {
                    let bandit_config = match intelligence.bandit.as_ref() {
                        Some(value) => serde_json::from_value(normalize_camel(value.clone()))
                            .map_err(|e| intelligence_error(e.to_string()))?,
                        None => BanditConfig::default(),
                    };
                    DiscountedLinUcb::new(bandit_config).map_err(intelligence_error)?
                }
            });
        }
        IntelligenceKind::AdaptiveMemory | IntelligenceKind::StrongRecovery => {
            if kind == IntelligenceKind::AdaptiveMemory {
                state.memory = Some(match intelligence.initial_state.as_ref() {
                    Some(value) => serde_json::from_value(value.clone())
                        .map_err(|e| intelligence_error(format!("initialState: {e}")))?,
                    None => {
                        let memory_config = match intelligence.memory.as_ref() {
                            Some(value) => serde_json::from_value(normalize_camel(value.clone()))
                                .map_err(|e| intelligence_error(e.to_string()))?,
                            None => MemoryConfig::default(),
                        };
                        MultiScaleMemory::new(memory_config).map_err(intelligence_error)?
                    }
                });
            }
        }
        IntelligenceKind::HistoryPooling => {
            state.history = Some(new_history(&intelligence));
            state.pooling = Some(load_pooling(config)?);
        }
        IntelligenceKind::TemporalT1 => {
            state.history = Some(new_history(&intelligence));
        }
        IntelligenceKind::TemporalT2 => {
            state.history = Some(new_history(&intelligence));
            state.head = Some(
                if intelligence.head_state.is_some() || intelligence.head_parameters.is_some() {
                    load_head(config)?
                } else {
                    load_temporal_encoder(config)?
                        .online_head()
                        .map_err(intelligence_error)?
                },
            );
            state.pending_latents = Some(
                PendingLatentCache::new(
                    intelligence
                        .pending_capacity
                        .unwrap_or(config.max_pending.min(32).max(1)),
                )
                .map_err(intelligence_error)?,
            );
        }
    }
    Ok(Some(state))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntelligenceKind {
    StrongRecovery,
    AdaptiveMemory,
    DiscountedBandit,
    TinyMlp,
    LinearMultiHead,
    TinyMlpMultiHead,
    HistoryPooling,
    TemporalT1,
    TemporalT2,
}

impl IntelligenceKind {
    fn parse(mode: &str) -> Option<Self> {
        Some(match mode {
            "strongRecovery" => Self::StrongRecovery,
            "adaptiveMemory" => Self::AdaptiveMemory,
            "discountedBandit" => Self::DiscountedBandit,
            "tinyMlp" => Self::TinyMlp,
            "linearMultiHead" => Self::LinearMultiHead,
            "tinyMlpMultiHead" => Self::TinyMlpMultiHead,
            "historyPooling" => Self::HistoryPooling,
            "temporalT1" => Self::TemporalT1,
            "temporalT2" => Self::TemporalT2,
            _ => return None,
        })
    }

    fn uses_history(self) -> bool {
        matches!(
            self,
            Self::HistoryPooling | Self::TemporalT1 | Self::TemporalT2
        )
    }
}

/// Verified source metadata for the learner currently active in one scope.
/// Pack/manifest fields are optional for legacy states and unit constructions;
/// they must never be fabricated from the initial model after promotion.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetProvenanceV1 {
    pub execution_mode: String,
    pub provenance_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handler_module_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distribution_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_canonical_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_state_sha256: Option<String>,
    pub learner_canonical_sha256: String,
    pub optimizer_contract: String,
    pub loss_contract: String,
    pub activated_at_ms: u64,
    pub epoch: u64,
    pub state_revision: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdminRecordV1 {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_asset_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_asset_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_pack_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_model_state_sha256: Option<String>,
    pub learner_canonical_sha256: String,
    pub optimizer_contract: String,
    pub loss_contract: String,
    pub from_epoch: u64,
    pub to_epoch: u64,
    pub state_revision: u64,
    pub at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_restored: Option<bool>,
}

/// Signed-pack facts supplied by the CLI for a promotion. The runtime adds
/// the actual post-activation learner/contract digests and epoch/revision.
#[derive(Debug, Clone, Default)]
pub struct CandidateAssetV1 {
    pub asset_identity: Option<String>,
    pub distribution_sha256: Option<String>,
    pub manifest_canonical_sha256: Option<String>,
    pub model_state_sha256: Option<String>,
    pub activated_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PolicyCheckpointV1 {
    drift: PageHinkley,
    risk_stats: BTreeMap<String, RiskStatV1>,
    #[serde(default)]
    action_values: BTreeMap<String, ActionValueStatV1>,
    action_support: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    recovery_last_seen: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intelligence: Option<IntelligenceStateV1>,
    risk_observation_updates: u64,
    recovery_until_decision: u64,
    probe_window: u64,
    probes_in_window: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DecisionReceiptV1 {
    pub action_id: Option<String>,
    pub decision_id: Option<String>,
    pub state: EvidenceStateV1,
    pub decision_mode: String,
    /// Preview diagnostics for Rust callers. The frozen v6 stdio adapter
    /// deliberately projects only its exact four decision fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<DecisionPolicyDiagnosticsV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DecisionPolicyDiagnosticsV1 {
    pub recovery_active: bool,
    pub probe_permitted: bool,
    pub probes_in_window: u32,
    pub probe_cap: u32,
    pub safe_fallback: bool,
    pub exact_score_tie: bool,
    pub identical_feature_tie: bool,
    pub defer_reason: Option<String>,
    pub scores: Vec<DecisionRiskV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DecisionRiskV1 {
    pub action_id: String,
    pub context: u8,
    pub raw_score: f64,
    pub risk_penalty: f64,
    pub risk_adjusted_score: f64,
    pub reason: String,
    /// Total committed observations for this action/context bucket. Zero
    /// means unknown; missing outcomes are never converted to zero risk.
    pub observations: u64,
    pub effective_observations: f64,
    pub support: u64,
    pub blocked: bool,
    pub stale: bool,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FeedbackReceiptV1 {
    pub status: String,
    pub decision_id: String,
    pub action_id: String,
    pub state: EvidenceStateV1,
    pub observation_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CancelReceiptV1 {
    /// `cancelled` on the first transition, `already_cancelled` on idempotent replay.
    pub status: String,
    pub decision_id: String,
    pub action_id: String,
    pub state: EvidenceStateV1,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct QueryReceiptV1 {
    /// pending, committed, rejected, expired, unknown or deferred. This is a
    /// historical reconciliation status, never a new execution authorization.
    pub status: String,
    pub decision_id: Option<String>,
    pub action_id: Option<String>,
    pub state: EvidenceStateV1,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<QueryObservationV1>,
    #[serde(default)]
    pub risk_observation_updates: u64,
    #[serde(default)]
    pub policy_digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct QueryObservationV1 {
    pub reward: f64,
    pub outcome_time_ms: u64,
    pub outcome: AdaptiveOutcomeV1,
    pub feedback_request_id: String,
    pub learning_update: bool,
    #[serde(default)]
    pub risk_update: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub local_value_update: bool,
    /// Research-model outcome: accepted|zero_weight|no_update. Absent in legacy modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intelligence_update: Option<String>,
}

#[derive(Debug, Clone)]
pub enum AdaptiveReplyV1 {
    Evidence(EvidenceStateV1),
    NeuralEvidence(NeuralEvidenceV1),
    Decision(DecisionReceiptV1),
    Feedback(FeedbackReceiptV1),
    Cancel(CancelReceiptV1),
    Query(QueryReceiptV1),
    Diagnostics(serde_json::Value),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptiveError {
    pub code: &'static str,
    pub message: String,
    pub retryable: bool,
}

impl AdaptiveError {
    pub fn new(code: &'static str, message: impl Into<String>, retryable: bool) -> Self {
        Self {
            code,
            message: message.into(),
            retryable,
        }
    }
}

impl std::fmt::Display for AdaptiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for AdaptiveError {}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelectedActionV1 {
    id: String,
    features: Vec<f64>,
    predicted_reward: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DecisionRecordV1 {
    decision_id: String,
    sequence: u64,
    state_revision: u64,
    created_at_ms: u64,
    expires_at_ms: u64,
    selected: Option<SelectedActionV1>,
    status: String,
    decision_mode: String,
    reward: Option<f64>,
    outcome_time_ms: Option<u64>,
    outcome: Option<AdaptiveOutcomeV1>,
    feedback_request_id: Option<String>,
    #[serde(default)]
    learning_update: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    risk_update: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    local_value_update: bool,
    /// Fixed decision-time residual prior for neural/bandit/memory training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intelligence_prior: Option<f64>,
    /// Opaque association for the immutable T2 decision latent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    neural_receipt: Option<String>,
    /// Selected decision was a probe, retained for history event semantics.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    probe: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intelligence_update: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RequestIndexEntryV1 {
    /// Durable per-partition correlation order, independent of decision
    /// sequence numbers. A deferred decide consumes one of these but no
    /// decision sequence or pending record.
    request_sequence: u64,
    kind: String,
    request_hash: String,
    /// Decision sequence for decide/feedback/cancel. Zero for a defer.
    sequence: u64,
    decision_id: Option<String>,
    /// Pending decide correlations are pinned until their decision reaches a
    /// terminal state. Other entries use the bounded FIFO retention window.
    pinned: bool,
    created_at_ms: u64,
    /// Verified Decide authorization sequence; zero for feedback/cancel and
    /// legacy retained entries.
    #[serde(default)]
    decide_request_sequence: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ActionValueStatV1 {
    observations: u64,
    mean_reward: f64,
    last_observed_at_ms: u64,
    last_decision_sequence: u64,
    /// Epoch paired with `last_decision_sequence`. Zero in legacy snapshots;
    /// those entries predate epoch-aware ordering and must not block epoch 1+.
    #[serde(default)]
    last_decision_epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RiskStatV1 {
    action_id: String,
    context: u8,
    observations: u64,
    /// Effective count after event-time half-life decay. Persisted at the
    /// latest observation; selection decays it to logical decision time.
    effective_observations: f64,
    latency_error_ewma: f64,
    timeout_rate_ewma: f64,
    cost_error_ewma: f64,
    last_observed_at_ms: u64,
    #[serde(default)]
    last_decision_epoch: u64,
    #[serde(default)]
    last_decision_sequence: u64,
    /// Last decision support is persisted independently of bounded decision
    /// records, so pruning cannot make old actions artificially least-supported.
    support: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PartitionStateV1 {
    epoch: u64,
    revision: u64,
    next_sequence: u64,
    next_request_sequence: u64,
    #[serde(default)]
    next_decide_request_sequence: u64,
    decisions_seen: u64,
    /// Trusted receive-time high watermark. Wall-clock can move backwards;
    /// logical time must not resurrect an expired authorization.
    last_received_at_ms: u64,
    probe_window: u64,
    probes_in_window: u32,
    /// Last `decisions_seen` step covered by recovery mode. Decision steps
    /// advance even when all candidates are deferred; sequence numbers do
    /// not, so using next_sequence here could stall recovery for an unbounded
    /// number of safe-but-negative deferrals.
    recovery_until_decision: u64,
    drift: PageHinkley,
    learner: SharedLearnerV1,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    risk_stats: BTreeMap<String, RiskStatV1>,
    /// Selected-action reward estimates for the optional local EWMA policy.
    /// Keyed by action/context exactly like risk_stats; empty in shared mode.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    action_values: BTreeMap<String, ActionValueStatV1>,
    /// Global selected-feedback support by action ID, independent of context
    /// buckets and pruned ledger records. Used only for fair probe ordering.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    action_support: BTreeMap<String, u64>,
    /// StrongRecovery's last selection clock by its Python-compatible action
    /// or action/context key. Unlike risk/value observation time this advances
    /// on selection, including selections whose feedback is later missing.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    recovery_last_seen: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "u64_is_zero")]
    risk_observation_updates: u64,
    /// Decision-order high-water mark for drift/recovery policy updates.
    /// Unlike ledger sequence, it survives bounded pruning and epoch fences.
    #[serde(default)]
    last_temporal_decision_epoch: u64,
    #[serde(default)]
    last_temporal_decision_sequence: u64,
    records: BTreeMap<u64, DecisionRecordV1>,
    requests: BTreeMap<String, RequestIndexEntryV1>,
    retained_floor: u64,
    /// Explicitly health-approved rollback point. Ordinary learning never
    /// replaces it; the latest learner above remains separate from this state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_good: Option<GoodCheckpointV1>,
    /// Per-scope source of the active learner. `None` in a deserialized legacy
    /// state is normalized to explicit `legacyUnverified` during restore.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    active_asset: Option<AssetProvenanceV1>,
    /// Bounded most-recent administrative records (oldest to newest).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    admin_records: Vec<AdminRecordV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_rollback_policy_restored: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intelligence: Option<IntelligenceStateV1>,
    durable_sha256: String,
}

/// One bounded per-scope research-model state. Only the component selected by
/// the signed valueMode is initialized. Encoder parameters/config are shared
/// immutable configuration; the T2 online head and decision latents are mutable.
/// Fixed-budget four-target linear control. Layout is four row-major 25-input
/// heads (24 features + intercept), each with its own bias at index 24.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LinearMultiHeadV1 {
    weights: Vec<f64>,
    config: OptimizerConfig,
    optimizer: rill_intelligence::neural::AdaGrad,
}

impl LinearMultiHeadV1 {
    const LEN: usize = 4 * 25;

    fn new(config: OptimizerConfig) -> Result<Self, AdaptiveError> {
        config
            .validate()
            .map_err(|e| internal(&format!("optimizer config: {e}")))?;
        Ok(Self {
            weights: vec![0.0; Self::LEN],
            config,
            optimizer: rill_intelligence::neural::AdaGrad::new(Self::LEN),
        })
    }

    fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.weights.len() != Self::LEN || self.weights.iter().any(|v| !v.is_finite()) {
            return Err("invalid linear multi-head weights".into());
        }
        self.optimizer.validate_len(Self::LEN)
    }

    fn predict(&self, features: &[f64]) -> Result<(f64, f64, f64, f64), String> {
        self.validate()?;
        if features.len() != 24 || features.iter().any(|v| !v.is_finite()) {
            return Err("expected finite 24 features".into());
        }
        let mut output = [0.0; 4];
        for head in 0..4 {
            let mut logit = self.weights[head * 25 + 24];
            for i in 0..24 {
                logit += self.weights[head * 25 + i] * features[i];
            }
            output[head] = rill_intelligence::neural::common::sigmoid(logit);
        }
        Ok((output[0], output[1], 1.5 * output[2], output[3]))
    }

    fn train(
        &mut self,
        features: &[f64],
        targets: &AdaptiveOutcomeV1,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        if !weight.is_finite() || weight < 0.0 {
            return Err("invalid sample weight".into());
        }
        if features.len() != 24 {
            return Err("expected 24 features".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        let observed = [
            targets.quality,
            targets.actual_cost,
            targets.actual_latency / 1.5,
            f64::from(targets.sla_timeout),
        ];
        let prediction = self.predict(features)?;
        let probabilities = [prediction.0, prediction.1, prediction.2 / 1.5, prediction.3];
        let mut gradient = vec![0.0; Self::LEN];
        for head in 0..4 {
            // Huber for quality/cost/latency and BCE for timeout.
            let derivative = if head < 3 {
                rill_intelligence::neural::common::huber_derivative(
                    probabilities[head] - observed[head],
                    self.config.huber_delta,
                ) * probabilities[head]
                    * (1.0 - probabilities[head])
            } else {
                probabilities[head] - observed[head]
            } * weight;
            for i in 0..24 {
                gradient[head * 25 + i] = derivative * features[i];
            }
            gradient[head * 25 + 24] = derivative;
        }
        let mut next = self.weights.clone();
        let step = self.optimizer.step(&mut next, &gradient, &self.config)?;
        self.weights = next;
        self.validate()?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    fn accepted_steps(&self) -> u64 {
        self.optimizer.accepted_steps
    }

    fn digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(rill_intelligence::neural::canonical::sha256_hex(
            &rill_intelligence::neural::canonical::canonical_json(&self.weights)?,
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct IntelligenceStateV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mlp: Option<TinyMlp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    multihead: Option<MultiHeadMlp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    linear_multihead: Option<LinearMultiHeadV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bandit: Option<DiscountedLinUcb>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    memory: Option<MultiScaleMemory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    history: Option<HistorySelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pooling: Option<HistoryPooling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    head: Option<OnlineHead>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_latents: Option<PendingLatentCache>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GoodCheckpointV1 {
    learner: SharedLearnerV1,
    epoch: u64,
    state_revision: u64,
    learning_updates: u64,
    marked_at_ms: u64,
    model_state_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_asset_identity: Option<String>,
    #[serde(
        default = "legacy_provenance_status",
        skip_serializing_if = "is_legacy_status"
    )]
    source_provenance_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_distribution_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_model_state_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_handler_module_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    policy_restored: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    policy: Option<PolicyCheckpointV1>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdaptiveRuntimeSnapshotV1 {
    pub format_version: u32,
    pub model_identity: String,
    pub feature_schema_hash: String,
    pub reward_spec: String,
    pub encoder_id: String,
    pub encoder_version: String,
    pub projection_hash: String,
    pub configuration_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_identity: Option<String>,
    partitions: Vec<(AdaptiveScopeV1, PartitionStateV1)>,
    pub checksum_sha256: String,
}

#[derive(Debug, Clone)]
pub struct AdaptiveRuntimeConfigV1 {
    pub model_identity: String,
    pub feature_schema_hash: String,
    pub reward_spec: String,
    pub encoder_id: String,
    pub encoder_version: String,
    pub projection_hash: String,
    /// SHA-256 of the exact signed configuration bytes when loaded from a
    /// Preview model pack. Unit tests may use the canonical JSON config.
    pub configuration_sha256: String,
    /// Immutable digest of the exact signed initial model state, parsed
    /// configuration bytes and optional handler module. `None` is restricted
    /// to unit/test constructions; CLI restoration requires a real digest.
    pub asset_identity: Option<String>,
    /// Semantic identity version used by the CLI asset constructor.
    pub asset_identity_version: String,
    /// Exact v1 identity including ZIP bytes, accepted only by the explicit
    /// verified-asset migration path and never as the new canonical identity.
    pub legacy_asset_identity: Option<String>,
    pub execution_mode: String,
    pub handler_module_sha256: Option<String>,
    /// Original pack digest, retained for audit only and never substituted
    /// for semantic asset identity.
    pub distribution_sha256: Option<String>,
    pub manifest_canonical_sha256: Option<String>,
    pub model_state_sha256: Option<String>,
    /// Optional signed pack that must match every applicable scope's active
    /// provenance during startup. It does not replace the initial A anchor.
    pub active_asset_identity: Option<String>,
    pub feature_count: usize,
    /// When true, learner predicts reward minus `routing_heuristic_v4` and
    /// selection adds that fixed baseline. Bound to the signed configuration.
    pub residual_heuristic: bool,
    /// Legacy three-mode compatibility switch. false freezes only the
    /// learner/optimizer ("frozen weights"); risk/support/recovery may still
    /// adapt. Use `frozen_policy` for the H07 completely frozen policy.
    pub learning_enabled: bool,
    /// H07 full policy freeze: no learner, optimizer, drift, risk, support,
    /// recovery or adaptive probe-selection mutation. Ledger, receive clock,
    /// revision and the fixed step-based probe schedule still advance.
    pub frozen_policy: bool,
    /// `shared` preserves the original global linear scorer. `actionEwma`
    /// and `contextEwma` use only selected-feedback local reward estimates on
    /// top of the fixed heuristic for unobserved action/context keys. The
    /// v8.3 research modes are explicitly opt-in through signed configuration.
    pub value_mode: String,
    pub intelligence: Option<serde_json::Value>,
    /// Immutable temporal encoder for T1/T2, bound to configuration.
    pub temporal_encoder: Option<TemporalTinyTransformer>,
    /// Independent no-attention model for HistoryPooling.
    pub pooling_model: Option<HistoryPooling>,
    /// Fixed signed scalar readout for T1; never online-updated.
    pub temporal_fixed_head: Option<OnlineHead>,
    pub pool_mode: PoolMode,
    /// Canonical output/prior contract for the active neural research mode.
    pub research_semantics: Option<ResearchSemantics>,
    /// During the bounded post-negative recovery window, prefer a fresh
    /// positive exploit over an authorized least-support probe.
    pub recovery_exploit_first: bool,
    /// Experimental: use a host-authorized probe outside the fixed cadence
    /// when no positive exploit exists or recovery is active. The per-window
    /// cap, risk blocks and host authorization still apply.
    pub recovery_opportunistic_probe: bool,
    /// Explicit event-time scale for short-term risk/value adaptation. The
    /// default preserves the v6 synthetic evaluation profile. Real-agent
    /// profiles are configuration hypotheses pending consumer data.
    pub temporal_profile: String,
    pub risk_half_life_ms: u64,
    pub stale_after_ms: u64,
    pub late_feedback_boost: f64,
    pub ttl_ms: u64,
    pub max_pending: usize,
    pub max_records: usize,
    /// Hard upper bound on request correlation entries per scope. Pending
    /// decide pins can temporarily reach max_pending plus the retention bound.
    pub max_requests: usize,
    /// Number of most recent unpinned terminal correlations retained per
    /// scope. Must leave room for every pending decision pin.
    pub request_retention: usize,
    pub max_snapshot_bytes: usize,
    pub max_future_skew_ms: u64,
}

impl AdaptiveRuntimeConfigV1 {
    pub fn new(model_identity: String, feature_schema_hash: String, reward_spec: String) -> Self {
        Self {
            model_identity,
            feature_schema_hash,
            reward_spec,
            encoder_id: "identity".into(),
            encoder_version: "1".into(),
            projection_hash: "00".repeat(32),
            configuration_sha256: String::new(),
            asset_identity: None,
            asset_identity_version: "unit-test".into(),
            legacy_asset_identity: None,
            execution_mode: "native".into(),
            handler_module_sha256: None,
            distribution_sha256: None,
            manifest_canonical_sha256: None,
            model_state_sha256: None,
            active_asset_identity: None,
            feature_count: 24,
            residual_heuristic: false,
            learning_enabled: true,
            frozen_policy: false,
            value_mode: "shared".into(),
            intelligence: None,
            temporal_encoder: None,
            pooling_model: None,
            temporal_fixed_head: None,
            pool_mode: PoolMode::Query,
            research_semantics: None,
            recovery_exploit_first: false,
            recovery_opportunistic_probe: false,
            temporal_profile: "evaluationV6".into(),
            risk_half_life_ms: RISK_HALF_LIFE_MS as u64,
            stale_after_ms: RISK_HALF_LIFE_MS as u64,
            late_feedback_boost: 1.5,
            ttl_ms: DEFAULT_DECISION_TTL_MS,
            max_pending: DEFAULT_MAX_PENDING,
            max_records: DEFAULT_MAX_RECORDS,
            max_requests: DEFAULT_MAX_REQUESTS,
            request_retention: DEFAULT_REQUEST_RETENTION,
            max_snapshot_bytes: DEFAULT_MAX_SNAPSHOT_BYTES,
            max_future_skew_ms: 250,
        }
    }

    fn validate(&self) -> Result<(), AdaptiveError> {
        if self.model_identity.is_empty()
            || self.model_identity.len() > 128
            || self.feature_schema_hash.len() != 64
            || !self
                .feature_schema_hash
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            || self.reward_spec.is_empty()
            || self.reward_spec.len() > 96
            || self.encoder_id.is_empty()
            || self.encoder_id.len() > 96
            || self.encoder_version.is_empty()
            || self.encoder_version.len() > 48
            || !is_sha256_hex(&self.projection_hash)
            || (!self.configuration_sha256.is_empty() && !is_sha256_hex(&self.configuration_sha256))
            || (self
                .asset_identity
                .as_deref()
                .is_some_and(|v| !is_sha256_hex(v)))
            || self.feature_count == 0
            || self.feature_count > 128
            || (self.residual_heuristic && self.feature_count != 24)
            || !matches!(
                self.value_mode.as_str(),
                "shared" | "actionEwma" | "contextEwma" | "blendedEwma"
                    | "strongRecovery" | "adaptiveMemory" | "discountedBandit"
                    | "tinyMlp" | "linearMultiHead" | "tinyMlpMultiHead"
                    | "historyPooling" | "temporalT1" | "temporalT2"
            )
            || (self.intelligence.is_some()
                && IntelligenceKind::parse(&self.value_mode).is_none())
            || (self.frozen_policy && self.value_mode != "shared")
            || !matches!(
                self.temporal_profile.as_str(),
                "evaluationV6" | "agentToolCallsV1" | "longRunningTasksV1" | "customV1"
            )
            || self.risk_half_life_ms == 0
            || self.risk_half_life_ms > 86_400_000
            || self.stale_after_ms == 0
            || self.stale_after_ms > 604_800_000
            || !self.late_feedback_boost.is_finite()
            || !(0.0..=2.0).contains(&self.late_feedback_boost)
            || self.ttl_ms == 0
            // staleAfterMs is the longest observation window assumed by the
            // temporal profile. A shorter decision TTL would reject legitimate
            // late outcomes before that profile can use them. TTL stays an
            // explicit signed value; presets never rewrite it implicitly.
            || self.ttl_ms < self.stale_after_ms
            || self.max_pending == 0
            || self.max_records < self.max_pending
            || self.request_retention == 0
            || self.request_retention > self.max_requests
            || self.max_requests < self.max_pending.saturating_add(self.request_retention)
            || self.max_snapshot_bytes < 64 * 1024
            || match self.temporal_profile.as_str() {
                "evaluationV6" => {
                    self.risk_half_life_ms != 1_600
                        || self.stale_after_ms != 1_600
                        || self.late_feedback_boost != 1.5
                }
                "agentToolCallsV1" => {
                    self.risk_half_life_ms != 60_000
                        || self.stale_after_ms != 300_000
                        || self.late_feedback_boost != 1.0
                }
                "longRunningTasksV1" => {
                    self.risk_half_life_ms != 900_000
                        || self.stale_after_ms != 3_600_000
                        || self.late_feedback_boost != 1.0
                }
                "customV1" => false,
                _ => unreachable!("temporal profile was checked above"),
            }
        {
            return Err(AdaptiveError::new(
                "invalid_config",
                "invalid adaptive resource/identity config or temporal preset values",
                false,
            ));
        }
        validate_intelligence_config(self)
    }
}

/// Execution seam for the same shared learner. Native is the default; the
/// signed ABI2 component implements the same state-in/state-out contract.
pub trait AdaptiveLearnerExecutorV1: Send + Sync + std::fmt::Debug {
    fn predict(&self, learner: &SharedLearnerV1, features: &[f64]) -> Result<f64, AdaptiveError>;
    fn learn(
        &self,
        learner: &SharedLearnerV1,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<SharedLearnerV1, AdaptiveError>;
}

#[derive(Debug)]
pub struct NativeAdaptiveLearnerExecutorV1;

impl AdaptiveLearnerExecutorV1 for NativeAdaptiveLearnerExecutorV1 {
    fn predict(&self, learner: &SharedLearnerV1, features: &[f64]) -> Result<f64, AdaptiveError> {
        learner
            .predict(features)
            .map_err(|e| AdaptiveError::new("prediction_failed", e.to_string(), false))
    }
    fn learn(
        &self,
        learner: &SharedLearnerV1,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<SharedLearnerV1, AdaptiveError> {
        let mut next = learner.clone();
        next.learn_weighted(features, target, weight)
            .map_err(|e| AdaptiveError::new("learner_rejected", e.to_string(), false))?;
        Ok(next)
    }
}

struct MutationContext<'a> {
    replayed: &'a mut bool,
    admitted_decide_sequence: Option<u64>,
}

#[derive(Debug)]
pub struct AdaptiveRuntimeEngineV1 {
    config: AdaptiveRuntimeConfigV1,
    initial_learner: SharedLearnerV1,
    initial_drift: PageHinkley,
    executor: Option<std::sync::Arc<dyn AdaptiveLearnerExecutorV1>>,
    state: std::sync::Mutex<AdaptiveRuntimeSnapshotV1>,
    /// A persist error is ambiguous: write+fsync may have failed before
    /// rename, or directory fsync may have failed after rename. Never expose
    /// the pre-commit in-memory state as authoritative after that point.
    commit_unknown: std::sync::atomic::AtomicBool,
}

impl AdaptiveRuntimeEngineV1 {
    pub fn new(
        config: AdaptiveRuntimeConfigV1,
        initial_learner: SharedLearnerV1,
    ) -> Result<Self, AdaptiveError> {
        config.validate()?;
        let mut config = config;
        if let Some(
            kind @ (IntelligenceKind::HistoryPooling
            | IntelligenceKind::TemporalT1
            | IntelligenceKind::TemporalT2),
        ) = IntelligenceKind::parse(&config.value_mode)
        {
            let intelligence_config = parse_intelligence_config(config.intelligence.as_ref())?;
            let semantics = canonical_semantics(kind, &intelligence_config)?;
            config.research_semantics = Some(semantics.clone());
            config.residual_heuristic = semantics.output_mode().map_err(intelligence_error)?
                == rill_intelligence::neural::OutputMode::Residual;
            if kind == IntelligenceKind::HistoryPooling {
                config.pooling_model = Some(load_pooling(&config)?);
                config.pool_mode = PoolMode::Query;
            } else {
                let encoder = load_temporal_encoder(&config)?;
                config.temporal_fixed_head = if kind == IntelligenceKind::TemporalT1 {
                    if intelligence_config.head_state.is_some()
                        || intelligence_config.head_parameters.is_some()
                    {
                        return Err(intelligence_error("T1 cannot load a separate online head"));
                    }
                    Some(encoder.online_head().map_err(|e| intelligence_error(e))?)
                } else {
                    None
                };
                config.pool_mode =
                    PoolMode::parse(&semantics.representation).map_err(intelligence_error)?;
                config.temporal_encoder = Some(encoder);
            }
        }
        if config.feature_count != initial_learner.feature_count() {
            return Err(AdaptiveError::new(
                "feature_mismatch",
                "configured feature count does not match initial learner",
                false,
            ));
        }
        let drift = new_drift()?;
        let engine = Self {
            config: config.clone(),
            initial_learner: initial_learner.clone(),
            initial_drift: drift.clone(),
            executor: None,
            commit_unknown: std::sync::atomic::AtomicBool::new(false),
            state: std::sync::Mutex::new(AdaptiveRuntimeSnapshotV1 {
                format_version: ADAPTIVE_STATE_FORMAT_V1,
                model_identity: config.model_identity.clone(),
                feature_schema_hash: config.feature_schema_hash.clone(),
                reward_spec: config.reward_spec.clone(),
                encoder_id: config.encoder_id.clone(),
                encoder_version: config.encoder_version.clone(),
                projection_hash: config.projection_hash.clone(),
                configuration_sha256: config.configuration_sha256.clone(),
                asset_identity: config.asset_identity.clone(),
                partitions: Vec::new(),
                checksum_sha256: String::new(),
            }),
        };
        {
            let mut state = engine
                .state
                .lock()
                .map_err(|_| internal("state lock poisoned"))?;
            state.checksum_sha256 = snapshot_checksum(&state)?;
        }
        Ok(engine)
    }

    /// Parse an explicit local-adapter scope override. This is addressing,
    /// not authentication; mutually untrusted hosts need separate processes,
    /// OS identities and state directories.
    pub fn scope_for_request(
        &self,
        default: &AdaptiveScopeV1,
        value: Option<&serde_json::Value>,
    ) -> Result<AdaptiveScopeV1, AdaptiveError> {
        let Some(value) = value else {
            return Ok(default.clone());
        };
        let object = value
            .as_object()
            .ok_or_else(|| AdaptiveError::new("invalid_scope", "scope must be an object", false))?;
        if object.len() != 2 {
            return Err(AdaptiveError::new(
                "invalid_scope",
                "scope requires clientIdentityName and partitionKey",
                false,
            ));
        }
        let client = object
            .get("clientIdentityName")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AdaptiveError::new("invalid_scope", "clientIdentityName", false))?;
        let partition = object
            .get("partitionKey")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AdaptiveError::new("invalid_scope", "partitionKey", false))?;
        AdaptiveScopeV1::new(client, partition)
    }

    pub fn with_executor(
        mut self,
        executor: std::sync::Arc<dyn AdaptiveLearnerExecutorV1>,
    ) -> Self {
        self.executor = Some(executor);
        self
    }

    fn predict(&self, learner: &SharedLearnerV1, features: &[f64]) -> Result<f64, AdaptiveError> {
        match &self.executor {
            Some(executor) => executor.predict(learner, features),
            None => NativeAdaptiveLearnerExecutorV1.predict(learner, features),
        }
    }

    fn learn(
        &self,
        learner: &SharedLearnerV1,
        features: &[f64],
        target: f64,
        weight: f64,
    ) -> Result<SharedLearnerV1, AdaptiveError> {
        match &self.executor {
            Some(executor) => executor.learn(learner, features, target, weight),
            None => NativeAdaptiveLearnerExecutorV1.learn(learner, features, target, weight),
        }
    }

    pub fn config(&self) -> &AdaptiveRuntimeConfigV1 {
        &self.config
    }

    fn initial_partition(&self) -> Result<PartitionStateV1, AdaptiveError> {
        let mut partition = PartitionStateV1 {
            epoch: 1,
            revision: 0,
            next_sequence: 1,
            next_request_sequence: 1,
            next_decide_request_sequence: 1,
            decisions_seen: 0,
            last_received_at_ms: 0,
            probe_window: 0,
            probes_in_window: 0,
            recovery_until_decision: 0,
            drift: self.initial_drift.clone(),
            learner: self.initial_learner.clone(),
            risk_stats: BTreeMap::new(),
            action_values: BTreeMap::new(),
            action_support: BTreeMap::new(),
            recovery_last_seen: BTreeMap::new(),
            risk_observation_updates: 0,
            last_temporal_decision_epoch: 0,
            last_temporal_decision_sequence: 0,
            records: BTreeMap::new(),
            requests: BTreeMap::new(),
            retained_floor: 1,
            previous_good: None,
            active_asset: Some(AssetProvenanceV1 {
                execution_mode: self.config.execution_mode.clone(),
                handler_module_sha256: self.config.handler_module_sha256.clone(),
                provenance_status: if self.config.asset_identity.is_some() {
                    "initialVerified".into()
                } else {
                    "unverifiedTest".into()
                },
                asset_identity: self.config.asset_identity.clone(),
                distribution_sha256: self.config.distribution_sha256.clone(),
                manifest_canonical_sha256: self.config.manifest_canonical_sha256.clone(),
                model_state_sha256: self.config.model_state_sha256.clone(),
                learner_canonical_sha256: learner_state_digest(&self.initial_learner)?,
                optimizer_contract: optimizer_contract(&self.initial_learner)?,
                loss_contract: loss_contract(&self.initial_learner)?,
                activated_at_ms: 0,
                epoch: 1,
                state_revision: 0,
            }),
            admin_records: Vec::new(),
            last_rollback_policy_restored: None,
            intelligence: new_intelligence_state(&self.config)?,
            durable_sha256: String::new(),
        };
        partition.durable_sha256 = partition_digest(&partition)?;
        Ok(partition)
    }

    /// Return initial evidence without creating a scope.
    pub fn initial_evidence(
        &self,
        scope: &AdaptiveScopeV1,
    ) -> Result<EvidenceStateV1, AdaptiveError> {
        scope.validate()?;
        let partition = self.initial_partition()?;
        Ok(self.evidence(&partition))
    }

    /// Initial independent neural evidence without creating a scope. Its
    /// durable digest is exactly the one produced by actual scope initialization.
    pub fn initial_neural_evidence(
        &self,
        scope: &AdaptiveScopeV1,
    ) -> Result<NeuralEvidenceV1, AdaptiveError> {
        scope.validate()?;
        let partition = self.initial_partition()?;
        self.neural_evidence(&partition)
    }

    pub fn inspect_neural(
        &self,
        scope: &AdaptiveScopeV1,
    ) -> Result<NeuralEvidenceV1, AdaptiveError> {
        let state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        self.ensure_commit_known_locked()?;
        let partition = state
            .partitions
            .iter()
            .find(|(existing, _)| existing == scope)
            .map(|(_, p)| p)
            .ok_or_else(|| {
                AdaptiveError::new(
                    "unknown_scope",
                    "scope has no initialized durable state",
                    false,
                )
            })?;
        self.neural_evidence(partition)
    }

    pub fn initialize_scope<F>(
        &self,
        scope: &AdaptiveScopeV1,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        scope.validate()?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        self.ensure_commit_known_locked()?;
        if let Some((_, partition)) = state
            .partitions
            .iter()
            .find(|(existing, _)| existing == scope)
        {
            return Ok(self.evidence(partition));
        }
        if state.partitions.len() >= 64 {
            return Err(AdaptiveError::new(
                "capacity_exceeded",
                "partition capacity exhausted",
                true,
            ));
        }
        let partition = self.initial_partition()?;
        let evidence = self.evidence(&partition);
        state.partitions.push((scope.clone(), partition));
        sort_partitions(&mut state);
        self.commit_locked(&mut state, persist)?;
        Ok(evidence)
    }

    fn ensure_commit_known_locked(&self) -> Result<(), AdaptiveError> {
        if self
            .commit_unknown
            .load(std::sync::atomic::Ordering::Acquire)
        {
            Err(AdaptiveError::new(
                "commit_unknown_restart_required",
                "a previous durable commit outcome is ambiguous; restart and reconcile from the verified state file",
                true,
            ))
        } else {
            Ok(())
        }
    }

    pub fn inspect(&self, scope: &AdaptiveScopeV1) -> Result<EvidenceStateV1, AdaptiveError> {
        let state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        self.ensure_commit_known_locked()?;
        state
            .partitions
            .iter()
            .find(|(existing, _)| existing == scope)
            .map(|(_, p)| self.evidence(p))
            .ok_or_else(|| {
                AdaptiveError::new(
                    "unknown_scope",
                    "scope has no initialized durable state",
                    false,
                )
            })
    }

    pub fn last_logical_now(&self, scope: &AdaptiveScopeV1) -> Result<Option<u64>, AdaptiveError> {
        let state = self.state.lock().map_err(|_| internal("lock"))?;
        self.ensure_commit_known_locked()?;
        Ok(state
            .partitions
            .iter()
            .find(|(s, _)| s == scope)
            .map(|(_, p)| p.last_received_at_ms)
            .filter(|value| *value > 0))
    }

    /// Export the last published candidate for offline recovery/diagnostics.
    /// After an ambiguous commit this is explicitly not reliable Evidence;
    /// callers must inspect the verified durable file before continuing.
    pub fn export_snapshot(&self) -> Result<AdaptiveRuntimeSnapshotV1, AdaptiveError> {
        let state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        Ok(state.clone())
    }

    pub fn restore_snapshot(
        &self,
        snapshot: AdaptiveRuntimeSnapshotV1,
    ) -> Result<(), AdaptiveError> {
        self.restore_snapshot_mode(snapshot, false)
    }

    /// Explicit one-way migration for pre-asset-identity adaptive candidate
    /// snapshots. All existing identities, checksums and ledger semantics are
    /// validated before the single new field is attached.
    pub fn restore_snapshot_migrating_asset(
        &self,
        snapshot: AdaptiveRuntimeSnapshotV1,
    ) -> Result<(), AdaptiveError> {
        self.restore_snapshot_mode(snapshot, true)
    }

    fn restore_snapshot_mode(
        &self,
        mut snapshot: AdaptiveRuntimeSnapshotV1,
        migrate_missing_asset: bool,
    ) -> Result<(), AdaptiveError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        let legacy_v1_match = self
            .config
            .legacy_asset_identity
            .as_ref()
            .is_some_and(|old| snapshot.asset_identity.as_ref() == Some(old));
        let migrating = migrate_missing_asset
            && self.config.asset_identity.is_some()
            && ((snapshot.asset_identity.is_none()) || legacy_v1_match);
        if migrating && legacy_v1_match {
            // Verify the complete old state against its exact v1 identity
            // before rebinding the top-level initial asset to semantic v2.
            self.validate_snapshot_for_migration(
                &snapshot,
                self.config.legacy_asset_identity.as_ref(),
            )?;
        } else if migrating {
            // Validate the exact pre-asset bytes before changing any identity.
            self.validate_snapshot_for_migration(&snapshot, None)?;
        } else {
            self.validate_snapshot(&snapshot)?;
        }
        // Old partitions have no active source. Normalize only after the
        // original checksum, partition digest, learner and ledger validate.
        // The initial A identity is deliberately not copied into these
        // fields: a legacy state may already have been promoted.
        let mut normalized = false;
        for (_, p) in &mut snapshot.partitions {
            // Zero ordering fields are the documented legacy representation.
            // They do not force a rewrite on read-only restart inspection; the
            // next committed observation supplies epoch/sequence explicitly.
            if p.active_asset.is_none() {
                p.active_asset = Some(AssetProvenanceV1 {
                    execution_mode: self.config.execution_mode.clone(),
                    handler_module_sha256: self.config.handler_module_sha256.clone(),
                    provenance_status: "legacyUnverified".into(),
                    asset_identity: None,
                    distribution_sha256: None,
                    manifest_canonical_sha256: None,
                    model_state_sha256: None,
                    learner_canonical_sha256: learner_state_digest(&p.learner)?,
                    optimizer_contract: optimizer_contract(&p.learner)?,
                    loss_contract: loss_contract(&p.learner)?,
                    activated_at_ms: 0,
                    epoch: p.epoch,
                    state_revision: p.revision,
                });
                normalized = true;
            }
            for record in &p.admin_records {
                if record.kind == "rollback" && record.policy_restored == Some(false) {
                    p.last_rollback_policy_restored = Some(false);
                }
            }
            if migrating
                && let Some(good) = &mut p.previous_good
                && good.source_provenance_status == "legacyUnverified"
                && (good.source_asset_identity.is_some()
                    || good.source_distribution_sha256.is_some()
                    || good.source_manifest_sha256.is_some()
                    || good.source_model_state_sha256.is_some()
                    || good.source_handler_module_sha256.is_some())
            {
                // Old mark-good could contain the initial A even after
                // B was active. Preserve only "unknown", not a false
                // verified provenance claim.
                good.source_asset_identity = None;
                good.source_distribution_sha256 = None;
                good.source_manifest_sha256 = None;
                good.source_model_state_sha256 = None;
                good.source_handler_module_sha256 = None;
                normalized = true;
            }
            if normalized {
                p.durable_sha256 = partition_digest(p)?;
            }
        }
        if migrating || normalized {
            snapshot.asset_identity = self.config.asset_identity.clone();
            snapshot.checksum_sha256 = snapshot_checksum(&snapshot)?;
        }
        // Validate normalized provenance/digests and the optional explicitly
        // supplied active pack before publishing the restored state.
        self.validate_snapshot(&snapshot)?;
        if let Some(expected_active) = &self.config.active_asset_identity {
            for (scope, p) in &snapshot.partitions {
                let actual = p
                    .active_asset
                    .as_ref()
                    .and_then(|a| a.asset_identity.as_ref());
                if actual != Some(expected_active) {
                    return Err(AdaptiveError::new(
                        "active_asset_mismatch",
                        format!(
                            "active-model does not match verified active provenance for scope {}:{}; use the initial model as the trust anchor for mixed/legacy scopes",
                            scope.client_identity_name, scope.partition_key
                        ),
                        false,
                    ));
                }
            }
        }
        *state = snapshot;
        self.commit_unknown
            .store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub fn restore_json(&self, bytes: &[u8]) -> Result<(), AdaptiveError> {
        if bytes.len() > self.config.max_snapshot_bytes {
            return Err(AdaptiveError::new(
                "state_too_large",
                "state exceeds bounded read limit",
                false,
            ));
        }
        let snapshot: AdaptiveRuntimeSnapshotV1 = serde_json::from_slice(bytes)
            .map_err(|e| AdaptiveError::new("invalid_state", format!("state JSON: {e}"), false))?;
        self.restore_snapshot(snapshot)
    }

    pub fn handle<F>(
        &self,
        scope: &AdaptiveScopeV1,
        request_id: &str,
        method: AdaptiveMethodV1,
        now_ms: u64,
        persist: F,
    ) -> Result<AdaptiveReplyV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        validate_request_id(request_id)?;
        scope.validate()?;
        let read_only = matches!(
            method,
            AdaptiveMethodV1::Inspect
                | AdaptiveMethodV1::InspectNeural
                | AdaptiveMethodV1::Handshake
                | AdaptiveMethodV1::Health
                | AdaptiveMethodV1::Predict { .. }
                | AdaptiveMethodV1::Diagnostics
        );
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
        self.ensure_commit_known_locked()?;
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| {
                AdaptiveError::new(
                    "unknown_scope",
                    "scope has no initialized durable state",
                    false,
                )
            })?;
        if read_only {
            let partition = &state.partitions[index].1;
            return self.read_only(scope, partition, method, now_ms);
        }

        // Work on a candidate copy while holding the transaction lock. A
        // validation error leaves business state untouched; a persist error
        // poisons commit outcomes and requires verified restart.
        let mut candidate = state.clone();
        let effective_now = candidate.partitions[index]
            .1
            .last_received_at_ms
            .max(now_ms);
        candidate.partitions[index].1.last_received_at_ms = effective_now;
        let expired = {
            let partition = &mut candidate.partitions[index].1;
            self.expire_pending(partition, effective_now)?
        };
        // If the request later fails, persist only the already-performed
        // expiry/receive-time transition, never a partially computed policy
        // mutation from the failed request.
        let expiry_only = if expired > 0 {
            Some(candidate.clone())
        } else {
            None
        };
        let partition = &mut candidate.partitions[index].1;
        if matches!(method, AdaptiveMethodV1::Query { .. }) {
            if expired == 0 {
                return self.read_only(scope, partition, method, effective_now);
            }
            partition.revision = partition.revision.checked_add(1).ok_or_else(|| {
                AdaptiveError::new("revision_overflow", "state revision overflow", false)
            })?;
            self.finalize_partition(partition)?;
            let mut reply = self.read_only(scope, partition, method, effective_now)?;
            set_reply_evidence(&mut reply, self.evidence(partition));
            sort_partitions(&mut candidate);
            self.commit_locked(&mut candidate, persist)?;
            *state = candidate;
            return Ok(reply);
        }
        let before_revision = partition.revision;
        let mut replayed = false;
        // Preview request identity is scoped and monotonic. Existing retained
        // IDs may be retried by exact value; a previously unseen ID must prove
        // that its sequence is at/above the durable high-water mark. This is
        // checked before method-specific selection or learning mutations.
        if let AdaptiveMethodV1::Feedback {
            request_id: inner, ..
        } = &method
            && inner != request_id
        {
            return Err(AdaptiveError::new(
                "request_identity_mismatch",
                "outer request_id and feedback.request_id must be identical",
                false,
            ));
        }
        let mut admitted_decide_sequence = None;
        if matches!(method, AdaptiveMethodV1::Decide { .. })
            && !partition.requests.contains_key(request_id)
        {
            if let Some(sequence) = parse_request_id(scope, request_id, partition.epoch)? {
                if sequence == u64::MAX {
                    return Err(AdaptiveError::new(
                        "request_sequence_exhausted",
                        "Decide request sequence has no successor; advance the administrative epoch",
                        false,
                    ));
                }
                if sequence < partition.next_decide_request_sequence {
                    return Err(AdaptiveError::new(
                        "stale_request",
                        "Decide request sequence is below the durable replay boundary",
                        false,
                    ));
                }
                admitted_decide_sequence = Some(sequence);
            } else {
                return Err(AdaptiveError::new(
                    "invalid_request_id",
                    "new Decide requests must use r-<epoch>-<sequence>-<scope>; opaque IDs are replay-only while retained",
                    false,
                ));
            }
        }
        let mutation = self.mutate(
            scope,
            partition,
            request_id,
            method,
            effective_now,
            MutationContext {
                replayed: &mut replayed,
                admitted_decide_sequence,
            },
        );
        let mut reply = match mutation {
            Ok(reply) => reply,
            Err(error) => {
                if let Some(mut cleanup) = expiry_only {
                    let cleanup_partition = &mut cleanup.partitions[index].1;
                    cleanup_partition.revision =
                        cleanup_partition.revision.checked_add(1).ok_or_else(|| {
                            AdaptiveError::new(
                                "revision_overflow",
                                "state revision overflow",
                                false,
                            )
                        })?;
                    self.finalize_partition(cleanup_partition)?;
                    sort_partitions(&mut cleanup);
                    self.commit_locked(&mut cleanup, persist)?;
                    *state = cleanup;
                }
                return Err(error);
            }
        };
        if replayed && partition.revision == before_revision && expired == 0 {
            // Exact idempotent replay: return the retained receipt without a
            // new revision, write or learning update. Lazy expiry may have
            // made a durable transition even when the replay itself fails.
            return Ok(reply);
        }
        partition.revision = partition.revision.checked_add(1).ok_or_else(|| {
            AdaptiveError::new("revision_overflow", "state revision overflow", false)
        })?;
        self.finalize_partition(partition)?;
        let evidence = self.evidence(partition);
        set_reply_evidence(&mut reply, evidence);
        sort_partitions(&mut candidate);
        self.commit_locked(&mut candidate, persist)?;
        *state = candidate;
        Ok(reply)
    }

    fn finalize_partition(&self, p: &mut PartitionStateV1) -> Result<(), AdaptiveError> {
        refresh_active_provenance(p)?;
        p.durable_sha256 = partition_digest(p)?;
        Ok(())
    }

    fn read_only(
        &self,
        scope: &AdaptiveScopeV1,
        partition: &PartitionStateV1,
        method: AdaptiveMethodV1,
        now_ms: u64,
    ) -> Result<AdaptiveReplyV1, AdaptiveError> {
        match method {
            AdaptiveMethodV1::Inspect => Ok(AdaptiveReplyV1::Evidence(self.evidence(partition))),
            AdaptiveMethodV1::InspectNeural => Ok(AdaptiveReplyV1::NeuralEvidence(
                self.neural_evidence(partition)?,
            )),
            AdaptiveMethodV1::Handshake => Ok(AdaptiveReplyV1::Diagnostics(serde_json::json!({
                "protocol": "rill-adaptive-v1", "capability": ADAPTIVE_CAPABILITY,
                "modelIdentity": self.config.model_identity,
                "assetIdentity": self.config.asset_identity,
                "initialAssetIdentity": self.config.asset_identity,
                "activeAssetIdentity": p_active_identity(partition),
                "activeProvenanceStatus": partition.active_asset.as_ref().map(|a| &a.provenance_status),
                "activePackRevalidatedThisProcess": self.config.active_asset_identity.is_some(),
                "featureSchemaHash": self.config.feature_schema_hash,
                "rewardSpec": self.config.reward_spec,
                "encoderId": self.config.encoder_id,
                "encoderVersion": self.config.encoder_version,
                "projectionHash": self.config.projection_hash,
                "configurationSha256": self.config.configuration_sha256,
                "featureCount": self.config.feature_count,
                "handlerApiVersion": 2, "stateSchemaVersion": ADAPTIVE_STATE_FORMAT_V1,
                "nextDecideRequestSequence": partition.next_decide_request_sequence,
                "decideRequestIdFormat": "r-<epoch>-<sequence>-<scope-namespace>",
                "residualHeuristic": self.config.residual_heuristic,
                "learningEnabled": self.config.learning_enabled,
                "learningMode": if self.config.frozen_policy { "policy" } else if self.config.learning_enabled { "weights" } else { "frozenWeights" },
                "valueMode": self.config.value_mode,
                "recoveryExploitFirst": self.config.recovery_exploit_first,
                "frozenPolicy": self.config.frozen_policy,
                "temporalProfile": self.config.temporal_profile,
                "temporalProfileQualification": if self.config.temporal_profile == "evaluationV6" { "frozen synthetic evaluation timing" } else { "candidate profile pending real consumer validation" },
                "lateFeedbackLearningBoost": self.config.late_feedback_boost,
                "riskModel": {
                    "version": "selected-action-context-ewma-v1",
                    "units": "normalized-v4; latency/cost actual minus decision-time estimate; SLA timeout separate",
                    "halfLifeMs": self.config.risk_half_life_ms,
                    "blockMinEffectiveObservations": RISK_BLOCK_MIN_EFFECTIVE_OBSERVATIONS,
                    "blockTimeoutRate": RISK_BLOCK_TIMEOUT_RATE,
                    "maxBuckets": MAX_POLICY_ENTRIES,
                },
                "scope": {"clientIdentityName": scope.client_identity_name, "partitionKey": scope.partition_key},
            }))),
            AdaptiveMethodV1::Health => {
                let pending = partition
                    .records
                    .values()
                    .filter(|r| r.status == "pending")
                    .count();
                let reclaimable_records = partition
                    .records
                    .values()
                    .filter(|r| r.status != "pending")
                    .count();
                let record_saturated =
                    partition.records.len() >= self.config.max_records && reclaimable_records == 0;
                let pending_saturated = pending >= self.config.max_pending;
                let saturated = record_saturated || pending_saturated;
                Ok(AdaptiveReplyV1::Diagnostics(serde_json::json!({
                    "healthy": !saturated,
                    "status": if saturated { "saturated" } else { "healthy" },
                    "modelIdentity": self.config.model_identity,
                    "scope": {"clientIdentityName": scope.client_identity_name, "partitionKey": scope.partition_key},
                    "epoch": partition.epoch,
                    "revision": partition.revision,
                    "durableSha256": partition.durable_sha256,
                    "pending": pending,
                    "retainedRecords": partition.records.len(),
                    "reclaimableRecords": reclaimable_records,
                    "learningUpdates": partition.learner.learning_updates(),
                    "limits": {
                        "maxPending": self.config.max_pending,
                        "maxRecords": self.config.max_records,
                        "maxSnapshotBytes": self.config.max_snapshot_bytes,
                    },
                    "pressure": {
                        "pendingSaturated": pending_saturated,
                        "recordsSaturated": record_saturated,
                    },
                })))
            }
            AdaptiveMethodV1::Predict { view } => {
                validate_view(&view)?;
                let selection = choose_action(
                    self,
                    partition,
                    &view,
                    false,
                    false,
                    self.config.residual_heuristic,
                    now_ms,
                )?;
                let action = selection.selected;
                Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                    decision_mode: if action.is_some() {
                        "exploit".into()
                    } else {
                        "defer".into()
                    },
                    action_id: action.map(|a| a.id),
                    decision_id: None,
                    state: self.evidence(partition),
                    policy: Some(selection.diagnostics),
                }))
            }
            AdaptiveMethodV1::Query {
                decision_id,
                request_id,
            } => {
                let effective_now = partition.last_received_at_ms.max(now_ms);
                let indexed = request_id
                    .as_deref()
                    .and_then(|id| partition.requests.get(id));
                if let (Some(requested), Some(entry)) = (decision_id.as_deref(), indexed)
                    && entry.decision_id.as_deref() != Some(requested)
                {
                    return Err(AdaptiveError::new(
                        "decision_request_mismatch",
                        "decision ID does not belong to the supplied request correlation ID",
                        false,
                    ));
                }
                let resolved_decision_id = decision_id
                    .clone()
                    .or_else(|| indexed.and_then(|entry| entry.decision_id.clone()));
                let record = resolved_decision_id
                    .as_deref()
                    .and_then(|id| self.find_record(scope, partition, id))
                    .or_else(|| {
                        // Correlation-only queries can find a retained record
                        // by its persistent sequence even after the ID parser
                        // rejects an old/current epoch mismatch. A defer has no
                        // decision identity and must not inherit a later
                        // selected record that reuses its sequence number.
                        indexed
                            .filter(|entry| entry.decision_id.is_some())
                            .and_then(|entry| partition.records.get(&entry.sequence))
                    });
                let status = if let Some(record) = record {
                    if record.status == "pending" && effective_now >= record.expires_at_ms {
                        "expired".to_owned()
                    } else {
                        record.status.clone()
                    }
                } else if resolved_decision_id.is_some() {
                    "unknown".into()
                } else if let Some(entry) = indexed {
                    if entry.decision_id.is_none() && entry.kind == "decide" {
                        "deferred".into()
                    } else {
                        "unknown".into()
                    }
                } else {
                    "unknown".into()
                };
                Ok(AdaptiveReplyV1::Query(QueryReceiptV1 {
                    status,
                    decision_id: resolved_decision_id,
                    action_id: record.and_then(|r| r.selected.as_ref().map(|a| a.id.clone())),
                    state: self.evidence(partition),
                    observation: record.and_then(|r| {
                        match (r.status.as_str(), &r.outcome, r.reward, r.outcome_time_ms) {
                            ("committed", Some(outcome), Some(reward), Some(time)) => {
                                Some(QueryObservationV1 {
                                    reward,
                                    outcome_time_ms: time,
                                    outcome: outcome.clone(),
                                    feedback_request_id: r
                                        .feedback_request_id
                                        .clone()
                                        .unwrap_or_default(),
                                    learning_update: r.learning_update,
                                    risk_update: r.risk_update,
                                    local_value_update: r.local_value_update,
                                    intelligence_update: r.intelligence_update.clone(),
                                })
                            }
                            _ => None,
                        }
                    }),
                    risk_observation_updates: partition.risk_observation_updates,
                    policy_digest: policy_digest(partition)?,
                }))
            }
            AdaptiveMethodV1::Diagnostics => Ok(AdaptiveReplyV1::Diagnostics(serde_json::json!({
                "epoch": partition.epoch,
                "revision": partition.revision,
                "decisionsSeen": partition.decisions_seen,
                "pending": partition.records.values().filter(|r| r.status == "pending").count(),
                "retainedRecords": partition.records.len(),
                "retainedFloor": partition.retained_floor,
                "learningUpdates": partition.learner.learning_updates(),
                "optimizerSamples": partition.learner.model().samples_seen(),
                "riskObservationUpdates": partition.risk_observation_updates,
                "riskBuckets": partition.risk_stats.len(),
                "riskStats": partition.risk_stats.values().cloned().collect::<Vec<_>>(),
                "actionValueBuckets": partition.action_values.len(),
                "actionValues": partition.action_values.values().cloned().collect::<Vec<_>>(),
                "policyDigest": policy_digest(partition)?,
                "learningMode": if self.config.frozen_policy { "policy" } else if self.config.learning_enabled { "weights" } else { "frozenWeights" },
                "driftLevel": format!("{:?}", partition.drift.level()),
                "recoveryActive": partition.decisions_seen <= partition.recovery_until_decision,
                "recoveryUntilDecision": partition.recovery_until_decision,
                "probeWindow": partition.probe_window,
                "probesInWindow": partition.probes_in_window,
                "probeIntervalDecisions": PROBE_INTERVAL_DECISIONS,
                "probeWindowDecisions": PROBE_WINDOW_DECISIONS,
                "probeCapPerWindow": MAX_PROBES_PER_WINDOW,
                "durableSha256": partition.durable_sha256,
                "initialAssetIdentity": self.config.asset_identity,
                "activeAsset": partition.active_asset,
                "activePackRevalidatedThisProcess": self.config.active_asset_identity.is_some(),
                "activeProvenanceNotice": if self.config.active_asset_identity.is_some() { "activeSignedPackVerifiedAtStartup" } else { "activeProvenancePersisted; activePackNotRevalidatedThisProcess" },
                "lastRollbackPolicyRestored": partition.last_rollback_policy_restored,
                "adminRecords": partition.admin_records,
            }))),
            _ => Err(internal("non-readonly method dispatched incorrectly")),
        }
    }

    fn mutate(
        &self,
        scope: &AdaptiveScopeV1,
        p: &mut PartitionStateV1,
        request_id: &str,
        method: AdaptiveMethodV1,
        now_ms: u64,
        context: MutationContext<'_>,
    ) -> Result<AdaptiveReplyV1, AdaptiveError> {
        match method {
            AdaptiveMethodV1::Decide {
                view,
                probe_allowed,
            } => {
                validate_view(&view)?;
                let request_hash = decide_request_hash(scope, &view, probe_allowed)?;
                if let Some(existing) = p.requests.get(request_id) {
                    if existing.kind != "decide" || existing.request_hash != request_hash {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "request id reused with different payload",
                            false,
                        ));
                    }
                    let sequence = existing.sequence;
                    if let Some(record) = p.records.get_mut(&sequence) {
                        if record.status == "pending" && now_ms >= record.expires_at_ms {
                            discard_decision_latent(&mut p.intelligence, record);
                            record.status = "expired".into();
                        }
                        if record.status != "pending" {
                            let code = match record.status.as_str() {
                                "expired" => "expired_decision",
                                "cancelled" => "decision_cancelled",
                                "committed" => "decision_already_committed",
                                _ => "decision_not_redeemable",
                            };
                            unpin_decision_requests(p, sequence);
                            return Err(AdaptiveError::new(
                                code,
                                "historical decide receipt is not a new execution authorization",
                                false,
                            ));
                        }
                        *context.replayed = true;
                        let action_id = record.selected.as_ref().map(|a| a.id.clone());
                        let decision_id = record.decision_id.clone();
                        let decision_mode = record_decision_mode(record);
                        return Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                            action_id,
                            decision_id: Some(decision_id),
                            state: self.evidence(p),
                            decision_mode,
                            policy: None,
                        }));
                    }
                    if existing.decision_id.is_none() {
                        // A committed defer intentionally has no record or
                        // pending reservation. Its stable request index is the
                        // receipt; replay must remain idempotent.
                        *context.replayed = true;
                        return Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                            action_id: None,
                            decision_id: None,
                            state: self.evidence(p),
                            decision_mode: "defer".into(),
                            policy: None,
                        }));
                    }
                    return Err(AdaptiveError::new(
                        "unknown_commit",
                        "original decision is outside reconciliation window",
                        true,
                    ));
                }
                self.prune_for_capacity(p);
                self.prune_requests(p);
                let pending = p.records.values().filter(|r| r.status == "pending").count();
                if pending >= self.config.max_pending || p.records.len() >= self.config.max_records
                {
                    return Err(AdaptiveError::new(
                        "capacity_exceeded",
                        "decision reservation exhausted; redeem or wait for expiry",
                        true,
                    ));
                }
                p.decisions_seen = p
                    .decisions_seen
                    .checked_add(1)
                    .ok_or_else(|| internal("decision overflow"))?;
                let window = p.decisions_seen / 256;
                if window != p.probe_window {
                    p.probe_window = window;
                    p.probes_in_window = 0;
                }
                let scheduled_probe =
                    (p.decisions_seen - 1).is_multiple_of(PROBE_INTERVAL_DECISIONS);
                let probe_permit = probe_allowed
                    && (self.config.value_mode == "strongRecovery"
                        || scheduled_probe
                        || self.config.recovery_opportunistic_probe)
                    && p.probes_in_window < MAX_PROBES_PER_WINDOW;
                let recovering = p.decisions_seen <= p.recovery_until_decision;
                let selection = choose_action(
                    self,
                    p,
                    &view,
                    probe_permit,
                    recovering,
                    self.config.residual_heuristic,
                    now_ms,
                )?;
                let selected = selection.selected;
                let mode = selection.mode;
                let intelligence_plan = selection.intelligence;
                if self.config.value_mode == "strongRecovery"
                    && let Some(selected) = selected.as_ref()
                {
                    let context = risk_context(&selected.features);
                    let contextual = parse_intelligence_config(self.config.intelligence.as_ref())?
                        .recovery_context;
                    let key = risk_key(&selected.id, if contextual { context } else { 0 });
                    p.recovery_last_seen.insert(key, now_ms);
                    if p.recovery_last_seen.len() > MAX_POLICY_ENTRIES {
                        let oldest = p
                            .recovery_last_seen
                            .iter()
                            .min_by(|(a_key, a_at), (b_key, b_at)| {
                                a_at.cmp(b_at).then_with(|| a_key.cmp(b_key))
                            })
                            .map(|(key, _)| key.clone());
                        if let Some(oldest) = oldest {
                            p.recovery_last_seen.remove(&oldest);
                        }
                    }
                }
                let mut policy_diagnostics = selection.diagnostics;
                if mode == "probe" {
                    p.probes_in_window = p
                        .probes_in_window
                        .checked_add(1)
                        .ok_or_else(|| internal("probe window count overflow"))?;
                    policy_diagnostics.probes_in_window = p.probes_in_window;
                }
                let sequence = p.next_sequence;
                let decision_id = if selected.is_some() {
                    p.next_sequence = p
                        .next_sequence
                        .checked_add(1)
                        .ok_or_else(|| internal("sequence overflow"))?;
                    decision_id(scope, p.epoch, sequence)
                } else {
                    // Defer is an auditable state revision but never creates a
                    // pending identity or reserves feedback/learning capacity.
                    String::new()
                };
                let mut neural_receipt = None;
                let mut record = DecisionRecordV1 {
                    decision_id: decision_id.clone(),
                    sequence,
                    state_revision: p.revision + 1,
                    created_at_ms: now_ms,
                    expires_at_ms: now_ms.saturating_add(self.config.ttl_ms),
                    selected: selected.clone(),
                    status: if selected.is_some() {
                        "pending".into()
                    } else {
                        "deferred".into()
                    },
                    decision_mode: mode.clone(),
                    reward: None,
                    outcome_time_ms: None,
                    outcome: None,
                    feedback_request_id: None,
                    learning_update: false,
                    risk_update: false,
                    local_value_update: false,
                    intelligence_prior: intelligence_plan.as_ref().map(|plan| plan.prior),
                    neural_receipt: neural_receipt.clone(),
                    probe: mode == "probe",
                    intelligence_update: None,
                };
                if let (Some(selected), Some(plan), true) =
                    (selected.as_ref(), intelligence_plan, selected.is_some())
                    && IntelligenceKind::parse(&self.config.value_mode)
                        .is_some_and(|kind| kind.uses_history())
                {
                    let intelligence = p.intelligence.as_mut().ok_or_else(|| {
                        AdaptiveError::new("invalid_state", "missing intelligence state", false)
                    })?;
                    let history = intelligence.history.as_mut().ok_or_else(|| {
                        AdaptiveError::new("invalid_state", "missing history", false)
                    })?;
                    history
                        .record_decision(
                            now_ms,
                            Some(&history_candidate_id(&selected.id)),
                            &selected.features,
                            mode == "probe",
                        )
                        .map_err(|e| AdaptiveError::new("history_rejected", e, false))?;
                    if IntelligenceKind::parse(&self.config.value_mode)
                        == Some(IntelligenceKind::TemporalT2)
                    {
                        let receipt = decision_id.clone();
                        let pending = intelligence.pending_latents.as_mut().ok_or_else(|| {
                            AdaptiveError::new("invalid_state", "missing latent cache", false)
                        })?;
                        if pending.len() >= pending.capacity() {
                            // Do not evict an older immutable latent. The real
                            // ledger decision remains valid; feedback will be
                            // committed with explicit no neural update.
                        } else if let Some(mut latent) = plan.latent {
                            let encoder_digest = self
                                .config
                                .temporal_encoder
                                .as_ref()
                                .ok_or_else(|| internal("missing encoder"))?
                                .encoder_digest()
                                .map_err(|e| internal(&e))?;
                            latent
                                .bind_decision(DecisionBinding {
                                    decision_id: receipt.clone(),
                                    receipt_id: receipt.clone(),
                                    scope_key: canonical_scope_key(scope),
                                    epoch: p.epoch,
                                    sequence,
                                    created_at_ms: now_ms,
                                    encoder_digest: encoder_digest.clone(),
                                    model_version: self.config.model_identity.clone(),
                                })
                                .map_err(|e| {
                                    AdaptiveError::new("pending_latent_rejected", e, false)
                                })?;
                            pending
                                .insert(&receipt, latent, encoder_digest)
                                .map_err(|e| {
                                    AdaptiveError::new("pending_latent_rejected", e, false)
                                })?;
                            neural_receipt = Some(receipt);
                        }
                    }
                }
                record.neural_receipt = neural_receipt;
                if selected.is_some() {
                    p.records.insert(sequence, record);
                }
                self.insert_request(
                    p,
                    request_id,
                    RequestIndexEntryV1 {
                        request_sequence: p.next_request_sequence,
                        kind: "decide".into(),
                        request_hash,
                        // A defer consumes a request-correlation sequence but
                        // no decision sequence. Zero keeps it namespace-distinct
                        // from a later selected record that reuses nextSequence.
                        sequence: if selected.is_some() { sequence } else { 0 },
                        decision_id: if selected.is_some() {
                            Some(decision_id.clone())
                        } else {
                            None
                        },
                        pinned: selected.is_some(),
                        created_at_ms: now_ms,
                        decide_request_sequence: context.admitted_decide_sequence.unwrap_or(0),
                    },
                )?;
                Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                    action_id: selected.map(|a| a.id),
                    decision_id: if decision_id.is_empty() {
                        None
                    } else {
                        Some(decision_id)
                    },
                    state: self.evidence(p),
                    decision_mode: mode,
                    policy: Some(policy_diagnostics),
                }))
            }
            AdaptiveMethodV1::Feedback {
                decision_id,
                action_id,
                reward,
                outcome_time_ms,
                outcome,
                request_id: feedback_request_id,
            } => {
                if request_id != feedback_request_id {
                    return Err(AdaptiveError::new(
                        "request_identity_mismatch",
                        "outer request_id and feedback.request_id must be identical",
                        false,
                    ));
                }
                validate_feedback(
                    &action_id,
                    reward,
                    outcome_time_ms,
                    &outcome,
                    now_ms,
                    self.config.max_future_skew_ms,
                )?;
                let request_hash = feedback_request_hash(
                    scope,
                    &decision_id,
                    &action_id,
                    reward,
                    outcome_time_ms,
                    &outcome,
                )?;
                if let Some(existing) = p.requests.get(request_id) {
                    if existing.kind != "feedback"
                        || existing.decision_id.as_deref() != Some(decision_id.as_str())
                    {
                        return Err(AdaptiveError::new(
                            "decision_request_mismatch",
                            "feedback request id is bound to a different method or decision",
                            false,
                        ));
                    }
                    if let Some(record) = p.records.get(&existing.sequence)
                        && record.status == "committed"
                    {
                        let same_stable_event = record.decision_id == decision_id
                            && record.selected.as_ref().map(|a| &a.id) == Some(&action_id)
                            && record.reward == Some(reward)
                            && record.outcome.as_ref() == Some(&outcome)
                            && record.outcome_time_ms == Some(outcome_time_ms)
                            && record.feedback_request_id.as_deref() == Some(request_id)
                            && existing.request_hash == request_hash;
                        if !same_stable_event {
                            return Err(AdaptiveError::new(
                                "conflicting_duplicate",
                                "committed feedback request does not match its original decision and stable outcome",
                                false,
                            ));
                        }
                        *context.replayed = true;
                        return Ok(AdaptiveReplyV1::Feedback(FeedbackReceiptV1 {
                            status: if record.learning_update {
                                "learned".into()
                            } else {
                                "accepted_no_update".into()
                            },
                            decision_id,
                            action_id,
                            state: self.evidence(p),
                            observation_status: "committed".into(),
                        }));
                    }
                    if existing.request_hash != request_hash {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "feedback request id reused with different payload",
                            false,
                        ));
                    }
                    return Err(AdaptiveError::new(
                        "unknown_commit",
                        "feedback correlation is outside reconciliation window",
                        true,
                    ));
                }
                // The bounded request index may have evicted its feedback
                // correlation while the decision record remains. The record's
                // stable feedback ID is also an ownership constraint: an old
                // request ID must never confirm a different decision merely
                // because its short-lived index entry disappeared.
                if let Some(owner) = p.records.values().find(|record| {
                    record.status == "committed"
                        && record.feedback_request_id.as_deref() == Some(request_id)
                }) && owner.decision_id != decision_id
                {
                    return Err(AdaptiveError::new(
                        "decision_request_mismatch",
                        "feedback request id was already committed for another decision",
                        false,
                    ));
                }
                let sequence = parse_decision_id(scope, &decision_id, p.epoch)?;
                if sequence < p.retained_floor {
                    return Err(AdaptiveError::new(
                        "stale_epoch_or_sequence",
                        "decision is outside the bounded reconciliation window",
                        false,
                    ));
                }
                let prior_negative_streak = consecutive_negative_feedback(p);
                let Some(record) = p.records.get_mut(&sequence) else {
                    return Err(AdaptiveError::new(
                        "unknown_decision",
                        "decision id is not retained",
                        false,
                    ));
                };
                if record.decision_id != decision_id {
                    return Err(AdaptiveError::new(
                        "decision_mismatch",
                        "decision identity mismatch",
                        false,
                    ));
                }
                if record.status == "committed" {
                    if record.feedback_request_id.as_deref() == Some(request_id)
                        && record.selected.as_ref().map(|a| &a.id) == Some(&action_id)
                        && record.reward == Some(reward)
                        && record.outcome_time_ms == Some(outcome_time_ms)
                        && record.outcome.as_ref() == Some(&outcome)
                    {
                        *context.replayed = true;
                        return Ok(AdaptiveReplyV1::Feedback(FeedbackReceiptV1 {
                            status: if record.learning_update {
                                "learned".into()
                            } else {
                                "accepted_no_update".into()
                            },
                            decision_id,
                            action_id,
                            state: self.evidence(p),
                            observation_status: "committed".into(),
                        }));
                    }
                    return Err(AdaptiveError::new(
                        "conflicting_duplicate",
                        "decision already has a different outcome",
                        false,
                    ));
                }
                if record.status == "cancelled" {
                    return Err(AdaptiveError::new(
                        "decision_cancelled",
                        "decision was cancelled by the host; no observation or learning is accepted",
                        false,
                    ));
                }
                if record.status != "pending" {
                    return Err(AdaptiveError::new(
                        "expired_decision",
                        format!("decision status is {}", record.status),
                        false,
                    ));
                }
                if now_ms >= record.expires_at_ms || outcome_time_ms < record.created_at_ms {
                    if outcome_time_ms < record.created_at_ms {
                        return Err(AdaptiveError::new(
                            "invalid_time",
                            "outcome predates its decision; pending record retained",
                            false,
                        ));
                    }
                    discard_decision_latent(&mut p.intelligence, record);
                    record.status = "expired".into();
                    unpin_decision_requests(p, sequence);
                    self.prune_requests(p);
                    return Err(AdaptiveError::new(
                        "expired_decision",
                        "feedback arrived at or after the decision expiry boundary",
                        false,
                    ));
                }
                let selected = record
                    .selected
                    .as_ref()
                    .ok_or_else(|| internal("pending record has no action"))?
                    .clone();
                let decision_created_at_ms = record.created_at_ms;
                let intelligence_prior = record.intelligence_prior;
                let neural_receipt = record.neural_receipt.clone();
                let decision_probe = record.probe;
                if selected.id != action_id {
                    return Err(AdaptiveError::new(
                        "wrong_action",
                        "feedback action does not match selected action; pending record retained",
                        false,
                    ));
                }
                let residual = (reward - selected.predicted_reward).abs();
                let policy_adapts = !self.config.frozen_policy;
                let temporal_in_order = (p.epoch, sequence)
                    >= (
                        p.last_temporal_decision_epoch,
                        p.last_temporal_decision_sequence,
                    );
                let recovery_signal = policy_adapts
                    && temporal_in_order
                    && reward > 0.10
                    && prior_negative_streak >= 4;
                let mut next_recovery_until = p.recovery_until_decision;
                if recovery_signal {
                    // A clear positive observation after a sustained negative
                    // regime is evidence that opportunities have returned. The
                    // window is deliberately bounded; it does not reset the
                    // learner or cancel the independent drift detector.
                    next_recovery_until = p.decisions_seen.saturating_add(32);
                }
                let weight = if now_ms.saturating_sub(outcome_time_ms)
                    > self.config.risk_half_life_ms
                    || (temporal_in_order && next_recovery_until >= p.decisions_seen)
                {
                    self.config.late_feedback_boost
                } else {
                    1.0
                };
                let target = reward
                    - if self.config.residual_heuristic {
                        routing_heuristic_v4(&selected.features)
                    } else {
                        0.0
                    };
                let kind = IntelligenceKind::parse(&self.config.value_mode);
                let shared_learning_requested = self.config.learning_enabled
                    && policy_adapts
                    && !matches!(
                        kind,
                        Some(
                            IntelligenceKind::StrongRecovery
                                | IntelligenceKind::AdaptiveMemory
                                | IntelligenceKind::DiscountedBandit
                                | IntelligenceKind::TinyMlp
                                | IntelligenceKind::LinearMultiHead
                                | IntelligenceKind::TinyMlpMultiHead
                                | IntelligenceKind::HistoryPooling
                                | IntelligenceKind::TemporalT1
                                | IntelligenceKind::TemporalT2
                        )
                    );
                // Compute every fallible policy transition before publishing
                // any of them. The outer transaction still persists reward,
                // observation, risk and request correlation together.
                let next_learner = if shared_learning_requested {
                    Some(self.learn(&p.learner, &selected.features, target, weight)?)
                } else {
                    None
                };
                // A zero-weight sample validates inputs and commits the real
                // observation but deliberately leaves shared weights, optimizer
                // and update counter untouched. Never call that "learned".
                let learned = next_learner.as_ref().is_some_and(|learner| {
                    learner.learning_updates() > p.learner.learning_updates()
                });
                let mut next_drift = p.drift.clone();
                if policy_adapts && temporal_in_order {
                    let _ = next_drift.update(residual);
                    if next_drift.level() != DriftLevel::None {
                        next_recovery_until = p.decisions_seen.saturating_add(64);
                        next_drift.reset();
                    }
                }
                let mut next_risk_stats = p.risk_stats.clone();
                let mut next_action_values = p.action_values.clone();
                let mut next_action_support = p.action_support.clone();
                let mut next_risk_count = p.risk_observation_updates;
                let risk_updated = policy_adapts
                    && update_risk_stat(
                        &mut next_risk_stats,
                        &mut next_action_support,
                        &mut next_risk_count,
                        &selected,
                        &outcome,
                        p.epoch,
                        sequence,
                        outcome_time_ms,
                        self.config.risk_half_life_ms,
                    )?;
                let mut local_value_updated = false;
                if policy_adapts
                    && self.config.value_mode != "shared"
                    && !matches!(
                        kind,
                        Some(
                            IntelligenceKind::AdaptiveMemory
                                | IntelligenceKind::DiscountedBandit
                                | IntelligenceKind::TinyMlp
                                | IntelligenceKind::LinearMultiHead
                                | IntelligenceKind::TinyMlpMultiHead
                                | IntelligenceKind::HistoryPooling
                                | IntelligenceKind::TemporalT1
                                | IntelligenceKind::TemporalT2
                        )
                    )
                {
                    let strong_recovery = kind == Some(IntelligenceKind::StrongRecovery);
                    let contextual = (matches!(
                        self.config.value_mode.as_str(),
                        "contextEwma" | "blendedEwma"
                    ) && kind.is_none())
                        || (strong_recovery
                            && parse_intelligence_config(self.config.intelligence.as_ref())?
                                .recovery_context);
                    let previous_observations = selected_action_value_observations(
                        &next_action_values,
                        &selected,
                        contextual,
                    );
                    update_action_value_stat(
                        &mut next_action_values,
                        &selected,
                        contextual,
                        p.epoch,
                        sequence,
                        reward,
                        outcome_time_ms,
                        self.config.risk_half_life_ms,
                        temporal_in_order
                            && (prior_negative_streak >= 4
                                || p.decisions_seen <= p.recovery_until_decision)
                            && reward > 0.10,
                        strong_recovery,
                    )?;
                    local_value_updated = selected_action_value_observations(
                        &next_action_values,
                        &selected,
                        contextual,
                    ) > previous_observations;
                    if next_action_values.len() > MAX_POLICY_ENTRIES {
                        prune_action_values_map(&mut next_action_values);
                    }
                }
                let mut neural_learned = false;
                let mut history_committed = false;
                let mut intelligence_update = if kind.is_some() {
                    Some("no_update".to_owned())
                } else {
                    None
                };
                if weight == 0.0 && kind.is_some() {
                    intelligence_update = Some("zero_weight".to_owned());
                }
                if let Some(kind) = kind {
                    let prior = if matches!(
                        kind,
                        IntelligenceKind::HistoryPooling
                            | IntelligenceKind::TemporalT1
                            | IntelligenceKind::TemporalT2
                    ) {
                        intelligence_prior.ok_or_else(|| {
                            AdaptiveError::new(
                                "invalid_state",
                                "history decision is missing its canonical prior",
                                false,
                            )
                        })?
                    } else {
                        intelligence_prior
                            .or_else(|| {
                                (self.config.residual_heuristic
                                    || self
                                        .config
                                        .intelligence
                                        .as_ref()
                                        .and_then(|v| v.get("residual"))
                                        .and_then(serde_json::Value::as_bool)
                                        .unwrap_or(false))
                                .then(|| routing_heuristic_v4(&selected.features))
                            })
                            .unwrap_or(0.0)
                    };
                    let intelligence = p.intelligence.as_mut().ok_or_else(|| {
                        AdaptiveError::new("invalid_state", "missing intelligence state", false)
                    })?;
                    match kind {
                        IntelligenceKind::StrongRecovery => {}
                        IntelligenceKind::AdaptiveMemory => {
                            let report = intelligence
                                .memory
                                .as_mut()
                                .ok_or_else(|| internal("missing memory"))?
                                .observe(
                                    &selected.id,
                                    risk_context(&selected.features),
                                    MemoryObservation {
                                        reward,
                                        event_time_ms: outcome_time_ms,
                                        epoch: p.epoch,
                                        sequence,
                                        weight,
                                    },
                                )
                                .map_err(|e| AdaptiveError::new("memory_rejected", e, false))?;
                            local_value_updated =
                                report.accepted && report.status == MemoryUpdateStatus::Applied;
                        }
                        IntelligenceKind::DiscountedBandit => {
                            if weight != 0.0 {
                                let report = intelligence
                                    .bandit
                                    .as_mut()
                                    .ok_or_else(|| internal("missing bandit"))?
                                    .update_with_prior(
                                        &selected.features,
                                        reward,
                                        prior,
                                        outcome_time_ms,
                                        now_ms,
                                    )
                                    .map_err(|e| AdaptiveError::new("bandit_rejected", e, false))?;
                                local_value_updated = report.accepted;
                            }
                        }
                        IntelligenceKind::TinyMlp => {
                            let target = if self
                                .config
                                .intelligence
                                .as_ref()
                                .and_then(|v| v.get("residual"))
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false)
                                || self.config.residual_heuristic
                            {
                                reward - prior
                            } else {
                                reward
                            };
                            let outcome = intelligence
                                .mlp
                                .as_mut()
                                .ok_or_else(|| internal("missing mlp"))?
                                .train_one(&selected.features, target, weight)
                                .map_err(|e| AdaptiveError::new("mlp_rejected", e, false))?;
                            neural_learned = matches!(outcome, UpdateOutcome::Accepted { .. });
                        }
                        IntelligenceKind::TinyMlpMultiHead => {
                            let targets = rill_intelligence::neural::MultiHeadTargets::new(
                                Some(outcome.quality),
                                Some(outcome.actual_cost),
                                Some(outcome.actual_latency),
                                Some(outcome.sla_timeout),
                            );
                            let update = intelligence
                                .multihead
                                .as_mut()
                                .ok_or_else(|| internal("missing multihead"))?
                                .train_one(&selected.features, &targets, weight)
                                .map_err(|e| AdaptiveError::new("multihead_rejected", e, false))?;
                            neural_learned = matches!(update, UpdateOutcome::Accepted { .. });
                        }
                        IntelligenceKind::LinearMultiHead => {
                            let update = intelligence
                                .linear_multihead
                                .as_mut()
                                .ok_or_else(|| internal("missing linear multihead"))?
                                .train(&selected.features, &outcome, weight)
                                .map_err(|e| {
                                    AdaptiveError::new("linear multihead rejected", e, false)
                                })?;
                            neural_learned = matches!(update, UpdateOutcome::Accepted { .. });
                        }
                        IntelligenceKind::HistoryPooling
                        | IntelligenceKind::TemporalT1
                        | IntelligenceKind::TemporalT2 => {
                            if kind == IntelligenceKind::TemporalT2 {
                                if let (Some(receipt), Some(pending), Some(head)) = (
                                    neural_receipt.as_ref(),
                                    intelligence.pending_latents.as_mut(),
                                    intelligence.head.as_mut(),
                                ) {
                                    let encoder_digest = self
                                        .config
                                        .temporal_encoder
                                        .as_ref()
                                        .ok_or_else(|| internal("missing encoder"))?
                                        .encoder_digest()
                                        .map_err(|e| internal(&e))?;
                                    if pending.contains(receipt) {
                                        // `complete_reward` trains from the
                                        // exact persisted decision latent and
                                        // its own outputMode/prior. No tokens
                                        // or history are read here.
                                        let update = pending
                                            .complete_reward(
                                                receipt,
                                                reward,
                                                weight,
                                                &encoder_digest,
                                                head,
                                            )
                                            .map_err(|e| {
                                                AdaptiveError::new("head_rejected", e, false)
                                            })?;
                                        neural_learned |=
                                            matches!(update, UpdateOutcome::Accepted { .. });
                                    }
                                    // A full-at-decision or already consumed
                                    // receipt is an explicit no-update case.
                                }
                            }
                            // T1/HistoryPooling deliberately have no head,
                            // pending latent or optimizer update path.
                            if weight != 0.0 {
                                let history = intelligence
                                    .history
                                    .as_mut()
                                    .ok_or_else(|| internal("missing history"))?;
                                let before = history.history_revision();
                                history
                                    .record_feedback(
                                        decision_created_at_ms,
                                        outcome_time_ms,
                                        Some(&history_candidate_id(&selected.id)),
                                        &selected.features,
                                        decision_probe,
                                        HistoryOutcome {
                                            quality: outcome.quality,
                                            cost: outcome.actual_cost,
                                            latency: outcome.actual_latency,
                                            sla_timeout: outcome.sla_timeout,
                                            utility: reward,
                                        },
                                    )
                                    .map_err(|e| {
                                        AdaptiveError::new("history_rejected", e, false)
                                    })?;
                                history_committed = history.history_revision() > before;
                            }
                        }
                    }
                }
                if neural_learned || history_committed || local_value_updated {
                    intelligence_update = Some("accepted".to_owned());
                }
                // The five-field Evidence/feedback contract defines `learned`
                // as a shared-learner update. Neural steps have independent
                // counters in inspect_neural and must not inflate this field.
                let _ = (neural_learned, history_committed);
                if let Some(learner) = next_learner {
                    p.learner = learner;
                }
                p.drift = next_drift;
                p.recovery_until_decision = next_recovery_until;
                p.risk_stats = next_risk_stats;
                p.action_values = next_action_values;
                p.action_support = next_action_support;
                p.risk_observation_updates = next_risk_count;
                if temporal_in_order {
                    p.last_temporal_decision_epoch = p.epoch;
                    p.last_temporal_decision_sequence = sequence;
                }
                let record = p
                    .records
                    .get_mut(&sequence)
                    .ok_or_else(|| internal("pending record disappeared during feedback"))?;
                record.status = "committed".into();
                record.reward = Some(reward);
                record.outcome_time_ms = Some(outcome_time_ms);
                record.outcome = Some(outcome.clone());
                record.feedback_request_id = Some(request_id.to_owned());
                record.learning_update = learned;
                record.risk_update = risk_updated;
                record.local_value_update = local_value_updated;
                record.intelligence_update = intelligence_update;
                unpin_decision_requests(p, sequence);
                self.insert_request(
                    p,
                    request_id,
                    RequestIndexEntryV1 {
                        request_sequence: p.next_request_sequence,
                        kind: "feedback".into(),
                        request_hash,
                        sequence,
                        decision_id: Some(decision_id.clone()),
                        pinned: false,
                        created_at_ms: now_ms,
                        decide_request_sequence: 0,
                    },
                )?;
                self.prune_records(p);
                self.prune_requests(p);
                Ok(AdaptiveReplyV1::Feedback(FeedbackReceiptV1 {
                    status: if learned {
                        "learned".into()
                    } else {
                        "accepted_no_update".into()
                    },
                    decision_id,
                    action_id,
                    state: self.evidence(p),
                    observation_status: "committed".into(),
                }))
            }
            AdaptiveMethodV1::Cancel {
                decision_id,
                action_id,
            } => {
                validate_request_id(&action_id)?;
                let request_hash = cancel_request_hash(scope, &decision_id, &action_id)?;
                if let Some(existing) = p.requests.get(request_id) {
                    if existing.kind != "cancel" || existing.request_hash != request_hash {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "request id reused with a different cancellation payload",
                            false,
                        ));
                    }
                    if let Some(record) = p.records.get(&existing.sequence)
                        && record.status == "cancelled"
                    {
                        *context.replayed = true;
                        return Ok(AdaptiveReplyV1::Cancel(CancelReceiptV1 {
                            status: "already_cancelled".into(),
                            decision_id,
                            action_id,
                            state: self.evidence(p),
                        }));
                    }
                    return Err(AdaptiveError::new(
                        "unknown_commit",
                        "cancellation correlation is outside reconciliation window",
                        true,
                    ));
                }
                let sequence = parse_decision_id(scope, &decision_id, p.epoch)?;
                if sequence < p.retained_floor {
                    return Err(AdaptiveError::new(
                        "stale_epoch_or_sequence",
                        "decision is outside the bounded reconciliation window",
                        false,
                    ));
                }
                let Some(record) = p.records.get_mut(&sequence) else {
                    return Err(AdaptiveError::new(
                        "unknown_decision",
                        "decision id is not retained",
                        false,
                    ));
                };
                if record.decision_id != decision_id {
                    return Err(AdaptiveError::new(
                        "decision_mismatch",
                        "decision identity mismatch",
                        false,
                    ));
                }
                if record.selected.as_ref().map(|a| &a.id) != Some(&action_id) {
                    return Err(AdaptiveError::new(
                        "decision_mismatch",
                        "cancellation action does not match selected action",
                        false,
                    ));
                }
                if record.status == "cancelled" {
                    self.insert_request(
                        p,
                        request_id,
                        RequestIndexEntryV1 {
                            request_sequence: p.next_request_sequence,
                            kind: "cancel".into(),
                            request_hash,
                            sequence,
                            decision_id: Some(decision_id.clone()),
                            pinned: false,
                            created_at_ms: now_ms,
                            decide_request_sequence: 0,
                        },
                    )?;
                    *context.replayed = true;
                    return Ok(AdaptiveReplyV1::Cancel(CancelReceiptV1 {
                        status: "already_cancelled".into(),
                        decision_id,
                        action_id,
                        state: self.evidence(p),
                    }));
                }
                if record.status != "pending" {
                    return Err(AdaptiveError::new(
                        "decision_not_cancellable",
                        format!("decision status is {}", record.status),
                        false,
                    ));
                }
                if now_ms >= record.expires_at_ms {
                    record.status = "expired".into();
                    unpin_decision_requests(p, sequence);
                    self.prune_requests(p);
                    return Err(AdaptiveError::new(
                        "expired_decision",
                        "decision is outside its cancellation window",
                        false,
                    ));
                }
                discard_decision_latent(&mut p.intelligence, record);
                record.status = "cancelled".into();
                unpin_decision_requests(p, sequence);
                self.insert_request(
                    p,
                    request_id,
                    RequestIndexEntryV1 {
                        request_sequence: p.next_request_sequence,
                        kind: "cancel".into(),
                        request_hash,
                        sequence,
                        decision_id: Some(decision_id.clone()),
                        pinned: false,
                        created_at_ms: now_ms,
                        decide_request_sequence: 0,
                    },
                )?;
                self.prune_records(p);
                self.prune_requests(p);
                Ok(AdaptiveReplyV1::Cancel(CancelReceiptV1 {
                    status: "cancelled".into(),
                    decision_id,
                    action_id,
                    state: self.evidence(p),
                }))
            }
            AdaptiveMethodV1::Query { .. }
            | AdaptiveMethodV1::Inspect
            | AdaptiveMethodV1::InspectNeural
            | AdaptiveMethodV1::Handshake
            | AdaptiveMethodV1::Health
            | AdaptiveMethodV1::Predict { .. }
            | AdaptiveMethodV1::Diagnostics => Err(internal("read-only method reached mutate")),
        }
    }

    fn evidence(&self, p: &PartitionStateV1) -> EvidenceStateV1 {
        let active = p.active_asset.as_ref();
        EvidenceStateV1 {
            model_identity: self.config.model_identity.clone(),
            decision_epoch: p.epoch,
            state_revision: p.revision,
            learning_updates: p.learner.learning_updates(),
            durable_sha256: p.durable_sha256.clone(),
            next_decide_request_sequence: p.next_decide_request_sequence,
            active_asset_identity: active.and_then(|a| a.asset_identity.clone()),
            active_execution_mode: active
                .map(|a| a.execution_mode.clone())
                .unwrap_or_else(|| "legacyUnverified".into()),
            active_provenance_status: active
                .map(|a| a.provenance_status.clone())
                .unwrap_or_else(|| "legacyUnverified".into()),
            last_rollback_policy_restored: p.last_rollback_policy_restored,
        }
    }

    fn neural_evidence(&self, p: &PartitionStateV1) -> Result<NeuralEvidenceV1, AdaptiveError> {
        const EMPTY_SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let state = p.intelligence.as_ref();
        let mlp_updates = state
            .and_then(|s| s.mlp.as_ref().map(TinyMlp::accepted_steps))
            .or_else(|| state.and_then(|s| s.multihead.as_ref().map(MultiHeadMlp::accepted_steps)))
            .or_else(|| {
                state.and_then(|s| {
                    s.linear_multihead
                        .as_ref()
                        .map(LinearMultiHeadV1::accepted_steps)
                })
            })
            .unwrap_or(0);
        let head_updates = state
            .and_then(|s| s.head.as_ref().map(OnlineHead::accepted_steps))
            .unwrap_or(0);
        let history_revision = state
            .and_then(|s| s.history.as_ref().map(HistorySelection::history_revision))
            .unwrap_or(0);
        let mlp_sha256 = if let Some(mlp) = state.and_then(|s| s.mlp.as_ref()) {
            mlp.parameters_digest()
        } else if let Some(mlp) = state.and_then(|s| s.multihead.as_ref()) {
            mlp.parameters_digest()
        } else if let Some(mlp) = state.and_then(|s| s.linear_multihead.as_ref()) {
            mlp.digest()
        } else {
            Ok(EMPTY_SHA.to_owned())
        }
        .map_err(|e| AdaptiveError::new("invalid_state", e, false))?;
        let head_sha256 = if let Some(head) = state
            .and_then(|s| s.head.as_ref())
            .or(self.config.temporal_fixed_head.as_ref())
        {
            let json = head
                .parameters_json()
                .map_err(|e| AdaptiveError::new("invalid_state", e, false))?;
            rill_intelligence::neural::canonical::sha256_hex(json.as_bytes())
        } else if let Some(pooling) = state.and_then(|s| s.pooling.as_ref()) {
            pooling
                .head_parameters_digest()
                .map_err(|e| AdaptiveError::new("invalid_state", e, false))?
        } else {
            EMPTY_SHA.to_owned()
        };
        let history_sha256 = state
            .and_then(|s| s.history.as_ref())
            .map(|h| h.digest())
            .transpose()
            .map_err(|e| AdaptiveError::new("invalid_state", e, false))?
            .unwrap_or_else(|| EMPTY_SHA.to_owned());
        let encoder_sha256 = if let Some(encoder) = self.config.temporal_encoder.as_ref() {
            encoder
                .encoder_digest()
                .map_err(|e| AdaptiveError::new("invalid_state", e, false))?
        } else if let Some(pooling) = state.and_then(|s| s.pooling.as_ref()) {
            pooling
                .encoder_digest()
                .map_err(|e| AdaptiveError::new("invalid_state", e, false))?
        } else {
            EMPTY_SHA.to_owned()
        };
        let has_optimizer = state.is_some_and(|s| {
            s.mlp.is_some()
                || s.multihead.is_some()
                || s.linear_multihead.is_some()
                || s.head.is_some()
                || s.pooling.is_some()
                || self.config.temporal_fixed_head.is_some()
                || self.config.temporal_encoder.is_some()
        });
        let optimizer_sha256 = if has_optimizer {
            let optimizer = serde_json::json!({
                "mlpAcceptedSteps": mlp_updates,
                "encoderAcceptedSteps": 0,
                "temporalEncoder": self.config.temporal_encoder.as_ref().map(|m| m.optimizer()),
                "headAcceptedSteps": head_updates,
                "mlpConfig": state.and_then(|s| s.mlp.as_ref().map(optimizer_config_from_state)),
                "multiheadConfig": state.and_then(|s| s.multihead.as_ref().map(optimizer_config_from_state)),
                "linearMultiheadConfig": state.and_then(|s| s.linear_multihead.as_ref().map(optimizer_config_from_state)),
                "headConfig": state.and_then(|s| s.head.as_ref().map(optimizer_config_from_state))
                    .or_else(|| self.config.temporal_fixed_head.as_ref().map(optimizer_config_from_state)),
                "poolingConfig": state.and_then(|s| s.pooling.as_ref().map(optimizer_config_from_state)),
                "pooling": state.and_then(|s| s.pooling.as_ref().map(|m| m.optimizer())),
                "mlp": state.and_then(|s| s.mlp.as_ref().map(|m| m.optimizer())),
                "multihead": state.and_then(|s| s.multihead.as_ref().map(|m| m.optimizer())),
                "linearMultihead": state.and_then(|s| s.linear_multihead.as_ref().map(|m| &m.optimizer)),
                "head": state.and_then(|s| s.head.as_ref().map(|h| h.optimizer())),
            });
            rill_intelligence::neural::canonical::sha256_hex(
                &rill_intelligence::neural::canonical::canonical_json(&optimizer)
                    .map_err(|e| AdaptiveError::new("invalid_state", e, false))?,
            )
        } else {
            EMPTY_SHA.to_owned()
        };
        Ok(NeuralEvidenceV1 {
            mlp_updates,
            encoder_updates: 0,
            head_updates,
            history_revision,
            mlp_sha256,
            encoder_sha256,
            head_sha256,
            optimizer_sha256,
            history_sha256,
            durable_sha256: p.durable_sha256.clone(),
        })
    }

    fn find_record<'a>(
        &self,
        scope: &AdaptiveScopeV1,
        p: &'a PartitionStateV1,
        decision_id: &str,
    ) -> Option<&'a DecisionRecordV1> {
        let sequence = parse_decision_id(scope, decision_id, p.epoch).ok()?;
        p.records
            .get(&sequence)
            .filter(|r| r.decision_id == decision_id)
    }

    fn expire_pending(&self, p: &mut PartitionStateV1, now: u64) -> Result<usize, AdaptiveError> {
        let mut expired = Vec::new();
        for record in p.records.values_mut() {
            if record.status == "pending" && now >= record.expires_at_ms {
                discard_decision_latent(&mut p.intelligence, record);
                record.status = "expired".into();
                expired.push(record.sequence);
            }
        }
        for sequence in &expired {
            unpin_decision_requests(p, *sequence);
        }
        Ok(expired.len())
    }

    fn remove_record_and_requests(&self, p: &mut PartitionStateV1, sequence: u64) {
        p.records.remove(&sequence);
        p.requests
            .retain(|_, entry| entry.decision_id.is_none() || entry.sequence != sequence);
        let minimum_retained = p.records.keys().next().copied().unwrap_or(p.next_sequence);
        p.retained_floor = p.retained_floor.max(minimum_retained);
    }

    fn prune_records(&self, p: &mut PartitionStateV1) {
        while p.records.len() > self.config.max_records {
            let candidate = p
                .records
                .iter()
                .filter(|(_, record)| record.status != "pending")
                .map(|(&sequence, _)| sequence)
                .next()
                .or_else(|| p.records.keys().next().copied());
            let Some(sequence) = candidate else {
                break;
            };
            self.remove_record_and_requests(p, sequence);
        }
        self.prune_requests(p);
    }

    /// Reclaim only terminal records before admitting a new decision. Pending
    /// reservations are never evicted, so a valid delayed outcome remains
    /// redeemable within the declared TTL and byte budget.
    fn prune_for_capacity(&self, p: &mut PartitionStateV1) {
        while p.records.len() >= self.config.max_records {
            let candidate = p
                .records
                .iter()
                .filter(|(_, record)| record.status != "pending")
                .map(|(&sequence, _)| sequence)
                .next();
            let Some(sequence) = candidate else { break };
            self.remove_record_and_requests(p, sequence);
        }
    }

    fn insert_request(
        &self,
        p: &mut PartitionStateV1,
        request_id: &str,
        mut entry: RequestIndexEntryV1,
    ) -> Result<(), AdaptiveError> {
        if p.requests.contains_key(request_id) {
            return Err(internal("request correlation already exists"));
        }
        entry.request_sequence = p.next_request_sequence;
        p.next_request_sequence = p
            .next_request_sequence
            .checked_add(1)
            .ok_or_else(|| internal("request sequence overflow"))?;
        if entry.kind == "decide" && entry.decide_request_sequence > 0 {
            let successor = entry
                .decide_request_sequence
                .checked_add(1)
                .ok_or_else(|| {
                    AdaptiveError::new(
                        "request_sequence_exhausted",
                        "Decide request sequence has no successor",
                        false,
                    )
                })?;
            p.next_decide_request_sequence = p.next_decide_request_sequence.max(successor);
        }
        p.requests.insert(request_id.to_owned(), entry);
        self.prune_requests(p);
        if p.requests.len() > self.config.max_requests {
            return Err(AdaptiveError::new(
                "request_capacity_exceeded",
                "pending decision correlation capacity exhausted; wait for expiry or cancellation",
                true,
            ));
        }
        Ok(())
    }

    fn prune_requests(&self, p: &mut PartitionStateV1) {
        // Keep every pending decide pin regardless of age/order. Unpinned
        // entries use an independent FIFO window; a very old pending decision
        // therefore cannot strand unrelated defer/feedback correlations.
        let mut unpinned = p
            .requests
            .iter()
            .filter(|(_, entry)| !entry.pinned)
            .map(|(id, entry)| (entry.request_sequence, id.clone()))
            .collect::<Vec<_>>();
        unpinned.sort_by_key(|(sequence, _)| *sequence);
        let retain = self.config.request_retention.min(unpinned.len());
        let remove_count = unpinned.len().saturating_sub(retain);
        for (_, id) in unpinned.into_iter().take(remove_count) {
            p.requests.remove(&id);
        }
        if p.requests.len() > self.config.max_requests {
            let mut removable = p
                .requests
                .iter()
                .filter(|(_, entry)| !entry.pinned)
                .map(|(id, entry)| (entry.request_sequence, id.clone()))
                .collect::<Vec<_>>();
            removable.sort_by_key(|(sequence, _)| *sequence);
            for (_, id) in removable {
                if p.requests.len() <= self.config.max_requests {
                    break;
                }
                p.requests.remove(&id);
            }
        }
    }

    fn validate_snapshot(&self, snapshot: &AdaptiveRuntimeSnapshotV1) -> Result<(), AdaptiveError> {
        self.validate_snapshot_with_asset(snapshot, self.config.asset_identity.as_ref(), false)
    }

    fn validate_snapshot_for_migration(
        &self,
        snapshot: &AdaptiveRuntimeSnapshotV1,
        expected_asset: Option<&String>,
    ) -> Result<(), AdaptiveError> {
        self.validate_snapshot_with_asset(snapshot, expected_asset, true)
    }

    fn validate_snapshot_with_asset(
        &self,
        snapshot: &AdaptiveRuntimeSnapshotV1,
        expected_asset: Option<&String>,
        migration_precheck: bool,
    ) -> Result<(), AdaptiveError> {
        if snapshot.format_version != ADAPTIVE_STATE_FORMAT_V1
            || snapshot.model_identity != self.config.model_identity
            || snapshot.feature_schema_hash != self.config.feature_schema_hash
            || snapshot.reward_spec != self.config.reward_spec
            || snapshot.encoder_id != self.config.encoder_id
            || snapshot.encoder_version != self.config.encoder_version
            || snapshot.projection_hash != self.config.projection_hash
            || snapshot.configuration_sha256 != self.config.configuration_sha256
            || snapshot.asset_identity.as_ref() != expected_asset
        {
            return Err(AdaptiveError::new(
                "state_identity_mismatch",
                "snapshot model/feature/reward/encoder/projection/configuration identity does not match configured asset",
                false,
            ));
        }
        if snapshot.partitions.is_empty() {
            return Err(AdaptiveError::new(
                "invalid_state",
                "snapshot has no partitions",
                false,
            ));
        }
        let checksum = snapshot_checksum(snapshot)?;
        if checksum != snapshot.checksum_sha256 {
            return Err(AdaptiveError::new(
                "state_checksum",
                "runtime snapshot checksum mismatch",
                false,
            ));
        }
        let mut scopes = std::collections::BTreeSet::new();
        for (scope, p) in &snapshot.partitions {
            scope.validate()?;
            if !scopes.insert(scope.clone()) {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "duplicate scope",
                    false,
                ));
            }
            p.learner
                .model()
                .validate_state()
                .map_err(|e| AdaptiveError::new("invalid_model", e.to_string(), false))?;
            if p.learner.feature_count() != self.config.feature_count {
                return Err(AdaptiveError::new(
                    "feature_mismatch",
                    "model feature count mismatch",
                    false,
                ));
            }
            if p.next_sequence < 1
                || p.next_request_sequence < 1
                || p.next_decide_request_sequence < 1
                || p.epoch == 0
                || p.retained_floor == 0
                || p.records.len() > self.config.max_records
                || p.requests.len() > self.config.max_requests
                || p.records.values().filter(|r| r.status == "pending").count()
                    > self.config.max_pending
            {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "invalid epoch/sequence/floor or partition resource bounds",
                    false,
                ));
            }
            if p.risk_stats.len() > MAX_POLICY_ENTRIES
                || p.action_values.len() > MAX_POLICY_ENTRIES
                || p.action_support.len() > MAX_POLICY_ENTRIES
                || p.recovery_last_seen.len() > MAX_POLICY_ENTRIES
            {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "risk policy bucket capacity exceeded",
                    false,
                ));
            }
            for (key, last_seen) in &p.recovery_last_seen {
                let (action, context) = key.rsplit_once("\\u").ok_or_else(|| {
                    AdaptiveError::new("invalid_state", "invalid recovery last-seen key", false)
                })?;
                let context = context.parse::<u8>().map_err(|_| {
                    AdaptiveError::new("invalid_state", "invalid recovery last-seen context", false)
                })?;
                if action.is_empty() || action.len() > MAX_ACTION_ID || context > 3 {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "invalid recovery last-seen key or context",
                        false,
                    ));
                }
                let _ = last_seen;
            }
            validate_partition_intelligence(self, scope, p)?;
            for stat in p.action_values.values() {
                if stat.observations == 0
                    || !stat.mean_reward.is_finite()
                    || stat.last_decision_epoch > p.epoch
                    || (stat.last_decision_epoch == p.epoch
                        && stat.last_decision_sequence >= p.next_sequence)
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "invalid action-value reward or decision order",
                        false,
                    ));
                }
            }
            for (action, support) in &p.action_support {
                if action.is_empty()
                    || action.len() > MAX_ACTION_ID
                    || *support == 0
                    || *support > p.risk_observation_updates
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "invalid global action support",
                        false,
                    ));
                }
            }
            for (key, stat) in &p.risk_stats {
                if stat.action_id.is_empty()
                    || stat.action_id.len() > MAX_ACTION_ID
                    || stat.context > 3
                    || key != &risk_key(&stat.action_id, stat.context)
                    || stat.observations == 0
                    || stat.support != stat.observations
                    || !stat.effective_observations.is_finite()
                    || stat.effective_observations < 1.0
                    || !stat.latency_error_ewma.is_finite()
                    || !(0.0..=1.5).contains(&stat.latency_error_ewma)
                    || !stat.cost_error_ewma.is_finite()
                    || !(0.0..=1.0).contains(&stat.cost_error_ewma)
                    || !stat.timeout_rate_ewma.is_finite()
                    || !(0.0..=1.0).contains(&stat.timeout_rate_ewma)
                    || stat.last_decision_epoch > p.epoch
                    || (stat.last_decision_epoch == p.epoch
                        && stat.last_decision_sequence >= p.next_sequence)
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "invalid risk bucket identity/count/EWMA",
                        false,
                    ));
                }
            }
            if p.risk_observation_updates
                < p.records
                    .values()
                    .filter(|record| record.risk_update)
                    .count() as u64
            {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "risk observation total is below retained event count",
                    false,
                ));
            }
            if let Some(active) = &p.active_asset {
                validate_provenance_shape(active)?;
                if active.execution_mode != self.config.execution_mode
                    || active.learner_canonical_sha256 != learner_state_digest(&p.learner)?
                    || active.optimizer_contract != optimizer_contract(&p.learner)?
                    || active.loss_contract != loss_contract(&p.learner)?
                    || active.epoch != p.epoch
                {
                    return Err(AdaptiveError::new(
                        "invalid_active_asset",
                        "active provenance does not match current learner/execution epoch",
                        false,
                    ));
                }
            }
            if p.admin_records.len() > MAX_ADMIN_RECORDS {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "bounded admin audit capacity exceeded",
                    false,
                ));
            }
            for record in &p.admin_records {
                if !matches!(record.kind.as_str(), "mark-good" | "promote" | "rollback")
                    || record.state_revision == 0
                    || record.to_epoch < record.from_epoch
                    || !is_sha256_hex(&record.learner_canonical_sha256)
                    || record
                        .from_asset_identity
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                    || record
                        .to_asset_identity
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                    || record
                        .candidate_pack_sha256
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                    || record
                        .candidate_manifest_sha256
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                    || record
                        .candidate_model_state_sha256
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                {
                    return Err(AdaptiveError::new(
                        "invalid_admin_record",
                        "invalid administrative provenance record",
                        false,
                    ));
                }
            }
            if let Some(good) = &p.previous_good {
                if good.learner.feature_count() != self.config.feature_count {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        "previous-good feature count mismatch",
                        false,
                    ));
                }
                if good.learner.learning_updates() != good.learning_updates {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        "previous-good update count mismatch",
                        false,
                    ));
                }
                if !migration_precheck
                    && good.source_asset_identity.is_some()
                    && good.source_provenance_status == "legacyUnverified"
                {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        "legacy-unverified previous-good must not claim a verified asset identity",
                        false,
                    ));
                }
                if good.source_asset_identity.is_none()
                    && !matches!(
                        good.source_provenance_status.as_str(),
                        "legacyUnverified" | "unverifiedTest"
                    )
                {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        "verified previous-good lacks source asset identity",
                        false,
                    ));
                }
                if good
                    .source_asset_identity
                    .as_deref()
                    .is_some_and(|v| !is_sha256_hex(v))
                    || good
                        .source_distribution_sha256
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                    || good
                        .source_manifest_sha256
                        .as_deref()
                        .is_some_and(|v| !is_sha256_hex(v))
                {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        "invalid previous-good source digest",
                        false,
                    ));
                }
                match (&good.policy, good.policy_restored) {
                    (Some(policy), true) => validate_policy_checkpoint(policy)?,
                    (None, false) => {}
                    _ => {
                        return Err(AdaptiveError::new(
                            "invalid_previous_good",
                            "policy snapshot presence does not match its restored capability",
                            false,
                        ));
                    }
                }
                let actual_good_hash = learner_state_digest(&good.learner)?;
                if actual_good_hash != good.model_state_sha256 {
                    return Err(AdaptiveError::new(
                        "invalid_previous_good",
                        format!(
                            "previous-good state SHA mismatch: expected {}, actual {}",
                            good.model_state_sha256, actual_good_hash
                        ),
                        false,
                    ));
                }
                good.learner
                    .model()
                    .validate_state()
                    .map_err(|e| AdaptiveError::new("invalid_model", e.to_string(), false))?;
            }
            if p.durable_sha256 != partition_digest(p)? {
                return Err(AdaptiveError::new(
                    "state_checksum",
                    "partition digest mismatch",
                    false,
                ));
            }
            let mut request_sequences = std::collections::BTreeSet::new();
            let mut committed_feedback_requests = std::collections::BTreeSet::new();
            for (sequence, record) in &p.records {
                if *sequence == 0
                    || *sequence >= p.next_sequence
                    || *sequence < p.retained_floor
                    || record.sequence != *sequence
                    || record.decision_id != decision_id(scope, p.epoch, *sequence)
                    || record.created_at_ms > record.expires_at_ms
                    || record.expires_at_ms
                        != record.created_at_ms.saturating_add(self.config.ttl_ms)
                    || record.state_revision == 0
                    || !matches!(
                        record.status.as_str(),
                        "pending" | "committed" | "cancelled" | "expired"
                    )
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "record sequence/id/time/status mismatch",
                        false,
                    ));
                }
                match record.status.as_str() {
                    "pending" => {
                        if record.reward.is_some()
                            || record.outcome.is_some()
                            || record.outcome_time_ms.is_some()
                            || record.feedback_request_id.is_some()
                            || record.learning_update
                            || record.risk_update
                        {
                            return Err(AdaptiveError::new(
                                "invalid_state",
                                "pending record contains terminal observation",
                                false,
                            ));
                        }
                    }
                    "committed" => {
                        if record.reward.is_none()
                            || record.outcome.is_none()
                            || record.outcome_time_ms.is_none()
                            || record.feedback_request_id.is_none()
                        {
                            return Err(AdaptiveError::new(
                                "invalid_state",
                                "committed record lacks stable observation correlation",
                                false,
                            ));
                        }
                        if let Some(feedback_request_id) = &record.feedback_request_id {
                            validate_request_id(feedback_request_id)?;
                            if !committed_feedback_requests.insert(feedback_request_id) {
                                return Err(AdaptiveError::new(
                                    "invalid_state",
                                    "one feedback request id cannot own multiple decisions",
                                    false,
                                ));
                            }
                        }
                    }
                    _ => {
                        if record.reward.is_some() || record.outcome.is_some() {
                            return Err(AdaptiveError::new(
                                "invalid_state",
                                "terminal non-committed record contains observation",
                                false,
                            ));
                        }
                    }
                }
                if record.selected.is_none() {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "decision record has no selected action",
                        false,
                    ));
                }
            }
            for (request_id, entry) in &p.requests {
                validate_request_id(request_id)?;
                if entry.kind == "decide"
                    && entry.decide_request_sequence >= p.next_decide_request_sequence
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "Decide request high-water mark does not cover retained entry",
                        false,
                    ));
                }
                if entry.kind != "decide" && entry.decide_request_sequence != 0 {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "non-Decide request has an authorization sequence",
                        false,
                    ));
                }
                if entry.request_sequence == 0
                    || entry.request_sequence >= p.next_request_sequence
                    || !request_sequences.insert(entry.request_sequence)
                    || !matches!(entry.kind.as_str(), "decide" | "feedback" | "cancel")
                    || entry.request_hash.len() != 64
                    || !entry.request_hash.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "request sequence/kind/hash mismatch",
                        false,
                    ));
                }
                if entry.sequence != 0 {
                    if entry.decision_id.is_none() {
                        return Err(AdaptiveError::new(
                            "invalid_state",
                            "selected request index lacks decision identity",
                            false,
                        ));
                    }
                    let Some(record) = p.records.get(&entry.sequence) else {
                        return Err(AdaptiveError::new(
                            "invalid_state",
                            "request index points to a missing decision record",
                            false,
                        ));
                    };
                    if entry.decision_id.as_deref() != Some(record.decision_id.as_str()) {
                        return Err(AdaptiveError::new(
                            "invalid_state",
                            "request/decision identity mismatch",
                            false,
                        ));
                    }
                    if entry.kind == "decide" && entry.pinned != (record.status == "pending") {
                        return Err(AdaptiveError::new(
                            "invalid_state",
                            "pending decide pin mismatch",
                            false,
                        ));
                    }
                } else if entry.kind != "decide" || entry.decision_id.is_some() || entry.pinned {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "invalid defer request index",
                        false,
                    ));
                }
            }
        }
        Ok(())
    }

    /// Explicitly approve the current learner as the rollback point. This is
    /// separate from the latest-step state and must follow health validation.
    pub fn mark_previous_good<F>(
        &self,
        scope: &AdaptiveScopeV1,
        now_ms: u64,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        let mut state = self.state.lock().map_err(|_| internal("lock"))?;
        self.ensure_commit_known_locked()?;
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let mut candidate = state.clone();
        let p = &mut candidate.partitions[index].1;
        let state_sha256 = learner_state_digest(&p.learner)?;
        let source = p.active_asset.clone();
        let (
            source_asset_identity,
            source_status,
            source_pack,
            source_manifest,
            source_model,
            source_handler,
        ) = match source {
            Some(active) => (
                active.asset_identity,
                active.provenance_status,
                active.distribution_sha256,
                active.manifest_canonical_sha256,
                active.model_state_sha256,
                active.handler_module_sha256,
            ),
            None => (None, "legacyUnverified".into(), None, None, None, None),
        };
        let policy = Some(PolicyCheckpointV1 {
            drift: p.drift.clone(),
            risk_stats: p.risk_stats.clone(),
            action_values: p.action_values.clone(),
            action_support: p.action_support.clone(),
            recovery_last_seen: p.recovery_last_seen.clone(),
            intelligence: p.intelligence.clone(),
            risk_observation_updates: p.risk_observation_updates,
            recovery_until_decision: p.recovery_until_decision,
            probe_window: p.probe_window,
            probes_in_window: p.probes_in_window,
        });
        p.previous_good = Some(GoodCheckpointV1 {
            learner: p.learner.clone(),
            epoch: p.epoch,
            state_revision: p.revision,
            learning_updates: p.learner.learning_updates(),
            marked_at_ms: now_ms,
            model_state_sha256: state_sha256.clone(),
            source_asset_identity: source_asset_identity.clone(),
            source_provenance_status: source_status,
            source_distribution_sha256: source_pack,
            source_manifest_sha256: source_manifest,
            source_model_state_sha256: source_model,
            source_handler_module_sha256: source_handler,
            policy_restored: true,
            policy,
        });
        let from_epoch = p.epoch;
        self.push_admin_record(
            p,
            AdminRecordV1 {
                kind: "mark-good".into(),
                from_asset_identity: source_asset_identity.clone(),
                to_asset_identity: source_asset_identity,
                candidate_pack_sha256: None,
                candidate_manifest_sha256: None,
                candidate_model_state_sha256: None,
                learner_canonical_sha256: state_sha256,
                optimizer_contract: optimizer_contract(&p.learner)?,
                loss_contract: loss_contract(&p.learner)?,
                from_epoch,
                to_epoch: from_epoch,
                state_revision: p.revision.saturating_add(1),
                at_ms: now_ms,
                policy_restored: None,
            },
        )?;
        let evidence = self.commit_admin_partition(&mut candidate, index, persist)?;
        *state = candidate;
        Ok(evidence)
    }

    /// Promote the currently staged/candidate learner. Candidate loading is
    /// explicit and validated before this call; activation always fences the
    /// old decision epoch and drops unreconciled pending/request state.
    pub fn promote_candidate<F>(
        &self,
        scope: &AdaptiveScopeV1,
        candidate: SharedLearnerV1,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        self.promote_candidate_with_asset(scope, candidate, CandidateAssetV1::default(), persist)
    }

    pub fn promote_candidate_with_asset<F>(
        &self,
        scope: &AdaptiveScopeV1,
        candidate: SharedLearnerV1,
        asset: CandidateAssetV1,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        if candidate.feature_count() != self.config.feature_count {
            return Err(AdaptiveError::new(
                "feature_mismatch",
                "candidate learner feature count differs from active model",
                false,
            ));
        }
        let candidate_optimizer = optimizer_contract(&candidate)?;
        let candidate_loss = loss_contract(&candidate)?;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?;
        self.ensure_commit_known_locked()?;
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let mut candidate_state = state.clone();
        let p = &mut candidate_state.partitions[index].1;
        let active_optimizer = optimizer_contract(&p.learner)?;
        let active_loss = loss_contract(&p.learner)?;
        if candidate_optimizer != active_optimizer || candidate_loss != active_loss {
            return Err(AdaptiveError::new(
                "learner_contract_mismatch",
                format!(
                    "candidate optimizer/loss contract differs from active learner (active optimizer={active_optimizer}, loss={active_loss}; candidate optimizer={candidate_optimizer}, loss={candidate_loss}); implicit upgrade is disabled"
                ),
                false,
            ));
        }
        let from_asset = p
            .active_asset
            .as_ref()
            .and_then(|a| a.asset_identity.clone());
        let from_epoch = p.epoch;
        p.learner = candidate;
        p.drift = self.initial_drift.clone();
        p.recovery_until_decision = 0;
        self.fence_epoch(p)?;
        let learner_sha = learner_state_digest(&p.learner)?;
        p.active_asset = Some(AssetProvenanceV1 {
            execution_mode: self.config.execution_mode.clone(),
            handler_module_sha256: self.config.handler_module_sha256.clone(),
            provenance_status: if asset.asset_identity.is_some() {
                "candidateVerified".into()
            } else {
                "unverifiedTest".into()
            },
            asset_identity: asset.asset_identity.clone(),
            distribution_sha256: asset.distribution_sha256.clone(),
            manifest_canonical_sha256: asset.manifest_canonical_sha256.clone(),
            model_state_sha256: asset.model_state_sha256.clone(),
            learner_canonical_sha256: learner_sha.clone(),
            optimizer_contract: candidate_optimizer.clone(),
            loss_contract: candidate_loss.clone(),
            activated_at_ms: asset.activated_at_ms,
            epoch: p.epoch,
            state_revision: p.revision.saturating_add(1),
        });
        self.push_admin_record(
            p,
            AdminRecordV1 {
                kind: "promote".into(),
                from_asset_identity: from_asset,
                to_asset_identity: asset.asset_identity,
                candidate_pack_sha256: asset.distribution_sha256,
                candidate_manifest_sha256: asset.manifest_canonical_sha256,
                candidate_model_state_sha256: asset.model_state_sha256,
                learner_canonical_sha256: learner_sha,
                optimizer_contract: candidate_optimizer,
                loss_contract: candidate_loss,
                from_epoch,
                to_epoch: p.epoch,
                state_revision: p.revision.saturating_add(1),
                at_ms: asset.activated_at_ms,
                policy_restored: None,
            },
        )?;
        let evidence = self.commit_admin_partition(&mut candidate_state, index, persist)?;
        *state = candidate_state;
        Ok(evidence)
    }

    /// Roll back to the explicitly approved good learner. Without such a point
    /// this fails closed instead of guessing from the latest optimizer step.
    pub fn rollback_previous_good<F>(
        &self,
        scope: &AdaptiveScopeV1,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        self.rollback_previous_good_at(scope, 0, persist)
    }

    pub fn rollback_previous_good_at<F>(
        &self,
        scope: &AdaptiveScopeV1,
        now_ms: u64,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        let mut state = self.state.lock().map_err(|_| internal("lock"))?;
        self.ensure_commit_known_locked()?;
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let mut candidate_state = state.clone();
        let p = &mut candidate_state.partitions[index].1;
        let good = p.previous_good.clone().ok_or_else(|| {
            AdaptiveError::new(
                "no_previous_good",
                "no explicitly health-approved checkpoint; refusing latest-step rollback",
                false,
            )
        })?;
        let actual = learner_state_digest(&good.learner)?;
        if actual != good.model_state_sha256
            || good.learner.learning_updates() != good.learning_updates
        {
            return Err(AdaptiveError::new(
                "invalid_previous_good",
                "previous-good checkpoint identity mismatch",
                false,
            ));
        }
        let from_asset = p
            .active_asset
            .as_ref()
            .and_then(|a| a.asset_identity.clone());
        let from_epoch = p.epoch;
        p.learner = good.learner;
        // Fence first: it always clears decision records/request authority,
        // regardless of whether a complete policy snapshot can be restored.
        self.fence_epoch(p)?;
        let policy_restored = if let Some(policy) = good.policy.clone() {
            p.drift = policy.drift;
            p.risk_stats = policy.risk_stats;
            p.action_values = policy.action_values;
            p.action_support = policy.action_support;
            p.recovery_last_seen = policy.recovery_last_seen;
            if let Some(mut intelligence) = policy.intelligence {
                if let Some(pending) = &mut intelligence.pending_latents {
                    *pending =
                        PendingLatentCache::new(pending.capacity()).map_err(|e| internal(&e))?;
                }
                p.intelligence = Some(intelligence);
            }
            p.risk_observation_updates = policy.risk_observation_updates;
            p.recovery_until_decision = policy.recovery_until_decision;
            // Never restore probe_window/probes_in_window from a checkpoint:
            // those are consumed host authorizations, not rollbackable model
            // knowledge. fence_epoch preserved the current monotonic budget.
            true
        } else {
            // Legacy checkpoint recorded no policy shape: retain the safe
            // reset performed by fence_epoch, never pretend None was empty.
            false
        };
        p.last_rollback_policy_restored = Some(policy_restored);
        let restored_identity = good.source_asset_identity.clone();
        let restored_status = if policy_restored {
            good.source_provenance_status.clone()
        } else {
            "legacyUnverified".into()
        };
        let learner_sha = learner_state_digest(&p.learner)?;
        let optimizer = optimizer_contract(&p.learner)?;
        let loss = loss_contract(&p.learner)?;
        p.active_asset = Some(AssetProvenanceV1 {
            execution_mode: self.config.execution_mode.clone(),
            handler_module_sha256: good
                .source_handler_module_sha256
                .clone()
                .or_else(|| self.config.handler_module_sha256.clone()),
            provenance_status: restored_status,
            asset_identity: restored_identity.clone(),
            distribution_sha256: good.source_distribution_sha256.clone(),
            manifest_canonical_sha256: good.source_manifest_sha256.clone(),
            model_state_sha256: good.source_model_state_sha256.clone(),
            learner_canonical_sha256: learner_sha.clone(),
            optimizer_contract: optimizer.clone(),
            loss_contract: loss.clone(),
            activated_at_ms: now_ms,
            epoch: p.epoch,
            state_revision: p.revision.saturating_add(1),
        });
        self.push_admin_record(
            p,
            AdminRecordV1 {
                kind: "rollback".into(),
                from_asset_identity: from_asset,
                to_asset_identity: restored_identity,
                candidate_pack_sha256: None,
                candidate_manifest_sha256: good.source_manifest_sha256.clone(),
                candidate_model_state_sha256: good.source_model_state_sha256.clone(),
                learner_canonical_sha256: learner_sha,
                optimizer_contract: optimizer,
                loss_contract: loss,
                from_epoch,
                to_epoch: p.epoch,
                state_revision: p.revision.saturating_add(1),
                at_ms: now_ms,
                policy_restored: Some(policy_restored),
            },
        )?;
        let evidence = self.commit_admin_partition(&mut candidate_state, index, persist)?;
        *state = candidate_state;
        Ok(evidence)
    }

    /// Explicit administrative epoch change used by reset/promote/rollback.
    /// Ordinary learning never calls this.
    pub fn advance_epoch_for_test<F>(
        &self,
        scope: &AdaptiveScopeV1,
        now_ms: u64,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        let _ = now_ms;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?;
        self.ensure_commit_known_locked()?;
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let mut candidate_state = state.clone();
        let p = &mut candidate_state.partitions[index].1;
        self.fence_epoch(p)?;
        let evidence = self.commit_admin_partition(&mut candidate_state, index, persist)?;
        *state = candidate_state;
        Ok(evidence)
    }

    fn persist_proposed<F>(
        &self,
        persist: F,
        state: &AdaptiveRuntimeSnapshotV1,
    ) -> Result<(), AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        persist(state).map_err(|message| {
            self.commit_unknown
                .store(true, std::sync::atomic::Ordering::Release);
            AdaptiveError::new("durable_commit_failed", message, true)
        })
    }

    fn fence_epoch(&self, p: &mut PartitionStateV1) -> Result<(), AdaptiveError> {
        p.epoch = p
            .epoch
            .checked_add(1)
            .ok_or_else(|| internal("epoch overflow"))?;
        p.next_sequence = 1;
        p.next_request_sequence = 1;
        p.next_decide_request_sequence = 1;
        p.retained_floor = 1;
        p.last_received_at_ms = 0;
        p.records.clear();
        p.requests.clear();
        p.risk_stats.clear();
        p.action_values.clear();
        p.action_support.clear();
        p.recovery_last_seen.clear();
        if let Some(intelligence) = &mut p.intelligence
            && let Some(pending) = &mut intelligence.pending_latents
        {
            // Epoch fencing invalidates every old decision association. Keep
            // learned model/history knowledge, but drop unredeemed latents.
            *pending = PendingLatentCache::new(pending.capacity()).map_err(|e| internal(&e))?;
        }
        p.risk_observation_updates = 0;
        p.recovery_until_decision = 0;
        // Probe authorization already consumed by the host is an external
        // fact. Epoch fencing invalidates execution identities, not the
        // monotonic decision clock or this window's spent exploration budget.
        p.probe_window = p.decisions_seen / 256;
        Ok(())
    }

    fn push_admin_record(
        &self,
        p: &mut PartitionStateV1,
        record: AdminRecordV1,
    ) -> Result<(), AdaptiveError> {
        if record.state_revision == 0 {
            return Err(internal("admin record revision must be positive"));
        }
        p.admin_records.push(record);
        if p.admin_records.len() > MAX_ADMIN_RECORDS {
            let remove = p.admin_records.len() - MAX_ADMIN_RECORDS;
            p.admin_records.drain(..remove);
        }
        Ok(())
    }

    fn commit_admin_partition<F>(
        &self,
        state: &mut AdaptiveRuntimeSnapshotV1,
        index: usize,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        let p = &mut state.partitions[index].1;
        p.revision = p.revision.checked_add(1).ok_or_else(|| {
            AdaptiveError::new("revision_overflow", "state revision overflow", false)
        })?;
        if let Some(active) = &mut p.active_asset {
            active.state_revision = p.revision;
            active.epoch = p.epoch;
        }
        p.durable_sha256 = partition_digest(p)?;
        let evidence = self.evidence(p);
        sort_partitions(state);
        self.commit_locked(state, persist)?;
        Ok(evidence)
    }

    fn commit_locked<F>(
        &self,
        state: &mut AdaptiveRuntimeSnapshotV1,
        persist: F,
    ) -> Result<(), AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        sort_partitions(state);
        state.checksum_sha256 = snapshot_checksum(state)?;
        let encoded = serde_json::to_vec(state).map_err(|e| internal(&e.to_string()))?;
        let pending = state
            .partitions
            .iter()
            .flat_map(|(_, p)| p.records.values())
            .filter(|r| r.status == "pending")
            .count();
        // Reserve the actual terminal observation and one bounded feedback
        // correlation for every outstanding decision. Feature/weight vectors
        // already exist in the pending record and learner, so do not charge a
        // hypothetical second copy of them. The JSON escaping bound covers
        // request/action/decision IDs and finite numeric representations.
        let per_pending = 2_048usize;
        let required = encoded
            .len()
            .checked_add(pending.saturating_mul(per_pending))
            .ok_or_else(|| internal("snapshot reservation overflow"))?;
        if required > self.config.max_snapshot_bytes {
            return Err(AdaptiveError::new(
                "capacity_exceeded",
                "prospective snapshot plus outstanding-feedback reservation exceeds byte budget",
                true,
            ));
        }
        self.persist_proposed(persist, state)
    }
}

fn discard_decision_latent(
    intelligence_state: &mut Option<IntelligenceStateV1>,
    record: &DecisionRecordV1,
) {
    let Some(receipt) = record.neural_receipt.as_ref() else {
        return;
    };
    if let Some(pending) = intelligence_state
        .as_mut()
        .and_then(|state| state.pending_latents.as_mut())
        && pending.contains(receipt)
    {
        // Removal cannot fail after contains; terminal ledger transitions are
        // not blocked by an optional research-cache bookkeeping error.
        let _ = pending.remove(receipt);
    }
}

fn unpin_decision_requests(p: &mut PartitionStateV1, sequence: u64) {
    for entry in p.requests.values_mut() {
        if entry.kind == "decide" && entry.sequence == sequence {
            entry.pinned = false;
        }
    }
}

fn record_decision_mode(record: &DecisionRecordV1) -> String {
    record.decision_mode.clone()
}

fn set_reply_evidence(reply: &mut AdaptiveReplyV1, evidence: EvidenceStateV1) {
    match reply {
        AdaptiveReplyV1::Decision(receipt) => receipt.state = evidence,
        AdaptiveReplyV1::Feedback(receipt) => receipt.state = evidence,
        AdaptiveReplyV1::Cancel(receipt) => receipt.state = evidence,
        AdaptiveReplyV1::Query(receipt) => receipt.state = evidence,
        AdaptiveReplyV1::Evidence(current) => *current = evidence,
        AdaptiveReplyV1::NeuralEvidence(_) => {}
        AdaptiveReplyV1::Diagnostics(_) => {}
    }
}

struct ActionSelectionV1 {
    selected: Option<SelectedActionV1>,
    mode: String,
    diagnostics: DecisionPolicyDiagnosticsV1,
    intelligence: Option<DecisionLearningPlanV1>,
}

#[derive(Debug, Clone)]
struct DecisionLearningPlanV1 {
    prior: f64,
    latent: Option<DecisionLatent>,
}

#[derive(Debug, Clone)]
struct ScoredActionV1<'a> {
    candidate: &'a AdaptiveCandidateV1,
    context: u8,
    raw_score: f64,
    penalty: f64,
    adjusted: f64,
    effective_observations: f64,
    observations: u64,
    blocked: bool,
    stale: bool,
    reason: String,
    support: u64,
    value_key: String,
    feature_tie_key: String,
    prior: f64,
    decision_latent: Option<DecisionLatent>,
}

fn choose_action(
    engine: &AdaptiveRuntimeEngineV1,
    p: &PartitionStateV1,
    view: &AdaptiveViewV1,
    probe_permit: bool,
    recovering: bool,
    residual_heuristic: bool,
    now_ms: u64,
) -> Result<ActionSelectionV1, AdaptiveError> {
    let mut diagnostics = DecisionPolicyDiagnosticsV1 {
        recovery_active: recovering,
        probe_permitted: probe_permit,
        probes_in_window: p.probes_in_window,
        probe_cap: MAX_PROBES_PER_WINDOW,
        safe_fallback: false,
        exact_score_tie: false,
        identical_feature_tie: false,
        defer_reason: None,
        scores: Vec::new(),
    };
    let strong_recovery = IntelligenceKind::parse(&engine.config.value_mode)
        == Some(IntelligenceKind::StrongRecovery);
    let allowed = view
        .candidates
        .iter()
        .filter(|c| c.allowed)
        .collect::<Vec<_>>();
    if allowed.is_empty() {
        diagnostics.defer_reason = Some("no_allowed_action".into());
        return Ok(ActionSelectionV1 {
            selected: None,
            mode: "defer".into(),
            diagnostics,
            intelligence: None,
        });
    }

    let mut scored = Vec::with_capacity(allowed.len());
    for candidate in allowed {
        let kind = IntelligenceKind::parse(&engine.config.value_mode);
        let shared_score = if kind.is_some() {
            0.0
        } else {
            engine.predict(&p.learner, &candidate.features)?
        };
        let heuristic = routing_heuristic_v4(&candidate.features);
        let legacy_prior = if residual_heuristic || kind == Some(IntelligenceKind::StrongRecovery) {
            heuristic
        } else {
            0.0
        };
        let mut raw_score = shared_score + legacy_prior;
        let mut scored_latent = None;
        let model_prior = if matches!(
            kind,
            Some(
                IntelligenceKind::HistoryPooling
                    | IntelligenceKind::TemporalT1
                    | IntelligenceKind::TemporalT2
            )
        ) {
            neural_prior(engine, &candidate.features)?
        } else if residual_heuristic
            || engine
                .config
                .intelligence
                .as_ref()
                .and_then(|v| v.get("residual"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        {
            heuristic
        } else {
            0.0
        };
        if let Some(kind) = kind {
            let intelligence = p.intelligence.as_ref().ok_or_else(|| {
                AdaptiveError::new("invalid_state", "missing intelligence state", false)
            })?;
            raw_score = match kind {
                IntelligenceKind::StrongRecovery => raw_score,
                IntelligenceKind::AdaptiveMemory => {
                    let memory = intelligence
                        .memory
                        .as_ref()
                        .ok_or_else(|| internal("missing memory"))?;
                    let context = risk_context(&candidate.features);
                    let memory_now = now_ms.max(
                        memory
                            .get(&candidate.id, context)
                            .map(|bucket| bucket.last_event_time_ms)
                            .unwrap_or(0),
                    );
                    memory
                        .fused_mean(&candidate.id, context, model_prior, memory_now)
                        .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?
                }
                IntelligenceKind::DiscountedBandit => {
                    intelligence
                        .bandit
                        .as_ref()
                        .ok_or_else(|| internal("missing bandit"))?
                        .predict_with_prior_at(
                            &candidate.features,
                            model_prior,
                            now_ms.max(
                                intelligence
                                    .bandit
                                    .as_ref()
                                    .and_then(|bandit| bandit.clock_ms())
                                    .unwrap_or(0),
                            ),
                        )
                        .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?
                        .mean
                }
                IntelligenceKind::TinyMlp => {
                    model_prior
                        + intelligence
                            .mlp
                            .as_ref()
                            .ok_or_else(|| internal("missing mlp"))?
                            .predict(&candidate.features)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?
                }
                IntelligenceKind::TinyMlpMultiHead => {
                    let prediction = intelligence
                        .multihead
                        .as_ref()
                        .ok_or_else(|| internal("missing multihead"))?
                        .predict(&candidate.features)
                        .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                    multihead_utility(
                        &candidate.features,
                        prediction.quality,
                        prediction.cost,
                        prediction.latency,
                    )
                }
                IntelligenceKind::LinearMultiHead => {
                    let (quality, cost, latency, _) = intelligence
                        .linear_multihead
                        .as_ref()
                        .ok_or_else(|| internal("missing linear multihead"))?
                        .predict(&candidate.features)
                        .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                    multihead_utility(&candidate.features, quality, cost, latency)
                }
                IntelligenceKind::HistoryPooling
                | IntelligenceKind::TemporalT1
                | IntelligenceKind::TemporalT2 => {
                    let history = intelligence
                        .history
                        .as_ref()
                        .ok_or_else(|| internal("missing history"))?;
                    let tokens = history
                        .tokens(
                            now_ms,
                            engine.config.ttl_ms,
                            Some(&history_candidate_id(&candidate.id)),
                            &candidate.features,
                        )
                        .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                    let semantics = engine
                        .config
                        .research_semantics
                        .as_ref()
                        .ok_or_else(|| internal("missing canonical semantics"))?;
                    if kind == IntelligenceKind::HistoryPooling {
                        let model = intelligence
                            .pooling
                            .as_ref()
                            .ok_or_else(|| internal("missing independent history pooling model"))?;
                        let encoding = model
                            .encode(&tokens)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        let learned = model
                            .predict_encoding(&encoding)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        semantics
                            .prediction(learned, model_prior)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?
                    } else {
                        let encoder = engine
                            .config
                            .temporal_encoder
                            .as_ref()
                            .ok_or_else(|| internal("missing temporal encoder"))?;
                        let latent = encoder
                            .pooled_latent(&tokens, engine.config.pool_mode)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        let decision = DecisionLatent::canonical(latent, model_prior, semantics)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        let head = if kind == IntelligenceKind::TemporalT2 {
                            intelligence
                                .head
                                .as_ref()
                                .ok_or_else(|| internal("missing online head"))?
                        } else {
                            engine
                                .config
                                .temporal_fixed_head
                                .as_ref()
                                .ok_or_else(|| internal("missing fixed temporal head"))?
                        };
                        let learned = head
                            .predict(&decision)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        let prediction = decision
                            .predicted_reward(learned)
                            .map_err(|e| AdaptiveError::new("prediction_failed", e, false))?;
                        if kind == IntelligenceKind::TemporalT2 {
                            scored_latent = Some(decision);
                        }
                        prediction
                    }
                }
            };
        }
        let context = risk_context(&candidate.features);
        let risk_key_string = risk_key(&candidate.id, context);
        let recovery_contextual = strong_recovery
            && parse_intelligence_config(engine.config.intelligence.as_ref())?.recovery_context;
        let contextual_values = matches!(
            engine.config.value_mode.as_str(),
            "contextEwma" | "blendedEwma"
        ) || recovery_contextual;
        let value_key = risk_key(&candidate.id, if contextual_values { context } else { 0 });
        let local_stat = if engine.config.value_mode == "shared" {
            None
        } else {
            p.action_values.get(&value_key)
        };
        let raw_score = match local_stat {
            Some(stat) if engine.config.value_mode == "blendedEwma" => {
                // Preserve the shared/teacher prior while local evidence is
                // sparse. Four selected observations reach the full local
                // estimate; this is deliberately simpler than a second model.
                let local_weight = (stat.observations as f64 / 4.0).clamp(0.0, 1.0);
                raw_score + local_weight * (stat.mean_reward - raw_score)
            }
            Some(stat) => stat.mean_reward,
            None => raw_score,
        };
        let (penalty, effective, observations, timeout, latency_error, cost_error, last_observed) =
            match p.risk_stats.get(&risk_key_string) {
                Some(stat) => {
                    let effective =
                        decayed_observations(stat, now_ms, engine.config.risk_half_life_ms);
                    let confidence =
                        (effective / RISK_FULL_CONFIDENCE_OBSERVATIONS).clamp(0.0, 1.0);
                    let penalty = confidence
                        * (RISK_TIMEOUT_PENALTY * stat.timeout_rate_ewma
                            + RISK_LATENCY_PENALTY * stat.latency_error_ewma.clamp(0.0, 1.5)
                            + RISK_COST_PENALTY * stat.cost_error_ewma.clamp(0.0, 1.0));
                    (
                        penalty,
                        effective,
                        stat.observations,
                        stat.timeout_rate_ewma,
                        stat.latency_error_ewma,
                        stat.cost_error_ewma,
                        Some(stat.last_observed_at_ms),
                    )
                }
                None => (0.0, 0.0, 0, 0.0, 0.0, 0.0, None),
            };
        let blocked = effective >= RISK_BLOCK_MIN_EFFECTIVE_OBSERVATIONS
            && timeout >= RISK_BLOCK_TIMEOUT_RATE;
        let reason = if blocked {
            format!(
                "risk_block:timeout_rate={:.3},effective_observations={:.2}",
                timeout, effective
            )
        } else if observations == 0 {
            "unknown:no_selected_action_outcome;no_zero_risk_imputed".into()
        } else if penalty > 0.0 {
            format!(
                "risk_adjusted:latency_error={latency_error:.3},cost_error={cost_error:.3},timeout_rate={timeout:.3},confidence={:.2}",
                (effective / RISK_FULL_CONFIDENCE_OBSERVATIONS).clamp(0.0, 1.0)
            )
        } else {
            "observed:no_positive_risk_penalty".into()
        };
        let stale = last_observed
            .is_none_or(|last| now_ms.saturating_sub(last) >= engine.config.stale_after_ms);
        let recovery_last_seen = if strong_recovery {
            p.recovery_last_seen.get(&value_key).copied()
        } else {
            None
        };
        let stale = if strong_recovery {
            recovery_last_seen
                .is_none_or(|last| now_ms.saturating_sub(last) >= engine.config.stale_after_ms)
        } else {
            stale
        };
        let feature_tie_key = canonical_features(&candidate.features)?;
        // Frozen policy keeps the support captured at freeze activation; it
        // never increments it from later feedback.
        let support = p.action_support.get(&candidate.id).copied().unwrap_or(0);
        scored.push(ScoredActionV1 {
            candidate,
            context,
            raw_score,
            penalty,
            adjusted: raw_score - penalty,
            effective_observations: effective,
            observations,
            blocked,
            stale,
            reason,
            support,
            value_key,
            feature_tie_key,
            prior: model_prior,
            decision_latent: scored_latent,
        });
    }

    scored.sort_by(|a, b| {
        let ordering = b.adjusted.total_cmp(&a.adjusted);
        if strong_recovery {
            // Python max(... key=(score, id)) and min(... key=(last, id))
            // resolve exact ties by descending/ascending ID respectively.
            ordering.then_with(|| b.candidate.id.cmp(&a.candidate.id))
        } else {
            ordering
                .then_with(|| b.feature_tie_key.cmp(&a.feature_tie_key))
                .then_with(|| b.candidate.id.cmp(&a.candidate.id))
        }
    });
    diagnostics.exact_score_tie = scored
        .windows(2)
        .any(|pair| pair[0].adjusted == pair[1].adjusted);
    diagnostics.identical_feature_tie = scored.windows(2).any(|pair| {
        pair[0].adjusted == pair[1].adjusted && pair[0].feature_tie_key == pair[1].feature_tie_key
    });

    // Probe selection is information-seeking only. It never overrides a hard
    // risk block, host allowlist or budget. Under full policy freeze support is
    // constant and the same fixed feature/ID order is used on every step.
    let least_support = scored
        .iter()
        .filter(|s| !s.blocked)
        .map(|s| s.support)
        .min();
    let mut probe_pool = if strong_recovery {
        scored.iter().filter(|s| !s.blocked).collect::<Vec<_>>()
    } else {
        scored
            .iter()
            .filter(|s| !s.blocked && Some(s.support) == least_support)
            .collect::<Vec<_>>()
    };
    let probe_candidate = if strong_recovery {
        // RecoveryBaseline probes the least recently selected permitted
        // candidate. Unknown selection time sorts before every observed time,
        // then ascending action ID breaks ties.
        probe_pool.sort_by(|a, b| {
            let a_last = p.recovery_last_seen.get(&a.value_key);
            let b_last = p.recovery_last_seen.get(&b.value_key);
            a_last
                .cmp(&b_last)
                .then_with(|| a.candidate.id.cmp(&b.candidate.id))
        });
        probe_pool.first().copied()
    } else {
        // decisions_seen has already advanced for this decision. Probe ordinal is
        // fixed by logical step, not by feedback or by the number of prior probes
        // actually consumed; defers therefore cannot reset exploration cadence.
        let probe_ordinal = p
            .decisions_seen
            .saturating_sub(1)
            .saturating_div(PROBE_INTERVAL_DECISIONS);
        if probe_pool.is_empty() {
            None
        } else {
            let index = (probe_ordinal as usize) % probe_pool.len();
            Some(probe_pool[index])
        }
    };
    let best_exploit = scored.iter().find(|s| !s.blocked && s.adjusted > 0.0);
    // Match online_v6.RecoveryBaseline: permission alone does not force an
    // information probe while a fresh positive exploit is available. During
    // recovery or after stale/unknown support, use the permitted least-
    // supported candidate instead of overriding risk or budget.
    let should_probe = probe_permit
        && probe_candidate.is_some()
        && (best_exploit.is_none()
            || (!strong_recovery && recovering && !engine.config.recovery_exploit_first)
            || probe_pool.iter().any(|candidate| candidate.stale));
    let chosen = if should_probe {
        probe_candidate
    } else {
        best_exploit
    };
    let (selected, mode, defer_reason, intelligence_plan) = match chosen {
        Some(candidate) => {
            let mode = if should_probe { "probe" } else { "exploit" }.to_owned();
            let prior = candidate.prior;
            // This is the exact latent computed during scoring. In particular,
            // do not read history again after record_decision below.
            let latent = candidate.decision_latent.clone();
            let selected = SelectedActionV1 {
                id: candidate.candidate.id.clone(),
                features: candidate.candidate.features.clone(),
                // Preserve the selected model's pre-risk utility for residual
                // diagnostics; risk remains a separate penalty.
                predicted_reward: candidate.raw_score,
            };
            (
                Some(selected),
                mode.clone(),
                None,
                Some(DecisionLearningPlanV1 { prior, latent }),
            )
        }
        None => {
            let reason = if scored.iter().all(|s| s.blocked) {
                "all_candidates_risk_blocked"
            } else if scored.iter().all(|s| s.adjusted <= 0.0) {
                "non_positive_risk_adjusted_score"
            } else {
                "no_legal_candidate"
            };
            (None, "defer".to_owned(), Some(reason.to_owned()), None)
        }
    };
    diagnostics.defer_reason = defer_reason;
    diagnostics.safe_fallback = mode == "exploit" && recovering && chosen.is_some();
    let selected_id = selected.as_ref().map(|a| a.id.as_str());
    diagnostics.scores = scored
        .iter()
        .map(|s| DecisionRiskV1 {
            action_id: s.candidate.id.clone(),
            context: s.context,
            raw_score: s.raw_score,
            risk_penalty: s.penalty,
            risk_adjusted_score: s.adjusted,
            reason: s.reason.clone(),
            observations: s.observations,
            effective_observations: s.effective_observations,
            support: s.support,
            blocked: s.blocked,
            stale: s.stale,
            selected: selected_id == Some(s.candidate.id.as_str()),
        })
        .collect();
    Ok(ActionSelectionV1 {
        selected,
        mode,
        diagnostics,
        intelligence: intelligence_plan,
    })
}

fn optimizer_config_from_state<T: Serialize>(model: &T) -> serde_json::Value {
    serde_json::to_value(model)
        .ok()
        .and_then(|value| value.get("config").cloned())
        .unwrap_or(serde_json::Value::Null)
}

fn validate_partition_intelligence(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    p: &PartitionStateV1,
) -> Result<(), AdaptiveError> {
    let expected = new_intelligence_state(&engine.config)?;
    match (&p.intelligence, &expected) {
        (None, None) => return Ok(()),
        (Some(_), None) | (None, Some(_)) => {
            return Err(AdaptiveError::new(
                "invalid_intelligence_state",
                "intelligence state presence does not match valueMode",
                false,
            ));
        }
        _ => {}
    }
    let Some(state) = p.intelligence.as_ref() else {
        return Ok(());
    };
    if let Some(model) = &state.mlp {
        model
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(model) = &state.multihead {
        model
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(model) = &state.linear_multihead {
        model
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(model) = &state.bandit {
        model
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(model) = &state.memory {
        model
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(history) = &state.history {
        history
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
    }
    if let Some(pooling) = &state.pooling {
        pooling
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
        let expected = expected
            .as_ref()
            .expect("checked above")
            .pooling
            .as_ref()
            .ok_or_else(|| {
                AdaptiveError::new(
                    "invalid_intelligence_state",
                    "pooling state present for non-pooling mode",
                    false,
                )
            })?;
        let expected_pooling = expected;
        if pooling != expected_pooling {
            return Err(AdaptiveError::new(
                "invalid_intelligence_state",
                "frozen historyPooling parameters or optimizer changed during runtime",
                false,
            ));
        }
    }
    let active_kind = IntelligenceKind::parse(&engine.config.value_mode);
    if active_kind == Some(IntelligenceKind::TemporalT1) && state.head.is_some() {
        return Err(AdaptiveError::new(
            "invalid_intelligence_state",
            "T1 must not contain an online head",
            false,
        ));
    }
    if let Some(pending) = &state.pending_latents {
        pending
            .validate()
            .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
        if pending.capacity() > engine.config.max_pending {
            return Err(AdaptiveError::new(
                "invalid_intelligence_state",
                "pending latent capacity exceeds runtime pending bound",
                false,
            ));
        }
        let encoder_digest = engine
            .config
            .temporal_encoder
            .as_ref()
            .ok_or_else(|| internal("pending latent without encoder"))?
            .encoder_digest()
            .map_err(|e| internal(&e))?;
        for record in p.records.values().filter(|r| r.status == "pending") {
            if let Some(receipt) = record.neural_receipt.as_ref() {
                let decision = pending.get(receipt).ok_or_else(|| {
                    AdaptiveError::new(
                        "invalid_intelligence_state",
                        "pending decision lacks its immutable latent",
                        false,
                    )
                })?;
                decision
                    .latent
                    .validate_bound()
                    .map_err(|e| AdaptiveError::new("invalid_intelligence_state", e, false))?;
                if decision.encoder_digest != encoder_digest
                    || decision.latent.encoder_digest.as_deref() != Some(encoder_digest.as_str())
                    || decision.latent.decision_id.as_deref() != Some(receipt)
                    || decision.latent.receipt_id.as_deref() != Some(receipt)
                    || decision.latent.scope_key.as_deref()
                        != Some(canonical_scope_key(scope).as_str())
                    || decision.latent.epoch != Some(p.epoch)
                    || decision.latent.sequence != Some(record.sequence)
                    || decision.latent.created_at_ms != Some(record.created_at_ms)
                    || decision.latent.model_version.as_deref()
                        != Some(engine.config.model_identity.as_str())
                    || decision.latent.prior != record.intelligence_prior.unwrap_or(f64::NAN)
                {
                    return Err(AdaptiveError::new(
                        "invalid_intelligence_state",
                        "pending latent decision/model/prior binding mismatch",
                        false,
                    ));
                }
                if let Some(semantics) = engine.config.research_semantics.as_ref()
                    && (decision.latent.output_mode.as_deref()
                        != Some(semantics.output_mode.as_str())
                        || decision.latent.representation != semantics.representation
                        || decision.latent.prior_id != semantics.prior_id
                        || decision.latent.prior_sha256 != semantics.prior_sha256)
                {
                    return Err(AdaptiveError::new(
                        "invalid_intelligence_state",
                        "pending latent canonical semantics mismatch",
                        false,
                    ));
                }
            }
        }
        let encoded = serde_json::to_value(pending).map_err(|e| internal(&e.to_string()))?;
        for entry in encoded
            .get("entries")
            .and_then(serde_json::Value::as_array)
            .into_iter()
            .flatten()
        {
            let receipt = entry
                .get("receiptId")
                .or_else(|| entry.get("receipt_id"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    AdaptiveError::new(
                        "invalid_intelligence_state",
                        "invalid latent receipt",
                        false,
                    )
                })?;
            let owned = p.records.values().any(|record| {
                record.status == "pending" && record.neural_receipt.as_deref() == Some(receipt)
            });
            if !owned {
                return Err(AdaptiveError::new(
                    "invalid_intelligence_state",
                    "orphan pending latent has no pending decision",
                    false,
                ));
            }
        }
    }
    // Every initialized optional component must match the selected mode.
    let expected = expected.as_ref().expect("checked above");
    let same_components = state.mlp.is_some() == expected.mlp.is_some()
        && state.multihead.is_some() == expected.multihead.is_some()
        && state.linear_multihead.is_some() == expected.linear_multihead.is_some()
        && state.bandit.is_some() == expected.bandit.is_some()
        && state.memory.is_some() == expected.memory.is_some()
        && state.history.is_some() == expected.history.is_some()
        && state.pooling.is_some() == expected.pooling.is_some()
        && state.head.is_some() == expected.head.is_some()
        && state.pending_latents.is_some() == expected.pending_latents.is_some();
    if !same_components {
        return Err(AdaptiveError::new(
            "invalid_intelligence_state",
            "intelligence component set does not match valueMode",
            false,
        ));
    }
    Ok(())
}

fn history_candidate_id(action_id: &str) -> String {
    // History uses identity only for same-candidate matching. A stable digest
    // respects its 80-byte bound even for the runtime's full 128-byte IDs and
    // ensures raw IDs never become model/token features.
    hex::encode(Sha256::digest(action_id.as_bytes()))
}

fn multihead_utility(features: &[f64], quality: f64, cost: f64, latency: f64) -> f64 {
    quality * features[11]
        - features[5] * cost
        - features[6] * latency
        - 0.7 * (features[1] - quality).max(0.0)
}

fn risk_context(features: &[f64]) -> u8 {
    // Stable, pre-registered finite context buckets from the v4 contract.
    ((u8::from(features[0] >= 0.5)) << 1) | u8::from(features[4] >= 0.5)
}

fn risk_key(action_id: &str, context: u8) -> String {
    format!("{action_id}\\u{context}")
}

fn decayed_observations(stat: &RiskStatV1, now_ms: u64, half_life_ms: u64) -> f64 {
    let elapsed = now_ms.saturating_sub(stat.last_observed_at_ms) as f64;
    let decay = (-std::f64::consts::LN_2 * elapsed / half_life_ms as f64).exp();
    stat.effective_observations * decay
}

fn selected_action_value_observations(
    values: &BTreeMap<String, ActionValueStatV1>,
    selected: &SelectedActionV1,
    contextual: bool,
) -> u64 {
    if selected.features.len() < 12 {
        return 0;
    }
    let context = if contextual {
        risk_context(&selected.features)
    } else {
        0
    };
    values
        .get(&risk_key(&selected.id, context))
        .map_or(0, |stat| stat.observations)
}

#[allow(clippy::too_many_arguments)]
fn update_action_value_stat(
    values: &mut BTreeMap<String, ActionValueStatV1>,
    selected: &SelectedActionV1,
    contextual: bool,
    decision_epoch: u64,
    decision_sequence: u64,
    reward: f64,
    observed_at_ms: u64,
    half_life_ms: u64,
    recovery_positive: bool,
    recovery_baseline_order: bool,
) -> Result<(), AdaptiveError> {
    if selected.features.len() < 12 {
        return Err(internal("selected action lacks v4 features"));
    }
    let context = if contextual {
        risk_context(&selected.features)
    } else {
        0
    };
    let key = risk_key(&selected.id, context);
    let next = match values.get(&key) {
        Some(previous) => {
            let previous_order = (
                previous.last_decision_epoch,
                previous.last_decision_sequence,
            );
            if !recovery_baseline_order && (decision_epoch, decision_sequence) < previous_order {
                // Legacy action/context modes protect newer recovery evidence
                // from late older decisions. The Python RecoveryBaseline has no
                // decision-order guard: strongRecovery follows delivery order.
                return Ok(());
            }
            let alpha = if !recovery_baseline_order
                && (recovery_positive || reward > 0.10 && previous.mean_reward <= 0.0)
            {
                0.65
            } else if observed_at_ms.saturating_sub(previous.last_observed_at_ms) > half_life_ms {
                0.70
            } else {
                0.20
            };
            ActionValueStatV1 {
                observations: previous
                    .observations
                    .checked_add(1)
                    .ok_or_else(|| internal("action-value overflow"))?,
                mean_reward: if recovery_baseline_order {
                    (1.0 - alpha) * previous.mean_reward + alpha * reward
                } else {
                    previous.mean_reward + alpha * (reward - previous.mean_reward)
                },
                last_observed_at_ms: if recovery_baseline_order {
                    observed_at_ms
                } else {
                    previous.last_observed_at_ms.max(observed_at_ms)
                },
                last_decision_sequence: if recovery_baseline_order {
                    decision_sequence
                } else if decision_epoch == previous.last_decision_epoch {
                    previous.last_decision_sequence.max(decision_sequence)
                } else {
                    decision_sequence
                },
                last_decision_epoch: if recovery_baseline_order {
                    decision_epoch
                } else {
                    decision_epoch.max(previous.last_decision_epoch)
                },
            }
        }
        None => ActionValueStatV1 {
            observations: 1,
            // RecoveryBaseline initializes the old mean to the first reward,
            // then applies alpha=.70 to that same value: still exactly reward.
            mean_reward: reward,
            last_observed_at_ms: observed_at_ms,
            last_decision_sequence: decision_sequence,
            last_decision_epoch: decision_epoch,
        },
    };
    values.insert(key, next);
    Ok(())
}

fn prune_action_values_map(values: &mut BTreeMap<String, ActionValueStatV1>) {
    if values.len() <= MAX_POLICY_ENTRIES {
        return;
    }
    let mut candidates = values
        .iter()
        .map(|(key, stat)| (stat.observations, stat.last_decision_sequence, key.clone()))
        .collect::<Vec<_>>();
    candidates.sort();
    let remove = values.len() - MAX_POLICY_ENTRIES;
    for (_, _, key) in candidates.into_iter().take(remove) {
        values.remove(&key);
    }
}

#[allow(clippy::too_many_arguments)]
fn update_risk_stat(
    risk_stats: &mut BTreeMap<String, RiskStatV1>,
    action_support: &mut BTreeMap<String, u64>,
    risk_count: &mut u64,
    selected: &SelectedActionV1,
    outcome: &AdaptiveOutcomeV1,
    decision_epoch: u64,
    decision_sequence: u64,
    observed_at_ms: u64,
    half_life_ms: u64,
) -> Result<bool, AdaptiveError> {
    if selected.features.len() < 12 {
        return Err(internal("selected action lacks v4 budget features"));
    }
    let context = risk_context(&selected.features);
    let key = risk_key(&selected.id, context);
    let latency_error = (outcome.actual_latency - selected.features[10]).max(0.0);
    let cost_error = (outcome.actual_cost - selected.features[9]).max(0.0);
    let timeout = if outcome.sla_timeout { 1.0 } else { 0.0 };
    if risk_stats.get(&key).is_some_and(|previous| {
        (decision_epoch, decision_sequence)
            < (
                previous.last_decision_epoch,
                previous.last_decision_sequence,
            )
    }) {
        // The observation remains committed in its decision record. Count it
        // as observed support, but do not roll the current risk EWMA backwards.
        if let Some(previous) = risk_stats.get_mut(&key) {
            previous.observations = previous
                .observations
                .checked_add(1)
                .ok_or_else(|| internal("risk observation overflow"))?;
            previous.support = previous
                .support
                .checked_add(1)
                .ok_or_else(|| internal("risk support overflow"))?;
        }
        let support = action_support.entry(selected.id.clone()).or_insert(0);
        *support = support
            .checked_add(1)
            .ok_or_else(|| internal("action support overflow"))?;
        *risk_count = risk_count
            .checked_add(1)
            .ok_or_else(|| internal("risk observation count overflow"))?;
        return Ok(false);
    }
    let alpha = match risk_stats.get(&key) {
        Some(previous)
            if observed_at_ms.saturating_sub(previous.last_observed_at_ms) > half_life_ms =>
        {
            0.70
        }
        Some(_) => 0.20,
        None => 1.0,
    };
    let next = match risk_stats.get(&key) {
        Some(previous) => {
            // Decay the previous effective count from its own last real
            // observation time, then add exactly this one event.
            let previous_effective = decayed_observations(previous, observed_at_ms, half_life_ms);
            RiskStatV1 {
                action_id: selected.id.clone(),
                context,
                observations: previous
                    .observations
                    .checked_add(1)
                    .ok_or_else(|| internal("risk observation overflow"))?,
                effective_observations: previous_effective + 1.0,
                latency_error_ewma: previous.latency_error_ewma
                    + alpha * (latency_error - previous.latency_error_ewma),
                timeout_rate_ewma: previous.timeout_rate_ewma
                    + alpha * (timeout - previous.timeout_rate_ewma),
                cost_error_ewma: previous.cost_error_ewma
                    + alpha * (cost_error - previous.cost_error_ewma),
                // Outcome time is stable event time. Delayed out-of-order
                // delivery must not move recency backwards.
                last_observed_at_ms: previous.last_observed_at_ms.max(observed_at_ms),
                last_decision_epoch: decision_epoch,
                // A new fence epoch restarts sequence numbering. Maxing across
                // epochs would preserve an old high sequence and reject the
                // first legal observation of the restored epoch.
                last_decision_sequence: if decision_epoch == previous.last_decision_epoch {
                    previous.last_decision_sequence.max(decision_sequence)
                } else {
                    decision_sequence
                },
                support: previous
                    .support
                    .checked_add(1)
                    .ok_or_else(|| internal("action support overflow"))?,
            }
        }
        None => RiskStatV1 {
            action_id: selected.id.clone(),
            context,
            observations: 1,
            effective_observations: 1.0,
            latency_error_ewma: latency_error,
            timeout_rate_ewma: timeout,
            cost_error_ewma: cost_error,
            last_observed_at_ms: observed_at_ms,
            last_decision_epoch: decision_epoch,
            last_decision_sequence: decision_sequence,
            support: 1,
        },
    };
    risk_stats.insert(key, next);
    let support = action_support.entry(selected.id.clone()).or_insert(0);
    *support = support
        .checked_add(1)
        .ok_or_else(|| internal("action support overflow"))?;
    *risk_count = risk_count
        .checked_add(1)
        .ok_or_else(|| internal("risk observation count overflow"))?;
    if risk_stats.len() > MAX_POLICY_ENTRIES {
        prune_risk_stats_map(risk_stats);
    }
    if action_support.len() > MAX_POLICY_ENTRIES {
        prune_action_support_map(action_support);
    }
    Ok(true)
}

fn prune_risk_stats_map(risk_stats: &mut BTreeMap<String, RiskStatV1>) {
    if risk_stats.len() <= MAX_POLICY_ENTRIES {
        return;
    }
    // Evict stale, low-support entries first. A current high-support action is
    // never dropped merely because a burst of one-off dynamic IDs arrived.
    let mut candidates = risk_stats
        .iter()
        .map(|(key, stat)| {
            (
                stat.support,
                stat.last_observed_at_ms,
                stat.observations,
                key.clone(),
            )
        })
        .collect::<Vec<_>>();
    candidates.sort();
    let remove = risk_stats.len() - MAX_POLICY_ENTRIES;
    for (_, _, _, key) in candidates.into_iter().take(remove) {
        risk_stats.remove(&key);
    }
}

fn prune_action_support_map(action_support: &mut BTreeMap<String, u64>) {
    if action_support.len() <= MAX_POLICY_ENTRIES {
        return;
    }
    let mut candidates = action_support
        .iter()
        .map(|(id, support)| (*support, id.clone()))
        .collect::<Vec<_>>();
    candidates.sort();
    let remove = action_support.len() - MAX_POLICY_ENTRIES;
    for (_, id) in candidates.into_iter().take(remove) {
        action_support.remove(&id);
    }
}

fn policy_digest(p: &PartitionStateV1) -> Result<String, AdaptiveError> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct PolicyBody<'a> {
        learner: &'a SharedLearnerV1,
        drift: &'a PageHinkley,
        risk_stats: &'a BTreeMap<String, RiskStatV1>,
        action_values: &'a BTreeMap<String, ActionValueStatV1>,
        action_support: &'a BTreeMap<String, u64>,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        recovery_last_seen: &'a BTreeMap<String, u64>,
        risk_observation_updates: u64,
        recovery_until_decision: u64,
    }
    let bytes = serde_json::to_vec(&PolicyBody {
        learner: &p.learner,
        drift: &p.drift,
        risk_stats: &p.risk_stats,
        action_values: &p.action_values,
        action_support: &p.action_support,
        recovery_last_seen: &p.recovery_last_seen,
        risk_observation_updates: p.risk_observation_updates,
        recovery_until_decision: p.recovery_until_decision,
    })
    .map_err(|e| internal(&e.to_string()))?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| internal(&e.to_string()))?;
    hash_json(&value)
}

fn canonical_features(features: &[f64]) -> Result<String, AdaptiveError> {
    // Exact feature-vector tie-break is invariant under random candidate
    // order and renaming. JSON preserves finite -0.0 versus 0.0; normalize
    // negative zero so mathematically identical vectors tie.
    let normalized = features
        .iter()
        .map(|value| if *value == 0.0 { 0.0 } else { *value })
        .collect::<Vec<_>>();
    hash_json(&normalized)
}

/// Exact Rust translation of the public v4 strong heuristic, used only by the
/// explicitly configured residual candidate and its offline trainer.
pub fn routing_heuristic_v4(f: &[f64]) -> f64 {
    let ability = (0.67 + 0.75 * f[7] - 0.67 * f[0] + 0.44 * f[4] * (f[8] - 0.5)).clamp(0.0, 1.0);
    ability * f[11]
        - f[5] * f[9]
        - f[6] * f[10]
        - 0.7 * (f[1] - (0.67 + 0.75 * f[7] - 0.67 * f[0] + 0.44 * f[4] * (f[8] - 0.5))).max(0.0)
}

/// Length of the latest contiguous non-positive committed-outcome streak in
/// decision order. Newer pending records do not hide the latest observation,
/// while a newer positive outcome ends the streak.
fn consecutive_negative_feedback(p: &PartitionStateV1) -> usize {
    let mut count = 0;
    for record in p.records.values().rev() {
        if record.status != "committed" {
            continue;
        }
        match record.reward {
            Some(reward) if reward <= 0.0 => count += 1,
            _ => break,
        }
    }
    count
}

fn validate_view(view: &AdaptiveViewV1) -> Result<(), AdaptiveError> {
    if view.scenario_id.is_empty()
        || view.scenario_id.len() > MAX_SCENARIO_ID
        || view.candidates.is_empty()
        || view.candidates.len() > MAX_ACTIONS
    {
        return Err(AdaptiveError::new(
            "invalid_view",
            "scenario or candidate count is outside bounds",
            false,
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for candidate in &view.candidates {
        if candidate.id.is_empty()
            || candidate.id.len() > MAX_ACTION_ID
            || !ids.insert(candidate.id.clone())
        {
            return Err(AdaptiveError::new(
                "invalid_action_id",
                "action IDs must be nonempty, bounded and unique",
                false,
            ));
        }
        validate_v4_features(&candidate.features)?;
        if candidate.allowed
            && (candidate.features[9] > candidate.features[2]
                || candidate.features[10] > candidate.features[3])
        {
            return Err(AdaptiveError::new(
                "admission_violation",
                "allowed action exceeds advertised cost/latency budget",
                false,
            ));
        }
    }
    Ok(())
}

/// Validate the fixed v4 24-dimensional contract, including all interaction
/// terms, before a vector can enter the learner or delayed-feedback ledger.
pub fn validate_v4_features(features: &[f64]) -> Result<(), AdaptiveError> {
    rill_ml::adaptive::validate_routing_features_v4(features).map_err(|error| {
        let code = if error.to_string().contains("interaction feature") {
            "feature_identity_mismatch"
        } else {
            "invalid_features"
        };
        AdaptiveError::new(code, error.to_string(), false)
    })
}

fn validate_feedback(
    action: &str,
    reward: f64,
    outcome_time: u64,
    outcome: &AdaptiveOutcomeV1,
    now: u64,
    skew: u64,
) -> Result<(), AdaptiveError> {
    if action.is_empty()
        || action.len() > MAX_ACTION_ID
        || !reward.is_finite()
        || !(-2.0..=2.0).contains(&reward)
    {
        return Err(AdaptiveError::new(
            "invalid_reward",
            "action or reward is outside contract",
            false,
        ));
    }
    if !outcome.quality.is_finite()
        || !(0.0..=1.0).contains(&outcome.quality)
        || !outcome.actual_cost.is_finite()
        || !(0.0..=1.0).contains(&outcome.actual_cost)
        || !outcome.actual_latency.is_finite()
        || !(0.0..=1.5).contains(&outcome.actual_latency)
    {
        return Err(AdaptiveError::new(
            "invalid_outcome",
            "observation is outside v4 ranges",
            false,
        ));
    }
    if outcome_time > now.saturating_add(skew) {
        return Err(AdaptiveError::new(
            "invalid_time",
            "outcome time is beyond permitted future skew",
            false,
        ));
    }
    Ok(())
}

fn validate_request_id(id: &str) -> Result<(), AdaptiveError> {
    if id.is_empty() || id.len() > MAX_REQUEST_ID {
        return Err(AdaptiveError::new(
            "invalid_request_id",
            "request id length",
            false,
        ));
    }
    Ok(())
}

fn scope_decision_namespace(scope: &AdaptiveScopeV1) -> Result<String, AdaptiveError> {
    // Length-prefixed canonical encoding avoids ambiguity between the two
    // scope components. This is a namespace tag, not authentication.
    let canonical = serde_json::to_vec(&(
        scope.client_identity_name.len(),
        &scope.client_identity_name,
        scope.partition_key.len(),
        &scope.partition_key,
    ))
    .map_err(|e| internal(&e.to_string()))?;
    Ok(hex::encode(&Sha256::digest(&canonical)[..16]))
}

fn parse_decision_id(scope: &AdaptiveScopeV1, id: &str, epoch: u64) -> Result<u64, AdaptiveError> {
    let mut parts = id.split('-');
    if parts.next() != Some("d") || parts.next() != Some(&epoch.to_string()) {
        return Err(AdaptiveError::new(
            "stale_epoch_or_sequence",
            "decision epoch does not match current scope",
            false,
        ));
    }
    let sequence = parts
        .next()
        .and_then(|x| x.parse::<u64>().ok())
        .ok_or_else(|| {
            AdaptiveError::new(
                "invalid_decision_id",
                "malformed runtime decision sequence",
                false,
            )
        })?;
    let namespace = parts.next().ok_or_else(|| {
        AdaptiveError::new(
            "invalid_decision_id",
            "decision id has no scope namespace; legacy unscoped ids are not accepted",
            false,
        )
    })?;
    if parts.next().is_some() || namespace != scope_decision_namespace(scope)? {
        return Err(AdaptiveError::new(
            "decision_scope_mismatch",
            "decision id belongs to a different scope",
            false,
        ));
    }
    if sequence == 0 {
        return Err(AdaptiveError::new(
            "invalid_decision_id",
            "zero sequence",
            false,
        ));
    }
    Ok(sequence)
}

fn canonical_scope_key(scope: &AdaptiveScopeV1) -> String {
    format!(
        "{}:{}{}:{}",
        scope.client_identity_name.len(),
        scope.client_identity_name,
        scope.partition_key.len(),
        scope.partition_key
    )
}

fn decision_id(scope: &AdaptiveScopeV1, epoch: u64, sequence: u64) -> String {
    let namespace = scope_decision_namespace(scope).unwrap_or_default();
    format!("d-{epoch}-{sequence}-{namespace}")
}

/// Construct a new Preview Decide correlation ID. Callers must persist the
/// returned ID with their retry journal and reuse that exact value for the
/// same logical request. Feedback/cancel IDs do not use this sequence.
pub fn adaptive_decide_request_id(
    scope: &AdaptiveScopeV1,
    epoch: u64,
    sequence: u64,
) -> Result<String, AdaptiveError> {
    scope.validate()?;
    if epoch == 0 || sequence == 0 {
        return Err(AdaptiveError::new(
            "invalid_request_id",
            "Decide request epoch and sequence must be positive",
            false,
        ));
    }
    Ok(format!(
        "r-{epoch}-{sequence}-{}",
        scope_decision_namespace(scope)?
    ))
}

/// Validate a structured mutating request ID without consulting the bounded
/// index. Returns `None` for a legacy opaque ID; such IDs are accepted only for
/// exact retained retries by the caller. A structured ID with the wrong scope
/// or epoch is always rejected rather than treated as a fresh request.
fn parse_request_id(
    scope: &AdaptiveScopeV1,
    id: &str,
    epoch: u64,
) -> Result<Option<u64>, AdaptiveError> {
    let mut parts = id.split('-');
    if parts.next() != Some("r") {
        return Ok(None);
    }
    let requested_epoch = parts.next().and_then(|x| x.parse::<u64>().ok());
    let sequence = parts.next().and_then(|x| x.parse::<u64>().ok());
    let namespace = parts.next();
    let valid_shape = parts.next().is_none()
        && requested_epoch.is_some()
        && sequence.is_some_and(|value| value > 0)
        && namespace.is_some();
    if !valid_shape {
        return Err(AdaptiveError::new(
            "invalid_request_id",
            "malformed structured request identity",
            false,
        ));
    }
    if requested_epoch != Some(epoch) {
        return Err(AdaptiveError::new(
            "stale_epoch_or_sequence",
            "request epoch does not match current scope",
            false,
        ));
    }
    if namespace != Some(scope_decision_namespace(scope)?.as_str()) {
        return Err(AdaptiveError::new(
            "decision_scope_mismatch",
            "request id belongs to a different scope",
            false,
        ));
    }
    Ok(sequence)
}

fn decide_request_hash(
    scope: &AdaptiveScopeV1,
    view: &AdaptiveViewV1,
    probe_allowed: bool,
) -> Result<String, AdaptiveError> {
    hash_json(&(
        "decide-v2",
        &scope.client_identity_name,
        &scope.partition_key,
        view,
        probe_allowed,
    ))
}

fn feedback_request_hash(
    scope: &AdaptiveScopeV1,
    decision_id: &str,
    action_id: &str,
    reward: f64,
    outcome_time_ms: u64,
    outcome: &AdaptiveOutcomeV1,
) -> Result<String, AdaptiveError> {
    hash_json(&(
        "feedback-v2",
        &scope.client_identity_name,
        &scope.partition_key,
        decision_id,
        action_id,
        reward,
        outcome_time_ms,
        outcome,
    ))
}

fn cancel_request_hash(
    scope: &AdaptiveScopeV1,
    decision_id: &str,
    action_id: &str,
) -> Result<String, AdaptiveError> {
    hash_json(&(
        "cancel-v2",
        &scope.client_identity_name,
        &scope.partition_key,
        decision_id,
        action_id,
    ))
}

fn hash_json<T: Serialize + ?Sized>(value: &T) -> Result<String, AdaptiveError> {
    let bytes = serde_json::to_vec(value).map_err(|e| internal(&e.to_string()))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

fn learner_state_digest(learner: &SharedLearnerV1) -> Result<String, AdaptiveError> {
    let bytes = learner
        .to_json()
        .map_err(|e| AdaptiveError::new("invalid_state", e.to_string(), false))?;
    // Checkpoint digests survive snapshot JSON round-trips. Normalize through
    // serde_json::Value just like partition/snapshot checksums so float
    // formatting differences after restore cannot invalidate a valid point.
    let value: serde_json::Value =
        serde_json::from_str(&bytes).map_err(|e| internal(&e.to_string()))?;
    let canonical = serde_json::to_vec(&value).map_err(|e| internal(&e.to_string()))?;
    Ok(hex::encode(Sha256::digest(canonical)))
}

fn partition_digest(p: &PartitionStateV1) -> Result<String, AdaptiveError> {
    let mut copy = p.clone();
    copy.durable_sha256.clear();
    let bytes = serde_json::to_vec(&copy).map_err(|e| internal(&e.to_string()))?;
    // Hash the actual JSON value representation, not Rust's in-memory float
    // serializer; restore always passes through this same representation.
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| internal(&e.to_string()))?;
    let canonical = serde_json::to_vec(&value).map_err(|e| internal(&e.to_string()))?;
    Ok(hex::encode(Sha256::digest(canonical)))
}

fn snapshot_checksum(s: &AdaptiveRuntimeSnapshotV1) -> Result<String, AdaptiveError> {
    // Partitions are maintained in canonical scope order and maps use
    // BTreeMap, so typed serialization is already deterministic. Avoid a
    // second generic Value tree on every durable decision/feedback.
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Body<'a> {
        format_version: u32,
        model_identity: &'a str,
        feature_schema_hash: &'a str,
        reward_spec: &'a str,
        encoder_id: &'a str,
        encoder_version: &'a str,
        projection_hash: &'a str,
        configuration_sha256: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        asset_identity: &'a Option<String>,
        partitions: &'a Vec<(AdaptiveScopeV1, PartitionStateV1)>,
    }
    let body = Body {
        format_version: s.format_version,
        model_identity: &s.model_identity,
        feature_schema_hash: &s.feature_schema_hash,
        reward_spec: &s.reward_spec,
        encoder_id: &s.encoder_id,
        encoder_version: &s.encoder_version,
        projection_hash: &s.projection_hash,
        configuration_sha256: &s.configuration_sha256,
        asset_identity: &s.asset_identity,
        partitions: &s.partitions,
    };
    let bytes = serde_json::to_vec(&body).map_err(|e| internal(&e.to_string()))?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| internal(&e.to_string()))?;
    let canonical = serde_json::to_vec(&value).map_err(|e| internal(&e.to_string()))?;
    Ok(hex::encode(Sha256::digest(canonical)))
}

fn sort_partitions(s: &mut AdaptiveRuntimeSnapshotV1) {
    s.partitions.sort_by(|a, b| {
        a.0.client_identity_name
            .cmp(&b.0.client_identity_name)
            .then_with(|| a.0.partition_key.cmp(&b.0.partition_key))
    });
}

fn new_drift() -> Result<PageHinkley, AdaptiveError> {
    let mut config = PageHinkleyConfig::default();
    config.threshold = 8.0;
    config.warning_threshold = 4.0;
    config.alpha = 1.0;
    config.delta = 0.01;
    config.min_samples = 16;
    PageHinkley::new(config).map_err(|e| internal(&e.to_string()))
}

fn u64_is_zero(value: &u64) -> bool {
    *value == 0
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn legacy_execution_mode() -> String {
    "legacyUnverified".into()
}

fn legacy_provenance_status() -> String {
    "legacyUnverified".into()
}

fn is_legacy_status(value: &str) -> bool {
    value == "legacyUnverified"
}

fn p_active_identity(p: &PartitionStateV1) -> Option<&String> {
    p.active_asset
        .as_ref()
        .and_then(|a| a.asset_identity.as_ref())
}

fn refresh_active_provenance(p: &mut PartitionStateV1) -> Result<(), AdaptiveError> {
    if let Some(active) = &mut p.active_asset {
        active.learner_canonical_sha256 = learner_state_digest(&p.learner)?;
        active.optimizer_contract = optimizer_contract(&p.learner)?;
        active.loss_contract = loss_contract(&p.learner)?;
        active.epoch = p.epoch;
        active.state_revision = p.revision;
    }
    Ok(())
}

fn optimizer_contract(learner: &SharedLearnerV1) -> Result<String, AdaptiveError> {
    let value = serde_json::to_value(learner.model()).map_err(|e| internal(&e.to_string()))?;
    let optimizer = value
        .get("optimizer")
        .ok_or_else(|| internal("learner state lacks optimizer"))?;
    let contract = match optimizer {
        serde_json::Value::Object(map) => {
            let mut selected = serde_json::Map::new();
            if let Some((variant, state)) = map.iter().next() {
                let config = state
                    .get("config")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null);
                selected.insert("variant".into(), serde_json::Value::String(variant.clone()));
                selected.insert("config".into(), config);
                selected.insert(
                    "featureCount".into(),
                    serde_json::Value::Number(learner.feature_count().into()),
                );
            }
            serde_json::Value::Object(selected)
        }
        other => other.clone(),
    };
    hash_json(&contract)
}

fn loss_contract(learner: &SharedLearnerV1) -> Result<String, AdaptiveError> {
    let value = serde_json::to_value(learner.model()).map_err(|e| internal(&e.to_string()))?;
    let loss = value
        .get("loss")
        .ok_or_else(|| internal("learner state lacks loss"))?;
    hash_json(loss)
}

fn validate_provenance_shape(active: &AssetProvenanceV1) -> Result<(), AdaptiveError> {
    if !matches!(active.execution_mode.as_str(), "native" | "wasm")
        || !matches!(
            active.provenance_status.as_str(),
            "initialVerified"
                | "candidateVerified"
                | "checkpointVerified"
                | "legacyUnverified"
                | "unverifiedTest"
        )
        || !is_sha256_hex(&active.learner_canonical_sha256)
        || !is_sha256_hex(&active.optimizer_contract)
        || !is_sha256_hex(&active.loss_contract)
        || active
            .asset_identity
            .as_deref()
            .is_some_and(|v| !is_sha256_hex(v))
        || active
            .distribution_sha256
            .as_deref()
            .is_some_and(|v| !is_sha256_hex(v))
        || active
            .manifest_canonical_sha256
            .as_deref()
            .is_some_and(|v| !is_sha256_hex(v))
        || active
            .model_state_sha256
            .as_deref()
            .is_some_and(|v| !is_sha256_hex(v))
        || (active.provenance_status == "legacyUnverified"
            && (active.asset_identity.is_some()
                || active.distribution_sha256.is_some()
                || active.manifest_canonical_sha256.is_some()
                || active.model_state_sha256.is_some()))
    {
        return Err(AdaptiveError::new(
            "invalid_active_asset",
            "invalid active provenance mode/status/digest",
            false,
        ));
    }
    Ok(())
}

fn validate_policy_checkpoint(policy: &PolicyCheckpointV1) -> Result<(), AdaptiveError> {
    if policy.risk_stats.len() > MAX_POLICY_ENTRIES
        || policy.action_values.len() > MAX_POLICY_ENTRIES
        || policy.action_support.len() > MAX_POLICY_ENTRIES
        || policy.recovery_last_seen.len() > MAX_POLICY_ENTRIES
        || policy.probes_in_window > MAX_PROBES_PER_WINDOW.saturating_mul(4)
    {
        return Err(AdaptiveError::new(
            "invalid_previous_good",
            "previous-good policy bounds exceeded",
            false,
        ));
    }
    for (key, stat) in &policy.risk_stats {
        if stat.action_id.is_empty()
            || stat.action_id.len() > MAX_ACTION_ID
            || stat.context > 3
            || key != &risk_key(&stat.action_id, stat.context)
            || stat.observations == 0
            || stat.support != stat.observations
            || !stat.effective_observations.is_finite()
            || stat.effective_observations < 1.0
            || !stat.latency_error_ewma.is_finite()
            || !(0.0..=1.5).contains(&stat.latency_error_ewma)
            || !stat.cost_error_ewma.is_finite()
            || !(0.0..=1.0).contains(&stat.cost_error_ewma)
            || !stat.timeout_rate_ewma.is_finite()
            || !(0.0..=1.0).contains(&stat.timeout_rate_ewma)
        {
            return Err(AdaptiveError::new(
                "invalid_previous_good",
                "invalid previous-good risk state",
                false,
            ));
        }
    }
    for (key, stat) in &policy.action_values {
        let Some((action, context_text)) = key.rsplit_once("\\u") else {
            return Err(AdaptiveError::new(
                "invalid_previous_good",
                "invalid action-value key",
                false,
            ));
        };
        let context = context_text.parse::<u8>().unwrap_or(u8::MAX);
        if action.is_empty()
            || action.len() > MAX_ACTION_ID
            || context > 3
            || key != &risk_key(action, context)
            || stat.observations == 0
            || !stat.mean_reward.is_finite()
        {
            return Err(AdaptiveError::new(
                "invalid_previous_good",
                "invalid action-value state",
                false,
            ));
        }
    }
    for (action, support) in &policy.action_support {
        if action.is_empty()
            || action.len() > MAX_ACTION_ID
            || *support == 0
            || *support > policy.risk_observation_updates
        {
            return Err(AdaptiveError::new(
                "invalid_previous_good",
                "invalid previous-good action support",
                false,
            ));
        }
    }
    Ok(())
}

fn internal(message: &str) -> AdaptiveError {
    AdaptiveError::new("internal", message.to_owned(), true)
}

/// Construct the canonical 24-feature v4 schema and its actual Core hash.
pub fn routing_feature_schema_v4() -> Result<rill_ml::descriptor::FeatureSchema, AdaptiveError> {
    use rill_ml::descriptor::{FeatureConstraint, FeatureDescriptor, FeatureSchema};
    const NAMES: [&str; 24] = [
        "complexity",
        "quality_target",
        "cost_budget",
        "latency_budget",
        "tool_need",
        "cost_weight",
        "latency_weight",
        "ability",
        "specialty",
        "cost",
        "latency",
        "reliability",
        "complexity_x_ability",
        "tool_need_x_specialty",
        "cost_weight_x_cost",
        "latency_weight_x_latency",
        "quality_target_x_ability",
        "ability_x_reliability",
        "tool_need_x_ability",
        "tool_need_x_specialty_x_reliability",
        "complexity_x_reliability",
        "quality_target_x_specialty",
        "complexity_x_specialty",
        "ability_squared",
    ];
    let features = NAMES
        .into_iter()
        .map(|name| FeatureDescriptor {
            name: name.into(),
            unit: Some("normalized".into()),
            transform: Some("routing-features-v4-24".into()),
            constraint: Some(FeatureConstraint {
                min: Some(0.0),
                max: Some(1.0),
            }),
            metadata: BTreeMap::new(),
        })
        .collect();
    FeatureSchema::new(4, features)
        .map_err(|e| AdaptiveError::new("feature_schema", e.to_string(), false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rill_ml::adaptive::SharedLearnerConfigV1;

    fn learner() -> SharedLearnerV1 {
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap()
    }

    fn engine() -> AdaptiveRuntimeEngineV1 {
        let hash = routing_feature_schema_v4()
            .unwrap()
            .hash()
            .unwrap()
            .to_hex();
        AdaptiveRuntimeEngineV1::new(
            AdaptiveRuntimeConfigV1::new("test-model".into(), hash, "routing-utility-v4".into()),
            learner(),
        )
        .unwrap()
    }

    fn scope() -> AdaptiveScopeV1 {
        AdaptiveScopeV1::new("host", "test").unwrap()
    }

    fn view(id: &str) -> AdaptiveViewV1 {
        let mut features = vec![0.0; 24];
        features[0] = 0.4;
        features[1] = 0.8;
        features[2] = 1.0;
        features[3] = 1.0;
        features[4] = 0.3;
        features[5] = 0.2;
        features[6] = 0.2;
        features[7] = 0.8;
        features[8] = 0.5;
        features[9] = 0.2;
        features[10] = 0.2;
        features[11] = 0.9;
        let expected = [
            0.32, 0.15, 0.04, 0.04, 0.64, 0.72, 0.24, 0.135, 0.36, 0.4, 0.2, 0.64,
        ];
        features[12..].copy_from_slice(&expected);
        AdaptiveViewV1 {
            scenario_id: id.into(),
            candidates: vec![AdaptiveCandidateV1 {
                id: "a".into(),
                allowed: true,
                features,
            }],
        }
    }

    fn no_persist(_: &AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
        Ok(())
    }

    fn decide_rid(scope: &AdaptiveScopeV1, sequence: u64) -> String {
        adaptive_decide_request_id(scope, 1, sequence).unwrap()
    }

    #[test]
    fn feedback_is_atomic_and_duplicate_does_not_learn_twice() {
        let engine = engine();
        let scope = scope();
        engine.initialize_scope(&scope, no_persist).unwrap();
        let decide_request = decide_rid(&scope, 1);
        let decision = match engine
            .handle(
                &scope,
                &decide_request,
                AdaptiveMethodV1::Decide {
                    view: view("s1"),
                    probe_allowed: true,
                },
                0,
                no_persist,
            )
            .unwrap()
        {
            AdaptiveReplyV1::Decision(d) => d,
            _ => unreachable!(),
        };
        // Cold start probe executes despite zero predicted utility.
        let did = decision.decision_id.unwrap();
        let outcome = AdaptiveOutcomeV1 {
            quality: 0.9,
            actual_cost: 0.2,
            actual_latency: 0.2,
            sla_timeout: false,
        };
        let feedback = AdaptiveMethodV1::Feedback {
            decision_id: did.clone(),
            action_id: "a".into(),
            reward: 0.7,
            outcome_time_ms: 100,
            outcome: outcome.clone(),
            request_id: "f1".into(),
        };
        let first = engine
            .handle(&scope, "f1", feedback.clone(), 100, no_persist)
            .unwrap();
        assert_eq!(
            match first {
                AdaptiveReplyV1::Feedback(f) => f.state.learning_updates,
                _ => 0,
            },
            1
        );
        let duplicate = engine
            .handle(&scope, "f1", feedback, 200, no_persist)
            .unwrap();
        assert_eq!(
            match duplicate {
                AdaptiveReplyV1::Feedback(f) => f.state.learning_updates,
                _ => 0,
            },
            1
        );
        assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 1);
    }

    #[test]
    fn wrong_action_preserves_pending_and_disk_failure_does_not_mutate() {
        let engine = engine();
        let scope = scope();
        engine.initialize_scope(&scope, no_persist).unwrap();
        let decide_request = decide_rid(&scope, 1);
        let d = match engine
            .handle(
                &scope,
                &decide_request,
                AdaptiveMethodV1::Decide {
                    view: view("s1"),
                    probe_allowed: true,
                },
                0,
                no_persist,
            )
            .unwrap()
        {
            AdaptiveReplyV1::Decision(d) => d,
            _ => unreachable!(),
        };
        let did = d.decision_id.unwrap();
        let outcome = AdaptiveOutcomeV1 {
            quality: 0.9,
            actual_cost: 0.2,
            actual_latency: 0.2,
            sla_timeout: false,
        };
        let bad = AdaptiveMethodV1::Feedback {
            decision_id: did.clone(),
            action_id: "b".into(),
            reward: 0.7,
            outcome_time_ms: 100,
            outcome: outcome.clone(),
            request_id: "fbad".into(),
        };
        assert!(engine.handle(&scope, "fbad", bad, 100, no_persist).is_err());
        let before = engine.inspect(&scope).unwrap();
        let before_snapshot = engine.export_snapshot().unwrap();
        let good = AdaptiveMethodV1::Feedback {
            decision_id: did,
            action_id: "a".into(),
            reward: 0.7,
            outcome_time_ms: 100,
            outcome,
            request_id: "f1".into(),
        };
        assert!(
            engine
                .handle(&scope, "f1", good.clone(), 100, |_| Err(
                    "injected ENOSPC".into()
                ),)
                .is_err()
        );
        // A failed persist is an ambiguous commit outcome. The engine must
        // stop serving its stale in-memory state until an explicit restore;
        // it must not acknowledge inspect/feedback as if nothing happened.
        assert_eq!(
            engine.inspect(&scope).unwrap_err().code,
            "commit_unknown_restart_required"
        );
        let restored = super::AdaptiveRuntimeEngineV1::new(
            super::AdaptiveRuntimeConfigV1::new(
                "test-model".into(),
                routing_feature_schema_v4()
                    .unwrap()
                    .hash()
                    .unwrap()
                    .to_hex(),
                "routing-utility-v4".into(),
            ),
            learner(),
        )
        .unwrap();
        restored.restore_snapshot(before_snapshot).unwrap();
        assert_eq!(restored.inspect(&scope).unwrap(), before);
        restored
            .handle(&scope, "f1", good, 100, no_persist)
            .unwrap();
    }
}
