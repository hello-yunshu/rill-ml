//! Preview shared-learner decision ledger and durable runtime.
//!
//! Unlike the legacy generic stateful handler path, this profile understands
//! validated candidate features, selected-action identity, atomic scalar plus
//! observation feedback, epochs and monotonic decision sequences. It is
//! intentionally business-neutral: callers supply numeric features and a
//! scalar reward. The bundled v4 routing schema is only one optional profile.

use std::collections::BTreeMap;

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
const MAX_ACTIONS: usize = 128;
const MAX_ACTION_ID: usize = 128;
const MAX_SCENARIO_ID: usize = 128;
const MAX_REQUEST_ID: usize = 128;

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
pub struct EvidenceStateV1 {
    pub model_identity: String,
    pub decision_epoch: u64,
    pub state_revision: u64,
    pub learning_updates: u64,
    pub durable_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DecisionReceiptV1 {
    pub action_id: Option<String>,
    pub decision_id: Option<String>,
    pub state: EvidenceStateV1,
    pub decision_mode: String,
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
    /// pending, committed, rejected, expired, unknown or deferred.
    pub status: String,
    pub decision_id: Option<String>,
    pub action_id: Option<String>,
    pub state: EvidenceStateV1,
}

#[derive(Debug, Clone)]
pub enum AdaptiveReplyV1 {
    Evidence(EvidenceStateV1),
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
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RequestIndexEntryV1 {
    kind: String,
    request_hash: String,
    sequence: u64,
    decision_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PartitionStateV1 {
    epoch: u64,
    revision: u64,
    next_sequence: u64,
    decisions_seen: u64,
    probe_window: u64,
    probes_in_window: u32,
    /// Last `decisions_seen` step covered by recovery mode. Decision steps
    /// advance even when all candidates are deferred; sequence numbers do
    /// not, so using next_sequence here could stall recovery for an unbounded
    /// number of safe-but-negative deferrals.
    recovery_until_decision: u64,
    drift: PageHinkley,
    learner: SharedLearnerV1,
    records: BTreeMap<u64, DecisionRecordV1>,
    requests: BTreeMap<String, RequestIndexEntryV1>,
    retained_floor: u64,
    /// Explicitly health-approved rollback point. Ordinary learning never
    /// replaces it; the latest learner above remains separate from this state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_good: Option<GoodCheckpointV1>,
    durable_sha256: String,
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
    pub feature_count: usize,
    /// When true, learner predicts reward minus `routing_heuristic_v4` and
    /// selection adds that fixed baseline. Bound to the signed configuration.
    pub residual_heuristic: bool,
    /// Evaluation/deployment freeze switch. When false, feedback is durably
    /// recorded and deduplicated but the learner and drift state do not move.
    pub learning_enabled: bool,
    pub ttl_ms: u64,
    pub max_pending: usize,
    pub max_records: usize,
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
            feature_count: 24,
            residual_heuristic: false,
            learning_enabled: true,
            ttl_ms: DEFAULT_DECISION_TTL_MS,
            max_pending: DEFAULT_MAX_PENDING,
            max_records: DEFAULT_MAX_RECORDS,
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
            || self.feature_count == 0
            || self.feature_count > 128
            || (self.residual_heuristic && self.feature_count != 24)
            || self.ttl_ms == 0
            || self.max_pending == 0
            || self.max_records < self.max_pending
            || self.max_snapshot_bytes < 64 * 1024
        {
            return Err(AdaptiveError::new(
                "invalid_config",
                "invalid adaptive resource/identity config",
                false,
            ));
        }
        Ok(())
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
            decisions_seen: 0,
            probe_window: 0,
            probes_in_window: 0,
            recovery_until_decision: 0,
            drift: self.initial_drift.clone(),
            learner: self.initial_learner.clone(),
            records: BTreeMap::new(),
            requests: BTreeMap::new(),
            retained_floor: 1,
            previous_good: None,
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

    pub fn initialize_scope<F>(
        &self,
        scope: &AdaptiveScopeV1,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        scope.validate()?;
        self.ensure_commit_known()?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?
            .clone();
        if state
            .partitions
            .iter()
            .any(|(existing, _)| existing == scope)
        {
            return self.inspect(scope);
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
        self.commit(state, persist)?;
        Ok(evidence)
    }

    fn ensure_commit_known(&self) -> Result<(), AdaptiveError> {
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
        self.ensure_commit_known()?;
        let state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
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
        Ok(state
            .partitions
            .iter()
            .find(|(s, _)| s == scope)
            .and_then(|(_, p)| p.records.values().map(|r| r.created_at_ms).max()))
    }

    pub fn export_snapshot(&self) -> Result<AdaptiveRuntimeSnapshotV1, AdaptiveError> {
        self.state
            .lock()
            .map(|s| s.clone())
            .map_err(|_| internal("state lock poisoned"))
    }

    pub fn restore_snapshot(
        &self,
        snapshot: AdaptiveRuntimeSnapshotV1,
    ) -> Result<(), AdaptiveError> {
        self.validate_snapshot(&snapshot)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?;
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
        self.ensure_commit_known()?;
        let read_only = matches!(
            method,
            AdaptiveMethodV1::Inspect
                | AdaptiveMethodV1::Handshake
                | AdaptiveMethodV1::Health
                | AdaptiveMethodV1::Predict { .. }
                | AdaptiveMethodV1::Query { .. }
                | AdaptiveMethodV1::Diagnostics
        );
        if read_only {
            let state = self
                .state
                .lock()
                .map_err(|_| internal("state lock poisoned"))?;
            let (_, partition) = state
                .partitions
                .iter()
                .find(|(s, _)| s == scope)
                .ok_or_else(|| {
                    AdaptiveError::new(
                        "unknown_scope",
                        "scope has no initialized durable state",
                        false,
                    )
                })?;
            return self.read_only(scope, partition, method);
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))?
            .clone();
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
        let partition = &mut state.partitions[index].1;
        let mut replayed = false;
        let mut reply = self.mutate(scope, partition, request_id, method, now_ms, &mut replayed)?;
        if replayed {
            // Exact idempotent replay: return the retained receipt without a
            // new revision, write or learning update.
            return Ok(reply);
        }
        partition.revision = partition.revision.checked_add(1).ok_or_else(|| {
            AdaptiveError::new("revision_overflow", "state revision overflow", false)
        })?;
        partition.durable_sha256 = partition_digest(partition)?;
        let evidence = self.evidence(partition);
        set_reply_evidence(&mut reply, evidence);
        sort_partitions(&mut state);
        state.checksum_sha256 = snapshot_checksum(&state)?;
        let encoded = serde_json::to_vec(&state).map_err(|e| internal(&e.to_string()))?;
        if encoded.len() > self.config.max_snapshot_bytes {
            return Err(AdaptiveError::new(
                "capacity_exceeded",
                "prospective snapshot exceeds byte reservation",
                true,
            ));
        }
        // Persist BEFORE publishing the new in-memory state or acknowledging.
        self.persist_proposed(persist, &state)?;
        *self
            .state
            .lock()
            .map_err(|_| internal("state lock poisoned"))? = state;
        Ok(reply)
    }

    fn read_only(
        &self,
        scope: &AdaptiveScopeV1,
        partition: &PartitionStateV1,
        method: AdaptiveMethodV1,
    ) -> Result<AdaptiveReplyV1, AdaptiveError> {
        match method {
            AdaptiveMethodV1::Inspect => Ok(AdaptiveReplyV1::Evidence(self.evidence(partition))),
            AdaptiveMethodV1::Handshake => Ok(AdaptiveReplyV1::Diagnostics(serde_json::json!({
                "protocol": "rill-adaptive-v1", "capability": ADAPTIVE_CAPABILITY,
                "modelIdentity": self.config.model_identity,
                "featureSchemaHash": self.config.feature_schema_hash,
                "rewardSpec": self.config.reward_spec,
                "encoderId": self.config.encoder_id,
                "encoderVersion": self.config.encoder_version,
                "projectionHash": self.config.projection_hash,
                "configurationSha256": self.config.configuration_sha256,
                "featureCount": self.config.feature_count,
                "handlerApiVersion": 2, "stateSchemaVersion": ADAPTIVE_STATE_FORMAT_V1,
                "residualHeuristic": self.config.residual_heuristic,
                "learningEnabled": self.config.learning_enabled,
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
                let action = choose_action(
                    self,
                    partition,
                    &view,
                    false,
                    false,
                    self.config.residual_heuristic,
                )?
                .0;
                Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                    decision_mode: if action.is_some() {
                        "exploit".into()
                    } else {
                        "defer".into()
                    },
                    action_id: action.map(|a| a.id),
                    decision_id: None,
                    state: self.evidence(partition),
                }))
            }
            AdaptiveMethodV1::Query {
                decision_id,
                request_id,
            } => {
                let indexed = request_id
                    .as_deref()
                    .and_then(|id| partition.requests.get(id));
                if let (Some(requested), Some(entry)) = (decision_id.as_deref(), indexed) {
                    if entry.decision_id.as_deref() != Some(requested) {
                        return Err(AdaptiveError::new(
                            "decision_request_mismatch",
                            "decision ID does not belong to the supplied request correlation ID",
                            false,
                        ));
                    }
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
                    record.status.clone()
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
                "driftLevel": format!("{:?}", partition.drift.level()),
                "recoveryUntilDecision": partition.recovery_until_decision,
                "durableSha256": partition.durable_sha256,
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
        replayed: &mut bool,
    ) -> Result<AdaptiveReplyV1, AdaptiveError> {
        match method {
            AdaptiveMethodV1::Decide {
                view,
                probe_allowed,
            } => {
                validate_view(&view)?;
                if let Some(existing) = p.requests.get(request_id) {
                    if existing.kind != "decide" || existing.request_hash != hash_json(&view)? {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "request id reused with different payload",
                            false,
                        ));
                    }
                    let sequence = existing.sequence;
                    if let Some(record) = p.records.get(&sequence) {
                        if record.status != "pending" && record.status != "committed" {
                            return Err(AdaptiveError::new(
                                match record.status.as_str() {
                                    "expired" => "expired_decision",
                                    "cancelled" => "decision_cancelled",
                                    _ => "decision_not_redeemable",
                                },
                                "original decision is no longer a valid execution authorization",
                                false,
                            ));
                        }
                        *replayed = true;
                        return Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                            action_id: record.selected.as_ref().map(|a| a.id.clone()),
                            decision_id: record
                                .selected
                                .as_ref()
                                .map(|_| record.decision_id.clone()),
                            state: self.evidence(p),
                            decision_mode: record_decision_mode(record),
                        }));
                    }
                    if existing.decision_id.is_none() {
                        // A committed defer intentionally has no record or
                        // pending reservation. Its stable request index is the
                        // receipt; replay must remain idempotent.
                        *replayed = true;
                        return Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                            action_id: None,
                            decision_id: None,
                            state: self.evidence(p),
                            decision_mode: "defer".into(),
                        }));
                    }
                    return Err(AdaptiveError::new(
                        "unknown_commit",
                        "original decision is outside reconciliation window",
                        true,
                    ));
                }
                self.expire_pending(p, now_ms)?;
                self.prune_for_capacity(p);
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
                let probe_permit =
                    probe_allowed && (p.decisions_seen - 1) % 16 == 0 && p.probes_in_window < 16;
                let recovering = p.decisions_seen <= p.recovery_until_decision;
                let (selected, mode) = choose_action(
                    self,
                    p,
                    &view,
                    probe_permit,
                    recovering,
                    self.config.residual_heuristic,
                )?;
                if mode == "probe" {
                    p.probes_in_window += 1;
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
                let record = DecisionRecordV1 {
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
                };
                if selected.is_some() {
                    p.records.insert(sequence, record);
                }
                p.requests.insert(
                    request_id.to_owned(),
                    RequestIndexEntryV1 {
                        kind: "decide".into(),
                        request_hash: hash_json(&view)?,
                        sequence,
                        decision_id: if selected.is_some() {
                            Some(decision_id.clone())
                        } else {
                            None
                        },
                    },
                );
                Ok(AdaptiveReplyV1::Decision(DecisionReceiptV1 {
                    action_id: selected.map(|a| a.id),
                    decision_id: if decision_id.is_empty() {
                        None
                    } else {
                        Some(decision_id)
                    },
                    state: self.evidence(p),
                    decision_mode: mode,
                }))
            }
            AdaptiveMethodV1::Feedback {
                decision_id,
                action_id,
                reward,
                outcome_time_ms,
                outcome,
                request_id,
            } => {
                validate_feedback(
                    &action_id,
                    reward,
                    outcome_time_ms,
                    &outcome,
                    now_ms,
                    self.config.max_future_skew_ms,
                )?;
                if let Some(existing) = p.requests.get(&request_id) {
                    let request_hash =
                        hash_json(&(&decision_id, &action_id, reward, outcome_time_ms, &outcome))?;
                    if existing.kind != "feedback" || existing.request_hash != request_hash {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "feedback request id reused with different payload",
                            false,
                        ));
                    }
                    if let Some(record) = p.records.get(&existing.sequence) {
                        if record.status == "committed" {
                            *replayed = true;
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
                    }
                    return Err(AdaptiveError::new(
                        "unknown_commit",
                        "feedback correlation is outside reconciliation window",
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
                    if record.selected.as_ref().map(|a| &a.id) == Some(&action_id)
                        && record.reward == Some(reward)
                        && record.outcome_time_ms == Some(outcome_time_ms)
                        && record.outcome.as_ref() == Some(&outcome)
                    {
                        *replayed = true;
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
                if record.expires_at_ms < now_ms || outcome_time_ms < record.created_at_ms {
                    record.status = if outcome_time_ms < record.created_at_ms {
                        "rejected_invalid_time".into()
                    } else {
                        "expired".into()
                    };
                    return Err(AdaptiveError::new(
                        if outcome_time_ms < record.created_at_ms {
                            "invalid_time"
                        } else {
                            "expired_decision"
                        },
                        "feedback is outside decision time window",
                        false,
                    ));
                }
                let selected = record
                    .selected
                    .as_ref()
                    .ok_or_else(|| internal("pending record has no action"))?
                    .clone();
                if selected.id != action_id {
                    return Err(AdaptiveError::new(
                        "wrong_action",
                        "feedback action does not match selected action; pending record retained",
                        false,
                    ));
                }
                let residual = (reward - selected.predicted_reward).abs();
                let recovery_signal = reward > 0.10 && prior_negative_streak >= 4;
                if recovery_signal {
                    // A clear positive observation after a sustained negative
                    // regime is evidence that opportunities have returned. The
                    // window is deliberately bounded; it does not reset the
                    // learner or cancel the independent drift detector.
                    p.recovery_until_decision = p.decisions_seen.saturating_add(32);
                }
                let weight = if now_ms.saturating_sub(outcome_time_ms) > 1_600
                    || p.recovery_until_decision >= p.decisions_seen
                {
                    1.5
                } else {
                    1.0
                };
                let target = reward
                    - if self.config.residual_heuristic {
                        routing_heuristic_v4(&selected.features)
                    } else {
                        0.0
                    };
                let learned = self.config.learning_enabled;
                if learned {
                    let prospective = self.learn(&p.learner, &selected.features, target, weight)?;
                    p.learner = prospective;
                    let _ = p.drift.update(residual);
                    if p.drift.level() != DriftLevel::None {
                        p.recovery_until_decision = p.decisions_seen.saturating_add(64);
                        p.drift.reset();
                    }
                }
                record.status = "committed".into();
                record.reward = Some(reward);
                record.outcome_time_ms = Some(outcome_time_ms);
                record.outcome = Some(outcome.clone());
                record.feedback_request_id = Some(request_id.clone());
                record.learning_update = learned;
                p.requests.insert(
                    request_id,
                    RequestIndexEntryV1 {
                        kind: "feedback".into(),
                        request_hash: hash_json(&(
                            &decision_id,
                            &action_id,
                            reward,
                            outcome_time_ms,
                            &outcome,
                        ))?,
                        sequence,
                        decision_id: Some(decision_id.clone()),
                    },
                );
                self.prune_records(p);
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
                let request_hash = hash_json(&(&decision_id, &action_id))?;
                if let Some(existing) = p.requests.get(request_id) {
                    if existing.kind != "cancel" || existing.request_hash != request_hash {
                        return Err(AdaptiveError::new(
                            "conflicting_request",
                            "request id reused with a different cancellation payload",
                            false,
                        ));
                    }
                    if let Some(record) = p.records.get(&existing.sequence) {
                        if record.status == "cancelled" {
                            *replayed = true;
                            return Ok(AdaptiveReplyV1::Cancel(CancelReceiptV1 {
                                status: "already_cancelled".into(),
                                decision_id,
                                action_id,
                                state: self.evidence(p),
                            }));
                        }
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
                    p.requests.insert(
                        request_id.to_owned(),
                        RequestIndexEntryV1 {
                            kind: "cancel".into(),
                            request_hash,
                            sequence,
                            decision_id: Some(decision_id.clone()),
                        },
                    );
                    *replayed = true;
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
                if record.expires_at_ms < now_ms {
                    record.status = "expired".into();
                    return Err(AdaptiveError::new(
                        "expired_decision",
                        "decision is outside its cancellation window",
                        false,
                    ));
                }
                record.status = "cancelled".into();
                p.requests.insert(
                    request_id.to_owned(),
                    RequestIndexEntryV1 {
                        kind: "cancel".into(),
                        request_hash,
                        sequence,
                        decision_id: Some(decision_id.clone()),
                    },
                );
                self.prune_records(p);
                Ok(AdaptiveReplyV1::Cancel(CancelReceiptV1 {
                    status: "cancelled".into(),
                    decision_id,
                    action_id,
                    state: self.evidence(p),
                }))
            }
            AdaptiveMethodV1::Query { .. }
            | AdaptiveMethodV1::Inspect
            | AdaptiveMethodV1::Handshake
            | AdaptiveMethodV1::Health
            | AdaptiveMethodV1::Predict { .. }
            | AdaptiveMethodV1::Diagnostics => Err(internal("read-only method reached mutate")),
        }
    }

    fn evidence(&self, p: &PartitionStateV1) -> EvidenceStateV1 {
        EvidenceStateV1 {
            model_identity: self.config.model_identity.clone(),
            decision_epoch: p.epoch,
            state_revision: p.revision,
            learning_updates: p.learner.learning_updates(),
            durable_sha256: p.durable_sha256.clone(),
        }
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

    fn expire_pending(&self, p: &mut PartitionStateV1, now: u64) -> Result<(), AdaptiveError> {
        for record in p.records.values_mut() {
            if record.status == "pending" && record.expires_at_ms < now {
                record.status = "expired".into();
            }
        }
        Ok(())
    }

    fn prune_records(&self, p: &mut PartitionStateV1) {
        while p.records.len() > self.config.max_records {
            let Some((&sequence, _)) = p.records.iter().next() else {
                break;
            };
            p.records.remove(&sequence);
            p.retained_floor = sequence.saturating_add(1);
        }
        let floor = p.retained_floor;
        p.requests.retain(|_, entry| entry.sequence >= floor);
    }

    /// Reclaim only terminal records before admitting a new decision. Pending
    /// reservations are never evicted, so a valid delayed outcome remains
    /// redeemable within the declared TTL and byte budget.
    fn prune_for_capacity(&self, p: &mut PartitionStateV1) {
        while p.records.len() >= self.config.max_records {
            // Prefer the oldest terminal record, but never move the stale
            // floor past an older record that is still retained (especially
            // a pending decision that may legally arrive late).
            let candidate = p
                .records
                .iter()
                .filter(|(_, record)| record.status != "pending")
                .map(|(&sequence, _)| sequence)
                .next();
            let Some(sequence) = candidate else { break };
            p.records.remove(&sequence);
            let minimum_retained = p
                .records
                .keys()
                .next()
                .copied()
                .unwrap_or_else(|| p.next_sequence);
            p.retained_floor = p.retained_floor.max(minimum_retained);
        }
        let floor = p.retained_floor;
        p.requests.retain(|_, entry| entry.sequence >= floor);
    }

    fn validate_snapshot(&self, snapshot: &AdaptiveRuntimeSnapshotV1) -> Result<(), AdaptiveError> {
        if snapshot.format_version != ADAPTIVE_STATE_FORMAT_V1
            || snapshot.model_identity != self.config.model_identity
            || snapshot.feature_schema_hash != self.config.feature_schema_hash
            || snapshot.reward_spec != self.config.reward_spec
            || snapshot.encoder_id != self.config.encoder_id
            || snapshot.encoder_version != self.config.encoder_version
            || snapshot.projection_hash != self.config.projection_hash
            || snapshot.configuration_sha256 != self.config.configuration_sha256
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
            if p.next_sequence < 1 || p.epoch == 0 || p.retained_floor == 0 {
                return Err(AdaptiveError::new(
                    "invalid_state",
                    "invalid epoch/revision/sequence",
                    false,
                ));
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
            for (sequence, record) in &p.records {
                if record.sequence != *sequence
                    || record.decision_id != decision_id(scope, p.epoch, *sequence)
                {
                    return Err(AdaptiveError::new(
                        "invalid_state",
                        "record sequence/id mismatch",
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
        self.ensure_commit_known()?;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?.clone();
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let p = &mut state.partitions[index].1;
        let state_sha256 = learner_state_digest(&p.learner)?;
        p.previous_good = Some(GoodCheckpointV1 {
            learner: p.learner.clone(),
            epoch: p.epoch,
            state_revision: p.revision,
            learning_updates: p.learner.learning_updates(),
            marked_at_ms: now_ms,
            model_state_sha256: state_sha256,
        });
        self.commit_admin_partition(state, index, persist)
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
        if candidate.feature_count() != self.config.feature_count {
            return Err(AdaptiveError::new(
                "feature_mismatch",
                "candidate learner feature count differs from active model",
                false,
            ));
        }
        self.ensure_commit_known()?;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?.clone();
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let p = &mut state.partitions[index].1;
        p.learner = candidate;
        p.drift = self.initial_drift.clone();
        p.recovery_until_decision = 0;
        self.fence_epoch(p)?;
        self.commit_admin_partition(state, index, persist)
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
        self.ensure_commit_known()?;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?.clone();
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let p = &mut state.partitions[index].1;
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
        p.learner = good.learner;
        p.drift = self.initial_drift.clone();
        p.recovery_until_decision = 0;
        self.fence_epoch(p)?;
        self.commit_admin_partition(state, index, persist)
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
        self.ensure_commit_known()?;
        let mut state = self.state.lock().map_err(|_| internal("lock"))?.clone();
        let index = state
            .partitions
            .iter()
            .position(|(s, _)| s == scope)
            .ok_or_else(|| AdaptiveError::new("unknown_scope", "unknown scope", false))?;
        let p = &mut state.partitions[index].1;
        self.fence_epoch(p)?;
        self.commit_admin_partition(state, index, persist)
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
        p.retained_floor = 1;
        p.records.clear();
        p.requests.clear();
        p.recovery_until_decision = 0;
        p.probe_window = p.decisions_seen / 256;
        p.probes_in_window = 0;
        Ok(())
    }

    fn commit_admin_partition<F>(
        &self,
        mut state: AdaptiveRuntimeSnapshotV1,
        index: usize,
        persist: F,
    ) -> Result<EvidenceStateV1, AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        let p = &mut state.partitions[index].1;
        p.revision = p.revision.saturating_add(1);
        p.durable_sha256 = partition_digest(p)?;
        let evidence = self.evidence(p);
        state.checksum_sha256 = snapshot_checksum(&state)?;
        let encoded_len = serde_json::to_vec(&state)
            .map_err(|e| internal(&e.to_string()))?
            .len();
        if encoded_len > self.config.max_snapshot_bytes {
            return Err(AdaptiveError::new(
                "capacity_exceeded",
                "administrative state exceeds snapshot byte reservation",
                false,
            ));
        }
        self.persist_proposed(persist, &state)?;
        *self.state.lock().map_err(|_| internal("lock"))? = state;
        Ok(evidence)
    }

    fn commit<F>(
        &self,
        mut state: AdaptiveRuntimeSnapshotV1,
        persist: F,
    ) -> Result<(), AdaptiveError>
    where
        F: FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String>,
    {
        sort_partitions(&mut state);
        state.checksum_sha256 = snapshot_checksum(&state)?;
        self.persist_proposed(persist, &state)?;
        *self.state.lock().map_err(|_| internal("lock"))? = state;
        Ok(())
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
        AdaptiveReplyV1::Diagnostics(_) => {}
    }
}

fn choose_action(
    engine: &AdaptiveRuntimeEngineV1,
    p: &PartitionStateV1,
    view: &AdaptiveViewV1,
    probe_permit: bool,
    recovering: bool,
    residual_heuristic: bool,
) -> Result<(Option<SelectedActionV1>, String), AdaptiveError> {
    let allowed = view
        .candidates
        .iter()
        .filter(|c| c.allowed)
        .collect::<Vec<_>>();
    if allowed.is_empty() {
        return Ok((None, "defer".into()));
    }
    let mut scored = allowed
        .iter()
        .map(|c| {
            let residual = engine.predict(&p.learner, &c.features)?;
            let prediction = residual
                + if residual_heuristic {
                    routing_heuristic_v4(&c.features)
                } else {
                    0.0
                };
            Ok((prediction, c))
        })
        .collect::<Result<Vec<_>, AdaptiveError>>()?;
    if recovering && residual_heuristic {
        // A drift-shocked residual model must not turn every positive-utility
        // opportunity into a defer for dozens of steps. The frozen v4 heuristic
        // is a safe fallback prior, not a reset: learned state and old records
        // remain intact, and only this bounded recovery window uses it.
        for (prediction, candidate) in &mut scored {
            *prediction = routing_heuristic_v4(&candidate.features);
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
    } else {
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
    }
    // IDs only break exact float ties deterministically; they never contribute
    // to the score. Renaming therefore maps the same feature ranking.
    let best = scored[0];
    let least_supported = allowed.iter().min_by(|a, b| {
        let sa = action_support(p, &a.id);
        let sb = action_support(p, &b.id);
        sa.cmp(&sb).then_with(|| b.id.cmp(&a.id))
    });
    if probe_permit && (best.0 <= 0.0 || recovering || action_support(p, &best.1.id) == 0) {
        if let Some(candidate) = least_supported {
            let predicted = engine.predict(&p.learner, &candidate.features)?
                + if residual_heuristic {
                    routing_heuristic_v4(&candidate.features)
                } else {
                    0.0
                };
            return Ok((
                Some(SelectedActionV1 {
                    id: candidate.id.clone(),
                    features: candidate.features.clone(),
                    predicted_reward: predicted,
                }),
                "probe".into(),
            ));
        }
    }
    if best.0 <= 0.0 {
        return Ok((None, "defer".into()));
    }
    Ok((
        Some(SelectedActionV1 {
            id: best.1.id.clone(),
            features: best.1.features.clone(),
            predicted_reward: best.0,
        }),
        "exploit".into(),
    ))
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

fn action_support(p: &PartitionStateV1, id: &str) -> u64 {
    p.records
        .values()
        .filter(|r| r.status == "committed" && r.selected.as_ref().is_some_and(|a| a.id == id))
        .count() as u64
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

fn decision_id(scope: &AdaptiveScopeV1, epoch: u64, sequence: u64) -> String {
    let namespace = scope_decision_namespace(scope).unwrap_or_default();
    format!("d-{epoch}-{sequence}-{namespace}")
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

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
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

    #[test]
    fn feedback_is_atomic_and_duplicate_does_not_learn_twice() {
        let engine = engine();
        let scope = scope();
        engine.initialize_scope(&scope, no_persist).unwrap();
        let decision = match engine
            .handle(
                &scope,
                "r1",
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
            .handle(&scope, "f2", feedback, 200, no_persist)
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
        let d = match engine
            .handle(
                &scope,
                "r1",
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
            .handle(&scope, "f1-retry", good, 100, no_persist)
            .unwrap();
    }
}
