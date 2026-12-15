//! Shared deterministic probe for native and wasm32 execution.
//!
//! This crate only drives the public rill-intelligence APIs. It does not implement
//! a substitute model, alter parameters, or normalize numerical differences.

#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;

use rill_intelligence::neural::{
    AdaGrad, HistoryOutcome, HistorySelection, MultiHeadMlp, MultiHeadPrediction, MultiHeadTargets,
    OptimizerConfig, TemporalConfig, TemporalEncoding, TemporalTinyTransformer, UpdateOutcome,
    canonical_json, history::TimeEncoding, sha256_hex,
};
use serde::{Deserialize, Serialize};

const TOKEN_DIM: usize = 36;
const ENCODER_PARAMETER_COUNT: usize = 2816;

#[derive(Debug, Deserialize)]
struct ProbeInput {
    seed: u64,
    features: [f64; 24],
    optimizer: OptimizerConfig,
    history: HistoryInput,
    tiny_target: f64,
    tiny_weight: f64,
    multi_targets: MultiHeadTargets,
    multi_weight: f64,
    online_prior: f64,
    online_reward: f64,
    online_weight: f64,
    temporal_target: f64,
    temporal_weight: f64,
}

#[derive(Debug, Deserialize)]
struct HistoryInput {
    decision_count: usize,
    time_step_ms: u64,
    feedback_indices: Vec<usize>,
    feedback_arrival_ms: u64,
    now_ms: u64,
    ttl_ms: u64,
    query_candidate: String,
    similar: bool,
}

#[derive(Debug, Serialize)]
struct Evidence {
    status: &'static str,
    schema: &'static str,
    input_sha256: String,
    checks: Vec<&'static str>,
    history: HistoryEvidence,
    tiny_mlp_8: TinyEvidence,
    multi_head_mlp: MultiEvidence,
    online_head: OnlineEvidence,
    temporal_encoder: TemporalEvidence,
}

#[derive(Debug, Serialize)]
struct HistoryEvidence {
    revision: u64,
    recent_len: usize,
    observed_len: usize,
    selected_event_count: usize,
    token_count: usize,
    history_digest_before: String,
    history_digest_after: String,
    tokens_sha256: String,
    tokens: Vec<Vec<f64>>,
}

#[derive(Debug, Serialize)]
struct BeforeState {
    model_digest: Option<String>,
    parameters_digest: String,
    optimizer_digest: String,
    state_digest: String,
}

#[derive(Debug, Serialize)]
struct StateEvidence {
    parameter_count: usize,
    accepted_steps: u64,
    parameters: Vec<f64>,
    parameter_bits_sha256: String,
    optimizer_accumulators: Vec<f64>,
    optimizer_bits_sha256: String,
    optimizer_accepted_steps: u64,
    model_digest: Option<String>,
    parameters_digest: String,
    optimizer_digest: String,
    state_digest: String,
}

#[derive(Debug, Serialize)]
struct TinyEvidence {
    before: BeforeState,
    forward_before: f64,
    update: UpdateOutcome,
    forward_after: f64,
    after: StateEvidence,
}

#[derive(Debug, Serialize)]
struct MultiEvidence {
    before: BeforeState,
    forward_before: MultiHeadPrediction,
    update: UpdateOutcome,
    forward_after: MultiHeadPrediction,
    after: StateEvidence,
}

#[derive(Debug, Serialize)]
struct OnlineEvidence {
    before: BeforeState,
    decision_prior: f64,
    decision_values: [f64; 16],
    prediction_before: f64,
    reward_prediction_before: f64,
    update: UpdateOutcome,
    prediction_after: f64,
    reward_prediction_after: f64,
    encoder_digest_before_online_update: String,
    encoder_digest_after_online_update: String,
    decision_values_unchanged: bool,
    after: StateEvidence,
}

#[derive(Debug, Serialize)]
struct TemporalEvidence {
    before: BeforeState,
    encoder_digest_before: String,
    prediction_before: f64,
    encoding_before: TemporalEncoding,
    encoding_canonical_sha256: String,
    update: UpdateOutcome,
    prediction_after: f64,
    encoding_after: TemporalEncoding,
    encoder_parameters_changed_by_full_update: bool,
    after: StateEvidence,
}

fn ensure(condition: bool, message: &str) -> Result<(), String> {
    if condition {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}

fn nonzero(values: &[f64]) -> bool {
    values.iter().any(|value| value.abs() > 1.0e-12)
}

fn bits_sha256(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn canonical_digest<T: Serialize + ?Sized>(value: &T) -> Result<String, String> {
    Ok(sha256_hex(&canonical_json(value)?))
}

fn before_state(
    model_digest: Option<String>,
    parameters_digest: String,
    optimizer_digest: String,
    state_digest: String,
) -> BeforeState {
    BeforeState {
        model_digest,
        parameters_digest,
        optimizer_digest,
        state_digest,
    }
}

fn state_evidence(
    parameters: Vec<f64>,
    optimizer: &AdaGrad,
    model_digest: Option<String>,
    parameters_digest: String,
    optimizer_digest: String,
    state_digest: String,
) -> StateEvidence {
    StateEvidence {
        parameter_count: parameters.len(),
        accepted_steps: optimizer.accepted_steps,
        parameter_bits_sha256: bits_sha256(&parameters),
        optimizer_bits_sha256: bits_sha256(&optimizer.accumulators),
        optimizer_accepted_steps: optimizer.accepted_steps,
        parameters,
        optimizer_accumulators: optimizer.accumulators.clone(),
        model_digest,
        parameters_digest,
        optimizer_digest,
        state_digest,
    }
}

fn generated_event_features(query: &[f64; 24], index: usize) -> [f64; 24] {
    let mut features = *query;
    let shift = index as f64 * 0.013;
    features[0] += shift;
    features[1] -= shift * 0.7;
    features[2] = features[0] * features[1];
    for channel in 3..24 {
        features[channel] += ((index * 11 + channel * 7) % 17) as f64 * 0.003;
    }
    features
}

fn build_history(
    input: &HistoryInput,
    query: &[f64; 24],
) -> Result<
    (
        HistorySelection,
        Vec<rill_intelligence::neural::Token>,
        usize,
    ),
    String,
> {
    ensure(
        input.decision_count >= 10,
        "history needs at least ten decisions",
    )?;
    ensure(input.time_step_ms > 0, "time_step_ms must be positive")?;
    ensure(input.ttl_ms > 0, "ttl_ms must be positive")?;

    let mut history = HistorySelection::new().with_time_encoding(TimeEncoding::Log65);
    for index in 0..input.decision_count {
        let features = generated_event_features(query, index);
        let candidate = format!("candidate-{index}");
        let time_ms = (index as u64)
            .checked_mul(input.time_step_ms)
            .ok_or("decision timestamp overflow")?;
        history.record_decision(time_ms, Some(&candidate), &features, index % 3 == 0)?;

        if input.feedback_indices.contains(&index) {
            let decision_time_ms = time_ms;
            ensure(
                input.feedback_arrival_ms >= decision_time_ms,
                "feedback arrives before decision",
            )?;
            let outcome = HistoryOutcome {
                quality: 0.62 + (index % 3) as f64 * 0.08,
                cost: 0.18 + (index % 4) as f64 * 0.04,
                latency: 0.3 + (index % 5) as f64 * 0.2,
                sla_timeout: index % 4 == 0,
                utility: ((index % 5) as f64 - 2.0) * 0.3,
            };
            history.record_feedback(
                decision_time_ms,
                input.feedback_arrival_ms,
                Some(&candidate),
                &features,
                index % 3 == 0,
                outcome,
            )?;
        }
    }

    let selected = history.select_events(Some(&input.query_candidate), query, input.similar)?;
    let tokens = history.tokens_with_mode(
        input.now_ms,
        input.ttl_ms,
        Some(&input.query_candidate),
        query,
        input.similar,
    )?;
    ensure(
        tokens.len() >= 2,
        "history did not produce a non-trivial sequence",
    )?;
    ensure(tokens.last().is_some(), "query token missing")?;
    for token in &tokens {
        ensure(token.as_slice().len() == TOKEN_DIM, "wrong token width")?;
        ensure(nonzero(token.as_slice()), "all-zero token")?;
    }
    Ok((history, tokens, selected.len()))
}

fn prove(input: ProbeInput, input_bytes: &[u8]) -> Result<Evidence, String> {
    let mut checks: Vec<&'static str> = Vec::new();
    let (history, tokens, selected_event_count) = build_history(&input.history, &input.features)?;
    let history_digest_before = history.digest()?;
    let token_vectors: Vec<Vec<f64>> = tokens.iter().map(|token| token.to_vec()).collect();
    let tokens_sha256 = canonical_digest(&token_vectors)?;
    let history_digest_after = history.digest()?;
    ensure(
        history_digest_before == history_digest_after,
        "token building mutated history",
    )?;
    checks.push("history_real_events_and_tokens");

    let mut tiny = rill_intelligence::neural::TinyMlp::with_config(8, input.seed, input.optimizer)?;
    ensure(
        tiny.parameter_count() == 209,
        "TinyMlp-8 parameter count changed",
    )?;
    let tiny_before = before_state(
        Some(tiny.model_digest()?),
        tiny.parameters_digest()?,
        tiny.optimizer_digest()?,
        tiny.state_digest()?,
    );
    let tiny_forward_before = tiny.predict(&input.features)?;
    ensure(
        tiny_forward_before.abs() > 1.0e-12,
        "TinyMlp forward is zero",
    )?;
    let tiny_update = tiny.train_one(&input.features, input.tiny_target, input.tiny_weight)?;
    ensure(
        matches!(tiny_update, UpdateOutcome::Accepted { step: 1, .. }),
        "TinyMlp update not accepted at step 1",
    )?;
    ensure(
        tiny.accepted_steps() == 1,
        "TinyMlp accepted counter is not 1",
    )?;
    ensure(
        tiny.state_digest()? != tiny_before.state_digest,
        "TinyMlp state did not change",
    )?;
    ensure(
        tiny.optimizer()
            .accumulators
            .iter()
            .any(|value| *value > 0.0),
        "TinyMlp optimizer did not accumulate",
    )?;
    let tiny_forward_after = tiny.predict(&input.features)?;
    let tiny_after = state_evidence(
        tiny.to_vec(),
        tiny.optimizer(),
        Some(tiny.model_digest()?),
        tiny.parameters_digest()?,
        tiny.optimizer_digest()?,
        tiny.state_digest()?,
    );
    checks.push("tiny_mlp_8_forward_and_accepted_update");

    let mut multi = MultiHeadMlp::with_config(input.seed ^ 0x94d0_49bb_1331_11eb, input.optimizer)?;
    ensure(
        multi.parameter_count() == 468,
        "MultiHeadMlp parameter count changed",
    )?;
    let multi_before = before_state(
        Some(multi.model_digest()?),
        multi.parameters_digest()?,
        multi.optimizer_digest()?,
        multi.state_digest()?,
    );
    let multi_forward_before = multi.predict(&input.features)?;
    ensure(
        [
            multi_forward_before.quality,
            multi_forward_before.cost,
            multi_forward_before.latency,
            multi_forward_before.timeout,
        ]
        .iter()
        .any(|value| *value > 1.0e-6),
        "MultiHeadMlp forward is zero",
    )?;
    let multi_update =
        multi.train_one(&input.features, &input.multi_targets, input.multi_weight)?;
    ensure(
        matches!(multi_update, UpdateOutcome::Accepted { step: 1, .. }),
        "MultiHeadMlp update not accepted at step 1",
    )?;
    ensure(
        multi.state_digest()? != multi_before.state_digest,
        "MultiHeadMlp state did not change",
    )?;
    let multi_forward_after = multi.predict(&input.features)?;
    let multi_after = state_evidence(
        multi.to_vec(),
        multi.optimizer(),
        Some(multi.model_digest()?),
        multi.parameters_digest()?,
        multi.optimizer_digest()?,
        multi.state_digest()?,
    );
    checks.push("multi_head_mlp_forward_and_accepted_update");

    let mut temporal = TemporalTinyTransformer::with_config(
        input.seed ^ 0x7465_6d70_6f72_616c,
        TemporalConfig {
            optimizer: input.optimizer,
            layer_norm_epsilon: 1.0e-5,
            use_fixed_positions: true,
            output_limit: 4.0,
            ..Default::default()
        },
    )?;
    ensure(
        temporal.parameter_count() == 2833,
        "Temporal parameter count changed",
    )?;
    ensure(
        temporal.encoder_parameter_count() == ENCODER_PARAMETER_COUNT,
        "encoder count changed",
    )?;
    let temporal_before = before_state(
        None,
        temporal.parameters_digest()?,
        temporal.optimizer_digest()?,
        temporal.state_digest()?,
    );
    let encoder_digest_before = temporal.encoder_digest()?;
    let prediction_before = temporal.predict_tokens(&tokens)?;
    let encoding_before = temporal.encode(&tokens)?;
    ensure(
        nonzero(&encoding_before.query),
        "temporal query encoding is zero",
    )?;
    ensure(
        nonzero(&encoding_before.mean),
        "temporal mean encoding is zero",
    )?;
    let encoding_canonical_sha256 = canonical_digest(&encoding_before)?;

    let decision = temporal.decision_latent(&tokens, input.online_prior)?;
    let mut online = temporal.online_head()?;
    let online_parameters_before: Vec<f64> = serde_json::from_str(&online.parameters_json()?)
        .map_err(|error| format!("decode OnlineHead parameters: {error}"))?;
    let online_before = before_state(
        None,
        canonical_digest(&online_parameters_before)?,
        online.optimizer().digest()?,
        online.state_digest()?,
    );
    let prediction_online_before = online.predict(&decision)?;
    let reward_prediction_before = online.predict_reward(&decision)?;
    ensure(
        prediction_online_before.abs() > 1.0e-12,
        "OnlineHead forward is zero",
    )?;
    let online_update =
        online.train_reward_one(&decision, input.online_reward, input.online_weight)?;
    ensure(
        matches!(online_update, UpdateOutcome::Accepted { step: 1, .. }),
        "OnlineHead update not accepted at step 1",
    )?;
    ensure(
        online.accepted_steps() == 1,
        "OnlineHead accepted counter is not 1",
    )?;
    let encoder_digest_after_online_update = temporal.encoder_digest()?;
    ensure(
        encoder_digest_after_online_update == encoder_digest_before,
        "OnlineHead mutated temporal encoder",
    )?;
    ensure(
        decision.values == encoding_before.query,
        "decision latent differs from query",
    )?;
    let online_parameters: Vec<f64> = serde_json::from_str(&online.parameters_json()?)
        .map_err(|error| format!("decode OnlineHead parameters: {error}"))?;
    let online_parameters_digest = canonical_digest(&online_parameters)?;
    let online_after = state_evidence(
        online_parameters,
        online.optimizer(),
        None,
        online_parameters_digest,
        online.optimizer().digest()?,
        online.state_digest()?,
    );
    ensure(
        online.state_digest()? != online_before.state_digest,
        "OnlineHead state did not change",
    )?;
    let prediction_online_after = online.predict(&decision)?;
    let reward_prediction_after = online.predict_reward(&decision)?;
    checks.push("online_head_real_latent_forward_and_accepted_update");

    let encoder_params_before_update = temporal.parameters()[..ENCODER_PARAMETER_COUNT].to_vec();
    let temporal_update =
        temporal.train_one(&tokens, input.temporal_target, input.temporal_weight)?;
    ensure(
        matches!(temporal_update, UpdateOutcome::Accepted { step: 1, .. }),
        "Temporal update not accepted at step 1",
    )?;
    ensure(
        temporal.accepted_steps() == 1,
        "Temporal accepted counter is not 1",
    )?;
    let encoder_parameters_changed_by_full_update = temporal.parameters()
        [..ENCODER_PARAMETER_COUNT]
        .iter()
        .zip(&encoder_params_before_update)
        .any(|(after, before)| after.to_bits() != before.to_bits());
    ensure(
        encoder_parameters_changed_by_full_update,
        "full temporal update did not change encoder",
    )?;
    ensure(
        temporal.state_digest()? != temporal_before.state_digest,
        "Temporal state did not change",
    )?;
    let prediction_after = temporal.predict_tokens(&tokens)?;
    let encoding_after = temporal.encode(&tokens)?;
    let decision_values_unchanged = decision.values == encoding_before.query;
    ensure(
        decision_values_unchanged,
        "immutable decision latent changed",
    )?;
    let temporal_after = state_evidence(
        temporal.parameters().to_vec(),
        temporal.optimizer(),
        None,
        temporal.parameters_digest()?,
        temporal.optimizer_digest()?,
        temporal.state_digest()?,
    );
    checks.push("temporal_encoder_forward_and_full_accepted_update");

    Ok(Evidence {
        status: "ok",
        schema: "rillml-intelligence-native-wasm-probe-v1",
        input_sha256: sha256_hex(input_bytes),
        checks,
        history: HistoryEvidence {
            revision: history.history_revision(),
            recent_len: history.recent_len(),
            observed_len: history.observed_len(),
            selected_event_count,
            token_count: tokens.len(),
            history_digest_before,
            history_digest_after,
            tokens_sha256,
            tokens: token_vectors,
        },
        tiny_mlp_8: TinyEvidence {
            before: tiny_before,
            forward_before: tiny_forward_before,
            update: tiny_update,
            forward_after: tiny_forward_after,
            after: tiny_after,
        },
        multi_head_mlp: MultiEvidence {
            before: multi_before,
            forward_before: multi_forward_before,
            update: multi_update,
            forward_after: multi_forward_after,
            after: multi_after,
        },
        online_head: OnlineEvidence {
            before: online_before,
            decision_prior: decision.prior,
            decision_values: decision.values,
            prediction_before: prediction_online_before,
            reward_prediction_before,
            update: online_update,
            prediction_after: prediction_online_after,
            reward_prediction_after,
            encoder_digest_before_online_update: encoder_digest_before.clone(),
            encoder_digest_after_online_update,
            decision_values_unchanged,
            after: online_after,
        },
        temporal_encoder: TemporalEvidence {
            before: temporal_before,
            encoder_digest_before,
            prediction_before,
            encoding_before,
            encoding_canonical_sha256,
            update: temporal_update,
            prediction_after,
            encoding_after,
            encoder_parameters_changed_by_full_update,
            after: temporal_after,
        },
    })
}

pub fn execute(input_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let input: ProbeInput = serde_json::from_slice(input_bytes)
        .map_err(|error| format!("decode probe input: {error}"))?;
    let evidence = prove(input, input_bytes)?;
    let mut output =
        serde_json::to_vec(&evidence).map_err(|error| format!("encode probe evidence: {error}"))?;
    output.push(b'\n');
    Ok(output)
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static RESPONSE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn probe_alloc(len: usize) -> *mut u8 {
    let mut bytes = vec![0_u8; len];
    let pointer = bytes.as_mut_ptr();
    std::mem::forget(bytes);
    pointer
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn probe_free(pointer: *mut u8, len: usize) {
    if !pointer.is_null() && len != 0 {
        unsafe {
            drop(Vec::from_raw_parts(pointer, len, len));
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn probe_run(input_pointer: *const u8, input_len: usize) -> u32 {
    use serde_json::json;

    let input = if input_pointer.is_null() && input_len != 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(input_pointer, input_len) })
    };
    let result = match input {
        Some(bytes) => execute(bytes),
        None => Err("null input pointer with nonzero length".into()),
    };
    let (output, ok) = match result {
        Ok(output) => (output, true),
        Err(error) => (
            serde_json::to_vec(&json!({"status": "error", "error": error}))
                .unwrap_or_else(|_| b"{\"status\":\"error\"}\n".to_vec()),
            false,
        ),
    };
    let len = output.len();
    RESPONSE.with(|slot| *slot.borrow_mut() = output);
    if ok { len as u32 } else { u32::MAX }
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn probe_response_pointer() -> *const u8 {
    RESPONSE.with(|slot| slot.borrow().as_ptr())
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn probe_response_len() -> usize {
    RESPONSE.with(|slot| slot.borrow().len())
}
