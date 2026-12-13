//! Public-API contract tests for the adaptive decision/feedback ledger.
//!
//! Logical clocks are supplied by the test; no wall-clock sleeps are used.

use std::cell::Cell;
use std::time::Instant;

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveError, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveRuntimeSnapshotV1, AdaptiveScopeV1,
    AdaptiveViewV1, CandidateAssetV1, DecisionReceiptV1, QueryReceiptV1,
    adaptive_decide_request_id, routing_feature_schema_v4, validate_v4_features,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MODEL: &str = "adaptive-ledger-test";
const REWARD_SPEC: &str = "routing-utility-v4";

fn config() -> AdaptiveRuntimeConfigV1 {
    let feature_schema_hash = routing_feature_schema_v4()
        .expect("v4 schema")
        .hash()
        .expect("v4 schema hash")
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new(MODEL.into(), feature_schema_hash, REWARD_SPEC.into());
    // The fixed heuristic gives a fresh learner a positive selection score.
    // Feedback targets are therefore reward minus the selected vector's
    // heuristic, exactly as in the runtime.
    config.residual_heuristic = true;
    config.configuration_sha256 = "ab".repeat(32);
    config
}

fn engine(config: &AdaptiveRuntimeConfigV1) -> AdaptiveRuntimeEngineV1 {
    let learner =
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).expect("24-feature learner");
    AdaptiveRuntimeEngineV1::new(config.clone(), learner).expect("engine")
}

fn setup(config: AdaptiveRuntimeConfigV1) -> (AdaptiveRuntimeEngineV1, AdaptiveScopeV1, Cell<u64>) {
    let engine = engine(&config);
    let scope = AdaptiveScopeV1::new("host-a", "partition-a").expect("scope");
    let writes = Cell::new(0);
    engine
        .initialize_scope(&scope, persist_ok(&writes))
        .expect("initialize scope");
    (engine, scope, writes)
}

fn decide_rid(scope: &AdaptiveScopeV1, epoch: u64, sequence: u64) -> String {
    adaptive_decide_request_id(scope, epoch, sequence).expect("valid Decide request ID")
}

fn persist_ok(
    writes: &Cell<u64>,
) -> impl FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String> + '_ {
    move |_snapshot| {
        writes.set(writes.get() + 1);
        Ok(())
    }
}

fn refresh_interactions(f: &mut [f64]) {
    let (d, q, cb, lb, t, cw, lw) = (f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
    let (a, s, c, l, r) = (f[7], f[8], f[9], f[10], f[11]);
    let _ = (cb, lb);
    f[12..].copy_from_slice(&[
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
    ]);
}

fn features(variant: u64) -> Vec<f64> {
    let mut f = vec![
        0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    f[0] += 0.01 * (variant % 3) as f64;
    f[4] += 0.01 * (variant % 4) as f64;
    f[8] += 0.01 * (variant % 2) as f64;
    refresh_interactions(&mut f);
    validate_v4_features(&f).expect("valid v4 vector");
    f
}

fn candidate(id: &str, variant: u64, allowed: bool) -> AdaptiveCandidateV1 {
    AdaptiveCandidateV1 {
        id: id.into(),
        allowed,
        features: features(variant),
    }
}

fn view(scenario: &str, candidates: Vec<AdaptiveCandidateV1>) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: scenario.into(),
        candidates,
    }
}

fn one_action(id: &str) -> AdaptiveViewV1 {
    view("scenario", vec![candidate(id, 0, true)])
}

fn poor_one_action(id: &str) -> AdaptiveViewV1 {
    let mut action = candidate(id, 0, true);
    action.features[7] = 0.0;
    action.features[11] = 0.0;
    refresh_interactions(&mut action.features);
    validate_v4_features(&action.features).expect("valid poor action");
    view("scenario", vec![action])
}

fn outcome() -> AdaptiveOutcomeV1 {
    AdaptiveOutcomeV1 {
        quality: 0.9,
        actual_cost: 0.2,
        actual_latency: 0.2,
        sla_timeout: false,
    }
}

fn try_decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    writes: &Cell<u64>,
    request_id: &str,
    now_ms: u64,
    view: AdaptiveViewV1,
) -> Result<DecisionReceiptV1, AdaptiveError> {
    match engine.handle(
        scope,
        request_id,
        AdaptiveMethodV1::Decide {
            view,
            probe_allowed: false,
        },
        now_ms,
        persist_ok(writes),
    ) {
        Ok(AdaptiveReplyV1::Decision(receipt)) => Ok(receipt),
        Ok(other) => panic!("unexpected decide reply: {other:?}"),
        Err(error) => Err(error),
    }
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    writes: &Cell<u64>,
    request_id: &str,
    now_ms: u64,
    view: AdaptiveViewV1,
) -> DecisionReceiptV1 {
    try_decide(engine, scope, writes, request_id, now_ms, view)
        .unwrap_or_else(|error| panic!("decide {request_id} at {now_ms} failed: {error}"))
}

fn feedback_method(
    decision_id: &str,
    action_id: &str,
    reward: f64,
    outcome_time_ms: u64,
    request_id: &str,
) -> AdaptiveMethodV1 {
    AdaptiveMethodV1::Feedback {
        decision_id: decision_id.into(),
        action_id: action_id.into(),
        reward,
        outcome_time_ms,
        outcome: outcome(),
        request_id: request_id.into(),
    }
}

fn try_feedback(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    writes: &Cell<u64>,
    request_id: &str,
    now_ms: u64,
    method: AdaptiveMethodV1,
) -> Result<rill_runtime::FeedbackReceiptV1, AdaptiveError> {
    match engine.handle(scope, request_id, method, now_ms, persist_ok(writes)) {
        Ok(AdaptiveReplyV1::Feedback(receipt)) => Ok(receipt),
        Ok(other) => panic!("unexpected feedback reply: {other:?}"),
        Err(error) => Err(error),
    }
}

fn query(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    decision_id: &str,
) -> QueryReceiptV1 {
    match engine.handle(
        scope,
        "query",
        AdaptiveMethodV1::Query {
            decision_id: Some(decision_id.into()),
            request_id: None,
        },
        0,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Query(receipt)) => receipt,
        Ok(other) => panic!("unexpected query reply: {other:?}"),
        Err(error) => panic!("query {decision_id} failed: {error}"),
    }
}

fn sha256_hex(value: &Value) -> String {
    let bytes = serde_json::to_vec(value).unwrap();
    let canonical = rill_runtime::canonical_json(&bytes).unwrap();
    hex::encode(Sha256::digest(canonical))
}

fn snapshot_checksum_for_test(snapshot: &Value) -> String {
    let mut body = snapshot.as_object().unwrap().clone();
    body.remove("checksumSha256");
    sha256_hex(&Value::Object(body))
}

fn snapshot_value(engine: &AdaptiveRuntimeEngineV1) -> serde_json::Value {
    serde_json::to_value(engine.export_snapshot().expect("export snapshot")).expect("snapshot JSON")
}

fn snapshot_bytes(engine: &AdaptiveRuntimeEngineV1) -> Vec<u8> {
    serde_json::to_vec(&engine.export_snapshot().expect("export snapshot")).expect("snapshot bytes")
}

fn assert_unchanged(engine: &AdaptiveRuntimeEngineV1, before: &serde_json::Value, context: &str) {
    let after = snapshot_value(engine);
    assert_eq!(
        &after, before,
        "{context}: state must be completely unchanged"
    );
}

fn decision_id(receipt: &DecisionReceiptV1) -> String {
    receipt
        .decision_id
        .clone()
        .expect("selected decision identity")
}

fn error_code<T: std::fmt::Debug>(result: Result<T, AdaptiveError>) -> String {
    result
        .expect_err("expected typed rejection")
        .code
        .to_owned()
}

#[test]
fn duplicate_feedback_learns_exactly_once() {
    let (engine, scope, writes) = setup(config());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let feedback = feedback_method(&did, "a", 0.5, 100, "feedback-1");

    let first = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-1",
        100,
        feedback.clone(),
    )
    .expect("first feedback");
    assert_eq!(first.status, "learned");
    assert_eq!(first.observation_status, "committed");
    assert_eq!(first.state.learning_updates, 1);

    let committed = snapshot_value(&engine);
    let writes_after_commit = writes.get();
    let duplicate = try_feedback(&engine, &scope, &writes, "feedback-1", 200, feedback)
        .expect("identical retry with the original request ID is idempotent");
    assert_eq!(duplicate.state.learning_updates, 1);
    assert_eq!(duplicate.state.state_revision, first.state.state_revision);
    assert_eq!(
        writes.get(),
        writes_after_commit,
        "idempotent replay must not write"
    );
    assert_unchanged(&engine, &committed, "identical duplicate");
    assert_eq!(engine.inspect(&scope).expect("inspect").learning_updates, 1);
}

#[test]
fn conflicting_duplicate_is_rejected_without_mutation() {
    let (engine, scope, writes) = setup(config());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);

    let first = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-1",
        100,
        feedback_method(&did, "a", 0.5, 100, "feedback-1"),
    )
    .expect("first feedback");
    assert_eq!(first.state.learning_updates, 1);
    let committed = snapshot_value(&engine);

    let conflict = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-conflict",
        200,
        feedback_method(&did, "a", -0.5, 100, "feedback-conflict"),
    );
    assert_eq!(error_code(conflict), "conflicting_duplicate");
    assert_unchanged(&engine, &committed, "conflicting duplicate");
    assert_eq!(engine.inspect(&scope).expect("inspect").learning_updates, 1);
}

#[test]
fn wrong_action_is_rejected_and_pending_remains_redeemable() {
    let (engine, scope, writes) = setup(config());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let before = snapshot_value(&engine);

    let wrong = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-wrong",
        100,
        feedback_method(&did, "b", 0.5, 100, "feedback-wrong"),
    );
    assert_eq!(error_code(wrong), "wrong_action");
    assert_unchanged(&engine, &before, "wrong action");
    let receipt = query(&engine, &scope, &did);
    assert_eq!(receipt.status, "pending");
    assert_eq!(receipt.action_id.as_deref(), Some("a"));

    let correct = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-correct",
        200,
        feedback_method(&did, "a", 0.5, 200, "feedback-correct"),
    )
    .expect("correct feedback after wrong action");
    assert_eq!(correct.state.learning_updates, 1);
    assert_eq!(query(&engine, &scope, &did).status, "committed");
}

#[test]
fn out_of_order_feedback_uses_decision_time_features_in_delivery_order() {
    let (engine, scope, writes) = setup(config());
    let view_a = view("scenario-a", vec![candidate("a", 0, true)]);
    let view_b = view("scenario-b", vec![candidate("b", 2, true)]);
    let features_a = view_a.candidates[0].features.clone();
    let features_b = view_b.candidates[0].features.clone();
    assert_ne!(features_a, features_b);

    let decision_a = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        view_a,
    );
    let decision_b = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        100,
        view_b,
    );
    let did_a = decision_id(&decision_a);
    let did_b = decision_id(&decision_b);

    let feedback_b = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-b",
        200,
        feedback_method(&did_b, "b", 0.2, 200, "feedback-b"),
    )
    .expect("B feedback");
    assert_eq!(feedback_b.state.learning_updates, 1);
    let feedback_a = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-a",
        500,
        feedback_method(&did_a, "a", 0.7, 500, "feedback-a"),
    )
    .expect("A feedback");
    assert_eq!(feedback_a.state.learning_updates, 2);

    let heuristic_a = rill_runtime::routing_heuristic_v4(&features_a);
    let heuristic_b = rill_runtime::routing_heuristic_v4(&features_b);
    let mut reference =
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).expect("reference learner");
    reference
        .learn_weighted(&features_b, 0.2 - heuristic_b, 1.0)
        .expect("reference B update");
    reference
        .learn_weighted(&features_a, 0.7 - heuristic_a, 1.0)
        .expect("reference A update");

    let snapshot = snapshot_value(&engine);
    let actual_learner = &snapshot["partitions"][0][1]["learner"];
    let expected_learner =
        serde_json::to_value(reference.export_state()).expect("reference learner JSON");
    assert_eq!(
        actual_learner, &expected_learner,
        "learner must equal B then A updates using each decision's stored features"
    );
}

#[test]
fn ttl_expiry_reclaims_pending_and_rejects_late_feedback_without_reward() {
    let mut config = config();
    config.temporal_profile = "customV1".into();
    config.stale_after_ms = 1_000;
    config.ttl_ms = 1_000;
    let (engine, scope, writes) = setup(config);
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let before_late = snapshot_value(&engine);

    let late = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-late",
        1_001,
        feedback_method(&did, "a", 0.5, 1_001, "feedback-late"),
    );
    assert_eq!(error_code(late), "expired_decision");
    let after_late = snapshot_value(&engine);
    assert_ne!(
        after_late, before_late,
        "observed expiry is a durable terminal transition"
    );
    assert_eq!(
        after_late["partitions"][0][1]["records"]["1"]["status"],
        "expired"
    );
    assert!(after_late["partitions"][0][1]["records"]["1"]["reward"].is_null());
    assert!(after_late["partitions"][0][1]["records"]["1"]["outcome"].is_null());
    assert_eq!(engine.inspect(&scope).expect("inspect").learning_updates, 0);

    // A subsequent decision performs pending reclamation before reserving a
    // new sequence; the old receipt is then visibly expired.
    let replacement = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        1_001,
        one_action("a"),
    );
    assert!(replacement.decision_id.is_some());
    assert_eq!(query(&engine, &scope, &did).status, "expired");
    let after_reclaim = snapshot_value(&engine);

    let replay = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-late-replay",
        1_100,
        feedback_method(&did, "a", 0.5, 1_100, "feedback-late-replay"),
    );
    assert_eq!(error_code(replay), "expired_decision");
    assert_unchanged(&engine, &after_reclaim, "replay after expiry");
    assert_eq!(engine.inspect(&scope).expect("inspect").learning_updates, 0);
}

#[test]
fn invalid_time_is_atomic_and_pending_survives() {
    let (engine, scope, writes) = setup(config());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        100,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let before = snapshot_value(&engine);

    let before_decide_time = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-before",
        100,
        feedback_method(&did, "a", 0.5, 99, "feedback-before"),
    );
    assert_eq!(error_code(before_decide_time), "invalid_time");
    assert_unchanged(&engine, &before, "outcome before decision");

    let beyond_skew = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-future",
        100,
        feedback_method(&did, "a", 0.5, 351, "feedback-future"),
    );
    assert_eq!(error_code(beyond_skew), "invalid_time");
    assert_unchanged(&engine, &before, "outcome beyond future skew");
    assert_eq!(query(&engine, &scope, &did).status, "pending");

    let valid = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-valid",
        200,
        feedback_method(&did, "a", 0.5, 200, "feedback-valid"),
    )
    .expect("valid feedback after rejected times");
    assert_eq!(valid.state.learning_updates, 1);
}

#[test]
fn invalid_reward_is_atomic_and_pending_survives() {
    let (engine, scope, writes) = setup(config());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        100,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let before = snapshot_value(&engine);

    let nan_reward = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-nan",
        100,
        feedback_method(&did, "a", f64::NAN, 100, "feedback-nan"),
    );
    assert_eq!(error_code(nan_reward), "invalid_reward");
    assert_unchanged(&engine, &before, "NaN reward");

    let high_reward = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-high",
        100,
        feedback_method(&did, "a", 2.01, 100, "feedback-high"),
    );
    assert_eq!(error_code(high_reward), "invalid_reward");
    assert_unchanged(&engine, &before, "out-of-contract reward");
    assert_eq!(query(&engine, &scope, &did).status, "pending");

    let valid = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-valid",
        200,
        feedback_method(&did, "a", 0.5, 200, "feedback-valid"),
    )
    .expect("valid feedback after rejected rewards");
    assert_eq!(valid.state.learning_updates, 1);
}

#[test]
fn restart_restores_pending_and_committed_deduplication_state() {
    let config = config();
    let (runtime, scope, writes) = setup(config.clone());
    let decision = decide(
        &runtime,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);

    let pending_json = snapshot_bytes(&runtime);
    let restarted = engine(&config);
    restarted
        .restore_json(&pending_json)
        .expect("restore pending");
    assert_eq!(
        restarted.inspect(&scope).expect("restored evidence"),
        runtime.inspect(&scope).unwrap()
    );

    let committed = try_feedback(
        &restarted,
        &scope,
        &writes,
        "feedback-1",
        200,
        feedback_method(&did, "a", 0.5, 200, "feedback-1"),
    )
    .expect("feedback after restart");
    assert_eq!(committed.state.learning_updates, 1);
    let committed_json = snapshot_bytes(&restarted);

    let restarted_again = engine(&config);
    restarted_again
        .restore_json(&committed_json)
        .expect("restore committed");
    let before_replay = snapshot_value(&restarted_again);
    let writes_before_replay = writes.get();
    let replay = try_feedback(
        &restarted_again,
        &scope,
        &writes,
        "feedback-1",
        300,
        feedback_method(&did, "a", 0.5, 200, "feedback-1"),
    )
    .expect("durable replay is idempotent");
    assert_eq!(replay.state.learning_updates, 1);
    assert_eq!(writes.get(), writes_before_replay);
    assert_unchanged(
        &restarted_again,
        &before_replay,
        "replay after second restart",
    );
    assert_eq!(restarted_again.inspect(&scope).unwrap().learning_updates, 1);
}

#[test]
fn stale_epoch_feedback_cannot_revive_old_decision() {
    let (engine, scope, writes) = setup(config());
    let old = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let old_id = decision_id(&old);
    assert!(old_id.starts_with("d-1-1-") && old_id.split('-').count() == 4);

    let advanced = engine
        .advance_epoch_for_test(&scope, 1_000, persist_ok(&writes))
        .expect("advance epoch");
    assert_eq!(advanced.decision_epoch, 2);
    assert_eq!(advanced.learning_updates, 0);
    let before = snapshot_value(&engine);

    let stale = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-stale",
        200,
        feedback_method(&old_id, "a", 0.5, 200, "feedback-stale"),
    );
    assert_eq!(error_code(stale), "stale_epoch_or_sequence");
    assert_unchanged(&engine, &before, "stale epoch feedback");
    assert_eq!(query(&engine, &scope, &old_id).status, "unknown");

    let new = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 2, 1),
        300,
        one_action("a"),
    );
    let new_id = decision_id(&new);
    assert!(new_id.starts_with("d-2-1-"));
    let before_stale_retry = snapshot_value(&engine);
    let retry = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-stale-retry",
        400,
        feedback_method(&old_id, "a", 0.5, 400, "feedback-stale-retry"),
    );
    assert_eq!(error_code(retry), "stale_epoch_or_sequence");
    assert_unchanged(
        &engine,
        &before_stale_retry,
        "stale retry after new epoch decision",
    );
    assert_eq!(query(&engine, &scope, &new_id).status, "pending");
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 0);
}

#[test]
fn all_candidates_disallowed_defers_without_pending_or_guessed_feedback() {
    let (engine, scope, writes) = setup(config());
    let view = view(
        "no-legal",
        vec![candidate("a", 0, false), candidate("b", 1, false)],
    );
    let deferred = decide(&engine, &scope, &writes, &decide_rid(&scope, 1, 1), 0, view);
    assert_eq!(deferred.decision_mode, "defer");
    assert_eq!(deferred.action_id, None);
    assert_eq!(deferred.decision_id, None);
    assert_eq!(deferred.state.learning_updates, 0);

    let diagnostics = match engine.handle(
        &scope,
        "diagnostics",
        AdaptiveMethodV1::Diagnostics,
        0,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Diagnostics(value)) => value,
        Ok(other) => panic!("unexpected diagnostics reply: {other:?}"),
        Err(error) => panic!("diagnostics failed: {error}"),
    };
    assert_eq!(diagnostics["pending"], 0);
    assert_eq!(diagnostics["retainedRecords"], 0);

    let guessed = "d-1-1-0000000000000000";
    assert_eq!(query(&engine, &scope, guessed).status, "unknown");
    let before = snapshot_value(&engine);
    let rejected = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-guessed",
        100,
        feedback_method(guessed, "a", 0.5, 100, "feedback-guessed"),
    );
    assert_eq!(error_code(rejected), "decision_scope_mismatch");
    assert_unchanged(&engine, &before, "guessed decision identity");
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 0);

    // Defer did not consume a sequence or create a hidden pending reservation.
    let next = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        200,
        one_action("a"),
    );
    assert_ne!(decision_id(&next), guessed);
    assert!(decision_id(&next).starts_with("d-1-1-"));
}

#[test]
fn capacity_rejects_new_reservation_but_preserves_earlier_feedback_redeemability() {
    let mut config = config();
    config.ttl_ms = 60_000;
    config.max_pending = 3;
    config.max_records = 3;
    config.max_snapshot_bytes = 64 * 1024;
    let (engine, scope, writes) = setup(config.clone());

    let first = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let second = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        100,
        one_action("a"),
    );
    let third = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 3),
        200,
        one_action("a"),
    );
    let first_id = decision_id(&first);
    let second_id = decision_id(&second);
    let third_id = decision_id(&third);

    let before_full = snapshot_value(&engine);
    let rejected = try_decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 4),
        300,
        one_action("a"),
    );
    assert_eq!(error_code(rejected), "capacity_exceeded");
    assert_unchanged(&engine, &before_full, "decide at pending capacity");

    // Complete the newer B while A and C remain pending. D's admission can
    // reclaim B's terminal record, but that must not turn the older, retained
    // pending A into a stale sequence.
    let redeemed_second = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-b",
        400,
        feedback_method(&second_id, "a", 0.5, 400, "feedback-b"),
    )
    .expect("newer B feedback");
    assert_eq!(redeemed_second.state.learning_updates, 1);

    let fourth = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 4),
        500,
        one_action("a"),
    );
    let fourth_id = decision_id(&fourth);
    assert!(fourth_id.starts_with("d-1-4-"), "{fourth_id}");
    assert_eq!(query(&engine, &scope, &first_id).status, "pending");
    assert_eq!(query(&engine, &scope, &third_id).status, "pending");
    assert_eq!(query(&engine, &scope, &fourth_id).status, "pending");

    let redeemed_first = try_feedback(
        &engine,
        &scope,
        &writes,
        "feedback-a",
        600,
        feedback_method(&first_id, "a", 0.5, 600, "feedback-a"),
    )
    .expect("older retained A remains redeemable after newer B was reclaimed");
    assert_eq!(redeemed_first.state.learning_updates, 2);
    assert_eq!(query(&engine, &scope, &first_id).status, "committed");
    assert_eq!(query(&engine, &scope, &third_id).status, "pending");
    assert_eq!(query(&engine, &scope, &fourth_id).status, "pending");

    let bytes = snapshot_bytes(&engine);
    assert!(bytes.len() <= config.max_snapshot_bytes);
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 2);
}

#[test]
fn completed_history_must_not_block_a_new_decision_at_record_capacity() {
    const MAX_RECORDS: usize = 2;
    let mut config = config();
    config.ttl_ms = 60_000;
    config.max_pending = 1;
    config.max_records = MAX_RECORDS;
    let (engine, scope, writes) = setup(config);

    for index in 0..MAX_RECORDS as u64 {
        let request = decide_rid(&scope, 1, index + 1);
        let decision = decide(
            &engine,
            &scope,
            &writes,
            &request,
            index * 100,
            one_action("a"),
        );
        let did = decision_id(&decision);
        let feedback_request = format!("feedback-{index}");
        let receipt = try_feedback(
            &engine,
            &scope,
            &writes,
            &feedback_request,
            index * 100 + 1,
            feedback_method(&did, "a", 0.5, index * 100 + 1, &feedback_request),
        )
        .expect("feedback");
        assert_eq!(receipt.state.learning_updates, index + 1);
    }

    // Both retained records are committed and no pending reservation remains.
    // Completed history must be reclaimable before admitting sequence 3;
    // otherwise long-lived same-scope learning stops at max_records.
    let third = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 3),
        300,
        one_action("a"),
    );
    let third_id = decision_id(&third);
    assert!(third_id.starts_with("d-1-3-"));
    assert_eq!(third.state.learning_updates, MAX_RECORDS as u64);
    assert_eq!(query(&engine, &scope, &third_id).status, "pending");
}

#[test]
fn scopes_are_isolated_and_cross_scope_feedback_cannot_mutate_either_partition() {
    let config = config();
    let engine = engine(&config);
    let scope_x = AdaptiveScopeV1::new("host-x", "partition-x").expect("scope X");
    let scope_y = AdaptiveScopeV1::new("host-y", "partition-y").expect("scope Y");
    let writes = Cell::new(0);
    engine
        .initialize_scope(&scope_x, persist_ok(&writes))
        .unwrap();
    engine
        .initialize_scope(&scope_y, persist_ok(&writes))
        .unwrap();

    // Give X two records and Y a different sequence. X's d-1-2 identity is not
    // a valid Y record; the whole-engine snapshot must remain untouched.
    decide(
        &engine,
        &scope_x,
        &writes,
        &decide_rid(&scope_x, 1, 1),
        0,
        one_action("a"),
    );
    let x2 = decide(
        &engine,
        &scope_x,
        &writes,
        &decide_rid(&scope_x, 1, 2),
        100,
        one_action("a"),
    );
    let y1 = decide(
        &engine,
        &scope_y,
        &writes,
        &decide_rid(&scope_y, 1, 1),
        200,
        one_action("a"),
    );
    let x2_id = decision_id(&x2);
    let y1_id = decision_id(&y1);
    assert!(x2_id.starts_with("d-1-2-"));
    assert!(y1_id.starts_with("d-1-1-"));
    assert_ne!(x2_id, y1_id);
    assert_ne!(x2_id.split('-').next_back(), y1_id.split('-').next_back());
    let before_cross = snapshot_value(&engine);

    // Y's d-1-1 has the same epoch, sequence and action as X's still-pending
    // first decision. The scope namespace must prevent redeeming X's record.
    let colliding = try_feedback(
        &engine,
        &scope_x,
        &writes,
        "cross-feedback-colliding",
        250,
        feedback_method(&y1_id, "a", 0.5, 250, "cross-feedback-colliding"),
    );
    assert_eq!(error_code(colliding), "decision_scope_mismatch");
    assert_unchanged(&engine, &before_cross, "colliding cross-scope feedback");

    let cross = try_feedback(
        &engine,
        &scope_y,
        &writes,
        "cross-feedback",
        300,
        feedback_method(&x2_id, "a", 0.5, 300, "cross-feedback"),
    );
    assert_eq!(error_code(cross), "decision_scope_mismatch");
    assert_unchanged(&engine, &before_cross, "cross-scope feedback");
    assert_eq!(engine.inspect(&scope_x).unwrap().learning_updates, 0);
    assert_eq!(engine.inspect(&scope_y).unwrap().learning_updates, 0);
    assert_eq!(query(&engine, &scope_y, &y1_id).status, "pending");

    let correct_x = try_feedback(
        &engine,
        &scope_x,
        &writes,
        "x-feedback-2",
        400,
        feedback_method(&x2_id, "a", 0.5, 400, "x-feedback-2"),
    )
    .expect("correct X feedback");
    assert_eq!(correct_x.state.learning_updates, 1);
    assert_eq!(engine.inspect(&scope_x).unwrap().learning_updates, 1);
    assert_eq!(engine.inspect(&scope_y).unwrap().learning_updates, 0);
    assert_eq!(query(&engine, &scope_x, &x2_id).status, "committed");
    assert_eq!(query(&engine, &scope_y, &y1_id).status, "pending");

    let y_id = decision_id(&y1);
    let correct_y = try_feedback(
        &engine,
        &scope_y,
        &writes,
        "y-feedback-1",
        500,
        feedback_method(&y_id, "a", 0.4, 500, "y-feedback-1"),
    )
    .expect("correct Y feedback");
    assert_eq!(correct_y.state.learning_updates, 1);
    assert_eq!(engine.inspect(&scope_x).unwrap().learning_updates, 1);
}

#[test]
#[ignore = "20,001 counted persist callbacks on in-memory snapshots; not a real-disk durable soak; run explicitly in release CI or with --ignored"]
fn same_scope_10000_decisions_and_feedback_remain_bounded_across_midpoint_restore() {
    const TOTAL: u64 = 10_000;
    const MAX_RECORDS: usize = 512;

    let mut config = config();
    config.max_pending = 64;
    config.max_records = MAX_RECORDS;
    config.max_snapshot_bytes = 4 * 1024 * 1024;

    let (mut runtime, scope, writes) = setup(config.clone());
    let started = Instant::now();
    let mut max_observed_snapshot_bytes = 0usize;
    let mut bounded_baseline_bytes = None;

    for index in 0..TOTAL {
        let now_ms = index * 10;
        let request = decide_rid(&scope, 1, index + 1);
        let decision_view = view(
            &format!("pressure-{index}"),
            vec![candidate("a", index % 4, true)],
        );
        let decision_reward =
            0.5 + rill_runtime::routing_heuristic_v4(&decision_view.candidates[0].features);
        assert!((-2.0..=2.0).contains(&decision_reward));
        let decision = match try_decide(&runtime, &scope, &writes, &request, now_ms, decision_view)
        {
            Ok(decision) => decision,
            Err(error) => panic!(
                "decision {} (request {request}, now {now_ms}) failed after {} ms: {error}; snapshot_bytes={}",
                index + 1,
                started.elapsed().as_millis(),
                snapshot_bytes(&runtime).len(),
            ),
        };
        assert_eq!(decision.action_id.as_deref(), Some("a"));
        assert_eq!(decision.decision_mode, "exploit");
        let did = decision_id(&decision);
        assert!(
            did.starts_with(&format!("d-1-{}-", index + 1)),
            "unique decision sequence: {did}"
        );

        let feedback_request = format!("feedback-{index}");
        let feedback = match try_feedback(
            &runtime,
            &scope,
            &writes,
            &feedback_request,
            now_ms + 1,
            feedback_method(&did, "a", decision_reward, now_ms + 1, &feedback_request),
        ) {
            Ok(receipt) => receipt,
            Err(error) => panic!(
                "feedback {} for {did} failed after {} ms: {error}",
                index + 1,
                started.elapsed().as_millis(),
            ),
        };
        assert_eq!(feedback.state.learning_updates, index + 1);

        let completed = index + 1;
        if completed % 500 == 0 || completed == TOTAL {
            let bytes = snapshot_bytes(&runtime);
            max_observed_snapshot_bytes = max_observed_snapshot_bytes.max(bytes.len());
            assert!(
                bytes.len() <= config.max_snapshot_bytes,
                "snapshot at {completed} exceeds configured byte reservation"
            );
            let snapshot: serde_json::Value =
                serde_json::from_slice(&bytes).expect("snapshot JSON value");
            let partition = &snapshot["partitions"][0][1];
            let records = partition["records"].as_object().expect("records map");
            let requests = partition["requests"].as_object().expect("request map");
            assert!(
                records.len() <= MAX_RECORDS,
                "records grew to {} at {completed}",
                records.len()
            );
            assert!(
                requests.len() <= 2 * MAX_RECORDS,
                "request index grew to {} at {completed}",
                requests.len()
            );

            if completed == 2_000 {
                bounded_baseline_bytes = Some(bytes.len());
            }
            if matches!(completed, 4_000 | 8_000 | TOTAL) {
                let baseline = bounded_baseline_bytes.expect("post-capacity baseline");
                assert!(
                    bytes.len() <= baseline + 32 * 1024,
                    "snapshot grew without record-bound growth: baseline={baseline}, now={} at {completed}",
                    bytes.len()
                );
            }
            println!(
                "adaptive_10000 checkpoint: updates={completed}, records={}, requests={}, snapshot_bytes={}, elapsed_ms={}",
                records.len(),
                requests.len(),
                bytes.len(),
                started.elapsed().as_millis(),
            );
        }

        if completed == TOTAL / 2 {
            let before_restore = runtime.inspect(&scope).expect("pre-restore evidence");
            let bytes = snapshot_bytes(&runtime);
            let restored = engine(&config);
            restored.restore_json(&bytes).expect("restore at 5000");
            assert_eq!(
                restored.inspect(&scope).expect("midpoint evidence"),
                before_restore
            );
            runtime = restored;
            println!(
                "adaptive_10000 midpoint: learning_updates={}, snapshot_bytes={}, restore=ok",
                before_restore.learning_updates,
                bytes.len()
            );
        }
    }

    let evidence = runtime.inspect(&scope).expect("final evidence");
    assert_eq!(evidence.learning_updates, TOTAL);
    assert_eq!(evidence.decision_epoch, 1);
    let diagnostics = match runtime.handle(
        &scope,
        "pressure-diagnostics",
        AdaptiveMethodV1::Diagnostics,
        TOTAL * 10,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Diagnostics(value)) => value,
        Ok(other) => panic!("unexpected diagnostics reply: {other:?}"),
        Err(error) => panic!("final diagnostics failed: {error}"),
    };
    assert_eq!(diagnostics["decisionsSeen"], TOTAL);
    assert_eq!(diagnostics["learningUpdates"], TOTAL);
    assert_eq!(diagnostics["pending"], 0);
    assert!(
        diagnostics["retainedRecords"]
            .as_u64()
            .expect("retained count")
            <= MAX_RECORDS as u64
    );
    assert_eq!(
        writes.get(),
        20_001,
        "one initialize plus two writes per unique operation"
    );

    let final_bytes = snapshot_bytes(&runtime);
    max_observed_snapshot_bytes = max_observed_snapshot_bytes.max(final_bytes.len());
    let final_snapshot = runtime.export_snapshot().expect("final export");
    let final_json = serde_json::to_value(final_snapshot).unwrap();
    assert_eq!(
        final_json["partitions"][0][1]["learner"]["learning_updates"],
        TOTAL
    );

    println!(
        "adaptive_10000 complete: elapsed_ms={}, final_snapshot_bytes={}, max_checkpoint_snapshot_bytes={}, writes={}, revision={}",
        started.elapsed().as_millis(),
        final_bytes.len(),
        max_observed_snapshot_bytes,
        writes.get(),
        evidence.state_revision,
    );
}

fn failing_persist(
    message: &'static str,
) -> impl FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    move |_snapshot| Err(message.to_owned())
}

fn shared_store() -> std::sync::Arc<std::sync::Mutex<Vec<u8>>> {
    std::sync::Arc::new(std::sync::Mutex::new(Vec::new()))
}

fn persist_to_store(
    store: &std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    fail_after_write: bool,
) -> impl FnOnce(&AdaptiveRuntimeSnapshotV1) -> Result<(), String> + '_ {
    let store = std::sync::Arc::clone(store);
    move |snapshot| {
        let bytes = serde_json::to_vec(snapshot).expect("serialize prospective snapshot");
        *store.lock().expect("store lock") = bytes;
        if fail_after_write {
            Err("injected directory-fsync failure after rename".to_owned())
        } else {
            Ok(())
        }
    }
}

fn restore_engine(config: &AdaptiveRuntimeConfigV1, bytes: &[u8]) -> AdaptiveRuntimeEngineV1 {
    let restored = engine(config);
    restored.restore_json(bytes).expect("restore snapshot");
    restored
}

fn commit_one_feedback(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    writes: &Cell<u64>,
    decide_request: &str,
    feedback_request: &str,
    now: u64,
) -> DecisionReceiptV1 {
    let decision = decide(engine, scope, writes, decide_request, now, one_action("a"));
    let did = decision_id(&decision);
    let feedback = feedback_method(&did, "a", 0.5, now + 10, feedback_request);
    try_feedback(engine, scope, writes, feedback_request, now + 20, feedback).expect("feedback");
    decision
}

#[test]
fn rollback_requires_explicit_good_and_preserves_it_during_learning() {
    let mut config = config();
    config.value_mode = "actionEwma".into();
    let (engine, scope, writes) = setup(config.clone());
    let before = snapshot_value(&engine);
    let error = engine
        .rollback_previous_good(&scope, persist_ok(&writes))
        .expect_err("rollback must fail without an explicitly approved checkpoint");
    assert_eq!(error.code, "no_previous_good");
    assert_unchanged(&engine, &before, "missing previous-good");

    let first = commit_one_feedback(&engine, &scope, &writes, &decide_rid(&scope, 1, 1), "f1", 0);
    let first_did = decision_id(&first);
    let good = engine
        .mark_previous_good(&scope, 200, persist_ok(&writes))
        .expect("mark good");
    assert_eq!(good.learning_updates, 1);
    assert_eq!(good.decision_epoch, 1);

    commit_one_feedback(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        "f2",
        300,
    );
    let after_learning = snapshot_value(&engine);
    assert_eq!(
        after_learning["partitions"][0][1]["learner"]["learning_updates"],
        2
    );
    assert_eq!(
        after_learning["partitions"][0][1]["previousGood"]["learningUpdates"], 1,
        "ordinary feedback must not overwrite the health-approved checkpoint"
    );

    // Restart from the actual serialized snapshot before rolling back.
    let restored = restore_engine(&config, &snapshot_bytes(&engine));
    assert_eq!(
        restored.inspect(&scope).expect("restored").learning_updates,
        2
    );
    let rolled_back = restored
        .rollback_previous_good(&scope, persist_ok(&writes))
        .expect("rollback");
    assert_eq!(rolled_back.learning_updates, 1);
    assert_eq!(rolled_back.decision_epoch, 2);
    assert!(rolled_back.state_revision > good.state_revision);

    let after_rollback = snapshot_value(&restored);
    assert_eq!(
        after_rollback["partitions"][0][1]["learner"]["learning_updates"],
        1
    );
    assert_eq!(
        after_rollback["partitions"][0][1]["previousGood"]["learningUpdates"],
        1
    );
    assert_eq!(
        after_rollback["partitions"][0][1]["records"]
            .as_object()
            .expect("records")
            .len(),
        0
    );
    assert_eq!(
        after_rollback["partitions"][0][1]["requests"]
            .as_object()
            .expect("requests")
            .len(),
        0
    );

    let stale = try_feedback(
        &restored,
        &scope,
        &writes,
        "late-old-feedback",
        500,
        feedback_method(&first_did, "a", -0.5, 400, "late-old-feedback"),
    );
    assert_eq!(error_code(stale), "stale_epoch_or_sequence");

    // Sequence numbers restart at one, but the epoch prevents identity reuse.
    let new_decision = decide(
        &restored,
        &scope,
        &writes,
        &decide_rid(&scope, 2, 1),
        600,
        one_action("a"),
    );
    let new_did = decision_id(&new_decision);
    assert!(new_did.starts_with("d-2-1-"));
    let before_new_feedback = snapshot_value(&restored);
    let before_values = &before_new_feedback["partitions"][0][1]["actionValues"];
    let before_stat = before_values
        .as_object()
        .expect("action values serialized as a keyed map")
        .values()
        .next()
        .expect("restored local value");
    assert_eq!(before_stat["lastDecisionEpoch"], 1);
    let before_risk = before_new_feedback["partitions"][0][1]["riskStats"]
        .as_object()
        .expect("risk stats map")
        .values()
        .next()
        .expect("restored risk stat")
        .clone();
    assert_eq!(before_risk["lastDecisionEpoch"], 1);
    let before_observations = before_stat["observations"].as_u64().unwrap();
    let before_mean = before_stat["meanReward"].as_f64().unwrap();
    let new_feedback = try_feedback(
        &restored,
        &scope,
        &writes,
        "f3",
        700,
        feedback_method(&new_did, "a", 0.25, 650, "f3"),
    )
    .expect("new epoch feedback");
    assert_eq!(new_feedback.state.learning_updates, 2);
    let after_new_feedback = snapshot_value(&restored);
    let after_stat = after_new_feedback["partitions"][0][1]["actionValues"]
        .as_object()
        .expect("action value map")
        .values()
        .next()
        .expect("updated local value");
    assert_eq!(after_stat["lastDecisionEpoch"], 2);
    assert_eq!(after_stat["lastDecisionSequence"], 1);
    assert_eq!(
        after_stat["observations"].as_u64().unwrap(),
        before_observations + 1
    );
    assert_ne!(after_stat["meanReward"].as_f64().unwrap(), before_mean);
    let after_risk = after_new_feedback["partitions"][0][1]["riskStats"]
        .as_object()
        .expect("risk stats map")
        .values()
        .next()
        .expect("updated risk stat");
    assert_eq!(after_risk["lastDecisionEpoch"], 2);
    assert_eq!(after_risk["lastDecisionSequence"], 1);
    assert_eq!(
        after_risk["observations"].as_u64().unwrap(),
        before_risk["observations"].as_u64().unwrap() + 1
    );
    assert_eq!(
        after_risk["lastObservedAtMs"].as_u64().unwrap(),
        before_risk["lastObservedAtMs"].as_u64().unwrap().max(650)
    );
    assert!(after_risk["effectiveObservations"].as_f64().unwrap() >= 1.0);
    assert_eq!(
        after_new_feedback["partitions"][0][1]["riskObservationUpdates"],
        before_new_feedback["partitions"][0][1]["riskObservationUpdates"]
            .as_u64()
            .unwrap()
            + 1
    );
}

#[test]
fn promote_validated_candidate_fences_old_epoch_and_persists_across_restart() {
    let config = config();
    let (engine, scope, writes) = setup(config.clone());
    let old = commit_one_feedback(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        "f-old",
        0,
    );
    let old_did = decision_id(&old);

    let wrong_dimensions =
        SharedLearnerV1::new(3, SharedLearnerConfigV1::default()).expect("3-feature learner");
    let before = snapshot_value(&engine);
    let mismatch = engine.promote_candidate(&scope, wrong_dimensions.clone(), persist_ok(&writes));
    assert_eq!(error_code(mismatch), "feature_mismatch");
    assert_unchanged(&engine, &before, "candidate feature mismatch");

    let mut candidate =
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).expect("candidate learner");
    for index in 0..3 {
        candidate
            .learn(&features(index), 0.4)
            .expect("candidate training step");
    }
    let promoted = engine
        .promote_candidate(&scope, candidate, persist_ok(&writes))
        .expect("promote");
    assert_eq!(promoted.learning_updates, 3);
    assert_eq!(promoted.decision_epoch, 2);

    let stale = try_feedback(
        &engine,
        &scope,
        &writes,
        "late-after-promote",
        200,
        feedback_method(&old_did, "a", 0.1, 100, "late-after-promote"),
    );
    assert_eq!(error_code(stale), "stale_epoch_or_sequence");

    let restored = restore_engine(&config, &snapshot_bytes(&engine));
    let evidence = restored.inspect(&scope).expect("restored promotion");
    assert_eq!(evidence, promoted);
    let decision = decide(
        &restored,
        &scope,
        &writes,
        &decide_rid(&scope, 2, 1),
        300,
        one_action("a"),
    );
    assert!(decision_id(&decision).starts_with("d-2-1-"));

    // Keep the wrong-dimension value used above visibly consumed in this test
    // only through a second rejected promotion after a restart.
    assert_eq!(
        error_code(restored.promote_candidate(&scope, wrong_dimensions, persist_ok(&writes))),
        "feature_mismatch"
    );
}

#[test]
fn promotion_provenance_is_per_scope_and_mark_good_uses_active_source() {
    let mut config = config();
    config.asset_identity = Some("aa".repeat(32));
    let (engine, scope_a, writes) = setup(config.clone());
    let scope_b = AdaptiveScopeV1::new("host-a", "partition-b").unwrap();
    engine
        .initialize_scope(&scope_b, persist_ok(&writes))
        .unwrap();
    let initial = snapshot_value(&engine);
    assert_eq!(initial["assetIdentity"], "aa".repeat(32));
    assert_eq!(
        initial["partitions"][0][1]["activeAsset"]["assetIdentity"],
        "aa".repeat(32)
    );

    let mut candidate_b = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    candidate_b.learn(&features(0), 0.2).unwrap();
    let asset_b = CandidateAssetV1 {
        asset_identity: Some("bb".repeat(32)),
        distribution_sha256: Some("bc".repeat(32)),
        manifest_canonical_sha256: Some("bd".repeat(32)),
        model_state_sha256: Some("be".repeat(32)),
        activated_at_ms: 123,
    };
    engine
        .promote_candidate_with_asset(&scope_a, candidate_b, asset_b, persist_ok(&writes))
        .unwrap();
    let mut candidate_c = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    candidate_c.learn(&features(1), 0.3).unwrap();
    let asset_c = CandidateAssetV1 {
        asset_identity: Some("cc".repeat(32)),
        distribution_sha256: Some("cd".repeat(32)),
        manifest_canonical_sha256: Some("ce".repeat(32)),
        model_state_sha256: Some("cf".repeat(32)),
        activated_at_ms: 124,
    };
    engine
        .promote_candidate_with_asset(&scope_b, candidate_c, asset_c, persist_ok(&writes))
        .unwrap();
    engine
        .mark_previous_good(&scope_a, 125, persist_ok(&writes))
        .unwrap();

    let snapshot = snapshot_value(&engine);
    assert_eq!(snapshot["assetIdentity"], "aa".repeat(32));
    let partitions = snapshot["partitions"].as_array().unwrap();
    let a = &partitions
        .iter()
        .find(|entry| entry[0]["partitionKey"] == "partition-a")
        .unwrap()[1];
    let b = &partitions
        .iter()
        .find(|entry| entry[0]["partitionKey"] == "partition-b")
        .unwrap()[1];
    assert_eq!(a["activeAsset"]["assetIdentity"], "bb".repeat(32));
    assert_eq!(a["activeAsset"]["distributionSha256"], "bc".repeat(32));
    assert_eq!(a["activeAsset"]["manifestCanonicalSha256"], "bd".repeat(32));
    assert_eq!(a["activeAsset"]["modelStateSha256"], "be".repeat(32));
    assert_eq!(a["previousGood"]["sourceAssetIdentity"], "bb".repeat(32));
    assert_eq!(
        a["previousGood"]["sourceDistributionSha256"],
        "bc".repeat(32)
    );
    assert_eq!(b["activeAsset"]["assetIdentity"], "cc".repeat(32));
    assert!(b["previousGood"].is_null());
    assert_eq!(a["adminRecords"].as_array().unwrap().len(), 2);

    let restored = restore_engine(&config, &snapshot_bytes(&engine));
    let evidence_a = restored.inspect(&scope_a).unwrap();
    let evidence_b = restored.inspect(&scope_b).unwrap();
    assert_eq!(
        evidence_a.active_asset_identity.as_deref(),
        Some("bb".repeat(32).as_str())
    );
    assert_eq!(
        evidence_b.active_asset_identity.as_deref(),
        Some("cc".repeat(32).as_str())
    );

    let mut only_b = config.clone();
    only_b.active_asset_identity = Some("bb".repeat(32));
    let mixed = AdaptiveRuntimeEngineV1::new(
        only_b,
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    let error = mixed.restore_json(&snapshot_bytes(&engine)).unwrap_err();
    assert_eq!(error.code, "active_asset_mismatch");
}

#[test]
fn rollback_restores_recovery_probe_and_drift_policy_without_decisions_clock() {
    let mut config = config();
    config.learning_enabled = false;
    let (engine, scope, writes) = setup(config.clone());
    for i in 0..6u64 {
        let decision = decide(
            &engine,
            &scope,
            &writes,
            &decide_rid(&scope, 1, i + 1),
            i * 30,
            one_action("a"),
        );
        let did = decision_id(&decision);
        try_feedback(
            &engine,
            &scope,
            &writes,
            &format!("policy-f{i}"),
            i * 30 + 10,
            feedback_method(
                &did,
                "a",
                if i < 4 { -0.5 } else { 0.5 },
                i * 30 + 10,
                &format!("policy-f{i}"),
            ),
        )
        .unwrap();
    }
    let marked = snapshot_value(&engine);
    let marked_p = &marked["partitions"][0][1];
    let recovery = marked_p["recoveryUntilDecision"].as_u64().unwrap();
    assert!(recovery > 0);
    let drift = marked_p["drift"].clone();
    let decisions_seen = marked_p["decisionsSeen"].as_u64().unwrap();
    let probe_window = marked_p["probeWindow"].as_u64().unwrap();
    assert_eq!(marked_p["probesInWindow"], 0);
    engine
        .mark_previous_good(&scope, 100, persist_ok(&writes))
        .unwrap();

    // Advance the monotonic decision clock and clear/replace policy state.
    // Decision 17 has non-positive scores and consumes an authorized probe;
    // that budget survives rollback as an external execution fact.
    for i in 6..17u64 {
        let decision = if i == 16 {
            let reply = engine
                .handle(
                    &scope,
                    &decide_rid(&scope, 1, i + 1),
                    AdaptiveMethodV1::Decide {
                        view: poor_one_action("a"),
                        probe_allowed: true,
                    },
                    i * 30,
                    persist_ok(&writes),
                )
                .unwrap();
            let AdaptiveReplyV1::Decision(decision) = reply else {
                panic!("decision")
            };
            assert_eq!(
                decision.decision_mode,
                "probe",
                "decision: {}",
                serde_json::to_string(&decision).unwrap()
            );
            assert_eq!(decision.policy.as_ref().unwrap().probes_in_window, 1);
            decision
        } else {
            decide(
                &engine,
                &scope,
                &writes,
                &decide_rid(&scope, 1, i + 1),
                i * 30,
                one_action("a"),
            )
        };
        let did = decision_id(&decision);
        try_feedback(
            &engine,
            &scope,
            &writes,
            &format!("policy-f{i}"),
            i * 30 + 10,
            feedback_method(&did, "a", -0.5, i * 30 + 10, &format!("policy-f{i}")),
        )
        .unwrap();
    }
    engine
        .rollback_previous_good_at(&scope, 200, persist_ok(&writes))
        .unwrap();
    let after = snapshot_value(&engine);
    let p = &after["partitions"][0][1];
    assert_eq!(p["recoveryUntilDecision"], recovery);
    assert_eq!(p["drift"], drift);
    assert_eq!(p["probeWindow"], probe_window);
    assert_eq!(
        p["probesInWindow"].as_u64().unwrap(),
        1,
        "rollback must not refund a probe consumed after the checkpoint"
    );
    assert_eq!(p["decisionsSeen"], decisions_seen + 11);
    assert_eq!(p["records"], json!({}));
    assert_eq!(p["requests"], json!({}));
    assert_eq!(p["lastRollbackPolicyRestored"], true);
}

#[test]
fn promotion_rejects_changed_optimizer_or_loss_contract() {
    let (engine, scope, writes) = setup(config());
    let before = snapshot_value(&engine);
    let adagrad = SharedLearnerConfigV1 {
        adagrad: true,
        ..SharedLearnerConfigV1::default()
    };
    let candidate = SharedLearnerV1::new(24, adagrad).unwrap();
    let error = engine
        .promote_candidate(&scope, candidate, persist_ok(&writes))
        .unwrap_err();
    assert_eq!(error.code, "learner_contract_mismatch");
    assert_unchanged(&engine, &before, "optimizer contract change");

    // Default test config uses Huber(1); a different delta proves loss
    // configuration, not merely variant, is part of the contract.
    let changed_loss = SharedLearnerConfigV1 {
        huber_delta: Some(2.0),
        ..SharedLearnerConfigV1::default()
    };
    let candidate = SharedLearnerV1::new(24, changed_loss).unwrap();
    let error = engine
        .promote_candidate(&scope, candidate, persist_ok(&writes))
        .unwrap_err();
    assert_eq!(error.code, "learner_contract_mismatch");
    assert_unchanged(&engine, &before, "loss contract change");
}

#[test]
fn legacy_checkpoint_without_policy_restores_by_safe_reset_not_empty_snapshot() {
    let config = config();
    let (engine, scope, writes) = setup(config.clone());
    let decision = commit_one_feedback(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        "f-policy",
        0,
    );
    engine
        .mark_previous_good(&scope, 100, persist_ok(&writes))
        .unwrap();
    // Construct a valid old checkpoint through JSON editing and the same
    // canonical digest representation used by the durable format.
    let mut old = snapshot_value(&engine);
    assert_eq!(
        old["checksumSha256"],
        Value::String(snapshot_checksum_for_test(&old)),
        "helper must match production checksum"
    );
    let old_p = &mut old["partitions"][0][1];
    old_p["previousGood"]
        .as_object_mut()
        .unwrap()
        .remove("policy");
    old_p["previousGood"]
        .as_object_mut()
        .unwrap()
        .remove("policyRestored");
    old_p.as_object_mut().unwrap().remove("riskStats");
    old_p.as_object_mut().unwrap().remove("actionSupport");
    old_p["riskObservationUpdates"] = json!(1);
    old_p["durableSha256"] = Value::String(String::new());
    let digest = sha256_hex(old_p);
    old["partitions"][0][1]["durableSha256"] = Value::String(digest);
    old.as_object_mut().unwrap().remove("checksumSha256");
    let checksum = snapshot_checksum_for_test(&old);
    old["checksumSha256"] = Value::String(checksum);

    let restored = restore_engine(&config, &serde_json::to_vec(&old).unwrap());
    let evidence = restored
        .rollback_previous_good_at(&scope, 200, persist_ok(&writes))
        .unwrap();
    assert_eq!(evidence.last_rollback_policy_restored, Some(false));
    let after = snapshot_value(&restored);
    let p = &after["partitions"][0][1];
    assert_eq!(p["lastRollbackPolicyRestored"], false);
    assert!(p["riskStats"].is_null());
    assert!(p["actionSupport"].is_null());
    assert!(p["riskObservationUpdates"].is_null());
    assert_eq!(p["records"], json!({}));
    assert_eq!(p["requests"], json!({}));
    assert!(p["decisionsSeen"].as_u64().unwrap() >= 1);
    let stale = try_feedback(
        &restored,
        &scope,
        &writes,
        "old-auth",
        300,
        feedback_method(&decision_id(&decision), "a", 0.0, 250, "old-auth"),
    );
    assert_eq!(error_code(stale), "stale_epoch_or_sequence");
}

#[test]
fn correlation_query_returns_record_and_defer_replay_is_idempotent() {
    let (engine, scope, writes) = setup(config());
    let decide_request = decide_rid(&scope, 1, 1);
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_request,
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let method = feedback_method(&did, "a", 0.5, 100, "feedback-1");
    try_feedback(&engine, &scope, &writes, "feedback-1", 120, method).expect("feedback");

    let query = match engine.handle(
        &scope,
        "query-correlation",
        AdaptiveMethodV1::Query {
            decision_id: None,
            request_id: Some("feedback-1".into()),
        },
        130,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Query(receipt)) => receipt,
        other => panic!("unexpected query: {other:?}"),
    };
    assert_eq!(query.status, "committed");
    assert_eq!(query.decision_id.as_deref(), Some(did.as_str()));
    assert_eq!(query.action_id.as_deref(), Some("a"));

    let before = snapshot_value(&engine);
    let defer_request = decide_rid(&scope, 1, 2);
    let deferred = decide(
        &engine,
        &scope,
        &writes,
        &defer_request,
        200,
        view("none", vec![candidate("blocked", 0, false)]),
    );
    assert!(deferred.decision_id.is_none());
    let after_defer = snapshot_value(&engine);
    let writes_before_replay = writes.get();
    let replay = decide(
        &engine,
        &scope,
        &writes,
        &defer_request,
        210,
        view("none", vec![candidate("blocked", 0, false)]),
    );
    assert_eq!(replay.decision_id, None);
    assert_eq!(replay.decision_mode, "defer");
    assert_eq!(replay.state, deferred.state);
    assert_eq!(writes.get(), writes_before_replay);
    assert_eq!(snapshot_value(&engine), after_defer);
    assert_ne!(before, after_defer);

    let defer_query = match engine.handle(
        &scope,
        "query-defer",
        AdaptiveMethodV1::Query {
            decision_id: None,
            request_id: Some(defer_request.clone()),
        },
        220,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Query(receipt)) => receipt,
        other => panic!("unexpected defer query: {other:?}"),
    };
    assert_eq!(defer_query.status, "deferred");
    assert_eq!(defer_query.decision_id, None);

    // A defer and the next selected decision share sequence 1 because a defer
    // consumes no identity. Correlation must not resolve to the later record.
    let next = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 3),
        230,
        one_action("a"),
    );
    assert!(decision_id(&next).starts_with("d-1-2-"));
    let defer_query = match engine.handle(
        &scope,
        "query-defer-after-next",
        AdaptiveMethodV1::Query {
            decision_id: None,
            request_id: Some(defer_request.clone()),
        },
        240,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Query(receipt)) => receipt,
        other => panic!("unexpected defer query: {other:?}"),
    };
    assert_eq!(defer_query.status, "deferred");
    assert_eq!(defer_query.action_id, None);
    assert_eq!(defer_query.decision_id, None);
}

#[test]
fn recovery_uses_heuristic_without_resetting_learner_and_advances_by_decision_steps() {
    let mut config = config();
    config.residual_heuristic = true;
    let (engine, scope, writes) = setup(config);

    // Drive the partition into recovery through the real feedback path, then
    // inspect the persisted state to obtain a deterministic endpoint.
    for i in 0..24u64 {
        let decision = decide(
            &engine,
            &scope,
            &writes,
            &decide_rid(&scope, 1, i + 1),
            i * 30,
            one_action("a"),
        );
        let Some(did) = decision.decision_id.clone() else {
            continue;
        };
        let action = decision.action_id.clone().expect("selected action");
        try_feedback(
            &engine,
            &scope,
            &writes,
            &format!("drift-f{i}"),
            i * 30 + 10,
            feedback_method(
                &did,
                &action,
                if i < 16 { 0.9 } else { -1.5 },
                i * 30 + 10,
                &format!("drift-f{i}"),
            ),
        )
        .expect("drift feedback");
    }
    let snapshot = snapshot_value(&engine);
    let p = &snapshot["partitions"][0][1];
    let until = p["recoveryUntilDecision"].as_u64().unwrap_or(0);
    assert!(
        until > 0,
        "negative surprise sequence should trigger recovery"
    );
    let updates = engine.inspect(&scope).expect("evidence").learning_updates;

    // Defer decisions consume decision steps but no sequence numbers. Recovery
    // must therefore end after 64 decision calls, not remain pinned by next_sequence.
    let mut now = 2_000;
    let mut first_new_sequence = None;
    for i in 0..70u64 {
        let receipt = decide(
            &engine,
            &scope,
            &writes,
            &decide_rid(&scope, 1, 25 + i),
            now,
            view("none", vec![candidate("blocked", 0, false)]),
        );
        now += 10;
        assert!(receipt.decision_id.is_none());
        let diagnostics =
            match engine.handle(&scope, "diag", AdaptiveMethodV1::Diagnostics, now, |_| {
                Ok(())
            }) {
                Ok(AdaptiveReplyV1::Diagnostics(v)) => v,
                _ => unreachable!(),
            };
        if i == 64 {
            first_new_sequence = Some(diagnostics["recoveryUntilDecision"].clone());
        }
    }
    assert!(first_new_sequence.is_some());
    let after = snapshot_value(&engine);
    assert_eq!(
        after["partitions"][0][1]["learner"]["learning_updates"],
        updates
    );
}

#[test]
fn recovery_requires_four_negative_outcomes_then_a_clear_positive() {
    let mut config = config();
    // Keep scores fixed so this tests the bounded recovery state machine, not
    // whether a particular learned vector happens to defer.
    config.learning_enabled = false;
    let (engine, scope, writes) = setup(config);

    fn step(
        engine: &AdaptiveRuntimeEngineV1,
        scope: &AdaptiveScopeV1,
        writes: &Cell<u64>,
        index: u64,
        reward: f64,
    ) {
        let decision = decide(
            engine,
            scope,
            writes,
            &decide_rid(scope, 1, index + 1),
            index * 30,
            one_action("a"),
        );
        let did = decision_id(&decision);
        try_feedback(
            engine,
            scope,
            writes,
            &format!("streak-f{index}"),
            index * 30 + 10,
            feedback_method(
                &did,
                "a",
                reward,
                index * 30 + 10,
                &format!("streak-f{index}"),
            ),
        )
        .expect("feedback");
    }
    fn until(engine: &AdaptiveRuntimeEngineV1) -> u64 {
        let snapshot = snapshot_value(engine);
        snapshot["partitions"][0][1]["recoveryUntilDecision"]
            .as_u64()
            .unwrap()
    }

    for i in 0..4 {
        step(&engine, &scope, &writes, i, -0.5);
        assert_eq!(
            until(&engine),
            0,
            "negative outcomes alone are not recovery"
        );
    }
    step(&engine, &scope, &writes, 4, 0.0);
    assert_eq!(until(&engine), 0, "a zero outcome is not a positive signal");
    step(&engine, &scope, &writes, 5, 0.5);
    assert!(
        until(&engine) > 0,
        "clear positive after four negatives opens recovery"
    );

    // A later positive without four immediately preceding negatives must not
    // extend the window indefinitely.
    let opened = until(&engine);
    step(&engine, &scope, &writes, 6, 0.5);
    assert_eq!(until(&engine), opened);
}

#[test]
fn expired_decide_replay_does_not_reauthorize_execution() {
    let (engine, scope, writes) = setup(config());
    let view = one_action("a");
    let expiring_request = decide_rid(&scope, 1, 1);
    let decision = decide(&engine, &scope, &writes, &expiring_request, 0, view.clone());
    let did = decision_id(&decision);

    // The replay itself runs lazy expiry before creating any new work only on
    // a fresh request. First advance logical time with a different request.
    decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        6_000,
        one_action("b"),
    );
    let before = snapshot_value(&engine);
    let replay = try_decide(&engine, &scope, &writes, &expiring_request, 6_100, view);
    assert_eq!(error_code(replay), "expired_decision");
    assert_unchanged(&engine, &before, "expired decide replay");
    assert_eq!(query(&engine, &scope, &did).status, "expired");
}

#[test]
fn partition_capacity_reclaim_does_not_move_another_partition_floor() {
    let mut config = config();
    config.max_records = 8;
    config.max_pending = 8;
    let (engine, scope_x, writes) = setup(config.clone());
    let scope_y = AdaptiveScopeV1::new("host-y", "partition-y").expect("scope Y");
    engine
        .initialize_scope(&scope_y, persist_ok(&writes))
        .unwrap();

    // Keep Y's first decision pending while X completes and reclaims many
    // records. Capacity and retained_floor are partition-local.
    let y_first = decide(
        &engine,
        &scope_y,
        &writes,
        &decide_rid(&scope_y, 1, 1),
        0,
        one_action("a"),
    );
    let y_id = decision_id(&y_first);
    for i in 0..16u64 {
        let id = format!("x-{i}");
        let decision = decide(
            &engine,
            &scope_x,
            &writes,
            &decide_rid(&scope_x, 1, i + 1),
            i * 30,
            one_action("a"),
        );
        let did = decision_id(&decision);
        try_feedback(
            &engine,
            &scope_x,
            &writes,
            &format!("{id}-f"),
            i * 30 + 5,
            feedback_method(&did, "a", 0.2, i * 30 + 5, &format!("{id}-f")),
        )
        .expect("X feedback");
    }
    let snapshot = snapshot_value(&engine);
    let partitions = snapshot["partitions"].as_array().unwrap();
    let x = partitions
        .iter()
        .find(|entry| entry[0]["partitionKey"] == "partition-a")
        .unwrap();
    let y = partitions
        .iter()
        .find(|entry| entry[0]["partitionKey"] == "partition-y")
        .unwrap();
    assert!(x[1]["retainedFloor"].as_u64().unwrap() > 1);
    assert_eq!(y[1]["retainedFloor"], 1);
    assert_eq!(y[1]["learner"]["learning_updates"], 0);
    assert_eq!(query(&engine, &scope_y, &y_id).status, "pending");

    let committed = try_feedback(
        &engine,
        &scope_y,
        &writes,
        "y-feedback",
        500,
        feedback_method(&y_id, "a", 0.4, 500, "y-feedback"),
    )
    .expect("Y's older pending decision remains redeemable");
    assert_eq!(committed.state.learning_updates, 1);
}

#[test]
fn cancel_is_durable_idempotent_and_blocks_late_learning() {
    let (engine, scope, writes) = setup(config());
    let first_request = decide_rid(&scope, 1, 1);
    let decision = decide(&engine, &scope, &writes, &first_request, 0, one_action("a"));
    let did = decision_id(&decision);

    let cancelled = match engine.handle(
        &scope,
        "cancel-1",
        AdaptiveMethodV1::Cancel {
            decision_id: did.clone(),
            action_id: "a".into(),
        },
        10,
        persist_ok(&writes),
    ) {
        Ok(AdaptiveReplyV1::Cancel(receipt)) => receipt,
        other => panic!("unexpected cancel reply: {other:?}"),
    };
    assert_eq!(cancelled.status, "cancelled");
    assert_eq!(cancelled.state.learning_updates, 0);

    // A repeated cancellation is idempotent and does not add a revision.
    let before = snapshot_value(&engine);
    let replay = match engine.handle(
        &scope,
        "cancel-1",
        AdaptiveMethodV1::Cancel {
            decision_id: did.clone(),
            action_id: "a".into(),
        },
        20,
        persist_ok(&writes),
    ) {
        Ok(AdaptiveReplyV1::Cancel(receipt)) => receipt,
        other => panic!("unexpected cancel replay: {other:?}"),
    };
    assert_eq!(replay.status, "already_cancelled");
    assert_unchanged(&engine, &before, "cancel replay");

    let late = try_feedback(
        &engine,
        &scope,
        &writes,
        "cancel-late-feedback",
        30,
        feedback_method(&did, "a", 0.9, 30, "cancel-late-feedback"),
    );
    assert_eq!(error_code(late), "decision_cancelled");
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 0);
    assert_eq!(query(&engine, &scope, &did).status, "cancelled");

    // Cancellation survives restart and still cannot be redeemed as execution.
    let bytes = snapshot_bytes(&engine);
    let restored = restore_engine(&config(), &bytes);
    assert_eq!(query(&restored, &scope, &did).status, "cancelled");
    let replay_decide = try_decide(
        &restored,
        &scope,
        &writes,
        &first_request,
        40,
        one_action("a"),
    );
    assert_eq!(error_code(replay_decide), "decision_cancelled");

    // Wrong action cannot cancel another action's authorization.
    let second = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 2),
        50,
        one_action("b"),
    );
    let second_id = decision_id(&second);
    let wrong = engine.handle(
        &scope,
        "cancel-wrong",
        AdaptiveMethodV1::Cancel {
            decision_id: second_id.clone(),
            action_id: "a".into(),
        },
        60,
        persist_ok(&writes),
    );
    assert_eq!(error_code(wrong), "decision_mismatch");
    assert_eq!(query(&engine, &scope, &second_id).status, "pending");
}

#[test]
fn restore_rejects_encoder_projection_and_configuration_substitution() {
    let original = config();
    let (engine, scope, _writes) = setup(original.clone());
    decide(
        &engine,
        &scope,
        &Cell::new(0),
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let bytes = snapshot_bytes(&engine);

    let mut unbound = original.clone();
    unbound.asset_identity = Some("ab".repeat(32));
    let error = restore_engine_result(&unbound, &bytes);
    assert_eq!(error.code, "state_identity_mismatch");

    let mut bound = original.clone();
    bound.asset_identity = Some("cd".repeat(32));
    let (bound_engine, _bound_scope, _) = setup(bound.clone());
    let bound_bytes = snapshot_bytes(&bound_engine);
    let mut substituted = bound.clone();
    substituted.asset_identity = Some("ef".repeat(32));
    assert_eq!(
        restore_engine_result(&substituted, &bound_bytes).code,
        "state_identity_mismatch"
    );

    // Explicit migration is limited to a fully validated None -> exact asset
    // transition and preserves the learning state and ledger.
    let (legacy_engine, legacy_scope, legacy_writes) = setup(original.clone());
    let legacy_decision = decide(
        &legacy_engine,
        &legacy_scope,
        &legacy_writes,
        &decide_rid(&legacy_scope, 1, 1),
        0,
        one_action("a"),
    );
    let legacy_did = decision_id(&legacy_decision);
    let legacy_feedback = try_feedback(
        &legacy_engine,
        &legacy_scope,
        &legacy_writes,
        "legacy-f1",
        1,
        feedback_method(&legacy_did, "a", 0.5, 1, "legacy-f1"),
    )
    .unwrap();
    let legacy_bytes = snapshot_bytes(&legacy_engine);
    let legacy_snapshot: AdaptiveRuntimeSnapshotV1 = serde_json::from_slice(&legacy_bytes).unwrap();
    let migrated = AdaptiveRuntimeEngineV1::new(
        bound.clone(),
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    migrated
        .restore_snapshot_migrating_asset(legacy_snapshot)
        .unwrap();
    assert_eq!(migrated.inspect(&legacy_scope).unwrap().learning_updates, 1);
    assert_eq!(
        query(&migrated, &legacy_scope, &legacy_did).status,
        "committed"
    );
    assert_eq!(
        migrated.inspect(&legacy_scope).unwrap().state_revision,
        legacy_feedback.state.state_revision
    );

    let mut different_asset = bound_engine.export_snapshot().unwrap();
    different_asset.asset_identity = Some("ef".repeat(32));
    assert!(
        bound_engine
            .restore_snapshot_migrating_asset(different_asset)
            .is_err()
    );

    let mut wrong_encoder = original.clone();
    wrong_encoder.encoder_id = "external-embedding".into();
    let error = restore_engine_result(&wrong_encoder, &bytes);
    assert_eq!(error.code, "state_identity_mismatch");

    let mut wrong_version = original.clone();
    wrong_version.encoder_version = "2".into();
    assert_eq!(
        restore_engine_result(&wrong_version, &bytes).code,
        "state_identity_mismatch"
    );

    let mut wrong_projection = original.clone();
    wrong_projection.projection_hash = "cd".repeat(32);
    assert_eq!(
        restore_engine_result(&wrong_projection, &bytes).code,
        "state_identity_mismatch"
    );

    let mut wrong_configuration = original;
    wrong_configuration.configuration_sha256 = "ef".repeat(32);
    assert_eq!(
        restore_engine_result(&wrong_configuration, &bytes).code,
        "state_identity_mismatch"
    );
}

fn restore_engine_result(config: &AdaptiveRuntimeConfigV1, bytes: &[u8]) -> AdaptiveError {
    engine(config)
        .restore_json(bytes)
        .expect_err("incompatible state must be rejected")
}

#[test]
fn failed_decide_persist_is_unknown_and_restart_reconciles_without_phantom_decision() {
    let config = config();
    let (engine, scope, _writes) = setup(config.clone());
    let before = snapshot_value(&engine);
    let failed_request = decide_rid(&scope, 1, 1);
    let result = engine.handle(
        &scope,
        &failed_request,
        AdaptiveMethodV1::Decide {
            view: one_action("a"),
            probe_allowed: false,
        },
        100,
        failing_persist("injected disk-full before rename"),
    );
    assert_eq!(error_code(result), "durable_commit_failed");
    assert_eq!(
        snapshot_value(&engine),
        before,
        "memory is not published before persist"
    );
    assert_eq!(
        error_code(engine.inspect(&scope)),
        "commit_unknown_restart_required"
    );

    let restored = restore_engine(&config, &serde_json::to_vec(&before).unwrap());
    assert_eq!(
        restored.inspect(&scope).expect("restored").state_revision,
        0
    );
    let query = match restored.handle(
        &scope,
        "query-failed-decide",
        AdaptiveMethodV1::Query {
            decision_id: None,
            request_id: Some(failed_request.clone()),
        },
        100,
        |_| Ok(()),
    ) {
        Ok(AdaptiveReplyV1::Query(receipt)) => receipt,
        other => panic!("unexpected query result: {other:?}"),
    };
    assert_eq!(query.status, "unknown");

    // The failed pre-commit request was not durable, so its stable request ID
    // may be attempted again after restart and creates exactly one decision.
    let writes = Cell::new(0);
    let decision = decide(
        &restored,
        &scope,
        &writes,
        &failed_request,
        100,
        one_action("a"),
    );
    assert!(decision.decision_id.is_some());
    assert_eq!(decision.state.state_revision, 1);
}

#[test]
fn after_persist_feedback_error_recovers_committed_update_and_retry_is_idempotent() {
    let config = config();
    let (engine, scope, writes) = setup(config.clone());
    let decision = decide(
        &engine,
        &scope,
        &writes,
        &decide_rid(&scope, 1, 1),
        0,
        one_action("a"),
    );
    let did = decision_id(&decision);
    let method = feedback_method(&did, "a", 0.5, 100, "f1");
    let store = shared_store();
    *store.lock().expect("store lock") = snapshot_bytes(&engine);

    let result = engine.handle(
        &scope,
        "f1",
        method.clone(),
        120,
        persist_to_store(&store, true),
    );
    assert_eq!(error_code(result), "durable_commit_failed");
    assert_eq!(
        engine
            .inspect(&scope)
            .expect_err("must require restart")
            .code,
        "commit_unknown_restart_required"
    );

    // The failed closure nevertheless made the prospective bytes durable.
    let restored = restore_engine(&config, &store.lock().expect("store lock").clone());
    let evidence = restored.inspect(&scope).expect("recovered evidence");
    assert_eq!(evidence.learning_updates, 1);
    assert_eq!(evidence.state_revision, 2);
    let writes_after_restore = Cell::new(0);
    let duplicate = try_feedback(&restored, &scope, &writes_after_restore, "f1", 130, method)
        .expect("same committed logical event replays idempotently");
    assert_eq!(duplicate.status, "learned");
    assert_eq!(duplicate.state, evidence);
    assert_eq!(writes_after_restore.get(), 0);
}

#[test]
fn failed_admin_commit_does_not_publish_checkpoint_or_allow_continued_stale_service() {
    let config = config();
    let (engine, scope, _writes) = setup(config.clone());
    let before = snapshot_value(&engine);
    let result =
        engine.mark_previous_good(&scope, 100, failing_persist("injected admin write failure"));
    assert_eq!(error_code(result), "durable_commit_failed");
    assert_eq!(snapshot_value(&engine), before);
    assert_eq!(
        error_code(engine.rollback_previous_good(&scope, |_| Ok(()))),
        "commit_unknown_restart_required"
    );

    let restored = restore_engine(&config, &serde_json::to_vec(&before).unwrap());
    assert_eq!(
        error_code(restored.rollback_previous_good(&scope, |_| Ok(()))),
        "no_previous_good"
    );
}
