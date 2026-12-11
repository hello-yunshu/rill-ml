//! Public-API contract tests for the adaptive decision/feedback ledger.
//!
//! Logical clocks are supplied by the test; no wall-clock sleeps are used.

use std::cell::Cell;
use std::time::Instant;

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveError, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveRuntimeSnapshotV1, AdaptiveScopeV1,
    AdaptiveViewV1, DecisionReceiptV1, QueryReceiptV1, routing_feature_schema_v4,
    validate_v4_features,
};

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
    let decision = decide(&engine, &scope, &writes, "decide-1", 0, one_action("a"));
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
    let duplicate = try_feedback(&engine, &scope, &writes, "feedback-2", 200, feedback)
        .expect("identical duplicate is idempotent");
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
    let decision = decide(&engine, &scope, &writes, "decide-1", 0, one_action("a"));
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
    let decision = decide(&engine, &scope, &writes, "decide-1", 0, one_action("a"));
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

    let decision_a = decide(&engine, &scope, &writes, "decide-a", 0, view_a);
    let decision_b = decide(&engine, &scope, &writes, "decide-b", 100, view_b);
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
    config.ttl_ms = 1_000;
    let (engine, scope, writes) = setup(config);
    let decision = decide(&engine, &scope, &writes, "decide-1", 0, one_action("a"));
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
    assert_unchanged(&engine, &before_late, "late feedback rejection");
    assert_eq!(engine.inspect(&scope).expect("inspect").learning_updates, 0);

    // A subsequent decision performs pending reclamation before reserving a
    // new sequence; the old receipt is then visibly expired.
    let replacement = decide(&engine, &scope, &writes, "decide-2", 1_001, one_action("a"));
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
    let decision = decide(&engine, &scope, &writes, "decide-1", 100, one_action("a"));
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
    let decision = decide(&engine, &scope, &writes, "decide-1", 100, one_action("a"));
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
    let decision = decide(&runtime, &scope, &writes, "decide-1", 0, one_action("a"));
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
    let old = decide(&engine, &scope, &writes, "decide-old", 0, one_action("a"));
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

    let new = decide(&engine, &scope, &writes, "decide-new", 300, one_action("a"));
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
    let deferred = decide(&engine, &scope, &writes, "decide-defer", 0, view);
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
        "decide-allowed",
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

    let first = decide(&engine, &scope, &writes, "decide-a", 0, one_action("a"));
    let second = decide(&engine, &scope, &writes, "decide-b", 100, one_action("a"));
    let third = decide(&engine, &scope, &writes, "decide-c", 200, one_action("a"));
    let first_id = decision_id(&first);
    let second_id = decision_id(&second);
    let third_id = decision_id(&third);

    let before_full = snapshot_value(&engine);
    let rejected = try_decide(&engine, &scope, &writes, "decide-d", 300, one_action("a"));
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

    let fourth = decide(&engine, &scope, &writes, "decide-d", 500, one_action("a"));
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
        let request = format!("decide-{index}");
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
    let third = decide(&engine, &scope, &writes, "decide-2", 300, one_action("a"));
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
    decide(&engine, &scope_x, &writes, "x-decide-1", 0, one_action("a"));
    let x2 = decide(
        &engine,
        &scope_x,
        &writes,
        "x-decide-2",
        100,
        one_action("a"),
    );
    let y1 = decide(
        &engine,
        &scope_y,
        &writes,
        "y-decide-1",
        200,
        one_action("a"),
    );
    let x2_id = decision_id(&x2);
    let y1_id = decision_id(&y1);
    assert!(x2_id.starts_with("d-1-2-"));
    assert!(y1_id.starts_with("d-1-1-"));
    assert_ne!(x2_id, y1_id);
    assert_ne!(x2_id.split('-').last(), y1_id.split('-').last());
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
        let request = format!("decide-{index}");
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
