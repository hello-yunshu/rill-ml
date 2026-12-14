//! Focused S1 strongRecovery parity regressions.
//!
//! These exercise the real policy/ledger path. The Python process-level harness
//! in `tools/v83_recovery_parity.py` compares complete action/mode trajectories.

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    DecisionReceiptV1, adaptive_decide_request_id, routing_feature_schema_v4,
};
use serde_json::{Value, json};

fn config(contextual: bool) -> AdaptiveRuntimeConfigV1 {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("s1-recovery".into(), hash, "routing-utility-v4".into());
    config.configuration_sha256 = "ab".repeat(32);
    config.value_mode = "strongRecovery".into();
    config.intelligence = Some(json!({"recoveryContext": contextual}));
    config.residual_heuristic = true;
    config.ttl_ms = 5_000;
    config
}

fn engine(contextual: bool) -> AdaptiveRuntimeEngineV1 {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    let engine = AdaptiveRuntimeEngineV1::new(config(contextual), learner).unwrap();
    engine.initialize_scope(&scope(), |_| Ok(())).unwrap();
    engine
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "s1-recovery").unwrap()
}

fn refresh(f: &mut [f64]) {
    let (d, q, _, _, t, cw, lw) = (f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
    let (a, s, c, l, r) = (f[7], f[8], f[9], f[10], f[11]);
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

fn features(variant: usize) -> Vec<f64> {
    let contexts = [
        [0.30, 0.80, 1.0, 1.0, 0.30, 0.20, 0.20],
        [0.72, 0.80, 1.0, 1.0, 0.76, 0.20, 0.20],
        [0.72, 0.80, 1.0, 1.0, 0.24, 0.20, 0.20],
        [0.28, 0.80, 1.0, 1.0, 0.74, 0.20, 0.20],
    ];
    let mut f = vec![0.0; 24];
    f[..7].copy_from_slice(&contexts[variant % contexts.len()]);
    f[7..12].copy_from_slice(&[0.80, 0.50, 0.20, 0.20, 0.90]);
    refresh(&mut f);
    f
}

fn view(ids: &[&str], disallowed: &[&str], variant: usize) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "s1-scenario".into(),
        candidates: ids
            .iter()
            .map(|id| AdaptiveCandidateV1 {
                id: (*id).into(),
                allowed: !disallowed.contains(id),
                features: features(variant),
            })
            .collect(),
    }
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    sequence: u64,
    now: u64,
    ids: &[&str],
    probe: bool,
) -> DecisionReceiptV1 {
    decide_view(engine, sequence, now, view(ids, &[], 0), probe)
}

fn decide_view(
    engine: &AdaptiveRuntimeEngineV1,
    sequence: u64,
    now: u64,
    view: AdaptiveViewV1,
    probe: bool,
) -> DecisionReceiptV1 {
    let rid = adaptive_decide_request_id(&scope(), 1, sequence).unwrap();
    match engine
        .handle(
            &scope(),
            &rid,
            AdaptiveMethodV1::Decide {
                view,
                probe_allowed: probe,
            },
            now,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Decision(receipt) => receipt,
        other => panic!("unexpected decide reply: {other:?}"),
    }
}

fn feedback(
    engine: &AdaptiveRuntimeEngineV1,
    n: u64,
    decision: &DecisionReceiptV1,
    reward: f64,
    outcome_time: u64,
    received: u64,
    timeout: bool,
) {
    let did = decision.decision_id.as_deref().expect("selected decision");
    let aid = decision.action_id.as_deref().expect("selected action");
    let rid = format!("s1-feedback-{n}");
    match engine
        .handle(
            &scope(),
            &rid,
            AdaptiveMethodV1::Feedback {
                decision_id: did.into(),
                action_id: aid.into(),
                reward,
                outcome_time_ms: outcome_time,
                outcome: AdaptiveOutcomeV1 {
                    quality: 0.8,
                    actual_cost: 0.2,
                    actual_latency: if timeout { 1.4 } else { 0.2 },
                    sla_timeout: timeout,
                },
                request_id: rid.clone(),
            },
            received,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => {
            assert_eq!(receipt.observation_status, "committed");
        }
        other => panic!("unexpected feedback reply: {other:?}"),
    }
}

fn snapshot(engine: &AdaptiveRuntimeEngineV1) -> Value {
    serde_json::to_value(engine.export_snapshot().unwrap()).unwrap()
}

fn partition(engine: &AdaptiveRuntimeEngineV1) -> Value {
    snapshot(engine)["partitions"][0][1].clone()
}

#[test]
fn exact_ties_use_python_id_order_for_exploit_and_probe() {
    let engine = engine(false);
    let first = decide(&engine, 1, 0, &["c", "a", "b"], true);
    assert_eq!(first.action_id.as_deref(), Some("a"));
    assert_eq!(first.decision_mode, "probe");

    let second = decide(&engine, 2, 100, &["c", "a", "b"], false);
    assert_eq!(second.action_id.as_deref(), Some("c"));
    assert_eq!(second.decision_mode, "exploit");
}

#[test]
fn missing_feedback_still_updates_selection_recency() {
    let engine = engine(false);
    let first = decide(&engine, 1, 0, &["a", "b"], true);
    assert_eq!(first.action_id.as_deref(), Some("a"));
    // No feedback for a: Python still sets last[a] at selection time.

    let second = decide(&engine, 2, 1_600, &["a", "b"], true);
    assert_eq!(second.action_id.as_deref(), Some("b"));
    assert_eq!(second.decision_mode, "probe");
    let third = decide(&engine, 3, 3_200, &["a", "b"], true);
    assert_eq!(third.action_id.as_deref(), Some("a"));
    let fourth = decide(&engine, 4, 4_800, &["a", "b"], true);
    assert_eq!(fourth.action_id.as_deref(), Some("b"));

    let p = partition(&engine);
    assert_eq!(p["recoveryLastSeen"]["a\\u0"], 3_200);
    assert_eq!(p["recoveryLastSeen"]["b\\u0"], 4_800);
    assert_eq!(p["actionValues"].as_object().map_or(0, |m| m.len()), 0);
}

#[test]
fn late_older_feedback_follows_python_delivery_order_ewma() {
    let engine = engine(false);
    let first = decide(&engine, 1, 0, &["a"], false);
    let second = decide(&engine, 2, 100, &["a"], false);
    let third = decide(&engine, 3, 200, &["a"], false);
    // Deliver newest-to-oldest. Python has no decision-order high-water guard;
    // strongRecovery must apply all three in arrival order.
    feedback(&engine, 3, &third, 0.2, 300, 300, false);
    feedback(&engine, 2, &second, -0.6, 900, 900, false);
    feedback(&engine, 1, &first, 0.8, 1_000, 1_000, false);

    let p = partition(&engine);
    let a = &p["actionValues"]["a\\u0"];
    // Delivery order is 0.2, -0.6, 0.8. Both later arrivals are within one
    // half-life of the preceding delivery, so alpha=.20 at each step.
    let expected = 0.2;
    let expected = (1.0 - 0.2) * expected + 0.2 * -0.6;
    let expected = (1.0 - 0.2) * expected + 0.2 * 0.8;
    assert!((a["meanReward"].as_f64().unwrap() - expected).abs() < 1e-12);
    assert_eq!(a["lastObservedAtMs"], 1_000);
    assert_eq!(a["lastDecisionSequence"], 1);
}

#[test]
fn context_keys_and_recovery_recency_survive_snapshot_restore() {
    let engine = engine(true);
    let mut first_view = view(&["a", "b"], &[], 0);
    first_view.scenario_id = "context-0".into();
    let first = decide_view(&engine, 1, 0, first_view, true);
    assert_eq!(first.action_id.as_deref(), Some("a"));

    let mut second_view = view(&["a", "b"], &[], 1);
    second_view.scenario_id = "context-1".into();
    let second = decide_view(&engine, 2, 1_600, second_view, true);
    assert_eq!(second.action_id.as_deref(), Some("a"));
    feedback(&engine, 1, &first, 0.4, 100, 100, false);
    feedback(&engine, 2, &second, -0.2, 1_700, 1_700, false);

    let before = partition(&engine);
    let snapshot = engine.export_snapshot().unwrap();
    engine.restore_snapshot(snapshot).unwrap();
    let after = partition(&engine);
    assert_eq!(before["recoveryLastSeen"], after["recoveryLastSeen"]);
    assert!(after["recoveryLastSeen"].get("a\\u0").is_some());
    assert_eq!(after["recoveryLastSeen"]["a\\u3"], 1_600);
}

#[test]
fn recovery_probe_cannot_bypass_existing_hard_risk_block() {
    let engine = engine(false);
    // Repeated observed timeouts reach the existing hard-block threshold.
    for (n, now) in [(1u64, 0u64), (2, 100), (3, 200)] {
        let decision = decide(&engine, n, now, &["a"], false);
        if decision.decision_id.is_some() {
            feedback(&engine, n, &decision, 0.4, now + 10, now + 10, true);
        }
    }
    let blocked = decide(&engine, 4, 300, &["a"], true);
    assert_eq!(blocked.action_id, None);
    assert_eq!(blocked.decision_mode, "defer");

    let fallback = decide(&engine, 5, 400, &["a", "b"], true);
    assert_eq!(fallback.action_id.as_deref(), Some("b"));
    assert_eq!(fallback.decision_mode, "probe");
    let p = partition(&engine);
    assert!(p["riskStats"]["a\\u0"]["timeoutRateEwma"].as_f64().unwrap() > 0.99);
}
