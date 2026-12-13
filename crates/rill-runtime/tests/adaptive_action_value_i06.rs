//! Focused I06 local action-value ordering and out-of-order regressions.

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    adaptive_decide_request_id, routing_feature_schema_v4,
};

fn engine(mode: &str) -> AdaptiveRuntimeEngineV1 {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("i06-value".into(), hash, "routing-utility-v4".into());
    config.configuration_sha256 = "ab".repeat(32);
    config.residual_heuristic = true;
    config.value_mode = mode.into();
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    AdaptiveRuntimeEngineV1::new(config, learner).unwrap()
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "i06-value").unwrap()
}

fn features() -> Vec<f64> {
    let mut f = vec![0.0; 24];
    f[..12].copy_from_slice(&[0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9]);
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
    f
}

fn view() -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "s".into(),
        candidates: vec![AdaptiveCandidateV1 {
            id: "a".into(),
            allowed: true,
            features: features(),
        }],
    }
}

fn no_persist(_: &rill_runtime::AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    Ok(())
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    n: u64,
) -> rill_runtime::DecisionReceiptV1 {
    let rid = adaptive_decide_request_id(scope, 1, n).unwrap();
    match engine
        .handle(
            scope,
            &rid,
            AdaptiveMethodV1::Decide {
                view: view(),
                probe_allowed: false,
            },
            n * 10,
            no_persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::Decision(d) => d,
        other => panic!("{other:?}"),
    }
}

fn feedback(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    n: u64,
    did: &str,
    reward: f64,
) {
    let rid = format!("f-{n}");
    engine
        .handle(
            scope,
            &rid,
            AdaptiveMethodV1::Feedback {
                decision_id: did.into(),
                action_id: "a".into(),
                reward,
                outcome_time_ms: n * 10 + 5,
                outcome: AdaptiveOutcomeV1 {
                    quality: 0.5,
                    actual_cost: 0.1,
                    actual_latency: 0.1,
                    sla_timeout: false,
                },
                request_id: rid.clone(),
            },
            n * 10 + 10,
            no_persist,
        )
        .unwrap();
}

#[test]
fn late_older_feedback_cannot_overwrite_newer_local_recovery_value() {
    let engine = engine("actionEwma");
    let scope = scope();
    engine.initialize_scope(&scope, no_persist).unwrap();

    let first = decide(&engine, &scope, 1);
    let first_did = first.decision_id.expect("first selected");
    let second = decide(&engine, &scope, 2);
    let second_did = second.decision_id.expect("second selected");

    feedback(&engine, &scope, 2, &second_did, 0.9);
    let before_late = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let before_value = before_late["partitions"][0][1]["actionValues"].clone();

    feedback(&engine, &scope, 1, &first_did, -0.8);
    let after_late = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let after_value = &after_late["partitions"][0][1]["actionValues"];
    assert_eq!(
        &before_value, after_value,
        "old decision overwrote newer recovery value"
    );
}

#[test]
fn negative_local_value_defers_and_positive_feedback_reenables_exploit() {
    let runtime = engine("actionEwma");
    let scope = scope();
    runtime.initialize_scope(&scope, no_persist).unwrap();
    let decisions = (1..=4)
        .map(|n| {
            (
                n,
                decide(&runtime, &scope, n).decision_id.expect("selected"),
            )
        })
        .collect::<Vec<_>>();
    for (n, did) in decisions {
        feedback(&runtime, &scope, n, &did, -0.8);
    }
    let deferred = decide(&runtime, &scope, 5);
    assert!(deferred.decision_id.is_none());
    assert_eq!(deferred.decision_mode, "defer");

    // Commit a positive outcome for an already-issued pending decision. Use a
    // fresh scope to keep this mechanism assertion independent of TTL/defer
    // sequence behavior in the negative streak above.
    let positive = engine("actionEwma");
    let other = AdaptiveScopeV1::new("host", "i06-positive").unwrap();
    positive.initialize_scope(&other, no_persist).unwrap();
    let selected = decide(&positive, &other, 1);
    let did = selected.decision_id.unwrap();
    feedback(&positive, &other, 1, &did, 0.9);
    let next = decide(&positive, &other, 2);
    assert_eq!(next.action_id.as_deref(), Some("a"));
    assert_eq!(next.decision_mode, "exploit");
}

#[test]
fn invalid_value_mode_fails_closed() {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("i06-value".into(), hash, "routing-utility-v4".into());
    config.value_mode = "unbounded".into();
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    assert!(AdaptiveRuntimeEngineV1::new(config, learner).is_err());
}
