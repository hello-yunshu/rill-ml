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

fn decide_with_permit(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    n: u64,
    probe_allowed: bool,
) -> rill_runtime::DecisionReceiptV1 {
    let rid = adaptive_decide_request_id(scope, 1, n).unwrap();
    match engine
        .handle(
            scope,
            &rid,
            AdaptiveMethodV1::Decide {
                view: view(),
                probe_allowed,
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

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    n: u64,
) -> rill_runtime::DecisionReceiptV1 {
    decide_with_permit(engine, scope, n, false)
}

fn feedback(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    n: u64,
    did: &str,
    reward: f64,
) -> rill_runtime::FeedbackReceiptV1 {
    let rid = format!("f-{n}");
    match engine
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
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => receipt,
        other => panic!("{other:?}"),
    }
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
    let before_risk = &before_late["partitions"][0][1]["riskStats"];
    let after_risk = &after_late["partitions"][0][1]["riskStats"];
    let before_key = before_risk.as_object().unwrap().keys().next().unwrap();
    let before_stat = &before_risk[before_key];
    let after_stat = &after_risk[before_key];
    assert_eq!(
        before_stat["latencyErrorEwma"],
        after_stat["latencyErrorEwma"]
    );
    assert_eq!(before_stat["costErrorEwma"], after_stat["costErrorEwma"]);
    assert_eq!(
        before_stat["timeoutRateEwma"],
        after_stat["timeoutRateEwma"]
    );
    assert_eq!(
        after_stat["observations"].as_u64().unwrap(),
        before_stat["observations"].as_u64().unwrap() + 1
    );
    assert_eq!(
        after_stat["support"].as_u64().unwrap(),
        before_stat["support"].as_u64().unwrap() + 1
    );
    assert_eq!(
        after_late["partitions"][0][1]["recoveryUntilDecision"],
        before_late["partitions"][0][1]["recoveryUntilDecision"],
        "late old feedback must not open or extend the recovery window"
    );
    assert_eq!(
        after_late["partitions"][0][1]["drift"], before_late["partitions"][0][1]["drift"],
        "late old feedback must not advance PageHinkley"
    );
    assert_eq!(
        after_late["partitions"][0][1]["learner"]["learning_updates"],
        before_late["partitions"][0][1]["learner"]["learning_updates"]
            .as_u64()
            .unwrap_or_else(|| panic!(
                "learner snapshot: {}",
                serde_json::to_string_pretty(&before_late["partitions"][0][1]["learner"]).unwrap()
            ))
            + 1,
        "long-term shared learner still records the legitimate late observation"
    );
}

#[test]
fn same_partition_defer_probe_positive_feedback_and_exploit_recovery() {
    let runtime = engine("actionEwma");
    let scope = scope();
    runtime.initialize_scope(&scope, no_persist).unwrap();
    let initial = decide(&runtime, &scope, 1);
    assert_eq!(initial.decision_mode, "exploit");

    // Four negative observations make the observed action non-positive.
    let decisions = (2..=5)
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
    let deferred = decide(&runtime, &scope, 6);
    assert!(deferred.decision_id.is_none());
    assert_eq!(deferred.decision_mode, "defer");
    let negative = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    let p = &negative["partitions"][0][1];
    let learning_updates = p["learner"]["learning_updates"].as_u64().unwrap();
    let action_observations = p["actionValues"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()["observations"]
        .as_u64()
        .unwrap();
    assert!(learning_updates >= 4);
    assert!(action_observations >= 4);

    // Advance the same partition to the next fixed probe boundary. Deferred
    // steps count toward the decision clock but consume no sequence/budget.
    for n in 7..=16 {
        let deferred = decide(&runtime, &scope, n);
        assert_eq!(deferred.decision_mode, "defer");
    }
    let probe = decide_with_permit(&runtime, &scope, 17, true);
    assert_eq!(probe.decision_mode, "probe", "{probe:?}");
    let did = probe.decision_id.expect("authorized probe decision");
    feedback(&runtime, &scope, 17, &did, 0.9);
    let recovered = decide(&runtime, &scope, 18);
    assert_eq!(recovered.action_id.as_deref(), Some("a"));
    assert_eq!(recovered.decision_mode, "exploit");

    let after = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    let after_p = &after["partitions"][0][1];
    assert_eq!(after_p["epoch"], p["epoch"]);
    assert_eq!(
        after_p["learner"]["learning_updates"].as_u64().unwrap(),
        learning_updates + 1
    );
    assert_eq!(
        after_p["actionValues"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap()["observations"]
            .as_u64()
            .unwrap(),
        action_observations + 1
    );
    assert!(after_p["recoveryUntilDecision"].as_u64().unwrap() > 0);
}

#[test]
fn temporal_profiles_are_bounded_and_evaluation_default_is_unchanged() {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let new_config = || {
        AdaptiveRuntimeConfigV1::new("i06-time".into(), hash.clone(), "routing-utility-v4".into())
    };
    let config = new_config();
    assert_eq!(config.temporal_profile, "evaluationV6");
    assert_eq!(config.risk_half_life_ms, 1_600);
    assert_eq!(config.stale_after_ms, 1_600);
    assert_eq!(config.late_feedback_boost, 1.5);

    let mut agent = new_config();
    agent.temporal_profile = "agentToolCallsV1".into();
    agent.risk_half_life_ms = 60_000;
    agent.stale_after_ms = 300_000;
    agent.late_feedback_boost = 1.0;
    agent.ttl_ms = 300_000;
    assert!(
        AdaptiveRuntimeEngineV1::new(
            agent,
            SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap()
        )
        .is_ok()
    );

    let mut long_running = new_config();
    long_running.temporal_profile = "longRunningTasksV1".into();
    long_running.risk_half_life_ms = 900_000;
    long_running.stale_after_ms = 3_600_000;
    long_running.late_feedback_boost = 1.0;
    long_running.ttl_ms = 3_600_000;
    assert!(
        AdaptiveRuntimeEngineV1::new(
            long_running,
            SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap()
        )
        .is_ok()
    );

    for mutate in [
        (&|c: &mut AdaptiveRuntimeConfigV1| c.risk_half_life_ms = 0) as &dyn Fn(&mut _),
        (&|c: &mut AdaptiveRuntimeConfigV1| c.stale_after_ms = 604_800_001),
        (&|c: &mut AdaptiveRuntimeConfigV1| c.late_feedback_boost = 2.1),
        (&|c: &mut AdaptiveRuntimeConfigV1| c.temporal_profile = "unbounded".into()),
        (&|c: &mut AdaptiveRuntimeConfigV1| c.risk_half_life_ms = 2_000),
        (&|c: &mut AdaptiveRuntimeConfigV1| {
            c.temporal_profile = "agentToolCallsV1".into();
            c.risk_half_life_ms = 60_000;
            c.stale_after_ms = 300_000;
            c.late_feedback_boost = 1.0;
            c.ttl_ms = 5_000;
        }),
    ] {
        let mut invalid = new_config();
        mutate(&mut invalid);
        assert!(
            AdaptiveRuntimeEngineV1::new(
                invalid,
                SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap()
            )
            .is_err()
        );
    }
}

#[test]
fn zero_shared_weight_is_accepted_without_false_learned_receipt() {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("i06-zero-weight".into(), hash, "routing-utility-v4".into());
    config.configuration_sha256 = "ab".repeat(32);
    config.residual_heuristic = true;
    config.value_mode = "actionEwma".into();
    config.temporal_profile = "customV1".into();
    config.risk_half_life_ms = 1;
    config.stale_after_ms = 1_600;
    // The helper delivers 5 ms after the outcome, so this takes the late-feedback
    // branch whose configured boost is zero.
    // Deliberately zero in every branch: recovery boost must not accidentally
    // turn this into a shared-model update.
    config.late_feedback_boost = 0.0;
    let engine = AdaptiveRuntimeEngineV1::new(
        config.clone(),
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    let scope = scope();
    engine.initialize_scope(&scope, no_persist).unwrap();
    let decision = decide(&engine, &scope, 1);
    let did = decision.decision_id.unwrap();
    let before = engine.inspect(&scope).unwrap();

    let receipt = feedback(&engine, &scope, 1, &did, 0.9);
    assert_eq!(receipt.status, "accepted_no_update");
    assert_eq!(receipt.observation_status, "committed");
    assert_eq!(receipt.state.learning_updates, before.learning_updates);
    let after = engine.inspect(&scope).unwrap();
    assert_eq!(after.learning_updates, before.learning_updates);
    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let p = &snapshot["partitions"][0][1];
    assert_eq!(p["learner"]["learning_updates"], 0);
    assert!(p["riskObservationUpdates"].as_u64().unwrap() >= 1);
    assert_eq!(p["actionValues"].as_object().unwrap().len(), 1);
    assert_eq!(
        p["records"].as_object().unwrap().values().next().unwrap()["learningUpdate"],
        false
    );
    assert_eq!(
        p["records"].as_object().unwrap().values().next().unwrap()["riskUpdate"],
        true
    );
    assert_eq!(
        p["records"].as_object().unwrap().values().next().unwrap()["localValueUpdate"],
        true
    );

    let query = match engine
        .handle(
            &scope,
            "q1",
            AdaptiveMethodV1::Query {
                decision_id: Some(did.clone()),
                request_id: None,
            },
            30,
            no_persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::Query(q) => q,
        other => panic!("{other:?}"),
    };
    let observation = query.observation.unwrap();
    assert!(!observation.learning_update);
    assert!(observation.risk_update);
    assert!(observation.local_value_update);

    // Identical replay returns the stored semantic status and does not add
    // another observation, risk count, local sample or revision.
    let before_replay = engine.inspect(&scope).unwrap();
    let replay = feedback(&engine, &scope, 1, &did, 0.9);
    assert_eq!(replay.status, "accepted_no_update");
    assert_eq!(replay.state, before_replay);
    assert_eq!(engine.inspect(&scope).unwrap(), before_replay);

    let snapshot = engine.export_snapshot().unwrap();
    let restored = AdaptiveRuntimeEngineV1::new(
        config,
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    restored.restore_snapshot(snapshot).unwrap();
    let restored_replay = feedback(&restored, &scope, 1, &did, 0.9);
    assert_eq!(restored_replay.status, "accepted_no_update");
    assert_eq!(restored_replay.state, before_replay);
    assert_eq!(restored.inspect(&scope).unwrap(), before_replay);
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
