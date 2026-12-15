//! I01/I02 request identity and bounded anti-replay regressions.

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    adaptive_decide_request_id, routing_feature_schema_v4,
};

fn config() -> AdaptiveRuntimeConfigV1 {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("i01-i02-test".into(), hash, "routing-utility-v4".into());
    config.configuration_sha256 = "cd".repeat(32);
    config.residual_heuristic = true;
    config.ttl_ms = 60_000;
    config
}

fn engine(config: AdaptiveRuntimeConfigV1) -> AdaptiveRuntimeEngineV1 {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    AdaptiveRuntimeEngineV1::new(config, learner).unwrap()
}

fn scope(partition: &str) -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", partition).unwrap()
}

fn features() -> Vec<f64> {
    let mut f = vec![
        0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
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
    f
}

fn view(allowed: bool) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "same-scenario".into(),
        candidates: vec![AdaptiveCandidateV1 {
            id: "same-action".into(),
            allowed,
            features: features(),
        }],
    }
}

fn no_persist(_: &rill_runtime::AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    Ok(())
}

fn decide_request_id(scope: &AdaptiveScopeV1, sequence: u64) -> String {
    adaptive_decide_request_id(scope, 1, sequence).unwrap()
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    request_id: &str,
) -> rill_runtime::DecisionReceiptV1 {
    let structured;
    let request_id = if request_id.starts_with("r-1-") && request_id.split('-').count() == 3 {
        let sequence = request_id.rsplit('-').next().unwrap().parse().unwrap();
        structured = decide_request_id(scope, sequence);
        &structured
    } else {
        request_id
    };
    let reply = engine
        .handle(
            scope,
            request_id,
            AdaptiveMethodV1::Decide {
                view: view(true),
                probe_allowed: false,
            },
            0,
            no_persist,
        )
        .unwrap();
    match reply {
        AdaptiveReplyV1::Decision(receipt) => receipt,
        other => panic!("unexpected reply: {other:?}"),
    }
}

fn feedback(decision_id: &str, request_id: &str) -> AdaptiveMethodV1 {
    AdaptiveMethodV1::Feedback {
        decision_id: decision_id.into(),
        action_id: "same-action".into(),
        reward: 0.8,
        outcome_time_ms: 5,
        outcome: AdaptiveOutcomeV1 {
            quality: 0.9,
            actual_cost: 0.2,
            actual_latency: 0.2,
            sla_timeout: false,
        },
        request_id: request_id.into(),
    }
}

fn decision_id(receipt: &rill_runtime::DecisionReceiptV1) -> String {
    receipt.decision_id.clone().expect("selected decision")
}

#[test]
fn i01_feedback_request_cannot_confirm_a_different_decision() {
    let runtime = engine(config());
    let partition = scope("i01");
    runtime.initialize_scope(&partition, no_persist).unwrap();
    let first = decision_id(&decide(&runtime, &partition, "r-1-1"));
    let second = decision_id(&decide(&runtime, &partition, "r-1-2"));

    let committed = runtime
        .handle(&partition, "f-1", feedback(&first, "f-1"), 10, no_persist)
        .unwrap();
    match committed {
        AdaptiveReplyV1::Feedback(receipt) => {
            assert_eq!(receipt.status, "learned");
            assert_eq!(receipt.decision_id, first);
        }
        _ => unreachable!(),
    }
    let before_attack = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();

    // Same action/reward/outcome/completion time as decision one, but the
    // original feedback request ID is cross-reused against decision two.
    let attack = runtime.handle(&partition, "f-1", feedback(&second, "f-1"), 11, no_persist);
    let error = attack.expect_err("cross-decision replay must be rejected");
    assert!(
        matches!(
            error.code,
            "decision_request_mismatch" | "conflicting_request"
        ),
        "unexpected error: {error:?}"
    );
    let after_attack = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    assert_eq!(before_attack, after_attack, "failed replay mutated state");

    // The correct decision remains pending and unlearned.
    let query = runtime
        .handle(
            &partition,
            "q-2",
            AdaptiveMethodV1::Query {
                decision_id: Some(second.clone()),
                request_id: None,
            },
            12,
            no_persist,
        )
        .unwrap();
    match query {
        AdaptiveReplyV1::Query(receipt) => {
            assert_eq!(receipt.status, "pending");
            assert!(receipt.observation.is_none());
        }
        _ => unreachable!(),
    }

    // A legitimate stable retry remains idempotent, including a later receive
    // time; outcome completion time is not overwritten by receive time.
    let retry = runtime
        .handle(&partition, "f-1", feedback(&first, "f-1"), 99, no_persist)
        .unwrap();
    match retry {
        AdaptiveReplyV1::Feedback(receipt) => {
            assert_eq!(receipt.status, "learned");
            assert_eq!(receipt.decision_id, first);
            assert_eq!(receipt.state.learning_updates, 1);
        }
        _ => unreachable!(),
    }
}

#[test]
fn i01_evicted_feedback_index_cannot_release_request_id_for_another_decision() {
    let mut config = config();
    config.max_pending = 16;
    config.max_records = 64;
    config.request_retention = 8;
    config.max_requests = 24;
    let runtime = engine(config);
    let partition = scope("i01-evicted-feedback");
    runtime.initialize_scope(&partition, no_persist).unwrap();

    let first = decision_id(&decide(&runtime, &partition, "r-1-1"));
    let second = decision_id(&decide(&runtime, &partition, "r-1-2"));
    let first_feedback = "f-first-evicted";
    runtime
        .handle(
            &partition,
            first_feedback,
            feedback(&first, first_feedback),
            10,
            no_persist,
        )
        .unwrap();

    // Evict only the unpinned feedback correlation. Both decision records
    // remain retained, so their committed ownership metadata must still win.
    for sequence in 3..=24 {
        let request_id = decide_request_id(&partition, sequence);
        runtime
            .handle(
                &partition,
                &request_id,
                AdaptiveMethodV1::Decide {
                    view: view(false),
                    probe_allowed: false,
                },
                sequence,
                no_persist,
            )
            .unwrap();
    }
    let before_attack = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    let saved = &before_attack["partitions"][0][1];
    assert!(saved["requests"].get(first_feedback).is_none());
    assert!(saved["records"].as_object().unwrap().len() >= 2);

    let error = runtime
        .handle(
            &partition,
            first_feedback,
            feedback(&second, first_feedback),
            30,
            no_persist,
        )
        .expect_err("evicted cache must not free a committed feedback request ID");
    assert_eq!(error.code, "decision_request_mismatch");
    let after_attack = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    assert_eq!(before_attack, after_attack);

    let query = runtime
        .handle(
            &partition,
            "q-second-pending",
            AdaptiveMethodV1::Query {
                decision_id: Some(second),
                request_id: None,
            },
            31,
            no_persist,
        )
        .unwrap();
    match query {
        AdaptiveReplyV1::Query(receipt) => {
            assert_eq!(receipt.status, "pending");
            assert!(receipt.observation.is_none());
        }
        _ => unreachable!(),
    }
}

#[test]
fn i01_outer_and_inner_feedback_request_identity_must_match() {
    let runtime = engine(config());
    let partition = scope("i01-inner");
    runtime.initialize_scope(&partition, no_persist).unwrap();
    let did = decision_id(&decide(&runtime, &partition, "r-1-1"));
    let before = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    let error = runtime
        .handle(
            &partition,
            "outer-request",
            feedback(&did, "inner-request"),
            10,
            no_persist,
        )
        .expect_err("mismatched inner/outer request identity must fail");
    assert_eq!(error.code, "request_identity_mismatch");
    let after = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    assert_eq!(before, after);
}

#[test]
fn i02_evicted_decide_request_cannot_be_reauthorized_after_restart() {
    let mut config = config();
    config.max_pending = 16;
    config.max_records = 64;
    config.request_retention = 8;
    config.max_requests = 24;
    let runtime = engine(config.clone());
    let partition = scope("i02");
    runtime.initialize_scope(&partition, no_persist).unwrap();

    let old = decide(&runtime, &partition, "r-1-1");
    let old_id = old.decision_id.unwrap();
    runtime
        .handle(
            &partition,
            "cancel-1",
            AdaptiveMethodV1::Cancel {
                decision_id: old_id,
                action_id: "same-action".into(),
            },
            1,
            no_persist,
        )
        .unwrap();

    // Enough defer requests to evict the old unpinned decide correlation.
    for sequence in 2..=40 {
        let request_id = decide_request_id(&partition, sequence);
        let reply = runtime
            .handle(
                &partition,
                &request_id,
                AdaptiveMethodV1::Decide {
                    view: view(false),
                    probe_allowed: false,
                },
                sequence,
                no_persist,
            )
            .unwrap();
        match reply {
            AdaptiveReplyV1::Decision(receipt) => assert!(receipt.decision_id.is_none()),
            _ => unreachable!(),
        }
    }
    let before_replay = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    let saved_partition = &before_replay["partitions"][0][1];
    let old_request_id = decide_request_id(&partition, 1);
    assert!(saved_partition["requests"].get(&old_request_id).is_none());
    let decisions_seen = saved_partition["decisionsSeen"].as_u64().unwrap();

    let replay = runtime.handle(
        &partition,
        &old_request_id,
        AdaptiveMethodV1::Decide {
            view: view(true),
            probe_allowed: false,
        },
        100,
        no_persist,
    );
    let error = replay.expect_err("evicted request ID must not receive a new permit");
    assert_eq!(error.code, "stale_request");
    let after_replay = serde_json::to_value(runtime.export_snapshot().unwrap()).unwrap();
    assert_eq!(before_replay, after_replay);

    // The high-water mark survives a real snapshot restore, not only in the
    // original process memory.
    let bytes = serde_json::to_vec(&runtime.export_snapshot().unwrap()).unwrap();
    let restored = engine(config);
    restored.restore_json(&bytes).unwrap();
    let replay_restored = restored.handle(
        &partition,
        &old_request_id,
        AdaptiveMethodV1::Decide {
            view: view(true),
            probe_allowed: false,
        },
        101,
        no_persist,
    );
    assert_eq!(
        replay_restored.expect_err("restored stale replay").code,
        "stale_request"
    );
    let restored_value = serde_json::to_value(restored.export_snapshot().unwrap()).unwrap();
    assert_eq!(
        restored_value["partitions"][0][1]["decisionsSeen"],
        decisions_seen
    );

    // Request sequence namespaces are independent per scope.
    let other = scope("i02-other");
    restored.initialize_scope(&other, no_persist).unwrap();
    let independent = decide(&restored, &other, "r-1-1");
    assert!(independent.decision_id.is_some());
}
