//! Focused v7.1 H01-H04 reverse regressions. These tests exercise the public
//! engine with real threads and controllable persist interleavings.

use sha2::Digest as _;
use std::sync::{Arc, mpsc};
use std::time::Duration;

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
        AdaptiveRuntimeConfigV1::new("h01-h04-test".into(), hash, "routing-utility-v4".into());
    config.residual_heuristic = true;
    config.configuration_sha256 = "cd".repeat(32);
    config
}

fn engine_with(config: AdaptiveRuntimeConfigV1) -> Arc<AdaptiveRuntimeEngineV1> {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    Arc::new(AdaptiveRuntimeEngineV1::new(config, learner).unwrap())
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "h01-h04").unwrap()
}

fn decide_rid(scope: &AdaptiveScopeV1, epoch: u64, sequence: u64) -> String {
    adaptive_decide_request_id(scope, epoch, sequence).unwrap()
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

fn view(id: &str, allowed: bool) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: id.into(),
        candidates: vec![AdaptiveCandidateV1 {
            id: "a".into(),
            allowed,
            features: features(),
        }],
    }
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    scope: &AdaptiveScopeV1,
    request_id: &str,
    now: u64,
) -> rill_runtime::DecisionReceiptV1 {
    match engine
        .handle(
            scope,
            request_id,
            AdaptiveMethodV1::Decide {
                view: view("scenario", true),
                probe_allowed: false,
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

fn feedback_at(decision_id: &str, request_id: &str, outcome_time_ms: u64) -> AdaptiveMethodV1 {
    AdaptiveMethodV1::Feedback {
        decision_id: decision_id.into(),
        action_id: "a".into(),
        reward: 0.8,
        outcome_time_ms,
        outcome: AdaptiveOutcomeV1 {
            quality: 0.9,
            actual_cost: 0.2,
            actual_latency: 0.2,
            sla_timeout: false,
        },
        request_id: request_id.into(),
    }
}

#[test]
fn h01_blocked_first_commit_serializes_second_feedback() {
    let engine = engine_with(config());
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let first_request = decide_rid(&scope, 1, 1);
    let second_request = decide_rid(&scope, 1, 2);
    let first = decide(&engine, &scope, &first_request, 0);
    let second = decide(&engine, &scope, &second_request, 0);
    let first_id = first.decision_id.unwrap();
    let second_id = second.decision_id.unwrap();

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let engine1 = Arc::clone(&engine);
    let scope1 = scope.clone();
    let t1 = std::thread::spawn(move || {
        engine1.handle(
            &scope1,
            "f1",
            feedback_at(&first_id, "f1", 1),
            1,
            |snapshot| {
                let _ = snapshot;
                entered_tx.send(()).unwrap();
                release_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(())
            },
        )
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("first persist entered");
    let engine2 = Arc::clone(&engine);
    let scope2 = scope.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let t2 = std::thread::spawn(move || {
        let result = engine2
            .handle(&scope2, "f2", feedback_at(&second_id, "f2", 1), 1, |_| {
                Ok(())
            })
            .map(|reply| match reply {
                AdaptiveReplyV1::Feedback(receipt) => receipt.state.learning_updates,
                _ => 0,
            });
        done_tx.send(()).unwrap();
        result
    });

    // A second transaction must not clone and publish over the in-flight
    // commit. The timeout is intentionally only a scheduling guard; release
    // the first transaction before asserting so failure cannot strand it.
    let second_finished_early = done_rx.recv_timeout(Duration::from_millis(200)).is_ok();
    release_tx.send(()).unwrap();
    let first_result = t1.join().unwrap();
    let second_result = t2.join().unwrap();
    first_result.unwrap();
    let updates = second_result.unwrap();

    assert!(
        !second_finished_early,
        "second feedback completed while first durable transaction was blocked"
    );
    assert_eq!(updates, 2, "both real learning updates must survive");
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 2);
    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let partition = &snapshot["partitions"][0][1];
    assert_eq!(partition["learner"]["learning_updates"], 2);
}

#[test]
fn h02_expired_replay_is_rejected_without_an_intermediate_decide() {
    let mut config = config();
    config.ttl_ms = 5_000;
    let engine = engine_with(config);
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let request_id = decide_rid(&scope, 1, 1);
    let decision = decide(&engine, &scope, &request_id, 0);
    let did = decision.decision_id.unwrap();

    let replay = engine.handle(
        &scope,
        &request_id,
        AdaptiveMethodV1::Decide {
            view: view("scenario", true),
            probe_allowed: false,
        },
        6_100,
        |_| Ok(()),
    );
    let error = replay.expect_err("expired decide replay must not return an execution permit");
    assert_eq!(error.code, "expired_decision");

    let query = engine
        .handle(
            &scope,
            "query-expired",
            AdaptiveMethodV1::Query {
                decision_id: Some(did),
                request_id: None,
            },
            6_100,
            |_| Ok(()),
        )
        .unwrap();
    match query {
        AdaptiveReplyV1::Query(receipt) => assert_eq!(receipt.status, "expired"),
        _ => panic!("unexpected query reply"),
    }
}

#[test]
fn h03_long_defer_stream_has_bounded_request_correlation() {
    let mut config = config();
    config.max_records = 128;
    config.max_pending = 64;
    config.request_retention = 256;
    config.max_requests = 384;
    let engine = engine_with(config);
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();

    for index in 0..1_500 {
        let request_id = decide_rid(&scope, 1, index + 1);
        engine
            .handle(
                &scope,
                &request_id,
                AdaptiveMethodV1::Decide {
                    view: view("blocked", false),
                    probe_allowed: false,
                },
                index,
                |_| Ok(()),
            )
            .unwrap();
    }
    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let partition = &snapshot["partitions"][0][1];
    let requests = partition["requests"].as_object().unwrap();
    assert!(
        requests.len() <= 512,
        "defer request correlation grew to {} entries",
        requests.len()
    );
    assert_eq!(engine.inspect(&scope).unwrap().learning_updates, 0);
}

#[test]
fn h03_reclaimed_records_do_not_leave_orphan_request_indexes() {
    let mut config = config();
    config.ttl_ms = 60_000;
    config.max_records = 8;
    config.max_pending = 4;
    config.request_retention = 32;
    config.max_requests = 64;
    config.max_snapshot_bytes = 256 * 1024;
    let engine = engine_with(config);
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let pending_request = decide_rid(&scope, 1, 1);
    let pending = decide(&engine, &scope, &pending_request, 0);
    let old_id = pending.decision_id.unwrap();

    for index in 0..40 {
        let now = index + 1;
        let request_id = decide_rid(&scope, 1, index + 2);
        let decision = decide(&engine, &scope, &request_id, now);
        let did = decision.decision_id.unwrap();
        engine
            .handle(
                &scope,
                &format!("f-{index}"),
                feedback_at(&did, &format!("f-{index}"), now + 1),
                now + 1,
                |_| Ok(()),
            )
            .unwrap();
    }

    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let partition = &snapshot["partitions"][0][1];
    let records = partition["records"].as_object().unwrap();
    let requests = partition["requests"].as_object().unwrap();
    let mut orphans = 0;
    for entry in requests.values() {
        if let Some(sequence) = entry["sequence"].as_u64()
            && entry["decisionId"].is_string()
            && !records.contains_key(&sequence.to_string())
        {
            orphans += 1;
        }
    }
    assert_eq!(orphans, 0, "request indexes must not outlive their records");
    assert!(records.contains_key("1"), "old pending must be retained");
    assert!(old_id.starts_with("d-1-1-"));
}

#[test]
fn h02_request_binding_and_clock_rollback_cannot_revive_decision() {
    let engine = engine_with(config());
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let request_id = decide_rid(&scope, 1, 1);
    let decision = decide(&engine, &scope, &request_id, 100);
    let did = decision.decision_id.unwrap();

    let changed_permission = engine.handle(
        &scope,
        &request_id,
        AdaptiveMethodV1::Decide {
            view: view("scenario", true),
            probe_allowed: true,
        },
        101,
        |_| Ok(()),
    );
    assert_eq!(changed_permission.unwrap_err().code, "conflicting_request");
    let changed_view = engine.handle(
        &scope,
        &request_id,
        AdaptiveMethodV1::Decide {
            view: view("different-scenario", true),
            probe_allowed: false,
        },
        102,
        |_| Ok(()),
    );
    assert_eq!(changed_view.unwrap_err().code, "conflicting_request");

    let expired = engine.handle(
        &scope,
        "late-query",
        AdaptiveMethodV1::Query {
            decision_id: Some(did.clone()),
            request_id: None,
        },
        5_200,
        |_| Ok(()),
    );
    assert!(expired.is_ok());
    let rollback = engine.handle(
        &scope,
        &request_id,
        AdaptiveMethodV1::Decide {
            view: view("scenario", true),
            probe_allowed: false,
        },
        0,
        |_| Ok(()),
    );
    assert_eq!(rollback.unwrap_err().code, "expired_decision");
    let query = engine
        .handle(
            &scope,
            "rollback-query",
            AdaptiveMethodV1::Query {
                decision_id: Some(did),
                request_id: None,
            },
            0,
            |_| Ok(()),
        )
        .unwrap();
    match query {
        AdaptiveReplyV1::Query(receipt) => assert_eq!(receipt.status, "expired"),
        _ => panic!("unexpected query"),
    }
}

#[test]
fn h07_restore_semantic_tampering_with_recomputed_checksum_is_rejected() {
    let engine = engine_with(config());
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let restore_request = decide_rid(&scope, 1, 1);
    let decision = decide(&engine, &scope, &restore_request, 0);
    let did = decision.decision_id.unwrap();
    engine
        .handle(
            &scope,
            "restore-feedback",
            feedback_at(&did, "restore-feedback", 1),
            1,
            |_| Ok(()),
        )
        .unwrap();
    let original = engine.export_snapshot().unwrap();
    let original_evidence = engine.inspect(&scope).unwrap();

    // Each mutation is followed by valid JSON and recomputed digests. SHA-256
    // is only an integrity check, not authentication or semantic validation.
    type TamperCase = (&'static str, fn(&mut serde_json::Value));
    let cases: &[TamperCase] = &[
        ("missing-record-with-request", |snapshot| {
            let p = &mut snapshot["partitions"][0][1];
            p["records"].as_object_mut().unwrap().clear();
        }),
        ("duplicate-request-sequence", |snapshot| {
            let p = &mut snapshot["partitions"][0][1];
            let sequences = p["requests"]
                .as_object()
                .unwrap()
                .values()
                .map(|v| v["requestSequence"].clone())
                .collect::<Vec<_>>();
            let requests = p["requests"].as_object_mut().unwrap();
            for (index, entry) in requests.values_mut().enumerate() {
                entry["requestSequence"] = sequences[index % sequences.len()].clone();
            }
        }),
        ("committed-without-observation", |snapshot| {
            let p = &mut snapshot["partitions"][0][1];
            let record = p["records"]
                .as_object_mut()
                .unwrap()
                .values_mut()
                .next()
                .unwrap();
            record["outcome"] = serde_json::Value::Null;
            record["reward"] = serde_json::Value::Null;
            record["outcomeTimeMs"] = serde_json::Value::Null;
            record["feedbackRequestId"] = serde_json::Value::Null;
        }),
        ("next-sequence-rewind", |snapshot| {
            snapshot["partitions"][0][1]["nextSequence"] = 1.into();
        }),
        ("request-points-unknown-record", |snapshot| {
            let p = &mut snapshot["partitions"][0][1];
            let entry = p["requests"]
                .as_object_mut()
                .unwrap()
                .values_mut()
                .next()
                .unwrap();
            entry["sequence"] = 999.into();
        }),
    ];

    for (name, mutate) in cases {
        let mut value = serde_json::to_value(&original).unwrap();
        mutate(&mut value);
        // Recompute partition digest using the same public JSON shape through
        // a small helper process-independent canonicalization rule: digest is
        // SHA-256 of compact canonical JSON with durableSha256 cleared.
        let p = &mut value["partitions"][0][1];
        p["durableSha256"] = serde_json::Value::String(String::new());
        let body = serde_json::to_vec(p).unwrap();
        let canonical: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let digest = hex::encode(sha2::Sha256::digest(
            serde_json::to_vec(&canonical).unwrap(),
        ));
        p["durableSha256"] = digest.into();
        value["checksumSha256"] = serde_json::Value::String(String::new());
        let body = serde_json::to_vec(&value).unwrap();
        let canonical: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let checksum = hex::encode(sha2::Sha256::digest(
            serde_json::to_vec(&canonical).unwrap(),
        ));
        value["checksumSha256"] = checksum.into();
        let bytes = serde_json::to_vec(&value).unwrap();

        let restored = engine_with(config());
        let result = restored.restore_json(&bytes);
        assert!(result.is_err(), "tamper case {name} must be rejected");
        assert_eq!(
            restored.inspect(&scope).unwrap_err().code,
            "unknown_scope",
            "failed restore must not install a partial scope for {name}"
        );

        // A failed typed restore must also leave an existing engine untouched.
        let error = engine.restore_json(&bytes);
        assert!(error.is_err(), "existing engine accepted {name}");
        assert_eq!(engine.inspect(&scope).unwrap(), original_evidence);
    }

    let empty = engine_with(config());
    assert!(empty.restore_json(b"").is_err());
    assert!(empty.restore_json(b"{not-json").is_err());
    assert!(empty.restore_json(&vec![b' '; 5 * 1024 * 1024]).is_err());
}
