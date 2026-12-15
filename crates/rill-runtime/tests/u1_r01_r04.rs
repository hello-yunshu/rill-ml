//! U1 R01-R04 product Rust controls. No training run or validation artifact.

use rill_intelligence::neural::PRIOR_HEURISTIC_V4_SHA256;
use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    routing_feature_schema_v4, routing_heuristic_v4,
};
use serde_json::{Value, json};

fn schema() -> String {
    routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex()
}

fn config(mode: &str, intelligence: Value) -> AdaptiveRuntimeConfigV1 {
    let mut config =
        AdaptiveRuntimeConfigV1::new(format!("u1-{mode}"), schema(), "routing-utility-v4".into());
    config.configuration_sha256 = "cd".repeat(32);
    config.value_mode = mode.into();
    let mut intelligence = intelligence;
    if mode == "temporalT2" && intelligence.get("headState").is_none() {
        intelligence["headState"] = json!({
            "weights": vec![0.0; 16],
            "bias": 2.0,
            "output_limit": 4.0,
            "config": {
                "learning_rate": 0.01,
                "epsilon": 1e-8,
                "global_clip_norm": 5.0,
                "huber_delta": 1.0
            },
            "optimizer": {"accumulators": vec![0.0; 17], "accepted_steps": 0}
        });
    } else if mode == "temporalT1" && intelligence.get("encoderParameters").is_none() {
        let mut parameters = vec![0.0; 2833];
        parameters[2832] = 2.0;
        intelligence["encoderParameters"] = json!(parameters);
    } else if mode == "historyPooling" && intelligence.get("parameters").is_none() {
        let mut parameters = vec![0.0; 1137];
        parameters[1136] = 2.0;
        intelligence["parameters"] = json!(parameters);
    }
    config.residual_heuristic = intelligence
        .get("semantics")
        .and_then(|semantics| semantics.get("outputMode"))
        .and_then(|mode| mode.as_str())
        .map(|mode| mode == "residual")
        .unwrap_or_else(|| {
            intelligence
                .get("residual")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        });
    config.intelligence = Some(intelligence);
    config
}

fn engine(config: AdaptiveRuntimeConfigV1) -> AdaptiveRuntimeEngineV1 {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    AdaptiveRuntimeEngineV1::new(config, learner).unwrap()
}

fn try_engine(
    config: AdaptiveRuntimeConfigV1,
) -> Result<AdaptiveRuntimeEngineV1, rill_runtime::AdaptiveError> {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    AdaptiveRuntimeEngineV1::new(config, learner)
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "u1").unwrap()
}

fn features(seed: usize) -> Vec<f64> {
    let mut f = vec![0.0; 24];
    // Cost/latency are normalized v4 advertised values with strict budgets.
    for i in 0..12 {
        f[i] = 0.25 + (((seed * 11 + i * 7) % 17) as f64 / 17.0) * 0.35;
    }
    f[5] = 0.1;
    f[6] = 0.1;
    f[9] = 0.2;
    f[10] = 0.2;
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

fn candidate(id: &str, seed: usize) -> AdaptiveCandidateV1 {
    AdaptiveCandidateV1 {
        id: id.into(),
        allowed: true,
        features: features(seed),
    }
}

fn view(candidates: Vec<AdaptiveCandidateV1>) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "u1-scenario".into(),
        candidates,
    }
}

fn persist(_: &rill_runtime::AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    Ok(())
}

fn initialize(engine: &AdaptiveRuntimeEngineV1) {
    engine.initialize_scope(&scope(), persist).unwrap();
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    sequence: u64,
    now: u64,
    candidates: Vec<AdaptiveCandidateV1>,
) -> String {
    let rid = rill_runtime::adaptive_decide_request_id(&scope(), 1, sequence).unwrap();
    match engine
        .handle(
            &scope(),
            &rid,
            AdaptiveMethodV1::Decide {
                view: view(candidates),
                probe_allowed: false,
            },
            now,
            persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::Decision(receipt) => receipt.decision_id.unwrap(),
        other => panic!("unexpected decide reply: {other:?}"),
    }
}

fn feedback(engine: &AdaptiveRuntimeEngineV1, n: u64, decision_id: &str, action: &str, now: u64) {
    let rid = format!("feedback-{n}");
    let outcome = AdaptiveOutcomeV1 {
        quality: 0.8,
        actual_cost: 0.2,
        actual_latency: 0.2,
        sla_timeout: false,
    };
    let result = engine.handle(
        &scope(),
        &rid,
        AdaptiveMethodV1::Feedback {
            decision_id: decision_id.into(),
            action_id: action.into(),
            reward: 0.6,
            outcome_time_ms: now - 1,
            outcome,
            request_id: rid.clone(),
        },
        now,
        persist,
    );
    assert!(result.is_ok(), "feedback rejected: {result:?}");
}

fn snapshot(engine: &AdaptiveRuntimeEngineV1) -> Value {
    serde_json::to_value(engine.export_snapshot().unwrap()).unwrap()
}

fn intelligence(snapshot: &Value) -> &Value {
    &snapshot["partitions"][0][1]["intelligence"]
}

fn pending_entry<'a>(snapshot: &'a Value, decision_id: &str) -> &'a Value {
    intelligence(snapshot)["pendingLatents"]["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["receiptId"] == decision_id || entry["receipt_id"] == decision_id)
        .unwrap_or_else(|| panic!("missing pending {decision_id}"))
}

fn neural(engine: &AdaptiveRuntimeEngineV1) -> Value {
    serde_json::to_value(engine.inspect_neural(&scope()).unwrap()).unwrap()
}

fn semantics(architecture: &str, output: &str, representation: &str) -> Value {
    json!({
        "architecture": architecture,
        "architectureVersion": if architecture == "pooling" { "history-pooling-v1" } else { "temporal-v1" },
        "tokenVersion": "dual16",
        "historyVersion": "dual16",
        "outputMode": output,
        "priorId": if output == "residual" { Some("heuristic-v4") } else { None },
        "priorSha256": if output == "residual" { Some(PRIOR_HEURISTIC_V4_SHA256) } else { None },
        "representation": representation,
    })
}

#[test]
fn r01_direct_residual_and_config_mismatch_fail_before_scope() {
    let direct = semantics("temporal", "direct", "query");
    let residual = semantics("temporal", "residual", "query");

    // Direct is accepted only with both prior identities absent and p=0.
    let direct_engine = engine(config(
        "temporalT2",
        json!({"seed": 1, "residual": false, "semantics": direct}),
    ));
    initialize(&direct_engine);
    let id = decide(&direct_engine, 1, 100, vec![candidate("a", 1)]);
    let direct_snapshot = snapshot(&direct_engine);
    let entry = pending_entry(&direct_snapshot, &id);
    assert_eq!(entry["latent"]["prior"], 0.0);
    assert_eq!(entry["latent"]["outputMode"], "direct");

    for (label, semantics, residual_flag, global_flag) in [
        (
            "residual semantics + direct legacy flag",
            residual.clone(),
            false,
            false,
        ),
        (
            "direct semantics + residual legacy flag",
            direct.clone(),
            true,
            false,
        ),
        (
            "residual semantics + contradictory direct global flag",
            residual.clone(),
            true,
            false,
        ),
        (
            "global residual with direct canonical",
            direct.clone(),
            false,
            true,
        ),
    ] {
        let mut cfg = config(
            "temporalT2",
            json!({"seed": 1, "residual": residual_flag, "semantics": semantics}),
        );
        cfg.residual_heuristic = global_flag;
        assert!(try_engine(cfg).is_err(), "accepted {label}");
    }

    let mut wrong_prior = residual.clone();
    wrong_prior["priorSha256"] = json!("b".repeat(64));
    assert!(
        try_engine(config(
            "temporalT2",
            json!({"residual": true, "semantics": wrong_prior})
        ))
        .is_err()
    );

    let mut wrong_arch = residual.clone();
    wrong_arch["architecture"] = json!("pooling");
    assert!(
        try_engine(config(
            "temporalT2",
            json!({"residual": true, "semantics": wrong_arch})
        ))
        .is_err()
    );

    let unsupported = semantics("temporal", "direct", "last");
    assert!(
        try_engine(config(
            "temporalT2",
            json!({"residual": false, "semantics": unsupported})
        ))
        .is_err()
    );
    for representation in ["mean", "lastHistory"] {
        let semantic = semantics("temporal", "direct", representation);
        assert!(
            try_engine(config(
                "temporalT2",
                json!({"residual": false, "semantics": semantic, "poolMode": representation})
            ))
            .is_err(),
            "unregistered {representation} representation must fail closed"
        );
    }

    let pooling_mean = semantics("pooling", "direct", "mean");
    assert!(
        try_engine(config(
            "historyPooling",
            json!({"residual": false, "semantics": pooling_mean})
        ))
        .is_err()
    );

    let mut online = config(
        "temporalT1",
        json!({"seed": 1, "residual": false, "semantics": direct}),
    );
    online.intelligence.as_mut().unwrap()["onlineHead"] = json!(true);
    assert!(try_engine(online).is_err());

    // A valid residual decision stores p exactly once, bound to the feature prior.
    let residual_engine = engine(config(
        "temporalT2",
        json!({"seed": 2, "residual": true, "semantics": residual}),
    ));
    initialize(&residual_engine);
    let selected_features = features(3);
    let id = decide(&residual_engine, 1, 100, vec![candidate("a", 3)]);
    let residual_snapshot = snapshot(&residual_engine);
    let entry = pending_entry(&residual_snapshot, &id);
    let expected_p = routing_heuristic_v4(&selected_features);
    assert_eq!(entry["latent"]["prior"], expected_p);
    assert_eq!(entry["latent"]["priorId"], "heuristic-v4");
    assert_eq!(entry["latent"]["priorSha256"], PRIOR_HEURISTIC_V4_SHA256);
}

#[test]
fn r02_scored_latent_is_exact_and_survives_restart_without_recompute() {
    // Only query has a registered end-to-end trainer/runtime path. mean and
    // lastHistory library algebra is covered separately and must fail closed
    // at Runtime configuration until trainer registration exists.
    for (mode, representation) in [("temporalT2", "query")] {
        let semantic = semantics("temporal", "direct", representation);
        let engine = engine(config(
            mode,
            json!({
                "seed": 17,
                "residual": false,
                "semantics": semantic,
                "poolMode": representation,
                "pendingCapacity": 8,
            }),
        ));
        initialize(&engine);
        let first = decide(&engine, 1, 100, vec![candidate("a", 4)]);
        let first_snapshot = snapshot(&engine);
        let saved = pending_entry(&first_snapshot, &first)["latent"].clone();
        assert_eq!(saved["representation"], representation);

        // More decisions and observed feedback mutate history while the first
        // decision remains pending. Its latent must stay byte/value identical.
        let second = decide(&engine, 2, 120, vec![candidate("a", 4)]);
        feedback(&engine, 1, &second, "a", 130);
        let before_restore = snapshot(&engine);
        assert_eq!(pending_entry(&before_restore, &first)["latent"], saved);

        let bytes = serde_json::to_vec(&engine.export_snapshot().unwrap()).unwrap();
        let restored_snapshot: rill_runtime::AdaptiveRuntimeSnapshotV1 =
            serde_json::from_slice(&bytes).unwrap();
        engine.restore_snapshot(restored_snapshot).unwrap();
        let after_restore = snapshot(&engine);
        assert_eq!(pending_entry(&after_restore, &first)["latent"], saved);
        let head_before = neural(&engine);
        feedback(&engine, 2, &first, "a", 140);
        let head_after = neural(&engine);
        assert_eq!(
            head_after["headUpdates"],
            head_before["headUpdates"].as_u64().unwrap() + 1
        );
        assert_eq!(head_after["encoderSha256"], head_before["encoderSha256"]);
        // Exact duplicate feedback is idempotent and cannot train twice.
        let before_duplicate = neural(&engine);
        feedback(&engine, 2, &first, "a", 140);
        assert_eq!(
            neural(&engine)["headUpdates"],
            before_duplicate["headUpdates"]
        );
    }
}

#[test]
fn r03_r04_frozen_controls_and_mutable_t2_head() {
    for mode in ["temporalT1", "historyPooling"] {
        let architecture = if mode == "historyPooling" {
            "pooling"
        } else {
            "temporal"
        };
        let representation = if mode == "historyPooling" {
            "noAttentionPool"
        } else {
            "query"
        };
        let semantic = semantics(architecture, "direct", representation);
        let engine = engine(config(
            mode,
            json!({
                "seed": 23,
                "residual": false,
                "semantics": semantic,
                "poolMode": representation,
            }),
        ));
        initialize(&engine);
        let before = neural(&engine);
        let first = decide(&engine, 1, 100, vec![candidate("a", 5)]);
        feedback(&engine, 1, &first, "a", 110);
        let after = neural(&engine);
        assert!(
            after["historyRevision"].as_u64().unwrap()
                > before["historyRevision"].as_u64().unwrap()
        );
        for field in ["encoderSha256", "headSha256", "optimizerSha256"] {
            assert_eq!(after[field], before[field], "{mode} {field} changed");
        }
        assert_eq!(after["encoderUpdates"], 0);
        assert_eq!(after["headUpdates"], 0);
    }

    // Same encoder seed must yield the same initial T1 fixed/T2 online head.
    let direct_semantic = semantics("temporal", "direct", "query");
    let mut t1_config = config(
        "temporalT1",
        json!({"seed": 31, "residual": false, "semantics": direct_semantic}),
    );
    t1_config
        .intelligence
        .as_mut()
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("encoderParameters");
    let mut t2_config = config(
        "temporalT2",
        json!({"seed": 31, "residual": false, "semantics": direct_semantic}),
    );
    t2_config
        .intelligence
        .as_mut()
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("headState");
    let t1 = engine(t1_config);
    let t2 = engine(t2_config);
    let t1_initial = serde_json::to_value(t1.initial_neural_evidence(&scope()).unwrap()).unwrap();
    let t2_initial = serde_json::to_value(t2.initial_neural_evidence(&scope()).unwrap()).unwrap();
    assert_eq!(t1_initial["headSha256"], t2_initial["headSha256"]);
    assert_eq!(t1_initial["encoderSha256"], t2_initial["encoderSha256"]);

    let semantic = semantics("temporal", "residual", "query");
    let engine = engine(config(
        "temporalT2",
        json!({
            "seed": 29,
            "residual": true,
            "semantics": semantic,
            "pendingCapacity": 8,
        }),
    ));
    initialize(&engine);
    let before = neural(&engine);
    let first = decide(&engine, 1, 100, vec![candidate("a", 6)]);
    feedback(&engine, 1, &first, "a", 110);
    let after = neural(&engine);
    assert_eq!(after["encoderSha256"], before["encoderSha256"]);
    assert_eq!(after["encoderUpdates"], 0);
    assert_eq!(after["headUpdates"], 1);
    assert_ne!(after["headSha256"], before["headSha256"]);
    assert_ne!(after["optimizerSha256"], before["optimizerSha256"]);
}
