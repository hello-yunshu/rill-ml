//! Focused v8.3 runtime integration checks for independent neural evidence.

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    PREVIEW_ADAPTIVE_CAPABILITY_V1, PreviewModelManifestV1, adaptive_decide_request_id,
    build_signed_preview_model_pack_v1, routing_feature_schema_v4, routing_heuristic_v4,
};
use serde_json::{Value, json};

fn config(mode: &str, intelligence: Value) -> AdaptiveRuntimeConfigV1 {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new(format!("v83-{mode}"), hash, "routing-utility-v4".into());
    config.configuration_sha256 = "cd".repeat(32);
    config.value_mode = mode.into();
    config.intelligence = Some(intelligence);
    config.residual_heuristic = true;
    config
}

fn engine(mode: &str, intelligence: Value) -> AdaptiveRuntimeEngineV1 {
    engine_with_config(config(mode, intelligence))
}

fn engine_with_config(config: AdaptiveRuntimeConfigV1) -> AdaptiveRuntimeEngineV1 {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    AdaptiveRuntimeEngineV1::new(config, learner).unwrap()
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "v83").unwrap()
}

fn features() -> Vec<f64> {
    let mut f = vec![0.0; 24];
    f[..12].copy_from_slice(&[0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9]);
    refresh(&mut f);
    f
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

fn pooling_state() -> Value {
    let mut params = vec![0.0; 1137];
    for (index, value) in params.iter_mut().enumerate() {
        *value = ((index % 17) as f64 - 8.0) / 170.0;
    }
    json!({
        "config": {
            "optimizer": {
                "learning_rate": 0.01,
                "epsilon": 1e-8,
                "global_clip_norm": 5.0,
                "huber_delta": 1.0
            },
            "output_limit": 4.0
        },
        "params": params,
        "optimizer": {"accumulators": vec![0.0; 1137], "accepted_steps": 0}
    })
}

fn positive_head_state() -> Value {
    json!({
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
    })
}

fn view() -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "scenario".into(),
        candidates: vec![AdaptiveCandidateV1 {
            id: "candidate-a".into(),
            allowed: true,
            features: features(),
        }],
    }
}

fn no_persist(_: &rill_runtime::AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    Ok(())
}

fn initialize(engine: &AdaptiveRuntimeEngineV1) {
    engine.initialize_scope(&scope(), no_persist).unwrap();
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    sequence: u64,
    now: u64,
) -> rill_runtime::DecisionReceiptV1 {
    let rid = adaptive_decide_request_id(&scope(), 1, sequence).unwrap();
    match engine
        .handle(
            &scope(),
            &rid,
            AdaptiveMethodV1::Decide {
                view: view(),
                probe_allowed: false,
            },
            now,
            no_persist,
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
    decision_id: &str,
    reward: f64,
    now: u64,
) -> rill_runtime::FeedbackReceiptV1 {
    feedback_at(engine, n, decision_id, reward, now - 5, now)
}

fn feedback_at(
    engine: &AdaptiveRuntimeEngineV1,
    n: u64,
    decision_id: &str,
    reward: f64,
    outcome_time_ms: u64,
    now: u64,
) -> rill_runtime::FeedbackReceiptV1 {
    let rid = format!("feedback-{n}");
    match engine
        .handle(
            &scope(),
            &rid,
            AdaptiveMethodV1::Feedback {
                decision_id: decision_id.into(),
                action_id: "candidate-a".into(),
                reward,
                outcome_time_ms,
                outcome: AdaptiveOutcomeV1 {
                    quality: 0.8,
                    actual_cost: 0.2,
                    actual_latency: 0.2,
                    sla_timeout: false,
                },
                request_id: rid.clone(),
            },
            now,
            no_persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => receipt,
        other => panic!("unexpected feedback reply: {other:?}"),
    }
}

fn neural(engine: &AdaptiveRuntimeEngineV1) -> Value {
    match engine
        .handle(
            &scope(),
            "neural-read",
            AdaptiveMethodV1::InspectNeural,
            10,
            no_persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::NeuralEvidence(value) => serde_json::to_value(value).unwrap(),
        other => panic!("unexpected neural reply: {other:?}"),
    }
}

fn assert_schema(value: &Value) {
    assert_eq!(
        value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec![
            "durableSha256",
            "encoderSha256",
            "encoderUpdates",
            "headSha256",
            "headUpdates",
            "historyRevision",
            "historySha256",
            "mlpSha256",
            "mlpUpdates",
            "optimizerSha256",
            "poolingSha256",
            "poolingUpdates",
        ]
    );
    for key in [
        "mlpUpdates",
        "encoderUpdates",
        "headUpdates",
        "historyRevision",
    ] {
        assert!(value[key].as_u64().is_some(), "{key}");
    }
    for key in [
        "mlpSha256",
        "encoderSha256",
        "headSha256",
        "optimizerSha256",
        "historySha256",
        "durableSha256",
    ] {
        assert_eq!(value[key].as_str().unwrap().len(), 64, "{key}");
    }
}

#[test]
fn mlp_zero_weight_is_exact_then_real_feedback_commits_step_and_parameters() {
    let mut config = config("tinyMlp", json!({"seed": 7, "hidden": 8, "residual": true}));
    config.temporal_profile = "customV1".into();
    config.risk_half_life_ms = 1_600;
    config.stale_after_ms = 1_600;
    config.late_feedback_boost = 0.0;
    let engine = engine_with_config(config);
    let initial = engine.initial_neural_evidence(&scope()).unwrap();
    let initial = serde_json::to_value(initial).unwrap();
    let initial_shared = engine.initial_evidence(&scope()).unwrap();
    assert_eq!(
        initial["durableSha256"],
        json!(initial_shared.durable_sha256)
    );
    initialize(&engine);
    assert_eq!(neural(&engine), initial);

    let first = decide(&engine, 1, 100);
    let zero_did = first.decision_id.unwrap();
    let before_zero = neural(&engine);
    // Delivery more than one risk half-life after the outcome yields the
    // configured zero late-feedback weight. Observation still commits.
    let zero = feedback_at(&engine, 1, &zero_did, 0.7, 110, 5_000);
    assert_eq!(zero.status, "accepted_no_update");
    let after_zero = neural(&engine);
    assert_eq!(after_zero["mlpUpdates"], 0);
    assert_eq!(after_zero["mlpSha256"], before_zero["mlpSha256"]);
    assert_eq!(
        after_zero["optimizerSha256"],
        before_zero["optimizerSha256"]
    );

    let second = decide(&engine, 2, 5_010);
    let did = second.decision_id.unwrap();
    let receipt = feedback(&engine, 2, &did, 0.7, 5_020);
    assert_eq!(receipt.status, "accepted_no_update");
    let after_real = neural(&engine);
    assert_eq!(after_real["mlpUpdates"], 1);
    assert_ne!(after_real["mlpSha256"], after_zero["mlpSha256"]);
    assert_ne!(after_real["optimizerSha256"], after_zero["optimizerSha256"]);

    let snapshot = engine.export_snapshot().unwrap();
    engine.restore_snapshot(snapshot).unwrap();
    let restored = neural(&engine);
    assert_eq!(restored, after_real);

    // Exact duplicate feedback is idempotent and cannot train a second time.
    let rid = "feedback-1";
    let replay = match engine
        .handle(
            &scope(),
            rid,
            AdaptiveMethodV1::Feedback {
                decision_id: zero_did,
                action_id: "candidate-a".into(),
                reward: 0.7,
                outcome_time_ms: 110,
                outcome: AdaptiveOutcomeV1 {
                    quality: 0.8,
                    actual_cost: 0.2,
                    actual_latency: 0.2,
                    sla_timeout: false,
                },
                request_id: rid.into(),
            },
            120,
            no_persist,
        )
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => receipt,
        other => panic!("{other:?}"),
    };
    assert_eq!(replay.status, "accepted_no_update");
    assert_eq!(neural(&engine)["mlpUpdates"], 1);
}

#[test]
fn temporal_t2_uses_frozen_latent_and_history_survives_restore() {
    let engine = engine(
        "temporalT2",
        json!({"seed": 11, "poolMode": "query", "pendingCapacity": 8, "headState": positive_head_state()}),
    );
    initialize(&engine);
    let initial = neural(&engine);
    assert_schema(&initial);
    assert_eq!(initial["encoderUpdates"], 0);
    assert_eq!(initial["headUpdates"], 0);

    let first = decide(&engine, 1, 100);
    println!("T2 decision: {first:?}");
    let did = first.decision_id.unwrap();
    let after_decide = neural(&engine);
    assert_eq!(after_decide["historyRevision"], 1);
    assert_ne!(after_decide["historySha256"], initial["historySha256"]);
    assert_eq!(after_decide["headUpdates"], 0);
    feedback(&engine, 1, &did, 0.8, 110);
    let after_feedback = neural(&engine);
    assert_eq!(after_feedback["historyRevision"], 2);
    assert_eq!(after_feedback["headUpdates"], 1);
    assert_ne!(after_feedback["headSha256"], after_decide["headSha256"]);
    assert_eq!(after_feedback["encoderSha256"], initial["encoderSha256"]);

    let snapshot = engine.export_snapshot().unwrap();
    let durable = after_feedback["durableSha256"].clone();
    engine.restore_snapshot(snapshot).unwrap();
    let restored = neural(&engine);
    assert_eq!(restored, after_feedback);
    assert_eq!(restored["durableSha256"], durable);
    let encoded = serde_json::to_vec(&engine.export_snapshot().unwrap()).unwrap();
    eprintln!(
        "temporalT2 snapshot after one decision/feedback: {} bytes",
        encoded.len()
    );
}

#[test]
fn inspect_schema_and_legacy_shared_initial_state_are_stable() {
    for mode in [
        "strongRecovery",
        "adaptiveMemory",
        "discountedBandit",
        "tinyMlp",
        "linearMultiHead",
        "tinyMlpMultiHead",
        "historyPooling",
        "temporalT1",
        "temporalT2",
    ] {
        let intelligence = if mode == "historyPooling" {
            json!({"seed": 3, "poolingState": pooling_state()})
        } else {
            json!({"seed": 3})
        };
        let engine = engine(mode, intelligence);
        let initial =
            serde_json::to_value(engine.initial_neural_evidence(&scope()).unwrap()).unwrap();
        assert_schema(&initial);
        let shared = engine.initial_evidence(&scope()).unwrap();
        assert_eq!(initial["durableSha256"], json!(shared.durable_sha256));
        assert_eq!(shared.learning_updates, 0);
        initialize(&engine);
        let bytes = serde_json::to_vec(&engine.export_snapshot().unwrap()).unwrap();
        eprintln!("initial snapshot {mode}: {} bytes", bytes.len());
    }

    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let config = AdaptiveRuntimeConfigV1::new("legacy".into(), hash, "routing-utility-v4".into());
    assert_eq!(config.value_mode, "shared");
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    let engine = AdaptiveRuntimeEngineV1::new(config, learner).unwrap();
    let evidence = serde_json::to_value(engine.initial_evidence(&scope()).unwrap()).unwrap();
    let fields = evidence
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert!(fields.contains(&"modelIdentity"));
    assert!(fields.contains(&"durableSha256"));
    assert_eq!(evidence["learningUpdates"], 0);

    // Keep the public heuristic available for fixture construction sanity.
    assert!(routing_heuristic_v4(&features()).is_finite());
}

#[test]
fn temporal_t2_full_latent_cache_remains_bounded() {
    let engine = engine(
        "temporalT2",
        json!({"seed": 11, "pendingCapacity": 32, "headState": positive_head_state()}),
    );
    initialize(&engine);
    for sequence in 1..=32 {
        let receipt = decide(&engine, sequence, 100);
        assert!(
            receipt.decision_id.is_some(),
            "decision {sequence} deferred"
        );
    }
    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let partition = &snapshot["partitions"][0][1];
    assert_eq!(
        partition["intelligence"]["pendingLatents"]["entries"]
            .as_array()
            .unwrap()
            .len(),
        32
    );
    let encoded = serde_json::to_vec(&snapshot).unwrap();
    eprintln!(
        "temporalT2 with 32 pending decisions: {} bytes",
        encoded.len()
    );
    assert!(
        encoded.len() <= 65_536,
        "64KiB research-state target exceeded"
    );
}

#[test]
fn cli_neural_initial_evidence_matches_shared_durable_digest() {
    use sha2::{Digest, Sha256};
    let temp = tempfile::tempdir().unwrap();
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    let state = learner.to_json().unwrap().into_bytes();
    let config_bytes = serde_json::to_vec(&json!({
        "featureCount": 24,
        "learningMode": "adaptive",
        "valueMode": "tinyMlp",
        "intelligence": {"seed": 19, "hidden": 8, "residual": true},
        "residualHeuristic": true,
        "ttlMs": 5000,
        "maxPending": 64,
        "maxRecords": 512,
        "maxRequests": 2048,
        "requestRetention": 1024,
        "maxSnapshotBytes": 4194304,
        "maxFutureSkewMs": 250
    }))
    .unwrap();
    let schema = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let configuration_sha256 = hex::encode(Sha256::digest(&config_bytes));
    let manifest = PreviewModelManifestV1 {
        format_version: 1,
        kind: "rillml-preview-model".into(),
        id: "v83.cli".into(),
        version: "1.9.0-rc.1".into(),
        min_runtime_version: "1.5.6".into(),
        publisher_key_id: "v83-test".into(),
        capability: PREVIEW_ADAPTIVE_CAPABILITY_V1.into(),
        feature_schema_hash: schema,
        feature_count: 24,
        reward_spec: "routing-utility-v4".into(),
        encoder_id: "identity".into(),
        encoder_version: "1".into(),
        projection_hash: "00".repeat(32),
        model_state_schema: 1,
        model_state_sha256: hex::encode(Sha256::digest(&state)),
        training_manifest_sha256: "ab".repeat(32),
        configuration_sha256,
    };
    let signing = ed25519_dalek::SigningKey::from_bytes(&[91; 32]);
    let pack = build_signed_preview_model_pack_v1(&manifest, &state, &signing).unwrap();
    let model_path = temp.path().join("model.previewpack");
    let config_path = temp.path().join("config.json");
    std::fs::write(&model_path, pack).unwrap();
    std::fs::write(&config_path, config_bytes).unwrap();
    let trust = format!(
        "v83-test={}",
        hex::encode(signing.verifying_key().to_bytes())
    );
    let binary = std::env::var("CARGO_BIN_EXE_rill-adaptive")
        .expect("integration test provides rill-adaptive binary");
    let run = |command: &str| {
        let output = std::process::Command::new(&binary)
            .arg(command)
            .arg("--model")
            .arg(&model_path)
            .arg("--model-trust-key")
            .arg(&trust)
            .arg("--configuration")
            .arg(&config_path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{command}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let shared = run("initial-evidence");
    let neural = run("neural-initial-evidence");
    assert_schema(&neural);
    assert_eq!(neural["durableSha256"], shared["durableSha256"]);
    for field in [
        "modelIdentity",
        "decisionEpoch",
        "stateRevision",
        "learningUpdates",
        "durableSha256",
    ] {
        assert!(shared.get(field).is_some(), "legacy field {field}");
    }
}

const EMPTY_SHA: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

#[test]
fn history_pooling_is_a_true_no_attention_frozen_control() {
    let mut config = config(
        "historyPooling",
        json!({"seed": 5, "poolMode": "noAttentionPool", "poolingState": pooling_state()}),
    );
    config.residual_heuristic = false;
    let engine = engine_with_config(config);
    initialize(&engine);

    // Independent instrumentation: the pooling path must never execute the
    // transformer forward pass that owns every attention computation.
    let attention_before = rill_intelligence::neural::attention_forward_calls();
    let receipt = decide(&engine, 1, 100);
    let decision_id = receipt.decision_id.expect("decision");
    let after_decision = neural(&engine);
    assert_eq!(after_decision["headUpdates"], 0);
    assert_eq!(after_decision["encoderSha256"], json!(EMPTY_SHA));
    assert_ne!(after_decision["poolingSha256"], json!(EMPTY_SHA));

    feedback(&engine, 1, &decision_id, 0.9, 120);
    let after_feedback = neural(&engine);
    // Frozen control: the pooling model bytes and the model identity digests
    // stay fixed while the independent history/risk state evolves.
    assert_eq!(
        after_feedback["poolingSha256"],
        after_decision["poolingSha256"]
    );
    assert_eq!(after_feedback["headUpdates"], 0);
    assert_eq!(after_feedback["encoderUpdates"], 0);
    assert!(
        after_feedback["historyRevision"].as_u64().unwrap()
            > after_decision["historyRevision"].as_u64().unwrap()
    );
    assert_eq!(
        rill_intelligence::neural::attention_forward_calls(),
        attention_before,
        "history pooling must not touch the attention implementation"
    );
}

#[test]
fn history_pooling_configuration_is_fail_closed() {
    let learner = || SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    let pooling_config = |intelligence: Value| {
        let mut config = config("historyPooling", intelligence);
        config.residual_heuristic = false;
        config
    };

    // A pooling control without its own signed model identity is not a model.
    assert!(AdaptiveRuntimeEngineV1::new(pooling_config(json!({"seed": 5})), learner()).is_err());
    // Temporal encoder/head state belongs to T1/T2 and must not be reinterpreted.
    assert!(
        AdaptiveRuntimeEngineV1::new(
            pooling_config(json!({
                "seed": 5,
                "poolingState": pooling_state(),
                "encoderState": {"params": []},
            })),
            learner(),
        )
        .is_err()
    );
    // The frozen control cannot opt into an online head.
    assert!(
        AdaptiveRuntimeEngineV1::new(
            pooling_config(json!({
                "seed": 5,
                "poolingState": pooling_state(),
                "onlineHead": true,
            })),
            learner(),
        )
        .is_err()
    );
    // Attention pooling modes are a different representation.
    assert!(
        AdaptiveRuntimeEngineV1::new(
            pooling_config(json!({
                "seed": 5,
                "poolingState": pooling_state(),
                "poolMode": "mean",
            })),
            learner(),
        )
        .is_err()
    );
    // T1/T2 keep their encoder identity and reject pooling state.
    let mut t1 = config(
        "temporalT1",
        json!({"seed": 5, "poolingState": pooling_state()}),
    );
    t1.residual_heuristic = false;
    assert!(AdaptiveRuntimeEngineV1::new(t1, learner()).is_err());
}

#[test]
fn history_pooling_accepts_parameters_without_state() {
    let pooler = rill_intelligence::neural::HistoryPooler::new(7).unwrap();
    let mut config = config(
        "historyPooling",
        json!({
            "seed": 7,
            "poolMode": "noAttentionPool",
            "poolingParameters": pooler.parameters(),
        }),
    );
    config.residual_heuristic = false;
    let engine = engine_with_config(config);
    initialize(&engine);
    let receipt = decide(&engine, 1, 100);
    assert!(receipt.decision_id.is_some());
    let evidence = neural(&engine);
    assert_eq!(evidence["poolingUpdates"], 0);
    assert_ne!(evidence["poolingSha256"], json!(EMPTY_SHA));
}
