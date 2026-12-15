//! Real ABI2 component execution. Requires the exact component built by CI:
//! cd handlers/test-adaptive-learner-v2 && cargo build --release --target wasm32-unknown-unknown
//! wasm-tools component new ... -o ../../../target/test-adaptive-learner-v2.wasm
#![cfg(feature = "wasm")]

use std::{cell::Cell, collections::BTreeMap, path::PathBuf, sync::Arc};

use rill_ml::OnlineRegressor;
use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveLearnerExecutorV1, AdaptiveMethodV1, AdaptiveOutcomeV1,
    AdaptiveReplyV1, AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1,
    AdaptiveViewV1, MAX_MEMORY_BYTES, MAX_TABLE_ELEMENTS, PREVIEW_ADAPTIVE_CAPABILITY_V1,
    PreviewHandlerManifestV1, STATEFUL_CONFIGURE_FUEL, STATEFUL_EPOCH_DEADLINE,
    STATEFUL_HANDLE_FUEL, StatefulHandlerMetadataV2, StatefulHandlerV2, TrustStore,
    WasmAdaptiveLearnerExecutorV1, WasmStatefulHandlerV2, adaptive_decide_request_id,
    build_signed_preview_handler_pack_v1, load_preview_handler_pack_v1, routing_heuristic_v4,
};
use serde_json::json;
use sha2::{Digest, Sha256};

/// Raw component SHA-256. The signed `.previewpack` ZIP has a different hash
/// (`8f6e96559a6e055fae1978bf672be01ac94b58045b94a897862308c9f03425bc`).
const COMPONENT_SHA: &str = "458d68bca15ab7d453e1414d5f88e11ed8854f6860838b4ddc7aaa632f12d13d";

fn component() -> Vec<u8> {
    let path = std::env::var("ADAPTIVE_LEARNER_V2_WASM")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
                "../../handlers/test-adaptive-learner-v2/fixtures/test-adaptive-learner-v2.wasm",
            )
        });
    let bytes = std::fs::read(&path).unwrap_or_else(|error| {
        panic!("read {}: {error}; build the real component", path.display())
    });
    assert_eq!(
        hex::encode(Sha256::digest(&bytes)),
        COMPONENT_SHA,
        "component identity changed; update only after deliberate fixture review"
    );
    bytes
}

fn require_real_fixture() {
    let committed_fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../handlers/test-adaptive-learner-v2/fixtures/test-adaptive-learner-v2.wasm");
    let explicit_opt_in = std::env::var("RILL_RUN_WASM_FIXTURE_TESTS").as_deref() == Ok("1");
    assert!(
        explicit_opt_in || committed_fixture.is_file(),
        "the SHA-pinned committed adaptive component or RILL_RUN_WASM_FIXTURE_TESTS=1 is required; skipping real WASM is not accepted"
    );
}

fn authenticated_component() -> Vec<u8> {
    let bytes = component();
    let signing = ed25519_dalek::SigningKey::from_bytes(&[0x48; 32]);
    let digest = hex::encode(Sha256::digest(&bytes));
    let manifest = PreviewHandlerManifestV1 {
        format_version: 1,
        kind: "rillml-preview-stateful-handler".into(),
        id: "rillml.test.adaptive-learner-v2".into(),
        version: "1.9.0-preview".into(),
        min_runtime_version: env!("CARGO_PKG_VERSION").into(),
        publisher_key_id: "h12-ephemeral-test-key".into(),
        capability: PREVIEW_ADAPTIVE_CAPABILITY_V1.into(),
        handler_api_version: 2,
        state_schema_version: 1,
        module_sha256: digest,
        module_size: bytes.len() as u64,
    };
    let pack = build_signed_preview_handler_pack_v1(&manifest, &bytes, &signing).unwrap();
    let trust = TrustStore(BTreeMap::from([(
        manifest.publisher_key_id.clone(),
        signing.verifying_key(),
    )]));
    let pack_len = pack.len();
    let loaded = load_preview_handler_pack_v1(std::io::Cursor::new(pack), &trust)
        .expect("signed ABI2 fixture must verify");
    assert_eq!(loaded.module, bytes);

    // A different trust domain and one-byte post-signing mutation both fail.
    let wrong_trust = TrustStore(BTreeMap::from([(
        manifest.publisher_key_id.clone(),
        ed25519_dalek::SigningKey::from_bytes(&[0x49; 32]).verifying_key(),
    )]));
    let forged = build_signed_preview_handler_pack_v1(&manifest, &bytes, &signing).unwrap();
    assert!(load_preview_handler_pack_v1(std::io::Cursor::new(forged), &wrong_trust).is_err());
    let mut mutated = bytes.clone();
    mutated[bytes.len() / 2] ^= 1;
    let mut wrong_manifest = manifest;
    wrong_manifest.module_sha256 = hex::encode(Sha256::digest(&mutated));
    wrong_manifest.module_size = mutated.len() as u64;
    // A manifest that does not authenticate the exact module cannot build.
    // COMPONENT_SHA separately prevents deliberate fixture replacement.
    let mismatched = build_signed_preview_handler_pack_v1(&wrong_manifest, &bytes, &signing);
    assert!(mismatched.is_err());
    eprintln!(
        "signed fixture verified; pack bytes={}, module SHA-256={}",
        pack_len, loaded.manifest.module_sha256
    );
    loaded.module
}

fn metadata() -> StatefulHandlerMetadataV2 {
    StatefulHandlerMetadataV2 {
        id: "rillml.test.adaptive-learner-v2".into(),
        version: "1.9.0-preview".into(),
        api_version: 2,
        capabilities: vec![rill_runtime::PREVIEW_ADAPTIVE_CAPABILITY_V1.into()],
        state_schema_version: 1,
    }
}

fn features() -> Vec<f64> {
    vec![
        0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9, 0.32, 0.15, 0.04, 0.04, 0.64,
        0.72, 0.24, 0.135, 0.36, 0.4, 0.2, 0.64,
    ]
}

#[test]
fn native_wasm_native_learning_roundtrip() {
    require_real_fixture();
    let bytes = authenticated_component();
    let mut native = SharedLearnerV1::new(24, Default::default()).unwrap();
    native.learn(&features(), 0.42).unwrap();
    let initial = native.to_json().unwrap();
    let handler =
        WasmStatefulHandlerV2::new(&bytes, metadata(), &serde_json::from_str(&initial).unwrap())
            .unwrap();

    let predict_event =
        serde_json::to_vec(&json!({"method":"predict","features":features()})).unwrap();
    let predicted = handler
        .handle(&predict_event, initial.as_bytes(), Some(7))
        .unwrap();
    assert_eq!(predicted.next_state, initial.as_bytes());
    let predicted_json = &predicted.output;
    let wasm_prediction = predicted_json["prediction"].as_f64().unwrap();
    let native_prediction = native.predict(&features()).unwrap();
    assert!(
        (wasm_prediction - native_prediction).abs() <= 1e-12,
        "{wasm_prediction} vs {native_prediction}"
    );

    let learn_event =
        serde_json::to_vec(&json!({"method":"learn","features":features(),"reward":0.77})).unwrap();
    let learned = handler
        .handle(&learn_event, initial.as_bytes(), Some(7))
        .unwrap();
    let wasm_state = std::str::from_utf8(&learned.next_state).unwrap();
    let wasm_restored = SharedLearnerV1::from_json(wasm_state).unwrap();
    native.learn(&features(), 0.77).unwrap();
    assert_eq!(wasm_restored.learning_updates(), native.learning_updates());
    assert_eq!(
        wasm_restored.model().samples_seen(),
        native.model().samples_seen()
    );
    for (a, b) in wasm_restored
        .model()
        .weights()
        .iter()
        .zip(native.model().weights())
    {
        assert!((a - b).abs() <= 1e-12, "weight mismatch: {a} vs {b}");
    }
    assert!((wasm_restored.model().intercept() - native.model().intercept()).abs() <= 1e-12);

    // Native restore of the bytes produced inside the real component.
    let roundtrip = SharedLearnerV1::from_json(wasm_state).unwrap();
    assert_eq!(roundtrip.learning_updates(), 2);
    let next_prediction = handler
        .handle(&predict_event, learned.next_state.as_slice(), Some(8))
        .unwrap();
    let next_json = &next_prediction.output;
    assert!(
        (next_json["prediction"].as_f64().unwrap() - roundtrip.predict(&features()).unwrap()).abs()
            <= 1e-12
    );
}

#[test]
fn interleaved_scope_payloads_cannot_leak_hidden_guest_state() {
    require_real_fixture();
    let bytes = authenticated_component();
    let mut learner_a = SharedLearnerV1::new(24, Default::default()).unwrap();
    let mut learner_b = SharedLearnerV1::new(24, Default::default()).unwrap();
    learner_a.learn(&features(), 0.1).unwrap();
    learner_b.learn(&features(), -0.2).unwrap();
    let state_a = learner_a.to_json().unwrap();
    let state_b = learner_b.to_json().unwrap();
    assert_ne!(state_a, state_b);
    let handler =
        WasmStatefulHandlerV2::new(&bytes, metadata(), &serde_json::from_str(&state_a).unwrap())
            .unwrap();
    let predict = serde_json::to_vec(&json!({"method":"predict","features":features()})).unwrap();
    let prediction_b_before = handler
        .handle(&predict, state_b.as_bytes(), Some(1))
        .unwrap();
    assert_eq!(prediction_b_before.next_state, state_b.as_bytes());

    let learn_a =
        serde_json::to_vec(&json!({"method":"learn","features":features(),"reward":0.9})).unwrap();
    let learned_a = handler
        .handle(&learn_a, state_a.as_bytes(), Some(2))
        .unwrap();
    assert_ne!(learned_a.next_state, state_a.as_bytes());

    // Same component instance, immediately called with B's durable payload:
    // there is no ambient or instance-global learner state to leak A into B.
    let prediction_b_after = handler
        .handle(&predict, state_b.as_bytes(), Some(3))
        .unwrap();
    assert_eq!(prediction_b_after.next_state, state_b.as_bytes());
    assert_eq!(prediction_b_after.output, prediction_b_before.output);
    let expected_b = learner_b.predict(&features()).unwrap();
    assert!(
        (prediction_b_after.output["prediction"].as_f64().unwrap() - expected_b).abs() <= 1e-12
    );
}

#[test]
fn rejects_bad_state_and_event_without_ambient_imports() {
    require_real_fixture();
    let bytes = authenticated_component();
    let native = SharedLearnerV1::new(24, Default::default()).unwrap();
    let initial = native.to_json().unwrap();
    let handler =
        WasmStatefulHandlerV2::new(&bytes, metadata(), &serde_json::from_str(&initial).unwrap())
            .unwrap();
    let event = serde_json::to_vec(&json!({"method":"predict","features":features()})).unwrap();
    assert!(handler.handle(&event, b"not-json", None).is_err());
    let mut bad = features();
    bad[12] += 0.5;
    let bad_event = serde_json::to_vec(&json!({"method":"predict","features":bad})).unwrap();
    assert!(
        handler
            .handle(&bad_event, initial.as_bytes(), None)
            .is_err()
    );
    let _ = BTreeMap::<String, String>::new();
}

fn assert_native_state_close(expected: &SharedLearnerV1, actual: &SharedLearnerV1) {
    fn compare(expected: &serde_json::Value, actual: &serde_json::Value, path: &str) {
        match (expected, actual) {
            (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
                assert_eq!(a.len(), b.len(), "object keys at {path}");
                for (key, value) in a {
                    compare(value, &b[key], &format!("{path}.{key}"));
                }
            }
            (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
                assert_eq!(a.len(), b.len(), "array length at {path}");
                for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    compare(x, y, &format!("{path}[{index}]"));
                }
            }
            (serde_json::Value::Number(a), serde_json::Value::Number(b)) => {
                if a.as_u64().is_some() {
                    assert_eq!(a.as_u64(), b.as_u64(), "integer at {path}");
                } else {
                    let a = a.as_f64().unwrap();
                    let b = b.as_f64().unwrap();
                    assert!(
                        (a - b).abs() <= 1e-12 + 1e-12 * a.abs().max(1.0),
                        "float at {path}: {a} vs {b}"
                    );
                }
            }
            _ => assert_eq!(expected, actual, "value at {path}"),
        }
    }
    compare(
        &serde_json::from_str(&expected.to_json().unwrap()).unwrap(),
        &serde_json::from_str(&actual.to_json().unwrap()).unwrap(),
        "$",
    );
}

fn executor(bytes: &[u8], learner: &SharedLearnerV1) -> WasmAdaptiveLearnerExecutorV1 {
    let model: serde_json::Value = serde_json::from_str(&learner.to_json().unwrap()).unwrap();
    let handler = WasmStatefulHandlerV2::new(bytes, metadata(), &model).unwrap();
    WasmAdaptiveLearnerExecutorV1::new(handler)
}

#[test]
fn executor_enforces_native_sequence_counts_configuration_and_zero_weight() {
    require_real_fixture();
    let bytes = authenticated_component();
    for adagrad in [false, true] {
        for squared in [false, true] {
            let config = SharedLearnerConfigV1 {
                adagrad,
                huber_delta: if squared { None } else { Some(1.0) },
                ..SharedLearnerConfigV1::default()
            };
            let mut native = SharedLearnerV1::new(24, config).unwrap();
            native.learn_weighted(&features(), 0.42, 0.8).unwrap();
            let wasm = executor(&bytes, &native);

            for step in 0..6 {
                let weight = if step == 2 {
                    0.0
                } else {
                    0.6 + step as f64 * 0.07
                };
                let reward = [-0.31, 0.77, 0.2, 0.91, -0.64, 0.15][step];
                let before = native.clone();
                let returned = wasm.learn(&native, &features(), reward, weight).unwrap();
                if weight > 0.0 && step == 0 {
                    assert!(
                        returned
                            .model()
                            .weights()
                            .iter()
                            .zip(native.model().weights())
                            .any(|(a, b)| (a - b).abs() > 1e-6)
                            || (returned.model().intercept() - native.model().intercept()).abs()
                                > 1e-6,
                        "positive control must produce a nonzero update"
                    );
                }
                native.learn_weighted(&features(), reward, weight).unwrap();
                assert_eq!(returned.learning_updates(), native.learning_updates());
                assert_eq!(
                    returned.model().samples_seen(),
                    native.model().samples_seen()
                );
                assert_native_state_close(&native, &returned);
                if weight == 0.0 {
                    assert_eq!(
                        returned.to_json().unwrap(),
                        before.to_json().unwrap(),
                        "returned zero-weight state at step {step}"
                    );
                    assert_eq!(
                        native.to_json().unwrap(),
                        before.to_json().unwrap(),
                        "Native zero-weight state at step {step}"
                    );
                }
                let predicted = wasm.predict(&returned, &features()).unwrap();
                let expected = native.predict(&features()).unwrap();
                assert!((predicted - expected).abs() <= 1e-12);
            }
        }
    }

    // The zero-weight raw ABI result must preserve the exact canonical bytes,
    // not just reserialize an equivalent state.
    let native = SharedLearnerV1::new(24, Default::default()).unwrap();
    let initial = native.to_json().unwrap();
    let model = serde_json::from_str(&initial).unwrap();
    let handler = WasmStatefulHandlerV2::new(&bytes, metadata(), &model).unwrap();
    let event = serde_json::to_vec(
        &json!({"method":"learn","features":features(),"reward":0.4,"weight":0.0}),
    )
    .unwrap();
    let result = handler.handle(&event, initial.as_bytes(), None).unwrap();
    assert_eq!(result.next_state, initial.as_bytes());
    assert_eq!(result.output["learningUpdates"], 0);

    for (features, target, weight) in [
        (vec![0.2; 23], 0.5, 1.0),
        (features(), f64::NAN, 1.0),
        (features(), 0.5, -1.0),
        (features(), 0.5, f64::NAN),
    ] {
        let error = wasm_error_before_call(&bytes, &native, &features, target, weight);
        assert_eq!(error.code, "learner_rejected", "{error}");
        assert_eq!(native.to_json().unwrap(), initial);
    }
}

fn wasm_error_before_call(
    bytes: &[u8],
    native: &SharedLearnerV1,
    features: &[f64],
    target: f64,
    weight: f64,
) -> rill_runtime::AdaptiveError {
    // A fresh executor is intentionally used here: invalid host-side native
    // prevalidation must not consume or poison a guest call.
    let wasm = executor(bytes, native);
    wasm.learn(native, features, target, weight).unwrap_err()
}

const ATTACK_ENV: &str = "ADAPTIVE_LEARNER_V2_ATTACK_WASM";

const ATTACK_COMPONENT_SHA: &str =
    "1e8593d79bfe2c207b98adcea5e92773587b17731ef425e558baa945a44f03aa";

fn attack_component() -> Vec<u8> {
    require_real_fixture();
    let default_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../handlers/test-adaptive-learner-v2/fixtures/test-adaptive-learner-v2-attack.wasm",
    );
    let path = std::env::var(ATTACK_ENV)
        .map(PathBuf::from)
        .unwrap_or(default_path);
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let digest = hex::encode(Sha256::digest(&bytes));
    assert_eq!(
        digest, ATTACK_COMPONENT_SHA,
        "reviewed attack fixture changed"
    );
    eprintln!(
        "attack component SHA-256: {digest}; limits: memory={MAX_MEMORY_BYTES}, table={MAX_TABLE_ELEMENTS}, handle_fuel={STATEFUL_HANDLE_FUEL}, configure_fuel={STATEFUL_CONFIGURE_FUEL}, epoch_deadline={STATEFUL_EPOCH_DEADLINE}"
    );
    bytes
}

const ATTACK_CASES: &[(u64, &str)] = &[
    (0x3ff0_0000_0000_f001, "wasm_count_mismatch"),
    (0x3ff0_0000_0000_f002, "wasm_count_mismatch"),
    (0x3ff0_0000_0000_f003, "wasm_count_mismatch"),
    (0x3ff0_0000_0000_f004, "wasm_config_mismatch"),
    (0x3ff0_0000_0000_f005, "wasm_config_mismatch"),
    (0x3ff0_0000_0000_f00d, "wasm_config_mismatch"),
    (0x3ff0_0000_0000_f006, "wasm_config_mismatch"),
    (0x3ff0_0000_0000_f00e, "wasm_invalid_state"),
    (0x3ff0_0000_0000_f00f, "wasm_numeric_mismatch"),
    (0x3ff0_0000_0000_f007, "wasm_invalid_state"),
    (0x3ff0_0000_0000_f008, "wasm_invalid_state"),
    (0x3ff0_0000_0000_f009, "wasm_count_mismatch"),
    (0x3ff0_0000_0000_f00c, "wasm_count_mismatch"),
    (0x3ff0_0000_0000_f00a, "wasm_learner_failed"),
];

#[test]
fn malicious_learn_results_fail_closed_and_instance_recovers() {
    let bytes = attack_component();
    for adagrad in [false, true] {
        let config = SharedLearnerConfigV1 {
            adagrad,
            ..SharedLearnerConfigV1::default()
        };
        let mut native = SharedLearnerV1::new(24, config).unwrap();
        native.learn_weighted(&features(), 0.42, 0.8).unwrap();
        let mut wasm = executor(&bytes, &native);
        let before = native.to_json().unwrap();

        for &(bits, expected_code) in ATTACK_CASES {
            let reward = f64::from_bits(bits);
            let error = wasm
                .learn(&native, &features(), reward, 1.0)
                .expect_err("malicious guest result must be rejected");
            assert_eq!(error.code, expected_code, "attack {bits:x}: {error}");
            assert!(!error.retryable || error.code == "wasm_learner_failed");
            eprintln!("attack {bits:x}: {} ({})", error.code, error.message);
            assert_eq!(native.to_json().unwrap(), before);

            // Ordinary invalid results leave the store reusable. A wasmtime
            // trap poisons that instance, so discard and recreate its store
            // (compiled bytes and metadata stay identical) before retry.
            if bits == 0x3ff0_0000_0000_f00a {
                wasm = executor(&bytes, &native);
            }
            let zero = wasm
                .learn(&native, &features(), 0.31, 0.0)
                .expect("zero-weight sample validates without a model update");
            let mut zero_expected = native.clone();
            zero_expected
                .learn_weighted(&features(), 0.31, 0.0)
                .unwrap();
            assert_native_state_close(&zero_expected, &zero);
            assert_eq!(zero.learning_updates(), native.learning_updates());

            let recovered = wasm
                .learn(&native, &features(), 0.31, 0.5)
                .expect("a usable fresh instance must recover after rejection/trap");
            let mut expected = native.clone();
            expected.learn_weighted(&features(), 0.31, 0.5).unwrap();
            assert_native_state_close(&expected, &recovered);
        }
    }
}

fn runtime_config() -> AdaptiveRuntimeConfigV1 {
    let mut config = AdaptiveRuntimeConfigV1::new(
        "h12-test-model".into(),
        "ab".repeat(32),
        "scalar-reward".into(),
    );
    // Match the canonical routing fixture so the sole allowed action is
    // selected rather than deferred by the heuristic gate.
    config.residual_heuristic = true;
    config
}

fn test_scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("h12-host", "partition-a").unwrap()
}

fn decide_rid(scope: &AdaptiveScopeV1, sequence: u64) -> String {
    adaptive_decide_request_id(scope, 1, sequence).unwrap()
}

fn test_view() -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: "h12".into(),
        candidates: vec![AdaptiveCandidateV1 {
            id: "action-a".into(),
            allowed: true,
            features: features(),
        }],
    }
}

fn feedback(decision_id: &str, reward: f64, request_id: &str) -> AdaptiveMethodV1 {
    AdaptiveMethodV1::Feedback {
        decision_id: decision_id.into(),
        action_id: "action-a".into(),
        reward,
        outcome_time_ms: 10,
        outcome: AdaptiveOutcomeV1 {
            quality: 0.9,
            actual_cost: 0.1,
            actual_latency: 0.1,
            sla_timeout: false,
        },
        request_id: request_id.into(),
    }
}

fn decide(engine: &AdaptiveRuntimeEngineV1, scope: &AdaptiveScopeV1, request_id: &str) -> String {
    match engine
        .handle(
            scope,
            request_id,
            AdaptiveMethodV1::Decide {
                view: test_view(),
                probe_allowed: false,
            },
            0,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Decision(receipt) => receipt.decision_id.unwrap(),
        other => panic!("unexpected reply: {other:?}"),
    }
}

#[test]
fn rejected_wasm_learn_is_not_learned_or_committed_and_retry_is_exactly_once() {
    let bytes = attack_component();
    let native = SharedLearnerV1::new(24, Default::default()).unwrap();
    let wasm = Arc::new(executor(&bytes, &native));
    let engine = AdaptiveRuntimeEngineV1::new(runtime_config(), native)
        .unwrap()
        .with_executor(wasm);
    let scope = test_scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let writes = Cell::new(0u64);

    for (index, bits) in [0x3ff0_0000_0000_f001u64, 0x3ff0_0000_0000_f002]
        .into_iter()
        .enumerate()
    {
        let decision_id = decide(&engine, &scope, &decide_rid(&scope, index as u64 + 1));
        let before = engine.inspect(&scope).unwrap();
        let writes_before = writes.get();
        let request_id = format!("feedback-{index}");
        // Runtime learns on reward minus the fixed routing heuristic. Add it
        // back so the attack guest receives the intended finite sentinel.
        let attack_reward = f64::from_bits(bits) + routing_heuristic_v4(&features());
        let error = engine
            .handle(
                &scope,
                &request_id,
                feedback(&decision_id, attack_reward, &request_id),
                10,
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(error.code, "wasm_count_mismatch", "{error}");
        assert_eq!(engine.inspect(&scope).unwrap(), before);
        assert_eq!(writes.get(), writes_before, "failed learn must not persist");

        let receipt = match engine
            .handle(
                &scope,
                &request_id,
                feedback(&decision_id, 0.5, &request_id),
                10,
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            )
            .unwrap()
        {
            AdaptiveReplyV1::Feedback(receipt) => receipt,
            other => panic!("unexpected reply: {other:?}"),
        };
        assert_eq!(receipt.status, "learned");
        assert_eq!(receipt.state.learning_updates, before.learning_updates + 1);
        assert_eq!(writes.get(), writes_before + 1);

        let after_success = engine.inspect(&scope).unwrap();
        let writes_after_success = writes.get();
        let replay = engine
            .handle(
                &scope,
                &request_id,
                feedback(&decision_id, 0.5, &request_id),
                10,
                |_| {
                    writes.set(writes.get() + 1);
                    Ok(())
                },
            )
            .unwrap();
        assert!(matches!(replay, AdaptiveReplyV1::Feedback(_)));
        assert_eq!(engine.inspect(&scope).unwrap(), after_success);
        assert_eq!(writes.get(), writes_after_success);
    }
}

#[test]
fn trapped_feedback_is_atomic_and_fresh_executor_restores_and_learns_once() {
    let bytes = attack_component();
    let native = SharedLearnerV1::new(24, Default::default()).unwrap();
    let wasm = Arc::new(executor(&bytes, &native));
    let engine = AdaptiveRuntimeEngineV1::new(runtime_config(), native)
        .unwrap()
        .with_executor(wasm);
    let scope = test_scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    let decision_id = decide(&engine, &scope, &decide_rid(&scope, 1));
    let before = engine.inspect(&scope).unwrap();
    let snapshot = engine.export_snapshot().unwrap();
    let request_id = "trap-feedback";
    let reward = f64::from_bits(0x3ff0_0000_0000_f00a) + routing_heuristic_v4(&features());
    let error = engine
        .handle(
            &scope,
            request_id,
            feedback(&decision_id, reward, request_id),
            10,
            |_| Ok(()),
        )
        .unwrap_err();
    assert_eq!(error.code, "wasm_learner_failed", "{error}");
    assert_eq!(engine.inspect(&scope).unwrap(), before);

    // A trap poisons the wasmtime store. Model process restart by creating a
    // fresh engine/executor and restoring the exact pre-feedback snapshot;
    // the failed request has no ledger entry and can be retried once.
    let restored = AdaptiveRuntimeEngineV1::new(
        runtime_config(),
        SharedLearnerV1::new(24, Default::default()).unwrap(),
    )
    .unwrap()
    .with_executor(Arc::new(executor(
        &bytes,
        &SharedLearnerV1::new(24, Default::default()).unwrap(),
    )));
    restored.restore_snapshot(snapshot).unwrap();
    assert_eq!(restored.inspect(&scope).unwrap(), before);
    let receipt = match restored
        .handle(
            &scope,
            request_id,
            feedback(&decision_id, 0.5, request_id),
            10,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => receipt,
        other => panic!("unexpected reply: {other:?}"),
    };
    assert_eq!(receipt.status, "learned");
    assert_eq!(receipt.state.learning_updates, before.learning_updates + 1);
    let after = restored.inspect(&scope).unwrap();
    let replay = restored
        .handle(
            &scope,
            request_id,
            feedback(&decision_id, 0.5, request_id),
            10,
            |_| Ok(()),
        )
        .unwrap();
    assert!(matches!(replay, AdaptiveReplyV1::Feedback(_)));
    assert_eq!(restored.inspect(&scope).unwrap(), after);
}
