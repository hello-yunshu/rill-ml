//! Real ABI2 component execution. Requires the exact component built by CI:
//! cd handlers/test-adaptive-learner-v2 && cargo build --release --target wasm32-unknown-unknown
//! wasm-tools component new ... -o ../../../target/test-adaptive-learner-v2.wasm
#![cfg(feature = "wasm")]

use std::{collections::BTreeMap, path::PathBuf};

use rill_ml::OnlineRegressor;
use rill_ml::adaptive::SharedLearnerV1;
use rill_runtime::{StatefulHandlerMetadataV2, StatefulHandlerV2, WasmStatefulHandlerV2};
use serde_json::json;
use sha2::{Digest, Sha256};

/// Raw component SHA-256. The signed `.previewpack` ZIP has a different hash
/// (`8f6e96559a6e055fae1978bf672be01ac94b58045b94a897862308c9f03425bc`).
const COMPONENT_SHA: &str = "54f6b3939294a063bd301ad6a25200c0820960e1e451db89052b037ec0454d4a";

fn component() -> Vec<u8> {
    let path = std::env::var("ADAPTIVE_LEARNER_V2_WASM")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-adaptive-learner-v2.wasm")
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
    if std::env::var("RILL_RUN_WASM_FIXTURE_TESTS").as_deref() != Ok("1") {
        panic!("RILL_RUN_WASM_FIXTURE_TESTS=1 is mandatory; skipping real WASM is not accepted");
    }
    let bytes = component();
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
    if std::env::var("RILL_RUN_WASM_FIXTURE_TESTS").as_deref() != Ok("1") {
        panic!("RILL_RUN_WASM_FIXTURE_TESTS=1 is mandatory");
    }
    let bytes = component();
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
    if std::env::var("RILL_RUN_WASM_FIXTURE_TESTS").as_deref() != Ok("1") {
        panic!("RILL_RUN_WASM_FIXTURE_TESTS=1 is mandatory");
    }
    let bytes = component();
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
