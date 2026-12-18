//! End-to-end lifecycle tests for the opt-in intelligence runtime bridge.
//!
//! These tests exercise the production IPC v3 engine, not the research harness:
//! explicit opt-in model loading, decision, delayed feedback, learning,
//! persistence, process restart, migration, rollback, partition isolation,
//! duplicate/out-of-order feedback and fail-closed fallbacks.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use rill_intelligence::bandit::{BanditConfig, DiscountedLinUcb};
use rill_runtime::{
    IntelligenceConfig, IntelligenceHandler, PartitionScopeV3, StatefulHandlerErrorKindV2,
    StatefulRuntimeConfigV3, StatefulRuntimeEngineV3, StatefulRuntimeSnapshotV3,
    StatefulStateSnapshotV2,
};
use rill_runtime_protocol::v3::{
    EnvelopeV3, IdentityV3, RUNTIME_API_VERSION_V3, ResourceProfileV1, RuntimeErrorCodeV3,
    RuntimeRequestV3, RuntimeResponseBodyV3, RuntimeResponseV3,
};
use serde_json::{Value, json};

/// SHA-256 of `rill_runtime::INTELLIGENCE_FEATURE_SCHEMA`.
const FEATURE_SCHEMA: &str = "3e39d941f4d80ed95fc421bd6e31c2464af241d65b5af340e57104a89c870cdb";
const CONTEXT: usize = 24;

fn model_bytes() -> Vec<u8> {
    let policy = DiscountedLinUcb::new(BanditConfig::default()).expect("policy");
    serde_json::to_vec(&policy).expect("model")
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn handler() -> Arc<IntelligenceHandler> {
    let model = model_bytes();
    Arc::new(
        IntelligenceHandler::load(IntelligenceConfig {
            enabled: true,
            expected_model_sha256: sha256_hex(&model),
            model,
        })
        .expect("handler"),
    )
}

fn build_engine(handler: Arc<IntelligenceHandler>) -> StatefulRuntimeEngineV3 {
    let config = StatefulRuntimeConfigV3::new(
        IdentityV3 {
            name: "test-runtime".into(),
            version: "1.0.0".into(),
        },
        1,
        FEATURE_SCHEMA.into(),
        rill_runtime::INTELLIGENCE_CAPABILITIES
            .iter()
            .map(|item| (*item).to_string())
            .collect(),
        handler.initial_state(),
    )
    .with_resource_profile(ResourceProfileV1::default());
    StatefulRuntimeEngineV3::new(config, handler).expect("engine")
}

fn actions() -> Value {
    let action = |id: &str, value: f64| {
        let mut features = vec![0.0; CONTEXT];
        features[0] = value;
        json!({"id": id, "features": features})
    };
    json!([action("a", 0.1), action("b", 0.9)])
}

fn envelope(partition: &str, id: &str, generation: u64, request: RuntimeRequestV3) -> EnvelopeV3 {
    EnvelopeV3 {
        request_id: id.into(),
        api_version: RUNTIME_API_VERSION_V3,
        client_identity: IdentityV3 {
            name: "test-client".into(),
            version: "1.0.0".into(),
        },
        partition_key: partition.into(),
        capability: Some(
            match request {
                RuntimeRequestV3::Feedback { .. } => "feedback",
                _ => "decide",
            }
            .into(),
        ),
        deadline_unix_ms: None,
        feature_schema_hash: Some(FEATURE_SCHEMA.into()),
        model_generation: 1,
        state_generation: generation,
        payload_limit: 1_048_576,
        request,
    }
}

fn decide(
    engine: &StatefulRuntimeEngineV3,
    partition: &str,
    id: &str,
    generation: u64,
) -> (RuntimeResponseV3, String) {
    let request = RuntimeRequestV3::Decide {
        context: json!({"actions": actions()}),
        deterministic_seed: Some(7),
    };
    let response = engine.handle_at(envelope(partition, id, generation, request), 1_000);
    let selected = match &response.response {
        RuntimeResponseBodyV3::Result { output } => output
            .get("selectedActionId")
            .and_then(Value::as_str)
            .expect("selected action")
            .to_string(),
        other => panic!("unexpected decide response: {other:?}"),
    };
    (response, selected)
}

#[allow(clippy::too_many_arguments)]
fn feedback(
    engine: &StatefulRuntimeEngineV3,
    partition: &str,
    id: &str,
    generation: u64,
    decision_id: &str,
    selected: &str,
    reward: f64,
    outcome_time_ms: u64,
) -> RuntimeResponseV3 {
    let request = RuntimeRequestV3::Feedback {
        decision_id: decision_id.into(),
        selected_action_id: selected.into(),
        reward: Some(reward),
        outcome_time_ms,
        generation: 1,
        feedback_id: None,
        transaction_id: None,
        observed_at_ms: None,
        window_ms: None,
        validity: None,
        topology_generation: None,
        reward_definition: None,
    };
    engine.handle_at(envelope(partition, id, generation, request), 2_000)
}

/// `Inspect` is itself a committed request, so it returns the generation the
/// next request must present.
fn inspect(engine: &StatefulRuntimeEngineV3, partition: &str, generation: u64) -> (Value, u64) {
    let response = engine.handle_at(
        envelope(
            partition,
            "inspect",
            generation,
            RuntimeRequestV3::Inspect {},
        ),
        3_000,
    );
    let next = response.state_generation;
    match response.response {
        RuntimeResponseBodyV3::Inspection { summary } => (summary, next),
        other => panic!("unexpected inspect response: {other:?}"),
    }
}

fn error_code(response: &RuntimeResponseV3) -> Option<RuntimeErrorCodeV3> {
    match &response.response {
        RuntimeResponseBodyV3::Error { error } => Some(error.code),
        _ => None,
    }
}

#[test]
fn decide_feedback_persist_and_restart() {
    let engine = build_engine(handler());
    let (response, selected) = decide(&engine, "p1", "d1", 0);
    assert_eq!(response.state_generation, 1);
    let learned = feedback(&engine, "p1", "f1", 1, "d1", &selected, 0.75, 10);
    assert!(matches!(
        learned.response,
        RuntimeResponseBodyV3::Result { .. }
    ));
    let generation = learned.state_generation;
    let (summary, _) = inspect(&engine, "p1", generation);
    assert_eq!(summary["handler"]["updates"], 1);

    let snapshot = engine.snapshot_runtime().expect("snapshot");
    let restored_generation = snapshot
        .partitions
        .iter()
        .find(|partition| partition.partition_key == "p1")
        .expect("partition")
        .handler_snapshot
        .state_generation;
    let restored = build_engine(handler());
    restored.restore_runtime(snapshot).expect("restore");
    let before_restart = inspect(&restored, "p1", restored_generation).1;
    let (after, next_generation) = inspect(&restored, "p1", before_restart);
    assert_eq!(after["handler"]["updates"], 1);
    assert_eq!(
        after["handler"]["modelSha256"],
        summary["handler"]["modelSha256"]
    );
    // Learned state is usable for the next decision after the restart.
    let (next, _) = decide(&restored, "p1", "d2", next_generation);
    assert_eq!(next.state_generation, next_generation + 1);
}

#[test]
fn duplicate_and_unknown_feedback_are_rejected() {
    let engine = build_engine(handler());
    let (_, selected) = decide(&engine, "p1", "d1", 0);
    let ok = feedback(&engine, "p1", "f1", 1, "d1", &selected, 0.5, 10);
    assert!(matches!(ok.response, RuntimeResponseBodyV3::Result { .. }));
    let duplicate = feedback(&engine, "p1", "f2", 2, "d1", &selected, 0.5, 11);
    assert_eq!(
        error_code(&duplicate),
        Some(RuntimeErrorCodeV3::DuplicateFeedback)
    );
    // Out-of-order feedback against a decision that is not pending in this
    // partition is refused and leaves the state generation unchanged.
    let generation = duplicate.state_generation;
    let unknown = feedback(
        &engine, "p1", "f3", generation, "missing", &selected, 0.5, 12,
    );
    assert!(error_code(&unknown).is_some());
    assert_eq!(unknown.state_generation, generation);
}

#[test]
fn partitions_are_isolated() {
    let engine = build_engine(handler());
    let (_, selected) = decide(&engine, "p1", "d1", 0);
    let learned = feedback(&engine, "p1", "f1", 1, "d1", &selected, 0.9, 10);
    assert_eq!(
        inspect(&engine, "p1", learned.state_generation).0["handler"]["updates"],
        1
    );
    // A different partition starts from the initial generation and state.
    let (other, _) = decide(&engine, "p2", "d1", 0);
    assert_eq!(
        inspect(&engine, "p2", other.state_generation).0["handler"]["updates"],
        0
    );
}

#[test]
fn corrupt_state_is_rejected_and_previous_good_is_kept() {
    let engine = build_engine(handler());
    let (_, selected) = decide(&engine, "p1", "d1", 0);
    let learned = feedback(&engine, "p1", "f1", 1, "d1", &selected, 0.5, 10);
    let scope = PartitionScopeV3::new("test-client", "p1");
    // A snapshot with the *current* schema version but unparseable state bytes
    // reaches the JSON/checksum validation instead of failing on the version.
    let corrupt = StatefulStateSnapshotV2::new(3, 9, b"{\"schemaVersion\":1,".to_vec());
    assert!(engine.restore_partition_snapshot(&scope, corrupt).is_err());
    // The current good state is still usable.
    assert_eq!(
        inspect(&engine, "p1", learned.state_generation).0["handler"]["updates"],
        1
    );
}

#[test]
fn bad_model_digest_fails_closed() {
    let model = model_bytes();
    let error = IntelligenceHandler::load(IntelligenceConfig {
        enabled: true,
        expected_model_sha256: "0".repeat(64),
        model,
    })
    .unwrap_err();
    assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidModel);
}

/// Handler payload written by the version-1 schema: a bare bandit policy.
fn legacy_v1_state(updates: u64) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schemaVersion": 1,
        "policy": serde_json::from_slice::<Value>(&model_bytes()).expect("policy"),
        "updates": updates,
        "lastNowMs": 10,
    }))
    .expect("legacy v1 state")
}

/// Handler payload written by the version-2 schema: the tagged policy plus the
/// residual pending log that version 1 did not have.
fn legacy_v2_state(updates: u64) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schemaVersion": 2,
        "policy": {
            "kind": "discounted_lin_ucb",
            "model": serde_json::from_slice::<Value>(&model_bytes()).expect("policy"),
        },
        "updates": updates,
        "lastNowMs": 20,
        "pending": [],
    }))
    .expect("legacy v2 state")
}

/// Both legacy schemas must migrate through the production decode path
/// (`IntelligenceHandler::decode`), not through a test-local migrator, and the
/// migrated state must remain usable for new decisions. The snapshot envelope
/// keeps the current engine-level schema; only the handler payload is older.
fn assert_legacy_state_migrates(state: Vec<u8>, schema: u32) -> u64 {
    let engine = build_engine(handler());
    let scope = PartitionScopeV3::new("test-client", "p1");
    let legacy = StatefulStateSnapshotV2::new(3, 0, state);
    engine
        .restore_partition_snapshot(&scope, legacy)
        .expect("legacy snapshot accepted");
    let (summary, generation) = inspect(&engine, "p1", 0);
    assert_eq!(
        summary["handler"]["updates"], 2,
        "v{schema} state lost its learned updates"
    );
    assert_eq!(
        summary["compatibility"]["stateSchemaVersion"],
        rill_runtime::INTELLIGENCE_STATE_SCHEMA_VERSION,
        "v{schema} state was not migrated to the current schema"
    );
    let (next, _) = decide(&engine, "p1", "d1", generation);
    assert_eq!(next.state_generation, generation + 1);
    generation
}

#[test]
fn legacy_v1_handler_state_migrates_on_restore() {
    assert_legacy_state_migrates(legacy_v1_state(2), 1);
}

#[test]
fn legacy_v2_handler_state_migrates_on_restore() {
    assert_legacy_state_migrates(legacy_v2_state(2), 2);
}

#[test]
fn oversized_model_is_rejected() {
    let mut model = model_bytes();
    model.resize(rill_runtime::MAX_MODEL_BYTES + 1, b' ');
    let error = IntelligenceHandler::load(IntelligenceConfig {
        enabled: true,
        expected_model_sha256: sha256_hex(&model),
        model,
    })
    .unwrap_err();
    assert_eq!(error.kind(), StatefulHandlerErrorKindV2::InvalidModel);
}

struct Process {
    child: Child,
    reader: BufReader<std::process::ChildStdout>,
}

/// Spawn a command for the runtime binary, honouring the cross-architecture
/// gate's `RILL_RUNTIME_EXEC_PREFIX` (see `tests/runtime_process.rs`): a guest
/// that `execve`s a foreign ELF cannot rely on QEMU intercepting the child, so
/// the gate points tests at the host-native QEMU interpreter instead.
fn runtime_command(binary: &Path) -> Command {
    match std::env::var_os("RILL_RUNTIME_EXEC_PREFIX") {
        Some(prefix) if !prefix.is_empty() => {
            let prefix = prefix.to_string_lossy();
            let mut parts = prefix.split_whitespace().map(str::to_owned);
            let mut command =
                Command::new(parts.next().expect("RILL_RUNTIME_EXEC_PREFIX is empty"));
            for part in parts {
                command.arg(part);
            }
            command.arg(binary);
            command
        }
        _ => Command::new(binary),
    }
}

impl Process {
    fn start(binary: &Path, model: &Path, digest: &str, state: &Path) -> Self {
        let mut child = runtime_command(binary)
            .arg("--enabled")
            .arg("--model")
            .arg(model)
            .arg("--model-sha256")
            .arg(digest)
            .arg("--state-dir")
            .arg(state)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn");
        let reader = BufReader::new(child.stdout.take().expect("stdout"));
        Self { child, reader }
    }

    fn request(&mut self, envelope: &EnvelopeV3) -> RuntimeResponseV3 {
        let stdin = self.child.stdin.as_mut().expect("stdin");
        stdin
            .write_all(serde_json::to_vec(envelope).unwrap().as_slice())
            .unwrap();
        stdin.write_all(b"\n").unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        self.reader.read_line(&mut line).expect("read response");
        serde_json::from_str(&line).expect("response json")
    }

    fn stop(mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

#[test]
fn real_process_restart_preserves_learning() {
    let binary = PathBuf::from(env!("CARGO_BIN_EXE_rill-intelligence-runtime"));
    let directory = tempfile::tempdir().expect("tempdir");
    let model_path = directory.path().join("model.json");
    let model = model_bytes();
    std::fs::write(&model_path, &model).unwrap();
    let digest = sha256_hex(&model);
    let state = directory.path().join("state");

    let mut process = Process::start(&binary, &model_path, &digest, &state);
    let decide_request = envelope(
        "p1",
        "d1",
        0,
        RuntimeRequestV3::Decide {
            context: json!({"actions": actions()}),
            deterministic_seed: Some(3),
        },
    );
    let response = process.request(&decide_request);
    let selected = match &response.response {
        RuntimeResponseBodyV3::Result { output } => {
            output["selectedActionId"].as_str().unwrap().to_string()
        }
        other => panic!("unexpected response: {other:?}"),
    };
    let feedback_request = envelope(
        "p1",
        "f1",
        1,
        RuntimeRequestV3::Feedback {
            decision_id: "d1".into(),
            selected_action_id: selected,
            reward: Some(0.8),
            outcome_time_ms: 10,
            generation: 1,
            feedback_id: None,
            transaction_id: None,
            observed_at_ms: None,
            window_ms: None,
            validity: None,
            topology_generation: None,
            reward_definition: None,
        },
    );
    process.request(&feedback_request);
    process.stop();

    // Restart the real process against the persisted snapshot.
    let mut restarted = Process::start(&binary, &model_path, &digest, &state);
    let response = restarted.request(&envelope("p1", "inspect", 2, RuntimeRequestV3::Inspect {}));
    match response.response {
        RuntimeResponseBodyV3::Inspection { summary } => {
            assert_eq!(summary["handler"]["updates"], 1);
            assert_eq!(summary["handler"]["modelSha256"], digest);
        }
        other => panic!("unexpected response after restart: {other:?}"),
    }
    restarted.stop();
}

/// Run the binary to completion and report its exit status and stderr.
fn runtime_exit(binary: &Path, model: &Path, digest: &str, state: &Path) -> (bool, String) {
    let output = runtime_command(binary)
        .arg("--enabled")
        .arg("--model")
        .arg(model)
        .arg("--model-sha256")
        .arg(digest)
        .arg("--state-dir")
        .arg(state)
        .stdin(Stdio::null())
        .output()
        .expect("run runtime");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A snapshot that exists but cannot be parsed must not be replaced by a fresh
/// state: the process refuses to start, the rejected file is left untouched and
/// the last good copy stays restorable.
#[test]
fn corrupt_snapshot_file_is_rejected_without_overwrite() {
    let binary = PathBuf::from(env!("CARGO_BIN_EXE_rill-intelligence-runtime"));
    let directory = tempfile::tempdir().expect("tempdir");
    let model = model_bytes();
    let model_path = directory.path().join("model.json");
    std::fs::write(&model_path, &model).unwrap();
    let digest = sha256_hex(&model);
    let state = directory.path().join("state");
    let snapshot = state.join("runtime-snapshot.json");
    let previous = state.join("runtime-snapshot.previous.json");

    // One committed request is enough: the rollback copy exists from the first run.
    let mut process = Process::start(&binary, &model_path, &digest, &state);
    process.request(&envelope(
        "p1",
        "d1",
        0,
        RuntimeRequestV3::Decide {
            context: json!({"actions": actions()}),
            deterministic_seed: Some(5),
        },
    ));
    process.stop();
    assert!(previous.is_file(), "the last good snapshot must be kept");
    let previous_bytes = std::fs::read(&previous).unwrap();
    assert!(serde_json::from_slice::<Value>(&previous_bytes).is_ok());

    let truncated = b"{\"formatVersion\":1,\"partitions\":[".to_vec();
    std::fs::write(&snapshot, &truncated).unwrap();
    let (started, stderr) = runtime_exit(&binary, &model_path, &digest, &state);
    assert!(!started, "a corrupt snapshot must not start the runtime");
    assert!(
        stderr.contains("refusing to start"),
        "unexpected stderr: {stderr}"
    );
    assert_eq!(
        std::fs::read(&snapshot).unwrap(),
        truncated,
        "the rejected snapshot must be left untouched"
    );
    assert_eq!(
        std::fs::read(&previous).unwrap(),
        previous_bytes,
        "the previous-good copy must be preserved"
    );

    // The retained previous-good snapshot is still restorable by hand.
    std::fs::copy(&previous, &snapshot).unwrap();
    let mut restarted = Process::start(&binary, &model_path, &digest, &state);
    let response = restarted.request(&envelope("p1", "i2", 1, RuntimeRequestV3::Inspect {}));
    assert!(
        matches!(response.response, RuntimeResponseBodyV3::Inspection { .. }),
        "previous-good snapshot did not restore"
    );
    restarted.stop();
}

#[test]
#[ignore = "needs an exported residual model: set RILLML_RESIDUAL_MODEL and RILLML_RESIDUAL_CONFORMANCE"]
fn residual_runtime_matches_training_conformance() {
    let (Ok(model_path), Ok(trace_path)) = (
        std::env::var("RILLML_RESIDUAL_MODEL"),
        std::env::var("RILLML_RESIDUAL_CONFORMANCE"),
    ) else {
        panic!(
            "this test only runs with RILLML_RESIDUAL_MODEL and RILLML_RESIDUAL_CONFORMANCE; \
             run it with `cargo test ... -- --ignored` and an exported model"
        );
    };
    let model = std::fs::read(&model_path).expect("model");
    let digest = sha256_hex(&model);
    let trace: Value =
        serde_json::from_slice(&std::fs::read(&trace_path).expect("trace")).expect("trace json");
    assert_eq!(trace["model_sha256"].as_str().unwrap(), digest);
    let binary = PathBuf::from(env!("CARGO_BIN_EXE_rill-intelligence-runtime"));
    let directory = tempfile::tempdir().expect("tempdir");
    let state = directory.path().join("state");
    let mut process = Process::start(&binary, Path::new(&model_path), &digest, &state);

    let decisions = trace["decisions"].as_array().expect("decisions");
    let mut generation = 0u64;
    let mut first_generation = 0u64;
    for (index, decision) in decisions.iter().enumerate() {
        let context: Vec<f64> = serde_json::from_value(decision["context"].clone()).unwrap();
        let actions = residual_actions(&context);
        let response = process.request(&envelope(
            "p1",
            &format!("c{index}"),
            generation,
            RuntimeRequestV3::Decide {
                context: json!({"actions": actions}),
                deterministic_seed: Some(1),
            },
        ));
        generation = response.state_generation;
        if index == 0 {
            first_generation = generation;
        }
        let output = match response.response {
            RuntimeResponseBodyV3::Result { output } => output,
            other => panic!("unexpected decide response: {other:?}"),
        };
        let expected: Vec<f64> = serde_json::from_value(decision["scores"].clone()).unwrap();
        for (action, expected) in expected.iter().enumerate() {
            let actual = output["scores"][action]["score"].as_f64().unwrap();
            assert!(
                (actual - expected).abs() < 1e-9,
                "decision {index} action {action}: runtime {actual} trace {expected}"
            );
        }
        assert_eq!(output["selectedActionId"], decision["selected"]);
    }

    let update = &trace["update"];
    let selected = update["actionId"].as_str().unwrap();
    let feedback = process.request(&envelope(
        "p1",
        "f0",
        generation,
        RuntimeRequestV3::Feedback {
            decision_id: "c0".into(),
            selected_action_id: selected.into(),
            reward: Some(update["reward"].as_f64().unwrap()),
            outcome_time_ms: 10,
            generation: first_generation,
            feedback_id: None,
            transaction_id: None,
            observed_at_ms: None,
            window_ms: None,
            validity: None,
            topology_generation: None,
            reward_definition: None,
        },
    ));
    match feedback.response {
        RuntimeResponseBodyV3::Result { output } => {
            assert_eq!(
                output["learned"], true,
                "feedback was not applied: {output}"
            );
        }
        other => panic!("unexpected feedback response: {other:?}"),
    }
    generation = feedback.state_generation;

    let context: Vec<f64> = serde_json::from_value(update["context"].clone()).unwrap();
    let response = process.request(&envelope(
        "p1",
        "after",
        generation,
        RuntimeRequestV3::Decide {
            context: json!({"actions": residual_actions(&context)}),
            deterministic_seed: Some(1),
        },
    ));
    let output = match response.response {
        RuntimeResponseBodyV3::Result { output } => output,
        other => panic!("unexpected post-update response: {other:?}"),
    };
    let expected: Vec<f64> = serde_json::from_value(update["scoresAfter"].clone()).unwrap();
    for (action, expected) in expected.iter().enumerate() {
        let actual = output["scores"][action]["score"].as_f64().unwrap();
        assert!(
            (actual - expected).abs() < 1e-9,
            "post-update action {action}: runtime {actual} trace {expected}"
        );
    }
    process.stop();
}

fn residual_actions(context: &[f64]) -> Vec<Value> {
    (0..6)
        .map(|action| {
            let mut features = vec![0.0; 24];
            features[..18].copy_from_slice(&context[..18]);
            features[18 + action] = 1.0;
            json!({"id": format!("a{action}"), "features": features})
        })
        .collect()
}

#[test]
fn runtime_snapshot_round_trips_json() {
    let engine = build_engine(handler());
    decide(&engine, "p1", "d1", 0);
    let snapshot = engine.snapshot_runtime().expect("snapshot");
    let encoded = serde_json::to_vec(&snapshot).unwrap();
    let decoded: StatefulRuntimeSnapshotV3 = serde_json::from_slice(&encoded).unwrap();
    engine.restore_runtime(decoded).expect("restore");
}

fn feedback_request(
    decision_id: &str,
    selected: &str,
    reward: Option<f64>,
    observed_at_ms: u64,
    window_ms: Option<u64>,
    feedback_id: Option<&str>,
    validity: Option<rill_runtime_protocol::v3::FeedbackValidityV3>,
) -> RuntimeRequestV3 {
    RuntimeRequestV3::Feedback {
        decision_id: decision_id.into(),
        selected_action_id: selected.into(),
        reward,
        outcome_time_ms: observed_at_ms,
        generation: 1,
        feedback_id: feedback_id.map(str::to_owned),
        transaction_id: None,
        observed_at_ms: Some(observed_at_ms),
        window_ms,
        validity,
        topology_generation: None,
        reward_definition: Some("test.reward.v1".into()),
    }
}

#[test]
fn feedback_null_zero_window_and_duplicate_semantics() {
    use rill_runtime_protocol::v3::FeedbackValidityV3;

    let engine = build_engine(handler());

    // 1) null reward is a missing observation: completed but never trained.
    let (decision, selected) = decide(&engine, "p1", "d1", 0);
    let mut generation = decision.state_generation;
    let response = engine.handle_at(
        envelope(
            "p1",
            "f-null",
            generation,
            feedback_request("d1", &selected, None, 1_500, None, Some("fb-null"), None),
        ),
        2_000,
    );
    generation = response.state_generation;
    match response.response {
        RuntimeResponseBodyV3::Result { output } => {
            assert_eq!(output["learned"], false);
            assert_eq!(output["outcome"], "missing");
        }
        other => panic!("unexpected null-reward response: {other:?}"),
    }

    // 2) a measured numeric zero is a real update, distinct from null.
    let (decision, selected) = decide(&engine, "p1", "d2", generation);
    generation = decision.state_generation;
    let response = engine.handle_at(
        envelope(
            "p1",
            "f-zero",
            generation,
            feedback_request(
                "d2",
                &selected,
                Some(0.0),
                1_600,
                None,
                Some("fb-zero"),
                None,
            ),
        ),
        2_000,
    );
    generation = response.state_generation;
    match response.response {
        RuntimeResponseBodyV3::Result { output } => assert_eq!(output["learned"], true),
        other => panic!("unexpected zero-reward response: {other:?}"),
    }

    // 3) duplicate feedback ids never produce a second update.
    let (decision, selected) = decide(&engine, "p1", "d3", generation);
    generation = decision.state_generation;
    let response = engine.handle_at(
        envelope(
            "p1",
            "f-dup-1",
            generation,
            feedback_request(
                "d3",
                &selected,
                Some(0.5),
                1_700,
                None,
                Some("fb-dup"),
                None,
            ),
        ),
        2_000,
    );
    generation = response.state_generation;
    let duplicate = engine.handle_at(
        envelope(
            "p1",
            "f-dup-2",
            generation,
            feedback_request(
                "d3",
                &selected,
                Some(0.5),
                1_700,
                None,
                Some("fb-dup"),
                None,
            ),
        ),
        2_000,
    );
    assert_eq!(
        error_code(&duplicate),
        Some(RuntimeErrorCodeV3::DuplicateFeedback)
    );

    // 4) an immature window is retryable and does not complete the decision.
    let (decision, selected) = decide(&engine, "p1", "d4", generation);
    generation = decision.state_generation;
    let immature = engine.handle_at(
        envelope(
            "p1",
            "f-early",
            generation,
            feedback_request(
                "d4",
                &selected,
                Some(0.4),
                1_800,
                Some(60_000),
                Some("fb-window"),
                None,
            ),
        ),
        2_000,
    );
    match &immature.response {
        RuntimeResponseBodyV3::Result { output } => {
            assert_eq!(output["learned"], false);
            assert_eq!(output["reason"], "window_not_matured");
            assert_eq!(output["retryable"], true);
        }
        other => panic!("unexpected immature response: {other:?}"),
    }
    assert_eq!(
        immature.state_generation, generation,
        "retry must not commit"
    );

    // Same decision id becomes learnable once the declared window matured.
    let mature = engine.handle_at(
        envelope(
            "p1",
            "f-mature",
            generation,
            feedback_request(
                "d4",
                &selected,
                Some(0.4),
                61_000,
                Some(60_000),
                Some("fb-window"),
                None,
            ),
        ),
        62_000,
    );
    generation = mature.state_generation;
    match mature.response {
        RuntimeResponseBodyV3::Result { output } => assert_eq!(output["learned"], true),
        other => panic!("unexpected mature response: {other:?}"),
    }

    // 5) invalid validity is retained without training.
    let (decision, selected) = decide(&engine, "p1", "d5", generation);
    generation = decision.state_generation;
    let invalid = engine.handle_at(
        envelope(
            "p1",
            "f-invalid",
            generation,
            feedback_request(
                "d5",
                &selected,
                Some(0.9),
                1_900,
                None,
                Some("fb-invalid"),
                Some(FeedbackValidityV3::Invalid),
            ),
        ),
        2_000,
    );
    generation = invalid.state_generation;
    match invalid.response {
        RuntimeResponseBodyV3::Result { output } => assert_eq!(output["outcome"], "invalid"),
        other => panic!("unexpected invalid response: {other:?}"),
    }

    // 6) unknown decision ids are explicit, not internal errors.
    let unknown = engine.handle_at(
        envelope(
            "p1",
            "f-unknown",
            generation,
            feedback_request("never-decided", "a", Some(1.0), 2_000, None, None, None),
        ),
        2_000,
    );
    assert_eq!(
        error_code(&unknown),
        Some(RuntimeErrorCodeV3::UnknownDecision)
    );

    let (summary, _) = inspect(&engine, "p1", generation);
    // Only the zero, duplicate-first and mature feedback updated the policy.
    assert_eq!(summary["handler"]["updates"], 3);
    assert_eq!(summary["outcomeCounts"]["missing"], 1);
    assert_eq!(summary["outcomeCounts"]["learned"], 3);
    assert_eq!(summary["outcomeCounts"]["invalid"], 1);
    assert_eq!(summary["compatibility"]["featureDimensions"], 24);
    assert_eq!(summary["compatibility"]["stateSchemaVersion"], 3);
    assert_eq!(summary["pendingDecisions"], 0);
}
