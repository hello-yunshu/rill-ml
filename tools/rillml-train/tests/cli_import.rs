use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};

fn temp_dir(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "rillml-train-cli-{name}-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&path).unwrap();
    path
}

fn features() -> Vec<f64> {
    let mut f = vec![
        0.12, 0.55, 0.96, 0.96, 0.10, 0.64, 0.52, 0.48, 0.30, 0.15, 0.19, 0.87, 0.0576, 0.03,
        0.096, 0.0988, 0.264, 0.4176, 0.048, 0.0261, 0.1044, 0.165, 0.036, 0.2304,
    ];
    f[12..].copy_from_slice(&[
        0.0576, 0.03, 0.096, 0.0988, 0.264, 0.4176, 0.048, 0.0261, 0.1044, 0.165, 0.036, 0.2304,
    ]);
    f
}

fn row(scenario: &str, action: &str, source: &str) -> Value {
    let features = features();
    let target = if source == "math_positive" {
        0.15 + 0.42 * features[7] - 0.25 * features[14] - 0.30 * features[15] + 0.18 * features[17]
    } else {
        0.5
    };
    json!({
        "schema": "routing-supervision-v4",
        "feature_id": "routing-features-v4-24",
        "reward_spec": "routing-utility-v4",
        "scenario_id": scenario,
        "action_id": action,
        "features": features,
        "target": target,
        "weight": 1.0,
        "source": source,
    })
}

fn write_rows(path: &Path, rows: &[Value]) {
    let mut bytes = Vec::new();
    for row in rows {
        bytes.extend(serde_json::to_vec(row).unwrap());
        bytes.push(b'\n');
    }
    fs::write(path, bytes).unwrap();
}

fn train(output: &Path, inputs: &[&Path], extra: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rillml-train"));
    command
        .arg("--output-dir")
        .arg(output)
        .arg("--label")
        .arg("h09-cli-test")
        .arg("--source-sha")
        .arg("e1757aebaea4cfccb446d95cc96ac72fe37a000f");
    for input in inputs {
        command.arg("--input").arg(input);
    }
    command.args(extra).output().unwrap()
}

#[test]
fn duplicate_across_files_fails_before_output_exists() {
    let temp = temp_dir("duplicate");
    let a = temp.join("a.jsonl");
    let b = temp.join("b.jsonl");
    write_rows(&a, &[row("same", "fast", "agent_authored")]);
    write_rows(&b, &[row("same", "fast", "agent_authored")]);
    let output = temp.join("new-output");
    let result = train(&output, &[&a, &b], &[]);
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("duplicate global"), "{stderr}");
    assert!(!output.exists(), "failed import published output");
    fs::remove_dir_all(temp).unwrap();
}

#[test]
fn routing_and_control_cannot_be_mixed_without_explicit_mode() {
    let temp = temp_dir("mixed");
    let routing = temp.join("routing.jsonl");
    let control = temp.join("control.jsonl");
    write_rows(&routing, &[row("routing-1", "fast", "agent_authored")]);
    write_rows(&control, &[row("math-1", "candidate", "math_positive")]);
    let output = temp.join("new-output");
    let result = train(&output, &[&routing, &control], &[]);
    assert!(!result.status.success());
    assert!(!output.exists());

    let result = train(
        &temp.join("explicit"),
        &[&control],
        &["--data-mode", "routing"],
    );
    assert!(!result.status.success());
    assert!(!temp.join("explicit").exists());
    fs::remove_dir_all(temp).unwrap();
}

#[test]
fn cold_start_manifest_binds_zero_update_state() {
    let temp = temp_dir("cold");
    let output = temp.join("cold-out");
    let result = Command::new(env!("CARGO_BIN_EXE_rillml-train"))
        .arg("--cold-start")
        .arg("--output-dir")
        .arg(&output)
        .arg("--label")
        .arg("h09-cold")
        .arg("--source-sha")
        .arg("e1757aebaea4cfccb446d95cc96ac72fe37a000f")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let manifest: Value =
        serde_json::from_slice(&fs::read(output.join("training-manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["learningUpdates"], 0);
    assert_eq!(manifest["coldStart"], true);
    assert_eq!(manifest["restore"]["validated"], true);
    let state = fs::read(output.join("student-state.json")).unwrap();
    let state_json = std::str::from_utf8(&state).unwrap();
    let restored = rill_ml::adaptive::SharedLearnerV1::from_json(state_json).unwrap();
    assert_eq!(restored.learning_updates(), 0);
    assert_eq!(restored.feature_count(), 24);
    fs::remove_dir_all(temp).unwrap();
}
