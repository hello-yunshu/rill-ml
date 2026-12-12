//! Offline Rust supervision trainer. It is not part of the Runtime package and
//! never uses Python, reference weights, or an external model provider.

mod input;

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use clap::Parser;
use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_ml::descriptor::{FeatureConstraint, FeatureDescriptor, FeatureSchema};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use input::{
    DataMode, InputReport, Limits, ModeSelection, ValidationTable, read_supervision_table,
    read_validation,
};

const FEATURE_NAMES: [&str; 24] = [
    "complexity",
    "quality_target",
    "cost_budget",
    "latency_budget",
    "tool_need",
    "cost_weight",
    "latency_weight",
    "ability",
    "specialty",
    "cost",
    "latency",
    "reliability",
    "complexity_x_ability",
    "tool_need_x_specialty",
    "cost_weight_x_cost",
    "latency_weight_x_latency",
    "quality_target_x_ability",
    "ability_x_reliability",
    "tool_need_x_ability",
    "tool_need_x_specialty_x_reliability",
    "complexity_x_reliability",
    "quality_target_x_specialty",
    "complexity_x_specialty",
    "ability_squared",
];

#[derive(Debug, Parser)]
#[command(
    name = "rillml-train",
    version,
    about = "Train real Core RillML supervision snapshots"
)]
struct Cli {
    #[arg(long)]
    input: Vec<PathBuf>,
    /// Emit a validated zero-update learner for the cold-start control.
    #[arg(long)]
    cold_start: bool,
    #[arg(long)]
    validation: Option<PathBuf>,
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    #[arg(long, default_value_t = 0.05)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0.0)]
    l2: f64,
    /// Huber delta; omit for squared-error loss.
    #[arg(long)]
    huber_delta: Option<f64>,
    #[arg(long)]
    adagrad: bool,
    #[arg(long)]
    label: String,
    #[arg(long)]
    source_sha: String,
    /// Declares that the working tree contained uncommitted candidate changes.
    #[arg(long)]
    source_dirty: bool,
    #[arg(long, default_value_t = 24)]
    feature_count: usize,
    /// Learn reward minus the frozen public v4 heuristic (residual model).
    #[arg(long)]
    residual_heuristic: bool,
    /// auto preserves old commands; routing enforces interactions/admission,
    /// math-control accepts independent mathematical control vectors.
    #[arg(long, default_value = "auto")]
    data_mode: String,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("rillml-train: {error}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    validate_cli(&cli)?;
    if cli.output_dir.exists() {
        return Err(format!(
            "output directory already exists: {}",
            cli.output_dir.display()
        ));
    }
    if cli.cold_start != cli.input.is_empty() {
        return Err("use either --cold-start without --input, or one or more --input".into());
    }
    if cli.cold_start && cli.validation.is_some() {
        return Err("--cold-start does not accept --validation".into());
    }
    let selection = ModeSelection::parse(&cli.data_mode)?;
    if cli.cold_start && selection != ModeSelection::Auto && selection != ModeSelection::Routing {
        return Err("--cold-start only supports routing data mode".into());
    }
    let limits = Limits::default();

    // Parse and validate every input before constructing the output directory.
    let imported = if cli.cold_start {
        None
    } else {
        Some(read_supervision_table(
            &cli.input,
            cli.feature_count,
            selection,
            limits,
        )?)
    };
    let data_mode = imported
        .as_ref()
        .map_or(DataMode::Routing, |table| table.mode);
    if cli.residual_heuristic && data_mode != DataMode::Routing {
        return Err("--residual-heuristic is not valid for math-control mode".into());
    }
    if cli.residual_heuristic && cli.feature_count != 24 {
        return Err("--residual-heuristic requires exactly 24 features".into());
    }
    let validation = match &cli.validation {
        Some(path) => Some(read_validation(path, cli.feature_count, data_mode, limits)?),
        None => None,
    };
    let rows = imported
        .as_ref()
        .map_or(&[][..], |table| table.rows.as_slice());

    let config = SharedLearnerConfigV1 {
        learning_rate: cli.learning_rate,
        l2: cli.l2,
        huber_delta: cli.huber_delta,
        adagrad: cli.adagrad,
    };
    let mut learner = SharedLearnerV1::new(cli.feature_count, config).map_err(|e| e.to_string())?;
    let initial_updates = learner.learning_updates();
    let mut updates = 0u64;
    for _ in 0..cli.epochs {
        for row in rows {
            let target = row.target()
                - if cli.residual_heuristic {
                    routing_heuristic_checked(row.features())?
                } else {
                    0.0
                };
            if !target.is_finite() {
                return Err(format!(
                    "training target is non-finite after residual transform at {}",
                    row.scenario_id()
                ));
            }
            learner
                .learn_weighted(row.features(), target, row.weight())
                .map_err(|e| format!("learn {}: {e}", row.scenario_id()))?;
            updates += 1;
        }
    }
    let state_json = learner.to_json().map_err(|e| e.to_string())?;
    // Prove the exact serialized artifact restores through the trust boundary.
    let restored = SharedLearnerV1::from_json(&state_json).map_err(|e| e.to_string())?;
    if restored.learning_updates() != updates {
        return Err("restored update count mismatch".into());
    }
    let restored_json = restored.to_json().map_err(|e| e.to_string())?;
    let state_value: Value =
        serde_json::from_str(&state_json).map_err(|e| format!("state JSON: {e}"))?;
    let restored_value: Value =
        serde_json::from_str(&restored_json).map_err(|e| format!("restored JSON: {e}"))?;
    if state_value != restored_value {
        return Err("restored semantic state differs from training state".into());
    }
    let validation_metrics = validation
        .as_ref()
        .map(|table| evaluate(&restored, table, cli.residual_heuristic))
        .transpose()?;
    let feature_schema = feature_schema(cli.feature_count)?;
    let feature_hash = feature_schema.hash().map_err(|e| e.to_string())?.to_hex();

    let input_reports: Vec<InputReport> = imported
        .as_ref()
        .map_or_else(Vec::new, |table| table.reports.clone());
    let input_totals = imported.as_ref().map(|table| {
        json!({
            "bytes": table.bytes,
            "records": table.records,
            "rows": table.rows.len(),
            "epochs": cli.epochs,
            "sampleUpdates": updates,
        })
    });
    let reward_spec = "routing-utility-v4".to_owned();
    let argv: Vec<PathBuf> = std::env::args_os().map(PathBuf::from).collect();
    let cwd = std::env::current_dir().map_err(|e| format!("current_dir: {e}"))?;
    let executable = std::env::current_exe().ok();
    let state_sha256 = sha256_hex(state_json.as_bytes());
    let mut manifest = json!({
        "schema": "rillml-training-manifest-v1",
        "label": cli.label,
        "sourceSha": cli.source_sha,
        "sourceDirty": cli.source_dirty,
        "sourceIdentity": {
            "declaredByCli": true,
            "commitFormat": "40-hex git object id; HEAD/dirty diff must be verified by release evidence"
        },
        "coldStart": cli.cold_start,
        "dataMode": data_mode.as_str(),
        "dataModeSelection": cli.data_mode,
        "featureSchemaHash": feature_hash,
        "featureCount": cli.feature_count,
        "rewardSpec": reward_spec,
        "targetSemantics": match data_mode {
            DataMode::Routing => "routing-utility-v4 supervision/residual target",
            DataMode::MathControl => "independent mathematical positive or shuffled negative control; not routing reward",
        },
        "controlOnly": data_mode == DataMode::MathControl,
        "deploymentAuthorization": "NOT_GRANTED_BY_TRAINER",
        "initialLearningUpdates": initial_updates,
        "learningUpdates": updates,
        "epochs": cli.epochs,
        "optimizer": {
            "learningRate": cli.learning_rate,
            "l2": cli.l2,
            "huberDelta": cli.huber_delta,
            "adagrad": cli.adagrad,
            "residualHeuristic": cli.residual_heuristic
        },
        "parameters": {
            "input": cli.input,
            "validation": cli.validation,
            "outputDir": cli.output_dir,
            "epochs": cli.epochs,
            "learningRate": cli.learning_rate,
            "l2": cli.l2,
            "huberDelta": cli.huber_delta,
            "adagrad": cli.adagrad,
            "featureCount": cli.feature_count,
            "residualHeuristic": cli.residual_heuristic,
            "dataMode": data_mode.as_str()
        },
        "command": {
            "argv": argv,
            "cwd": cwd,
            "executable": executable,
            "trainerVersion": env!("CARGO_PKG_VERSION"),
            "coreVersion": rill_ml::RILL_VERSION,
        },
        "importLimits": {
            "maxFileBytes": limits.max_file_bytes,
            "maxTotalBytes": limits.max_total_bytes,
            "maxLineBytes": limits.max_line_bytes,
            "maxRecords": limits.max_records,
            "maxSupervisionSamples": limits.max_samples,
            "globalIdentityUniqueness": ["scenario_id", "action_id"],
            "hashScope": "exact streamed JSONL bytes, including original newlines and final newline presence"
        },
        "inputTotals": input_totals,
        "inputs": input_reports,
        "validation": validation_metrics,
        "restore": {
            "validated": true,
            "learningUpdates": restored.learning_updates(),
            "stateSha256": state_sha256,
            "semanticallyIdentical": true
        },
        "stateSha256": state_sha256,
        "provenance": "real Rust Core LinearRegression::learn_weighted; no Python fitting",
    });
    if let Some(table) = &validation {
        let Some(metrics) = manifest
            .get_mut("validation")
            .and_then(Value::as_object_mut)
        else {
            return Err("internal validation manifest object missing".into());
        };
        metrics.insert("input".into(), json!(table.report));
        metrics.insert("inputBytes".into(), json!(table.report.bytes));
        metrics.insert("inputSha256".into(), json!(table.report.sha256));
    }
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;

    // Only now publish. If a write fails, remove files created by this run and
    // the new directory; never leave a seemingly valid partial candidate.
    fs::create_dir(&cli.output_dir).map_err(|e| format!("create output: {e}"))?;
    let mut published = Vec::new();
    let write_result = (|| -> Result<(), String> {
        let state_path = cli.output_dir.join("student-state.json");
        write_new(&state_path, state_json.as_bytes())?;
        published.push(state_path);
        let manifest_path = cli.output_dir.join("training-manifest.json");
        write_new(&manifest_path, &manifest_bytes)?;
        published.push(manifest_path);
        Ok(())
    })();
    if let Err(error) = write_result {
        for path in published {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_dir(&cli.output_dir);
        return Err(error);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn validate_cli(cli: &Cli) -> Result<(), String> {
    if cli.epochs == 0 || cli.epochs > 100 {
        return Err("epochs must be 1..=100".into());
    }
    if cli.label.is_empty() || cli.label.len() > 128 {
        return Err("label must be 1..=128 bytes".into());
    }
    if cli.source_sha.len() != 40 || !cli.source_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("--source-sha must be a 40-character hexadecimal git object id".into());
    }
    if !cli.learning_rate.is_finite() || cli.learning_rate <= 0.0 {
        return Err("learning rate must be finite and > 0".into());
    }
    if !cli.l2.is_finite() || cli.l2 < 0.0 {
        return Err("l2 must be finite and >= 0".into());
    }
    if cli
        .huber_delta
        .is_some_and(|delta| !delta.is_finite() || delta <= 0.0)
    {
        return Err("huber delta must be finite and > 0".into());
    }
    if cli.feature_count != 24 {
        return Err("this prepared v4 trainer currently requires 24 features".into());
    }
    Ok(())
}

fn evaluate(
    learner: &SharedLearnerV1,
    table: &ValidationTable,
    residual: bool,
) -> Result<Value, String> {
    let rows = &table.rows;
    let mut absolute = 0.0;
    let mut squared = 0.0;
    for row in rows {
        let prediction = learner.predict(row.features()).map_err(|e| e.to_string())?
            + if residual {
                routing_heuristic_checked(row.features())?
            } else {
                0.0
            };
        let error = prediction - row.target();
        absolute += error.abs();
        squared += error * error;
    }
    let no_labels_note = match table.kind {
        "static-scenario-v4" => {
            "static scenarios validated; no explicit teacher targets, so MAE/RMSE are unavailable; compute route regret with the independent evaluator"
        }
        _ => {
            "no explicit supervised target rows; compute route regret with the independent evaluator"
        }
    };
    if rows.is_empty() {
        return Ok(json!({
            "kind": table.kind,
            "status": "NO_TEACHER_TARGETS",
            "rows": 0,
            "mae": null,
            "rmse": null,
            "routeRegret": null,
            "routeRegretStatus": "NOT_COMPUTED_USE_EVALUATE_V6",
            "scenarios": table.scenarios,
            "candidates": table.candidates,
            "labelledCandidates": table.labelled_candidates,
            "note": no_labels_note,
        }));
    }
    let n = rows.len() as f64;
    let mae = absolute / n;
    let rmse = (squared / n).sqrt();
    if !mae.is_finite() || !rmse.is_finite() {
        return Err("validation produced non-finite MAE/RMSE".into());
    }
    Ok(json!({
        "kind": table.kind,
        "status": "EXPLICIT_TARGET_FIT_ONLY",
        "rows": rows.len(),
        "mae": mae,
        "rmse": rmse,
        "routeRegret": null,
        "routeRegretStatus": "NOT_COMPUTED_USE_EVALUATE_V6",
        "scenarios": table.scenarios,
        "candidates": table.candidates,
        "labelledCandidates": table.labelled_candidates,
        "note": "MAE/RMSE cover explicit teacher/supervision targets only and are not Validation route regret",
    }))
}

fn routing_heuristic_checked(features: &[f64]) -> Result<f64, String> {
    if features.len() != 24
        || features
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err("residual heuristic requires 24 finite normalized features".into());
    }
    Ok(routing_heuristic_v4(features))
}

fn routing_heuristic_v4(f: &[f64]) -> f64 {
    let raw = 0.67 + 0.75 * f[7] - 0.67 * f[0] + 0.44 * f[4] * (f[8] - 0.5);
    raw.clamp(0.0, 1.0) * f[11] - f[5] * f[9] - f[6] * f[10] - 0.7 * (f[1] - raw).max(0.0)
}

fn feature_schema(count: usize) -> Result<FeatureSchema, String> {
    if count != 24 {
        return Err("this prepared v4 trainer currently requires 24 features".into());
    }
    let features = FEATURE_NAMES
        .iter()
        .map(|name| FeatureDescriptor {
            name: (*name).into(),
            unit: Some("normalized".into()),
            transform: Some("routing-features-v4-24".into()),
            constraint: Some(FeatureConstraint {
                min: Some(0.0),
                max: Some(1.0),
            }),
            metadata: BTreeMap::new(),
        })
        .collect();
    FeatureSchema::new(4, features).map_err(|e| e.to_string())
}

fn sha256_hex(bytes: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(bytes))
}

mod hex {
    pub fn encode(bytes: impl AsRef<[u8]>) -> String {
        bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if let Err(error) = file.write_all(bytes) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(format!("{}: {error}", path.display()));
    }
    if let Err(error) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(format!("{}: {error}", path.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_hash_is_stable() {
        assert_eq!(
            feature_schema(24).unwrap().hash().unwrap().to_hex().len(),
            64
        );
    }

    #[test]
    fn known_linear_samples_change_weights() {
        let mut model = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
        let before = model.model().weights().to_vec();
        let mut x = vec![0.0; 24];
        x[7] = 0.8;
        x[12] = 0.32;
        for _ in 0..20 {
            model.learn(&x, 0.8).unwrap();
        }
        assert!(model.model().weights() != before);
        assert!(model.learning_updates() == 20);
    }

    #[test]
    fn residual_indexing_requires_24_valid_features() {
        assert!(routing_heuristic_checked(&[]).is_err());
        assert!(routing_heuristic_checked(&[0.0; 14]).is_err());
        assert!(routing_heuristic_checked(&[f64::NAN; 24]).is_err());
        assert!(routing_heuristic_checked(&[0.0; 24]).is_ok());
    }

    #[test]
    fn legacy_training_arguments_and_data_mode_parse() {
        let cli = Cli::try_parse_from([
            "rillml-train",
            "--input",
            "train.jsonl",
            "--validation",
            "validation.jsonl",
            "--output-dir",
            "out",
            "--epochs",
            "2",
            "--learning-rate",
            "0.05",
            "--l2",
            "0",
            "--adagrad",
            "--label",
            "paired",
            "--source-sha",
            "e1757aebaea4cfccb446d95cc96ac72fe37a000f",
            "--source-dirty",
            "--residual-heuristic",
        ])
        .unwrap();
        assert_eq!(cli.input.len(), 1);
        assert!(cli.residual_heuristic);
        assert_eq!(cli.data_mode, "auto");
        assert_eq!(
            ModeSelection::parse("math-control").unwrap(),
            ModeSelection::MathControl
        );
    }
}
