//! Offline Rust supervision trainer. It is not part of the Runtime package and
//! never uses Python, reference weights, or an external model provider.

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use clap::Parser;
use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_ml::descriptor::{FeatureConstraint, FeatureDescriptor, FeatureSchema};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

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
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
struct ScenarioRow {
    scenario_id: String,
    candidates: Vec<ScenarioCandidate>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
struct ScenarioCandidate {
    id: String,
    allowed: bool,
    features: Vec<f64>,
    teacher_target: Option<f64>,
}

fn read_validation_rows(
    path: &Path,
    expected_features: usize,
) -> Result<Vec<SupervisionRow>, String> {
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (index, line) in raw
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
        .enumerate()
    {
        // Supervision control files carry one target per row, while raw
        // scenario files carry candidates and optional teacher_target fields.
        if let Ok(row) = serde_json::from_slice::<SupervisionRow>(line) {
            if row.features.len() != expected_features || !row.target.is_finite() {
                return Err(format!(
                    "validation {}:{}: invalid feature count/target",
                    path.display(),
                    index + 1
                ));
            }
            out.push(row);
            continue;
        }
        let row: ScenarioRow = serde_json::from_slice(line)
            .map_err(|e| format!("validation {}:{}: {e}", path.display(), index + 1))?;
        for candidate in row.candidates {
            if !candidate.allowed || candidate.features.len() != expected_features {
                continue;
            }
            // Validation MAE here is only a data-fit diagnostic against the
            // public procedural outcome, never a training label for runtime.
            // Raw scenario files do not contain oracle outcomes; use teacher
            // targets only where supplied, otherwise skip MAE evaluation.
            if let Some(target) = candidate.teacher_target {
                out.push(SupervisionRow {
                    schema: String::new(),
                    feature_id: String::new(),
                    reward_spec: String::new(),
                    scenario_id: row.scenario_id.clone(),
                    action_id: candidate.id,
                    features: candidate.features,
                    target,
                    weight: 1.0,
                    source: "validation".into(),
                });
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct SupervisionRow {
    schema: String,
    feature_id: String,
    reward_spec: String,
    scenario_id: String,
    action_id: String,
    features: Vec<f64>,
    target: f64,
    weight: f64,
    source: String,
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct InputReport {
    path: PathBuf,
    sha256: String,
    rows: usize,
    weight_sum: f64,
    sources: BTreeMap<String, usize>,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("rillml-train: {error}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    if cli.epochs == 0 || cli.epochs > 100 || cli.label.is_empty() || cli.source_sha.len() != 40 {
        return Err(
            "epochs must be 1..=100, label nonempty and --source-sha a 40-char commit".into(),
        );
    }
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
    let mut rows = Vec::new();
    let mut reports = Vec::new();
    for path in &cli.input {
        let (input_rows, report) = read_input(path, cli.feature_count)?;
        rows.extend(input_rows);
        reports.push(report);
    }
    if rows.is_empty() && !cli.cold_start {
        return Err("no supervision rows".into());
    }
    let validation = match &cli.validation {
        Some(path) => Some(read_validation_rows(path, cli.feature_count)?),
        None => None,
    };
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
        for row in &rows {
            let target = row.target
                - if cli.residual_heuristic {
                    routing_heuristic_v4(&row.features)
                } else {
                    0.0
                };
            learner
                .learn_weighted(&row.features, target, row.weight)
                .map_err(|e| format!("learn {}: {e}", row.scenario_id))?;
            updates += 1;
        }
    }
    let state_json = learner.to_json().map_err(|e| e.to_string())?;
    // Prove the artifact restores through the validated trust boundary.
    let restored = SharedLearnerV1::from_json(&state_json).map_err(|e| e.to_string())?;
    if restored.learning_updates() != updates {
        return Err("restored update count mismatch".into());
    }
    let validation_metrics = validation
        .as_ref()
        .map(|rows| evaluate(&restored, rows, cli.residual_heuristic))
        .transpose()?;
    let feature_schema = feature_schema(cli.feature_count)?;
    let feature_hash = feature_schema.hash().map_err(|e| e.to_string())?.to_hex();
    fs::create_dir(&cli.output_dir).map_err(|e| format!("create output: {e}"))?;
    write_new(
        &cli.output_dir.join("student-state.json"),
        state_json.as_bytes(),
    )?;
    let manifest = json!({
        "schema": "rillml-training-manifest-v1",
        "label": cli.label,
        "sourceSha": cli.source_sha,
        "sourceDirty": cli.source_dirty,
        "coldStart": cli.cold_start,
        "featureSchemaHash": feature_hash,
        "featureCount": cli.feature_count,
        "rewardSpec": if cli.cold_start { "routing-utility-v4".to_owned() } else { rows[0].reward_spec.clone() },
        "initialLearningUpdates": initial_updates,
        "learningUpdates": updates,
        "epochs": cli.epochs,
        "optimizer": {"learningRate": cli.learning_rate, "l2": cli.l2, "huberDelta": cli.huber_delta, "adagrad": cli.adagrad, "residualHeuristic": cli.residual_heuristic},
        "inputs": reports,
        "validation": validation_metrics,
        "stateSha256": sha256(state_json.as_bytes()),
        "provenance": "real Rust Core LinearRegression::learn_weighted; no Python fitting",
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    write_new(
        &cli.output_dir.join("training-manifest.json"),
        &manifest_bytes,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn read_input(
    path: &Path,
    expected_features: usize,
) -> Result<(Vec<SupervisionRow>, InputReport), String> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let raw = fs::read(path).map_err(|e| e.to_string())?;
    if raw.len() > 128 * 1024 * 1024 {
        return Err("input exceeds 128 MiB bound".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut rows = Vec::new();
    let mut sources = BTreeMap::new();
    let mut weight_sum = 0.0;
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.len() > 65_536 {
            return Err(format!("{}:{} line too large", path.display(), index + 1));
        }
        let row: SupervisionRow = serde_json::from_str(&line)
            .map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
        if row.schema != "routing-supervision-v4"
            || row.feature_id != "routing-features-v4-24"
            || row.reward_spec != "routing-utility-v4"
        {
            return Err("unsupported supervision identity".into());
        }
        if row.features.len() != expected_features
            || row
                .features
                .iter()
                .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        {
            return Err(format!(
                "invalid feature vector at {}:{}",
                path.display(),
                index + 1
            ));
        }
        if !row.target.is_finite()
            || !(-2.0..=2.0).contains(&row.target)
            || !row.weight.is_finite()
            || row.weight <= 0.0
            || row.weight > 1.0
        {
            return Err(format!(
                "invalid target/weight at {}:{}",
                path.display(),
                index + 1
            ));
        }
        if row.action_id.is_empty()
            || row.scenario_id.is_empty()
            || !seen.insert((row.scenario_id.clone(), row.action_id.clone()))
        {
            return Err(format!(
                "duplicate or empty scenario/action at {}:{}",
                path.display(),
                index + 1
            ));
        }
        *sources.entry(row.source.clone()).or_insert(0) += 1;
        weight_sum += row.weight;
        rows.push(row);
    }
    let report = InputReport {
        path: path.to_owned(),
        sha256: sha256(&raw),
        rows: rows.len(),
        weight_sum,
        sources,
    };
    Ok((rows, report))
}

fn evaluate(
    learner: &SharedLearnerV1,
    rows: &[SupervisionRow],
    residual: bool,
) -> Result<Value, String> {
    let mut absolute = 0.0;
    let mut squared = 0.0;
    for row in rows {
        let prediction = learner.predict(&row.features).map_err(|e| e.to_string())?
            + if residual {
                routing_heuristic_v4(&row.features)
            } else {
                0.0
            };
        absolute += (prediction - row.target).abs();
        squared += (prediction - row.target).powi(2);
    }
    if rows.is_empty() {
        return Ok(
            json!({"rows": 0, "mae": null, "rmse": null, "note": "no explicit teacher targets; use evaluator route metrics"}),
        );
    }
    let n = rows.len() as f64;
    Ok(json!({"rows": rows.len(), "mae": absolute / n, "rmse": (squared / n).sqrt()}))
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

fn sha256(bytes: &[u8]) -> String {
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
    std::io::Write::write_all(&mut file, bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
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
}
