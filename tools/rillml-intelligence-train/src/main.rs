#![recursion_limit = "512"]
//! Offline trainer for the v8.3 research models.
//!
//! The implementation is pure Rust. In particular, the temporal importer is a
//! line-by-line port of `tools/neural_v82.py::examples(ep, mode="dual16")` and
//! reuses the Runtime-compatible history/token implementation.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

use clap::{Parser, ValueEnum};
use flate2::read::GzDecoder;
use rill_intelligence::neural::{
    AdaGrad, HistoryPooling, MultiHeadMlp, MultiHeadTargets, OptimizerConfig, OutputMode,
    PoolingSample, ResearchSemantics, TemporalSample, TemporalTinyTransformer, TinyMlp,
    TrainEpochReport, UpdateOutcome,
    common::{huber, huber_derivative, sigmoid},
    history_pooling::{HistoryPoolingConfig, PARAMETER_COUNT as POOLING_PARAMS},
};
use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, routing_feature_schema_v4,
    routing_heuristic_v4,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const LINEAR_MULTI_LEN: usize = 100;
const TEMPORAL_PARAMS: usize = 2833;
const TEMPORAL_ENCODER_PARAMS: usize = 2816;
const TEMPORAL_HEAD_PARAMS: usize = 17;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Kind {
    #[value(name = "linearScalar", alias = "linear-scalar")]
    LinearScalar,
    #[value(name = "mlpScalar", alias = "mlp-scalar")]
    MlpScalar,
    #[value(
        name = "linearMultiHead",
        alias = "linear-multihead",
        alias = "linearMultihead"
    )]
    LinearMultihead,
    #[value(name = "mlpMultiHead", alias = "mlp-multihead", alias = "mlpMultihead")]
    MlpMultihead,
    #[value(name = "temporal", alias = "temporalT0")]
    Temporal,
    #[value(name = "historyPooling", alias = "noAttentionPooling")]
    HistoryPooling,
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::LinearScalar => "linearScalar",
        Kind::MlpScalar => "mlpScalar",
        Kind::LinearMultihead => "linearMultiHead",
        Kind::MlpMultihead => "mlpMultiHead",
        Kind::Temporal => "temporal",
        Kind::HistoryPooling => "historyPooling",
    }
}

#[derive(Debug, Parser)]
struct Cli {
    #[arg(long)]
    kind: Kind,
    /// Training JSONL/jsonl.gz rows. Structured rows are read according to kind.
    #[arg(long)]
    input: Vec<PathBuf>,
    /// Routing-supervision JSONL/jsonl.gz files supplying `weight` by
    /// (`scenario_id`, `action_id`). They are never training rows themselves.
    #[arg(long, alias = "weight-input", alias = "supervision")]
    weights: Vec<PathBuf>,
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 83000001)]
    seed: u64,
    #[arg(long, default_value_t = 8)]
    hidden: usize,
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    #[arg(long, default_value_t = 0.01)]
    learning_rate: f64,
    /// L2 only for the Core SharedLearner used by linearScalar.
    #[arg(long, default_value_t = 0.0)]
    l2: f64,
    /// AdaGrad only for the Core SharedLearner used by linearScalar.
    #[arg(long)]
    adagrad: bool,
    #[arg(long, default_value_t = 1.0)]
    huber_delta: f64,
    /// Global gradient-norm clip for neural/AdaGrad models. Core linearScalar
    /// uses its own SGD/AdaGrad implementation and has no global-norm clip.
    #[arg(long, default_value_t = 5.0)]
    global_clip_norm: f64,
    /// Learn utility - routing_heuristic_v4 for scalar models and temporal T0.
    /// Never applies to the four-head structured model.
    #[arg(long)]
    residual_heuristic: bool,
    /// Diagnostic smoke limit applied after all input rows are parsed. It is
    /// recorded prominently and must not be used for formal training budgets.
    #[arg(long, alias = "diagnostic-max-samples")]
    max_samples: Option<usize>,
    #[arg(long)]
    label: String,
    #[arg(long)]
    source_sha: Option<String>,
}

#[derive(Clone)]
struct InputIdentity {
    path: PathBuf,
    sha256: String,
    role: &'static str,
}

impl InputIdentity {
    fn json(&self) -> Value {
        json!({"path": self.path, "sha256": self.sha256, "role": self.role})
    }
}

fn sha_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_concat(paths: &[PathBuf]) -> Result<String, String> {
    let mut h = Sha256::new();
    for path in paths {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        h.update(bytes);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn open_jsonl(path: &Path) -> Result<BufReader<Box<dyn Read>>, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader: Box<dyn Read> = if path.extension().and_then(|x| x.to_str()) == Some("gz") {
        Box::new(GzDecoder::new(file))
    } else {
        Box::new(file)
    };
    Ok(BufReader::new(reader))
}

fn process_jsonl<F>(path: &Path, mut process: F) -> Result<usize, String>
where
    F: FnMut(Value) -> Result<(), String>,
{
    let reader = open_jsonl(path)?;
    let mut records = 0usize;
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&line)
            .map_err(|e| format!("{}:{}: invalid JSON: {e}", path.display(), index + 1))?;
        process(value).map_err(|e| format!("{}:{}: {e}", path.display(), index + 1))?;
        records += 1;
    }
    Ok(records)
}

fn features(row: &Value) -> Result<Vec<f64>, String> {
    let values = row
        .get("features")
        .and_then(Value::as_array)
        .ok_or("missing features")?;
    if values.len() != 24 {
        return Err(format!("expected 24 features, got {}", values.len()));
    }
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| "bad feature".into())
        })
        .collect()
}

fn finite_number(value: &Value, name: &str) -> Result<f64, String> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("{name} must be numeric"))?;
    if !number.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(number)
}

fn optional_target_number(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<f64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => finite_number(value, key).map(Some),
    }
}

fn optional_bool_target(
    object: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Option<bool>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{key} must be boolean or null")),
    }
}

fn row_key(row: &Value) -> Result<(String, String), String> {
    let scenario = row
        .get("scenario_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("missing scenario_id needed for weight join")?;
    let action = row
        .get("action_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("missing action_id needed for weight join")?;
    Ok((scenario.to_owned(), action.to_owned()))
}

fn inline_weight(row: &Value) -> Result<Option<f64>, String> {
    match row.get("weight") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let weight = finite_number(value, "weight")?;
            if weight < 0.0 {
                return Err("weight must be non-negative".into());
            }
            Ok(Some(weight))
        }
    }
}

type WeightKey = (String, String);
type WeightTable = BTreeMap<WeightKey, f64>;

fn load_weights(paths: &[PathBuf]) -> Result<(WeightTable, usize), String> {
    let mut weights = BTreeMap::new();
    let mut rows = 0usize;
    for path in paths {
        rows += process_jsonl(path, |row| {
            let key = row_key(&row)?;
            let weight = inline_weight(&row)?.ok_or("weight row has no numeric weight")?;
            if let Some(previous) = weights.get(&key) {
                if *previous != weight {
                    return Err(format!(
                        "conflicting weights for {:?}: {previous} vs {weight}",
                        key
                    ));
                }
            } else {
                weights.insert(key, weight);
            }
            Ok(())
        })?;
    }
    Ok((weights, rows))
}

fn resolve_weight(
    row: &Value,
    weights: &WeightTable,
    external_used: &mut usize,
) -> Result<(f64, &'static str), String> {
    if let Some(weight) = inline_weight(row)? {
        return Ok((weight, "row"));
    }
    let key = row_key(row)?;
    let weight = weights.get(&key).copied().ok_or_else(|| {
        format!(
            "no row weight and no --weights entry for scenario_id={} action_id={}",
            key.0, key.1
        )
    })?;
    *external_used += 1;
    Ok((weight, "weights_table"))
}

fn residual_prior(x: &[f64]) -> Result<f64, String> {
    if x.len() != 24 || x.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
        return Err("residual heuristic requires 24 finite normalized features".into());
    }
    Ok(routing_heuristic_v4(x))
}

fn transformed_scalar_target(row: &Value, x: &[f64], residual: bool) -> Result<f64, String> {
    let raw = match row.get("target") {
        Some(Value::Object(target)) => optional_target_number(target, "utility")?
            .ok_or("scalar target object has no numeric utility")?,
        Some(value) => finite_number(value, "target")?,
        None => return Err("missing scalar target".into()),
    };
    let prior = if residual { residual_prior(x)? } else { 0.0 };
    let target = raw - prior;
    if !target.is_finite() {
        return Err("scalar target is non-finite after residual transform".into());
    }
    Ok(target)
}

fn structured_targets(row: &Value) -> Result<MultiHeadTargets, String> {
    let Some(target) = row.get("target") else {
        return Ok(MultiHeadTargets::none());
    };
    if let Some(object) = target.as_object() {
        let quality = optional_target_number(object, "quality")?;
        // v8.3 structured-train uses actual_* and sla_timeout. Accept the
        // shorter contract names too, but never let conflicting aliases pass.
        let cost = optional_target_number(object, "actual_cost")?;
        let cost_short = optional_target_number(object, "cost")?;
        let cost = match (cost, cost_short) {
            (Some(a), Some(b)) if a != b => {
                return Err("conflicting cost/actual_cost targets".into());
            }
            (a, b) => a.or(b),
        };
        let latency = optional_target_number(object, "actual_latency")?;
        let latency_short = optional_target_number(object, "latency")?;
        let latency = match (latency, latency_short) {
            (Some(a), Some(b)) if a != b => {
                return Err("conflicting latency/actual_latency targets".into());
            }
            (a, b) => a.or(b),
        };
        let timeout = match (
            optional_bool_target(object, "sla_timeout")?,
            optional_bool_target(object, "slaTimeout")?,
        ) {
            (Some(a), Some(b)) if a != b => {
                return Err("conflicting sla_timeout/slaTimeout targets".into());
            }
            (a, b) => a.or(b),
        };
        validate_multi_targets(&MultiHeadTargets::new(quality, cost, latency, timeout))?;
        return Ok(MultiHeadTargets::new(quality, cost, latency, timeout));
    }
    if let Some(value) = target.as_f64() {
        if !value.is_finite() {
            return Err("numeric target must be finite".into());
        }
        let name = row
            .get("head")
            .and_then(Value::as_str)
            .ok_or("numeric multihead target requires an explicit head field")?;
        let mut targets = MultiHeadTargets::none();
        match name {
            "quality" => targets.quality = Some(value),
            "cost" | "actual_cost" => targets.cost = Some(value),
            "latency" | "actual_latency" => targets.latency = Some(value),
            "timeout" | "sla_timeout" | "slaTimeout" => {
                if value != 0.0 && value != 1.0 {
                    return Err("timeout target must be 0 or 1".into());
                }
                targets.timeout = Some(value != 0.0);
            }
            other => return Err(format!("unknown structured head {other}")),
        }
        validate_multi_targets(&targets)?;
        return Ok(targets);
    }
    Err("unsupported structured target".into())
}

fn validate_multi_targets(targets: &MultiHeadTargets) -> Result<(), String> {
    for (value, name, low, high) in [
        (targets.quality, "quality", 0.0, 1.0),
        (targets.cost, "actual_cost", 0.0, 1.0),
        (targets.latency, "actual_latency", 0.0, 1.5),
    ] {
        if let Some(value) = value
            && (!value.is_finite() || !(low..=high).contains(&value))
        {
            return Err(format!(
                "{name} target must be finite and in [{low},{high}]"
            ));
        }
    }
    Ok(())
}

fn target_count(targets: &MultiHeadTargets) -> usize {
    usize::from(targets.quality.is_some())
        + usize::from(targets.cost.is_some())
        + usize::from(targets.latency.is_some())
        + usize::from(targets.timeout.is_some())
}

#[derive(Debug, Deserialize)]
struct NeuralEpisode {
    steps: Vec<NeuralStep>,
    feedback: Vec<NeuralFeedback>,
    ttl_ms: u64,
}

#[derive(Debug, Deserialize)]
struct NeuralStep {
    step: usize,
    now_ms: u64,
    candidates: Vec<NeuralCandidate>,
    action: Option<String>,
    mode: String,
}

#[derive(Debug, Deserialize)]
struct NeuralCandidate {
    id: String,
    features12: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct NeuralFeedback {
    step: usize,
    action: String,
    arrival_ms: u64,
    outcome: NeuralOutcome,
}

#[derive(Debug, Deserialize)]
struct NeuralOutcome {
    quality: f64,
    actual_cost: f64,
    actual_latency: f64,
    sla_timeout: bool,
    utility: f64,
}

#[derive(Clone)]
struct SelectedDecision {
    time_ms: u64,
    action: Option<String>,
    features: [f64; 24],
    probe: bool,
}

/// Python `round(x, 8)` for interaction products. Formatting at exactly eight
/// fractional digits uses decimal round-to-nearest/ties-to-even and avoids
/// doing a second rounding on `value * 1e8`.
fn round8(value: f64) -> f64 {
    format!("{value:.8}")
        .parse::<f64>()
        .expect("finite f64 with eight fractional digits always parses")
}

fn expand12(features: &[f64]) -> Result<[f64; 24], String> {
    if features.len() != 12 || features.iter().any(|v| !v.is_finite()) {
        return Err("features12 must contain 12 finite values".into());
    }
    let mut x = [0.0; 24];
    x[..12].copy_from_slice(features);
    let (d, q, _, _, t, cw, lw) = (x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
    let (a, s, c, l, r) = (x[7], x[8], x[9], x[10], x[11]);
    let interactions = [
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
    ];
    for (out, value) in x[12..].iter_mut().zip(interactions) {
        *out = round8(value);
    }
    Ok(x)
}

fn episode_samples(ep: NeuralEpisode, residual: bool) -> Result<Vec<TemporalSample>, String> {
    if ep.ttl_ms == 0 || ep.steps.is_empty() {
        return Err("episode needs steps and ttl_ms > 0".into());
    }
    let mut targets = BTreeMap::new();
    let mut previous_feedback_key = None;
    for feedback in &ep.feedback {
        if feedback.step >= ep.steps.len() {
            return Err(format!("feedback step {} out of range", feedback.step));
        }
        rill_intelligence::neural::HistoryOutcome {
            quality: feedback.outcome.quality,
            cost: feedback.outcome.actual_cost,
            latency: feedback.outcome.actual_latency,
            sla_timeout: feedback.outcome.sla_timeout,
            utility: feedback.outcome.utility,
        }
        .validate()
        .map_err(|e| format!("feedback step {}: {e}", feedback.step))?;
        let key = (feedback.arrival_ms, feedback.step);
        if previous_feedback_key.is_some_and(|previous| key < previous) {
            return Err("feedback must be ordered by (arrival_ms, step) as in neural_v82".into());
        }
        previous_feedback_key = Some(key);
        if targets.insert(feedback.step, feedback).is_some() {
            return Err(format!("duplicate feedback for step {}", feedback.step));
        }
        let step = &ep.steps[feedback.step];
        if step.action.as_deref() != Some(feedback.action.as_str()) {
            return Err(format!(
                "feedback action does not match selected action at step {}",
                feedback.step
            ));
        }
        if feedback.arrival_ms < step.now_ms {
            return Err(format!(
                "feedback arrives before decision step {}",
                feedback.step
            ));
        }
    }

    let mut history = rill_intelligence::neural::HistorySelection::new();
    let mut selected = BTreeMap::<usize, SelectedDecision>::new();
    let mut feedback_cursor = 0usize;
    let mut samples = Vec::with_capacity(ep.feedback.len());

    for (index, step) in ep.steps.iter().enumerate() {
        if step.step != index {
            return Err(format!("step index must be contiguous; expected {index}"));
        }

        // neural_v82 drains only the next ordered feedback while its step is
        // strictly earlier and it has arrived at this decision's logical now.
        while let Some(feedback) = ep.feedback.get(feedback_cursor) {
            if !(feedback.step < index && feedback.arrival_ms <= step.now_ms) {
                break;
            }
            let source = selected.get(&feedback.step).ok_or_else(|| {
                format!(
                    "arrived feedback references missing decision {}",
                    feedback.step
                )
            })?;
            if source.action.as_deref() != Some(feedback.action.as_str()) {
                return Err("arrived feedback action differs from recorded decision".into());
            }
            history.record_feedback(
                source.time_ms,
                feedback.arrival_ms,
                Some(feedback.action.as_str()),
                &source.features,
                source.probe,
                rill_intelligence::neural::HistoryOutcome {
                    quality: feedback.outcome.quality,
                    cost: feedback.outcome.actual_cost,
                    latency: feedback.outcome.actual_latency,
                    sla_timeout: feedback.outcome.sla_timeout,
                    utility: feedback.outcome.utility,
                },
            )?;
            feedback_cursor += 1;
        }

        let candidate = match step.action.as_deref() {
            Some(action) => Some(
                step.candidates
                    .iter()
                    .find(|candidate| candidate.id == action)
                    .ok_or_else(|| format!("step {index}: missing selected candidate {action}"))?,
            ),
            None => None,
        };
        let features = match candidate {
            Some(candidate) => expand12(&candidate.features12)?,
            None => [0.0; 24],
        };

        if let Some(feedback) = targets.get(&index) {
            let action = step
                .action
                .as_deref()
                .ok_or_else(|| format!("step {index}: feedback without selected action"))?;
            // HistorySelection implements exactly 8 recent + up to 7 other
            // observations, same-candidate preference, serial tie-break and
            // the 36-field token layout used by neural_data.token.
            let tokens = history
                .tokens(step.now_ms, ep.ttl_ms, Some(action), &features)?
                .into_iter()
                .map(|token| token.to_vec())
                .collect::<Vec<_>>();
            let prior = if residual {
                residual_prior(&features)?
            } else {
                0.0
            };
            let target = feedback.outcome.utility - prior;
            if !target.is_finite() {
                return Err(format!("step {index}: non-finite residual target"));
            }
            samples.push(TemporalSample {
                tokens,
                target,
                weight: 1.0,
            });
        }

        history.record_decision(
            step.now_ms,
            step.action.as_deref(),
            &features,
            step.mode == "probe",
        )?;
        selected.insert(
            index,
            SelectedDecision {
                time_ms: step.now_ms,
                action: step.action.clone(),
                features,
                probe: step.mode == "probe",
            },
        );
    }
    Ok(samples)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RuntimeLinearMultiHeadV1 {
    weights: Vec<f64>,
    config: OptimizerConfig,
    optimizer: AdaGrad,
}

impl RuntimeLinearMultiHeadV1 {
    fn new(config: OptimizerConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            weights: vec![0.0; LINEAR_MULTI_LEN],
            config,
            optimizer: AdaGrad::new(LINEAR_MULTI_LEN),
        })
    }

    fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.weights.len() != LINEAR_MULTI_LEN
            || self.weights.iter().any(|value| !value.is_finite())
        {
            return Err("invalid linear multihead weights".into());
        }
        self.optimizer.validate_len(LINEAR_MULTI_LEN)
    }

    fn logits(&self, x: &[f64]) -> Result<[f64; 4], String> {
        self.validate()?;
        if x.len() != 24 || x.iter().any(|value| !value.is_finite()) {
            return Err("expected 24 finite features".into());
        }
        let mut output = [0.0; 4];
        for (head, logit) in output.iter_mut().enumerate() {
            *logit = self.weights[head * 25 + 24];
            for (i, feature) in x.iter().enumerate() {
                *logit += self.weights[head * 25 + i] * feature;
            }
            if !logit.is_finite() {
                return Err("non-finite linear multihead logit".into());
            }
        }
        Ok(output)
    }

    fn probabilities(&self, x: &[f64]) -> Result<[f64; 4], String> {
        Ok(self.logits(x)?.map(sigmoid))
    }

    fn train_one(
        &mut self,
        x: &[f64],
        targets: &MultiHeadTargets,
        weight: f64,
    ) -> Result<UpdateOutcome, String> {
        self.validate()?;
        validate_multi_targets(targets)?;
        if !weight.is_finite() || weight < 0.0 {
            return Err("invalid sample weight".into());
        }
        if weight == 0.0 {
            return Ok(UpdateOutcome::ZeroWeight);
        }
        if target_count(targets) == 0 {
            return Ok(UpdateOutcome::NoTarget);
        }
        let probabilities = self.probabilities(x)?;
        let values = [
            targets.quality,
            targets.cost,
            targets.latency.map(|value| value / 1.5),
            targets.timeout.map(f64::from),
        ];
        let mut gradient = vec![0.0; LINEAR_MULTI_LEN];
        for head in 0..4 {
            let Some(observed) = values[head] else {
                continue;
            };
            let derivative = if head < 3 {
                huber_derivative(probabilities[head] - observed, self.config.huber_delta)
                    * probabilities[head]
                    * (1.0 - probabilities[head])
            } else {
                probabilities[head] - observed
            } * weight;
            for i in 0..24 {
                gradient[head * 25 + i] = derivative * x[i];
            }
            gradient[head * 25 + 24] = derivative;
        }
        let mut next = self.weights.clone();
        let step = self.optimizer.step(&mut next, &gradient, &self.config)?;
        self.weights = next;
        self.validate()?;
        Ok(UpdateOutcome::Accepted {
            step,
            effective_weight: weight,
        })
    }

    fn train_epoch(
        &mut self,
        samples: &[rill_intelligence::neural::mlp::MultiHeadSample],
    ) -> Result<TrainEpochReport, String> {
        for sample in samples {
            if sample.features.len() != 24 || sample.features.iter().any(|value| !value.is_finite())
            {
                return Err("expected 24 finite features".into());
            }
            if !sample.weight.is_finite() || sample.weight < 0.0 {
                return Err("invalid sample weight".into());
            }
            validate_multi_targets(&sample.targets)?;
        }
        let original = self.clone();
        let mut report = TrainEpochReport {
            samples: samples.len(),
            accepted_steps: self.optimizer.accepted_steps,
            ..Default::default()
        };
        let result = (|| {
            for sample in samples {
                if sample.weight == 0.0 {
                    report.zero_weight_samples += 1;
                    continue;
                }
                if target_count(&sample.targets) == 0 {
                    report.no_target_samples += 1;
                    continue;
                }
                let logits = self.logits(&sample.features)?;
                let probabilities = logits.map(sigmoid);
                let values = [
                    sample.targets.quality,
                    sample.targets.cost,
                    sample.targets.latency.map(|value| value / 1.5),
                    sample.targets.timeout.map(f64::from),
                ];
                for head in 0..4 {
                    if let Some(target) = values[head] {
                        let error = probabilities[head] - target;
                        report.mean_loss += if head < 3 {
                            huber(error, self.config.huber_delta)
                        } else {
                            let logit = logits[head];
                            let max_z = logit.max(0.0);
                            max_z + (1.0 + (-logit.abs()).exp()).ln() - target * logit
                        };
                    }
                }
                let outcome = self.train_one(&sample.features, &sample.targets, sample.weight)?;
                let UpdateOutcome::Accepted { step, .. } = outcome else {
                    return Err("internal accepted-update mismatch".into());
                };
                report.accepted_samples += 1;
                report.accepted_steps = step;
                report.steps_this_epoch += 1;
            }
            Ok::<(), String>(())
        })();
        if let Err(error) = result {
            *self = original;
            return Err(error);
        }
        if report.accepted_samples > 0 {
            report.mean_loss /= report.accepted_samples as f64;
        }
        Ok(report)
    }
}

fn train_linear_scalar_epoch(
    learner: &mut SharedLearnerV1,
    samples: &[rill_intelligence::neural::ScalarSample],
    huber_delta: f64,
) -> Result<TrainEpochReport, String> {
    let mut report = TrainEpochReport {
        samples: samples.len(),
        accepted_steps: learner.learning_updates(),
        ..Default::default()
    };
    for sample in samples {
        if !sample.target.is_finite() {
            return Err("target must be finite, including zero-weight samples".into());
        }
        if sample.weight == 0.0 {
            learner
                .learn_weighted(&sample.features, sample.target, 0.0)
                .map_err(|e| e.to_string())?;
            report.zero_weight_samples += 1;
            continue;
        }
        let prediction = learner
            .predict(&sample.features)
            .map_err(|e| e.to_string())?;
        let unweighted_loss = huber(prediction - sample.target, huber_delta);
        learner
            .learn_weighted(&sample.features, sample.target, sample.weight)
            .map_err(|e| e.to_string())?;
        report.accepted_samples += 1;
        report.steps_this_epoch += 1;
        report.accepted_steps = learner.learning_updates();
        report.mean_loss += unweighted_loss;
    }
    if report.accepted_samples > 0 {
        report.mean_loss /= report.accepted_samples as f64;
    }
    Ok(report)
}

#[derive(Clone)]
struct Export {
    initial_state: Value,
    parameters: Value,
    optimizer: Value,
    extra: BTreeMap<String, Value>,
    parameter_count: usize,
    parameter_layout: &'static str,
    optimizer_contract: &'static str,
    accepted_steps: u64,
    model_digest: String,
    optimizer_digest: String,
    config: Value,
}

fn output_mode(residual: bool) -> OutputMode {
    if residual {
        OutputMode::Residual
    } else {
        OutputMode::Direct
    }
}

fn pooling_samples(temporal: &[TemporalSample]) -> Vec<PoolingSample> {
    temporal
        .iter()
        .map(|sample| PoolingSample {
            tokens: sample.tokens.clone(),
            target: sample.target,
            weight: sample.weight,
        })
        .collect()
}

fn export_history_pooling(
    seed: u64,
    optimizer: OptimizerConfig,
    epochs: usize,
    temporal: &[TemporalSample],
    reports: &mut Vec<Value>,
    residual: bool,
) -> Result<Export, String> {
    let semantics = ResearchSemantics::pooling(output_mode(residual))
        .map_err(|e| format!("pooling semantics: {e}"))?;
    let config = HistoryPoolingConfig {
        optimizer,
        output_limit: 4.0,
        semantics: Some(semantics),
    };
    let mut model = HistoryPooling::with_config(seed, config)?;
    let pooling = pooling_samples(temporal);
    for epoch in 0..epochs {
        let report = model.train_epoch(&pooling)?;
        reports.push(json!({"epoch": epoch, "report": report}));
    }
    model.validate()?;
    let parameters = model.parameters().to_vec();
    if parameters.len() != POOLING_PARAMS {
        return Err(format!(
            "historyPooling parameter count changed: {}",
            parameters.len()
        ));
    }
    let config_value = serde_json::to_value(model.config()).map_err(|e| e.to_string())?;
    let initial_state = serde_json::to_value(&model).map_err(|e| e.to_string())?;
    let optimizer_value = serde_json::to_value(model.optimizer()).map_err(|e| e.to_string())?;
    // No temporal headState/headParameters/headOptimizer files: this model
    // owns its complete independent projection+head state.
    let extra = BTreeMap::from([("config.json".to_owned(), config_value.clone())]);
    let model_digest = model.state_digest()?;
    make_export(
        initial_state,
        parameters,
        optimizer_value,
        config_value,
        extra,
        "1137 HistoryPooling parameters: shared 36->16 projection incl. bias [0,592), 32->16->1 head [592,1137)",
        "rill_intelligence independent no-attention HistoryPooling per-sample AdaGrad",
        model.accepted_steps(),
        model_digest,
    )
}

fn canonical_sha<T: Serialize + ?Sized>(value: &T) -> Result<String, String> {
    let bytes = rill_intelligence::neural::canonical::canonical_json(value)?;
    Ok(sha_bytes(&bytes))
}

fn json_difference(before: &Value, after: &Value, path: &str) -> Option<String> {
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: object lengths differ"));
            }
            for (key, left) in a {
                let Some(right) = b.get(key) else {
                    return Some(format!("{path}.{key}: key disappeared"));
                };
                if let Some(difference) = json_difference(left, right, &format!("{path}.{key}")) {
                    return Some(difference);
                }
            }
            None
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: array lengths differ"));
            }
            for (index, (left, right)) in a.iter().zip(b).enumerate() {
                if let Some(difference) = json_difference(left, right, &format!("{path}[{index}]"))
                {
                    return Some(difference);
                }
            }
            None
        }
        (Value::Number(a), Value::Number(b)) => {
            if a == b {
                return None;
            }
            // serde_json may round-trip the shortest representation through
            // f64 and land one ULP away (documented by rill-intelligence).
            let within_one_ulp = match (a.as_f64(), b.as_f64()) {
                (Some(left), Some(right)) if left.is_finite() && right.is_finite() => {
                    right == left.next_up() || right == left.next_down()
                }
                _ => false,
            };
            if within_one_ulp {
                None
            } else {
                Some(format!("{path}: number {a} changed to {b}"))
            }
        }
        (a, b) if a != b => Some(format!("{path}: {a} changed to {b}")),
        _ => None,
    }
}

impl Export {
    fn clone_for_injection(&self) -> Self {
        self.clone()
    }
}

#[allow(clippy::too_many_arguments)]
fn make_export(
    initial_state: Value,
    parameters: Vec<f64>,
    optimizer: Value,
    config: Value,
    extra: BTreeMap<String, Value>,
    parameter_layout: &'static str,
    optimizer_contract: &'static str,
    accepted_steps: u64,
    model_digest: String,
) -> Result<Export, String> {
    let optimizer_digest = canonical_sha(&optimizer)?;
    Ok(Export {
        initial_state,
        parameters: json!(parameters),
        optimizer,
        extra,
        parameter_count: parameters.len(),
        parameter_layout,
        optimizer_contract,
        accepted_steps,
        model_digest,
        optimizer_digest,
        config,
    })
}

fn verify_runtime_injection(cli: &Cli, kind: Kind, export: &Export) -> Result<Value, String> {
    if kind == Kind::LinearScalar {
        let text = serde_json::to_string(&export.initial_state).map_err(|e| e.to_string())?;
        let restored = SharedLearnerV1::from_json(&text)
            .map_err(|e| format!("SharedLearnerV1 serde/restore failed: {e}"))?;
        if restored.learning_updates() != export.accepted_steps {
            return Err("restored scalar learning_updates mismatch".into());
        }
        let schema_hash = routing_feature_schema_v4()
            .map_err(|e| e.to_string())?
            .hash()
            .map_err(|e| e.to_string())?
            .to_hex();
        let mut config = AdaptiveRuntimeConfigV1::new(
            "rillml-intelligence-export-check".into(),
            schema_hash,
            "routing-utility-v4".into(),
        );
        config.configuration_sha256 = "00".repeat(32);
        config.value_mode = "shared".into();
        config.residual_heuristic = cli.residual_heuristic;
        let engine = AdaptiveRuntimeEngineV1::new(config, restored)
            .map_err(|e| format!("Runtime rejected SharedLearner state: {e}"))?;
        let scope = AdaptiveScopeV1::new("export-check", "default").map_err(|e| e.to_string())?;
        let evidence = engine
            .initial_evidence(&scope)
            .map_err(|e| format!("Runtime initial shared evidence failed: {e}"))?;
        if evidence.learning_updates != export.accepted_steps {
            return Err("Runtime shared learning_updates mismatch".into());
        }
        return Ok(json!({
            "validated": true,
            "path": "SharedLearnerV1::from_json + AdaptiveRuntimeEngineV1::new + initial_evidence",
            "valueMode": "shared",
            "stateFile": "initialState.json",
            "evidence": serde_json::to_value(evidence).map_err(|e| e.to_string())?,
        }));
    }

    let mode = match kind {
        Kind::MlpScalar => "tinyMlp",
        Kind::LinearMultihead => "linearMultiHead",
        Kind::MlpMultihead => "tinyMlpMultiHead",
        Kind::Temporal => "temporalT2",
        Kind::HistoryPooling => "historyPooling",
        Kind::LinearScalar => unreachable!(),
    };
    let runtime_optimizer = if matches!(kind, Kind::Temporal | Kind::HistoryPooling) {
        export
            .config
            .get("optimizer")
            .cloned()
            .ok_or("temporal/pooling config missing optimizer")?
    } else {
        export.config.clone()
    };
    let output_mode = if cli.residual_heuristic {
        rill_intelligence::neural::OutputMode::Residual
    } else {
        rill_intelligence::neural::OutputMode::Direct
    };
    let semantics = if kind == Kind::HistoryPooling {
        ResearchSemantics::pooling(output_mode).map_err(|e| format!("pooling semantics: {e}"))?
    } else {
        ResearchSemantics::temporal(output_mode, "query")
            .map_err(|e| format!("temporal semantics: {e}"))?
    };
    semantics
        .validate()
        .map_err(|e| format!("invalid research semantics: {e}"))?;
    let mut intelligence = json!({
        "seed": cli.seed,
        "residual": cli.residual_heuristic,
        "optimizer": runtime_optimizer,
        "semantics": serde_json::to_value(&semantics).map_err(|e| e.to_string())?,
    });
    let object = intelligence.as_object_mut().expect("intelligence object");
    match kind {
        Kind::MlpScalar => {
            object.insert("hidden".into(), json!(cli.hidden));
            object.insert("initialState".into(), export.initial_state.clone());
            object.insert("parameters".into(), export.parameters.clone());
        }
        Kind::LinearMultihead | Kind::MlpMultihead => {
            object.insert("initialState".into(), export.initial_state.clone());
            object.insert("parameters".into(), export.parameters.clone());
        }
        Kind::Temporal => {
            object.insert("poolMode".into(), json!("query"));
            object.insert("temporal".into(), export.config.clone());
            object.insert(
                "encoderState".into(),
                export
                    .extra
                    .get("encoderState.json")
                    .ok_or("missing encoderState export")?
                    .clone(),
            );
            object.insert(
                "encoderParameters".into(),
                export
                    .extra
                    .get("encoderParameters.json")
                    .ok_or("missing encoderParameters export")?
                    .clone(),
            );
            object.insert(
                "headState".into(),
                export
                    .extra
                    .get("headState.json")
                    .ok_or("missing headState export")?
                    .clone(),
            );
        }
        Kind::HistoryPooling => {
            object.insert("poolMode".into(), json!("noAttentionPool"));
            object.insert("initialState".into(), export.initial_state.clone());
            object.insert("parameters".into(), export.parameters.clone());
        }
        Kind::LinearScalar => unreachable!(),
    }

    let schema_hash = routing_feature_schema_v4()
        .map_err(|e| e.to_string())?
        .hash()
        .map_err(|e| e.to_string())?
        .to_hex();
    let mut config = AdaptiveRuntimeConfigV1::new(
        "rillml-intelligence-export-check".into(),
        schema_hash,
        "routing-utility-v4".into(),
    );
    config.configuration_sha256 = "00".repeat(32);
    config.value_mode = mode.into();
    // Runtime requires the legacy flag and canonical outputMode to agree;
    // history scoring still obtains its prior once through semantics.
    config.residual_heuristic = cli.residual_heuristic;
    config.intelligence = Some(intelligence);
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default())
        .map_err(|e| format!("verification learner: {e}"))?;
    let engine = AdaptiveRuntimeEngineV1::new(config, learner)
        .map_err(|e| format!("Runtime rejected exported state: {e}"))?;
    let scope = AdaptiveScopeV1::new("export-check", "default").map_err(|e| e.to_string())?;
    let evidence = engine
        .initial_neural_evidence(&scope)
        .map_err(|e| format!("Runtime initial neural evidence failed: {e}"))?;
    let expected_mlp_steps = match kind {
        Kind::MlpScalar | Kind::MlpMultihead | Kind::LinearMultihead => export.accepted_steps,
        Kind::Temporal | Kind::HistoryPooling => 0,
        Kind::LinearScalar => unreachable!(),
    };
    if evidence.mlp_updates != expected_mlp_steps {
        return Err(format!(
            "Runtime mlpUpdates {} != exported steps {}",
            evidence.mlp_updates, expected_mlp_steps
        ));
    }
    if kind == Kind::Temporal && evidence.head_updates != export.accepted_steps {
        return Err(format!(
            "Runtime headUpdates {} != exported T0 steps {}",
            evidence.head_updates, export.accepted_steps
        ));
    }
    if kind == Kind::HistoryPooling {
        let exported_steps = export
            .initial_state
            .pointer("/optimizer/accepted_steps")
            .and_then(Value::as_u64)
            .ok_or("pooling initialState missing optimizer.accepted_steps")?;
        if exported_steps != export.accepted_steps {
            return Err(format!(
                "pooling acceptedSteps {} != optimizer state {exported_steps}",
                export.accepted_steps
            ));
        }
        if evidence.head_updates != 0 || evidence.encoder_updates != 0 {
            return Err("historyPooling must remain frozen in Runtime".into());
        }
    }
    Ok(json!({
        "validated": true,
        "path": "AdaptiveRuntimeEngineV1::new + initial_neural_evidence",
        "valueMode": mode,
        "poolingAcceptedSteps": (kind == Kind::HistoryPooling).then_some(export.accepted_steps),
        "evidence": serde_json::to_value(evidence).map_err(|e| e.to_string())?,
    }))
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();
    if cli.epochs == 0 {
        return Err("epochs must be >0".into());
    }
    if cli.input.is_empty() {
        return Err("at least one --input is required".into());
    }
    if cli.output_dir.exists() {
        return Err(format!(
            "output_dir already exists: {}",
            cli.output_dir.display()
        ));
    }
    if !cli.learning_rate.is_finite() || cli.learning_rate <= 0.0 {
        return Err("learning_rate must be finite and >0".into());
    }
    if !cli.huber_delta.is_finite() || cli.huber_delta <= 0.0 {
        return Err("huber_delta must be finite and >0".into());
    }
    if !cli.global_clip_norm.is_finite() || cli.global_clip_norm <= 0.0 {
        return Err("global_clip_norm must be finite and >0".into());
    }
    if !cli.l2.is_finite() || cli.l2 < 0.0 {
        return Err("l2 must be finite and >=0".into());
    }
    if matches!(cli.kind, Kind::LinearMultihead | Kind::MlpMultihead) && cli.residual_heuristic {
        return Err(
            "--residual-heuristic applies to scalar utility targets, not structured multihead targets"
                .into(),
        );
    }

    let training_paths = cli.input.clone();
    let weight_paths = cli.weights.clone();
    let mut input_identities = Vec::new();
    for path in &training_paths {
        input_identities.push(InputIdentity {
            path: path.clone(),
            sha256: sha_bytes(
                &fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?,
            ),
            role: "training",
        });
    }
    for path in &weight_paths {
        input_identities.push(InputIdentity {
            path: path.clone(),
            sha256: sha_bytes(
                &fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?,
            ),
            role: "weights",
        });
    }
    let training_input_sha256 = hash_concat(&training_paths)?;
    let weight_input_sha256 = if weight_paths.is_empty() {
        None
    } else {
        Some(hash_concat(&weight_paths)?)
    };
    let mut all_data_paths = training_paths.clone();
    all_data_paths.extend(weight_paths.clone());
    let input_sha256 = hash_concat(&all_data_paths)?;
    let (weights, weight_rows) = load_weights(&weight_paths)?;

    let mut scalar = Vec::new();
    let mut multi = Vec::new();
    let mut temporal = Vec::new();
    let mut rows = 0usize;
    let mut effective_weight_read = 0.0f64;
    let mut row_weights = 0usize;
    let mut joined_weights = 0usize;
    let mut residual_targets = 0usize;
    let mut head_present = [0usize; 4];

    for path in &cli.input {
        rows += process_jsonl(path, |row| {
            if matches!(cli.kind, Kind::Temporal | Kind::HistoryPooling) {
                let episode: NeuralEpisode = serde_json::from_value(row)
                    .map_err(|e| format!("invalid neural episode: {e}"))?;
                let samples = episode_samples(episode, cli.residual_heuristic)?;
                residual_targets += if cli.residual_heuristic {
                    samples.len()
                } else {
                    0
                };
                for sample in samples {
                    effective_weight_read += sample.weight;
                    temporal.push(sample);
                }
                return Ok(());
            }

            let x = features(&row)?;
            let (weight, source) = resolve_weight(&row, &weights, &mut joined_weights)?;
            if source == "row" {
                row_weights += 1;
            }
            effective_weight_read += weight;
            if !effective_weight_read.is_finite() {
                return Err("effective weight overflow".into());
            }

            match cli.kind {
                Kind::LinearScalar | Kind::MlpScalar => {
                    let target = transformed_scalar_target(&row, &x, cli.residual_heuristic)?;
                    if cli.residual_heuristic {
                        residual_targets += 1;
                    }
                    scalar.push(rill_intelligence::neural::ScalarSample {
                        features: x,
                        target,
                        weight,
                    });
                }
                Kind::LinearMultihead | Kind::MlpMultihead => {
                    let targets = structured_targets(&row)?;
                    for (index, present) in [
                        targets.quality.is_some(),
                        targets.cost.is_some(),
                        targets.latency.is_some(),
                        targets.timeout.is_some(),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        head_present[index] += usize::from(present);
                    }
                    multi.push(rill_intelligence::neural::mlp::MultiHeadSample {
                        features: x,
                        targets,
                        weight,
                    });
                }
                Kind::Temporal | Kind::HistoryPooling => unreachable!(),
            }
            Ok(())
        })?;
    }

    let samples_before_limit = scalar.len().max(multi.len()).max(temporal.len());
    if let Some(limit) = cli.max_samples {
        scalar.truncate(limit);
        multi.truncate(limit);
        temporal.truncate(limit);
    }
    let samples = scalar.len().max(multi.len()).max(temporal.len());
    let effective_weight = match cli.kind {
        Kind::LinearScalar | Kind::MlpScalar => scalar
            .iter()
            .filter(|sample| sample.weight > 0.0)
            .map(|sample| sample.weight)
            .sum::<f64>(),
        Kind::LinearMultihead | Kind::MlpMultihead => multi
            .iter()
            .filter(|sample| sample.weight > 0.0 && target_count(&sample.targets) > 0)
            .map(|sample| sample.weight)
            .sum::<f64>(),
        Kind::Temporal | Kind::HistoryPooling => temporal
            .iter()
            .filter(|sample| sample.weight > 0.0)
            .map(|sample| sample.weight)
            .sum::<f64>(),
    };
    if !effective_weight.is_finite() {
        return Err("effective_weight is non-finite".into());
    }

    let optimizer = OptimizerConfig {
        learning_rate: cli.learning_rate,
        epsilon: 1e-8,
        global_clip_norm: cli.global_clip_norm,
        huber_delta: cli.huber_delta,
    };
    optimizer
        .validate()
        .map_err(|e| format!("optimizer config: {e}"))?;
    let initial_optimizer_steps = 0u64;
    let mut reports = Vec::new();

    let export = match cli.kind {
        Kind::LinearScalar => {
            let config = SharedLearnerConfigV1 {
                learning_rate: cli.learning_rate,
                l2: cli.l2,
                huber_delta: Some(cli.huber_delta),
                adagrad: cli.adagrad,
            };
            let mut learner = SharedLearnerV1::new(24, config).map_err(|e| e.to_string())?;
            for epoch in 0..cli.epochs {
                let report = train_linear_scalar_epoch(&mut learner, &scalar, cli.huber_delta)?;
                reports.push(json!({"epoch": epoch, "report": report}));
            }
            let state = learner.export_state();
            let initial_state = serde_json::to_value(&state).map_err(|e| e.to_string())?;
            let optimizer_value = initial_state
                .pointer("/model/model/optimizer")
                .cloned()
                .ok_or("missing Core optimizer in exported state")?;
            let mut parameters = learner.model().weights().to_vec();
            parameters.push(learner.model().intercept());
            let model_digest = canonical_sha(&initial_state)?;
            make_export(
                initial_state,
                parameters,
                optimizer_value,
                json!({
                    "learningRate": cli.learning_rate,
                    "l2": cli.l2,
                    "huberDelta": cli.huber_delta,
                    "adagrad": cli.adagrad,
                }),
                BTreeMap::new(),
                "25 row-major values: 24 weights followed by intercept",
                "rill_ml::SharedLearnerV1; per-sample SGD/AdaGrad; no global gradient clipping",
                learner.learning_updates(),
                model_digest,
            )?
        }
        Kind::MlpScalar => {
            let mut model = TinyMlp::with_config(cli.hidden, cli.seed, optimizer)?;
            for epoch in 0..cli.epochs {
                // Targets were transformed once at parse time. Direct and
                // residual modes therefore cannot be mixed accidentally.
                let report = model.train_epoch(&scalar)?;
                reports.push(json!({"epoch": epoch, "report": report}));
            }
            let initial_state = serde_json::to_value(&model).map_err(|e| e.to_string())?;
            let model_digest = model.model_digest()?;
            make_export(
                initial_state,
                model.to_vec(),
                serde_json::to_value(model.optimizer()).map_err(|e| e.to_string())?,
                serde_json::to_value(model.config()).map_err(|e| e.to_string())?,
                BTreeMap::new(),
                "TinyMlp parameter vector: w1,b1,w2,b2",
                "rill_intelligence TinyMlp per-sample AdaGrad with global grad clip",
                model.accepted_steps(),
                model_digest,
            )?
        }
        Kind::LinearMultihead => {
            let mut model = RuntimeLinearMultiHeadV1::new(optimizer)?;
            for epoch in 0..cli.epochs {
                let report = model.train_epoch(&multi)?;
                reports.push(json!({"epoch": epoch, "report": report}));
            }
            model.validate()?;
            let initial_state = serde_json::to_value(&model).map_err(|e| e.to_string())?;
            let model_digest = canonical_sha(&model.weights)?;
            make_export(
                initial_state,
                model.weights.clone(),
                serde_json::to_value(&model.optimizer).map_err(|e| e.to_string())?,
                serde_json::to_value(model.config).map_err(|e| e.to_string())?,
                BTreeMap::new(),
                "4 x 25 row-major: quality,cost,latency/1.5,timeout; each row 24 weights + intercept",
                "Runtime LinearMultiHeadV1-compatible masked per-sample AdaGrad",
                model.optimizer.accepted_steps,
                model_digest,
            )?
        }
        Kind::MlpMultihead => {
            let mut model = MultiHeadMlp::with_config(cli.seed, optimizer)?;
            for epoch in 0..cli.epochs {
                let report = model.train_epoch(&multi)?;
                reports.push(json!({"epoch": epoch, "report": report}));
            }
            let initial_state = serde_json::to_value(&model).map_err(|e| e.to_string())?;
            let model_digest = model.model_digest()?;
            make_export(
                initial_state,
                model.to_vec(),
                serde_json::to_value(model.optimizer()).map_err(|e| e.to_string())?,
                serde_json::to_value(optimizer).map_err(|e| e.to_string())?,
                BTreeMap::new(),
                "MultiHeadMlp parameter vector: w1,b1,w2,b2",
                "rill_intelligence MultiHeadMlp per-sample AdaGrad with global grad clip and head masks",
                model.accepted_steps(),
                model_digest,
            )?
        }
        Kind::Temporal => {
            let config = rill_intelligence::neural::TemporalConfig {
                optimizer,
                ..Default::default()
            };
            let mut model = TemporalTinyTransformer::with_config(cli.seed, config)?;
            for epoch in 0..cli.epochs {
                let report = model.train_epoch(&temporal)?;
                reports.push(json!({"epoch": epoch, "report": report}));
            }
            model.validate()?;
            let parameters = model.parameters().to_vec();
            if parameters.len() != TEMPORAL_PARAMS {
                return Err("temporal parameter count changed".into());
            }
            let config_value = serde_json::to_value(model.config()).map_err(|e| e.to_string())?;
            let initial_state = serde_json::to_value(&model).map_err(|e| e.to_string())?;
            let optimizer_value =
                serde_json::to_value(model.optimizer()).map_err(|e| e.to_string())?;
            let optimizer_state = model.optimizer();
            let mut head_optimizer = optimizer_state.clone();
            head_optimizer.accumulators =
                optimizer_state.accumulators[TEMPORAL_ENCODER_PARAMS..TEMPORAL_PARAMS].to_vec();
            head_optimizer.validate_len(TEMPORAL_HEAD_PARAMS)?;
            // OnlineHead's serde fields are snake_case (not rename_all).
            let head_state = json!({
                "weights": &parameters[TEMPORAL_ENCODER_PARAMS..TEMPORAL_PARAMS - 1],
                "bias": parameters[TEMPORAL_PARAMS - 1],
                "output_limit": model.config().output_limit,
                "config": model.config().optimizer,
                "optimizer": head_optimizer,
            });
            let extra = BTreeMap::from([
                (
                    "encoderState.json".to_owned(),
                    serde_json::to_value(&model).map_err(|e| e.to_string())?,
                ),
                (
                    "encoderParameters.json".to_owned(),
                    json!(&parameters[..TEMPORAL_ENCODER_PARAMS]),
                ),
                ("headState.json".to_owned(), head_state),
                (
                    "headParameters.json".to_owned(),
                    json!(&parameters[TEMPORAL_ENCODER_PARAMS..]),
                ),
                (
                    "headOptimizer.json".to_owned(),
                    serde_json::to_value(&head_optimizer).map_err(|e| e.to_string())?,
                ),
            ]);
            let model_digest = model.state_digest()?;
            make_export(
                initial_state,
                parameters,
                optimizer_value,
                config_value,
                extra,
                "2833 TemporalTinyTransformer parameters; encoder [0,2816), head [2816,2833)",
                "rill_intelligence temporal full-model per-sample AdaGrad; head slice preserved",
                model.accepted_steps(),
                model_digest,
            )?
        }
        Kind::HistoryPooling => export_history_pooling(
            cli.seed,
            optimizer,
            cli.epochs,
            &temporal,
            &mut reports,
            cli.residual_heuristic,
        )?,
    };

    let optimizer_steps = export
        .accepted_steps
        .saturating_sub(initial_optimizer_steps);
    let training_samples_value = match cli.kind {
        Kind::LinearScalar | Kind::MlpScalar => serde_json::to_value(&scalar),
        Kind::LinearMultihead | Kind::MlpMultihead => serde_json::to_value(&multi),
        Kind::Temporal => serde_json::to_value(&temporal),
        Kind::HistoryPooling => serde_json::to_value(&pooling_samples(&temporal)),
    }
    .map_err(|e| format!("canonical training sample encoding: {e}"))?;
    let samples_sha256 = canonical_sha(&training_samples_value)?;

    let mut artifact_values = export.extra.clone();
    artifact_values.insert("initialState.json".into(), export.initial_state.clone());
    artifact_values.insert("parameters.json".into(), export.parameters.clone());
    artifact_values.insert("optimizer.json".into(), export.optimizer.clone());
    if cli.kind == Kind::LinearScalar {
        // The native/WASM runtime loads the SharedLearnerV1 envelope under
        // this name for model-pack signing and scope initialization.
        artifact_values.insert("student-state.json".into(), export.initial_state.clone());
    }

    // Serialize and parse every artifact exactly as it will be published.
    let mut artifact_bytes = BTreeMap::new();
    let mut artifact_file_sha = BTreeMap::new();
    let mut parsed_artifacts = BTreeMap::new();
    for (name, value) in &artifact_values {
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let reparsed: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("internal artifact {name} is not valid JSON: {e}"))?;
        if let Some(difference) = json_difference(value, &reparsed, "$") {
            return Err(format!(
                "artifact {name} changed during JSON roundtrip: {difference}"
            ));
        }
        artifact_file_sha.insert(name.clone(), sha_bytes(&bytes));
        artifact_bytes.insert(name.clone(), bytes);
        parsed_artifacts.insert(name.clone(), reparsed);
    }
    let mut injection_export = export.clone_for_injection();
    injection_export.initial_state = parsed_artifacts["initialState.json"].clone();
    injection_export.parameters = parsed_artifacts["parameters.json"].clone();
    injection_export.optimizer = parsed_artifacts["optimizer.json"].clone();
    for (name, value) in &mut injection_export.extra {
        *value = parsed_artifacts[name].clone();
    }
    let runtime_injection = verify_runtime_injection(&cli, cli.kind, &injection_export)?;
    let parameters_sha256 = canonical_sha(&injection_export.parameters)?;
    let optimizer_sha256 = canonical_sha(&injection_export.optimizer)?;
    let initial_state_file_sha256 = artifact_file_sha
        .get("initialState.json")
        .cloned()
        .ok_or("missing initial state hash")?;
    let parameters_file_sha256 = artifact_file_sha
        .get("parameters.json")
        .cloned()
        .ok_or("missing parameters file hash")?;
    let optimizer_file_sha256 = artifact_file_sha
        .get("optimizer.json")
        .cloned()
        .ok_or("missing optimizer file hash")?;

    let diagnostic_limit = cli.max_samples.is_some();
    let target_transform = if cli.residual_heuristic {
        "target = observed utility - routing_heuristic_v4(selected 24 features)"
    } else {
        "target = observed utility; no heuristic subtraction"
    };
    let research_semantics = match cli.kind {
        Kind::Temporal => Some(
            ResearchSemantics::temporal(output_mode(cli.residual_heuristic), "query")
                .map_err(|e| format!("training semantics: {e}"))?,
        ),
        Kind::HistoryPooling => Some(
            ResearchSemantics::pooling(output_mode(cli.residual_heuristic))
                .map_err(|e| format!("training semantics: {e}"))?,
        ),
        _ => None,
    };
    let manifest = json!({
        "schema": "rillml-intelligence-training-manifest-v84",
        "label": cli.label,
        "kind": kind_name(cli.kind),
        "seed": cli.seed,
        "epochs": cli.epochs,
        "rows": rows,
        "rowsRead": rows,
        "samples": samples,
        "samplesUsed": samples,
        "samplesBeforeDiagnosticLimit": samples_before_limit,
        "effective_weight": effective_weight,
        "effectiveWeight": effective_weight,
        "effectiveWeightRead": effective_weight_read,
        "optimizer_steps": optimizer_steps,
        "optimizerSteps": optimizer_steps,
        "acceptedSteps": export.accepted_steps,
        "optimizerStepsPerEpochBudget": samples,
        "inputSha256": input_sha256,
        "input_sha256": input_sha256,
        "dataSha256": training_input_sha256,
        "data_sha256": training_input_sha256,
        "dataHashScope": "concatenated exact bytes of --input only; --weights is additional join metadata and is included in inputSha256",
        "samplesSha256": samples_sha256,
        "samples_sha256": samples_sha256,
        "samplesHashScope": "canonical JSON of exactly the post-limit samples passed to the model, including transformed targets and weights",
        "inputHashAlgorithm": "sha256(concatenated exact compressed/file bytes in CLI order: all --input then all --weights); per-file sha256 values are in inputs[]",
        "trainingInputSha256": training_input_sha256,
        "weightInputSha256": weight_input_sha256,
        "inputs": input_identities.iter().map(InputIdentity::json).collect::<Vec<_>>(),
        "weightInputFiles": weight_paths.len(),
        "weightRowsRead": weight_rows,
        "weightEntries": weights.len(),
        "weightJoin": {
            "key": ["scenario_id", "action_id"],
            "rowWeightSamples": row_weights,
            "externalWeightSamples": joined_weights,
            "missingWeightPolicy": "error; absent row weight is never silently treated as 1",
            "conflictingDuplicatePolicy": "error for unequal duplicate weights",
        },
        "targetMapping": match cli.kind {
            Kind::LinearMultihead | Kind::MlpMultihead => json!({
                "quality": "target.quality",
                "cost": "target.actual_cost",
                "latency": "target.actual_latency / 1.5 for loss; export layout records normalized head",
                "timeout": "target.sla_timeout",
                "missing": "null or absent fields are None and masked per head; no zero imputation",
                "headTargetPresentCounts": head_present,
                "utility": "not used as a quality/cost/latency label",
            }),
            _ => json!({
                "scalar": "numeric target, or target.utility for a structured object",
                "temporal": "only feedback for the current selected step's real outcome; target.utility",
            }),
        },
        "residualHeuristic": cli.residual_heuristic,
        "semantics": research_semantics,
        "residual": {
            "enabled": cli.residual_heuristic,
            "definition": "ability=clamp(0.67+0.75*f7-0.67*f0+0.44*f4*(f8-0.5),0,1); ability*f11-f5*f9-f6*f10-0.7*max(0,f1-raw)",
            "source": "rill_runtime::routing_heuristic_v4",
            "targetTransform": target_transform,
            "scalarTargetsTransformed": residual_targets,
            "directAndResidualMixed": false,
        },
        "temporal": if cli.kind == Kind::Temporal {
            json!({
                "reference": "pack/tools/neural_v82.py examples(ep, mode='dual16')",
                "mode": "dual16",
                "eventOrder": "drain ordered feedback with step < current step and arrival_ms <= now before current decision; record current decision after example",
                "selection": "last 8 recent events + up to 7 additional observed events; same candidate first, then newest serial; chronological output",
                "tokens": "36 fields: 24 expanded features; quality,cost,latency/1.5,timeout,utility/2,age,lag,sameCandidate,observed,query,actionPresent,probe",
                "interactionRounding": "Python round(x,8), ties-to-even",
                "targetSource": "feedback at the current step only; no unselected/oracle outcomes",
                "historyImplementation": "rill_intelligence::neural::HistorySelection",
            })
        } else { Value::Null },
        "historyPooling": if cli.kind == Kind::HistoryPooling {
            json!({
                "architecture": "historyPooling",
                "architectureVersion": "history-pooling-v1",
                "representation": "noAttentionPool",
                "attention": "none; no Q/K/V parameters and no TemporalEncoder calls",
                "tokens": "same episode_samples/dual16 tokens, labels, order and weights as temporal",
                "projection": "shared 36->16 + tanh",
                "history": "mean over observed history only; empty history is zero with explicit mask=false",
                "head": "history mean + current query = 32 -> 16 tanh -> 1",
                "parameterCount": POOLING_PARAMS,
                "target": if cli.residual_heuristic { "reward - prior exactly once" } else { "reward directly" },
            })
        } else { Value::Null },
        "optimizer": {
            "learningRate": cli.learning_rate,
            "epsilon": optimizer.epsilon,
            "globalClipNorm": cli.global_clip_norm,
            "huberDelta": cli.huber_delta,
            "l2": cli.l2,
            "coreAdaGrad": cli.adagrad,
            "contract": export.optimizer_contract,
            "stateFile": "optimizer.json",
            "stateSha256": optimizer_sha256,
        },
        "parameters": {
            "file": "parameters.json",
            "count": export.parameter_count,
            "layout": export.parameter_layout,
            "epochs": cli.epochs,
            "sha256": parameters_sha256,
            "fileSha256": parameters_file_sha256,
        },
        "parametersSha256": parameters_sha256,
        "parameters_sha256": parameters_sha256,
        "parametersFileSha256": parameters_file_sha256,
        "optimizerSha256": optimizer_sha256,
        "optimizer_sha256": optimizer_sha256,
        "optimizerFileSha256": optimizer_file_sha256,
        "modelDigest": export.model_digest,
        "optimizerDigest": export.optimizer_digest,
        "initialState": {
            "file": "initialState.json",
            "fileSha256": initial_state_file_sha256,
            "semantics": "initial state for subsequent Runtime evaluation, containing post-offline-fit parameters and optimizer state; not the pre-training seed",
        },
        "diagnosticMaxSamples": cli.max_samples,
        "max_samples": cli.max_samples,
        "maxSamplesDiagnosticOnly": true,
        "maxSamplesApplied": diagnostic_limit,
        "formalTrainingEligibility": "caller must verify full intended input set, epochs and preregistered budget; absence of --max-samples alone does not establish a formal run",
        "maxSamplesWarning": if diagnostic_limit {
            "DIAGNOSTIC LIMIT APPLIED: post-parse truncation means rowsRead and samples differ; not full-data budget evidence"
        } else {
            "no max_samples truncation; this still does not independently certify a formal/full study run"
        },
        "sourceSha256": cli.source_sha,
        "sourceShaContract": "optional caller-declared source revision; not derived from the working tree",
        "restore": runtime_injection,
        "reports": reports,
        "qualification": "real Rust offline optimization and Runtime typed injection check; not independent holdout evidence",
    });
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    let manifest_bytes = {
        let mut bytes = manifest_bytes;
        bytes.push(b'\n');
        bytes
    };

    fs::create_dir(&cli.output_dir).map_err(|e| {
        format!(
            "create output_dir {}: {e} (parent directory must exist)",
            cli.output_dir.display()
        )
    })?;
    let write_result = (|| -> Result<(), String> {
        for (name, bytes) in &artifact_bytes {
            fs::write(cli.output_dir.join(name), bytes)
                .map_err(|e| format!("write {name}: {e}"))?;
        }
        fs::write(
            cli.output_dir.join("training-manifest.json"),
            &manifest_bytes,
        )
        .map_err(|e| format!("write training-manifest.json: {e}"))?;
        Ok(())
    })();
    if let Err(error) = write_result {
        for name in artifact_bytes.keys() {
            let _ = fs::remove_file(cli.output_dir.join(name));
        }
        let _ = fs::remove_file(cli.output_dir.join("training-manifest.json"));
        let _ = fs::remove_dir(&cli.output_dir);
        return Err(error);
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "output": cli.output_dir,
            "manifestSha256": sha_bytes(&manifest_bytes),
            "rows": rows,
            "samples": samples,
            "effective_weight": effective_weight,
            "optimizer_steps": optimizer_steps,
            "inputSha256": input_sha256,
            "parametersSha256": parameters_sha256,
            "optimizerSha256": optimizer_sha256,
            "runtimeInjectionValidated": true,
        }))
        .map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_actual_outcome_fields_and_missing_mask() {
        let row = json!({"target": {
            "quality": 0.7,
            "actual_cost": 0.2,
            "actual_latency": 0.9,
            "sla_timeout": true,
            "utility": 0.4
        }});
        let targets = structured_targets(&row).unwrap();
        assert_eq!(targets.quality, Some(0.7));
        assert_eq!(targets.cost, Some(0.2));
        assert_eq!(targets.latency, Some(0.9));
        assert_eq!(targets.timeout, Some(true));

        let missing = json!({"target": {
            "quality": null,
            "actual_cost": 0.2,
            "actual_latency": null,
            "sla_timeout": null
        }});
        let targets = structured_targets(&missing).unwrap();
        assert_eq!(target_count(&targets), 1);
        assert_eq!(targets.quality, None);
        assert_eq!(targets.latency, None);
        assert_eq!(targets.timeout, None);
    }

    #[test]
    fn round8_matches_routing_interaction_examples() {
        assert_eq!(round8(0.7215625950000001), 0.7215626);
        assert_eq!(
            expand12(&[
                0.78, 0.68, 0.97, 0.91, 0.88, 0.18, 0.72, 0.91, 0.45, 0.31, 0.53, 0.70
            ])
            .unwrap()[12],
            round8(0.78 * 0.91)
        );
    }

    #[test]
    fn linear_multihead_state_has_runtime_serde_layout() {
        let config = OptimizerConfig::default();
        let model = RuntimeLinearMultiHeadV1::new(config).unwrap();
        let value = serde_json::to_value(&model).unwrap();
        let object = value.as_object().unwrap();
        assert_eq!(
            object.keys().map(String::as_str).collect::<Vec<_>>(),
            ["config", "optimizer", "weights"]
        );
        assert_eq!(value["weights"].as_array().unwrap().len(), 100);
        assert_eq!(value["optimizer"]["accepted_steps"], 0);
        assert!(value["config"].get("learning_rate").is_some());
        let restored: RuntimeLinearMultiHeadV1 = serde_json::from_value(value).unwrap();
        restored.validate().unwrap();
    }

    #[test]
    fn residual_target_subtracts_exact_runtime_prior() {
        let mut features = vec![0.0; 24];
        features[..12].copy_from_slice(&[
            0.36, 0.6, 0.95, 0.95, 0.27, 0.22, 0.25, 0.84, 0.64, 0.18, 0.22, 0.94,
        ]);
        for value in &mut features[12..] {
            *value = 0.1;
        }
        let prior = routing_heuristic_v4(&features);
        let row = json!({"target": 0.75});
        assert_eq!(
            transformed_scalar_target(&row, &features, true).unwrap(),
            0.75 - prior
        );
        assert_eq!(
            transformed_scalar_target(&row, &features, false).unwrap(),
            0.75
        );
        let object = json!({"target": {"utility": 0.4}});
        assert_eq!(
            transformed_scalar_target(&object, &features, true).unwrap(),
            0.4 - prior
        );
    }

    #[test]
    fn missing_external_weight_is_an_error_not_an_implicit_one() {
        let row = json!({"scenario_id": "s", "action_id": "a", "target": 0.2});
        let mut joined = 0;
        assert!(resolve_weight(&row, &BTreeMap::new(), &mut joined).is_err());
        let table = BTreeMap::from([(("s".into(), "a".into()), 0.125)]);
        assert_eq!(
            resolve_weight(&row, &table, &mut joined).unwrap(),
            (0.125, "weights_table")
        );
        assert_eq!(joined, 1);
    }

    #[test]
    fn dual16_feedback_token_contains_all_outcome_fields_and_flags() {
        let mut history = rill_intelligence::neural::HistorySelection::new();
        let features = [0.2; 24];
        history
            .record_decision(0, Some("a"), &features, true)
            .unwrap();
        history
            .record_feedback(
                0,
                10,
                Some("a"),
                &features,
                true,
                rill_intelligence::neural::HistoryOutcome {
                    quality: 0.75,
                    cost: 0.25,
                    latency: 0.6,
                    sla_timeout: false,
                    utility: 0.4,
                },
            )
            .unwrap();
        let tokens = history.tokens(20, 100, Some("a"), &features).unwrap();
        assert_eq!(tokens.len(), 3);
        let decision = tokens[0].to_vec();
        assert_eq!(&decision[24..29], &[0.0; 5]);
        assert_eq!(decision[29], 0.2);
        assert_eq!(decision[30], 0.0);
        assert_eq!(&decision[31..36], &[1.0, 0.0, 0.0, 1.0, 1.0]);
        let feedback = tokens[1].to_vec();
        assert_eq!(&feedback[24..29], &[0.75, 0.25, 0.6 / 1.5, 0.0, 0.2]);
        assert_eq!(feedback[29], 0.1);
        assert_eq!(feedback[30], 0.1);
        assert_eq!(&feedback[31..36], &[1.0, 1.0, 0.0, 1.0, 1.0]);
        let query = tokens[2].to_vec();
        assert_eq!(&query[24..31], &[0.0; 7]);
        assert_eq!(&query[31..36], &[1.0, 0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn history_pooling_export_injects_and_never_emits_temporal_head() {
        for residual in [false, true] {
            let episode = json!({
                "ttl_ms": 5000,
                "steps": [{
                    "step": 0,
                    "now_ms": 0,
                    "candidates": [{"id": "a", "features12": vec![0.2; 12]}],
                    "action": "a",
                    "mode": "exploit"
                }],
                "feedback": [{
                    "step": 0,
                    "action": "a",
                    "arrival_ms": 10,
                    "outcome": {
                        "quality": 0.8,
                        "actual_cost": 0.2,
                        "actual_latency": 0.2,
                        "sla_timeout": false,
                        "utility": 0.6
                    }
                }]
            });
            let parsed: NeuralEpisode = serde_json::from_value(episode).unwrap();
            let temporal = episode_samples(parsed, residual).unwrap();
            let features = expand12(&[0.2; 12]).unwrap();
            let prior = routing_heuristic_v4(&features);
            assert_eq!(temporal[0].target, if residual { 0.6 - prior } else { 0.6 });
            let pooling = pooling_samples(&temporal);
            assert_eq!(pooling[0].target, temporal[0].target);
            let mut reports = Vec::new();
            let export = export_history_pooling(
                41,
                OptimizerConfig::default(),
                1,
                &temporal,
                &mut reports,
                residual,
            )
            .unwrap();
            assert_eq!(export.parameter_count, POOLING_PARAMS);
            assert_eq!(export.accepted_steps, 1);
            assert_eq!(
                export.initial_state["config"]["semantics"]["outputMode"],
                if residual { "residual" } else { "direct" }
            );
            assert_eq!(
                export.initial_state["config"]["semantics"]["representation"],
                "noAttentionPool"
            );
            for forbidden in [
                "headState.json",
                "headParameters.json",
                "headOptimizer.json",
            ] {
                assert!(!export.extra.contains_key(forbidden), "{forbidden}");
            }
            let mut argv = vec![
                "rillml-intelligence-train",
                "--kind",
                "historyPooling",
                "--input",
                "unused",
                "--output-dir",
                "unused",
                "--label",
                "smoke",
            ];
            if residual {
                argv.push("--residual-heuristic");
            }
            let cli = Cli::try_parse_from(argv).unwrap();
            let checked = verify_runtime_injection(&cli, Kind::HistoryPooling, &export).unwrap();
            assert_eq!(checked["validated"], true);
            assert_eq!(checked["poolingAcceptedSteps"], 1);
        }
    }
}
