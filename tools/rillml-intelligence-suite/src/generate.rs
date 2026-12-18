//! Streaming dataset generation: D01-D11, canonical JSONL shards with gzip,
//! separate oracle material, and a manifest binding every shard by SHA-256.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::env::{ACTIONS, Family, Observation, Sim, Targets};
use crate::protocol::Protocol;
use crate::rng::{Rng, STREAM_BEHAVIOR, derive};

pub const GENERATOR_ID: &str = "rillml-intelligence-generator-v1.3";
pub const SCHEMA_VERSION: u32 = 1;
pub const FIXTURE_STEPS: u64 = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetsRecord {
    pub success: Option<f64>,
    pub latency: Option<f64>,
    pub cost: Option<f64>,
    pub risk: Option<f64>,
}

impl From<Targets> for TargetsRecord {
    fn from(targets: Targets) -> Self {
        Self {
            success: targets.success,
            latency: targets.latency,
            cost: targets.cost,
            risk: targets.risk,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: u64,
    pub tick: u64,
    pub timestamp_ms: u64,
    pub observable_context: [f64; 24],
    pub legal_actions: Vec<usize>,
    pub selected_action: usize,
    pub selection_probability: f64,
    pub decision_id: String,
    pub feedback_id: String,
    pub feedback_decision_id: String,
    pub feedback_arrival_tick: u64,
    pub targets: TargetsRecord,
    pub missing_mask: u8,
    pub feedback_delivered: bool,
    pub terminal: bool,
    pub realized_utility: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub schema_version: u32,
    pub episode_id: String,
    pub environment_id: String,
    pub family: String,
    pub split: String,
    pub block: u64,
    pub seed: u64,
    pub generator: String,
    pub behavior: String,
    pub steps: Vec<StepRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleStep {
    pub step: u64,
    pub oracle_action: usize,
    pub oracle_utility: f64,
    pub expected_utility: [f64; ACTIONS],
    pub expected_utility_without_history: [f64; ACTIONS],
    pub legal_actions: Vec<usize>,
    pub random_utility: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleRecord {
    pub episode_id: String,
    pub family: String,
    pub split: String,
    pub seed: u64,
    pub latent_visible_to_training: bool,
    pub oracle_action_visible_to_training: bool,
    pub steps: Vec<OracleStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardEntry {
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub steps: u64,
    pub trajectories: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyManifest {
    pub family: String,
    pub split: String,
    pub trajectories: u64,
    pub steps: u64,
    pub shards: Vec<ShardEntry>,
    pub oracle_shards: Vec<ShardEntry>,
    pub parameter_digest_train: String,
    pub parameter_digest_eval: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub schema: String,
    pub generator: String,
    pub generator_source_sha256: String,
    pub protocol_sha256: String,
    pub split: String,
    pub families: Vec<FamilyManifest>,
    pub total_steps: u64,
    pub total_feedback: u64,
    pub total_trajectories: u64,
    pub seeds: Vec<u64>,
    pub oracle_policy: String,
    pub training_visible_oracle: bool,
    pub generated_at: String,
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub struct GenerateOptions {
    pub split: String,
    pub out: PathBuf,
    pub trajectories_per_family: u64,
    pub steps_per_trajectory: u64,
    pub blocks: u64,
    pub shard_steps: u64,
    pub families: Vec<Family>,
}

struct ShardWriter {
    prefix: String,
    shard_steps: u64,
    current: Option<(PathBuf, GzEncoder<BufWriter<File>>, u64, u64)>,
    entries: Vec<ShardEntry>,
    index: u64,
}

impl ShardWriter {
    fn new(prefix: String, shard_steps: u64) -> Self {
        Self {
            prefix,
            shard_steps,
            current: None,
            entries: Vec::new(),
            index: 0,
        }
    }

    fn write_line(&mut self, line: &[u8], step_count: u64) -> Result<(), String> {
        if self
            .current
            .as_ref()
            .is_none_or(|(_, _, steps, _)| *steps >= self.shard_steps)
        {
            self.close_current()?;
            let path = PathBuf::from(format!("{}-{:05}.jsonl.gz", self.prefix, self.index));
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
            }
            let file =
                File::create(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
            let encoder = GzEncoder::new(BufWriter::new(file), Compression::default());
            self.current = Some((path, encoder, 0, 0));
            self.index += 1;
        }
        let (_, encoder, steps, trajectories) = self.current.as_mut().unwrap();
        encoder.write_all(line).map_err(|e| format!("write: {e}"))?;
        encoder
            .write_all(b"\n")
            .map_err(|e| format!("write: {e}"))?;
        *trajectories += 1;
        *steps += step_count;
        Ok(())
    }

    fn close_current(&mut self) -> Result<(), String> {
        if let Some((path, encoder, steps, trajectories)) = self.current.take() {
            let mut writer = encoder.finish().map_err(|e| format!("finish: {e}"))?;
            writer.flush().map_err(|e| format!("flush: {e}"))?;
            drop(writer);
            let sha = sha256_file(&path)?;
            let bytes = fs::metadata(&path).map_err(|e| e.to_string())?.len();
            self.entries.push(ShardEntry {
                path: path.display().to_string(),
                sha256: sha,
                bytes,
                steps,
                trajectories,
            });
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<ShardEntry>, String> {
        self.close_current()?;
        Ok(self.entries)
    }
}

pub fn generate(protocol: &Protocol, options: &GenerateOptions) -> Result<DatasetManifest, String> {
    if protocol.dataset.holdout_sealed && options.split == "holdout" {
        return Err("holdout is sealed: only the independent executor may generate it".into());
    }
    fs::create_dir_all(&options.out).map_err(|e| format!("mkdir: {e}"))?;
    let mut families = Vec::new();
    let mut seeds = Vec::new();
    let mut total_steps = 0u64;
    let mut total_feedback = 0u64;
    let mut total_trajectories = 0u64;

    for family in &options.families {
        let family_index = protocol.family_index(family.name());
        let data_prefix = options
            .out
            .join(&options.split)
            .join(family.name())
            .join("data");
        let oracle_prefix = options
            .out
            .join("oracle")
            .join(&options.split)
            .join(family.name())
            .join("oracle");
        let mut data_writer =
            ShardWriter::new(data_prefix.display().to_string(), options.shard_steps);
        let mut oracle_writer =
            ShardWriter::new(oracle_prefix.display().to_string(), options.shard_steps);
        let mut train_digest = String::new();
        let mut eval_digest = String::new();
        let mut family_steps = 0u64;

        for trajectory_index in 0..options.trajectories_per_family {
            let block = trajectory_index % options.blocks.max(1);
            let index = trajectory_index / options.blocks.max(1);
            let seed = protocol.trajectory_seed(&options.split, family_index, block, index);
            seeds.push(seed);
            let mut sim = Sim::new(*family, &options.split, seed, &protocol.objective_weights)?;
            if train_digest.is_empty() {
                train_digest = sim.parameter_digest();
            }
            eval_digest = sim.parameter_digest();
            let mut behavior_rng = Rng::new(derive(seed, STREAM_BEHAVIOR, 1));
            let episode_id = format!("{}-{}-{}-{}", options.split, family.name(), block, index);
            let mut steps = Vec::with_capacity(options.steps_per_trajectory as usize);
            let mut oracle_steps = Vec::with_capacity(options.steps_per_trajectory as usize);
            for step in 0..options.steps_per_trajectory {
                let observation: Observation = sim.observe();
                let legal = observation.legal_indices();
                let action = legal[behavior_rng.below(legal.len())];
                let probability = 1.0 / legal.len() as f64;
                let result = sim.step(action)?;
                let decision_id = format!("{episode_id}-d{step}");
                let feedback_id = format!("{episode_id}-f{step}");
                let (oracle_action, oracle_utility) = (result.oracle_action, result.oracle_utility);
                let expected = result.expected_utility;
                let expected_no_history = result.expected_utility_without_history;
                steps.push(StepRecord {
                    step,
                    tick: step,
                    timestamp_ms: step * 1000,
                    observable_context: observation.features,
                    legal_actions: legal,
                    selected_action: action,
                    selection_probability: probability,
                    decision_id: decision_id.clone(),
                    feedback_id: feedback_id.clone(),
                    feedback_decision_id: decision_id,
                    feedback_arrival_tick: step + result.delay,
                    targets: result.targets.into(),
                    missing_mask: result.targets.mask,
                    feedback_delivered: !result.dropped,
                    terminal: step + 1 == options.steps_per_trajectory,
                    realized_utility: result.utility,
                });
                oracle_steps.push(OracleStep {
                    step,
                    oracle_action,
                    oracle_utility,
                    expected_utility: expected,
                    expected_utility_without_history: expected_no_history,
                    legal_actions: observation.legal_indices(),
                    random_utility: result.random_utility,
                });
                if !result.dropped {
                    total_feedback += 1;
                }
                family_steps += 1;
                total_steps += 1;
            }
            let trajectory = TrajectoryRecord {
                schema_version: SCHEMA_VERSION,
                episode_id,
                environment_id: format!("{}-{}", family.name(), options.split),
                family: family.name().into(),
                split: options.split.clone(),
                block,
                seed,
                generator: GENERATOR_ID.into(),
                behavior: "uniform-legal".into(),
                steps,
            };
            let line = serde_json::to_vec(&trajectory).map_err(|e| e.to_string())?;
            data_writer.write_line(&line, options.steps_per_trajectory)?;
            let oracle = OracleRecord {
                episode_id: trajectory.episode_id.clone(),
                family: family.name().into(),
                split: options.split.clone(),
                seed,
                latent_visible_to_training: false,
                oracle_action_visible_to_training: false,
                steps: oracle_steps,
            };
            let line = serde_json::to_vec(&oracle).map_err(|e| e.to_string())?;
            oracle_writer.write_line(&line, options.steps_per_trajectory)?;
            total_trajectories += 1;
        }
        let data_shards = data_writer.finish()?;
        let oracle_shards = oracle_writer.finish()?;
        families.push(FamilyManifest {
            family: family.name().into(),
            split: options.split.clone(),
            trajectories: options.trajectories_per_family,
            steps: family_steps,
            shards: data_shards,
            oracle_shards,
            parameter_digest_train: train_digest,
            parameter_digest_eval: eval_digest,
        });
    }

    // Bind generator and protocol identity.
    let generator_source_sha256 = sha256_bytes(include_bytes!("env.rs"));
    let protocol_sha256 = sha256_bytes(&serde_json::to_vec(protocol).map_err(|e| e.to_string())?);
    let manifest = DatasetManifest {
        schema: "rillml-intelligence-dataset-v1".into(),
        generator: GENERATOR_ID.into(),
        generator_source_sha256,
        protocol_sha256,
        split: options.split.clone(),
        families,
        total_steps,
        total_feedback,
        total_trajectories,
        seeds,
        oracle_policy: "markov-mean-oracle".into(),
        training_visible_oracle: false,
        generated_at: "deterministic".into(),
    };
    let path = options.out.join(format!("manifest-{}.json", options.split));
    fs::write(
        &path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write manifest: {e}"))?;
    Ok(manifest)
}

/// Regenerate a sampled set of trajectories and compare every observable field
/// with the frozen corpus. This binds corpus identity to the in-process replay
/// used by the online harness.
pub fn verify_stream(
    protocol: &Protocol,
    dataset: &Path,
    split: &str,
    sample: u64,
) -> Result<serde_json::Value, String> {
    use std::io::{BufRead, BufReader};

    let manifest_path = dataset.join(format!("manifest-{split}.json"));
    let manifest: DatasetManifest = serde_json::from_slice(
        &fs::read(&manifest_path).map_err(|e| format!("read manifest: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let mut checked = 0u64;
    let mut mismatches = 0u64;
    let mut compared_steps = 0u64;
    for family_manifest in &manifest.families {
        let family = Family::parse(&family_manifest.family).ok_or("unknown family")?;
        let needed = sample.min(family_manifest.trajectories);
        if needed == 0 {
            continue;
        }
        let mut remaining = needed;
        for shard in &family_manifest.shards {
            if remaining == 0 {
                break;
            }
            let file = File::open(&shard.path).map_err(|e| format!("open shard: {e}"))?;
            let reader = BufReader::new(flate2::read::GzDecoder::new(file));
            for line in reader.lines() {
                if remaining == 0 {
                    break;
                }
                let line = line.map_err(|e| e.to_string())?;
                let record: TrajectoryRecord =
                    serde_json::from_str(&line).map_err(|e| format!("parse record: {e}"))?;
                let mut sim = Sim::new(family, split, record.seed, &protocol.objective_weights)?;
                let mut behavior_rng = Rng::new(derive(record.seed, STREAM_BEHAVIOR, 1));
                for expected in &record.steps {
                    let observation = sim.observe();
                    let legal = observation.legal_indices();
                    if legal != expected.legal_actions
                        || observation.features != expected.observable_context
                    {
                        mismatches += 1;
                    }
                    let action = legal[behavior_rng.below(legal.len())];
                    sim.step(action)?;
                    compared_steps += 1;
                }
                checked += 1;
                remaining -= 1;
            }
        }
    }
    Ok(serde_json::json!({
        "schema": "rillml-intelligence-stream-verification-v1",
        "split": split,
        "checked_trajectories": checked,
        "compared_steps": compared_steps,
        "mismatches": mismatches,
        "manifest_sha256": sha256_file(&manifest_path)?,
        "generator_sha256": manifest.generator_source_sha256,
        "passed": mismatches == 0 && checked > 0,
    }))
}
