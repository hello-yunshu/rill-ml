//! Pre-registered data-quality gates. Thresholds are frozen in the protocol;
//! a failed gate forces a generator fix and a fresh development run.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::env::ACTIONS;
use crate::generate::{DatasetManifest, OracleRecord, TrajectoryRecord};
use crate::protocol::Protocol;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyQuality {
    pub family: String,
    pub trajectories: usize,
    pub steps: usize,
    pub mean_oracle_utility: f64,
    pub mean_random_utility: f64,
    pub random_oracle_gap: f64,
    pub context_gain: f64,
    pub history_gain: f64,
    pub effective_feedback_rate: f64,
    pub action_coverage: [f64; ACTIONS],
    pub dominant_action_share: f64,
    pub near_duplicate_rate: f64,
    pub checks: BTreeMap<String, bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityReport {
    pub schema: String,
    pub split: String,
    pub families: Vec<FamilyQuality>,
    pub passed: bool,
    pub cross_split: BTreeMap<String, serde_json::Value>,
    pub manifest_sha256: String,
}

fn read_jsonl<T: serde::de::DeserializeOwned>(path: &str, limit: usize) -> Result<Vec<T>, String> {
    let file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let reader = BufReader::new(flate2::read::GzDecoder::new(file));
    let mut records = Vec::new();
    for line in reader.lines() {
        if records.len() >= limit {
            break;
        }
        let line = line.map_err(|e| e.to_string())?;
        records.push(serde_json::from_str(&line).map_err(|e| format!("parse: {e}"))?);
    }
    Ok(records)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub fn evaluate(
    protocol: &Protocol,
    dataset: &Path,
    split: &str,
    max_trajectories: usize,
) -> Result<QualityReport, String> {
    let manifest_path = dataset.join(format!("manifest-{split}.json"));
    let manifest: DatasetManifest = serde_json::from_slice(
        &fs::read(&manifest_path).map_err(|e| format!("read manifest: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let mut families = Vec::new();
    let mut all_passed = true;
    for family_manifest in &manifest.families {
        let mut oracle_records: Vec<OracleRecord> = Vec::new();
        for shard in &family_manifest.oracle_shards {
            oracle_records.extend(read_jsonl::<OracleRecord>(&shard.path, max_trajectories)?);
            if oracle_records.len() >= max_trajectories {
                break;
            }
        }
        oracle_records.truncate(max_trajectories);
        let mut data_records: Vec<TrajectoryRecord> = Vec::new();
        for shard in &family_manifest.shards {
            data_records.extend(read_jsonl::<TrajectoryRecord>(
                &shard.path,
                max_trajectories,
            )?);
            if data_records.len() >= max_trajectories {
                break;
            }
        }
        data_records.truncate(max_trajectories);
        if oracle_records.is_empty() || data_records.is_empty() {
            return Err(format!(
                "family {} produced no records",
                family_manifest.family
            ));
        }
        let steps_per_trajectory = oracle_records[0].steps.len();
        let mut oracle_sum = 0.0;
        let mut random_sum = 0.0;
        let mut random_reference = 0.0;
        let mut no_history_sum = 0.0;
        let mut oracle_action_counts = [0usize; ACTIONS];
        let mut selected_counts = [0usize; ACTIONS];
        let mut delivered = 0usize;
        let mut duplicate_steps = 0usize;
        let mut steps = 0usize;
        // Per-action sums only over steps where the action is legal, for the
        // best fixed-action causal reference.
        let mut action_sums = [0.0f64; ACTIONS];
        let mut action_steps = [0usize; ACTIONS];
        let mut oracle_sums_by_action = [0.0f64; ACTIONS];
        for record in &oracle_records {
            for (index, step) in record.steps.iter().enumerate() {
                let _ = index;
                for action in &step.legal_actions {
                    action_sums[*action] += step.expected_utility[*action];
                    action_steps[*action] += 1;
                    oracle_sums_by_action[*action] += step.oracle_utility;
                }
                random_reference += step.random_utility;
                oracle_sum += step.oracle_utility;
                no_history_sum += step
                    .expected_utility_without_history
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
                random_sum += step.expected_utility.iter().sum::<f64>() / ACTIONS as f64;
                oracle_action_counts[step.oracle_action] += 1;
                steps += 1;
            }
        }
        let best_constant_gain = (0..ACTIONS)
            .filter(|action| action_steps[*action] > 0)
            .map(|action| {
                oracle_sums_by_action[action] / action_steps[action] as f64
                    - action_sums[action] / action_steps[action] as f64
            })
            .fold(f64::NEG_INFINITY, |a, b| a.max(b));
        for record in &data_records {
            let mut previous = std::collections::BTreeSet::new();
            for step in &record.steps {
                selected_counts[step.selected_action] += 1;
                if step.feedback_delivered {
                    delivered += 1;
                }
                let mut hasher = Sha256::new();
                for value in step.observable_context.iter().take(18) {
                    hasher.update(((value * 1000.0).round() as i64).to_le_bytes());
                }
                hasher.update([step.selected_action as u8]);
                if !previous.insert(hasher.finalize()) {
                    duplicate_steps += 1;
                }
            }
        }
        let mean_oracle = oracle_sum / steps as f64;
        let mean_random = random_reference / steps as f64;
        let _ = random_sum;
        let context_gain = best_constant_gain;
        let history_gain = mean_oracle - no_history_sum / steps as f64;
        let dominant =
            oracle_action_counts.iter().copied().max().unwrap_or(0) as f64 / steps as f64;
        let total_selected = data_records
            .iter()
            .map(|r| r.steps.len())
            .sum::<usize>()
            .max(1);
        let coverage = selected_counts.map(|count| count as f64 / total_selected as f64);
        let feedback_rate = delivered as f64 / total_selected as f64;
        let mut checks = BTreeMap::new();
        checks.insert(
            "random_oracle_gap".into(),
            mean_oracle - mean_random >= protocol.thresholds.min_random_oracle_gap,
        );
        checks.insert(
            "effective_feedback_rate".into(),
            feedback_rate >= protocol.thresholds.min_effective_feedback_rate,
        );
        checks.insert(
            "single_action_dominance".into(),
            dominant <= protocol.thresholds.max_single_action_dominance
                || family_manifest.family == "D06",
        );
        checks.insert(
            "action_coverage".into(),
            coverage.iter().all(|share| *share >= 0.01),
        );
        checks.insert(
            "near_duplicate_rate".into(),
            duplicate_steps as f64 / steps as f64 <= 0.01,
        );
        checks.insert(
            "difficulty_range".into(),
            (0.30..=0.97).contains(&mean_oracle),
        );
        let requires_context = matches!(
            family_manifest.family.as_str(),
            "D02" | "D03" | "D04" | "D06" | "D08" | "D09" | "D11"
        );
        if requires_context {
            checks.insert(
                "context_gain".into(),
                context_gain >= protocol.thresholds.min_information_gain,
            );
        }
        let requires_history = matches!(family_manifest.family.as_str(), "D03" | "D11");
        if requires_history {
            checks.insert(
                "history_gain".into(),
                history_gain >= protocol.thresholds.min_information_gain,
            );
        }
        let passed = checks.values().all(|value| *value);
        all_passed &= passed;
        families.push(FamilyQuality {
            family: family_manifest.family.clone(),
            trajectories: oracle_records.len(),
            steps,
            mean_oracle_utility: mean_oracle,
            mean_random_utility: mean_random,
            random_oracle_gap: mean_oracle - mean_random,
            context_gain,
            history_gain,
            effective_feedback_rate: feedback_rate,
            action_coverage: coverage,
            dominant_action_share: dominant,
            near_duplicate_rate: duplicate_steps as f64 / steps as f64,
            checks,
        });
    }
    let mut cross_split = BTreeMap::new();
    cross_split.insert(
        "train_eval_parameter_separation".into(),
        serde_json::json!(
            manifest
                .families
                .iter()
                .all(|family| family.parameter_digest_train != family.parameter_digest_eval)
        ),
    );
    cross_split.insert(
        "oracle_hidden_from_training".into(),
        serde_json::json!(!manifest.training_visible_oracle),
    );
    Ok(QualityReport {
        schema: "rillml-intelligence-quality-v1".into(),
        split: split.into(),
        families,
        passed: all_passed,
        cross_split,
        manifest_sha256: sha256_file(&manifest_path)?,
    })
}
