//! Frozen 1.10 intelligence protocol: splits, seeds, candidates, budgets and
//! thresholds. The protocol file is the single source of truth for every run;
//! experiments never read Validation/Holdout feedback to change it.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::rng::{STREAM_ENV, derive};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Protocol {
    pub schema: String,
    pub version: String,
    pub status: String,
    pub frozen_at: String,
    pub actions: usize,
    pub features: usize,
    pub families: Vec<String>,
    pub primary_families: Vec<String>,
    pub neural_domain: Vec<String>,
    pub splits: BTreeMap<String, SplitSpec>,
    pub budget: Budget,
    pub model_seeds: Vec<u64>,
    pub candidates: Vec<CandidateSpec>,
    pub thresholds: Thresholds,
    pub exploration: Exploration,
    pub statistics: Statistics,
    pub objective_weights: [f64; 4],
    pub dataset: DatasetSpec,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DatasetSpec {
    pub schema_version: u32,
    pub generator: String,
    pub behavior: String,
    pub normalization: String,
    pub shard_steps: u64,
    pub holdout_sealed: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SplitSpec {
    pub trajectories_per_family: u64,
    pub steps_per_trajectory: u64,
    pub blocks: u64,
    pub seed_salt: u64,
    pub purpose: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Budget {
    pub train_interactions: u64,
    pub candidate_updates: u64,
    pub smoke_trajectories_per_family: u64,
    pub pilot_trajectories_per_family: u64,
    pub cpu_core_hours: f64,
    pub wall_hours: f64,
    pub disk_gib: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CandidateSpec {
    pub id: String,
    pub module: String,
    pub family: String,
    pub budget_fraction: f64,
    pub notes: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Thresholds {
    pub min_normalized_utility_gain: f64,
    pub min_seed_wins: usize,
    pub bootstrap_lower_bound_gt: f64,
    pub max_safety_relative_regression: f64,
    pub max_decision_p95_us: f64,
    pub max_learn_p95_us: f64,
    pub max_model_bytes: u64,
    pub max_state_bytes: u64,
    pub min_random_oracle_gap: f64,
    pub min_effective_feedback_rate: f64,
    pub max_single_action_dominance: f64,
    pub min_information_gain: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Exploration {
    pub epsilon: f64,
    pub temperature: f64,
    pub p_min: f64,
    pub probe_epsilon: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Statistics {
    pub bootstrap_resamples: usize,
    pub alpha: f64,
    pub cluster_unit: String,
    pub holm_family: String,
}

impl Protocol {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("read protocol: {e}"))?;
        let protocol: Self =
            serde_json::from_str(&raw).map_err(|e| format!("parse protocol: {e}"))?;
        protocol.validate()?;
        Ok(protocol)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema != "rillml-intelligence-protocol-v1" {
            return Err("unexpected protocol schema".into());
        }
        if self.actions == 0 || self.features != 24 {
            return Err("protocol requires 24 observable features and >=1 action".into());
        }
        if self.families.len() != 11 {
            return Err("protocol must register D01-D11".into());
        }
        for (index, family) in self.families.iter().enumerate() {
            let expected = format!("D{:02}", index + 1);
            if family != &expected {
                return Err(format!("family order mismatch: expected {expected}"));
            }
        }
        for required in ["train", "validation", "holdout"] {
            if !self.splits.contains_key(required) {
                return Err(format!("missing split {required}"));
            }
        }
        if self.model_seeds.len() != 5 {
            return Err("protocol requires five paired model seeds".into());
        }
        if self.exploration.epsilon <= 0.0 || self.exploration.epsilon >= 1.0 {
            return Err("epsilon must be in (0,1)".into());
        }
        let weight_sum: f64 = self.objective_weights.iter().sum();
        if (weight_sum - 1.0).abs() > 1e-9 {
            return Err("objective weights must sum to 1".into());
        }
        Ok(())
    }

    pub fn family_index(&self, family: &str) -> usize {
        self.families
            .iter()
            .position(|item| item == family)
            .expect("protocol family")
    }

    pub fn split(&self, name: &str) -> &SplitSpec {
        self.splits.get(name).expect("protocol split")
    }

    /// Environment seed for one trajectory. This seed fully determines the
    /// exogenous context stream and the feedback noise stream; the policy
    /// never influences it.
    pub fn trajectory_seed(&self, split: &str, family: usize, block: u64, index: u64) -> u64 {
        let spec = self.split(split);
        derive(
            spec.seed_salt,
            STREAM_ENV,
            (family as u64) << 40 | block << 20 | index,
        )
    }

    pub fn candidate(&self, id: &str) -> Option<&CandidateSpec> {
        self.candidates.iter().find(|c| c.id == id)
    }

    pub fn total_train_steps(&self) -> u64 {
        let spec = self.split("train");
        spec.trajectories_per_family * spec.steps_per_trajectory * self.families.len() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trajectory_seeds_are_balanced_and_distinct() {
        let protocol: Protocol = serde_json::from_str(include_str!(
            "../../../research/1.10-intelligence/protocol/protocol.json"
        ))
        .expect("protocol fixture");
        let mut seeds = std::collections::BTreeSet::new();
        for family in 0..11 {
            for block in 0..5 {
                for index in 0..10 {
                    seeds.insert(protocol.trajectory_seed("train", family, block, index));
                }
            }
        }
        assert_eq!(seeds.len(), 550);
        assert_eq!(protocol.total_train_steps(), 6_336_000);
    }
}
