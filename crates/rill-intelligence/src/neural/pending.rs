use serde::{Deserialize, Serialize};

use super::common::UpdateOutcome;
use super::temporal::{DecisionLatent, OnlineHead};

pub const DEFAULT_MAX_PENDING: usize = 32;
const MAX_RECEIPT_BYTES: usize = 160;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingDecision {
    pub receipt_id: String,
    pub latent: DecisionLatent,
    /// Encoder parameter digest at decision time, supplied by the owner.
    pub encoder_digest: String,
}

/// Bounded, insertion-ordered pending T2 decisions.
///
/// There is deliberately no implicit eviction: a full cache rejects admission
/// so the transaction layer can choose no-neural-update while still recording
/// the feedback through its separate receipt path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingLatentCache {
    capacity: usize,
    entries: Vec<PendingDecision>,
}

impl Default for PendingLatentCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_PENDING).expect("valid default pending capacity")
    }
}

impl PendingLatentCache {
    pub fn new(capacity: usize) -> Result<Self, String> {
        if capacity == 0 || capacity > 4096 {
            return Err("pending capacity must be in 1..=4096".into());
        }
        Ok(Self {
            capacity,
            entries: Vec::with_capacity(capacity.min(64)),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, receipt_id: &str) -> bool {
        self.entries.iter().any(|e| e.receipt_id == receipt_id)
    }

    pub fn get(&self, receipt_id: &str) -> Option<&PendingDecision> {
        self.entries.iter().find(|e| e.receipt_id == receipt_id)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.capacity == 0 || self.capacity > 4096 || self.entries.len() > self.capacity {
            return Err("invalid pending capacity or length".into());
        }
        for (i, entry) in self.entries.iter().enumerate() {
            validate_receipt(&entry.receipt_id)?;
            entry.latent.validate()?;
            if entry.encoder_digest.len() != 64
                || !entry.encoder_digest.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err("pending encoder_digest must be 64 hex characters".into());
            }
            if self.entries[..i]
                .iter()
                .any(|other| other.receipt_id == entry.receipt_id)
            {
                return Err("duplicate pending receipt".into());
            }
        }
        Ok(())
    }

    pub fn insert(
        &mut self,
        receipt_id: &str,
        latent: DecisionLatent,
        encoder_digest: impl Into<String>,
    ) -> Result<(), String> {
        self.validate()?;
        validate_receipt(receipt_id)?;
        latent.validate()?;
        let encoder_digest = encoder_digest.into();
        if encoder_digest.len() != 64 || !encoder_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("encoder_digest must be 64 hex characters".into());
        }
        if self.contains(receipt_id) {
            return Err("duplicate pending receipt".into());
        }
        if self.entries.len() >= self.capacity {
            return Err("pending latent capacity exhausted; refusing eviction".into());
        }
        self.entries.push(PendingDecision {
            receipt_id: receipt_id.to_owned(),
            latent,
            encoder_digest,
        });
        self.validate()
    }

    /// Consume a receipt without a neural update (zero weight, explicit reject,
    /// or a host decision to skip neural learning).
    pub fn remove(&mut self, receipt_id: &str) -> Result<PendingDecision, String> {
        let index = self
            .entries
            .iter()
            .position(|e| e.receipt_id == receipt_id)
            .ok_or("unknown pending receipt")?;
        Ok(self.entries.remove(index))
    }

    /// Train T2 exactly once for a known receipt. On numerical failure the
    /// entry and head remain unchanged. Zero-weight feedback consumes the
    /// receipt without advancing the optimizer or its accepted-step counter.
    pub fn complete_reward(
        &mut self,
        receipt_id: &str,
        reward: f64,
        weight: f64,
        expected_encoder_digest: &str,
        head: &mut OnlineHead,
    ) -> Result<UpdateOutcome, String> {
        let index = self
            .entries
            .iter()
            .position(|e| e.receipt_id == receipt_id)
            .ok_or("unknown pending receipt")?;
        if self.entries[index].encoder_digest != expected_encoder_digest {
            return Err("pending latent belongs to a different encoder digest".into());
        }
        let latent = self.entries[index].latent;
        let outcome = head.train_reward_one(&latent, reward, weight)?;
        if matches!(
            outcome,
            UpdateOutcome::Accepted { .. } | UpdateOutcome::ZeroWeight
        ) {
            self.entries.remove(index);
        }
        Ok(outcome)
    }

    pub fn digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(self)?,
        ))
    }
}

fn validate_receipt(receipt_id: &str) -> Result<(), String> {
    if receipt_id.is_empty() || receipt_id.len() > MAX_RECEIPT_BYTES {
        Err("receipt_id must contain 1..=160 bytes".into())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::common::OptimizerConfig;
    use crate::neural::temporal::TemporalTinyTransformer;

    fn latent(model: &TemporalTinyTransformer) -> DecisionLatent {
        model.decision_latent(&[vec![0.0; 36]], 0.4).unwrap()
    }

    #[test]
    fn unknown_receipt_and_capacity_fail_closed() {
        let model = TemporalTinyTransformer::new(1).unwrap();
        let mut pending = PendingLatentCache::new(1).unwrap();
        let mut head = model.online_head().unwrap();
        assert!(
            pending
                .complete_reward("missing", 0.6, 1.0, "x", &mut head)
                .is_err()
        );
        let digest = model.encoder_digest().unwrap();
        pending
            .insert("r1", latent(&model), digest.clone())
            .unwrap();
        assert!(
            pending
                .insert("r2", latent(&model), digest.clone())
                .is_err()
        );
        assert_eq!(pending.len(), 1);
        assert!(
            pending
                .complete_reward("r1", f64::NAN, 1.0, &digest, &mut head)
                .is_err()
        );
        assert!(
            pending
                .complete_reward("r1", 0.6, 1.0, "wrong", &mut head)
                .is_err()
        );
        assert_eq!(pending.len(), 1);
        assert_eq!(head.accepted_steps(), 0);
        assert_eq!(
            pending
                .complete_reward("r1", 0.6, 0.0, &digest, &mut head)
                .unwrap(),
            UpdateOutcome::ZeroWeight
        );
        assert!(pending.is_empty());
        assert_eq!(head.accepted_steps(), 0);
    }

    #[test]
    fn successful_update_consumes_once_and_preserves_encoder() {
        let model = TemporalTinyTransformer::new(2).unwrap();
        let encoder_before = model.parameters()[..2816].to_vec();
        let mut head = model.online_head().unwrap();
        let mut pending = PendingLatentCache::default();
        let digest = model.encoder_digest().unwrap();
        pending
            .insert("r1", latent(&model), digest.clone())
            .unwrap();
        assert!(
            pending
                .complete_reward("r1", 0.6, 1.0, &digest, &mut head)
                .is_ok()
        );
        assert!(
            pending
                .complete_reward("r1", 0.6, 1.0, &digest, &mut head)
                .is_err()
        );
        assert_eq!(head.accepted_steps(), 1);
        assert_eq!(model.parameters()[..2816], encoder_before);
        let _ = OptimizerConfig::default();
    }
}
