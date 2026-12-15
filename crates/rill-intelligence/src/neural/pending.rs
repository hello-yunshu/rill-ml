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
            entry.latent.validate_bound()?;
            if entry.latent.receipt_id.as_deref() != Some(entry.receipt_id.as_str()) {
                return Err("pending receipt does not match latent binding".into());
            }
            if entry.latent.encoder_digest.as_deref() != Some(entry.encoder_digest.as_str()) {
                return Err("pending encoder digest does not match latent binding".into());
            }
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
        latent.validate_bound()?;
        let encoder_digest = encoder_digest.into();
        if latent.receipt_id.as_deref() != Some(receipt_id)
            || latent.encoder_digest.as_deref() != Some(encoder_digest.as_str())
        {
            return Err("latent decision/encoder binding does not match pending insert".into());
        }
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
        let latent = self.entries[index].latent.clone();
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
    use crate::neural::temporal::{DecisionBinding, PoolMode, TemporalTinyTransformer};

    fn latent(model: &TemporalTinyTransformer) -> DecisionLatent {
        let mut latent = model.decision_latent(&[vec![0.0; 36]], 0.0).unwrap();
        latent.output_mode = Some("direct".into());
        latent.prior = 0.0;
        latent
            .bind_decision(DecisionBinding {
                decision_id: "r1".into(),
                receipt_id: "r1".into(),
                scope_key: "scope".into(),
                epoch: 1,
                sequence: 1,
                created_at_ms: 0,
                encoder_digest: model.encoder_digest().unwrap(),
                model_version: "test".into(),
            })
            .unwrap();
        latent
    }

    fn insert(
        pending: &mut PendingLatentCache,
        receipt: &str,
        mut latent: DecisionLatent,
        digest: &str,
    ) -> Result<(), String> {
        latent.decision_id = Some(receipt.into());
        latent.receipt_id = Some(receipt.into());
        latent.encoder_digest = Some(digest.into());
        latent.validate_bound()?;
        pending.insert(receipt, latent, digest)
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
        insert(&mut pending, "r1", latent(&model), &digest).unwrap();
        assert!(insert(&mut pending, "r2", latent(&model), &digest).is_err());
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
    fn serialized_latent_is_exact_and_feedback_uses_it_after_history_changes() {
        let model = TemporalTinyTransformer::new(31).unwrap();
        let semantics =
            crate::neural::ResearchSemantics::temporal(crate::neural::OutputMode::Residual, "mean")
                .unwrap();
        let tokens = [vec![0.2; 36], vec![-0.1; 36]];
        let mut latent = DecisionLatent::canonical(
            model.pooled_latent(&tokens, PoolMode::Mean).unwrap(),
            0.4,
            &semantics,
        )
        .unwrap();
        let digest = model.encoder_digest().unwrap();
        latent
            .bind_decision(DecisionBinding {
                decision_id: "d-1-1-scope".into(),
                receipt_id: "d-1-1-scope".into(),
                scope_key: "scope".into(),
                epoch: 1,
                sequence: 1,
                created_at_ms: 100,
                encoder_digest: digest.clone(),
                model_version: "model".into(),
            })
            .unwrap();
        let mut pending = PendingLatentCache::default();
        pending
            .insert("d-1-1-scope", latent.clone(), digest.clone())
            .unwrap();
        let before_json = serde_json::to_string(&pending).unwrap();
        let restored: PendingLatentCache = serde_json::from_str(&before_json).unwrap();
        assert_eq!(restored, pending);
        let saved = restored.get("d-1-1-scope").unwrap().latent.clone();
        assert_eq!(saved.values, latent.values);
        assert_eq!(saved.prior, 0.4);
        assert_eq!(saved.representation, "mean");

        // New history/encoder state cannot affect the saved values.
        let mut changed = model.clone();
        let _ = changed.train_one(&[vec![0.9; 36], vec![0.3; 36]], 0.7, 1.0);
        let new_history = [vec![0.7; 36], vec![0.1; 36], vec![-0.4; 36]];
        assert_ne!(
            changed.pooled_latent(&new_history, PoolMode::Mean).unwrap(),
            saved.values
        );
        let mut head = model.online_head().unwrap();
        let outcome = restored
            .clone()
            .complete_reward("d-1-1-scope", 0.6, 1.0, &digest, &mut head)
            .unwrap();
        assert!(matches!(outcome, UpdateOutcome::Accepted { step: 1, .. }));
        assert_eq!(head.accepted_steps(), 1);
    }

    #[test]
    fn successful_update_consumes_once_and_preserves_encoder() {
        let model = TemporalTinyTransformer::new(2).unwrap();
        let encoder_before = model.parameters()[..2816].to_vec();
        let mut head = model.online_head().unwrap();
        let mut pending = PendingLatentCache::default();
        let digest = model.encoder_digest().unwrap();
        insert(&mut pending, "r1", latent(&model), &digest).unwrap();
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
