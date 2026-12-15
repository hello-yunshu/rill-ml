//! Bounded short/long effective-observation memory by action and context.
//!
//! This module stores selected-feedback statistics only. It does not inspect
//! oracle outcomes, candidate IDs as hidden labels, seeds, phase, or future
//! events, and it never authorizes a probe or action. Action IDs are supplied
//! by the host solely as the caller-chosen bucket key.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cmp::Ordering;

use crate::tensor::sha256_hex;

/// Maximum number of action/context buckets retained in one memory instance.
///
/// 128 full-size action IDs and worst-case numeric fields remain below the
/// v8.3 64 KiB canonical-state target. This is independent of the Runtime's
/// separate risk/support maps.
pub const MAX_BUCKETS: usize = 128;
/// Maximum action ID size in bytes, matching the Runtime v1 identifier bound.
pub const MAX_ACTION_ID_BYTES: usize = 128;
/// Stable serialized memory state version.
pub const STATE_VERSION: u16 = 1;

/// Half-lives, prior strength, and capacity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryConfig {
    /// Short-scale half-life in event-time milliseconds.
    pub short_half_life_ms: u64,
    /// Long-scale half-life in event-time milliseconds.
    pub long_half_life_ms: u64,
    /// Prior strength `k` in `w = n_eff / (n_eff + k)`, finite and positive.
    pub prior_strength_k: f64,
    /// Hard bucket cap, in `1..=256`.
    pub max_buckets: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            short_half_life_ms: 1_600,
            long_half_life_ms: 16_000,
            prior_strength_k: 4.0,
            max_buckets: MAX_BUCKETS,
        }
    }
}

impl MemoryConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.short_half_life_ms == 0 || self.long_half_life_ms == 0 {
            return Err("memory half-lives must be greater than zero".into());
        }
        if !self.prior_strength_k.is_finite() || self.prior_strength_k <= 0.0 {
            return Err("memory prior_strength_k must be finite and positive".into());
        }
        if self.max_buckets == 0 || self.max_buckets > MAX_BUCKETS {
            return Err(format!("memory max_buckets must be in 1..={MAX_BUCKETS}"));
        }
        Ok(())
    }
}

/// Selects one of the two independent decay scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryScale {
    Short,
    Long,
}

/// Caller-supplied observation ordering and quality/sample weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryObservation {
    /// Observed scalar reward/residual. Must be finite.
    pub reward: f64,
    /// Event/result-visibility time, not a hidden execution timestamp.
    pub event_time_ms: u64,
    /// Decision epoch paired with `sequence`.
    pub epoch: u64,
    /// Decision sequence within `epoch`.
    pub sequence: u64,
    /// Real observation weight; zero is an exact no-op. Defaults to one in
    /// [`MultiScaleMemory::update`].
    pub weight: f64,
}

impl MemoryObservation {
    pub fn new(reward: f64, event_time_ms: u64, epoch: u64, sequence: u64) -> Self {
        Self {
            reward,
            event_time_ms,
            epoch,
            sequence,
            weight: 1.0,
        }
    }
}

/// Why an update was or was not committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryUpdateStatus {
    Applied,
    /// `weight == 0.0`; no mean, count, timestamp, order, or counter changed.
    ZeroWeight,
    /// `(epoch, sequence)` was equal to or older than the bucket high-water mark.
    StaleOrder,
}

/// Result of one observation attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryUpdateReport {
    pub status: MemoryUpdateStatus,
    pub accepted: bool,
    pub short_n_eff: f64,
    pub long_n_eff: f64,
    /// If insertion exceeded capacity, the deterministic evicted key.
    pub evicted: Option<MemoryKey>,
}

/// Action/context identity. Context is the host's pre-registered finite bucket
/// (normally the two-bit v4 context), not an evaluator/oracle label.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryKey {
    pub action_id: String,
    pub context: u8,
}

/// One decay scale's sufficient statistics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryScaleState {
    /// Effective count at `last_event_time_ms`.
    pub n_eff: f64,
    /// Weighted mean at `last_event_time_ms`.
    pub mean: f64,
}

/// Persisted bucket state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MemoryBucket {
    pub key: MemoryKey,
    /// Total accepted positive-weight observations, including samples whose
    /// event timestamp was older than the local event-time high-water mark.
    pub observations: u64,
    /// Maximum observed result-visibility timestamp.
    pub last_event_time_ms: u64,
    pub last_epoch: u64,
    pub last_sequence: u64,
    pub short: MemoryScaleState,
    pub long: MemoryScaleState,
}

/// Read-only fusion result for one scale at the requested event time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleEstimate {
    pub scale: MemoryScale,
    /// Decay factor from the last real observation to `at_ms`.
    pub rho: f64,
    /// `rho * n_eff` for an existing bucket; zero for an unknown bucket.
    pub n_eff: f64,
    /// `n_eff / (n_eff + k)`, or zero when the effective count is zero.
    pub weight: f64,
    /// Stored mean when `n_eff > 0`, otherwise `None`.
    pub local_mean: Option<f64>,
    /// `prior + weight * (mean - prior)`; exactly `prior` without support.
    pub value: f64,
}

/// Both independent scales and a hierarchical combined estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryPrediction {
    pub prior: f64,
    pub short: ScaleEstimate,
    pub long: ScaleEstimate,
    /// Long-scale prior-shrunk value, then short evidence with `w_short`.
    /// With no short support this equals `long.value`; with no long support
    /// and one short mean it reduces to the short prior-fusion formula.
    pub value: f64,
}

/// Canonical digest and resource estimate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryStateSummary {
    pub version: u16,
    pub buckets: usize,
    pub max_buckets: usize,
    pub updates: u64,
    pub evictions: u64,
    pub canonical_bytes: usize,
    pub approximate_memory_bytes: usize,
    pub state_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MultiScaleMemory {
    version: u16,
    config: MemoryConfig,
    /// Sorted by `(action_id, context)` for deterministic canonical JSON.
    buckets: Vec<MemoryBucket>,
    updates: u64,
    evictions: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MultiScaleMemoryState {
    version: u16,
    config: MemoryConfig,
    buckets: Vec<MemoryBucket>,
    updates: u64,
    evictions: u64,
}

impl MultiScaleMemory {
    pub fn new(config: MemoryConfig) -> Result<Self, String> {
        config.validate()?;
        let memory = Self {
            version: STATE_VERSION,
            config,
            buckets: Vec::new(),
            updates: 0,
            evictions: 0,
        };
        memory.validate()?;
        Ok(memory)
    }

    pub const fn config(&self) -> &MemoryConfig {
        &self.config
    }

    pub const fn updates(&self) -> u64 {
        self.updates
    }

    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    pub fn buckets(&self) -> &[MemoryBucket] {
        &self.buckets
    }

    pub fn get(&self, action_id: &str, context: u8) -> Option<&MemoryBucket> {
        self.buckets
            .iter()
            .find(|b| b.key.action_id == action_id && b.key.context == context)
    }

    /// Number of persisted `f64` values across both scales (four per bucket).
    pub fn state_f64_count(&self) -> usize {
        self.buckets.len() * 4
    }

    /// Validate configuration, capacity, keys, ordering high-water marks and
    /// all finite nonnegative sufficient statistics.
    pub fn validate(&self) -> Result<(), String> {
        self.config.validate()?;
        if self.version != STATE_VERSION {
            return Err(format!("unsupported memory state version {}", self.version));
        }
        if self.buckets.len() > self.config.max_buckets {
            return Err("memory bucket count exceeds configured capacity".into());
        }
        let mut previous: Option<(&str, u8)> = None;
        for bucket in &self.buckets {
            validate_action_id(&bucket.key.action_id)?;
            let identity = (bucket.key.action_id.as_str(), bucket.key.context);
            if let Some(old) = previous {
                match old.cmp(&identity) {
                    Ordering::Less => {}
                    Ordering::Equal => return Err("duplicate memory action/context bucket".into()),
                    Ordering::Greater => {
                        return Err("memory buckets are not canonically sorted".into());
                    }
                }
            }
            previous = Some(identity);
            if bucket.observations == 0 {
                return Err("memory bucket exists with zero observations".into());
            }
            for (name, state) in [("short", &bucket.short), ("long", &bucket.long)] {
                if !state.n_eff.is_finite() || state.n_eff < 0.0 {
                    return Err(format!(
                        "memory {name} n_eff must be finite and nonnegative"
                    ));
                }
                if state.n_eff > 0.0 && !state.mean.is_finite() {
                    return Err(format!("memory {name} mean must be finite when supported"));
                }
                if state.n_eff == 0.0 && state.mean != 0.0 {
                    return Err(format!("memory {name} unsupported mean must be zero"));
                }
            }
        }
        if self.updates == 0 && (!self.buckets.is_empty() || self.evictions != 0) {
            return Err("fresh memory has buckets or eviction counters".into());
        }
        Ok(())
    }

    /// Update with unit observation weight.
    pub fn update(
        &mut self,
        action_id: &str,
        context: u8,
        reward: f64,
        event_time_ms: u64,
        epoch: u64,
        sequence: u64,
    ) -> Result<MemoryUpdateReport, String> {
        self.observe(
            action_id,
            context,
            MemoryObservation {
                reward,
                event_time_ms,
                epoch,
                sequence,
                weight: 1.0,
            },
        )
    }

    /// Apply one selected observation. Both scales receive the same sample;
    /// only their decay factors differ.
    ///
    /// For elapsed `Δ = max(0, event_time - last_event_time)`, each scale uses
    /// `rho = 2^(-Δ/half_life)`, then with sample weight `q`:
    /// `n' = rho*n + q` and `m' = (rho*n*m + q*y)/n'`.
    ///
    /// A delayed event older than the local event-time high-water mark uses
    /// `Δ = 0`; it cannot move event time backwards. Decision ordering remains
    /// lexicographic `(epoch, sequence)`, and equal/replayed order is ignored.
    pub fn observe(
        &mut self,
        action_id: &str,
        context: u8,
        observation: MemoryObservation,
    ) -> Result<MemoryUpdateReport, String> {
        self.validate()?;
        validate_action_id(action_id)?;
        if !observation.reward.is_finite()
            || !observation.weight.is_finite()
            || observation.weight < 0.0
        {
            return Err("memory reward and nonnegative observation weight must be finite".into());
        }
        if observation.weight == 0.0 {
            let (short_n, long_n) = self.support_n(action_id, context);
            return Ok(MemoryUpdateReport {
                status: MemoryUpdateStatus::ZeroWeight,
                accepted: false,
                short_n_eff: short_n,
                long_n_eff: long_n,
                evicted: None,
            });
        }

        if let Some(old) = self.get(action_id, context) {
            if (observation.epoch, observation.sequence) <= (old.last_epoch, old.last_sequence) {
                return Ok(MemoryUpdateReport {
                    status: MemoryUpdateStatus::StaleOrder,
                    accepted: false,
                    short_n_eff: old.short.n_eff,
                    long_n_eff: old.long.n_eff,
                    evicted: None,
                });
            }
        }

        let old = self.get(action_id, context).cloned();
        let (observations, last_event, short, long) = match &old {
            Some(previous) => {
                let elapsed = observation
                    .event_time_ms
                    .saturating_sub(previous.last_event_time_ms);
                let short = advance_scale(
                    &previous.short,
                    observation.reward,
                    observation.weight,
                    decay(elapsed, self.config.short_half_life_ms),
                )?;
                let long = advance_scale(
                    &previous.long,
                    observation.reward,
                    observation.weight,
                    decay(elapsed, self.config.long_half_life_ms),
                )?;
                let observations = previous
                    .observations
                    .checked_add(1)
                    .ok_or_else(|| "memory observation counter overflow".to_owned())?;
                let last_event = previous.last_event_time_ms.max(observation.event_time_ms);
                (observations, last_event, short, long)
            }
            None => {
                let short = advance_scale(
                    &MemoryScaleState {
                        n_eff: 0.0,
                        mean: 0.0,
                    },
                    observation.reward,
                    observation.weight,
                    1.0,
                )?;
                let long = advance_scale(
                    &MemoryScaleState {
                        n_eff: 0.0,
                        mean: 0.0,
                    },
                    observation.reward,
                    observation.weight,
                    1.0,
                )?;
                (1, observation.event_time_ms, short, long)
            }
        };
        let next_updates = self
            .updates
            .checked_add(1)
            .ok_or_else(|| "memory update counter overflow".to_owned())?;

        let mut evicted = None;
        let mut next_evictions = self.evictions;
        let mut victim = None;
        if old.is_none() && self.buckets.len() == self.config.max_buckets {
            let index = self
                .buckets
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (
                        a.last_epoch,
                        a.last_sequence,
                        a.last_event_time_ms,
                        &a.key.action_id,
                        a.key.context,
                    )
                        .cmp(&(
                            b.last_epoch,
                            b.last_sequence,
                            b.last_event_time_ms,
                            &b.key.action_id,
                            b.key.context,
                        ))
                })
                .map(|(index, _)| index)
                .expect("full memory has a victim");
            victim = Some(index);
            evicted = Some(self.buckets[index].key.clone());
            next_evictions = self
                .evictions
                .checked_add(1)
                .ok_or_else(|| "memory eviction counter overflow".to_owned())?;
        }

        let bucket = MemoryBucket {
            key: MemoryKey {
                action_id: action_id.to_owned(),
                context,
            },
            observations,
            last_event_time_ms: last_event,
            last_epoch: observation.epoch,
            last_sequence: observation.sequence,
            short,
            long,
        };
        let mut next_buckets = self.buckets.clone();
        if let Some(victim) = victim {
            next_buckets.remove(victim);
        }
        if let Some(index) = next_buckets
            .iter()
            .position(|b| b.key.action_id == action_id && b.key.context == context)
        {
            next_buckets[index] = bucket;
        } else {
            next_buckets.push(bucket);
            next_buckets.sort_by(|a, b| a.key.cmp(&b.key));
        }
        let candidate = Self {
            version: self.version,
            config: self.config.clone(),
            buckets: next_buckets,
            updates: next_updates,
            evictions: next_evictions,
        };
        candidate.validate()?;
        let (short_n_eff, long_n_eff) = (short.n_eff, long.n_eff);
        *self = candidate;
        Ok(MemoryUpdateReport {
            status: MemoryUpdateStatus::Applied,
            accepted: true,
            short_n_eff,
            long_n_eff,
            evicted,
        })
    }

    /// Fuse one scale with a fixed prior at `at_ms`. Unknown buckets return the
    /// unchanged prior with zero support. This method is read-only.
    pub fn blend_scale(
        &self,
        action_id: &str,
        context: u8,
        scale: MemoryScale,
        prior: f64,
        at_ms: u64,
    ) -> Result<ScaleEstimate, String> {
        if !prior.is_finite() {
            return Err("memory prior must be finite".into());
        }
        validate_action_id(action_id)?;
        if let Some(bucket) = self.get(action_id, context) {
            if at_ms < bucket.last_event_time_ms {
                return Err(
                    "memory query time precedes the bucket event-time high-water mark".into(),
                );
            }
            let half_life = match scale {
                MemoryScale::Short => self.config.short_half_life_ms,
                MemoryScale::Long => self.config.long_half_life_ms,
            };
            let rho = decay(at_ms - bucket.last_event_time_ms, half_life);
            let state = match scale {
                MemoryScale::Short => &bucket.short,
                MemoryScale::Long => &bucket.long,
            };
            let n_eff = rho * state.n_eff;
            if !n_eff.is_finite() {
                return Err("decayed memory effective count is non-finite".into());
            }
            let weight = prior_weight(n_eff, self.config.prior_strength_k)?;
            let local_mean = if n_eff > 0.0 { Some(state.mean) } else { None };
            let value = match local_mean {
                Some(mean) => prior + weight * (mean - prior),
                None => prior,
            };
            if !value.is_finite() {
                return Err("memory fused value is non-finite".into());
            }
            Ok(ScaleEstimate {
                scale,
                rho,
                n_eff,
                weight,
                local_mean,
                value,
            })
        } else {
            Ok(ScaleEstimate {
                scale,
                rho: 1.0,
                n_eff: 0.0,
                weight: 0.0,
                local_mean: None,
                value: prior,
            })
        }
    }

    /// Compute both scales and the hierarchical combined estimate.
    pub fn predict(
        &self,
        action_id: &str,
        context: u8,
        prior: f64,
        at_ms: u64,
    ) -> Result<MemoryPrediction, String> {
        let short = self.blend_scale(action_id, context, MemoryScale::Short, prior, at_ms)?;
        let long = self.blend_scale(action_id, context, MemoryScale::Long, prior, at_ms)?;
        let value = match short.local_mean {
            Some(mean) => long.value + short.weight * (mean - long.value),
            None => long.value,
        };
        if !value.is_finite() {
            return Err("combined memory value is non-finite".into());
        }
        Ok(MemoryPrediction {
            prior,
            short,
            long,
            value,
        })
    }

    /// Convenience wrapper for [`Self::predict`]'s combined value.
    pub fn fused_mean(
        &self,
        action_id: &str,
        context: u8,
        prior: f64,
        at_ms: u64,
    ) -> Result<f64, String> {
        Ok(self.predict(action_id, context, prior, at_ms)?.value)
    }

    /// Canonical compact JSON with recursively sorted object keys and buckets
    /// in `(actionId, context)` order.
    pub fn canonical_json(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let value = serde_json::to_value(self).map_err(|e| format!("memory JSON: {e}"))?;
        let value = sort_json(value);
        serde_json::to_vec(&value).map_err(|e| format!("memory canonical JSON: {e}"))
    }

    pub fn canonical_json_string(&self) -> Result<String, String> {
        String::from_utf8(self.canonical_json()?).map_err(|e| format!("memory UTF-8: {e}"))
    }

    pub fn canonical_sha256(&self) -> Result<String, String> {
        Ok(sha256_hex(&self.canonical_json()?))
    }

    pub fn summary(&self) -> Result<MemoryStateSummary, String> {
        let bytes = self.canonical_json()?;
        Ok(MemoryStateSummary {
            version: self.version,
            buckets: self.buckets.len(),
            max_buckets: self.config.max_buckets,
            updates: self.updates,
            evictions: self.evictions,
            canonical_bytes: bytes.len(),
            approximate_memory_bytes: self.approximate_memory_bytes(),
            state_sha256: sha256_hex(&bytes),
        })
    }

    /// Approximate live heap footprint: vector slots and action-ID bytes.
    /// BTree/allocator overhead outside this representation is excluded; use
    /// canonical bytes for the persisted JSON budget.
    pub fn approximate_memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.buckets.capacity() * std::mem::size_of::<MemoryBucket>()
            + self
                .buckets
                .iter()
                .map(|b| b.key.action_id.capacity())
                .sum::<usize>()
    }

    fn support_n(&self, action_id: &str, context: u8) -> (f64, f64) {
        self.get(action_id, context)
            .map_or((0.0, 0.0), |b| (b.short.n_eff, b.long.n_eff))
    }
}

impl Default for MultiScaleMemory {
    fn default() -> Self {
        Self::new(MemoryConfig::default()).expect("default memory config is valid")
    }
}

impl<'de> Deserialize<'de> for MultiScaleMemory {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let state = MultiScaleMemoryState::deserialize(deserializer)?;
        let mut memory = Self {
            version: state.version,
            config: state.config,
            buckets: state.buckets,
            updates: state.updates,
            evictions: state.evictions,
        };
        memory.buckets.sort_by(|a, b| a.key.cmp(&b.key));
        memory.validate().map_err(serde::de::Error::custom)?;
        Ok(memory)
    }
}

fn validate_action_id(action_id: &str) -> Result<(), String> {
    if action_id.is_empty() || action_id.len() > MAX_ACTION_ID_BYTES {
        return Err("memory action ID must contain 1..=128 UTF-8 bytes".into());
    }
    Ok(())
}

fn decay(elapsed_ms: u64, half_life_ms: u64) -> f64 {
    if elapsed_ms == 0 {
        return 1.0;
    }
    let exponent = -(elapsed_ms as f64 / half_life_ms as f64) * std::f64::consts::LN_2;
    exponent.exp()
}

fn prior_weight(n_eff: f64, k: f64) -> Result<f64, String> {
    if n_eff == 0.0 {
        return Ok(0.0);
    }
    let denominator = n_eff + k;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err("memory prior-weight denominator is invalid".into());
    }
    let weight = n_eff / denominator;
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err("memory prior weight is outside [0,1]".into());
    }
    Ok(weight)
}

fn advance_scale(
    previous: &MemoryScaleState,
    reward: f64,
    observation_weight: f64,
    rho: f64,
) -> Result<MemoryScaleState, String> {
    debug_assert!(rho >= 0.0 && rho <= 1.0);
    let decayed_n = rho * previous.n_eff;
    let numerator = decayed_n * previous.mean + observation_weight * reward;
    let n_eff = decayed_n + observation_weight;
    if !decayed_n.is_finite() || !numerator.is_finite() || !n_eff.is_finite() || n_eff <= 0.0 {
        return Err("non-finite or empty memory scale update".into());
    }
    let mean = numerator / n_eff;
    if !mean.is_finite() {
        return Err("non-finite memory mean update".into());
    }
    Ok(MemoryScaleState { n_eff, mean })
}

fn sort_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (key, value) in entries {
                sorted.insert(key, sort_json(value));
            }
            Value::Object(sorted)
        }
        Value::Array(values) => Value::Array(values.into_iter().map(sort_json).collect()),
        scalar => scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> MemoryConfig {
        MemoryConfig {
            short_half_life_ms: 1_000,
            long_half_life_ms: 2_000,
            prior_strength_k: 1.0,
            max_buckets: 8,
        }
    }

    fn update(memory: &mut MultiScaleMemory, action: &str, reward: f64, time: u64, seq: u64) {
        memory.update(action, 1, reward, time, 1, seq).unwrap();
    }

    #[test]
    fn first_observation_initializes_both_scales_and_order() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        let report = memory.update("a", 1, 2.5, 100, 7, 9).unwrap();
        assert_eq!(report.status, MemoryUpdateStatus::Applied);
        assert!(report.accepted);
        let bucket = memory.get("a", 1).unwrap();
        assert_eq!(bucket.observations, 1);
        assert_eq!(bucket.last_epoch, 7);
        assert_eq!(bucket.last_sequence, 9);
        assert_eq!(bucket.last_event_time_ms, 100);
        assert_eq!(
            bucket.short,
            MemoryScaleState {
                n_eff: 1.0,
                mean: 2.5
            }
        );
        assert_eq!(
            bucket.long,
            MemoryScaleState {
                n_eff: 1.0,
                mean: 2.5
            }
        );
    }

    #[test]
    fn recurrence_matches_rho_n_and_weighted_mean() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "a", 2.0, 0, 1);
        update(&mut memory, "a", 4.0, 1_000, 2);
        let b = memory.get("a", 1).unwrap();
        let expected_n = 0.5 * 1.0 + 1.0;
        let expected_mean = (0.5 * 1.0 * 2.0 + 4.0) / expected_n;
        assert!((b.short.n_eff - expected_n).abs() < 1e-12);
        assert!((b.short.mean - expected_mean).abs() < 1e-12);
        let long_rho = 2.0_f64.powf(-0.5);
        let long_n = long_rho + 1.0;
        assert!((b.long.n_eff - long_n).abs() < 1e-12);
        assert!((b.long.mean - ((long_rho * 2.0 + 4.0) / long_n)).abs() < 1e-12);
        assert_eq!(b.observations, 2);
    }

    #[test]
    fn explicit_quality_weight_zero_is_exact_noop() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "a", 2.0, 0, 1);
        let before = memory.canonical_sha256().unwrap();
        let report = memory
            .observe(
                "a",
                1,
                MemoryObservation {
                    reward: 99.0,
                    event_time_ms: 10_000,
                    epoch: 1,
                    sequence: 2,
                    weight: 0.0,
                },
            )
            .unwrap();
        assert_eq!(report.status, MemoryUpdateStatus::ZeroWeight);
        assert!(!report.accepted);
        assert_eq!(memory.canonical_sha256().unwrap(), before);
        assert_eq!(memory.updates(), 1);
    }

    #[test]
    fn stale_equal_and_cross_epoch_order_are_handled() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        memory.update("a", 0, 1.0, 10, 2, 5).unwrap();
        let before = memory.canonical_sha256().unwrap();
        for seq in [5, 4] {
            let report = memory.update("a", 0, 8.0, 20, 2, seq).unwrap();
            assert_eq!(report.status, MemoryUpdateStatus::StaleOrder);
            assert!(!report.accepted);
            assert_eq!(memory.canonical_sha256().unwrap(), before);
        }
        let report = memory.update("a", 0, 3.0, 20, 3, 0).unwrap();
        assert!(report.accepted);
        let b = memory.get("a", 0).unwrap();
        assert_eq!((b.last_epoch, b.last_sequence), (3, 0));
    }

    #[test]
    fn late_event_cannot_move_event_time_backwards() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        memory.update("a", 0, 2.0, 1_000, 1, 1).unwrap();
        memory.update("a", 0, 4.0, 500, 1, 2).unwrap();
        let b = memory.get("a", 0).unwrap();
        assert_eq!(b.last_event_time_ms, 1_000);
        assert_eq!(b.observations, 2);
        assert_eq!(b.short.n_eff, 2.0); // Δ=0 for the delayed event.
    }

    #[test]
    fn prior_fusion_uses_effective_count_and_read_only_decay() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "a", 4.0, 0, 1);
        let before = memory.clone();
        let estimate = memory
            .blend_scale("a", 1, MemoryScale::Short, 0.0, 0)
            .unwrap();
        assert_eq!(estimate.n_eff, 1.0);
        assert_eq!(estimate.weight, 0.5);
        assert_eq!(estimate.value, 2.0);

        let decayed = memory
            .blend_scale("a", 1, MemoryScale::Short, 0.0, 1_000)
            .unwrap();
        assert!((decayed.rho - 0.5).abs() < 1e-12);
        assert!((decayed.n_eff - 0.5).abs() < 1e-12);
        assert!((decayed.weight - 1.0 / 3.0).abs() < 1e-12);
        assert!((decayed.value - 4.0 / 3.0).abs() < 1e-12);
        assert_eq!(memory, before);

        let unknown = memory
            .blend_scale("missing", 1, MemoryScale::Short, 7.0, 0)
            .unwrap();
        assert_eq!(unknown.value, 7.0);
        assert_eq!(unknown.weight, 0.0);
        assert_eq!(unknown.local_mean, None);
    }

    #[test]
    fn hierarchical_prediction_combines_long_and_short_without_prior_override() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "a", 4.0, 0, 1);
        let p = memory.predict("a", 1, 0.0, 0).unwrap();
        assert_eq!(p.long.value, 2.0);
        assert_eq!(p.short.value, 2.0);
        // long.value=2, w_short=.5, raw short mean=4 => 3.
        assert_eq!(p.value, 3.0);
        assert_eq!(memory.fused_mean("a", 1, 0.0, 0).unwrap(), 3.0);
    }

    #[test]
    fn action_and_context_buckets_are_independent() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        memory.update("a", 0, 1.0, 0, 1, 1).unwrap();
        memory.update("a", 1, 2.0, 0, 1, 1).unwrap();
        memory.update("b", 0, 3.0, 0, 1, 1).unwrap();
        assert_eq!(memory.len(), 3);
        assert_eq!(memory.get("a", 0).unwrap().short.mean, 1.0);
        assert_eq!(memory.get("a", 1).unwrap().short.mean, 2.0);
        assert_eq!(memory.get("b", 0).unwrap().short.mean, 3.0);
        assert!(memory.get("c", 0).is_none());
    }

    #[test]
    fn capacity_evicts_oldest_order_and_never_exceeds_limit() {
        let mut cfg = config();
        cfg.max_buckets = 2;
        let mut memory = MultiScaleMemory::new(cfg).unwrap();
        update(&mut memory, "a", 1.0, 0, 1);
        update(&mut memory, "b", 2.0, 0, 2);
        let report = memory.update("c", 1, 3.0, 0, 1, 3).unwrap();
        assert_eq!(
            report.evicted,
            Some(MemoryKey {
                action_id: "a".into(),
                context: 1
            })
        );
        assert_eq!(memory.len(), 2);
        assert!(memory.get("a", 1).is_none());
        assert!(memory.get("b", 1).is_some());
        assert!(memory.get("c", 1).is_some());
        assert_eq!(memory.evictions(), 1);
        assert!(memory.canonical_json().unwrap().len() < 64 * 1024);
    }

    #[test]
    fn invalid_input_and_overflow_leave_state_unchanged() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        assert!(memory.update("", 0, 1.0, 0, 1, 1).is_err());
        assert!(memory.update(&"x".repeat(129), 0, 1.0, 0, 1, 1).is_err());
        assert!(memory.update("a", 0, f64::NAN, 0, 1, 1).is_err());
        assert!(
            memory
                .observe(
                    "a",
                    0,
                    MemoryObservation {
                        reward: 1.0,
                        event_time_ms: 0,
                        epoch: 1,
                        sequence: 1,
                        weight: -1.0
                    }
                )
                .is_err()
        );

        update(&mut memory, "a", 1.0, 0, 1);
        let before = memory.canonical_sha256().unwrap();
        let result = memory.update("a", 0, f64::MAX, 1, 1, 2);
        // A single MAX is representable; force a non-finite weighted sum on
        // the following update only if the implementation cannot commit safely.
        if result.is_err() {
            assert_eq!(memory.canonical_sha256().unwrap(), before);
        }
        let before = memory.canonical_sha256().unwrap();
        assert!(memory.update("a", 0, f64::MAX, 2, 1, 3).is_err());
        assert_eq!(memory.canonical_sha256().unwrap(), before);
    }

    #[test]
    fn serde_roundtrip_canonical_digest_and_tamper_validation() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "b", 2.0, 0, 1);
        update(&mut memory, "a", 4.0, 100, 2);
        let value = serde_json::to_value(&memory).unwrap();
        let restored: MultiScaleMemory = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(restored, memory);
        let digest = memory.canonical_sha256().unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(restored.canonical_sha256().unwrap(), digest);

        let mut unsorted = value.clone();
        unsorted["buckets"].as_array_mut().unwrap().reverse();
        let restored: MultiScaleMemory = serde_json::from_value(unsorted).unwrap();
        assert_eq!(restored.canonical_sha256().unwrap(), digest);

        let mut bad = value;
        bad["buckets"][0]["short"]["nEff"] = serde_json::json!(-1.0);
        assert!(serde_json::from_value::<MultiScaleMemory>(bad).is_err());
    }

    #[test]
    fn full_capacity_with_maximum_ids_fits_64_kib_canonical_state() {
        let mut cfg = config();
        cfg.max_buckets = MAX_BUCKETS;
        let mut memory = MultiScaleMemory::new(cfg).unwrap();
        let suffix = "x".repeat(MAX_ACTION_ID_BYTES - 3);
        for i in 0..MAX_BUCKETS {
            let action = format!("{i:03}{suffix}");
            memory
                .update(&action, (i % 4) as u8, -2.0, u64::MAX, 1, i as u64 + 1)
                .unwrap();
        }
        for bucket in &mut memory.buckets {
            bucket.observations = u64::MAX;
            bucket.last_event_time_ms = u64::MAX;
            bucket.last_epoch = u64::MAX;
            bucket.last_sequence = u64::MAX;
            bucket.short.n_eff = 1.2345678901234567e20;
            bucket.short.mean = -1.2345678901234567e-100;
            bucket.long = bucket.short;
        }
        memory.updates = u64::MAX;
        memory.evictions = u64::MAX;
        let summary = memory.summary().unwrap();
        assert_eq!(summary.buckets, MAX_BUCKETS);
        assert!(
            summary.canonical_bytes <= 65_536,
            "canonical bytes {} exceed 64KiB",
            summary.canonical_bytes
        );
    }

    #[test]
    fn summary_has_bounded_size_and_counts() {
        let mut memory = MultiScaleMemory::new(config()).unwrap();
        update(&mut memory, "a", 1.0, 0, 1);
        let summary = memory.summary().unwrap();
        assert_eq!(summary.buckets, 1);
        assert_eq!(summary.updates, 1);
        assert_eq!(summary.version, STATE_VERSION);
        assert!(summary.canonical_bytes > 100);
        assert!(summary.approximate_memory_bytes > 0);
        assert_eq!(memory.state_f64_count(), 4);
    }
}
