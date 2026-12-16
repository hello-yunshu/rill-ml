use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::common::{INPUT_DIM, require_finite_slice};

pub const TOKEN_DIM: usize = 36;
pub const RECENT_LIMIT: usize = 8;
pub const OBSERVED_LIMIT: usize = 32;
pub const EXTRA_OBSERVATION_LIMIT: usize = 7;
pub const MAX_HISTORY_TOKENS: usize = 15;
pub const MAX_TOKENS_WITH_QUERY: usize = 16;
const MAX_ID_LEN: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HistoryOutcome {
    pub quality: f64,
    pub cost: f64,
    pub latency: f64,
    pub sla_timeout: bool,
    pub utility: f64,
}

impl HistoryOutcome {
    pub fn validate(&self) -> Result<(), String> {
        for (value, name) in [
            (self.quality, "quality"),
            (self.cost, "cost"),
            (self.latency, "latency"),
            (self.utility, "utility"),
        ] {
            if !value.is_finite() {
                return Err(format!("{name} must be finite"));
            }
        }
        if !(0.0..=1.0).contains(&self.quality) || !(0.0..=1.0).contains(&self.cost) {
            return Err("quality and cost must be in [0,1]".into());
        }
        if !(0.0..=1.5).contains(&self.latency) {
            return Err("latency must be in [0,1.5]".into());
        }
        if !(-2.0..=2.0).contains(&self.utility) {
            return Err("utility must be in [-2,2]".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEvent {
    /// Visible-event order, never a model feature.
    pub serial: u64,
    /// Arrival time for feedback, decision time for a decision.
    pub time_ms: u64,
    /// Feedback arrival lag; zero for decisions.
    pub arrival_lag_ms: u64,
    /// Raw candidate identity is used only for same-candidate matching.
    pub candidate_id: Option<String>,
    pub features: [f64; INPUT_DIM],
    pub probe: bool,
    pub outcome: Option<HistoryOutcome>,
}

impl HistoryEvent {
    pub fn is_feedback(&self) -> bool {
        self.outcome.is_some()
    }

    fn validate(&self) -> Result<(), String> {
        if let Some(id) = &self.candidate_id {
            if id.is_empty() || id.len() > MAX_ID_LEN {
                return Err("candidate id must contain 1..=80 bytes".into());
            }
        }
        require_finite_slice(&self.features, "history features")?;
        if let Some(outcome) = &self.outcome {
            outcome.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeEncoding {
    Linear,
    /// log1p(age / ttl) / log(65), as in dualLog16.
    Log65,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistorySelection {
    recent: VecDeque<HistoryEvent>,
    observed: VecDeque<HistoryEvent>,
    next_serial: u64,
    revision: u64,
    time_encoding: TimeEncoding,
}

impl Default for HistorySelection {
    fn default() -> Self {
        Self::new()
    }
}

impl HistorySelection {
    pub fn new() -> Self {
        Self {
            recent: VecDeque::with_capacity(RECENT_LIMIT),
            observed: VecDeque::with_capacity(OBSERVED_LIMIT),
            next_serial: 0,
            revision: 0,
            time_encoding: TimeEncoding::Linear,
        }
    }

    pub fn with_time_encoding(mut self, encoding: TimeEncoding) -> Self {
        self.time_encoding = encoding;
        self
    }

    pub fn history_revision(&self) -> u64 {
        self.revision
    }

    pub fn recent_len(&self) -> usize {
        self.recent.len()
    }

    pub fn observed_len(&self) -> usize {
        self.observed.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.recent.len() > RECENT_LIMIT || self.observed.len() > OBSERVED_LIMIT {
            return Err("history capacity exceeded".into());
        }
        for event in self.recent.iter().chain(&self.observed) {
            event.validate()?;
        }
        // A feedback event intentionally appears in both deques. Reject
        // duplicate serials only within each deque; selection de-duplicates
        // across them.
        for (events, name) in [(&self.recent, "recent"), (&self.observed, "observed")] {
            let mut serials: Vec<u64> = events.iter().map(|e| e.serial).collect();
            serials.sort_unstable();
            if serials.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("duplicate serial in {name} history"));
            }
        }
        Ok(())
    }

    pub fn record_decision(
        &mut self,
        time_ms: u64,
        candidate_id: Option<&str>,
        features: &[f64],
        probe: bool,
    ) -> Result<u64, String> {
        self.validate()?;
        let features = copy_features(features)?;
        let candidate_id = normalize_id(candidate_id)?;
        let serial = self.allocate_serial()?;
        let event = HistoryEvent {
            serial,
            time_ms,
            arrival_lag_ms: 0,
            candidate_id,
            features,
            probe,
            outcome: None,
        };
        event.validate()?;
        if self.recent.len() == RECENT_LIMIT {
            self.recent.pop_front();
        }
        self.recent.push_back(event);
        self.finish_revision()?;
        Ok(serial)
    }

    /// Record an already arrived, valid feedback observation. The caller must
    /// provide the immutable decision-time features; do not reconstruct them
    /// from a newer candidate catalog. Exactly-once receipt associations are
    /// the transaction layer's responsibility.
    pub fn record_feedback(
        &mut self,
        decision_time_ms: u64,
        arrival_ms: u64,
        candidate_id: Option<&str>,
        features: &[f64],
        probe: bool,
        outcome: HistoryOutcome,
    ) -> Result<u64, String> {
        self.validate()?;
        if arrival_ms < decision_time_ms {
            return Err("feedback arrival precedes its decision".into());
        }
        outcome.validate()?;
        let features = copy_features(features)?;
        let candidate_id = normalize_id(candidate_id)?;
        let serial = self.allocate_serial()?;
        let event = HistoryEvent {
            serial,
            time_ms: arrival_ms,
            arrival_lag_ms: arrival_ms - decision_time_ms,
            candidate_id,
            features,
            probe,
            outcome: Some(outcome),
        };
        if self.recent.len() == RECENT_LIMIT {
            self.recent.pop_front();
        }
        if self.observed.len() == OBSERVED_LIMIT {
            self.observed.pop_front();
        }
        self.recent.push_back(event.clone());
        self.observed.push_back(event);
        self.finish_revision()?;
        Ok(serial)
    }

    fn allocate_serial(&mut self) -> Result<u64, String> {
        let serial = self.next_serial;
        self.next_serial = self
            .next_serial
            .checked_add(1)
            .ok_or("history serial overflow")?;
        Ok(serial)
    }

    fn finish_revision(&mut self) -> Result<(), String> {
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or("history revision overflow")?;
        self.validate()
    }

    /// dual16 selection: up to 8 recent plus 7 additional observations.
    /// `query_features` is used only in DualSimilar16 mode; pass the current
    /// candidate's immutable 24 features. Selection and token construction are
    /// read-only and never advance revision.
    pub fn select_events(
        &self,
        query_candidate: Option<&str>,
        query_features: &[f64],
        similar: bool,
    ) -> Result<Vec<HistoryEvent>, String> {
        self.validate()?;
        let query_features = copy_features(query_features)?;
        let chosen: Vec<HistoryEvent> = self.recent.iter().cloned().collect();
        let serials: Vec<u64> = chosen.iter().map(|e| e.serial).collect();
        let mut pool: Vec<HistoryEvent> = self
            .observed
            .iter()
            .filter(|e| !serials.contains(&e.serial))
            .cloned()
            .collect();
        pool.sort_by(|a, b| {
            same_candidate(query_candidate, b)
                .cmp(&same_candidate(query_candidate, a))
                .then_with(|| {
                    if similar {
                        // Smaller squared distance is preferred.
                        squared_distance(&a.features, &query_features)
                            .total_cmp(&squared_distance(&b.features, &query_features))
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| b.serial.cmp(&a.serial))
        });
        let mut result = chosen;
        result.extend(pool.into_iter().take(EXTRA_OBSERVATION_LIMIT));
        result.sort_by_key(|e| e.serial);
        debug_assert!(result.len() <= MAX_HISTORY_TOKENS);
        Ok(result)
    }

    /// Build at most 16 tokens, with the current query always last.
    pub fn tokens(
        &self,
        now_ms: u64,
        ttl_ms: u64,
        query_candidate: Option<&str>,
        query_features: &[f64],
    ) -> Result<Vec<Token>, String> {
        self.tokens_with_mode(now_ms, ttl_ms, query_candidate, query_features, false)
    }

    pub fn tokens_with_mode(
        &self,
        now_ms: u64,
        ttl_ms: u64,
        query_candidate: Option<&str>,
        query_features: &[f64],
        similar: bool,
    ) -> Result<Vec<Token>, String> {
        if ttl_ms == 0 {
            return Err("ttl_ms must be positive".into());
        }
        let query_features = copy_features(query_features)?;
        let events = self.select_events(query_candidate, &query_features, similar)?;
        let mut tokens = Vec::with_capacity(events.len() + 1);
        for event in events {
            tokens.push(Token::from_event(
                &event,
                now_ms,
                query_candidate,
                ttl_ms,
                self.time_encoding,
            )?);
        }
        tokens.push(Token::query(now_ms, query_candidate, &query_features)?);
        if tokens.len() > MAX_TOKENS_WITH_QUERY {
            return Err("history token bound exceeded".into());
        }
        Ok(tokens)
    }

    pub fn digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(super::canonical::sha256_hex(
            &super::canonical::canonical_json(self)?,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<f64>", into = "Vec<f64>")]
pub struct Token(pub [f64; TOKEN_DIM]);

impl Token {
    pub fn zeros() -> Self {
        Self([0.0; TOKEN_DIM])
    }

    pub fn from_slice(values: &[f64]) -> Result<Self, String> {
        if values.len() != TOKEN_DIM {
            return Err("token must have 36 dimensions".into());
        }
        require_finite_slice(values, "token")?;
        let mut token = Self::zeros();
        token.0.copy_from_slice(values);
        Ok(token)
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    pub fn from_vec(values: Vec<f64>) -> Result<Self, String> {
        Self::from_slice(&values)
    }

    pub fn to_vec(&self) -> Vec<f64> {
        self.0.to_vec()
    }

    pub fn query(
        _now_ms: u64,
        candidate_id: Option<&str>,
        features: &[f64],
    ) -> Result<Self, String> {
        let features = copy_features(features)?;
        let mut token = Self::zeros();
        token.0[..INPUT_DIM].copy_from_slice(&features);
        // 24..31 remain exactly zero, including age/lag for the query.
        token.0[31] = if candidate_id.is_some() { 1.0 } else { 0.0 };
        token.0[32] = 0.0;
        token.0[33] = 1.0;
        token.0[34] = if candidate_id.is_some() { 1.0 } else { 0.0 };
        token.0[35] = 0.0;
        token.finite_check()?;
        Ok(token)
    }

    fn from_event(
        event: &HistoryEvent,
        now_ms: u64,
        query_candidate: Option<&str>,
        ttl_ms: u64,
        encoding: TimeEncoding,
    ) -> Result<Self, String> {
        event.validate()?;
        let mut token = Self::zeros();
        token.0[..INPUT_DIM].copy_from_slice(&event.features);
        if let Some(outcome) = &event.outcome {
            token.0[24] = outcome.quality;
            token.0[25] = outcome.cost;
            token.0[26] = outcome.latency / 1.5;
            token.0[27] = f64::from(outcome.sla_timeout);
            token.0[28] = outcome.utility / 2.0;
            token.0[30] = normalized_time(event.arrival_lag_ms, ttl_ms, encoding);
            token.0[32] = 1.0;
        }
        let age = now_ms.saturating_sub(event.time_ms);
        token.0[29] = normalized_time(age, ttl_ms, encoding);
        token.0[31] = f64::from(same_candidate(query_candidate, event));
        token.0[33] = 0.0;
        token.0[34] = f64::from(event.candidate_id.is_some());
        token.0[35] = f64::from(event.probe);
        token.finite_check()?;
        Ok(token)
    }

    fn finite_check(&self) -> Result<(), String> {
        require_finite_slice(&self.0, "token")
    }
}

impl AsRef<[f64]> for Token {
    fn as_ref(&self) -> &[f64] {
        &self.0
    }
}

impl From<Token> for Vec<f64> {
    fn from(token: Token) -> Self {
        token.0.to_vec()
    }
}

impl TryFrom<Vec<f64>> for Token {
    type Error = String;

    fn try_from(values: Vec<f64>) -> Result<Self, Self::Error> {
        Self::from_vec(values)
    }
}

fn normalized_time(value_ms: u64, ttl_ms: u64, encoding: TimeEncoding) -> f64 {
    let normalized = ((value_ms as f64) / (ttl_ms as f64)).max(0.0);
    match encoding {
        TimeEncoding::Linear => normalized.min(1.0),
        TimeEncoding::Log65 => ((1.0 + normalized).ln() / 65.0_f64.ln()).min(1.0),
    }
}

fn same_candidate(query: Option<&str>, event: &HistoryEvent) -> bool {
    match (query, &event.candidate_id) {
        (Some(query), Some(event)) => query == event,
        _ => false,
    }
}

fn squared_distance(a: &[f64; INPUT_DIM], b: &[f64; INPUT_DIM]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

fn copy_features(features: &[f64]) -> Result<[f64; INPUT_DIM], String> {
    if features.len() != INPUT_DIM {
        return Err("expected 24 event/query features".into());
    }
    require_finite_slice(features, "features")?;
    let mut out = [0.0; INPUT_DIM];
    out.copy_from_slice(features);
    Ok(out)
}

fn normalize_id(id: Option<&str>) -> Result<Option<String>, String> {
    match id {
        Some(id) if id.is_empty() || id.len() > MAX_ID_LEN => {
            Err("candidate id must contain 1..=80 bytes".into())
        }
        Some(id) => Ok(Some(id.to_owned())),
        None => Ok(None),
    }
}

/// Convenience alias for callers that prefer a stateless token builder.
pub type HistoryTokenBuilder = HistorySelection;

#[cfg(test)]
mod tests {
    use super::*;

    fn features(value: f64) -> [f64; INPUT_DIM] {
        let mut x = [0.0; INPUT_DIM];
        x[0] = value;
        x
    }

    fn outcome(utility: f64) -> HistoryOutcome {
        HistoryOutcome {
            quality: 0.8,
            cost: 0.2,
            latency: 0.75,
            sla_timeout: false,
            utility,
        }
    }

    #[test]
    fn query_layout_matches_contract() {
        let token = Token::query(100, Some("a"), &features(0.4)).unwrap();
        assert_eq!(token.0[0], 0.4);
        assert_eq!(token.0[24..31], [0.0; 7]);
        assert_eq!(token.0[31..36], [1.0, 0.0, 1.0, 1.0, 0.0]);
        let defer = Token::query(100, None, &features(0.0)).unwrap();
        assert_eq!(defer.0[31..36], [0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn dual_selection_prefers_same_candidate_then_chronological_order() {
        let mut h = HistorySelection::new();
        for i in 0..10 {
            h.record_decision(
                i * 10,
                Some(if i == 9 { "target" } else { "other" }),
                &features(i as f64),
                false,
            )
            .unwrap();
        }
        // Two observations already in recent are not duplicated; add a feedback
        // from an older evicted decision by supplying its immutable features.
        h.record_feedback(0, 100, Some("target"), &features(0.0), false, outcome(0.5))
            .unwrap();
        let events = h
            .select_events(Some("target"), &features(0.0), false)
            .unwrap();
        assert!(events.len() <= 15);
        let serials: Vec<u64> = events.iter().map(|e| e.serial).collect();
        assert!(serials.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(events.iter().filter(|e| e.serial == 10).count(), 1);
        let tokens = h.tokens(110, 1000, Some("target"), &features(1.0)).unwrap();
        assert_eq!(tokens.last().unwrap().0[33], 1.0);
        assert!(tokens.len() <= 16);
        assert!(tokens.iter().all(|t| t.0.iter().all(|v| v.is_finite())));
        let before = h.digest().unwrap();
        let _ = h.tokens(120, 1000, Some("target"), &features(1.0)).unwrap();
        assert_eq!(h.digest().unwrap(), before);
    }

    #[test]
    fn recent_and_observed_deques_are_bounded() {
        let mut h = HistorySelection::new();
        for i in 0..50 {
            h.record_decision(i, Some("a"), &features(0.0), false)
                .unwrap();
        }
        for i in 0..50 {
            h.record_feedback(i, i + 1, Some("a"), &features(0.0), false, outcome(0.0))
                .unwrap();
        }
        assert_eq!(h.recent_len(), 8);
        assert_eq!(h.observed_len(), 32);
        assert!(h.validate().is_ok());
        assert!(
            h.tokens(1000, 10_000, Some("a"), &features(0.0))
                .unwrap()
                .len()
                <= 16
        );
    }

    #[test]
    fn raw_id_never_changes_token_except_match_flags() {
        let mut a = HistorySelection::new();
        let mut b = HistorySelection::new();
        a.record_decision(0, Some("raw-a"), &features(0.2), false)
            .unwrap();
        b.record_decision(0, Some("completely-different"), &features(0.2), false)
            .unwrap();
        let ta = a.tokens(1, 10, Some("query"), &features(0.2)).unwrap();
        let tb = b.tokens(1, 10, Some("query"), &features(0.2)).unwrap();
        assert_eq!(ta[0], tb[0]); // neither history ID matches "query"
    }

    #[test]
    fn rejected_invalid_event_does_not_advance_history() {
        let mut h = HistorySelection::new();
        h.record_decision(0, Some("a"), &features(0.0), false)
            .unwrap();
        let before = h.clone();
        assert!(
            h.record_feedback(10, 5, Some("a"), &features(0.0), false, outcome(0.0))
                .is_err()
        );
        assert_eq!(h, before);
        assert!(
            h.record_decision(1, Some("a"), &[f64::NAN; 24], false)
                .is_err()
        );
        assert_eq!(h, before);
    }
}
