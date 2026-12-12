//! Bounded, strict input decoding. Every byte used by the parser passes through
//! the same reader and is hashed before a training artifact can be published.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, Metadata},
    io::{Read, Take},
    path::{Path, PathBuf},
    time::SystemTime,
};

use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};

use rill_ml::adaptive::validate_routing_features_v4;

use crate::hex;

pub const MAX_FILE_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_LINE_BYTES: usize = 65_536;
pub const MAX_RECORDS: usize = 30_000;
pub const MAX_SUPERVISION_SAMPLES: usize = 100_000;
pub const MAX_CANDIDATES: usize = 128;
pub const MAX_DESCRIPTION_BYTES: usize = 512;

const ROUTING_SOURCES: [&str; 6] = [
    "agent_authored",
    "teacher_derived",
    "procedural_synthetic",
    "procedural_label_on_paired_input",
    "teacher_crossfit_calibrated",
    "teacher_procedural_mixed",
];
const CONTROL_SOURCES: [&str; 2] = ["math_positive", "random_negative"];
const SCENARIO_STATUSES: [&str; 6] = [
    "nominal",
    "saturation",
    "threshold",
    "specialized",
    "latency_shift",
    "catalog_shift",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataMode {
    Routing,
    MathControl,
}

impl DataMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Routing => "routing-v4",
            Self::MathControl => "math-control-v1",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeSelection {
    Auto,
    Routing,
    MathControl,
}

impl ModeSelection {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "routing" => Ok(Self::Routing),
            "math-control" => Ok(Self::MathControl),
            other => Err(format!(
                "unsupported data mode {other:?}; expected auto, routing or math-control"
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct SupervisionRow {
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

impl SupervisionRow {
    pub fn scenario_id(&self) -> &str {
        &self.scenario_id
    }

    pub fn features(&self) -> &[f64] {
        &self.features
    }

    pub fn target(&self) -> f64 {
        self.target
    }

    pub fn weight(&self) -> f64 {
        self.weight
    }
}

fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct ScenarioRow {
    schema: String,
    feature_id: String,
    reward_spec: String,
    scenario_id: String,
    family: String,
    template_id: String,
    split: String,
    seed: u64,
    provenance: Provenance,
    #[serde(deserialize_with = "required_option")]
    parent_id: Option<String>,
    weight: f64,
    regime: String,
    description: String,
    candidates: Vec<ScenarioCandidate>,
    delay_ms: u64,
    missing_feedback: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct Provenance {
    source: String,
    provider: String,
    model: String,
    batch: String,
    license_status: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
struct ScenarioCandidate {
    id: String,
    allowed: bool,
    features: Vec<f64>,
    #[serde(deserialize_with = "required_option")]
    teacher_target: Option<f64>,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InputReport {
    pub path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
    /// Non-empty JSONL records (scenario rows count as one each).
    pub records: usize,
    /// Supervision samples contributed by this file.
    pub rows: usize,
    pub weight_sum: f64,
    pub sources: BTreeMap<String, usize>,
    pub format: &'static str,
}

#[derive(Debug)]
pub struct ImportedTable {
    pub rows: Vec<SupervisionRow>,
    pub reports: Vec<InputReport>,
    pub mode: DataMode,
    pub bytes: u64,
    pub records: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_file_bytes: u64,
    pub max_total_bytes: u64,
    pub max_line_bytes: usize,
    pub max_records: usize,
    pub max_samples: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: MAX_FILE_BYTES,
            max_total_bytes: MAX_TOTAL_BYTES,
            max_line_bytes: MAX_LINE_BYTES,
            max_records: MAX_RECORDS,
            max_samples: MAX_SUPERVISION_SAMPLES,
        }
    }
}

struct LimitedReader<R> {
    inner: Take<R>,
}

impl<R: Read> Read for LimitedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<R: std::io::BufRead> std::io::BufRead for LimitedReader<R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    fn consume(&mut self, amount: usize) {
        self.inner.consume(amount);
    }
}

impl<R: Read> LimitedReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            inner: inner.take(limit + 1),
        }
    }

    fn finish(&mut self, limit: u64, path: &Path) -> Result<(), String> {
        let mut extra = [0u8; 1];
        if self
            .inner
            .read(&mut extra)
            .map_err(|e| format!("{}: {e}", path.display()))?
            != 0
        {
            return Err(format!(
                "{}: input exceeds {limit} byte bound",
                path.display()
            ));
        }
        Ok(())
    }
}

fn read_line_bounded<R: std::io::BufRead>(
    reader: &mut R,
    line: &mut Vec<u8>,
    max: usize,
    path: &Path,
    line_number: usize,
) -> Result<usize, String> {
    line.clear();
    let mut total = 0usize;
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("{}:{}: {e}", path.display(), line_number))?;
        if available.is_empty() {
            if total > max {
                return Err(line_too_large(path, line_number, max));
            }
            return Ok(total);
        }
        if let Some(position) = available.iter().position(|b| *b == b'\n') {
            let end = position + 1;
            let content = &available[..position];
            total = total.checked_add(content.len()).ok_or_else(|| {
                format!("{}:{}: line length overflow", path.display(), line_number)
            })?;
            if total > max {
                return Err(line_too_large(path, line_number, max));
            }
            line.extend_from_slice(content);
            reader.consume(end);
            return Ok(total + 1);
        }

        total = total
            .checked_add(available.len())
            .ok_or_else(|| format!("{}:{}: line length overflow", path.display(), line_number))?;
        if total > max {
            return Err(line_too_large(path, line_number, max));
        }
        line.extend_from_slice(available);
        let length = available.len();
        reader.consume(length);
    }
}

fn line_too_large(path: &Path, line: usize, max: usize) -> String {
    format!("{}:{}: line exceeds {max} byte bound", path.display(), line)
}

// serde_json's derived structs normally keep the last duplicate. Validate every
// nested object through a recursive visitor before typed decoding.
struct DuplicateKeyCheck;

impl<'de> serde::de::Visitor<'de> for DuplicateKeyCheck {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("JSON value with unique object keys")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while seq.next_element_seed(UniqueValueSeed)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut keys = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON object key {key:?}"
                )));
            }
            map.next_value_seed(UniqueValueSeed)?;
        }
        Ok(())
    }
}

struct UniqueValueSeed;

impl<'de> serde::de::DeserializeSeed<'de> for UniqueValueSeed {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(DuplicateKeyCheck)
    }
}

fn check_duplicate_keys(line: &[u8]) -> Result<(), String> {
    let mut deserializer = serde_json::Deserializer::from_slice(line);
    deserializer
        .deserialize_any(DuplicateKeyCheck)
        .map_err(|e| e.to_string())?;
    deserializer
        .end()
        .map_err(|e| format!("trailing JSON content: {e}"))?;
    Ok(())
}

fn parse_json<T: for<'de> Deserialize<'de>>(
    line: &[u8],
    path: &Path,
    line_number: usize,
) -> Result<T, String> {
    check_duplicate_keys(line).map_err(|e| format!("{}:{}: {e}", path.display(), line_number))?;
    serde_json::from_slice::<T>(line)
        .map_err(|e| format!("{}:{}: {e}", path.display(), line_number))
}

fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
}

fn normalized_features(
    features: &[f64],
    expected_features: usize,
    mode: DataMode,
    require_admission: bool,
) -> Result<(), String> {
    if features.len() != expected_features {
        return Err(format!(
            "expected {expected_features} features, got {}",
            features.len()
        ));
    }
    if expected_features != 24 {
        return Err("routing and math-control v4 imports require 24 features".into());
    }
    if features
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err("features must be finite JSON numbers in [0,1]".into());
    }
    if mode == DataMode::Routing {
        validate_routing_features_v4(features)
            .map_err(|e| format!("canonical routing feature validation failed: {e}"))?;
        if require_admission && (features[9] > features[2] || features[10] > features[3]) {
            return Err("selected sample violates cost/latency budget admission".into());
        }
    }
    Ok(())
}

fn validate_reward(value: f64, label: &str) -> Result<(), String> {
    if !value.is_finite() || !(-2.0..=2.0).contains(&value) {
        return Err(format!("{label} must be a finite number in [-2,2]"));
    }
    Ok(())
}

fn validate_weight(value: f64) -> Result<(), String> {
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err("weight must be finite and in (0,1]".into());
    }
    Ok(())
}

fn validate_identity(
    schema: &str,
    feature_id: &str,
    reward_spec: &str,
    scenario_id: &str,
    action_id: &str,
) -> Result<(), String> {
    if schema != "routing-supervision-v4" && schema != "routing-corpus-v4" {
        return Err(format!("unsupported schema {schema:?}"));
    }
    if feature_id != "routing-features-v4-24" {
        return Err(format!("unsupported feature_id {feature_id:?}"));
    }
    if reward_spec != "routing-utility-v4" {
        return Err(format!("unsupported reward_spec {reward_spec:?}"));
    }
    if !valid_id(scenario_id) {
        return Err("scenario_id must be 1..=128 bytes of [A-Za-z0-9_.:-]".into());
    }
    if !valid_id(action_id) {
        return Err("action_id must be 1..=128 bytes of [A-Za-z0-9_.:-]".into());
    }
    Ok(())
}

impl SupervisionRow {
    fn validate(
        &self,
        expected_features: usize,
        mode: DataMode,
        seen: &mut BTreeSet<(String, String)>,
    ) -> Result<(), String> {
        if self.schema != "routing-supervision-v4" {
            return Err(format!(
                "supervision row requires routing-supervision-v4, got {:?}",
                self.schema
            ));
        }
        validate_identity(
            &self.schema,
            &self.feature_id,
            &self.reward_spec,
            &self.scenario_id,
            &self.action_id,
        )?;
        normalized_features(&self.features, expected_features, mode, true)?;
        validate_reward(self.target, "target")?;
        validate_weight(self.weight)?;
        let source_allowed = match mode {
            DataMode::Routing => ROUTING_SOURCES.contains(&self.source.as_str()),
            DataMode::MathControl => CONTROL_SOURCES.contains(&self.source.as_str()),
        };
        if !source_allowed {
            return Err(format!(
                "source {:?} is not valid for {} mode",
                self.source,
                mode.as_str()
            ));
        }
        if self.source == "math_positive" {
            let expected = 0.15 + 0.42 * self.features[7]
                - 0.25 * self.features[14]
                - 0.30 * self.features[15]
                + 0.18 * self.features[17];
            if (self.target - expected).abs() > 5.1e-9 {
                return Err(
                    "math_positive target does not match the registered independent control equation"
                        .into(),
                );
            }
        }
        let key = (self.scenario_id.clone(), self.action_id.clone());
        if !seen.insert(key) {
            return Err(format!(
                "duplicate global (scenario_id, action_id) at {} / {}",
                self.scenario_id, self.action_id
            ));
        }
        Ok(())
    }
}

impl ScenarioRow {
    fn validate(
        &self,
        expected_features: usize,
        seen: &mut BTreeSet<(String, String)>,
    ) -> Result<Vec<SupervisionRow>, String> {
        if self.schema != "routing-corpus-v4" {
            return Err(format!(
                "static scenario input requires routing-corpus-v4, got {:?}",
                self.schema
            ));
        }
        validate_identity(
            &self.schema,
            &self.feature_id,
            &self.reward_spec,
            &self.scenario_id,
            self.candidates.first().map_or("", |c| c.id.as_str()),
        )?;
        if !valid_id(&self.family) || !valid_id(&self.template_id) {
            return Err("invalid family/template_id".into());
        }
        if !matches!(self.split.as_str(), "train" | "validation" | "test" | "ood") {
            return Err(format!("invalid split {:?}", self.split));
        }
        // seed is a u64 and missing_feedback a bool during typed decoding. Keep
        // them in the validated schema even though the trainer never uses IDs,
        // seeds or oracle fields as model inputs.
        let _ = (self.seed, self.missing_feedback);
        if !SCENARIO_STATUSES.contains(&self.regime.as_str()) {
            return Err(format!("invalid regime {:?}", self.regime));
        }
        if self.description.len() > MAX_DESCRIPTION_BYTES {
            return Err("description exceeds 512 bytes".into());
        }
        validate_weight(self.weight)?;
        if self.delay_ms > 10_000 {
            return Err("delay_ms must be in [0,10000]".into());
        }
        let source = self.provenance.source.as_str();
        if source != "procedural_synthetic" && self.split != "train" {
            return Err("teacher/authored scenarios are restricted to split=train".into());
        }
        let expected_weight = if source == "teacher_derived" {
            0.125
        } else {
            1.0
        };
        if self.weight != expected_weight {
            return Err(format!(
                "scenario weight {} does not match provenance source",
                self.weight
            ));
        }
        let provenance_source = self.provenance.source.as_str();
        if !["agent_authored", "teacher_derived", "procedural_synthetic"]
            .contains(&provenance_source)
        {
            return Err("invalid provenance.source".into());
        }
        if !valid_id(&self.provenance.provider)
            || !valid_id(&self.provenance.model)
            || !valid_id(&self.provenance.batch)
        {
            return Err("invalid provenance provider/model/batch".into());
        }
        let expected_license = if provenance_source == "procedural_synthetic" {
            "reference_only"
        } else {
            "review_required"
        };
        if self.provenance.license_status != expected_license {
            return Err("provenance license_status does not match source".into());
        }
        match (&self.parent_id, provenance_source) {
            (Some(parent), "teacher_derived") if valid_id(parent) => {}
            (None, "agent_authored" | "procedural_synthetic") => {}
            _ => return Err("invalid parent_id for provenance source".into()),
        }
        if !(1..=MAX_CANDIDATES).contains(&self.candidates.len()) {
            return Err("candidate count must be in 1..=128".into());
        }

        let mut context: Option<&[f64]> = None;
        let mut action_ids = BTreeSet::new();
        let mut out = Vec::new();
        for candidate in &self.candidates {
            if !valid_id(&candidate.id) || !action_ids.insert(candidate.id.clone()) {
                return Err("invalid or duplicate candidate id within scenario".into());
            }
            normalized_features(
                &candidate.features,
                expected_features,
                DataMode::Routing,
                false,
            )?;
            if let Some(context) = context {
                if context != &candidate.features[..7] {
                    return Err("candidates in a scenario have inconsistent context".into());
                }
            } else {
                context = Some(&candidate.features[..7]);
            }
            let admitted = candidate.features[9] <= candidate.features[2]
                && candidate.features[10] <= candidate.features[3];
            if candidate.allowed != admitted {
                return Err("candidate allowed flag does not match budget admission".into());
            }
            if let Some(target) = candidate.teacher_target {
                validate_reward(target, "teacher_target")?;
            }
            if provenance_source != "procedural_synthetic"
                && candidate.allowed
                && candidate.teacher_target.is_none()
            {
                return Err(
                    "allowed teacher/authored candidate requires an explicit teacher_target".into(),
                );
            }
            if provenance_source == "procedural_synthetic" && candidate.teacher_target.is_some() {
                return Err("procedural_synthetic scenario cannot carry teacher_target".into());
            }
            if !candidate.allowed && candidate.teacher_target.is_some() {
                return Err("disallowed candidate cannot carry a training teacher target".into());
            }

            // Static scenarios contribute explicit teacher labels only. All
            // candidates are still fully validated above, including unallowed
            // ones, because the evaluator consumes the complete scenario.
            if candidate.allowed {
                if let Some(target) = candidate.teacher_target {
                    let row = SupervisionRow {
                        schema: "routing-supervision-v4".into(),
                        feature_id: self.feature_id.clone(),
                        reward_spec: self.reward_spec.clone(),
                        scenario_id: self.scenario_id.clone(),
                        action_id: candidate.id.clone(),
                        features: candidate.features.clone(),
                        target,
                        weight: self.weight,
                        source: provenance_source.to_owned(),
                    };
                    row.validate(expected_features, DataMode::Routing, seen)?;
                    out.push(row);
                } else {
                    // Validate global identity uniqueness even when no label is
                    // emitted, so duplicate scenario/action input is rejected.
                    let key = (self.scenario_id.clone(), candidate.id.clone());
                    if !seen.insert(key) {
                        return Err(format!(
                            "duplicate global (scenario_id, action_id) at {} / {}",
                            self.scenario_id, candidate.id
                        ));
                    }
                }
            } else {
                let key = (self.scenario_id.clone(), candidate.id.clone());
                if !seen.insert(key) {
                    return Err(format!(
                        "duplicate global (scenario_id, action_id) at {} / {}",
                        self.scenario_id, candidate.id
                    ));
                }
            }
        }
        Ok(out)
    }
}

fn detect_format(first: &[u8], path: &Path, line: usize) -> Result<&'static str, String> {
    #[derive(Deserialize)]
    struct Header {
        schema: String,
    }
    let header: Header = parse_json(first, path, line)?;
    match header.schema.as_str() {
        "routing-supervision-v4" => Ok("supervision"),
        "routing-corpus-v4" => Ok("scenario"),
        other => Err(format!(
            "{}:{}: unsupported schema {other:?}",
            path.display(),
            line
        )),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct FileSnapshot {
    len: u64,
    modified: Option<SystemTime>,
}

impl FileSnapshot {
    fn from_metadata(metadata: &Metadata) -> Result<Self, String> {
        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }

    fn verify(&self, after: &Self, path: &Path, bytes_read: u64) -> Result<(), String> {
        if self != after || self.len != bytes_read {
            return Err(format!(
                "{}: input changed during bounded read or returned {} of {} bytes; retry on an immutable snapshot",
                path.display(),
                bytes_read,
                self.len
            ));
        }
        Ok(())
    }
}

struct BoundedFile {
    reader: LimitedReader<std::io::BufReader<File>>,
    before: FileSnapshot,
    limit: u64,
}

fn open_bounded(path: &Path, limits: Limits) -> Result<BoundedFile, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if metadata.len() > limits.max_file_bytes {
        return Err(format!(
            "{}: input exceeds {} byte bound before allocation",
            path.display(),
            limits.max_file_bytes
        ));
    }
    let before = FileSnapshot::from_metadata(&metadata)?;
    let reader = LimitedReader::new(
        std::io::BufReader::with_capacity(64 * 1024, file),
        limits.max_file_bytes,
    );
    Ok(BoundedFile {
        reader,
        before,
        limit: limits.max_file_bytes,
    })
}

fn finish_bounded(file: &mut BoundedFile, path: &Path, bytes_read: u64) -> Result<(), String> {
    file.reader.finish(file.limit, path)?;
    let metadata = file
        .reader
        .inner
        .get_ref()
        .get_ref()
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let after = FileSnapshot::from_metadata(&metadata)?;
    file.before.verify(&after, path, bytes_read)
}

fn read_record_bytes(
    reader: &mut impl std::io::BufRead,
    line: &mut Vec<u8>,
    path: &Path,
    line_number: usize,
    limits: Limits,
    bytes_read: &mut u64,
) -> Result<Option<(Vec<u8>, bool)>, String> {
    let consumed = read_line_bounded(reader, line, limits.max_line_bytes, path, line_number)?;
    if consumed == 0 {
        return Ok(None);
    }
    *bytes_read = bytes_read
        .checked_add(consumed as u64)
        .ok_or_else(|| "input byte counter overflow".to_owned())?;
    if *bytes_read > limits.max_file_bytes {
        return Err(format!(
            "{}: input exceeds {} byte bound",
            path.display(),
            limits.max_file_bytes
        ));
    }
    if line.is_empty() {
        return Err(format!(
            "{}:{}: blank JSONL records are not allowed",
            path.display(),
            line_number
        ));
    }
    Ok(Some((line.clone(), consumed > line.len())))
}

pub fn read_supervision_table(
    paths: &[PathBuf],
    expected_features: usize,
    selection: ModeSelection,
    limits: Limits,
) -> Result<ImportedTable, String> {
    if paths.is_empty() {
        return Err("at least one input is required".into());
    }
    let mut rows = Vec::new();
    let mut reports = Vec::new();
    let mut seen = BTreeSet::new();
    let mut total_bytes = 0u64;
    let mut total_records = 0usize;
    let mut inferred_mode = None;

    for path in paths {
        if total_records >= limits.max_records {
            return Err(format!(
                "training input exceeds {} total record bound",
                limits.max_records
            ));
        }
        let remaining_bytes = limits
            .max_total_bytes
            .checked_sub(total_bytes)
            .ok_or_else(|| "total input byte counter underflow".to_owned())?;
        if remaining_bytes == 0 {
            return Err(format!(
                "all training inputs exceed {} total byte bound",
                limits.max_total_bytes
            ));
        }
        let active_limits = Limits {
            max_file_bytes: limits.max_file_bytes.min(remaining_bytes),
            ..limits
        };
        let mut bounded = open_bounded(path, active_limits)?;
        let reader = &mut bounded.reader;
        let mut hasher = Sha256::new();
        let mut line_buffer = Vec::new();
        let mut bytes_read = 0u64;
        let mut file_records = 0usize;
        let mut file_rows = 0usize;
        let mut sources = BTreeMap::new();
        let mut weight_sum = 0.0;
        let mut file_mode = None;
        let mut line_number = 0usize;

        loop {
            line_number += 1;
            let Some((record, had_newline)) = read_record_bytes(
                reader,
                &mut line_buffer,
                path,
                line_number,
                active_limits,
                &mut bytes_read,
            )?
            else {
                break;
            };
            hasher.update(&record);
            if had_newline {
                hasher.update(*b"\n");
            }
            if file_records == 0 {
                let format = detect_format(&record, path, line_number)?;
                if format != "supervision" {
                    return Err(format!(
                        "{}:{}: training inputs must be supervision rows; use --validation for scenarios",
                        path.display(),
                        line_number
                    ));
                }
            }
            file_records += 1;
            total_records += 1;
            if file_records > limits.max_records || total_records > limits.max_records {
                return Err(format!(
                    "training input exceeds {} total record bound",
                    limits.max_records
                ));
            }
            let row: SupervisionRow = parse_json(&record, path, line_number)?;
            let row_mode = if CONTROL_SOURCES.contains(&row.source.as_str()) {
                DataMode::MathControl
            } else if ROUTING_SOURCES.contains(&row.source.as_str()) {
                DataMode::Routing
            } else {
                // Let typed validation emit the precise unsupported source.
                DataMode::Routing
            };
            if let Some(previous) = file_mode
                && previous != row_mode
            {
                return Err(format!(
                    "{}:{}: routing and math-control sources cannot be mixed in one file",
                    path.display(),
                    line_number
                ));
            }
            file_mode = Some(row_mode);
            let effective_mode = match selection {
                ModeSelection::Routing => DataMode::Routing,
                ModeSelection::MathControl => DataMode::MathControl,
                ModeSelection::Auto => row_mode,
            };
            if selection != ModeSelection::Auto && effective_mode != row_mode {
                return Err(format!(
                    "{}:{}: source conflicts with selected {} mode",
                    path.display(),
                    line_number,
                    effective_mode.as_str()
                ));
            }
            row.validate(expected_features, effective_mode, &mut seen)
                .map_err(|e| format!("{}:{}: {e}", path.display(), line_number))?;
            if rows.len() >= limits.max_samples {
                return Err(format!(
                    "training input exceeds {} total supervision sample bound",
                    limits.max_samples
                ));
            }
            weight_sum += row.weight;
            *sources.entry(row.source.clone()).or_insert(0) += 1;
            file_rows += 1;
            rows.push(row);
        }
        finish_bounded(&mut bounded, path, bytes_read)?;
        let actual_bytes = bytes_read;
        if file_records == 0 {
            return Err(format!("{}: empty supervision input", path.display()));
        }
        total_bytes = total_bytes
            .checked_add(actual_bytes)
            .ok_or_else(|| "total input byte overflow".to_owned())?;
        if total_bytes > limits.max_total_bytes {
            return Err(format!(
                "all training inputs exceed {} total byte bound",
                limits.max_total_bytes
            ));
        }
        let mode = file_mode.ok_or_else(|| format!("{}: no input mode", path.display()))?;
        if let Some(previous) = inferred_mode
            && previous != mode
        {
            return Err("routing and math-control files cannot be mixed in one run".into());
        }
        inferred_mode = Some(mode);
        reports.push(InputReport {
            path: path.to_owned(),
            sha256: hex::encode(hasher.finalize()),
            bytes: actual_bytes,
            records: file_records,
            rows: file_rows,
            weight_sum,
            sources,
            format: "routing-supervision-v4",
        });
    }

    let inferred_mode = inferred_mode.ok_or("no supervision rows")?;
    let mode = match selection {
        ModeSelection::Auto => inferred_mode,
        ModeSelection::Routing => {
            if inferred_mode != DataMode::Routing {
                return Err("--data-mode routing cannot accept math-control sources".into());
            }
            DataMode::Routing
        }
        ModeSelection::MathControl => {
            if inferred_mode != DataMode::MathControl {
                return Err(
                    "--data-mode math-control cannot accept routing supervision sources".into(),
                );
            }
            DataMode::MathControl
        }
    };
    Ok(ImportedTable {
        rows,
        reports,
        mode,
        bytes: total_bytes,
        records: total_records,
    })
}

pub struct ValidationTable {
    pub rows: Vec<SupervisionRow>,
    pub report: InputReport,
    pub kind: &'static str,
    pub scenarios: usize,
    pub candidates: usize,
    pub labelled_candidates: usize,
}

pub fn read_validation(
    path: &Path,
    expected_features: usize,
    mode: DataMode,
    limits: Limits,
) -> Result<ValidationTable, String> {
    let mut bounded = open_bounded(path, limits)?;
    let reader = &mut bounded.reader;
    let mut hasher = Sha256::new();
    let mut line_buffer = Vec::new();
    let mut bytes_read = 0u64;
    let mut records = 0usize;
    let mut total_records = 0usize;
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    let mut sources = BTreeMap::new();
    let mut weight_sum = 0.0;
    let mut format = None;
    let mut scenarios = 0usize;
    let mut candidates = 0usize;
    let mut labelled_candidates = 0usize;
    let mut line_number = 0usize;

    loop {
        line_number += 1;
        let Some((record, had_newline)) = read_record_bytes(
            reader,
            &mut line_buffer,
            path,
            line_number,
            limits,
            &mut bytes_read,
        )?
        else {
            break;
        };
        hasher.update(&record);
        if had_newline {
            hasher.update(*b"\n");
        }
        if records == 0 {
            let detected = detect_format(&record, path, line_number)?;
            format = Some(detected);
        }
        records += 1;
        total_records += 1;
        if records > limits.max_records || total_records > limits.max_records {
            return Err(format!(
                "validation input exceeds {} record bound",
                limits.max_records
            ));
        }
        match format.expect("format set after first record") {
            "supervision" => {
                let row: SupervisionRow = parse_json(&record, path, line_number)?;
                let row_mode = if CONTROL_SOURCES.contains(&row.source.as_str()) {
                    DataMode::MathControl
                } else {
                    DataMode::Routing
                };
                if row_mode != mode {
                    return Err(format!(
                        "validation {}:{}: source conflicts with trained {} mode",
                        path.display(),
                        line_number,
                        mode.as_str()
                    ));
                }
                row.validate(expected_features, mode, &mut seen)
                    .map_err(|e| format!("validation {}:{}: {e}", path.display(), line_number))?;
                if rows.len() >= limits.max_samples {
                    return Err(format!(
                        "validation exceeds {} supervision sample bound",
                        limits.max_samples
                    ));
                }
                weight_sum += row.weight;
                *sources.entry(row.source.clone()).or_insert(0) += 1;
                rows.push(row);
                labelled_candidates += 1;
            }
            "scenario" => {
                if mode != DataMode::Routing {
                    return Err(format!(
                        "validation {}:{}: static routing scenarios require routing mode",
                        path.display(),
                        line_number
                    ));
                }
                let row: ScenarioRow = parse_json(&record, path, line_number)?;
                let accepted = row
                    .validate(expected_features, &mut seen)
                    .map_err(|e| format!("validation {}:{}: {e}", path.display(), line_number))?;
                if rows.len().saturating_add(accepted.len()) > limits.max_samples {
                    return Err(format!(
                        "validation exceeds {} supervision sample bound",
                        limits.max_samples
                    ));
                }
                scenarios += 1;
                candidates += row.candidates.len();
                labelled_candidates += accepted.len();
                for sample in accepted {
                    weight_sum += sample.weight;
                    *sources.entry(sample.source.clone()).or_insert(0) += 1;
                    rows.push(sample);
                }
            }
            other => return Err(format!("unsupported validation format {other}")),
        }
    }
    finish_bounded(&mut bounded, path, bytes_read)?;
    let actual_bytes = bytes_read;
    if records == 0 {
        return Err(format!("{}: empty validation input", path.display()));
    }
    if actual_bytes > limits.max_total_bytes {
        return Err("validation exceeds total byte bound".into());
    }
    let kind = match format {
        Some("scenario") => "static-scenario-v4",
        Some("supervision") => "explicit-supervision-v4",
        _ => return Err("unknown validation format".into()),
    };
    let report = InputReport {
        path: path.to_owned(),
        sha256: hex::encode(hasher.finalize()),
        bytes: actual_bytes,
        records,
        rows: rows.len(),
        weight_sum,
        sources,
        format: kind,
    };
    Ok(ValidationTable {
        rows,
        report,
        kind,
        scenarios,
        candidates,
        labelled_candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn streamed_hash_matches_exact_bytes_with_or_without_final_newline() {
        let dir = temp_dir("hash");
        for (name, ending) in [("newline", true), ("no-newline", false)] {
            let mut value = supervision("fast", name, "agent_authored");
            value["scenario_id"] = Value::String(name.into());
            let mut bytes = serde_json::to_vec(&value).unwrap();
            if ending {
                bytes.push(b'\n');
            }
            let path = dir.join(format!("{name}.jsonl"));
            std::fs::write(&path, &bytes).unwrap();
            let table = read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default())
                .unwrap();
            assert_eq!(table.reports[0].bytes, bytes.len() as u64);
            assert_eq!(table.reports[0].sha256, hex::encode(Sha256::digest(&bytes)));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn valid_features() -> Vec<f64> {
        let mut f = vec![0.0; 24];
        f[0] = 0.12;
        f[1] = 0.55;
        f[2] = 0.96;
        f[3] = 0.96;
        f[4] = 0.10;
        f[5] = 0.64;
        f[6] = 0.52;
        f[7] = 0.48;
        f[8] = 0.30;
        f[9] = 0.15;
        f[10] = 0.19;
        f[11] = 0.87;
        validate_routing_features_v4(&f).unwrap_err();
        f[12..].copy_from_slice(&[
            0.0576, 0.03, 0.096, 0.0988, 0.264, 0.4176, 0.048, 0.0261, 0.1044, 0.165, 0.036, 0.2304,
        ]);
        f
    }

    fn supervision(id: &str, scenario: &str, source: &str) -> Value {
        let features = valid_features();
        let target = if source == "math_positive" {
            0.15 + 0.42 * features[7] - 0.25 * features[14] - 0.30 * features[15]
                + 0.18 * features[17]
        } else {
            0.5
        };
        serde_json::json!({
            "schema": "routing-supervision-v4",
            "feature_id": "routing-features-v4-24",
            "reward_spec": "routing-utility-v4",
            "scenario_id": scenario,
            "action_id": id,
            "features": features,
            "target": target,
            "weight": 1.0,
            "source": source,
        })
    }

    fn write_jsonl(dir: &Path, name: &str, values: &[Value]) -> PathBuf {
        let path = dir.join(name);
        let bytes = values
            .iter()
            .map(|value| serde_json::to_vec(value).unwrap())
            .map(|mut line| {
                line.push(b'\n');
                line
            })
            .collect::<Vec<_>>()
            .concat();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn temp_dir(name: &str) -> PathBuf {
        let unique = format!(
            "rillml-input-test-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        std::fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn rejects_cross_file_duplicates_and_bad_interactions() {
        let dir = temp_dir("duplicate");
        let first = supervision("fast", "same", "agent_authored");
        let second = supervision("fast", "same", "agent_authored");
        let a = write_jsonl(&dir, "a.jsonl", &[first]);
        let b = write_jsonl(&dir, "b.jsonl", &[second]);
        let error = read_supervision_table(&[a, b], 24, ModeSelection::Auto, Limits::default())
            .unwrap_err();
        assert!(error.contains("duplicate global"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();

        let dir = temp_dir("interaction");
        let mut value = supervision("fast", "one", "agent_authored");
        value["features"][12] = Value::from(0.9);
        let path = write_jsonl(&dir, "bad.jsonl", &[value]);
        let error = read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default())
            .unwrap_err();
        assert!(error.contains("interaction feature 12"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn control_mode_does_not_require_routing_interactions() {
        let dir = temp_dir("control");
        let mut value = supervision("candidate", "math-0", "math_positive");
        value["features"][12] = Value::from(0.9);
        let path = write_jsonl(&dir, "control.jsonl", &[value]);
        let table = read_supervision_table(
            std::slice::from_ref(&path),
            24,
            ModeSelection::MathControl,
            Limits::default(),
        )
        .unwrap();
        assert_eq!(table.mode, DataMode::MathControl);
        assert_eq!(table.rows.len(), 1);
        assert!(
            read_supervision_table(&[path], 24, ModeSelection::Routing, Limits::default()).is_err()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_bool_nan_duplicate_keys_and_long_lines_before_parse() {
        let dir = temp_dir("strict");
        let mut boolean = supervision("fast", "bool", "agent_authored");
        boolean["target"] = Value::Bool(true);
        let path = write_jsonl(&dir, "bool.jsonl", &[boolean]);
        assert!(
            read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default()).is_err()
        );

        let path = dir.join("nan.jsonl");
        let mut line = serde_json::to_vec(&supervision("fast", "nan", "agent_authored")).unwrap();
        let position = line
            .windows(4)
            .position(|window| window == b"0.5,")
            .unwrap();
        line.splice(position..position + 3, b"NaN".to_vec());
        line.push(b'\n');
        std::fs::write(&path, line).unwrap();
        assert!(
            read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default()).is_err()
        );

        let path = dir.join("duplicate-key.jsonl");
        let text = serde_json::to_string(&supervision("fast", "key", "agent_authored")).unwrap();
        let duplicate = text.replacen("\"target\":0.5", "\"target\":0.5,\"target\":0.5", 1);
        std::fs::write(&path, format!("{duplicate}\n")).unwrap();
        let error = read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default())
            .unwrap_err();
        assert!(error.contains("duplicate JSON object key"), "{error}");

        let path = dir.join("long.jsonl");
        let mut long = serde_json::to_vec(&supervision("fast", "long", "agent_authored")).unwrap();
        long.extend(std::iter::repeat_n(b' ', MAX_LINE_BYTES));
        long.push(b'\n');
        std::fs::write(&path, long).unwrap();
        let error = read_supervision_table(&[path], 24, ModeSelection::Auto, Limits::default())
            .unwrap_err();
        assert!(error.contains("line exceeds"), "{error}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn byte_and_record_caps_are_enforced() {
        let dir = temp_dir("caps");
        let path = dir.join("small.jsonl");
        std::fs::write(&path, b"{}\n").unwrap();
        let limits = Limits {
            max_file_bytes: 1,
            max_total_bytes: 1,
            ..Limits::default()
        };
        assert!(
            read_supervision_table(std::slice::from_ref(&path), 24, ModeSelection::Auto, limits)
                .is_err()
        );

        let path = write_jsonl(
            &dir,
            "records.jsonl",
            &[
                supervision("a", "one", "agent_authored"),
                supervision("b", "two", "agent_authored"),
            ],
        );
        let limits = Limits {
            max_records: 1,
            ..Limits::default()
        };
        assert!(read_supervision_table(&[path], 24, ModeSelection::Auto, limits).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn static_validation_keeps_all_candidates_without_fabricating_labels() {
        let dir = temp_dir("scenario");
        let features = valid_features();
        let scenario = serde_json::json!({
            "schema": "routing-corpus-v4",
            "feature_id": "routing-features-v4-24",
            "reward_spec": "routing-utility-v4",
            "scenario_id": "p-validation-1",
            "family": "mixed",
            "template_id": "mixed-v4",
            "split": "validation",
            "seed": 1,
            "provenance": {
                "source": "procedural_synthetic",
                "provider": "local",
                "model": "none",
                "batch": "test",
                "license_status": "reference_only"
            },
            "parent_id": null,
            "weight": 1.0,
            "regime": "nominal",
            "description": "",
            "candidates": [
                {"id": "fast", "allowed": true, "features": features, "teacher_target": null}
            ],
            "delay_ms": 0,
            "missing_feedback": false
        });
        let path = write_jsonl(&dir, "validation.jsonl", &[scenario]);
        let table = read_validation(&path, 24, DataMode::Routing, Limits::default()).unwrap();
        assert_eq!(table.kind, "static-scenario-v4");
        assert_eq!(table.scenarios, 1);
        assert_eq!(table.candidates, 1);
        assert_eq!(table.labelled_candidates, 0);
        assert!(table.rows.is_empty());
        assert_eq!(table.report.bytes, std::fs::metadata(path).unwrap().len());
        assert_eq!(table.report.sha256.len(), 64);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
