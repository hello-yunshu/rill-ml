//! Independent Preview adaptive-artifact envelopes.
//!
//! Stable model/handler pack format v1 remains unchanged. These archives reuse
//! the same authenticated ZIP skeleton but use a distinct manifest schema and
//! explicit ABI 2 / state / feature / reward bindings. They must never be
//! passed to the Stable loaders or published into stable index v3.

use std::io::{Read, Seek};

use ed25519_dalek::SigningKey;
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::archive::{
    ArchiveError, ArchiveLimits, DEFAULT_PATHS, TrustStore, build_signed_archive, read_archive,
    verify_checksums_and_signature,
};

pub const PREVIEW_ADAPTIVE_CAPABILITY_V1: &str = "rillml.preview.adaptive.decide.v1";
pub const PREVIEW_MODEL_FORMAT_V1: u32 = 1;
pub const PREVIEW_HANDLER_FORMAT_V1: u32 = 1;
pub const PREVIEW_STATE_SCHEMA_V1: u32 = 1;
const MODEL_STATE_PATH: &str = "learner-state.json";
const HANDLER_MODULE_PATH: &str = "handler.wasm";

const MODEL_LIMITS: ArchiveLimits = ArchiveLimits {
    max_files: 8,
    max_file_bytes: 512 * 1024,
    max_total_bytes: 2 * 1024 * 1024,
    max_compressed_total_bytes: 8 * 1024 * 1024,
    max_compression_ratio: 100,
};
const HANDLER_LIMITS: ArchiveLimits = ArchiveLimits {
    max_files: 8,
    max_file_bytes: 4 * 1024 * 1024,
    max_total_bytes: 16 * 1024 * 1024,
    max_compressed_total_bytes: 8 * 1024 * 1024,
    max_compression_ratio: 100,
};
const MODEL_ALLOWED: &[&str] = &[
    "manifest.json",
    MODEL_STATE_PATH,
    "checksums.json",
    "META-INF/signature.ed25519",
];
const HANDLER_ALLOWED: &[&str] = &[
    "manifest.json",
    HANDLER_MODULE_PATH,
    "checksums.json",
    "META-INF/signature.ed25519",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PreviewModelManifestV1 {
    pub format_version: u32,
    pub kind: String,
    pub id: String,
    pub version: String,
    pub min_runtime_version: String,
    pub publisher_key_id: String,
    pub capability: String,
    pub feature_schema_hash: String,
    pub feature_count: u32,
    pub reward_spec: String,
    pub encoder_id: String,
    pub encoder_version: String,
    pub projection_hash: String,
    pub model_state_schema: u32,
    pub model_state_sha256: String,
    pub training_manifest_sha256: String,
    pub configuration_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PreviewHandlerManifestV1 {
    pub format_version: u32,
    pub kind: String,
    pub id: String,
    pub version: String,
    pub min_runtime_version: String,
    pub publisher_key_id: String,
    pub capability: String,
    pub handler_api_version: u32,
    pub state_schema_version: u32,
    pub module_sha256: String,
    pub module_size: u64,
}

#[derive(Debug, Clone)]
pub struct LoadedPreviewModelPackV1 {
    pub manifest: PreviewModelManifestV1,
    pub state_json: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LoadedPreviewHandlerPackV1 {
    pub manifest: PreviewHandlerManifestV1,
    pub module: Vec<u8>,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PreviewPackErrorV1 {
    #[error(transparent)]
    Archive(#[from] ArchiveError),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("invalid Preview manifest: {0}")]
    Manifest(String),
    #[error("runtime {actual} is older than requirement {minimum}")]
    RuntimeTooOld { minimum: String, actual: String },
    #[error("artifact digest or size mismatch")]
    DigestMismatch,
}

impl PreviewModelManifestV1 {
    pub fn validate(&self) -> Result<(), PreviewPackErrorV1> {
        if self.format_version != PREVIEW_MODEL_FORMAT_V1 || self.kind != "rillml-preview-model" {
            return Err(invalid("unsupported Preview model envelope"));
        }
        validate_common(
            &self.id,
            &self.version,
            &self.min_runtime_version,
            &self.publisher_key_id,
        )?;
        if self.capability != PREVIEW_ADAPTIVE_CAPABILITY_V1
            || self.feature_count == 0
            || self.feature_count > 128
            || self.model_state_schema != 1
            || !is_sha256(&self.feature_schema_hash)
            || !is_sha256(&self.model_state_sha256)
            || !is_sha256(&self.training_manifest_sha256)
            || !is_sha256(&self.configuration_sha256)
            || self.reward_spec.is_empty()
            || self.reward_spec.len() > 96
            || self.encoder_id.is_empty()
            || self.encoder_id.len() > 96
            || self.encoder_version.is_empty()
            || self.encoder_version.len() > 48
            || !is_sha256(&self.projection_hash)
        {
            return Err(invalid("model identity, dimensions or digests"));
        }
        Ok(())
    }
}

impl PreviewHandlerManifestV1 {
    pub fn validate(&self) -> Result<(), PreviewPackErrorV1> {
        if self.format_version != PREVIEW_HANDLER_FORMAT_V1
            || self.kind != "rillml-preview-stateful-handler"
        {
            return Err(invalid("unsupported Preview handler envelope"));
        }
        validate_common(
            &self.id,
            &self.version,
            &self.min_runtime_version,
            &self.publisher_key_id,
        )?;
        if self.capability != PREVIEW_ADAPTIVE_CAPABILITY_V1
            || self.handler_api_version != 2
            || self.state_schema_version != PREVIEW_STATE_SCHEMA_V1
            || !is_sha256(&self.module_sha256)
            || self.module_size == 0
            || self.module_size > 4 * 1024 * 1024
        {
            return Err(invalid("handler ABI, capability, state schema or digest"));
        }
        Ok(())
    }
}

fn invalid(message: &str) -> PreviewPackErrorV1 {
    PreviewPackErrorV1::Manifest(message.to_owned())
}

fn validate_common(
    id: &str,
    version: &str,
    minimum: &str,
    key: &str,
) -> Result<(), PreviewPackErrorV1> {
    if id.is_empty() || id.len() > 96 || version.is_empty() || version.len() > 48 {
        return Err(invalid("invalid id or version"));
    }
    if key.is_empty() || key.len() > 96 || minimum.is_empty() || minimum.len() > 48 {
        return Err(invalid("invalid publisher or minimum runtime"));
    }
    Version::parse(version).map_err(|error| invalid(&format!("version: {error}")))?;
    let minimum = Version::parse(minimum).map_err(|error| invalid(&format!("minimum: {error}")))?;
    let actual = Version::parse(env!("CARGO_PKG_VERSION")).expect("compile-time version");
    if actual < minimum {
        return Err(PreviewPackErrorV1::RuntimeTooOld {
            minimum: minimum.to_string(),
            actual: actual.to_string(),
        });
    }
    Ok(())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub fn load_preview_model_pack_v1<R: Read + Seek>(
    reader: R,
    trust: &TrustStore,
) -> Result<LoadedPreviewModelPackV1, PreviewPackErrorV1> {
    let files = read_archive(reader, MODEL_ALLOWED, MODEL_LIMITS)?;
    let manifest_bytes = files
        .get(DEFAULT_PATHS.manifest)
        .expect("manifest checked below");
    let manifest: PreviewModelManifestV1 = serde_json::from_slice(manifest_bytes)?;
    manifest.validate()?;
    verify_checksums_and_signature(
        &files,
        &DEFAULT_PATHS,
        &[DEFAULT_PATHS.manifest, MODEL_STATE_PATH],
        &manifest.publisher_key_id,
        trust,
    )?;
    let state_json = files
        .get(MODEL_STATE_PATH)
        .cloned()
        .ok_or(ArchiveError::Missing(MODEL_STATE_PATH))?;
    if hex::encode(Sha256::digest(&state_json)) != manifest.model_state_sha256 {
        return Err(PreviewPackErrorV1::DigestMismatch);
    }
    Ok(LoadedPreviewModelPackV1 {
        manifest,
        state_json,
    })
}

pub fn load_preview_handler_pack_v1<R: Read + Seek>(
    reader: R,
    trust: &TrustStore,
) -> Result<LoadedPreviewHandlerPackV1, PreviewPackErrorV1> {
    let files = read_archive(reader, HANDLER_ALLOWED, HANDLER_LIMITS)?;
    let manifest_bytes = files
        .get(DEFAULT_PATHS.manifest)
        .expect("manifest checked below");
    let manifest: PreviewHandlerManifestV1 = serde_json::from_slice(manifest_bytes)?;
    manifest.validate()?;
    verify_checksums_and_signature(
        &files,
        &DEFAULT_PATHS,
        &[DEFAULT_PATHS.manifest, HANDLER_MODULE_PATH],
        &manifest.publisher_key_id,
        trust,
    )?;
    let module = files
        .get(HANDLER_MODULE_PATH)
        .cloned()
        .ok_or(ArchiveError::Missing(HANDLER_MODULE_PATH))?;
    if module.len() as u64 != manifest.module_size
        || hex::encode(Sha256::digest(&module)) != manifest.module_sha256
    {
        return Err(PreviewPackErrorV1::DigestMismatch);
    }
    Ok(LoadedPreviewHandlerPackV1 { manifest, module })
}

pub fn build_signed_preview_model_pack_v1(
    manifest: &PreviewModelManifestV1,
    state_json: &[u8],
    signing_key: &SigningKey,
) -> Result<Vec<u8>, PreviewPackErrorV1> {
    if hex::encode(Sha256::digest(state_json)) != manifest.model_state_sha256 {
        return Err(PreviewPackErrorV1::DigestMismatch);
    }
    manifest.validate()?;
    let bytes = serde_json::to_vec_pretty(manifest)?;
    Ok(build_signed_archive(
        &bytes,
        MODEL_STATE_PATH,
        state_json,
        signing_key,
    )?)
}

pub fn build_signed_preview_handler_pack_v1(
    manifest: &PreviewHandlerManifestV1,
    module: &[u8],
    signing_key: &SigningKey,
) -> Result<Vec<u8>, PreviewPackErrorV1> {
    if module.len() as u64 != manifest.module_size
        || hex::encode(Sha256::digest(module)) != manifest.module_sha256
    {
        return Err(PreviewPackErrorV1::DigestMismatch);
    }
    manifest.validate()?;
    let bytes = serde_json::to_vec_pretty(manifest)?;
    Ok(build_signed_archive(
        &bytes,
        HANDLER_MODULE_PATH,
        module,
        signing_key,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn model_manifest() -> PreviewModelManifestV1 {
        PreviewModelManifestV1 {
            format_version: 1,
            kind: "rillml-preview-model".into(),
            id: "test.router".into(),
            version: "1.9.0-rc.1".into(),
            min_runtime_version: "1.5.6".into(),
            publisher_key_id: "preview-test".into(),
            capability: PREVIEW_ADAPTIVE_CAPABILITY_V1.into(),
            feature_schema_hash: "ab".repeat(32),
            feature_count: 24,
            reward_spec: "routing-utility-v4".into(),
            encoder_id: "identity".into(),
            encoder_version: "1".into(),
            projection_hash: "cd".repeat(32),
            model_state_schema: 1,
            model_state_sha256: hex::encode(Sha256::digest(b"state")),
            training_manifest_sha256: "ef".repeat(32),
            configuration_sha256: "12".repeat(32),
        }
    }

    #[test]
    fn model_signature_trust_and_tamper_fail_closed() {
        let key = SigningKey::from_bytes(&[42; 32]);
        let mut manifest = model_manifest();
        let pack = build_signed_preview_model_pack_v1(&manifest, b"state", &key).unwrap();
        let trust = TrustStore(BTreeMap::from([(
            "preview-test".into(),
            key.verifying_key(),
        )]));
        assert!(load_preview_model_pack_v1(std::io::Cursor::new(&pack), &trust).is_ok());
        manifest.feature_count = 0;
        assert!(build_signed_preview_model_pack_v1(&manifest, b"state", &key).is_err());
        let wrong = SigningKey::from_bytes(&[43; 32]);
        let wrong_trust = TrustStore(BTreeMap::from([(
            "preview-test".into(),
            wrong.verifying_key(),
        )]));
        assert!(load_preview_model_pack_v1(std::io::Cursor::new(pack), &wrong_trust).is_err());
    }
}
