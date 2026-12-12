//! Opt-in Preview adaptive stdio runtime and local development pack signer.
//! This binary is never invoked by Stable `serve` and uses only test trust
//! keys supplied explicitly by the caller.

#[cfg(feature = "wasm")]
use std::sync::Arc;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use clap::{Parser, Subcommand};
use ed25519_dalek::SigningKey;
use rill_ml::adaptive::SharedLearnerV1;
use rill_runtime::{
    AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1, AdaptiveRuntimeConfigV1,
    AdaptiveRuntimeEngineV1, AdaptiveRuntimeSnapshotV1, AdaptiveScopeV1, AdaptiveViewV1,
    PreviewHandlerManifestV1, PreviewModelManifestV1, TrustStore,
    build_signed_preview_handler_pack_v1, build_signed_preview_model_pack_v1,
    load_preview_model_pack_v1,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_STATE_READ: usize = 16 * 1024 * 1024;
const MAX_FRAME: usize = 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "rill-adaptive",
    version,
    about = "Preview shared-learner stdio runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
        /// Optional authenticated ABI2 handler identity. Native and WASM
        /// execution modes must agree on the shared learner state.
        #[arg(long)]
        handler: Option<PathBuf>,
        #[arg(long = "handler-trust-key")]
        handler_trust_keys: Vec<String>,
        #[arg(long)]
        evidence_log: Option<PathBuf>,
        /// Explicitly permit a trusted shared-state host to address another
        /// initialized scope with a per-request `scope` object. This is not
        /// authentication; mutually untrusted agents need separate processes
        /// and state directories.
        #[arg(long)]
        allow_request_scope: bool,
        /// Test-only: accept evaluator-supplied logical now_ms. Never enabled
        /// by Stable serve or by an IPC request field.
        #[arg(long)]
        logical_clock: bool,
        /// Fixed logical epoch added to evaluator-relative milliseconds.
        #[arg(long, default_value_t = 1_800_000_000_000)]
        logical_epoch_ms: u64,
        /// Explicitly attach the current signed asset identity to a fully
        /// validated pre-asset-identity adaptive candidate state. The exact
        /// old file is backed up before the atomic migration write.
        #[arg(long)]
        migrate_candidate_asset: bool,
    },
    InitialEvidence {
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
    },
    SignModel {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    SignHandler {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        module: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Explicitly mark the current learner as health-approved previous-good.
    MarkGood {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
        #[arg(long)]
        confirm_test_admin: bool,
    },
    /// Activate a separately signed candidate learner state and fence the old
    /// decision epoch. The candidate state SHA must match the model manifest.
    Promote {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
        /// Signed Preview model pack containing the candidate learner state.
        /// It must target the same model identity, schema, reward and exact
        /// configuration bytes as the active state for this test-only fence.
        #[arg(long)]
        candidate_model: PathBuf,
        #[arg(long)]
        confirm_test_admin: bool,
    },
    /// Restore the explicitly marked previous-good learner and fence epochs.
    Rollback {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
        #[arg(long)]
        confirm_test_admin: bool,
    },
    /// Test/administrative epoch fence for one existing scope. This resets
    /// pending/request reconciliation state but never resets the learner.
    AdvanceEpoch {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        model: PathBuf,
        #[arg(long = "model-trust-key")]
        model_trust_keys: Vec<String>,
        #[arg(long)]
        configuration: PathBuf,
        #[arg(long, default_value = "evaluator")]
        client_name: String,
        #[arg(long, default_value = "default")]
        partition: String,
        /// Required guard against invoking the destructive administrative
        /// operation accidentally. No production key is involved.
        #[arg(long)]
        confirm_test_epoch_advance: bool,
    },
    PublicKey {},
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FileConfig {
    feature_count: usize,
    #[serde(default)]
    residual_heuristic: bool,
    #[serde(default = "default_learning_enabled")]
    learning_enabled: bool,
    /// Explicit H07 mode: adaptive|weights|frozenWeights|policy. `weights`
    /// means online learner plus adaptive policy; `frozenWeights` keeps risk/
    /// recovery/support adaptation; `policy` freezes the complete policy.
    #[serde(default)]
    learning_mode: Option<String>,
    /// Backwards-compatible boolean spelling of learningMode=policy.
    #[serde(default)]
    frozen_policy: bool,
    ttl_ms: u64,
    max_pending: usize,
    max_records: usize,
    #[serde(default = "default_max_requests")]
    max_requests: usize,
    #[serde(default = "default_request_retention")]
    request_retention: usize,
    max_snapshot_bytes: usize,
    max_future_skew_ms: u64,
}

fn default_learning_enabled() -> bool {
    true
}

fn default_max_requests() -> usize {
    2_048
}

fn default_request_retention() -> usize {
    1_024
}

struct Runtime {
    engine: AdaptiveRuntimeEngineV1,
    scope: AdaptiveScopeV1,
    state_path: PathBuf,
    _lock: rill_runtime::preview_fs::StateFileLock,
    evidence_log: Option<PathBuf>,
    allow_request_scope: bool,
    logical_clock: bool,
    logical_epoch_ms: u64,
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("rill-adaptive: {error}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::PublicKey {} => {
            let seed = std::env::var("RILL_PREVIEW_SIGNING_KEY_HEX")
                .map_err(|_| "missing RILL_PREVIEW_SIGNING_KEY_HEX")?;
            let key = signing_key(&seed)?;
            println!("{}", hex::encode(key.verifying_key().to_bytes()));
            Ok(())
        }
        Command::SignModel {
            manifest,
            state,
            output,
        } => {
            let manifest: PreviewModelManifestV1 = read_json(&manifest)?;
            let state_bytes = fs::read(&state).map_err(|e| e.to_string())?;
            let key = signing_key(
                &std::env::var("RILL_PREVIEW_SIGNING_KEY_HEX")
                    .map_err(|_| "missing RILL_PREVIEW_SIGNING_KEY_HEX")?,
            )?;
            let pack = build_signed_preview_model_pack_v1(&manifest, &state_bytes, &key)
                .map_err(|e| e.to_string())?;
            write_new(&output, &pack)?;
            println!("{}", sha256(&pack));
            Ok(())
        }
        Command::SignHandler {
            manifest,
            module,
            output,
        } => {
            let mut manifest: PreviewHandlerManifestV1 = read_json(&manifest)?;
            let bytes = fs::read(&module).map_err(|e| e.to_string())?;
            manifest.module_sha256 = sha256(&bytes);
            manifest.module_size = bytes.len() as u64;
            let key = signing_key(
                &std::env::var("RILL_PREVIEW_SIGNING_KEY_HEX")
                    .map_err(|_| "missing RILL_PREVIEW_SIGNING_KEY_HEX")?,
            )?;
            let pack = build_signed_preview_handler_pack_v1(&manifest, &bytes, &key)
                .map_err(|e| e.to_string())?;
            write_new(&output, &pack)?;
            println!("{}", sha256(&pack));
            Ok(())
        }
        Command::InitialEvidence {
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
        } => {
            let (engine, scope) = build_engine(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
            )?;
            println!(
                "{}",
                serde_json::to_string(&engine.initial_evidence(&scope).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Command::Serve {
            state,
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
            handler,
            handler_trust_keys,
            evidence_log,
            allow_request_scope,
            logical_clock,
            logical_epoch_ms,
            migrate_candidate_asset,
        } => {
            #[cfg(feature = "wasm")]
            let mut handler_asset_sha256 = None;
            #[cfg(feature = "wasm")]
            let wasm_executor = if let Some(handler) = handler {
                let trust = parse_trust(&handler_trust_keys, "handler")?;
                let loaded = rill_runtime::load_preview_handler_pack_v1(
                    File::open(&handler).map_err(|e| e.to_string())?,
                    &trust,
                )
                .map_err(|e| e.to_string())?;
                if loaded.manifest.capability != rill_runtime::PREVIEW_ADAPTIVE_CAPABILITY_V1 {
                    return Err("handler capability mismatch".into());
                }
                handler_asset_sha256 = Some(loaded.manifest.module_sha256.clone());
                let expected = rill_runtime::StatefulHandlerMetadataV2 {
                    id: loaded.manifest.id.clone(),
                    version: loaded.manifest.version.clone(),
                    api_version: 2,
                    capabilities: vec![loaded.manifest.capability.clone()],
                    state_schema_version: loaded.manifest.state_schema_version,
                };
                let model_pack = load_preview_model_pack_v1(
                    File::open(&model).map_err(|e| e.to_string())?,
                    &parse_trust(&model_trust_keys, "model")?,
                )
                .map_err(|e| e.to_string())?;
                let model_json: Value =
                    serde_json::from_slice(&model_pack.state_json).map_err(|e| e.to_string())?;
                let wasm =
                    rill_runtime::WasmStatefulHandlerV2::new(&loaded.module, expected, &model_json)
                        .map_err(|e| e.to_string())?;
                Some(Arc::new(rill_runtime::WasmAdaptiveLearnerExecutorV1::new(
                    wasm,
                )))
            } else {
                eprintln!("warning: native shared-learner mode; signed WASM handler not supplied");
                None
            };
            #[cfg(not(feature = "wasm"))]
            {
                let _ = &handler_trust_keys;
                if handler.is_some() {
                    return Err("WASM handler support requires the 'wasm' feature".into());
                }
            }
            let (engine, scope) = build_engine_with_handler(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
                #[cfg(feature = "wasm")]
                handler_asset_sha256.as_deref(),
                #[cfg(not(feature = "wasm"))]
                None,
            )?;
            #[cfg(feature = "wasm")]
            let engine = if let Some(executor) = wasm_executor {
                engine.with_executor(executor)
            } else {
                engine
            };
            let lock = rill_runtime::preview_fs::acquire_state_lock(&state, ".rill-adaptive.lock")?;
            if state.exists() {
                let bytes = read_bounded(&state)?;
                let parsed: AdaptiveRuntimeSnapshotV1 = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("invalid state JSON: {e}"))?;
                if migrate_candidate_asset && parsed.asset_identity.is_none() {
                    let backup = migration_backup_path(&state)?;
                    let mut options = OpenOptions::new();
                    options.create_new(true).write(true);
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::OpenOptionsExt;
                        options.mode(0o600);
                    }
                    let mut backup_file = options.open(&backup).map_err(|e| {
                        format!("create migration backup {}: {e}", backup.display())
                    })?;
                    backup_file.write_all(&bytes).map_err(|e| e.to_string())?;
                    backup_file.sync_all().map_err(|e| e.to_string())?;
                    engine
                        .restore_snapshot_migrating_asset(parsed)
                        .map_err(|e| e.to_string())?;
                    let migrated = engine.export_snapshot().map_err(|e| e.to_string())?;
                    write_snapshot(&state, &migrated)?;
                    eprintln!(
                        "migrated candidate asset identity; exact backup: {}",
                        backup.display()
                    );
                } else {
                    engine.restore_snapshot(parsed).map_err(|e| e.to_string())?;
                }
            } else if migrate_candidate_asset {
                return Err("--migrate-candidate-asset requires an existing state".into());
            }
            let mut runtime = Runtime {
                engine,
                scope,
                state_path: state,
                _lock: lock,
                evidence_log,
                allow_request_scope,
                logical_clock,
                logical_epoch_ms,
            };
            runtime.serve()
        }
        Command::AdvanceEpoch {
            state,
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
            confirm_test_epoch_advance,
        } => {
            if !confirm_test_epoch_advance {
                return Err("advance-epoch requires --confirm-test-epoch-advance".into());
            }
            let (engine, scope) = build_engine(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
            )?;
            let lock = rill_runtime::preview_fs::acquire_state_lock(&state, ".rill-adaptive.lock")?;
            if !state.exists() {
                return Err("state file does not exist; refusing to create an epoch fence".into());
            }
            let bytes = read_bounded(&state)?;
            engine.restore_json(&bytes).map_err(|e| e.to_string())?;
            let evidence = engine
                .advance_epoch_for_test(&scope, 0, |snapshot| write_snapshot(&state, snapshot))
                .map_err(|e| e.to_string())?;
            drop(lock);
            print_admin_evidence(evidence)
        }
        Command::MarkGood {
            state,
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
            confirm_test_admin,
        } => {
            require_admin_confirmation(confirm_test_admin, "mark-good")?;
            let (engine, scope) = build_engine(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
            )?;
            let lock = rill_runtime::preview_fs::acquire_state_lock(&state, ".rill-adaptive.lock")?;
            restore_existing(&engine, &state)?;
            let evidence = engine
                .mark_previous_good(&scope, now_ms(), |snapshot| {
                    write_snapshot(&state, snapshot)
                })
                .map_err(|e| e.to_string())?;
            drop(lock);
            print_admin_evidence(evidence)
        }
        Command::Promote {
            state,
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
            candidate_model,
            confirm_test_admin,
        } => {
            require_admin_confirmation(confirm_test_admin, "promote")?;
            let (engine, scope) = build_engine(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
            )?;
            let (candidate, candidate_manifest) =
                load_candidate_learner(&candidate_model, &model_trust_keys)?;
            let active_identity =
                format!("{}:{}", candidate_manifest.id, candidate_manifest.version)
                    .replace(['@', '/'], ":");
            if active_identity != engine.config().model_identity
                || candidate_manifest.feature_schema_hash != engine.config().feature_schema_hash
                || candidate_manifest.reward_spec != engine.config().reward_spec
                || candidate_manifest.encoder_id != engine.config().encoder_id
                || candidate_manifest.encoder_version != engine.config().encoder_version
                || candidate_manifest.projection_hash != engine.config().projection_hash
                || candidate_manifest.configuration_sha256 != engine.config().configuration_sha256
            {
                return Err(
                    "candidate model identity/schema/reward/configuration does not match active state"
                        .into(),
                );
            }
            let lock = rill_runtime::preview_fs::acquire_state_lock(&state, ".rill-adaptive.lock")?;
            restore_existing(&engine, &state)?;
            let evidence = engine
                .promote_candidate(&scope, candidate, |snapshot| {
                    write_snapshot(&state, snapshot)
                })
                .map_err(|e| e.to_string())?;
            drop(lock);
            print_admin_evidence(evidence)
        }
        Command::Rollback {
            state,
            model,
            model_trust_keys,
            configuration,
            client_name,
            partition,
            confirm_test_admin,
        } => {
            require_admin_confirmation(confirm_test_admin, "rollback")?;
            let (engine, scope) = build_engine(
                &model,
                &model_trust_keys,
                &configuration,
                &client_name,
                &partition,
            )?;
            let lock = rill_runtime::preview_fs::acquire_state_lock(&state, ".rill-adaptive.lock")?;
            restore_existing(&engine, &state)?;
            let evidence = engine
                .rollback_previous_good(&scope, |snapshot| write_snapshot(&state, snapshot))
                .map_err(|e| e.to_string())?;
            drop(lock);
            print_admin_evidence(evidence)
        }
    }
}

fn require_admin_confirmation(confirmed: bool, command: &str) -> Result<(), String> {
    if confirmed {
        Ok(())
    } else {
        Err(format!(
            "{command} requires --confirm-test-admin; this offline fence is not a serve RPC"
        ))
    }
}

fn migration_backup_path(state: &Path) -> Result<PathBuf, String> {
    let parent = state
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = state
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "state filename is not valid UTF-8".to_string())?;
    for nonce in 0..10_000u32 {
        let candidate = parent.join(format!(
            ".{name}.pre-asset-migration-{}-{nonce}.bak",
            std::process::id()
        ));
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err("could not allocate a unique migration backup path".into())
}

fn restore_existing(engine: &AdaptiveRuntimeEngineV1, state: &Path) -> Result<(), String> {
    if !state.exists() {
        return Err(
            "state file does not exist; refusing to create an administrative checkpoint".into(),
        );
    }
    let bytes = read_bounded(state)?;
    engine.restore_json(&bytes).map_err(|e| e.to_string())
}

fn load_candidate_learner(
    path: &Path,
    trust_keys: &[String],
) -> Result<(SharedLearnerV1, PreviewModelManifestV1), String> {
    let trust = parse_trust(trust_keys, "model")?;
    let loaded = load_preview_model_pack_v1(File::open(path).map_err(|e| e.to_string())?, &trust)
        .map_err(|e| e.to_string())?;
    let learner = SharedLearnerV1::from_json(
        std::str::from_utf8(&loaded.state_json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok((learner, loaded.manifest))
}

fn print_admin_evidence(evidence: rill_runtime::EvidenceStateV1) -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string(&evidence).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn build_engine(
    model: &Path,
    keys: &[String],
    configuration: &Path,
    client: &str,
    partition: &str,
) -> Result<(AdaptiveRuntimeEngineV1, AdaptiveScopeV1), String> {
    build_engine_with_handler(model, keys, configuration, client, partition, None)
}

fn build_engine_with_handler(
    model: &Path,
    keys: &[String],
    configuration: &Path,
    client: &str,
    partition: &str,
    handler_module_sha256: Option<&str>,
) -> Result<(AdaptiveRuntimeEngineV1, AdaptiveScopeV1), String> {
    let trust = parse_trust(keys, "model")?;
    let model_bytes = read_bounded(model)?;
    let model_sha256 = hex::encode(Sha256::digest(&model_bytes));
    let loaded = load_preview_model_pack_v1(std::io::Cursor::new(&model_bytes), &trust)
        .map_err(|e| e.to_string())?;
    let pack = loaded;
    let learner = SharedLearnerV1::from_json(
        std::str::from_utf8(&pack.state_json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    // The signed manifest binds the exact configuration bytes, not just its
    // parsed values. This prevents swapping residual/learning/TTL limits while
    // retaining a valid model signature.
    let configuration_bytes = read_bounded(configuration)?;
    if hex::encode(Sha256::digest(&configuration_bytes)) != pack.manifest.configuration_sha256 {
        return Err("configuration SHA-256 does not match signed model manifest".into());
    }
    let file: FileConfig = serde_json::from_slice(&configuration_bytes)
        .map_err(|e| format!("{}: {e}", configuration.display()))?;
    let canonical_schema = rill_runtime::routing_feature_schema_v4()
        .map_err(|e| e.to_string())?
        .hash()
        .map_err(|e| e.to_string())?
        .to_hex();
    if file.feature_count != 24
        || pack.manifest.feature_count != 24
        || learner.feature_count() != 24
        || pack.manifest.feature_schema_hash != canonical_schema
        || pack.manifest.reward_spec != "routing-utility-v4"
        || pack.manifest.capability != rill_runtime::PREVIEW_ADAPTIVE_CAPABILITY_V1
    {
        return Err(
            "adaptive profile requires canonical 24-feature v4 schema and routing-utility-v4"
                .into(),
        );
    }
    let identity =
        format!("{}:{}", pack.manifest.id, pack.manifest.version).replace(['@', '/'], ":");
    if identity.len() > 128 {
        return Err("model identity too long".into());
    }
    if file.frozen_policy
        && matches!(file.learning_mode.as_deref(), Some(mode) if !matches!(mode, "policy" | "frozenPolicy"))
    {
        return Err("frozenPolicy conflicts with learningMode".into());
    }
    // An explicit learningMode takes precedence over the legacy boolean; the
    // legacy field remains required only when learningMode is absent.
    let (learning_enabled, frozen_policy) = match file.learning_mode.as_deref() {
        None | Some("") => (
            file.learning_enabled && !file.frozen_policy,
            file.frozen_policy,
        ),
        Some("adaptive" | "weights") => (true, false),
        Some("frozenWeights") => (false, false),
        Some("policy" | "frozenPolicy") => (false, true),
        Some(other) => {
            return Err(format!(
                "unsupported learningMode {other:?}; expected adaptive|weights|frozenWeights|policy"
            ));
        }
    };
    let mut asset_hasher = Sha256::new();
    asset_hasher.update(b"rillml-adaptive-asset-v1\0");
    for part in [
        model_sha256.as_bytes(),
        pack.manifest.model_state_sha256.as_bytes(),
        hex::encode(Sha256::digest(&configuration_bytes)).as_bytes(),
        pack.manifest.feature_schema_hash.as_bytes(),
        pack.manifest.reward_spec.as_bytes(),
        pack.manifest.encoder_id.as_bytes(),
        pack.manifest.encoder_version.as_bytes(),
        pack.manifest.projection_hash.as_bytes(),
        handler_module_sha256
            .unwrap_or("native-shared-learner-v1")
            .as_bytes(),
    ] {
        asset_hasher.update((part.len() as u64).to_le_bytes());
        asset_hasher.update(part);
    }
    let asset_identity = Some(hex::encode(asset_hasher.finalize()));
    let config = AdaptiveRuntimeConfigV1 {
        model_identity: identity,
        asset_identity,
        feature_schema_hash: pack.manifest.feature_schema_hash.clone(),
        reward_spec: pack.manifest.reward_spec.clone(),
        encoder_id: pack.manifest.encoder_id.clone(),
        encoder_version: pack.manifest.encoder_version.clone(),
        projection_hash: pack.manifest.projection_hash.clone(),
        configuration_sha256: hex::encode(Sha256::digest(&configuration_bytes)),
        feature_count: file.feature_count,
        residual_heuristic: file.residual_heuristic,
        learning_enabled,
        frozen_policy,
        ttl_ms: file.ttl_ms,
        max_pending: file.max_pending,
        max_records: file.max_records,
        max_requests: file.max_requests,
        request_retention: file.request_retention,
        max_snapshot_bytes: file.max_snapshot_bytes,
        max_future_skew_ms: file.max_future_skew_ms,
    };
    let scope = AdaptiveScopeV1::new(client, partition).map_err(|e| e.to_string())?;
    let engine = AdaptiveRuntimeEngineV1::new(config, learner).map_err(|e| e.to_string())?;
    Ok((engine, scope))
}

impl Runtime {
    fn serve(&mut self) -> Result<(), String> {
        // Startup initialization is durable before the first inspect/decide.
        if self.engine.inspect(&self.scope).is_err() {
            let snapshot_path = self.state_path.clone();
            self.engine
                .initialize_scope(&self.scope, |snapshot| {
                    write_snapshot(&snapshot_path, snapshot)
                })
                .map_err(|e| e.to_string())?;
        }
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let input = BufReader::new(stdin.lock());
        let mut limited = input.take((MAX_FRAME + 2) as u64);
        let mut output = BufWriter::new(stdout.lock());
        let mut line = Vec::new();
        loop {
            line.clear();
            // Take limits are cumulative; reset for every newline-delimited
            // frame or later valid requests would eventually be truncated.
            limited.set_limit((MAX_FRAME + 2) as u64);
            let n = limited
                .read_until(b'\n', &mut line)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            if line.is_empty() {
                continue;
            }
            if line.len() > MAX_FRAME {
                return Err("oversize request".into());
            }
            let request: Value =
                serde_json::from_slice(&line).map_err(|e| format!("invalid request: {e}"))?;
            let request_id = request
                .get("request_id")
                .and_then(Value::as_str)
                .ok_or("missing request_id")?
                .to_owned();
            let method = request
                .get("method")
                .and_then(Value::as_str)
                .ok_or("missing method")?;
            let scope_result = match request.get("scope") {
                Some(_) if !self.allow_request_scope => Err(rill_runtime::AdaptiveError::new(
                    "scope_override_disabled",
                    "per-request scope is disabled; launch a separate process for this scope",
                    false,
                )),
                requested => self.engine.scope_for_request(&self.scope, requested),
            };
            let scope = match scope_result {
                Ok(scope) => scope,
                Err(error) => {
                    let response = json!({"request_id": request_id, "error": {"code": error.code, "message": error.message, "retryable": error.retryable}});
                    serde_json::to_writer(&mut output, &response).map_err(|e| e.to_string())?;
                    output.write_all(b"\n").map_err(|e| e.to_string())?;
                    output.flush().map_err(|e| e.to_string())?;
                    continue;
                }
            };
            let now = if self.logical_clock {
                // Inspect/predict/restart have no decision timestamp; use the
                // latest known logical time recorded in the durable ledger.
                request
                    .get("now_ms")
                    .and_then(Value::as_u64)
                    .map(|relative| {
                        self.logical_epoch_ms
                            .checked_add(relative)
                            .ok_or_else(|| "logical time overflow".to_string())
                    })
                    .transpose()?
                    .or_else(|| self.engine.last_logical_now(&scope).ok().flatten())
                    .unwrap_or(self.logical_epoch_ms)
            } else {
                let millis = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_err(|e| e.to_string())?
                    .as_millis();
                u64::try_from(millis)
                    .map_err(|_| "wall-clock time exceeds u64 milliseconds".to_string())?
            };
            let result = self.dispatch(method, &request, &request_id, &scope, now);
            let response = match result {
                Ok(result) => json!({"request_id": request_id, "result": result}),
                Err(error) => {
                    json!({"request_id": request_id, "error": {"code": error.code, "message": error.message, "retryable": error.retryable}})
                }
            };
            self.log(&request, &response)?;
            serde_json::to_writer(&mut output, &response).map_err(|e| e.to_string())?;
            output.write_all(b"\n").map_err(|e| e.to_string())?;
            output.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn dispatch(
        &self,
        method: &str,
        request: &Value,
        request_id: &str,
        scope: &AdaptiveScopeV1,
        now: u64,
    ) -> Result<Value, rill_runtime::AdaptiveError> {
        let persist =
            |snapshot: &AdaptiveRuntimeSnapshotV1| write_snapshot(&self.state_path, snapshot);
        let parse_view = || -> Result<AdaptiveViewV1, rill_runtime::AdaptiveError> {
            serde_json::from_value(request.get("view").cloned().unwrap_or(Value::Null))
                .map_err(|e| rill_runtime::AdaptiveError::new("invalid_view", e.to_string(), false))
        };
        match method {
            "initialize" => {
                let evidence = self.engine.initialize_scope(scope, persist)?;
                Ok(serde_json::to_value(evidence).unwrap())
            }
            "handshake" => {
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Handshake,
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Diagnostics(v) => Ok(v),
                    _ => unreachable!(),
                }
            }
            "health" => {
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Health,
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Diagnostics(v) => Ok(v),
                    _ => unreachable!(),
                }
            }
            "inspect" => {
                let evidence = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Inspect,
                    now,
                    persist,
                )?;
                reply_evidence(evidence)
            }
            "diagnostics" => {
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Diagnostics,
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Diagnostics(v) => Ok(v),
                    _ => unreachable!(),
                }
            }
            "predict" => {
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Predict {
                        view: parse_view()?,
                    },
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Decision(d) => Ok(json!(d.action_id)),
                    _ => unreachable!(),
                }
            }
            "decide" => {
                let probe_allowed = request
                    .get("probe_allowed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Decide {
                        view: parse_view()?,
                        probe_allowed,
                    },
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Decision(d) => {
                        let include_policy = request
                            .get("include_policy_diagnostics")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let mut response = json!({"action_id": d.action_id, "decision_id": d.decision_id, "state": d.state, "decision_mode": d.decision_mode});
                        if include_policy {
                            response["policy"] = serde_json::to_value(d.policy).map_err(|e| {
                                rill_runtime::AdaptiveError::new("internal", e.to_string(), true)
                            })?;
                        }
                        Ok(response)
                    }
                    _ => unreachable!(),
                }
            }
            "feedback" => {
                let decision_id = required_string(request, "decision_id")?;
                let action_id = required_string(request, "action_id")?;
                let reward = request
                    .get("reward")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| {
                        rill_runtime::AdaptiveError::new("invalid_reward", "reward", false)
                    })?;
                let delivery_relative_ms = request
                    .get("now_ms")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        rill_runtime::AdaptiveError::new("invalid_time", "now_ms", false)
                    })?;
                let outcome_time_ms = match request.get("outcome_time_ms") {
                    Some(value) => {
                        let observed = value.as_u64().ok_or_else(|| {
                            rill_runtime::AdaptiveError::new(
                                "invalid_time",
                                "outcome_time_ms must be an unsigned active-clock integer",
                                false,
                            )
                        })?;
                        if self.logical_clock {
                            self.logical_epoch_ms.checked_add(observed).ok_or_else(|| {
                                rill_runtime::AdaptiveError::new(
                                    "invalid_time",
                                    "outcome logical time overflow",
                                    false,
                                )
                            })?
                        } else {
                            observed
                        }
                    }
                    None if self.logical_clock => self
                        .logical_epoch_ms
                        .checked_add(delivery_relative_ms)
                        .ok_or_else(|| {
                            rill_runtime::AdaptiveError::new(
                                "invalid_time",
                                "outcome logical time overflow",
                                false,
                            )
                        })?,
                    // Compatibility for old wall-clock hosts: their now_ms was
                    // historically ignored. New hosts should send the actual
                    // completion time as outcome_time_ms.
                    None => now,
                };
                let outcome: AdaptiveOutcomeV1 =
                    serde_json::from_value(request.get("outcome").cloned().unwrap_or(Value::Null))
                        .map_err(|e| {
                            rill_runtime::AdaptiveError::new(
                                "invalid_outcome",
                                e.to_string(),
                                false,
                            )
                        })?;
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Feedback {
                        decision_id,
                        action_id,
                        reward,
                        outcome_time_ms,
                        outcome,
                        request_id: request_id.to_owned(),
                    },
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Feedback(f) => Ok(
                        json!({"status": f.status, "decision_id": f.decision_id, "action_id": f.action_id, "state": f.state, "observation_status": f.observation_status}),
                    ),
                    _ => unreachable!(),
                }
            }
            "cancel" => {
                let decision_id = required_string(request, "decision_id")?;
                let action_id = required_string(request, "action_id")?;
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Cancel {
                        decision_id,
                        action_id,
                    },
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Cancel(c) => Ok(
                        json!({"status": c.status, "decision_id": c.decision_id, "action_id": c.action_id, "state": c.state}),
                    ),
                    _ => unreachable!(),
                }
            }
            "query" => {
                let decision_id = request
                    .get("decision_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let correlation_id = request
                    .get("correlation_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let reply = self.engine.handle(
                    scope,
                    request_id,
                    AdaptiveMethodV1::Query {
                        decision_id,
                        request_id: correlation_id,
                    },
                    now,
                    persist,
                )?;
                match reply {
                    AdaptiveReplyV1::Query(q) => Ok(json!(q)),
                    _ => unreachable!(),
                }
            }
            _ => Err(rill_runtime::AdaptiveError::new(
                "unknown_method",
                format!("unknown method {method}"),
                false,
            )),
        }
    }

    fn log(&self, request: &Value, response: &Value) -> Result<(), String> {
        let Some(path) = &self.evidence_log else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        let entry = json!({"pid": std::process::id(), "unixMs": now_ms(), "request": request, "response": response, "stateSha256": if self.state_path.exists() { Some(file_sha256(&self.state_path)?) } else { None }});
        writeln!(file, "{}", entry).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())
    }
}

fn reply_evidence(reply: AdaptiveReplyV1) -> Result<Value, rill_runtime::AdaptiveError> {
    match reply {
        AdaptiveReplyV1::Evidence(e) => Ok(serde_json::to_value(e).unwrap()),
        _ => Err(rill_runtime::AdaptiveError::new(
            "internal",
            "bad evidence reply",
            true,
        )),
    }
}

fn required_string(request: &Value, key: &str) -> Result<String, rill_runtime::AdaptiveError> {
    request
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            rill_runtime::AdaptiveError::new("invalid_request", format!("missing {key}"), false)
        })
}

fn parse_trust(values: &[String], kind: &str) -> Result<TrustStore, String> {
    let mut keys = BTreeMap::new();
    for value in values {
        let (id, hexkey) = value
            .split_once('=')
            .ok_or_else(|| format!("invalid {kind} trust key"))?;
        let bytes = hex::decode(hexkey).map_err(|_| "invalid trust hex".to_string())?;
        let raw: [u8; 32] = bytes
            .try_into()
            .map_err(|_| "trust key must be 32 bytes".to_string())?;
        let key = ed25519_dalek::VerifyingKey::from_bytes(&raw).map_err(|e| e.to_string())?;
        if keys.insert(id.to_owned(), key).is_some() {
            return Err("duplicate trust id".into());
        }
    }
    Ok(TrustStore(keys))
}

fn signing_key(seed_hex: &str) -> Result<SigningKey, String> {
    let bytes = hex::decode(seed_hex).map_err(|_| "invalid signing seed hex")?;
    let seed: [u8; 32] = bytes
        .try_into()
        .map_err(|_| "signing seed must be 32 bytes")?;
    Ok(SigningKey::from_bytes(&seed))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, String> {
    let file = rill_runtime::preview_fs::open_state_read(path)?;
    let mut bytes = Vec::new();
    file.take((MAX_STATE_READ + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > MAX_STATE_READ {
        return Err("state exceeds bounded read limit".into());
    }
    if bytes.is_empty() {
        return Err("empty state file; refusing silent reset".into());
    }
    Ok(bytes)
}

fn write_snapshot(path: &Path, snapshot: &AdaptiveRuntimeSnapshotV1) -> Result<(), String> {
    // For a single-component relative path such as `state.json`, Rust returns
    // an empty parent rather than `"."`. Both create_dir_all("") and opening
    // the empty directory path fail even though the current directory exists.
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    rill_runtime::preview_fs::validate_state_destination(path)?;
    let bytes = serde_json::to_vec(snapshot).map_err(|e| e.to_string())?;
    if bytes.len() > MAX_STATE_READ {
        return Err("snapshot exceeds write bound".into());
    }
    let temp = parent.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("state"),
        std::process::id(),
        now_ms()
    ));
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&temp)
        .map_err(|e| format!("create temp: {e}"))?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    fs::rename(&temp, path).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    File::open(parent)
        .and_then(|dir| dir.sync_all())
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if path.exists() {
        return Err(format!("refusing to overwrite {}", path.display()));
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn file_sha256(path: &Path) -> Result<String, String> {
    Ok(sha256(&fs::read(path).map_err(|e| e.to_string())?))
}
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
