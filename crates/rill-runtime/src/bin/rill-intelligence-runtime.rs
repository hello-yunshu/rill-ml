//! Opt-in IPC v3 process host for the 1.10 intelligence policy.
//!
//! This binary is not part of the default runtime behaviour: it only starts
//! when `--enabled` is passed together with a pinned model digest. It reads one
//! [`EnvelopeV3`](rill_runtime_protocol::v3::EnvelopeV3) JSON per line from
//! stdin, answers with one `RuntimeResponseV3` JSON per line and persists the
//! full runtime snapshot after every request so that a restart resumes the
//! learned state, pending decisions and rollback point.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use rill_runtime::{
    IntelligenceConfig, IntelligenceHandler, StatefulRuntimeConfigV3, StatefulRuntimeEngineV3,
    StatefulRuntimeSnapshotV3,
};
use rill_runtime_protocol::v3::{IdentityV3, ResourceProfileV1};

use sha2::{Digest, Sha256};

/// Derived from the public feature contract so a reordering of the 24 features
/// changes the handshake hash automatically.
fn feature_schema_hash() -> String {
    let mut hasher = Sha256::new();
    hasher.update(rill_runtime::INTELLIGENCE_FEATURE_SCHEMA.as_bytes());
    hex::encode(hasher.finalize())
}

#[derive(Parser)]
#[command(name = "rill-intelligence-runtime", about)]
struct Args {
    /// Serialized policy JSON produced by the research suite.
    #[arg(long)]
    model: PathBuf,
    /// Pinned SHA-256 of the model file.
    #[arg(long)]
    model_sha256: String,
    /// Directory holding the persisted runtime snapshot.
    #[arg(long)]
    state_dir: PathBuf,
    /// Explicit opt-in; without it the process refuses to start.
    #[arg(long)]
    enabled: bool,
}

fn snapshot_path(dir: &Path) -> PathBuf {
    dir.join("runtime-snapshot.json")
}

fn persist(engine: &StatefulRuntimeEngineV3, dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let snapshot = engine.snapshot_runtime()?;
    let bytes = serde_json::to_vec(&snapshot)?;
    let target = snapshot_path(dir);
    let temporary = dir.join("runtime-snapshot.json.tmp");
    std::fs::write(&temporary, &bytes)?;
    let previous = dir.join("runtime-snapshot.previous.json");
    let previous_temporary = dir.join("runtime-snapshot.previous.json.tmp");
    if target.is_file() {
        // Keep the last successfully persisted state so a corrupt write can be
        // rolled back by hand instead of silently resetting the learned state.
        std::fs::copy(&target, &previous_temporary)?;
    } else {
        // First persist: the copy we are about to activate is the best known
        // good state, so a rollback file exists from the very first run.
        std::fs::write(&previous_temporary, &bytes)?;
    }
    std::fs::rename(previous_temporary, previous)?;
    std::fs::rename(temporary, target)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if !args.enabled {
        eprintln!("error: intelligence runtime requires --enabled (explicit opt-in)");
        std::process::exit(2);
    }
    let model = std::fs::read(&args.model)?;
    let handler = Arc::new(IntelligenceHandler::load(IntelligenceConfig {
        enabled: true,
        expected_model_sha256: args.model_sha256.clone(),
        model,
    })?);
    std::fs::create_dir_all(&args.state_dir)?;
    let config = StatefulRuntimeConfigV3::new(
        IdentityV3 {
            name: "rill-intelligence-runtime".into(),
            version: env!("CARGO_PKG_VERSION").into(),
        },
        1,
        feature_schema_hash(),
        rill_runtime::INTELLIGENCE_CAPABILITIES
            .iter()
            .map(|item| (*item).to_string())
            .collect(),
        handler.initial_state(),
    )
    .with_resource_profile(ResourceProfileV1::default());
    let engine = StatefulRuntimeEngineV3::new(config, handler)?;
    // A snapshot that exists but cannot be read or validated is refused instead
    // of being silently replaced by a fresh state on the first request: the
    // previous-good copy stays on disk for an explicit rollback.
    let path = snapshot_path(&args.state_dir);
    match std::fs::read(&path) {
        Ok(bytes) => {
            let snapshot =
                serde_json::from_slice::<StatefulRuntimeSnapshotV3>(&bytes).map_err(|error| {
                    format!(
                        "refusing to start: {} is not a readable snapshot ({error}); \
                         the previous-good copy is {}.previous.json",
                        path.display(),
                        path.display()
                    )
                })?;
            engine.restore_runtime(snapshot).map_err(|error| {
                format!(
                    "refusing to start: {} was rejected ({error:?}); the file was left untouched",
                    path.display()
                )
            })?;
            // The snapshot just loaded is the previous good state from now on, so
            // the rollback copy exists after the very first run.
            let previous = args.state_dir.join("runtime-snapshot.previous.json");
            std::fs::copy(&path, &previous)?;
            eprintln!("restored runtime snapshot");
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(
                format!("refusing to start: cannot read {}: {error}", path.display()).into(),
            );
        }
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut now = 0u64;
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        now = now.saturating_add(1);
        let response = engine.handle_json_at(line.as_bytes(), now);
        let encoded = serde_json::to_vec(&response)?;
        out.write_all(&encoded)?;
        out.write_all(b"\n")?;
        out.flush()?;
        persist(&engine, &args.state_dir)?;
    }
    Ok(())
}
