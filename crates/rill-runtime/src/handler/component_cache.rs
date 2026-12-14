//! On-disk cache for Cranelift-compiled WASM handler components.
//!
//! `Component::new` runs the full Cranelift pipeline on every process start,
//! which dominates handler cold start. This module persists the compiled
//! artifact produced by [`Component::serialize`] under a user-private cache
//! directory and restores it with [`Component::deserialize`] on later starts.
//!
//! ## Cache key
//!
//! The key is a SHA-256 over a domain separator, the cache format version, the
//! runtime crate version, the compilation target and wasmtime backend, the
//! engine configuration fingerprint, and the full guest module bytes. Any
//! change to the module, target, backend or engine configuration therefore
//! misses the cache instead of loading an incompatible artifact. Wasmtime also
//! validates the artifact's own metadata on `deserialize`, so a stale entry
//! produced by a different wasmtime build is rejected and simply recompiled.
//!
//! ## Integrity and safety
//!
//! The cache directory is created with mode `0700` and each entry with mode
//! `0600` on Unix. Entries are only read when they are regular files (symlinks
//! are rejected), the header key matches, the recorded payload length matches
//! the file length exactly, and the payload SHA-256 matches the header.
//! `Component::deserialize` is unsafe because it trusts the artifact bytes;
//! this module only calls it for an entry that passed all checks and lives in
//! the user-private cache directory. A cache directory that an untrusted
//! principal can write to is outside this trust boundary, so
//! [`RILL_RUNTIME_WASM_CACHE_DIR`] must point to a private directory.
//!
//! Any cache read, write or deserialization failure is treated as a cache miss
//! and never changes runtime behaviour: the component is compiled from the
//! authenticated module bytes instead.
//!
//! [`RILL_RUNTIME_WASM_CACHE_DIR`]: https://example.invalid

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use wasmtime::Engine;
use wasmtime::component::Component;

/// Cache file magic. Bumping this invalidates every existing entry.
const MAGIC: &[u8; 8] = b"RILLWAC1";
/// Cache entry layout version.
const FORMAT_VERSION: u32 = 1;
/// Fixed header size: magic + version + key + payload length + payload digest.
const HEADER_LEN: usize = 8 + 4 + 32 + 8 + 32;
/// Upper bound for a serialized component read from disk (256 MiB). Compiled
/// artifacts are larger than their modules, but this bounds memory if a cache
/// file is corrupted or replaced.
const MAX_ENTRY_BYTES: u64 = 256 * 1024 * 1024;
/// Engine configuration fingerprint. Bump together with [`FORMAT_VERSION`]
/// whenever the engine setup in [`WasmInvokeHandler`](super::wasm::WasmInvokeHandler)
/// changes in a way that can affect generated code.
const ENGINE_FINGERPRINT: &[u8] = b"consume_fuel=1;epoch_interruption=1;max_wasm_stack=1048576";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Load a component, using the on-disk precompiled cache when possible.
///
/// On a miss the component is compiled exactly as before, then serialized and
/// stored for the next process. Cache failures are silent and fall back to
/// compilation.
pub(crate) fn load_or_compile(engine: &Engine, module: &[u8]) -> wasmtime::Result<Component> {
    let Some(directory) = cache_directory() else {
        return Component::new(engine, module);
    };
    // A cache directory that other principals can write to is not a safe
    // source for compiled code; compile normally instead of using it.
    if prepare_private_dir(&directory).is_err() {
        return Component::new(engine, module);
    }
    let key = cache_key(module);
    let path = entry_path(&directory, &key);

    if let Some(payload) = read_entry(&path, &key) {
        // SAFETY: `payload` passed the magic/version/key/length/digest checks
        // above and was written by this runtime into a user-private directory
        // with mode 0600. Wasmtime additionally validates the artifact's
        // target/config metadata inside `deserialize`.
        if let Ok(component) = unsafe { Component::deserialize(engine, &payload) } {
            return Ok(component);
        }
        // Stale or incompatible artifact: fall through, recompile and
        // overwrite the entry.
    }

    let component = Component::new(engine, module)?;
    if let Ok(payload) = component.serialize() {
        let _ = write_entry(&directory, &path, &key, &payload);
    }
    Ok(component)
}

/// Resolve the cache directory.
///
/// `RILL_RUNTIME_WASM_CACHE_DIR` takes precedence; an empty value disables the
/// cache. Otherwise the platform cache directory is used. When no user cache
/// location exists the cache is disabled rather than falling back to a shared
/// temporary directory.
fn cache_directory() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("RILL_RUNTIME_WASM_CACHE_DIR") {
        let value = PathBuf::from(value);
        if value.as_os_str().is_empty() {
            return None;
        }
        return Some(value);
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(local).join("rill-ml/wasm-components"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("rill-ml/wasm-components"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|home| PathBuf::from(home).join(".cache/rill-ml/wasm-components"))
}

fn cache_key(module: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"rill-runtime/wasm-component-cache\0");
    hasher.update(FORMAT_VERSION.to_le_bytes());
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update([0]);
    hasher.update(std::env::consts::OS.as_bytes());
    hasher.update([0]);
    hasher.update(std::env::consts::ARCH.as_bytes());
    hasher.update([0]);
    hasher.update(crate::backend::runtime_backend().as_bytes());
    hasher.update([0]);
    hasher.update(ENGINE_FINGERPRINT);
    hasher.update((module.len() as u64).to_le_bytes());
    hasher.update(module);
    hasher.finalize().into()
}

fn entry_path(directory: &Path, key: &[u8; 32]) -> PathBuf {
    directory.join(format!("{}.cwasm", hex::encode(key)))
}

fn read_entry(path: &Path, expected_key: &[u8; 32]) -> Option<Vec<u8>> {
    // Reject symlinks: only regular files written by this cache are trusted.
    let link_metadata = fs::symlink_metadata(path).ok()?;
    if !link_metadata.file_type().is_file() {
        return None;
    }
    let mut file = File::open(path).ok()?;
    // Re-check on the opened handle so a swap between symlink_metadata and
    // open cannot redirect the read to a non-regular file.
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    if metadata.len() < HEADER_LEN as u64 || metadata.len() > HEADER_LEN as u64 + MAX_ENTRY_BYTES {
        return None;
    }

    let mut header = [0u8; HEADER_LEN];
    file.read_exact(&mut header).ok()?;
    if &header[0..8] != MAGIC {
        return None;
    }
    let format_version = u32::from_le_bytes(header[8..12].try_into().ok()?);
    if format_version != FORMAT_VERSION {
        return None;
    }
    if &header[12..44] != expected_key {
        return None;
    }
    let payload_len = u64::from_le_bytes(header[44..52].try_into().ok()?);
    if payload_len == 0 || payload_len > MAX_ENTRY_BYTES {
        return None;
    }
    if metadata.len() != HEADER_LEN as u64 + payload_len {
        return None;
    }
    let expected_digest = &header[52..84];

    let mut payload = vec![0u8; payload_len as usize];
    file.read_exact(&mut payload).ok()?;
    if Sha256::digest(&payload).as_slice() != expected_digest {
        return None;
    }
    Some(payload)
}

fn write_entry(
    directory: &Path,
    path: &Path,
    key: &[u8; 32],
    payload: &[u8],
) -> std::io::Result<()> {
    if payload.is_empty() || payload.len() as u64 > MAX_ENTRY_BYTES {
        return Ok(());
    }
    prepare_private_dir(directory)?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("component.cwasm");
    let temp = directory.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    let result = (|| {
        let mut file = options.open(&temp)?;
        let mut header = [0u8; HEADER_LEN];
        header[0..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        header[12..44].copy_from_slice(key);
        header[44..52].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        header[52..84].copy_from_slice(&Sha256::digest(payload));
        file.write_all(&header)?;
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        // Atomic publication: readers see either the old complete entry or the
        // new complete entry, never a partial write.
        fs::rename(&temp, path)?;
        #[cfg(unix)]
        if let Some(parent) = path.parent()
            && let Ok(directory) = File::open(parent)
        {
            let _ = directory.sync_all();
        }
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

/// Ensure the cache directory exists and is private to this user.
///
/// An existing directory is rejected when it is not a directory, when it is
/// owned by another user, or (Unix) when group/other principals can write to
/// it. Rejecting is safe: callers fall back to compiling without the cache.
fn prepare_private_dir(directory: &Path) -> std::io::Result<()> {
    match fs::metadata(directory) {
        Ok(metadata) => {
            if !metadata.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "cache path is not a directory",
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                use std::os::unix::fs::PermissionsExt;
                // The cache is executable code: only accept a directory owned
                // by this user that other principals cannot write to.
                if metadata.uid() != unsafe { libc::geteuid() } {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "cache directory is owned by another user",
                    ));
                }
                if metadata.permissions().mode() & 0o022 != 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "cache directory is writable by other users",
                    ));
                }
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(directory)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                // The cache holds executable code; keep it private to this user.
                fs::set_permissions(directory, fs::Permissions::from_mode(0o700))?;
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmtime::{Config, Engine};

    fn test_engine() -> Engine {
        let mut config = Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);
        config.max_wasm_stack(1024 * 1024);
        Engine::new(&config).expect("test engine")
    }

    fn fixture_module() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/handler-v1-component.wasm"
        ))
        .expect("read handler fixture")
    }

    fn compile_and_serialize() -> (Engine, Vec<u8>, Vec<u8>) {
        let engine = test_engine();
        let module = fixture_module();
        let component = Component::new(&engine, &module).expect("compile fixture");
        let payload = component.serialize().expect("serialize fixture");
        (engine, module, payload)
    }

    #[test]
    fn cache_entry_roundtrip_deserializes() {
        let (engine, module, payload) = compile_and_serialize();
        let directory = tempfile::tempdir().expect("temp dir");
        let key = cache_key(&module);
        let path = entry_path(directory.path(), &key);

        write_entry(directory.path(), &path, &key, &payload).expect("write cache entry");
        let restored = read_entry(&path, &key).expect("cache entry must be readable");
        assert_eq!(restored, payload);
        // SAFETY: the bytes came from `Component::serialize` on the same
        // engine configuration, and were written/read back through the cache.
        let component = unsafe { Component::deserialize(&engine, &restored) }
            .expect("cached component must deserialize");
        drop(component);
    }

    #[test]
    fn cache_entry_rejects_wrong_key_and_corruption() {
        let (_engine, module, payload) = compile_and_serialize();
        let directory = tempfile::tempdir().expect("temp dir");
        let key = cache_key(&module);
        let path = entry_path(directory.path(), &key);
        write_entry(directory.path(), &path, &key, &payload).expect("write cache entry");

        let mut wrong_key = key;
        wrong_key[0] ^= 0xFF;
        assert!(read_entry(&path, &wrong_key).is_none());

        // Corrupt one payload byte; the recorded digest must reject it.
        let mut corrupted = fs::read(&path).expect("read entry");
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        fs::write(&path, &corrupted).expect("write corrupted entry");
        assert!(read_entry(&path, &key).is_none());

        // Truncated files must also be rejected.
        fs::write(&path, &corrupted[..HEADER_LEN]).expect("write truncated entry");
        assert!(read_entry(&path, &key).is_none());
    }

    #[test]
    fn cache_entry_is_private_and_atomic() {
        let (_engine, module, payload) = compile_and_serialize();
        let parent = tempfile::tempdir().expect("temp dir");
        let directory = parent.path().join("wasm-components");
        let key = cache_key(&module);
        let path = entry_path(&directory, &key);
        write_entry(&directory, &path, &key, &payload).expect("write cache entry");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&directory).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "cache directory must be private");
            let file_mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600, "cache entry must be private");
        }

        // The atomic-write temp file must not remain behind after success.
        let leftovers: Vec<_> = fs::read_dir(&directory)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary cache file leaked");
    }

    #[cfg(unix)]
    #[test]
    fn cache_entry_rejects_symlink() {
        let (_engine, module, payload) = compile_and_serialize();
        let directory = tempfile::tempdir().expect("temp dir");
        let key = cache_key(&module);
        let target = directory.path().join("target.bin");
        fs::write(&target, &payload).expect("write target");
        let link = entry_path(directory.path(), &key);
        std::os::unix::fs::symlink(&target, &link).expect("create symlink");
        assert!(read_entry(&link, &key).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn cache_rejects_world_writable_directory() {
        use std::os::unix::fs::PermissionsExt;

        let (_engine, module, payload) = compile_and_serialize();
        let parent = tempfile::tempdir().expect("temp dir");
        let directory = parent.path().join("shared");
        fs::create_dir(&directory).expect("create shared dir");
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o777))
            .expect("widen permissions");
        let key = cache_key(&module);
        let path = entry_path(&directory, &key);
        assert!(
            write_entry(&directory, &path, &key, &payload).is_err(),
            "cache must refuse a directory writable by other users"
        );
        assert!(!path.exists());
    }

    #[test]
    fn cache_key_changes_with_module_bytes() {
        let module = fixture_module();
        let key = cache_key(&module);
        let mut different = module;
        *different.last_mut().unwrap() ^= 0xFF;
        assert_ne!(key, cache_key(&different));
    }
}
