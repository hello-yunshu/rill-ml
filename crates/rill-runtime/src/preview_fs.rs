//! Filesystem guards shared by opt-in Preview runtime entry points.
//!
//! These helpers do not sandbox the host. They prevent accidental symlink or
//! hard-link aliasing of private state and lock files, and ensure a lock is
//! acquired before its metadata is truncated.

use std::{
    fs::{self, File, OpenOptions},
    path::Path,
};

#[doc(hidden)]
pub struct StateFileLock {
    _file: File,
}

impl StateFileLock {
    #[doc(hidden)]
    pub fn acquire(path: &Path) -> Result<Self, String> {
        if path.file_name().is_none() {
            return Err("invalid lock path".into());
        }
        if let Ok(metadata) = fs::symlink_metadata(path) {
            if !metadata.file_type().is_file() {
                return Err("refusing non-regular state lock path".into());
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if metadata.nlink() != 1 {
                    return Err("refusing hard-linked state lock path".into());
                }
            }
        }
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = options.open(path).map_err(|e| e.to_string())?;
        fs2::FileExt::try_lock_exclusive(&file)
            .map_err(|_| "state is already owned by another runtime".to_string())?;
        verify_same_path_file(path, &file)?;
        file.set_len(0).map_err(|e| e.to_string())?;
        use std::io::Write;
        writeln!(file, "pid={}", std::process::id()).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok(Self { _file: file })
    }
}

#[doc(hidden)]
pub fn acquire_state_lock(state: &Path, suffix: &str) -> Result<StateFileLock, String> {
    let mut name = state
        .file_name()
        .ok_or("invalid state path")?
        .to_os_string();
    name.push(suffix);
    let path = state.with_file_name(name);
    if path == state {
        return Err("state/lock collision".into());
    }
    StateFileLock::acquire(&path)
}

/// Existing Preview v3 uses `state.with_extension("lock")`, which replaces the
/// extension rather than appending. Keep that path stable for compatibility.
#[doc(hidden)]
pub fn acquire_legacy_extension_lock(state: &Path) -> Result<StateFileLock, String> {
    StateFileLock::acquire(&state.with_extension("lock"))
}

#[doc(hidden)]
pub fn open_state_read(path: &Path) -> Result<File, String> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if !metadata.file_type().is_file() {
            return Err("refusing non-regular state file".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if metadata.nlink() != 1 {
                return Err("refusing hard-linked state file".into());
            }
        }
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    options.open(path).map_err(|e| e.to_string())
}

#[doc(hidden)]
pub fn validate_state_destination(path: &Path) -> Result<(), String> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if metadata.file_type().is_symlink() {
            return Err("refusing to replace symlink state".into());
        }
        if !metadata.file_type().is_file() {
            return Err("refusing non-regular state destination".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if metadata.nlink() > 1 {
                return Err("refusing state with hard-link aliases".into());
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn verify_same_path_file(path: &Path, file: &File) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    let linked = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    let opened = file.metadata().map_err(|e| e.to_string())?;
    if !linked.file_type().is_file()
        || linked.nlink() != 1
        || linked.dev() != opened.dev()
        || linked.ino() != opened.ino()
    {
        return Err("state lock path changed after acquisition".into());
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_same_path_file(path: &Path, file: &File) -> Result<(), String> {
    let linked = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    let opened = file.metadata().map_err(|e| e.to_string())?;
    if !linked.file_type().is_file() || linked.len() != opened.len() {
        return Err("state lock path changed after acquisition".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn symlink_lock_cannot_truncate_state() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let state = temp.path().join("state.json");
        let lock = temp.path().join("state.json.rill-adaptive.lock");
        let sentinel = b"{\"sentinel\":true}";
        fs::write(&state, sentinel).unwrap();
        symlink(&state, &lock).unwrap();
        assert!(StateFileLock::acquire(&lock).is_err());
        assert_eq!(fs::read(&state).unwrap(), sentinel);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_state_is_not_followed() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target.json");
        let state = temp.path().join("state.json");
        fs::write(&target, b"do-not-follow").unwrap();
        symlink(&target, &state).unwrap();
        assert!(open_state_read(&state).is_err());
        assert!(validate_state_destination(&state).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"do-not-follow");
    }

    #[test]
    fn appended_lock_suffix_avoids_json_bin_and_lock_collisions() {
        let temp = tempfile::tempdir().unwrap();
        for name in ["a.json", "a.bin"] {
            let state = temp.path().join(name);
            fs::write(&state, b"verified-state").unwrap();
            let lock = acquire_state_lock(&state, ".rill-adaptive.lock").unwrap();
            assert_eq!(
                lock_path(&state),
                temp.path().join(format!("{name}.rill-adaptive.lock"))
            );
            // A second owner fails before truncating the first owner's metadata.
            let duplicate = StateFileLock::acquire(&lock_path(&state));
            assert!(duplicate.is_err(), "concurrent lock must fail: {name}");
            assert!(fs::read(&state).unwrap() == b"verified-state");
            drop(lock);
        }
        assert_ne!(
            lock_path(&temp.path().join("a.json")),
            lock_path(&temp.path().join("a.bin"))
        );

        let state = temp.path().join("a.lock");
        assert!(acquire_state_lock(&state, "").is_err());
        assert!(StateFileLock::acquire(Path::new("/")).is_err());
    }

    fn lock_path(state: &Path) -> std::path::PathBuf {
        let mut name = state.file_name().unwrap().to_os_string();
        name.push(".rill-adaptive.lock");
        state.with_file_name(name)
    }

    #[cfg(unix)]
    #[test]
    fn hard_link_aliases_are_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let state = temp.path().join("state.json");
        let alias = temp.path().join("alias.json");
        fs::write(&state, b"state").unwrap();
        fs::hard_link(&state, &alias).unwrap();
        assert!(open_state_read(&state).is_err());
        assert!(validate_state_destination(&state).is_err());
        let lock = temp.path().join("state.lock");
        fs::hard_link(&alias, &lock).unwrap();
        assert!(StateFileLock::acquire(&lock).is_err());
        assert_eq!(fs::read(&state).unwrap(), b"state");
    }
}
