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

fn lock_is_contended(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(windows)]
    {
        // ERROR_LOCK_VIOLATION (33) and ERROR_IO_PENDING (997) are the
        // documented contention/pending outcomes of LockFileEx.
        matches!(error.raw_os_error(), Some(33) | Some(997))
    }
    #[cfg(not(windows))]
    {
        false
    }
}

const LOCK_RETRY_WINDOW: std::time::Duration = std::time::Duration::from_secs(2);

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
            precheck_metadata(&metadata)?;
        }
        let mut options = OpenOptions::new();
        options.create(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = options.open(path).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // Defense in depth for non-Linux Unix targets where O_CLOEXEC may
            // not be honored: no spawned child may inherit this lock alias.
            let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
            if flags < 0
                || unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, flags | libc::FD_CLOEXEC) }
                    < 0
            {
                return Err("failed to set close-on-exec on state lock".into());
            }
        }
        // A previous owner may have been reaped immediately before this
        // process starts. Some Unix filesystems briefly retain the flock
        // after process exit; retry only WouldBlock/EAGAIN for a bounded
        // interval. A genuinely live second owner still holds the exclusive
        // lock and is rejected once the deadline expires.
        let deadline = std::time::Instant::now() + LOCK_RETRY_WINDOW;
        let mut attempts = 1u32;
        let last_error = loop {
            match fs2::FileExt::try_lock_exclusive(&file) {
                Ok(()) => break None,
                Err(error) if lock_is_contended(&error) => {
                    if std::time::Instant::now() >= deadline {
                        break Some(error);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    attempts = attempts.saturating_add(1);
                }
                Err(error) => break Some(error),
            }
        };
        if let Some(error) = last_error {
            return Err(format!(
                "state is already owned by another runtime (lock={}, errno={:?}, attempts={attempts})",
                path.display(),
                error.raw_os_error()
            ));
        }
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
    ensure_lock_distinct_from_state(state, &path)?;
    StateFileLock::acquire(&path)
}

/// Existing Preview v3 uses `state.with_extension("lock")`, which replaces the
/// extension rather than appending. Keep that path stable for compatibility.
#[doc(hidden)]
pub fn acquire_legacy_extension_lock(state: &Path) -> Result<StateFileLock, String> {
    let path = state.with_extension("lock");
    ensure_lock_distinct_from_state(state, &path)?;
    StateFileLock::acquire(&path)
}

#[doc(hidden)]
pub fn open_state_read(path: &Path) -> Result<File, String> {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        if !metadata.file_type().is_file() {
            return Err("refusing non-regular state file".into());
        }
        precheck_metadata(&metadata)?;
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let file = options.open(path).map_err(|e| e.to_string())?;
    if file_identity(&file)?.links != 1 {
        return Err("refusing hard-linked state file".into());
    }
    Ok(file)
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
        precheck_metadata(&metadata)?;
        let file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        if file_identity(&file)?.links != 1 {
            return Err("refusing state with hard-link aliases".into());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn precheck_metadata(metadata: &fs::Metadata) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;
    if metadata.nlink() != 1 {
        return Err("refusing hard-linked state or lock path".into());
    }
    Ok(())
}

#[cfg(windows)]
fn precheck_metadata(_metadata: &fs::Metadata) -> Result<(), String> {
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn precheck_metadata(_metadata: &fs::Metadata) -> Result<(), String> {
    Err("hard-link identity verification is unsupported on this platform".into())
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct WindowsFileIdentity {
    volume_serial: u32,
    index_high: u32,
    index_low: u32,
    links: u32,
}

#[cfg(windows)]
fn windows_file_identity(file: &File) -> Result<WindowsFileIdentity, String> {
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        GetFileInformationByHandle(
            std::os::windows::io::AsRawHandle::as_raw_handle(file),
            &mut info,
        )
    };
    if ok == 0 {
        return Err(format!(
            "GetFileInformationByHandle failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(WindowsFileIdentity {
        volume_serial: info.dwVolumeSerialNumber,
        index_high: info.nFileIndexHigh,
        index_low: info.nFileIndexLow,
        links: info.nNumberOfLinks,
    })
}

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    device: u64,
    inode: u64,
    links: u64,
}

#[cfg(unix)]
fn file_identity(file: &File) -> Result<FileIdentity, String> {
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    Ok(FileIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
        links: metadata.nlink(),
    })
}

#[cfg(windows)]
type FileIdentity = WindowsFileIdentity;

#[cfg(windows)]
fn file_identity(file: &File) -> Result<FileIdentity, String> {
    windows_file_identity(file)
}

fn verify_same_path_file(path: &Path, file: &File) -> Result<(), String> {
    let linked_file = OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let linked = file_identity(&linked_file)?;
    let opened = file_identity(file)?;
    if linked.links != 1 || linked.volume() != opened.volume() || linked.index() != opened.index() {
        return Err("state lock path changed after acquisition or has hard links".into());
    }
    Ok(())
}

/// Reject a lock path that is another name for the state file itself. This
/// closes the Windows case where truncating the lock destroyed the state
/// through the same file object.
pub fn ensure_lock_distinct_from_state(state: &Path, lock: &Path) -> Result<(), String> {
    let Ok(state_file) = File::open(state) else {
        return Ok(());
    };
    let Ok(lock_file) = File::open(lock) else {
        return Ok(());
    };
    let state_id = file_identity(&state_file)?;
    let lock_id = file_identity(&lock_file)?;
    if state_id.volume() == lock_id.volume() && state_id.index() == lock_id.index() {
        return Err("state and lock path identify the same file".into());
    }
    if state_id.links != 1 {
        return Err("refusing state with hard-link aliases".into());
    }
    Ok(())
}

trait IdentityParts {
    fn volume(&self) -> u64;
    fn index(&self) -> u64;
}

#[cfg(unix)]
impl IdentityParts for FileIdentity {
    fn volume(&self) -> u64 {
        self.device
    }
    fn index(&self) -> u64 {
        self.inode
    }
}

#[cfg(windows)]
impl IdentityParts for WindowsFileIdentity {
    fn volume(&self) -> u64 {
        self.volume_serial as u64
    }
    fn index(&self) -> u64 {
        ((self.index_high as u64) << 32) | self.index_low as u64
    }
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

    #[test]
    fn live_second_owner_is_rejected_after_bounded_retry() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("state.json.rill-adaptive.lock");
        let first = StateFileLock::acquire(&path).unwrap();
        let started = std::time::Instant::now();
        let error = match StateFileLock::acquire(&path) {
            Ok(_) => panic!("live second owner acquired the same lock"),
            Err(error) => error,
        };
        assert!(error.contains("already owned"), "{error}");
        assert!(started.elapsed() >= LOCK_RETRY_WINDOW - std::time::Duration::from_millis(100));
        drop(first);
        let second = StateFileLock::acquire(&path).unwrap();
        drop(second);
    }

    #[test]
    fn contention_retry_can_acquire_after_owner_releases() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("state.json.rill-adaptive.lock");
        let first = StateFileLock::acquire(&path).unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(80));
            drop(first);
        });
        let second = StateFileLock::acquire(&path).expect("retry should observe release");
        releaser.join().unwrap();
        drop(second);
    }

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
