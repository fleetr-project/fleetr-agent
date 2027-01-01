//! Durable file store for the migration dedupe snapshot
//! (fleetr-agent#65).
//!
//! [`MigrationExecutor`] is sans-IO: it serializes its completed-step
//! dedupe state to bytes
//! ([`MigrationExecutor::snapshot_completed_dedupe`]) and restores it
//! ([`MigrationExecutor::restore_completed_dedupe`]), but the bytes
//! have to live somewhere across an agent restart or dedupe restarts
//! empty and a re-delivered completed step re-executes. This module
//! is that somewhere: a single file holding exactly one snapshot.
//! The integration binary picks the path and the save cadence; this
//! crate owns the format, so the store lives next to it.
//!
//! Durability: [`DedupeSnapshotStore::save`] writes a temp file in
//! the same directory, fsyncs it, renames it over the target, then
//! fsyncs the directory (where the platform allows opening one), so
//! a crash leaves either the old snapshot or the new one, never a
//! torn mix. Rename within one directory is atomic on POSIX, which
//! is why the temp file is not in `$TMPDIR`.
//!
//! Corruption: [`DedupeSnapshotStore::load`] validates the bytes
//! through the real restore path before handing them back, so a
//! torn, truncated or oversized file surfaces as
//! [`DedupeStoreError::Corrupt`] — never a panic and never a
//! silently truncated restore. The caller logs it and starts with
//! empty dedupe. A corrupt file is left in place rather than
//! quarantined: the next successful save atomically replaces it, so
//! quarantine would only accumulate dead files for an operator to
//! clean up.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::migration::{DedupeSnapshotError, MigrationExecutor, MAX_DEDUPE_SNAPSHOT_BYTES};

/// Why saving or loading a dedupe snapshot failed.
#[derive(Debug)]
pub enum DedupeStoreError {
    /// Filesystem failure (create/write/fsync/rename/read).
    Io(io::Error),
    /// The stored bytes are not a valid dedupe snapshot. The caller
    /// should log this and start with empty dedupe; the file is
    /// left in place and the next save replaces it.
    Corrupt(DedupeSnapshotError),
}

impl std::fmt::Display for DedupeStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DedupeStoreError::Io(e) => write!(f, "dedupe snapshot store I/O error: {e}"),
            DedupeStoreError::Corrupt(e) => write!(f, "stored dedupe snapshot is corrupt: {e}"),
        }
    }
}

impl std::error::Error for DedupeStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DedupeStoreError::Io(e) => Some(e),
            DedupeStoreError::Corrupt(e) => Some(e),
        }
    }
}

impl From<io::Error> for DedupeStoreError {
    fn from(e: io::Error) -> Self {
        DedupeStoreError::Io(e)
    }
}

impl From<DedupeSnapshotError> for DedupeStoreError {
    fn from(e: DedupeSnapshotError) -> Self {
        DedupeStoreError::Corrupt(e)
    }
}

/// One snapshot file on disk. Cheap to construct; holds only the
/// path, so the shell can keep one around or build it per call.
#[derive(Debug, Clone)]
pub struct DedupeSnapshotStore {
    path: PathBuf,
}

impl DedupeSnapshotStore {
    /// Store the snapshot at `path`. The parent directory is
    /// created on [`save`](Self::save) if it does not exist yet.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The snapshot file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Persist `bytes` atomically and durably: temp file in the
    /// same directory, fsync, rename over the target, fsync the
    /// directory. The bytes are validated first, so a caller bug
    /// cannot replace a good snapshot with one `load` would reject.
    /// On failure the previous snapshot (if any) is untouched and
    /// no temp file is left behind.
    pub fn save(&self, bytes: &[u8]) -> Result<(), DedupeStoreError> {
        validate(bytes)?;
        let dir = parent_dir(&self.path);
        std::fs::create_dir_all(dir)?;
        let tmp = temp_path(&self.path);
        let result = write_and_rename(&tmp, &self.path, bytes, dir);
        if result.is_err() {
            // Best effort: a leftover temp file is harmless (the
            // next save uses a fresh name) but untidy.
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Load the stored snapshot, or `None` when no snapshot file
    /// exists yet (first boot). Bytes are validated through the
    /// restore path, so anything returned here restores cleanly; a
    /// corrupt file is [`DedupeStoreError::Corrupt`], left in place
    /// for the next save to replace.
    pub fn load(&self) -> Result<Option<Vec<u8>>, DedupeStoreError> {
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        // Read at most one byte past the bound: an oversized file
        // (corrupt or hostile) must not force a large allocation,
        // and the extra byte lets validation report TooLarge with
        // the true length class instead of a truncated parse.
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(MAX_DEDUPE_SNAPSHOT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_DEDUPE_SNAPSHOT_BYTES {
            // Report the file's real length when it is knowable.
            let len = file
                .metadata()
                .map(|m| m.len() as usize)
                .unwrap_or(bytes.len());
            return Err(DedupeSnapshotError::TooLarge { len }.into());
        }
        validate(&bytes)?;
        Ok(Some(bytes))
    }

    /// Snapshot `executor`'s dedupe state and save it; see
    /// [`save`](Self::save).
    pub fn save_executor(&self, executor: &MigrationExecutor) -> Result<(), DedupeStoreError> {
        self.save(&executor.snapshot_completed_dedupe())
    }

    /// Load the stored snapshot into `executor`. Returns `false`
    /// when no snapshot exists yet (executor untouched, dedupe
    /// starts empty) and `true` when one was restored. On a
    /// corrupt file the executor is untouched, so the caller can
    /// log the error and start empty.
    pub fn load_into(&self, executor: &mut MigrationExecutor) -> Result<bool, DedupeStoreError> {
        match self.load()? {
            None => Ok(false),
            Some(bytes) => {
                // `load` already validated through this same path,
                // so this cannot fail; map it anyway rather than
                // unwrapping.
                executor.restore_completed_dedupe(&bytes)?;
                Ok(true)
            }
        }
    }
}

/// Validate snapshot bytes through the real restore path (into a
/// scratch executor), so store validation can never drift from
/// what restore accepts.
fn validate(bytes: &[u8]) -> Result<(), DedupeSnapshotError> {
    MigrationExecutor::new().restore_completed_dedupe(bytes)
}

/// The directory a rename must stay inside: the path's parent, or
/// `.` for a bare file name.
fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

/// A unique temp path next to the target: same directory (rename
/// atomicity), pid + counter so concurrent savers in one process
/// and across processes do not collide.
fn temp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dedupe-snapshot".to_string());
    parent_dir(path).join(format!(".{name}.tmp-{}-{n}", std::process::id()))
}

fn write_and_rename(
    tmp: &Path,
    target: &Path,
    bytes: &[u8],
    dir: &Path,
) -> Result<(), DedupeStoreError> {
    {
        // create_new: the name is unique, so an existing file means
        // a collision or a planted symlink; fail instead of
        // following it.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(tmp, target)?;
    // Fsync the directory so the rename itself survives power
    // loss. Opening a directory works on Unix; where it does not,
    // the rename is still atomic, just not power-loss durable.
    if let Ok(dir_file) = File::open(dir) {
        dir_file.sync_all()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::migration::{Disposition, EventKind, MigrationCommand, MigrationStep, Report};

    /// A unique scratch directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "fleetr-agent-dedupe-store-{}-{name}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn store(&self) -> DedupeSnapshotStore {
            DedupeSnapshotStore::new(self.0.join("dedupe.snapshot"))
        }

        fn file_names(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn executor_with_completed_fence() -> MigrationExecutor {
        let mut ex = MigrationExecutor::new();
        let out = ex.handle_command(
            MigrationCommand::new("m1", "web", MigrationStep::FenceSource),
            0,
        );
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        let out = ex.report("web", Report::WriterStopped, 1);
        assert_eq!(out.events.len(), 1);
        assert_eq!(out.events[0].kind, EventKind::SourceFenced);
        ex
    }

    #[test]
    fn save_load_round_trip_restores_dedupe_after_restart() {
        let scratch = Scratch::new("round-trip");
        let store = scratch.store();
        let ex = executor_with_completed_fence();
        store.save_executor(&ex).unwrap();

        // Simulated restart: a fresh executor that only sees the
        // file must dedupe the re-delivered completed step.
        let mut restarted = MigrationExecutor::new();
        assert!(store.load_into(&mut restarted).unwrap());
        let out = restarted.handle_command(
            MigrationCommand::new("m1", "web", MigrationStep::FenceSource),
            10,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty(), "completed step must not re-execute");
        assert_eq!(out.events.len(), 1);
        assert_eq!(out.events[0].kind, EventKind::SourceFenced);

        // The raw bytes round-trip too.
        assert_eq!(store.load().unwrap(), Some(ex.snapshot_completed_dedupe()));
    }

    #[test]
    fn missing_file_loads_as_none_and_leaves_executor_untouched() {
        let scratch = Scratch::new("missing");
        let store = scratch.store();
        assert_eq!(store.load().unwrap(), None);
        let mut ex = MigrationExecutor::new();
        assert!(!store.load_into(&mut ex).unwrap());
        assert_eq!(ex.completed_dedupe_len(), 0);
    }

    #[test]
    fn corrupt_or_truncated_file_errors_without_panicking() {
        let scratch = Scratch::new("corrupt");
        let store = scratch.store();
        let valid = executor_with_completed_fence().snapshot_completed_dedupe();

        for (name, bytes) in [
            ("empty", Vec::new()),
            ("garbage", b"not a snapshot at all".to_vec()),
            ("truncated", valid[..valid.len() - 1].to_vec()),
            ("oversized", vec![0u8; MAX_DEDUPE_SNAPSHOT_BYTES + 1]),
        ] {
            std::fs::write(store.path(), &bytes).unwrap();
            match store.load() {
                Err(DedupeStoreError::Corrupt(_)) => {}
                other => panic!("{name}: expected Corrupt, got {other:?}"),
            }
            // load_into must not partially apply anything.
            let mut ex = MigrationExecutor::new();
            assert!(matches!(
                store.load_into(&mut ex),
                Err(DedupeStoreError::Corrupt(_))
            ));
            assert_eq!(ex.completed_dedupe_len(), 0, "{name}");
            // Documented policy: the corrupt file is left in place.
            assert!(store.path().exists(), "{name}");
        }

        // The next save atomically replaces the corrupt file.
        store.save(&valid).unwrap();
        assert_eq!(store.load().unwrap(), Some(valid));
    }

    #[test]
    fn second_save_replaces_first_without_leftover_temp_files() {
        let scratch = Scratch::new("replace");
        let store = scratch.store();
        let empty = MigrationExecutor::new().snapshot_completed_dedupe();
        store.save(&empty).unwrap();
        assert_eq!(store.load().unwrap(), Some(empty));

        let fuller = executor_with_completed_fence().snapshot_completed_dedupe();
        store.save(&fuller).unwrap();
        assert_eq!(store.load().unwrap(), Some(fuller));
        assert_eq!(scratch.file_names(), ["dedupe.snapshot"]);
    }

    #[test]
    fn save_rejects_invalid_bytes_and_keeps_previous_snapshot() {
        let scratch = Scratch::new("reject");
        let store = scratch.store();
        let valid = executor_with_completed_fence().snapshot_completed_dedupe();
        store.save(&valid).unwrap();

        assert!(matches!(
            store.save(b"garbage"),
            Err(DedupeStoreError::Corrupt(_))
        ));
        assert_eq!(store.load().unwrap(), Some(valid));
        assert_eq!(scratch.file_names(), ["dedupe.snapshot"]);
    }

    #[test]
    fn save_creates_parent_directory() {
        let scratch = Scratch::new("parent");
        let store = DedupeSnapshotStore::new(scratch.0.join("state").join("dedupe.snapshot"));
        let valid = MigrationExecutor::new().snapshot_completed_dedupe();
        store.save(&valid).unwrap();
        assert_eq!(store.load().unwrap(), Some(valid));
    }
}
