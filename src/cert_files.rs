//! Atomic, owner-only delivery of a Pod's leaf certificate and
//! private key as files (fleetr-agent#71).
//!
//! [`crate::cert::PodCertPlanner`] decides when a Pod leaf must be
//! requested or renewed; the shell wiring (a follow-up) obtains the
//! leaf through the Pod CSR endpoint and hands the PEM bytes here.
//! Per `docs/pod-mtls.md` in fleetr-pki, delivery is files on a
//! tmpfs-backed mount only the Pod's containers can read: mode 0400,
//! refreshed by atomic rename so a reader never sees a half-written
//! file, with the key never on a persistent volume and deleted with
//! the Pod's runtime state. Mounting the tmpfs and requesting the
//! leaf are the shell's job; this module owns the file pair layout
//! under a per-Pod directory:
//!
//! ```text
//! <base>/<pod>/tls.crt
//! <base>/<pod>/tls.key
//! ```
//!
//! Each file is written to a temp file in the same directory,
//! fsynced, set to mode 0400, then renamed over the target; the
//! directory is fsynced after the renames, so a crash leaves the
//! old file or the new one, never a torn or renamed-but-empty one.
//! Both temp files are complete and fsynced before either rename,
//! so the pair swap is two back-to-back renames; a crash exactly
//! between them can still leave a new certificate beside an old
//! key (or the reverse). That mismatch is detectable by the reader
//! (the key will not match the certificate) and the next refresh
//! replaces both, but it is not eliminated: eliminating it would
//! need a directory-swap layout, which the file-pair contract in
//! `docs/pod-mtls.md` does not ask for.
//!
//! Temp files are created mode 0600 (umask can only remove bits)
//! and tightened to 0400 before the rename, so key material is
//! never group- or world-readable at any point, whatever the
//! process umask. On any error before the renames, temp files are
//! removed and the previous pair is untouched.

use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Certificate file name inside the per-Pod directory.
pub const CERT_FILE_NAME: &str = "tls.crt";
/// Private key file name inside the per-Pod directory.
pub const KEY_FILE_NAME: &str = "tls.key";

/// Owner-read-only mode for both delivered files (0400).
#[cfg(unix)]
const FILE_MODE: u32 = 0o400;
/// Mode temp files are created with before tightening to
/// [`FILE_MODE`]; umask can only remove bits from this.
#[cfg(unix)]
const TEMP_MODE: u32 = 0o600;

/// Why delivering or removing a Pod leaf file pair failed.
#[derive(Debug)]
pub enum CertFilesError {
    /// The Pod name is not a single path component, so joining it
    /// under the base directory could escape that directory.
    InvalidPodName(String),
    /// The certificate or key bytes were empty; delivering an
    /// empty file would replace a working pair with a broken one.
    EmptyInput(&'static str),
    /// Filesystem failure (create/write/fsync/rename/remove).
    Io(io::Error),
}

impl std::fmt::Display for CertFilesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CertFilesError::InvalidPodName(name) => {
                write!(f, "invalid Pod name for cert delivery: {name:?}")
            }
            CertFilesError::EmptyInput(which) => {
                write!(f, "refusing to deliver empty {which}")
            }
            CertFilesError::Io(e) => write!(f, "Pod cert file delivery I/O error: {e}"),
        }
    }
}

impl std::error::Error for CertFilesError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CertFilesError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for CertFilesError {
    fn from(e: io::Error) -> Self {
        CertFilesError::Io(e)
    }
}

/// The per-Pod directory under `base`, after validating that
/// `pod_name` is a single path component that cannot escape
/// `base`.
pub fn pod_cert_dir(base: &Path, pod_name: &str) -> Result<PathBuf, CertFilesError> {
    validate_pod_name(pod_name)?;
    Ok(base.join(pod_name))
}

/// Write `cert_pem` and `key_pem` as the Pod's `tls.crt` /
/// `tls.key` pair under `base`, creating the per-Pod directory if
/// needed, and return that directory. A refresh atomically
/// replaces both files (see module docs for the exact guarantee)
/// and leaves no temp files behind, including on error paths; on
/// failure before the renames the previous pair is untouched.
pub fn write_pod_leaf(
    base: &Path,
    pod_name: &str,
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<PathBuf, CertFilesError> {
    if cert_pem.is_empty() {
        return Err(CertFilesError::EmptyInput("certificate"));
    }
    if key_pem.is_empty() {
        return Err(CertFilesError::EmptyInput("private key"));
    }
    let dir = pod_cert_dir(base, pod_name)?;
    std::fs::create_dir_all(&dir)?;

    // Complete and fsync both temp files before renaming either,
    // so the swap itself is two renames with nothing left to fail
    // in between except the renames.
    let cert_tmp = temp_path(&dir, CERT_FILE_NAME);
    let key_tmp = temp_path(&dir, KEY_FILE_NAME);
    let staged = write_temp(&cert_tmp, cert_pem).and_then(|()| write_temp(&key_tmp, key_pem));
    if let Err(e) = staged {
        let _ = std::fs::remove_file(&cert_tmp);
        let _ = std::fs::remove_file(&key_tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&cert_tmp, dir.join(CERT_FILE_NAME)) {
        let _ = std::fs::remove_file(&cert_tmp);
        let _ = std::fs::remove_file(&key_tmp);
        return Err(e.into());
    }
    if let Err(e) = std::fs::rename(&key_tmp, dir.join(KEY_FILE_NAME)) {
        // The certificate is already swapped; removing the key
        // temp is all that is left. The next refresh replaces
        // both files, so the mismatch does not persist.
        let _ = std::fs::remove_file(&key_tmp);
        return Err(e.into());
    }
    sync_dir(&dir)?;
    Ok(dir)
}

/// Delete the Pod's `tls.crt` / `tls.key` pair under `base`,
/// including any temp files a crashed refresh left behind (they
/// may hold key material). Idempotent: a missing directory or
/// missing files are success, so Pod deletion can call this
/// unconditionally.
pub fn remove_pod_leaf(base: &Path, pod_name: &str) -> Result<(), CertFilesError> {
    let dir = pod_cert_dir(base, pod_name)?;
    let mut removed_any = false;
    for name in [CERT_FILE_NAME, KEY_FILE_NAME] {
        match std::fs::remove_file(dir.join(name)) {
            Ok(()) => removed_any = true,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    // Sweep temp residue from a crashed refresh; best effort, a
    // missing directory just means nothing was ever delivered.
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if is_temp_name(&name) && std::fs::remove_file(entry.path()).is_ok() {
                removed_any = true;
            }
        }
    }
    if removed_any {
        sync_dir(&dir)?;
    }
    Ok(())
}

/// A Pod name must be exactly one path component: non-empty, not
/// `.` or `..`, and free of separators and NUL, so joining it
/// under a base directory can never escape that directory.
fn validate_pod_name(pod_name: &str) -> Result<(), CertFilesError> {
    let invalid = pod_name.is_empty()
        || pod_name == "."
        || pod_name == ".."
        || pod_name.contains(['/', '\\', '\0']);
    if invalid {
        return Err(CertFilesError::InvalidPodName(pod_name.to_string()));
    }
    Ok(())
}

/// A unique temp path inside `dir` for target `name`: same
/// directory (rename atomicity), pid + counter so concurrent
/// writers do not collide, dot-prefixed so it is visibly not a
/// delivered file.
fn temp_path(dir: &Path, name: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{name}.tmp-{}-{n}", std::process::id()))
}

fn is_temp_name(name: &str) -> bool {
    [CERT_FILE_NAME, KEY_FILE_NAME]
        .iter()
        .any(|target| name.starts_with(&format!(".{target}.tmp-")))
}

/// Create `tmp` owner-only, write `bytes`, fsync, and tighten to
/// mode 0400, ready for rename over the target. The mode is set
/// explicitly on the open file, so the result is 0400 whatever
/// the process umask.
fn write_temp(tmp: &Path, bytes: &[u8]) -> Result<(), CertFilesError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(TEMP_MODE);
    }
    // create_new: the name is unique, so an existing file means a
    // collision or a planted symlink; fail instead of following it.
    let mut file = options.open(tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(FILE_MODE))?;
    }
    Ok(())
}

/// Fsync a directory so renames/removals inside it survive power
/// loss. Opening a directory works on Unix; where it does not,
/// the operations are still atomic, just not power-loss durable.
fn sync_dir(dir: &Path) -> Result<(), CertFilesError> {
    if let Ok(dir_file) = File::open(dir) {
        dir_file.sync_all()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "fleetr-agent-cert-files-{}-{name}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn file_names(&self, dir: &Path) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(dir)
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

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).unwrap().mode() & 0o7777
    }

    #[test]
    fn write_delivers_exact_contents_owner_only() {
        let scratch = Scratch::new("write");
        // A permissive umask must not widen the delivered files:
        // umask is process-wide, so restore it immediately after
        // the write (other tests only ever get more permissive
        // scratch files in the meantime, never stricter ones).
        #[cfg(unix)]
        let old_umask = unsafe { libc::umask(0) };
        let result = write_pod_leaf(&scratch.0, "web-0", b"CERT-PEM", b"KEY-PEM");
        #[cfg(unix)]
        unsafe {
            libc::umask(old_umask)
        };
        let dir = result.unwrap();

        assert_eq!(dir, scratch.0.join("web-0"));
        assert_eq!(
            std::fs::read(dir.join(CERT_FILE_NAME)).unwrap(),
            b"CERT-PEM"
        );
        assert_eq!(std::fs::read(dir.join(KEY_FILE_NAME)).unwrap(), b"KEY-PEM");
        #[cfg(unix)]
        {
            assert_eq!(mode_of(&dir.join(CERT_FILE_NAME)), 0o400);
            assert_eq!(mode_of(&dir.join(KEY_FILE_NAME)), 0o400);
        }
        assert_eq!(scratch.file_names(&dir), [CERT_FILE_NAME, KEY_FILE_NAME]);
    }

    #[test]
    fn refresh_replaces_both_files_without_temp_residue() {
        let scratch = Scratch::new("refresh");
        let dir = write_pod_leaf(&scratch.0, "web-0", b"CERT-1", b"KEY-1").unwrap();
        // The delivered files are mode 0400; a refresh must still
        // replace them (rename does not need write permission on
        // the target, only on the directory).
        let dir2 = write_pod_leaf(&scratch.0, "web-0", b"CERT-2-LONGER", b"KEY-2").unwrap();
        assert_eq!(dir, dir2);
        assert_eq!(
            std::fs::read(dir.join(CERT_FILE_NAME)).unwrap(),
            b"CERT-2-LONGER"
        );
        assert_eq!(std::fs::read(dir.join(KEY_FILE_NAME)).unwrap(), b"KEY-2");
        #[cfg(unix)]
        {
            assert_eq!(mode_of(&dir.join(CERT_FILE_NAME)), 0o400);
            assert_eq!(mode_of(&dir.join(KEY_FILE_NAME)), 0o400);
        }
        assert_eq!(scratch.file_names(&dir), [CERT_FILE_NAME, KEY_FILE_NAME]);
    }

    #[test]
    fn remove_deletes_pair_and_is_idempotent() {
        let scratch = Scratch::new("remove");
        // Removing before anything was delivered succeeds.
        remove_pod_leaf(&scratch.0, "web-0").unwrap();

        let dir = write_pod_leaf(&scratch.0, "web-0", b"CERT", b"KEY").unwrap();
        // Residue from a crashed refresh may hold key material;
        // remove must sweep it too.
        std::fs::write(dir.join(".tls.key.tmp-123-0"), b"KEY").unwrap();

        remove_pod_leaf(&scratch.0, "web-0").unwrap();
        assert_eq!(scratch.file_names(&dir), Vec::<String>::new());
        // A second remove succeeds.
        remove_pod_leaf(&scratch.0, "web-0").unwrap();
    }

    #[test]
    fn escaping_pod_names_are_refused_and_write_nothing() {
        let scratch = Scratch::new("escape");
        for name in ["", ".", "..", "../outside", "a/b", "a\\b", "/abs"] {
            assert!(
                matches!(
                    write_pod_leaf(&scratch.0, name, b"CERT", b"KEY"),
                    Err(CertFilesError::InvalidPodName(_))
                ),
                "{name:?} must be refused"
            );
            assert!(
                matches!(
                    remove_pod_leaf(&scratch.0, name),
                    Err(CertFilesError::InvalidPodName(_))
                ),
                "{name:?} must be refused"
            );
        }
        // Nothing was created inside the base, and the parent of
        // the base gained no "outside" directory.
        assert_eq!(scratch.file_names(&scratch.0), Vec::<String>::new());
        assert!(!scratch.0.parent().unwrap().join("outside").exists());
    }

    #[test]
    fn failed_refresh_leaves_no_temp_files_and_no_partial_pair() {
        let scratch = Scratch::new("error");
        // Block the certificate rename: tls.crt already exists as
        // a directory, so renaming a file over it fails.
        let dir = scratch.0.join("web-0");
        std::fs::create_dir_all(dir.join(CERT_FILE_NAME)).unwrap();

        assert!(matches!(
            write_pod_leaf(&scratch.0, "web-0", b"CERT", b"KEY"),
            Err(CertFilesError::Io(_))
        ));
        // Only the blocking directory remains: no temp residue,
        // and the key was not delivered without its certificate.
        assert_eq!(scratch.file_names(&dir), [CERT_FILE_NAME]);
    }

    #[test]
    fn empty_certificate_or_key_is_refused() {
        let scratch = Scratch::new("empty");
        assert!(matches!(
            write_pod_leaf(&scratch.0, "web-0", b"", b"KEY"),
            Err(CertFilesError::EmptyInput(_))
        ));
        assert!(matches!(
            write_pod_leaf(&scratch.0, "web-0", b"CERT", b""),
            Err(CertFilesError::EmptyInput(_))
        ));
        assert_eq!(scratch.file_names(&scratch.0), Vec::<String>::new());
    }
}
