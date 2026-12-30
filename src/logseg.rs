//! Per-container log segments: the store behind `ctl logs`.
//!
//! Each container gets a directory `<root>/<pod>/<container>/` holding
//! segment files named `<base offset, 20 digits>.seg`. A segment is a run of
//! records `[0: u32][magic: u32][len: u32 LE][crc32: u32 LE][len ^ magic: u32 LE][payload]`;
//! a record's offset is its
//! sequence number in the container's stream. The writer starts a new segment
//! when the current one would exceed `Caps::segment_bytes`, and deletes the
//! oldest segments while the directory exceeds `Caps::total_bytes` (the
//! segment being written is never deleted).
//!
//! Appends are durable against host power loss only after
//! [`SegmentWriter::sync`]; [`PodLogs::pump`] syncs once per container per
//! batch, so records of a successful pump survive a host crash. An
//! incomplete record at the end of the newest segment is a torn write: the
//! reader stops there and the writer truncates it on open. A record whose CRC
//! does not match, or a short record in an older segment, is corruption and
//! is reported as [`LogError::Corrupt`]. The per-record magic (and the
//! `len ^ magic` check word, which a damaged length field breaks) makes a
//! damaged header corruption too, instead of a torn tail that would silently
//! truncate every record after it.
//!
//! Segments written before the magic existed hold legacy records
//! `[len: u32 LE][crc32: u32 LE][payload]` and stay readable. Framing is
//! detected per segment from its first word: empty payloads are never
//! written, so a legacy segment's first length is non-zero, while a new
//! segment starts with the zero sentinel word; the two cannot be confused.
//! The writer never mixes framings in one segment: appending to a legacy
//! segment rolls to a fresh segment first, so a legacy segment is only ever
//! read, never extended.
//!
//! This is the agent's I/O shell, not a sans-IO core: it reads and writes files.

use crate::sync::{ContainerKey, ContainerRuntime, RuntimeError};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Bytes in a new-framing record header (see the module docs).
const HEADER: usize = 20;
/// Bytes in a legacy record header: `[len: u32 LE][crc32: u32 LE]`.
const LEGACY_HEADER: usize = 8;
/// Per-record magic, stored as the second header word; the last header word
/// is `len ^ MAGIC`, so corrupting the length field breaks the check.
const MAGIC: u32 = 0x464C_4C47; // "FLLG"

#[derive(Debug)]
pub enum LogError {
    Io(io::Error),
    Corrupt {
        segment: PathBuf,
        pos: u64,
    },
    /// Two listed segments are not contiguous: the one before `found` ends at
    /// `expected`. Retention only deletes the oldest segments, so this means
    /// a segment file was missing from the directory listing.
    Gap {
        expected: u64,
        found: u64,
    },
    /// A Pod or container name that is not a safe single path component.
    BadName(String),
    Runtime(RuntimeError),
}

impl From<io::Error> for LogError {
    fn from(e: io::Error) -> Self {
        LogError::Io(e)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Caps {
    pub segment_bytes: u64,
    pub total_bytes: u64,
}

/// Appends records to one container's segment directory.
#[derive(Debug)]
pub struct SegmentWriter {
    dir: PathBuf,
    caps: Caps,
    file: File,
    size: u64,
    next: u64,
    /// Set when a partial record could not be truncated away: the segment
    /// tail is corrupt, so no later append may write after it. Reopening
    /// the writer truncates the torn tail and clears this.
    poisoned: bool,
    /// Appends (or a torn-tail truncation on open) to the current segment
    /// that no successful `sync` has covered yet.
    dirty: bool,
    /// Rotated-away segment files with appends no successful `sync` has
    /// covered yet; syncing only the current segment would leave the
    /// records written earlier in the same batch non-durable.
    pending_sync: Vec<File>,
    /// A segment file was created or deleted since the last successful
    /// `sync`, so the directory entry itself needs an fsync.
    dir_unsynced: bool,
    /// The current segment holds legacy-framing records. The first append
    /// rolls to a fresh segment instead of mixing framings in one file.
    legacy: bool,
    /// Test seam: when set, the next record write stores only this many bytes
    /// and fails, like ENOSPC in the middle of `write_all`.
    #[cfg(test)]
    fail_after: Option<usize>,
    /// Test seam: when set, the next truncate of a partial record fails.
    #[cfg(test)]
    fail_truncate: bool,
    /// Test seam: when set, the next `sync` fails without syncing.
    #[cfg(test)]
    fail_sync: bool,
    /// Test seam: successful segment-file fsyncs, so tests can prove a
    /// sync happened (durability itself is not observable without a crash).
    #[cfg(test)]
    file_syncs: usize,
    /// Test seam: successful directory fsyncs.
    #[cfg(test)]
    dir_syncs: usize,
}

impl SegmentWriter {
    /// Open `dir` (created if missing), dropping a torn tail of the newest
    /// segment. Fails with `Corrupt` if a record of the newest segment other than
    /// its last has a bad CRC.
    pub fn open(dir: &Path, caps: Caps) -> Result<Self, LogError> {
        let dir_existed = dir.is_dir();
        fs::create_dir_all(dir)?;
        let (base, path) = match segments(dir)?.pop() {
            Some(last) => last,
            None => (0, seg_path(dir, 0)),
        };
        let (bytes, file_existed) = match fs::read(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => (Vec::new(), false),
            r => (r?, true),
        };
        let (recs, valid) = parse(&bytes, &path, true)?;
        let legacy = is_legacy(&bytes[..valid as usize]);
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.set_len(valid)?;
        Ok(SegmentWriter {
            dir: dir.to_path_buf(),
            caps,
            file,
            size: valid,
            next: base + recs.len() as u64,
            poisoned: false,
            // A truncated torn tail is a write like any other: it is only
            // durable once a sync covers it.
            dirty: valid != bytes.len() as u64,
            pending_sync: Vec::new(),
            dir_unsynced: !dir_existed || !file_existed,
            legacy,
            #[cfg(test)]
            fail_after: None,
            #[cfg(test)]
            fail_truncate: false,
            #[cfg(test)]
            fail_sync: false,
            #[cfg(test)]
            file_syncs: 0,
            #[cfg(test)]
            dir_syncs: 0,
        })
    }

    /// Offset the next record will get.
    pub fn next_offset(&self) -> u64 {
        self.next
    }

    /// Append one record. Empty payloads are skipped: a zero-length record
    /// is indistinguishable from a zero-filled torn tail. The record is
    /// durable against host power loss only after [`SegmentWriter::sync`]
    /// succeeds; `PodLogs::pump` syncs once per container per batch rather
    /// than paying an fsync per record.
    pub fn append(&mut self, payload: &[u8]) -> Result<(), LogError> {
        if self.poisoned {
            return Err(io::Error::other(
                "segment writer poisoned: a partial record could not be truncated; reopen to recover",
            )
            .into());
        }
        if payload.is_empty() {
            return Ok(());
        }
        let len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "record over 4 GiB"))?;
        let rec = (HEADER + payload.len()) as u64;
        // A legacy segment is never extended with new-framing records.
        if self.size > 0 && (self.legacy || self.size + rec > self.caps.segment_bytes) {
            let new = OpenOptions::new()
                .create_new(true)
                .append(true)
                .open(seg_path(&self.dir, self.next))?;
            let old = std::mem::replace(&mut self.file, new);
            if self.dirty {
                self.pending_sync.push(old);
            }
            self.dirty = false;
            self.dir_unsynced = true;
            self.size = 0;
            self.legacy = false;
        }
        let mut buf = Vec::with_capacity(rec as usize);
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&crc32(payload).to_le_bytes());
        buf.extend_from_slice(&(len ^ MAGIC).to_le_bytes());
        buf.extend_from_slice(payload);
        // One write per record, so a reader sees either a whole or a short record.
        if let Err(e) = self.write_record(&buf) {
            // write_all may have stored part of the record. Cut it off so the
            // next append does not bury it in the middle of the segment. If
            // the truncate fails too, poison the writer so no later append
            // writes after the partial bytes; the write error is still the
            // one reported for this append.
            if self.truncate_partial().is_err() {
                self.poisoned = true;
            }
            return Err(e.into());
        }
        self.size += rec;
        self.next += 1;
        self.dirty = true;
        self.enforce_total()
    }

    /// Make every append so far durable against host power loss: fsync
    /// each rotated-away segment still holding unsynced appends, then the
    /// current segment, then the directory if a segment file was created
    /// or deleted since the last successful sync (so the directory entry
    /// itself is durable). On failure nothing is marked synced and no
    /// offset moves, so a later `sync` retries the whole batch and later
    /// appends still extend a gapless run.
    pub fn sync(&mut self) -> Result<(), LogError> {
        if self.poisoned {
            return Err(io::Error::other(
                "segment writer poisoned: a partial record could not be truncated; reopen to recover",
            )
            .into());
        }
        #[cfg(test)]
        if std::mem::take(&mut self.fail_sync) {
            return Err(io::Error::other("injected sync failure").into());
        }
        for f in &self.pending_sync {
            f.sync_all()?;
            #[cfg(test)]
            {
                self.file_syncs += 1;
            }
        }
        self.file.sync_all()?;
        #[cfg(test)]
        {
            self.file_syncs += 1;
        }
        if self.dir_unsynced {
            File::open(&self.dir)?.sync_all()?;
            #[cfg(test)]
            {
                self.dir_syncs += 1;
            }
        }
        self.pending_sync.clear();
        self.dirty = false;
        self.dir_unsynced = false;
        Ok(())
    }

    /// Whether appends exist that no successful `sync` has covered yet,
    /// including a batch whose sync (or a later append in it) failed.
    fn needs_sync(&self) -> bool {
        self.dirty || !self.pending_sync.is_empty() || self.dir_unsynced
    }

    fn write_record(&mut self, buf: &[u8]) -> io::Result<()> {
        #[cfg(test)]
        if let Some(n) = self.fail_after.take() {
            self.file.write_all(&buf[..n.min(buf.len())])?;
            return Err(io::Error::other("injected short write"));
        }
        self.file.write_all(buf)
    }

    /// Truncate the segment back to the last whole record after a failed
    /// write stored part of the next one.
    fn truncate_partial(&mut self) -> io::Result<()> {
        #[cfg(test)]
        if std::mem::take(&mut self.fail_truncate) {
            return Err(io::Error::other("injected truncate failure"));
        }
        self.file.set_len(self.size)
    }

    fn enforce_total(&mut self) -> Result<(), LogError> {
        let segs = segments(&self.dir)?;
        let mut sizes = Vec::with_capacity(segs.len());
        for (_, p) in &segs {
            sizes.push(fs::metadata(p)?.len());
        }
        let mut total: u64 = sizes.iter().sum();
        // The last segment is the one being written; never delete it.
        for ((_, p), len) in segs.iter().zip(&sizes).take(segs.len().saturating_sub(1)) {
            if total <= self.caps.total_bytes {
                break;
            }
            fs::remove_file(p)?;
            // The deletion is only durable once the directory is synced.
            self.dir_unsynced = true;
            total -= len;
        }
        Ok(())
    }
}

/// Read every record with offset `>= from`, oldest first, as
/// `(offset, payload)`. Offsets already deleted by retention are skipped, so
/// the first returned offset can be greater than `from`. Safe to call while a
/// writer appends: a record still being written is not returned yet.
///
/// The result is always a gapless run of offsets. A directory listing that
/// races with segment creation can miss an existing file (seen on ext4 under
/// load), which would show up as a hole between two listed segments; the
/// listing is then retried, and [`LogError::Gap`] is returned if it persists.
pub fn read_from(dir: &Path, from: u64) -> Result<Vec<(u64, Vec<u8>)>, LogError> {
    const ATTEMPTS: usize = 5;
    let mut last = None;
    for _ in 0..ATTEMPTS {
        match read_listing(&segments(dir)?, from) {
            Err(gap @ LogError::Gap { .. }) => last = Some(gap),
            r => return r,
        }
    }
    Err(last.expect("ATTEMPTS > 0"))
}

/// [`read_from`] over one directory listing, without retrying.
fn read_listing(segs: &[(u64, PathBuf)], from: u64) -> Result<Vec<(u64, Vec<u8>)>, LogError> {
    let mut out = Vec::new();
    // Offset the next read segment must start at, if a segment was read before it.
    let mut expect: Option<u64> = None;
    for (i, (base, path)) in segs.iter().enumerate() {
        let newer = segs.get(i + 1).map(|(b, _)| *b);
        if newer.is_some_and(|b| b <= from) {
            continue;
        }
        let bytes = match fs::read(path) {
            // Deleted by retention since we listed it, so everything read so
            // far is older still: drop it to keep the result gapless.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                out.clear();
                expect = None;
                continue;
            }
            r => r?,
        };
        if let Some(e) = expect.filter(|e| e != base) {
            return Err(LogError::Gap {
                expected: e,
                found: *base,
            });
        }
        let (recs, valid) = parse(&bytes, path, newer.is_none())?;
        // A newer segment existed when we listed, so this one was complete.
        if newer.is_some() && valid != bytes.len() as u64 {
            return Err(LogError::Corrupt {
                segment: path.clone(),
                pos: valid,
            });
        }
        expect = Some(base + recs.len() as u64);
        out.extend((*base..).zip(recs).filter(|(o, _)| *o >= from));
    }
    Ok(out)
}

/// Whether `bytes` (a whole segment, or its valid prefix) holds legacy
/// records. Detection is per segment from the first word: a legacy segment
/// starts with a non-zero length (empty payloads are never written), a new
/// segment with the zero sentinel word. An empty segment is neither; it is
/// reported as new framing, which is what the writer will put in it.
fn is_legacy(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && u32::from_le_bytes(bytes[..4].try_into().unwrap()) != 0
}

/// Parse whole records, returning them and the byte length they cover. Stops
/// at an incomplete record (torn tail). In the `newest` segment a CRC
/// mismatch on the last record (the one ending at the end of the file) is
/// also a torn tail: without fsync a crash can persist the header but not
/// the payload. A mismatch on a record followed by more bytes, or in an
/// older segment, is `Corrupt`.
///
/// In new framing a full header whose sentinel, magic, or `len ^ magic`
/// check word does not match is `Corrupt` in any segment, including the
/// newest: a torn write leaves either fewer bytes than a header or a whole
/// header whose payload is cut short, never a whole header with a bad
/// magic. A damaged length field breaks the check word, so it is
/// reported instead of truncating the records after it. Legacy framing has
/// no magic to check, so it keeps the old rule (a zero or oversized length
/// stops the parse); legacy segments are read-only and age out through
/// retention.
fn parse(bytes: &[u8], path: &Path, newest: bool) -> Result<(Vec<Vec<u8>>, u64), LogError> {
    if is_legacy(bytes) {
        return parse_legacy(bytes, path, newest);
    }
    let mut pos = 0;
    let mut recs = Vec::new();
    while bytes.len() - pos >= HEADER {
        let word =
            |off: usize| u32::from_le_bytes(bytes[pos + off..pos + off + 4].try_into().unwrap());
        let (sentinel, magic, len, crc, check) = (word(0), word(4), word(8), word(12), word(16));
        if sentinel != 0 || magic != MAGIC || check != len ^ MAGIC || len == 0 {
            return Err(LogError::Corrupt {
                segment: path.to_path_buf(),
                pos: pos as u64,
            });
        }
        let end = pos + HEADER + len as usize;
        if end > bytes.len() {
            break; // header whole, payload cut short: torn tail
        }
        let payload = &bytes[pos + HEADER..end];
        if crc32(payload) != crc {
            if newest && end == bytes.len() {
                break;
            }
            return Err(LogError::Corrupt {
                segment: path.to_path_buf(),
                pos: pos as u64,
            });
        }
        recs.push(payload.to_vec());
        pos = end;
    }
    Ok((recs, pos as u64))
}

/// [`parse`] for a legacy segment: `[len: u32 LE][crc32: u32 LE][payload]`
/// records, stopping at a zero or oversized length (torn tail).
fn parse_legacy(bytes: &[u8], path: &Path, newest: bool) -> Result<(Vec<Vec<u8>>, u64), LogError> {
    let mut pos = 0;
    let mut recs = Vec::new();
    while bytes.len() - pos >= LEGACY_HEADER {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        let end = pos + LEGACY_HEADER + len;
        if len == 0 || end > bytes.len() {
            break;
        }
        let payload = &bytes[pos + LEGACY_HEADER..end];
        if crc32(payload) != crc {
            if newest && end == bytes.len() {
                break;
            }
            return Err(LogError::Corrupt {
                segment: path.to_path_buf(),
                pos: pos as u64,
            });
        }
        recs.push(payload.to_vec());
        pos = end;
    }
    Ok((recs, pos as u64))
}

fn seg_path(dir: &Path, base: u64) -> PathBuf {
    dir.join(format!("{base:020}.seg"))
}

/// Segment files in `dir`, sorted by base offset.
fn segments(dir: &Path) -> Result<Vec<(u64, PathBuf)>, LogError> {
    let rd = match fs::read_dir(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        r => r?,
    };
    let mut segs = Vec::new();
    for entry in rd {
        let path = entry?.path();
        let base = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".seg"))
            .and_then(|n| n.parse::<u64>().ok());
        if let Some(base) = base {
            segs.push((base, path));
        }
    }
    segs.sort();
    Ok(segs)
}

/// CRC-32 (IEEE), bitwise.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Reject a Pod or container name that is not a safe single path component.
fn check_name(name: &str) -> Result<(), LogError> {
    if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']) {
        return Err(LogError::BadName(name.to_string()));
    }
    Ok(())
}

/// Segment logs for every container on this Node, fed from the runtime's
/// output streams.
#[derive(Debug)]
pub struct PodLogs {
    root: PathBuf,
    caps: Caps,
    writers: BTreeMap<ContainerKey, SegmentWriter>,
}

impl PodLogs {
    pub fn new(root: impl Into<PathBuf>, caps: Caps) -> Self {
        PodLogs {
            root: root.into(),
            caps,
            writers: BTreeMap::new(),
        }
    }

    /// `<root>/<pod>/<container>`, rejecting names that could escape `root`.
    pub fn dir(&self, key: &ContainerKey) -> Result<PathBuf, LogError> {
        check_name(&key.pod)?;
        check_name(&key.container)?;
        Ok(self.root.join(&key.pod).join(&key.container))
    }

    /// Remove every segment of `pod` and drop its writers, so a Pod later
    /// recreated under the same name starts a fresh stream at offset 0
    /// instead of appending through a writer whose directory is gone.
    /// Idempotent: a missing directory (never pumped, already removed, or
    /// partial state left by a crashed agent) is not an error.
    pub fn remove_pod(&mut self, pod: &str) -> Result<(), LogError> {
        check_name(pod)?;
        self.writers.retain(|key, _| key.pod != pod);
        match fs::remove_dir_all(self.root.join(pod)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            r => r.map_err(LogError::from),
        }
    }

    /// Remove the log directory of every Pod under the root that is not in
    /// `keep`, including directories left by a previous agent process (the
    /// writers map is empty after a restart, so the root is scanned).
    /// Continues past failures and returns them by Pod name. A missing root
    /// is not an error. Call only once the Pod's containers have stopped:
    /// a still-listed container would recreate its directory on the next
    /// [`PodLogs::pump`].
    pub fn reclaim_except(&mut self, keep: &BTreeSet<String>) -> Vec<(String, LogError)> {
        let mut failed = Vec::new();
        let entries = match fs::read_dir(&self.root) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return failed,
            Err(e) => return vec![(String::new(), LogError::from(e))],
            Ok(entries) => entries,
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    failed.push((String::new(), LogError::from(e)));
                    continue;
                }
            };
            // Only Pod directories are reclaimed; anything else under the
            // root is not ours to delete.
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let pod = entry.file_name().to_string_lossy().into_owned();
            if keep.contains(&pod) {
                continue;
            }
            if let Err(e) = self.remove_pod(&pod) {
                failed.push((pod, e));
            }
        }
        failed
    }

    /// Drain new output of every container the runtime lists into its
    /// segments, one record per non-empty chunk, then sync that container
    /// once: records of a container this pump reports no failure for are
    /// durable against host power loss, at a cost of one fsync per
    /// container per pump. Continues past failures and returns them. Call
    /// before applying `Stop` ops so final output is kept.
    pub fn pump(&mut self, rt: &mut impl ContainerRuntime) -> Vec<(ContainerKey, LogError)> {
        let mut failed = Vec::new();
        for c in rt.list() {
            if let Err(e) = self.pump_one(rt, &c.key) {
                failed.push((c.key, e));
            }
        }
        failed
    }

    fn pump_one(
        &mut self,
        rt: &mut impl ContainerRuntime,
        key: &ContainerKey,
    ) -> Result<(), LogError> {
        if !self.writers.contains_key(key) {
            let w = SegmentWriter::open(&self.dir(key)?, self.caps)?;
            self.writers.insert(key.clone(), w);
        }
        let out = rt.take_output(key).map_err(LogError::Runtime)?;
        // Append in bounded chunks: one record larger than a segment could
        // never be rotated out (the segment being written is never deleted),
        // so a container that spews more than `total_bytes` between pumps
        // would break the cap. Half a segment per record keeps every record
        // rotatable while still coalescing ordinary output.
        let chunk = (self.caps.segment_bytes / 2).max(1) as usize;
        let writer = self.writers.get_mut(key).unwrap();
        let mut appended = false;
        for part in out.chunks(chunk) {
            writer.append(part)?;
            appended = true;
        }
        // Sync once per batch, not per record. Also sync when this pump
        // appended nothing but an earlier batch is still unsynced (its
        // sync or a later append in it failed), so a successful pump
        // never leaves earlier records non-durable. A sync failure is
        // reported for this container like an append failure.
        if appended || writer.needs_sync() {
            writer.sync()?;
        }
        Ok(())
    }

    pub fn read(&self, key: &ContainerKey, from: u64) -> Result<Vec<(u64, Vec<u8>)>, LogError> {
        read_from(&self.dir(key)?, from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::fake::FakeRuntime;
    use fleetr_api::types::Container;

    /// A fresh, empty directory unique to this test.
    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fleetr-agent-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    const BIG: Caps = Caps {
        segment_bytes: 64,
        total_bytes: u64::MAX,
    };

    fn rec(i: u64) -> Vec<u8> {
        format!("record {i:03}").into_bytes()
    }

    #[test]
    fn failed_append_leaves_no_partial_record() {
        let d = tmp("failed-append");
        let mut w = SegmentWriter::open(
            &d,
            Caps {
                segment_bytes: 1 << 20,
                total_bytes: u64::MAX,
            },
        )
        .unwrap();
        w.append(&rec(0)).unwrap();
        w.fail_after = Some(5);
        assert!(matches!(w.append(&rec(1)), Err(LogError::Io(_))));
        assert_eq!(w.next_offset(), 1);
        w.append(&rec(1)).unwrap();
        w.append(&rec(2)).unwrap();
        let got = read_from(&d, 0).unwrap();
        let want: Vec<_> = (0..3).map(|i| (i, rec(i))).collect();
        assert_eq!(got, want);
        // A fresh writer sees the same stream.
        assert_eq!(SegmentWriter::open(&d, BIG).unwrap().next_offset(), 3);
    }

    #[test]
    fn failed_truncate_poisons_the_writer_until_reopen() {
        let d = tmp("failed-truncate");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        w.append(&rec(0)).unwrap();
        // Short write, and the truncate that would cut the partial record
        // off fails too: the writer must refuse every later append rather
        // than bury the partial bytes mid-segment.
        w.fail_after = Some(5);
        w.fail_truncate = true;
        assert!(matches!(w.append(&rec(1)), Err(LogError::Io(_))));
        assert_eq!(w.next_offset(), 1);
        let (_, seg) = segments(&d).unwrap().pop().unwrap();
        let before = fs::read(&seg).unwrap();
        assert!(matches!(w.append(&rec(1)), Err(LogError::Io(_))));
        assert_eq!(
            fs::read(&seg).unwrap(),
            before,
            "a poisoned append must not write anything"
        );
        assert_eq!(w.next_offset(), 1);
        drop(w);
        // Reopening truncates the torn tail and recovers the records
        // written before the failure; appends work again.
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        assert_eq!(w.next_offset(), 1);
        assert_eq!(read_from(&d, 0).unwrap(), vec![(0, rec(0))]);
        w.append(&rec(1)).unwrap();
        assert_eq!(read_from(&d, 0).unwrap(), vec![(0, rec(0)), (1, rec(1))]);
    }

    #[test]
    fn failed_append_leaves_no_partial_record_after_rotation() {
        let d = tmp("failed-append-rot");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        // Two 30-byte records fill segment 0 to 60 of 64 bytes.
        for i in 0..2 {
            w.append(&rec(i)).unwrap();
        }
        assert_eq!(segments(&d).unwrap().len(), 1);
        // The third does not fit, so it rotates to segment 2 and then fails mid-write.
        w.fail_after = Some(3);
        assert!(w.append(&rec(2)).is_err());
        assert_eq!(
            segments(&d).unwrap().len(),
            2,
            "the failing append must rotate"
        );
        w.append(&rec(2)).unwrap();
        w.append(&rec(3)).unwrap();
        w.append(&rec(4)).unwrap();
        let want: Vec<_> = (0..5).map(|i| (i, rec(i))).collect();
        assert_eq!(read_from(&d, 0).unwrap(), want);
        assert_eq!(SegmentWriter::open(&d, BIG).unwrap().next_offset(), 5);
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn rotation_keeps_offsets_and_survives_reopen() {
        let d = tmp("rotation");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        for i in 0..10 {
            w.append(&rec(i)).unwrap();
        }
        // 30-byte records in 64-byte segments: 2 per segment.
        let bases: Vec<u64> = segments(&d).unwrap().iter().map(|s| s.0).collect();
        assert_eq!(bases, vec![0, 2, 4, 6, 8]);
        let all: Vec<_> = (0..10).map(|i| (i, rec(i))).collect();
        assert_eq!(read_from(&d, 0).unwrap(), all);
        assert_eq!(read_from(&d, 5).unwrap(), all[5..]);
        assert_eq!(read_from(&d, 10).unwrap(), vec![]);

        drop(w);
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        assert_eq!(w.next_offset(), 10);
        w.append(&rec(10)).unwrap();
        assert_eq!(read_from(&d, 9).unwrap(), vec![(9, rec(9)), (10, rec(10))]);
    }

    #[test]
    fn retention_deletes_oldest_segments() {
        let d = tmp("retention");
        let caps = Caps {
            segment_bytes: 64,
            total_bytes: 128,
        };
        let mut w = SegmentWriter::open(&d, caps).unwrap();
        for i in 0..20 {
            w.append(&rec(i)).unwrap();
            let total: u64 = segments(&d)
                .unwrap()
                .iter()
                .map(|(_, p)| fs::metadata(p).unwrap().len())
                .sum();
            assert!(total <= caps.total_bytes, "total {total} after {i}");
        }
        let got = read_from(&d, 0).unwrap();
        // Segments of 60 bytes: only the newest two (16..18, 18..20) fit.
        assert_eq!(got, (16..20).map(|i| (i, rec(i))).collect::<Vec<_>>());
    }

    #[test]
    fn corruption_is_detected() {
        let d = tmp("corrupt");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        for i in 0..6 {
            w.append(&rec(i)).unwrap();
        }
        drop(w);
        let segs = segments(&d).unwrap();
        for (_, p) in &segs {
            let mut b = fs::read(p).unwrap();
            b[HEADER + 2] ^= 0x40; // first record's payload
            fs::write(p, b).unwrap();
        }
        assert!(matches!(
            read_from(&d, 0),
            Err(LogError::Corrupt { pos: 0, .. })
        ));
        // The newest segment is corrupt too, so the writer refuses to open.
        assert!(matches!(
            SegmentWriter::open(&d, BIG),
            Err(LogError::Corrupt { .. })
        ));
    }

    #[test]
    fn crc_mismatch_on_last_record_is_a_torn_tail() {
        let d = tmp("crc-tail");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        w.append(b"aaaa").unwrap();
        w.append(b"bbbb").unwrap();
        drop(w);
        let (_, p) = segments(&d).unwrap().pop().unwrap();
        let mut b = fs::read(&p).unwrap();
        let n = b.len();
        b[n - 4..].fill(0);
        fs::write(&p, b).unwrap();
        assert_eq!(read_from(&d, 0).unwrap(), vec![(0, b"aaaa".to_vec())]);
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        assert_eq!(w.next_offset(), 1);
        w.append(b"cccc").unwrap();
        assert_eq!(
            read_from(&d, 0).unwrap(),
            vec![(0, b"aaaa".to_vec()), (1, b"cccc".to_vec())]
        );
    }

    #[test]
    fn crc_mismatch_before_the_last_record_or_in_an_older_segment_is_corrupt() {
        // Mid-segment: the bad record is followed by another one.
        let d = tmp("crc-mid");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        w.append(b"aaaa").unwrap();
        w.append(b"bbbb").unwrap();
        drop(w);
        let (_, p) = segments(&d).unwrap().pop().unwrap();
        let mut b = fs::read(&p).unwrap();
        b[HEADER] ^= 1;
        fs::write(&p, b).unwrap();
        assert!(matches!(
            read_from(&d, 0),
            Err(LogError::Corrupt { pos: 0, .. })
        ));
        assert!(matches!(
            SegmentWriter::open(&d, BIG),
            Err(LogError::Corrupt { .. })
        ));
        // Older segment: its last record is bad, but a newer segment exists.
        let d = tmp("crc-old");
        let mut w = SegmentWriter::open(
            &d,
            Caps {
                segment_bytes: 20,
                total_bytes: 1 << 20,
            },
        )
        .unwrap();
        for i in 0..3 {
            w.append(&rec(i)).unwrap();
        }
        drop(w);
        let segs = segments(&d).unwrap();
        assert!(segs.len() > 1);
        let (_, first) = &segs[0];
        let mut b = fs::read(first).unwrap();
        let n = b.len();
        b[n - 1] ^= 1;
        fs::write(first, b).unwrap();
        assert!(matches!(read_from(&d, 0), Err(LogError::Corrupt { .. })));
    }

    #[test]
    fn short_record_in_an_older_segment_is_corruption() {
        let d = tmp("short-old");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        for i in 0..6 {
            w.append(&rec(i)).unwrap();
        }
        let (_, first) = &segments(&d).unwrap()[0];
        let len = fs::metadata(first).unwrap().len();
        OpenOptions::new()
            .write(true)
            .open(first)
            .unwrap()
            .set_len(len - 3)
            .unwrap();
        assert!(matches!(read_from(&d, 0), Err(LogError::Corrupt { .. })));
    }

    #[test]
    fn torn_tail_is_ignored_then_truncated() {
        for tail in [
            &b"\x0b\0\0\0\0\0\0\0rec"[..],
            &[0u8; 12][..],
            &b"\x05\0"[..],
        ] {
            let d = tmp("torn");
            let mut w = SegmentWriter::open(&d, BIG).unwrap();
            for i in 0..3 {
                w.append(&rec(i)).unwrap();
            }
            drop(w);
            let (_, p) = segments(&d).unwrap().pop().unwrap();
            OpenOptions::new()
                .append(true)
                .open(&p)
                .unwrap()
                .write_all(tail)
                .unwrap();
            let want: Vec<_> = (0..3).map(|i| (i, rec(i))).collect();
            assert_eq!(read_from(&d, 0).unwrap(), want, "tail {tail:?}");

            let mut w = SegmentWriter::open(&d, BIG).unwrap();
            assert_eq!(w.next_offset(), 3);
            w.append(&rec(3)).unwrap();
            let want: Vec<_> = (0..4).map(|i| (i, rec(i))).collect();
            assert_eq!(read_from(&d, 0).unwrap(), want, "tail {tail:?}");
        }
    }

    #[test]
    fn corrupted_length_or_magic_in_newest_segment_is_corrupt_not_a_torn_tail() {
        // Length field of a non-final record: oversized, so the old framing
        // stopped there and silently truncated every record after it.
        for (name, off, val) in [
            ("len-huge", 8usize, u32::MAX),
            ("len-zero", 8, 0),
            ("len-off-by-one", 8, 11),
            ("magic", 4, 0xDEAD_BEEF),
            ("sentinel", 0, 1),
        ] {
            let d = tmp(name);
            let mut w = SegmentWriter::open(
                &d,
                Caps {
                    segment_bytes: 1 << 20,
                    total_bytes: u64::MAX,
                },
            )
            .unwrap();
            for i in 0..3 {
                w.append(&rec(i)).unwrap();
            }
            drop(w);
            let (_, seg) = segments(&d).unwrap().pop().unwrap();
            let mut b = fs::read(&seg).unwrap();
            // Corrupt the first (non-final) record's header word at `off`.
            b[off..off + 4].copy_from_slice(&val.to_le_bytes());
            fs::write(&seg, b).unwrap();
            assert!(
                matches!(read_from(&d, 0), Err(LogError::Corrupt { pos: 0, .. })),
                "{name} must be corruption, not a torn tail"
            );
            assert!(
                matches!(SegmentWriter::open(&d, BIG), Err(LogError::Corrupt { .. })),
                "{name}: the writer must refuse to truncate past it"
            );
        }
        // A genuinely incomplete final record still truncates cleanly:
        // fewer bytes than a header, and a whole header with a cut payload.
        let d = tmp("torn-final");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        w.append(&rec(0)).unwrap();
        drop(w);
        let (_, seg) = segments(&d).unwrap().pop().unwrap();
        let whole = fs::read(&seg).unwrap();
        for cut in [whole.len() - 1, HEADER + 3, HEADER - 1, 5] {
            fs::write(&seg, &whole[..cut]).unwrap();
            assert_eq!(read_from(&d, 0).unwrap(), vec![], "cut {cut}");
            assert_eq!(SegmentWriter::open(&d, BIG).unwrap().next_offset(), 0);
        }
    }

    /// A hand-built legacy segment: `[len][crc][payload]` records.
    fn legacy_segment(payloads: &[&[u8]]) -> Vec<u8> {
        let mut b = Vec::new();
        for p in payloads {
            b.extend_from_slice(&(p.len() as u32).to_le_bytes());
            b.extend_from_slice(&crc32(p).to_le_bytes());
            b.extend_from_slice(p);
        }
        b
    }

    #[test]
    fn legacy_segment_reads_back_and_appending_rolls_to_a_new_segment() {
        let d = tmp("legacy");
        fs::create_dir_all(&d).unwrap();
        fs::write(seg_path(&d, 0), legacy_segment(&[b"old one", b"old two"])).unwrap();
        // Read back identically, with no new-framing record involved.
        assert_eq!(
            read_from(&d, 0).unwrap(),
            vec![(0, b"old one".to_vec()), (1, b"old two".to_vec())]
        );
        // The writer rolls to a fresh segment instead of mixing framings,
        // even though the legacy segment is far below the size cap.
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        assert_eq!(w.next_offset(), 2);
        w.append(&rec(2)).unwrap();
        w.append(&rec(3)).unwrap();
        let bases: Vec<u64> = segments(&d).unwrap().iter().map(|s| s.0).collect();
        assert_eq!(bases, vec![0, 2], "append must roll off the legacy segment");
        // The legacy segment is untouched and the stream reads back in
        // order with no gap, across the framing change.
        assert_eq!(
            fs::read(seg_path(&d, 0)).unwrap(),
            legacy_segment(&[b"old one", b"old two"])
        );
        assert_eq!(
            read_from(&d, 0).unwrap(),
            vec![
                (0, b"old one".to_vec()),
                (1, b"old two".to_vec()),
                (2, rec(2)),
                (3, rec(3)),
            ]
        );
        // Reopening now sees a new-framing newest segment and appends in
        // place (no further roll until the size cap).
        drop(w);
        let mut w = SegmentWriter::open(
            &d,
            Caps {
                segment_bytes: 1 << 20,
                total_bytes: u64::MAX,
            },
        )
        .unwrap();
        assert_eq!(w.next_offset(), 4);
        w.append(&rec(4)).unwrap();
        assert_eq!(segments(&d).unwrap().len(), 2);
        assert_eq!(read_from(&d, 4).unwrap(), vec![(4, rec(4))]);
    }

    #[test]
    fn legacy_torn_tail_is_truncated_and_still_rolls() {
        let d = tmp("legacy-torn");
        fs::create_dir_all(&d).unwrap();
        let mut b = legacy_segment(&[b"kept"]);
        b.extend_from_slice(&[9, 0, 0, 0, 1, 2]); // torn legacy record
        fs::write(seg_path(&d, 0), b).unwrap();
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        assert_eq!(w.next_offset(), 1);
        w.append(&rec(1)).unwrap();
        assert_eq!(
            read_from(&d, 0).unwrap(),
            vec![(0, b"kept".to_vec()), (1, rec(1))]
        );
        let bases: Vec<u64> = segments(&d).unwrap().iter().map(|s| s.0).collect();
        assert_eq!(bases, vec![0, 1]);
    }

    #[test]
    fn empty_append_is_skipped() {
        let d = tmp("empty");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        w.append(b"").unwrap();
        w.append(b"x").unwrap();
        assert_eq!(read_from(&d, 0).unwrap(), vec![(0, b"x".to_vec())]);
    }

    #[test]
    fn concurrent_reader_sees_a_gapless_prefix() {
        let d = tmp("concurrent");
        const N: u64 = 3000;
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        let writer = std::thread::spawn(move || {
            for i in 0..N {
                w.append(&rec(i)).unwrap();
            }
        });
        let mut next = 0;
        let mut polls = 0;
        while next < N {
            for (o, p) in read_from(&d, next).unwrap() {
                assert_eq!(o, next, "gap or reorder");
                assert_eq!(p, rec(o));
                next += 1;
            }
            polls += 1;
            assert!(polls < 10_000_000, "reader stuck at {next}");
        }
        writer.join().unwrap();
        assert_eq!(read_from(&d, N).unwrap(), vec![]);
    }

    #[test]
    fn a_listing_with_a_hole_is_a_gap() {
        let d = tmp("hole");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        for i in 0..9 {
            w.append(&rec(i)).unwrap();
        }
        let mut segs = segments(&d).unwrap();
        assert!(segs.len() >= 3, "{segs:?}");
        let full = read_listing(&segs, 0).unwrap();
        assert_eq!(
            full.iter().map(|(o, _)| *o).collect::<Vec<_>>(),
            (0..9).collect::<Vec<_>>()
        );
        let missing = segs.remove(1);
        let (b1, b2) = (missing.0, segs[1].0);
        assert!(matches!(
            read_listing(&segs, 0),
            Err(LogError::Gap { expected, found }) if expected == b1 && found == b2
        ));
        // The hole is still detected when reading starts inside the missing segment.
        assert!(matches!(read_listing(&segs, b1), Err(LogError::Gap { .. })));
        // A hole entirely before `from` does not matter.
        assert_eq!(
            read_listing(&segs, b2).unwrap(),
            read_listing(&segments(&d).unwrap(), b2).unwrap()
        );
        // A segment deleted after listing drops the older prefix instead of leaving a hole.
        let segs = segments(&d).unwrap();
        fs::remove_file(&segs[1].1).unwrap();
        let got = read_listing(&segs, 0).unwrap();
        assert_eq!(got.first().map(|(o, _)| *o), Some(segs[2].0));
        assert_eq!(got.len() as u64, 9 - segs[2].0);
    }

    #[test]
    fn pump_moves_runtime_output_into_segments() {
        let root = tmp("pump");
        let mut rt = FakeRuntime::default();
        let k = ContainerKey {
            pod: "p".into(),
            uid: String::new(),
            container: "c".into(),
        };
        let spec = Container {
            name: "c".into(),
            image: "img".into(),
            ..Default::default()
        };
        rt.start(&k, &spec, true).unwrap();
        let mut logs = PodLogs::new(&root, BIG);
        assert!(logs.pump(&mut rt).is_empty());
        rt.emit(&k, b"hello\n");
        assert!(logs.pump(&mut rt).is_empty());
        // Nothing new: no empty record is written.
        assert!(logs.pump(&mut rt).is_empty());
        assert_eq!(
            logs.read(&k, 0).unwrap(),
            vec![(0, b"started img\n".to_vec()), (1, b"hello\n".to_vec())]
        );
        assert!(root.join("p").join("c").is_dir());
    }

    #[test]
    fn unsafe_names_are_rejected() {
        let logs = PodLogs::new(tmp("names"), BIG);
        for (pod, container) in [
            ("..", "c"),
            ("p", "a/b"),
            ("", "c"),
            ("p", "."),
            ("p", "x\0"),
        ] {
            let k = ContainerKey {
                pod: pod.into(),
                uid: String::new(),
                container: container.into(),
            };
            assert!(
                matches!(logs.dir(&k), Err(LogError::BadName(_))),
                "{pod:?}/{container:?}"
            );
        }
    }

    fn started(rt: &mut FakeRuntime, pod: &str) -> ContainerKey {
        let k = ContainerKey {
            pod: pod.into(),
            uid: String::new(),
            container: "c".into(),
        };
        let spec = Container {
            name: "c".into(),
            image: "img".into(),
            ..Default::default()
        };
        rt.start(&k, &spec, true).unwrap();
        k
    }

    #[test]
    fn remove_pod_drops_writers_and_a_recreated_pod_starts_fresh() {
        let root = tmp("remove-pod");
        let mut rt = FakeRuntime::default();
        let k = started(&mut rt, "p");
        let mut logs = PodLogs::new(&root, BIG);
        rt.emit(&k, b"old\n");
        assert!(logs.pump(&mut rt).is_empty());
        assert!(root.join("p").is_dir());

        logs.remove_pod("p").unwrap();
        assert!(!root.join("p").exists(), "log directory must be removed");
        // Idempotent, including for a Pod that never had logs.
        logs.remove_pod("p").unwrap();
        logs.remove_pod("never-seen").unwrap();
        // A name that could escape the root is refused, not deleted.
        assert!(matches!(logs.remove_pod(".."), Err(LogError::BadName(_))));

        // The same Pod name recreated: the dropped writer must not append
        // into the removed directory; the stream restarts at offset 0 with
        // only the new output.
        rt.stop(&k).unwrap();
        let k = started(&mut rt, "p");
        rt.emit(&k, b"new\n");
        assert!(logs.pump(&mut rt).is_empty());
        // One drain is one record; the stream restarted at offset 0.
        assert_eq!(
            logs.read(&k, 0).unwrap(),
            vec![(0, b"started img\nnew\n".to_vec())]
        );
    }

    #[test]
    fn reclaim_except_removes_unkept_and_orphaned_pod_dirs() {
        let root = tmp("reclaim");
        let mut rt = FakeRuntime::default();
        let keep = started(&mut rt, "keep");
        let gone = started(&mut rt, "gone");
        {
            let mut logs = PodLogs::new(&root, BIG);
            assert!(logs.pump(&mut rt).is_empty());
            assert!(root.join("keep").is_dir() && root.join("gone").is_dir());
        }
        // Partial state from a crashed agent: an empty Pod directory and a
        // plain file that is not ours to delete.
        fs::create_dir_all(root.join("partial")).unwrap();
        fs::write(root.join("not-a-pod"), b"x").unwrap();

        // The deleted Pod's container has stopped; only its logs remain.
        rt.stop(&gone).unwrap();
        // A restarted agent has no writers; reclaim still finds the orphans
        // by scanning the root, keeps the listed Pod, and is idempotent.
        let mut logs = PodLogs::new(&root, BIG);
        let keep_set: BTreeSet<String> = ["keep".to_string()].into();
        assert!(logs.reclaim_except(&keep_set).is_empty());
        assert!(root.join("keep").is_dir());
        assert!(!root.join("gone").exists());
        assert!(!root.join("partial").exists());
        assert!(root.join("not-a-pod").is_file());
        assert!(logs.reclaim_except(&keep_set).is_empty());
        // The kept Pod's stream continues without duplicating old records.
        rt.emit(&keep, b"more\n");
        assert!(logs.pump(&mut rt).is_empty());
        assert!(!root.join("gone").exists(), "reclaim must not resurrect");
        assert_eq!(
            logs.read(&keep, 0).unwrap(),
            vec![(0, b"started img\n".to_vec()), (1, b"more\n".to_vec())]
        );

        // A missing root is not an error.
        let mut logs = PodLogs::new(tmp("reclaim-missing"), BIG);
        assert!(logs.reclaim_except(&BTreeSet::new()).is_empty());
    }

    #[test]
    fn pump_syncs_once_per_batch_and_reopen_sees_the_records() {
        let root = tmp("pump-sync");
        let mut rt = FakeRuntime::default();
        let k = started(&mut rt, "p");
        let mut logs = PodLogs::new(&root, BIG);
        assert!(logs.pump(&mut rt).is_empty());
        let w = logs.writers.get(&k).unwrap();
        // One batch: one segment fsync, plus the directory fsync for the
        // newly created segment file. A pump with nothing new syncs not
        // at all.
        assert_eq!((w.file_syncs, w.dir_syncs), (1, 1));
        assert!(!w.needs_sync());
        assert!(logs.pump(&mut rt).is_empty());
        let w = logs.writers.get(&k).unwrap();
        assert_eq!((w.file_syncs, w.dir_syncs), (1, 1));
        // A multi-chunk drain is still one sync for the batch.
        rt.emit(&k, &[b'x'; 100]);
        assert!(logs.pump(&mut rt).is_empty());
        let w = logs.writers.get(&k).unwrap();
        assert!(w.file_syncs >= 2 && !w.needs_sync(), "batch must be synced");
        // Records are readable from a freshly opened reader and writer on
        // the same directory, gapless from offset 0.
        let dir = logs.dir(&k).unwrap();
        let got = read_from(&dir, 0).unwrap();
        assert_eq!(got[0], (0, b"started img\n".to_vec()));
        for (i, (o, _)) in got.iter().enumerate() {
            assert_eq!(*o, i as u64, "offsets must be gapless");
        }
        assert_eq!(
            SegmentWriter::open(&dir, BIG).unwrap().next_offset(),
            got.len() as u64
        );
    }

    #[test]
    fn sync_failure_is_reported_and_a_later_pump_stays_gapless() {
        let root = tmp("pump-sync-fail");
        let mut rt = FakeRuntime::default();
        let p = started(&mut rt, "p");
        let q = started(&mut rt, "q");
        let mut logs = PodLogs::new(&root, BIG);
        assert!(logs.pump(&mut rt).is_empty());
        // The next sync of p fails; q must still be pumped.
        logs.writers.get_mut(&p).unwrap().fail_sync = true;
        rt.emit(&p, b"one\n");
        rt.emit(&q, b"other\n");
        let failed = logs.pump(&mut rt);
        assert_eq!(failed.len(), 1, "{failed:?}");
        assert_eq!(failed[0].0, p);
        assert!(matches!(failed[0].1, LogError::Io(_)));
        assert_eq!(
            logs.read(&q, 0).unwrap(),
            vec![(0, b"started img\n".to_vec()), (1, b"other\n".to_vec())]
        );
        // The failed sync moved no offset and left the batch marked
        // unsynced; even a pump with no new output retries it.
        assert!(logs.writers.get(&p).unwrap().needs_sync());
        let syncs = logs.writers.get(&p).unwrap().file_syncs;
        assert!(logs.pump(&mut rt).is_empty());
        let w = logs.writers.get(&p).unwrap();
        assert!(!w.needs_sync() && w.file_syncs > syncs);
        // A later successful pump appends after the unsynced batch,
        // producing a gapless run a fresh writer agrees with.
        rt.emit(&p, b"two\n");
        assert!(logs.pump(&mut rt).is_empty());
        let want = vec![
            (0, b"started img\n".to_vec()),
            (1, b"one\n".to_vec()),
            (2, b"two\n".to_vec()),
        ];
        assert_eq!(logs.read(&p, 0).unwrap(), want);
        let dir = logs.dir(&p).unwrap();
        assert_eq!(SegmentWriter::open(&dir, BIG).unwrap().next_offset(), 3);
    }

    #[test]
    fn rotation_during_a_pump_syncs_the_new_and_old_segments() {
        let root = tmp("pump-sync-rotation");
        let mut rt = FakeRuntime::default();
        let k = started(&mut rt, "p");
        let mut logs = PodLogs::new(&root, BIG);
        assert!(logs.pump(&mut rt).is_empty());
        let (files, dirs) = {
            let w = logs.writers.get(&k).unwrap();
            (w.file_syncs, w.dir_syncs)
        };
        // One drain that crosses at least one rotation boundary (64-byte
        // segments, 32-byte chunks).
        rt.emit(&k, &[b'y'; 200]);
        assert!(logs.pump(&mut rt).is_empty());
        let dir = logs.dir(&k).unwrap();
        assert!(segments(&dir).unwrap().len() > 1, "must have rotated");
        let w = logs.writers.get(&k).unwrap();
        // The new segment's directory entry was synced, and more than the
        // current segment file was synced: the rotated-away segment(s)
        // holding earlier records of this batch were synced too.
        assert!(w.dir_syncs > dirs, "new segment dir entry must be synced");
        assert!(
            w.file_syncs >= files + 2,
            "old and new segments must both be synced"
        );
        assert!(!w.needs_sync() && w.pending_sync.is_empty());
        // Reopening sees every record, gapless.
        let got = read_from(&dir, 0).unwrap();
        assert_eq!(got[0], (0, b"started img\n".to_vec()));
        let payload: Vec<u8> = got[1..].iter().flat_map(|(_, r)| r.clone()).collect();
        assert_eq!(payload, vec![b'y'; 200]);
        for (i, (o, _)) in got.iter().enumerate() {
            assert_eq!(*o, i as u64, "offsets must be gapless");
        }
        assert_eq!(
            SegmentWriter::open(&dir, BIG).unwrap().next_offset(),
            got.len() as u64
        );
    }

    #[test]
    fn pump_chunks_a_huge_drain_so_caps_hold() {
        let root = tmp("pump-caps");
        let caps = Caps {
            segment_bytes: 64,
            total_bytes: 128,
        };
        let mut rt = FakeRuntime::default();
        let k = started(&mut rt, "p");
        let mut logs = PodLogs::new(&root, caps);
        // One drain far larger than the total cap: as a single record it
        // could never be rotated out and the directory would exceed the cap.
        for round in 0..5 {
            rt.emit(&k, &vec![b'x'; 1_000]);
            assert!(logs.pump(&mut rt).is_empty());
            let dir = logs.dir(&k).unwrap();
            let total: u64 = segments(&dir)
                .unwrap()
                .iter()
                .map(|(_, p)| fs::metadata(p).unwrap().len())
                .sum();
            assert!(
                total <= caps.total_bytes,
                "total {total} over cap after round {round}"
            );
        }
        // What remains is the tail of the stream, readable and gapless.
        let got = logs.read(&k, 0).unwrap();
        assert!(!got.is_empty());
        for pair in got.windows(2) {
            assert_eq!(pair[1].0, pair[0].0 + 1, "offsets must be gapless");
        }
        assert!(got.iter().all(|(_, payload)| payload.len() <= 32));
    }
}
