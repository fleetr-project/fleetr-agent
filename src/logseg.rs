//! Per-container log segments: the store behind `ctl logs`.
//!
//! Each container gets a directory `<root>/<pod>/<container>/` holding
//! segment files named `<base offset, 20 digits>.seg`. A segment is a run of
//! records `[len: u32 LE][crc32: u32 LE][payload]`; a record's offset is its
//! sequence number in the container's stream. The writer starts a new segment
//! when the current one would exceed `Caps::segment_bytes`, and deletes the
//! oldest segments while the directory exceeds `Caps::total_bytes` (the
//! segment being written is never deleted).
//!
//! An incomplete record at the end of the newest segment is a torn write: the
//! reader stops there and the writer truncates it on open. A record whose CRC
//! does not match, or a short record in an older segment, is corruption and
//! is reported as [`LogError::Corrupt`].
//!
//! This is the agent's I/O shell, not a sans-IO core: it reads and writes files.

use crate::sync::{ContainerKey, ContainerRuntime, RuntimeError};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const HEADER: usize = 8;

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
    /// Test seam: when set, the next record write stores only this many bytes
    /// and fails, like ENOSPC in the middle of `write_all`.
    #[cfg(test)]
    fail_after: Option<usize>,
}

impl SegmentWriter {
    /// Open `dir` (created if missing), dropping a torn tail of the newest
    /// segment. Fails with `Corrupt` if a record of the newest segment other than
    /// its last has a bad CRC.
    pub fn open(dir: &Path, caps: Caps) -> Result<Self, LogError> {
        fs::create_dir_all(dir)?;
        let (base, path) = match segments(dir)?.pop() {
            Some(last) => last,
            None => (0, seg_path(dir, 0)),
        };
        let bytes = match fs::read(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            r => r?,
        };
        let (recs, valid) = parse(&bytes, &path, true)?;
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.set_len(valid)?;
        Ok(SegmentWriter {
            dir: dir.to_path_buf(),
            caps,
            file,
            size: valid,
            next: base + recs.len() as u64,
            #[cfg(test)]
            fail_after: None,
        })
    }

    /// Offset the next record will get.
    pub fn next_offset(&self) -> u64 {
        self.next
    }

    /// Append one record. Empty payloads are skipped: a zero-length record
    /// is indistinguishable from a zero-filled torn tail.
    // shortcut: no fsync, so a host crash can lose the newest records; add
    // one per tick if logs must survive power loss.
    pub fn append(&mut self, payload: &[u8]) -> Result<(), LogError> {
        if payload.is_empty() {
            return Ok(());
        }
        let len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "record over 4 GiB"))?;
        let rec = (HEADER + payload.len()) as u64;
        if self.size > 0 && self.size + rec > self.caps.segment_bytes {
            self.file = OpenOptions::new()
                .create_new(true)
                .append(true)
                .open(seg_path(&self.dir, self.next))?;
            self.size = 0;
        }
        let mut buf = Vec::with_capacity(rec as usize);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&crc32(payload).to_le_bytes());
        buf.extend_from_slice(payload);
        // One write per record, so a reader sees either a whole or a short record.
        if let Err(e) = self.write_record(&buf) {
            // write_all may have stored part of the record. Cut it off so the
            // next append does not bury it in the middle of the segment. If
            // the truncate fails too, the write error is still the one reported.
            // shortcut: if this truncate fails the writer is not poisoned, so the
            // next append can bury the partial bytes; poison it if that shows up.
            let _ = self.file.set_len(self.size);
            return Err(e.into());
        }
        self.size += rec;
        self.next += 1;
        self.enforce_total()
    }

    fn write_record(&mut self, buf: &[u8]) -> io::Result<()> {
        #[cfg(test)]
        if let Some(n) = self.fail_after.take() {
            self.file.write_all(&buf[..n.min(buf.len())])?;
            return Err(io::Error::other("injected short write"));
        }
        self.file.write_all(buf)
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

/// Parse whole records, returning them and the byte length they cover. Stops
/// at an incomplete or zero-length record (torn tail). In the `newest`
/// segment a CRC mismatch on the last record (the one ending at the end of
/// the file) is also a torn tail: without fsync a crash can persist the
/// length header but not the payload. A mismatch on a record followed by more
/// bytes, or in an older segment, is `Corrupt`.
// shortcut: a corrupted length field in the newest segment looks like a torn
// tail and the writer truncates the records after it; add a per-record magic
// or a trailing length if that matters.
fn parse(bytes: &[u8], path: &Path, newest: bool) -> Result<(Vec<Vec<u8>>, u64), LogError> {
    let mut pos = 0;
    let mut recs = Vec::new();
    while bytes.len() - pos >= HEADER {
        let len = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
        let end = pos + HEADER + len;
        if len == 0 || end > bytes.len() {
            break;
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

/// Segment logs for every container on this Node, fed from the runtime's
/// output streams.
#[derive(Debug)]
pub struct PodLogs {
    root: PathBuf,
    caps: Caps,
    // shortcut: writers of removed containers stay open until the agent
    // restarts; drop them when Pod deletion is wired to log cleanup.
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
        for name in [&key.pod, &key.container] {
            if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']) {
                return Err(LogError::BadName(name.clone()));
            }
        }
        Ok(self.root.join(&key.pod).join(&key.container))
    }

    /// Drain new output of every container the runtime lists into its
    /// segments, one record per non-empty chunk. Continues past failures and
    /// returns them. Call before applying `Stop` ops so final output is kept.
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
        self.writers.get_mut(key).unwrap().append(&out)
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
    fn failed_append_leaves_no_partial_record_after_rotation() {
        let d = tmp("failed-append-rot");
        let mut w = SegmentWriter::open(&d, BIG).unwrap();
        // Three 18-byte records fill segment 0 to 54 of 64 bytes.
        for i in 0..3 {
            w.append(&rec(i)).unwrap();
        }
        assert_eq!(segments(&d).unwrap().len(), 1);
        // The fourth does not fit, so it rotates to segment 3 and then fails mid-write.
        w.fail_after = Some(3);
        assert!(w.append(&rec(3)).is_err());
        assert_eq!(
            segments(&d).unwrap().len(),
            2,
            "the failing append must rotate"
        );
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
        // 18-byte records in 64-byte segments: 3 per segment.
        let bases: Vec<u64> = segments(&d).unwrap().iter().map(|s| s.0).collect();
        assert_eq!(bases, vec![0, 3, 6, 9]);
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
        // Segments of 54 bytes: only the newest two (15..18, 18..20) fit.
        assert_eq!(got, (15..20).map(|i| (i, rec(i))).collect::<Vec<_>>());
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
            container: "c".into(),
        };
        let spec = Container {
            name: "c".into(),
            image: "img".into(),
            ..Default::default()
        };
        rt.start(&k, &spec).unwrap();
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
                container: container.into(),
            };
            assert!(
                matches!(logs.dir(&k), Err(LogError::BadName(_))),
                "{pod:?}/{container:?}"
            );
        }
    }
}
