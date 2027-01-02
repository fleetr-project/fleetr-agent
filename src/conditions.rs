//! Node conditions (disk error, memory pressure) for evacuation risk
//! scoring (fleetr-agent#25, follow-up to fleetr-ctrl#35).
//!
//! [`ConditionMonitor`] is sans-IO: the caller feeds it explicit
//! [`Observation`]s with its own clock (`now_ms`) and reads back the
//! latched [`NodeConditions`]. The only host access is behind the
//! [`HostSampler`] trait; [`ProcHostSampler`] is the thin real adapter.
//!
//! # Latch and hysteresis rules
//!
//! - **Disk error latches immediately**: one observation carrying a disk
//!   error sets the condition, with `since_ms` at the error's timestamp.
//!   A `statvfs` sample whose free space or free inodes are at or below
//!   the configured permille thresholds counts as such an error at the
//!   sample time, so a filling disk raises the condition before writes
//!   start failing (fleetr-agent#39).
//! - **Unknown disk is neither full nor healthy**: a failed `statvfs`
//!   (or a sample with no usable totals) never latches the condition
//!   and never clears a latched one; it restarts the healthy window,
//!   like unknown memory.
//! - **Memory pressure must be sustained**: the pressure signal has to
//!   stay on continuously for `memory_latch_ms` before it latches, so a
//!   transient single-sample spike never becomes a condition.
//! - **Clearing needs a full healthy window**: a latched condition
//!   clears only after the signal stays healthy continuously for
//!   `clear_window_ms`; one unhealthy (or unknown, for memory) sample
//!   restarts that window, so the condition does not flap.
//! - **Unknown memory is neither pressure nor healthy**: a missing
//!   sample breaks both the sustained-pressure run and the healthy
//!   window, because neither can be proven across a data gap.
//!
//! # Reporting (fleetr-agent#27)
//!
//! [`ConditionPublisher`] samples the host, feeds the monitor, and
//! hands the caller a `fleetr_api::types::NodeConditionsReport` to
//! write into `NodeStatus.conditions` when one is due: the first
//! report, any latched-condition change, and otherwise one
//! heartbeat per [`CONDITIONS_PUBLISH_INTERVAL_MS`]. The caller
//! marks the report published only after the status write lands,
//! so a failed write is retried on the next tick instead of being
//! forgotten. The controller maps `is_some()` onto `fleetr-ctrl`'s
//! `NodeRiskInput::{disk_error, memory_pressure}` and treats a
//! stale `reported_at_ms` as unknown, never as healthy -- which is
//! why a tick whose memory sample is absent and which has nothing
//! latched publishes nothing: a fresh all-`None` report would
//! claim a healthy memory nobody sampled.
//!
//! # Default thresholds: measured sweep (fleetr-agent#81)
//!
//! The [`ConditionConfig`] defaults (memory 900 permille sustained
//! 30 s, disk full at 50 permille free space/inodes, clear after
//! 60 s healthy) were guesses; they are now backed by the
//! deterministic sweep in this module's tests
//! (`default_thresholds_sweep_zero_false_latches_bounded_delay`
//! and `threshold_sweep_grid_around_the_defaults`, seeded, 1 s
//! ticks, no wall clock). Traces: 16 healthy hours (memory
//! baseline 650-750 permille with 860-960 permille spikes lasting
//! 5-19 s; disk free 80-140 permille dipping to 55-65), one
//! sustained trace (memory 950 permille and disk 30 permille free
//! from t=60 s), one flapping trace (920/880 permille every
//! 10 s), and one flap-clear trace (latched, then 50 s healthy /
//! 35 s pressured cycles). Measured, one field varied at a time:
//!
//! | config | false mem latches | false disk latches | mem delay | disk delay | flap latches | flap clears |
//! |---|---|---|---|---|---|---|
//! | default | 0 | 0 | 30 s | 0 s | 0 | 0 |
//! | memory 850 permille | 0 | 0 | 30 s | 0 s | 1 | 0 |
//! | memory 950 permille | 0 | 0 | 30 s | 0 s | 0 | 0 |
//! | latch 10 s | 78 | 0 | 10 s | 0 s | 0 | 0 |
//! | latch 60 s | 0 | 0 | 60 s | 0 s | 0 | 0 |
//! | disk free 25 permille | 0 | 0 | 30 s | never | 0 | 0 |
//! | disk free 100 permille | 0 | 16 | 30 s | 0 s | 0 | 0 |
//! | clear 30 s | 0 | 0 | 30 s | 0 s | 0 | 6 |
//! | clear 120 s | 0 | 0 | 30 s | 0 s | 0 | 0 |
//!
//! So on these traces the defaults produce zero false latches
//! and bounded detection delay, and no default was tuned: most
//! neighbouring values are worse on at least one trace (a 10 s
//! latch false-latches on healthy spikes, 850 permille reads
//! flapping as sustained pressure, 100 permille disk-free
//! false-latches on healthy dips, 25 permille misses a disk at
//! 30 permille free, a 30 s clear window flaps), and the rest
//! (950 permille, a 120 s clear window) merely tie the defaults
//! on these traces. The sweep varies free space only; the inode
//! threshold shares the same comparison but was not swept.
//! Hypothesis:
//! this still says nothing about real workloads, whose spike
//! heights and durations are unknown. Verify there by replaying
//! recorded `/proc/meminfo` and `statvfs` samples from real
//! nodes through [`ConditionMonitor`] and counting latches that
//! no evacuation should have followed; tune from that, not from
//! intuition.

use fleetr_api::types::NodeConditionsReport;
use std::path::PathBuf;

/// Thresholds and windows for [`ConditionMonitor`]. All durations are
/// milliseconds on the caller's clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditionConfig {
    /// Memory counts as pressured when `used / total` reaches this
    /// many permille (900 = 90% used). Clamped to at most 1000; `0`
    /// counts every usage sample, even 0 bytes used, as pressure.
    pub memory_pressure_permille: u32,
    /// The disk counts as full when free space (`f_bavail / f_blocks`)
    /// is at or below this many permille (50 = 5% free). Clamped to
    /// at most 1000; `0` counts only a completely full filesystem.
    pub disk_free_space_permille: u32,
    /// The disk counts as full when free inodes (`f_favail / f_files`)
    /// are at or below this many permille. Same clamping as
    /// `disk_free_space_permille`. A filesystem reporting zero total
    /// inodes (some overlay/tmpfs setups) makes this dimension
    /// unknown, not full.
    pub disk_free_inode_permille: u32,
    /// How long memory pressure must hold continuously before it
    /// latches. `0` latches on the first pressured sample.
    pub memory_latch_ms: u64,
    /// How long a signal must stay healthy continuously before a
    /// latched condition clears. `0` clears on the first healthy
    /// sample.
    pub clear_window_ms: u64,
}

impl Default for ConditionConfig {
    fn default() -> Self {
        // 90% memory used, sustained 30 s, clears after 60 s
        // healthy; disk full at 5% free space or 5% free inodes.
        // Backed by the measured sweep in the module docs
        // (fleetr-agent#81); still a hypothesis for real
        // workloads, verified by replaying recorded samples.
        Self {
            memory_pressure_permille: 900,
            disk_free_space_permille: 50,
            disk_free_inode_permille: 50,
            memory_latch_ms: 30_000,
            clear_window_ms: 60_000,
        }
    }
}

/// One memory reading: bytes used out of bytes total. `total_bytes`
/// of 0 is treated as unknown, never as full or empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySample {
    pub used_bytes: u64,
    pub total_bytes: u64,
}

/// How the memory signal reaches the monitor: a usage reading the
/// monitor compares against the configured threshold, or a pressure
/// flag a sampler already derived (e.g. from PSI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySignal {
    Usage(MemorySample),
    Pressure(bool),
}

/// One `statvfs` reading of the sampled filesystem: blocks and
/// inodes available to unprivileged users (`f_bavail`, `f_favail`)
/// out of their totals (`f_blocks`, `f_files`). A total of 0 makes
/// that dimension unknown, never full or empty; both totals 0
/// makes the whole sample unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSample {
    pub available_blocks: u64,
    pub total_blocks: u64,
    pub available_inodes: u64,
    pub total_inodes: u64,
}

/// How the disk signal reaches the monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskSignal {
    /// The disk behaved and no sample was taken (error-event-only
    /// samplers): a healthy observation.
    Healthy,
    /// A disk error seen since the previous observation (a failed
    /// volume write, a failed stat) at this timestamp. A future
    /// timestamp is clamped to `now_ms`.
    Error(u64),
    /// A free-space/inode reading the monitor compares against the
    /// configured thresholds; at or below either threshold it is a
    /// disk error at `now_ms`.
    Usage(DiskSample),
    /// The disk could not be sampled this tick (e.g. `statvfs`
    /// failed): neither full nor healthy, so it can neither latch
    /// nor clear the condition.
    Unknown,
}

/// One explicit observation fed to [`ConditionMonitor::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    pub now_ms: u64,
    pub disk: DiskSignal,
    /// `None` when memory could not be sampled this tick.
    pub memory: Option<MemorySignal>,
}

/// A latched condition and when the underlying signal first turned
/// bad (for disk: the error time; for memory: the start of the
/// sustained-pressure run that latched).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Condition {
    pub since_ms: u64,
}

/// The agent-local condition set. `disk_error()` /
/// `memory_pressure()` are the booleans `fleetr-ctrl`'s
/// `NodeRiskInput` consumes; the `since_ms` values are for reporting
/// and debugging.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeConditions {
    pub disk_error: Option<Condition>,
    pub memory_pressure: Option<Condition>,
}

impl NodeConditions {
    pub fn disk_error(&self) -> bool {
        self.disk_error.is_some()
    }

    pub fn memory_pressure(&self) -> bool {
        self.memory_pressure.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Signal {
    Bad,
    Healthy,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Clear,
    /// Bad signal seen but not yet sustained for the latch window.
    Pending {
        since_ms: u64,
    },
    Latched {
        since_ms: u64,
        /// Start of the current continuous healthy run, if any.
        healthy_since_ms: Option<u64>,
    },
}

impl State {
    fn condition(&self) -> Option<Condition> {
        match self {
            State::Latched { since_ms, .. } => Some(Condition {
                since_ms: *since_ms,
            }),
            _ => None,
        }
    }
}

/// Advance one condition. `bad_since_ms` is when the current bad
/// signal began as far as the observation knows (disk error time, or
/// `now_ms` for memory); a pending run keeps its earliest start.
fn advance(
    state: State,
    signal: Signal,
    now_ms: u64,
    bad_since_ms: u64,
    latch_ms: u64,
    clear_window_ms: u64,
) -> State {
    match (state, signal) {
        (State::Clear, Signal::Bad) | (State::Pending { .. }, Signal::Bad) => {
            let since_ms = match state {
                State::Pending { since_ms } => since_ms.min(bad_since_ms),
                _ => bad_since_ms,
            };
            if now_ms.saturating_sub(since_ms) >= latch_ms {
                State::Latched {
                    since_ms,
                    healthy_since_ms: None,
                }
            } else {
                State::Pending { since_ms }
            }
        }
        // A healthy or unknown sample breaks a not-yet-latched run:
        // sustained pressure cannot be proven across it.
        (State::Pending { .. }, _) => State::Clear,
        (State::Clear, _) => State::Clear,
        (State::Latched { since_ms, .. }, Signal::Bad) => State::Latched {
            since_ms,
            healthy_since_ms: None,
        },
        (
            State::Latched {
                since_ms,
                healthy_since_ms,
            },
            Signal::Healthy,
        ) => {
            let healthy_since_ms = healthy_since_ms.unwrap_or(now_ms).min(now_ms);
            if now_ms.saturating_sub(healthy_since_ms) >= clear_window_ms {
                State::Clear
            } else {
                State::Latched {
                    since_ms,
                    healthy_since_ms: Some(healthy_since_ms),
                }
            }
        }
        // Unknown cannot prove the healthy window; restart it.
        (State::Latched { since_ms, .. }, Signal::Unknown) => State::Latched {
            since_ms,
            healthy_since_ms: None,
        },
    }
}

/// Sans-IO Node condition monitor. Feed one [`Observation`] per tick.
#[derive(Debug, Clone)]
pub struct ConditionMonitor {
    config: ConditionConfig,
    disk: State,
    memory: State,
    /// Latest effective observation time; a backwards clock is
    /// clamped to this so it can never move a window start earlier.
    last_now_ms: u64,
}

impl ConditionMonitor {
    pub fn new(mut config: ConditionConfig) -> Self {
        config.memory_pressure_permille = config.memory_pressure_permille.min(1000);
        config.disk_free_space_permille = config.disk_free_space_permille.min(1000);
        config.disk_free_inode_permille = config.disk_free_inode_permille.min(1000);
        Self {
            config,
            disk: State::Clear,
            memory: State::Clear,
            last_now_ms: 0,
        }
    }

    /// The currently latched conditions, without a new observation.
    pub fn conditions(&self) -> NodeConditions {
        NodeConditions {
            disk_error: self.disk.condition(),
            memory_pressure: self.memory.condition(),
        }
    }

    /// Fold one observation in and return the latched conditions.
    /// A non-monotonic `now_ms` never panics and never advances a
    /// window: the effective observation time is clamped to the
    /// latest time seen so far, so a backwards sample cannot move
    /// a pending run's or healthy window's start earlier.
    pub fn observe(&mut self, obs: Observation) -> NodeConditions {
        let now_ms = obs.now_ms.max(self.last_now_ms);
        self.last_now_ms = now_ms;
        let (disk_signal, disk_since) = match obs.disk {
            DiskSignal::Error(at_ms) => (Signal::Bad, at_ms.min(now_ms)),
            DiskSignal::Healthy => (Signal::Healthy, now_ms),
            DiskSignal::Unknown => (Signal::Unknown, now_ms),
            DiskSignal::Usage(sample) => match disk_sample_full(
                sample,
                self.config.disk_free_space_permille,
                self.config.disk_free_inode_permille,
            ) {
                // At/below a free threshold is a disk error at the
                // sample time, so the latch/clear hysteresis below
                // applies unchanged.
                Some(true) => (Signal::Bad, now_ms),
                Some(false) => (Signal::Healthy, now_ms),
                None => (Signal::Unknown, now_ms),
            },
        };
        // Disk errors latch immediately (latch window 0).
        self.disk = advance(
            self.disk,
            disk_signal,
            now_ms,
            disk_since,
            0,
            self.config.clear_window_ms,
        );

        let memory_signal = match obs.memory {
            None => Signal::Unknown,
            Some(MemorySignal::Pressure(true)) => Signal::Bad,
            Some(MemorySignal::Pressure(false)) => Signal::Healthy,
            Some(MemorySignal::Usage(sample)) => {
                if sample.total_bytes == 0 {
                    Signal::Unknown
                } else if u128::from(sample.used_bytes) * 1000
                    >= u128::from(self.config.memory_pressure_permille)
                        * u128::from(sample.total_bytes)
                {
                    Signal::Bad
                } else {
                    Signal::Healthy
                }
            }
        };
        self.memory = advance(
            self.memory,
            memory_signal,
            now_ms,
            now_ms,
            self.config.memory_latch_ms,
            self.config.clear_window_ms,
        );

        self.conditions()
    }
}

/// Pure disk-full decision for one [`DiskSample`]: `Some(true)`
/// when free space or free inodes are at or below their permille
/// threshold, `Some(false)` when at least one dimension is known
/// and neither known dimension is at/below threshold, and `None`
/// (unknown) when both totals are zero. A single zero total makes
/// only that dimension unknown -- e.g. an overlay filesystem
/// reporting zero total inodes still gets its free space judged.
fn disk_sample_full(
    sample: DiskSample,
    free_space_permille: u32,
    free_inode_permille: u32,
) -> Option<bool> {
    let dimension_full = |available: u64, total: u64, threshold_permille: u32| -> Option<bool> {
        (total > 0).then(|| {
            u128::from(available) * 1000 <= u128::from(threshold_permille) * u128::from(total)
        })
    };
    let space = dimension_full(
        sample.available_blocks,
        sample.total_blocks,
        free_space_permille,
    );
    let inodes = dimension_full(
        sample.available_inodes,
        sample.total_inodes,
        free_inode_permille,
    );
    match (space, inodes) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), _) | (_, Some(false)) => Some(false),
        (None, None) => None,
    }
}

/// Host-side sampling behind a trait, so tests inject observations
/// and never touch a real `/proc` or disk.
pub trait HostSampler {
    /// Sample the host at `now_ms`. Sampling failures are reported as
    /// absent signals in the observation, never as fabricated values.
    fn sample(&mut self, now_ms: u64) -> Observation;
}

/// Real sampler: memory from `/proc/meminfo`, disk free
/// space/inodes from `statvfs` on the configured path (default
/// `/`), plus disk errors recorded by the caller when a volume
/// write/stat fails. A `statvfs` failure is an absent signal
/// ([`DiskSignal::Unknown`]), never a fabricated healthy or full
/// reading.
#[derive(Debug, Clone)]
pub struct ProcHostSampler {
    meminfo_path: PathBuf,
    disk_path: PathBuf,
    pending_disk_error_ms: Option<u64>,
}

impl Default for ProcHostSampler {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcHostSampler {
    pub fn new() -> Self {
        Self::with_paths("/proc/meminfo".into(), "/".into())
    }

    pub fn with_meminfo_path(meminfo_path: PathBuf) -> Self {
        Self::with_paths(meminfo_path, "/".into())
    }

    /// Sample the filesystem at `disk_path` instead of `/` (tests
    /// point this at a temp directory).
    pub fn with_disk_path(disk_path: PathBuf) -> Self {
        Self::with_paths("/proc/meminfo".into(), disk_path)
    }

    pub fn with_paths(meminfo_path: PathBuf, disk_path: PathBuf) -> Self {
        Self {
            meminfo_path,
            disk_path,
            pending_disk_error_ms: None,
        }
    }

    /// Record a disk error the caller hit (volume write/stat
    /// failure) at `at_ms`. The next [`HostSampler::sample`] carries
    /// it once; if the disk keeps failing, the caller notes each
    /// failure, which also keeps the condition from clearing.
    pub fn note_disk_error(&mut self, at_ms: u64) {
        self.pending_disk_error_ms = Some(match self.pending_disk_error_ms {
            Some(prev) => prev.min(at_ms),
            None => at_ms,
        });
    }
}

impl HostSampler for ProcHostSampler {
    fn sample(&mut self, now_ms: u64) -> Observation {
        let memory = std::fs::read_to_string(&self.meminfo_path)
            .ok()
            .and_then(|text| parse_meminfo(&text))
            .map(MemorySignal::Usage);
        // A noted error is carried once and wins over the sample;
        // the next tick samples again, so a still-full disk keeps
        // the condition latched through the usage signal.
        let disk = match self.pending_disk_error_ms.take() {
            Some(at_ms) => DiskSignal::Error(at_ms),
            None => match statvfs_disk_sample(&self.disk_path) {
                Some(sample) => DiskSignal::Usage(sample),
                None => DiskSignal::Unknown,
            },
        };
        Observation {
            now_ms,
            disk,
            memory,
        }
    }
}

/// `statvfs` the filesystem at `path`. `None` on any failure
/// (missing path, interior NUL, non-Unix platform): the caller
/// reports that as an absent signal, not a reading.
#[cfg(unix)]
fn statvfs_disk_sample(path: &std::path::Path) -> Option<DiskSample> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c_path` is a valid NUL-terminated string for the
    // call, and `stat` is a zeroed out-parameter `statvfs` fully
    // writes on success; on failure we read nothing from it.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    // Field widths differ by platform (u64 on Linux, u32 on
    // macOS); widen with a cast.
    Some(DiskSample {
        available_blocks: stat.f_bavail as u64,
        total_blocks: stat.f_blocks as u64,
        available_inodes: stat.f_favail as u64,
        total_inodes: stat.f_files as u64,
    })
}

#[cfg(not(unix))]
fn statvfs_disk_sample(_path: &std::path::Path) -> Option<DiskSample> {
    None
}

/// How often the agent re-publishes an unchanged conditions
/// report. The tick runs every 200 ms by default; rewriting the
/// Node status five times a second per agent just to advance
/// `reported_at_ms` would churn revisions and audit for nothing.
/// 1 s matches the service-activity heartbeat, and a latched
/// change publishes on the next tick regardless, so the
/// controller's staleness bound only has to clear this interval
/// plus a tick, not the latch windows.
pub const CONDITIONS_PUBLISH_INTERVAL_MS: u64 = 1_000;

/// Samples the host, feeds a [`ConditionMonitor`], and decides
/// when a [`NodeConditionsReport`] is due for the Node status
/// write (fleetr-agent#27). Sans-IO apart from the sampler: the
/// caller supplies the clock and performs the write.
///
/// A report is due on the first tick, whenever the latched set
/// changes against the last published report (a condition latching
/// or clearing publishes on the next tick, not up to a heartbeat
/// later), and otherwise once per
/// [`CONDITIONS_PUBLISH_INTERVAL_MS`]. Call
/// [`Self::mark_published`] only after the write lands; until
/// then the same change stays due, so a failed status write is
/// retried next tick and never kills the agent loop.
///
/// A tick whose memory or disk sample is absent and which has
/// nothing latched returns `None` even when a report would be
/// due: the report would claim a healthy host nobody sampled, so
/// the published report is left to go stale (unknown) instead. A
/// latched condition still publishes on such a tick -- the latch
/// is a fact the monitor holds, not a fresh health claim.
#[derive(Debug, Clone)]
pub struct ConditionPublisher<S: HostSampler> {
    sampler: S,
    monitor: ConditionMonitor,
    /// `(reported_at_ms, conditions)` of the last report the
    /// caller confirmed written.
    last_published: Option<(u64, NodeConditions)>,
    /// Latest tick time; a backwards clock is clamped to this so
    /// `reported_at_ms` never moves backwards.
    last_now_ms: u64,
}

impl<S: HostSampler> ConditionPublisher<S> {
    pub fn new(sampler: S, config: ConditionConfig) -> Self {
        Self {
            sampler,
            monitor: ConditionMonitor::new(config),
            last_published: None,
            last_now_ms: 0,
        }
    }

    /// The sampler, e.g. to note a disk error the caller hit
    /// ([`ProcHostSampler::note_disk_error`]).
    pub fn sampler_mut(&mut self) -> &mut S {
        &mut self.sampler
    }

    /// The currently latched conditions, without sampling.
    pub fn conditions(&self) -> NodeConditions {
        self.monitor.conditions()
    }

    /// Sample the host at `now_ms`, fold the observation into the
    /// monitor, and return the report to write into
    /// `NodeStatus.conditions` if one is due (see the type docs).
    pub fn tick(&mut self, now_ms: u64) -> Option<NodeConditionsReport> {
        let now_ms = now_ms.max(self.last_now_ms);
        self.last_now_ms = now_ms;
        let obs = self.sampler.sample(now_ms);
        // A zero-total usage sample is unknown to the monitor, so
        // it does not count as sampled here either.
        let memory_sampled = match obs.memory {
            Some(MemorySignal::Pressure(_)) => true,
            Some(MemorySignal::Usage(sample)) => sample.total_bytes > 0,
            None => false,
        };
        // A usage sample with no usable totals is unknown to the
        // monitor, so it does not count as sampled here either.
        let disk_sampled = match obs.disk {
            DiskSignal::Unknown => false,
            DiskSignal::Usage(sample) => disk_sample_full(
                sample,
                self.monitor.config.disk_free_space_permille,
                self.monitor.config.disk_free_inode_permille,
            )
            .is_some(),
            DiskSignal::Healthy | DiskSignal::Error(_) => true,
        };
        let conditions = self.monitor.observe(obs);
        if (!memory_sampled || !disk_sampled)
            && !conditions.disk_error()
            && !conditions.memory_pressure()
        {
            // Nothing latched and a signal unknown: publishing
            // would fabricate a healthy report. Stay silent and
            // let any earlier report go stale.
            return None;
        }
        let due = match self.last_published {
            None => true,
            Some((published_at_ms, published)) => {
                conditions != published
                    || now_ms >= published_at_ms.saturating_add(CONDITIONS_PUBLISH_INTERVAL_MS)
            }
        };
        due.then_some(NodeConditionsReport {
            reported_at_ms: now_ms,
            disk_error_since_ms: conditions.disk_error.map(|c| c.since_ms),
            memory_pressure_since_ms: conditions.memory_pressure.map(|c| c.since_ms),
        })
    }

    /// Record that `report` was written to the Node status. Only
    /// call this after the write lands; a report that is never
    /// marked stays due and is retried on the next tick.
    pub fn mark_published(&mut self, report: &NodeConditionsReport) {
        self.last_published = Some((
            report.reported_at_ms,
            NodeConditions {
                disk_error: report
                    .disk_error_since_ms
                    .map(|since_ms| Condition { since_ms }),
                memory_pressure: report
                    .memory_pressure_since_ms
                    .map(|since_ms| Condition { since_ms }),
            },
        ));
    }
}

/// Parse `/proc/meminfo` contents into a usage sample:
/// `used = MemTotal - MemAvailable`. Returns `None` when either
/// field is missing or unparsable, or when `MemAvailable` exceeds
/// `MemTotal` (inconsistent reading), so a changed format degrades
/// to "unknown" instead of a fabricated reading.
pub fn parse_meminfo(text: &str) -> Option<MemorySample> {
    let field_kib = |name: &str| -> Option<u64> {
        text.lines().find_map(|line| {
            let rest = line.strip_prefix(name)?.strip_prefix(':')?;
            rest.split_whitespace().next()?.parse::<u64>().ok()
        })
    };
    let total_kib = field_kib("MemTotal")?;
    let available_kib = field_kib("MemAvailable")?;
    if available_kib > total_kib {
        return None;
    }
    let to_bytes = |kib: u64| u64::try_from(u128::from(kib) * 1024).unwrap_or(u64::MAX);
    Some(MemorySample {
        used_bytes: to_bytes(total_kib.saturating_sub(available_kib)),
        total_bytes: to_bytes(total_kib),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ConditionConfig {
        ConditionConfig {
            memory_pressure_permille: 900,
            disk_free_space_permille: 50,
            disk_free_inode_permille: 50,
            memory_latch_ms: 30_000,
            clear_window_ms: 60_000,
        }
    }

    fn pressured(now_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk: DiskSignal::Healthy,
            memory: Some(MemorySignal::Usage(MemorySample {
                used_bytes: 950,
                total_bytes: 1000,
            })),
        }
    }

    fn healthy(now_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk: DiskSignal::Healthy,
            memory: Some(MemorySignal::Usage(MemorySample {
                used_bytes: 500,
                total_bytes: 1000,
            })),
        }
    }

    fn disk_error(now_ms: u64, at_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk: DiskSignal::Error(at_ms),
            memory: Some(MemorySignal::Pressure(false)),
        }
    }

    #[test]
    fn transient_single_sample_pressure_does_not_latch() {
        let mut m = ConditionMonitor::new(config());
        assert!(!m.observe(pressured(0)).memory_pressure());
        assert!(!m.observe(healthy(1_000)).memory_pressure());
        // A later spike starts a fresh run; the earlier sample must
        // not count toward the latch window.
        assert!(!m.observe(pressured(40_000)).memory_pressure());
        assert!(!m.observe(pressured(69_999)).memory_pressure());
        assert!(m.observe(pressured(70_000)).memory_pressure());
    }

    #[test]
    fn sustained_pressure_latches_at_the_window_boundary() {
        let mut m = ConditionMonitor::new(config());
        assert!(!m.observe(pressured(10_000)).memory_pressure());
        assert!(!m.observe(pressured(39_999)).memory_pressure());
        let c = m.observe(pressured(40_000));
        assert!(c.memory_pressure());
        // since_ms is the start of the sustained run, not the latch tick.
        assert_eq!(c.memory_pressure.unwrap().since_ms, 10_000);
    }

    #[test]
    fn clearing_requires_the_full_healthy_window() {
        let mut m = ConditionMonitor::new(config());
        m.observe(pressured(0));
        assert!(m.observe(pressured(30_000)).memory_pressure());
        // Healthy, but not for the full window yet.
        assert!(m.observe(healthy(31_000)).memory_pressure());
        assert!(m.observe(healthy(90_999)).memory_pressure());
        assert!(!m.observe(healthy(91_000)).memory_pressure());
    }

    #[test]
    fn unhealthy_sample_restarts_the_clearing_window() {
        let mut m = ConditionMonitor::new(config());
        m.observe(pressured(0));
        assert!(m.observe(pressured(30_000)).memory_pressure());
        assert!(m.observe(healthy(31_000)).memory_pressure());
        // Flap back to pressured: the healthy run is discarded.
        assert!(m.observe(pressured(80_000)).memory_pressure());
        assert!(m.observe(healthy(81_000)).memory_pressure());
        // 60 s after the first healthy sample is not enough anymore.
        assert!(m.observe(healthy(91_000)).memory_pressure());
        assert!(!m.observe(healthy(141_000)).memory_pressure());
    }

    #[test]
    fn disk_error_latches_immediately_and_clears_per_window() {
        let mut m = ConditionMonitor::new(config());
        let c = m.observe(disk_error(5_000, 4_500));
        assert!(c.disk_error());
        assert_eq!(c.disk_error.unwrap().since_ms, 4_500);
        // Healthy samples clear only after the full window.
        assert!(m.observe(healthy(6_000)).disk_error());
        assert!(m.observe(healthy(65_999)).disk_error());
        assert!(!m.observe(healthy(66_000)).disk_error());
    }

    #[test]
    fn repeated_disk_error_keeps_original_since_and_blocks_clearing() {
        let mut m = ConditionMonitor::new(config());
        assert!(m.observe(disk_error(0, 0)).disk_error());
        assert!(m.observe(healthy(1_000)).disk_error());
        let c = m.observe(disk_error(50_000, 50_000));
        assert_eq!(c.disk_error.unwrap().since_ms, 0);
        assert!(m.observe(healthy(51_000)).disk_error());
        assert!(m.observe(healthy(61_000)).disk_error());
        assert!(!m.observe(healthy(111_000)).disk_error());
    }

    #[test]
    fn unknown_memory_breaks_pending_and_clearing_runs() {
        let unknown = |now_ms| Observation {
            now_ms,
            disk: DiskSignal::Healthy,
            memory: None,
        };
        let mut m = ConditionMonitor::new(config());
        m.observe(pressured(0));
        m.observe(unknown(20_000));
        // The pre-gap run does not count: latch needs 30 s from here.
        assert!(!m.observe(pressured(21_000)).memory_pressure());
        assert!(m.observe(pressured(51_000)).memory_pressure());
        // Unknown also restarts the healthy window.
        assert!(m.observe(healthy(52_000)).memory_pressure());
        assert!(m.observe(unknown(100_000)).memory_pressure());
        assert!(m.observe(healthy(101_000)).memory_pressure());
        assert!(m.observe(healthy(112_000)).memory_pressure());
        assert!(!m.observe(healthy(161_000)).memory_pressure());
    }

    #[test]
    fn threshold_boundary_and_degenerate_samples() {
        let mut cfg = config();
        cfg.memory_latch_ms = 0;
        let usage = |used, total| Observation {
            now_ms: 0,
            disk: DiskSignal::Healthy,
            memory: Some(MemorySignal::Usage(MemorySample {
                used_bytes: used,
                total_bytes: total,
            })),
        };
        // Exactly 90% is pressure; just below is not.
        let mut m = ConditionMonitor::new(cfg);
        assert!(m.observe(usage(900, 1000)).memory_pressure());
        let mut m = ConditionMonitor::new(cfg);
        assert!(!m.observe(usage(899, 1000)).memory_pressure());
        // total = 0 is unknown, not full: no latch even with latch 0.
        let mut m = ConditionMonitor::new(cfg);
        assert!(!m.observe(usage(10, 0)).memory_pressure());
        // used > total (inconsistent sampler) still reads as pressure
        // and cannot overflow the comparison.
        let mut m = ConditionMonitor::new(cfg);
        assert!(m.observe(usage(u64::MAX, 1)).memory_pressure());
    }

    #[test]
    fn pressure_flag_signal_and_non_monotonic_clock() {
        let flag = |now_ms, on| Observation {
            now_ms,
            disk: DiskSignal::Healthy,
            memory: Some(MemorySignal::Pressure(on)),
        };
        let mut m = ConditionMonitor::new(config());
        assert!(!m.observe(flag(100_000, true)).memory_pressure());
        // Clock going backwards must not latch early or panic.
        assert!(!m.observe(flag(0, true)).memory_pressure());
        assert!(m.observe(flag(130_000, true)).memory_pressure());
        assert!(m.observe(flag(131_000, false)).memory_pressure());
        assert!(!m.observe(flag(191_000, false)).memory_pressure());
    }

    #[test]
    fn backwards_clock_does_not_advance_the_latch_window() {
        let flag = |now_ms, on| Observation {
            now_ms,
            disk: DiskSignal::Healthy,
            memory: Some(MemorySignal::Pressure(on)),
        };
        let mut m = ConditionMonitor::new(config());
        assert!(!m.observe(flag(100_000, true)).memory_pressure());
        // A backwards sample must not move the pending run's start
        // earlier: 31_000 is before pressure was first seen, so this
        // must not latch (it latched with since_ms = 0 before the fix).
        assert!(!m.observe(flag(0, true)).memory_pressure());
        assert!(!m.observe(flag(31_000, true)).memory_pressure());
        // Sustained pressure latches 30 s after the original start,
        // and since_ms stays at that start.
        let c = m.observe(flag(130_000, true));
        assert!(c.memory_pressure());
        assert_eq!(c.memory_pressure.unwrap().since_ms, 100_000);
    }

    #[test]
    fn backwards_clock_does_not_advance_the_clearing_window() {
        let mut m = ConditionMonitor::new(config());
        m.observe(pressured(0));
        assert!(m.observe(pressured(30_000)).memory_pressure());
        // Healthy window starts at 31_000; a backwards healthy sample
        // must not move its start earlier.
        assert!(m.observe(healthy(31_000)).memory_pressure());
        assert!(m.observe(healthy(0)).memory_pressure());
        // 60 s after the backwards sample's timestamp is not enough:
        // clearing needs the full window from 31_000.
        assert!(m.observe(healthy(60_000)).memory_pressure());
        assert!(m.observe(healthy(90_999)).memory_pressure());
        assert!(!m.observe(healthy(91_000)).memory_pressure());
    }

    #[test]
    fn parse_meminfo_reads_total_and_available() {
        let text = "MemTotal:       16384000 kB\nMemFree:         1024000 kB\n\
                    MemAvailable:    8192000 kB\nBuffers:          512000 kB\n";
        let s = parse_meminfo(text).unwrap();
        assert_eq!(s.total_bytes, 16_384_000 * 1024);
        assert_eq!(s.used_bytes, (16_384_000 - 8_192_000) * 1024);
        // Missing MemAvailable (pre-3.14 kernel) is unknown, and a
        // prefix lookalike field must not match.
        assert_eq!(parse_meminfo("MemTotal: 100 kB\n"), None);
        assert_eq!(
            parse_meminfo("MemTotalX: 100 kB\nMemAvailable: 50 kB\n"),
            None
        );
        assert_eq!(parse_meminfo("garbage\n"), None);
        // MemAvailable above MemTotal is inconsistent: unknown, not
        // a fabricated 0-bytes-used healthy reading.
        assert_eq!(
            parse_meminfo("MemTotal: 100 kB\nMemAvailable: 200 kB\n"),
            None
        );
    }

    /// Scripted sampler: each tick pops the next observation
    /// shape; the clock comes from the publisher's tick.
    #[derive(Debug, Default)]
    struct FakeSampler {
        script: std::collections::VecDeque<(DiskSignal, Option<MemorySignal>)>,
    }

    impl HostSampler for FakeSampler {
        fn sample(&mut self, now_ms: u64) -> Observation {
            let (disk, memory) = self.script.pop_front().expect("script exhausted");
            Observation {
                now_ms,
                disk,
                memory,
            }
        }
    }

    fn publisher(
        script: Vec<(DiskSignal, Option<MemorySignal>)>,
    ) -> ConditionPublisher<FakeSampler> {
        ConditionPublisher::new(
            FakeSampler {
                script: script.into(),
            },
            config(),
        )
    }

    fn usage(used: u64) -> Option<MemorySignal> {
        Some(MemorySignal::Usage(MemorySample {
            used_bytes: used,
            total_bytes: 1000,
        }))
    }

    #[test]
    fn latched_condition_reaches_the_report_and_clears_after_the_healthy_window() {
        // Pressured from 0 (latches at 30_000), healthy from
        // 31_000 (clears at 91_000).
        let mut p = publisher(vec![
            (DiskSignal::Healthy, usage(950)),
            (DiskSignal::Healthy, usage(950)),
            (DiskSignal::Healthy, usage(500)),
            (DiskSignal::Healthy, usage(500)),
            (DiskSignal::Healthy, usage(500)),
        ]);
        // First tick publishes immediately, nothing latched yet.
        let report = p.tick(0).expect("first report due");
        assert_eq!(report.reported_at_ms, 0);
        assert_eq!(report.memory_pressure_since_ms, None);
        p.mark_published(&report);
        // The latch publishes on the tick it happens, heartbeat or
        // not, with since_ms at the start of the sustained run.
        // Removing the publishing path fails here.
        let report = p.tick(30_000).expect("latched change due");
        assert_eq!(report.reported_at_ms, 30_000);
        assert_eq!(report.memory_pressure_since_ms, Some(0));
        assert_eq!(report.disk_error_since_ms, None);
        p.mark_published(&report);
        // Healthy but inside the clear window: still latched, and
        // an unchanged tick inside the heartbeat is not due.
        assert_eq!(p.tick(30_500), None);
        // A heartbeat later the still-latched report republishes.
        let report = p.tick(31_000).expect("heartbeat due");
        assert_eq!(report.memory_pressure_since_ms, Some(0));
        p.mark_published(&report);
        // After the full healthy window the clear publishes at once.
        let report = p.tick(91_000).expect("cleared change due");
        assert_eq!(report.memory_pressure_since_ms, None);
        assert_eq!(report.disk_error_since_ms, None);
    }

    #[test]
    fn latched_change_publishes_inside_the_heartbeat_interval() {
        // Zero latch/clear windows so both transitions land well
        // inside the 1 s heartbeat: only the `conditions !=
        // published` due check can publish them, so replacing it
        // with `false` (heartbeat-only) fails this test.
        let mut p = ConditionPublisher::new(
            FakeSampler {
                script: vec![
                    (DiskSignal::Healthy, usage(500)),
                    (DiskSignal::Healthy, usage(950)),
                    (DiskSignal::Healthy, usage(950)),
                    (DiskSignal::Healthy, usage(500)),
                ]
                .into(),
            },
            ConditionConfig {
                memory_pressure_permille: 900,
                disk_free_space_permille: 50,
                disk_free_inode_permille: 50,
                memory_latch_ms: 0,
                clear_window_ms: 0,
            },
        );
        let report = p.tick(0).expect("first report due");
        assert_eq!(report.memory_pressure_since_ms, None);
        p.mark_published(&report);
        // Latch at t=500, before the heartbeat due at t=1_000.
        let report = p.tick(500).expect("latched change due inside heartbeat");
        assert_eq!(report.reported_at_ms, 500);
        assert_eq!(report.memory_pressure_since_ms, Some(500));
        p.mark_published(&report);
        // Unchanged inside the heartbeat: not due.
        assert_eq!(p.tick(600), None);
        // Clear at t=700, before the heartbeat due at t=1_500.
        let report = p.tick(700).expect("cleared change due inside heartbeat");
        assert_eq!(report.reported_at_ms, 700);
        assert_eq!(report.memory_pressure_since_ms, None);
        assert_eq!(report.disk_error_since_ms, None);
    }

    #[test]
    fn unmarked_report_stays_due_so_a_failed_write_is_retried() {
        let mut p = publisher(vec![
            (DiskSignal::Error(4_500), usage(500)),
            (DiskSignal::Healthy, usage(500)),
        ]);
        let report = p.tick(5_000).expect("disk error due");
        assert_eq!(report.disk_error_since_ms, Some(4_500));
        // The write failed: never marked. The next tick, inside
        // the heartbeat interval, must offer the report again
        // instead of forgetting the latched disk error.
        let retry = p.tick(5_200).expect("unmarked report retried");
        assert_eq!(retry.disk_error_since_ms, Some(4_500));
        assert_eq!(retry.reported_at_ms, 5_200);
        p.mark_published(&retry);
    }

    #[test]
    fn absent_memory_sampling_does_not_fabricate_a_healthy_report() {
        let mut p = publisher(vec![
            (DiskSignal::Healthy, None),
            (DiskSignal::Healthy, usage(500)),
            (DiskSignal::Healthy, None),
            (DiskSignal::Healthy, None),
            (DiskSignal::Error(9_000), None),
        ]);
        // No memory sample and nothing latched: silence, not a
        // fresh all-healthy report.
        assert_eq!(p.tick(0), None);
        // Once sampled healthy, the first report publishes.
        let report = p.tick(1_000).expect("first sampled report due");
        assert_eq!(report.memory_pressure_since_ms, None);
        p.mark_published(&report);
        // Sampling lost again: even past the heartbeat, no fresh
        // healthy report is fabricated; the old one goes stale.
        assert_eq!(p.tick(5_000), None);
        assert_eq!(p.tick(60_000), None);
        // But a disk error latching on an unsampled tick still
        // publishes: the latch is a held fact, not a health claim.
        let report = p.tick(61_000).expect("latched disk error due");
        assert_eq!(report.disk_error_since_ms, Some(9_000));
    }

    #[test]
    fn proc_sampler_missing_file_is_unknown_and_disk_note_is_consumed_once() {
        let mut s = ProcHostSampler::with_meminfo_path("/nonexistent/meminfo".into());
        s.note_disk_error(7_000);
        s.note_disk_error(6_000);
        let obs = s.sample(8_000);
        assert_eq!(obs.memory, None);
        // Earliest noted error wins, and it is carried exactly once:
        // the next sample is the statvfs reading, not the error again.
        assert_eq!(obs.disk, DiskSignal::Error(6_000));
        assert!(!matches!(s.sample(9_000).disk, DiskSignal::Error(_)));
    }

    fn disk_sample(
        available_blocks: u64,
        total_blocks: u64,
        available_inodes: u64,
        total_inodes: u64,
    ) -> DiskSample {
        DiskSample {
            available_blocks,
            total_blocks,
            available_inodes,
            total_inodes,
        }
    }

    #[test]
    fn disk_threshold_decision_below_at_above_and_zero_totals() {
        // Thresholds 50 permille free on both dimensions; inodes
        // comfortably free while space varies.
        let full = |s| disk_sample_full(s, 50, 50);
        assert_eq!(full(disk_sample(49, 1000, 500, 1000)), Some(true));
        // Exactly at the threshold counts as full.
        assert_eq!(full(disk_sample(50, 1000, 500, 1000)), Some(true));
        assert_eq!(full(disk_sample(51, 1000, 500, 1000)), Some(false));
        // Inodes alone can make it full.
        assert_eq!(full(disk_sample(500, 1000, 50, 1000)), Some(true));
        assert_eq!(full(disk_sample(500, 1000, 51, 1000)), Some(false));
        // Zero totals are unknown, never full or empty.
        assert_eq!(full(disk_sample(0, 0, 0, 0)), None);
        // One zero total leaves the other dimension to decide
        // (overlay filesystems report zero total inodes).
        assert_eq!(full(disk_sample(500, 1000, 0, 0)), Some(false));
        assert_eq!(full(disk_sample(0, 0, 10, 1000)), Some(true));
        // Available above total (inconsistent sampler) is not full
        // and cannot overflow the comparison.
        assert_eq!(full(disk_sample(u64::MAX, 1, u64::MAX, 1)), Some(false));
    }

    #[test]
    fn full_disk_sample_latches_immediately_and_clears_per_window() {
        let usage = |now_ms, sample| Observation {
            now_ms,
            disk: DiskSignal::Usage(sample),
            memory: Some(MemorySignal::Pressure(false)),
        };
        let mut m = ConditionMonitor::new(config());
        // 4% free space: latches at once, since the sample time.
        let c = m.observe(usage(5_000, disk_sample(40, 1000, 500, 1000)));
        assert!(c.disk_error());
        assert_eq!(c.disk_error.unwrap().since_ms, 5_000);
        // Healthy samples clear only after the full window.
        assert!(m
            .observe(usage(6_000, disk_sample(500, 1000, 500, 1000)))
            .disk_error());
        assert!(m
            .observe(usage(65_999, disk_sample(500, 1000, 500, 1000)))
            .disk_error());
        assert!(!m
            .observe(usage(66_000, disk_sample(500, 1000, 500, 1000)))
            .disk_error());
    }

    #[test]
    fn unknown_disk_neither_latches_nor_clears() {
        let obs = |now_ms, disk| Observation {
            now_ms,
            disk,
            memory: Some(MemorySignal::Pressure(false)),
        };
        let mut m = ConditionMonitor::new(config());
        // Unknown alone never latches, however long it lasts.
        assert!(!m.observe(obs(0, DiskSignal::Unknown)).disk_error());
        assert!(!m
            .observe(obs(1_000_000, DiskSignal::Usage(disk_sample(0, 0, 0, 0))))
            .disk_error());
        // Latch, start clearing, then lose the sample: the unknown
        // tick restarts the healthy window instead of clearing.
        assert!(m
            .observe(obs(2_000_000, DiskSignal::Error(2_000_000)))
            .disk_error());
        assert!(m.observe(obs(2_001_000, DiskSignal::Healthy)).disk_error());
        assert!(m.observe(obs(2_050_000, DiskSignal::Unknown)).disk_error());
        assert!(m.observe(obs(2_051_000, DiskSignal::Healthy)).disk_error());
        // 60 s after the first healthy sample is not enough anymore.
        assert!(m.observe(obs(2_061_000, DiskSignal::Healthy)).disk_error());
        assert!(!m.observe(obs(2_111_000, DiskSignal::Healthy)).disk_error());
    }

    #[test]
    fn absent_disk_sampling_does_not_fabricate_a_healthy_report() {
        let mut p = publisher(vec![
            (DiskSignal::Unknown, usage(500)),
            (DiskSignal::Healthy, usage(500)),
        ]);
        // No disk sample and nothing latched: silence, not a fresh
        // all-healthy report.
        assert_eq!(p.tick(0), None);
        let report = p.tick(1_000).expect("first sampled report due");
        assert_eq!(report.disk_error_since_ms, None);
    }

    #[test]
    fn proc_sampler_statvfs_temp_dir_and_missing_path() {
        let dir = std::env::temp_dir().join(format!(
            "fleetr-agent-disk-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = ProcHostSampler::with_paths("/nonexistent/meminfo".into(), dir.clone());
        let obs = s.sample(1_000);
        // A real directory samples without error: a usage reading
        // with a nonzero block total (fullness depends on the host
        // disk, so only the shape is asserted).
        match obs.disk {
            DiskSignal::Usage(sample) => assert!(sample.total_blocks > 0),
            other => panic!("expected usage sample, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
        // A missing path is an absent signal, never a fabricated
        // healthy or full reading.
        let mut s = ProcHostSampler::with_disk_path("/nonexistent/fleetr-disk-path".into());
        assert_eq!(s.sample(2_000).disk, DiskSignal::Unknown);
    }
    // ---- Default-threshold sweep (fleetr-agent#81) ----
    //
    // Deterministic synthetic traces (seeded xorshift, 1 s ticks, no
    // wall clock) measuring what the ConditionConfig defaults do:
    // healthy noise with short spikes must not latch, sustained
    // pressure must latch with bounded delay, and flapping around
    // the threshold must neither latch nor clear spuriously. The
    // grid varies one field at a time around the defaults; the
    // measured table is recorded in the module docs.

    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// One synthetic trace: per-tick (memory used permille, disk
    /// free permille).
    type Trace = Vec<(u64, u64)>;

    /// Healthy hour: memory baseline 650-750 permille with spikes
    /// to 860-960 permille lasting 5-19 s roughly every 5 minutes;
    /// disk free space 80-140 permille with dips to 55-65 permille.
    /// Nothing here is sustained pressure or a full disk, so any
    /// latch is a false latch.
    fn healthy_trace(seed: u64) -> Trace {
        let mut rng = XorShift(seed | 1);
        let mut trace = Vec::with_capacity(3600);
        let mut spike_left = 0u64;
        let mut spike_height = 0u64;
        let mut next_spike = 60 + rng.below(120);
        for t in 0..3600u64 {
            if t == next_spike {
                spike_left = 5 + rng.below(15);
                spike_height = 860 + rng.below(101);
                next_spike = t + 240 + rng.below(120);
            }
            let mem = if spike_left > 0 {
                spike_left -= 1;
                spike_height
            } else {
                650 + rng.below(101)
            };
            let disk_free = if t % 600 < 20 {
                55 + rng.below(11)
            } else {
                80 + rng.below(61)
            };
            trace.push((mem, disk_free));
        }
        trace
    }

    /// Sustained pressure from t=60 s: memory 950 permille, disk
    /// free space 30 permille, held to the end of the trace.
    fn sustained_trace() -> Trace {
        (0..360)
            .map(|t| if t < 60 { (600, 200) } else { (950, 30) })
            .collect()
    }

    /// Flapping around the memory threshold: 920 permille for
    /// 10 s, 880 permille for 10 s, repeated; disk healthy.
    fn flapping_trace() -> Trace {
        (0..600)
            .map(|t| (if (t / 10) % 2 == 0 { 920 } else { 880 }, 200))
            .collect()
    }

    /// Latched, then flapping clear attempts: 950 permille for
    /// 40 s (latches), then cycles of 50 s healthy (500 permille)
    /// and 35 s pressured. The healthy stretch restarts a 60 s
    /// clear window without completing it; a 30 s window clears
    /// in every cycle and the pressured stretch re-latches.
    fn flap_clear_trace() -> Trace {
        let mut trace = vec![(950, 200); 40];
        for _ in 0..6 {
            trace.extend(std::iter::repeat_n((500, 200), 50));
            trace.extend(std::iter::repeat_n((950, 200), 35));
        }
        trace
    }

    #[derive(Debug, PartialEq, Eq)]
    struct SweepRow {
        false_memory_latches: usize,
        false_disk_latches: usize,
        memory_delay_s: Option<u64>,
        disk_delay_s: Option<u64>,
        flap_latches: usize,
        flap_clears: usize,
    }

    fn run_trace(
        config: ConditionConfig,
        trace: &Trace,
    ) -> (usize, usize, Option<u64>, Option<u64>, usize) {
        let mut m = ConditionMonitor::new(config);
        let (mut mem_latches, mut disk_latches, mut mem_clears) = (0usize, 0usize, 0usize);
        let (mut mem_first, mut disk_first) = (None, None);
        let (mut was_mem, mut was_disk) = (false, false);
        for (t, &(mem_permille, disk_free_permille)) in trace.iter().enumerate() {
            let c = m.observe(Observation {
                now_ms: t as u64 * 1000,
                disk: DiskSignal::Usage(disk_sample(disk_free_permille, 1000, 500, 1000)),
                memory: Some(MemorySignal::Usage(MemorySample {
                    used_bytes: mem_permille,
                    total_bytes: 1000,
                })),
            });
            if c.memory_pressure() && !was_mem {
                mem_latches += 1;
                mem_first.get_or_insert(t as u64);
            }
            if c.disk_error() && !was_disk {
                disk_latches += 1;
                disk_first.get_or_insert(t as u64);
            }
            if was_mem && !c.memory_pressure() {
                mem_clears += 1;
            }
            was_mem = c.memory_pressure();
            was_disk = c.disk_error();
        }
        (mem_latches, disk_latches, mem_first, disk_first, mem_clears)
    }

    fn sweep_row(config: ConditionConfig) -> SweepRow {
        let (mut false_memory_latches, mut false_disk_latches) = (0, 0);
        for seed in 1..=16u64 {
            let (mem, disk, _, _, _) = run_trace(config, &healthy_trace(seed * 0x9e37_79b9));
            false_memory_latches += mem;
            false_disk_latches += disk;
        }
        let (_, _, mem_at, disk_at, _) = run_trace(config, &sustained_trace());
        let (flap_latches, _, _, _, _) = run_trace(config, &flapping_trace());
        let (_, _, _, _, flap_clears) = run_trace(config, &flap_clear_trace());
        SweepRow {
            false_memory_latches,
            false_disk_latches,
            memory_delay_s: mem_at.map(|t| t - 60),
            disk_delay_s: disk_at.map(|t| t - 60),
            flap_latches,
            flap_clears,
        }
    }

    #[test]
    fn default_thresholds_sweep_zero_false_latches_bounded_delay() {
        let row = sweep_row(ConditionConfig::default());
        // 16 healthy hours: no false latch on either signal.
        assert_eq!(row.false_memory_latches, 0);
        assert_eq!(row.false_disk_latches, 0);
        // Sustained pressure latches within the latch window plus
        // one tick; a full disk latches on the sample itself.
        assert_eq!(row.memory_delay_s, Some(30));
        assert_eq!(row.disk_delay_s, Some(0));
        // Flapping around 900 permille never sustains 30 s, and
        // 50 s healthy stretches never clear a latch (60 s window).
        assert_eq!(row.flap_latches, 0);
        assert_eq!(row.flap_clears, 0);
    }

    #[test]
    fn threshold_sweep_grid_around_the_defaults() {
        let base = ConditionConfig::default();
        let rows: Vec<(&str, SweepRow)> = vec![
            ("default", sweep_row(base)),
            (
                "memory 850 permille",
                sweep_row(ConditionConfig {
                    memory_pressure_permille: 850,
                    ..base
                }),
            ),
            (
                "memory 950 permille",
                sweep_row(ConditionConfig {
                    memory_pressure_permille: 950,
                    ..base
                }),
            ),
            (
                "latch 10 s",
                sweep_row(ConditionConfig {
                    memory_latch_ms: 10_000,
                    ..base
                }),
            ),
            (
                "latch 60 s",
                sweep_row(ConditionConfig {
                    memory_latch_ms: 60_000,
                    ..base
                }),
            ),
            (
                "disk free 25 permille",
                sweep_row(ConditionConfig {
                    disk_free_space_permille: 25,
                    disk_free_inode_permille: 25,
                    ..base
                }),
            ),
            (
                "disk free 100 permille",
                sweep_row(ConditionConfig {
                    disk_free_space_permille: 100,
                    disk_free_inode_permille: 100,
                    ..base
                }),
            ),
            (
                "clear 30 s",
                sweep_row(ConditionConfig {
                    clear_window_ms: 30_000,
                    ..base
                }),
            ),
            (
                "clear 120 s",
                sweep_row(ConditionConfig {
                    clear_window_ms: 120_000,
                    ..base
                }),
            ),
        ];
        for (label, row) in &rows {
            eprintln!("sweep {label}: {row:?}");
        }
        let get = |label: &str| &rows.iter().find(|(l, _)| *l == label).unwrap().1;
        // A shorter latch window false-latches on healthy spikes;
        // a longer one only delays detection.
        assert_eq!(get("latch 10 s").false_memory_latches, 78);
        assert_eq!(get("latch 60 s").false_memory_latches, 0);
        assert_eq!(get("latch 60 s").memory_delay_s, Some(60));
        // A lower memory threshold makes the flapping trace read
        // as sustained pressure; a higher one still detects the
        // sustained 950 permille trace at the boundary.
        assert_eq!(get("memory 850 permille").flap_latches, 1);
        assert_eq!(get("memory 950 permille").memory_delay_s, Some(30));
        // A laxer disk threshold misses a disk at 30 permille
        // free; a stricter one false-latches on healthy dips.
        assert_eq!(get("disk free 25 permille").disk_delay_s, None);
        assert_eq!(get("disk free 100 permille").false_disk_latches, 16);
        // A shorter clear window lets 50 s healthy stretches clear
        // (and re-latch) repeatedly; the default does not.
        assert_eq!(get("clear 30 s").flap_clears, 6);
        assert_eq!(get("clear 120 s").flap_clears, 0);
    }
}
