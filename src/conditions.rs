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
//! Hypothesis: the default thresholds in [`ConditionConfig`] are
//! guesses. Verification is the fleetr-sim fault-injection sweep
//! measuring the false-evacuation rate they produce; tune them from
//! that, not from intuition.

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
        // Hypothesis (see module docs): 90% used, sustained 30 s,
        // clears after 60 s healthy.
        Self {
            memory_pressure_permille: 900,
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

/// One explicit observation fed to [`ConditionMonitor::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    pub now_ms: u64,
    /// Timestamp of a disk error seen since the previous observation
    /// (a failed volume write, a failed stat), or `None` when the
    /// disk behaved. A future timestamp is clamped to `now_ms`.
    pub disk_error_at_ms: Option<u64>,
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
        let (disk_signal, disk_since) = match obs.disk_error_at_ms {
            Some(at_ms) => (Signal::Bad, at_ms.min(now_ms)),
            None => (Signal::Healthy, now_ms),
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

/// Host-side sampling behind a trait, so tests inject observations
/// and never touch a real `/proc` or disk.
pub trait HostSampler {
    /// Sample the host at `now_ms`. Sampling failures are reported as
    /// absent signals in the observation, never as fabricated values.
    fn sample(&mut self, now_ms: u64) -> Observation;
}

/// Real sampler: memory from `/proc/meminfo`, disk errors recorded
/// by the caller when a volume write/stat fails.
// shortcut: disk sampling is error-event driven only; a statvfs
// free-space/inode check is deferred because it needs a libc
// dependency decision for this crate. Revisit when NodeConditions
// gains a disk-full signal or the runtime exposes statvfs.
#[derive(Debug, Clone)]
pub struct ProcHostSampler {
    meminfo_path: PathBuf,
    pending_disk_error_ms: Option<u64>,
}

impl Default for ProcHostSampler {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcHostSampler {
    pub fn new() -> Self {
        Self::with_meminfo_path("/proc/meminfo".into())
    }

    pub fn with_meminfo_path(meminfo_path: PathBuf) -> Self {
        Self {
            meminfo_path,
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
        Observation {
            now_ms,
            disk_error_at_ms: self.pending_disk_error_ms.take(),
            memory,
        }
    }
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
/// A tick whose memory sample is absent and which has nothing
/// latched returns `None` even when a report would be due: the
/// report would claim healthy memory nobody sampled, so the
/// published report is left to go stale (unknown) instead. A
/// latched condition still publishes on such a tick -- the latch
/// is a fact the monitor holds, not a fresh health claim. The
/// disk signal needs no such guard: it is error-event driven, so
/// "no error noted" is the observation, not a missing sample.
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
        let conditions = self.monitor.observe(obs);
        if !memory_sampled && !conditions.disk_error() && !conditions.memory_pressure() {
            // Nothing latched and memory unknown: publishing would
            // fabricate a healthy report. Stay silent and let any
            // earlier report go stale.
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
            memory_latch_ms: 30_000,
            clear_window_ms: 60_000,
        }
    }

    fn pressured(now_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk_error_at_ms: None,
            memory: Some(MemorySignal::Usage(MemorySample {
                used_bytes: 950,
                total_bytes: 1000,
            })),
        }
    }

    fn healthy(now_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk_error_at_ms: None,
            memory: Some(MemorySignal::Usage(MemorySample {
                used_bytes: 500,
                total_bytes: 1000,
            })),
        }
    }

    fn disk_error(now_ms: u64, at_ms: u64) -> Observation {
        Observation {
            now_ms,
            disk_error_at_ms: Some(at_ms),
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
            disk_error_at_ms: None,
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
            disk_error_at_ms: None,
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
            disk_error_at_ms: None,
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
            disk_error_at_ms: None,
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
        script: std::collections::VecDeque<(Option<u64>, Option<MemorySignal>)>,
    }

    impl HostSampler for FakeSampler {
        fn sample(&mut self, now_ms: u64) -> Observation {
            let (disk_error_at_ms, memory) = self.script.pop_front().expect("script exhausted");
            Observation {
                now_ms,
                disk_error_at_ms,
                memory,
            }
        }
    }

    fn publisher(
        script: Vec<(Option<u64>, Option<MemorySignal>)>,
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
            (None, usage(950)),
            (None, usage(950)),
            (None, usage(500)),
            (None, usage(500)),
            (None, usage(500)),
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
                    (None, usage(500)),
                    (None, usage(950)),
                    (None, usage(950)),
                    (None, usage(500)),
                ]
                .into(),
            },
            ConditionConfig {
                memory_pressure_permille: 900,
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
        let mut p = publisher(vec![(Some(4_500), usage(500)), (None, usage(500))]);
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
            (None, None),
            (None, usage(500)),
            (None, None),
            (None, None),
            (Some(9_000), None),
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
        // Earliest noted error wins, and it is carried exactly once.
        assert_eq!(obs.disk_error_at_ms, Some(6_000));
        assert_eq!(s.sample(9_000).disk_error_at_ms, None);
    }
}
