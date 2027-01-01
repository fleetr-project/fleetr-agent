//! Migration executor commands: the sans-IO half of the live-migration
//! executor (fleetr-agent#57).
//!
//! The stage planners in `fleetr-migrate` (`docs/live-migration.md` there)
//! emit commands and consume events; this state machine sits between them
//! and the integration binary. It does no I/O and reads no clock: logical
//! time (`now_ms`), lease state and connection counts are inputs, and the
//! effects to perform come back as plain-data [`Action`]s. Actually
//! stopping/starting containers and switching Service/Ingress targets is
//! the integration binary's job; it reports the outcomes back through
//! [`MigrationExecutor::report`], [`MigrationExecutor::connections`] and
//! [`MigrationExecutor::tick`].
//!
//! The executor contract this implements:
//!
//! - **Serialized per Pod.** At most one command per Pod is outstanding.
//!   A command that arrives while another is outstanding for the same Pod
//!   is *queued* (FIFO) and dispatched only when the outstanding one
//!   completes, so e.g. `ResumeSource` can never interleave with an
//!   in-flight `FenceSource`. Commands for different Pods proceed
//!   independently. The one exception is `RestoreSourceTargets` for the
//!   migration whose `DrainSource` is outstanding: it *cancels* the drain
//!   (deadline cleared, source resumes) and is dispatched immediately
//!   instead of queueing behind a drain that may run to its timeout.
//! - **Deduped by (migration, step).** The planners re-emit their
//!   outstanding command on `Tick`, so a duplicate delivery is
//!   acknowledged ([`Disposition::Duplicate`]) without new actions. A
//!   duplicate of a *completed* step re-reports its completion event (the
//!   first report may have been lost); a duplicate of an outstanding or
//!   queued step reports nothing yet. In particular a duplicate
//!   `DrainSource` never restarts the drain or resets its deadline: the
//!   timeout runs from the first delivery that landed. Each step kind
//!   occurs at most once per migration in both stage planners, so the
//!   step kind is the dedupe key.
//! - **`SourceFenced` is proof-gated.** It is reported only when the
//!   source writer is provably stopped: the agent acknowledged stopping
//!   it ([`Report::WriterStopped`]), or the Node lease expired *and*
//!   self-fencing is confirmed to have stopped the writer before expiry
//!   ([`LeaseProof`], supplied to [`MigrationExecutor::tick`]). A fence
//!   that was merely requested, or any amount of elapsed time, reports
//!   nothing.
//! - **Drain.** `DrainSource { timeout_ms }` sets a deadline
//!   `timeout_ms` after the delivery that landed (after dispatch, if it
//!   queued). Connections reaching zero strictly before the deadline
//!   report `SourceDrained`; reaching the deadline with connections
//!   still open reports `DrainTimeout` (the executor never stops the
//!   source on expiry by itself; the planner decides). A restore cancels
//!   the drain, so a stale deadline afterwards reports nothing and can
//!   never stop a restored source. A restore also supersedes the same
//!   migration's drain and stop entirely: a queued drain/stop is
//!   dropped, and a stale or late first delivery of either after the
//!   restore is acknowledged as a duplicate with no action (the planner
//!   never emits them after `RestoreSourceTargets`; `Aborted` is
//!   terminal).
//!
//! Reports that do not match the Pod's outstanding step are stale and
//! ignored.
//!
//! - **Bounded dedupe state.** At most
//!   [`MAX_COMPLETED_DEDUPE_ENTRIES`] completed (migration, step)
//!   entries are retained; when a new completion would exceed the cap,
//!   the oldest-completed entries are evicted first. Entries belonging
//!   to a migration that still has an active or queued step on any Pod
//!   are never evicted, so a late duplicate mid-migration stays a
//!   duplicate (the retained count can therefore exceed the cap only by
//!   the steps of migrations still in flight). After an entry is
//!   evicted, a re-delivered step is treated as new and would
//!   re-execute. That is safe only under this assumption: the planner
//!   stops re-delivering a migration's commands once the migration is
//!   terminal, and eviction happens long after that (the cap retains
//!   well over a hundred migrations' worth of steps), so no legitimate
//!   re-delivery can arrive after its entry is gone.
//!
//! - **Snapshot/restore of dedupe state.** Completed-step dedupe
//!   entries (only those; see below) serialize to a versioned,
//!   deterministic byte format
//!   ([`MigrationExecutor::snapshot_completed_dedupe`]) and restore
//!   into a fresh executor
//!   ([`MigrationExecutor::restore_completed_dedupe`]), so a restarted
//!   agent resumes dedupe instead of re-executing steps the planner
//!   re-delivers. Active and queued steps are deliberately not
//!   snapshotted: the planner re-drives them, and resuming a
//!   half-executed step is the shell's job, not this state machine's.
//!
//! The durable byte store
//! ([`crate::dedupe_store::DedupeSnapshotStore`], fleetr-agent#65)
//! is wired into the agent shell (integration repo, fleetr#291): it
//! restores `<log_dir>/.fleetr-store/migration-dedupe.snapshot`
//! before handling commands after a restart and saves after every
//! call that completes a step. A missing file is a fresh start; a
//! corrupt or oversized file is logged, dedupe starts empty, and
//! the file is left in place until the first completed step's save
//! replaces it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Cap on retained completed-step dedupe entries; see the module docs
/// for the eviction semantics. A migration has at most one entry per
/// step kind (7 kinds), so 1024 entries retain the dedupe history of
/// well over a hundred finished migrations — far beyond any plausible
/// planner re-delivery lag, since re-delivery stops when a migration
/// turns terminal — while keeping the map's memory footprint trivial
/// next to the Pods the agent runs.
pub const MAX_COMPLETED_DEDUPE_ENTRIES: usize = 1024;

/// Hard bound on the byte length of a dedupe snapshot accepted by
/// [`MigrationExecutor::restore_completed_dedupe`]. A snapshot holds at
/// most a few entries past [`MAX_COMPLETED_DEDUPE_ENTRIES`] (in-flight
/// migrations' entries), each a short migration id plus a few bytes,
/// so 1 MiB is far beyond any legitimate snapshot while keeping a
/// corrupt or hostile input from forcing a large allocation.
pub const MAX_DEDUPE_SNAPSHOT_BYTES: usize = 1024 * 1024;

/// Magic header of a dedupe snapshot: "FLMD" (fleetr migration dedupe).
const DEDUPE_SNAPSHOT_MAGIC: &[u8; 4] = b"FLMD";
/// The only snapshot format version this build writes and reads.
const DEDUPE_SNAPSHOT_VERSION: u8 = 1;
/// Header length: magic (4) + version (1) + entry count (4, big-endian).
const DEDUPE_SNAPSHOT_HEADER_LEN: usize = 9;

/// Why a dedupe snapshot was rejected by
/// [`MigrationExecutor::restore_completed_dedupe`]. On any of these,
/// the executor's state is unchanged: restore never partially applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DedupeSnapshotError {
    /// Input longer than [`MAX_DEDUPE_SNAPSHOT_BYTES`].
    TooLarge {
        /// Byte length of the rejected input.
        len: usize,
    },
    /// Input does not start with the snapshot magic header.
    BadMagic,
    /// Snapshot format version this build does not understand.
    UnsupportedVersion(u8),
    /// Input ends before the header or a declared entry is complete.
    Truncated,
    /// Extra bytes after the last declared entry.
    TrailingBytes,
    /// A step-kind code that names no [`StepKind`].
    InvalidStepKind(u8),
    /// An event code that names no completion event, or one the step
    /// kind can never complete with.
    InvalidEventKind(u8),
    /// A migration id that is not valid UTF-8.
    InvalidMigrationId,
    /// The same (migration, step) entry appears twice; a snapshot this
    /// executor wrote never contains duplicates.
    DuplicateEntry,
}

impl std::fmt::Display for DedupeSnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DedupeSnapshotError::TooLarge { len } => write!(
                f,
                "dedupe snapshot of {len} bytes exceeds the {MAX_DEDUPE_SNAPSHOT_BYTES}-byte bound"
            ),
            DedupeSnapshotError::BadMagic => write!(f, "dedupe snapshot has a bad magic header"),
            DedupeSnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported dedupe snapshot version {v}")
            }
            DedupeSnapshotError::Truncated => write!(f, "dedupe snapshot is truncated"),
            DedupeSnapshotError::TrailingBytes => {
                write!(f, "dedupe snapshot has trailing bytes")
            }
            DedupeSnapshotError::InvalidStepKind(c) => {
                write!(f, "dedupe snapshot has invalid step kind code {c}")
            }
            DedupeSnapshotError::InvalidEventKind(c) => {
                write!(f, "dedupe snapshot has invalid event kind code {c}")
            }
            DedupeSnapshotError::InvalidMigrationId => {
                write!(f, "dedupe snapshot has a non-UTF-8 migration id")
            }
            DedupeSnapshotError::DuplicateEntry => {
                write!(f, "dedupe snapshot contains a duplicate entry")
            }
        }
    }
}

impl std::error::Error for DedupeSnapshotError {}

impl StepKind {
    /// Stable snapshot code; never renumber, only append new kinds.
    fn snapshot_code(self) -> u8 {
        match self {
            StepKind::FenceSource => 0,
            StepKind::ResumeSource => 1,
            StepKind::StartTarget => 2,
            StepKind::StopTarget => 3,
            StepKind::StopSource => 4,
            StepKind::DrainSource => 5,
            StepKind::RestoreSourceTargets => 6,
        }
    }

    fn from_snapshot_code(code: u8) -> Result<Self, DedupeSnapshotError> {
        Ok(match code {
            0 => StepKind::FenceSource,
            1 => StepKind::ResumeSource,
            2 => StepKind::StartTarget,
            3 => StepKind::StopTarget,
            4 => StepKind::StopSource,
            5 => StepKind::DrainSource,
            6 => StepKind::RestoreSourceTargets,
            other => return Err(DedupeSnapshotError::InvalidStepKind(other)),
        })
    }

    /// Whether a completed entry for this step can carry `event`:
    /// `None` only for a drain/stop superseded by a restore, otherwise
    /// exactly the event(s) the step completes with.
    fn allows_completion_event(self, event: Option<EventKind>) -> bool {
        match (self, event) {
            (_, None) => matches!(self, StepKind::DrainSource | StepKind::StopSource),
            (StepKind::FenceSource, Some(EventKind::SourceFenced))
            | (StepKind::ResumeSource, Some(EventKind::SourceResumed))
            | (StepKind::StartTarget, Some(EventKind::TargetStarted))
            | (StepKind::StopTarget, Some(EventKind::TargetStopped))
            | (StepKind::StopSource, Some(EventKind::SourceStopped))
            | (StepKind::DrainSource, Some(EventKind::SourceDrained))
            | (StepKind::DrainSource, Some(EventKind::DrainTimeout))
            | (StepKind::RestoreSourceTargets, Some(EventKind::SourceTargetsRestored)) => true,
            _ => false,
        }
    }
}

impl EventKind {
    /// Stable snapshot code; 0 is reserved for "no event" in an entry.
    fn snapshot_code(self) -> u8 {
        match self {
            EventKind::SourceFenced => 1,
            EventKind::SourceResumed => 2,
            EventKind::TargetStarted => 3,
            EventKind::TargetStopped => 4,
            EventKind::SourceStopped => 5,
            EventKind::SourceDrained => 6,
            EventKind::DrainTimeout => 7,
            EventKind::SourceTargetsRestored => 8,
        }
    }

    fn from_snapshot_code(code: u8) -> Result<Option<Self>, DedupeSnapshotError> {
        Ok(match code {
            0 => None,
            1 => Some(EventKind::SourceFenced),
            2 => Some(EventKind::SourceResumed),
            3 => Some(EventKind::TargetStarted),
            4 => Some(EventKind::TargetStopped),
            5 => Some(EventKind::SourceStopped),
            6 => Some(EventKind::SourceDrained),
            7 => Some(EventKind::DrainTimeout),
            8 => Some(EventKind::SourceTargetsRestored),
            other => return Err(DedupeSnapshotError::InvalidEventKind(other)),
        })
    }
}

/// One migration step a planner can ask this agent to execute. The step
/// kind (see [`MigrationStep::kind`]) is the dedupe key together with
/// the migration id; payloads such as the drain timeout do not make a
/// re-delivery a new step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationStep {
    /// Stop the source Pod's writer and prove it (stage 1 cutover).
    FenceSource,
    /// Resume the source writer after a rollback. Serialized against any
    /// in-flight fence for the same Pod.
    ResumeSource,
    /// Start the Pod on the target Node.
    StartTarget,
    /// Stop the target Pod (abort before the switch, or a failed target
    /// that must be confirmed not running).
    StopTarget,
    /// Stop the source Pod (after cutover, drain, or drain timeout).
    StopSource,
    /// Stop accepting new connections on the source and drain existing
    /// ones within `timeout_ms` (stage 2).
    DrainSource { timeout_ms: u64 },
    /// Point Service/Ingress targets back at the source Pod. Cancels an
    /// in-progress drain of the same migration: the source resumes
    /// accepting new connections and its drain deadline is cleared.
    RestoreSourceTargets,
}

/// The kind of a [`MigrationStep`], without payloads: half of the dedupe
/// key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StepKind {
    FenceSource,
    ResumeSource,
    StartTarget,
    StopTarget,
    StopSource,
    DrainSource,
    RestoreSourceTargets,
}

impl MigrationStep {
    pub fn kind(self) -> StepKind {
        match self {
            MigrationStep::FenceSource => StepKind::FenceSource,
            MigrationStep::ResumeSource => StepKind::ResumeSource,
            MigrationStep::StartTarget => StepKind::StartTarget,
            MigrationStep::StopTarget => StepKind::StopTarget,
            MigrationStep::StopSource => StepKind::StopSource,
            MigrationStep::DrainSource { .. } => StepKind::DrainSource,
            MigrationStep::RestoreSourceTargets => StepKind::RestoreSourceTargets,
        }
    }
}

/// A planner command delivered to this agent. `migration` identifies the
/// migration (dedupe is per migration and step); `pod` is the Pod the
/// step acts on (serialization is per Pod).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationCommand {
    pub migration: String,
    pub pod: String,
    pub step: MigrationStep,
}

impl MigrationCommand {
    pub fn new(migration: &str, pod: &str, step: MigrationStep) -> Self {
        Self {
            migration: migration.to_string(),
            pod: pod.to_string(),
            step,
        }
    }
}

/// How a delivered command was handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// Dispatched now: its action is in the outcome.
    Accepted,
    /// Another command for the same Pod is outstanding; this one is
    /// queued FIFO and dispatched when the outstanding one completes.
    Queued,
    /// This (migration, step) was already seen: acknowledged without
    /// re-executing. If the step already completed, its completion event
    /// is re-reported in the outcome.
    Duplicate,
}

/// An effect for the integration binary to perform. Plain data: the
/// binary stops/starts the named Pod's containers or switches targets,
/// then reports the outcome back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Action {
    pub migration: String,
    pub pod: String,
    pub kind: ActionKind,
}

/// The effect an [`Action`] asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionKind {
    /// Stop the source writer. Report [`Report::WriterStopped`] only
    /// once it is provably stopped.
    StopWriter,
    /// Resume the source writer after a rollback.
    ResumeWriter,
    /// Start the target Pod.
    StartTarget,
    /// Stop the target Pod.
    StopTarget,
    /// Stop the source Pod.
    StopSource,
    /// Begin draining the source: no new connections, existing ones
    /// finish by `deadline_ms` or the drain times out. The deadline is
    /// owned by this state machine; the binary only reports connection
    /// counts.
    BeginDrain { deadline_ms: u64 },
    /// Point Service/Ingress targets back at the source Pod; it resumes
    /// accepting new connections.
    RestoreTargets,
}

/// An event to report to the planner, with the narrow meanings
/// `fleetr-migrate/docs/live-migration.md` defines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub migration: String,
    pub pod: String,
    pub kind: EventKind,
}

/// The kind of an [`Event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// The source writer is provably stopped (stop acknowledged, or
    /// lease expired with self-fencing confirmed). Never reported on a
    /// timeout alone.
    SourceFenced,
    /// The source writer resumed after a rollback.
    SourceResumed,
    /// The target Pod is running.
    TargetStarted,
    /// The target Pod is confirmed not running.
    TargetStopped,
    /// The source Pod is stopped.
    SourceStopped,
    /// The source drained: connections reached zero before the deadline.
    SourceDrained,
    /// The drain deadline elapsed with connections still open. This
    /// never stops the source by itself; the planner decides.
    DrainTimeout,
    /// Service/Ingress targets point at the source Pod again.
    SourceTargetsRestored,
}

/// An outcome the integration binary reports back for an action it
/// performed. A report completes the Pod's outstanding step only if it
/// matches that step; anything else is stale and ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Report {
    /// The source writer is provably stopped (the agent stopped it and
    /// confirmed it). Completes `FenceSource`.
    WriterStopped,
    /// The source writer is running again. Completes `ResumeSource`.
    WriterResumed,
    /// The target Pod is running. Completes `StartTarget`.
    TargetStarted,
    /// The target Pod is confirmed not running. Completes `StopTarget`.
    TargetStopped,
    /// The source Pod is stopped. Completes `StopSource`.
    SourceStopped,
    /// Targets point at the source again. Completes
    /// `RestoreSourceTargets`.
    TargetsRestored,
}

impl Report {
    /// The step kind this report completes, and the event it reports.
    fn completes(self) -> (StepKind, EventKind) {
        match self {
            Report::WriterStopped => (StepKind::FenceSource, EventKind::SourceFenced),
            Report::WriterResumed => (StepKind::ResumeSource, EventKind::SourceResumed),
            Report::TargetStarted => (StepKind::StartTarget, EventKind::TargetStarted),
            Report::TargetStopped => (StepKind::StopTarget, EventKind::TargetStopped),
            Report::SourceStopped => (StepKind::StopSource, EventKind::SourceStopped),
            Report::TargetsRestored => (
                StepKind::RestoreSourceTargets,
                EventKind::SourceTargetsRestored,
            ),
        }
    }
}

/// Lease state as fencing proof, supplied by the caller on each tick.
/// `SourceFenced` may be reported from lease state only when the lease
/// has expired *and* self-fencing is confirmed to have stopped the
/// writer before expiry; expiry alone (or elapsed time alone) is not
/// proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LeaseProof {
    /// The source Node's lease has expired.
    pub expired: bool,
    /// Self-fencing is confirmed: the agent stopped the writer before
    /// the lease expired (see [`crate::lease`]).
    pub self_fencing_confirmed: bool,
}

impl LeaseProof {
    fn proves_fenced(self) -> bool {
        self.expired && self.self_fencing_confirmed
    }
}

/// What one call into the executor produced: how a delivered command was
/// handled (`None` for reports, connection counts and ticks), the
/// actions for the integration binary to perform, and the events to
/// report to the planner.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Outcome {
    pub disposition: Option<Disposition>,
    pub actions: Vec<Action>,
    pub events: Vec<Event>,
}

/// The outstanding step for one Pod.
#[derive(Debug, Clone)]
struct Active {
    migration: String,
    step: MigrationStep,
    /// Drain deadline; set only while a drain is outstanding.
    drain_deadline_ms: Option<u64>,
}

/// Per-Pod serialization state.
#[derive(Debug, Default)]
struct PodState {
    active: Option<Active>,
    queue: VecDeque<MigrationCommand>,
}

/// The migration executor state machine. One per agent; it tracks every
/// Pod this agent is executing migration steps for.
#[derive(Debug, Default)]
pub struct MigrationExecutor {
    pods: BTreeMap<String, PodState>,
    /// Completed (migration, step) -> the event to re-report on a
    /// duplicate delivery. `None` for a drain/stop superseded by a
    /// restore (cancelled, dropped from the queue, or not yet
    /// delivered): a duplicate is acknowledged but reports no event,
    /// since the step never ran. Bounded by
    /// [`MAX_COMPLETED_DEDUPE_ENTRIES`] (plus in-flight migrations'
    /// entries, which are never evicted).
    completed: BTreeMap<(String, StepKind), Option<EventKind>>,
    /// Keys of `completed` in completion order, oldest first: the
    /// eviction queue. Every key in `completed` appears exactly once.
    completed_order: VecDeque<(String, StepKind)>,
}

impl MigrationExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Deliver a planner command at logical time `now_ms`.
    pub fn handle_command(&mut self, command: MigrationCommand, now_ms: u64) -> Outcome {
        let kind = command.step.kind();
        let key = (command.migration.clone(), kind);
        if let Some(event) = self.completed.get(&key) {
            // Already done (or cancelled): acknowledge without
            // re-executing, re-reporting the completion event in case
            // the first report was lost.
            let mut outcome = Outcome {
                disposition: Some(Disposition::Duplicate),
                ..Outcome::default()
            };
            if let Some(event) = event {
                outcome.events.push(Event {
                    migration: command.migration,
                    pod: command.pod,
                    kind: *event,
                });
            }
            return outcome;
        }
        let pod = self.pods.entry(command.pod.clone()).or_default();
        let already_seen = pod
            .active
            .as_ref()
            .is_some_and(|a| a.migration == command.migration && a.step.kind() == kind)
            || pod
                .queue
                .iter()
                .any(|q| q.migration == command.migration && q.step.kind() == kind);
        if already_seen {
            // Outstanding or queued: acknowledge, do not re-execute, and
            // in particular do not reset a drain deadline.
            return Outcome {
                disposition: Some(Disposition::Duplicate),
                ..Outcome::default()
            };
        }
        // Restore supersedes its own migration's drain and stop: the
        // planner never emits them after RestoreSourceTargets (Aborted
        // is terminal), so any later delivery is a stale duplicate.
        // Record both steps as completed-with-no-event (preserving a
        // real completion event if one already happened) so dropped
        // queued steps and late first deliveries alike are acknowledged
        // as Duplicate instead of acting on the restored source.
        if kind == StepKind::RestoreSourceTargets {
            // Cancel an in-progress drain of the same migration instead
            // of queueing behind it, and drop a queued drain/stop of the
            // same migration (queued behind any outstanding step) so it
            // never dispatches onto the restored source.
            if let Some(active) = &pod.active {
                if active.migration == command.migration
                    && active.step.kind() == StepKind::DrainSource
                {
                    pod.active = None;
                }
            }
            pod.queue.retain(|q| {
                !(q.migration == command.migration
                    && matches!(q.step.kind(), StepKind::StopSource | StepKind::DrainSource))
            });
        }
        let restore_migration =
            (kind == StepKind::RestoreSourceTargets).then(|| command.migration.clone());
        let pod = self.pods.entry(command.pod.clone()).or_default();
        let outcome = if pod.active.is_none() {
            let mut outcome = Outcome {
                disposition: Some(Disposition::Accepted),
                ..Outcome::default()
            };
            self.dispatch(command, now_ms, &mut outcome);
            outcome
        } else {
            pod.queue.push_back(command);
            Outcome {
                disposition: Some(Disposition::Queued),
                ..Outcome::default()
            }
        };
        // Record the superseded drain/stop only now that the restore
        // itself is active or queued: eviction never drops entries of a
        // migration with an active or queued step, so these entries
        // cannot be evicted while the restore is still in flight.
        if let Some(migration) = restore_migration {
            self.record_completed_if_absent((migration.clone(), StepKind::DrainSource), None);
            self.record_completed_if_absent((migration, StepKind::StopSource), None);
        }
        outcome
    }

    /// Report the outcome of an action for `pod` at `now_ms`. Completes
    /// the outstanding step if the report matches it, then dispatches
    /// the next queued command for the Pod, if any.
    pub fn report(&mut self, pod: &str, report: Report, now_ms: u64) -> Outcome {
        let (step_kind, event_kind) = report.completes();
        let mut outcome = Outcome::default();
        let matches = self
            .pods
            .get(pod)
            .and_then(|p| p.active.as_ref())
            .is_some_and(|a| a.step.kind() == step_kind);
        if matches {
            self.complete_active(pod, Some(event_kind), now_ms, &mut outcome);
        }
        outcome
    }

    /// Report the source Pod's open connection count at `now_ms`. While
    /// a drain is outstanding, zero connections strictly before the
    /// deadline report `SourceDrained`; at or after the deadline the
    /// drain has timed out instead.
    pub fn connections(&mut self, pod: &str, open: u64, now_ms: u64) -> Outcome {
        let mut outcome = Outcome::default();
        let deadline = self
            .pods
            .get(pod)
            .and_then(|p| p.active.as_ref())
            .and_then(|a| a.drain_deadline_ms);
        if let Some(deadline) = deadline {
            if now_ms >= deadline {
                self.complete_active(pod, Some(EventKind::DrainTimeout), now_ms, &mut outcome);
            } else if open == 0 {
                self.complete_active(pod, Some(EventKind::SourceDrained), now_ms, &mut outcome);
            }
        }
        outcome
    }

    /// Periodic wakeup at `now_ms` with the current lease state: reports
    /// `SourceFenced` for an outstanding fence the lease state proves,
    /// and `DrainTimeout` for a drain whose deadline has elapsed.
    /// Elapsed time alone never fences.
    pub fn tick(&mut self, now_ms: u64, lease: LeaseProof) -> Outcome {
        let mut outcome = Outcome::default();
        // Collect first: completing a step dispatches queued commands,
        // which must not be re-examined by this same tick.
        let mut completions: Vec<(String, EventKind)> = Vec::new();
        for (pod, state) in &self.pods {
            if let Some(active) = &state.active {
                match active.step.kind() {
                    StepKind::FenceSource if lease.proves_fenced() => {
                        completions.push((pod.clone(), EventKind::SourceFenced));
                    }
                    StepKind::DrainSource
                        if active
                            .drain_deadline_ms
                            .is_some_and(|deadline| now_ms >= deadline) =>
                    {
                        completions.push((pod.clone(), EventKind::DrainTimeout));
                    }
                    _ => {}
                }
            }
        }
        for (pod, event) in completions {
            self.complete_active(&pod, Some(event), now_ms, &mut outcome);
        }
        outcome
    }

    /// The step currently outstanding for `pod`, if any.
    pub fn outstanding(&self, pod: &str) -> Option<MigrationStep> {
        self.pods
            .get(pod)
            .and_then(|p| p.active.as_ref())
            .map(|a| a.step)
    }

    /// Number of completed-step dedupe entries currently retained.
    /// Bounded by [`MAX_COMPLETED_DEDUPE_ENTRIES`], except that entries
    /// of migrations with an active or queued step are never evicted,
    /// so the count can exceed the cap by those in-flight entries.
    pub fn completed_dedupe_len(&self) -> usize {
        self.completed.len()
    }

    /// Serialize the completed-step dedupe entries to the versioned
    /// snapshot format, in completion order (oldest first) so eviction
    /// order survives a restart. Deterministic: the same state always
    /// snapshots to the same bytes, and restoring then re-snapshotting
    /// is byte-identical. Only completed dedupe state is included;
    /// active and queued steps are not (the planner re-drives them,
    /// and resuming a half-executed step is the shell's job).
    ///
    /// Format v1: magic `FLMD`, version byte, entry count (u32
    /// big-endian), then per entry: migration id length (u32
    /// big-endian), id bytes, step-kind code, completion-event code
    /// (0 for a superseded drain/stop with no event). The event is
    /// stored so a duplicate re-delivered after a restart re-reports
    /// its completion exactly as it would have before.
    pub fn snapshot_completed_dedupe(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(DEDUPE_SNAPSHOT_HEADER_LEN + self.completed_order.len() * 16);
        out.extend_from_slice(DEDUPE_SNAPSHOT_MAGIC);
        out.push(DEDUPE_SNAPSHOT_VERSION);
        out.extend_from_slice(&(self.completed_order.len() as u32).to_be_bytes());
        for key in &self.completed_order {
            let (migration, kind) = key;
            out.extend_from_slice(&(migration.len() as u32).to_be_bytes());
            out.extend_from_slice(migration.as_bytes());
            out.push(kind.snapshot_code());
            out.push(
                self.completed[key]
                    .map(EventKind::snapshot_code)
                    .unwrap_or(0),
            );
        }
        out
    }

    /// Replace the completed-step dedupe state with the entries in a
    /// snapshot written by
    /// [`MigrationExecutor::snapshot_completed_dedupe`], preserving
    /// completion (eviction) order. Intended for a fresh executor at
    /// startup, before any command is handled; active and queued
    /// steps are untouched.
    ///
    /// A snapshot holding more than [`MAX_COMPLETED_DEDUPE_ENTRIES`]
    /// entries (possible when in-flight migrations' entries pushed
    /// the writer past the cap) is trimmed oldest-first to the cap:
    /// after a restart those migrations are re-driven by the planner,
    /// so their oldest entries are the same ones eviction would have
    /// dropped first. On any error the state is unchanged.
    pub fn restore_completed_dedupe(&mut self, bytes: &[u8]) -> Result<(), DedupeSnapshotError> {
        if bytes.len() > MAX_DEDUPE_SNAPSHOT_BYTES {
            return Err(DedupeSnapshotError::TooLarge { len: bytes.len() });
        }
        if bytes.len() < DEDUPE_SNAPSHOT_HEADER_LEN {
            // Too short for a header; if it does not even start with
            // the magic it is not a snapshot at all.
            return Err(if bytes.starts_with(DEDUPE_SNAPSHOT_MAGIC) {
                DedupeSnapshotError::Truncated
            } else {
                DedupeSnapshotError::BadMagic
            });
        }
        if &bytes[..4] != DEDUPE_SNAPSHOT_MAGIC {
            return Err(DedupeSnapshotError::BadMagic);
        }
        let version = bytes[4];
        if version != DEDUPE_SNAPSHOT_VERSION {
            return Err(DedupeSnapshotError::UnsupportedVersion(version));
        }
        let count = u32::from_be_bytes(bytes[5..9].try_into().expect("4 bytes")) as usize;
        // Parse into fresh state first; assign only on full success so
        // a corrupt snapshot never partially applies. The entry count
        // is not trusted for allocation: each entry needs at least 6
        // bytes, so an oversized count fails as Truncated quickly.
        let mut completed: BTreeMap<(String, StepKind), Option<EventKind>> = BTreeMap::new();
        let mut order: VecDeque<(String, StepKind)> = VecDeque::new();
        let mut rest = &bytes[DEDUPE_SNAPSHOT_HEADER_LEN..];
        for _ in 0..count {
            if rest.len() < 4 {
                return Err(DedupeSnapshotError::Truncated);
            }
            let id_len = u32::from_be_bytes(rest[..4].try_into().expect("4 bytes")) as usize;
            rest = &rest[4..];
            // id bytes + step code + event code must all be present.
            if rest.len() < id_len.saturating_add(2) {
                return Err(DedupeSnapshotError::Truncated);
            }
            let migration = std::str::from_utf8(&rest[..id_len])
                .map_err(|_| DedupeSnapshotError::InvalidMigrationId)?
                .to_string();
            let kind = StepKind::from_snapshot_code(rest[id_len])?;
            let event_code = rest[id_len + 1];
            let event = EventKind::from_snapshot_code(event_code)?;
            if !kind.allows_completion_event(event) {
                return Err(DedupeSnapshotError::InvalidEventKind(event_code));
            }
            rest = &rest[id_len + 2..];
            let key = (migration, kind);
            if completed.insert(key.clone(), event).is_some() {
                return Err(DedupeSnapshotError::DuplicateEntry);
            }
            order.push_back(key);
        }
        if !rest.is_empty() {
            return Err(DedupeSnapshotError::TrailingBytes);
        }
        // Trim oldest-first to the cap (see the doc comment).
        while order.len() > MAX_COMPLETED_DEDUPE_ENTRIES {
            let key = order.pop_front().expect("order non-empty");
            completed.remove(&key);
        }
        self.completed = completed;
        self.completed_order = order;
        Ok(())
    }

    /// Record a completed step for dedupe, evicting oldest-completed
    /// entries past the cap. Re-recording an existing key updates its
    /// event but keeps its original completion order.
    fn record_completed(&mut self, key: (String, StepKind), event: Option<EventKind>) {
        if self.completed.insert(key.clone(), event).is_none() {
            self.completed_order.push_back(key);
        }
        self.evict_completed();
    }

    /// Like [`MigrationExecutor::record_completed`], but an existing
    /// entry (e.g. a real completion event) is preserved.
    fn record_completed_if_absent(&mut self, key: (String, StepKind), event: Option<EventKind>) {
        if !self.completed.contains_key(&key) {
            self.record_completed(key, event);
        }
    }

    /// Evict oldest-completed dedupe entries until at most
    /// [`MAX_COMPLETED_DEDUPE_ENTRIES`] remain. Entries whose migration
    /// still has an active or queued step on any Pod are skipped, so a
    /// late duplicate mid-migration stays a duplicate; if every excess
    /// entry is protected, the map stays over the cap until those
    /// migrations finish.
    fn evict_completed(&mut self) {
        if self.completed.len() <= MAX_COMPLETED_DEDUPE_ENTRIES {
            return;
        }
        let in_flight: BTreeSet<&str> = self
            .pods
            .values()
            .flat_map(|state| {
                state
                    .active
                    .iter()
                    .map(|a| a.migration.as_str())
                    .chain(state.queue.iter().map(|q| q.migration.as_str()))
            })
            .collect();
        while self.completed.len() > MAX_COMPLETED_DEDUPE_ENTRIES {
            let Some(index) = self
                .completed_order
                .iter()
                .position(|(migration, _)| !in_flight.contains(migration.as_str()))
            else {
                break;
            };
            let key = self
                .completed_order
                .remove(index)
                .expect("index from position");
            self.completed.remove(&key);
        }
    }

    /// Make `command` the Pod's outstanding step and emit its action.
    fn dispatch(&mut self, command: MigrationCommand, now_ms: u64, outcome: &mut Outcome) {
        let (kind, drain_deadline_ms) = match command.step {
            MigrationStep::FenceSource => (ActionKind::StopWriter, None),
            MigrationStep::ResumeSource => (ActionKind::ResumeWriter, None),
            MigrationStep::StartTarget => (ActionKind::StartTarget, None),
            MigrationStep::StopTarget => (ActionKind::StopTarget, None),
            MigrationStep::StopSource => (ActionKind::StopSource, None),
            MigrationStep::DrainSource { timeout_ms } => {
                let deadline = now_ms.saturating_add(timeout_ms);
                (
                    ActionKind::BeginDrain {
                        deadline_ms: deadline,
                    },
                    Some(deadline),
                )
            }
            MigrationStep::RestoreSourceTargets => (ActionKind::RestoreTargets, None),
        };
        outcome.actions.push(Action {
            migration: command.migration.clone(),
            pod: command.pod.clone(),
            kind,
        });
        let pod = self.pods.entry(command.pod).or_default();
        debug_assert!(pod.active.is_none());
        pod.active = Some(Active {
            migration: command.migration,
            step: command.step,
            drain_deadline_ms,
        });
    }

    /// Complete the Pod's outstanding step, report `event` (if any),
    /// record the step as completed for dedupe, and dispatch the next
    /// queued command for the Pod.
    fn complete_active(
        &mut self,
        pod: &str,
        event: Option<EventKind>,
        now_ms: u64,
        outcome: &mut Outcome,
    ) {
        let Some(state) = self.pods.get_mut(pod) else {
            return;
        };
        let Some(active) = state.active.take() else {
            return;
        };
        self.record_completed((active.migration.clone(), active.step.kind()), event);
        if let Some(event) = event {
            outcome.events.push(Event {
                migration: active.migration,
                pod: pod.to_string(),
                kind: event,
            });
        }
        if let Some(next) = self
            .pods
            .get_mut(pod)
            .and_then(|state| state.queue.pop_front())
        {
            self.dispatch(next, now_ms, outcome);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(migration: &str, pod: &str, step: MigrationStep) -> MigrationCommand {
        MigrationCommand::new(migration, pod, step)
    }

    fn action_kinds(outcome: &Outcome) -> Vec<ActionKind> {
        outcome.actions.iter().map(|a| a.kind).collect()
    }

    fn event_kinds(outcome: &Outcome) -> Vec<EventKind> {
        outcome.events.iter().map(|e| e.kind).collect()
    }

    #[test]
    fn fence_reports_fenced_only_on_stop_acknowledgement() {
        let mut ex = MigrationExecutor::new();
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 0);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(action_kinds(&out), [ActionKind::StopWriter]);
        assert!(out.events.is_empty(), "requested is not fenced");

        // Elapsed time alone never fences, however long.
        let out = ex.tick(1_000_000, LeaseProof::default());
        assert!(out.events.is_empty());
        assert_eq!(ex.outstanding("web"), Some(MigrationStep::FenceSource));

        let out = ex.report("web", Report::WriterStopped, 1_000_001);
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
        assert_eq!(ex.outstanding("web"), None);
    }

    #[test]
    fn fence_reports_fenced_on_lease_expiry_with_self_fencing_only() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 0);

        // Expired but self-fencing unconfirmed: not proof.
        let out = ex.tick(
            10_000,
            LeaseProof {
                expired: true,
                self_fencing_confirmed: false,
            },
        );
        assert!(out.events.is_empty(), "expiry alone is not proof");

        // Self-fencing confirmed but lease not expired: not proof either.
        let out = ex.tick(
            10_000,
            LeaseProof {
                expired: false,
                self_fencing_confirmed: true,
            },
        );
        assert!(out.events.is_empty());

        let out = ex.tick(
            10_000,
            LeaseProof {
                expired: true,
                self_fencing_confirmed: true,
            },
        );
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
    }

    #[test]
    fn duplicate_fence_acks_without_reexecuting_and_rereports_when_done() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 0);

        // Duplicate while outstanding: ack, no second StopWriter, no event.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 5);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert!(out.events.is_empty());

        ex.report("web", Report::WriterStopped, 10);
        // Delayed duplicate after completion: ack and re-report, still
        // no re-execution.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 20);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
    }

    #[test]
    fn commands_for_one_pod_are_serialized_fifo() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 0);
        // Resume arrives while the fence is in flight: queued, not
        // interleaved.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::ResumeSource), 1);
        assert_eq!(out.disposition, Some(Disposition::Queued));
        assert!(out.actions.is_empty());
        // A duplicate of the queued step is deduped too.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::ResumeSource), 2);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));

        // Fence completes: resume is dispatched in the same outcome.
        let out = ex.report("web", Report::WriterStopped, 3);
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
        assert_eq!(action_kinds(&out), [ActionKind::ResumeWriter]);

        let out = ex.report("web", Report::WriterResumed, 4);
        assert_eq!(event_kinds(&out), [EventKind::SourceResumed]);
        assert_eq!(ex.outstanding("web"), None);
    }

    #[test]
    fn two_pods_proceed_independently() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 0);
        // A different Pod is not blocked by web's outstanding fence, and
        // the same step kind under a different migration is not a dup.
        let out = ex.handle_command(cmd("m2", "api", MigrationStep::FenceSource), 0);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(action_kinds(&out), [ActionKind::StopWriter]);

        // Completing api leaves web outstanding.
        let out = ex.report("api", Report::WriterStopped, 1);
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
        assert_eq!(out.events[0].pod, "api");
        assert_eq!(ex.outstanding("web"), Some(MigrationStep::FenceSource));
        assert_eq!(ex.outstanding("api"), None);
    }

    #[test]
    fn second_migration_for_same_pod_queues_behind_first() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::StartTarget), 0);
        let out = ex.handle_command(cmd("m2", "web", MigrationStep::StartTarget), 0);
        assert_eq!(out.disposition, Some(Disposition::Queued));
        let out = ex.report("web", Report::TargetStarted, 1);
        assert_eq!(event_kinds(&out), [EventKind::TargetStarted]);
        assert_eq!(out.actions[0].migration, "m2");
    }

    #[test]
    fn drain_reports_drained_when_connections_reach_zero_before_deadline() {
        let mut ex = MigrationExecutor::new();
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            100,
        );
        assert_eq!(
            action_kinds(&out),
            [ActionKind::BeginDrain { deadline_ms: 1_100 }]
        );
        let out = ex.connections("web", 3, 500);
        assert!(out.events.is_empty());
        let out = ex.connections("web", 0, 1_099);
        assert_eq!(event_kinds(&out), [EventKind::SourceDrained]);
        // No timeout afterwards.
        assert!(ex.tick(5_000, LeaseProof::default()).events.is_empty());
    }

    #[test]
    fn duplicate_drain_does_not_reset_the_deadline() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            0,
        );
        // Re-delivery (even with a different timeout) is a duplicate:
        // no new BeginDrain, deadline still 1_000 from first delivery.
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 9_999 },
            ),
            900,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());

        assert!(ex.tick(999, LeaseProof::default()).events.is_empty());
        let out = ex.tick(1_000, LeaseProof::default());
        assert_eq!(event_kinds(&out), [EventKind::DrainTimeout]);
        // Duplicate after completion re-reports the timeout.
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            2_000,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert_eq!(event_kinds(&out), [EventKind::DrainTimeout]);
        assert!(out.actions.is_empty());
    }

    #[test]
    fn drain_deadline_runs_from_dispatch_not_enqueue() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(cmd("m1", "web", MigrationStep::StartTarget), 0);
        let out = ex.handle_command(
            cmd("m1", "web", MigrationStep::DrainSource { timeout_ms: 100 }),
            0,
        );
        assert_eq!(out.disposition, Some(Disposition::Queued));
        // Dispatched at t=500, so the deadline is 600, not 100.
        let out = ex.report("web", Report::TargetStarted, 500);
        assert_eq!(
            action_kinds(&out),
            [ActionKind::BeginDrain { deadline_ms: 600 }]
        );
        assert!(ex.tick(599, LeaseProof::default()).events.is_empty());
        assert_eq!(
            event_kinds(&ex.tick(600, LeaseProof::default())),
            [EventKind::DrainTimeout]
        );
    }

    #[test]
    fn connections_reaching_zero_at_deadline_report_timeout_not_drained() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(
            cmd("m1", "web", MigrationStep::DrainSource { timeout_ms: 100 }),
            0,
        );
        let out = ex.connections("web", 0, 100);
        assert_eq!(event_kinds(&out), [EventKind::DrainTimeout]);
    }

    #[test]
    fn restore_cancels_drain_and_stale_timeout_is_ignored() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            0,
        );
        // Restore does not queue behind the drain; it cancels it.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::RestoreSourceTargets), 100);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(action_kinds(&out), [ActionKind::RestoreTargets]);
        assert!(out.events.is_empty(), "cancelled drain reports nothing");

        let out = ex.report("web", Report::TargetsRestored, 110);
        assert_eq!(event_kinds(&out), [EventKind::SourceTargetsRestored]);

        // The stale deadline never fires, and connections hitting zero
        // later report nothing either.
        assert!(ex.tick(10_000, LeaseProof::default()).events.is_empty());
        assert!(ex.connections("web", 0, 10_000).events.is_empty());

        // A delayed duplicate drain is acked without re-draining the
        // restored source and without a drained/timeout event.
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            10_001,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert!(out.events.is_empty());
    }

    #[test]
    fn restore_drops_queued_stop_of_same_migration() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            0,
        );
        // Stale queued stop behind the drain.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StopSource), 1);
        assert_eq!(out.disposition, Some(Disposition::Queued));
        ex.handle_command(cmd("m1", "web", MigrationStep::RestoreSourceTargets), 2);
        // Restore completes: the queued stop must not dispatch onto the
        // restored source.
        let out = ex.report("web", Report::TargetsRestored, 3);
        assert!(out.actions.is_empty());
        assert_eq!(ex.outstanding("web"), None);
    }

    #[test]
    fn stale_stop_redelivered_after_restore_completes_is_duplicate() {
        let mut ex = MigrationExecutor::new();
        ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            0,
        );
        // Stop queued behind the drain, then restore cancels the drain
        // and drops the queued stop.
        ex.handle_command(cmd("m1", "web", MigrationStep::StopSource), 1);
        ex.handle_command(cmd("m1", "web", MigrationStep::RestoreSourceTargets), 2);
        ex.report("web", Report::TargetsRestored, 3);

        // A delayed duplicate of the dropped stop must not stop the
        // restored source.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StopSource), 4);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert!(out.events.is_empty());
        assert_eq!(ex.outstanding("web"), None);
    }

    #[test]
    fn late_first_stop_and_drain_after_restore_are_duplicates() {
        let mut ex = MigrationExecutor::new();
        // Restore lands before any drain/stop delivery for m1 (abort
        // before the drain step was delivered).
        ex.handle_command(cmd("m1", "web", MigrationStep::RestoreSourceTargets), 0);
        ex.report("web", Report::TargetsRestored, 1);

        // First deliveries arriving only now are stale: the planner
        // never emits them after a restore (Aborted is terminal).
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StopSource), 2);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            3,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(ex.outstanding("web"), None);
    }

    #[test]
    fn restore_drops_queued_drain_behind_unrelated_step() {
        let mut ex = MigrationExecutor::new();
        // Unrelated step outstanding; m1's drain queues behind it.
        ex.handle_command(cmd("m2", "web", MigrationStep::StartTarget), 0);
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            1,
        );
        assert_eq!(out.disposition, Some(Disposition::Queued));
        // Restore queues behind the unrelated step, but the queued
        // drain must be dropped, not dispatched ahead of it.
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::RestoreSourceTargets), 2);
        assert_eq!(out.disposition, Some(Disposition::Queued));

        let out = ex.report("web", Report::TargetStarted, 3);
        assert_eq!(action_kinds(&out), [ActionKind::RestoreTargets]);
        let out = ex.report("web", Report::TargetsRestored, 4);
        assert!(out.actions.is_empty());
        assert_eq!(ex.outstanding("web"), None);

        // And a stale re-delivery of the dropped drain stays a duplicate.
        let out = ex.handle_command(
            cmd(
                "m1",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            5,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
    }

    #[test]
    fn start_and_stop_steps_report_their_events() {
        let mut ex = MigrationExecutor::new();
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StartTarget), 0);
        assert_eq!(action_kinds(&out), [ActionKind::StartTarget]);
        assert_eq!(
            event_kinds(&ex.report("web", Report::TargetStarted, 1)),
            [EventKind::TargetStarted]
        );
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StopSource), 2);
        assert_eq!(action_kinds(&out), [ActionKind::StopSource]);
        assert_eq!(
            event_kinds(&ex.report("web", Report::SourceStopped, 3)),
            [EventKind::SourceStopped]
        );

        let mut ex = MigrationExecutor::new();
        let out = ex.handle_command(cmd("m1", "web", MigrationStep::StopTarget), 0);
        assert_eq!(action_kinds(&out), [ActionKind::StopTarget]);
        assert_eq!(
            event_kinds(&ex.report("web", Report::TargetStopped, 1)),
            [EventKind::TargetStopped]
        );
    }

    /// Deliver and complete one fence step for `migration` on `pod`.
    fn complete_fence(ex: &mut MigrationExecutor, migration: &str, pod: &str) {
        let out = ex.handle_command(cmd(migration, pod, MigrationStep::FenceSource), 0);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        let out = ex.report(pod, Report::WriterStopped, 1);
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
    }

    #[test]
    fn dedupe_state_is_capped_and_oldest_entry_is_evicted_first() {
        let mut ex = MigrationExecutor::new();
        let total = MAX_COMPLETED_DEDUPE_ENTRIES + 5;
        for i in 0..total {
            complete_fence(&mut ex, &format!("m{i}"), "web");
            assert!(ex.completed_dedupe_len() <= MAX_COMPLETED_DEDUPE_ENTRIES);
        }
        assert_eq!(ex.completed_dedupe_len(), MAX_COMPLETED_DEDUPE_ENTRIES);

        // A recent entry still dedupes and re-reports its event.
        let recent = format!("m{}", total - 1);
        let out = ex.handle_command(cmd(&recent, "web", MigrationStep::FenceSource), 2);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);

        // The oldest entries were evicted: m0's re-delivery is treated
        // as new and re-executes instead of deduping.
        let out = ex.handle_command(cmd("m0", "web", MigrationStep::FenceSource), 3);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(action_kinds(&out), [ActionKind::StopWriter]);
    }

    #[test]
    fn entry_of_migration_with_active_step_survives_eviction_pressure() {
        let mut ex = MigrationExecutor::new();
        // m-active completes a fence (its dedupe entry is the oldest),
        // then keeps a step active on web.
        complete_fence(&mut ex, "m-active", "web");
        let out = ex.handle_command(cmd("m-active", "web", MigrationStep::StartTarget), 2);
        assert_eq!(out.disposition, Some(Disposition::Accepted));

        // Far more completions than the cap, all on another Pod.
        for i in 0..MAX_COMPLETED_DEDUPE_ENTRIES + 10 {
            complete_fence(&mut ex, &format!("filler{i}"), "api");
        }
        assert_eq!(ex.completed_dedupe_len(), MAX_COMPLETED_DEDUPE_ENTRIES);

        // The oldest filler was evicted, but m-active's older entry was
        // protected by its active step: a late duplicate fence is still
        // a duplicate, not queued as new work behind the start.
        let out = ex.handle_command(cmd("filler0", "api", MigrationStep::FenceSource), 3);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        ex.report("api", Report::WriterStopped, 4);
        let out = ex.handle_command(cmd("m-active", "web", MigrationStep::FenceSource), 5);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
    }

    #[test]
    fn entry_of_migration_with_queued_step_survives_eviction_pressure() {
        let mut ex = MigrationExecutor::new();
        // m-queued completes a fence, then queues a resume behind an
        // unrelated migration's active step on the same Pod.
        complete_fence(&mut ex, "m-queued", "web");
        ex.handle_command(cmd("m-block", "web", MigrationStep::StartTarget), 2);
        let out = ex.handle_command(cmd("m-queued", "web", MigrationStep::ResumeSource), 3);
        assert_eq!(out.disposition, Some(Disposition::Queued));

        for i in 0..MAX_COMPLETED_DEDUPE_ENTRIES + 10 {
            complete_fence(&mut ex, &format!("filler{i}"), "api");
        }

        // m-queued's fence entry survived: the duplicate is acked with
        // its event re-reported, not queued behind the resume.
        let out = ex.handle_command(cmd("m-queued", "web", MigrationStep::FenceSource), 4);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
    }

    #[test]
    fn restore_records_superseded_steps_only_once_restore_is_in_flight() {
        let mut ex = MigrationExecutor::new();
        // m-r completes its drain first, so its dedupe entry is the
        // oldest in the map.
        let out = ex.handle_command(
            cmd(
                "m-r",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            0,
        );
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        let out = ex.connections("web", 0, 1);
        assert_eq!(event_kinds(&out), [EventKind::SourceDrained]);

        // Fill the dedupe map exactly to the cap with other migrations.
        for i in 0..MAX_COMPLETED_DEDUPE_ENTRIES - 1 {
            complete_fence(&mut ex, &format!("filler{i}"), "api");
        }
        assert_eq!(ex.completed_dedupe_len(), MAX_COMPLETED_DEDUPE_ENTRIES);

        // Delivering the restore records the absent StopSource entry,
        // which pushes the map past the cap and triggers an eviction.
        // The restore is dispatched before that recording, so m-r is
        // in flight and its older drain entry is protected: a filler
        // is evicted instead and the map stays at the cap. (Recording
        // before dispatch would evict m-r's drain entry, the oldest.)
        let out = ex.handle_command(cmd("m-r", "web", MigrationStep::RestoreSourceTargets), 2);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(ex.completed_dedupe_len(), MAX_COMPLETED_DEDUPE_ENTRIES);

        // A late duplicate drain is still a duplicate with its real
        // completion event re-reported, not re-executed (or queued
        // behind the restore) on the restored source.
        let out = ex.handle_command(
            cmd(
                "m-r",
                "web",
                MigrationStep::DrainSource { timeout_ms: 1_000 },
            ),
            3,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceDrained]);

        // The evicted entry was the oldest filler, not m-r's drain.
        let out = ex.handle_command(cmd("filler0", "api", MigrationStep::FenceSource), 4);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
    }

    /// Build a v1 snapshot by hand from (migration, step code, event
    /// code) entries, for inputs no live executor would produce.
    fn craft_snapshot(entries: &[(&str, u8, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(DEDUPE_SNAPSHOT_MAGIC);
        out.push(DEDUPE_SNAPSHOT_VERSION);
        out.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for (migration, step, event) in entries {
            out.extend_from_slice(&(migration.len() as u32).to_be_bytes());
            out.extend_from_slice(migration.as_bytes());
            out.push(*step);
            out.push(*event);
        }
        out
    }

    #[test]
    fn restored_dedupe_dedupes_redelivered_completed_steps() {
        let mut ex = MigrationExecutor::new();
        complete_fence(&mut ex, "m1", "web");
        // A restore supersedes m2's drain/stop: no-event entries.
        ex.handle_command(cmd("m2", "web", MigrationStep::RestoreSourceTargets), 2);
        ex.report("web", Report::TargetsRestored, 3);
        // An active step is not part of the snapshot.
        ex.handle_command(cmd("m3", "web", MigrationStep::StartTarget), 4);
        let snapshot = ex.snapshot_completed_dedupe();

        let mut restored = MigrationExecutor::new();
        restored.restore_completed_dedupe(&snapshot).unwrap();
        assert_eq!(restored.completed_dedupe_len(), ex.completed_dedupe_len());

        // Completed step: duplicate, no action, completion re-reported.
        let out = restored.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 10);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert_eq!(event_kinds(&out), [EventKind::SourceFenced]);
        // Superseded drain: duplicate with no event, never re-drains.
        let out = restored.handle_command(
            cmd("m2", "web", MigrationStep::DrainSource { timeout_ms: 5 }),
            11,
        );
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        assert!(out.actions.is_empty());
        assert!(out.events.is_empty());
        // The merely-active step was not snapshotted: re-delivery is
        // new work for the restarted executor (planner re-drives it).
        let out = restored.handle_command(cmd("m3", "web", MigrationStep::StartTarget), 12);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
        assert_eq!(action_kinds(&out), [ActionKind::StartTarget]);
    }

    #[test]
    fn snapshot_round_trips_byte_identically_and_deterministically() {
        let mut ex = MigrationExecutor::new();
        // Empty state round-trips too.
        let empty = ex.snapshot_completed_dedupe();
        let mut restored = MigrationExecutor::new();
        restored.restore_completed_dedupe(&empty).unwrap();
        assert_eq!(restored.snapshot_completed_dedupe(), empty);

        complete_fence(&mut ex, "m-longer-id", "web");
        ex.handle_command(cmd("m2", "api", MigrationStep::StopSource), 2);
        ex.report("api", Report::SourceStopped, 3);
        let snapshot = ex.snapshot_completed_dedupe();
        assert_eq!(snapshot, ex.snapshot_completed_dedupe(), "deterministic");

        let mut restored = MigrationExecutor::new();
        restored.restore_completed_dedupe(&snapshot).unwrap();
        assert_eq!(restored.snapshot_completed_dedupe(), snapshot);
    }

    #[test]
    fn corrupt_snapshots_are_rejected_with_state_unchanged() {
        let mut ex = MigrationExecutor::new();
        complete_fence(&mut ex, "keep", "web");
        let before = ex.snapshot_completed_dedupe();
        let valid = craft_snapshot(&[("m1", 0, 1)]);

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        let mut bad_version = valid.clone();
        bad_version[4] = DEDUPE_SNAPSHOT_VERSION + 1;
        let mut bad_count = valid.clone();
        bad_count[8] = 2; // declares 2 entries, holds 1
        let mut trailing = valid.clone();
        trailing.push(0);
        let cases: Vec<(Vec<u8>, DedupeSnapshotError)> = vec![
            (Vec::new(), DedupeSnapshotError::BadMagic),
            (b"FLMD".to_vec(), DedupeSnapshotError::Truncated),
            (bad_magic, DedupeSnapshotError::BadMagic),
            (
                bad_version,
                DedupeSnapshotError::UnsupportedVersion(DEDUPE_SNAPSHOT_VERSION + 1),
            ),
            (bad_count, DedupeSnapshotError::Truncated),
            // Cut inside the entry's id / codes.
            (
                valid[..valid.len() - 1].to_vec(),
                DedupeSnapshotError::Truncated,
            ),
            (trailing, DedupeSnapshotError::TrailingBytes),
            (
                craft_snapshot(&[("m1", 99, 1)]),
                DedupeSnapshotError::InvalidStepKind(99),
            ),
            (
                craft_snapshot(&[("m1", 0, 99)]),
                DedupeSnapshotError::InvalidEventKind(99),
            ),
            // A fence can never complete with TargetStarted, and a
            // fence entry always carries its event.
            (
                craft_snapshot(&[("m1", 0, 3)]),
                DedupeSnapshotError::InvalidEventKind(3),
            ),
            (
                craft_snapshot(&[("m1", 0, 0)]),
                DedupeSnapshotError::InvalidEventKind(0),
            ),
            (
                craft_snapshot(&[("m1", 0, 1), ("m1", 0, 1)]),
                DedupeSnapshotError::DuplicateEntry,
            ),
            (
                vec![0u8; MAX_DEDUPE_SNAPSHOT_BYTES + 1],
                DedupeSnapshotError::TooLarge {
                    len: MAX_DEDUPE_SNAPSHOT_BYTES + 1,
                },
            ),
        ];
        for (bytes, expected) in cases {
            assert_eq!(ex.restore_completed_dedupe(&bytes), Err(expected));
            assert_eq!(
                ex.snapshot_completed_dedupe(),
                before,
                "state unchanged after rejected restore"
            );
        }
        // Non-UTF-8 migration id.
        let mut bad_utf8 = craft_snapshot(&[("m1", 0, 1)]);
        bad_utf8[DEDUPE_SNAPSHOT_HEADER_LEN + 4] = 0xff;
        assert_eq!(
            ex.restore_completed_dedupe(&bad_utf8),
            Err(DedupeSnapshotError::InvalidMigrationId)
        );
        assert_eq!(ex.snapshot_completed_dedupe(), before);
    }

    #[test]
    fn restore_trims_entries_past_the_cap_oldest_first() {
        // More entries than the cap (as an in-flight-protected writer
        // could produce): the oldest are trimmed, the cap holds.
        let total = MAX_COMPLETED_DEDUPE_ENTRIES + 5;
        let ids: Vec<String> = (0..total).map(|i| format!("m{i}")).collect();
        let entries: Vec<(&str, u8, u8)> = ids.iter().map(|id| (id.as_str(), 0, 1)).collect();
        let mut ex = MigrationExecutor::new();
        ex.restore_completed_dedupe(&craft_snapshot(&entries))
            .unwrap();
        assert_eq!(ex.completed_dedupe_len(), MAX_COMPLETED_DEDUPE_ENTRIES);

        // Newest survived and dedupes; the trimmed oldest is new work.
        let newest = format!("m{}", total - 1);
        let out = ex.handle_command(cmd(&newest, "web", MigrationStep::FenceSource), 0);
        assert_eq!(out.disposition, Some(Disposition::Duplicate));
        let out = ex.handle_command(cmd("m0", "web", MigrationStep::FenceSource), 1);
        assert_eq!(out.disposition, Some(Disposition::Accepted));
    }

    #[test]
    fn eviction_order_after_restore_matches_without_restore() {
        let mut original = MigrationExecutor::new();
        for i in 0..MAX_COMPLETED_DEDUPE_ENTRIES {
            complete_fence(&mut original, &format!("m{i}"), "web");
        }
        let mut restored = MigrationExecutor::new();
        restored
            .restore_completed_dedupe(&original.snapshot_completed_dedupe())
            .unwrap();

        // One more completion in each evicts the same oldest entry.
        complete_fence(&mut original, "m-new", "web");
        complete_fence(&mut restored, "m-new", "web");
        assert_eq!(
            restored.snapshot_completed_dedupe(),
            original.snapshot_completed_dedupe()
        );
        for ex in [&mut original, &mut restored] {
            let out = ex.handle_command(cmd("m1", "web", MigrationStep::FenceSource), 2);
            assert_eq!(out.disposition, Some(Disposition::Duplicate));
            let out = ex.handle_command(cmd("m0", "web", MigrationStep::FenceSource), 3);
            assert_eq!(out.disposition, Some(Disposition::Accepted));
        }
    }

    #[test]
    fn stale_reports_are_ignored() {
        let mut ex = MigrationExecutor::new();
        // No outstanding step at all.
        assert!(ex.report("web", Report::WriterStopped, 0).events.is_empty());
        ex.handle_command(cmd("m1", "web", MigrationStep::StartTarget), 0);
        // Report for a different step than the outstanding one.
        let out = ex.report("web", Report::WriterStopped, 1);
        assert!(out.events.is_empty());
        assert_eq!(ex.outstanding("web"), Some(MigrationStep::StartTarget));
        // Connection counts with no drain outstanding do nothing.
        assert!(ex.connections("web", 0, 1).events.is_empty());
    }
}
