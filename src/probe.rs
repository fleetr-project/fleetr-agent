//! Readiness and liveness probes: scheduling, execution and the Pod status
//! decision.
//!
//! [`ProbeTracker::tick`] is the one entry point. Like
//! [`crate::lease::LeaseRenewer`] it reads no clock (the caller passes
//! `now_ms`); the only I/O is behind the [`ProbeRunner`] trait, so tests
//! inject results. Probes never run on the tick: a due probe is dispatched
//! to a worker thread and its result is collected on a later tick, so a
//! probe that hits its timeout cannot delay the tick (or lease renewal).
//! At most `ProbeConfig::max_concurrent_probes` probes run at once; a due
//! probe past that bound is skipped for this round (not queued) and retried
//! on a later tick. A result is applied only to the container incarnation
//! that dispatched it: if the Pod/container was deleted, recreated with a
//! different spec, network mode or Pod IP, or stopped for a restart while
//! the probe ran, the stale result is dropped. Per tick it
//!
//! 1. collects finished probe results and dispatches the probes that are
//!    due against containers that are running with the wanted spec,
//! 2. turns consecutive liveness failures into a restart request (a `Stop`
//!    op, with the restart counted and delayed by the same
//!    [`RestartTracker`] backoff as a crash), and
//! 3. computes the new [`PodStatus`] of every Pod bound to this Node.
//!
//! Decision rules (documented defaults in [`ProbeConfig`]):
//! - A Pod is `Running` + `ready` only when every container is running with
//!   the wanted spec and every readiness probe currently passes. A failing
//!   readiness probe flips `ready` back to false without restarting.
//! - A Pod whose containers are not all running keeps its phase and is not
//!   ready (`Pending` stays `Pending`).
//! - **Terminal condition**: a container needs a restart (it exited, or its
//!   liveness probe crossed the threshold) while its restart count already
//!   is `max_restarts`. The Pod becomes `Failed`; no restart is requested.
//!   [`crate::sync::plan`] ignores `Failed` Pods, so once the caller stores
//!   the returned status in the Pod passed to `plan`, the containers are
//!   stopped and never started again.
//! - **Restart policy** (`spec.restartPolicy`): a terminal exit is not
//!   restarted. Under `Never` a non-zero exit fails the Pod at once; when
//!   every container has exited with code 0 under `Never` or `OnFailure`
//!   the Pod is `Succeeded`. A container that completed (exit 0 under
//!   `OnFailure`) while others still run is left exited and the Pod
//!   stays in its phase until the rest finish. A liveness failure under
//!   `Never` also fails the Pod instead of restarting the container.
//!
//! An `Exec` probe runs through the [`ExecExecutor`] injected into
//! [`ExecProbeRunner`]: exit code 0 passes, a non-zero exit, a timeout or an
//! executor error fails with the reason preserved. With no executor
//! configured (plain [`NetProbeRunner`], or
//! [`ExecProbeRunner::without_executor`]) an `Exec` probe fails explicitly
//! instead of silently succeeding, so such a Pod is never ready and a
//! liveness probe restarts it until its budget is spent.
//!
//! Wiring note: the caller must store the returned status (notably the
//! terminal `Failed`/`Succeeded`) in the Pods it passes to
//! `plan_with_backoff` *before* planning, and remember a terminal
//! decision until the API lists it: once the stored phase stops the
//! containers, the exit that decided it is no longer listed, so a Pod
//! the API still shows as `Running` would otherwise be started again.
//!
//! Probes dial the Pod IP the runtime reports for the Pod's containers.
//! `host_network` Pods (and containers adopted from before Pod networking
//! existed, which report no Pod IP) are probed on `127.0.0.1` instead.
// Probe state is keyed by the runtime-reported per-run incarnation id
// (RunningContainer::incarnation), so a same-spec container restarted
// under the same Pod uid between two ticks drops the previous run's
// state and any result dispatched for it. The fleetr binary's runtime
// listing fills a fresh non-zero incarnation per start and persists it
// across agent restarts (fleetr-project/fleetr#254); incarnation 0
// means unknown (adopted, or recorded before incarnations existed) and
// keeps the old behaviour, where such a restart stays
// indistinguishable.

use crate::backoff::RestartTracker;
use crate::sync::{
    same_container_spec, wanted, ContainerKey, ContainerState, Op, RunningContainer,
};
use fleetr_api::types::{Container, Pod, PodPhase, PodStatus, Probe, RestartPolicy};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

/// Default probe timing and thresholds. A probe's own
/// `period_ms`/`timeout_ms`/`success_threshold`/`failure_threshold`
/// fields (fleetr-api#125) override these per probe; a `None` field
/// falls back to the value here. `max_restarts` and
/// `max_concurrent_probes` stay global.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeConfig {
    /// Time between two runs of one probe. The first run is immediate.
    pub period_ms: u64,
    /// A probe that has not finished after this long fails.
    pub timeout_ms: u64,
    /// Consecutive successes before a container becomes ready.
    pub readiness_success_threshold: u32,
    /// Consecutive failures before a ready container becomes not ready.
    pub readiness_failure_threshold: u32,
    /// Consecutive liveness failures that request a restart.
    pub liveness_failure_threshold: u32,
    /// Restart budget: a container that needs another restart after this many
    /// restarts makes the Pod `Failed`. The count resets to zero after a
    /// continuous run of at least `BackoffConfig::stable_ms` (10 minutes by
    /// default), so only crashes inside that window spend the budget.
    pub max_restarts: u32,
    /// Bound on probes running on worker threads at once. A due probe past
    /// the bound is skipped for this round (never queued unboundedly) and
    /// retried on a later tick. Values below 1 are treated as 1.
    pub max_concurrent_probes: usize,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        ProbeConfig {
            period_ms: 10_000,
            timeout_ms: 1_000,
            readiness_success_threshold: 1,
            readiness_failure_threshold: 1,
            liveness_failure_threshold: 3,
            max_restarts: 5,
            max_concurrent_probes: 32,
        }
    }
}

/// The timing one probe actually runs with: its own fields where set,
/// the [`ProbeConfig`] defaults where `None`. The failure-threshold
/// default depends on the kind (readiness vs liveness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EffectiveProbe {
    period_ms: u64,
    timeout_ms: u64,
    success_threshold: u32,
    failure_threshold: u32,
}

fn effective_probe(cfg: &ProbeConfig, kind: Kind, probe: &Probe) -> EffectiveProbe {
    let (period_ms, timeout_ms, success_threshold, failure_threshold) = match probe {
        Probe::Tcp {
            period_ms,
            timeout_ms,
            success_threshold,
            failure_threshold,
            ..
        }
        | Probe::Http {
            period_ms,
            timeout_ms,
            success_threshold,
            failure_threshold,
            ..
        }
        | Probe::Exec {
            period_ms,
            timeout_ms,
            success_threshold,
            failure_threshold,
            ..
        } => (
            *period_ms,
            *timeout_ms,
            *success_threshold,
            *failure_threshold,
        ),
    };
    EffectiveProbe {
        period_ms: period_ms.unwrap_or(cfg.period_ms),
        timeout_ms: timeout_ms.unwrap_or(cfg.timeout_ms),
        success_threshold: success_threshold.unwrap_or(cfg.readiness_success_threshold),
        failure_threshold: failure_threshold.unwrap_or(match kind {
            Kind::Readiness => cfg.readiness_failure_threshold,
            Kind::Liveness => cfg.liveness_failure_threshold,
        }),
    }
}

/// Result of one probe run: `Err` carries the reason.
pub type ProbeResult = Result<(), String>;

/// Executes a probe against a container on a worker thread. The default is
/// [`NetProbeRunner`]. Implementations must be safe to call concurrently
/// from several threads; a panic is caught and counted as a probe failure.
pub trait ProbeRunner: Send + Sync {
    /// Run `probe` against the container at `host` (the Pod IP, or
    /// `127.0.0.1` for `host_network` Pods).
    fn run(&self, key: &ContainerKey, host: IpAddr, probe: &Probe, timeout_ms: u64) -> ProbeResult;
}

/// Executes an `Exec` probe command inside a container: the seam between
/// this crate and the runtime's namespace-entry exec (fleetr-runtime#61),
/// injected so this crate gains no fleetr-runtime dependency. The fleetr
/// binary provides the implementation: its OCI runtime hands the agent
/// an executor backed by the runtime's namespace-entry exec
/// (fleetr-project/fleetr#256).
///
/// `Ok` carries the command's exit code; `Err` carries the reason the
/// command could not run to completion (timeout, container not running,
/// namespace entry refused, ...), preserved in the probe failure.
/// Implementations must bound the command by `timeout_ms` and be safe to
/// call concurrently from several threads.
pub trait ExecExecutor: Send + Sync {
    fn exec(&self, key: &ContainerKey, command: &[String], timeout_ms: u64) -> Result<i32, String>;
}

impl<F> ExecExecutor for F
where
    F: Fn(&ContainerKey, &[String], u64) -> Result<i32, String> + Send + Sync,
{
    fn exec(&self, key: &ContainerKey, command: &[String], timeout_ms: u64) -> Result<i32, String> {
        self(key, command, timeout_ms)
    }
}

/// [`NetProbeRunner`] plus an injected [`ExecExecutor`] for `Exec` probes:
/// `Tcp`/`Http` behave exactly as [`NetProbeRunner`], an `Exec` probe runs
/// its command through the executor keyed by [`ContainerKey`], bounded by
/// the probe timeout. Exit code 0 passes; a non-zero exit, a timeout or an
/// executor error fails with the reason preserved. With no executor
/// ([`ExecProbeRunner::without_executor`]) an `Exec` probe fails explicitly
/// rather than silently succeeding.
#[derive(Clone, Default)]
pub struct ExecProbeRunner {
    exec: Option<Arc<dyn ExecExecutor>>,
}

impl std::fmt::Debug for ExecProbeRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecProbeRunner")
            .field("exec", &self.exec.as_ref().map(|_| "<executor>"))
            .finish()
    }
}

impl ExecProbeRunner {
    pub fn new(exec: Arc<dyn ExecExecutor>) -> Self {
        ExecProbeRunner { exec: Some(exec) }
    }

    /// No executor: `Exec` probes fail explicitly (same as
    /// [`NetProbeRunner`]), `Tcp`/`Http` still run.
    pub fn without_executor() -> Self {
        ExecProbeRunner { exec: None }
    }
}

impl ProbeRunner for ExecProbeRunner {
    fn run(&self, key: &ContainerKey, host: IpAddr, probe: &Probe, timeout_ms: u64) -> ProbeResult {
        match probe {
            Probe::Exec { command, .. } => {
                let Some(exec) = &self.exec else {
                    return Err(NO_EXECUTOR.into());
                };
                if command.is_empty() {
                    return Err("exec: empty command".into());
                }
                match exec.exec(key, command, timeout_ms.max(1)) {
                    Ok(0) => Ok(()),
                    Ok(code) => Err(format!("exec: exit code {code}")),
                    Err(reason) => Err(format!("exec: {reason}")),
                }
            }
            Probe::Tcp { .. } | Probe::Http { .. } => {
                NetProbeRunner.run(key, host, probe, timeout_ms)
            }
        }
    }
}

/// Failure reason for an `Exec` probe with no executor configured.
const NO_EXECUTOR: &str = "unsupported: no exec executor configured";

/// Std-only runner: `Tcp` connects, `Http` sends a `GET` and accepts a 2xx or
/// 3xx status line (no TLS, no redirect following). `Exec` fails explicitly:
/// use [`ExecProbeRunner`] with an injected [`ExecExecutor`] to run it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NetProbeRunner;

impl ProbeRunner for NetProbeRunner {
    fn run(
        &self,
        _key: &ContainerKey,
        host: IpAddr,
        probe: &Probe,
        timeout_ms: u64,
    ) -> ProbeResult {
        let timeout = Duration::from_millis(timeout_ms.max(1));
        match probe {
            Probe::Tcp { port, .. } => connect(host, *port, timeout).map(|_| ()),
            Probe::Http { path, port, .. } => {
                let mut s = connect(host, *port, timeout)?;
                let req =
                    format!("GET {path} HTTP/1.0\r\nHost: {host}\r\nConnection: close\r\n\r\n");
                s.write_all(req.as_bytes())
                    .map_err(|e| format!("write: {e}"))?;
                let mut buf = [0u8; 64];
                let mut n = 0;
                // Read until the status line is complete (or the peer stops).
                while n < buf.len() && !buf[..n].contains(&b'\n') {
                    match s.read(&mut buf[n..]) {
                        Ok(0) => break,
                        Ok(k) => n += k,
                        Err(e) => return Err(format!("read: {e}")),
                    }
                }
                let line = String::from_utf8_lossy(&buf[..n]);
                let code: u16 = line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|c| c.parse().ok())
                    .ok_or_else(|| format!("malformed status line {:?}", line.lines().next()))?;
                if (200..400).contains(&code) {
                    Ok(())
                } else {
                    Err(format!("status {code}"))
                }
            }
            Probe::Exec { .. } => Err(NO_EXECUTOR.into()),
        }
    }
}

fn connect(host: IpAddr, port: u16, timeout: Duration) -> Result<TcpStream, String> {
    let s = TcpStream::connect_timeout(&SocketAddr::new(host, port), timeout)
        .map_err(|e| format!("connect: {e}"))?;
    s.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    Ok(s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Readiness,
    Liveness,
}

#[derive(Debug, Clone)]
struct State {
    /// The container spec the state belongs to; a different wanted spec (or
    /// a flipped `host_network`) or a container that is not running drops
    /// the state.
    spec: Container,
    host_network: bool,
    /// Probe target when the state was created; a different Pod IP means a
    /// recreated container, so the state (and any in-flight result for it)
    /// is dropped.
    host: IpAddr,
    /// Runtime-reported per-run incarnation id of the container this
    /// state belongs to (0 = unknown). A different non-zero incarnation
    /// under the same key is a restarted container: the state is dropped.
    /// An unknown (0) report never drops state, so listings that cannot
    /// report one behave exactly as before the field existed.
    incarnation: u64,
    /// Internal id, unique per state creation. A worker result carries
    /// the generation it was dispatched for and is dropped when it no
    /// longer matches, so a result never lands on a recreated container.
    generation: u64,
    next_due_ms: u64,
    /// When the probe was last dispatched (`None` before the first
    /// run). A period change recomputes `next_due_ms` from here, so
    /// the new period applies to the current interval instead of
    /// only from the next dispatch.
    last_dispatch_ms: Option<u64>,
    /// Effective period `next_due_ms` was computed with; a different
    /// effective period on a later tick triggers the recomputation.
    period_ms: u64,
    /// A tick found the probe due but could not dispatch it (the
    /// concurrency bound was reached, or the previous run was still
    /// in flight). Such a probe stays due: a period change must not
    /// postpone it, unlike a probe whose due time merely arrived
    /// between ticks, where a lengthened period still applies.
    overdue: bool,
    successes: u32,
    failures: u32,
    /// Readiness verdict (always false for liveness states).
    ready: bool,
}

/// What one [`ProbeTracker::tick`] decided.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProbeOutcome {
    /// `Stop` ops for containers whose liveness probe failed past the
    /// threshold, sorted by key. Run them together with the normal plan; the
    /// restart is counted and delayed by the [`RestartTracker`].
    pub ops: Vec<Op>,
    /// New status per Pod name, for every Pod bound to this Node that is
    /// `Pending` or `Running`. The caller writes back the ones that differ.
    pub status: BTreeMap<String, PodStatus>,
}

/// One finished probe run, sent back from its worker thread.
struct Completion {
    key: ContainerKey,
    kind: Kind,
    generation: u64,
    ok: bool,
}

/// Probe state for all containers of a Node. In-memory only: after an agent
/// restart every probe starts from scratch (a Pod is not ready until its
/// probe passes again).
#[derive(Debug)]
pub struct ProbeTracker {
    cfg: ProbeConfig,
    states: BTreeMap<(ContainerKey, Kind), State>,
    /// Dispatched probes whose result has not been collected yet, by the
    /// generation they were dispatched for. Counts toward the concurrency
    /// bound even when the state is already gone (the stale result is
    /// dropped on collection).
    in_flight: BTreeMap<(ContainerKey, Kind), u64>,
    next_generation: u64,
    tx: Sender<Completion>,
    rx: Receiver<Completion>,
    /// Worker threads still running (dispatched minus finished), shared
    /// with the workers so callers can observe load without ticking.
    running: Arc<AtomicUsize>,
}

impl Default for ProbeTracker {
    fn default() -> Self {
        ProbeTracker::new(ProbeConfig::default())
    }
}

impl ProbeTracker {
    pub fn new(cfg: ProbeConfig) -> Self {
        let (tx, rx) = channel();
        ProbeTracker {
            cfg,
            states: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            next_generation: 1,
            tx,
            rx,
            running: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Probes currently executing on worker threads.
    pub fn probes_running(&self) -> usize {
        self.running.load(Ordering::SeqCst)
    }

    /// Number of tracked probes (for leak tests).
    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Collect finished probes, dispatch due ones to worker threads and
    /// decide statuses; see the module docs. Never blocks on a probe.
    pub fn tick(
        &mut self,
        node: &str,
        pods: &[Pod],
        running: &[RunningContainer],
        restarts: &mut RestartTracker,
        runner: &Arc<dyn ProbeRunner>,
        now_ms: u64,
    ) -> ProbeOutcome {
        let want = wanted(node, pods);
        // The containers that are up with exactly the wanted spec and
        // network mode.
        let live_entry = |k: &ContainerKey| {
            running.iter().find(|r| {
                r.key.matches(k)
                    && r.state == ContainerState::Running
                    && want.get(k).is_some_and(|w| {
                        same_container_spec(&r.spec, &w.container)
                            && r.host_network == w.host_network
                    })
            })
        };
        let live = |k: &ContainerKey| live_entry(k).is_some();
        // Probe target: the Pod IP, except `host_network` Pods live in the
        // host namespace. A non-host container reporting no Pod IP is a
        // legacy adopted container from before Pod networking, so it is
        // still reachable on loopback.
        let host_of = |k: &ContainerKey| {
            live_entry(k).map(|entry| {
                if entry.host_network {
                    IpAddr::V4(Ipv4Addr::LOCALHOST)
                } else {
                    entry
                        .pod_ip
                        .map_or(IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V4)
                }
            })
        };
        self.states.retain(|(k, _), s| {
            want.get(k).is_some_and(|w| {
                same_container_spec(&s.spec, &w.container)
                    && s.host_network == w.host_network
                    && host_of(k) == Some(s.host)
                    // A restarted run reports a fresh incarnation: drop
                    // the old run's counters, and with them (via the
                    // generation check below) any result dispatched for
                    // it. Incarnation 0 is unknown and never drops.
                    && live_entry(k).is_some_and(|e| {
                        e.incarnation == 0 || e.incarnation == s.incarnation
                    })
            })
        });

        // Collect results finished since the last tick. A result whose
        // incarnation is gone (state dropped above, or replaced by a new
        // generation) is stale and dropped, never applied to the new
        // container.
        while let Ok(done) = self.rx.try_recv() {
            let id = (done.key, done.kind);
            if self.in_flight.get(&id) == Some(&done.generation) {
                self.in_flight.remove(&id);
            }
            if let Some(st) = self.states.get_mut(&id) {
                if st.generation == done.generation {
                    // Judge the result by the probe's current effective
                    // thresholds: a timing change since dispatch takes
                    // effect without resetting the counts. The probe is
                    // present whenever its state survived the retain
                    // above; fall back to the config defaults if not.
                    let eff = want
                        .get(&id.0)
                        .and_then(|w| match done.kind {
                            Kind::Readiness => w.container.readiness.as_ref(),
                            Kind::Liveness => w.container.liveness.as_ref(),
                        })
                        .map_or_else(
                            || EffectiveProbe {
                                period_ms: self.cfg.period_ms,
                                timeout_ms: self.cfg.timeout_ms,
                                success_threshold: self.cfg.readiness_success_threshold,
                                failure_threshold: match done.kind {
                                    Kind::Readiness => self.cfg.readiness_failure_threshold,
                                    Kind::Liveness => self.cfg.liveness_failure_threshold,
                                },
                            },
                            |probe| effective_probe(&self.cfg, done.kind, probe),
                        );
                    record(&eff, done.kind, st, done.ok);
                }
            }
        }

        // A container observed running (or exited, with the exit not yet
        // accounted for) after a stable run earns a fresh restart budget
        // before the budget checks below; the probe tick runs before
        // `plan_with_backoff` would observe the same state.
        for (key, w) in &want {
            let observed = running.iter().any(|r| {
                r.key.matches(key)
                    && same_container_spec(&r.spec, &w.container)
                    && r.host_network == w.host_network
            });
            if observed {
                restarts.reset_if_stable(key, now_ms);
            }
        }

        let mut restart_keys: Vec<ContainerKey> = Vec::new();
        for (key, w) in &want {
            let spec = &w.container;
            let Some(host) = host_of(key) else {
                continue;
            };
            let incarnation = live_entry(key).map_or(0, |e| e.incarnation);
            for (kind, probe) in [
                (Kind::Readiness, &spec.readiness),
                (Kind::Liveness, &spec.liveness),
            ] {
                let Some(probe) = probe else { continue };
                let eff = effective_probe(&self.cfg, kind, probe);
                let id = (key.clone(), kind);
                if !self.states.contains_key(&id) {
                    let generation = self.next_generation;
                    self.next_generation += 1;
                    self.states.insert(
                        id.clone(),
                        State {
                            spec: spec.clone(),
                            host_network: w.host_network,
                            host,
                            incarnation,
                            generation,
                            next_due_ms: now_ms,
                            last_dispatch_ms: None,
                            period_ms: eff.period_ms,
                            overdue: false,
                            successes: 0,
                            failures: 0,
                            ready: false,
                        },
                    );
                }
                // Dispatch when due, unless this probe is already running
                // or the concurrency bound is reached; a skipped probe
                // stays due and is retried next tick, never queued. The
                // period runs from dispatch, as it ran from the start of
                // the synchronous run before.
                let dispatch = {
                    let st = self.states.get_mut(&id).expect("just inserted");
                    // A timing-only spec change keeps the state; store
                    // the current spec so later comparisons see it.
                    st.spec = spec.clone();
                    // A period change applies to the current interval:
                    // recompute the due time from the last dispatch, so
                    // shrinking dispatches once `last + new period` is
                    // reached and lengthening holds the probe until
                    // then. A probe that is already due (skipped by the
                    // concurrency bound or still in flight) is never
                    // postponed by the recomputation.
                    if st.period_ms != eff.period_ms {
                        if let Some(last) = st.last_dispatch_ms {
                            if !st.overdue {
                                st.next_due_ms = last.saturating_add(eff.period_ms);
                            }
                        }
                        st.period_ms = eff.period_ms;
                    }
                    // Re-evaluate the readiness verdict against the
                    // existing counts every tick, so a threshold change
                    // takes effect without another probe run (liveness
                    // already re-evaluates below). The counts are
                    // mutually exclusive: `record` zeroes the other.
                    if kind == Kind::Readiness {
                        if st.successes > 0 && st.successes >= eff.success_threshold {
                            st.ready = true;
                        }
                        if st.failures > 0 && st.failures >= eff.failure_threshold {
                            st.ready = false;
                        }
                    }
                    if now_ms >= st.next_due_ms
                        && !self.in_flight.contains_key(&id)
                        && self.in_flight.len() < self.cfg.max_concurrent_probes.max(1)
                    {
                        st.last_dispatch_ms = Some(now_ms);
                        st.period_ms = eff.period_ms;
                        st.overdue = false;
                        st.next_due_ms = now_ms.saturating_add(eff.period_ms);
                        Some(st.generation)
                    } else {
                        if now_ms >= st.next_due_ms {
                            st.overdue = true;
                        }
                        None
                    }
                };
                if let Some(generation) = dispatch {
                    self.in_flight.insert(id.clone(), generation);
                    self.dispatch(
                        runner,
                        ProbeJob {
                            key: key.clone(),
                            kind,
                            generation,
                            host,
                            probe: probe.clone(),
                            timeout_ms: eff.timeout_ms,
                        },
                    );
                }
                let st = self.states.get(&id).expect("just inserted");
                if kind == Kind::Liveness && st.failures >= eff.failure_threshold {
                    restart_keys.push(key.clone());
                }
            }
        }

        // A container past its liveness threshold: restart it, or give up.
        let mut ops = Vec::new();
        let mut failed_keys: Vec<ContainerKey> = Vec::new();
        for key in restart_keys {
            if want[&key].restart_policy == RestartPolicy::Never
                || restarts.restart_count(&key) >= self.cfg.max_restarts
            {
                // `Never` restarts nothing, liveness kills included.
                failed_keys.push(key);
            } else {
                restarts.request_restart(&key, &want[&key], now_ms);
                self.states.remove(&(key.clone(), Kind::Liveness));
                self.states.remove(&(key.clone(), Kind::Readiness));
                // Stop the container as the runtime reports it: an
                // adopted container carries an empty uid, and stopping
                // it under the wanted uid would not find it.
                let stop_key = live_entry(&key).map_or_else(|| key.clone(), |r| r.key.clone());
                ops.push(Op::Stop(stop_key));
            }
        }
        // Exited containers whose restart budget is spent, and terminal
        // failures under `Never`. A terminal exit 0 spends no budget.
        for (key, w) in &want {
            let exit_code = running.iter().find_map(|r| match r.state {
                ContainerState::Exited { code }
                    if r.key.matches(key)
                        && same_container_spec(&r.spec, &w.container)
                        && r.host_network == w.host_network =>
                {
                    Some(code)
                }
                _ => None,
            });
            if let Some(code) = exit_code {
                let terminal_failure = w.restart_policy == RestartPolicy::Never && code != 0;
                let budget_spent = w.restart_policy.restarts_on_exit(code)
                    && restarts.restart_count(key) >= self.cfg.max_restarts;
                if terminal_failure || budget_spent {
                    failed_keys.push(key.clone());
                }
            }
        }

        let mut status = BTreeMap::new();
        for pod in pods.iter().filter(|p| {
            p.spec.node_name.as_deref() == Some(node)
                && matches!(p.status.phase, PodPhase::Pending | PodPhase::Running)
        }) {
            let name = &pod.metadata.name;
            let failed = failed_keys.iter().any(|k| &k.pod == name);
            // Every container exited 0 under a policy that does not
            // restart exit 0: the Pod completed. (`Always` restarts
            // exit 0, so it never reaches `Succeeded` this way.)
            let succeeded = !failed
                && pod.spec.restart_policy != RestartPolicy::Always
                && !pod.spec.containers.is_empty()
                && pod.spec.containers.iter().all(|c| {
                    running.iter().any(|r| {
                        r.key.pod == *name
                            && (r.key.uid.is_empty() || r.key.uid == pod.metadata.uid)
                            && r.key.container == c.name
                            && r.state == ContainerState::Exited { code: 0 }
                            && same_container_spec(&r.spec, c)
                            && r.host_network == pod.spec.host_network
                    })
                });
            let all_live = pod.spec.containers.iter().all(|c| {
                live(&ContainerKey {
                    pod: name.clone(),
                    uid: pod.metadata.uid.clone(),
                    container: c.name.clone(),
                })
            });
            // The Pod IP its running containers report; `host_network` Pods
            // have none, and a `Failed` Pod's address is released.
            let pod_ip = if failed || succeeded || pod.spec.host_network {
                None
            } else {
                running
                    .iter()
                    .filter(|r| {
                        &r.key.pod == name
                            && (r.key.uid.is_empty() || r.key.uid == pod.metadata.uid)
                            && r.state == ContainerState::Running
                            && !r.host_network
                    })
                    .find_map(|r| r.pod_ip)
                    .map(|ip| ip.to_string())
            };
            let all_ready = pod.spec.containers.iter().all(|c| {
                c.readiness.is_none()
                    || self
                        .states
                        .get(&(
                            ContainerKey {
                                pod: name.clone(),
                                uid: pod.metadata.uid.clone(),
                                container: c.name.clone(),
                            },
                            Kind::Readiness,
                        ))
                        .is_some_and(|s| s.ready)
            });
            let st = if failed {
                PodStatus {
                    phase: PodPhase::Failed,
                    ready: false,
                    pod_ip: None,
                    ..Default::default()
                }
            } else if succeeded {
                PodStatus {
                    phase: PodPhase::Succeeded,
                    ready: false,
                    pod_ip: None,
                    ..Default::default()
                }
            } else if all_live {
                PodStatus {
                    phase: PodPhase::Running,
                    ready: all_ready,
                    pod_ip,
                    ..Default::default()
                }
            } else {
                PodStatus {
                    phase: pod.status.phase,
                    ready: false,
                    pod_ip,
                    ..Default::default()
                }
            };
            status.insert(name.clone(), st);
        }

        ops.sort_by(|a, b| match (a, b) {
            (Op::Stop(a), Op::Stop(b)) => a.cmp(b),
            _ => std::cmp::Ordering::Equal,
        });
        ProbeOutcome { ops, status }
    }
}

/// One dispatched probe run, with its effective timeout.
struct ProbeJob {
    key: ContainerKey,
    kind: Kind,
    generation: u64,
    host: IpAddr,
    probe: Probe,
    timeout_ms: u64,
}

impl ProbeTracker {
    /// Run one probe on a fresh worker thread; the result comes back over
    /// the completion channel and is collected by a later tick.
    fn dispatch(&self, runner: &Arc<dyn ProbeRunner>, job: ProbeJob) {
        let ProbeJob {
            key,
            kind,
            generation,
            host,
            probe,
            timeout_ms,
        } = job;
        let runner = Arc::clone(runner);
        let tx = self.tx.clone();
        let worker_key = key.clone();
        let running = Arc::clone(&self.running);
        running.fetch_add(1, Ordering::SeqCst);
        let spawned = std::thread::Builder::new()
            .name("fleetr-probe".into())
            .spawn(move || {
                // A panicking runner is a failed probe, not a stuck
                // in-flight entry that would block re-dispatch forever.
                let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    runner.run(&worker_key, host, &probe, timeout_ms).is_ok()
                }))
                .unwrap_or(false);
                let _ = tx.send(Completion {
                    key: worker_key,
                    kind,
                    generation,
                    ok,
                });
                running.fetch_sub(1, Ordering::SeqCst);
            });
        if spawned.is_err() {
            // No thread could be started: report a failed probe through
            // the same channel so the in-flight entry is collected and
            // the failure counts like any other.
            self.running.fetch_sub(1, Ordering::SeqCst);
            let _ = self.tx.send(Completion {
                key,
                kind,
                generation,
                ok: false,
            });
        }
    }
}

fn record(eff: &EffectiveProbe, kind: Kind, st: &mut State, ok: bool) {
    if ok {
        st.successes = st.successes.saturating_add(1);
        st.failures = 0;
        if kind == Kind::Readiness && st.successes >= eff.success_threshold {
            st.ready = true;
        }
    } else {
        st.failures = st.failures.saturating_add(1);
        st.successes = 0;
        if kind == Kind::Readiness && st.failures >= eff.failure_threshold {
            st.ready = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backoff::{plan_with_backoff, BackoffConfig};
    use crate::net::PodNetwork;
    use crate::sync::{apply, fake::FakeRuntime, ContainerRuntime};
    use fleetr_api::types::{ObjectMeta, PodSpec};
    use std::collections::VecDeque;
    use std::net::TcpListener;
    use std::thread;

    const NODE: &str = "n1";

    fn fake() -> FakeRuntime {
        let mut rt = FakeRuntime::default();
        rt.ensure_network(Some(&PodNetwork::parse("10.244.0.0/24", 1500).unwrap()))
            .unwrap();
        rt
    }
    const BACKOFF: BackoffConfig = BackoffConfig {
        base_ms: 1_000,
        cap_ms: 8_000,
        stable_ms: 600_000,
    };

    /// Replays scripted results per probe kind; counts runs. Shared
    /// interior: probes run on worker threads, so every clone must draw
    /// from the same scripted sequence.
    #[derive(Clone, Default)]
    struct Script {
        inner: Arc<std::sync::Mutex<ScriptInner>>,
    }

    #[derive(Default)]
    struct ScriptInner {
        results: VecDeque<bool>,
        /// Per (container, port) queues. Probes run in parallel, so a
        /// single shared sequence cannot say which probe gets which
        /// result; tests with several scripted probes key them by target.
        by_target: BTreeMap<(String, u16), VecDeque<bool>>,
        default: bool,
        runs: usize,
        hosts: Vec<IpAddr>,
        timeouts: Vec<u64>,
    }

    impl Script {
        fn runs(&self) -> usize {
            self.inner.lock().unwrap().runs
        }

        fn hosts(&self) -> Vec<IpAddr> {
            self.inner.lock().unwrap().hosts.clone()
        }

        fn timeouts(&self) -> Vec<u64> {
            self.inner.lock().unwrap().timeouts.clone()
        }
    }

    impl ProbeRunner for Script {
        fn run(&self, k: &ContainerKey, host: IpAddr, p: &Probe, t: u64) -> ProbeResult {
            let mut inner = self.inner.lock().unwrap();
            inner.runs += 1;
            inner.hosts.push(host);
            inner.timeouts.push(t);
            let port = match p {
                Probe::Tcp { port, .. } | Probe::Http { port, .. } => *port,
                Probe::Exec { .. } => 0,
            };
            let targeted = inner
                .by_target
                .get_mut(&(k.container.clone(), port))
                .and_then(|q| q.pop_front());
            if targeted
                .or_else(|| inner.results.pop_front())
                .unwrap_or(inner.default)
            {
                Ok(())
            } else {
                Err("scripted failure".into())
            }
        }
    }

    fn script(default: bool, results: &[bool]) -> Script {
        Script {
            inner: Arc::new(std::sync::Mutex::new(ScriptInner {
                results: results.iter().copied().collect(),
                by_target: BTreeMap::new(),
                default,
                runs: 0,
                hosts: Vec::new(),
                timeouts: Vec::new(),
            })),
        }
    }

    /// Scripted results keyed by (container name, probe port).
    fn script_targets(default: bool, targets: &[(&str, u16, &[bool])]) -> Script {
        let s = script(default, &[]);
        {
            let mut inner = s.inner.lock().unwrap();
            for (container, port, results) in targets {
                inner.by_target.insert(
                    (container.to_string(), *port),
                    results.iter().copied().collect(),
                );
            }
        }
        s
    }

    fn arc(runner: &Script) -> Arc<dyn ProbeRunner> {
        Arc::new(runner.clone())
    }

    /// One settled tick at `now`: dispatch, wait for the workers, then tick
    /// again at the same `now` to collect their results. This restores the
    /// old synchronous observation point (result visible in the same pass)
    /// for tests that are not about the asynchrony itself; the raw `tick`
    /// tests below cover dispatch/collect timing explicitly.
    fn settled(
        probes: &mut ProbeTracker,
        pods: &[Pod],
        running: &[RunningContainer],
        restarts: &mut RestartTracker,
        runner: &Arc<dyn ProbeRunner>,
        now: u64,
    ) -> ProbeOutcome {
        let first = probes.tick(NODE, pods, running, restarts, runner, now);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while probes.probes_running() > 0 {
            assert!(std::time::Instant::now() < deadline, "probe worker stuck");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut out = probes.tick(NODE, pods, running, restarts, runner, now);
        let mut ops = first.ops;
        ops.extend(out.ops);
        out.ops = ops;
        out
    }

    fn tcp() -> Option<Probe> {
        Some(Probe::Tcp {
            port: 80,
            period_ms: None,
            timeout_ms: None,
            success_threshold: None,
            failure_threshold: None,
        })
    }

    fn pod(readiness: Option<Probe>, liveness: Option<Probe>) -> Pod {
        Pod {
            metadata: ObjectMeta {
                name: "p".into(),
                ..Default::default()
            },
            spec: PodSpec {
                containers: vec![Container {
                    name: "a".into(),
                    image: "img".into(),
                    readiness,
                    liveness,
                    ..Default::default()
                }],
                node_name: Some(NODE.into()),
                ..Default::default()
            },
            status: PodStatus::default(),
        }
    }

    fn key() -> ContainerKey {
        ContainerKey {
            pod: "p".into(),
            uid: String::new(),
            container: "a".into(),
        }
    }

    fn cfg() -> ProbeConfig {
        ProbeConfig {
            period_ms: 100,
            timeout_ms: 50,
            ..ProbeConfig::default()
        }
    }

    struct H {
        rt: FakeRuntime,
        restarts: RestartTracker,
        probes: ProbeTracker,
        pod: Pod,
    }

    impl H {
        fn new(pod: Pod, cfg: ProbeConfig) -> Self {
            H {
                rt: fake(),
                restarts: RestartTracker::new(BACKOFF),
                probes: ProbeTracker::new(cfg),
                pod,
            }
        }

        /// One agent pass: probes, store the status, plan with backoff, apply.
        fn tick(&mut self, now: u64, runner: &Script) -> (ProbeOutcome, Vec<Op>) {
            let pods = [self.pod.clone()];
            let out = settled(
                &mut self.probes,
                &pods,
                &self.rt.list(),
                &mut self.restarts,
                &arc(runner),
                now,
            );
            if let Some(s) = out.status.get("p") {
                self.pod.status = s.clone();
            }
            let mut ops = out.ops.clone();
            ops.extend(plan_with_backoff(
                NODE,
                std::slice::from_ref(&self.pod),
                &self.rt.list(),
                &mut self.restarts,
                now,
                true,
            ));
            // Stop each key once, like the agent would after de-duplication.
            ops.dedup();
            let failed = apply(&mut self.rt, ops.clone());
            assert!(failed.is_empty(), "{failed:?}");
            (out, ops)
        }
    }

    #[test]
    fn readiness_gates_ready_and_is_revocable() {
        let mut h = H::new(pod(tcp(), None), cfg());
        let r = script(false, &[false, true, true, false]);
        // t=0: container is started by the first pass; probes need it running.
        h.tick(0, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Pending);
        // Running but readiness failing: Running, not ready.
        h.tick(100, &r);
        assert_eq!(
            h.pod.status,
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        // Passing: ready.
        h.tick(200, &r);
        assert!(h.pod.status.ready);
        h.tick(300, &r);
        assert!(h.pod.status.ready);
        // Failing again: not ready, still Running, and no restart.
        let (out, ops) = h.tick(400, &r);
        assert_eq!(
            h.pod.status,
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        assert!(out.ops.is_empty() && ops.is_empty(), "{ops:?}");
    }

    #[test]
    fn probes_respect_the_period() {
        let mut h = H::new(pod(tcp(), None), cfg());
        let r = script(true, &[]);
        h.tick(0, &r); // start
        h.tick(10, &r); // first run: immediate
        assert_eq!(r.runs(), 1);
        h.tick(50, &r);
        h.tick(109, &r);
        assert_eq!(r.runs(), 1);
        h.tick(110, &r);
        assert_eq!(r.runs(), 2);
    }

    #[test]
    fn container_without_probes_is_ready_when_running() {
        let mut h = H::new(pod(None, None), cfg());
        let r = script(false, &[]);
        h.tick(0, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Pending);
        assert!(!h.pod.status.ready);
        h.tick(100, &r);
        assert_eq!(
            h.pod.status,
            PodStatus {
                phase: PodPhase::Running,
                ready: true,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        assert_eq!(r.runs(), 0);
        assert!(h.probes.is_empty());
    }

    #[test]
    fn readiness_thresholds_are_consecutive() {
        let c = ProbeConfig {
            readiness_success_threshold: 2,
            readiness_failure_threshold: 2,
            ..cfg()
        };
        let mut h = H::new(pod(tcp(), None), c);
        let r = script(false, &[true, false, true, true, false, true, false, false]);
        let mut seen = Vec::new();
        for i in 0..9u64 {
            h.tick(i * 100, &r);
            seen.push(h.pod.status.ready);
        }
        // tick0 starts the container; probes then: T F T T F T F F
        assert_eq!(
            seen,
            vec![false, false, false, false, true, true, true, true, false]
        );
    }

    /// fleetr-agent#43: phase/restart decision per policy and exit
    /// code, through one full agent pass (probe tick, store status,
    /// plan with backoff, apply). Fails if the policy is ignored:
    /// `Never`/`OnFailure` exit 0 would restart instead of succeeding.
    #[test]
    fn restart_policy_decides_the_terminal_phase() {
        for (policy, code, phase, restarts) in [
            (RestartPolicy::Always, 0, PodPhase::Running, true),
            (RestartPolicy::Always, 1, PodPhase::Running, true),
            (RestartPolicy::OnFailure, 0, PodPhase::Succeeded, false),
            (RestartPolicy::OnFailure, 1, PodPhase::Running, true),
            (RestartPolicy::Never, 0, PodPhase::Succeeded, false),
            (RestartPolicy::Never, 1, PodPhase::Failed, false),
        ] {
            let mut p = pod(None, None);
            p.spec.restart_policy = policy;
            let mut h = H::new(p, cfg());
            let r = script(true, &[]);
            h.tick(0, &r); // start
            h.tick(100, &r); // Running
            assert_eq!(h.pod.status.phase, PodPhase::Running);
            h.rt.exit(&key(), code);
            // First pass after the exit: a terminal phase is decided
            // here; a restart the policy allows is still in backoff.
            let (_, ops) = h.tick(200, &r);
            assert!(
                !ops.iter().any(|o| matches!(o, Op::Start { .. })),
                "{policy:?} exit {code} started without backoff: {ops:?}"
            );
            if !restarts {
                assert_eq!(h.pod.status.phase, phase, "{policy:?} exit {code}");
            }
            // Past the backoff delay the allowed restart is planned; a
            // terminal Pod is never restarted.
            let (_, ops) = h.tick(200 + BACKOFF.base_ms, &r);
            let started = ops.iter().any(|o| matches!(o, Op::Start { .. }));
            assert_eq!(started, restarts, "{policy:?} exit {code}: {ops:?}");
            // A restarted container is Running again next pass; a
            // terminal Pod keeps its phase.
            let (_, ops) = h.tick(300 + BACKOFF.base_ms, &r);
            assert_eq!(h.pod.status.phase, phase, "{policy:?} exit {code}");
            if !restarts {
                assert!(
                    !ops.iter().any(|o| matches!(o, Op::Start { .. })),
                    "{policy:?} exit {code} restarted later: {ops:?}"
                );
                assert_eq!(h.restarts.restart_count(&key()), 0);
                assert!(!h.pod.status.ready);
                assert_eq!(h.pod.status.pod_ip, None);
            } else {
                assert_eq!(h.restarts.restart_count(&key()), 1);
            }
        }
    }

    /// fleetr-agent#43, multi-container: one container completing under
    /// `OnFailure` does not succeed the Pod while another still runs,
    /// and the completed container is not restarted; the Pod succeeds
    /// when the last container exits 0.
    #[test]
    fn on_failure_pod_succeeds_only_when_every_container_completed() {
        let mut p = pod(None, None);
        p.spec.restart_policy = RestartPolicy::OnFailure;
        p.spec.containers.push(Container {
            name: "b".into(),
            image: "img".into(),
            ..Default::default()
        });
        let mut h = H::new(p, cfg());
        let r = script(true, &[]);
        h.tick(0, &r);
        h.tick(100, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Running);
        let b = ContainerKey {
            pod: "p".into(),
            uid: String::new(),
            container: "b".into(),
        };
        h.rt.exit(&key(), 0);
        let (_, ops) = h.tick(200, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Running);
        assert!(ops.is_empty(), "completed container touched: {ops:?}");
        h.rt.exit(&b, 0);
        h.tick(300, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Succeeded);
    }

    /// fleetr-agent#43: a liveness failure under `Never` fails the Pod
    /// instead of restarting the container.
    #[test]
    fn liveness_failure_under_never_fails_the_pod() {
        let mut p = pod(None, tcp());
        p.spec.restart_policy = RestartPolicy::Never;
        let c = ProbeConfig {
            liveness_failure_threshold: 1,
            ..cfg()
        };
        let mut h = H::new(p, c);
        let r = script(false, &[]);
        h.tick(0, &r); // start
        let (out, _) = h.tick(100, &r); // liveness failure
        assert!(out.ops.is_empty(), "no restart request: {:?}", out.ops);
        assert_eq!(h.pod.status.phase, PodPhase::Failed);
        let (_, ops) = h.tick(10_000, &r);
        assert!(ops.is_empty(), "never restarted: {ops:?}");
        assert_eq!(h.restarts.restart_count(&key()), 0);
    }

    #[test]
    fn liveness_restarts_once_after_threshold_via_backoff() {
        let mut h = H::new(pod(None, tcp()), cfg());
        // Threshold 3: F F T F F F -> only the last three consecutive failures count.
        let r = script(false, &[false, false, true, false, false, false]);
        h.tick(0, &r); // start
        for (i, t) in [100u64, 200, 300, 400, 500].into_iter().enumerate() {
            let (out, _) = h.tick(t, &r);
            assert!(out.ops.is_empty(), "restart too early at tick {i}");
            assert!(h
                .rt
                .list()
                .iter()
                .any(|c| c.state == ContainerState::Running));
        }
        // 3rd consecutive failure -> exactly one Stop; start is delayed.
        let (out, _) = h.tick(600, &r);
        assert_eq!(out.ops, vec![Op::Stop(key())]);
        assert!(h.rt.list().is_empty());
        assert_eq!(h.restarts.backoff_until(&key()), Some(1_600));
        let (out, ops) = h.tick(700, &r);
        assert!(out.ops.is_empty() && ops.is_empty());
        let (_, ops) = h.tick(1_600, &r);
        assert!(matches!(ops.as_slice(), [Op::Start { .. }]));
        assert_eq!(h.restarts.restart_count(&key()), 1);
        // The new container starts with fresh probe state, no immediate re-kill.
        let (out, _) = h.tick(1_700, &r);
        assert!(out.ops.is_empty());
        assert_eq!(h.restarts.restart_count(&key()), 1);
    }

    #[test]
    fn a_stop_that_was_not_applied_is_not_counted_twice() {
        let c = ProbeConfig {
            liveness_failure_threshold: 1,
            ..cfg()
        };
        let mut h = H::new(pod(None, tcp()), c);
        let r = script(false, &[]);
        h.tick(0, &r);
        let pods = [h.pod.clone()];
        let o1 = settled(
            &mut h.probes,
            &pods,
            &h.rt.list(),
            &mut h.restarts,
            &arc(&r),
            100,
        );
        assert_eq!(o1.ops, vec![Op::Stop(key())]);
        // The caller dropped the Stop: container still running.
        let o2 = settled(
            &mut h.probes,
            &pods,
            &h.rt.list(),
            &mut h.restarts,
            &arc(&r),
            300,
        );
        assert_eq!(o2.ops, vec![Op::Stop(key())]);
        h.rt.stop(&key()).unwrap();
        plan_with_backoff(NODE, &pods, &h.rt.list(), &mut h.restarts, 1_100, true);
        assert_eq!(h.restarts.restart_count(&key()), 1);
    }

    #[test]
    fn exhausted_restart_budget_fails_the_pod_and_stops_restarts() {
        let c = ProbeConfig {
            max_restarts: 2,
            ..cfg()
        };
        let mut h = H::new(pod(None, None), c);
        let r = script(true, &[]);
        let mut now = 0;
        h.tick(now, &r);
        // Two crashes are restarted.
        for expected in 1..=2 {
            h.rt.exit(&key(), 1);
            now += 10;
            h.tick(now, &r);
            now = h.restarts.backoff_until(&key()).unwrap();
            h.tick(now, &r);
            assert_eq!(h.restarts.restart_count(&key()), expected);
            h.tick(now + 1, &r); // status is decided from the listing before the plan
            assert_eq!(h.pod.status.phase, PodPhase::Running);
        }
        // The third crash exceeds the budget: Failed, container removed, no Start.
        h.rt.exit(&key(), 1);
        let (_, ops) = h.tick(now + 10, &r);
        assert_eq!(
            h.pod.status,
            PodStatus {
                phase: PodPhase::Failed,
                ready: false,
                ..Default::default()
            }
        );
        assert!(
            !ops.iter().any(|o| matches!(o, Op::Start { .. })),
            "{ops:?}"
        );
        for t in [now + 20, now + 100_000] {
            let (_, ops) = h.tick(t, &r);
            assert!(ops.is_empty(), "{ops:?}");
        }
        assert!(h.rt.list().is_empty());
        assert_eq!(h.restarts.restart_count(&key()), 0); // entry dropped with the Pod
    }

    /// Crashes spaced by stable runs never exhaust the budget: with
    /// `max_restarts = 2`, five such crashes (more than the budget) each
    /// restart and the Pod never becomes `Failed`. The same number of
    /// crashes inside the stability window does fail the Pod (see
    /// `exhausted_restart_budget_fails_the_pod_and_stops_restarts`), so this
    /// pair also fails if the reset were unconditional.
    #[test]
    fn crashes_spaced_by_stable_runs_never_fail_the_pod() {
        let c = ProbeConfig {
            max_restarts: 2,
            ..cfg()
        };
        let mut h = H::new(pod(None, None), c);
        let r = script(true, &[]);
        let mut now = 0;
        h.tick(now, &r);
        for cycle in 0..5 {
            // Run stably past the window, then crash.
            now += BACKOFF.stable_ms;
            h.tick(now, &r); // observed running: budget reset
            assert_eq!(h.restarts.restart_count(&key()), 0, "cycle {cycle}");
            h.rt.exit(&key(), 1);
            now += 10;
            let (_, ops) = h.tick(now, &r);
            assert_ne!(h.pod.status.phase, PodPhase::Failed, "cycle {cycle}");
            assert!(
                !ops.iter().any(|o| matches!(o, Op::Start { .. })),
                "restart must wait out the backoff, cycle {cycle}: {ops:?}"
            );
            now = h.restarts.backoff_until(&key()).unwrap();
            let (_, ops) = h.tick(now, &r);
            assert!(
                ops.iter().any(|o| matches!(o, Op::Start { .. })),
                "cycle {cycle}: {ops:?}"
            );
            assert_eq!(h.restarts.restart_count(&key()), 1, "cycle {cycle}");
            h.tick(now + 1, &r);
            assert_eq!(h.pod.status.phase, PodPhase::Running, "cycle {cycle}");
            now += 1;
        }
    }

    #[test]
    fn liveness_failures_past_the_budget_fail_the_pod() {
        let c = ProbeConfig {
            max_restarts: 1,
            liveness_failure_threshold: 1,
            ..cfg()
        };
        let mut h = H::new(pod(None, tcp()), c);
        let r = script(false, &[]);
        h.tick(0, &r);
        let (out, _) = h.tick(100, &r); // 1st failure -> restart
        assert_eq!(out.ops, vec![Op::Stop(key())]);
        h.tick(1_100, &r); // restarted (count 1)
        assert_eq!(h.restarts.restart_count(&key()), 1);
        let (out, ops) = h.tick(1_200, &r); // fails again, budget spent
        assert!(out.ops.is_empty());
        assert_eq!(h.pod.status.phase, PodPhase::Failed);
        assert_eq!(ops, vec![Op::Stop(key())]); // plan cleans it up, nothing starts
        assert!(h.rt.list().is_empty());
    }

    #[test]
    fn exec_probe_fails_explicitly() {
        let runner = NetProbeRunner;
        let err = runner
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Exec {
                    command: vec!["true".into()],
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                100,
            )
            .unwrap_err();
        assert!(err.contains("unsupported"), "{err}");
        // Through the tracker: an exec readiness probe never makes the Pod ready.
        struct Real(NetProbeRunner);
        impl ProbeRunner for Real {
            fn run(&self, k: &ContainerKey, host: IpAddr, p: &Probe, t: u64) -> ProbeResult {
                self.0.run(k, host, p, t)
            }
        }
        let pod = pod(
            Some(Probe::Exec {
                command: vec!["true".into()],
                period_ms: None,
                timeout_ms: None,
                success_threshold: None,
                failure_threshold: None,
            }),
            None,
        );
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let real: Arc<dyn ProbeRunner> = Arc::new(Real(runner));
        let out = settled(&mut probes, &[pod], &rt.list(), &mut rs, &real, 0);
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
    }

    /// Fake [`ExecExecutor`]: records every call, replays one scripted
    /// result. Shared interior because probes run on worker threads.
    #[derive(Clone, Default)]
    struct FakeExec {
        inner: Arc<std::sync::Mutex<FakeExecInner>>,
    }

    #[derive(Default)]
    struct FakeExecInner {
        calls: Vec<(ContainerKey, Vec<String>, u64)>,
        result: Option<Result<i32, String>>,
    }

    impl FakeExec {
        fn returning(result: Result<i32, String>) -> Self {
            let fake = FakeExec::default();
            fake.inner.lock().unwrap().result = Some(result);
            fake
        }

        fn calls(&self) -> Vec<(ContainerKey, Vec<String>, u64)> {
            self.inner.lock().unwrap().calls.clone()
        }
    }

    impl ExecExecutor for FakeExec {
        fn exec(
            &self,
            key: &ContainerKey,
            command: &[String],
            timeout_ms: u64,
        ) -> Result<i32, String> {
            let mut inner = self.inner.lock().unwrap();
            inner
                .calls
                .push((key.clone(), command.to_vec(), timeout_ms));
            inner.result.clone().unwrap_or(Ok(0))
        }
    }

    fn exec_probe() -> Probe {
        Probe::Exec {
            command: vec!["/bin/check".into(), "--ready".into()],
            period_ms: None,
            timeout_ms: None,
            success_threshold: None,
            failure_threshold: None,
        }
    }

    /// fleetr-agent#47: with an executor injected, an `Exec` probe runs
    /// through it (key, command and timeout passed through) and exit 0
    /// passes, so the Pod becomes ready. Fails on the old implementation,
    /// where `Exec` always failed.
    #[test]
    fn exec_probe_runs_through_injected_executor() {
        let exec_fake = FakeExec::returning(Ok(0));
        let runner = ExecProbeRunner::new(Arc::new(exec_fake.clone()));
        assert!(runner
            .run(&key(), IpAddr::V4(Ipv4Addr::LOCALHOST), &exec_probe(), 50)
            .is_ok());
        assert_eq!(
            exec_fake.calls(),
            vec![(
                key(),
                vec!["/bin/check".to_string(), "--ready".to_string()],
                50
            )]
        );
        // Through the tracker: a passing exec readiness probe makes the
        // Pod ready (cfg timeout is 50 ms, which the executor must see).
        let pod = pod(Some(exec_probe()), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let runner: Arc<dyn ProbeRunner> = Arc::new(runner);
        let out = settled(&mut probes, &[pod], &rt.list(), &mut rs, &runner, 0);
        assert_eq!(out.status["p"].phase, PodPhase::Running);
        assert!(out.status["p"].ready, "{:?}", out.status["p"]);
        assert_eq!(exec_fake.calls().len(), 2);
        assert_eq!(exec_fake.calls()[1].2, 50);
    }

    /// fleetr-agent#47: non-zero exit, executor error and timeout all fail
    /// the probe, with distinct preserved reasons.
    #[test]
    fn exec_probe_failures_keep_distinct_reasons() {
        let run = |result: Result<i32, String>| {
            ExecProbeRunner::new(Arc::new(FakeExec::returning(result)))
                .run(&key(), IpAddr::V4(Ipv4Addr::LOCALHOST), &exec_probe(), 50)
                .unwrap_err()
        };
        let exit = run(Ok(3));
        assert!(exit.contains("exit code 3"), "{exit}");
        let error = run(Err("container not running".into()));
        assert!(error.contains("container not running"), "{error}");
        let timeout = run(Err("timeout after 50ms".into()));
        assert!(timeout.contains("timeout"), "{timeout}");
        assert_ne!(exit, error);
        assert_ne!(exit, timeout);
        assert_ne!(error, timeout);
    }

    /// fleetr-agent#47: no executor configured still fails explicitly
    /// (never silently succeeds), and an empty command never reaches the
    /// executor.
    #[test]
    fn exec_probe_without_executor_fails_explicitly() {
        let err = ExecProbeRunner::without_executor()
            .run(&key(), IpAddr::V4(Ipv4Addr::LOCALHOST), &exec_probe(), 50)
            .unwrap_err();
        assert!(err.contains("unsupported"), "{err}");
        let fake = FakeExec::returning(Ok(0));
        let err = ExecProbeRunner::new(Arc::new(fake.clone()))
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Exec {
                    command: vec![],
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                50,
            )
            .unwrap_err();
        assert!(err.contains("empty command"), "{err}");
        assert!(fake.calls().is_empty());
    }

    /// fleetr-agent#47: `Tcp`/`Http` delegate to [`NetProbeRunner`]
    /// unchanged and never touch the executor.
    #[test]
    fn exec_runner_delegates_net_probes() {
        let fake = FakeExec::returning(Ok(0));
        let runner = ExecProbeRunner::new(Arc::new(fake.clone()));
        let closed = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        assert!(runner
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Tcp {
                    port: closed,
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                500,
            )
            .is_err());
        assert!(fake.calls().is_empty());
    }

    /// Accept connections and answer with `reply` (None: accept and stay silent).
    fn serve(reply: Option<&'static str>) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        thread::spawn(move || {
            let mut held = Vec::new();
            for s in l.incoming() {
                let Ok(mut s) = s else { break };
                if let Some(r) = reply {
                    let mut buf = [0u8; 256];
                    let _ = s.read(&mut buf);
                    assert!(buf.starts_with(b"GET /healthz HTTP/1.0\r\n"));
                    let _ = s.write_all(r.as_bytes());
                } else {
                    held.push(s); // never answer
                }
            }
        });
        port
    }

    #[test]
    fn tcp_runner_connects_or_fails() {
        let r = NetProbeRunner;
        let port = serve(Some("HTTP/1.0 200 OK\r\n\r\n"));
        assert!(r
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Tcp {
                    port,
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                500
            )
            .is_ok());
        let closed = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        assert!(r
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Tcp {
                    port: closed,
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                500
            )
            .is_err());
    }

    #[test]
    fn http_runner_judges_the_status_line() {
        let r = NetProbeRunner;
        let http = |port| Probe::Http {
            path: "/healthz".into(),
            port,
            period_ms: None,
            timeout_ms: None,
            success_threshold: None,
            failure_threshold: None,
        };
        for (reply, ok) in [
            ("HTTP/1.1 200 OK\r\n\r\n", true),
            ("HTTP/1.1 302 Found\r\nLocation: /x\r\n\r\n", true),
            ("HTTP/1.1 199 Odd\r\n\r\n", false),
            ("HTTP/1.1 400 Bad Request\r\n\r\n", false),
            ("HTTP/1.1 404 Not Found\r\n\r\n", false),
            ("HTTP/1.1 500 Oops\r\n\r\n", false),
            ("garbage\r\n\r\n", false),
        ] {
            let port = serve(Some(reply));
            assert_eq!(
                r.run(&key(), IpAddr::V4(Ipv4Addr::LOCALHOST), &http(port), 500)
                    .is_ok(),
                ok,
                "{reply}"
            );
        }
    }

    #[test]
    fn http_runner_times_out_on_a_silent_server() {
        let r = NetProbeRunner;
        let port = serve(None);
        let start = std::time::Instant::now();
        let err = r
            .run(
                &key(),
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                &Probe::Http {
                    path: "/healthz".into(),
                    port,
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                },
                150,
            )
            .unwrap_err();
        assert!(err.starts_with("read"), "{err}");
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    fn multi_pod(name: &str, node: &str, containers: Vec<Container>) -> Pod {
        Pod {
            metadata: ObjectMeta {
                name: name.into(),
                ..Default::default()
            },
            spec: PodSpec {
                containers,
                node_name: Some(node.into()),
                ..Default::default()
            },
            status: PodStatus::default(),
        }
    }

    fn ctr(name: &str, readiness: Option<Probe>) -> Container {
        Container {
            name: name.into(),
            image: "img".into(),
            readiness,
            ..Default::default()
        }
    }

    fn ck(pod: &str, c: &str) -> ContainerKey {
        ContainerKey {
            pod: pod.into(),
            uid: String::new(),
            container: c.into(),
        }
    }

    #[test]
    fn failing_readiness_never_restarts() {
        let mut h = H::new(pod(tcp(), None), cfg());
        let r = script(false, &[]);
        h.tick(0, &r);
        // Many more failures than the liveness threshold (3), over many periods.
        for i in 1..=10u64 {
            let (out, ops) = h.tick(i * 100, &r);
            assert!(out.ops.is_empty() && ops.is_empty(), "tick {i}: {ops:?}");
        }
        assert_eq!(r.runs(), 10);
        assert_eq!(h.restarts.restart_count(&key()), 0);
        assert_eq!(h.rt.list().len(), 1);
        assert_eq!(
            h.pod.status,
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
    }

    #[test]
    fn pod_is_ready_only_when_every_container_is_ready_and_running() {
        // "a" has a passing readiness probe, "b" a failing one.
        let pod = multi_pod("p", NODE, vec![ctr("a", tcp()), ctr("b", tcp())]);
        let mut rt = fake();
        let mut rs = RestartTracker::new(BACKOFF);
        let mut probes = ProbeTracker::new(cfg());
        // Only "a" runs: not Running (Pending stays Pending), not ready.
        rt.start(&ck("p", "a"), &pod.spec.containers[0], false)
            .unwrap();
        let ok = script(true, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            0,
        );
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Pending,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        // Both run; "a" passes, "b" fails (keyed by container: the probes
        // run in parallel, so dispatch order says nothing).
        rt.start(&ck("p", "b"), &pod.spec.containers[1], false)
            .unwrap();
        let mixed = script_targets(true, &[("a", 80, &[true]), ("b", 80, &[false])]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &arc(&mixed),
            100,
        );
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        // Both pass: ready.
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            200,
        );
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Running,
                ready: true,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        // "b" exits: no longer Running+ready (phase kept, not ready).
        rt.exit(&ck("p", "b"), 1);
        let mut pod2 = pod.clone();
        pod2.status.phase = PodPhase::Running;
        let out = settled(&mut probes, &[pod2], &rt.list(), &mut rs, &arc(&ok), 300);
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
        // A probe-less sibling does not make a failing container ready.
        let pod3 = multi_pod("q", NODE, vec![ctr("a", tcp()), ctr("b", None)]);
        let mut rt = fake();
        for c in &pod3.spec.containers {
            rt.start(&ck("q", &c.name), c, false).unwrap();
        }
        let bad = script(false, &[]);
        let mut probes = ProbeTracker::new(cfg());
        let out = settled(&mut probes, &[pod3], &rt.list(), &mut rs, &arc(&bad), 0);
        assert!(!out.status["q"].ready);
    }

    #[test]
    fn budget_failure_is_scoped_to_its_pod_and_node() {
        let c = ProbeConfig {
            max_restarts: 0,
            ..cfg()
        };
        let sick = multi_pod("sick", NODE, vec![ctr("a", None)]);
        let well = multi_pod("well", NODE, vec![ctr("a", None)]);
        let other = multi_pod("other", "n2", vec![ctr("a", None)]);
        let pods = [sick, well, other];
        let mut rt = fake();
        let mut rs = RestartTracker::new(BACKOFF);
        let mut probes = ProbeTracker::new(c);
        let r = script(true, &[]);
        for p in &pods {
            rt.start(&ck(&p.metadata.name, "a"), &p.spec.containers[0], false)
                .unwrap();
        }
        rt.exit(&ck("sick", "a"), 1);
        let out = settled(&mut probes, &pods, &rt.list(), &mut rs, &arc(&r), 0);
        assert_eq!(
            out.status["sick"],
            PodStatus {
                phase: PodPhase::Failed,
                ready: false,
                ..Default::default()
            }
        );
        assert_eq!(
            out.status["well"],
            PodStatus {
                phase: PodPhase::Running,
                ready: true,
                pod_ip: Some("10.244.0.3".into()),
                ..Default::default()
            }
        );
        assert!(!out.status.contains_key("other"));
        assert_eq!(out.status.len(), 2);
    }

    #[test]
    fn spec_change_resets_probe_state_and_ignores_the_old_container() {
        let old = pod(tcp(), None);
        let mut rt = fake();
        let mut rs = RestartTracker::new(BACKOFF);
        let mut probes = ProbeTracker::new(cfg());
        rt.start(&key(), &old.spec.containers[0], false).unwrap();
        let ok = script(true, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&old),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            0,
        );
        assert!(out.status["p"].ready);
        assert_eq!(probes.len(), 1);
        // The wanted spec changes; the runtime still lists the old container.
        let mut new = old.clone();
        new.spec.containers[0].image = "img2".into();
        let runs = ok.runs();
        let out = settled(
            &mut probes,
            std::slice::from_ref(&new),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            1_000,
        );
        assert_eq!(ok.runs(), runs, "no probe against the old-spec container");
        assert!(!out.status["p"].ready);
        assert!(probes.is_empty());
        // The new container is not ready until its own probe passes.
        rt.stop(&key()).unwrap();
        rt.start(&key(), &new.spec.containers[0], false).unwrap();
        let bad = script(false, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&new),
            &rt.list(),
            &mut rs,
            &arc(&bad),
            2_000,
        );
        assert!(!out.status["p"].ready);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&new),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            3_000,
        );
        assert!(out.status["p"].ready);
    }

    #[test]
    fn a_failed_pod_stays_failed_even_if_its_container_is_still_listed() {
        let mut p = pod(tcp(), tcp());
        p.status.phase = PodPhase::Failed;
        let mut rt = fake();
        rt.start(&key(), &p.spec.containers[0], false).unwrap();
        let mut rs = RestartTracker::new(BACKOFF);
        let mut probes = ProbeTracker::new(cfg());
        let r = script(true, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&p),
            &rt.list(),
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(out.status.is_empty(), "{:?}", out.status);
        assert!(out.ops.is_empty());
        assert_eq!(r.runs(), 0);
        assert!(probes.is_empty());
    }

    #[test]
    fn pod_is_not_ready_on_the_tick_that_stops_its_container() {
        let c = ProbeConfig {
            liveness_failure_threshold: 1,
            ..cfg()
        };
        let mut h = H::new(
            pod(
                tcp(),
                Some(Probe::Tcp {
                    port: 81,
                    period_ms: None,
                    timeout_ms: None,
                    success_threshold: None,
                    failure_threshold: None,
                }),
            ),
            c,
        );
        // Readiness (port 80) always passes; liveness (port 81) passes
        // once, then fails. Keyed by port: the probes run in parallel.
        let r = script_targets(true, &[("a", 81, &[true, false])]);
        h.tick(0, &r); // start
        h.tick(100, &r); // readiness ok, liveness ok
        assert!(h.pod.status.ready);
        let (out, _) = h.tick(200, &r); // readiness ok, liveness fails
        assert_eq!(out.ops, vec![Op::Stop(key())]);
        assert_eq!(
            out.status["p"],
            PodStatus {
                phase: PodPhase::Running,
                ready: false,
                pod_ip: Some("10.244.0.2".into()),
                ..Default::default()
            }
        );
    }

    #[test]
    fn container_replaced_between_ticks_does_not_inherit_probe_state() {
        let old = pod(tcp(), None);
        let mut new = old.clone();
        new.spec.containers[0].image = "img2".into();
        let mut rt = fake();
        let mut rs = RestartTracker::new(BACKOFF);
        let mut probes = ProbeTracker::new(cfg());
        rt.start(&key(), &old.spec.containers[0], false).unwrap();
        let ok = script(true, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&old),
            &rt.list(),
            &mut rs,
            &arc(&ok),
            0,
        );
        assert!(out.status["p"].ready);
        // Stop + Start with the new spec happen between two ticks, so the
        // tracker never sees the old container under the new wanted spec. The
        // old probe is not due yet (period 100), but its state must be gone.
        rt.stop(&key()).unwrap();
        rt.start(&key(), &new.spec.containers[0], false).unwrap();
        let bad = script(false, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&new),
            &rt.list(),
            &mut rs,
            &arc(&bad),
            10,
        );
        assert_eq!(bad.runs(), 1, "fresh state: the probe runs at once");
        assert!(!out.status["p"].ready);
    }

    #[test]
    fn editing_the_spec_of_a_pod_with_a_spent_budget_does_not_fail_it() {
        let c = ProbeConfig {
            max_restarts: 2,
            ..cfg()
        };
        let mut h = H::new(pod(None, None), c);
        let r = script(true, &[]);
        let mut now = 0;
        h.tick(now, &r);
        for _ in 1..=2 {
            h.rt.exit(&key(), 1);
            now += 10;
            h.tick(now, &r);
            now = h.restarts.backoff_until(&key()).unwrap();
            h.tick(now, &r);
        }
        assert_eq!(h.restarts.restart_count(&key()), 2);
        // A third crash, and the image is fixed before the agent sees it.
        h.rt.exit(&key(), 1);
        h.pod.spec.containers[0].image = "v2".into();
        h.tick(now + 10, &r);
        assert_ne!(h.pod.status.phase, PodPhase::Failed);
        h.tick(now + 20, &r);
        assert_eq!(h.pod.status.phase, PodPhase::Running);
        assert_eq!(h.rt.list()[0].spec.image, "v2");
    }

    #[test]
    fn state_follows_the_container_lifecycle() {
        let mut h = H::new(pod(tcp(), tcp()), cfg());
        let r = script(true, &[]);
        h.tick(0, &r);
        h.tick(100, &r);
        assert_eq!(h.probes.len(), 2);
        assert!(h.pod.status.ready);
        // A crash drops the state, so a restarted container is not ready until
        // its probe passes again.
        h.rt.exit(&key(), 1);
        h.tick(150, &r);
        assert!(h.probes.is_empty());
        assert!(!h.pod.status.ready);
        // Pod gone: no leak.
        let mut empty = Vec::<Pod>::new();
        empty.clear();
        let out = h
            .probes
            .tick(NODE, &empty, &h.rt.list(), &mut h.restarts, &arc(&r), 200);
        assert!(out.status.is_empty() && h.probes.is_empty());
    }

    #[test]
    fn probes_dial_the_pod_ip_and_status_reports_it() {
        let pod = pod(tcp(), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let out = settled(&mut probes, &[pod], &rt.list(), &mut rs, &arc(&r), 0);
        assert_eq!(r.hosts(), vec!["10.244.0.2".parse::<IpAddr>().unwrap()]);
        assert_eq!(out.status["p"].pod_ip.as_deref(), Some("10.244.0.2"));
        assert!(out.status["p"].ready);
    }

    #[test]
    fn host_network_pods_are_probed_on_loopback_with_no_pod_ip() {
        let mut pod = pod(tcp(), None);
        pod.spec.host_network = true;
        let mut rt = FakeRuntime::default(); // no slice needed at all
        rt.start(&key(), &pod.spec.containers[0], true).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let out = settled(&mut probes, &[pod], &rt.list(), &mut rs, &arc(&r), 0);
        assert_eq!(r.hosts(), vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]);
        assert_eq!(out.status["p"].pod_ip, None);
        assert!(out.status["p"].ready);
    }

    #[test]
    fn legacy_adopted_container_without_pod_ip_is_probed_on_loopback() {
        // A container adopted from before Pod networking: not host_network,
        // but the runtime reports no Pod IP for it.
        let pod = pod(tcp(), None);
        let running = vec![RunningContainer {
            key: key(),
            spec: pod.spec.containers[0].clone(),
            state: ContainerState::Running,
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }];
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let out = settled(&mut probes, &[pod], &running, &mut rs, &arc(&r), 0);
        assert_eq!(r.hosts(), vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]);
        assert_eq!(out.status["p"].pod_ip, None);
        assert!(out.status["p"].ready);
    }

    #[test]
    fn failed_status_clears_the_pod_ip() {
        let c = ProbeConfig {
            max_restarts: 0,
            ..cfg()
        };
        let mut h = H::new(pod(tcp(), None), c);
        let r = script(true, &[]);
        h.tick(0, &r); // start
        h.tick(100, &r); // running + ready, with a Pod IP
        assert_eq!(h.pod.status.pod_ip.as_deref(), Some("10.244.0.2"));
        h.rt.exit(&key(), 1);
        h.tick(200, &r); // budget spent: Failed, address released
        assert_eq!(h.pod.status.phase, PodPhase::Failed);
        assert_eq!(h.pod.status.pod_ip, None);
    }

    #[test]
    fn host_network_flip_drops_probe_state() {
        let mut pod = pod(tcp(), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(out.status["p"].ready);
        assert_eq!(probes.len(), 1);
        // Flip the mode: the old-mode container no longer counts as live,
        // its probe state is dropped and nothing is probed.
        pod.spec.host_network = true;
        let out = settled(&mut probes, &[pod], &rt.list(), &mut rs, &arc(&r), 1_000);
        assert_eq!(r.runs(), 1);
        assert!(probes.is_empty());
        assert!(!out.status["p"].ready);
        assert_eq!(out.status["p"].pod_ip, None);
    }

    /// A runner whose first call waits until released (with a timeout so a
    /// broken test cannot hang the suite), then succeeds. Later calls
    /// succeed at once. Counts started calls.
    struct Gate {
        state: Arc<(std::sync::Mutex<GateInner>, std::sync::Condvar)>,
    }

    #[derive(Default)]
    struct GateInner {
        started: usize,
        released: bool,
    }

    impl Gate {
        fn new() -> Self {
            Gate {
                state: Arc::new((
                    std::sync::Mutex::new(GateInner::default()),
                    std::sync::Condvar::new(),
                )),
            }
        }

        fn started(&self) -> usize {
            self.state.0.lock().unwrap().started
        }

        fn release(&self) {
            let (lock, cvar) = &*self.state;
            lock.lock().unwrap().released = true;
            cvar.notify_all();
        }

        fn wait_started(&self, n: usize) {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while self.started() < n {
                assert!(std::time::Instant::now() < deadline, "probe never started");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl ProbeRunner for Gate {
        fn run(&self, _k: &ContainerKey, _h: IpAddr, _p: &Probe, _t: u64) -> ProbeResult {
            let (lock, cvar) = &*self.state;
            let mut inner = lock.lock().unwrap();
            inner.started += 1;
            // Only the first call blocks; it stands in for a probe that
            // runs far past the tick budget (up to its timeout).
            if inner.started == 1 {
                let (guard, _) = cvar
                    .wait_timeout_while(inner, Duration::from_secs(30), |i| !i.released)
                    .unwrap();
                inner = guard;
                if !inner.released {
                    return Err("gate never released".into());
                }
            }
            Ok(())
        }
    }

    fn wait_idle(probes: &ProbeTracker) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while probes.probes_running() > 0 {
            assert!(std::time::Instant::now() < deadline, "probe worker stuck");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_blocking_probe_does_not_delay_the_tick_and_lands_on_a_later_one() {
        let pod = pod(tcp(), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let gate = Arc::new(Gate::new());
        let runner: Arc<dyn ProbeRunner> = gate.clone();
        // The probe blocks far past any tick budget; tick must return
        // promptly anyway (on the synchronous implementation this call
        // would not return until the gate is released).
        let start = std::time::Instant::now();
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            0,
        );
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "tick blocked on the probe"
        );
        assert!(!out.status["p"].ready, "no result yet, not ready");
        gate.wait_started(1);
        assert_eq!(probes.probes_running(), 1);
        // A tick while it runs neither blocks nor re-dispatches it.
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            10,
        );
        assert!(!out.status["p"].ready);
        assert_eq!(gate.started(), 1, "in-flight probe is not dispatched twice");
        gate.release();
        wait_idle(&probes);
        // The result is applied on the next tick, without a new dispatch
        // (the period runs from the first dispatch).
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            20,
        );
        assert!(out.status["p"].ready);
        assert_eq!(gate.started(), 1);
    }

    #[test]
    fn a_stale_result_after_delete_and_recreate_is_dropped() {
        let pod = pod(tcp(), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let gate = Arc::new(Gate::new());
        let runner: Arc<dyn ProbeRunner> = gate.clone();
        // Dispatch a readiness probe that blocks, then delete the Pod and
        // recreate the same container (same spec) while it runs.
        probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            0,
        );
        gate.wait_started(1);
        rt.stop(&key()).unwrap();
        let out = probes.tick(NODE, &[], &rt.list(), &mut rs, &runner, 10);
        assert!(out.status.is_empty() && probes.is_empty());
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        // Observe the recreate while the old probe is still running: the
        // new incarnation gets fresh state (a new generation), but its own
        // probe cannot dispatch yet because the old one is still in flight
        // for the same key. This ordering is what exercises the generation
        // check at collection: when the stale success lands, a state for
        // the key exists and only the generation mismatch drops it.
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            20,
        );
        assert!(!out.status["p"].ready);
        assert_eq!(probes.len(), 1, "new incarnation state exists");
        assert_eq!(gate.started(), 1, "old probe still in flight, no dispatch");
        gate.release();
        wait_idle(&probes);
        // The old incarnation's success must not make the new container
        // ready; instead its own probe is dispatched at once (fresh state,
        // still due) in the tick that collects and drops the stale result.
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            30,
        );
        assert!(
            !out.status["p"].ready,
            "stale result applied to the new incarnation"
        );
        wait_idle(&probes);
        assert_eq!(gate.started(), 2, "the new incarnation probes for itself");
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            40,
        );
        assert!(out.status["p"].ready);
    }

    /// The one container of `pod` as the runtime reports it, running with
    /// the wanted spec and Pod IP, under run `incarnation`.
    fn reported(pod: &Pod, incarnation: u64) -> Vec<RunningContainer> {
        vec![RunningContainer {
            key: key(),
            spec: pod.spec.containers[0].clone(),
            state: ContainerState::Running,
            pod_ip: Some("10.244.0.2".parse().unwrap()),
            host_network: false,
            incarnation,
        }]
    }

    /// fleetr-agent#49: liveness failures counted against one run do not
    /// count against the next run of the same container (same Pod uid,
    /// spec and Pod IP, fresh incarnation): the threshold state resets,
    /// so the new run needs its own consecutive failures before a Stop.
    /// Incarnation 0 -> 0 (unknown) keeps counting as before. Both fail
    /// if probe state is keyed by ContainerKey alone.
    #[test]
    fn liveness_failures_do_not_carry_across_incarnations() {
        let c = ProbeConfig {
            liveness_failure_threshold: 2,
            ..cfg()
        };
        for (first, second, stop_at_second) in [(1, 2, false), (0, 0, true)] {
            let p = pod(None, tcp());
            let mut probes = ProbeTracker::new(c);
            let mut rs = RestartTracker::new(BACKOFF);
            let r = script(false, &[]);
            let out = settled(
                &mut probes,
                std::slice::from_ref(&p),
                &reported(&p, first),
                &mut rs,
                &arc(&r),
                0,
            );
            assert!(out.ops.is_empty(), "inc {first}: first failure");
            let out = settled(
                &mut probes,
                std::slice::from_ref(&p),
                &reported(&p, second),
                &mut rs,
                &arc(&r),
                100,
            );
            if stop_at_second {
                assert_eq!(out.ops, vec![Op::Stop(key())], "inc {first}->{second}");
            } else {
                assert!(
                    out.ops.is_empty(),
                    "inc {first}->{second}: old run's failure counted: {:?}",
                    out.ops
                );
                // The new run's own second consecutive failure does stop it.
                let out = settled(
                    &mut probes,
                    std::slice::from_ref(&p),
                    &reported(&p, second),
                    &mut rs,
                    &arc(&r),
                    200,
                );
                assert_eq!(out.ops, vec![Op::Stop(key())], "inc {second} own failures");
            }
        }
    }

    /// fleetr-agent#49: a probe dispatched for incarnation 1 that is
    /// still in flight when the container restarts as incarnation 2
    /// (same uid, spec and Pod IP) must not land on the new run; the new
    /// run probes for itself. Fails if the in-flight result is applied
    /// by ContainerKey alone.
    #[test]
    fn an_in_flight_result_does_not_land_on_the_next_incarnation() {
        let p = pod(tcp(), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let gate = Arc::new(Gate::new());
        let runner: Arc<dyn ProbeRunner> = gate.clone();
        probes.tick(
            NODE,
            std::slice::from_ref(&p),
            &reported(&p, 1),
            &mut rs,
            &runner,
            0,
        );
        gate.wait_started(1);
        // Restarted between ticks: only the incarnation changed. The new
        // run gets fresh state, but cannot dispatch while the old probe
        // is still in flight for the same key.
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&p),
            &reported(&p, 2),
            &mut rs,
            &runner,
            10,
        );
        assert!(!out.status["p"].ready);
        assert_eq!(gate.started(), 1, "old probe still in flight, no dispatch");
        gate.release();
        wait_idle(&probes);
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&p),
            &reported(&p, 2),
            &mut rs,
            &runner,
            20,
        );
        assert!(
            !out.status["p"].ready,
            "incarnation 1 result applied to incarnation 2"
        );
        wait_idle(&probes);
        assert_eq!(gate.started(), 2, "the new incarnation probes for itself");
        let out = probes.tick(
            NODE,
            std::slice::from_ref(&p),
            &reported(&p, 2),
            &mut rs,
            &runner,
            30,
        );
        assert!(out.status["p"].ready);
    }

    #[test]
    fn the_concurrency_bound_skips_instead_of_queueing() {
        let c = ProbeConfig {
            max_concurrent_probes: 1,
            ..cfg()
        };
        let p1 = multi_pod("p1", NODE, vec![ctr("a", tcp())]);
        let p2 = multi_pod("p2", NODE, vec![ctr("a", tcp())]);
        let pods = [p1, p2];
        let mut rt = fake();
        for p in &pods {
            rt.start(&ck(&p.metadata.name, "a"), &p.spec.containers[0], false)
                .unwrap();
        }
        let mut probes = ProbeTracker::new(c);
        let mut rs = RestartTracker::new(BACKOFF);
        let gate = Arc::new(Gate::new());
        let runner: Arc<dyn ProbeRunner> = gate.clone();
        // Both probes are due; the bound admits one, the other is skipped
        // this round (not queued behind the blocked one).
        probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 0);
        gate.wait_started(1);
        assert_eq!(probes.probes_running(), 1);
        let out = probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 10);
        assert_eq!(gate.started(), 1, "bound reached: no second dispatch");
        assert!(!out.status["p1"].ready && !out.status["p2"].ready);
        gate.release();
        wait_idle(&probes);
        // Next tick collects the first result and retries the skipped
        // probe, which now runs and lands a tick later.
        let out = probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 20);
        assert!(out.status["p1"].ready && !out.status["p2"].ready);
        wait_idle(&probes);
        assert_eq!(gate.started(), 2);
        let out = probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 30);
        assert!(out.status["p1"].ready && out.status["p2"].ready);
    }

    #[test]
    fn a_panicking_runner_counts_as_a_failure_and_does_not_stick() {
        struct PanicOnce(std::sync::atomic::AtomicBool);
        impl ProbeRunner for PanicOnce {
            fn run(&self, _k: &ContainerKey, _h: IpAddr, _p: &Probe, _t: u64) -> ProbeResult {
                if self.0.swap(false, Ordering::SeqCst) {
                    panic!("scripted probe panic");
                }
                Ok(())
            }
        }
        let pod = pod(tcp(), None);
        let mut rt = fake();
        rt.start(&key(), &pod.spec.containers[0], false).unwrap();
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let runner: Arc<dyn ProbeRunner> =
            Arc::new(PanicOnce(std::sync::atomic::AtomicBool::new(true)));
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            0,
        );
        assert!(!out.status["p"].ready, "panic is a failed probe");
        assert_eq!(probes.probes_running(), 0);
        // Not stuck in flight: the next period dispatches again.
        let out = settled(
            &mut probes,
            std::slice::from_ref(&pod),
            &rt.list(),
            &mut rs,
            &runner,
            100,
        );
        assert!(out.status["p"].ready);
    }

    /// fleetr-agent#45: probe state and status follow the Pod uid. A
    /// previous incarnation's running container is not probed and
    /// does not make the recreated Pod Running; an adopted container
    /// with an unknown (empty) uid is probed and does. Likewise a
    /// previous incarnation's exit 0 does not succeed the new Pod,
    /// while an adopted empty-uid exit 0 does. These fail if matching
    /// is by Pod name alone.
    #[test]
    fn probe_matching_follows_the_pod_uid() {
        let reported = |uid: &str, spec: Container, state: ContainerState| RunningContainer {
            key: ContainerKey {
                pod: "p".into(),
                uid: uid.into(),
                container: "a".into(),
            },
            spec,
            state,
            pod_ip: Some("10.244.0.2".parse().unwrap()),
            host_network: false,
            incarnation: 0,
        };

        for (uid, probed) in [("Pod/p@1", false), ("", true), ("Pod/p@2", true)] {
            let mut p = pod(tcp(), None);
            p.metadata.uid = "Pod/p@2".into();
            let running = vec![reported(
                uid,
                p.spec.containers[0].clone(),
                ContainerState::Running,
            )];
            let mut probes = ProbeTracker::new(cfg());
            let mut rs = RestartTracker::new(BACKOFF);
            let runner = script(true, &[]);
            let out = settled(
                &mut probes,
                std::slice::from_ref(&p),
                &running,
                &mut rs,
                &arc(&runner),
                0,
            );
            if probed {
                assert_eq!(out.status["p"].phase, PodPhase::Running, "uid {uid:?}");
                assert!(out.status["p"].ready, "uid {uid:?}");
                assert!(runner.runs() >= 1, "uid {uid:?}");
            } else {
                assert_eq!(out.status["p"].phase, PodPhase::Pending, "uid {uid:?}");
                assert!(!out.status["p"].ready, "uid {uid:?}");
                assert_eq!(runner.runs(), 0, "uid {uid:?}");
                assert!(probes.is_empty(), "uid {uid:?}");
            }
        }

        for (uid, succeeded) in [("Pod/p@1", false), ("", true)] {
            let mut p = pod(None, None);
            p.metadata.uid = "Pod/p@2".into();
            p.spec.restart_policy = RestartPolicy::Never;
            let running = vec![reported(
                uid,
                p.spec.containers[0].clone(),
                ContainerState::Exited { code: 0 },
            )];
            let mut probes = ProbeTracker::new(cfg());
            let mut rs = RestartTracker::new(BACKOFF);
            let runner = script(true, &[]);
            let out = settled(
                &mut probes,
                std::slice::from_ref(&p),
                &running,
                &mut rs,
                &arc(&runner),
                0,
            );
            let want = if succeeded {
                PodPhase::Succeeded
            } else {
                PodPhase::Pending
            };
            assert_eq!(out.status["p"].phase, want, "uid {uid:?}");
        }
    }

    /// A Tcp probe with explicit per-probe timing fields.
    fn tcp_timed(
        period_ms: Option<u64>,
        timeout_ms: Option<u64>,
        success_threshold: Option<u32>,
        failure_threshold: Option<u32>,
    ) -> Option<Probe> {
        Some(Probe::Tcp {
            port: 80,
            period_ms,
            timeout_ms,
            success_threshold,
            failure_threshold,
        })
    }

    /// fleetr-agent#51: `None` fields resolve to the ProbeConfig
    /// defaults (failure default per kind); set fields override them.
    #[test]
    fn effective_probe_falls_back_per_field() {
        let c = ProbeConfig {
            period_ms: 100,
            timeout_ms: 50,
            readiness_success_threshold: 2,
            readiness_failure_threshold: 3,
            liveness_failure_threshold: 4,
            ..ProbeConfig::default()
        };
        let none = tcp().unwrap();
        assert_eq!(
            effective_probe(&c, Kind::Readiness, &none),
            EffectiveProbe {
                period_ms: 100,
                timeout_ms: 50,
                success_threshold: 2,
                failure_threshold: 3,
            }
        );
        assert_eq!(
            effective_probe(&c, Kind::Liveness, &none).failure_threshold,
            4
        );
        let some = tcp_timed(Some(7), Some(8), Some(9), Some(10)).unwrap();
        assert_eq!(
            effective_probe(&c, Kind::Liveness, &some),
            EffectiveProbe {
                period_ms: 7,
                timeout_ms: 8,
                success_threshold: 9,
                failure_threshold: 10,
            }
        );
    }

    /// fleetr-agent#51: dispatch follows the probe's own period, not
    /// the config period, and the runner gets the probe's timeout.
    /// Fails on the old behaviour (second run at t=110, timeout 50).
    #[test]
    fn per_probe_period_and_timeout_are_used() {
        let p = pod(tcp_timed(Some(1_000), Some(777), None, None), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let running = reported(&p, 0);
        settled(
            &mut probes,
            std::slice::from_ref(&p),
            &running,
            &mut rs,
            &arc(&r),
            10,
        );
        assert_eq!(r.runs(), 1);
        // The config period (100) has elapsed; the probe's has not.
        settled(
            &mut probes,
            std::slice::from_ref(&p),
            &running,
            &mut rs,
            &arc(&r),
            110,
        );
        assert_eq!(r.runs(), 1, "dispatched on the config period");
        settled(
            &mut probes,
            std::slice::from_ref(&p),
            &running,
            &mut rs,
            &arc(&r),
            1_010,
        );
        assert_eq!(r.runs(), 2);
        assert_eq!(r.timeouts(), vec![777, 777]);
    }

    /// fleetr-agent#51: readiness flips at the probe's own success and
    /// failure thresholds, not the config defaults (1 and 1 here).
    #[test]
    fn per_probe_readiness_thresholds_are_used() {
        let p = pod(tcp_timed(None, None, Some(2), Some(2)), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(false, &[true, true, false, false]);
        let running = reported(&p, 0);
        let mut ready = Vec::new();
        for i in 0..4u64 {
            let out = settled(
                &mut probes,
                std::slice::from_ref(&p),
                &running,
                &mut rs,
                &arc(&r),
                i * 100,
            );
            ready.push(out.status["p"].ready);
        }
        assert_eq!(ready, vec![false, true, true, false]);
    }

    /// fleetr-agent#51: liveness restarts at the probe's own failure
    /// threshold (2), even though the config threshold is 1.
    #[test]
    fn per_probe_liveness_threshold_is_used() {
        let c = ProbeConfig {
            liveness_failure_threshold: 1,
            ..cfg()
        };
        let p = pod(None, tcp_timed(None, None, None, Some(2)));
        let mut probes = ProbeTracker::new(c);
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(false, &[]);
        let running = reported(&p, 0);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&p),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(out.ops.is_empty(), "stopped at the config threshold");
        let out = settled(
            &mut probes,
            std::slice::from_ref(&p),
            &running,
            &mut rs,
            &arc(&r),
            100,
        );
        assert_eq!(out.ops, vec![Op::Stop(key())]);
    }

    /// fleetr-agent#51: changing only the probe timing fields between
    /// ticks keeps the counted successes: one success under a
    /// threshold of 2, then the threshold drops to 1 and the next
    /// success makes the Pod ready without a third run. The running
    /// container still reports the old spec. Fails if a timing change
    /// drops the state (the count would restart and stay not ready).
    #[test]
    fn a_timing_only_change_keeps_the_counts() {
        let before = pod(tcp_timed(None, None, Some(2), None), None);
        let after = pod(tcp_timed(None, None, Some(1), None), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let running = reported(&before, 0);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(!out.status["p"].ready, "one of two successes");
        let out = settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            100,
        );
        assert!(out.status["p"].ready, "count reset by the timing change");
        assert_eq!(r.runs(), 2);
    }

    /// fleetr-agent#51 review fix: shrinking the period applies to
    /// the current interval — the next run is due one new period
    /// after the last dispatch, not when the old interval expires.
    /// Fails if `next_due_ms` is only set at dispatch.
    #[test]
    fn shrinking_the_period_applies_to_the_current_interval() {
        let before = pod(tcp_timed(Some(10_000), None, None, None), None);
        let after = pod(tcp_timed(Some(100), None, None, None), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let running = reported(&before, 0);
        settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert_eq!(r.runs(), 1);
        settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            99,
        );
        assert_eq!(r.runs(), 1, "ran before last dispatch + new period");
        settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            100,
        );
        assert_eq!(r.runs(), 2, "shrink did not take effect");
    }

    /// fleetr-agent#51 review fix: lengthening the period also
    /// applies to the current interval — no run at the old due time,
    /// the next run is one new period after the last dispatch.
    #[test]
    fn lengthening_the_period_applies_to_the_current_interval() {
        let before = pod(tcp_timed(Some(100), None, None, None), None);
        let after = pod(tcp_timed(Some(10_000), None, None, None), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let running = reported(&before, 0);
        settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert_eq!(r.runs(), 1);
        // The old due time passes with the longer period in effect.
        settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            100,
        );
        assert_eq!(r.runs(), 1, "ran at the old due time");
        settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            10_000,
        );
        assert_eq!(r.runs(), 2);
    }

    /// fleetr-agent#51 review fix: a probe that was already due and
    /// skipped by the concurrency bound is not postponed by a period
    /// lengthening; it dispatches as soon as a slot frees, well
    /// before `last dispatch + new period`. Fails if the due-time
    /// recomputation ignores the skipped round.
    #[test]
    fn an_overdue_probe_is_not_postponed_by_lengthening() {
        let c = ProbeConfig {
            max_concurrent_probes: 1,
            ..cfg()
        };
        let blocker = multi_pod(
            "p1",
            NODE,
            vec![ctr("a", tcp_timed(Some(50), None, None, None))],
        );
        let target = multi_pod(
            "p2",
            NODE,
            vec![ctr("a", tcp_timed(Some(90), None, None, None))],
        );
        let lengthened = multi_pod(
            "p2",
            NODE,
            vec![ctr("a", tcp_timed(Some(10_000), None, None, None))],
        );
        let mut rt = fake();
        for p in [&blocker, &target] {
            rt.start(&ck(&p.metadata.name, "a"), &p.spec.containers[0], false)
                .unwrap();
        }
        let mut probes = ProbeTracker::new(c);
        let mut rs = RestartTracker::new(BACKOFF);
        let gate = Arc::new(Gate::new());
        let runner: Arc<dyn ProbeRunner> = gate.clone();
        let pods = [blocker.clone(), target.clone()];
        // t=0: the blocker takes the only slot; the target is skipped.
        probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 0);
        gate.wait_started(1);
        gate.release();
        wait_idle(&probes);
        // t=10: collect the blocker, dispatch the target (due again
        // at t=100). t=20 collects it; t=50 and t=100 dispatch the
        // blocker, whose in-flight entry takes the slot at t=100 so
        // the due target is skipped that round.
        for (now, started) in [(10, 2), (20, 2), (50, 3), (60, 3), (100, 4)] {
            probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, now);
            gate.wait_started(started);
            wait_idle(&probes);
            assert_eq!(gate.started(), started, "t={now}");
        }
        // Lengthening the target's period must not postpone the
        // overdue probe: it dispatches on the next tick.
        let pods = [blocker, lengthened];
        probes.tick(NODE, &pods, &rt.list(), &mut rs, &runner, 101);
        gate.wait_started(5);
        assert_eq!(gate.started(), 5, "overdue probe was postponed");
    }

    /// fleetr-agent#51 review fix: lowering the readiness success
    /// threshold flips readiness on the next tick, re-evaluated
    /// against the existing count, without another probe run; the
    /// failure-threshold mirror clears readiness the same way.
    /// Fails if thresholds are only judged in `record`.
    #[test]
    fn lowering_a_readiness_threshold_takes_effect_without_a_run() {
        // Success mirror: one success under a threshold of 2, then
        // the threshold drops to 1 before the next period.
        let before = pod(tcp_timed(None, None, Some(2), None), None);
        let after = pod(tcp_timed(None, None, Some(1), None), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(true, &[]);
        let running = reported(&before, 0);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(!out.status["p"].ready, "one of two successes");
        let out = settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            50,
        );
        assert!(out.status["p"].ready, "threshold change not re-evaluated");
        assert_eq!(r.runs(), 1, "readiness needed another run");

        // Failure mirror: ready, one failure under a failure
        // threshold of 2 (still ready), then the threshold drops
        // to 1 and readiness clears without another run.
        let before = pod(tcp_timed(None, None, Some(1), Some(2)), None);
        let after = pod(tcp_timed(None, None, Some(1), Some(1)), None);
        let mut probes = ProbeTracker::new(cfg());
        let mut rs = RestartTracker::new(BACKOFF);
        let r = script(false, &[true, false]);
        let running = reported(&before, 0);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            0,
        );
        assert!(out.status["p"].ready);
        let out = settled(
            &mut probes,
            std::slice::from_ref(&before),
            &running,
            &mut rs,
            &arc(&r),
            100,
        );
        assert!(out.status["p"].ready, "one of two failures");
        let out = settled(
            &mut probes,
            std::slice::from_ref(&after),
            &running,
            &mut rs,
            &arc(&r),
            150,
        );
        assert!(!out.status["p"].ready, "threshold change not re-evaluated");
        assert_eq!(r.runs(), 2, "readiness needed another run");
    }
}
