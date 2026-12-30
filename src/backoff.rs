//! CrashLoop backoff: an exited container is not restarted on every tick but
//! after an exponentially growing delay, and its restart count is tracked.
//!
//! Like [`crate::lease::LeaseRenewer`] this is pure: the caller supplies
//! `now_ms`, nothing here reads a clock. [`plan_with_backoff`] wraps
//! [`crate::sync::plan`] and withholds `Start` for keys that are in backoff.
//!
//! Timing caveat: an exit is noticed when the agent next lists the runtime, so
//! all times are tick-granular (the agent ticks every 200 ms).

use crate::sync::{
    plan, same_container_spec, wanted, ContainerKey, ContainerState, Op, RunningContainer, Wanted,
};
use fleetr_api::types::{Container, Pod, RestartPolicy};
use std::collections::BTreeMap;

/// Backoff constants. The defaults follow the kubelet's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackoffConfig {
    /// Delay after the first exit of a run of crashes.
    pub base_ms: u64,
    /// The delay never grows beyond this.
    pub cap_ms: u64,
    /// A run that lasts at least this long is "stable" (10 minutes by
    /// default): the delay schedule starts over (the next exit waits
    /// `base_ms` again) and the restart count resets to zero, so a Pod that
    /// crashes rarely over a long lifetime does not exhaust its restart
    /// budget (see `ProbeConfig::max_restarts`).
    pub stable_ms: u64,
}

impl Default for BackoffConfig {
    fn default() -> Self {
        BackoffConfig {
            base_ms: 10_000,
            cap_ms: 300_000,
            stable_ms: 600_000,
        }
    }
}

#[derive(Debug, Clone)]
struct Entry {
    /// The spec the container was started from. A different wanted spec (or
    /// a flipped `host_network`) means a spec change: the entry is dropped,
    /// so the new start is not delayed.
    spec: Container,
    host_network: bool,
    restart_policy: RestartPolicy,
    /// When the current run was started (the time of the `Start` plan).
    started_at: u64,
    /// Consecutive short runs so far; the next delay is `base << streak`.
    streak: u32,
    /// Restarts observed (see [`RestartTracker::restart_count`]).
    restarts: u32,
    /// Set once an exit was observed, until the next `Start` is planned; that
    /// `Start` counts one restart (so a container that exits before it is ever
    /// listed `Running` is still counted, and a retried failed `Start` is not).
    restart_pending: bool,
    /// Earliest time the next `Start` may be planned (set by an exit).
    backoff_until: Option<u64>,
}

impl Entry {
    fn new(want: &Wanted, now_ms: u64) -> Self {
        Entry {
            spec: want.container.clone(),
            host_network: want.host_network,
            restart_policy: want.restart_policy,
            started_at: now_ms,
            streak: 0,
            restarts: 0,
            restart_pending: false,
            backoff_until: None,
        }
    }
}

/// Per-container restart bookkeeping. In-memory only: an agent restart starts
/// from a clean slate (see the Issue's out-of-scope list).
///
/// Lifecycle rules:
/// - an entry is created when a `Start` is planned (or a running container is
///   first seen);
/// - it is dropped when the key is no longer wanted (Pod deleted, rebound,
///   finished, container removed from the spec) or the wanted spec changed, so
///   a recreated Pod or an edited spec begins with no delay and a zero count;
/// - the restart count lives as long as the key is continuously wanted with
///   the same spec, except that a run lasting at least
///   [`BackoffConfig::stable_ms`] resets it to zero (the delay schedule
///   resets at the same point).
///
/// Keys carry the Pod uid, so a Pod deleted and recreated under the same
/// name and spec gets a fresh entry: no inherited delay or restart
/// count, and the old incarnation's entry is pruned as unwanted. A
/// reported container with an unknown (empty) uid is adopted under the
/// wanted key, so its exit still arms backoff for that Pod.
#[derive(Debug, Default)]
pub struct RestartTracker {
    cfg: BackoffConfig,
    entries: BTreeMap<ContainerKey, Entry>,
}

impl RestartTracker {
    pub fn new(cfg: BackoffConfig) -> Self {
        RestartTracker {
            cfg,
            entries: BTreeMap::new(),
        }
    }

    /// How many times a restart was planned after an observed exit. 0 for a never-restarted or unknown key.
    pub fn restart_count(&self, key: &ContainerKey) -> u32 {
        self.entries.get(key).map_or(0, |e| e.restarts)
    }

    /// The earliest time a `Start` is allowed for `key`, if it is in backoff.
    pub fn backoff_until(&self, key: &ContainerKey) -> Option<u64> {
        self.entries.get(key).and_then(|e| e.backoff_until)
    }

    /// Number of tracked keys (for leak tests).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn delay_for(&self, streak: u32) -> u64 {
        let factor = 1u64.checked_shl(streak).unwrap_or(u64::MAX);
        self.cfg.base_ms.saturating_mul(factor).min(self.cfg.cap_ms)
    }

    fn observe(
        &mut self,
        want: &BTreeMap<ContainerKey, Wanted>,
        running: &[RunningContainer],
        now_ms: u64,
    ) {
        // Prune keys that are gone and entries whose spec (or network mode)
        // changed.
        self.entries.retain(|k, e| {
            want.get(k).is_some_and(|w| {
                same_container_spec(&e.spec, &w.container)
                    && e.host_network == w.host_network
                    && e.restart_policy == w.restart_policy
            })
        });

        for (key, w) in want {
            let same = |r: &RunningContainer| {
                r.key.matches(key)
                    && same_container_spec(&r.spec, &w.container)
                    && r.host_network == w.host_network
            };
            let live = running
                .iter()
                .any(|r| same(r) && r.state == ContainerState::Running);
            // Only an exit the restart policy restarts starts a delay;
            // a terminal exit is never restarted, so it must not arm
            // backoff or count as a pending restart.
            let exited = running.iter().any(|r| {
                same(r)
                    && matches!(r.state, ContainerState::Exited { code }
                        if w.restart_policy.restarts_on_exit(code))
            });
            if live {
                self.entries
                    .entry(key.clone())
                    .or_insert_with(|| Entry::new(w, now_ms));
                self.reset_if_stable(key, now_ms);
            } else if exited {
                self.note_exit(key, w, now_ms);
            }
        }
    }

    /// If the current run of `key` has lasted at least
    /// [`BackoffConfig::stable_ms`], reset its restart count (and delay
    /// streak) to zero: a sustained stable run earns a fresh restart
    /// budget. A no-op for an unknown key, a run still inside the window,
    /// or a key whose exit was already accounted for (that exit applied
    /// the same reset in `note_exit` if the run was stable). The caller
    /// must only call this for a container it has just observed running,
    /// or exited with its exit not yet accounted for, so the elapsed time
    /// really is one continuous run.
    pub(crate) fn reset_if_stable(&mut self, key: &ContainerKey, now_ms: u64) {
        if let Some(e) = self.entries.get_mut(key) {
            if e.backoff_until.is_none()
                && now_ms.saturating_sub(e.started_at) >= self.cfg.stable_ms
            {
                e.restarts = 0;
                e.streak = 0;
            }
        }
    }

    /// Account one exit of `key`: start (or extend the schedule of) its delay
    /// and mark a restart as pending. Idempotent until the next `Start`: an exit
    /// already accounted for is ignored.
    fn note_exit(&mut self, key: &ContainerKey, want: &Wanted, now_ms: u64) {
        let (started_at, streak) = match self.entries.get(key) {
            Some(e) if e.backoff_until.is_none() => (e.started_at, e.streak),
            Some(_) => return,   // exit already accounted for
            None => (now_ms, 0), // unknown run: treat as a fresh crash
        };
        let ran = now_ms.saturating_sub(started_at);
        let stable = ran >= self.cfg.stable_ms;
        let streak = if stable { 0 } else { streak };
        let delay = self.delay_for(streak);
        let e = self
            .entries
            .entry(key.clone())
            .or_insert_with(|| Entry::new(want, started_at));
        if stable {
            // The run that just ended was stable, so it earns a fresh
            // restart budget; the restart this exit leads to counts as 1.
            e.restarts = 0;
        }
        e.streak = streak.saturating_add(1);
        e.restart_pending = true;
        e.backoff_until = Some(now_ms.saturating_add(delay));
    }

    /// Treat a restart the agent itself requested (for example a failed
    /// liveness probe) like a crash: the next `Start` for `key` waits out the
    /// same exponential delay and counts one restart. The caller still has to
    /// stop the container. Calling it again before that `Start` is planned
    /// changes nothing, so a retried `Stop` is not counted twice.
    pub fn request_restart(&mut self, key: &ContainerKey, want: &Wanted, now_ms: u64) {
        self.note_exit(key, want, now_ms);
    }

    fn record_start(&mut self, key: &ContainerKey, want: &Wanted, now_ms: u64) {
        let e = self
            .entries
            .entry(key.clone())
            .or_insert_with(|| Entry::new(want, now_ms));
        if e.restart_pending {
            e.restarts = e.restarts.saturating_add(1);
            e.restart_pending = false;
        }
        e.started_at = now_ms;
        e.backoff_until = None;
    }
}

/// [`plan`] with CrashLoop backoff.
///
/// Observes `running` into `tracker` (an `Exited` container starts a delay),
/// computes the normal plan, and drops `Start` ops for keys still in backoff.
/// `Stop` ops are never delayed, so exited and orphaned entries are still
/// cleaned out of the runtime. First starts and starts after a spec change
/// have no tracker entry and are never delayed. A `Start` that is emitted
/// clears the key's delay and stamps its start time; if that `Start` fails
/// the next pass emits it again without counting a second restart.
///
/// `network_ready` is passed to [`plan`]: a start withheld because the
/// slice is not ready is not recorded, so it neither counts a restart nor
/// stamps a start time, and it is emitted as soon as the slice is ready
/// (subject to any backoff already running).
pub fn plan_with_backoff(
    node: &str,
    pods: &[Pod],
    running: &[RunningContainer],
    tracker: &mut RestartTracker,
    now_ms: u64,
    network_ready: bool,
) -> Vec<Op> {
    let want = wanted(node, pods);
    tracker.observe(&want, running, now_ms);
    let mut ops = plan(node, pods, running, network_ready);
    ops.retain(|op| match op {
        Op::Stop(_) => true,
        Op::Start { key, .. } => {
            if tracker.backoff_until(key).is_some_and(|t| now_ms < t) {
                return false;
            }
            tracker.record_start(key, &want[key], now_ms);
            true
        }
    });
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::PodNetwork;
    use crate::sync::{apply, fake::FakeRuntime, ContainerRuntime};
    use fleetr_api::types::{ObjectMeta, PodSpec, PodStatus};

    const NODE: &str = "n1";

    fn fake() -> FakeRuntime {
        let mut rt = FakeRuntime::default();
        rt.ensure_network(Some(&PodNetwork::parse("10.244.0.0/24", 1500).unwrap()))
            .unwrap();
        rt
    }
    const CFG: BackoffConfig = BackoffConfig {
        base_ms: 1_000,
        cap_ms: 8_000,
        stable_ms: 20_000,
    };

    fn c(name: &str, image: &str) -> Container {
        Container {
            name: name.into(),
            image: image.into(),
            ..Default::default()
        }
    }

    fn pod(name: &str, containers: Vec<Container>) -> Pod {
        Pod {
            metadata: ObjectMeta {
                name: name.into(),
                ..Default::default()
            },
            spec: PodSpec {
                containers,
                node_name: Some(NODE.into()),
                ..Default::default()
            },
            status: PodStatus::default(),
        }
    }

    fn key(p: &str, c: &str) -> ContainerKey {
        key_uid(p, "", c)
    }

    fn key_uid(p: &str, uid: &str, c: &str) -> ContainerKey {
        ContainerKey {
            pod: p.into(),
            uid: uid.into(),
            container: c.into(),
        }
    }

    fn pod_uid(name: &str, uid: &str, containers: Vec<Container>) -> Pod {
        let mut p = pod(name, containers);
        p.metadata.uid = uid.into();
        p
    }

    struct Harness {
        rt: FakeRuntime,
        tracker: RestartTracker,
        pods: Vec<Pod>,
    }

    impl Harness {
        fn new(pods: Vec<Pod>) -> Self {
            Harness {
                rt: fake(),
                tracker: RestartTracker::new(CFG),
                pods,
            }
        }

        fn tick(&mut self, now: u64) -> Vec<Op> {
            let ops = plan_with_backoff(
                NODE,
                &self.pods,
                &self.rt.list(),
                &mut self.tracker,
                now,
                true,
            );
            assert_eq!(apply(&mut self.rt, ops.clone()), vec![]);
            ops
        }

        fn running(&self, k: &ContainerKey) -> bool {
            self.rt
                .list()
                .iter()
                .any(|r| &r.key == k && r.state == ContainerState::Running)
        }
    }

    fn is_start(ops: &[Op]) -> bool {
        ops.iter().any(|o| matches!(o, Op::Start { .. }))
    }

    #[test]
    fn exit_is_not_restarted_before_the_delay() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        assert!(is_start(&h.tick(0))); // first start is immediate
        h.rt.exit(&k, 1);
        // Exit observed at t=100: the exited entry is cleaned up, but there is
        // no Start until 100 + base.
        assert_eq!(h.tick(100), vec![Op::Stop(k.clone())]);
        assert_eq!(h.tracker.backoff_until(&k), Some(1_100));
        assert_eq!(h.tick(600), vec![]);
        assert_eq!(h.tick(1_099), vec![]);
        assert!(!h.running(&k));
        assert!(is_start(&h.tick(1_100)));
        assert!(h.running(&k));
    }

    #[test]
    fn delays_double_up_to_the_cap() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        let mut now = 0;
        h.tick(now);
        let mut delays = Vec::new();
        for _ in 0..6 {
            h.rt.exit(&k, 1);
            now += 10; // crashes almost immediately
            h.tick(now);
            let until = h.tracker.backoff_until(&k).unwrap();
            delays.push(until - now);
            now = until;
            assert!(is_start(&h.tick(now)));
        }
        assert_eq!(delays, vec![1_000, 2_000, 4_000, 8_000, 8_000, 8_000]);
        assert_eq!(h.tracker.restart_count(&k), 6);
    }

    #[test]
    fn stable_run_resets_the_delay_schedule() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        h.tick(0);
        let mut now = 0;
        for _ in 0..3 {
            h.rt.exit(&k, 1);
            now += 10;
            h.tick(now);
            now = h.tracker.backoff_until(&k).unwrap();
            h.tick(now);
        }
        // Next delay would be 8_000. The container instead runs stably for
        // longer than stable_ms before exiting: back to base.
        now += CFG.stable_ms;
        h.tick(now); // running, nothing to do
        h.rt.exit(&k, 1);
        now += 5;
        h.tick(now);
        assert_eq!(h.tracker.backoff_until(&k), Some(now + CFG.base_ms));
        // Just under the window does not reset.
        now = h.tracker.backoff_until(&k).unwrap();
        h.tick(now);
        h.rt.exit(&k, 1);
        now += CFG.stable_ms - 1;
        h.tick(now);
        assert_eq!(h.tracker.backoff_until(&k), Some(now + 2 * CFG.base_ms));
    }

    #[test]
    fn restart_count_increments_once_per_restart() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        h.tick(0);
        assert_eq!(h.tracker.restart_count(&k), 0);
        h.rt.exit(&k, 1);
        h.tick(10);
        assert_eq!(h.tracker.restart_count(&k), 0); // exited, not yet restarted
        h.tick(1_010); // restarted
        h.tick(1_210); // observed running
        h.tick(1_410); // more ticks do not count again
        assert_eq!(h.tracker.restart_count(&k), 1);
        h.rt.exit(&k, 1);
        h.tick(1_500);
        let until = h.tracker.backoff_until(&k).unwrap();
        h.tick(until);
        h.tick(until + 200);
        assert_eq!(h.tracker.restart_count(&k), 2);
        // A stable run resets the count as well as the delay.
        h.tick(until + CFG.stable_ms * 2);
        assert_eq!(h.tracker.restart_count(&k), 0);
    }

    /// Restarts spaced by stable runs never accumulate: each stable run
    /// resets the count to zero, so the restart after it counts as 1 again
    /// however many such cycles came before. Fails if the reset is removed
    /// (the count would grow by one per cycle).
    #[test]
    fn stable_runs_reset_the_restart_count() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        let mut now = 0;
        h.tick(now);
        for cycle in 0..10 {
            // Run stably past the window, then crash.
            now += CFG.stable_ms;
            h.tick(now); // observed running: budget reset
            assert_eq!(h.tracker.restart_count(&k), 0, "cycle {cycle}");
            h.rt.exit(&k, 1);
            now += 10;
            h.tick(now);
            // Stable run: the delay is back to base, too.
            assert_eq!(h.tracker.backoff_until(&k), Some(now + CFG.base_ms));
            now = h.tracker.backoff_until(&k).unwrap();
            assert!(is_start(&h.tick(now)));
            assert_eq!(h.tracker.restart_count(&k), 1, "cycle {cycle}");
        }
        // A crash inside the window still accumulates on top of that 1.
        h.rt.exit(&k, 1);
        now += 10;
        h.tick(now);
        now = h.tracker.backoff_until(&k).unwrap();
        assert!(is_start(&h.tick(now)));
        assert_eq!(h.tracker.restart_count(&k), 2);
    }

    /// The motivating case: the container exits before the agent ever lists it
    /// `Running`, so the restart must be counted without a `Running` sighting.
    #[test]
    fn instant_crash_counts_restarts() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        let mut now = 0;
        h.tick(now);
        for n in 1..=3 {
            h.rt.exit(&k, 1); // exits before the agent ever lists it Running
            now += 200;
            h.tick(now);
            assert_eq!(h.tracker.restart_count(&k), n - 1);
            now = h.tracker.backoff_until(&k).unwrap();
            assert!(is_start(&h.tick(now)));
            assert_eq!(h.tracker.restart_count(&k), n);
        }
    }

    #[test]
    fn failed_start_is_retried_without_double_counting() {
        let k = key("p", "a");
        let pods = vec![pod("p", vec![c("a", "img")])];
        let mut tracker = RestartTracker::new(CFG);
        let exited = vec![RunningContainer {
            key: k.clone(),
            spec: c("a", "img"),
            state: ContainerState::Exited { code: 1 },
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }];
        plan_with_backoff(NODE, &pods, &exited, &mut tracker, 0, true);
        // Backoff over; the Start is emitted but "fails" (runtime still empty).
        for now in [1_000, 1_200, 1_400] {
            let ops = plan_with_backoff(NODE, &pods, &[], &mut tracker, now, true);
            assert!(is_start(&ops), "t={now}");
        }
        let live = vec![RunningContainer {
            state: ContainerState::Running,
            ..exited[0].clone()
        }];
        plan_with_backoff(NODE, &pods, &live, &mut tracker, 1_600, true);
        assert_eq!(tracker.restart_count(&k), 1);
    }

    #[test]
    fn backoff_is_per_container() {
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img"), c("b", "img")])]);
        h.tick(0);
        h.rt.exit(&key("p", "a"), 1);
        h.tick(10);
        assert!(h.running(&key("p", "b")));
        assert_eq!(h.tracker.backoff_until(&key("p", "b")), None);
        assert_eq!(h.tracker.restart_count(&key("p", "b")), 0);
        // A new container starts at once even while a sibling is in backoff.
        h.pods[0].spec.containers.push(c("d", "img"));
        assert!(is_start(&h.tick(20)));
        assert!(h.running(&key("p", "d")));
        assert!(!h.running(&key("p", "a")));
    }

    #[test]
    fn spec_change_during_backoff_starts_immediately() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "v1")])]);
        h.tick(0);
        h.rt.exit(&k, 1);
        h.tick(10);
        assert!(h.tracker.backoff_until(&k).is_some());
        h.pods[0].spec.containers[0].image = "v2".into();
        assert!(is_start(&h.tick(20)));
        assert_eq!(h.rt.list()[0].spec.image, "v2");
        assert_eq!(h.tracker.restart_count(&k), 0);
        assert_eq!(h.tracker.backoff_until(&k), None);
    }

    #[test]
    fn orphans_are_stopped_and_pruned() {
        let mut h = Harness::new(vec![
            pod("p", vec![c("a", "img")]),
            pod("q", vec![c("a", "img")]),
        ]);
        h.tick(0);
        h.rt.exit(&key("q", "a"), 1);
        h.tick(10); // q/a in backoff
        assert_eq!(h.tracker.len(), 2);
        h.pods.clear(); // both Pods deleted
        let ops = h.tick(20);
        assert_eq!(ops, vec![Op::Stop(key("p", "a"))]);
        assert!(h.tracker.is_empty(), "tracker leaked entries");
        // Recreated Pod: no inherited delay or count.
        h.pods.push(pod("q", vec![c("a", "img")]));
        assert!(is_start(&h.tick(30)));
        assert_eq!(h.tracker.restart_count(&key("q", "a")), 0);
    }

    #[test]
    fn exited_entry_is_stopped_even_in_backoff() {
        let k = key("p", "a");
        let pods = vec![pod("p", vec![c("a", "img")])];
        let mut tracker = RestartTracker::new(CFG);
        let exited = vec![RunningContainer {
            key: k.clone(),
            spec: c("a", "img"),
            state: ContainerState::Exited { code: 2 },
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }];
        // Seen again while still in backoff (Stop failed earlier): Stop is
        // re-planned, the delay is not extended.
        let ops = plan_with_backoff(NODE, &pods, &exited, &mut tracker, 0, true);
        assert_eq!(ops, vec![Op::Stop(k.clone())]);
        let ops = plan_with_backoff(NODE, &pods, &exited, &mut tracker, 500, true);
        assert_eq!(ops, vec![Op::Stop(k.clone())]);
        assert_eq!(tracker.backoff_until(&k), Some(1_000));
    }

    /// Exits are noticed (and their delay started) in the pass that stops
    /// them, so once the delay has elapsed a second pass converges, like the
    /// plain planner does.
    #[test]
    fn converges_once_delays_elapsed() {
        let pods = vec![pod("p", vec![c("a", "img"), c("b", "img")])];
        let mut rt = fake();
        let mut tracker = RestartTracker::new(CFG);
        let mut now = 0;
        for round in 0..50u64 {
            for r in rt.list() {
                if (round + r.key.container.len() as u64 + r.key.pod.len() as u64).is_multiple_of(3)
                {
                    rt.exit(&r.key, 1);
                }
            }
            // Pass 1 observes exits and cleans them up; pass 2, far beyond the
            // cap and stable windows, starts what is missing.
            for _ in 0..2 {
                let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, now, true);
                assert_eq!(apply(&mut rt, ops), vec![]);
                now += 1_000_000;
            }
            assert_eq!(rt.list().len(), 2, "round {round}");
            assert!(rt.list().iter().all(|r| r.state == ContainerState::Running));
        }
    }

    #[test]
    fn network_withheld_start_is_not_recorded() {
        let k = key("p", "a");
        let pods = vec![pod("p", vec![c("a", "img")])];
        let mut rt = fake();
        let mut tracker = RestartTracker::new(CFG);
        // First start withheld while the slice is down: no entry, no count.
        let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, 0, false);
        assert!(ops.is_empty(), "{ops:?}");
        assert!(tracker.is_empty());
        let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, 10, true);
        assert!(is_start(&ops));
        assert_eq!(apply(&mut rt, ops), vec![]);
        // Crash, wait out the backoff, but the slice drops again: the
        // restart start is withheld and must not count as the restart.
        rt.exit(&k, 1);
        let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, 20, true);
        assert_eq!(ops, vec![Op::Stop(k.clone())]);
        assert_eq!(apply(&mut rt, ops), vec![]);
        let until = tracker.backoff_until(&k).unwrap();
        let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, until, false);
        assert!(ops.is_empty(), "{ops:?}");
        assert_eq!(tracker.restart_count(&k), 0);
        assert_eq!(tracker.backoff_until(&k), Some(until));
        // Slice back: the restart is emitted and counted exactly once.
        let ops = plan_with_backoff(NODE, &pods, &rt.list(), &mut tracker, until + 1, true);
        assert!(is_start(&ops));
        assert_eq!(tracker.restart_count(&k), 1);
    }

    #[test]
    fn host_network_flip_during_backoff_starts_immediately() {
        let k = key("p", "a");
        let mut h = Harness::new(vec![pod("p", vec![c("a", "img")])]);
        h.tick(0);
        h.rt.exit(&k, 1);
        h.tick(10);
        assert!(h.tracker.backoff_until(&k).is_some());
        // Flipping the network mode is a spec change: no inherited delay.
        h.pods[0].spec.host_network = true;
        assert!(is_start(&h.tick(20)));
        assert_eq!(h.tracker.restart_count(&k), 0);
        assert_eq!(h.tracker.backoff_until(&k), None);
        assert_eq!(h.rt.list()[0].pod_ip, None);
    }

    /// fleetr-agent#45: backoff and the restart count do not carry
    /// across Pod uids. The old incarnation crashes and is in backoff;
    /// the recreated Pod (same name and spec, new uid) starts at once
    /// with a zero count, and its first crash waits only the base
    /// delay. This fails if entries ignore the uid.
    #[test]
    fn backoff_does_not_carry_across_uids() {
        let old_key = key_uid("p", "Pod/p@1", "a");
        let new_key = key_uid("p", "Pod/p@2", "a");
        let mut h = Harness::new(vec![pod_uid("p", "Pod/p@1", vec![c("a", "img")])]);
        assert!(is_start(&h.tick(0)));
        h.rt.exit(&old_key, 1);
        assert_eq!(h.tick(10), vec![Op::Stop(old_key.clone())]);
        assert_eq!(h.tracker.backoff_until(&old_key), Some(1_010));

        // Recreated between ticks: no inherited delay or count, and
        // the old entry is pruned.
        h.pods = vec![pod_uid("p", "Pod/p@2", vec![c("a", "img")])];
        let ops = h.tick(20);
        assert_eq!(
            ops,
            vec![Op::Start {
                key: new_key.clone(),
                spec: c("a", "img"),
                host_network: false,
            }]
        );
        assert!(h.running(&new_key));
        assert_eq!(h.tracker.restart_count(&new_key), 0);
        assert_eq!(h.tracker.backoff_until(&old_key), None);
        assert_eq!(h.tracker.len(), 1);

        // Its first crash waits the base delay, not the doubled one
        // the old incarnation had earned.
        h.rt.exit(&new_key, 1);
        assert_eq!(h.tick(30), vec![Op::Stop(new_key.clone())]);
        assert_eq!(h.tracker.backoff_until(&new_key), Some(30 + CFG.base_ms));
    }

    /// fleetr-agent#45: an adopted container with an unknown (empty)
    /// uid still arms backoff under the wanted (uid-carrying) key, so
    /// adoption does not turn into a crash loop without delay. This
    /// fails if observation requires an exact uid match.
    #[test]
    fn adopted_empty_uid_exit_arms_backoff_under_wanted_key() {
        let pods = vec![pod_uid("p", "Pod/p@2", vec![c("a", "img")])];
        let mut tracker = RestartTracker::new(CFG);
        let exited = vec![RunningContainer {
            key: key("p", "a"),
            spec: c("a", "img"),
            state: ContainerState::Exited { code: 1 },
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }];
        let ops = plan_with_backoff(NODE, &pods, &exited, &mut tracker, 100, true);
        assert_eq!(ops, vec![Op::Stop(key("p", "a"))]);
        assert_eq!(
            tracker.backoff_until(&key_uid("p", "Pod/p@2", "a")),
            Some(100 + CFG.base_ms)
        );
    }
}
