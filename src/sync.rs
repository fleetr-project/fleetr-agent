//! Pod sync: diff the Pods bound to this Node against the containers the
//! runtime reports, and emit the operations that close the gap.
//!
//! [`plan`] is a pure function, so it is level-triggered: the agent calls it
//! on every tick with fresh observations, and a dropped or failed [`Op`] is
//! simply planned again next time.

use fleetr_api::types::{Container, Pod, PodPhase};
use std::collections::BTreeMap;

/// Identifies one container on this Node: the Pod name plus the container
/// name inside the Pod.
// shortcut: keyed by Pod name, not a Pod UID, so a Pod deleted and recreated
// with the same name and spec between two ticks keeps its old container;
// add a UID to ObjectMeta when that matters.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerKey {
    pub pod: String,
    pub container: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerState {
    Running,
    Exited { code: i32 },
}

/// A container as the runtime reports it, with the spec it was started from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningContainer {
    pub key: ContainerKey,
    pub spec: Container,
    pub state: ContainerState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// Stop the container and remove it from the runtime.
    Stop(ContainerKey),
    Start {
        key: ContainerKey,
        spec: Container,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    NotFound(ContainerKey),
    AlreadyExists(ContainerKey),
    Other(String),
}

/// What the agent needs from a container runtime. The real one lives in
/// `fleetr-runtime`; [`fake::FakeRuntime`] is for tests.
pub trait ContainerRuntime {
    /// Start a container. Fails with `AlreadyExists` if the key is present,
    /// even when that container has exited.
    fn start(&mut self, key: &ContainerKey, spec: &Container) -> Result<(), RuntimeError>;
    /// Stop the container if running and remove it.
    fn stop(&mut self, key: &ContainerKey) -> Result<(), RuntimeError>;
    fn list(&self) -> Vec<RunningContainer>;
    /// Drain the container's stdout/stderr produced since the last call
    /// (empty if none). [`crate::logseg::PodLogs::pump`] stores it.
    fn take_output(&mut self, key: &ContainerKey) -> Result<Vec<u8>, RuntimeError>;
}

/// The containers this Node should run: those of Pods bound to `node` that
/// are Pending or Running, keyed by [`ContainerKey`].
pub(crate) fn wanted<'a>(node: &str, pods: &'a [Pod]) -> BTreeMap<ContainerKey, &'a Container> {
    pods.iter()
        .filter(|p| p.spec.node_name.as_deref() == Some(node))
        .filter(|p| matches!(p.status.phase, PodPhase::Pending | PodPhase::Running))
        .flat_map(|p| {
            p.spec.containers.iter().map(move |c| {
                let key = ContainerKey {
                    pod: p.metadata.name.clone(),
                    container: c.name.clone(),
                };
                (key, c)
            })
        })
        .collect()
}

/// Compute the operations that make this Node's containers match its Pods.
///
/// A container is wanted when its Pod is bound to `node` and is Pending or
/// Running. A running container is kept only if it is wanted, still running,
/// and was started from exactly the wanted spec; anything else is stopped,
/// and wanted containers that are not kept are started. An exited container
/// or a changed spec therefore yields `Stop` then `Start` (a restart).
///
/// `running` may hold several entries for one key (a runtime listing glitch or
/// a restart race). Stops are de-duplicated by key, so a key is stopped at
/// most once per pass. If one duplicate is `Running` with the wanted spec and
/// another has exited, the key still gets a single `Stop` and no `Start` in
/// this pass (the kept entry suppresses the start); it converges on the next
/// tick, when the runtime no longer lists the key.
///
/// Output is deterministic: all stops first (frees resources and keys), then
/// all starts, each group sorted by key.
// shortcut: restart policy is always "Always" and any spec change (probes
// included) restarts; revisit when PodSpec grows a restartPolicy field.
pub fn plan(node: &str, pods: &[Pod], running: &[RunningContainer]) -> Vec<Op> {
    let want = wanted(node, pods);

    let keep = |r: &RunningContainer| {
        r.state == ContainerState::Running && want.get(&r.key).is_some_and(|c| r.spec == **c)
    };

    let mut stops: Vec<&RunningContainer> = running.iter().filter(|r| !keep(r)).collect();
    stops.sort_by(|a, b| a.key.cmp(&b.key));
    stops.dedup_by(|a, b| a.key == b.key);

    let mut ops: Vec<Op> = stops.into_iter().map(|r| Op::Stop(r.key.clone())).collect();
    for (key, spec) in &want {
        if !running.iter().any(|r| &r.key == key && keep(r)) {
            ops.push(Op::Start {
                key: key.clone(),
                spec: (*spec).clone(),
            });
        }
    }
    ops
}

/// The plan while the Node lease cannot be proven fresh (see
/// [`crate::lease::LeaseRenewer::fenced`]): stop every container the runtime
/// lists, running or exited, and start nothing. Like [`plan`] it is pure and
/// level-triggered; a failed `Stop` is planned again next tick. Stops are
/// de-duplicated by key and sorted. Once the lease is back, [`plan`] starts
/// the wanted containers from scratch.
pub fn plan_fenced(running: &[RunningContainer]) -> Vec<Op> {
    let mut keys: Vec<&ContainerKey> = running.iter().map(|r| &r.key).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter().map(|k| Op::Stop(k.clone())).collect()
}

/// Execute `ops` in order against `rt`, continuing past failures. Returns the
/// failed ops with their errors; the next [`plan`] retries them.
pub fn apply(rt: &mut impl ContainerRuntime, ops: Vec<Op>) -> Vec<(Op, RuntimeError)> {
    let mut failed = Vec::new();
    for op in ops {
        let res = match &op {
            Op::Stop(key) => rt.stop(key),
            Op::Start { key, spec } => rt.start(key, spec),
        };
        if let Err(e) = res {
            failed.push((op, e));
        }
    }
    failed
}

pub mod fake {
    //! In-memory [`ContainerRuntime`] for tests.

    use super::*;

    #[derive(Debug, Default)]
    pub struct FakeRuntime {
        containers: BTreeMap<ContainerKey, RunningContainer>,
        logs: BTreeMap<ContainerKey, Vec<u8>>,
    }

    impl FakeRuntime {
        /// Simulate the container writing to stdout/stderr.
        pub fn emit(&mut self, key: &ContainerKey, bytes: &[u8]) {
            self.logs.entry(key.clone()).or_default().extend(bytes);
        }

        /// Simulate the container's process exiting.
        pub fn exit(&mut self, key: &ContainerKey, code: i32) {
            if let Some(c) = self.containers.get_mut(key) {
                c.state = ContainerState::Exited { code };
            }
        }
    }

    impl ContainerRuntime for FakeRuntime {
        fn start(&mut self, key: &ContainerKey, spec: &Container) -> Result<(), RuntimeError> {
            if self.containers.contains_key(key) {
                return Err(RuntimeError::AlreadyExists(key.clone()));
            }
            self.containers.insert(
                key.clone(),
                RunningContainer {
                    key: key.clone(),
                    spec: (*spec).clone(),
                    state: ContainerState::Running,
                },
            );
            let line = format!("started {}\n", spec.image);
            self.logs
                .entry(key.clone())
                .or_default()
                .extend(line.bytes());
            Ok(())
        }

        fn stop(&mut self, key: &ContainerKey) -> Result<(), RuntimeError> {
            self.containers
                .remove(key)
                .map(|_| ())
                .ok_or_else(|| RuntimeError::NotFound(key.clone()))
        }

        fn list(&self) -> Vec<RunningContainer> {
            self.containers.values().cloned().collect()
        }

        fn take_output(&mut self, key: &ContainerKey) -> Result<Vec<u8>, RuntimeError> {
            if !self.containers.contains_key(key) {
                return Err(RuntimeError::NotFound(key.clone()));
            }
            Ok(self.logs.remove(key).unwrap_or_default())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::FakeRuntime;
    use super::*;
    use fleetr_api::types::{ObjectMeta, PodSpec, PodStatus};

    const NODE: &str = "n1";

    fn c(name: &str, image: &str) -> Container {
        Container {
            name: name.into(),
            image: image.into(),
            ..Default::default()
        }
    }

    fn pod(name: &str, node: Option<&str>, containers: Vec<Container>) -> Pod {
        Pod {
            metadata: ObjectMeta {
                name: name.into(),
                ..Default::default()
            },
            spec: PodSpec {
                containers,
                node_name: node.map(Into::into),
                ..Default::default()
            },
            status: PodStatus::default(),
        }
    }

    fn key(p: &str, c: &str) -> ContainerKey {
        ContainerKey {
            pod: p.into(),
            container: c.into(),
        }
    }

    /// Plan + apply once, assert no failures, and assert the result is a
    /// fixed point (a second plan is empty).
    fn sync(rt: &mut FakeRuntime, pods: &[Pod]) -> Vec<Op> {
        let ops = plan(NODE, pods, &rt.list());
        assert_eq!(apply(rt, ops.clone()), vec![]);
        assert_eq!(plan(NODE, pods, &rt.list()), vec![]);
        ops
    }

    fn rc(k: ContainerKey, spec: Container, state: ContainerState) -> RunningContainer {
        RunningContainer {
            key: k,
            spec,
            state,
        }
    }

    #[test]
    fn fenced_plan_stops_everything_and_starts_nothing() {
        let pods = vec![
            pod("p", Some(NODE), vec![c("a", "img"), c("b", "img")]),
            pod("q", Some(NODE), vec![c("x", "img")]),
        ];
        let mut rt = FakeRuntime::default();
        sync(&mut rt, &pods);
        rt.exit(&key("q", "x"), 1); // exited but still registered
        let ops = plan_fenced(&rt.list());
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Stop(key("p", "b")),
                Op::Stop(key("q", "x")),
            ]
        );
        assert_eq!(apply(&mut rt, ops), vec![]);
        assert_eq!(rt.list(), vec![]);
        // Fixed point: nothing left to do while fenced, even though the Pods
        // are still wanted.
        assert_eq!(plan_fenced(&rt.list()), vec![]);
        // Unfenced: the normal plan starts everything from scratch.
        let starts = plan(NODE, &pods, &rt.list());
        assert_eq!(starts.len(), 3);
        assert!(starts.iter().all(|o| matches!(o, Op::Start { .. })));
    }

    #[test]
    fn fenced_plan_dedups_duplicate_listings() {
        let k = key("p", "a");
        let running = vec![
            rc(k.clone(), c("a", "i"), ContainerState::Running),
            rc(k.clone(), c("a", "i"), ContainerState::Exited { code: 0 }),
        ];
        assert_eq!(plan_fenced(&running), vec![Op::Stop(k)]);
    }

    #[test]
    fn duplicate_runtime_entries_stop_once() {
        let pods = vec![pod("p", Some(NODE), vec![c("a", "new")])];
        let k = key("p", "a");

        // Stale running entry plus an exited one: one Stop, then one Start.
        let running = vec![
            rc(k.clone(), c("a", "old"), ContainerState::Running),
            rc(k.clone(), c("a", "old"), ContainerState::Exited { code: 1 }),
        ];
        assert_eq!(
            plan(NODE, &pods, &running),
            vec![
                Op::Stop(k.clone()),
                Op::Start {
                    key: k.clone(),
                    spec: c("a", "new")
                }
            ]
        );

        // One matching Running entry and one exited duplicate: a single Stop
        // and no Start in this pass (converges on the next tick).
        let running = vec![
            rc(k.clone(), c("a", "new"), ContainerState::Running),
            rc(k.clone(), c("a", "new"), ContainerState::Exited { code: 1 }),
        ];
        assert_eq!(plan(NODE, &pods, &running), vec![Op::Stop(k)]);
    }

    #[test]
    fn starts_only_live_pods_bound_to_this_node() {
        let mut done = pod("done", Some(NODE), vec![c("a", "img")]);
        done.status.phase = PodPhase::Succeeded;
        let mut failed = pod("failed", Some(NODE), vec![c("a", "img")]);
        failed.status.phase = PodPhase::Failed;
        let pods = vec![
            pod("mine", Some(NODE), vec![c("b", "img"), c("a", "img")]),
            pod("other", Some("n2"), vec![c("a", "img")]),
            pod("unbound", None, vec![c("a", "img")]),
            done,
            failed,
        ];
        let mut rt = FakeRuntime::default();
        let ops = sync(&mut rt, &pods);
        let started: Vec<_> = ops
            .iter()
            .map(|o| match o {
                Op::Start { key, .. } => key.clone(),
                Op::Stop(k) => panic!("unexpected stop {k:?}"),
            })
            .collect();
        assert_eq!(started, vec![key("mine", "a"), key("mine", "b")]);
        assert_eq!(rt.take_output(&key("mine", "a")).unwrap(), b"started img\n");
    }

    #[test]
    fn exited_container_is_restarted() {
        let pods = vec![pod("p", Some(NODE), vec![c("a", "img")])];
        let mut rt = FakeRuntime::default();
        sync(&mut rt, &pods);
        rt.exit(&key("p", "a"), 1);
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Start {
                    key: key("p", "a"),
                    spec: c("a", "img")
                }
            ]
        );
        assert_eq!(rt.list()[0].state, ContainerState::Running);
    }

    #[test]
    fn image_change_replaces_the_container() {
        let mut pods = vec![pod("p", Some(NODE), vec![c("a", "v1"), c("b", "v1")])];
        let mut rt = FakeRuntime::default();
        sync(&mut rt, &pods);
        pods[0].spec.containers[0].image = "v2".into();
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Start {
                    key: key("p", "a"),
                    spec: c("a", "v2")
                }
            ]
        );
        let images: Vec<_> = rt.list().into_iter().map(|r| r.spec.image).collect();
        assert_eq!(images, vec!["v2", "v1"]);
    }

    #[test]
    fn orphans_are_stopped() {
        let mut pods = vec![
            pod("gone", Some(NODE), vec![c("a", "img")]),
            pod("moved", Some(NODE), vec![c("a", "img")]),
            pod("p", Some(NODE), vec![c("a", "img"), c("dropped", "img")]),
        ];
        let mut rt = FakeRuntime::default();
        sync(&mut rt, &pods);
        pods.remove(0); // Pod deleted.
        pods[0].spec.node_name = Some("n2".into()); // Rebound elsewhere.
        pods[1].spec.containers.pop(); // Container removed from the spec.
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("gone", "a")),
                Op::Stop(key("moved", "a")),
                Op::Stop(key("p", "dropped")),
            ]
        );
        assert_eq!(rt.list().len(), 1);
    }

    #[test]
    fn failed_ops_are_reported_and_replanned() {
        let pods = vec![pod("p", Some(NODE), vec![c("a", "img")])];
        let mut rt = FakeRuntime::default();
        // Stale observation: the runtime is empty but we claim it runs v0.
        let stale = vec![RunningContainer {
            key: key("p", "a"),
            spec: c("a", "v0"),
            state: ContainerState::Running,
        }];
        let failed = apply(&mut rt, plan(NODE, &pods, &stale));
        assert_eq!(
            failed,
            vec![(
                Op::Stop(key("p", "a")),
                RuntimeError::NotFound(key("p", "a"))
            )]
        );
        // The start still ran, so a fresh plan converges.
        assert_eq!(plan(NODE, &pods, &rt.list()), vec![]);
    }

    /// Random desired/running states always converge in one plan+apply, and
    /// the runtime then holds exactly the wanted containers.
    #[test]
    fn random_states_converge_in_one_pass() {
        let mut seed: u64 = 0x5eed;
        let mut rnd = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let phases = [
            PodPhase::Pending,
            PodPhase::Running,
            PodPhase::Succeeded,
            PodPhase::Failed,
        ];
        for _ in 0..2000 {
            let mut rt = FakeRuntime::default();
            for round in 0..4 {
                let mut pods = Vec::new();
                for p in 0..rnd(5) {
                    let node = ["n1", "n2"][rnd(2) as usize];
                    let cs = (0..rnd(3))
                        .map(|i| c(&format!("c{i}"), &format!("v{}", rnd(2))))
                        .collect();
                    let mut pd = pod(&format!("p{p}"), Some(node), cs);
                    pd.status.phase = phases[rnd(4) as usize];
                    pods.push(pd);
                }
                for r in rt.list() {
                    if rnd(3) == 0 {
                        rt.exit(&r.key, 1);
                    }
                }
                sync(&mut rt, &pods);
                let mut want: Vec<(ContainerKey, String)> = pods
                    .iter()
                    .filter(|p| p.spec.node_name.as_deref() == Some(NODE))
                    .filter(|p| matches!(p.status.phase, PodPhase::Pending | PodPhase::Running))
                    .flat_map(|p| {
                        p.spec
                            .containers
                            .iter()
                            .map(|c| (key(&p.metadata.name, &c.name), c.image.clone()))
                    })
                    .collect();
                want.sort();
                let have: Vec<_> = rt
                    .list()
                    .into_iter()
                    .inspect(|r| assert_eq!(r.state, ContainerState::Running, "round {round}"))
                    .map(|r| (r.key, r.spec.image))
                    .collect();
                assert_eq!(have, want, "round {round}");
            }
        }
    }
}
