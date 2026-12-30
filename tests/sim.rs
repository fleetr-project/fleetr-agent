//! fleetr-sim chaos test for the agent sync planner and node lease
//! (fleetr-project/fleetr-agent#53).
//!
//! Two agent actors run this crate's real [`fleetr_agent::plan`] /
//! [`fleetr_agent::plan_fenced`] and [`fleetr_agent::LeaseRenewer`] against
//! a fake store actor. The store holds Pod and Lease objects with uids and
//! resourceVersions; a lease renewal is a compare-and-swap on the Lease's
//! resourceVersion, exactly the optimistic-concurrency write the real API
//! requires. One simulator tick is 100 ms of virtual time, so the 3 s lease
//! TTL is 30 ticks, renewals are due every 10 ticks, and an agent fences
//! itself 20 ticks after its last acknowledged renewal, before the store
//! judges the lease expired at 30 ticks.
//!
//! The store drives a fixed workload while messages are dropped,
//! duplicated, delayed, reordered, partitioned and actors crash: it deletes
//! Pods (a partitioned agent may still be listed a deleted Pod), creates
//! replacements on the other agent, and migrates one Pod between agents.
//! Migration unassigns the Pod first and assigns it to the other agent only
//! after the old agent reports, from a snapshot at least as new as the
//! unassignment, that it no longer runs the Pod, or after the old agent's
//! lease expires in the store — the two conditions under which a controller
//! may safely reschedule.
//!
//! Safety rests on three adapter rules, all modelled on the real agent:
//! snapshots carry the store revision and an agent ignores one older than
//! the last it applied (a watch bookmark, kept across crashes); a fenced
//! agent stops everything and, once its lease is acknowledged again, starts
//! nothing until it has applied a snapshot at least as new as that
//! acknowledgement (a re-list after reconnect, so a delayed pre-partition
//! snapshot cannot resurrect a deleted or migrated Pod); and a renewal is
//! stamped with the attempt start, per [`fleetr_agent::LeaseRenewer`].
//!
//! Invariants, checked after every simulator step: an agent never plans
//! Running (reports Ready) a Pod uid whose deletion or unassignment it has
//! already acknowledged in an applied snapshot; no Pod uid is planned
//! Running by both agents at once; and a fenced agent plans nothing.
//! After the chaos phase the faults stop, the partition heals, crashed
//! actors restart, and every assigned Pod must be Running on exactly its
//! assigned agent with both Leases fresh.
//!
//! The test can fail: an agent that ignores deletions — retaining Pods
//! bound to it that vanished from a newer snapshot instead of replacing
//! `known_pods` in `Agent::apply_snapshot` — keeps planning a deleted Pod
//! Running after acknowledging its deletion and trips the first invariant.
//! That mutant was verified locally and is not committed.

use fleetr_agent::sync::fake::FakeRuntime;
use fleetr_agent::{
    apply, plan, plan_fenced, ContainerRuntime, ContainerState, LeaseRenewer, PodNetwork,
};
use fleetr_api::types::{Container, Lease, LeaseSpec, ObjectMeta, Pod, PodSpec, PodStatus};
use fleetr_sim::{Faults, Input, Node as SimNode, NodeId, Sim, Stats, Time};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

const STORE: NodeId = 0;
const AGENTS: [NodeId; 2] = [1, 2];
const TICK_MS: u64 = 100;
const TTL_MS: u64 = 3000;
const SEEDS: u64 = 150;

fn node_name(id: NodeId) -> &'static str {
    match id {
        1 => "n0",
        2 => "n1",
        _ => unreachable!("only agents have node names"),
    }
}

#[derive(Clone, Debug)]
enum Msg {
    /// Agent -> store: send me a snapshot.
    Poll,
    /// Store -> agent: every Pod as of `revision`, plus the requesting
    /// agent's Lease resourceVersion (so a restarted agent can learn it).
    Snapshot {
        revision: u64,
        pods: Vec<Pod>,
        lease_rv: u64,
    },
    /// Agent -> store: renew my Lease, CAS on `resource_version`.
    RenewLease {
        node: String,
        resource_version: u64,
        attempt_started_ms: u64,
    },
    /// Store -> agent: the renewal was accepted at store `revision`.
    LeaseAck {
        resource_version: u64,
        attempt_started_ms: u64,
        revision: u64,
    },
    /// Store -> agent: the renewal lost the CAS; this is the current
    /// resourceVersion as of store `revision`.
    LeaseConflict {
        resource_version: u64,
        revision: u64,
    },
    /// Agent -> store: the Pod uids I currently plan Running, from the
    /// snapshot at `applied_revision`.
    Report {
        node: String,
        running_uids: BTreeSet<String>,
        applied_revision: u64,
        sent_ms: u64,
    },
}

/// One in-flight Pod migration between agents.
#[derive(Clone)]
struct Migration {
    pod: String,
    uid: String,
    from: String,
    to: String,
    /// Store revision of the unassignment; the old agent's report must be
    /// based on a snapshot at least this new to count as acknowledgement.
    revision: u64,
    started_ms: u64,
}

/// Fake API store: the only durable actor. Every write bumps the store
/// revision and stamps it as the object's resourceVersion.
#[derive(Clone)]
struct Store {
    pods: Vec<Pod>,
    leases: BTreeMap<String, Lease>,
    /// When each Lease's resourceVersion last changed, on the store's
    /// clock; expiry is judged from this, not the writer's stamp.
    lease_changed_ms: BTreeMap<String, Option<u64>>,
    /// Last report per node: (sent_ms, applied_revision, running uids).
    reports: BTreeMap<String, (u64, u64, BTreeSet<String>)>,
    migration: Option<Migration>,
    revision: u64,
    lease_renewals: u64,
    lease_conflicts: u64,
    deletions: u64,
}

impl Store {
    fn bump(&mut self) -> u64 {
        self.revision += 1;
        self.revision
    }

    fn lease_fresh(&self, node: &str, now_ms: u64) -> bool {
        self.lease_changed_ms
            .get(node)
            .copied()
            .flatten()
            .is_some_and(|t| now_ms < t + TTL_MS)
    }

    fn pod(&mut self, name: &str, uid: &str, node: &str) {
        let revision = self.bump();
        self.pods.push(Pod {
            metadata: ObjectMeta {
                name: name.into(),
                uid: uid.into(),
                resource_version: revision,
                ..Default::default()
            },
            spec: PodSpec {
                containers: vec![Container {
                    name: "c".into(),
                    image: "img".into(),
                    ..Default::default()
                }],
                node_name: Some(node.into()),
                ..Default::default()
            },
            status: PodStatus::default(),
        });
    }

    fn delete(&mut self, name: &str) {
        if self.pods.iter().any(|p| p.metadata.name == name) {
            self.pods.retain(|p| p.metadata.name != name);
            self.bump();
            self.deletions += 1;
        }
    }

    /// The fixed workload. Level-triggered (`now >= t` plus an existence
    /// check) so a store crash on the exact tick cannot skip an event.
    fn workload(&mut self, now: Time) {
        let now_ms = now * TICK_MS;
        if now >= 50 {
            self.delete("p0");
        }
        if now >= 90 && !self.pods.iter().any(|p| p.metadata.name == "p6") {
            self.pod("p6", "uid-p6", "n1");
        }
        if now >= 130 && self.migration.is_none() {
            if let Some(pod) = self
                .pods
                .iter()
                .find(|p| p.metadata.name == "p3" && p.spec.node_name.as_deref() == Some("n1"))
                .cloned()
            {
                let revision = self.bump();
                let stored = self
                    .pods
                    .iter_mut()
                    .find(|p| p.metadata.name == "p3")
                    .expect("p3 was just found");
                stored.spec.node_name = None;
                stored.metadata.resource_version = revision;
                self.migration = Some(Migration {
                    pod: "p3".into(),
                    uid: pod.metadata.uid,
                    from: "n1".into(),
                    to: "n0".into(),
                    revision,
                    started_ms: now_ms,
                });
            }
        }
        if now >= 200 {
            self.delete("p5");
        }
        if now >= 240 && !self.pods.iter().any(|p| p.metadata.name == "p7") {
            self.pod("p7", "uid-p7", "n0");
        }
        self.finish_migration(now_ms);
    }

    fn finish_migration(&mut self, now_ms: u64) {
        let Some(migration) = &self.migration else {
            return;
        };
        let acknowledged = self.reports.get(&migration.from).is_some_and(
            |(sent_ms, applied_revision, running)| {
                *sent_ms > migration.started_ms
                    && *applied_revision >= migration.revision
                    && !running.contains(&migration.uid)
            },
        );
        if !acknowledged && self.lease_fresh(&migration.from, now_ms) {
            return;
        }
        let migration = self.migration.take().expect("checked above");
        let revision = self.bump();
        if let Some(pod) = self
            .pods
            .iter_mut()
            .find(|p| p.metadata.name == migration.pod)
        {
            pod.spec.node_name = Some(migration.to);
            pod.metadata.resource_version = revision;
        }
    }
}

/// One node agent. The runtime is shared across crashes (containers keep
/// running while the agent process is down, and the restarted agent fences
/// or reconciles them); the watch bookmark and acknowledged deletions are
/// durable; the lease state is not, so a restarted agent is fenced until
/// it renews again and re-lists.
struct Agent {
    node: &'static str,
    /// Poll phase offset, so the two agents poll on different ticks.
    offset: u64,
    renewer: LeaseRenewer,
    /// Known Lease resourceVersion; 0 means unknown (after a restart).
    lease_rv: u64,
    /// Highest store revision a lease ack/conflict/snapshot has shown, so
    /// a delayed older conflict cannot regress `lease_rv`.
    lease_revision_seen: u64,
    last_ack_attempt_ms: Option<u64>,
    runtime: Rc<RefCell<FakeRuntime>>,
    known_pods: Vec<Pod>,
    applied_revision: u64,
    /// Pod uids this agent has acknowledged as deleted or unassigned.
    acked_gone: BTreeSet<String>,
    /// Pod uids currently planned Running (reported Ready).
    planned_running: BTreeSet<String>,
    /// Set while fenced; the next lease ack then demands a fresh list.
    needs_fresh_list: bool,
    /// Starts are withheld until a snapshot at least this new is applied.
    min_snapshot_revision: u64,
    fenced_ticks: u64,
}

impl Agent {
    fn new(node: &'static str, offset: u64, slice: &str) -> Self {
        let mut runtime = FakeRuntime::default();
        runtime
            .ensure_network(Some(&PodNetwork::parse(slice, 1500).expect("valid slice")))
            .expect("fake runtime accepts a slice");
        Agent {
            node,
            offset,
            renewer: LeaseRenewer::new(TTL_MS),
            lease_rv: 0,
            lease_revision_seen: 0,
            last_ack_attempt_ms: None,
            runtime: Rc::new(RefCell::new(runtime)),
            known_pods: Vec::new(),
            applied_revision: 0,
            acked_gone: BTreeSet::new(),
            planned_running: BTreeSet::new(),
            needs_fresh_list: true,
            min_snapshot_revision: 0,
            fenced_ticks: 0,
        }
    }

    fn running_uids(&self) -> BTreeSet<String> {
        self.runtime
            .borrow()
            .list()
            .into_iter()
            .filter(|c| c.state == ContainerState::Running)
            .map(|c| c.key.uid)
            .collect()
    }

    /// One reconcile pass with the real planner, then the Ready report.
    fn sync(&mut self, now_ms: u64) -> Msg {
        let mut runtime = self.runtime.borrow_mut();
        let ops =
            if self.renewer.fenced(now_ms) || self.applied_revision < self.min_snapshot_revision {
                plan_fenced(&runtime.list())
            } else {
                plan(self.node, &self.known_pods, &runtime.list(), true)
            };
        let failed = apply(&mut *runtime, ops);
        assert!(
            failed.is_empty(),
            "{}: plan ops failed: {failed:?}",
            self.node
        );
        drop(runtime);
        self.planned_running = self.running_uids();
        Msg::Report {
            node: self.node.into(),
            running_uids: self.planned_running.clone(),
            applied_revision: self.applied_revision,
            sent_ms: now_ms,
        }
    }

    fn apply_snapshot(
        &mut self,
        revision: u64,
        pods: Vec<Pod>,
        lease_rv: u64,
        now_ms: u64,
    ) -> Option<Msg> {
        if revision < self.applied_revision {
            return None; // stale or reordered snapshot
        }
        let mine = |pods: &[Pod]| -> BTreeSet<String> {
            pods.iter()
                .filter(|p| p.spec.node_name.as_deref() == Some(self.node))
                .map(|p| p.metadata.uid.clone())
                .collect()
        };
        let before = mine(&self.known_pods);
        let after = mine(&pods);
        for uid in before.difference(&after) {
            self.acked_gone.insert(uid.clone());
        }
        for uid in &after {
            self.acked_gone.remove(uid);
        }
        self.known_pods = pods;
        self.applied_revision = revision;
        if self.lease_rv == 0 {
            self.lease_rv = lease_rv;
            self.lease_revision_seen = self.lease_revision_seen.max(revision);
        }
        Some(self.sync(now_ms))
    }

    fn on_tick(&mut self, now: Time) -> Vec<(NodeId, Msg)> {
        let now_ms = now * TICK_MS;
        let mut out = Vec::new();
        if self.renewer.fenced(now_ms) {
            self.needs_fresh_list = true;
            self.fenced_ticks += 1;
            let report = self.sync(now_ms);
            out.push((STORE, report));
        }
        if self.renewer.due(now_ms) && self.lease_rv != 0 {
            out.push((
                STORE,
                Msg::RenewLease {
                    node: self.node.into(),
                    resource_version: self.lease_rv,
                    attempt_started_ms: now_ms,
                },
            ));
        }
        if now % 3 == self.offset {
            out.push((STORE, Msg::Poll));
        }
        out
    }

    fn on_ack(
        &mut self,
        resource_version: u64,
        attempt_started_ms: u64,
        revision: u64,
        now_ms: u64,
    ) -> Option<Msg> {
        if self
            .last_ack_attempt_ms
            .is_some_and(|t| attempt_started_ms < t)
        {
            return None; // delayed ack for an older attempt
        }
        self.last_ack_attempt_ms = Some(attempt_started_ms);
        self.lease_rv = resource_version;
        self.lease_revision_seen = self.lease_revision_seen.max(revision);
        self.renewer.renewed(attempt_started_ms);
        if self.needs_fresh_list {
            self.min_snapshot_revision = self.min_snapshot_revision.max(revision);
            self.needs_fresh_list = false;
        }
        Some(self.sync(now_ms))
    }
}

enum Actor {
    Store(Store),
    Agent(Agent),
}

struct Member {
    actor: Actor,
}

impl SimNode for Member {
    type Msg = Msg;
    type Cmd = ();

    fn handle(&mut self, now: Time, input: Input<Msg, ()>) -> Vec<(NodeId, Msg)> {
        let now_ms = now * TICK_MS;
        match (&mut self.actor, input) {
            (Actor::Store(store), Input::Tick) => {
                store.workload(now);
                Vec::new()
            }
            (Actor::Store(store), Input::Message { from, msg }) => match msg {
                Msg::Poll => vec![(
                    from,
                    Msg::Snapshot {
                        revision: store.revision,
                        pods: store.pods.clone(),
                        lease_rv: store.leases[node_name(from)].metadata.resource_version,
                    },
                )],
                Msg::RenewLease {
                    node,
                    resource_version,
                    attempt_started_ms,
                } => {
                    let current = store.leases[&node].metadata.resource_version;
                    if resource_version != 0 && resource_version == current {
                        let revision = store.bump();
                        let lease = store.leases.get_mut(&node).expect("lease exists");
                        lease.metadata.resource_version = revision;
                        lease.spec.renew_time_ms = attempt_started_ms;
                        store.lease_changed_ms.insert(node, Some(now_ms));
                        store.lease_renewals += 1;
                        vec![(
                            from,
                            Msg::LeaseAck {
                                resource_version: revision,
                                attempt_started_ms,
                                revision,
                            },
                        )]
                    } else {
                        store.lease_conflicts += 1;
                        vec![(
                            from,
                            Msg::LeaseConflict {
                                resource_version: current,
                                revision: store.revision,
                            },
                        )]
                    }
                }
                Msg::Report {
                    node,
                    running_uids,
                    applied_revision,
                    sent_ms,
                } => {
                    let stale = store
                        .reports
                        .get(&node)
                        .is_some_and(|(last_sent, _, _)| sent_ms < *last_sent);
                    if !stale {
                        store
                            .reports
                            .insert(node, (sent_ms, applied_revision, running_uids));
                    }
                    Vec::new()
                }
                Msg::Snapshot { .. } | Msg::LeaseAck { .. } | Msg::LeaseConflict { .. } => {
                    Vec::new()
                }
            },
            (Actor::Agent(agent), Input::Tick) => agent.on_tick(now),
            (Actor::Agent(agent), Input::Message { msg, .. }) => match msg {
                Msg::Snapshot {
                    revision,
                    pods,
                    lease_rv,
                } => agent
                    .apply_snapshot(revision, pods, lease_rv, now_ms)
                    .map(|report| vec![(STORE, report)])
                    .unwrap_or_default(),
                Msg::LeaseAck {
                    resource_version,
                    attempt_started_ms,
                    revision,
                } => agent
                    .on_ack(resource_version, attempt_started_ms, revision, now_ms)
                    .map(|report| vec![(STORE, report)])
                    .unwrap_or_default(),
                Msg::LeaseConflict {
                    resource_version,
                    revision,
                } => {
                    if revision >= agent.lease_revision_seen {
                        agent.lease_rv = resource_version;
                        agent.lease_revision_seen = revision;
                    }
                    Vec::new()
                }
                Msg::Poll | Msg::RenewLease { .. } | Msg::Report { .. } => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    fn recover(&self) -> Self {
        match &self.actor {
            Actor::Store(store) => Member {
                actor: Actor::Store(store.clone()),
            },
            Actor::Agent(agent) => Member {
                actor: Actor::Agent(Agent {
                    node: agent.node,
                    offset: agent.offset,
                    renewer: LeaseRenewer::new(TTL_MS),
                    lease_rv: 0,
                    lease_revision_seen: agent.lease_revision_seen,
                    last_ack_attempt_ms: agent.last_ack_attempt_ms,
                    runtime: Rc::clone(&agent.runtime),
                    known_pods: agent.known_pods.clone(),
                    applied_revision: agent.applied_revision,
                    acked_gone: agent.acked_gone.clone(),
                    planned_running: BTreeSet::new(),
                    needs_fresh_list: true,
                    min_snapshot_revision: agent.min_snapshot_revision,
                    fenced_ticks: agent.fenced_ticks,
                }),
            },
        }
    }

    fn role(&self) -> &'static str {
        match self.actor {
            Actor::Store(_) => "store",
            Actor::Agent(_) => "agent",
        }
    }
}

fn cluster() -> Vec<Member> {
    let mut store = Store {
        pods: Vec::new(),
        leases: BTreeMap::new(),
        lease_changed_ms: BTreeMap::new(),
        reports: BTreeMap::new(),
        migration: None,
        revision: 0,
        lease_renewals: 0,
        lease_conflicts: 0,
        deletions: 0,
    };
    for node in ["n0", "n1"] {
        let revision = store.bump();
        store.leases.insert(
            node.into(),
            Lease {
                metadata: ObjectMeta {
                    name: node.into(),
                    uid: format!("uid-lease-{node}"),
                    resource_version: revision,
                    ..Default::default()
                },
                spec: LeaseSpec { renew_time_ms: 0 },
            },
        );
        store.lease_changed_ms.insert(node.into(), None);
    }
    // Three Pods per agent; p0/p5 are deleted mid-run, p3 migrates n1 -> n0.
    for (name, node) in [
        ("p0", "n0"),
        ("p1", "n1"),
        ("p2", "n0"),
        ("p3", "n1"),
        ("p4", "n0"),
        ("p5", "n1"),
    ] {
        store.pod(name, &format!("uid-{name}"), node);
    }
    vec![
        Member {
            actor: Actor::Store(store),
        },
        Member {
            actor: Actor::Agent(Agent::new("n0", 0, "10.244.0.0/24")),
        },
        Member {
            actor: Actor::Agent(Agent::new("n1", 1, "10.244.1.0/24")),
        },
    ]
}

fn store(sim: &Sim<Member>) -> &Store {
    match &sim.node(STORE).actor {
        Actor::Store(store) => store,
        Actor::Agent(_) => unreachable!("member 0 is the store"),
    }
}

fn agent(sim: &Sim<Member>, id: NodeId) -> &Agent {
    match &sim.node(id).actor {
        Actor::Agent(agent) => agent,
        Actor::Store(_) => unreachable!("members 1 and 2 are agents"),
    }
}

/// The per-step invariants from the module docs.
fn check(sim: &Sim<Member>) -> Result<(), String> {
    let now_ms = sim.now() * TICK_MS;
    let mut planned_by: BTreeMap<&str, &'static str> = BTreeMap::new();
    for id in AGENTS {
        if !sim.is_up(id) {
            continue; // a down agent plans nothing
        }
        let agent = agent(sim, id);
        for uid in &agent.planned_running {
            if agent.acked_gone.contains(uid) {
                return Err(format!(
                    "{} plans {uid} Running after acknowledging its deletion/unassignment",
                    agent.node
                ));
            }
            if let Some(other) = planned_by.insert(uid.as_str(), agent.node) {
                return Err(format!(
                    "{uid} planned Running by both {other} and {}",
                    agent.node
                ));
            }
        }
        if agent.renewer.fenced(now_ms) && !agent.planned_running.is_empty() {
            return Err(format!(
                "{} is fenced but plans {:?} Running",
                agent.node, agent.planned_running
            ));
        }
        if agent.applied_revision < agent.min_snapshot_revision && !agent.planned_running.is_empty()
        {
            return Err(format!(
                "{} plans {:?} Running before its post-fence re-list",
                agent.node, agent.planned_running
            ));
        }
    }
    Ok(())
}

#[test]
fn agent_sync_and_lease_hold_under_chaos() {
    let mut total = Stats::default();
    let mut lease_conflicts = 0u64;
    let mut fenced_ticks = 0u64;
    for seed in 0..SEEDS {
        let mut sim = Sim::new(cluster(), seed, Faults::CHAOS);
        assert_eq!(sim.ids_with_role("agent").len(), 2, "seed {seed}");
        sim.run_checked(400, check)
            .unwrap_or_else(|violation| panic!("chaos phase: {violation}"));
        let stats = sim.stats();
        total.delivered += stats.delivered;
        total.dropped += stats.dropped;
        total.duplicated += stats.duplicated;
        total.reordered += stats.reordered;
        total.partitions += stats.partitions;
        total.crashes += stats.crashes;
        total.restarts += stats.restarts;

        // Heal: no faults, no partition, everyone restarted. The agents
        // keep polling and renewing, so the cluster must converge.
        sim.faults = Faults::NONE;
        sim.heal();
        for id in 0..3 {
            sim.restart(id);
        }
        sim.run_checked(200, check)
            .unwrap_or_else(|violation| panic!("heal phase: {violation}"));

        let now_ms = sim.now() * TICK_MS;
        let store = store(&sim);
        lease_conflicts += store.lease_conflicts;
        assert_eq!(store.deletions, 2, "seed {seed}: workload deletions");
        assert!(store.migration.is_none(), "seed {seed}: migration stuck");
        assert_eq!(store.pods.len(), 6, "seed {seed}: final Pod count");
        let migrated = store
            .pods
            .iter()
            .find(|p| p.metadata.name == "p3")
            .expect("p3 survives");
        assert_eq!(
            migrated.spec.node_name.as_deref(),
            Some("n0"),
            "seed {seed}: p3 migrated to n0"
        );
        for node in ["n0", "n1"] {
            assert!(
                store.lease_fresh(node, now_ms),
                "seed {seed}: Lease {node} not fresh after healing"
            );
        }
        // Every assigned Pod Running on exactly its assigned agent, in the
        // runtime and in the plan; nothing else running anywhere.
        let mut assigned: BTreeSet<String> = BTreeSet::new();
        for pod in &store.pods {
            let node = pod
                .spec
                .node_name
                .as_deref()
                .unwrap_or_else(|| panic!("seed {seed}: {} unassigned", pod.metadata.name));
            assigned.insert(pod.metadata.uid.clone());
            for id in AGENTS {
                let agent = agent(&sim, id);
                let running = agent.running_uids().contains(&pod.metadata.uid);
                assert_eq!(
                    running,
                    agent.node == node,
                    "seed {seed}: {} (uid {}) running on {}, assigned to {node}",
                    pod.metadata.name,
                    pod.metadata.uid,
                    agent.node
                );
            }
        }
        for id in AGENTS {
            let agent = agent(&sim, id);
            fenced_ticks += agent.fenced_ticks;
            assert!(
                !agent.renewer.fenced(now_ms),
                "seed {seed}: {} still fenced after healing",
                agent.node
            );
            assert_eq!(
                agent.planned_running,
                agent.running_uids(),
                "seed {seed}: {} plan and runtime disagree",
                agent.node
            );
        }
        let planned: BTreeSet<String> = AGENTS
            .iter()
            .flat_map(|id| agent(&sim, *id).planned_running.iter().cloned())
            .collect();
        assert_eq!(
            planned, assigned,
            "seed {seed}: planned set != assigned set"
        );
    }
    // The sweep is not vacuous: faults really happened, agents really
    // fenced, and the lease CAS really contended.
    assert!(total.dropped > 0, "no message was ever dropped: {total:?}");
    assert!(
        total.duplicated > 0,
        "no message was ever duplicated: {total:?}"
    );
    assert!(total.reordered > 0, "no message ever reordered: {total:?}");
    assert!(
        total.partitions > 0,
        "no partition ever happened: {total:?}"
    );
    assert!(total.crashes > 0, "no actor ever crashed: {total:?}");
    assert!(total.restarts > 0, "no actor ever restarted: {total:?}");
    assert!(fenced_ticks > 0, "no agent ever fenced");
    assert!(
        lease_conflicts > 0,
        "no lease renewal ever conflicted, so the CAS was never exercised"
    );
}
