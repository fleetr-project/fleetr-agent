//! Pod sync: diff the Pods bound to this Node against the containers the
//! runtime reports, and emit the operations that close the gap.
//!
//! [`plan`] is a pure function, so it is level-triggered: the agent calls it
//! on every tick with fresh observations, and a dropped or failed [`Op`] is
//! simply planned again next time.

use crate::net::PodNetwork;
use fleetr_api::types::{Container, Pod, PodPhase, Probe, RestartPolicy};
use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv4Addr;

/// Identifies one container on this Node: the Pod name, the Pod's
/// server-assigned `uid` (its incarnation, see `ObjectMeta::uid` in
/// fleetr-api) and the container name inside the Pod. An empty `uid`
/// means unknown: a container adopted from a runtime listing that
/// carries no uid. Wanted keys always carry the Pod object's
/// `metadata.uid` (empty only for a Pod that was never stored).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerKey {
    pub pod: String,
    pub uid: String,
    pub container: String,
}

impl ContainerKey {
    /// Whether a container the runtime reports under `self` is the
    /// wanted container `wanted`: same Pod and container names, and
    /// either the same uid or an unknown (empty) reported uid, which
    /// is adopted by name. A reported non-empty uid different from
    /// the wanted uid is a previous incarnation of the Pod and never
    /// matches, however identical the spec.
    pub(crate) fn matches(&self, wanted: &ContainerKey) -> bool {
        self.pod == wanted.pod
            && self.container == wanted.container
            && (self.uid.is_empty() || self.uid == wanted.uid)
    }
}

/// The same container spec with every probe timing field cleared.
fn without_probe_timing(spec: &Container) -> Container {
    let mut spec = spec.clone();
    for probe in [&mut spec.readiness, &mut spec.liveness]
        .into_iter()
        .flatten()
    {
        match probe {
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
            } => {
                *period_ms = None;
                *timeout_ms = None;
                *success_threshold = None;
                *failure_threshold = None;
            }
        }
    }
    spec
}

/// Whether two specs describe the same container run: identical, or
/// differing only in probe timing fields. A timing-only change takes
/// effect on the next tick without restarting the container or dropping its probe state
/// (the counts belong to the incarnation, not the timing).
pub(crate) fn same_container_spec(a: &Container, b: &Container) -> bool {
    a == b || without_probe_timing(a) == without_probe_timing(b)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerState {
    Running,
    Exited { code: i32 },
}

/// A container as the runtime reports it, with the spec it was started from.
/// `pod_ip` is the Pod's address in the Node slice, shared by every
/// container of the Pod; it is `None` for `host_network` Pods and for
/// containers adopted from before Pod networking existed. `incarnation`
/// identifies one run of the container: the caller fills a fresh non-zero
/// value on every start, so a same-spec restart under the same Pod uid is
/// distinguishable from the previous run. `0` means unknown (for example a
/// container adopted from a previous agent process, or a listing that
/// cannot report one yet); consumers must then behave as if the field did
/// not exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningContainer {
    pub key: ContainerKey,
    pub spec: Container,
    pub state: ContainerState,
    pub pod_ip: Option<Ipv4Addr>,
    pub host_network: bool,
    pub incarnation: u64,
}

/// One wanted container: its spec plus the Pod's network mode and restart
/// policy. The mode is part of the wanted state, so flipping
/// `host_network` restarts the container even when the container spec
/// itself is unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wanted {
    pub container: Container,
    pub host_network: bool,
    pub restart_policy: RestartPolicy,
}

impl Wanted {
    /// Whether `r` is this wanted container after a terminal exit: it
    /// exited with the wanted spec and network mode, and the Pod's
    /// restart policy does not restart that exit code. A terminal exit
    /// is kept as-is (not stopped, not restarted) until the Pod's
    /// terminal phase is stored, at which point the Pod leaves the
    /// wanted set and the container is stopped like any other.
    pub(crate) fn is_terminal_exit(&self, r: &RunningContainer) -> bool {
        matches!(r.state, ContainerState::Exited { code } if !self.restart_policy.restarts_on_exit(code))
            && same_container_spec(&r.spec, &self.container)
            && r.host_network == self.host_network
    }
}

// `Container` grew past clippy's variant-size threshold when the Probe
// type gained per-probe timing fields (fleetr-api#125); an `Op` is a
// short-lived plan entry, so boxing the spec would only churn callers.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// Stop the container and remove it from the runtime.
    Stop(ContainerKey),
    Start {
        key: ContainerKey,
        spec: Container,
        host_network: bool,
    },
}

/// Resource usage of one container (fleetr#146). Each field is `None`
/// when unavailable: missing data is a gap, never a zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContainerStats {
    /// Cumulative CPU time consumed, microseconds (counter; resets on
    /// container restart).
    pub cpu_usage_usec: Option<u64>,
    /// Current memory usage in bytes (gauge).
    pub memory_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    NotFound(ContainerKey),
    AlreadyExists(ContainerKey),
    Other(String),
}

/// What the agent needs from a container runtime. The real one lives in
/// `fleetr-runtime`; [`fake::FakeRuntime`] is for tests.
/// The NAT egress table last synced through
/// [`ContainerRuntime::sync_nat_egress`]: (Pod CIDR, Service CIDR,
/// NAT enabled), each CIDR as `(network, prefix_len)`.
pub type NatEgress = ((Ipv4Addr, u8), (Ipv4Addr, u8), bool);

pub trait ContainerRuntime {
    /// Start a container. Fails with `AlreadyExists` if the key is present,
    /// even when that container has exited. A non-`host_network` start
    /// needs the slice from [`ContainerRuntime::ensure_network`] first and
    /// fails visibly without one.
    fn start(
        &mut self,
        key: &ContainerKey,
        spec: &Container,
        host_network: bool,
    ) -> Result<(), RuntimeError>;
    /// Make the Node's Pod slice (bridge, gateway, MTU) ready, or clear it
    /// with `None`. Called before planning starts; the default is for
    /// runtimes with no Pod networking of their own.
    fn ensure_network(&mut self, _network: Option<&PodNetwork>) -> Result<(), RuntimeError> {
        Ok(())
    }
    /// Make the Service cluster IPs held on this Node exactly
    /// `cluster_ips` (as `/32` addresses on the Pod bridge, so the
    /// agent's proxy can listen on them; docs/networking.md, Service
    /// proxy). Called on every reconcile tick after
    /// [`ContainerRuntime::ensure_network`]; stale addresses (deleted
    /// Services) are removed and missing ones (re-)added, which is what
    /// restores them after the bridge was recreated. Returns the
    /// addresses that had to be added: a proxy listener bound to one of
    /// them may predate the address vanishing, so the caller rebinds
    /// those listeners. The default is for runtimes with no bridge of
    /// their own: nothing is held, and binding a cluster IP then fails
    /// visibly in the proxy unless the address is local some other way.
    fn sync_service_addresses(
        &mut self,
        _cluster_ips: &BTreeSet<Ipv4Addr>,
    ) -> Result<BTreeSet<Ipv4Addr>, RuntimeError> {
        Ok(BTreeSet::new())
    }
    /// Reconcile cross-Node Pod routes (docs/cross-node-networking.md,
    /// fleetr-runtime#38): `desired` maps each peer Node's Pod slice
    /// `(network, prefix_len)` to its host address (the next hop);
    /// `pod_cidr` is the cluster Pod CIDR, bounding which stale routes
    /// may be withdrawn. Returns warnings for routes that could not be
    /// installed (off-link peer, operator conflict) for the caller to
    /// log. Called on every tick once the bridge is ensured and the
    /// lease is fresh; a fenced agent must not call it (its routes are
    /// the last known good set). The default is for runtimes with no
    /// host networking of their own.
    fn sync_node_routes(
        &mut self,
        _desired: &BTreeMap<(Ipv4Addr, u8), Ipv4Addr>,
        _pod_cidr: (Ipv4Addr, u8),
        _keep: &BTreeSet<(Ipv4Addr, u8)>,
    ) -> Result<Vec<String>, RuntimeError> {
        Ok(Vec::new())
    }
    /// Reconcile the NAT egress table (docs/cross-node-networking.md,
    /// fleetr-runtime#39, fleetr#157): masquerade Pod traffic leaving
    /// the cluster when `nat_enabled`, or scope the forward accept to
    /// Pod-to-Pod and drop the rest when it is not. `pod_cidr` and
    /// `service_cidr` are the cluster ranges, both excluded from
    /// masquerade. Idempotent whole-table replace, called on every
    /// tick once the bridge is ensured and the lease is fresh; a
    /// fenced agent must not call it. The default is for runtimes
    /// with no host networking of their own.
    fn sync_nat_egress(
        &mut self,
        _pod_cidr: (Ipv4Addr, u8),
        _service_cidr: (Ipv4Addr, u8),
        _nat_enabled: bool,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }
    /// This host's IPv4 interface addresses, so the agent can verify a
    /// `--node-address` is assigned here before registering it as the
    /// next hop for its slice (fleetr#132). Default: none known, so
    /// nothing is registered through such a runtime.
    fn host_ipv4_addrs(&self) -> Result<Vec<(Ipv4Addr, u8)>, RuntimeError> {
        Ok(Vec::new())
    }
    /// Stop the container if running and remove it.
    fn stop(&mut self, key: &ContainerKey) -> Result<(), RuntimeError>;
    fn list(&self) -> Vec<RunningContainer>;
    /// Current resource usage of one container (fleetr#146). The
    /// default reports no data (`None`): runtimes without cgroup
    /// accounting leave a gap in the metrics series instead of
    /// inventing zeros.
    fn stats(&self, _key: &ContainerKey) -> Option<ContainerStats> {
        None
    }
    /// Drain the container's stdout/stderr produced since the last call
    /// (empty if none), merged into one buffer with no stream attribution.
    /// [`crate::logseg::PodLogs::pump`] stores it, tagging the records
    /// `Stream::Merged` until this trait can drain the streams apart.
    fn take_output(&mut self, key: &ContainerKey) -> Result<Vec<u8>, RuntimeError>;
}

/// The containers this Node should run: those of Pods bound to `node` that
/// are Pending or Running, keyed by [`ContainerKey`].
pub(crate) fn wanted(node: &str, pods: &[Pod]) -> BTreeMap<ContainerKey, Wanted> {
    pods.iter()
        .filter(|p| p.spec.node_name.as_deref() == Some(node))
        .filter(|p| matches!(p.status.phase, PodPhase::Pending | PodPhase::Running))
        .flat_map(|p| {
            p.spec.containers.iter().map(move |c| {
                let key = ContainerKey {
                    pod: p.metadata.name.clone(),
                    uid: p.metadata.uid.clone(),
                    container: c.name.clone(),
                };
                (
                    key,
                    Wanted {
                        container: c.clone(),
                        host_network: p.spec.host_network,
                        restart_policy: p.spec.restart_policy,
                    },
                )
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
/// `network_ready` says the Node slice/bridge is up (see
/// [`ContainerRuntime::ensure_network`]). While it is not, starts of
/// non-`host_network` containers are withheld — they would have no Pod IP —
/// but stops are still emitted and `host_network` starts (which need no
/// slice) go ahead.
///
/// Incarnation: a reported container whose key carries a non-empty uid
/// different from the wanted Pod's uid is a previous incarnation of a
/// Pod deleted and recreated under the same name; it is stopped and a
/// fresh container started, even when the spec is identical and even
/// when the old container exited terminally. A reported container with
/// an empty uid (adopted from a listing without uids) matches by Pod
/// and container name and is kept as before.
///
/// The Pod's `restartPolicy` decides what an exit means: an exit the
/// policy restarts (`Always`, or `OnFailure` with a non-zero code) is
/// stopped and started again; a terminal exit (`Never`, or `OnFailure`
/// with code 0) is left in place, neither stopped nor restarted, so the
/// probe tick can keep reporting the Pod's terminal phase from it until
/// that phase is stored. Any spec change (probes included) still
/// restarts, whatever the policy.
///
/// Output is deterministic: all stops first (frees resources and keys), then
/// all starts, each group sorted by key.
pub fn plan(
    node: &str,
    pods: &[Pod],
    running: &[RunningContainer],
    network_ready: bool,
) -> Vec<Op> {
    let want = wanted(node, pods);

    let keep = |r: &RunningContainer| {
        r.state == ContainerState::Running
            && wanted_for(&want, &r.key).is_some_and(|w| {
                same_container_spec(&r.spec, &w.container) && r.host_network == w.host_network
            })
    };

    let terminal =
        |r: &RunningContainer| wanted_for(&want, &r.key).is_some_and(|w| w.is_terminal_exit(r));
    let mut stops: Vec<&RunningContainer> = running
        .iter()
        .filter(|r| !keep(r) && !terminal(r))
        .collect();
    stops.sort_by(|a, b| a.key.cmp(&b.key));
    stops.dedup_by(|a, b| a.key == b.key);

    let mut ops: Vec<Op> = stops.into_iter().map(|r| Op::Stop(r.key.clone())).collect();
    for (key, w) in &want {
        if !network_ready && !w.host_network {
            continue; // no slice yet: this start would get no Pod IP
        }
        if !running
            .iter()
            .any(|r| r.key.matches(key) && (keep(r) || w.is_terminal_exit(r)))
        {
            ops.push(Op::Start {
                key: key.clone(),
                spec: w.container.clone(),
                host_network: w.host_network,
            });
        }
    }
    ops
}

/// The wanted entry a reported container belongs to, if any: the exact
/// key, or — for a reported container with an unknown (empty) uid — the
/// wanted key with the same Pod and container names (adoption). A
/// reported non-empty uid that is not wanted is a previous incarnation
/// and belongs to nothing.
fn wanted_for<'a>(
    want: &'a BTreeMap<ContainerKey, Wanted>,
    reported: &ContainerKey,
) -> Option<&'a Wanted> {
    if let Some(w) = want.get(reported) {
        return Some(w);
    }
    if reported.uid.is_empty() {
        return want
            .iter()
            .find(|(k, _)| reported.matches(k))
            .map(|(_, w)| w);
    }
    None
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
            Op::Start {
                key,
                spec,
                host_network,
            } => rt.start(key, spec, *host_network),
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
        network: Option<PodNetwork>,
        service_addresses: BTreeSet<Ipv4Addr>,
        node_routes: BTreeMap<(Ipv4Addr, u8), Ipv4Addr>,
        nat_egress: Option<NatEgress>,
        nat_egress_syncs: usize,
        nat_egress_error: Option<String>,
        stats: BTreeMap<ContainerKey, ContainerStats>,
    }

    impl FakeRuntime {
        /// Simulate the container writing to stdout/stderr.
        pub fn emit(&mut self, key: &ContainerKey, bytes: &[u8]) {
            self.logs.entry(key.clone()).or_default().extend(bytes);
        }

        /// The cluster IPs the agent last synced onto this Node.
        pub fn service_addresses(&self) -> &BTreeSet<Ipv4Addr> {
            &self.service_addresses
        }

        /// The cross-Node routes the agent last synced onto this Node.
        pub fn node_routes(&self) -> &BTreeMap<(Ipv4Addr, u8), Ipv4Addr> {
            &self.node_routes
        }

        /// The NAT egress table the agent last synced: (Pod CIDR,
        /// Service CIDR, NAT enabled), if it ever synced one.
        pub fn nat_egress(&self) -> Option<NatEgress> {
            self.nat_egress
        }

        /// How many times the agent synced the NAT egress table.
        pub fn nat_egress_syncs(&self) -> usize {
            self.nat_egress_syncs
        }

        /// Script `sync_nat_egress` to fail with this message.
        pub fn set_nat_egress_error(&mut self, error: Option<String>) {
            self.nat_egress_error = error;
        }

        /// Script the usage `stats` reports for a container
        /// (fleetr#146); unscripted containers report no data.
        pub fn set_stats(&mut self, key: &ContainerKey, stats: ContainerStats) {
            self.stats.insert(key.clone(), stats);
        }

        /// Simulate the container's process exiting.
        pub fn exit(&mut self, key: &ContainerKey, code: i32) {
            if let Some(c) = self.containers.get_mut(key) {
                c.state = ContainerState::Exited { code };
            }
        }
    }

    impl FakeRuntime {
        /// The Pod IP for a new non-`host_network` container: a sibling
        /// container of the same Pod shares its address; otherwise the
        /// lowest free address in the slice. Nothing is retained beyond
        /// the container entries, so stopping the Pod's last container
        /// frees the address.
        fn allocate(&self, key: &ContainerKey) -> Result<Ipv4Addr, RuntimeError> {
            let network = self.network.ok_or_else(|| {
                RuntimeError::Other(
                    "pod network slice/bridge not ready: no slice from ensure_network".into(),
                )
            })?;
            // Siblings are containers of the same Pod incarnation
            // (same name and uid); a previous incarnation still
            // listed holds its address as used, never shared.
            let sibling = |c: &RunningContainer| c.key.pod == key.pod && c.key.uid == key.uid;
            if let Some(ip) = self
                .containers
                .values()
                .filter(|c| sibling(c))
                .find_map(|c| c.pod_ip)
            {
                return Ok(ip);
            }
            let used: Vec<Ipv4Addr> = self
                .containers
                .values()
                .filter(|c| !sibling(c))
                .filter_map(|c| c.pod_ip)
                .collect();
            (u32::from(network.slice)..=u32::from(network.broadcast()))
                .map(Ipv4Addr::from)
                .find(|ip| !network.is_reserved(*ip) && !used.contains(ip))
                .ok_or_else(|| {
                    RuntimeError::Other(format!(
                        "no free Pod IP in slice {}/{}: slice exhausted",
                        network.slice, network.prefix_len
                    ))
                })
        }
    }

    impl ContainerRuntime for FakeRuntime {
        fn ensure_network(&mut self, network: Option<&PodNetwork>) -> Result<(), RuntimeError> {
            self.network = network.copied();
            Ok(())
        }

        fn sync_service_addresses(
            &mut self,
            cluster_ips: &BTreeSet<Ipv4Addr>,
        ) -> Result<BTreeSet<Ipv4Addr>, RuntimeError> {
            // Like the real bridge sync: report only what was missing, so
            // a steady-state tick reports nothing and a recreated bridge
            // (simulated by clearing through an empty sync) reports all.
            let added: BTreeSet<Ipv4Addr> = cluster_ips
                .difference(&self.service_addresses)
                .copied()
                .collect();
            self.service_addresses = cluster_ips.clone();
            Ok(added)
        }

        fn sync_node_routes(
            &mut self,
            desired: &BTreeMap<(Ipv4Addr, u8), Ipv4Addr>,
            _pod_cidr: (Ipv4Addr, u8),
            _keep: &BTreeSet<(Ipv4Addr, u8)>,
        ) -> Result<Vec<String>, RuntimeError> {
            self.node_routes = desired.clone();
            Ok(Vec::new())
        }

        fn sync_nat_egress(
            &mut self,
            pod_cidr: (Ipv4Addr, u8),
            service_cidr: (Ipv4Addr, u8),
            nat_enabled: bool,
        ) -> Result<(), RuntimeError> {
            self.nat_egress_syncs += 1;
            if let Some(error) = &self.nat_egress_error {
                return Err(RuntimeError::Other(error.clone()));
            }
            self.nat_egress = Some((pod_cidr, service_cidr, nat_enabled));
            Ok(())
        }

        fn start(
            &mut self,
            key: &ContainerKey,
            spec: &Container,
            host_network: bool,
        ) -> Result<(), RuntimeError> {
            if self.containers.contains_key(key) {
                return Err(RuntimeError::AlreadyExists(key.clone()));
            }
            let pod_ip = if host_network {
                None
            } else {
                Some(self.allocate(key)?)
            };
            self.containers.insert(
                key.clone(),
                RunningContainer {
                    key: key.clone(),
                    spec: (*spec).clone(),
                    state: ContainerState::Running,
                    pod_ip,
                    host_network,
                    incarnation: 0,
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

        fn stats(&self, key: &ContainerKey) -> Option<ContainerStats> {
            self.stats.get(key).copied()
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

    /// A fake runtime with the Node slice already ensured, as the agent
    /// leaves it before planning starts.
    fn fake() -> FakeRuntime {
        let mut rt = FakeRuntime::default();
        rt.ensure_network(Some(&PodNetwork::parse("10.244.0.0/24", 1500).unwrap()))
            .unwrap();
        rt
    }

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
        let mut p = pod(name, Some(NODE), containers);
        p.metadata.uid = uid.into();
        p
    }

    /// Plan + apply once, assert no failures, and assert the result is a
    /// fixed point (a second plan is empty).
    fn sync(rt: &mut FakeRuntime, pods: &[Pod]) -> Vec<Op> {
        let ops = plan(NODE, pods, &rt.list(), true);
        assert_eq!(apply(rt, ops.clone()), vec![]);
        assert_eq!(plan(NODE, pods, &rt.list(), true), vec![]);
        ops
    }

    fn rc(k: ContainerKey, spec: Container, state: ContainerState) -> RunningContainer {
        RunningContainer {
            key: k,
            spec,
            state,
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }
    }

    #[test]
    fn fake_sync_service_addresses_reports_only_newly_added() {
        let mut rt = FakeRuntime::default();
        let set = |ips: &[&str]| -> BTreeSet<Ipv4Addr> {
            ips.iter().map(|ip| ip.parse().unwrap()).collect()
        };
        // First sync adds (the proxy binds); steady state reports
        // nothing (no listener rebinds on every tick).
        assert_eq!(
            rt.sync_service_addresses(&set(&["10.96.0.1", "10.96.0.2"]))
                .unwrap(),
            set(&["10.96.0.1", "10.96.0.2"])
        );
        assert!(rt
            .sync_service_addresses(&set(&["10.96.0.1", "10.96.0.2"]))
            .unwrap()
            .is_empty());
        // A deleted Service's address is dropped, a new one reported.
        assert_eq!(
            rt.sync_service_addresses(&set(&["10.96.0.2", "10.96.0.3"]))
                .unwrap(),
            set(&["10.96.0.3"])
        );
        assert_eq!(rt.service_addresses(), &set(&["10.96.0.2", "10.96.0.3"]));
        // Empty sync (all Services gone) holds nothing.
        assert!(rt.sync_service_addresses(&set(&[])).unwrap().is_empty());
        assert!(rt.service_addresses().is_empty());
    }

    #[test]
    fn fenced_plan_stops_everything_and_starts_nothing() {
        let pods = vec![
            pod("p", Some(NODE), vec![c("a", "img"), c("b", "img")]),
            pod("q", Some(NODE), vec![c("x", "img")]),
        ];
        let mut rt = fake();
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
        let starts = plan(NODE, &pods, &rt.list(), true);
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
            plan(NODE, &pods, &running, true),
            vec![
                Op::Stop(k.clone()),
                Op::Start {
                    key: k.clone(),
                    spec: c("a", "new"),
                    host_network: false
                }
            ]
        );

        // One matching Running entry and one exited duplicate: a single Stop
        // and no Start in this pass (converges on the next tick).
        let running = vec![
            rc(k.clone(), c("a", "new"), ContainerState::Running),
            rc(k.clone(), c("a", "new"), ContainerState::Exited { code: 1 }),
        ];
        assert_eq!(plan(NODE, &pods, &running, true), vec![Op::Stop(k)]);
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
        let mut rt = fake();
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
        let mut rt = fake();
        sync(&mut rt, &pods);
        rt.exit(&key("p", "a"), 1);
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Start {
                    key: key("p", "a"),
                    spec: c("a", "img"),
                    host_network: false
                }
            ]
        );
        assert_eq!(rt.list()[0].state, ContainerState::Running);
    }

    /// fleetr-agent#43: the restart decision per policy and exit code.
    /// The default Pod (no policy set) is `Always`. A terminal exit is
    /// left in place: no Stop, no Start, and planning again is a fixed
    /// point. This fails if the policy is ignored.
    #[test]
    fn restart_policy_decides_whether_an_exit_restarts() {
        for (policy, code, restarts) in [
            (RestartPolicy::Always, 0, true),
            (RestartPolicy::Always, 1, true),
            (RestartPolicy::OnFailure, 0, false),
            (RestartPolicy::OnFailure, 1, true),
            (RestartPolicy::Never, 0, false),
            (RestartPolicy::Never, 1, false),
        ] {
            let mut pods = vec![pod("p", Some(NODE), vec![c("a", "img")])];
            pods[0].spec.restart_policy = policy;
            let mut rt = fake();
            sync(&mut rt, &pods);
            rt.exit(&key("p", "a"), code);
            let ops = plan(NODE, &pods, &rt.list(), true);
            if restarts {
                assert_eq!(
                    ops,
                    vec![
                        Op::Stop(key("p", "a")),
                        Op::Start {
                            key: key("p", "a"),
                            spec: c("a", "img"),
                            host_network: false
                        }
                    ],
                    "{policy:?} exit {code} must restart"
                );
            } else {
                assert_eq!(ops, vec![], "{policy:?} exit {code} is terminal");
                // Still terminal on the next tick, and the exited
                // container is still listed for the phase decision.
                assert_eq!(plan(NODE, &pods, &rt.list(), true), vec![]);
                assert_eq!(rt.list()[0].state, ContainerState::Exited { code });
            }
        }
        // Default (field absent in the spec) behaves as Always, exit 0
        // included.
        let pods = vec![pod("p", Some(NODE), vec![c("a", "img")])];
        assert_eq!(pods[0].spec.restart_policy, RestartPolicy::Always);
        let mut rt = fake();
        sync(&mut rt, &pods);
        rt.exit(&key("p", "a"), 0);
        assert_eq!(plan(NODE, &pods, &rt.list(), true).len(), 2);
    }

    /// fleetr-agent#51: changing only probe timing fields does not
    /// restart the container (the new timing applies to the running
    /// incarnation); a probe target change still does.
    #[test]
    fn probe_timing_change_does_not_restart_the_container() {
        let probe = |port, period_ms| {
            Some(Probe::Tcp {
                port,
                period_ms,
                timeout_ms: None,
                success_threshold: None,
                failure_threshold: None,
            })
        };
        let mut a = c("a", "img");
        a.readiness = probe(80, None);
        let mut pods = vec![pod("p", Some(NODE), vec![a])];
        let mut rt = fake();
        sync(&mut rt, &pods);
        pods[0].spec.containers[0].readiness = probe(80, Some(500));
        assert_eq!(plan(NODE, &pods, &rt.list(), true), vec![]);
        pods[0].spec.containers[0].readiness = probe(81, Some(500));
        let ops = plan(NODE, &pods, &rt.list(), true);
        assert_eq!(ops.len(), 2, "target change restarts: {ops:?}");
    }

    #[test]
    fn image_change_replaces_the_container() {
        let mut pods = vec![pod("p", Some(NODE), vec![c("a", "v1"), c("b", "v1")])];
        let mut rt = fake();
        sync(&mut rt, &pods);
        pods[0].spec.containers[0].image = "v2".into();
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Start {
                    key: key("p", "a"),
                    spec: c("a", "v2"),
                    host_network: false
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
        let mut rt = fake();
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
        let mut rt = fake();
        // Stale observation: the runtime is empty but we claim it runs v0.
        let stale = vec![RunningContainer {
            key: key("p", "a"),
            spec: c("a", "v0"),
            state: ContainerState::Running,
            pod_ip: None,
            host_network: false,
            incarnation: 0,
        }];
        let failed = apply(&mut rt, plan(NODE, &pods, &stale, true));
        assert_eq!(
            failed,
            vec![(
                Op::Stop(key("p", "a")),
                RuntimeError::NotFound(key("p", "a"))
            )]
        );
        // The start still ran, so a fresh plan converges.
        assert_eq!(plan(NODE, &pods, &rt.list(), true), vec![]);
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
            let mut rt = fake();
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

    fn host_pod(name: &str, containers: Vec<Container>) -> Pod {
        let mut p = pod(name, Some(NODE), containers);
        p.spec.host_network = true;
        p
    }

    #[test]
    fn plan_withholds_non_host_starts_until_network_ready() {
        let pods = vec![
            pod("p", Some(NODE), vec![c("a", "img")]),
            host_pod("h", vec![c("a", "img")]),
        ];
        // An orphaned container is still stopped while the slice is down,
        // and the hostNetwork Pod still starts; only p's start is withheld.
        let running = vec![rc(key("gone", "a"), c("a", "img"), ContainerState::Running)];
        assert_eq!(
            plan(NODE, &pods, &running, false),
            vec![
                Op::Stop(key("gone", "a")),
                Op::Start {
                    key: key("h", "a"),
                    spec: c("a", "img"),
                    host_network: true,
                },
            ]
        );
        // Once ready, both start.
        assert_eq!(plan(NODE, &pods, &[], true).len(), 2);
        // A kept non-host container is not stopped just because the slice
        // later reports not-ready.
        let mut rt = fake();
        sync(&mut rt, &pods);
        assert_eq!(plan(NODE, &pods, &rt.list(), false), vec![]);
    }

    #[test]
    fn host_network_flip_forces_a_restart() {
        let mut pods = vec![pod("p", Some(NODE), vec![c("a", "img")])];
        let mut rt = fake();
        sync(&mut rt, &pods);
        assert_eq!(rt.list()[0].pod_ip, Some("10.244.0.2".parse().unwrap()));
        // Same container spec, flipped network mode: stop + start, no IP.
        pods[0].spec.host_network = true;
        let ops = sync(&mut rt, &pods);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key("p", "a")),
                Op::Start {
                    key: key("p", "a"),
                    spec: c("a", "img"),
                    host_network: true,
                },
            ]
        );
        assert_eq!(rt.list()[0].pod_ip, None);
        assert!(rt.list()[0].host_network);
        // And back: an IP is allocated again.
        pods[0].spec.host_network = false;
        sync(&mut rt, &pods);
        assert_eq!(rt.list()[0].pod_ip, Some("10.244.0.2".parse().unwrap()));
    }

    #[test]
    fn fake_allocates_shares_and_frees_pod_ips() {
        let mut rt = fake();
        let start = |rt: &mut FakeRuntime, p: &str, cname: &str| {
            rt.start(&key(p, cname), &c(cname, "img"), false).unwrap()
        };
        let ip_of = |rt: &FakeRuntime, p: &str, cname: &str| {
            rt.list()
                .into_iter()
                .find(|r| r.key == key(p, cname))
                .unwrap()
                .pod_ip
        };
        start(&mut rt, "p", "a");
        start(&mut rt, "p", "b"); // sibling shares the Pod IP
        start(&mut rt, "q", "a");
        // Lowest free first: .0 network and .1 gateway are reserved.
        assert_eq!(ip_of(&rt, "p", "a"), Some("10.244.0.2".parse().unwrap()));
        assert_eq!(ip_of(&rt, "p", "b"), Some("10.244.0.2".parse().unwrap()));
        assert_eq!(ip_of(&rt, "q", "a"), Some("10.244.0.3".parse().unwrap()));
        // Stopping one sibling keeps the address; stopping the last frees
        // it for the next Pod.
        rt.stop(&key("p", "a")).unwrap();
        start(&mut rt, "r", "a");
        assert_eq!(ip_of(&rt, "r", "a"), Some("10.244.0.4".parse().unwrap()));
        rt.stop(&key("p", "b")).unwrap();
        start(&mut rt, "s", "a");
        assert_eq!(ip_of(&rt, "s", "a"), Some("10.244.0.2".parse().unwrap()));
    }

    #[test]
    fn fake_start_without_network_errors_but_host_network_does_not() {
        let mut rt = FakeRuntime::default();
        let err = rt.start(&key("p", "a"), &c("a", "img"), false).unwrap_err();
        assert!(
            matches!(&err, RuntimeError::Other(m) if m.contains("slice/bridge not ready")),
            "{err:?}"
        );
        assert!(rt.list().is_empty());
        // hostNetwork needs no slice and gets no IP.
        rt.start(&key("h", "a"), &c("a", "img"), true).unwrap();
        assert_eq!(rt.list()[0].pod_ip, None);
        assert!(rt.list()[0].host_network);
        // Clearing the slice makes non-host starts fail again.
        rt.ensure_network(Some(&PodNetwork::parse("10.244.0.0/24", 1500).unwrap()))
            .unwrap();
        rt.start(&key("p", "a"), &c("a", "img"), false).unwrap();
        rt.ensure_network(None).unwrap();
        assert!(rt.start(&key("q", "a"), &c("a", "img"), false).is_err());
    }

    #[test]
    fn fake_slice_exhaustion_names_the_slice() {
        // /30: network, gateway, exactly one Pod address, broadcast.
        let mut rt = FakeRuntime::default();
        rt.ensure_network(Some(&PodNetwork::parse("10.244.0.0/30", 1500).unwrap()))
            .unwrap();
        rt.start(&key("p", "a"), &c("a", "img"), false).unwrap();
        assert_eq!(rt.list()[0].pod_ip, Some("10.244.0.2".parse().unwrap()));
        // A sibling still fits (shares), a second Pod does not.
        rt.start(&key("p", "b"), &c("b", "img"), false).unwrap();
        let err = rt.start(&key("q", "a"), &c("a", "img"), false).unwrap_err();
        assert!(
            matches!(&err, RuntimeError::Other(m) if m.contains("10.244.0.0/30")),
            "{err:?}"
        );
    }

    /// fleetr-agent#45: a Pod deleted and recreated with the same name
    /// and spec between ticks is a new incarnation (new uid): the old
    /// container is stopped and a fresh one started, not kept. This
    /// fails if matching ignores the uid.
    #[test]
    fn recreated_pod_with_new_uid_replaces_its_container() {
        let mut rt = fake();
        let old = vec![pod_uid("p", "Pod/p@1", vec![c("a", "img")])];
        sync(&mut rt, &old);
        let new = vec![pod_uid("p", "Pod/p@2", vec![c("a", "img")])];
        let ops = sync(&mut rt, &new);
        assert_eq!(
            ops,
            vec![
                Op::Stop(key_uid("p", "Pod/p@1", "a")),
                Op::Start {
                    key: key_uid("p", "Pod/p@2", "a"),
                    spec: c("a", "img"),
                    host_network: false,
                },
            ]
        );
        assert_eq!(rt.list()[0].key, key_uid("p", "Pod/p@2", "a"));
    }

    /// fleetr-agent#45: a reported container with an unknown (empty)
    /// uid is adopted by Pod and container name: kept while running,
    /// and left in place after a terminal exit, exactly as before uids
    /// existed. A previous incarnation's terminal exit, by contrast,
    /// is not kept for the recreated Pod.
    #[test]
    fn empty_uid_container_is_adopted_and_old_uid_terminal_exit_is_not() {
        let mut pods = vec![pod_uid("p", "Pod/p@2", vec![c("a", "img")])];
        pods[0].spec.restart_policy = RestartPolicy::Never;

        let adopted = vec![rc(key("p", "a"), c("a", "img"), ContainerState::Running)];
        assert_eq!(plan(NODE, &pods, &adopted, true), vec![]);
        let adopted_exit = vec![rc(
            key("p", "a"),
            c("a", "img"),
            ContainerState::Exited { code: 0 },
        )];
        assert_eq!(plan(NODE, &pods, &adopted_exit, true), vec![]);

        let old_exit = vec![rc(
            key_uid("p", "Pod/p@1", "a"),
            c("a", "img"),
            ContainerState::Exited { code: 0 },
        )];
        assert_eq!(
            plan(NODE, &pods, &old_exit, true),
            vec![
                Op::Stop(key_uid("p", "Pod/p@1", "a")),
                Op::Start {
                    key: key_uid("p", "Pod/p@2", "a"),
                    spec: c("a", "img"),
                    host_network: false,
                },
            ]
        );
    }
}
