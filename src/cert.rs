//! Certificate lifecycle planning: when to request or renew a Pod leaf
//! certificate through the Pod CSR endpoint (fleetr-api#153), and when to
//! request or renew a Service leaf through the Service CSR endpoint
//! (fleetr-api#159).
//!
//! Like [`crate::lease::LeaseRenewer`] and [`crate::backoff::RestartTracker`]
//! this is pure sans-IO: the caller supplies the logical time (`now_ms`) and
//! the set of Pods assigned to this Node (or the (Service, endpoint Pod
//! incarnation) pairs those Pods are endpoints for), and gets back the set
//! to request a CSR for now. Nothing here generates keys or CSRs, talks to
//! the API server, or stores leaves; the agent shell (a follow-up) does that
//! and reports each attempt's outcome back through `record_success` /
//! `record_failure`.
//!
//! Both planners share one core generalized over the key, so the rules
//! below apply identically to [`PodCertPlanner`] (keyed by [`PodKey`]) and
//! [`ServiceCertPlanner`] (keyed by [`ServiceKey`]). The same Pod
//! incarnation can be an endpoint for several Services; each
//! (Service, incarnation) pair is tracked independently, because each
//! needs its own `svc.<name>` leaf.
//!
//! # Rules
//!
//! - A key with no leaf is requested immediately.
//! - A key whose leaf is expired, or whose remaining validity has dropped
//!   to the configured fraction of its total validity (one half by
//!   default, so a one-hour Service leaf renews halfway through its
//!   life), is renewed. The boundary is inclusive: remaining validity
//!   exactly at the fraction renews, one millisecond above it does not.
//! - After a failed request the key backs off exponentially: the delay
//!   after the n-th consecutive failure is `base_ms << (n - 1)`, capped at
//!   `cap_ms`, with no jitter, so the schedule is deterministic. A request
//!   is due again at `failed_at + delay` (inclusive), and only if the key
//!   still needs a certificate then.
//! - A successful request resets the failure streak, so the next failure
//!   waits `base_ms` again. The caller is expected to feed the new leaf
//!   back in as the key's input; `record_success` itself only clears
//!   backoff.
//! - A key that leaves the assigned set drops all planner state: if it
//!   enters again later it starts fresh, with no inherited backoff.
//!
//! `plan` tracks in-flight requests itself: a key it returns is marked in
//! flight and is not returned again until `record_success` /
//! `record_failure` reports the outcome, or the configured in-flight
//! timeout expires with no outcome recorded (a lost outcome must not wedge
//! renewal forever). On expiry the key is returned again and the timeout
//! restarts from that re-request. The caller must still record every
//! attempt it makes; the timeout is only a backstop.
//!
//! Outage bound (fleetr-agent#79, measured by fleetr-sim#20): the old
//! one-third-remaining default did NOT ride out an outage just under one
//! third of a one-hour leaf starting at the renewal point -- the capped
//! backoff retried 10 s after expiry. Renewing at one half remaining
//! does: for a leaf lifetime `L >= 1 h`, an outage shorter than `L / 3`
//! starting at or before the renewal point ends before
//! `renewal + L / 3`, and the next retry follows the last failed attempt
//! by at most the 5 min cap, so a retry lands before
//! `renewal + L / 3 + 300 s <= renewal + L / 2 = expiry` (since
//! `L / 6 >= 600 s > 300 s`). The regression test
//! `default_planner_rides_out_just_under_one_third_outage` pins the
//! one-hour case. Hypothesis (RULES.md #7): the shell wiring preserves
//! this bound end to end. Verify by fault injection: kill the CSR
//! endpoint for a third of a short-lived leaf's validity and check the
//! Pod never serves with an expired leaf.

use std::collections::{BTreeMap, BTreeSet};

/// Planner constants, shared by the Pod and Service planners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertPlannerConfig {
    /// Renew when the remaining validity is at most
    /// `renew_remaining_num / renew_remaining_den` of the total validity.
    pub renew_remaining_num: u64,
    pub renew_remaining_den: u64,
    /// Delay after the first failed request of a streak.
    pub backoff_base_ms: u64,
    /// The backoff delay never grows beyond this.
    pub backoff_cap_ms: u64,
    /// How long a returned key stays in flight with no outcome recorded
    /// before `plan` returns it again. Defaults to the backoff cap: a
    /// request that has produced no outcome for as long as the longest
    /// failure backoff is treated as lost.
    pub in_flight_timeout_ms: u64,
}

impl Default for CertPlannerConfig {
    fn default() -> Self {
        CertPlannerConfig {
            renew_remaining_num: 1,
            renew_remaining_den: 2,
            // The same schedule as the container-restart backoff defaults.
            backoff_base_ms: 10_000,
            backoff_cap_ms: 300_000,
            in_flight_timeout_ms: 300_000,
        }
    }
}

/// The Pod planner's config (see [`CertPlannerConfig`]).
pub type PodCertConfig = CertPlannerConfig;

/// The Service planner's config (see [`CertPlannerConfig`]).
pub type ServiceCertConfig = CertPlannerConfig;

/// Identity of one Pod incarnation: the Pod name plus its server-assigned
/// `metadata.uid`, as in [`crate::sync::ContainerKey`]. A Pod deleted and
/// recreated under the same name has a different uid and gets fresh state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PodKey {
    pub pod: String,
    pub uid: String,
}

/// Identity of one Service leaf obligation: the Service name plus the
/// endpoint Pod incarnation that needs the `svc.<name>` leaf. The same
/// incarnation endpointing two Services is two keys with independent
/// state; a recreated endpoint Pod (new uid) starts fresh.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceKey {
    pub service: String,
    pub pod: PodKey,
}

/// Validity window of the leaf a key currently holds, in the caller's
/// logical milliseconds. Both ends are needed: the renewal rule is a
/// fraction of the total validity, not a fixed lead time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafValidity {
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
}

/// One assigned key as a planner sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertInput<K> {
    pub key: K,
    /// The leaf the key currently holds, or `None` if it has none yet.
    pub leaf: Option<LeafValidity>,
}

/// One assigned Pod as [`PodCertPlanner`] sees it.
pub type PodCertInput = CertInput<PodKey>;

/// One (Service, endpoint incarnation) pair as [`ServiceCertPlanner`]
/// sees it.
pub type ServiceCertInput = CertInput<ServiceKey>;

#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    /// Consecutive failed requests since the last success (or assignment).
    failures: u32,
    /// Earliest time the next request may be made, set by a failure.
    retry_at_ms: Option<u64>,
    /// When `plan` last returned this Pod with no outcome recorded yet.
    in_flight_since_ms: Option<u64>,
}

/// The shared planner core, generalized over the key. In-memory only: an
/// agent restart starts from a clean slate, which is safe because a key
/// with no recorded leaf is simply requested again.
#[derive(Debug)]
struct Planner<K> {
    cfg: CertPlannerConfig,
    entries: BTreeMap<K, Entry>,
}

impl<K: Clone + Ord> Planner<K> {
    /// A planner with `cfg`, clamped so the renewal fraction lies in
    /// `0..=1`, the backoff base is at least 1 ms, the backoff cap
    /// never undercuts the base (a zero base or cap would retry in a
    /// hot loop), and the in-flight timeout is at least 1 ms (a zero
    /// timeout would defeat the in-flight mark entirely).
    fn new(mut cfg: CertPlannerConfig) -> Self {
        cfg.renew_remaining_den = cfg.renew_remaining_den.max(1);
        cfg.renew_remaining_num = cfg.renew_remaining_num.min(cfg.renew_remaining_den);
        cfg.backoff_base_ms = cfg.backoff_base_ms.max(1);
        cfg.backoff_cap_ms = cfg.backoff_cap_ms.max(cfg.backoff_base_ms);
        cfg.in_flight_timeout_ms = cfg.in_flight_timeout_ms.max(1);
        Planner {
            cfg,
            entries: BTreeMap::new(),
        }
    }

    /// The keys to request a CSR for at `now_ms`, given the keys
    /// currently assigned to this Node. State for keys absent from
    /// `assigned` is dropped. Duplicate keys in `assigned` are reported
    /// at most once; the first occurrence decides. Every returned key is
    /// marked in flight at `now_ms` and withheld from later calls until
    /// an outcome is recorded or the in-flight timeout expires
    /// (inclusive: due again at `returned_at + in_flight_timeout_ms`).
    fn plan(&mut self, now_ms: u64, assigned: &[CertInput<K>]) -> BTreeSet<K> {
        let present: BTreeSet<&K> = assigned.iter().map(|i| &i.key).collect();
        self.entries.retain(|key, _| present.contains(key));
        let mut due = BTreeSet::new();
        let mut seen = BTreeSet::new();
        for input in assigned {
            if !seen.insert(&input.key) {
                continue;
            }
            if self.needs_cert(now_ms, input.leaf)
                && self.backoff_elapsed(now_ms, &input.key)
                && !self.in_flight(now_ms, &input.key)
            {
                self.entries
                    .entry(input.key.clone())
                    .or_default()
                    .in_flight_since_ms = Some(now_ms);
                due.insert(input.key.clone());
            }
        }
        due
    }

    /// Record a CSR request the API server accepted for `key`. Resets the
    /// failure streak and clears any pending backoff.
    fn record_success(&mut self, key: &K) {
        self.entries.remove(key);
    }

    /// Record a failed CSR request for `key`, attempted at `at_ms`. Arms
    /// the exponential backoff described in the module docs.
    fn record_failure(&mut self, key: &K, at_ms: u64) {
        let entry = self.entries.entry(key.clone()).or_default();
        entry.in_flight_since_ms = None;
        entry.failures = entry.failures.saturating_add(1);
        let shift = (entry.failures - 1).min(63);
        let delay = self
            .cfg
            .backoff_base_ms
            .saturating_mul(1u64 << shift)
            .min(self.cfg.backoff_cap_ms);
        entry.retry_at_ms = Some(at_ms.saturating_add(delay));
    }

    /// Consecutive failures recorded for `key` (0 if none or unknown).
    fn failures(&self, key: &K) -> u32 {
        self.entries.get(key).map_or(0, |e| e.failures)
    }

    /// Earliest time the next request for `key` may be made, if it is in
    /// backoff.
    fn retry_at_ms(&self, key: &K) -> Option<u64> {
        self.entries.get(key).and_then(|e| e.retry_at_ms)
    }

    fn needs_cert(&self, now_ms: u64, leaf: Option<LeafValidity>) -> bool {
        let Some(leaf) = leaf else {
            return true;
        };
        let total = leaf.expires_at_ms.saturating_sub(leaf.issued_at_ms);
        if total == 0 {
            return true; // a zero-length (or inverted) window is never healthy
        }
        let remaining = leaf.expires_at_ms.saturating_sub(now_ms);
        // remaining / total <= num / den, cross-multiplied in u128 so no
        // validity window can overflow. A not-yet-issued leaf (now before
        // issued_at) has remaining > total and is healthy.
        u128::from(remaining) * u128::from(self.cfg.renew_remaining_den)
            <= u128::from(total) * u128::from(self.cfg.renew_remaining_num)
    }

    /// When `plan` last returned `key` with no outcome recorded since,
    /// if a request for it is in flight.
    fn in_flight_since_ms(&self, key: &K) -> Option<u64> {
        self.entries.get(key).and_then(|e| e.in_flight_since_ms)
    }

    fn backoff_elapsed(&self, now_ms: u64, key: &K) -> bool {
        self.retry_at_ms(key).is_none_or(|t| now_ms >= t)
    }

    fn in_flight(&self, now_ms: u64, key: &K) -> bool {
        self.in_flight_since_ms(key)
            .is_some_and(|t| now_ms < t.saturating_add(self.cfg.in_flight_timeout_ms))
    }
}

/// Defines a public planner wrapper over the shared core, so the Pod and
/// Service planners expose the same API without duplicating the logic.
macro_rules! cert_planner {
    ($name:ident, $key:ty, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $name {
            inner: Planner<$key>,
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new(CertPlannerConfig::default())
            }
        }

        impl $name {
            /// A planner with `cfg`, clamped as described for
            /// [`CertPlannerConfig`]: the renewal fraction lies in
            /// `0..=1`, the backoff base is at least 1 ms, the backoff
            /// cap never undercuts the base, and the in-flight timeout
            /// is at least 1 ms.
            pub fn new(cfg: CertPlannerConfig) -> Self {
                $name {
                    inner: Planner::new(cfg),
                }
            }

            /// The keys to request a CSR for at `now_ms`, given the keys
            /// currently assigned to this Node. State for absent keys is
            /// dropped, duplicates are reported at most once, and every
            /// returned key is marked in flight and withheld until an
            /// outcome is recorded or the in-flight timeout expires
            /// (inclusive; see the module docs).
            pub fn plan(&mut self, now_ms: u64, assigned: &[CertInput<$key>]) -> BTreeSet<$key> {
                self.inner.plan(now_ms, assigned)
            }

            /// Record a CSR request the API server accepted for `key`.
            /// Resets the failure streak and clears any pending backoff.
            pub fn record_success(&mut self, key: &$key) {
                self.inner.record_success(key)
            }

            /// Record a failed CSR request for `key`, attempted at
            /// `at_ms`. Arms the exponential backoff described in the
            /// module docs.
            pub fn record_failure(&mut self, key: &$key, at_ms: u64) {
                self.inner.record_failure(key, at_ms)
            }

            /// Consecutive failures recorded for `key` (0 if none or
            /// unknown).
            pub fn failures(&self, key: &$key) -> u32 {
                self.inner.failures(key)
            }

            /// Earliest time the next request for `key` may be made, if
            /// it is in backoff.
            pub fn retry_at_ms(&self, key: &$key) -> Option<u64> {
                self.inner.retry_at_ms(key)
            }

            /// When `plan` last returned `key` with no outcome recorded
            /// since, if a request for it is in flight.
            pub fn in_flight_since_ms(&self, key: &$key) -> Option<u64> {
                self.inner.in_flight_since_ms(key)
            }
        }
    };
}

cert_planner!(
    PodCertPlanner,
    PodKey,
    "Decides which assigned Pods need a Pod CSR requested now, through \
     the Pod CSR endpoint (fleetr-api#153). In-memory only: an agent \
     restart starts from a clean slate, which is safe because a Pod \
     with no recorded leaf is simply requested again."
);

cert_planner!(
    ServiceCertPlanner,
    ServiceKey,
    "Decides which (Service, endpoint Pod incarnation) pairs need a \
     Service CSR requested now, through the Service CSR endpoint \
     (fleetr-api#159). The caller supplies the pairs this Node's Pods \
     are endpoints for; a pair that leaves that set (Service deleted, \
     Pod no longer an endpoint, Pod departed) drops its state. \
     In-memory only, like [`PodCertPlanner`]."
);

#[cfg(test)]
mod tests {
    use super::*;

    fn key(pod: &str) -> PodKey {
        PodKey {
            pod: pod.into(),
            uid: format!("uid-{pod}"),
        }
    }

    fn input(pod: &str, leaf: Option<LeafValidity>) -> PodCertInput {
        PodCertInput {
            key: key(pod),
            leaf,
        }
    }

    fn leaf(issued_at_ms: u64, expires_at_ms: u64) -> Option<LeafValidity> {
        Some(LeafValidity {
            issued_at_ms,
            expires_at_ms,
        })
    }

    fn planner() -> PodCertPlanner {
        PodCertPlanner::new(PodCertConfig {
            renew_remaining_num: 1,
            renew_remaining_den: 3,
            backoff_base_ms: 100,
            backoff_cap_ms: 250,
            in_flight_timeout_ms: 100,
        })
    }

    #[test]
    fn no_leaf_requests_immediately_healthy_leaf_does_not() {
        let mut p = planner();
        let assigned = [input("bare", None), input("healthy", leaf(0, 300))];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("bare")]));
        // A second plan before any outcome excludes the in-flight Pod.
        assert!(p.plan(0, &assigned).is_empty());
    }

    #[test]
    fn renewal_boundary_is_exact() {
        let mut p = planner();
        // Total validity 300, so renewal is due at 100 ms remaining.
        let assigned = [input("web", leaf(0, 300))];
        assert!(p.plan(199, &assigned).is_empty(), "101 ms left: healthy");
        assert_eq!(
            p.plan(200, &assigned),
            BTreeSet::from([key("web")]),
            "exactly 100 ms left: renew"
        );
        assert_eq!(
            p.plan(300, &assigned),
            BTreeSet::from([key("web")]),
            "expired at expires_at"
        );
        assert_eq!(p.plan(10_000, &assigned), BTreeSet::from([key("web")]));
        // A zero-length validity window is never healthy.
        assert_eq!(
            p.plan(0, &[input("zero", leaf(50, 50))]),
            BTreeSet::from([key("zero")])
        );
    }

    #[test]
    fn failures_back_off_exponentially_up_to_the_cap() {
        let mut p = planner();
        let assigned = [input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));

        // base 100, cap 250: delays 100, 200, 250, 250, ...
        let mut at = 0;
        for delay in [100, 200, 250, 250] {
            p.record_failure(&key("web"), at);
            assert_eq!(p.retry_at_ms(&key("web")), Some(at + delay));
            assert!(
                p.plan(at + delay - 1, &assigned).is_empty(),
                "still backing off 1 ms before the deadline"
            );
            assert_eq!(
                p.plan(at + delay, &assigned),
                BTreeSet::from([key("web")]),
                "due exactly at the deadline"
            );
            at += delay;
        }
        assert_eq!(p.failures(&key("web")), 4);
    }

    #[test]
    fn backoff_withholds_renewal_but_not_a_healthy_leaf() {
        let mut p = planner();
        // Renewal due from t=200; a failure at t=200 withholds it to t=300.
        let assigned = [input("web", leaf(0, 300))];
        p.record_failure(&key("web"), 200);
        assert!(p.plan(299, &assigned).is_empty());
        assert_eq!(p.plan(300, &assigned), BTreeSet::from([key("web")]));
        // The same backoff never makes a healthy leaf due early.
        let healthy = [input("web", leaf(200, 500))];
        assert!(p.plan(300, &healthy).is_empty());
    }

    #[test]
    fn departed_pod_state_is_forgotten() {
        let mut p = planner();
        let assigned = [input("web", None)];
        p.record_failure(&key("web"), 0);
        assert!(p.plan(50, &assigned).is_empty(), "in backoff");
        // The Pod leaves the assigned set, then comes back: fresh state,
        // so it is due immediately instead of waiting out the old backoff.
        assert!(p.plan(50, &[]).is_empty());
        assert_eq!(p.failures(&key("web")), 0);
        assert_eq!(p.plan(50, &assigned), BTreeSet::from([key("web")]));
        // A recreated Pod (same name, new uid) is a different key entirely.
        let recreated = PodCertInput {
            key: PodKey {
                pod: "web".into(),
                uid: "uid-new".into(),
            },
            leaf: None,
        };
        p.record_failure(&key("web"), 50);
        let want = BTreeSet::from([recreated.key.clone()]);
        assert_eq!(p.plan(60, std::slice::from_ref(&recreated)), want);
    }

    #[test]
    fn success_resets_backoff() {
        let mut p = planner();
        let assigned = [input("web", None)];
        p.record_failure(&key("web"), 0);
        p.record_failure(&key("web"), 100);
        assert_eq!(p.failures(&key("web")), 2);
        p.record_success(&key("web"));
        assert_eq!(p.failures(&key("web")), 0);
        assert_eq!(p.retry_at_ms(&key("web")), None);
        // The next failure waits the base delay again, not the doubled one.
        p.record_failure(&key("web"), 300);
        assert_eq!(p.retry_at_ms(&key("web")), Some(400));
        assert!(p.plan(399, &assigned).is_empty());
        assert_eq!(p.plan(400, &assigned), BTreeSet::from([key("web")]));
    }

    #[test]
    fn in_flight_pod_is_excluded_until_an_outcome_is_recorded() {
        let mut p = planner();
        let assigned = [input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));
        assert_eq!(p.in_flight_since_ms(&key("web")), Some(0));
        assert!(p.plan(1, &assigned).is_empty(), "already in flight");
        // Success clears the mark: with no leaf fed back yet the Pod is
        // due again immediately rather than withheld.
        p.record_success(&key("web"));
        assert_eq!(p.in_flight_since_ms(&key("web")), None);
        assert_eq!(p.plan(2, &assigned), BTreeSet::from([key("web")]));
        // Failure clears the mark too, but backoff takes over: the Pod
        // reappears only when the backoff deadline is reached, and that
        // re-request is itself in flight afterwards.
        p.record_failure(&key("web"), 2);
        assert_eq!(p.in_flight_since_ms(&key("web")), None);
        assert!(p.plan(101, &assigned).is_empty(), "backing off");
        assert_eq!(p.plan(102, &assigned), BTreeSet::from([key("web")]));
        assert!(p.plan(103, &assigned).is_empty(), "in flight again");
    }

    #[test]
    fn in_flight_timeout_re_requests_and_restarts() {
        let mut p = planner(); // in-flight timeout 100 ms
        let assigned = [input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));
        assert!(p.plan(99, &assigned).is_empty(), "1 ms before expiry");
        assert_eq!(
            p.plan(100, &assigned),
            BTreeSet::from([key("web")]),
            "no outcome within the timeout: request again"
        );
        // The timeout restarts from the re-request, not the original.
        assert_eq!(p.in_flight_since_ms(&key("web")), Some(100));
        assert!(p.plan(199, &assigned).is_empty());
        assert_eq!(p.plan(200, &assigned), BTreeSet::from([key("web")]));
    }

    #[test]
    fn departed_pod_drops_its_in_flight_mark() {
        let mut p = planner();
        let assigned = [input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));
        assert!(p.plan(10, &assigned).is_empty(), "in flight");
        // Leaving and returning starts fresh: due at once, long before
        // the in-flight timeout of the departed incarnation expires.
        assert!(p.plan(10, &[]).is_empty());
        assert_eq!(p.in_flight_since_ms(&key("web")), None);
        assert_eq!(p.plan(10, &assigned), BTreeSet::from([key("web")]));
    }

    #[test]
    fn duplicate_inputs_are_reported_once() {
        let mut p = planner();
        let assigned = [input("web", None), input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));
    }

    #[test]
    fn config_is_clamped() {
        let mut p = PodCertPlanner::new(PodCertConfig {
            renew_remaining_num: 5,
            renew_remaining_den: 0,
            backoff_base_ms: 0,
            backoff_cap_ms: 250,
            in_flight_timeout_ms: 0,
        });
        // Fraction clamped to 1/1: any remaining validity at or below the
        // total renews, so even a fresh leaf is due.
        assert_eq!(
            p.plan(0, &[input("web", leaf(0, 300))]),
            BTreeSet::from([key("web")])
        );
        // Base clamped to 1 ms instead of a zero-delay hot loop.
        p.record_failure(&key("web"), 0);
        assert_eq!(p.retry_at_ms(&key("web")), Some(1));
        // In-flight timeout clamped to 1 ms: the Pod returned at t=0
        // above is still in flight at t=0, and re-requested at t=1.
        let mut p = PodCertPlanner::new(PodCertConfig {
            in_flight_timeout_ms: 0,
            ..PodCertConfig::default()
        });
        let assigned = [input("web", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([key("web")]));
        assert!(p.plan(0, &assigned).is_empty());
        assert_eq!(p.plan(1, &assigned), BTreeSet::from([key("web")]));

        // Cap clamped up to the base: a zero cap must not defeat the
        // base clamp and make the Pod due again immediately.
        let mut p = PodCertPlanner::new(PodCertConfig {
            backoff_base_ms: 100,
            backoff_cap_ms: 0,
            ..PodCertConfig::default()
        });
        p.record_failure(&key("web"), 1_000);
        assert_eq!(p.retry_at_ms(&key("web")), Some(1_100));
        let assigned = [input("web", None)];
        assert!(p.plan(1_000, &assigned).is_empty());
        assert!(p.plan(1_099, &assigned).is_empty());
        assert_eq!(p.plan(1_100, &assigned), BTreeSet::from([key("web")]));
    }

    fn skey(service: &str, pod: &str) -> ServiceKey {
        ServiceKey {
            service: service.into(),
            pod: key(pod),
        }
    }

    fn sinput(service: &str, pod: &str, leaf: Option<LeafValidity>) -> ServiceCertInput {
        ServiceCertInput {
            key: skey(service, pod),
            leaf,
        }
    }

    fn service_planner() -> ServiceCertPlanner {
        ServiceCertPlanner::new(ServiceCertConfig {
            renew_remaining_num: 1,
            renew_remaining_den: 3,
            backoff_base_ms: 100,
            backoff_cap_ms: 250,
            in_flight_timeout_ms: 100,
        })
    }

    #[test]
    fn service_no_leaf_requests_immediately_and_stays_in_flight() {
        let mut p = service_planner();
        let assigned = [
            sinput("web", "web-0", None),
            sinput("api", "api-0", leaf(0, 300)),
        ];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([skey("web", "web-0")]));
        // Not re-planned while in flight, until the timeout expires.
        assert!(p.plan(99, &assigned).is_empty());
        assert_eq!(
            p.plan(100, &assigned),
            BTreeSet::from([skey("web", "web-0")]),
            "no outcome within the in-flight timeout: request again"
        );
        assert_eq!(p.in_flight_since_ms(&skey("web", "web-0")), Some(100));
    }

    #[test]
    fn service_renewal_boundary_is_exact() {
        let mut p = service_planner();
        // One-hour leaf (3_600_000 ms): renewal at one third remaining,
        // i.e. at two thirds of its life, t = 2_400_000.
        let assigned = [sinput("web", "web-0", leaf(0, 3_600_000))];
        assert!(
            p.plan(2_399_999, &assigned).is_empty(),
            "1 ms above the boundary: healthy"
        );
        assert_eq!(
            p.plan(2_400_000, &assigned),
            BTreeSet::from([skey("web", "web-0")]),
            "exactly at the boundary: renew"
        );
    }

    #[test]
    fn service_failures_back_off_double_cap_and_reset_on_success() {
        let mut p = service_planner();
        let assigned = [sinput("web", "web-0", None)];
        assert_eq!(p.plan(0, &assigned), BTreeSet::from([skey("web", "web-0")]));
        // base 100, cap 250: delays 100, 200, 250, 250, ...
        let mut at = 0;
        for delay in [100, 200, 250, 250] {
            p.record_failure(&skey("web", "web-0"), at);
            assert_eq!(p.retry_at_ms(&skey("web", "web-0")), Some(at + delay));
            assert!(p.plan(at + delay - 1, &assigned).is_empty());
            assert_eq!(
                p.plan(at + delay, &assigned),
                BTreeSet::from([skey("web", "web-0")])
            );
            at += delay;
        }
        assert_eq!(p.failures(&skey("web", "web-0")), 4);
        // Success resets the streak: the next failure waits the base
        // delay again, not the capped one.
        p.record_success(&skey("web", "web-0"));
        assert_eq!(p.failures(&skey("web", "web-0")), 0);
        p.record_failure(&skey("web", "web-0"), at);
        assert_eq!(p.retry_at_ms(&skey("web", "web-0")), Some(at + 100));
    }

    #[test]
    fn service_pair_leaving_and_reentering_starts_fresh() {
        let mut p = service_planner();
        let assigned = [sinput("web", "web-0", None)];
        p.record_failure(&skey("web", "web-0"), 0);
        assert!(p.plan(50, &assigned).is_empty(), "in backoff");
        // The pair leaves the endpoint set (Service deleted or Pod no
        // longer an endpoint), then re-enters: fresh state, due at once
        // instead of waiting out the old backoff.
        assert!(p.plan(50, &[]).is_empty());
        assert_eq!(p.failures(&skey("web", "web-0")), 0);
        assert_eq!(
            p.plan(50, &assigned),
            BTreeSet::from([skey("web", "web-0")])
        );
    }

    #[test]
    fn two_services_for_one_incarnation_are_independent() {
        let mut p = service_planner();
        // The same Pod incarnation endpoints both Services.
        let assigned = [
            sinput("web", "shared-0", None),
            sinput("api", "shared-0", None),
        ];
        assert_eq!(
            p.plan(0, &assigned),
            BTreeSet::from([skey("web", "shared-0"), skey("api", "shared-0")])
        );
        // A failure (and its backoff) for one Service neither withholds
        // nor re-plans the other, which is still in flight.
        p.record_failure(&skey("web", "shared-0"), 0);
        assert!(p.plan(50, &assigned).is_empty());
        assert_eq!(p.failures(&skey("web", "shared-0")), 1);
        assert_eq!(p.failures(&skey("api", "shared-0")), 0);
        // At t=100 the web backoff and the api in-flight timeout both
        // expire; each pair is due on its own schedule.
        assert_eq!(
            p.plan(100, &assigned),
            BTreeSet::from([skey("web", "shared-0"), skey("api", "shared-0")])
        );
        // Success for one does not clear the other's in-flight mark.
        p.record_success(&skey("web", "shared-0"));
        assert_eq!(
            p.plan(101, &assigned),
            BTreeSet::from([skey("web", "shared-0")]),
            "web due again (no leaf fed back); api still in flight"
        );
        // The same Service on a different incarnation is independent too:
        // a recreated endpoint Pod does not inherit web's state.
        let recreated = ServiceCertInput {
            key: ServiceKey {
                service: "web".into(),
                pod: PodKey {
                    pod: "shared-0".into(),
                    uid: "uid-new".into(),
                },
            },
            leaf: None,
        };
        let want = BTreeSet::from([recreated.key.clone()]);
        assert_eq!(p.plan(102, std::slice::from_ref(&recreated)), want);
    }

    #[test]
    fn default_planner_rides_out_just_under_one_third_outage() {
        // fleetr-agent#79 / fleetr-sim#20 counterexample, now with the
        // default config: one-hour leaf, outage of 1199 s (just under
        // one third of validity). With the old one-third-remaining
        // default the retry after the outage landed at t=3610 s, 10 s
        // past expiry; this test fails on that default.
        let expiry = 3_600_000u64;
        let outage_len = 1_199_000u64;
        // Sweep outage starts from issuance to the renewal point
        // (t=1_800_000 with the one-half default) in odd steps so the
        // backoff schedule lands at many alignments against outage end.
        for start in (0..=1_800_000u64).step_by(37_001) {
            let outage_end = start + outage_len;
            let mut p = PodCertPlanner::new(PodCertConfig::default());
            let assigned = [input("web", leaf(0, expiry))];
            // First attempt at the renewal point.
            let mut at = 1_800_000u64;
            assert_eq!(
                p.plan(at, &assigned),
                BTreeSet::from([key("web")]),
                "renewal due at half remaining (outage start {start})"
            );
            let success_at = loop {
                if at >= outage_end {
                    break at;
                }
                p.record_failure(&key("web"), at);
                at = p.retry_at_ms(&key("web")).expect("backoff armed");
                assert_eq!(
                    p.plan(at, &assigned),
                    BTreeSet::from([key("web")]),
                    "retry due at its backoff deadline"
                );
            };
            assert!(
                success_at < expiry,
                "outage [{start}, {outage_end}) must not expire the leaf;                  first post-outage attempt at {success_at}, expiry {expiry}"
            );
        }
        // The Service planner shares the config, so it renews at the
        // same halfway point for a one-hour leaf.
        let mut sp = ServiceCertPlanner::new(ServiceCertConfig::default());
        let sassigned = [sinput("web", "web-0", leaf(0, expiry))];
        assert!(sp.plan(1_799_999, &sassigned).is_empty());
        assert_eq!(
            sp.plan(1_800_000, &sassigned),
            BTreeSet::from([skey("web", "web-0")])
        );
    }
}
