//! Node lease renewal and self-fencing, driven by the caller's clock.
//!
//! The controller (`fleetr-ctrl`) treats a lease renewed at `t` as fresh while
//! `now < t + ttl`; at `now >= t + ttl` it marks the Node NotReady and
//! reschedules its Pods. The renewer asks for a renewal every `ttl / 3`.
//!
//! # Fencing
//!
//! A partitioned agent cannot renew, yet its containers keep running while the
//! controller starts replacements elsewhere (double execution). So the agent
//! fences itself: [`LeaseRenewer::fenced`] turns true *before* the
//! controller's expiry boundary, by a safety margin that covers the time it
//! takes to stop containers (and a little clock skew). While fenced the caller
//! applies [`crate::sync::plan_fenced`] (stop everything, start nothing).
//!
//! - Before the first successful renewal the agent is fenced: it has never
//!   proven liveness, so it starts nothing on boot until a lease is held.
//! - After a renewal stamped `t` the agent is fenced from
//!   `t + ttl - margin` on (inclusive). The default margin is `ttl / 3`, one
//!   renewal interval, so one failed renewal can be retried before fencing.
//! - A later successful renewal unfences it; wanted containers are then
//!   started from scratch by the normal [`crate::sync::plan`].
//!
//! # Timestamp semantics
//!
//! Stamp [`LeaseRenewer::renewed`] with the time the renewal *attempt began*
//! (read the clock before sending), not when the response arrived. The
//! controller stamps its own receipt time, which lies between those two
//! instants, so the attempt start is never later than the controller's stamp
//! and the agent fences no later than the controller expires. Stamping at
//! response receipt could run the agent's deadline past the controller's.
//! Clock skew between the two machines beyond the margin is not corrected.

/// Decides when the agent must renew its Node lease and when it must fence
/// itself. Holds no clock: every call takes `now_ms` from the caller.
#[derive(Debug, Clone)]
pub struct LeaseRenewer {
    ttl_ms: u64,
    interval_ms: u64,
    margin_ms: u64,
    last_renewed_ms: Option<u64>,
}

impl LeaseRenewer {
    /// A renewer with the default fencing margin of `ttl / 3`.
    pub fn new(lease_ttl_ms: u64) -> Self {
        Self::with_margin(lease_ttl_ms, lease_ttl_ms / 3)
    }

    /// A renewer that fences `margin_ms` before the controller's expiry. The
    /// margin is clamped to `ttl - 1` so a fresh renewal is never already
    /// fenced at its own timestamp.
    pub fn with_margin(lease_ttl_ms: u64, margin_ms: u64) -> Self {
        Self {
            ttl_ms: lease_ttl_ms,
            interval_ms: (lease_ttl_ms / 3).max(1),
            margin_ms: margin_ms.min(lease_ttl_ms.saturating_sub(1)),
            last_renewed_ms: None,
        }
    }

    /// True when a renewal should be sent now. Stays true until
    /// [`renewed`](Self::renewed) is called, so a failed write is retried on
    /// the next tick.
    pub fn due(&self, now_ms: u64) -> bool {
        self.last_renewed_ms
            .is_none_or(|t| now_ms >= t.saturating_add(self.interval_ms))
    }

    /// Record a renewal the API server accepted, stamped `at_ms` (see the
    /// module docs: the time the attempt began).
    pub fn renewed(&mut self, at_ms: u64) {
        self.last_renewed_ms = Some(at_ms);
    }

    /// True when the agent must not run containers: no lease was ever held, or
    /// `now_ms >= last renewal + ttl - margin`.
    pub fn fenced(&self, now_ms: u64) -> bool {
        match self.last_renewed_ms {
            None => true,
            Some(t) => now_ms >= t.saturating_add(self.ttl_ms - self.margin_ms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TTL: u64 = 3000;

    #[test]
    fn first_tick_is_due_then_waits_one_interval() {
        let mut r = LeaseRenewer::new(TTL);
        assert!(r.due(0));
        r.renewed(0);
        assert!(!r.due(999));
        assert!(r.due(1000));
    }

    #[test]
    fn failed_renewal_is_retried_on_next_tick() {
        let mut r = LeaseRenewer::new(TTL);
        r.renewed(0);
        assert!(r.due(1000));
        // The write failed: renewed() is not called, so the next tick retries.
        assert!(r.due(1001));
        r.renewed(1001);
        assert!(!r.due(1500));
    }

    #[test]
    fn renewing_on_every_due_tick_keeps_the_lease_fresh() {
        // Tick every 7 ms; under fleetr-ctrl's rule the lease must never lapse.
        let mut r = LeaseRenewer::new(TTL);
        let mut last = None;
        for now in (0..100_000).step_by(7) {
            if r.due(now) {
                r.renewed(now);
                last = Some(now);
            }
            let t: u64 = last.unwrap();
            assert!(now < t + TTL, "lease lapsed at {now}, last renewal {t}");
        }
    }

    #[test]
    fn tiny_ttl_still_has_a_positive_interval() {
        let mut r = LeaseRenewer::new(1);
        r.renewed(5);
        assert!(!r.due(5));
        assert!(r.due(6));
    }

    #[test]
    fn fenced_before_first_renewal() {
        let r = LeaseRenewer::new(TTL);
        assert!(r.fenced(0));
        assert!(r.fenced(u64::MAX));
    }

    #[test]
    fn fence_boundary_is_exactly_ttl_minus_margin() {
        let mut r = LeaseRenewer::with_margin(TTL, 500);
        r.renewed(10_000);
        assert!(!r.fenced(10_000));
        assert!(!r.fenced(12_499));
        assert!(r.fenced(12_500));
        assert!(r.fenced(13_000));
    }

    #[test]
    fn default_margin_fences_before_controller_expiry() {
        let mut r = LeaseRenewer::new(TTL);
        r.renewed(0);
        assert!(!r.fenced(1999));
        assert!(r.fenced(2000));
        assert!(
            r.fenced(TTL - 1),
            "must be fenced before the controller's t + ttl"
        );
    }

    #[test]
    fn never_fenced_while_renewing_every_due_tick() {
        let mut r = LeaseRenewer::new(TTL);
        for now in (0..100_000).step_by(7) {
            if r.due(now) {
                r.renewed(now);
            }
            assert!(!r.fenced(now), "fenced at {now} despite steady renewals");
        }
    }

    #[test]
    fn failure_streak_crosses_the_deadline_then_recovers() {
        let mut r = LeaseRenewer::new(TTL);
        r.renewed(0);
        // Renewals due at 1000, 1500 fail; the retry loop keeps asking.
        assert!(r.due(1000) && !r.fenced(1000));
        assert!(r.due(1500) && !r.fenced(1500));
        assert!(r.due(2000) && r.fenced(2000));
        assert!(r.fenced(2500));
        // The partition heals and a renewal succeeds: unfenced again.
        r.renewed(2600);
        assert!(!r.fenced(2600));
        assert!(!r.fenced(4599));
        assert!(r.fenced(4600));
    }

    #[test]
    fn oversized_margin_is_clamped() {
        let mut r = LeaseRenewer::with_margin(TTL, 10 * TTL);
        r.renewed(100);
        assert!(!r.fenced(100));
        assert!(r.fenced(101));
    }
}
