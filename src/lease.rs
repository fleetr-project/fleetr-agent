//! Node lease renewal, driven by the caller's clock.
//!
//! The controller (`fleetr-ctrl`) treats a lease renewed at `t` as fresh while
//! `now < t + ttl`. The renewer asks for a renewal every `ttl / 3`, so two
//! renewals in a row may fail before the lease lapses.

/// Decides when the agent must renew its Node lease. Holds no clock: every
/// call takes `now_ms` from the caller.
#[derive(Debug, Clone)]
pub struct LeaseRenewer {
    interval_ms: u64,
    last_renewed_ms: Option<u64>,
}

impl LeaseRenewer {
    pub fn new(lease_ttl_ms: u64) -> Self {
        Self {
            interval_ms: (lease_ttl_ms / 3).max(1),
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

    /// Record a renewal the API server accepted, stamped `at_ms`.
    pub fn renewed(&mut self, at_ms: u64) {
        self.last_renewed_ms = Some(at_ms);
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
}
