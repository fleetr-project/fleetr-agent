//! The per-Node Pod network slice: the CIDR this Node carves Pod IPs from,
//! its gateway (the bridge address) and the MTU Pod interfaces use.

use std::net::Ipv4Addr;

/// One Node's slice of the cluster Pod CIDR. `slice` is the network
/// address (host bits masked off) and `gateway` is `slice + 1`, the
/// bridge the Pods route through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PodNetwork {
    pub slice: Ipv4Addr,
    pub prefix_len: u8,
    pub gateway: Ipv4Addr,
    pub mtu: u32,
}

impl PodNetwork {
    /// Build from any address in the slice (host bits are masked off).
    /// `None` when the slice is too small to hold a gateway plus a Pod
    /// (`prefix_len > 30`) or `mtu` is zero.
    pub fn new(slice: Ipv4Addr, prefix_len: u8, mtu: u32) -> Option<Self> {
        if prefix_len > 30 || mtu == 0 {
            return None;
        }
        let network = u32::from(slice) & mask(prefix_len);
        Some(PodNetwork {
            slice: Ipv4Addr::from(network),
            prefix_len,
            gateway: Ipv4Addr::from(network + 1),
            mtu,
        })
    }

    /// Parse `"10.244.3.0/24"` (host bits in the address are masked off,
    /// as in [`PodNetwork::new`]).
    pub fn parse(cidr: &str, mtu: u32) -> Option<Self> {
        let (addr, prefix) = cidr.split_once('/')?;
        if prefix.contains('/') {
            return None;
        }
        Self::new(addr.parse().ok()?, prefix.parse().ok()?, mtu)
    }

    pub fn contains(&self, ip: Ipv4Addr) -> bool {
        u32::from(ip) & mask(self.prefix_len) == u32::from(self.slice)
    }

    /// Addresses that must never be handed to a Pod: the network address,
    /// the gateway, the broadcast address, and anything outside the slice.
    pub fn is_reserved(&self, ip: Ipv4Addr) -> bool {
        !self.contains(ip) || ip == self.slice || ip == self.gateway || ip == self.broadcast()
    }

    pub(crate) fn broadcast(&self) -> Ipv4Addr {
        Ipv4Addr::from(u32::from(self.slice) | !mask(self.prefix_len))
    }
}

fn mask(prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        u32::MAX << (32 - prefix_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> Ipv4Addr {
        s.parse().unwrap()
    }

    #[test]
    fn new_masks_host_bits_and_derives_the_gateway() {
        let n = PodNetwork::new(ip("10.244.3.77"), 24, 1450).unwrap();
        assert_eq!(n.slice, ip("10.244.3.0"));
        assert_eq!(n.prefix_len, 24);
        assert_eq!(n.gateway, ip("10.244.3.1"));
        assert_eq!(n.mtu, 1450);
        // The smallest usable slice: network, gateway, one Pod, broadcast.
        let n = PodNetwork::new(ip("10.0.0.4"), 30, 1500).unwrap();
        assert_eq!(n.gateway, ip("10.0.0.5"));
        assert_eq!(n.broadcast(), ip("10.0.0.7"));
    }

    #[test]
    fn new_rejects_tiny_slices_and_zero_mtu() {
        assert_eq!(PodNetwork::new(ip("10.0.0.0"), 31, 1500), None);
        assert_eq!(PodNetwork::new(ip("10.0.0.0"), 32, 1500), None);
        assert_eq!(PodNetwork::new(ip("10.0.0.0"), 24, 0), None);
    }

    #[test]
    fn parse_round_trips_and_rejects_garbage() {
        let n = PodNetwork::parse("10.244.3.0/24", 1500).unwrap();
        assert_eq!(n, PodNetwork::new(ip("10.244.3.0"), 24, 1500).unwrap());
        // Host bits in the written address are masked off.
        assert_eq!(
            PodNetwork::parse("10.244.3.9/24", 1500).unwrap().slice,
            ip("10.244.3.0")
        );
        for bad in [
            "",
            "10.244.3.0",
            "10.244.3.0/",
            "/24",
            "10.244.3.0/33",
            "10.244.3.0/31",
            "10.244.3.0/x",
            "999.0.0.0/24",
            "10.244.3.0/24/1",
            "::1/24",
        ] {
            assert_eq!(PodNetwork::parse(bad, 1500), None, "{bad}");
        }
        assert_eq!(PodNetwork::parse("10.244.3.0/24", 0), None);
    }

    #[test]
    fn contains_and_reserved() {
        let n = PodNetwork::parse("10.244.3.0/24", 1500).unwrap();
        assert!(n.contains(ip("10.244.3.0")));
        assert!(n.contains(ip("10.244.3.255")));
        assert!(!n.contains(ip("10.244.4.1")));
        assert!(!n.contains(ip("10.245.3.1")));

        assert!(n.is_reserved(ip("10.244.3.0"))); // network
        assert!(n.is_reserved(ip("10.244.3.1"))); // gateway
        assert!(n.is_reserved(ip("10.244.3.255"))); // broadcast
        assert!(n.is_reserved(ip("10.244.4.2"))); // outside the slice
        assert!(!n.is_reserved(ip("10.244.3.2")));
        assert!(!n.is_reserved(ip("10.244.3.254")));
    }
}
