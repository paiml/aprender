//! Zero-telemetry air-gap egress policy and namespace isolation probe (`PV-CODE-001`).

use super::EnvelopeError;
use serde::{Deserialize, Serialize};
use std::io::ErrorKind::{HostUnreachable, NetworkUnreachable, PermissionDenied};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    LocalAirGap,
    ExplicitRemote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointKind {
    LoopbackOnly,
    UnixSocket,
    ExternalNetwork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgressAttempt {
    pub mode: NetworkPolicy,
    pub endpoint: EndpointKind,
    pub telemetry_enabled: bool,
}

/// Evaluate `PV-CODE-001`: telemetry is always blocked, and `LocalAirGap` blocks external egress.
#[must_use]
pub fn allow_egress(a: &EgressAttempt) -> bool {
    !a.telemetry_enabled
        && (a.mode == NetworkPolicy::ExplicitRemote || a.endpoint != EndpointKind::ExternalNetwork)
}

fn is_loopback_authority(a: &str) -> bool {
    let port_ok = |p: &str| {
        !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok()
    };
    if a.is_empty() || a.contains('@') {
        return false;
    }
    if let Some(after_open) = a.strip_prefix('[') {
        let Some((host, sfx)) = after_open.split_once(']') else { return false };
        let ok = sfx.is_empty() || sfx.strip_prefix(':').is_some_and(port_ok);
        return ok && host.parse::<Ipv6Addr>().is_ok_and(|ip| ip.is_loopback());
    }
    if a.contains(['[', ']']) {
        return false;
    }
    let host = match a.split_once(':') {
        Some((h, port)) if port_ok(port) => h,
        Some(_) => return false,
        None => a,
    };
    host == "localhost" || host.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
}

/// Classify an endpoint URL or socket path conservatively (fail-closed to `ExternalNetwork`).
#[must_use]
pub fn classify_endpoint_url(url: &str) -> EndpointKind {
    let t = url.trim();
    if t.is_empty()
        || url.bytes().any(|b| b.is_ascii_control() || b == b'\\')
        || t.contains(char::is_whitespace)
    {
        return EndpointKind::ExternalNetwork;
    }
    let lower = t.to_ascii_lowercase();
    if let Some(p) = lower.strip_prefix("unix://").or_else(|| t.starts_with('/').then_some(t)) {
        let ok = p.starts_with('/') && !p.starts_with("//") && p.len() > 1;
        return if ok { EndpointKind::UnixSocket } else { EndpointKind::ExternalNetwork };
    }
    let Some((scheme, rest)) = lower.split_once("://") else {
        return EndpointKind::ExternalNetwork;
    };
    let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
    let ok = matches!(scheme, "http" | "https" | "ws" | "wss") && is_loopback_authority(auth);
    if ok {
        EndpointKind::LoopbackOnly
    } else {
        EndpointKind::ExternalNetwork
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirGapProbeOutcome {
    VerifiedIsolated,
    UnshareUnavailable(String),
}

pub(crate) fn parse_proc_net_dev_is_lo_only(content: &str) -> bool {
    let mut it = content.lines().skip(2).map(str::trim).filter(|l| !l.is_empty());
    let ok = |l: &str| l.split_once(':').is_some_and(|(i, _)| i.trim() == "lo");
    it.next().is_some_and(ok) && it.all(ok)
}

pub(crate) fn parse_proc_net_route_is_empty(content: &str) -> bool {
    let mut it = content.lines().map(str::trim).filter(|l| !l.is_empty());
    it.next().is_none_or(|h| {
        (h.starts_with("Iface\t") || h.starts_with("Iface ")) && it.next().is_none()
    })
}

pub(crate) fn probe_tcp_addr_blocked(addr: SocketAddr, t: Duration) -> Result<(), EnvelopeError> {
    match TcpStream::connect_timeout(&addr, t) {
        Ok(_) => Err(EnvelopeError::airgap_blocked("external TCP connect unexpectedly succeeded")),
        Err(e) if matches!(e.kind(), NetworkUnreachable | HostUnreachable | PermissionDenied) => {
            Ok(())
        }
        Err(e) => Err(EnvelopeError::airgap_blocked(format!("TCP probe failed closed: {e}"))),
    }
}

/// Bounded pure-Rust TCP connect probe against RFC 5737 TEST-NET-1 (`192.0.2.1:80`).
pub fn probe_tcp_egress_blocked(timeout: Duration) -> Result<(), EnvelopeError> {
    probe_tcp_addr_blocked(SocketAddr::from(([192, 0, 2, 1], 80)), timeout)
}

fn unshare_cat(path: &str) -> Result<String, EnvelopeError> {
    match Command::new("unshare").args(["-r", "-n", "cat", path]).output() {
        Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).into_owned()),
        Ok(_) => Err(EnvelopeError::airgap_blocked(format!("unshare cat {path} failed"))),
        Err(e) => Err(EnvelopeError::airgap_blocked(format!("failed to read {path}: {e}"))),
    }
}

/// Probe whether `unshare -r -n` is available and enforces loopback-only, route-free isolation.
pub fn unshare_net_airgap_probe() -> Result<AirGapProbeOutcome, EnvelopeError> {
    match Command::new("unshare").args(["-r", "-n", "true"]).output() {
        Err(e) => return Ok(AirGapProbeOutcome::UnshareUnavailable(format!("unavailable: {e}"))),
        Ok(o) if !o.status.success() => {
            let msg = String::from_utf8_lossy(&o.stderr);
            return Ok(AirGapProbeOutcome::UnshareUnavailable(format!("denied: {}", msg.trim())));
        }
        Ok(_) => {}
    }
    let ok = parse_proc_net_dev_is_lo_only(&unshare_cat("/proc/net/dev")?)
        && parse_proc_net_route_is_empty(&unshare_cat("/proc/net/route")?);
    ok.then_some(AirGapProbeOutcome::VerifiedIsolated)
        .ok_or_else(|| EnvelopeError::airgap_blocked("unshare namespace failed isolation check"))
}
