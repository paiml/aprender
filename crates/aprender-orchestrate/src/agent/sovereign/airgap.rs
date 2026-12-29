//! Zero-telemetry air-gap egress policy and namespace isolation probe (`PV-CODE-001`).
//!
//! Mirrors `AprenderLean.Core.AprCode.PV001` (`airgap_blocks_external`,
//! `telemetry_always_blocked`).

use super::EnvelopeError;
use serde::{Deserialize, Serialize};
use std::net::Ipv4Addr;
use std::process::Command;

/// Network isolation mode for a sovereign `apr code` session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    /// Loopback and Unix domain sockets only; external network egress is forbidden.
    LocalAirGap,
    /// User-configured remote endpoint; telemetry remains unconditionally forbidden.
    ExplicitRemote,
}

/// Classification of a target endpoint URL or socket path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointKind {
    /// Local loopback interface (`localhost`, `127.0.0.0/8`, `[::1]`).
    LoopbackOnly,
    /// Local Unix domain socket (`unix://...` or absolute filesystem socket path).
    UnixSocket,
    /// Any non-loopback network host or unrecognized/malformed URL (fail-closed).
    ExternalNetwork,
}

/// Input tuple for the `PV-CODE-001` egress decision predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgressAttempt {
    /// Active session network policy.
    pub mode: NetworkPolicy,
    /// Classified destination endpoint kind.
    pub endpoint: EndpointKind,
    /// Whether telemetry collection is requested (always rejected when `true`).
    pub telemetry_enabled: bool,
}

/// Evaluate `PV-CODE-001`: telemetry is always blocked, and `LocalAirGap` blocks external network egress.
#[must_use]
pub fn allow_egress(attempt: &EgressAttempt) -> bool {
    if attempt.telemetry_enabled {
        return false;
    }
    match (attempt.mode, attempt.endpoint) {
        (NetworkPolicy::LocalAirGap, EndpointKind::LoopbackOnly | EndpointKind::UnixSocket)
        | (NetworkPolicy::ExplicitRemote, _) => true,
        (NetworkPolicy::LocalAirGap, EndpointKind::ExternalNetwork) => false,
    }
}

/// Classify an endpoint URL or socket path conservatively (fail-closed to [`EndpointKind::ExternalNetwork`]).
#[must_use]
pub fn classify_endpoint_url(url: &str) -> EndpointKind {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return EndpointKind::ExternalNetwork;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("unix://") || trimmed.starts_with('/') {
        return EndpointKind::UnixSocket;
    }

    let Some((_, rest)) = lower.split_once("://") else {
        return EndpointKind::ExternalNetwork;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return EndpointKind::ExternalNetwork;
    }
    // Strip optional userinfo (`user:pass@host`) if present.
    let host_port = authority.rsplit('@').next().unwrap_or("");

    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };

    if is_loopback_host(host) {
        EndpointKind::LoopbackOnly
    } else {
        EndpointKind::ExternalNetwork
    }
}

fn is_loopback_host(host: &str) -> bool {
    if host == "localhost" || host == "::1" {
        return true;
    }
    host.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
}

/// Outcome of probing `unshare -r -n` network namespace isolation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirGapProbeOutcome {
    /// `unshare -r -n` is available and an attempted external socket failed as required.
    VerifiedIsolated,
    /// `unshare -r -n` is unavailable on this host/kernel (e.g. non-Linux or userns disabled).
    UnshareUnavailable(String),
}

/// Probe whether `unshare -r -n` is available and enforces loopback-only network isolation.
///
/// If `unshare -r -n` is available, attempts an external TCP socket connection (`192.0.2.1:80`,
/// RFC 5737 TEST-NET-1) inside the isolated namespace. Fails closed with
/// [`EnvelopeError::airgap_blocked`] (`exit_code = 24`) if an external socket unexpectedly succeeds
/// or the isolation check cannot complete cleanly.
pub fn unshare_net_airgap_probe() -> Result<AirGapProbeOutcome, EnvelopeError> {
    let probe_available = Command::new("unshare").args(["-r", "-n", "true"]).output();
    match probe_available {
        Err(err) => {
            return Ok(AirGapProbeOutcome::UnshareUnavailable(format!(
                "unshare binary unavailable: {err}"
            )));
        }
        Ok(out) if !out.status.success() => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Ok(AirGapProbeOutcome::UnshareUnavailable(format!(
                "unshare -r -n denied by host/kernel: {stderr}"
            )));
        }
        Ok(_) => {}
    }

    let script = "echo PROBE_START; \
                  if (exec 3<>/dev/tcp/192.0.2.1/80) 2>/dev/null; then \
                    echo SOCKET_OPENED; exit 42; \
                  else \
                    echo SOCKET_BLOCKED; exit 0; \
                  fi";
    let output =
        Command::new("unshare").args(["-r", "-n", "bash", "-c", script]).output().map_err(
            |err| EnvelopeError::airgap_blocked(format!("failed to execute airgap probe: {err}")),
        )?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    if stdout.contains("SOCKET_OPENED") || output.status.code() == Some(42) {
        return Err(EnvelopeError::airgap_blocked(
            "external socket unexpectedly succeeded inside unshare -r -n namespace",
        ));
    }
    if output.status.success()
        && stdout.contains("PROBE_START")
        && stdout.contains("SOCKET_BLOCKED")
    {
        return Ok(AirGapProbeOutcome::VerifiedIsolated);
    }

    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    Err(EnvelopeError::airgap_blocked(format!(
        "airgap probe failed closed (status {:?}): {stderr}",
        output.status.code()
    )))
}
