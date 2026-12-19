//! Resident `apr serve run` discovery and `/health` + digest verification (`UMD-04`).
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{CliError, Result};

pub const DEFAULT_SOCKET_NAME: &str = "apr-serve.sock";
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidentEndpoint {
    Http(String),
    UnixSocket(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentHealth {
    pub status: String,
    pub model_digest: Option<String>,
    pub model_name: Option<String>,
}

/// Parse an endpoint string into HTTP URL or Unix socket path.
#[must_use]
pub fn parse_endpoint(raw: &str) -> Option<ResidentEndpoint> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        Some(ResidentEndpoint::Http(s.trim_end_matches('/').to_string()))
    } else {
        Some(ResidentEndpoint::UnixSocket(PathBuf::from(s)))
    }
}

/// Discover resident endpoint: `--endpoint` > `APR_ENDPOINT` > `$XDG_RUNTIME_DIR/apr-serve.sock`.
#[must_use]
pub fn discover_resident_endpoint(
    cli_endpoint: Option<&str>,
    env_endpoint: Option<&str>,
    xdg_runtime_dir: Option<&Path>,
) -> Option<ResidentEndpoint> {
    if let Some(ep) = cli_endpoint.and_then(parse_endpoint) {
        return Some(ep);
    }
    if let Some(ep) = env_endpoint.and_then(parse_endpoint) {
        return Some(ep);
    }
    let sock = xdg_runtime_dir?.join(DEFAULT_SOCKET_NAME);
    sock.exists().then_some(ResidentEndpoint::UnixSocket(sock))
}

/// Validate `/health` JSON payload and optional expected model SHA-256 digest.
pub fn verify_health_payload(body: &str, expected_digest: Option<&str>) -> Result<ResidentHealth> {
    let v: serde_json::Value = serde_json::from_str(body)
        .map_err(|e| CliError::InvalidInput(format!("invalid /health JSON: {e}")))?;
    let status = v
        .get("status")
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string();
    if status != "ok" && status != "healthy" {
        return Err(CliError::NetworkError(format!(
            "resident server unhealthy: status='{status}'"
        )));
    }
    let model_digest = v
        .get("model_digest")
        .and_then(|s| s.as_str())
        .map(String::from);
    let model_name = v.get("model").and_then(|s| s.as_str()).map(String::from);
    if let Some(exp) = expected_digest.filter(|d| !d.is_empty()) {
        match model_digest.as_deref() {
            Some(got) if got == exp => {}
            Some(got) => {
                return Err(CliError::ValidationFailed(format!(
                    "resident model digest mismatch: expected {exp}, got {got}"
                )));
            }
            None => {
                return Err(CliError::ValidationFailed(format!(
                    "resident /health missing model_digest (expected {exp})"
                )));
            }
        }
    }
    Ok(ResidentHealth {
        status,
        model_digest,
        model_name,
    })
}

fn read_http_health_body(mut stream: impl Read + Write, host: &str) -> Result<String> {
    let req = format!("GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| CliError::NetworkError(e.to_string()))?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| CliError::NetworkError(e.to_string()))?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| CliError::NetworkError("malformed HTTP response from /health".into()))?;
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") && !status_line.ends_with(" 200") {
        return Err(CliError::NetworkError(format!(
            "resident /health returned: {status_line}"
        )));
    }
    Ok(body.to_string())
}

/// Probe a resident HTTP endpoint (`http://host:port`) via `GET /health`.
pub fn probe_http_health(
    endpoint: &str,
    expected_digest: Option<&str>,
    timeout: Duration,
) -> Result<ResidentHealth> {
    let host_port = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .unwrap_or(endpoint)
        .split('/')
        .next()
        .unwrap_or("");
    let addr = host_port
        .to_socket_addrs()
        .map_err(|e| CliError::NetworkError(format!("cannot resolve {host_port}: {e}")))?
        .next()
        .ok_or_else(|| CliError::NetworkError(format!("no address for {host_port}")))?;
    let stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| CliError::NetworkError(format!("connect {host_port} failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let body = read_http_health_body(stream, host_port)?;
    verify_health_payload(&body, expected_digest)
}

/// Probe a resident Unix domain socket via HTTP/1.1 `GET /health`.
#[cfg(unix)]
pub fn probe_unix_health(
    sock: &Path,
    expected_digest: Option<&str>,
    timeout: Duration,
) -> Result<ResidentHealth> {
    let stream = std::os::unix::net::UnixStream::connect(sock).map_err(|e| {
        CliError::NetworkError(format!("unix connect {} failed: {e}", sock.display()))
    })?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let body = read_http_health_body(stream, "localhost")?;
    verify_health_payload(&body, expected_digest)
}

/// Discover and verify a resident `apr serve run`. Explicit `--endpoint` fails closed on error;
/// auto-discovered endpoints return `Ok(None)` when stale so callers can cold-load cleanly.
pub fn attach_resident(
    cli_endpoint: Option<&str>,
    expected_digest: Option<&str>,
) -> Result<Option<(ResidentEndpoint, ResidentHealth)>> {
    let env_ep = std::env::var("APR_ENDPOINT").ok();
    let xdg = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from);
    let Some(ep) = discover_resident_endpoint(cli_endpoint, env_ep.as_deref(), xdg.as_deref())
    else {
        return Ok(None);
    };
    let explicit = cli_endpoint.and_then(parse_endpoint).is_some();
    let probed = match &ep {
        ResidentEndpoint::Http(url) => probe_http_health(url, expected_digest, PROBE_TIMEOUT),
        #[cfg(unix)]
        ResidentEndpoint::UnixSocket(p) => probe_unix_health(p, expected_digest, PROBE_TIMEOUT),
        #[cfg(not(unix))]
        ResidentEndpoint::UnixSocket(_) => {
            Err(CliError::NetworkError("unix sockets unsupported".into()))
        }
    };
    match probed {
        Ok(h) => Ok(Some((ep, h))),
        Err(e) if explicit => Err(e),
        Err(_) => Ok(None),
    }
}

#[cfg(test)]
#[path = "resident_client_tests.rs"]
mod tests;
