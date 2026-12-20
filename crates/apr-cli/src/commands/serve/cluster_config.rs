//! FUJ-15d (#8079): `--cluster` peer-list parser & fail-closed single-host serve gate.

use crate::error::{CliError, Result};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPeer {
    pub host: String,
    pub port: u16,
}

fn parse_peer(raw: &str) -> Result<ClusterPeer> {
    let t = raw.trim();
    let (h, ps) = t.rsplit_once(':').ok_or_else(|| {
        CliError::InvalidInput(format!("--cluster peer {t:?} must be `host:port`"))
    })?;
    if h.is_empty() || h.contains(':') || h.chars().any(char::is_whitespace) {
        return Err(CliError::InvalidInput(format!(
            "--cluster peer {t:?} has invalid host"
        )));
    }
    let port: u16 = ps
        .parse()
        .map_err(|_| CliError::InvalidInput(format!("--cluster peer {t:?} has invalid port")))?;
    if port == 0 {
        return Err(CliError::InvalidInput(format!(
            "--cluster peer {t:?} port must be > 0"
        )));
    }
    Ok(ClusterPeer {
        host: h.to_string(),
        port,
    })
}

/// Parse a comma-separated list of `>= 2` unique `host:port` peers (case-insensitive host dedup).
pub fn parse_cluster_peers(raw: &str) -> Result<Vec<ClusterPeer>> {
    let (mut peers, mut seen) = (Vec::new(), HashSet::new());
    for entry in raw.split(',') {
        let p = parse_peer(entry)?;
        if !seen.insert(format!("{}:{}", p.host.to_ascii_lowercase(), p.port)) {
            return Err(CliError::InvalidInput(format!(
                "--cluster contains duplicate peer {}:{}",
                p.host, p.port
            )));
        }
        peers.push(p);
    }
    if peers.len() < 2 {
        return Err(CliError::InvalidInput(
            "--cluster requires at least 2 `host:port` peers".into(),
        ));
    }
    Ok(peers)
}

/// Production gate called unconditionally from `serve::run` after `tp_config::enforce_tp_for_serve`.
pub fn enforce_cluster_for_serve(cfg: &super::types::ServerConfig) -> Result<()> {
    let Some(raw) = cfg.cluster.as_deref() else {
        return Ok(());
    };
    if cfg.tensor_parallel.is_some() {
        return Err(CliError::InvalidInput(
            "cannot combine --tp and --cluster in the same serve topology".into(),
        ));
    }
    let peers = parse_cluster_peers(raw)?;
    Err(CliError::BackendUnavailable(format!(
        "--cluster resolved {} peers, but single-host apr serve cannot execute distributed stages",
        peers.len()
    )))
}

#[cfg(test)]
#[path = "cluster_config_tests.rs"]
mod tests;
