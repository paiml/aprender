//! FUJ-15 (#8079): Multi-GPU `--tp auto|N` and distributed `--cluster` topology planner
//! for `apr serve` (`ServerConfig`), wired for single-host dual-GPU (`intel` 2x W5700X)
//! and multi-host 10G LAN pipeline parallelism (`lambda-labs` + `gx10`).

use std::collections::HashSet;

use crate::error::{CliError, Result};

/// Parsed `host:port` peer in a distributed `--cluster` specification.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPeer { pub host: String, pub port: u16 }

/// Validated serving topology resolved from `--tp` and `--cluster`.
#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeTopologyPlan {
    SingleDevice,
    LocalTensorParallel { world_size: usize },
    DistributedCluster { peers: Vec<ClusterPeer>, stages: Vec<(usize, usize)> },
}

#[rustfmt::skip]
fn parse_peer(raw: &str) -> Result<ClusterPeer> {
    let trimmed = raw.trim();
    let (host, port_str) = trimmed.rsplit_once(':').ok_or_else(|| {
        CliError::InvalidInput(format!("--cluster peer {trimmed:?} must be `host:port`"))
    })?;
    if host.is_empty() || host.contains(':') || host.chars().any(char::is_whitespace) {
        return Err(CliError::InvalidInput(format!("--cluster peer {trimmed:?} has invalid host")));
    }
    let port: u16 = port_str.parse().map_err(|_| {
        CliError::InvalidInput(format!("--cluster peer {trimmed:?} has invalid port"))
    })?;
    if port == 0 {
        return Err(CliError::InvalidInput(format!("--cluster peer {trimmed:?} port must be > 0")));
    }
    Ok(ClusterPeer { host: host.to_string(), port })
}

#[rustfmt::skip]
fn balanced_stages(num_nodes: usize, total_layers: usize) -> Vec<(usize, usize)> {
    let (base, rem) = (total_layers / num_nodes, total_layers % num_nodes);
    let mut start = 0usize;
    (0..num_nodes).map(|idx| {
        let len = base + usize::from(idx < rem);
        let stage = (start, start + len);
        start += len;
        stage
    }).collect()
}

#[rustfmt::skip]
fn resolve_tp(tp_raw: &str, available_gpus: usize) -> Result<ServeTopologyPlan> {
    let tp = tp_raw.trim();
    if tp.eq_ignore_ascii_case("auto") {
        return Ok(if available_gpus < 2 { ServeTopologyPlan::SingleDevice } else {
            ServeTopologyPlan::LocalTensorParallel { world_size: available_gpus }
        });
    }
    let n: usize = tp.parse().map_err(|_| {
        CliError::InvalidInput(format!("--tp expects `auto` or integer >= 1; got {tp:?}"))
    })?;
    if n == 0 { return Err(CliError::InvalidInput("--tp must be >= 1".into())); }
    if n == 1 { return Ok(ServeTopologyPlan::SingleDevice); }
    if n > available_gpus {
        return Err(CliError::BackendUnavailable(format!("--tp {n} requested but only {available_gpus} GPU(s) available")));
    }
    Ok(ServeTopologyPlan::LocalTensorParallel { world_size: n })
}

#[rustfmt::skip]
fn resolve_cluster(cluster_raw: &str, total_layers: usize) -> Result<ServeTopologyPlan> {
    let (mut peers, mut seen) = (Vec::new(), HashSet::new());
    for part in cluster_raw.split(',') {
        let peer = parse_peer(part)?;
        if !seen.insert(format!("{}:{}", peer.host.to_ascii_lowercase(), peer.port)) {
            return Err(CliError::InvalidInput(format!("--cluster contains duplicate peer {}:{}", peer.host, peer.port)));
        }
        peers.push(peer);
    }
    if peers.len() < 2 { return Err(CliError::InvalidInput("--cluster requires at least 2 `host:port` peers".into())); }
    if peers.len() > total_layers {
        return Err(CliError::BackendUnavailable(format!("--cluster has {} peers for only {total_layers} layers", peers.len())));
    }
    let stages = balanced_stages(peers.len(), total_layers);
    Ok(ServeTopologyPlan::DistributedCluster { peers, stages })
}

/// Resolve `ServerConfig` (`--tp`, `--cluster`) into a validated [`ServeTopologyPlan`].
///
/// # Errors
/// - `InvalidInput` (exit 4) on malformed `--tp`/`--cluster`, combining both flags,
///   duplicate peers, `< 2` cluster peers, or `total_layers == 0`.
/// - `BackendUnavailable` (exit 14) when `--tp N` exceeds `available_gpus` or
///   `cluster peers > total_layers`.
pub fn resolve_serve_topology(
    tensor_parallel: Option<&str>,
    cluster: Option<&str>,
    available_gpus: usize,
    total_layers: usize,
) -> Result<ServeTopologyPlan> {
    if total_layers == 0 {
        return Err(CliError::InvalidInput("model has 0 layers".into()));
    }
    match (tensor_parallel, cluster) {
        (Some(_), Some(_)) => Err(CliError::InvalidInput(
            "cannot combine --tp and --cluster in the same serve topology".into(),
        )),
        (Some(tp), None) => resolve_tp(tp, available_gpus),
        (None, Some(cl)) => resolve_cluster(cl, total_layers),
        (None, None) => Ok(ServeTopologyPlan::SingleDevice),
    }
}

/// Validate and enforce `--tp` / `--cluster` at `serve::run` before format branching.
#[rustfmt::skip]
pub fn enforce_single_host_topology(config: &super::types::ServerConfig, available_gpus: usize, total_layers: usize) -> Result<ServeTopologyPlan> {
    if config.tensor_parallel.is_none() && config.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
    let plan = resolve_serve_topology(config.tensor_parallel.as_deref(), config.cluster.as_deref(), available_gpus, total_layers)?;
    match &plan {
        ServeTopologyPlan::SingleDevice => Ok(plan),
        ServeTopologyPlan::LocalTensorParallel { world_size } => Err(CliError::BackendUnavailable(format!("--tp {world_size} resolved {world_size}-GPU TP, but single-device apr serve cannot execute multi-GPU TP"))),
        ServeTopologyPlan::DistributedCluster { peers, stages } => Err(CliError::BackendUnavailable(format!("--cluster resolved {} peers ({stages:?}), but single-host apr serve cannot execute distributed stages", peers.len()))),
    }
}

/// Entry-point topology gate called by `serve::run` with the live or injected registry result.
#[rustfmt::skip]
pub fn enforce_from_registry_result(config: &super::types::ServerConfig, reg: std::result::Result<&trueno::registry::BackendRegistry, String>) -> Result<ServeTopologyPlan> {
    if config.tensor_parallel.is_none() && config.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
    let gpus = reg.map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?.distinct_devices();
    enforce_single_host_topology(config, gpus, 64)
}

#[cfg(test)]
#[path = "cluster_config_tests.rs"]
mod tests;
