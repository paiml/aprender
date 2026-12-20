//! FUJ-15 (#8079): `--tp auto|N` and `--cluster` topology planner & fail-closed serve gate.
use crate::error::{CliError, Result};
use std::collections::HashSet;

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPeer { pub host: String, pub port: u16 }

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeTopologyPlan {
    SingleDevice,
    LocalTensorParallel { world_size: usize },
    DistributedCluster { peers: Vec<ClusterPeer>, stages: Vec<(usize, usize)> },
}

#[rustfmt::skip]
fn parse_peer(raw: &str) -> Result<ClusterPeer> {
    let t = raw.trim();
    let (h, ps) = t.rsplit_once(':').ok_or_else(|| CliError::InvalidInput(format!("--cluster peer {t:?} must be `host:port`")))?;
    if h.is_empty() || h.contains(':') || h.chars().any(char::is_whitespace) { return Err(CliError::InvalidInput(format!("--cluster peer {t:?} has invalid host"))); }
    let port: u16 = ps.parse().map_err(|_| CliError::InvalidInput(format!("--cluster peer {t:?} has invalid port")))?;
    if port == 0 { return Err(CliError::InvalidInput(format!("--cluster peer {t:?} port must be > 0"))); }
    Ok(ClusterPeer { host: h.to_string(), port })
}

#[rustfmt::skip]
fn balanced_stages(n: usize, layers: usize) -> Vec<(usize, usize)> {
    let (base, rem, mut s) = (layers / n, layers % n, 0usize);
    (0..n).map(|i| { let len = base + usize::from(i < rem); let st = (s, s + len); s += len; st }).collect()
}

#[rustfmt::skip]
fn resolve_tp(tp_raw: &str, gpus: usize) -> Result<ServeTopologyPlan> {
    let tp = tp_raw.trim();
    if tp.eq_ignore_ascii_case("auto") {
        return Ok(if gpus < 2 { ServeTopologyPlan::SingleDevice } else { ServeTopologyPlan::LocalTensorParallel { world_size: gpus } });
    }
    let n: usize = tp.parse().map_err(|_| CliError::InvalidInput(format!("--tp expects `auto` or integer >= 1; got {tp:?}")))?;
    if n == 0 { return Err(CliError::InvalidInput("--tp must be >= 1".into())); }
    if n == 1 { return Ok(ServeTopologyPlan::SingleDevice); }
    if n > gpus { return Err(CliError::BackendUnavailable(format!("--tp {n} requested but only {gpus} GPU(s) available"))); }
    Ok(ServeTopologyPlan::LocalTensorParallel { world_size: n })
}

#[rustfmt::skip]
fn resolve_cluster(raw: &str, layers: usize) -> Result<ServeTopologyPlan> {
    let (mut peers, mut seen) = (Vec::new(), HashSet::new());
    for part in raw.split(',') {
        let p = parse_peer(part)?;
        if !seen.insert(format!("{}:{}", p.host.to_ascii_lowercase(), p.port)) { return Err(CliError::InvalidInput(format!("--cluster contains duplicate peer {}:{}", p.host, p.port))); }
        peers.push(p);
    }
    if peers.len() < 2 { return Err(CliError::InvalidInput("--cluster requires at least 2 `host:port` peers".into())); }
    if peers.len() > layers { return Err(CliError::BackendUnavailable(format!("--cluster has {} peers for only {layers} layers", peers.len()))); }
    let stages = balanced_stages(peers.len(), layers);
    Ok(ServeTopologyPlan::DistributedCluster { peers, stages })
}

#[rustfmt::skip]
pub fn resolve_serve_topology(tp: Option<&str>, cl: Option<&str>, gpus: usize, layers: usize) -> Result<ServeTopologyPlan> {
    if layers == 0 { return Err(CliError::InvalidInput("model has 0 layers".into())); }
    match (tp, cl) {
        (Some(_), Some(_)) => Err(CliError::InvalidInput("cannot combine --tp and --cluster in the same serve topology".into())),
        (Some(t), None) => resolve_tp(t, gpus),
        (None, Some(c)) => resolve_cluster(c, layers),
        (None, None) => Ok(ServeTopologyPlan::SingleDevice),
    }
}

#[rustfmt::skip]
pub fn enforce_single_host_topology(cfg: &super::types::ServerConfig, gpus: usize, layers: usize) -> Result<ServeTopologyPlan> {
    if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
    let plan = resolve_serve_topology(cfg.tensor_parallel.as_deref(), cfg.cluster.as_deref(), gpus, layers)?;
    match &plan {
        ServeTopologyPlan::SingleDevice => Ok(plan),
        ServeTopologyPlan::LocalTensorParallel { world_size } => Err(CliError::BackendUnavailable(format!("--tp {world_size} resolved {world_size}-GPU TP, but single-device apr serve cannot execute multi-GPU TP"))),
        ServeTopologyPlan::DistributedCluster { peers, stages } => Err(CliError::BackendUnavailable(format!("--cluster resolved {} peers ({stages:?}), but single-host apr serve cannot execute distributed stages", peers.len()))),
    }
}

#[rustfmt::skip]
pub fn enforce_from_registry_result(cfg: &super::types::ServerConfig, reg: std::result::Result<&trueno::registry::BackendRegistry, String>) -> Result<ServeTopologyPlan> {
    if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
    let r = reg.map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?;
    if cfg.tensor_parallel.as_deref().is_some_and(|s| s.trim().eq_ignore_ascii_case("auto")) {
        if let Some(b) = r.entries.iter().find(|e| e.kind != trueno::registry::BackendKind::Cpu && !matches!(e.status, trueno::registry::Status::Ready)) {
            return Err(CliError::BackendUnavailable(format!("--tp auto refused: GPU {:?} ({}) is unavailable ({:?})", b.kind, b.device_name, b.status)));
        }
    }
    enforce_single_host_topology(cfg, r.distinct_devices(), 64)
}

#[rustfmt::skip]
pub fn enforce_for_serve(cfg: &super::types::ServerConfig) -> Result<ServeTopologyPlan> {
    if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
    let plan = if let Ok(p) = std::env::var("APR_REGISTRY_FIXTURE") {
        let parsed = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}")).and_then(|s| trueno::registry::BackendRegistry::from_fixture_json(&s, &p));
        enforce_from_registry_result(cfg, parsed.as_ref().map_err(Clone::clone))?
    } else {
        enforce_from_registry_result(cfg, crate::registry::current().map_err(|e| e.to_string()))?
    };
    eprintln!("[apr] serve topology: {plan:?}");
    Ok(plan)
}

#[cfg(test)]
#[path = "cluster_config_tests.rs"]
mod tests;
