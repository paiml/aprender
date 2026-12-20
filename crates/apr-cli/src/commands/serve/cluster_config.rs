//! FUJ-15 (#8079): `--tp auto|N` and `--cluster` topology planner & fail-closed serve gate.
#[rustfmt::skip]
mod inner {
    use std::collections::HashSet;
    use crate::error::{CliError, Result};
    #[derive(Debug, Clone, PartialEq, Eq)] pub struct ClusterPeer { pub host: String, pub port: u16 }
    #[derive(Debug, Clone, PartialEq, Eq)] pub enum ServeTopologyPlan { SingleDevice, LocalTensorParallel { world_size: usize }, DistributedCluster { peers: Vec<ClusterPeer>, stages: Vec<(usize, usize)> } }
    fn parse_peer(raw: &str) -> Result<ClusterPeer> {
        let t = raw.trim();
        let (h, ps) = t.rsplit_once(':').ok_or_else(|| CliError::InvalidInput(format!("--cluster peer {t:?} must be `host:port`")))?;
        if h.is_empty() || h.contains(':') || h.chars().any(char::is_whitespace) { return Err(CliError::InvalidInput(format!("--cluster peer {t:?} has invalid host"))); }
        let port: u16 = ps.parse().map_err(|_| CliError::InvalidInput(format!("--cluster peer {t:?} has invalid port")))?;
        if port == 0 { return Err(CliError::InvalidInput(format!("--cluster peer {t:?} port must be > 0"))); }
        Ok(ClusterPeer { host: h.to_string(), port })
    }
    fn parse_cluster_peers(raw: &str) -> Result<Vec<ClusterPeer>> {
        let (mut peers, mut seen) = (Vec::new(), HashSet::new());
        for p in raw.split(',').map(parse_peer) { let p = p?; if !seen.insert(format!("{}:{}", p.host.to_ascii_lowercase(), p.port)) { return Err(CliError::InvalidInput(format!("--cluster contains duplicate peer {}:{}", p.host, p.port))); } peers.push(p); }
        if peers.len() < 2 { return Err(CliError::InvalidInput("--cluster requires at least 2 `host:port` peers".into())); }
        Ok(peers)
    }
    fn resolve_tp(tp_raw: &str, gpus: usize) -> Result<ServeTopologyPlan> {
        let tp = tp_raw.trim();
        if tp.eq_ignore_ascii_case("auto") { return Ok(if gpus < 2 { ServeTopologyPlan::SingleDevice } else { ServeTopologyPlan::LocalTensorParallel { world_size: gpus } }); }
        let n: usize = tp.parse().map_err(|_| CliError::InvalidInput(format!("--tp expects `auto` or integer >= 1; got {tp:?}")))?;
        match n {
            0 => Err(CliError::InvalidInput("--tp must be >= 1".into())),
            1 => Ok(ServeTopologyPlan::SingleDevice),
            _ if n > gpus => Err(CliError::BackendUnavailable(format!("--tp {n} requested but only {gpus} GPU(s) available"))),
            _ => Ok(ServeTopologyPlan::LocalTensorParallel { world_size: n }),
        }
    }
    pub fn resolve_serve_topology(tp: Option<&str>, cl: Option<&str>, gpus: usize, layers: usize) -> Result<ServeTopologyPlan> {
        if layers == 0 { return Err(CliError::InvalidInput("model has 0 layers".into())); }
        match (tp, cl) {
            (Some(_), Some(_)) => Err(CliError::InvalidInput("cannot combine --tp and --cluster in the same serve topology".into())),
            (Some(t), None) => resolve_tp(t, gpus),
            (None, Some(c)) => {
                let peers = parse_cluster_peers(c)?;
                if peers.len() > layers { return Err(CliError::BackendUnavailable(format!("--cluster has {} peers for only {layers} layers", peers.len()))); }
                let (base, rem, mut s) = (layers / peers.len(), layers % peers.len(), 0usize);
                Ok(ServeTopologyPlan::DistributedCluster { stages: (0..peers.len()).map(|i| { let len = base + usize::from(i < rem); let st = (s, s + len); s += len; st }).collect(), peers })
            }
            (None, None) => Ok(ServeTopologyPlan::SingleDevice),
        }
    }
    pub fn enforce_single_host_topology(cfg: &super::super::types::ServerConfig, gpus: usize, layers: Option<usize>) -> Result<ServeTopologyPlan> {
        if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
        let plan = match (layers, cfg.tensor_parallel.as_deref(), cfg.cluster.as_deref()) {
            (Some(l), tp, cl) => resolve_serve_topology(tp, cl, gpus, l)?,
            (None, Some(_), Some(_)) => return Err(CliError::InvalidInput("cannot combine --tp and --cluster in the same serve topology".into())),
            (None, Some(t), None) => resolve_tp(t, gpus)?,
            (None, None, Some(c)) => { let p = parse_cluster_peers(c)?; return Err(CliError::BackendUnavailable(format!("--cluster resolved {} peers, but single-host apr serve cannot execute distributed stages", p.len()))); }
            (None, None, None) => ServeTopologyPlan::SingleDevice,
        };
        match &plan {
            ServeTopologyPlan::SingleDevice => Ok(plan),
            ServeTopologyPlan::LocalTensorParallel { world_size } => Err(CliError::BackendUnavailable(format!("--tp {world_size} resolved {world_size}-GPU TP, but single-device apr serve cannot execute multi-GPU TP"))),
            ServeTopologyPlan::DistributedCluster { peers, stages } => Err(CliError::BackendUnavailable(format!("--cluster resolved {} peers ({stages:?}), but single-host apr serve cannot execute distributed stages", peers.len()))),
        }
    }
    pub fn enforce_from_registry_result(cfg: &super::super::types::ServerConfig, reg: std::result::Result<&trueno::registry::BackendRegistry, String>, layers: Option<usize>) -> Result<ServeTopologyPlan> {
        if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
        let is_auto = cfg.tensor_parallel.as_deref().is_some_and(|s| s.trim().eq_ignore_ascii_case("auto"));
        if cfg.cluster.is_some() || (!is_auto && cfg.tensor_parallel.as_deref().is_some_and(|s| matches!(resolve_tp(s, 0), Ok(ServeTopologyPlan::SingleDevice) | Err(CliError::InvalidInput(_))))) { return enforce_single_host_topology(cfg, 0, layers); }
        let r = reg.map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?;
        if is_auto { if let Some(b) = r.entries.iter().find(|e| e.kind != trueno::registry::BackendKind::Cpu && !matches!(e.status, trueno::registry::Status::Ready)) { return Err(CliError::BackendUnavailable(format!("--tp auto refused: GPU {:?} ({}) is unavailable ({:?})", b.kind, b.device_name, b.status))); } }
        enforce_single_host_topology(cfg, r.distinct_devices(), layers)
    }
    pub fn enforce_for_serve(cfg: &super::super::types::ServerConfig) -> Result<ServeTopologyPlan> {
        if cfg.tensor_parallel.is_none() && cfg.cluster.is_none() { return Ok(ServeTopologyPlan::SingleDevice); }
        #[cfg(feature = "inference")] let layers = cfg.model_path.as_deref().and_then(|p| realizar::gguf::MappedGGUFModel::from_path(p).ok()?.model.num_layers());
        #[cfg(not(feature = "inference"))] let layers: Option<usize> = None;
        enforce_from_registry_result(cfg, crate::registry::current().map_err(|e| e.to_string()), layers)
    }
}
pub use inner::*;
#[cfg(test)]
#[path = "cluster_config_tests.rs"]
mod tests;
