//! FUJ-15c (#8079): `--tp auto|N` single-host tensor-parallelism planner & fail-closed serve gate.

use crate::error::{CliError, Result};
#[cfg(feature = "inference")]
use trueno::registry::{BackendKind, BackendRegistry, Status};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TpPlan {
    SingleDevice,
    LocalTensorParallel { world_size: usize },
}

/// Resolve `--tp auto|N` against the number of available Ready GPU devices.
pub fn resolve_tp(tp_raw: &str, gpus: usize) -> Result<TpPlan> {
    let tp = tp_raw.trim();
    if tp.eq_ignore_ascii_case("auto") {
        return Ok(if gpus < 2 {
            TpPlan::SingleDevice
        } else {
            TpPlan::LocalTensorParallel { world_size: gpus }
        });
    }
    let n: usize = tp.parse().map_err(|_| {
        CliError::InvalidInput(format!("--tp expects `auto` or integer >= 1; got {tp:?}"))
    })?;
    match n {
        0 => Err(CliError::InvalidInput("--tp must be >= 1".into())),
        1 => Ok(TpPlan::SingleDevice),
        _ if n > gpus => Err(CliError::BackendUnavailable(format!(
            "--tp {n} requested but only {gpus} GPU(s) available"
        ))),
        _ => Ok(TpPlan::LocalTensorParallel { world_size: n }),
    }
}

/// Enforce `--tp` against a lazy `BackendRegistry` provider with fail-closed exit-14 semantics.
#[cfg(feature = "inference")]
pub fn enforce_tp_from_registry<'a, F>(tp: Option<&str>, reg: F) -> Result<TpPlan>
where
    F: FnOnce() -> std::result::Result<&'a BackendRegistry, String>,
{
    let Some(tp_raw) = tp else {
        return Ok(TpPlan::SingleDevice);
    };
    let r = reg()
        .map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?;
    if tp_raw.trim().eq_ignore_ascii_case("auto") {
        if let Some(b) = r
            .entries
            .iter()
            .find(|e| e.kind != BackendKind::Cpu && !matches!(e.status, Status::Ready))
        {
            return Err(CliError::BackendUnavailable(format!(
                "--tp auto refused: GPU {:?} ({}) is unavailable ({:?})",
                b.kind, b.device_name, b.status
            )));
        }
    }
    match resolve_tp(tp_raw, r.distinct_devices())? {
        TpPlan::SingleDevice => Ok(TpPlan::SingleDevice),
        TpPlan::LocalTensorParallel { world_size } => Err(CliError::BackendUnavailable(format!(
            "--tp {world_size} resolved {world_size}-GPU TP, but single-device apr serve cannot execute multi-GPU TP"
        ))),
    }
}

/// Production gate called from `serve::run` before format branching.
#[cfg(feature = "inference")]
pub fn enforce_tp_for_serve(cfg: &super::types::ServerConfig) -> Result<TpPlan> {
    enforce_tp_from_registry(cfg.tensor_parallel.as_deref(), || {
        crate::registry::current().map_err(|e| e.to_string())
    })
}

/// Enforce `--tp` when no GPU registry is compiled in (0 GPUs available).
pub fn enforce_tp_zero_gpu(tp: Option<&str>) -> Result<TpPlan> {
    let Some(tp_raw) = tp else {
        return Ok(TpPlan::SingleDevice);
    };
    resolve_tp(tp_raw, 0)
}

/// Production gate called from `serve::run` on non-inference builds (0 GPUs available).
#[cfg(not(feature = "inference"))]
pub fn enforce_tp_for_serve(cfg: &super::types::ServerConfig) -> Result<TpPlan> {
    enforce_tp_zero_gpu(cfg.tensor_parallel.as_deref())
}

#[cfg(test)]
#[path = "tp_config_tests.rs"]
mod tests;
