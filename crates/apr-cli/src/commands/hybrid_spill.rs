//! FUJ-03 (#9221, #9099): CUDA+CPU Hybrid MoE spill session for `apr run` / `apr bench`.
//!
//! Connects `MHW-HYBRID-03` (`HybridPlacementPlan` + `HybridMoeDispatcher`) to the CLI
//! so 24 GB discrete GPUs (e.g. RTX 4090) pin core attention/GDN/shared-expert weights
//! and hot routed experts in VRAM while spilling overflow cold experts to host RAM
//! without OOM and within the `< 1 MiB/tok` PCIe activation ceiling.

use crate::error::{CliError, Result};
use realizar::gguf::hybrid_backend::{HybridModelFootprint, HybridPlacementPlan};
use realizar::gguf::hybrid_dispatch::HybridMoeDispatcher;

/// Default discrete VRAM headroom fraction (15%) reserved for driver/workspace allocations.
pub const HYBRID_VRAM_HEADROOM_PCT: u64 = 15;

/// Validated Hybrid GPU/CPU spill session ready for `apr run` / `apr bench`.
#[derive(Debug, Clone)]
pub struct HybridSpillSession {
    plan: HybridPlacementPlan,
    dispatcher: HybridMoeDispatcher,
}

impl HybridSpillSession {
    /// Build a validated hybrid spill session for `(vram_bytes, host_ram_bytes)`.
    ///
    /// Reserves 15% discrete VRAM headroom and fails closed with
    /// [`CliError::BackendUnavailable`] (exit 14) on OOM or PCIe ceiling violation.
    pub fn from_hardware(
        footprint: HybridModelFootprint,
        vram_bytes: u64,
        host_ram_bytes: u64,
        initial_hot: &[(usize, usize)],
    ) -> Result<Self> {
        let headroom =
            (u128::from(vram_bytes) * u128::from(HYBRID_VRAM_HEADROOM_PCT)).div_ceil(100);
        let headroom_u64 = u64::try_from(headroom)
            .map_err(|_| CliError::BackendUnavailable("VRAM headroom overflow".into()))?;
        let plan = HybridPlacementPlan::build(footprint, vram_bytes, headroom_u64, host_ram_bytes)
            .map_err(|e| CliError::BackendUnavailable(e.to_string()))?;
        let dispatcher = HybridMoeDispatcher::from_plan(&plan, initial_hot)
            .map_err(|e| CliError::BackendUnavailable(e))?;
        Ok(Self { plan, dispatcher })
    }

    /// Validated placement plan (pinned VRAM, hot/cold expert split, PCIe budget).
    #[must_use]
    pub const fn plan(&self) -> &HybridPlacementPlan {
        &self.plan
    }

    /// Mutable access to the runtime `HybridMoeDispatcher` for layer execution.
    pub fn dispatcher_mut(&mut self) -> &mut HybridMoeDispatcher {
        &mut self.dispatcher
    }

    /// True when at least one routed expert spills to CPU host RAM.
    #[must_use]
    pub const fn has_cpu_spill(&self) -> bool {
        self.plan.cpu_cold_experts > 0
    }

    /// One-line stderr summary for `apr run` / `apr bench` hybrid placement reporting.
    #[must_use]
    pub fn stderr_summary(&self) -> String {
        format!(
            "[apr] hybrid-spill hot_experts={} cold_experts={} vram_mib={} ram_mib={} pcie_b_per_tok={}",
            self.plan.gpu_hot_experts,
            self.plan.cpu_cold_experts,
            self.plan.total_gpu_vram_bytes / (1024 * 1024),
            self.plan.total_cpu_ram_bytes / (1024 * 1024),
            self.plan.pcie_bytes_per_token
        )
    }
}

#[cfg(test)]
#[path = "hybrid_spill_tests.rs"]
mod tests;
