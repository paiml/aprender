//! MHW-HYBRID-03: Runtime MoE-sparse hybrid layer router & activation-transfer dispatcher.
//!
//! Partitions each token's active top-k experts between the GPU VRAM hot-expert cache and
//! in-place CPU execution (`hybrid_executor`), recording routing hits into `HotExpertTracker`
//! and enforcing the `< 1 MiB/tok` PCIe activation budget (`HybridPlacementPlan`).

use std::collections::HashSet;

use super::hybrid_backend::{ExpertResidency, HybridPlacementPlan};
use super::hybrid_executor::{accumulate_expert_in_place, HotExpertTracker};

/// Per-token telemetry emitted by [`HybridMoeDispatcher::dispatch_layer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HybridLayerStats {
    /// Active routed experts executed on GPU VRAM hot cache.
    pub gpu_expert_hits: usize,
    /// Active routed experts executed in-place on CPU host RAM.
    pub cpu_expert_hits: usize,
    /// PCIe activation bytes transferred for this layer (`0` when all active experts hit GPU).
    pub pcie_bytes: u64,
}

/// Runtime dispatcher combining [`HybridPlacementPlan`] with a live [`HotExpertTracker`].
#[derive(Debug, Clone)]
pub struct HybridMoeDispatcher {
    gpu_hot_budget: usize,
    hidden_dim: usize,
    num_layers: usize,
    hot_set: HashSet<(usize, usize)>,
    tracker: HotExpertTracker,
}

impl HybridMoeDispatcher {
    /// Construct a dispatcher from a validated [`HybridPlacementPlan`] and initial hot set.
    ///
    /// Binds `hidden_dim` and `num_layers` directly from `plan` so callers cannot bypass
    /// the per-token `1 MiB` PCIe activation ceiling.
    ///
    /// # Errors
    /// Fails closed if `plan.hidden_dim == 0` or `plan.num_layers == 0`.
    pub fn from_plan(
        plan: &HybridPlacementPlan,
        initial_hot: &[(usize, usize)],
    ) -> Result<Self, String> {
        if plan.hidden_dim == 0 || plan.num_layers == 0 {
            return Err("hybrid dispatch: plan hidden_dim and num_layers must be > 0".into());
        }
        let hot_set = initial_hot
            .iter()
            .copied()
            .take(plan.gpu_hot_experts)
            .collect();
        Ok(Self {
            gpu_hot_budget: plan.gpu_hot_experts,
            hidden_dim: plan.hidden_dim,
            num_layers: plan.num_layers,
            hot_set,
            tracker: HotExpertTracker::new(),
        })
    }

    /// Return the recorded routing hit count for `(layer, expert_id)`.
    #[must_use]
    pub fn tracker_count(&self, layer: usize, expert_id: usize) -> u64 {
        self.tracker.count(layer, expert_id)
    }

    /// Return the configured GPU hot-expert slot budget.
    #[must_use]
    pub const fn gpu_hot_budget(&self) -> usize {
        self.gpu_hot_budget
    }

    /// Return the residency of `(layer, expert_id)` under the current hot set.
    #[must_use]
    pub fn residency(&self, layer: usize, expert_id: usize) -> ExpertResidency {
        if self.hot_set.contains(&(layer, expert_id)) {
            ExpertResidency::GpuHotCache
        } else {
            ExpertResidency::CpuInPlace
        }
    }

    /// Refresh the GPU hot-expert set from the accumulated [`HotExpertTracker`] counts.
    ///
    /// Returns the newly selected hot `(layer, expert_id)` pairs in deterministic rank order.
    pub fn refresh_hot_set(&mut self) -> Vec<(usize, usize)> {
        let top = self.tracker.top_hot_experts(self.gpu_hot_budget);
        self.hot_set = top.iter().copied().collect();
        top
    }

    /// Partition `routed` `(expert_id, weight)` pairs into `(gpu_hot, cpu_cold)` while
    /// recording each hit into the frequency tracker.
    pub fn partition_experts(
        &mut self,
        layer: usize,
        routed: &[(usize, f32)],
    ) -> (Vec<(usize, f32)>, Vec<(usize, f32)>) {
        let mut gpu_hot = Vec::new();
        let mut cpu_cold = Vec::new();
        for &(expert_id, weight) in routed {
            self.tracker.record(layer, expert_id);
            match self.residency(layer, expert_id) {
                ExpertResidency::GpuHotCache => gpu_hot.push((expert_id, weight)),
                ExpertResidency::CpuInPlace => cpu_cold.push((expert_id, weight)),
            }
        }
        (gpu_hot, cpu_cold)
    }

    /// Dispatch one MoE layer across GPU-hot and CPU-cold executors and accumulate in place.
    ///
    /// - Zero silent fallback: any error from `gpu_exec` or `cpu_exec` fails closed.
    /// - Zero PCIe transfer (`pcie_bytes == 0`) when all active experts hit the GPU hot cache.
    /// - When any cold expert runs on CPU, accounts `hidden_dim * 4` bytes (bf16 D2H + H2D)
    ///   and fails closed if `pcie_bytes > HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN`.
    ///
    /// # Errors
    /// Fails closed on empty `x`, empty `routed`, executor failure, non-finite routing weight,
    /// output length mismatch, or PCIe budget overflow.
    pub fn dispatch_layer<FGpu, FCpu>(
        &mut self,
        layer: usize,
        x: &[f32],
        routed: &[(usize, f32)],
        mut gpu_exec: FGpu,
        mut cpu_exec: FCpu,
    ) -> Result<(Vec<f32>, HybridLayerStats), String>
    where
        FGpu: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
        FCpu: FnMut(usize, &[f32]) -> Result<Vec<f32>, String>,
    {
        if x.is_empty() || x.len() != self.hidden_dim {
            return Err(format!(
                "hybrid dispatch: activation len {} does not match plan hidden_dim {}",
                x.len(),
                self.hidden_dim
            ));
        }
        if routed.is_empty() {
            return Err("hybrid dispatch: routed experts must be non-empty".into());
        }
        let has_cold = routed
            .iter()
            .any(|&(id, _)| self.residency(layer, id) == ExpertResidency::CpuInPlace);
        let pcie_bytes = if !has_cold {
            0
        } else {
            let layer_bytes = (x.len() as u64)
                .checked_mul(4)
                .ok_or_else(|| "hybrid dispatch: pcie_bytes overflow".to_string())?;
            let token_bytes = layer_bytes
                .checked_mul(self.num_layers as u64)
                .ok_or_else(|| "hybrid dispatch: per-token pcie_bytes overflow".to_string())?;
            if token_bytes > HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN {
                return Err(format!(
                    "hybrid dispatch: per-token PCIe transfer ({token_bytes} B) exceeds 1 MiB ceiling"
                ));
            }
            layer_bytes
        };
        let (gpu_hot, cpu_cold) = self.partition_experts(layer, routed);

        let mut accum = vec![0.0f32; x.len()];
        for &(expert_id, weight) in &gpu_hot {
            let out = gpu_exec(expert_id, x)?;
            accumulate_expert_in_place(&mut accum, &out, weight)?;
        }
        for &(expert_id, weight) in &cpu_cold {
            let out = cpu_exec(expert_id, x)?;
            accumulate_expert_in_place(&mut accum, &out, weight)?;
        }

        Ok((
            accum,
            HybridLayerStats {
                gpu_expert_hits: gpu_hot.len(),
                cpu_expert_hits: cpu_cold.len(),
                pcie_bytes,
            },
        ))
    }
}

#[cfg(test)]
#[path = "hybrid_dispatch_tests.rs"]
mod hybrid_dispatch_tests;
