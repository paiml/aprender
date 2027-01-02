//! MHW-HYBRID-01: Pure-CPU MoE-Sparse Hybrid GPU/CPU placement planner + Option I
//! concrete wrapper (`OwnedQuantizedModelHybrid`).
//!
//! Architecture (Fable52 P0-3): NO PCIe weight streaming!
//! - Pin 100% of attention + GDN + router + shared experts + KV/GDN state on GPU VRAM.
//! - Fill remaining VRAM headroom with a hot-expert cache.
//! - Execute cold routed experts and PLE IN-PLACE on CPU AVX-512/NEON, transferring
//!   only `[hidden_dim]` activations (`< 1 MB/tok` total over PCIe).

use crate::error::{RealizarError, Result};
use crate::gguf::OwnedQuantizedModel;

/// Where a routed MoE expert executes during decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertResidency {
    /// Pinned in GPU VRAM hot-expert cache.
    GpuHotCache,
    /// Executed in-place on CPU AVX-512/NEON (only `[hidden_dim]` activation crosses PCIe).
    CpuInPlace,
}

/// Memory footprint breakdown of a Hybrid MoE model for placement planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridModelFootprint {
    /// Number of transformer/GDN layers.
    pub num_layers: usize,
    /// Hidden dimension (`[hidden_dim]` activation vector length).
    pub hidden_dim: usize,
    /// Bytes for attention + GDN + router + shared experts + norms (always GPU-pinned).
    pub pinned_core_bytes: u64,
    /// Bytes for KV cache + GDN recurrent state (always GPU-pinned).
    pub pinned_state_bytes: u64,
    /// Total number of routed experts across all MoE layers.
    pub total_routed_experts: usize,
    /// Average byte size of one routed expert (gate + up + down projections).
    pub bytes_per_expert: u64,
    /// Bytes for Per-Layer Embeddings (PLE), executed in-place on CPU when > 0.
    pub ple_cpu_bytes: u64,
}

/// Validated Hybrid GPU/CPU placement plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridPlacementPlan {
    /// Number of transformer/GDN layers from the validated model footprint.
    pub num_layers: usize,
    /// Hidden dimension from the validated model footprint.
    pub hidden_dim: usize,
    /// Total GPU VRAM budget after reserving driver/workspace headroom.
    pub usable_vram_bytes: u64,
    /// GPU VRAM consumed by always-pinned core weights + KV/GDN state.
    pub pinned_vram_bytes: u64,
    /// Number of routed experts resident in the GPU hot-expert cache.
    pub gpu_hot_experts: usize,
    /// Number of cold routed experts executed in-place on CPU.
    pub cpu_cold_experts: usize,
    /// Total GPU VRAM allocated (pinned + hot-expert cache).
    pub total_gpu_vram_bytes: u64,
    /// Total host RAM required for cold experts + PLE.
    pub total_cpu_ram_bytes: u64,
    /// Estimated PCIe activation transfer per token (bf16 in + bf16 out per layer).
    pub pcie_bytes_per_token: u64,
}

impl HybridPlacementPlan {
    /// Hard PCIe activation transfer ceiling per token (1 MiB/tok per Fable52 P0-3).
    pub const MAX_PCIE_BYTES_PER_TOKEN: u64 = 1024 * 1024;

    /// Build a MoE-sparse placement plan for a given `(vram_bytes, vram_headroom_bytes, ram_bytes)`.
    ///
    /// Fails closed if:
    /// - pinned core + KV/GDN state exceeds usable VRAM,
    /// - cold experts + PLE exceed host RAM,
    /// - activation transfer exceeds `1 MiB/tok`.
    pub fn build(
        fp: HybridModelFootprint,
        vram_bytes: u64,
        vram_headroom_bytes: u64,
        host_ram_bytes: u64,
    ) -> Result<Self> {
        if fp.num_layers == 0 || fp.hidden_dim == 0 {
            return Err(RealizarError::InvalidConfiguration(
                "hybrid plan: num_layers and hidden_dim must be > 0".into(),
            ));
        }
        let usable_vram_bytes = vram_bytes.saturating_sub(vram_headroom_bytes);
        let pinned_vram_bytes = fp
            .pinned_core_bytes
            .checked_add(fp.pinned_state_bytes)
            .ok_or_else(|| {
                RealizarError::InvalidConfiguration("hybrid plan: pinned overflow".into())
            })?;
        if pinned_vram_bytes > usable_vram_bytes {
            return Err(RealizarError::InvalidConfiguration(format!(
                "hybrid plan OOM: pinned core+state ({pinned_vram_bytes} B) exceeds usable VRAM ({usable_vram_bytes} B); fail-closed"
            )));
        }

        let hot_budget = usable_vram_bytes - pinned_vram_bytes;
        let gpu_hot_experts =
            hot_budget
                .checked_div(fp.bytes_per_expert)
                .map_or(fp.total_routed_experts, |q| {
                    usize::try_from(q)
                        .unwrap_or(usize::MAX)
                        .min(fp.total_routed_experts)
                });
        let cpu_cold_experts = fp.total_routed_experts - gpu_hot_experts;
        let hot_bytes = (gpu_hot_experts as u64)
            .checked_mul(fp.bytes_per_expert)
            .ok_or_else(|| {
                RealizarError::InvalidConfiguration("hybrid plan: hot_bytes overflow".into())
            })?;
        let cold_bytes = (cpu_cold_experts as u64)
            .checked_mul(fp.bytes_per_expert)
            .ok_or_else(|| {
                RealizarError::InvalidConfiguration("hybrid plan: cold_bytes overflow".into())
            })?;
        let total_gpu_vram_bytes = pinned_vram_bytes.checked_add(hot_bytes).ok_or_else(|| {
            RealizarError::InvalidConfiguration("hybrid plan: total_gpu_vram_bytes overflow".into())
        })?;
        let total_cpu_ram_bytes = cold_bytes.checked_add(fp.ple_cpu_bytes).ok_or_else(|| {
            RealizarError::InvalidConfiguration("hybrid plan: total_cpu_ram_bytes overflow".into())
        })?;

        if total_cpu_ram_bytes > host_ram_bytes {
            return Err(RealizarError::InvalidConfiguration(format!(
                "hybrid plan OOM: CPU cold experts + PLE ({total_cpu_ram_bytes} B) exceeds host RAM ({host_ram_bytes} B); fail-closed"
            )));
        }

        // Only [hidden_dim] bf16 activation (2 B/elem) round-trip (D2H + H2D = 4 B/elem/layer)
        let pcie_bytes_per_token = if cpu_cold_experts == 0 && fp.ple_cpu_bytes == 0 {
            0
        } else {
            (fp.num_layers as u64)
                .checked_mul(fp.hidden_dim as u64)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    RealizarError::InvalidConfiguration(
                        "hybrid plan: pcie_bytes_per_token overflow".into(),
                    )
                })?
        };
        if pcie_bytes_per_token > Self::MAX_PCIE_BYTES_PER_TOKEN {
            return Err(RealizarError::InvalidConfiguration(format!(
                "hybrid plan: PCIe activation traffic ({pcie_bytes_per_token} B/tok) exceeds 1 MiB/tok ceiling"
            )));
        }

        Ok(Self {
            num_layers: fp.num_layers,
            hidden_dim: fp.hidden_dim,
            usable_vram_bytes,
            pinned_vram_bytes,
            gpu_hot_experts,
            cpu_cold_experts,
            total_gpu_vram_bytes,
            total_cpu_ram_bytes,
            pcie_bytes_per_token,
        })
    }

    /// Classify expert `rank` (0 = hottest) as GPU-resident or CPU-in-place.
    #[must_use]
    pub const fn residency_for_rank(&self, hotness_rank: usize) -> ExpertResidency {
        if hotness_rank < self.gpu_hot_experts {
            ExpertResidency::GpuHotCache
        } else {
            ExpertResidency::CpuInPlace
        }
    }
}

/// Option I concrete wrapper for MoE-Sparse Hybrid GPU/CPU inference (`MHW-HYBRID-01`).
pub struct OwnedQuantizedModelHybrid {
    pub(crate) model: OwnedQuantizedModel,
    pub(crate) plan: HybridPlacementPlan,
}

impl OwnedQuantizedModelHybrid {
    /// Construct a Hybrid wrapper with a validated [`HybridPlacementPlan`].
    #[must_use]
    pub const fn new(model: OwnedQuantizedModel, plan: HybridPlacementPlan) -> Self {
        Self { model, plan }
    }

    /// Access the underlying `OwnedQuantizedModel`.
    #[must_use]
    pub const fn model(&self) -> &OwnedQuantizedModel {
        &self.model
    }

    /// Access the validated Hybrid placement plan.
    #[must_use]
    pub const fn plan(&self) -> &HybridPlacementPlan {
        &self.plan
    }
}

#[cfg(test)]
#[path = "hybrid_backend_tests.rs"]
mod hybrid_backend_tests;
