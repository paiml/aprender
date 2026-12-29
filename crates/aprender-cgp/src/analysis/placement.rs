//! Hardware memory placement planner across discrete VRAM and unified LPDDR5x/UMA.
//!
//! Classifies a model workload into `FullGpu`, `FullUma`,
//! `HybridMoeCache { gpu_layers, expected_hit_rate }`, `CpuOnly`, or `Oom`.

use serde::{Deserialize, Serialize};

/// Memory topology of the target host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MemoryTopology {
    /// Discrete GPU with dedicated VRAM plus host system DRAM.
    DiscreteVram {
        vram_bytes: u64,
        host_ram_bytes: u64,
    },
    /// Unified memory architecture (e.g., GB10, Jetson Thor/Orin, Apple Silicon).
    UnifiedUma {
        uma_bytes: u64,
        /// Fraction of UMA safely wireable for GPU/accelerator workloads (e.g., 0.75..0.85).
        wired_budget_fraction: f64,
    },
}

/// Memory footprint request for placement planning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementRequest {
    /// Total quantized model weight bytes (all experts for MoE).
    pub total_weight_bytes: u64,
    /// Active weight bytes per token.
    pub active_weight_bytes: u64,
    /// KV cache + recurrent state bytes at target context length.
    pub kv_and_state_bytes: u64,
    /// Total layers in the model.
    pub num_layers: u64,
    /// Whether the model is a Mixture-of-Experts architecture.
    pub is_moe: bool,
    /// Runtime scratch / CUDA context / allocator headroom bytes.
    pub headroom_bytes: u64,
}

/// Resulting placement classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PlacementPlan {
    FullGpu,
    FullUma,
    HybridMoeCache {
        gpu_layers: u64,
        expected_hit_rate: f64,
    },
    CpuOnly,
    Oom,
}

/// Determine optimal memory placement for `req` on `topology`.
pub fn plan_placement(topology: &MemoryTopology, req: &PlacementRequest) -> PlacementPlan {
    let fixed_bytes = req.kv_and_state_bytes.saturating_add(req.headroom_bytes);
    let required_bytes = req.total_weight_bytes.saturating_add(fixed_bytes);

    match topology {
        MemoryTopology::UnifiedUma {
            uma_bytes,
            wired_budget_fraction,
        } => {
            let frac = wired_budget_fraction.clamp(0.0, 0.95);
            let usable = (*uma_bytes as f64 * frac) as u64;
            if required_bytes <= usable {
                PlacementPlan::FullUma
            } else {
                PlacementPlan::Oom
            }
        }
        MemoryTopology::DiscreteVram {
            vram_bytes,
            host_ram_bytes,
        } => {
            if required_bytes <= *vram_bytes {
                return PlacementPlan::FullGpu;
            }
            let combined = vram_bytes.saturating_add(*host_ram_bytes);
            if req.is_moe && *vram_bytes > fixed_bytes && required_bytes <= combined {
                let avail_vram = vram_bytes.saturating_sub(fixed_bytes);
                let layers = req.num_layers.max(1);
                let bytes_per_layer = (req.total_weight_bytes / layers).max(1);
                let gpu_layers = (avail_vram / bytes_per_layer).min(layers);
                if gpu_layers > 0 {
                    // Zipf-skewed MoE expert cache hit rate bounded to [0.0, 1.0].
                    let frac =
                        (avail_vram as f64 / req.total_weight_bytes.max(1) as f64).clamp(0.0, 1.0);
                    let expected_hit_rate = frac.powf(0.65).clamp(0.0, 1.0);
                    return PlacementPlan::HybridMoeCache {
                        gpu_layers,
                        expected_hit_rate,
                    };
                }
            }
            if required_bytes <= *host_ram_bytes {
                PlacementPlan::CpuOnly
            } else {
                PlacementPlan::Oom
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn req(weights_gib: u64, is_moe: bool) -> PlacementRequest {
        PlacementRequest {
            total_weight_bytes: weights_gib * GIB,
            active_weight_bytes: (weights_gib / 4).max(1) * GIB,
            kv_and_state_bytes: 2 * GIB,
            num_layers: 32,
            is_moe,
            headroom_bytes: 2 * GIB,
        }
    }

    #[test]
    fn test_full_gpu_placement() {
        let topo = MemoryTopology::DiscreteVram {
            vram_bytes: 24 * GIB,
            host_ram_bytes: 64 * GIB,
        };
        assert_eq!(
            plan_placement(&topo, &req(16, false)),
            PlacementPlan::FullGpu
        );
    }

    #[test]
    fn test_full_uma_and_oom_on_unified() {
        let uma = MemoryTopology::UnifiedUma {
            uma_bytes: 128 * GIB,
            wired_budget_fraction: 0.80,
        };
        assert_eq!(plan_placement(&uma, &req(80, true)), PlacementPlan::FullUma);
        assert_eq!(plan_placement(&uma, &req(110, true)), PlacementPlan::Oom);
    }

    #[test]
    fn test_hybrid_moe_cache_on_discrete_vram() {
        let topo = MemoryTopology::DiscreteVram {
            vram_bytes: 24 * GIB,
            host_ram_bytes: 128 * GIB,
        };
        match plan_placement(&topo, &req(64, true)) {
            PlacementPlan::HybridMoeCache {
                gpu_layers,
                expected_hit_rate,
            } => {
                assert_eq!(gpu_layers, 10); // 20 GiB avail / 2 GiB per layer
                assert!(expected_hit_rate > 0.3 && expected_hit_rate < 1.0);
            }
            other => panic!("expected HybridMoeCache, got {other:?}"),
        }
    }

    #[test]
    fn test_cpu_only_and_oom_on_discrete() {
        let topo = MemoryTopology::DiscreteVram {
            vram_bytes: 8 * GIB,
            host_ram_bytes: 64 * GIB,
        };
        assert_eq!(
            plan_placement(&topo, &req(40, false)),
            PlacementPlan::CpuOnly
        );
        assert_eq!(plan_placement(&topo, &req(90, false)), PlacementPlan::Oom);
    }
}
