//! Coupled physics roofline model for LLM decode throughput prediction.
//!
//! Combines memory bandwidth ceiling, peak compute ceiling, host/CUDA-graph
//! launch ceiling, P2 DRAM clock-clamp ceiling, and the 2x Gated DeltaNet
//! (GDN) recurrent state memory traffic factor into a single coupled ceiling:
//! `coupled_ceiling = min(bw, compute, graph_host, p2_dram)`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Hardware capability parameters for coupled roofline modeling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareSpec {
    pub name: String,
    /// Effective sustained memory bandwidth in GB/s.
    pub memory_bw_gb_s: f64,
    /// Peak compute throughput in TFLOP/s for the active precision.
    pub peak_tflops: f64,
    /// Per-token host/graph launch overhead in microseconds (`0.0` = negligible).
    pub graph_launch_us: f64,
    /// Ratio of P2 DRAM clock to P0 max DRAM clock in `(0.0, 1.0]` (`1.0` = no clamp).
    pub p2_clock_ratio: f64,
}

/// Per-token decode workload specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadSpec {
    /// Active weight bytes streamed per generated token (for MoE, active experts only).
    pub active_weight_bytes: u64,
    /// KV cache bytes read per generated token at the target context length.
    pub kv_cache_bytes: u64,
    /// Floating-point operations per generated token (`~2 * active_params`).
    pub flops_per_token: f64,
    /// Total transformer/hybrid layers.
    pub num_layers: u64,
    /// Model hidden dimension.
    pub hidden_size: u64,
    /// Whether the architecture uses Gated DeltaNet (GDN) recurrent linear-attention layers.
    pub is_gdn_hybrid: bool,
    /// Recurrent state dimension per hidden channel (e.g., head_dim = 128) for GDN layers.
    pub gdn_state_dim: u64,
}

/// Coupled physics roofline ceilings (all ceilings in tokens/sec).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledCeiling {
    pub bw_ceiling: f64,
    pub compute_ceiling: f64,
    pub graph_host_ceiling: f64,
    pub p2_dram_ceiling: f64,
    pub gdn_recurrent_state_bytes: u64,
    pub coupled_ceiling: f64,
    pub limiter: String,
}

/// Compute the 2x Gated DeltaNet recurrent state traffic bytes (read + write FP32 state).
pub fn gdn_recurrent_state_bytes(workload: &WorkloadSpec) -> u64 {
    if !workload.is_gdn_hybrid || workload.gdn_state_dim == 0 {
        return 0;
    }
    // 2x factor: recurrent state matrix is both read and updated in-place per decode token (FP32 = 4 bytes).
    2u64.saturating_mul(workload.num_layers)
        .saturating_mul(workload.hidden_size)
        .saturating_mul(workload.gdn_state_dim)
        .saturating_mul(4)
}

/// Compute the coupled physics roofline ceilings for a hardware + workload pair.
pub fn compute_coupled_ceiling(
    hw: &HardwareSpec,
    workload: &WorkloadSpec,
) -> Result<CoupledCeiling> {
    if !hw.memory_bw_gb_s.is_finite() || hw.memory_bw_gb_s <= 0.0 {
        bail!("memory_bw_gb_s must be positive and finite");
    }
    if !hw.peak_tflops.is_finite() || hw.peak_tflops <= 0.0 {
        bail!("peak_tflops must be positive and finite");
    }
    if !hw.p2_clock_ratio.is_finite() || hw.p2_clock_ratio <= 0.0 || hw.p2_clock_ratio > 1.0 {
        bail!("p2_clock_ratio must be in (0.0, 1.0]");
    }
    if !workload.flops_per_token.is_finite() || workload.flops_per_token <= 0.0 {
        bail!("flops_per_token must be positive and finite");
    }

    let gdn_bytes = gdn_recurrent_state_bytes(workload);
    let total_bytes = workload
        .active_weight_bytes
        .saturating_add(workload.kv_cache_bytes)
        .saturating_add(gdn_bytes);
    if total_bytes == 0 {
        bail!("total streamed bytes per token must be > 0");
    }

    let bw_ceiling = (hw.memory_bw_gb_s * 1e9) / (total_bytes as f64);
    let compute_ceiling = (hw.peak_tflops * 1e12) / workload.flops_per_token;
    let graph_host_ceiling = if hw.graph_launch_us > 0.0 {
        1e6 / hw.graph_launch_us
    } else {
        f64::INFINITY
    };
    let p2_dram_ceiling = bw_ceiling * hw.p2_clock_ratio;

    let candidates = [
        ("p2_dram", p2_dram_ceiling),
        ("bandwidth", bw_ceiling),
        ("compute", compute_ceiling),
        ("graph_host", graph_host_ceiling),
    ];
    let (limiter, coupled_ceiling) = candidates
        .into_iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or(("bandwidth", bw_ceiling));

    Ok(CoupledCeiling {
        bw_ceiling,
        compute_ceiling,
        graph_host_ceiling,
        p2_dram_ceiling,
        gdn_recurrent_state_bytes: gdn_bytes,
        coupled_ceiling,
        limiter: limiter.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hw() -> HardwareSpec {
        HardwareSpec {
            name: "discrete-24g".to_string(),
            memory_bw_gb_s: 1008.0,
            peak_tflops: 165.0,
            graph_launch_us: 250.0, // 4000 tok/s host ceiling
            p2_clock_ratio: 1.0,
        }
    }

    fn sample_workload(is_gdn_hybrid: bool) -> WorkloadSpec {
        WorkloadSpec {
            active_weight_bytes: 4_000_000_000, // 4 GB Q4
            kv_cache_bytes: 200_000_000,        // 200 MB
            flops_per_token: 14e9,              // 7B * 2
            num_layers: 32,
            hidden_size: 4096,
            is_gdn_hybrid,
            gdn_state_dim: 128,
        }
    }

    #[test]
    fn test_coupled_ceiling_bandwidth_and_p2_clamp() {
        let mut hw = sample_hw();
        let wl = sample_workload(false);
        let c0 = compute_coupled_ceiling(&hw, &wl).unwrap();
        assert_eq!(c0.gdn_recurrent_state_bytes, 0);
        assert!((c0.bw_ceiling - 240.0).abs() < 1e-6);
        assert!((c0.coupled_ceiling - c0.bw_ceiling).abs() < 1e-6);

        hw.p2_clock_ratio = 0.88;
        let c_p2 = compute_coupled_ceiling(&hw, &wl).unwrap();
        assert_eq!(c_p2.limiter, "p2_dram");
        assert!((c_p2.coupled_ceiling - 240.0 * 0.88).abs() < 1e-6);
    }

    #[test]
    fn test_gdn_2x_recurrent_state_reduces_bw_ceiling() {
        let hw = sample_hw();
        let dense = compute_coupled_ceiling(&hw, &sample_workload(false)).unwrap();
        let gdn = compute_coupled_ceiling(&hw, &sample_workload(true)).unwrap();
        let expected_gdn_bytes = 2 * 32 * 4096 * 128 * 4;
        assert_eq!(gdn.gdn_recurrent_state_bytes, expected_gdn_bytes);
        assert!(gdn.bw_ceiling < dense.bw_ceiling);
    }

    #[test]
    fn test_graph_host_ceiling_dominates_for_tiny_model() {
        let mut hw = sample_hw();
        hw.graph_launch_us = 2000.0; // 500 tok/s cap
        let mut wl = sample_workload(false);
        wl.active_weight_bytes = 200_000_000;
        wl.kv_cache_bytes = 10_000_000;
        let c = compute_coupled_ceiling(&hw, &wl).unwrap();
        assert_eq!(c.limiter, "graph_host");
        assert!((c.coupled_ceiling - 500.0).abs() < 1e-6);
    }

    #[test]
    fn test_invalid_inputs_rejected() {
        let mut hw = sample_hw();
        hw.memory_bw_gb_s = 0.0;
        assert!(compute_coupled_ceiling(&hw, &sample_workload(false)).is_err());
    }
}
