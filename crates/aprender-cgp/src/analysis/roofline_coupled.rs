//! Coupled physical roofline ceilings (Pillar 1 of Roofline & Measurement Rigor v2).
//!
//! Models P2-clamped DRAM+state traffic, GDN recurrent state reads/writes,
//! and CUDA Graph + host sync overhead (`contracts/roofline-model-v1.yaml`).

use serde::{Deserialize, Serialize};

/// Dominant physical or host-launch bottleneck among the four coupled ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoupledBottleneck {
    NominalBandwidth,
    Compute,
    GraphHost,
    P2Dram,
}

/// Evaluated coupled roofline ceilings in tokens/second.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoupledRooflineCeilings {
    pub bw_ceiling: f64,
    pub compute_ceiling: f64,
    pub graph_host_ceiling: f64,
    pub p2_dram_ceiling: f64,
    pub coupled_ceiling: f64,
    pub bottleneck: CoupledBottleneck,
}

fn check_pos(name: &str, v: f64) -> Result<f64, String> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{name} must be finite and > 0, got {v}"))
    }
}

fn check_nonneg(name: &str, v: f64) -> Result<f64, String> {
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("{name} must be finite and >= 0, got {v}"))
    }
}

/// GDN recurrent state traffic per decode step: `2 * num_gdn_layers * state_bytes_per_layer`.
pub fn gdn_recurrent_state_bytes(
    num_gdn_layers: u64,
    state_bytes_per_layer: u64,
) -> Result<u64, String> {
    num_gdn_layers
        .checked_mul(state_bytes_per_layer)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "gdn_recurrent_state_bytes overflowed u64".to_string())
}

/// P2-clamped DRAM + KV + GDN state ceiling in tokens/second.
pub fn p2_dram_ceiling(
    p2_effective_bandwidth_gb_s: f64,
    model_bytes: u64,
    kv_bytes: u64,
    gdn_state_bytes: u64,
) -> Result<f64, String> {
    let bw = check_pos("p2_effective_bandwidth_gb_s", p2_effective_bandwidth_gb_s)?;
    if model_bytes == 0 {
        return Err("model_bytes must be > 0".to_string());
    }
    let total = model_bytes
        .checked_add(kv_bytes)
        .and_then(|v| v.checked_add(gdn_state_bytes))
        .ok_or_else(|| "total DRAM traffic bytes overflowed u64".to_string())?;
    check_pos("p2_dram_ceiling", bw / (total as f64 / 1e9))
}

/// CUDA Graph + host sync ceiling: `1000.0 / (t_dram_ms + t_graph_launch_ms + t_host_sync_ms)`.
pub fn graph_host_ceiling(
    t_dram_ms: f64,
    t_graph_launch_ms: f64,
    t_host_sync_ms: f64,
) -> Result<f64, String> {
    let total_ms = check_pos("t_dram_ms", t_dram_ms)?
        + check_nonneg("t_graph_launch_ms", t_graph_launch_ms)?
        + check_nonneg("t_host_sync_ms", t_host_sync_ms)?;
    check_pos("graph_host_ceiling", 1000.0 / total_ms)
}

/// Coupled throughput upper bound `min(bw, compute, graph_host, p2_dram)`.
pub fn coupled_throughput_bound(
    bw_ceiling: f64,
    compute_ceiling: f64,
    graph_host_ceiling: f64,
    p2_dram_ceiling: f64,
) -> Result<CoupledRooflineCeilings, String> {
    let entries = [
        (
            CoupledBottleneck::NominalBandwidth,
            check_pos("bw_ceiling", bw_ceiling)?,
        ),
        (
            CoupledBottleneck::Compute,
            check_pos("compute_ceiling", compute_ceiling)?,
        ),
        (
            CoupledBottleneck::GraphHost,
            check_pos("graph_host_ceiling", graph_host_ceiling)?,
        ),
        (
            CoupledBottleneck::P2Dram,
            check_pos("p2_dram_ceiling", p2_dram_ceiling)?,
        ),
    ];
    let (bottleneck, coupled_ceiling) =
        entries[1..].iter().copied().fold(entries[0], |best, cur| {
            if cur.1.total_cmp(&best.1).is_lt() {
                cur
            } else {
                best
            }
        });
    Ok(CoupledRooflineCeilings {
        bw_ceiling,
        compute_ceiling,
        graph_host_ceiling,
        p2_dram_ceiling,
        coupled_ceiling,
        bottleneck,
    })
}

#[cfg(test)]
#[path = "roofline_coupled_tests.rs"]
mod tests;
