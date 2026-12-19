//! MHW-HYBRID-01 unit tests: RTX 4090 (24 GB) + 192 GB RAM MoE-sparse placement & fail-closed OOM.

use super::{ExpertResidency, HybridModelFootprint, HybridPlacementPlan};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn mhw_hybrid_01_rtx4090_35b_a3b_q4km_places_hot_cache_under_1mb_pcie() {
    // Qwen4-35B-A3B UD-Q4_K_M (~33 GB): 40 layers, hidden=2048, ~5 GB pinned, 256 experts x 40 layers
    let fp = HybridModelFootprint {
        num_layers: 40,
        hidden_dim: 2048,
        pinned_core_bytes: 4 * GIB,
        pinned_state_bytes: GIB,
        total_routed_experts: 40 * 64,
        bytes_per_expert: 11 * 1024 * 1024, // ~28 GB total experts
        ple_cpu_bytes: 0,
    };
    let plan = HybridPlacementPlan::build(fp, 24 * GIB, 2 * GIB, 192 * GIB)
        .expect("35B-A3B Q4_K_M must fit 24GB RTX 4090 + 192GB RAM");

    assert_eq!(plan.pinned_vram_bytes, 5 * GIB);
    assert!(
        plan.gpu_hot_experts > 1500,
        "17 GiB hot cache holds >1500 experts"
    );
    assert!(plan.cpu_cold_experts > 0);
    assert!(plan.total_gpu_vram_bytes <= 22 * GIB);
    // 40 layers * 2048 * 4 B = 327_680 B (~320 KiB/tok << 1 MiB/tok)
    assert_eq!(plan.pcie_bytes_per_token, 40 * 2048 * 4);
    assert!(plan.pcie_bytes_per_token < HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN);
    assert_eq!(plan.residency_for_rank(0), ExpertResidency::GpuHotCache);
    assert_eq!(
        plan.residency_for_rank(plan.gpu_hot_experts),
        ExpertResidency::CpuInPlace
    );
}

#[test]
fn mhw_hybrid_01_rtx4090_35b_a3b_q8_0_fits_192gb_ram() {
    let fp = HybridModelFootprint {
        num_layers: 40,
        hidden_dim: 2048,
        pinned_core_bytes: 5 * GIB,
        pinned_state_bytes: GIB,
        total_routed_experts: 40 * 64,
        bytes_per_expert: 20 * 1024 * 1024, // ~50 GB experts
        ple_cpu_bytes: 0,
    };
    let plan = HybridPlacementPlan::build(fp, 24 * GIB, 2 * GIB, 192 * GIB)
        .expect("35B-A3B Q8_0 must fit 24GB VRAM + 192GB RAM");
    assert!(plan.gpu_hot_experts > 800);
    assert!(plan.total_cpu_ram_bytes < 40 * GIB);
}

#[test]
fn mhw_hybrid_01_fail_closed_when_pinned_exceeds_vram_or_ram() {
    let fp = HybridModelFootprint {
        num_layers: 40,
        hidden_dim: 2048,
        pinned_core_bytes: 5 * GIB,
        pinned_state_bytes: GIB,
        total_routed_experts: 100,
        bytes_per_expert: 100 * 1024 * 1024,
        ple_cpu_bytes: 4 * GIB,
    };
    // Tiny 4 GB GPU cannot fit 6 GB pinned core+state -> fail-closed Err
    assert!(HybridPlacementPlan::build(fp, 4 * GIB, GIB, 192 * GIB).is_err());
    // Tiny 4 GB RAM cannot fit cold experts + 4 GB PLE -> fail-closed Err
    assert!(HybridPlacementPlan::build(fp, 8 * GIB, GIB, 4 * GIB).is_err());
}
