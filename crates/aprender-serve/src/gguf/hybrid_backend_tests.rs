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
    assert_eq!(plan.usable_vram_bytes, 22 * GIB);
    assert!(
        plan.gpu_hot_experts > 1500,
        "17 GiB hot cache holds >1500 experts"
    );
    assert!(plan.cpu_cold_experts > 0);
    assert_eq!(
        plan.total_gpu_vram_bytes,
        plan.pinned_vram_bytes + (plan.gpu_hot_experts as u64) * fp.bytes_per_expert
    );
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

#[test]
fn mhw_hybrid_01_checked_overflow_and_pcie_ceiling_fail_closed() {
    // Overflow in pinned_core + pinned_state
    let ov_pin = HybridModelFootprint {
        num_layers: 4,
        hidden_dim: 1024,
        pinned_core_bytes: u64::MAX,
        pinned_state_bytes: 1,
        total_routed_experts: 8,
        bytes_per_expert: 1024,
        ple_cpu_bytes: 0,
    };
    assert!(HybridPlacementPlan::build(ov_pin, u64::MAX, 0, u64::MAX).is_err());

    // Overflow in cold_experts * bytes_per_expert (must NOT wrap to 0 and bypass RAM guard)
    let ov_cold = HybridModelFootprint {
        num_layers: 4,
        hidden_dim: 1024,
        pinned_core_bytes: 1024,
        pinned_state_bytes: 1024,
        total_routed_experts: usize::MAX,
        bytes_per_expert: u64::MAX / 2,
        ple_cpu_bytes: 0,
    };
    assert!(HybridPlacementPlan::build(ov_cold, 1024 * 1024, 0, 1024 * 1024).is_err());

    // Overflow in num_layers * hidden_dim * 4 (must NOT wrap to 0 and bypass 1 MiB/tok guard)
    let ov_pcie = HybridModelFootprint {
        num_layers: usize::MAX,
        hidden_dim: 1024,
        pinned_core_bytes: 1024,
        pinned_state_bytes: 1024,
        total_routed_experts: 4,
        bytes_per_expert: 1024,
        ple_cpu_bytes: 1024,
    };
    assert!(HybridPlacementPlan::build(ov_pcie, 1024 * 1024, 0, 1024 * 1024).is_err());

    // Direct 1 MiB/tok ceiling breach: 64 layers * 8192 hidden * 4 B = 2 MiB/tok > 1 MiB/tok
    let over_1mb = HybridModelFootprint {
        num_layers: 64,
        hidden_dim: 8192,
        pinned_core_bytes: 1024,
        pinned_state_bytes: 1024,
        total_routed_experts: 4,
        bytes_per_expert: 1024,
        ple_cpu_bytes: 1024,
    };
    assert!(HybridPlacementPlan::build(over_1mb, 1024 * 1024, 0, 1024 * 1024).is_err());

    // Exact-fit boundaries: pinned==usable_vram, ram==host_ram, pcie==MAX_PCIE_BYTES_PER_TOKEN, bytes_per_expert==0
    let exact = HybridModelFootprint {
        num_layers: 32,
        hidden_dim: 8192, // 32 * 8192 * 4 = 1_048_576 == MAX_PCIE_BYTES_PER_TOKEN
        pinned_core_bytes: 512,
        pinned_state_bytes: 512,
        total_routed_experts: 2,
        bytes_per_expert: 100,
        ple_cpu_bytes: 50,
    };
    let ok = HybridPlacementPlan::build(exact, 1024, 0, 250).expect("exact fit must succeed");
    assert_eq!(
        ok.pcie_bytes_per_token,
        HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN
    );
    assert_eq!(ok.total_cpu_ram_bytes, 250);
    // 1 byte less RAM fails (kills dropping ple_cpu_bytes)
    assert!(HybridPlacementPlan::build(exact, 1024, 0, 249).is_err());
    // cold_bytes + ple_cpu_bytes overflow fails (kills wrapping_add)
    let ov_ple = HybridModelFootprint {
        ple_cpu_bytes: u64::MAX,
        ..exact
    };
    assert!(HybridPlacementPlan::build(ov_ple, 1024, 0, u64::MAX).is_err());
    // bytes_per_expert == 0 and ple == 0 -> all experts GPU, pcie == 0
    let zero_exp = HybridModelFootprint {
        bytes_per_expert: 0,
        ple_cpu_bytes: 0,
        ..exact
    };
    let z = HybridPlacementPlan::build(zero_exp, 1024, 0, 0).expect("zero expert bytes");
    assert_eq!(z.gpu_hot_experts, 2);
    assert_eq!(z.pcie_bytes_per_token, 0);

    // cpu_cold_experts == 0 with ple_cpu_bytes > 0 still crosses PCIe (kills && -> || at :122)
    let ple_only = HybridPlacementPlan::build(exact, 2048, 0, 250).expect("ple-only hybrid");
    assert_eq!(ple_only.cpu_cold_experts, 0);
    assert_eq!(
        ple_only.pcie_bytes_per_token,
        HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN
    );

    // Exact-multiple boundary: (usable - pinned) == bpe - 1 -> 0 hot experts; == bpe -> 1 hot expert
    let bpe_minus_1 = HybridPlacementPlan::build(exact, 1123, 0, 250).expect("bpe-1 boundary");
    assert_eq!(bpe_minus_1.gpu_hot_experts, 0);
    assert_eq!(bpe_minus_1.total_gpu_vram_bytes, 1024);
    let bpe_exact = HybridPlacementPlan::build(exact, 1124, 0, 250).expect("bpe exact boundary");
    assert_eq!(bpe_exact.gpu_hot_experts, 1);
    assert_eq!(bpe_exact.total_gpu_vram_bytes, 1124);

    // headroom > VRAM must fail closed (kills saturating_sub -> wrapping_sub)
    assert!(HybridPlacementPlan::build(exact, 512, 1024, 1024).is_err());

    // layers * hidden fits u64 (2^62), but * 4 overflows u64 (kills second checked_mul(4))
    #[cfg(target_pointer_width = "64")]
    {
        let ov_pcie_mul4 = HybridModelFootprint {
            num_layers: 1usize << 32,
            hidden_dim: 1usize << 30,
            ..exact
        };
        assert!(HybridPlacementPlan::build(ov_pcie_mul4, 1024, 0, 1024).is_err());

        // Wrap-to-zero fixtures (kills checked_mul -> wrapping_mul at :103-104 and :126)
        let wrap_cold = HybridModelFootprint {
            total_routed_experts: 1usize << 32,
            bytes_per_expert: 1u64 << 32,
            ..exact
        };
        assert!(HybridPlacementPlan::build(wrap_cold, 1024, 0, 1024 * 1024).is_err());

        let wrap_pcie = HybridModelFootprint {
            num_layers: 1usize << 32,
            hidden_dim: 1usize << 32,
            ..exact
        };
        assert!(HybridPlacementPlan::build(wrap_pcie, 1024, 0, 1024 * 1024).is_err());
    }
}
