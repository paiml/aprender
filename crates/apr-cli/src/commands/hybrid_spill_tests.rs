//! FUJ-03 (#9221, #9099): Hybrid GPU/CPU spill session tests for RTX 4090 (24 GB + 192 GB RAM).

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn qwen4_35b_moe_footprint() -> HybridModelFootprint {
    HybridModelFootprint {
        num_layers: 40,
        hidden_dim: 2048,
        pinned_core_bytes: 6 * GIB,
        pinned_state_bytes: 2 * GIB,
        total_routed_experts: 512,
        bytes_per_expert: 32 * MIB, // 16 GiB total routed experts -> spills cleanly on 24 GB 4090
        ple_cpu_bytes: 2 * GIB,
    }
}

#[test]
fn rtx_4090_24gb_spills_overflow_moe_experts_without_oom() {
    let fp = qwen4_35b_moe_footprint();
    let initial_hot: Vec<(usize, usize)> = (0..16).map(|e| (0, e)).collect();
    let mut session = HybridSpillSession::from_hardware(fp, 24 * GIB, 192 * GIB, &initial_hot)
        .expect("24 GB RTX 4090 + 192 GB RAM must fit via hybrid spill");

    let plan = session.plan().clone();
    assert!(
        session.has_cpu_spill(),
        "35B MoE must spill cold experts on 24 GB VRAM"
    );
    assert!(plan.gpu_hot_experts > 0 && plan.gpu_hot_experts < 512);
    assert_eq!(plan.gpu_hot_experts + plan.cpu_cold_experts, 512);
    assert!(plan.total_gpu_vram_bytes <= plan.usable_vram_bytes);
    assert!(plan.pcie_bytes_per_token <= HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN);

    // Verify 15% headroom was reserved from 24 GiB.
    let expected_headroom = (u128::from(24 * GIB) * 15).div_ceil(100) as u64;
    assert_eq!(plan.usable_vram_bytes, 24 * GIB - expected_headroom);

    // Verify runtime dispatcher routes hot vs cold experts cleanly.
    let (gpu, cpu) = session
        .dispatcher_mut()
        .partition_experts(0, &[(0, 0.6), (500, 0.4)]);
    assert_eq!(gpu, vec![(0, 0.6)]);
    assert_eq!(cpu, vec![(500, 0.4)]);

    let banner = session.stderr_summary();
    assert_eq!(
        banner,
        format!(
            "[apr] hybrid-spill hot_experts={} cold_experts={} vram_mib={} ram_mib={} pcie_b_per_tok={}",
            plan.gpu_hot_experts,
            plan.cpu_cold_experts,
            plan.total_gpu_vram_bytes / MIB,
            plan.total_cpu_ram_bytes / MIB,
            plan.pcie_bytes_per_token
        )
    );
    assert_eq!(plan.gpu_hot_experts, 396);
    assert_eq!(plan.cpu_cold_experts, 116);
    assert_eq!(plan.total_gpu_vram_bytes / MIB, 20864);
    assert_eq!(plan.total_cpu_ram_bytes / MIB, 5760);
    assert_eq!(plan.pcie_bytes_per_token, 327_680);

    // Zero-cold case (kills `>= 0` mutant on `cpu_cold_experts > 0`).
    let mut fits_all = fp;
    fits_all.total_routed_experts = 10;
    let no_spill = HybridSpillSession::from_hardware(fits_all, 24 * GIB, 192 * GIB, &[])
        .expect("10 experts fit completely in 24 GB");
    assert_eq!(no_spill.plan().cpu_cold_experts, 0);
    assert!(!no_spill.has_cpu_spill());

    // Exactly 1 cold expert case (kills `> 1` mutant on `cpu_cold_experts > 0`).
    let mut one_cold = fp;
    one_cold.total_routed_experts = plan.gpu_hot_experts + 1;
    let single_spill = HybridSpillSession::from_hardware(one_cold, 24 * GIB, 192 * GIB, &[])
        .expect("1 cold expert spills cleanly");
    assert_eq!(single_spill.plan().cpu_cold_experts, 1);
    assert!(single_spill.has_cpu_spill());
}

#[test]
fn insufficient_vram_or_ram_fails_closed_with_exit_14() {
    let fp = qwen4_35b_moe_footprint();

    // 4 GiB VRAM cannot even hold 8 GiB pinned core+state -> exit 14.
    let err_vram = HybridSpillSession::from_hardware(fp, 4 * GIB, 192 * GIB, &[])
        .expect_err("4 GiB VRAM must fail closed");
    assert!(
        matches!(err_vram, CliError::BackendUnavailable(_)),
        "got {err_vram:?}"
    );
    assert_eq!(err_vram.exit_code_value(), 14);

    // 1 GiB RAM cannot hold cold experts + 2 GiB PLE -> exit 14.
    let err_ram = HybridSpillSession::from_hardware(fp, 24 * GIB, GIB, &[])
        .expect_err("1 GiB RAM must fail closed");
    assert!(
        matches!(err_ram, CliError::BackendUnavailable(_)),
        "got {err_ram:?}"
    );
    assert_eq!(err_ram.exit_code_value(), 14);
}
