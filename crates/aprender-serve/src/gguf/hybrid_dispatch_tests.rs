//! MHW-HYBRID-03 unit tests: MoE-sparse hybrid layer routing, PCIe accounting & fail-closed guards.

use super::{HybridLayerStats, HybridMoeDispatcher};
use crate::gguf::hybrid_backend::{ExpertResidency, HybridModelFootprint, HybridPlacementPlan};
use crate::gguf::hybrid_executor::execute_cold_expert_swiglu;

fn make_plan(gpu_hot_target: usize) -> HybridPlacementPlan {
    let bytes_per_expert = 1024u64;
    let fp = HybridModelFootprint {
        num_layers: 4,
        hidden_dim: 4,
        pinned_core_bytes: 1024,
        pinned_state_bytes: 1024,
        total_routed_experts: 8,
        bytes_per_expert,
        ple_cpu_bytes: 0,
    };
    let vram = 2048 + (gpu_hot_target as u64) * bytes_per_expert;
    HybridPlacementPlan::build(fp, vram, 0, 1024 * 1024).expect("valid hybrid plan")
}

#[test]
fn mhw_hybrid_03_routes_hot_vs_cold_and_matches_full_cpu_parity() {
    let plan = make_plan(2);
    // Initial hot set truncates to gpu_hot_experts (2) even if 3 supplied
    let mut disp = HybridMoeDispatcher::from_plan(&plan, &[(0, 1), (0, 3), (0, 5)]);
    assert_eq!(disp.gpu_hot_budget(), 2);
    assert_eq!(disp.residency(0, 1), ExpertResidency::GpuHotCache);
    assert_eq!(disp.residency(0, 3), ExpertResidency::GpuHotCache);
    assert_eq!(disp.residency(0, 5), ExpertResidency::CpuInPlace);

    let x = [1.0f32, -0.5, 0.25, 2.0];
    // Distinct per-expert weights so swapping gpu/cpu or dropping an expert breaks parity
    let make_w = |id: usize| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let s = (id as f32 + 1.0) * 0.25;
        (vec![s; 8], vec![s * 0.5; 8], vec![s * 0.75; 8])
    };

    // Case 1: Mixed hot (expert 1) + cold (expert 5) -> 1 GPU hit, 1 CPU hit, 4 * 4 = 16 B PCIe
    let mut gpu_seen = Vec::new();
    let mut cpu_seen = Vec::new();
    let (out, stats) = disp
        .dispatch_layer(
            0,
            &x,
            &[(1, 0.6), (5, 0.4)],
            |id, act| {
                gpu_seen.push(id);
                let (wg, wu, wd) = make_w(id);
                execute_cold_expert_swiglu(act, &wg, &wu, &wd, 4, 2)
            },
            |id, act| {
                cpu_seen.push(id);
                let (wg, wu, wd) = make_w(id);
                execute_cold_expert_swiglu(act, &wg, &wu, &wd, 4, 2)
            },
        )
        .expect("mixed dispatch");
    assert_eq!(gpu_seen, vec![1]);
    assert_eq!(cpu_seen, vec![5]);
    assert_eq!(
        stats,
        HybridLayerStats {
            gpu_expert_hits: 1,
            cpu_expert_hits: 1,
            pcie_bytes: 16,
        }
    );

    // Reference: full CPU execution must match bit-for-bit
    let (g1, u1, d1) = make_w(1);
    let (g5, u5, d5) = make_w(5);
    let r1 = execute_cold_expert_swiglu(&x, &g1, &u1, &d1, 4, 2).expect("ref1");
    let r5 = execute_cold_expert_swiglu(&x, &g5, &u5, &d5, 4, 2).expect("ref5");
    for i in 0..4 {
        assert!((out[i] - (0.6 * r1[i] + 0.4 * r5[i])).abs() < 1e-6);
    }

    // Case 2: All-hot dispatch -> 0 PCIe bytes and CPU executor never called
    let (_hot_out, hot_stats) = disp
        .dispatch_layer(
            0,
            &x,
            &[(1, 0.5), (3, 0.5)],
            |_, act| Ok(act.to_vec()),
            |_, _| Err("cpu must not run when all experts are hot".into()),
        )
        .expect("all-hot dispatch");
    assert_eq!(
        hot_stats,
        HybridLayerStats {
            gpu_expert_hits: 2,
            cpu_expert_hits: 0,
            pcie_bytes: 0,
        }
    );

    // Refresh hot set after recording extra hits on expert 5 -> expert 5 promoted to GPU!
    for _ in 0..5 {
        let _ = disp.partition_experts(0, &[(5, 1.0)]);
    }
    let promoted = disp.refresh_hot_set();
    assert_eq!(promoted, vec![(0, 5), (0, 1)]);
    assert_eq!(disp.residency(0, 5), ExpertResidency::GpuHotCache);
    assert_eq!(disp.residency(0, 3), ExpertResidency::CpuInPlace);
}

#[test]
fn mhw_hybrid_03_fails_closed_on_empty_inputs_executor_err_and_pcie_budget() {
    let plan = make_plan(1);
    let mut disp = HybridMoeDispatcher::from_plan(&plan, &[(0, 0)]);

    // Empty x and empty routed fail closed
    assert!(disp
        .dispatch_layer(0, &[], &[(0, 1.0)], |_, _| Ok(vec![]), |_, _| Ok(vec![]))
        .is_err());
    assert!(disp
        .dispatch_layer(0, &[1.0], &[], |_, _| Ok(vec![1.0]), |_, _| Ok(vec![1.0]))
        .is_err());

    // Zero silent fallback: GPU error propagates immediately
    let gpu_err = disp
        .dispatch_layer(
            0,
            &[1.0, 2.0],
            &[(0, 1.0)],
            |_, _| Err("cuda launch failed".into()),
            |_, act| Ok(act.to_vec()),
        )
        .expect_err("gpu error must fail closed");
    assert!(gpu_err.contains("cuda launch failed"));

    // CPU error propagates immediately
    let cpu_err = disp
        .dispatch_layer(
            0,
            &[1.0, 2.0],
            &[(7, 1.0)],
            |_, act| Ok(act.to_vec()),
            |_, _| Err("cpu cold fault".into()),
        )
        .expect_err("cpu error must fail closed");
    assert!(cpu_err.contains("cpu cold fault"));

    // Exact PCIe ceiling (262144 floats * 4 = 1 MiB) passes; +1 float (1 MiB + 4 B) fails closed
    let max_elems = (HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN / 4) as usize;
    let exact = vec![0.0f32; max_elems];
    let (_out, st) = disp
        .dispatch_layer(
            0,
            &exact,
            &[(7, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec()),
        )
        .expect("exact 1 MiB must pass");
    assert_eq!(st.pcie_bytes, HybridPlacementPlan::MAX_PCIE_BYTES_PER_TOKEN);

    let over = vec![0.0f32; max_elems + 1];
    let pcie_err = disp
        .dispatch_layer(
            0,
            &over,
            &[(7, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec()),
        )
        .expect_err("over 1 MiB must fail closed");
    assert!(pcie_err.contains("1 MiB ceiling"));
}
