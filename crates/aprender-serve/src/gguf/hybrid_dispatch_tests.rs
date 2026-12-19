//! MHW-HYBRID-03 unit tests: MoE-sparse hybrid layer routing, PCIe accounting & fail-closed guards.

use super::{HybridLayerStats, HybridMoeDispatcher};
use crate::gguf::hybrid_backend::{ExpertResidency, HybridModelFootprint, HybridPlacementPlan};
use crate::gguf::hybrid_executor::execute_cold_expert_swiglu;

fn make_plan_dims(
    gpu_hot_target: usize,
    num_layers: usize,
    hidden_dim: usize,
) -> HybridPlacementPlan {
    let bytes_per_expert = 1024u64;
    let fp = HybridModelFootprint {
        num_layers,
        hidden_dim,
        pinned_core_bytes: 1024,
        pinned_state_bytes: 1024,
        total_routed_experts: 8,
        bytes_per_expert,
        ple_cpu_bytes: 0,
    };
    let vram = 2048 + (gpu_hot_target as u64) * bytes_per_expert;
    HybridPlacementPlan::build(fp, vram, 0, 1024 * 1024).expect("valid hybrid plan")
}

fn make_plan(gpu_hot_target: usize) -> HybridPlacementPlan {
    make_plan_dims(gpu_hot_target, 4, 4)
}

#[test]
fn mhw_hybrid_03_routes_hot_vs_cold_and_matches_full_cpu_parity() {
    let plan = make_plan(2);
    // Initial hot set truncates to gpu_hot_experts (2) even if 3 supplied
    let mut disp = HybridMoeDispatcher::from_plan(&plan, &[(0, 1), (0, 3), (0, 5)]).expect("disp");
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
    assert_eq!(disp.tracker_count(0, 5), 6);
    let promoted = disp.refresh_hot_set();
    assert_eq!(promoted, vec![(0, 5), (0, 1)]);
    assert_eq!(disp.residency(0, 5), ExpertResidency::GpuHotCache);
    assert_eq!(disp.residency(0, 3), ExpertResidency::CpuInPlace);

    // Layer-1 isolation: expert 5 hot ONLY in layer 1 (kills layer -> 0 across residency/dispatch/tracker)
    let mut disp_l1 = HybridMoeDispatcher::from_plan(&plan, &[(1, 5)]).expect("disp_l1");
    assert_eq!(disp_l1.residency(1, 5), ExpertResidency::GpuHotCache);
    assert_eq!(disp_l1.residency(0, 5), ExpertResidency::CpuInPlace);
    let (_o1, s1) = disp_l1
        .dispatch_layer(
            1,
            &x,
            &[(5, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, _| Err("layer 1 expert 5 must hit GPU".into()),
        )
        .expect("layer 1 hot");
    assert_eq!(
        s1,
        HybridLayerStats {
            gpu_expert_hits: 1,
            cpu_expert_hits: 0,
            pcie_bytes: 0
        }
    );
    assert_eq!(disp_l1.tracker_count(1, 5), 1);
    assert_eq!(disp_l1.tracker_count(0, 5), 0);
    let (_o0, s0) = disp_l1
        .dispatch_layer(
            0,
            &x,
            &[(5, 1.0)],
            |_, _| Err("layer 0 expert 5 must run on CPU".into()),
            |_, a| Ok(a.to_vec()),
        )
        .expect("layer 0 cold");
    assert_eq!(
        s0,
        HybridLayerStats {
            gpu_expert_hits: 0,
            cpu_expert_hits: 1,
            pcie_bytes: 16
        }
    );
    assert_eq!(disp_l1.tracker_count(0, 5), 1);

    // Refresh hot set with layer-1 expert 5 leading -> must preserve layer 1 (kills (0, e) mutant)
    let _ = disp_l1.partition_experts(1, &[(5, 1.0), (5, 1.0)]);
    let mut disp_l1_top1 = HybridMoeDispatcher::from_plan(&make_plan(1), &[]).expect("top1");
    let _ = disp_l1_top1.partition_experts(1, &[(5, 1.0), (5, 1.0)]);
    let _ = disp_l1_top1.partition_experts(0, &[(5, 1.0)]);
    assert_eq!(disp_l1_top1.refresh_hot_set(), vec![(1, 5)]);
    assert_eq!(disp_l1_top1.residency(1, 5), ExpertResidency::GpuHotCache);
    assert_eq!(disp_l1_top1.residency(0, 5), ExpertResidency::CpuInPlace);
}

#[test]
fn mhw_hybrid_03_fails_closed_on_empty_inputs_executor_err_and_pcie_budget() {
    let plan = make_plan_dims(1, 4, 2);
    let mut disp = HybridMoeDispatcher::from_plan(&plan, &[(0, 0)]).expect("disp");

    // Zero num_layers or hidden_dim rejected by both HybridPlacementPlan::build and from_plan
    let mut bad_plan = plan.clone();
    bad_plan.num_layers = 0;
    assert!(HybridMoeDispatcher::from_plan(&bad_plan, &[]).is_err());
    let mut bad_dim = plan.clone();
    bad_dim.hidden_dim = 0;
    assert!(HybridMoeDispatcher::from_plan(&bad_dim, &[]).is_err());
    assert!(HybridPlacementPlan::build(
        HybridModelFootprint {
            num_layers: 0,
            hidden_dim: 4,
            pinned_core_bytes: 1024,
            pinned_state_bytes: 0,
            total_routed_experts: 1,
            bytes_per_expert: 1024,
            ple_cpu_bytes: 0,
        },
        4096,
        0,
        4096,
    )
    .is_err());
    assert!(HybridPlacementPlan::build(
        HybridModelFootprint {
            num_layers: 4,
            hidden_dim: 0,
            pinned_core_bytes: 1024,
            pinned_state_bytes: 0,
            total_routed_experts: 1,
            bytes_per_expert: 1024,
            ple_cpu_bytes: 0,
        },
        4096,
        0,
        4096,
    )
    .is_err());

    // Empty x, mismatched hidden_dim, and empty routed all fail closed without mutating tracker
    assert!(disp
        .dispatch_layer(0, &[], &[(5, 1.0)], |_, _| Ok(vec![]), |_, _| Ok(vec![]))
        .is_err());
    assert!(disp
        .dispatch_layer(
            0,
            &[1.0, 2.0, 3.0],
            &[(5, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec())
        )
        .is_err());
    // Short activation (len 1 < hidden_dim 2) also fails closed without mutating tracker (kills != -> >)
    assert!(disp
        .dispatch_layer(
            0,
            &[1.0],
            &[(5, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec())
        )
        .is_err());
    assert_eq!(disp.tracker_count(0, 5), 0);
    assert!(disp
        .dispatch_layer(
            0,
            &[1.0, 2.0],
            &[],
            |_, _| Ok(vec![1.0, 2.0]),
            |_, _| Ok(vec![1.0, 2.0])
        )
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

    // Per-token PCIe ceiling across 64 layers: 64 * 4096 * 4 = 1 MiB passes;
    // 64 * 4097 * 4 = 1,048,832 B (> 1 MiB) fails closed without mutating tracker!
    let plan_ok = make_plan_dims(1, 64, 4096);
    let mut disp_ok = HybridMoeDispatcher::from_plan(&plan_ok, &[(0, 0)]).expect("disp_ok");
    let exact = vec![0.0f32; 4096];
    let (_out, st) = disp_ok
        .dispatch_layer(
            0,
            &exact,
            &[(7, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec()),
        )
        .expect("64 * 4096 * 4 == exact 1 MiB must pass");
    assert_eq!(st.pcie_bytes, 4096 * 4);

    let mut plan_over = plan_ok.clone();
    plan_over.hidden_dim = 4097;
    let mut disp_over = HybridMoeDispatcher::from_plan(&plan_over, &[(0, 0)]).expect("disp_over");
    let over = vec![0.0f32; 4097];
    let pcie_err = disp_over
        .dispatch_layer(
            0,
            &over,
            &[(7, 1.0)],
            |_, a| Ok(a.to_vec()),
            |_, a| Ok(a.to_vec()),
        )
        .expect_err("64 * 4097 * 4 > 1 MiB must fail closed");
    assert!(pcie_err.contains("1 MiB ceiling"));
    assert_eq!(disp_over.tracker_count(0, 7), 0);
}
