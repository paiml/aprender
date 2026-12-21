//! Default-CI PTX structural regression pins for P1a (`FALSIFY-Q4K-ADA-PARITY-001`).
//!
//! Lives in `aprender-explain` (which enables `aprender-gpu/cuda` unconditionally) so
//! default CI (`cargo test --lib`) runs these pure-Rust PTX codegen checks without a GPU:
//! 1. `FusedGateUpSwigluHwDp4aQ4KGemvKernel`: high-block `dmin` low-4-bit extraction
//!    must shift `sc811 >> 4` (not `sc47 >> 6`) for both gate and up weights.
//! 2. `FusedQKVHwDp4aQ4KGemvKernel`: same `sc811 >> 4` invariant for both K and V.
//! 3. `Q8QuantizeKernel`: all 10 `shfl.sync.down` reductions (5 for `max_abs`, 5 for
//!    `sum`) must execute BEFORE the lane-0 branch `@!%p bra exit;`, and the only
//!    earlier exit branch is block-uniform (`%ctaid.x >= num_blocks`).

use trueno_gpu::kernels::{
    FusedGateUpSwigluHwDp4aQ4KGemvKernel, FusedQKVHwDp4aQ4KGemvKernel, Kernel, Q8QuantizeKernel,
};

/// Extracts the destination register of each `ld.global.u32` inside the super-block
/// scale-loading prelude (first 6 loads: `sc03_a, sc47_a, sc811_a, sc03_b, sc47_b, sc811_b`)
/// and verifies that `sc811_a` and `sc811_b` are each shifted right by 4 for `mn_hi_low`,
/// while `sc47_a` and `sc47_b` are each shifted right by 6 exactly once (for `mn_hi_top`).
fn assert_dual_q4k_dmin_hi_extraction(ptx: &str, loop_label: &str, kernel_name: &str) {
    let start = ptx
        .find(loop_label)
        .unwrap_or_else(|| panic!("{kernel_name}: missing {loop_label}"));
    let body = &ptx[start..];

    let mut scale_loads: Vec<&str> = Vec::new();
    for line in body.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("ld.global.u32 ") {
            if let Some(dst) = rest.split(',').next() {
                scale_loads.push(dst.trim());
                if scale_loads.len() == 6 {
                    break;
                }
            }
        }
    }
    assert_eq!(
        scale_loads.len(),
        6,
        "{kernel_name}: expected 6 scale ld.global.u32 loads"
    );

    let (sc03_a, sc47_a, sc811_a, sc03_b, sc47_b, sc811_b) = (
        scale_loads[0],
        scale_loads[1],
        scale_loads[2],
        scale_loads[3],
        scale_loads[4],
        scale_loads[5],
    );

    let count_shr = |reg: &str, shift: u32| -> usize {
        let needle = format!(", {reg}, {shift};");
        body.lines()
            .map(str::trim)
            .filter(|l| {
                (l.starts_with("shr.b32 ") || l.starts_with("shr.u32 ")) && l.ends_with(&needle)
            })
            .count()
    };

    // High-block dmin low 4 bits MUST come from sc811 >> 4 for BOTH matrices.
    assert_eq!(
        count_shr(sc811_a, 4),
        1,
        "{kernel_name}: matrix A sc811 ({sc811_a}) must be shifted right by 4 once"
    );
    assert_eq!(
        count_shr(sc811_b, 4),
        1,
        "{kernel_name}: matrix B sc811 ({sc811_b}) must be shifted right by 4 once"
    );
    // High-block scale/min top 2 bits come from sc03 >> 6 and sc47 >> 6 (once each).
    assert_eq!(
        count_shr(sc03_a, 6),
        1,
        "{kernel_name}: matrix A sc03 ({sc03_a}) must be shifted right by 6 once"
    );
    assert_eq!(
        count_shr(sc47_a, 6),
        1,
        "{kernel_name}: matrix A sc47 ({sc47_a}) must be shifted right by 6 once (not twice)"
    );
    assert_eq!(
        count_shr(sc03_b, 6),
        1,
        "{kernel_name}: matrix B sc03 ({sc03_b}) must be shifted right by 6 once"
    );
    assert_eq!(
        count_shr(sc47_b, 6),
        1,
        "{kernel_name}: matrix B sc47 ({sc47_b}) must be shifted right by 6 once (not twice)"
    );
}

#[test]
fn fused_gate_up_dp4a_extracts_dmin_hi_from_sc811_shr4() {
    let ptx = FusedGateUpSwigluHwDp4aQ4KGemvKernel::new(1536, 4096).emit_ptx();
    assert_dual_q4k_dmin_hi_extraction(&ptx, "fgs_sb_loop:", "fused_gate_up_swiglu_hw_dp4a");
}

#[test]
fn fused_qkv_dp4a_extracts_dmin_hi_from_sc811_shr4() {
    let ptx = FusedQKVHwDp4aQ4KGemvKernel::new(1536, 128, 12, 2).emit_ptx();
    assert_dual_q4k_dmin_hi_extraction(&ptx, "fkv_sb_loop:", "fused_qkv_hw_dp4a");
}

#[test]
fn q8_quantize_runs_all_warp_shuffles_before_lane0_branch() {
    let ptx = Q8QuantizeKernel::new(1536).emit_ptx();
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();

    // Locate the lane-0 guard branch (`@!%p... bra exit;`), distinct from the
    // initial block-uniform OOB guard (`@%p... bra exit;` on `%ctaid.x >= num_blocks`).
    let lane0_branch_idx = lines
        .iter()
        .position(|l| l.starts_with("@!%p") && l.ends_with("bra exit;"))
        .expect("q8_quantize must contain @!%p... bra exit; lane-0 branch");

    // Verify the ONLY branch before lane0_branch_idx is the block-uniform CTA OOB guard.
    let prior_branches: Vec<&&str> = lines[..lane0_branch_idx]
        .iter()
        .filter(|l| l.contains("bra "))
        .collect();
    assert_eq!(
        prior_branches.len(),
        1,
        "only the block-uniform CTA OOB guard may branch before shfl.sync.down"
    );

    let shfl_before = lines[..lane0_branch_idx]
        .iter()
        .filter(|l| l.starts_with("shfl.sync.down."))
        .count();
    let shfl_after = lines[lane0_branch_idx..]
        .iter()
        .filter(|l| l.starts_with("shfl.sync.down."))
        .count();

    assert_eq!(
        shfl_before, 10,
        "q8_quantize must execute all 10 shfl.sync.down ops (5 max_abs + 5 sum) before lane-0 branch"
    );
    assert_eq!(
        shfl_after, 0,
        "q8_quantize must NOT execute shfl.sync.down after lane-0 branch (warp divergence UB)"
    );

    let st_f16_after = lines[lane0_branch_idx..]
        .iter()
        .filter(|l| l.starts_with("st.global.b16 ") || l.starts_with("st.global.u16 "))
        .count();
    assert_eq!(
        st_f16_after, 2,
        "lane 0 must store both f16 scale (d) and sum (s) after the lane-0 branch"
    );
}
