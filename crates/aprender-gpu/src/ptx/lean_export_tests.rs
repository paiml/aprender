//! Unit & regression tests for KERNEL-VERIFY-001 Phase 1 PTX -> Lean 4 exporter (#10001).

use super::*;
use crate::ptx::{PtxComparison, PtxControl, PtxKernel, PtxReg, PtxType};

#[test]
fn pilot_1_rmsnorm_lowers_and_emits_sorry_free_lean() {
    let (ir, lean) = pilot_rmsnorm();
    assert_eq!(ir.kernel_name, "rmsnorm");
    assert!(ir.instruction_count > 10);
    assert!(ir.all_barriers_uniform());
    assert!(!lean.contains("sorry"));
    for thm in [
        "theorem no_oob_idx",
        "theorem no_oob_shared",
        "theorem no_data_race",
        "theorem uniform_barriers",
        "theorem quant_block_bounds",
    ] {
        assert!(lean.contains(thm), "missing {thm} in RmsNorm Lean output");
    }
}

#[test]
fn pilot_2_hw_dp4a_q4k_lowers_quant_bounds_and_dp4a_ops() {
    let (ir, lean) = pilot_hw_dp4a_q4k();
    assert!(ir.instruction_count > 20);
    assert!(ir.dp4a_ops > 0, "expected DP4A instructions in HwDp4a Q4_K");
    assert!(ir.all_barriers_uniform());
    assert!(lean.contains("def quantSuperblockElems : Nat := 256"));
    assert!(lean.contains("def quantSuperblockBytes : Nat := 144"));
    assert!(lean.contains("def quantNumBlocks : Nat := 16"));
    assert!(!lean.contains("sorry"));
    assert!(lean.contains("theorem quant_block_bounds"));
}

#[test]
fn pilot_3_flash_attention_lowers_shared_memory_and_barriers() {
    let (ir, lean) = pilot_flash_attention();
    assert!(ir.instruction_count > 20);
    assert!(
        ir.shared_memory_bytes > 0,
        "FlashAttention must declare shared memory"
    );
    assert!(!lean.contains("sorry"));
    assert!(lean.contains("theorem no_oob_shared"));
    assert!(lean.contains("theorem no_data_race"));
}

#[test]
fn lean_export_is_byte_deterministic() {
    let (_, a) = pilot_hw_dp4a_q4k();
    let (_, b) = pilot_hw_dp4a_q4k();
    assert_eq!(a, b);
    if let Ok(dir) = std::env::var("PTX_LEAN_EXPORT_DIR") {
        let base = std::path::Path::new(&dir);
        std::fs::create_dir_all(base).expect("create lean export dir");
        std::fs::write(base.join("PtxRmsNormPilot.lean"), pilot_rmsnorm().1).expect("rmsnorm");
        std::fs::write(base.join("PtxHwDp4aQ4kPilot.lean"), pilot_hw_dp4a_q4k().1)
            .expect("hw_dp4a_q4k");
        std::fs::write(
            base.join("PtxFlashAttentionPilot.lean"),
            pilot_flash_attention().1,
        )
        .expect("flash_attention");
    }
}

#[test]
fn divergent_barrier_after_predicated_exit_is_flagged() {
    let kernel = PtxKernel::new("bad_barrier")
        .param(PtxType::U64, "out")
        .build(|ctx| {
            let tid = ctx.special_reg(PtxReg::TidX);
            let lim = ctx.mov_u32_imm(16);
            let pred = ctx.setp_ge_u32(tid, lim);
            ctx.branch_if(pred, "early_exit");
            ctx.bar_sync(0);
            ctx.label("early_exit");
            ctx.ret();
        });
    let ir = lower_ptx_kernel(
        &kernel,
        PtxLaunchBounds {
            grid_dim: 1,
            block_dim: 32,
            global_elems: 32,
            shared_elem_bytes: 4,
        },
        None,
    );
    assert_eq!(ir.barriers.len(), 1);
    assert!(ir.barriers[0].potentially_divergent);
    assert!(!ir.all_barriers_uniform());
    let lean = emit_lean_module(&ir, "Test.BadBarrier");
    assert!(lean.contains("def allBarriersUniform : Bool := false"));
    assert!(lean.contains("theorem uniform_barriers_flagged"));
}

#[test]
fn cta_uniform_early_exit_keeps_barrier_uniform() {
    let kernel = PtxKernel::new("uniform_barrier")
        .param(PtxType::U64, "out")
        .build(|ctx| {
            let bid = ctx.special_reg(PtxReg::CtaIdX);
            let lim = ctx.mov_u32_imm(16);
            let pred = ctx.setp_ge_u32(bid, lim);
            ctx.branch_if(pred, "cta_exit");
            ctx.bar_sync(0);
            ctx.label("cta_exit");
            ctx.ret();
        });
    let ir = lower_ptx_kernel(
        &kernel,
        PtxLaunchBounds {
            grid_dim: 32,
            block_dim: 32,
            global_elems: 1024,
            shared_elem_bytes: 4,
        },
        None,
    );
    assert_eq!(ir.barriers.len(), 1);
    assert!(!ir.barriers[0].potentially_divergent);
    assert!(ir.all_barriers_uniform());
    let lean = emit_lean_module(&ir, "Test.UniformBarrier");
    assert!(lean.contains("def allBarriersUniform : Bool := true"));
    assert!(lean.contains("theorem uniform_barriers : allBarriersUniform = true := rfl"));
}
