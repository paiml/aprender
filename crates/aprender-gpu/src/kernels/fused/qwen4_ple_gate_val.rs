//! CCG-1.3a1 (#8079): Fused Qwen4 PLE gate-value PTX kernel.

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Fused PLE signed-sqrt sigmoid gate-value: `gv[t, s, d] = sigmoid(signed_sqrt(dot(key, qry) / sqrt(h))) * val[t, d]`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PleGateValKernel { c: u32, h: u32 }
#[rustfmt::skip]
impl Qwen4PleGateValKernel {
    #[doc = "Create the PLE gate-value kernel for `c` HC streams of width `h`."]
    #[must_use] pub const fn new(c: u32, h: u32) -> Self { assert!(c != 0, "c and h must be positive"); assert!(h != 0, "c and h must be positive"); assert!(c <= 0x7FFF_FFFF, "c exceeds CUDA gridDim.x limit"); assert!(h <= u32::MAX - 255, "h exceeds stride-256 loop bound"); assert!(c.checked_mul(h).is_some(), "c * h overflow"); Self { c, h } }
    #[doc = "Launch grid `(c, seq, 1)` for `seq` tokens (`seq <= 65535` CUDA gridDim.y cap)."] #[must_use] pub const fn grid_for(&self, seq: u32) -> (u32, u32, u32) { assert!(seq.wrapping_sub(1) < 65_535, "seq must be in 1..=65535"); (self.c, seq, 1) }
    #[doc = "Launch block `(256, 1, 1)`."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
    #[doc = "Shared memory bytes (8 warp partials)."] #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 32 }
}

#[rustfmt::skip]
fn emit_block_sum_256(ctx: &mut KernelBuilder<'_>, tid: VirtualReg, dot: VirtualReg) -> (VirtualReg, VirtualReg) {
    let shfl_add = |c: &mut KernelBuilder<'_>, v: VirtualReg, off: u32| { let x = c.shfl_down_f32(v, off, 0xFFFF_FFFF); c.add_f32_inplace(v, x); };
    shfl_add(ctx, dot, 16); shfl_add(ctx, dot, 8); shfl_add(ctx, dot, 4); shfl_add(ctx, dot, 2); shfl_add(ctx, dot, 1);
    let (warp, lane, one) = (ctx.shr_u32_imm(tid, 5), ctx.and_u32_imm(tid, 31), ctx.mov_u32_imm(1));
    let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "skip_smem_st");
    let sm_off = ctx.mul_u32(warp, 4); ctx.st_shared_f32(sm_off, dot);
    ctx.label("skip_smem_st"); ctx.bar_sync(0);
    let eight = ctx.mov_u32_imm(8); let in_8 = ctx.setp_lt_u32(tid, eight); let w_val = ctx.mov_f32_imm(0.0);
    ctx.branch_if_not(in_8, "skip_smem_ld");
    let tid_off = ctx.mul_u32(tid, 4); let ld_v = ctx.ld_shared_f32(tid_off); ctx.mov_f32_reg(w_val, ld_v);
    ctx.label("skip_smem_ld");
    shfl_add(ctx, w_val, 4); shfl_add(ctx, w_val, 2); shfl_add(ctx, w_val, 1);
    (w_val, one)
}

#[rustfmt::skip]
impl Kernel for Qwen4PleGateValKernel {
    fn name(&self) -> &str { "qwen4_ple_gate_val" }
    fn build_ptx(&self) -> PtxKernel {
        let (c, h) = (self.c, self.h);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "key_ptr").param(PtxType::U64, "qry_ptr")
            .param(PtxType::U64, "val_ptr").param(PtxType::U64, "gv_out_ptr").param(PtxType::U32, "seq_len")
            .shared_memory(32)
            .build(move |ctx| {
                let (s, t, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::CtaIdY), ctx.special_reg(PtxReg::TidX));
                let (c_r, seq_r) = (ctx.mov_u32_imm(c), ctx.load_param_u32("seq_len"));
                let s_oob = ctx.setp_ge_u32(s, c_r); ctx.branch_if(s_oob, "exit");
                let t_oob = ctx.setp_ge_u32(t, seq_r); ctx.branch_if(t_oob, "exit");
                let (key_ptr, qry_ptr, val_ptr, out_ptr) = (ctx.load_param_u64("key_ptr"), ctx.load_param_u64("qry_ptr"), ctx.load_param_u64("val_ptr"), ctx.load_param_u64("gv_out_ptr"));
                let h_r = ctx.mov_u32_imm(h);
                let tc = ctx.mul_wide_u32_reg(t, c_r); let s64 = ctx.cvt_u64_u32(s); let grp = ctx.add_u64(tc, s64);
                let base_el = ctx.mul_u64(grp, u64::from(h)); let base_b = ctx.mul_u64(base_el, 4);
                let val_el = ctx.mul_wide_u32_reg(t, h_r); let val_b = ctx.mul_u64(val_el, 4);
                let (ks, qs, os, vs) = (ctx.add_u64(key_ptr, base_b), ctx.add_u64(qry_ptr, base_b), ctx.add_u64(out_ptr, base_b), ctx.add_u64(val_ptr, val_b));
                let (dot, j) = (ctx.mov_f32_imm(0.0), ctx.add_u32(tid, 0));
                ctx.label("dot_loop");
                let done = ctx.setp_ge_u32(j, h_r); ctx.branch_if(done, "dot_end");
                let j4 = ctx.mul_wide_u32(j, 4); let (ka, qa) = (ctx.add_u64(ks, j4), ctx.add_u64(qs, j4));
                let (kv, qv) = (ctx.ld_global_f32(ka), ctx.ld_global_f32(qa));
                ctx.fma_f32_inplace(dot, kv, qv); ctx.add_u32_inplace(j, 256); ctx.branch("dot_loop");
                ctx.label("dot_end");
                let (w_val, one) = emit_block_sum_256(ctx, tid, dot);
                let is_t0 = ctx.setp_lt_u32(tid, one); ctx.branch_if_not(is_t0, "skip_bcast");
                let inv_sc = ctx.mov_f32_imm(1.0 / (h as f32).sqrt()); let r = ctx.mul_f32(w_val, inv_sc);
                let abs_r = ctx.abs_f32(r); let eps6 = ctx.mov_f32_imm(1e-6); let clamped = ctx.max_f32(abs_r, eps6);
                let sq = ctx.sqrt_f32(clamped); let nsq = ctx.neg_f32(sq); let zf = ctx.mov_f32_imm(0.0);
                let is_neg = ctx.setp_lt_f32(r, zf); let ssq = ctx.selp_f32(is_neg, nsq, sq);
                let is_z = ctx.setp_eq_f32(r, zf); let arg = ctx.selp_f32(is_z, zf, ssq);
                let g = emit_sigmoid_f32(ctx, arg); let z0 = ctx.mov_u32_imm(0); ctx.st_shared_f32(z0, g);
                ctx.label("skip_bcast"); ctx.bar_sync(0);
                let z0b = ctx.mov_u32_imm(0); let gate = ctx.ld_shared_f32(z0b); let d = ctx.add_u32(tid, 0);
                ctx.label("scale_loop");
                let ddone = ctx.setp_ge_u32(d, h_r); ctx.branch_if(ddone, "exit");
                let d4 = ctx.mul_wide_u32(d, 4); let (va, oa) = (ctx.add_u64(vs, d4), ctx.add_u64(os, d4));
                let vv = ctx.ld_global_f32(va); let res = ctx.mul_f32(gate, vv); ctx.st_global_f32(oa, res);
                ctx.add_u32_inplace(d, 256); ctx.branch("scale_loop");
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_ple_gate_val_tests.rs"]
mod tests;
