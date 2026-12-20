//! CCG-1.3a2 (#8079): Fused Qwen4 PLE dilated causal conv1d + SiLU + residual PTX kernel.
#[rustfmt::skip]
use crate::{kernels::{gdn::emit_sigmoid_f32, Kernel}, ptx::{builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory}, PtxKernel, PtxReg, PtxType}};

/// Fused PLE dilated causal conv1d + SiLU + residual:
/// `out[t, ci] = hid[t, ci] + gv[t, ci] + silu(sum_j conv_w[ci, j] * ext[t + j*dil, ci])`.
/// Caller contract: `ext_ptr` holds `((k - 1) * dil + seq_len) * ch` f32s with `(k - 1) * dil` causal history rows left-padded before token 0.
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4PleDilatedConv1dKernel { ch: u32, k: u32, dil: u32 }
#[rustfmt::skip]
impl Qwen4PleDilatedConv1dKernel {
    #[doc = "Create the PLE dilated causal conv1d + SiLU + residual kernel."]
    #[must_use] pub const fn new(ch: u32, k: u32, dil: u32) -> Self { assert!(ch != 0, "ch, k, dil must be positive"); assert!(k != 0, "ch, k, dil must be positive"); assert!(dil != 0, "ch, k, dil must be positive"); assert!(ch.checked_mul(k).is_some(), "ch * k overflow"); assert!((k - 1).checked_mul(dil).is_some(), "(k - 1) * dil overflow"); Self { ch, k, dil } }
    #[doc = "Launch grid `(ceil(ch / 256), seq, 1)` for `seq` tokens (`seq <= 65535` CUDA gridDim.y cap)."] #[must_use] pub const fn grid_for(&self, seq: u32) -> (u32, u32, u32) { assert!(seq.wrapping_sub(1) < 65_535, "seq must be in 1..=65535"); (self.ch.div_ceil(256), seq, 1) }
    #[doc = "Launch block `(256, 1, 1)`."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
}
#[rustfmt::skip]
impl Kernel for Qwen4PleDilatedConv1dKernel {
    fn name(&self) -> &str { "qwen4_ple_dilated_conv1d" }
    fn build_ptx(&self) -> PtxKernel {
        let (ch, k, dil) = (self.ch, self.k, self.dil);
        PtxKernel::new(self.name()).param(PtxType::U64, "ext_ptr").param(PtxType::U64, "conv_w_ptr")
            .param(PtxType::U64, "hid_ptr").param(PtxType::U64, "gv_ptr")
            .param(PtxType::U64, "out_ptr").param(PtxType::U32, "seq_len")
            .build(move |ctx| {
                let (cta, t, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::CtaIdY), ctx.special_reg(PtxReg::TidX));
                let base = ctx.mul_u32(cta, 256); let ci = ctx.add_u32_reg(base, tid);
                let (ch_r, seq_r) = (ctx.mov_u32_imm(ch), ctx.load_param_u32("seq_len"));
                let ci_oob = ctx.setp_ge_u32(ci, ch_r); ctx.branch_if(ci_oob, "exit");
                let t_oob = ctx.setp_ge_u32(t, seq_r); ctx.branch_if(t_oob, "exit");
                let (ext_ptr, cw_ptr, hid_ptr, gv_ptr, out_ptr) = (ctx.load_param_u64("ext_ptr"), ctx.load_param_u64("conv_w_ptr"), ctx.load_param_u64("hid_ptr"), ctx.load_param_u64("gv_ptr"), ctx.load_param_u64("out_ptr"));
                let (ci64, t64, w_row, k_r) = (ctx.cvt_u64_u32(ci), ctx.cvt_u64_u32(t), ctx.mul_wide_u32(ci, k), ctx.mov_u32_imm(k));
                let (acc, j) = (ctx.mov_f32_imm(0.0), ctx.mov_u32_imm(0)); ctx.label("tap_loop");
                let jdone = ctx.setp_ge_u32(j, k_r); ctx.branch_if(jdone, "tap_end");
                let j_dil = ctx.mul_wide_u32(j, dil); let src_t = ctx.add_u64(t64, j_dil);
                let ext_row = ctx.mul_u64(src_t, u64::from(ch)); let ext_el = ctx.add_u64(ext_row, ci64);
                let ext_b = ctx.mul_u64(ext_el, 4); let ext_a = ctx.add_u64(ext_ptr, ext_b);
                let j64 = ctx.cvt_u64_u32(j); let w_el = ctx.add_u64(w_row, j64);
                let w_b = ctx.mul_u64(w_el, 4); let w_a = ctx.add_u64(cw_ptr, w_b);
                let (xv, wv) = (ctx.ld_global_f32(ext_a), ctx.ld_global_f32(w_a));
                ctx.fma_f32_inplace(acc, wv, xv); ctx.add_u32_inplace(j, 1); ctx.branch("tap_loop"); ctx.label("tap_end");
                let sig = emit_sigmoid_f32(ctx, acc); let silu = ctx.mul_f32(acc, sig);
                let out_row = ctx.mul_wide_u32_reg(t, ch_r); let out_el = ctx.add_u64(out_row, ci64); let out_b = ctx.mul_u64(out_el, 4);
                let (ha, gva, oa) = (ctx.add_u64(hid_ptr, out_b), ctx.add_u64(gv_ptr, out_b), ctx.add_u64(out_ptr, out_b));
                let (hv, gvv) = (ctx.ld_global_f32(ha), ctx.ld_global_f32(gva));
                let sum = ctx.add_f32(hv, gvv); let res = ctx.add_f32(sum, silu);
                ctx.st_global_f32(oa, res); ctx.label("exit"); ctx.ret();
            })
    }
}
#[cfg(test)]
#[path = "qwen4_ple_dilated_conv1d_tests.rs"]
mod tests;
