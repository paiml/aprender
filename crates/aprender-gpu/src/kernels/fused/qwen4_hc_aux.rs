//! Q4-CUDA-08e (#8079): Fused Qwen4 HC auxiliary (PerStreamRmsNorm, HcPostDown, HcStreamMixSum) & SwiGLU PTX kernels.

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PerStreamRmsNormKernel { c: u32, h: u32, eps: f32 }
#[rustfmt::skip]
impl Qwen4PerStreamRmsNormKernel {
    #[must_use] pub const fn new(c: u32, h: u32, eps: f32) -> Self { assert!(c > 0 && h > 0, "c and h must be positive"); assert!(eps >= 0.0, "eps must be non-negative"); assert!(h <= u32::MAX - 255, "h exceeds stride-256 loop bound"); assert!(c.checked_mul(h).is_some(), "c * h overflow"); Self { c, h, eps } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.c, 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
    #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 32 }
}

#[rustfmt::skip]
impl Kernel for Qwen4PerStreamRmsNormKernel {
    fn name(&self) -> &str { "qwen4_per_stream_rms_norm" }
    fn build_ptx(&self) -> PtxKernel {
        let (h, eps) = (self.h, self.eps);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr").param(PtxType::U64, "w_ptr").param(PtxType::U64, "out_ptr")
            .shared_memory(32)
            .build(move |ctx| {
                let s = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let x_ptr = ctx.load_param_u64("x_ptr"); let w_ptr = ctx.load_param_u64("w_ptr"); let out_ptr = ctx.load_param_u64("out_ptr");
                let h_reg = ctx.mov_u32_imm(h); let base_idx = ctx.mul_wide_u32_reg(s, h_reg); let base_bytes = ctx.mul_u64(base_idx, 4);
                let xs = ctx.add_u64(x_ptr, base_bytes); let ws = ctx.add_u64(w_ptr, base_bytes); let os = ctx.add_u64(out_ptr, base_bytes);
                let sum_sq = ctx.mov_f32_imm(0.0); let j = ctx.add_u32(tid, 0);
                ctx.label("sq_loop");
                let done = ctx.setp_ge_u32(j, h_reg); ctx.branch_if(done, "sq_end");
                let j_off = ctx.mul_wide_u32(j, 4); let xa = ctx.add_u64(xs, j_off); let xv = ctx.ld_global_f32(xa);
                ctx.fma_f32_inplace(sum_sq, xv, xv); ctx.add_u32_inplace(j, 256); ctx.branch("sq_loop");
                ctx.label("sq_end");
                for off in [16u32, 8, 4, 2, 1] { let t = ctx.shfl_down_f32(sum_sq, off, 0xFFFF_FFFF); ctx.add_f32_inplace(sum_sq, t); }
                let warp = ctx.shr_u32_imm(tid, 5); let lane = ctx.and_u32_imm(tid, 31); let one = ctx.mov_u32_imm(1);
                let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "skip_smem_st");
                let sm_off = ctx.mul_u32(warp, 4); ctx.st_shared_f32(sm_off, sum_sq);
                ctx.label("skip_smem_st"); ctx.bar_sync(0);
                let eight = ctx.mov_u32_imm(8); let in_8 = ctx.setp_lt_u32(tid, eight); let w_val = ctx.mov_f32_imm(0.0);
                ctx.branch_if_not(in_8, "skip_smem_ld");
                let tid_off = ctx.mul_u32(tid, 4); let ld_v = ctx.ld_shared_f32(tid_off); ctx.mov_f32_reg(w_val, ld_v);
                ctx.label("skip_smem_ld");
                for off in [4u32, 2, 1] { let t = ctx.shfl_down_f32(w_val, off, 0xFFFF_FFFF); ctx.add_f32_inplace(w_val, t); }
                let is_t0 = ctx.setp_lt_u32(tid, one); ctx.branch_if_not(is_t0, "skip_bcast");
                let inv_h = ctx.mov_f32_imm(1.0 / (h as f32)); let eps_r = ctx.mov_f32_imm(eps);
                let mean_sq = ctx.mul_f32(w_val, inv_h); let denom = ctx.add_f32(mean_sq, eps_r); let inv_rms = ctx.rsqrt_f32(denom);
                let z0 = ctx.mov_u32_imm(0); ctx.st_shared_f32(z0, inv_rms);
                ctx.label("skip_bcast"); ctx.bar_sync(0);
                let z0b = ctx.mov_u32_imm(0); let scale = ctx.ld_shared_f32(z0b); let k = ctx.add_u32(tid, 0);
                ctx.label("norm_loop");
                let kdone = ctx.setp_ge_u32(k, h_reg); ctx.branch_if(kdone, "exit");
                let k_off = ctx.mul_wide_u32(k, 4);
                let xa2 = ctx.add_u64(xs, k_off); let wa2 = ctx.add_u64(ws, k_off); let oa2 = ctx.add_u64(os, k_off);
                let xv2 = ctx.ld_global_f32(xa2); let wv2 = ctx.ld_global_f32(wa2);
                let tmp = ctx.mul_f32(xv2, scale); let res = ctx.mul_f32(tmp, wv2); ctx.st_global_f32(oa2, res);
                ctx.add_u32_inplace(k, 256); ctx.branch("norm_loop");
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4HcPostDownKernel { lr: u32, c: u32 }
#[rustfmt::skip]
impl Qwen4HcPostDownKernel {
    #[must_use] pub const fn new(lr: u32, c: u32) -> Self { assert!(lr > 0 && c > 0, "lr and c must be positive"); assert!(lr.checked_add(c).is_some(), "lr + c overflow"); Self { lr, c } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { ((self.lr + self.c).div_ceil(256), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4HcPostDownKernel {
    fn name(&self) -> &str { "qwen4_hc_post_down" }
    fn build_ptx(&self) -> PtxKernel {
        let (lr, c) = (self.lr, self.c);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "di_ptr").param(PtxType::U64, "low_ptr").param(PtxType::U64, "inj_ptr")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, 256); let idx = ctx.add_u32_reg(base, tid);
                let total = ctx.mov_u32_imm(lr + c); let oob = ctx.setp_ge_u32(idx, total); ctx.branch_if(oob, "exit");
                let di_ptr = ctx.load_param_u64("di_ptr"); let low_ptr = ctx.load_param_u64("low_ptr"); let inj_ptr = ctx.load_param_u64("inj_ptr");
                let off = ctx.mul_wide_u32(idx, 4); let da = ctx.add_u64(di_ptr, off); let v = ctx.ld_global_f32(da);
                let inv_c = ctx.mov_f32_imm(1.0 / (c as f32)); let scaled = ctx.mul_f32(v, inv_c);
                let sig = emit_sigmoid_f32(ctx, scaled);
                let lr_r = ctx.mov_u32_imm(lr); let is_low = ctx.setp_lt_u32(idx, lr_r); ctx.branch_if_not(is_low, "is_inj");
                let sv = ctx.mul_f32(scaled, sig); let la = ctx.add_u64(low_ptr, off); ctx.st_global_f32(la, sv); ctx.branch("exit");
                ctx.label("is_inj");
                let two = ctx.mov_f32_imm(2.0); let iv = ctx.mul_f32(two, sig);
                let s_idx = ctx.sub_u32_reg(idx, lr_r); let s_off = ctx.mul_wide_u32(s_idx, 4);
                let ia = ctx.add_u64(inj_ptr, s_off); ctx.st_global_f32(ia, iv);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4HcStreamMixSumKernel { c: u32, h: u32 }
#[rustfmt::skip]
impl Qwen4HcStreamMixSumKernel {
    #[must_use] pub const fn new(c: u32, h: u32) -> Self { assert!(c > 0 && h > 0, "c and h must be positive"); assert!(c.checked_mul(h).is_some(), "c * h overflow"); Self { c, h } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.h.div_ceil(256), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4HcStreamMixSumKernel {
    fn name(&self) -> &str { "qwen4_hc_stream_mix_sum" }
    fn build_ptx(&self) -> PtxKernel {
        let (c, h) = (self.c, self.h);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "mix_ptr").param(PtxType::U64, "xn_ptr").param(PtxType::U64, "out_ptr")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, 256); let j = ctx.add_u32_reg(base, tid);
                let h_r = ctx.mov_u32_imm(h); let oob = ctx.setp_ge_u32(j, h_r); ctx.branch_if(oob, "exit");
                let mix_ptr = ctx.load_param_u64("mix_ptr"); let xn_ptr = ctx.load_param_u64("xn_ptr"); let out_ptr = ctx.load_param_u64("out_ptr");
                let acc = ctx.mov_f32_imm(0.0); let inv_c = ctx.mov_f32_imm(1.0 / (c as f32));
                let s = ctx.mov_u32_imm(0); let c_r = ctx.mov_u32_imm(c);
                ctx.label("s_loop");
                let done = ctx.setp_ge_u32(s, c_r); ctx.branch_if(done, "s_end");
                let sh = ctx.mul_u32_reg(s, h_r); let idx = ctx.add_u32_reg(sh, j); let off = ctx.mul_wide_u32(idx, 4);
                let ma = ctx.add_u64(mix_ptr, off); let xa = ctx.add_u64(xn_ptr, off);
                let mv = ctx.ld_global_f32(ma); let xv = ctx.ld_global_f32(xa);
                let sig = emit_sigmoid_f32(ctx, mv); ctx.fma_f32_inplace(acc, sig, xv);
                ctx.add_u32_inplace(s, 1); ctx.branch("s_loop");
                ctx.label("s_end");
                let res = ctx.mul_f32(acc, inv_c); let j_off = ctx.mul_wide_u32(j, 4);
                let oa = ctx.add_u64(out_ptr, j_off); ctx.st_global_f32(oa, res);
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// Elementwise SwiGLU: `out[i] = silu(g[i]) * u[i]`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SwigluVecKernel { n: u32 }
#[rustfmt::skip]
impl Qwen4SwigluVecKernel {
    #[must_use] pub const fn new(n: u32) -> Self { assert!(n > 0, "n must be positive"); Self { n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n.div_ceil(256), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (256, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4SwigluVecKernel {
    fn name(&self) -> &str { "qwen4_swiglu_vec" }
    fn build_ptx(&self) -> PtxKernel {
        let n = self.n;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "g_ptr").param(PtxType::U64, "u_ptr").param(PtxType::U64, "out_ptr")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, 256); let i = ctx.add_u32_reg(base, tid);
                let n_r = ctx.mov_u32_imm(n); let oob = ctx.setp_ge_u32(i, n_r); ctx.branch_if(oob, "exit");
                let g_ptr = ctx.load_param_u64("g_ptr"); let u_ptr = ctx.load_param_u64("u_ptr"); let o_ptr = ctx.load_param_u64("out_ptr");
                let off = ctx.mul_wide_u32(i, 4);
                let ga = ctx.add_u64(g_ptr, off); let ua = ctx.add_u64(u_ptr, off); let oa = ctx.add_u64(o_ptr, off);
                let gv = ctx.ld_global_f32(ga); let uv = ctx.ld_global_f32(ua);
                let sig = emit_sigmoid_f32(ctx, gv); let s = ctx.mul_f32(gv, sig); let res = ctx.mul_f32(s, uv);
                ctx.st_global_f32(oa, res);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_hc_aux_tests.rs"]
mod tests;
