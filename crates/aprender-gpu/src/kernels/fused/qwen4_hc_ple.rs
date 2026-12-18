//! Q4-CUDA-06a (#8079): Fused Qwen4 Hyper-Connection (HC) down/inject + up-mix +
//! combine/PLE residual PTX kernels (fixed-grid, CUDA-Graph compatible, zero host readback).

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

const THREADS_1D: u32 = 256;

/// Fused HC `down_inject @ xn` with `/count` + SiLU (`low[0..lowrank]`) and `2*sigmoid` (`inject[0..count]`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4HcDownInjectKernel {
    #[doc = "Number of HC streams (2 for Qwen4-35B-A3B)."] pub count: u32,
    #[doc = "Per-stream hidden width (2048 for Qwen4-35B-A3B)."] pub hidden: u32,
    #[doc = "HC bottleneck lowrank width."] pub lowrank: u32,
}
#[rustfmt::skip]
impl Qwen4HcDownInjectKernel {
    #[doc = "Create the fused HC down+inject kernel."]
    #[must_use] pub const fn new(count: u32, hidden: u32, lowrank: u32) -> Self {
        assert!(count > 0 && hidden > 0 && lowrank > 0, "HC dims must be positive");
        let ch = match count.checked_mul(hidden) { Some(v) => v, None => panic!("ch overflow") };
        let rows = match lowrank.checked_add(count) { Some(v) => v, None => panic!("rows overflow") };
        assert!(rows.checked_mul(ch).is_some(), "down_inject matrix overflow");
        Self { count, hidden, lowrank }
    }
    #[doc = "Fixed launch grid (lowrank + count, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.lowrank + self.count, 1, 1) }
    #[doc = "Launch block (32, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

/// Fused HC `up @ low` + sigmoid gate + stream-averaged mix (`mixed[j] = sum_c sigmoid(dot(up[c,j], low)) * xn[c,j] / count`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4HcUpMixKernel {
    #[doc = "Number of HC streams."] pub count: u32,
    #[doc = "Per-stream hidden width."] pub hidden: u32,
    #[doc = "HC bottleneck lowrank width."] pub lowrank: u32,
}
#[rustfmt::skip]
impl Qwen4HcUpMixKernel {
    #[doc = "Create the fused HC up-mix kernel."]
    #[must_use] pub const fn new(count: u32, hidden: u32, lowrank: u32) -> Self {
        assert!(count > 0 && hidden > 0 && lowrank > 0, "HC dims must be positive");
        let ch = match count.checked_mul(hidden) { Some(v) => v, None => panic!("ch overflow") };
        assert!(ch.checked_mul(lowrank).is_some(), "up matrix overflow");
        Self { count, hidden, lowrank }
    }
    #[doc = "Fixed launch grid (ceil(hidden / 256), 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.hidden.div_ceil(THREADS_1D), 1, 1) }
    #[doc = "Launch block (256, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (THREADS_1D, 1, 1) }
}

/// Fused HC combine + optional PLE residual addition: `x_out[c,j] = x_in[c,j] + block_out[j]*inject[c] (+ ple_res[c,j] if ple_flag != 0)`.
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4HcCombinePleKernel {
    #[doc = "Number of HC streams."] pub count: u32,
    #[doc = "Per-stream hidden width."] pub hidden: u32,
}
#[rustfmt::skip]
impl Qwen4HcCombinePleKernel {
    #[doc = "Create the fused HC combine + PLE residual kernel."]
    #[must_use] pub const fn new(count: u32, hidden: u32) -> Self {
        assert!(count > 0 && hidden > 0, "HC dims must be positive");
        assert!(count.checked_mul(hidden).is_some(), "ch overflow");
        Self { count, hidden }
    }
    #[doc = "Fixed launch grid (ceil(count * hidden / 256), 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { ((self.count * self.hidden).div_ceil(THREADS_1D), 1, 1) }
    #[doc = "Launch block (256, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (THREADS_1D, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4HcDownInjectKernel {
    fn name(&self) -> &str { "qwen4_hc_down_inject" }
    fn build_ptx(&self) -> PtxKernel {
        let (count, ch, lowrank, total_rows) = (self.count, self.count * self.hidden, self.lowrank, self.lowrank + self.count);
        let inv_count = 1.0_f32 / (count as f32);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "xn_ptr").param(PtxType::U64, "down_inject_ptr")
            .param(PtxType::U64, "low_out_ptr").param(PtxType::U64, "inject_out_ptr")
            .build(move |ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let tr_r = ctx.mov_u32_imm(total_rows); let oob = ctx.setp_ge_u32(row, tr_r); ctx.branch_if(oob, "exit");
                let xn_ptr = ctx.load_param_u64("xn_ptr"); let w_ptr = ctx.load_param_u64("down_inject_ptr");
                let row_el = ctx.mul_u32(row, ch); let row_off = ctx.mul_wide_u32(row_el, 4); let w_row = ctx.add_u64(w_ptr, row_off);
                let acc = ctx.mov_f32_imm(0.0); let ch_r = ctx.mov_u32_imm(ch); let k = ctx.mov_u32_imm(0);
                ctx.add_u32_reg_inplace(k, lane);
                ctx.label("dot_loop");
                let done = ctx.setp_ge_u32(k, ch_r); ctx.branch_if(done, "dot_done");
                let k4 = ctx.mul_wide_u32(k, 4); let xa = ctx.add_u64(xn_ptr, k4); let wa = ctx.add_u64(w_row, k4);
                let xv = ctx.ld_global_f32(xa); let wv = ctx.ld_global_f32(wa);
                ctx.fma_f32_inplace(acc, wv, xv);
                ctx.add_u32_inplace(k, 32); ctx.branch("dot_loop");
                ctx.label("dot_done");
                let mut sum = acc;
                for off in [16, 8, 4, 2, 1] { let other = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, other); }
                let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let inv_c = ctx.mov_f32_imm(inv_count); let scaled = ctx.mul_f32(sum, inv_c);
                let sig = emit_sigmoid_f32(ctx, scaled);
                let lr_r = ctx.mov_u32_imm(lowrank); let is_inj = ctx.setp_ge_u32(row, lr_r); ctx.branch_if(is_inj, "store_inj");
                let silu = ctx.mul_f32(scaled, sig);
                let low_ptr = ctx.load_param_u64("low_out_ptr"); let r4 = ctx.mul_wide_u32(row, 4); let la = ctx.add_u64(low_ptr, r4);
                ctx.st_global_f32(la, silu); ctx.branch("exit");
                ctx.label("store_inj");
                let two = ctx.mov_f32_imm(2.0); let inj_v = ctx.mul_f32(two, sig);
                let c_idx = ctx.sub_u32_reg(row, lr_r); let c4 = ctx.mul_wide_u32(c_idx, 4);
                let inj_ptr = ctx.load_param_u64("inject_out_ptr"); let ia = ctx.add_u64(inj_ptr, c4);
                ctx.st_global_f32(ia, inj_v);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4HcUpMixKernel {
    fn name(&self) -> &str { "qwen4_hc_up_mix" }
    fn build_ptx(&self) -> PtxKernel {
        let (count, hidden, lowrank) = (self.count, self.hidden, self.lowrank);
        let inv_count = 1.0_f32 / (count as f32);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "xn_ptr").param(PtxType::U64, "up_ptr")
            .param(PtxType::U64, "low_ptr").param(PtxType::U64, "mixed_out_ptr")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, THREADS_1D); let j = ctx.add_u32_reg(base, tid);
                let h_r = ctx.mov_u32_imm(hidden); let oob = ctx.setp_ge_u32(j, h_r); ctx.branch_if(oob, "exit");
                let xn_ptr = ctx.load_param_u64("xn_ptr"); let up_ptr = ctx.load_param_u64("up_ptr");
                let low_ptr = ctx.load_param_u64("low_ptr"); let out_ptr = ctx.load_param_u64("mixed_out_ptr");
                let mix = ctx.mov_f32_imm(0.0); let c = ctx.mov_u32_imm(0);
                let cnt_r = ctx.mov_u32_imm(count); let lr_r = ctx.mov_u32_imm(lowrank);
                ctx.label("c_loop");
                let c_done = ctx.setp_ge_u32(c, cnt_r); ctx.branch_if(c_done, "c_done");
                let ch_off = ctx.mul_u32(c, hidden); let row = ctx.add_u32_reg(ch_off, j);
                let up_el = ctx.mul_u32(row, lowrank); let up_off = ctx.mul_wide_u32(up_el, 4); let up_row = ctx.add_u64(up_ptr, up_off);
                let dot = ctx.mov_f32_imm(0.0); let r = ctx.mov_u32_imm(0);
                ctx.label("r_loop");
                let r_done = ctx.setp_ge_u32(r, lr_r); ctx.branch_if(r_done, "r_done");
                let r4 = ctx.mul_wide_u32(r, 4); let ua = ctx.add_u64(up_row, r4); let la = ctx.add_u64(low_ptr, r4);
                let uv = ctx.ld_global_f32(ua); let lv = ctx.ld_global_f32(la);
                ctx.fma_f32_inplace(dot, uv, lv);
                ctx.add_u32_inplace(r, 1); ctx.branch("r_loop");
                ctx.label("r_done");
                let gate = emit_sigmoid_f32(ctx, dot);
                let x4 = ctx.mul_wide_u32(row, 4); let xa = ctx.add_u64(xn_ptr, x4); let xv = ctx.ld_global_f32(xa);
                ctx.fma_f32_inplace(mix, gate, xv);
                ctx.add_u32_inplace(c, 1); ctx.branch("c_loop");
                ctx.label("c_done");
                let inv_c = ctx.mov_f32_imm(inv_count); let out_v = ctx.mul_f32(mix, inv_c);
                let j4 = ctx.mul_wide_u32(j, 4); let oa = ctx.add_u64(out_ptr, j4);
                ctx.st_global_f32(oa, out_v);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4HcCombinePleKernel {
    fn name(&self) -> &str { "qwen4_hc_combine_ple" }
    fn build_ptx(&self) -> PtxKernel {
        let (hidden, ch) = (self.hidden, self.count * self.hidden);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_in_ptr").param(PtxType::U64, "block_out_ptr")
            .param(PtxType::U64, "inject_ptr").param(PtxType::U64, "ple_res_ptr")
            .param(PtxType::U64, "x_out_ptr").param(PtxType::U32, "ple_flag")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, THREADS_1D); let idx = ctx.add_u32_reg(base, tid);
                let ch_r = ctx.mov_u32_imm(ch); let oob = ctx.setp_ge_u32(idx, ch_r); ctx.branch_if(oob, "exit");
                let c = ctx.div_u32(idx, hidden); let j = ctx.rem_u32(idx, hidden);
                let i4 = ctx.mul_wide_u32(idx, 4); let j4 = ctx.mul_wide_u32(j, 4); let c4 = ctx.mul_wide_u32(c, 4);
                let x_in_ptr = ctx.load_param_u64("x_in_ptr"); let b_ptr = ctx.load_param_u64("block_out_ptr");
                let inj_ptr = ctx.load_param_u64("inject_ptr"); let out_ptr = ctx.load_param_u64("x_out_ptr");
                let xa = ctx.add_u64(x_in_ptr, i4); let ba = ctx.add_u64(b_ptr, j4); let ia = ctx.add_u64(inj_ptr, c4);
                let xv = ctx.ld_global_f32(xa); let bv = ctx.ld_global_f32(ba); let iv = ctx.ld_global_f32(ia);
                let oa = ctx.add_u64(out_ptr, i4);
                let val = ctx.fma_f32(bv, iv, xv);
                let pf = ctx.load_param_u32("ple_flag"); let z0 = ctx.mov_u32_imm(0);
                let no_ple = ctx.setp_eq_u32(pf, z0); ctx.branch_if(no_ple, "store_no_ple");
                let ple_ptr = ctx.load_param_u64("ple_res_ptr"); let pa = ctx.add_u64(ple_ptr, i4);
                let pv = ctx.ld_global_f32(pa); let val_ple = ctx.add_f32(val, pv);
                ctx.st_global_f32(oa, val_ple); ctx.branch("exit");
                ctx.label("store_no_ple");
                ctx.st_global_f32(oa, val);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_hc_ple_tests.rs"]
mod tests;
