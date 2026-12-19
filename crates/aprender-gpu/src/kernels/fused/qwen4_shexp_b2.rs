//! GB10 Fused B=2 Shared-Expert Gate+Up+SwiGLU & Hyper-Connection Stream Init Kernels (#8079).
//!
//! - `Qwen4SharedExpGateUpSwiglu2Kernel`: fuses `gate_shexp`, `up_shexp`, and SwiGLU across
//!   two tokens `(x0, x1)` in a single launch (`-80` CUDA Graph nodes across 40 layers).
//! - `Qwen4InitStreamsKernel`: replicates 1-token embedding `[h]` into `[c, h]` HC streams.

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::quantize::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

#[rustfmt::skip]
fn emit_q8_block_accum2(
    ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, boff: VirtualReg,
    qs_off_64: VirtualReg, two_64: VirtualReg, c128: VirtualReg,
    x0: [VirtualReg; 4], x1: [VirtualReg; 4], acc0: VirtualReg, acc1: VirtualReg,
) {
    let ba = ctx.add_u64(w_row, boff); let d16 = ctx.ld_global_f16(ba); let d = ctx.cvt_f32_f16(d16);
    let q0 = ctx.add_u64(ba, qs_off_64); let q2 = ctx.add_u64(q0, two_64);
    let p0 = ctx.ld_global_u16(q0); let p1 = ctx.ld_global_u16(q2);
    let p0u = ctx.cvt_u32_u16(p0); let p1u = ctx.cvt_u32_u16(p1);
    let b0a = ctx.add_u32(p0u, 128); let b0 = ctx.and_u32_imm(b0a, 0xFF);
    let b1h = ctx.shr_u32_imm(p0u, 8); let b1a = ctx.add_u32(b1h, 128); let b1 = ctx.and_u32_imm(b1a, 0xFF);
    let b2a = ctx.add_u32(p1u, 128); let b2 = ctx.and_u32_imm(b2a, 0xFF);
    let b3h = ctx.shr_u32_imm(p1u, 8); let b3a = ctx.add_u32(b3h, 128); let b3 = ctx.and_u32_imm(b3a, 0xFF);
    let f0u = ctx.cvt_f32_u32(b0); let f1u = ctx.cvt_f32_u32(b1); let f2u = ctx.cvt_f32_u32(b2); let f3u = ctx.cvt_f32_u32(b3);
    let f0 = ctx.sub_f32(f0u, c128); let f1 = ctx.sub_f32(f1u, c128); let f2 = ctx.sub_f32(f2u, c128); let f3 = ctx.sub_f32(f3u, c128);
    let s0 = ctx.mul_f32(f0, x0[0]); ctx.fma_f32_inplace(s0, f1, x0[1]); ctx.fma_f32_inplace(s0, f2, x0[2]); ctx.fma_f32_inplace(s0, f3, x0[3]);
    ctx.fma_f32_inplace(acc0, s0, d);
    let s1 = ctx.mul_f32(f0, x1[0]); ctx.fma_f32_inplace(s1, f1, x1[1]); ctx.fma_f32_inplace(s1, f2, x1[2]); ctx.fma_f32_inplace(s1, f3, x1[3]);
    ctx.fma_f32_inplace(acc1, s1, d);
}

/// Fused B=2 Q8_0 Shared-Expert Gate+Up+SwiGLU (`out[r] = silu(W_g[r] . x) * (W_u[r] . x)`).
/// Grid: `(n, 1, 1)`, Block: `(32, 1, 1)`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SharedExpGateUpSwiglu2Kernel {
    k: u32,
    n: u32,
}

impl Qwen4SharedExpGateUpSwiglu2Kernel {
    #[must_use]
    pub const fn new(k: u32, n: u32) -> Self {
        assert!(
            k > 0 && k % Q8_0_BLOCK_SIZE == 0,
            "k must be positive multiple of 32"
        );
        assert!(n > 0, "n must be positive");
        assert!(
            (k / Q8_0_BLOCK_SIZE)
                .checked_mul(Q8_0_BLOCK_BYTES)
                .is_some(),
            "row_bytes overflow"
        );
        Self { k, n }
    }
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        (self.n, 1, 1)
    }
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (32, 1, 1)
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4SharedExpGateUpSwiglu2Kernel {
    fn name(&self) -> &str { "qwen4_shexp_gate_up_swiglu2_q8_0" }
    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "wg_ptr").param(PtxType::U64, "wu_ptr")
            .param(PtxType::U64, "x0_ptr").param(PtxType::U64, "x1_ptr")
            .param(PtxType::U64, "o0_ptr").param(PtxType::U64, "o1_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .build(|ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let n_dim = ctx.load_param_u32("n_dim");
                let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
                let k_dim = ctx.load_param_u32("k_dim");
                let wg_ptr = ctx.load_param_u64("wg_ptr"); let wu_ptr = ctx.load_param_u64("wu_ptr");
                let x0_ptr = ctx.load_param_u64("x0_ptr"); let x1_ptr = ctx.load_param_u64("x1_ptr");
                let o0_ptr = ctx.load_param_u64("o0_ptr"); let o1_ptr = ctx.load_param_u64("o1_ptr");
                let num_blocks = ctx.shr_u32_imm(k_dim, 5);
                let blk_b = ctx.mov_u32_imm(Q8_0_BLOCK_BYTES); let row_bytes = ctx.mul_u32_reg(num_blocks, blk_b);
                let row_off = ctx.mul_wide_u32_reg(row, row_bytes);
                let wg_row = ctx.add_u64(wg_ptr, row_off); let wu_row = ctx.add_u64(wu_ptr, row_off);
                let grp = ctx.shr_u32_imm(lane, 3); let sub = ctx.and_u32_imm(lane, 7);
                let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
                let qs_off_64 = ctx.cvt_u64_u32(qs_off); let two_64 = ctx.mov_u64_imm(2);
                let c128 = ctx.mov_f32_imm(128.0);
                let g0 = ctx.mov_f32_imm(0.0); let g1 = ctx.mov_f32_imm(0.0);
                let u0 = ctx.mov_f32_imm(0.0); let u1 = ctx.mov_f32_imm(0.0);
                let blk = ctx.add_u32(grp, 0);
                ctx.label("blk_loop");
                let done = ctx.setp_ge_u32(blk, num_blocks); ctx.branch_if(done, "blk_end");
                let boff = ctx.mul_wide_u32(blk, Q8_0_BLOCK_BYTES);
                let k_base = ctx.shl_u32_imm(blk, 5); let k_idx = ctx.add_u32_reg(k_base, sub4);
                let x_off = ctx.mul_wide_u32(k_idx, 4);
                let x0_a = ctx.add_u64(x0_ptr, x_off); let x1_a = ctx.add_u64(x1_ptr, x_off);
                let x0 = ctx.ld_global_f32_v4(x0_a); let x1 = ctx.ld_global_f32_v4(x1_a);
                emit_q8_block_accum2(ctx, wg_row, boff, qs_off_64, two_64, c128, x0, x1, g0, g1);
                emit_q8_block_accum2(ctx, wu_row, boff, qs_off_64, two_64, c128, x0, x1, u0, u1);
                ctx.add_u32_inplace(blk, 4); ctx.branch("blk_loop");
                ctx.label("blk_end");
                for off in [16u32, 8, 4, 2, 1] {
                    let tg0 = ctx.shfl_down_f32(g0, off, 0xFFFF_FFFF); ctx.add_f32_inplace(g0, tg0);
                    let tg1 = ctx.shfl_down_f32(g1, off, 0xFFFF_FFFF); ctx.add_f32_inplace(g1, tg1);
                    let tu0 = ctx.shfl_down_f32(u0, off, 0xFFFF_FFFF); ctx.add_f32_inplace(u0, tu0);
                    let tu1 = ctx.shfl_down_f32(u1, off, 0xFFFF_FFFF); ctx.add_f32_inplace(u1, tu1);
                }
                let one_u = ctx.mov_u32_imm(1); let is_l0 = ctx.setp_lt_u32(lane, one_u); ctx.branch_if_not(is_l0, "exit");
                let sig0 = emit_sigmoid_f32(ctx, g0); let s0 = ctx.mul_f32(g0, sig0); let r0 = ctx.mul_f32(s0, u0);
                let sig1 = emit_sigmoid_f32(ctx, g1); let s1 = ctx.mul_f32(g1, sig1); let r1 = ctx.mul_f32(s1, u1);
                let y_off = ctx.mul_wide_u32(row, 4);
                let y0_a = ctx.add_u64(o0_ptr, y_off); let y1_a = ctx.add_u64(o1_ptr, y_off);
                ctx.st_global_f32(y0_a, r0); ctx.st_global_f32(y1_a, r1);
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// Replicate 1-token embedding `[h]` into `[c, h]` hyper-connection streams (`c*h` threads).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4InitStreamsKernel {
    c: u32,
    h: u32,
}

impl Qwen4InitStreamsKernel {
    #[must_use]
    pub const fn new(c: u32, h: u32) -> Self {
        assert!(c > 0 && h > 0, "c and h must be positive");
        assert!(c.checked_mul(h).is_some(), "c * h overflow");
        Self { c, h }
    }
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        ((self.c * self.h).div_ceil(256), 1, 1)
    }
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (256, 1, 1)
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4InitStreamsKernel {
    fn name(&self) -> &str { "qwen4_init_streams" }
    fn build_ptx(&self) -> PtxKernel {
        let (c, h) = (self.c, self.h);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "emb_ptr").param(PtxType::U64, "streams_ptr")
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(cta, 256); let idx = ctx.add_u32_reg(base, tid);
                let total = ctx.mov_u32_imm(c * h); let oob = ctx.setp_ge_u32(idx, total); ctx.branch_if(oob, "exit");
                let h_r = ctx.mov_u32_imm(h); let j = ctx.rem_u32_reg(idx, h_r);
                let emb_p = ctx.load_param_u64("emb_ptr"); let st_p = ctx.load_param_u64("streams_ptr");
                let j_off = ctx.mul_wide_u32(j, 4); let i_off = ctx.mul_wide_u32(idx, 4);
                let ea = ctx.add_u64(emb_p, j_off); let sa = ctx.add_u64(st_p, i_off);
                let v = ctx.ld_global_f32(ea); ctx.st_global_f32(sa, v);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_shexp_b2_tests.rs"]
mod tests;
