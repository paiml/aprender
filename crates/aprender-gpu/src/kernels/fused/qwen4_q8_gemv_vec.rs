//! Q4-CUDA-08a (#8079): Vectorized 4-blocks-per-warp `u16`-pair + `v4.f32` Q8_0 GEMV PTX kernels
//! for NVIDIA GB10 (`sm_121a`): `B=1` (`190 GB/s`) and `B=2` weight-reusing MTP verification (`194 GB/s`).

use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

const Q8_0_BLK_SZ: u32 = 32;
const Q8_0_BLK_BYTES: u32 = 34;
const MAX_K_FOR_U32_ROW_BYTES: u32 = (u32::MAX / Q8_0_BLK_BYTES) * Q8_0_BLK_SZ;

#[rustfmt::skip]
const fn check_q8_dims(k: u32, n: u32) {
    assert!(k > 0 && k % Q8_0_BLK_SZ == 0, "k must be a positive multiple of 32");
    assert!(k <= MAX_K_FOR_U32_ROW_BYTES, "k row_bytes overflows u32");
    assert!(n > 0, "n must be positive");
}

/// Vectorized 4-blocks-per-warp `B=1` Q8_0 GEMV (`y = W @ x`), 4 warps/CTA (128 threads, 4 rows/CTA).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Q8_0Gemv1Kernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4Q8_0Gemv1Kernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { check_q8_dims(k, n); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n.div_ceil(4), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
}

/// Weight-reusing `B=2` Q8_0 GEMV (`y0 = W @ x0`, `y1 = W @ x1`), 4 warps/CTA (reads each Q8_0 block once!).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Q8_0Gemv2Kernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4Q8_0Gemv2Kernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { check_q8_dims(k, n); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n.div_ceil(4), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
}

/// Small-N / long-K `B=2` weight-reusing Q8_0 GEMV (1 warp/CTA, `grid = (n, 1, 1)`).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Q8_0Gemv2SmallNKernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4Q8_0Gemv2SmallNKernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { check_q8_dims(k, n); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n, 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

#[rustfmt::skip]
fn unpack_4_i8_from_u16_pair(ctx: &mut KernelBuilder<'_>, baddr: VirtualReg, qs_off_64: VirtualReg, two_64: VirtualReg, c128: VirtualReg) -> [VirtualReg; 4] {
    let qa0 = ctx.add_u64(baddr, qs_off_64); let qa2 = ctx.add_u64(qa0, two_64);
    let p0 = ctx.ld_global_u16(qa0); let p1 = ctx.ld_global_u16(qa2);
    let p0u = ctx.cvt_u32_u16(p0); let p1u = ctx.cvt_u32_u16(p1);
    let b0 = ctx.add_u32(p0u, 128); let b0x = ctx.and_u32_imm(b0, 0xFF);
    let b1h = ctx.shr_u32_imm(p0u, 8); let b1 = ctx.add_u32(b1h, 128); let b1x = ctx.and_u32_imm(b1, 0xFF);
    let b2 = ctx.add_u32(p1u, 128); let b2x = ctx.and_u32_imm(b2, 0xFF);
    let b3h = ctx.shr_u32_imm(p1u, 8); let b3 = ctx.add_u32(b3h, 128); let b3x = ctx.and_u32_imm(b3, 0xFF);
    let f0u = ctx.cvt_f32_u32(b0x); let f1u = ctx.cvt_f32_u32(b1x);
    let f2u = ctx.cvt_f32_u32(b2x); let f3u = ctx.cvt_f32_u32(b3x);
    [ctx.sub_f32(f0u, c128), ctx.sub_f32(f1u, c128), ctx.sub_f32(f2u, c128), ctx.sub_f32(f3u, c128)]
}

#[rustfmt::skip]
fn emit_q8_vec_body(ctx: &mut KernelBuilder<'_>, batch2: bool, four_warp: bool) {
    let cta_x = ctx.special_reg(PtxReg::CtaIdX);
    let tid = ctx.special_reg(PtxReg::TidX);
    let (row, lane) = if four_warp {
        let warp = ctx.shr_u32_imm(tid, 5); let l = ctx.and_u32_imm(tid, 31);
        let rb = ctx.shl_u32_imm(cta_x, 2); (ctx.add_u32_reg(rb, warp), l)
    } else { (cta_x, tid) };
    let n_dim = ctx.load_param_u32("n_dim");
    let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
    let k_dim = ctx.load_param_u32("k_dim");
    let w_ptr = ctx.load_param_u64("w_ptr");
    let x0_ptr = ctx.load_param_u64("x0_ptr");
    let y0_ptr = ctx.load_param_u64("y0_ptr");
    let x1_ptr = if batch2 { Some(ctx.load_param_u64("x1_ptr")) } else { None };
    let y1_ptr = if batch2 { Some(ctx.load_param_u64("y1_ptr")) } else { None };
    let num_blocks = ctx.shr_u32_imm(k_dim, 5);
    let blk_b = ctx.mov_u32_imm(Q8_0_BLK_BYTES);
    let row_bytes = ctx.mul_u32_reg(num_blocks, blk_b);
    let row_off = ctx.mul_wide_u32_reg(row, row_bytes);
    let w_row = ctx.add_u64(w_ptr, row_off);
    let grp = ctx.shr_u32_imm(lane, 3); let sub = ctx.and_u32_imm(lane, 7);
    let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
    let qs_off_64 = ctx.cvt_u64_u32(qs_off); let two_64 = ctx.mov_u64_imm(2);
    let c128 = ctx.mov_f32_imm(128.0);
    let acc0 = ctx.mov_f32_imm(0.0);
    let acc1 = if batch2 { Some(ctx.mov_f32_imm(0.0)) } else { None };
    let blk = ctx.add_u32(grp, 0);
    ctx.label("blk_loop");
    let done = ctx.setp_ge_u32(blk, num_blocks); ctx.branch_if(done, "blk_end");
    let boff = ctx.mul_wide_u32(blk, Q8_0_BLK_BYTES); let baddr = ctx.add_u64(w_row, boff);
    let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
    let [f0, f1, f2, f3] = unpack_4_i8_from_u16_pair(ctx, baddr, qs_off_64, two_64, c128);
    let k_base = ctx.shl_u32_imm(blk, 5); let k_idx = ctx.add_u32_reg(k_base, sub4);
    let x_off = ctx.mul_wide_u32(k_idx, 4);
    let x0_a = ctx.add_u64(x0_ptr, x_off);
    let [x0_0, x0_1, x0_2, x0_3] = ctx.ld_global_f32_v4(x0_a);
    let s0 = ctx.mul_f32(f0, x0_0);
    ctx.fma_f32_inplace(s0, f1, x0_1); ctx.fma_f32_inplace(s0, f2, x0_2); ctx.fma_f32_inplace(s0, f3, x0_3);
    ctx.fma_f32_inplace(acc0, s0, d);
    if let (Some(x1p), Some(a1)) = (x1_ptr, acc1) {
        let x1_a = ctx.add_u64(x1p, x_off);
        let [x1_0, x1_1, x1_2, x1_3] = ctx.ld_global_f32_v4(x1_a);
        let s1 = ctx.mul_f32(f0, x1_0);
        ctx.fma_f32_inplace(s1, f1, x1_1); ctx.fma_f32_inplace(s1, f2, x1_2); ctx.fma_f32_inplace(s1, f3, x1_3);
        ctx.fma_f32_inplace(a1, s1, d);
    }
    ctx.add_u32_inplace(blk, 4); ctx.branch("blk_loop");
    ctx.label("blk_end");
    for off in [16u32, 8, 4, 2, 1] {
        let t0 = ctx.shfl_down_f32(acc0, off, 0xFFFF_FFFF); ctx.add_f32_inplace(acc0, t0);
        if let Some(a1) = acc1 { let t1 = ctx.shfl_down_f32(a1, off, 0xFFFF_FFFF); ctx.add_f32_inplace(a1, t1); }
    }
    let one = ctx.mov_u32_imm(1); let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "exit");
    let y_off = ctx.mul_wide_u32(row, 4);
    let y0_a = ctx.add_u64(y0_ptr, y_off); ctx.st_global_f32(y0_a, acc0);
    if let (Some(y1p), Some(a1)) = (y1_ptr, acc1) { let y1_a = ctx.add_u64(y1p, y_off); ctx.st_global_f32(y1_a, a1); }
    ctx.label("exit"); ctx.ret();
}

#[rustfmt::skip]
fn build_q8_vec_ptx(name: &str, batch2: bool, four_warp: bool) -> PtxKernel {
    let mut b = PtxKernel::new(name).param(PtxType::U64, "w_ptr").param(PtxType::U64, "x0_ptr");
    if batch2 { b = b.param(PtxType::U64, "x1_ptr"); }
    b = b.param(PtxType::U64, "y0_ptr");
    if batch2 { b = b.param(PtxType::U64, "y1_ptr"); }
    b.param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim").build(move |ctx| emit_q8_vec_body(ctx, batch2, four_warp))
}

impl Kernel for Qwen4Q8_0Gemv1Kernel {
    fn name(&self) -> &str {
        "qwen4_q8_0_gemv1_4warp"
    }
    fn build_ptx(&self) -> PtxKernel {
        build_q8_vec_ptx(self.name(), false, true)
    }
}
impl Kernel for Qwen4Q8_0Gemv2Kernel {
    fn name(&self) -> &str {
        "qwen4_q8_0_gemv2_4warp"
    }
    fn build_ptx(&self) -> PtxKernel {
        build_q8_vec_ptx(self.name(), true, true)
    }
}
impl Kernel for Qwen4Q8_0Gemv2SmallNKernel {
    fn name(&self) -> &str {
        "qwen4_q8_0_gemv2_1warp"
    }
    fn build_ptx(&self) -> PtxKernel {
        build_q8_vec_ptx(self.name(), true, false)
    }
}

#[cfg(test)]
#[path = "qwen4_q8_gemv_vec_tests.rs"]
mod tests;
