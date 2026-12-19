//! Q4-CUDA-09a (#8079): 4-warp K-split small-N B=2 Q8_0 GEMV (2.16x faster on GB10 `hc_down_inject`
//! N=260, K=8192) + weight-reusing B=4 Q8_0 GEMV (`193.3 GB/s`, 2.05x tok/s per pass for K=3 MTP).

use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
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

/// 4-warp K-split `B=2` Q8_0 GEMV: 128 threads (4 warps) cooperate on ONE row across K,
/// reducing 4 warp partial sums in 32 bytes of shared memory (`grid = (n, 1, 1)`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4Q8_0Gemv2Ksplit4Kernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4Q8_0Gemv2Ksplit4Kernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { check_q8_dims(k, n); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n, 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
    #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 32 }
}

/// Weight-reusing `B=4` Q8_0 GEMV (`y0..y3 = W @ x0..x3`), 4 warps/CTA (reads each Q8_0 block once!).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4Q8_0Gemv4Kernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4Q8_0Gemv4Kernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { check_q8_dims(k, n); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n.div_ceil(4), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
}

#[rustfmt::skip]
fn unpack_4_i8(ctx: &mut KernelBuilder<'_>, baddr: VirtualReg, qs_off_64: VirtualReg, two_64: VirtualReg, c128: VirtualReg) -> [VirtualReg; 4] {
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
fn fma_vec4(ctx: &mut KernelBuilder<'_>, xp: VirtualReg, x_off: VirtualReg, f: [VirtualReg; 4], d: VirtualReg, acc: VirtualReg) {
    let xa = ctx.add_u64(xp, x_off);
    let [x0, x1, x2, x3] = ctx.ld_global_f32_v4(xa);
    let s = ctx.mul_f32(f[0], x0);
    ctx.fma_f32_inplace(s, f[1], x1); ctx.fma_f32_inplace(s, f[2], x2); ctx.fma_f32_inplace(s, f[3], x3);
    ctx.fma_f32_inplace(acc, s, d);
}

#[rustfmt::skip]
impl Kernel for Qwen4Q8_0Gemv2Ksplit4Kernel {
    fn name(&self) -> &str { "qwen4_q8_0_gemv2_ksplit4" }
    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "w_ptr").param(PtxType::U64, "x0_ptr").param(PtxType::U64, "x1_ptr")
            .param(PtxType::U64, "y0_ptr").param(PtxType::U64, "y1_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .shared_memory(32)
            .build(|ctx| {
                let (row, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::TidX));
                let (warp, lane) = (ctx.shr_u32_imm(tid, 5), ctx.and_u32_imm(tid, 31));
                let n_dim = ctx.load_param_u32("n_dim");
                let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
                let k_dim = ctx.load_param_u32("k_dim");
                let (w_ptr, x0_ptr, x1_ptr) = (ctx.load_param_u64("w_ptr"), ctx.load_param_u64("x0_ptr"), ctx.load_param_u64("x1_ptr"));
                let (y0_ptr, y1_ptr) = (ctx.load_param_u64("y0_ptr"), ctx.load_param_u64("y1_ptr"));
                let num_blocks = ctx.shr_u32_imm(k_dim, 5);
                let blk_b = ctx.mov_u32_imm(Q8_0_BLK_BYTES);
                let row_bytes = ctx.mul_u32_reg(num_blocks, blk_b);
                let row_off = ctx.mul_wide_u32_reg(row, row_bytes);
                let w_row = ctx.add_u64(w_ptr, row_off);
                let (grp, sub) = (ctx.shr_u32_imm(tid, 3), ctx.and_u32_imm(tid, 7));
                let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
                let (qs_off_64, two_64, c128) = (ctx.cvt_u64_u32(qs_off), ctx.mov_u64_imm(2), ctx.mov_f32_imm(128.0));
                let (acc0, acc1, blk) = (ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.add_u32(grp, 0));
                ctx.label("blk_loop");
                let done = ctx.setp_ge_u32(blk, num_blocks); ctx.branch_if(done, "blk_end");
                let boff = ctx.mul_wide_u32(blk, Q8_0_BLK_BYTES); let baddr = ctx.add_u64(w_row, boff);
                let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
                let f = unpack_4_i8(ctx, baddr, qs_off_64, two_64, c128);
                let k_base = ctx.shl_u32_imm(blk, 5); let k_idx = ctx.add_u32_reg(k_base, sub4);
                let x_off = ctx.mul_wide_u32(k_idx, 4);
                fma_vec4(ctx, x0_ptr, x_off, f, d, acc0); fma_vec4(ctx, x1_ptr, x_off, f, d, acc1);
                ctx.add_u32_inplace(blk, 16); ctx.branch("blk_loop");
                ctx.label("blk_end");
                for off in [16u32, 8, 4, 2, 1] {
                    let t0 = ctx.shfl_down_f32(acc0, off, 0xFFFF_FFFF); ctx.add_f32_inplace(acc0, t0);
                    let t1 = ctx.shfl_down_f32(acc1, off, 0xFFFF_FFFF); ctx.add_f32_inplace(acc1, t1);
                }
                let one = ctx.mov_u32_imm(1);
                let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "after_smem_st");
                let sm0 = ctx.shl_u32_imm(warp, 2); let sm1 = ctx.add_u32(sm0, 16);
                ctx.st_shared_f32(sm0, acc0); ctx.st_shared_f32(sm1, acc1);
                ctx.label("after_smem_st");
                ctx.bar_sync(0);
                let is_t0 = ctx.setp_lt_u32(tid, one); ctx.branch_if_not(is_t0, "exit");
                let a0 = ctx.mov_u32_imm(0); let mut sum0 = ctx.ld_shared_f32(a0);
                let a1 = ctx.mov_u32_imm(16); let mut sum1 = ctx.ld_shared_f32(a1);
                for w in 1u32..4 {
                    let aw0 = ctx.mov_u32_imm(w * 4); let v0 = ctx.ld_shared_f32(aw0);
                    let aw1 = ctx.mov_u32_imm(16 + w * 4); let v1 = ctx.ld_shared_f32(aw1);
                    sum0 = ctx.add_f32(sum0, v0); sum1 = ctx.add_f32(sum1, v1);
                }
                let y_off = ctx.mul_wide_u32(row, 4);
                let y0_a = ctx.add_u64(y0_ptr, y_off); ctx.st_global_f32(y0_a, sum0);
                let y1_a = ctx.add_u64(y1_ptr, y_off); ctx.st_global_f32(y1_a, sum1);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4Q8_0Gemv4Kernel {
    fn name(&self) -> &str { "qwen4_q8_0_gemv4_4warp" }
    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "w_ptr")
            .param(PtxType::U64, "x0_ptr").param(PtxType::U64, "x1_ptr").param(PtxType::U64, "x2_ptr").param(PtxType::U64, "x3_ptr")
            .param(PtxType::U64, "y0_ptr").param(PtxType::U64, "y1_ptr").param(PtxType::U64, "y2_ptr").param(PtxType::U64, "y3_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .build(|ctx| {
                let (cta_x, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::TidX));
                let (warp, lane) = (ctx.shr_u32_imm(tid, 5), ctx.and_u32_imm(tid, 31));
                let rb = ctx.shl_u32_imm(cta_x, 2); let row = ctx.add_u32_reg(rb, warp);
                let n_dim = ctx.load_param_u32("n_dim");
                let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
                let k_dim = ctx.load_param_u32("k_dim");
                let w_ptr = ctx.load_param_u64("w_ptr");
                let xs = [ctx.load_param_u64("x0_ptr"), ctx.load_param_u64("x1_ptr"), ctx.load_param_u64("x2_ptr"), ctx.load_param_u64("x3_ptr")];
                let ys = [ctx.load_param_u64("y0_ptr"), ctx.load_param_u64("y1_ptr"), ctx.load_param_u64("y2_ptr"), ctx.load_param_u64("y3_ptr")];
                let num_blocks = ctx.shr_u32_imm(k_dim, 5);
                let blk_b = ctx.mov_u32_imm(Q8_0_BLK_BYTES);
                let row_bytes = ctx.mul_u32_reg(num_blocks, blk_b);
                let row_off = ctx.mul_wide_u32_reg(row, row_bytes);
                let w_row = ctx.add_u64(w_ptr, row_off);
                let (grp, sub) = (ctx.shr_u32_imm(lane, 3), ctx.and_u32_imm(lane, 7));
                let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
                let (qs_off_64, two_64, c128) = (ctx.cvt_u64_u32(qs_off), ctx.mov_u64_imm(2), ctx.mov_f32_imm(128.0));
                let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
                let blk = ctx.add_u32(grp, 0);
                ctx.label("blk_loop");
                let done = ctx.setp_ge_u32(blk, num_blocks); ctx.branch_if(done, "blk_end");
                let boff = ctx.mul_wide_u32(blk, Q8_0_BLK_BYTES); let baddr = ctx.add_u64(w_row, boff);
                let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
                let f = unpack_4_i8(ctx, baddr, qs_off_64, two_64, c128);
                let k_base = ctx.shl_u32_imm(blk, 5); let k_idx = ctx.add_u32_reg(k_base, sub4);
                let x_off = ctx.mul_wide_u32(k_idx, 4);
                for i in 0..4 { fma_vec4(ctx, xs[i], x_off, f, d, accs[i]); }
                ctx.add_u32_inplace(blk, 4); ctx.branch("blk_loop");
                ctx.label("blk_end");
                for off in [16u32, 8, 4, 2, 1] {
                    for acc in accs { let t = ctx.shfl_down_f32(acc, off, 0xFFFF_FFFF); ctx.add_f32_inplace(acc, t); }
                }
                let one = ctx.mov_u32_imm(1); let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "exit");
                let y_off = ctx.mul_wide_u32(row, 4);
                for i in 0..4 { let ya = ctx.add_u64(ys[i], y_off); ctx.st_global_f32(ya, accs[i]); }
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_q8_gemv_ksplit_tests.rs"]
mod tests;
