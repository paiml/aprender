//! Q4-QLORA-01 (#8079): Fused NF4 dequantize + GEMM + LoRA `scale * (x @ A^T) @ B^T`
//! forward PTX kernel for GB10 (`sm_121a`). Never materializes BF16/F32 base weights.

use crate::kernels::quantize::{nf4_register_lut_lookup, NF4_BLOCK_SIZE, NF4_LUT};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

const NF4_BLOCK_U32: u32 = NF4_BLOCK_SIZE as u32;

/// Fused NF4 dequantize + GEMM + LoRA forward kernel (`grid=(n, m, 1)`, `block=(32, 1, 1)`).
/// Computes `Y[m, n] = X[m, :] @ dequant_nf4(W[n, :], S[n, :]) + scale * (X @ A^T)[m, :] @ B[n, :]^T`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedNf4LoraKernel {
    /// Batch/sequence rows `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (positive multiple of 64).
    pub k: u32,
    /// LoRA rank `R` (`0` disables the LoRA branch).
    pub rank: u32,
}

#[rustfmt::skip]
impl Qwen4FusedNf4LoraKernel {
    /// Create a fused NF4 + LoRA forward kernel.
    #[must_use] pub const fn new(m: u32, n: u32, k: u32, rank: u32) -> Self {
        assert!(m > 0 && n > 0, "m and n must be positive");
        assert!(k > 0 && k % NF4_BLOCK_U32 == 0, "k must be a positive multiple of 64");
        assert!(k <= u32::MAX / 4 && n <= u32::MAX / 4 && rank <= u32::MAX / 4, "byte stride overflows u32");
        Self { m, n, k, rank }
    }
    /// Launch grid `(n, m, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n, self.m, 1) }
    /// Launch block `(32, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, mut sum: VirtualReg) -> VirtualReg {
    for offset in [16, 8, 4, 2, 1] {
        let other = ctx.shfl_down_f32(sum, offset, 0xFFFF_FFFF);
        sum = ctx.add_f32(sum, other);
    }
    sum
}

#[rustfmt::skip]
fn row_ptr(ctx: &mut KernelBuilder<'_>, base: VirtualReg, idx: VirtualReg, stride: u32) -> VirtualReg {
    let off = ctx.mul_wide_u32(idx, stride);
    ctx.add_u64(base, off)
}

#[rustfmt::skip]
fn ld_f32_at(ctx: &mut KernelBuilder<'_>, base: VirtualReg, idx: VirtualReg) -> VirtualReg {
    let addr = row_ptr(ctx, base, idx, 4);
    ctx.ld_global_f32(addr)
}

#[rustfmt::skip]
fn emit_nf4_row_dot(
    ctx: &mut KernelBuilder<'_>, x_row: VirtualReg, w_row: VirtualReg,
    s_row: VirtualReg, lane: VirtualReg, num_blocks: u32,
) -> VirtualReg {
    let lut: [VirtualReg; 16] = std::array::from_fn(|i| ctx.mov_f32_imm(NF4_LUT[i]));
    let lane64 = ctx.cvt_u64_u32(lane); let lane2 = ctx.mul_u32(lane, 2);
    let n_blks = ctx.mov_u32_imm(num_blocks); let acc = ctx.mov_f32_imm(0.0); let blk = ctx.mov_u32_imm(0);
    ctx.label("nf4_loop");
    let done = ctx.setp_ge_u32(blk, n_blks); ctx.branch_if(done, "nf4_done");
    let scale = ld_f32_at(ctx, s_row, blk);
    let w_base = row_ptr(ctx, w_row, blk, NF4_BLOCK_U32 / 2); let w_addr = ctx.add_u64(w_base, lane64);
    let packed_u8 = ctx.ld_global_u8(w_addr); let packed = ctx.cvt_u32_u8(packed_u8);
    let q0 = ctx.and_u32_imm(packed, 0xF); let q1 = ctx.shr_u32_imm(packed, 4);
    let lut0 = nf4_register_lut_lookup(ctx, q0, &lut); let lut1 = nf4_register_lut_lookup(ctx, q1, &lut);
    let w0 = ctx.mul_f32(lut0, scale); let w1 = ctx.mul_f32(lut1, scale);
    let k_blk = ctx.mul_u32(blk, NF4_BLOCK_U32); let k0 = ctx.add_u32_reg(k_blk, lane2); let k1 = ctx.add_u32(k0, 1);
    let x0 = ld_f32_at(ctx, x_row, k0); let x1 = ld_f32_at(ctx, x_row, k1);
    ctx.fma_f32_inplace(acc, x0, w0); ctx.fma_f32_inplace(acc, x1, w1);
    ctx.add_u32_inplace(blk, 1); ctx.branch("nf4_loop");
    ctx.label("nf4_done");
    warp_reduce_sum(ctx, acc)
}

#[rustfmt::skip]
fn emit_lora_residual(
    ctx: &mut KernelBuilder<'_>, x_row: VirtualReg, n_idx: VirtualReg,
    lane: VirtualReg, k: u32, rank: u32,
) -> VirtualReg {
    let lora_a = ctx.load_param_u64("lora_a_ptr"); let lora_b = ctx.load_param_u64("lora_b_ptr");
    let lora_scale = ctx.load_param_f32("lora_scale");
    let b_row = row_ptr(ctx, lora_b, n_idx, rank * 4);
    let k_r = ctx.mov_u32_imm(k); let rank_r = ctx.mov_u32_imm(rank);
    let lora_acc = ctx.mov_f32_imm(0.0); let r = ctx.mov_u32_imm(0);
    ctx.label("lora_r_loop");
    let r_done = ctx.setp_ge_u32(r, rank_r); ctx.branch_if(r_done, "lora_r_done");
    let a_row = row_ptr(ctx, lora_a, r, k * 4);
    let h_acc = ctx.mov_f32_imm(0.0); let ki = ctx.add_u32(lane, 0);
    ctx.label("lora_k_loop");
    let k_done = ctx.setp_ge_u32(ki, k_r); ctx.branch_if(k_done, "lora_k_done");
    let xv = ld_f32_at(ctx, x_row, ki); let av = ld_f32_at(ctx, a_row, ki);
    ctx.fma_f32_inplace(h_acc, xv, av); ctx.add_u32_inplace(ki, 32); ctx.branch("lora_k_loop");
    ctx.label("lora_k_done");
    let h_r = warp_reduce_sum(ctx, h_acc); let scaled_h = ctx.mul_f32(h_r, lora_scale);
    let b_nr = ld_f32_at(ctx, b_row, r); ctx.fma_f32_inplace(lora_acc, scaled_h, b_nr);
    ctx.add_u32_inplace(r, 1); ctx.branch("lora_r_loop");
    ctx.label("lora_r_done");
    lora_acc
}

#[rustfmt::skip]
impl Kernel for Qwen4FusedNf4LoraKernel {
    fn name(&self) -> &str { "qwen4_fused_nf4_lora_fwd" }

    fn build_ptx(&self) -> PtxKernel {
        let (m, n, k, rank) = (self.m, self.n, self.k, self.rank);
        let num_blocks = k / NF4_BLOCK_U32;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr").param(PtxType::U64, "w_nf4_ptr")
            .param(PtxType::U64, "scales_ptr").param(PtxType::U64, "lora_a_ptr")
            .param(PtxType::U64, "lora_b_ptr").param(PtxType::F32, "lora_scale")
            .param(PtxType::U64, "out_ptr")
            .build(move |ctx| {
                let n_idx = ctx.special_reg(PtxReg::CtaIdX); let m_idx = ctx.special_reg(PtxReg::CtaIdY);
                let lane = ctx.special_reg(PtxReg::TidX);
                let n_r = ctx.mov_u32_imm(n); let m_r = ctx.mov_u32_imm(m);
                let n_oob = ctx.setp_ge_u32(n_idx, n_r); ctx.branch_if(n_oob, "exit");
                let m_oob = ctx.setp_ge_u32(m_idx, m_r); ctx.branch_if(m_oob, "exit");
                let x_ptr = ctx.load_param_u64("x_ptr"); let w_ptr = ctx.load_param_u64("w_nf4_ptr");
                let s_ptr = ctx.load_param_u64("scales_ptr"); let out_ptr = ctx.load_param_u64("out_ptr");
                let x_row = row_ptr(ctx, x_ptr, m_idx, k * 4);
                let w_row = row_ptr(ctx, w_ptr, n_idx, k / 2);
                let s_row = row_ptr(ctx, s_ptr, n_idx, num_blocks * 4);
                let base_sum = emit_nf4_row_dot(ctx, x_row, w_row, s_row, lane, num_blocks);
                let total = if rank > 0 {
                    let lora_sum = emit_lora_residual(ctx, x_row, n_idx, lane, k, rank);
                    ctx.add_f32(base_sum, lora_sum)
                } else { base_sum };
                let zero = ctx.mov_u32_imm(0); let not_lane0 = ctx.setp_ne_u32(lane, zero);
                ctx.branch_if(not_lane0, "exit");
                let out_row = row_ptr(ctx, out_ptr, m_idx, n * 4);
                let out_addr = row_ptr(ctx, out_row, n_idx, 4);
                ctx.st_global_f32(out_addr, total);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_fused_nf4_lora_tests.rs"]
mod qwen4_fused_nf4_lora_tests;
