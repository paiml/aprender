//! Q4-QLORA-03 (#8079): Fused NF4 + LoRA backward PTX kernels (`dX`, `dA`, `dB`) for GB10
//! (`sm_121a`). Recomputes NF4 base weights in registers via `NF4_LUT` — never materializes
//! BF16/F32 base weights in global memory.

use crate::kernels::quantize::{nf4_register_lut_lookup, NF4_BLOCK_SIZE, NF4_LUT};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

const NF4_BLOCK_U32: u32 = NF4_BLOCK_SIZE as u32;

/// Fused NF4 + LoRA input-gradient (`dX`) backward kernel (`grid=(k, m, 1)`, `block=(32, 1, 1)`).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedNf4LoraBackwardKernel {
    m: u32, n: u32, k: u32, rank: u32,
}

#[rustfmt::skip]
impl Qwen4FusedNf4LoraBackwardKernel {
    /// Create a fused NF4 + LoRA `dX` backward kernel.
    #[must_use] pub const fn new(m: u32, n: u32, k: u32, rank: u32) -> Self {
        assert!(m > 0 && m <= 65_535 && n > 0, "m must be in 1..=65535 and n positive");
        assert!(k > 0 && k % NF4_BLOCK_U32 == 0, "k must be a positive multiple of 64");
        assert!(k <= u32::MAX / 4 && n <= u32::MAX / 4 && rank <= u32::MAX / 4, "byte stride overflows u32");
        Self { m, n, k, rank }
    }
    /// Launch grid `(k, m, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.k, self.m, 1) }
    /// Launch block `(32, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

/// Fused LoRA adapter gradient (`dA`, `dB`) kernel (`grid=(max(n, k), rank, 1)`, `block=(32, 1, 1)`).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedLoraGradAbKernel {
    m: u32, n: u32, k: u32, rank: u32,
}

#[rustfmt::skip]
impl Qwen4FusedLoraGradAbKernel {
    /// Create a fused LoRA `dA`/`dB` gradient kernel (`rank > 0`).
    #[must_use] pub const fn new(m: u32, n: u32, k: u32, rank: u32) -> Self {
        assert!(m > 0 && n > 0 && k > 0 && rank > 0 && rank <= 65_535, "dims must be positive and rank <= 65535");
        assert!(k <= u32::MAX / 4 && n <= u32::MAX / 4 && rank <= u32::MAX / 4, "byte stride overflows u32");
        Self { m, n, k, rank }
    }
    /// Launch grid `(max(n, k), rank, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (if self.n >= self.k { self.n } else { self.k }, self.rank, 1) }
    /// Launch block `(32, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

#[rustfmt::skip]
fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, mut sum: VirtualReg) -> VirtualReg {
    for off in [16, 8, 4, 2, 1] { let o = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, o); }
    sum
}
#[rustfmt::skip]
fn row_ptr(ctx: &mut KernelBuilder<'_>, base: VirtualReg, idx: VirtualReg, stride: u32) -> VirtualReg {
    let off = ctx.mul_wide_u32(idx, stride); ctx.add_u64(base, off)
}
#[rustfmt::skip]
fn ld_f32_at(ctx: &mut KernelBuilder<'_>, base: VirtualReg, idx: VirtualReg) -> VirtualReg {
    let addr = row_ptr(ctx, base, idx, 4); ctx.ld_global_f32(addr)
}

#[rustfmt::skip]
fn emit_dx_nf4(
    ctx: &mut KernelBuilder<'_>, dy_row: VirtualReg, w_ptr: VirtualReg, s_ptr: VirtualReg,
    k_idx: VirtualReg, lane: VirtualReg, n: u32, k: u32,
) -> VirtualReg {
    let lut: [VirtualReg; 16] = std::array::from_fn(|i| ctx.mov_f32_imm(NF4_LUT[i]));
    let num_blocks = k / NF4_BLOCK_U32;
    let blk = ctx.shr_u32_imm(k_idx, 6); let byte_in_row = ctx.shr_u32_imm(k_idx, 1);
    let is_odd = ctx.and_u32_imm(k_idx, 1); let nib_shift = ctx.mul_u32(is_odd, 4);
    let byte_off64 = ctx.cvt_u64_u32(byte_in_row);
    let n_r = ctx.mov_u32_imm(n); let acc = ctx.mov_f32_imm(0.0); let ni = ctx.add_u32(lane, 0);
    ctx.label("dx_nf4_loop");
    let done = ctx.setp_ge_u32(ni, n_r); ctx.branch_if(done, "dx_nf4_done");
    let s_row = row_ptr(ctx, s_ptr, ni, num_blocks * 4); let scale = ld_f32_at(ctx, s_row, blk);
    let w_row = row_ptr(ctx, w_ptr, ni, k / 2); let w_addr = ctx.add_u64(w_row, byte_off64);
    let raw_u8 = ctx.ld_global_u8(w_addr); let packed = ctx.cvt_u32_u8(raw_u8);
    let shifted = ctx.shr_u32(packed, nib_shift); let q = ctx.and_u32_imm(shifted, 0xF);
    let lut_v = nf4_register_lut_lookup(ctx, q, &lut); let w_val = ctx.mul_f32(lut_v, scale);
    let dy_val = ld_f32_at(ctx, dy_row, ni); ctx.fma_f32_inplace(acc, dy_val, w_val);
    ctx.add_u32_inplace(ni, 32); ctx.branch("dx_nf4_loop");
    ctx.label("dx_nf4_done");
    warp_reduce_sum(ctx, acc)
}

#[rustfmt::skip]
impl Kernel for Qwen4FusedNf4LoraBackwardKernel {
    fn name(&self) -> &str { "qwen4_fused_nf4_lora_bwd_dx" }
    fn build_ptx(&self) -> PtxKernel {
        let (m, n, k, rank) = (self.m, self.n, self.k, self.rank);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "dy_ptr").param(PtxType::U64, "w_nf4_ptr")
            .param(PtxType::U64, "scales_ptr").param(PtxType::U64, "lora_a_ptr")
            .param(PtxType::U64, "lora_b_ptr").param(PtxType::F32, "lora_scale").param(PtxType::U64, "dx_ptr")
            .build(move |ctx| {
                let k_idx = ctx.special_reg(PtxReg::CtaIdX); let m_idx = ctx.special_reg(PtxReg::CtaIdY); let lane = ctx.special_reg(PtxReg::TidX);
                let k_r = ctx.mov_u32_imm(k); let m_r = ctx.mov_u32_imm(m);
                let k_oob = ctx.setp_ge_u32(k_idx, k_r); ctx.branch_if(k_oob, "exit");
                let m_oob = ctx.setp_ge_u32(m_idx, m_r); ctx.branch_if(m_oob, "exit");
                let dy_ptr = ctx.load_param_u64("dy_ptr"); let w_ptr = ctx.load_param_u64("w_nf4_ptr");
                let s_ptr = ctx.load_param_u64("scales_ptr"); let dx_ptr = ctx.load_param_u64("dx_ptr");
                let dy_row = row_ptr(ctx, dy_ptr, m_idx, n * 4);
                let base_dx = emit_dx_nf4(ctx, dy_row, w_ptr, s_ptr, k_idx, lane, n, k);
                let total = if rank > 0 {
                    let lora_a = ctx.load_param_u64("lora_a_ptr"); let lora_b = ctx.load_param_u64("lora_b_ptr");
                    let scale = ctx.load_param_f32("lora_scale"); let n_r = ctx.mov_u32_imm(n);
                    let rank_r = ctx.mov_u32_imm(rank); let lora_acc = ctx.mov_f32_imm(0.0); let r = ctx.mov_u32_imm(0);
                    ctx.label("bwd_r_loop");
                    let rd = ctx.setp_ge_u32(r, rank_r); ctx.branch_if(rd, "bwd_r_done");
                    let g_acc = ctx.mov_f32_imm(0.0); let ni = ctx.add_u32(lane, 0);
                    ctx.label("bwd_n_loop");
                    let nd = ctx.setp_ge_u32(ni, n_r); ctx.branch_if(nd, "bwd_n_done");
                    let dy_v = ld_f32_at(ctx, dy_row, ni); let b_row = row_ptr(ctx, lora_b, ni, rank * 4);
                    let b_v = ld_f32_at(ctx, b_row, r); ctx.fma_f32_inplace(g_acc, dy_v, b_v);
                    ctx.add_u32_inplace(ni, 32); ctx.branch("bwd_n_loop");
                    ctx.label("bwd_n_done");
                    let g_mr = warp_reduce_sum(ctx, g_acc); let sg = ctx.mul_f32(g_mr, scale);
                    let a_row = row_ptr(ctx, lora_a, r, k * 4); let a_rk = ld_f32_at(ctx, a_row, k_idx);
                    ctx.fma_f32_inplace(lora_acc, sg, a_rk); ctx.add_u32_inplace(r, 1); ctx.branch("bwd_r_loop");
                    ctx.label("bwd_r_done");
                    ctx.add_f32(base_dx, lora_acc)
                } else { base_dx };
                let z = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z); ctx.branch_if(nl0, "exit");
                let dx_row = row_ptr(ctx, dx_ptr, m_idx, k * 4); let dx_addr = row_ptr(ctx, dx_row, k_idx, 4);
                ctx.st_global_f32(dx_addr, total); ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4FusedLoraGradAbKernel {
    fn name(&self) -> &str { "qwen4_fused_lora_grad_ab" }
    fn build_ptx(&self) -> PtxKernel {
        let (m, n, k, rank) = (self.m, self.n, self.k, self.rank);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr").param(PtxType::U64, "dy_ptr")
            .param(PtxType::U64, "lora_a_ptr").param(PtxType::U64, "lora_b_ptr")
            .param(PtxType::F32, "lora_scale").param(PtxType::U64, "da_ptr").param(PtxType::U64, "db_ptr")
            .build(move |ctx| {
                let idx = ctx.special_reg(PtxReg::CtaIdX); let r = ctx.special_reg(PtxReg::CtaIdY); let lane = ctx.special_reg(PtxReg::TidX);
                let rank_r = ctx.mov_u32_imm(rank); let r_oob = ctx.setp_ge_u32(r, rank_r); ctx.branch_if(r_oob, "exit");
                let x_ptr = ctx.load_param_u64("x_ptr"); let dy_ptr = ctx.load_param_u64("dy_ptr");
                let a_ptr = ctx.load_param_u64("lora_a_ptr"); let b_ptr = ctx.load_param_u64("lora_b_ptr");
                let scale = ctx.load_param_f32("lora_scale");
                let m_r = ctx.mov_u32_imm(m); let n_r = ctx.mov_u32_imm(n); let k_r = ctx.mov_u32_imm(k); let z = ctx.mov_u32_imm(0);
                let skip_db = ctx.setp_ge_u32(idx, n_r); ctx.branch_if(skip_db, "do_da");
                let a_row = row_ptr(ctx, a_ptr, r, k * 4); let db_acc = ctx.mov_f32_imm(0.0); let mi = ctx.mov_u32_imm(0);
                ctx.label("db_m_loop");
                let md = ctx.setp_ge_u32(mi, m_r); ctx.branch_if(md, "db_m_done");
                let x_row = row_ptr(ctx, x_ptr, mi, k * 4); let h_acc = ctx.mov_f32_imm(0.0); let ki = ctx.add_u32(lane, 0);
                ctx.label("db_k_loop");
                let kd = ctx.setp_ge_u32(ki, k_r); ctx.branch_if(kd, "db_k_done");
                let xv = ld_f32_at(ctx, x_row, ki); let av = ld_f32_at(ctx, a_row, ki);
                ctx.fma_f32_inplace(h_acc, xv, av); ctx.add_u32_inplace(ki, 32); ctx.branch("db_k_loop");
                ctx.label("db_k_done");
                let h_mr = warp_reduce_sum(ctx, h_acc); let dy_row = row_ptr(ctx, dy_ptr, mi, n * 4);
                let dy_v = ld_f32_at(ctx, dy_row, idx); ctx.fma_f32_inplace(db_acc, dy_v, h_mr);
                ctx.add_u32_inplace(mi, 1); ctx.branch("db_m_loop");
                ctx.label("db_m_done");
                let nl0b = ctx.setp_ne_u32(lane, z); ctx.branch_if(nl0b, "do_da");
                let db_ptr = ctx.load_param_u64("db_ptr"); let db_row = row_ptr(ctx, db_ptr, idx, rank * 4);
                let db_addr = row_ptr(ctx, db_row, r, 4); let db_out = ctx.mul_f32(db_acc, scale); ctx.st_global_f32(db_addr, db_out);
                ctx.label("do_da");
                let skip_da = ctx.setp_ge_u32(idx, k_r); ctx.branch_if(skip_da, "exit");
                let da_acc = ctx.mov_f32_imm(0.0); let mj = ctx.mov_u32_imm(0);
                ctx.label("da_m_loop");
                let mjd = ctx.setp_ge_u32(mj, m_r); ctx.branch_if(mjd, "da_m_done");
                let dy_row2 = row_ptr(ctx, dy_ptr, mj, n * 4); let g_acc = ctx.mov_f32_imm(0.0); let ni = ctx.add_u32(lane, 0);
                ctx.label("da_n_loop");
                let nid = ctx.setp_ge_u32(ni, n_r); ctx.branch_if(nid, "da_n_done");
                let dy_v2 = ld_f32_at(ctx, dy_row2, ni); let b_row2 = row_ptr(ctx, b_ptr, ni, rank * 4);
                let b_v2 = ld_f32_at(ctx, b_row2, r); ctx.fma_f32_inplace(g_acc, dy_v2, b_v2);
                ctx.add_u32_inplace(ni, 32); ctx.branch("da_n_loop");
                ctx.label("da_n_done");
                let g_mr2 = warp_reduce_sum(ctx, g_acc); let x_row2 = row_ptr(ctx, x_ptr, mj, k * 4);
                let x_mk = ld_f32_at(ctx, x_row2, idx); ctx.fma_f32_inplace(da_acc, g_mr2, x_mk);
                ctx.add_u32_inplace(mj, 1); ctx.branch("da_m_loop");
                ctx.label("da_m_done");
                let nl0a = ctx.setp_ne_u32(lane, z); ctx.branch_if(nl0a, "exit");
                let da_ptr = ctx.load_param_u64("da_ptr"); let da_row = row_ptr(ctx, da_ptr, r, k * 4);
                let da_addr = row_ptr(ctx, da_row, idx, 4); let da_out = ctx.mul_f32(da_acc, scale); ctx.st_global_f32(da_addr, da_out);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_fused_nf4_lora_bwd_tests.rs"]
mod qwen4_fused_nf4_lora_bwd_tests;
