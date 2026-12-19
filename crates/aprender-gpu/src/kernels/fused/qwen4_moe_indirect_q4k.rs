//! Q4-CUDA-04a (#8079): Fused Q4_K (144 B / 256 weights) indirect-dispatch Top-K MoE
//! Gate+Up SwiGLU and weighted Down+Shared-Expert PTX kernels (fixed-grid, zero host readback).

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::quantize::{Q4K_SUPER_BLOCK_BYTES, Q4K_SUPER_BLOCK_SIZE};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Fused Q4_K indirect-dispatch Top-K MoE Gate+Up GEMV + SwiGLU activation (`Grid: (n_ff, top_k, 1)`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4MoeIndirectGateUpSwigluQ4kKernel {
    #[doc = "Hidden width (positive multiple of 256)."] pub n_embd: u32,
    #[doc = "Expert FFN width."] pub n_ff: u32,
    #[doc = "Total routed experts (256 for Qwen4-35B-A3B)."] pub num_experts: u32,
    #[doc = "Routed experts selected per token (<= num_experts)."] pub top_k: u32,
}
#[rustfmt::skip]
impl Qwen4MoeIndirectGateUpSwigluQ4kKernel {
    #[doc = "Create the fused Q4_K indirect Gate+Up SwiGLU kernel."]
    #[must_use] pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
        assert!(n_embd > 0 && n_embd % Q4K_SUPER_BLOCK_SIZE == 0, "n_embd must be positive multiple of 256");
        assert!(n_ff > 0 && num_experts > 0 && top_k > 0 && top_k <= num_experts, "invalid MoE dims");
        assert!(n_ff.checked_mul((n_embd / Q4K_SUPER_BLOCK_SIZE) * Q4K_SUPER_BLOCK_BYTES).is_some(), "expert_bytes overflow");
        Self { n_embd, n_ff, num_experts, top_k }
    }
    #[doc = "Fixed launch grid (n_ff, top_k, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_ff, self.top_k, 1) }
    #[doc = "Launch block (32, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}
/// Fused Q4_K indirect-dispatch Top-K weighted Down GEMV + pre-sigmoided Shared-Expert sum (`Grid: (n_embd, 1, 1)`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4MoeIndirectDownSharedQ4kKernel {
    #[doc = "Output hidden width."] pub n_embd: u32,
    #[doc = "Expert FFN width (positive multiple of 256)."] pub n_ff: u32,
    #[doc = "Total routed experts (256 for Qwen4-35B-A3B)."] pub num_experts: u32,
    #[doc = "Routed experts selected per token (<= num_experts)."] pub top_k: u32,
}
#[rustfmt::skip]
impl Qwen4MoeIndirectDownSharedQ4kKernel {
    #[doc = "Create the fused Q4_K indirect Down + Shared-Expert kernel (shexp_gate_ptr[0] is pre-sigmoided)."]
    #[must_use] pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
        assert!(n_ff > 0 && n_ff % Q4K_SUPER_BLOCK_SIZE == 0, "n_ff must be positive multiple of 256");
        assert!(n_embd > 0 && num_experts > 0 && top_k > 0 && top_k <= num_experts, "invalid MoE dims");
        assert!(n_embd.checked_mul((n_ff / Q4K_SUPER_BLOCK_SIZE) * Q4K_SUPER_BLOCK_BYTES).is_some(), "expert_bytes overflow");
        Self { n_embd, n_ff, num_experts, top_k }
    }
    #[doc = "Fixed launch grid (n_embd, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_embd, 1, 1) }
    #[doc = "Launch block (32, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

#[rustfmt::skip]
fn emit_q4k_row_dot(
    ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, x_ptr: VirtualReg, x_base: VirtualReg,
    lane: VirtualReg, lane64: VirtualReg, n_sbs: VirtualReg, loop_lbl: &str, done_lbl: &str,
) -> VirtualReg {
    let acc = ctx.mov_f32_imm(0.0); let sb = ctx.mov_u32_imm(0);
    let (m6, m4, c4, c6) = (ctx.mov_u32_imm(0x3F), ctx.mov_u32_imm(0x0F), ctx.mov_u32_imm(4), ctx.mov_u32_imm(6));
    ctx.label(loop_lbl);
    let done = ctx.setp_ge_u32(sb, n_sbs); ctx.branch_if(done, done_lbl);
    let sb_off = ctx.mul_wide_u32(sb, Q4K_SUPER_BLOCK_BYTES); let sb_addr = ctx.add_u64(w_row, sb_off);
    let d16 = ctx.ld_global_f16(sb_addr); let d = ctx.cvt_f32_f16(d16);
    let off2 = ctx.mov_u64_imm(2); let dm_a = ctx.add_u64(sb_addr, off2);
    let dm16 = ctx.ld_global_f16(dm_a); let dmin = ctx.cvt_f32_f16(dm16);
    let off4 = ctx.mov_u64_imm(4); let sc_base = ctx.add_u64(sb_addr, off4);
    let mut s = [acc; 12];
    for idx in 0..12u64 {
        let o = ctx.mov_u64_imm(idx); let a = ctx.add_u64(sc_base, o);
        let b = ctx.ld_global_u8(a); s[idx as usize] = ctx.cvt_u32_u8(b);
    }
    let off16 = ctx.mov_u64_imm(16); let qs_base = ctx.add_u64(sb_addr, off16);
    let sb_k = ctx.mul_u32(sb, Q4K_SUPER_BLOCK_SIZE);
    for j in 0..8usize {
        let (sc_u, mn_u) = if j < 4 { (ctx.and_u32(s[j], m6), ctx.and_u32(s[j + 4], m6)) } else {
            let sl = ctx.and_u32(s[j + 4], m4); let sh = ctx.shr_u32(s[j - 4], c6); let sh4 = ctx.shl_u32(sh, c4);
            let ml = ctx.shr_u32(s[j + 4], c4); let mh = ctx.shr_u32(s[j], c6); let mh4 = ctx.shl_u32(mh, c4);
            (ctx.or_u32(sl, sh4), ctx.or_u32(ml, mh4))
        };
        let sc_f = ctx.cvt_f32_u32(sc_u); let mn_f = ctx.cvt_f32_u32(mn_u);
        let ds = ctx.mul_f32(d, sc_f); let dm = ctx.mul_f32(dmin, mn_f);
        let c_off = ctx.mov_u64_imm(((j / 2) * 32) as u64);
        let q_a0 = ctx.add_u64(qs_base, c_off); let q_a = ctx.add_u64(q_a0, lane64);
        let q_u8 = ctx.ld_global_u8(q_a); let q_u32 = ctx.cvt_u32_u8(q_u8);
        let nib = if j % 2 == 0 { ctx.and_u32(q_u32, m4) } else { ctx.shr_u32(q_u32, c4) };
        let qf = ctx.cvt_f32_u32(nib); let prod = ctx.mul_f32(ds, qf); let w = ctx.sub_f32(prod, dm);
        let j_off = ctx.add_u32(sb_k, (j * 32) as u32); let ki = ctx.add_u32_reg(j_off, lane);
        let xi = ctx.add_u32_reg(x_base, ki); let xoff = ctx.mul_wide_u32(xi, 4);
        let xaddr = ctx.add_u64(x_ptr, xoff); let xval = ctx.ld_global_f32(xaddr);
        ctx.fma_f32_inplace(acc, w, xval);
    }
    ctx.add_u32_inplace(sb, 1); ctx.branch(loop_lbl);
    ctx.label(done_lbl); acc
}
#[rustfmt::skip]
fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, mut sum: VirtualReg) -> VirtualReg {
    for offset in [16, 8, 4, 2, 1] { let other = ctx.shfl_down_f32(sum, offset, 0xFFFF_FFFF); sum = ctx.add_f32(sum, other); }
    sum
}

#[rustfmt::skip]
impl Kernel for Qwen4MoeIndirectGateUpSwigluQ4kKernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_gate_up_swiglu_q4k" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts, top_k) = (self.n_embd, self.n_ff, self.num_experts, self.top_k);
        let n_sb = n_embd / Q4K_SUPER_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (n_sb * Q4K_SUPER_BLOCK_BYTES, n_ff * n_sb * Q4K_SUPER_BLOCK_BYTES);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr").param(PtxType::U64, "gate_exps_ptr")
            .param(PtxType::U64, "up_exps_ptr").param(PtxType::U64, "top_ids_ptr").param(PtxType::U64, "out_ptr")
            .build(move |ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let slot = ctx.special_reg(PtxReg::CtaIdY); let lane = ctx.special_reg(PtxReg::TidX);
                let n_ff_r = ctx.mov_u32_imm(n_ff); let r_oob = ctx.setp_ge_u32(row, n_ff_r); ctx.branch_if(r_oob, "exit");
                let tk_r = ctx.mov_u32_imm(top_k); let s_oob = ctx.setp_ge_u32(slot, tk_r); ctx.branch_if(s_oob, "exit");
                let out_ptr = ctx.load_param_u64("out_ptr"); let s_off = ctx.mul_u32(slot, n_ff);
                let out_idx = ctx.add_u32_reg(s_off, row); let out_b = ctx.mul_wide_u32(out_idx, 4); let out_addr = ctx.add_u64(out_ptr, out_b);
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let id_b = ctx.mul_wide_u32(slot, 4);
                let id_addr = ctx.add_u64(ids_ptr, id_b); let expert_id = ctx.ld_global_u32(id_addr);
                let ne_r = ctx.mov_u32_imm(num_experts); let inv = ctx.setp_ge_u32(expert_id, ne_r); ctx.branch_if(inv, "store_zero");
                let x_ptr = ctx.load_param_u64("x_ptr"); let gate_ptr = ctx.load_param_u64("gate_exps_ptr"); let up_ptr = ctx.load_param_u64("up_exps_ptr");
                let e_off = ctx.mul_wide_u32(expert_id, expert_bytes); let r_off = ctx.mul_wide_u32(row, row_bytes);
                let base_off = ctx.add_u64(e_off, r_off); let g_row = ctx.add_u64(gate_ptr, base_off); let u_row = ctx.add_u64(up_ptr, base_off);
                let lane64 = ctx.cvt_u64_u32(lane); let zero_u = ctx.mov_u32_imm(0); let n_sbs = ctx.mov_u32_imm(n_sb);
                let acc_g = emit_q4k_row_dot(ctx, g_row, x_ptr, zero_u, lane, lane64, n_sbs, "g_loop", "g_done");
                let acc_u = emit_q4k_row_dot(ctx, u_row, x_ptr, zero_u, lane, lane64, n_sbs, "u_loop", "u_done");
                let sum_g = warp_reduce_sum(ctx, acc_g); let sum_u = warp_reduce_sum(ctx, acc_u);
                let nl0 = ctx.setp_ne_u32(lane, zero_u); ctx.branch_if(nl0, "exit");
                let sig = emit_sigmoid_f32(ctx, sum_g); let silu = ctx.mul_f32(sum_g, sig); let out_val = ctx.mul_f32(silu, sum_u);
                ctx.st_global_f32(out_addr, out_val); ctx.branch("exit");
                ctx.label("store_zero");
                let z0 = ctx.mov_u32_imm(0); let nl0z = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0z, "exit");
                let zf = ctx.mov_f32_imm(0.0); ctx.st_global_f32(out_addr, zf);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4MoeIndirectDownSharedQ4kKernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_down_shared_q4k" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts, top_k) = (self.n_embd, self.n_ff, self.num_experts, self.top_k);
        let n_sb = n_ff / Q4K_SUPER_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (n_sb * Q4K_SUPER_BLOCK_BYTES, n_embd * n_sb * Q4K_SUPER_BLOCK_BYTES);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "hidden_in_ptr").param(PtxType::U64, "down_exps_ptr")
            .param(PtxType::U64, "top_ids_ptr").param(PtxType::U64, "top_weights_ptr")
            .param(PtxType::U64, "shexp_hidden_ptr").param(PtxType::U64, "down_shexp_ptr")
            .param(PtxType::U64, "shexp_gate_ptr").param(PtxType::U64, "out_ptr")
            .build(move |ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let n_embd_r = ctx.mov_u32_imm(n_embd); let oob = ctx.setp_ge_u32(row, n_embd_r); ctx.branch_if(oob, "exit");
                let hidden_ptr = ctx.load_param_u64("hidden_in_ptr"); let down_ptr = ctx.load_param_u64("down_exps_ptr");
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let wts_ptr = ctx.load_param_u64("top_weights_ptr");
                let lane64 = ctx.cvt_u64_u32(lane); let row_off = ctx.mul_wide_u32(row, row_bytes);
                let total_acc = ctx.mov_f32_imm(0.0); let slot = ctx.mov_u32_imm(0);
                let tk_r = ctx.mov_u32_imm(top_k); let ne_r = ctx.mov_u32_imm(num_experts); let n_sbs = ctx.mov_u32_imm(n_sb);
                ctx.label("slot_loop");
                let s_done = ctx.setp_ge_u32(slot, tk_r); ctx.branch_if(s_done, "shexp_start");
                let s4 = ctx.mul_wide_u32(slot, 4); let id_addr = ctx.add_u64(ids_ptr, s4); let wt_addr = ctx.add_u64(wts_ptr, s4);
                let expert_id = ctx.ld_global_u32(id_addr); let inv = ctx.setp_ge_u32(expert_id, ne_r); ctx.branch_if(inv, "slot_next");
                let w_s = ctx.ld_global_f32(wt_addr); let e_off = ctx.mul_wide_u32(expert_id, expert_bytes);
                let base_off = ctx.add_u64(e_off, row_off); let d_row = ctx.add_u64(down_ptr, base_off);
                let h_base = ctx.mul_u32(slot, n_ff);
                let slot_acc = emit_q4k_row_dot(ctx, d_row, hidden_ptr, h_base, lane, lane64, n_sbs, "k_loop", "k_done");
                ctx.fma_f32_inplace(total_acc, slot_acc, w_s);
                ctx.label("slot_next"); ctx.add_u32_inplace(slot, 1); ctx.branch("slot_loop");
                ctx.label("shexp_start");
                let sh_h_ptr = ctx.load_param_u64("shexp_hidden_ptr"); let sh_d_ptr = ctx.load_param_u64("down_shexp_ptr");
                let sh_g_ptr = ctx.load_param_u64("shexp_gate_ptr"); let sh_gate = ctx.ld_global_f32(sh_g_ptr);
                let sh_row = ctx.add_u64(sh_d_ptr, row_off); let zero_u = ctx.mov_u32_imm(0);
                let sh_acc = emit_q4k_row_dot(ctx, sh_row, sh_h_ptr, zero_u, lane, lane64, n_sbs, "sh_loop", "sh_done");
                ctx.fma_f32_inplace(total_acc, sh_acc, sh_gate);
                let final_sum = warp_reduce_sum(ctx, total_acc);
                let nl0 = ctx.setp_ne_u32(lane, zero_u); ctx.branch_if(nl0, "exit");
                let out_ptr = ctx.load_param_u64("out_ptr"); let o_off = ctx.mul_wide_u32(row, 4);
                let o_addr = ctx.add_u64(out_ptr, o_off); ctx.st_global_f32(o_addr, final_sum);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_moe_indirect_q4k_tests.rs"]
mod tests;
