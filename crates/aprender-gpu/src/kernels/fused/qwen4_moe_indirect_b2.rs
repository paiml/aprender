//! GB10 B=2 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Kernels (#8079).
//!
//! Reads 34-byte Q8_0 weight blocks ONCE into registers for two tokens `(x0, x1)` sharing
//! `top_ids` and `down_shexp` weights, using 4-blocks-per-warp `u16`-pair + `v4.f32` loads.

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::quantize::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

#[rustfmt::skip]
fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, mut sum: VirtualReg) -> VirtualReg {
    for off in [16, 8, 4, 2, 1] { let o = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, o); }
    sum
}
#[rustfmt::skip]
const fn checked_expert_bytes(rows: u32, cols: u32) -> u32 {
    let Some(row_b) = (cols / Q8_0_BLOCK_SIZE).checked_mul(Q8_0_BLOCK_BYTES) else { panic!("qwen4 moe b2 row_bytes overflow"); };
    let Some(exp_b) = rows.checked_mul(row_b) else { panic!("qwen4 moe b2 expert_bytes overflow"); };
    exp_b
}

#[rustfmt::skip]
fn emit_q8_0_row_dot2(
    ctx: &mut KernelBuilder<'_>, w_row: VirtualReg,
    x0_ptr: VirtualReg, x1_ptr: VirtualReg, x_base: VirtualReg,
    lane: VirtualReg, n_blks: VirtualReg, loop_lbl: &str, done_lbl: &str,
) -> (VirtualReg, VirtualReg) {
    let grp = ctx.shr_u32_imm(lane, 3); let sub = ctx.and_u32_imm(lane, 7);
    let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
    let qs_off_64 = ctx.cvt_u64_u32(qs_off); let two_64 = ctx.mov_u64_imm(2);
    let c128 = ctx.mov_f32_imm(128.0); let acc0 = ctx.mov_f32_imm(0.0); let acc1 = ctx.mov_f32_imm(0.0);
    let blk = ctx.add_u32(grp, 0);
    ctx.label(loop_lbl);
    let done = ctx.setp_ge_u32(blk, n_blks); ctx.branch_if(done, done_lbl);
    let boff = ctx.mul_wide_u32(blk, Q8_0_BLOCK_BYTES); let baddr = ctx.add_u64(w_row, boff);
    let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
    let qa0 = ctx.add_u64(baddr, qs_off_64); let qa2 = ctx.add_u64(qa0, two_64);
    let p0 = ctx.ld_global_u16(qa0); let p1 = ctx.ld_global_u16(qa2);
    let p0u = ctx.cvt_u32_u16(p0); let p1u = ctx.cvt_u32_u16(p1);
    let b0 = ctx.add_u32(p0u, 128); let b0x = ctx.and_u32_imm(b0, 0xFF);
    let b1h = ctx.shr_u32_imm(p0u, 8); let b1 = ctx.add_u32(b1h, 128); let b1x = ctx.and_u32_imm(b1, 0xFF);
    let b2 = ctx.add_u32(p1u, 128); let b2x = ctx.and_u32_imm(b2, 0xFF);
    let b3h = ctx.shr_u32_imm(p1u, 8); let b3 = ctx.add_u32(b3h, 128); let b3x = ctx.and_u32_imm(b3, 0xFF);
    let f0u = ctx.cvt_f32_u32(b0x); let f1u = ctx.cvt_f32_u32(b1x); let f2u = ctx.cvt_f32_u32(b2x); let f3u = ctx.cvt_f32_u32(b3x);
    let f0 = ctx.sub_f32(f0u, c128); let f1 = ctx.sub_f32(f1u, c128); let f2 = ctx.sub_f32(f2u, c128); let f3 = ctx.sub_f32(f3u, c128);
    let kb = ctx.shl_u32_imm(blk, 5); let ki = ctx.add_u32_reg(kb, sub4);
    let xi = ctx.add_u32_reg(x_base, ki); let xoff = ctx.mul_wide_u32(xi, 4);
    let x0a = ctx.add_u64(x0_ptr, xoff); let x1a = ctx.add_u64(x1_ptr, xoff);
    let [x0_0, x0_1, x0_2, x0_3] = ctx.ld_global_f32_v4(x0a); let [x1_0, x1_1, x1_2, x1_3] = ctx.ld_global_f32_v4(x1a);
    let s0 = ctx.mul_f32(f0, x0_0); ctx.fma_f32_inplace(s0, f1, x0_1); ctx.fma_f32_inplace(s0, f2, x0_2); ctx.fma_f32_inplace(s0, f3, x0_3);
    ctx.fma_f32_inplace(acc0, s0, d);
    let s1 = ctx.mul_f32(f0, x1_0); ctx.fma_f32_inplace(s1, f1, x1_1); ctx.fma_f32_inplace(s1, f2, x1_2); ctx.fma_f32_inplace(s1, f3, x1_3);
    ctx.fma_f32_inplace(acc1, s1, d);
    ctx.add_u32_inplace(blk, 4); ctx.branch(loop_lbl);
    ctx.label(done_lbl); (acc0, acc1)
}

/// B=2 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernel.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeIndirectGateUpSwiglu2Kernel { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
#[rustfmt::skip]
impl Qwen4MoeIndirectGateUpSwiglu2Kernel {
    #[must_use]
    pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
        assert!(n_embd > 0 && n_embd % Q8_0_BLOCK_SIZE == 0, "n_embd must be positive multiple of 32");
        assert!(n_ff > 0 && num_experts > 0 && top_k > 0 && top_k <= 65535, "invalid MoE dims");
        assert!(top_k.checked_mul(n_ff).is_some(), "top_k * n_ff overflow");
        let _ = checked_expert_bytes(n_ff, n_embd);
        Self { n_embd, n_ff, num_experts, top_k }
    }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_ff.div_ceil(4), self.top_k, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4MoeIndirectGateUpSwiglu2Kernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_gate_up_swiglu2_q8_0" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts, top_k) = (self.n_embd, self.n_ff, self.num_experts, self.top_k);
        let blocks_per_row = n_embd / Q8_0_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (blocks_per_row * Q8_0_BLOCK_BYTES, checked_expert_bytes(n_ff, n_embd));
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x0_ptr").param(PtxType::U64, "x1_ptr")
            .param(PtxType::U64, "gate_exps_ptr").param(PtxType::U64, "up_exps_ptr")
            .param(PtxType::U64, "top_ids_ptr").param(PtxType::U64, "out0_ptr").param(PtxType::U64, "out1_ptr")
            .build(move |ctx| {
                let cta_x = ctx.special_reg(PtxReg::CtaIdX); let slot = ctx.special_reg(PtxReg::CtaIdY); let tid = ctx.special_reg(PtxReg::TidX);
                let warp = ctx.shr_u32_imm(tid, 5); let lane = ctx.and_u32_imm(tid, 31);
                let row_b = ctx.shl_u32_imm(cta_x, 2); let row = ctx.add_u32_reg(row_b, warp);
                let n_ff_r = ctx.mov_u32_imm(n_ff); let row_oob = ctx.setp_ge_u32(row, n_ff_r); ctx.branch_if(row_oob, "exit");
                let top_k_r = ctx.mov_u32_imm(top_k); let slot_oob = ctx.setp_ge_u32(slot, top_k_r); ctx.branch_if(slot_oob, "exit");
                let out0_ptr = ctx.load_param_u64("out0_ptr"); let out1_ptr = ctx.load_param_u64("out1_ptr");
                let s_off = ctx.mul_u32(slot, n_ff); let out_idx = ctx.add_u32_reg(s_off, row); let out_b = ctx.mul_wide_u32(out_idx, 4);
                let out0_a = ctx.add_u64(out0_ptr, out_b); let out1_a = ctx.add_u64(out1_ptr, out_b);
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let id_b = ctx.mul_wide_u32(slot, 4);
                let id_addr = ctx.add_u64(ids_ptr, id_b); let expert_id = ctx.ld_global_u32(id_addr);
                let n_exp_r = ctx.mov_u32_imm(num_experts); let inv = ctx.setp_ge_u32(expert_id, n_exp_r); ctx.branch_if(inv, "store_zero");
                let x0_ptr = ctx.load_param_u64("x0_ptr"); let x1_ptr = ctx.load_param_u64("x1_ptr");
                let gate_ptr = ctx.load_param_u64("gate_exps_ptr"); let up_ptr = ctx.load_param_u64("up_exps_ptr");
                let e_off = ctx.mul_wide_u32(expert_id, expert_bytes); let r_off = ctx.mul_wide_u32(row, row_bytes);
                let base_off = ctx.add_u64(e_off, r_off); let g_row = ctx.add_u64(gate_ptr, base_off); let u_row = ctx.add_u64(up_ptr, base_off);
                let zero_u = ctx.mov_u32_imm(0); let n_blks = ctx.mov_u32_imm(blocks_per_row);
                let (ag0, ag1) = emit_q8_0_row_dot2(ctx, g_row, x0_ptr, x1_ptr, zero_u, lane, n_blks, "g_loop", "g_done");
                let (au0, au1) = emit_q8_0_row_dot2(ctx, u_row, x0_ptr, x1_ptr, zero_u, lane, n_blks, "u_loop", "u_done");
                let sg0 = warp_reduce_sum(ctx, ag0); let sg1 = warp_reduce_sum(ctx, ag1);
                let su0 = warp_reduce_sum(ctx, au0); let su1 = warp_reduce_sum(ctx, au1);
                let nl0 = ctx.setp_ne_u32(lane, zero_u); ctx.branch_if(nl0, "exit");
                let sig0 = emit_sigmoid_f32(ctx, sg0); let silu0 = ctx.mul_f32(sg0, sig0); let o0 = ctx.mul_f32(silu0, su0);
                let sig1 = emit_sigmoid_f32(ctx, sg1); let silu1 = ctx.mul_f32(sg1, sig1); let o1 = ctx.mul_f32(silu1, su1);
                ctx.st_global_f32(out0_a, o0); ctx.st_global_f32(out1_a, o1); ctx.branch("exit");
                ctx.label("store_zero");
                let z0 = ctx.mov_u32_imm(0); let nl0z = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0z, "exit");
                let zf = ctx.mov_f32_imm(0.0); ctx.st_global_f32(out0_a, zf); ctx.st_global_f32(out1_a, zf);
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// B=2 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Down + Shared-Expert Kernel.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeIndirectDownShared2Kernel { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
#[rustfmt::skip]
impl Qwen4MoeIndirectDownShared2Kernel {
    #[must_use]
    pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
        assert!(n_ff > 0 && n_ff % Q8_0_BLOCK_SIZE == 0, "n_ff must be positive multiple of 32");
        assert!(n_embd > 0 && num_experts > 0 && top_k > 0, "invalid MoE dims");
        assert!(top_k.checked_mul(n_ff).is_some(), "top_k * n_ff overflow");
        let _ = checked_expert_bytes(n_embd, n_ff);
        Self { n_embd, n_ff, num_experts, top_k }
    }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_embd.div_ceil(4), 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4MoeIndirectDownShared2Kernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_down_shared2_q8_0" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts, top_k) = (self.n_embd, self.n_ff, self.num_experts, self.top_k);
        let blocks_per_row = n_ff / Q8_0_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (blocks_per_row * Q8_0_BLOCK_BYTES, checked_expert_bytes(n_embd, n_ff));
        PtxKernel::new(self.name())
            .param(PtxType::U64, "hid0_ptr").param(PtxType::U64, "hid1_ptr")
            .param(PtxType::U64, "down_exps_ptr").param(PtxType::U64, "top_ids_ptr").param(PtxType::U64, "top_weights_ptr")
            .param(PtxType::U64, "shexp_hid0_ptr").param(PtxType::U64, "shexp_hid1_ptr")
            .param(PtxType::U64, "down_shexp_ptr").param(PtxType::U64, "shexp_gate_ptr")
            .param(PtxType::U64, "out0_ptr").param(PtxType::U64, "out1_ptr")
            .build(move |ctx| {
                let cta_x = ctx.special_reg(PtxReg::CtaIdX); let tid = ctx.special_reg(PtxReg::TidX);
                let warp = ctx.shr_u32_imm(tid, 5); let lane = ctx.and_u32_imm(tid, 31);
                let row_b = ctx.shl_u32_imm(cta_x, 2); let row = ctx.add_u32_reg(row_b, warp);
                let n_embd_r = ctx.mov_u32_imm(n_embd); let oob = ctx.setp_ge_u32(row, n_embd_r); ctx.branch_if(oob, "exit");
                let hid0_ptr = ctx.load_param_u64("hid0_ptr"); let hid1_ptr = ctx.load_param_u64("hid1_ptr");
                let down_ptr = ctx.load_param_u64("down_exps_ptr");
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let wts_ptr = ctx.load_param_u64("top_weights_ptr");
                let row_off = ctx.mul_wide_u32(row, row_bytes); let tot0 = ctx.mov_f32_imm(0.0); let tot1 = ctx.mov_f32_imm(0.0);
                let slot = ctx.mov_u32_imm(0); let top_k_r = ctx.mov_u32_imm(top_k); let n_exp_r = ctx.mov_u32_imm(num_experts); let n_blks = ctx.mov_u32_imm(blocks_per_row);
                ctx.label("slot_loop");
                let s_done = ctx.setp_ge_u32(slot, top_k_r); ctx.branch_if(s_done, "shexp_start");
                let s4 = ctx.mul_wide_u32(slot, 4); let id_a = ctx.add_u64(ids_ptr, s4); let wt_a = ctx.add_u64(wts_ptr, s4);
                let eid = ctx.ld_global_u32(id_a); let inv = ctx.setp_ge_u32(eid, n_exp_r); ctx.branch_if(inv, "slot_next");
                let wt = ctx.ld_global_f32(wt_a); let e_off = ctx.mul_wide_u32(eid, expert_bytes); let w_off = ctx.add_u64(e_off, row_off);
                let w_row = ctx.add_u64(down_ptr, w_off); let x_base = ctx.mul_u32(slot, n_ff);
                let (a0, a1) = emit_q8_0_row_dot2(ctx, w_row, hid0_ptr, hid1_ptr, x_base, lane, n_blks, "d_loop", "d_done");
                ctx.fma_f32_inplace(tot0, a0, wt); ctx.fma_f32_inplace(tot1, a1, wt);
                ctx.label("slot_next"); ctx.add_u32_inplace(slot, 1); ctx.branch("slot_loop");
                ctx.label("shexp_start");
                let sh0_ptr = ctx.load_param_u64("shexp_hid0_ptr"); let sh1_ptr = ctx.load_param_u64("shexp_hid1_ptr");
                let dsh_ptr = ctx.load_param_u64("down_shexp_ptr"); let sg_ptr = ctx.load_param_u64("shexp_gate_ptr");
                let sg = ctx.ld_global_f32(sg_ptr); let sh_row = ctx.add_u64(dsh_ptr, row_off); let z0 = ctx.mov_u32_imm(0);
                let (sa0, sa1) = emit_q8_0_row_dot2(ctx, sh_row, sh0_ptr, sh1_ptr, z0, lane, n_blks, "sh_loop", "sh_done");
                ctx.fma_f32_inplace(tot0, sa0, sg); ctx.fma_f32_inplace(tot1, sa1, sg);
                let sum0 = warp_reduce_sum(ctx, tot0); let sum1 = warp_reduce_sum(ctx, tot1);
                let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let out0_ptr = ctx.load_param_u64("out0_ptr"); let out1_ptr = ctx.load_param_u64("out1_ptr");
                let r4 = ctx.mul_wide_u32(row, 4); let o0a = ctx.add_u64(out0_ptr, r4); let o1a = ctx.add_u64(out1_ptr, r4);
                ctx.st_global_f32(o0a, sum0); ctx.st_global_f32(o1a, sum1);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_moe_indirect_b2_tests.rs"]
mod tests;
