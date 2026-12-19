//! Q4-CUDA-09b (#8079): GB10 B=4 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Kernels
//! for K=3 MTP speculative verification (reads 34B Q8_0 blocks ONCE for 4 tokens x0..x3!).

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
    let Some(row_b) = (cols / Q8_0_BLOCK_SIZE).checked_mul(Q8_0_BLOCK_BYTES) else { panic!("qwen4 moe b4 row_bytes overflow"); };
    let Some(exp_b) = rows.checked_mul(row_b) else { panic!("qwen4 moe b4 expert_bytes overflow"); };
    exp_b
}

#[rustfmt::skip]
fn emit_q8_0_row_dot4(
    ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], x_base: VirtualReg,
    lane: VirtualReg, n_blks: VirtualReg, loop_lbl: &str, done_lbl: &str,
) -> [VirtualReg; 4] {
    let (grp, sub) = (ctx.shr_u32_imm(lane, 3), ctx.and_u32_imm(lane, 7));
    let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
    let (qs_off_64, two_64, c128) = (ctx.cvt_u64_u32(qs_off), ctx.mov_u64_imm(2), ctx.mov_f32_imm(128.0));
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let blk = ctx.add_u32(grp, 0);
    ctx.label(loop_lbl);
    let done = ctx.setp_ge_u32(blk, n_blks); ctx.branch_if(done, done_lbl);
    let boff = ctx.mul_wide_u32(blk, Q8_0_BLOCK_BYTES); let baddr = ctx.add_u64(w_row, boff);
    let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
    let qa0 = ctx.add_u64(baddr, qs_off_64); let qa2 = ctx.add_u64(qa0, two_64);
    let (p0, p1) = (ctx.ld_global_u16(qa0), ctx.ld_global_u16(qa2));
    let (p0u, p1u) = (ctx.cvt_u32_u16(p0), ctx.cvt_u32_u16(p1));
    let b0 = ctx.add_u32(p0u, 128); let b0x = ctx.and_u32_imm(b0, 0xFF);
    let b1h = ctx.shr_u32_imm(p0u, 8); let b1 = ctx.add_u32(b1h, 128); let b1x = ctx.and_u32_imm(b1, 0xFF);
    let b2 = ctx.add_u32(p1u, 128); let b2x = ctx.and_u32_imm(b2, 0xFF);
    let b3h = ctx.shr_u32_imm(p1u, 8); let b3 = ctx.add_u32(b3h, 128); let b3x = ctx.and_u32_imm(b3, 0xFF);
    let (f0u, f1u, f2u, f3u) = (ctx.cvt_f32_u32(b0x), ctx.cvt_f32_u32(b1x), ctx.cvt_f32_u32(b2x), ctx.cvt_f32_u32(b3x));
    let (f0, f1, f2, f3) = (ctx.sub_f32(f0u, c128), ctx.sub_f32(f1u, c128), ctx.sub_f32(f2u, c128), ctx.sub_f32(f3u, c128));
    let kb = ctx.shl_u32_imm(blk, 5); let ki = ctx.add_u32_reg(kb, sub4);
    let xi = ctx.add_u32_reg(x_base, ki); let xoff = ctx.mul_wide_u32(xi, 4);
    for i in 0..4 {
        let xa = ctx.add_u64(xs[i], xoff);
        let [x0, x1, x2, x3] = ctx.ld_global_f32_v4(xa);
        let s = ctx.mul_f32(f0, x0);
        ctx.fma_f32_inplace(s, f1, x1); ctx.fma_f32_inplace(s, f2, x2); ctx.fma_f32_inplace(s, f3, x3);
        ctx.fma_f32_inplace(accs[i], s, d);
    }
    ctx.add_u32_inplace(blk, 4); ctx.branch(loop_lbl);
    ctx.label(done_lbl); accs
}

/// B=4 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernel.
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4MoeIndirectGateUpSwiglu4Kernel { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
#[rustfmt::skip]
impl Qwen4MoeIndirectGateUpSwiglu4Kernel {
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
impl Kernel for Qwen4MoeIndirectGateUpSwiglu4Kernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_gate_up_swiglu4_q8_0" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts) = (self.n_embd, self.n_ff, self.num_experts);
        let blocks_per_row = n_embd / Q8_0_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (blocks_per_row * Q8_0_BLOCK_BYTES, checked_expert_bytes(n_ff, n_embd));
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x0_ptr").param(PtxType::U64, "x1_ptr").param(PtxType::U64, "x2_ptr").param(PtxType::U64, "x3_ptr")
            .param(PtxType::U64, "gate_exps_ptr").param(PtxType::U64, "up_exps_ptr").param(PtxType::U64, "top_ids_ptr")
            .param(PtxType::U64, "out0_ptr").param(PtxType::U64, "out1_ptr").param(PtxType::U64, "out2_ptr").param(PtxType::U64, "out3_ptr")
            .build(move |ctx| {
                let (cta_x, slot, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::CtaIdY), ctx.special_reg(PtxReg::TidX));
                let (warp, lane) = (ctx.shr_u32_imm(tid, 5), ctx.and_u32_imm(tid, 31));
                let rb = ctx.shl_u32_imm(cta_x, 2); let row = ctx.add_u32_reg(rb, warp);
                let n_ff_r = ctx.mov_u32_imm(n_ff); let oob = ctx.setp_ge_u32(row, n_ff_r); ctx.branch_if(oob, "exit");
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let s4 = ctx.mul_wide_u32(slot, 4);
                let id_a = ctx.add_u64(ids_ptr, s4); let eid = ctx.ld_global_u32(id_a);
                let n_exp_r = ctx.mov_u32_imm(num_experts); let inv = ctx.setp_ge_u32(eid, n_exp_r); ctx.branch_if(inv, "exit");
                let xs = [ctx.load_param_u64("x0_ptr"), ctx.load_param_u64("x1_ptr"), ctx.load_param_u64("x2_ptr"), ctx.load_param_u64("x3_ptr")];
                let gate_ptr = ctx.load_param_u64("gate_exps_ptr"); let up_ptr = ctx.load_param_u64("up_exps_ptr");
                let e_off = ctx.mul_wide_u32(eid, expert_bytes); let r_off = ctx.mul_wide_u32(row, row_bytes);
                let w_off = ctx.add_u64(e_off, r_off); let g_row = ctx.add_u64(gate_ptr, w_off); let u_row = ctx.add_u64(up_ptr, w_off);
                let (z0, n_blks) = (ctx.mov_u32_imm(0), ctx.mov_u32_imm(blocks_per_row));
                let gs = emit_q8_0_row_dot4(ctx, g_row, xs, z0, lane, n_blks, "g_loop", "g_done");
                let us = emit_q8_0_row_dot4(ctx, u_row, xs, z0, lane, n_blks, "u_loop", "u_done");
                let g_sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, gs[i]));
                let u_sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, us[i]));
                let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let outs = [ctx.load_param_u64("out0_ptr"), ctx.load_param_u64("out1_ptr"), ctx.load_param_u64("out2_ptr"), ctx.load_param_u64("out3_ptr")];
                let s_base = ctx.mul_u32(slot, n_ff); let o_idx = ctx.add_u32_reg(s_base, row); let o_off = ctx.mul_wide_u32(o_idx, 4);
                for i in 0..4 {
                    let sig = emit_sigmoid_f32(ctx, g_sums[i]); let silu = ctx.mul_f32(g_sums[i], sig);
                    let res = ctx.mul_f32(silu, u_sums[i]); let oa = ctx.add_u64(outs[i], o_off);
                    ctx.st_global_f32(oa, res);
                }
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// B=4 Weight-Reusing Q8_0 Indirect-Dispatch Top-K MoE Down+Shared Expert Kernel (broadcasts one scalar `shexp_gate_ptr` across all 4 tokens).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4MoeIndirectDownShared4Kernel { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
#[rustfmt::skip]
impl Qwen4MoeIndirectDownShared4Kernel {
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
impl Kernel for Qwen4MoeIndirectDownShared4Kernel {
    fn name(&self) -> &str { "qwen4_moe_indirect_down_shared4_q8_0" }
    fn build_ptx(&self) -> PtxKernel {
        let (n_embd, n_ff, num_experts, top_k) = (self.n_embd, self.n_ff, self.num_experts, self.top_k);
        let blocks_per_row = n_ff / Q8_0_BLOCK_SIZE;
        let (row_bytes, expert_bytes) = (blocks_per_row * Q8_0_BLOCK_BYTES, checked_expert_bytes(n_embd, n_ff));
        PtxKernel::new(self.name())
            .param(PtxType::U64, "hid0_ptr").param(PtxType::U64, "hid1_ptr").param(PtxType::U64, "hid2_ptr").param(PtxType::U64, "hid3_ptr")
            .param(PtxType::U64, "down_exps_ptr").param(PtxType::U64, "top_ids_ptr").param(PtxType::U64, "top_weights_ptr")
            .param(PtxType::U64, "shexp_hid0_ptr").param(PtxType::U64, "shexp_hid1_ptr").param(PtxType::U64, "shexp_hid2_ptr").param(PtxType::U64, "shexp_hid3_ptr")
            .param(PtxType::U64, "down_shexp_ptr").param(PtxType::U64, "shexp_gate_ptr")
            .param(PtxType::U64, "out0_ptr").param(PtxType::U64, "out1_ptr").param(PtxType::U64, "out2_ptr").param(PtxType::U64, "out3_ptr")
            .build(move |ctx| {
                let (cta_x, tid) = (ctx.special_reg(PtxReg::CtaIdX), ctx.special_reg(PtxReg::TidX));
                let (warp, lane) = (ctx.shr_u32_imm(tid, 5), ctx.and_u32_imm(tid, 31));
                let rb = ctx.shl_u32_imm(cta_x, 2); let row = ctx.add_u32_reg(rb, warp);
                let n_embd_r = ctx.mov_u32_imm(n_embd); let oob = ctx.setp_ge_u32(row, n_embd_r); ctx.branch_if(oob, "exit");
                let hids = [ctx.load_param_u64("hid0_ptr"), ctx.load_param_u64("hid1_ptr"), ctx.load_param_u64("hid2_ptr"), ctx.load_param_u64("hid3_ptr")];
                let down_ptr = ctx.load_param_u64("down_exps_ptr");
                let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let wts_ptr = ctx.load_param_u64("top_weights_ptr");
                let row_off = ctx.mul_wide_u32(row, row_bytes);
                let tots = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
                let (slot, top_k_r, n_exp_r, n_blks) = (ctx.mov_u32_imm(0), ctx.mov_u32_imm(top_k), ctx.mov_u32_imm(num_experts), ctx.mov_u32_imm(blocks_per_row));
                ctx.label("slot_loop");
                let s_done = ctx.setp_ge_u32(slot, top_k_r); ctx.branch_if(s_done, "shexp_start");
                let s4 = ctx.mul_wide_u32(slot, 4); let id_a = ctx.add_u64(ids_ptr, s4); let wt_a = ctx.add_u64(wts_ptr, s4);
                let eid = ctx.ld_global_u32(id_a); let inv = ctx.setp_ge_u32(eid, n_exp_r); ctx.branch_if(inv, "slot_next");
                let wt = ctx.ld_global_f32(wt_a); let e_off = ctx.mul_wide_u32(eid, expert_bytes); let w_off = ctx.add_u64(e_off, row_off);
                let w_row = ctx.add_u64(down_ptr, w_off); let x_base = ctx.mul_u32(slot, n_ff);
                let a = emit_q8_0_row_dot4(ctx, w_row, hids, x_base, lane, n_blks, "d_loop", "d_done");
                for i in 0..4 { ctx.fma_f32_inplace(tots[i], a[i], wt); }
                ctx.label("slot_next"); ctx.add_u32_inplace(slot, 1); ctx.branch("slot_loop");
                ctx.label("shexp_start");
                let shs = [ctx.load_param_u64("shexp_hid0_ptr"), ctx.load_param_u64("shexp_hid1_ptr"), ctx.load_param_u64("shexp_hid2_ptr"), ctx.load_param_u64("shexp_hid3_ptr")];
                let dsh_ptr = ctx.load_param_u64("down_shexp_ptr"); let sg_ptr = ctx.load_param_u64("shexp_gate_ptr");
                let sg = ctx.ld_global_f32(sg_ptr); let sh_row = ctx.add_u64(dsh_ptr, row_off); let z0 = ctx.mov_u32_imm(0);
                let sa = emit_q8_0_row_dot4(ctx, sh_row, shs, z0, lane, n_blks, "sh_loop", "sh_done");
                for i in 0..4 { ctx.fma_f32_inplace(tots[i], sa[i], sg); }
                let sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, tots[i]));
                let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let outs = [ctx.load_param_u64("out0_ptr"), ctx.load_param_u64("out1_ptr"), ctx.load_param_u64("out2_ptr"), ctx.load_param_u64("out3_ptr")];
                let r4 = ctx.mul_wide_u32(row, 4);
                for i in 0..4 { let oa = ctx.add_u64(outs[i], r4); ctx.st_global_f32(oa, sums[i]); }
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_moe_indirect_b4_tests.rs"]
mod tests;
