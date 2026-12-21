//! Q4-CUDA-09c (#8079): GB10 B=4 Weight-Reusing UD-Q4_K_M (`IQ4_XS` / `Q4_K` / `Q5_K`)
//! Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernels for K=3 MTP verification.

use crate::kernels::gdn::emit_sigmoid_f32;
use crate::kernels::quantize::Q5K_SUPER_BLOCK_BYTES;
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl, PtxSync};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

const SB_SIZE: u32 = 256;
const IQ4XS_SB_BYTES: u32 = 136;
const Q4K_SB_BYTES: u32 = 144;
#[rustfmt::skip]
const KVALUES_IQ4NL: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

#[rustfmt::skip]
const fn packed_codebook() -> [u32; 4] {
    let mut w = [0u32; 4]; let mut i = 0; while i < 16 { w[i / 4] |= ((KVALUES_IQ4NL[i] + 128) as u32) << (8 * (i % 4)); i += 1; } w
}
#[rustfmt::skip]
const fn checked_expert_bytes(rows: u32, cols: u32, sb_bytes: u32) -> u32 {
    let Some(rb) = (cols / SB_SIZE).checked_mul(sb_bytes) else { panic!("qwen4 ud moe row_bytes overflow"); };
    let Some(eb) = rows.checked_mul(rb) else { panic!("qwen4 ud moe expert_bytes overflow"); }; eb
}
#[rustfmt::skip]
fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, mut sum: VirtualReg) -> VirtualReg {
    for off in [16, 8, 4, 2, 1] { let o = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, o); } sum
}
#[rustfmt::skip]
fn load_k4_scales_mins(ctx: &mut KernelBuilder<'_>, sb_addr: VirtualReg, d: VirtualReg, dmin: VirtualReg) -> [(VirtualReg, VirtualReg); 8] {
    let mut s = [d; 12];
    for j in 0..12u32 { let oj = ctx.mov_u64_imm(u64::from(4 + j)); let aj = ctx.add_u64(sb_addr, oj); let uj = ctx.ld_global_u8(aj); s[j as usize] = ctx.cvt_u32_u8(uj); }
    let mut out = [(d, dmin); 8];
    for m in 0..8usize {
        let (sc_u32, mn_u32) = if m < 4 { (ctx.and_u32_imm(s[m], 0x3F), ctx.and_u32_imm(s[m + 4], 0x3F)) } else {
            let sc_lo = ctx.and_u32_imm(s[m + 4], 0x0F); let sc_hi0 = ctx.shr_u32_imm(s[m - 4], 6); let sc_hi = ctx.shl_u32_imm(sc_hi0, 4);
            let mn_lo = ctx.shr_u32_imm(s[m + 4], 4); let mn_hi0 = ctx.shr_u32_imm(s[m], 6); let mn_hi = ctx.shl_u32_imm(mn_hi0, 4);
            (ctx.or_u32(sc_lo, sc_hi), ctx.or_u32(mn_lo, mn_hi))
        };
        let sc_f = ctx.cvt_f32_u32(sc_u32); let mn_f = ctx.cvt_f32_u32(mn_u32); out[m] = (ctx.mul_f32(d, sc_f), ctx.mul_f32(dmin, mn_f));
    }
    out
}

#[rustfmt::skip]
fn emit_iq4_xs_row_dot4(ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], lane: VirtualReg, n_sbs: VirtualReg, lp: &str, dn: &str) -> [VirtualReg; 4] {
    let bk = packed_codebook();
    let (w0, w1, w2, w3) = (ctx.mov_u32_imm(bk[0]), ctx.mov_u32_imm(bk[1]), ctx.mov_u32_imm(bk[2]), ctx.mov_u32_imm(bk[3]));
    let (c128, c32, two_64, four_64) = (ctx.mov_f32_imm(128.0), ctx.mov_f32_imm(32.0), ctx.mov_u64_imm(2), ctx.mov_u64_imm(4));
    let jlow = ctx.and_u32_imm(lane, 15); let jhalf = ctx.shr_u32_imm(lane, 4);
    let nib_shift = ctx.shl_u32_imm(jhalf, 2); let jlow64 = ctx.cvt_u64_u32(jlow);
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let sb = ctx.mov_u32_imm(0); ctx.label(lp);
    let done = ctx.setp_ge_u32(sb, n_sbs); ctx.branch_if(done, dn);
    let sb_off = ctx.mul_wide_u32(sb, IQ4XS_SB_BYTES); let sb_addr = ctx.add_u64(w_row, sb_off);
    let d16 = ctx.ld_global_f16(sb_addr); let d = ctx.cvt_f32_f16(d16);
    let sh_addr = ctx.add_u64(sb_addr, two_64); let sh_u16 = ctx.ld_global_u16(sh_addr); let scales_h = ctx.cvt_u32_u16(sh_u16);
    let sl_addr = ctx.add_u64(sb_addr, four_64); let scales_l = ctx.ld_global_u32(sl_addr);
    let qs_base = ctx.add_u64(sb_addr, jlow64);
    let sb_col = ctx.shl_u32_imm(sb, 8); let col_base = ctx.add_u32_reg(sb_col, lane);
    for m in 0..8u32 {
        let ls_lo = ctx.bfe_u32(scales_l, 4 * m, 4); let hi2 = ctx.bfe_u32(scales_h, 2 * m, 2);
        let ls_hi = ctx.shl_u32_imm(hi2, 4); let ls = ctx.or_u32(ls_lo, ls_hi);
        let ls_f = ctx.cvt_f32_u32(ls); let ls_c = ctx.sub_f32(ls_f, c32); let dl = ctx.mul_f32(d, ls_c);
        let q_off = ctx.mov_u64_imm(u64::from(8 + 16 * m)); let q_addr = ctx.add_u64(qs_base, q_off);
        let q_u8 = ctx.ld_global_u8(q_addr); let q = ctx.cvt_u32_u8(q_u8);
        let nib = ctx.bfe_u32_reg(q, nib_shift, 4);
        let ge8 = ctx.setp_ge_u32_imm(nib, 8); let ge4 = ctx.setp_ge_u32_imm(nib, 4); let ge12 = ctx.setp_ge_u32_imm(nib, 12);
        let lo = ctx.selp_u32(ge4, w1, w0); let hi = ctx.selp_u32(ge12, w3, w2); let word = ctx.selp_u32(ge8, hi, lo);
        let sub = ctx.and_u32_imm(nib, 3); let bshift = ctx.shl_u32_imm(sub, 3);
        let biased = ctx.bfe_u32_reg(word, bshift, 8); let biased_f = ctx.cvt_f32_u32(biased);
        let kv = ctx.sub_f32(biased_f, c128); let val = ctx.mul_f32(dl, kv);
        let col = ctx.add_u32(col_base, 32 * m); let xoff = ctx.mul_wide_u32(col, 4);
        for i in 0..4 { let xa = ctx.add_u64(xs[i], xoff); let xv = ctx.ld_global_f32(xa); ctx.fma_f32_inplace(accs[i], val, xv); }
    }
    ctx.add_u32_inplace(sb, 1); ctx.branch(lp); ctx.label(dn); accs
}

#[rustfmt::skip]
fn emit_k4_row_dot4(ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], lane: VirtualReg, n_sbs: VirtualReg, lp: &str, dn: &str, is_q5k: bool) -> [VirtualReg; 4] {
    let (two_64, lane64) = (ctx.mov_u64_imm(2), ctx.cvt_u64_u32(lane));
    let (sb_bytes, qs_base_off) = if is_q5k { (Q5K_SUPER_BLOCK_BYTES, 48u32) } else { (Q4K_SB_BYTES, 16u32) };
    let sixteen_64 = ctx.mov_u64_imm(16); let qh_off64 = ctx.add_u64(lane64, sixteen_64);
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let sb = ctx.mov_u32_imm(0); ctx.label(lp);
    let done = ctx.setp_ge_u32(sb, n_sbs); ctx.branch_if(done, dn);
    let sb_off = ctx.mul_wide_u32(sb, sb_bytes); let sb_addr = ctx.add_u64(w_row, sb_off);
    let d16 = ctx.ld_global_f16(sb_addr); let d = ctx.cvt_f32_f16(d16);
    let dmin_a = ctx.add_u64(sb_addr, two_64); let dmin16 = ctx.ld_global_f16(dmin_a); let dmin = ctx.cvt_f32_f16(dmin16);
    let dm_pairs = load_k4_scales_mins(ctx, sb_addr, d, dmin);
    let qh_byte = if is_q5k { let qa = ctx.add_u64(sb_addr, qh_off64); let qu = ctx.ld_global_u8(qa); ctx.cvt_u32_u8(qu) } else { sb };
    let sb_col = ctx.shl_u32_imm(sb, 8); let col_base = ctx.add_u32_reg(sb_col, lane);
    for c in 0..4u32 {
        let qs_c = ctx.mov_u64_imm(u64::from(qs_base_off + c * 32)); let qs_off = ctx.add_u64(lane64, qs_c);
        let qs_a = ctx.add_u64(sb_addr, qs_off); let qs_u8 = ctx.ld_global_u8(qs_a); let qs_32 = ctx.cvt_u32_u8(qs_u8);
        for half in 0..2u32 {
            let m = c * 2 + half; let (ds, dm) = dm_pairs[m as usize];
            let ql = ctx.bfe_u32(qs_32, 4 * half, 4);
            let q = if is_q5k { let qh = ctx.bfe_u32(qh_byte, m, 1); let qh4 = ctx.shl_u32_imm(qh, 4); ctx.or_u32(ql, qh4) } else { ql };
            let qf = ctx.cvt_f32_u32(q); let dq = ctx.mul_f32(ds, qf); let val = ctx.sub_f32(dq, dm);
            let col = ctx.add_u32(col_base, 32 * m); let xoff = ctx.mul_wide_u32(col, 4);
            for i in 0..4 { let xa = ctx.add_u64(xs[i], xoff); let xv = ctx.ld_global_f32(xa); ctx.fma_f32_inplace(accs[i], val, xv); }
        }
    }
    ctx.add_u32_inplace(sb, 1); ctx.branch(lp); ctx.label(dn); accs
}

#[rustfmt::skip]
#[provable_contracts_macros::contract(
    "ptx-codegen-safety-v1",
    equation = "target_directive_present"
)]
fn build_gu4_ptx(kname: &str, n_embd: u32, n_ff: u32, num_experts: u32, sb_bytes: u32, kind: u8) -> PtxKernel {
    let sbs = n_embd / SB_SIZE; let row_bytes = sbs * sb_bytes; let expert_bytes = checked_expert_bytes(n_ff, n_embd, sb_bytes);
    PtxKernel::new(kname)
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
            let n_sbs = ctx.mov_u32_imm(sbs);
            let (gs, us) = match kind {
                0 => (emit_iq4_xs_row_dot4(ctx, g_row, xs, lane, n_sbs, "g_loop", "g_done"), emit_iq4_xs_row_dot4(ctx, u_row, xs, lane, n_sbs, "u_loop", "u_done")),
                1 => (emit_k4_row_dot4(ctx, g_row, xs, lane, n_sbs, "g_loop", "g_done", false), emit_k4_row_dot4(ctx, u_row, xs, lane, n_sbs, "u_loop", "u_done", false)),
                _ => (emit_k4_row_dot4(ctx, g_row, xs, lane, n_sbs, "g_loop", "g_done", true), emit_k4_row_dot4(ctx, u_row, xs, lane, n_sbs, "u_loop", "u_done", true)),
            };
            let g_sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, gs[i]));
            let u_sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, us[i]));
            let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
            let outs = [ctx.load_param_u64("out0_ptr"), ctx.load_param_u64("out1_ptr"), ctx.load_param_u64("out2_ptr"), ctx.load_param_u64("out3_ptr")];
            let sb0 = ctx.mul_u32(slot, n_ff); let oi = ctx.add_u32_reg(sb0, row); let o_off = ctx.mul_wide_u32(oi, 4);
            for i in 0..4 {
                let sig = emit_sigmoid_f32(ctx, g_sums[i]); let silu = ctx.mul_f32(g_sums[i], sig);
                let res = ctx.mul_f32(silu, u_sums[i]); let oa = ctx.add_u64(outs[i], o_off);
                ctx.st_global_f32(oa, res);
            }
            ctx.label("exit"); ctx.ret();
        })
}

macro_rules! define_ud_gu4_kernel {
    ($doc:expr, $name:ident, $kname:expr, $sb_bytes:expr, $kind:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        #[rustfmt::skip]
        pub struct $name { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
        #[rustfmt::skip]
        impl $name {
            #[must_use]
            pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
                assert!(n_embd > 0 && n_embd % SB_SIZE == 0, "n_embd must be positive multiple of 256");
                assert!(n_ff > 0 && num_experts > 0 && top_k > 0 && top_k <= 65535, "invalid MoE dims");
                assert!(top_k.checked_mul(n_ff).is_some(), "top_k * n_ff overflow");
                let _ = checked_expert_bytes(n_ff, n_embd, $sb_bytes);
                Self { n_embd, n_ff, num_experts, top_k }
            }
            #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_ff.div_ceil(4), self.top_k, 1) }
            #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
        }
        impl Kernel for $name {
            fn name(&self) -> &str { $kname }
            fn build_ptx(&self) -> PtxKernel { build_gu4_ptx($kname, self.n_embd, self.n_ff, self.num_experts, $sb_bytes, $kind) }
        }
    };
}

#[rustfmt::skip]
define_ud_gu4_kernel!("B=4 Weight-Reusing IQ4_XS Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernel.", Qwen4MoeIndirectGateUpSwigluIq4xs4Kernel, "qwen4_moe_indirect_gate_up_swiglu4_iq4_xs", IQ4XS_SB_BYTES, 0);
#[rustfmt::skip]
define_ud_gu4_kernel!("B=4 Weight-Reusing Q4_K Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernel.", Qwen4MoeIndirectGateUpSwigluQ4k4Kernel, "qwen4_moe_indirect_gate_up_swiglu4_q4_k", Q4K_SB_BYTES, 1);
#[rustfmt::skip]
define_ud_gu4_kernel!("B=4 Weight-Reusing Q5_K Indirect-Dispatch Top-K MoE Gate+Up SwiGLU Kernel.", Qwen4MoeIndirectGateUpSwigluQ5k4Kernel, "qwen4_moe_indirect_gate_up_swiglu4_q5_k", Q5K_SUPER_BLOCK_BYTES, 2);

#[cfg(test)]
#[path = "qwen4_moe_indirect_ud_gu4_tests.rs"]
mod tests;
