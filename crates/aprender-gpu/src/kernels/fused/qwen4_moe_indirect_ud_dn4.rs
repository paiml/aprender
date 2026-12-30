//! Q4-CUDA-09d (#8079): GB10 B=4 Weight-Reusing UD-Q4_K_M (`Q5_K` / `Q6_K` Down + `Q8_0` Shared Expert)
//! Indirect-Dispatch Top-K MoE Down+Shared Kernels for K=3 MTP verification.

use crate::kernels::quantize::{
    Q5K_SUPER_BLOCK_BYTES, Q6K_SUPER_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE,
};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl, PtxSync};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

const SB_SIZE: u32 = 256;

#[rustfmt::skip]
const fn checked_expert_bytes(rows: u32, cols: u32, sb_bytes: u32) -> u32 {
    let Some(rb) = (cols / SB_SIZE).checked_mul(sb_bytes) else { panic!("qwen4 ud down row_bytes overflow"); };
    let Some(eb) = rows.checked_mul(rb) else { panic!("qwen4 ud down expert_bytes overflow"); }; eb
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
            let sc = ctx.or_u32(sc_lo, sc_hi);
            let mn_lo = ctx.shr_u32_imm(s[m + 4], 4); let mn_hi0 = ctx.shr_u32_imm(s[m], 6); let mn_hi = ctx.shl_u32_imm(mn_hi0, 4);
            (sc, ctx.or_u32(mn_lo, mn_hi))
        };
        let sc_f = ctx.cvt_f32_u32(sc_u32); let mn_f = ctx.cvt_f32_u32(mn_u32); out[m] = (ctx.mul_f32(d, sc_f), ctx.mul_f32(dmin, mn_f));
    }
    out
}

#[rustfmt::skip]
fn emit_q5_k_row_dot4(ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], x_base: VirtualReg, lane: VirtualReg, n_sbs: VirtualReg, lp: &str, dn: &str) -> [VirtualReg; 4] {
    let (two_64, lane64, sixteen_64) = (ctx.mov_u64_imm(2), ctx.cvt_u64_u32(lane), ctx.mov_u64_imm(16));
    let qh_off64 = ctx.add_u64(lane64, sixteen_64);
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let sb = ctx.mov_u32_imm(0); ctx.label(lp);
    let done = ctx.setp_ge_u32(sb, n_sbs); ctx.branch_if(done, dn);
    let sb_off = ctx.mul_wide_u32(sb, Q5K_SUPER_BLOCK_BYTES); let sb_addr = ctx.add_u64(w_row, sb_off);
    let d16 = ctx.ld_global_f16(sb_addr); let d = ctx.cvt_f32_f16(d16);
    let dmin_a = ctx.add_u64(sb_addr, two_64); let dmin16 = ctx.ld_global_f16(dmin_a); let dmin = ctx.cvt_f32_f16(dmin16);
    let dm_pairs = load_k4_scales_mins(ctx, sb_addr, d, dmin);
    let qh_a = ctx.add_u64(sb_addr, qh_off64); let qh_u8 = ctx.ld_global_u8(qh_a); let qh_byte = ctx.cvt_u32_u8(qh_u8);
    let sb_col = ctx.shl_u32_imm(sb, 8); let col_base = ctx.add_u32_reg(sb_col, lane);
    for c in 0..4u32 {
        let qs_c = ctx.mov_u64_imm(u64::from(48 + c * 32)); let qs_off = ctx.add_u64(lane64, qs_c);
        let qs_a = ctx.add_u64(sb_addr, qs_off); let qs_u8 = ctx.ld_global_u8(qs_a); let qs_32 = ctx.cvt_u32_u8(qs_u8);
        for half in 0..2u32 {
            let m = c * 2 + half; let (ds, dm) = dm_pairs[m as usize];
            let ql = ctx.bfe_u32(qs_32, 4 * half, 4); let qh = ctx.bfe_u32(qh_byte, m, 1);
            let qh4 = ctx.shl_u32_imm(qh, 4); let q5 = ctx.or_u32(ql, qh4);
            let q5_f = ctx.cvt_f32_u32(q5); let dq = ctx.mul_f32(ds, q5_f); let val = ctx.sub_f32(dq, dm);
            let col = ctx.add_u32(col_base, 32 * m); let xi = ctx.add_u32_reg(x_base, col); let xoff = ctx.mul_wide_u32(xi, 4);
            for i in 0..4 { let xa = ctx.add_u64(xs[i], xoff); let xv = ctx.ld_global_f32(xa); ctx.fma_f32_inplace(accs[i], val, xv); }
        }
    }
    ctx.add_u32_inplace(sb, 1); ctx.branch(lp); ctx.label(dn); accs
}

#[rustfmt::skip]
fn emit_q6_k_row_dot4(ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], x_base: VirtualReg, lane: VirtualReg, n_sbs: VirtualReg, lp: &str, dn: &str) -> [VirtualReg; 4] {
    let (d_off64, lane64) = (ctx.mov_u64_imm(208), ctx.cvt_u64_u32(lane));
    let is_u32 = ctx.shr_u32_imm(lane, 4); let is_64 = ctx.cvt_u64_u32(is_u32);
    let (c128, c32) = (ctx.mov_f32_imm(128.0), ctx.mov_f32_imm(32.0));
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let sb = ctx.mov_u32_imm(0); ctx.label(lp);
    let done = ctx.setp_ge_u32(sb, n_sbs); ctx.branch_if(done, dn);
    let sb_off = ctx.mul_wide_u32(sb, Q6K_SUPER_BLOCK_BYTES); let sb_addr = ctx.add_u64(w_row, sb_off);
    let d_a = ctx.add_u64(sb_addr, d_off64); let d16 = ctx.ld_global_f16(d_a); let d = ctx.cvt_f32_f16(d16);
    let sb_col = ctx.shl_u32_imm(sb, 8); let col_base = ctx.add_u32_reg(sb_col, lane);
    for n_idx in 0..2u32 {
        let qh_c = ctx.mov_u64_imm(u64::from(128 + 32 * n_idx)); let qh_o = ctx.add_u64(lane64, qh_c); let qh_a = ctx.add_u64(sb_addr, qh_o); let qh_u8 = ctx.ld_global_u8(qh_a); let qh_32 = ctx.cvt_u32_u8(qh_u8);
        let ql0_c = ctx.mov_u64_imm(u64::from(64 * n_idx)); let ql0_o = ctx.add_u64(lane64, ql0_c); let ql0_a = ctx.add_u64(sb_addr, ql0_o); let ql0_u8 = ctx.ld_global_u8(ql0_a); let ql0_32 = ctx.cvt_u32_u8(ql0_u8);
        let ql1_c = ctx.mov_u64_imm(u64::from(64 * n_idx + 32)); let ql1_o = ctx.add_u64(lane64, ql1_c); let ql1_a = ctx.add_u64(sb_addr, ql1_o); let ql1_u8 = ctx.ld_global_u8(ql1_a); let ql1_32 = ctx.cvt_u32_u8(ql1_u8);
        for grp in 0..4u32 {
            let m = n_idx * 4 + grp;
            let sc_b0 = ctx.mov_u64_imm(u64::from(192 + 8 * n_idx + 2 * grp)); let sc_o = ctx.add_u64(sc_b0, is_64); let sc_a = ctx.add_u64(sb_addr, sc_o); let sc_u8 = ctx.ld_global_u8(sc_a); let sc_u32 = ctx.cvt_u32_u8(sc_u8);
            let sc_b = ctx.add_u32(sc_u32, 128); let sc_m = ctx.and_u32_imm(sc_b, 0xFF); let sc_f0 = ctx.cvt_f32_u32(sc_m); let sc_f = ctx.sub_f32(sc_f0, c128);
            let ql_src = if grp == 1 || grp == 3 { ql1_32 } else { ql0_32 };
            let ql = ctx.bfe_u32(ql_src, if grp >= 2 { 4 } else { 0 }, 4); let qh = ctx.bfe_u32(qh_32, 2 * grp, 2); let qh4 = ctx.shl_u32_imm(qh, 4); let q6 = ctx.or_u32(ql, qh4);
            let q6_f0 = ctx.cvt_f32_u32(q6); let q6_f = ctx.sub_f32(q6_f0, c32); let ds = ctx.mul_f32(d, sc_f); let val = ctx.mul_f32(ds, q6_f);
            let col = ctx.add_u32(col_base, 32 * m); let xi = ctx.add_u32_reg(x_base, col); let xoff = ctx.mul_wide_u32(xi, 4);
            for i in 0..4 { let xa = ctx.add_u64(xs[i], xoff); let xv = ctx.ld_global_f32(xa); ctx.fma_f32_inplace(accs[i], val, xv); }
        }
    }
    ctx.add_u32_inplace(sb, 1); ctx.branch(lp); ctx.label(dn); accs
}

#[rustfmt::skip]
fn emit_q8_0_shexp_dot4(ctx: &mut KernelBuilder<'_>, w_row: VirtualReg, xs: [VirtualReg; 4], lane: VirtualReg, n_blks: VirtualReg) -> [VirtualReg; 4] {
    let (grp, sub) = (ctx.shr_u32_imm(lane, 3), ctx.and_u32_imm(lane, 7));
    let sub4 = ctx.shl_u32_imm(sub, 2); let qs_off = ctx.add_u32(sub4, 2);
    let (qs_off_64, two_64, c128) = (ctx.cvt_u64_u32(qs_off), ctx.mov_u64_imm(2), ctx.mov_f32_imm(128.0));
    let accs = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
    let blk = ctx.add_u32(grp, 0); ctx.label("sh_loop");
    let done = ctx.setp_ge_u32(blk, n_blks); ctx.branch_if(done, "sh_done");
    let boff = ctx.mul_wide_u32(blk, Q8_0_BLOCK_BYTES); let baddr = ctx.add_u64(w_row, boff);
    let d16 = ctx.ld_global_f16(baddr); let d = ctx.cvt_f32_f16(d16);
    let qa0 = ctx.add_u64(baddr, qs_off_64); let qa2 = ctx.add_u64(qa0, two_64);
    let (p0, p1) = (ctx.ld_global_u16(qa0), ctx.ld_global_u16(qa2)); let (p0u, p1u) = (ctx.cvt_u32_u16(p0), ctx.cvt_u32_u16(p1));
    let b0 = ctx.add_u32(p0u, 128); let b0x = ctx.and_u32_imm(b0, 0xFF); let b1h = ctx.shr_u32_imm(p0u, 8); let b1 = ctx.add_u32(b1h, 128); let b1x = ctx.and_u32_imm(b1, 0xFF);
    let b2 = ctx.add_u32(p1u, 128); let b2x = ctx.and_u32_imm(b2, 0xFF); let b3h = ctx.shr_u32_imm(p1u, 8); let b3 = ctx.add_u32(b3h, 128); let b3x = ctx.and_u32_imm(b3, 0xFF);
    let (f0u, f1u, f2u, f3u) = (ctx.cvt_f32_u32(b0x), ctx.cvt_f32_u32(b1x), ctx.cvt_f32_u32(b2x), ctx.cvt_f32_u32(b3x));
    let (f0, f1, f2, f3) = (ctx.sub_f32(f0u, c128), ctx.sub_f32(f1u, c128), ctx.sub_f32(f2u, c128), ctx.sub_f32(f3u, c128));
    let kb = ctx.shl_u32_imm(blk, 5); let ki = ctx.add_u32_reg(kb, sub4); let xoff = ctx.mul_wide_u32(ki, 4);
    for i in 0..4 {
        let xa = ctx.add_u64(xs[i], xoff); let [x0, x1, x2, x3] = ctx.ld_global_f32_v4(xa);
        let s = ctx.mul_f32(f0, x0); ctx.fma_f32_inplace(s, f1, x1); ctx.fma_f32_inplace(s, f2, x2); ctx.fma_f32_inplace(s, f3, x3); ctx.fma_f32_inplace(accs[i], s, d);
    }
    ctx.add_u32_inplace(blk, 4); ctx.branch("sh_loop"); ctx.label("sh_done"); accs
}

#[rustfmt::skip]
fn build_dn4_ptx(kname: &str, n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, sb_bytes: u32, is_q6k: bool) -> PtxKernel {
    let sbs = n_ff / SB_SIZE; let row_bytes = sbs * sb_bytes; let exp_bytes = checked_expert_bytes(n_embd, n_ff, sb_bytes);
    let q8_blks = n_ff / Q8_0_BLOCK_SIZE; let q8_row_bytes = q8_blks * Q8_0_BLOCK_BYTES;
    PtxKernel::new(kname)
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
            let down_ptr = ctx.load_param_u64("down_exps_ptr"); let ids_ptr = ctx.load_param_u64("top_ids_ptr"); let wts_ptr = ctx.load_param_u64("top_weights_ptr");
            let row_off = ctx.mul_wide_u32(row, row_bytes); let tots = [ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0)];
            let (slot, top_k_r, n_exp_r, n_sbs) = (ctx.mov_u32_imm(0), ctx.mov_u32_imm(top_k), ctx.mov_u32_imm(num_experts), ctx.mov_u32_imm(sbs));
            ctx.label("slot_loop"); let s_done = ctx.setp_ge_u32(slot, top_k_r); ctx.branch_if(s_done, "shexp_start");
            let s4 = ctx.mul_wide_u32(slot, 4); let id_a = ctx.add_u64(ids_ptr, s4); let wt_a = ctx.add_u64(wts_ptr, s4);
            let eid = ctx.ld_global_u32(id_a); let inv = ctx.setp_ge_u32(eid, n_exp_r); ctx.branch_if(inv, "slot_next");
            let wt = ctx.ld_global_f32(wt_a); let e_off = ctx.mul_wide_u32(eid, exp_bytes); let w_off = ctx.add_u64(e_off, row_off);
            let w_row = ctx.add_u64(down_ptr, w_off); let x_base = ctx.mul_u32(slot, n_ff);
            let a = if is_q6k { emit_q6_k_row_dot4(ctx, w_row, hids, x_base, lane, n_sbs, "d_loop", "d_done") } else { emit_q5_k_row_dot4(ctx, w_row, hids, x_base, lane, n_sbs, "d_loop", "d_done") };
            for i in 0..4 { ctx.fma_f32_inplace(tots[i], a[i], wt); }
            ctx.label("slot_next"); ctx.add_u32_inplace(slot, 1); ctx.branch("slot_loop"); ctx.label("shexp_start");
            let shs = [ctx.load_param_u64("shexp_hid0_ptr"), ctx.load_param_u64("shexp_hid1_ptr"), ctx.load_param_u64("shexp_hid2_ptr"), ctx.load_param_u64("shexp_hid3_ptr")];
            let dsh_ptr = ctx.load_param_u64("down_shexp_ptr"); let sg_ptr = ctx.load_param_u64("shexp_gate_ptr"); let sg = ctx.ld_global_f32(sg_ptr);
            let q8_off = ctx.mul_wide_u32(row, q8_row_bytes); let sh_row = ctx.add_u64(dsh_ptr, q8_off); let n_q8 = ctx.mov_u32_imm(q8_blks);
            let sa = emit_q8_0_shexp_dot4(ctx, sh_row, shs, lane, n_q8); for i in 0..4 { ctx.fma_f32_inplace(tots[i], sa[i], sg); }
            let sums: [VirtualReg; 4] = std::array::from_fn(|i| warp_reduce_sum(ctx, tots[i]));
            let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
            let outs = [ctx.load_param_u64("out0_ptr"), ctx.load_param_u64("out1_ptr"), ctx.load_param_u64("out2_ptr"), ctx.load_param_u64("out3_ptr")];
            let r4 = ctx.mul_wide_u32(row, 4); for i in 0..4 { let oa = ctx.add_u64(outs[i], r4); ctx.st_global_f32(oa, sums[i]); }
            ctx.label("exit"); ctx.ret();
        })
}

macro_rules! define_ud_dn4_kernel {
    ($doc:expr, $name:ident, $kname:expr, $sb_bytes:expr, $is_q6k:expr) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        #[rustfmt::skip]
        pub struct $name { n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32 }
        #[rustfmt::skip]
        impl $name {
            #[must_use]
            pub const fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32) -> Self {
                assert!(n_ff > 0 && n_ff % SB_SIZE == 0, "n_ff must be positive multiple of 256");
                assert!(n_embd > 0 && num_experts > 0 && top_k > 0, "invalid MoE dims");
                assert!(top_k.checked_mul(n_ff).is_some(), "top_k * n_ff overflow");
                let _ = checked_expert_bytes(n_embd, n_ff, $sb_bytes);
                let Some(q8_rb) = (n_ff / Q8_0_BLOCK_SIZE).checked_mul(Q8_0_BLOCK_BYTES) else { panic!("q8 row_bytes overflow"); };
                assert!(n_embd.checked_mul(q8_rb).is_some(), "q8 shexp_bytes overflow");
                Self { n_embd, n_ff, num_experts, top_k }
            }
            #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_embd.div_ceil(4), 1, 1) }
            #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (128, 1, 1) }
        }
        impl Kernel for $name {
            fn name(&self) -> &str { $kname }
            fn build_ptx(&self) -> PtxKernel { build_dn4_ptx($kname, self.n_embd, self.n_ff, self.num_experts, self.top_k, $sb_bytes, $is_q6k) }
        }
    };
}

#[rustfmt::skip]
define_ud_dn4_kernel!("B=4 Weight-Reusing Q5_K Indirect-Dispatch Top-K MoE Down + Q8_0 Shared Expert Kernel (broadcasts one scalar `shexp_gate_ptr` across all 4 tokens).", Qwen4MoeIndirectDownSharedQ5k4Kernel, "qwen4_moe_indirect_down_shared4_q5_k", Q5K_SUPER_BLOCK_BYTES, false);
#[rustfmt::skip]
define_ud_dn4_kernel!("B=4 Weight-Reusing Q6_K Indirect-Dispatch Top-K MoE Down + Q8_0 Shared Expert Kernel (broadcasts one scalar `shexp_gate_ptr` across all 4 tokens).", Qwen4MoeIndirectDownSharedQ6k4Kernel, "qwen4_moe_indirect_down_shared4_q6_k", Q6K_SUPER_BLOCK_BYTES, true);

#[cfg(test)]
#[path = "qwen4_moe_indirect_ud_dn4_tests.rs"]
mod tests;
