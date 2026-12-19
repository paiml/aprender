//! GB10 B=2 Tiled GDN Recurrent State Update & Vectorized F32 Router GEMV Kernels (#8079).
//!
//! - `Qwen4FusedGdnDecode2Kernel`: 128-block tiled (`grid = (nv, dv/32, 1)`, `block = (32, 1, 1)`)
//!   2-step algebraic GDN recurrence reading/writing per-head `[dv, dk]` state ONCE for 2 tokens,
//!   using `v4.f32` loads and branchless numerically-stable `softplus(x) = max(x,0) + ln(1+exp(-|x|))`.
//! - `Qwen4F32GemvV4Kernel`: 128-bit `v4.f32` F32 GEMV for MoE router (`ffn_gate_inp`).

use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Branchless numerically-stable softplus + decay/beta computation for one GDN step.
#[rustfmt::skip]
fn emit_gdn_decay_beta(
    ctx: &mut KernelBuilder<'_>,
    al_param: &str, br_param: &str, h_off: VirtualReg,
    dt_v: VirtualReg, a_v: VirtualReg,
    zero: VirtualReg, one: VirtualReg, log2e: VirtualReg, ln2: VirtualReg,
) -> (VirtualReg, VirtualReg) {
    let al_p = ctx.load_param_u64(al_param); let br_p = ctx.load_param_u64(br_param);
    let al_a = ctx.add_u64(al_p, h_off); let br_a = ctx.add_u64(br_p, h_off);
    let al = ctx.ld_global_f32(al_a); let br = ctx.ld_global_f32(br_a);
    let x_sp = ctx.add_f32(al, dt_v); let ax = ctx.abs_f32(x_sp); let nax = ctx.sub_f32(zero, ax);
    let e_sp = ctx.mul_f32(nax, log2e); let ex = ctx.ex2_f32(e_sp); let p1 = ctx.add_f32(ex, one);
    let lg = ctx.lg2_f32(p1); let ln_v = ctx.mul_f32(lg, ln2);
    let mx = ctx.max_f32(x_sp, zero); let sp = ctx.add_f32(mx, ln_v);
    let ga = ctx.mul_f32(sp, a_v); let ga2 = ctx.mul_f32(ga, log2e); let dec = ctx.ex2_f32(ga2);
    let nb = ctx.sub_f32(zero, br); let nb2 = ctx.mul_f32(nb, log2e); let eb = ctx.ex2_f32(nb2);
    let db = ctx.add_f32(one, eb); let beta = ctx.rcp_f32(db);
    (dec, beta)
}

/// Vectorized 128-bit `v4.f32` F32 GEMV for MoE router (`ffn_gate_inp [n, k]`, 1 warp/CTA).
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4F32GemvV4Kernel { k: u32, n: u32 }
#[rustfmt::skip]
impl Qwen4F32GemvV4Kernel {
    #[must_use] pub const fn new(k: u32, n: u32) -> Self { assert!(k > 0 && k % 4 == 0, "k must be positive multiple of 4"); assert!(n > 0, "n must be positive"); Self { k, n } }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n, 1, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4F32GemvV4Kernel {
    fn name(&self) -> &str { "qwen4_f32_gemv_v4" }
    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "y_ptr").param(PtxType::U64, "a_ptr").param(PtxType::U64, "x_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .build(|ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let n_dim = ctx.load_param_u32("n_dim");
                let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
                let k_dim = ctx.load_param_u32("k_dim");
                let y_ptr = ctx.load_param_u64("y_ptr"); let a_ptr = ctx.load_param_u64("a_ptr"); let x_ptr = ctx.load_param_u64("x_ptr");
                let row_elems = ctx.mul_wide_u32_reg(row, k_dim); let row_bytes = ctx.mul_u64(row_elems, 4);
                let a_row = ctx.add_u64(a_ptr, row_bytes);
                let acc = ctx.mov_f32_imm(0.0); let j = ctx.shl_u32_imm(lane, 2);
                ctx.label("k_loop");
                let done = ctx.setp_ge_u32(j, k_dim); ctx.branch_if(done, "k_end");
                let j_off = ctx.mul_wide_u32(j, 4); let aa = ctx.add_u64(a_row, j_off); let xa = ctx.add_u64(x_ptr, j_off);
                let [a0, a1, a2, a3] = ctx.ld_global_f32_v4(aa); let [x0, x1, x2, x3] = ctx.ld_global_f32_v4(xa);
                ctx.fma_f32_inplace(acc, a0, x0); ctx.fma_f32_inplace(acc, a1, x1);
                ctx.fma_f32_inplace(acc, a2, x2); ctx.fma_f32_inplace(acc, a3, x3);
                ctx.add_u32_inplace(j, 128); ctx.branch("k_loop");
                ctx.label("k_end");
                for off in [16u32, 8, 4, 2, 1] {
                    let t = ctx.shfl_down_f32(acc, off, 0xFFFF_FFFF); ctx.add_f32_inplace(acc, t);
                }
                let one = ctx.mov_u32_imm(1); let is_l0 = ctx.setp_lt_u32(lane, one); ctx.branch_if_not(is_l0, "exit");
                let y_off = ctx.mul_wide_u32(row, 4); let ya = ctx.add_u64(y_ptr, y_off);
                ctx.st_global_f32(ya, acc);
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// Tiled B=2 GDN recurrent state update: `grid = (nv, dv/32, 1)`, `block = (32, 1, 1)`.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedGdnDecode2Kernel { num_k_heads: u32, head_k_dim: u32, num_v_heads: u32, head_v_dim: u32 }
#[rustfmt::skip]
impl Qwen4FusedGdnDecode2Kernel {
    #[must_use]
    pub const fn new(nk: u32, dk: u32, nv: u32, dv: u32) -> Self {
        assert!(nk > 0 && dk > 0 && dk % 4 == 0, "nk > 0 and dk positive multiple of 4 required");
        assert!(nv > 0 && dv > 0 && dv % 32 == 0, "nv > 0 and dv positive multiple of 32 required");
        assert!(dk.checked_mul(4).is_some(), "dk * 4 overflow");
        assert!(nv.checked_mul(dv).is_some(), "nv * dv overflow");
        assert!(dv / 32 <= 65535, "dv/32 exceeds gridDim.y");
        Self { num_k_heads: nk, head_k_dim: dk, num_v_heads: nv, head_v_dim: dv }
    }
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.num_v_heads, self.head_v_dim / 32, 1) }
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
}

#[rustfmt::skip]
impl Kernel for Qwen4FusedGdnDecode2Kernel {
    fn name(&self) -> &str { "qwen4_fused_gdn_decode2_tiled" }
    fn build_ptx(&self) -> PtxKernel {
        let (nk, dk, dv) = (self.num_k_heads, self.head_k_dim, self.head_v_dim);
        let scale = 1.0f32 / (dk as f32).sqrt();
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q0_ptr").param(PtxType::U64, "k0_ptr").param(PtxType::U64, "v0_ptr")
            .param(PtxType::U64, "al0_ptr").param(PtxType::U64, "br0_ptr")
            .param(PtxType::U64, "q1_ptr").param(PtxType::U64, "k1_ptr").param(PtxType::U64, "v1_ptr")
            .param(PtxType::U64, "al1_ptr").param(PtxType::U64, "br1_ptr")
            .param(PtxType::U64, "dt_ptr").param(PtxType::U64, "a_ptr").param(PtxType::U64, "state_ptr")
            .param(PtxType::U64, "o0_ptr").param(PtxType::U64, "o1_ptr")
            .build(move |ctx| {
                let h = ctx.special_reg(PtxReg::CtaIdX); let tile = ctx.special_reg(PtxReg::CtaIdY); let tid = ctx.special_reg(PtxReg::TidX);
                let t32 = ctx.shl_u32_imm(tile, 5); let j = ctx.add_u32_reg(t32, tid);
                let nk_r = ctx.mov_u32_imm(nk); let kh = ctx.rem_u32_reg(h, nk_r);
                let kh_off = ctx.mul_wide_u32(kh, dk * 4); let h_off = ctx.mul_wide_u32(h, 4);
                let hv_idx = ctx.mul_u32(h, dv); let v_idx = ctx.add_u32_reg(hv_idx, j); let v_off = ctx.mul_wide_u32(v_idx, 4);
                let st_row_idx = ctx.mul_wide_u32(v_idx, dk * 4);
                let state_ptr = ctx.load_param_u64("state_ptr"); let st_row = ctx.add_u64(state_ptr, st_row_idx);
                let dt_ptr = ctx.load_param_u64("dt_ptr"); let a_ptr = ctx.load_param_u64("a_ptr");
                let dt_a = ctx.add_u64(dt_ptr, h_off); let a_a = ctx.add_u64(a_ptr, h_off);
                let dt_v = ctx.ld_global_f32(dt_a); let a_v = ctx.ld_global_f32(a_a);
                let log2e = ctx.mov_f32_imm(std::f32::consts::LOG2_E); let ln2 = ctx.mov_f32_imm(std::f32::consts::LN_2);
                let zero = ctx.mov_f32_imm(0.0); let one = ctx.mov_f32_imm(1.0); let scale_r = ctx.mov_f32_imm(scale);
                let (dec0, beta0) = emit_gdn_decay_beta(ctx, "al0_ptr", "br0_ptr", h_off, dt_v, a_v, zero, one, log2e, ln2);
                let (dec1, beta1) = emit_gdn_decay_beta(ctx, "al1_ptr", "br1_ptr", h_off, dt_v, a_v, zero, one, log2e, ln2);
                let q0_b = ctx.load_param_u64("q0_ptr"); let k0_b = ctx.load_param_u64("k0_ptr");
                let q1_b = ctx.load_param_u64("q1_ptr"); let k1_b = ctx.load_param_u64("k1_ptr");
                let v0_b = ctx.load_param_u64("v0_ptr"); let v1_b = ctx.load_param_u64("v1_ptr");
                let q0_p = ctx.add_u64(q0_b, kh_off); let k0_p = ctx.add_u64(k0_b, kh_off);
                let q1_p = ctx.add_u64(q1_b, kh_off); let k1_p = ctx.add_u64(k1_b, kh_off);
                let v0_a = ctx.add_u64(v0_b, v_off); let v1_a = ctx.add_u64(v1_b, v_off);
                let v0 = ctx.ld_global_f32(v0_a); let v1 = ctx.ld_global_f32(v1_a);
                let dk_r = ctx.mov_u32_imm(dk);
                let kv0 = ctx.mov_f32_imm(0.0); let s_k1 = ctx.mov_f32_imm(0.0); let k0_k1 = ctx.mov_f32_imm(0.0);
                let i = ctx.mov_u32_imm(0);
                ctx.label("p1_loop");
                let d1 = ctx.setp_ge_u32(i, dk_r); ctx.branch_if(d1, "p1_end");
                let io = ctx.mul_wide_u32(i, 4); let sa = ctx.add_u64(st_row, io);
                let k0a = ctx.add_u64(k0_p, io); let k1a = ctx.add_u64(k1_p, io);
                let [s0, s1, s2, s3] = ctx.ld_global_f32_v4(sa);
                let [ka0, ka1, ka2, ka3] = ctx.ld_global_f32_v4(k0a); let [kb0, kb1, kb2, kb3] = ctx.ld_global_f32_v4(k1a);
                ctx.fma_f32_inplace(kv0, s0, ka0); ctx.fma_f32_inplace(kv0, s1, ka1); ctx.fma_f32_inplace(kv0, s2, ka2); ctx.fma_f32_inplace(kv0, s3, ka3);
                ctx.fma_f32_inplace(s_k1, s0, kb0); ctx.fma_f32_inplace(s_k1, s1, kb1); ctx.fma_f32_inplace(s_k1, s2, kb2); ctx.fma_f32_inplace(s_k1, s3, kb3);
                ctx.fma_f32_inplace(k0_k1, ka0, kb0); ctx.fma_f32_inplace(k0_k1, ka1, kb1); ctx.fma_f32_inplace(k0_k1, ka2, kb2); ctx.fma_f32_inplace(k0_k1, ka3, kb3);
                ctx.add_u32_inplace(i, 4); ctx.branch("p1_loop");
                ctx.label("p1_end");
                let kv0_dec = ctx.mul_f32(dec0, kv0); let diff0 = ctx.sub_f32(v0, kv0_dec); let d0 = ctx.mul_f32(beta0, diff0);
                let s1_k1_a = ctx.mul_f32(dec0, s_k1); let s1_k1 = ctx.fma_f32(d0, k0_k1, s1_k1_a);
                let kv1 = ctx.mul_f32(dec1, s1_k1); let diff1 = ctx.sub_f32(v1, kv1); let d1_val = ctx.mul_f32(beta1, diff1);
                let o0 = ctx.mov_f32_imm(0.0); let o1 = ctx.mov_f32_imm(0.0); let i2 = ctx.mov_u32_imm(0);
                let eight_64 = ctx.mov_u64_imm(8);
                ctx.label("p2_loop");
                let d2 = ctx.setp_ge_u32(i2, dk_r); ctx.branch_if(d2, "p2_end");
                let io = ctx.mul_wide_u32(i2, 4); let sa = ctx.add_u64(st_row, io);
                let k0a = ctx.add_u64(k0_p, io); let k1a = ctx.add_u64(k1_p, io); let q0a = ctx.add_u64(q0_p, io); let q1a = ctx.add_u64(q1_p, io);
                let [s0, s1, s2, s3] = ctx.ld_global_f32_v4(sa);
                let [ka0, ka1, ka2, ka3] = ctx.ld_global_f32_v4(k0a); let [kb0, kb1, kb2, kb3] = ctx.ld_global_f32_v4(k1a);
                let [qa0, qa1, qa2, qa3] = ctx.ld_global_f32_v4(q0a); let [qb0, qb1, qb2, qb3] = ctx.ld_global_f32_v4(q1a);
                let dk0 = ctx.mul_f32(d0, ka0); let dk1 = ctx.mul_f32(d0, ka1); let dk2 = ctx.mul_f32(d0, ka2); let dk3 = ctx.mul_f32(d0, ka3);
                let u0 = ctx.fma_f32(dec0, s0, dk0); let u1 = ctx.fma_f32(dec0, s1, dk1); let u2 = ctx.fma_f32(dec0, s2, dk2); let u3 = ctx.fma_f32(dec0, s3, dk3);
                ctx.fma_f32_inplace(o0, u0, qa0); ctx.fma_f32_inplace(o0, u1, qa1); ctx.fma_f32_inplace(o0, u2, qa2); ctx.fma_f32_inplace(o0, u3, qa3);
                let ek0 = ctx.mul_f32(d1_val, kb0); let ek1 = ctx.mul_f32(d1_val, kb1); let ek2 = ctx.mul_f32(d1_val, kb2); let ek3 = ctx.mul_f32(d1_val, kb3);
                let w0 = ctx.fma_f32(dec1, u0, ek0); let w1 = ctx.fma_f32(dec1, u1, ek1); let w2 = ctx.fma_f32(dec1, u2, ek2); let w3 = ctx.fma_f32(dec1, u3, ek3);
                ctx.fma_f32_inplace(o1, w0, qb0); ctx.fma_f32_inplace(o1, w1, qb1); ctx.fma_f32_inplace(o1, w2, qb2); ctx.fma_f32_inplace(o1, w3, qb3);
                let sa2 = ctx.add_u64(sa, eight_64); ctx.st_global_f32_v2(sa, w0, w1); ctx.st_global_f32_v2(sa2, w2, w3);
                ctx.add_u32_inplace(i2, 4); ctx.branch("p2_loop");
                ctx.label("p2_end");
                let o0s = ctx.mul_f32(o0, scale_r); let o1s = ctx.mul_f32(o1, scale_r);
                let o0_b = ctx.load_param_u64("o0_ptr"); let o1_b = ctx.load_param_u64("o1_ptr");
                let o0a = ctx.add_u64(o0_b, v_off); let o1a = ctx.add_u64(o1_b, v_off);
                ctx.st_global_f32(o0a, o0s); ctx.st_global_f32(o1a, o1s); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_gdn_decode_b2_tests.rs"]
mod tests;
