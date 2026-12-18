//! Q4-CUDA-07a (#8079): Fused Qwen4 QSA Decode kernels (QK-norm + partial NeoX RoPE +
//! device-cursor KV cache append, and GQA online-softmax decode + sigmoid output gate).
//! Fixed-grid, CUDA-Graph compatible, zero host readback (reads `pos` from `*pos_ptr`).

use crate::kernels::gdn::{emit_exp_f32, emit_sigmoid_f32};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Fused Q/K per-head RMSNorm + partial NeoX RoPE + device-cursor KV cache scatter.
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4QsaPrepKvAppendKernel {
    #[doc = "Number of query heads (16 for Qwen4-35B-A3B)."] pub n_heads: u32,
    #[doc = "Number of KV heads (2 for Qwen4-35B-A3B)."] pub n_kv: u32,
    #[doc = "Head width (power of 2 in 32..=512; 256 for Qwen4-35B-A3B)."] pub head_dim: u32,
    #[doc = "Partial NeoX RoPE width (even, <= head_dim)."] pub rotary_dim: u32,
    #[doc = "Maximum sequence slots in KV cache."] pub max_seq: u32,
    #[doc = "RMSNorm epsilon (1e-6)."] pub eps: f32,
}
#[rustfmt::skip]
impl Qwen4QsaPrepKvAppendKernel {
    #[doc = "Create the fused QSA QK-norm + partial RoPE + KV append kernel."]
    #[must_use] pub const fn new(n_heads: u32, n_kv: u32, head_dim: u32, rotary_dim: u32, max_seq: u32, eps: f32) -> Self {
        assert!(n_heads > 0 && n_kv > 0 && n_heads % n_kv == 0, "invalid GQA head counts");
        assert!(n_heads.checked_add(n_kv).is_some() && n_heads.checked_mul(head_dim).is_some(), "head dims overflow");
        assert!(head_dim >= 32 && head_dim <= 512 && head_dim.is_power_of_two(), "head_dim must be pow2 in 32..=512");
        assert!(rotary_dim % 2 == 0 && rotary_dim <= head_dim && max_seq > 0, "invalid rotary_dim or max_seq");
        assert!(matches!(max_seq.checked_mul(n_kv), Some(v) if v.checked_mul(head_dim).is_some()), "kv cache overflow");
        Self { n_heads, n_kv, head_dim, rotary_dim, max_seq, eps }
    }
    #[doc = "Fixed launch grid (n_heads + n_kv, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_heads + self.n_kv, 1, 1) }
    #[doc = "Launch block (head_dim, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (self.head_dim, 1, 1) }
    #[doc = "Shared memory bytes (2 * head_dim * 4)."] #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 2 * self.head_dim * 4 }
}

/// Fused QSA GQA online-softmax decode attention + sigmoid output gate (reads `pos` from `*pos_ptr`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4QsaGqaDecodeGateKernel {
    #[doc = "Number of query heads (16 for Qwen4-35B-A3B)."] pub n_heads: u32,
    #[doc = "Number of KV heads (2 for Qwen4-35B-A3B)."] pub n_kv: u32,
    #[doc = "Head width (power of 2 in 32..=512; 256 for Qwen4-35B-A3B)."] pub head_dim: u32,
    #[doc = "Maximum sequence slots in KV cache."] pub max_seq: u32,
}
#[rustfmt::skip]
impl Qwen4QsaGqaDecodeGateKernel {
    #[doc = "Create the fused QSA GQA decode + sigmoid gate kernel."]
    #[must_use] pub const fn new(n_heads: u32, n_kv: u32, head_dim: u32, max_seq: u32) -> Self {
        assert!(n_heads > 0 && n_kv > 0 && n_heads % n_kv == 0 && n_heads.checked_mul(head_dim).is_some(), "invalid GQA head counts");
        assert!(head_dim >= 32 && head_dim <= 512 && head_dim.is_power_of_two(), "head_dim must be pow2 in 32..=512");
        assert!(max_seq > 0 && matches!(max_seq.checked_mul(n_kv), Some(v) if v.checked_mul(head_dim).is_some()), "kv cache overflow");
        Self { n_heads, n_kv, head_dim, max_seq }
    }
    #[doc = "Fixed launch grid (n_heads, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.n_heads, 1, 1) }
    #[doc = "Launch block (head_dim, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (self.head_dim, 1, 1) }
    #[doc = "Shared memory bytes (head_dim * 4)."] #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { self.head_dim * 4 }
}

#[rustfmt::skip]
fn emit_smem_reduce_sum(ctx: &mut KernelBuilder<'_>, d: VirtualReg, d_saddr: VirtualReg, val: VirtualReg, head_dim: u32, pfx: &str) -> VirtualReg {
    ctx.st_shared_f32(d_saddr, val); ctx.bar_sync(0);
    let mut stride = head_dim / 2;
    while stride >= 1 {
        let lbl = format!("{pfx}_r{stride}");
        let st_r = ctx.mov_u32_imm(stride); let skip = ctx.setp_ge_u32(d, st_r); ctx.branch_if(skip, &lbl);
        let a = ctx.ld_shared_f32(d_saddr);
        let p_off = ctx.add_u32(d, stride); let p_b = ctx.mul_u32(p_off, 4); let p_a = ctx.cvt_u64_u32(p_b);
        let b = ctx.ld_shared_f32(p_a); let s = ctx.add_f32(a, b); ctx.st_shared_f32(d_saddr, s);
        ctx.label(&lbl); ctx.bar_sync(0); stride /= 2;
    }
    let z0 = ctx.mov_u64_imm(0); let sum = ctx.ld_shared_f32(z0); ctx.bar_sync(0); sum
}
#[rustfmt::skip]
impl Kernel for Qwen4QsaPrepKvAppendKernel {
    fn name(&self) -> &str { "qwen4_qsa_prep_kv_append" }
    fn build_ptx(&self) -> PtxKernel {
        let (nh, nkv, hd, rot, max_seq, eps) = (self.n_heads, self.n_kv, self.head_dim, self.rotary_dim, self.max_seq, self.eps);
        let (half, inv_hd, norm_smem_off) = (rot / 2, 1.0_f32 / (hd as f32), hd * 4);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_raw_ptr").param(PtxType::U64, "k_raw_ptr").param(PtxType::U64, "v_raw_ptr")
            .param(PtxType::U64, "q_norm_ptr").param(PtxType::U64, "k_norm_ptr").param(PtxType::U64, "cos_ptr")
            .param(PtxType::U64, "sin_ptr").param(PtxType::U64, "pos_ptr").param(PtxType::U64, "q_out_ptr")
            .param(PtxType::U64, "k_cache_ptr").param(PtxType::U64, "v_cache_ptr").shared_memory((2 * hd * 4) as usize)
            .build(move |ctx| {
                let cta = ctx.special_reg(PtxReg::CtaIdX); let d = ctx.special_reg(PtxReg::TidX);
                let tot = ctx.mov_u32_imm(nh + nkv); let oob = ctx.setp_ge_u32(cta, tot); ctx.branch_if(oob, "exit");
                let pos_ptr = ctx.load_param_u64("pos_ptr"); let pos = ctx.ld_global_u32(pos_ptr);
                let ms_r = ctx.mov_u32_imm(max_seq); let p_oob = ctx.setp_ge_u32(pos, ms_r); ctx.branch_if(p_oob, "exit");
                let d4 = ctx.mul_u32(d, 4); let d_saddr = ctx.cvt_u64_u32(d4);
                let n_off = ctx.add_u32(d4, norm_smem_off); let n_saddr = ctx.cvt_u64_u32(n_off); let d4_64 = ctx.mul_wide_u32(d, 4);
                let nh_r = ctx.mov_u32_imm(nh); let is_kv = ctx.setp_ge_u32(cta, nh_r);
                let raw_v = ctx.mov_f32_imm(0.0); let nw_v = ctx.mov_f32_imm(0.0); ctx.branch_if(is_kv, "load_k");
                let q_raw_p = ctx.load_param_u64("q_raw_ptr"); let q_n_p = ctx.load_param_u64("q_norm_ptr");
                let q_el = ctx.mul_u32(cta, hd); let q_idx = ctx.add_u32_reg(q_el, d); let q_b = ctx.mul_wide_u32(q_idx, 4);
                let qa = ctx.add_u64(q_raw_p, q_b); let qv = ctx.ld_global_f32(qa);
                let qna = ctx.add_u64(q_n_p, d4_64); let qnw = ctx.ld_global_f32(qna);
                ctx.mov_f32_reg(raw_v, qv); ctx.mov_f32_reg(nw_v, qnw); ctx.branch("do_norm");
                ctx.label("load_k");
                let kvh = ctx.sub_u32_reg(cta, nh_r);
                let k_raw_p = ctx.load_param_u64("k_raw_ptr"); let k_n_p = ctx.load_param_u64("k_norm_ptr");
                let k_el = ctx.mul_u32(kvh, hd); let k_idx = ctx.add_u32_reg(k_el, d); let k_b = ctx.mul_wide_u32(k_idx, 4);
                let ka = ctx.add_u64(k_raw_p, k_b); let kv = ctx.ld_global_f32(ka);
                let kna = ctx.add_u64(k_n_p, d4_64); let knw = ctx.ld_global_f32(kna);
                ctx.mov_f32_reg(raw_v, kv); ctx.mov_f32_reg(nw_v, knw);
                ctx.label("do_norm");
                let sq = ctx.mul_f32(raw_v, raw_v); let sum_sq = emit_smem_reduce_sum(ctx, d, d_saddr, sq, hd, "rms");
                let inv_h = ctx.mov_f32_imm(inv_hd); let mean_sq = ctx.mul_f32(sum_sq, inv_h);
                let eps_r = ctx.mov_f32_imm(eps); let ms_e = ctx.add_f32(mean_sq, eps_r); let inv_rms = ctx.rsqrt_f32(ms_e);
                let sc = ctx.mul_f32(raw_v, inv_rms); let normed = ctx.mul_f32(sc, nw_v);
                ctx.st_shared_f32(n_saddr, normed); ctx.bar_sync(0);
                let out_v = ctx.mov_f32_imm(0.0); ctx.mov_f32_reg(out_v, normed);
                let rot_r = ctx.mov_u32_imm(rot); let no_rot = ctx.setp_ge_u32(d, rot_r); ctx.branch_if(no_rot, "store");
                let p_rot = ctx.mul_u32(pos, rot); let cs_idx = ctx.add_u32_reg(p_rot, d); let cs_b = ctx.mul_wide_u32(cs_idx, 4);
                let cos_p = ctx.load_param_u64("cos_ptr"); let sin_p = ctx.load_param_u64("sin_ptr");
                let cos_a = ctx.add_u64(cos_p, cs_b); let sin_a = ctx.add_u64(sin_p, cs_b);
                let c_v = ctx.ld_global_f32(cos_a); let s_v = ctx.ld_global_f32(sin_a);
                let half_r = ctx.mov_u32_imm(half); let is_hi = ctx.setp_ge_u32(d, half_r); ctx.branch_if(is_hi, "rot_hi");
                let pd_lo = ctx.add_u32(d, half); let pb_lo = ctx.mul_u32(pd_lo, 4); let ps_lo = ctx.add_u32(pb_lo, norm_smem_off);
                let pa_lo = ctx.cvt_u64_u32(ps_lo); let p_lo = ctx.ld_shared_f32(pa_lo);
                let t1 = ctx.mul_f32(normed, c_v); let t2 = ctx.mul_f32(p_lo, s_v); let r_lo = ctx.sub_f32(t1, t2);
                ctx.mov_f32_reg(out_v, r_lo); ctx.branch("store");
                ctx.label("rot_hi");
                let pd_hi = ctx.sub_u32_reg(d, half_r); let pb_hi = ctx.mul_u32(pd_hi, 4); let ps_hi = ctx.add_u32(pb_hi, norm_smem_off);
                let pa_hi = ctx.cvt_u64_u32(ps_hi); let p_hi = ctx.ld_shared_f32(pa_hi);
                let u1 = ctx.mul_f32(normed, c_v); let u2 = ctx.mul_f32(p_hi, s_v); let r_hi = ctx.add_f32(u1, u2);
                ctx.mov_f32_reg(out_v, r_hi);
                ctx.label("store"); ctx.branch_if(is_kv, "store_kv");
                let qo_p = ctx.load_param_u64("q_out_ptr"); let qo_el = ctx.mul_u32(cta, hd);
                let qo_idx = ctx.add_u32_reg(qo_el, d); let qo_b = ctx.mul_wide_u32(qo_idx, 4);
                let qoa = ctx.add_u64(qo_p, qo_b); ctx.st_global_f32(qoa, out_v); ctx.branch("exit");
                ctx.label("store_kv");
                let kvh2 = ctx.sub_u32_reg(cta, nh_r); let p_nkv = ctx.mul_u32(pos, nkv); let pk = ctx.add_u32_reg(p_nkv, kvh2);
                let pk_hd = ctx.mul_u32(pk, hd); let kv_c_idx = ctx.add_u32_reg(pk_hd, d); let kv_c_b = ctx.mul_wide_u32(kv_c_idx, 4);
                let kc_p = ctx.load_param_u64("k_cache_ptr"); let vc_p = ctx.load_param_u64("v_cache_ptr");
                let kca = ctx.add_u64(kc_p, kv_c_b); ctx.st_global_f32(kca, out_v);
                let vr_p = ctx.load_param_u64("v_raw_ptr"); let vr_el = ctx.mul_u32(kvh2, hd);
                let vr_idx = ctx.add_u32_reg(vr_el, d); let vr_b = ctx.mul_wide_u32(vr_idx, 4);
                let vra = ctx.add_u64(vr_p, vr_b); let vv = ctx.ld_global_f32(vra);
                let vca = ctx.add_u64(vc_p, kv_c_b); ctx.st_global_f32(vca, vv);
                ctx.label("exit"); ctx.ret();
            })
    }
}
#[rustfmt::skip]
impl Kernel for Qwen4QsaGqaDecodeGateKernel {
    fn name(&self) -> &str { "qwen4_qsa_gqa_decode_gate" }
    fn build_ptx(&self) -> PtxKernel {
        let (nh, nkv, hd, max_seq, gqa_group) = (self.n_heads, self.n_kv, self.head_dim, self.max_seq, self.n_heads / self.n_kv);
        let scale = 1.0_f32 / (hd as f32).sqrt();
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr").param(PtxType::U64, "k_cache_ptr").param(PtxType::U64, "v_cache_ptr")
            .param(PtxType::U64, "gate_ptr").param(PtxType::U64, "pos_ptr").param(PtxType::U64, "out_ptr").shared_memory((hd * 4) as usize)
            .build(move |ctx| {
                let h = ctx.special_reg(PtxReg::CtaIdX); let d = ctx.special_reg(PtxReg::TidX);
                let nh_r = ctx.mov_u32_imm(nh); let oob = ctx.setp_ge_u32(h, nh_r); ctx.branch_if(oob, "exit");
                let pos_ptr = ctx.load_param_u64("pos_ptr"); let pos = ctx.ld_global_u32(pos_ptr);
                let ms_r = ctx.mov_u32_imm(max_seq); let p_oob = ctx.setp_ge_u32(pos, ms_r); ctx.branch_if(p_oob, "exit");
                let kvh = ctx.div_u32(h, gqa_group);
                let q_el = ctx.mul_u32(h, hd); let q_idx = ctx.add_u32_reg(q_el, d); let q_b = ctx.mul_wide_u32(q_idx, 4);
                let q_ptr = ctx.load_param_u64("q_ptr"); let qa = ctx.add_u64(q_ptr, q_b); let qv = ctx.ld_global_f32(qa);
                let kc_p = ctx.load_param_u64("k_cache_ptr"); let vc_p = ctx.load_param_u64("v_cache_ptr");
                let d4 = ctx.mul_u32(d, 4); let d_saddr = ctx.cvt_u64_u32(d4); let sc_r = ctx.mov_f32_imm(scale);
                let m = ctx.mov_f32_imm(-1.0e30); let l = ctx.mov_f32_imm(0.0); let acc = ctx.mov_f32_imm(0.0);
                let t = ctx.mov_u32_imm(0); ctx.label("t_loop");
                let t_done = ctx.setp_gt_u32(t, pos); ctx.branch_if(t_done, "t_done");
                let t_nkv = ctx.mul_u32(t, nkv); let tk = ctx.add_u32_reg(t_nkv, kvh);
                let tk_hd = ctx.mul_u32(tk, hd); let kv_idx = ctx.add_u32_reg(tk_hd, d); let kv_b = ctx.mul_wide_u32(kv_idx, 4);
                let ka = ctx.add_u64(kc_p, kv_b); let va = ctx.add_u64(vc_p, kv_b);
                let kv = ctx.ld_global_f32(ka); let vv = ctx.ld_global_f32(va);
                let prod = ctx.mul_f32(qv, kv); let dot = emit_smem_reduce_sum(ctx, d, d_saddr, prod, hd, "dot");
                let score = ctx.mul_f32(dot, sc_r); let m_new = ctx.max_f32(m, score);
                let dm = ctx.sub_f32(m, m_new); let alpha = emit_exp_f32(ctx, dm);
                let ds = ctx.sub_f32(score, m_new); let p = emit_exp_f32(ctx, ds);
                ctx.mul_f32_inplace(l, alpha); let l_next = ctx.add_f32(l, p); ctx.mov_f32_reg(l, l_next);
                ctx.mul_f32_inplace(acc, alpha); ctx.fma_f32_inplace(acc, p, vv); ctx.mov_f32_reg(m, m_new);
                ctx.add_u32_inplace(t, 1); ctx.branch("t_loop");
                ctx.label("t_done");
                let inv_l = ctx.rcp_f32(l); let o_raw = ctx.mul_f32(acc, inv_l);
                let g_ptr = ctx.load_param_u64("gate_ptr"); let ga = ctx.add_u64(g_ptr, q_b);
                let gv = ctx.ld_global_f32(ga); let sig = emit_sigmoid_f32(ctx, gv);
                let o_fin = ctx.mul_f32(o_raw, sig);
                let o_ptr = ctx.load_param_u64("out_ptr"); let oa = ctx.add_u64(o_ptr, q_b); ctx.st_global_f32(oa, o_fin);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_qsa_decode_tests.rs"]
mod tests;
