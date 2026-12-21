//! Q4-CUDA-03 (#8079): Fused single-token Gated DeltaNet (`GDN`) decode kernel for Qwen4-35B-A3B.
//!
//! Fuses per-head gate computation (`decay = exp(softplus(alpha + dt_bias) * a)`,
//! `beta = sigmoid(beta_raw)`), shared-memory `q`/`k` caching (`2 * Dk * 4` bytes),
//! in-place transposed recurrent state update `S_h[j, i]`, and scaled output projection
//! into one fixed-grid CUDA-Graph-compatible launch (`Grid: (num_v_heads, 1, 1)`,
//! `Block: (head_v_dim, 1, 1)`).

use crate::kernels::gdn::{emit_exp_f32, emit_sigmoid_f32, emit_softplus_f32};
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Fused single-token GDN gates + delta-rule recurrence + output projection kernel.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedGdnDecodeKernel {
    /// Number of key/query heads (`16` for Qwen4-35B-A3B).
    pub num_k_heads: u32,
    /// Key/query head width `Dk` (`128` for Qwen4-35B-A3B).
    pub head_k_dim: u32,
    /// Number of value heads (`32` for Qwen4-35B-A3B; one block per head).
    pub num_v_heads: u32,
    /// Value head width `Dv` (`128` for Qwen4-35B-A3B; one thread per state row).
    pub head_v_dim: u32,
}

#[rustfmt::skip]
impl Qwen4FusedGdnDecodeKernel {
    /// Create the fused GDN decode kernel.
    #[must_use] pub const fn new(num_k_heads: u32, head_k_dim: u32, num_v_heads: u32, head_v_dim: u32) -> Self {
        assert!(num_k_heads > 0 && num_v_heads > 0, "head counts must be positive");
        assert!(head_k_dim > 0 && head_v_dim > 0 && head_k_dim == head_v_dim, "head dims must be positive and equal");
        Self { num_k_heads, head_k_dim, num_v_heads, head_v_dim }
    }
    /// Fixed launch grid `(num_v_heads, 1, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.num_v_heads, 1, 1) }
    /// Launch block `(head_v_dim, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (self.head_v_dim, 1, 1) }
    /// Shared memory bytes for `[q_head || k_head]` (`2 * head_k_dim * 4`).
    #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 2 * self.head_k_dim * 4 }
}

#[rustfmt::skip]
impl Kernel for Qwen4FusedGdnDecodeKernel {
    fn name(&self) -> &str { "qwen4_fused_gdn_decode" }

    #[provable_contracts_macros::contract(
        "ptx-codegen-safety-v1",
        equation = "target_directive_present"
    )]
    fn build_ptx(&self) -> PtxKernel {
        let (nk, dk, nv, dv) = (self.num_k_heads, self.head_k_dim, self.num_v_heads, self.head_v_dim);
        let scale = 1.0_f32 / (dk as f32).sqrt();
        let k_smem_off = dk * 4;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr").param(PtxType::U64, "k_ptr").param(PtxType::U64, "v_ptr")
            .param(PtxType::U64, "alpha_ptr").param(PtxType::U64, "dt_bias_ptr")
            .param(PtxType::U64, "a_ptr").param(PtxType::U64, "beta_raw_ptr")
            .param(PtxType::U64, "state_ptr").param(PtxType::U64, "out_ptr")
            .shared_memory((2 * dk * 4) as usize)
            .build(move |ctx| {
                let h = ctx.special_reg(PtxReg::CtaIdX); let j = ctx.special_reg(PtxReg::TidX);
                let nv_r = ctx.mov_u32_imm(nv); let h_oob = ctx.setp_ge_u32(h, nv_r); ctx.branch_if(h_oob, "exit");
                let dv_r = ctx.mov_u32_imm(dv); let j_oob = ctx.setp_ge_u32(j, dv_r); ctx.branch_if(j_oob, "exit");

                // Cooperative load of q[kh, :] and k[kh, :] into shared memory (1 global read per element).
                let kh = ctx.rem_u32(h, nk);
                let kh_base = ctx.mul_u32(kh, dk); let qk_idx = ctx.add_u32_reg(kh_base, j);
                let qk_off = ctx.mul_wide_u32(qk_idx, 4);
                let q_ptr = ctx.load_param_u64("q_ptr"); let k_ptr = ctx.load_param_u64("k_ptr");
                let q_g = ctx.add_u64(q_ptr, qk_off); let k_g = ctx.add_u64(k_ptr, qk_off);
                let q_val = ctx.ld_global_f32(q_g); let k_val = ctx.ld_global_f32(k_g);
                let j4 = ctx.mul_u32(j, 4); let k_s_off = ctx.add_u32(j4, k_smem_off);
                let q_s_addr = ctx.cvt_u64_u32(j4); let k_s_addr = ctx.cvt_u64_u32(k_s_off);
                ctx.st_shared_f32(q_s_addr, q_val); ctx.st_shared_f32(k_s_addr, k_val);
                ctx.bar_sync(0);

                // Fused per-head gates: decay = exp(softplus(alpha[h] + dt_bias[h]) * a[h]), beta = sigmoid(beta_raw[h]).
                let h4 = ctx.mul_wide_u32(h, 4);
                let alpha_ptr = ctx.load_param_u64("alpha_ptr"); let bias_ptr = ctx.load_param_u64("dt_bias_ptr");
                let a_ptr = ctx.load_param_u64("a_ptr"); let braw_ptr = ctx.load_param_u64("beta_raw_ptr");
                let alpha_a = ctx.add_u64(alpha_ptr, h4); let bias_a = ctx.add_u64(bias_ptr, h4);
                let a_a = ctx.add_u64(a_ptr, h4); let braw_a = ctx.add_u64(braw_ptr, h4);
                let alpha = ctx.ld_global_f32(alpha_a); let bias = ctx.ld_global_f32(bias_a);
                let a_val = ctx.ld_global_f32(a_a); let braw = ctx.ld_global_f32(braw_a);
                let pre = ctx.add_f32(alpha, bias);
                let sp = emit_softplus_f32(ctx, pre, "fgdn_dt");
                let dt = ctx.mul_f32(sp, a_val);
                let decay = emit_exp_f32(ctx, dt);
                let beta = emit_sigmoid_f32(ctx, braw);

                // Row base of S_h[j, 0..dk] in state_ptr: ((h * dv + j) * dk) * 4.
                let h_dv = ctx.mul_u32(h, dv); let row_id = ctx.add_u32_reg(h_dv, j);
                let row_el = ctx.mul_u32(row_id, dk); let row_off = ctx.mul_wide_u32(row_el, 4);
                let state_ptr = ctx.load_param_u64("state_ptr");
                let s_row = ctx.add_u64(state_ptr, row_off);

                // Pass 1: decay S_h[j, i] in place and accumulate sk = sum_i S_h[j, i] * k[i].
                let sk = ctx.mov_f32_imm(0.0); let i = ctx.mov_u32_imm(0); let dk_r = ctx.mov_u32_imm(dk);
                ctx.label("p1_loop");
                let p1_done = ctx.setp_ge_u32(i, dk_r); ctx.branch_if(p1_done, "p1_done");
                let i4_64 = ctx.mul_wide_u32(i, 4); let s_addr = ctx.add_u64(s_row, i4_64);
                let s_old = ctx.ld_global_f32(s_addr); let s_dec = ctx.mul_f32(s_old, decay);
                ctx.st_global_f32(s_addr, s_dec);
                let i4 = ctx.mul_u32(i, 4); let ks_i = ctx.add_u32(i4, k_smem_off);
                let ks_addr = ctx.cvt_u64_u32(ks_i); let ki = ctx.ld_shared_f32(ks_addr);
                ctx.fma_f32_inplace(sk, s_dec, ki);
                ctx.add_u32_inplace(i, 1); ctx.branch("p1_loop");

                ctx.label("p1_done");
                let v_ptr = ctx.load_param_u64("v_ptr"); let v_off = ctx.mul_wide_u32(row_id, 4);
                let v_addr = ctx.add_u64(v_ptr, v_off); let v_val = ctx.ld_global_f32(v_addr);
                let diff = ctx.sub_f32(v_val, sk); let delta = ctx.mul_f32(diff, beta);

                // Pass 2: S_h[j, i] += k[i] * delta; out_acc += S_h[j, i] * q[i].
                let out_acc = ctx.mov_f32_imm(0.0); let i2 = ctx.mov_u32_imm(0);
                ctx.label("p2_loop");
                let p2_done = ctx.setp_ge_u32(i2, dk_r); ctx.branch_if(p2_done, "p2_done");
                let i2_64 = ctx.mul_wide_u32(i2, 4); let s_addr2 = ctx.add_u64(s_row, i2_64);
                let s_cur = ctx.ld_global_f32(s_addr2);
                let i2_4 = ctx.mul_u32(i2, 4); let ks_i2 = ctx.add_u32(i2_4, k_smem_off);
                let ks_a2 = ctx.cvt_u64_u32(ks_i2); let qs_a2 = ctx.cvt_u64_u32(i2_4);
                let ki2 = ctx.ld_shared_f32(ks_a2); let qi2 = ctx.ld_shared_f32(qs_a2);
                let s_new = ctx.fma_f32(ki2, delta, s_cur);
                ctx.st_global_f32(s_addr2, s_new);
                ctx.fma_f32_inplace(out_acc, s_new, qi2);
                ctx.add_u32_inplace(i2, 1); ctx.branch("p2_loop");

                ctx.label("p2_done");
                let sc = ctx.mov_f32_imm(scale); let out_val = ctx.mul_f32(out_acc, sc);
                let out_ptr = ctx.load_param_u64("out_ptr"); let o_addr = ctx.add_u64(out_ptr, v_off);
                ctx.st_global_f32(o_addr, out_val);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_fused_gdn_decode_tests.rs"]
mod tests;
