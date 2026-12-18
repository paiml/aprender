//! Q4-CUDA-05 (#8079): Bounded-memory `C = 64` chunked Gated DeltaNet (`GDN`) prefill PTX kernel.
//!
//! Advances recurrent state `S_h[j, 0..Dk]` across up to `C = 64` tokens per launch while keeping
//! the entire `Dk`-element state row in registers (loaded once at chunk entry, written back once at
//! chunk exit = `64x` less global state traffic than sequential decode), fusing per-token per-head
//! softplus/exp/sigmoid gate computation in-kernel, and staging each token's `q`/`k` head once in
//! shared memory (`2 * Dk * 4` bytes = 1 KiB). Per-layer chunk workspace stays `<= 16 MiB`
//! (`<= 480 MiB` across 30 GDN layers, Fable 5.2 P1-3).

use crate::kernels::gdn::{emit_exp_f32, emit_sigmoid_f32, emit_softplus_f32};
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Bounded prefill chunk size (`C = 64`, Fable 5.2 P1-3: `<= 16 MiB` / layer, `<= 480 MiB` / 30 layers).
pub const QWEN4_GDN_PREFILL_CHUNK_SIZE: u32 = 64;

/// Bounded-memory chunked GDN prefill kernel with fused gates and register-resident state.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4ChunkedGdnPrefillKernel {
    /// Number of key/query heads (`16` for Qwen4-35B-A3B).
    pub num_k_heads: u32,
    /// Key/query head width `Dk` (`128` for Qwen4-35B-A3B).
    pub head_k_dim: u32,
    /// Number of value heads (`32` for Qwen4-35B-A3B).
    pub num_v_heads: u32,
    /// Value head width `Dv` (`128` for Qwen4-35B-A3B).
    pub head_v_dim: u32,
    /// Maximum tokens per chunk launch (`1..=64`, default `64`).
    pub max_chunk_len: u32,
}

#[rustfmt::skip]
impl Qwen4ChunkedGdnPrefillKernel {
    /// Create the bounded-memory chunked GDN prefill kernel.
    #[must_use] pub const fn new(num_k_heads: u32, head_k_dim: u32, num_v_heads: u32, head_v_dim: u32, max_chunk_len: u32) -> Self {
        assert!(num_k_heads > 0 && num_v_heads > 0, "head counts must be positive");
        assert!(head_k_dim > 0 && head_k_dim <= 256 && head_k_dim == head_v_dim, "head dims must be in 1..=256 and equal");
        assert!(max_chunk_len > 0 && max_chunk_len <= QWEN4_GDN_PREFILL_CHUNK_SIZE, "max_chunk_len must be in 1..=64");
        assert!(matches!(num_v_heads.checked_mul(head_v_dim), Some(v) if v.checked_mul(head_k_dim).is_some()), "state dims overflow");
        Self { num_k_heads, head_k_dim, num_v_heads, head_v_dim, max_chunk_len }
    }
    /// Fixed launch grid `(num_v_heads, 1, 1)`.
    #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.num_v_heads, 1, 1) }
    /// Launch block `(head_v_dim, 1, 1)`.
    #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (self.head_v_dim, 1, 1) }
    /// Shared memory bytes for `[q_head || k_head]` (`2 * head_k_dim * 4`).
    #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 2 * self.head_k_dim * 4 }
    /// Per-layer bounded chunk workspace bytes (`q+k+v+alpha+beta+out` for `max_chunk_len` tokens + `S_h`).
    #[must_use] pub const fn per_layer_workspace_bytes(&self) -> u64 {
        let c = self.max_chunk_len as u64;
        let qk = 2 * c * (self.num_k_heads as u64) * (self.head_k_dim as u64) * 4;
        let vo = 2 * c * (self.num_v_heads as u64) * (self.head_v_dim as u64) * 4;
        let gates = 2 * c * (self.num_v_heads as u64) * 4;
        let state = (self.num_v_heads as u64) * (self.head_v_dim as u64) * (self.head_k_dim as u64) * 4;
        qk + vo + gates + state
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4ChunkedGdnPrefillKernel {
    fn name(&self) -> &str { "qwen4_chunked_gdn_prefill" }

    fn build_ptx(&self) -> PtxKernel {
        let (nk, dk, nv, dv, max_c) = (self.num_k_heads, self.head_k_dim, self.num_v_heads, self.head_v_dim, self.max_chunk_len);
        let scale = 1.0_f32 / (dk as f32).sqrt();
        let (qk_stride, vo_stride, k_smem_off) = (nk * dk, nv * dv, dk * 4);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr").param(PtxType::U64, "k_ptr").param(PtxType::U64, "v_ptr")
            .param(PtxType::U64, "alpha_ptr").param(PtxType::U64, "dt_bias_ptr")
            .param(PtxType::U64, "a_ptr").param(PtxType::U64, "beta_raw_ptr")
            .param(PtxType::U64, "state_ptr").param(PtxType::U64, "out_ptr")
            .param(PtxType::U32, "chunk_len")
            .shared_memory((2 * dk * 4) as usize)
            .build(move |ctx| {
                let h = ctx.special_reg(PtxReg::CtaIdX); let j = ctx.special_reg(PtxReg::TidX);
                let nv_r = ctx.mov_u32_imm(nv); let h_oob = ctx.setp_ge_u32(h, nv_r); ctx.branch_if(h_oob, "exit");
                let chunk_len = ctx.load_param_u32("chunk_len");
                let max_c_r = ctx.mov_u32_imm(max_c); let over_c = ctx.setp_gt_u32(chunk_len, max_c_r);
                ctx.branch_if(over_c, "exit");
                let kh = ctx.rem_u32(h, nk); let kh_base = ctx.mul_u32(kh, dk); let qk_j = ctx.add_u32_reg(kh_base, j);
                let h_dv = ctx.mul_u32(h, dv); let hj = ctx.add_u32_reg(h_dv, j);
                let row_el = ctx.mul_u32(hj, dk); let row_off = ctx.mul_wide_u32(row_el, 4);
                let state_ptr = ctx.load_param_u64("state_ptr"); let s_row = ctx.add_u64(state_ptr, row_off);

                // Load state row S_h[j, 0..dk] into registers once at chunk start.
                let mut s_regs: Vec<VirtualReg> = Vec::with_capacity(dk as usize);
                for idx in 0..dk {
                    let off = ctx.mov_u64_imm(u64::from(idx) * 4); let a = ctx.add_u64(s_row, off);
                    s_regs.push(ctx.ld_global_f32(a));
                }

                let h4 = ctx.mul_wide_u32(h, 4);
                let bias_ptr = ctx.load_param_u64("dt_bias_ptr"); let a_ptr = ctx.load_param_u64("a_ptr");
                let bias_a = ctx.add_u64(bias_ptr, h4); let a_a = ctx.add_u64(a_ptr, h4);
                let bias = ctx.ld_global_f32(bias_a); let a_val = ctx.ld_global_f32(a_a);
                let q_ptr = ctx.load_param_u64("q_ptr"); let k_ptr = ctx.load_param_u64("k_ptr");
                let v_ptr = ctx.load_param_u64("v_ptr"); let out_ptr = ctx.load_param_u64("out_ptr");
                let alpha_ptr = ctx.load_param_u64("alpha_ptr"); let braw_ptr = ctx.load_param_u64("beta_raw_ptr");
                let j4 = ctx.mul_u32(j, 4); let ks_j = ctx.add_u32(j4, k_smem_off);
                let qs_addr = ctx.cvt_u64_u32(j4); let ks_addr = ctx.cvt_u64_u32(ks_j);
                let sc = ctx.mov_f32_imm(scale);

                let t = ctx.mov_u32_imm(0);
                ctx.label("t_loop");
                let t_done = ctx.setp_ge_u32(t, chunk_len); ctx.branch_if(t_done, "t_done");
                let t_qk = ctx.mul_u32(t, qk_stride); let qk_idx = ctx.add_u32_reg(t_qk, qk_j);
                let qk_off = ctx.mul_wide_u32(qk_idx, 4);
                let q_g = ctx.add_u64(q_ptr, qk_off); let k_g = ctx.add_u64(k_ptr, qk_off);
                let qv = ctx.ld_global_f32(q_g); let kv = ctx.ld_global_f32(k_g);
                ctx.st_shared_f32(qs_addr, qv); ctx.st_shared_f32(ks_addr, kv);
                ctx.bar_sync(0);

                let t_nv = ctx.mul_u32(t, nv); let th = ctx.add_u32_reg(t_nv, h); let th4 = ctx.mul_wide_u32(th, 4);
                let al_a = ctx.add_u64(alpha_ptr, th4); let br_a = ctx.add_u64(braw_ptr, th4);
                let al = ctx.ld_global_f32(al_a); let br = ctx.ld_global_f32(br_a);
                let pre = ctx.add_f32(al, bias); let sp = emit_softplus_f32(ctx, pre, "cgdn_dt");
                let dt = ctx.mul_f32(sp, a_val); let decay = emit_exp_f32(ctx, dt);
                let beta = emit_sigmoid_f32(ctx, br);

                let sk = ctx.mov_f32_imm(0.0);
                for (idx, s_r) in s_regs.iter_mut().enumerate() {
                    ctx.mul_f32_inplace(*s_r, decay);
                    let ks_i = ctx.mov_u64_imm(u64::from(k_smem_off) + (idx as u64) * 4);
                    let ki = ctx.ld_shared_f32(ks_i);
                    ctx.fma_f32_inplace(sk, *s_r, ki);
                }
                let t_vo = ctx.mul_u32(t, vo_stride); let vo_idx = ctx.add_u32_reg(t_vo, hj);
                let vo_off = ctx.mul_wide_u32(vo_idx, 4); let v_a = ctx.add_u64(v_ptr, vo_off);
                let vv = ctx.ld_global_f32(v_a); let diff = ctx.sub_f32(vv, sk); let delta = ctx.mul_f32(diff, beta);
                let out_acc = ctx.mov_f32_imm(0.0);
                for (idx, s_r) in s_regs.iter_mut().enumerate() {
                    let ks_i = ctx.mov_u64_imm(u64::from(k_smem_off) + (idx as u64) * 4);
                    let qs_i = ctx.mov_u64_imm((idx as u64) * 4);
                    let ki = ctx.ld_shared_f32(ks_i); let qi = ctx.ld_shared_f32(qs_i);
                    ctx.fma_f32_inplace(*s_r, ki, delta);
                    ctx.fma_f32_inplace(out_acc, *s_r, qi);
                }
                let ov = ctx.mul_f32(out_acc, sc); let o_a = ctx.add_u64(out_ptr, vo_off);
                ctx.st_global_f32(o_a, ov);
                ctx.bar_sync(0);
                ctx.add_u32_inplace(t, 1); ctx.branch("t_loop");

                ctx.label("t_done");
                for (idx, s_r) in s_regs.iter().enumerate() {
                    let off = ctx.mov_u64_imm((idx as u64) * 4); let a = ctx.add_u64(s_row, off);
                    ctx.st_global_f32(a, *s_r);
                }
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_chunked_gdn_prefill_tests.rs"]
mod tests;
