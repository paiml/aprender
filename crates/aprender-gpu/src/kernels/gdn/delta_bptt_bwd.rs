//! Gated DeltaNet BPTT backward PTX kernel.

use crate::kernels::gdn::emit_exp_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Reverse-time BPTT backward kernel for the Gated DeltaNet recurrence.
#[derive(Debug, Clone)]
pub struct DeltaRuleBpttBwdKernel {
    /// Sequence length `T` (reverse-time loop from `T - 1` down to `0`).
    pub seq_len: u32,
    /// Head dimension `D`.
    pub head_dim: u32,
    name: String,
}

impl DeltaRuleBpttBwdKernel {
    /// Create a BPTT backward kernel for `(seq_len, head_dim)`.
    ///
    /// # Panics
    /// Panics if `seq_len == 0` or `head_dim == 0`.
    #[must_use]
    pub fn new(seq_len: u32, head_dim: u32) -> Self {
        assert!(
            seq_len > 0 && head_dim > 0,
            "seq_len and head_dim must be non-zero"
        );
        Self {
            seq_len,
            head_dim,
            name: format!("gdn_delta_bptt_bwd_s{seq_len}_d{head_dim}"),
        }
    }
}

impl Kernel for DeltaRuleBpttBwdKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn build_ptx(&self) -> PtxKernel {
        let d = self.head_dim;
        let seq_len = self.seq_len;
        let scale = 1.0 / (d as f32).sqrt();

        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr")
            .param(PtxType::U64, "k_ptr")
            .param(PtxType::U64, "v_ptr")
            .param(PtxType::U64, "g_ptr")
            .param(PtxType::U64, "beta_ptr")
            .param(PtxType::U64, "states_in_ptr")
            .param(PtxType::U64, "d_out_ptr")
            .param(PtxType::U64, "d_q_ptr")
            .param(PtxType::U64, "d_k_ptr")
            .param(PtxType::U64, "d_v_ptr")
            .param(PtxType::U64, "d_g_ptr")
            .param(PtxType::U64, "d_beta_ptr")
            .build(|ctx| {
                let bh = ctx.special_reg(PtxReg::CtaIdX);
                let j = ctx.special_reg(PtxReg::TidX);
                let four = ctx.mov_u32_imm(4);
                let d_reg = ctx.mov_u32_imm(d);
                let scale_r = ctx.mov_f32_imm(scale);

                let q_ptr = ctx.load_param_u64("q_ptr");
                let k_ptr = ctx.load_param_u64("k_ptr");
                let v_ptr = ctx.load_param_u64("v_ptr");
                let g_ptr = ctx.load_param_u64("g_ptr");
                let beta_ptr = ctx.load_param_u64("beta_ptr");
                let states_in_ptr = ctx.load_param_u64("states_in_ptr");
                let d_out_ptr = ctx.load_param_u64("d_out_ptr");
                let d_q_ptr = ctx.load_param_u64("d_q_ptr");
                let d_k_ptr = ctx.load_param_u64("d_k_ptr");
                let d_v_ptr = ctx.load_param_u64("d_v_ptr");
                let d_g_ptr = ctx.load_param_u64("d_g_ptr");
                let d_beta_ptr = ctx.load_param_u64("d_beta_ptr");

                let ds = ctx.mov_f32_imm(0.0);
                let t = ctx.mov_u32_imm(seq_len);
                let one = ctx.mov_u32_imm(1);
                let zero_u = ctx.mov_u32_imm(0);

                ctx.label("bptt_bwd_loop");
                let t_idx = ctx.sub_u32_reg(t, one);
                ctx.mov_u32_reg(t, t_idx);

                let bh_t = ctx.mul_u32_reg(bh, d_reg);
                let elem = ctx.add_u32_reg(bh_t, j);
                let tok_off = ctx.mul_u32_reg(t, d_reg);
                let idx = ctx.add_u32_reg(tok_off, elem);
                let byte_off = ctx.mul_wide_u32_reg(idx, four);
                let scalar_idx = ctx.add_u32_reg(bh, t);
                let scalar_off = ctx.mul_wide_u32_reg(scalar_idx, four);

                let q_addr = ctx.add_u64(q_ptr, byte_off);
                let q_val = ctx.ld_global_f32(q_addr);
                let k_addr = ctx.add_u64(k_ptr, byte_off);
                let k_val = ctx.ld_global_f32(k_addr);
                let v_addr = ctx.add_u64(v_ptr, byte_off);
                let v_val = ctx.ld_global_f32(v_addr);
                let g_addr = ctx.add_u64(g_ptr, scalar_off);
                let g_val = ctx.ld_global_f32(g_addr);
                let beta_addr = ctx.add_u64(beta_ptr, scalar_off);
                let beta_val = ctx.ld_global_f32(beta_addr);
                let s_addr = ctx.add_u64(states_in_ptr, byte_off);
                let s_in = ctx.ld_global_f32(s_addr);
                let d_out_addr = ctx.add_u64(d_out_ptr, byte_off);
                let d_out = ctx.ld_global_f32(d_out_addr);

                let decay = emit_exp_f32(ctx, g_val);
                let d_out_scaled = ctx.mul_f32(d_out, scale_r);
                let s_decayed = ctx.mul_f32(s_in, decay);
                let kv_diff = ctx.sub_f32(v_val, s_decayed);
                let s_new = ctx.fma_f32(k_val, beta_val, s_decayed);

                let d_q_val = ctx.mul_f32(d_out_scaled, s_new);
                let ds_cur = ctx.fma_f32(d_out_scaled, q_val, ds);
                let d_beta_val = ctx.mul_f32(ds_cur, kv_diff);
                let d_v_val = ctx.mul_f32(ds_cur, beta_val);
                let d_k_val = ctx.mul_f32(ds_cur, beta_val);
                let d_g_val = ctx.mul_f32(ds_cur, s_decayed);

                let dq_addr = ctx.add_u64(d_q_ptr, byte_off);
                ctx.st_global_f32(dq_addr, d_q_val);
                let dk_addr = ctx.add_u64(d_k_ptr, byte_off);
                ctx.st_global_f32(dk_addr, d_k_val);
                let dv_addr = ctx.add_u64(d_v_ptr, byte_off);
                ctx.st_global_f32(dv_addr, d_v_val);
                let dg_addr = ctx.add_u64(d_g_ptr, scalar_off);
                ctx.st_global_f32(dg_addr, d_g_val);
                let dbeta_addr = ctx.add_u64(d_beta_ptr, scalar_off);
                ctx.st_global_f32(dbeta_addr, d_beta_val);

                let ds_next = ctx.mul_f32(ds_cur, decay);
                ctx.mov_f32_reg(ds, ds_next);

                let cont = ctx.setp_gt_u32(t, zero_u);
                ctx.branch_if(cont, "bptt_bwd_loop");
                ctx.ret();
            })
    }
}
