//! G9 S9j: QSA backward PTX kernels (`PartialRopeBwdKernel` & `QsaSelectedSoftmaxBwdKernel`).

use super::partial_rope::emit_sin_cos;
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Backward kernel for partial NEOX RoPE (`0..rotary_dim` inverse rotation, `rotary_dim..head_dim` passthrough).
#[derive(Debug, Clone)]
pub struct PartialRopeBwdKernel {
    pub num_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    name: String,
}

impl PartialRopeBwdKernel {
    /// Create a new partial RoPE backward kernel.
    #[must_use]
    pub fn new(num_heads: u32, head_dim: u32, rotary_dim: u32) -> Self {
        assert_eq!(rotary_dim % 2, 0, "rotary_dim must be even");
        Self {
            num_heads,
            head_dim,
            rotary_dim,
            name: format!("gdn_partial_rope_bwd_h{num_heads}_d{head_dim}_r{rotary_dim}"),
        }
    }
}

impl Kernel for PartialRopeBwdKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn build_ptx(&self) -> PtxKernel {
        let head_dim = self.head_dim;
        let rotary_dim = self.rotary_dim;
        let half = rotary_dim / 2;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "dy_ptr")
            .param(PtxType::U64, "dx_ptr")
            .param(PtxType::U32, "position")
            .param(PtxType::F32, "theta_scale")
            .shared_memory(0)
            .build(|ctx| {
                let j = ctx.special_reg(PtxReg::TidX);
                let h = ctx.special_reg(PtxReg::CtaIdX);
                let dy_ptr = ctx.load_param_u64("dy_ptr");
                let dx_ptr = ctx.load_param_u64("dx_ptr");
                let head_off = ctx.mul_wide_u32(h, head_dim * 4);
                let dy_base = ctx.add_u64(dy_ptr, head_off);
                let dx_base = ctx.add_u64(dx_ptr, head_off);

                let half_r = ctx.mov_u32_imm(half);
                let is_rot = ctx.setp_lt_u32(j, half_r);
                ctx.branch_if_not(is_rot, "rope_bwd_check_pass");

                let position = ctx.load_param_u32("position");
                let theta_scale = ctx.load_param_f32("theta_scale");
                let theta = ctx.cvt_f32_u32(position);
                let step = ctx.mov_u32_imm(0);
                ctx.label("rope_bwd_theta_loop");
                let more = ctx.setp_lt_u32(step, j);
                ctx.branch_if_not(more, "rope_bwd_theta_end");
                ctx.mul_f32_inplace(theta, theta_scale);
                ctx.add_u32_inplace(step, 1);
                ctx.branch("rope_bwd_theta_loop");
                ctx.label("rope_bwd_theta_end");

                let (sin, cos) = emit_sin_cos(ctx, theta);
                let j_off = ctx.mul_wide_u32(j, 4);
                let dy_a_addr = ctx.add_u64(dy_base, j_off);
                let dx_a_addr = ctx.add_u64(dx_base, j_off);
                let b_delta = ctx.mov_u64_imm(u64::from(half) * 4);
                let dy_b_addr = ctx.add_u64(dy_a_addr, b_delta);
                let dx_b_addr = ctx.add_u64(dx_a_addr, b_delta);
                let dy_a = ctx.ld_global_f32(dy_a_addr);
                let dy_b = ctx.ld_global_f32(dy_b_addr);

                let a_cos = ctx.mul_f32(dy_a, cos);
                let b_sin = ctx.mul_f32(dy_b, sin);
                let dx_a = ctx.add_f32(a_cos, b_sin);
                let b_cos = ctx.mul_f32(dy_b, cos);
                let a_sin = ctx.mul_f32(dy_a, sin);
                let dx_b = ctx.sub_f32(b_cos, a_sin);
                ctx.st_global_f32(dx_a_addr, dx_a);
                ctx.st_global_f32(dx_b_addr, dx_b);
                ctx.branch("rope_bwd_exit");

                ctx.label("rope_bwd_check_pass");
                let rot_r = ctx.mov_u32_imm(rotary_dim);
                let head_r = ctx.mov_u32_imm(head_dim);
                let ge_rot = ctx.setp_ge_u32(j, rot_r);
                ctx.branch_if_not(ge_rot, "rope_bwd_exit");
                let lt_head = ctx.setp_lt_u32(j, head_r);
                ctx.branch_if_not(lt_head, "rope_bwd_exit");
                let pass_off = ctx.mul_wide_u32(j, 4);
                let dy_p = ctx.add_u64(dy_base, pass_off);
                let dx_p = ctx.add_u64(dx_base, pass_off);
                let val = ctx.ld_global_f32(dy_p);
                ctx.st_global_f32(dx_p, val);

                ctx.label("rope_bwd_exit");
                ctx.ret();
            })
    }
}

/// Backward kernel for QSA selected softmax over `top_k` selected key indices.
#[derive(Debug, Clone)]
pub struct QsaSelectedSoftmaxBwdKernel {
    pub top_k: u32,
    name: String,
}

impl QsaSelectedSoftmaxBwdKernel {
    /// Create a new QSA selected softmax backward kernel.
    #[must_use]
    pub fn new(top_k: u32) -> Self {
        Self {
            top_k,
            name: format!("qsa_selected_softmax_bwd_k{top_k}"),
        }
    }
}

impl Kernel for QsaSelectedSoftmaxBwdKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn build_ptx(&self) -> PtxKernel {
        let top_k = self.top_k;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "probs")
            .param(PtxType::U64, "d_attn")
            .param(PtxType::U64, "sel_idx")
            .param(PtxType::U64, "d_scores")
            .param(PtxType::U32, "num_rows")
            .shared_memory(0)
            .build(|ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX);
                let tid = ctx.special_reg(PtxReg::TidX);
                let num_rows = ctx.load_param_u32("num_rows");
                let row_ok = ctx.setp_lt_u32(row, num_rows);
                ctx.branch_if_not(row_ok, "qsa_sm_bwd_exit");

                let top_k_r = ctx.mov_u32_imm(top_k);
                let tid_ok = ctx.setp_lt_u32(tid, top_k_r);
                ctx.branch_if_not(tid_ok, "qsa_sm_bwd_exit");

                let probs_ptr = ctx.load_param_u64("probs");
                let d_attn_ptr = ctx.load_param_u64("d_attn");
                let sel_idx_ptr = ctx.load_param_u64("sel_idx");
                let d_scores_ptr = ctx.load_param_u64("d_scores");

                let row_off = ctx.mul_wide_u32(row, top_k * 4);
                let probs_row = ctx.add_u64(probs_ptr, row_off);
                let d_attn_row = ctx.add_u64(d_attn_ptr, row_off);
                let sel_idx_row = ctx.add_u64(sel_idx_ptr, row_off);

                let dot = ctx.mov_f32_imm(0.0);
                let k = ctx.mov_u32_imm(0);
                ctx.label("qsa_sm_bwd_dot_loop");
                let more = ctx.setp_lt_u32(k, top_k_r);
                ctx.branch_if_not(more, "qsa_sm_bwd_dot_end");
                let k_off = ctx.mul_wide_u32(k, 4);
                let pk_a = ctx.add_u64(probs_row, k_off);
                let dak_a = ctx.add_u64(d_attn_row, k_off);
                let pk = ctx.ld_global_f32(pk_a);
                let dak = ctx.ld_global_f32(dak_a);
                let prod = ctx.mul_f32(pk, dak);
                ctx.add_f32_inplace(dot, prod);
                ctx.add_u32_inplace(k, 1);
                ctx.branch("qsa_sm_bwd_dot_loop");
                ctx.label("qsa_sm_bwd_dot_end");

                let t_off = ctx.mul_wide_u32(tid, 4);
                let p_a = ctx.add_u64(probs_row, t_off);
                let da_a = ctx.add_u64(d_attn_row, t_off);
                let idx_a = ctx.add_u64(sel_idx_row, t_off);
                let p = ctx.ld_global_f32(p_a);
                let da = ctx.ld_global_f32(da_a);
                let idx = ctx.ld_global_u32(idx_a);
                let diff = ctx.sub_f32(da, dot);
                let ds = ctx.mul_f32(p, diff);
                let ds_off = ctx.mul_wide_u32(idx, 4);
                let ds_a = ctx.add_u64(d_scores_ptr, ds_off);
                ctx.st_global_f32(ds_a, ds);

                ctx.label("qsa_sm_bwd_exit");
                ctx.ret();
            })
    }
}
