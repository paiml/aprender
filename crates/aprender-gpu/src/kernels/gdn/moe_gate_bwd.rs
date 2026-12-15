//! Backward pass for Qwen4 MoE shared-expert sigmoid gate: `y = sigmoid(g) * s`.
//!
//! Computes `d_s = d_y * sigmoid(g)` and
//! `d_g = sum_d(d_y * s * sigmoid(g) * (1 - sigmoid(g)))` per token.

use crate::kernels::gdn::{emit_sigmoid_f32, ELEMENTWISE_BLOCK};
use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Backward kernel for Qwen4 MoE shared-expert sigmoid gate.
#[derive(Debug, Clone)]
pub struct MoeSharedGateBwdKernel {
    /// Sequence length (number of tokens).
    pub seq_len: u32,
    /// Hidden dimension per token.
    pub hidden_dim: u32,
    kernel_name: String,
}

impl MoeSharedGateBwdKernel {
    /// Create a new `MoeSharedGateBwdKernel`.
    #[must_use]
    pub fn new(seq_len: u32, hidden_dim: u32) -> Self {
        Self {
            seq_len,
            hidden_dim,
            kernel_name: format!("moe_shared_gate_bwd_{seq_len}_{hidden_dim}"),
        }
    }

    /// Launch grid.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        (self.seq_len.div_ceil(ELEMENTWISE_BLOCK), 1, 1)
    }

    /// Launch block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (ELEMENTWISE_BLOCK, 1, 1)
    }
}

impl Kernel for MoeSharedGateBwdKernel {
    fn name(&self) -> &str {
        &self.kernel_name
    }

    fn build_ptx(&self) -> PtxKernel {
        let seq_len = self.seq_len;
        let hidden_dim = self.hidden_dim;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "g")
            .param(PtxType::U64, "s")
            .param(PtxType::U64, "d_y")
            .param(PtxType::U64, "d_s")
            .param(PtxType::U64, "d_g")
            .shared_memory(0)
            .build(|ctx| {
                let tid = ctx.special_reg(PtxReg::TidX);
                let cta = ctx.special_reg(PtxReg::CtaIdX);
                let block = ctx.mov_u32_imm(ELEMENTWISE_BLOCK);
                let t = ctx.mad_lo_u32(cta, block, tid);

                let seq_r = ctx.mov_u32_imm(seq_len);
                let in_bounds = ctx.setp_lt_u32(t, seq_r);
                ctx.branch_if_not(in_bounds, "exit");

                let g_ptr = ctx.load_param_u64("g");
                let s_ptr = ctx.load_param_u64("s");
                let dy_ptr = ctx.load_param_u64("d_y");
                let ds_ptr = ctx.load_param_u64("d_s");
                let dg_ptr = ctx.load_param_u64("d_g");

                let four = ctx.mov_u32_imm(4);
                let t_off = ctx.mul_wide_u32_reg(t, four);
                let g_addr = ctx.add_u64(g_ptr, t_off);
                let g_val = ctx.ld_global_f32(g_addr);

                let sig = emit_sigmoid_f32(ctx, g_val);
                let one = ctx.mov_f32_imm(1.0);
                let one_minus_sig = ctx.sub_f32(one, sig);
                let sig_deriv = ctx.mul_f32(sig, one_minus_sig);

                let acc = ctx.mov_f32_imm(0.0);
                let d_reg = ctx.mov_u32_imm(0);
                let h_reg = ctx.mov_u32_imm(hidden_dim);
                let base_idx = ctx.mul_u32_reg(t, h_reg);

                ctx.label("loop_d");
                let loop_cond = ctx.setp_lt_u32(d_reg, h_reg);
                ctx.branch_if_not(loop_cond, "loop_end");

                let idx = ctx.add_u32_reg(base_idx, d_reg);
                let off = ctx.mul_wide_u32_reg(idx, four);
                let dy_addr = ctx.add_u64(dy_ptr, off);
                let s_addr = ctx.add_u64(s_ptr, off);
                let ds_addr = ctx.add_u64(ds_ptr, off);

                let dy_val = ctx.ld_global_f32(dy_addr);
                let s_val = ctx.ld_global_f32(s_addr);

                let ds_val = ctx.mul_f32(dy_val, sig);
                ctx.st_global_f32(ds_addr, ds_val);

                let prod = ctx.mul_f32(dy_val, s_val);
                let term = ctx.mul_f32(prod, sig_deriv);
                ctx.add_f32_inplace(acc, term);

                ctx.add_u32_inplace(d_reg, 1);
                ctx.branch("loop_d");

                ctx.label("loop_end");
                let dg_addr = ctx.add_u64(dg_ptr, t_off);
                ctx.st_global_f32(dg_addr, acc);

                ctx.label("exit");
                ctx.ret();
            })
    }
}
