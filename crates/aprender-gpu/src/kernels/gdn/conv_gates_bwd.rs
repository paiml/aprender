//! Backward PTX kernels for Gated `DeltaNet` causal conv1d+SiLU and gates.

use crate::kernels::gdn::{emit_sigmoid_f32, emit_softplus_f32, ELEMENTWISE_BLOCK};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

fn thread_idx_1d(ctx: &mut KernelBuilder<'_>) -> VirtualReg {
    let tid = ctx.special_reg(PtxReg::TidX);
    let cta = ctx.special_reg(PtxReg::CtaIdX);
    let block = ctx.mov_u32_imm(ELEMENTWISE_BLOCK);
    ctx.mad_lo_u32(cta, block, tid)
}

fn ld_at(ctx: &mut KernelBuilder<'_>, ptr: VirtualReg, off: VirtualReg) -> VirtualReg {
    let addr = ctx.add_u64(ptr, off);
    ctx.ld_global_f32(addr)
}

fn tap_offsets(
    ctx: &mut KernelBuilder<'_>,
    pos: [VirtualReg; 4],
    k_size: u32,
    k: u32,
    prefix: &str,
) -> (VirtualReg, VirtualReg, String) {
    let [t, dim_r, chan, four] = pos;
    let shift_r = ctx.mov_u32_imm(k_size - 1 - k);
    let valid = ctx.setp_ge_u32(t, shift_r);
    let skip_lbl = format!("{prefix}_{k}");
    ctx.branch_if_not(valid, &skip_lbl);
    let t_src = ctx.sub_u32_reg(t, shift_r);
    let src_idx = ctx.mad_lo_u32(t_src, dim_r, chan);
    (
        ctx.mul_wide_u32_reg(src_idx, four),
        ctx.mov_u64_imm(u64::from(k * 4)),
        skip_lbl,
    )
}

fn fma_st(
    ctx: &mut KernelBuilder<'_>,
    ptr: VirtualReg,
    off: VirtualReg,
    a: VirtualReg,
    b: VirtualReg,
) {
    let prev = ld_at(ctx, ptr, off);
    let next = ctx.fma_f32(a, b, prev);
    let addr = ctx.add_u64(ptr, off);
    ctx.st_global_f32(addr, next);
}

/// Backward PTX kernel for causal depthwise `conv1d + SiLU`.
#[derive(Debug, Clone, Copy)]
pub struct CausalConv1dSiluBwdKernel {
    /// Sequence length, channel dimension, and kernel width.
    pub seq_len: u32,
    pub dim: u32,
    pub kernel_size: u32,
}

impl CausalConv1dSiluBwdKernel {
    /// Create the backward conv1d+SiLU kernel.
    #[must_use]
    pub fn new(seq_len: u32, dim: u32, kernel_size: u32) -> Self {
        assert!(kernel_size >= 1, "kernel_size must be >= 1");
        Self {
            seq_len,
            dim,
            kernel_size,
        }
    }
}

impl Kernel for CausalConv1dSiluBwdKernel {
    fn name(&self) -> &str {
        "gdn_causal_conv1d_silu_bwd"
    }

    fn build_ptx(&self) -> PtxKernel {
        let k_size = self.kernel_size;
        let mut k = PtxKernel::new(self.name());
        for p in ["x_ptr", "w_ptr", "d_out_ptr", "dx_ptr", "dw_ptr"] {
            k = k.param(PtxType::U64, p);
        }
        for p in ["seq_len", "dim", "kernel_size"] {
            k = k.param(PtxType::U32, p);
        }
        k.shared_memory(0).build(|ctx| {
            let chan = thread_idx_1d(ctx);
            let dim_r = ctx.load_param_u32("dim");
            let in_bounds = ctx.setp_lt_u32(chan, dim_r);
            ctx.branch_if_not(in_bounds, "conv_bwd_exit");
            let [x_ptr, w_ptr, d_out_ptr, dx_ptr, dw_ptr] =
                ["x_ptr", "w_ptr", "d_out_ptr", "dx_ptr", "dw_ptr"].map(|n| ctx.load_param_u64(n));
            let seq_len_r = ctx.load_param_u32("seq_len");
            let four = ctx.mov_u32_imm(4);
            let k_imm = ctx.mov_u32_imm(k_size);
            let w_row_idx = ctx.mul_lo_u32(chan, k_imm);
            let w_row_off = ctx.mul_wide_u32_reg(w_row_idx, four);
            let w_base = ctx.add_u64(w_ptr, w_row_off);
            let dw_base = ctx.add_u64(dw_ptr, w_row_off);
            let t = ctx.mov_u32_imm(0);
            ctx.label("conv_bwd_t_loop");
            let t_lt = ctx.setp_lt_u32(t, seq_len_r);
            ctx.branch_if_not(t_lt, "conv_bwd_exit");
            let tc = ctx.mad_lo_u32(t, dim_r, chan);
            let tc_off = ctx.mul_wide_u32_reg(tc, four);
            let d_out_val = ld_at(ctx, d_out_ptr, tc_off);
            let conv_sum = ctx.mov_f32_imm(0.0);
            let pos = [t, dim_r, chan, four];
            for k in 0..k_size {
                let (src_off, k_off, skip_lbl) =
                    tap_offsets(ctx, pos, k_size, k, "conv_bwd_fwd_skip");
                let x_val = ld_at(ctx, x_ptr, src_off);
                let w_val = ld_at(ctx, w_base, k_off);
                let prod = ctx.mul_f32(x_val, w_val);
                ctx.add_f32_inplace(conv_sum, prod);
                ctx.label(&skip_lbl);
            }
            let sig = emit_sigmoid_f32(ctx, conv_sum);
            let one = ctx.mov_f32_imm(1.0);
            let oms = ctx.sub_f32(one, sig);
            let inner = ctx.fma_f32(conv_sum, oms, one);
            let sg = ctx.mul_f32(sig, inner);
            let d_conv = ctx.mul_f32(d_out_val, sg);
            for k in 0..k_size {
                let (src_off, k_off, skip_lbl) =
                    tap_offsets(ctx, pos, k_size, k, "conv_bwd_acc_skip");
                let x_val = ld_at(ctx, x_ptr, src_off);
                let w_val = ld_at(ctx, w_base, k_off);
                fma_st(ctx, dx_ptr, src_off, d_conv, w_val);
                fma_st(ctx, dw_base, k_off, d_conv, x_val);
                ctx.label(&skip_lbl);
            }
            ctx.add_u32_inplace(t, 1);
            ctx.branch("conv_bwd_t_loop");
            ctx.label("conv_bwd_exit");
            ctx.ret();
        })
    }
}

/// Backward PTX kernel for GDN decay/beta gates.
#[derive(Debug, Clone, Copy)]
pub struct GdnGatesBwdKernel {
    /// Number of elements.
    pub n: u32,
}

impl GdnGatesBwdKernel {
    /// Create the backward gates kernel.
    #[must_use]
    pub const fn new(n: u32) -> Self {
        Self { n }
    }
}

impl Kernel for GdnGatesBwdKernel {
    fn name(&self) -> &str {
        "gdn_gates_bwd"
    }

    fn build_ptx(&self) -> PtxKernel {
        let mut k = PtxKernel::new(self.name());
        for p in [
            "alpha_ptr",
            "dt_bias_ptr",
            "a_ptr",
            "d_g_ptr",
            "d_alpha_ptr",
            "d_dt_bias_ptr",
            "d_a_ptr",
        ] {
            k = k.param(PtxType::U64, p);
        }
        k.param(PtxType::U32, "n").shared_memory(0).build(|ctx| {
            let idx = thread_idx_1d(ctx);
            let n_r = ctx.load_param_u32("n");
            let in_bounds = ctx.setp_lt_u32(idx, n_r);
            ctx.branch_if_not(in_bounds, "gates_bwd_exit");
            let [alpha_ptr, dt_bias_ptr, a_ptr, d_g_ptr, d_alpha_ptr, d_dt_bias_ptr, d_a_ptr] = [
                "alpha_ptr",
                "dt_bias_ptr",
                "a_ptr",
                "d_g_ptr",
                "d_alpha_ptr",
                "d_dt_bias_ptr",
                "d_a_ptr",
            ]
            .map(|n| ctx.load_param_u64(n));
            let four = ctx.mov_u32_imm(4);
            let off = ctx.mul_wide_u32_reg(idx, four);
            let [alpha, bias, a, d_g] =
                [alpha_ptr, dt_bias_ptr, a_ptr, d_g_ptr].map(|p| ld_at(ctx, p, off));
            let pre = ctx.add_f32(alpha, bias);
            let sp = emit_softplus_f32(ctx, pre, "gdn_gates_bwd_sp");
            let sig = emit_sigmoid_f32(ctx, pre);
            let d_a = ctx.mul_f32(d_g, sp);
            let d_sp = ctx.mul_f32(d_g, a);
            let d_pre = ctx.mul_f32(d_sp, sig);
            for (p, v) in [(d_alpha_ptr, d_pre), (d_dt_bias_ptr, d_pre), (d_a_ptr, d_a)] {
                let addr = ctx.add_u64(p, off);
                ctx.st_global_f32(addr, v);
            }
            ctx.label("gates_bwd_exit");
            ctx.ret();
        })
    }
}
