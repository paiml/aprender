//! G9 S9i: Hyper-Connections (HC) residual mix forward + backward PTX kernels (`seq_len >= 1`).

use crate::kernels::gdn::ELEMENTWISE_BLOCK;
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxAtomic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

fn prologue(
    ctx: &mut KernelBuilder<'_>,
    seq_len: u32,
    hc: u32,
    d_dim: u32,
    exit: &str,
) -> VirtualReg {
    let tid = ctx.special_reg(PtxReg::TidX);
    let cta_x = ctx.special_reg(PtxReg::CtaIdX);
    let block = ctx.mov_u32_imm(ELEMENTWISE_BLOCK);
    let d = ctx.mad_lo_u32(cta_x, block, tid);
    let d_lim = ctx.mov_u32_imm(d_dim);
    let d_ok = ctx.setp_lt_u32(d, d_lim);
    ctx.branch_if_not(d_ok, exit);
    let t = ctx.special_reg(PtxReg::CtaIdY);
    let t_lim = ctx.mov_u32_imm(seq_len);
    let t_ok = ctx.setp_lt_u32(t, t_lim);
    ctx.branch_if_not(t_ok, exit);
    let four = ctx.mov_u32_imm(4);
    let d_off = ctx.mul_wide_u32_reg(d, four);
    let stride = ctx.mov_u32_imm(hc * d_dim * 4);
    let t_off = ctx.mul_wide_u32_reg(t, stride);
    ctx.add_u64(t_off, d_off)
}

fn s_addr(ctx: &mut KernelBuilder<'_>, base: VirtualReg, s: u32, d: u32) -> VirtualReg {
    let off = ctx.mov_u64_imm(u64::from(s) * u64::from(d) * 4);
    ctx.add_u64(base, off)
}

fn param_base(ctx: &mut KernelBuilder<'_>, name: &str, base_off: VirtualReg) -> VirtualReg {
    let p = ctx.load_param_u64(name);
    ctx.add_u64(p, base_off)
}

fn load_streams(ctx: &mut KernelBuilder<'_>, base: VirtualReg, hc: u32, d: u32) -> Vec<VirtualReg> {
    (0..hc)
        .map(|s| {
            let a = s_addr(ctx, base, s, d);
            ctx.ld_global_f32(a)
        })
        .collect()
}

fn dot_w(
    ctx: &mut KernelBuilder<'_>,
    w_ptr: VirtualReg,
    vals: &[VirtualReg],
    hc: u32,
    row: u32,
    transpose: bool,
) -> VirtualReg {
    let mut acc = ctx.mov_f32_imm(0.0);
    for k in 0..hc {
        let idx = if transpose {
            k * hc + row
        } else {
            row * hc + k
        };
        let off = ctx.mov_u64_imm(u64::from(idx) * 4);
        let addr = ctx.add_u64(w_ptr, off);
        let w = ctx.ld_global_f32(addr);
        let p = ctx.mul_f32(w, vals[k as usize]);
        acc = ctx.add_f32(acc, p);
    }
    acc
}

macro_rules! hc_seq_struct {
    ($name:ident, $prefix:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            pub seq_len: u32,
            pub hc: u32,
            pub hidden_dim: u32,
            kernel_name: String,
        }
        impl $name {
            #[must_use]
            pub fn new(seq_len: u32, hc: u32, hidden_dim: u32) -> Self {
                assert!(
                    seq_len >= 1 && hc >= 1 && hidden_dim >= 1,
                    "dims must be >= 1"
                );
                Self {
                    seq_len,
                    hc,
                    hidden_dim,
                    kernel_name: format!("{}_s{}_h{}_d{}", $prefix, seq_len, hc, hidden_dim),
                }
            }
            #[must_use]
            pub const fn grid(&self) -> (u32, u32, u32) {
                (self.hidden_dim.div_ceil(ELEMENTWISE_BLOCK), self.seq_len, 1)
            }
            #[must_use]
            pub const fn block(&self) -> (u32, u32, u32) {
                (ELEMENTWISE_BLOCK, 1, 1)
            }
        }
    };
}

hc_seq_struct!(
    HcMixSeqFwdKernel,
    "hc_mix_seq_fwd",
    "Hyper-connection residual mix forward kernel for arbitrary `seq_len >= 1`."
);
hc_seq_struct!(
    HcMixSeqBwdKernel,
    "hc_mix_seq_bwd",
    "Hyper-connection residual mix backward kernel for arbitrary `seq_len >= 1` (`d_x`, `d_w`)."
);

impl Kernel for HcMixSeqFwdKernel {
    fn name(&self) -> &str {
        &self.kernel_name
    }
    fn build_ptx(&self) -> PtxKernel {
        let (seq_len, hc, hidden_dim) = (self.seq_len, self.hc, self.hidden_dim);
        const EXIT: &str = "hc_mix_seq_fwd_exit";
        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr")
            .param(PtxType::U64, "w_ptr")
            .param(PtxType::U64, "out_ptr")
            .shared_memory(0)
            .build(|ctx| {
                let base_off = prologue(ctx, seq_len, hc, hidden_dim, EXIT);
                let x_base = param_base(ctx, "x_ptr", base_off);
                let w_ptr = ctx.load_param_u64("w_ptr");
                let out_base = param_base(ctx, "out_ptr", base_off);
                let xs = load_streams(ctx, x_base, hc, hidden_dim);
                for so in 0..hc {
                    let acc = dot_w(ctx, w_ptr, &xs, hc, so, false);
                    let a = s_addr(ctx, out_base, so, hidden_dim);
                    ctx.st_global_f32(a, acc);
                }
                ctx.label(EXIT);
                ctx.ret();
            })
    }
}

impl Kernel for HcMixSeqBwdKernel {
    fn name(&self) -> &str {
        &self.kernel_name
    }
    fn build_ptx(&self) -> PtxKernel {
        let (seq_len, hc, hidden_dim) = (self.seq_len, self.hc, self.hidden_dim);
        const EXIT: &str = "hc_mix_seq_bwd_exit";
        PtxKernel::new(self.name())
            .param(PtxType::U64, "d_out_ptr")
            .param(PtxType::U64, "x_ptr")
            .param(PtxType::U64, "w_ptr")
            .param(PtxType::U64, "d_x_ptr")
            .param(PtxType::U64, "d_w_ptr")
            .shared_memory(0)
            .build(|ctx| {
                let base_off = prologue(ctx, seq_len, hc, hidden_dim, EXIT);
                let d_out_base = param_base(ctx, "d_out_ptr", base_off);
                let x_base = param_base(ctx, "x_ptr", base_off);
                let w_ptr = ctx.load_param_u64("w_ptr");
                let d_x_base = param_base(ctx, "d_x_ptr", base_off);
                let d_w_ptr = ctx.load_param_u64("d_w_ptr");
                let d_outs = load_streams(ctx, d_out_base, hc, hidden_dim);
                let xs = load_streams(ctx, x_base, hc, hidden_dim);
                for si in 0..hc {
                    let acc = dot_w(ctx, w_ptr, &d_outs, hc, si, true);
                    let a = s_addr(ctx, d_x_base, si, hidden_dim);
                    ctx.st_global_f32(a, acc);
                }
                for so in 0..hc {
                    for si in 0..hc {
                        let p = ctx.mul_f32(d_outs[so as usize], xs[si as usize]);
                        let off = ctx.mov_u64_imm(u64::from(so * hc + si) * 4);
                        let a = ctx.add_u64(d_w_ptr, off);
                        let _ = ctx.atom_add_global_f32(a, p);
                    }
                }
                ctx.label(EXIT);
                ctx.ret();
            })
    }
}
