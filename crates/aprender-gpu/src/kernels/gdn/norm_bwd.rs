//! Backward PTX kernels for Gated `DeltaNet` normalization layers.

use super::emit_exp_f32;
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

fn warp_reduce_sum(ctx: &mut KernelBuilder<'_>, val: VirtualReg) -> VirtualReg {
    for offset in [16, 8, 4, 2, 1] {
        let s = ctx.shfl_down_f32(val, offset, 0xFFFF_FFFF);
        ctx.add_f32_inplace(val, s);
    }
    ctx.shfl_idx_f32(val, 0, 0xFFFF_FFFF)
}

fn silu_grad(ctx: &mut KernelBuilder<'_>, z: VirtualReg, one: VirtualReg) -> [VirtualReg; 2] {
    let neg_z = ctx.neg_f32(z);
    let exp_neg = emit_exp_f32(ctx, neg_z);
    let denom = ctx.add_f32(one, exp_neg);
    let sig = ctx.div_f32(one, denom);
    let oms = ctx.sub_f32(one, sig);
    let z_oms = ctx.mul_f32(z, oms);
    let inner = ctx.add_f32(one, z_oms);
    [ctx.mul_f32(z, sig), ctx.mul_f32(sig, inner)]
}

fn load_base(ctx: &mut KernelBuilder<'_>, name: &str, hb: VirtualReg) -> VirtualReg {
    let p = ctx.load_param_u64(name);
    ctx.add_u64(p, hb)
}

fn load_at(ctx: &mut KernelBuilder<'_>, base: VirtualReg, off: VirtualReg) -> VirtualReg {
    let addr = ctx.add_u64(base, off);
    ctx.ld_global_f32(addr)
}

fn load4(ctx: &mut KernelBuilder<'_>, bases: [VirtualReg; 4], off: VirtualReg) -> [VirtualReg; 4] {
    bases.map(|b| load_at(ctx, b, off))
}

fn store_at(ctx: &mut KernelBuilder<'_>, base: VirtualReg, off: VirtualReg, val: VirtualReg) {
    let addr = ctx.add_u64(base, off);
    ctx.st_global_f32(addr, val);
}

fn mul3(ctx: &mut KernelBuilder<'_>, a: VirtualReg, b: VirtualReg, c: VirtualReg) -> VirtualReg {
    let ab = ctx.mul_f32(a, b);
    ctx.mul_f32(ab, c)
}

fn ctx_init(ctx: &mut KernelBuilder<'_>, dim: u32) -> [VirtualReg; 4] {
    let (tid, head_idx) = (
        ctx.special_reg(PtxReg::TidX),
        ctx.special_reg(PtxReg::CtaIdX),
    );
    let (dim_r, four) = (ctx.mov_u32_imm(dim), ctx.mov_u32_imm(4));
    let he = ctx.mul_u32_reg(head_idx, dim_r);
    [tid, dim_r, four, ctx.mul_wide_u32_reg(he, four)]
}

#[rustfmt::skip]
fn warp_loop(ctx: &mut KernelBuilder<'_>, tag: &str, d: VirtualReg, t: VirtualReg, f: VirtualReg, body: impl FnOnce(&mut KernelBuilder<'_>, VirtualReg)) {
    let idx = ctx.mov_u32_imm(0);
    let (l_start, l_end) = (format!("{tag}_loop"), format!("{tag}_end"));
    ctx.label(&l_start);
    let i = ctx.add_u32_reg(idx, t);
    let go = ctx.setp_lt_u32(i, d);
    ctx.branch_if_not(go, &l_end);
    let off = ctx.mul_wide_u32_reg(i, f);
    body(ctx, off);
    ctx.add_u32_inplace(idx, 32);
    ctx.branch(&l_start);
    ctx.label(&l_end);
}

#[rustfmt::skip]
macro_rules! def_norm_bwd {
    ($name:ident, $dim:ident, $prefix:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name { pub $dim: u32, pub num_heads: u32, pub eps: f32, name: String }
        impl $name {
            #[must_use] pub fn new($dim: u32, num_heads: u32, eps: f32) -> Self { Self { $dim, num_heads, eps, name: format!("{}_{}", $prefix, $dim) } }
            #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.num_heads, 1, 1) }
            #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
        }
    };
}

def_norm_bwd!(
    L2NormBwdKernel,
    head_dim,
    "gdn_l2_norm_bwd",
    "Backward pass for per-head L2 normalization."
);
def_norm_bwd!(
    GatedRmsNormBwdKernel,
    dim,
    "gdn_gated_rmsnorm_bwd",
    "Backward pass for gated RMSNorm."
);

#[rustfmt::skip]
impl Kernel for L2NormBwdKernel {
    fn name(&self) -> &str { &self.name }
    fn build_ptx(&self) -> PtxKernel {
        let (head_dim, eps) = (self.head_dim, self.eps);
        ["x_ptr", "d_out_ptr", "d_x_ptr"].into_iter().fold(PtxKernel::new(self.name()), |k, p| k.param(PtxType::U64, p)).shared_memory(0).build(|ctx| {
            let [tid, dim_r, four, hb] = ctx_init(ctx, head_dim);
            let [x_base, dout_base, dx_base] = ["x_ptr", "d_out_ptr", "d_x_ptr"].map(|n| load_base(ctx, n, hb));
            let (sq_sum, dot) = (ctx.mov_f32_imm(0.0), ctx.mov_f32_imm(0.0));
            warp_loop(ctx, "l2_bwd_sum", dim_r, tid, four, |ctx, off| {
                let [x, dout] = [load_at(ctx, x_base, off), load_at(ctx, dout_base, off)];
                ctx.fma_f32_inplace(sq_sum, x, x); ctx.fma_f32_inplace(dot, dout, x);
            });
            let (total_sq, total_dot) = (warp_reduce_sum(ctx, sq_sum), warp_reduce_sum(ctx, dot));
            let eps_r = ctx.mov_f32_imm(eps);
            let denom = ctx.add_f32(total_sq, eps_r);
            let scale = ctx.rsqrt_f32(denom);
            let coeff = mul3(ctx, scale, scale, total_dot);
            warp_loop(ctx, "l2_bwd_out", dim_r, tid, four, |ctx, off| {
                let [x, dout] = [load_at(ctx, x_base, off), load_at(ctx, dout_base, off)];
                let proj = ctx.mul_f32(coeff, x); let diff = ctx.sub_f32(dout, proj);
                let dx = ctx.mul_f32(scale, diff); store_at(ctx, dx_base, off, dx);
            });
            ctx.ret();
        })
    }
}

#[rustfmt::skip]
impl Kernel for GatedRmsNormBwdKernel {
    fn name(&self) -> &str { &self.name }
    fn build_ptx(&self) -> PtxKernel {
        let (dim, eps) = (self.dim, self.eps);
        ["o_ptr", "z_ptr", "w_ptr", "d_out_ptr", "d_o_ptr", "d_z_ptr", "d_w_ptr"].into_iter().fold(PtxKernel::new(self.name()), |k, p| k.param(PtxType::U64, p)).shared_memory(0).build(|ctx| {
            let [tid, dim_r, four, hb] = ctx_init(ctx, dim);
            let w_ptr = ctx.load_param_u64("w_ptr");
            let [o_b, z_b, do_p, do_b, dz_b, dw_b] = ["o_ptr", "z_ptr", "d_out_ptr", "d_o_ptr", "d_z_ptr", "d_w_ptr"].map(|n| load_base(ctx, n, hb));
            let sq_sum = ctx.mov_f32_imm(0.0);
            warp_loop(ctx, "grms_bwd_sq", dim_r, tid, four, |ctx, off| {
                let o = load_at(ctx, o_b, off); ctx.fma_f32_inplace(sq_sum, o, o);
            });
            let total_sq = warp_reduce_sum(ctx, sq_sum);
            let dim_f = ctx.cvt_f32_u32(dim_r); let mean_sq = ctx.div_f32(total_sq, dim_f);
            let eps_r = ctx.mov_f32_imm(eps); let denom = ctx.add_f32(mean_sq, eps_r);
            let rms = ctx.rsqrt_f32(denom); let one = ctx.mov_f32_imm(1.0);
            let dot = ctx.mov_f32_imm(0.0);
            warp_loop(ctx, "grms_bwd_dot", dim_r, tid, four, |ctx, off| {
                let [o, z, w, dout] = load4(ctx, [o_b, z_b, w_ptr, do_p], off);
                let [silu, _] = silu_grad(ctx, z, one);
                let dnorm = mul3(ctx, dout, w, silu); ctx.fma_f32_inplace(dot, dnorm, o);
            });
            let total_dot = warp_reduce_sum(ctx, dot);
            let mean_dot = ctx.div_f32(total_dot, dim_f);
            let coeff = mul3(ctx, rms, rms, mean_dot);
            warp_loop(ctx, "grms_bwd_out", dim_r, tid, four, |ctx, off| {
                let [o, z, w, dout] = load4(ctx, [o_b, z_b, w_ptr, do_p], off);
                let [silu, d_silu] = silu_grad(ctx, z, one);
                let normed = ctx.mul_f32(o, rms); let dnorm = mul3(ctx, dout, w, silu);
                let co = ctx.mul_f32(coeff, o); let diff = ctx.sub_f32(dnorm, co);
                let do_val = ctx.mul_f32(rms, diff); let nw = ctx.mul_f32(normed, w);
                let dz_val = mul3(ctx, dout, nw, d_silu); let dw_val = mul3(ctx, dout, normed, silu);
                store_at(ctx, do_b, off, do_val); store_at(ctx, dz_b, off, dz_val); store_at(ctx, dw_b, off, dw_val);
            });
            ctx.ret();
        })
    }
}
