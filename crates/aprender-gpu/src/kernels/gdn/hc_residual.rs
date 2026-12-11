//! PMAT-8079: Qwen4 4-stream Hyper-Connections (HC) residual kernels.
//!
//! QWEN4-001 rev 4 §3 P2. Single-token (`seq_len = 1`) device ops over `S` residual
//! streams of width `D`, laid out row-major as `[S, D]`:
//!
//! | kernel | effect |
//! |--------|--------|
//! | [`HcExpandInputKernel`] | `streams[s, d] = x[d]` for every stream `s` |
//! | [`HcPreMixKernel`] | `branch_in[d] = sum_si alpha_pre[si] * x_si`, `mixed[so, d] = sum_si beta[so, si] * x_si` |
//! | [`HcPostInjectKernel`] | `mixed[so, d] += alpha_post[so] * branch_out[d]` (in place) |
//!
//! where `x_si = streams[si, d]`. Every kernel is one thread per hidden element:
//! Grid: `(ceil(D / 256), 1, 1)`, Block: `(256, 1, 1)`. The stream count is a
//! compile-time unroll (a Rust loop over `0..num_streams`), so no device loop exists.

use crate::kernels::gdn::ELEMENTWISE_BLOCK;
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Validate compile-time HC dimensions shared by all three kernels.
const fn validate_hc_dims(num_streams: u32, hidden_dim: u32) {
    assert!(num_streams >= 1, "num_streams must be >= 1");
    assert!(hidden_dim >= 1, "hidden_dim must be >= 1");
}

/// Launch grid shared by the three kernels: one thread per hidden element.
const fn hc_grid(hidden_dim: u32) -> (u32, u32, u32) {
    let gx = hidden_dim.div_ceil(ELEMENTWISE_BLOCK);
    (if gx == 0 { 1 } else { gx }, 1, 1)
}

/// Launch block shared by the three kernels.
const fn hc_block() -> (u32, u32, u32) {
    (ELEMENTWISE_BLOCK, 1, 1)
}

/// Emit the thread's hidden index `d`, its guard against `hidden_dim`, and its
/// byte offset `4 * d`. Threads past the end branch to `exit`.
fn emit_thread_prologue(ctx: &mut KernelBuilder<'_>, hidden_dim: u32, exit: &str) -> VirtualReg {
    let tid = ctx.special_reg(PtxReg::TidX);
    let cta = ctx.special_reg(PtxReg::CtaIdX);
    let block = ctx.mov_u32_imm(ELEMENTWISE_BLOCK);
    let d = ctx.mad_lo_u32(cta, block, tid);

    let d_limit = ctx.mov_u32_imm(hidden_dim);
    let inside = ctx.setp_lt_u32(d, d_limit);
    ctx.branch_if_not(inside, exit);

    let four = ctx.mov_u32_imm(4);
    ctx.mul_wide_u32_reg(d, four)
}

/// Address of row `row` of a `[_, hidden_dim]` buffer, at the thread's column.
/// `row_base` is the buffer base already advanced by the thread's byte offset.
fn emit_row_addr(
    ctx: &mut KernelBuilder<'_>,
    row_base: VirtualReg,
    row: u32,
    hidden_dim: u32,
) -> VirtualReg {
    let row_bytes = ctx.mov_u64_imm(u64::from(row) * u64::from(hidden_dim) * 4);
    ctx.add_u64(row_base, row_bytes)
}

/// Load element `index` of a small per-stream parameter vector (broadcast read).
fn emit_load_scalar(ctx: &mut KernelBuilder<'_>, base: VirtualReg, index: u32) -> VirtualReg {
    let off = ctx.mov_u64_imm(u64::from(index) * 4);
    let addr = ctx.add_u64(base, off);
    ctx.ld_global_f32(addr)
}

/// `sum_i weights[i] * xs[i]`, accumulated in ascending `i` from zero, as the CPU
/// reference does.
fn emit_dot(ctx: &mut KernelBuilder<'_>, weights: &[VirtualReg], xs: &[VirtualReg]) -> VirtualReg {
    let mut acc = ctx.mov_f32_imm(0.0);
    for (&w, &x) in weights.iter().zip(xs) {
        let p = ctx.mul_f32(w, x);
        acc = ctx.add_f32(acc, p);
    }
    acc
}

/// Broadcast the single input `x` into all `num_streams` residual streams.
#[derive(Debug, Clone, Copy)]
pub struct HcExpandInputKernel {
    /// Residual streams `S`.
    pub num_streams: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
}

impl HcExpandInputKernel {
    /// Create the kernel.
    ///
    /// # Panics
    /// Panics when `num_streams` or `hidden_dim` is zero.
    #[must_use]
    pub const fn new(num_streams: u32, hidden_dim: u32) -> Self {
        validate_hc_dims(num_streams, hidden_dim);
        Self {
            num_streams,
            hidden_dim,
        }
    }

    /// Launch grid.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        hc_grid(self.hidden_dim)
    }

    /// Launch block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        hc_block()
    }
}

impl Kernel for HcExpandInputKernel {
    fn name(&self) -> &str {
        "qwen4_hc_expand_input"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_streams = self.num_streams;
        let hidden_dim = self.hidden_dim;
        const EXIT: &str = "qwen4_hc_expand_input_exit";

        PtxKernel::new(self.name())
            .param(PtxType::U64, "x_ptr") // [hidden_dim]
            .param(PtxType::U64, "streams_ptr") // [num_streams * hidden_dim]
            .shared_memory(0)
            .build(|ctx| {
                let d_off = emit_thread_prologue(ctx, hidden_dim, EXIT);

                let x_ptr = ctx.load_param_u64("x_ptr");
                let streams_ptr = ctx.load_param_u64("streams_ptr");
                let x_addr = ctx.add_u64(x_ptr, d_off);
                let x = ctx.ld_global_f32(x_addr);

                let streams_base = ctx.add_u64(streams_ptr, d_off);
                for s in 0..num_streams {
                    let addr = emit_row_addr(ctx, streams_base, s, hidden_dim);
                    ctx.st_global_f32(addr, x);
                }

                ctx.label(EXIT);
                ctx.ret();
            })
    }
}

/// Pre-mix: the branch input `sum_si alpha_pre[si] * x_si` and the mixed residual
/// streams `sum_si beta[so, si] * x_si`.
#[derive(Debug, Clone, Copy)]
pub struct HcPreMixKernel {
    /// Residual streams `S`.
    pub num_streams: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
}

impl HcPreMixKernel {
    /// Create the kernel.
    ///
    /// # Panics
    /// Panics when `num_streams` or `hidden_dim` is zero.
    #[must_use]
    pub const fn new(num_streams: u32, hidden_dim: u32) -> Self {
        validate_hc_dims(num_streams, hidden_dim);
        Self {
            num_streams,
            hidden_dim,
        }
    }

    /// Launch grid.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        hc_grid(self.hidden_dim)
    }

    /// Launch block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        hc_block()
    }
}

impl Kernel for HcPreMixKernel {
    fn name(&self) -> &str {
        "qwen4_hc_pre_mix"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_streams = self.num_streams;
        let hidden_dim = self.hidden_dim;
        const EXIT: &str = "qwen4_hc_pre_mix_exit";

        PtxKernel::new(self.name())
            .param(PtxType::U64, "streams_ptr") // [S, D]
            .param(PtxType::U64, "alpha_pre_ptr") // [S]
            .param(PtxType::U64, "beta_mix_ptr") // [S, S], beta[so * S + si]
            .param(PtxType::U64, "branch_in_ptr") // [D]
            .param(PtxType::U64, "mixed_ptr") // [S, D]
            .shared_memory(0)
            .build(|ctx| {
                let d_off = emit_thread_prologue(ctx, hidden_dim, EXIT);

                let streams_ptr = ctx.load_param_u64("streams_ptr");
                let alpha_ptr = ctx.load_param_u64("alpha_pre_ptr");
                let beta_ptr = ctx.load_param_u64("beta_mix_ptr");
                let branch_in_ptr = ctx.load_param_u64("branch_in_ptr");
                let mixed_ptr = ctx.load_param_u64("mixed_ptr");

                // Each stream value is loaded once and reused by every output.
                let streams_base = ctx.add_u64(streams_ptr, d_off);
                let mut xs = Vec::with_capacity(num_streams as usize);
                for si in 0..num_streams {
                    let addr = emit_row_addr(ctx, streams_base, si, hidden_dim);
                    xs.push(ctx.ld_global_f32(addr));
                }

                let alphas: Vec<VirtualReg> = (0..num_streams)
                    .map(|si| emit_load_scalar(ctx, alpha_ptr, si))
                    .collect();
                let branch = emit_dot(ctx, &alphas, &xs);
                let branch_in_addr = ctx.add_u64(branch_in_ptr, d_off);
                ctx.st_global_f32(branch_in_addr, branch);

                let mixed_base = ctx.add_u64(mixed_ptr, d_off);
                for so in 0..num_streams {
                    let row: Vec<VirtualReg> = (0..num_streams)
                        .map(|si| emit_load_scalar(ctx, beta_ptr, so * num_streams + si))
                        .collect();
                    let mixed = emit_dot(ctx, &row, &xs);
                    let addr = emit_row_addr(ctx, mixed_base, so, hidden_dim);
                    ctx.st_global_f32(addr, mixed);
                }

                ctx.label(EXIT);
                ctx.ret();
            })
    }
}

/// Post-inject: `mixed[so, d] += alpha_post[so] * branch_out[d]`, in place.
#[derive(Debug, Clone, Copy)]
pub struct HcPostInjectKernel {
    /// Residual streams `S`.
    pub num_streams: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
}

impl HcPostInjectKernel {
    /// Create the kernel.
    ///
    /// # Panics
    /// Panics when `num_streams` or `hidden_dim` is zero.
    #[must_use]
    pub const fn new(num_streams: u32, hidden_dim: u32) -> Self {
        validate_hc_dims(num_streams, hidden_dim);
        Self {
            num_streams,
            hidden_dim,
        }
    }

    /// Launch grid.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        hc_grid(self.hidden_dim)
    }

    /// Launch block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        hc_block()
    }
}

impl Kernel for HcPostInjectKernel {
    fn name(&self) -> &str {
        "qwen4_hc_post_inject"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_streams = self.num_streams;
        let hidden_dim = self.hidden_dim;
        const EXIT: &str = "qwen4_hc_post_inject_exit";

        PtxKernel::new(self.name())
            .param(PtxType::U64, "mixed_ptr") // [S, D], updated in place
            .param(PtxType::U64, "branch_out_ptr") // [D]
            .param(PtxType::U64, "alpha_post_ptr") // [S]
            .shared_memory(0)
            .build(|ctx| {
                let d_off = emit_thread_prologue(ctx, hidden_dim, EXIT);

                let mixed_ptr = ctx.load_param_u64("mixed_ptr");
                let branch_out_ptr = ctx.load_param_u64("branch_out_ptr");
                let alpha_ptr = ctx.load_param_u64("alpha_post_ptr");

                let branch_addr = ctx.add_u64(branch_out_ptr, d_off);
                let b = ctx.ld_global_f32(branch_addr);

                let mixed_base = ctx.add_u64(mixed_ptr, d_off);
                for so in 0..num_streams {
                    let a = emit_load_scalar(ctx, alpha_ptr, so);
                    let addr = emit_row_addr(ctx, mixed_base, so, hidden_dim);
                    let m = ctx.ld_global_f32(addr);
                    let scaled = ctx.mul_f32(a, b);
                    let out = ctx.add_f32(m, scaled);
                    ctx.st_global_f32(addr, out);
                }

                ctx.label(EXIT);
                ctx.ret();
            })
    }
}

#[cfg(test)]
mod ptx_tests {
    use super::*;

    /// Qwen4 production shape.
    const S: u32 = 4;
    const D: u32 = 2048;

    fn count(ptx: &str, needle: &str) -> usize {
        ptx.matches(needle).count()
    }

    #[test]
    fn qwen4_hc_expand_input_ptx_shape() {
        let kernel = HcExpandInputKernel::new(S, D);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry qwen4_hc_expand_input"), "{ptx}");
        assert!(ptx.contains("x_ptr"), "{ptx}");
        assert!(ptx.contains("streams_ptr"), "{ptx}");
        assert_eq!(count(&ptx, "ld.global.f32"), 1, "{ptx}");
        assert_eq!(count(&ptx, "st.global.f32"), S as usize, "{ptx}");
        assert_eq!(kernel.grid(), (8, 1, 1));
        assert_eq!(kernel.block(), (256, 1, 1));
    }

    #[test]
    fn qwen4_hc_pre_mix_ptx_shape() {
        let kernel = HcPreMixKernel::new(S, D);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry qwen4_hc_pre_mix"), "{ptx}");
        for name in [
            "streams_ptr",
            "alpha_pre_ptr",
            "beta_mix_ptr",
            "branch_in_ptr",
            "mixed_ptr",
        ] {
            assert!(ptx.contains(name), "missing param {name}:\n{ptx}");
        }
        // S stream loads + S alpha loads + S*S beta loads.
        assert_eq!(
            count(&ptx, "ld.global.f32"),
            (S + S + S * S) as usize,
            "{ptx}"
        );
        // One branch_in store + S mixed stores.
        assert_eq!(count(&ptx, "st.global.f32"), (S + 1) as usize, "{ptx}");
        assert_eq!(kernel.grid(), (8, 1, 1));
        assert_eq!(kernel.block(), (256, 1, 1));
    }

    #[test]
    fn qwen4_hc_post_inject_ptx_shape() {
        let kernel = HcPostInjectKernel::new(S, D);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry qwen4_hc_post_inject"), "{ptx}");
        for name in ["mixed_ptr", "branch_out_ptr", "alpha_post_ptr"] {
            assert!(ptx.contains(name), "missing param {name}:\n{ptx}");
        }
        // branch_out once + S alpha_post + S mixed.
        assert_eq!(count(&ptx, "ld.global.f32"), (1 + 2 * S) as usize, "{ptx}");
        assert_eq!(count(&ptx, "st.global.f32"), S as usize, "{ptx}");
        assert_eq!(kernel.grid(), (8, 1, 1));
        assert_eq!(kernel.block(), (256, 1, 1));
    }

    #[test]
    fn qwen4_hc_stores_scale_with_stream_count() {
        // The unroll is over `num_streams`: 2 streams must emit fewer stores than 4.
        let expand2 = HcExpandInputKernel::new(2, D).emit_ptx();
        let expand4 = HcExpandInputKernel::new(4, D).emit_ptx();
        assert_eq!(count(&expand2, "st.global.f32"), 2, "{expand2}");
        assert_eq!(count(&expand4, "st.global.f32"), 4, "{expand4}");

        let pre2 = HcPreMixKernel::new(2, D).emit_ptx();
        let pre4 = HcPreMixKernel::new(4, D).emit_ptx();
        assert_eq!(count(&pre2, "st.global.f32"), 3, "{pre2}");
        assert_eq!(count(&pre4, "st.global.f32"), 5, "{pre4}");
        assert_eq!(count(&pre2, "ld.global.f32"), 2 + 2 + 4, "{pre2}");

        let post2 = HcPostInjectKernel::new(2, D).emit_ptx();
        let post4 = HcPostInjectKernel::new(4, D).emit_ptx();
        assert_eq!(count(&post2, "st.global.f32"), 2, "{post2}");
        assert_eq!(count(&post4, "st.global.f32"), 4, "{post4}");
    }

    #[test]
    fn qwen4_hc_grid_covers_hidden_dim_with_partial_block() {
        // 2049 elements need a ninth block; the guard in each kernel masks the tail.
        assert_eq!(HcExpandInputKernel::new(S, 2049).grid(), (9, 1, 1));
        assert_eq!(HcPreMixKernel::new(S, 1).grid(), (1, 1, 1));
    }

    #[test]
    fn qwen4_hc_zero_grid_clamped_and_zero_dims_rejected() {
        assert_eq!(hc_grid(0), (1, 1, 1));
        for (s, d) in [(0, D), (S, 0)] {
            assert!(std::panic::catch_unwind(|| HcExpandInputKernel::new(s, d)).is_err());
            assert!(std::panic::catch_unwind(|| HcPreMixKernel::new(s, d)).is_err());
            assert!(std::panic::catch_unwind(|| HcPostInjectKernel::new(s, d)).is_err());
        }
    }
}

/// Device parity against verbatim ports of the Qwen4 HC residual ops.
#[cfg(test)]
#[cfg(feature = "cuda")]
mod hc_residual_device_tests {
    use super::{HcExpandInputKernel, HcPostInjectKernel, HcPreMixKernel};
    use crate::driver::{CudaContext, CudaStream, GpuBuffer};
    use crate::kernels::gdn::test_support::{assert_close, run_kernel, Lcg};

    const S: usize = 4;
    const D: usize = 2048;

    /// Reference: `streams[s, d] = x[d]`.
    fn cpu_expand(x: &[f32], s: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(s * x.len());
        for _ in 0..s {
            out.extend_from_slice(x);
        }
        out
    }

    /// Reference: `(branch_in, mixed)` from `streams`, `alpha_pre`, `beta_mix`.
    fn cpu_pre_mix(
        streams: &[f32],
        alpha: &[f32],
        beta: &[f32],
        s: usize,
        d: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut branch = vec![0.0f32; d];
        let mut mixed = vec![0.0f32; s * d];
        for di in 0..d {
            let mut acc = 0.0f32;
            for si in 0..s {
                acc += alpha[si] * streams[si * d + di];
            }
            branch[di] = acc;
            for so in 0..s {
                let mut m = 0.0f32;
                for si in 0..s {
                    m += beta[so * s + si] * streams[si * d + di];
                }
                mixed[so * d + di] = m;
            }
        }
        (branch, mixed)
    }

    /// Reference: `mixed[so, d] += alpha_post[so] * branch_out[d]`.
    fn cpu_post_inject(
        mixed: &mut [f32],
        branch_out: &[f32],
        alpha_post: &[f32],
        s: usize,
        d: usize,
    ) {
        for so in 0..s {
            for di in 0..d {
                mixed[so * d + di] += alpha_post[so] * branch_out[di];
            }
        }
    }

    /// Cosine similarity and `||a - b|| / ||b||`.
    fn cos_and_rel_l2(a: &[f32], b: &[f32]) -> (f32, f32) {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let diff: f32 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt();
        (dot / (na * nb), diff / nb)
    }

    #[test]
    fn hc_expand_input_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("qwen4_hc_expand_input: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");
        let mut rng = Lcg::new(0x8079_0001);
        let x = rng.vec(D, 2.0);
        let want = cpu_expand(&x, S);

        let x_buf = GpuBuffer::from_host(&ctx, &x).expect("x");
        let streams_buf = GpuBuffer::<f32>::new(&ctx, S * D).expect("streams");
        let kernel = HcExpandInputKernel::new(S as u32, D as u32);
        let mut args = [x_buf.as_ptr(), streams_buf.as_ptr()];
        run_kernel(
            &ctx,
            &stream,
            &kernel,
            kernel.grid(),
            kernel.block(),
            &mut args,
        );

        let mut got = vec![0.0f32; S * D];
        streams_buf.copy_to_host(&mut got).expect("download");
        assert_close(&got, &want, 1e-4, "expand_input");
    }

    #[test]
    fn hc_pre_mix_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("qwen4_hc_pre_mix: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");
        let mut rng = Lcg::new(0x8079_0002);
        let streams = rng.vec(S * D, 2.0);
        let alpha = rng.vec(S, 1.0);
        let beta = rng.vec(S * S, 1.0);
        let (want_branch, want_mixed) = cpu_pre_mix(&streams, &alpha, &beta, S, D);

        let streams_buf = GpuBuffer::from_host(&ctx, &streams).expect("streams");
        let alpha_buf = GpuBuffer::from_host(&ctx, &alpha).expect("alpha");
        let beta_buf = GpuBuffer::from_host(&ctx, &beta).expect("beta");
        let branch_buf = GpuBuffer::<f32>::new(&ctx, D).expect("branch");
        let mixed_buf = GpuBuffer::<f32>::new(&ctx, S * D).expect("mixed");
        let kernel = HcPreMixKernel::new(S as u32, D as u32);
        let mut args = [
            streams_buf.as_ptr(),
            alpha_buf.as_ptr(),
            beta_buf.as_ptr(),
            branch_buf.as_ptr(),
            mixed_buf.as_ptr(),
        ];
        run_kernel(
            &ctx,
            &stream,
            &kernel,
            kernel.grid(),
            kernel.block(),
            &mut args,
        );

        let mut got_branch = vec![0.0f32; D];
        branch_buf
            .copy_to_host(&mut got_branch)
            .expect("download branch");
        assert_close(&got_branch, &want_branch, 1e-4, "pre_mix branch_in");

        let mut got_mixed = vec![0.0f32; S * D];
        mixed_buf
            .copy_to_host(&mut got_mixed)
            .expect("download mixed");
        assert_close(&got_mixed, &want_mixed, 1e-4, "pre_mix mixed");

        // §7.2 2x gain check on device outputs: doubling the streams doubles both
        // outputs. The direction must be preserved (cos > 0.99) while the magnitude
        // moves (rel_l2 > 0.1), so a kernel that ignored its input would fail both.
        let doubled: Vec<f32> = streams.iter().map(|v| 2.0 * v).collect();
        let doubled_buf = GpuBuffer::from_host(&ctx, &doubled).expect("doubled");
        let branch2_buf = GpuBuffer::<f32>::new(&ctx, D).expect("branch2");
        let mixed2_buf = GpuBuffer::<f32>::new(&ctx, S * D).expect("mixed2");
        let mut args2 = [
            doubled_buf.as_ptr(),
            alpha_buf.as_ptr(),
            beta_buf.as_ptr(),
            branch2_buf.as_ptr(),
            mixed2_buf.as_ptr(),
        ];
        run_kernel(
            &ctx,
            &stream,
            &kernel,
            kernel.grid(),
            kernel.block(),
            &mut args2,
        );
        let mut got_mixed2 = vec![0.0f32; S * D];
        mixed2_buf
            .copy_to_host(&mut got_mixed2)
            .expect("download mixed2");
        let doubled_want: Vec<f32> = want_mixed.iter().map(|v| 2.0 * v).collect();
        assert_close(
            &got_mixed2,
            &doubled_want,
            1e-4,
            "pre_mix mixed under 2x gain",
        );
        let (cos, rel_l2) = cos_and_rel_l2(&got_mixed2, &got_mixed);
        assert!(cos > 0.99, "2x gain: cos = {cos}");
        assert!(rel_l2 > 0.1, "2x gain: rel_l2 = {rel_l2}");
    }

    #[test]
    fn hc_post_inject_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("qwen4_hc_post_inject: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");
        let mut rng = Lcg::new(0x8079_0003);
        let mixed = rng.vec(S * D, 2.0);
        let branch_out = rng.vec(D, 2.0);
        let alpha_post = rng.vec(S, 1.0);
        let mut want = mixed.clone();
        cpu_post_inject(&mut want, &branch_out, &alpha_post, S, D);

        let mixed_buf = GpuBuffer::from_host(&ctx, &mixed).expect("mixed");
        let branch_buf = GpuBuffer::from_host(&ctx, &branch_out).expect("branch_out");
        let alpha_buf = GpuBuffer::from_host(&ctx, &alpha_post).expect("alpha_post");
        let kernel = HcPostInjectKernel::new(S as u32, D as u32);
        let mut args = [mixed_buf.as_ptr(), branch_buf.as_ptr(), alpha_buf.as_ptr()];
        run_kernel(
            &ctx,
            &stream,
            &kernel,
            kernel.grid(),
            kernel.block(),
            &mut args,
        );

        let mut got = vec![0.0f32; S * D];
        mixed_buf.copy_to_host(&mut got).expect("download");
        assert_close(&got, &want, 1e-4, "post_inject");
    }
}
