//! Qwen4 4-stream HC output merge fused with the final RMSNorm (#8292, #8079 P2).
//!
//! ```text
//! merged[t, d] = sum_{s=0..S-1} merge_weights[s] * streams[t, s, d]
//! out[t, d]    = merged[t, d] * norm_weight[d] / sqrt(mean_d(merged[t, d]^2) + eps)
//! ```
//!
//! Grid: `(seq_len, 1, 1)`, Block: `(32, 1, 1)` — one warp per token. Lane `l`
//! strides `d = l, l + 32, ...`. The merge is recomputed in the second pass, so the
//! kernel needs no shared memory and no intermediate buffer.

use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{KernelBuilder, PtxKernel, PtxReg, PtxType, VirtualReg};

/// Lanes in one warp; one warp handles one token.
const WARP: u32 = 32;

/// Shuffle member mask covering all 32 lanes.
const FULL_MASK: u32 = 0xFFFF_FFFF;

/// Fused Qwen4 HC output merge and RMSNorm, one warp per token.
///
/// `streams` is F32 `[seq_len, num_streams, hidden_dim]`, `merge_weights` is F32
/// `[num_streams]`, `norm_weight` is F32 `[hidden_dim]`, and `out` is F32
/// `[seq_len, hidden_dim]`. The `seq_len` and `eps` values are kernel parameters.
#[derive(Debug, Clone, Copy)]
pub struct HcOutputMergeKernel {
    /// Number of HC streams merged per token (`S`).
    pub num_streams: u32,
    /// Hidden dimension (`D`).
    pub hidden_dim: u32,
    /// Number of tokens (`T`). Also the launch grid's x extent.
    pub seq_len: u32,
}

impl HcOutputMergeKernel {
    /// Create the kernel.
    ///
    /// # Panics
    ///
    /// Panics when `num_streams` or `hidden_dim` is zero.
    #[must_use]
    pub const fn new(num_streams: u32, hidden_dim: u32, seq_len: u32) -> Self {
        assert!(
            num_streams >= 1,
            "HcOutputMergeKernel needs num_streams >= 1"
        );
        assert!(hidden_dim >= 1, "HcOutputMergeKernel needs hidden_dim >= 1");
        let Some(elems) = num_streams.checked_mul(hidden_dim) else {
            panic!("HcOutputMergeKernel row bytes overflow u32");
        };
        assert!(
            elems.checked_mul(4).is_some(),
            "HcOutputMergeKernel row bytes overflow u32"
        );
        Self {
            num_streams,
            hidden_dim,
            seq_len,
        }
    }

    /// Launch grid: one CTA per token.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        (if self.seq_len == 0 { 1 } else { self.seq_len }, 1, 1)
    }

    /// Launch block: one warp.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (WARP, 1, 1)
    }
}

impl Kernel for HcOutputMergeKernel {
    fn name(&self) -> &str {
        "qwen4_hc_output_merge_rmsnorm"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_streams = self.num_streams;
        let hidden_dim = self.hidden_dim;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "streams_ptr")
            .param(PtxType::U64, "merge_weights_ptr")
            .param(PtxType::U64, "norm_weight_ptr")
            .param(PtxType::U64, "out_ptr")
            .param(PtxType::U32, "seq_len")
            .param(PtxType::F32, "eps")
            .shared_memory(0)
            .build(|ctx| emit_body(ctx, num_streams, hidden_dim))
    }
}

/// Emits the whole kernel body: token guard, sum of squares, norm, store.
fn emit_body(ctx: &mut KernelBuilder<'_>, num_streams: u32, hidden_dim: u32) {
    let token = ctx.special_reg(PtxReg::CtaIdX);
    let seq_len = ctx.load_param_u32("seq_len");
    let past_end = ctx.setp_ge_u32(token, seq_len);
    ctx.branch_if(past_end, "exit");

    let lane = ctx.special_reg(PtxReg::TidX);
    let streams_ptr = ctx.load_param_u64("streams_ptr");
    let weights_ptr = ctx.load_param_u64("merge_weights_ptr");
    let norm_ptr = ctx.load_param_u64("norm_weight_ptr");
    let out_ptr = ctx.load_param_u64("out_ptr");
    let eps = ctx.load_param_f32("eps");

    let hidden_u32 = ctx.mov_u32_imm(hidden_dim);
    let four = ctx.mov_u32_imm(4);

    // Row bases for this token: streams[t, 0, 0] and out[t, 0].
    let stream_row = ctx.mul_wide_u32(token, num_streams * hidden_dim * 4);
    let stream_base = ctx.add_u64(streams_ptr, stream_row);
    let out_row = ctx.mul_wide_u32(token, hidden_dim * 4);
    let out_base = ctx.add_u64(out_ptr, out_row);

    // Merge weights are token-independent; load them once.
    let weights = load_merge_weights(ctx, weights_ptr, num_streams);

    // Pass 1: sum of squares of the merged row, strided across lanes.
    let sum_sq = ctx.mov_f32_imm(0.0);
    let idx = ctx.mov_u32_imm(0);
    ctx.label("sum_loop");
    let elem = ctx.add_u32_reg(idx, lane);
    let in_range = ctx.setp_lt_u32(elem, hidden_u32);
    ctx.branch_if_not(in_range, "sum_end");
    let elem_bytes = ctx.mul_wide_u32_reg(elem, four);
    let merged = emit_merged(ctx, stream_base, &weights, elem_bytes, hidden_dim);
    ctx.fma_f32_inplace(sum_sq, merged, merged);
    ctx.add_u32_inplace(idx, WARP);
    ctx.branch("sum_loop");
    ctx.label("sum_end");

    // inv_rms = 1 / sqrt(mean(merged^2) + eps), broadcast to every lane.
    let total = warp_total(ctx, sum_sq);
    let hidden_f32 = ctx.cvt_f32_u32(hidden_u32);
    let mean_sq = ctx.div_f32(total, hidden_f32);
    let mean_sq_eps = ctx.add_f32(mean_sq, eps);
    let inv_rms = ctx.rsqrt_f32(mean_sq_eps);

    // Pass 2: recompute the merge, scale by inv_rms and the norm weight, store.
    let col_idx = ctx.mov_u32_imm(0);
    ctx.label("norm_loop");
    let col = ctx.add_u32_reg(col_idx, lane);
    let col_in_range = ctx.setp_lt_u32(col, hidden_u32);
    ctx.branch_if_not(col_in_range, "exit");
    let col_bytes = ctx.mul_wide_u32_reg(col, four);
    let merged_out = emit_merged(ctx, stream_base, &weights, col_bytes, hidden_dim);
    let normalized = ctx.mul_f32(merged_out, inv_rms);
    let norm_addr = ctx.add_u64(norm_ptr, col_bytes);
    let gamma = ctx.ld_global_f32(norm_addr);
    let result = ctx.mul_f32(normalized, gamma);
    let out_addr = ctx.add_u64(out_base, col_bytes);
    ctx.st_global_f32(out_addr, result);
    ctx.add_u32_inplace(col_idx, WARP);
    ctx.branch("norm_loop");

    ctx.label("exit");
    ctx.ret();
}

/// Loads `merge_weights[0..num_streams]` into registers.
fn load_merge_weights(
    ctx: &mut KernelBuilder<'_>,
    weights_ptr: VirtualReg,
    num_streams: u32,
) -> Vec<VirtualReg> {
    (0..num_streams)
        .map(|s| {
            let offset = ctx.mov_u64_imm(u64::from(s) * 4);
            let addr = ctx.add_u64(weights_ptr, offset);
            ctx.ld_global_f32(addr)
        })
        .collect()
}

/// Emits `sum_s weights[s] * streams[t, s, d]` for the element at `elem_bytes`
/// (`d * 4`) within a token row whose base is `stream_base`. Unrolled over streams.
fn emit_merged(
    ctx: &mut KernelBuilder<'_>,
    stream_base: VirtualReg,
    weights: &[VirtualReg],
    elem_bytes: VirtualReg,
    hidden_dim: u32,
) -> VirtualReg {
    let acc = ctx.mov_f32_imm(0.0);
    let stream_stride = u64::from(hidden_dim) * 4;
    for (s, weight) in (0_u64..).zip(weights) {
        let stream_off = ctx.mov_u64_imm(s * stream_stride);
        let row = ctx.add_u64(stream_base, stream_off);
        let addr = ctx.add_u64(row, elem_bytes);
        let value = ctx.ld_global_f32(addr);
        ctx.fma_f32_inplace(acc, *weight, value);
    }
    acc
}

/// Butterfly-reduces `value` across the warp; every lane receives the total.
fn warp_total(ctx: &mut KernelBuilder<'_>, value: VirtualReg) -> VirtualReg {
    for offset in [16_u32, 8, 4, 2, 1] {
        let other = ctx.shfl_down_f32(value, offset, FULL_MASK);
        ctx.add_f32_inplace(value, other);
    }
    ctx.shfl_idx_f32(value, 0, FULL_MASK)
}

#[cfg(test)]
mod ptx_tests {
    use super::*;

    #[test]
    fn qwen4_hc_output_merge_ptx_has_entry_and_six_params() {
        let ptx = HcOutputMergeKernel::new(4, 2048, 8).emit_ptx();
        assert!(
            ptx.contains(".entry qwen4_hc_output_merge_rmsnorm"),
            "{ptx}"
        );
        for param in [
            ".param .u64 streams_ptr",
            ".param .u64 merge_weights_ptr",
            ".param .u64 norm_weight_ptr",
            ".param .u64 out_ptr",
            ".param .u32 seq_len",
            ".param .f32 eps",
        ] {
            assert!(ptx.contains(param), "missing `{param}` in:\n{ptx}");
        }
        assert!(ptx.contains("%ctaid.x"), "{ptx}");
    }

    #[test]
    fn qwen4_hc_output_merge_ptx_unrolls_every_stream() {
        let ptx = HcOutputMergeKernel::new(4, 2048, 8).emit_ptx();
        // 4 merge weights, 4 stream loads in pass 1, 4 in pass 2, 1 norm weight.
        assert_eq!(ptx.matches("ld.global.f32").count(), 4 + 4 + 4 + 1, "{ptx}");
        assert!(!ptx.contains(".shared"), "{ptx}");
    }

    #[test]
    fn qwen4_hc_output_merge_grid_and_block() {
        let kernel = HcOutputMergeKernel::new(4, 2048, 8);
        assert_eq!(kernel.grid(), (8, 1, 1));
        assert_eq!(kernel.block(), (32, 1, 1));
        assert_eq!(kernel.name(), "qwen4_hc_output_merge_rmsnorm");
    }

    #[test]
    #[should_panic(expected = "num_streams >= 1")]
    fn qwen4_hc_output_merge_rejects_zero_streams() {
        let _ = HcOutputMergeKernel::new(0, 2048, 8);
    }

    #[test]
    #[should_panic(expected = "hidden_dim >= 1")]
    fn qwen4_hc_output_merge_rejects_zero_hidden_dim() {
        let _ = HcOutputMergeKernel::new(4, 0, 8);
    }

    #[test]
    fn qwen4_hc_output_merge_zero_seq_len_grid_is_nonzero() {
        let g = HcOutputMergeKernel::new(4, 2048, 0).grid();
        assert!(g.0 >= 1 && g.1 >= 1 && g.2 >= 1, "zero grid: {g:?}");
    }
}

/// Device parity against an f64-accumulated CPU reference.
#[cfg(test)]
#[cfg(feature = "cuda")]
mod hc_output_merge_device_tests {
    use super::HcOutputMergeKernel;
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use crate::kernels::Kernel;

    const S: usize = 4;
    const D: usize = 2048;
    const SEQ: usize = 5;
    const EPS: f32 = 1e-6;

    /// Seeded LCG producing values in roughly `[-scale, scale)`; deterministic, no `rand`.
    struct Lcg(u32);

    impl Lcg {
        fn new(seed: u32) -> Self {
            Self(seed)
        }

        fn next_scaled(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = f32::from(((self.0 >> 16) & 0xFFFF) as u16) / 32768.0 - 1.0;
            unit * scale
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_scaled(scale)).collect()
        }
    }

    /// Compile `kernel` and launch it; each `args` entry is a raw kernel argument slot.
    fn run_kernel(
        ctx: &CudaContext,
        stream: &CudaStream,
        kernel: &HcOutputMergeKernel,
        args: &mut [u64],
    ) {
        let ptx = kernel.emit_ptx();
        let mut module = CudaModule::from_ptx(ctx, &ptx).expect("module from ptx");
        let config = LaunchConfig {
            grid: kernel.grid(),
            block: kernel.block(),
            shared_mem: 0,
        };
        let mut raw: Vec<*mut std::ffi::c_void> = args
            .iter_mut()
            .map(|a| std::ptr::from_mut(a).cast())
            .collect();
        // SAFETY: every pointer argument is a live device allocation sized to the
        // extent the kernel indexes (`seq_len` tokens of `S * D` / `D` floats), and
        // grid/block are the kernel's own launch shape.
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &config, &mut raw)
                .expect("kernel launch");
        }
        stream.synchronize().expect("stream synchronize");
    }

    /// Merge and RMSNorm, every token, accumulated in f64.
    fn cpu_reference(streams: &[f32], weights: &[f32], norm_w: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; SEQ * D];
        for t in 0..SEQ {
            let row = &streams[t * S * D..(t + 1) * S * D];
            let merged: Vec<f64> = (0..D)
                .map(|d| {
                    (0..S)
                        .map(|s| f64::from(weights[s]) * f64::from(row[s * D + d]))
                        .sum()
                })
                .collect();
            let mean_sq = merged.iter().map(|m| m * m).sum::<f64>() / D as f64;
            let inv_rms = 1.0 / (mean_sq + f64::from(EPS)).sqrt();
            for d in 0..D {
                out[t * D + d] = (merged[d] * inv_rms * f64::from(norm_w[d])) as f32;
            }
        }
        out
    }

    #[test]
    fn hc_output_merge_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("hc_output_merge: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");

        let mut rng = Lcg::new(0x8292_0004);
        let weights = rng.vec(S, 1.0);
        let norm_w = rng.vec(D, 1.0);
        let mut streams = rng.vec(SEQ * S * D, 1.0);
        // Token 0 merges to all zeros: its output must be exactly 0.0, which
        // shows the tokens do not leak into each other.
        streams[..S * D].fill(0.0);

        let want = cpu_reference(&streams, &weights, &norm_w);

        let streams_buf = GpuBuffer::from_host(&ctx, &streams).expect("streams");
        let weights_buf = GpuBuffer::from_host(&ctx, &weights).expect("weights");
        let norm_buf = GpuBuffer::from_host(&ctx, &norm_w).expect("norm");
        let out_buf = GpuBuffer::<f32>::new(&ctx, SEQ * D).expect("out");

        let kernel = HcOutputMergeKernel::new(S as u32, D as u32, SEQ as u32);
        // Scalar parameters travel as the low bytes of a u64 slot: the runtime
        // passes the address of each slot, and the kernel reads 4 bytes from it.
        let seq_arg = u64::from(SEQ as u32);
        let eps_arg = u64::from(EPS.to_bits());
        let mut args = [
            streams_buf.as_ptr(),
            weights_buf.as_ptr(),
            norm_buf.as_ptr(),
            out_buf.as_ptr(),
            seq_arg,
            eps_arg,
        ];
        run_kernel(&ctx, &stream, &kernel, &mut args);

        let mut got = vec![0.0f32; SEQ * D];
        out_buf.copy_to_host(&mut got).expect("download");

        assert!(
            got[..D].iter().all(|v| *v == 0.0),
            "token 0 merges to zero and must come out exactly 0.0"
        );
        assert!(
            want[D..2 * D].iter().any(|v| v.abs() > 1e-3),
            "token 1 reference is ~zero; the comparison would not test anything"
        );
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-4, "worst |gpu - cpu| = {max_abs}, limit 1e-4");
    }
}
