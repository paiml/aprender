//! PMAT-8286 (#8079 P2): causal per-block QSA indexer scores on CUDA.
//!
//! Qwen4's query-sparse-attention (QSA) indexer scores every key block for every
//! query token, then selects blocks by score. This kernel computes the score
//! matrix for one sequence:
//!
//! ```text
//! for t in 0..seq_len:
//!     for b in 0..n_blocks:
//!         if b * block_size > t:                       // strictly future block
//!             scores[t][b] = -1e30                     // causal mask
//!         else:
//!             j_start = b * block_size
//!             j_end   = min((b + 1) * block_size, t + 1)
//!             scores[t][b] = max_{j in j_start..j_end} dot(q[t], k[j]) * inv_sqrt_d
//! ```
//!
//! `q` and `k` are `[seq_len][head_dim]` row-major F32, `scores` is
//! `[seq_len][n_blocks]` row-major F32, and `n_blocks = ceil(seq_len / block_size)`.
//!
//! ## Shape
//!
//! Grid `(ceil(n_blocks / 16), ceil(seq_len / 16), 1)`, block `(16, 16, 1)`: one
//! thread per `(t, b)` cell, with `b = CtaIdX * 16 + TidX` and
//! `t = CtaIdY * 16 + TidY`. Threads outside `t < seq_len` or `b < n_blocks` exit.
//!
//! ## Numerics
//!
//! The dot product is summed in ascending `d` order with a separate multiply and add,
//! and the scale is applied after the sum, matching the CPU reference's operation
//! order. `inv_sqrt_d` is passed in as a kernel parameter, so the host computes it
//! once; `head_dim` is also a runtime parameter.

use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Edge of the square CTA: `16 x 16` threads, one per `(t, b)` cell.
const TILE: u32 = 16;

/// Score written for every strictly-future block (`b * block_size > t`).
const QSA_MASK_VALUE: f32 = -1e30;

/// Causal per-block QSA indexer score kernel for one sequence.
///
/// For Qwen4's MVP-1 indexer shape `(seq_len, head_dim, block_size) = (2048, 128, 4)`
/// this launches `grid = (32, 128, 1)` over `num_blocks = 512` blocks.
#[derive(Debug, Clone, Copy)]
pub struct QsaBlockScoreKernel {
    /// Number of tokens `T` (query rows and key rows).
    pub seq_len: u32,
    /// Width of one query or key vector `D`.
    pub head_dim: u32,
    /// Tokens per key block; must be at least 1.
    pub block_size: u32,
}

impl QsaBlockScoreKernel {
    /// Create the kernel for `seq_len` tokens of width `head_dim`, `block_size` per block.
    ///
    /// # Panics
    /// If `block_size` or `head_dim` is zero, or if `head_dim * 4` overflows `u32`.
    #[must_use]
    pub const fn new(seq_len: u32, head_dim: u32, block_size: u32) -> Self {
        assert!(block_size >= 1, "block_size must be >= 1");
        assert!(head_dim >= 1, "head_dim must be >= 1");
        assert!(
            head_dim.checked_mul(4).is_some(),
            "head_dim row bytes overflow u32"
        );
        Self {
            seq_len,
            head_dim,
            block_size,
        }
    }

    /// Number of key blocks, `ceil(seq_len / block_size)`.
    #[must_use]
    pub const fn num_blocks(&self) -> u32 {
        self.seq_len.div_ceil(self.block_size)
    }

    /// Launch grid: `(ceil(num_blocks / 16).max(1), ceil(seq_len / 16).max(1), 1)`.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        let gx = self.num_blocks().div_ceil(TILE);
        let gy = self.seq_len.div_ceil(TILE);
        (
            if gx == 0 { 1 } else { gx },
            if gy == 0 { 1 } else { gy },
            1,
        )
    }

    /// Launch block: `16 x 16` threads, one per `(t, b)` cell.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (TILE, TILE, 1)
    }
}

/// Registers shared by the emitters of one thread's cell.
struct CellRegs {
    /// Query token `t` (row index).
    t: VirtualReg,
    /// Key block `b` (column index).
    b: VirtualReg,
    /// Byte address of `q[t][0]`.
    q_row: VirtualReg,
    /// Base address of `k` (row `j` is at `k_ptr + j * row_bytes`).
    k_ptr: VirtualReg,
    /// Byte stride between rows: `head_dim * 4`.
    row_bytes: VirtualReg,
    /// The constant `4`, the size of one F32.
    four: VirtualReg,
    /// `head_dim` as a register, the dot-product loop bound.
    head_dim: VirtualReg,
    /// `1 / sqrt(head_dim)`.
    inv_sqrt_d: VirtualReg,
}

/// Emit the byte address of `scores[t][b]`.
fn emit_score_addr(
    ctx: &mut KernelBuilder<'_>,
    scores_ptr: VirtualReg,
    t: VirtualReg,
    b: VirtualReg,
    n_blocks: VirtualReg,
) -> VirtualReg {
    // (t * n_blocks + b) * 4 in 64-bit arithmetic so t * n_blocks >= 2^32 never wraps.
    let row = ctx.mul_wide_u32_reg(t, n_blocks);
    let b64 = ctx.cvt_u64_u32(b);
    let idx = ctx.add_u64(row, b64);
    let off = ctx.mul_u64(idx, 4);
    ctx.add_u64(scores_ptr, off)
}

/// Emit `dot(q[t], k_row)` summed in ascending `d` order, multiply then add.
fn emit_dot(ctx: &mut KernelBuilder<'_>, r: &CellRegs, k_row: VirtualReg) -> VirtualReg {
    let dot = ctx.mov_f32_imm(0.0);
    let d = ctx.mov_u32_imm(0);
    ctx.label("qsa_dot_loop");
    let go = ctx.setp_lt_u32(d, r.head_dim);
    ctx.branch_if_not(go, "qsa_dot_end");
    let off = ctx.mul_wide_u32_reg(d, r.four);
    let q_addr = ctx.add_u64(r.q_row, off);
    let k_addr = ctx.add_u64(k_row, off);
    let q_val = ctx.ld_global_f32(q_addr);
    let k_val = ctx.ld_global_f32(k_addr);
    let prod = ctx.mul_f32(q_val, k_val);
    ctx.add_f32_inplace(dot, prod);
    ctx.add_u32_inplace(d, 1);
    ctx.branch("qsa_dot_loop");
    ctx.label("qsa_dot_end");
    dot
}

/// Emit the max over `j in j_start..j_end` of `dot(q[t], k[j]) * inv_sqrt_d`.
///
/// The caller guarantees `j_start < j_end`, so the running max is always replaced by
/// a finite score before it is stored.
fn emit_block_max(
    ctx: &mut KernelBuilder<'_>,
    r: &CellRegs,
    j_start: VirtualReg,
    j_end: VirtualReg,
) -> VirtualReg {
    let best = ctx.mov_f32_imm(f32::NEG_INFINITY);
    let j = ctx.add_u32(j_start, 0);
    ctx.label("qsa_j_loop");
    let go = ctx.setp_lt_u32(j, j_end);
    ctx.branch_if_not(go, "qsa_j_end");
    let k_off = ctx.mul_wide_u32_reg(j, r.row_bytes);
    let k_row = ctx.add_u64(r.k_ptr, k_off);
    let dot = emit_dot(ctx, r, k_row);
    let score = ctx.mul_f32(dot, r.inv_sqrt_d);
    ctx.max_f32_inplace(best, score);
    ctx.add_u32_inplace(j, 1);
    ctx.branch("qsa_j_loop");
    ctx.label("qsa_j_end");
    best
}

/// Emit the body of one `(t, b)` cell: mask a future block, or score a visible one.
fn emit_cell(ctx: &mut KernelBuilder<'_>, r: &CellRegs, out: &CellOut) {
    let block_size = out.block_size;
    // b * block_size: first key of this block.
    let j_start = ctx.mul_lo_u32(r.b, block_size);
    let store_addr = emit_score_addr(ctx, out.scores_ptr, r.t, r.b, out.n_blocks);

    // Strictly future block: j_start > t, i.e. t < j_start.
    let future = ctx.setp_lt_u32(r.t, j_start);
    ctx.branch_if_not(future, "qsa_visible");
    let mask = ctx.mov_f32_imm(QSA_MASK_VALUE);
    ctx.st_global_f32(store_addr, mask);
    ctx.branch("qsa_exit");

    ctx.label("qsa_visible");
    // j_end = min(j_start + block_size, t + 1)
    let block_end = ctx.add_u32_reg(j_start, block_size);
    let t_plus_one = ctx.add_u32(r.t, 1);
    let j_end = ctx.min_u32(block_end, t_plus_one);
    let best = emit_block_max(ctx, r, j_start, j_end);
    ctx.st_global_f32(store_addr, best);
}

/// Scalar parameters and output pointer that the cell emitter reads.
struct CellOut {
    scores_ptr: VirtualReg,
    n_blocks: VirtualReg,
    block_size: VirtualReg,
}

/// Emit the whole kernel body: thread indexing, bounds, row setup, then the cell.
fn emit_qsa_body(ctx: &mut KernelBuilder<'_>) {
    let tid_x = ctx.special_reg(PtxReg::TidX);
    let tid_y = ctx.special_reg(PtxReg::TidY);
    let cta_x = ctx.special_reg(PtxReg::CtaIdX);
    let cta_y = ctx.special_reg(PtxReg::CtaIdY);
    let tile = ctx.mov_u32_imm(TILE);
    let b = ctx.mad_lo_u32(cta_x, tile, tid_x);
    let t = ctx.mad_lo_u32(cta_y, tile, tid_y);

    let seq_len = ctx.load_param_u32("seq_len");
    let n_blocks = ctx.load_param_u32("n_blocks");
    let t_ok = ctx.setp_lt_u32(t, seq_len);
    ctx.branch_if_not(t_ok, "qsa_exit");
    let b_ok = ctx.setp_lt_u32(b, n_blocks);
    ctx.branch_if_not(b_ok, "qsa_exit");

    let q_ptr = ctx.load_param_u64("q_ptr");
    let k_ptr = ctx.load_param_u64("k_ptr");
    let scores_ptr = ctx.load_param_u64("scores_ptr");
    let head_dim = ctx.load_param_u32("head_dim");
    let head_zero = ctx.setp_lt_u32_imm(head_dim, 1);
    ctx.branch_if(head_zero, "qsa_exit");
    let block_size = ctx.load_param_u32("block_size");
    let inv_sqrt_d = ctx.load_param_f32("inv_sqrt_d");

    let four = ctx.mov_u32_imm(4);
    let row_bytes = ctx.mul_u32_reg(head_dim, four);
    let q_off = ctx.mul_wide_u32_reg(t, row_bytes);
    let q_row = ctx.add_u64(q_ptr, q_off);

    let regs = CellRegs {
        t,
        b,
        q_row,
        k_ptr,
        row_bytes,
        four,
        head_dim,
        inv_sqrt_d,
    };
    let out = CellOut {
        scores_ptr,
        n_blocks,
        block_size,
    };
    emit_cell(ctx, &regs, &out);

    ctx.label("qsa_exit");
    ctx.ret();
}

impl Kernel for QsaBlockScoreKernel {
    fn name(&self) -> &str {
        "qwen4_qsa_block_score"
    }

    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "q_ptr") // [seq_len][head_dim]
            .param(PtxType::U64, "k_ptr") // [seq_len][head_dim]
            .param(PtxType::U64, "scores_ptr") // [seq_len][n_blocks], written in full
            .param(PtxType::U32, "seq_len")
            .param(PtxType::U32, "n_blocks")
            .param(PtxType::U32, "head_dim")
            .param(PtxType::U32, "block_size")
            .param(PtxType::F32, "inv_sqrt_d") // 1 / sqrt(head_dim), computed by the host
            .shared_memory(0)
            .build(emit_qsa_body)
    }
}

#[cfg(test)]
mod ptx_tests {
    use super::*;

    #[test]
    fn qsa_block_score_ptx_shape() {
        let kernel = QsaBlockScoreKernel::new(2048, 128, 4);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry qwen4_qsa_block_score"), "{ptx}");
        for param in [
            "q_ptr",
            "k_ptr",
            "scores_ptr",
            "seq_len",
            "n_blocks",
            "head_dim",
            "block_size",
            "inv_sqrt_d",
        ] {
            assert!(ptx.contains(param), "missing param {param}:\n{ptx}");
        }
        assert!(ptx.contains("qsa_dot_loop"), "{ptx}");
    }

    #[test]
    fn qsa_block_score_geometry_qwen4_mvp1() {
        let kernel = QsaBlockScoreKernel::new(2048, 128, 4);
        assert_eq!(kernel.num_blocks(), 512);
        assert_eq!(kernel.grid(), (32, 128, 1));
        assert_eq!(kernel.block(), (16, 16, 1));
    }

    #[test]
    fn qsa_block_score_geometry_non_divisible() {
        let kernel = QsaBlockScoreKernel::new(17, 8, 4);
        assert_eq!(kernel.num_blocks(), 5);
        assert_eq!(kernel.grid(), (1, 2, 1));
        assert_eq!(kernel.block(), (16, 16, 1));
    }

    #[test]
    #[should_panic(expected = "block_size must be >= 1")]
    fn qsa_block_score_zero_block_size_is_refused() {
        let _ = QsaBlockScoreKernel::new(17, 8, 0);
    }

    #[test]
    #[should_panic(expected = "head_dim must be >= 1")]
    fn qsa_block_score_zero_head_dim_is_refused() {
        let _ = QsaBlockScoreKernel::new(17, 0, 4);
    }

    #[test]
    fn qsa_block_score_zero_seq_len_grid_is_nonzero() {
        let g = QsaBlockScoreKernel::new(0, 128, 4).grid();
        assert!(g.0 >= 1 && g.1 >= 1 && g.2 >= 1, "zero grid: {g:?}");
    }

    #[test]
    fn qsa_block_score_ptx_uses_wide_score_offset() {
        let ptx = QsaBlockScoreKernel::new(65537, 64, 1).emit_ptx();
        assert_eq!(ptx.matches("mad.lo.u32").count(), 2, "{ptx}");
        assert!(ptx.contains("cvt.u64.u32"), "{ptx}");
        assert!(ptx.contains("mul.lo.u64"), "{ptx}");
    }
}

/// Device parity against a verbatim port of the causal block-score reference.
#[cfg(test)]
#[cfg(feature = "cuda")]
mod qsa_block_score_device_tests {
    use super::QsaBlockScoreKernel;
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use crate::kernels::Kernel;

    /// Seeded LCG producing values in `[-scale, scale)`; no `rand` dependency.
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

    /// Verbatim CPU reference: causal per-block max of scaled dot products.
    fn reference(
        q: &[f32],
        k: &[f32],
        seq_len: usize,
        head_dim: usize,
        block_size: usize,
    ) -> Vec<f32> {
        let n_blocks = seq_len.div_ceil(block_size);
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; seq_len * n_blocks];
        for t in 0..seq_len {
            for b in 0..n_blocks {
                let j_start = b * block_size;
                out[t * n_blocks + b] = if j_start > t {
                    -1e30_f32
                } else {
                    let j_end = ((b + 1) * block_size).min(t + 1);
                    let mut best = f32::NEG_INFINITY;
                    for j in j_start..j_end {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[t * head_dim + d] * k[j * head_dim + d];
                        }
                        best = best.max(dot * inv_sqrt_d);
                    }
                    best
                };
            }
        }
        out
    }

    /// Compile and launch `kernel` with raw device pointers as arguments.
    fn launch(
        ctx: &CudaContext,
        stream: &CudaStream,
        kernel: &QsaBlockScoreKernel,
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
        // SAFETY: every pointer argument is a live device allocation sized by the caller
        // to `seq_len * head_dim` or `seq_len * n_blocks` floats, which is the extent the
        // kernel indexes; grid and block are the kernel's documented launch shape.
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &config, &mut raw)
                .expect("kernel launch");
        }
        stream.synchronize().expect("stream synchronize");
    }

    /// Run the kernel on the device and return the `[seq_len][n_blocks]` scores.
    fn run(
        ctx: &CudaContext,
        stream: &CudaStream,
        q: &[f32],
        k: &[f32],
        seq_len: usize,
        head_dim: usize,
        block_size: usize,
    ) -> Vec<f32> {
        let kernel = QsaBlockScoreKernel::new(seq_len as u32, head_dim as u32, block_size as u32);
        let n_blocks = kernel.num_blocks() as usize;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let q_buf = GpuBuffer::from_host(ctx, q).expect("q");
        let k_buf = GpuBuffer::from_host(ctx, k).expect("k");
        let s_buf = GpuBuffer::<f32>::new(ctx, seq_len * n_blocks).expect("scores");
        let mut args = [
            q_buf.as_ptr(),
            k_buf.as_ptr(),
            s_buf.as_ptr(),
            u64::from(kernel.seq_len),
            u64::from(kernel.num_blocks()),
            u64::from(kernel.head_dim),
            u64::from(kernel.block_size),
            u64::from(inv_sqrt_d.to_bits()),
        ];
        launch(ctx, stream, &kernel, &mut args);
        let mut got = vec![0.0f32; seq_len * n_blocks];
        s_buf.copy_to_host(&mut got).expect("download");
        got
    }

    #[test]
    fn qsa_block_score_matches_cpu_reference() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("qsa_block_score: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");

        // 37 tokens: not a multiple of block_size (4) and not a multiple of the 16-wide CTA.
        let (seq_len, head_dim, block_size) = (37usize, 64usize, 4usize);
        let n_blocks = seq_len.div_ceil(block_size);
        let mut rng = Lcg::new(0x8286_0001);
        let q = rng.vec(seq_len * head_dim, 1.0);
        let mut k = rng.vec(seq_len * head_dim, 1.0);
        // Needle: key 21 (block 5) is a scaled copy of query 30, so the score of
        // (t = 30, block = 5) is a large, non-trivial peak.
        let needle_j = 21usize;
        let needle_t = 30usize;
        for d in 0..head_dim {
            k[needle_j * head_dim + d] = 3.0 * q[needle_t * head_dim + d];
        }

        let want = reference(&q, &k, seq_len, head_dim, block_size);
        let got = run(&ctx, &stream, &q, &k, seq_len, head_dim, block_size);
        assert_eq!(got.len(), want.len());

        let needle_score = want[needle_t * n_blocks + needle_j / block_size];
        assert!(
            needle_score > 2.0,
            "needle peak must be non-trivial, got {needle_score}"
        );

        let mut max_abs = 0.0f32;
        for t in 0..seq_len {
            for b in 0..n_blocks {
                let i = t * n_blocks + b;
                if b * block_size > t {
                    assert_eq!(
                        got[i].to_bits(),
                        (-1e30_f32).to_bits(),
                        "future block (t={t}, b={b}) must be exactly -1e30, got {}",
                        got[i]
                    );
                }
                max_abs = max_abs.max((got[i] - want[i]).abs());
            }
        }
        assert!(max_abs <= 1e-4, "max |gpu - cpu| = {max_abs}, limit 1e-4");
    }

    #[test]
    fn qsa_block_score_causal_mask_blocks_future_mutation() {
        let Ok(ctx) = CudaContext::new(0) else {
            println!("qsa_block_score mutation: no CUDA device — SKIPPED.");
            return;
        };
        let stream = CudaStream::new(&ctx).expect("stream");

        let (seq_len, head_dim, block_size) = (37usize, 64usize, 4usize);
        let n_blocks = seq_len.div_ceil(block_size);
        let mut rng = Lcg::new(0x8286_0002);
        let q = rng.vec(seq_len * head_dim, 1.0);
        let k = rng.vec(seq_len * head_dim, 1.0);

        let base = run(&ctx, &stream, &q, &k, seq_len, head_dim, block_size);

        // Future keys (t > 15) are blown up; queries 0..16 must not see them.
        let mut k_mut = k.clone();
        for v in &mut k_mut[16 * head_dim..] {
            *v = 1e4;
        }
        let mutated = run(&ctx, &stream, &q, &k_mut, seq_len, head_dim, block_size);

        // The mutation must reach the kernel, or the bitwise check below is vacuous.
        assert_ne!(
            base[(seq_len - 1) * n_blocks + (seq_len - 1) / block_size].to_bits(),
            mutated[(seq_len - 1) * n_blocks + (seq_len - 1) / block_size].to_bits(),
            "the future-key mutation must change the scores of the last query"
        );

        for t in 0..16 {
            for b in 0..n_blocks {
                let i = t * n_blocks + b;
                assert_eq!(
                    base[i].to_bits(),
                    mutated[i].to_bits(),
                    "score (t={t}, b={b}) read a future key: {} vs {}",
                    base[i],
                    mutated[i]
                );
            }
        }
    }
}
