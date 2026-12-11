//! PMAT-8293 (#8079 P2): device top-k router for Qwen4's `MoE` block, with the
//! shared-expert sigmoid gate.
//!
//! One thread per token. For token `t` the kernel:
//!
//! 1. computes `shexp_gate[t] = sigmoid(shexp_logit[t])`;
//! 2. finds the row maximum and the softmax denominator over the
//!    `num_experts` router logits (`ex2.approx` after a `log2(e)` scale);
//! 3. selects the `top_k` experts by iterated argmax, skipping experts already
//!    picked and using a strict `>` so ties resolve to the **lowest** expert index;
//! 4. renormalises the selected softmax probabilities so they sum to `1.0`.
//!
//! The per-token work is serial, so there is no shared memory and no barrier:
//! the expert scan is the only loop, and `top_k` is unrolled at build time.
//!
//! Non-finite rows (any NaN or infinite logit) follow the CPU router's
//! `NonFiniteInput` rule. Selection starts from `-inf` with [`UNFILLED_EXPERT`]
//! as the sentinel, so a NaN or `-inf` logit is never picked and no expert id
//! repeats. Every weight of such a row is NaN, and a slot no finite logit fills
//! keeps id [`UNFILLED_EXPERT`]. The host treats a NaN weight as the error.
//!
//! Grid: `(ceil(seq_len / 32), 1, 1)`, Block: `(32, 1, 1)`.

use crate::kernels::gdn::{emit_exp_f32, emit_sigmoid_f32};
use crate::kernels::Kernel;
use crate::ptx::builder::{KernelBuilder, PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType, VirtualReg};

/// Threads per block (one token per thread).
const ROUTER_BLOCK: u32 = 32;

/// Label every thread past `seq_len` jumps to.
const EXIT_LABEL: &str = "qwen4_moe_router_exit";

/// Expert id a top-k slot keeps when no finite logit fills it (`u32::MAX`).
pub const UNFILLED_EXPERT: u32 = u32::MAX;

/// Top-k MoE router with a shared-expert sigmoid gate for `Qwen4`.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeRouterKernel {
    /// Router width (`256` for `Qwen4`).
    pub num_experts: u32,
    /// Experts selected per token (`8` for `Qwen4`).
    pub top_k: u32,
    /// Number of tokens.
    pub seq_len: u32,
}

impl Qwen4MoeRouterKernel {
    /// Create the kernel.
    ///
    /// # Panics
    ///
    /// Panics unless `num_experts >= 1` and `1 <= top_k <= num_experts`.
    #[must_use]
    pub const fn new(num_experts: u32, top_k: u32, seq_len: u32) -> Self {
        assert!(num_experts >= 1, "num_experts must be at least 1");
        assert!(top_k >= 1, "top_k must be at least 1");
        assert!(top_k <= num_experts, "top_k must not exceed num_experts");
        Self {
            num_experts,
            top_k,
            seq_len,
        }
    }

    /// Launch grid.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        let gx = self.seq_len.div_ceil(ROUTER_BLOCK);
        (if gx == 0 { 1 } else { gx }, 1, 1)
    }

    /// Launch block.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (ROUTER_BLOCK, 1, 1)
    }
}

impl Kernel for Qwen4MoeRouterKernel {
    fn name(&self) -> &str {
        "qwen4_moe_topk_router"
    }

    fn build_ptx(&self) -> PtxKernel {
        let num_experts = self.num_experts;
        let top_k = self.top_k;

        PtxKernel::new(self.name())
            .param(PtxType::U64, "logits_ptr") // f32 [seq_len, num_experts]
            .param(PtxType::U64, "shexp_logit_ptr") // f32 [seq_len]
            .param(PtxType::U64, "top_ids_ptr") // u32 [seq_len, top_k]
            .param(PtxType::U64, "top_weights_ptr") // f32 [seq_len, top_k]
            .param(PtxType::U64, "shexp_gate_ptr") // f32 [seq_len]
            .param(PtxType::U32, "seq_len")
            .build(move |ctx| emit_router(ctx, num_experts, top_k))
    }
}

/// Device pointers the router writes to.
#[derive(Clone, Copy)]
struct OutPtrs {
    top_ids: VirtualReg,
    top_weights: VirtualReg,
}

/// Per-token registers shared by the expert loops.
#[derive(Clone, Copy)]
struct RowRegs {
    logits_ptr: VirtualReg,
    /// `t * num_experts`, the flat index of this token's first logit.
    row_base: VirtualReg,
    /// `num_experts` as a register, for the loop bound.
    n: VirtualReg,
    max_logit: VirtualReg,
    sum_exp: VirtualReg,
    /// Sum of `logit - logit` over the row: `0.0` if every logit is finite, NaN
    /// otherwise (`inf - inf` and `NaN - NaN` are NaN).
    finite_acc: VirtualReg,
}

/// Whole-kernel body: one token per thread, `top_k` selection steps unrolled.
fn emit_router(ctx: &mut KernelBuilder<'_>, num_experts: u32, top_k: u32) {
    let tid = ctx.special_reg(PtxReg::TidX);
    let cta = ctx.special_reg(PtxReg::CtaIdX);
    let block = ctx.mov_u32_imm(ROUTER_BLOCK);
    let t = ctx.mad_lo_u32(cta, block, tid);

    let seq_len = ctx.load_param_u32("seq_len");
    let in_range = ctx.setp_lt_u32(t, seq_len);
    ctx.branch_if_not(in_range, EXIT_LABEL);

    let shexp_logit_ptr = ctx.load_param_u64("shexp_logit_ptr");
    let shexp_gate_ptr = ctx.load_param_u64("shexp_gate_ptr");
    emit_shexp_gate(ctx, t, shexp_logit_ptr, shexp_gate_ptr);

    let rr = emit_softmax_stats(ctx, t, num_experts);
    let out = OutPtrs {
        top_ids: ctx.load_param_u64("top_ids_ptr"),
        top_weights: ctx.load_param_u64("top_weights_ptr"),
    };

    let mut picked: Vec<VirtualReg> = Vec::with_capacity(top_k as usize);
    let mut probs: Vec<VirtualReg> = Vec::with_capacity(top_k as usize);
    for k in 0..top_k {
        let (expert, prob) = emit_select_step(ctx, k, &picked, rr);
        picked.push(expert);
        probs.push(prob);
    }
    emit_store(ctx, t, top_k, &picked, &probs, rr.finite_acc, out);

    ctx.label(EXIT_LABEL);
    ctx.ret();
}

/// `shexp_gate[t] = sigmoid(shexp_logit[t])`.
fn emit_shexp_gate(
    ctx: &mut KernelBuilder<'_>,
    t: VirtualReg,
    shexp_logit_ptr: VirtualReg,
    shexp_gate_ptr: VirtualReg,
) {
    let four = ctx.mov_u32_imm(4);
    let off = ctx.mul_wide_u32_reg(t, four);
    let logit_addr = ctx.add_u64(shexp_logit_ptr, off);
    let logit = ctx.ld_global_f32(logit_addr);
    let gate = emit_sigmoid_f32(ctx, logit);
    let gate_addr = ctx.add_u64(shexp_gate_ptr, off);
    ctx.st_global_f32(gate_addr, gate);
}

/// Load the row maximum and the softmax denominator for token `t`.
fn emit_softmax_stats(ctx: &mut KernelBuilder<'_>, t: VirtualReg, num_experts: u32) -> RowRegs {
    let logits_ptr = ctx.load_param_u64("logits_ptr");
    let n_imm = ctx.mov_u32_imm(num_experts);
    let row_base = ctx.mul_wide_u32_reg(t, n_imm);
    let n = n_imm;

    let max_logit = ctx.mov_f32_imm(f32::MIN);
    let finite_acc = ctx.mov_f32_imm(0.0);
    emit_expert_loop(ctx, "qwen4_max", n, |ctx, e, _next| {
        let val = load_logit(ctx, logits_ptr, row_base, e);
        ctx.max_f32_inplace(max_logit, val);
        let residue = ctx.sub_f32(val, val);
        ctx.add_f32_inplace(finite_acc, residue);
    });

    let sum_exp = ctx.mov_f32_imm(0.0);
    emit_expert_loop(ctx, "qwen4_sum", n, |ctx, e, _next| {
        let val = load_logit(ctx, logits_ptr, row_base, e);
        let shifted = ctx.sub_f32(val, max_logit);
        let weight = emit_exp_f32(ctx, shifted);
        ctx.add_f32_inplace(sum_exp, weight);
    });

    RowRegs {
        logits_ptr,
        row_base,
        n,
        max_logit,
        sum_exp,
        finite_acc,
    }
}

/// One selection step: the lowest-index expert with the largest logit that is
/// not in `picked`, and its softmax probability.
fn emit_select_step(
    ctx: &mut KernelBuilder<'_>,
    k: u32,
    picked: &[VirtualReg],
    rr: RowRegs,
) -> (VirtualReg, VirtualReg) {
    // Seeded from -inf with the sentinel: a NaN or -inf logit never wins, and a
    // slot no finite logit fills keeps UNFILLED_EXPERT instead of re-emitting 0.
    let picked_k = ctx.mov_u32_imm(UNFILLED_EXPERT);
    let best_val = ctx.mov_f32_imm(f32::NEG_INFINITY);

    emit_expert_loop(ctx, &format!("qwen4_sel{k}"), rr.n, |ctx, e, next| {
        for &prev in picked {
            let same = ctx.setp_eq_u32(e, prev);
            ctx.branch_if(same, next);
        }
        let val = load_logit(ctx, rr.logits_ptr, rr.row_base, e);
        // Strict `>`: on a tie the earlier (lower) index keeps the slot.
        let better = ctx.setp_gt_f32(val, best_val);
        ctx.branch_if_not(better, next);
        ctx.mov_f32_reg(best_val, val);
        ctx.mov_u32_reg(picked_k, e);
    });

    let shifted = ctx.sub_f32(best_val, rr.max_logit);
    let weight = emit_exp_f32(ctx, shifted);
    let prob = ctx.div_f32(weight, rr.sum_exp);
    (picked_k, prob)
}

/// Write `top_ids` and the renormalised `top_weights` for token `t`.
fn emit_store(
    ctx: &mut KernelBuilder<'_>,
    t: VirtualReg,
    top_k: u32,
    picked: &[VirtualReg],
    probs: &[VirtualReg],
    finite_acc: VirtualReg,
    out: OutPtrs,
) {
    let w_sum = ctx.mov_f32_imm(0.0);
    for &prob in probs {
        ctx.add_f32_inplace(w_sum, prob);
    }
    // NaN for a non-finite row turns every weight of that row into NaN.
    ctx.add_f32_inplace(w_sum, finite_acc);

    let row = ctx.mul_wide_u32(t, top_k);
    for (k, (&expert, &prob)) in picked.iter().zip(probs).enumerate() {
        let k64 = ctx.mov_u64_imm(k as u64);
        let idx = ctx.add_u64(row, k64);
        let off = ctx.mul_u64(idx, 4);
        let id_addr = ctx.add_u64(out.top_ids, off);
        ctx.st_global_u32(id_addr, expert);
        let weight = ctx.div_f32(prob, w_sum);
        let w_addr = ctx.add_u64(out.top_weights, off);
        ctx.st_global_f32(w_addr, weight);
    }
}

/// Load `logits[t, e]` given the token's flat base index.
fn load_logit(
    ctx: &mut KernelBuilder<'_>,
    logits_ptr: VirtualReg,
    row_base: VirtualReg,
    e: VirtualReg,
) -> VirtualReg {
    let e64 = ctx.cvt_u64_u32(e);
    let idx = ctx.add_u64(row_base, e64);
    let off = ctx.mul_u64(idx, 4);
    let addr = ctx.add_u64(logits_ptr, off);
    ctx.ld_global_f32(addr)
}

/// `for e in 0..n { body(e, next) }` as a PTX loop.
///
/// `body` may branch to `next` to skip the current expert. Labels are
/// prefixed with `prefix`, which must be unique within the kernel.
fn emit_expert_loop<F>(ctx: &mut KernelBuilder<'_>, prefix: &str, n: VirtualReg, body: F)
where
    F: FnOnce(&mut KernelBuilder<'_>, VirtualReg, &str),
{
    let head = format!("{prefix}_head");
    let next = format!("{prefix}_next");
    let end = format!("{prefix}_end");

    let e = ctx.mov_u32_imm(0);
    ctx.label(&head);
    let done = ctx.setp_ge_u32(e, n);
    ctx.branch_if(done, &end);
    body(ctx, e, &next);
    ctx.label(&next);
    ctx.add_u32_inplace(e, 1);
    ctx.branch(&head);
    ctx.label(&end);
}

#[cfg(test)]
mod ptx_tests {
    use super::*;

    #[test]
    fn qwen4_moe_router_ptx_shape() {
        let kernel = Qwen4MoeRouterKernel::new(256, 8, 64);
        let ptx = kernel.emit_ptx();
        assert!(ptx.contains(".entry qwen4_moe_topk_router"), "{ptx}");
        for param in [
            "logits_ptr",
            "shexp_logit_ptr",
            "top_ids_ptr",
            "top_weights_ptr",
            "shexp_gate_ptr",
            "seq_len",
        ] {
            assert!(ptx.contains(param), "missing param {param}:\n{ptx}");
        }
        assert!(ptx.contains("ex2.approx.f32"), "{ptx}");
        assert!(ptx.contains("st.global.u32"), "{ptx}");
    }

    /// CPU-runnable guard: the selection loop must start from `-inf` with the
    /// sentinel id. Seeding from `f32::MIN` lets a NaN or `-inf` row keep slot 0
    /// and re-emit expert 0 (#8459).
    #[test]
    fn qwen4_moe_router_selection_seeds_neg_inf_and_sentinel() {
        let ptx = Qwen4MoeRouterKernel::new(256, 8, 40).emit_ptx();
        assert!(
            ptx.contains("0FFF800000"),
            "selection must start from -inf (0FFF800000):\n{ptx}"
        );
        assert!(
            ptx.contains(&UNFILLED_EXPERT.to_string()),
            "unfilled slots must carry the sentinel {UNFILLED_EXPERT}:\n{ptx}"
        );
    }

    #[test]
    fn qwen4_moe_router_grid_and_block() {
        let kernel = Qwen4MoeRouterKernel::new(256, 8, 64);
        assert_eq!(kernel.grid(), (2, 1, 1));
        assert_eq!(kernel.block(), (32, 1, 1));
        assert_eq!(kernel.name(), "qwen4_moe_topk_router");
    }

    #[test]
    #[should_panic(expected = "top_k must be at least 1")]
    fn qwen4_moe_router_rejects_zero_top_k() {
        let _ = Qwen4MoeRouterKernel::new(256, 0, 6);
    }

    #[test]
    #[should_panic(expected = "top_k must not exceed num_experts")]
    fn qwen4_moe_router_rejects_top_k_above_num_experts() {
        let _ = Qwen4MoeRouterKernel::new(4, 5, 6);
    }

    #[test]
    fn qwen4_moe_router_zero_seq_len_grid_is_nonzero() {
        let g = Qwen4MoeRouterKernel::new(256, 8, 0).grid();
        assert!(g.0 >= 1 && g.1 >= 1 && g.2 >= 1, "zero grid: {g:?}");
    }

    #[test]
    fn qwen4_moe_router_ptx_widens_logit_and_output_indices() {
        let ptx = Qwen4MoeRouterKernel::new(256, 8, 64).emit_ptx();
        assert!(!ptx.contains("mul.lo.u32"), "{ptx}");
        assert!(ptx.contains("mul.wide.u32"), "{ptx}");
        assert!(ptx.contains("cvt.u64.u32"), "{ptx}");
        assert!(ptx.contains("mul.lo.u64"), "{ptx}");
    }
}

/// Host model of the kernel's routing rule. Runs without a device, so the
/// non-finite contract is checked on CPU-only CI.
#[cfg(test)]
mod reference {
    use super::UNFILLED_EXPERT;

    /// Returns `(top_ids, top_weights, shexp_gate)`. Iterated argmax from `-inf`
    /// with strict `>`, so ties go to the lowest index and NaN or `-inf` never
    /// win. A row with any non-finite logit gets NaN weights.
    pub(super) fn cpu_route(
        logits: &[f32],
        shexp_logit: &[f32],
        num_experts: usize,
        top_k: usize,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(shexp_logit.len() * top_k);
        let mut weights = Vec::with_capacity(shexp_logit.len() * top_k);
        for row in logits.chunks(num_experts) {
            let finite = row.iter().all(|v| v.is_finite());
            let max = row.iter().fold(f32::MIN, |m, &v| m.max(v));
            let sum: f32 = row.iter().map(|&v| (v - max).exp()).sum();

            let mut taken = vec![false; num_experts];
            let mut chosen: Vec<(u32, f32)> = Vec::with_capacity(top_k);
            for _ in 0..top_k {
                let mut best: Option<usize> = None;
                let mut best_val = f32::NEG_INFINITY;
                for (e, &v) in row.iter().enumerate() {
                    if !taken[e] && v > best_val {
                        best_val = v;
                        best = Some(e);
                    }
                }
                match best {
                    Some(e) => {
                        taken[e] = true;
                        chosen.push((e as u32, (row[e] - max).exp() / sum));
                    }
                    None => chosen.push((UNFILLED_EXPERT, 0.0)),
                }
            }
            let w_sum: f32 = if finite {
                chosen.iter().map(|c| c.1).sum()
            } else {
                f32::NAN
            };
            for (id, p) in chosen {
                ids.push(id);
                weights.push(p / w_sum);
            }
        }
        let gate = shexp_logit
            .iter()
            .map(|&g| 1.0 / (1.0 + (-g).exp()))
            .collect();
        (ids, weights, gate)
    }

    #[test]
    fn nan_logit_is_never_picked_and_row_is_nan() {
        let mut row = vec![0.5f32; 256];
        row[0] = f32::NAN;
        let (ids, weights, _) = cpu_route(&row, &[0.0], 256, 8);
        assert_eq!(ids.len(), 8);
        assert!(!ids.contains(&0), "NaN expert 0 was picked: {ids:?}");
        let distinct: std::collections::BTreeSet<u32> = ids.iter().copied().collect();
        assert_eq!(distinct.len(), 8, "duplicate expert ids: {ids:?}");
        assert!(weights.iter().all(|w| w.is_nan()), "{weights:?}");
    }

    #[test]
    fn neg_inf_logit_is_never_picked() {
        let mut row = vec![0.5f32; 256];
        row[3] = f32::NEG_INFINITY;
        let (ids, weights, _) = cpu_route(&row, &[0.0], 256, 8);
        assert!(!ids.contains(&3), "-inf expert 3 was picked: {ids:?}");
        assert!(weights.iter().all(|w| w.is_nan()), "{weights:?}");
    }

    #[test]
    fn fewer_finite_than_top_k_leaves_sentinel_slots() {
        let row = [f32::NAN, f32::NAN, 1.0, 2.0];
        let (ids, weights, _) = cpu_route(&row, &[0.0], 4, 3);
        assert_eq!(ids, vec![3, 2, UNFILLED_EXPERT]);
        assert!(weights.iter().all(|w| w.is_nan()), "{weights:?}");
    }

    #[test]
    fn finite_row_breaks_ties_to_lowest_index() {
        let row = vec![0.5f32; 256];
        let (ids, weights, _) = cpu_route(&row, &[0.0], 256, 8);
        assert_eq!(ids, (0..8).collect::<Vec<u32>>());
        assert!(
            weights.iter().all(|w| (w - 0.125).abs() <= 1e-6),
            "{weights:?}"
        );
    }
}

/// Device parity against a host reference of the same routing rule.
#[cfg(test)]
#[cfg(feature = "cuda")]
mod qwen4_moe_router_device_tests {
    use super::Qwen4MoeRouterKernel;
    use crate::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};
    use crate::kernels::Kernel;

    const NUM_EXPERTS: usize = 256;
    const TOP_K: usize = 8;

    /// Seeded LCG producing values in `[-scale, scale)`, no `rand` dependency.
    fn lcg_vec(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let unit = f32::from(((state >> 16) & 0xFFFF) as u16) / 32768.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn cpu_route(logits: &[f32], shexp_logit: &[f32]) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        super::reference::cpu_route(logits, shexp_logit, NUM_EXPERTS, TOP_K)
    }

    /// Device tests refuse to pass without a device: a silent skip is a vacuous
    /// green (#8459). Run them on a GPU runner.
    fn require_device() -> CudaContext {
        CudaContext::new(0).unwrap_or_else(|_| {
            panic!("qwen4_moe_router device test: no CUDA device; refusing to pass vacuously")
        })
    }

    /// Launch the router on the device and download its three outputs.
    fn run_router(
        ctx: &CudaContext,
        logits: &[f32],
        shexp_logit: &[f32],
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let tokens = shexp_logit.len();
        let stream = CudaStream::new(ctx).expect("stream");
        let logits_buf = GpuBuffer::from_host(ctx, logits).expect("logits");
        let shexp_buf = GpuBuffer::from_host(ctx, shexp_logit).expect("shexp logits");
        let ids_buf = GpuBuffer::from_host(ctx, &vec![0u32; tokens * TOP_K]).expect("ids");
        let weights_buf =
            GpuBuffer::from_host(ctx, &vec![0.0f32; tokens * TOP_K]).expect("weights");
        let gate_buf = GpuBuffer::from_host(ctx, &vec![0.0f32; tokens]).expect("gate");

        let kernel = Qwen4MoeRouterKernel::new(NUM_EXPERTS as u32, TOP_K as u32, tokens as u32);
        // `seq_len` is a u32 parameter. The launch takes a pointer to each
        // argument's storage, and the u64 slot's low four bytes are the value
        // on little-endian hosts.
        let mut args = [
            logits_buf.as_ptr(),
            shexp_buf.as_ptr(),
            ids_buf.as_ptr(),
            weights_buf.as_ptr(),
            gate_buf.as_ptr(),
            tokens as u64,
        ];
        launch(ctx, &stream, &kernel, &mut args);

        let mut ids = vec![0u32; tokens * TOP_K];
        ids_buf.copy_to_host(&mut ids).expect("download ids");
        let mut weights = vec![0.0f32; tokens * TOP_K];
        weights_buf
            .copy_to_host(&mut weights)
            .expect("download weights");
        let mut gate = vec![0.0f32; tokens];
        gate_buf.copy_to_host(&mut gate).expect("download gate");
        (ids, weights, gate)
    }

    fn launch(
        ctx: &CudaContext,
        stream: &CudaStream,
        kernel: &Qwen4MoeRouterKernel,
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
        // SAFETY: every pointer argument is a live device allocation sized for
        // the extent the kernel indexes; the u32 argument points at a u64 slot
        // whose low word is `seq_len`; grid and block are the kernel's launch shape.
        unsafe {
            stream
                .launch_kernel(&mut module, kernel.name(), &config, &mut raw)
                .expect("kernel launch");
        }
        stream.synchronize().expect("stream synchronize");
    }

    #[test]
    fn qwen4_moe_router_256_top8_matches_cpu_reference() {
        let ctx = require_device();
        // 40 tokens: a full 32-thread block plus a tail block of 8 (seq_len > 32).
        // Token 38 has one NaN logit. Token 39 (tail block) has only 3 finite
        // logits, fewer than top_k: its slots must be the sentinel, not a repeat.
        let tokens = 40;
        let mut logits = lcg_vec(0x8293_0001, tokens * NUM_EXPERTS, 4.0);
        logits[38 * NUM_EXPERTS + 7] = f32::NAN;
        for (e, v) in logits[39 * NUM_EXPERTS..].iter_mut().enumerate() {
            if e >= 3 {
                *v = f32::NEG_INFINITY;
            }
        }
        let shexp_logit = lcg_vec(0x8293_0002, tokens, 3.0);

        let (want_ids, want_weights, want_gate) = cpu_route(&logits, &shexp_logit);
        let (got_ids, got_weights, got_gate) = run_router(&ctx, &logits, &shexp_logit);

        assert_eq!(
            got_ids, want_ids,
            "top_ids must match the CPU reference exactly"
        );
        for (i, (g, w)) in got_weights.iter().zip(&want_weights).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "top_weights[{i}]: gpu {g} vs cpu NaN");
                continue;
            }
            assert!(
                (g - w).abs() <= 1e-3,
                "top_weights[{i}]: gpu {g} vs cpu {w}"
            );
        }
        for (t, row) in got_weights.chunks(TOP_K).enumerate() {
            // Non-finite rows are NaN by contract; their element check ran above.
            if row.iter().any(|w| w.is_nan()) {
                continue;
            }
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5, "token {t}: weights sum to {sum}");
        }
        for (i, (g, w)) in got_gate.iter().zip(&want_gate).enumerate() {
            assert!((g - w).abs() <= 1e-3, "shexp_gate[{i}]: gpu {g} vs cpu {w}");
        }
    }

    #[test]
    fn qwen4_moe_router_ties_break_to_lowest_index() {
        let ctx = require_device();
        let tokens = 6;
        // Every expert has the same logit, so every comparison is a tie.
        let logits = vec![0.5f32; tokens * NUM_EXPERTS];
        let shexp_logit = vec![0.0f32; tokens];

        let (got_ids, got_weights, got_gate) = run_router(&ctx, &logits, &shexp_logit);

        let expected: Vec<u32> = (0..TOP_K as u32).collect();
        for t in 0..tokens {
            assert_eq!(
                &got_ids[t * TOP_K..(t + 1) * TOP_K],
                expected.as_slice(),
                "token {t}"
            );
        }
        for (i, w) in got_weights.iter().enumerate() {
            assert!(
                (w - 0.125).abs() <= 1e-3,
                "top_weights[{i}] = {w}, expected 0.125"
            );
        }
        for (i, g) in got_gate.iter().enumerate() {
            assert!(
                (g - 0.5).abs() <= 1e-3,
                "shexp_gate[{i}] = {g}, expected 0.5"
            );
        }
    }
}
