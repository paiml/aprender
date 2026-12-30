//! Q4-CUDA-07b2 (#8079): Fused Qwen4 BF16 GEMV kernel (`hc_*_up`, `output.weight` LM-head)
//! and device-side deterministic lowest-index tie-breaking Argmax kernel (NaN fail-closed ->
//! `u32::MAX`, reducing 248,320 logits on-GPU to a single 4-byte `u32` token ID).

use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl, PtxMemory};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

/// Sentinel returned by [`Qwen4DeviceArgmaxKernel`] when any logit is NaN (fail-closed).
pub const QWEN4_ARGMAX_NAN_SENTINEL: u32 = u32::MAX;
const ARGMAX_THREADS: u32 = 256;
/// Maximum vocab size (`u32::MAX - 256`) so `i += 256` in the scan loop can never wrap `u32`.
pub const QWEN4_ARGMAX_MAX_VOCAB: u32 = u32::MAX - ARGMAX_THREADS;

/// BF16 matrix-vector multiply (`out[r] = dot(W_bf16[r, 0..cols], x[0..cols])`, fixed-grid).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4Bf16GemvKernel { rows: u32, cols: u32 }
#[rustfmt::skip]
impl Qwen4Bf16GemvKernel {
    /// Create a BF16 GEMV kernel with checked dimension/byte overflow validation.
    #[must_use] pub const fn new(rows: u32, cols: u32) -> Self {
        assert!(rows > 0 && cols > 0, "BF16 GEMV dims must be positive");
        assert!(matches!(rows.checked_mul(cols), Some(n) if n.checked_mul(2).is_some()), "BF16 matrix overflow");
        Self { rows, cols }
    }
    #[doc = "Fixed launch grid (rows, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (self.rows, 1, 1) }
    #[doc = "Launch block (32, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (32, 1, 1) }
    #[doc = "Shared memory bytes (128 B = 32 per-lane BF16->f32 bitcast slots)."] #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { 128 }
}

/// Device-side deterministic lowest-index tie-breaking Argmax with NaN fail-closed (`u32::MAX`).
#[derive(Debug, Clone, Copy)]
#[rustfmt::skip]
pub struct Qwen4DeviceArgmaxKernel { vocab_size: u32 }
#[rustfmt::skip]
impl Qwen4DeviceArgmaxKernel {
    /// Create a device-side Argmax kernel (`1 <= vocab_size <= u32::MAX - 256`).
    #[must_use] pub const fn new(vocab_size: u32) -> Self {
        assert!(vocab_size > 0 && vocab_size <= QWEN4_ARGMAX_MAX_VOCAB, "vocab_size must be in 1..=u32::MAX-256");
        Self { vocab_size }
    }
    #[doc = "Fixed launch grid (1, 1, 1)."] #[must_use] pub const fn grid(&self) -> (u32, u32, u32) { (1, 1, 1) }
    #[doc = "Launch block (256, 1, 1)."] #[must_use] pub const fn block(&self) -> (u32, u32, u32) { (ARGMAX_THREADS, 1, 1) }
    #[doc = "Shared memory bytes (256 * 12 = 3072 B for val/idx/nan reduction)."] #[must_use] pub const fn shared_mem_bytes(&self) -> u32 { ARGMAX_THREADS * 12 }
}

#[rustfmt::skip]
impl Kernel for Qwen4Bf16GemvKernel {
    fn name(&self) -> &str { "qwen4_bf16_gemv" }
    fn build_ptx(&self) -> PtxKernel {
        let (rows, cols) = (self.rows, self.cols);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "w_bf16_ptr").param(PtxType::U64, "x_ptr").param(PtxType::U64, "out_ptr")
            .shared_memory(128)
            .build(move |ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let rows_r = ctx.mov_u32_imm(rows); let oob = ctx.setp_ge_u32(row, rows_r); ctx.branch_if(oob, "exit");
                let w_ptr = ctx.load_param_u64("w_bf16_ptr"); let x_ptr = ctx.load_param_u64("x_ptr");
                let row_el = ctx.mul_u32(row, cols); let row_off = ctx.mul_wide_u32(row_el, 2); let w_row = ctx.add_u64(w_ptr, row_off);
                let lane4 = ctx.mul_u32(lane, 4); let lane_s = ctx.cvt_u64_u32(lane4);
                let c16 = ctx.mov_u32_imm(16); let cols_r = ctx.mov_u32_imm(cols);
                let acc = ctx.mov_f32_imm(0.0); let k = ctx.mov_u32_imm(0); ctx.add_u32_reg_inplace(k, lane);
                ctx.label("k_loop");
                let done = ctx.setp_ge_u32(k, cols_r); ctx.branch_if(done, "k_done");
                let k2 = ctx.mul_wide_u32(k, 2); let wa = ctx.add_u64(w_row, k2);
                let raw16 = ctx.ld_global_u16(wa); let u32_lo = ctx.cvt_u32_u16(raw16); let bits = ctx.shl_u32(u32_lo, c16);
                ctx.st_shared_u32(lane_s, bits); let wv = ctx.ld_shared_f32(lane_s);
                let k4 = ctx.mul_wide_u32(k, 4); let xa = ctx.add_u64(x_ptr, k4); let xv = ctx.ld_global_f32(xa);
                ctx.fma_f32_inplace(acc, wv, xv);
                ctx.add_u32_inplace(k, 32); ctx.branch("k_loop");
                ctx.label("k_done");
                let mut sum = acc;
                for off in [16, 8, 4, 2, 1] { let other = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, other); }
                let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let out_ptr = ctx.load_param_u64("out_ptr"); let r4 = ctx.mul_wide_u32(row, 4); let oa = ctx.add_u64(out_ptr, r4);
                ctx.st_global_f32(oa, sum);
                ctx.label("exit"); ctx.ret();
            })
    }
}

/// Runtime-shaped BF16 matrix-vector multiply (`out[r] = dot(W_bf16[r, 0..k], x[0..k])`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4Bf16Gemv1Kernel;

#[rustfmt::skip]
impl Kernel for Qwen4Bf16Gemv1Kernel {
    fn name(&self) -> &str { "qwen4_bf16_gemv1" }
    fn build_ptx(&self) -> PtxKernel {
        PtxKernel::new(self.name())
            .param(PtxType::U64, "w_bf16_ptr").param(PtxType::U64, "x_ptr").param(PtxType::U64, "out_ptr")
            .param(PtxType::U32, "k_dim").param(PtxType::U32, "n_dim")
            .shared_memory(128)
            .build(|ctx| {
                let row = ctx.special_reg(PtxReg::CtaIdX); let lane = ctx.special_reg(PtxReg::TidX);
                let n_dim = ctx.load_param_u32("n_dim"); let k_dim = ctx.load_param_u32("k_dim");
                let oob = ctx.setp_ge_u32(row, n_dim); ctx.branch_if(oob, "exit");
                let w_ptr = ctx.load_param_u64("w_bf16_ptr"); let x_ptr = ctx.load_param_u64("x_ptr");
                let row_el = ctx.mul_wide_u32_reg(row, k_dim); let row_off = ctx.mul_u64(row_el, 2);
                let w_row = ctx.add_u64(w_ptr, row_off);
                let lane4 = ctx.mul_u32(lane, 4); let lane_s = ctx.cvt_u64_u32(lane4);
                let c16 = ctx.mov_u32_imm(16);
                let acc = ctx.mov_f32_imm(0.0); let k = ctx.mov_u32_imm(0); ctx.add_u32_reg_inplace(k, lane);
                ctx.label("k_loop");
                let done = ctx.setp_ge_u32(k, k_dim); ctx.branch_if(done, "k_done");
                let k2 = ctx.mul_wide_u32(k, 2); let wa = ctx.add_u64(w_row, k2);
                let raw16 = ctx.ld_global_u16(wa); let u32_lo = ctx.cvt_u32_u16(raw16); let bits = ctx.shl_u32(u32_lo, c16);
                ctx.st_shared_u32(lane_s, bits); let wv = ctx.ld_shared_f32(lane_s);
                let k4 = ctx.mul_wide_u32(k, 4); let xa = ctx.add_u64(x_ptr, k4); let xv = ctx.ld_global_f32(xa);
                ctx.fma_f32_inplace(acc, wv, xv);
                ctx.add_u32_inplace(k, 32); ctx.branch("k_loop");
                ctx.label("k_done");
                let mut sum = acc;
                for off in [16, 8, 4, 2, 1] { let other = ctx.shfl_down_f32(sum, off, 0xFFFF_FFFF); sum = ctx.add_f32(sum, other); }
                let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(lane, z0); ctx.branch_if(nl0, "exit");
                let out_ptr = ctx.load_param_u64("out_ptr"); let r4 = ctx.mul_wide_u32(row, 4); let oa = ctx.add_u64(out_ptr, r4);
                ctx.st_global_f32(oa, sum);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[rustfmt::skip]
impl Kernel for Qwen4DeviceArgmaxKernel {
    fn name(&self) -> &str { "qwen4_device_argmax" }
    fn build_ptx(&self) -> PtxKernel {
        let vocab = self.vocab_size;
        let (idx_smem_off, nan_smem_off) = (ARGMAX_THREADS * 4, ARGMAX_THREADS * 8);
        PtxKernel::new(self.name())
            .param(PtxType::U64, "logits_ptr").param(PtxType::U64, "out_token_ptr")
            .shared_memory((ARGMAX_THREADS * 12) as usize)
            .build(move |ctx| {
                let tid = ctx.special_reg(PtxReg::TidX);
                let logits_ptr = ctx.load_param_u64("logits_ptr");
                let vocab_r = ctx.mov_u32_imm(vocab);
                let abs_mask = ctx.mov_u32_imm(0x7FFF_FFFF); let exp_inf = ctx.mov_u32_imm(0x7F80_0000);
                let best_v = ctx.mov_f32_imm(f32::NEG_INFINITY);
                let best_i = ctx.mov_u32_imm(QWEN4_ARGMAX_NAN_SENTINEL);
                let saw_nan = ctx.mov_u32_imm(0); let one_u = ctx.mov_u32_imm(1);
                let i = ctx.mov_u32_imm(0); ctx.add_u32_reg_inplace(i, tid);
                ctx.label("scan_loop");
                let done = ctx.setp_ge_u32(i, vocab_r); ctx.branch_if(done, "scan_done");
                let i4 = ctx.mul_wide_u32(i, 4); let la = ctx.add_u64(logits_ptr, i4);
                let bits = ctx.ld_global_u32(la); let abs_b = ctx.and_u32(bits, abs_mask);
                let is_nan = ctx.setp_gt_u32(abs_b, exp_inf); ctx.branch_if(is_nan, "mark_nan");
                let v = ctx.ld_global_f32(la);
                let gt = ctx.setp_gt_f32(v, best_v); ctx.branch_if(gt, "take_i");
                let eq = ctx.setp_eq_f32(v, best_v); let lt_i = ctx.setp_lt_u32(i, best_i);
                let tie_win = ctx.and_pred(eq, lt_i); ctx.branch_if(tie_win, "take_i");
                ctx.branch("scan_next");
                ctx.label("mark_nan"); ctx.mov_u32_reg(saw_nan, one_u); ctx.branch("scan_next");
                ctx.label("take_i"); ctx.mov_f32_reg(best_v, v); ctx.mov_u32_reg(best_i, i);
                ctx.label("scan_next"); ctx.add_u32_inplace(i, ARGMAX_THREADS); ctx.branch("scan_loop");
                ctx.label("scan_done");

                let t4 = ctx.mul_u32(tid, 4); let sv_a = ctx.cvt_u64_u32(t4);
                let ti = ctx.add_u32(t4, idx_smem_off); let si_a = ctx.cvt_u64_u32(ti);
                let tn = ctx.add_u32(t4, nan_smem_off); let sn_a = ctx.cvt_u64_u32(tn);
                ctx.st_shared_f32(sv_a, best_v); ctx.st_shared_u32(si_a, best_i); ctx.st_shared_u32(sn_a, saw_nan);
                ctx.bar_sync(0);

                let mut stride = ARGMAX_THREADS / 2;
                while stride >= 1 {
                    let lbl_skip = format!("r_skip_{stride}"); let lbl_take = format!("r_take_{stride}");
                    let st_r = ctx.mov_u32_imm(stride); let oob = ctx.setp_ge_u32(tid, st_r); ctx.branch_if(oob, &lbl_skip);
                    let p_id = ctx.add_u32(tid, stride); let p4 = ctx.mul_u32(p_id, 4);
                    let pv_a = ctx.cvt_u64_u32(p4);
                    let pi_o = ctx.add_u32(p4, idx_smem_off); let pi_a = ctx.cvt_u64_u32(pi_o);
                    let pn_o = ctx.add_u32(p4, nan_smem_off); let pn_a = ctx.cvt_u64_u32(pn_o);
                    let na = ctx.ld_shared_u32(sn_a); let nb = ctx.ld_shared_u32(pn_a);
                    let n_or = ctx.or_u32(na, nb); ctx.st_shared_u32(sn_a, n_or);
                    let va = ctx.ld_shared_f32(sv_a); let vb = ctx.ld_shared_f32(pv_a);
                    let ia = ctx.ld_shared_u32(si_a); let ib = ctx.ld_shared_u32(pi_a);
                    let gt = ctx.setp_gt_f32(vb, va); ctx.branch_if(gt, &lbl_take);
                    let eq = ctx.setp_eq_f32(vb, va); let lt = ctx.setp_lt_u32(ib, ia);
                    let tw = ctx.and_pred(eq, lt); ctx.branch_if(tw, &lbl_take);
                    ctx.branch(&lbl_skip);
                    ctx.label(&lbl_take); ctx.st_shared_f32(sv_a, vb); ctx.st_shared_u32(si_a, ib);
                    ctx.label(&lbl_skip); ctx.bar_sync(0);
                    stride /= 2;
                }
                let z0 = ctx.mov_u32_imm(0); let nl0 = ctx.setp_ne_u32(tid, z0); ctx.branch_if(nl0, "exit");
                let out_ptr = ctx.load_param_u64("out_token_ptr");
                let z_nan = ctx.mov_u64_imm(u64::from(nan_smem_off)); let any_nan = ctx.ld_shared_u32(z_nan);
                let has_nan = ctx.setp_ne_u32(any_nan, z0); ctx.branch_if(has_nan, "store_nan");
                let z_idx = ctx.mov_u64_imm(u64::from(idx_smem_off)); let win_idx = ctx.ld_shared_u32(z_idx);
                ctx.st_global_u32(out_ptr, win_idx); ctx.branch("exit");
                ctx.label("store_nan");
                let sent = ctx.mov_u32_imm(QWEN4_ARGMAX_NAN_SENTINEL); ctx.st_global_u32(out_ptr, sent);
                ctx.label("exit"); ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_lm_head_bf16_tests.rs"]
mod tests;
