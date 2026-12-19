//! Q4-QLORA-02 (#8079): Fused bias-corrected AdamW optimizer step PTX kernel for LoRA
//! `A`/`B` adapter updates on GB10 (`sm_121a`). Single launch, in-place, zero host sync.

use crate::kernels::Kernel;
use crate::ptx::builder::{PtxArithmetic, PtxComparison, PtxControl};
use crate::ptx::{PtxKernel, PtxReg, PtxType};

const BLOCK_THREADS: u32 = 256;

/// Fused in-place decoupled AdamW step kernel (`grid=(ceil(n/256), 1, 1)`, `block=(256, 1, 1)`).
/// Updates `param`, `m`, `v` in-place:
/// - `m = beta1 * m + (1 - beta1) * g`
/// - `v = beta2 * v + (1 - beta2) * g^2`
/// - `param = param * (1 - lr * weight_decay) - lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + eps)`
#[derive(Debug, Clone, Copy)]
pub struct Qwen4FusedAdamwStepKernel {
    n: u32,
}

impl Qwen4FusedAdamwStepKernel {
    /// Create a fused AdamW step kernel for `n` scalar parameters (`n > 0`).
    #[must_use]
    pub const fn new(n: u32) -> Self {
        assert!(n > 0, "n must be positive");
        Self { n }
    }

    /// Number of scalar parameters updated by this kernel.
    #[must_use]
    pub const fn n(&self) -> u32 {
        self.n
    }

    /// Launch grid `(ceil(n / 256), 1, 1)`.
    #[must_use]
    pub const fn grid(&self) -> (u32, u32, u32) {
        (self.n.div_ceil(BLOCK_THREADS), 1, 1)
    }

    /// Launch block `(256, 1, 1)`.
    #[must_use]
    pub const fn block(&self) -> (u32, u32, u32) {
        (BLOCK_THREADS, 1, 1)
    }

    /// Precompute bias-correction inverses `(1 / (1 - beta1^step), 1 / (1 - beta2^step))`.
    ///
    /// # Errors
    /// Returns `Err` if `step == 0`, `step > i32::MAX as u32`, or either beta is outside `[0, 1)`.
    pub fn bias_correction_inverses(
        beta1: f32,
        beta2: f32,
        step: u32,
    ) -> Result<(f32, f32), &'static str> {
        if step == 0 || step > i32::MAX as u32 {
            return Err("AdamW step must be in 1..=i32::MAX");
        }
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err("betas must lie in [0, 1)");
        }
        let t = step as i32;
        let bc1 = 1.0 - f64::from(beta1).powi(t);
        let bc2 = 1.0 - f64::from(beta2).powi(t);
        Ok(((1.0 / bc1) as f32, (1.0 / bc2) as f32))
    }
}

impl Kernel for Qwen4FusedAdamwStepKernel {
    fn name(&self) -> &str {
        "qwen4_fused_adamw_step"
    }

    fn build_ptx(&self) -> PtxKernel {
        let n = self.n;
        PtxKernel::new(self.name())
            .param(PtxType::U64, "param_ptr")
            .param(PtxType::U64, "grad_ptr")
            .param(PtxType::U64, "m_ptr")
            .param(PtxType::U64, "v_ptr")
            .param(PtxType::F32, "lr")
            .param(PtxType::F32, "beta1")
            .param(PtxType::F32, "beta2")
            .param(PtxType::F32, "eps")
            .param(PtxType::F32, "weight_decay")
            .param(PtxType::F32, "inv_bc1")
            .param(PtxType::F32, "inv_bc2")
            .build(move |ctx| {
                let bid = ctx.special_reg(PtxReg::CtaIdX);
                let tid = ctx.special_reg(PtxReg::TidX);
                let base = ctx.mul_u32(bid, BLOCK_THREADS);
                let idx = ctx.add_u32_reg(base, tid);
                let n_r = ctx.mov_u32_imm(n);
                let oob = ctx.setp_ge_u32(idx, n_r);
                ctx.branch_if(oob, "exit");

                let off = ctx.mul_wide_u32(idx, 4);
                let p_base = ctx.load_param_u64("param_ptr");
                let g_base = ctx.load_param_u64("grad_ptr");
                let m_base = ctx.load_param_u64("m_ptr");
                let v_base = ctx.load_param_u64("v_ptr");
                let p_addr = ctx.add_u64(p_base, off);
                let g_addr = ctx.add_u64(g_base, off);
                let m_addr = ctx.add_u64(m_base, off);
                let v_addr = ctx.add_u64(v_base, off);

                let p = ctx.ld_global_f32(p_addr);
                let g = ctx.ld_global_f32(g_addr);
                let m = ctx.ld_global_f32(m_addr);
                let v = ctx.ld_global_f32(v_addr);

                let lr = ctx.load_param_f32("lr");
                let b1 = ctx.load_param_f32("beta1");
                let b2 = ctx.load_param_f32("beta2");
                let eps = ctx.load_param_f32("eps");
                let wd = ctx.load_param_f32("weight_decay");
                let inv_bc1 = ctx.load_param_f32("inv_bc1");
                let inv_bc2 = ctx.load_param_f32("inv_bc2");

                let one = ctx.mov_f32_imm(1.0);
                let one_m_b1 = ctx.sub_f32(one, b1);
                let one_m_b2 = ctx.sub_f32(one, b2);
                let b1m = ctx.mul_f32(b1, m);
                let g1 = ctx.mul_f32(one_m_b1, g);
                let m_new = ctx.add_f32(b1m, g1);
                let g2 = ctx.mul_f32(g, g);
                let b2v = ctx.mul_f32(b2, v);
                let g2s = ctx.mul_f32(one_m_b2, g2);
                let v_new = ctx.add_f32(b2v, g2s);

                let m_hat = ctx.mul_f32(m_new, inv_bc1);
                let v_hat = ctx.mul_f32(v_new, inv_bc2);
                let sqrt_v = ctx.sqrt_f32(v_hat);
                let denom = ctx.add_f32(sqrt_v, eps);
                let ratio = ctx.div_f32(m_hat, denom);
                let step = ctx.mul_f32(lr, ratio);
                let lr_wd = ctx.mul_f32(lr, wd);
                let decay = ctx.sub_f32(one, lr_wd);
                let p_decayed = ctx.mul_f32(p, decay);
                let p_new = ctx.sub_f32(p_decayed, step);

                ctx.st_global_f32(p_addr, p_new);
                ctx.st_global_f32(m_addr, m_new);
                ctx.st_global_f32(v_addr, v_new);

                ctx.label("exit");
                ctx.ret();
            })
    }
}

#[cfg(test)]
#[path = "qwen4_fused_adamw_step_tests.rs"]
mod qwen4_fused_adamw_step_tests;
