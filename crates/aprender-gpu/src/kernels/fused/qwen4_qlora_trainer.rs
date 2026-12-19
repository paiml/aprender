//! Q4-QLORA-04 (#8079): End-to-end fused CUDA QLoRA trainer layer combining forward
//! (`Qwen4FusedNf4LoraKernel`), backward (`Qwen4FusedNf4LoraBackwardKernel` +
//! `Qwen4FusedLoraGradAbKernel`), and decoupled AdamW (`Qwen4FusedAdamwStepKernel`).
#[cfg(feature = "cuda")]
#[rustfmt::skip]
use crate::{driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig}, error::GpuError, kernels::{fused::{Qwen4FusedAdamwStepKernel, Qwen4FusedLoraGradAbKernel, Qwen4FusedNf4LoraBackwardKernel, Qwen4FusedNf4LoraKernel}, Kernel}};
/// Validated QLoRA + decoupled AdamW hyperparameters.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QloraHyperparams { lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, lora_alpha: f32, lora_rank: u32 }
#[rustfmt::skip]
impl QloraHyperparams {
    /// Construct validated QLoRA hyperparameters.
    ///
    /// # Errors
    /// Returns `Err` if any parameter is non-finite or outside its valid domain.
    pub fn new(
        lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, lora_alpha: f32, lora_rank: u32,
    ) -> Result<Self, &'static str> {
        let pos = |v: f32| v.is_finite() && v > 0.0;
        let unit = |v: f32| v.is_finite() && (0.0..1.0).contains(&v);
        if !pos(lr) { return Err("lr must be finite and > 0"); }
        if !unit(beta1) || !unit(beta2) { return Err("betas must lie in [0, 1)"); }
        if !pos(eps) || !pos(lora_alpha) { return Err("eps and lora_alpha must be finite and > 0"); }
        if !(weight_decay.is_finite() && weight_decay >= 0.0) { return Err("weight_decay must be finite and >= 0"); }
        if !(1..=65_535).contains(&lora_rank) { return Err("lora_rank must lie in 1..=65535"); }
        Ok(Self { lr, beta1, beta2, eps, weight_decay, lora_alpha, lora_rank })
    }
    /// Qwen4 contract default (`contracts/qwen4-20pct-faster-v1.yaml`: r=16, alpha=32, lr=2e-4).
    #[must_use]
    pub const fn qwen4_default() -> Self {
        Self { lr: 2e-4, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, lora_alpha: 32.0, lora_rank: 16 }
    }
    /// Effective LoRA residual scale `lora_alpha / lora_rank`.
    #[must_use] pub fn lora_scale(&self) -> f32 { self.lora_alpha / self.lora_rank as f32 }
    /// LoRA adapter rank.
    #[must_use] pub const fn lora_rank(&self) -> u32 { self.lora_rank }
    #[must_use] pub(crate) const fn opt_params(&self) -> (f32, f32, f32, f32, f32) { (self.lr, self.beta1, self.beta2, self.eps, self.weight_decay) }
}

/// Per-step scalar training metrics returned by [`Qwen4QloraLayer::step_mse`].
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QloraStepMetrics { pub step: u32, pub mse_loss: f32 }

/// Compute mean squared error loss and exact gradient `dL/dpred = (2 / len) * (pred - target)`.
/// # Errors
/// Returns `Err` if slices are empty or differ in length.
#[rustfmt::skip]
pub fn mse_loss_and_grad(pred: &[f32], target: &[f32]) -> Result<(f32, Vec<f32>), &'static str> {
    if pred.is_empty() || pred.len() != target.len() { return Err("pred and target must be non-empty and equal length"); }
    let inv_n = 1.0f64 / pred.len() as f64;
    let scale = (2.0 * inv_n) as f32;
    let (mut sum_sq, mut grad) = (0.0f64, Vec::with_capacity(pred.len()));
    for (&p, &t) in pred.iter().zip(target) { let d = p - t; sum_sq += f64::from(d) * f64::from(d); grad.push(scale * d); }
    Ok(((sum_sq * inv_n) as f32, grad))
}

/// Validate QLoRA layer dimensions and buffer lengths (unconditional for non-CUDA tests).
/// # Errors
/// Returns `Err` if dimensions or buffer lengths are invalid.
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub fn validate_qlora_layer_dims(m: u32, n: u32, k: u32, r: u32, w_len: usize, s_len: usize, a_len: usize, b_len: usize) -> Result<(), &'static str> {
    let (nu, ku) = (n as usize, k as usize);
    if m == 0 || m > 65_535 || n == 0 || k == 0 || !ku.is_multiple_of(64) || r == 0 || r > 65_535 { return Err("invalid QLoRA layer dimensions"); }
    let (a_u32, b_u32) = (r.checked_mul(k).ok_or("QLoRA adapter size overflows u32")?, n.checked_mul(r).ok_or("QLoRA adapter size overflows u32")?);
    let (w_exp, s_exp) = (nu.checked_mul(ku / 2).ok_or("QLoRA weight size overflow")?, nu.checked_mul(ku / 64).ok_or("QLoRA scale size overflow")?);
    if w_len != w_exp || s_len != s_exp || a_len != a_u32 as usize || b_len != b_u32 as usize { return Err("QLoRA weight/adapter slice length mismatch"); }
    Ok(())
}

#[cfg(feature = "cuda")]
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
fn launch_7(
    stream: &CudaStream, module: &mut CudaModule, name: &str, cfg: &LaunchConfig,
    mut a0: u64, mut a1: u64, mut a2: u64, mut a3: u64, mut a4: u64, mut sc: f32, mut a6: u64,
) -> Result<(), GpuError> {
    let mut args: [*mut std::ffi::c_void; 7] = [
        (&raw mut a0).cast(), (&raw mut a1).cast(), (&raw mut a2).cast(),
        (&raw mut a3).cast(), (&raw mut a4).cast(), (&raw mut sc).cast(), (&raw mut a6).cast(),
    ];
    unsafe { stream.launch_kernel(module, name, cfg, &mut args) }
}

#[cfg(feature = "cuda")]
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
fn launch_adamw(
    stream: &CudaStream, module: &mut CudaModule, cfg: &LaunchConfig,
    p: &GpuBuffer<f32>, g: &GpuBuffer<f32>, m: &GpuBuffer<f32>, v: &GpuBuffer<f32>,
    hp: QloraHyperparams, mut bc1: f32, mut bc2: f32,
) -> Result<(), GpuError> {
    let (mut pp, mut pg, mut pm, mut pv) = (p.as_ptr(), g.as_ptr(), m.as_ptr(), v.as_ptr());
    let (mut lr, mut b1, mut b2, mut eps, mut wd) = (hp.lr, hp.beta1, hp.beta2, hp.eps, hp.weight_decay);
    let mut args: [*mut std::ffi::c_void; 11] = [
        (&raw mut pp).cast(), (&raw mut pg).cast(), (&raw mut pm).cast(), (&raw mut pv).cast(),
        (&raw mut lr).cast(), (&raw mut b1).cast(), (&raw mut b2).cast(), (&raw mut eps).cast(),
        (&raw mut wd).cast(), (&raw mut bc1).cast(), (&raw mut bc2).cast(),
    ];
    unsafe { stream.launch_kernel(module, "qwen4_fused_adamw_step", cfg, &mut args) }
}

/// Device-resident Qwen4 NF4 + LoRA trainable linear layer (Q4-QLORA-04).
#[cfg(feature = "cuda")]
#[rustfmt::skip]
pub struct Qwen4QloraLayer {
    m: u32, n: u32, k: u32, hp: QloraHyperparams, step: u32, stream: CudaStream,
    fwd_mod: CudaModule, dx_mod: CudaModule, ab_mod: CudaModule, opt_a_mod: CudaModule, opt_b_mod: CudaModule,
    fwd_cfg: LaunchConfig, dx_cfg: LaunchConfig, ab_cfg: LaunchConfig, opt_a_cfg: LaunchConfig, opt_b_cfg: LaunchConfig,
    d_w: GpuBuffer<u8>, d_s: GpuBuffer<f32>, d_a: GpuBuffer<f32>, d_b: GpuBuffer<f32>,
    d_da: GpuBuffer<f32>, d_db: GpuBuffer<f32>, d_ma: GpuBuffer<f32>, d_va: GpuBuffer<f32>,
    d_mb: GpuBuffer<f32>, d_vb: GpuBuffer<f32>, d_x: GpuBuffer<f32>, d_y: GpuBuffer<f32>,
    d_dy: GpuBuffer<f32>, d_dx: GpuBuffer<f32>,
}

#[cfg(feature = "cuda")]
#[rustfmt::skip]
impl Qwen4QloraLayer {
    /// Allocate device buffers and compile all 4 fused QLoRA PTX modules.
    ///
    /// # Errors
    /// Returns `Err` on dimension/length mismatch or CUDA driver failure.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &CudaContext, m: u32, n: u32, k: u32,
        w_nf4: &[u8], scales: &[f32], init_a: &[f32], init_b: &[f32], hp: QloraHyperparams,
    ) -> Result<Self, GpuError> {
        let r = hp.lora_rank;
        let (mu, nu, ku, ru) = (m as usize, n as usize, k as usize, r as usize);
        validate_qlora_layer_dims(m, n, k, r, w_nf4.len(), scales.len(), init_a.len(), init_b.len())
            .map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        let (kf, kdx) = (Qwen4FusedNf4LoraKernel::new(m, n, k, r), Qwen4FusedNf4LoraBackwardKernel::new(m, n, k, r));
        let (kab, ka, kb) = (Qwen4FusedLoraGradAbKernel::new(m, n, k, r), Qwen4FusedAdamwStepKernel::new(r * k), Qwen4FusedAdamwStepKernel::new(n * r));
        let lc = |g, b| LaunchConfig { grid: g, block: b, shared_mem: 0 };
        let z = |len| GpuBuffer::from_host(ctx, &vec![0.0f32; len]);
        Ok(Self {
            m, n, k, hp, step: 0, stream: CudaStream::new(ctx)?,
            fwd_mod: CudaModule::from_ptx(ctx, &kf.emit_ptx())?, dx_mod: CudaModule::from_ptx(ctx, &kdx.emit_ptx())?,
            ab_mod: CudaModule::from_ptx(ctx, &kab.emit_ptx())?, opt_a_mod: CudaModule::from_ptx(ctx, &ka.emit_ptx())?,
            opt_b_mod: CudaModule::from_ptx(ctx, &kb.emit_ptx())?, fwd_cfg: lc(kf.grid(), kf.block()),
            dx_cfg: lc(kdx.grid(), kdx.block()), ab_cfg: lc(kab.grid(), kab.block()),
            opt_a_cfg: lc(ka.grid(), ka.block()), opt_b_cfg: lc(kb.grid(), kb.block()),
            d_w: GpuBuffer::from_host(ctx, w_nf4)?, d_s: GpuBuffer::from_host(ctx, scales)?,
            d_a: GpuBuffer::from_host(ctx, init_a)?, d_b: GpuBuffer::from_host(ctx, init_b)?,
            d_da: z(ru * ku)?, d_db: z(nu * ru)?, d_ma: z(ru * ku)?, d_va: z(ru * ku)?,
            d_mb: z(nu * ru)?, d_vb: z(nu * ru)?, d_x: z(mu * ku)?, d_y: z(mu * nu)?, d_dy: z(mu * nu)?, d_dx: z(mu * ku)?,
        })
    }
    /// Execute one fused forward -> MSE loss -> backward (`dX, dA, dB`) -> AdamW step on GPU.
    ///
    /// # Errors
    /// Returns `Err` on input length mismatch, step overflow, or CUDA error.
    pub fn step_mse(&mut self, x: &[f32], target: &[f32]) -> Result<QloraStepMetrics, GpuError> {
        let (mu, nu, ku) = (self.m as usize, self.n as usize, self.k as usize);
        if x.len() != mu * ku || target.len() != mu * nu {
            return Err(GpuError::InvalidLaunchConfig("x or target length mismatch".into()));
        }
        let sc = self.hp.lora_scale();
        self.d_x.copy_from_host(x)?;
        launch_7(&self.stream, &mut self.fwd_mod, "qwen4_fused_nf4_lora_fwd", &self.fwd_cfg, self.d_x.as_ptr(), self.d_w.as_ptr(), self.d_s.as_ptr(), self.d_a.as_ptr(), self.d_b.as_ptr(), sc, self.d_y.as_ptr())?;
        self.stream.synchronize()?;
        let mut y = vec![0.0f32; mu * nu];
        self.d_y.copy_to_host(&mut y)?;
        let (mse_loss, dy) = mse_loss_and_grad(&y, target).map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        self.d_dy.copy_from_host(&dy)?;
        launch_7(&self.stream, &mut self.dx_mod, "qwen4_fused_nf4_lora_bwd_dx", &self.dx_cfg, self.d_dy.as_ptr(), self.d_w.as_ptr(), self.d_s.as_ptr(), self.d_a.as_ptr(), self.d_b.as_ptr(), sc, self.d_dx.as_ptr())?;
        let (mut px, mut pdy, mut pa, mut pb, mut sc2, mut pda, mut pdb) = (self.d_x.as_ptr(), self.d_dy.as_ptr(), self.d_a.as_ptr(), self.d_b.as_ptr(), sc, self.d_da.as_ptr(), self.d_db.as_ptr());
        let mut ab_args: [*mut std::ffi::c_void; 7] = [(&raw mut px).cast(), (&raw mut pdy).cast(), (&raw mut pa).cast(), (&raw mut pb).cast(), (&raw mut sc2).cast(), (&raw mut pda).cast(), (&raw mut pdb).cast()];
        unsafe { self.stream.launch_kernel(&mut self.ab_mod, "qwen4_fused_lora_grad_ab", &self.ab_cfg, &mut ab_args)?; }
        self.step = self.step.checked_add(1).ok_or_else(|| GpuError::InvalidLaunchConfig("step overflow".into()))?;
        let (bc1, bc2) = Qwen4FusedAdamwStepKernel::bias_correction_inverses(self.hp.beta1, self.hp.beta2, self.step).map_err(|e| GpuError::InvalidLaunchConfig(e.into()))?;
        launch_adamw(&self.stream, &mut self.opt_a_mod, &self.opt_a_cfg, &self.d_a, &self.d_da, &self.d_ma, &self.d_va, self.hp, bc1, bc2)?;
        launch_adamw(&self.stream, &mut self.opt_b_mod, &self.opt_b_cfg, &self.d_b, &self.d_db, &self.d_mb, &self.d_vb, self.hp, bc1, bc2)?;
        self.stream.synchronize()?;
        Ok(QloraStepMetrics { step: self.step, mse_loss })
    }
    /// Download frozen NF4 packed weights (for verifying zero base-weight mutation).
    pub fn base_nf4_host(&self) -> Result<Vec<u8>, GpuError> {
        let mut out = vec![0u8; self.n as usize * (self.k as usize / 2)];
        self.d_w.copy_to_host(&mut out)?;
        Ok(out)
    }
}
#[cfg(test)]
#[path = "qwen4_qlora_trainer_tests.rs"]
mod tests;
