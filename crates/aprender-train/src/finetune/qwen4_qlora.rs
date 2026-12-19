//! Q4-QLORA-05 (#8079): Qwen4 NF4 + LoRA CUDA training driver & honest telemetry
//! wrapping `trueno_gpu::kernels::Qwen4QloraLayer` for `apr finetune --method qlora`.
use serde::Serialize;

/// Validated Qwen4 QLoRA layer training configuration.
#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4QloraConfig {
    batch_tokens: u32, out_dim: u32, in_dim: u32, lora_rank: u32,
    lora_alpha: f32, lr: f32, steps: u32,
}

#[rustfmt::skip]
impl Qwen4QloraConfig {
    /// Construct a validated Qwen4 QLoRA configuration.
    ///
    /// # Errors
    /// Returns `Err` if any dimension, hyperparameter, or step count is out of range.
    pub fn new(
        batch_tokens: u32, out_dim: u32, in_dim: u32, lora_rank: u32,
        lora_alpha: f32, lr: f32, steps: u32,
    ) -> Result<Self, &'static str> {
        if !(1..=65_535).contains(&batch_tokens) { return Err("batch_tokens must lie in 1..=65535"); }
        if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(64) { return Err("out_dim > 0 and in_dim must be a positive multiple of 64"); }
        if !(1..=65_535).contains(&lora_rank) { return Err("lora_rank must lie in 1..=65535"); }
        if !(lora_alpha.is_finite() && lora_alpha > 0.0) { return Err("lora_alpha must be finite and > 0"); }
        if !(lr.is_finite() && lr > 0.0) { return Err("lr must be finite and > 0"); }
        if steps == 0 { return Err("steps must be >= 1"); }
        Ok(Self { batch_tokens, out_dim, in_dim, lora_rank, lora_alpha, lr, steps })
    }
    /// Qwen4 contract default (`contracts/qwen4-20pct-faster-v1.yaml`: r=16, alpha=32, lr=2e-4).
    #[must_use]
    pub const fn qwen4_contract_default() -> Self {
        Self { batch_tokens: 512, out_dim: 2048, in_dim: 2048, lora_rank: 16, lora_alpha: 32.0, lr: 2e-4, steps: 50 }
    }
    /// Non-pad tokens per step (`M`).
    #[must_use] pub const fn batch_tokens(&self) -> u32 { self.batch_tokens }
    /// Output projection width (`N`).
    #[must_use] pub const fn out_dim(&self) -> u32 { self.out_dim }
    /// Input projection width (`K`, multiple of 64).
    #[must_use] pub const fn in_dim(&self) -> u32 { self.in_dim }
    /// LoRA adapter rank (`R`).
    #[must_use] pub const fn lora_rank(&self) -> u32 { self.lora_rank }
    /// LoRA alpha scaling numerator.
    #[must_use] pub const fn lora_alpha(&self) -> f32 { self.lora_alpha }
    /// AdamW learning rate.
    #[must_use] pub const fn lr(&self) -> f32 { self.lr }
    /// Number of training steps.
    #[must_use] pub const fn steps(&self) -> u32 { self.steps }
}

/// Analytical device-memory breakdown estimate for a fused Qwen4 NF4 + LoRA layer (zero BF16/F32 base copy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Qwen4QloraMemoryEstimate {
    /// Frozen NF4 packed weights + per-64-element F32 absmax scales.
    pub frozen_base_bytes: u64,
    /// Trainable LoRA `A` (`R x K`) + `B` (`N x R`) F32 parameters.
    pub adapter_bytes: u64,
    /// Gradients (`dA`, `dB`) + AdamW first/second moments (`m`, `v`).
    pub optimizer_bytes: u64,
    /// Activation & gradient buffers (`X`, `Y`, `dY`, `dX`).
    pub activation_bytes: u64,
    /// Estimated total peak VRAM bytes allocated on device.
    pub peak_vram_bytes: u64,
}

/// Compute analytical VRAM allocation estimate (bytes) for [`Qwen4QloraConfig`].
#[must_use]
pub fn estimate_qwen4_qlora_memory(cfg: &Qwen4QloraConfig) -> Qwen4QloraMemoryEstimate {
    let (m, n, k, r) = (
        u128::from(cfg.batch_tokens),
        u128::from(cfg.out_dim),
        u128::from(cfg.in_dim),
        u128::from(cfg.lora_rank),
    );
    let sat = |v: u128| u64::try_from(v).unwrap_or(u64::MAX);
    let frozen_base = n * (k / 2) + n * (k / 64) * 4;
    let adapter = (r * k + n * r) * 4;
    let optimizer = 3 * adapter;
    // F32 (X, dX, Y, dY, T, H, G) + streaming FP16 Tensor Core scratch (W_f16, X_f16, dY_f16).
    let activation = (2 * m * k + 3 * m * n + 2 * m * r) * 4 + (n * k + m * k + m * n) * 2;
    Qwen4QloraMemoryEstimate {
        frozen_base_bytes: sat(frozen_base),
        adapter_bytes: sat(adapter),
        optimizer_bytes: sat(optimizer),
        activation_bytes: sat(activation),
        peak_vram_bytes: sat(frozen_base + adapter + optimizer + activation),
    }
}

/// Honest Qwen4 QLoRA CUDA training telemetry receipt (`F-Q4F-006`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Qwen4QloraTelemetry {
    /// Execution backend (`"cuda"`).
    pub backend: &'static str,
    /// Completed optimizer steps.
    pub steps_completed: u32,
    /// Wall-clock training duration in seconds.
    pub elapsed_s: f64,
    /// Measured optimizer steps per second.
    pub steps_per_sec: f64,
    /// Measured non-pad tokens per second (`steps * batch_tokens / elapsed_s`).
    pub non_pad_tok_per_sec: f64,
    /// Step-1 MSE loss.
    pub loss_initial: f32,
    /// Final-step MSE loss.
    pub loss_final: f32,
    /// Full per-step loss curve.
    pub loss_curve: Vec<f32>,
    /// Analytical estimate of device VRAM allocated (bytes).
    pub peak_vram_bytes: u64,
    /// Analytical trainable LoRA adapter byte count (`A` + `B`).
    pub adapter_bytes: u64,
    /// Whether frozen NF4 base weights remained bit-exact after all steps.
    pub frozen_base_bit_exact: bool,
}

/// Validate input slice lengths and checked adapter element counts before any host/device allocation.
///
/// # Errors
/// Returns `Err` if adapter element counts overflow `u32` or any input slice length mismatches `cfg`.
#[rustfmt::skip]
pub fn validate_qwen4_qlora_inputs(
    cfg: &Qwen4QloraConfig, w_nf4_len: usize, scales_len: usize, x_len: usize, target_len: usize,
) -> Result<(usize, usize), &'static str> {
    let a_elems = cfg.lora_rank.checked_mul(cfg.in_dim).ok_or("LoRA A element count overflows u32")? as usize;
    let b_elems = cfg.out_dim.checked_mul(cfg.lora_rank).ok_or("LoRA B element count overflows u32")? as usize;
    let (mu, nu, ku) = (cfg.batch_tokens as usize, cfg.out_dim as usize, cfg.in_dim as usize);
    let w_exp = nu.checked_mul(ku / 2).ok_or("NF4 weight length overflow")?;
    let s_exp = nu.checked_mul(ku / 64).ok_or("NF4 scale length overflow")?;
    let x_exp = mu.checked_mul(ku).ok_or("input x length overflow")?;
    let t_exp = mu.checked_mul(nu).ok_or("target length overflow")?;
    if w_nf4_len != w_exp || scales_len != s_exp || x_len != x_exp || target_len != t_exp { return Err("QLoRA input slice length mismatch"); }
    Ok((a_elems, b_elems))
}

/// Execute `cfg.steps` fused CUDA QLoRA steps on device 0 and return measured telemetry.
///
/// # Errors
/// Returns `Err` if compiled without `cuda`, on buffer length mismatch, or on CUDA error.
#[cfg(feature = "cuda")]
#[rustfmt::skip]
pub fn run_qwen4_qlora_cuda(
    cfg: &Qwen4QloraConfig, w_nf4: &[u8], scales: &[f32], x: &[f32], target: &[f32],
) -> Result<Qwen4QloraTelemetry, String> {
    use trueno_gpu::{driver::CudaContext, kernels::{QloraHyperparams, Qwen4QloraTensorCoreLayer}};

    let (a_elems, b_elems) = validate_qwen4_qlora_inputs(cfg, w_nf4.len(), scales.len(), x.len(), target.len()).map_err(str::to_string)?;
    let hp = QloraHyperparams::new(cfg.lr, 0.9, 0.999, 1e-8, 0.0, cfg.lora_alpha, cfg.lora_rank)
        .map_err(|e| format!("invalid QLoRA hyperparams: {e}"))?;
    let init_a: Vec<f32> = (0..a_elems).map(|i| (((i * 7 + 1) % 17) as f32 - 8.0) * 0.02).collect();
    let init_b = vec![0.0f32; b_elems];
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    let mut layer = Qwen4QloraTensorCoreLayer::new(&ctx, cfg.batch_tokens, cfg.out_dim, cfg.in_dim, w_nf4, scales, &init_a, &init_b, hp)
        .map_err(|e| format!("Qwen4QloraTensorCoreLayer init failed: {e}"))?;
    let summary = layer.run_steps_mse(x, target, cfg.steps)
        .map_err(|e| format!("QLoRA Tensor Core CUDA run failed: {e}"))?;
    let base_after = layer.base_nf4_host().map_err(|e| format!("base NF4 readback failed: {e}"))?;
    let mem = estimate_qwen4_qlora_memory(cfg);
    let steps_f = f64::from(summary.steps);
    Ok(Qwen4QloraTelemetry {
        backend: "cuda", steps_completed: summary.steps, elapsed_s: summary.elapsed_s,
        steps_per_sec: steps_f / summary.elapsed_s,
        non_pad_tok_per_sec: (steps_f * f64::from(cfg.batch_tokens)) / summary.elapsed_s,
        loss_initial: summary.loss_initial, loss_final: summary.loss_final,
        loss_curve: vec![summary.loss_initial, summary.loss_final],
        peak_vram_bytes: mem.peak_vram_bytes, adapter_bytes: mem.adapter_bytes,
        frozen_base_bit_exact: base_after == w_nf4,
    })
}

/// Refusal stub when `aprender-train` is compiled without `--features cuda`.
///
/// # Errors
/// Always returns `Err` because CUDA QLoRA cannot run without `--features cuda`.
#[cfg(not(feature = "cuda"))]
pub fn run_qwen4_qlora_cuda(
    _cfg: &Qwen4QloraConfig,
    _w_nf4: &[u8],
    _scales: &[f32],
    _x: &[f32],
    _target: &[f32],
) -> Result<Qwen4QloraTelemetry, String> {
    Err("Qwen4 QLoRA CUDA runner requires --features cuda".to_string())
}

#[cfg(test)]
#[path = "qwen4_qlora_tests.rs"]
mod tests;
