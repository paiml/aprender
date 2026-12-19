//! Q4-QLORA-06 (#8079): CLI wiring for Qwen4 fused CUDA QLoRA training & honest telemetry
//! (`apr finetune --qlora --steps N [--json] [--plan]`).

use crate::error::{CliError, Result};
use entrenar::finetune::qwen4_qlora::{
    estimate_qwen4_qlora_memory, run_qwen4_qlora_cuda, Qwen4QloraConfig, Qwen4QloraTelemetry,
};

/// Refuse unsupported flags on the synthetic `--qlora` microbenchmark path.
#[rustfmt::skip]
pub(crate) fn validate_qwen4_qlora_flags(flags: &[(bool, &str)]) -> Result<()> {
    for &(present, flag) in flags {
        if present {
            return Err(CliError::ValidationFailed(format!(
                "apr finetune --qlora runs the fused CUDA Qwen4 synthetic microbenchmark and does not accept {flag}; omit {flag} or use file-based finetune without --qlora"
            )));
        }
    }
    Ok(())
}

/// Build a validated [`Qwen4QloraConfig`] from `apr finetune` CLI flags.
///
/// # Errors
/// Returns `CliError::ValidationFailed` if any flag is out of range or non-finite.
pub(crate) fn build_qwen4_qlora_config(
    rank: Option<u32>,
    lora_alpha: Option<f32>,
    learning_rate: Option<f64>,
    max_seq_len: Option<usize>,
    steps: u32,
) -> Result<Qwen4QloraConfig> {
    let r = rank.unwrap_or(16);
    let alpha = lora_alpha.unwrap_or((r as f32) * 2.0);
    let lr = learning_rate.unwrap_or(2e-4) as f32;
    let batch_u64 = max_seq_len.unwrap_or(64) as u64;
    let batch_tokens = u32::try_from(batch_u64).map_err(|_| {
        CliError::ValidationFailed(format!("--max-seq-len {batch_u64} exceeds u32::MAX"))
    })?;
    Qwen4QloraConfig::new(batch_tokens, 64, 64, r, alpha, lr, steps)
        .map_err(|e| CliError::ValidationFailed(format!("invalid Qwen4 QLoRA config: {e}")))
}

/// Format a Qwen4 QLoRA plan (VRAM breakdown) as JSON or text without initializing CUDA.
#[rustfmt::skip]
pub(crate) fn format_qwen4_qlora_plan(cfg: &Qwen4QloraConfig, json: bool) -> String {
    let mem = estimate_qwen4_qlora_memory(cfg);
    if json {
        serde_json::json!({
            "mode": "qwen4_qlora_synthetic_plan", "synthetic_microbenchmark": true,
            "batch_tokens": cfg.batch_tokens(), "out_dim": cfg.out_dim(),
            "in_dim": cfg.in_dim(), "lora_rank": cfg.lora_rank(), "lora_alpha": cfg.lora_alpha(),
            "lr": cfg.lr(), "steps": cfg.steps(), "frozen_base_bytes": mem.frozen_base_bytes,
            "adapter_bytes": mem.adapter_bytes, "optimizer_bytes": mem.optimizer_bytes,
            "activation_bytes": mem.activation_bytes, "peak_vram_bytes": mem.peak_vram_bytes,
        }).to_string()
    } else {
        format!(
            "Qwen4 QLoRA synthetic microbenchmark plan: r={} alpha={} lr={:.2e} steps={} peak_vram={} B (base={} B, adapter={} B)",
            cfg.lora_rank(), cfg.lora_alpha(), cfg.lr(), cfg.steps(),
            mem.peak_vram_bytes, mem.frozen_base_bytes, mem.adapter_bytes
        )
    }
}

/// Format measured [`Qwen4QloraTelemetry`] as JSON or human-readable summary.
#[rustfmt::skip]
pub(crate) fn format_qwen4_qlora_telemetry(t: &Qwen4QloraTelemetry, json: bool) -> String {
    if json {
        let mut v = serde_json::to_value(t).unwrap_or_default();
        if let Some(o) = v.as_object_mut() { o.insert("mode".into(), "qwen4_qlora_synthetic_bench".into()); }
        v.to_string()
    } else {
        format!(
            "Qwen4 QLoRA synthetic microbenchmark [{}]: {} steps in {:.3}s ({:.1} steps/s, {:.1} non-pad tok/s), loss {:.4} -> {:.4}, peak_vram={} B, frozen_base_bit_exact={}",
            t.backend, t.steps_completed, t.elapsed_s, t.steps_per_sec,
            t.non_pad_tok_per_sec, t.loss_initial, t.loss_final, t.peak_vram_bytes, t.frozen_base_bit_exact
        )
    }
}

/// Execute `apr finetune --qlora --steps N` (or print `--plan` memory estimate) to `out`.
///
/// # Errors
/// Returns `CliError::ValidationFailed` on invalid config, missing `--features cuda`, or GPU error.
#[rustfmt::skip]
pub(crate) fn run_qwen4_qlora_cli_to(
    rank: Option<u32>, lora_alpha: Option<f32>, learning_rate: Option<f64>,
    max_seq_len: Option<usize>, steps: u32, plan_only: bool, json: bool, out: &mut impl std::io::Write,
) -> Result<()> {
    let cfg = build_qwen4_qlora_config(rank, lora_alpha, learning_rate, max_seq_len, steps)?;
    if plan_only {
        writeln!(out, "{}", format_qwen4_qlora_plan(&cfg, json))
            .map_err(|e| CliError::ValidationFailed(format!("write qlora plan: {e}")))?;
        return Ok(());
    }
    let (m, n, k) = (cfg.batch_tokens() as usize, cfg.out_dim() as usize, cfg.in_dim() as usize);
    let w_nf4: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let scales = vec![0.25f32; n * (k / 64)];
    let x: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) * 0.1).collect();
    let target: Vec<f32> = (0..m * n).map(|i| (((i * 11 + 2) % 13) as f32 - 6.0) * 0.15).collect();
    let telemetry = run_qwen4_qlora_cuda(&cfg, &w_nf4, &scales, &x, &target)
        .map_err(|e| CliError::ValidationFailed(format!("Qwen4 QLoRA failed: {e}")))?;
    writeln!(out, "{}", format_qwen4_qlora_telemetry(&telemetry, json))
        .map_err(|e| CliError::ValidationFailed(format!("write qlora telemetry: {e}")))
}

#[cfg(test)]
#[path = "finetune_qwen4_tests.rs"]
mod tests;
