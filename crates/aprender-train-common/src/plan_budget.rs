//! Fail-closed dry-run VRAM budget estimation for `apr train --plan` (`#8662` Track A PR 10).

use serde::{Deserialize, Serialize};

/// Input parameters for a deterministic training VRAM dry-run estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramPlanInput {
    /// Total model parameter count.
    pub param_count: u64,
    /// Sequence length in tokens.
    pub seq_len: u64,
    /// Micro-batch size.
    pub batch_size: u64,
    /// Bytes per stored weight (e.g. `1` for 4-bit quantized, `2` for fp16/bf16, `4` for fp32).
    pub weight_bytes_per_param: u64,
    /// Number of fp32 optimizer state tensors per trainable parameter (e.g. `2` for AdamW).
    pub optimizer_states: u64,
    /// Optional LoRA rank (`None` for full fine-tune).
    pub lora_rank: Option<u64>,
    /// Model hidden dimension.
    pub hidden_dim: u64,
    /// Number of transformer layers.
    pub num_layers: u64,
}

/// Deterministic byte breakdown produced by [`estimate_vram_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramPlanEstimate {
    /// Resident base model weights in bytes.
    pub weights_bytes: u64,
    /// Trainable parameter + optimizer state memory in bytes.
    pub optimizer_bytes: u64,
    /// Forward/backward activation working set in bytes.
    pub activations_bytes: u64,
    /// Fixed runtime/workspace overhead in bytes (10% safety margin, min 256 MiB).
    pub overhead_bytes: u64,
    /// Sum of all components in bytes.
    pub total_bytes: u64,
}

const MIN_OVERHEAD_BYTES: u64 = 256 * 1024 * 1024;

/// Computes a checked, fail-closed VRAM estimate without allocating GPU memory.
pub fn estimate_vram_bytes(input: VramPlanInput) -> Result<VramPlanEstimate, String> {
    if input.param_count == 0
        || input.seq_len == 0
        || input.batch_size == 0
        || input.weight_bytes_per_param == 0
        || input.hidden_dim == 0
        || input.num_layers == 0
    {
        return Err("vram plan inputs must be strictly positive".into());
    }
    let weights_bytes = input
        .param_count
        .checked_mul(input.weight_bytes_per_param)
        .ok_or("vram estimate overflow: weights_bytes")?;

    let trainable_params = match input.lora_rank {
        Some(0) => return Err("lora_rank must be >= 1 when specified".into()),
        Some(r) => input
            .num_layers
            .checked_mul(input.hidden_dim)
            .and_then(|v| v.checked_mul(r))
            .and_then(|v| v.checked_mul(8))
            .ok_or("vram estimate overflow: lora trainable_params")?,
        None => input.param_count,
    };

    // 4 bytes (fp32 master/grad) * (1 + optimizer_states)
    let per_param_opt = input
        .optimizer_states
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or("vram estimate overflow: optimizer_states")?;
    let optimizer_bytes = trainable_params
        .checked_mul(per_param_opt)
        .ok_or("vram estimate overflow: optimizer_bytes")?;

    // Activations: batch * seq_len * hidden_dim * num_layers * 2 bytes (bf16/fp16)
    let activations_bytes = input
        .batch_size
        .checked_mul(input.seq_len)
        .and_then(|v| v.checked_mul(input.hidden_dim))
        .and_then(|v| v.checked_mul(input.num_layers))
        .and_then(|v| v.checked_mul(2))
        .ok_or("vram estimate overflow: activations_bytes")?;

    let subtotal = weights_bytes
        .checked_add(optimizer_bytes)
        .and_then(|v| v.checked_add(activations_bytes))
        .ok_or("vram estimate overflow: subtotal")?;
    let overhead_bytes = (subtotal / 10).max(MIN_OVERHEAD_BYTES);
    let total_bytes = subtotal
        .checked_add(overhead_bytes)
        .ok_or("vram estimate overflow: total_bytes")?;

    Ok(VramPlanEstimate {
        weights_bytes,
        optimizer_bytes,
        activations_bytes,
        overhead_bytes,
        total_bytes,
    })
}

/// Refuses execution if `est.total_bytes` exceeds `available_bytes` (fail-closed OOM prevention).
pub fn check_vram_budget(est: &VramPlanEstimate, available_bytes: u64) -> Result<(), String> {
    if available_bytes == 0 {
        return Err("available_bytes must be > 0".into());
    }
    if est.total_bytes > available_bytes {
        let req_mib = est.total_bytes.div_ceil(1024 * 1024);
        let avail_mib = available_bytes / (1024 * 1024);
        return Err(format!(
            "VRAM budget exceeded: estimated {req_mib} MiB > available {avail_mib} MiB \
             (weights={}B, optimizer={}B, activations={}B, overhead={}B)",
            est.weights_bytes, est.optimizer_bytes, est.activations_bytes, est.overhead_bytes
        ));
    }
    Ok(())
}
