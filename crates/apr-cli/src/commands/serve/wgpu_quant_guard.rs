//! FUJ-13 (#8079): Pre-allocation legacy WGPU F32 dequant OOM guard and weight-budget selector.
//!
//! Refuses legacy F32 weight expansion above `WGPU_F32_EXPANSION_CAP_BYTES` (4 GiB) before any
//! host/GPU allocation, preventing 7B–35B models from OOMing 8–16 GiB GPUs.

use crate::error::{CliError, Result};

/// Hard ceiling (4 GiB) above which legacy F32 weight dequantization is refused.
pub const WGPU_F32_EXPANSION_CAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Weight residency strategy selected by budget analysis (policy only; does not execute shaders).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgpuWeightStrategy {
    /// Model exceeds F32 dequant budget; requires quantized weight execution instead of F32 expansion.
    QuantizedRequired {
        /// Compact quantized weight footprint in bytes.
        quantized_bytes: u64,
        /// F32 expansion bytes avoided by refusing legacy F32 dequant.
        f32_avoided_bytes: u64,
    },
    /// Legacy F32 dequantization is within the 4 GiB cap and device budget.
    LegacyF32Dequant {
        /// Total F32 buffer bytes to allocate.
        f32_bytes: u64,
    },
}

/// Select WGPU weight loading policy BEFORE any F32 allocation (`FUJ-13`).
///
/// Fails closed with [`CliError::BackendUnavailable`] (exit 14) if `device_budget_bytes == 0`,
/// arithmetic overflows, or `quantized_bytes > device_budget_bytes`.
pub fn select_wgpu_weight_strategy(
    quantized_bytes: u64,
    total_elements: u64,
    device_budget_bytes: u64,
) -> Result<WgpuWeightStrategy> {
    if device_budget_bytes == 0 {
        return Err(CliError::BackendUnavailable(
            "WGPU device memory budget is 0 bytes; cannot upload model".into(),
        ));
    }
    if quantized_bytes == 0 || total_elements == 0 {
        return Err(CliError::InvalidInput(
            "WGPU model weight footprint must be non-zero".into(),
        ));
    }
    let f32_bytes = total_elements.checked_mul(4).ok_or_else(|| {
        CliError::BackendUnavailable("WGPU F32 weight expansion overflows u64".into())
    })?;
    if quantized_bytes > device_budget_bytes {
        return Err(CliError::BackendUnavailable(format!(
            "WGPU quantized weights ({quantized_bytes} B) exceed device budget ({device_budget_bytes} B); refusing OOM upload"
        )));
    }
    let f32_limit = device_budget_bytes.min(WGPU_F32_EXPANSION_CAP_BYTES);
    if f32_bytes > f32_limit {
        Ok(WgpuWeightStrategy::QuantizedRequired {
            quantized_bytes,
            f32_avoided_bytes: f32_bytes,
        })
    } else {
        Ok(WgpuWeightStrategy::LegacyF32Dequant { f32_bytes })
    }
}

/// Gate called directly by `serve/handlers.rs::dequantize_wgpu_weights` before `dequant_model_weights`.
pub fn ensure_legacy_f32_dequant_allowed(quantized_bytes: u64, total_elements: u64) -> Result<u64> {
    match select_wgpu_weight_strategy(
        quantized_bytes,
        total_elements,
        WGPU_F32_EXPANSION_CAP_BYTES,
    )? {
        WgpuWeightStrategy::LegacyF32Dequant { f32_bytes } => Ok(f32_bytes),
        WgpuWeightStrategy::QuantizedRequired {
            quantized_bytes,
            f32_avoided_bytes,
        } => Err(CliError::BackendUnavailable(format!(
            "refusing legacy WGPU F32 dequant ({} MiB > {} MiB cap for {} MiB quantized weights); \
             quantized weight execution required to avoid OOM (FUJ-13)",
            f32_avoided_bytes / (1024 * 1024),
            WGPU_F32_EXPANSION_CAP_BYTES / (1024 * 1024),
            quantized_bytes / (1024 * 1024),
        ))),
    }
}

/// Sum per-layer `(attn_output, ffn_up, ffn_down)` quantized byte lengths and enforce the 4 GiB F32 cap.
///
/// Uses `2` elements/byte as a conservative upper-bound estimate for Q4 weights (~1.78 elem/byte for Q4_K)
/// before `dequant_model_weights`. Any legacy WGPU model > 512 MiB quantized is refused (exit 14) to prevent OOM.
pub fn check_wgpu_layer_triples(triples: &[(usize, usize, usize)]) -> Result<u64> {
    let mut total_quant: u64 = 0;
    for &(attn_out, ffn_up, ffn_down) in triples {
        let layer_bytes = (attn_out as u64)
            .checked_add(ffn_up as u64)
            .and_then(|v| v.checked_add(ffn_down as u64))
            .ok_or_else(|| CliError::BackendUnavailable("WGPU layer byte sum overflow".into()))?;
        total_quant = total_quant
            .checked_add(layer_bytes)
            .ok_or_else(|| CliError::BackendUnavailable("WGPU total byte sum overflow".into()))?;
    }
    let est_elems = total_quant.checked_mul(2).ok_or_else(|| {
        CliError::BackendUnavailable("WGPU estimated element count overflow".into())
    })?;
    ensure_legacy_f32_dequant_allowed(total_quant, est_elems)
}

#[cfg(test)]
#[path = "wgpu_quant_guard_tests.rs"]
mod tests;
