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

/// Sum per-layer `(quant_bytes, exact_elems)` pairs and enforce the 4 GiB F32 expansion cap.
///
/// Uses exact tensor dimensions (`in_dim * out_dim`) rather than a fixed bytes-to-elements
/// multiplier so sub-4-bit quants (`Q2_K`, `IQ2_XXS`, `Q3_K` with > 2 elem/byte) are never
/// underestimated before `dequant_model_weights`.
pub fn check_wgpu_layer_weights(layers: &[(u64, u64)]) -> Result<u64> {
    let mut total_quant: u64 = 0;
    let mut total_elems: u64 = 0;
    for &(quant_bytes, elems) in layers {
        total_quant = total_quant
            .checked_add(quant_bytes)
            .ok_or_else(|| CliError::BackendUnavailable("WGPU total byte sum overflow".into()))?;
        total_elems = total_elems.checked_add(elems).ok_or_else(|| {
            CliError::BackendUnavailable("WGPU total element sum overflow".into())
        })?;
    }
    ensure_legacy_f32_dequant_allowed(total_quant, total_elems)
}

#[cfg(test)]
#[path = "wgpu_quant_guard_tests.rs"]
mod tests;
