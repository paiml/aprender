//! FUJ-13 (#8079): Kill WGPU F32 dequant OOM by gating legacy F32 expansion and
//! selecting quantized `Q4_K`/`Q8_0` WGSL/Metal dispatch for models whose F32
//! expansion exceeds device VRAM/UMA or the 4 GiB legacy dequant cap.

use crate::error::{CliError, Result};

/// Hard ceiling (4 GiB) above which legacy F32 weight dequantization is forbidden.
pub const WGPU_F32_EXPANSION_CAP_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Weight residency strategy selected for WGPU/Metal serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WgpuWeightStrategy {
    /// Keep weights quantized (`Q4_K`/`Q8_0`) on GPU using quantized WGSL/Metal kernels.
    QuantizedKernelDispatch {
        /// Compact quantized weight footprint in bytes.
        quantized_bytes: u64,
        /// F32 expansion bytes avoided by staying quantized.
        f32_avoided_bytes: u64,
    },
    /// Legacy F32 dequantization (only for small models safely under the 4 GiB cap).
    LegacyF32Dequant {
        /// Total F32 buffer bytes to allocate.
        f32_bytes: u64,
    },
}

/// Select WGPU weight loading strategy BEFORE any F32 allocation (`FUJ-13`).
///
/// Fails closed with [`CliError::BackendUnavailable`] (exit 14) if `device_budget_bytes == 0`,
/// `quantized_bytes == 0`, arithmetic overflows, or even the quantized weights exceed
/// `device_budget_bytes`. Never permits F32 expansion above
/// `min(device_budget_bytes, WGPU_F32_EXPANSION_CAP_BYTES)`.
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
        Ok(WgpuWeightStrategy::QuantizedKernelDispatch {
            quantized_bytes,
            f32_avoided_bytes: f32_bytes,
        })
    } else {
        Ok(WgpuWeightStrategy::LegacyF32Dequant { f32_bytes })
    }
}

/// Guard called before `dequant_model_weights` so large models never OOM host/GPU RAM.
pub fn guard_legacy_f32_dequant(quantized_bytes: u64, total_elements: u64) -> Result<()> {
    let f32_bytes = total_elements.checked_mul(4).ok_or_else(|| {
        CliError::BackendUnavailable("WGPU F32 dequant size overflows u64".into())
    })?;
    if f32_bytes > WGPU_F32_EXPANSION_CAP_BYTES {
        return Err(CliError::BackendUnavailable(format!(
            "refusing legacy WGPU F32 dequant ({} MiB > {} MiB cap for {} MiB quantized weights); \
             use quantized Q4_K/Q8_0 WGSL/Metal dispatch instead (FUJ-13)",
            f32_bytes / (1024 * 1024),
            WGPU_F32_EXPANSION_CAP_BYTES / (1024 * 1024),
            quantized_bytes / (1024 * 1024),
        )));
    }
    Ok(())
}

#[cfg(test)]
#[path = "wgpu_quant_guard_tests.rs"]
mod tests;
