//! MHW-METAL-03: Apple Silicon Metal MSL library manifest, pipeline registry & decode batch plan.
//!
//! Composes the 4 merged MSL kernel suites (`metal_q4k_gemv`, `metal_q8_0_gemv`,
//! `metal_norm_rope_swiglu`, `metal_gdn_moe`) with `MetalMmapPlan` (`metal_backend`),
//! validating kernel entry-point completeness and SIMD-group (32-lane) threadgroup alignment.

use super::metal_gdn_moe::METAL_GDN_MOE_MSL;
use super::metal_norm_rope_swiglu::METAL_NORM_ROPE_SWIGLU_MSL;
use super::metal_q4k_gemv::METAL_Q4K_GEMV_MSL;
use super::metal_q8_0_gemv::METAL_Q8_0_GEMV_MSL;

/// Apple Silicon SIMD-group width (`32` lanes on M1/M2/M3/M4).
pub const APPLE_SIMD_WIDTH: u32 = 32;

/// Descriptor for one MSL compute pipeline entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalKernelEntry {
    /// Metal `kernel void <name>` function symbol.
    pub symbol: &'static str,
    /// Full MSL source string containing `symbol`.
    pub source: &'static str,
    /// Recommended threads per threadgroup along X (multiple of [`APPLE_SIMD_WIDTH`]).
    pub threads_per_tg_x: u32,
}

/// Complete registry of all 7 native Apple Silicon MSL compute kernels for `Qwen4` decode.
#[must_use]
pub fn metal_kernel_manifest() -> [MetalKernelEntry; 7] {
    [
        MetalKernelEntry {
            symbol: "q4k_gemv_simd",
            source: METAL_Q4K_GEMV_MSL,
            threads_per_tg_x: 256,
        },
        MetalKernelEntry {
            symbol: "q8_0_gemv_simd",
            source: METAL_Q8_0_GEMV_MSL,
            threads_per_tg_x: 256,
        },
        MetalKernelEntry {
            symbol: "rms_norm_simd",
            source: METAL_NORM_ROPE_SWIGLU_MSL,
            threads_per_tg_x: 256,
        },
        MetalKernelEntry {
            symbol: "rope_apply",
            source: METAL_NORM_ROPE_SWIGLU_MSL,
            threads_per_tg_x: 256,
        },
        MetalKernelEntry {
            symbol: "swiglu_mul",
            source: METAL_NORM_ROPE_SWIGLU_MSL,
            threads_per_tg_x: 256,
        },
        MetalKernelEntry {
            symbol: "gdn_recurrent_step",
            source: METAL_GDN_MOE_MSL,
            threads_per_tg_x: 64,
        },
        MetalKernelEntry {
            symbol: "moe_weighted_accum",
            source: METAL_GDN_MOE_MSL,
            threads_per_tg_x: 256,
        },
    ]
}

fn has_exact_kernel_decl(source: &str, symbol: &str) -> bool {
    if symbol.is_empty()
        || !symbol
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return false;
    }
    let decl = format!("kernel void {symbol}");
    let mut rest = source;
    while let Some(pos) = rest.find(&decl) {
        let after = &rest[pos + decl.len()..];
        if after
            .as_bytes()
            .first()
            .is_some_and(|&b| b == b'(' || b.is_ascii_whitespace())
        {
            return true;
        }
        rest = after;
    }
    false
}

/// Validate a [`MetalKernelEntry`] slice: every symbol must be non-empty, present as
/// an exact `kernel void <symbol>` token in its MSL source, and have `threads_per_tg_x` > 0 aligned to 32.
///
/// # Errors
/// Fails closed on empty slice, missing symbol declaration, zero or unaligned threadgroup width.
pub fn validate_metal_manifest(entries: &[MetalKernelEntry]) -> Result<(), String> {
    if entries.is_empty() {
        return Err("metal runtime: kernel manifest must be non-empty".into());
    }
    for e in entries {
        if e.symbol.is_empty() {
            return Err("metal runtime: kernel symbol must be non-empty".into());
        }
        if !has_exact_kernel_decl(e.source, e.symbol) {
            return Err(format!(
                "metal runtime: MSL source missing declaration 'kernel void {}'",
                e.symbol
            ));
        }
        if e.threads_per_tg_x == 0 || e.threads_per_tg_x % APPLE_SIMD_WIDTH != 0 {
            return Err(format!(
                "metal runtime: threads_per_tg_x {} not aligned to {APPLE_SIMD_WIDTH} for '{}'",
                e.threads_per_tg_x, e.symbol
            ));
        }
    }
    Ok(())
}

/// One encoded compute dispatch inside a single Metal command buffer (`MTLCommandBuffer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalDispatchOp {
    /// Pipeline symbol name.
    pub symbol: &'static str,
    /// Threadgroups `(x, y, z)`.
    pub threadgroups: (u32, u32, u32),
    /// Threads per threadgroup `(x, y, z)`.
    pub threads_per_tg: (u32, u32, u32),
}

/// Validated single-command-buffer decode batch (minimizes CPU->GPU commit overhead on M-series).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalCommandBatch {
    ops: Vec<MetalDispatchOp>,
}

impl MetalCommandBatch {
    /// Validate and freeze a batch of Metal compute dispatches.
    ///
    /// # Errors
    /// Fails closed on empty batch, empty symbol, zero grid/tg dimension, or `threads_per_tg.0`
    /// not a multiple of [`APPLE_SIMD_WIDTH`].
    pub fn build(ops: Vec<MetalDispatchOp>) -> Result<Self, String> {
        if ops.is_empty() {
            return Err("metal batch: at least one dispatch op required".into());
        }
        for op in &ops {
            validate_op(op)?;
        }
        Ok(Self { ops })
    }

    /// Encoded dispatch ops in execution order.
    #[must_use]
    pub fn ops(&self) -> &[MetalDispatchOp] {
        &self.ops
    }
}

fn validate_op(op: &MetalDispatchOp) -> Result<(), String> {
    if op.symbol.is_empty() {
        return Err("metal batch: op symbol must be non-empty".into());
    }
    let dims = [
        op.threadgroups.0,
        op.threadgroups.1,
        op.threadgroups.2,
        op.threads_per_tg.0,
        op.threads_per_tg.1,
        op.threads_per_tg.2,
    ];
    if dims.contains(&0) {
        return Err(format!(
            "metal batch: zero grid/threadgroup dim in '{}'",
            op.symbol
        ));
    }
    if op.threads_per_tg.0 % APPLE_SIMD_WIDTH != 0 {
        return Err(format!(
            "metal batch: threads_per_tg.0 {} not aligned to {APPLE_SIMD_WIDTH} in '{}'",
            op.threads_per_tg.0, op.symbol
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "metal_runtime_tests.rs"]
mod metal_runtime_tests;
