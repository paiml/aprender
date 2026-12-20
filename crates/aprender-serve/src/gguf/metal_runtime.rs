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
#[rustfmt::skip]
pub fn metal_kernel_manifest() -> [MetalKernelEntry; 7] {
    [
        MetalKernelEntry { symbol: "q4k_gemv_simd", source: METAL_Q4K_GEMV_MSL, threads_per_tg_x: 256 },
        MetalKernelEntry { symbol: "q8_0_gemv_simd", source: METAL_Q8_0_GEMV_MSL, threads_per_tg_x: 256 },
        MetalKernelEntry { symbol: "rms_norm_simd", source: METAL_NORM_ROPE_SWIGLU_MSL, threads_per_tg_x: 256 },
        MetalKernelEntry { symbol: "rope_apply", source: METAL_NORM_ROPE_SWIGLU_MSL, threads_per_tg_x: 256 },
        MetalKernelEntry { symbol: "swiglu_mul", source: METAL_NORM_ROPE_SWIGLU_MSL, threads_per_tg_x: 256 },
        MetalKernelEntry { symbol: "gdn_recurrent_step", source: METAL_GDN_MOE_MSL, threads_per_tg_x: 64 },
        MetalKernelEntry { symbol: "moe_weighted_accum", source: METAL_GDN_MOE_MSL, threads_per_tg_x: 256 },
    ]
}

#[rustfmt::skip]
fn splice_msl_lines(source: &str) -> Vec<u8> {
    let (sb, mut i, mut out) = (source.as_bytes(), 0, Vec::with_capacity(source.len()));
    while i < sb.len() {
        if sb[i] == b'\\' {
            let mut j = i + 1;
            while j < sb.len() && matches!(sb[j], b' ' | b'\t' | b'\r') { j += 1; }
            if sb.get(j) == Some(&b'\n') { i = j + 1; continue; }
        }
        out.push(sb[i]); i += 1;
    }
    out
}

#[rustfmt::skip]
fn skip_quoted(sb: &[u8], mut i: usize, q: u8) -> usize {
    while i < sb.len() && sb[i] != q && sb[i] != b'\n' { i += if sb[i] == b'\\' && i + 1 < sb.len() && sb[i + 1] != b'\n' { 2 } else { 1 }; }
    if i < sb.len() && sb[i] == q { i + 1 } else { i }
}

#[rustfmt::skip]
fn strip_msl_comments(source: &str) -> String {
    let spliced = splice_msl_lines(source);
    let (sb, mut i, mut out) = (spliced.as_slice(), 0, Vec::with_capacity(spliced.len()));
    while i < sb.len() {
        let pair = sb.get(i..i + 2);
        if pair == Some(b"//") { while i < sb.len() && sb[i] != b'\n' { i += 1; } }
        else if pair == Some(b"/*") { i += 2; while sb.get(i..i + 2).is_some_and(|p| p != b"*/") { i += 1; } i = (i + 2).min(sb.len()); out.push(b' '); }
        else if matches!(sb[i], b'"' | b'\'') { i = skip_quoted(sb, i + 1, sb[i]); out.push(b' '); }
        else { out.push(sb[i]); i += 1; }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[rustfmt::skip]
fn has_exact_kernel_decl(source: &str, symbol: &str) -> bool {
    if symbol.is_empty() || !symbol.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') { return false; }
    let text = strip_msl_comments(source);
    let (decl, bytes, mut off) = (format!("kernel void {symbol}"), text.as_bytes(), 0);
    while let Some(rel) = text[off..].find(&decl) {
        let (start, end) = (off + rel, off + rel + decl.len());
        let before_ok = start == 0 || !matches!(bytes[start - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | 0x80..=0xff);
        let after_ok = bytes.get(end).is_some_and(|&c| c == b'(' || c.is_ascii_whitespace());
        if before_ok && after_ok { return true; }
        off = end;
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
