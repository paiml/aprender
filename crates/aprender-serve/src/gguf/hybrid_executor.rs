//! MHW-HYBRID-02: In-place CPU cold-expert SwiGLU executor & hot-expert frequency tracker.
//!
//! Keeps cold MoE expert weights resident in host RAM and computes `SwiGLU(x)` in place on CPU,
//! so only the `hidden_dim` activation vector crosses `PCIe` (`< 1 MiB/tok`).

use std::collections::HashMap;

/// Tracks per-`(layer, expert_id)` routing frequency to rank hot experts for GPU VRAM cache.
#[derive(Debug, Default, Clone)]
pub struct HotExpertTracker {
    counts: HashMap<(usize, usize), u64>,
}

impl HotExpertTracker {
    /// Create an empty frequency tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one routing hit for `(layer, expert_id)` using saturating increment.
    pub fn record(&mut self, layer: usize, expert_id: usize) {
        let entry = self.counts.entry((layer, expert_id)).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    /// Return the routing count for `(layer, expert_id)`.
    #[must_use]
    pub fn count(&self, layer: usize, expert_id: usize) -> u64 {
        self.counts.get(&(layer, expert_id)).copied().unwrap_or(0)
    }

    /// Return the top-`budget` hottest `(layer, expert_id)` pairs ordered by
    /// descending count, with deterministic ascending `(layer, expert_id)` tie-break.
    #[must_use]
    pub fn top_hot_experts(&self, budget: usize) -> Vec<(usize, usize)> {
        if budget == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<((usize, usize), u64)> =
            self.counts.iter().map(|(&k, &v)| (k, v)).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.into_iter().take(budget).map(|(k, _)| k).collect()
    }
}

/// Compute `SiLU(x) = x / (1 + exp(-x))` in `f32`.
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// In-place CPU `SwiGLU` FFN for a single cold routed expert:
/// `out = W_down * (SiLU(W_gate * x) * (W_up * x))`.
///
/// Row-major weights:
/// - `w_gate`: `[inter_dim, hidden_dim]`
/// - `w_up`: `[inter_dim, hidden_dim]`
/// - `w_down`: `[hidden_dim, inter_dim]`
///
/// # Errors
/// Fails closed on zero dimensions, arithmetic overflow, or mismatched buffer lengths.
pub fn execute_cold_expert_swiglu(
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: usize,
    inter_dim: usize,
) -> Result<Vec<f32>, String> {
    if hidden_dim == 0 || inter_dim == 0 {
        return Err("cold expert: hidden_dim and inter_dim must be > 0".into());
    }
    let mat_elems = hidden_dim
        .checked_mul(inter_dim)
        .ok_or_else(|| "cold expert: dimension product overflow".to_string())?;
    if x.len() != hidden_dim
        || w_gate.len() != mat_elems
        || w_up.len() != mat_elems
        || w_down.len() != mat_elems
    {
        return Err("cold expert: weight or activation buffer length mismatch".into());
    }

    let mut hidden_act = vec![0.0f32; inter_dim];
    for (r, slot) in hidden_act.iter_mut().enumerate() {
        let base = r * hidden_dim;
        let mut g = 0.0f32;
        let mut u = 0.0f32;
        for c in 0..hidden_dim {
            g += w_gate[base + c] * x[c];
            u += w_up[base + c] * x[c];
        }
        *slot = silu(g) * u;
    }

    let mut out = vec![0.0f32; hidden_dim];
    for (r, slot) in out.iter_mut().enumerate() {
        let base = r * inter_dim;
        let mut acc = 0.0f32;
        for c in 0..inter_dim {
            acc += w_down[base + c] * hidden_act[c];
        }
        *slot = acc;
    }
    Ok(out)
}

/// Accumulate `weight * expert_out` into `accum` in place (zero extra allocation).
///
/// # Errors
/// Fails closed if `accum.len() != expert_out.len()` or `weight` is non-finite.
pub fn accumulate_expert_in_place(
    accum: &mut [f32],
    expert_out: &[f32],
    weight: f32,
) -> Result<(), String> {
    if !weight.is_finite() {
        return Err("cold expert: routing weight must be finite".into());
    }
    if accum.len() != expert_out.len() {
        return Err("cold expert: accum and expert_out lengths must match".into());
    }
    for (a, &e) in accum.iter_mut().zip(expert_out.iter()) {
        *a += weight * e;
    }
    Ok(())
}

#[cfg(test)]
#[path = "hybrid_executor_tests.rs"]
mod hybrid_executor_tests;
