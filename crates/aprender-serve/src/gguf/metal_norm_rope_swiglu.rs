//! MHW-METAL-02c: Native Apple Silicon MSL `RMSNorm` + `RoPE` (Norm/NeoX) + `SwiGLU` kernels
//! and pure-Rust `f64` oracle math.
//!
//! Note: MSL shaders are compiled and executed on macOS Apple Silicon in `MHW-METAL-03`;
//! unit tests here validate MSL source invariants and pure-Rust `f64` oracle math.

/// Native Apple Silicon MSL fused `RMSNorm`, `RoPE` (interleaved Norm + split-half NeoX),
/// and `SwiGLU` (`SiLU(gate) * up`) kernels.
pub const METAL_NORM_ROPE_SWIGLU_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct NormParams { uint hidden_dim; float eps; };
struct RopeParams { uint num_heads; uint head_dim; uint pos; uint rope_type; float theta; };

kernel void rms_norm_simd(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partials[8];
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden_dim; i += 256u) { float v = x[i]; ss += v * v; }
    float sg = simd_sum(ss);
    if (lane == 0u) { partials[sgitg] = sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { total += partials[s]; }
    float inv_rms = rsqrt(total / float(p.hidden_dim) + p.eps);
    for (uint i = tid; i < p.hidden_dim; i += 256u) { y[i] = x[i] * inv_rms * w[i]; }
}

kernel void rope_apply(
    device float* x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim / 2u;
    uint head = gid / half_d;
    uint pair = gid % half_d;
    if (head >= p.num_heads) { return; }
    float freq = 1.0f / pow(p.theta, float(2u * pair) / float(p.head_dim));
    float angle = float(p.pos) * freq;
    float c = cos(angle), s = sin(angle);
    uint base = head * p.head_dim;
    uint i0 = (p.rope_type == 2u) ? (base + pair) : (base + 2u * pair);
    uint i1 = (p.rope_type == 2u) ? (base + pair + half_d) : (base + 2u * pair + 1u);
    float x0 = x[i0], x1 = x[i1];
    x[i0] = x0 * c - x1 * s;
    x[i1] = x0 * s + x1 * c;
}

kernel void swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) { return; }
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}
"#;

/// Pure-Rust `f64` oracle for `RMSNorm`: `y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`.
///
/// # Errors
/// Fails closed if `x` is empty, `x.len() != w.len()`, or `eps < 0.0` / non-finite.
pub fn rms_norm_f64_oracle(x: &[f32], w: &[f32], eps: f64) -> Result<Vec<f64>, String> {
    if x.is_empty() || x.len() != w.len() {
        return Err("rms_norm: non-empty matching x and w required".into());
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err("rms_norm: eps must be finite and >= 0".into());
    }
    let mean_sq = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    Ok(x.iter()
        .zip(w.iter())
        .map(|(&xi, &wi)| f64::from(xi) * inv_rms * f64::from(wi))
        .collect())
}

/// Pure-Rust `f64` oracle for `RoPE` (`rope_type == 2` NeoX split-half, else Norm interleaved).
///
/// # Errors
/// Fails closed if `head_dim == 0`, `head_dim % 2 != 0`, `x.len() % head_dim != 0`, or `theta <= 0.0`.
pub fn rope_f64_oracle(
    x: &[f32],
    head_dim: usize,
    pos: usize,
    theta: f64,
    rope_type: u32,
) -> Result<Vec<f64>, String> {
    if head_dim == 0 || head_dim % 2 != 0 || x.is_empty() || x.len() % head_dim != 0 {
        return Err("rope: head_dim must be even > 0 and divide x.len()".into());
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err("rope: theta must be finite and > 0".into());
    }
    let mut out: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let half = head_dim / 2;
    let num_heads = x.len() / head_dim;
    for h in 0..num_heads {
        let base = h * head_dim;
        for pair in 0..half {
            let freq = 1.0 / theta.powf((2 * pair) as f64 / head_dim as f64);
            let angle = pos as f64 * freq;
            let (s, c) = angle.sin_cos();
            let (i0, i1) = if rope_type == 2 {
                (base + pair, base + pair + half)
            } else {
                (base + 2 * pair, base + 2 * pair + 1)
            };
            let (x0, x1) = (out[i0], out[i1]);
            out[i0] = x0 * c - x1 * s;
            out[i1] = x0 * s + x1 * c;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "metal_norm_rope_swiglu_tests.rs"]
mod metal_norm_rope_swiglu_tests;
