//! MHW-WGPU-03: Qwen4 Gated DeltaNet (`GDN`) recurrent state update + `MoE` top-k
//! softmax/weighted-accumulate WGSL compute shaders + pure-CPU `f64` oracle helpers.

/// WGSL compute shader for Gated DeltaNet (`GDN`) single-step recurrent state update:
/// `S_t = exp(g) * S_{t-1} + beta * (v - S_{t-1}^T k) k^T`, `y = S_t^T q`.
/// Dispatch: `(num_heads, 1, 1)` with `@workgroup_size(64)`.
pub const QWEN4_GDN_STEP_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> gate_beta: array<f32>; // [head*2 + 0]=decay, [head*2 + 1]=beta
@group(0) @binding(4) var<storage, read_write> state: array<f32>; // [num_heads, d_k, d_v]
@group(0) @binding(5) var<storage, read_write> out: array<f32>;   // [num_heads, d_v]

struct GdnParams { num_heads: u32, d_k: u32, d_v: u32, _pad: u32 }
@group(0) @binding(6) var<uniform> params: GdnParams;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wg_id.x;
    if (h >= params.num_heads) { return; }
    let decay = gate_beta[h * 2u];
    let beta = gate_beta[h * 2u + 1u];
    let qk_base = h * params.d_k;
    let v_base = h * params.d_v;
    let s_base = h * params.d_k * params.d_v;

    for (var j = lid.x; j < params.d_v; j += 64u) {
        var pred: f32 = 0.0;
        for (var i = 0u; i < params.d_k; i++) {
            pred += state[s_base + i * params.d_v + j] * k[qk_base + i];
        }
        let delta = beta * (v[v_base + j] - pred);
        var y_j: f32 = 0.0;
        for (var i = 0u; i < params.d_k; i++) {
            let idx = s_base + i * params.d_v + j;
            let s_new = decay * state[idx] + delta * k[qk_base + i];
            state[idx] = s_new;
            y_j += s_new * q[qk_base + i];
        }
        out[v_base + j] = y_j;
    }
}
"#;

/// WGSL compute shader for `MoE` weighted expert output accumulation:
/// `out[d] = sum_{e in 0..top_k} weight[e] * expert_out[e, d]`.
pub const QWEN4_MOE_ACCUM_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> expert_outs: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

struct MoeParams { hidden_dim: u32, top_k: u32, _p0: u32, _p1: u32 }
@group(0) @binding(3) var<uniform> params: MoeParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= params.hidden_dim) { return; }
    var acc: f32 = 0.0;
    for (var e = 0u; e < params.top_k; e++) {
        acc += weights[e] * expert_outs[e * params.hidden_dim + d];
    }
    out[d] = acc;
}
"#;

/// Pure-Rust `f64` oracle for a single `GDN` recurrent step (used to verify WGPU `cosine >= 0.999`).
#[must_use]
pub fn gdn_step_f64_oracle(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    state: &mut [f64],
    d_k: usize,
    d_v: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; d_v];
    let dec = f64::from(decay);
    let b = f64::from(beta);
    for j in 0..d_v {
        let mut pred = 0.0f64;
        for i in 0..d_k {
            pred += state[i * d_v + j] * f64::from(k[i]);
        }
        let delta = b * (f64::from(v[j]) - pred);
        let mut y_j = 0.0f64;
        for i in 0..d_k {
            let idx = i * d_v + j;
            let s_new = dec * state[idx] + delta * f64::from(k[i]);
            state[idx] = s_new;
            y_j += s_new * f64::from(q[i]);
        }
        out[j] = y_j;
    }
    out
}

/// Pure-Rust `f64` oracle for `MoE` weighted expert output accumulation.
#[must_use]
pub fn moe_accum_f64_oracle(expert_outs: &[f32], weights: &[f32], hidden_dim: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; hidden_dim];
    for (e, &w) in weights.iter().enumerate() {
        let base = e * hidden_dim;
        for d in 0..hidden_dim {
            out[d] += f64::from(w) * f64::from(expert_outs[base + d]);
        }
    }
    out
}

/// Pure-Rust `f64` cosine similarity between a candidate `f32` vector and `f64` oracle.
#[must_use]
pub fn cosine_vs_f64_oracle(candidate: &[f32], oracle: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in candidate.iter().zip(oracle.iter()) {
        let af = f64::from(a);
        dot += af * b;
        na += af * af;
        nb += b * b;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[cfg(test)]
#[path = "qwen4_gdn_moe_tests.rs"]
mod qwen4_gdn_moe_tests;
