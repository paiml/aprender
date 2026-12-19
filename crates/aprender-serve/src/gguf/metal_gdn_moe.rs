//! MHW-METAL-02d: Native Apple Silicon MSL `Qwen4` Gated DeltaNet (`GDN`) recurrent step
//! & `MoE` weighted expert accumulation kernels + dispatch planner.
//!
//! Note: MSL shaders are compiled and executed on macOS Apple Silicon in `MHW-METAL-03`.

/// Native Apple Silicon MSL `Qwen4` `GDN` recurrent step and `MoE` accumulation kernels.
pub const METAL_GDN_MOE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GdnParams { uint num_heads; uint d_k; uint d_v; uint _pad; };
struct MoeParams { uint hidden_dim; uint top_k; uint _pad0; uint _pad1; };

kernel void gdn_recurrent_step(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* decay_buf [[buffer(3)]],
    device const float* beta_buf [[buffer(4)]],
    device float* state [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint h = gid.y;
    if (h >= p.num_heads || j >= p.d_v) { return; }
    uint qk_base = h * p.d_k;
    uint st_base = h * p.d_k * p.d_v;
    float decay = decay_buf[h];
    float beta = beta_buf[h];
    float pred = 0.0f;
    for (uint i = 0u; i < p.d_k; ++i) { pred += state[st_base + i * p.d_v + j] * k[qk_base + i]; }
    float delta = beta * (v[h * p.d_v + j] - pred);
    float y = 0.0f;
    for (uint i = 0u; i < p.d_k; ++i) {
        uint idx = st_base + i * p.d_v + j;
        float s_new = decay * state[idx] + delta * k[qk_base + i];
        state[idx] = s_new;
        y += s_new * q[qk_base + i];
    }
    out[h * p.d_v + j] = y;
}

kernel void moe_weighted_accum(
    device const float* expert_outs [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.hidden_dim) { return; }
    float acc = 0.0f;
    for (uint e = 0u; e < p.top_k; ++e) { acc += weights[e] * expert_outs[e * p.hidden_dim + d]; }
    out[d] = acc;
}
"#;

/// Dispatch geometry for [`METAL_GDN_MOE_MSL`] (`GDN` 2D grid + `MoE` 1D grid).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalGdnMoeDispatch {
    /// `GDN` threadgroups along X (`div_ceil(d_v, 64)`).
    pub gdn_groups_x: u32,
    /// `GDN` threadgroups along Y (`num_heads`).
    pub gdn_groups_y: u32,
    /// `MoE` threadgroups along X (`div_ceil(hidden_dim, 256)`).
    pub moe_groups_x: u32,
}

impl MetalGdnMoeDispatch {
    /// Plan dispatch dimensions for `(num_heads, d_v, hidden_dim)`.
    ///
    /// # Errors
    /// Fails closed if any dimension is `0`.
    pub fn plan(num_heads: u32, d_v: u32, hidden_dim: u32) -> Result<Self, String> {
        if num_heads == 0 || d_v == 0 || hidden_dim == 0 {
            return Err("metal gdn/moe: num_heads, d_v, and hidden_dim must be > 0".into());
        }
        Ok(Self {
            gdn_groups_x: d_v.div_ceil(64),
            gdn_groups_y: num_heads,
            moe_groups_x: hidden_dim.div_ceil(256),
        })
    }
}

#[cfg(test)]
#[path = "metal_gdn_moe_tests.rs"]
mod metal_gdn_moe_tests;
