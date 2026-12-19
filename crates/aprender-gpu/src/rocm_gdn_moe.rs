//! MHW-ROCM-02d: Native AMD ROCm/HIP `Qwen4` Gated DeltaNet (`GDN`) recurrent step
//! & `MoE` weighted expert accumulation kernels + launch planner.

/// Native HIP C++ `Qwen4` `GDN` recurrent step and `MoE` weighted accumulation kernels.
pub const ROCM_GDN_MOE_HIP: &str = r#"
#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void apr_gdn_recurrent_step_hip(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_buf,
    const float* __restrict__ beta_buf,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t num_heads,
    uint32_t d_k,
    uint32_t d_v
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = blockIdx.y;
    if (h >= num_heads || j >= d_v) { return; }
    uint32_t qk_base = h * d_k;
    uint32_t st_base = h * d_k * d_v;
    float decay = decay_buf[h];
    float beta = beta_buf[h];
    float pred = 0.0f;
    for (uint32_t i = 0; i < d_k; ++i) {
        uint32_t idx = st_base + i * d_v + j;
        float s_dec = decay * state[idx];
        state[idx] = s_dec;
        pred += s_dec * k[qk_base + i];
    }
    float delta = beta * (v[h * d_v + j] - pred);
    float y = 0.0f;
    for (uint32_t i = 0; i < d_k; ++i) {
        uint32_t idx = st_base + i * d_v + j;
        float s_new = state[idx] + delta * k[qk_base + i];
        state[idx] = s_new;
        y += s_new * q[qk_base + i];
    }
    out[h * d_v + j] = y;
}

extern "C" __global__ void apr_moe_weighted_accum_hip(
    const float* __restrict__ expert_outs,
    const float* __restrict__ weights,
    float* __restrict__ out,
    uint32_t hidden_dim,
    uint32_t top_k
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_dim) { return; }
    float acc = 0.0f;
    for (uint32_t e = 0; e < top_k; ++e) { acc += weights[e] * expert_outs[e * hidden_dim + d]; }
    out[d] = acc;
}
"#;

/// Launch geometry for [`ROCM_GDN_MOE_HIP`] (`GDN` 2D grid + `MoE` 1D grid).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmGdnMoeLaunch {
    /// `GDN` grid X blocks (`div_ceil(d_v, 64)`).
    pub gdn_grid_x: u32,
    /// `GDN` grid Y blocks (`num_heads`).
    pub gdn_grid_y: u32,
    /// `GDN` block X threads (`64`, multiple of both Wave32 and Wave64).
    pub gdn_block_x: u32,
    /// `MoE` grid X blocks (`div_ceil(hidden_dim, 256)`).
    pub moe_grid_x: u32,
    /// `MoE` block X threads (`256`).
    pub moe_block_x: u32,
}

impl RocmGdnMoeLaunch {
    /// Plan launch dimensions for `(num_heads, d_v, hidden_dim)`.
    ///
    /// # Errors
    /// Fails closed if any dimension is `0`.
    pub fn plan(num_heads: u32, d_v: u32, hidden_dim: u32) -> Result<Self, String> {
        if num_heads == 0 || d_v == 0 || hidden_dim == 0 {
            return Err("rocm gdn/moe: num_heads, d_v, and hidden_dim must be > 0".into());
        }
        Ok(Self {
            gdn_grid_x: d_v.div_ceil(64),
            gdn_grid_y: num_heads,
            gdn_block_x: 64,
            moe_grid_x: hidden_dim.div_ceil(256),
            moe_block_x: 256,
        })
    }
}

#[cfg(test)]
#[path = "rocm_gdn_moe_tests.rs"]
mod rocm_gdn_moe_tests;
