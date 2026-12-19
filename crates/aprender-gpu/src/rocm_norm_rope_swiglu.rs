//! MHW-ROCM-02c: Native AMD ROCm/HIP `RMSNorm` + `RoPE` (Norm/NeoX) + `SwiGLU` kernels
//! with compile-time `__AMDGCN_WAVEFRONT_SIZE` branching (Wave64 CDNA vs Wave32 RDNA).

/// Native HIP C++ fused `RMSNorm`, `RoPE`, and `SwiGLU` kernels for AMD `CDNA`/`RDNA`.
pub const ROCM_NORM_ROPE_SWIGLU_HIP: &str = r#"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define APR_WAVE_SIZE 64
#else
#define APR_WAVE_SIZE 32
#endif

__device__ __forceinline__ float apr_wave_reduce_sum_norm(float v) {
#if APR_WAVE_SIZE == 64
    v += __shfl_down(v, 32);
#endif
    v += __shfl_down(v, 16);
    v += __shfl_down(v, 8);
    v += __shfl_down(v, 4);
    v += __shfl_down(v, 2);
    v += __shfl_down(v, 1);
    return v;
}

extern "C" __global__ void apr_rms_norm_hip(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint32_t hidden_dim,
    float eps
) {
    __shared__ float partials[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave_id = tid / APR_WAVE_SIZE;
    uint32_t lane = tid % APR_WAVE_SIZE;
    uint32_t num_waves = blockDim.x / APR_WAVE_SIZE;
    float ss = 0.0f;
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) { float v = x[i]; ss += v * v; }
    float ws = apr_wave_reduce_sum_norm(ss);
    if (lane == 0u) { partials[wave_id] = ws; }
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < num_waves; ++s) { total += partials[s]; }
    float inv_rms = rsqrtf(total / static_cast<float>(hidden_dim) + eps);
    for (uint32_t i = tid; i < hidden_dim; i += blockDim.x) { y[i] = x[i] * inv_rms * w[i]; }
}

extern "C" __global__ void apr_rope_hip(
    float* __restrict__ x,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t pos,
    uint32_t rope_type,
    float theta
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t half_d = head_dim / 2u;
    uint32_t head = gid / half_d;
    uint32_t pair = gid % half_d;
    if (head >= num_heads) { return; }
    float freq = 1.0f / powf(theta, static_cast<float>(2u * pair) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float s = sinf(angle), c = cosf(angle);
    uint32_t base = head * head_dim;
    uint32_t i0 = (rope_type == 2u) ? (base + pair) : (base + 2u * pair);
    uint32_t i1 = (rope_type == 2u) ? (base + pair + half_d) : (base + 2u * pair + 1u);
    float x0 = x[i0], x1 = x[i1];
    x[i0] = x0 * c - x1 * s;
    x[i1] = x0 * s + x1 * c;
}

extern "C" __global__ void apr_swiglu_hip(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) { return; }
    float g = gate[gid];
    out[gid] = (g / (1.0f + expf(-g))) * up[gid];
}
"#;

/// Launch grid planner for `apr_rope_hip` and `apr_swiglu_hip`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmElementwiseLaunch {
    /// Grid X blocks (`div_ceil(work_items, 256)`).
    pub grid_x: u32,
    /// Block X threads (`256`, multiple of both Wave32 and Wave64).
    pub block_x: u32,
}

impl RocmElementwiseLaunch {
    /// Plan 1D elementwise launch for `work_items > 0`.
    ///
    /// # Errors
    /// Fails closed if `work_items == 0`.
    pub fn plan(work_items: u32) -> Result<Self, String> {
        if work_items == 0 {
            return Err("rocm elementwise: work_items must be > 0".into());
        }
        Ok(Self {
            grid_x: work_items.div_ceil(256),
            block_x: 256,
        })
    }
}

#[cfg(test)]
#[path = "rocm_norm_rope_swiglu_tests.rs"]
mod rocm_norm_rope_swiglu_tests;
