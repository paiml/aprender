//! MHW-ROCM-02b: Native AMD ROCm/HIP `Q8_0` GEMV kernel with compile-time
//! `__AMDGCN_WAVEFRONT_SIZE` branching (Wave64 CDNA vs Wave32 RDNA) and `uint64_t` ballot masks.

/// Native HIP C++ `Q8_0` GEMV kernel source (`34`-byte GGUF blocks: 2B f16 scale + 32 `int8_t`).
///
/// Uses `#if __AMDGCN_WAVEFRONT_SIZE == 64` for CDNA (`gfx908`/`gfx90a`/`gfx942`) and
/// Wave32 for RDNA (`gfx10xx`/`gfx11xx`/`gfx12xx`), with `uint64_t` ballot masks and
/// `__shfl_down` intra-wavefront reduction (zero NVIDIA warp-size=32 assumptions).
pub const ROCM_Q8_0_GEMV_HIP: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define APR_WAVE_SIZE 64
#else
#define APR_WAVE_SIZE 32
#endif

__device__ __forceinline__ float apr_wave_reduce_sum_q8(float v) {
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

extern "C" __global__ void apr_q8_0_gemv_hip(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q8,
    float* __restrict__ y,
    uint32_t n,
    uint32_t k,
    uint32_t num_blocks
) {
    uint32_t wave_id = threadIdx.x / APR_WAVE_SIZE;
    uint32_t lane = threadIdx.x % APR_WAVE_SIZE;
    uint32_t waves_per_block = blockDim.x / APR_WAVE_SIZE;
    uint32_t row = blockIdx.x * waves_per_block + wave_id;
    uint64_t active_mask = __ballot(row < n);
    if ((active_mask & (1ULL << lane)) == 0ULL) { return; }

    const uint8_t* row_ptr = w_q8 + static_cast<size_t>(row) * num_blocks * 34ULL;
    float acc = 0.0f;

    for (uint32_t blk = lane; blk < num_blocks; blk += APR_WAVE_SIZE) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk) * 34ULL;
        __half sh;
        memcpy(&sh, bp, 2);
        float scale = __half2float(sh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        uint32_t x_base = blk * 32u;
        float bsum = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) {
            if (x_base + i < k) { bsum += static_cast<float>(qs[i]) * x[x_base + i]; }
        }
        acc += scale * bsum;
    }

    float sum = apr_wave_reduce_sum_q8(acc);
    if (lane == 0u) { y[row] = sum; }
}
"#;

/// Launch geometry for [`ROCM_Q8_0_GEMV_HIP`], parameterized by wavefront size (`32` or `64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmQ8_0LaunchPlan {
    /// Grid X dimension (number of HIP blocks).
    pub grid_x: u32,
    /// Block X dimension (`256` threads = 8 Wave32 or 4 Wave64 wavefronts).
    pub block_x: u32,
    /// `Q8_0` 32-element blocks per row (`div_ceil(k, 32)`).
    pub num_blocks: u32,
    /// Rows computed per HIP block (`block_x / wavefront_size`).
    pub rows_per_block: u32,
}

impl RocmQ8_0LaunchPlan {
    /// Compute launch geometry for `(n, k, wavefront_size)`.
    ///
    /// # Errors
    /// Fails closed if `n == 0`, `k == 0`, or `wavefront_size` is not `32` or `64`.
    pub fn plan(n: u32, k: u32, wavefront_size: u32) -> Result<Self, String> {
        if n == 0 || k == 0 {
            return Err("rocm q8_0_gemv: n and k must be > 0".into());
        }
        if wavefront_size != 32 && wavefront_size != 64 {
            return Err(format!(
                "rocm q8_0_gemv: invalid wavefront_size {wavefront_size} (must be 32 or 64)"
            ));
        }
        let block_x = 256u32;
        let rows_per_block = block_x / wavefront_size;
        Ok(Self {
            grid_x: n.div_ceil(rows_per_block),
            block_x,
            num_blocks: k.div_ceil(32),
            rows_per_block,
        })
    }
}

#[cfg(test)]
#[path = "rocm_q8_0_gemv_tests.rs"]
mod rocm_q8_0_gemv_tests;
