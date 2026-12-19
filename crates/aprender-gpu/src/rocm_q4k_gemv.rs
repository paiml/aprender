//! MHW-ROCM-02a: Native AMD ROCm/HIP `Q4_K` GEMV kernel with compile-time
//! `__AMDGCN_WAVEFRONT_SIZE` branching (Wave64 CDNA vs Wave32 RDNA) and `uint64_t` ballot masks.

/// Native HIP C++ `Q4_K` GEMV kernel source compiled via `dlopen("libhiprtc.so.{6,5}")`.
///
/// Uses `#if __AMDGCN_WAVEFRONT_SIZE == 64` for CDNA (`gfx908`/`gfx90a`/`gfx942`) and
/// Wave32 for RDNA (`gfx10xx`/`gfx11xx`/`gfx12xx`), with `uint64_t` ballot masks and
/// `__shfl_down` intra-wavefront reduction (zero warp-size=32 NVIDIA assumptions).
pub const ROCM_Q4K_GEMV_HIP: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define APR_WAVE_SIZE 64
#else
#define APR_WAVE_SIZE 32
#endif

__device__ __forceinline__ float apr_wave_reduce_sum(float v) {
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

extern "C" __global__ void apr_q4k_gemv_hip(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_q4k,
    float* __restrict__ y,
    uint32_t n,
    uint32_t k,
    uint32_t num_superblocks
) {
    uint32_t wave_id = threadIdx.x / APR_WAVE_SIZE;
    uint32_t lane = threadIdx.x % APR_WAVE_SIZE;
    uint32_t waves_per_block = blockDim.x / APR_WAVE_SIZE;
    uint32_t row = blockIdx.x * waves_per_block + wave_id;
    uint64_t active_mask = __ballot(row < n);
    if ((active_mask & (1ULL << lane)) == 0ULL) { return; }

    const uint8_t* row_ptr = w_q4k + static_cast<size_t>(row) * num_superblocks * 144ULL;
    float acc = 0.0f;

    for (uint32_t sb = lane; sb < num_superblocks; sb += APR_WAVE_SIZE) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(sb) * 144ULL;
        __half dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        float d = __half2float(dh);
        float dmin = __half2float(dmh);

        float sc[8], mn[8];
        for (uint32_t j = 0; j < 4; ++j) {
            uint8_t sj = blk[4 + j], mj = blk[8 + j], hj = blk[12 + j];
            sc[j] = static_cast<float>(sj & 0x3Fu);
            mn[j] = static_cast<float>(mj & 0x3Fu);
            sc[j + 4] = static_cast<float>((hj & 0x0Fu) | ((sj >> 6u) << 4u));
            mn[j + 4] = static_cast<float>((hj >> 4u) | ((mj >> 6u) << 4u));
        }

        uint32_t x_base = sb * 256u;
        for (uint32_t c = 0; c < 4; ++c) {
            float d1 = d * sc[c * 2], dm1 = dmin * mn[c * 2];
            float d2 = d * sc[c * 2 + 1], dm2 = dmin * mn[c * 2 + 1];
            const uint8_t* qs = blk + 16 + c * 32;
            uint32_t eb = x_base + c * 64u;
            for (uint32_t i = 0; i < 32; ++i) {
                uint8_t qb = qs[i];
                if (eb + i < k) { acc += (d1 * static_cast<float>(qb & 0x0Fu) - dm1) * x[eb + i]; }
                if (eb + 32u + i < k) { acc += (d2 * static_cast<float>(qb >> 4u) - dm2) * x[eb + 32u + i]; }
            }
        }
    }

    float sum = apr_wave_reduce_sum(acc);
    if (lane == 0u) { y[row] = sum; }
}
"#;

/// Launch geometry for [`ROCM_Q4K_GEMV_HIP`], parameterized by wavefront size (32 or 64).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RocmQ4kLaunchPlan {
    /// Grid X dimension (number of HIP blocks).
    pub grid_x: u32,
    /// Block X dimension (256 threads = 8 Wave32 or 4 Wave64 wavefronts).
    pub block_x: u32,
    /// `Q4_K` super-blocks per row.
    pub num_superblocks: u32,
    /// Rows computed per HIP block.
    pub rows_per_block: u32,
}

impl RocmQ4kLaunchPlan {
    /// Compute launch geometry for `(n, k, wavefront_size)`.
    ///
    /// # Errors
    /// Fails closed if `n == 0`, `k == 0`, or `wavefront_size` is not 32 or 64.
    pub fn plan(n: u32, k: u32, wavefront_size: u32) -> Result<Self, String> {
        if n == 0 || k == 0 {
            return Err("rocm q4k_gemv: n and k must be > 0".into());
        }
        if wavefront_size != 32 && wavefront_size != 64 {
            return Err(format!(
                "rocm q4k_gemv: invalid wavefront_size {wavefront_size} (must be 32 or 64)"
            ));
        }
        let block_x = 256u32;
        let rows_per_block = block_x / wavefront_size;
        Ok(Self {
            grid_x: n.div_ceil(rows_per_block),
            block_x,
            num_superblocks: k.div_ceil(256),
            rows_per_block,
        })
    }
}

#[cfg(test)]
#[path = "rocm_q4k_gemv_tests.rs"]
mod rocm_q4k_gemv_tests;
