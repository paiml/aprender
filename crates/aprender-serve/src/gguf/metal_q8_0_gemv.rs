//! MHW-METAL-02b: Native Apple Silicon MSL `Q8_0` GEMV kernel (`simd_sum`) & dispatch planner.
//!
//! Pure-Rust MSL source + dispatch geometry (`34`-byte GGUF `Q8_0` blocks: `2B` f16 scale +
//! `32` signed `int8_t` quants). Compiled to `MTLComputePipelineState` on macOS in `MHW-METAL-03`.

/// Native Apple Silicon Metal Shading Language (`MSL`) `Q8_0` GEMV kernel (`M = 1` decode).
///
/// Uses 4 simdgroups (`128` threads/threadgroup, `32` lanes/simdgroup on Apple Silicon)
/// computing 4 output rows per threadgroup with zero threadgroup barriers (`simd_sum`).
pub const METAL_Q8_0_GEMV_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q8_0Params {
    uint n;
    uint k;
    uint num_blocks;
    uint _pad;
};

kernel void q8_0_gemv_simd(
    device const float* x [[buffer(0)]],
    device const uchar* w_q8 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q8_0Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= p.n) { return; }

    device const uchar* row_ptr = w_q8 + ulong(row) * ulong(p.num_blocks) * 34UL;
    float acc = 0.0f;

    for (uint blk = lane; blk < p.num_blocks; blk += 32u) {
        device const uchar* bp = row_ptr + ulong(blk) * 34UL;
        float scale = float(*(device const half*)(bp));
        device const int8_t* qs = (device const int8_t*)(bp + 2u);
        uint x_base = blk * 32u;
        float bsum = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            if (x_base + i < p.k) {
                bsum += float(qs[i]) * x[x_base + i];
            }
        }
        acc += scale * bsum;
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        y[row] = sum;
    }
}
"#;

/// Dispatch geometry for [`METAL_Q8_0_GEMV_MSL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalQ8_0Dispatch {
    /// Number of Metal threadgroups along X (`div_ceil(n, 4)`).
    pub threadgroups_x: u32,
    /// Threads per threadgroup (`128` = 4 Apple Silicon 32-lane simdgroups).
    pub threads_per_threadgroup: u32,
    /// Number of 32-element `Q8_0` blocks per row (`div_ceil(k, 32)`).
    pub num_blocks: u32,
}

impl MetalQ8_0Dispatch {
    /// Compute dispatch dimensions for `(n, k)`.
    ///
    /// # Errors
    /// Fails closed if `n == 0` or `k == 0`.
    pub fn plan(n: u32, k: u32) -> Result<Self, String> {
        if n == 0 || k == 0 {
            return Err("metal q8_0_gemv: n and k must be > 0".into());
        }
        Ok(Self {
            threadgroups_x: n.div_ceil(4),
            threads_per_threadgroup: 128,
            num_blocks: k.div_ceil(32),
        })
    }
}

#[cfg(test)]
#[path = "metal_q8_0_gemv_tests.rs"]
mod metal_q8_0_gemv_tests;
