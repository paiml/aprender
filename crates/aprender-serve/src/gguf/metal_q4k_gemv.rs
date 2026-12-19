//! MHW-METAL-02a: Native Apple Silicon `MSL` `Q4_K` GEMV compute kernel using `simd_sum`
//! (32-lane Apple SIMDgroup) + pure-CPU dispatch grid planner.

/// Apple Silicon hardware SIMDgroup width (32 lanes on M1/M2/M3/M4).
pub const METAL_SIMDGROUP_WIDTH: u32 = 32;
/// `Q4_K` super-block size in elements (256) and raw bytes (144).
pub const Q4K_SUPERBLOCK_ELEMS: u32 = 256;
/// Raw byte stride of one `Q4_K` super-block.
pub const Q4K_SUPERBLOCK_BYTES: u32 = 144;

/// Native Metal Shading Language (`MSL`) `Q4_K` GEMV kernel (`M=1` decode).
///
/// One SIMDgroup (32 threads) cooperatively computes one output row using `simd_sum`,
/// dequantizing 144-byte `Q4_K` super-blocks on the fly from the unified 16 KiB
/// page-aligned `StorageModeShared` `MTLBuffer` at `weight_byte_offset`.
pub const METAL_Q4K_GEMV_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Q4kGemvParams {
    uint n;
    uint k;
    uint num_superblocks;
    uint weight_byte_offset;
};

inline float load_f16(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

kernel void q4k_gemv_simd(
    device const float* x              [[buffer(0)]],
    device const uchar* w_base         [[buffer(1)]],
    device float* y                    [[buffer(2)]],
    constant Q4kGemvParams& params     [[buffer(3)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= params.n) { return; }

    device const uchar* row_ptr = w_base + params.weight_byte_offset
        + ulong(row) * ulong(params.num_superblocks) * 144ul;

    float acc = 0.0f;
    for (uint sb = simd_lane; sb < params.num_superblocks; sb += 32u) {
        device const uchar* blk = row_ptr + ulong(sb) * 144ul;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2);

        float sc[8];
        float mn[8];
        for (uint j = 0u; j < 4u; ++j) {
            uchar sj = blk[4 + j];
            uchar mj = blk[8 + j];
            uchar hj = blk[12 + j];
            sc[j] = float(sj & 0x3Fu);
            mn[j] = float(mj & 0x3Fu);
            sc[j + 4u] = float((hj & 0x0Fu) | ((sj >> 6u) << 4u));
            mn[j + 4u] = float((hj >> 4u) | ((mj >> 6u) << 4u));
        }

        uint x_base = sb * 256u;
        for (uint c = 0u; c < 4u; ++c) {
            float d1 = d * sc[c * 2u];
            float dm1 = dmin * mn[c * 2u];
            float d2 = d * sc[c * 2u + 1u];
            float dm2 = dmin * mn[c * 2u + 1u];
            device const uchar* qs = blk + 16 + c * 32;
            uint eb = x_base + c * 64u;
            for (uint i = 0u; i < 32u; ++i) {
                uchar qb = qs[i];
                if (eb + i < params.k) {
                    acc += (d1 * float(qb & 0x0Fu) - dm1) * x[eb + i];
                }
                if (eb + 32u + i < params.k) {
                    acc += (d2 * float(qb >> 4u) - dm2) * x[eb + 32u + i];
                }
            }
        }
    }

    float sum = simd_sum(acc);
    if (simd_lane == 0u) {
        y[row] = sum;
    }
}
"#;

/// Dispatch dimensions for [`METAL_Q4K_GEMV_MSL`] (4 SIMDgroups = 128 threads/threadgroup).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalQ4kDispatch {
    /// Number of threadgroups along X (`ceil(n / 4)`).
    pub threadgroups_x: u32,
    /// Threads per threadgroup (128 = 4 SIMDgroups x 32 lanes).
    pub threads_per_threadgroup: u32,
    /// `Q4_K` super-blocks per row (`ceil(k / 256)`).
    pub num_superblocks: u32,
}

impl MetalQ4kDispatch {
    /// Compute validated dispatch dimensions for an `(n, k)` `Q4_K` GEMV.
    ///
    /// # Errors
    /// Fails closed if `n == 0` or `k == 0`.
    pub fn plan(n: u32, k: u32) -> Result<Self, String> {
        if n == 0 || k == 0 {
            return Err("metal q4k_gemv: n and k must be > 0".into());
        }
        Ok(Self {
            threadgroups_x: n.div_ceil(4),
            threads_per_threadgroup: 4 * METAL_SIMDGROUP_WIDTH,
            num_superblocks: k.div_ceil(Q4K_SUPERBLOCK_ELEMS),
        })
    }
}

#[cfg(test)]
#[path = "metal_q4k_gemv_tests.rs"]
mod metal_q4k_gemv_tests;
