//! `IQ3_XXS` (ggml type 18) dequantization — 3.0625 bits/weight: eight 8-bit codebook indices per 32-value sub-block plus a u32 holding four 7-bit sign codes and the scale.
//!
//! Layout and constants transcribed from llama.cpp's `ggml/src/ggml-quants.c`
//! (`dequantize_row_*`) and `ggml/src/ggml-common.h` (codebooks) — MIT, the ggml
//! authors; reference tree on this box `/mnt/nvme-raid0/llama.cpp-master` @ df03399.
//! The expected values below were produced from that reference and independently
//! confirmed against llama.cpp's `gguf-py` numpy dequantizers (50 random blocks
//! per type, PMAT-3477).

use crate::error::{RealizarError, Result};
use crate::quantize::f16_to_f32_lut;
use crate::quantize::iq_grids::{IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

/// ggml type id of `IQ3_XXS`.
pub const GGML_TYPE_IQ3_XXS: u32 = 18;

/// Elements in one `IQ3_XXS` super-block.
pub const IQ3_XXS_BLOCK_ELEMS: usize = 256;

/// Bytes in one `IQ3_XXS` super-block (`sizeof(block_iq3_xxs)`).
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;

/// Dequantize one `IQ3_XXS` super-block into `out` (IQ3_XXS_BLOCK_ELEMS values).
///
/// # Panics
/// Panics if `block` is shorter than [`IQ3_XXS_BLOCK_BYTES`] or `out` shorter than
/// [`IQ3_XXS_BLOCK_ELEMS`] — callers slice exact blocks.
pub fn dequantize_iq3_xxs_block(block: &[u8], out: &mut [f32]) {
    assert!(
        block.len() >= IQ3_XXS_BLOCK_BYTES && out.len() >= IQ3_XXS_BLOCK_ELEMS,
        "IQ3_XXS block needs {} bytes and {} outputs, got {} and {}",
        IQ3_XXS_BLOCK_BYTES,
        IQ3_XXS_BLOCK_ELEMS,
        block.len(),
        out.len()
    );

    dequantize_iq3_xxs_with::<DefaultIq3XxsOps>(block, out);
}

const IQ3XXS_BIT_MASKS: [i32; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[inline]
fn pack_iq3xxs_pair(g1: u32, g2: u32) -> i64 {
    (u64::from(g1) | (u64::from(g2) << 32)) as i64
}

trait Iq3XxsOps {
    fn has_avx2() -> bool;

    /// Dequantize 8 `IQ3_XXS` elements from grid words `g1`/`g2`, sign mask `signs`, and scale `db`.
    ///
    /// # Safety
    /// Caller guarantees `dst` is writable for 8 `f32`s and required target CPU features are available.
    unsafe fn store8(dst: *mut f32, db: f32, g1: u32, g2: u32, signs: u8);
}

#[cfg(target_arch = "x86_64")]
type DefaultIq3XxsOps = HwIq3XxsAvx2;

#[cfg(not(target_arch = "x86_64"))]
struct DefaultIq3XxsOps;

#[cfg(not(target_arch = "x86_64"))]
impl Iq3XxsOps for DefaultIq3XxsOps {
    #[inline]
    fn has_avx2() -> bool {
        false
    }
    unsafe fn store8(_dst: *mut f32, _db: f32, _g1: u32, _g2: u32, _signs: u8) {
        unreachable!("has_avx2 is false on non-x86_64");
    }
}

#[cfg(target_arch = "x86_64")]
struct HwIq3XxsAvx2;

#[cfg(target_arch = "x86_64")]
macro_rules! check_iq3xxs_isa {
    ($feat:tt) => {{
        #[cfg(test)]
        IQ3XXS_DEQ_QUERIED_FEATURE.with(|f| f.set(Some($feat)));
        crate::isa::cpu_feature!($feat)
    }};
}

#[cfg(target_arch = "x86_64")]
impl Iq3XxsOps for HwIq3XxsAvx2 {
    #[inline]
    fn has_avx2() -> bool {
        check_iq3xxs_isa!("avx2")
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
    unsafe fn store8(dst: *mut f32, db: f32, g1: u32, g2: u32, signs: u8) {
        use std::arch::x86_64::*;
        let v_bit_masks = _mm256_loadu_si256(IQ3XXS_BIT_MASKS.as_ptr().cast());
        let packed = pack_iq3xxs_pair(g1, g2);
        let mag = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed)));
        let neg_mask = _mm256_cmpgt_epi32(
            _mm256_and_si256(_mm256_set1_epi32(i32::from(signs)), v_bit_masks),
            _mm256_setzero_si256(),
        );
        let v_sign = _mm256_blendv_ps(
            _mm256_set1_ps(1.0),
            _mm256_set1_ps(-1.0),
            _mm256_castsi256_ps(neg_mask),
        );
        let val = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(db), mag), v_sign);
        _mm256_storeu_ps(dst, val);
    }
}

#[inline]
fn dequantize_iq3_xxs_with<B: Iq3XxsOps>(block: &[u8], out: &mut [f32]) {
    if B::has_avx2() {
        // SAFETY: Caller verified `has_avx2`, `block.len() >= 98`, and `out.len() >= 256`.
        unsafe { dequantize_iq3_xxs_block_simd::<B>(block, out) };
        return;
    }
    dequantize_iq3_xxs_block_scalar(block, out);
}

#[inline]
fn dequantize_iq3_xxs_block_scalar(block: &[u8], out: &mut [f32]) {
    #[cfg(test)]
    IQ3XXS_DEQ_SCALAR_CALLS.with(|c| c.set(c.get() + 1));

    let d = f16_to_f32_lut(u16::from_le_bytes([block[0], block[1]]));
    // 64 grid indices, then 32 bytes of packed per-sub-block scale + sign codes.
    let qs = &block[2..66];
    let scales_and_signs = &block[66..98];
    for ib32 in 0..8 {
        let s = 4 * ib32;
        let aux = u32::from_le_bytes([
            scales_and_signs[s],
            scales_and_signs[s + 1],
            scales_and_signs[s + 2],
            scales_and_signs[s + 3],
        ]);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])];
            let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])];
            let base = 32 * ib32 + 8 * l;
            for j in 0..4 {
                let m1 = ((g1 >> (8 * j)) & 0xff) as f32;
                let m2 = ((g2 >> (8 * j)) & 0xff) as f32;
                let s1 = if signs & KMASK_IQ2XS[j] != 0 {
                    -1.0
                } else {
                    1.0
                };
                let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[base + j] = db * m1 * s1;
                out[base + j + 4] = db * m2 * s2;
            }
        }
    }
}

#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
// SAFETY: Caller guarantees `B::store8` preconditions, `block.len() >= 98`, and `out.len() >= 256`.
unsafe fn dequantize_iq3_xxs_block_simd<B: Iq3XxsOps>(block: &[u8], out: &mut [f32]) {
    #[cfg(test)]
    IQ3XXS_DEQ_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    let d = f16_to_f32_lut(u16::from_le_bytes([block[0], block[1]]));
    let qs = &block[2..66];
    let scales_and_signs = &block[66..98];
    let dst = out.as_mut_ptr();

    for ib32 in 0..8usize {
        let s = 4 * ib32;
        let aux = u32::from_le_bytes([
            scales_and_signs[s],
            scales_and_signs[s + 1],
            scales_and_signs[s + 2],
            scales_and_signs[s + 3],
        ]);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4usize {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])];
            let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])];
            B::store8(dst.add(32 * ib32 + 8 * l), db, g1, g2, signs);
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static IQ3XXS_DEQ_AVX2_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static IQ3XXS_DEQ_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static IQ3XXS_DEQ_QUERIED_FEATURE: core::cell::Cell<Option<&'static str>> = const { core::cell::Cell::new(None) };
}

#[cfg(test)]
#[path = "iq3_xxs_avx2_tests.rs"]
mod avx2_iq3_xxs_tests;

/// Dequantize a whole `IQ3_XXS` byte run (a multiple of [`IQ3_XXS_BLOCK_BYTES`]).
///
/// # Errors
/// Returns [`RealizarError::InvalidShape`] when `data` is not a whole number of
/// super-blocks.
pub fn dequantize_iq3_xxs(data: &[u8]) -> Result<Vec<f32>> {
    if !data.len().is_multiple_of(IQ3_XXS_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "IQ3_XXS data length {} is not a multiple of block size {}",
                data.len(),
                IQ3_XXS_BLOCK_BYTES
            ),
        });
    }
    let nb = data.len() / IQ3_XXS_BLOCK_BYTES;
    let mut out = vec![0.0f32; nb * IQ3_XXS_BLOCK_ELEMS];
    for (i, block) in data.as_chunks::<IQ3_XXS_BLOCK_BYTES>().0.iter().enumerate() {
        dequantize_iq3_xxs_block(
            block,
            &mut out[i * IQ3_XXS_BLOCK_ELEMS..(i + 1) * IQ3_XXS_BLOCK_ELEMS],
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One super-block whose bytes are a fixed pseudo-random draw (scale pinned
    /// to a representable f16). Expected values come from the ggml reference.
    const IQ3_XXS_BLOCK: [u8; IQ3_XXS_BLOCK_BYTES] = [
        0x00, 0x26, 0x79, 0x42, 0xbd, 0xf2, 0x21, 0x06, 0xf0, 0x84, 0x77, 0x62, 0xf0, 0xf3, 0xcb,
        0x4d, 0x76, 0x4d, 0xc7, 0x07, 0x20, 0x51, 0x15, 0x9a, 0x0f, 0x89, 0xf2, 0xc6, 0xda, 0xca,
        0xe3, 0x44, 0xbb, 0x31, 0x12, 0x45, 0xfd, 0x6f, 0x84, 0xdf, 0x9a, 0xd7, 0xc5, 0xb3, 0xd0,
        0x76, 0xac, 0x0e, 0x8f, 0x53, 0xa7, 0x35, 0x6c, 0x88, 0x91, 0x3f, 0x20, 0xf6, 0xf7, 0x2d,
        0xb0, 0x22, 0xd2, 0x4d, 0x0a, 0x96, 0xda, 0xd4, 0x3c, 0x16, 0x17, 0xc1, 0xa9, 0x8e, 0x78,
        0x12, 0x9e, 0x03, 0x27, 0x37, 0x10, 0x65, 0xd0, 0x95, 0x86, 0x4f, 0x15, 0xad, 0xa0, 0xb8,
        0x46, 0xc1, 0xc0, 0xeb, 0xc5, 0x34, 0x8a, 0xdc,
    ];

    /// `dequantize_row_iq3_xxs` of IQ3_XXS_BLOCK, from ggml-quants.c.
    // `%.9e` dumps of the ggml reference output, kept byte-for-byte so they diff
    // against it; the values are exact in f32, only the digit count trips the lint.
    #[allow(clippy::excessive_precision)]
    #[rustfmt::skip]
    const IQ3_XXS_EXPECTED: [f32; IQ3_XXS_BLOCK_ELEMS] = [
        3.515625000e-01, -3.515625000e-01, 3.515625000e-01, -3.515625000e-01, -6.328125000e-01, 4.921875000e-01,
        -7.031250000e-02, 2.109375000e-01, -2.109375000e-01, 7.734375000e-01, 6.328125000e-01, -6.328125000e-01,
        7.031250000e-02, -6.328125000e-01, 2.109375000e-01, -1.089843750e+00, -1.089843750e+00, -7.734375000e-01,
        3.515625000e-01, 7.031250000e-02, -7.031250000e-02, -3.515625000e-01, -7.031250000e-02, -7.031250000e-02,
        -3.515625000e-01, 7.734375000e-01, 7.031250000e-02, 1.089843750e+00, -4.921875000e-01, -7.031250000e-02,
        7.734375000e-01, -3.515625000e-01, -6.175781250e+00, -1.195312500e+00, -1.992187500e+00, 1.992187500e+00,
        -1.992187500e+00, 3.984375000e-01, 3.984375000e-01, 1.992187500e+00, 1.992187500e+00, -4.382812500e+00,
        3.984375000e-01, 6.175781250e+00, 1.992187500e+00, 1.195312500e+00, 1.992187500e+00, -6.175781250e+00,
        -5.179687500e+00, -1.992187500e+00, -1.195312500e+00, 4.382812500e+00, 1.992187500e+00, -1.195312500e+00,
        1.992187500e+00, 1.195312500e+00, -1.195312500e+00, 1.195312500e+00, -1.992187500e+00, 1.992187500e+00,
        -1.992187500e+00, -1.195312500e+00, -1.992187500e+00, -1.195312500e+00, 7.031250000e-02, 2.109375000e-01,
        2.343750000e-02, -2.578125000e-01, -1.171875000e-01, -1.171875000e-01, -2.343750000e-02, 2.343750000e-02,
        7.031250000e-02, 2.578125000e-01, -1.171875000e-01, 2.343750000e-02, 2.343750000e-02, -2.343750000e-02,
        1.640625000e-01, 7.031250000e-02, 2.109375000e-01, 2.578125000e-01, 7.031250000e-02, -2.343750000e-02,
        -7.031250000e-02, -2.343750000e-02, -1.171875000e-01, 1.640625000e-01, 1.171875000e-01, 7.031250000e-02,
        -7.031250000e-02, -2.343750000e-02, -1.640625000e-01, 2.343750000e-02, 3.632812500e-01, -1.171875000e-01,
        -3.046875000e-01, -2.742187500e+00, -9.140625000e-01, 4.722656250e+00, 1.523437500e+00, -9.140625000e-01,
        3.046875000e-01, 3.351562500e+00, 1.523437500e+00, -2.742187500e+00, -4.722656250e+00, -3.351562500e+00,
        3.960937500e+00, -3.046875000e-01, -9.140625000e-01, -3.351562500e+00, 3.046875000e-01, 2.132812500e+00,
        2.132812500e+00, 3.960937500e+00, 3.046875000e-01, 3.351562500e+00, -3.046875000e-01, -9.140625000e-01,
        3.351562500e+00, 2.742187500e+00, 2.132812500e+00, -2.742187500e+00, 1.523437500e+00, -2.132812500e+00,
        3.351562500e+00, 3.046875000e-01, 2.109375000e-01, 1.476562500e+00, 6.328125000e-01, 2.109375000e-01,
        -2.109375000e-01, 2.109375000e-01, -6.328125000e-01, 6.328125000e-01, -1.054687500e+00, -2.109375000e-01,
        2.320312500e+00, -3.269531250e+00, 6.328125000e-01, -1.054687500e+00, 6.328125000e-01, 1.054687500e+00,
        1.476562500e+00, -2.109375000e-01, 2.320312500e+00, -1.054687500e+00, -6.328125000e-01, 1.054687500e+00,
        6.328125000e-01, -2.742187500e+00, 6.328125000e-01, 2.109375000e-01, -1.054687500e+00, -1.476562500e+00,
        -6.328125000e-01, -1.476562500e+00, -2.320312500e+00, -2.320312500e+00, -5.390625000e-01, 3.773437500e+00,
        -8.355468750e+00, 4.851562500e+00, -8.355468750e+00, 5.929687500e+00, 5.390625000e-01, -4.851562500e+00,
        2.695312500e+00, -5.390625000e-01, 3.773437500e+00, -5.929687500e+00, -1.617187500e+00, 1.617187500e+00,
        -2.695312500e+00, 2.695312500e+00, 3.773437500e+00, -3.773437500e+00, 8.355468750e+00, 3.773437500e+00,
        5.390625000e-01, 1.617187500e+00, 1.617187500e+00, -5.390625000e-01, -1.617187500e+00, 2.695312500e+00,
        -5.390625000e-01, 3.773437500e+00, 5.390625000e-01, 2.695312500e+00, -3.773437500e+00, -1.617187500e+00,
        3.398437500e+00, -3.398437500e+00, -7.476562500e+00, 4.757812500e+00, 6.796875000e-01, 2.039062500e+00,
        -1.053515625e+01, -6.796875000e-01, 7.476562500e+00, -6.796875000e-01, 2.039062500e+00, 3.398437500e+00,
        2.039062500e+00, 6.796875000e-01, 1.053515625e+01, -3.398437500e+00, -6.796875000e-01, -7.476562500e+00,
        6.796875000e-01, 4.757812500e+00, 4.757812500e+00, 3.398437500e+00, 6.796875000e-01, 2.039062500e+00,
        2.039062500e+00, -7.476562500e+00, -3.398437500e+00, -6.796875000e-01, -6.796875000e-01, 6.796875000e-01,
        -4.757812500e+00, -1.053515625e+01, -6.960937500e+00, 1.898437500e+00, -4.429687500e+00, 9.808593750e+00,
        4.429687500e+00, 9.808593750e+00, -5.695312500e+00, -6.328125000e-01, -6.960937500e+00, 4.429687500e+00,
        6.328125000e-01, -5.695312500e+00, 6.960937500e+00, -9.808593750e+00, -3.164062500e+00, 6.328125000e-01,
        6.328125000e-01, 1.898437500e+00, 5.695312500e+00, -6.960937500e+00, 3.164062500e+00, -1.898437500e+00,
        3.164062500e+00, 1.898437500e+00, 4.429687500e+00, 9.808593750e+00, -6.328125000e-01, 6.328125000e-01,
        6.328125000e-01, -3.164062500e+00, -1.898437500e+00, -4.429687500e+00,
    ];

    #[test]
    fn iq3_xxs_block_matches_the_ggml_reference() {
        let mut got = [0.0f32; IQ3_XXS_BLOCK_ELEMS];
        dequantize_iq3_xxs_block(&IQ3_XXS_BLOCK, &mut got);
        for (i, (&g, &e)) in got.iter().zip(IQ3_XXS_EXPECTED.iter()).enumerate() {
            assert!(
                (g - e).abs() <= 1e-6 * e.abs().max(1.0),
                "iq3_xxs[{i}]: got {g}, ggml reference {e}"
            );
        }
    }

    #[test]
    fn iq3_xxs_whole_run_dequantizes_every_block() {
        let mut data = Vec::new();
        data.extend_from_slice(&IQ3_XXS_BLOCK);
        data.extend_from_slice(&IQ3_XXS_BLOCK);
        let out = dequantize_iq3_xxs(&data).expect("two whole blocks");
        assert_eq!(out.len(), 2 * IQ3_XXS_BLOCK_ELEMS);
        assert_eq!(out[..IQ3_XXS_BLOCK_ELEMS], out[IQ3_XXS_BLOCK_ELEMS..]);
        assert!((out[0] - IQ3_XXS_EXPECTED[0]).abs() <= 1e-6 * IQ3_XXS_EXPECTED[0].abs().max(1.0));
    }

    #[test]
    fn iq3_xxs_rejects_a_partial_block() {
        let err = dequantize_iq3_xxs(&[0u8; IQ3_XXS_BLOCK_BYTES - 1]).expect_err("partial block");
        assert!(format!("{err}").contains("not a multiple of block size"));
    }

    /// A zero super-block dequantizes to all zeros (`d == 0`), which pins that
    /// the scale is read from the first two bytes rather than assumed.
    #[test]
    fn iq3_xxs_zero_block_is_all_zeros() {
        let mut got = [1.0f32; IQ3_XXS_BLOCK_ELEMS];
        dequantize_iq3_xxs_block(&[0u8; IQ3_XXS_BLOCK_BYTES], &mut got);
        assert!(got.iter().all(|v| *v == 0.0), "zero scale must give zeros");
    }
}
