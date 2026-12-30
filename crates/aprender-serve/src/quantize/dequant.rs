//! Dequantization functions for GGUF quantization formats (PMAT-802)
//!
//! Extracted from quantize/mod.rs - Basic dequantization for Q4_0, Q8_0, F16,
//! Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, Q2_K formats.
//!
//! ## Contents
//! - `dequantize_q4_0` - 4-bit quantization (block size 32)
//! - `dequantize_q8_0` - 8-bit quantization (block size 32)
//! - `dequantize_f16` - Half-precision to f32
//! - `dequantize_q4_1` - 4-bit with scale and min
//! - `dequantize_q5_0` - 5-bit quantization
//! - `dequantize_q5_1` - 5-bit with scale and min
//! - `dequantize_q4_k` - K-quantization 4-bit (super-block 256)
//! - `dequantize_q5_k` - K-quantization 5-bit (super-block 256)
//! - `dequantize_q6_k` - K-quantization 6-bit (super-block 256)
//! - `dequantize_q2_k` - K-quantization 2-bit (super-block 256)

use crate::error::{RealizarError, Result};
use crate::quantize::{BLOCK_SIZE, QK_K};

// Re-use helpers from simd module
use super::simd::extract_scale_min;

/// Dequantize `Q4_0` format weights
///
/// # Arguments
///
/// * `data` - Raw `Q4_0` quantized data (blocks of scale + 16 bytes)
///
/// # Returns
///
/// Dequantized float32 values
///
/// # Errors
///
/// Returns error if data length is not a multiple of block size
///
/// # Examples
///
/// ```rust,ignore
/// let quantized = load_q4_0_weights();
/// let weights = dequantize_q4_0(&quantized)?;
/// ```
pub fn dequantize_q4_0(data: &[u8]) -> Result<Vec<f32>> {
    // Q4_0 block: 2 bytes (f16 scale) + 16 bytes (quants) = 18 bytes
    // GGML spec: typedef struct { ggml_half d; uint8_t qs[QK4_0/2]; } block_q4_0;
    const BLOCK_BYTES: usize = 2 + 16;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q4_0 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }

    let num_blocks = data.len() / BLOCK_BYTES;
    let mut result = vec![0.0f32; num_blocks * BLOCK_SIZE];

    for (block, out) in data
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(result.as_chunks_mut::<BLOCK_SIZE>().0.iter_mut())
    {
        let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..];
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! check_q40_isa {
                ($feat:tt) => {{
                    #[cfg(test)]
                    Q40_QUERIED_FEATURE.with(|f| f.set(Some($feat)));
                    crate::isa::cpu_feature!($feat)
                }};
            }
            if check_q40_isa!("avx2") {
                // SAFETY: AVX2 verified by runtime feature detection; qs == 16B and out == 32 f32s.
                unsafe { dequantize_q4_0_block_avx2(scale, qs, out) };
            } else {
                dequantize_q4_0_block_scalar(scale, qs, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        dequantize_q4_0_block_scalar(scale, qs, out);
    }

    Ok(result)
}

#[inline]
fn dequantize_q4_0_block_scalar(scale: f32, qs: &[u8], out: &mut [f32; BLOCK_SIZE]) {
    #[cfg(all(test, target_arch = "x86_64"))]
    Q40_SCALAR_CALLS.with(|c| c.set(c.get() + 1));
    for (j, &byte) in qs.iter().enumerate() {
        let low = (byte & 0x0F) as i16 - 8;
        out[j] = scale * f32::from(low);
        let high = (byte >> 4) as i16 - 8;
        out[j + 16] = scale * f32::from(high);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support, `qs.len() >= 16`, and `out.len() == 32`.
unsafe fn dequantize_q4_0_block_avx2(scale: f32, qs: &[u8], out: &mut [f32; BLOCK_SIZE]) {
    use std::arch::x86_64::*;
    #[cfg(test)]
    Q40_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    let raw = _mm_loadu_si128(qs.as_ptr().cast());
    let m0f = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let lo = _mm_sub_epi8(_mm_and_si128(raw, m0f), bias);
    let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), m0f), bias);
    let vs = _mm256_set1_ps(scale);
    let dst = out.as_mut_ptr();
    _mm256_storeu_ps(
        dst,
        _mm256_mul_ps(vs, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))),
    );
    _mm256_storeu_ps(
        dst.add(8),
        _mm256_mul_ps(
            vs,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
        ),
    );
    _mm256_storeu_ps(
        dst.add(16),
        _mm256_mul_ps(vs, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))),
    );
    _mm256_storeu_ps(
        dst.add(24),
        _mm256_mul_ps(
            vs,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
        ),
    );
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    pub(crate) static Q40_AVX2_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q40_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q40_QUERIED_FEATURE: core::cell::Cell<Option<&'static str>> = const { core::cell::Cell::new(None) };
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "dequant_q40_avx2_tests.rs"]
mod avx2_q40_tests;

/// Dequantize `Q8_0` format weights
///
/// # Arguments
///
/// * `data` - Raw `Q8_0` quantized data (blocks of scale + 32 int8 values)
///
/// # Returns
///
/// Dequantized float32 values
///
/// # Errors
///
/// Returns error if data length is not a multiple of block size
pub fn dequantize_q8_0(data: &[u8]) -> Result<Vec<f32>> {
    // Q8_0 block: 2 bytes (f16 scale) + 32 bytes (int8 quants) = 34 bytes
    // Note: GGML spec uses f16 for scale, not f32!
    const BLOCK_BYTES: usize = 2 + 32;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q8_0 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }

    let mut result = vec![0.0f32; data.len() / BLOCK_BYTES * BLOCK_SIZE];
    dequantize_q8_0_into(data, &mut result)?;
    Ok(result)
}

/// [`dequantize_q8_0`] into `result`, which holds exactly the tensor's values.
///
/// # Errors
/// `data` is not whole blocks, or `result` is not their length.
pub(crate) fn dequantize_q8_0_into(data: &[u8], result: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 2 + 32;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q8_0 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }
    let num_blocks = data.len() / BLOCK_BYTES;
    check_into_len("Q8_0", result.len(), num_blocks * BLOCK_SIZE)?;

    for (block, out) in data
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(result.as_chunks_mut::<BLOCK_SIZE>().0.iter_mut())
    {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let qs = &block[2..];
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! check_q80_isa {
                ($feat:tt) => {{
                    #[cfg(test)]
                    Q80_QUERIED_FEATURE.with(|f| f.set(Some($feat)));
                    crate::isa::cpu_feature!($feat)
                }};
            }
            if check_q80_isa!("avx2") {
                // SAFETY: AVX2 verified by runtime feature detection; qs == 32B and out == 32 f32s.
                unsafe { dequantize_q8_0_block_avx2(scale, qs, out) };
            } else {
                dequantize_q8_0_block_scalar(scale, qs, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        dequantize_q8_0_block_scalar(scale, qs, out);
    }

    Ok(())
}

#[inline]
fn dequantize_q8_0_block_scalar(scale: f32, qs: &[u8], out: &mut [f32; BLOCK_SIZE]) {
    #[cfg(all(test, target_arch = "x86_64"))]
    Q80_SCALAR_CALLS.with(|c| c.set(c.get() + 1));
    for (o, &byte) in out.iter_mut().zip(qs) {
        *o = scale * f32::from(i8::from_le_bytes([byte]));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support, `qs.len() >= 32`, and `out.len() == 32`.
unsafe fn dequantize_q8_0_block_avx2(scale: f32, qs: &[u8], out: &mut [f32; BLOCK_SIZE]) {
    use std::arch::x86_64::*;
    #[cfg(test)]
    Q80_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    let vs = _mm256_set1_ps(scale);
    let qptr = qs.as_ptr();
    let dst = out.as_mut_ptr();
    for g in 0..4 {
        let q8 = _mm_loadl_epi64(qptr.add(g * 8).cast());
        let q32 = _mm256_cvtepi8_epi32(q8);
        _mm256_storeu_ps(dst.add(g * 8), _mm256_mul_ps(vs, _mm256_cvtepi32_ps(q32)));
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    pub(crate) static Q80_AVX2_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q80_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q80_QUERIED_FEATURE: core::cell::Cell<Option<&'static str>> = const { core::cell::Cell::new(None) };
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "dequant_q80_avx2_tests.rs"]
mod avx2_q80_tests;

/// Convert IEEE 754 half-precision (f16) to single-precision (f32)
///
/// ONE PATH: Delegates to `trueno::f16_to_f32` (UCBD §4).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    trueno::f16_to_f32(h)
}

/// Dequantize `F16` format weights to `F32`
///
/// # Arguments
///
/// * `data` - Raw F16 data (2 bytes per value)
///
/// # Returns
///
/// Dequantized float32 values
///
/// # Errors
///
/// Returns error if data length is not a multiple of 2 bytes
pub fn dequantize_f16(data: &[u8]) -> Result<Vec<f32>> {
    if !data.len().is_multiple_of(2) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "F16 data length {} is not a multiple of 2 bytes",
                data.len()
            ),
        });
    }

    let num_values = data.len() / 2;
    let mut result = vec![0.0f32; num_values];
    dequantize_f16_with::<DefaultF16cOps>(data, &mut result);
    Ok(result)
}

trait F16cOps {
    fn has_f16c() -> bool;
    fn has_avx() -> bool;

    /// Convert 8 little-endian IEEE-754 half-precision floats at `src` into 8 `f32`s at `dst`.
    ///
    /// # Safety
    /// Caller guarantees `src` is readable for 16 bytes, `dst` is writable for 8 `f32`s,
    /// and any required target CPU features are available.
    unsafe fn cvt8(src: *const u8, dst: *mut f32);
}

#[cfg(target_arch = "x86_64")]
type DefaultF16cOps = HwF16c;

#[cfg(not(target_arch = "x86_64"))]
struct DefaultF16cOps;

#[cfg(not(target_arch = "x86_64"))]
impl F16cOps for DefaultF16cOps {
    #[inline]
    fn has_f16c() -> bool {
        false
    }
    #[inline]
    fn has_avx() -> bool {
        false
    }
    unsafe fn cvt8(_src: *const u8, _dst: *mut f32) {
        unreachable!("has_f16c/has_avx are false on non-x86_64");
    }
}

#[cfg(target_arch = "x86_64")]
struct HwF16c;

#[cfg(target_arch = "x86_64")]
macro_rules! check_f16c_isa {
    ($slot:expr, $feat:tt) => {{
        #[cfg(test)]
        F16_QUERIED_FEATURES.with(|f| {
            let mut cur = f.get();
            cur[$slot] = Some($feat);
            f.set(cur);
        });
        crate::isa::cpu_feature!($feat)
    }};
}

#[cfg(target_arch = "x86_64")]
impl F16cOps for HwF16c {
    #[inline]
    fn has_f16c() -> bool {
        check_f16c_isa!(0, "f16c")
    }

    #[inline]
    fn has_avx() -> bool {
        check_f16c_isa!(1, "avx")
    }

    #[inline]
    #[target_feature(enable = "f16c", enable = "avx")]
    #[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
    unsafe fn cvt8(src: *const u8, dst: *mut f32) {
        use std::arch::x86_64::*;
        let h8 = _mm_loadu_si128(src.cast());
        _mm256_storeu_ps(dst, _mm256_cvtph_ps(h8));
    }
}

#[inline]
fn dequantize_f16_with<B: F16cOps>(data: &[u8], out: &mut [f32]) {
    let has_f16c = B::has_f16c();
    let has_avx = B::has_avx();
    if has_f16c && has_avx {
        // SAFETY: Caller verified `has_f16c && has_avx` and `data.len() == 2 * out.len()`.
        unsafe { dequantize_f16_simd::<B>(data, out) };
        return;
    }
    dequantize_f16_scalar(data, out);
}

#[inline]
fn dequantize_f16_scalar(data: &[u8], out: &mut [f32]) {
    #[cfg(test)]
    F16_SCALAR_CALLS.with(|c| c.set(c.get() + 1));
    for (o, chunk) in out.iter_mut().zip(data.as_chunks::<2>().0) {
        *o = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
// SAFETY: Caller guarantees `B::cvt8` preconditions and `data.len() == 2 * out.len()`.
unsafe fn dequantize_f16_simd<B: F16cOps>(data: &[u8], out: &mut [f32]) {
    #[cfg(test)]
    F16_SIMD_CALLS.with(|c| c.set(c.get() + 1));

    let n = out.len();
    let mut i = 0usize;
    let src = data.as_ptr();
    let dst = out.as_mut_ptr();
    while i + 8 <= n {
        #[cfg(test)]
        F16_SIMD_VECS.with(|c| c.set(c.get() + 1));
        B::cvt8(src.add(i * 2), dst.add(i));
        i += 8;
    }
    for (o, chunk) in out[i..].iter_mut().zip(data[i * 2..].as_chunks::<2>().0) {
        *o = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static F16_SIMD_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static F16_SIMD_VECS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static F16_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static F16_QUERIED_FEATURES: core::cell::Cell<[Option<&'static str>; 2]> = const { core::cell::Cell::new([None, None]) };
}

#[cfg(test)]
#[path = "dequant_f16_avx_tests.rs"]
mod avx_f16_tests;

/// Dequantize `Q4_1` format weights
///
/// Q4_1 format: 2 bytes (f16 scale) + 2 bytes (f16 min) + 16 bytes (quants) = 20 bytes
/// GGUF/candle layout:
/// - Positions 0-15: low nibbles of bytes 0-15
/// - Positions 16-31: high nibbles of bytes 0-15
pub fn dequantize_q4_1(data: &[u8]) -> Result<Vec<f32>> {
    const BLOCK_BYTES: usize = 20;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q4_1 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }

    Ok(dequantize_blocks(data, q4_1_block))
}

/// Decode one `Q4_1` block. Candle layout (same as Q4_0): the low nibbles of the 16
/// quant bytes are values 0-15, the high nibbles values 16-31.
#[inline]
pub(crate) fn q4_1_block(block: &[u8; 20], out: &mut [f32; BLOCK_SIZE]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let (low, high) = out.split_at_mut(16);
    for ((l, h), &byte) in low.iter_mut().zip(high).zip(&block[4..]) {
        *l = d * f32::from(byte & 0x0F) + min;
        *h = d * f32::from(byte >> 4) + min;
    }
}

/// Dequantize `Q5_0` format weights
///
/// Q5_0 format: 2 bytes (f16 scale) + 4 bytes (high bits) + 16 bytes (quants) = 22 bytes
/// GGUF/candle layout:
/// - Positions 0-15: low nibbles + high bits from qh
/// - Positions 16-31: high nibbles + high bits from qh
pub fn dequantize_q5_0(data: &[u8]) -> Result<Vec<f32>> {
    const BLOCK_BYTES: usize = 22;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q5_0 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }

    Ok(dequantize_blocks(data, q5_0_block))
}

/// Decode one `Q5_0` block.
#[inline]
pub(crate) fn q5_0_block(block: &[u8; 22], out: &mut [f32; BLOCK_SIZE]) {
    let [d0, d1, h0, h1, h2, h3, nibbles @ ..] = block;
    let d = f16_to_f32(u16::from_le_bytes([*d0, *d1]));
    let high = [*h0, *h1, *h2, *h3];
    #[cfg(target_arch = "x86_64")]
    if crate::isa::cpu_feature!("avx2") {
        // SAFETY: AVX2 verified by runtime feature detection.
        unsafe { q5_0_values_avx2(d, high, nibbles, out) };
        return;
    }
    let codes = q5_codes(high, nibbles);
    for (o, q) in out.iter_mut().zip(codes) {
        *o = d * f32::from(i16::from(q) - 16);
    }
}

/// The 32 five-bit codes of a `Q5_0`/`Q5_1` block: the low four bits are the nibbles in
/// candle layout (low nibbles first, then high nibbles), the fifth bit comes from `high`,
/// one bit per value, little-endian.
#[inline]
fn q5_codes(high: [u8; 4], nibbles: &[u8; 16]) -> [u8; BLOCK_SIZE] {
    let mut codes = [0u8; BLOCK_SIZE];
    for i in 0..16 {
        codes[i] = nibbles[i] & 0x0F;
        codes[i + 16] = nibbles[i] >> 4;
    }
    for i in 0..BLOCK_SIZE {
        let bit = 1u8 << (i % 8);
        codes[i] |= if high[i / 8] & bit == 0 { 0 } else { 0x10 };
    }
    codes
}

/// Dequantize `Q5_1` format weights
///
/// Q5_1 format: 2 bytes (f16 scale) + 2 bytes (f16 min) + 4 bytes (high bits) + 16 bytes (quants) = 24 bytes
/// GGUF/candle layout:
/// - Positions 0-15: low nibbles + high bits from qh
/// - Positions 16-31: high nibbles + high bits from qh
pub fn dequantize_q5_1(data: &[u8]) -> Result<Vec<f32>> {
    const BLOCK_BYTES: usize = 24;

    if !data.len().is_multiple_of(BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q5_1 data length {} is not a multiple of block size {}",
                data.len(),
                BLOCK_BYTES
            ),
        });
    }

    Ok(dequantize_blocks(data, q5_1_block))
}

/// Decode one `Q5_1` block.
#[inline]
pub(crate) fn q5_1_block(block: &[u8; 24], out: &mut [f32; BLOCK_SIZE]) {
    let [d0, d1, m0, m1, h0, h1, h2, h3, nibbles @ ..] = block;
    let d = f16_to_f32(u16::from_le_bytes([*d0, *d1]));
    let min = f16_to_f32(u16::from_le_bytes([*m0, *m1]));
    let high = [*h0, *h1, *h2, *h3];
    #[cfg(target_arch = "x86_64")]
    if crate::isa::cpu_feature!("avx2") {
        // SAFETY: AVX2 verified by runtime feature detection.
        unsafe { q5_1_values_avx2(d, min, high, nibbles, out) };
        return;
    }
    let codes = q5_codes(high, nibbles);
    for (o, q) in out.iter_mut().zip(codes) {
        *o = d * f32::from(q) + min;
    }
}

/// [`q5_codes`] in one vector, one byte per code.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support.
unsafe fn q5_codes_avx2(high: [u8; 4], nibbles: &[u8; 16]) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let pairs = _mm_loadu_si128(nibbles.as_ptr().cast());
    let four_bits = _mm_set1_epi8(0x0F);
    let first = _mm_and_si128(pairs, four_bits);
    let second = _mm_and_si128(_mm_srli_epi16::<4>(pairs), four_bits);
    // Byte k holds `high[k / 8]`; keep its bit k % 8.
    let high = _mm256_shuffle_epi8(
        _mm256_set1_epi32(i32::from_le_bytes(high)),
        _mm256_setr_epi64x(
            0,
            0x0101_0101_0101_0101,
            0x0202_0202_0202_0202,
            0x0303_0303_0303_0303,
        ),
    );
    let bit = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
    let set = _mm256_cmpeq_epi8(_mm256_and_si256(high, bit), bit);
    _mm256_or_si256(
        _mm256_set_m128i(second, first),
        _mm256_and_si256(set, _mm256_set1_epi8(0x10)),
    )
}

/// The eight signed bytes of `q` from byte `8 * g` on, as f32.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support.
unsafe fn eight_i8_to_f32_avx2(
    q: std::arch::x86_64::__m256i,
    g: usize,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let half = if g < 2 {
        _mm256_castsi256_si128(q)
    } else {
        _mm256_extracti128_si256::<1>(q)
    };
    let eight = if g % 2 == 0 {
        half
    } else {
        _mm_srli_si128::<8>(half)
    };
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eight))
}

/// `d * (code - 16)` for each code: the values of the scalar loop in [`q5_0_block`].
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support.
unsafe fn q5_0_values_avx2(d: f32, high: [u8; 4], nibbles: &[u8; 16], out: &mut [f32; BLOCK_SIZE]) {
    use std::arch::x86_64::*;
    let q = _mm256_sub_epi8(q5_codes_avx2(high, nibbles), _mm256_set1_epi8(16));
    let d = _mm256_set1_ps(d);
    for (g, eight) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let values = _mm256_mul_ps(d, eight_i8_to_f32_avx2(q, g));
        _mm256_storeu_ps(eight.as_mut_ptr(), values);
    }
}

/// `d * code + min` for each code, rounded twice like the scalar loop in [`q5_1_block`].
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support.
unsafe fn q5_1_values_avx2(
    d: f32,
    min: f32,
    high: [u8; 4],
    nibbles: &[u8; 16],
    out: &mut [f32; BLOCK_SIZE],
) {
    use std::arch::x86_64::*;
    let q = q5_codes_avx2(high, nibbles);
    let (d, min) = (_mm256_set1_ps(d), _mm256_set1_ps(min));
    for (g, eight) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let values = _mm256_add_ps(_mm256_mul_ps(d, eight_i8_to_f32_avx2(q, g)), min);
        _mm256_storeu_ps(eight.as_mut_ptr(), values);
    }
}

#[cfg(test)]
#[path = "dequant_q5_tests.rs"]
mod q5_tests;

/// Decode every whole `B`-byte block of `data`, `N` values each, in order.
fn dequantize_blocks<const B: usize, const N: usize>(
    data: &[u8],
    decode: impl Fn(&[u8; B], &mut [f32; N]),
) -> Vec<f32> {
    let blocks = data.as_chunks::<B>().0;
    let mut result = vec![0.0f32; blocks.len() * N];
    for (block, out) in blocks.iter().zip(result.as_chunks_mut::<N>().0) {
        decode(block, out);
    }
    result
}

include!("dequant_q4k.rs");
include!("dequant_f16.rs");
