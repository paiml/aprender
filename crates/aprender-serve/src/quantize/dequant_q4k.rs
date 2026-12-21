/// Dequantize `Q4_K` format weights
pub fn dequantize_q4_k(data: &[u8]) -> Result<Vec<f32>> {
    let mut result = vec![0.0f32; data.len() / 144 * QK_K];
    dequantize_q4_k_into(data, &mut result)?;
    Ok(result)
}

/// [`dequantize_q4_k`] into `result`, which holds exactly the tensor's values.
///
/// # Errors
/// `data` is not whole super-blocks, or `result` is not their length.
pub(crate) fn dequantize_q4_k_into(data: &[u8], result: &mut [f32]) -> Result<()> {
    const SUPER_BLOCK_BYTES: usize = 144;

    if !data.len().is_multiple_of(SUPER_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q4_K data length {} is not a multiple of super-block size {}",
                data.len(),
                SUPER_BLOCK_BYTES
            ),
        });
    }

    let num_super_blocks = data.len() / SUPER_BLOCK_BYTES;
    check_into_len("Q4_K", result.len(), num_super_blocks * QK_K)?;

    for (sb, out) in data
        .as_chunks::<SUPER_BLOCK_BYTES>()
        .0
        .iter()
        .zip(result.as_chunks_mut::<QK_K>().0.iter_mut())
    {
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! check_q4k_isa {
                ($feat:tt) => {{
                    #[cfg(test)]
                    Q4K_QUERIED_FEATURE.with(|f| f.set(Some($feat)));
                    crate::isa::cpu_feature!($feat)
                }};
            }
            if check_q4k_isa!("avx2") {
                // SAFETY: AVX2 verified by runtime feature detection; sb == 144B, out == 256 f32s.
                unsafe { dequantize_q4_k_block_avx2(sb, out) };
            } else {
                dequantize_q4_k_block_scalar(sb, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        dequantize_q4_k_block_scalar(sb, out);
    }

    Ok(())
}

#[inline]
fn dequantize_q4_k_block_scalar(sb: &[u8; 144], out: &mut [f32; QK_K]) {
    #[cfg(all(test, target_arch = "x86_64"))]
    Q4K_SCALAR_CALLS.with(|c| c.set(c.get() + 1));

    let d = read_f16(&sb[0..2]);
    let dmin = read_f16(&sb[2..4]);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&sb[4..16]);
    let qs = &sb[16..144];

    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1) = extract_scale_min(&scales, chunk * 2);
        let (d1, dm1) = (d * sc1, dmin * m1);
        let (sc2, m2) = extract_scale_min(&scales, chunk * 2 + 1);
        let (d2, dm2) = (d * sc2, dmin * m2);
        let base = chunk * 64;
        for (i, &byte) in q.iter().enumerate() {
            out[base + i] = d1 * f32::from(byte & 0xF) - dm1;
            out[base + 32 + i] = d2 * f32::from(byte >> 4) - dm2;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
// SAFETY: Caller guarantees AVX2 support; `sb` is 144 bytes and `out` is 256 f32s.
unsafe fn dequantize_q4_k_block_avx2(sb: &[u8; 144], out: &mut [f32; QK_K]) {
    use std::arch::x86_64::*;
    #[cfg(test)]
    Q4K_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    let d = read_f16(&sb[0..2]);
    let dmin = read_f16(&sb[2..4]);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&sb[4..16]);
    let qptr = sb.as_ptr().add(16);
    let dst = out.as_mut_ptr();
    let m0f = _mm_set1_epi8(0x0F);

    for chunk in 0..4 {
        let (sc1, m1) = extract_scale_min(&scales, chunk * 2);
        let (vd1, vdm1) = (_mm256_set1_ps(d * sc1), _mm256_set1_ps(dmin * m1));
        let (sc2, m2) = extract_scale_min(&scales, chunk * 2 + 1);
        let (vd2, vdm2) = (_mm256_set1_ps(d * sc2), _mm256_set1_ps(dmin * m2));
        let base = dst.add(chunk * 64);
        for half in 0..2 {
            let raw = _mm_loadu_si128(qptr.add(chunk * 32 + half * 16).cast());
            let lo = _mm_and_si128(raw, m0f);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), m0f);
            let lo0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
            let lo1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)));
            let hi0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
            let hi1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)));
            let off = half * 16;
            _mm256_storeu_ps(base.add(off), _mm256_sub_ps(_mm256_mul_ps(vd1, lo0), vdm1));
            _mm256_storeu_ps(
                base.add(off + 8),
                _mm256_sub_ps(_mm256_mul_ps(vd1, lo1), vdm1),
            );
            _mm256_storeu_ps(
                base.add(32 + off),
                _mm256_sub_ps(_mm256_mul_ps(vd2, hi0), vdm2),
            );
            _mm256_storeu_ps(
                base.add(40 + off),
                _mm256_sub_ps(_mm256_mul_ps(vd2, hi1), vdm2),
            );
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    pub(crate) static Q4K_AVX2_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q4K_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q4K_QUERIED_FEATURE: core::cell::Cell<Option<&'static str>> = const { core::cell::Cell::new(None) };
}

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "dequant_q4k_avx2_tests.rs"]
mod avx2_q4k_tests;

/// Dequantize `Q5_K` format weights
///
/// One super-block is ggml's `block_q5_K`, 176 bytes for 256 values; [`for_each_q5k_value`]
/// documents the layout.
pub fn dequantize_q5_k(data: &[u8]) -> Result<Vec<f32>> {
    const SUPER_BLOCK_BYTES: usize = 176;

    if !data.len().is_multiple_of(SUPER_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q5_K data length {} is not a multiple of super-block size {}",
                data.len(),
                SUPER_BLOCK_BYTES
            ),
        });
    }

    let mut result = vec![0.0f32; data.len() / SUPER_BLOCK_BYTES * QK_K];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = {
        macro_rules! check_q5k_dequant_isa {
            ($feat:tt) => {{
                #[cfg(test)]
                Q5K_DEQ_QUERIED_FEATURE.with(|f| f.set(Some($feat)));
                crate::isa::cpu_feature!($feat)
            }};
        }
        check_q5k_dequant_isa!("avx2")
    };
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    for (sb, out) in data
        .as_chunks::<SUPER_BLOCK_BYTES>()
        .0
        .iter()
        .zip(result.as_chunks_mut::<QK_K>().0.iter_mut())
    {
        dequantize_q5_k_block_dispatch_with::<DefaultQ5kOps>(sb, out, use_avx2);
    }

    Ok(result)
}

trait Q5kOps {
    /// Dequantize 16 low-nibble + 16 high-nibble `Q5_K` values into `dst[0..16]` and `dst[32..48]`.
    ///
    /// # Safety
    /// Caller guarantees `ql16`/`qh16` are readable for 16 bytes, `dst[0..16]` and `dst[32..48]`
    /// are writable, and required target CPU features are available.
    unsafe fn dequant_half16(
        dst: *mut f32,
        ql16: *const u8,
        qh16: *const u8,
        masks: [u8; 2],
        scales: [f32; 4],
    );
}

#[cfg(target_arch = "x86_64")]
type DefaultQ5kOps = HwQ5kAvx2;

#[cfg(not(target_arch = "x86_64"))]
struct DefaultQ5kOps;

#[cfg(not(target_arch = "x86_64"))]
impl Q5kOps for DefaultQ5kOps {
    unsafe fn dequant_half16(
        _dst: *mut f32,
        _ql16: *const u8,
        _qh16: *const u8,
        _masks: [u8; 2],
        _scales: [f32; 4],
    ) {
        unreachable!("use_avx2 is always false on non-x86_64");
    }
}

#[cfg(target_arch = "x86_64")]
struct HwQ5kAvx2;

#[cfg(target_arch = "x86_64")]
impl Q5kOps for HwQ5kAvx2 {
    #[inline]
    #[target_feature(enable = "avx2")]
    #[allow(unsafe_op_in_unsafe_fn, clippy::wildcard_imports)]
    unsafe fn dequant_half16(
        dst: *mut f32,
        ql16: *const u8,
        qh16: *const u8,
        masks: [u8; 2],
        scales: [f32; 4],
    ) {
        use std::arch::x86_64::*;
        let ql = _mm_loadu_si128(ql16.cast());
        let qh = _mm_loadu_si128(qh16.cast());
        let mask_0f = _mm_set1_epi8(0x0F);
        let bit16 = _mm_set1_epi8(16);
        let zero = _mm_setzero_si128();
        let hi_lo = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(qh, _mm_set1_epi8(masks[0] as i8)), zero),
            bit16,
        );
        let hi_hi = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(qh, _mm_set1_epi8(masks[1] as i8)), zero),
            bit16,
        );
        let q_lo = _mm_or_si128(_mm_and_si128(ql, mask_0f), hi_lo);
        let q_hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql, 4), mask_0f), hi_hi);
        let (vd1, vm1, vd2, vm2) = (
            _mm256_set1_ps(scales[0]),
            _mm256_set1_ps(scales[1]),
            _mm256_set1_ps(scales[2]),
            _mm256_set1_ps(scales[3]),
        );
        let q_lo_0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_lo));
        let q_lo_1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo, 8)));
        let q_hi_0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_hi));
        let q_hi_1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi, 8)));
        _mm256_storeu_ps(dst, _mm256_sub_ps(_mm256_mul_ps(vd1, q_lo_0), vm1));
        _mm256_storeu_ps(dst.add(8), _mm256_sub_ps(_mm256_mul_ps(vd1, q_lo_1), vm1));
        _mm256_storeu_ps(dst.add(32), _mm256_sub_ps(_mm256_mul_ps(vd2, q_hi_0), vm2));
        _mm256_storeu_ps(dst.add(40), _mm256_sub_ps(_mm256_mul_ps(vd2, q_hi_1), vm2));
    }
}

#[inline]
fn dequantize_q5_k_block_dispatch_with<B: Q5kOps>(
    sb: &[u8; 176],
    out: &mut [f32; QK_K],
    has_avx2: bool,
) {
    if has_avx2 {
        // SAFETY: Caller verified `has_avx2`; `sb` is 176 bytes and `out` is 256 f32s.
        unsafe { dequantize_q5_k_block_simd::<B>(sb, out) };
        return;
    }
    dequantize_q5_k_block_scalar(sb, out);
}

#[inline]
fn dequantize_q5_k_block_scalar(sb: &[u8; 176], out: &mut [f32; QK_K]) {
    #[cfg(test)]
    Q5K_DEQ_SCALAR_CALLS.with(|c| c.set(c.get() + 1));
    for_each_q5k_value(sb, |i, v| out[i] = v);
}

#[inline]
#[allow(unsafe_op_in_unsafe_fn)]
// SAFETY: Caller guarantees `B::dequant_half16` preconditions; `sb` is 176 bytes, `out` is 256 f32s.
unsafe fn dequantize_q5_k_block_simd<B: Q5kOps>(sb: &[u8; 176], out: &mut [f32; QK_K]) {
    #[cfg(test)]
    Q5K_DEQ_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    let d = read_f16(&sb[0..2]);
    let dmin = read_f16(&sb[2..4]);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&sb[4..16]);
    let qh = &sb[16..48];
    let qs = &sb[48..176];
    let dst = out.as_mut_ptr();

    for chunk in 0..4usize {
        let is = chunk * 2;
        let (sc1, m1) = extract_scale_min(&scales, is);
        let (sc2, m2) = extract_scale_min(&scales, is + 1);
        let sc = [d * sc1, dmin * m1, d * sc2, dmin * m2];
        let masks = [1u8 << is, 1u8 << (is + 1)];
        let base_out = chunk * 64;
        let base_qs = chunk * 32;
        for half in 0..2usize {
            let off = half * 16;
            B::dequant_half16(
                dst.add(base_out + off),
                qs.as_ptr().add(base_qs + off),
                qh.as_ptr().add(off),
                masks,
                sc,
            );
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static Q5K_DEQ_AVX2_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q5K_DEQ_SCALAR_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static Q5K_DEQ_QUERIED_FEATURE: core::cell::Cell<Option<&'static str>> = const { core::cell::Cell::new(None) };
}

#[cfg(test)]
#[path = "dequant_q5k_avx2_tests.rs"]
mod avx2_q5k_tests;

/// Walk one `Q5_K` super-block in the order of ggml's `dequantize_row_q5_K`, calling
/// `emit(i, value)` for every `i` in `0..256`.
///
/// The block is `d` and `dmin` (f16), 12 bytes of 6-bit scales and mins, `qh[32]`, then
/// `qs[128]`. Sub-blocks `2c` and `2c + 1` share the 32 bytes `qs[32c..32c + 32]`: the even
/// sub-block is their LOW nibbles, the odd one their HIGH nibbles. The fifth bit of value `l`
/// of sub-block `s` is bit `s` of `qh[l]`.
///
/// `dequantize_q5_k` and `fused_q5k_dot` both read blocks through this function. Before
/// PMAT-1101 each carried its own copy of an invented layout (the two nibbles of one byte as
/// neighbouring values, the fifth bit from `qh[4s + l/8]`), and because every test compared
/// one copy against the other, nothing noticed that neither matched ggml. FALSIFY-QDOT-007
/// pins this function to values produced by gguf-py, llama.cpp's own reader.
pub(crate) fn for_each_q5k_value(sb: &[u8], mut emit: impl FnMut(usize, f32)) {
    let d = read_f16(&sb[0..2]);
    let dmin = read_f16(&sb[2..4]);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&sb[4..16]);
    let qh = &sb[16..48];
    let qs = &sb[48..176];

    for sub in 0..8 {
        let (scale, min) = extract_scale_min(&scales, sub);
        let (d_scale, d_min) = (d * scale, dmin * min);
        let ql = &qs[(sub / 2) * 32..(sub / 2) * 32 + 32];
        let shift = 4 * (sub % 2);
        for (l, (&q, &h)) in ql.iter().zip(qh).enumerate() {
            let q5 = ((q >> shift) & 0x0F) | (((h >> sub) & 1) << 4);
            emit(sub * 32 + l, d_scale * f32::from(q5) - d_min);
        }
    }
}

/// Dequantize `Q6_K` format weights
pub fn dequantize_q6_k(data: &[u8]) -> Result<Vec<f32>> {
    let mut result = vec![0.0f32; data.len() / 210 * QK_K];
    dequantize_q6_k_into(data, &mut result)?;
    Ok(result)
}

/// [`dequantize_q6_k`] into `result`, which holds exactly the tensor's values.
///
/// # Errors
/// `data` is not whole super-blocks, or `result` is not their length.
pub(crate) fn dequantize_q6_k_into(data: &[u8], result: &mut [f32]) -> Result<()> {
    const SUPER_BLOCK_BYTES: usize = 210;

    if !data.len().is_multiple_of(SUPER_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q6_K data length {} is not a multiple of super-block size {}",
                data.len(),
                SUPER_BLOCK_BYTES
            ),
        });
    }

    let num_super_blocks = data.len() / SUPER_BLOCK_BYTES;
    check_into_len("Q6_K", result.len(), num_super_blocks * QK_K)?;

    for sb_idx in 0..num_super_blocks {
        let sb_start = sb_idx * SUPER_BLOCK_BYTES;
        let out_start = sb_idx * QK_K;

        let ql = &data[sb_start..sb_start + 128];
        let qh = &data[sb_start + 128..sb_start + 192];

        let mut scales = [0i8; 16];
        for (i, scale) in scales.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_wrap)]
            {
                *scale = data[sb_start + 192 + i] as i8;
            }
        }

        let d = read_f16(&data[sb_start + 208..sb_start + 210]);

        for n in (0..QK_K).step_by(128) {
            let idx = n / 128;
            let sc = &scales[8 * idx..];
            let ql_slice = &ql[64 * idx..];
            let qh_slice = &qh[32 * idx..];

            for l in 0..32 {
                let is = l / 16;

                let q1 = ((ql_slice[l] & 0xF) | ((qh_slice[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_slice[l + 32] & 0xF) | (((qh_slice[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_slice[l] >> 4) | (((qh_slice[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_slice[l + 32] >> 4) | (((qh_slice[l] >> 6) & 3) << 4)) as i32 - 32;

                result[out_start + n + l] = d * (sc[is] as f32) * (q1 as f32);
                result[out_start + n + l + 32] = d * (sc[is + 2] as f32) * (q2 as f32);
                result[out_start + n + l + 64] = d * (sc[is + 4] as f32) * (q3 as f32);
                result[out_start + n + l + 96] = d * (sc[is + 6] as f32) * (q4 as f32);
            }
        }
    }

    Ok(())
}

/// Dequantize `Q2_K` format weights
pub fn dequantize_q2_k(data: &[u8]) -> Result<Vec<f32>> {
    const SUPER_BLOCK_BYTES: usize = 84;

    if !data.len().is_multiple_of(SUPER_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q2_K data length {} is not a multiple of super-block size {}",
                data.len(),
                SUPER_BLOCK_BYTES
            ),
        });
    }

    let num_super_blocks = data.len() / SUPER_BLOCK_BYTES;
    let mut result = vec![0.0f32; num_super_blocks * QK_K];

    for sb_idx in 0..num_super_blocks {
        let sb_start = sb_idx * SUPER_BLOCK_BYTES;
        let out_start = sb_idx * QK_K;

        let scales_data = &data[sb_start..sb_start + 16];
        let qs = &data[sb_start + 16..sb_start + 80];

        let d = read_f16(&data[sb_start + 80..sb_start + 82]);
        let dmin = read_f16(&data[sb_start + 82..sb_start + 84]);

        // ggml `dequantize_row_q2_K` ordering (matches candle BlockQ2K::to_float
        // and the aprender-core format-path fix): two groups of 128 over a
        // 32-byte qs window; 4 sub-iters at shift 0/2/4/6; two scale bytes per
        // sub-iter (low/high 16 of the window). The prior "16 sub-blocks reading
        // qs[j*4]" scheme applied the wrong scale to the wrong 2-bit lanes →
        // corrupt weights → broken Q2_K inference.
        let mut oi = out_start;
        let mut is = 0usize;
        for group in 0..2 {
            let chunk = &qs[group * 32..group * 32 + 32];
            let mut shift = 0u8;
            for _ in 0..4 {
                let sc = scales_data[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                for &q in &chunk[0..16] {
                    result[oi] = dl * f32::from((q >> shift) & 0x03) - ml;
                    oi += 1;
                }
                let sc = scales_data[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                for &q in &chunk[16..32] {
                    result[oi] = dl * f32::from((q >> shift) & 0x03) - ml;
                    oi += 1;
                }
                shift += 2;
            }
        }
    }

    Ok(result)
}

/// Dequantize `Q3_K` format weights (GGML type 11).
///
/// Q3_K super-block = 110 bytes encoding 256 values:
/// `hmask[32]` (high bit per weight) · `qs[64]` (low 2 bits per weight) ·
/// `scales[12]` (16 packed 6-bit scales) · `d` (f16 super-block scale).
///
/// Each 3-bit quant `q ∈ [0, 7]` is recentered to `[-4, 3]`: the low 2 bits
/// come from `qs >> shift`, the high bit from `hmask`; when the high bit is
/// clear the value is `low - 4`, when set it is `low`. Per 16-element group
/// `y = d * (scale - 32) * (recentered_q)`.
///
/// Ported from the canonical ggml `dequantize_row_q3_K`, verified element-for-
/// element against `candle-core`'s `BlockQ3K::to_float`. Scales are unpacked
/// via `to_le_bytes` rather than a raw-pointer reinterpret (the workspace
/// forbids `unsafe`). Contract: `contracts/q3k-dequant-v1.yaml`.
pub fn dequantize_q3_k(data: &[u8]) -> Result<Vec<f32>> {
    const SUPER_BLOCK_BYTES: usize = 110;
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    if !data.len().is_multiple_of(SUPER_BLOCK_BYTES) {
        return Err(RealizarError::InvalidShape {
            reason: format!(
                "Q3_K data length {} is not a multiple of super-block size {}",
                data.len(),
                SUPER_BLOCK_BYTES
            ),
        });
    }

    let num_super_blocks = data.len() / SUPER_BLOCK_BYTES;
    let mut result = vec![0.0f32; num_super_blocks * QK_K];

    for sb_idx in 0..num_super_blocks {
        let sb_start = sb_idx * SUPER_BLOCK_BYTES;
        let out_start = sb_idx * QK_K;

        let hmask = &data[sb_start..sb_start + 32];
        let qs = &data[sb_start + 32..sb_start + 96];
        let scales_raw = &data[sb_start + 96..sb_start + 108];
        let d_all = read_f16(&data[sb_start + 108..sb_start + 110]);

        // Reconstruct the 16 six-bit scales from the packed 12 bytes via the
        // ggml aux[] manipulation. aux[3] starts at 0; the four words then
        // hold 16 little-endian 6-bit values.
        let mut aux = [
            u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]),
            u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]),
            u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]),
            0u32,
        ];
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

        let mut scales = [0i8; 16];
        for (w, word) in aux.iter().enumerate() {
            let bytes = word.to_le_bytes();
            for (k, &b) in bytes.iter().enumerate() {
                #[allow(clippy::cast_possible_wrap)]
                {
                    scales[w * 4 + k] = b as i8;
                }
            }
        }

        // Two 128-element halves; qs advances 32 bytes per half. Within a half,
        // four 32-element shift-blocks (shift = 0,2,4,6) each advance the
        // hmask bit `m`; each 32-block carries two 16-element scale groups.
        let mut m: u32 = 1;
        let mut is = 0usize;
        for half in 0..2 {
            let qs_half = &qs[half * 32..half * 32 + 32];
            let out_half = out_start + half * 128;
            let mut shift: u32 = 0;
            for blk in 0..4 {
                let out_blk = out_half + blk * 32;
                for scale_index in 0..2 {
                    let dl = d_all * (f32::from(scales[is]) - 32.0);
                    let out_grp = out_blk + scale_index * 16;
                    for i in 0..16 {
                        let idx = i + 16 * scale_index;
                        #[allow(clippy::cast_possible_wrap)]
                        let low = ((qs_half[idx] >> shift) & 3) as i8;
                        let high = if u32::from(hmask[idx]) & m == 0 {
                            4i8
                        } else {
                            0i8
                        };
                        result[out_grp + i] = dl * f32::from(low - high);
                    }
                    is += 1;
                }
                shift += 2;
                m <<= 1;
            }
        }
    }

    Ok(result)
}

/// Helper: Read f16 from bytes and convert to f32
#[inline]
pub(crate) fn read_f16(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    half::f16::from_bits(bits).to_f32()
}

/// Refuse an `_into` output that is not exactly the tensor's length.
fn check_into_len(kind: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(RealizarError::InvalidShape {
            reason: format!("{kind} dequant into {got} values, the data holds {want}"),
        })
    }
}
