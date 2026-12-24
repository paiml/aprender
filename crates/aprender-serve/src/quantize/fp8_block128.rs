//! #9389 (Gap 3a-1): 1x128 act + 128x128 weight dynamic FP8 E4M3FN block-scale quantizer & GEMM.
/// Block dimension for dynamic FP8 scaling (1x128 activations, 128x128 weights).
pub const FP8_BLOCK_SIZE: usize = 128;
/// Maximum finite magnitude representable in IEEE-like FP8 E4M3FN (`0x7E`).
pub const FP8_E4M3_MAX: f32 = 448.0;
/// Quantized FP8 E4M3FN byte buffer paired with per-block F32 scales.
pub type Fp8Blocks = (Vec<u8>, Vec<f32>);
/// Borrowed FP8 E4M3FN byte slice paired with per-block F32 scale slice.
pub type Fp8Slice<'a> = (&'a [u8], &'a [f32]);

/// Parse opt-in `FP8_BLOCK128` flag (`"1"` enables; default off).
pub fn fp8_block128_enabled_from(v: Option<&str>) -> bool {
    v == Some("1")
}
/// Check whether `FP8_BLOCK128=1` opt-in dispatch is active in the environment.
pub fn fp8_block128_enabled() -> bool {
    fp8_block128_enabled_from(std::env::var("FP8_BLOCK128").ok().as_deref())
}

/// Encode `f32` to FP8 E4M3FN (round-to-nearest-even, subnormals kept, non-finite -> `0x7F` NaN).
pub fn encode_e4m3fn(v: f32) -> u8 {
    if !v.is_finite() {
        return 0x7F;
    }
    let s = u8::from(v.is_sign_negative()) << 7;
    let a = v.abs().min(FP8_E4M3_MAX);
    if a < 0.015625 {
        let q = (a * 512.0).round_ties_even() as u8;
        return if q == 0 { 0 } else { s | q };
    }
    let b = a.to_bits();
    let (e, m0, r) = (((b >> 23) & 0xFF) as i32 - 120, (b >> 20) & 7, b & 0xF_FFFF);
    let m = m0 + u32::from(r > 0x8_0000 || (r == 0x8_0000 && (m0 & 1) == 1));
    s | ((((e as u32 + u32::from(m == 8)) << 3) | (m & 7)).min(0x7E) as u8)
}

/// Decode an FP8 E4M3FN byte (`0x7F`/`0xFF` -> `f32::NAN`, subnormals `m * 2^-9`).
pub fn decode_e4m3fn(b: u8) -> f32 {
    let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0 };
    match ((b >> 3) & 0xF, b & 7) {
        (15, 7) => f32::NAN,
        (0, m) => s * (m as f32) * (1.0 / 512.0),
        (e, m) => s * (1.0 + m as f32 * 0.125) * 2.0f32.powi(e as i32 - 7),
    }
}

fn validate_block_scales(amax: &[f32], expected: usize) -> Result<Vec<f32>, String> {
    if amax.len() != expected {
        return Err(format!("fp8_block128: bad amax len={}", amax.len()));
    }
    amax.iter()
        .enumerate()
        .map(|(bi, &a)| {
            if !(a.is_finite() && a >= 0.0) {
                return Err(format!("fp8_block128: invalid amax at {bi}"));
            }
            if a == 0.0 {
                return Ok(0.0);
            }
            let scale = a / FP8_E4M3_MAX;
            if !scale.is_normal() {
                return Err(format!(
                    "fp8_block128: amax yields non-normal scale at {bi}"
                ));
            }
            Ok(scale)
        })
        .collect()
}

/// Quantize a `[rows, cols]` F32 matrix into `[rb, cb]` E4M3FN blocks using precomputed block
/// absmax values (e.g. from GPU group-absmax). Fails closed on non-finite, negative, or
/// under-reported block absmax values, and on a positive block absmax whose scale
/// `amax / 448` is zero or subnormal (`!scale.is_normal()`, preventing both zero-encoding
/// underflow and subnormal-scale precision loss / saturation clipping near `1e-42`).
/// An `amax` of exactly `0.0` keeps scale `0.0` and zero bytes.
pub fn quantize_with_absmax(
    src: &[f32],
    amax: &[f32],
    d: [usize; 2],
    b: [usize; 2],
) -> Result<Fp8Blocks, String> {
    let ([rows, cols], [rb, cb]) = (d, b);
    if rows.checked_mul(cols) != Some(src.len()) || rb == 0 || cb == 0 {
        return Err(format!("fp8_block128: bad shape len={}", src.len()));
    }
    let (nr, nc) = (rows.div_ceil(rb), cols.div_ceil(cb));
    let sc = validate_block_scales(amax, nr * nc)?;
    let mut q = vec![0u8; rows * cols];
    for (i, &x) in src.iter().enumerate() {
        let bi = ((i / cols) / rb) * nc + (i % cols) / cb;
        if !x.is_finite() || x.abs() > amax[bi] {
            return Err(format!("fp8_block128: invalid input at {i}"));
        }
        q[i] = if sc[bi] > 0.0 {
            encode_e4m3fn(x / sc[bi])
        } else {
            0
        };
    }
    Ok((q, sc))
}

/// Quantize a `[rows, cols]` F32 matrix into `[rb, cb]` E4M3FN blocks; fails closed on
/// non-finite inputs or a positive block absmax whose `amax / 448` scale is not normal.
pub fn quantize_blocks(src: &[f32], d: [usize; 2], b: [usize; 2]) -> Result<Fp8Blocks, String> {
    let ([rows, cols], [rb, cb]) = (d, b);
    if rows.checked_mul(cols) != Some(src.len()) || rb == 0 || cb == 0 {
        return Err(format!("fp8_block128: bad shape len={}", src.len()));
    }
    let (nr, nc) = (rows.div_ceil(rb), cols.div_ceil(cb));
    let mut amax = vec![0.0f32; nr * nc];
    for (i, &x) in src.iter().enumerate() {
        if !x.is_finite() {
            return Err(format!("fp8_block128: non-finite input at {i}"));
        }
        let bi = ((i / cols) / rb) * nc + (i % cols) / cb;
        amax[bi] = amax[bi].max(x.abs());
    }
    quantize_with_absmax(src, &amax, d, b)
}

/// Reference K-block-scaled FP8 GEMM for `1x128` activations and `128x128` weights.
pub fn block128_fp8_gemm(a: Fp8Slice<'_>, w: Fp8Slice<'_>, d: [usize; 3]) -> Vec<f32> {
    let ([m, n, k], b, kb) = (d, FP8_BLOCK_SIZE, d[2].div_ceil(FP8_BLOCK_SIZE));
    let mut out = vec![0.0f32; m * n];
    for (idx, dst) in out.iter_mut().enumerate() {
        let (r, c) = (idx / n, idx % n);
        for bk in 0..kb {
            let sc = a.1[r * kb + bk] * w.1[(c / b) * kb + bk];
            if sc != 0.0 {
                let dot: f32 = (bk * b..(bk * b + b).min(k))
                    .map(|j| decode_e4m3fn(a.0[r * k + j]) * decode_e4m3fn(w.0[c * k + j]))
                    .sum();
                *dst += dot * sc;
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "fp8_block128_tests.rs"]
mod tests;
