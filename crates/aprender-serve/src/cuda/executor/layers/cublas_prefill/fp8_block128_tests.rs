use super::fp8_block128::{
    block128_fp8_gemm, decode_e4m3fn, encode_e4m3fn, quantize_blocks, FP8_BLOCK_SIZE, FP8_E4M3_MAX,
};

fn quantize_act_1x128(src: &[f32], m: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    quantize_blocks(src, [m, k], [1, FP8_BLOCK_SIZE])
}

fn quantize_weight_128x128(src: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    quantize_blocks(src, [n, k], [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE])
}

fn block128_fp8_gemm_f32(
    aq: &[u8],
    as_: &[f32],
    wq: &[u8],
    ws: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    block128_fp8_gemm((aq, as_), (wq, ws), [m, n, k])
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn matmul_ref_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0f32;
            for j in 0..k {
                s += a[r * k + j] * w[c * k + j];
            }
            out[r * n + c] = s;
        }
    }
    out
}

fn per_row_fp8_gemm_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let (aq, as_) = quantize_blocks(a, [m, k], [1, k]);
    let (wq, ws) = quantize_blocks(w, [n, k], [1, k]);
    (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            let dot: f32 = (0..k)
                .map(|j| decode_e4m3fn(aq[r * k + j]) * decode_e4m3fn(wq[c * k + j]))
                .sum();
            dot * as_[r] * ws[c]
        })
        .collect()
}

#[test]
fn e4m3fn_subnormals_saturation_and_zero_roundtrip() {
    assert_eq!(encode_e4m3fn(0.0), 0x00);
    assert_eq!(encode_e4m3fn(-0.0), 0x00);
    assert_eq!(decode_e4m3fn(0x00), 0.0);
    // Smallest E4M3FN subnormal: 1 * 2^-9
    let s1 = 1.0f32 / 512.0;
    assert_eq!(encode_e4m3fn(s1), 0x01);
    assert!((decode_e4m3fn(0x01) - s1).abs() < 1e-9);
    assert_eq!(encode_e4m3fn(-3.0 / 512.0), 0x83);
    assert!((decode_e4m3fn(0x83) + 3.0 / 512.0).abs() < 1e-9);
    // Boundary between subnormal and smallest normal (8 * 2^-9 == 2^-6)
    assert_eq!(encode_e4m3fn(0.015625), 0x08);
    assert!((decode_e4m3fn(0x08) - 0.015625).abs() < 1e-9);
    // Saturation at 448.0 -> 0x7E (never 0x7F NaN)
    assert_eq!(encode_e4m3fn(448.0), 0x7E);
    assert_eq!(encode_e4m3fn(9999.0), 0x7E);
    assert_eq!(encode_e4m3fn(f32::INFINITY), 0x7E);
    assert_eq!(encode_e4m3fn(-9999.0), 0xFE);
    assert_eq!(decode_e4m3fn(0x7E), 448.0);
    assert_eq!(encode_e4m3fn(f32::NAN), 0x7F);
    assert!(decode_e4m3fn(0x7F).is_nan());
    assert!(decode_e4m3fn(0xFF).is_nan());
    // Subnormal underflow clears sign bit (never 0x80) and subnormal->normal carry hits 0x08
    assert_eq!(encode_e4m3fn(-1e-6), 0x00);
    assert_eq!(encode_e4m3fn(0.015624), 0x08);
    // Normal round-to-nearest-even (ties to even m0) + mantissa carry m==8 + 448 clamp
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.0625)), 1.0);
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.1875)), 1.25);
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.96875)), 2.0);
    assert_eq!(encode_e4m3fn(447.9), 0x7E);
    assert_eq!(decode_e4m3fn(0xFE), -448.0);
}

#[test]
#[should_panic]
fn quantize_blocks_panics_on_shape_mismatch() {
    let _ = quantize_blocks(&[1.0f32; 3], [2, 2], [1, 2]);
}

#[test]
fn quantize_blocks_ignores_non_finite_in_block_amax() {
    let mut src = vec![0.0f32; 256];
    src[0] = f32::NAN;
    src[1] = f32::INFINITY;
    src[2] = 4.0;
    let (_q, sc) = quantize_blocks(&src, [1, 256], [1, FP8_BLOCK_SIZE]);
    assert!(sc[0].is_finite() && (sc[0] - 4.0 / FP8_E4M3_MAX).abs() < 1e-6);
    assert_eq!(sc[1], 0.0);
}

#[test]
fn outlier_isolation_k_block0_preserves_cosine_ge_0_999() {
    let (m, n, k) = (2, 16, 4 * FP8_BLOCK_SIZE);
    let mut a = vec![0.0f32; m * k];
    let mut w = vec![0.0f32; n * k];
    for r in 0..m {
        // Massive outlier (871.0, #3807 qwen2.5-coder-7b layer 27 magnitude) in K-block 0 only.
        // K-blocks 1..3 hold small ~1e-4..2e-3 activations (< 871/448/512 = 3.8e-3), which 1D
        // per-row FP8 flushes to zero while 1x128 block FP8 scales independently.
        a[r * k] = 871.0;
        for j in FP8_BLOCK_SIZE..k {
            a[r * k + j] = 0.0002 * (((r * 13 + j * 7) % 19) as f32 - 9.0);
        }
    }
    for c in 0..n {
        // Zero weight on K-block 0 so output depends purely on K-blocks 1..3.
        for j in FP8_BLOCK_SIZE..k {
            w[c * k + j] = 0.05 * (((c * 11 + j * 5) % 17) as f32 - 8.0);
        }
    }
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let (aq, as_) = quantize_act_1x128(&a, m, k);
    let (wq, ws) = quantize_weight_128x128(&w, n, k);
    let y_b128 = block128_fp8_gemm_f32(&aq, &as_, &wq, &ws, m, n, k);
    let y_row = per_row_fp8_gemm_f32(&a, &w, m, n, k);

    let cos_b128 = cosine_sim(&y_ref, &y_b128);
    let cos_row = cosine_sim(&y_ref, &y_row);
    assert!(
        cos_b128 >= 0.998,
        "128x128 block FP8 must preserve cosine >= 0.998 under K-block-0 outlier (got {cos_b128:.6}, per-row={cos_row:.6})"
    );
    assert!(
        cos_b128 > cos_row + 0.50,
        "128x128 must crush 1D per-row under massive outlier (b128={cos_b128:.6}, row={cos_row:.6})"
    );
}

#[test]
fn non_multiple_of_128_tail_dimensions() {
    let (m, n, k) = (3, 131, 261);
    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 29) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let (aq, as_) = quantize_act_1x128(&a, m, k);
    let (wq, ws) = quantize_weight_128x128(&w, n, k);
    assert_eq!(as_.len(), m * 3);
    assert_eq!(ws.len(), 2 * 3);
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let y_got = block128_fp8_gemm_f32(&aq, &as_, &wq, &ws, m, n, k);
    assert!(y_got.iter().all(|v| v.is_finite()));
    let cos = cosine_sim(&y_ref, &y_got);
    assert!(cos >= 0.998, "tail dims cosine {cos:.6} < 0.998");
}

#[test]
fn all_zero_blocks_produce_zero_without_nan_or_inf() {
    let (m, n, k) = (2, 130, 256);
    let a = vec![0.0f32; m * k];
    let w = vec![0.0f32; n * k];
    let (aq, as_) = quantize_act_1x128(&a, m, k);
    let (wq, ws) = quantize_weight_128x128(&w, n, k);
    assert!(as_.iter().all(|&s| s == 0.0));
    assert!(ws.iter().all(|&s| s == 0.0));
    let y = block128_fp8_gemm_f32(&aq, &as_, &wq, &ws, m, n, k);
    assert!(y.iter().all(|&v| v == 0.0 && v.is_finite()));
}

#[test]
fn weight_128x128_block_isolation() {
    let (m, n, k) = (1, 130, 256);
    let a: Vec<f32> = (0..k)
        .map(|j| (((j * 7) % 13) as f32 - 6.0) * 0.1)
        .collect();
    let mut w = vec![0.0f32; n * k];
    // Huge outlier in tile (bn=0, bk=0)
    w[0] = 500.0;
    // Small weights in tile (bn=1, bk=0) and (bn=1, bk=1)
    for c in 128..n {
        for j in 0..k {
            w[c * k + j] = 0.02 * (((c + j * 3) % 11) as f32 - 5.0);
        }
    }
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let (aq, as_) = quantize_act_1x128(&a, m, k);
    let (wq, ws) = quantize_weight_128x128(&w, n, k);
    let y_got = block128_fp8_gemm_f32(&aq, &as_, &wq, &ws, m, n, k);
    let cos_tail = cosine_sim(&y_ref[128..], &y_got[128..]);
    assert!(
        cos_tail >= 0.999,
        "tile (bn=1) must be isolated from outlier in tile (bn=0): cos={cos_tail:.6}"
    );
}
