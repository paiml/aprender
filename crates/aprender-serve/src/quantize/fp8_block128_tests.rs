use super::*;

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

fn rel_l2_err(reference: &[f32], got: &[f32]) -> f32 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&r, &g) in reference.iter().zip(got.iter()) {
        let d = f64::from(r) - f64::from(g);
        num += d * d;
        den += f64::from(r) * f64::from(r);
    }
    (num.sqrt() / den.sqrt().max(1e-30)) as f32
}

fn max_abs_err(reference: &[f32], got: &[f32]) -> f32 {
    reference
        .iter()
        .zip(got.iter())
        .fold(0.0f32, |m, (&r, &g)| m.max((r - g).abs()))
}

fn matmul_ref_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = (0..k).map(|j| a[r * k + j] * w[c * k + j]).sum();
        }
    }
    out
}

fn per_row_fp8_gemm_f32(a: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let (aq, as_) = quantize_blocks(a, [m, k], [1, k]).unwrap();
    let (wq, ws) = quantize_blocks(w, [n, k], [1, k]).unwrap();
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
fn e4m3fn_subnormals_ties_even_saturation_and_non_finite() {
    assert_eq!(encode_e4m3fn(0.0), 0x00);
    assert_eq!(encode_e4m3fn(-0.0), 0x00);
    assert_eq!(decode_e4m3fn(0x00), 0.0);
    // Subnormals + round_ties_even (kills round_ties_even -> round())
    assert_eq!(encode_e4m3fn(1.0 / 512.0), 0x01);
    assert!((decode_e4m3fn(0x01) - 1.0 / 512.0).abs() < 1e-9);
    assert_eq!(encode_e4m3fn(-3.0 / 512.0), 0x83);
    assert!((decode_e4m3fn(0x83) + 3.0 / 512.0).abs() < 1e-9);
    assert_eq!(encode_e4m3fn(0.5 / 512.0), 0x00);
    assert_eq!(encode_e4m3fn(1.5 / 512.0), 0x02);
    assert_eq!(encode_e4m3fn(2.5 / 512.0), 0x02);
    assert_eq!(encode_e4m3fn(3.5 / 512.0), 0x04);
    assert_eq!(encode_e4m3fn(-1e-6), 0x00);
    assert_eq!(encode_e4m3fn(0.015624), 0x08);
    assert_eq!(encode_e4m3fn(0.015625), 0x08);
    // Normal round-to-nearest-even + mantissa carry + saturation at ±448.0
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.0625)), 1.0);
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.1875)), 1.25);
    assert_eq!(decode_e4m3fn(encode_e4m3fn(1.96875)), 2.0);
    assert_eq!(encode_e4m3fn(447.9), 0x7E);
    assert_eq!(encode_e4m3fn(448.0), 0x7E);
    assert_eq!(encode_e4m3fn(9999.0), 0x7E);
    assert_eq!(encode_e4m3fn(-9999.0), 0xFE);
    assert_eq!(decode_e4m3fn(0x7E), 448.0);
    assert_eq!(decode_e4m3fn(0xFE), -448.0);
    // Fail-closed: NaN, +Inf, -Inf all encode to E4M3FN NaN (0x7F), never 448.0
    assert_eq!(encode_e4m3fn(f32::NAN), 0x7F);
    assert_eq!(encode_e4m3fn(f32::INFINITY), 0x7F);
    assert_eq!(encode_e4m3fn(f32::NEG_INFINITY), 0x7F);
    assert!(decode_e4m3fn(0x7F).is_nan());
    assert!(decode_e4m3fn(0xFF).is_nan());
}

#[test]
fn quantize_blocks_rejects_non_finite_and_bad_shape() {
    assert!(quantize_blocks(&[f32::INFINITY; 128], [1, 128], [1, 128]).is_err());
    assert!(quantize_blocks(&[f32::NEG_INFINITY; 128], [1, 128], [1, 128]).is_err());
    assert!(quantize_blocks(&[f32::NAN; 128], [1, 128], [1, 128]).is_err());
    let mut mixed = vec![1.0f32; 256];
    mixed[200] = f32::INFINITY;
    assert!(quantize_blocks(&mixed, [1, 256], [1, FP8_BLOCK_SIZE]).is_err());
    mixed[200] = f32::NAN;
    assert!(quantize_blocks(&mixed, [1, 256], [1, FP8_BLOCK_SIZE]).is_err());
    assert!(quantize_blocks(&[1.0f32; 3], [2, 2], [1, 2]).is_err());
    assert!(quantize_blocks(&[1.0f32; 4], [2, 2], [0, 2]).is_err());
    assert!(quantize_blocks(&[1.0f32; 4], [2, 2], [1, 0]).is_err());
}

#[test]
fn quantize_blocks_pins_exact_zero_and_nonzero_bytes() {
    // Zero block must emit exact 0x00 bytes (never 0x7F NaN from 0.0 / 0.0)
    let (zq, zsc) = quantize_blocks(&[0.0f32; 128], [1, 128], [1, FP8_BLOCK_SIZE]).unwrap();
    assert_eq!(zsc, vec![0.0]);
    assert!(zq.iter().all(|&b| b == 0x00));
    // Non-zero block with scale == 1.0 (amax == 448.0) pins exact encoded bytes
    let mut blk = vec![0.0f32; 128];
    blk[0] = 448.0;
    blk[1] = -448.0;
    blk[2] = 1.0;
    blk[3] = 2.5 / 512.0;
    let (q, sc) = quantize_blocks(&blk, [1, 128], [1, FP8_BLOCK_SIZE]).unwrap();
    assert!((sc[0] - 1.0).abs() < 1e-6);
    assert_eq!(q[0], 0x7E);
    assert_eq!(q[1], 0xFE);
    assert_eq!(q[2], 0x38); // 1.0 in E4M3FN (exp=7, mant=0)
    assert_eq!(q[3], 0x02); // 2.5/512 ties-to-even -> 2/512
    assert!(q[4..].iter().all(|&b| b == 0x00));
}

fn build_outlier_inputs(m: usize, n: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut a, mut w) = (vec![0.0f32; m * k], vec![0.0f32; n * k]);
    for r in 0..m {
        a[r * k] = 871.0;
        for j in 1..FP8_BLOCK_SIZE {
            a[r * k + j] = 0.25 * (((r * 7 + j * 3) % 11) as f32 - 5.0);
        }
        for j in FP8_BLOCK_SIZE..k {
            a[r * k + j] = 0.0002 * (((r * 13 + j * 7) % 19) as f32 - 9.0);
        }
    }
    for c in 0..n {
        if c < n / 2 {
            w[c * k] = 0.05 * ((c + 1) as f32);
            for j in 1..FP8_BLOCK_SIZE {
                w[c * k + j] = 0.02 * (((c * 5 + j * 3) % 13) as f32 - 6.0);
            }
        }
        for j in FP8_BLOCK_SIZE..k {
            w[c * k + j] = 0.05 * (((c * 11 + j * 5) % 17) as f32 - 8.0);
        }
    }
    (a, w)
}

fn split_channel_halves(y: &[f32], m: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut lo, mut hi) = (Vec::with_capacity(m * n / 2), Vec::with_capacity(m * n / 2));
    for r in 0..m {
        lo.extend_from_slice(&y[r * n..r * n + n / 2]);
        hi.extend_from_slice(&y[r * n + n / 2..(r + 1) * n]);
    }
    (lo, hi)
}

#[test]
fn outlier_isolation_k_block0_preserves_cosine_and_magnitude() {
    let (m, n, k) = (2, 32, 4 * FP8_BLOCK_SIZE);
    let (a, w) = build_outlier_inputs(m, n, k);
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let (aq, as_) = quantize_blocks(&a, [m, k], [1, FP8_BLOCK_SIZE]).unwrap();
    let (wq, ws) = quantize_blocks(&w, [n, k], [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]).unwrap();
    let y_b128 = block128_fp8_gemm((&aq, &as_), (&wq, &ws), [m, n, k]);
    let y_row = per_row_fp8_gemm_f32(&a, &w, m, n, k);

    // K-block 0 is actively weighted (c < n/2): verify outlier scale & contribution directly.
    assert!((as_[0] - 871.0 / FP8_E4M3_MAX).abs() < 1e-5);
    assert!(ws[0] > 0.0);
    let (blk0_ref, tail_ref) = split_channel_halves(&y_ref, m, n);
    let (blk0_got, tail_got) = split_channel_halves(&y_b128, m, n);
    let (_, tail_row) = split_channel_halves(&y_row, m, n);
    assert!(
        cosine_sim(&blk0_ref, &blk0_got) >= 0.999 && rel_l2_err(&blk0_ref, &blk0_got) < 0.03,
        "K-block 0 contribution must match reference (rel={:.6})",
        rel_l2_err(&blk0_ref, &blk0_got)
    );
    assert!(
        cosine_sim(&y_ref, &y_b128) >= 0.999 && rel_l2_err(&y_ref, &y_b128) < 0.03,
        "full output must match reference"
    );

    // K-blocks 1..3 (c >= n/2): isolated from K-block-0 871.0 outlier; crushes 1D per-row.
    let cos_b128 = cosine_sim(&tail_ref, &tail_got);
    let cos_row = cosine_sim(&tail_ref, &tail_row);
    let rel_b128 = rel_l2_err(&tail_ref, &tail_got);
    let abs_b128 = max_abs_err(&tail_ref, &tail_got);
    assert!(
        cos_b128 >= 0.998,
        "cos_b128={cos_b128:.6}, row={cos_row:.6}"
    );
    assert!(
        cos_b128 > cos_row + 0.50,
        "b128={cos_b128:.6}, row={cos_row:.6}"
    );
    assert!(
        rel_b128 < 0.06,
        "rel_l2={rel_b128:.6} (must match magnitude, not just direction)"
    );
    assert!(abs_b128 < 0.002, "max_abs_err={abs_b128:.6}");
}

#[test]
fn non_multiple_of_128_tail_dimensions_match_reference() {
    let (m, n, k) = (3, 131, 261);
    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 29) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let (aq, as_) = quantize_blocks(&a, [m, k], [1, FP8_BLOCK_SIZE]).unwrap();
    let (wq, ws) = quantize_blocks(&w, [n, k], [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]).unwrap();
    assert_eq!(as_.len(), m * 3);
    assert_eq!(ws.len(), 2 * 3);
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let y_got = block128_fp8_gemm((&aq, &as_), (&wq, &ws), [m, n, k]);
    assert!(y_got.iter().all(|v| v.is_finite()));
    let cos = cosine_sim(&y_ref, &y_got);
    let rel = rel_l2_err(&y_ref, &y_got);
    assert!(cos >= 0.998, "tail dims cosine {cos:.6} < 0.998");
    assert!(rel < 0.06, "tail dims rel_l2 {rel:.6} >= 0.06");
}

#[test]
fn all_zero_blocks_produce_exact_zero_without_nan_or_inf() {
    let (m, n, k) = (2, 130, 256);
    let (aq, as_) = quantize_blocks(&vec![0.0f32; m * k], [m, k], [1, FP8_BLOCK_SIZE]).unwrap();
    let (wq, ws) = quantize_blocks(
        &vec![0.0f32; n * k],
        [n, k],
        [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
    )
    .unwrap();
    assert!(aq.iter().all(|&b| b == 0x00));
    assert!(wq.iter().all(|&b| b == 0x00));
    assert!(as_.iter().all(|&s| s == 0.0));
    assert!(ws.iter().all(|&s| s == 0.0));
    let y = block128_fp8_gemm((&aq, &as_), (&wq, &ws), [m, n, k]);
    assert!(y.iter().all(|&v| v == 0.0 && v.is_finite()));
}

#[test]
fn weight_128x128_block_isolation_preserves_magnitude() {
    let (m, n, k) = (1, 130, 256);
    let a: Vec<f32> = (0..k)
        .map(|j| (((j * 7) % 13) as f32 - 6.0) * 0.1)
        .collect();
    let mut w = vec![0.0f32; n * k];
    w[0] = 500.0;
    for c in 128..n {
        for j in 0..k {
            w[c * k + j] = 0.02 * (((c + j * 3) % 11) as f32 - 5.0);
        }
    }
    let y_ref = matmul_ref_f32(&a, &w, m, n, k);
    let (aq, as_) = quantize_blocks(&a, [m, k], [1, FP8_BLOCK_SIZE]).unwrap();
    let (wq, ws) = quantize_blocks(&w, [n, k], [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]).unwrap();
    let y_got = block128_fp8_gemm((&aq, &as_), (&wq, &ws), [m, n, k]);
    let cos_tail = cosine_sim(&y_ref[128..], &y_got[128..]);
    let rel_tail = rel_l2_err(&y_ref[128..], &y_got[128..]);
    assert!(cos_tail >= 0.999, "cos_tail={cos_tail:.6}");
    assert!(rel_tail < 0.06, "rel_tail={rel_tail:.6}");
}

#[test]
fn fp8_block128_opt_in_flag_defaults_off_and_requires_exact_one() {
    assert!(!fp8_block128_enabled_from(None));
    assert!(!fp8_block128_enabled_from(Some("")));
    assert!(!fp8_block128_enabled_from(Some("0")));
    assert!(!fp8_block128_enabled_from(Some("true")));
    assert!(!fp8_block128_enabled_from(Some("yes")));
    assert!(fp8_block128_enabled_from(Some("1")));
    if std::env::var("FP8_BLOCK128").is_err() {
        assert!(!fp8_block128_enabled());
    }
}

#[test]
fn quantize_with_absmax_pins_hand_computed_scales_bytes_and_exact_boundary() {
    let (rows, cols) = (2, 261); // 3 K-blocks per row: 128 + 128 + 5 tail
    let mut src = vec![0.0f32; rows * cols];
    // Row 0, block 0: amax = 896.0 -> scale = 2.0
    src[0] = -896.0;
    src[1] = 2.0;
    src[3] = 5.0 / 512.0; // divided by 2.0 -> 2.5/512 ties-to-even -> 0x02
                          // Row 0, block 1: amax = 448.0 -> scale = 1.0
    src[128] = 448.0;
    src[129] = -1.0;
    // Row 0, block 2 (tail): amax = 224.0 -> scale = 0.5
    src[256] = 224.0;
    src[260] = -0.5;
    // Row 1, block 0 & block 2: all zeros -> amax = 0.0 -> scale = 0.0
    // Row 1, block 1: amax = 112.0 -> scale = 0.25
    src[cols + 128] = -112.0;
    src[cols + 129] = 0.5; // divided by 0.25 -> 2.0 -> 0x40

    let amax = [896.0, 448.0, 224.0, 0.0, 112.0, 0.0];
    let (got_q, got_sc) =
        quantize_with_absmax(&src, &amax, [rows, cols], [1, FP8_BLOCK_SIZE]).unwrap();
    assert_eq!(got_sc, vec![2.0, 1.0, 0.5, 0.0, 0.25, 0.0]);
    let mut expected_q = vec![0x00u8; rows * cols];
    expected_q[0] = 0xFE; // -448.0
    expected_q[1] = 0x38; // +1.0
    expected_q[3] = 0x02; // +2/512 subnormal (ties-to-even)
    expected_q[128] = 0x7E; // +448.0
    expected_q[129] = 0xB8; // -1.0
    expected_q[256] = 0x7E; // +448.0
    expected_q[260] = 0xB8; // -1.0
    expected_q[cols + 128] = 0xFE; // -448.0
    expected_q[cols + 129] = 0x40; // +2.0
    assert_eq!(got_q, expected_q);

    // Exact boundary: |x| == amax[bi] succeeds and encodes to ±448.0 (0xFE / 0x7E).
    let (bq, bsc) = quantize_with_absmax(&[-4.0, 4.0], &[4.0], [1, 2], [1, 2]).unwrap();
    assert_eq!(bq, vec![0xFE, 0x7E]);
    assert!((bsc[0] - 4.0 / FP8_E4M3_MAX).abs() < 1e-6);
}

#[test]
fn quantize_with_absmax_rejects_bad_amax_non_finite_and_under_reported_amax() {
    // Bad shapes & amax length mismatches
    assert!(quantize_with_absmax(&[1.0; 3], &[1.0, 1.0], [2, 2], [1, 2]).is_err());
    assert!(quantize_with_absmax(&[1.0; 4], &[1.0, 1.0], [2, 2], [0, 2]).is_err());
    assert!(quantize_with_absmax(&[1.0; 4], &[1.0, 1.0], [2, 2], [1, 0]).is_err());
    assert!(quantize_with_absmax(&[1.0; 4], &[1.0], [2, 2], [1, 2]).is_err());
    assert!(quantize_with_absmax(&[1.0; 4], &[1.0, 1.0, 1.0], [2, 2], [1, 2]).is_err());
    // Invalid amax values: NaN, ±Inf, negative
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-6, -1.0] {
        assert!(quantize_with_absmax(&[0.0; 2], &[bad], [1, 2], [1, 2]).is_err());
    }
    // Non-finite src rejected even with finite amax
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(quantize_with_absmax(&[0.0, bad], &[10.0], [1, 2], [1, 2]).is_err());
    }
    // Under-reported amax rejected fail-closed (including zero amax with non-zero element)
    assert!(quantize_with_absmax(&[0.0, 1e-6], &[0.0], [1, 2], [1, 2]).is_err());
    assert!(quantize_with_absmax(&[1.0, -4.001], &[4.0], [1, 2], [1, 2]).is_err());
}

#[test]
fn underflowing_scale_with_nonzero_element_fails_closed() {
    // 1e-44 / 448 underflows to 0.0 in f32; the nonzero element must not encode to 0x00.
    assert!(quantize_with_absmax(&[1e-44], &[1e-44], [1, 1], [1, 1]).is_err());
    assert!(quantize_blocks(&[1e-44], [1, 1], [1, 1]).is_err());
}

#[test]
fn non_normal_scale_boundary_is_exact_at_min_positive() {
    // 224 * 2^-149 / 448 underflows to 0.0 -> Err.
    let tie = f32::from_bits(224);
    assert!(quantize_with_absmax(&[tie], &[tie], [1, 1], [1, 1]).is_err());
    // 225 * 2^-149 / 448 yields subnormal scale from_bits(1) -> Err.
    let sub_lo = f32::from_bits(225);
    assert!(quantize_with_absmax(&[sub_lo], &[sub_lo], [1, 1], [1, 1]).is_err());
    // 671 * 2^-149 / 448 also rounds to subnormal scale from_bits(1) (previously ~33% low) -> Err.
    let sub_clip = f32::from_bits(671);
    assert!(quantize_with_absmax(&[sub_clip], &[sub_clip], [1, 1], [1, 1]).is_err());
    // Exact smallest amax whose scale is normal: f32::MIN_POSITIVE * 448.0.
    let min_normal_amax = f32::MIN_POSITIVE * FP8_E4M3_MAX;
    let one_ulp_below = f32::from_bits(min_normal_amax.to_bits() - 1);
    assert!(quantize_with_absmax(&[one_ulp_below], &[one_ulp_below], [1, 1], [1, 1]).is_err());
    let (q, sc) =
        quantize_with_absmax(&[min_normal_amax], &[min_normal_amax], [1, 1], [1, 1]).unwrap();
    assert_eq!(sc, vec![f32::MIN_POSITIVE]);
    assert_eq!(q, vec![0x7E]);
}

#[test]
fn negative_zero_amax_canonicalizes_and_overflow_shape_fails_closed() {
    let (q, sc) = quantize_with_absmax(&[-0.0], &[-0.0], [1, 1], [1, 1]).unwrap();
    assert_eq!(q, vec![0]);
    assert_eq!(sc[0].to_bits(), 0, "scale must be canonical +0.0, not -0.0");
    assert!(quantize_with_absmax(&[], &[], [usize::MAX, 2], [1, 1]).is_err());
    assert!(quantize_blocks(&[], [usize::MAX, 2], [1, 1]).is_err());
}
