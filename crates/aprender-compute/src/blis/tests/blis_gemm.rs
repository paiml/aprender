use super::super::*;

// ========================================================================
// Phase 4: BLIS GEMM Tests
// ========================================================================

#[test]
fn test_gemm_blis_small() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];
    let mut c = vec![0.0; 4];

    gemm_blis(2, 2, 2, &a, &b, &mut c, None).unwrap();

    assert_eq!(c, vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn test_gemm_blis_medium() {
    let n = 64;
    let a: Vec<f32> = (0..n * n).map(|i| (i % 10) as f32).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i + 3) % 10) as f32).collect();
    let mut c_ref = vec![0.0; n * n];
    let mut c_blis = vec![0.0; n * n];

    gemm_reference(n, n, n, &a, &b, &mut c_ref).unwrap();
    gemm_blis(n, n, n, &a, &b, &mut c_blis, None).unwrap();

    for i in 0..n * n {
        let diff = (c_ref[i] - c_blis[i]).abs();
        assert!(diff < 1e-3, "Mismatch at {}: ref={}, blis={}", i, c_ref[i], c_blis[i]);
    }
}

#[test]
fn test_gemm_blis_large() {
    let n = 256;
    let a: Vec<f32> = (0..n * n).map(|i| ((i % 7) as f32) * 0.1).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i % 11) as f32) * 0.1).collect();
    let mut c_ref = vec![0.0; n * n];
    let mut c_blis = vec![0.0; n * n];

    gemm_reference(n, n, n, &a, &b, &mut c_ref).unwrap();
    gemm_blis(n, n, n, &a, &b, &mut c_blis, None).unwrap();

    let mut max_diff = 0.0f32;
    for i in 0..n * n {
        let diff = (c_ref[i] - c_blis[i]).abs();
        max_diff = max_diff.max(diff);
    }

    assert!(max_diff < 1e-2, "Max diff: {}", max_diff);
}

#[test]
fn test_gemm_blis_rectangular() {
    // Common ML shape: 32 x 4096 @ 4096 x 11008
    let m = 32;
    let k = 128;
    let n = 256;

    let a: Vec<f32> = (0..m * k).map(|i| ((i % 5) as f32) * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32) * 0.1).collect();
    let mut c_ref = vec![0.0; m * n];
    let mut c_blis = vec![0.0; m * n];

    gemm_reference(m, n, k, &a, &b, &mut c_ref).unwrap();
    gemm_blis(m, n, k, &a, &b, &mut c_blis, None).unwrap();

    let mut max_diff = 0.0f32;
    for i in 0..m * n {
        let diff = (c_ref[i] - c_blis[i]).abs();
        max_diff = max_diff.max(diff);
    }

    assert!(max_diff < 1e-3, "Max diff: {}", max_diff);
}

#[test]
fn test_gemm_blis_edge_m_not_divisible_by_mr() {
    let m = 13; // Not divisible by MR=8
    let n = 16;
    let k = 16;

    let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.01).collect();
    let mut c_ref = vec![0.0; m * n];
    let mut c_blis = vec![0.0; m * n];

    gemm_reference(m, n, k, &a, &b, &mut c_ref).unwrap();
    gemm_blis(m, n, k, &a, &b, &mut c_blis, None).unwrap();

    for i in 0..m * n {
        let diff = (c_ref[i] - c_blis[i]).abs();
        assert!(diff < 1e-3, "Mismatch at {}: {} vs {}", i, c_ref[i], c_blis[i]);
    }
}

// ========================================================================
// Broadcast-B GEMM Tests (faer-style MR=64, NR=6)
// ========================================================================

/// FALSIFY-BCAST-B-001: broadcast-B GEMM matches reference for 256×256.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_gemm_broadcast_b_256() {
    let n = 256;
    let a: Vec<f32> = (0..n * n).map(|i| ((i % 7) as f32) * 0.1).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i % 11) as f32) * 0.1).collect();
    let mut c_ref = vec![0.0; n * n];
    let mut c_bcast = vec![0.0; n * n];

    gemm_reference(n, n, n, &a, &b, &mut c_ref).unwrap();
    super::super::compute::gemm_blis_broadcast_b(n, n, n, &a, &b, &mut c_bcast).unwrap();

    let mut max_diff = 0.0f32;
    for i in 0..n * n {
        let diff = (c_ref[i] - c_bcast[i]).abs();
        max_diff = max_diff.max(diff);
    }

    assert!(max_diff < 1e-1, "FALSIFY-BCAST-B-001: max diff {max_diff} >= 1e-1 at 256");
}

/// FALSIFY-BCAST-B-002: broadcast-B GEMM matches reference for non-MR-aligned M.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_gemm_broadcast_b_non_aligned() {
    let m = 100; // Not a multiple of MR=64
    let n = 96;
    let k = 128;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32) * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32) * 0.1).collect();
    let mut c_ref = vec![0.0; m * n];
    let mut c_bcast = vec![0.0; m * n];

    gemm_reference(m, n, k, &a, &b, &mut c_ref).unwrap();
    super::super::compute::gemm_blis_broadcast_b(m, n, k, &a, &b, &mut c_bcast).unwrap();

    let mut max_diff = 0.0f32;
    for i in 0..m * n {
        let diff = (c_ref[i] - c_bcast[i]).abs();
        max_diff = max_diff.max(diff);
    }

    assert!(max_diff < 1e-1, "FALSIFY-BCAST-B-002: max diff {max_diff} >= 1e-1 at {m}x{n}x{k}");
}

#[test]
fn test_gemm_blis_edge_n_not_divisible_by_nr() {
    let m = 16;
    let n = 17; // Not divisible by NR=6
    let k = 16;

    let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.01).collect();
    let mut c_ref = vec![0.0; m * n];
    let mut c_blis = vec![0.0; m * n];

    gemm_reference(m, n, k, &a, &b, &mut c_ref).unwrap();
    gemm_blis(m, n, k, &a, &b, &mut c_blis, None).unwrap();

    for i in 0..m * n {
        let diff = (c_ref[i] - c_blis[i]).abs();
        assert!(diff < 1e-3, "Mismatch at {}: {} vs {}", i, c_ref[i], c_blis[i]);
    }
}

/// `f(m, n, k)` with every element that lies in an edge tile compared bit for bit to
/// the plain sum over `k`, which is what the scalar edge loop used to compute.
#[cfg(target_arch = "x86_64")]
fn assert_edge_tiles_are_plain_sums(
    f: impl Fn(usize, usize, usize, &[f32], &[f32], &mut [f32]),
    nr_of: impl Fn(usize) -> usize,
) {
    let k = 300; // Two kc blocks, and past the k <= 256 small-matrix paths.
    for (m, n) in [(1, 40), (8, 33), (9, 32), (13, 71), (69, 47), (100, 15), (7, 5), (31, 1)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 53 % 103) as f32 - 51.0) / 11.0).collect();
        let c0: Vec<f32> = (0..m * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut c = c0.clone();
        f(m, n, k, &a, &b, &mut c);

        let (full_rows, full_cols) = (m / 8 * 8, n / nr_of(n) * nr_of(n));
        for i in 0..m {
            for j in 0..n {
                if i < full_rows && j < full_cols {
                    continue;
                }
                let mut want = c0[i * n + j];
                for p in 0..k {
                    want += a[i * k + p] * b[p * n + j];
                }
                let got = c[i * n + j];
                assert_eq!(got.to_bits(), want.to_bits(), "{m}x{n}x{k} at ({i}, {j})");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_gemm_blis_avx512_edge_tiles_are_plain_sums() {
    if !is_x86_feature_detected!("avx512f") || !is_x86_feature_detected!("fma") {
        return;
    }
    assert_edge_tiles_are_plain_sums(
        |m, n, k, a, b, c| gemm_blis(m, n, k, a, b, c, None).unwrap(),
        |n| if n >= 32 { 32 } else { 16 },
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_gemm_blis_avx2_edge_tiles_are_plain_sums() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    assert_edge_tiles_are_plain_sums(
        // SAFETY: AVX2 and FMA were detected above.
        |m, n, k, a, b, c| unsafe {
            super::super::compute::gemm_blis_nr8_rowmajor_c(m, n, k, a, b, c).unwrap();
        },
        |_| 8,
    );
}
