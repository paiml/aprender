// =========================================================================
// FALSIFY-PCA: pca-v1.yaml contract (aprender PCA)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had proptest PCA tests but zero inline FALSIFY-PCA-* tests
//   Why 2: proptests live in tests/contracts/, not near the implementation
//   Why 3: no mapping from pca-v1.yaml to inline test names
//   Why 4: aprender predates the inline FALSIFY convention
//   Why 5: PCA was "obviously correct" (standard eigendecomposition)
//
// References:
//   - provable-contracts/contracts/pca-v1.yaml
//   - Hotelling (1933) "Analysis of a complex of statistical variables"
// =========================================================================

use super::*;
use crate::primitives::Matrix;

/// FALSIFY-PCA-001: Dimensionality reduction — output has n_components columns
#[test]
fn falsify_pca_001_dimensionality_reduction() {
    let data = Matrix::from_vec(
        5,
        4,
        vec![
            1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0,
            5.0, 6.0, 7.0, 8.0,
        ],
    )
    .expect("valid matrix");

    for &n_components in &[1, 2, 3] {
        let mut pca = PCA::new(n_components);
        pca.fit(&data).expect("fit succeeds");
        let transformed = pca.transform(&data).expect("transform succeeds");

        let (n_samples, n_cols) = transformed.shape();
        assert_eq!(
            n_samples, 5,
            "FALSIFIED PCA-001: n_samples changed"
        );
        assert_eq!(
            n_cols, n_components,
            "FALSIFIED PCA-001: output has {n_cols} cols, expected {n_components}"
        );
    }
}

/// FALSIFY-PCA-002: Explained variance ratio bounded [0, 1] and sums to ≤ 1
#[test]
fn falsify_pca_002_explained_variance_bounded() {
    let data = Matrix::from_vec(
        6,
        3,
        vec![
            1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 1.5, 0.5, 0.5, 0.5, 1.5, 0.5, 0.5,
            0.5, 1.5,
        ],
    )
    .expect("valid matrix");

    let mut pca = PCA::new(3);
    pca.fit(&data).expect("fit succeeds");

    let ratios = pca.explained_variance_ratio().expect("has ratios");
    let sum: f32 = ratios.iter().sum();

    for (i, &r) in ratios.iter().enumerate() {
        assert!(
            r >= -1e-6,
            "FALSIFIED PCA-002: ratio[{i}] = {r} < 0"
        );
        assert!(
            r <= 1.0 + 1e-6,
            "FALSIFIED PCA-002: ratio[{i}] = {r} > 1"
        );
    }

    assert!(
        sum <= 1.0 + 1e-4,
        "FALSIFIED PCA-002: sum(ratios) = {sum} > 1"
    );
}

/// FALSIFY-PCA-003: Variance ordering — components sorted by explained variance
#[test]
fn falsify_pca_003_variance_ordering() {
    let data = Matrix::from_vec(
        5,
        3,
        vec![
            1.0, 0.1, 0.01, 2.0, 0.2, 0.02, 3.0, 0.3, 0.03, 4.0, 0.4, 0.04, 5.0, 0.5, 0.05,
        ],
    )
    .expect("valid matrix");

    let mut pca = PCA::new(3);
    pca.fit(&data).expect("fit succeeds");

    let variances = pca.explained_variance().expect("has variances");
    for i in 1..variances.len() {
        assert!(
            variances[i] <= variances[i - 1] + 1e-6,
            "FALSIFIED PCA-003: variance[{i}]={} > variance[{}]={}",
            variances[i],
            i - 1,
            variances[i - 1]
        );
    }
}

/// FALSIFY-PCA-004: Deterministic — same data produces same transform
#[test]
fn falsify_pca_004_deterministic() {
    let data = Matrix::from_vec(
        4,
        2,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    )
    .expect("valid matrix");

    let mut pca1 = PCA::new(2);
    pca1.fit(&data).expect("fit 1");
    let t1 = pca1.transform(&data).expect("transform 1");

    let mut pca2 = PCA::new(2);
    pca2.fit(&data).expect("fit 2");
    let t2 = pca2.transform(&data).expect("transform 2");

    let (rows, cols) = t1.shape();
    for i in 0..rows {
        for j in 0..cols {
            assert!(
                (t1.get(i, j) - t2.get(i, j)).abs() < 1e-5,
                "FALSIFIED PCA-004: [{i},{j}] first={} != second={}",
                t1.get(i, j),
                t2.get(i, j)
            );
        }
    }
}

/// FALSIFY-PCA-005: PCA mean/covariance accumulate in f64 (OBLIG-PCA-F64-ACCUM).
///
/// PCA centers the data and forms a covariance matrix Σ = (XᵀX)/(n-1). When the raw
/// features are large-magnitude with tiny variance (≈ 1e6 ± 0.5), an f32 mean loses the
/// low bits and the f32 cross-product accumulation blows the covariance up to ~1e8 of pure
/// rounding noise — so the explained variances (eigenvalues of Σ) are garbage. numpy
/// computes the covariance in float64. This test pins the f64 reference total variance
/// (trace Σ = Σλᵢ ≈ 0.1924, computed via `np.linalg.eigvalsh((C.T@C)/(n-1)).sum()`) and
/// asserts apr's summed explained_variance matches within a tight relative tolerance — which
/// only holds if both the mean and the covariance accumulate in f64.
#[test]
fn falsify_pca_005_f64_covariance_accumulation() {
    let n = 4096usize;
    let base = 1.0e6_f64;
    // Two correlated features ≈ 1e6 with sub-unit variance.
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f64;
        let f0 = base + 0.5 * (t * 0.7).sin();
        let f1 = base + 0.3 * (t * 0.7).sin() + 0.2 * (t * 0.11).cos();
        data.push(f0 as f32);
        data.push(f1 as f32);
    }

    // Population sanity: features are genuinely ill-conditioned.
    let x = Matrix::from_vec(n, 2, data).expect("valid");

    let mut pca = PCA::new(2);
    pca.fit(&x).expect("fit");
    let ev = pca.explained_variance().expect("explained variance");

    // Sum of eigenvalues of Σ == trace Σ == total variance. f64 reference: 0.19244017.
    let total_var: f64 = ev.iter().map(|&v| f64::from(v)).sum();
    let total_ref = 0.192_440_17_f64;
    let rel = (total_var - total_ref).abs() / total_ref;
    assert!(
        rel < 5e-2,
        "FALSIFIED PCA-005: total explained variance f64-accum collapse: \
         apr={total_var}, ref={total_ref}, rel={rel} (f32 accum gives ~1e8)"
    );
}

#[test]
fn test_pca_simd_transform_and_inverse_match_naive_reference() {
    use std::time::Instant;

    fn make_data(n: usize, d: usize, seed: u64) -> Matrix<f32> {
        let mut s = seed | 1;
        let mut data = Vec::with_capacity(n * d);
        for _ in 0..(n * d) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            data.push(((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0);
        }
        Matrix::from_vec(n, d, data).expect("valid matrix")
    }

    // Exercise both small (dot/AXPY) and large (BLIS GEMM) paths.
    for (n, d, k) in [(10usize, 12usize, 3usize), (256, 64, 16)] {
        let x = make_data(n, d, (n * 100 + d) as u64);
        let mut pca = PCA::new(k);
        pca.fit(&x).expect("fit succeeds");

        let mean = pca.mean.as_ref().expect("fitted mean");
        let components = pca.components().expect("fitted components");

        // Naive reference transform
        let t_naive = Instant::now();
        let mut ref_t = vec![0.0f32; n * k];
        for i in 0..n {
            for j in 0..k {
                let mut val = 0.0f32;
                for c in 0..d {
                    val += (x.get(i, c) - mean[c]) * components.get(j, c);
                }
                ref_t[i * k + j] = val;
            }
        }
        let naive_t_ms = t_naive.elapsed().as_secs_f64() * 1000.0;

        let t_opt = Instant::now();
        let opt_t = pca.transform(&x).expect("transform succeeds");
        let opt_t_ms = t_opt.elapsed().as_secs_f64() * 1000.0;

        let max_t_diff = opt_t
            .as_slice()
            .iter()
            .zip(&ref_t)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_t_diff < 1e-4,
            "PCA transform ({n}x{d}->{k}) max diff = {max_t_diff}"
        );

        // Naive reference inverse_transform
        let t_inv_naive = Instant::now();
        let mut ref_inv = vec![0.0f32; n * d];
        for i in 0..n {
            for j in 0..d {
                let mut val = mean[j];
                for c in 0..k {
                    val += opt_t.get(i, c) * components.get(c, j);
                }
                ref_inv[i * d + j] = val;
            }
        }
        let naive_inv_ms = t_inv_naive.elapsed().as_secs_f64() * 1000.0;

        let t_inv_opt = Instant::now();
        let opt_inv = pca.inverse_transform(&opt_t).expect("inverse_transform succeeds");
        let opt_inv_ms = t_inv_opt.elapsed().as_secs_f64() * 1000.0;

        let max_inv_diff = opt_inv
            .as_slice()
            .iter()
            .zip(&ref_inv)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_inv_diff < 1e-4,
            "PCA inverse_transform ({n}x{d}<-{k}) max diff = {max_inv_diff}"
        );

        if n == 256 {
            eprintln!(
                "[PCA 256x64->16] transform: naive={naive_t_ms:.3}ms opt={opt_t_ms:.3}ms ({:.1}x) | inverse: naive={naive_inv_ms:.3}ms opt={opt_inv_ms:.3}ms ({:.1}x)",
                naive_t_ms / opt_t_ms.max(1e-9),
                naive_inv_ms / opt_inv_ms.max(1e-9)
            );
        }
    }
}
