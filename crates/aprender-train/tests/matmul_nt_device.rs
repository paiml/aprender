//! Device dispatch and numerical verification tests for `matmul_nt` / `matmul_nt_compute`.

use entrenar::autograd::{backward, matmul_nt, Tensor};

fn naive_matmul_nt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[j * k + p];
            }
            out[i * n + j] = sum;
        }
    }
    out
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[test]
fn test_matmul_nt_forward_matches_naive_across_shapes() {
    let shapes = [(4, 4, 4), (3, 5, 2), (2, 7, 6), (1, 8, 4)];
    for (m, k, n) in shapes {
        let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
        let b_data: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect();

        let expected = naive_matmul_nt(&a_data, &b_data, m, k, n);

        let a = Tensor::from_vec(a_data, false);
        let b = Tensor::from_vec(b_data, false);
        let out = matmul_nt(&a, &b, m, k, n);
        let out_slice = out.data();
        for (idx, (got, exp)) in out_slice.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "matmul_nt mismatch at ({m},{k},{n})[{idx}]: got {got}, expected {exp}"
            );
        }
    }
}

#[test]
fn test_matmul_nt_backward_finite_difference() {
    let shapes = [(3, 4, 2), (1, 5, 3), (4, 4, 4)];
    let eps = 1e-3f32;

    for (m, k, n) in shapes {
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 + 1.0) * 0.15).collect();
        let b_data: Vec<f32> = (0..n * k).map(|i| (i as f32 + 2.0) * 0.12).collect();
        let weights: Vec<f32> = (0..m * n).map(|i| ((i % 5) as f32 - 2.0) * 0.4 + 0.5).collect();

        let a = Tensor::from_vec(a_data.clone(), true);
        let b = Tensor::from_vec(b_data.clone(), true);
        let c = matmul_nt(&a, &b, m, k, n);
        let loss_fn = |a_vec: &[f32], b_vec: &[f32]| -> f32 {
            let ta = Tensor::from_vec(a_vec.to_vec(), false);
            let tb = Tensor::from_vec(b_vec.to_vec(), false);
            let out = matmul_nt(&ta, &tb, m, k, n);
            out.data().iter().zip(weights.iter()).map(|(o, w)| o * w).sum()
        };

        backward(&mut c.clone(), Some(ndarray::Array1::from(weights.clone())));

        let grad_a = a.grad().expect("grad_a should exist");
        let mut fd_a = vec![0.0f32; a_data.len()];
        for i in 0..a_data.len() {
            let mut plus = a_data.clone();
            let mut minus = a_data.clone();
            plus[i] += eps;
            minus[i] -= eps;
            fd_a[i] = (loss_fn(&plus, &b_data) - loss_fn(&minus, &b_data)) / (2.0 * eps);
        }
        let cos_a = cosine_similarity(grad_a.as_slice().unwrap(), &fd_a);
        assert!(cos_a >= 0.999, "grad_a cosine similarity too low for ({m},{k},{n}): {cos_a}");
        let neg_fd_a: Vec<f32> = fd_a.iter().map(|x| -x).collect();
        let flipped_cos_a = cosine_similarity(grad_a.as_slice().unwrap(), &neg_fd_a);
        assert!(
            flipped_cos_a < 0.5,
            "flipped grad_a control failed for ({m},{k},{n}): {flipped_cos_a}"
        );

        let grad_b = b.grad().expect("grad_b should exist");
        let mut fd_b = vec![0.0f32; b_data.len()];
        for i in 0..b_data.len() {
            let mut plus = b_data.clone();
            let mut minus = b_data.clone();
            plus[i] += eps;
            minus[i] -= eps;
            fd_b[i] = (loss_fn(&a_data, &plus) - loss_fn(&a_data, &minus)) / (2.0 * eps);
        }
        let cos_b = cosine_similarity(grad_b.as_slice().unwrap(), &fd_b);
        assert!(cos_b >= 0.999, "grad_b cosine similarity too low for ({m},{k},{n}): {cos_b}");
        let neg_fd_b: Vec<f32> = fd_b.iter().map(|x| -x).collect();
        let flipped_cos_b = cosine_similarity(grad_b.as_slice().unwrap(), &neg_fd_b);
        assert!(
            flipped_cos_b < 0.5,
            "flipped grad_b control failed for ({m},{k},{n}): {flipped_cos_b}"
        );
    }
}

#[test]
#[should_panic(expected = "Matrix A size mismatch")]
fn test_matmul_nt_rejects_a_dimension_mismatch() {
    let a = Tensor::from_vec(vec![1.0; 5], false);
    let b = Tensor::from_vec(vec![1.0; 6], false);
    let _ = matmul_nt(&a, &b, 2, 3, 2);
}

#[test]
#[should_panic(expected = "Matrix B size mismatch")]
fn test_matmul_nt_rejects_b_dimension_mismatch() {
    let a = Tensor::from_vec(vec![1.0; 6], false);
    let b = Tensor::from_vec(vec![1.0; 5], false);
    let _ = matmul_nt(&a, &b, 2, 3, 2);
}
