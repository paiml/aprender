//! Tests for trueno-tensor: tensor ops, einsum, and provable contracts.

use crate::{
    batch_matmul, einsum, einsum_nary, einsum_shape, matmul, outer, trace, Tensor, TensorError,
};

type R = Result<(), Box<dyn std::error::Error>>;

// ── Tensor basics ──────────────────────────────────────────────────

#[test]
fn test_tensor_new() -> R {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert_eq!(t.shape(), &[2, 3]);
    assert_eq!(t.ndim(), 2);
    assert_eq!(t.len(), 6);
    assert!(!t.is_empty());
    Ok(())
}

#[test]
fn test_tensor_zeros() {
    let t = Tensor::zeros(vec![3, 4]);
    assert_eq!(t.len(), 12);
    assert!(t.data().iter().all(|&x| x == 0.0));
}

#[test]
fn test_tensor_get_set() {
    let mut t = Tensor::zeros(vec![2, 3]);
    t.set(&[1, 2], 42.0);
    assert!((t.get(&[1, 2]) - 42.0).abs() < 1e-10);
    assert!((t.get(&[0, 0]) - 0.0).abs() < 1e-10);
}

#[test]
fn test_tensor_reshape() -> R {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let r = t.reshape(vec![3, 2])?;
    assert_eq!(r.shape(), &[3, 2]);
    assert_eq!(r.data(), t.data());
    Ok(())
}

#[test]
fn test_tensor_reshape_mismatch() {
    let t = Tensor::zeros(vec![2, 3]);
    assert!(t.reshape(vec![2, 4]).is_err());
}

#[test]
fn test_tensor_data_length_mismatch() {
    let result = Tensor::new(vec![2, 3], vec![1.0, 2.0]);
    assert!(result.is_err());
}

#[test]
fn test_tensor_transpose_2d() -> R {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let tr = t.transpose(&[1, 0]);
    assert_eq!(tr.shape(), &[3, 2]);
    assert!((tr.get(&[0, 0]) - 1.0).abs() < 1e-10);
    assert!((tr.get(&[0, 1]) - 4.0).abs() < 1e-10);
    assert!((tr.get(&[1, 0]) - 2.0).abs() < 1e-10);
    assert!((tr.get(&[2, 1]) - 6.0).abs() < 1e-10);
    Ok(())
}

// ── Matrix multiply via einsum ─────────────────────────────────────

#[test]
fn test_matmul_2x3_3x2() -> R {
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::new(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    let c = matmul(&a, &b)?;
    assert_eq!(c.shape(), &[2, 2]);
    assert!((c.get(&[0, 0]) - 58.0).abs() < 1e-4);
    assert!((c.get(&[0, 1]) - 64.0).abs() < 1e-4);
    assert!((c.get(&[1, 0]) - 139.0).abs() < 1e-4);
    assert!((c.get(&[1, 1]) - 154.0).abs() < 1e-4);
    Ok(())
}

#[test]
fn test_matmul_identity() -> R {
    let eye = Tensor::new(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )?;
    let a = Tensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let c = matmul(&eye, &a)?;
    assert_eq!(c.shape(), &[3, 2]);
    for i in 0..6 {
        assert!((c.data()[i] - a.data()[i]).abs() < 1e-6);
    }
    Ok(())
}

// ── Einsum variations ──────────────────────────────────────────────

#[test]
fn test_einsum_outer_product() -> R {
    let a = Tensor::new(vec![3], vec![1.0, 2.0, 3.0])?;
    let b = Tensor::new(vec![2], vec![4.0, 5.0])?;
    let c = outer(&a, &b)?;
    assert_eq!(c.shape(), &[3, 2]);
    assert!((c.get(&[0, 0]) - 4.0).abs() < 1e-6);
    assert!((c.get(&[1, 1]) - 10.0).abs() < 1e-6);
    assert!((c.get(&[2, 0]) - 12.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn test_einsum_dot_product() -> R {
    let a = Tensor::new(vec![3], vec![1.0, 2.0, 3.0])?;
    let b = Tensor::new(vec![3], vec![4.0, 5.0, 6.0])?;
    let c = einsum("i,i->", &a, &b)?;
    assert_eq!(c.shape(), &[] as &[usize]);
    assert!((c.data()[0] - 32.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn test_einsum_trace() -> R {
    let a = Tensor::new(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
    )?;
    let t = trace(&a)?;
    assert!((t - 6.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn test_einsum_batch_matmul() -> R {
    let a = Tensor::new(vec![2, 2, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
    let b = Tensor::new(vec![2, 2, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])?;
    let c = batch_matmul(&a, &b)?;
    assert_eq!(c.shape(), &[2, 2, 2]);
    for i in 0..8 {
        assert!((c.data()[i] - a.data()[i]).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn test_einsum_3d_contraction() -> R {
    let a = Tensor::new(vec![2, 3, 4], (0..24).map(|i| i as f32).collect())?;
    let b = Tensor::new(vec![3, 4, 5], (0..60).map(|i| i as f32).collect())?;
    let c = einsum("ijk,jkl->il", &a, &b)?;
    assert_eq!(c.shape(), &[2, 5]);

    let mut expected = 0.0f32;
    for j in 0..3 {
        for k in 0..4 {
            expected += a.get(&[0, j, k]) * b.get(&[j, k, 0]);
        }
    }
    assert!((c.get(&[0, 0]) - expected).abs() < 1e-2);
    Ok(())
}

// ── Contract: matmul associativity ─────────────────────────────────

#[test]
fn test_contract_matmul_associativity() -> R {
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::new(vec![3, 4], (1..=12).map(|i| i as f32).collect())?;
    let c = Tensor::new(vec![4, 2], (1..=8).map(|i| i as f32).collect())?;

    let ab = matmul(&a, &b)?;
    let ab_c = matmul(&ab, &c)?;

    let bc = matmul(&b, &c)?;
    let a_bc = matmul(&a, &bc)?;

    assert_eq!(ab_c.shape(), a_bc.shape());
    for i in 0..ab_c.len() {
        assert!(
            (ab_c.data()[i] - a_bc.data()[i]).abs() < 1e-1,
            "associativity violated at {i}: {} vs {}",
            ab_c.data()[i],
            a_bc.data()[i]
        );
    }
    Ok(())
}

// ── Contract: transpose involution ─────────────────────────────────

#[test]
fn test_contract_transpose_involution() -> R {
    let a = Tensor::new(vec![3, 4], (0..12).map(|i| i as f32).collect())?;
    let att = a.transpose(&[1, 0]).transpose(&[1, 0]);
    assert_eq!(att.shape(), a.shape());
    for i in 0..a.len() {
        assert!((att.data()[i] - a.data()[i]).abs() < 1e-10);
    }
    Ok(())
}

// ── Error handling ─────────────────────────────────────────────────

#[test]
fn test_einsum_no_arrow() {
    let a = Tensor::zeros(vec![2, 3]);
    let b = Tensor::zeros(vec![3, 2]);
    assert!(einsum("ij,jk", &a, &b).is_err());
}

#[test]
fn test_einsum_dimension_mismatch() {
    let a = Tensor::zeros(vec![2, 3]);
    let b = Tensor::zeros(vec![4, 2]);
    assert!(einsum("ij,jk->ik", &a, &b).is_err());
}

#[test]
fn test_einsum_label_count_mismatch() {
    let a = Tensor::zeros(vec![2, 3]);
    let b = Tensor::zeros(vec![3, 2]);
    assert!(einsum("ijk,jk->ik", &a, &b).is_err());
}

#[test]
fn test_trace_non_square() {
    let a = Tensor::zeros(vec![2, 3]);
    assert!(trace(&a).is_err());
}

// ── Proptest ───────────────────────────────────────────────────────

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_matmul_zero_row(n in 2..8usize, k in 2..8usize) {
            let a = Tensor::zeros(vec![n, k]);
            let b = Tensor::new(vec![k, n], (0..k*n).map(|i| i as f32).collect())
                .map_err(|e| TestCaseError::Fail(format!("{e}").into()))?;
            let c = matmul(&a, &b)
                .map_err(|e| TestCaseError::Fail(format!("{e}").into()))?;
            for &v in c.data() {
                prop_assert!((v).abs() < 1e-6);
            }
        }

        #[test]
        fn prop_reshape_preserves_data(m in 1..6usize, n in 1..6usize) {
            let data: Vec<f32> = (0..m*n).map(|i| i as f32).collect();
            let t = Tensor::new(vec![m, n], data.clone())
                .map_err(|e| TestCaseError::Fail(format!("{e}").into()))?;
            let r = t.reshape(vec![n, m])
                .map_err(|e| TestCaseError::Fail(format!("{e}").into()))?;
            prop_assert_eq!(r.data(), t.data());
        }
    }
}

// ── einsum_nary tests ──────────────────────────────────────────────

#[test]
fn test_einsum_nary_two_inputs() -> R {
    // einsum_nary with 2 inputs should match einsum binary
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::new(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    let r1 = einsum("ij,jk->ik", &a, &b)?;
    let r2 = einsum_nary("ij,jk->ik", &[&a, &b])?;
    for (v1, v2) in r1.data().iter().zip(r2.data().iter()) {
        assert!((v1 - v2).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn test_einsum_nary_three_inputs() -> R {
    // (A @ B) @ C = A @ (B @ C) for matmul chain
    // A=2×3, B=3×4, C=4×2
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::new(
        vec![3, 4],
        vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    )?;
    let c = Tensor::new(vec![4, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0])?;

    let result = einsum_nary("ij,jk,kl->il", &[&a, &b, &c])?;
    assert_eq!(result.shape(), &[2, 2]);

    // Verify by manual computation: AB first, then (AB)C
    let ab = einsum("ij,jk->ik", &a, &b)?;
    let expected = einsum("ij,jk->ik", &ab, &c)?;
    for (v1, v2) in result.data().iter().zip(expected.data().iter()) {
        assert!((v1 - v2).abs() < 1e-5, "nary mismatch: {v1} vs {v2}");
    }
    Ok(())
}

#[test]
fn test_einsum_nary_single_input() -> R {
    // Single input: trace-like operation "ii->"
    let a = Tensor::new(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
    )?;
    let result = einsum_nary("ij->ij", &[&a])?;
    assert_eq!(result.shape(), &[3, 3]);
    assert!((result.get(&[0, 0]) - 1.0).abs() < 1e-5);
    assert!((result.get(&[1, 1]) - 2.0).abs() < 1e-5);
    assert!((result.get(&[2, 2]) - 3.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_einsum_nary_single_transpose() -> R {
    // "ij->ji" should transpose
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let result = einsum_nary("ij->ji", &[&a])?;
    assert_eq!(result.shape(), &[3, 2]);
    assert!((result.get(&[0, 0]) - 1.0).abs() < 1e-5);
    assert!((result.get(&[0, 1]) - 4.0).abs() < 1e-5);
    assert!((result.get(&[1, 0]) - 2.0).abs() < 1e-5);
    assert!((result.get(&[2, 0]) - 3.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_einsum_nary_wrong_count() {
    let a = Tensor::zeros(vec![2, 2]);
    let result = einsum_nary("ij,jk->ik", &[&a]);
    assert!(result.is_err());
}

#[test]
fn test_einsum_nary_four_inputs() -> R {
    // Chain of 4 matmuls: A(2×2) @ B(2×2) @ C(2×2) @ D(2×2)
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
    let b = Tensor::new(vec![2, 2], vec![0.0, 1.0, 1.0, 0.0])?;
    let c = Tensor::new(vec![2, 2], vec![1.0, 1.0, 0.0, 1.0])?;
    let d = Tensor::new(vec![2, 2], vec![2.0, 0.0, 0.0, 2.0])?;

    let result = einsum_nary("ij,jk,kl,lm->im", &[&a, &b, &c, &d])?;

    // Manual: AB = [[2,1],[4,3]], ABC = [[2,3],[4,7]], ABCD = [[4,6],[8,14]]
    let ab = einsum("ij,jk->ik", &a, &b)?;
    let abc = einsum("ij,jk->ik", &ab, &c)?;
    let expected = einsum("ij,jk->ik", &abc, &d)?;

    for (v1, v2) in result.data().iter().zip(expected.data().iter()) {
        assert!((v1 - v2).abs() < 1e-4, "4-input mismatch: {v1} vs {v2}");
    }
    Ok(())
}

// ============================================================================
// POPPERIAN FALSIFICATION: Adversarial edge cases (GH #152)
// ============================================================================

#[test]
fn test_falsify_tensor_scalar() -> R {
    let t = Tensor::new(vec![], vec![42.0])?;
    assert_eq!(t.ndim(), 0);
    assert_eq!(t.len(), 1);
    assert!((t.data()[0] - 42.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_falsify_tensor_1_element() -> R {
    let t = Tensor::new(vec![1, 1, 1], vec![7.0])?;
    assert_eq!(t.ndim(), 3);
    assert_eq!(t.len(), 1);
    assert!((t.get(&[0, 0, 0]) - 7.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn test_falsify_matmul_1x1() -> R {
    let a = Tensor::new(vec![1, 1], vec![3.0])?;
    let b = Tensor::new(vec![1, 1], vec![7.0])?;
    let c = matmul(&a, &b)?;
    assert_eq!(c.shape(), &[1, 1]);
    assert!((c.data()[0] - 21.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_falsify_trace_1x1() -> R {
    let a = Tensor::new(vec![1, 1], vec![99.0])?;
    let t = trace(&a)?;
    assert!((t - 99.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_falsify_outer_single_elements() -> R {
    let a = Tensor::new(vec![1], vec![3.0])?;
    let b = Tensor::new(vec![1], vec![5.0])?;
    let c = outer(&a, &b)?;
    assert_eq!(c.shape(), &[1, 1]);
    assert!((c.data()[0] - 15.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_falsify_einsum_identity_contraction() -> R {
    // "ij,jk->ik" with identity matrices should give identity
    let eye = Tensor::new(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )?;
    let c = einsum("ij,jk->ik", &eye, &eye)?;
    assert_eq!(c.shape(), &[3, 3]);
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (c.get(&[i, j]) - expected).abs() < 1e-5,
                "I×I[{i},{j}]={}, expected {expected}",
                c.get(&[i, j])
            );
        }
    }
    Ok(())
}

#[test]
fn test_falsify_transpose_3d() -> R {
    let t = Tensor::new(vec![2, 3, 4], (0..24).map(|i| i as f32).collect())?;
    let tr = t.transpose(&[2, 0, 1]);
    assert_eq!(tr.shape(), &[4, 2, 3]);
    // Double transpose back
    let back = tr.transpose(&[1, 2, 0]);
    assert_eq!(back.shape(), &[2, 3, 4]);
    for i in 0..24 {
        assert!(
            (back.data()[i] - t.data()[i]).abs() < 1e-10,
            "3D transpose roundtrip failed at {i}"
        );
    }
    Ok(())
}

#[test]
fn test_falsify_einsum_nary_empty_error() {
    let result = einsum_nary("->", &[]);
    assert!(result.is_err(), "Empty input list should error");
}

#[test]
fn test_falsify_matmul_zero_inner_dim() -> R {
    // A=2×0, B=0×3 → C=2×3 of zeros (valid but degenerate)
    let a = Tensor::new(vec![2, 0], vec![])?;
    let b = Tensor::new(vec![0, 3], vec![])?;
    let c = matmul(&a, &b)?;
    assert_eq!(c.shape(), &[2, 3]);
    for &v in c.data() {
        assert!(v.abs() < 1e-10, "Zero inner dim should give zeros: {v}");
    }
    Ok(())
}

#[test]
fn test_falsify_batch_matmul_single_batch() -> R {
    // Single batch should match regular matmul
    let a = Tensor::new(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let b = Tensor::new(vec![1, 3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    let c = batch_matmul(&a, &b)?;
    assert_eq!(c.shape(), &[1, 2, 2]);
    assert!((c.get(&[0, 0, 0]) - 58.0).abs() < 1e-3);
    assert!((c.get(&[0, 1, 1]) - 154.0).abs() < 1e-3);
    Ok(())
}

// ============================================================================
// Contract tensor-einsum-f32-v1
// ============================================================================

fn tensor(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::new(shape.to_vec(), data.to_vec()).unwrap()
}

fn subscript_refused(subscripts: &str, a: &Tensor, b: &Tensor) -> bool {
    matches!(
        einsum(subscripts, a, b),
        Err(TensorError::InvalidSubscript(_))
    )
}

#[test]
fn falsify_tensor_einsum_new_and_reshape_check_the_length() {
    assert!(matches!(
        Tensor::new(vec![2, 3], vec![0.0; 5]),
        Err(TensorError::DataLengthMismatch {
            len: 5,
            product: 6,
            ..
        })
    ));
    // No dimension: one number. A zero dimension: no data.
    assert_eq!(tensor(&[], &[7.0]).ndim(), 0);
    assert!(tensor(&[3, 0, 2], &[]).is_empty());
    let t = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = t.reshape(vec![3, 2]).unwrap();
    assert_eq!((r.shape(), r.data()), (&[3_usize, 2][..], t.data()));
    assert_eq!(r.get(&[2, 1]), 6.0);
    assert!(matches!(
        t.reshape(vec![4, 2]),
        Err(TensorError::ShapeMismatch { .. })
    ));
}

#[test]
fn falsify_tensor_einsum_matmul_outer_and_batch_are_exact() {
    let a = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = tensor(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = matmul(&a, &b).unwrap();
    assert_eq!(
        (c.shape(), c.data()),
        (&[2_usize, 2][..], &[58.0, 64.0, 139.0, 154.0][..])
    );

    let o = outer(&tensor(&[2], &[1.0, 2.0]), &tensor(&[3], &[3.0, 4.0, 5.0])).unwrap();
    assert_eq!(
        (o.shape(), o.data()),
        (&[2_usize, 3][..], &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0][..])
    );

    // Two batches: the identity times m, and m times m.
    let x = tensor(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0]);
    let y = tensor(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
    let z = batch_matmul(&x, &y).unwrap();
    assert_eq!(z.shape(), &[2, 2, 2]);
    assert_eq!(z.data(), &[1.0, 2.0, 3.0, 4.0, 7.0, 10.0, 15.0, 22.0]);
}

#[test]
fn falsify_tensor_einsum_sums_in_the_stated_order() {
    // The contracted index runs upward and each term is added to the
    // sum so far, in f32: (1e8 + 1) - 1e8 is 0, not 1.
    let a = tensor(&[1, 3], &[1e8, 1.0, -1e8]);
    let b = tensor(&[3, 1], &[1.0, 1.0, 1.0]);
    assert_eq!(matmul(&a, &b).unwrap().data(), &[0.0]);
    let a = tensor(&[1, 3], &[1e8, -1e8, 1.0]);
    assert_eq!(matmul(&a, &b).unwrap().data(), &[1.0]);
    // An output of no dimension is one number; a zero size gives zeros.
    let dot = einsum(
        "i,i->",
        &tensor(&[3], &[1.0, 2.0, 3.0]),
        &tensor(&[3], &[4.0, 5.0, 6.0]),
    )
    .unwrap();
    assert_eq!((dot.ndim(), dot.data()), (0, &[32.0][..]));
    let none = matmul(&tensor(&[2, 0], &[]), &tensor(&[0, 2], &[])).unwrap();
    assert_eq!(none.data(), &[0.0; 4]);
    // A label twice in one input reads its diagonal.
    let m = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let d = einsum("ii,i->i", &m, &tensor(&[2], &[10.0, 100.0])).unwrap();
    assert_eq!(d.data(), &[10.0, 400.0]);
}

#[test]
fn falsify_tensor_einsum_bad_subscripts_and_sizes_are_typed() {
    let a = tensor(&[2, 3], &[0.0; 6]);
    let b = tensor(&[3, 2], &[0.0; 6]);
    for bad in [
        "ij,jk",
        "ij,jk->ik->i",
        "ij->ij",
        "ij,jk,kl->il",
        "iJ,jk->ik",
        "ij,jk->i k",
        "i,jk->ik",
        "ijk,jk->ik",
    ] {
        assert!(subscript_refused(bad, &a, &b), "{bad}");
    }
    // An index that is summed away is in both inputs.
    assert!(subscript_refused("ij,kl->il", &a, &b));
    // An output index is in an input (this panicked before the contract).
    assert!(subscript_refused("ij,jk->iz", &a, &b));
    // An output index is there once (a second one doubled every sum).
    assert!(subscript_refused("ij,jk->ii", &a, &b));
    assert!(subscript_refused("ij,jk->iki", &a, &b));
    for repeated in ["ij->ii", "ij->jij"] {
        assert!(matches!(
            einsum_nary(repeated, &[&a]),
            Err(TensorError::InvalidSubscript(_))
        ));
    }
    assert!(matches!(
        einsum_nary("ij,jk,kl->ill", &[&a, &b, &a]),
        Err(TensorError::InvalidSubscript(_))
    ));
    assert!(matches!(
        einsum_shape("ij,jk->kk", &[2, 3], &[3, 2]),
        Err(TensorError::InvalidSubscript(_))
    ));
    // With three inputs too an output index is in an input (it was
    // dropped without a word), and a label has one size.
    let c = tensor(&[3, 2], &[0.0; 6]);
    assert!(matches!(
        einsum_nary("ij,jk,jk->iz", &[&a, &b, &c]),
        Err(TensorError::InvalidSubscript(_))
    ));
    assert!(matches!(
        einsum_nary("ij,jk,kl->il", &[&a, &b, &b]),
        Err(TensorError::ContractionDimensionMismatch { index: 'k', .. })
    ));
    assert!(matches!(
        einsum("ij,jk->ik", &a, &a),
        Err(TensorError::ContractionDimensionMismatch {
            index: 'j',
            size_a: 3,
            size_b: 2
        })
    ));
    assert!(matches!(
        einsum("ii,jk->k", &a, &b),
        Err(TensorError::ContractionDimensionMismatch { index: 'i', .. })
    ));
}

#[test]
fn falsify_tensor_einsum_one_input_sums_each_label_once() {
    let m = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    // A label written twice and summed away is one index (this gave 10).
    let t = einsum_nary("ii->", &[&m]).unwrap();
    assert_eq!((t.shape(), t.data()), (&[][..], &[5.0][..]));
    assert_eq!(t.data()[0], trace(&m).unwrap());
    let d = einsum_nary("ii->i", &[&m]).unwrap();
    assert_eq!((d.shape(), d.data()), (&[2][..], &[1.0, 4.0][..]));
    let cube = tensor(
        &[2, 2, 3],
        &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0],
    );
    let j = einsum_nary("iij->j", &[&cube]).unwrap();
    assert_eq!((j.shape(), j.data()), (&[3][..], &[5.0, 7.0, 9.0][..]));
    let all = einsum_nary("ij->", &[&m]).unwrap();
    assert_eq!(all.data(), &[10.0]);
    let tr = einsum_nary("ij->ji", &[&m]).unwrap();
    assert_eq!(tr.data(), &[1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn falsify_tensor_einsum_a_zero_size_beside_huge_ones_gives_nothing() {
    // The count of terms is 0, and is not found by multiplying the
    // other sizes first (that overflowed).
    let huge = usize::MAX;
    let e = Tensor::new(vec![huge, huge, 0], vec![]).unwrap();
    let s = einsum("ijk,ijk->", &e, &e).unwrap();
    assert_eq!((s.shape(), s.data()), (&[][..], &[0.0][..]));
}

#[test]
fn falsify_tensor_einsum_trace_is_the_diagonal_sum() {
    let m = tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(trace(&m).unwrap(), 5.0);
    assert_eq!(trace(&tensor(&[0, 0], &[])).unwrap(), 0.0);
    // Added from the first entry on, in f32.
    let big = tensor(&[3, 3], &[1e8, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1e8]);
    assert_eq!(trace(&big).unwrap(), 0.0);
    for not_square in [
        tensor(&[2, 3], &[0.0; 6]),
        tensor(&[4], &[0.0; 4]),
        tensor(&[1, 1, 1], &[0.0]),
    ] {
        assert!(matches!(
            trace(&not_square),
            Err(TensorError::InvalidSubscript(_))
        ));
    }
}

#[test]
fn falsify_tensor_einsum_sizes_past_the_machine_are_refused() {
    let huge = usize::MAX;
    // The product of a shape is 0 when a dimension is 0, whatever the rest.
    let wide = Tensor::new(vec![huge, 0], vec![]).unwrap();
    assert!(Tensor::new(vec![huge, huge, 0], vec![]).unwrap().is_empty());
    assert!(Tensor::new(vec![0, huge, huge], vec![]).unwrap().is_empty());
    // A product past usize matches no data, and is not wrapped.
    assert!(matches!(
        Tensor::new(vec![huge, 2], vec![0.0; 2]),
        Err(TensorError::DataLengthMismatch { .. })
    ));
    assert!(matches!(
        wide.reshape(vec![huge, huge]),
        Err(TensorError::ShapeMismatch { .. })
    ));
    assert!(wide.reshape(vec![0, huge, huge]).is_ok());
    // An output of huge * huge elements is refused before any memory is asked for.
    assert!(matches!(
        einsum("ia,ja->ij", &wide, &wide),
        Err(TensorError::TooLarge)
    ));
    assert!(matches!(
        einsum_shape("ia,ja->ij", &[huge, 0], &[huge, 0]),
        Err(TensorError::TooLarge)
    ));
    // The same with one input: an empty tensor whose other sizes are huge.
    let empty = Tensor::new(vec![0, huge, huge], vec![]).unwrap();
    assert!(matches!(
        einsum_nary("ijk->jk", &[&empty]),
        Err(TensorError::TooLarge)
    ));
    assert!(einsum_nary("ijk->i", &[&empty]).unwrap().is_empty());
    // einsum_shape is the shape einsum gives, and the error einsum gives.
    assert_eq!(
        einsum_shape("ij,jk->ik", &[2, 3], &[3, 5]).unwrap(),
        vec![2, 5]
    );
    assert_eq!(
        einsum_shape("i,i->", &[4], &[4]).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(
        einsum_shape("ai,ai->i", &[huge, 0], &[huge, 0]).unwrap(),
        vec![0]
    );
    assert!(matches!(
        einsum_shape("ij,jk->ik", &[2, 3], &[2, 3]),
        Err(TensorError::ContractionDimensionMismatch {
            index: 'j',
            size_a: 3,
            size_b: 2
        })
    ));
    assert!(einsum("ai,ai->i", &wide, &wide).unwrap().is_empty());
}
