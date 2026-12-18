//! Falsification tests of contract `sparse-csr-f32-v1.yaml`.

use crate::*;

type Checked = Result<(), Box<dyn std::error::Error>>;

/// The 2 x 3 matrix [[1, 0, 2], [0, 3, 0]].
fn two_by_three() -> Result<CsrMatrix<f32>, SparseError> {
    CsrMatrix::new(2, 3, vec![0, 2, 3], vec![0, 2, 1], vec![1.0, 2.0, 3.0])
}

/// A matrix of one row.
fn row(values: &[f32]) -> Result<CsrMatrix<f32>, SparseError> {
    let n = values.len() as u32;
    CsrMatrix::new(
        1,
        values.len(),
        vec![0, n],
        (0..n).collect(),
        values.to_vec(),
    )
}

/// A matrix of one column.
fn column(values: &[f32]) -> Result<CsrMatrix<f32>, SparseError> {
    let n = values.len() as u32;
    CsrMatrix::new(
        values.len(),
        1,
        (0..=n).collect(),
        vec![0; values.len()],
        values.to_vec(),
    )
}

fn form(rows: usize, offsets: &[u32], cols: &[u32], values: usize) -> Result<(), SparseError> {
    let checked = validate_csr_invariants(rows, 3, offsets, cols, values);
    let built = CsrMatrix::new(
        rows,
        3,
        offsets.to_vec(),
        cols.to_vec(),
        vec![1.0_f32; values],
    );
    assert_eq!(checked.is_ok(), built.is_ok());
    checked
}

#[test]
fn falsify_sparse_csr_new_accepts_exactly_the_valid_form() {
    use SparseError as E;
    assert!(form(2, &[0, 2, 3], &[0, 2, 1], 3).is_ok());
    assert!(form(0, &[0], &[], 0).is_ok());
    assert!(matches!(
        form(2, &[0, 3], &[0, 2, 1], 3),
        Err(E::InvalidOffsetsLength {
            actual: 2,
            expected: 3
        })
    ));
    assert!(matches!(
        form(usize::MAX, &[0, 3], &[0, 2, 1], 3),
        Err(E::InvalidOffsetsLength { .. })
    ));
    assert!(matches!(
        form(2, &[1, 2, 3], &[0, 2, 1], 3),
        Err(E::NonZeroFirstOffset { value: 1 })
    ));
    assert!(matches!(
        form(2, &[0, 3, 2], &[0, 2, 1], 3),
        Err(E::NonMonotonicOffsets { index: 1, .. })
    ));
    assert!(matches!(
        form(2, &[0, 2, 2], &[0, 2, 1], 3),
        Err(E::OffsetNnzMismatch {
            offset_last: 2,
            nnz: 3
        })
    ));
    assert!(matches!(
        form(2, &[0, 2, 3], &[0, 2, 1], 2),
        Err(E::LengthMismatch {
            col_len: 3,
            val_len: 2
        })
    ));
    assert!(matches!(
        form(2, &[0, 2, 3], &[0, 3, 1], 3),
        Err(E::ColumnOutOfBounds {
            col: 3,
            cols: 3,
            position: 1
        })
    ));
    assert!(matches!(
        form(2, &[0, 2, 3], &[2, 0, 1], 3),
        Err(E::UnsortedColumnIndex {
            row: 0,
            position: 1,
            ..
        })
    ));
    assert!(matches!(
        form(2, &[0, 2, 3], &[0, 0, 1], 3),
        Err(E::DuplicateColumnIndex { row: 0, .. })
    ));
}

#[test]
fn falsify_sparse_csr_identity_and_to_dense_are_exact() -> Checked {
    let i3 = CsrMatrix::<f32>::identity(3);
    assert_eq!((i3.rows(), i3.cols()), (3, 3));
    assert_eq!(i3.offsets(), [0, 1, 2, 3]);
    assert_eq!(i3.col_indices(), [0, 1, 2]);
    assert_eq!(i3.values(), [1.0, 1.0, 1.0]);
    assert_eq!(i3.to_dense(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let i0 = CsrMatrix::<f32>::identity(0);
    assert_eq!(i0.offsets(), [0]);
    assert!(i0.to_dense().is_empty());
    assert_eq!(two_by_three()?.to_dense(), [1.0, 0.0, 2.0, 0.0, 3.0, 0.0]);
    Ok(())
}

#[test]
fn falsify_sparse_csr_spmm_is_exact_and_in_column_order() -> Checked {
    let a = two_by_three()?;
    let b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut c = [0.0_f32; 4];
    a.spmm(1.0, &b, 2, 0.0, &mut c)?;
    assert_eq!(c, [11.0, 14.0, 9.0, 12.0]);
    let mut c = [1.0_f32; 4];
    a.spmm(2.0, &b, 2, 3.0, &mut c)?;
    assert_eq!(c, [25.0, 31.0, 21.0, 27.0]);

    // 1e8 + 1 is 1e8 in f32, so the order of the sum shows in the result.
    let ones = [1.0_f32; 3];
    let mut c = [0.0_f32];
    row(&[1e8, 1.0, -1e8])?.spmm(1.0, &ones, 1, 0.0, &mut c)?;
    assert_eq!(c, [0.0]);
    row(&[1e8, -1e8, 1.0])?.spmm(1.0, &ones, 1, 0.0, &mut c)?;
    assert_eq!(c, [1.0]);

    let mut c = [0.0_f32; 4];
    assert!(matches!(
        a.spmm(1.0, &b[..5], 2, 0.0, &mut c),
        Err(SparseError::SpMVDimensionMismatch { .. })
    ));
    assert!(matches!(
        a.spmm(1.0, &b, 2, 0.0, &mut c[..3]),
        Err(SparseError::SpMVOutputDimensionMismatch { .. })
    ));
    assert!(a.spmm(1.0, &b, usize::MAX, 0.0, &mut c).is_err());
    assert!(a.spmm(1.0, &[], 0, 0.0, &mut []).is_ok());
    Ok(())
}

#[test]
fn falsify_sparse_csr_spgemm_leaves_out_exact_zeros_only() -> Checked {
    let a = two_by_three()?;
    let same = spgemm(&a, &CsrMatrix::identity(3))?;
    assert_eq!((same.rows(), same.cols()), (2, 3));
    assert_eq!(same.offsets(), a.offsets());
    assert_eq!(same.col_indices(), a.col_indices());
    assert_eq!(same.values(), a.values());

    let one = row(&[1.0])?;
    assert_eq!(spgemm(&row(&[1e-20])?, &one)?.values(), [1e-20]);
    let nan = spgemm(&row(&[f32::NAN])?, &one)?;
    assert_eq!(nan.nnz(), 1);
    assert!(nan.values()[0].is_nan());

    let cancelled = spgemm(&row(&[1.0, 1.0])?, &column(&[1.0, -1.0])?)?;
    assert_eq!(cancelled.offsets(), [0, 0]);
    assert_eq!(cancelled.nnz(), 0);

    let ones = column(&[1.0, 1.0, 1.0])?;
    assert_eq!(spgemm(&row(&[1e8, 1.0, -1e8])?, &ones)?.nnz(), 0);
    assert_eq!(spgemm(&row(&[1e8, -1e8, 1.0])?, &ones)?.values(), [1.0]);

    assert!(matches!(
        spgemm(&a, &a),
        Err(SparseError::SpMVDimensionMismatch {
            matrix_cols: 3,
            x_len: 2
        })
    ));
    Ok(())
}

#[test]
fn falsify_sparse_csr_masked_counts_filter_and_means() -> Checked {
    let mask = CsrPattern::new(2, 3, vec![0, 1, 2], vec![1, 0])?;
    let m = MaskedCsrMatrix::new(two_by_three()?, Some(mask))?;
    assert_eq!(m.column_observed_counts(), [1, 1, 2]);
    assert_eq!(m.column_means()?, [1.0, 3.0, 1.0]);
    let (kept, columns) = m.filter_columns(2)?;
    assert_eq!(columns, [2]);
    assert_eq!((kept.rows(), kept.cols()), (2, 1));
    assert_eq!(kept.values().offsets(), [0, 1, 1]);
    assert_eq!(kept.values().col_indices(), [0]);
    assert_eq!(kept.values().values(), [2.0]);
    assert_eq!(
        kept.missing().map(CsrPattern::offsets),
        Some(&[0, 0, 0][..])
    );
    let (none, columns) = m.filter_columns(3)?;
    assert!(columns.is_empty());
    assert_eq!((none.rows(), none.cols()), (2, 0));

    let plain = MaskedCsrMatrix::unmasked(two_by_three()?)?;
    assert_eq!(plain.column_observed_counts(), [2, 2, 2]);
    assert_eq!(plain.column_means()?, [0.5, 1.5, 1.0]);

    let on_a_value = CsrPattern::new(2, 3, vec![0, 1, 1], vec![0])?;
    assert!(matches!(
        MaskedCsrMatrix::new(two_by_three()?, Some(on_a_value)),
        Err(SparseError::MaskNotDisjoint { row: 0, col: 0 })
    ));
    assert!(matches!(
        MaskedCsrMatrix::new(two_by_three()?, Some(CsrPattern::empty(2, 2))),
        Err(SparseError::MaskShapeMismatch { .. })
    ));
    let nothing = CsrMatrix::<f32>::new(1, 1, vec![0, 0], vec![], vec![])?;
    let all = CsrPattern::new(1, 1, vec![0, 1], vec![0])?;
    assert!(matches!(
        MaskedCsrMatrix::new(nothing, Some(all))?.column_means(),
        Err(SparseError::ColumnAllMissing { col: 0 })
    ));
    Ok(())
}

#[test]
fn falsify_sparse_csr_knn_graph_is_exact_and_typed() -> Checked {
    let g = knn_graph(&[0.0, 1.0, 3.0, 7.0], 4, 1, 1)?;
    assert_eq!((g.rows(), g.cols()), (4, 4));
    assert_eq!(g.offsets(), [0, 1, 2, 3, 4]);
    assert_eq!(g.col_indices(), [1, 0, 1, 2]);
    assert_eq!(g.values(), [1.0, 1.0, 4.0, 16.0]);
    // Row 1 is as far from row 0 as from row 2: the lower index wins.
    assert_eq!(
        knn_graph(&[0.0, 1.0, 2.0], 3, 1, 1)?.col_indices(),
        [1, 0, 1]
    );
    let two = knn_graph(&[0.0, 0.0, 3.0, 4.0, 6.0, 8.0], 3, 2, 2)?;
    assert_eq!(two.col_indices(), [1, 2, 0, 2, 0, 1]);
    assert_eq!(two.values(), [25.0, 100.0, 25.0, 25.0, 100.0, 25.0]);

    use KnnError as E;
    let x = [0.0_f32, 1.0];
    assert!(matches!(knn_graph(&x, 0, 1, 1), Err(E::NoRows)));
    assert!(matches!(knn_graph(&x, 2, 0, 1), Err(E::ZeroDim)));
    assert!(matches!(knn_graph(&x, 2, 1, 0), Err(E::ZeroK)));
    assert!(matches!(
        knn_graph(&x, 2, 1, 2),
        Err(E::KTooLarge { k: 2, n_rows: 2 })
    ));
    assert!(matches!(
        knn_graph(&x, 3, 1, 1),
        Err(E::LengthMismatch {
            len: 2,
            expected: 3
        })
    ));
    assert!(matches!(
        knn_graph(&x, usize::MAX, 2, 1),
        Err(E::ShapeOverflow)
    ));
    assert!(matches!(
        knn_graph(&[0.0, f32::NAN], 2, 1, 1),
        Err(E::NonFinite { index: 1 })
    ));
    assert!(matches!(
        knn_graph(&[f32::MAX, -f32::MAX], 2, 1, 1),
        Err(E::DistanceOverflow { row: 0 })
    ));
    Ok(())
}
