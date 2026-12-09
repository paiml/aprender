//! Missing-value masks over CSR matrices (`BIO-CSR-001`).
//!
//! A [`MaskedCsrMatrix`] pairs a value matrix with an optional [`CsrPattern`]
//! naming the cells that are *missing*. Cells absent from both the value matrix
//! and the mask are *observed structural zeros*. Stored values and missing
//! cells must be disjoint, so every cell has exactly one of three states.
//!
//! Every constructor validates its input and returns `Err` on malformed data;
//! no function here panics on bad input.

use std::ops::Range;

use crate::csr::CsrMatrix;
use crate::error::SparseError;
use crate::validate::validate_csr_invariants;

/// Structural CSR sparsity pattern (no values).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrPattern {
    rows: usize,
    cols: usize,
    offsets: Vec<u32>,
    col_indices: Vec<u32>,
}

impl CsrPattern {
    /// Create a pattern with full CSR validation.
    ///
    /// # Errors
    ///
    /// Returns the first CSR invariant violation found.
    pub fn new(
        rows: usize,
        cols: usize,
        offsets: Vec<u32>,
        col_indices: Vec<u32>,
    ) -> Result<Self, SparseError> {
        let nnz = col_indices.len();
        validate_csr_invariants(rows, cols, &offsets, &col_indices, nnz)?;
        Ok(Self {
            rows,
            cols,
            offsets,
            col_indices,
        })
    }

    /// A pattern with no entries.
    #[must_use]
    pub fn empty(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            offsets: vec![0; rows + 1],
            col_indices: Vec::new(),
        }
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of entries in the pattern.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_indices.len()
    }

    /// Row offsets (len = rows + 1).
    #[must_use]
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Column indices (len = nnz), strictly increasing within each row.
    #[must_use]
    pub fn col_indices(&self) -> &[u32] {
        &self.col_indices
    }

    /// Sorted column indices present in `row`. An out-of-range row yields an empty slice.
    #[must_use]
    pub fn row_cols(&self, row: usize) -> &[u32] {
        row_slice(&self.offsets, &self.col_indices, row)
    }

    /// Whether `(row, col)` is in the pattern (binary search within the row).
    #[must_use]
    pub fn contains(&self, row: usize, col: u32) -> bool {
        self.row_cols(row).binary_search(&col).is_ok()
    }
}

/// A value matrix plus an optional mask of missing cells.
#[derive(Debug, Clone)]
pub struct MaskedCsrMatrix<T> {
    values: CsrMatrix<T>,
    missing: Option<CsrPattern>,
}

impl<T: Clone + Default> MaskedCsrMatrix<T> {
    /// Pair a value matrix with an optional missing-cell mask.
    ///
    /// # Errors
    ///
    /// - [`SparseError::MaskShapeMismatch`] if the mask shape differs from `values`.
    /// - [`SparseError::MaskNotDisjoint`] naming the first `(row, col)` that is
    ///   both a stored value and marked missing.
    /// - Any CSR invariant violation in `values`.
    pub fn new(values: CsrMatrix<T>, missing: Option<CsrPattern>) -> Result<Self, SparseError> {
        validate_csr_invariants(
            values.rows(),
            values.cols(),
            values.offsets(),
            values.col_indices(),
            values.nnz(),
        )?;
        if let Some(mask) = &missing {
            if mask.rows() != values.rows() || mask.cols() != values.cols() {
                return Err(SparseError::MaskShapeMismatch {
                    matrix_rows: values.rows(),
                    matrix_cols: values.cols(),
                    mask_rows: mask.rows(),
                    mask_cols: mask.cols(),
                });
            }
            check_disjoint(&values, mask)?;
        }
        Ok(Self { values, missing })
    }

    /// A matrix with no missing cells.
    ///
    /// # Errors
    ///
    /// Returns any CSR invariant violation in `values`.
    pub fn unmasked(values: CsrMatrix<T>) -> Result<Self, SparseError> {
        Self::new(values, None)
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.values.rows()
    }

    /// Number of columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.values.cols()
    }

    /// The stored value matrix.
    #[must_use]
    pub fn values(&self) -> &CsrMatrix<T> {
        &self.values
    }

    /// The missing-cell mask, if any.
    #[must_use]
    pub fn missing(&self) -> Option<&CsrPattern> {
        self.missing.as_ref()
    }

    /// Whether a missing-cell mask is attached.
    #[must_use]
    pub fn has_missing(&self) -> bool {
        self.missing.is_some()
    }

    /// Number of observed cells in each column.
    ///
    /// A cell is observed unless it is in the mask, so the count for column `c`
    /// is `rows - missing_count(c)`.
    #[must_use]
    pub fn column_observed_counts(&self) -> Vec<usize> {
        let mut observed = vec![self.rows(); self.cols()];
        if let Some(mask) = &self.missing {
            for &col in mask.col_indices() {
                if let Some(slot) = observed.get_mut(col as usize) {
                    *slot = slot.saturating_sub(1);
                }
            }
        }
        observed
    }
}

impl<T: Copy + Default> MaskedCsrMatrix<T> {
    /// Keep only columns with at least `min_observed` observed cells.
    ///
    /// Column indices in both the values and the mask are remapped in lockstep.
    /// Returns the filtered matrix and the original indices of the kept columns,
    /// in ascending order. Keeping no column yields a valid `cols == 0` matrix.
    ///
    /// # Errors
    ///
    /// Returns a CSR construction error only if the remapped data is invalid,
    /// which cannot happen for a matrix built through [`MaskedCsrMatrix::new`].
    pub fn filter_columns(&self, min_observed: usize) -> Result<(Self, Vec<usize>), SparseError> {
        let observed = self.column_observed_counts();
        let kept: Vec<usize> = observed
            .iter()
            .enumerate()
            .filter(|(_, &n)| n >= min_observed)
            .map(|(c, _)| c)
            .collect();

        let mut remap: Vec<Option<u32>> = vec![None; self.cols()];
        for (new_col, &old_col) in kept.iter().enumerate() {
            if let Some(slot) = remap.get_mut(old_col) {
                *slot = Some(new_col as u32);
            }
        }

        let v = &self.values;
        let (v_offsets, v_cols, v_positions) =
            remap_csr(self.rows(), v.offsets(), v.col_indices(), &remap);
        let new_values: Vec<T> = v_positions
            .iter()
            .filter_map(|&p| v.values().get(p).copied())
            .collect();
        let values = CsrMatrix::new(self.rows(), kept.len(), v_offsets, v_cols, new_values)?;

        let missing = match &self.missing {
            Some(mask) => {
                let (m_offsets, m_cols, _) =
                    remap_csr(self.rows(), mask.offsets(), mask.col_indices(), &remap);
                Some(CsrPattern::new(self.rows(), kept.len(), m_offsets, m_cols)?)
            }
            None => None,
        };

        Ok((Self { values, missing }, kept))
    }
}

impl<T: Copy + Default + Into<f64>> MaskedCsrMatrix<T> {
    /// Mean of the observed cells in each column, without densifying.
    ///
    /// Stored values are always observed (disjointness), and structural zeros
    /// that are not in the mask count toward the denominator.
    ///
    /// # Errors
    ///
    /// Returns [`SparseError::ColumnAllMissing`] naming the first column with no
    /// observed cells.
    #[allow(clippy::cast_precision_loss)]
    pub fn column_means(&self) -> Result<Vec<f64>, SparseError> {
        let observed = self.column_observed_counts();
        if let Some(col) = observed.iter().position(|&n| n == 0) {
            return Err(SparseError::ColumnAllMissing { col });
        }

        let v = &self.values;
        let mut sums = vec![0.0_f64; self.cols()];
        for row in 0..self.rows() {
            for pos in row_range(v.offsets(), row) {
                if let (Some(&col), Some(&val)) = (v.col_indices().get(pos), v.values().get(pos)) {
                    let x: f64 = val.into();
                    if let Some(sum) = sums.get_mut(col as usize) {
                        *sum += x;
                    }
                }
            }
        }

        Ok(sums
            .iter()
            .zip(&observed)
            .map(|(&sum, &n)| sum / n as f64)
            .collect())
    }
}

/// Index range of `row`'s entries. An out-of-range row yields an empty range.
fn row_range(offsets: &[u32], row: usize) -> Range<usize> {
    match (offsets.get(row), offsets.get(row + 1)) {
        (Some(&start), Some(&end)) => start as usize..end as usize,
        _ => 0..0,
    }
}

/// Sorted column indices of `row`, or an empty slice when out of range.
fn row_slice<'a>(offsets: &[u32], col_indices: &'a [u32], row: usize) -> &'a [u32] {
    col_indices.get(row_range(offsets, row)).unwrap_or(&[])
}

/// Reject any `(row, col)` that is both a stored value and marked missing.
/// Two-pointer merge over sorted rows.
fn check_disjoint<T: Clone + Default>(
    values: &CsrMatrix<T>,
    mask: &CsrPattern,
) -> Result<(), SparseError> {
    for row in 0..values.rows() {
        let v_cols = row_slice(values.offsets(), values.col_indices(), row);
        let m_cols = mask.row_cols(row);
        let (mut i, mut j) = (0, 0);
        while i < v_cols.len() && j < m_cols.len() {
            match v_cols[i].cmp(&m_cols[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    return Err(SparseError::MaskNotDisjoint {
                        row,
                        col: v_cols[i],
                    });
                }
            }
        }
    }
    Ok(())
}

/// Keep only entries whose column survives `remap`. Returns the new offsets,
/// the new column indices, and the source positions of the kept entries so the
/// caller can gather the matching values.
fn remap_csr(
    rows: usize,
    offsets: &[u32],
    col_indices: &[u32],
    remap: &[Option<u32>],
) -> (Vec<u32>, Vec<u32>, Vec<usize>) {
    let mut new_offsets = Vec::with_capacity(rows + 1);
    new_offsets.push(0_u32);
    let mut new_cols = Vec::new();
    let mut positions = Vec::new();
    for row in 0..rows {
        for pos in row_range(offsets, row) {
            let mapped = col_indices
                .get(pos)
                .and_then(|&col| remap.get(col as usize).copied().flatten());
            if let Some(new_col) = mapped {
                new_cols.push(new_col);
                positions.push(pos);
            }
        }
        new_offsets.push(new_cols.len() as u32);
    }
    (new_offsets, new_cols, positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3x3 fixture (values with explicit structural zeros left unstored):
    /// ```text
    /// values:  [1 . 3]    missing: [. X .]
    ///          [. 5 .]             [X . X]
    ///          [. . .]             [X X .]
    /// ```
    fn fixture_3x3() -> MaskedCsrMatrix<f64> {
        let values =
            CsrMatrix::new(3, 3, vec![0, 2, 3, 3], vec![0, 2, 1], vec![1.0, 3.0, 5.0]).unwrap();
        let mask = CsrPattern::new(3, 3, vec![0, 1, 3, 5], vec![1, 0, 2, 0, 1]).unwrap();
        MaskedCsrMatrix::new(values, Some(mask)).unwrap()
    }

    /// 2x3 fixture where column 1 is entirely missing:
    /// ```text
    /// values:  [1 . .]    missing: [. X .]
    ///          [. . 4]             [. X .]
    /// ```
    fn fixture_gap() -> MaskedCsrMatrix<f64> {
        let values = CsrMatrix::new(2, 3, vec![0, 1, 2], vec![0, 2], vec![1.0, 4.0]).unwrap();
        let mask = CsrPattern::new(2, 3, vec![0, 1, 2], vec![1, 1]).unwrap();
        MaskedCsrMatrix::new(values, Some(mask)).unwrap()
    }

    /// Dense oracle: `Some(value)` for an observed cell (structural zeros are 0.0),
    /// `None` for a missing cell.
    fn dense_oracle(m: &MaskedCsrMatrix<f64>) -> Vec<Vec<Option<f64>>> {
        let dense = m.values().to_dense();
        (0..m.rows())
            .map(|r| {
                (0..m.cols())
                    .map(|c| {
                        let missing = m.missing().is_some_and(|mask| mask.contains(r, c as u32));
                        (!missing).then(|| dense[r * m.cols() + c])
                    })
                    .collect()
            })
            .collect()
    }

    // ---- CsrPattern ----

    #[test]
    fn pattern_new_rejects_unsorted_and_duplicate_rows() {
        let unsorted = CsrPattern::new(1, 3, vec![0, 2], vec![2, 1]).unwrap_err();
        assert!(matches!(
            unsorted,
            SparseError::UnsortedColumnIndex { row: 0, .. }
        ));
        let dup = CsrPattern::new(1, 3, vec![0, 2], vec![1, 1]).unwrap_err();
        assert!(matches!(
            dup,
            SparseError::DuplicateColumnIndex { row: 0, col: 1, .. }
        ));
    }

    #[test]
    fn pattern_accessors_and_contains() {
        let p = CsrPattern::new(3, 4, vec![0, 2, 2, 4], vec![0, 3, 1, 2]).unwrap();
        assert_eq!((p.rows(), p.cols(), p.nnz()), (3, 4, 4));
        assert_eq!(p.offsets(), &[0, 2, 2, 4]);
        assert_eq!(p.col_indices(), &[0, 3, 1, 2]);
        assert_eq!(p.row_cols(0), &[0, 3]);
        assert_eq!(p.row_cols(1), &[] as &[u32]);
        assert_eq!(p.row_cols(2), &[1, 2]);
        assert_eq!(p.row_cols(99), &[] as &[u32]);
        assert!(p.contains(0, 3));
        assert!(!p.contains(0, 1));
        assert!(p.contains(2, 1));
        assert!(!p.contains(1, 0));
        assert!(!p.contains(99, 0));
    }

    #[test]
    fn pattern_empty_shapes() {
        for (r, c) in [(0, 0), (0, 5), (5, 0), (4, 4)] {
            let p = CsrPattern::empty(r, c);
            assert_eq!((p.rows(), p.cols(), p.nnz()), (r, c, 0));
            assert_eq!(p, CsrPattern::new(r, c, vec![0; r + 1], vec![]).unwrap());
        }
    }

    // ---- MaskedCsrMatrix construction ----

    #[test]
    fn valid_masked_matrix_constructs_and_exposes_accessors() {
        let m = fixture_3x3();
        assert_eq!((m.rows(), m.cols()), (3, 3));
        assert!(m.has_missing());
        assert_eq!(m.values().nnz(), 3);
        assert_eq!(m.missing().unwrap().nnz(), 5);
    }

    #[test]
    fn unmasked_has_no_missing() {
        let values = CsrMatrix::new(2, 2, vec![0, 1, 1], vec![1], vec![2.0_f64]).unwrap();
        let m = MaskedCsrMatrix::unmasked(values).unwrap();
        assert!(!m.has_missing());
        assert!(m.missing().is_none());
        assert_eq!(m.column_observed_counts(), vec![2, 2]);
    }

    #[test]
    fn shape_mismatch_is_refused_for_rows_and_cols() {
        let values = || CsrMatrix::new(3, 3, vec![0, 0, 0, 0], vec![], Vec::<f64>::new()).unwrap();
        let wrong_rows = MaskedCsrMatrix::new(values(), Some(CsrPattern::empty(2, 3))).unwrap_err();
        assert!(matches!(
            wrong_rows,
            SparseError::MaskShapeMismatch {
                matrix_rows: 3,
                matrix_cols: 3,
                mask_rows: 2,
                mask_cols: 3
            }
        ));
        let wrong_cols = MaskedCsrMatrix::new(values(), Some(CsrPattern::empty(3, 4))).unwrap_err();
        assert!(matches!(
            wrong_cols,
            SparseError::MaskShapeMismatch {
                mask_rows: 3,
                mask_cols: 4,
                ..
            }
        ));
    }

    #[test]
    fn non_disjoint_refusal_names_exact_cell() {
        // Value at (1, 2) is also marked missing; (0, 0) is a decoy that is fine.
        let values = CsrMatrix::new(2, 3, vec![0, 1, 2], vec![0, 2], vec![1.0, 2.0]).unwrap();
        let mask = CsrPattern::new(2, 3, vec![0, 1, 2], vec![1, 2]).unwrap();
        let err = MaskedCsrMatrix::new(values, Some(mask)).unwrap_err();
        assert!(matches!(
            err,
            SparseError::MaskNotDisjoint { row: 1, col: 2 }
        ));
    }

    #[test]
    fn disjoint_masks_across_rows_are_accepted() {
        // Shared column index in different rows is not a conflict.
        let values = CsrMatrix::new(2, 2, vec![0, 1, 1], vec![0], vec![1.0_f64]).unwrap();
        let mask = CsrPattern::new(2, 2, vec![0, 0, 1], vec![0]).unwrap();
        assert!(MaskedCsrMatrix::new(values, Some(mask)).is_ok());
    }

    // ---- observed counts ----

    #[test]
    fn column_observed_counts_subtract_missing() {
        assert_eq!(fixture_3x3().column_observed_counts(), vec![1, 1, 2]);
    }

    // ---- filter_columns ----

    #[test]
    fn filter_keep_all_is_identity() {
        let m = fixture_3x3();
        let (f, kept) = m.filter_columns(0).unwrap();
        assert_eq!(kept, vec![0, 1, 2]);
        assert_eq!(dense_oracle(&f), dense_oracle(&m));
        assert_eq!(f.missing(), m.missing());
    }

    #[test]
    fn filter_keep_subset_remaps_values_and_mask() {
        let m = fixture_3x3();
        let (f, kept) = m.filter_columns(2).unwrap();
        assert_eq!(kept, vec![2]);
        assert_eq!((f.rows(), f.cols()), (3, 1));
        // Only column 2 survives: value 3.0 at (0,0); mask (1,0) only.
        assert_eq!(f.values().offsets(), &[0, 1, 1, 1]);
        assert_eq!(f.values().col_indices(), &[0]);
        assert_eq!(f.values().values(), &[3.0]);
        assert_eq!(f.missing().unwrap().offsets(), &[0, 0, 1, 1]);
        assert_eq!(f.missing().unwrap().col_indices(), &[0]);
    }

    #[test]
    fn filter_with_gap_matches_dense_oracle() {
        let m = fixture_gap();
        assert_eq!(m.column_observed_counts(), vec![2, 0, 2]);
        let (f, kept) = m.filter_columns(1).unwrap();
        assert_eq!(kept, vec![0, 2]);
        let original = dense_oracle(&m);
        let filtered = dense_oracle(&f);
        for (r, row) in filtered.iter().enumerate() {
            for (j, cell) in row.iter().enumerate() {
                assert_eq!(*cell, original[r][kept[j]], "cell ({r}, {j})");
            }
        }
        assert_eq!(f.column_observed_counts(), vec![2, 2]);
    }

    #[test]
    fn filter_keep_none_yields_valid_empty_matrix() {
        let m = fixture_3x3();
        let (f, kept) = m.filter_columns(usize::MAX).unwrap();
        assert_eq!(kept, Vec::<usize>::new());
        assert_eq!((f.rows(), f.cols()), (3, 0));
        assert_eq!(f.values().nnz(), 0);
        assert_eq!(f.missing().unwrap().nnz(), 0);
        assert_eq!(f.column_observed_counts(), Vec::<usize>::new());
    }

    #[test]
    fn filter_unmasked_keeps_values_only() {
        let values =
            CsrMatrix::new(2, 3, vec![0, 2, 3], vec![0, 2, 1], vec![1.0_f64, 2.0, 3.0]).unwrap();
        let m = MaskedCsrMatrix::unmasked(values).unwrap();
        let (f, kept) = m.filter_columns(0).unwrap();
        assert_eq!(kept, vec![0, 1, 2]);
        assert!(!f.has_missing());
        assert_eq!(f.values().values(), &[1.0, 2.0, 3.0]);
    }

    // ---- column_means ----

    #[test]
    fn column_means_match_dense_oracle_exactly() {
        let m = fixture_3x3();
        // col0 observed: row0=1.0 (row1, row2 missing) -> 1.0
        // col1 observed: row1=5.0 (row0, row2 missing) -> 5.0
        // col2 observed: row0=3.0, row2=structural 0.0 (row1 missing) -> 1.5
        let means = m.column_means().unwrap();
        assert_eq!(means, vec![1.0, 5.0, 1.5]);

        let oracle = dense_oracle(&m);
        for c in 0..m.cols() {
            let cells: Vec<f64> = oracle.iter().filter_map(|row| row[c]).collect();
            let expected = cells.iter().sum::<f64>() / cells.len() as f64;
            assert!((means[c] - expected).abs() < 1e-12, "col {c}");
        }
    }

    #[test]
    fn column_means_without_mask_count_structural_zeros() {
        let values = CsrMatrix::new(2, 2, vec![0, 1, 1], vec![0], vec![4.0_f32]).unwrap();
        let m = MaskedCsrMatrix::unmasked(values).unwrap();
        assert_eq!(m.column_means().unwrap(), vec![2.0, 0.0]);
    }

    #[test]
    fn column_means_refuses_first_all_missing_column() {
        let err = fixture_gap().column_means().unwrap_err();
        assert!(matches!(err, SparseError::ColumnAllMissing { col: 1 }));
    }

    #[test]
    fn column_means_refuses_zero_row_matrix_with_columns() {
        // No rows means no observed cells in any column; the first column is named.
        let m = MaskedCsrMatrix::unmasked(
            CsrMatrix::new(0, 2, vec![0], vec![], Vec::<f64>::new()).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            m.column_means().unwrap_err(),
            SparseError::ColumnAllMissing { col: 0 }
        ));
    }
}
