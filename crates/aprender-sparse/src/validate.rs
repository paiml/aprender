//! CSR format invariant validation.
//!
//! Implements provable contract `sparse-spmv-v1.yaml` Phase: format_validation.
//! Invariant: offsets[0] == 0 && offsets[m] == nnz && offsets monotonically increasing.
//! Spec `BIO-CSR-001`: column indices are strictly increasing within every row.

use crate::SparseError;

/// Validate CSR format invariants per provable contract.
///
/// Total: every malformed input yields `Err`, never a panic (including
/// `rows == usize::MAX`, where `rows + 1` would overflow).
///
/// # Contract: sparse-spmv-v1.yaml / format_validation
///
/// Checks:
/// 1. `offsets.len() == rows + 1`
/// 2. `offsets[0] == 0`
/// 3. `offsets` is monotonically non-decreasing
/// 4. `offsets[rows] == col_indices.len() == values.len()`
/// 5. All column indices are in `[0, cols)`
/// 6. Within each row, column indices are strictly increasing
///    (`UnsortedColumnIndex` for a decrease, `DuplicateColumnIndex` for a repeat)
///
/// # Errors
///
/// Returns the first invariant violation found.
pub fn validate_csr_invariants(
    rows: usize,
    cols: usize,
    offsets: &[u32],
    col_indices: &[u32],
    values_len: usize,
) -> Result<(), SparseError> {
    validate_csr(rows, cols as u64, offsets, col_indices, values_len)
}

/// Convert to a narrower integer, or refuse naming the value and its position.
pub(crate) fn narrow<D: TryFrom<u64>>(
    what: &'static str,
    value: u64,
    position: usize,
) -> Result<D, SparseError> {
    D::try_from(value).map_err(|_| SparseError::DoesNotFit {
        what,
        value,
        position,
    })
}

/// The same checks for any offset and column-index width, compared as `u64`.
pub(crate) fn validate_csr<O: Copy + Into<u64>, I: Copy + Into<u64>>(
    rows: usize,
    cols: u64,
    offsets: &[O],
    col_indices: &[I],
    values_len: usize,
) -> Result<(), SparseError> {
    validate_offsets(rows, offsets, col_indices.len(), values_len)?;
    validate_column_bounds(cols, col_indices)?;
    validate_row_column_order(offsets, col_indices)
}

/// Check row offsets against a declared `nnz`, without the index arrays.
pub(crate) fn validate_offsets<O: Copy + Into<u64>>(
    rows: usize,
    offsets: &[O],
    nnz: usize,
    values_len: usize,
) -> Result<(), SparseError> {
    let at = |i: usize| -> u64 { offsets[i].into() };
    if rows.checked_add(1) != Some(offsets.len()) {
        return Err(SparseError::InvalidOffsetsLength {
            actual: offsets.len(),
            expected: rows.saturating_add(1),
        });
    }
    if at(0) != 0 {
        return Err(SparseError::NonZeroFirstOffset { value: at(0) });
    }
    for i in 0..rows {
        if at(i) > at(i + 1) {
            return Err(SparseError::NonMonotonicOffsets {
                index: i,
                value: at(i),
                next_index: i + 1,
                next_value: at(i + 1),
            });
        }
    }
    if at(rows) != nnz as u64 {
        return Err(SparseError::OffsetNnzMismatch {
            offset_last: at(rows),
            nnz,
        });
    }
    if nnz != values_len {
        return Err(SparseError::LengthMismatch {
            col_len: nnz,
            val_len: values_len,
        });
    }
    Ok(())
}

fn validate_column_bounds<I: Copy + Into<u64>>(
    cols: u64,
    col_indices: &[I],
) -> Result<(), SparseError> {
    for (i, &col) in col_indices.iter().enumerate() {
        let col: u64 = col.into();
        if col >= cols {
            return Err(SparseError::ColumnOutOfBounds {
                col,
                cols,
                position: i,
            });
        }
    }
    Ok(())
}

fn validate_row_column_order<O: Copy + Into<u64>, I: Copy + Into<u64>>(
    offsets: &[O],
    col_indices: &[I],
) -> Result<(), SparseError> {
    for (row, bounds) in offsets.windows(2).enumerate() {
        let start: usize = narrow("row offset", bounds[0].into(), row)?;
        let end: usize = narrow("row offset", bounds[1].into(), row + 1)?;
        for position in (start + 1)..end {
            let prev_col: u64 = col_indices[position - 1].into();
            let col: u64 = col_indices[position].into();
            if col < prev_col {
                return Err(SparseError::UnsortedColumnIndex {
                    row,
                    position,
                    prev_col,
                    col,
                });
            }
            if col == prev_col {
                return Err(SparseError::DuplicateColumnIndex { row, position, col });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Planted defect for one invariant: `(name, rows, cols, offsets, cols_idx, values_len)`.
    type Case = (&'static str, usize, usize, Vec<u32>, Vec<u32>, usize);

    fn run(case: &Case) -> Result<(), SparseError> {
        let (_, rows, cols, offsets, col_indices, values_len) = case;
        validate_csr_invariants(*rows, *cols, offsets, col_indices, *values_len)
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn adversarial_table_rejects_each_invariant() {
        type Check = fn(&SparseError) -> bool;
        let malformed: Vec<(Case, Check)> = vec![
            (("bad offsets length", 2, 2, vec![0, 1], vec![0], 1), |e| {
                matches!(
                    e,
                    SparseError::InvalidOffsetsLength {
                        actual: 2,
                        expected: 3
                    }
                )
            }),
            (("non-zero offsets[0]", 1, 2, vec![1, 2], vec![0], 1), |e| {
                matches!(e, SparseError::NonZeroFirstOffset { value: 1 })
            }),
            (
                ("non-monotonic offsets", 2, 2, vec![0, 2, 1], vec![0, 1], 2),
                |e| matches!(e, SparseError::NonMonotonicOffsets { index: 1, .. }),
            ),
            (
                ("offsets[rows] != nnz", 1, 2, vec![0, 1], vec![0, 1], 2),
                |e| {
                    matches!(
                        e,
                        SparseError::OffsetNnzMismatch {
                            offset_last: 1,
                            nnz: 2
                        }
                    )
                },
            ),
            (
                (
                    "col_indices/values length mismatch",
                    1,
                    2,
                    vec![0, 2],
                    vec![0, 1],
                    1,
                ),
                |e| {
                    matches!(
                        e,
                        SparseError::LengthMismatch {
                            col_len: 2,
                            val_len: 1
                        }
                    )
                },
            ),
            (
                ("column index >= cols", 1, 2, vec![0, 1], vec![2], 1),
                |e| {
                    matches!(
                        e,
                        SparseError::ColumnOutOfBounds {
                            col: 2,
                            cols: 2,
                            position: 0
                        }
                    )
                },
            ),
            (
                ("unsorted column in row", 1, 3, vec![0, 2], vec![2, 1], 2),
                |e| {
                    matches!(
                        e,
                        SparseError::UnsortedColumnIndex {
                            row: 0,
                            position: 1,
                            prev_col: 2,
                            col: 1
                        }
                    )
                },
            ),
            (
                (
                    "duplicate column in row",
                    2,
                    3,
                    vec![0, 0, 2],
                    vec![1, 1],
                    2,
                ),
                |e| {
                    matches!(
                        e,
                        SparseError::DuplicateColumnIndex {
                            row: 1,
                            position: 1,
                            col: 1
                        }
                    )
                },
            ),
        ];
        for (case, expect) in &malformed {
            let err = run(case).expect_err(case.0);
            assert!(expect(&err), "{}: wrong error {err:?}", case.0);
        }
    }

    #[test]
    fn valid_empty_matrices_pass() {
        let empties: Vec<Case> = vec![
            ("(0,0)", 0, 0, vec![0], vec![], 0),
            ("(0,5)", 0, 5, vec![0], vec![], 0),
            ("(5,0)", 5, 0, vec![0; 6], vec![], 0),
            ("(4,4) nnz=0", 4, 4, vec![0; 5], vec![], 0),
        ];
        for case in &empties {
            run(case).unwrap_or_else(|e| panic!("{}: {e:?}", case.0));
        }
    }

    #[test]
    fn sorted_rows_with_cross_row_decrease_pass() {
        // Row 0 ends at column 3, row 1 starts at column 0: sortedness is per row.
        let case: Case = ("cross-row", 2, 4, vec![0, 2, 4], vec![1, 3, 0, 2], 4);
        run(&case).expect("per-row sortedness must not compare across rows");
    }

    #[test]
    fn huge_row_count_is_rejected_without_overflow() {
        let err = validate_csr_invariants(usize::MAX, 1, &[0], &[], 0).expect_err("must refuse");
        assert!(matches!(
            err,
            SparseError::InvalidOffsetsLength { actual: 1, .. }
        ));
    }
}
