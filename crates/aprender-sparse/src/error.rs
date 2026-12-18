//! Error types for sparse matrix operations.

use std::fmt;

/// Errors that can occur during sparse matrix construction or operations.
#[derive(Debug, Clone)]
pub enum SparseError {
    /// CSR offsets array has wrong length (expected rows + 1).
    InvalidOffsetsLength {
        /// Actual length of offsets array.
        actual: usize,
        /// Expected length (rows + 1).
        expected: usize,
    },

    /// CSR offsets are not monotonically non-decreasing.
    NonMonotonicOffsets {
        /// Index where violation occurs.
        index: usize,
        /// Value at the violating index.
        value: u64,
        /// Next index.
        next_index: usize,
        /// Value at next index.
        next_value: u64,
    },

    /// CSR offsets[0] must be 0.
    NonZeroFirstOffset {
        /// Actual value of offsets[0].
        value: u64,
    },

    /// CSR offsets[rows] must equal nnz.
    OffsetNnzMismatch {
        /// Value of offsets[rows].
        offset_last: u64,
        /// Expected nnz (length of values/col_indices).
        nnz: usize,
    },

    /// Column index out of bounds.
    ColumnOutOfBounds {
        /// The out-of-bounds column index.
        col: u64,
        /// Number of columns.
        cols: u64,
        /// Position in col_indices array.
        position: usize,
    },

    /// col_indices and values length mismatch.
    LengthMismatch {
        /// Length of col_indices.
        col_len: usize,
        /// Length of values.
        val_len: usize,
    },

    /// COO arrays have mismatched lengths.
    CooLengthMismatch {
        /// Length of row_indices.
        row_len: usize,
        /// Length of col_indices.
        col_len: usize,
        /// Length of values.
        val_len: usize,
    },

    /// COO row index out of bounds.
    RowOutOfBounds {
        /// The out-of-bounds row index.
        row: u32,
        /// Number of rows.
        rows: usize,
        /// Position in row_indices array.
        position: usize,
    },

    /// Dimension mismatch in SpMV.
    SpMVDimensionMismatch {
        /// Number of columns in the matrix.
        matrix_cols: usize,
        /// Length of x vector.
        x_len: usize,
    },

    /// Output dimension mismatch in SpMV.
    SpMVOutputDimensionMismatch {
        /// Number of rows in the matrix.
        matrix_rows: usize,
        /// Length of y vector.
        y_len: usize,
    },

    /// Column indices within a CSR row are not strictly increasing.
    UnsortedColumnIndex {
        /// Row containing the violation.
        row: usize,
        /// Absolute position in `col_indices` of the offending entry.
        position: usize,
        /// Column index of the preceding entry in the same row.
        prev_col: u64,
        /// Offending column index.
        col: u64,
    },

    /// The same column index appears twice within one CSR row.
    DuplicateColumnIndex {
        /// Row containing the duplicate.
        row: usize,
        /// Absolute position in `col_indices` of the second occurrence.
        position: usize,
        /// The duplicated column index.
        col: u64,
    },

    /// A 64-bit value does not fit the narrower type it is converted to.
    DoesNotFit {
        /// What is being narrowed: `row offset`, `column index` or `column count`.
        what: &'static str,
        /// The value that does not fit.
        value: u64,
        /// Its position in the source array (0 for a scalar).
        position: usize,
    },

    /// A missing-value mask does not have the same shape as the value matrix.
    MaskShapeMismatch {
        /// Rows of the value matrix.
        matrix_rows: usize,
        /// Columns of the value matrix.
        matrix_cols: usize,
        /// Rows of the mask.
        mask_rows: usize,
        /// Columns of the mask.
        mask_cols: usize,
    },

    /// A cell is both stored as a value and marked as missing.
    MaskNotDisjoint {
        /// Row of the shared cell.
        row: usize,
        /// Column of the shared cell.
        col: u32,
    },

    /// A column has no observed cells, so its mean is undefined.
    ColumnAllMissing {
        /// First column with zero observed cells.
        col: usize,
    },
}

impl fmt::Display for SparseError {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOffsetsLength { actual, expected } => {
                write!(f, "CSR offsets length {actual} != rows + 1 ({expected})")
            }
            Self::NonMonotonicOffsets {
                index,
                value,
                next_index,
                next_value,
            } => write!(
                f,
                "CSR offsets not monotonic at index {index}: offsets[{index}]={value} > offsets[{next_index}]={next_value}"
            ),
            Self::NonZeroFirstOffset { value } => {
                write!(f, "CSR offsets[0] = {value}, expected 0")
            }
            Self::OffsetNnzMismatch { offset_last, nnz } => {
                write!(f, "CSR offsets[rows] = {offset_last} != nnz ({nnz})")
            }
            Self::ColumnOutOfBounds {
                col,
                cols,
                position,
            } => write!(
                f,
                "Column index {col} >= cols ({cols}) at position {position}"
            ),
            Self::LengthMismatch { col_len, val_len } => write!(
                f,
                "col_indices length {col_len} != values length {val_len}"
            ),
            Self::CooLengthMismatch {
                row_len,
                col_len,
                val_len,
            } => write!(
                f,
                "COO arrays have mismatched lengths: row_indices={row_len}, col_indices={col_len}, values={val_len}"
            ),
            Self::RowOutOfBounds {
                row,
                rows,
                position,
            } => write!(
                f,
                "Row index {row} >= rows ({rows}) at position {position}"
            ),
            Self::SpMVDimensionMismatch {
                matrix_cols,
                x_len,
            } => write!(
                f,
                "SpMV dimension mismatch: matrix cols={matrix_cols}, x length={x_len}"
            ),
            Self::SpMVOutputDimensionMismatch {
                matrix_rows,
                y_len,
            } => write!(
                f,
                "SpMV output dimension mismatch: matrix rows={matrix_rows}, y length={y_len}"
            ),
            Self::UnsortedColumnIndex {
                row,
                position,
                prev_col,
                col,
            } => write!(
                f,
                "CSR row {row}: column index {col} at position {position} is less than previous column {prev_col}"
            ),
            Self::DuplicateColumnIndex {
                row,
                position,
                col,
            } => write!(
                f,
                "CSR row {row}: duplicate column index {col} at position {position}"
            ),
            Self::DoesNotFit {
                what,
                value,
                position,
            } => write!(
                f,
                "{what} {value} at position {position} does not fit the narrower type"
            ),
            Self::MaskShapeMismatch {
                matrix_rows,
                matrix_cols,
                mask_rows,
                mask_cols,
            } => write!(
                f,
                "mask shape {mask_rows}x{mask_cols} does not match matrix shape {matrix_rows}x{matrix_cols}"
            ),
            Self::MaskNotDisjoint { row, col } => write!(
                f,
                "cell ({row}, {col}) is both a stored value and marked missing"
            ),
            Self::ColumnAllMissing { col } => {
                write!(f, "column {col} has no observed cells")
            }
        }
    }
}

impl std::error::Error for SparseError {}

#[cfg(test)]
mod tests {
    use super::SparseError;

    /// Pins the exact Display text of every variant so it cannot drift.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn display_text_of_every_variant_is_stable() {
        let cases: Vec<(SparseError, &str)> = vec![
            (
                SparseError::InvalidOffsetsLength {
                    actual: 3,
                    expected: 5,
                },
                "CSR offsets length 3 != rows + 1 (5)",
            ),
            (
                SparseError::NonMonotonicOffsets {
                    index: 1,
                    value: 7,
                    next_index: 2,
                    next_value: 4,
                },
                "CSR offsets not monotonic at index 1: offsets[1]=7 > offsets[2]=4",
            ),
            (
                SparseError::NonZeroFirstOffset { value: 2 },
                "CSR offsets[0] = 2, expected 0",
            ),
            (
                SparseError::OffsetNnzMismatch {
                    offset_last: 6,
                    nnz: 5,
                },
                "CSR offsets[rows] = 6 != nnz (5)",
            ),
            (
                SparseError::ColumnOutOfBounds {
                    col: 9,
                    cols: 4,
                    position: 2,
                },
                "Column index 9 >= cols (4) at position 2",
            ),
            (
                SparseError::LengthMismatch {
                    col_len: 3,
                    val_len: 4,
                },
                "col_indices length 3 != values length 4",
            ),
            (
                SparseError::CooLengthMismatch {
                    row_len: 1,
                    col_len: 2,
                    val_len: 3,
                },
                "COO arrays have mismatched lengths: row_indices=1, col_indices=2, values=3",
            ),
            (
                SparseError::RowOutOfBounds {
                    row: 8,
                    rows: 3,
                    position: 1,
                },
                "Row index 8 >= rows (3) at position 1",
            ),
            (
                SparseError::SpMVDimensionMismatch {
                    matrix_cols: 4,
                    x_len: 5,
                },
                "SpMV dimension mismatch: matrix cols=4, x length=5",
            ),
            (
                SparseError::SpMVOutputDimensionMismatch {
                    matrix_rows: 4,
                    y_len: 5,
                },
                "SpMV output dimension mismatch: matrix rows=4, y length=5",
            ),
            (
                SparseError::UnsortedColumnIndex {
                    row: 2,
                    position: 7,
                    prev_col: 5,
                    col: 3,
                },
                "CSR row 2: column index 3 at position 7 is less than previous column 5",
            ),
            (
                SparseError::DuplicateColumnIndex {
                    row: 2,
                    position: 7,
                    col: 3,
                },
                "CSR row 2: duplicate column index 3 at position 7",
            ),
            (
                SparseError::DoesNotFit {
                    what: "column index",
                    value: 5_000_000_000,
                    position: 1,
                },
                "column index 5000000000 at position 1 does not fit the narrower type",
            ),
            (
                SparseError::MaskShapeMismatch {
                    matrix_rows: 3,
                    matrix_cols: 4,
                    mask_rows: 5,
                    mask_cols: 6,
                },
                "mask shape 5x6 does not match matrix shape 3x4",
            ),
            (
                SparseError::MaskNotDisjoint { row: 1, col: 2 },
                "cell (1, 2) is both a stored value and marked missing",
            ),
            (
                SparseError::ColumnAllMissing { col: 3 },
                "column 3 has no observed cells",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
