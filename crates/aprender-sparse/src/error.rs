//! Error types for sparse matrix operations.

/// Errors that can occur during sparse matrix construction or operations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum SparseError {
    /// CSR offsets array has wrong length (expected rows + 1).
    #[error("CSR offsets length {actual} != rows + 1 ({expected})")]
    InvalidOffsetsLength {
        /// Actual length of offsets array.
        actual: usize,
        /// Expected length (rows + 1).
        expected: usize,
    },

    /// CSR offsets are not monotonically non-decreasing.
    #[error("CSR offsets not monotonic at index {index}: offsets[{index}]={value} > offsets[{next_index}]={next_value}")]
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
    #[error("CSR offsets[0] = {value}, expected 0")]
    NonZeroFirstOffset {
        /// Actual value of offsets[0].
        value: u64,
    },

    /// CSR offsets[rows] must equal nnz.
    #[error("CSR offsets[rows] = {offset_last} != nnz ({nnz})")]
    OffsetNnzMismatch {
        /// Value of offsets[rows].
        offset_last: u64,
        /// Expected nnz (length of values/col_indices).
        nnz: usize,
    },

    /// Column index out of bounds.
    #[error("Column index {col} >= cols ({cols}) at position {position}")]
    ColumnOutOfBounds {
        /// The out-of-bounds column index.
        col: u64,
        /// Number of columns.
        cols: u64,
        /// Position in col_indices array.
        position: usize,
    },

    /// col_indices and values length mismatch.
    #[error("col_indices length {col_len} != values length {val_len}")]
    LengthMismatch {
        /// Length of col_indices.
        col_len: usize,
        /// Length of values.
        val_len: usize,
    },

    /// COO arrays have mismatched lengths.
    #[error("COO arrays have mismatched lengths: row_indices={row_len}, col_indices={col_len}, values={val_len}")]
    CooLengthMismatch {
        /// Length of row_indices.
        row_len: usize,
        /// Length of col_indices.
        col_len: usize,
        /// Length of values.
        val_len: usize,
    },

    /// COO row index out of bounds.
    #[error("Row index {row} >= rows ({rows}) at position {position}")]
    RowOutOfBounds {
        /// The out-of-bounds row index.
        row: u32,
        /// Number of rows.
        rows: usize,
        /// Position in row_indices array.
        position: usize,
    },

    /// Dimension mismatch in SpMV.
    #[error("SpMV dimension mismatch: matrix cols={matrix_cols}, x length={x_len}")]
    SpMVDimensionMismatch {
        /// Number of columns in the matrix.
        matrix_cols: usize,
        /// Length of x vector.
        x_len: usize,
    },

    /// Output dimension mismatch in SpMV.
    #[error("SpMV output dimension mismatch: matrix rows={matrix_rows}, y length={y_len}")]
    SpMVOutputDimensionMismatch {
        /// Number of rows in the matrix.
        matrix_rows: usize,
        /// Length of y vector.
        y_len: usize,
    },

    /// Column indices within a CSR row are not strictly increasing.
    #[error("CSR row {row}: column index {col} at position {position} is less than previous column {prev_col}")]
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
    #[error("CSR row {row}: duplicate column index {col} at position {position}")]
    DuplicateColumnIndex {
        /// Row containing the duplicate.
        row: usize,
        /// Absolute position in `col_indices` of the second occurrence.
        position: usize,
        /// The duplicated column index.
        col: u64,
    },

    /// A 64-bit value does not fit the narrower type it is converted to.
    #[error("{what} {value} at position {position} does not fit the narrower type")]
    DoesNotFit {
        /// What is being narrowed: `row offset`, `column index` or `column count`.
        what: &'static str,
        /// The value that does not fit.
        value: u64,
        /// Its position in the source array (0 for a scalar).
        position: usize,
    },

    /// A missing-value mask does not have the same shape as the value matrix.
    #[error("mask shape {mask_rows}x{mask_cols} does not match matrix shape {matrix_rows}x{matrix_cols}")]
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
    #[error("cell ({row}, {col}) is both a stored value and marked missing")]
    MaskNotDisjoint {
        /// Row of the shared cell.
        row: usize,
        /// Column of the shared cell.
        col: u32,
    },

    /// A column has no observed cells, so its mean is undefined.
    #[error("column {col} has no observed cells")]
    ColumnAllMissing {
        /// First column with zero observed cells.
        col: usize,
    },
}
