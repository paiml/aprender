//! Solver error types.

use std::fmt;

/// Errors from solver operations.
#[derive(Debug)]
pub enum SolverError {
    /// Matrix is not square.
    NotSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },

    /// Matrix is singular (zero pivot encountered).
    SingularMatrix(usize),

    /// Matrix is not positive definite.
    NotPositiveDefinite(usize),

    /// Dimension mismatch in solve operation.
    DimensionMismatch {
        /// Matrix dimension.
        matrix_n: usize,
        /// RHS vector length.
        rhs_len: usize,
    },

    /// SVD dimension mismatch.
    SvdDimensionMismatch {
        /// Rows.
        m: usize,
        /// Columns.
        n: usize,
    },

    /// QR dimension mismatch.
    QrNotTallSkinny {
        /// Rows.
        m: usize,
        /// Columns.
        n: usize,
    },

    /// Invalid input parameter.
    InvalidInput {
        /// Reason for invalidity.
        reason: &'static str,
    },

    /// Buffer length mismatch for BLAS operations.
    BufferLengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
        /// Matrix rows.
        rows: usize,
        /// Matrix cols.
        cols: usize,
    },
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { rows, cols } => {
                write!(f, "matrix must be square: got {rows}x{cols}")
            }
            Self::SingularMatrix(pos) => {
                write!(f, "singular matrix: zero pivot at position {pos}")
            }
            Self::NotPositiveDefinite(pos) => write!(
                f,
                "matrix is not positive definite: non-positive diagonal at position {pos}"
            ),
            Self::DimensionMismatch { matrix_n, rhs_len } => write!(
                f,
                "dimension mismatch: matrix is {matrix_n}x{matrix_n}, rhs has {rhs_len} elements"
            ),
            Self::SvdDimensionMismatch { m, n } => write!(
                f,
                "SVD: matrix is {m}x{n}, but output buffers have wrong dimensions"
            ),
            Self::QrNotTallSkinny { m, n } => {
                write!(f, "QR: matrix is {m}x{n} (requires m >= n)")
            }
            Self::InvalidInput { reason } => write!(f, "invalid input: {reason}"),
            Self::BufferLengthMismatch {
                expected,
                got,
                rows,
                cols,
            } => write!(
                f,
                "buffer length {got} does not match expected {expected} for {rows}x{cols} matrix"
            ),
        }
    }
}

impl std::error::Error for SolverError {}

#[cfg(test)]
mod tests {
    use super::SolverError;

    /// Pins the exact Display text of every variant so it cannot drift.
    #[test]
    fn display_text_of_every_variant_is_stable() {
        let cases: Vec<(SolverError, &str)> = vec![
            (
                SolverError::NotSquare { rows: 2, cols: 3 },
                "matrix must be square: got 2x3",
            ),
            (
                SolverError::SingularMatrix(4),
                "singular matrix: zero pivot at position 4",
            ),
            (
                SolverError::NotPositiveDefinite(1),
                "matrix is not positive definite: non-positive diagonal at position 1",
            ),
            (
                SolverError::DimensionMismatch {
                    matrix_n: 3,
                    rhs_len: 5,
                },
                "dimension mismatch: matrix is 3x3, rhs has 5 elements",
            ),
            (
                SolverError::SvdDimensionMismatch { m: 4, n: 2 },
                "SVD: matrix is 4x2, but output buffers have wrong dimensions",
            ),
            (
                SolverError::QrNotTallSkinny { m: 2, n: 4 },
                "QR: matrix is 2x4 (requires m >= n)",
            ),
            (
                SolverError::InvalidInput { reason: "empty" },
                "invalid input: empty",
            ),
            (
                SolverError::BufferLengthMismatch {
                    expected: 6,
                    got: 5,
                    rows: 2,
                    cols: 3,
                },
                "buffer length 5 does not match expected 6 for 2x3 matrix",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
