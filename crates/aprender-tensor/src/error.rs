//! Tensor error types.

use std::fmt;

/// Errors from tensor operations.
#[derive(Debug)]
pub enum TensorError {
    /// Shape mismatch for an operation.
    ShapeMismatch {
        /// Expected shape.
        expected: Vec<usize>,
        /// Actual shape.
        got: Vec<usize>,
    },

    /// Data length doesn't match shape.
    DataLengthMismatch {
        /// Data length.
        len: usize,
        /// Expected shape.
        shape: Vec<usize>,
        /// Product of shape dims.
        product: usize,
    },

    /// Invalid einsum subscript string.
    InvalidSubscript(String),

    /// Contracted dimensions don't match.
    ContractionDimensionMismatch {
        /// Index label.
        index: char,
        /// Size in tensor A.
        size_a: usize,
        /// Size in tensor B.
        size_b: usize,
    },

    /// The result has more elements than `usize` can count.
    TooLarge,
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            Self::DataLengthMismatch {
                len,
                shape,
                product,
            } => write!(
                f,
                "data length {len} does not match shape {shape:?} (product = {product})"
            ),
            Self::InvalidSubscript(s) => write!(f, "invalid einsum subscript: {s}"),
            Self::TooLarge => f.write_str("the result has more elements than usize can count"),
            Self::ContractionDimensionMismatch {
                index,
                size_a,
                size_b,
            } => write!(
                f,
                "contracted dimension mismatch: index '{index}' has size {size_a} in A but {size_b} in B"
            ),
        }
    }
}

impl std::error::Error for TensorError {}

#[cfg(test)]
mod tests {
    use super::TensorError;

    /// Pins the exact Display text of every variant so it cannot drift.
    #[test]
    fn display_text_of_every_variant_is_stable() {
        let cases: Vec<(TensorError, &str)> = vec![
            (
                TensorError::ShapeMismatch {
                    expected: vec![2, 3],
                    got: vec![3, 2],
                },
                "shape mismatch: expected [2, 3], got [3, 2]",
            ),
            (
                TensorError::DataLengthMismatch {
                    len: 5,
                    shape: vec![2, 3],
                    product: 6,
                },
                "data length 5 does not match shape [2, 3] (product = 6)",
            ),
            (
                TensorError::InvalidSubscript("ab->c".to_string()),
                "invalid einsum subscript: ab->c",
            ),
            (
                TensorError::ContractionDimensionMismatch {
                    index: 'k',
                    size_a: 4,
                    size_b: 5,
                },
                "contracted dimension mismatch: index 'k' has size 4 in A but 5 in B",
            ),
            (
                TensorError::TooLarge,
                "the result has more elements than usize can count",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
