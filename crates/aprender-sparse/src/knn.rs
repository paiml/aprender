//! Deterministic exact k-nearest-neighbour graph over dense row embeddings.
//!
//! Builds an `n x n` CSR matrix whose row `i` stores the squared Euclidean
//! distances from row `i` to its `k` nearest OTHER rows. Ties in distance go
//! to the lower row index, and column indices are sorted ascending per row.

use crate::csr::CsrMatrix;
use crate::error::SparseError;

/// Errors from [`knn_graph`].
#[derive(Debug)]
pub enum KnnError {
    /// `n_rows` is zero.
    NoRows,
    /// `dim` is zero.
    ZeroDim,
    /// `k` is zero.
    ZeroK,
    /// `k` is not smaller than `n_rows`.
    KTooLarge {
        /// Requested neighbour count.
        k: usize,
        /// Number of rows.
        n_rows: usize,
    },
    /// The embedding length is not `n_rows * dim`.
    LengthMismatch {
        /// Actual embedding length.
        len: usize,
        /// Expected length `n_rows * dim`.
        expected: usize,
    },
    /// An element is NaN or infinite.
    NonFinite {
        /// Index of the first non-finite element.
        index: usize,
    },
    /// `n_rows * dim` overflows `usize`, so no embedding can match it.
    ShapeOverflow,
    /// `n_rows * k` does not fit the u32 CSR index space.
    TooLarge,
    /// A squared distance overflowed to infinity for finite inputs.
    DistanceOverflow {
        /// Row whose distances overflowed.
        row: usize,
    },
    /// CSR construction failed.
    Sparse(SparseError),
}

impl std::fmt::Display for KnnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoRows => write!(f, "n_rows must be >= 1"),
            Self::ZeroDim => write!(f, "dim must be >= 1"),
            Self::ZeroK => write!(f, "k must be >= 1"),
            Self::KTooLarge { k, n_rows } => write!(f, "k ({k}) must be < n_rows ({n_rows})"),
            Self::LengthMismatch { len, expected } => {
                write!(f, "embedding length {len} != n_rows * dim ({expected})")
            }
            Self::NonFinite { index } => {
                write!(f, "non-finite embedding element at index {index}")
            }
            Self::ShapeOverflow => write!(f, "n_rows * dim overflows usize"),
            Self::TooLarge => write!(f, "graph too large for u32 CSR indices"),
            Self::DistanceOverflow { row } => write!(
                f,
                "squared distance overflowed to a non-finite value at row {row}"
            ),
            // `#[error(transparent)]`: forward Display to the inner error.
            Self::Sparse(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for KnnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            // `#[error(transparent)]`: forward `source()` to the inner error.
            Self::Sparse(e) => std::error::Error::source(e),
            _ => None,
        }
    }
}

impl From<SparseError> for KnnError {
    fn from(e: SparseError) -> Self {
        Self::Sparse(e)
    }
}

fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Build the exact k-NN squared-distance graph (see module docs).
///
/// # Errors
///
/// Refuses `n_rows == 0`, `dim == 0`, `k == 0`, `k >= n_rows`, a length other
/// than `n_rows * dim`, any non-finite element (reporting the first index), a
/// shape or `n_rows * k` that overflows its index type, and a squared distance
/// that overflows to infinity for finite inputs.
pub fn knn_graph(
    embedding: &[f32],
    n_rows: usize,
    dim: usize,
    k: usize,
) -> Result<CsrMatrix<f32>, KnnError> {
    validate_shape(embedding, n_rows, dim, k)?;
    // n_rows <= n_rows * k <= u32::MAX, so every column index fits u32.
    let nnz = n_rows
        .checked_mul(k)
        .filter(|&z| u32::try_from(z).is_ok())
        .ok_or(KnnError::TooLarge)?;

    let rows: Vec<&[f32]> = embedding.chunks_exact(dim).collect();
    let mut offsets = Vec::with_capacity(n_rows + 1);
    let mut col_indices = Vec::with_capacity(nnz);
    let mut values = Vec::with_capacity(nnz);
    offsets.push(0u32);
    for i in 0..rows.len() {
        for (d, j) in nearest_row(&rows, i, k)? {
            col_indices.push(j as u32);
            values.push(d);
        }
        offsets.push(col_indices.len() as u32);
    }
    Ok(CsrMatrix::new(
        n_rows,
        n_rows,
        offsets,
        col_indices,
        values,
    )?)
}

/// Refuse every invalid argument combination before any distance work.
fn validate_shape(embedding: &[f32], n_rows: usize, dim: usize, k: usize) -> Result<(), KnnError> {
    if n_rows == 0 {
        return Err(KnnError::NoRows);
    }
    if dim == 0 {
        return Err(KnnError::ZeroDim);
    }
    if k == 0 {
        return Err(KnnError::ZeroK);
    }
    if k >= n_rows {
        return Err(KnnError::KTooLarge { k, n_rows });
    }
    let expected = n_rows.checked_mul(dim).ok_or(KnnError::ShapeOverflow)?;
    if embedding.len() != expected {
        return Err(KnnError::LengthMismatch {
            len: embedding.len(),
            expected,
        });
    }
    if let Some(index) = embedding.iter().position(|v| !v.is_finite()) {
        return Err(KnnError::NonFinite { index });
    }
    Ok(())
}

/// The `k` nearest other rows of row `i`, as `(squared distance, index)`,
/// sorted by ascending index.
fn nearest_row(rows: &[&[f32]], i: usize, k: usize) -> Result<Vec<(f32, usize)>, KnnError> {
    let mut cand: Vec<(f32, usize)> = rows
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != i)
        .map(|(j, row_j)| (sq_dist(rows[i], row_j), j))
        .collect();
    if cand.iter().any(|(d, _)| !d.is_finite()) {
        return Err(KnnError::DistanceOverflow { row: i });
    }
    cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    cand.truncate(k);
    cand.sort_unstable_by_key(|&(_, j)| j);
    Ok(cand)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::validate_csr_invariants;

    /// Pins the exact Display text of every `KnnError` variant so it cannot drift.
    #[test]
    fn knn_error_display_text_of_every_variant_is_stable() {
        let inner = SparseError::ColumnAllMissing { col: 3 };
        let cases: Vec<(KnnError, &str)> = vec![
            (KnnError::NoRows, "n_rows must be >= 1"),
            (KnnError::ZeroDim, "dim must be >= 1"),
            (KnnError::ZeroK, "k must be >= 1"),
            (
                KnnError::KTooLarge { k: 5, n_rows: 4 },
                "k (5) must be < n_rows (4)",
            ),
            (
                KnnError::LengthMismatch {
                    len: 7,
                    expected: 8,
                },
                "embedding length 7 != n_rows * dim (8)",
            ),
            (
                KnnError::NonFinite { index: 2 },
                "non-finite embedding element at index 2",
            ),
            (KnnError::ShapeOverflow, "n_rows * dim overflows usize"),
            (KnnError::TooLarge, "graph too large for u32 CSR indices"),
            (
                KnnError::DistanceOverflow { row: 6 },
                "squared distance overflowed to a non-finite value at row 6",
            ),
            (
                KnnError::from(inner.clone()),
                "column 3 has no observed cells",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            let as_dyn: &dyn std::error::Error = &err;
            assert!(as_dyn.source().is_none());
        }
        assert!(matches!(
            KnnError::from(inner),
            KnnError::Sparse(SparseError::ColumnAllMissing { col: 3 })
        ));
    }

    #[test]
    fn knn_collinear_points_hand_computed() {
        // Points at x = 0, 1, 3, 6 with k = 2.
        let g = knn_graph(&[0.0, 1.0, 3.0, 6.0], 4, 1, 2).expect("valid input");
        assert_eq!(g.offsets(), &[0, 2, 4, 6, 8]);
        assert_eq!(g.col_indices(), &[1, 2, 0, 2, 0, 1, 1, 2]);
        assert_eq!(g.values(), &[1.0, 9.0, 1.0, 4.0, 9.0, 4.0, 25.0, 9.0]);
    }

    #[test]
    fn knn_tie_picks_lower_index() {
        // Row 0 is equidistant (distance 1) from rows 1 and 2; k = 1 keeps 1.
        let g = knn_graph(&[0.0, 1.0, -1.0], 3, 1, 1).expect("valid input");
        assert_eq!(g.col_indices()[0], 1);
        assert_eq!(g.values()[0], 1.0);
    }

    #[test]
    fn knn_is_deterministic() {
        let data = [0.5, 2.0, -1.0, 2.0, 0.5, 0.5, 3.0, -2.0];
        let a = knn_graph(&data, 4, 2, 2).expect("valid input");
        let b = knn_graph(&data, 4, 2, 2).expect("valid input");
        assert_eq!(a.offsets(), b.offsets());
        assert_eq!(a.col_indices(), b.col_indices());
        assert_eq!(a.values(), b.values());
    }

    #[test]
    fn knn_output_passes_csr_invariants() {
        let g = knn_graph(&[0.0, 1.0, 3.0, 6.0], 4, 1, 2).expect("valid input");
        validate_csr_invariants(4, 4, g.offsets(), g.col_indices(), g.nnz())
            .expect("CSR invariants hold");
    }

    #[test]
    fn knn_refuses_zero_k() {
        let r = knn_graph(&[0.0, 1.0, 2.0], 3, 1, 0);
        assert!(matches!(r, Err(KnnError::ZeroK)));
    }

    #[test]
    fn knn_refuses_k_not_below_n_rows() {
        let r = knn_graph(&[0.0, 1.0, 2.0], 3, 1, 3);
        assert!(matches!(r, Err(KnnError::KTooLarge { k: 3, n_rows: 3 })));
    }

    #[test]
    fn knn_refuses_zero_dim() {
        let r = knn_graph(&[], 3, 0, 1);
        assert!(matches!(r, Err(KnnError::ZeroDim)));
    }

    #[test]
    fn knn_refuses_zero_rows() {
        let r = knn_graph(&[], 0, 1, 1);
        assert!(matches!(r, Err(KnnError::NoRows)));
    }

    #[test]
    fn knn_refuses_length_mismatch() {
        let r = knn_graph(&[0.0, 1.0, 2.0], 3, 2, 1);
        assert!(matches!(
            r,
            Err(KnnError::LengthMismatch {
                len: 3,
                expected: 6
            })
        ));
    }

    #[test]
    fn knn_refuses_non_finite_with_first_index() {
        let r = knn_graph(&[1.0, f32::NAN, f32::INFINITY], 3, 1, 1);
        assert!(matches!(r, Err(KnnError::NonFinite { index: 1 })));
    }

    #[test]
    fn knn_refuses_shape_overflow() {
        let r = knn_graph(&[], usize::MAX / 2 + 1, 2, 1);
        assert!(matches!(r, Err(KnnError::ShapeOverflow)));
    }

    #[test]
    fn knn_refuses_nnz_beyond_u32_index_space() {
        // n * k = 70000 * 69999 > u32::MAX; refused before any distance work.
        let r = knn_graph(&vec![0.0f32; 70_000], 70_000, 1, 69_999);
        assert!(matches!(r, Err(KnnError::TooLarge)));
    }

    #[test]
    fn knn_refuses_distance_overflow_for_finite_inputs() {
        // (1e20 - -1e20)^2 = 4e40 exceeds f32::MAX and becomes infinite.
        let r = knn_graph(&[1e20, 0.0, -1e20], 3, 1, 1);
        assert!(matches!(r, Err(KnnError::DistanceOverflow { row: 0 })));
    }
}
