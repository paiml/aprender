//! Deterministic exact k-nearest-neighbour graph over dense row embeddings.
//!
//! Builds an `n x n` CSR matrix whose row `i` stores the squared Euclidean
//! distances from row `i` to its `k` nearest OTHER rows. Ties in distance go
//! to the lower row index, and column indices are sorted ascending per row.

use crate::csr::CsrMatrix;
use crate::error::SparseError;

/// Errors from [`knn_graph`].
#[derive(Debug, thiserror::Error)]
pub enum KnnError {
    /// `n_rows` is zero.
    #[error("n_rows must be >= 1")]
    NoRows,
    /// `dim` is zero.
    #[error("dim must be >= 1")]
    ZeroDim,
    /// `k` is zero.
    #[error("k must be >= 1")]
    ZeroK,
    /// `k` is not smaller than `n_rows`.
    #[error("k ({k}) must be < n_rows ({n_rows})")]
    KTooLarge {
        /// Requested neighbour count.
        k: usize,
        /// Number of rows.
        n_rows: usize,
    },
    /// The embedding length is not `n_rows * dim`.
    #[error("embedding length {len} != n_rows * dim ({expected})")]
    LengthMismatch {
        /// Actual embedding length.
        len: usize,
        /// Expected length `n_rows * dim`.
        expected: usize,
    },
    /// An element is NaN or infinite.
    #[error("non-finite embedding element at index {index}")]
    NonFinite {
        /// Index of the first non-finite element.
        index: usize,
    },
    /// `n_rows * k` does not fit the u32 CSR index space.
    #[error("graph too large for u32 CSR indices")]
    TooLarge,
    /// CSR construction failed.
    #[error(transparent)]
    Sparse(#[from] SparseError),
}

fn sq_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Build the exact k-NN squared-distance graph (see module docs).
///
/// # Errors
///
/// Refuses `n_rows == 0`, `dim == 0`, `k == 0`, `k >= n_rows`, a length other
/// than `n_rows * dim`, and any non-finite element (reporting the first index).
pub fn knn_graph(
    embedding: &[f32],
    n_rows: usize,
    dim: usize,
    k: usize,
) -> Result<CsrMatrix<f32>, KnnError> {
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
    let expected = n_rows.checked_mul(dim).ok_or(KnnError::TooLarge)?;
    if embedding.len() != expected {
        return Err(KnnError::LengthMismatch {
            len: embedding.len(),
            expected,
        });
    }
    if let Some(index) = embedding.iter().position(|v| !v.is_finite()) {
        return Err(KnnError::NonFinite { index });
    }
    // n_rows <= n_rows * k <= u32::MAX, so every column index fits u32.
    let nnz = n_rows
        .checked_mul(k)
        .filter(|&z| z <= u32::MAX as usize)
        .ok_or(KnnError::TooLarge)?;

    let rows: Vec<&[f32]> = embedding.chunks_exact(dim).collect();
    let mut offsets = Vec::with_capacity(n_rows + 1);
    let mut col_indices = Vec::with_capacity(nnz);
    let mut values = Vec::with_capacity(nnz);
    offsets.push(0u32);
    for (i, row_i) in rows.iter().enumerate() {
        let mut cand: Vec<(f32, usize)> = rows
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(j, row_j)| (sq_dist(row_i, row_j), j))
            .collect();
        cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        cand.truncate(k);
        cand.sort_unstable_by_key(|&(_, j)| j);
        for (d, j) in cand {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::validate_csr_invariants;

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
}
