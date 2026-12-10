//! CSR with 64-bit row offsets (APR-BIO-NB-001 section 12).

use crate::csr::CsrMatrix;
use crate::error::SparseError;
use crate::validate::{narrow, validate_csr};

/// A column-index type: `u32` or `u64`.
pub trait ColIndex: Copy + From<u32> + Into<u64> {}
impl ColIndex for u32 {}
impl ColIndex for u64 {}

/// CSR matrix with `u64` row offsets, a `u64` column count and `u32` (default)
/// or `u64` column indices. Holds the same invariants as [`CsrMatrix`], whose
/// `u32` offsets stop at 2^32 - 1 stored entries.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix64<T, I = u32> {
    rows: usize,
    cols: u64,
    offsets: Vec<u64>,
    col_indices: Vec<I>,
    values: Vec<T>,
}

impl<T: Clone + Default, I: ColIndex> CsrMatrix64<T, I> {
    /// Create a matrix with full CSR validation.
    ///
    /// # Errors
    ///
    /// Returns the first CSR invariant violation found.
    pub fn new(
        rows: usize,
        cols: u64,
        offsets: Vec<u64>,
        col_indices: Vec<I>,
        values: Vec<T>,
    ) -> Result<Self, SparseError> {
        validate_csr(rows, cols, &offsets, &col_indices, values.len())?;
        Ok(Self {
            rows,
            cols,
            offsets,
            col_indices,
            values,
        })
    }

    /// Widen a `u32` matrix.
    ///
    /// # Errors
    ///
    /// Any CSR invariant violation in `m`: [`CsrMatrix::from_coo`] does not
    /// validate, so its result can hold a duplicate column.
    pub fn from_narrow(m: &CsrMatrix<T>) -> Result<Self, SparseError> {
        let offsets = m.offsets().iter().map(|&o| u64::from(o)).collect();
        let col_indices = m.col_indices().iter().map(|&c| I::from(c)).collect();
        let values = m.values().to_vec();
        Self::new(m.rows(), m.cols() as u64, offsets, col_indices, values)
    }

    /// Narrow to a `u32` matrix.
    ///
    /// # Errors
    ///
    /// [`SparseError::DoesNotFit`] for the first row offset or column index past
    /// `u32::MAX`, or a column count past `usize::MAX`.
    pub fn to_narrow(&self) -> Result<CsrMatrix<T>, SparseError> {
        let cols = narrow("column count", self.cols, 0)?;
        let offsets = narrow_all("row offset", &self.offsets)?;
        let col_indices = narrow_all("column index", &self.col_indices)?;
        CsrMatrix::new(self.rows, cols, offsets, col_indices, self.values.clone())
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub fn cols(&self) -> u64 {
        self.cols
    }

    /// Row offsets (len = rows + 1).
    #[must_use]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Column indices (len = nnz), strictly increasing within each row.
    #[must_use]
    pub fn col_indices(&self) -> &[I] {
        &self.col_indices
    }

    /// Stored values (len = nnz).
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }
}

fn narrow_all<S: Copy + Into<u64>>(what: &'static str, v: &[S]) -> Result<Vec<u32>, SparseError> {
    let items = v.iter().enumerate();
    items.map(|(i, &x)| narrow(what, x.into(), i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validate::validate_offsets;
    use crate::CooMatrix;

    const PAST: u64 = 1 << 32;

    fn one_row(cols: u64, idx: Vec<u64>) -> Result<CsrMatrix64<u8, u64>, SparseError> {
        let values = vec![1; idx.len()];
        CsrMatrix64::new(1, cols, vec![0, idx.len() as u64], idx, values)
    }

    #[test]
    fn offsets_past_u32_validate_against_a_declared_nnz() {
        let nnz = usize::try_from(PAST + 5).expect("64-bit host");
        validate_offsets(3, &[0, PAST - 1, PAST, PAST + 5], nnz, nnz).expect("valid offsets");
        // Equal to the last offset modulo 2^32, so a u32 comparison accepts it.
        let err = validate_offsets(1, &[0, PAST + 5], 5, 5).unwrap_err();
        assert!(
            matches!(err, SparseError::OffsetNnzMismatch { offset_last, nnz: 5 } if offset_last == PAST + 5),
            "{err:?}"
        );
    }

    #[test]
    fn the_constructor_compares_offsets_in_64_bits() {
        // [0, 2^32, 1] is [0, 0, 1] in u32, which is monotone and ends at nnz.
        let new = |rows, offsets| CsrMatrix64::<u8>::new(rows, 4, offsets, vec![3], vec![1]);
        let err = new(2, vec![0, PAST, 1]).unwrap_err();
        assert!(
            matches!(err, SparseError::NonMonotonicOffsets { index: 1, value, next_value: 1, .. } if value == PAST),
            "{err:?}"
        );
        let err = new(1, vec![PAST, PAST + 1]).unwrap_err();
        assert!(matches!(err, SparseError::NonZeroFirstOffset { value } if value == PAST));
    }

    #[test]
    fn a_row_offset_past_u32_is_refused_by_name() {
        let max = u64::from(u32::MAX);
        let fits = narrow_all("row offset", &[0, max]).expect("u32::MAX fits");
        assert_eq!(fits, vec![0, u32::MAX]);
        // A matrix that long cannot be allocated here: build the struct directly.
        let m = CsrMatrix64::<u8> {
            rows: 2,
            cols: 4,
            offsets: vec![0, max, PAST],
            col_indices: vec![],
            values: vec![],
        };
        assert_eq!(
            m.to_narrow().unwrap_err().to_string(),
            "row offset 4294967296 at position 2 does not fit the narrower type"
        );
    }

    #[test]
    fn a_column_index_past_u32_is_refused_by_the_narrow_type() {
        // k = 17: 4^17 columns.
        let m = one_row(1 << 34, vec![1, PAST]).expect("u64 column indices hold it");
        assert_eq!(
            m.to_narrow().unwrap_err().to_string(),
            "column index 4294967296 at position 1 does not fit the narrower type"
        );
        let edge = one_row(1 << 34, vec![PAST - 1]).unwrap().to_narrow();
        assert_eq!(edge.expect("u32::MAX fits").col_indices(), &[u32::MAX]);
    }

    #[test]
    fn a_column_index_is_bounded_by_the_u64_column_count() {
        // Both bounds are 0 in u32.
        let cols = 1 << 34;
        one_row(cols, vec![cols - 1]).expect("last column");
        let err = one_row(cols, vec![cols]).unwrap_err();
        assert!(
            matches!(err, SparseError::ColumnOutOfBounds { col, cols: c, position: 0 } if col == cols && c == cols),
            "{err:?}"
        );
    }

    #[test]
    fn column_order_is_compared_in_64_bits() {
        // 2^32 + 1 after 2 is increasing; in u32 it is 1 after 2.
        one_row(1 << 34, vec![2, PAST + 1]).expect("increasing");
        let err = one_row(1 << 34, vec![PAST, 1]).unwrap_err();
        assert!(
            matches!(err, SparseError::UnsortedColumnIndex { prev_col, col: 1, .. } if prev_col == PAST)
        );
    }

    fn round_trip<I: ColIndex>(m: &CsrMatrix<u8>) {
        let wide = CsrMatrix64::<u8, I>::from_narrow(m).unwrap();
        let offsets: Vec<u64> = m.offsets().iter().map(|&o| u64::from(o)).collect();
        let cols: Vec<u64> = m.col_indices().iter().map(|&c| u64::from(c)).collect();
        let wide_cols: Vec<u64> = wide.col_indices().iter().map(|&c| c.into()).collect();
        assert_eq!((wide.rows(), wide.cols()), (m.rows(), m.cols() as u64));
        assert_eq!((wide.offsets(), wide_cols), (&offsets[..], cols));
        assert_eq!(wide.values(), m.values());
        let back = wide.to_narrow().unwrap();
        assert_eq!((back.rows(), back.cols()), (m.rows(), m.cols()));
        assert_eq!(back.offsets(), m.offsets());
        assert_eq!(back.col_indices(), m.col_indices());
        assert_eq!(back.values(), m.values());
    }

    #[test]
    fn narrow_wide_round_trip_both_index_widths() {
        let m = CsrMatrix::new(3, 5, vec![0, 2, 2, 3], vec![1, 4, 0], vec![3, 1, 2]).unwrap();
        round_trip::<u32>(&m);
        round_trip::<u64>(&m);
        for (r, c) in [(0, 0), (0, 5), (5, 0), (4, 4)] {
            let empty = CsrMatrix::new(r, c, vec![0; r + 1], vec![], vec![]).unwrap();
            round_trip::<u32>(&empty);
        }
    }

    #[test]
    fn widening_refuses_an_unvalidated_duplicate_column() {
        let coo = CooMatrix::new(1, 3, vec![0, 0], vec![1, 1], vec![1.0_f32, 2.0]).unwrap();
        let err = CsrMatrix64::<f32>::from_narrow(&CsrMatrix::from_coo(&coo)).unwrap_err();
        assert!(matches!(
            err,
            SparseError::DuplicateColumnIndex { row: 0, col: 1, .. }
        ));
    }

    #[test]
    fn value_count_must_match() {
        let err = CsrMatrix64::<f32>::new(1, 3, vec![0, 1], vec![0], vec![]).unwrap_err();
        assert!(matches!(
            err,
            SparseError::LengthMismatch {
                col_len: 1,
                val_len: 0
            }
        ));
    }
}
