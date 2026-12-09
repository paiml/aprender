//! Sparse canonical k-mer CSR featurizer (`BIO-FEAT-001`, `APR-BIO-NB-001` Part I §6–§7).
//!
//! Converts nucleotide sequences into deterministic Compressed Sparse Row (CSR) count
//! matrices indexed directly by canonical 2-bit k-mer integer values in `[0, 4^k)`
//! (`1 <= k <= 31`), reusing [`crate::kmer::canonical_kmers`].
//!
//! - Row offsets (`offsets`), column count (`n_cols = 4^k`), and column indices
//!   (`col_indices`) are `u64` so matrices remain well-typed for `k >= 17` and on
//!   32-bit targets (`wasm32`) without rank remapping.
//! - Column indices within every row are strictly ascending and carry positive `u32`
//!   counts (`checked_add` prevents silent wrap-around).
//! - Any canonical column index decodes directly back to its `k`-base uppercase `ACGT`
//!   sequence via [`decode_kmer`].

use std::collections::BTreeMap;
use std::fmt;

use crate::kmer::{canonical_kmers, KmerError};

/// Compressed Sparse Row (CSR) canonical k-mer count matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseKmerMatrix {
    /// K-mer width `k` in `1..=31`.
    pub k: u32,
    /// Number of rows (sequences, or `1` for a pooled matrix).
    pub n_rows: u64,
    /// Number of columns (`4^k`, stored as `u64` so `k <= 31` never overflows).
    pub n_cols: u64,
    /// CSR row offsets of length `n_rows + 1`; `offsets[0] == 0` and
    /// `offsets[n_rows] == values.len() as u64`.
    pub offsets: Vec<u64>,
    /// Canonical k-mer column indices (`< n_cols`), strictly ascending within each row.
    pub col_indices: Vec<u64>,
    /// Positive occurrence counts aligned with `col_indices`.
    pub values: Vec<u32>,
    /// Valid IUPAC-masked k-mer windows (such as `N`) skipped per row, length `n_rows`
    /// (bytes outside the nucleotide grammar are refused with [`FeaturizerError::Kmer`]).
    pub skipped_windows: Vec<u64>,
}

impl SparseKmerMatrix {
    /// Total number of stored non-zero entries (`nnz`).
    #[must_use]
    pub fn nnz(&self) -> u64 {
        self.values.len() as u64
    }

    /// Returns `(col_indices, values)` for row `row`, or `None` if `row >= n_rows`.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<(&[u64], &[u32])> {
        let next = row.checked_add(1)?;
        let start = usize::try_from(*self.offsets.get(row)?).ok()?;
        let end = usize::try_from(*self.offsets.get(next)?).ok()?;
        Some((
            self.col_indices.get(start..end)?,
            self.values.get(start..end)?,
        ))
    }
}

/// Refusal raised while featurizing sequences or decoding a k-mer column index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeaturizerError {
    /// Underlying k-mer width or nucleotide grammar error.
    Kmer(KmerError),
    /// A single k-mer count exceeded `u32::MAX`.
    CountOverflow {
        /// 0-based row index where overflow occurred.
        row: usize,
        /// Canonical k-mer column index whose count overflowed.
        kmer: u64,
    },
    /// The pooled skipped-window counter exceeded `u64::MAX`.
    SkippedOverflow,
    /// A k-mer integer code lies outside `0..4^k`.
    InvalidKmerCode {
        /// K-mer width `k`.
        k: u32,
        /// Out-of-range integer value.
        value: u64,
    },
}

impl FeaturizerError {
    /// Stable error code, `BIO_ERR_FEAT_*`.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Kmer(_) => "BIO_ERR_FEAT_KMER",
            Self::CountOverflow { .. } => "BIO_ERR_FEAT_COUNT_OVERFLOW",
            Self::SkippedOverflow => "BIO_ERR_FEAT_SKIPPED_OVERFLOW",
            Self::InvalidKmerCode { .. } => "BIO_ERR_FEAT_INVALID_KMER_CODE",
        }
    }
}

impl fmt::Display for FeaturizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::Kmer(inner) => write!(f, "{code}: {inner}"),
            Self::CountOverflow { row, kmer } => {
                write!(f, "{code}: row {row} k-mer {kmer} count exceeded u32::MAX")
            }
            Self::SkippedOverflow => {
                write!(f, "{code}: pooled skipped-window count exceeded u64::MAX")
            }
            Self::InvalidKmerCode { k, value } => {
                write!(f, "{code}: k-mer code {value} is outside 0..4^{k}")
            }
        }
    }
}

impl std::error::Error for FeaturizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Kmer(inner) => Some(inner),
            _ => None,
        }
    }
}

fn validate_k(k: u32) -> Result<u64, FeaturizerError> {
    if !(1..=31).contains(&k) {
        return Err(FeaturizerError::Kmer(KmerError::WidthUnsupported { k }));
    }
    Ok(1_u64 << (2 * k))
}

fn accumulate_counts(
    counts: &mut BTreeMap<u64, u32>,
    values: &[u64],
    row: usize,
) -> Result<(), FeaturizerError> {
    for &kmer in values {
        let entry = counts.entry(kmer).or_insert(0);
        *entry = entry
            .checked_add(1)
            .ok_or(FeaturizerError::CountOverflow { row, kmer })?;
    }
    Ok(())
}

fn add_skipped(total: u64, delta: u64) -> Result<u64, FeaturizerError> {
    total
        .checked_add(delta)
        .ok_or(FeaturizerError::SkippedOverflow)
}

/// Featurizes an ordered sequence corpus into a per-sequence CSR canonical k-mer matrix.
///
/// Each input sequence produces one row in input order; an empty corpus yields `n_rows = 0`
/// (`offsets = [0]`, `skipped_windows = []`), while empty sequences or sequences shorter
/// than `k` produce empty rows while preserving the matrix's `n_cols = 4^k` shape.
///
/// # Errors
///
/// Returns [`FeaturizerError::Kmer`] when `k` is outside `1..=31` or any sequence contains
/// a byte outside the nucleotide grammar, and [`FeaturizerError::CountOverflow`] if any
/// k-mer count exceeds `u32::MAX`.
pub fn featurize_kmers<I, S>(sequences: I, k: u32) -> Result<SparseKmerMatrix, FeaturizerError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<[u8]>,
{
    let n_cols = validate_k(k)?;
    let mut offsets = vec![0_u64];
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    let mut skipped_windows = Vec::new();

    for (row_idx, seq) in sequences.into_iter().enumerate() {
        let extracted = canonical_kmers(seq.as_ref(), k).map_err(FeaturizerError::Kmer)?;
        let mut counts = BTreeMap::new();
        accumulate_counts(&mut counts, &extracted.values, row_idx)?;
        for (col, count) in counts {
            col_indices.push(col);
            values.push(count);
        }
        offsets.push(values.len() as u64);
        skipped_windows.push(extracted.skipped);
    }

    let n_rows = skipped_windows.len() as u64;
    Ok(SparseKmerMatrix {
        k,
        n_rows,
        n_cols,
        offsets,
        col_indices,
        values,
        skipped_windows,
    })
}

/// Featurizes a sequence corpus into a single pooled 1-row CSR canonical k-mer matrix.
///
/// Counts and skipped masked windows are summed across all input sequences into row `0`.
/// Unlike [`featurize_kmers`], an empty input corpus always returns a single empty pooled
/// row (`n_rows = 1`, `offsets = [0, 0]`, `skipped_windows = [0]`).
///
/// # Errors
///
/// Returns [`FeaturizerError::Kmer`] when `k` is outside `1..=31` or any sequence contains
/// a byte outside the nucleotide grammar, [`FeaturizerError::CountOverflow`] if any
/// pooled k-mer count exceeds `u32::MAX`, and [`FeaturizerError::SkippedOverflow`] if the
/// pooled skipped-window sum exceeds `u64::MAX`.
pub fn featurize_kmers_pooled<I, S>(
    sequences: I,
    k: u32,
) -> Result<SparseKmerMatrix, FeaturizerError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<[u8]>,
{
    let n_cols = validate_k(k)?;
    let mut counts = BTreeMap::new();
    let mut total_skipped = 0_u64;

    for seq in sequences {
        let extracted = canonical_kmers(seq.as_ref(), k).map_err(FeaturizerError::Kmer)?;
        accumulate_counts(&mut counts, &extracted.values, 0)?;
        total_skipped = add_skipped(total_skipped, extracted.skipped)?;
    }

    let mut col_indices = Vec::with_capacity(counts.len());
    let mut values = Vec::with_capacity(counts.len());
    for (col, count) in counts {
        col_indices.push(col);
        values.push(count);
    }
    let offsets = vec![0_u64, values.len() as u64];

    Ok(SparseKmerMatrix {
        k,
        n_rows: 1,
        n_cols,
        offsets,
        col_indices,
        values,
        skipped_windows: vec![total_skipped],
    })
}

/// Decodes a 2-bit k-mer column index (`0 <= value < 4^k`) back to its `k`-byte
/// uppercase `ACGT` sequence (`0=A, 1=C, 2=G, 3=T`, most-significant base first).
///
/// # Errors
///
/// Returns [`FeaturizerError::Kmer`] when `k` is outside `1..=31`, and
/// [`FeaturizerError::InvalidKmerCode`] when `value >= 4^k`.
pub fn decode_kmer(value: u64, k: u32) -> Result<Vec<u8>, FeaturizerError> {
    const BASES: [u8; 4] = *b"ACGT";
    let n_cols = validate_k(k)?;
    if value >= n_cols {
        return Err(FeaturizerError::InvalidKmerCode { k, value });
    }
    let mut out = Vec::with_capacity(k as usize);
    for pos in (0..k).rev() {
        let bits = ((value >> (2 * pos)) & 0b11) as usize;
        out.push(BASES[bits]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::SeqError;
    use proptest::prelude::*;

    fn revcomp(seq: &[u8]) -> Vec<u8> {
        seq.iter()
            .rev()
            .map(|&b| match b {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' => b'A',
                other => other,
            })
            .collect()
    }

    #[test]
    fn featurize_produces_sorted_csr_with_exact_counts_and_skips() {
        // Row 0: "AACG" (k=3) -> AAC(1), ACG(6)
        // Row 1: "GTTNAAA" (k=3) -> GTT==AAC(1), 3 masked (TTN, TNA, NAA), AAA(0)
        // Row 2: "AC" (len < 3) -> empty row
        let m = featurize_kmers([b"AACG".as_slice(), b"GTTNAAA", b"AC"], 3).expect("valid");
        assert_eq!(m.k, 3);
        assert_eq!(m.n_rows, 3);
        assert_eq!(m.n_cols, 64);
        assert_eq!(m.nnz(), 4);
        assert_eq!(m.offsets, vec![0, 2, 4, 4]);
        assert_eq!(m.skipped_windows, vec![0, 3, 0]);
        assert_eq!(
            m.row(0),
            Some(([1_u64, 6].as_slice(), [1_u32, 1].as_slice()))
        );
        assert_eq!(
            m.row(1),
            Some(([0_u64, 1].as_slice(), [1_u32, 1].as_slice()))
        );
        assert_eq!(m.row(2), Some(([].as_slice(), [].as_slice())));
        assert_eq!(m.row(3), None);
        assert_eq!(m.row(usize::MAX), None);
    }

    #[test]
    fn pooled_featurization_sums_counts_and_skipped_windows() {
        let m = featurize_kmers_pooled([b"AACG".as_slice(), b"GTTNAAA", b"AC"], 3).expect("pooled");
        assert_eq!(m.n_rows, 1);
        assert_eq!(m.n_cols, 64);
        assert_eq!(m.offsets, vec![0, 3]);
        assert_eq!(m.skipped_windows, vec![3]);
        // AAA(0)=1, AAC/GTT(1)=2, ACG(6)=1
        assert_eq!(
            m.row(0),
            Some(([0_u64, 1, 6].as_slice(), [1_u32, 2, 1].as_slice()))
        );
        assert_eq!(m.row(1), None);
        assert_eq!(m.row(usize::MAX), None);
    }

    #[test]
    fn empty_corpus_and_high_k_preserve_u64_column_shape() {
        let empty = featurize_kmers(Vec::<&[u8]>::new(), 5).expect("empty");
        assert_eq!(empty.n_rows, 0);
        assert_eq!(empty.n_cols, 1024);
        assert_eq!(empty.offsets, vec![0]);
        assert_eq!(empty.skipped_windows, Vec::<u64>::new());
        assert_eq!(empty.nnz(), 0);
        assert_eq!(empty.row(0), None);
        assert_eq!(empty.row(usize::MAX), None);

        let empty_pooled = featurize_kmers_pooled(Vec::<&[u8]>::new(), 5).expect("empty pooled");
        assert_eq!(empty_pooled.n_rows, 1);
        assert_eq!(empty_pooled.n_cols, 1024);
        assert_eq!(empty_pooled.offsets, vec![0, 0]);
        assert_eq!(empty_pooled.skipped_windows, vec![0]);
        assert_eq!(empty_pooled.nnz(), 0);
        assert_eq!(empty_pooled.row(0), Some(([].as_slice(), [].as_slice())));
        assert_eq!(empty_pooled.row(1), None);

        // Multi-window high-k (k=21 and k=31) verifying u64 column indices > u32::MAX,
        // reverse-complement invariance, pooled summation, and decode round-trip.
        let seq = b"GCTAGCTACGTACGTACGATCGATCGATCGATCGATCGAT";
        for k in [21_u32, 31_u32] {
            let fwd = featurize_kmers([seq.as_slice()], k).expect("high-k fwd");
            let rc = revcomp(seq);
            let rev = featurize_kmers([rc.as_slice()], k).expect("high-k rev");
            assert_eq!(fwd, rev);
            assert_eq!(fwd.n_cols, 1_u64 << (2 * k));
            let (cols, vals) = fwd.row(0).expect("row 0");
            assert!(cols.len() >= 10);
            assert!(cols.iter().any(|&c| c > u64::from(u32::MAX)));
            assert!(cols.windows(2).all(|w| w[0] < w[1]));
            for &col in cols {
                let decoded = decode_kmer(col, k).expect("decode high-k");
                assert_eq!(
                    canonical_kmers(&decoded, k).expect("re-extract").values,
                    vec![col]
                );
            }
            let pooled =
                featurize_kmers_pooled([seq.as_slice(), rc.as_slice()], k).expect("pooled");
            let (pcols, pvals) = pooled.row(0).expect("pooled row 0");
            assert_eq!(pcols, cols);
            let doubled: Vec<u32> = vals.iter().map(|&v| v * 2).collect();
            assert_eq!(pvals, doubled.as_slice());
        }
    }

    #[test]
    fn decode_kmer_round_trips_and_refuses_out_of_range() {
        assert_eq!(decode_kmer(1, 3).expect("AAC"), b"AAC");
        assert_eq!(decode_kmer(6, 3).expect("ACG"), b"ACG");
        assert_eq!(decode_kmer(63, 3).expect("TTT"), b"TTT");
        assert_eq!(
            decode_kmer(64, 3),
            Err(FeaturizerError::InvalidKmerCode { k: 3, value: 64 })
        );
        assert_eq!(
            decode_kmer(0, 0),
            Err(FeaturizerError::Kmer(KmerError::WidthUnsupported { k: 0 }))
        );
    }

    #[test]
    fn refuses_bad_k_bad_nucleotide_and_overflow_helpers() {
        assert_eq!(
            featurize_kmers([b"ACGT".as_slice()], 0),
            Err(FeaturizerError::Kmer(KmerError::WidthUnsupported { k: 0 }))
        );
        assert_eq!(
            featurize_kmers_pooled([b"ACGT".as_slice()], 32),
            Err(FeaturizerError::Kmer(KmerError::WidthUnsupported { k: 32 }))
        );
        let bad_nuc = Err(FeaturizerError::Kmer(KmerError::Seq(
            SeqError::NotInGrammar {
                offset: 2,
                byte: b'X',
            },
        )));
        assert_eq!(featurize_kmers([b"ACXGT".as_slice()], 2), bad_nuc);
        assert_eq!(featurize_kmers_pooled([b"ACXGT".as_slice()], 2), bad_nuc);

        let mut counts = BTreeMap::from([(7_u64, u32::MAX)]);
        assert_eq!(
            accumulate_counts(&mut counts, &[7_u64], 2),
            Err(FeaturizerError::CountOverflow { row: 2, kmer: 7 })
        );
        assert_eq!(
            add_skipped(u64::MAX, 1),
            Err(FeaturizerError::SkippedOverflow)
        );
    }

    #[test]
    fn error_codes_display_and_source_cover_all_variants() {
        use std::error::Error as _;

        let cases: [(FeaturizerError, &'static str, bool); 4] = [
            (
                FeaturizerError::Kmer(KmerError::WidthUnsupported { k: 0 }),
                "BIO_ERR_FEAT_KMER",
                true,
            ),
            (
                FeaturizerError::CountOverflow { row: 0, kmer: 42 },
                "BIO_ERR_FEAT_COUNT_OVERFLOW",
                false,
            ),
            (
                FeaturizerError::SkippedOverflow,
                "BIO_ERR_FEAT_SKIPPED_OVERFLOW",
                false,
            ),
            (
                FeaturizerError::InvalidKmerCode { k: 3, value: 64 },
                "BIO_ERR_FEAT_INVALID_KMER_CODE",
                false,
            ),
        ];
        for (err, code, has_source) in cases {
            assert_eq!(err.code(), code);
            let msg = err.to_string();
            assert!(msg.starts_with(code), "display missing code: {msg}");
            assert_eq!(err.source().is_some(), has_source);
        }
    }

    proptest! {
        #[test]
        fn featurize_is_invariant_under_reverse_complement_and_decodes_cleanly(
            seq in proptest::collection::vec(proptest::sample::select(b"ACGTN".to_vec()), 0..192),
            k in 1_u32..=31,
        ) {
            let fwd = featurize_kmers([seq.as_slice()], k).expect("fwd");
            let rev = featurize_kmers([revcomp(&seq).as_slice()], k).expect("rev");
            prop_assert_eq!(&fwd, &rev);
            let (cols, vals) = fwd.row(0).expect("row 0");
            prop_assert!(cols.windows(2).all(|w| w[0] < w[1]));
            prop_assert!(vals.iter().all(|&c| c > 0));
            for &col in cols {
                let decoded = decode_kmer(col, k).expect("decode");
                let re_extracted = canonical_kmers(&decoded, k).expect("re-extract");
                prop_assert_eq!(re_extracted.values, vec![col]);
            }
        }
    }
}
