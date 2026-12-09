//! O(N) canonical `(k, w)` minimizer kernel (`BIO-MINIMIZER-001`, `APR-BIO-NB-001` Part I §6).
//!
//! A `(k, w)` minimizer selects, for every contiguous window of `w` unmasked `k`-mers
//! (`k + w - 1` consecutive uppercase `ACGT` bases), the minimum canonical 2-bit `k`-mer
//! value (`min(fwd, revcomp)` in `0..4^k`, `1 <= k <= 31`), breaking ties by leftmost
//! (smallest) 0-based sequence position. Adjacent windows sharing the same selected
//! position emit a single [`Minimizer`].
//!
//! - Uses a rolling 2-bit accumulator and a monotonic [`VecDeque`] for O(N) time and
//!   O(w) working memory.
//! - Valid IUPAC-masked and soft-masked bases (such as `N` or lowercase `acgt`) break
//!   contiguous `ACGT` runs; every `k`-mer window intersecting a masked base is skipped
//!   and counted in [`MinimizerSet::skipped_kmers`], matching [`crate::kmer::canonical_kmers`].
//! - Bytes outside the nucleotide grammar are refused with [`MinimizerError::Kmer`].
//! - Because ties break leftmost on the input strand, a unique-minimum window is
//!   reverse-complement symmetric while tied windows follow the input strand's leftmost
//!   position.

use std::collections::VecDeque;
use std::fmt;

use crate::kmer::KmerError;
use crate::seq::pack;

/// One selected canonical minimizer in a sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Minimizer {
    /// Canonical 2-bit `k`-mer integer value in `0..4^k`.
    pub kmer: u64,
    /// 0-based start offset of the `k`-mer in the input sequence.
    pub position: usize,
}

/// Canonical `(k, w)` minimizers extracted from a sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimizerSet {
    /// Deduplicated minimizers in strictly ascending `position` order.
    pub minimizers: Vec<Minimizer>,
    /// Number of `k`-mer windows skipped because they touched a masked (non-`ACGT`) base.
    pub skipped_kmers: u64,
}

/// Refusal raised by [`minimizers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MinimizerError {
    /// Invalid `k` width (`1..=31`) or nucleotide outside the sequence grammar.
    Kmer(KmerError),
    /// Window size `w` is zero (must be `>= 1`).
    WindowUnsupported {
        /// Unsupported window size.
        w: usize,
    },
}

impl MinimizerError {
    /// Stable error code, `BIO_ERR_MINIMIZER_*`.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Kmer(_) => "BIO_ERR_MINIMIZER_KMER",
            Self::WindowUnsupported { .. } => "BIO_ERR_MINIMIZER_WINDOW_UNSUPPORTED",
        }
    }
}

impl fmt::Display for MinimizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = self.code();
        match self {
            Self::Kmer(inner) => write!(f, "{code}: {inner}"),
            Self::WindowUnsupported { w } => {
                write!(f, "{code}: window size w={w} must be at least 1")
            }
        }
    }
}

impl std::error::Error for MinimizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Kmer(inner) => Some(inner),
            Self::WindowUnsupported { .. } => None,
        }
    }
}

/// Pushes one candidate minimizer into the monotonic window deque and returns the
/// current window minimum if the contiguous run has reached `w` valid `k`-mers.
fn push_window_candidate(
    deque: &mut VecDeque<Minimizer>,
    candidate: Minimizer,
    w: usize,
    run_kmers: usize,
) -> Option<Minimizer> {
    while let Some(&front) = deque.front() {
        if candidate.position.saturating_sub(front.position) >= w {
            deque.pop_front();
        } else {
            break;
        }
    }
    while let Some(&back) = deque.back() {
        if back.kmer > candidate.kmer {
            deque.pop_back();
        } else {
            break;
        }
    }
    deque.push_back(candidate);
    if run_kmers >= w {
        deque.front().copied()
    } else {
        None
    }
}

/// Extracts deduplicated canonical `(k, w)` minimizers from `seq` in O(N) time.
///
/// Every maximal contiguous run of unmasked uppercase `ACGT` bases of length at least
/// `k + w - 1` contributes one minimizer per sliding window of `w` consecutive `k`-mers
/// (smallest canonical `k`-mer value, leftmost position on a tie), deduplicated when
/// adjacent windows pick the same position. Runs shorter than `k + w - 1` have no
/// complete `w`-kmer window and emit no minimizers.
///
/// # Errors
///
/// Returns [`MinimizerError::Kmer`] when `k` is outside `1..=31` or `seq` contains a
/// byte outside the nucleotide grammar, and [`MinimizerError::WindowUnsupported`] when
/// `w == 0`.
pub fn minimizers(seq: &[u8], k: u32, w: usize) -> Result<MinimizerSet, MinimizerError> {
    if !(1..=31).contains(&k) {
        return Err(MinimizerError::Kmer(KmerError::WidthUnsupported { k }));
    }
    if w == 0 {
        return Err(MinimizerError::WindowUnsupported { w });
    }
    let packed = pack(seq).map_err(|err| MinimizerError::Kmer(KmerError::Seq(err)))?;
    let k_usize = k as usize;
    if seq.len() < k_usize {
        return Ok(MinimizerSet {
            minimizers: Vec::new(),
            skipped_kmers: 0,
        });
    }

    let bases = packed.bases_2bit();
    let mask_bits = packed.non_acgt_mask();
    let kmer_mask = (1_u64 << (2 * k)) - 1;
    let rev_shift = 2 * (k - 1);

    let mut deque: VecDeque<Minimizer> = VecDeque::new();
    let mut out = Vec::new();
    let mut last_emitted_pos: Option<usize> = None;
    let mut forward = 0_u64;
    let mut reverse = 0_u64;
    let mut run_len = 0_usize;
    let mut valid_kmers = 0_u64;

    for i in 0..seq.len() {
        let is_masked = (mask_bits[i / 8] & (1 << (i % 8))) != 0;
        if is_masked {
            run_len = 0;
            forward = 0;
            reverse = 0;
            deque.clear();
            continue;
        }
        let code = u64::from((bases[i / 4] >> ((i % 4) * 2)) & 0b11);
        forward = ((forward << 2) | code) & kmer_mask;
        reverse = (reverse >> 2) | ((3 - code) << rev_shift);
        run_len += 1;

        if run_len >= k_usize {
            valid_kmers += 1;
            let pos = i + 1 - k_usize;
            let candidate = Minimizer {
                kmer: forward.min(reverse),
                position: pos,
            };
            let run_kmers = run_len - k_usize + 1;
            if let Some(best) = push_window_candidate(&mut deque, candidate, w, run_kmers) {
                if last_emitted_pos != Some(best.position) {
                    out.push(best);
                    last_emitted_pos = Some(best.position);
                }
            }
        }
    }

    let total_kmers = (seq.len() - k_usize + 1) as u64;
    Ok(MinimizerSet {
        minimizers: out,
        skipped_kmers: total_kmers - valid_kmers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::canonical_kmers;
    use crate::seq::SeqError;
    use proptest::prelude::*;

    /// Naive per-position canonical `k`-mer extraction (returns `None` for masked windows).
    fn naive_per_pos(seq: &[u8], k: u32) -> (Vec<Option<u64>>, u64) {
        let packed = pack(seq).expect("valid grammar");
        let k_usize = k as usize;
        if seq.len() < k_usize {
            return (Vec::new(), 0);
        }
        let is_masked = |i: usize| (packed.non_acgt_mask()[i / 8] & (1 << (i % 8))) != 0;
        let base_code = |i: usize| u64::from((packed.bases_2bit()[i / 4] >> ((i % 4) * 2)) & 0b11);
        let mut per_pos = Vec::with_capacity(seq.len() - k_usize + 1);
        let mut skipped = 0_u64;
        for start in 0..=seq.len() - k_usize {
            if (start..start + k_usize).any(is_masked) {
                per_pos.push(None);
                skipped += 1;
                continue;
            }
            let (mut fwd, mut rev) = (0_u64, 0_u64);
            for i in start..start + k_usize {
                let c = base_code(i);
                fwd = (fwd << 2) | c;
                rev = (rev >> 2) | ((3 - c) << (2 * (k - 1)));
            }
            per_pos.push(Some(fwd.min(rev)));
        }
        (per_pos, skipped)
    }

    /// Naive minimum over one `w`-kmer slice, or `None` if any position is masked.
    fn naive_window_min(slice: &[Option<u64>], win_start: usize) -> Option<Minimizer> {
        let mut best: Option<Minimizer> = None;
        for (offset, item) in slice.iter().enumerate() {
            let kmer = (*item)?;
            let cand = Minimizer {
                kmer,
                position: win_start + offset,
            };
            if best.is_none_or(|b| cand.kmer < b.kmer) {
                best = Some(cand);
            }
        }
        best
    }

    /// Naive O(N * w) reference implementation derived directly from the definition.
    fn naive_minimizers(seq: &[u8], k: u32, w: usize) -> MinimizerSet {
        let (per_pos, skipped) = naive_per_pos(seq, k);
        let mut out: Vec<Minimizer> = Vec::new();
        if per_pos.len() >= w {
            for win_start in 0..=per_pos.len() - w {
                if let Some(m) = naive_window_min(&per_pos[win_start..win_start + w], win_start) {
                    if out.last().map(|prev| prev.position) != Some(m.position) {
                        out.push(m);
                    }
                }
            }
        }
        MinimizerSet {
            minimizers: out,
            skipped_kmers: skipped,
        }
    }

    #[test]
    fn hand_worked_windows_deduplication_and_leftmost_tie_breaking() {
        // Sequence "CGAAACGT", k=3, w=3:
        // pos 0: CGA (24) vs TCG (54) -> 24
        // pos 1: GAA (32) vs TTC (61) -> 32
        // pos 2: AAA (0)  vs TTT (63) -> 0
        // pos 3: AAC (1)  vs GTT (47) -> 1
        // pos 4: ACG (6)  vs CGT (27) -> 6
        // pos 5: CGT (27) vs ACG (6)  -> 6
        // Windows:
        // [0..3]: min=0 @ 2
        // [1..4]: min=0 @ 2 (deduped)
        // [2..5]: min=0 @ 2 (deduped)
        // [3..6]: min=1 @ 3
        let got = minimizers(b"CGAAACGT", 3, 3).expect("valid");
        assert_eq!(got.skipped_kmers, 0);
        assert_eq!(
            got.minimizers,
            vec![
                Minimizer {
                    kmer: 0,
                    position: 2
                },
                Minimizer {
                    kmer: 1,
                    position: 3
                },
            ]
        );

        // Ties break leftmost until the earlier occurrence exits the window.
        // "AAAAAA", k=3, w=2 -> k-mers: (0,0), (0,1), (0,2), (0,3)
        // [0..2] -> 0, [1..3] -> 1, [2..4] -> 2.
        let tied = minimizers(b"AAAAAA", 3, 2).expect("ties");
        assert_eq!(
            tied.minimizers,
            vec![
                Minimizer {
                    kmer: 0,
                    position: 0
                },
                Minimizer {
                    kmer: 0,
                    position: 1
                },
                Minimizer {
                    kmer: 0,
                    position: 2
                },
            ]
        );
    }

    #[test]
    fn w_one_matches_all_canonical_kmers_with_positions() {
        let seq = b"ACGTNAAACG";
        let got = minimizers(seq, 3, 1).expect("w=1");
        let kmers = canonical_kmers(seq, 3).expect("kmers");
        assert_eq!(got.skipped_kmers, kmers.skipped);
        let got_values: Vec<u64> = got.minimizers.iter().map(|m| m.kmer).collect();
        assert_eq!(got_values, kmers.values);
        // Valid k-mers are at positions 0 ("ACG"), 1 ("CGT"), 5 ("AAA"), 6 ("AAC"), 7 ("ACG").
        let got_positions: Vec<usize> = got.minimizers.iter().map(|m| m.position).collect();
        assert_eq!(got_positions, vec![0, 1, 5, 6, 7]);
    }

    #[test]
    fn masked_runs_short_runs_high_k_and_huge_w_are_handled_cleanly() {
        // Masked base splits into two short runs of length 3; with k=3, w=2 neither
        // run reaches k+w-1=4 bases so no minimizers are emitted.
        let short_runs = minimizers(b"ACGNACG", 3, 2).expect("short runs");
        assert!(short_runs.minimizers.is_empty());
        assert_eq!(short_runs.skipped_kmers, 3);

        // Sequence shorter than k has zero minimizers and zero skipped k-mers.
        let tiny = minimizers(b"AC", 3, 1).expect("tiny");
        assert!(tiny.minimizers.is_empty());
        assert_eq!(tiny.skipped_kmers, 0);

        // Huge w = usize::MAX does not overflow position arithmetic.
        let huge_w = minimizers(b"ACGTACGTACGT", 3, usize::MAX).expect("huge w");
        assert!(huge_w.minimizers.is_empty());
        assert_eq!(huge_w.skipped_kmers, 0);

        // High-k (k=31) exercises u64 canonical codes > u32::MAX and matches naive reference.
        let seq = b"GCTAGCTACGTACGTACGATCGATCGATCGATCGATCGAT";
        let high_k = minimizers(seq, 31, 4).expect("k=31");
        let expected = naive_minimizers(seq, 31, 4);
        assert_eq!(high_k, expected);
        assert!(!high_k.minimizers.is_empty());
        assert!(high_k
            .minimizers
            .iter()
            .any(|m| m.kmer > u64::from(u32::MAX)));
    }

    #[test]
    fn refuses_invalid_parameters_and_covers_error_codes_display_source() {
        use std::error::Error as _;

        assert_eq!(
            minimizers(b"ACGT", 0, 2),
            Err(MinimizerError::Kmer(KmerError::WidthUnsupported { k: 0 }))
        );
        assert_eq!(
            minimizers(b"ACGT", 32, 2),
            Err(MinimizerError::Kmer(KmerError::WidthUnsupported { k: 32 }))
        );
        assert_eq!(
            minimizers(b"ACGT", 3, 0),
            Err(MinimizerError::WindowUnsupported { w: 0 })
        );
        assert_eq!(
            minimizers(b"ACXGT", 2, 2),
            Err(MinimizerError::Kmer(KmerError::Seq(
                SeqError::NotInGrammar {
                    offset: 2,
                    byte: b'X'
                }
            )))
        );

        let cases: [(MinimizerError, &'static str, bool); 2] = [
            (
                MinimizerError::Kmer(KmerError::WidthUnsupported { k: 0 }),
                "BIO_ERR_MINIMIZER_KMER",
                true,
            ),
            (
                MinimizerError::WindowUnsupported { w: 0 },
                "BIO_ERR_MINIMIZER_WINDOW_UNSUPPORTED",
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
        fn monotonic_deque_matches_naive_reference_and_canonical_kmers_skip_count(
            seq in proptest::collection::vec(proptest::sample::select(b"ACGTNacgtR".to_vec()), 0..192),
            k in 1_u32..=31,
            w in 1_usize..=32,
        ) {
            let fast = minimizers(&seq, k, w).expect("generated bytes are valid IUPAC");
            let slow = naive_minimizers(&seq, k, w);
            prop_assert_eq!(&fast, &slow);

            let kmers = canonical_kmers(&seq, k).expect("kmers");
            prop_assert_eq!(fast.skipped_kmers, kmers.skipped);
            prop_assert!(fast.minimizers.windows(2).all(|pair| pair[0].position < pair[1].position));
        }
    }
}
