//! Canonical k-mer extraction (`BIO-KMER-001`).
//!
//! A window of `k` bases is keyed by `min(w, revcomp(w))` in 2-bit integer
//! space, so a k-mer and its reverse complement share one value. Windows that
//! touch a masked (non-`ACGT`) position are skipped and counted, never
//! guessed at.

use crate::seq::{pack, SeqError};

/// Canonical k-mer values of one sequence, in window order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalKmers {
    /// One canonical value per unmasked window, left to right.
    pub values: Vec<u64>,
    /// Number of windows skipped because they touch a masked position.
    pub skipped: u64,
}

/// Refusal raised by [`canonical_kmers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KmerError {
    /// `k` outside `1..=31`.
    WidthUnsupported { k: u32 },
    /// The sequence itself is outside the nucleotide grammar.
    Seq(SeqError),
}

impl std::fmt::Display for KmerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WidthUnsupported { k } => {
                write!(f, "BIO_ERR_KMER_WIDTH_UNSUPPORTED: k={k} is outside 1..=31")
            }
            Self::Seq(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for KmerError {}

/// Extracts the canonical k-mer of every unmasked window of `seq`.
pub fn canonical_kmers(seq: &[u8], k: u32) -> Result<CanonicalKmers, KmerError> {
    if !(1..=31).contains(&k) {
        return Err(KmerError::WidthUnsupported { k });
    }
    let packed = pack(seq).map_err(KmerError::Seq)?;
    let k = k as usize;
    let code = |i: usize| (packed.bases_2bit()[i / 4] >> ((i % 4) * 2)) & 0b11;
    let masked = |i: usize| packed.non_acgt_mask()[i / 8] & (1 << (i % 8)) != 0;

    let windows = (seq.len() + 1).saturating_sub(k);
    let unmasked_bases = seq.len() - packed.aux_bytes().len();
    if unmasked_bases < k {
        let (values, skipped) = (Vec::new(), windows as u64);
        return Ok(CanonicalKmers { values, skipped });
    }
    // Every unmasked window ends at an unmasked base of its own.
    let mut values = Vec::with_capacity(windows.min(unmasked_bases));
    let kmer_bits = (1u64 << (2 * k)) - 1;
    // Both strands of the window that ends at `i`, and how many bases since the
    // last masked one. What was read before a masked base has left both strands
    // again once `unmasked` reaches `k`.
    let mut forward = 0u64;
    let mut reverse = 0u64;
    let mut unmasked = 0usize;
    for i in 0..seq.len() {
        if masked(i) {
            unmasked = 0;
            continue;
        }
        let c = u64::from(code(i));
        forward = ((forward << 2) | c) & kmer_bits;
        // Complement of a 2-bit base is 3 - c (A<->T, C<->G).
        reverse = (reverse >> 2) | ((3 - c) << (2 * (k - 1)));
        unmasked += 1;
        if unmasked >= k {
            values.push(forward.min(reverse));
        }
    }
    let skipped = (windows - values.len()) as u64;
    Ok(CanonicalKmers { values, skipped })
}

/// Like [`canonical_kmers`], but first ASCII-uppercases `a`, `c`, `g`, `t`
/// and `n`. Every other byte is passed through unchanged, so the packer still
/// refuses anything outside the grammar.
pub fn canonical_kmers_fold_case(seq: &[u8], k: u32) -> Result<CanonicalKmers, KmerError> {
    let folded: Vec<u8> = seq
        .iter()
        .map(|&b| match b {
            b'a' | b'c' | b'g' | b't' | b'n' => b.to_ascii_uppercase(),
            other => other,
        })
        .collect();
    canonical_kmers(&folded, k)
}

#[cfg(test)]
mod tests {
    use super::*;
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

    /// The definition: encode every window on its own, both strands.
    fn kmers_window_by_window(seq: &[u8], k: usize) -> CanonicalKmers {
        let encode = |window: &[u8]| {
            window.iter().fold(0u64, |acc, &b| {
                (acc << 2) | b"ACGT".iter().position(|&x| x == b).expect("ACGT") as u64
            })
        };
        let mut want = CanonicalKmers {
            values: Vec::new(),
            skipped: 0,
        };
        for window in seq.windows(k) {
            if window.iter().any(|b| !b"ACGT".contains(b)) {
                want.skipped += 1;
            } else {
                want.values
                    .push(encode(window).min(encode(&revcomp(window))));
            }
        }
        want
    }

    #[test]
    fn rolling_strands_agree_with_every_window_encoded_on_its_own() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut seqs: Vec<Vec<u8>> = [
            &b""[..],
            b"N",
            b"NN",
            b"NACGTN",
            b"ACNNGT",
            b"NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN",
            b"TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT",
            b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            b"acgtacgtacgtacgtacgtacgtacgtacgtacgtacgt",
            b"ttgcaNNNACCGTTGACATGCAACGTTGCATCGATTACGGCATacgtnnTAGGCA",
        ]
        .map(<[u8]>::to_vec)
        .to_vec();
        // Without masked bases, with a few, with many, and with most of them masked.
        for every in [u64::MAX, 40, 5, 1] {
            for len in (0..70).chain([200, 500]) {
                seqs.push(
                    (0..len)
                        .map(|_| match next(every) {
                            0 if every > 1 || next(9) > 0 => b'N',
                            _ => b"ACGT"[next(4) as usize],
                        })
                        .collect(),
                );
            }
        }
        for seq in &seqs {
            for k in 1..=31u32 {
                let got = canonical_kmers(seq, k).expect("valid k and sequence");
                assert_eq!(got, kmers_window_by_window(seq, k as usize), "k={k}");
            }
        }
    }

    #[test]
    fn window_takes_the_smaller_of_itself_and_its_reverse_complement() {
        // AAC = 000001 = 1; revcomp GTT = 101111 = 47. ACG = 000110 = 6;
        // revcomp CGT = 011011 = 27.
        let got = canonical_kmers(b"AACG", 3).expect("valid k and sequence");
        assert_eq!(got.values, vec![1, 6]);
        assert_eq!(got.skipped, 0);
    }

    #[test]
    fn a_kmer_and_its_reverse_complement_share_one_value() {
        // GTT is the reverse complement of AAC; both must key to 1.
        let got = canonical_kmers(b"GTT", 3).expect("valid k and sequence");
        assert_eq!(got.values, vec![1]);
    }

    #[test]
    fn windows_touching_a_masked_base_are_skipped_and_counted() {
        // Windows: AAC ok (1), ACN masked, CNG masked.
        let got = canonical_kmers(b"AACNG", 3).expect("N is in the grammar");
        assert_eq!(got.values, vec![1]);
        assert_eq!(got.skipped, 2);
    }

    #[test]
    fn k_one_gives_min_of_base_and_complement() {
        // A=0 vs T=3 -> 0; T=3 vs A=0 -> 0.
        let got = canonical_kmers(b"AT", 1).expect("valid k");
        assert_eq!(got.values, vec![0, 0]);
    }

    #[test]
    fn sequence_shorter_than_k_has_no_windows() {
        let got = canonical_kmers(b"AC", 3).expect("valid k");
        assert!(got.values.is_empty());
        assert_eq!(got.skipped, 0);
    }

    #[test]
    fn k_outside_one_to_thirty_one_is_refused() {
        assert_eq!(
            canonical_kmers(b"ACGT", 0),
            Err(KmerError::WidthUnsupported { k: 0 })
        );
        assert_eq!(
            canonical_kmers(b"ACGT", 32),
            Err(KmerError::WidthUnsupported { k: 32 })
        );
    }

    #[test]
    fn byte_outside_the_grammar_is_refused_at_its_offset() {
        assert_eq!(
            canonical_kmers(b"ACXGT", 2),
            Err(KmerError::Seq(SeqError::NotInGrammar {
                offset: 2,
                byte: b'X'
            }))
        );
    }

    #[test]
    fn fold_case_matches_the_uppercase_sequence() {
        let folded = canonical_kmers_fold_case(b"acgtac", 3).expect("valid k and sequence");
        let upper = canonical_kmers(b"ACGTAC", 3).expect("valid k and sequence");
        assert_eq!(folded, upper);
    }

    #[test]
    fn unfolded_lowercase_is_masked_and_every_window_skipped() {
        let got = canonical_kmers(b"acgtac", 3).expect("lowercase is in the grammar");
        assert_eq!(got.skipped, 4);
        assert!(got.values.is_empty());
    }

    #[test]
    fn fold_case_keeps_n_masked_and_counted() {
        // Windows: AN masked, nC masked (folded N), CG ok (palindrome, value 6).
        let got = canonical_kmers_fold_case(b"AnCG", 2).expect("N is in the grammar");
        assert_eq!(got.values, vec![6]);
        assert_eq!(got.skipped, 2);
    }

    #[test]
    fn fold_case_still_refuses_bytes_outside_the_grammar() {
        assert_eq!(
            canonical_kmers_fold_case(b"acXgt", 2),
            Err(KmerError::Seq(SeqError::NotInGrammar {
                offset: 2,
                byte: b'X'
            }))
        );
    }

    #[test]
    fn fold_case_refuses_k_outside_one_to_thirty_one() {
        assert_eq!(
            canonical_kmers_fold_case(b"acgt", 0),
            Err(KmerError::WidthUnsupported { k: 0 })
        );
        assert_eq!(
            canonical_kmers_fold_case(b"acgt", 32),
            Err(KmerError::WidthUnsupported { k: 32 })
        );
    }

    proptest! {
        #[test]
        fn reverse_complement_reverses_the_value_list(
            seq in proptest::collection::vec(proptest::sample::select(b"ACGTN".to_vec()), 0..256),
            k in 1u32..=12,
        ) {
            let forward = canonical_kmers(&seq, k).expect("generated bytes are in the grammar");
            let reverse = canonical_kmers(&revcomp(&seq), k).expect("revcomp stays in the grammar");
            let mut expected = forward.values.clone();
            expected.reverse();
            prop_assert_eq!(reverse.values, expected);
            prop_assert_eq!(reverse.skipped, forward.skipped);
        }
    }
}
