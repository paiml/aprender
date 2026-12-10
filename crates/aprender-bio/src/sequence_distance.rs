//! Myers bit-parallel and bounded Levenshtein edit distance kernels (`BIO-EDIT-001`,
//! `APR-BIO-NB-001` Part I §6).
//!
//! Computes exact unit-cost Levenshtein edit distance (insertions, deletions, and
//! substitutions each cost `1`) over arbitrary byte slices:
//!
//! - [`edit_distance`]: exact multi-word Myers (1999) bit-parallel algorithm using 64-bit
//!   word blocks (`O(|text| * ceil(|pattern| / 64))` time, supporting arbitrary lengths
//!   including sequences longer than 64 and 128 bytes).
//! - [`bounded_edit_distance`]: returns `Some(d)` if `edit_distance(a, b) <= max_distance`,
//!   or `None` otherwise, with O(1) length-difference refusal and early-aborting banded
//!   dynamic programming (`O(min(|a|, |b|) * max_distance)` time and `O(max_distance)`
//!   memory when `max_distance` is smaller than the shorter sequence).
//!
//! Both functions are pure, deterministic, panic-free, and verified by `proptest` equivalence
//! against a naive O(M * N) Wagner-Fischer DP reference implementation.

/// Computes the exact unit-cost Levenshtein edit distance between `a` and `b` using
/// Myers' (1999) bit-parallel algorithm with 64-bit word blocks.
#[must_use]
pub fn edit_distance(a: &[u8], b: &[u8]) -> usize {
    let (pattern, text) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if pattern.is_empty() {
        return text.len();
    }
    if pattern.len() <= 64 {
        myers_single_word(pattern, text)
    } else {
        myers_multi_word(pattern, text)
    }
}

/// Computes the unit-cost Levenshtein edit distance between `a` and `b` if it is at most
/// `max_distance`, returning `None` if the true edit distance exceeds `max_distance`.
#[must_use]
pub fn bounded_edit_distance(a: &[u8], b: &[u8], max_distance: usize) -> Option<usize> {
    if a.len().abs_diff(b.len()) > max_distance {
        return None;
    }
    if max_distance == 0 {
        return (a == b).then_some(0);
    }
    let (shorter, longer) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if shorter.is_empty() {
        return Some(longer.len());
    }
    if max_distance >= shorter.len() {
        let d = edit_distance(shorter, longer);
        return (d <= max_distance).then_some(d);
    }
    banded_levenshtein(shorter, longer, max_distance)
}

/// Single-word Myers (1999) bit-parallel edit distance for `1 <= pattern.len() <= 64`.
fn myers_single_word(pattern: &[u8], text: &[u8]) -> usize {
    let m = pattern.len();
    let mut peq = [0_u64; 256];
    for (i, &byte) in pattern.iter().enumerate() {
        peq[usize::from(byte)] |= 1_u64 << i;
    }

    let mut pv = !0_u64;
    let mut mv = 0_u64;
    let mut score = m;
    let high_bit = 1_u64 << (m - 1);

    for &byte in text {
        let eq = peq[usize::from(byte)];
        let xv = eq | mv;
        let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;

        let ph = mv | !(xh | pv);
        let mh = pv & xh;

        if ph & high_bit != 0 {
            score += 1;
        } else if mh & high_bit != 0 {
            score -= 1;
        }

        let ph_shifted = (ph << 1) | 1;
        let mh_shifted = mh << 1;
        pv = mh_shifted | !(xv | ph_shifted);
        mv = ph_shifted & xv;
    }

    score
}

/// Multi-word Myers (1999) block bit-parallel edit distance for `pattern.len() > 64`.
fn myers_multi_word(pattern: &[u8], text: &[u8]) -> usize {
    let m = pattern.len();
    let n_blocks = m.div_ceil(64);
    let last_block = n_blocks - 1;
    let last_bit = 1_u64 << ((m - 1) % 64);

    let mut peq = vec![0_u64; n_blocks * 256];
    for (i, &byte) in pattern.iter().enumerate() {
        peq[(i / 64) * 256 + usize::from(byte)] |= 1_u64 << (i % 64);
    }

    let mut pv = vec![!0_u64; n_blocks];
    let mut mv = vec![0_u64; n_blocks];
    let mut score = m;

    for &byte in text {
        let mut ph_in = 1_u64;
        let mut mh_in = 0_u64;
        let b_idx = usize::from(byte);

        for block in 0..n_blocks {
            let eq = peq[block * 256 + b_idx];
            let xv = eq | mv[block];
            let eq_mh = eq | mh_in;
            let xh = (((eq_mh & pv[block]).wrapping_add(pv[block])) ^ pv[block]) | eq_mh;

            let ph = mv[block] | !(xh | pv[block]);
            let mh = pv[block] & xh;

            if block == last_block {
                if ph & last_bit != 0 {
                    score += 1;
                } else if mh & last_bit != 0 {
                    score -= 1;
                }
            }

            let ph_out = ph >> 63;
            let mh_out = mh >> 63;
            let ph_shifted = (ph << 1) | ph_in;
            let mh_shifted = (mh << 1) | mh_in;

            pv[block] = mh_shifted | !(xv | ph_shifted);
            mv[block] = ph_shifted & xv;
            ph_in = ph_out;
            mh_in = mh_out;
        }
    }

    score
}

/// Banded Wagner-Fischer DP with O(max_distance) memory and per-row early abort.
fn banded_levenshtein(shorter: &[u8], longer: &[u8], max_distance: usize) -> Option<usize> {
    let m = shorter.len();
    let n = longer.len();
    let inf = max_distance + 1;
    let band_width = 2 * max_distance + 1;
    let mut prev = vec![inf; band_width];
    let mut curr = vec![inf; band_width];

    // Row 0: D[0, j] = j for 0 <= j <= max_distance.
    for j in 0..=max_distance.min(n) {
        prev[max_distance + j] = j;
    }

    for (idx, &a_byte) in shorter.iter().enumerate() {
        let i = idx + 1;
        curr.fill(inf);
        let j_min = i.saturating_sub(max_distance).max(1);
        let j_max = (i + max_distance).min(n);
        let mut row_min = inf;

        if i <= max_distance {
            curr[max_distance - i] = i;
            row_min = i;
        }

        for j in j_min..=j_max {
            let slot = (j + max_distance) - i;
            let sub_cost = prev[slot] + usize::from(a_byte != longer[j - 1]);
            let del_cost = if slot + 1 < band_width {
                prev[slot + 1].saturating_add(1)
            } else {
                inf
            };
            let ins_cost = if slot > 0 {
                curr[slot - 1].saturating_add(1)
            } else {
                inf
            };
            let cell = sub_cost.min(del_cost).min(ins_cost).min(inf);
            curr[slot] = cell;
            if cell < row_min {
                row_min = cell;
            }
        }

        if row_min > max_distance {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let final_slot = (n + max_distance) - m;
    let dist = prev[final_slot];
    (dist <= max_distance).then_some(dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Naive O(M * N) Wagner-Fischer reference implementation.
    fn naive_edit_distance(a: &[u8], b: &[u8]) -> usize {
        let m = a.len();
        let n = b.len();
        let mut prev: Vec<usize> = (0..=n).collect();
        let mut curr = vec![0_usize; n + 1];
        for i in 1..=m {
            curr[0] = i;
            for j in 1..=n {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[n]
    }

    #[test]
    fn hand_worked_examples_and_empty_boundaries() {
        assert_eq!(edit_distance(b"", b""), 0);
        assert_eq!(edit_distance(b"", b"ACGT"), 4);
        assert_eq!(edit_distance(b"ACGT", b""), 4);
        assert_eq!(edit_distance(b"ACGT", b"ACGT"), 0);
        assert_eq!(edit_distance(b"kitten", b"sitting"), 3);
        assert_eq!(edit_distance(b"GATTACA", b"GCATGCU"), 4);

        assert_eq!(bounded_edit_distance(b"ACGT", b"ACGT", 0), Some(0));
        assert_eq!(bounded_edit_distance(b"ACGT", b"ACGA", 0), None);
        assert_eq!(bounded_edit_distance(b"ACGT", b"ACGA", 1), Some(1));
        assert_eq!(bounded_edit_distance(b"", b"ACGT", 3), None);
        assert_eq!(bounded_edit_distance(b"", b"ACGT", 4), Some(4));
        assert_eq!(bounded_edit_distance(b"kitten", b"sitting", 2), None);
        assert_eq!(bounded_edit_distance(b"kitten", b"sitting", 3), Some(3));
        assert_eq!(bounded_edit_distance(b"kitten", b"sitting", 10), Some(3));
    }

    #[test]
    fn word_boundaries_63_64_65_127_128_129_match_naive_dp() {
        for len in [63_usize, 64, 65, 127, 128, 129, 195] {
            let mut a = Vec::with_capacity(len);
            let mut b = Vec::with_capacity(len + 3);
            let bases = *b"ACGT";
            for i in 0..len {
                a.push(bases[(i * 7 + 1) % 4]);
                b.push(bases[(i * 7 + 1) % 4]);
            }
            // Introduce substitutions, deletion, and insertions across block boundaries.
            b[0] = b'N';
            b[len / 2] = b'N';
            b[len - 1] = b'N';
            b.insert(64.min(b.len()), b'G');
            if b.len() > 128 {
                b.remove(128);
            }
            let expected = naive_edit_distance(&a, &b);
            assert_eq!(edit_distance(&a, &b), expected, "len={len}");
            assert_eq!(edit_distance(&b, &a), expected, "rev len={len}");
            assert_eq!(bounded_edit_distance(&a, &b, expected), Some(expected));
            if expected > 0 {
                assert_eq!(bounded_edit_distance(&a, &b, expected - 1), None);
            }
        }
    }

    /// Every pair over {A, C} up to length 5 and every threshold 0..=7: `Some(d)` only with
    /// `d == naive && d <= k`. Covers both the banded path (`k < shorter.len()`) and the
    /// exact-kernel path (`k >= shorter.len()`), so a gate dropped on either returns
    /// `Some(d)` with `d > k` and fails here.
    #[test]
    fn bounded_never_returns_some_above_threshold_exhaustive_small() {
        let mut inputs: Vec<Vec<u8>> = vec![Vec::new()];
        for len in 1..=5_u32 {
            for bits in 0..(1_u32 << len) {
                inputs.push(
                    (0..len)
                        .map(|i| if (bits >> i) & 1 == 1 { b'C' } else { b'A' })
                        .collect(),
                );
            }
        }
        let mut over_threshold_cases = 0_usize;
        for a in &inputs {
            for b in &inputs {
                let want = naive_edit_distance(a, b);
                for k in 0_usize..=7 {
                    let got = bounded_edit_distance(a, b, k);
                    if want > k {
                        over_threshold_cases += 1;
                        assert_eq!(got, None, "a={a:?} b={b:?} k={k} d={want}");
                    } else {
                        assert_eq!(got, Some(want), "a={a:?} b={b:?} k={k}");
                    }
                }
            }
        }
        assert!(over_threshold_cases > 1000, "{over_threshold_cases}");
    }

    proptest! {
        #[test]
        fn edit_and_bounded_distance_match_naive_reference_across_single_and_multi_word(
            a in proptest::collection::vec(proptest::sample::select(b"ACGTN".to_vec()), 0..160),
            b in proptest::collection::vec(proptest::sample::select(b"ACGTN".to_vec()), 0..160),
            k in 0_usize..24,
        ) {
            let want = naive_edit_distance(&a, &b);
            prop_assert_eq!(edit_distance(&a, &b), want);
            prop_assert_eq!(edit_distance(&b, &a), want);
            let want_bounded = (want <= k).then_some(want);
            prop_assert_eq!(bounded_edit_distance(&a, &b, k), want_bounded);
            prop_assert_eq!(bounded_edit_distance(&b, &a, k), want_bounded);
        }
    }
}
