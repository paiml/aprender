//! Genomic interval overlap index (`BIO-OVERLAP-001`, `APR-BIO-NB-001` Part I §6).
//!
//! Intervals are 0-based half-open `[start, end)` and grouped by contig name.
//! Each contig keeps its intervals sorted by `(start, end)` (stable, so equal
//! keys keep input order) together with a prefix maximum of `end`. A query binary
//! searches for the first index whose prefix maximum exceeds the query start and
//! the first index whose start reaches the query end; every interval in between
//! is filtered exactly. The prefix maximum lets a long interval that starts early
//! (a spanning ancestor) stay a candidate for any later query.
//!
//! Empty intervals `[p, p)` are indexed and counted by [`IntervalIndex::len`],
//! but under strict half-open semantics they overlap nothing, and they are never
//! reported by a query, a count, a `has_overlap` check, or `nearest`.

use std::collections::BTreeMap;
use std::fmt;

/// One 0-based half-open interval `[start, end)` on a named contig, with a payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenomicInterval<T = usize> {
    pub contig: String,
    pub start: u64,
    pub end: u64,
    pub payload: T,
}

/// Errors from interval construction and queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverlapError {
    /// An interval or query had `start > end`.
    InvertedInterval {
        contig: String,
        start: u64,
        end: u64,
    },
}

impl fmt::Display for OverlapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvertedInterval { contig, start, end } => write!(
                f,
                "BIO_ERR_OVERLAP_INVERTED: {contig}:{start}-{end} has start greater than end"
            ),
        }
    }
}

impl std::error::Error for OverlapError {}

/// Refuse `start > end`. Shared by every constructor and query.
fn check_order(contig: &str, start: u64, end: u64) -> Result<(), OverlapError> {
    if start > end {
        return Err(OverlapError::InvertedInterval {
            contig: contig.to_owned(),
            start,
            end,
        });
    }
    Ok(())
}

impl<T> GenomicInterval<T> {
    /// Build an interval, refusing `start > end`.
    pub fn new(
        contig: impl Into<String>,
        start: u64,
        end: u64,
        payload: T,
    ) -> Result<Self, OverlapError> {
        let contig = contig.into();
        check_order(&contig, start, end)?;
        Ok(Self {
            contig,
            start,
            end,
            payload,
        })
    }

    /// Length `end - start`. Saturates to 0 on an inverted public-field literal.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// True when `start == end`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Strict half-open overlap with `[start, end)`: `a < d && c < b`.
    ///
    /// An empty interval on either side, `[p, p)`, overlaps nothing, so the
    /// predicate is false whenever either side has zero length.
    #[must_use]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start < self.end && start < end && self.start < end && start < self.end
    }
}

/// Sorted intervals on one contig with a prefix maximum of `end`.
#[derive(Debug, Clone)]
struct ContigIndex<T> {
    intervals: Vec<GenomicInterval<T>>,
    /// `max_end[i]` is the largest `end` among `intervals[..=i]`. Non-decreasing.
    max_end: Vec<u64>,
}

impl<T> ContigIndex<T> {
    fn new(mut intervals: Vec<GenomicInterval<T>>) -> Self {
        // Stable sort: equal (start, end) keys keep their input order.
        intervals.sort_by_key(|iv| (iv.start, iv.end));
        let mut running = 0;
        let max_end = intervals
            .iter()
            .map(|iv| {
                running = running.max(iv.end);
                running
            })
            .collect();
        Self { intervals, max_end }
    }

    /// Intervals overlapping `[start, end)`, in `(start, end)` order.
    fn overlapping(&self, start: u64, end: u64) -> impl Iterator<Item = &GenomicInterval<T>> {
        // Everything before `lo` ends at or before `start`, so it cannot overlap.
        let lo = self.max_end.partition_point(|&m| m <= start);
        // Everything from `hi` on starts at or after `end`, so it cannot overlap.
        let hi = self.intervals.partition_point(|iv| iv.start < end);
        let candidates = self.intervals.get(lo.min(hi)..hi).unwrap_or_default();
        candidates.iter().filter(move |iv| iv.overlaps(start, end))
    }
}

/// Per-contig augmented interval arrays, keyed by contig name.
#[derive(Debug, Clone)]
pub struct IntervalIndex<T = usize> {
    contigs: BTreeMap<String, ContigIndex<T>>,
    len: usize,
}

/// Distance from `pos` to the non-empty interval `iv`: 0 inside, otherwise to the
/// nearest covered base. `iv` must satisfy `start < end`.
fn distance<T>(iv: &GenomicInterval<T>, pos: u64) -> u64 {
    if pos < iv.start {
        iv.start - pos
    } else if pos < iv.end {
        0
    } else {
        pos - iv.end.saturating_sub(1)
    }
}

impl<T> IntervalIndex<T> {
    /// Build the index. Every interval must satisfy `start <= end`; input order
    /// is preserved among intervals with equal `(start, end)`.
    pub fn build(
        intervals: impl IntoIterator<Item = GenomicInterval<T>>,
    ) -> Result<Self, OverlapError> {
        let mut buckets: BTreeMap<String, Vec<GenomicInterval<T>>> = BTreeMap::new();
        let mut len = 0;
        for iv in intervals {
            check_order(&iv.contig, iv.start, iv.end)?;
            len += 1;
            buckets.entry(iv.contig.clone()).or_default().push(iv);
        }
        let contigs = buckets
            .into_iter()
            .map(|(name, ivs)| (name, ContigIndex::new(ivs)))
            .collect();
        Ok(Self { contigs, len })
    }

    /// Number of indexed intervals, including empty ones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when no intervals were indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Contig names in sorted order.
    #[must_use]
    pub fn contigs(&self) -> Vec<&str> {
        self.contigs.keys().map(String::as_str).collect()
    }

    /// Overlapping intervals for `[start, end)` on `contig`, in `(start, end)` order.
    /// Returns an empty vector for an unknown contig or `start == end`.
    pub fn query(
        &self,
        contig: &str,
        start: u64,
        end: u64,
    ) -> Result<Vec<&GenomicInterval<T>>, OverlapError> {
        Ok(self.scan(contig, start, end)?.collect())
    }

    /// Number of intervals overlapping `[start, end)` on `contig`.
    pub fn count(&self, contig: &str, start: u64, end: u64) -> Result<usize, OverlapError> {
        Ok(self.scan(contig, start, end)?.count())
    }

    /// Whether any interval overlaps `[start, end)` on `contig`.
    pub fn has_overlap(&self, contig: &str, start: u64, end: u64) -> Result<bool, OverlapError> {
        Ok(self.scan(contig, start, end)?.next().is_some())
    }

    /// Nearest non-empty interval to `pos` on `contig`, with its distance.
    ///
    /// Distance is 0 when `start <= pos < end`, `start - pos` when `pos < start`,
    /// and `pos - (end - 1)` when `pos >= end`. Ties go to the lowest `(start, end)`.
    /// Returns `None` if the contig has no non-empty interval. This scans the
    /// contig's intervals, so it is linear in the contig's interval count.
    #[must_use]
    pub fn nearest(&self, contig: &str, pos: u64) -> Option<(&GenomicInterval<T>, u64)> {
        self.contigs
            .get(contig)?
            .intervals
            .iter()
            .filter(|iv| iv.start < iv.end)
            .map(|iv| (iv, distance(iv, pos)))
            .min_by_key(|(iv, d)| (*d, iv.start, iv.end))
    }

    /// Validated overlap candidates for one contig. Shared by query, count and has_overlap.
    fn scan<'a>(
        &'a self,
        contig: &str,
        start: u64,
        end: u64,
    ) -> Result<impl Iterator<Item = &'a GenomicInterval<T>> + 'a, OverlapError> {
        check_order(contig, start, end)?;
        Ok(self
            .contigs
            .get(contig)
            .into_iter()
            .flat_map(move |c| c.overlapping(start, end)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(contig: &str, start: u64, end: u64, payload: usize) -> GenomicInterval<usize> {
        GenomicInterval::new(contig, start, end, payload).unwrap_or_else(|e| panic!("{e}"))
    }

    fn index(items: Vec<GenomicInterval<usize>>) -> IntervalIndex<usize> {
        IntervalIndex::build(items).unwrap_or_else(|e| panic!("{e}"))
    }

    fn payloads(hits: &[&GenomicInterval<usize>]) -> Vec<usize> {
        hits.iter().map(|h| h.payload).collect()
    }

    #[test]
    fn empty_index_answers_every_query_empty() {
        let idx = index(Vec::new());
        assert_eq!(idx.len(), 0);
        assert!(idx.is_empty());
        assert!(idx.contigs().is_empty());
        assert_eq!(idx.query("chr1", 0, 10), Ok(Vec::new()));
        assert_eq!(idx.count("chr1", 0, 10), Ok(0));
        assert_eq!(idx.has_overlap("chr1", 0, 10), Ok(false));
        assert_eq!(idx.nearest("chr1", 5), None);
    }

    #[test]
    fn unknown_contig_is_empty_not_error() {
        let idx = index(vec![iv("chr1", 0, 10, 0)]);
        assert_eq!(idx.query("chrZ", 0, 10), Ok(Vec::new()));
        assert_eq!(idx.count("chrZ", 0, 10), Ok(0));
        assert_eq!(idx.has_overlap("chrZ", 0, 10), Ok(false));
        assert_eq!(idx.nearest("chrZ", 5), None);
    }

    #[test]
    fn inverted_interval_refused_by_new() {
        let err = GenomicInterval::new("chr1", 10, 5, 0usize);
        assert_eq!(
            err,
            Err(OverlapError::InvertedInterval {
                contig: "chr1".to_owned(),
                start: 10,
                end: 5,
            })
        );
    }

    #[test]
    fn inverted_interval_refused_by_build() {
        let literal = GenomicInterval {
            contig: "chr1".to_owned(),
            start: 10,
            end: 5,
            payload: 0usize,
        };
        let err = IntervalIndex::build(vec![literal]);
        assert!(matches!(
            err,
            Err(OverlapError::InvertedInterval {
                start: 10,
                end: 5,
                ..
            })
        ));
    }

    #[test]
    fn inverted_query_refused_by_query_count_and_has_overlap() {
        let idx = index(vec![iv("chr1", 0, 10, 0)]);
        let want = OverlapError::InvertedInterval {
            contig: "chr1".to_owned(),
            start: 10,
            end: 5,
        };
        assert_eq!(idx.query("chr1", 10, 5).err(), Some(want.clone()));
        assert_eq!(idx.count("chr1", 10, 5).err(), Some(want.clone()));
        assert_eq!(idx.has_overlap("chr1", 10, 5).err(), Some(want));
        assert!(idx.query("chrZ", 10, 5).is_err());
    }

    #[test]
    fn zero_length_intervals_never_overlap_anything() {
        let point = iv("chr1", 5, 5, 0);
        assert!(point.is_empty());
        assert_eq!(point.len(), 0);
        assert!(!point.overlaps(0, 10));
        assert!(!point.overlaps(5, 5));

        let idx = index(vec![point]);
        assert_eq!(idx.len(), 1);
        assert!(!idx.is_empty());
        assert_eq!(idx.query("chr1", 0, 10), Ok(Vec::new()));
        assert_eq!(idx.count("chr1", 4, 6), Ok(0));
        assert_eq!(idx.has_overlap("chr1", 0, 10), Ok(false));
        assert_eq!(idx.query("chr1", 5, 5), Ok(Vec::new()));
        assert_eq!(idx.nearest("chr1", 5), None);
    }

    #[test]
    fn adjacent_half_open_intervals_do_not_overlap() {
        let idx = index(vec![iv("chr1", 0, 10, 0), iv("chr1", 10, 20, 1)]);
        assert_eq!(
            payloads(&idx.query("chr1", 0, 10).unwrap_or_default()),
            vec![0]
        );
        assert_eq!(
            payloads(&idx.query("chr1", 10, 20).unwrap_or_default()),
            vec![1]
        );
        assert_eq!(
            payloads(&idx.query("chr1", 9, 11).unwrap_or_default()),
            vec![0, 1]
        );
        assert_eq!(idx.has_overlap("chr1", 20, 30), Ok(false));
        assert!(!iv("chr1", 0, 10, 0).overlaps(10, 20));
        assert!(!iv("chr1", 10, 20, 0).overlaps(0, 10));
    }

    #[test]
    fn long_spanning_ancestor_is_never_pruned() {
        // [0, 10000) starts first and spans many tiny intervals.
        let mut items = vec![iv("chr1", 0, 10_000, 0)];
        items.extend((1..=2000).map(|k| iv("chr1", k, k + 1, k as usize)));
        let idx = index(items);

        let at_500 = idx.query("chr1", 500, 501).unwrap_or_default();
        assert_eq!(payloads(&at_500), vec![0, 500]);
        assert_eq!(idx.count("chr1", 9999, 10_000), Ok(1));
        assert_eq!(idx.count("chr1", 20_000, 20_001), Ok(0));
    }

    #[test]
    fn nested_interval_found_after_longer_outer_interval_ends() {
        // [400, 9000) is an ancestor of [8999, 9000); a query past 9000 must skip it.
        let idx = index(vec![
            iv("chr1", 0, 100, 0),
            iv("chr1", 400, 9000, 1),
            iv("chr1", 8999, 9000, 2),
        ]);
        assert_eq!(
            payloads(&idx.query("chr1", 8999, 9000).unwrap_or_default()),
            vec![1, 2]
        );
        assert_eq!(
            payloads(&idx.query("chr1", 9000, 9100).unwrap_or_default()),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn u64_max_boundaries_do_not_overflow() {
        let top = u64::MAX;
        let idx = index(vec![
            GenomicInterval::new("chr1", top - 5, top, 0usize).unwrap_or_else(|e| panic!("{e}")),
            GenomicInterval::new("chr1", 0, top, 1usize).unwrap_or_else(|e| panic!("{e}")),
        ]);
        let hits = idx.query("chr1", top - 1, top).unwrap_or_default();
        assert_eq!(payloads(&hits), vec![1, 0]);
        assert_eq!(idx.count("chr1", 0, top), Ok(2));
        assert_eq!(idx.nearest("chr1", top - 1).map(|(_, d)| d), Some(0));
        assert_eq!(iv("chr1", 0, top, 0).len(), top);
        assert!(iv("chr1", 0, top, 0).overlaps(top - 1, top));
    }

    #[test]
    fn multi_contig_results_are_isolated() {
        let idx = index(vec![
            iv("chr2", 0, 10, 2),
            iv("chr1", 0, 10, 1),
            iv("chr1", 5, 15, 3),
        ]);
        assert_eq!(idx.contigs(), vec!["chr1", "chr2"]);
        assert_eq!(
            payloads(&idx.query("chr1", 0, 10).unwrap_or_default()),
            vec![1, 3]
        );
        assert_eq!(
            payloads(&idx.query("chr2", 0, 10).unwrap_or_default()),
            vec![2]
        );
        assert_eq!(idx.count("chr3", 0, 10), Ok(0));
        assert_eq!(idx.len(), 3);
    }

    #[test]
    fn nearest_inside_left_right_and_ties() {
        let idx = index(vec![iv("chr1", 10, 20, 0), iv("chr1", 0, 5, 1)]);
        assert_eq!(
            idx.nearest("chr1", 12).map(|(h, d)| (h.payload, d)),
            Some((0, 0))
        );
        assert_eq!(
            idx.nearest("chr1", 3).map(|(h, d)| (h.payload, d)),
            Some((1, 0))
        );
        // pos 7: [0,5) is 3 past its last base 4; [10,20) is 3 before start 10.
        assert_eq!(
            idx.nearest("chr1", 7).map(|(h, d)| (h.payload, d)),
            Some((1, 3))
        );
        // pos 25 is 6 past the last base 19 of [10,20).
        assert_eq!(
            idx.nearest("chr1", 25).map(|(h, d)| (h.payload, d)),
            Some((0, 6))
        );
        // pos 10 is 1 past the last base 9 of [0,10) only if it were there; here it is inside [10,20).
        assert_eq!(
            idx.nearest("chr1", 20).map(|(h, d)| (h.payload, d)),
            Some((0, 1))
        );
    }

    #[test]
    fn nearest_skips_points_and_handles_point_only_contig() {
        let idx = index(vec![
            iv("chr1", 5, 5, 0),
            iv("chr1", 20, 21, 1),
            iv("chr2", 3, 3, 2),
        ]);
        assert_eq!(
            idx.nearest("chr1", 5).map(|(h, d)| (h.payload, d)),
            Some((1, 15))
        );
        assert_eq!(idx.nearest("chr2", 3), None);
    }

    #[test]
    fn overlaps_predicate_covers_containment_and_partial() {
        let a = iv("chr1", 10, 20, 0);
        assert!(a.overlaps(15, 16));
        assert!(a.overlaps(0, 11));
        assert!(a.overlaps(19, 30));
        assert!(a.overlaps(0, 100));
        assert!(!a.overlaps(0, 10));
        assert!(!a.overlaps(20, 25));
        assert_eq!(iv("chr1", 3, 10, 0).len(), 7);
    }

    #[test]
    fn inverted_public_literal_is_safe_on_len_and_overlaps() {
        let bad = GenomicInterval {
            contig: "chr1".to_owned(),
            start: 10,
            end: 5,
            payload: 0usize,
        };
        assert_eq!(bad.len(), 0);
        assert!(!bad.overlaps(0, 100));
    }
}

#[cfg(test)]
mod prop {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;

    const CONTIGS: [&str; 3] = ["chr1", "chr2", "chrX"];

    /// (contig index, start, end) with empty, short and wide spans all represented.
    fn arb_span() -> impl Strategy<Value = (usize, u64, u64)> {
        (
            0usize..3,
            0u64..300,
            prop_oneof![Just(0u64), 0u64..40, 0u64..300],
        )
            .prop_map(|(c, s, len)| (c, s, s + len))
    }

    fn to_records(spans: &[(usize, u64, u64)]) -> Vec<GenomicInterval<usize>> {
        spans
            .iter()
            .enumerate()
            .map(|(i, &(c, s, e))| {
                GenomicInterval::new(CONTIGS[c], s, e, i).unwrap_or_else(|e| panic!("{e}"))
            })
            .collect()
    }

    /// Naive O(N) reference for query: input-order filter, then stable sort by (start, end).
    fn naive_query(
        recs: &[GenomicInterval<usize>],
        contig: &str,
        s: u64,
        e: u64,
    ) -> Vec<GenomicInterval<usize>> {
        let mut hits: Vec<GenomicInterval<usize>> = recs
            .iter()
            .filter(|r| r.contig == contig && r.overlaps(s, e))
            .cloned()
            .collect();
        hits.sort_by_key(|r| (r.start, r.end));
        hits
    }

    /// Distance from `pos` to the nearest base of `[s, e)`, computed base by base in the
    /// naive reference so it does not share the index's formula.
    fn naive_distance(r: &GenomicInterval<usize>, pos: u64) -> u64 {
        (r.start..r.end)
            .map(|x| x.abs_diff(pos))
            .min()
            .unwrap_or(u64::MAX)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn query_count_has_overlap_match_naive(
            spans in vec(arb_span(), 0..60),
            qc in 0usize..3,
            qs in 0u64..320,
            ql in 0u64..120,
        ) {
            let records = to_records(&spans);
            let idx = IntervalIndex::build(records.clone())
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            let contig = CONTIGS[qc];
            let qe = qs + ql;
            let expect = naive_query(&records, contig, qs, qe);

            let got: Vec<GenomicInterval<usize>> = idx
                .query(contig, qs, qe)
                .map_err(|e| TestCaseError::fail(e.to_string()))?
                .into_iter()
                .cloned()
                .collect();
            prop_assert_eq!(&got, &expect);
            prop_assert_eq!(idx.count(contig, qs, qe).ok(), Some(expect.len()));
            prop_assert_eq!(idx.has_overlap(contig, qs, qe).ok(), Some(!expect.is_empty()));
        }

        #[test]
        fn nearest_matches_naive(
            spans in vec(arb_span(), 0..60),
            qc in 0usize..3,
            pos in 0u64..700,
        ) {
            let records = to_records(&spans);
            let idx = IntervalIndex::build(records.clone())
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            let contig = CONTIGS[qc];
            let expect = records
                .iter()
                .filter(|r| r.contig == contig && r.start < r.end)
                .map(|r| (r, naive_distance(r, pos)))
                .min_by_key(|(r, d)| (*d, r.start, r.end))
                .map(|(r, d)| (r.clone(), d));
            let got = idx.nearest(contig, pos).map(|(r, d)| (r.clone(), d));
            prop_assert_eq!(got, expect);
        }
    }
}
