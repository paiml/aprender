//! N-gram decontamination for benchmark safety.
//!
//! Detects overlap between training data and evaluation benchmarks
//! using n-gram fingerprinting. Training samples that exceed the
//! overlap threshold are flagged for removal.
//!
//! # Algorithm
//!
//! 1. Build n-gram set from each reference benchmark sample
//! 2. For each training sample, compute n-gram overlap ratio
//! 3. Flag samples exceeding threshold (default 50%)
//!
//! # References
//!
//! - Spec §12.1: Decontamination Protocol
//! - AC-016: <1% n-gram overlap between training and eval data
//! - GH-9: `apr validate --decontaminate`

use std::collections::{hash_map::Entry, HashMap, HashSet};

/// Result of decontamination check on a single sample.
#[derive(Debug, Clone)]
pub struct ContaminationResult {
    /// Index of the training sample
    pub sample_index: usize,
    /// Maximum overlap ratio with any reference sample (0.0 to 1.0)
    pub max_overlap: f64,
    /// Index of the reference sample with highest overlap
    pub matched_reference: usize,
    /// Whether this sample exceeds the contamination threshold
    pub contaminated: bool,
}

/// Summary report of decontamination check.
#[derive(Debug, Clone)]
pub struct DecontaminationReport {
    /// N-gram size used
    pub ngram_size: usize,
    /// Overlap threshold used
    pub threshold: f64,
    /// Total training samples checked
    pub total_samples: usize,
    /// Training samples that yielded at least one n-gram and were therefore
    /// actually compared against the reference set.
    ///
    /// Samples shorter than `ngram_size` (and every sample when `ngram_size`
    /// is 0) produce no n-grams and are silently un-checkable. When this is 0
    /// but `total_samples` is not, the check was **vacuous**: a clean
    /// `contamination_rate` of 0.0 proves nothing.
    pub evaluated_samples: usize,
    /// Reference samples that yielded at least one n-gram. Zero here also
    /// makes the check vacuous — nothing could ever be matched against.
    pub evaluated_references: usize,
    /// Number of contaminated samples
    pub contaminated_count: usize,
    /// Contamination rate (0.0 to 1.0)
    pub contamination_rate: f64,
    /// Per-sample results (only contaminated samples included)
    pub flagged: Vec<ContaminationResult>,
}

impl DecontaminationReport {
    /// Whether the configuration made the check meaningless.
    ///
    /// True when there was input to check but nothing could be compared —
    /// e.g. `ngram_size` exceeds the length of every sample, or is 0. A
    /// caller enforcing a contamination gate must treat this as a failure,
    /// not as a pass.
    #[must_use]
    pub fn is_vacuous(&self) -> bool {
        (self.total_samples > 0 && self.evaluated_samples == 0) || self.evaluated_references == 0
    }
}

/// The characters n-grams are cut from: whitespace dropped, lowercased.
fn normalized_chars(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// The n-grams of already normalized characters, repeats included.
///
/// None at all when `n` is 0 or larger than the text — a zero-width window has
/// no meaning, and this function must remain total: `n` reaches here from a
/// user-supplied `--ngram` flag.
fn ngrams(chars: &[char], n: usize) -> std::slice::Windows<'_, char> {
    if n == 0 {
        return [].windows(1);
    }
    chars.windows(n)
}

/// Extract the distinct character-level n-grams from text.
fn extract_ngrams(text: &str, n: usize) -> HashSet<Vec<char>> {
    ngrams(&normalized_chars(text), n)
        .map(<[char]>::to_vec)
        .collect()
}

/// Compute n-gram overlap ratio between two texts.
///
/// Returns the fraction of n-grams in `candidate` that also
/// appear in `reference`. Range: 0.0 (no overlap) to 1.0 (complete).
pub fn ngram_overlap(candidate: &str, reference: &str, n: usize) -> f64 {
    let cand_ngrams = extract_ngrams(candidate, n);
    if cand_ngrams.is_empty() {
        return 0.0;
    }

    let ref_ngrams = extract_ngrams(reference, n);
    let intersection = cand_ngrams.intersection(&ref_ngrams).count();

    intersection as f64 / cand_ngrams.len() as f64
}

/// The texts of an index that hold one n-gram, in order. Most n-grams have a
/// single holder, which needs no allocation of its own.
struct Holders {
    first: usize,
    others: Vec<usize>,
}

/// N-gram -> texts that contain it, so a text only visits those it shares
/// something with instead of all of them.
struct NgramIndex<'a> {
    postings: HashMap<&'a [char], Holders>,
    /// Distinct n-grams of each text.
    distinct: Vec<usize>,
    /// Shared n-grams per text for the text at hand; all 0 in between.
    shared: Vec<usize>,
}

impl<'a> NgramIndex<'a> {
    fn new(texts: &'a [Vec<char>], n: usize) -> Self {
        let total = texts.iter().map(|chars| ngrams(chars, n).len()).sum();
        let mut postings: HashMap<&'a [char], Holders> = HashMap::with_capacity(total);
        let mut distinct = vec![0; texts.len()];
        for (id, chars) in texts.iter().enumerate() {
            for ngram in ngrams(chars, n) {
                match postings.entry(ngram) {
                    Entry::Vacant(slot) => {
                        let (first, others) = (id, Vec::new());
                        slot.insert(Holders { first, others });
                    }
                    Entry::Occupied(slot) => {
                        let holders = slot.into_mut();
                        // Ids arrive in order, so a repeat inside one text is last.
                        if *holders.others.last().unwrap_or(&holders.first) == id {
                            continue;
                        }
                        holders.others.push(id);
                    }
                }
                distinct[id] += 1;
            }
        }
        Self {
            postings,
            distinct,
            shared: vec![0; texts.len()],
        }
    }

    /// The indexed texts that share n-grams with `ngrams`, each with how many
    /// it shares, in no particular order.
    fn shared_with(&mut self, ngrams: &HashSet<&[char]>) -> Vec<(usize, usize)> {
        let mut touched = Vec::new();
        let mut count = |holders: &Holders| {
            for &id in std::iter::once(&holders.first).chain(&holders.others) {
                if self.shared[id] == 0 {
                    touched.push(id);
                }
                self.shared[id] += 1;
            }
        };
        // Look up the smaller side in the larger one: hashing a long n-gram is
        // the main cost. A walk over the index also passes its unused slots, 16
        // at a time.
        if self.postings.len() + self.postings.capacity() / 16 < ngrams.len() {
            for (ngram, holders) in &self.postings {
                if ngrams.contains(ngram) {
                    count(holders);
                }
            }
        } else {
            for ngram in ngrams {
                if let Some(holders) = self.postings.get(ngram) {
                    count(holders);
                }
            }
        }
        touched
            .into_iter()
            .map(|id| (id, std::mem::take(&mut self.shared[id])))
            .collect()
    }
}

/// How a training sample compares with the references.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SampleMatch {
    /// Distinct n-grams of the sample.
    ngrams: usize,
    /// How many of them the best matching reference holds as well.
    shared: usize,
    /// That reference; 0 when none shares an n-gram.
    reference: usize,
}

impl SampleMatch {
    fn new(ngrams: usize) -> Self {
        Self {
            ngrams,
            ..Self::default()
        }
    }

    /// Keep `reference` if it shares more, or as much and has a lower index.
    fn consider(&mut self, reference: usize, shared: usize) {
        if shared > self.shared || (shared == self.shared && reference < self.reference) {
            (self.reference, self.shared) = (reference, shared);
        }
    }
}

/// Match every sample through an index of the references. Also returns the
/// number of references with at least one n-gram.
fn match_through_references(
    samples: &[&str],
    references: &[&str],
    n: usize,
) -> (Vec<SampleMatch>, usize) {
    let ref_chars: Vec<_> = references
        .iter()
        .map(|text| normalized_chars(text))
        .collect();
    let mut index = NgramIndex::new(&ref_chars, n);
    let evaluated_references = index.distinct.iter().filter(|&&count| count > 0).count();

    let mut matches = Vec::with_capacity(samples.len());
    for sample in samples {
        let chars = normalized_chars(sample);
        let sample_ngrams: HashSet<&[char]> = ngrams(&chars, n).collect();
        let mut best = SampleMatch::new(sample_ngrams.len());
        for (reference, shared) in index.shared_with(&sample_ngrams) {
            best.consider(reference, shared);
        }
        matches.push(best);
    }
    (matches, evaluated_references)
}

/// The same result as [`match_through_references`], through an index of the
/// samples.
fn match_through_samples(
    samples: &[&str],
    references: &[&str],
    n: usize,
) -> (Vec<SampleMatch>, usize) {
    let sample_chars: Vec<_> = samples.iter().map(|text| normalized_chars(text)).collect();
    let mut index = NgramIndex::new(&sample_chars, n);
    let mut matches: Vec<_> = index
        .distinct
        .iter()
        .map(|&count| SampleMatch::new(count))
        .collect();

    let mut evaluated_references = 0;
    for (j, reference) in references.iter().enumerate() {
        let chars = normalized_chars(reference);
        let ref_ngrams: HashSet<&[char]> = ngrams(&chars, n).collect();
        evaluated_references += usize::from(!ref_ngrams.is_empty());
        for (sample, shared) in index.shared_with(&ref_ngrams) {
            matches[sample].consider(j, shared);
        }
    }
    (matches, evaluated_references)
}

/// Check training data against reference benchmarks for contamination.
///
/// # Arguments
///
/// * `training_samples` - Training data texts
/// * `reference_samples` - Benchmark/eval texts to check against
/// * `ngram_size` - Size of n-grams (default: 10)
/// * `threshold` - Overlap ratio above which a sample is contaminated
///
/// # Returns
///
/// `DecontaminationReport` with per-sample results and summary stats.
pub fn check_contamination(
    training_samples: &[&str],
    reference_samples: &[&str],
    ngram_size: usize,
    threshold: f64,
) -> DecontaminationReport {
    // Building the index costs more per n-gram than looking one up, in time and
    // in memory, so the side with fewer n-grams is indexed.
    let size = |texts: &[&str]| -> usize {
        let ngrams = texts.iter().map(|text| {
            let chars = text.chars().filter(|c| !c.is_whitespace()).count();
            (chars + 1).saturating_sub(ngram_size)
        });
        ngrams.sum()
    };
    let (matches, evaluated_references) = if size(training_samples) < size(reference_samples) {
        match_through_samples(training_samples, reference_samples, ngram_size)
    } else {
        match_through_references(training_samples, reference_samples, ngram_size)
    };

    let mut flagged = Vec::new();
    let mut evaluated_samples = 0usize;

    for (i, best) in matches.iter().enumerate() {
        if best.ngrams == 0 {
            continue;
        }
        evaluated_samples += 1;

        let max_overlap = best.shared as f64 / best.ngrams as f64;
        if max_overlap > threshold {
            flagged.push(ContaminationResult {
                sample_index: i,
                max_overlap,
                matched_reference: best.reference,
                contaminated: true,
            });
        }
    }

    let contaminated_count = flagged.len();
    let total = training_samples.len();
    let rate = if total > 0 {
        contaminated_count as f64 / total as f64
    } else {
        0.0
    };

    DecontaminationReport {
        ngram_size,
        threshold,
        total_samples: total,
        evaluated_samples,
        evaluated_references,
        contaminated_count,
        contamination_rate: rate,
        flagged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_ngrams() {
        let ngrams = extract_ngrams("hello world", 3);
        // "helloworld" -> "hel", "ell", "llo", "low", "owo", "wor", "orl", "rld"
        assert_eq!(ngrams.len(), 8);
    }

    #[test]
    fn test_extract_ngrams_short_text() {
        let ngrams = extract_ngrams("hi", 10);
        assert!(ngrams.is_empty());
    }

    #[test]
    fn test_ngram_overlap_identical() {
        let overlap = ngram_overlap("def fibonacci(n):", "def fibonacci(n):", 5);
        assert!((overlap - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_ngram_overlap_no_match() {
        let overlap = ngram_overlap(
            "completely different text about cooking",
            "def fibonacci(n): return n if n < 2",
            10,
        );
        assert!(overlap < 0.1);
    }

    #[test]
    fn test_ngram_overlap_partial() {
        let overlap = ngram_overlap(
            "def fibonacci(n): return n if n < 2 else fibonacci(n-1)",
            "def fibonacci(n): return fib(n-1) + fib(n-2)",
            5,
        );
        // Partial overlap from shared prefix
        assert!(overlap > 0.0);
        assert!(overlap < 1.0);
    }

    #[test]
    fn test_check_contamination_clean() {
        let training = vec![
            "def sort_list(lst): return sorted(lst)",
            "def reverse_string(s): return s[::-1]",
        ];
        let reference =
            vec!["def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)"];

        let report = check_contamination(&training, &reference, 10, 0.5);
        assert_eq!(report.contaminated_count, 0);
        assert!(report.contamination_rate < 0.01);
    }

    #[test]
    fn test_check_contamination_flagged() {
        let reference_text =
            "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)";
        let training = vec![
            "def sort_list(lst): return sorted(lst)",
            reference_text, // exact copy
        ];
        let reference = vec![reference_text];

        let report = check_contamination(&training, &reference, 10, 0.5);
        assert_eq!(report.contaminated_count, 1);
        assert_eq!(report.flagged[0].sample_index, 1);
        assert!((report.flagged[0].max_overlap - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_check_contamination_threshold() {
        let training =
            vec!["def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)"];
        let reference = vec!["def fibonacci(n): return n if n < 2 else fib(n-1) + fib(n-2)"];

        // Strict threshold should catch partial overlap
        let strict = check_contamination(&training, &reference, 5, 0.3);
        // Lenient threshold should pass
        let lenient = check_contamination(&training, &reference, 10, 0.9);

        assert!(strict.contaminated_count >= lenient.contaminated_count);
    }

    /// A zero n-gram size arrives from a user-supplied `--ngram` flag and used
    /// to reach `slice::windows(0)`, aborting the process with
    /// "window size must be non-zero". It must return, and it must not claim
    /// the corpus is clean.
    #[test]
    fn test_ngram_size_zero_does_not_panic_and_is_vacuous() {
        let text = "def fibonacci(n): return n if n < 2 else fibonacci(n-1)";
        assert!(extract_ngrams(text, 0).is_empty());
        assert!((ngram_overlap(text, text, 0) - 0.0).abs() < f64::EPSILON);

        let report = check_contamination(&[text, "unrelated gardening text"], &[text], 0, 0.5);
        assert_eq!(report.total_samples, 2);
        assert_eq!(report.evaluated_samples, 0);
        assert_eq!(report.contaminated_count, 0);
        assert!(
            report.is_vacuous(),
            "ngram_size 0 compares nothing; a 0.00% rate must not read as a pass"
        );
    }

    /// An n-gram larger than every sample also silently compares nothing —
    /// the same vacuous-pass hazard, reached without a panic.
    #[test]
    fn test_oversized_ngram_is_vacuous_not_clean() {
        let leaked = "the capital of france is paris";
        let report = check_contamination(&[leaked, leaked], &[leaked], 1000, 0.5);
        assert_eq!(report.total_samples, 2);
        assert_eq!(report.evaluated_samples, 0);
        assert_eq!(report.contaminated_count, 0);
        assert!((report.contamination_rate - 0.0).abs() < f64::EPSILON);
        assert!(
            report.is_vacuous(),
            "two byte-identical copies of the benchmark must never be reported as clean"
        );
    }

    /// A reference set whose samples are all too short compares nothing
    /// either, even when the training samples are long enough.
    #[test]
    fn test_short_references_only_is_vacuous() {
        let training = "def fibonacci(n): return n if n < 2 else fibonacci(n-1)";
        let report = check_contamination(&[training], &["hi"], 10, 0.5);
        assert_eq!(report.evaluated_samples, 1);
        assert_eq!(report.evaluated_references, 0);
        assert!(report.is_vacuous());
    }

    /// The healthy path must NOT be flagged as vacuous, or the gate would
    /// fail closed on every real corpus.
    #[test]
    fn test_real_check_is_not_vacuous() {
        let leaked = "def fibonacci(n): return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)";
        let report = check_contamination(
            &["def sort_list(lst): return sorted(lst)", leaked],
            &[leaked],
            10,
            0.5,
        );
        assert_eq!(report.evaluated_samples, 2);
        assert_eq!(report.evaluated_references, 1);
        assert!(!report.is_vacuous());
        assert_eq!(report.contaminated_count, 1);
    }

    #[test]
    fn test_empty_inputs() {
        let report = check_contamination(&[], &["some reference"], 10, 0.5);
        assert_eq!(report.total_samples, 0);
        assert_eq!(report.contaminated_count, 0);

        let report2 = check_contamination(&["some training"], &[], 10, 0.5);
        assert_eq!(report2.contaminated_count, 0);
    }

    /// Every training sample against every reference, one set intersection each:
    /// evaluated samples, evaluated references and flagged samples.
    fn check_contamination_all_pairs(
        training_samples: &[&str],
        reference_samples: &[&str],
        ngram_size: usize,
        threshold: f64,
    ) -> (usize, usize, Vec<(usize, u64, usize)>) {
        let ref_sets: Vec<_> = reference_samples
            .iter()
            .map(|s| extract_ngrams(s, ngram_size))
            .collect();
        let evaluated_references = ref_sets.iter().filter(|s| !s.is_empty()).count();
        let mut evaluated_samples = 0;
        let mut flagged = Vec::new();
        for (i, sample) in training_samples.iter().enumerate() {
            let cand = extract_ngrams(sample, ngram_size);
            if cand.is_empty() {
                continue;
            }
            evaluated_samples += 1;
            let (mut max_overlap, mut matched) = (0.0_f64, 0);
            for (j, ref_set) in ref_sets.iter().enumerate() {
                let overlap = cand.intersection(ref_set).count() as f64 / cand.len() as f64;
                if overlap > max_overlap {
                    (max_overlap, matched) = (overlap, j);
                }
            }
            if max_overlap > threshold {
                flagged.push((i, max_overlap.to_bits(), matched));
            }
        }
        (evaluated_samples, evaluated_references, flagged)
    }

    /// Whichever side is indexed, the report must hold the same overlaps, bit for
    /// bit, and break ties between references the same way as comparing every pair.
    #[test]
    fn test_reference_index_matches_all_pairs() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        // A small vocabulary makes partial overlaps and ties common. The last
        // words cover case folding that changes the length, and non-ASCII.
        let words = ["foo", "Bar", "fo", "ob", "a", "", " ", "İx", "ß", "日本"];
        let mut flagged_total = 0;
        for round in 0..150 {
            let mut text = |max_words: usize| {
                let len = next(max_words);
                let picked: Vec<&str> = (0..len).map(|_| words[next(words.len())]).collect();
                picked.join(" ")
            };
            let mut references: Vec<String> = (0..round % 7).map(|_| text(12)).collect();
            if let Some(first) = references.first().cloned() {
                references.push(first); // exact duplicate: the lower index must win
            }
            let mut training: Vec<String> = (0..8).map(|_| text(15)).collect();
            training.extend(references.iter().cloned());

            let training: Vec<&str> = training.iter().map(String::as_str).collect();
            let references: Vec<&str> = references.iter().map(String::as_str).collect();
            for ngram_size in [0, 1, 2, 3, 5, 100] {
                assert_eq!(
                    match_through_samples(&training, &references, ngram_size),
                    match_through_references(&training, &references, ngram_size),
                    "n={ngram_size}"
                );
                for threshold in [-1.0, 0.0, 0.3, 0.5, 1.0, f64::NAN] {
                    // The training side is the larger one here, so swap them as well.
                    for (samples, refs) in [(&training, &references), (&references, &training)] {
                        let report = check_contamination(samples, refs, ngram_size, threshold);
                        let flagged: Vec<_> = report
                            .flagged
                            .iter()
                            .map(|f| (f.sample_index, f.max_overlap.to_bits(), f.matched_reference))
                            .collect();
                        flagged_total += flagged.len();
                        assert_eq!(
                            (
                                report.evaluated_samples,
                                report.evaluated_references,
                                flagged
                            ),
                            check_contamination_all_pairs(samples, refs, ngram_size, threshold),
                            "n={ngram_size} threshold={threshold}"
                        );
                    }
                }
            }
        }
        assert!(flagged_total > 1000, "only {flagged_total} samples flagged");
    }

    /// A text much larger than the index makes the lookup walk the index.
    #[test]
    fn test_short_text_against_long_text_matches_all_pairs() {
        let words: Vec<String> = (0..60).map(|i| format!("word{i}")).collect();
        let long = words.join(" ");
        let short = ["word7 word8", "Word58 word59 word60", "none of these"];
        for ngram_size in [1, 4, 9] {
            for (samples, refs) in [(&[&*long][..], &short[..]), (&short[..], &[&*long][..])] {
                let report = check_contamination(samples, refs, ngram_size, -1.0);
                let flagged: Vec<_> = report
                    .flagged
                    .iter()
                    .map(|f| (f.sample_index, f.max_overlap.to_bits(), f.matched_reference))
                    .collect();
                assert_eq!(flagged.len(), samples.len());
                assert_eq!(
                    (
                        report.evaluated_samples,
                        report.evaluated_references,
                        flagged
                    ),
                    check_contamination_all_pairs(samples, refs, ngram_size, -1.0),
                    "n={ngram_size}"
                );
            }
        }
    }
}
