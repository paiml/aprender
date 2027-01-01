//! Boilerplate-masked 8/12-gram + substring zero-contamination scanner (Boundary Law #14).

use std::collections::{HashMap, HashSet};

use super::boilerplate::{
    collect_boilerplate_ngrams, common_match_len, normalize_words, split_unmasked_runs,
};

/// Boilerplate-masked 8/12-gram + 48-char substring zero-contamination scanner (Law #14).
///
/// Builds a boilerplate `k`-gram set (`df >= min_df`), masks covered tokens into sentinel
/// breaks, and indexes all content `ngram_len`-grams plus lossless pigeonhole anchors
/// (`anchor_len = min_substr_chars.div_ceil(2)`, guaranteeing `2 * anchor_len - 1 <= min_substr_chars`
/// and `anchor_len >= 1` whenever `min_substr_chars > 0`, with zero silent bucket dropping).
#[derive(Debug, Clone)]
pub struct ZeroLeakScanner {
    boilerplate_k: usize,
    ngram_len: usize,
    min_substr_chars: usize,
    anchor_len: usize,
    boilerplate_ngrams: HashSet<Vec<String>>,
    eval_content_ngrams: HashSet<Vec<String>>,
    eval_masked_segments: Vec<Vec<char>>,
    anchors: HashMap<Vec<char>, Vec<(usize, usize)>>,
}

impl ZeroLeakScanner {
    /// Construct a scanner using standard Law #14 parameters (`k=8, min_df=4, ngram=12, substr=48`).
    #[must_use]
    pub fn from_eval_corpus(eval_items: &[&str]) -> Self {
        Self::with_config(eval_items, 8, 4, 12, 48)
    }

    /// Construct a scanner with explicit n-gram and substring thresholds.
    #[must_use]
    pub fn with_config(
        eval_items: &[&str],
        boilerplate_k: usize,
        boilerplate_min_df: usize,
        ngram_len: usize,
        min_substr_chars: usize,
    ) -> Self {
        let tokenized_eval: Vec<Vec<String>> =
            eval_items.iter().map(|s| normalize_words(s)).collect();
        let boilerplate_ngrams =
            collect_boilerplate_ngrams(&tokenized_eval, boilerplate_k, boilerplate_min_df);

        // Pigeonhole guarantee: non-overlapping stride `A` hits every match of length `L`
        // iff `2 * A - 1 <= L`, i.e. `A <= (L + 1) / 2` (and `A >= 1` for `L >= 1`).
        let anchor_len = if min_substr_chars == 0 {
            0
        } else {
            min_substr_chars.div_ceil(2)
        };
        let mut eval_content_ngrams: HashSet<Vec<String>> = HashSet::new();
        let mut eval_masked_segments: Vec<Vec<char>> = Vec::new();
        let mut anchors: HashMap<Vec<char>, Vec<(usize, usize)>> = HashMap::new();

        for toks in &tokenized_eval {
            for run in split_unmasked_runs(toks, &boilerplate_ngrams, boilerplate_k) {
                index_content_run(
                    &run,
                    ngram_len,
                    min_substr_chars,
                    anchor_len,
                    &mut eval_content_ngrams,
                    &mut eval_masked_segments,
                    &mut anchors,
                );
            }
        }

        Self {
            boilerplate_k,
            ngram_len,
            min_substr_chars,
            anchor_len,
            boilerplate_ngrams,
            eval_content_ngrams,
            eval_masked_segments,
            anchors,
        }
    }

    /// Number of high-DF boilerplate n-grams identified across the eval corpus.
    #[must_use]
    pub fn boilerplate_count(&self) -> usize {
        self.boilerplate_ngrams.len()
    }

    /// Return `true` if `candidate` shares any boilerplate-masked `ngram_len`-gram
    /// or `>= min_substr_chars`-char substring with the indexed eval corpus.
    #[must_use]
    pub fn is_contaminated(&self, candidate: &str) -> bool {
        let toks = normalize_words(candidate);
        split_unmasked_runs(&toks, &self.boilerplate_ngrams, self.boilerplate_k)
            .iter()
            .any(|run| self.is_run_contaminated(run))
    }

    fn is_run_contaminated(&self, run: &[String]) -> bool {
        if self.ngram_len > 0
            && run.len() >= self.ngram_len
            && run
                .windows(self.ngram_len)
                .any(|win| self.eval_content_ngrams.contains(win))
        {
            return true;
        }
        if self.min_substr_chars > 0 && self.anchor_len > 0 && !self.anchors.is_empty() {
            let seg_chars: Vec<char> = run.join(" ").chars().collect();
            return seg_chars.len() >= self.min_substr_chars
                && self.has_substring_overlap(&seg_chars);
        }
        false
    }

    /// Count how many candidate calibration sequences are contaminated.
    #[must_use]
    pub fn count_overlaps(&self, candidates: &[&str]) -> usize {
        candidates
            .iter()
            .filter(|c| self.is_contaminated(c))
            .count()
    }

    /// Verify strict zero-leak (`overlap == 0`, Boundary Law #14).
    #[must_use]
    pub fn verify_zero_leak(&self, candidates: &[&str]) -> bool {
        self.count_overlaps(candidates) == 0
    }

    fn has_substring_overlap(&self, cand: &[char]) -> bool {
        if self.anchor_len == 0 || cand.len() < self.anchor_len {
            return false;
        }
        for tpos in 0..=(cand.len() - self.anchor_len) {
            let Some(hits) = self.anchors.get(&cand[tpos..tpos + self.anchor_len]) else {
                continue;
            };
            if hits.iter().any(|&(seg_idx, vpos)| {
                let vtxt = &self.eval_masked_segments[seg_idx];
                common_match_len(cand, tpos, vtxt, vpos, self.anchor_len) >= self.min_substr_chars
            }) {
                return true;
            }
        }
        false
    }
}

fn index_content_run(
    run: &[String],
    ngram_len: usize,
    min_substr_chars: usize,
    anchor_len: usize,
    eval_content_ngrams: &mut HashSet<Vec<String>>,
    eval_masked_segments: &mut Vec<Vec<char>>,
    anchors: &mut HashMap<Vec<char>, Vec<(usize, usize)>>,
) {
    if ngram_len > 0 && run.len() >= ngram_len {
        for win in run.windows(ngram_len) {
            eval_content_ngrams.insert(win.to_vec());
        }
    }
    if min_substr_chars == 0 || anchor_len == 0 {
        return;
    }
    let seg_chars: Vec<char> = run.join(" ").chars().collect();
    if seg_chars.len() < min_substr_chars {
        return;
    }
    let seg_idx = eval_masked_segments.len();
    let mut pos = 0;
    while pos + anchor_len <= seg_chars.len() {
        anchors
            .entry(seg_chars[pos..pos + anchor_len].to_vec())
            .or_default()
            .push((seg_idx, pos));
        pos += anchor_len;
    }
    eval_masked_segments.push(seg_chars);
}
