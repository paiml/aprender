//! The byte-level BPE merge sweep of [`super::tokenizer::bpe_encode`].
//!
//! The rules are applied in rank order, each to every place it matches, leftmost first. Most of
//! a 150k-rule table never matches a given text, so walking the whole symbol list for every rule
//! costs rules x symbols. Here the pairs the text really holds are indexed, and a rule whose pair
//! is absent costs one table probe.

use std::collections::HashMap;
use std::ops::Range;

/// Slots of [`MergeSweep::seen`].
const SEEN_SLOTS: usize = 1 << 16;

/// One symbol: a span of the glyph text, linked to its neighbours in the same segment.
/// A symbol merged into its left neighbour keeps an empty span, which no rule matches.
#[derive(Debug, Clone, Copy)]
struct Symbol {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct MergeSweep<'t> {
    glyphs: &'t str,
    symbols: Vec<Symbol>,
    /// Left symbols by pair text. An entry goes stale when either side merges with another
    /// neighbour, so [`Self::apply_rule`] checks each one before it uses it.
    pairs: HashMap<(&'t str, &'t str), Vec<usize>>,
    /// Whether some pair with this fingerprint was ever indexed. It answers "no" for most rules
    /// without hashing them.
    seen: Vec<bool>,
}

/// Apply `merges` in order to each of `segments` (byte ranges of `glyphs`, one glyph per input
/// byte) and return every segment's tokens. No token crosses a segment boundary.
pub(super) fn merge_segments<'t>(
    glyphs: &'t str,
    segments: &[Range<usize>],
    merges: &'t [(String, String)],
) -> Vec<Vec<&'t str>> {
    if merges.is_empty() {
        // Nothing merges: every glyph stays a token, and no pair needs an index.
        let glyph_tokens = |segment: &Range<usize>| {
            let text = &glyphs[segment.clone()];
            text.char_indices()
                .map(|(at, glyph)| &text[at..at + glyph.len_utf8()])
                .collect()
        };
        return segments.iter().map(glyph_tokens).collect();
    }
    let mut sweep = MergeSweep {
        glyphs,
        symbols: Vec::with_capacity(glyphs.len()),
        pairs: HashMap::new(),
        seen: vec![false; SEEN_SLOTS],
    };
    let firsts: Vec<Option<usize>> = segments
        .iter()
        .map(|segment| sweep.push_segment(segment.clone()))
        .collect();
    if !sweep.pairs.is_empty() {
        for (first, second) in merges {
            sweep.apply_rule(first, second);
        }
    }
    firsts.into_iter().map(|at| sweep.tokens_from(at)).collect()
}

/// A cheap fingerprint of a pair. Equal pairs have equal fingerprints.
#[inline]
fn fingerprint(left: &str, right: &str) -> usize {
    let ends = |s: &str| {
        let b = s.as_bytes();
        let first = b.first().copied().unwrap_or(0);
        let last = b.last().copied().unwrap_or(0);
        u64::from(first) | u64::from(last) << 8 | (b.len() as u64 & 0xFF) << 16
    };
    let mixed = (ends(left) | ends(right) << 24).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed >> 48) as usize % SEEN_SLOTS
}

impl<'t> MergeSweep<'t> {
    fn text(&self, symbol: usize) -> &'t str {
        let s = self.symbols[symbol];
        &self.glyphs[s.start..s.end]
    }

    /// Add one symbol per glyph of `segment`; returns the first one.
    fn push_segment(&mut self, segment: Range<usize>) -> Option<usize> {
        let base = self.symbols.len();
        let glyphs = &self.glyphs[segment.clone()];
        for (offset, glyph) in glyphs.char_indices() {
            let start = segment.start + offset;
            let at = self.symbols.len();
            let prev = (at > base).then(|| at - 1);
            self.symbols.push(Symbol {
                start,
                end: start + glyph.len_utf8(),
                prev,
                next: None,
            });
            if let Some(prev) = prev {
                self.symbols[prev].next = Some(at);
                self.index_pair(prev, at);
            }
        }
        (self.symbols.len() > base).then_some(base)
    }

    fn index_pair(&mut self, left: usize, right: usize) {
        let pair = (self.text(left), self.text(right));
        self.seen[fingerprint(pair.0, pair.1)] = true;
        self.pairs.entry(pair).or_default().push(left);
    }

    /// Merge every current occurrence of one rule's pair, leftmost first, so that `a a a` under
    /// the rule `a a` gives `aa a`. The pairs a merge creates hold the longer merged text, so
    /// they never belong to the rule being applied; if an earlier rule named them it has had its
    /// turn, and only a later rule can still take them.
    fn apply_rule(&mut self, first: &'t str, second: &'t str) {
        if !self.seen[fingerprint(first, second)] {
            return;
        }
        let Some(mut lefts) = self.pairs.remove(&(first, second)) else {
            return;
        };
        // Pairs are nearly always indexed in text order; the sort makes leftmost-first certain.
        lefts.sort_unstable();
        for left in lefts {
            let Some(right) = self.symbols[left].next else {
                continue;
            };
            if self.text(left) == first && self.text(right) == second {
                self.merge(left, right);
            }
        }
    }

    fn merge(&mut self, left: usize, right: usize) {
        let Symbol { end, next, .. } = self.symbols[right];
        self.symbols[right].start = end;
        self.symbols[left].end = end;
        self.symbols[left].next = next;
        if let Some(next) = next {
            self.symbols[next].prev = Some(left);
            self.index_pair(left, next);
        }
        if let Some(prev) = self.symbols[left].prev {
            self.index_pair(prev, left);
        }
    }

    fn tokens_from(&self, first: Option<usize>) -> Vec<&'t str> {
        std::iter::successors(first, |&at| self.symbols[at].next)
            .map(|at| self.text(at))
            .collect()
    }
}

#[cfg(test)]
#[path = "bpe_merge_sweep_tests.rs"]
mod tests;
