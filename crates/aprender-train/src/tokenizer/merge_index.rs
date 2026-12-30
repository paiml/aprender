//! The merge rules of a [`BPETokenizer`](super::BPETokenizer), indexed by pair.
//!
//! The rules are defined to run in list order, each as one left-to-right pass over
//! the whole text. Doing that literally costs one pass per rule for every text, even
//! if no rule applies. Here a queue holds only the pairs that have a rule.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use super::traits::TokenId;

/// "No such rule", also the symbol of a position that was merged into its left
/// neighbour.
const NONE: u32 = u32::MAX;

#[derive(Debug, Clone)]
struct Rule {
    pair: (u32, u32),
    merged: u32,
    /// The next rule in the list for the same pair, or `NONE`.
    next_same_pair: u32,
}

/// Tokens are compared as strings by the rules, so every distinct string gets one
/// symbol, whether the vocabulary knows it or not. Symbols 0..=255 are the bytes.
#[derive(Debug, Clone)]
pub(super) struct MergeIndex {
    /// In list order; a rule's rank is its place here.
    rules: Vec<Rule>,
    first_rule: HashMap<(u32, u32), u32>,
    /// Vocabulary id of each symbol, if it has one.
    ids: Vec<Option<TokenId>>,
}

impl MergeIndex {
    pub(super) fn new(merges: &[(String, String)], vocab: &HashMap<String, TokenId>) -> Self {
        let mut symbols: HashMap<String, u32> = HashMap::with_capacity(256 + merges.len());
        let mut ids: Vec<Option<TokenId>> = Vec::with_capacity(256 + merges.len());
        let mut symbol = |token: &str| -> u32 {
            if let Some(&known) = symbols.get(token) {
                return known;
            }
            let new = ids.len() as u32;
            symbols.insert(token.to_string(), new);
            ids.push(vocab.get(token).copied());
            new
        };

        for byte in 0..=255u8 {
            symbol(&format!("{byte:02x}"));
        }
        let mut rules: Vec<Rule> = merges
            .iter()
            .map(|(a, b)| Rule {
                pair: (symbol(a), symbol(b)),
                merged: symbol(&format!("{a}{b}")),
                next_same_pair: NONE,
            })
            .collect();

        // From the last rule to the first, so the map ends up with the first one.
        let mut first_rule = HashMap::with_capacity(rules.len());
        for (rank, rule) in rules.iter_mut().enumerate().rev() {
            rule.next_same_pair = first_rule.insert(rule.pair, rank as u32).unwrap_or(NONE);
        }
        Self { rules, first_rule, ids }
    }

    /// Rank of the first rule for `pair` that comes after `rank` in the list.
    fn rule_after(&self, pair: (u32, u32), rank: u32) -> Option<u32> {
        let mut found = *self.first_rule.get(&pair)?;
        while found <= rank {
            found = self.rules[found as usize].next_same_pair;
        }
        (found != NONE).then_some(found)
    }

    /// Token ids of `text` after all merges; `unk` for a token not in the vocabulary.
    pub(super) fn encode(&self, text: &[u8], unk: TokenId) -> Vec<TokenId> {
        let len = text.len();
        let mut symbols: Vec<u32> = text.iter().map(|&b| u32::from(b)).collect();
        // Links between the positions that are still in use; `len` ends the list.
        let mut next: Vec<usize> = (1..=len).collect();
        let mut prev: Vec<Option<usize>> = (0..len).map(|i| i.checked_sub(1)).collect();

        // Lowest rank first and then leftmost: the order of the passes.
        let mut queue: BinaryHeap<Reverse<(u32, usize)>> = symbols
            .windows(2)
            .enumerate()
            .filter_map(|(at, w)| Some(Reverse((*self.first_rule.get(&(w[0], w[1]))?, at))))
            .collect();

        while let Some(Reverse((rank, left))) = queue.pop() {
            let rule = &self.rules[rank as usize];
            let right = next[left];
            // A neighbour may have been merged since this pair was queued.
            if right == len || (symbols[left], symbols[right]) != rule.pair {
                continue;
            }
            symbols[left] = rule.merged;
            symbols[right] = NONE;
            let after = next[right];
            next[left] = after;

            // The passes up to `rank` are over: a new pair waits for a later rule.
            let mut queue_pair = |at: usize, pair: (u32, u32)| {
                if let Some(later) = self.rule_after(pair, rank) {
                    queue.push(Reverse((later, at)));
                }
            };
            if after < len {
                prev[after] = Some(left);
                queue_pair(left, (rule.merged, symbols[after]));
            }
            if let Some(before) = prev[left] {
                queue_pair(before, (symbols[before], rule.merged));
            }
        }

        symbols
            .iter()
            .filter(|&&s| s != NONE)
            .map(|&s| self.ids[s as usize].unwrap_or(unk))
            .collect()
    }
}
