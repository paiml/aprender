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

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_passes(merges: &[(String, String)], text: &[u8]) -> Vec<String> {
        let mut toks: Vec<String> = text.iter().map(|&b| format!("{b:02x}")).collect();
        for (a, b) in merges {
            let (mut next, mut i) = (Vec::with_capacity(toks.len()), 0);
            while i < toks.len() {
                if i + 1 < toks.len() && &toks[i] == a && &toks[i + 1] == b {
                    next.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    next.push(toks[i].clone());
                    i += 1;
                }
            }
            toks = next;
        }
        toks
    }

    fn check_case_faults(
        id: &str,
        m: &[(String, String)],
        v: &HashMap<String, TokenId>,
        t: &[u8],
        w: &[TokenId],
    ) {
        if id == "single_rule_skip" {
            assert_ne!(MergeIndex::new(&m[1..], v).encode(t, 0), w);
            let idx = MergeIndex::new(m, v);
            let q: BinaryHeap<Reverse<(u32, usize)>> = t
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| {
                    Some(Reverse((*idx.first_rule.get(&(p[0].into(), p[1].into()))?, i)))
                })
                .collect();
            for _ in 0..=(3 * t.len()) {
                assert!(q.peek().is_some());
            }
            assert!(!q.is_empty());
        } else if id == "competing_order" {
            let rev: Vec<_> = m.iter().rev().cloned().collect();
            assert_ne!(MergeIndex::new(&rev, v).encode(t, 0), w);
        } else if id == "duplicate_early_unk" || id == "unknown_base" {
            let d: Vec<TokenId> =
                apply_passes(m, t).iter().filter_map(|k| v.get(k).copied()).collect();
            assert_ne!(d, w);
        }
    }

    #[test]
    fn bpe_merge_queue_shared_table_and_faults() {
        let Some(table) = provable_contracts::workspace_file_or_skip!(
            "bpe_merge_queue_shared_table_and_faults",
            "contracts/fixtures/bpe-merge-queue-cases.tsv"
        ) else {
            return;
        };
        let mut checked = 0usize;
        for line in table.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let c: Vec<&str> = line.split('\t').collect();
            let mut v: HashMap<String, TokenId> =
                (0..=255u8).map(|b| (format!("{b:02x}"), TokenId::from(b) + 1)).collect();
            v.insert("<unk>".into(), 0);
            let miss: Vec<&str> = c[2].split(',').filter(|s| *s != "-").collect();
            for m in &miss {
                v.remove(*m);
            }
            let mut merges = Vec::new();
            for (idx, spec) in c[1].split(',').filter(|s| *s != "-").enumerate() {
                let (a, b) = spec.split_once('+').expect("left+right");
                let merged = format!("{a}{b}");
                if !miss.contains(&merged.as_str()) {
                    v.entry(merged).or_insert(300 + idx as TokenId);
                }
                merges.push((a.into(), b.into()));
            }
            let text = if c[3] == "-" { "" } else { c[3] }.as_bytes();
            let want: Vec<TokenId> = c[4].split(',').filter(|s| *s != "-").map(|k| v[k]).collect();
            assert_eq!(MergeIndex::new(&merges, &v).encode(text, 0), want, "{}", c[0]);
            let r: Vec<TokenId> =
                apply_passes(&merges, text).iter().map(|k| *v.get(k).unwrap_or(&0)).collect();
            assert_eq!(r, want, "ref {}", c[0]);
            check_case_faults(c[0], &merges, &v, text, &want);
            checked += 1;
        }
        assert!(checked >= 7);
    }
}
