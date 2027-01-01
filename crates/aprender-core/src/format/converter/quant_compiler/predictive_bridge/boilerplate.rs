//! Text normalization, DF-based boilerplate extraction, unmasked run splitting,
//! and lossless anchor expansion helpers for the Law #14 zero-leak scanner.

use std::collections::{HashMap, HashSet};

pub(super) fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_lowercase).collect()
}

pub(super) fn collect_boilerplate_ngrams(
    tokenized_eval: &[Vec<String>],
    boilerplate_k: usize,
    boilerplate_min_df: usize,
) -> HashSet<Vec<String>> {
    if boilerplate_k == 0 || boilerplate_min_df == 0 || tokenized_eval.len() < boilerplate_min_df {
        return HashSet::new();
    }
    let mut df_counts: HashMap<Vec<String>, usize> = HashMap::new();
    for toks in tokenized_eval {
        if toks.len() < boilerplate_k {
            continue;
        }
        let mut seen: HashSet<&[String]> = HashSet::new();
        for win in toks.windows(boilerplate_k) {
            if seen.insert(win) {
                *df_counts.entry(win.to_vec()).or_insert(0) += 1;
            }
        }
    }
    df_counts
        .into_iter()
        .filter(|(_, df)| *df >= boilerplate_min_df)
        .map(|(gram, _)| gram)
        .collect()
}

pub(super) fn split_unmasked_runs(
    tokens: &[String],
    boilerplate: &HashSet<Vec<String>>,
    k: usize,
) -> Vec<Vec<String>> {
    let n = tokens.len();
    if n == 0 {
        return Vec::new();
    }
    let mut masked = vec![false; n];
    if k > 0 && !boilerplate.is_empty() && n >= k {
        for i in 0..=(n - k) {
            if boilerplate.contains(&tokens[i..i + k]) {
                masked[i..i + k].fill(true);
            }
        }
    }
    let mut runs = Vec::new();
    let mut cur = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if masked[idx] {
            if !cur.is_empty() {
                runs.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(tok.clone());
        }
    }
    if !cur.is_empty() {
        runs.push(cur);
    }
    runs
}

pub(super) fn common_match_len(
    cand: &[char],
    tpos: usize,
    vtxt: &[char],
    vpos: usize,
    anchor_len: usize,
) -> usize {
    let mut left = 0usize;
    let max_left = tpos.min(vpos);
    while left < max_left && cand[tpos - left - 1] == vtxt[vpos - left - 1] {
        left += 1;
    }
    let mut right = anchor_len;
    let max_right = (cand.len() - tpos).min(vtxt.len() - vpos);
    while right < max_right && cand[tpos + right] == vtxt[vpos + right] {
        right += 1;
    }
    left + right
}
