//! FND-20261224-core-bpe-train-full-recount-per-merge: `BpeTokenizer::train` recounted
//! every pair of the whole corpus for each merge. It now keeps the counts up to date and
//! visits only the words that hold the merged pair. These tests compare it with a plain
//! recount kept here, and with the old code kept verbatim.

use super::*;
use std::collections::HashMap;

fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn corpus(state: &mut u32, docs: usize, max_len: u32, letters: u32) -> Vec<String> {
    (0..docs)
        .map(|_| {
            let len = xorshift(state) % (max_len + 1);
            (0..len)
                .map(|_| char::from(b'a' + (xorshift(state) % letters) as u8))
                .collect()
        })
        .collect()
}

/// The vocabulary before any merge: the default special tokens, then the 256 byte-chars.
fn seed_vocab() -> (HashMap<String, u32>, Vec<String>) {
    let (byte_enc, _) = crate::text::bpe::bytes_to_unicode();
    let mut vocab = HashMap::new();
    let mut by_id = Vec::new();
    let special = SpecialTokens::default();
    let mut names = vec![special.unk.clone()];
    names.extend(special.bos.clone());
    names.extend(special.eos.clone());
    names.extend(special.pad.clone());
    for byte in 0u8..=255 {
        names.push(byte_enc.get(&byte).copied().unwrap_or('?').to_string());
    }
    for name in names {
        if !vocab.contains_key(&name) {
            vocab.insert(name.clone(), by_id.len() as u32);
            by_id.push(name);
        }
    }
    (vocab, by_id)
}

/// Recount every pair before every merge; take the largest count, the smaller
/// `(left_id, right_id)` on equal counts. Also says whether any step had a tie.
fn recount_reference(
    docs: &[&str],
    vocab_size: usize,
) -> (HashMap<String, u32>, Vec<(String, String)>, bool) {
    let (byte_enc, _) = crate::text::bpe::bytes_to_unicode();
    let (mut vocab, mut by_id) = seed_vocab();
    let mut words: Vec<Vec<String>> = docs
        .iter()
        .filter(|d| !d.is_empty())
        .map(|d| {
            d.bytes()
                .map(|b| byte_enc.get(&b).copied().unwrap_or('?').to_string())
                .collect()
        })
        .collect();
    let mut merges = Vec::new();
    let mut tie = false;
    while vocab.len() < vocab_size {
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
        for w in &words {
            for p in w.windows(2) {
                *counts.entry((vocab[&p[0]], vocab[&p[1]])).or_insert(0) += 1;
            }
        }
        let Some(max) = counts.values().copied().max() else {
            break;
        };
        let best: Vec<(u32, u32)> = counts
            .iter()
            .filter(|(_, c)| **c == max)
            .map(|(p, _)| *p)
            .collect();
        tie |= best.len() > 1;
        let (a, b) = best
            .into_iter()
            .min()
            .expect("one pair has the largest count");
        let (left, right) = (by_id[a as usize].clone(), by_id[b as usize].clone());
        let merged = format!("{left}{right}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged.clone(), by_id.len() as u32);
            by_id.push(merged.clone());
        }
        for w in &mut words {
            let mut i = 0;
            while i + 1 < w.len() {
                if w[i] == left && w[i + 1] == right {
                    w[i] = merged.clone();
                    w.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
        merges.push((left, right));
    }
    (vocab, merges, tie)
}

/// The merge loop of the old `train_with_special_tokens`, verbatim (vocabulary seeded
/// as there). Its pick among equal counts follows `HashMap` order, so it is compared
/// only on runs without ties.
fn old_merge_loop(
    docs: &[&str],
    vocab_size: usize,
) -> (HashMap<String, u32>, Vec<(String, String)>) {
    let (byte_enc, _) = crate::text::bpe::bytes_to_unicode();
    let (mut vocab, by_id) = seed_vocab();
    let mut next_id = by_id.len() as u32;
    let mut word_splits: HashMap<usize, (usize, Vec<String>)> = HashMap::new();
    for (i, doc) in docs.iter().enumerate() {
        let chars: Vec<String> = doc
            .bytes()
            .map(|b| byte_enc.get(&b).copied().unwrap_or('?').to_string())
            .collect();
        if !chars.is_empty() {
            word_splits.insert(i, (1, chars));
        }
    }
    let mut merges: Vec<(String, String)> = Vec::new();
    while vocab.len() < vocab_size {
        let mut pair_freqs: HashMap<(String, String), usize> = HashMap::new();
        for (freq, splits) in word_splits.values() {
            if splits.len() < 2 {
                continue;
            }
            for window in splits.windows(2) {
                let pair = (window[0].clone(), window[1].clone());
                *pair_freqs.entry(pair).or_insert(0) += freq;
            }
        }
        let best_pair = pair_freqs
            .iter()
            .max_by_key(|(_, freq)| *freq)
            .map(|(pair, _)| pair.clone());
        let Some((left, right)) = best_pair else {
            break;
        };
        let merged = format!("{left}{right}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged.clone(), next_id);
            next_id += 1;
        }
        merges.push((left.clone(), right.clone()));
        for (_, splits) in word_splits.values_mut() {
            let mut i = 0;
            while i < splits.len().saturating_sub(1) {
                if splits[i] == left && splits[i + 1] == right {
                    merged.clone_into(&mut splits[i]);
                    splits.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
    }
    (vocab, merges)
}

#[test]
fn bpe_training_matches_a_full_recount_per_merge() {
    let mut state = 0xB0E1_2024u32;
    let mut untied = 0;
    for round in 0..240 {
        let letters = [1, 2, 3, 5, 26][round % 5];
        let docs = corpus(
            &mut state,
            1 + round % 9,
            3 + (round % 4) as u32 * 6,
            letters,
        );
        let mut docs: Vec<&str> = docs.iter().map(String::as_str).collect();
        if round % 7 == 0 {
            docs.push("");
            docs.push(docs[0]);
        }
        let vocab_size = 260 + round % 50;
        let tok = BpeTokenizer::train(&docs, vocab_size).expect("train");
        let (vocab, merges, tie) = recount_reference(&docs, vocab_size);
        assert_eq!(tok.merges, merges, "round {round}: {docs:?}");
        assert_eq!(tok.vocab, vocab, "round {round}: {docs:?}");
        if !tie {
            untied += 1;
            let (old_vocab, old_merges) = old_merge_loop(&docs, vocab_size);
            assert_eq!(tok.merges, old_merges, "round {round}, old code: {docs:?}");
            assert_eq!(tok.vocab, old_vocab, "round {round}, old code: {docs:?}");
        }
        for doc in &docs {
            let ids = tok.encode(doc).expect("encode");
            assert_eq!(tok.decode(&ids).expect("decode"), *doc, "round {round}");
        }
    }
    assert!(
        untied > 20,
        "only {untied} runs without ties met the old code"
    );
}
