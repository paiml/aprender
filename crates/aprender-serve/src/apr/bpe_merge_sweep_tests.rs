//! `bpe_encode` against the plain sweep it replaced: every rule over every symbol.

use crate::apr::tokenizer::{bpe_encode, byte_to_bpe_char, split_by_special_tokens, TextSegment};
use std::collections::HashMap;

type Rules = Vec<(String, String)>;

/// The definition: apply each rule to the whole token list until it no longer matches.
fn reference_encode(
    text: &str,
    vocab: &HashMap<String, u32>,
    merges: &[(String, String)],
    special: &HashMap<String, u32>,
) -> Vec<u32> {
    let mut ids = Vec::new();
    for segment in split_by_special_tokens(text, special) {
        match segment {
            TextSegment::Special(id) => ids.push(id),
            TextSegment::Regular(s) => {
                let mut tokens: Vec<String> = s.bytes().map(byte_to_bpe_char).collect();
                for (first, second) in merges {
                    while reference_merge(&mut tokens, first, second) {}
                }
                ids.extend(tokens.iter().filter_map(|t| vocab.get(t).copied()));
            },
        }
    }
    ids
}

fn reference_merge(tokens: &mut Vec<String>, first: &str, second: &str) -> bool {
    let mut found = false;
    let mut i = 0;
    while i + 1 < tokens.len() {
        if tokens[i] == first && tokens[i + 1] == second {
            tokens[i] = format!("{first}{second}");
            tokens.remove(i + 1);
            found = true;
        }
        i += 1;
    }
    found
}

/// Deterministic pseudo-random draws (an LCG, high bits only).
struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }

    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        let i = self.below(xs.len());
        &xs[i]
    }

    fn text(&mut self, alphabet: &[&str], len: usize) -> String {
        (0..len).map(|_| *self.pick(alphabet)).collect()
    }
}

/// Rules over tokens built from `alphabet`'s glyphs. The order is random, so a pair can form
/// after its rule had its turn; some rules repeat, and some have an empty side.
fn rules(d: &mut Draw, alphabet: &[&str], n: usize) -> (Rules, Vec<String>) {
    let mut tokens: Vec<String> = alphabet
        .iter()
        .flat_map(|s| s.bytes())
        .map(byte_to_bpe_char)
        .collect();
    let mut merges: Rules = Vec::new();
    while merges.len() < n {
        match d.below(12) {
            0 if !merges.is_empty() => {
                let again = d.pick(&merges).clone();
                merges.push(again);
            },
            1 => merges.push((String::new(), d.pick(&tokens).clone())),
            2 => merges.push((d.pick(&tokens).clone(), String::new())),
            _ => {
                let (a, b) = (d.pick(&tokens).clone(), d.pick(&tokens).clone());
                if a.len() + b.len() < 40 {
                    tokens.push(format!("{a}{b}"));
                    merges.push((a, b));
                }
            },
        }
    }
    for i in (1..merges.len()).rev() {
        if d.below(3) == 0 {
            let j = d.below(i + 1);
            merges.swap(i, j);
        }
    }
    (merges, tokens)
}

#[test]
fn bpe_encode_matches_the_plain_sweep_over_random_rules() {
    let alphabets: [&[&str]; 4] = [
        &["a"],
        &["a", "b"],
        &["a", "b", "c", " ", "\n"],
        &["a", "é", "中", "🙂", " ", "\u{0}", "\u{AD}"],
    ];
    let mut d = Draw(7);
    let mut merged_something = 0usize;
    for round in 0..1200 {
        let alphabet = alphabets[round % alphabets.len()];
        let rule_count = d.below(60);
        let (merges, tokens) = rules(&mut d, alphabet, rule_count);
        // One token in eight is missing from the vocabulary; the encoder must drop it.
        let mut vocab = HashMap::new();
        for t in &tokens {
            if d.below(8) != 0 {
                let id = vocab.len() as u32;
                vocab.entry(t.clone()).or_insert(id);
            }
        }
        let special: HashMap<String, u32> = match d.below(3) {
            0 => HashMap::new(),
            _ => [("<|s|>".to_string(), 900_000), ("ab".to_string(), 900_001)].into(),
        };
        for len in [0, 1, 2, 3, 5, 17, 64] {
            let mut text = d.text(alphabet, len);
            if d.below(2) == 0 {
                text = format!("<|s|>{text}<|s|><|s|>{}", d.text(alphabet, len / 2));
            }
            let want = reference_encode(&text, &vocab, &merges, &special);
            merged_something += usize::from(want.len() < text.len() / 2);
            assert_eq!(
                bpe_encode(&text, &vocab, &merges, &special),
                want,
                "text {text:?}, rules {merges:?}"
            );
        }
    }
    assert!(merged_something > 1000, "the rules must really merge");
}

#[test]
fn an_empty_rule_table_gives_one_token_per_byte() {
    let alphabet = ["a", "b", " ", "é", "中", "🙂", "\u{0}", "<|s|>"];
    let special: HashMap<String, u32> = [("<|s|>".to_string(), 900_000)].into();
    // The glyphs of `b` and of 0xB8 are missing from the vocabulary.
    let vocab: HashMap<String, u32> = (0..=255u8)
        .filter(|byte| ![b'b', 0xB8].contains(byte))
        .map(|byte| (byte_to_bpe_char(byte), u32::from(byte)))
        .collect();
    let mut d = Draw(11);
    for len in 0..200 {
        let text = d.text(&alphabet, len);
        let want = reference_encode(&text, &vocab, &[], &special);
        assert_eq!(bpe_encode(&text, &vocab, &[], &special), want, "{text:?}");
    }
}

fn encode_glyphs(text: &str, merges: &[(&str, &str)]) -> Vec<u32> {
    let merges: Rules = merges
        .iter()
        .map(|&(a, b)| (a.to_string(), b.to_string()))
        .collect();
    let vocab: HashMap<String, u32> = ["a", "aa", "aaa", "b", "ab", "aab", "c", "abc"]
        .iter()
        .enumerate()
        .map(|(id, t)| ((*t).to_string(), id as u32))
        .collect();
    let ids = bpe_encode(text, &vocab, &merges, &HashMap::new());
    assert_eq!(
        ids,
        reference_encode(text, &vocab, &merges, &HashMap::new())
    );
    ids
}

#[test]
fn overlapping_occurrences_merge_leftmost_first() {
    assert_eq!(encode_glyphs("aaa", &[("a", "a")]), [1, 0]);
    assert_eq!(encode_glyphs("aaaaa", &[("a", "a")]), [1, 1, 0]);
    // The second rule then takes the pair the first one left behind.
    assert_eq!(encode_glyphs("aaa", &[("a", "a"), ("aa", "a")]), [2]);
}

#[test]
fn a_rule_that_had_its_turn_does_not_apply_to_a_later_pair() {
    // `ab c` exists only after the second rule, when the first is over ...
    assert_eq!(encode_glyphs("abc", &[("ab", "c"), ("a", "b")]), [4, 6]);
    // ... unless the same rule is listed again.
    assert_eq!(
        encode_glyphs("abc", &[("ab", "c"), ("a", "b"), ("ab", "c")]),
        [7]
    );
}

#[test]
fn no_token_crosses_a_special_token() {
    let vocab: HashMap<String, u32> = [("a".to_string(), 0), ("aa".to_string(), 1)].into();
    let special: HashMap<String, u32> = [("<|x|>".to_string(), 9)].into();
    let merges = vec![("a".to_string(), "a".to_string())];
    assert_eq!(
        bpe_encode("a<|x|>aa<|x|>a", &vocab, &merges, &special),
        [0, 9, 1, 9, 0]
    );
}

/// The case table that Lean checks too, at the end of `Theorems/Tokenization/MergeSweep.lean`.
#[test]
fn bpe_encode_gives_the_proved_cases() {
    let table = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../aprender-contracts-staging/lean/",
        "ProvableContracts/Theorems/Tokenization/MergeSweep.lean"
    );
    let text = std::fs::read_to_string(table).expect("case table");
    let mut seen = 0;
    for line in text.lines().filter(|l| l.starts_with("  ([")) {
        // Strings in order: two for each rule, then the text, then its tokens.
        let strings: Vec<&str> = line.split('"').skip(1).step_by(2).collect();
        let rule_count = line.matches('(').count() - 1;
        let merges: Vec<(String, String)> = strings[..2 * rule_count]
            .chunks(2)
            .map(|pair| (pair[0].to_string(), pair[1].to_string()))
            .collect();
        let tokens = &strings[2 * rule_count + 1..];
        let mut vocab = HashMap::new();
        for token in tokens {
            let next = vocab.len() as u32;
            vocab.entry((*token).to_string()).or_insert(next);
        }
        let want: Vec<u32> = tokens.iter().map(|t| vocab[*t]).collect();
        let ids = bpe_encode(strings[2 * rule_count], &vocab, &merges, &HashMap::new());
        assert_eq!(ids, want, "{line}");
        seen += 1;
    }
    assert_eq!(seen, 8, "not every case was read");
}
