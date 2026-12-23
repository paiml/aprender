use crate::text::tokenize::UnigramTokenizer;

fn sorted_vocab_entries(tok: &UnigramTokenizer) -> Vec<(u32, String)> {
    let mut entries: Vec<(u32, String)> =
        tok.vocab_ids().into_iter().map(|(k, v)| (v, k)).collect();
    entries.sort();
    entries
}

#[test]
fn unigram_train_is_deterministic_across_runs_with_tied_counts() {
    let corpus = [
        "ab cd ef gh ij kl mn op",
        "qr st uv wx yz 01 23 45",
        "67 89 alpha beta gamma delta",
    ];
    let first = UnigramTokenizer::train(&corpus, 20).expect("train unigram");
    let first_vocab = sorted_vocab_entries(&first);

    for run in 0..12 {
        let next = UnigramTokenizer::train(&corpus, 20).expect("train unigram");
        assert_eq!(
            sorted_vocab_entries(&next),
            first_vocab,
            "Unigram vocab differed on run {run}"
        );
    }
}

#[test]
fn unigram_special_tokens_survive_truncation_without_exceeding_vocab_size() {
    // 16 distinct n-grams ("a" .. "a"^16) each occur > 1_000_000 times, outnumbering
    // the 1_000_000 seed weight of <unk>, <s>, </s>, and ▁.
    let doc = "a".repeat(10_010);
    let corpus = vec![doc.as_str(); 101];

    let tok = UnigramTokenizer::train(&corpus, 10).expect("train unigram");
    assert!(
        tok.vocab_size() <= 10,
        "Unigram vocab_size {} exceeded requested limit 10",
        tok.vocab_size()
    );

    let ids = tok.vocab_ids();
    for special in ["<unk>", "<s>", "</s>", "▁"] {
        assert!(
            ids.contains_key(special),
            "reserved token '{special}' must survive truncation"
        );
    }
}

#[test]
fn unigram_viterbi_preserves_exact_neg_infinity_reachability_check() {
    use std::collections::HashMap;

    let mut vocab = HashMap::new();
    vocab.insert("<unk>".to_string(), (0u32, -10.0));
    vocab.insert("▁".to_string(), (1u32, f64::INFINITY));
    vocab.insert("a".to_string(), (2u32, -1.0));
    let tok = UnigramTokenizer::from_vocab(vocab);

    assert_eq!(tok.encode("a").expect("encode"), vec![1, 2]);
}
