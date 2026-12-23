use crate::text::tokenize::WordPieceTokenizer;

fn sorted_vocab_entries(tok: &WordPieceTokenizer) -> Vec<(u32, String)> {
    let mut entries: Vec<(u32, String)> =
        tok.vocab().iter().map(|(k, &v)| (v, k.clone())).collect();
    entries.sort();
    entries
}

#[test]
fn wordpiece_train_is_deterministic_across_runs_with_many_words_and_ties() {
    let corpus = [
        "ab cd ef gh ij kl mn op",
        "qr st uv wx yz alpha beta gamma",
        "delta epsilon zeta eta theta iota",
    ];
    let first = WordPieceTokenizer::train(&corpus, 80).expect("train wordpiece");
    let first_vocab = sorted_vocab_entries(&first);

    for run in 0..12 {
        let next = WordPieceTokenizer::train(&corpus, 80).expect("train wordpiece");
        assert_eq!(
            sorted_vocab_entries(&next),
            first_vocab,
            "WordPiece vocab and token IDs differed on run {run}"
        );
    }
}

#[test]
fn wordpiece_train_breaks_score_ties_lexicographically() {
    // Disjoint two-letter words all have identical WordPiece score 1/(1*1) = 1.0.
    // Base vocab: 5 specials + 16 chars/continuations = 21 tokens.
    // Requesting 22 allows exactly one merge; lexicographically smallest ("a", "##b") -> "ab" must win.
    let corpus = ["zy", "xw", "vu", "ts", "rq", "po", "nm", "ab"];
    for run in 0..12 {
        let tok = WordPieceTokenizer::train(&corpus, 22).expect("train wordpiece");
        assert!(
            tok.vocab().contains_key("ab"),
            "lexicographically smallest tied pair 'ab' must be merged first on run {run}"
        );
        assert_eq!(tok.vocab_size(), 22);
    }
}
