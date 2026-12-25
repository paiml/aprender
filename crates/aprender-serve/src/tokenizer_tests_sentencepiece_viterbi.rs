//! Additional tokenizer tests for SentencePiece, Vocabulary, and roundtrip
//!
//! Part 3 of tokenizer tests - focuses on:
//! - SentencePiece Viterbi edge cases
//! - Vocabulary edge cases
//! - BPE byte token edge cases
//! - Decode roundtrip edge cases

use super::*;

// =============================================================================
// SentencePiece Viterbi Edge Cases
// =============================================================================

#[test]
fn test_sentencepiece_viterbi_all_unknown() {
    // When all characters are unknown, viterbi should still complete
    let vocab = vec![("<unk>".to_string(), 0.0)];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    // "xyz" - all unknown
    let encoded = tokenizer.encode("xyz");
    assert_eq!(encoded.len(), 3); // One token per character
    assert!(encoded.iter().all(|&id| id == 0)); // All <unk>
}

#[test]
fn test_sentencepiece_viterbi_partial_match() {
    // Some chars match, some don't
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -1.0),
        ("c".to_string(), -1.0),
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    // "abc" - a and c match, b doesn't
    let encoded = tokenizer.encode("abc");
    assert_eq!(encoded.len(), 3);
    assert_eq!(encoded[0], 1); // a
    assert_eq!(encoded[1], 0); // b -> <unk>
    assert_eq!(encoded[2], 2); // c
}

#[test]
fn test_sentencepiece_viterbi_long_unknown_sequence() {
    // Long sequence of unknown characters
    let vocab = vec![("<unk>".to_string(), 0.0), ("x".to_string(), -1.0)];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    // "xaaaax" - middle chars unknown
    let encoded = tokenizer.encode("xaaaax");
    assert_eq!(encoded.len(), 6);
    assert_eq!(encoded[0], 1); // x
    assert_eq!(encoded[5], 1); // x
    assert!(encoded[1..5].iter().all(|&id| id == 0)); // aaaa -> <unk>
}

#[test]
fn test_sentencepiece_score_ordering() {
    // Test that scores correctly influence segmentation
    // "hello" has lower score than "hel" + "lo", so subwords should be chosen
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("hello".to_string(), -10.0), // Very low score
        ("hel".to_string(), -0.5),    // Higher score
        ("lo".to_string(), -0.5),     // Higher score
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    let encoded = tokenizer.encode("hello");
    // "hel" + "lo" = -1.0 > "hello" = -10.0
    assert_eq!(encoded, vec![2, 3]); // hel, lo
}

#[test]
fn test_sentencepiece_unicode_chars() {
    // Test with Unicode characters
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("\u{3053}".to_string(), -1.0),
        ("\u{3093}".to_string(), -1.0),
        ("\u{3053}\u{3093}".to_string(), -0.5),
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    let encoded = tokenizer.encode("\u{3053}\u{3093}");
    // Combined token has better score (-0.5) than separate chars (-2.0)
    assert_eq!(encoded, vec![3]); // kon
}

// =============================================================================
// Vocabulary Edge Cases
// =============================================================================

#[test]
fn test_vocabulary_large_id() {
    // Test vocabulary with many tokens (ensure u32 conversion works)
    let tokens: Vec<String> = (0..1000).map(|i| format!("token_{i}")).collect();
    let vocab = Vocabulary::from_tokens(tokens).expect("test");

    assert_eq!(vocab.size(), 1000);
    assert_eq!(vocab.get_id("token_999"), Some(999));
    assert_eq!(vocab.get_token(999), Some("token_999"));
}

#[test]
fn test_tokenizer_multiple_unknowns() {
    // Test encoding multiple consecutive unknown words
    let tokens = vec!["<unk>".to_string(), "a".to_string()];
    let vocab = Vocabulary::from_tokens(tokens).expect("test");
    let tokenizer = Tokenizer::new(vocab, "<unk>").expect("test");

    let encoded = tokenizer.encode("x y z a");
    assert_eq!(encoded, vec![0, 0, 0, 1]); // x, y, z -> <unk>, a
}

#[test]
fn test_tokenizer_whitespace_only() {
    // Test encoding whitespace-only string
    let tokens = vec!["<unk>".to_string()];
    let vocab = Vocabulary::from_tokens(tokens).expect("test");
    let tokenizer = Tokenizer::new(vocab, "<unk>").expect("test");

    let encoded = tokenizer.encode("   ");
    assert!(encoded.is_empty()); // split_whitespace returns empty for whitespace
}

// =============================================================================
// BPE Byte Token Edge Cases
// =============================================================================

#[test]
fn test_bpe_encode_byte_token_in_vocab() {
    // When character is not in vocab but its byte token is
    let vocab = vec![
        "<unk>".to_string(),
        "<0xC3>".to_string(), // First byte of U+00E9 (e with acute)
        "<0xA9>".to_string(), // Second byte of U+00E9
    ];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    // "e" with acute accent (e) = C3 A9 in UTF-8
    let encoded = tokenizer.encode("\u{00E9}");
    assert_eq!(encoded, vec![1, 2]); // <0xC3>, <0xA9>
}

#[test]
fn test_bpe_encode_mixed_known_unknown_bytes() {
    // Some byte tokens in vocab, some not
    let vocab = vec![
        "<unk>".to_string(),
        "<0xC3>".to_string(), // First byte of e
    ];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    // e = C3 A9, only C3 is in vocab
    let encoded = tokenizer.encode("\u{00E9}");
    assert_eq!(encoded, vec![1, 0]); // <0xC3>, <unk>
}

// =============================================================================
// Decode Roundtrip Edge Cases
// =============================================================================

#[test]
fn test_sentencepiece_roundtrip_with_unknown() {
    // Roundtrip with unknown characters
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("hello".to_string(), -1.0),
        ("x".to_string(), -1.0),
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    let encoded = tokenizer.encode("helloYworld");
    // hello, Y (unknown), w, o, r, l, d (all unknown)
    let decoded = tokenizer.decode(&encoded).expect("test");
    // Y, w, o, r, l, d become <unk> on encode, then <unk> on decode
    assert!(decoded.contains("hello"));
    assert!(decoded.contains("<unk>"));
}

#[test]
fn test_bpe_roundtrip_with_spaces() {
    // Roundtrip with GPT-2 space encoding
    let vocab = vec![
        "<unk>".to_string(),
        "\u{0120}hello".to_string(), // Ġhello
        "\u{0120}world".to_string(), // Ġworld
    ];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    let encoded = tokenizer.encode(" hello world");
    let decoded = tokenizer.decode(&encoded).expect("test");
    assert_eq!(decoded, " hello world");
}

#[test]
fn test_bpe_decode_consecutive_special_chars() {
    // Test decoding consecutive special whitespace characters
    let vocab = vec![
        "<unk>".to_string(),
        "\u{0120}".to_string(),         // Ġ = space
        "\u{0120}\u{0120}".to_string(), // ĠĠ = two spaces
        "\u{010A}".to_string(),         // Ċ = newline
        "\u{010A}\u{010A}".to_string(), // ĊĊ = two newlines
    ];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    let decoded = tokenizer.decode(&[2, 4]).expect("test");
    assert_eq!(decoded, "  \n\n"); // two spaces + two newlines
}

// =============================================================================
// Additional Edge Cases for Coverage
// =============================================================================

#[test]
fn test_bpe_encode_only_spaces() {
    // Test encoding text that becomes only Ġ tokens
    let vocab = vec!["<unk>".to_string(), "\u{0120}".to_string()]; // Ġ
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    let encoded = tokenizer.encode("   ");
    assert_eq!(encoded, vec![1, 1, 1]); // Three Ġ tokens
}

#[test]
fn test_bpe_encode_only_newlines() {
    // Test encoding text that becomes only Ċ tokens
    let vocab = vec!["<unk>".to_string(), "\u{010A}".to_string()]; // Ċ
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    let encoded = tokenizer.encode("\n\n\n");
    assert_eq!(encoded, vec![1, 1, 1]); // Three Ċ tokens
}

#[test]
fn test_sentencepiece_equal_scores() {
    // Test when multiple segmentations have equal scores
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("a".to_string(), -1.0),
        ("b".to_string(), -1.0),
        ("ab".to_string(), -2.0), // Same total score as a + b
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    // When scores are equal, the algorithm should still produce valid output
    let encoded = tokenizer.encode("ab");
    // Could be [3] (ab) or [1, 2] (a, b) - both valid
    assert!(!encoded.is_empty());
    let decoded = tokenizer.decode(&encoded).expect("test");
    assert_eq!(decoded, "ab");
}

#[test]
fn test_sentencepiece_negative_infinity_unreachable() {
    // Test that unreachable positions don't cause issues
    let vocab = vec![
        ("<unk>".to_string(), 0.0),
        ("ab".to_string(), -1.0), // Only matches "ab", not individual chars
    ];
    let tokenizer = SentencePieceTokenizer::new(vocab, "<unk>").expect("test");

    // "a" alone can't be matched by any token, should use unknown penalty
    let encoded = tokenizer.encode("a");
    assert_eq!(encoded.len(), 1);
    assert_eq!(encoded[0], 0); // <unk>
}

#[test]
fn test_bpe_very_long_token() {
    // Test with a token longer than typical
    let long_token = "a".repeat(30);
    let vocab = vec!["<unk>".to_string(), long_token.clone()];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    let encoded = tokenizer.encode(&long_token);
    assert_eq!(encoded, vec![1]); // Should match the full long token

    // Longer than 32 chars (max prefix check) should still work
    let very_long = "a".repeat(35);
    let encoded2 = tokenizer.encode(&very_long);
    // Should match 30-char token + 5 unknown 'a's
    assert_eq!(encoded2.len(), 6); // long_token + 5 <unk>
}

#[test]
fn test_vocabulary_special_chars_in_tokens() {
    // Test vocabulary with special characters
    let tokens = vec![
        "<unk>".to_string(),
        "hello\tworld".to_string(), // Tab in token
        "foo\nbar".to_string(),     // Newline in token
        "a b c".to_string(),        // Spaces in token
    ];
    let vocab = Vocabulary::from_tokens(tokens).expect("test");

    assert_eq!(vocab.get_id("hello\tworld"), Some(1));
    assert_eq!(vocab.get_id("foo\nbar"), Some(2));
    assert_eq!(vocab.get_id("a b c"), Some(3));
}

#[test]
fn test_bpe_decode_unk_token_skipped() {
    // Test that <unk> is skipped in decode
    let vocab = vec!["<unk>".to_string(), "hello".to_string()];
    let tokenizer = BPETokenizer::new(vocab, vec![], "<unk>").expect("test");

    // <unk> (0) should be skipped in decode
    let decoded = tokenizer.decode(&[0, 1, 0]).expect("test");
    assert_eq!(decoded, "hello"); // Only "hello", no <unk>
}

// =============================================================================
// Viterbi search window
// =============================================================================

/// The definition: every substring ending at `end` is a candidate, however long.
fn reference_viterbi_encode(tok: &SentencePieceTokenizer, text: &str) -> Vec<u32> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut best_score = vec![f32::NEG_INFINITY; n + 1];
    let mut best_token: Vec<Option<String>> = vec![None; n + 1];
    best_score[0] = 0.0;
    for end in 1..=n {
        for start in 0..end {
            let substr: String = chars[start..end].iter().collect();
            if let Some(&score) = tok.scores.get(&substr) {
                let new_score = best_score[start] + score;
                if new_score > best_score[end] {
                    best_score[end] = new_score;
                    best_token[end] = Some(substr);
                }
            }
        }
        if best_token[end].is_none() && best_score[end - 1] > f32::NEG_INFINITY {
            best_score[end] = best_score[end - 1] - 100.0;
            best_token[end] = Some(chars[end - 1].to_string());
        }
    }
    let (bounded_score, bounded_token) = tok.viterbi_forward(text, &chars);
    let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&bounded_score), bits(&best_score), "{text:?}");
    assert_eq!(bounded_token, best_token, "{text:?}");
    SentencePieceTokenizer::viterbi_backtrack(&chars, &best_token)
        .iter()
        .map(|t| tok.token_to_id.get(t).copied().unwrap_or(tok.unk_token_id))
        .collect()
}

#[test]
fn viterbi_window_matches_the_search_over_every_substring() {
    let mut state = 11u64;
    let mut below = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % n
    };
    let alphabet = ["a", "b", "\u{2581}", "é", "中", "🙂"];
    // Few distinct scores, so equal-scoring segmentations are common, plus the odd ones.
    let scores = [
        -1.0,
        -2.0,
        -3.0,
        -0.5,
        0.0,
        1.5,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    for round in 0..600 {
        let longest = 1 + round % 7;
        let usual = if round % 5 == 0 { scores.len() } else { 6 };
        let mut vocab = vec![("<unk>".to_string(), 0.0)];
        for _ in 0..below(40) {
            // Length 0 (an empty piece) and duplicates included.
            let piece: String = (0..below(longest + 1)).map(|_| alphabet[below(6)]).collect();
            vocab.push((piece, scores[below(usual)]));
        }
        let tok = SentencePieceTokenizer::new(vocab, "<unk>").expect("vocab has <unk>");
        for len in [0, 1, 2, longest, longest + 1, 3 * longest + 2, 40] {
            let text: String = (0..len).map(|_| alphabet[below(6)]).collect();
            assert_eq!(tok.encode(&text), reference_viterbi_encode(&tok, &text));
        }
    }
}

/// Theorems/Tokenization/PieceWindow.lean proves its model of the forward pass for each row.
#[test]
fn viterbi_gives_the_proved_cases() {
    type Row = (Vec<(Vec<String>, f32)>, Vec<String>, Vec<Vec<String>>);
    let lean = include_str!(
        "../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Tokenization/PieceWindow.lean"
    );
    for (pieces, text, tokens) in crate::lean_cases::rows::<Row>(lean, "cases") {
        // The unknown token is one character, so the window is that of the longest piece.
        let mut vocab = vec![("?".to_string(), -1000.0)];
        vocab.extend(pieces.into_iter().map(|(p, score)| (p.concat(), score)));
        let id = |token: &Vec<String>| {
            let at = vocab.iter().position(|(p, _)| *p == token.concat());
            u32::try_from(at.unwrap_or(0)).expect("id")
        };
        let want: Vec<u32> = tokens.iter().map(id).collect();
        let tokenizer = SentencePieceTokenizer::new(vocab.clone(), "?").expect("tokenizer");
        assert_eq!(tokenizer.encode(&text.concat()), want, "{text:?}");
    }
}
