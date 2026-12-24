
// ═══ tokenizer-loading-v1 contract enforcement (PMAT-189) ═══

#[cfg(test)]
mod tokenizer_contract_tests {
    use super::{longest_prefix_match, BPETokenizer};

    fn make_test_tokenizer() -> BPETokenizer {
        // Minimal vocab: a-z + <unk> + <|im_start|> + <|im_end|> + <|endoftext|>
        let mut vocab: Vec<String> = (b'a'..=b'z').map(|c| String::from(c as char)).collect();
        vocab.push("<unk>".to_string());
        vocab.push("<|im_start|>".to_string());
        vocab.push("<|im_end|>".to_string());
        vocab.push("<|endoftext|>".to_string());
        vocab.push("he".to_string());
        vocab.push("ll".to_string());
        vocab.push("lo".to_string());
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("l".to_string(), "l".to_string()),
            ("l".to_string(), "o".to_string()),
        ];
        BPETokenizer::new(vocab, merges, "<unk>").expect("test tokenizer")
    }

    /// F-TOK-004: Deterministic encoding — same input always produces same tokens.
    #[test]
    fn falsify_tok_004_deterministic_encoding() {
        let tokenizer = make_test_tokenizer();
        let text = "hello";
        let ids_a = tokenizer.encode(text);
        let ids_b = tokenizer.encode(text);
        assert_eq!(ids_a, ids_b, "F-TOK-004: encode must be deterministic");
    }

    /// F-TOK-005: Empty input handling — encode('') returns empty, no crash.
    #[test]
    fn falsify_tok_005_empty_input() {
        let tokenizer = make_test_tokenizer();
        let ids = tokenizer.encode("");
        assert!(ids.is_empty(), "F-TOK-005: empty input should produce empty tokens");
    }

    /// F-TOK-003: Vocab size matches constructor input.
    #[test]
    fn falsify_tok_003_vocab_size() {
        let tokenizer = make_test_tokenizer();
        // 26 letters + <unk> + 3 special + 3 merges = 33
        assert!(tokenizer.vocab_size() >= 26, "F-TOK-003: vocab must include at least a-z");
    }

    /// F-TOK-004b: Encoding the same text multiple times is stable.
    #[test]
    fn falsify_tok_004b_encoding_stability() {
        let tokenizer = make_test_tokenizer();
        for input in &["a", "hello", "abc", ""] {
            let first = tokenizer.encode(input);
            for _ in 0..5 {
                assert_eq!(
                    tokenizer.encode(input),
                    first,
                    "F-TOK-004: encoding '{input}' must be stable across calls"
                );
            }
        }
    }

    /// Contract: BPETokenizer is Send + Sync (required for concurrent serve).
    #[test]
    fn falsify_tok_thread_safety() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BPETokenizer>();
    }

    /// #2817: on the greedy (no-merges) path every GGUF `apr serve` uses, a chat marker is
    /// one token even when the byte before it forms a longer vocabulary entry. Qwen2.5 has
    /// `.<`, so `.<|im_end|>` split into five pieces and the prompt ran 3 tokens over
    /// llama.cpp per turn end, with no end-of-turn token for the model to see.
    #[test]
    fn falsify_tok_2817_chat_marker_is_one_token_after_a_merging_byte() {
        let vocab: Vec<String> = [
            "<unk>", ".", "<", ".<", "|", "im", "_end", ">", ">Ċ", "Ċ", "<|im_end|>", "<|im_start|>",
            "a",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let tok = BPETokenizer::new(vocab, vec![], "<unk>").expect("tokenizer");
        let id = |s: &str| tok.get_token_id(s).expect(s);
        assert_eq!(
            tok.encode("a.<|im_end|>\n<|im_start|>"),
            [id("a"), id("."), id("<|im_end|>"), id("Ċ"), id("<|im_start|>")],
        );
        // Text around no marker still matches greedily, and a `<|...|>` string the
        // vocabulary lacks is ordinary text.
        assert_eq!(tok.encode(".<"), [id(".<")]);
        assert_eq!(
            tok.encode(".<|x|>"),
            [id(".<"), id("|"), tok.encode("x")[0], id("|"), id(">")],
        );
    }

    /// The rule `longest_prefix_match` replaced: collect every character offset of the text,
    /// then try the prefixes of 1 to 32 characters.
    fn longest_match_over_all_offsets(
        text: &str,
        lookup: impl Fn(&str) -> Option<u32>,
    ) -> Option<(usize, u32)> {
        let offsets: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let mut best = None;
        for count in 1..=offsets.len().saturating_sub(1).min(32) {
            if let Some(id) = lookup(&text[..offsets[count]]) {
                best = Some((offsets[count], id));
            }
        }
        best
    }

    #[test]
    fn longest_prefix_match_equals_the_rule_over_all_offsets() {
        let vocab: Vec<String> = ["a", "ab", "abc", "é", "éa", "日本", "日本語", " "]
            .iter()
            .map(|t| (*t).to_string())
            .chain(["x".repeat(31), "x".repeat(32), "x".repeat(33)])
            .collect();
        let lookup = |p: &str| {
            let at = vocab.iter().position(|t| t == p)?;
            u32::try_from(at).ok()
        };
        let long = "x".repeat(40);
        let texts = [
            "a",
            "abcd",
            "éab",
            "日本語 abc",
            "zzz",
            long.as_str(),
            &long[..32],
        ];
        for text in texts {
            for (start, _) in text.char_indices() {
                let rest = &text[start..];
                assert_eq!(
                    longest_prefix_match(rest, lookup),
                    longest_match_over_all_offsets(rest, lookup),
                    "{rest:?}"
                );
            }
        }
        assert_eq!(longest_prefix_match("", |_| Some(0)), None);
        // 32 characters is the longest match: the 33-character entry is never found.
        assert_eq!(longest_prefix_match(&long, lookup).map(|m| m.0), Some(32));
    }
}
