//! Regression tests for #9749 (PR 2): lazy sibling `tokenizer_config.json` `unk_token`
//! fallback (plain and Pacha hash-prefixed) with lossless 256-byte GPT-2/Phi-2 BPE preservation.

use super::{load_safetensors_tokenizer, read_declared_unk_token};

/// GPT-2 byte-to-unicode glyph mapping (matches `realizar::tokenizer::byte_glyph_id`).
fn gpt2_byte_glyph(b: u8) -> String {
    let direct = matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if direct {
        return char::from(b).to_string();
    }
    let mut offset = 0u32;
    for prev in 0u8..b {
        if !matches!(prev, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            offset += 1;
        }
    }
    char::from_u32(256 + offset)
        .expect("valid glyph")
        .to_string()
}

#[test]
fn read_declared_unk_token_reads_sibling_and_pacha_prefixed_config() {
    let dir = tempfile::tempdir().expect("tempdir");
    let tj = dir.path().join("tokenizer.json");
    let tc = dir.path().join("tokenizer_config.json");
    std::fs::write(
        &tj,
        r#"{"model":{"type":"BPE","unk_token":null,"vocab":{"<|endoftext|>":0,"a":1},"merges":[]}}"#,
    )
    .unwrap();
    std::fs::write(&tc, r#"{"unk_token":"<|endoftext|>"}"#).unwrap();
    assert_eq!(
        read_declared_unk_token(&tj).as_deref(),
        Some("<|endoftext|>")
    );
    std::fs::write(&tc, r#"{"unk_token":{"content":"<|endoftext|>"}}"#).unwrap();
    assert_eq!(
        read_declared_unk_token(&dir.path().join("model.safetensors")).as_deref(),
        Some("<|endoftext|>")
    );

    // Pacha hash-prefixed layout: <hash>.tokenizer.json -> <hash>.tokenizer_config.json
    let pdir = tempfile::tempdir().expect("pdir");
    let ptj = pdir.path().join("d71534cb.tokenizer.json");
    let ptc = pdir.path().join("d71534cb.tokenizer_config.json");
    std::fs::write(
        &ptj,
        r#"{"model":{"type":"BPE","unk_token":null,"vocab":{"<|endoftext|>":0,"a":1},"merges":[]}}"#,
    )
    .unwrap();
    std::fs::write(&ptc, r#"{"unk_token":"<|endoftext|>"}"#).unwrap();
    assert_eq!(
        read_declared_unk_token(&ptj).as_deref(),
        Some("<|endoftext|>")
    );
    let info = load_safetensors_tokenizer(&ptj).expect("pacha hash-prefixed tokenizer must load");
    assert_eq!(info.vocab[0], "<|endoftext|>");
}

#[test]
fn lazy_fallback_preserves_lossless_256_byte_bpe_even_with_in_vocab_config_unk() {
    // Valid 256-byte GPT-2/Phi-2 BPE vocab WITH `<|endoftext|>` at id 256 AND
    // sibling tokenizer_config.json declaring `"unk_token": "<|endoftext|>"`.
    let dir = tempfile::tempdir().expect("dir");
    let mut vocab_map = serde_json::Map::new();
    for b in 0u8..=255 {
        vocab_map.insert(gpt2_byte_glyph(b), serde_json::json!(u32::from(b)));
    }
    vocab_map.insert("<|endoftext|>".to_string(), serde_json::json!(256u32));
    let tj = dir.path().join("tokenizer.json");
    let tc = dir.path().join("tokenizer_config.json");
    std::fs::write(
        &tj,
        serde_json::json!({"model":{"type":"BPE","unk_token":null,"vocab":vocab_map,"merges":[]}})
            .to_string(),
    )
    .unwrap();
    std::fs::write(&tc, r#"{"unk_token":"<|endoftext|>"}"#).unwrap();

    let info = load_safetensors_tokenizer(&tj).expect("256-byte BPE tokenizer must load");
    // Must NOT inject <|endoftext|> (id 256) on tab or multibyte UTF-8
    let enc_tab = info.tokenizer.encode("a\tb");
    assert!(
        !enc_tab.contains(&256),
        "tab must use byte glyph, not <|endoftext|>: {enc_tab:?}"
    );
    assert_eq!(info.tokenizer.decode(&enc_tab).unwrap(), "a\tb");

    let enc_cjk = info.tokenizer.encode("中");
    assert!(
        !enc_cjk.contains(&256),
        "multibyte UTF-8 must use byte glyphs, not <|endoftext|>: {enc_cjk:?}"
    );
    assert_eq!(info.tokenizer.decode(&enc_cjk).unwrap(), "中");
}

#[test]
fn lazy_fallback_loads_smollm2_and_ignores_absent_unk_on_256_byte_bpe() {
    // SmolLM2-like: missing byte 0x04, unk_token in sibling config IS in vocab
    let dir = tempfile::tempdir().expect("dir");
    let tj = dir.path().join("tokenizer.json");
    let tc = dir.path().join("tokenizer_config.json");
    std::fs::write(
        &tj,
        r#"{"model":{"type":"BPE","unk_token":null,"vocab":{"<|endoftext|>":0,"Hello":1," world":2},"merges":[]},"added_tokens":[{"id":0,"content":"<|endoftext|>"}]}"#,
    )
    .unwrap();
    assert!(load_safetensors_tokenizer(&tj).is_none());
    std::fs::write(&tc, r#"{"unk_token":"<|endoftext|>"}"#).unwrap();
    let info =
        load_safetensors_tokenizer(&tj).expect("SmolLM2 tokenizer must load via lazy fallback");
    assert_eq!(info.vocab[0], "<|endoftext|>");

    // Valid 256-byte BPE model whose tokenizer_config.json names an unk_token NOT in vocab
    let bdir = tempfile::tempdir().expect("bdir");
    let mut vocab_map = serde_json::Map::new();
    for b in 0u8..=255 {
        vocab_map.insert(format!("<0x{b:02X}>"), serde_json::json!(u32::from(b)));
    }
    let btj = bdir.path().join("tokenizer.json");
    let btc = bdir.path().join("tokenizer_config.json");
    std::fs::write(
        &btj,
        serde_json::json!({"model":{"type":"BPE","unk_token":null,"vocab":vocab_map,"merges":[]}})
            .to_string(),
    )
    .unwrap();
    std::fs::write(&btc, r#"{"unk_token":"<unk>"}"#).unwrap();
    assert!(load_safetensors_tokenizer(&btj).is_some());
}
