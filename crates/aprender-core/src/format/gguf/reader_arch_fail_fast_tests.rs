use super::*;

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    push_gguf_str(buf, val);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
    buf.extend_from_slice(&val.to_le_bytes());
}

fn build_gguf_with_llama_keys(arch: Option<&str>, extra_u32: Option<(&str, u32)>) -> Vec<u8> {
    let kv_count = 9u64 + u64::from(arch.is_some()) + u64::from(extra_u32.is_some());
    let mut data = Vec::new();
    data.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    data.extend_from_slice(&kv_count.to_le_bytes());
    if let Some(a) = arch {
        push_kv_str(&mut data, "general.architecture", a);
    }
    push_kv_u32(&mut data, "llama.embedding_length", 1024);
    push_kv_u32(&mut data, "llama.block_count", 16);
    push_kv_u32(&mut data, "llama.attention.head_count", 16);
    push_kv_u32(&mut data, "llama.attention.head_count_kv", 4);
    push_kv_u32(&mut data, "llama.vocab_size", 32000);
    push_kv_u32(&mut data, "llama.feed_forward_length", 4096);
    push_kv_u32(&mut data, "llama.context_length", 8192);
    push_kv_f32(&mut data, "llama.rope.freq_base", 500_000.0);
    push_kv_f32(&mut data, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    if let Some((k, v)) = extra_u32 {
        push_kv_u32(&mut data, k, v);
    }
    data
}

#[test]
fn f_ccg_101b_missing_general_architecture_never_falls_back_to_llama() {
    let reader = GgufReader::from_bytes(build_gguf_with_llama_keys(None, None))
        .expect("parse GGUF without general.architecture");
    assert_eq!(reader.architecture(), None);
    assert_eq!(reader.hidden_size(), None);
    assert_eq!(reader.num_layers(), None);
    assert_eq!(reader.num_heads(), None);
    assert_eq!(reader.num_kv_heads(), None);
    assert_eq!(reader.vocab_size(), None);
    assert_eq!(reader.intermediate_size(), None);
    assert_eq!(reader.context_length(), None);
    assert_eq!(reader.rope_theta(), None);
    assert_eq!(reader.rms_norm_eps(), None);
}

#[test]
fn f_ccg_101b_unknown_frontier_arch_never_reads_llama_keys() {
    let bytes = build_gguf_with_llama_keys(
        Some("unknown_frontier_v99"),
        Some(("unknown_frontier_v99.embedding_length", 4096)),
    );
    let reader =
        GgufReader::from_bytes_keep(bytes, true).expect("parse GGUF with unknown_frontier_v99");
    assert_eq!(
        reader.architecture().as_deref(),
        Some("unknown_frontier_v99")
    );
    assert_eq!(reader.hidden_size(), Some(4096));
    assert_eq!(reader.num_layers(), None);
    assert_eq!(reader.num_heads(), None);
    assert_eq!(reader.num_kv_heads(), None);
    assert_eq!(reader.vocab_size(), None);
    assert_eq!(reader.intermediate_size(), None);
    assert_eq!(reader.context_length(), None);
    assert_eq!(reader.rope_theta(), None);
    assert_eq!(reader.rms_norm_eps(), None);
}

#[test]
fn f_ccg_101b_explicit_llama_reads_all_nine_accessors() {
    let reader = GgufReader::from_bytes(build_gguf_with_llama_keys(Some("llama"), None))
        .expect("parse GGUF with explicit llama");
    assert_eq!(reader.architecture().as_deref(), Some("llama"));
    assert_eq!(reader.hidden_size(), Some(1024));
    assert_eq!(reader.num_layers(), Some(16));
    assert_eq!(reader.num_heads(), Some(16));
    assert_eq!(reader.num_kv_heads(), Some(4));
    assert_eq!(reader.vocab_size(), Some(32000));
    assert_eq!(reader.intermediate_size(), Some(4096));
    assert_eq!(reader.context_length(), Some(8192));
    assert_eq!(reader.rope_theta(), Some(500_000.0));
    assert_eq!(reader.rms_norm_eps(), Some(1e-5));
}

#[test]
fn f_ccg_101b_invalid_padded_control_invisible_and_wrong_type_return_none() {
    for bad in [
        "",
        "   ",
        "\t\n",
        " llama",
        "llama ",
        "ll ama",
        "\x07llama",
        "\0llama",
        "llama\x7F",
        "\u{0085}llama",
        "\u{00A0}llama",
        "\u{2028}llama",
        "\u{FEFF}",
        "\u{FEFF}llama",
        "\u{200B}",
        "llama\u{200B}2",
        "\u{2060}",
    ] {
        let reader = GgufReader::from_bytes(build_gguf_with_llama_keys(Some(bad), None))
            .expect("parse GGUF with invalid architecture");
        assert_eq!(reader.architecture(), None, "{bad:?}");
        assert_eq!(reader.hidden_size(), None, "{bad:?}");
        assert_eq!(reader.num_layers(), None, "{bad:?}");
        assert_eq!(reader.num_heads(), None, "{bad:?}");
        assert_eq!(reader.num_kv_heads(), None, "{bad:?}");
        assert_eq!(reader.vocab_size(), None, "{bad:?}");
        assert_eq!(reader.intermediate_size(), None, "{bad:?}");
        assert_eq!(reader.context_length(), None, "{bad:?}");
        assert_eq!(reader.rope_theta(), None, "{bad:?}");
        assert_eq!(reader.rms_norm_eps(), None, "{bad:?}");
    }

    // Wrong-typed general.architecture (Uint32(7)) must return None and never fall back to llama.
    let bytes = build_gguf_with_llama_keys(None, Some(("general.architecture", 7)));
    let reader = GgufReader::from_bytes(bytes).expect("parse GGUF with Uint32 architecture");
    assert_eq!(reader.architecture(), None);
    assert_eq!(reader.hidden_size(), None);
    assert_eq!(reader.num_layers(), None);
    assert_eq!(reader.vocab_size(), None);

    // Positive ASCII-graphic boundary pins: 0x21 ('!') and 0x7E ('~') must be accepted.
    for edge in ["!qwen4", "qwen4~"] {
        let reader = GgufReader::from_bytes(build_gguf_with_llama_keys(Some(edge), None))
            .expect("parse GGUF with graphic boundary arch");
        assert_eq!(reader.architecture().as_deref(), Some(edge), "{edge:?}");
    }
}
