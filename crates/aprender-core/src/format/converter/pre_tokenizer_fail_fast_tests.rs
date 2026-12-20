// ========================================================================
// CCG-1.2a2 (F-CCG-101d): Fail-fast pre-tokenizer architecture resolution
// ========================================================================

#[test]
fn f_ccg_101d_resolve_pre_tokenizer_type_unknown_fail_fast() {
    for bad in [
        "unknown_frontier_v99",
        "some_new_arch",
        "",
        "LLAMA",
        " llama",
        "llama ",
    ] {
        let err = resolve_pre_tokenizer_type(bad, "")
            .expect_err(&format!("expected Err for arch={bad:?}"));
        assert_eq!(
            err.to_string(),
            format!(
                "Invalid model format: Unsupported architecture '{bad}' for GGUF pre-tokenizer \
                 resolution: not registered in contracts/arch-constraints-v1.yaml"
            )
        );
    }
}

#[test]
fn f_ccg_101d_smollm_override_and_refusal() {
    // SmolLM overrides non-default base pre-tokenizer ("qwen2" -> "default")
    assert_eq!(
        resolve_pre_tokenizer_type("qwen2", "SmolLM-135M").unwrap(),
        "default"
    );
    // SmolLM override must never bypass unknown-architecture refusal
    let err = resolve_pre_tokenizer_type("unknown_frontier_v99", "SmolLM-135M")
        .expect_err("SmolLM name must not bypass unknown architecture refusal");
    assert_eq!(
        err.to_string(),
        "Invalid model format: Unsupported architecture 'unknown_frontier_v99' for GGUF pre-tokenizer \
         resolution: not registered in contracts/arch-constraints-v1.yaml"
    );
    // Registered Qwen/DeepSeek/StarCoder families resolve to expected pre-tokenizer
    assert_eq!(resolve_pre_tokenizer_type("qwen4", "").unwrap(), "qwen2");
    assert_eq!(resolve_pre_tokenizer_type("qwen4exp", "").unwrap(), "qwen2");
    assert_eq!(resolve_pre_tokenizer_type("qwen35", "").unwrap(), "qwen2");
    assert_eq!(
        resolve_pre_tokenizer_type("deepseek", "").unwrap(),
        "deepseek"
    );
    assert_eq!(
        resolve_pre_tokenizer_type("starcoder2", "").unwrap(),
        "starcoder"
    );
}

#[test]
fn f_ccg_101d_caller_propagation_and_preserved_pre_type() {
    use crate::format::gguf::GgufTokenizer;
    use crate::format::v2::AprV2Metadata;

    let tok = GgufTokenizer {
        model_type: Some("gpt2".into()),
        pre_type: None,
        ..Default::default()
    };
    let expected = "Invalid model format: Unsupported architecture 'unknown_frontier_v99' for \
                    GGUF pre-tokenizer resolution: not registered in contracts/arch-constraints-v1.yaml";

    let err = build_tokenizer_gguf_metadata(&tok, "unknown_frontier_v99", "model", 0)
        .expect_err("build_tokenizer_gguf_metadata must fail closed");
    assert_eq!(err.to_string(), expected);

    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("model.safetensors");
    let mut meta = Vec::new();
    let err_tok = append_tokenizer_to_metadata(
        &mut meta,
        Some(&tok),
        None,
        "unknown_frontier_v99",
        "model",
        0,
        &input,
    )
    .expect_err("append_tokenizer_to_metadata must propagate Err on tokenizer path");
    assert_eq!(err_tok.to_string(), expected);

    let apr = AprV2Metadata::new("unknown_frontier_v99");
    let err_apr =
        append_tokenizer_to_metadata(&mut meta, None, Some(&apr), "llama", "model", 0, &input)
            .expect_err("append_tokenizer_to_metadata must propagate Err on APR fallback path");
    assert_eq!(err_apr.to_string(), expected);

    // Explicit round-trip tokenizer.pre_type is preserved even without architecture
    let mut preserved = AprV2Metadata::default();
    preserved.custom.insert(
        "tokenizer.pre_type".to_string(),
        serde_json::json!("custom-apr-pre"),
    );
    let preserved_entries = extract_apr_tokenizer_for_gguf(&preserved, 0).unwrap();
    let pre_val = preserved_entries
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.pre")
        .and_then(|(_, v)| match v {
            crate::format::gguf::GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        });
    assert_eq!(pre_val, Some("custom-apr-pre"));
}
