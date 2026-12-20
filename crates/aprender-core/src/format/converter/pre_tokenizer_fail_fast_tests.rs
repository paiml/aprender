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
    // Explicit non-circular literal table pinning every Qwen3/35/4, domain, and legacy family
    let expected_table = [
        ("gpt2", "gpt-2"),
        ("qwen2", "qwen2"),
        ("qwen2.5", "qwen2"),
        ("qwen", "qwen2"),
        ("qwen2moe", "qwen2"),
        ("qwen3", "qwen2"),
        ("qwen3_moe", "qwen2"),
        ("qwen3_5_moe", "qwen2"),
        ("qwen3moe", "qwen2"),
        ("qwen3_5moe", "qwen2"),
        ("qwen35", "qwen2"),
        ("qwen3_5", "qwen2"),
        ("qwen3.5", "qwen2"),
        ("qwen4", "qwen2"),
        ("qwen4exp", "qwen2"),
        ("qwen4_exp", "qwen2"),
        ("deepseek", "deepseek"),
        ("deepseek2", "deepseek"),
        ("starcoder", "starcoder"),
        ("starcoder1", "starcoder"),
        ("starcoder2", "starcoder"),
        ("llama", "default"),
        ("llama3", "default"),
        ("mistral", "default"),
        ("phi2", "default"),
        ("phi", "default"),
        ("phi3", "default"),
        ("phi4", "default"),
        ("gemma", "default"),
        ("gemma2", "default"),
        ("gemma3", "default"),
        ("bert", "default"),
        ("t5", "default"),
        ("encoder-decoder", "default"),
        ("whisper", "default"),
        ("mamba", "default"),
        ("falcon_h1", "default"),
        ("falcon-h1", "default"),
        ("openelm", "default"),
        ("moonshine", "default"),
        ("rwkv7", "default"),
        ("rwkv", "default"),
        ("falcon_7b", "default"),
        ("falcon-7b", "default"),
        ("falcon7b", "default"),
        ("falcon_40b", "default"),
        ("falcon-40b", "default"),
        ("falcon40b", "default"),
        ("falcon", "default"),
        ("stablelm", "default"),
        ("stable-lm", "default"),
        ("stable_lm", "default"),
        ("yi", "default"),
        ("yi-coder", "default"),
        ("internlm2", "default"),
        ("internlm", "default"),
        ("internlm2.5", "default"),
        ("smollm", "default"),
        ("smollm2", "default"),
        ("olmo", "default"),
        ("olmo2", "default"),
        ("granite", "default"),
        ("granite-code", "default"),
        ("bloom", "default"),
        ("command-r", "default"),
    ];
    for (arch, expected_pre) in expected_table {
        assert_eq!(
            resolve_pre_tokenizer_type(arch, "").unwrap(),
            expected_pre,
            "pre-tokenizer mismatch for registered arch {arch:?}"
        );
    }

    // Generic HF suffix stripping via normalize_arch_for_gguf for registered families
    for (hf_name, expected_arch, expected_pre) in [
        ("GemmaForCausalLM", "gemma", "default"),
        ("Gemma2ForCausalLM", "gemma2", "default"),
        ("FalconForCausalLM", "falcon", "default"),
        ("StableLmForCausalLM", "stablelm", "default"),
        ("Starcoder2ForCausalLM", "starcoder2", "starcoder"),
        ("DeepseekV2ForCausalLM", "deepseek2", "deepseek"),
        ("DeepseekV3ForCausalLM", "deepseek2", "deepseek"),
        ("T5ForConditionalGeneration", "t5", "default"),
        ("GPT2LMHeadModel", "gpt2", "gpt-2"),
    ] {
        let norm = normalize_arch_for_gguf(hf_name);
        assert_eq!(norm, expected_arch, "{hf_name}");
        assert_eq!(
            resolve_pre_tokenizer_type(&norm, "").unwrap(),
            expected_pre,
            "{hf_name} -> {norm}"
        );
    }
}

#[test]
fn f_ccg_101d_export_to_gguf_fails_closed_when_architecture_missing() {
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().expect("temp dir");
    let input = dir.path().join("model.safetensors");
    let output = dir.path().join("out.gguf");
    // Minimal tokenizer.json with no pre_type so export_to_gguf must resolve from arch
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#,
    )
    .expect("write tokenizer.json");

    let mut tensors: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
    tensors.insert(
        "embed_tokens.weight".to_string(),
        (vec![0.0; 8], vec![2, 4]),
    );

    let err = export_to_gguf(&tensors, &output, &input, None)
        .expect_err("export_to_gguf with missing architecture must fail closed");
    assert_eq!(
        err.to_string(),
        "Invalid model format: Unsupported architecture 'unknown' for GGUF pre-tokenizer \
         resolution: not registered in contracts/arch-constraints-v1.yaml"
    );
    assert!(
        !output.exists(),
        "failed export_to_gguf must not create partial output file"
    );
}

#[test]
fn f_ccg_101d_export_paths_share_model_type_and_hf_normalization() {
    use crate::format::v2::AprV2Metadata;

    fn pre_of(entries: &[(String, crate::format::gguf::GgufValue)]) -> Option<&str> {
        entries.iter().find_map(|(k, v)| match v {
            crate::format::gguf::GgufValue::String(s) if k == "tokenizer.ggml.pre" => {
                Some(s.as_str())
            }
            _ => None,
        })
    }

    // HF class name & mixed-case normalized on raw APR path (matches export_to_gguf)
    let mut llama_hf = AprV2Metadata::default();
    llama_hf.architecture = Some("LlamaForCausalLM".to_string());
    let entries_llama = extract_apr_tokenizer_for_gguf(&llama_hf, 0).unwrap();
    assert_eq!(pre_of(&entries_llama), Some("default"));

    let mut qwen_mixed = AprV2Metadata::default();
    qwen_mixed.architecture = Some("Qwen2".to_string());
    let entries_qwen = extract_apr_tokenizer_for_gguf(&qwen_mixed, 0).unwrap();
    assert_eq!(pre_of(&entries_qwen), Some("qwen2"));

    // model_type-only ("gpt2") resolves identically in resolve_gguf_config & extract_apr_tokenizer_for_gguf
    let mut gpt2_mt = AprV2Metadata::default();
    gpt2_mt.model_type = "gpt2".to_string();
    let cfg = resolve_gguf_config(Some(&gpt2_mt), None);
    assert_eq!(cfg.arch, "gpt2");
    let entries_gpt2 = extract_apr_tokenizer_for_gguf(&gpt2_mt, 0).unwrap();
    assert_eq!(pre_of(&entries_gpt2), Some("gpt-2"));

    // Precedence pin: apr_metadata.model_type ("mixtral") takes precedence over inferred ("llama")
    // in resolve_gguf_config and fails closed on both export paths
    let mut mixtral_mt = AprV2Metadata::default();
    mixtral_mt.model_type = "mixtral".to_string();
    let inferred_llama = crate::format::gguf::GgufModelConfig {
        architecture: Some("llama".to_string()),
        ..Default::default()
    };
    let cfg_mixtral = resolve_gguf_config(Some(&mixtral_mt), Some(&inferred_llama));
    assert_eq!(cfg_mixtral.arch, "mixtral");
    // Empty model_type in AprV2Metadata::default() must fall through to inferred ("llama")
    // (kills dropping `mt.is_empty()` in export.rs::resolve_architecture)
    let cfg_empty_mt = resolve_gguf_config(Some(&AprV2Metadata::default()), Some(&inferred_llama));
    assert_eq!(cfg_empty_mt.arch, "llama");

    // Explicit architecture: Some("unknown") must fall through to inferred ("qwen2")
    // (kills dropping `.filter(|a| *a != "unknown")` at gguf_export_config.rs:170)
    let mut unknown_arch = AprV2Metadata::default();
    unknown_arch.architecture = Some("unknown".to_string());
    let inferred_qwen2 = crate::format::gguf::GgufModelConfig {
        architecture: Some("qwen2".to_string()),
        ..Default::default()
    };
    let cfg_unknown_fb = resolve_gguf_config(Some(&unknown_arch), Some(&inferred_qwen2));
    assert_eq!(cfg_unknown_fb.arch, "qwen2");
    assert_eq!(
        cfg_unknown_fb.rope_theta.to_bits(),
        1_000_000.0_f32.to_bits(),
        "default rope_theta must derive from resolved cfg.arch (qwen2 -> 1_000_000.0)"
    );

    // model_type-only ("qwen2") with rope_theta: None must also derive 1_000_000.0 from resolved arch
    let mut qwen2_mt = AprV2Metadata::default();
    qwen2_mt.model_type = "qwen2".to_string();
    let cfg_qwen2_mt = resolve_gguf_config(Some(&qwen2_mt), None);
    assert_eq!(cfg_qwen2_mt.arch, "qwen2");
    assert_eq!(
        cfg_qwen2_mt.rope_theta.to_bits(),
        1_000_000.0_f32.to_bits(),
        "model_type-only qwen2 must get qwen2 default rope_theta"
    );
    let err_mixtral = resolve_pre_tokenizer_type(&cfg_mixtral.arch, "")
        .expect_err("unregistered model_type mixtral must fail closed");
    assert_eq!(
        err_mixtral.to_string(),
        "Invalid model format: Unsupported architecture 'mixtral' for GGUF pre-tokenizer \
         resolution: not registered in contracts/arch-constraints-v1.yaml"
    );
    let err_raw_mixtral = extract_apr_tokenizer_for_gguf(&mixtral_mt, 0)
        .expect_err("raw APR path must also fail closed on model_type mixtral");
    assert_eq!(err_raw_mixtral.to_string(), err_mixtral.to_string());

    // AprV2Metadata::default() (no architecture, no model_type, no pre_type) fails closed with exact error
    let err = extract_apr_tokenizer_for_gguf(&AprV2Metadata::default(), 0)
        .expect_err("missing architecture and model_type must fail closed");
    assert_eq!(
        err.to_string(),
        "Invalid model format: Unsupported architecture 'unknown' for GGUF pre-tokenizer \
         resolution: not registered in contracts/arch-constraints-v1.yaml"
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
