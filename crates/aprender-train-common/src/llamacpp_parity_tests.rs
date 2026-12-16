//! Falsification tests for v0.79.0 Spec L-5, L-6, U-5 (`llama.cpp` parity & migration).

use crate::llamacpp_parity::{
    classify_llamacpp_receipt, map_llamacpp_flag, LlamaCppParityInput, LlamaCppParityReceipt,
    REQUIRED_FLASH_ATTN_FLAG,
};
use std::collections::HashSet;

const VALID_SHA: &str = "b51234a0123456789abcdef0123456789abcdef0";

fn valid_input() -> LlamaCppParityInput {
    LlamaCppParityInput {
        llama_cpp_commit: VALID_SHA.to_string(),
        build_flags: vec![
            "GGML_CUDA".to_string(),
            REQUIRED_FLASH_ATTN_FLAG.to_string(),
        ],
        apr_kv_dtype: "q8_0".to_string(),
        llama_kv_dtype: "q8_0".to_string(),
        apr_ctx_len: 8192,
        llama_ctx_len: 8192,
        cold_cache: true,
        ttft_4k_ms: 180.0,
        c4_aggregate_tok_s: 240.0,
        ttft_8k_ms: 360.0,
        c8_aggregate_tok_s: 410.0,
    }
}

fn classify_with(mutate: impl FnOnce(&mut LlamaCppParityInput)) -> LlamaCppParityReceipt {
    let mut input = valid_input();
    mutate(&mut input);
    classify_llamacpp_receipt(input)
}

#[test]
fn l5_l6_negative_controls_unpinned_mismatch_short_ctx_warm_or_zero_metrics_ineligible() {
    let ok = classify_llamacpp_receipt(valid_input());
    assert!(ok.eligible && ok.reason.is_none());

    let mismatch = classify_with(|i| i.apr_kv_dtype = "f16".to_string());
    assert!(
        !mismatch.eligible
            && mismatch
                .reason
                .as_deref()
                .unwrap_or("")
                .contains("KV dtype")
    );

    let ctx_mismatch = classify_with(|i| i.llama_ctx_len = 16384);
    assert!(!ctx_mismatch.eligible);
    assert!(ctx_mismatch
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("ctx_len mismatch"));

    let short_ctx = classify_with(|i| {
        i.apr_ctx_len = 512;
        i.llama_ctx_len = 512;
    });
    assert!(!short_ctx.eligible && short_ctx.reason.as_deref().unwrap_or("").contains("4096"));

    assert!(!classify_with(|i| i.cold_cache = false).eligible);
    assert!(!classify_with(|i| i.ttft_4k_ms = 0.0).eligible);
}

#[test]
fn d08_case_table_distinct_refusal_reasons() {
    type Mutator = fn(&mut LlamaCppParityInput);
    let cases: [(&str, &str, Mutator); 8] = [
        ("empty_commit", "empty", |i| i.llama_cpp_commit.clear()),
        ("unknown_commit", "non-hex", |i| {
            i.llama_cpp_commit = "unknown".to_string()
        }),
        ("short_7char_sha", "40 lowercase hex", |i| {
            i.llama_cpp_commit = "b51234a".to_string()
        }),
        ("uppercase_40hex_sha", "lowercase", |i| {
            i.llama_cpp_commit = VALID_SHA.to_ascii_uppercase()
        }),
        ("missing_flash_attn", REQUIRED_FLASH_ATTN_FLAG, |i| {
            i.build_flags = vec!["GGML_CUDA".to_string()];
        }),
        ("ctx_4k_below_8k_floor", "8192", |i| {
            i.apr_ctx_len = 4096;
            i.llama_ctx_len = 4096;
        }),
        ("non_positive_ttft_8k", "ttft_8k_ms", |i| i.ttft_8k_ms = 0.0),
        ("non_positive_c8_tok_s", "c8_aggregate_tok_s", |i| {
            i.c8_aggregate_tok_s = -1.0
        }),
    ];

    let mut seen = HashSet::new();
    for (label, expected, mutate) in cases {
        let receipt = classify_with(mutate);
        assert!(!receipt.eligible, "case `{label}` must be ineligible");
        let reason = receipt.reason.unwrap_or_default();
        assert!(
            reason.contains(expected),
            "`{label}` reason `{reason}` missing `{expected}`"
        );
        assert!(
            seen.insert(reason.clone()),
            "`{label}` duplicate reason `{reason}`"
        );
    }
    assert_eq!(seen.len(), cases.len());
}

#[test]
fn u5_maps_known_llamacpp_flags_and_refuses_unknown_flag_by_name() {
    assert_eq!(map_llamacpp_flag("-ngl"), Ok("--gpu-layers"));
    assert_eq!(map_llamacpp_flag("-c"), Ok("--ctx-len"));
    assert_eq!(map_llamacpp_flag("-fa"), Ok("--flash-attn"));
    assert_eq!(map_llamacpp_flag("--cache-type-k"), Ok("--kv-quant"));

    let err = map_llamacpp_flag("--magic-unknown").expect_err("unknown flag must refuse");
    assert!(err.to_string().contains("--magic-unknown"));
}

#[test]
fn d08_legacy_receipt_json_deserializes_with_defaults() {
    let legacy = r#"{"llama_cpp_commit":"b51234a","apr_kv_dtype":"q8_0","llama_kv_dtype":"q8_0","apr_ctx_len":4096,"llama_ctx_len":4096,"cold_cache":true,"ttft_4k_ms":180.0,"c4_aggregate_tok_s":240.0,"eligible":true,"reason":null}"#;
    let parsed: LlamaCppParityReceipt =
        serde_json::from_str(legacy).expect("legacy receipt must still deserialize");
    assert!(parsed.build_flags.is_empty());
    assert_eq!(parsed.ttft_8k_ms, 0.0);
    assert_eq!(parsed.c8_aggregate_tok_s, 0.0);
}
