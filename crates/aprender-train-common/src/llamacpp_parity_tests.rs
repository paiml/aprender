//! Falsification tests for v0.79.0 Spec L-5, L-6, U-5 (`llama.cpp` parity & migration).

use crate::llamacpp_parity::{classify_llamacpp_receipt, map_llamacpp_flag, LlamaCppParityInput};

const VALID_SHA: &str = "abcdef0123456789abcdef0123456789abcdef01";

fn base_input() -> LlamaCppParityInput {
    LlamaCppParityInput {
        llama_cpp_commit: VALID_SHA.to_string(),
        apr_kv_dtype: "q8_0".to_string(),
        llama_kv_dtype: "q8_0".to_string(),
        apr_ctx_len: 4096,
        llama_ctx_len: 4096,
        cold_cache: true,
        ttft_4k_ms: 180.0,
        c4_aggregate_tok_s: 240.0,
    }
}

#[test]
fn l5_l6_negative_controls_unpinned_mismatch_short_ctx_warm_or_zero_metrics_ineligible() {
    let ok = classify_llamacpp_receipt(base_input());
    assert!(ok.eligible);

    for bad_sha in ["", "unknown", "b51234a", &"A".repeat(40)] {
        let mut inp = base_input();
        inp.llama_cpp_commit = bad_sha.to_string();
        assert!(
            !classify_llamacpp_receipt(inp).eligible,
            "must reject {bad_sha}"
        );
    }

    let mut mismatch_inp = base_input();
    mismatch_inp.apr_kv_dtype = "f16".to_string();
    let mismatch = classify_llamacpp_receipt(mismatch_inp);
    assert!(!mismatch.eligible);
    assert!(mismatch
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("KV dtype"));

    // L-5: mismatched context lengths between apr and llama.cpp must be ineligible.
    let mut ctx_inp = base_input();
    ctx_inp.llama_ctx_len = 8192;
    let ctx_mismatch = classify_llamacpp_receipt(ctx_inp);
    assert!(!ctx_mismatch.eligible);
    assert!(ctx_mismatch
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("ctx_len mismatch"));

    // L-6: ctx_len=512 cannot pass as a 4k TTFT receipt.
    let mut short_inp = base_input();
    short_inp.apr_ctx_len = 512;
    short_inp.llama_ctx_len = 512;
    let short_ctx = classify_llamacpp_receipt(short_inp);
    assert!(!short_ctx.eligible);
    assert!(short_ctx.reason.as_deref().unwrap_or("").contains("4096"));

    let mut warm_inp = base_input();
    warm_inp.cold_cache = false;
    assert!(!classify_llamacpp_receipt(warm_inp).eligible);

    let mut zero_inp = base_input();
    zero_inp.ttft_4k_ms = 0.0;
    assert!(!classify_llamacpp_receipt(zero_inp).eligible);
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
