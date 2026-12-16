//! Falsification tests for v0.79.0 Spec L-5, L-6, U-5 (`llama.cpp` parity & migration).

use entrenar_common::llamacpp_parity::{classify_llamacpp_receipt, map_llamacpp_flag};

#[test]
fn l5_l6_negative_controls_unpinned_mismatch_short_ctx_warm_or_zero_metrics_ineligible() {
    let ok = classify_llamacpp_receipt("b51234a", "q8_0", "q8_0", 4096, 4096, true, 180.0, 240.0);
    assert!(ok.eligible);

    let unpinned = classify_llamacpp_receipt("", "q8_0", "q8_0", 4096, 4096, true, 180.0, 240.0);
    assert!(!unpinned.eligible);

    let mismatch =
        classify_llamacpp_receipt("b51234a", "f16", "q8_0", 4096, 4096, true, 180.0, 240.0);
    assert!(!mismatch.eligible);
    assert!(mismatch
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("KV dtype"));

    // L-5: mismatched context lengths between apr and llama.cpp must be ineligible.
    let ctx_mismatch =
        classify_llamacpp_receipt("b51234a", "q8_0", "q8_0", 4096, 8192, true, 180.0, 240.0);
    assert!(!ctx_mismatch.eligible);
    assert!(ctx_mismatch
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("ctx_len mismatch"));

    // L-6: ctx_len=512 cannot pass as a 4k TTFT receipt.
    let short_ctx =
        classify_llamacpp_receipt("b51234a", "q8_0", "q8_0", 512, 512, true, 180.0, 240.0);
    assert!(!short_ctx.eligible);
    assert!(short_ctx.reason.as_deref().unwrap_or("").contains("4096"));

    let warm =
        classify_llamacpp_receipt("b51234a", "q8_0", "q8_0", 4096, 4096, false, 180.0, 240.0);
    assert!(!warm.eligible);

    let zero_ttft =
        classify_llamacpp_receipt("b51234a", "q8_0", "q8_0", 4096, 4096, true, 0.0, 240.0);
    assert!(!zero_ttft.eligible);
}

#[test]
fn u5_maps_known_llamacpp_flags_and_refuses_unknown_flag_by_name() {
    assert_eq!(map_llamacpp_flag("-ngl").unwrap(), "--gpu-layers");
    assert_eq!(map_llamacpp_flag("-c").unwrap(), "--ctx-len");
    assert_eq!(map_llamacpp_flag("-fa").unwrap(), "--flash-attn");
    assert_eq!(map_llamacpp_flag("--cache-type-k").unwrap(), "--kv-quant");

    let err = map_llamacpp_flag("--magic-unknown").expect_err("unknown flag must refuse");
    assert!(err.to_string().contains("--magic-unknown"));
}
