use super::*;

#[test]
fn test_build_b2_graph_report_and_effective_tok_s() {
    let mtp = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        steps: 10,
        drafted: 10,
        accepted: 8,
        rollbacks: 2,
    };
    let r = build_b2_graph_report(true, 10, mtp, 250.0);
    assert_eq!(r.backend, "cuda_graph");
    assert!(r.graph_captured);
    assert_eq!(r.replay_count, 10);
    assert_eq!(r.mtp, mtp);
    assert_eq!(r.tokens_emitted, 18);
    assert!((r.effective_tok_s() - 72.0).abs() < 1e-12);

    let r_uncaptured = build_b2_graph_report(false, 0, mtp, 0.0);
    assert!(!r_uncaptured.graph_captured);
    assert_eq!(r_uncaptured.mtp, mtp);
    assert_eq!(r_uncaptured.effective_tok_s(), 0.0);
    assert_eq!(
        build_b2_graph_report(false, 0, mtp, -5.0).effective_tok_s(),
        0.0
    );
    assert_eq!(
        build_b2_graph_report(false, 0, mtp, f64::NAN).effective_tok_s(),
        0.0
    );
    assert_eq!(
        build_b2_graph_report(false, 0, mtp, f64::INFINITY).effective_tok_s(),
        0.0
    );
    assert_eq!(
        build_b2_graph_report(false, 0, mtp, f64::NEG_INFINITY).effective_tok_s(),
        0.0
    );
}

#[test]
fn test_build_b2_graph_report_saturating_tokens() {
    let mtp = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        steps: u64::MAX,
        drafted: u64::MAX,
        accepted: 5,
        rollbacks: 0,
    };
    let r = build_b2_graph_report(true, 1, mtp, 1000.0);
    assert_eq!(r.tokens_emitted, u64::MAX);
}

#[test]
fn test_check_b2_graph_lm_lens_boundaries() {
    let cfg = Qwen4B2Config::new(64, 32, 4, 2, 4, 32, 2, 32, 4, 32, 128, 1e-6).expect("cfg");
    let need_w = 128 * 64;
    assert!(check_b2_graph_lm_lens(need_w, [128, 128], [1, 1], &cfg).is_ok());
    assert_eq!(
        check_b2_graph_lm_lens(need_w - 1, [128, 128], [1, 1], &cfg).unwrap_err(),
        "b2_graph lm_head/argmax buffer too short"
    );
    assert_eq!(
        check_b2_graph_lm_lens(need_w, [127, 128], [1, 1], &cfg).unwrap_err(),
        "b2_graph lm_head/argmax buffer too short"
    );
    assert_eq!(
        check_b2_graph_lm_lens(need_w, [128, 127], [1, 1], &cfg).unwrap_err(),
        "b2_graph lm_head/argmax buffer too short"
    );
    assert_eq!(
        check_b2_graph_lm_lens(need_w, [128, 128], [0, 1], &cfg).unwrap_err(),
        "b2_graph lm_head/argmax buffer too short"
    );
    assert_eq!(
        check_b2_graph_lm_lens(need_w, [128, 128], [1, 0], &cfg).unwrap_err(),
        "b2_graph lm_head/argmax buffer too short"
    );
}
