use realizar::qwen4_b2_graph_plan::{
    build_b2_graph_report, check_b2_graph_lm_lens, Qwen4B2GraphBenchReport,
};
use realizar::qwen4_b2_plan::Qwen4B2Config;
use realizar::qwen4_b2_step_plan::Qwen4MtpTelemetry;

#[test]
fn test_qwen4_b2_graph_plan_public_wiring() {
    let cfg = Qwen4B2Config::new(64, 32, 4, 2, 4, 32, 2, 32, 4, 32, 128, 1e-6).expect("cfg");
    assert!(check_b2_graph_lm_lens(128 * 64, [128, 128], [1, 1], &cfg).is_ok());
    let mtp = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        steps: 4,
        drafted: 4,
        accepted: 3,
        rollbacks: 1,
    };
    let report: Qwen4B2GraphBenchReport = build_b2_graph_report(true, 4, mtp, 100.0);
    assert_eq!(report.backend, "cuda_graph");
    assert_eq!(report.tokens_emitted, 7);
    assert!((report.effective_tok_s() - 70.0).abs() < 1e-12);
}
