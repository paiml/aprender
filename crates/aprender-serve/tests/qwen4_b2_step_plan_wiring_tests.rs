//! Default-build (no CUDA feature required) external crate wiring test for Q4-CUDA-08g (#8079).

use realizar::qwen4_b2_plan::Qwen4B2Config;
use realizar::qwen4_b2_step_plan::{
    check_gdn_b2_lens, check_moe_b2_lens, verify_mtp_b2_step, Qwen4MtpTelemetry,
    Qwen4MtpVerifyOutcome,
};

#[test]
fn test_qwen4_b2_step_plan_public_crate_wiring() {
    let cfg = Qwen4B2Config::new(2048, 512, 256, 8, 4, 256, 16, 128, 32, 128, 248_320, 1e-6)
        .expect("35B config");
    assert!(check_gdn_b2_lens([2048; 4], [4096; 4], [32; 6], 524_288, &cfg).is_ok());

    let gu_exp = 512 * (2048 / 32) * 34;
    let dn_exp = 2048 * (512 / 32) * 34;
    let w = [
        256 * gu_exp,
        256 * gu_exp,
        256 * dn_exp,
        gu_exp,
        gu_exp,
        dn_exp,
    ];
    assert!(check_moe_b2_lens(
        [2048; 2],
        [4096; 2],
        [512; 2],
        [2048; 2],
        w,
        [8, 8, 1],
        &cfg
    )
    .is_ok());

    let mut tel = Qwen4MtpTelemetry {
        mtp_enabled: true,
        ple_layer_ran: true,
        ..Default::default()
    };
    let out = verify_mtp_b2_step(123, 123, 456, cfg.vocab_size(), 0, &mut tel).expect("verify");
    assert_eq!(
        out,
        Qwen4MtpVerifyOutcome::AcceptedBoth {
            tok0: 123,
            tok1: 456,
            next_pos: 2,
        }
    );
    assert!((tel.tokens_per_step() - 2.0).abs() < 1e-12);
}
