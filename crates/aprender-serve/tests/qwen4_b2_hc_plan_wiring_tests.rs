//! Default-build (no CUDA feature required) external crate wiring test for Q4-CUDA-08h (#8079).

use realizar::qwen4_b2_hc_plan::{
    check_hc_post_down_lens, check_hc_stream_mix_lens, check_per_stream_rms_lens,
    plan_q8_gemv2_launch,
};
use realizar::qwen4_b2_plan::Qwen4B2Config;

#[test]
fn test_qwen4_b2_hc_plan_public_crate_wiring() {
    let cfg = Qwen4B2Config::new(2048, 512, 256, 8, 4, 256, 16, 128, 32, 128, 248_320, 1e-6)
        .expect("35B config");
    assert!(check_per_stream_rms_lens(8192, 8192, 8192, &cfg).is_ok());
    assert!(check_hc_post_down_lens(260, 256, 4, &cfg).is_ok());
    assert!(check_hc_stream_mix_lens(8192, 8192, 2048, &cfg).is_ok());

    let small = plan_q8_gemv2_launch(2048, 64, 64 * 64 * 34, 2048, 2048, 64, 64).expect("small");
    assert_eq!(small.name, "qwen4_q8_0_gemv2_1warp");
    assert_eq!(small.grid, (64, 1, 1));

    let large =
        plan_q8_gemv2_launch(2048, 2048, 2048 * 64 * 34, 2048, 2048, 2048, 2048).expect("large");
    assert_eq!(large.name, "qwen4_q8_0_gemv2_4warp");
    assert_eq!(large.grid, (512, 1, 1));
}
