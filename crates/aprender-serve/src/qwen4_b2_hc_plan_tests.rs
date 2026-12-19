use super::*;

fn cfg() -> Qwen4B2Config {
    Qwen4B2Config::new(64, 32, 8, 2, 4, 24, 2, 8, 4, 32, 100, 1e-6).expect("cfg")
}

#[test]
fn test_hc_buffer_len_validators() {
    let c = cfg(); // h=64, c=4, ch=256, lr=24, lr+c=28
    assert!(check_per_stream_rms_lens(256, 256, 256, &c).is_ok());
    assert_eq!(
        check_per_stream_rms_lens(255, 256, 256, &c).unwrap_err(),
        "per_stream_rms buffer too short"
    );
    assert_eq!(
        check_per_stream_rms_lens(256, 255, 256, &c).unwrap_err(),
        "per_stream_rms buffer too short"
    );
    assert_eq!(
        check_per_stream_rms_lens(256, 256, 255, &c).unwrap_err(),
        "per_stream_rms buffer too short"
    );

    assert!(check_hc_post_down_lens(28, 24, 4, &c).is_ok());
    assert_eq!(
        check_hc_post_down_lens(27, 24, 4, &c).unwrap_err(),
        "hc_post_down buffer too short"
    );
    assert_eq!(
        check_hc_post_down_lens(28, 23, 4, &c).unwrap_err(),
        "hc_post_down buffer too short"
    );
    assert_eq!(
        check_hc_post_down_lens(28, 24, 3, &c).unwrap_err(),
        "hc_post_down buffer too short"
    );

    assert!(check_hc_stream_mix_lens(256, 256, 64, &c).is_ok());
    assert_eq!(
        check_hc_stream_mix_lens(255, 256, 64, &c).unwrap_err(),
        "hc_stream_mix buffer too short"
    );
    assert_eq!(
        check_hc_stream_mix_lens(256, 255, 64, &c).unwrap_err(),
        "hc_stream_mix buffer too short"
    );
    assert_eq!(
        check_hc_stream_mix_lens(256, 256, 63, &c).unwrap_err(),
        "hc_stream_mix buffer too short"
    );
}

#[test]
fn test_plan_q8_gemv2_launch_threshold_and_guards() {
    // Small-N boundary: n=128 -> 1warp (grid=(128,1,1), block=(32,1,1))
    let s128 = plan_q8_gemv2_launch(64, 128, 128 * 68, 64, 64, 128, 128).expect("n=128 ok");
    assert_eq!(
        s128,
        Qwen4B2KernelSpec {
            name: "qwen4_q8_0_gemv2_1warp",
            grid: (128, 1, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0,
        }
    );
    // Large-N boundary: n=129 -> 4warp (grid=(33,1,1), block=(128,1,1))
    let s129 = plan_q8_gemv2_launch(64, 129, 129 * 68, 64, 64, 129, 129).expect("n=129 ok");
    assert_eq!(
        s129,
        Qwen4B2KernelSpec {
            name: "qwen4_q8_0_gemv2_4warp",
            grid: (33, 1, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0,
        }
    );
    // Invalid dims
    assert_eq!(
        plan_q8_gemv2_launch(0, 32, 1024, 32, 32, 32, 32).unwrap_err(),
        "q8_gemv2 invalid k/n dims"
    );
    assert_eq!(
        plan_q8_gemv2_launch(48, 32, 4096, 48, 48, 32, 32).unwrap_err(),
        "q8_gemv2 invalid k/n dims"
    );
    // Exact MAX_Q8_K boundary: k=4_042_322_144 is Ok, k=4_042_322_176 (+32) is Err
    assert!(plan_q8_gemv2_launch(
        4_042_322_144,
        1,
        4_294_967_278,
        4_042_322_144,
        4_042_322_144,
        1,
        1
    )
    .is_ok());
    assert_eq!(
        plan_q8_gemv2_launch(4_042_322_176, 1, usize::MAX, usize::MAX, usize::MAX, 1, 1)
            .unwrap_err(),
        "q8_gemv2 invalid k/n dims"
    );
    assert_eq!(
        plan_q8_gemv2_launch(32, 0, 1024, 32, 32, 32, 32).unwrap_err(),
        "q8_gemv2 invalid k/n dims"
    );
    // Short buffers
    assert_eq!(
        plan_q8_gemv2_launch(64, 128, 128 * 68 - 1, 64, 64, 128, 128).unwrap_err(),
        "q8_gemv2 buffer too short"
    );
    assert_eq!(
        plan_q8_gemv2_launch(64, 128, 128 * 68, 63, 64, 128, 128).unwrap_err(),
        "q8_gemv2 buffer too short"
    );
    assert_eq!(
        plan_q8_gemv2_launch(64, 128, 128 * 68, 64, 63, 128, 128).unwrap_err(),
        "q8_gemv2 buffer too short"
    );
    assert_eq!(
        plan_q8_gemv2_launch(64, 128, 128 * 68, 64, 64, 127, 128).unwrap_err(),
        "q8_gemv2 buffer too short"
    );
    assert_eq!(
        plan_q8_gemv2_launch(64, 128, 128 * 68, 64, 64, 128, 127).unwrap_err(),
        "q8_gemv2 buffer too short"
    );
}
