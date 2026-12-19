//! Default-build (no CUDA feature required) external crate wiring test for Q4-CUDA-08f (#8079).

use realizar::qwen4_b2_plan::{
    check_init_streams_lens, check_lm_head_lens, plan_b2_layer_kernels, select_b2_q8_gemv_kernel,
    validate_b2_moe_routing, Qwen4B2Config, QWEN4_B2_MAX_Q8_K, QWEN4_B2_SMALL_N_MAX,
};

#[test]
fn test_qwen4_b2_plan_public_crate_wiring() {
    assert_eq!(QWEN4_B2_MAX_Q8_K, 4_042_322_144);
    assert_eq!(QWEN4_B2_SMALL_N_MAX, 128);
    assert_eq!(select_b2_q8_gemv_kernel(128), "qwen4_q8_0_gemv2_1warp");
    assert_eq!(select_b2_q8_gemv_kernel(129), "qwen4_q8_0_gemv2_4warp");

    let cfg = Qwen4B2Config::new(2048, 512, 256, 8, 4, 256, 16, 128, 32, 128, 248_320, 1e-6)
        .expect("Qwen4-35B-A3B config");
    let plan = plan_b2_layer_kernels(&cfg);
    assert_eq!(plan.init_streams.name, "qwen4_init_streams");
    assert_eq!(plan.gdn_decode2.name, "qwen4_fused_gdn_decode2_tiled");
    assert_eq!(plan.lm_head_bf16.grid, (248_320, 1, 1));
    assert_eq!(plan.device_argmax.shared_mem_bytes, 3072);

    assert!(validate_b2_moe_routing(&[0, 1, 2, 3, 4, 5, 6, 7], &[0.125; 8], &cfg).is_ok());
    assert!(check_init_streams_lens(2048, 8192, &cfg).is_ok());
    assert!(check_lm_head_lens(2048, 248_320 * 2048, 248_320, 1, &cfg).is_ok());
}
