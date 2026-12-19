use super::*;

fn qwen4_35b_cfg() -> Qwen4B2Config {
    Qwen4B2Config::new(2048, 512, 256, 8, 4, 256, 16, 128, 32, 128, 248_320, 1e-6)
        .expect("valid Qwen4-35B-A3B config")
}

#[test]
fn test_config_accepts_qwen4_35b_and_exposes_getters() {
    let cfg = qwen4_35b_cfg();
    assert_eq!(cfg.n_embd(), 2048);
    assert_eq!(cfg.n_ff(), 512);
    assert_eq!(cfg.num_experts(), 256);
    assert_eq!(cfg.top_k(), 8);
    assert_eq!(cfg.n_streams(), 4);
    assert_eq!(cfg.hc_low_rank(), 256);
    assert_eq!(cfg.gdn_nk(), 16);
    assert_eq!(cfg.gdn_dk(), 128);
    assert_eq!(cfg.gdn_nv(), 32);
    assert_eq!(cfg.gdn_dv(), 128);
    assert_eq!(cfg.vocab_size(), 248_320);
    assert_eq!(cfg.rms_eps(), 1e-6);
    // eps == 0.0 is allowed
    let zero_eps = Qwen4B2Config::new(32, 32, 1, 1, 1, 1, 1, 4, 1, 32, 1, 0.0).expect("eps=0 ok");
    assert_eq!(zero_eps.rms_eps(), 0.0);
}

#[test]
fn test_config_rejects_q8_cols_rows_and_expert_bytes_overflow() {
    assert_eq!(
        Qwen4B2Config::new(0, 32, 4, 2, 2, 4, 1, 4, 1, 32, 4, 1e-6).unwrap_err(),
        "moe_gate_up cols invalid"
    );
    assert_eq!(
        Qwen4B2Config::new(48, 32, 4, 2, 2, 4, 1, 4, 1, 32, 4, 1e-6).unwrap_err(),
        "moe_gate_up cols invalid"
    );
    assert_eq!(
        Qwen4B2Config::new(4_042_322_176, 32, 4, 2, 2, 4, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "moe_gate_up cols invalid"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 0, 4, 2, 2, 4, 1, 4, 1, 32, 4, 1e-6).unwrap_err(),
        "moe_gate_up rows must be positive"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 48, 4, 2, 2, 4, 1, 4, 1, 32, 4, 1e-6).unwrap_err(),
        "moe_down cols invalid"
    );
    // Exact Q8_0 expert_bytes overflow: n_embd=65536 => row_bytes=69632; 61664*69632 <= u32::MAX, 61696*69632 overflows
    assert!(Qwen4B2Config::new(65_536, 61_664, 4, 2, 1, 1, 1, 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(65_536, 61_696, 4, 2, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "moe_gate_up expert_bytes overflow"
    );
}

#[test]
fn test_config_rejects_moe_and_hc_bounds() {
    assert_eq!(
        Qwen4B2Config::new(32, 32, 0, 1, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid MoE num_experts/top_k"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 0, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid MoE num_experts/top_k"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 5, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid MoE num_experts/top_k"
    );
    assert!(Qwen4B2Config::new(32, 32, 65_535, 65_535, 1, 1, 1, 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 65_536, 65_536, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid MoE num_experts/top_k"
    );
    // top_k * n_ff exact boundary: 65535 * 65536 = 4_294_901_760 (ok) vs 65535 * 65568 overflows u32
    assert!(Qwen4B2Config::new(32, 65_536, 65_535, 65_535, 1, 1, 1, 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 65_568, 65_535, 65_535, 1, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "top_k * n_ff overflow"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 0, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid HC n_streams/hc_low_rank"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 0, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid HC n_streams/hc_low_rank"
    );
    assert!(Qwen4B2Config::new(32, 32, 4, 2, 2, u32::MAX - 2, 1, 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 2, u32::MAX - 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid HC n_streams/hc_low_rank"
    );
    // n_streams * n_embd exact boundary: 134_217_727 * 32 = 4_294_967_264 (ok) vs 134_217_728 * 32 overflows u32
    assert!(Qwen4B2Config::new(32, 32, 4, 2, 134_217_727, 1, 1, 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 134_217_728, 1, 1, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "HC stream dims overflow"
    );
}

#[test]
fn test_config_rejects_gdn_vocab_and_eps_bounds() {
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 0, 4, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nk/dk"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 0, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nk/dk"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 6, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nk/dk"
    );
    assert!(Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, (1 << 30) - 4, 1, 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 1 << 30, 1, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nk/dk"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 0, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nv/dv"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 0, 1, 1e-6).unwrap_err(),
        "invalid GDN nv/dv"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 48, 1, 1e-6).unwrap_err(),
        "invalid GDN nv/dv"
    );
    assert!(Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 65_535 * 32, 1, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 65_536 * 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nv/dv"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 134_217_728, 32, 1, 1e-6).unwrap_err(),
        "invalid GDN nv/dv"
    );
    // vocab_size * n_embd * 2 <= u32::MAX (for n_embd=32, max vocab = 67_108_863)
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 0, 1e-6).unwrap_err(),
        "invalid vocab_size"
    );
    assert!(Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 67_108_863, 1e-6).is_ok());
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 67_108_864, 1e-6).unwrap_err(),
        "invalid vocab_size"
    );
    // rms_eps
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 1, -1e-6).unwrap_err(),
        "rms_eps must be finite and non-negative"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 1, f32::NAN).unwrap_err(),
        "rms_eps must be finite and non-negative"
    );
    assert_eq!(
        Qwen4B2Config::new(32, 32, 4, 2, 1, 1, 1, 4, 1, 32, 1, f32::INFINITY).unwrap_err(),
        "rms_eps must be finite and non-negative"
    );
}

#[test]
fn test_select_b2_q8_gemv_kernel_threshold() {
    assert_eq!(select_b2_q8_gemv_kernel(1), "qwen4_q8_0_gemv2_1warp");
    assert_eq!(select_b2_q8_gemv_kernel(128), "qwen4_q8_0_gemv2_1warp");
    assert_eq!(select_b2_q8_gemv_kernel(129), "qwen4_q8_0_gemv2_4warp");
    assert_eq!(select_b2_q8_gemv_kernel(2048), "qwen4_q8_0_gemv2_4warp");
}

#[test]
fn test_validate_b2_moe_routing_and_buffer_lens() {
    let cfg = Qwen4B2Config::new(64, 32, 8, 2, 3, 16, 2, 4, 4, 32, 10, 1e-6).expect("cfg");
    assert!(validate_b2_moe_routing(&[0, 7], &[0.6, 0.4], &cfg).is_ok());
    assert!(validate_b2_moe_routing(&[3, u32::MAX], &[1.0, 0.0], &cfg).is_ok());
    assert_eq!(
        validate_b2_moe_routing(&[0], &[0.6, 0.4], &cfg).unwrap_err(),
        "routing slice length must equal top_k"
    );
    assert_eq!(
        validate_b2_moe_routing(&[0, 1], &[0.6], &cfg).unwrap_err(),
        "routing slice length must equal top_k"
    );
    assert_eq!(
        validate_b2_moe_routing(&[0, 8], &[0.6, 0.4], &cfg).unwrap_err(),
        "routing expert id out of range"
    );
    assert_eq!(
        validate_b2_moe_routing(&[0, 1], &[0.6, f32::NAN], &cfg).unwrap_err(),
        "routing weights must be finite"
    );
    assert_eq!(
        validate_b2_moe_routing(&[0, 1], &[f32::INFINITY, 0.4], &cfg).unwrap_err(),
        "routing weights must be finite"
    );
    // Buffer len validators
    assert!(check_init_streams_lens(64, 192, &cfg).is_ok());
    assert_eq!(
        check_init_streams_lens(63, 192, &cfg).unwrap_err(),
        "init_streams buffer too short"
    );
    assert_eq!(
        check_init_streams_lens(64, 191, &cfg).unwrap_err(),
        "init_streams buffer too short"
    );
    assert!(check_lm_head_lens(64, 640, 10, 1, &cfg).is_ok());
    assert_eq!(
        check_lm_head_lens(63, 640, 10, 1, &cfg).unwrap_err(),
        "lm_head_argmax buffer too short"
    );
    assert_eq!(
        check_lm_head_lens(64, 639, 10, 1, &cfg).unwrap_err(),
        "lm_head_argmax buffer too short"
    );
    assert_eq!(
        check_lm_head_lens(64, 640, 9, 1, &cfg).unwrap_err(),
        "lm_head_argmax buffer too short"
    );
    assert_eq!(
        check_lm_head_lens(64, 640, 10, 0, &cfg).unwrap_err(),
        "lm_head_argmax buffer too short"
    );
}

#[test]
fn test_plan_b2_layer_kernels_exact_specs_35b_and_non_aligned() {
    let p = plan_b2_layer_kernels(&qwen4_35b_cfg());
    assert_eq!(
        p.init_streams,
        Qwen4B2KernelSpec {
            name: "qwen4_init_streams",
            grid: (32, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.per_stream_rms,
        Qwen4B2KernelSpec {
            name: "qwen4_per_stream_rms_norm",
            grid: (4, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 32
        }
    );
    assert_eq!(
        p.hc_post_down,
        Qwen4B2KernelSpec {
            name: "qwen4_hc_post_down",
            grid: (2, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.hc_stream_mix,
        Qwen4B2KernelSpec {
            name: "qwen4_hc_stream_mix_sum",
            grid: (8, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.q8_gemv2,
        Qwen4B2KernelSpec {
            name: "qwen4_q8_0_gemv2_4warp",
            grid: (512, 1, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.q8_gemv2_small_n,
        Qwen4B2KernelSpec {
            name: "qwen4_q8_0_gemv2_1warp",
            grid: (256, 1, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.gdn_decode2,
        Qwen4B2KernelSpec {
            name: "qwen4_fused_gdn_decode2_tiled",
            grid: (32, 4, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.moe_gate_up2,
        Qwen4B2KernelSpec {
            name: "qwen4_moe_indirect_gate_up_swiglu2_q8_0",
            grid: (128, 8, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.moe_down_shared2,
        Qwen4B2KernelSpec {
            name: "qwen4_moe_indirect_down_shared2_q8_0",
            grid: (512, 1, 1),
            block: (128, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.shexp_gate_up2,
        Qwen4B2KernelSpec {
            name: "qwen4_shexp_gate_up_swiglu2_q8_0",
            grid: (512, 1, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 0
        }
    );
    assert_eq!(
        p.lm_head_bf16,
        Qwen4B2KernelSpec {
            name: "qwen4_bf16_gemv",
            grid: (248_320, 1, 1),
            block: (32, 1, 1),
            shared_mem_bytes: 128
        }
    );
    assert_eq!(
        p.device_argmax,
        Qwen4B2KernelSpec {
            name: "qwen4_device_argmax",
            grid: (1, 1, 1),
            block: (256, 1, 1),
            shared_mem_bytes: 3072
        }
    );

    // Non-multiple-of-256 case to pin div_ceil and distinguish operands
    let small = Qwen4B2Config::new(96, 64, 12, 3, 3, 255, 4, 8, 7, 96, 17, 1e-5).expect("small");
    let ps = plan_b2_layer_kernels(&small);
    assert_eq!(ps.init_streams.grid, (2, 1, 1)); // (3*96)=288 -> ceil(288/256)=2
    assert_eq!(ps.hc_post_down.grid, (2, 1, 1)); // (255+3)=258 -> ceil(258/256)=2
    assert_eq!(ps.hc_stream_mix.grid, (1, 1, 1)); // ceil(96/256)=1
    assert_eq!(ps.q8_gemv2.grid, (24, 1, 1));
    assert_eq!(ps.q8_gemv2_small_n.grid, (255, 1, 1));
    assert_eq!(ps.gdn_decode2.grid, (7, 3, 1));
    assert_eq!(ps.moe_gate_up2.grid, (16, 3, 1));
    assert_eq!(ps.moe_down_shared2.grid, (24, 1, 1));
    assert_eq!(ps.shexp_gate_up2.grid, (64, 1, 1));
    assert_eq!(ps.lm_head_bf16.grid, (17, 1, 1));
}
