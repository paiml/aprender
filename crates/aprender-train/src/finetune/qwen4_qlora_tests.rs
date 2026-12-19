use super::*;

#[test]
fn qwen4_qlora_config_default_and_domain_validation() {
    let def = Qwen4QloraConfig::qwen4_contract_default();
    assert_eq!(def.batch_tokens(), 512);
    assert_eq!(def.out_dim(), 2048);
    assert_eq!(def.in_dim(), 2048);
    assert_eq!(def.lora_rank(), 16);
    assert!((def.lora_alpha() - 32.0).abs() < 1e-6);
    assert!((def.lr() - 2e-4).abs() < 1e-9);
    assert_eq!(def.steps(), 50);

    let rebuilt = Qwen4QloraConfig::new(512, 2048, 2048, 16, 32.0, 2e-4, 50).expect("valid");
    assert_eq!(rebuilt, def);

    // Exact inclusive bounds: 1 and 65_535 accepted.
    assert!(Qwen4QloraConfig::new(1, 1, 64, 1, 1.0, 1e-6, 1).is_ok());
    assert!(Qwen4QloraConfig::new(65_535, 64, 64, 65_535, 16.0, 1e-3, 1).is_ok());

    // Every invalid boundary must return Err.
    assert!(Qwen4QloraConfig::new(0, 64, 64, 8, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(65_536, 64, 64, 8, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 0, 64, 8, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 0, 8, 16.0, 1e-3, 10).is_err());
    // in_dim = 32 is a multiple of 32 but NOT 64 (kills `is_multiple_of(64) -> (32)`).
    assert!(Qwen4QloraConfig::new(4, 64, 32, 8, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 60, 8, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 0, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 65_536, 16.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 0.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, -1.0, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, f32::NAN, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, f32::INFINITY, 1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 16.0, 0.0, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 16.0, -1e-3, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 16.0, f32::NAN, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 16.0, f32::INFINITY, 10).is_err());
    assert!(Qwen4QloraConfig::new(4, 64, 64, 8, 16.0, 1e-3, 0).is_err());
}

#[test]
fn validate_qwen4_qlora_inputs_refuses_overflow_and_mismatches_before_alloc() {
    let cfg = Qwen4QloraConfig::new(4, 32, 64, 8, 16.0, 1e-2, 5).expect("cfg");
    assert_eq!(
        validate_qwen4_qlora_inputs(&cfg, 32 * 32, 32, 4 * 64, 4 * 32),
        Ok((8 * 64, 32 * 8))
    );
    // Slice length mismatches refused before any allocation.
    assert!(validate_qwen4_qlora_inputs(&cfg, 32 * 32 - 1, 32, 4 * 64, 4 * 32).is_err());
    assert!(validate_qwen4_qlora_inputs(&cfg, 32 * 32, 31, 4 * 64, 4 * 32).is_err());
    assert!(validate_qwen4_qlora_inputs(&cfg, 32 * 32, 32, 4 * 64 - 1, 4 * 32).is_err());
    assert!(validate_qwen4_qlora_inputs(&cfg, 32 * 32, 32, 4 * 64, 4 * 32 - 1).is_err());
    // Unbounded out_dim / in_dim u32 adapter overflow refused cleanly (prevents OOM).
    let huge_b = Qwen4QloraConfig::new(1, 131_072, 64, 65_535, 16.0, 1e-2, 1).expect("cfg");
    assert_eq!(
        validate_qwen4_qlora_inputs(&huge_b, 0, 0, 0, 0),
        Err("LoRA B element count overflows u32")
    );
    let huge_a = Qwen4QloraConfig::new(1, 1, 131_072, 65_535, 16.0, 1e-2, 1).expect("cfg");
    assert_eq!(
        validate_qwen4_qlora_inputs(&huge_a, 0, 0, 0, 0),
        Err("LoRA A element count overflows u32")
    );
}

#[test]
fn estimate_qwen4_qlora_memory_matches_hand_computed_bytes() {
    let cfg = Qwen4QloraConfig::new(4, 32, 64, 8, 16.0, 1e-2, 50).expect("cfg");
    let mem = estimate_qwen4_qlora_memory(&cfg);
    // frozen_base = 32 * 32 + 32 * 1 * 4 = 1024 + 128 = 1152
    assert_eq!(mem.frozen_base_bytes, 1152);
    // adapter = (8*64 + 32*8) * 4 = (512 + 256) * 4 = 3072
    assert_eq!(mem.adapter_bytes, 3072);
    // optimizer = 3 * 3072 = 9216
    assert_eq!(mem.optimizer_bytes, 9216);
    // activations = (2*4*64 + 3*4*32 + 2*4*8)*4 + (32*64 + 4*64 + 4*32)*2 = 3840 + 4864 = 8704
    assert_eq!(mem.activation_bytes, 8704);
    assert_eq!(mem.peak_vram_bytes, 1152 + 3072 + 9216 + 8704);

    // Distinct large Qwen4 layer (512, 2048, 2048, 16) matches estimate_tc_qlora_vram_bytes (37,027,840 B).
    let def_mem = estimate_qwen4_qlora_memory(&Qwen4QloraConfig::qwen4_contract_default());
    assert_eq!(def_mem.peak_vram_bytes, 37_027_840);

    // Extreme u32 dims overflow u64 in activation_bytes & peak_vram_bytes and must saturate to u64::MAX
    // (kills mutating `unwrap_or(u64::MAX)` -> `unwrap_or(0)`).
    let huge_cfg =
        Qwen4QloraConfig::new(1, u32::MAX, u32::MAX & !63, 1, 1.0, 1e-3, 1).expect("huge");
    let huge_mem = estimate_qwen4_qlora_memory(&huge_cfg);
    assert_eq!(huge_mem.activation_bytes, u64::MAX);
    assert_eq!(huge_mem.peak_vram_bytes, u64::MAX);
}

#[test]
fn telemetry_serializes_required_contract_fields() {
    let t = Qwen4QloraTelemetry {
        backend: "cuda",
        steps_completed: 2,
        elapsed_s: 0.5,
        steps_per_sec: 4.0,
        non_pad_tok_per_sec: 2048.0,
        loss_initial: 1.0,
        loss_final: 0.2,
        loss_curve: vec![1.0, 0.2],
        peak_vram_bytes: 16_512,
        adapter_bytes: 3072,
        frozen_base_bit_exact: true,
    };
    let json = serde_json::to_string(&t).expect("serialize");
    for key in [
        "\"backend\":\"cuda\"",
        "\"steps_completed\":2",
        "\"steps_per_sec\":4.0",
        "\"non_pad_tok_per_sec\":2048.0",
        "\"loss_initial\":1.0",
        "\"loss_final\":0.2",
        "\"peak_vram_bytes\":16512",
        "\"adapter_bytes\":3072",
        "\"frozen_base_bit_exact\":true",
    ] {
        assert!(json.contains(key), "missing {key} in {json}");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn run_qwen4_qlora_cuda_refuses_honestly_without_cuda_feature() {
    let cfg = Qwen4QloraConfig::new(4, 32, 64, 8, 16.0, 1e-2, 5).expect("cfg");
    let err = run_qwen4_qlora_cuda(&cfg, &[], &[], &[], &[]).expect_err("must refuse");
    assert!(err.contains("--features cuda"), "{err}");
}

#[cfg(feature = "cuda")]
#[ignore = "requires CUDA GPU"]
#[test]
fn run_qwen4_qlora_cuda_produces_converged_telemetry_on_gpu() {
    use trueno_gpu::kernels::{NF4_BLOCK_SIZE, NF4_LUT};
    let cfg = Qwen4QloraConfig::new(4, 32, 64, 8, 16.0, 1e-2, 50).expect("cfg");
    let (m, n, k) = (4usize, 32usize, 64usize);
    let w_raw: Vec<f32> = (0..n * k).map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.05).collect();
    let num_blocks = k / NF4_BLOCK_SIZE;
    let mut w_nf4 = vec![0u8; n * (k / 2)];
    let mut scales = vec![0.0f32; n * num_blocks];
    for row in 0..n {
        for blk in 0..num_blocks {
            let base = row * k + blk * NF4_BLOCK_SIZE;
            let absmax = w_raw[base..base + NF4_BLOCK_SIZE]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()))
                .max(1e-8);
            scales[row * num_blocks + blk] = absmax;
            for j in 0..(NF4_BLOCK_SIZE / 2) {
                let mut q = [0u8; 2];
                for p in 0..2 {
                    let v = w_raw[base + 2 * j + p] / absmax;
                    let (idx, _) = NF4_LUT
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| ((*a - v).abs()).total_cmp(&((*b - v).abs())))
                        .expect("LUT");
                    q[p] = idx as u8;
                }
                w_nf4[row * (k / 2) + blk * (NF4_BLOCK_SIZE / 2) + j] =
                    (q[0] & 0xF) | ((q[1] & 0xF) << 4);
            }
        }
    }
    let x: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 3) % 19) as f32 - 9.0) * 0.1).collect();
    let target: Vec<f32> = (0..m * n).map(|i| (((i * 11 + 2) % 13) as f32 - 6.0) * 0.15).collect();

    let t = run_qwen4_qlora_cuda(&cfg, &w_nf4, &scales, &x, &target).expect("cuda qlora");
    assert_eq!(t.backend, "cuda");
    assert_eq!(t.steps_completed, 50);
    assert_eq!(t.loss_curve.len(), 50);
    assert!(t.loss_final < t.loss_initial * 0.25, "loss did not converge: {:?}", t);
    assert!(t.steps_per_sec > 0.0 && t.non_pad_tok_per_sec > 0.0);
    assert!(t.frozen_base_bit_exact);
    assert_eq!(t.peak_vram_bytes, estimate_qwen4_qlora_memory(&cfg).peak_vram_bytes);
}
