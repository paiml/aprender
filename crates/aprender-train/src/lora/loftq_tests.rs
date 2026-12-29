use super::*;

fn synthetic_weight(out_dim: usize, in_dim: usize) -> Vec<f32> {
    (0..out_dim * in_dim)
        .map(|idx| {
            let x = idx as f32;
            (x * 0.17).sin() * 0.8 + (x * 0.053).cos() * 0.4
        })
        .collect()
}

#[test]
fn test_default_config_and_validation() {
    let cfg = LoftQConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(
        (cfg.rank, cfg.iterations, cfg.bits, cfg.block_size, cfg.use_nf4),
        (16, 5, 4, 64, true)
    );

    assert!(LoftQConfig { rank: 0, ..Default::default() }.validate().is_err());
    assert!(LoftQConfig { iterations: 0, ..Default::default() }.validate().is_err());
    assert!(LoftQConfig { block_size: 0, ..Default::default() }.validate().is_err());
    for bad_bits in [0, 1, 5, 6, 7, 16] {
        assert!(LoftQConfig { bits: bad_bits, ..Default::default() }.validate().is_err());
    }
    for good_bits in [2, 3, 4, 8] {
        assert!(LoftQConfig { bits: good_bits, ..Default::default() }.validate().is_ok());
    }
}

#[test]
fn test_loftq_nf4_beats_zero_init_retains_codes_and_is_monotonic() {
    let (out_dim, in_dim) = (32, 32);
    let weight = synthetic_weight(out_dim, in_dim);
    let cfg = LoftQConfig::new(8, 5, 4).with_block_size(64).with_seed(123).with_nf4(true);

    let res = loftq_initialize(&weight, out_dim, in_dim, &cfg).expect("loftq nf4");
    assert_eq!((res.out_dim, res.in_dim, res.rank), (out_dim, in_dim, cfg.rank));
    assert_eq!(res.quantized.codes.len(), out_dim * in_dim);
    assert_eq!(res.quantized.dequantize().expect("deq"), res.quantized_weight);
    assert_eq!(res.lora_a.len(), cfg.rank * in_dim);
    assert_eq!(res.lora_b.len(), out_dim * cfg.rank);
    assert_eq!(res.error_history.len(), cfg.iterations);
    assert!(res.final_error < res.initial_error);
    assert!((res.final_error - res.error_history[cfg.iterations - 1]).abs() < 1e-6);

    for pair in res.error_history.windows(2) {
        assert!(pair[1] <= pair[0] + 1e-6);
    }

    let recon = res.reconstruct_default().expect("reconstruct");
    let recomputed_err = frobenius_error(&weight, &recon, None).expect("diff");
    assert!((recomputed_err - res.final_error).abs() < 1e-4);
}

#[test]
fn test_loftq_uniform_bit_widths_and_4_level_2bit() {
    let (out_dim, in_dim) = (24, 24);
    let weight = synthetic_weight(out_dim, in_dim);
    let mut errors = Vec::new();
    for bits in [2_u8, 3, 4, 8] {
        let cfg = LoftQConfig::new(4, 4, bits).with_block_size(32).with_seed(7).with_nf4(false);
        let res = loftq_initialize(&weight, out_dim, in_dim, &cfg).expect("uniform");
        assert!(res.final_error < res.initial_error);
        if bits == 2 {
            let max_code = res.quantized.codes.iter().copied().max().unwrap_or(0);
            assert_eq!(max_code, 3, "2-bit uniform must span 4 levels (0..=3)");
        }
        errors.push((bits, res.final_error));
    }
    assert!(errors[3].1 < errors[0].1);
}

#[test]
fn test_loftq_reconstruct_zero_dim_guards_and_subnormal_weights() {
    let empty = LoftQInitResult {
        out_dim: 0,
        in_dim: 0,
        rank: 0,
        quantized: QuantizedBlockMatrix {
            codes: vec![],
            scales: vec![],
            zero_points: vec![],
            bits: 4,
            block_size: 64,
            use_nf4: true,
        },
        quantized_weight: vec![],
        lora_a: vec![],
        lora_b: vec![],
        initial_error: 0.0,
        final_error: 0.0,
        error_history: vec![],
    };
    assert!(empty.reconstruct(0, 0, 0).is_err());
    assert!(empty.reconstruct(4, 0, 0).is_err());

    let subnormal_w = vec![0.0_f32, 1e-44, 0.0, 5e-45, 1e-44, 0.0, 0.0, 1e-44, 0.0];
    let cfg = LoftQConfig::new(2, 2, 8).with_block_size(64).with_nf4(false);
    let res = loftq_initialize(&subnormal_w, 3, 3, &cfg).expect("subnormal ok");
    assert!(res.initial_error.is_finite() && res.final_error.is_finite());
    assert!(res.quantized_weight.iter().all(|x| x.is_finite()));
    assert!(res.lora_a.iter().all(|x| x.is_finite()));
    assert!(res.lora_b.iter().all(|x| x.is_finite()));
}

#[test]
fn test_loftq_deterministic_and_fail_closed_validation() {
    let weight = synthetic_weight(16, 20);
    let cfg = LoftQConfig::new(4, 3, 4).with_block_size(16).with_seed(2026);
    let a = loftq_initialize(&weight, 16, 20, &cfg).expect("run a");
    let b = loftq_initialize(&weight, 16, 20, &cfg).expect("run b");
    assert_eq!(a, b);

    assert!(loftq_initialize(&[], 0, 8, &cfg).is_err());
    assert!(loftq_initialize(&[], 8, 0, &cfg).is_err());
    assert!(loftq_initialize(&[0.5; 64], 4, 8, &cfg).is_err());
    assert!(loftq_initialize(&[0.5; 64], 8, 8, &LoftQConfig::new(9, 2, 4)).is_err());

    let mut bad = vec![0.5_f32; 64];
    bad[5] = f32::NAN;
    assert!(loftq_initialize(&bad, 8, 8, &cfg).is_err());
}
