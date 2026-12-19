use super::*;

#[test]
fn validate_rmsnorm_q8_k_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(
        validate_rmsnorm_q8_k([256, 256, 1, 256, 16], 1e-6).expect("ok"),
        1
    );
    assert_eq!(
        validate_rmsnorm_q8_k([512, 512, 2, 512, 32], 0.0).expect("eps=0"),
        2
    );
    // Bad eps
    assert!(validate_rmsnorm_q8_k([256, 256, 1, 256, 16], -1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([256, 256, 1, 256, 16], f32::NAN).is_err());
    assert!(validate_rmsnorm_q8_k([256, 256, 1, 256, 16], f32::INFINITY).is_err());
    // Zero / unaligned x_len
    assert!(validate_rmsnorm_q8_k([0, 0, 0, 0, 0], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([255, 255, 0, 255, 0], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([257, 257, 1, 257, 16], 1e-6).is_err());
    // Shorter and longer weight, scales, quants, bsums (kills != -> < and != -> >)
    assert!(validate_rmsnorm_q8_k([512, 256, 2, 512, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 768, 2, 512, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 1, 512, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 3, 512, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 2, 256, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 2, 768, 32], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 2, 512, 16], 1e-6).is_err());
    assert!(validate_rmsnorm_q8_k([512, 512, 2, 512, 48], 1e-6).is_err());
}

#[test]
fn fused_rmsnorm_q8_k_into_matches_unfused_reference_and_bsums() {
    let dim = 512;
    let x: Vec<f32> = (0..dim)
        .map(|i| {
            if i < 256 {
                0.0
            } else {
                ((i * 29 + 7) % 97) as f32 * 0.05 - 2.4
            }
        })
        .collect();
    let w: Vec<f32> = (0..dim)
        .map(|i| 0.5 + ((i * 13) % 31) as f32 * 0.04)
        .collect();
    let eps = 1e-6f32;

    let mut scales = vec![0.0f32; dim / QK_K];
    let mut quants = vec![0i8; dim];
    let mut bsums = vec![0i16; (dim / QK_K) * Q8K_BSUMS_PER_SB];
    fused_rmsnorm_q8_k_into(&x, &w, eps, &mut scales, &mut quants, &mut bsums).expect("fused ok");

    // Super-block 0 is all zeros -> fallback scale 1/127, zero quants, zero bsums
    assert_eq!(scales[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert!(quants[..256].iter().all(|&q| q == 0));
    assert!(bsums[..16].iter().all(|&b| b == 0));

    // Super-block 1 matches unfused reference and exact bsums
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / dim as f32 + eps).sqrt();
    let norm: Vec<f32> = (256..512).map(|i| x[i] * inv_rms * w[i]).collect();
    let max_abs = norm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let ref_scale = max_abs / 127.0;
    assert!(scales[1].to_bits().abs_diff(ref_scale.to_bits()) <= 2);
    for (k, &nv) in norm.iter().enumerate() {
        let deq = quants[256 + k] as f32 * scales[1];
        assert!((deq - nv).abs() <= ref_scale * 0.55);
    }
    for sub in 0..Q8K_BSUMS_PER_SB {
        let expected_bsum: i16 = quants[256 + sub * 16..256 + (sub + 1) * 16]
            .iter()
            .map(|&q| q as i16)
            .sum();
        assert_eq!(bsums[16 + sub], expected_bsum);
    }
}

#[test]
fn fused_rmsnorm_q8_k_4tok_matches_single_and_propagates_all_slot_errors() {
    let dim = 256;
    let w: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.1).collect();
    let xs: [Vec<f32>; 4] = core::array::from_fn(|t| {
        (0..dim)
            .map(|i| ((i * 17 + t * 11) % 53) as f32 * 0.04 - 1.0)
            .collect()
    });
    let mut scs: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; 1]);
    let mut qss: [Vec<i8>; 4] = core::array::from_fn(|_| vec![0i8; dim]);
    let mut bss: [Vec<i16>; 4] = core::array::from_fn(|_| vec![0i16; 16]);
    let ([s0, s1, s2, s3], [q0, q1, q2, q3], [b0, b1, b2, b3]) = (&mut scs, &mut qss, &mut bss);
    fused_rmsnorm_q8_k_4tok(
        [&xs[0], &xs[1], &xs[2], &xs[3]],
        &w,
        1e-5,
        [s0, s1, s2, s3],
        [q0, q1, q2, q3],
        [b0, b1, b2, b3],
    )
    .expect("4tok ok");

    for t in 0..4 {
        let (mut rs, mut rq, mut rb) = (vec![0.0f32; 1], vec![0i8; dim], vec![0i16; 16]);
        fused_rmsnorm_q8_k_into(&xs[t], &w, 1e-5, &mut rs, &mut rq, &mut rb).expect("1tok ok");
        assert_eq!(scs[t], rs);
        assert_eq!(qss[t], rq);
        assert_eq!(bss[t], rb);
    }

    let short = vec![0.0f32; dim - 1];
    let bad_cases: [[&[f32]; 4]; 4] = [
        [&short, &xs[1], &xs[2], &xs[3]],
        [&xs[0], &short, &xs[2], &xs[3]],
        [&xs[0], &xs[1], &short, &xs[3]],
        [&xs[0], &xs[1], &xs[2], &short],
    ];
    for case in bad_cases {
        let mut s_bad: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; 1]);
        let mut q_bad: [Vec<i8>; 4] = core::array::from_fn(|_| vec![0i8; dim]);
        let mut b_bad: [Vec<i16>; 4] = core::array::from_fn(|_| vec![0i16; 16]);
        let ([s0, s1, s2, s3], [q0, q1, q2, q3], [b0, b1, b2, b3]) =
            (&mut s_bad, &mut q_bad, &mut b_bad);
        assert!(fused_rmsnorm_q8_k_4tok(
            case,
            &w,
            1e-5,
            [s0, s1, s2, s3],
            [q0, q1, q2, q3],
            [b0, b1, b2, b3],
        )
        .is_err());
    }
}

#[test]
fn fused_rmsnorm_q8_k_kills_eps_ulp_threshold_and_ties_even_mutants() {
    let x1 = vec![1.0f32; 256];
    let w1 = vec![1.0f32; 256];
    // F1: eps = 3.0 -> inv_rms = 0.5, scale = 0.5 / 127.0 (bit-exact)
    let (mut sc1, mut q1, mut b1) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_rmsnorm_q8_k_into(&x1, &w1, 3.0, &mut sc1, &mut q1, &mut b1).expect("eps ok");
    assert_eq!(sc1[0].to_bits(), (0.5f32 / 127.0).to_bits());
    assert_eq!(b1[0], 16 * 127);

    // F2: ULP-exact pin of `max_abs > 1e-10` (exact 1e-10_f32 vs 1e-10_f32.next_up())
    let w_exact = vec![1e-10_f32; 256];
    let (mut sce, mut qe, mut be) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_rmsnorm_q8_k_into(&x1, &w_exact, 0.0, &mut sce, &mut qe, &mut be).expect("exact ok");
    assert_eq!(sce[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert_eq!(qe[0], 0);
    assert_eq!(be[0], 0);

    let above_val = 1e-10_f32.next_up();
    let w_above = vec![above_val; 256];
    let (mut sca, mut qa, mut ba) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_rmsnorm_q8_k_into(&x1, &w_above, 0.0, &mut sca, &mut qa, &mut ba).expect("above ok");
    assert_eq!(sca[0].to_bits(), (above_val / 127.0).to_bits());
    assert_eq!(qa[0], 127);
    assert_eq!(ba[0], 16 * 127);

    // F3: exact half-way ties (0.5, 1.5, 2.5) with power-of-two inv_rms = 1/32 (ss/256 + eps = 1024)
    let mut x3 = vec![0.0f32; 256];
    x3[0] = 127.0;
    x3[1] = 0.5;
    x3[2] = 1.5;
    x3[3] = 2.5;
    let eps_exact = 1024.0 - 16137.75 / 256.0; // exact in IEEE-754 f32 (div by 1024)
    let (mut sc3, mut q3, mut b3) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_rmsnorm_q8_k_into(&x3, &w1, eps_exact, &mut sc3, &mut q3, &mut b3).expect("ties ok");
    assert_eq!(q3[0], 127);
    assert_eq!(q3[1], 0);
    assert_eq!(q3[2], 2);
    assert_eq!(q3[3], 2);
    assert_eq!(b3[0], 127 + 2 + 2);

    // F4: negative largest-magnitude element kills dropping `.abs()` on `max_abs`
    let mut x4 = vec![1.0f32; 256];
    x4[0] = -3.0;
    let (mut sc4, mut q4, mut b4) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_rmsnorm_q8_k_into(&x4, &w1, 0.0, &mut sc4, &mut q4, &mut b4).expect("neg max ok");
    let inv_rms4 = 1.0f32 / (264.0f32 / 256.0f32).sqrt();
    let expected_sc4 = (3.0f32 * inv_rms4) / 127.0f32;
    assert_eq!(sc4[0].to_bits(), expected_sc4.to_bits());
    assert_eq!(q4[0], -127);
    assert!(q4[1..].iter().all(|&q| q == 42));
    assert_eq!(b4[0], -127 + 15 * 42);
    assert!(b4[1..].iter().all(|&b| b == 16 * 42));
}
