use super::*;

#[test]
fn validate_swiglu_q8_0_and_q8_k_accept_valid_and_reject_all_bad_shapes() {
    assert_eq!(validate_swiglu_q8_0([32, 32, 1, 32]).expect("ok"), 1);
    assert_eq!(validate_swiglu_q8_0([64, 64, 2, 64]).expect("ok"), 2);
    assert!(validate_swiglu_q8_0([0, 0, 0, 0]).is_err());
    assert!(validate_swiglu_q8_0([31, 31, 0, 31]).is_err());
    assert!(validate_swiglu_q8_0([33, 33, 1, 33]).is_err());
    // Shorter and longer up, scales, quants
    assert!(validate_swiglu_q8_0([64, 32, 2, 64]).is_err());
    assert!(validate_swiglu_q8_0([64, 96, 2, 64]).is_err());
    assert!(validate_swiglu_q8_0([64, 64, 1, 64]).is_err());
    assert!(validate_swiglu_q8_0([64, 64, 3, 64]).is_err());
    assert!(validate_swiglu_q8_0([64, 64, 2, 32]).is_err());
    assert!(validate_swiglu_q8_0([64, 64, 2, 96]).is_err());

    assert_eq!(validate_swiglu_q8_k([256, 256, 1, 256, 16]).expect("ok"), 1);
    assert_eq!(validate_swiglu_q8_k([512, 512, 2, 512, 32]).expect("ok"), 2);
    assert!(validate_swiglu_q8_k([0, 0, 0, 0, 0]).is_err());
    assert!(validate_swiglu_q8_k([255, 255, 0, 255, 0]).is_err());
    assert!(validate_swiglu_q8_k([257, 257, 1, 257, 16]).is_err());
    // Shorter and longer up, scales, quants, bsums
    assert!(validate_swiglu_q8_k([512, 256, 2, 512, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 768, 2, 512, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 1, 512, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 3, 512, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 2, 256, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 2, 768, 32]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 2, 512, 16]).is_err());
    assert!(validate_swiglu_q8_k([512, 512, 2, 512, 48]).is_err());
}

#[test]
fn fused_swiglu_q8_0_matches_reference_and_kills_mutants() {
    // 2 blocks: block 0 all zero -> fallback scale 1/127; block 1 non-trivial gate/up
    let mut gate = vec![0.0f32; 64];
    let mut up = vec![0.0f32; 64];
    for i in 32..64 {
        gate[i] = ((i * 19 + 5) % 41) as f32 * 0.15 - 3.0;
        up[i] = ((i * 11 + 3) % 29) as f32 * 0.1 - 1.4;
    }
    let (mut sc, mut q) = (vec![0.0f32; 2], vec![0i8; 64]);
    fused_swiglu_q8_0_into(&gate, &up, &mut sc, &mut q).expect("q8_0 ok");
    assert_eq!(sc[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert!(q[..32].iter().all(|&v| v == 0));

    let ref_h: Vec<f32> = (32..64)
        .map(|i| (gate[i] / (1.0 + (-gate[i]).exp())) * up[i])
        .collect();
    let max_abs = ref_h.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let ref_scale = max_abs / 127.0;
    assert_eq!(sc[1].to_bits(), ref_scale.to_bits());
    for (k, &hv) in ref_h.iter().enumerate() {
        let eq = (hv * (127.0 / max_abs))
            .clamp(-127.0, 127.0)
            .round_ties_even() as i8;
        assert_eq!(q[32 + k], eq);
    }

    // Branch pin of `max_abs > 1e-10` using gate=128.0 (fast_exp_f32(-128.0) == 0.0 -> silu(128.0) == 128.0 exact)
    let g128 = vec![128.0f32; 32];
    let u_eq = vec![1e-10_f32 / 128.0; 32];
    let (mut sce, mut qe) = (vec![0.0f32; 1], vec![0i8; 32]);
    fused_swiglu_q8_0_into(&g128, &u_eq, &mut sce, &mut qe).expect("eq ok");
    assert_eq!(sce[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert!(qe.iter().all(|&v| v == 0));

    let above = 1e-10_f32.next_up();
    let u_ab = vec![above / 128.0; 32];
    let (mut sca, mut qa) = (vec![0.0f32; 1], vec![0i8; 32]);
    fused_swiglu_q8_0_into(&g128, &u_ab, &mut sca, &mut qa).expect("above ok");
    assert_eq!(sca[0].to_bits(), (above / 127.0).to_bits());
    assert!(qa.iter().all(|&v| v == 127));

    // Exact round_ties_even (0.5, 1.5, 2.5 -> 0, 2, 2) + negative max-magnitude killing v.abs()
    let mut u_ties = vec![0.0f32; 32];
    u_ties[0] = 127.0 / 128.0;
    u_ties[1] = 0.5 / 128.0;
    u_ties[2] = 1.5 / 128.0;
    u_ties[3] = 2.5 / 128.0;
    let (mut sct, mut qt) = (vec![0.0f32; 1], vec![0i8; 32]);
    fused_swiglu_q8_0_into(&g128, &u_ties, &mut sct, &mut qt).expect("ties ok");
    assert_eq!(sct[0].to_bits(), 1.0f32.to_bits());
    assert_eq!((qt[0], qt[1], qt[2], qt[3]), (127, 0, 2, 2));

    let mut u_neg = vec![1.0f32 / 128.0; 32];
    u_neg[0] = -3.0f32 / 128.0;
    let (mut scn, mut qn) = (vec![0.0f32; 1], vec![0i8; 32]);
    fused_swiglu_q8_0_into(&g128, &u_neg, &mut scn, &mut qn).expect("neg ok");
    assert_eq!(scn[0].to_bits(), (3.0f32 / 127.0).to_bits());
    assert_eq!(qn[0], -127);
    assert!(qn[1..].iter().all(|&v| v == 42));
}

#[test]
fn fused_swiglu_q8_k_matches_reference_bsums_and_kills_mutants() {
    let mut gate = vec![0.0f32; 512];
    let mut up = vec![0.0f32; 512];
    for i in 256..512 {
        gate[i] = ((i * 23 + 7) % 53) as f32 * 0.12 - 3.1;
        up[i] = ((i * 13 + 1) % 37) as f32 * 0.08 - 1.5;
    }
    let (mut sc, mut q, mut b) = (vec![0.0f32; 2], vec![0i8; 512], vec![0i16; 32]);
    fused_swiglu_q8_k_into(&gate, &up, &mut sc, &mut q, &mut b).expect("q8_k ok");
    assert_eq!(sc[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert!(q[..256].iter().all(|&v| v == 0));
    assert!(b[..16].iter().all(|&v| v == 0));

    let ref_h: Vec<f32> = (256..512)
        .map(|i| (gate[i] / (1.0 + (-gate[i]).exp())) * up[i])
        .collect();
    let max_abs = ref_h.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let ref_scale = max_abs / 127.0;
    assert_eq!(sc[1].to_bits(), ref_scale.to_bits());
    for (k, &hv) in ref_h.iter().enumerate() {
        let eq = (hv * (127.0 / max_abs))
            .clamp(-127.0, 127.0)
            .round_ties_even() as i8;
        assert_eq!(q[256 + k], eq);
    }
    for sub in 0..Q8K_BSUMS_PER_SB {
        let eb: i16 = q[256 + sub * 16..256 + (sub + 1) * 16]
            .iter()
            .map(|&v| v as i16)
            .sum();
        assert_eq!(b[16 + sub], eb);
    }

    // Branch pin (1e-10 vs next_up), round_ties_even, and negative max-magnitude
    let g128 = vec![128.0f32; 256];
    let (mut sce, mut qe, mut be) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_swiglu_q8_k_into(
        &g128,
        &vec![1e-10_f32 / 128.0; 256],
        &mut sce,
        &mut qe,
        &mut be,
    )
    .expect("eq ok");
    assert_eq!(sce[0].to_bits(), (1.0f32 / 127.0).to_bits());
    assert_eq!((qe[0], be[0]), (0, 0));

    let above = 1e-10_f32.next_up();
    let (mut sca, mut qa, mut ba) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_swiglu_q8_k_into(&g128, &vec![above / 128.0; 256], &mut sca, &mut qa, &mut ba)
        .expect("above ok");
    assert_eq!(sca[0].to_bits(), (above / 127.0).to_bits());
    assert_eq!((qa[0], ba[0]), (127, 16 * 127));

    let mut u_ties = vec![0.0f32; 256];
    u_ties[0] = 127.0 / 128.0;
    u_ties[1] = 0.5 / 128.0;
    u_ties[2] = 1.5 / 128.0;
    u_ties[3] = 2.5 / 128.0;
    let (mut sct, mut qt, mut bt) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_swiglu_q8_k_into(&g128, &u_ties, &mut sct, &mut qt, &mut bt).expect("ties ok");
    assert_eq!((qt[0], qt[1], qt[2], qt[3]), (127, 0, 2, 2));
    assert_eq!(bt[0], 127 + 2 + 2);

    let mut u_neg = vec![1.0f32 / 128.0; 256];
    u_neg[0] = -3.0f32 / 128.0;
    let (mut scn, mut qn, mut bn) = (vec![0.0f32; 1], vec![0i8; 256], vec![0i16; 16]);
    fused_swiglu_q8_k_into(&g128, &u_neg, &mut scn, &mut qn, &mut bn).expect("neg ok");
    assert_eq!(scn[0].to_bits(), (3.0f32 / 127.0).to_bits());
    assert_eq!(qn[0], -127);
    assert!(qn[1..].iter().all(|&v| v == 42));
    assert_eq!(bn[0], -127 + 15 * 42);
    assert!(bn[1..].iter().all(|&v| v == 16 * 42));
}
