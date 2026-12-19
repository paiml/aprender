use super::*;

#[test]
fn validate_rmsnorm_q8_0_accepts_valid_and_rejects_all_bad_shapes() {
    assert_eq!(validate_rmsnorm_q8_0(32, 32, 1, 32, 1e-6).expect("ok"), 1);
    assert_eq!(validate_rmsnorm_q8_0(64, 64, 2, 64, 0.0).expect("eps=0"), 2);
    // Bad eps (negative, NaN, inf)
    assert!(validate_rmsnorm_q8_0(32, 32, 1, 32, -1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(32, 32, 1, 32, f32::NAN).is_err());
    assert!(validate_rmsnorm_q8_0(32, 32, 1, 32, f32::INFINITY).is_err());
    // Zero / unaligned x_len (kills x_len == 0 and is_multiple_of mutants)
    assert!(validate_rmsnorm_q8_0(0, 0, 0, 0, 1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(31, 31, 0, 31, 1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(33, 33, 1, 33, 1e-6).is_err());
    // Shorter and longer weight_len (kills != -> < and != -> >)
    assert!(validate_rmsnorm_q8_0(64, 32, 2, 64, 1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(64, 96, 2, 64, 1e-6).is_err());
    // Shorter and longer scales_len (kills != -> < and != -> >)
    assert!(validate_rmsnorm_q8_0(64, 64, 1, 64, 1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(64, 64, 3, 64, 1e-6).is_err());
    // Shorter and longer quants_len (kills != -> < and != -> >)
    assert!(validate_rmsnorm_q8_0(64, 64, 2, 32, 1e-6).is_err());
    assert!(validate_rmsnorm_q8_0(64, 64, 2, 96, 1e-6).is_err());
}

#[test]
fn fused_rmsnorm_q8_0_into_matches_unfused_reference_and_zero_block() {
    let dim = 128;
    let x: Vec<f32> = (0..dim)
        .map(|i| {
            if i < 32 {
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

    let mut scales = vec![0.0f32; dim / Q8_0_BLOCK];
    let mut quants = vec![0i8; dim];
    fused_rmsnorm_q8_0_into(&x, &w, eps, &mut scales, &mut quants).expect("fused ok");

    // Block 0 is all zeros -> fallback scale 1.0 / 127.0 and zero quants
    assert!((scales[0] - 1.0 / 127.0).abs() < 1e-7);
    assert!(quants[..32].iter().all(|&q| q == 0));

    // Unfused reference check
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / dim as f32 + eps).sqrt();
    for blk in 1..(dim / Q8_0_BLOCK) {
        let base = blk * Q8_0_BLOCK;
        let norm: Vec<f32> = (0..Q8_0_BLOCK)
            .map(|k| x[base + k] * inv_rms * w[base + k])
            .collect();
        let max_abs = norm.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let ref_scale = max_abs / 127.0;
        assert!(
            (scales[blk] - ref_scale).abs() < 1e-6,
            "blk {blk} scale mismatch"
        );
        for k in 0..Q8_0_BLOCK {
            let deq = quants[base + k] as f32 * scales[blk];
            assert!((deq - norm[k]).abs() <= ref_scale * 0.55, "blk {blk} k {k}");
        }
    }
}

#[test]
fn fused_rmsnorm_q8_0_4tok_matches_single_and_propagates_errors() {
    let dim = 64;
    let w: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.1).collect();
    let xs: [Vec<f32>; 4] = core::array::from_fn(|t| {
        (0..dim)
            .map(|i| ((i * 17 + t * 11) % 53) as f32 * 0.04 - 1.0)
            .collect()
    });
    let mut scs: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; dim / Q8_0_BLOCK]);
    let mut qss: [Vec<i8>; 4] = core::array::from_fn(|_| vec![0i8; dim]);
    let [s0, s1, s2, s3] = &mut scs;
    let [q0, q1, q2, q3] = &mut qss;
    fused_rmsnorm_q8_0_4tok(
        [&xs[0], &xs[1], &xs[2], &xs[3]],
        &w,
        1e-5,
        [s0, s1, s2, s3],
        [q0, q1, q2, q3],
    )
    .expect("4tok ok");

    for t in 0..4 {
        let mut rs = vec![0.0f32; dim / Q8_0_BLOCK];
        let mut rq = vec![0i8; dim];
        fused_rmsnorm_q8_0_into(&xs[t], &w, 1e-5, &mut rs, &mut rq).expect("1tok ok");
        assert_eq!(scs[t], rs);
        assert_eq!(qss[t], rq);
    }

    // Error propagation on bad 4th token
    let short = vec![0.0f32; dim - 1];
    let mut s_bad = [vec![0.0; 2], vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]];
    let mut q_bad = [
        vec![0i8; dim],
        vec![0i8; dim],
        vec![0i8; dim],
        vec![0i8; dim],
    ];
    let [b0, b1, b2, b3] = &mut s_bad;
    let [qb0, qb1, qb2, qb3] = &mut q_bad;
    assert!(fused_rmsnorm_q8_0_4tok(
        [&xs[0], &xs[1], &xs[2], &short],
        &w,
        1e-5,
        [b0, b1, b2, b3],
        [qb0, qb1, qb2, qb3],
    )
    .is_err());
}
