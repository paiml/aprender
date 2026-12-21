use super::{fused_q5k_dot, fused_q5k_dot_simd, Q5K_AVX2_CALLS, Q5K_QUERIED_FEATURES};
use crate::quantize::types::QK_K;

const SB: usize = 176;

fn reset_calls() {
    Q5K_AVX2_CALLS.with(|c| c.set(0));
    Q5K_QUERIED_FEATURES.with(|f| f.set([None, None]));
}

fn avx2_calls() -> usize {
    Q5K_AVX2_CALLS.with(core::cell::Cell::get)
}

fn queried_features() -> [Option<&'static str>; 2] {
    Q5K_QUERIED_FEATURES.with(core::cell::Cell::get)
}

fn has_avx2_fma() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && crate::isa::permits("avx2")
        && crate::isa::permits("fma")
}

#[test]
fn q5k_avx2_matches_scalar_across_superblock_counts() {
    // Runs all parity assertions on every x86_64 host (AVX2+FMA or scalar fallback).
    for nsb in [0usize, 1, 2, 3, 4] {
        let mut data = vec![0u8; nsb * SB];
        for s in 0..nsb {
            let b = s * SB;
            data[b] = 0x00;
            data[b + 1] = 0x38; // d = 0.5
            data[b + 2] = 0x00;
            data[b + 3] = 0x34; // dmin = 0.25
            for j in 4..SB {
                data[b + j] = ((s * 53 + j * 37 + 19) & 0xFF) as u8;
            }
        }
        let act: Vec<f32> = (0..nsb * QK_K)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.125)
            .collect();
        reset_calls();
        let got = fused_q5k_dot_simd(&data, &act).unwrap();
        assert_eq!(avx2_calls(), usize::from(has_avx2_fma()), "nsb={nsb}");
        let want = fused_q5k_dot(&data, &act).unwrap();
        let tol = 1e-5_f32 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "nsb={nsb}: got={got} want={want}"
        );
    }
}

#[test]
fn q5k_avx2_hand_computed_literal_and_isolated_qh_bits_0_to_7() {
    // Single superblock: d = 1.0 (0x3C00), dmin = 0.5 (0x3800).
    let mut sb = [0u8; SB];
    sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    sb[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
    sb[4..16].copy_from_slice(&[
        0x41, 0x82, 0xC3, 0x44, 0x01, 0x02, 0x03, 0x04, 0x11, 0x22, 0x33, 0x44,
    ]);
    // Pure dmin test (qs = 0, qh = 0, act = 1.0):
    // sum_{sub=0..8} (-0.5 * min[sub] * 32) = -16 * (1+2+3+4+1+2+3+4) = -320.0.
    let ones = [1.0f32; QK_K];
    reset_calls();
    let dmin_only = fused_q5k_dot_simd(&sb, &ones).unwrap();
    assert_eq!(avx2_calls(), usize::from(has_avx2_fma()));
    assert_eq!(dmin_only.to_bits(), (-320.0_f32).to_bits());

    // Isolate each of the 8 qh bit positions (sub = 0..8) on lane l = sub * 3 + 1:
    // toggling bit `sub` in qh[l] adds +16.0 * d * sc[sub] * 1.0 to the dot product.
    let sc_expected = [1.0f32, 2.0, 3.0, 4.0, 17.0, 34.0, 51.0, 20.0];
    for sub in 0..8usize {
        let mut sb_bit = sb;
        let l = sub * 3 + 1;
        sb_bit[16 + l] = 1u8 << sub;
        let got = fused_q5k_dot_simd(&sb_bit, &ones).unwrap();
        let expected = -320.0 + 16.0 * sc_expected[sub];
        assert_eq!(got.to_bits(), expected.to_bits(), "qh bit sub={sub}");
    }
}

#[test]
fn q5k_avx2_fma_rounding_hsum_order_and_special_inputs() {
    // 1. 0-ULP FMA-vs-mul+add killer #1 (0xc774_75ca vs unfused 0xc774_75cc).
    let mut sb_fma = [0u8; SB];
    sb_fma[0..2].copy_from_slice(&0x34CDu16.to_le_bytes()); // d = 0.30004883
    sb_fma[2..4].copy_from_slice(&0x3266u16.to_le_bytes()); // dmin = 0.19995117
    for j in 4..SB {
        sb_fma[j] = ((j * 41 + 7) & 0xFF) as u8;
    }
    let mut act_fma = [0.0f32; QK_K];
    for (i, slot) in act_fma.iter_mut().enumerate() {
        *slot = ((i as f32) * 0.137_123 - 17.3) * if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let got_fma = fused_q5k_dot_simd(&sb_fma, &act_fma).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_fma.to_bits(), 0xc774_75ca);
    } else {
        assert_eq!(
            got_fma.to_bits(),
            fused_q5k_dot(&sb_fma, &act_fma).unwrap().to_bits()
        );
    }

    // 2. 0-ULP FMA/FNMADD killer #2 (seed=17): kills fmadd(q2,a2) (0x43b3_8260),
    //    fnmadd0 (0x43b3_8260), and fnmadd1 (0x43b3_8250) vs base 0x43b3_8270.
    let mut sb_s17 = [0u8; SB];
    sb_s17[0..2].copy_from_slice(&0x34CDu16.to_le_bytes()); // d = 0.30004883
    sb_s17[2..4].copy_from_slice(&0x3E33u16.to_le_bytes()); // dmin = 1.5498047
    for j in 4..SB {
        sb_s17[j] = ((j * 48 + 289) & 0xFF) as u8;
    }
    let mut act_s17 = [0.0f32; QK_K];
    for (i, slot) in act_s17.iter_mut().enumerate() {
        *slot = ((i as f32) * 0.137_123 + 17.0 * 0.31 - 17.3)
            * if (i + 17) % 3 == 0 { 1.0 } else { -0.7 };
    }
    let got_s17 = fused_q5k_dot_simd(&sb_s17, &act_s17).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_s17.to_bits(), 0x43b3_8270);
    } else {
        assert_eq!(
            got_s17.to_bits(),
            fused_q5k_dot(&sb_s17, &act_s17).unwrap().to_bits()
        );
    }
}

#[test]
fn q5k_avx2_pins_hsum_sa_grouping_and_special_inputs() {
    // 3. Horizontal-sum & sa-grouping order killers (else branches assert scalar parity):
    //    (a) 4-lane tree (s0+s2)+(s1+s3): [1e8, 1, -1e8, 1] -> 2.0 vs sequential 1.0.
    //    (b) 8-lane lo+hi before pairing: [1e8, 1, 0, 1, -1e8, 2, 0, 2] -> 6.0 vs paired 5.0.
    //    (c) 8-lane lo+hi before (0,2)/(4,6): [1e8, 0, 1, 0, -1e8, 0, 0, 0] -> 1.0 vs 0.0.
    let mut sb_ord = [0u8; SB];
    sb_ord[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0, dmin = 0.0
    sb_ord[4] = 1; // sc[0] = 1
    sb_ord[48..56].copy_from_slice(&[1; 8]); // q5[0..8] = 1
    let mut act_ord4 = [0.0f32; QK_K];
    act_ord4[0..4].copy_from_slice(&[1e8, 1.0, -1e8, 1.0]);
    let got_o4 = fused_q5k_dot_simd(&sb_ord, &act_ord4).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_o4.to_bits(), 2.0_f32.to_bits());
    } else {
        assert_eq!(
            got_o4.to_bits(),
            fused_q5k_dot(&sb_ord, &act_ord4).unwrap().to_bits()
        );
    }
    let mut act_ord8 = [0.0f32; QK_K];
    act_ord8[0..8].copy_from_slice(&[1e8, 1.0, 0.0, 1.0, -1e8, 2.0, 0.0, 2.0]);
    let got_o8 = fused_q5k_dot_simd(&sb_ord, &act_ord8).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_o8.to_bits(), 6.0_f32.to_bits());
    } else {
        assert_eq!(
            got_o8.to_bits(),
            fused_q5k_dot(&sb_ord, &act_ord8).unwrap().to_bits()
        );
    }
    let mut act_pair = [0.0f32; QK_K];
    act_pair[0..8].copy_from_slice(&[1e8, 0.0, 1.0, 0.0, -1e8, 0.0, 0.0, 0.0]);
    let got_pair = fused_q5k_dot_simd(&sb_ord, &act_pair).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_pair.to_bits(), 1.0_f32.to_bits());
    } else {
        assert_eq!(
            got_pair.to_bits(),
            fused_q5k_dot(&sb_ord, &act_pair).unwrap().to_bits()
        );
    }

    // (d) sa grouping (a0+a1)+(a2+a3) vs ((a0+a1)+a2)+a3:
    //     d=1, dmin=1, sc0=0, m0=1, ql=qh=0, act[0]=1e8, act[8]=1, act[16]=-1e8, act[24]=1
    //     -> tree 0x0000_0000 (+0.0) vs left-associated 0xbf80_0000 (-1.0).
    let mut sb_sa = [0u8; SB];
    sb_sa[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    sb_sa[2..4].copy_from_slice(&0x3C00u16.to_le_bytes()); // dmin = 1.0
    sb_sa[8] = 1; // scales[4] = 1 => m0 = 1, sc0 = 0
    let mut act_sa = [0.0f32; QK_K];
    act_sa[0] = 1e8;
    act_sa[8] = 1.0;
    act_sa[16] = -1e8;
    act_sa[24] = 1.0;
    let got_sa = fused_q5k_dot_simd(&sb_sa, &act_sa).unwrap();
    if has_avx2_fma() {
        assert_eq!(got_sa.to_bits(), 0x0000_0000);
    } else {
        assert_eq!(
            got_sa.to_bits(),
            fused_q5k_dot(&sb_sa, &act_sa).unwrap().to_bits()
        );
    }

    // 4. Special inputs: NaN, +Inf, and subnormal activations (runs on every host).
    let mut act_nan = [0.0f32; QK_K];
    act_nan[0] = f32::NAN;
    assert!(fused_q5k_dot_simd(&sb_ord, &act_nan).unwrap().is_nan());

    let mut act_inf = [0.0f32; QK_K];
    act_inf[0] = f32::INFINITY;
    assert_eq!(
        fused_q5k_dot_simd(&sb_ord, &act_inf).unwrap(),
        f32::INFINITY
    );

    let mut act_sub = [0.0f32; QK_K];
    act_sub[0] = f32::from_bits(1);
    assert_eq!(
        fused_q5k_dot_simd(&sb_ord, &act_sub).unwrap().to_bits(),
        fused_q5k_dot(&sb_ord, &act_sub).unwrap().to_bits()
    );
}

#[test]
fn q5k_avx2_rejects_invalid_shapes() {
    let act = [1.0f32; QK_K];
    assert!(fused_q5k_dot_simd(&[0u8; SB + 1], &act).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &act[..QK_K - 1]).is_err());
    assert!(fused_q5k_dot_simd(&[0u8; SB], &[1.0f32; QK_K + 1]).is_err());
}

#[test]
fn q5k_apr_force_isa_scalar_dispatches_scalar_arm() {
    // Forces `crate::isa::cpu_feature!("avx2") && cpu_feature!("fma")` to false in a child
    // process via `APR_FORCE_ISA=scalar`, killing mutating the ISA guard to `true`.
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let mut sb = [0u8; SB];
        sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        sb[4] = 1;
        sb[48..56].copy_from_slice(&[1; 8]);
        let mut act = [0.0f32; QK_K];
        act[0..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        reset_calls();
        let got = fused_q5k_dot_simd(&sb, &act).unwrap();
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2+FMA");
        assert_eq!(queried_features()[0], Some("avx2"));
        assert_eq!(
            got.to_bits(),
            fused_q5k_dot(&sb, &act).unwrap().to_bits(),
            "scalar fallback must match fused_q5k_dot bit-exactly"
        );
        return;
    }
    if has_avx2_fma() {
        let mut sb = [0u8; SB];
        sb[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        reset_calls();
        let _ = fused_q5k_dot_simd(&sb, &[0.0f32; QK_K]).unwrap();
        assert_eq!(queried_features(), [Some("avx2"), Some("fma")]);
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::fused_q5k_q6k::fused_q5k_avx2_tests::q5k_apr_force_isa_scalar_dispatches_scalar_arm",
            "--nocapture",
        ])
        .output()
        .expect("spawn APR_FORCE_ISA=scalar child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "APR_FORCE_ISA=scalar child failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stdout.contains("1 passed"),
        "child must execute 1 test, got:\n{stdout}"
    );
}
