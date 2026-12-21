use super::{
    dequantize_q5_k, dequantize_q5_k_with, for_each_q5k_value, Q5kOps, Q5K_DEQ_AVX2_CALLS,
    Q5K_DEQ_QUERIED_FEATURE, Q5K_DEQ_SCALAR_CALLS, QK_K,
};

const Q5_K_SB_BYTES: usize = 176;

struct ShimQ5kAvx2<const AVX2: bool>;

impl<const AVX2: bool> Q5kOps for ShimQ5kAvx2<AVX2> {
    fn has_avx2() -> bool {
        AVX2
    }
    unsafe fn dequant_half16(
        dst: *mut f32,
        ql16: *const u8,
        qh16: *const u8,
        masks: [u8; 2],
        scales: [f32; 4],
    ) {
        for l in 0..16usize {
            // SAFETY: Caller guarantees 16 readable bytes at ql16/qh16 and writable dst[0..16], dst[32..48].
            let ql = unsafe { *ql16.add(l) };
            let qh = unsafe { *qh16.add(l) };
            let q_lo = (ql & 0x0F) | if (qh & masks[0]) != 0 { 16 } else { 0 };
            let q_hi = (ql >> 4) | if (qh & masks[1]) != 0 { 16 } else { 0 };
            unsafe {
                *dst.add(l) = scales[0] * f32::from(q_lo) - scales[1];
                *dst.add(32 + l) = scales[2] * f32::from(q_hi) - scales[3];
            }
        }
    }
}

fn reset_calls() {
    Q5K_DEQ_AVX2_CALLS.with(|c| c.set(0));
    Q5K_DEQ_SCALAR_CALLS.with(|c| c.set(0));
    Q5K_DEQ_QUERIED_FEATURE.with(|f| f.set(None));
}

fn avx2_calls() -> usize {
    Q5K_DEQ_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    Q5K_DEQ_SCALAR_CALLS.with(core::cell::Cell::get)
}

#[cfg(target_arch = "x86_64")]
fn queried_feature() -> Option<&'static str> {
    Q5K_DEQ_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn make_q5k_block(d_bits: u16, dmin_bits: u16, seed: usize) -> [u8; Q5_K_SB_BYTES] {
    let mut sb = [0u8; Q5_K_SB_BYTES];
    sb[0..2].copy_from_slice(&d_bits.to_le_bytes());
    sb[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for i in 0..12usize {
        sb[4 + i] = ((0xC0 + i * 19 + seed * 7) & 0xFF) as u8;
    }
    for l in 0..32usize {
        sb[16 + l] = ((l * 37 + seed * 11 + 0x5A) & 0xFF) as u8;
    }
    for i in 0..128usize {
        let lo = ((i + seed) & 0x0F) as u8;
        let hi = ((15 - (i & 0x0F) + (i >> 4) + seed) & 0x0F) as u8;
        sb[48 + i] = lo | (hi << 4);
    }
    sb
}

fn reference_q5k_block(sb: &[u8; Q5_K_SB_BYTES]) -> [f32; QK_K] {
    let mut out = [0.0f32; QK_K];
    for_each_q5k_value(sb, |i, v| out[i] = v);
    out
}

#[test]
fn q5_k_dispatch_loop_and_sentinel_oob_host_independent() {
    // Runs on EVERY host via ShimQ5kAvx2: kills dispatch true/false, return deletion,
    // all chunk/half/scale/mask/qh/qs/dst offset mutants, and past-end OOB writes unconditionally.
    const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);
    let sb = make_q5k_block(0x3800, 0x3400, 3);
    let want = reference_q5k_block(&sb);

    let cases: [(fn(&[u8], &mut [f32]), usize, usize); 2] = [
        (dequantize_q5_k_with::<ShimQ5kAvx2<true>>, 1, 0),
        (dequantize_q5_k_with::<ShimQ5kAvx2<false>>, 0, 1),
    ];
    for (idx, (dispatch, exp_avx2, exp_scalar)) in cases.iter().enumerate() {
        let mut buf = vec![SENTINEL; QK_K + 16];
        reset_calls();
        dispatch(&sb, &mut buf[..QK_K]);
        assert_eq!(avx2_calls(), *exp_avx2, "case={idx}");
        assert_eq!(scalar_calls(), *exp_scalar, "case={idx}");
        for i in 0..QK_K {
            assert_eq!(buf[i].to_bits(), want[i].to_bits(), "case={idx} i={i}");
        }
        for (j, &s) in buf[QK_K..].iter().enumerate() {
            assert_eq!(
                s.to_bits(),
                SENTINEL.to_bits(),
                "OOB write past out[255] at offset +{j}"
            );
        }
    }
}

#[test]
fn q5_k_avx2_multi_block_special_scales_and_shape_error() {
    let pairs: [(u16, u16); 5] = [
        (0x3800, 0x3400),
        (0xBC00, 0x3800),
        (0x0000, 0x0000),
        (0x0001, 0x0001),
        (0x7C00, 0x0000),
    ];
    let mut data = Vec::with_capacity(pairs.len() * Q5_K_SB_BYTES);
    let mut blocks = Vec::with_capacity(pairs.len());
    for (idx, &(db, dmb)) in pairs.iter().enumerate() {
        let blk = make_q5k_block(db, dmb, idx);
        data.extend_from_slice(&blk);
        blocks.push(blk);
    }
    reset_calls();
    let got = dequantize_q5_k(&data).unwrap();
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(queried_feature(), Some("avx2"));
        if is_x86_feature_detected!("avx2") && crate::isa::permits("avx2") {
            assert_eq!(avx2_calls(), pairs.len());
            assert_eq!(scalar_calls(), 0);
        } else {
            assert_eq!(avx2_calls(), 0);
            assert_eq!(scalar_calls(), pairs.len());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), pairs.len());
    }

    for (b, blk) in blocks.iter().enumerate() {
        let want = reference_q5k_block(blk);
        let base = b * QK_K;
        for i in 0..QK_K {
            assert_eq!(
                got[base + i].to_bits(),
                want[i].to_bits(),
                "blk={b} i={i} got={:#010x} want={:#010x}",
                got[base + i].to_bits(),
                want[i].to_bits()
            );
        }
    }

    for nan_d in [0x7E00u16, 0xFE00u16] {
        let nan_blk = make_q5k_block(nan_d, 0x3800, 0);
        let nan_want = reference_q5k_block(&nan_blk);
        let nan_out = dequantize_q5_k(&nan_blk).unwrap();
        for i in 0..QK_K {
            assert!(nan_out[i].is_nan(), "nan_d={nan_d:#06x} i={i} must be NaN");
            assert_eq!(
                nan_out[i].to_bits(),
                nan_want[i].to_bits(),
                "nan_d={nan_d:#06x} i={i} got={:#010x} want={:#010x}",
                nan_out[i].to_bits(),
                nan_want[i].to_bits()
            );
        }
    }

    // 1-byte unaligned input + 4-byte unaligned output kills loadu->load and storeu->store.
    let unaligned_sb = make_q5k_block(0x3800, 0x3400, 9);
    let unaligned_want = reference_q5k_block(&unaligned_sb);
    let mut padded_in = vec![0xAAu8; 1 + Q5_K_SB_BYTES];
    padded_in[1..].copy_from_slice(&unaligned_sb);
    let mut padded_out = vec![f32::from_bits(0xDEADBEEF); 1 + QK_K + 1];
    dequantize_q5_k_with::<super::DefaultQ5kOps>(&padded_in[1..], &mut padded_out[1..1 + QK_K]);
    assert_eq!(padded_out[0].to_bits(), 0xDEADBEEF);
    assert_eq!(padded_out[1 + QK_K].to_bits(), 0xDEADBEEF);
    for i in 0..QK_K {
        assert_eq!(
            padded_out[1 + i].to_bits(),
            unaligned_want[i].to_bits(),
            "unaligned i={i}"
        );
    }

    let err = dequantize_q5_k(&[0u8; Q5_K_SB_BYTES + 1]).expect_err("177 bytes must fail");
    assert!(
        format!("{err}").contains("Q5_K data length 177 is not a multiple of super-block size 176"),
        "unexpected error: {err}"
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn q5_k_deny_feature_guard_forces_scalar() {
    assert_eq!(
        super::HwQ5kAvx2::has_avx2(),
        is_x86_feature_detected!("avx2") && crate::isa::permits("avx2"),
        "HwQ5kAvx2::has_avx2 must match host avx2 && isa::permits"
    );
    let sb = make_q5k_block(0x3800, 0x3400, 5);
    let _guard = crate::isa::DenyFeatureGuard::new("avx2");
    assert!(
        !super::HwQ5kAvx2::has_avx2(),
        "denied avx2 must return false"
    );
    reset_calls();
    let got = dequantize_q5_k(&sb).unwrap();
    assert_eq!(queried_feature(), Some("avx2"));
    assert_eq!(avx2_calls(), 0, "DenyFeatureGuard(avx2) must bypass AVX2");
    assert_eq!(scalar_calls(), 1, "DenyFeatureGuard(avx2) must run scalar");
    let want = reference_q5k_block(&sb);
    for i in 0..QK_K {
        assert_eq!(got[i].to_bits(), want[i].to_bits(), "denied i={i}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn q5_k_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let sb = make_q5k_block(0x3800, 0x3400, 3);
        reset_calls();
        let got = dequantize_q5_k(&sb).unwrap();
        assert_eq!(queried_feature(), Some("avx2"));
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        let want = reference_q5k_block(&sb);
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "scalar lane {i}");
        }
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::dequant::avx2_q5k_tests::q5_k_apr_force_isa_scalar_dispatches_scalar_arm",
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
