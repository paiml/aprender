use super::{
    dequantize_f16, dequantize_f16_with, f16_to_f32, F16cOps, F16_QUERIED_FEATURES,
    F16_SCALAR_CALLS, F16_SIMD_CALLS, F16_SIMD_VECS,
};

struct ShimF16c<const F16C: bool, const AVX: bool>;

impl<const F16C: bool, const AVX: bool> F16cOps for ShimF16c<F16C, AVX> {
    fn has_f16c() -> bool {
        F16C
    }
    fn has_avx() -> bool {
        AVX
    }
    unsafe fn cvt8(src: *const u8, dst: *mut f32) {
        for lane in 0..8usize {
            // SAFETY: Caller guarantees 16 readable bytes at `src` and 8 writable f32s at `dst`.
            let lo = unsafe { *src.add(lane * 2) };
            let hi = unsafe { *src.add(lane * 2 + 1) };
            unsafe { *dst.add(lane) = f16_to_f32(u16::from_le_bytes([lo, hi])) };
        }
    }
}

fn reset_calls() {
    F16_SIMD_CALLS.with(|c| c.set(0));
    F16_SIMD_VECS.with(|c| c.set(0));
    F16_SCALAR_CALLS.with(|c| c.set(0));
    F16_QUERIED_FEATURES.with(|f| f.set([None, None]));
}

fn simd_calls() -> usize {
    F16_SIMD_CALLS.with(core::cell::Cell::get)
}

fn simd_vecs() -> usize {
    F16_SIMD_VECS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    F16_SCALAR_CALLS.with(core::cell::Cell::get)
}

#[cfg(target_arch = "x86_64")]
fn queried_features() -> [Option<&'static str>; 2] {
    F16_QUERIED_FEATURES.with(core::cell::Cell::get)
}

#[test]
fn dequantize_f16_dispatch_matrix_host_independent() {
    // Runs on EVERY host (including non-F16C x86_64 and non-x86_64):
    // kills && -> ||, return deletion, and scalar fallback deletion unconditionally.
    let vals: [u16; 9] = [
        0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0xBC00,
    ];
    let mut data = Vec::with_capacity(vals.len() * 2);
    for &h in &vals {
        data.extend_from_slice(&h.to_le_bytes());
    }
    let mut out = vec![0.0f32; vals.len()];
    let run_case = |dispatch: fn(&[u8], &mut [f32]),
                    label: &str,
                    exp_simd: usize,
                    exp_vecs: usize,
                    exp_scalar: usize,
                    out: &mut [f32]| {
        out.fill(0.0);
        reset_calls();
        dispatch(&data, out);
        assert_eq!(simd_calls(), exp_simd, "{label} simd_calls");
        assert_eq!(simd_vecs(), exp_vecs, "{label} simd_vecs");
        assert_eq!(scalar_calls(), exp_scalar, "{label} scalar_calls");
        for (i, &g) in out.iter().enumerate() {
            assert_eq!(g.to_bits(), f16_to_f32(vals[i]).to_bits(), "{label} i={i}");
        }
    };
    run_case(
        dequantize_f16_with::<ShimF16c<true, true>>,
        "(T,T)",
        1,
        1,
        0,
        &mut out,
    );
    run_case(
        dequantize_f16_with::<ShimF16c<true, false>>,
        "(T,F)",
        0,
        0,
        1,
        &mut out,
    );
    run_case(
        dequantize_f16_with::<ShimF16c<false, true>>,
        "(F,T)",
        0,
        0,
        1,
        &mut out,
    );
    run_case(
        dequantize_f16_with::<ShimF16c<false, false>>,
        "(F,F)",
        0,
        0,
        1,
        &mut out,
    );
}

#[test]
fn dequantize_f16_simd_loop_offsets_and_sentinel_oob_host_independent() {
    // Runs on EVERY host via ShimF16c:
    // kills while i+8<=n -> <, <=n+1 OOB write, src.add(i*2), dst.add(i), i+=8, and remainder offsets.
    const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);
    let vals: [u16; 17] = [
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x4000, 0x7BFF, 0x7C00, 0xFC00,
        0x3555, 0xB800, 0x5640, 0xC200, 0x0007, 0x3E00,
    ];
    for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17] {
        let mut data = Vec::with_capacity(len * 2);
        for &h in &vals[..len] {
            data.extend_from_slice(&h.to_le_bytes());
        }
        let mut buf = vec![SENTINEL; len + 16];
        reset_calls();
        dequantize_f16_with::<ShimF16c<true, true>>(&data, &mut buf[..len]);
        assert_eq!(simd_calls(), 1, "len={len}");
        assert_eq!(simd_vecs(), len / 8, "len={len}");
        assert_eq!(scalar_calls(), 0, "len={len}");
        for (i, &g) in buf[..len].iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                f16_to_f32(vals[i]).to_bits(),
                "len={len} i={i}"
            );
        }
        for (j, &s) in buf[len..].iter().enumerate() {
            assert_eq!(
                s.to_bits(),
                SENTINEL.to_bits(),
                "OOB write past out[..{len}] at offset +{j}"
            );
        }
    }
}

#[test]
fn dequantize_f16_exhaustive_all_65536_bit_patterns_and_odd_length_error() {
    let mut data = Vec::with_capacity(65_536 * 2);
    for h in 0..=u16::MAX {
        data.extend_from_slice(&h.to_le_bytes());
    }
    reset_calls();
    let got = dequantize_f16(&data).unwrap();
    assert_eq!(got.len(), 65_536);

    #[cfg(target_arch = "x86_64")]
    {
        // Both literals are always queried unconditionally (no short-circuit hiding "avx").
        assert_eq!(queried_features(), [Some("f16c"), Some("avx")]);
        if is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx")
            && crate::isa::permits("f16c")
            && crate::isa::permits("avx")
        {
            assert_eq!(simd_calls(), 1);
            assert_eq!(simd_vecs(), 65_536 / 8);
            assert_eq!(scalar_calls(), 0);
        } else {
            assert_eq!(simd_calls(), 0);
            assert_eq!(simd_vecs(), 0);
            assert_eq!(scalar_calls(), 1);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        assert_eq!(simd_calls(), 0);
        assert_eq!(scalar_calls(), 1);
    }

    for (h, &g) in got.iter().enumerate() {
        let w = f16_to_f32(h as u16);
        if w.is_nan() {
            assert!(g.is_nan(), "h={h:#06x} expected NaN, got {g}");
        } else {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "h={h:#06x} got={:#010x} want={:#010x}",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    // Odd-offset (1-byte unaligned) slice kills _mm_loadu_si128 -> _mm_load_si128.
    let mut padded = vec![0xAAu8; 1 + 16];
    let unaligned_vals: [u16; 8] = [
        0x3C00, 0xBC00, 0x4000, 0x3555, 0x0001, 0x7BFF, 0x7C00, 0xFC00,
    ];
    for (k, &h) in unaligned_vals.iter().enumerate() {
        padded[1 + k * 2..1 + k * 2 + 2].copy_from_slice(&h.to_le_bytes());
    }
    let unaligned_out = dequantize_f16(&padded[1..17]).unwrap();
    for (k, &g) in unaligned_out.iter().enumerate() {
        assert_eq!(
            g.to_bits(),
            f16_to_f32(unaligned_vals[k]).to_bits(),
            "unaligned k={k}"
        );
    }

    for odd_len in [3usize, 5] {
        let bad = vec![0u8; odd_len];
        let err = dequantize_f16(&bad).expect_err("odd byte length must fail");
        assert!(
            format!("{err}").contains(&format!(
                "F16 data length {odd_len} is not a multiple of 2 bytes"
            )),
            "unexpected error: {err}"
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn dequantize_f16_deny_feature_guard_isolates_avx_and_f16c() {
    let vals: [u16; 9] = [
        0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0xBC00,
    ];
    let mut data = Vec::with_capacity(vals.len() * 2);
    for &h in &vals {
        data.extend_from_slice(&h.to_le_bytes());
    }
    assert_eq!(
        super::HwF16c::has_f16c(),
        is_x86_feature_detected!("f16c") && crate::isa::permits("f16c"),
        "HwF16c::has_f16c must match host f16c && isa::permits"
    );
    assert_eq!(
        super::HwF16c::has_avx(),
        is_x86_feature_detected!("avx") && crate::isa::permits("avx"),
        "HwF16c::has_avx must match host avx && isa::permits"
    );
    for denied in ["avx", "f16c"] {
        let _guard = crate::isa::DenyFeatureGuard::new(denied);
        if denied == "f16c" {
            assert!(!super::HwF16c::has_f16c(), "denied f16c must return false");
        } else {
            assert!(!super::HwF16c::has_avx(), "denied avx must return false");
        }
        reset_calls();
        let got = dequantize_f16(&data).unwrap();
        assert_eq!(
            queried_features(),
            [Some("f16c"), Some("avx")],
            "denied={denied}"
        );
        assert_eq!(simd_calls(), 0, "denied={denied} must bypass F16C");
        assert_eq!(simd_vecs(), 0, "denied={denied} must run 0 SIMD vecs");
        assert_eq!(scalar_calls(), 1, "denied={denied} must run scalar");
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(
                g.to_bits(),
                f16_to_f32(vals[i]).to_bits(),
                "denied={denied} i={i}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn dequantize_f16_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let vals: [u16; 9] = [
            0x0000, 0x8000, 0x0001, 0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0xFC00, 0x3800,
        ];
        let mut data = Vec::with_capacity(vals.len() * 2);
        for &h in &vals {
            data.extend_from_slice(&h.to_le_bytes());
        }
        reset_calls();
        let got = dequantize_f16(&data).unwrap();
        assert_eq!(queried_features(), [Some("f16c"), Some("avx")]);
        assert_eq!(simd_calls(), 0, "APR_FORCE_ISA=scalar must bypass F16C");
        assert_eq!(simd_vecs(), 0, "APR_FORCE_ISA=scalar must run 0 SIMD vecs");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        for (i, &g) in got.iter().enumerate() {
            assert_eq!(g.to_bits(), f16_to_f32(vals[i]).to_bits(), "scalar i={i}");
        }
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::dequant::avx_f16_tests::dequantize_f16_apr_force_isa_scalar_dispatches_scalar_arm",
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
