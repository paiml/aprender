use super::{
    dequantize_iq3_xxs, dequantize_iq3_xxs_block, dequantize_iq3_xxs_block_scalar,
    dequantize_iq3_xxs_with, pack_iq3xxs_pair, Iq3XxsOps, IQ3XXS_BIT_MASKS, IQ3XXS_DEQ_AVX2_CALLS,
    IQ3XXS_DEQ_QUERIED_FEATURE, IQ3XXS_DEQ_SCALAR_CALLS, IQ3_XXS_BLOCK_BYTES, IQ3_XXS_BLOCK_ELEMS,
};

struct ShimIq3XxsAvx2<const AVX2: bool>;

impl<const AVX2: bool> Iq3XxsOps for ShimIq3XxsAvx2<AVX2> {
    fn has_avx2() -> bool {
        AVX2
    }
    unsafe fn store8(dst: *mut f32, db: f32, g1: u32, g2: u32, signs: u8) {
        let bytes = (pack_iq3xxs_pair(g1, g2) as u64).to_le_bytes();
        let signs_i32 = i32::from(signs);
        for lane in 0..8usize {
            let mag = f32::from(bytes[lane]);
            let sign = if (signs_i32 & IQ3XXS_BIT_MASKS[lane]) > 0 {
                -1.0
            } else {
                1.0
            };
            // SAFETY: Caller guarantees `dst` is writable for 8 f32s.
            unsafe { *dst.add(lane) = (db * mag) * sign };
        }
    }
}

fn reset_calls() {
    IQ3XXS_DEQ_AVX2_CALLS.with(|c| c.set(0));
    IQ3XXS_DEQ_SCALAR_CALLS.with(|c| c.set(0));
    IQ3XXS_DEQ_QUERIED_FEATURE.with(|f| f.set(None));
}

fn avx2_calls() -> usize {
    IQ3XXS_DEQ_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    IQ3XXS_DEQ_SCALAR_CALLS.with(core::cell::Cell::get)
}

#[cfg(target_arch = "x86_64")]
fn queried_feature() -> Option<&'static str> {
    IQ3XXS_DEQ_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn make_iq3xxs_block(d_bits: u16, seed: usize) -> [u8; IQ3_XXS_BLOCK_BYTES] {
    let mut blk = [0u8; IQ3_XXS_BLOCK_BYTES];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    for i in 0..64usize {
        blk[2 + i] = ((i * 17 + seed * 31 + 3) & 0xFF) as u8;
    }
    for i in 0..32usize {
        blk[66 + i] = ((i * 53 + seed * 19 + 0xA5) & 0xFF) as u8;
    }
    blk
}

fn reference_block(blk: &[u8; IQ3_XXS_BLOCK_BYTES]) -> [f32; IQ3_XXS_BLOCK_ELEMS] {
    let mut out = [0.0f32; IQ3_XXS_BLOCK_ELEMS];
    dequantize_iq3_xxs_block_scalar(blk, &mut out);
    out
}

#[test]
fn iq3_xxs_dispatch_and_sentinel_oob_host_independent() {
    // Runs on EVERY host via ShimIq3XxsAvx2: kills dispatch true/false, return deletion,
    // all ib32/l/aux/db/signs/g1/g2/dst.add mutants, and past-end OOB writes unconditionally.
    const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);
    let blk = make_iq3xxs_block(0x3800, 5);
    let want = reference_block(&blk);

    let cases: [(fn(&[u8], &mut [f32]), usize, usize); 2] = [
        (dequantize_iq3_xxs_with::<ShimIq3XxsAvx2<true>>, 1, 0),
        (dequantize_iq3_xxs_with::<ShimIq3XxsAvx2<false>>, 0, 1),
    ];
    for (idx, (dispatch, exp_avx2, exp_scalar)) in cases.iter().enumerate() {
        let mut buf = vec![SENTINEL; IQ3_XXS_BLOCK_ELEMS + 16];
        reset_calls();
        dispatch(&blk, &mut buf[..IQ3_XXS_BLOCK_ELEMS]);
        assert_eq!(avx2_calls(), *exp_avx2, "case={idx}");
        assert_eq!(scalar_calls(), *exp_scalar, "case={idx}");
        for i in 0..IQ3_XXS_BLOCK_ELEMS {
            assert_eq!(buf[i].to_bits(), want[i].to_bits(), "case={idx} i={i}");
        }
        for (j, &s) in buf[IQ3_XXS_BLOCK_ELEMS..].iter().enumerate() {
            assert_eq!(
                s.to_bits(),
                SENTINEL.to_bits(),
                "OOB write past out[255] at offset +{j}"
            );
        }
    }
}

#[test]
fn iq3_xxs_avx2_bit_exact_all_subblocks_signs_and_scales() {
    let scales: [u16; 8] = [
        0x3C00, // +1.0
        0xBC00, // -1.0
        0x3555, // ~0.3333
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest subnormal
        0x7C00, // +Inf
        0xFC00, // -Inf
    ];
    let mut data = Vec::with_capacity(scales.len() * IQ3_XXS_BLOCK_BYTES);
    let mut blocks = Vec::with_capacity(scales.len());
    for (idx, &d_bits) in scales.iter().enumerate() {
        let blk = make_iq3xxs_block(d_bits, idx);
        data.extend_from_slice(&blk);
        blocks.push(blk);
    }
    reset_calls();
    let got = dequantize_iq3_xxs(&data).unwrap();
    assert_eq!(got.len(), scales.len() * IQ3_XXS_BLOCK_ELEMS);

    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(queried_feature(), Some("avx2"));
        if is_x86_feature_detected!("avx2") && crate::isa::permits("avx2") {
            assert_eq!(avx2_calls(), scales.len());
            assert_eq!(scalar_calls(), 0);
        } else {
            assert_eq!(avx2_calls(), 0);
            assert_eq!(scalar_calls(), scales.len());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), scales.len());
    }

    for (b, blk) in blocks.iter().enumerate() {
        let want = reference_block(blk);
        let base = b * IQ3_XXS_BLOCK_ELEMS;
        for i in 0..IQ3_XXS_BLOCK_ELEMS {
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
        let nan_blk = make_iq3xxs_block(nan_d, 7);
        let nan_want = reference_block(&nan_blk);
        reset_calls();
        let nan_out = dequantize_iq3_xxs(&nan_blk).unwrap();
        for i in 0..IQ3_XXS_BLOCK_ELEMS {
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

    let err = dequantize_iq3_xxs(&[0u8; IQ3_XXS_BLOCK_BYTES + 1]).expect_err("99 bytes must fail");
    assert!(
        format!("{err}").contains("IQ3_XXS data length 99 is not a multiple of block size 98"),
        "unexpected error: {err}"
    );
}

#[test]
fn iq3_xxs_block_accepts_oversized_and_unaligned_buffers() {
    const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);
    let blk = make_iq3xxs_block(0x3800, 13);
    let want = reference_block(&blk);

    // block.len() == 99 and out.len() == 257 kill >= -> == on both guards,
    // and out_buf[1..258] (4-byte unaligned for AVX2 32-byte store) kills storeu -> store.
    let mut blk99 = Vec::with_capacity(IQ3_XXS_BLOCK_BYTES + 1);
    blk99.extend_from_slice(&blk);
    blk99.push(0xAA);
    let mut out_buf = vec![SENTINEL; IQ3_XXS_BLOCK_ELEMS + 2];
    dequantize_iq3_xxs_block(&blk99, &mut out_buf[1..]);
    assert_eq!(out_buf[0].to_bits(), SENTINEL.to_bits());
    for i in 0..IQ3_XXS_BLOCK_ELEMS {
        assert_eq!(
            out_buf[1 + i].to_bits(),
            want[i].to_bits(),
            "oversized i={i}"
        );
    }
    assert_eq!(
        out_buf[1 + IQ3_XXS_BLOCK_ELEMS].to_bits(),
        SENTINEL.to_bits()
    );
}

#[test]
#[should_panic(expected = "IQ3_XXS block needs")]
fn iq3_xxs_block_panics_on_short_input_buffer() {
    let short_block = [0u8; IQ3_XXS_BLOCK_BYTES - 1];
    let mut out = [0.0f32; IQ3_XXS_BLOCK_ELEMS];
    dequantize_iq3_xxs_block(&short_block, &mut out);
}

#[test]
#[should_panic(expected = "IQ3_XXS block needs")]
fn iq3_xxs_block_panics_on_short_output_buffer() {
    let block = [0u8; IQ3_XXS_BLOCK_BYTES];
    let mut short_out = [0.0f32; IQ3_XXS_BLOCK_ELEMS - 1];
    dequantize_iq3_xxs_block(&block, &mut short_out);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn iq3_xxs_deny_feature_guard_forces_scalar() {
    assert_eq!(
        super::HwIq3XxsAvx2::has_avx2(),
        is_x86_feature_detected!("avx2") && crate::isa::permits("avx2"),
        "HwIq3XxsAvx2::has_avx2 must match host avx2 && isa::permits"
    );
    let blk = make_iq3xxs_block(0x3C00, 9);
    let mut out = [0.0f32; IQ3_XXS_BLOCK_ELEMS];
    let _guard = crate::isa::DenyFeatureGuard::new("avx2");
    assert!(
        !super::HwIq3XxsAvx2::has_avx2(),
        "denied avx2 must return false"
    );
    reset_calls();
    dequantize_iq3_xxs_block(&blk, &mut out);
    assert_eq!(queried_feature(), Some("avx2"));
    assert_eq!(avx2_calls(), 0, "DenyFeatureGuard(avx2) must bypass AVX2");
    assert_eq!(scalar_calls(), 1, "DenyFeatureGuard(avx2) must run scalar");
    let want = reference_block(&blk);
    for i in 0..IQ3_XXS_BLOCK_ELEMS {
        assert_eq!(out[i].to_bits(), want[i].to_bits(), "denied i={i}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn iq3_xxs_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let blk = make_iq3xxs_block(0x3C00, 11);
        let mut out = [0.0f32; IQ3_XXS_BLOCK_ELEMS];
        reset_calls();
        dequantize_iq3_xxs_block(&blk, &mut out);
        assert_eq!(queried_feature(), Some("avx2"));
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        let want = reference_block(&blk);
        for i in 0..IQ3_XXS_BLOCK_ELEMS {
            assert_eq!(out[i].to_bits(), want[i].to_bits(), "scalar i={i}");
        }
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::iq3_xxs::avx2_iq3_xxs_tests::iq3_xxs_apr_force_isa_scalar_dispatches_scalar_arm",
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
