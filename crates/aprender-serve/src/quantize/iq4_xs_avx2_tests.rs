use super::{
    dequantize_iq4_xs, dequantize_iq4_xs_block, IQ4XS_AVX2_CALLS, IQ4XS_QUERIED_FEATURE,
    IQ4XS_SCALAR_CALLS, IQ4_XS_BLOCK_BYTES, IQ4_XS_BLOCK_ELEMS,
};
use crate::quantize::f16_to_f32_lut;

const SENTINEL: f32 = -999.0;

/// Independent literal IQ4_NL 16-entry codebook (from ggml-common.h `kvalues_iq4nl`).
/// Hardcoded separately from `KVALUES_IQ4NL` so mutating any of the 16 entries fails.
const EXPECTED_KVALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

fn reset_calls() {
    IQ4XS_AVX2_CALLS.with(|c| c.set(0));
    IQ4XS_SCALAR_CALLS.with(|c| c.set(0));
    IQ4XS_QUERIED_FEATURE.with(|f| f.set(None));
}

fn queried_feature() -> Option<&'static str> {
    IQ4XS_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn avx2_calls() -> usize {
    IQ4XS_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    IQ4XS_SCALAR_CALLS.with(core::cell::Cell::get)
}

fn expect_avx2() -> bool {
    is_x86_feature_detected!("avx2") && crate::isa::permits("avx2")
}

fn make_asymmetric_block(d_bits: u16, seed: usize) -> ([u8; IQ4_XS_BLOCK_BYTES], [i32; 8]) {
    let mut block = [0u8; IQ4_XS_BLOCK_BYTES];
    block[0..2].copy_from_slice(&d_bits.to_le_bytes());
    // Asymmetric scales_h = 0x1BE4 => high 2-bit pairs [0, 1, 2, 3, 3, 2, 1, 0]
    let scales_h: u16 = 0x1BE4;
    block[2..4].copy_from_slice(&scales_h.to_le_bytes());
    // Distinct low 4-bit nibbles per sub-block: [1, 14, 3, 12, 5, 10, 7, 8]
    let sl: [u8; 4] = [0xE1, 0xC3, 0xA5, 0x87];
    block[4..8].copy_from_slice(&sl);
    // Hand-computed signed scales (ls - 32) for each ib in 0..8:
    let signed_ls: [i32; 8] = [
        1 - 32,
        (14 + 16) - 32,
        (3 + 32) - 32,
        (12 + 48) - 32,
        (5 + 48) - 32,
        (10 + 32) - 32,
        (7 + 16) - 32,
        8 - 32,
    ];
    for ib in 0..8usize {
        for j in 0..16usize {
            let lo = ((j + ib + seed) & 0x0F) as u8;
            let hi = ((15 - j + ib * 3 + seed) & 0x0F) as u8;
            block[8 + 16 * ib + j] = lo | (hi << 4);
        }
    }
    (block, signed_ls)
}

fn assert_asymmetric_output(out: &[f32], signed_ls: &[i32; 8]) {
    let d = -0.25f32;
    for (ib, &ls_signed) in signed_ls.iter().enumerate() {
        let dl = d * (ls_signed as f32);
        for j in 0..16usize {
            let lo = (j + ib) & 0x0F;
            let hi = (15 - j + ib * 3) & 0x0F;
            let want_lo = dl * EXPECTED_KVALUES[lo];
            let want_hi = dl * EXPECTED_KVALUES[hi];
            assert_eq!(
                out[32 * ib + j].to_bits(),
                want_lo.to_bits(),
                "ib={ib} lo={j}"
            );
            assert_eq!(
                out[32 * ib + j + 16].to_bits(),
                want_hi.to_bits(),
                "ib={ib} hi={j}"
            );
        }
    }
    assert_eq!(&out[IQ4_XS_BLOCK_ELEMS..], &[SENTINEL; 8]);
}

#[test]
fn iq4_xs_avx2_bit_exact_all_16_literal_lut_entries() {
    let (block, signed_ls) = make_asymmetric_block(0xB400, 0);
    let mut out = [SENTINEL; IQ4_XS_BLOCK_ELEMS + 8];
    reset_calls();
    dequantize_iq4_xs_block(&block, &mut out);
    assert_eq!(
        queried_feature(),
        Some("avx2"),
        "dispatch guard must query literal \"avx2\""
    );
    if expect_avx2() {
        assert_eq!(avx2_calls(), 1);
        assert_eq!(
            scalar_calls(),
            0,
            "AVX2 path must not also execute scalar loop"
        );
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), 1);
    }
    assert_asymmetric_output(&out, &signed_ls);
}

#[test]
fn iq4_xs_apr_force_isa_scalar_dispatches_scalar_arm() {
    // Forces `crate::isa::cpu_feature!("avx2")` to return `false` in a child process
    // via `APR_FORCE_ISA=scalar`, killing both mutating `cpu_feature!("avx2") -> true`
    // and deleting the `else` scalar arm on AVX2 hosts.
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let (block, signed_ls) = make_asymmetric_block(0xB400, 0);
        let mut out = [SENTINEL; IQ4_XS_BLOCK_ELEMS + 8];
        reset_calls();
        dequantize_iq4_xs_block(&block, &mut out);
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        assert_asymmetric_output(&out, &signed_ls);
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::iq4_xs::avx2_tests::iq4_xs_apr_force_isa_scalar_dispatches_scalar_arm",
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

#[test]
fn iq4_xs_avx2_multi_block_and_special_f16_scales() {
    // Covers normal, zero, subnormal (0x0001), +Inf (0x7C00), and NaN (0x7E00) f16 scales.
    let scale_bits: [u16; 6] = [0x3800, 0x3C00, 0x4000, 0x0000, 0x0001, 0x7C00];
    let mut data = Vec::with_capacity(scale_bits.len() * IQ4_XS_BLOCK_BYTES);
    let mut all_ls = Vec::with_capacity(scale_bits.len());
    for (b, &bits) in scale_bits.iter().enumerate() {
        let (blk, sls) = make_asymmetric_block(bits, b);
        data.extend_from_slice(&blk);
        all_ls.push(sls);
    }
    reset_calls();
    let got = dequantize_iq4_xs(&data).unwrap();
    if expect_avx2() {
        assert_eq!(avx2_calls(), scale_bits.len());
        assert_eq!(scalar_calls(), 0);
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), scale_bits.len());
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        let d = f16_to_f32_lut(bits);
        let base = b * IQ4_XS_BLOCK_ELEMS;
        for (ib, &ls_signed) in all_ls[b].iter().enumerate() {
            let dl = d * (ls_signed as f32);
            for j in 0..16usize {
                let lo = (j + ib + b) & 0x0F;
                let hi = (15 - j + ib * 3 + b) & 0x0F;
                let wlo = dl * EXPECTED_KVALUES[lo];
                let whi = dl * EXPECTED_KVALUES[hi];
                assert_eq!(got[base + 32 * ib + j].to_bits(), wlo.to_bits());
                assert_eq!(got[base + 32 * ib + j + 16].to_bits(), whi.to_bits());
            }
        }
    }

    let (nan_blk, _) = make_asymmetric_block(0x7E00, 0);
    let nan_out = dequantize_iq4_xs(&nan_blk).unwrap();
    assert!(nan_out.iter().all(|v| v.is_nan()));
}

#[test]
#[should_panic(expected = "IQ4_XS block needs 136 bytes and 256 outputs")]
fn iq4_xs_block_panics_on_short_input_boundary() {
    let mut out = [0.0f32; IQ4_XS_BLOCK_ELEMS];
    dequantize_iq4_xs_block(&[0u8; IQ4_XS_BLOCK_BYTES - 1], &mut out);
}

#[test]
#[should_panic(expected = "IQ4_XS block needs 136 bytes and 256 outputs")]
fn iq4_xs_block_panics_on_short_output_boundary() {
    let mut out = [0.0f32; IQ4_XS_BLOCK_ELEMS - 1];
    dequantize_iq4_xs_block(&[0u8; IQ4_XS_BLOCK_BYTES], &mut out);
}
