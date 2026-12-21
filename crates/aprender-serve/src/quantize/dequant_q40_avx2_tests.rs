use super::{dequantize_q4_0, f16_to_f32, Q40_AVX2_CALLS, Q40_QUERIED_FEATURE, Q40_SCALAR_CALLS};

const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_BLOCK_ELEMS: usize = 32;

fn reset_calls() {
    Q40_AVX2_CALLS.with(|c| c.set(0));
    Q40_SCALAR_CALLS.with(|c| c.set(0));
    Q40_QUERIED_FEATURE.with(|f| f.set(None));
}

fn avx2_calls() -> usize {
    Q40_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    Q40_SCALAR_CALLS.with(core::cell::Cell::get)
}

fn queried_feature() -> Option<&'static str> {
    Q40_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn expect_avx2() -> bool {
    is_x86_feature_detected!("avx2") && crate::isa::permits("avx2")
}

fn asymmetric_block() -> [u8; Q4_0_BLOCK_BYTES] {
    // d = -0.5 (f16 0xB800); low nibbles = 0..16 (-8..=7), high nibbles = 15..=0 (7..=-8).
    let mut blk = [0u8; Q4_0_BLOCK_BYTES];
    blk[0..2].copy_from_slice(&0xB800u16.to_le_bytes());
    for j in 0..16u8 {
        blk[2 + usize::from(j)] = j | ((15 - j) << 4);
    }
    blk
}

fn assert_asymmetric_output(got: &[f32]) {
    assert_eq!(got.len(), Q4_0_BLOCK_ELEMS);
    for j in 0..16usize {
        let want_lo = -0.5f32 * ((j as i32 - 8) as f32);
        let want_hi = -0.5f32 * (((15 - j) as i32 - 8) as f32);
        assert_eq!(got[j].to_bits(), want_lo.to_bits(), "lo lane {j}");
        assert_eq!(got[j + 16].to_bits(), want_hi.to_bits(), "hi lane {j}");
    }
}

#[test]
fn q4_0_avx2_bit_exact_all_16_nibbles_both_halves() {
    let blk = asymmetric_block();
    reset_calls();
    let got = dequantize_q4_0(&blk).unwrap();
    assert_eq!(
        queried_feature(),
        Some("avx2"),
        "dispatch guard must query literal \"avx2\""
    );
    if expect_avx2() {
        assert_eq!(avx2_calls(), 1);
        assert_eq!(scalar_calls(), 0, "AVX2 path must not also execute scalar");
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), 1);
    }
    assert_asymmetric_output(&got);
}

#[test]
fn q4_0_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let blk = asymmetric_block();
        reset_calls();
        let got = dequantize_q4_0(&blk).unwrap();
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        assert_asymmetric_output(&got);
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::dequant::avx2_q40_tests::q4_0_apr_force_isa_scalar_dispatches_scalar_arm",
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
fn q4_0_avx2_multi_block_special_f16_scales_and_shape_errors() {
    let scale_bits: [u16; 6] = [0x3800, 0x3C00, 0x4000, 0x0000, 0x0001, 0x7C00];
    let mut data = vec![0u8; scale_bits.len() * Q4_0_BLOCK_BYTES];
    for (b, &bits) in scale_bits.iter().enumerate() {
        let off = b * Q4_0_BLOCK_BYTES;
        data[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        for j in 0..16u8 {
            let lo = (j + b as u8 * 3) & 0x0F;
            let hi = (15 - j + b as u8 * 5) & 0x0F;
            data[off + 2 + usize::from(j)] = lo | (hi << 4);
        }
    }
    reset_calls();
    let got = dequantize_q4_0(&data).unwrap();
    if expect_avx2() {
        assert_eq!(avx2_calls(), scale_bits.len());
        assert_eq!(scalar_calls(), 0);
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), scale_bits.len());
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        let s = f16_to_f32(bits);
        let base = b * Q4_0_BLOCK_ELEMS;
        for j in 0..16usize {
            let lo = ((j + b * 3) & 0x0F) as i32 - 8;
            let hi = ((15 - j + b * 5) & 0x0F) as i32 - 8;
            assert_eq!(got[base + j].to_bits(), (s * lo as f32).to_bits());
            assert_eq!(got[base + j + 16].to_bits(), (s * hi as f32).to_bits());
        }
    }

    let mut nan_blk = [0u8; Q4_0_BLOCK_BYTES];
    nan_blk[0..2].copy_from_slice(&0x7E00u16.to_le_bytes());
    let nan_out = dequantize_q4_0(&nan_blk).unwrap();
    assert!(nan_out.iter().all(|v| v.is_nan()));

    let err = dequantize_q4_0(&[0u8; Q4_0_BLOCK_BYTES + 1]).expect_err("19 bytes must fail");
    assert!(
        format!("{err}").contains("not a multiple of block size"),
        "unexpected error: {err}"
    );
}
