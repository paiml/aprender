use super::{
    dequantize_q8_0, dequantize_q8_0_into, f16_to_f32, Q80_AVX2_CALLS, Q80_QUERIED_FEATURE,
    Q80_SCALAR_CALLS,
};

const Q8_0_BLOCK_BYTES: usize = 34;
const Q8_0_BLOCK_ELEMS: usize = 32;

fn reset_calls() {
    Q80_AVX2_CALLS.with(|c| c.set(0));
    Q80_SCALAR_CALLS.with(|c| c.set(0));
    Q80_QUERIED_FEATURE.with(|f| f.set(None));
}

fn queried_feature() -> Option<&'static str> {
    Q80_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn avx2_calls() -> usize {
    Q80_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    Q80_SCALAR_CALLS.with(core::cell::Cell::get)
}

fn expect_avx2() -> bool {
    is_x86_feature_detected!("avx2") && crate::isa::permits("avx2")
}

#[test]
fn q8_0_avx2_bit_exact_all_256_i8_values() {
    // 8 blocks covering every signed i8 value from -128..=127 with scale = -0.25 (f16 0xB400).
    let mut data = vec![0u8; 8 * Q8_0_BLOCK_BYTES];
    for b in 0..8usize {
        let off = b * Q8_0_BLOCK_BYTES;
        data[off..off + 2].copy_from_slice(&0xB400u16.to_le_bytes());
        for j in 0..Q8_0_BLOCK_ELEMS {
            let val = ((b * Q8_0_BLOCK_ELEMS + j) as i32 - 128) as i8;
            data[off + 2 + j] = val.to_le_bytes()[0];
        }
    }
    // Allocate a 16-float sentinel guard past the 8-block slice so `for g in 0..4` -> `0..5`
    // overwriting past the last block is caught immediately.
    let mut buf = vec![-999.0f32; 8 * Q8_0_BLOCK_ELEMS + 16];
    let out_len = 8 * Q8_0_BLOCK_ELEMS;
    reset_calls();
    dequantize_q8_0_into(&data, &mut buf[..out_len]).unwrap();
    assert_eq!(
        queried_feature(),
        Some("avx2"),
        "dispatch guard must query literal \"avx2\""
    );
    if expect_avx2() {
        assert_eq!(avx2_calls(), 8);
        assert_eq!(scalar_calls(), 0, "AVX2 path must not also execute scalar");
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), 8);
    }
    for (idx, &got) in buf[..out_len].iter().enumerate() {
        let want = -0.25f32 * f32::from((idx as i32 - 128) as i8);
        assert_eq!(got.to_bits(), want.to_bits(), "lane {idx}");
    }
    assert_eq!(
        &buf[out_len..],
        &[-999.0f32; 16],
        "dequantize_q8_0_into must not write past output slice end"
    );
}

#[test]
fn q8_0_apr_force_isa_scalar_dispatches_scalar_arm() {
    // Forces `crate::isa::cpu_feature!("avx2")` to return `false` in a child process
    // via `APR_FORCE_ISA=scalar`, killing both mutating `cpu_feature!("avx2") -> true`
    // and deleting the `else` scalar arm on AVX2 hosts.
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let mut blk = [0u8; Q8_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        for j in 0..Q8_0_BLOCK_ELEMS {
            let v: i8 = match j {
                0 => -128,
                31 => 127,
                _ => (j as i8) * 3 - 45,
            };
            blk[2 + j] = v.to_le_bytes()[0];
        }
        let mut out = [-999.0f32; Q8_0_BLOCK_ELEMS];
        reset_calls();
        dequantize_q8_0_into(&blk, &mut out).unwrap();
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        for (j, &got) in out.iter().enumerate() {
            let want = 0.5f32 * f32::from(i8::from_le_bytes([blk[2 + j]]));
            assert_eq!(got.to_bits(), want.to_bits(), "scalar lane {j}");
        }
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::dequant::avx2_q80_tests::q8_0_apr_force_isa_scalar_dispatches_scalar_arm",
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
fn q8_0_avx2_special_f16_scales_and_shape_errors() {
    let scale_bits: [u16; 6] = [0x3800, 0x3C00, 0x4000, 0x0000, 0x0001, 0x7C00];
    let mut data = vec![0u8; scale_bits.len() * Q8_0_BLOCK_BYTES];
    for (b, &bits) in scale_bits.iter().enumerate() {
        let off = b * Q8_0_BLOCK_BYTES;
        data[off..off + 2].copy_from_slice(&bits.to_le_bytes());
        for j in 0..Q8_0_BLOCK_ELEMS {
            let q = ((j as i32 * 7 + b as i32 * 13) % 251 - 125) as i8;
            data[off + 2 + j] = q.to_le_bytes()[0];
        }
    }
    reset_calls();
    let got = dequantize_q8_0(&data).unwrap();
    if expect_avx2() {
        assert_eq!(avx2_calls(), scale_bits.len());
        assert_eq!(scalar_calls(), 0);
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), scale_bits.len());
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        let s = f16_to_f32(bits);
        let off = b * Q8_0_BLOCK_BYTES;
        for j in 0..Q8_0_BLOCK_ELEMS {
            let want = s * f32::from(i8::from_le_bytes([data[off + 2 + j]]));
            assert_eq!(got[b * Q8_0_BLOCK_ELEMS + j].to_bits(), want.to_bits());
        }
    }

    let mut nan_blk = [0u8; Q8_0_BLOCK_BYTES];
    nan_blk[0..2].copy_from_slice(&0x7E00u16.to_le_bytes());
    nan_blk[2..].fill(1);
    let nan_out = dequantize_q8_0(&nan_blk).unwrap();
    assert!(nan_out.iter().all(|v| v.is_nan()));

    // 35 bytes = 1 full block + 1 trailing byte into 32-float out:
    // num_blocks == 1 satisfies check_into_len, so only is_multiple_of(34) rejects it.
    let err_35 = dequantize_q8_0_into(&[0u8; Q8_0_BLOCK_BYTES + 1], &mut [0.0f32; 32])
        .expect_err("35 bytes must fail is_multiple_of");
    assert!(
        format!("{err_35}").contains("not a multiple of block size"),
        "unexpected error: {err_35}"
    );
    let err_33 = dequantize_q8_0_into(&[0u8; Q8_0_BLOCK_BYTES - 1], &mut [0.0f32; 32])
        .expect_err("33 bytes must fail");
    assert!(
        format!("{err_33}").contains("not a multiple of block size"),
        "unexpected error: {err_33}"
    );
    let err_out = dequantize_q8_0_into(&[0u8; Q8_0_BLOCK_BYTES], &mut [0.0f32; 31])
        .expect_err("31-float output must fail check_into_len");
    assert!(
        format!("{err_out}").contains("Q8_0"),
        "unexpected error: {err_out}"
    );
}
