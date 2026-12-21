use super::{
    dequantize_q4_k, dequantize_q4_k_into, extract_scale_min, read_f16, Q4K_AVX2_CALLS,
    Q4K_QUERIED_FEATURE, Q4K_SCALAR_CALLS, QK_K,
};

const Q4_K_SB_BYTES: usize = 144;
const SENTINEL: f32 = -999.0;

fn reset_calls() {
    Q4K_AVX2_CALLS.with(|c| c.set(0));
    Q4K_SCALAR_CALLS.with(|c| c.set(0));
    Q4K_QUERIED_FEATURE.with(|f| f.set(None));
}

fn avx2_calls() -> usize {
    Q4K_AVX2_CALLS.with(core::cell::Cell::get)
}

fn scalar_calls() -> usize {
    Q4K_SCALAR_CALLS.with(core::cell::Cell::get)
}

fn queried_feature() -> Option<&'static str> {
    Q4K_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn expect_avx2() -> bool {
    is_x86_feature_detected!("avx2") && crate::isa::permits("avx2")
}

fn make_q4k_block(d_bits: u16, dmin_bits: u16, seed: usize) -> [u8; Q4_K_SB_BYTES] {
    let mut sb = [0u8; Q4_K_SB_BYTES];
    sb[0..2].copy_from_slice(&d_bits.to_le_bytes());
    sb[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    // Set high bits (6-7) on scales[0..8] and distinct nibbles in scales[8..12]
    // so all 8 sub-blocks (including j >= 4) have distinct scales and mins.
    for i in 0..12usize {
        sb[4 + i] = ((0xC0 + i * 19 + seed * 7) & 0xFF) as u8;
    }
    for i in 0..128usize {
        let lo = ((i + seed) & 0x0F) as u8;
        let hi = ((15 - (i & 0x0F) + (i >> 4) + seed) & 0x0F) as u8;
        sb[16 + i] = lo | (hi << 4);
    }
    sb
}

fn reference_q4k_block(sb: &[u8; Q4_K_SB_BYTES]) -> [f32; QK_K] {
    let d = read_f16(&sb[0..2]);
    let dmin = read_f16(&sb[2..4]);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&sb[4..16]);
    let mut out = [0.0f32; QK_K];
    for chunk in 0..4 {
        let (sc1, m1) = extract_scale_min(&scales, chunk * 2);
        let (sc2, m2) = extract_scale_min(&scales, chunk * 2 + 1);
        for i in 0..32 {
            let byte = sb[16 + chunk * 32 + i];
            out[chunk * 64 + i] = (d * sc1) * f32::from(byte & 0xF) - (dmin * m1);
            out[chunk * 64 + 32 + i] = (d * sc2) * f32::from(byte >> 4) - (dmin * m2);
        }
    }
    out
}

#[test]
fn q4_k_avx2_bit_exact_with_tail_sentinel_and_high_bit_scales() {
    let sb = make_q4k_block(0x3800, 0x3400, 0); // d = 0.5, dmin = 0.25
    let mut buf = [SENTINEL; QK_K + 16];
    reset_calls();
    dequantize_q4_k_into(&sb, &mut buf[..QK_K]).unwrap();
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
    let want = reference_q4k_block(&sb);
    for (i, (&g, &w)) in buf[..QK_K].iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "lane {i}");
    }
    assert_eq!(
        &buf[QK_K..],
        &[SENTINEL; 16],
        "dequantize_q4_k_into must not write past output slice end"
    );
}

#[test]
fn q4_k_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let sb = make_q4k_block(0x3800, 0x3400, 3);
        let mut buf = [SENTINEL; QK_K + 16];
        reset_calls();
        dequantize_q4_k_into(&sb, &mut buf[..QK_K]).unwrap();
        assert_eq!(avx2_calls(), 0, "APR_FORCE_ISA=scalar must bypass AVX2");
        assert_eq!(
            scalar_calls(),
            1,
            "APR_FORCE_ISA=scalar must run scalar arm"
        );
        let want = reference_q4k_block(&sb);
        for (i, (&g, &w)) in buf[..QK_K].iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "scalar lane {i}");
        }
        assert_eq!(&buf[QK_K..], &[SENTINEL; 16]);
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let out = std::process::Command::new(exe)
        .env(crate::isa::ENV, "scalar")
        .args([
            "--exact",
            "quantize::dequant::avx2_q4k_tests::q4_k_apr_force_isa_scalar_dispatches_scalar_arm",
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
fn q4_k_avx2_multi_block_special_scales_and_isolated_shape_errors() {
    let pairs: [(u16, u16); 5] = [
        (0x3800, 0x3400),
        (0xBC00, 0x3800),
        (0x0000, 0x0000),
        (0x0001, 0x0001),
        (0x7C00, 0x0000),
    ];
    let mut data = Vec::with_capacity(pairs.len() * Q4_K_SB_BYTES);
    let mut blocks = Vec::with_capacity(pairs.len());
    for (idx, &(db, dmb)) in pairs.iter().enumerate() {
        let blk = make_q4k_block(db, dmb, idx);
        data.extend_from_slice(&blk);
        blocks.push(blk);
    }
    reset_calls();
    let got = dequantize_q4_k(&data).unwrap();
    if expect_avx2() {
        assert_eq!(avx2_calls(), pairs.len());
        assert_eq!(scalar_calls(), 0);
    } else {
        assert_eq!(avx2_calls(), 0);
        assert_eq!(scalar_calls(), pairs.len());
    }
    for (b, blk) in blocks.iter().enumerate() {
        let want = reference_q4k_block(blk);
        let base = b * QK_K;
        for i in 0..QK_K {
            if want[i].is_nan() {
                assert!(got[base + i].is_nan());
            } else {
                assert_eq!(got[base + i].to_bits(), want[i].to_bits());
            }
        }
    }

    let nan_blk = make_q4k_block(0x7E00, 0x3800, 0);
    let nan_out = dequantize_q4_k(&nan_blk).unwrap();
    assert!(nan_out.iter().all(|v| v.is_nan()));

    // 145 bytes = 1 full super-block + 1 trailing byte into 256-float out:
    // num_super_blocks == 1 satisfies check_into_len, so only is_multiple_of(144) rejects it.
    let err_145 = dequantize_q4_k_into(&[0u8; Q4_K_SB_BYTES + 1], &mut [0.0f32; QK_K])
        .expect_err("145 bytes must fail is_multiple_of");
    assert!(
        format!("{err_145}").contains("not a multiple of super-block size"),
        "unexpected error: {err_145}"
    );
    let err_out = dequantize_q4_k_into(&[0u8; Q4_K_SB_BYTES], &mut [0.0f32; QK_K - 1])
        .expect_err("255-float output must fail check_into_len");
    assert!(format!("{err_out}").contains("Q4_K"));
}
