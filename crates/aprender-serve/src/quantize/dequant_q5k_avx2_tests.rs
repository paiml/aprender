use super::{
    dequantize_q5_k, for_each_q5k_value, Q5K_DEQ_AVX2_CALLS, Q5K_DEQ_QUERIED_FEATURE,
    Q5K_DEQ_SCALAR_CALLS, QK_K,
};

const Q5_K_SB_BYTES: usize = 176;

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

fn queried_feature() -> Option<&'static str> {
    Q5K_DEQ_QUERIED_FEATURE.with(core::cell::Cell::get)
}

fn assert_avx2_dispatched(expected_blocks: usize, ctx: &str) {
    assert_eq!(
        queried_feature(),
        Some("avx2"),
        "{ctx}: dispatch guard must query literal \"avx2\""
    );
    if crate::isa::permits("avx2") {
        assert!(
            is_x86_feature_detected!("avx2"),
            "{ctx}: x86_64 test host must support AVX2 (fail-closed; set APR_FORCE_ISA=scalar to test scalar)"
        );
        assert_eq!(avx2_calls(), expected_blocks, "{ctx}");
        assert_eq!(
            scalar_calls(),
            0,
            "{ctx}: AVX2 path must not also execute scalar"
        );
    } else {
        assert_eq!(avx2_calls(), 0, "{ctx}");
        assert_eq!(scalar_calls(), expected_blocks, "{ctx}");
    }
}

fn make_q5k_block(d_bits: u16, dmin_bits: u16, seed: usize) -> [u8; Q5_K_SB_BYTES] {
    let mut sb = [0u8; Q5_K_SB_BYTES];
    sb[0..2].copy_from_slice(&d_bits.to_le_bytes());
    sb[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for i in 0..12usize {
        sb[4 + i] = ((0xC0 + i * 19 + seed * 7) & 0xFF) as u8;
    }
    // Exercise all 8 qh bit positions (0..8) asymmetrically across l in 0..32.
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
fn q5_k_avx2_bit_exact_all_8_qh_bits_and_high_bit_scales() {
    let sb = make_q5k_block(0x3800, 0x3400, 0);
    reset_calls();
    let got = dequantize_q5_k(&sb).unwrap();
    assert_eq!(got.len(), QK_K);
    assert_avx2_dispatched(1, "single_block");
    let want = reference_q5k_block(&sb);
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "lane {i}");
    }
}

#[test]
fn q5_k_apr_force_isa_scalar_dispatches_scalar_arm() {
    if std::env::var(crate::isa::ENV).as_deref() == Ok("scalar") {
        let sb = make_q5k_block(0x3800, 0x3400, 3);
        reset_calls();
        let got = dequantize_q5_k(&sb).unwrap();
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
    assert_avx2_dispatched(pairs.len(), "multi_block");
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

    let err = dequantize_q5_k(&[0u8; Q5_K_SB_BYTES + 1]).expect_err("177 bytes must fail");
    assert!(
        format!("{err}").contains("not a multiple of super-block size"),
        "unexpected error: {err}"
    );
}

#[test]
fn q5_k_avx2_sentinel_tail_guards_oob_write() {
    const SENTINEL: f32 = f32::from_bits(0xDEADBEEF);
    let blk = make_q5k_block(0x3800, 0x3400, 3);
    let want = reference_q5k_block(&blk);

    let mut buf = vec![SENTINEL; QK_K + 16];
    let dst: &mut [f32; QK_K] = (&mut buf[..QK_K]).try_into().unwrap();
    if crate::isa::permits("avx2") {
        assert!(
            is_x86_feature_detected!("avx2"),
            "sentinel: x86_64 test host must support AVX2 (fail-closed)"
        );
        // SAFETY: AVX2 support verified above; blk is 176 bytes, dst is 256 f32s.
        unsafe { super::dequantize_q5_k_block_avx2(&blk, dst) };
    } else {
        super::dequantize_q5_k_block_scalar(&blk, dst);
    }
    for i in 0..QK_K {
        assert_eq!(buf[i].to_bits(), want[i].to_bits(), "sentinel i={i}");
    }
    for (j, &s) in buf[QK_K..].iter().enumerate() {
        assert_eq!(
            s.to_bits(),
            SENTINEL.to_bits(),
            "OOB write past out[255] at offset +{j}"
        );
    }
}
