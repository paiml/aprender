use super::*;
use crate::quantize::fp8_block128::{quantize_blocks, FP8_BLOCK_SIZE, FP8_E4M3_MAX};

/// Pure-Rust simulation of the 128-thread `fp8_absmax_group128` shared-memory tree schedule.
fn simulate_fp8_absmax_group128(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let k_blocks = cols.div_ceil(FP8_BLOCK_SIZE);
    let mut out = vec![0.0f32; rows * k_blocks];
    for row in 0..rows {
        for bk in 0..k_blocks {
            let mut sdata = [0.0f32; 128];
            for tid in 0..128 {
                let col = bk * 128 + tid;
                if col < cols {
                    sdata[tid] = src[row * cols + col].abs();
                }
            }
            let mut stride = 64;
            while stride > 0 {
                for tid in 0..stride {
                    sdata[tid] = sdata[tid].max(sdata[tid + stride]);
                }
                stride >>= 1;
            }
            out[row * k_blocks + bk] = sdata[0];
        }
    }
    out
}

#[test]
fn plan_rejects_null_misaligned_and_zero_dims() {
    let ok_s = Fp8ActSrcPtr(0x1000);
    let ok_o = Fp8ScaleOutPtr(0x2000);
    assert!(build_fp8_absmax_group128_plan(Fp8ActSrcPtr(0), ok_o, [2, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(Fp8ActSrcPtr(0x1002), ok_o, [2, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(ok_s, Fp8ScaleOutPtr(0), [2, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(ok_s, Fp8ScaleOutPtr(0x2001), [2, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(ok_s, ok_o, [0, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(ok_s, ok_o, [2, 0]).is_err());
}

#[test]
fn plan_computes_exact_grid_and_block_for_exact_and_tail_cols() {
    let (s, o) = (Fp8ActSrcPtr(0x1000), Fp8ScaleOutPtr(0x2000));
    for (rows, cols, exp_kb) in [
        (1, 1, 1),
        (4, 128, 1),
        (4, 129, 2),
        (3, 256, 2),
        (5, 261, 3),
    ] {
        let p = build_fp8_absmax_group128_plan(s, o, [rows, cols]).unwrap();
        assert_eq!(p.0, s);
        assert_eq!(p.1, o);
        assert_eq!(p.2, cols);
        assert_eq!(p.3, (exp_kb, rows, 1));
        assert_eq!(p.4, (128, 1, 1));
    }
}

#[test]
fn ptx_pins_entry_params_shared_tree_and_bounds_guard() {
    for needle in [
        ".version 7.5",
        ".target sm_75",
        ".address_size 64",
        ".visible .entry fp8_absmax_group128(.param .u64 param_out, .param .u64 param_in, .param .u32 param_cols)",
        ".shared .align 4 .b32 sdata[128];",
        "mad.lo.u32 %r5, %r2, 128, %r1;",
        "setp.ge.u32 %p0, %r5, %r0;",
        "abs.f32 %f0, %f0;",
        "mov.u32 %r8, 64;",
        "max.f32 %f0, %f0, %f1;",
        "bar.sync 0;",
        "shr.u32 %r8, %r8, 1;",
        "st.global.f32 [%rd4], %f0;",
    ] {
        assert!(
            FP8_ABSMAX_GROUP128_PTX.contains(needle),
            "missing PTX needle: {needle}"
        );
    }
}

#[test]
fn schedule_matches_quantize_blocks_1x128_absmax_on_tail_and_outlier() {
    let (rows, cols) = (3, 261);
    let mut src: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29) % 41) as f32 - 20.0) * 0.03)
        .collect();
    src[0] = -871.0;
    src[cols + 260] = 42.5;
    let got = simulate_fp8_absmax_group128(&src, rows, cols);
    let (_, sc) = quantize_blocks(&src, [rows, cols], [1, FP8_BLOCK_SIZE]).unwrap();
    assert_eq!(got.len(), sc.len());
    assert!((got[0] - 871.0).abs() < 1e-6);
    assert!((got[5] - 42.5).abs() < 1e-6);
    for (g, s) in got.iter().zip(sc.iter()) {
        assert!(
            (g - s * FP8_E4M3_MAX).abs() < 1e-4,
            "got={g}, expected={}",
            s * FP8_E4M3_MAX
        );
    }
}
