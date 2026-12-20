use super::*;
use crate::quantize::fp8_block128::{quantize_blocks, FP8_BLOCK_SIZE, FP8_E4M3_MAX};

fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

fn reduce_group128(mut sdata: [f32; 128]) -> f32 {
    let mut stride = 64;
    while stride > 0 {
        for tid in 0..stride {
            sdata[tid] = nan_max(sdata[tid], sdata[tid + stride]);
        }
        stride >>= 1;
    }
    sdata[0]
}

/// Pure-Rust simulation of the 128-thread `fp8_absmax_group128` NaN-propagating tree schedule.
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
            out[row * k_blocks + bk] = reduce_group128(sdata);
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
    assert!(build_fp8_absmax_group128_plan(ok_s, ok_o, [65_536, 128]).is_err());
    assert!(build_fp8_absmax_group128_plan(ok_s, ok_o, [2, 0]).is_err());
    let max_y = build_fp8_absmax_group128_plan(ok_s, ok_o, [65_535, 128]).unwrap();
    assert_eq!(max_y.3, Fp8Grid3((1, 65_535, 1)));
}

#[test]
fn plan_arg_ptrs_match_ptx_param_order_with_distinct_addresses() {
    let mut plan =
        build_fp8_absmax_group128_plan(Fp8ActSrcPtr(0x1004), Fp8ScaleOutPtr(0x2008), [3, 261])
            .unwrap();
    let ptrs = plan.arg_ptrs();
    assert_ne!(ptrs[0], ptrs[1]);
    assert_ne!(ptrs[1], ptrs[2]);
    assert_ne!(ptrs[0], ptrs[2]);
    // SAFETY: ptrs point to live fields of `plan` in exact PTX order (param_out, param_in, param_cols).
    unsafe {
        assert_eq!(*(ptrs[0] as *const u64), 0x2008);
        assert_eq!(*(ptrs[1] as *const u64), 0x1004);
        assert_eq!(*(ptrs[2] as *const u32), 261);
    }
}

#[test]
fn plan_computes_exact_grid_and_block_newtypes_for_exact_and_tail_cols() {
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
        assert_eq!(p.3, Fp8Grid3((exp_kb, rows, 1)));
        assert_eq!(p.4, Fp8Block3((128, 1, 1)));
    }
}

#[test]
fn ptx_matches_exact_golden_with_tail_guard_nan_prop_and_both_barriers() {
    let expected = ".version 7.5\n.target sm_75\n.address_size 64\n\
.visible .entry fp8_absmax_group128(.param .u64 param_out, .param .u64 param_in, .param .u32 param_cols) {\n\
.reg .u64 %rd<5>; .reg .u32 %r<10>; .reg .f32 %f<2>; .reg .pred %p<2>; .shared .align 4 .b32 sdata[128];\n\
ld.param.u64 %rd0, [param_out]; ld.param.u64 %rd1, [param_in]; ld.param.u32 %r0, [param_cols];\n\
mov.u32 %r1, %tid.x; mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ctaid.y; mov.u32 %r4, %nctaid.x;\n\
mad.lo.u32 %r5, %r2, 128, %r1; mov.f32 %f0, 0f00000000; setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_S;\n\
mul.wide.u32 %rd2, %r3, %r0; cvt.u64.u32 %rd3, %r5; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd1, %rd2; ld.global.f32 %f0, [%rd2]; abs.f32 %f0, %f0;\n\
L_S: mov.u32 %r6, sdata; shl.b32 %r7, %r1, 2; add.u32 %r7, %r6, %r7; st.shared.f32 [%r7], %f0; bar.sync 0; mov.u32 %r8, 64;\n\
L_T: setp.ge.u32 %p1, %r1, %r8; @%p1 bra L_K; add.u32 %r9, %r1, %r8; shl.b32 %r9, %r9, 2; add.u32 %r9, %r6, %r9; ld.shared.f32 %f1, [%r9]; setp.nan.f32 %p1, %f0, %f1; max.f32 %f0, %f0, %f1; @%p1 mov.f32 %f0, 0f7FC00000; st.shared.f32 [%r7], %f0;\n\
L_K: bar.sync 0; shr.u32 %r8, %r8, 1; setp.ne.u32 %p1, %r8, 0; @%p1 bra L_T; setp.ne.u32 %p0, %r1, 0; @%p0 bra L_E;\n\
mul.wide.u32 %rd4, %r3, %r4; cvt.u64.u32 %rd3, %r2; add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; st.global.f32 [%rd4], %f0;\n\
L_E: ret;\n}";
    assert_eq!(FP8_ABSMAX_GROUP128_PTX, expected);
}

#[test]
fn schedule_matches_quantize_blocks_1x128_absmax_and_propagates_partial_nan() {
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
    // Partial NaN in a single lane must propagate NaN to that group's absmax (never drop to finite).
    src[cols + 17] = f32::NAN;
    let nan_out = simulate_fp8_absmax_group128(&src, rows, cols);
    assert!(nan_out[3].is_nan(), "row 1 k_block 0 must propagate NaN");
    assert!(nan_out[0].is_finite() && nan_out[4].is_finite());
}
