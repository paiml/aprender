use super::{Sse2Backend, SSE2_TAN_COS_MIN, TAN_FAST_VECS};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;

fn reset_fast() {
    TAN_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    TAN_FAST_VECS.with(core::cell::Cell::get)
}

#[test]
fn sse2_tan_matches_scalar_across_lengths_and_tails() {
    assert_eq!(SSE2_TAN_COS_MIN.to_bits(), 0x3a83_1288);
    let base: [f32; 16] = [
        -1024.0,
        -100.5,
        -3.0,
        -1.2,
        -0.785_398_2,
        -0.5,
        -0.0,
        0.0,
        0.25,
        0.7,
        0.785_398_2,
        1.2,
        2.2,
        3.8,
        100.5,
        1024.0,
    ];
    for &len in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut got, mut exp) = (vec![SENTINEL; len], vec![0.0f32; len]);
        reset_fast();
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            Sse2Backend::tan(&a, &mut got);
            ScalarBackend::tan(&a, &mut exp);
        }
        assert_eq!(fast_vecs(), len / 4, "tan len={len}");
        for j in 0..len {
            let rel = (got[j] - exp[j]).abs() / exp[j].abs().max(1.0);
            assert!(rel <= 3e-7, "tan len={len} j={j} x={}: got={} exp={}", a[j], got[j], exp[j]);
        }
    }
}

#[test]
fn sse2_tan_bit_exact_quadrants_signed_zero_and_overwrite_witnesses() {
    // 0-ULP quadrant pins: lane 0 tan(0.7) == 0x3f57_a035 != scalar 0x3f57_a036 kills
    // tail i..len -> 0..len and fallback i..i+4 -> 0..i+4 overwrite.
    let q5 = [0.7f32, 2.2, 3.8, 5.4, std::f32::consts::FRAC_PI_2];
    let mut got = [SENTINEL; 5];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::tan(&q5, &mut got) };
    assert_eq!(fast_vecs(), 1);
    let g4: [u32; 4] = core::array::from_fn(|j| got[j].to_bits());
    assert_eq!(g4, [0x3f57_a035, 0xbfaf_d96e, 0x3f46_07c4, 0xbf9b_d85f]);
    assert_ne!(got[0].to_bits(), 0.7_f32.tan().to_bits());

    // SIMD chunk followed by pole fallback chunk kills fallback prefix i..i+4 -> 0..i+4.
    let mixed = [0.7f32, 2.2, 3.8, 5.4, 1.570_796_4, 1.570_796_4, 1.570_796_4, 1.570_796_4];
    let mut mout = [SENTINEL; 8];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::tan(&mixed, &mut mout) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(mout[0].to_bits(), 0x3f57_a035);

    // Exact IEEE-754 signed zero and +-pi/4 -> +-1.0.
    let z = [-0.0f32, 0.0, 0.785_398_2, -0.785_398_2];
    let mut zout = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::tan(&z, &mut zout) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(zout.map(f32::to_bits), [0x8000_0000, 0x0000_0000, 0x3f80_0000, 0xbf80_0000]);
}

#[test]
fn sse2_tan_1ulp_range_and_pole_guards_across_lanes() {
    // 1-ULP range edges +-next_up(1024.0), +-Inf, NaN, and pole/near-pole (cos < 1e-3) fallback.
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-1024.0_f32).to_bits() + 1);
    // Exact pole-guard boundary: x_at has |cos_simd(x_at)| == SSE2_TAN_COS_MIN (0x3a83_1288)
    // bit-exact (takes fast path; kills _mm_cmpge_ps -> _mm_cmpgt_ps), while x_out (1 ULP
    // closer to pi/2) has |cos_simd| < SSE2_TAN_COS_MIN and falls back.
    let x_at = f32::from_bits(0x3fc8_ef16);
    let x_out = f32::from_bits(0x3fc8_ef17);
    let mut c_at = [0.0f32; 4];
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::cos(&[x_at, -x_at, x_at, -x_at], &mut c_at) };
    for &c in &c_at {
        assert_eq!(c.abs().to_bits(), SSE2_TAN_COS_MIN.to_bits());
    }
    let mut fast_near = [SENTINEL; 4];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
    unsafe { Sse2Backend::tan(&[x_at, -x_at, x_at, -x_at], &mut fast_near) };
    assert_eq!(fast_vecs(), 1, "|cos_simd(x_at)| == SSE2_TAN_COS_MIN must take fast path");

    for &edge in &[
        hi_next,
        lo_next,
        x_out,
        -x_out,
        std::f32::consts::FRAC_PI_2,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        for lane in 0..4usize {
            let mut v = [0.0f32, 0.5, -0.5, 0.25];
            v[lane] = edge;
            let (mut got, mut exp) = ([SENTINEL; 4], [0.0f32; 4]);
            reset_fast();
            // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
            unsafe {
                Sse2Backend::tan(&v, &mut got);
                ScalarBackend::tan(&v, &mut exp);
            }
            assert_eq!(fast_vecs(), 0, "edge={edge:?} lane={lane}");
            for j in 0..4 {
                if exp[j].is_nan() {
                    assert!(got[j].is_nan());
                } else {
                    assert_eq!(got[j].to_bits(), exp[j].to_bits());
                }
            }
        }
    }
}

#[test]
fn sse2_tan_all_15_non_full_masks_range_and_pole() {
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    for mask in 0u8..15u8 {
        let (mut vr, mut vp) = ([0.0f32; 4], [0.0f32; 4]);
        for lane in 0..4usize {
            let ok = (mask >> lane) & 1 == 1;
            vr[lane] = if ok { 1024.0 } else { hi_next };
            vp[lane] = if ok { 1.5697 } else { 1.5699 };
        }
        let (mut gr, mut er, mut gp, mut ep) =
            ([SENTINEL; 4], [0.0f32; 4], [SENTINEL; 4], [0.0f32; 4]);
        // SAFETY: SSE2 is baseline on x86_64 and slice lengths match.
        unsafe {
            reset_fast();
            Sse2Backend::tan(&vr, &mut gr);
            assert_eq!(fast_vecs(), 0, "range mask={mask:#04x}");
            ScalarBackend::tan(&vr, &mut er);
            reset_fast();
            Sse2Backend::tan(&vp, &mut gp);
            assert_eq!(fast_vecs(), 0, "pole mask={mask:#04x}");
            ScalarBackend::tan(&vp, &mut ep);
        }
        assert_eq!(gr.map(f32::to_bits), er.map(f32::to_bits));
        assert_eq!(gp.map(f32::to_bits), ep.map(f32::to_bits));
    }
}

#[test]
fn sse2_tan_oversized_result_leaves_tail_untouched() {
    let a = [0.0f32, 0.7, 2.2, 3.8, 0.5];
    let mut got = [SENTINEL; 8];
    reset_fast();
    // SAFETY: SSE2 is baseline on x86_64 and result.len() >= a.len().
    unsafe { Sse2Backend::tan(&a, &mut got) };
    assert_eq!(fast_vecs(), 1);
    assert_eq!(&got[5..], &[SENTINEL; 3]);
}

#[test]
#[should_panic(expected = "result slice shorter than input")]
fn sse2_tan_panics_when_result_too_short() {
    let a = [0.5f32; 5];
    let mut out = [0.0f32; 4];
    // SAFETY: triggers length assertion before pointer access.
    unsafe { Sse2Backend::tan(&a, &mut out) };
}
