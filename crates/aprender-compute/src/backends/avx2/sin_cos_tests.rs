use super::{
    check_sin_cos_len, Avx2Backend, AVX2_COS_POLY, AVX2_PIO2, AVX2_SIN_POLY, SINCOS_FAST_VECS,
};
use crate::backends::scalar::ScalarBackend;
use crate::backends::VectorBackend;

const SENTINEL: f32 = -999.0;
const SHORT_PANIC_MSG: &str = "result slice shorter than input";

fn reset_fast() {
    SINCOS_FAST_VECS.with(|c| c.set(0));
}

fn fast_vecs() -> usize {
    SINCOS_FAST_VECS.with(core::cell::Cell::get)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

fn assert_within_1ulp(got: f32, want: f32, label: &str) {
    if want == 0.0 {
        assert_eq!(got.to_bits(), want.to_bits(), "{label}");
    } else {
        let ulp = got.to_bits().abs_diff(want.to_bits());
        assert!(
            ulp <= 1,
            "{label}: got={got} ({:#010x}) want={want} ({:#010x}) ulp={ulp}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn run_sin_cos_or_scalar(
    a: &[f32],
    gs: &mut [f32],
    gc: &mut [f32],
    has_avx2: bool,
    expect_fast: usize,
) {
    // SAFETY: AVX2 gated by runtime detection; non-AVX2 hosts exercise ScalarBackend
    // (compared against independent f64 reference, not f32::sin/cos).
    unsafe {
        if has_avx2 {
            reset_fast();
            Avx2Backend::sin(a, gs);
            assert_eq!(fast_vecs(), expect_fast, "sin len={}", a.len());
            reset_fast();
            Avx2Backend::cos(a, gc);
            assert_eq!(fast_vecs(), expect_fast, "cos len={}", a.len());
        } else {
            reset_fast();
            ScalarBackend::sin(a, gs);
            ScalarBackend::cos(a, gc);
            assert_eq!(fast_vecs(), 0, "non-AVX2 host must not increment fast_vecs");
        }
    }
}

#[test]
fn avx2_sin_cos_constants_pinned_exact() {
    assert_eq!(AVX2_PIO2.map(f32::to_bits), [0x3fc9_0000, 0x39fd_a800, 0x3288_85a3]);
    let sin_exp: [f32; 4] = [1.0 / 362_880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0];
    let cos_exp: [f32; 4] = [1.0 / 40_320.0, -1.0 / 720.0, 1.0 / 24.0, -0.5];
    assert_eq!(AVX2_SIN_POLY.map(f32::to_bits), sin_exp.map(f32::to_bits));
    assert_eq!(AVX2_COS_POLY.map(f32::to_bits), cos_exp.map(f32::to_bits));
}

#[test]
fn avx2_sin_and_cos_match_f64_oracle_within_1ulp_across_lengths_and_tails() {
    // Pin assert_within_1ulp: accepts 1 ULP and rejects 2 ULP (kills ulp <= 1 -> <= 2/4).
    assert_within_1ulp(1.0, f32::from_bits(1.0_f32.to_bits() + 1), "1-ulp ok");
    assert!(
        std::panic::catch_unwind(|| {
            assert_within_1ulp(1.0, f32::from_bits(1.0_f32.to_bits() + 2), "2-ulp");
        })
        .is_err(),
        "assert_within_1ulp must reject a 2-ULP delta"
    );

    let base: [f32; 16] = [
        -1024.0,
        -100.5,
        -6.283_185_5,
        -3.141_592_7,
        -1.570_796_4,
        -0.7,
        -0.0,
        0.0,
        f32::from_bits(0x407b_53d2), // measured 1-ULP cos point vs f64 oracle
        0.7,
        1.570_796_4,
        2.2,
        3.8,
        5.4,
        100.5,
        1024.0,
    ];
    let has_avx2 = is_x86_feature_detected!("avx2");
    for &len in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 32, 64] {
        let a: Vec<f32> = (0..len).map(|i| base[i % base.len()]).collect();
        let (mut gs, mut gc) = (vec![SENTINEL; len], vec![SENTINEL; len]);
        run_sin_cos_or_scalar(&a, &mut gs, &mut gc, has_avx2, len / 8);
        for j in 0..len {
            let es = (f64::from(a[j])).sin() as f32;
            let ec = (f64::from(a[j])).cos() as f32;
            assert_within_1ulp(gs[j], es, &format!("sin len={len} j={j} x={}", a[j]));
            assert_within_1ulp(gc[j], ec, &format!("cos len={len} j={j} x={}", a[j]));
        }
    }
}

#[test]
fn avx2_sin_and_cos_bit_exact_quadrants_signed_zero_and_range() {
    // All 4 quadrants (0, 1, 2, 3) + high-range +-100.5/+-1024.0 in one 8-lane vector.
    let v8 = [0.7f32, 2.2, 3.8, 5.4, 100.5, -100.5, 1024.0, -1024.0];
    let z8 = [
        -0.0f32,
        0.0,
        std::f32::consts::FRAC_PI_2,
        std::f32::consts::PI,
        f32::from_bits(0x407b_53d2),
        f32::from_bits(0x407b_53d3),
        -f32::from_bits(0x407b_53d2),
        -f32::from_bits(0x407b_53d3),
    ];
    let (mut sv, mut cv, mut sz, mut cz) =
        ([SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8], [SENTINEL; 8]);
    let has_avx2 = is_x86_feature_detected!("avx2");
    run_sin_cos_or_scalar(&v8, &mut sv, &mut cv, has_avx2, 1);
    run_sin_cos_or_scalar(&z8, &mut sz, &mut cz, has_avx2, 1);

    let want_sv: [u32; 8] = [
        0x3f24_eb73,
        0x3f4e_f99e,
        0xbf1c_a2b7,
        0xbf45_d3e4,
        0xbcfd_9fc2,
        0x3cfd_9fc2,
        0xbe22_5693,
        0x3e22_5693,
    ];
    let want_cv: [u32; 8] = [
        0x3f43_ccb3,
        0xbf16_a803,
        0xbf4a_7cdd,
        0x3f22_7b3d,
        0x3f7f_e095,
        0x3f7f_e095,
        0x3f7c_c335,
        0x3f7c_c335,
    ];
    if has_avx2 {
        assert_eq!(sv.map(f32::to_bits), want_sv);
        assert_eq!(cv.map(f32::to_bits), want_cv);
        // Quadrant-boundary inputs around 2.5*(pi/2) kill +-1 ULP drift of FRAC_2_PI (2/pi).
        assert_eq!(
            cz[4..8].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            vec![0xbf35_04f2, 0xbf35_04ee, 0xbf35_04f2, 0xbf35_04ee]
        );
    } else {
        for j in 0..8 {
            assert_within_1ulp(sv[j], f32::from_bits(want_sv[j]), &format!("sv[{j}]"));
            assert_within_1ulp(cv[j], f32::from_bits(want_cv[j]), &format!("cv[{j}]"));
        }
    }
    assert_eq!(sz[0].to_bits(), 0x8000_0000, "sin(-0.0) == -0.0");
    assert_eq!(sz[1].to_bits(), 0x0000_0000, "sin(+0.0) == +0.0");
    assert_eq!(sz[2].to_bits(), 0x3f80_0000, "sin(pi/2) == 1.0");
    assert_eq!(cz[0].to_bits(), 0x3f80_0000, "cos(-0.0) == 1.0");
    assert_eq!(cz[1].to_bits(), 0x3f80_0000, "cos(+0.0) == 1.0");
    assert_eq!(cz[3].to_bits(), 0xbf80_0000, "cos(pi) == -1.0");
}

#[test]
fn avx2_sin_and_cos_1ulp_guard_edges_specials_and_single_lane_masks() {
    let has_avx2 = is_x86_feature_detected!("avx2");
    let hi_next = f32::from_bits(1024.0_f32.to_bits() + 1);
    let lo_next = f32::from_bits((-1024.0_f32).to_bits() + 1);
    for &edge in &[hi_next, lo_next, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for lane in 0..8usize {
            let mut v = [0.0f32, 0.7, -0.7, 1.0, 2.2, -2.2, 1024.0, -1024.0];
            v[lane] = edge;
            let (mut gs, mut gc) = ([SENTINEL; 8], [SENTINEL; 8]);
            run_sin_cos_or_scalar(&v, &mut gs, &mut gc, has_avx2, 0);
            for j in 0..8 {
                let es = (f64::from(v[j])).sin() as f32;
                let ec = (f64::from(v[j])).cos() as f32;
                if es.is_nan() {
                    assert!(gs[j].is_nan() && gc[j].is_nan());
                } else {
                    assert_within_1ulp(gs[j], es, &format!("edge={edge:?} lane={lane} j={j} sin"));
                    assert_within_1ulp(gc[j], ec, &format!("edge={edge:?} lane={lane} j={j} cos"));
                }
            }
        }
    }
}

#[test]
fn avx2_sin_and_cos_oversized_result_and_short_result_panics() {
    // Host-portable length-guard check runs on every x86_64 host (AVX2 and non-AVX2).
    for &(in_len, out_len) in &[(8usize, 7usize), (16, 15), (9, 8)] {
        let guard_err = std::panic::catch_unwind(|| check_sin_cos_len(in_len, out_len))
            .expect_err("check_sin_cos_len must panic when out_len < in_len");
        assert_eq!(panic_message(guard_err), SHORT_PANIC_MSG);
    }
    check_sin_cos_len(8, 8);
    check_sin_cos_len(8, 12);

    let a = [0.0f32, 0.7, 2.2, 3.8, 5.4, 100.5, -100.5, 1024.0, 0.0];
    let (mut gs, mut gc) = ([SENTINEL; 12], [SENTINEL; 12]);
    let has_avx2 = is_x86_feature_detected!("avx2");
    run_sin_cos_or_scalar(&a, &mut gs, &mut gc, has_avx2, 1);
    assert_eq!(&gs[9..], &[SENTINEL; 3]);
    assert_eq!(&gc[9..], &[SENTINEL; 3]);

    // a=9, result=16 kills mutating `while i + 8 <= len` to `while i + 8 <= result.len()`:
    // at i=8, 8+8 <= 16 would run a 2nd SIMD vector, overwrite result[9..16], and bump fast_vecs to 2.
    let (mut gs16, mut gc16) = ([SENTINEL; 16], [SENTINEL; 16]);
    run_sin_cos_or_scalar(&a, &mut gs16, &mut gc16, has_avx2, 1);
    assert_eq!(&gs16[9..], &[SENTINEL; 7]);
    assert_eq!(&gc16[9..], &[SENTINEL; 7]);
    if !has_avx2 {
        return;
    }

    // Full-chunk short-output cases (a=8/out=7 and a=16/out=15) have no scalar tail,
    // so only the leading `check_sin_cos_len` call catches them before SIMD store.
    for &(in_len, out_len) in &[(8usize, 7usize), (16, 15), (9, 8)] {
        let inp = vec![0.5f32; in_len];
        let sin_err = std::panic::catch_unwind(|| {
            let mut out = vec![0.0f32; out_len];
            // SAFETY: AVX2 verified above; triggers length assertion before pointer access.
            unsafe { Avx2Backend::sin(&inp, &mut out) };
        })
        .expect_err("sin must panic on short result slice");
        assert_eq!(panic_message(sin_err), SHORT_PANIC_MSG);

        let cos_err = std::panic::catch_unwind(|| {
            let mut out = vec![0.0f32; out_len];
            // SAFETY: AVX2 verified above; triggers length assertion before pointer access.
            unsafe { Avx2Backend::cos(&inp, &mut out) };
        })
        .expect_err("cos must panic on short result slice");
        assert_eq!(panic_message(cos_err), SHORT_PANIC_MSG);
    }
}
