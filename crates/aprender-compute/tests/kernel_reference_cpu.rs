//! Each x86 SIMD kernel against the simple (scalar) version of the same operation,
//! with odd sizes, empty input and NaN.
//!
//! One test for each operation and backend. A failure prints every case that differs
//! (size, where the NaN stands) with the first differing element and both outputs.
//! An ignored test fails today for the reason it gives; run it with `--ignored`.
//! The kernels this file covers are named in the `covers:` lines; `kernel_inventory`
//! (aprender-contracts) reads them.
//!
//! An operation whose safety contract forbids empty input (`sum`, `max`, `min`,
//! `argmax`, `argmin`) is not called with it.
#![cfg(target_arch = "x86_64")]

use trueno::backends::avx2::Avx2Backend;
use trueno::backends::scalar::ScalarBackend;
use trueno::backends::sse2::Sse2Backend;
use trueno::backends::VectorBackend;

/// Odd sizes around the 4, 8 and 16 lane widths, and empty.
const SIZES: &[usize] = &[0, 1, 3, 5, 7, 9, 15, 17, 31, 33, 63, 65, 127, 129, 1001];
/// Extra output elements that a kernel must leave alone.
const GUARD: usize = 8;
const SENTINEL: f32 = 12345.5;

/// The cases of one test that differ.
type Differ = Vec<String>;

/// Plain values in [-4, 4], no zero, the same for every run.
fn plain(n: usize, salt: u64) -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = (s % 8000) as f32 / 1000.0 - 4.0;
            if v == 0.0 {
                0.5
            } else {
                v
            }
        })
        .collect()
}

/// The plain input, then a NaN at the first, a middle and the last place, then only NaN.
fn inputs(n: usize, salt: u64) -> Vec<(String, Vec<f32>)> {
    let mut all = vec![("plain".to_string(), plain(n, salt))];
    if n == 0 {
        return all;
    }
    let mut places = vec![0, n / 2, n - 1];
    places.dedup();
    for at in places {
        let mut v = plain(n, salt);
        v[at] = f32::NAN;
        all.push((format!("NaN at {at}"), v));
    }
    all.push(("all NaN".to_string(), vec![f32::NAN; n]));
    all
}

/// Both sides take each kind of input, so a NaN stands once in `a` and once in `b`.
fn pairs(n: usize) -> Vec<(String, Vec<f32>, Vec<f32>)> {
    let (pa, pb) = (plain(n, 1), plain(n, 2));
    let mut all: Vec<_> =
        inputs(n, 1).into_iter().map(|(w, a)| (format!("a {w}"), a, pb.clone())).collect();
    all.extend(inputs(n, 2).into_iter().map(|(w, b)| (format!("b {w}"), pa.clone(), b)));
    all
}

fn same(got: f32, want: f32, tol: f32) -> bool {
    got.to_bits() == want.to_bits()
        || (got.is_nan() && want.is_nan())
        || (got - want).abs() <= tol * want.abs().max(1.0)
}

/// Compare two output buffers, the guard included.
fn compare(d: &mut Differ, case: &str, ins: &[&[f32]], got: &[f32], want: &[f32], tol: f32) {
    if let Some(i) = (0..want.len()).find(|&i| !same(got[i], want[i], tol)) {
        let at: Vec<f32> = ins.iter().filter_map(|v| v.get(i).copied()).collect();
        d.push(format!(
            "{case}: element {i}, input {at:?}: simple version {}, kernel {}",
            want[i], got[i]
        ));
    }
}

/// Compare two single results.
fn single(d: &mut Differ, case: &str, a: &[f32], got: f32, want: f32, tol: f32) {
    if !same(got, want, tol) {
        let shown = &a[..a.len().min(5)];
        d.push(format!("{case}: input starts {shown:?}: simple version {want}, kernel {got}"));
    }
}

fn out(n: usize) -> Vec<f32> {
    vec![SENTINEL; n + GUARD]
}

type Unary = unsafe fn(&[f32], &mut [f32]);

fn unary(d: &mut Differ, simple: Unary, kernel: Unary, tol: f32) {
    for &n in SIZES {
        for (what, a) in inputs(n, 1) {
            let (mut w, mut g) = (out(n), out(n));
            unsafe {
                simple(&a, &mut w);
                kernel(&a, &mut g);
            }
            compare(d, &format!("n={n}, {what}"), &[&a], &g, &w, tol);
        }
    }
}

type Binary = unsafe fn(&[f32], &[f32], &mut [f32]);

fn binary(d: &mut Differ, simple: Binary, kernel: Binary, tol: f32) {
    for &n in SIZES {
        for (what, a, b) in pairs(n) {
            let (mut w, mut g) = (out(n), out(n));
            unsafe {
                simple(&a, &b, &mut w);
                kernel(&a, &b, &mut g);
            }
            compare(d, &format!("n={n}, {what}"), &[&a, &b], &g, &w, tol);
        }
    }
}

type Ternary = unsafe fn(&[f32], &[f32], &[f32], &mut [f32]);

fn ternary(d: &mut Differ, simple: Ternary, kernel: Ternary, tol: f32) {
    for &n in SIZES {
        let c = plain(n, 3);
        for (what, a, b) in pairs(n) {
            let (mut w, mut g) = (out(n), out(n));
            unsafe {
                simple(&a, &b, &c, &mut w);
                kernel(&a, &b, &c, &mut g);
            }
            compare(d, &format!("n={n}, {what}"), &[&a, &b, &c], &g, &w, tol);
        }
    }
}

type Scaled = unsafe fn(&[f32], f32, &mut [f32]);

fn scaled(d: &mut Differ, simple: Scaled, kernel: Scaled, tol: f32) {
    for &n in SIZES {
        for (what, a) in inputs(n, 1) {
            for s in [1.5f32, 0.0, f32::NAN] {
                let (mut w, mut g) = (out(n), out(n));
                unsafe {
                    simple(&a, s, &mut w);
                    kernel(&a, s, &mut g);
                }
                compare(d, &format!("n={n}, {what}, scalar {s}"), &[&a], &g, &w, tol);
            }
        }
    }
}

type Clamped = unsafe fn(&[f32], f32, f32, &mut [f32]);

fn clamped(d: &mut Differ, simple: Clamped, kernel: Clamped, tol: f32) {
    for &n in SIZES {
        for (what, a) in inputs(n, 1) {
            let (mut w, mut g) = (out(n), out(n));
            unsafe {
                simple(&a, -1.5, 2.5, &mut w);
                kernel(&a, -1.5, 2.5, &mut g);
            }
            compare(d, &format!("n={n}, {what}"), &[&a], &g, &w, tol);
        }
    }
}

type Lerp = unsafe fn(&[f32], &[f32], f32, &mut [f32]);

fn lerped(d: &mut Differ, simple: Lerp, kernel: Lerp, tol: f32) {
    for &n in SIZES {
        for (what, a, b) in pairs(n) {
            for t in [0.25f32, f32::NAN] {
                let (mut w, mut g) = (out(n), out(n));
                unsafe {
                    simple(&a, &b, t, &mut w);
                    kernel(&a, &b, t, &mut g);
                }
                compare(d, &format!("n={n}, {what}, t {t}"), &[&a, &b], &g, &w, tol);
            }
        }
    }
}

type Reduce = unsafe fn(&[f32]) -> f32;

fn reduced(d: &mut Differ, simple: Reduce, kernel: Reduce, tol: f32, sizes: &[usize]) {
    for &n in sizes {
        for (what, a) in inputs(n, 1) {
            let (w, g) = unsafe { (simple(&a), kernel(&a)) };
            single(d, &format!("n={n}, {what}"), &a, g, w, tol);
        }
    }
}

fn total(d: &mut Differ, simple: Reduce, kernel: Reduce, tol: f32) {
    reduced(d, simple, kernel, tol, SIZES);
}

/// `SIZES` starts with the empty input, which the contract of the operation forbids.
fn total_nonempty(d: &mut Differ, simple: Reduce, kernel: Reduce, tol: f32) {
    reduced(d, simple, kernel, tol, &SIZES[1..]);
}

type Dot = unsafe fn(&[f32], &[f32]) -> f32;

fn dotted(d: &mut Differ, simple: Dot, kernel: Dot, tol: f32) {
    for &n in SIZES {
        for (what, a, b) in pairs(n) {
            let (w, g) = unsafe { (simple(&a, &b), kernel(&a, &b)) };
            single(d, &format!("n={n}, {what}"), &a, g, w, tol);
        }
    }
}

type Index = unsafe fn(&[f32]) -> usize;

fn index(d: &mut Differ, simple: Index, kernel: Index, _tol: f32) {
    for &n in &SIZES[1..] {
        for (what, a) in inputs(n, 1) {
            let (w, g) = unsafe { (simple(&a), kernel(&a)) };
            if g != w {
                d.push(format!("n={n}, {what}: simple version index {w}, kernel index {g}"));
            }
        }
    }
}

/// The scalar formulas of three activations without their debug-only contract asserts,
/// which panic on the empty and NaN input this file is about.
struct Formula;

impl Formula {
    fn map(a: &[f32], result: &mut [f32], f: impl Fn(f32) -> f32) {
        for (r, &x) in result.iter_mut().zip(a) {
            *r = f(x);
        }
    }

    unsafe fn sigmoid(a: &[f32], result: &mut [f32]) {
        Self::map(a, result, |x| match x {
            x if x < -50.0 => 0.0,
            x if x > 50.0 => 1.0,
            x => 1.0 / (1.0 + (-x).exp()),
        });
    }

    unsafe fn gelu(a: &[f32], result: &mut [f32]) {
        Self::map(a, result, |x| {
            0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * (x * x * x))).tanh())
        });
    }

    unsafe fn swish(a: &[f32], result: &mut [f32]) {
        Self::map(a, result, |x| match x {
            x if x < -50.0 => 0.0,
            x if x > 50.0 => x,
            x => x * (1.0 / (1.0 + (-x).exp())),
        });
    }
}

macro_rules! kernels {
    ($backend:ident, $b:ty, $feature:tt, $($(#[$m:meta])* $kind:ident $op:ident $simple:ty, $tol:expr;)*) => {
        mod $backend {
            use super::*;
            $(
                #[test]
                $(#[$m])*
                fn $op() {
                    if !std::arch::is_x86_feature_detected!($feature) {
                        eprintln!("NOT MEASURED: this processor has no {}", $feature);
                        return;
                    }
                    let mut d = Differ::new();
                    $kind(&mut d, <$simple>::$op, <$b>::$op, $tol);
                    let first = &d[..d.len().min(8)];
                    assert!(d.is_empty(), "{} cases differ, first:\n{}", d.len(), first.join("\n"));
                }
            )*
        }
    };
}

/// Relative tolerance for a different order of addition.
const SUM: f32 = 1e-4;
/// Relative tolerance for a polynomial in place of the maths library.
const APPROX: f32 = 1e-3;

// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: add sub mul div dot sum argmax argmin sum_kahan
// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: norm_l2 norm_l1 scale abs clamp lerp fma relu
// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: exp gelu tanh sqrt recip ln log2 log10 sin cos
// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: tan floor ceil round
// Reached through those: `log_sse2` (ln, log2, log10), `sin_or_cos_sse2` (sin, cos),
// `sincos_eval_f32x4` (sin, cos, tan), `tan_sse2`, `floor_or_ceil` and `round_sse2`.
// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: log_sse2 sin_or_cos_sse2 sincos_eval_f32x4
// covers: cpu:crates/aprender-compute/src/backends/sse2/mod.rs:: tan_sse2 floor_or_ceil round_sse2
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/arithmetic.rs:: add sub mul div
// Inside the reductions, `dot` and `sum` use `horizontal_sum_ps`; `argmax` and `argmin`
// use `arg_extrema_with_limit`.
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/reductions.rs:: dot sum sum_kahan argmax argmin
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/reductions.rs:: horizontal_sum_ps arg_extrema_with_limit
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/elementwise.rs:: norm_l1 scale abs clamp lerp
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/elementwise.rs:: fma relu sqrt recip
// `exp`, `gelu` and `tanh` use `exp_approx_sse2`.
// covers: cpu:crates/aprender-compute/src/backends/sse2/ops/activations.rs:: exp gelu tanh exp_approx_sse2
kernels! { sse2, Sse2Backend, "sse2",
    binary add ScalarBackend, 0.0;
    binary sub ScalarBackend, 0.0;
    binary mul ScalarBackend, 0.0;
    binary div ScalarBackend, 0.0;
    dotted dot ScalarBackend, SUM;
    total_nonempty sum ScalarBackend, SUM;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total_nonempty max ScalarBackend, 0.0;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total_nonempty min ScalarBackend, 0.0;
    index argmax ScalarBackend, 0.0;
    index argmin ScalarBackend, 0.0;
    total sum_kahan ScalarBackend, SUM;
    total norm_l2 ScalarBackend, SUM;
    total norm_l1 ScalarBackend, SUM;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total norm_linf ScalarBackend, 0.0;
    scaled scale ScalarBackend, 0.0;
    unary abs ScalarBackend, 0.0;
    clamped clamp ScalarBackend, 0.0;
    lerped lerp ScalarBackend, 1e-6;
    ternary fma ScalarBackend, 1e-6;
    unary relu ScalarBackend, 0.0;
    unary exp ScalarBackend, APPROX;
    #[ignore = "fails today: wrong polynomial, 0.8372067 for 0.8352084 at input 1.623"]
    unary sigmoid Formula, APPROX;
    unary gelu Formula, APPROX;
    #[ignore = "fails today: wrong polynomial, 1.3587866 for 1.3555434 at input 1.623"]
    unary swish Formula, APPROX;
    unary tanh ScalarBackend, APPROX;
    unary sqrt ScalarBackend, 0.0;
    unary recip ScalarBackend, 0.0;
    unary ln ScalarBackend, APPROX;
    unary log2 ScalarBackend, APPROX;
    unary log10 ScalarBackend, APPROX;
    unary sin ScalarBackend, APPROX;
    unary cos ScalarBackend, APPROX;
    unary tan ScalarBackend, APPROX;
    unary floor ScalarBackend, 0.0;
    unary ceil ScalarBackend, 0.0;
    unary round ScalarBackend, 0.0;
}

// covers: cpu:crates/aprender-compute/src/backends/avx2/mod.rs:: add sub mul div dot sum argmax argmin
// covers: cpu:crates/aprender-compute/src/backends/avx2/mod.rs:: norm_l2 norm_l1 scale abs lerp fma relu
// covers: cpu:crates/aprender-compute/src/backends/avx2/mod.rs:: exp tanh sqrt recip ln log2 log10 floor ceil round
// Reached through those: `exp_f32x8` (exp, tanh), `tanh_avx2` and `log_avx2` (ln, log2, log10).
// covers: cpu:crates/aprender-compute/src/backends/avx2/mod.rs:: exp_f32x8 tanh_avx2 log_avx2
// The sizes here are below the threshold of the streaming add, so `add` runs `add_cached`.
// covers: cpu:crates/aprender-compute/src/backends/avx2/ops/arithmetic.rs:: add add_cached sub mul div
// covers: cpu:crates/aprender-compute/src/backends/avx2/ops/reductions.rs:: dot sum sum_kahan argmax argmin
kernels! { avx2, Avx2Backend, "avx2",
    binary add ScalarBackend, 0.0;
    binary sub ScalarBackend, 0.0;
    binary mul ScalarBackend, 0.0;
    binary div ScalarBackend, 0.0;
    dotted dot ScalarBackend, SUM;
    total_nonempty sum ScalarBackend, SUM;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total_nonempty max ScalarBackend, 0.0;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total_nonempty min ScalarBackend, 0.0;
    index argmax ScalarBackend, 0.0;
    index argmin ScalarBackend, 0.0;
    total sum_kahan ScalarBackend, SUM;
    total norm_l2 ScalarBackend, SUM;
    total norm_l1 ScalarBackend, SUM;
    #[ignore = "fails today: a NaN changes or loses the result"]
    total norm_linf ScalarBackend, 0.0;
    scaled scale ScalarBackend, 0.0;
    unary abs ScalarBackend, 0.0;
    #[ignore = "fails today: keeps NaN where the simple version and SSE2 give the lower bound"]
    clamped clamp ScalarBackend, 0.0;
    lerped lerp ScalarBackend, 1e-6;
    ternary fma ScalarBackend, 1e-6;
    unary relu ScalarBackend, 0.0;
    unary exp ScalarBackend, APPROX;
    #[ignore = "fails today: a debug-only check panics on empty input"]
    unary sigmoid Formula, APPROX;
    #[ignore = "fails today: a debug-only check panics on empty input"]
    unary gelu Formula, APPROX;
    #[ignore = "fails today: a debug-only check panics on a NaN"]
    unary swish Formula, APPROX;
    unary tanh ScalarBackend, APPROX;
    unary sqrt ScalarBackend, 0.0;
    unary recip ScalarBackend, 0.0;
    unary ln ScalarBackend, APPROX;
    unary log2 ScalarBackend, APPROX;
    unary log10 ScalarBackend, APPROX;
    unary floor ScalarBackend, 0.0;
    unary ceil ScalarBackend, 0.0;
    unary round ScalarBackend, 0.0;
}
