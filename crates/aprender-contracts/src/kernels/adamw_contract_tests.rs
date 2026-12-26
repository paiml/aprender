//! Falsifiers of `adamw-kernel-v1.yaml`, for the scalar, AVX2 and PTX versions.

use super::*;
use crate::kernels::ulp::ulp_distance;
use std::collections::HashMap;

/// One call: hyperparameters `[lr, beta1, beta2, eps, weight_decay]`, step, and buffers.
#[derive(Clone, Debug)]
struct Call {
    h: [f32; 5],
    t: u32,
    p: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

const USUAL: [f32; 5] = [0.001, 0.9, 0.999, 1e-8, 0.01];

impl Call {
    fn new(h: [f32; 5], t: u32, p: &[f32], g: &[f32]) -> Self {
        let zero = vec![0.0; p.len()];
        Self {
            h,
            t,
            p: p.to_vec(),
            g: g.to_vec(),
            m: zero.clone(),
            v: zero,
        }
    }

    fn scalar(&mut self) {
        let [lr, b1, b2, eps, wd] = self.h;
        adamw_step_scalar(
            &mut self.p,
            &self.g,
            &mut self.m,
            &mut self.v,
            lr,
            b1,
            b2,
            eps,
            wd,
            self.t,
        );
    }

    /// The AVX2 version. On a machine without AVX2 this is the scalar one.
    fn simd(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let [lr, b1, b2, eps, wd] = self.h;
            // SAFETY: AVX2 was just detected.
            unsafe {
                adamw_step_avx2(
                    &mut self.p,
                    &self.g,
                    &mut self.m,
                    &mut self.v,
                    lr,
                    b1,
                    b2,
                    eps,
                    wd,
                    self.t,
                );
            }
            return;
        }
        self.scalar();
    }

    fn bits(&self) -> Vec<u32> {
        let all = [&self.p, &self.g, &self.m, &self.v];
        all.iter()
            .flat_map(|x| x.iter().map(|y| y.to_bits()))
            .collect()
    }
}

const VARIANTS: [fn(&mut Call); 2] = [Call::scalar, Call::simd];

/// xorshift64
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// `±10^e` with `e` uniform between `lo` and `hi`.
    fn magnitude(&mut self, lo: f64, hi: f64) -> f32 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let x = 10f64.powf(lo + (hi - lo) * u) as f32;
        if self.next() & 1 == 0 {
            x
        } else {
            -x
        }
    }

    /// A call with 19 parameters, so two AVX2 chunks and a tail of three.
    fn call(&mut self, lim: f64) -> Call {
        let mut call = Call::new(USUAL, 1 + (self.next() % 50) as u32, &[0.0; 19], &[0.0; 19]);
        for i in 0..19 {
            call.p[i] = self.magnitude(-lim, lim);
            call.g[i] = self.magnitude(-lim, lim);
            call.m[i] = self.magnitude(-lim, lim);
            call.v[i] = self.magnitude(-lim, lim).abs();
        }
        call.h = [
            self.magnitude(-6.0, 0.0).abs(),
            0.01 + 0.98 * self.magnitude(-3.0, 0.0).abs(),
            0.9 + 0.099 * self.magnitude(-3.0, 0.0).abs(),
            self.magnitude(-10.0, -3.0).abs(),
            self.magnitude(-5.0, 0.0).abs(),
        ];
        call
    }
}

/// Every pattern of extreme and usual values, for `n` of them at once.
fn extreme_calls() -> Vec<Call> {
    let tiny = f32::from_bits(1);
    let below_one = f32::from_bits(1.0f32.to_bits() - 1);
    let gs = [0.0, tiny, 1.0, -1.9e19, 1e20, -1e38, f32::MAX, f32::MIN];
    let ps = [0.0, 1.0, -1.0, f32::MAX, f32::MIN];
    let mut calls = Vec::new();
    for lr in [tiny, 0.001, 3.0, f32::MAX] {
        for beta1 in [tiny, 0.9, below_one] {
            for beta2 in [tiny, 0.999, below_one] {
                for eps in [tiny, 1e-8, f32::MAX] {
                    for wd in [0.0, 0.01, f32::MAX] {
                        for t in [1, 1000, u32::MAX] {
                            for state in [0.0, f32::MAX] {
                                for p in ps {
                                    let mut call =
                                        Call::new([lr, beta1, beta2, eps, wd], t, &[p; 8], &gs);
                                    call.m = vec![-state; 8];
                                    call.v = vec![state; 8];
                                    calls.push(call);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    calls
}

/// The step in f64, from the contract's equations.
fn exact(call: &Call, i: usize) -> [f64; 3] {
    let [lr, b1, b2, eps, wd] = call.h.map(f64::from);
    let [p, g, m, v] = [call.p[i], call.g[i], call.m[i], call.v[i]].map(f64::from);
    let t = f64::from(call.t);
    let m = b1 * m + (1.0 - b1) * g;
    let v = b2 * v + (1.0 - b2) * g * g;
    let (m_hat, v_hat) = (m / (1.0 - b1.powf(t)), v / (1.0 - b2.powf(t)));
    [p - lr * (m_hat / (v_hat.sqrt() + eps) + wd * p), m, v]
}

#[test]
fn falsify_aw_004_finite_inputs_give_finite_weights_and_moments() {
    for call in extreme_calls() {
        for run in VARIANTS {
            let mut new = call.clone();
            run(&mut new);
            for i in 0..new.p.len() {
                let out = [new.p[i], new.m[i], new.v[i]];
                assert!(out.iter().all(|x| x.is_finite()), "{i} {out:?} {call:?}");
                assert!(new.v[i] >= 0.0, "{i} {out:?} {call:?}");
            }
        }
    }
}

/// A gradient of 1e20 moves the weight by lr like any other first gradient. The old code
/// lost it (v_hat was infinite, so the step was 0), and f32::MAX gave NaN.
#[test]
fn falsify_aw_012_huge_gradients_take_the_right_step() {
    for g in [0.1, 1e20, 1e30, f32::MAX] {
        for run in VARIANTS {
            let call = Call::new(USUAL, 1, &[1.0; 9], &[g; 9]);
            let mut new = call.clone();
            run(&mut new);
            for i in 0..9 {
                let want = exact(&call, i);
                assert!(
                    (f64::from(new.p[i]) - want[0]).abs() < 1e-6,
                    "g {g}: {}",
                    new.p[i]
                );
                let v = want[2].min(f64::from(f32::MAX));
                assert!(
                    (f64::from(new.v[i]) - v).abs() <= 1e-4 * v,
                    "g {g}: {}",
                    new.v[i]
                );
            }
        }
    }
}

#[test]
fn falsify_aw_007_invalid_inputs_are_refused_before_a_write() {
    let good = Call::new(USUAL, 1, &[1.0; 9], &[0.5; 9]);
    let mut bad = Vec::new();
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let values: [&[f32]; 5] = [
        &[0.0, -0.001, nan, inf],
        &[0.0, 1.0, -0.5, 1.5, nan, inf],
        &[0.0, 1.0, -0.5, 1.5, nan, inf],
        &[0.0, -1e-8, nan, inf],
        &[-0.01, nan, inf],
    ];
    for (k, list) in values.iter().enumerate() {
        for &x in *list {
            let mut call = good.clone();
            call.h[k] = x;
            bad.push(call);
        }
    }
    bad.push(Call {
        t: 0,
        ..good.clone()
    });
    for x in [nan, inf, -inf] {
        for at in [0, 8] {
            for buffer in 0..4 {
                let mut call = good.clone();
                [&mut call.p, &mut call.g, &mut call.m, &mut call.v][buffer][at] = x;
                bad.push(call);
            }
        }
    }
    let mut negative = good.clone();
    negative.v[8] = -1.0;
    bad.push(negative);

    for call in bad {
        for run in VARIANTS {
            let mut new = call.clone();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut new)));
            assert!(result.is_err(), "accepted: {call:?}");
            assert_eq!(new.bits(), call.bits(), "written before the refusal");
        }
    }
    for run in VARIANTS {
        run(&mut good.clone());
    }
}

#[test]
fn falsify_aw_008_only_params_and_moments_change() {
    let mut rng = Rng(8);
    for lim in [3.0, 38.0] {
        for _ in 0..200 {
            let call = rng.call(lim);
            for run in VARIANTS {
                let mut new = call.clone();
                run(&mut new);
                let bits = |x: &[f32]| x.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&new.g), bits(&call.g));
                assert_eq!(bits(&new.h), bits(&call.h));
                assert_eq!(new.t, call.t);
            }
        }
    }
}

#[test]
fn falsify_aw_009_second_moment_stays_non_negative() {
    let mut rng = Rng(9);
    for run in VARIANTS {
        let mut call = Call::new(USUAL, 1, &[1.0; 9], &[0.0; 9]);
        for t in 1..=1000 {
            call.t = t;
            for g in &mut call.g {
                *g = rng.magnitude(-45.0, 38.0);
            }
            run(&mut call);
            assert!(call.v.iter().all(|v| *v >= 0.0), "step {t}: {:?}", call.v);
        }
    }
}

#[test]
fn falsify_aw_010_moments_are_averages_of_the_old_value_and_the_gradient() {
    let mut rng = Rng(10);
    for _ in 0..2000 {
        let call = rng.call(9.0);
        for run in VARIANTS {
            let mut new = call.clone();
            run(&mut new);
            for i in 0..19 {
                let [_, m, v] = exact(&call, i);
                let size = f64::from(call.m[i].abs().max(call.g[i].abs()));
                assert!((f64::from(new.m[i]) - m).abs() <= 4.0 * 2f64.powi(-24) * size);
                assert!((f64::from(new.v[i]) - v).abs() <= 8.0 * 2f64.powi(-24) * v);
            }
        }
    }
}

#[test]
fn falsify_aw_001_decay_reaches_the_weight_only() {
    let mut rng = Rng(1);
    for _ in 0..500 {
        let mut call = rng.call(3.0);
        call.h[4] = 0.0;
        let mut decayed = call.clone();
        decayed.h[4] = 0.25;
        for run in VARIANTS {
            let (mut plain, mut with_decay) = (call.clone(), decayed.clone());
            run(&mut plain);
            run(&mut with_decay);
            assert_eq!(plain.m, with_decay.m);
            assert_eq!(plain.v, with_decay.v);
            for i in 0..19 {
                let [lr, p] = [call.h[0], call.p[i]].map(f64::from);
                let decay = f64::from(plain.p[i]) - f64::from(with_decay.p[i]);
                let size = f64::from(plain.p[i]).abs() + p.abs();
                assert!((decay - lr * 0.25 * p).abs() <= 1e-6 * size);
            }
        }
    }
}

#[test]
fn falsify_aw_003_bias_factor_is_at_least_one() {
    let below_one = f32::from_bits(1.0f32.to_bits() - 1);
    for beta in [f32::from_bits(1), 1e-3, 0.5, 0.9, 0.999, below_one] {
        for t in [1, 2, 3, 10, 1000, 10_000, i32::MAX as u32, u32::MAX] {
            let factor = StepCoeffs::checked(&[], &[], &[], &[], 0.1, beta, beta, 1e-8, 0.0, t).bc1;
            assert!(factor.is_finite() && factor >= 1.0, "{beta} {t}: {factor}");
            // Strictly above 1 as long as beta^t is not lost beside 1.
            if f64::from(beta).powf(f64::from(t)) > 2f64.powi(-23) {
                assert!(factor > 1.0, "{beta} {t}: {factor}");
            }
        }
    }
}

#[test]
fn falsify_aw_011_a_training_loop_makes_max_steps_steps() {
    let mut call = Call::new(USUAL, 0, &[1.0], &[1.0]);
    let (max_steps, mut calls) = (100u32, 0);
    while call.t < max_steps {
        let before = max_steps - call.t;
        call.t += 1;
        call.scalar();
        calls += 1;
        assert!(max_steps - call.t < before);
    }
    assert_eq!(calls, max_steps);
    // Each step with a constant gradient moves the weight by about lr.
    assert!((call.p[0] - 0.9).abs() < 2e-3, "{}", call.p[0]);
}

#[test]
fn falsify_aw_005_simd_is_close_to_scalar() {
    let mut rng = Rng(5);
    let mut calls = extreme_calls();
    calls.extend((0..20_000).map(|i| rng.call(if i % 2 == 0 { 4.0 } else { 38.0 })));
    for call in calls {
        let (mut a, mut b) = (call.clone(), call.clone());
        a.scalar();
        b.simd();
        let [lr, _, _, eps, wd] = call.h.map(f64::from);
        let coeffs = StepCoeffs::checked(
            &[],
            &[],
            &[],
            &[],
            call.h[0],
            call.h[1],
            call.h[2],
            call.h[3],
            call.h[4],
            call.t,
        );
        for i in 0..call.p.len() {
            assert_eq!(a.m[i].to_bits(), b.m[i].to_bits(), "m {i} {call:?}");
            assert!(ulp_distance(a.v[i], b.v[i]) <= 8, "v {i} {call:?}");
            if a.v[i] != 0.0 && a.v[i] < f32::MIN_POSITIVE {
                continue; // a subnormal v has lost its relative precision
            }
            let p = f64::from(call.p[i]).abs();
            let m_hat = (f64::from(a.m[i]) * f64::from(coeffs.bc1)).abs();
            let v_hat = f64::from(a.v[i]) * f64::from(coeffs.bc2);
            let parts = [p, lr * m_hat / (v_hat.sqrt() + eps), lr * wd * p];
            let floor = (1.0 + lr) * f64::from(f32::MIN_POSITIVE);
            let largest = parts.iter().fold(floor, |x, y| x.max(*y));
            let diff = (f64::from(a.p[i]) - f64::from(b.p[i])).abs();
            assert!(
                diff <= 8.0 * 2f64.powi(-23) * largest,
                "p {i}: {diff} {call:?}"
            );
        }
    }
}

/// Runs the PTX text for one thread. Knows only the instructions the kernel uses, and takes
/// `sqrt.approx` and `div.approx` as exact, so it checks the program, not a GPU.
fn run_ptx(call: &Call, i: usize) -> [f32; 3] {
    let c = StepCoeffs::checked(
        &call.p, &call.g, &call.m, &call.v, call.h[0], call.h[1], call.h[2], call.h[3], call.h[4],
        call.t,
    );
    let n = call.p.len();
    let mut memory: Vec<f32> = [&call.p, &call.g, &call.m, &call.v]
        .iter()
        .flat_map(|x| x.iter().copied())
        .collect();
    let mut r: HashMap<&str, u64> = HashMap::new();
    for (k, name) in ["[params_ptr]", "[grads_ptr]", "[m_ptr]", "[v_ptr]"]
        .iter()
        .enumerate()
    {
        r.insert(name, (k * n * 4) as u64);
    }
    let floats = [
        ("[lr]", c.lr),
        ("[beta1]", c.beta1),
        ("[beta2]", c.beta2),
        ("[eps]", c.eps),
        ("[wd]", c.weight_decay),
        ("[bc1]", c.bc1),
        ("[bc2]", c.bc2),
        ("0f3F800000", 1.0),
    ];
    for (name, x) in floats {
        r.insert(name, u64::from(x.to_bits()));
    }
    for name in [
        "0d47EFFFFFE0000000",
        "0dC7EFFFFFE0000000",
        "0d3FF0000000000000",
    ] {
        r.insert(name, u64::from_str_radix(&name[2..], 16).expect("hex"));
    }
    for (name, x) in [
        ("[n]", n),
        ("%tid.x", i),
        ("%ntid.x", n),
        ("%ctaid.x", 0),
        ("4", 4),
    ] {
        r.insert(name, x as u64);
    }

    let text = adamw_step_ptx();
    let body = &text[text.find(".reg .pred").expect("registers")..];
    let mut target = None;
    for line in body.lines().map(str::trim).skip(1) {
        if let Some(label) = line.strip_suffix(':') {
            if target == Some(label) {
                target = None;
            }
            continue;
        }
        let code = line.trim_end_matches(';');
        if target.is_some() || code.is_empty() || code.starts_with("//") || code.starts_with('.') {
            continue;
        }
        if let Some(rest) = code.strip_prefix('@') {
            let (pred, label) = rest.split_once(" bra ").expect("branch");
            if r[pred] == 1 {
                target = Some(label);
            }
            continue;
        }
        if code == "ret" {
            break;
        }
        let (op, args) = code.split_once(' ').expect("instruction");
        let args: Vec<&str> = args.split(',').map(str::trim).collect();
        if op == "st.global.f32" {
            let at = r[args[0].trim_matches(['[', ']'])] as usize / 4;
            memory[at] = f32::from_bits(r[args[1]] as u32);
            continue;
        }
        let u = |k: usize| r[args[k]];
        let s = |k: usize| f32::from_bits(u(k) as u32);
        let d = |k: usize| f64::from_bits(u(k));
        let f32_bits = |x: f32| u64::from(x.to_bits());
        let value = match op {
            "mov.u32" | "mov.f32" | "mov.f64" | "ld.param.u32" | "ld.param.u64"
            | "ld.param.f32" => u(1),
            "ld.global.f32" => f32_bits(memory[r[args[1].trim_matches(['[', ']'])] as usize / 4]),
            "mad.lo.u32" => u(1) * u(2) + u(3),
            "mul.wide.u32" => u(1) * u(2),
            "add.u64" => u(1) + u(2),
            "setp.ge.u32" => u64::from(u(1) >= u(2)),
            "and.pred" => u(1) & u(2),
            "testp.finite.f32" => u64::from(s(1).is_finite()),
            "mul.f32" => f32_bits(s(1) * s(2)),
            "add.f32" => f32_bits(s(1) + s(2)),
            "sub.f32" => f32_bits(s(1) - s(2)),
            "div.approx.f32" => f32_bits(s(1) / s(2)),
            "sqrt.approx.f32" => f32_bits(s(1).sqrt()),
            "fma.rn.f32" => f32_bits(s(1).mul_add(s(2), s(3))),
            "cvt.f64.f32" => f64::from(s(1)).to_bits(),
            "cvt.rn.f32.f64" => f32_bits(d(1) as f32),
            "mul.f64" => (d(1) * d(2)).to_bits(),
            "add.f64" => (d(1) + d(2)).to_bits(),
            "sub.f64" => (d(1) - d(2)).to_bits(),
            "div.rn.f64" => (d(1) / d(2)).to_bits(),
            "sqrt.rn.f64" => d(1).sqrt().to_bits(),
            "min.f64" => d(1).min(d(2)).to_bits(),
            "max.f64" => d(1).max(d(2)).to_bits(),
            other => panic!("unknown instruction {other}"),
        };
        r.insert(args[0], value);
    }
    [memory[i], memory[2 * n + i], memory[3 * n + i]]
}

#[test]
fn falsify_aw_013_the_ptx_program_takes_the_same_step() {
    let mut rng = Rng(13);
    let mut calls: Vec<Call> = extreme_calls().into_iter().step_by(7).collect();
    calls.extend((0..200).map(|_| rng.call(4.0)));
    calls.push(Call::new(USUAL, 1, &[1.0; 4], &[0.5, 1e20, 1e30, f32::MAX]));
    let max = f64::from(f32::MAX);
    for call in calls {
        let mut want = call.clone();
        want.scalar();
        for i in 0..call.p.len() {
            let got = run_ptx(&call, i);
            assert!(got.iter().all(|x| x.is_finite()), "{got:?} {call:?}");
            assert!(got[2] >= 0.0);
            assert!(ulp_distance(got[2], want.v[i]) <= 8, "{got:?} {call:?}");
            let [_, m, _] = exact(&call, i);
            let size = f64::from(call.m[i].abs().max(call.g[i].abs()));
            assert!((f64::from(got[1]) - m.clamp(-max, max)).abs() <= 1e-6 * size + 1e-44);
        }
    }
    for g in [0.5, 1e20, 1e30, f32::MAX] {
        let got = run_ptx(&Call::new(USUAL, 1, &[1.0], &[g]), 0);
        assert!((f64::from(got[0]) - 0.99899).abs() < 1e-6, "g {g}: {got:?}");
    }
}
