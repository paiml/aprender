//! FALSIFY-AW-024/025 (`adamw-kernel-v1.yaml`) for `optim::Adam`: a finite gradient of any
//! size leaves finite weights and moments, and a step that did not overflow keeps the bits
//! of the old loop.

use super::Adam;
use crate::primitives::Vector;

fn state(opt: &Adam) -> (&[f32], &[f32]) {
    let m = opt.m.as_deref().expect("a step was taken");
    let v = opt.v.as_deref().expect("a step was taken");
    (m, v)
}

/// The f64 weights of the same rule for one weight that starts at 1.
fn exact_weights(grads: &[f32], lr: f64) -> Vec<f64> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (mut p, mut m, mut v) = (1.0f64, 0.0, 0.0);
    let mut out = Vec::new();
    for (t, &g) in (1..).zip(grads) {
        let g = f64::from(g);
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        let lr_t = lr * (1.0 - b2.powi(t)).sqrt() / (1.0 - b1.powi(t));
        p -= lr_t * m / (v.sqrt() + eps);
        out.push(p);
    }
    out
}

/// A huge gradient at t = 1, then ordinary ones, on 5 weights (short group) and 40. This rule
/// has no v / (1 - beta2^t), so 1e20 itself does not overflow; from 6e20 on the old code
/// stored v = inf and never moved the weight again.
#[test]
fn falsify_aw_024_huge_gradient_then_ordinary_steps() {
    for n in [5usize, 40] {
        for huge in [1e20f32, -1e21, 1e30, f32::MAX] {
            let grads = [huge, 0.1, 0.1, -0.2, 0.1, 0.1];
            let want = exact_weights(&grads, 0.001);
            let mut opt = Adam::new(0.001);
            let mut params = Vector::from_slice(&vec![1.0f32; n]);
            let mut before = 1.0f32;
            for (k, &g) in grads.iter().enumerate() {
                opt.step(&mut params, &Vector::from_slice(&vec![g; n]));
                let what = format!("n {n}, g {huge:e}, step {}", k + 1);
                let (m, v) = state(&opt);
                let p = params.as_slice();
                for buffer in [m, v, p] {
                    assert!(buffer.iter().all(|x| x.is_finite()), "{what}: {buffer:?}");
                }
                assert!(v.iter().all(|x| *x >= 0.0), "{what}: {v:?}");
                assert!(p.iter().all(|x| *x == p[0]), "{what}: {p:?}");
                // Where v was cut to f32::MAX, only the first step and the moving of the
                // weight are checked.
                if huge == 1e20 || k == 0 {
                    let diff = (f64::from(p[0]) - want[k]).abs();
                    assert!(diff < 1e-5, "{what}: {}, want {}", p[0], want[k]);
                } else {
                    assert_ne!(p[0], before, "{what}: the weight is frozen");
                }
                before = p[0];
            }
        }
    }
}

/// xorshift64: `±10^e` with `e` uniform in `[-lim, lim]`.
fn magnitude(state: &mut u64, lim: f64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let u = (*state >> 11) as f64 / (1u64 << 53) as f64;
    let x = 10f64.powf(lim * (2.0 * u - 1.0)) as f32;
    if *state & 1 == 0 {
        x
    } else {
        -x
    }
}

/// The loop body as it was before the overflow fix.
fn old_element(h: [f32; 4], lr_t: f32, g: f32, s: [f32; 3]) -> [f32; 3] {
    let [_, beta1, beta2, epsilon] = h;
    let [mut m, mut v, mut p] = s;
    m = beta1 * m + (1.0 - beta1) * g;
    v = beta2 * v + (1.0 - beta2) * g * g;
    p -= lr_t * m / (v.sqrt() + epsilon);
    [m, v, p]
}

#[test]
fn falsify_aw_025_ordinary_steps_keep_the_old_bits() {
    let mut seed = 25u64;
    let (mut same, mut redone) = (0u32, 0u32);
    for round in 0..200usize {
        let n = 1 + round * 7;
        let lim = if round % 4 == 0 { 25.0 } else { 6.0 };
        let h = [magnitude(&mut seed, 3.0).abs().min(1.0), 0.9, 0.999, 1e-8];
        let mut opt = Adam::new(h[0]);
        let start: Vec<f32> = (0..n).map(|_| magnitude(&mut seed, 4.0)).collect();
        let mut params = Vector::from_slice(&start);
        for t in 1..=6 {
            let grad: Vec<f32> = (0..n).map(|_| magnitude(&mut seed, lim)).collect();
            let before: Vec<[f32; 3]> = (0..n)
                .map(|i| match (&opt.m, &opt.v) {
                    (Some(m), Some(v)) => [m[i], v[i], params[i]],
                    _ => [0.0, 0.0, params[i]],
                })
                .collect();
            opt.step(&mut params, &Vector::from_slice(&grad));
            let t = t as f32;
            let lr_t = h[0] * (1.0 - h[2].powf(t)).sqrt() / (1.0 - h[1].powf(t));
            let (m, v) = state(&opt);
            for i in 0..n {
                let old = old_element(h, lr_t, grad[i], before[i]);
                let new = [m[i], v[i], params[i]];
                if old.iter().all(|x| x.is_finite()) {
                    assert_eq!(old.map(f32::to_bits), new.map(f32::to_bits), "{round} {i}");
                    same += 1;
                } else {
                    assert!(new.iter().all(|x| x.is_finite()), "{round} {i}: {new:?}");
                    redone += 1;
                }
            }
        }
    }
    assert!(same > 50_000 && redone > 500, "{same} {redone}");
}
