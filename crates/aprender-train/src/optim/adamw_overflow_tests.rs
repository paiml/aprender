//! FALSIFY-AW-014/015 (`adamw-kernel-v1.yaml`) for this crate's AdamW: a finite gradient of
//! any size leaves finite weights and moments, and the step count may pass `i32::MAX`.

use super::*;
use crate::autograd::*;

/// The weights an f64 AdamW step gives for one weight that starts at 1, at every step.
fn exact_weights(grads: &[f32], lr: f64, weight_decay: f64) -> Vec<f64> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (mut p, mut m, mut v) = (1.0, 0.0, 0.0);
    let mut out = Vec::new();
    for (t, &g) in (1..).zip(grads) {
        let g = f64::from(g);
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        let lr_t = lr * (1.0 - b2.powi(t)).sqrt() / (1.0 - b1.powi(t));
        p = (1.0 - lr * weight_decay) * p - lr_t * m / (v.sqrt() + eps);
        out.push(p);
    }
    out
}

fn assert_finite_state(opt: &AdamW, what: &str) {
    for buffers in [opt.first_moments(), opt.second_moments()] {
        for buffer in buffers.iter().flatten() {
            assert!(buffer.iter().all(|x| x.is_finite()), "{what}: {buffer:?}");
        }
    }
    let v = opt.second_moments().iter().flatten();
    assert!(v.flat_map(|b| b.iter()).all(|x| *x >= 0.0), "{what}");
}

/// A gradient of 1e20 or f32::MAX at t = 1, then ordinary ones, through `step` and
/// `step_refs`, on 9 weights (the small path) and on 40 (the SIMD one). The old code stored
/// v = inf for both and never moved the weight again.
#[test]
fn falsify_aw_014_huge_gradient_then_ordinary_steps() {
    for huge in [1e20f32, f32::MAX] {
        let grads = [huge, 0.1, 0.1, -0.2, 0.1, 0.1];
        let want = exact_weights(&grads, 0.001, 0.01);
        for n in [9, 40] {
            for refs in [false, true] {
                let mut params = vec![Tensor::from_vec(vec![1.0; n], true)];
                let mut opt = AdamW::default_params(0.001);
                let mut before = 1.0f32;
                for (k, g) in grads.iter().enumerate() {
                    params[0].set_grad(Array1::from_elem(n, *g));
                    if refs {
                        let mut refs: Vec<&mut Tensor> = params.iter_mut().collect();
                        opt.step_refs(&mut refs);
                    } else {
                        opt.step(&mut params);
                    }
                    let what = format!("g {huge:e}, n {n}, refs {refs}, step {}", k + 1);
                    let p = params[0].data();
                    assert!(p.iter().all(|x| x.is_finite()), "{what}: {p:?}");
                    assert!(p.iter().all(|x| x.to_bits() == p[0].to_bits()), "{what}: {p:?}");
                    assert_finite_state(&opt, &what);
                    let now = p[0];
                    // Past f32::MAX the second moment is cut to f32::MAX, so only the first
                    // step and the moving of the weight are checked for it.
                    if huge == 1e20 || k == 0 {
                        let diff = (f64::from(now) - want[k]).abs();
                        assert!(diff < 1e-5, "{what}: {now}, want {}", want[k]);
                    } else {
                        assert_ne!(now, before, "{what}: the weight is frozen");
                    }
                    before = now;
                }
            }
        }
    }
}

/// From t = 2^31 the old code read the step count as a negative exponent and gave NaN. For
/// t beyond 10^6 both bias factors are 1 in f32, so every such t takes the same step.
#[test]
fn falsify_aw_015_step_count_above_i32_max() {
    for n in [9, 40] {
        let run = |t: u64| {
            let start = (0..n).map(|i| i as f32 * 0.1 - 1.0).collect();
            let mut params = vec![Tensor::from_vec(start, true)];
            let mut opt = AdamW::default_params(0.01);
            opt.set_step_count(t);
            params[0].set_grad(Array1::from_elem(n, 0.5));
            opt.step(&mut params);
            assert_eq!(opt.step_count(), t + 1);
            params[0].data().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        let late = run(1_000_000);
        assert!(late.iter().all(|x| f32::from_bits(*x).is_finite()));
        for t in [i32::MAX as u64, u32::MAX as u64, u64::MAX - 1] {
            assert_eq!(run(t), late, "n {n}, t {}", t + 1);
        }
    }
}
