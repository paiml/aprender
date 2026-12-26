//! FALSIFY-AW-018/019 (`adamw-kernel-v1.yaml`) for `nn::optim::Adam` and `nn::optim::AdamW`: a
//! finite gradient of any size leaves finite weights and moments, the step count may pass
//! `i32::MAX`, and a step that did not overflow keeps the bits of the old loop.

use super::*;

/// Gives `param` the gradient `grad` and takes one step of `opt`.
fn step_with(param: &mut Tensor, grad: &[f32], opt: &mut dyn FnMut(&mut Tensor)) {
    clear_graph();
    let loss = param.mul(&Tensor::from_slice(grad)).sum();
    loss.backward();
    opt(param);
}

/// The f64 weights of this module's Adam (`l2` on the gradient) or AdamW (`decoupled`), for
/// one weight that starts at 1.
fn exact_weights(grads: &[f32], lr: f64, l2: f64, decoupled: f64) -> Vec<f64> {
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    let (mut p, mut m, mut v) = (1.0f64, 0.0, 0.0);
    let mut out = Vec::new();
    for (t, &g) in (1..).zip(grads) {
        let g = f64::from(g) + l2 * p;
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        let (m_hat, v_hat) = (m / (1.0 - b1.powi(t)), v / (1.0 - b2.powi(t)));
        p = p - lr * decoupled * p - lr * m_hat / (v_hat.sqrt() + eps);
        out.push(p);
    }
    out
}

fn assert_finite(state: &[Vec<f32>], what: &str) {
    for buffer in state {
        assert!(buffer.iter().all(|x| x.is_finite()), "{what}: {buffer:?}");
    }
}

/// A gradient of 1e20 or f32::MAX at t = 1, then ordinary ones. The old code stored v = inf
/// and never moved the weight again (or, with L2, made it NaN).
#[test]
fn falsify_aw_018_nn_huge_gradient_then_ordinary_steps() {
    let lr = 0.001f32;
    for huge in [1e20f32, f32::MAX] {
        let grads = [huge, 0.1, 0.1, -0.2, 0.1, 0.1];
        for kind in 0..3 {
            let (l2, decoupled) = [(0.0f32, 0.0f32), (0.01, 0.0), (0.0, 0.01)][kind];
            let want = exact_weights(&grads, f64::from(lr), f64::from(l2), f64::from(decoupled));
            let mut param = Tensor::from_slice(&[1.0; 5]).requires_grad();
            let mut adam = Adam::new(vec![&mut param], lr).weight_decay(l2);
            let mut adamw = AdamW::new(vec![&mut param], lr).weight_decay(decoupled);
            let mut before = 1.0f32;
            for (k, g) in grads.iter().enumerate() {
                step_with(&mut param, &[*g; 5], &mut |p: &mut Tensor| {
                    if kind == 2 {
                        adamw.step_with_params(&mut [p]);
                    } else {
                        adam.step_with_params(&mut [p]);
                    }
                });
                let what = format!("g {huge:e}, kind {kind}, step {}", k + 1);
                let p = param.data();
                assert!(p.iter().all(|x| x.is_finite()), "{what}: {p:?}");
                let (m, v) = if kind == 2 {
                    (&adamw.m, &adamw.v)
                } else {
                    (&adam.m, &adam.v)
                };
                assert_finite(m, &what);
                assert_finite(v, &what);
                assert!(v.iter().flatten().all(|x| *x >= 0.0), "{what}");
                let now = p[0];
                // Past f32::MAX the second moment is cut to f32::MAX, so only the first step
                // and the moving of the weight are checked for it.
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

/// From t = 2^31 the old code read the step count as a negative exponent. For t beyond 10^6
/// both bias factors are 1 in f32, so every such t takes the same step.
#[test]
fn falsify_aw_019_nn_step_count_above_i32_max() {
    for adamw in [false, true] {
        let run = |t: usize| {
            let start: Vec<f32> = (0..7).map(|i| i as f32 * 0.1 - 0.3).collect();
            let mut param = Tensor::from_slice(&start).requires_grad();
            let mut a = Adam::new(vec![&mut param], 0.01).weight_decay(0.01);
            let mut w = AdamW::new(vec![&mut param], 0.01);
            (a.t, w.t) = (t, t);
            step_with(&mut param, &[0.5; 7], &mut |p: &mut Tensor| {
                if adamw {
                    w.step_with_params(&mut [p]);
                } else {
                    a.step_with_params(&mut [p]);
                }
            });
            param.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        let late = run(1_000_000);
        assert!(late.iter().all(|x| f32::from_bits(*x).is_finite()));
        for t in [i32::MAX as usize, u32::MAX as usize, usize::MAX - 1] {
            assert_eq!(run(t), late, "adamw {adamw}, t {}", t + 1);
        }
    }
}

/// xorshift64: `±10^e` with `e` uniform in `[-lim, lim]`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn magnitude(&mut self, lim: f64) -> f32 {
        let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let x = 10f64.powf(lim * (2.0 * u - 1.0)) as f32;
        if self.next() & 1 == 0 {
            x
        } else {
            -x
        }
    }
}

/// One element of the loops as they were before the overflow fix: `(m, v, p, m_hat, v_hat)`.
#[allow(clippy::too_many_arguments)]
fn old_element(adamw: bool, h: [f32; 5], t: usize, g: f32, m: f32, v: f32, p: f32) -> [f32; 5] {
    let [lr, beta1, beta2, eps, wd] = h;
    let bias_correction1 = 1.0 - beta1.powi(t as i32);
    let bias_correction2 = 1.0 - beta2.powi(t as i32);
    let mut g = g;
    if !adamw && wd != 0.0 {
        g += wd * p;
    }
    let m = beta1 * m + (1.0 - beta1) * g;
    let v = beta2 * v + (1.0 - beta2) * g * g;
    let m_hat = m / bias_correction1;
    let v_hat = v / bias_correction2;
    let mut p = p;
    if adamw {
        p -= lr * wd * p;
    }
    p -= lr * m_hat / (v_hat.sqrt() + eps);
    [m, v, p, m_hat, v_hat]
}

/// FALSIFY-AW-020: where no value of the old loop overflowed, `step_with_params` gives the same
/// bits; where it did not, finite values. Random data, most of it far from overflow.
#[test]
fn falsify_aw_020_nn_optimizers_keep_the_old_bits() {
    let mut rng = Rng(20);
    let (mut same, mut redone) = (0u32, 0u32);
    for round in 0..300 {
        let n = 1 + (rng.next() % 2500) as usize;
        let lim = if round % 4 == 0 { 25.0 } else { 6.0 };
        let grad: Vec<f32> = (0..n).map(|_| rng.magnitude(lim)).collect();
        let m0: Vec<f32> = (0..n).map(|_| rng.magnitude(lim)).collect();
        let v0: Vec<f32> = (0..n).map(|_| rng.magnitude(lim).abs()).collect();
        let p0: Vec<f32> = (0..n).map(|_| rng.magnitude(4.0)).collect();
        let lr = rng.magnitude(3.0).abs().min(1.0);
        let wd = if round % 3 == 0 {
            0.0
        } else {
            rng.magnitude(2.0).abs().min(1.0)
        };
        let t = 1 + (rng.next() % 50) as usize;
        let adamw = round % 2 == 1;
        let h = [lr, 0.9, 0.999, 1e-8, wd];

        let mut param = Tensor::from_slice(&p0).requires_grad();
        let mut a = Adam::new(vec![&mut param], lr).weight_decay(wd);
        let mut w = AdamW::new(vec![&mut param], lr).weight_decay(wd);
        (a.m, a.v, a.t, a.initialized) = (vec![m0.clone()], vec![v0.clone()], t - 1, true);
        (w.m, w.v, w.t, w.initialized) = (vec![m0.clone()], vec![v0.clone()], t - 1, true);
        step_with(&mut param, &grad, &mut |p: &mut Tensor| {
            if adamw {
                w.step_with_params(&mut [p]);
            } else {
                a.step_with_params(&mut [p]);
            }
        });
        let (m, v) = if adamw {
            (&w.m[0], &w.v[0])
        } else {
            (&a.m[0], &a.v[0])
        };
        for i in 0..n {
            let old = old_element(adamw, h, t, grad[i], m0[i], v0[i], p0[i]);
            let new = [m[i], v[i], param.data()[i]];
            if old.iter().all(|x| x.is_finite()) {
                let old = [old[0], old[1], old[2]];
                assert_eq!(old.map(f32::to_bits), new.map(f32::to_bits), "{round} {i}");
                same += 1;
            } else {
                assert!(new.iter().all(|x| x.is_finite()), "{round} {i}: {new:?}");
                redone += 1;
            }
        }
    }
    assert!(same > 50_000 && redone > 500, "{same} {redone}");
}
