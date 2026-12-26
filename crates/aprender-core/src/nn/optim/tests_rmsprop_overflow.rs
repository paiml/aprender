//! `RMSprop`: a finite gradient of any size leaves a finite state, and a step that did not
//! overflow keeps the bits of the old loop.

use super::*;

fn step_with(opt: &mut RMSprop, param: &mut Tensor, grad: &[f32]) {
    clear_graph();
    let loss = param.mul(&Tensor::from_slice(grad)).sum();
    loss.backward();
    opt.step_with_params(&mut [param]);
}

/// A huge gradient, then ordinary ones. The old code stored v = inf for a gradient above about
/// 2e20 and never moved the weight again. With alpha = 0.5 a finite v, f32::MAX included, is
/// back at the size of the ordinary gradients well within 200 steps.
#[test]
fn rmsprop_huge_gradient_then_ordinary_steps() {
    for huge in [1e20f32, -1e21, 1e30, f32::MAX] {
        for (momentum, wd) in [(0.0f32, 0.0f32), (0.9, 0.0), (0.0, 0.01)] {
            for n in [5usize, 40] {
                let what = format!("g {huge:e}, momentum {momentum}, wd {wd}, n {n}");
                let mut param = Tensor::from_slice(&vec![1.0; n]).requires_grad();
                let mut opt = RMSprop::new(vec![&mut param], 0.01)
                    .alpha(0.5)
                    .momentum(momentum)
                    .weight_decay(wd);
                step_with(&mut opt, &mut param, &vec![huge; n]);
                let first = param.data()[0];
                // g / sqrt(0.5 g^2) is the sign of g times sqrt(2)
                let want = 1.0 - 0.01 * 2f32.sqrt() * huge.signum();
                assert!((first - want).abs() < 1e-5, "{what}: {first}, want {want}");
                for _ in 0..200 {
                    step_with(&mut opt, &mut param, &vec![0.1; n]);
                    for buffer in [&opt.v[0][..], &opt.buffer[0][..], param.data()] {
                        assert!(buffer.iter().all(|x| x.is_finite()), "{what}: {buffer:?}");
                    }
                    assert!(opt.v[0].iter().all(|x| *x >= 0.0), "{what}");
                }
                let last = param.data()[0];
                assert!(last < first - 0.1, "{what}: frozen at {last}, was {first}");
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

/// The loop body as it was before the overflow fix: `(buffer, v, param)`.
fn old_element(h: [f32; 5], g: f32, s: [f32; 3]) -> [f32; 3] {
    let [lr, alpha, eps, weight_decay, momentum] = h;
    let ([mut buffer, mut v, mut p], mut g) = (s, g);
    if weight_decay != 0.0 {
        g += weight_decay * p;
    }
    v = alpha * v + (1.0 - alpha) * g * g;
    let update = g / (v.sqrt() + eps);
    if momentum > 0.0 {
        buffer = momentum * buffer + update;
        p -= lr * buffer;
    } else {
        p -= lr * update;
    }
    [buffer, v, p]
}

#[test]
fn rmsprop_ordinary_steps_keep_the_old_bits() {
    let mut seed = 26u64;
    let (mut same, mut redone) = (0u32, 0u32);
    for round in 0..200usize {
        let n = 1 + round * 11;
        let lim = if round % 4 == 0 { 25.0 } else { 6.0 };
        let mut random =
            |lim: f64| -> Vec<f32> { (0..n).map(|_| magnitude(&mut seed, lim)).collect() };
        let (grad, start, buffer) = (random(lim), random(4.0), random(3.0));
        let v: Vec<f32> = random(lim).iter().map(|x| x.abs()).collect();
        let wd = if round % 3 == 0 { 0.0 } else { 0.01 };
        let momentum = if round % 2 == 0 { 0.0 } else { 0.9 };
        let h = [0.01, 0.99, 1e-8, wd, momentum];

        let mut param = Tensor::from_slice(&start).requires_grad();
        let mut opt = RMSprop::new(vec![&mut param], h[0])
            .momentum(momentum)
            .weight_decay(wd);
        opt.v = vec![v.clone()];
        opt.buffer = vec![buffer.clone()];
        opt.initialized = true;
        step_with(&mut opt, &mut param, &grad);
        for i in 0..n {
            let old = old_element(h, grad[i], [buffer[i], v[i], start[i]]);
            let new = [opt.buffer[0][i], opt.v[0][i], param.data()[i]];
            if old.iter().all(|x| x.is_finite()) {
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
