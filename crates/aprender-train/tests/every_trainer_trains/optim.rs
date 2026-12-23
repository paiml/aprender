//! Rows: optimizers, schedulers and gradient clipping.

use super::*;

// ---------------------------------------------------------------- optimizers

/// Two steps with gradients g1, g2 through `step` and `step_refs`.
fn two_steps(mk: &dyn Fn() -> Box<dyn Optimizer>, refs: bool) -> Vec<f32> {
    let mut o = mk();
    let mut p = vec![t(&[1.0, -2.0])];
    for g in [[0.5_f32, -0.25], [0.1, 0.4]] {
        p[0].set_grad(ndarray::arr1(&g));
        if refs {
            let [a] = &mut p[..] else { unreachable!() };
            o.step_refs(&mut [a]);
        } else {
            o.step(&mut p);
        }
    }
    data(&p[0])
}

pub(super) fn adam_by_hand(wd: f32) -> Vec<f32> {
    let (lr, b1, b2, eps) = (0.1_f32, 0.9_f32, 0.999_f32, 1e-8_f32);
    let mut out = vec![1.0_f32, -2.0];
    for i in 0..2 {
        let (mut m, mut v) = (0.0_f32, 0.0_f32);
        for (k, g) in [[0.5_f32, -0.25], [0.1, 0.4]].iter().enumerate() {
            let g = g[i];
            m = b1 * m + (1.0 - b1) * g;
            v = b2 * v + (1.0 - b2) * g * g;
            let s = k as i32 + 1;
            out[i] = out[i] * (1.0 - lr * wd)
                - lr * (m / (1.0 - b1.powi(s))) / ((v / (1.0 - b2.powi(s))).sqrt() + eps);
        }
    }
    out
}

pub(super) fn sgd_by_hand(mu: f32) -> Vec<f32> {
    let mut out = vec![1.0_f32, -2.0];
    for i in 0..2 {
        let mut b = 0.0;
        for g in [[0.5_f32, -0.25], [0.1, 0.4]] {
            b = mu * b + g[i];
            out[i] -= 0.1 * b;
        }
    }
    out
}

pub(super) fn optimizers_step_matches_the_formulas() {
    let adam: &dyn Fn() -> Box<dyn Optimizer> = &|| Box::new(Adam::new(0.1, 0.9, 0.999, 1e-8));
    let adamw: &dyn Fn() -> Box<dyn Optimizer> =
        &|| Box::new(AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.2));
    let sgd: &dyn Fn() -> Box<dyn Optimizer> = &|| Box::new(SGD::new(0.1, 0.9));
    for (name, mk, want) in [
        ("Adam", adam, adam_by_hand(0.0)),
        ("AdamW", adamw, adam_by_hand(0.2)),
        ("SGD", sgd, sgd_by_hand(0.9)),
    ] {
        let got = two_steps(mk, false);
        println!("{name}.step got {got:?} want {want:?}");
        assert!(close(&got, &want), "{name}.step {got:?} != {want:?}");
    }
    assert!(close(&two_steps(adamw, true), &adam_by_hand(0.2)), "AdamW.step_refs");
}

pub(super) fn adam_step_refs_is_adam() {
    let got = two_steps(&|| Box::new(Adam::new(0.1, 0.9, 0.999, 1e-8)), true);
    let want = adam_by_hand(0.0);
    println!("Adam.step_refs got {got:?}; Adam by hand {want:?}; plain SGD {:?}", sgd_by_hand(0.0));
    assert!(close(&got, &want), "Adam.step_refs {got:?} != {want:?}");
}

pub(super) fn sgd_step_refs_keeps_momentum() {
    let got = two_steps(&|| Box::new(SGD::new(0.1, 0.9)), true);
    let want = sgd_by_hand(0.9);
    println!(
        "SGD(momentum 0.9).step_refs got {got:?}; want {want:?}; no momentum {:?}",
        sgd_by_hand(0.0)
    );
    assert!(close(&got, &want), "SGD.step_refs {got:?} != {want:?}");
}

pub(super) fn train_schedulers() {
    use entrenar::optim::{
        CosineAnnealingLR, LRScheduler, LinearWarmupLR, StepDecayLR, WarmupCosineDecayLR,
    };
    let seq = |s: &mut dyn LRScheduler, n: usize| {
        (0..n)
            .map(|_| {
                let v = s.get_lr();
                s.step();
                v
            })
            .collect::<Vec<_>>()
    };
    let near = |a: Vec<f32>, b: &[f32]| assert!(close(&a, b), "{a:?} != {b:?}");
    near(
        seq(&mut CosineAnnealingLR::new(1.0, 4, 0.0), 6),
        &[1.0, 0.853_553_4, 0.5, 0.146_446_6, 0.0, 0.0],
    );
    near(seq(&mut LinearWarmupLR::new(1.0, 4), 6), &[0.0, 0.25, 0.5, 0.75, 1.0, 1.0]);
    near(seq(&mut StepDecayLR::new(1.0, 2, 0.5), 5), &[1.0, 1.0, 0.5, 0.5, 0.25]);
    near(
        seq(&mut WarmupCosineDecayLR::new(1.0, 0.0, 2, 6), 8),
        &[0.0, 0.5, 1.0, 0.853_553_4, 0.5, 0.146_446_6, 0.0, 0.0],
    );
}

pub(super) fn gradient_clipping_bounds_the_global_norm() {
    let mut p = vec![t(&[0.0, 0.0]), t(&[0.0])];
    p[0].set_grad(ndarray::arr1(&[3.0, 0.0]));
    p[1].set_grad(ndarray::arr1(&[4.0]));
    let before = entrenar::optim::clip_grad_norm(&mut p, 1.0);
    assert!((before - 5.0).abs() < 1e-6);
    assert!(close(&p[0].grad().unwrap().to_vec(), &[0.6, 0.0]));
    assert!(close(&p[1].grad().unwrap().to_vec(), &[0.8]));
}
