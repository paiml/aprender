//! FALSIFY-AW-016 (`adamw-kernel-v1.yaml`): the fused kernels keep weights and moments finite
//! for every finite input, and give the old bits wherever the old step did not overflow.

use super::{simd_adam_update, simd_adamw_update};

/// Every pattern of extreme and usual values for 2 * 1024 + 7 elements, with the extreme values
/// in the last eight: one in the last group of 16, seven in the short rest.
#[test]
fn falsify_aw_016_fused_kernels_stay_finite() {
    let tiny = f32::from_bits(1);
    let gs = [0.0, tiny, 1.0, -1.9e19, 1e20, -1e38, f32::MAX, f32::MIN];
    let ps = [0.0, 1.0, -1.0, f32::MAX, f32::MIN];
    let n = 2 * 1024 + 7;
    for (lr, lr_t) in [(1e-3, 3e-4), (1.0, 1.0), (1e-3, 1e3)] {
        for eps in [1e-8, tiny] {
            for wd in [0.0, 0.01] {
                for (m0, v0) in [(0.0, 0.0), (-f32::MAX, f32::MAX), (f32::MAX, 0.0)] {
                    for p0 in ps {
                        let mut grad = vec![0.5; n];
                        grad[n - gs.len()..].copy_from_slice(&gs);
                        for adamw in [false, true] {
                            let (mut m, mut v, mut p) = (vec![m0; n], vec![v0; n], vec![p0; n]);
                            if adamw {
                                simd_adamw_update(
                                    &grad, &mut m, &mut v, &mut p, 0.9, 0.999, lr, lr_t, wd, eps,
                                );
                            } else {
                                simd_adam_update(
                                    &grad, &mut m, &mut v, &mut p, 0.9, 0.999, lr_t, eps,
                                );
                            }
                            let what = format!("{lr} {lr_t} {eps} {wd} {m0} {v0} {p0} {adamw}");
                            for (i, x) in m.iter().chain(&v).chain(&p).enumerate() {
                                assert!(x.is_finite(), "{what}: {i} {x}");
                            }
                            assert!(v.iter().all(|x| *x >= 0.0), "{what}");
                        }
                    }
                }
            }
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

/// The AdamW loop as it was before the overflow fix; Adam is the same with a factor of 1.
#[allow(clippy::too_many_arguments)]
fn old_adamw(
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    param: &mut [f32],
    beta1: f32,
    beta2: f32,
    lr: f32,
    lr_t: f32,
    weight_decay: f32,
    epsilon: f32,
) {
    let one_minus_beta1 = 1.0 - beta1;
    let one_minus_beta2 = 1.0 - beta2;
    let wd_factor = 1.0 - lr * weight_decay;
    for i in 0..grad.len() {
        m[i] = beta1 * m[i] + one_minus_beta1 * grad[i];
        v[i] = beta2 * v[i] + one_minus_beta2 * grad[i] * grad[i];
        param[i] = wd_factor * param[i] - lr_t * m[i] / (v[i].sqrt() + epsilon);
    }
}

/// FALSIFY-AW-017: where the old loop gave finite values, the new one gives the same bits;
/// where it did not, the new one gives finite values. Random data, most of it far from
/// overflow, some of it in reach.
#[test]
fn falsify_aw_017_fused_kernels_keep_the_old_bits() {
    let mut rng = Rng(17);
    let (mut same, mut redone) = (0u32, 0u32);
    for round in 0..400 {
        let n = 16 + (rng.next() % 3000) as usize;
        let lim = if round % 4 == 0 { 25.0 } else { 6.0 };
        let grad: Vec<f32> = (0..n).map(|_| rng.magnitude(lim)).collect();
        let m0: Vec<f32> = (0..n).map(|_| rng.magnitude(lim)).collect();
        let v0: Vec<f32> = (0..n).map(|_| rng.magnitude(lim).abs()).collect();
        let p0: Vec<f32> = (0..n).map(|_| rng.magnitude(4.0)).collect();
        let lr = rng.magnitude(3.0).abs().min(1.0);
        let lr_t = lr * (1.0 + rng.magnitude(1.0).abs());
        let wd = if round % 2 == 0 { 0.0 } else { rng.magnitude(2.0).abs().min(1.0) };
        let (b1, b2, eps) = (0.9, 0.999, 1e-8);
        let (mut om, mut ov, mut op) = (m0.clone(), v0.clone(), p0.clone());
        old_adamw(&grad, &mut om, &mut ov, &mut op, b1, b2, lr, lr_t, wd, eps);
        let (mut nm, mut nv, mut np) = (m0.clone(), v0.clone(), p0.clone());
        simd_adamw_update(&grad, &mut nm, &mut nv, &mut np, b1, b2, lr, lr_t, wd, eps);
        let (mut am, mut av, mut ap) = (m0.clone(), v0.clone(), p0.clone());
        simd_adam_update(&grad, &mut am, &mut av, &mut ap, b1, b2, lr_t, eps);
        let (mut bm, mut bv, mut bp) = (m0, v0, p0);
        old_adamw(&grad, &mut bm, &mut bv, &mut bp, b1, b2, 0.0, lr_t, 0.0, eps);
        for i in 0..n {
            for (old, new) in [
                ([om[i], ov[i], op[i]], [nm[i], nv[i], np[i]]),
                ([bm[i], bv[i], bp[i]], [am[i], av[i], ap[i]]),
            ] {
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
    assert!(same > 100_000 && redone > 1000, "{same} {redone}");
}
