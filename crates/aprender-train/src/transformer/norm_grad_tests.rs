//! Single-input RMSNorm gradients against central differences.

use super::norm::RMSNorm;
use crate::Tensor;

/// TRAIN-rmsnorm-single-wrong: `RMSNorm::forward` input and weight gradients must match
/// central finite difference (including the d(rms)/d(x) term).
#[test]
fn ts_rmsnorm_forward_grad_matches_finite_difference() {
    let hidden = 4_usize;
    let eps = 1e-5_f32;
    let x_vals = vec![0.73_f32, -1.1, 0.45, 1.35];
    let w_vals = vec![1.2_f32, -0.7, 0.9, 1.5];
    let go = vec![0.5_f32, -1.0, 2.0, 0.3];

    let mut norm = RMSNorm::new(hidden, eps);
    norm.weight = Tensor::from_vec(w_vals.clone(), true);
    let x = Tensor::from_vec(x_vals.clone(), true);
    let mut y = norm.forward(&x);
    crate::autograd::backward(&mut y, Some(ndarray::Array1::from(go.clone())));

    let gx =
        x.grad().expect("TRAIN-rmsnorm-single-wrong: RMSNorm::forward produced no input gradient");
    let gw = norm
        .weight
        .grad()
        .expect("TRAIN-rmsnorm-single-wrong: RMSNorm::forward produced no weight gradient");

    let loss = |xv: &[f32], wv: &[f32]| -> f64 {
        let mut n = RMSNorm::new(hidden, eps);
        n.weight = Tensor::from_vec(wv.to_vec(), false);
        let out = n.forward(&Tensor::from_vec(xv.to_vec(), false));
        out.data().iter().zip(&go).map(|(&o, &g)| f64::from(o) * f64::from(g)).sum()
    };

    let h = 1e-2_f32;
    for j in 0..hidden {
        let (mut x_hi, mut x_lo) = (x_vals.clone(), x_vals.clone());
        x_hi[j] += h;
        x_lo[j] -= h;
        let fd_x = ((loss(&x_hi, &w_vals) - loss(&x_lo, &w_vals)) / f64::from(2.0 * h)) as f32;
        let scale_x = gx[j].abs().max(fd_x.abs()).max(5e-2);
        assert!(
            (gx[j] - fd_x).abs() / scale_x <= 2e-2,
            "TRAIN-rmsnorm-single-wrong: RMSNorm::forward dx[{j}]={} != fd={fd_x}",
            gx[j]
        );

        let (mut w_hi, mut w_lo) = (w_vals.clone(), w_vals.clone());
        w_hi[j] += h;
        w_lo[j] -= h;
        let fd_w = ((loss(&x_vals, &w_hi) - loss(&x_vals, &w_lo)) / f64::from(2.0 * h)) as f32;
        let scale_w = gw[j].abs().max(fd_w.abs()).max(5e-2);
        assert!(
            (gw[j] - fd_w).abs() / scale_w <= 2e-2,
            "TRAIN-rmsnorm-single-wrong: RMSNorm::forward dw[{j}]={} != fd={fd_w}",
            gw[j]
        );
    }
}

#[test]
#[should_panic(expected = "RMSNorm input length")]
fn ts_rmsnorm_forward_refuses_wrong_length() {
    let norm = RMSNorm::new(64, 1e-6);
    let x = Tensor::from_vec(vec![1.0, 2.0, 3.0], false);
    let _ = norm.forward(&x);
}
