use entrenar::autograd::backward;
use entrenar::transformer::qwen4_gdn_ops::{causal_conv1d_silu_tensor, decay_logit_tensor};
use entrenar::Tensor;
use ndarray::Array1;

#[cfg(feature = "realizar")]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn ramp(n: usize, s: f32, a: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37 + s).sin() * a).collect()
}

/// Worst cosine between `sign * analytic` gradients and central differences over all inputs.
fn fd_min_cos(f: impl Fn(&[Tensor]) -> Tensor, inputs: &[Vec<f32>], c: &[f32], sign: f32) -> f64 {
    let mut ts: Vec<Tensor> = inputs.iter().map(|v| Tensor::from_vec(v.clone(), true)).collect();
    let mut out = f(&ts);
    backward(&mut out, Some(Array1::from(c.to_vec())));
    let grads: Vec<Vec<f32>> = ts.iter().map(|t| t.grad().expect("grad").to_vec()).collect();
    let loss = |ts: &[Tensor]| -> f64 {
        f(ts).data().iter().zip(c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
    };
    let eps = 1e-3_f32;
    let mut worst = 1.0_f64;
    for p in 0..ts.len() {
        let fd: Vec<f32> = (0..ts[p].len())
            .map(|i| {
                let orig = ts[p].data()[i];
                ts[p].data_mut()[i] = orig + eps;
                let lp = loss(&ts);
                ts[p].data_mut()[i] = orig - eps;
                let lm = loss(&ts);
                ts[p].data_mut()[i] = orig;
                ((lp - lm) / f64::from(2.0 * eps)) as f32
            })
            .collect();
        let g: Vec<f32> = grads[p].iter().map(|v| v * sign).collect();
        worst = worst.min(cosine(&g, &fd));
    }
    worst
}

#[test]
fn conv_silu_fd_gradient_and_flipped_sign_control() {
    let (seq, rows, k) = (5, 3, 4);
    let (x, w) = (ramp(seq * rows, 0.2, 0.9), ramp(rows * k, 1.3, 0.8));
    let c = ramp(seq * rows, 2.1, 1.0);
    let op = |t: &[Tensor]| causal_conv1d_silu_tensor(&t[0], &t[1], seq, rows, k).expect("conv");
    let good = fd_min_cos(op, &[x.clone(), w.clone()], &c, 1.0);
    assert!(good >= 0.99, "conv worst cos {good}");
    let flipped = fd_min_cos(op, &[x, w], &c, -1.0);
    assert!(flipped < 0.5, "flipped-sign control not rejected: cos {flipped}");
}

#[test]
fn decay_fd_gradient_and_flipped_sign_control() {
    let n = 4;
    let alpha = ramp(n, 0.1, 2.0);
    let dt = ramp(n, 0.7, 1.0);
    let a: Vec<f32> = ramp(n, 0.9, 0.3).iter().map(|v| -0.5 + v).collect();
    let c = ramp(n, 2.5, 1.0);
    let op = |t: &[Tensor]| decay_logit_tensor(&t[0], &t[1], &t[2]).expect("decay");
    let good = fd_min_cos(op, &[alpha.clone(), dt.clone(), a.clone()], &c, 1.0);
    assert!(good >= 0.99, "decay worst cos {good}");
    let flipped = fd_min_cos(op, &[alpha, dt, a], &c, -1.0);
    assert!(flipped < 0.5, "flipped-sign control not rejected: cos {flipped}");
}

#[test]
fn decay_refuses_non_negative_g() {
    let one = |v: f32| Tensor::from_vec(vec![v], false);
    assert!(decay_logit_tensor(&one(0.5), &one(0.0), &one(0.5)).is_err());
    assert!(decay_logit_tensor(&one(f32::NAN), &one(0.0), &one(-0.5)).is_err());
    assert!(decay_logit_tensor(&one(0.5), &one(0.0), &one(-0.5)).is_ok());
}

#[cfg(feature = "realizar")]
#[test]
fn conv_and_decay_match_serve_forward() {
    use realizar::gguf::forward_qwen35::{
        causal_conv1d, silu as serve_silu, softplus as serve_softplus,
    };
    let (seq, rows, k) = (6, 4, 4);
    let (x, w) = (ramp(seq * rows, 0.2, 0.9), ramp(rows * k, 1.3, 0.8));
    let (mut state, mut y) = (vec![0.0; (k - 1) * rows], vec![0.0; rows]);
    let mut want = Vec::new();
    for t in 0..seq {
        causal_conv1d(&x[t * rows..(t + 1) * rows], &mut state, &w, k, rows, &mut y);
        want.extend(y.iter().map(|&v| serve_silu(v)));
    }
    let got = causal_conv1d_silu_tensor(
        &Tensor::from_vec(x, false),
        &Tensor::from_vec(w, false),
        seq,
        rows,
        k,
    )
    .expect("conv");
    let conv_err = got.data().iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(conv_err < 1e-5, "conv max abs err {conv_err}");

    let n = 4;
    let (alpha, dt) = (ramp(n, 0.1, 2.0), ramp(n, 0.7, 1.0));
    let a: Vec<f32> = (0..n).map(|i| -0.5 - 0.1 * i as f32).collect();
    let out = decay_logit_tensor(
        &Tensor::from_vec(alpha.clone(), false),
        &Tensor::from_vec(dt.clone(), false),
        &Tensor::from_vec(a.clone(), false),
    )
    .expect("decay");
    for i in 0..n {
        let serve_decay = (serve_softplus(alpha[i] + dt[i]) * a[i]).exp();
        let ours = sigmoid(out.data()[i]);
        assert!((ours - serve_decay).abs() < 1e-5, "decay[{i}]: {ours} vs {serve_decay}");
    }
}
