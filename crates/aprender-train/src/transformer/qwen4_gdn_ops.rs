//! Qwen4 GDN (gated DeltaNet) causal conv1d + SiLU and decay ops (#8638 G9 S3).
//!
//! Forward maths mirrored from realizar (`crates/aprender-serve`):
//! - causal conv1d + SiLU: `qwen4_layer_cpu.rs::gdn_step` (conv, then `silu`) over
//!   `gguf/inference/forward/forward_qwen35.rs::causal_conv1d`; zero history, tap
//!   `w[c * k + j]` multiplies `x[t - (k - 1) + j, c]`.
//! - decay: `qwen4_layer_cpu.rs::gdn_step`, `softplus(alpha + dt_bias) * a`, with
//!   `softplus` as in `forward_qwen35.rs`.
//!
//! The decay op returns the logit `g - ln(-expm1(g))`, so `sigmoid(out) == exp(g)`
//! and the existing `sigmoid()` recovers the serve decay. `g >= 0` is refused.

use super::qwen4_gated_residual::wrap_op;
use crate::Tensor;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn silu_grad(p: f32) -> f32 {
    let s = sigmoid(p);
    s + p * s * (1.0 - s)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn check_finite(name: &str, v: &Tensor, n: usize) -> crate::Result<()> {
    if v.len() != n || !v.data().iter().all(|x| x.is_finite()) {
        return Err(crate::Error::InvalidParameter(format!("{name}: len != {n} or non-finite")));
    }
    Ok(())
}

/// Pre-activation `pre[t, c] = sum_j x[t - (k - 1) + j, c] * w[c * k + j]`, zero history.
fn conv_pre(x: &[f32], w: &[f32], seq: usize, rows: usize, k: usize) -> Vec<f32> {
    let mut pre = vec![0.0; seq * rows];
    for t in 0..seq {
        for j in 0..k {
            let Some(src) = (t + j).checked_sub(k - 1) else { continue };
            for c in 0..rows {
                pre[t * rows + c] += x[src * rows + c] * w[c * k + j];
            }
        }
    }
    pre
}

/// Gradients of `sum go[t, c] * silu(pre[t, c])` with respect to `x` and `w`.
fn conv_bwd(
    (x, w, pre): (&[f32], &[f32], &[f32]),
    go: &[f32],
    (seq, rows, k): (usize, usize, usize),
) -> [Vec<f32>; 2] {
    let (mut dx, mut dw) = (vec![0.0; seq * rows], vec![0.0; rows * k]);
    for t in 0..seq {
        for c in 0..rows {
            let dp = go[t * rows + c] * silu_grad(pre[t * rows + c]);
            for j in 0..k {
                if let Some(src) = (t + j).checked_sub(k - 1) {
                    dx[src * rows + c] += dp * w[c * k + j];
                    dw[c * k + j] += dp * x[src * rows + c];
                }
            }
        }
    }
    [dx, dw]
}

/// Differentiable causal conv1d (per channel, zero history) followed by SiLU.
///
/// `x` is `[seq, rows]` row-major, `w` is `[rows, k]` with `k` taps per channel.
pub fn causal_conv1d_silu_tensor(
    x: &Tensor,
    w: &Tensor,
    seq: usize,
    rows: usize,
    k: usize,
) -> crate::Result<Tensor> {
    if seq == 0 || rows == 0 || k == 0 {
        return Err(crate::Error::InvalidParameter("causal conv1d needs seq, rows, k > 0".into()));
    }
    check_finite("conv input", x, seq * rows)?;
    check_finite("conv weight", w, rows * k)?;
    let (xv, wv) = (x.data().to_vec(), w.data().to_vec());
    let pre = conv_pre(&xv, &wv, seq, rows, k);
    let out = pre.iter().map(|&p| silu(p)).collect();
    Ok(wrap_op(out, [x, w], move |go| Some(conv_bwd((&xv, &wv, &pre), go, (seq, rows, k)))))
}

/// Decay logit `g - ln(-expm1(g))` with `g = softplus(alpha + dt) * a`; `g >= 0` is refused.
fn decay_fwd(alpha: &[f32], dt: &[f32], a: &[f32]) -> Result<Vec<f32>, String> {
    alpha
        .iter()
        .zip(dt)
        .zip(a)
        .map(|((al, d), av)| {
            let g = softplus(al + d) * av;
            if g.is_nan() || g >= 0.0 {
                return Err(format!("decay g={g} must be negative"));
            }
            Ok(g - (-g.exp_m1()).ln())
        })
        .collect()
}

/// Gradients of the decay logit with respect to `alpha`, `dt_bias` and `a`.
fn decay_bwd(alpha: &[f32], dt: &[f32], a: &[f32], go: &[f32]) -> [Vec<f32>; 3] {
    let (mut d_alpha, mut d_dt, mut d_a) = (Vec::new(), Vec::new(), Vec::new());
    for (((&al, &d), &av), &g_out) in alpha.iter().zip(dt).zip(a).zip(go) {
        let z = al + d;
        let dg = g_out / (-(softplus(z) * av).exp_m1());
        d_alpha.push(dg * av * sigmoid(z));
        d_dt.push(dg * av * sigmoid(z));
        d_a.push(dg * softplus(z));
    }
    [d_alpha, d_dt, d_a]
}

/// Differentiable Qwen4 decay logit: `sigmoid(out) == exp(softplus(alpha + dt_bias) * a)`.
pub fn decay_logit_tensor(alpha: &Tensor, dt_bias: &Tensor, a: &Tensor) -> crate::Result<Tensor> {
    let n = alpha.len();
    if n == 0 {
        return Err(crate::Error::InvalidParameter("decay needs at least one head".into()));
    }
    check_finite("decay alpha", alpha, n)?;
    check_finite("decay dt_bias", dt_bias, n)?;
    check_finite("decay a", a, n)?;
    let (al, dt, av) = (alpha.data().to_vec(), dt_bias.data().to_vec(), a.data().to_vec());
    let out = decay_fwd(&al, &dt, &av).map_err(crate::Error::InvalidParameter)?;
    Ok(wrap_op(out, [alpha, dt_bias, a], move |go| {
        let [d_alpha, d_dt, d_a] = decay_bwd(&al, &dt, &av, go);
        Some([d_alpha, d_dt, d_a])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::backward;
    use ndarray::Array1;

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
    fn fd_min_cos(
        f: impl Fn(&[Tensor]) -> Tensor,
        inputs: &[Vec<f32>],
        c: &[f32],
        sign: f32,
    ) -> f64 {
        let mut ts: Vec<Tensor> =
            inputs.iter().map(|v| Tensor::from_vec(v.clone(), true)).collect();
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
        let op =
            |t: &[Tensor]| causal_conv1d_silu_tensor(&t[0], &t[1], seq, rows, k).expect("conv");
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
}
