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
