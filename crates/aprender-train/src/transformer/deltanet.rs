//! Gated DeltaNet forward and analytical BPTT backward (#8638 G1a).
/// Inputs and geometry for a gated DeltaNet sequence block.
#[derive(Debug, Clone)]
pub struct DeltaNetParams {
    pub seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub gate: Vec<f32>,
    /// When true the layer outputs `o` directly and `d_gate` is zero.
    pub ungated: bool,
}
/// Forward outputs and saved activations for BPTT.
#[derive(Debug, Clone)]
pub struct DeltaNetForwardCache {
    pub output: Vec<f32>,
    qko: [Vec<f32>; 3],
    sc: [Vec<f32>; 4],
    states: Vec<f32>,
}
/// Analytical gradients matching [`DeltaNetParams`] fields.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetGrads {
    pub d_q: Vec<f32>,
    pub d_k: Vec<f32>,
    pub d_v: Vec<f32>,
    pub d_alpha: Vec<f32>,
    pub d_beta: Vec<f32>,
    pub d_gate: Vec<f32>,
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn axpy(dst: &mut [f32], src: &[f32], s: f32) {
    dst.iter_mut().zip(src).for_each(|(d, &x)| *d += s * x);
}
fn l2_fwd(x: &[f32], eps: f32, out: &mut [f32]) -> f32 {
    let r = 1.0 / (dot(x, x) + eps).sqrt();
    out.iter_mut().zip(x).for_each(|(o, &xi)| *o = xi * r);
    r
}
fn l2_bwd(y: &[f32], r: f32, dy: &[f32], dx: &mut [f32]) {
    let d = dot(dy, y);
    dx.iter_mut().zip(dy.iter().zip(y)).for_each(|(o, (&g, &yi))| *o = r * (g - yi * d));
}
fn gate_fwd_bwd(z: f32, ungated: bool) -> (f32, f32) {
    if ungated {
        return (1.0, 0.0);
    }
    let s = sigmoid(z);
    (z * s, s * (1.0 + z * (1.0 - s)))
}
fn validate(p: &DeltaNetParams) -> Result<(), String> {
    let (t, h, d) = (p.seq_len, p.num_heads, p.head_dim);
    if t == 0 || h == 0 || d == 0 || !p.eps.is_finite() || p.eps <= 0.0 {
        return Err("invalid DeltaNet dimensions or eps".into());
    }
    let (nv, ng) = (t * h * d, t * h);
    let chk = [(&p.q, nv), (&p.k, nv), (&p.v, nv), (&p.gate, nv), (&p.alpha, ng), (&p.beta, ng)];
    if chk.iter().any(|(s, n)| s.len() != *n || !s.iter().all(|v| v.is_finite())) {
        return Err("invalid DeltaNet tensor length or value".into());
    }
    Ok(())
}

/// Computes gated DeltaNet forward pass and caches intermediates for BPTT.
pub fn deltanet_forward(p: &DeltaNetParams) -> Result<DeltaNetForwardCache, String> {
    validate(p)?;
    let (t_len, h_len, d) = (p.seq_len, p.num_heads, p.head_dim);
    let (nv, ng, sd, scale) = (t_len * h_len * d, t_len * h_len, d * d, 1.0 / (d as f32).sqrt());
    let [mut qh, mut kh, mut o, mut out] = [0; 4].map(|_| vec![0.0; nv]);
    let [mut rq, mut rk, mut va, mut vb] = [0; 4].map(|_| vec![0.0; ng]);
    let mut states = vec![0.0; (t_len + 1) * h_len * sd];
    for h in 0..h_len {
        let mut s = vec![0.0_f32; sd];
        for t in 0..t_len {
            let (th, vs) = (t * h_len + h, (t * h_len + h) * d);
            rq[th] = l2_fwd(&p.q[vs..vs + d], p.eps, &mut qh[vs..vs + d]);
            rk[th] = l2_fwd(&p.k[vs..vs + d], p.eps, &mut kh[vs..vs + d]);
            let (a, b) = (sigmoid(p.alpha[th]), sigmoid(p.beta[th]));
            (va[th], vb[th]) = (a, b);
            for j in 0..d {
                let row = &mut s[j * d..(j + 1) * d];
                for x in row.iter_mut() {
                    *x *= a;
                }
                axpy(row, &kh[vs..vs + d], (p.v[vs + j] - dot(row, &kh[vs..vs + d])) * b);
                o[vs + j] = dot(row, &qh[vs..vs + d]) * scale;
                out[vs + j] = o[vs + j] * gate_fwd_bwd(p.gate[vs + j], p.ungated).0;
            }
            states[(th + h_len) * sd..(th + h_len + 1) * sd].copy_from_slice(&s);
        }
    }
    Ok(DeltaNetForwardCache { output: out, qko: [qh, kh, o], sc: [rq, rk, va, vb], states })
}

/// Computes analytical gradients via BPTT across `seq_len`.
pub fn deltanet_backward(
    p: &DeltaNetParams,
    c: &DeltaNetForwardCache,
    dy: &[f32],
) -> Result<DeltaNetGrads, String> {
    validate(p)?;
    let (t_len, h_len, d) = (p.seq_len, p.num_heads, p.head_dim);
    let (nv, ng, sd, scale) = (t_len * h_len * d, t_len * h_len, d * d, 1.0 / (d as f32).sqrt());
    let bad = dy.len() != nv || c.states.len() != (t_len + 1) * h_len * sd;
    if bad || !dy.iter().all(|v| v.is_finite()) {
        return Err("DeltaNet backward shape or finite mismatch".into());
    }
    let [mut d_q, mut d_k, mut d_v, mut d_gate] = [0; 4].map(|_| vec![0.0; nv]);
    let [mut d_alpha, mut d_beta] = [0; 2].map(|_| vec![0.0; ng]);
    let ([qh, kh, o], [rq, rk, va, vb]) = (&c.qko, &c.sc);
    let (mut ds, mut dqh, mut dkh) = (vec![0.0; sd], vec![0.0; d], vec![0.0; d]);
    for h in 0..h_len {
        ds.fill(0.0);
        for t in (0..t_len).rev() {
            let (th, vs) = (t * h_len + h, (t * h_len + h) * d);
            let sp = &c.states[th * sd..(th + 1) * sd];
            let sn = &c.states[(th + h_len) * sd..(th + h_len + 1) * sd];
            let (a, b) = (va[th], vb[th]);
            dqh.fill(0.0);
            dkh.fill(0.0);
            for j in 0..d {
                let (gv, gd) = gate_fwd_bwd(p.gate[vs + j], p.ungated);
                d_gate[vs + j] = dy[vs + j] * o[vs + j] * gd;
                let dos = dy[vs + j] * gv * scale;
                axpy(&mut dqh, &sn[j * d..(j + 1) * d], dos);
                axpy(&mut ds[j * d..(j + 1) * d], &qh[vs..vs + d], dos);
            }
            l2_bwd(&qh[vs..vs + d], rq[th], &dqh, &mut d_q[vs..vs + d]);
            let mut db = 0.0_f32;
            for j in 0..d {
                let (spr, dsr) = (&sp[j * d..(j + 1) * d], &mut ds[j * d..(j + 1) * d]);
                let diff = p.v[vs + j] - a * dot(spr, &kh[vs..vs + d]);
                let dd = dot(dsr, &kh[vs..vs + d]);
                db += dd * diff;
                d_v[vs + j] = dd * b;
                axpy(&mut dkh, dsr, diff * b);
                axpy(&mut dkh, spr, -dd * a * b);
                axpy(dsr, &kh[vs..vs + d], -dd * b);
            }
            d_beta[th] = db * b * (1.0 - b);
            l2_bwd(&kh[vs..vs + d], rk[th], &dkh, &mut d_k[vs..vs + d]);
            let da = dot(&ds, sp);
            for v in &mut ds {
                *v *= a;
            }
            d_alpha[th] = da * a * (1.0 - a);
        }
    }
    Ok(DeltaNetGrads { d_q, d_k, d_v, d_alpha, d_beta, d_gate })
}
/// Differentiable tensor op for [`deltanet_forward`] / [`deltanet_backward`].
pub fn dn_tensor(d: [usize; 3], x: [&crate::Tensor; 6]) -> crate::Result<crate::Tensor> {
    dn_tensor_with(d, x, false)
}
/// [`dn_tensor`] with `ungated` set: outputs `o` directly and `gate` gets zero gradient.
pub fn dn_tensor_ungated(d: [usize; 3], x: [&crate::Tensor; 6]) -> crate::Result<crate::Tensor> {
    dn_tensor_with(d, x, true)
}
fn dn_tensor_with(
    d: [usize; 3],
    x: [&crate::Tensor; 6],
    ungated: bool,
) -> crate::Result<crate::Tensor> {
    let ([seq_len, num_heads, head_dim], eps) = (d, 1e-6);
    let [q, k, v, alpha, beta, gate] = x.map(|t| t.data().to_vec());
    let p =
        DeltaNetParams { seq_len, num_heads, head_dim, eps, q, k, v, alpha, beta, gate, ungated };
    let cache = deltanet_forward(&p).map_err(crate::Error::InvalidParameter)?;
    Ok(super::qwen4_gated_residual::wrap_op(cache.output.clone(), x, move |go| {
        let g = deltanet_backward(&p, &cache, go).ok()?;
        Some([g.d_q, g.d_k, g.d_v, g.d_alpha, g.d_beta, g.d_gate])
    }))
}
fn inv_rms(x: &[f32], eps: f32, dv: usize) -> Vec<f32> {
    x.chunks(dv).map(|r| (dot(r, r) / dv as f32 + eps).sqrt().recip()).collect()
}
fn gated_rms_bwd(
    go: &[f32],
    (ov, zv, wv, inv): (&[f32], &[f32], &[f32], &[f32]),
    dv: usize,
) -> [Vec<f32>; 3] {
    let n = ov.len();
    let (mut d_o, mut d_z, mut d_w) = (vec![0.0; n], vec![0.0; n], vec![0.0; dv]);
    for (r, &iv) in inv.iter().enumerate() {
        let row = r * dv..(r + 1) * dv;
        let gy: Vec<f32> = row.clone().map(|k| go[k] * wv[k % dv] * sigmoid(zv[k])).collect();
        let c = dot(&gy, &ov[row.clone()]);
        for (j, k) in row.enumerate() {
            let (s, y) = (sigmoid(zv[k]), ov[k] * iv);
            d_w[j] += go[k] * y * s;
            d_z[k] = go[k] * wv[j] * y * s * (1.0 - s);
            d_o[k] = gy[j] * iv - iv.powi(3) * ov[k] * c / dv as f32;
        }
    }
    [d_o, d_z, d_w]
}
/// Differentiable gated RMSNorm `w * rmsnorm(o) * sigmoid(z)` over rows of `dv`.
pub fn gated_rms_norm_tensor(
    o: &crate::Tensor,
    z: &crate::Tensor,
    w: &crate::Tensor,
    eps: f32,
    dv: usize,
) -> crate::Result<crate::Tensor> {
    let (ov, zv, wv) = (o.data().to_vec(), z.data().to_vec(), w.data().to_vec());
    let ok = dv > 0
        && wv.len() == dv
        && ov.len().is_multiple_of(dv)
        && zv.len() == ov.len()
        && eps > 0.0
        && eps.is_finite()
        && ov.iter().chain(&zv).chain(&wv).all(|v| v.is_finite());
    if !ok {
        return Err(crate::Error::InvalidParameter("invalid gated RMSNorm input".into()));
    }
    let inv = inv_rms(&ov, eps, dv);
    let out: Vec<f32> =
        (0..ov.len()).map(|k| wv[k % dv] * ov[k] * inv[k / dv] * sigmoid(zv[k])).collect();
    Ok(super::qwen4_gated_residual::wrap_op(out, [o, z, w], move |go| {
        Some(gated_rms_bwd(go, (&ov, &zv, &wv, &inv), dv))
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fd_gradient_and_refusals() {
        let (seq_len, num_heads, head_dim, eps, nv, ng) = (4, 3, 4, 1e-6, 48, 12);
        let f = |n, s: f32, a: f32| (0..n).map(|i| ((i as f32) * 0.37 + s).sin() * a).collect();
        let (q, k, v) = (f(nv, 0.1, 0.8), f(nv, 0.5, 0.8), f(nv, 1.1, 0.9));
        let (alpha, beta, gate) = (f(ng, 1.7, 1.2), f(ng, 2.3, 1.0), f(nv, 2.9, 0.9));
        let mut p = DeltaNetParams {
            seq_len,
            num_heads,
            head_dim,
            eps,
            q,
            k,
            v,
            alpha,
            beta,
            gate,
            ungated: false,
        };
        let c: Vec<f32> = f(nv, 3.3, 1.0);
        let cache = deltanet_forward(&p).expect("forward");
        let g = deltanet_backward(&p, &cache, &c).expect("backward");
        let loss = |q: &DeltaNetParams| -> f32 {
            let out = deltanet_forward(q).expect("fwd").output;
            out.iter().zip(&c).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32
        };
        for k in 0..6 {
            let gr = [&g.d_q, &g.d_k, &g.d_v, &g.d_alpha, &g.d_beta, &g.d_gate][k];
            let scale = gr.iter().fold(0.0_f32, |m, v| m.max(v.abs())).max(1e-6);
            for (i, &gv) in gr.iter().enumerate() {
                let orig = [&p.q, &p.k, &p.v, &p.alpha, &p.beta, &p.gate][k][i];
                let eval = |q: &mut DeltaNetParams, x| {
                    [&mut q.q, &mut q.k, &mut q.v, &mut q.alpha, &mut q.beta, &mut q.gate][k][i] =
                        x;
                    loss(q)
                };
                let (p1, m1) = (eval(&mut p, orig + 1e-3), eval(&mut p, orig - 1e-3));
                let _ = eval(&mut p, orig);
                let rel = (gv - (p1 - m1) / 2e-3).abs() / scale;
                assert!(rel < 1e-3, "k={k} idx={i} rel={rel:.3e}");
            }
        }
        assert!(deltanet_backward(&p, &cache, &[1.0]).is_err());
        p.k[0] = f32::NAN;
        assert!(deltanet_forward(&p).is_err());
        p.q.pop();
        assert!(deltanet_forward(&p).is_err());
        p.seq_len = 0;
        assert!(deltanet_forward(&p).is_err());
    }
}
