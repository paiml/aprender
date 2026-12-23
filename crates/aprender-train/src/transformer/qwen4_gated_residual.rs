//! Qwen4 (`qwen4_exp`) multi-branch gated residual (`Qwen4ExpTextGatedResidual`).

use crate::autograd::{finish, matmul_nt, scale, swish, BackwardOp};
use crate::Tensor;
use {ndarray::Array1, std::rc::Rc};

/// Differentiable Qwen4 multi-branch gated residual (`w = [norm, down, up, inject]`).
#[derive(Clone)]
pub struct Qwen4GatedResidual {
    pub cfg: (usize, usize, usize, f32),
    pub w: [Tensor; 4],
}

pub(crate) struct FnBwd<F: Fn()>(pub(crate) F);
impl<F: Fn()> BackwardOp for FnBwd<F> {
    fn backward(&self) {
        (self.0)();
    }
}
pub(crate) fn prop(t: &Tensor, g: Vec<f32>) {
    if t.requires_grad() {
        t.accumulate_grad(Array1::from(g));
        if let Some(op) = t.backward_op() {
            op.backward();
        }
    }
}
pub(crate) fn wrap_op<const N: usize>(
    out: Vec<f32>,
    ins: [&Tensor; N],
    f: impl Fn(&[f32]) -> Option<[Vec<f32>; N]> + 'static,
) -> Tensor {
    let mut res = Tensor::from_vec(out, ins.iter().any(|t| t.requires_grad()));
    if let (true, cs, rg) = (res.requires_grad(), ins.map(Clone::clone), res.grad_cell()) {
        res.set_backward_op(Rc::new(FnBwd(move || {
            if let Some(gs) = rg.borrow().as_ref().and_then(|g| f(g.as_slice().unwrap_or(&[]))) {
                cs.iter().zip(gs).for_each(|(t, g)| prop(t, g));
            }
        })));
    }
    res
}

impl Qwen4GatedResidual {
    /// Construct from `(h, c, lr, eps)` and `w = [norm, down, up, inject]`.
    pub fn new(h: usize, c: usize, lr: usize, eps: f32, w: &[Tensor]) -> Self {
        let ch = c * h;
        assert!(c > 0 && h > 0 && lr > 0 && w.len() == 4);
        assert!(w.iter().zip([ch, lr * ch, ch * lr, c * ch]).all(|(t, n)| t.len() == n));
        Self { cfg: (h, c, lr, eps), w: [w[0].clone(), w[1].clone(), w[2].clone(), w[3].clone()] }
    }

    /// Forward pass: mix streams -> `sub(mixed)` -> gated residual combine.
    pub fn forward_step<F: FnOnce(&Tensor) -> Tensor>(&self, x: &Tensor, sub: F) -> Tensor {
        let (h, c, lr, eps) = self.cfg;
        let (ch, cf, seq) = (c * h, c as f32, x.len() / (c * h));
        let (xd, nd) = (x.data(), self.w[0].data());
        assert!(seq > 0 && x.len() == seq * ch);
        let (mut rms, mut xn) = (vec![0.0; seq * c], vec![0.0; seq * ch]);
        for ts in 0..seq * c {
            let (off, s) = (ts * h, ts % c);
            rms[ts] = ((0..h).map(|j| xd[off + j].powi(2)).sum::<f32>() / h as f32 + eps).sqrt();
            for j in 0..h {
                xn[off + j] = (xd[off + j] / rms[ts]) * (1.0 + nd[s * h + j]);
            }
        }
        let req = x.requires_grad() || self.w.iter().any(Tensor::requires_grad);
        let xn_t = Tensor::from_vec(xn.clone(), req);
        let mm = |a: &Tensor, b: &Tensor, k, n| scale(&matmul_nt(a, b, seq, k, n), 1.0 / cf);
        let low = swish(&mm(&xn_t, &self.w[1], ch, lr));
        let mix = sigmoid_tensor(&matmul_nt(&low, &self.w[2], seq, lr, ch));
        let inj = scale(&sigmoid_tensor(&mm(&xn_t, &self.w[3], ch, c)), 2.0);
        let mut mixed = vec![0.0; seq * h];
        for k in 0..seq * ch {
            mixed[(k / ch) * h + k % h] += mix.data()[k] * xn[k] / cf;
        }
        let mixed_t = Tensor::from_vec(mixed, req);
        let br = sub(&mixed_t);
        assert_eq!(br.len(), seq * h);
        let mut out = xd.to_vec();
        for k in 0..seq * ch {
            out[k] += br.data()[(k / ch) * h + k % h] * inj.data()[k / h];
        }
        let mut res = Tensor::from_vec(out, xn_t.requires_grad() || br.requires_grad());
        if res.requires_grad() {
            let (xc, nc, g) = (x.clone(), self.w[0].clone(), res.grad_cell());
            res.set_backward_op(Rc::new(FnBwd(move || {
                let Some(go) = g.borrow().as_ref().cloned() else { return };
                let (mut g_br, mut g_inj) = (vec![0.0; seq * h], vec![0.0; seq * c]);
                for k in 0..seq * ch {
                    let ti = (k / ch) * h + k % h;
                    g_br[ti] += go[k] * inj.data()[k / h];
                    g_inj[k / h] += go[k] * br.data()[ti];
                }
                finish(&mixed_t, || prop(&br, g_br));
                let gm = mixed_t.take_grad().unwrap_or_else(|| Array1::zeros(seq * h));
                let (mut g_mix, mut g_xnd) = (vec![0.0; seq * ch], vec![0.0; seq * ch]);
                for k in 0..seq * ch {
                    let gv = gm[(k / ch) * h + k % h] / cf;
                    g_mix[k] = gv * xn[k];
                    g_xnd[k] = gv * mix.data()[k];
                }
                finish(&xn_t, || prop(&mix, g_mix));
                xn_t.accumulate_grad(Array1::from(g_xnd));
                finish(&xn_t, || prop(&inj, g_inj));
                let g_xn = xn_t.take_grad().unwrap_or_else(|| Array1::zeros(seq * ch));
                let (mut gx, mut gn, xd, nd) = (go.to_vec(), vec![0.0; ch], xc.data(), nc.data());
                for ts in 0..seq * c {
                    let (off, s, r) = (ts * h, ts % c, rms[ts]);
                    let ct = (0..h).map(|j| g_xn[off + j] * xn[off + j]).sum::<f32>() / h as f32;
                    for j in 0..h {
                        let xh = xd[off + j] / r;
                        gn[s * h + j] += g_xn[off + j] * xh;
                        gx[off + j] += (g_xn[off + j] * (1.0 + nd[s * h + j]) - xh * ct) / r;
                    }
                }
                prop(&xc, gx);
                prop(&nc, gn);
            })));
        }
        res
    }
}

/// Element-wise differentiable sigmoid `1 / (1 + exp(-x))`.
pub fn sigmoid_tensor(x: &Tensor) -> Tensor {
    let mut res = Tensor::new(x.data().mapv(|v| 1.0 / (1.0 + (-v).exp())), x.requires_grad());
    let (xc, oc, g) = (x.clone(), res.clone(), res.grad_cell());
    res.set_backward_op(Rc::new(FnBwd(move || {
        let Some(go) = g.borrow().as_ref().cloned() else { return };
        prop(&xc, (&go * &oc.data().mapv(|s| s * (1.0 - s))).to_vec());
    })));
    res
}

/// Differentiable weighted sum `w[0] * a + w[1] * b`.
pub fn weighted_branch_sum(w: &Tensor, a: &Tensor, b: &Tensor) -> Tensor {
    let out = (a.data() * w.data()[0] + b.data() * w.data()[1]).to_vec();
    let mut res = Tensor::from_vec(out, [w, a, b].iter().any(|t| t.requires_grad()));
    let (wc, ac, bc, g) = (w.clone(), a.clone(), b.clone(), res.grad_cell());
    res.set_backward_op(Rc::new(FnBwd(move || {
        let Some(go) = g.borrow().as_ref().cloned() else { return };
        prop(&wc, vec![go.dot(ac.data()), go.dot(bc.data())]);
        prop(&ac, (&go * wc.data()[0]).to_vec());
        prop(&bc, (&go * wc.data()[1]).to_vec());
    })));
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{add, matmul, matmul_nt, mul, softmax, swish};

    fn ps(n: usize, s: f32) -> Tensor {
        Tensor::from_vec((0..n).map(|i| (i as f32 * 0.43 + s).sin() * 1.1).collect(), true)
    }
    #[test]
    fn forward_matches_qwen4_exp_formula() {
        let tc = |n, v| Tensor::from_vec(vec![v; n], false);
        let w = [tc(8, 0.1), tc(16, 0.2), tc(16, 0.3), tc(32, 0.4)];
        let x = Tensor::from_vec(vec![1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0], false);
        let mut mixed = Vec::new();
        let out = Qwen4GatedResidual::new(2, 4, 2, 1e-6, &w).forward_step(&x, |m| {
            mixed = m.data().to_vec();
            m.clone()
        });
        let (s64, r) = (|v: f64| 1.0 / (1.0 + (-v).exp()), (2.5_f64 + 1e-6).sqrt());
        let (xn, a) = ([1.1 / r, 2.2 / r], 0.2 * 3.3 / r);
        let (mix, inj) = (s64(2.0 * 0.3 * a * s64(a)), 2.0 * s64(0.4 * (xn[0] + xn[1])));
        assert!((0..2).all(|j| (f64::from(mixed[j]) - mix * xn[j]).abs() < 1e-5));
        let want = |k| f64::from(x.data()[k]) + f64::from(mixed[k % 2]) * inj;
        assert!((0..8).all(|k| (f64::from(out.data()[k]) - want(k)).abs() < 1e-5));
    }
    #[test]
    fn every_branch_and_gate_carries_nonzero_fd_gradient() {
        let sh = [16, 16, 48, 48, 64, 16, 48, 48, 64, 16, 16, 8, 16, 16, 16, 4];
        let mut p: Vec<_> = (0..16).map(|k| ps(sh[k], 0.3 + k as f32 * 0.4)).collect();
        p[0] = Tensor::from_vec(p[0].data().mapv(|v| v * 0.25).to_vec(), true);
        let c = ps(16, 7.0);
        let mm = |m: &Tensor, w: &Tensor, n: usize| matmul_nt(m, w, 1, 4, n);
        let run = |p: &[Tensor]| -> Tensor {
            let x1 = Qwen4GatedResidual::new(4, 4, 3, 1e-6, &p[1..5])
                .forward_step(&p[0], |m| mul(&mm(m, &p[9], 4), &sigmoid_tensor(&mm(m, &p[10], 4))));
            Qwen4GatedResidual::new(4, 4, 3, 1e-6, &p[5..9]).forward_step(&x1, |m| {
                let sw = |i: usize| swish(&mm(m, &p[i], 4));
                let s = matmul(&sw(14), &sigmoid_tensor(&mm(m, &p[15], 1)), 4, 1, 1);
                add(&weighted_branch_sum(&softmax(&mm(m, &p[11], 2)), &sw(12), &sw(13)), &s)
            })
        };
        let out = run(&p);
        out.set_grad(c.data().clone());
        out.backward_op().expect("backward").backward();
        let grads: Vec<_> = p.iter().map(|t| t.grad().expect("grad").to_vec()).collect();
        let n2 = |s: &[f32]| s.iter().map(|v| v * v).sum::<f32>();
        assert!((0..4).all(|s| n2(&grads[0][s * 4..s * 4 + 4]) > 1e-8));
        for (idx, grad) in grads.iter().enumerate() {
            assert!(n2(grad) > 1e-8, "param[{idx}]");
            let sc = grad.iter().fold(0.0_f32, |m, g| m.max(g.abs())).max(1e-6);
            for i in (0..grad.len()).step_by((grad.len() / 4).max(1)) {
                let o = p[idx].data()[i];
                p[idx].data_mut()[i] = o + 5e-2;
                let lp = run(&p).data().dot(c.data());
                p[idx].data_mut()[i] = o - 5e-2;
                let lm = run(&p).data().dot(c.data());
                p[idx].data_mut()[i] = o;
                let fd = (lp - lm) / 1e-1;
                assert!((grad[i] - fd).abs() / sc < 2e-2, "{idx}:{i} {} {fd}", grad[i]);
            }
        }
    }
}
