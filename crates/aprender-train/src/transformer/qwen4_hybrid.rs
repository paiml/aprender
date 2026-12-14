//! Differentiable `qwen4_exp` hybrid block: gated DeltaNet + QSA sparse attention (#8638 G1).

use super::{attention::*, config::TransformerConfig, feedforward::FeedForward, norm::RMSNorm};
use super::{
    qsa::QsaConfig,
    qwen4_gated_residual::{prop, FnBwd},
};
use crate::autograd::{add, matmul_nt};
use crate::{Error, Result, Tensor};

fn bridge(x: &Tensor, xin: &Tensor, out: Tensor, extra: impl Fn() + 'static) -> Tensor {
    let mut res = Tensor::from_vec(out.data().to_vec(), out.requires_grad());
    if res.requires_grad() {
        let (xc, xi, rg) = (x.clone(), xin.clone(), res.grad_cell());
        res.set_backward_op(std::rc::Rc::new(FnBwd(move || {
            let Some(go) = rg.borrow().as_ref().cloned() else { return };
            prop(&out, go.to_vec());
            extra();
            if let Some(gx) = xi.grad_cell().borrow_mut().take() {
                prop(&xc, gx.to_vec());
            }
        })));
    }
    res
}

fn dn_fwd([h, kh, vh, d]: [usize; 4], w: &[Tensor; 5], x: &Tensor, seq: usize) -> Result<Tensor> {
    if [h, kh, vh, d].contains(&0) || !vh.is_multiple_of(kh) {
        return Err(Error::InvalidParameter("invalid DeltaNet dims".into()));
    }
    let (kd, vd, grp, st) = (kh * d, vh * d, vh / kh, (2 * kh + vh) * d);
    let xi = Tensor::from_vec(x.data().to_vec(), x.requires_grad());
    let qkv = matmul_nt(&xi, &w[0], seq, h, st);
    let [mut qv, mut kv, mut vv] = [0; 3].map(|_| vec![0.0; seq * vd]);
    for (t, row) in qkv.data().as_slice().unwrap_or(&[]).chunks_exact(st).enumerate() {
        for v in 0..vh {
            let (s, ko) = ((t * vh + v) * d, (v / grp) * d);
            qv[s..s + d].copy_from_slice(&row[ko..ko + d]);
            kv[s..s + d].copy_from_slice(&row[kd + ko..kd + ko + d]);
            vv[s..s + d].copy_from_slice(&row[2 * kd + v * d..2 * kd + (v + 1) * d]);
        }
    }
    let [qt, kt, vt] = [qv, kv, vv].map(|u| Tensor::from_vec(u, qkv.requires_grad()));
    let ms = [(&w[1], vd), (&w[2], vh), (&w[3], vh)];
    let [z, a, b] = ms.map(|(m, n)| matmul_nt(&xi, m, seq, h, n));
    let core = super::deltanet::dn_tensor([seq, vh, d], [&qt, &kt, &vt, &a, &b, &z])
        .map_err(Error::InvalidParameter)?;
    Ok(bridge(x, &xi, matmul_nt(&core, &w[4], seq, vd, h), move || {
        let [Some(gq), Some(gk), Some(gv)] = [qt.grad(), kt.grad(), vt.grad()] else { return };
        let mut g = vec![0.0_f32; seq * st];
        for (t, row) in g.chunks_exact_mut(st).enumerate() {
            for v in 0..vh {
                let (s, ko) = ((t * vh + v) * d, (v / grp) * d);
                for i in 0..d {
                    row[ko + i] += gq[s + i];
                    row[kd + ko + i] += gk[s + i];
                    row[2 * kd + v * d + i] = gv[s + i];
                }
            }
        }
        prop(&qkv, g);
    }))
}

fn qsa_fwd(m: &Qwen4HybridMixer, x: &Tensor, seq: usize, sel: &[Vec<usize>]) -> Result<Tensor> {
    let &Qwen4HybridMixer::SparseAttn { dims: [h, nh, nkv, d, lw], rope_theta: r, ref w } = m
    else {
        unreachable!();
    };
    if [h, nh, nkv, d].contains(&0) || !nh.is_multiple_of(nkv) {
        return Err(Error::InvalidParameter("invalid QSA dims".into()));
    }
    let (qd, kvd) = (nh * d, nkv * d);
    let xi = Tensor::from_vec(x.data().to_vec(), x.requires_grad());
    let ms = [(&w[0], 2 * qd), (&w[1], kvd), (&w[2], kvd)];
    let [qg, k, v] = ms.map(|(m, n)| matmul_nt(&xi, m, seq, h, n));
    let [mut qv, mut gv] = [0; 2].map(|_| Vec::with_capacity(seq * qd));
    for ch in qg.data().as_slice().unwrap_or(&[]).chunks_exact(2 * d) {
        qv.extend_from_slice(&ch[..d]);
        gv.extend_from_slice(&ch[d..]);
    }
    let [qi, gi] = [qv, gv].map(|u| Tensor::from_vec(u, qg.requires_grad()));
    let (mut qn, mut kn) =
        (apply_qk_norm(&qi, &w[4], seq, nh, d), apply_qk_norm(&k, &w[5], seq, nkv, d));
    if r > 0.0 {
        (qn, kn) = (apply_rope(&qn, seq, nh, d, r), apply_rope(&kn, seq, nkv, d, r));
    }
    let cfg =
        QsaConfig { seq_len: seq, num_heads: nh, num_kv_heads: nkv, head_dim: d, local_window: lw };
    let out = matmul_nt(&super::qsa::qsa_tensor(cfg, [&qn, &kn, &v, &gi], sel)?, &w[3], seq, qd, h);
    Ok(bridge(x, &xi, out, move || {
        let [Some(gq), Some(gg)] = [qi.grad(), gi.grad()] else { return };
        let (a, b) = (gq.as_slice().unwrap_or(&[]), gg.as_slice().unwrap_or(&[]));
        let grad =
            (0..seq * nh).flat_map(|t| [&a[t * d..(t + 1) * d], &b[t * d..(t + 1) * d]]).flatten();
        prop(&qg, grad.copied().collect());
    }))
}

/// Mixer branch inside [`Qwen4HybridBlock`].
pub enum Qwen4HybridMixer {
    DeltaNet { dims: [usize; 4], w: [Tensor; 5] },
    SparseAttn { dims: [usize; 5], rope_theta: f32, w: [Tensor; 6] },
}

/// Single `qwen4_exp` hybrid transformer block (DeltaNet or QSA + SwiGLU shared-expert FFN).
pub struct Qwen4HybridBlock {
    pub hidden: usize,
    pub input_norm: RMSNorm,
    pub mixer: Qwen4HybridMixer,
    pub post_attn_norm: RMSNorm,
    pub ffn: FeedForward,
}

impl Qwen4HybridBlock {
    pub fn new(hidden: usize, inter: usize, mixer: Qwen4HybridMixer) -> Self {
        let (mut cfg, n) = (TransformerConfig::tiny(), || RMSNorm::new(hidden, 1e-6));
        (cfg.hidden_size, cfg.intermediate_size) = (hidden, inter);
        Self { hidden, input_norm: n(), mixer, post_attn_norm: n(), ffn: FeedForward::new(&cfg) }
    }

    pub fn forward(&self, x: &Tensor, seq: usize, sel: &[Vec<usize>]) -> Result<Tensor> {
        if seq == 0 || x.len() != seq * self.hidden || !x.data().iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidParameter("invalid hybrid block input".into()));
        }
        let xi = Tensor::from_vec(x.data().to_vec(), x.requires_grad());
        let n1 = self.input_norm.forward_batched(&xi, seq, self.hidden);
        let m = match &self.mixer {
            Qwen4HybridMixer::DeltaNet { dims, w } => dn_fwd(*dims, w, &n1, seq)?,
            Qwen4HybridMixer::SparseAttn { .. } => qsa_fwd(&self.mixer, &n1, seq, sel)?,
        };
        let x1 = bridge(x, &xi, add(&xi, &m), || {});
        let ri = Tensor::from_vec(x1.data().to_vec(), x1.requires_grad());
        let n2 = self.post_attn_norm.forward_batched(&ri, seq, self.hidden);
        let ff = self.ffn.forward_with_lora_adapters(&n2, seq, [None; 3]);
        Ok(bridge(&x1, &ri, add(&ri, &ff), || {}))
    }

    pub fn params_mut(&mut self) -> Vec<&mut Tensor> {
        let (mut out, f) = (vec![&mut self.input_norm.weight], &mut self.ffn);
        match &mut self.mixer {
            Qwen4HybridMixer::DeltaNet { w, .. } => out.extend(w.iter_mut()),
            Qwen4HybridMixer::SparseAttn { w, .. } => out.extend(w.iter_mut()),
        }
        out.extend([&mut self.post_attn_norm.weight, &mut f.w_gate, &mut f.w_up, &mut f.w_down]);
        out
    }
}
