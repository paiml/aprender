//! Differentiable `qwen4_exp` hybrid block: gated DeltaNet + QSA sparse attention (#8638 G1).
use super::{attention::*, config::*, feedforward::*, norm::*, qsa::*, qwen4_gated_residual::*};
use crate::{autograd::*, Error, Result, Tensor};
fn fin(t: &Tensor) -> bool {
    t.data().iter().all(|v| v.is_finite())
}
fn bridge(x: &Tensor, xin: &Tensor, out: Tensor, extra: impl Fn() + 'static) -> Tensor {
    let mut r = Tensor::from_vec(out.data().to_vec(), out.requires_grad());
    if let (true, xc, xi, rg) = (r.requires_grad(), x.clone(), xin.clone(), r.grad_cell()) {
        r.set_backward_op(std::rc::Rc::new(FnBwd(move || {
            let Some(go) = rg.borrow().as_ref().cloned() else { return };
            finish(&xi, || prop(&out, go.to_vec()));
            finish(&xi, &extra);
            xi.grad_cell().borrow_mut().take().into_iter().for_each(|g| prop(&xc, g.to_vec()));
        })));
    }
    r
}
fn dn_fwd(hid: usize, dm: [usize; 4], w: &[Tensor; 5], x: &Tensor, seq: usize) -> Result<Tensor> {
    let [h, kh, vh, d] = dm;
    let (kd, vd) = (kh.saturating_mul(d), vh.saturating_mul(d));
    let st = kd.saturating_mul(2).saturating_add(vd);
    let bad_w = w.iter().zip([st, vd, vh, vh, vd]).any(|(t, r)| t.len() != r.saturating_mul(h));
    if h != hid || dm.contains(&0) || !vh.is_multiple_of(kh) || bad_w {
        return Err(Error::InvalidParameter("invalid DeltaNet dims or weights".into()));
    }
    let (grp, xi) = (vh / kh, Tensor::from_vec(x.data().to_vec(), x.requires_grad()));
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
    let [z, a, b] = [(1, vd), (2, vh), (3, vh)].map(|(i, n)| matmul_nt(&xi, &w[i], seq, h, n));
    let core = super::deltanet::dn_tensor([seq, vh, d], [&qt, &kt, &vt, &a, &b, &z])?;
    Ok(bridge(x, &xi, matmul_nt(&core, &w[4], seq, vd, h), move || {
        let [Some(gq), Some(gk), Some(gv)] = [qt.grad(), kt.grad(), vt.grad()] else { return };
        let mut g = vec![0.0_f32; seq * st];
        for tv in 0..seq * vh {
            let (t, v, s) = (tv / vh, tv % vh, tv * d);
            let (o, ko) = (t * st, (v / grp) * d);
            for i in 0..d {
                g[o + ko + i] += gq[s + i];
                g[o + kd + ko + i] += gk[s + i];
                g[o + 2 * kd + v * d + i] = gv[s + i];
            }
        }
        prop(&qkv, g);
    }))
}
fn qsa_fwd(b: &Qwen4HybridBlock, x: &Tensor, s: usize, sel: &[Vec<usize>]) -> Result<Tensor> {
    let &Qwen4HybridMixer::SparseAttn { dims: [h, nh, kv, d, l], rope_theta: r, ref w } = &b.mixer
    else {
        unreachable!();
    };
    let (qd, kvd) = (nh.saturating_mul(d), kv.saturating_mul(d));
    let m = [qd.saturating_mul(2), kvd, kvd, qd];
    let bad_w = w[..4].iter().zip(m).any(|(t, n)| t.len() != n.saturating_mul(h));
    let bad_q = [w[4].len(), w[5].len()] != [d, d]
        || (!r.is_finite() || r < 0.0 || (r > 0.0 && !d.is_multiple_of(2)));
    if h != b.hidden || [h, nh, kv, d].contains(&0) || !nh.is_multiple_of(kv) || bad_w || bad_q {
        return Err(Error::InvalidParameter("invalid QSA dims, rope, or weights".into()));
    }
    let xi = Tensor::from_vec(x.data().to_vec(), x.requires_grad());
    let [qg, k, v] = [(0, 2 * qd), (1, kvd), (2, kvd)].map(|(i, n)| matmul_nt(&xi, &w[i], s, h, n));
    let [mut qv, mut gv] = [0; 2].map(|_| Vec::with_capacity(s * qd));
    for ch in qg.data().as_slice().unwrap_or(&[]).chunks_exact(2 * d) {
        qv.extend_from_slice(&ch[..d]);
        gv.extend_from_slice(&ch[d..]);
    }
    let [qi, gi] = [qv, gv].map(|u| Tensor::from_vec(u, qg.requires_grad()));
    let mut qn = apply_qk_norm(&qi, &w[4], s, nh, d)?;
    let mut kn = apply_qk_norm(&k, &w[5], s, kv, d)?;
    if r > 0.0 {
        (qn, kn) = (apply_rope(&qn, s, nh, d, r)?, apply_rope(&kn, s, kv, d, r)?);
    }
    let c = QsaConfig { seq_len: s, num_heads: nh, num_kv_heads: kv, head_dim: d, local_window: l };
    let out = matmul_nt(&qsa_tensor(c, [&qn, &kn, &v, &gi], sel)?, &w[3], s, qd, h);
    Ok(bridge(x, &xi, out, move || {
        let [Some(gq), Some(gg)] = [qi.grad(), gi.grad()] else { return };
        let (a, b) = (gq.as_slice().unwrap_or(&[]), gg.as_slice().unwrap_or(&[]));
        let g = (0..s * nh).flat_map(|t| [&a[t * d..(t + 1) * d], &b[t * d..(t + 1) * d]]);
        prop(&qg, g.flatten().copied().collect());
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
    fn validate(&self, x: &Tensor, seq: usize) -> Result<()> {
        let h = self.hidden;
        let (fh, inter) = self.ffn.dims();
        let bad_x = h == 0 || seq == 0 || seq.checked_mul(h) != Some(x.len()) || !fin(x);
        let bad_n = [self.input_norm.weight.len(), self.post_attn_norm.weight.len()] != [h; 2];
        let Some(fn_) = fh.checked_mul(inter).filter(|&n| fh == h && n > 0) else {
            return Err(Error::InvalidParameter("invalid hybrid block FFN dims".into()));
        };
        let bad_f = [self.ffn.w_gate.len(), self.ffn.w_up.len(), self.ffn.w_down.len()] != [fn_; 3];
        let mw: &[Tensor] = match &self.mixer {
            Qwen4HybridMixer::DeltaNet { w, .. } => w,
            Qwen4HybridMixer::SparseAttn { w, .. } => w,
        };
        let ws = [
            &self.input_norm.weight,
            &self.post_attn_norm.weight,
            &self.ffn.w_gate,
            &self.ffn.w_up,
            &self.ffn.w_down,
        ];
        if bad_x || bad_n || bad_f || !ws.into_iter().chain(mw).all(fin) {
            return Err(Error::InvalidParameter("invalid hybrid block input or weights".into()));
        }
        Ok(())
    }
    pub fn forward(&self, x: &Tensor, seq: usize, sel: &[Vec<usize>]) -> Result<Tensor> {
        self.validate(x, seq)?;
        let h = self.hidden;
        let xi = Tensor::from_vec(x.data().to_vec(), x.requires_grad());
        let n1 = self.input_norm.forward_batched(&xi, seq, h);
        let m = match &self.mixer {
            Qwen4HybridMixer::DeltaNet { dims, w } => dn_fwd(h, *dims, w, &n1, seq)?,
            Qwen4HybridMixer::SparseAttn { .. } => qsa_fwd(self, &n1, seq, sel)?,
        };
        let x1 = bridge(x, &xi, add(&xi, &m), || {});
        let ri = Tensor::from_vec(x1.data().to_vec(), x1.requires_grad());
        let n2 = self.post_attn_norm.forward_batched(&ri, seq, h);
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
