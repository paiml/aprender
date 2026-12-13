//! Host-only PLE core (#8638 G3); norms, conv, and `Transformer` / SafeTensors wiring follow in G3b.

use crate::{autograd::BackwardOp, Error, Result, Tensor};
use ndarray::Array1;
use std::{cell::RefCell, rc::Rc};

fn err(m: &str) -> Error {
    Error::ConfigError(m.into())
}
fn cm(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| err("ple dimension overflow"))
}
fn sl(t: &Tensor) -> Result<&[f32]> {
    t.data().as_slice().ok_or_else(|| err("ple tensor not contiguous"))
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn acc(y: &[f32], x: &[f32], o: usize, e: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| y.chunks(o).zip(x.chunks(e)).map(|(a, b)| a[i / e] * b[i % e]).sum()).collect()
}

/// Host-resident hashed n-gram table (`ple.ple_embedding.ngram_embedding`; always 0 GPU bytes).
pub struct FrozenNgramTable {
    weights: Tensor,
    dims: (usize, usize, usize),
}

impl FrozenNgramTable {
    pub fn new(weights: Vec<f32>, rows: usize, row_width: usize, heads: usize) -> Result<Self> {
        let (expected, _) = (cm(rows, row_width)?, cm(heads, row_width)?);
        if rows == 0 || row_width == 0 || heads == 0 || weights.len() != expected {
            return Err(err("invalid n-gram table shape"));
        }
        Ok(Self { weights: Tensor::from_vec(weights, false), dims: (rows, row_width, heads) })
    }
    pub fn embed_dim(&self) -> Result<usize> {
        cm(self.dims.2, self.dims.1)
    }
    pub fn is_frozen(&self) -> bool {
        !self.weights.requires_grad() && self.weights.grad().is_none()
    }
    pub const fn gpu_bytes(&self) -> usize {
        0
    }
    pub fn as_tensor(&self) -> &Tensor {
        &self.weights
    }
    pub fn lookup(&self, hashed_ids: &[usize], seq_len: usize) -> Result<Tensor> {
        let (rows, rw, heads) = self.dims;
        if seq_len == 0 || hashed_ids.len() != cm(seq_len, heads)? {
            return Err(err("n-gram id count mismatch"));
        }
        let mut out = Vec::with_capacity(cm(seq_len, self.embed_dim()?)?);
        let slice = sl(&self.weights)?;
        for &row in hashed_ids {
            let r = (row < rows).then_some(row).ok_or_else(|| err("n-gram row out of range"))?;
            let ch = cm(r, rw)?.checked_add(rw).and_then(|e| slice.get(e - rw..e));
            out.extend_from_slice(ch.ok_or_else(|| err("slice mismatch"))?);
        }
        Ok(Tensor::from_vec(out, false))
    }
}

struct PleBackward {
    p: [Tensor; 3],
    v: [Vec<f32>; 3],
    gates: Vec<(f32, f32)>,
    dims: (usize, usize, usize, usize),
    rg: Rc<RefCell<Option<Array1<f32>>>>,
}

impl BackwardOp for PleBackward {
    fn backward(&self) {
        let Some(grad_out) = self.rg.borrow().as_ref().cloned() else { return };
        let (Some(go), Ok(hs)) = (grad_out.as_slice(), sl(&self.p[2])) else { return };
        let ((h, c, ch, e), [emb, key, val]) = (self.dims, &self.v);
        let inv_s = (h as f32).sqrt().recip();
        let (mut dh, mut dk, mut dv) = (go.to_vec(), vec![0.0; go.len()], vec![0.0; val.len()]);
        for (m, &(raw, g)) in self.gates.iter().enumerate() {
            let (b, vb) = (m * h, (m / c) * h);
            let dg = dot(&go[b..b + h], &val[vb..vb + h]);
            let ds = if raw.abs() > 1e-6 { 0.5 / raw.abs().sqrt() * inv_s } else { 0.0 };
            let dq = dg * g * (1.0 - g) * ds;
            for j in 0..h {
                dv[vb + j] += go[b + j] * g;
                dk[b + j] = dq * hs[b + j];
                dh[b + j] += dq * key[b + j];
            }
        }
        let p = &self.p;
        let gs = [acc(&dk, emb, ch, e, p[0].len()), acc(&dv, emb, h, e, p[1].len()), dh];
        for (t, g) in p.iter().zip(gs) {
            t.requires_grad().then(|| t.accumulate_grad(Array1::from(g)));
            let _ = t.backward_op().map(|op| op.backward());
        }
    }
}

/// Host-only PLE core combining a frozen n-gram table with trainable linear projections.
pub struct PleLayer {
    pub table: FrozenNgramTable,
    pub key_proj: Tensor,
    pub value_proj: Tensor,
    hc: (usize, usize),
}

impl PleLayer {
    fn dims(tbl: &FrozenNgramTable, h: usize, c: usize, seq: usize) -> Result<[usize; 5]> {
        if h == 0 || c == 0 || seq == 0 {
            return Err(err("ple dimensions must be > 0"));
        }
        let (ch, e) = (cm(c, h)?, tbl.embed_dim()?);
        Ok([ch, e, cm(ch, e)?, cm(h, e)?, cm(seq, ch)?])
    }
    pub fn new(table: FrozenNgramTable, h: usize, c: usize) -> Result<Self> {
        let [_, _, kl, vl, _] = Self::dims(&table, h, c, 1)?;
        let mk = |n, s: f32| (0..n).map(|i| (i as f32 * 0.17 + s).sin() * 0.1).collect();
        let (kp, vp) = (Tensor::from_vec(mk(kl, 0.3), true), Tensor::from_vec(mk(vl, 0.7), true));
        Ok(Self { table, key_proj: kp, value_proj: vp, hc: (h, c) })
    }
    pub fn trainable_params(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.key_proj, &mut self.value_proj]
    }
    pub fn forward(&self, hidden: &Tensor, hashed_ids: &[usize], seq_len: usize) -> Result<Tensor> {
        let ((h, c), kp_t, vp_t) = (self.hc, &self.key_proj, &self.value_proj);
        let [ch, e, kl, vl, hl] = Self::dims(&self.table, h, c, seq_len)?;
        if [kp_t.len(), vp_t.len(), hidden.len()] != [kl, vl, hl] {
            return Err(err("ple shape mismatch"));
        }
        let et = self.table.lookup(hashed_ids, seq_len)?;
        let (emb, kp, vp, hs) = (sl(&et)?, sl(kp_t)?, sl(vp_t)?, sl(hidden)?);
        let lin = |w: &[f32], o| -> Vec<f32> {
            emb.chunks(e).flat_map(|r| w.chunks(e).take(o).map(|u| dot(r, u))).collect()
        };
        let (key, val) = (lin(kp, ch), lin(vp, h));
        let (inv_s, mut out, mut gates) = ((h as f32).sqrt().recip(), Vec::new(), Vec::new());
        let vs = val.chunks(h).flat_map(|vr| std::iter::repeat(vr).take(c));
        for ((kr, qr), vr) in key.chunks(h).zip(hs.chunks(h)).zip(vs) {
            let raw = dot(kr, qr) * inv_s;
            let sg = if raw == 0.0 { 0.0 } else { raw.abs().max(1e-6).sqrt() * raw.signum() };
            let g = 1.0 / (1.0 + (-sg).exp());
            gates.push((raw, g));
            out.extend(qr.iter().zip(vr).map(|(&q, &v)| q + g * v));
        }
        let req = [hidden, kp_t, vp_t].iter().any(|t| t.requires_grad());
        let mut res = Tensor::from_vec(out, req);
        if req {
            let (p, v) = ([kp_t.clone(), vp_t.clone(), hidden.clone()], [emb.to_vec(), key, val]);
            let op = PleBackward { p, v, gates, dims: (h, c, ch, e), rg: res.grad_cell() };
            res.set_backward_op(Rc::new(op));
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{backward, mul, scale, sum};
    use crate::optim::{AdamW, Optimizer};

    #[test]
    fn ple_frozen_non_leaf_fd_and_guards() {
        let d: Vec<f32> = (1..=8).map(|i| i as f32 * 0.1).collect();
        let tbl = FrozenNgramTable::new(d.clone(), 4, 2, 2).unwrap();
        assert!(FrozenNgramTable::new(vec![1.0], usize::MAX, 2, 1).is_err());
        assert!(tbl.lookup(&[0, 4], 1).unwrap_err().to_string().contains("out of range"));
        let mut l = PleLayer::new(tbl, 3, 2).unwrap();
        let (bk, bv) = (l.key_proj.data().to_vec(), l.value_proj.data().to_vec());
        let mut x = Tensor::from_vec((0..12).map(|i| 0.4 + i as f32 * 0.09).collect(), true);
        let w = Tensor::from_vec((0..12).map(|i| (i as f32 * 0.4 + 0.2).cos()).collect(), false);
        let ids = [0, 2, 1, 3];
        backward(&mut sum(&mul(&l.forward(&scale(&x, 1.5), &ids, 2).unwrap(), &w)), None);
        assert!(l.table.is_frozen() && l.table.gpu_bytes() == 0);
        let gs = [x.grad().unwrap(), l.key_proj.grad().unwrap(), l.value_proj.grad().unwrap()];
        for (k, g) in gs.iter().enumerate() {
            for (i, &a) in g.iter().enumerate() {
                let o = [x.data(), l.key_proj.data(), l.value_proj.data()][k][i];
                let mut f = |v| {
                    let arr = [&mut x, &mut l.key_proj, &mut l.value_proj];
                    arr[k].data_mut()[i] = v;
                    sum(&mul(&l.forward(&scale(&x, 1.5), &ids, 2).unwrap(), &w)).data()[0]
                };
                assert!((a - (f(o + 1e-3) - f(o - 1e-3)) / 2e-3).abs() < 5e-3, "t{k}[{i}]");
                f(o);
            }
        }
        AdamW::default_params(1e-2).step_refs(&mut l.trainable_params());
        assert!(l.table.as_tensor().data().to_vec() == d && l.table.is_frozen());
        assert!(l.key_proj.data().to_vec() != bk && l.value_proj.data().to_vec() != bv);
        assert!(l.forward(&w, &[0, 1], 1).is_err());
        l.key_proj = Tensor::from_vec(vec![0.0; 2], true);
        assert!(l.forward(&x, &ids, 2).is_err());
        assert!(PleLayer::new(FrozenNgramTable::new(d, 4, 2, 2).unwrap(), usize::MAX, 2).is_err());
    }
}
