//! Frozen host-resident per-layer n-gram embedding (PLE) for `qwen4_exp` (#8638 G3).

use crate::autograd::{add, matmul_nt, BackwardOp};
use crate::{Error, Result, Tensor};
use ndarray::Array1;
use std::{cell::RefCell, rc::Rc};

/// Host-resident hashed n-gram embedding table (`ple.ple_embedding.ngram_embedding`).
pub struct FrozenNgramTable {
    weights: Tensor,
    rows: usize,
    row_width: usize,
    heads: usize,
}

impl FrozenNgramTable {
    /// Build a frozen, host-resident n-gram table `[rows, row_width]`.
    pub fn new(weights: Vec<f32>, rows: usize, row_width: usize, heads: usize) -> Result<Self> {
        if rows == 0 || row_width == 0 || heads == 0 || weights.len() != rows * row_width {
            return Err(Error::ConfigError("invalid n-gram table shape".into()));
        }
        Ok(Self { weights: Tensor::from_vec(weights, false), rows, row_width, heads })
    }

    pub fn embed_dim(&self) -> usize {
        self.heads * self.row_width
    }

    pub fn is_frozen(&self) -> bool {
        !self.weights.requires_grad() && self.weights.grad().is_none()
    }

    /// Device bytes allocated for the table, its gradient, and optimizer state (always 0).
    pub const fn gpu_bytes(&self) -> usize {
        0
    }

    pub fn as_tensor(&self) -> &Tensor {
        &self.weights
    }

    /// Host-only lookup of hashed n-gram row indices (`[seq_len * heads]` -> `[seq_len, embed_dim]`).
    pub fn lookup(&self, hashed_ids: &[usize], seq_len: usize) -> Result<Tensor> {
        if seq_len == 0 || hashed_ids.len() != seq_len * self.heads {
            return Err(Error::ConfigError("n-gram id count mismatch".into()));
        }
        let table = self.weights.data();
        let slice = table.as_slice().expect("n-gram table must be contiguous");
        let mut out = Vec::with_capacity(seq_len * self.embed_dim());
        for &row in hashed_ids {
            if row >= self.rows {
                return Err(Error::ConfigError(format!("n-gram row {row} out of range")));
            }
            let start = row * self.row_width;
            out.extend_from_slice(&slice[start..start + self.row_width]);
        }
        Ok(Tensor::from_vec(out, false))
    }
}

struct PleGateBackward {
    inputs: [Tensor; 3],
    gates: Vec<f32>,
    hc: (usize, usize),
    result_grad: Rc<RefCell<Option<Array1<f32>>>>,
}

impl BackwardOp for PleGateBackward {
    fn backward(&self) {
        let Some(grad_out) = self.result_grad.borrow().as_ref().cloned() else { return };
        let (h, c) = self.hc;
        let (kd, qd, vd) = (self.inputs[0].data(), self.inputs[1].data(), self.inputs[2].data());
        let (mut gk, mut gq, mut gv) =
            (vec![0.0; kd.len()], vec![0.0; qd.len()], vec![0.0; vd.len()]);
        for (idx, (&go, &g)) in grad_out.iter().zip(&self.gates).enumerate() {
            let v_idx = (idx / (c * h)) * h + (idx % h);
            let d_kq = go * vd[v_idx] * g * (1.0 - g);
            gk[idx] = d_kq * qd[idx];
            gq[idx] = d_kq * kd[idx];
            gv[v_idx] += go * g;
        }
        for (t, g) in self.inputs.iter().zip([gk, gq, gv]) {
            if t.requires_grad() {
                t.accumulate_grad(Array1::from(g));
            }
            if let Some(op) = t.backward_op() {
                op.backward();
            }
        }
    }
}

fn ple_gate(key: &Tensor, query: &Tensor, val: &Tensor, h: usize, c: usize) -> Tensor {
    let (kd, qd, vd) = (key.data(), query.data(), val.data());
    let (mut gates, mut out) = (Vec::with_capacity(kd.len()), Vec::with_capacity(kd.len()));
    for (idx, (&k, &q)) in kd.iter().zip(qd.iter()).enumerate() {
        let g = 1.0 / (1.0 + (-(k * q)).exp());
        gates.push(g);
        out.push(g * vd[(idx / (c * h)) * h + (idx % h)]);
    }
    let req = key.requires_grad() || query.requires_grad() || val.requires_grad();
    let mut res = Tensor::from_vec(out, req);
    if req {
        let inputs = [key.clone(), query.clone(), val.clone()];
        res.set_backward_op(Rc::new(PleGateBackward {
            inputs,
            gates,
            hc: (h, c),
            result_grad: res.grad_cell(),
        }));
    }
    res
}

/// Per-layer embedding (PLE) layer combining frozen host n-gram lookup with trainable projections.
pub struct PleLayer {
    pub table: FrozenNgramTable,
    pub key_proj: Tensor,
    pub value_proj: Tensor,
    hidden_size: usize,
    hc_count: usize,
}

impl PleLayer {
    pub fn new(table: FrozenNgramTable, hidden_size: usize, hc_count: usize) -> Result<Self> {
        if hidden_size == 0 || hc_count == 0 {
            return Err(Error::ConfigError("hidden_size and hc_count must be > 0".into()));
        }
        let (ch, e) = (hc_count * hidden_size, table.embed_dim());
        let init = |n, s: f32| {
            Tensor::from_vec((0..n).map(|i| ((i as f32) * 0.17 + s).sin() * 0.1).collect(), true)
        };
        Ok(Self {
            table,
            key_proj: init(ch * e, 0.3),
            value_proj: init(hidden_size * e, 0.7),
            hidden_size,
            hc_count,
        })
    }

    pub fn trainable_params(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.key_proj, &mut self.value_proj]
    }

    pub fn forward(&self, hidden: &Tensor, hashed_ids: &[usize], seq_len: usize) -> Result<Tensor> {
        let ch = self.hc_count * self.hidden_size;
        if seq_len == 0 || hidden.len() != seq_len * ch {
            return Err(Error::ConfigError("hidden shape mismatch".into()));
        }
        let (emb, e) = (self.table.lookup(hashed_ids, seq_len)?, self.table.embed_dim());
        let key = matmul_nt(&emb, &self.key_proj, seq_len, e, ch);
        let val = matmul_nt(&emb, &self.value_proj, seq_len, e, self.hidden_size);
        Ok(add(hidden, &ple_gate(&key, hidden, &val, self.hidden_size, self.hc_count)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{backward, sum};
    use crate::optim::{AdamW, Optimizer};

    #[test]
    fn frozen_ngram_table_stays_zero_grad_off_gpu_while_layer_gradients_flow() {
        let tbl = FrozenNgramTable::new((1..=24).map(|i| i as f32 * 0.1).collect(), 6, 4, 2)
            .expect("table");
        let mut layer = PleLayer::new(tbl, 3, 2).expect("valid layer");
        assert!(layer.table.is_frozen() && layer.table.gpu_bytes() == 0);
        let before_table = layer.table.as_tensor().data().to_vec();
        let (bk, bv) = (layer.key_proj.data().to_vec(), layer.value_proj.data().to_vec());
        let hidden = Tensor::from_vec(vec![0.25; 12], true);
        let mut loss = sum(&layer.forward(&hidden, &[0, 3, 1, 5], 2).expect("forward"));
        backward(&mut loss, None);
        assert!(layer.table.as_tensor().grad().is_none());
        for g in [&hidden, &layer.key_proj, &layer.value_proj] {
            assert!(g.grad().expect("grad").iter().map(|v| v * v).sum::<f32>() > 1e-12);
        }
        let mut params = layer.trainable_params();
        assert_eq!(params.len(), 2);
        AdamW::default_params(1e-2).step_refs(&mut params);
        assert_eq!(layer.table.as_tensor().data().to_vec(), before_table);
        assert!(layer.table.is_frozen());
        assert_ne!(layer.key_proj.data().to_vec(), bk);
        assert_ne!(layer.value_proj.data().to_vec(), bv);
    }

    #[test]
    fn lookup_and_forward_refuse_invalid_inputs() {
        let table = FrozenNgramTable::new(vec![1.0; 8], 2, 4, 2).expect("valid table");
        let err = table.lookup(&[0, 2], 1).expect_err("oob row");
        assert!(err.to_string().contains("out of range"));
        let layer = PleLayer::new(table, 3, 1).expect("layer");
        assert!(layer.forward(&Tensor::from_vec(vec![0.0; 2], true), &[0, 1], 1).is_err());
    }
}
