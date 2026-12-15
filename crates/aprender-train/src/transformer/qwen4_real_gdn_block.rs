//! G9 S6: real Qwen4 Gated DeltaNet (GDN) decoder block (`Qwen4RealGdnBlock`).
use super::deltanet::{dn_tensor_ungated, gated_rms_norm_tensor};
use super::qwen4_gated_residual::{prop, wrap_op, FnBwd, Qwen4GatedResidual};
use super::qwen4_gdn_ops::{causal_conv1d_silu_tensor, decay_logit_tensor};
use super::qwen4_moe::Qwen4FrozenMoe;
use super::qwen4_real_gdn_load::Qwen4RealGdnLayer;
use crate::autograd::matmul_nt;
use crate::{Error, Result, Tensor};
use std::cell::RefCell;
use std::{cell::Cell, rc::Rc};
/// Geometry and hyperparameters for [`Qwen4RealGdnBlock`].
#[derive(Debug, Clone, Copy)]
pub struct Qwen4RealGdnConfig {
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    pub num_experts: usize,
    pub expert_inter: usize,
    pub top_k: usize,
    pub eps: f32,
}
/// Real Qwen4 GDN decoder block: `hc_attn(gdn) -> hc_ffn(moe)`.
#[derive(Clone)]
pub struct Qwen4RealGdnBlock {
    pub cfg: Qwen4RealGdnConfig,
    pub hc_attn: Qwen4GatedResidual,
    pub hc_ffn: Qwen4GatedResidual,
    pub w: [Tensor; 5],
    pub ssm: [Tensor; 4],
    pub moe: Qwen4FrozenMoe,
}
fn tv(v: Vec<f32>) -> Tensor {
    Tensor::from_vec(v, true)
}
fn repeat_heads(t: &Tensor, seq: usize, nv: usize) -> Tensor {
    let d = t.data().to_vec();
    wrap_op((0..seq * nv).map(|i| d[i % nv]).collect(), [t], move |go| {
        let mut g = vec![0.0; nv];
        go.iter().enumerate().for_each(|(i, &gv)| g[i % nv] += gv);
        Some([g])
    })
}
fn split_qkv_bwd(
    src: &std::cell::RefCell<Option<ndarray::Array1<f32>>>,
    dst: &mut [f32],
    (qkv_rows, v_row, off, hk, rep): (usize, usize, usize, usize, usize),
) {
    if let Some(gs) = src.borrow().as_ref() {
        for (i, &gv) in gs.iter().enumerate() {
            let (t, r) = (i / v_row, i % v_row);
            dst[t * qkv_rows + off + ((r / hk) / rep) * hk + (r % hk)] += gv;
        }
    }
}
fn split_qkv(
    qkv: &Tensor,
    seq: usize,
    nk: usize,
    nv: usize,
    hk: usize,
    hv: usize,
) -> Result<[Tensor; 3]> {
    if nk == 0 || nv == 0 || !nv.is_multiple_of(nk) || hk != hv {
        return Err(Error::InvalidParameter("gdn block: invalid head geometry".into()));
    }
    let (rep, k_row, v_row) = (nv / nk, nk * hk, nv * hv);
    let (qkv_rows, d) = (2 * k_row + v_row, qkv.data().to_vec());
    let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for row in d.chunks_exact(qkv_rows) {
        for h in 0..nk {
            (0..rep).for_each(|_| {
                q.extend_from_slice(&row[h * hk..(h + 1) * hk]);
                k.extend_from_slice(&row[k_row + h * hk..k_row + (h + 1) * hk]);
            });
        }
        v.extend_from_slice(&row[2 * k_row..]);
    }
    let req = qkv.requires_grad();
    let mut out = [Tensor::from_vec(q, req), Tensor::from_vec(k, req), Tensor::from_vec(v, req)];
    if !req {
        return Ok(out);
    }
    let (qkv_c, qg, kg, vg, rem) = (
        qkv.clone(),
        out[0].grad_cell(),
        out[1].grad_cell(),
        out[2].grad_cell(),
        Cell::new(3usize),
    );
    let op = Rc::new(FnBwd(move || {
        rem.set(rem.get() - 1);
        if rem.get() > 0 {
            return;
        }
        let mut g_qkv = vec![0.0; seq * qkv_rows];
        split_qkv_bwd(&qg, &mut g_qkv, (qkv_rows, v_row, 0, hk, rep));
        split_qkv_bwd(&kg, &mut g_qkv, (qkv_rows, v_row, k_row, hk, rep));
        split_qkv_bwd(&vg, &mut g_qkv, (qkv_rows, v_row, 2 * k_row, v_row, 1));
        prop(&qkv_c, g_qkv);
    }));
    out.iter_mut().for_each(|t| t.set_backward_op(op.clone()));
    Ok(out)
}
impl Qwen4RealGdnBlock {
    /// Construct a [`Qwen4RealGdnBlock`] from a loaded [`Qwen4RealGdnLayer`].
    pub fn from_layer(l: Qwen4RealGdnLayer, cfg: Qwen4RealGdnConfig) -> Result<Self> {
        let h = cfg.hidden;
        let hc = |n, d, u, i| {
            Qwen4GatedResidual::new(
                h,
                cfg.hc_count,
                cfg.hc_lowrank,
                cfg.eps,
                &[tv(n), tv(d), tv(u), tv(i)],
            )
        };
        Ok(Self {
            cfg,
            hc_attn: hc(l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject),
            hc_ffn: hc(l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject),
            w: [tv(l.w0), tv(l.w1), tv(l.w2), tv(l.w3), tv(l.w4)],
            ssm: [tv(l.ssm_conv1d), tv(l.ssm_dt_bias), tv(l.ssm_a), tv(l.ssm_norm)],
            moe: Qwen4FrozenMoe {
                hidden: h,
                expert_inter: cfg.expert_inter,
                shared_inter: l.ffn_gate_shexp.len() / h.max(1),
                num_experts: cfg.num_experts,
                top_k: cfg.top_k,
                router: l.ffn_gate_inp,
                gate_exps: l.ffn_gate_exps,
                up_exps: l.ffn_up_exps,
                down_exps: l.ffn_down_exps,
                shexp_gate: tv(l.ffn_gate_shexp),
                shexp_up: tv(l.ffn_up_shexp),
                shexp_down: tv(l.ffn_down_shexp),
                ffn_gate_inp_shexp: tv(l.ffn_gate_inp_shexp),
            },
        })
    }
    fn gdn_forward(&self, x: &Tensor, seq: usize) -> Result<Tensor> {
        let c = &self.cfg;
        let (h, nk, nv, hk, hv) =
            (c.hidden, c.num_k_heads, c.num_v_heads, c.head_k_dim, c.head_v_dim);
        let (v_rows, qkv_rows) = (nv * hv, 2 * nk * hk + nv * hv);
        let qkv = causal_conv1d_silu_tensor(
            &matmul_nt(x, &self.w[0], seq, h, qkv_rows),
            &self.ssm[0],
            seq,
            qkv_rows,
            c.conv_kernel,
        )?;
        let [q, k, v] = split_qkv(&qkv, seq, nk, nv, hk, hv)?;
        let alpha = decay_logit_tensor(
            &matmul_nt(x, &self.w[2], seq, h, nv),
            &repeat_heads(&self.ssm[1], seq, nv),
            &repeat_heads(&self.ssm[2], seq, nv),
        )?;
        let beta = matmul_nt(x, &self.w[3], seq, h, nv);
        let dn = dn_tensor_ungated(
            [seq, nv, hv],
            [&q, &k, &v, &alpha, &beta, &Tensor::zeros(seq * v_rows, false)],
        )?;
        let normed = gated_rms_norm_tensor(
            &dn,
            &matmul_nt(x, &self.w[1], seq, h, v_rows),
            &self.ssm[3],
            c.eps,
            hv,
        )?;
        Ok(matmul_nt(&normed, &self.w[4], seq, v_rows, h))
    }
    /// Forward pass over `streams` of shape `[hc_count * seq_len * hidden]`.
    pub fn forward_train(&self, streams: &Tensor, seq_len: usize) -> Result<Tensor> {
        let want = self.cfg.hc_count * seq_len * self.cfg.hidden;
        if seq_len == 0 || streams.len() != want {
            return Err(Error::InvalidParameter("qwen4_real_gdn_block: bad streams len".into()));
        }
        let run = |hc: &Qwen4GatedResidual, inp: &Tensor, f: &dyn Fn(&Tensor) -> Result<Tensor>| {
            let mut err = None;
            let out = hc.forward_step(inp, |x| {
                f(x).unwrap_or_else(|e| {
                    err = Some(e);
                    Tensor::zeros(seq_len * self.cfg.hidden, false)
                })
            });
            err.map_or(Ok(out), Err)
        };
        let after_attn = run(&self.hc_attn, streams, &|x| self.gdn_forward(x, seq_len))?;
        run(&self.hc_ffn, &after_attn, &|x| self.moe.forward(x))
    }
}
