//! Qwen4 frozen-expert MoE with trainable shared expert and gate (#8892, G9 slice S5).

use crate::autograd::{add, matmul_nt, mul, swish};
use crate::transformer::qwen4_gated_residual::wrap_op;
use crate::transformer::qwen4_real_load::QuantTensor;
use crate::{Error, Result, Tensor};
use realizar::qwen4_parity::{route_top_k, TieBreakOrder};
use realizar::qwen4_qmat::QExperts;

/// Frozen-expert MoE layer: quantized routed experts + trainable `shexp` SwiGLU + `shared_gate`.
#[derive(Clone)]
pub struct Qwen4FrozenMoe {
    /// Hidden dimension `H`.
    pub hidden: usize,
    /// Routed expert intermediate dimension `I_e`.
    pub expert_inter: usize,
    /// Shared expert intermediate dimension `I_s`.
    pub shared_inter: usize,
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Number of active routed experts per token `K`.
    pub top_k: usize,
    /// Frozen router weight `[E, H]`.
    pub router: QuantTensor,
    /// Frozen routed gate projections `[E, I_e, H]`.
    pub gate_exps: QuantTensor,
    /// Frozen routed up projections `[E, I_e, H]`.
    pub up_exps: QuantTensor,
    /// Frozen routed down projections `[E, H, I_e]`.
    pub down_exps: QuantTensor,
    /// Trainable shared expert gate projection `[I_s, H]`.
    pub shexp_gate: Tensor,
    /// Trainable shared expert up projection `[I_s, H]`.
    pub shexp_up: Tensor,
    /// Trainable shared expert down projection `[H, I_s]`.
    pub shexp_down: Tensor,
    /// Trainable shared gate weight `[H]` (`sigmoid(ffn_gate_inp_shexp . x)`).
    pub ffn_gate_inp_shexp: Tensor,
}

fn sigmoid_t(x: &Tensor) -> Tensor {
    let y: Vec<f32> = x.data().iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let yc = y.clone();
    wrap_op(y, [x], move |g| {
        Some([g.iter().zip(&yc).map(|(&gi, &yi)| gi * yi * (1.0 - yi)).collect()])
    })
}

fn broadcast_gate_mul(gate: &Tensor, val: &Tensor, seq: usize, hidden: usize) -> Tensor {
    let (gd, vd) = (gate.data().to_vec(), val.data().to_vec());
    let out: Vec<f32> = (0..seq * hidden).map(|i| gd[i / hidden] * vd[i]).collect();
    wrap_op(out, [gate, val], move |g| {
        let mut gg = vec![0.0; seq];
        let mut gv = vec![0.0; seq * hidden];
        for i in 0..seq * hidden {
            let t = i / hidden;
            gg[t] += g[i] * vd[i];
            gv[i] = g[i] * gd[t];
        }
        Some([gg, gv])
    })
}

fn qexperts(qt: &QuantTensor) -> Result<QExperts<'_>> {
    QExperts::new(&qt.name, qt.qtype, &qt.dims, &qt.bytes).map_err(Error::InvalidParameter)
}

impl Qwen4FrozenMoe {
    /// Forward pass: frozen top-k routed experts + trainable `shared_gate * shexp(x)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.hidden;
        if h == 0 || x.is_empty() || x.len() % h != 0 {
            return Err(Error::InvalidParameter(format!(
                "qwen4_moe: input len {} not a non-zero multiple of hidden {h}",
                x.len()
            )));
        }
        let seq = x.len() / h;
        let router = self.router.qmat()?;
        let gate_exps = qexperts(&self.gate_exps)?;
        let up_exps = qexperts(&self.up_exps)?;
        let down_exps = qexperts(&self.down_exps)?;

        let xd = x.data();
        let mut routed_out = vec![0.0f32; seq * h];
        for t in 0..seq {
            let xt = &xd
                .as_slice()
                .ok_or_else(|| Error::InvalidParameter("qwen4_moe: non-contiguous input".into()))?
                [t * h..(t + 1) * h];
            let logits = router.matvec(xt).map_err(Error::InvalidParameter)?;
            let routed = route_top_k(&logits, self.top_k, true, TieBreakOrder::LowestIndex)
                .map_err(|e| Error::InvalidParameter(format!("qwen4_moe route_top_k: {e}")))?;
            for (id, w) in routed {
                let g = gate_exps
                    .expert(id)
                    .and_then(|m| m.matvec(xt))
                    .map_err(Error::InvalidParameter)?;
                let u = up_exps
                    .expert(id)
                    .and_then(|m| m.matvec(xt))
                    .map_err(Error::InvalidParameter)?;
                let act: Vec<f32> =
                    g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let d = down_exps
                    .expert(id)
                    .and_then(|m| m.matvec(&act))
                    .map_err(Error::InvalidParameter)?;
                for (o, &dv) in routed_out[t * h..(t + 1) * h].iter_mut().zip(&d) {
                    *o += w * dv;
                }
            }
        }

        let sg = swish(&matmul_nt(x, &self.shexp_gate, seq, h, self.shared_inter));
        let su = matmul_nt(x, &self.shexp_up, seq, h, self.shared_inter);
        let shexp = matmul_nt(&mul(&sg, &su), &self.shexp_down, seq, self.shared_inter, h);
        let gate = sigmoid_t(&matmul_nt(x, &self.ffn_gate_inp_shexp, seq, h, 1));
        let shared_scaled = broadcast_gate_mul(&gate, &shexp, seq, h);
        Ok(add(&Tensor::from_vec(routed_out, false), &shared_scaled))
    }

    /// Mutable references to all trainable parameters (`shexp` + `ffn_gate_inp_shexp`).
    pub fn trainable_mut(&mut self) -> Vec<&mut Tensor> {
        vec![
            &mut self.shexp_gate,
            &mut self.shexp_up,
            &mut self.shexp_down,
            &mut self.ffn_gate_inp_shexp,
        ]
    }
}
