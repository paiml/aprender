//! Qwen4 frozen-expert MoE with trainable shared expert and gate (#8892, G9 slice S5).

use crate::autograd::{add, matmul_nt, mul, swish};
use crate::transformer::qwen4_gated_residual::wrap_op;
use crate::transformer::qwen4_real_load::QuantTensor;
use crate::{Error, Result, Tensor};
use realizar::qwen4_parity::{route_top_k, TieBreakOrder};
use realizar::qwen4_qmat::{QExperts, QMat};
use std::collections::BTreeMap;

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

/// One routed expert of one token, as the forward pass computed it.
struct ExpertStep {
    id: usize,
    w: f32,
    g: Vec<f32>,
    u: Vec<f32>,
    d: Vec<f32>,
}

/// What the backward pass of the routed sum needs: the router, a copy of the
/// frozen weights of each expert that was used, and the steps of each token.
struct RoutedTape<'a> {
    moe: &'a Qwen4FrozenMoe,
    experts: BTreeMap<usize, [QuantTensor; 3]>,
    steps: Vec<Vec<ExpertStep>>,
}

/// `out += m^T v`, one decoded row at a time.
fn add_transposed(m: &QMat<'_>, v: &[f32], out: &mut [f32]) -> std::result::Result<(), String> {
    for (r, &vr) in v.iter().enumerate() {
        out.iter_mut().zip(m.row(r)?).for_each(|(o, mv)| *o += vr * mv);
    }
    Ok(())
}

/// The matrix of expert `id` out of a merged `[experts, rows, cols]` tensor.
fn expert_of(qt: &QuantTensor, id: usize, experts: usize) -> QuantTensor {
    let len = qt.bytes.len() / experts;
    QuantTensor {
        name: qt.name.clone(),
        qtype: qt.qtype,
        dims: qt.dims[1..].to_vec(),
        bytes: qt.bytes[id * len..(id + 1) * len].to_vec(),
    }
}

impl<'a> RoutedTape<'a> {
    fn new(moe: &'a Qwen4FrozenMoe, seq: usize) -> Self {
        Self { moe, experts: BTreeMap::new(), steps: (0..seq).map(|_| Vec::new()).collect() }
    }

    fn push(&mut self, t: usize, step: ExpertStep) {
        let m = self.moe;
        self.experts.entry(step.id).or_insert_with(|| {
            [&m.gate_exps, &m.up_exps, &m.down_exps].map(|q| expert_of(q, step.id, m.num_experts))
        });
        self.steps[t].push(step);
    }

    /// The routed sum as a node of the graph whose only input is `x`.
    fn wrap(self, out: Vec<f32>, x: &Tensor) -> Tensor {
        let (h, router) = (self.moe.hidden, self.moe.router.clone());
        let (experts, steps) = (self.experts, self.steps);
        wrap_op(out, [x], move |g| match routed_vjp(&router, &experts, &steps, g, h) {
            Ok(gx) => Some([gx]),
            // The same bytes were read in the forward pass.
            Err(e) => panic!("qwen4_moe backward: {e}"),
        })
    }
}

fn mat(q: &QuantTensor) -> std::result::Result<QMat<'_>, String> {
    q.qmat().map_err(|e| e.to_string())
}

/// `dL/dx` of `sum_e w_e(x) * down_e(silu(gate_e x) * up_e x)`, where `w` is the
/// softmax over the router logits of the chosen experts.
fn routed_vjp(
    router: &QuantTensor,
    experts: &BTreeMap<usize, [QuantTensor; 3]>,
    steps: &[Vec<ExpertStep>],
    grad: &[f32],
    h: usize,
) -> std::result::Result<Vec<f32>, String> {
    let router = mat(router)?;
    let mut gx = vec![0.0f32; grad.len()];
    for ((token, go), gxt) in steps.iter().zip(grad.chunks(h)).zip(gx.chunks_mut(h)) {
        let score: Vec<f32> =
            token.iter().map(|s| s.d.iter().zip(go).map(|(a, b)| a * b).sum()).collect();
        let mean: f32 = token.iter().zip(&score).map(|(s, v)| s.w * v).sum();
        for (s, &sc) in token.iter().zip(&score) {
            let [gate, up, down] = &experts[&s.id];
            let mut back = vec![0.0f32; s.g.len()];
            add_transposed(&mat(down)?, go, &mut back)?;
            let (mut gg, mut gu) = (back.clone(), back);
            for i in 0..s.g.len() {
                let sig = 1.0 / (1.0 + (-s.g[i]).exp());
                gg[i] *= s.w * s.u[i] * (sig + s.g[i] * sig * (1.0 - sig));
                gu[i] *= s.w * s.g[i] * sig;
            }
            add_transposed(&mat(gate)?, &gg, gxt)?;
            add_transposed(&mat(up)?, &gu, gxt)?;
            // d softmax: dL/dlogit[e] = w[e] * (score[e] - mean)
            let gl = s.w * (sc - mean);
            gxt.iter_mut().zip(router.row(s.id)?).for_each(|(o, r)| *o += gl * r);
        }
    }
    Ok(gx)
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
        let mut tape = x.requires_grad().then(|| RoutedTape::new(self, seq));
        for t in 0..seq {
            let xt = &xd
                .as_slice()
                .ok_or_else(|| Error::InvalidParameter("qwen4_moe: non-contiguous input".into()))?
                [t * h..(t + 1) * h];
            let logits = router.matvec(xt).map_err(Error::InvalidParameter)?;
            let routed = route_top_k(&logits, self.top_k, true, TieBreakOrder::LowestIndex)
                .map_err(|e| Error::InvalidParameter(format!("qwen4_moe route_top_k: {e}")))?;
            for &(id, w) in &routed {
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
                if let Some(tape) = &mut tape {
                    tape.push(t, ExpertStep { id, w, g, u, d });
                }
            }
        }

        let sg = swish(&matmul_nt(x, &self.shexp_gate, seq, h, self.shared_inter));
        let su = matmul_nt(x, &self.shexp_up, seq, h, self.shared_inter);
        let shexp = matmul_nt(&mul(&sg, &su), &self.shexp_down, seq, self.shared_inter, h);
        let gate = sigmoid_t(&matmul_nt(x, &self.ffn_gate_inp_shexp, seq, h, 1));
        let shared_scaled = broadcast_gate_mul(&gate, &shexp, seq, h);
        let routed = match tape {
            Some(tape) => tape.wrap(routed_out, x),
            None => Tensor::from_vec(routed_out, false),
        };
        Ok(add(&routed, &shared_scaled))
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
