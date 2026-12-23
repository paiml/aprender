//! Every differentiable operation, layer and loss of `entrenar`, checked against a central
//! finite difference.
//!
//! For a function `f`, `L = sum(f(inputs) * W)` with fixed irregular `W`. The library gradient of
//! every input and parameter is compared with `(L(x+h) - L(x-h)) / 2h`. Each row runs twice: once
//! as is and once as `f(inputs) + f(inputs)`, so that a value used twice is covered.
//!
//! `KNOWN_BAD` lists what is wrong today, each with the id of its defect. It can only shrink: a
//! listed row that is right fails ("repaired: take it off the list"), and so does a wrong row that
//! is not listed. A public function that returns a `Tensor`, or a `LossFn` or `Module`, without a
//! row and without a written exemption fails by name.
#![allow(clippy::all, clippy::pedantic, clippy::disallowed_methods)]

#[rustfmt::skip] // formatted once, by the rules of the crate that holds it
#[path = "../../aprender-core/tests/gradient_scan/mod.rs"]
mod gradient_scan;

#[path = "every_op_has_a_right_gradient/attention.rs"]
mod attention_rows;
#[path = "every_op_has_a_right_gradient/blocks.rs"]
mod block_rows;
#[path = "every_op_has_a_right_gradient/heads.rs"]
mod head_rows;
#[path = "every_op_has_a_right_gradient/ops.rs"]
mod op_rows;
#[path = "every_op_has_a_right_gradient/qwen4.rs"]
mod qwen4_rows;
#[cfg(feature = "realizar")]
#[path = "every_op_has_a_right_gradient/realizar_rows.rs"]
mod realizar_rows;

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

use attention_rows::{cfg, lora, KV_DIM, Q_DIM};
use entrenar::autograd::*;
use entrenar::finetune::{
    bce_with_logits_loss, cross_entropy_loss, ClassificationHead, LinearProbe,
};
use entrenar::lora::{DoRALayer, LoRALayer, LoRAScaling, QLoRALayer};
use entrenar::quant::{fake_quantize, FakeQuantConfig, FakeQuantize};
use entrenar::train::{
    BCEWithLogitsLoss, CausalLMLoss, CrossEntropyLoss, HuberLoss, L1Loss, LossFn, MSELoss,
    SampleWeightedLoss, SmoothL1Loss, WeightedLoss,
};
use entrenar::transformer::deltanet::{dn_tensor, dn_tensor_ungated, gated_rms_norm_tensor};
use entrenar::transformer::qsa::{qsa_tensor, QsaConfig};
use entrenar::transformer::qwen4_gated_residual::{
    sigmoid_tensor, weighted_branch_sum, Qwen4GatedResidual,
};
use entrenar::transformer::qwen4_gdn_ops::{causal_conv1d_silu_tensor, decay_logit_tensor};
use entrenar::transformer::qwen4_hybrid::{Qwen4HybridBlock, Qwen4HybridMixer};
use entrenar::transformer::{
    EncoderBlock, EncoderFeedForward, EncoderModel, FrozenNgramTable, LayerNorm,
    LearnedPositionEmbedding, ModelArchitecture, MultiHeadAttention, MultiHeadAttentionWithLoRA,
    PleLayer, Transformer, TransformerConfig,
};
use entrenar::Tensor;
use ndarray::Array1;

/// (row, defect ids, inputs whose gradient is wrong or lost today). A repair removes its entry.
const KNOWN_BAD: &[(&str, &str, &[&str])] = &[
    ("BCEWithLogitsLoss", "TRAIN-loss-ignores-incoming-gradient", &["logits"]),
    ("CausalLMLoss", "TRAIN-loss-ignores-incoming-gradient", &["logits"]),
    ("ClassificationHead::cls_pool", "TRAIN-heads-pooling-lost", &["hidden"]),
    ("ClassificationHead::forward", "TRAIN-heads-pooling-lost", &["bias", "hidden", "weight"]),
    (
        "ClassificationHead::forward_with_pooling",
        "TRAIN-heads-pooling-lost",
        &["bias", "hidden", "weight"],
    ),
    ("ClassificationHead::last_token_pool", "TRAIN-heads-pooling-lost", &["hidden"]),
    ("ClassificationHead::mean_pool", "TRAIN-heads-pooling-lost", &["hidden"]),
    ("CrossEntropyLoss", "TRAIN-loss-ignores-incoming-gradient", &["logits"]),
    ("DoRALayer::forward", "TRAIN-qlora-dora-lost", &["a", "b", "magnitude", "x"]),
    ("Embedding::forward", "TRAIN-embedding-lost", &["weight"]),
    ("EncoderBlock::forward", "TRAIN-encoder-lost", &["w_q", "w_up", "x"]),
    (
        "EncoderFeedForward::forward",
        "TRAIN-encoder-lost",
        &["b_down", "b_up", "w_down", "w_up", "x"],
    ),
    (
        "EncoderModel::cls_embedding",
        "TRAIN-encoder-lost",
        &[
            "emb_norm.weight",
            "embed_tokens",
            "layers.0.ffn_norm.weight",
            "layers.0.w_q",
            "layers.0.w_up",
            "position",
        ],
    ),
    (
        "EncoderModel::forward",
        "TRAIN-encoder-lost",
        &[
            "emb_norm.weight",
            "embed_tokens",
            "layers.0.ffn_norm.weight",
            "layers.0.w_q",
            "layers.0.w_up",
            "position",
        ],
    ),
    ("FakeQuantize::forward", "TRAIN-fake-quantize-no-ste", &["x"]),
    ("HuberLoss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    ("L1Loss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    ("LayerNorm::forward_batched", "TRAIN-encoder-lost", &["bias", "weight", "x"]),
    ("LearnedPositionEmbedding::forward", "TRAIN-embedding-lost", &["weight"]),
    ("LinearProbe::forward", "TRAIN-heads-pooling-lost", &["embedding"]),
    ("MSELoss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    (
        "MultiHeadAttention::forward(use_bias)",
        "TRAIN-use-bias-attention-lost",
        &["b_q", "b_v", "w_k", "w_q", "w_v", "x"],
    ),
    (
        "MultiHeadAttention::forward_with_lora_adapters(use_bias)",
        "TRAIN-use-bias-attention-lost",
        &["b_q", "b_v"],
    ),
    (
        "MultiHeadAttentionWithLoRA::forward",
        "TRAIN-lora-attention-qkv-lost",
        &["k.a", "k.b", "q.a", "q.b", "v.a", "v.b", "x"],
    ),
    ("QLoRALayer::forward", "TRAIN-qlora-dora-lost", &["a", "b", "x"]),
    ("Qwen4FrozenMoe::forward", "TRAIN-qwen4-moe-input-grad", &["x"]),
    ("RMSNorm::forward", "TRAIN-rmsnorm-single-wrong", &["x"]),
    ("SampleWeightedLoss::forward_weighted", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    ("SmoothL1Loss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    (
        "Transformer::forward",
        "TRAIN-embedding-lost TRAIN-backward-step-runs-twice",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ],
    ),
    (
        "Transformer::forward(use_bias)",
        "TRAIN-use-bias-attention-lost TRAIN-embedding-lost TRAIN-backward-step-runs-twice",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
        ],
    ),
    (
        "Transformer::forward_hidden",
        "TRAIN-embedding-lost TRAIN-backward-step-runs-twice",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ],
    ),
    (
        "Transformer::forward_last",
        "TRAIN-forward-last-lost TRAIN-embedding-lost",
        &[
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.norm.weight",
        ],
    ),
    ("WeightedLoss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    ("fake_quantize (8 bit, straight-through)", "TRAIN-fake-quantize-no-ste", &["x"]),
    ("finetune::bce_with_logits_loss", "TRAIN-heads-pooling-lost", &["logits"]),
    ("finetune::cross_entropy_loss", "TRAIN-heads-pooling-lost", &["logits"]),
    ("0.1 * MSELoss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    ("MSELoss + 0.01 * L1Loss", "TRAIN-loss-ignores-incoming-gradient", &["pred"]),
    (
        "TransformerBlock::forward",
        "TRAIN-backward-step-runs-twice",
        &["input_norm", "post_norm", "w_q", "x"],
    ),
    (
        "Qwen4RealQsaBlock::forward_train_full",
        "TRAIN-backward-step-runs-twice",
        &["attn_norm", "ffn_norm", "q_gate", "w_o", "w_v", "x"],
    ),
];

type Op = Box<dyn Fn(&[Tensor]) -> Tensor>;

struct Row {
    name: String,
    covers: &'static [&'static str],
    inputs: Vec<(String, Vec<f32>)>,
    f: Op,
}

fn data(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v =
                0.6 * (0.73 * i as f32 + seed).sin() + 0.25 * (2.1 * i as f32 + 3.0 * seed).cos();
            // keep clear of the kinks of relu / abs
            if v.abs() < 0.08 {
                v + 0.17
            } else {
                v
            }
        })
        .collect()
}

fn weights(n: usize) -> Vec<f32> {
    (0..n).map(|i| (1.7 * i as f32 + 0.3).sin() + 0.2 * (5.1 * i as f32).cos()).collect()
}

fn row(
    name: &str,
    covers: &'static [&'static str],
    inputs: Vec<(&str, Vec<f32>)>,
    f: impl Fn(&[Tensor]) -> Tensor + 'static,
) -> Row {
    let inputs = inputs.into_iter().map(|(n, v)| (n.to_string(), v)).collect();
    Row { name: name.into(), covers, inputs, f: Box::new(f) }
}

fn tensors(inputs: &[(String, Vec<f32>)]) -> Vec<Tensor> {
    inputs.iter().map(|(_, v)| Tensor::from_vec(v.clone(), true)).collect()
}

/// Returns, per input, `None` when right and `Some(description)` when wrong or lost.
fn check(r: &Row, twice: bool) -> Vec<(String, Option<String>)> {
    let run = |t: &[Tensor]| -> Tensor {
        if twice {
            add(&(r.f)(t), &(r.f)(t))
        } else {
            (r.f)(t)
        }
    };
    let loss = |inp: &[(String, Vec<f32>)]| -> f64 {
        let out = run(&tensors(inp));
        let w = weights(out.len());
        out.data().iter().zip(&w).map(|(&o, &w)| f64::from(o) * f64::from(w)).sum()
    };
    let t = tensors(&r.inputs);
    let mut out = run(&t);
    let w = Array1::from(weights(out.len()));
    backward(&mut out, Some(w));
    let mut res = Vec::new();
    for (i, (name, vals)) in r.inputs.iter().enumerate() {
        let h = 1e-2_f32;
        let num: Vec<f32> = (0..vals.len())
            .map(|j| {
                let mut p = r.inputs.clone();
                p[i].1[j] = vals[j] + h;
                let lp = loss(&p);
                p[i].1[j] = vals[j] - h;
                let lm = loss(&p);
                ((lp - lm) / f64::from(2.0 * h)) as f32
            })
            .collect();
        let big = num.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let verdict = match t[i].grad() {
            None if big < 1e-3 => None,
            None => Some(format!("LOST (no gradient; finite difference max |g| = {big:.4})")),
            Some(g) if g.len() != num.len() => Some(format!("WRONG length {}", g.len())),
            Some(g) => {
                let scale = g.iter().fold(big, |m, v| m.max(v.abs())).max(5e-2);
                let (j, e) =
                    g.iter().zip(&num).map(|(a, n)| (a - n).abs()).enumerate().fold(
                        (0, 0.0_f32),
                        |m, (j, e)| if e > m.1 || e.is_nan() { (j, e) } else { m },
                    );
                (!(e / scale <= 3e-2)).then(|| {
                    format!("WRONG [{j}] library {:.5} finite difference {:.5}", g[j], num[j])
                })
            }
        };
        res.push((name.clone(), verdict));
    }
    res
}

fn table() -> Vec<Row> {
    let mut rows = Vec::new();
    op_rows::rows(&mut rows);
    attention_rows::rows(&mut rows);
    block_rows::rows(&mut rows);
    head_rows::rows(&mut rows);
    qwen4_rows::rows(&mut rows);
    #[cfg(feature = "realizar")]
    realizar_rows::rows(&mut rows);
    rows
}

/// The checker must be able to fail: a deliberately wrong backward step.
struct Wrong {
    a: Tensor,
    g: std::rc::Rc<std::cell::RefCell<Option<Array1<f32>>>>,
}
impl BackwardOp for Wrong {
    fn backward(&self) {
        if let Some(g) = self.g.borrow().as_ref() {
            // true derivative of 2x is 2; this says 3
            self.a.accumulate_grad(g * 3.0);
        }
    }
}

#[test]
fn the_checker_can_fail() {
    let wrong = row("planted wrong", &[], vec![("a", data(5, 1.0))], |t| {
        let mut out = Tensor::new(t[0].data() * 2.0, true);
        let op = Wrong { a: t[0].clone(), g: out.grad_cell() };
        out.set_backward_op(std::rc::Rc::new(op));
        out
    });
    let got = check(&wrong, false);
    println!("planted wrong: {got:?}");
    assert!(got[0].1.as_deref().is_some_and(|s| s.starts_with("WRONG")));
    let lost = row("planted lost", &[], vec![("a", data(5, 1.0))], |t| {
        Tensor::new(t[0].data() * 2.0, true)
    });
    let got = check(&lost, false);
    println!("planted lost: {got:?}");
    assert!(got[0].1.as_deref().is_some_and(|s| s.starts_with("LOST")));
}

/// Rows that are wrong today, with the inputs that are wrong.
fn run_table() -> BTreeMap<String, Vec<String>> {
    let mut bad = BTreeMap::new();
    for r in table() {
        let mut failed = Vec::new();
        for twice in [false, true] {
            match catch_unwind(AssertUnwindSafe(|| check(&r, twice))) {
                Ok(res) => {
                    for (n, v) in res {
                        if let Some(v) = v {
                            println!("{} (twice: {twice}) {n}: {v}", r.name);
                            failed.push(n);
                        }
                    }
                }
                Err(_) => failed.push("PANIC".into()),
            }
        }
        failed.sort();
        failed.dedup();
        if !failed.is_empty() {
            bad.insert(r.name.clone(), failed);
        }
    }
    bad
}

#[test]
fn every_operation_has_a_right_gradient() {
    let known: Vec<_> = KNOWN_BAD
        .iter()
        .filter(|k| {
            cfg!(feature = "realizar")
                || !["Qwen4FrozenMoe", "Qwen4Real"].iter().any(|p| k.0.starts_with(p))
        })
        .copied()
        .collect();
    let diff = gradient_scan::differences(&run_table(), &known);
    assert!(diff.is_empty(), "{diff:#?}");
}

#[test]
fn the_list_can_only_shrink() {
    for (got, want) in gradient_scan::planted_list().iter().zip(gradient_scan::PLANTED_LIST) {
        assert!(got.starts_with(want), "{got}");
    }
    assert_eq!(gradient_scan::planted_list().len(), 2);
}

/// Public functions that return a `Tensor` and need no row, each with the reason.
const EXEMPT: &[(&str, &str)] = &[
    ("fn autograd/checkpoint.rs::CheckpointedSegment::output", "accessor"),
    ("fn quant/fake_quantize/ops.rs::ste_backward", "is itself a gradient"),
    ("fn quant/fake_quantize/quantize.rs::FakeQuantize::backward", "is itself a gradient"),
    ("fn quant/fake_quantize/quantize.rs::FakeQuantize::backward_clamped", "is itself a gradient"),
    ("fn transformer/ple.rs::FrozenNgramTable::lookup", "frozen table, no differentiable input"),
    ("fn transformer/qwen4_real_qsa_load.rs::split_q_and_gate", "loader"),
    (
        "fn transformer/wgpu_block.rs::WgpuForwardPass::forward_hidden",
        "needs a GPU: no row can run here",
    ),
    (
        "fn transformer/wgpu_block.rs::WgpuForwardPass::forward_hidden_batch",
        "needs a GPU: no row can run here",
    ),
    (
        "fn transformer/weights/mod.rs::load_safetensors_weights",
        "a loader: it reads stored weights",
    ),
    (
        "fn train/transformer_trainer/trainer.rs::TransformerTrainer::forward_single",
        "Transformer::forward + CausalLMLoss, both in the table",
    ),
];

/// Kinds of scan key that this table answers for (trainers have their own).
fn found_here() -> BTreeSet<String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    gradient_scan::scan(&root)
        .into_iter()
        .filter(|f| !f.starts_with("trainer "))
        .filter(|f| {
            cfg!(feature = "realizar")
                || !["qwen4_moe", "qwen4_real", "qwen4_qsa"].iter().any(|p| f.contains(p))
        })
        .collect()
}

#[test]
fn every_operation_layer_and_loss_has_a_row() {
    let found = found_here();
    assert!(found.len() > 60, "the scan found only {}", found.len());
    let covered: BTreeSet<String> = table()
        .iter()
        .flat_map(|r| r.covers.iter())
        .map(|c| if c.contains(".rs::") { format!("fn {c}") } else { (*c).to_string() })
        .collect();
    let exempt: Vec<_> = EXEMPT
        .iter()
        .filter(|e| cfg!(feature = "realizar") || !e.0.contains("qwen4_real"))
        .copied()
        .collect();
    let gaps = gradient_scan::gaps(&found, &covered, &exempt, "every_op_has_a_right_gradient");
    assert!(gaps.is_empty(), "{gaps:#?}");
}

#[test]
fn a_new_name_without_a_row_fails() {
    let got = gradient_scan::planted();
    for (got, want) in got.iter().zip(gradient_scan::PLANTED) {
        assert!(got.starts_with(want), "{got}");
    }
    assert_eq!(got.len(), gradient_scan::PLANTED.len(), "{got:#?}");
}
