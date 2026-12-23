//! Transformer gradients (tied embeddings, last position) against central differences.

use super::{Transformer, TransformerConfig};
use crate::Tensor;

fn ts_tiny_decoder_config() -> TransformerConfig {
    let mut c = TransformerConfig::tiny();
    c.hidden_size = 4;
    c.num_attention_heads = 2;
    c.num_kv_heads = 1;
    c.intermediate_size = 6;
    c.num_hidden_layers = 1;
    c.vocab_size = 5;
    c.max_position_embeddings = 8;
    c.rope_theta = 100.0;
    c.use_bias = false;
    c.architecture = crate::transformer::config::ModelArchitecture::Decoder;
    c.rms_norm_eps = 1e-5;
    c
}

fn ts_det_data(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v =
                0.6 * (0.73 * i as f32 + seed).sin() + 0.25 * (2.1 * i as f32 + 3.0 * seed).cos();
            if v.abs() < 0.08 {
                v + 0.17
            } else {
                v
            }
        })
        .collect()
}

fn ts_det_weights(n: usize) -> Vec<f32> {
    (0..n).map(|i| (1.7 * i as f32 + 0.3).sin() + 0.2 * (5.1 * i as f32).cos()).collect()
}

fn ts_build_seeded_transformer(
    c: &TransformerConfig,
    param_vals: &[(String, Vec<f32>)],
    requires_grad: bool,
) -> Transformer {
    let mut m = Transformer::new(c);
    for (name, vals) in param_vals {
        let ok = m.set_named_parameter(name, Tensor::from_vec(vals.clone(), requires_grad));
        assert!(ok, "parameter '{name}' must exist on Transformer");
    }
    m
}

/// TRAIN-embedding-lost: `Transformer::forward` (with tied embeddings) and
/// `Transformer::forward_hidden` must produce exact `embed_tokens.weight` gradients
/// matching central finite difference, including repeated tokens.
#[test]
fn ts_transformer_tied_embedding_grad_matches_finite_difference() {
    let c = ts_tiny_decoder_config();
    let tokens = [1_u32, 3, 1];
    let template = Transformer::new(&c);
    let param_vals: Vec<(String, Vec<f32>)> = template
        .named_parameters()
        .into_iter()
        .enumerate()
        .map(|(i, (n, p))| (n, ts_det_data(p.len(), 0.9 * i as f32 + 0.2)))
        .collect();
    let emb_idx = param_vals
        .iter()
        .position(|(n, _)| n == "model.embed_tokens.weight")
        .expect("model.embed_tokens.weight must be in named_parameters");

    for (mode, hidden_only) in [("forward", false), ("forward_hidden", true)] {
        let m = ts_build_seeded_transformer(&c, &param_vals, true);
        assert!(m.lm_head.is_none(), "precondition: default Transformer uses tied embeddings");
        let mut out = if hidden_only { m.forward_hidden(&tokens) } else { m.forward(&tokens) };
        let go = ts_det_weights(out.len());
        crate::autograd::backward(&mut out, Some(ndarray::Array1::from(go.clone())));

        let Some(grad) = m.embed_tokens.weight.grad() else {
            panic!("TRAIN-embedding-lost ({mode}): embed_tokens.weight received no gradient");
        };
        assert_eq!(grad.len(), param_vals[emb_idx].1.len(), "embed grad length mismatch");

        let eval_loss = |pv: &[(String, Vec<f32>)]| -> f64 {
            let m_eval = ts_build_seeded_transformer(&c, pv, false);
            let y =
                if hidden_only { m_eval.forward_hidden(&tokens) } else { m_eval.forward(&tokens) };
            y.data().iter().zip(&go).map(|(&o, &g)| f64::from(o) * f64::from(g)).sum()
        };

        let h = 1e-2_f32;
        let mut max_fd = 0.0_f32;
        let mut max_abs_grad = 0.0_f32;
        let mut worst_j = 0_usize;
        let mut worst_err = 0.0_f32;
        let mut worst_fd = 0.0_f32;
        for j in 0..param_vals[emb_idx].1.len() {
            let mut pv_hi = param_vals.clone();
            let mut pv_lo = param_vals.clone();
            pv_hi[emb_idx].1[j] += h;
            pv_lo[emb_idx].1[j] -= h;
            let fd = ((eval_loss(&pv_hi) - eval_loss(&pv_lo)) / f64::from(2.0 * h)) as f32;
            max_fd = max_fd.max(fd.abs());
            max_abs_grad = max_abs_grad.max(grad[j].abs());
            let err = (grad[j] - fd).abs();
            if err > worst_err || err.is_nan() {
                worst_err = err;
                worst_j = j;
                worst_fd = fd;
            }
        }
        let scale = max_abs_grad.max(max_fd).max(5e-2);
        assert!(max_fd > 0.1, "precondition ({mode}): finite difference must be non-trivial");
        assert!(
            worst_err / scale <= 3e-2,
            "TRAIN-embedding-lost ({mode}): embed_tokens.weight[{worst_j}] grad={} != fd={worst_fd} \
             (err={worst_err}, scale={scale})",
            grad[worst_j]
        );
    }
}

/// TRAIN-forward-last-lost: `Transformer::forward_last` must propagate exact gradients
/// matching central finite difference to downstream and layer parameters.
#[test]
fn ts_transformer_forward_last_grad_matches_finite_difference() {
    let c = ts_tiny_decoder_config();
    let tokens = [1_u32, 3, 1];
    let template = Transformer::new(&c);
    let param_vals: Vec<(String, Vec<f32>)> = template
        .named_parameters()
        .into_iter()
        .enumerate()
        .map(|(i, (n, p))| (n, ts_det_data(p.len(), 0.9 * i as f32 + 0.2)))
        .collect();

    let m = ts_build_seeded_transformer(&c, &param_vals, true);
    let mut out = m.forward_last(&tokens);
    assert_eq!(out.len(), c.vocab_size, "forward_last must return vocab_size logits");
    let go = ts_det_weights(out.len());
    crate::autograd::backward(&mut out, Some(ndarray::Array1::from(go.clone())));

    let eval_loss = |pv: &[(String, Vec<f32>)]| -> f64 {
        let m_eval = ts_build_seeded_transformer(&c, pv, false);
        let y = m_eval.forward_last(&tokens);
        y.data().iter().zip(&go).map(|(&o, &g)| f64::from(o) * f64::from(g)).sum()
    };

    let h = 1e-2_f32;
    let named = m.named_parameters();
    let mut checked_params = 0_usize;
    for (p_idx, (name, tensor)) in named.iter().enumerate() {
        if name == "model.embed_tokens.weight" {
            continue;
        }
        checked_params += 1;
        let Some(grad) = tensor.grad() else {
            panic!(
                "TRAIN-forward-last-lost: parameter '{name}' received no gradient from forward_last"
            );
        };
        assert_eq!(grad.len(), param_vals[p_idx].1.len(), "grad length mismatch for '{name}'");

        let mut max_fd = 0.0_f32;
        let mut max_abs_grad = 0.0_f32;
        let mut worst_j = 0_usize;
        let mut worst_err = 0.0_f32;
        let mut worst_fd = 0.0_f32;
        for j in 0..param_vals[p_idx].1.len() {
            let mut pv_hi = param_vals.clone();
            let mut pv_lo = param_vals.clone();
            pv_hi[p_idx].1[j] += h;
            pv_lo[p_idx].1[j] -= h;
            let fd = ((eval_loss(&pv_hi) - eval_loss(&pv_lo)) / f64::from(2.0 * h)) as f32;
            max_fd = max_fd.max(fd.abs());
            max_abs_grad = max_abs_grad.max(grad[j].abs());
            let err = (grad[j] - fd).abs();
            if err > worst_err || err.is_nan() {
                worst_err = err;
                worst_j = j;
                worst_fd = fd;
            }
        }
        let scale = max_abs_grad.max(max_fd).max(5e-2);
        assert!(
            worst_err / scale <= 3e-2,
            "TRAIN-forward-last-lost: '{name}'[{worst_j}] grad={} != fd={worst_fd} \
             (err={worst_err}, scale={scale})",
            grad[worst_j]
        );
    }
    assert!(checked_params >= 10, "expected to check norm and layer parameters");
}
