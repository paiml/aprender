//! Gradients of the transformer layers against central finite differences, with a
//! weighted loss.

use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad, Tensor};
use crate::nn::Module;

/// sum(c * y) for uneven weights `c`.
fn weighted(y: &Tensor) -> Tensor {
    let c: Vec<f32> = (0..y.data().len())
        .map(|i| (i as f32 * 1.3 + 0.4).cos())
        .collect();
    y.mul(&Tensor::new(&c, y.shape())).sum()
}

/// Values that are all different and of mixed sign.
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| 0.7 * (i as f32 * 1.7 + seed).sin())
        .collect()
}

fn assert_fd(grad: &[f32], data: &[f32], what: &str, mut loss: impl FnMut(&[f32]) -> f32) {
    assert_eq!(grad.len(), data.len());
    for i in 0..data.len() {
        let (mut hi, mut lo) = (data.to_vec(), data.to_vec());
        hi[i] += 1e-2;
        lo[i] -= 1e-2;
        let fd = (loss(&hi) - loss(&lo)) / 2e-2;
        let close = (grad[i] - fd).abs() < 3e-3 * fd.abs().max(1.0);
        assert!(close, "{what}[{i}] analytic={} fd={fd}", grad[i]);
    }
}

/// Checks the gradient of `f` at `data`; a constant input must give a constant output.
fn check(data: &[f32], shape: &[usize], f: impl Fn(&Tensor) -> Tensor) {
    clear_graph();
    let plain = f(&Tensor::new(data, shape));
    assert!(!plain.requires_grad_enabled());
    let x = Tensor::new(data, shape).requires_grad();
    let y = f(&x);
    assert_eq!(y.data(), plain.data(), "forward values");
    weighted(&y).backward();
    let grad = get_grad(x.id()).expect("the gradient stopped");
    assert_eq!(grad.shape(), shape);
    assert_fd(grad.data(), data, "x", |v| {
        weighted(&f(&Tensor::new(v, shape))).item()
    });
}

fn set_param<M: Module>(layer: &mut M, k: usize, data: &[f32]) {
    let p = layer.parameters_mut().swap_remove(k);
    *p = Tensor::new(data, p.shape()).requires_grad();
}

/// Checks the input and every parameter of `layer`.
fn check_layer<M: Module>(layer: &mut M, shape: &[usize]) {
    let sizes: Vec<usize> = layer.parameters().iter().map(|p| p.numel()).collect();
    for (k, &n) in sizes.iter().enumerate() {
        set_param(layer, k, &values(n, k as f32));
    }
    let data = values(shape.iter().product(), 9.0);
    let x = Tensor::new(&data, shape).requires_grad();
    let loss =
        |layer: &M, v: &[f32]| no_grad(|| weighted(&layer.forward(&Tensor::new(v, shape))).item());
    clear_graph();
    weighted(&layer.forward(&x)).backward();
    let x_grad = get_grad(x.id()).expect("the input gradient stopped");
    let grads: Vec<Tensor> = layer
        .parameters()
        .iter()
        .map(|p| get_grad(p.id()).expect("a parameter gradient stopped"))
        .collect();
    assert_fd(x_grad.data(), &data, "input", |v| loss(layer, v));
    for (k, grad) in grads.iter().enumerate() {
        let weights = layer.parameters()[k].data().to_vec();
        assert_fd(grad.data(), &weights, &format!("param{k}"), |v| {
            set_param(layer, k, v);
            loss(layer, &data)
        });
        set_param(layer, k, &weights);
    }
}

#[test]
fn falsify_fg_repeat_kv_heads_backward() {
    let x = values(16, 0.0);
    check(&x, &[2, 2, 2, 2], |x| repeat_kv_heads(x, 3));
}

#[test]
fn falsify_fg_grouped_query_attention_backward() {
    // Two key/value heads for four query heads.
    check_layer(&mut GroupedQueryAttention::new(8, 4, 2), &[2, 3, 8]);
}

#[test]
fn falsify_fg_positional_encoding_backward() {
    let mut pe = PositionalEncoding::new(4, 8);
    pe.eval(); // no dropout
    check(&values(24, 1.0), &[2, 3, 4], |x| pe.forward(x));
}

#[test]
fn falsify_fg_rotary_position_embedding_backward() {
    let rope = RotaryPositionEmbedding::new(4, 8);
    // [batch, seq, heads, head_dim], at positions with gaps between them.
    check(&values(48, 2.0), &[2, 3, 2, 4], |x| {
        rope.apply(x, &[1, 3, 7])
    });
}

#[test]
fn falsify_fg_alibi_backward() {
    let alibi = ALiBi::new(2);
    check(&values(36, 3.0), &[2, 2, 3, 3], |x| alibi.apply(x));
}

#[test]
fn falsify_fg_repeat_kv_heads_empty_sequence() {
    clear_graph();
    let x = Tensor::new(&[], &[1, 2, 0, 3]).requires_grad();
    let y = repeat_kv_heads(&x, 2);
    y.backward_with_grad(Tensor::new(&[], y.shape()));
    if let Some(grad) = get_grad(x.id()) {
        assert_eq!(grad.shape(), x.shape());
    }
}

#[test]
fn falsify_fg_rotary_position_embedding_empty_heads() {
    clear_graph();
    let x = Tensor::new(&[], &[1, 2, 0, 4]).requires_grad();
    let y = RotaryPositionEmbedding::new(4, 8).apply(&x, &[0, 1]);
    y.backward_with_grad(Tensor::new(&[], y.shape()));
    if let Some(grad) = get_grad(x.id()) {
        assert_eq!(grad.shape(), x.shape());
    }
}

#[test]
fn falsify_fg_linear_attention_helpers_backward() {
    let (x, q, k) = (values(24, 4.0), values(24, 5.0), values(6, 6.0));
    let (x_shape, k_shape) = ([2, 2, 2, 3], [2, 1, 3]);
    check(&x, &x_shape, elu_feature_map);
    check(&x, &x_shape, sum_last_dim);
    let q = Tensor::new(&q, &[2, 1, 4, 3]);
    let k = Tensor::new(&k, &k_shape);
    check(q.data(), q.shape(), |q| matmul_with_broadcast(q, &k));
    check(k.data(), &k_shape, |k| matmul_with_broadcast(&q, k));
    // One normalizer per row; with eps 0.5 the middle two are clamped.
    let norm = [1.5, 0.2, -1.0, 2.5];
    let n = Tensor::new(&norm, &[2, 1, 2, 1]);
    let y = Tensor::new(&values(12, 7.0), &[2, 1, 2, 3]);
    check(y.data(), y.shape(), |y| divide_with_eps(y, &n, 0.5));
    check(&norm, n.shape(), |n| divide_with_eps(&y, n, 0.5));
}

#[test]
fn falsify_fg_linear_attention_backward() {
    check_layer(&mut LinearAttention::new(4, 2), &[2, 3, 4]);
}

#[test]
fn falsify_fg_linear_attention_helpers_empty_rows() {
    clear_graph();
    let q = Tensor::new(&[], &[1, 2, 3, 0]).requires_grad();
    let k = Tensor::new(&[], &[1, 2, 0]).requires_grad();
    let y = divide_with_eps(&q, &matmul_with_broadcast(&q, &k), 1e-6);
    y.backward_with_grad(Tensor::new(&[], y.shape()));
    if let Some(grad) = get_grad(q.id()) {
        assert_eq!(grad.shape(), q.shape());
    }
}
