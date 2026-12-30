//! Gradients of the convolution layers against central finite differences,
//! with a weighted loss.

use super::*;
use crate::autograd::{clear_graph, get_grad, no_grad};

/// Uneven, repeatable values.
fn wave(n: usize, phase: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 1.3 + phase).cos()).collect()
}

fn loss<M: Module>(layer: &M, x: &Tensor) -> f32 {
    let y = no_grad(|| layer.forward(x));
    let c = wave(y.data().len(), 0.4);
    y.data().iter().zip(c).map(|(y, c)| y * c).sum()
}

/// Checks the gradient of the input and of every parameter of `layer`.
pub(crate) fn check<M: Module>(layer: &mut M, shape: &[usize]) {
    clear_graph();
    let data = wave(shape.iter().product(), 0.9);
    let x = Tensor::new(&data, shape).requires_grad();
    assert!(!no_grad(|| layer.forward(&x)).requires_grad_enabled());
    let y = layer.forward(&x);
    let c = Tensor::new(&wave(y.data().len(), 0.4), y.shape());
    y.mul(&c).sum().backward();
    let mut ids = vec![x.id()];
    ids.extend(layer.parameters().iter().map(|p| p.id()));
    let grads: Vec<Tensor> = ids
        .iter()
        .map(|&id| get_grad(id).expect("the gradient stopped"))
        .collect();
    assert_eq!(grads[0].shape(), shape);
    for (p, grad) in grads.iter().enumerate() {
        for i in 0..grad.data().len() {
            // `p == 0` is the input, `p - 1` a parameter.
            let mut at = |eps: f32| {
                let mut v = data.clone();
                if p == 0 {
                    v[i] += eps;
                    return loss(layer, &Tensor::new(&v, shape));
                }
                layer.parameters_mut()[p - 1].data_mut()[i] += eps;
                let out = loss(layer, &Tensor::new(&v, shape));
                layer.parameters_mut()[p - 1].data_mut()[i] -= eps;
                out
            };
            let fd = (at(1e-2) - at(-1e-2)) / 2e-2;
            let got = grad.data()[i];
            assert!((got - fd).abs() < 2e-3, "d{p}[{i}] {got} fd={fd}");
        }
    }
}

#[test]
fn falsify_cv_backward_conv1d_both_paths() {
    for (im2col, bias) in [(true, true), (true, false), (false, true), (false, false)] {
        // Length 5 with stride 2 and padding 1 reaches both padded ends.
        let mut conv = Conv1d::with_options(2, 3, 3, 2, 1, bias);
        conv.use_im2col = im2col;
        check(&mut conv, &[2, 2, 5]);
    }
}

#[test]
fn falsify_cv_backward_conv2d_both_paths() {
    for (im2col, bias) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut conv = Conv2d::with_options(2, 3, (3, 2), (2, 2), (1, 1), bias);
        conv.use_im2col = im2col;
        check(&mut conv, &[2, 2, 4, 4]);
    }
}

#[test]
fn falsify_cv_backward_channels_last() {
    let mut nlc = Conv1d::with_layout(2, 3, 3, 2, 1, true, ConvLayout::NLC);
    check(&mut nlc, &[2, 5, 2]);
    let layout = ConvLayout::NHWC;
    let mut nhwc = Conv2d::with_layout(2, 3, (3, 2), (2, 2), (1, 1), true, layout);
    check(&mut nhwc, &[2, 4, 4, 2]);
}

#[test]
fn falsify_cv_backward_constant_input() {
    clear_graph();
    let conv = Conv2d::new(2, 3, 2);
    let x = Tensor::new(&wave(36, 0.9), &[2, 2, 3, 3]);
    conv.forward(&x).sum().backward();
    for p in conv.parameters() {
        assert!(get_grad(p.id()).is_some(), "the weights must learn");
    }
    assert!(get_grad(x.id()).is_none());
}
