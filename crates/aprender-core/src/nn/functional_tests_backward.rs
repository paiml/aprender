//! Gradients of the functional ops against central finite differences, with a
//! weighted loss. Each check also asks for a constant output from a constant input.

use super::*;

/// Checks d(sum(c * f(x)))/dx for uneven weights `c`.
pub(in crate::nn) fn check(data: &[f32], shape: &[usize], f: impl Fn(&Tensor) -> Tensor) {
    crate::autograd::clear_graph();
    let plain = f(&Tensor::new(data, shape));
    assert!(
        !plain.requires_grad_enabled(),
        "constant input, constant output"
    );
    let c: Vec<f32> = (0..plain.data().len())
        .map(|i| (i as f32 * 1.3 + 0.4).cos())
        .collect();
    let loss = |v: &[f32]| -> f32 {
        let y = f(&Tensor::new(v, shape));
        y.data().iter().zip(&c).map(|(y, c)| y * c).sum()
    };
    let x = Tensor::new(data, shape).requires_grad();
    let y = f(&x);
    y.mul(&Tensor::new(&c, y.shape())).sum().backward();
    let grad = crate::autograd::get_grad(x.id()).expect("the gradient stopped");
    assert_eq!(grad.shape(), shape);
    for i in 0..data.len() {
        let (mut hi, mut lo) = (data.to_vec(), data.to_vec());
        hi[i] += 1e-2;
        lo[i] -= 1e-2;
        let fd = (loss(&hi) - loss(&lo)) / 2e-2;
        let got = grad.data()[i];
        assert!((got - fd).abs() < 2e-3, "d[{i}] analytic={got} fd={fd}");
    }
}

const X: [f32; 6] = [-2.5, -1.3, -0.1, 0.1, 0.7, 1.7];
const G: [f32; 6] = [0.3, -0.8, 1.9, -2.0, 0.0, 0.6];

#[test]
fn falsify_fg_leaky_relu_backward() {
    check(&X, &[2, 3], |x| leaky_relu(x, 0.2));
}

#[test]
fn falsify_fg_silu_backward() {
    check(&X, &[2, 3], silu);
}

#[test]
fn falsify_fg_swiglu_backward() {
    check(&X, &[2, 3], |x| swiglu(x, &Tensor::new(&G, &[2, 3])));
    check(&G, &[2, 3], |g| swiglu(&Tensor::new(&X, &[2, 3]), g));
}

#[test]
fn falsify_fg_linear_bias_backward() {
    let weight = Tensor::new(&G, &[2, 3]);
    let bias = Tensor::new(&[0.5, -0.5], &[2]);
    check(&X, &[2, 3], |x| linear(x, &weight, Some(&bias)));
    let x = Tensor::new(&X, &[2, 3]);
    check(&[0.5, -0.5], &[2], |b| linear(&x, &weight, Some(b)));
    // A bias with a leading axis of one is accepted too.
    check(&[0.5, -0.5], &[1, 2], |b| linear(&x, &weight, Some(b)));
}

#[test]
fn falsify_fg_softmax_backward() {
    check(&X, &[2, 3], |x| softmax(x, -1));
    check(&X, &[1, 2, 3], |x| softmax(x, -1));
    // The tensor method shares the forward code and records its own step once.
    check(&X, &[2, 3], Tensor::softmax);
}

#[test]
fn falsify_fg_log_softmax_backward() {
    check(&X, &[2, 3], |x| log_softmax(x, -1));
    check(&X, &[1, 2, 3], |x| log_softmax(x, -1));
}
