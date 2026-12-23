//! Gradients of the norms without weights, and of `BatchNorm1d` in eval mode,
//! against central finite differences with a weighted loss over two rows.

use super::*;
use crate::autograd::no_grad;
use crate::nn::functional::functional_tests_backward::check;

const X: [f32; 12] = [
    -2.5, -1.3, 0.4, 1.1, 0.2, 1.7, 0.9, -0.8, 2.1, -1.6, 0.5, -0.3,
];
const GAMMA: [f32; 3] = [0.7, -1.4, 2.0];
const BETA: [f32; 3] = [0.5, -0.5, 0.1];

#[test]
fn falsify_nb_norms_without_affine_backward() {
    let layer = LayerNorm::without_affine(&[3]);
    check(&X[..6], &[2, 3], |x| layer.forward(x));
    let rms = RMSNorm::without_affine(&[3]);
    check(&X[..6], &[2, 3], |x| rms.forward(x));
    let group = GroupNorm::without_affine(1, 2);
    check(&X, &[2, 2, 3], |x| group.forward(x));
    let instance = InstanceNorm::without_affine(2);
    check(&X, &[2, 2, 3], |x| instance.forward(x));
}

/// An eval-mode layer with running statistics taken from one batch.
fn frozen(weight: &Tensor, bias: &Tensor) -> BatchNorm1d {
    let mut norm = BatchNorm1d::new(3).with_momentum(1.0);
    let _ = no_grad(|| norm.forward(&Tensor::new(&X[6..], &[2, 3])));
    norm.eval();
    norm.set_weight(weight.clone());
    norm.set_bias(bias.clone());
    norm
}

#[test]
fn falsify_nb_batchnorm1d_eval_backward() {
    let (gamma, beta) = (Tensor::new(&GAMMA, &[3]), Tensor::new(&BETA, &[3]));
    for (data, shape) in [(&X[..6], &[2, 3][..]), (&X[..], &[2, 3, 2][..])] {
        let x = Tensor::new(data, shape);
        check(data, shape, |x| frozen(&gamma, &beta).forward(x));
        check(&GAMMA, &[3], |w| frozen(w, &beta).forward(&x));
        check(&BETA, &[3], |b| frozen(&gamma, b).forward(&x));
    }
}
