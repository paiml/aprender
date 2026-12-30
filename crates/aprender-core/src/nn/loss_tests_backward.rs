//! Gradients of the elementwise losses against central finite differences,
//! with a weighted loss over two rows.

use super::*;
use crate::nn::functional::functional_tests_backward::check;

const P: [f32; 6] = [-2.5, -0.6, 0.3, 0.8, 1.7, -1.4];
const T: [f32; 6] = [0.2, -0.3, 0.9, -0.9, 1.5, 0.4];
const Y: [f32; 6] = [0.0, 1.0, 0.3, 0.7, 1.0, 0.0];
const MODES: [Reduction; 3] = [Reduction::None, Reduction::Mean, Reduction::Sum];

#[test]
fn falsify_lg_smooth_l1_backward() {
    let (p, t) = (Tensor::new(&P, &[2, 3]), Tensor::new(&T, &[2, 3]));
    // Differences fall on both sides of each beta, away from the kink.
    for beta in [0.0, 0.5, 1.0] {
        for reduction in MODES {
            let loss = SmoothL1Loss { beta, reduction };
            check(&P, &[2, 3], |p| loss.forward(p, &t));
            check(&T, &[2, 3], |t| loss.forward(&p, t));
        }
    }
}

#[test]
fn falsify_lg_smooth_l1_zero_beta_zero_difference() {
    crate::autograd::clear_graph();
    let p = Tensor::new(&P, &[2, 3]).requires_grad();
    let t = Tensor::new(&P, &[2, 3]);
    SmoothL1Loss::with_beta(0.0).forward(&p, &t).backward();
    let grad = crate::autograd::get_grad(p.id()).expect("the gradient stopped");
    assert_eq!(grad.data(), &[0.0; 6]);
}

#[test]
fn falsify_lg_bce_with_logits_backward() {
    let (x, y) = (Tensor::new(&P, &[2, 3]), Tensor::new(&Y, &[2, 3]));
    for pos_weight in [None, Some(3.0)] {
        for reduction in MODES {
            let loss = BCEWithLogitsLoss {
                reduction,
                pos_weight,
            };
            check(&P, &[2, 3], |x| loss.forward(x, &y));
            check(&Y, &[2, 3], |y| loss.forward(&x, y));
        }
    }
}

#[test]
fn falsify_lg_nll_backward() {
    // Only the target entry of each row has a gradient.
    let targets = Tensor::new(&[2.0, 0.0], &[2]);
    for reduction in MODES {
        let loss = NLLLoss { reduction };
        check(&P, &[2, 3], |x| loss.forward(x, &targets));
    }
}

#[test]
fn falsify_lg_cross_entropy_label_smoothing_backward() {
    let targets = Tensor::new(&[2.0, 0.0], &[2]);
    for label_smoothing in [0.0, 0.3] {
        for reduction in MODES {
            let loss = CrossEntropyLoss {
                reduction,
                label_smoothing,
            };
            check(&P, &[2, 3], |x| loss.forward(x, &targets));
        }
    }
}

#[test]
#[should_panic(expected = "Target class 3 out of bounds for 3 classes")]
fn falsify_lg_nll_target_out_of_range() {
    // One row too far in the first of two rows would read the second row.
    let targets = Tensor::new(&[3.0, 0.0], &[2]);
    let _ = NLLLoss::new().forward(&Tensor::new(&P, &[2, 3]), &targets);
}
