//! Gradients of the dropout variants against central finite differences. Each
//! call builds a layer from the same seed, so every pass sees one mask.

use super::*;
use crate::nn::functional::functional_tests_backward::check;

fn values() -> Vec<f32> {
    (0..24).map(|i| (i as f32 * 0.7).sin() * 2.0).collect()
}

#[test]
fn falsify_db_dropout2d_backward() {
    check(&values(), &[2, 3, 4], |x| {
        Dropout2d::with_seed(0.5, 7).forward(x)
    });
}

#[test]
fn falsify_db_alpha_dropout_backward() {
    check(&values(), &[4, 6], |x| {
        AlphaDropout::with_seed(0.5, 7).forward(x)
    });
}

#[test]
fn falsify_db_drop_block_backward() {
    let block = |x: &Tensor| DropBlock::with_seed(2, 0.3, 7).forward(x);
    check(&values(), &[2, 1, 3, 4], block);
    // Input that is not 4D takes the elementwise path.
    check(&values(), &[4, 6], block);
}

#[test]
fn falsify_db_drop_connect_backward() {
    check(&values(), &[4, 6], |x| {
        DropConnect::with_seed(0.5, 7).forward(x)
    });
    check(&values(), &[4, 6], |w| {
        DropConnect::with_seed(0.5, 7).apply_to_weights(w)
    });
}
