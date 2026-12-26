//! A softmax over a long row must divide by the sum of its exponentials, not by an `f32` running sum
//! that drifts by one rounding per element.

#[cfg(feature = "hub")]
use crate::hf_pipeline::distillation::utils;
use crate::train::{CausalLMLoss, CrossEntropyLoss, LossFn};
use crate::Tensor;
use ndarray::Array1;

/// One high logit before many low ones, a flat row, and a row without order.
fn long_rows() -> Vec<Vec<f32>> {
    let mut peak = vec![0.0f32; 4096];
    peak[0] = 6.0;
    let mut state = 3u64;
    let mixed = (0..150_000)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(11);
            (state >> 40) as f32 / (1u64 << 24) as f32 * 5.0
        })
        .collect();
    vec![peak, vec![0.1; 30_000], mixed]
}

/// The weights add up, in `f64`, to 1 within `2^-22`, and the losses match an `f64` reference.
#[test]
fn softmax_of_a_long_row_sums_to_one() {
    let mut bad = Vec::new();
    for (i, row) in long_rows().into_iter().enumerate() {
        let lse = row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln();
        let logits = Array1::from(row.clone());
        let mut probs = vec![("CrossEntropyLoss::softmax", CrossEntropyLoss::softmax(&logits))];
        #[cfg(feature = "hub")]
        probs.push(("distillation softmax", utils::softmax(&logits)));
        for (name, probs) in probs {
            let sum: f64 = probs.iter().map(|&p| f64::from(p)).sum();
            if (sum - 1.0).abs() > f64::from(2.0f32.powi(-22)) {
                bad.push(format!("{name}, row {i}: {sum}"));
            }
        }
        let want = lse - f64::from(row[0]);
        let causal = CausalLMLoss::new(row.len())
            .forward(&Tensor::from_vec(row, true), &Tensor::from_vec(vec![0.0], false));
        let mut losses = vec![("CausalLMLoss", causal.data()[0])];
        #[cfg(feature = "hub")]
        losses.push(("distillation log_softmax", -utils::log_softmax(&logits)[0]));
        for (name, got) in losses {
            if (f64::from(got) - want).abs() > 2e-6 {
                bad.push(format!("{name}, row {i}: {got} against {want}"));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
