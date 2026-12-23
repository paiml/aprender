use super::softmax;
use crate::autograd::Tensor;
use crate::nn::transformer::{generate_causal_mask, MultiHeadAttention};

/// The library's own causal mask (-inf) must pass the library's own softmax.
#[test]
fn softmax_accepts_masked_positions_and_gives_them_zero() {
    let scores = Tensor::from_slice(&[0.0, f32::NEG_INFINITY, 1.0, 1.0]).view(&[2, 2]);
    let out = softmax(&scores, -1);
    assert_eq!(out.data(), &[1.0, 0.0, 0.5, 0.5]);
    // Same for the slice form, as used on filtered logits.
    let out = super::softmax_1d(&[2.0, f32::NEG_INFINITY, 2.0]);
    assert_eq!(out, [0.5, 0.0, 0.5]);
}

#[test]
fn attention_with_causal_mask_ignores_later_tokens() {
    let attn = MultiHeadAttention::new(4, 2);
    let mask = generate_causal_mask(3);
    let mut data: Vec<f32> = (0..12).map(|i| i as f32 / 10.0).collect();
    let first = |d: &[f32]| {
        let x = Tensor::new(d, &[1, 3, 4]);
        attn.forward_self(&x, Some(&mask)).0.data()[..4].to_vec()
    };
    let before = first(&data);
    data[8] += 5.0;
    assert_eq!(before, first(&data));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "Contract softmax")]
fn softmax_still_refuses_a_row_with_every_position_masked() {
    let _ = softmax(&Tensor::from_slice(&[f32::NEG_INFINITY; 2]), -1);
}

/// From 32 values on the slice kernel leaves about 4e-40 where f32::MIN
/// went in; a masked position must be exactly 0.
#[test]
fn softmax_1d_gives_exactly_zero_to_masked_positions_of_any_length() {
    for n in [3, 8, 31, 32, 33, 64, 1000] {
        let mut logits = vec![1.0_f32; n];
        logits[0] = f32::NEG_INFINITY;
        logits[n / 2] = f32::NEG_INFINITY;
        let out = super::softmax_1d(&logits);
        assert_eq!((out[0], out[n / 2]), (0.0, 0.0), "n = {n}");
        assert!((out.iter().sum::<f32>() - 1.0).abs() < 1e-5, "n = {n}");
    }
}

/// f32::MIN stands in for -inf, so a row with nothing above it is fully
/// masked too: refused, not split evenly with the masked positions.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "Contract softmax")]
fn softmax_refuses_a_row_with_nothing_above_f32_min() {
    let _ = softmax(&Tensor::from_slice(&[f32::MIN, f32::NEG_INFINITY]), -1);
}
