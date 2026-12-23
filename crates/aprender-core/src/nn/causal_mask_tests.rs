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
#[should_panic(expected = "Contract softmax")]
fn softmax_refuses_a_row_with_nothing_above_f32_min() {
    let _ = softmax(&Tensor::from_slice(&[f32::MIN, f32::NEG_INFINITY]), -1);
}

fn assert_panics_with(expected: &str, f: impl FnOnce()) {
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .expect_err("expected a panic for a fully masked row");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .expect("panic payload must be a string");
    assert!(
        msg.contains(expected),
        "expected panic containing {expected:?}, got: {msg}"
    );
}

/// Fully masked rows must be refused in release builds too (never returning
/// probability 1.0 at a masked position), while an unmasked `f32::MIN` row
/// next to a valid masked row stays accepted.
#[test]
fn softmax_1d_refuses_fully_masked_rows_in_all_builds() {
    assert_panics_with("Contract softmax", || {
        let _ = super::softmax_1d(&[f32::NEG_INFINITY]);
    });
    assert_panics_with("Contract softmax", || {
        let _ = super::softmax_1d(&[f32::NEG_INFINITY, f32::NEG_INFINITY]);
    });
    assert_panics_with("Contract softmax", || {
        let _ = super::softmax_1d(&[f32::MIN, f32::NEG_INFINITY]);
    });

    // An unmasked row at f32::MIN alongside a valid masked row is not masked.
    let mixed = Tensor::new(&[f32::MIN, f32::MIN, 1.0, f32::NEG_INFINITY], &[2, 2]);
    let out = softmax(&mixed, -1);
    assert_eq!(out.data(), &[0.5, 0.5, 1.0, 0.0]);
}

/// `log_softmax_1d` and `log_softmax` must accept `-inf` masked positions in
/// debug and release builds, returning `-inf` at masked positions and
/// `log(softmax)` at unmasked positions.
#[test]
fn log_softmax_1d_accepts_masked_positions_and_returns_neg_inf() {
    let out = super::log_softmax_1d(&[2.0, f32::NEG_INFINITY, 2.0]);
    let want = -(2.0_f32.ln());
    assert!((out[0] - want).abs() < 1e-6, "got {}", out[0]);
    assert_eq!(out[1], f32::NEG_INFINITY);
    assert!((out[2] - want).abs() < 1e-6, "got {}", out[2]);

    let single = super::log_softmax_1d(&[0.0, f32::NEG_INFINITY]);
    assert_eq!(single, [0.0, f32::NEG_INFINITY]);

    let scores = Tensor::new(&[0.0, f32::NEG_INFINITY, 2.0, 2.0], &[2, 2]);
    let tensor_out = super::log_softmax(&scores, -1);
    assert_eq!(tensor_out.data()[0], 0.0);
    assert_eq!(tensor_out.data()[1], f32::NEG_INFINITY);
    assert!((tensor_out.data()[2] - want).abs() < 1e-6);
    assert!((tensor_out.data()[3] - want).abs() < 1e-6);
}

/// Fully masked rows in `log_softmax_1d` and `log_softmax` are refused in both
/// debug and release builds.
#[test]
fn log_softmax_refuses_fully_masked_rows_in_all_builds() {
    assert_panics_with("Contract log_softmax", || {
        let _ = super::log_softmax_1d(&[f32::NEG_INFINITY]);
    });
    assert_panics_with("Contract log_softmax", || {
        let _ = super::log_softmax_1d(&[f32::NEG_INFINITY, f32::NEG_INFINITY]);
    });
    assert_panics_with("Contract log_softmax", || {
        let _ = super::log_softmax_1d(&[f32::MIN, f32::NEG_INFINITY]);
    });
    assert_panics_with("Contract log_softmax", || {
        let _ = super::log_softmax(&Tensor::from_slice(&[f32::NEG_INFINITY; 2]), -1);
    });
    assert_panics_with("Contract log_softmax", || {
        let _ = super::log_softmax(&Tensor::from_slice(&[f32::MIN, f32::NEG_INFINITY]), -1);
    });
}
