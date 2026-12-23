//! Temperature 0 and the repetition penalty do what they say.
use super::*;
use crate::autograd::Tensor;
/// Temperature 0 is the most likely token, ties to the lowest
/// index, and no NaN anywhere in the filtered logits.
#[test]
fn temperature_zero_is_argmax() {
    let cases: [(&[f32], usize); 3] = [
        (&[1.0, 5.0, 2.0, 0.0, 3.0], 1),
        (&[3.0, 3.0, 1.0], 0),
        (&[-5.0, -1.0, -3.0, -1.0, -9.0], 1),
    ];
    for (data, want) in cases {
        let logits = Tensor::new(data, &[data.len()]);
        let nucleus = NucleusSampler::new(0.9).with_temperature(0.0);
        let top_k = TopKSampler::new(3).with_temperature(0.0);
        assert_eq!(nucleus.sample(&logits), want, "nucleus on {data:?}");
        assert_eq!(top_k.sample(&logits), want, "top-k on {data:?}");
        assert_eq!(
            GreedyDecoder::new().decode(&logits),
            want,
            "greedy on {data:?}"
        );
        for filtered in [nucleus.filter(&logits), top_k.filter(&logits)] {
            assert!(
                filtered.data().iter().all(|x| !x.is_nan()),
                "NaN on {data:?}"
            );
        }
    }
}

/// The repetition penalty acts once per distinct token.
#[test]
fn repetition_penalty_once_per_token() {
    let logits = Tensor::new(&[4.0, -1.0, 2.0], &[3]);
    let out = apply_repetition_penalty(&logits, &[0, 1, 0, 1, 0, 7], 2.0);
    assert_eq!(out.data(), &[2.0, -2.0, 2.0]);
}
