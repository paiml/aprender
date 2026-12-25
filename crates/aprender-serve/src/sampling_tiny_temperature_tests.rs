//! Temperatures so small that `logit / temperature` does not fit an f32 (from about 1e-37 down).

use super::*;
use crate::generate::{sample_token, GenerationConfig};
use crate::gguf::QuantizedGenerateConfig;
use crate::infer::qwen3_moe_generate::sample_from_logits;
use crate::tensor::Tensor;
use rand::SeedableRng;

/// Logits and their likeliest token, never the last candidate. All positive or mixed, all negative,
/// masked by a grammar, with a spread that does not fit an f32 either, with a largest logit of 0.
const LIKELIEST: [(&[f32], u32); 5] = [
    (&[2.0, 9.5, -1.0, 9.0], 1),
    (&[-3.0, -1.0, -2.0], 1),
    (&[f32::NEG_INFINITY, 7.0, 6.5, f32::NEG_INFINITY], 1),
    (&[-3.0e38, 3.0e38, 0.0], 1),
    (&[-5.0, 0.0, -7.0], 1),
];

/// The last one is the smallest f32 above zero.
const TINY: [f32; 3] = [2.0e-39, 1.0e-40, 1.0e-45];

/// Every sampler the formats use takes the likeliest token, for every filter and every draw.
///
/// The division used to overflow, infinity minus infinity is NaN, and with every probability NaN
/// the draw fell through to the last candidate, the least likely token.
#[test]
fn falsify_sa_010_tiny_temperature_draws_the_likeliest() {
    for (logits, likeliest) in LIKELIEST {
        for temperature in TINY {
            assert!(!is_greedy(temperature, 0), "{temperature} is drawn");
            for (top_k, top_p) in [(0, 1.0), (0, 0.9), (2, 1.0), (3, 0.5)] {
                for r in [0.0, 0.3, 0.7, 0.999_999] {
                    let token = draw(logits, temperature, top_k, top_p, r);
                    assert_eq!(
                        token, likeliest,
                        "{logits:?} / {temperature}, top_k {top_k}, top_p {top_p}, r {r}"
                    );
                }
            }
        }
    }
}

#[test]
fn falsify_sa_010_tiny_temperature_draws_the_likeliest_of_a_mixture_model() {
    for (logits, likeliest) in LIKELIEST {
        for temperature in TINY {
            let config = config(temperature, 0, 1.0);
            for seed in 0..8 {
                let mut rng = StdRng::seed_from_u64(seed);
                let token = sample_from_logits(logits, &config, &mut rng, &[]).expect("a token");
                assert_eq!(token, likeliest, "{logits:?} / {temperature}, seed {seed}");
            }
        }
    }
}

#[test]
fn falsify_sa_010_tiny_temperature_draws_the_likeliest_of_a_tensor() {
    for (logits, likeliest) in LIKELIEST {
        let tensor = Tensor::from_vec(vec![logits.len()], logits.to_vec()).expect("logits");
        for config in [
            GenerationConfig::greedy(),
            GenerationConfig::top_k(3),
            GenerationConfig::top_p(0.9),
        ] {
            for temperature in TINY {
                let config = config.clone().with_temperature(temperature);
                let token = sample_token(&tensor, &config, 0.7).expect("a token");
                assert_eq!(token, likeliest as usize, "{logits:?} with {config:?}");
            }
        }
    }
}

/// The softmax over tensors demands finite values in a debug build. A tiny temperature gives them,
/// also for a masked logit. A NaN stays NaN, and at a normal temperature a mask stays a mask.
#[test]
fn falsify_sa_010_tiny_temperature_gives_finite_values() {
    for (logits, _) in LIKELIEST {
        for temperature in TINY {
            let values = scaled(logits, temperature);
            for value in &values {
                assert!(value.is_finite(), "{logits:?} / {temperature}: {values:?}");
            }
        }
    }
    assert!(scaled(&[1.0, f32::NAN], 1.0e-40)[1].is_nan());
    assert_eq!(scaled(&[f32::NEG_INFINITY, 7.0], 0.7)[0], f32::NEG_INFINITY);
}

/// The rows of `cases` in the Lean file: logits, `e` for the temperature 2^-e, and `(a, b)` for each
/// value a * 2^b that `scaled` gives. Every number in them is exact in an f32.
#[test]
fn falsify_sa_010_scaled_gives_the_rows_of_the_lean_table() {
    const LEAN: &str = include_str!("../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Sampling/TinyTemperature.lean");
    type Row = (Vec<f32>, i32, Vec<(f64, i32)>);
    for (logits, e, values) in crate::lean_cases::rows::<Row>(LEAN, "cases") {
        let temperature = 2.0_f64.powi(-e) as f32;
        let values = values.iter().map(|v| (v.0 * 2.0_f64.powi(v.1)) as f32);
        let values: Vec<f32> = values.collect();
        assert_eq!(scaled(&logits, temperature), values, "{logits:?} / 2^-{e}");
    }
}

/// The largest quotient is exactly the lowest f32, which the other one is raised to: both would be
/// equal, and the likeliest token would share the draws.
#[test]
fn falsify_sa_010_a_largest_quotient_of_the_lowest_f32() {
    let logits = [-3.999_999_8, -8.0];
    assert_eq!(logits[0] / f32::MIN_POSITIVE, f32::MIN);
    for r in [0.0, 0.3, 0.7, 0.999_999] {
        assert_eq!(draw(&logits, f32::MIN_POSITIVE, 0, 1.0, r), 0, "r {r}");
    }
}

/// Tokens that share the largest logit share the draws, as they do at any temperature.
#[test]
fn falsify_sa_010_equal_largest_logits_share_the_draws() {
    for temperature in [1.0e-40, 0.01] {
        assert_eq!(draw(&[5.0, 5.0, 1.0], temperature, 0, 1.0, 0.2), 0);
        assert_eq!(draw(&[5.0, 5.0, 1.0], temperature, 0, 1.0, 0.8), 1);
    }
}

fn config(temperature: f32, top_k: usize, top_p: f32) -> QuantizedGenerateConfig {
    QuantizedGenerateConfig {
        temperature,
        top_k,
        top_p,
        repeat_penalty: 1.0,
        ..QuantizedGenerateConfig::default()
    }
}
