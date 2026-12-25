//! `covariance` reads samples in blocks and fills one triangle. The plain
//! triple loop it replaced is the reference; every output bit must match.

use super::covariance;

fn covariance_reference(centered: &[f64], n_samples: usize, n_features: usize) -> Vec<f32> {
    let mut cov = vec![0.0_f32; n_features * n_features];
    for i in 0..n_features {
        for j in 0..n_features {
            let mut sum = 0.0_f64;
            for k in 0..n_samples {
                sum += centered[k * n_features + i] * centered[k * n_features + j];
            }
            cov[i * n_features + j] = (sum / (n_samples - 1) as f64) as f32;
        }
    }
    cov
}

/// NaN payloads are not specified by Rust, so all NaNs compare equal.
fn bits(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|v| if v.is_nan() { u32::MAX } else { v.to_bits() })
        .collect()
}

/// Values over many magnitudes, so any change of summation order shows.
fn data(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            unit * 10f64.powi((state % 9) as i32 - 4)
        })
        .collect()
}

#[test]
fn covariance_keeps_its_bits() {
    // (400, 130) and (40, 260) run in parallel; (40, 260) needs no second
    // block, (400, 130) and (5000, 7) do.
    for (n, d) in [
        (1, 1),
        (1, 3),
        (2, 1),
        (2, 2),
        (3, 5),
        (17, 4),
        (150, 4),
        (33, 64),
        (5000, 7),
        (400, 130),
        (40, 260),
    ] {
        let centered = data(n * d, (n * 1000 + d) as u64);
        assert_eq!(
            bits(&covariance(&centered, n, d)),
            bits(&covariance_reference(&centered, n, d)),
            "{n} samples x {d} features"
        );
    }
}

#[test]
fn covariance_of_non_finite_and_empty_input() {
    let (n, d) = (50, 6);
    let mut centered = data(n * d, 7);
    centered[3] = f64::INFINITY;
    centered[40] = f64::NAN;
    centered[41] = 0.0;
    centered[77] = f64::NEG_INFINITY;
    assert_eq!(
        bits(&covariance(&centered, n, d)),
        bits(&covariance_reference(&centered, n, d))
    );
    assert!(covariance(&[], 5, 0).is_empty());
}

/// Theorems/Kernels/OwnPart.lean proves its model of the tiles for each row of this table.
#[test]
fn covariance_gives_the_proved_cases() {
    type Row = (usize, usize, Vec<f64>, Vec<f32>);
    let lean = include_str!(
        "../../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Kernels/OwnPart.lean"
    );
    for (n, d, data, want) in crate::lean_cases::rows::<Row>(lean, "cases") {
        assert_eq!(covariance(&data, n, d), want, "{n} samples, {d} columns");
    }
}
