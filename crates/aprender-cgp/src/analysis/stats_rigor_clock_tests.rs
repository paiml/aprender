use super::*;

#[test]
fn clock_elasticity_clamps_out_of_range_and_non_finite_slopes() {
    let (adj_lo, e_lo) = clock_elasticity_adjust(0.10, 1.05, -0.5);
    assert!((e_lo - 0.0).abs() <= 1e-12);
    assert!((adj_lo - 0.10).abs() <= 1e-12);

    let (adj_hi, e_hi) = clock_elasticity_adjust(0.04, 1.04, 2.5);
    assert!((e_hi - 1.0).abs() <= 1e-12);
    assert!(adj_hi.abs() <= 1e-12);

    let (_, e_nan) = clock_elasticity_adjust(0.10, 1.02, f64::NAN);
    assert!((e_nan - 0.0).abs() <= 1e-12);
}

#[test]
fn log_slope_recovers_exact_power_law_and_ignores_negative_or_non_finite() {
    // Exact power law y = 10 * c^0.75 across wide clock variance -> slope == 0.75.
    let clocks: [f64; 4] = [1000.0, 1500.0, 2000.0, 2500.0];
    let samples: Vec<f64> = clocks.iter().map(|&c| 10.0 * c.powf(0.75)).collect();
    let slope = log_slope_arms(&[(&samples, &clocks)]);
    assert!((slope - 0.75).abs() <= 1e-12, "got {slope}");

    // Negative pairs (both negative) must be ignored rather than admitted by s * c > 0.
    let neg_s = [-100.0, -200.0, -300.0];
    let neg_c = [-1000.0, -1500.0, -2000.0];
    assert!((log_slope_arms(&[(&neg_s, &neg_c)]) - 0.0).abs() <= 1e-12);
}

#[test]
fn clock_ratio_handles_empty_and_rejects_non_finite() {
    assert!((clock_ratio(&[], &[1900.0]).expect("empty") - 1.0).abs() <= 1e-12);
    assert!(clock_ratio(&[f64::MAX, f64::MAX], &[1900.0, 1900.0]).is_err());
    assert!(clock_ratio(&[0.0], &[1900.0]).is_err());
}
