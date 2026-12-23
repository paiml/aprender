//! Claim 339 falsification tests for 4-bit NF4 codebook roundtrip, tie handling,
//! near-optimality, and 1-ULP nearest-neighbor defects at thresholds 0 and 3
//! (`crates/aprender-compute/src/brick/quant_ops/nf4.rs`).
//!
//! Binds `ProvableContracts.Claims.nf4_roundtrip_and_mono`,
//! `ProvableContracts.Claims.nf4_near_optimal`,
//! `ProvableContracts.Claims.nf4_tie_left`, and
//! `ProvableContracts.Claims.nf4_thresh0_not_nearest` / `nf4_thresh3_not_nearest`.

use super::nf4::{dequantize_nf4, quantize_nf4, NF4_LUT};

const MAX_EXCESS: f64 = 1.0 / 16_777_216.0; // exact proved bound 2^-24

/// Exact IEEE-754 `f32` dyadic rationals `(num, shift)` matching `nf4Lut` in Lean.
const NF4_LUT_DYADIC: [(i64, u32); 16] = [
    (-1, 0),
    (-11_680_177, 24),
    (-8_809_264, 24),
    (-13_251_232, 25),
    (-9_544_269, 25),
    (-12_399_935, 26),
    (-12_220_529, 27),
    (0, 0),
    (10_681_087, 27),
    (10_799_843, 26),
    (16_516_317, 26),
    (11_338_554, 25),
    (14_787_768, 25),
    (9_439_147, 24),
    (12_129_203, 24),
    (1, 0),
];

/// Exact IEEE-754 `f32` dyadic rationals `(num, shift)` matching `nf4Thresh` in Lean.
const NF4_THRESH_DYADIC: [(i64, u32); 15] = [
    (-14_228_696, 24),
    (-10_244_721, 24),
    (-15_434_880, 25),
    (-11_397_750, 25),
    (-15_744_237, 26),
    (-9_255_100, 26),
    (-12_220_529, 28),
    (10_681_087, 28),
    (16_140_386, 27),
    (13_658_080, 26),
    (9_798_356, 25),
    (13_063_161, 25),
    (8_416_515, 24),
    (10_784_175, 24),
    (14_453_209, 24),
];

const NF4_THRESHOLDS: [f32; 15] = [
    -0.848_096_4,
    -0.610_632_93,
    -0.459_995_27,
    -0.339_679_43,
    -0.234_607_41,
    -0.137_911_73,
    -0.045_525_018,
    0.039_790_15,
    0.120_255_25,
    0.203_521_25,
    0.292_013_77,
    0.389_312_54,
    0.501_663_4,
    0.642_786_9,
    0.861_478_4,
];

fn exact_min_dist(x: f32) -> f64 {
    let xf = f64::from(x);
    NF4_LUT.iter().map(|&v| (xf - f64::from(v)).abs()).fold(f64::INFINITY, f64::min)
}

#[test]
fn test_nf4_codebook_strict_mono_asymmetric_and_roundtrip() {
    assert_eq!(NF4_LUT[0], -1.0);
    assert_eq!(NF4_LUT[7], 0.0);
    assert_eq!(NF4_LUT[15], 1.0);

    // Witness bit-exact equality between Rust `f32` constants and Lean dyadic model.
    for (i, &(num, shift)) in NF4_LUT_DYADIC.iter().enumerate() {
        let exact = (num as f64) / ((1u64 << shift) as f64);
        assert_eq!(
            f64::from(NF4_LUT[i]),
            exact,
            "NF4_LUT[{i}] must match Lean dyadic rational {num} / 2^{shift}"
        );
    }
    for (k, &(num, shift)) in NF4_THRESH_DYADIC.iter().enumerate() {
        let exact = (num as f64) / ((1u64 << shift) as f64);
        assert_eq!(
            f64::from(NF4_THRESHOLDS[k]),
            exact,
            "NF4_THRESHOLDS[{k}] must match Lean dyadic rational {num} / 2^{shift}"
        );
    }

    for i in 0..15 {
        assert!(NF4_LUT[i] < NF4_LUT[i + 1], "NF4_LUT must be strictly increasing at {i}");
    }
    // Corrects stale contract claim: codebook is NOT symmetric around 0.
    assert_ne!(NF4_LUT[6] + NF4_LUT[8], 0.0, "NF4_LUT is asymmetric around 0");

    for code in 0u8..16 {
        let v = dequantize_nf4(code);
        assert_eq!(v, NF4_LUT[code as usize]);
        assert_eq!(quantize_nf4(v), code, "code {code} must roundtrip exactly");
    }
}

#[test]
fn test_nf4_threshold_ties_and_near_optimality_all_boundaries() {
    for (k, &t) in NF4_THRESHOLDS.iter().enumerate() {
        let below = t.next_down();
        let above = t.next_up();

        // Strict `>` in `quantize_nf4` breaks threshold ties to the lower index `k`.
        assert_eq!(quantize_nf4(below), k as u8, "below threshold {k} must map to {k}");
        assert_eq!(quantize_nf4(t), k as u8, "tie at threshold {k} must map to lower code {k}");
        assert_eq!(quantize_nf4(above), (k + 1) as u8, "above threshold {k} must map to {}", k + 1);

        // Sharp proved near-optimality bound: exact `2^-24 = 1 / 16_777_216`.
        for x in [below, t, above] {
            let q = quantize_nf4(x) as usize;
            let chosen_dist = (f64::from(x) - f64::from(NF4_LUT[q])).abs();
            let opt_dist = exact_min_dist(x);
            assert!(
                chosen_dist <= opt_dist + MAX_EXCESS,
                "boundary {k}, x={x}: chosen_dist={chosen_dist} > opt_dist={opt_dist} + 2^-24"
            );

            // On the 13 boundaries other than 0 and 3, `quantize_nf4` is exact nearest-neighbor.
            if k != 0 && k != 3 {
                assert!(
                    chosen_dist <= opt_dist,
                    "boundary {k}, x={x}: expected exact nearest neighbor, \
                     chosen_dist={chosen_dist} > opt_dist={opt_dist}"
                );
            }
        }
    }

    // At the 6 exact-f32 midpoints (indices 2, 6, 7, 9, 11, 13), ties go to the lower code.
    for k in [2usize, 6, 7, 9, 11, 13] {
        let mid64 = 0.5 * (f64::from(NF4_LUT[k]) + f64::from(NF4_LUT[k + 1]));
        let mid32 = mid64 as f32;
        assert_eq!(f64::from(mid32), mid64, "midpoint {k} must be exact in f32");
        assert_eq!(mid32, NF4_THRESHOLDS[k], "threshold {k} equals exact f32 midpoint");
        assert_eq!(quantize_nf4(mid32), k as u8, "exact midpoint {k} must break tie left");
    }

    // Dense sweep across [-2.0, 2.0] confirms monotonicity and near-optimality.
    let mut prev_code = 0u8;
    for step in -2000..=2000 {
        let x = step as f32 * 0.001;
        let code = quantize_nf4(x);
        assert!(code < 16);
        assert!(code >= prev_code, "quantize_nf4 must be monotone at x={x}");
        prev_code = code;
        let chosen_dist = (f64::from(x) - f64::from(NF4_LUT[code as usize])).abs();
        assert!(chosen_dist <= exact_min_dist(x) + MAX_EXCESS);
    }
}

/// Concrete `f32` fault witnesses matching `nf4_thresh0_not_nearest` and
/// `nf4_thresh3_not_nearest`: at `x = -0.848_096_4_f32` and `x = -0.339_679_43_f32`,
/// `quantize_nf4` returns the second-nearest codebook entry (1-ULP threshold rounding).
#[test]
fn test_nf4_nearest_neighbor_fault_witness_at_thresh0_and_thresh3() {
    let x0: f32 = -0.848_096_4;
    assert_eq!(quantize_nf4(x0), 0);
    let d0_to_0 = (f64::from(x0) - f64::from(NF4_LUT[0])).abs();
    let d0_to_1 = (f64::from(x0) - f64::from(NF4_LUT[1])).abs();
    assert!(
        d0_to_1 < d0_to_0,
        "NF4_LUT[1] is strictly closer to {x0} than NF4_LUT[0] ({d0_to_1} < {d0_to_0})"
    );
    assert_eq!(d0_to_0 - d0_to_1, MAX_EXCESS, "threshold 0 attains exact 2^-24 bound");

    let x3: f32 = -0.339_679_43;
    assert_eq!(quantize_nf4(x3), 3);
    let d3_to_3 = (f64::from(x3) - f64::from(NF4_LUT[3])).abs();
    let d3_to_4 = (f64::from(x3) - f64::from(NF4_LUT[4])).abs();
    assert!(
        d3_to_4 < d3_to_3,
        "NF4_LUT[4] is strictly closer to {x3} than NF4_LUT[3] ({d3_to_4} < {d3_to_3})"
    );
    assert_eq!(d3_to_3 - d3_to_4, 1.0 / 33_554_432.0, "threshold 3 misses nearest by exact 2^-25");

    // NaN falls through every `>` branch to code 0 (-1.0).
    assert_eq!(quantize_nf4(f32::NAN), 0);
}
