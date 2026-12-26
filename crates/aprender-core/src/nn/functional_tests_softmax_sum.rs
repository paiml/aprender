//! Long rows: the sum of the exponentials must not lose digits (softmax-kernel-v1).

use super::*;

/// Rows of the size of a vocabulary: all entries equal, and a short ramp.
fn long_rows() -> Vec<Vec<f32>> {
    [2_000_usize, 151_936]
        .into_iter()
        .flat_map(|n| {
            [
                vec![0.0; n],
                (0..n).map(|i| (i % 7) as f32 * -0.1).collect(),
            ]
        })
        .collect()
}

#[test]
fn falsify_sm_010_long_rows_sum_to_one() {
    for row in long_rows() {
        let n = row.len();
        let x = Tensor::from_vec(row.clone(), &[1, n]);
        for (name, out) in [
            ("softmax", softmax(&x, -1).data().to_vec()),
            ("softmax_1d", softmax_1d(&row)),
        ] {
            let sum: f64 = out.iter().map(|&v| f64::from(v)).sum();
            assert!((sum - 1.0).abs() < 1e-6, "{name}, n = {n}: sum {sum}");
        }
    }
}

#[test]
fn falsify_sm_011_long_rows_log_softmax_is_exact_enough() {
    for row in long_rows() {
        let n = row.len();
        let log_sum = row.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln();
        let x = Tensor::from_vec(row.clone(), &[1, n]);
        for (name, out) in [
            ("log_softmax", log_softmax(&x, -1).data().to_vec()),
            ("log_softmax_1d", log_softmax_1d(&row)),
        ] {
            for (&v, &got) in row.iter().zip(&out) {
                let want = f64::from(v) - log_sum;
                let err = (f64::from(got) - want).abs();
                assert!(err < 2e-6, "{name}, n = {n}: {got} for {want}");
            }
        }
    }
}

/// SM54B5-PRE-001: a debug build refuses an empty input and one with NaN or an infinity.
#[test]
fn falsify_sm_007_debug_build_refuses_bad_input() {
    for bad in [
        vec![],
        vec![0.0, f32::NAN],
        vec![f32::INFINITY, 0.0],
        vec![0.0, f32::NEG_INFINITY],
    ] {
        let refused = std::panic::catch_unwind(|| softmax_1d(&bad)).is_err();
        assert_eq!(refused, cfg!(debug_assertions), "{bad:?}");
    }
}

/// SM54B5-FRM-003: the input has the same bits after the call.
#[test]
fn falsify_sm_009_the_input_is_left_alone() {
    let row = vec![-0.0, 1.5, f32::MIN_POSITIVE, -3.0e38, 3.0e38, 7.0];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let before = bits(&row);
    let x = Tensor::from_vec(row.clone(), &[2, 3]);
    let _ = (softmax_1d(&row), softmax(&x, -1));
    assert_eq!(bits(&row), before);
    assert_eq!(bits(x.data()), before);
}
