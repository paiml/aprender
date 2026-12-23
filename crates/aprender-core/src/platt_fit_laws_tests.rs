//! The rule proved in Lean (`platt_refuses_or_ends_with_numbers`), held against the real function.
//! Contract: `contracts/calibration-v1.yaml`, equation `platt_fit`.
use super::*;

fn fit(logits: &[f32], labels: &[bool]) -> Option<(f32, f32)> {
    let (logits, labels) = (logits.to_vec(), labels.to_vec());
    std::panic::catch_unwind(move || {
        let mut platt = PlattScaling::new();
        platt.fit(&logits, &labels);
        platt.params()
    })
    .ok()
}

#[test]
fn law_platt_refuses_no_data_and_other_lengths() {
    assert_eq!(fit(&[], &[]), None, "no data");
    assert_eq!(fit(&[], &[true]), None, "no logits");
    assert_eq!(fit(&[1.0, -1.0], &[true]), None, "a label is missing");
    assert_eq!(fit(&[1.0], &[true, false]), None, "a logit is missing");
}

#[test]
fn law_platt_ends_with_bounded_numbers() {
    let all = [
        (vec![0.0], vec![true]),
        (vec![1.0, 2.0, 3.0], vec![true; 3]),
        (vec![5.0, 5.0], vec![false, false]),
        (vec![20.0, -20.0, 20.0], vec![true, false, false]),
    ];
    for (logits, labels) in all {
        let (a, b) = fit(&logits, &labels).expect("this is data");
        let size = logits.iter().fold(0.0_f32, |m, z| m.max(z.abs()));
        assert!((a - 1.0).abs() <= 10.0 * size + 1e-3, "{logits:?}: a = {a}");
        assert!(b.abs() <= 10.0 + 1e-3, "{logits:?}: b = {b}");
    }
}
