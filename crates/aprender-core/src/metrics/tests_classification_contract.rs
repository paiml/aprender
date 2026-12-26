// =========================================================================
// FALSIFY-MC: metrics-classification-v1.yaml contract (aprender classification metrics)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had no inline FALSIFY-MC-* tests for classification metrics
//   Why 2: metric tests exist but lack contract-mapped FALSIFY naming
//   Why 3: no mapping from metrics-classification-v1.yaml to inline test names
//   Why 4: aprender predates the inline FALSIFY convention
//   Why 5: Metrics were "obviously correct" (TP/FP/FN counting)
//
// References:
//   - provable-contracts/contracts/metrics-classification-v1.yaml
//   - Sokolova & Lapalme (2009) "A systematic analysis of performance measures"
// =========================================================================

use super::*;

/// FALSIFY-MC-001: Accuracy ∈ [0, 1]
#[test]
fn falsify_mc_001_accuracy_bounded() {
    let y_true = vec![0, 1, 2, 0, 1, 2];
    let y_pred = vec![0, 2, 1, 0, 0, 1];

    let acc = accuracy(&y_pred, &y_true);
    assert!(
        (0.0..=1.0).contains(&acc),
        "FALSIFIED MC-001: accuracy={acc} not in [0, 1]"
    );
}

/// FALSIFY-MC-002: Perfect predictions → accuracy = 1.0
#[test]
fn falsify_mc_002_perfect_accuracy() {
    let y = vec![0, 1, 2, 0, 1, 2];
    let acc = accuracy(&y, &y);
    assert!(
        (acc - 1.0).abs() < 1e-6,
        "FALSIFIED MC-002: accuracy={acc} for perfect predictions, expected 1.0"
    );
}

/// FALSIFY-MC-003: Precision ∈ [0, 1]
#[test]
fn falsify_mc_003_precision_bounded() {
    let y_true = vec![0, 1, 2, 0, 1, 2];
    let y_pred = vec![0, 2, 1, 0, 0, 1];

    let prec = precision(&y_pred, &y_true, Average::Macro);
    assert!(
        (0.0..=1.0).contains(&prec),
        "FALSIFIED MC-003: precision={prec} not in [0, 1]"
    );
}

/// FALSIFY-MC-004: F1 = 1.0 for perfect predictions
#[test]
fn falsify_mc_004_perfect_f1() {
    let y = vec![0, 1, 2, 0, 1, 2];
    let f1 = f1_score(&y, &y, Average::Macro);
    assert!(
        (f1 - 1.0).abs() < 1e-6,
        "FALSIFIED MC-004: F1={f1} for perfect predictions, expected 1.0"
    );
}

/// FALSIFY-MC-005: Recall ∈ [0, 1]
#[test]
fn falsify_mc_005_recall_bounded() {
    let y_true = vec![0, 1, 2, 0, 1, 2];
    let y_pred = vec![0, 2, 1, 0, 0, 1];

    let rec = recall(&y_pred, &y_true, Average::Macro);
    assert!(
        (0.0..=1.0).contains(&rec),
        "FALSIFIED MC-005: recall={rec} not in [0, 1]"
    );
}

mod mc_proptest_falsify {
    use super::*;
    use proptest::prelude::*;

    // FALSIFY-MC-001-prop: Accuracy in [0, 1] for random labels
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(50))]

        #[test]
        fn falsify_mc_001_prop_accuracy_bounded(
            seed in 0..1000u32,
            n in 5..=30usize,
        ) {
            let y_true: Vec<usize> = (0..n)
                .map(|i| ((i as u32 + seed) % 3) as usize)
                .collect();
            let y_pred: Vec<usize> = (0..n)
                .map(|i| ((i as u32 + seed + 1) % 3) as usize)
                .collect();

            let acc = accuracy(&y_pred, &y_true);
            prop_assert!(
                (0.0..=1.0).contains(&acc),
                "FALSIFIED MC-001-prop: accuracy={} not in [0,1]",
                acc
            );
        }
    }

    // FALSIFY-MC-002-prop: Perfect predictions → accuracy = 1.0
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(30))]

        #[test]
        fn falsify_mc_002_prop_perfect_accuracy(
            n in 5..=30usize,
            seed in 0..500u32,
        ) {
            let y: Vec<usize> = (0..n)
                .map(|i| ((i as u32 + seed) % 3) as usize)
                .collect();
            let acc = accuracy(&y, &y);
            prop_assert!(
                (acc - 1.0).abs() < 1e-6,
                "FALSIFIED MC-002-prop: accuracy={} for perfect predictions",
                acc
            );
        }
    }
}

/// Accuracy, then precision, recall and F1 for `Macro`, `Micro`, `Weighted`, worked out from the
/// definitions in f64, with one pass over the samples per class.
fn metrics_by_definition(y_pred: &[usize], y_true: &[usize]) -> (f64, [[f64; 3]; 3]) {
    let share = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let f1 = |p: f64, r: f64| {
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    };
    let n = y_true.len();
    let pairs = || y_pred.iter().copied().zip(y_true.iter().copied());
    let acc = share(pairs().filter(|(p, t)| p == t).count(), n);
    let n_classes = pairs().map(|(p, t)| p.max(t)).max().map_or(0, |m| m + 1);
    let (mut present, mut sums, mut weighted) = (0usize, [0.0; 3], [0.0; 3]);
    for c in 0..n_classes {
        let hits = pairs().filter(|&(p, t)| p == c && t == c).count();
        let predicted = y_pred.iter().filter(|&&p| p == c).count();
        let support = y_true.iter().filter(|&&t| t == c).count();
        let (p, r) = (share(hits, predicted), share(hits, support));
        if predicted + support > 0 {
            present += 1;
        }
        for (k, v) in [p, r, f1(p, r)].into_iter().enumerate() {
            sums[k] += v;
            weighted[k] += v * support as f64 / n as f64;
        }
    }
    let average = |k: usize| [sums[k] / present as f64, acc, weighted[k]];
    (acc, [average(0), average(1), average(2)])
}

/// FALSIFY-CM-009: what f32 adds to the exact fractions. Every metric is within `(C + 6) * 2^-24` of
/// the exact value for `C` classes, and only a `Weighted` average can leave `[0, 1]`.
#[test]
fn falsify_cm_009_f32_metrics_are_close_to_the_exact_fractions() {
    let check = |y_pred: &[usize], y_true: &[usize], n_classes: usize| {
        let tolerance = (n_classes as f64 + 6.0) * 2f64.powi(-24);
        let (acc, exact) = metrics_by_definition(y_pred, y_true);
        let got = accuracy(y_pred, y_true);
        assert!((0.0..=1.0).contains(&got) && (f64::from(got) - acc).abs() <= tolerance);
        for (a, average) in [Average::Macro, Average::Micro, Average::Weighted]
            .into_iter()
            .enumerate()
        {
            let got = [
                precision(y_pred, y_true, average),
                recall(y_pred, y_true, average),
                f1_score(y_pred, y_true, average),
            ];
            for k in 0..3 {
                assert!(
                    (f64::from(got[k]) - exact[k][a]).abs() <= tolerance,
                    "FALSIFIED CM-009: metric {k} {average:?} is {}, exact {}",
                    got[k],
                    exact[k][a]
                );
                assert!(got[k] >= 0.0 && (average == Average::Weighted || got[k] <= 1.0));
            }
        }
    };

    let mut state = 0x2026_1226_u64;
    let mut below = |m: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % m
    };
    for round in 0..3000 {
        let n_classes = 2 + round % 11;
        let n = 1 + below(200);
        let y_true: Vec<usize> = (0..n).map(|_| below(n_classes)).collect();
        // From no agreement beyond chance up to perfect predictions.
        let agree = below(5);
        let y_pred: Vec<usize> = y_true
            .iter()
            .map(|&t| {
                if below(4) < agree {
                    t
                } else {
                    below(n_classes)
                }
            })
            .collect();
        check(&y_pred, &y_true, n_classes);
    }

    // The two inputs that refute the same promises without a margin.
    let tens: Vec<usize> = (0..100).map(|i| i % 10).collect();
    check(&tens, &tens, 10);
    assert!(f1_score(&tens, &tens, Average::Weighted) > 1.0);
    let (y_true, y_pred) = ([2, 2, 1, 0, 2], [1, 2, 1, 0, 2]);
    check(&y_pred, &y_true, 3);
    assert!(f1_score(&y_pred, &y_true, Average::Micro) > accuracy(&y_pred, &y_true));
}
