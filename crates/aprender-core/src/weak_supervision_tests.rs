pub(crate) use super::*;

#[test]
fn test_lf_output() {
    let abstain = LFOutput::Abstain;
    let label = LFOutput::Label(1);

    assert_eq!(abstain.to_i32(), -1);
    assert_eq!(label.to_i32(), 1);

    assert_eq!(LFOutput::from_i32(-1), LFOutput::Abstain);
    assert_eq!(LFOutput::from_i32(2), LFOutput::Label(2));
}

#[test]
fn test_label_model_creation() {
    let model = LabelModel::new(3, 5);
    assert_eq!(model.n_classes, 3);
    assert_eq!(model.n_lfs, 5);
    assert_eq!(model.class_priors.len(), 3);
}

#[test]
fn test_label_model_fit() {
    let mut model = LabelModel::new(2, 3);

    // Simple test: LFs agree on labels
    let lf_matrix = vec![
        vec![LFOutput::Label(0), LFOutput::Label(0), LFOutput::Abstain],
        vec![LFOutput::Label(1), LFOutput::Label(1), LFOutput::Label(1)],
        vec![LFOutput::Label(0), LFOutput::Abstain, LFOutput::Label(0)],
        vec![LFOutput::Abstain, LFOutput::Label(1), LFOutput::Label(1)],
    ];

    model.fit(&lf_matrix, 10, 0.5);

    // Should have learned something
    assert!(model.accuracies[0][0] > 0.0);
}

#[test]
fn test_label_model_predict() {
    let mut model = LabelModel::new(2, 2);
    model.accuracies = vec![vec![0.9, 0.9], vec![0.8, 0.8]];

    let lf_matrix = vec![
        vec![LFOutput::Label(0), LFOutput::Label(0)],
        vec![LFOutput::Label(1), LFOutput::Label(1)],
    ];

    let predictions = model.predict(&lf_matrix);

    assert_eq!(predictions.len(), 2);
    assert_eq!(predictions[0], 0);
    assert_eq!(predictions[1], 1);
}

#[test]
fn test_label_model_proba() {
    let mut model = LabelModel::new(2, 2);
    model.accuracies = vec![vec![0.9, 0.9], vec![0.8, 0.8]];

    let lf_matrix = vec![vec![LFOutput::Label(0), LFOutput::Label(0)]];

    let probs = model.predict_proba(&lf_matrix);

    assert_eq!(probs.len(), 1);
    assert_eq!(probs[0].len(), 2);

    // Sum should be 1
    let sum: f32 = probs[0].as_slice().iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // Class 0 should be more likely
    assert!(probs[0][0] > probs[0][1]);
}

#[test]
fn test_label_model_coverage() {
    let model = LabelModel::new(2, 3);

    let lf_matrix = vec![
        vec![LFOutput::Label(0), LFOutput::Label(0), LFOutput::Abstain],
        vec![LFOutput::Label(1), LFOutput::Abstain, LFOutput::Abstain],
        vec![LFOutput::Abstain, LFOutput::Label(1), LFOutput::Label(1)],
        vec![LFOutput::Label(0), LFOutput::Label(0), LFOutput::Label(0)],
    ];

    let coverage = model.get_lf_coverage(&lf_matrix);

    assert_eq!(coverage.len(), 3);
    assert!((coverage[0] - 0.75).abs() < 1e-5); // 3/4
    assert!((coverage[1] - 0.75).abs() < 1e-5); // 3/4
    assert!((coverage[2] - 0.5).abs() < 1e-5); // 2/4
}

#[test]
fn test_confident_learning_creation() {
    let cl = ConfidentLearning::new(3);
    assert_eq!(cl.n_classes, 3);
    assert!((cl.threshold - 0.5).abs() < 1e-10);

    let cl2 = ConfidentLearning::with_threshold(3, 0.7);
    assert!((cl2.threshold - 0.7).abs() < 1e-10);
}

#[test]
fn test_confident_learning_find_issues() {
    let cl = ConfidentLearning::with_threshold(2, 0.6);

    let labels = vec![0, 1, 0, 1];
    let pred_probs = vec![
        Vector::from_slice(&[0.9, 0.1]), // Correct, confident
        Vector::from_slice(&[0.8, 0.2]), // Mislabeled (pred=0, label=1)
        Vector::from_slice(&[0.4, 0.6]), // Mislabeled (pred=1, label=0)
        Vector::from_slice(&[0.3, 0.7]), // Correct, confident
    ];

    let issues = cl.find_label_issues(&labels, &pred_probs);

    assert!(issues.contains(&1)); // Mislabeled
    assert!(issues.contains(&2)); // Mislabeled
    assert!(!issues.contains(&0)); // Correct
    assert!(!issues.contains(&3)); // Correct
}

#[test]
fn test_confident_joint() {
    let cl = ConfidentLearning::new(2);

    let labels = vec![0, 0, 1, 1];
    let pred_probs = vec![
        Vector::from_slice(&[0.9, 0.1]),
        Vector::from_slice(&[0.8, 0.2]),
        Vector::from_slice(&[0.2, 0.8]),
        Vector::from_slice(&[0.3, 0.7]),
    ];

    let joint = cl.compute_confident_joint(&labels, &pred_probs);

    assert_eq!(joint.len(), 2);
    assert_eq!(joint[0].len(), 2);

    // Sum should be 1
    let total: f32 = joint.iter().flat_map(|r| r.iter()).sum();
    assert!((total - 1.0).abs() < 0.1 || total == 0.0);
}

#[test]
fn test_noise_matrix_estimation() {
    let cl = ConfidentLearning::new(2);

    let labels = vec![0, 0, 1, 1, 0, 1];
    let pred_probs = vec![
        Vector::from_slice(&[0.9, 0.1]),
        Vector::from_slice(&[0.8, 0.2]),
        Vector::from_slice(&[0.1, 0.9]),
        Vector::from_slice(&[0.2, 0.8]),
        Vector::from_slice(&[0.7, 0.3]),
        Vector::from_slice(&[0.3, 0.7]),
    ];

    let noise = cl.estimate_noise_matrix(&labels, &pred_probs);

    // Each column should sum to ~1
    for j in 0..2 {
        let col_sum: f32 = (0..2).map(|i| noise[i][j]).sum();
        assert!((col_sum - 1.0).abs() < 0.1 || col_sum == 0.0);
    }
}

/// One EM epoch gives these exact bits: the expected values repeat the f32
/// operations of the algorithm, in its order, for two samples and two LFs.
#[test]
fn test_label_model_fit_exact_values() {
    let samples = vec![
        vec![LFOutput::Label(0), LFOutput::Label(1)],
        vec![LFOutput::Label(1), LFOutput::Abstain],
    ];
    let right = std::hint::black_box(0.7_f32);
    let prior = std::hint::black_box(0.5_f32);
    let wrong = (1.0 - right).max(1e-10);
    let softmax = |l: [f32; 2]| {
        let max = l[0].max(l[1]);
        let e = [(l[0] - max).exp(), (l[1] - max).exp()];
        let sum = e[0] + e[1];
        [e[0] / sum, e[1] / sum]
    };
    let s0 = softmax([
        prior.ln() + right.ln() + wrong.ln(),
        prior.ln() + wrong.ln() + right.ln(),
    ]);
    let s1 = softmax([prior.ln() + wrong.ln(), prior.ln() + right.ln()]);
    let step = |old: f32, new: f32| (1.0 - 0.5) * old + 0.5 * new;

    let mut model = LabelModel::new(2, 2);
    model.fit(&samples, 1, 0.5);

    for (c, learned) in model.class_priors.iter().enumerate() {
        let expected = step(prior, (s0[c] + s1[c]) / 2.0);
        assert_eq!(learned.to_bits(), expected.to_bits());
    }
    // LF 0 voted class 0 on sample 0 and class 1 on sample 1.
    let lf0 = [s0[0] / (s0[0] + s1[0]), s1[1] / (s0[1] + s1[1])];
    // LF 1 voted class 1 on sample 0 only: right never for 0, always for 1.
    let lf1 = [0.0_f32, 1.0];
    for (j, ratios) in [lf0, lf1].into_iter().enumerate() {
        for (c, ratio) in ratios.into_iter().enumerate() {
            let expected = step(right, ratio.clamp(0.1, 0.99));
            assert_eq!(model.accuracies[j][c].to_bits(), expected.to_bits());
        }
    }
}

#[test]
#[should_panic(expected = "n_classes must be at least 1, got 0")]
fn test_label_model_no_classes_is_refused() {
    let _ = LabelModel::new(0, 1);
}

#[test]
fn test_label_model_one_class() {
    let probs = LabelModel::new(1, 1).predict_proba(&[vec![LFOutput::Label(0)]]);
    assert_eq!(probs[0][0], 1.0);
}

#[test]
#[should_panic(expected = "label must be below 1, got 1")]
fn test_label_model_label_out_of_range_is_refused() {
    let _ = LabelModel::new(1, 1).predict_proba(&[vec![LFOutput::Label(1)]]);
}

#[test]
#[should_panic(expected = "each row must hold 2 outputs, got 1")]
fn test_label_model_short_row_is_refused() {
    let _ = LabelModel::new(2, 2).predict_proba(&[vec![LFOutput::Label(0)]]);
}

#[test]
#[should_panic(expected = "got 1 labels and 2 predictions")]
fn test_find_label_issues_length_mismatch_is_refused() {
    let preds = [
        Vector::from_slice(&[0.6, 0.4]),
        Vector::from_slice(&[0.9, 0.1]),
    ];
    let _ = ConfidentLearning::new(2).find_label_issues(&[0], &preds);
}

#[test]
#[should_panic(expected = "each row must hold 2 outputs, got 1")]
fn test_get_lf_coverage_short_row_is_refused() {
    let _ = LabelModel::new(2, 2).get_lf_coverage(&[vec![LFOutput::Label(0)]]);
}

#[test]
#[should_panic(expected = "label must be below 2, got 2")]
fn test_get_lf_coverage_label_out_of_range_is_refused() {
    let _ = LabelModel::new(2, 1).get_lf_coverage(&[vec![LFOutput::Label(2)]]);
}

#[test]
#[should_panic(expected = "each row must hold 1 outputs, got 2")]
fn test_get_lf_coverage_long_row_trailing_abstain_is_refused() {
    let row = vec![LFOutput::Label(0), LFOutput::Abstain];
    let _ = LabelModel::new(2, 1).get_lf_coverage(&[row]);
}

#[test]
#[should_panic(expected = "each row must hold 1 outputs, got 2")]
fn test_get_lf_coverage_long_row_trailing_label_is_refused() {
    let row = vec![LFOutput::Label(0), LFOutput::Label(0)];
    let _ = LabelModel::new(2, 1).get_lf_coverage(&[row]);
}

#[test]
#[should_panic(expected = "each row must hold 2 outputs, got 1")]
fn test_label_model_fit_zero_epochs_short_row_is_refused() {
    let mut model = LabelModel::new(2, 2);
    let rows = [
        vec![LFOutput::Label(0), LFOutput::Abstain],
        vec![LFOutput::Label(0)],
    ];
    model.fit(&rows, 0, 0.1);
}

#[test]
#[should_panic(expected = "label must be below 2, got 2")]
fn test_label_model_fit_zero_epochs_label_out_of_range_is_refused() {
    let mut model = LabelModel::new(2, 1);
    model.fit(&[vec![LFOutput::Label(2)]], 0, 0.1);
}

#[test]
fn test_label_model_fit_zero_epochs_valid_rows_unchanged() {
    let initial = LabelModel::new(2, 2);
    let mut model = initial.clone();
    model.fit(&[vec![LFOutput::Label(0), LFOutput::Abstain]], 0, 0.5);
    let priors = model.get_class_priors();
    assert_eq!(priors.len(), initial.get_class_priors().len());
    for (a, b) in priors.iter().zip(initial.get_class_priors()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let accs = model.get_accuracies();
    assert_eq!(accs.len(), initial.get_accuracies().len());
    for (row_a, row_b) in accs.iter().zip(initial.get_accuracies()) {
        assert_eq!(row_a.len(), row_b.len());
        for (a, b) in row_a.iter().zip(row_b) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
