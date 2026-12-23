pub(crate) use super::*;

#[test]
fn test_uncertainty_sampling() {
    let strategy = UncertaintySampling::new();
    let preds = vec![
        Vector::from_slice(&[0.9, 0.1]), // Confident
        Vector::from_slice(&[0.5, 0.5]), // Uncertain
        Vector::from_slice(&[0.7, 0.3]), // Medium
    ];

    let scores = strategy.score(&preds);
    assert!(scores[1] > scores[0]); // More uncertain = higher score
    assert!(scores[1] > scores[2]);
}

#[test]
fn test_uncertainty_select() {
    let strategy = UncertaintySampling::new();
    let preds = vec![
        Vector::from_slice(&[0.9, 0.1]),
        Vector::from_slice(&[0.5, 0.5]),
        Vector::from_slice(&[0.6, 0.4]),
    ];

    let selected = strategy.select(&preds, 2);
    assert_eq!(selected.len(), 2);
    assert!(selected.contains(&1)); // Most uncertain
}

#[test]
fn test_margin_sampling() {
    let strategy = MarginSampling::new();
    let preds = vec![
        Vector::from_slice(&[0.9, 0.1]),   // Large margin
        Vector::from_slice(&[0.51, 0.49]), // Small margin
    ];

    let scores = strategy.score(&preds);
    assert!(scores[1] > scores[0]); // Smaller margin = higher score
}

#[test]
fn test_entropy_sampling() {
    let strategy = EntropySampling::new();
    let preds = vec![
        Vector::from_slice(&[1.0, 0.0]), // Zero entropy
        Vector::from_slice(&[0.5, 0.5]), // Max entropy (2 classes)
    ];

    let scores = strategy.score(&preds);
    assert!(scores[1] > scores[0]);
}

#[test]
fn test_query_by_committee() {
    let qbc = QueryByCommittee::new(3);
    assert_eq!(qbc.n_members(), 3);

    // 3 members, 2 samples
    let committee = vec![
        vec![
            Vector::from_slice(&[0.9, 0.1]),
            Vector::from_slice(&[0.1, 0.9]),
        ],
        vec![
            Vector::from_slice(&[0.8, 0.2]),
            Vector::from_slice(&[0.9, 0.1]),
        ],
        vec![
            Vector::from_slice(&[0.7, 0.3]),
            Vector::from_slice(&[0.2, 0.8]),
        ],
    ];

    let scores = qbc.score_committee(&committee);
    assert_eq!(scores.len(), 2);
    // Sample 1 has disagreement (votes: [1, 2]), sample 0 agrees (votes: [3, 0])
    assert!(scores[1] > scores[0]);
}

#[test]
fn test_random_sampling() {
    let strategy = RandomSampling::new();
    let selected = strategy.select(10, 3);

    assert_eq!(selected.len(), 3);
    for &idx in &selected {
        assert!(idx < 10);
    }
}

#[test]
fn test_select_more_than_available() {
    let strategy = UncertaintySampling::new();
    let preds = vec![
        Vector::from_slice(&[0.5, 0.5]),
        Vector::from_slice(&[0.6, 0.4]),
    ];

    let selected = strategy.select(&preds, 5);
    assert_eq!(selected.len(), 2); // Only 2 available
}

// Core-Set Selection Tests
#[test]
fn test_coreset_new() {
    let cs = CoreSetSelection::new();
    assert!(cs.labeled_indices.is_empty());
}

#[test]
fn test_coreset_with_labeled() {
    let cs = CoreSetSelection::with_labeled(vec![0, 1]);
    assert_eq!(cs.labeled_indices, vec![0, 1]);
}

#[test]
fn test_coreset_select() {
    let cs = CoreSetSelection::new();

    // 4 points in 2D forming a square
    let embeddings = vec![
        vec![0.0, 0.0], // 0: bottom-left
        vec![1.0, 0.0], // 1: bottom-right
        vec![0.0, 1.0], // 2: top-left
        vec![1.0, 1.0], // 3: top-right
    ];

    // When no labeled set, first point is added, then k more are selected
    let selected = cs.select(&embeddings, 3);

    // Should select diverse points (first point + up to 3 more)
    assert!(selected.len() >= 3 && selected.len() <= 4);
    for &idx in &selected {
        assert!(idx < 4);
    }
}

#[test]
fn test_coreset_respects_labeled() {
    let cs = CoreSetSelection::with_labeled(vec![0]);

    let embeddings = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];

    let selected = cs.select(&embeddings, 2);

    // Should not include already labeled point
    assert!(!selected.contains(&0));
    assert_eq!(selected.len(), 2);
}

#[test]
fn test_coreset_diversity_score() {
    let cs = CoreSetSelection::new();

    let embeddings = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![10.0, 0.0]];

    // Closer points should have lower diversity
    let close = cs.diversity_score(&embeddings, &[0, 1]);
    let far = cs.diversity_score(&embeddings, &[0, 2]);

    assert!(far > close, "Farther points should have higher diversity");
}

#[test]
fn test_coreset_empty() {
    let cs = CoreSetSelection::new();
    let selected = cs.select(&[], 5);
    assert!(selected.is_empty());
}

// Expected Model Change Tests
#[test]
fn test_emc_new() {
    let emc = ExpectedModelChange::new();
    assert!((emc.min_grad_norm - 0.0).abs() < 1e-10);
}

#[test]
fn test_emc_score() {
    let emc = ExpectedModelChange::new();
    let preds = vec![
        Vector::from_slice(&[1.0, 0.0]), // Certain
        Vector::from_slice(&[0.5, 0.5]), // Uncertain
    ];

    let scores = emc.score(&preds, None);

    // Uncertain sample should have higher score (entropy)
    assert!(scores[1] > scores[0]);
}

#[test]
fn test_emc_score_with_grads() {
    let emc = ExpectedModelChange::new();
    let preds = vec![
        Vector::from_slice(&[1.0, 0.0]),
        Vector::from_slice(&[0.5, 0.5]),
    ];
    let grads = vec![0.5, 2.0];

    let scores = emc.score(&preds, Some(&grads));

    assert!((scores[0] - 0.5).abs() < 1e-6);
    assert!((scores[1] - 2.0).abs() < 1e-6);
}

#[test]
fn test_emc_select() {
    let emc = ExpectedModelChange::new();
    let preds = vec![
        Vector::from_slice(&[0.9, 0.1]), // Low entropy
        Vector::from_slice(&[0.5, 0.5]), // High entropy
        Vector::from_slice(&[0.7, 0.3]), // Medium entropy
    ];

    let selected = emc.select(&preds, 2);

    assert_eq!(selected.len(), 2);
    assert!(selected.contains(&1)); // Highest entropy
}

#[test]
fn test_emc_with_threshold() {
    let emc = ExpectedModelChange::with_min_grad(1.0);
    let preds = vec![Vector::from_slice(&[0.5, 0.5])];
    let grads = vec![0.5]; // Below threshold

    let scores = emc.score(&preds, Some(&grads));
    assert!((scores[0] - 0.0).abs() < 1e-6); // Should be filtered
}

#[test]
#[should_panic(expected = "min_grad_norm 1 is not supported yet")]
fn test_emc_threshold_without_gradient_norms_is_refused() {
    let emc = ExpectedModelChange::with_min_grad(1.0);
    let _ = emc.select(&[Vector::from_slice(&[0.5, 0.5])], 1);
}

#[test]
fn test_emc_zero_threshold_without_gradient_norms() {
    let emc = ExpectedModelChange::with_min_grad(0.0);
    let selected = emc.select(&[Vector::from_slice(&[0.5, 0.5])], 1);
    assert_eq!(selected, vec![0]);
}

#[test]
#[should_panic(expected = "score_committee needs 3 members, got 2")]
fn test_qbc_refuses_wrong_member_count() {
    let member = vec![Vector::from_slice(&[0.9, 0.1])];
    let _ = QueryByCommittee::new(3).score_committee(&[member.clone(), member]);
}

#[test]
fn test_emc_threshold_with_no_predictions_is_empty() {
    let emc = ExpectedModelChange::with_min_grad(1.0);
    assert!(emc.score(&[], None).is_empty());
}

#[test]
#[should_panic(expected = "got 2 predictions and 1 gradient norms")]
fn test_emc_norm_count_mismatch_is_refused() {
    let preds = vec![
        Vector::from_slice(&[0.5, 0.5]),
        Vector::from_slice(&[0.9, 0.1]),
    ];
    let _ = ExpectedModelChange::new().score(&preds, Some(&[2.0]));
}

#[test]
fn test_margin_of_one_class_counts_the_second_as_zero() {
    let preds = vec![Vector::from_slice(&[1.0]), Vector::from_slice(&[0.75])];
    assert_eq!(MarginSampling::new().score(&preds), vec![0.0, 0.25]);
}

#[test]
#[should_panic(expected = "a prediction must hold at least 1 probability, got 0")]
fn test_margin_of_an_empty_prediction_is_refused() {
    let _ = MarginSampling::new().score(&[Vector::from_slice(&[])]);
}

#[test]
#[should_panic(expected = "a prediction must hold at least 1 probability, got 0")]
fn query_empty_uncertainty_refuses_empty_prediction() {
    let _ = UncertaintySampling::new().score(&[Vector::from_slice(&[])]);
}

#[test]
#[should_panic(expected = "a prediction must hold at least 1 probability, got 0")]
fn query_empty_entropy_refuses_empty_prediction() {
    let _ = EntropySampling::new().score(&[Vector::from_slice(&[])]);
}

#[test]
#[should_panic(expected = "a prediction must hold at least 1 probability, got 0")]
fn query_empty_emc_without_norms_refuses_empty_prediction() {
    let _ = ExpectedModelChange::new().score(&[Vector::from_slice(&[])], None);
}

#[test]
#[should_panic(expected = "a prediction must hold at least 1 probability, got 0")]
fn query_empty_qbc_refuses_empty_prediction() {
    let m = vec![Vector::from_slice(&[])];
    let _ = QueryByCommittee::new(2).score_committee(&[m.clone(), m]);
}

#[test]
#[should_panic(expected = "member 1 sample 0 has 1 probabilities, expected 2")]
fn query_empty_qbc_refuses_different_prediction_lengths() {
    let m0 = vec![Vector::from_slice(&[0.6, 0.4])];
    let m1 = vec![Vector::from_slice(&[1.0])];
    let _ = QueryByCommittee::new(2).score_committee(&[m0, m1]);
}

#[test]
#[should_panic(expected = "member 1 has 2 samples, expected 1")]
fn query_empty_qbc_refuses_different_sample_counts() {
    let p = Vector::from_slice(&[0.6, 0.4]);
    let _ = QueryByCommittee::new(2).score_committee(&[vec![p.clone()], vec![p.clone(), p]]);
}

#[test]
#[should_panic(expected = "member 1 has 1 samples, expected 0")]
fn query_empty_qbc_refuses_empty_and_nonempty_member() {
    let p = Vector::from_slice(&[0.6, 0.4]);
    let _ = QueryByCommittee::new(2).score_committee(&[vec![], vec![p]]);
}

#[test]
fn query_empty_lists_stay_empty() {
    assert!(UncertaintySampling::new().score(&[]).is_empty());
    assert!(EntropySampling::new().score(&[]).is_empty());
    assert!(ExpectedModelChange::new().score(&[], None).is_empty());
    let qbc = QueryByCommittee::new(2);
    assert!(qbc.score_committee(&[]).is_empty());
    assert!(qbc.score_committee(&[vec![], vec![]]).is_empty());
}

#[test]
#[should_panic(expected = "score_committee needs 3 members, got 1")]
fn query_empty_qbc_counts_the_members_before_the_samples() {
    let _ = QueryByCommittee::new(3).score_committee(&[vec![]]);
}
