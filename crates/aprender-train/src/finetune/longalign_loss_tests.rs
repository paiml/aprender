use super::block_packing::PackableSequence;
use super::cu_seqlens_packer::CuSeqlensPacker;
use super::longalign_loss::{LongAlignError, LongAlignLossWeights};

fn seq(tokens: &[u32]) -> PackableSequence {
    PackableSequence::from_tokens(tokens.to_vec()).expect("non-empty test sequence")
}

#[test]
fn single_window_equal_per_sequence_contribution_and_unit_sum() {
    let seq_a =
        PackableSequence::new(vec![1, 2, 3, 4], vec![None, Some(3), Some(4), None]).expect("ok");
    let seq_b = seq(&[10, 11, 12, 13, 14, 15]);
    let seq_c = PackableSequence::new(vec![20, 21], vec![None, None]).expect("ok");

    let packer = CuSeqlensPacker::new(12).expect("valid capacity");
    let windows = packer.pack(&[seq_a, seq_b, seq_c]).expect("packs into one window");
    assert_eq!(windows.len(), 1);
    let w = &windows[0];

    let la = LongAlignLossWeights::compute(w).expect("valid weights");
    assert_eq!(la.num_active_sequences(), 2);
    assert_eq!(la.num_active_tokens(), 7);
    assert!((la.total_weight() - 1.0).abs() < 1e-12);

    for span in w.cu_seqlens().windows(2) {
        let (start, end) = (span[0] as usize, span[1] as usize);
        let active = w.labels()[start..end].iter().filter(|l| l.is_some()).count();
        let sum: f64 = la.weights()[start..end].iter().sum();
        let expected = if active > 0 { 0.5 } else { 0.0 };
        assert!((sum - expected).abs() < 1e-12);
    }

    let mut losses = vec![2.5_f64; w.total_tokens()];
    for (idx, &wt) in la.weights().iter().enumerate() {
        if wt == 0.0 {
            losses[idx] = f64::NAN;
        }
    }
    assert!((la.weighted_loss(&losses).expect("finite") - 2.5).abs() < 1e-12);
}

#[test]
fn compute_batch_preserves_longalign_across_ffd_bins_with_varying_k() {
    let long_seq = seq(&(1..=16).collect::<Vec<_>>());
    let short_seqs = [
        seq(&[100, 101, 102, 103]),
        seq(&[200, 201, 202, 203]),
        seq(&[300, 301, 302, 303]),
        seq(&[400, 401, 402, 403]),
    ];
    let mut inputs = vec![long_seq];
    inputs.extend(short_seqs);

    let packer = CuSeqlensPacker::new(16).expect("valid capacity");
    let windows = packer.pack(&inputs).expect("packs into 2 bins");
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[0].num_sequences(), 1);
    assert_eq!(windows[1].num_sequences(), 4);

    let batch_weights = LongAlignLossWeights::compute_batch(&windows).expect("valid batch weights");
    assert!((batch_weights[0].total_weight() - 0.2).abs() < 1e-12);
    assert!((batch_weights[1].total_weight() - 0.8).abs() < 1e-12);

    for (w, bw) in windows.iter().zip(&batch_weights) {
        for span in w.cu_seqlens().windows(2) {
            let (s, e) = (span[0] as usize, span[1] as usize);
            let seq_sum: f64 = bw.weights()[s..e].iter().sum();
            assert!((seq_sum - 0.2).abs() < 1e-12);
        }
    }

    let w0_losses = vec![10.0_f64; windows[0].total_tokens()];
    let w1_losses = vec![5.0_f64; windows[1].total_tokens()];
    let batch_loss =
        LongAlignLossWeights::weighted_batch_loss(&batch_weights, &[&w0_losses, &w1_losses])
            .expect("valid batch loss");
    assert!((batch_loss - 6.0).abs() < 1e-12);

    // Passing unnormalized single-window compute() weights (sum = 2.0) must fail closed.
    let unnorm = vec![
        LongAlignLossWeights::compute(&windows[0]).expect("ok"),
        LongAlignLossWeights::compute(&windows[1]).expect("ok"),
    ];
    assert!(matches!(
        LongAlignLossWeights::weighted_batch_loss(&unnorm, &[&w0_losses, &w1_losses]),
        Err(LongAlignError::InvalidWeights { .. })
    ));
}

#[test]
fn compute_batch_handles_mixed_active_and_all_ignored_windows_with_serde_roundtrip() {
    let packer = CuSeqlensPacker::new(4).expect("valid capacity");
    let active = seq(&[1, 2, 3, 4]);
    let ignored =
        PackableSequence::new(vec![5, 6, 7, 8], vec![None, None, None, None]).expect("ok");
    let windows = packer.pack(&[active, ignored]).expect("2 windows");
    assert_eq!(windows.len(), 2);

    let batch_weights = LongAlignLossWeights::compute_batch(&windows).expect("valid batch");
    assert_eq!(batch_weights[0].num_active_sequences(), 1);
    assert_eq!(batch_weights[1].num_active_sequences(), 0);
    assert!((batch_weights[0].total_weight() - 1.0).abs() < 1e-12);
    assert!(batch_weights[1].total_weight().abs() < 1e-12);

    // Serde round-trip of the all-ignored window in a batch must succeed.
    let json = serde_json::to_string(&batch_weights[1]).expect("serialize");
    let decoded: LongAlignLossWeights = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, batch_weights[1]);
}

#[test]
fn longalign_refuses_empty_all_ignored_non_finite_batch_errors_and_invalid_serde() {
    assert_eq!(LongAlignLossWeights::compute_batch(&[]), Err(LongAlignError::EmptyBatch));
    assert_eq!(
        LongAlignLossWeights::weighted_batch_loss(&[], &[]),
        Err(LongAlignError::EmptyBatch)
    );

    let all_ignored =
        PackableSequence::new(vec![1, 2, 3], vec![None, None, None]).expect("valid seq");
    let packer = CuSeqlensPacker::new(4).expect("valid capacity");
    let windows = packer.pack(&[all_ignored]).expect("packs");
    assert_eq!(LongAlignLossWeights::compute(&windows[0]), Err(LongAlignError::NoActiveTokens));

    let active_windows = packer.pack(&[seq(&[1, 2, 3])]).expect("packs");
    let la = LongAlignLossWeights::compute(&active_windows[0]).expect("valid weights");

    assert_eq!(
        LongAlignLossWeights::weighted_batch_loss(&[la.clone()], &[]),
        Err(LongAlignError::MismatchedBatchLength { expected: 1, actual: 0 })
    );
    assert_eq!(
        la.weighted_loss(&[1.0]),
        Err(LongAlignError::MismatchedLossLength { expected: 3, actual: 1 })
    );
    assert!(matches!(
        la.weighted_loss(&[1.0, f64::NAN, 0.0]),
        Err(LongAlignError::NonFiniteLoss { index: 1, .. })
    ));
    assert!(matches!(
        la.weighted_loss(&[f64::INFINITY, 1.0, 0.0]),
        Err(LongAlignError::NonFiniteLoss { index: 0, .. })
    ));

    let json = serde_json::to_string(&la).expect("serialize");
    let decoded: LongAlignLossWeights = serde_json::from_str(&json).expect("deserialize valid");
    assert_eq!(decoded, la);

    // Invalid serde payloads: empty weights, negative, mismatched counts, sum > 1.0, overflow sum.
    for bad in [
        r#"{"weights":[],"num_active_sequences":0,"num_active_tokens":0}"#,
        r#"{"weights":[-0.5,0.5],"num_active_sequences":1,"num_active_tokens":1}"#,
        r#"{"weights":[0.5,0.5],"num_active_sequences":1,"num_active_tokens":1}"#,
        r#"{"weights":[0.8,0.8],"num_active_sequences":1,"num_active_tokens":2}"#,
        r#"{"weights":[1e308,1e308],"num_active_sequences":1,"num_active_tokens":2}"#,
    ] {
        assert!(serde_json::from_str::<LongAlignLossWeights>(bad).is_err());
    }
}
