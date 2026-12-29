use super::block_packing::{BlockPackingError, PackableSequence, MAX_DENSE_MASK_TOKENS};
use super::cu_seqlens_packer::{CuSeqlensPacker, OverflowPolicy};

fn seq(tokens: &[u32]) -> PackableSequence {
    PackableSequence::from_tokens(tokens.to_vec()).expect("non-empty test sequence")
}

#[test]
fn ffd_packing_deterministic_tie_breaking_and_efficiency() {
    let packer = CuSeqlensPacker::new(8).expect("valid max_seq_len");
    let inputs = vec![
        seq(&[10, 11, 12]),
        seq(&[20, 21, 22, 23, 24]),
        seq(&[30, 31, 32]),
        seq(&[40, 41]),
        seq(&[50, 51, 52, 53, 54]),
    ];

    let windows = packer.pack(&inputs).expect("valid batch must pack");
    assert_eq!(windows.len(), 3);

    assert_eq!(windows[0].seq_indices(), &[1, 0]);
    assert_eq!(windows[0].cu_seqlens(), &[0, 5, 8]);
    assert_eq!(windows[0].max_seqlen(), 5);
    assert!((windows[0].packing_efficiency() - 1.0).abs() < 1e-12);

    assert_eq!(windows[1].seq_indices(), &[4, 2]);
    assert_eq!(windows[1].cu_seqlens(), &[0, 5, 8]);
    assert_eq!(windows[1].max_seqlen(), 5);
    assert!((windows[1].packing_efficiency() - 1.0).abs() < 1e-12);

    assert_eq!(windows[2].seq_indices(), &[3]);
    assert_eq!(windows[2].cu_seqlens(), &[0, 2]);
    assert_eq!(windows[2].max_seqlen(), 2);
    assert!((windows[2].packing_efficiency() - 0.25).abs() < 1e-12);

    for window in &windows {
        window.validate().expect("packed window must satisfy all invariants");
    }
}

#[test]
fn position_ids_reset_and_sequence_ids_match_cu_seqlens() {
    let packer = CuSeqlensPacker::new(10).expect("valid capacity");
    let inputs = vec![seq(&[1, 2, 3]), seq(&[4, 5, 6, 7]), seq(&[8, 9])];

    let windows = packer.pack(&inputs).expect("pack succeeds");
    assert_eq!(windows.len(), 1);
    let w = &windows[0];

    assert_eq!(w.cu_seqlens(), &[0, 4, 7, 9]);
    assert_eq!(w.position_ids(), &[0, 1, 2, 3, 0, 1, 2, 0, 1]);
    assert_eq!(w.sequence_ids().expect("valid seq ids"), vec![0, 0, 0, 0, 1, 1, 1, 2, 2]);
    assert_eq!(
        w.labels(),
        &[Some(5), Some(6), Some(7), None, Some(2), Some(3), None, Some(9), None]
    );
}

#[test]
fn block_diagonal_causal_mask_zero_cross_sequence_leakage_and_size_guard() {
    let packer = CuSeqlensPacker::new(6).expect("valid capacity");
    let inputs = vec![seq(&[10, 11, 12]), seq(&[20, 21]), seq(&[30])];

    let windows = packer.pack(&inputs).expect("pack succeeds");
    let w = &windows[0];
    let total = w.total_tokens();
    let seq_ids = w.sequence_ids().expect("valid seq ids");
    let mask = w.block_diagonal_causal_mask().expect("small mask succeeds");
    assert_eq!(mask.len(), total * total);

    for q in 0..total {
        for k in 0..total {
            let allowed = mask[q * total + k];
            let same_seq = seq_ids[q] == seq_ids[k];
            assert_eq!(allowed, same_seq && k <= q);
        }
    }

    let big_len = MAX_DENSE_MASK_TOKENS + 1;
    let big_packer = CuSeqlensPacker::new(big_len).expect("valid capacity");
    let big_seq = PackableSequence::from_tokens(vec![1; big_len]).expect("valid seq");
    let big_windows = big_packer.pack(&[big_seq]).expect("packs");
    assert_eq!(
        big_windows[0].block_diagonal_causal_mask(),
        Err(BlockPackingError::MaskTooLarge { tokens: big_len, max_tokens: MAX_DENSE_MASK_TOKENS })
    );
}

#[test]
fn overflow_policy_reject_and_truncate() {
    let oversized = vec![seq(&[1, 2, 3, 4, 5])];

    let reject_packer = CuSeqlensPacker::new(3).expect("valid capacity");
    assert_eq!(
        reject_packer.pack(&oversized),
        Err(BlockPackingError::SequenceTooLong { index: 0, len: 5, max_seq_len: 3 })
    );

    let trunc_packer =
        CuSeqlensPacker::with_overflow_policy(3, OverflowPolicy::Truncate).expect("valid capacity");
    let windows = trunc_packer.pack(&oversized).expect("truncate accepts oversized");
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].input_ids(), &[1, 2, 3]);
    assert_eq!(windows[0].labels(), &[Some(2), Some(3), Some(4)]);
    assert_eq!(windows[0].position_ids(), &[0, 1, 2]);
    assert_eq!(windows[0].cu_seqlens(), &[0, 3]);
    assert_eq!(windows[0].max_seqlen(), 3);
}

#[test]
fn invalid_packer_bounds_and_serde_zero_max_seq_len_refused() {
    assert_eq!(
        CuSeqlensPacker::new(0),
        Err(BlockPackingError::InvalidMaxSeqLen { max_seq_len: 0 })
    );
    if let Some(above_u32) = (u32::MAX as usize).checked_add(1) {
        assert_eq!(
            CuSeqlensPacker::new(above_u32),
            Err(BlockPackingError::InvalidMaxSeqLen { max_seq_len: above_u32 })
        );
    }

    let packer = CuSeqlensPacker::new(8).expect("valid capacity");
    assert_eq!(packer.pack(&[]), Err(BlockPackingError::EmptyBatch));

    let json = serde_json::to_string(&packer).expect("serialize");
    let roundtrip: CuSeqlensPacker = serde_json::from_str(&json).expect("deserialize valid");
    assert_eq!(roundtrip, packer);

    assert!(serde_json::from_str::<CuSeqlensPacker>(
        r#"{"max_seq_len":0,"overflow_policy":"Truncate"}"#
    )
    .is_err());
    assert!(serde_json::from_str::<CuSeqlensPacker>(
        r#"{"max_seq_len":0,"overflow_policy":"Reject"}"#
    )
    .is_err());
}
