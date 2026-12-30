use super::block_packing::{
    BlockPackedSequence, BlockPackingError, PackableSequence, PackedWindowParts,
};

#[test]
fn from_tokens_pre_shifts_causal_lm_labels_without_boundary_leakage() {
    let seq = PackableSequence::from_tokens(vec![10, 20, 30, 40]).expect("valid sequence");
    assert_eq!(seq.input_ids(), &[10, 20, 30, 40]);
    assert_eq!(seq.labels(), &[Some(20), Some(30), Some(40), None]);
    assert_eq!(seq.len(), 4);
    assert!(!seq.is_empty());

    let single = PackableSequence::from_tokens(vec![99]).expect("single token valid");
    assert_eq!(single.labels(), &[None]);
}

#[test]
fn packable_sequence_refuses_empty_and_mismatched_and_invalid_serde() {
    assert_eq!(
        PackableSequence::new(vec![], vec![]),
        Err(BlockPackingError::EmptySequence { index: 0 })
    );
    assert_eq!(
        PackableSequence::new(vec![1, 2], vec![Some(2)]),
        Err(BlockPackingError::MismatchedLabels { index: 0, input_len: 2, label_len: 1 })
    );
    assert_eq!(
        PackableSequence::from_tokens(vec![]),
        Err(BlockPackingError::EmptySequence { index: 0 })
    );

    assert!(serde_json::from_str::<PackableSequence>(r#"{"input_ids":[],"labels":[]}"#).is_err());
    assert!(
        serde_json::from_str::<PackableSequence>(r#"{"input_ids":[1,2],"labels":[2]}"#).is_err()
    );

    let valid = PackableSequence::from_tokens(vec![5, 6, 7]).expect("valid");
    let json = serde_json::to_string(&valid).expect("serialize");
    let decoded: PackableSequence = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, valid);
}

#[test]
fn block_packed_sequence_validates_all_coupled_invariants_and_serde() {
    let valid_parts = PackedWindowParts {
        input_ids: vec![1, 2, 3, 4, 5],
        labels: vec![Some(2), Some(3), None, Some(5), None],
        position_ids: vec![0, 1, 2, 0, 1],
        cu_seqlens: vec![0, 3, 5],
        max_seqlen: 3,
        capacity: 8,
        seq_indices: vec![1, 0],
    };
    let packed = BlockPackedSequence::try_from(valid_parts).expect("valid packed window");
    assert_eq!(packed.total_tokens(), 5);
    assert_eq!(packed.num_sequences(), 2);
    assert_eq!(packed.max_seqlen(), 3);
    assert_eq!(packed.capacity(), 8);
    assert_eq!(packed.seq_indices(), &[1, 0]);
    assert!((packed.packing_efficiency() - 0.625).abs() < 1e-12);

    let json = serde_json::to_string(&packed).expect("serialize");
    let roundtrip: BlockPackedSequence = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(roundtrip, packed);

    // Duplicate seq_indices, wrong seq_indices len, non-monotonic cu_seqlens, out-of-bounds
    // cu_seqlens, non-resetting position_ids, and max_seqlen mismatch must all fail closed.
    let invalid_cases = [
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 0, 1],
            cu_seqlens: vec![0, 2, 4],
            max_seqlen: 2,
            capacity: 4,
            seq_indices: vec![0, 0],
        },
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 0, 1],
            cu_seqlens: vec![0, 2, 4],
            max_seqlen: 2,
            capacity: 4,
            seq_indices: vec![0],
        },
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 0, 1],
            cu_seqlens: vec![0, 2, 2],
            max_seqlen: 2,
            capacity: 4,
            seq_indices: vec![0, 1],
        },
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 0, 1],
            cu_seqlens: vec![0, 2, 5],
            max_seqlen: 3,
            capacity: 4,
            seq_indices: vec![0, 1],
        },
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 2, 3],
            cu_seqlens: vec![0, 2, 4],
            max_seqlen: 2,
            capacity: 4,
            seq_indices: vec![0, 1],
        },
        PackedWindowParts {
            input_ids: vec![1, 2, 3, 4],
            labels: vec![Some(2), None, Some(4), None],
            position_ids: vec![0, 1, 0, 1],
            cu_seqlens: vec![0, 2, 4],
            max_seqlen: 3,
            capacity: 4,
            seq_indices: vec![0, 1],
        },
    ];
    for case in invalid_cases {
        assert!(BlockPackedSequence::try_from(case).is_err());
    }

    let bad_start = r#"{"input_ids":[1,2],"labels":[2,null],"position_ids":[0,1],"cu_seqlens":[1,2],"max_seqlen":1,"capacity":2,"seq_indices":[0]}"#;
    assert!(serde_json::from_str::<BlockPackedSequence>(bad_start).is_err());

    let overflow_cap = r#"{"input_ids":[1,2,3],"labels":[2,3,null],"position_ids":[0,1,2],"cu_seqlens":[0,3],"max_seqlen":3,"capacity":2,"seq_indices":[0]}"#;
    assert!(serde_json::from_str::<BlockPackedSequence>(overflow_cap).is_err());
}
