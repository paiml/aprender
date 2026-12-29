use proptest::prelude::*;

use crate::speculative::{SpeculativeError, SpeculativeModel, TokenProb};

use super::*;

#[test]
fn test_suffix_config_defaults_and_serde() {
    let cfg = SuffixDrafterConfig::default();
    assert_eq!(cfg.max_pattern_len, 32);
    assert_eq!(cfg.max_spec_tokens, 16);
    assert_eq!(cfg.max_history_tokens, 16_384);
    assert_eq!(cfg.min_match_len, 2);
    assert_eq!(cfg.min_frequency, 1);
    assert!((cfg.spec_factor - 1.0).abs() < f32::EPSILON);
    assert!(cfg.validate().is_ok());

    let json = serde_json::to_string(&cfg).expect("serialize");
    let parsed: SuffixDrafterConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(cfg, parsed);
}

#[test]
fn test_suffix_config_validation_refusals() {
    let cases = [
        SuffixDrafterConfig {
            max_pattern_len: 0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            max_spec_tokens: 0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            max_history_tokens: 0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            min_match_len: 0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            max_pattern_len: 4,
            min_match_len: 5,
            ..Default::default()
        },
        SuffixDrafterConfig {
            max_history_tokens: 2,
            min_match_len: 2,
            ..Default::default()
        },
        SuffixDrafterConfig {
            max_history_tokens: 1,
            min_match_len: 2,
            ..Default::default()
        },
        SuffixDrafterConfig {
            min_frequency: 0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            spec_factor: 0.0,
            ..Default::default()
        },
        SuffixDrafterConfig {
            spec_factor: -1.5,
            ..Default::default()
        },
        SuffixDrafterConfig {
            spec_factor: f32::NAN,
            ..Default::default()
        },
        SuffixDrafterConfig {
            spec_factor: f32::INFINITY,
            ..Default::default()
        },
    ];

    for cfg in cases {
        assert!(
            matches!(cfg.validate(), Err(SpeculativeError::InvalidConfig(_))),
            "expected InvalidConfig for {cfg:?}"
        );
        assert!(SuffixDrafter::new(cfg).is_err());
    }
}

#[test]
fn test_greedy_argmax_behavior() {
    assert_eq!(greedy_argmax(&[0.1, 2.5, 1.0]).expect("ok"), 1);
    assert_eq!(greedy_argmax(&[1.0, 3.0, 3.0, 2.0]).expect("ok"), 1);
    assert_eq!(
        greedy_argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).expect("ok"),
        0
    );
    assert_eq!(greedy_argmax(&[f32::NAN, -1.0, f32::NAN]).expect("ok"), 1);
    assert!(greedy_argmax(&[]).is_err());
    assert!(greedy_argmax(&[f32::NAN, f32::NAN]).is_err());
}

#[test]
fn test_default_forward_batch_evaluates_all_prefixes() {
    struct EchoLenModel;

    impl SpeculativeModel for EchoLenModel {
        fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
            Ok(vec![input_ids.len() as f32])
        }

        fn sample(&self, _logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
            Ok(TokenProb::new(0, 0.0))
        }

        fn vocab_size(&self) -> usize {
            1
        }

        fn eos_token(&self) -> u32 {
            0
        }
    }

    let rows = EchoLenModel
        .forward_batch(&[10, 20], &[30, 40])
        .expect("forward_batch");
    assert_eq!(rows, vec![vec![2.0], vec![3.0], vec![4.0]]);
}

#[test]
fn test_suffix_drafter_index_eviction_and_inline_bucket_demotion() {
    let cfg = SuffixDrafterConfig {
        max_history_tokens: 8,
        max_pattern_len: 3,
        min_match_len: 2,
        ..Default::default()
    };
    let mut drafter = SuffixDrafter::new(cfg.clone()).expect("valid");
    assert_eq!(drafter.config(), &cfg);

    // Insert [1, 2, 3, 1, 2, 4] -> suffix [1, 2] promoted to Multi([2, 5]).
    drafter.ingest(&[1, 2, 3, 1, 2, 4]);
    assert_eq!(drafter.history_len(), 6);
    assert!(drafter
        .index
        .values()
        .any(|b| matches!(b, PositionBucket::Multi(_))));

    // Push enough distinct tokens to evict the first occurrence of [1, 2] (demotes to Single),
    // then evict the second occurrence too.
    drafter.ingest(&[10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(drafter.history_len(), cfg.max_history_tokens);
    // All remaining buckets in the distinct window must be inline Single.
    assert!(drafter
        .index
        .values()
        .all(|b| matches!(b, PositionBucket::Single(_))));
    let max_buckets = cfg.max_history_tokens * (cfg.max_pattern_len - cfg.min_match_len + 1);
    assert!(drafter.index_len() <= max_buckets);

    drafter.clear();
    assert_eq!(drafter.history_len(), 0);
    assert_eq!(drafter.index_len(), 0);
}

#[test]
fn test_suffix_drafter_repeated_token_bucket_cap() {
    let mut drafter = SuffixDrafter::with_defaults();
    let repeated = vec![42u32; 16_384];
    drafter.ingest(&repeated);

    assert_eq!(drafter.history_len(), 16_384);
    for bucket in drafter.index.values() {
        let len = match bucket {
            PositionBucket::Single(_) => 1,
            PositionBucket::Multi(q) => q.len(),
        };
        assert!(len <= DEFAULT_MAX_BUCKET_POSITIONS);
    }
}

#[test]
fn test_suffix_drafter_empty_and_short_context_fallback() {
    let mut drafter = SuffixDrafter::with_defaults();
    assert_eq!(drafter.history_len(), 0);
    assert!(drafter.draft(&[]).is_empty());
    assert!(drafter.draft(&[1, 2, 3]).is_empty());

    drafter.ingest(&[10, 20, 30, 40, 50]);
    assert_eq!(drafter.history_len(), 5);
    assert!(drafter.draft(&[]).is_empty());
    assert!(drafter.draft(&[10]).is_empty());
    assert!(drafter.draft(&[99, 98]).is_empty());
}

#[test]
fn test_suffix_drafter_longest_match_selection() {
    let mut drafter = SuffixDrafter::with_defaults();
    drafter.ingest(&[1, 2, 3, 4, 100, 101, 102, 103, 9, 9, 3, 4, 200, 201]);

    let draft = drafter.draft(&[1, 2, 3, 4]);
    assert_eq!(draft, vec![100, 101, 102, 103]);
}

#[test]
fn test_suffix_drafter_frequency_and_recency_tie_breaking() {
    let mut drafter = SuffixDrafter::with_defaults();
    drafter.ingest(&[7, 8, 10, 99, 7, 8, 10, 99, 7, 8, 20]);

    let with_conf = drafter.draft_with_confidence(&[7, 8]);
    assert_eq!(with_conf.len(), 2);
    assert_eq!(with_conf[0].0, 10);
    assert!((with_conf[0].1 - (2.0 / 3.0)).abs() < 1e-6);
    assert_eq!(with_conf[1].0, 99);
    assert!((with_conf[1].1 - 1.0).abs() < 1e-6);

    drafter.ingest(&[7, 8, 20, 77]);
    let tied = drafter.draft_with_confidence(&[7, 8]);
    assert_eq!(tied[0].0, 20);
    assert!((tied[0].1 - 0.5).abs() < 1e-6);
}

#[test]
fn test_suffix_drafter_min_frequency_gating() {
    let cfg = SuffixDrafterConfig {
        min_frequency: 2,
        min_match_len: 2,
        max_pattern_len: 8,
        ..Default::default()
    };
    let mut drafter = SuffixDrafter::new(cfg).expect("valid config");
    drafter.ingest(&[1, 2, 3, 50, 9, 2, 3, 50, 60]);

    let draft = drafter.draft(&[1, 2, 3]);
    assert_eq!(draft, vec![50, 60]);
}

#[test]
fn test_suffix_drafter_spec_factor_scaling_and_cap() {
    let base_seq = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17];

    let mut d_half = SuffixDrafter::new(SuffixDrafterConfig {
        spec_factor: 0.5,
        max_spec_tokens: 16,
        ..Default::default()
    })
    .expect("valid");
    d_half.ingest(&base_seq);
    assert_eq!(d_half.draft(&[1, 2, 3, 4]), vec![10, 11]);

    let mut d_double = SuffixDrafter::new(SuffixDrafterConfig {
        spec_factor: 2.0,
        max_spec_tokens: 5,
        ..Default::default()
    })
    .expect("valid");
    d_double.ingest(&base_seq);
    assert_eq!(d_double.draft(&[1, 2, 3, 4]), vec![10, 11, 12, 13, 14]);

    // Verify f32 decimal scaling avoids f32->f64 widening off-by-1 inflation.
    let d_tenth = SuffixDrafter::new(SuffixDrafterConfig {
        spec_factor: 0.1,
        max_spec_tokens: 16,
        ..Default::default()
    })
    .expect("valid");
    assert_eq!(d_tenth.compute_draft_budget(10), 1);

    let d_one_two = SuffixDrafter::new(SuffixDrafterConfig {
        spec_factor: 1.2,
        max_spec_tokens: 16,
        ..Default::default()
    })
    .expect("valid");
    assert_eq!(d_one_two.compute_draft_budget(5), 6);
}

#[test]
fn test_suffix_drafter_bounded_memory_eviction_drafting() {
    let cfg = SuffixDrafterConfig {
        max_history_tokens: 64,
        max_pattern_len: 8,
        min_match_len: 2,
        ..Default::default()
    };
    let mut drafter = SuffixDrafter::new(cfg.clone()).expect("valid");

    drafter.ingest(&[9001, 9002, 9003, 9004]);
    assert_eq!(drafter.draft(&[9001, 9002]), vec![9003, 9004]);

    let stream: Vec<u32> = (1..=160).collect();
    drafter.ingest(&stream);

    assert_eq!(drafter.history_len(), cfg.max_history_tokens);
    assert!(drafter.draft(&[9001, 9002]).is_empty());
    assert_eq!(drafter.draft(&[150, 151]), vec![152, 153]);
}

#[test]
fn test_suffix_drafter_huge_spec_budget_no_oom_or_roundup() {
    let cfg_max = SuffixDrafterConfig {
        max_spec_tokens: usize::MAX,
        spec_factor: f32::MAX,
        ..Default::default()
    };
    let mut drafter_max = SuffixDrafter::new(cfg_max).expect("valid config");
    drafter_max.ingest(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(drafter_max.compute_draft_budget(2), usize::MAX);
    assert_eq!(drafter_max.draft(&[1, 2]), vec![3, 4, 5, 6]);

    let cfg_odd = SuffixDrafterConfig {
        max_spec_tokens: 16_777_219,
        spec_factor: f32::MAX,
        ..Default::default()
    };
    let drafter_odd = SuffixDrafter::new(cfg_odd).expect("valid config");
    assert_eq!(drafter_odd.compute_draft_budget(4), 16_777_219);
}

#[test]
fn test_suffix_drafter_repeated_token_draft_bounded_scan() {
    let mut drafter = SuffixDrafter::with_defaults();
    drafter.ingest(&vec![42u32; 16_384]);

    let query = vec![42u32; 32];
    assert_eq!(drafter.draft(&query), vec![42u32; 16]);
    for bucket in drafter.index.values() {
        assert!(bucket.len() <= DEFAULT_MAX_BUCKET_POSITIONS);
    }
}

proptest! {
    #[test]
    fn prop_suffix_drafter_bounded_memory_and_valid_confidence(
        max_history in 4usize..32,
        max_pattern in 2usize..10,
        max_spec in 1usize..8,
        tokens in proptest::collection::vec(0u32..16, 1..120),
        query in proptest::collection::vec(0u32..16, 0..16),
    ) {
        let cfg = SuffixDrafterConfig {
            max_pattern_len: max_pattern,
            max_spec_tokens: max_spec,
            max_history_tokens: max_history,
            min_match_len: 1,
            min_frequency: 1,
            spec_factor: 1.0,
        };
        let mut drafter = SuffixDrafter::new(cfg).expect("valid config");
        drafter.ingest(&tokens);

        prop_assert!(drafter.history_len() <= max_history);
        let max_buckets = max_history * max_pattern;
        prop_assert!(drafter.index_len() <= max_buckets);

        let drafted = drafter.draft_with_confidence(&query);
        prop_assert!(drafted.len() <= max_spec);
        for &(_, conf) in &drafted {
            prop_assert!(conf > 0.0 && conf <= 1.0);
        }
    }
}
