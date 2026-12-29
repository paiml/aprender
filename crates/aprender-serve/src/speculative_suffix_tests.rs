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
