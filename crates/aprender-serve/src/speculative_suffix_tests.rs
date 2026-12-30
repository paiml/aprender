use std::cell::Cell;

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

struct PatternTargetModel {
    vocab_size: usize,
    eos_token: u32,
    script: Vec<u32>,
    prompt_len: usize,
    forward_calls: Cell<usize>,
}

impl PatternTargetModel {
    fn new(vocab_size: usize, eos_token: u32, prompt_len: usize, script: Vec<u32>) -> Self {
        Self {
            vocab_size,
            eos_token,
            script,
            prompt_len,
            forward_calls: Cell::new(0),
        }
    }

    fn forward_calls(&self) -> usize {
        self.forward_calls.get()
    }

    fn logits_for_prefix(&self, input_ids: &[u32]) -> Vec<f32> {
        let mut logits = vec![-10.0f32; self.vocab_size];
        let offset = input_ids.len().saturating_sub(self.prompt_len);
        let next_tok = self.script.get(offset).copied().unwrap_or(self.eos_token);
        if let Some(slot) = logits.get_mut(next_tok as usize) {
            *slot = 10.0;
        }
        logits
    }
}

impl SpeculativeModel for PatternTargetModel {
    fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
        self.forward_calls.set(self.forward_calls.get() + 1);
        Ok(self.logits_for_prefix(input_ids))
    }

    fn forward_batch(
        &self,
        context: &[u32],
        draft_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
        self.forward_calls.set(self.forward_calls.get() + 1);
        let mut all_logits = Vec::with_capacity(draft_tokens.len() + 1);
        let mut prefix = Vec::with_capacity(context.len() + draft_tokens.len());
        prefix.extend_from_slice(context);
        all_logits.push(self.logits_for_prefix(&prefix));
        for &tok in draft_tokens {
            prefix.push(tok);
            all_logits.push(self.logits_for_prefix(&prefix));
        }
        Ok(all_logits)
    }

    fn sample(&self, logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
        Ok(TokenProb::new(greedy_argmax(logits)?, 0.0))
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token(&self) -> u32 {
        self.eos_token
    }
}

struct ContextHashTargetModel {
    vocab_size: usize,
    eos_token: u32,
    table: Vec<u32>,
}

impl ContextHashTargetModel {
    fn logits_for(&self, input_ids: &[u32]) -> Vec<f32> {
        let mut logits = vec![-5.0f32; self.vocab_size];
        let last = input_ids.last().copied().unwrap_or(0) as usize;
        let prev = input_ids
            .len()
            .checked_sub(2)
            .and_then(|i| input_ids.get(i))
            .copied()
            .unwrap_or(0) as usize;
        let idx = (last.wrapping_mul(31).wrapping_add(prev)) % self.table.len();
        let next_tok = self.table[idx] % (self.vocab_size as u32);
        logits[next_tok as usize] = 5.0;
        logits
    }
}

impl SpeculativeModel for ContextHashTargetModel {
    fn forward(&self, input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
        Ok(self.logits_for(input_ids))
    }

    fn sample(&self, logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
        Ok(TokenProb::new(greedy_argmax(logits)?, 0.0))
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token(&self) -> u32 {
        self.eos_token
    }
}

fn greedy_reference<T: SpeculativeModel>(
    target: &T,
    prompt: &[u32],
    max_tokens: usize,
) -> Result<Vec<u32>, SpeculativeError> {
    let mut ctx = prompt.to_vec();
    let mut out = Vec::with_capacity(max_tokens);
    let eos = target.eos_token();

    while out.len() < max_tokens {
        let logits = target.forward(&ctx)?;
        let tok = greedy_argmax(&logits)?;
        ctx.push(tok);
        out.push(tok);
        if tok == eos {
            break;
        }
    }
    Ok(out)
}

#[test]
fn test_suffix_speculative_decoder_repetitive_json_equivalence_and_high_acceptance() {
    let record: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    let mut prompt = Vec::new();
    prompt.extend_from_slice(&record);
    prompt.extend_from_slice(&record);

    let mut script = Vec::new();
    for _ in 0..6 {
        script.extend_from_slice(&record);
    }
    script.push(0);

    let max_tokens = script.len();
    let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
    let expected = greedy_reference(&ref_model, &prompt, max_tokens).expect("reference");
    let ref_forwards = ref_model.forward_calls();

    let target = PatternTargetModel::new(64, 0, prompt.len(), script);
    let cfg = SuffixDrafterConfig {
        max_pattern_len: 16,
        max_spec_tokens: 12,
        min_match_len: 2,
        spec_factor: 1.0,
        ..Default::default()
    };
    let mut decoder = SuffixSpeculativeDecoder::new(target, cfg).expect("decoder");
    let actual = decoder.generate(&prompt, max_tokens).expect("generate");

    assert_eq!(actual, expected);
    assert!(decoder.stats().acceptance_rate > 0.70);
    assert!(decoder.target().forward_calls() < ref_forwards);
}

#[test]
fn test_suffix_speculative_decoder_mismatch_still_bit_identical() {
    let prompt = vec![5, 6, 7, 8, 5, 6, 7, 8, 5, 6];
    let script = vec![30, 31, 32, 33, 34, 35, 36, 37, 0];

    let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
    let expected = greedy_reference(&ref_model, &prompt, 20).expect("reference");

    let target = PatternTargetModel::new(64, 0, prompt.len(), script);
    let mut decoder =
        SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");
    let actual = decoder.generate(&prompt, 20).expect("generate");

    assert_eq!(actual, expected);
}

#[test]
fn test_suffix_speculative_decoder_eos_and_edge_budgets() {
    let prompt = vec![1, 2, 3, 4, 1, 2];
    let script = vec![3, 4, 0, 99, 98, 97];

    let target = PatternTargetModel::new(128, 0, prompt.len(), script);
    let mut decoder =
        SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");

    assert!(decoder.generate(&prompt, 0).expect("zero").is_empty());

    decoder.reset();
    assert_eq!(decoder.drafter().history_len(), 0);
    assert_eq!(decoder.stats().iterations, 0);

    let one = decoder.generate(&prompt, 1).expect("one");
    assert_eq!(one, vec![3]);

    decoder.reset();
    let full = decoder.generate(&prompt, 16).expect("full");
    assert_eq!(full, vec![3, 4, 0]);
}

#[test]
fn test_suffix_speculative_decoder_sql_varying_ids_equivalence_and_acceptance() {
    let prefix_tokens: Vec<u32> = (10..20).collect();
    let suffix_tokens: Vec<u32> = (20..34).collect();

    let mut prompt = Vec::new();
    for id in 40..42 {
        prompt.extend_from_slice(&prefix_tokens);
        prompt.push(id);
        prompt.extend_from_slice(&suffix_tokens);
    }

    let mut script = Vec::new();
    for id in 42..48 {
        script.extend_from_slice(&prefix_tokens);
        script.push(id);
        script.extend_from_slice(&suffix_tokens);
    }
    script.push(0);

    let max_tokens = script.len();
    let ref_model = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
    let expected = greedy_reference(&ref_model, &prompt, max_tokens).expect("reference");
    let ref_forwards = ref_model.forward_calls();

    let target = PatternTargetModel::new(64, 0, prompt.len(), script);
    let cfg = SuffixDrafterConfig {
        max_pattern_len: 16,
        max_spec_tokens: 6,
        min_match_len: 2,
        spec_factor: 1.0,
        ..Default::default()
    };
    let mut decoder = SuffixSpeculativeDecoder::new(target, cfg).expect("decoder");
    let actual = decoder.generate(&prompt, max_tokens).expect("generate");

    assert_eq!(actual, expected);
    assert!(decoder.stats().acceptance_rate > 0.70);
    assert!(decoder.target().forward_calls() * 2 < ref_forwards);
}

#[test]
fn test_suffix_speculative_decoder_error_propagation_and_reset_stats() {
    struct BadBatchModel;

    impl SpeculativeModel for BadBatchModel {
        fn forward(&self, _input_ids: &[u32]) -> Result<Vec<f32>, SpeculativeError> {
            Err(SpeculativeError::TargetModelError(
                "single forward failed".to_string(),
            ))
        }

        fn forward_batch(
            &self,
            _context: &[u32],
            _draft_tokens: &[u32],
        ) -> Result<Vec<Vec<f32>>, SpeculativeError> {
            Ok(vec![vec![1.0, 0.0]])
        }

        fn sample(&self, _logits: &[f32]) -> Result<TokenProb, SpeculativeError> {
            Ok(TokenProb::new(0, 0.0))
        }

        fn vocab_size(&self) -> usize {
            2
        }

        fn eos_token(&self) -> u32 {
            0
        }
    }

    let mut decoder = SuffixSpeculativeDecoder::new(BadBatchModel, SuffixDrafterConfig::default())
        .expect("decoder");
    // Error must propagate directly without double-wrapping TargetModelError.
    let err = decoder.decode_step(&[1, 2], 4).expect_err("forward error");
    assert_eq!(err.to_string(), "Target model error: single forward failed");

    decoder.drafter_mut().ingest(&[1, 2, 3, 4]);
    assert!(matches!(
        decoder.decode_step(&[1, 2], 4),
        Err(SpeculativeError::TargetModelError(_))
    ));

    let hist_before = decoder.drafter().history_len();
    decoder.reset_stats();
    assert_eq!(decoder.drafter().history_len(), hist_before);
    assert_eq!(decoder.stats().iterations, 0);
}

#[test]
fn test_suffix_speculative_decoder_huge_max_tokens_with_eos() {
    let prompt = vec![1, 2, 3, 4, 1, 2];
    let script = vec![3, 4, 5, 0];

    let target = PatternTargetModel::new(64, 0, prompt.len(), script.clone());
    let mut decoder =
        SuffixSpeculativeDecoder::new(target, SuffixDrafterConfig::default()).expect("decoder");

    let out = decoder.generate(&prompt, usize::MAX).expect("generate");
    assert_eq!(out, script);
}

proptest! {
    #[test]
    fn prop_suffix_decoder_always_bit_identical_to_greedy(
        prompt in proptest::collection::vec(1u32..12, 1..20),
        table in proptest::collection::vec(0u32..12, 8..32),
        max_tokens in 0usize..24,
    ) {
        let vocab_size = 12;
        let eos_token = 0;

        let ref_target = ContextHashTargetModel {
            vocab_size,
            eos_token,
            table: table.clone(),
        };
        let expected = greedy_reference(&ref_target, &prompt, max_tokens).expect("ref");

        let spec_target = ContextHashTargetModel {
            vocab_size,
            eos_token,
            table,
        };
        let cfg = SuffixDrafterConfig {
            max_pattern_len: 8,
            max_spec_tokens: 6,
            max_history_tokens: 64,
            min_match_len: 2,
            min_frequency: 1,
            spec_factor: 1.0,
        };
        let mut decoder = SuffixSpeculativeDecoder::new(spec_target, cfg).expect("decoder");
        let actual = decoder.generate(&prompt, max_tokens).expect("spec");

        prop_assert_eq!(actual, expected);
    }
}
