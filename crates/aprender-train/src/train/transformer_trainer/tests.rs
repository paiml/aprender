//! Tests for transformer trainer module

use super::*;
use crate::transformer::{Transformer, TransformerConfig};

#[test]
fn test_transformer_train_config_new() {
    let model_config = TransformerConfig::tiny();
    let config = TransformerTrainConfig::new(model_config.clone());

    assert_eq!(config.model_config.hidden_size, model_config.hidden_size);
    assert!(!config.checkpoint_config.enabled);
    assert!(!config.precision_config.is_mixed());
}

#[test]
fn test_transformer_train_config_with_checkpointing() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_checkpointing(4);

    assert!(config.checkpoint_config.enabled);
    assert_eq!(config.checkpoint_config.num_segments, 4);
}

#[test]
fn test_transformer_train_config_with_bf16() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_bf16();

    assert!(config.precision_config.is_mixed());
}

#[test]
fn test_transformer_train_config_with_fp16() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_fp16();

    assert!(config.precision_config.is_mixed());
    assert!(config.precision_config.dynamic_scaling);
}

#[test]
fn test_transformer_train_config_builders() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_max_seq_len(1024)
        .with_accumulation_steps(4)
        .with_warmup_steps(100)
        .with_lr(0.0001)
        .with_grad_clip(1.0);

    assert_eq!(config.max_seq_len, 1024);
    assert_eq!(config.accumulation_steps, 4);
    assert_eq!(config.warmup_steps, 100);
}

#[test]
fn test_ent_263_quantize_nf4_default_false() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(!config.quantize_nf4);
    assert!(!config.is_nf4());
}

#[test]
fn test_ent_263_quantize_nf4_builder() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_quantize_nf4(true)
        .with_lora(16, 32.0, vec!["q_proj".into(), "v_proj".into()]);
    assert!(config.quantize_nf4);
    assert!(config.is_nf4());
    assert!(config.is_lora());
}

#[test]
fn test_ent_263_quantize_nf4_requires_lora() {
    // NF4 without LoRA: quantize_nf4 is set but is_lora() is false
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_quantize_nf4(true);
    assert!(config.quantize_nf4);
    assert!(config.is_nf4());
    assert!(!config.is_lora());
    // The actual code checks quantize_nf4 && is_lora() for NF4 path
}

#[test]
fn test_lm_batch_from_sequences() {
    let sequences = vec![vec![0, 1, 2, 3, 4], vec![0, 5, 6, 7]];

    let batch = LMBatch::from_sequences(&sequences, 99, 100);

    assert_eq!(batch.batch_size, 2);
    assert_eq!(batch.seq_len, 4); // max_len - 1 = 5 - 1 = 4
}

#[test]
fn test_lm_batch_single() {
    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);

    assert_eq!(batch.batch_size, 1);
    assert_eq!(batch.seq_len, 3);
    assert_eq!(batch.num_tokens(), 3);
}

#[test]
fn test_lm_batch_get_input() {
    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);

    let input = batch.get_input(0).expect("operation should succeed");
    assert_eq!(input, &[1, 2, 3]);

    assert!(batch.get_input(1).is_none());
}

#[test]
fn test_lm_batch_get_target() {
    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);

    let target = batch.get_target(0).expect("operation should succeed");
    assert_eq!(target, &[2, 3, 4]);
}

#[test]
fn test_lm_batch_empty() {
    let batch = LMBatch::from_sequences(&[], 0, 1);
    assert_eq!(batch.batch_size, 0);
    assert_eq!(batch.num_tokens(), 0);
}

#[test]
fn test_transformer_trainer_new() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);

    assert_eq!(trainer.step(), 0);
    assert!(!trainer.is_mixed_precision());
    assert!(!trainer.is_checkpointing());
}

#[test]
fn test_transformer_trainer_forward_single() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);

    let input_ids = vec![1, 2, 3];
    let target_ids = vec![2, 3, 4];

    let (loss, _loss_tensor, logits) = trainer.forward_single(&input_ids, &target_ids);

    assert!(loss > 0.0);
    assert!(loss.is_finite());
    assert_eq!(logits.len(), 3 * trainer.model().config().vocab_size);
}

#[test]
fn test_transformer_trainer_train_batch() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
    let loss = trainer.train_batch(&batch);

    assert!(loss > 0.0);
    assert!(loss.is_finite());
    assert_eq!(trainer.step(), 1);
}

#[test]
fn test_transformer_trainer_train_epoch() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    let batches = vec![
        LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]),
        LMBatch::single(vec![5, 6, 7], vec![6, 7, 8]),
    ];

    let avg_loss = trainer.train_epoch(&batches);

    assert!(avg_loss > 0.0);
    assert_eq!(trainer.step(), 2);
}

#[test]
fn test_transformer_trainer_epoch_with_callback() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    let batches = vec![
        LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]),
        LMBatch::single(vec![5, 6, 7], vec![6, 7, 8]),
    ];

    let mut callback_calls = Vec::new();
    let avg_loss = trainer.train_epoch_with_callback(&batches, |batch_idx, loss, _trainer| {
        callback_calls.push((batch_idx, loss));
    });

    assert!(avg_loss > 0.0);
    assert_eq!(callback_calls.len(), 2);
    assert_eq!(callback_calls[0].0, 0);
    assert_eq!(callback_calls[1].0, 1);
    assert!(callback_calls[0].1 > 0.0);
    assert!(callback_calls[1].1 > 0.0);
}

#[test]
fn test_transformer_trainer_empty_epoch() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    let avg_loss = trainer.train_epoch(&[]);
    assert_eq!(avg_loss, 0.0);
}

#[test]
fn test_transformer_trainer_with_accumulation() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_accumulation_steps(2);
    let mut trainer = TransformerTrainer::new(config);

    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);

    // First batch - no step yet
    trainer.train_batch(&batch);
    assert_eq!(trainer.step(), 0);

    // Second batch - step occurs
    trainer.train_batch(&batch);
    assert_eq!(trainer.step(), 1);
}

#[test]
fn test_transformer_trainer_max_steps_stops_early() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_max_steps(3);
    let mut trainer = TransformerTrainer::new(config);

    let batches = vec![
        LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]),
        LMBatch::single(vec![5, 6, 7], vec![6, 7, 8]),
        LMBatch::single(vec![1, 3, 5], vec![3, 5, 7]),
        LMBatch::single(vec![2, 4, 6], vec![4, 6, 8]),
        LMBatch::single(vec![10, 11, 12], vec![11, 12, 13]),
    ];

    // Epoch 1: should process 3 batches then stop (max_steps=3)
    trainer.train_epoch(&batches);
    assert_eq!(trainer.step(), 3);
    assert!(trainer.reached_max_steps());

    // Epoch 2: should process 0 batches (already at max_steps)
    trainer.train_epoch(&batches);
    assert_eq!(trainer.step(), 3);
}

#[test]
fn test_transformer_trainer_max_steps_none_runs_all() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    let batches = vec![
        LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]),
        LMBatch::single(vec![5, 6, 7], vec![6, 7, 8]),
    ];

    trainer.train_epoch(&batches);
    assert_eq!(trainer.step(), 2);
    assert!(!trainer.reached_max_steps());
}

#[test]
fn test_transformer_trainer_warmup_lr() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_lr(0.001)
        .with_warmup_steps(100);
    let mut trainer = TransformerTrainer::new(config);

    // At step 0, LR should be 0
    assert_eq!(trainer.current_lr(), 0.0);

    // Train to advance step
    let batch = LMBatch::single(vec![1, 2], vec![2, 3]);
    trainer.train_batch(&batch);

    // At step 1, LR should be 0.001 * 1/100 = 0.00001
    let lr = trainer.current_lr();
    assert!(lr > 0.0);
    assert!(lr < 0.001);
}

#[test]
fn test_perplexity() {
    let loss = 2.0;
    let ppl = perplexity(loss);
    assert!((ppl - loss.exp()).abs() < 1e-6);
}

#[test]
fn test_tokens_per_second() {
    let tps = tokens_per_second(1000, 2.0);
    assert_eq!(tps, 500.0);
}

#[test]
fn test_transformer_trainer_grad_scaler_stats() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_fp16();
    let trainer = TransformerTrainer::new(config);

    let (scale, overflows, successes) = trainer.grad_scaler_stats();
    assert!(scale > 0.0);
    assert_eq!(overflows, 0);
    assert_eq!(successes, 0);
}

#[test]
fn test_transformer_trainer_with_model() {
    let model_config = TransformerConfig::tiny();
    let model = Transformer::new(&model_config);
    let config = TransformerTrainConfig::new(model_config);
    let trainer = TransformerTrainer::with_model(model, config);

    assert_eq!(trainer.step(), 0);
}

#[test]
fn test_lm_batch_shift_correctness() {
    // Verify that input/target shift is correct for causal LM
    let sequences = vec![vec![100, 1, 2, 3, 200]]; // BOS, tokens, EOS
    let batch = LMBatch::from_sequences(&sequences, 0, 200);

    let input = batch.get_input(0).expect("operation should succeed");
    let target = batch.get_target(0).expect("operation should succeed");

    // Input should be [BOS, 1, 2, 3]
    assert_eq!(input[0], 100); // BOS
    assert_eq!(input[1], 1);
    assert_eq!(input[2], 2);
    assert_eq!(input[3], 3);

    // Target should be [1, 2, 3, EOS]
    assert_eq!(target[0], 1);
    assert_eq!(target[1], 2);
    assert_eq!(target[2], 3);
    assert_eq!(target[3], 200); // EOS
}

// =========================================================================
// FALSIFY-ALBOR-038: Training must modify model weights
//
// Root cause: RMSNorm::forward_batched() created tensors with no backward op,
// blocking all gradient flow through the model. The optimizer never received
// gradients, so weights remained at initialization values.
//
// This test verifies the end-to-end fix: forward → backward → optimizer → save
// produces weights that differ from initialization.
// =========================================================================

/// FALSIFY-ALBOR-038: Training step must change model weights
#[test]
fn falsify_alb038_training_changes_weights() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    // Snapshot initial weights
    let init_params: Vec<Vec<f32>> =
        trainer.model().parameters().iter().map(|p| p.data().to_vec()).collect();

    // Train for several steps
    let batch = LMBatch::single(vec![1, 2, 3, 4], vec![2, 3, 4, 5]);
    for _ in 0..5 {
        trainer.train_batch(&batch);
    }

    // Check that at least some weights changed
    let final_params: Vec<Vec<f32>> =
        trainer.model().parameters().iter().map(|p| p.data().to_vec()).collect();

    let mut changed_count = 0;
    for (i, (init, final_p)) in init_params.iter().zip(final_params.iter()).enumerate() {
        if init == final_p {
            // Log which parameter didn't change (for debugging)
            eprintln!(
                "ALB-038 WARNING: parameter {i} unchanged after training (len={})",
                init.len()
            );
        } else {
            changed_count += 1;
        }
    }

    assert!(
        changed_count > 0,
        "FALSIFIED ALB-038: No model weights changed after 5 training steps. \
         All {} parameters remained at initialization values.",
        init_params.len()
    );

    // Specifically check FFN weights (these must change with working norm backward)
    // Parameters order: embed, norm, [per layer: input_norm, post_attn_norm, q, k, v, o, gate, up, down]
    // For tiny config with 2 layers: embed(0), norm(1), then per layer 9 params each
    // FFN gate_proj for layer 0 is at index 2 + 0*9 + 6 = 8
    let num_params = init_params.len();
    if num_params > 8 {
        assert_ne!(
            init_params[8], final_params[8],
            "FALSIFIED ALB-038: FFN gate_proj (param 8) unchanged — norm backward broken"
        );
    }
}

/// FALSIFY-ALBOR-038: Saved weights must differ from initialization
#[test]
fn falsify_alb038_saved_weights_differ_from_init() {
    use tempfile::NamedTempFile;

    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let mut trainer = TransformerTrainer::new(config);

    // Snapshot init weights for comparison
    let init_embed = trainer.model().embed_tokens.weight.data().to_vec();

    // Train
    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
    for _ in 0..5 {
        trainer.train_batch(&batch);
    }

    // Save to temp file
    let temp = NamedTempFile::new().expect("temp file creation should succeed");
    trainer.save(temp.path(), "alb038-test", "test").expect("save should succeed");

    // Load back and verify weights differ from init
    let data = std::fs::read(temp.path()).expect("file read should succeed");
    let loaded = safetensors::SafeTensors::deserialize(&data).expect("load should succeed");

    let saved_embed = loaded.tensor("model.embed_tokens.weight").expect("tensor exists");
    let saved_data: &[f32] = bytemuck::cast_slice(saved_embed.data());

    // Saved embed weights must differ from init
    assert_ne!(
        saved_data,
        &init_embed[..],
        "FALSIFIED ALB-038: Saved embedding weights are identical to initialization"
    );
}

/// Task #111 step 4: CPU `TransformerTrainer::save_apr` writes a valid
/// APR file (row-major native format) that `AprReader` can open. This
/// is the sovereign checkpoint path used by `apr pretrain` per
/// aprender-train CLAUDE.md LAYOUT-002.
#[test]
fn save_apr_writes_readable_apr_file() {
    use aprender::serialization::apr::AprReader;
    use tempfile::NamedTempFile;

    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);

    let temp = NamedTempFile::new().expect("temp file creation should succeed");
    trainer
        .save_apr(temp.path(), "task-111-test", "LlamaForCausalLM")
        .expect("save_apr should succeed");

    // APR magic + readable by AprReader.
    let bytes = std::fs::read(temp.path()).expect("file read should succeed");
    assert!(bytes.len() > 16, "APR file should not be empty");
    let magic = &bytes[..4];
    assert!(magic == b"APR\0" || magic == b"APRN", "APR magic bytes mismatch: got {magic:?}");

    let reader = AprReader::open(temp.path()).expect("AprReader must open the file");
    // The architecture metadata key is set by the APR save path so
    // round-tripping it is the cheapest check that the file is valid.
    let arch = reader
        .get_metadata("architecture")
        .or_else(|| reader.get_metadata("arch"))
        .expect("APR file should carry an architecture metadata entry");
    assert!(arch.is_string(), "architecture metadata should be a string, got {arch:?}");
    // Read one tensor to confirm the data blob is intact.
    let _embed = reader
        .read_tensor_f32("model.embed_tokens.weight")
        .expect("APR file should round-trip embed_tokens.weight");
}

// === Task #111 step 6: INV-TRAIN-003 optimizer-state sha256 ===

/// INV-TRAIN-003 shape: the sha is a deterministic 64-char hex digest
/// even before the first training step (all AdamW buffers uninitialized).
#[test]
fn optimizer_state_sha256_is_hex_digest_on_fresh_trainer() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);
    let sha = trainer.optimizer_state_sha256();
    assert_eq!(sha.len(), 64, "sha256 hex digest must be 64 chars");
    assert!(
        sha.chars().all(|c| c.is_ascii_hexdigit()),
        "sha256 hex digest must be lowercase hex: {sha}",
    );
}

/// INV-TRAIN-003 stability: two fresh trainers produced from the same
/// config must emit identical digests (uninit AdamW state is
/// deterministic).
#[test]
fn optimizer_state_sha256_is_stable_across_fresh_trainers() {
    let a = TransformerTrainer::new(TransformerTrainConfig::new(TransformerConfig::tiny()));
    let b = TransformerTrainer::new(TransformerTrainConfig::new(TransformerConfig::tiny()));
    assert_eq!(
        a.optimizer_state_sha256(),
        b.optimizer_state_sha256(),
        "fresh AdamW optimizer state must hash to the same digest",
    );
}

// === R-084: Bitwise deterministic training (C-DETERM-001) ===

#[test]
fn test_deterministic_config_defaults() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(!config.deterministic, "deterministic should default to false");
    assert_eq!(config.seed, 42, "default seed should be 42");
}

#[test]
fn test_deterministic_config_builder() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_deterministic(true)
        .with_seed(12345);
    assert!(config.deterministic);
    assert_eq!(config.seed, 12345);
}

#[test]
fn test_deterministic_env_vars_set() {
    // O-DET-001: ReproducibilityConfig::apply() sets CUDA env vars
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_deterministic(true)
        .with_seed(99999);
    config.apply_deterministic_settings();

    assert_eq!(
        std::env::var("CUBLAS_WORKSPACE_CONFIG").unwrap_or_default(),
        ":4096:8",
        "CUBLAS_WORKSPACE_CONFIG must be :4096:8 (I-DET-001)"
    );
    assert_eq!(
        std::env::var("CUDNN_DETERMINISTIC").unwrap_or_default(),
        "1",
        "CUDNN_DETERMINISTIC must be 1 (I-DET-002)"
    );
    assert_eq!(
        std::env::var("CUDNN_BENCHMARK").unwrap_or_default(),
        "0",
        "CUDNN_BENCHMARK must be 0 (I-DET-003)"
    );
}

#[test]
fn test_deterministic_disabled_no_env_change() {
    // When deterministic=false, apply_deterministic_settings() is a no-op
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_deterministic(false);
    // Clear env first to verify it's not set
    // SAFETY: test runs single-threaded; remove_var needed to verify no-op behavior
    #[allow(clippy::disallowed_methods, unsafe_code)]
    unsafe {
        std::env::remove_var("PYTHONHASHSEED");
    };
    config.apply_deterministic_settings();
    // PYTHONHASHSEED should NOT have been set
    assert!(
        std::env::var("PYTHONHASHSEED").is_err(),
        "deterministic=false should not set PYTHONHASHSEED"
    );
}

#[test]
fn test_deterministic_training_reproducibility() {
    // F-DET-001: Two runs with same seed produce identical loss
    let config1 = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_deterministic(true)
        .with_seed(42);
    let config2 = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_deterministic(true)
        .with_seed(42);

    let mut trainer1 = TransformerTrainer::new(config1);
    let mut trainer2 = TransformerTrainer::new(config2);

    let batch = LMBatch::single(vec![1, 2, 3, 4, 5], vec![2, 3, 4, 5, 6]);

    let mut losses1 = Vec::new();
    let mut losses2 = Vec::new();

    for _ in 0..5 {
        losses1.push(trainer1.train_batch(&batch));
        losses2.push(trainer2.train_batch(&batch));
    }

    // CPU training with same init should produce identical losses
    for (i, (l1, l2)) in losses1.iter().zip(losses2.iter()).enumerate() {
        assert!(
            (l1 - l2).abs() < 1e-6,
            "Step {i}: loss mismatch {l1} vs {l2} (C-DETERM-001 violation)"
        );
    }
}

/// FALSIFY-SHIP-021 / GATE-TRAIN-006 / INV-TRAIN-006:
///
/// Two fresh `TransformerTrainer::new(cfg)` instances with the same
/// seed MUST produce identical per-step training losses for the first
/// 100 steps. Tolerance: 1e-6 absolute.
///
/// Contract: `contracts/training-loop-pretrain-v1.yaml` GATE-TRAIN-006
/// binds to AC-SHIP2-011 (AC: seed-fixed training reproducibility).
///
/// Historical motivation: deterministic CPU training is a ship-gate
/// for MODEL-2 albor. If two seeded runs diverge in the first 100
/// steps, nondeterminism has leaked into the init path, the optimizer,
/// or the loss reduction — all of which breaks the
/// reproducibility contract before we even attempt a multi-epoch
/// pretraining run.
#[test]
fn falsify_ship_021_seed_0_100_step_reproducibility() {
    let cfg_a = TransformerTrainConfig::new(TransformerConfig::tiny()).with_seed(0);
    let cfg_b = TransformerTrainConfig::new(TransformerConfig::tiny()).with_seed(0);
    let mut trainer_a = TransformerTrainer::new(cfg_a);
    let mut trainer_b = TransformerTrainer::new(cfg_b);

    // Rotate through 5 distinct batches to exercise more of the
    // forward/backward surface than a single repeated batch would —
    // the contract wants 100 DIFFERENT steps, not one batch looped.
    let batches = [
        LMBatch::single(vec![1, 2, 3, 4, 5], vec![2, 3, 4, 5, 6]),
        LMBatch::single(vec![7, 8, 9, 10, 11], vec![8, 9, 10, 11, 12]),
        LMBatch::single(vec![3, 1, 4, 1, 5], vec![1, 4, 1, 5, 9]),
        LMBatch::single(vec![2, 7, 1, 8, 2], vec![7, 1, 8, 2, 8]),
        LMBatch::single(vec![5, 5, 5, 5, 5], vec![5, 5, 5, 5, 5]),
    ];

    let mut losses_a = Vec::with_capacity(100);
    let mut losses_b = Vec::with_capacity(100);
    for step in 0..100 {
        let batch = &batches[step % batches.len()];
        losses_a.push(trainer_a.train_batch(batch));
        losses_b.push(trainer_b.train_batch(batch));
    }

    for (i, (la, lb)) in losses_a.iter().zip(losses_b.iter()).enumerate() {
        assert!(
            la.is_finite() && lb.is_finite(),
            "FALSIFY-SHIP-021 step {i}: non-finite loss (a={la}, b={lb})",
        );
        assert!(
            (la - lb).abs() <= 1e-6,
            "FALSIFY-SHIP-021 step {i}: loss divergence |{la} - {lb}| > 1e-6",
        );
    }

    // Final optimizer-state digest parity (INV-TRAIN-003 + INV-TRAIN-006):
    // the sha256 over (t, m, v) must match after 100 identical steps.
    assert_eq!(
        trainer_a.optimizer_state_sha256(),
        trainer_b.optimizer_state_sha256(),
        "FALSIFY-SHIP-021: AdamW optimizer-state sha256 diverged after 100 steps",
    );
}

/// FALSIFY-SHIP-021 negative control: different seeds MUST produce a
/// different loss trajectory. Without this counter-test, the positive
/// parity test could trivially pass via a constant-loss bug.
#[test]
fn falsify_ship_021_different_seeds_do_diverge() {
    let cfg_a = TransformerTrainConfig::new(TransformerConfig::tiny()).with_seed(0);
    let cfg_b = TransformerTrainConfig::new(TransformerConfig::tiny()).with_seed(1);
    let mut trainer_a = TransformerTrainer::new(cfg_a);
    let mut trainer_b = TransformerTrainer::new(cfg_b);

    let batch = LMBatch::single(vec![1, 2, 3, 4, 5], vec![2, 3, 4, 5, 6]);

    // 10 steps is enough for the differently-seeded init weights to
    // produce visibly different loss values on a tiny model.
    let mut any_diverged = false;
    for _ in 0..10 {
        let la = trainer_a.train_batch(&batch);
        let lb = trainer_b.train_batch(&batch);
        if (la - lb).abs() > 1e-4 {
            any_diverged = true;
        }
    }
    assert!(
        any_diverged,
        "FALSIFY-SHIP-021 counter-test: seed=0 and seed=1 produced identical loss trajectories — seed plumbing is a no-op",
    );
}

// ── Activation Checkpointing (R-021, #115) ──────────────────────────────

#[test]
fn test_checkpoint_config_segment_calculation() {
    // Verify checkpoint boundary mask calculation
    // tiny has 2 layers, 2 segments → segment_size = 1 → all layers are checkpoints
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_checkpointing(2);

    assert!(config.checkpoint_config.enabled);
    assert_eq!(config.checkpoint_config.num_segments, 2);

    let num_layers = config.model_config.num_hidden_layers;
    assert_eq!(num_layers, 2);
    let ns = config.checkpoint_config.num_segments.max(1);
    let segment_size = num_layers.div_ceil(ns);
    assert_eq!(segment_size, 1);
    let mask: Vec<bool> = (0..num_layers).map(|i| i % segment_size == 0).collect();
    assert_eq!(mask, vec![true, true]);
}

#[test]
fn test_checkpoint_config_fewer_segments() {
    // Use a config with more layers: 24 layers, 4 segments → segment_size = 6
    // Checkpoint boundary layers: 0, 6, 12, 18
    let mut model_config = TransformerConfig::tiny();
    model_config.num_hidden_layers = 24;
    let config = TransformerTrainConfig::new(model_config).with_checkpointing(4);

    let num_layers = config.model_config.num_hidden_layers;
    assert_eq!(num_layers, 24);
    let ns = config.checkpoint_config.num_segments.max(1);
    let segment_size = num_layers.div_ceil(ns);
    assert_eq!(segment_size, 6);
    let mask: Vec<bool> = (0..num_layers).map(|i| i % segment_size == 0).collect();
    // Only layers 0, 6, 12, 18 are checkpoints
    let expected: Vec<bool> = (0..24).map(|i| i % 6 == 0).collect();
    assert_eq!(mask, expected);
    assert_eq!(mask.iter().filter(|&&x| x).count(), 4);
    assert_eq!(mask.iter().filter(|&&x| !x).count(), 20);
}

#[test]
fn test_checkpoint_disabled_saves_all_layers() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());

    assert!(!config.checkpoint_config.enabled);

    // When disabled, all layers should be "checkpointed" (saved)
    let num_layers = config.model_config.num_hidden_layers;
    let mask: Vec<bool> = (0..num_layers)
        .map(|_| true) // !checkpointing → all saved
        .collect();
    assert!(mask.iter().all(|&x| x));
}

#[test]
fn test_checkpoint_with_cpu_trainer() {
    // CPU trainer with checkpointing enabled should train normally
    // (checkpointing only affects CUDA path, CPU path ignores it)
    let model_config = TransformerConfig::tiny();
    let config = TransformerTrainConfig::new(model_config.clone())
        .with_checkpointing(2)
        .with_lr(0.001)
        .with_max_seq_len(32);

    let model = Transformer::new(&model_config);
    let mut trainer = TransformerTrainer::with_model(model, config);

    let input = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
    let batch = LMBatch::from_sequences(&[input], 0, 0);

    let loss = trainer.train_batch(&batch);
    assert!(loss > 0.0, "Loss should be positive");
    assert!(loss.is_finite(), "Loss should be finite");
}

#[test]
fn test_gradient_accumulation_produces_different_weights_than_no_accum() {
    // R-038: Verify that gradient accumulation with accum_steps=2 produces
    // different weights than single-step training, proving the accumulation
    // path is actually wired (not a no-op).
    let model_config = TransformerConfig::tiny();
    let seq = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
    let batch = LMBatch::from_sequences(&[seq.clone()], 0, 0);

    // Train with accum=1 (immediate optimizer step)
    let config_no_accum =
        TransformerTrainConfig::new(model_config.clone()).with_lr(0.01).with_max_seq_len(32);
    let model1 = Transformer::new(&model_config);
    let mut trainer1 = TransformerTrainer::with_model(model1, config_no_accum);
    trainer1.train_batch(&batch);
    trainer1.train_batch(&batch);
    let weights1: Vec<f32> =
        trainer1.model().embed_tokens.weight.data().as_slice().unwrap().to_vec();

    // Train with accum=2 (deferred optimizer step)
    let config_accum = TransformerTrainConfig::new(model_config.clone())
        .with_lr(0.01)
        .with_max_seq_len(32)
        .with_accumulation_steps(2);
    let model2 = Transformer::new(&model_config);
    let mut trainer2 = TransformerTrainer::with_model(model2, config_accum);
    trainer2.train_batch(&batch);
    trainer2.train_batch(&batch);
    let weights2: Vec<f32> =
        trainer2.model().embed_tokens.weight.data().as_slice().unwrap().to_vec();

    // Weights should differ (different optimizer dynamics)
    let diff: f64 =
        weights1.iter().zip(&weights2).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs()).sum();
    assert!(diff > 1e-6, "Gradient accumulation should produce different weights (diff={diff})");
}

#[test]
fn test_per_block_gradient_accumulator_sizes() {
    // Verify PerBlockGradientAccumulator sizes match model architecture
    use super::grad_accumulator::PerBlockGradientAccumulator;

    let model_config = TransformerConfig::tiny();
    let h = model_config.hidden_size;
    let kv = model_config.num_kv_heads * model_config.head_dim();
    let i = model_config.intermediate_size;
    let sizes = PerBlockGradientAccumulator::compute_block_sizes(h, kv, i);
    let accum = PerBlockGradientAccumulator::new(
        model_config.num_hidden_layers,
        sizes,
        model_config.vocab_size,
        h,
    );
    assert_eq!(accum.num_blocks(), model_config.num_hidden_layers);
    assert_eq!(accum.lm_head_grad.len(), model_config.vocab_size * h);
    assert_eq!(accum.final_norm_grad.len(), h);
    assert_eq!(accum.embedding_grad.len(), model_config.vocab_size * h);
    assert!(!accum.has_non_finite());
}

// ============================================================================
// ENT-LoRA-001: LoRA wiring falsification tests
// ============================================================================

#[test]
fn test_ent_lora_001_config_wiring() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        16,
        32.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );

    assert!(config.is_lora());
    assert_eq!(config.lora_rank, Some(16));
    assert_eq!(config.lora_alpha, Some(32.0));
    assert_eq!(
        config.lora_target_modules.as_deref(),
        Some(&["q_proj".to_string(), "v_proj".to_string()][..])
    );
}

#[test]
fn test_ent_lora_001_no_lora_by_default() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(!config.is_lora());
    assert_eq!(config.lora_rank, None);
}

#[test]
fn test_ent_lora_001_trainer_creates_lora_layers() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        8,
        16.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );
    let trainer = TransformerTrainer::new(config);

    assert!(trainer.is_lora());
    let lora = trainer.lora_layers().expect("LoRA layers should exist");
    // 2 layers (tiny config) * 2 projections (q, v) = 4 LoRA layers
    assert_eq!(lora.len(), 4);
}

#[test]
fn test_ent_lora_001_no_lora_layers_without_config() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);

    assert!(!trainer.is_lora());
    assert!(trainer.lora_layers().is_none());
}

#[test]
fn test_ent_lora_001_lora_b_initialized_zeros() {
    // FALSIFY-LoRA-MATH-001: B must be zeros at init (ΔW = 0)
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );
    let trainer = TransformerTrainer::new(config);
    let lora = trainer.lora_layers().expect("LoRA layers should exist");

    for (i, layer) in lora.iter().enumerate() {
        let b_data = layer.lora_b().data();
        let max_b = b_data.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(max_b < 1e-10, "LoRA B[{i}] should be zeros at init, max value: {max_b}");
    }
}

#[test]
fn test_ent_lora_001_lora_forward_produces_logits() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );
    let trainer = TransformerTrainer::new(config);

    let input_ids = vec![1u32, 2, 3];
    let target_ids = vec![2u32, 3, 4];
    let (loss_val, _loss, logits) = trainer.forward_single(&input_ids, &target_ids);

    assert!(loss_val > 0.0, "Loss should be positive");
    let vocab_size = TransformerConfig::tiny().vocab_size;
    assert_eq!(logits.len(), 3 * vocab_size);
}

#[test]
fn test_ent_lora_001_lora_train_batch() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );
    let mut trainer = TransformerTrainer::new(config);

    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
    let loss = trainer.train_batch(&batch);

    assert!(loss > 0.0, "LoRA training should produce non-zero loss");
    assert_eq!(trainer.step(), 1, "Step should increment after batch");
}

#[test]
fn test_ent_lora_001_lora_updates_only_adapters() {
    // FALSIFY-LoRA-FREEZE-001: Base attention/FFN weights must NOT change during LoRA training
    // Norm weights must not change either: the saved adapter does not hold them
    let model_config = TransformerConfig::tiny();
    let config = TransformerTrainConfig::new(model_config.clone()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );

    // Snapshot named parameters before training
    let model_before = Transformer::new(&model_config);
    let named_before: Vec<(String, Vec<f32>)> = model_before
        .named_parameters()
        .into_iter()
        .map(|(name, t)| (name, t.data().to_vec()))
        .collect();

    let mut trainer = TransformerTrainer::with_model(model_before, config);

    // Train a few batches
    for _ in 0..3 {
        let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
        trainer.train_batch(&batch);
    }

    // Check named parameters
    let named_after: Vec<(String, Vec<f32>)> = trainer
        .model()
        .named_parameters()
        .into_iter()
        .map(|(name, t)| (name, t.data().to_vec()))
        .collect();

    for ((name_b, data_b), (name_a, data_a)) in named_before.iter().zip(&named_after) {
        assert_eq!(name_b, name_a);
        // Attention and FFN base weights must NOT change
        assert_eq!(data_b, data_a, "Base weight '{name_b}' changed during LoRA training");
    }
}

#[test]
fn test_ent_lora_001_with_model_creates_lora() {
    let model_config = TransformerConfig::tiny();
    let model = Transformer::new(&model_config);
    let config = TransformerTrainConfig::new(model_config).with_lora(
        8,
        16.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );
    let trainer = TransformerTrainer::with_model(model, config);

    assert!(trainer.is_lora());
    assert!(trainer.lora_layers().is_some());
}

#[test]
fn test_ent_lora_002_norm_weights_trainable() {
    // Base model (including norm weights) stays frozen during LoRA training so
    // base + saved A/B adapter reproduces the trained model.
    let model_config = TransformerConfig::tiny();
    let config = TransformerTrainConfig::new(model_config.clone()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );

    let model = Transformer::new(&model_config);
    let norm_before: Vec<f32> = model.norm.weight.data().to_vec();

    let mut trainer = TransformerTrainer::with_model(model, config);

    for _ in 0..5 {
        let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
        trainer.train_batch(&batch);
    }

    let norm_after: Vec<f32> = trainer.model().norm.weight.data().to_vec();
    assert_eq!(norm_before, norm_after, "Base norm weights must stay frozen during LoRA training");
}

#[test]
fn test_ent_lora_003_save_adapter() {
    // ENT-LoRA-003: Adapter checkpoint saves only LoRA weights
    let model_config = TransformerConfig::tiny();
    let config = TransformerTrainConfig::new(model_config).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "v_proj".to_string()],
    );

    let mut trainer = TransformerTrainer::new(config);

    // Train briefly
    let batch = LMBatch::single(vec![1, 2, 3], vec![2, 3, 4]);
    trainer.train_batch(&batch);

    // Save adapter
    let tmp_dir = std::env::temp_dir().join("test_lora_adapter_save");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    trainer.save_lora_adapter(&tmp_dir, Some("test-model")).expect("save adapter should succeed");

    // Verify PEFT files exist
    assert!(tmp_dir.join("adapter_config.json").exists());
    assert!(tmp_dir.join("adapter_model.safetensors").exists());

    // Adapter should be much smaller than full model
    let adapter_size =
        std::fs::metadata(tmp_dir.join("adapter_model.safetensors")).expect("adapter file").len();
    // Adapter for tiny model with rank=4 should be very small
    assert!(adapter_size < 100_000, "Adapter should be small, got {adapter_size} bytes");

    // Cleanup
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_ent_lora_003_save_adapter_without_lora_fails() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    let trainer = TransformerTrainer::new(config);

    let result = trainer.save_lora_adapter("/tmp/no_lora", None::<&str>);
    assert!(result.is_err(), "Saving adapter without LoRA should fail");
}

// ============================================================================
// ENT-LoRA-005: Flexible target modules
// ============================================================================

#[test]
fn test_ent_lora_005_all_linear_creates_7_layers_per_block() {
    let model_config = TransformerConfig::tiny();
    let config =
        TransformerTrainConfig::new(model_config).with_lora(4, 8.0, vec!["all_linear".to_string()]);

    let trainer = TransformerTrainer::new(config);
    let lora = trainer.lora_layers().expect("LoRA should be active");
    // tiny() has 2 layers, all_linear = 7 modules (q/k/v/o/gate/up/down)
    assert_eq!(lora.len(), 2 * 7, "Should have 14 LoRA layers (2 blocks × 7 modules)");
}

#[test]
fn test_ent_lora_005_attention_shorthand() {
    let model_config = TransformerConfig::tiny();
    let config =
        TransformerTrainConfig::new(model_config).with_lora(4, 8.0, vec!["attention".to_string()]);

    let trainer = TransformerTrainer::new(config);
    let lora = trainer.lora_layers().expect("LoRA should be active");
    // 2 layers × 4 attention modules (q/k/v/o)
    assert_eq!(lora.len(), 2 * 4);
}

#[test]
fn test_ent_lora_005_mlp_shorthand() {
    let model_config = TransformerConfig::tiny();
    let config =
        TransformerTrainConfig::new(model_config).with_lora(4, 8.0, vec!["mlp".to_string()]);

    let trainer = TransformerTrainer::new(config);
    let lora = trainer.lora_layers().expect("LoRA should be active");
    // 2 layers × 3 MLP modules (gate/up/down)
    assert_eq!(lora.len(), 2 * 3);
}

// ============================================================================
// ENT-LoRA-006: LoRA+ optimizer (separate LR for A and B)
// ============================================================================

#[test]
fn test_ent_lora_006_config_default_ratio() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!((config.lora_plus_ratio - 1.0).abs() < 1e-6, "Default ratio should be 1.0");
}

#[test]
fn test_ent_lora_006_config_with_ratio() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora_plus_ratio(16.0);
    assert!((config.lora_plus_ratio - 16.0).abs() < 1e-6);
}

// ============================================================================
// Coverage improvement: Builder methods and accessors (config.rs)
// ============================================================================

#[test]
fn test_config_with_lr_sets_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lr(0.0005);
    assert!((config.lr - 0.0005).abs() < 1e-8, "with_lr should set lr field");
}

#[test]
fn test_config_with_grad_clip_sets_base_max_grad_norm() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_grad_clip(2.5);
    assert_eq!(
        config.base.max_grad_norm,
        Some(2.5),
        "with_grad_clip should set base.max_grad_norm"
    );
}

#[test]
fn test_config_with_use_cuda_true() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_use_cuda(true);
    assert!(config.use_cuda, "with_use_cuda(true) should set use_cuda to true");
}

#[test]
fn test_config_with_use_cuda_false() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_use_cuda(false);
    assert!(!config.use_cuda, "with_use_cuda(false) should set use_cuda to false");
}

#[test]
fn test_config_with_beta2_sets_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_beta2(0.95);
    assert!((config.beta2 - 0.95).abs() < 1e-8, "with_beta2 should set beta2 field");
}

#[test]
fn test_config_with_weight_decay_sets_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_weight_decay(0.1);
    assert!(
        (config.weight_decay - 0.1).abs() < 1e-8,
        "with_weight_decay should set weight_decay field"
    );
}

#[test]
fn test_config_with_profile_interval_sets_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_profile_interval(50);
    assert_eq!(
        config.profile_interval, 50,
        "with_profile_interval should set profile_interval field"
    );
}

#[test]
fn test_config_with_profile_interval_zero_disabled() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_profile_interval(0);
    assert_eq!(config.profile_interval, 0, "profile_interval=0 means disabled");
}

#[test]
fn test_config_with_max_steps_sets_some() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_max_steps(500);
    assert_eq!(config.max_steps, Some(500), "with_max_steps should set max_steps to Some(N)");
}

#[test]
fn test_config_with_double_quantize_enabled() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_double_quantize(true);
    assert!(config.double_quantize, "with_double_quantize(true) should enable double quantization");
}

#[test]
fn test_config_with_double_quantize_disabled() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_double_quantize(false);
    assert!(
        !config.double_quantize,
        "with_double_quantize(false) should disable double quantization"
    );
}

#[test]
fn test_config_with_accumulation_steps_clamps_to_one() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_accumulation_steps(0);
    assert_eq!(config.accumulation_steps, 1, "with_accumulation_steps(0) should clamp to 1");
}

#[test]
fn test_config_with_accumulation_steps_preserves_valid() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_accumulation_steps(8);
    assert_eq!(config.accumulation_steps, 8, "with_accumulation_steps(8) should preserve value");
}

// ============================================================================
// Coverage improvement: Distributed config, accessors, defaults
// ============================================================================

#[test]
fn test_distributed_role_default_is_coordinator() {
    let role = DistributedRole::default();
    assert_eq!(role, DistributedRole::Coordinator, "Default DistributedRole should be Coordinator");
}

#[test]
fn test_distributed_backend_default_is_auto() {
    let backend = DistributedBackend::default();
    assert_eq!(backend, DistributedBackend::Auto, "Default DistributedBackend should be Auto");
}

#[test]
fn test_distributed_role_eq() {
    assert_eq!(DistributedRole::Coordinator, DistributedRole::Coordinator);
    assert_eq!(DistributedRole::Worker, DistributedRole::Worker);
    assert_ne!(DistributedRole::Coordinator, DistributedRole::Worker);
}

#[test]
fn test_distributed_backend_eq() {
    assert_eq!(DistributedBackend::Cuda, DistributedBackend::Cuda);
    assert_eq!(DistributedBackend::Wgpu, DistributedBackend::Wgpu);
    assert_eq!(DistributedBackend::Auto, DistributedBackend::Auto);
    assert_ne!(DistributedBackend::Cuda, DistributedBackend::Wgpu);
}

#[test]
fn test_distributed_role_clone() {
    let role = DistributedRole::Worker;
    let cloned = role;
    assert_eq!(role, cloned);
}

#[test]
fn test_distributed_backend_clone() {
    let backend = DistributedBackend::Cuda;
    let cloned = backend;
    assert_eq!(backend, cloned);
}

#[test]
fn test_config_with_distributed_sets_some() {
    let dist = DistributedTrainConfig {
        world_size: 4,
        rank: 1,
        local_rank: 0,
        role: DistributedRole::Worker,
        coordinator_addr: "127.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Cuda,
    };
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_distributed(dist);

    assert!(config.distributed.is_some(), "with_distributed should set distributed");
    let d = config.distributed.as_ref().expect("distributed should be Some");
    assert_eq!(d.world_size, 4);
    assert_eq!(d.rank, 1);
    assert_eq!(d.local_rank, 0);
    assert_eq!(d.role, DistributedRole::Worker);
    assert_eq!(d.backend, DistributedBackend::Cuda);
}

#[test]
fn test_config_is_distributed_false_by_default() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(!config.is_distributed(), "is_distributed() should be false by default");
}

#[test]
fn test_config_is_distributed_true_when_set() {
    let dist = DistributedTrainConfig {
        world_size: 2,
        rank: 0,
        local_rank: 0,
        role: DistributedRole::Coordinator,
        coordinator_addr: "127.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Auto,
    };
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_distributed(dist);
    assert!(
        config.is_distributed(),
        "is_distributed() should be true when distributed config is set"
    );
}

#[test]
fn test_config_world_size_default_is_one() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert_eq!(
        config.world_size(),
        1,
        "world_size() should return 1 for single-GPU (no distributed)"
    );
}

#[test]
fn test_config_world_size_from_distributed() {
    let dist = DistributedTrainConfig {
        world_size: 8,
        rank: 3,
        local_rank: 1,
        role: DistributedRole::Worker,
        coordinator_addr: "10.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Wgpu,
    };
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_distributed(dist);
    assert_eq!(config.world_size(), 8, "world_size() should return distributed world_size");
}

#[test]
fn test_config_rank_default_is_zero() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert_eq!(config.rank(), 0, "rank() should return 0 for single-GPU (no distributed)");
}

#[test]
fn test_config_rank_from_distributed() {
    let dist = DistributedTrainConfig {
        world_size: 4,
        rank: 2,
        local_rank: 0,
        role: DistributedRole::Worker,
        coordinator_addr: "127.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Auto,
    };
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_distributed(dist);
    assert_eq!(config.rank(), 2, "rank() should return distributed rank");
}

// ============================================================================
// Coverage improvement: Builder chaining and default values
// ============================================================================

#[test]
fn test_config_new_defaults() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());

    // Verify all default values from config.rs new()
    assert_eq!(config.max_seq_len, 512);
    assert_eq!(config.accumulation_steps, 1);
    assert_eq!(config.warmup_steps, 0);
    assert!((config.lr - 0.001).abs() < 1e-8);
    assert!(config.max_steps.is_none());
    assert!(config.use_cuda);
    assert!((config.beta1 - 0.9).abs() < 1e-8);
    assert!((config.beta2 - 0.999).abs() < 1e-8);
    assert!((config.weight_decay - 0.01).abs() < 1e-8);
    assert!(config.distributed.is_none());
    assert!(!config.deterministic);
    assert_eq!(config.seed, 42);
    assert_eq!(config.profile_interval, 0);
    assert!(config.lora_rank.is_none());
    assert!(config.lora_alpha.is_none());
    assert!(config.lora_target_modules.is_none());
    assert!((config.lora_plus_ratio - 1.0).abs() < 1e-8);
    assert!(!config.double_quantize);
}

#[test]
fn test_config_full_builder_chain() {
    // Test chaining ALL builder methods together
    let dist = DistributedTrainConfig {
        world_size: 2,
        rank: 1,
        local_rank: 0,
        role: DistributedRole::Worker,
        coordinator_addr: "127.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Cuda,
    };

    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_checkpointing(4)
        .with_bf16()
        .with_max_seq_len(2048)
        .with_accumulation_steps(8)
        .with_warmup_steps(200)
        .with_lr(3e-4)
        .with_grad_clip(0.5)
        .with_max_steps(10000)
        .with_use_cuda(true)
        .with_beta2(0.95)
        .with_weight_decay(0.05)
        .with_deterministic(true)
        .with_seed(12345)
        .with_profile_interval(100)
        .with_lora(16, 32.0, vec!["q_proj".to_string(), "v_proj".to_string()])
        .with_lora_plus_ratio(16.0)
        .with_double_quantize(true)
        .with_distributed(dist);

    assert!(config.checkpoint_config.enabled);
    assert_eq!(config.checkpoint_config.num_segments, 4);
    assert!(config.precision_config.is_mixed());
    assert_eq!(config.max_seq_len, 2048);
    assert_eq!(config.accumulation_steps, 8);
    assert_eq!(config.warmup_steps, 200);
    assert!((config.lr - 3e-4).abs() < 1e-8);
    assert_eq!(config.base.max_grad_norm, Some(0.5));
    assert_eq!(config.max_steps, Some(10000));
    assert!(config.use_cuda);
    assert!((config.beta2 - 0.95).abs() < 1e-8);
    assert!((config.weight_decay - 0.05).abs() < 1e-8);
    assert!(config.deterministic);
    assert_eq!(config.seed, 12345);
    assert_eq!(config.profile_interval, 100);
    assert!(config.is_lora());
    assert_eq!(config.lora_rank, Some(16));
    assert_eq!(config.lora_alpha, Some(32.0));
    assert!((config.lora_plus_ratio - 16.0).abs() < 1e-8);
    assert!(config.double_quantize);
    assert!(config.is_distributed());
    assert_eq!(config.world_size(), 2);
    assert_eq!(config.rank(), 1);
}

#[test]
fn test_config_is_lora_false_without_lora() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(!config.is_lora(), "is_lora() should be false when lora_rank is None");
}

#[test]
fn test_config_with_warmup_steps_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_warmup_steps(500);
    assert_eq!(config.warmup_steps, 500);
}

#[test]
fn test_config_with_max_seq_len_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_max_seq_len(4096);
    assert_eq!(config.max_seq_len, 4096);
}

#[test]
fn test_config_with_seed_value() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_seed(99999);
    assert_eq!(config.seed, 99999);
}

#[test]
fn test_config_with_deterministic_true() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_deterministic(true);
    assert!(config.deterministic);
}

#[test]
fn test_config_with_deterministic_false() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_deterministic(false);
    assert!(!config.deterministic);
}

#[test]
fn test_config_apply_deterministic_settings_noop_when_disabled() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_deterministic(false);
    // Should not panic and should be a no-op
    config.apply_deterministic_settings();
}

#[test]
fn test_config_apply_deterministic_settings_when_enabled() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny())
        .with_deterministic(true)
        .with_seed(777);
    config.apply_deterministic_settings();

    // Verify CUDA env vars are set
    assert_eq!(std::env::var("CUBLAS_WORKSPACE_CONFIG").unwrap_or_default(), ":4096:8");
}

#[test]
fn test_distributed_train_config_debug() {
    let dist = DistributedTrainConfig {
        world_size: 2,
        rank: 0,
        local_rank: 0,
        role: DistributedRole::Coordinator,
        coordinator_addr: "127.0.0.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Auto,
    };
    let debug_str = format!("{dist:?}");
    assert!(debug_str.contains("DistributedTrainConfig"), "Debug output should contain type name");
    assert!(debug_str.contains("world_size: 2"), "Debug output should contain world_size");
}

#[test]
fn test_distributed_train_config_clone() {
    let dist = DistributedTrainConfig {
        world_size: 4,
        rank: 2,
        local_rank: 1,
        role: DistributedRole::Worker,
        coordinator_addr: "192.168.1.1:29500".parse().expect("valid socket addr"),
        backend: DistributedBackend::Wgpu,
    };
    let cloned = dist.clone();
    assert_eq!(cloned.world_size, 4);
    assert_eq!(cloned.rank, 2);
    assert_eq!(cloned.local_rank, 1);
    assert_eq!(cloned.role, DistributedRole::Worker);
    assert_eq!(cloned.backend, DistributedBackend::Wgpu);
}

#[test]
fn test_distributed_role_debug() {
    let coordinator = format!("{:?}", DistributedRole::Coordinator);
    let worker = format!("{:?}", DistributedRole::Worker);
    assert_eq!(coordinator, "Coordinator");
    assert_eq!(worker, "Worker");
}

#[test]
fn test_distributed_backend_debug() {
    let cuda = format!("{:?}", DistributedBackend::Cuda);
    let wgpu = format!("{:?}", DistributedBackend::Wgpu);
    let auto = format!("{:?}", DistributedBackend::Auto);
    assert_eq!(cuda, "Cuda");
    assert_eq!(wgpu, "Wgpu");
    assert_eq!(auto, "Auto");
}

#[test]
fn test_config_with_lora_sets_all_fields() {
    let modules = vec![
        "q_proj".to_string(),
        "k_proj".to_string(),
        "v_proj".to_string(),
        "o_proj".to_string(),
    ];
    let config =
        TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(32, 64.0, modules.clone());

    assert_eq!(config.lora_rank, Some(32));
    assert_eq!(config.lora_alpha, Some(64.0));
    assert_eq!(config.lora_target_modules, Some(modules),);
}

#[test]
fn test_config_bf16_then_fp16_overwrites() {
    // Last precision config wins
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_bf16().with_fp16();
    assert!(config.precision_config.is_mixed());
    assert!(config.precision_config.dynamic_scaling, "fp16 should have dynamic_scaling");
}

#[test]
fn test_config_fp16_then_bf16_overwrites() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_fp16().with_bf16();
    assert!(config.precision_config.is_mixed());
    // bf16 should NOT have dynamic scaling
    assert!(!config.precision_config.dynamic_scaling, "bf16 should not have dynamic_scaling");
}

#[test]
fn test_config_with_grad_clip_overrides_default() {
    // Default TrainConfig has max_grad_norm=Some(1.0)
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert_eq!(config.base.max_grad_norm, Some(1.0));

    let config = config.with_grad_clip(5.0);
    assert_eq!(config.base.max_grad_norm, Some(5.0));
}

#[test]
fn test_config_with_use_cuda_default_true() {
    // Verify the default is true
    let config = TransformerTrainConfig::new(TransformerConfig::tiny());
    assert!(config.use_cuda, "Default use_cuda should be true");
}

// ============================================================================
// ts_* regression tests for trainer-settings / LoRA / accumulation defects
// ============================================================================

fn ts_tiny_model_config(layers: usize) -> TransformerConfig {
    let mut c = TransformerConfig::tiny();
    c.hidden_size = 16;
    c.num_attention_heads = 2;
    c.num_kv_heads = 2;
    c.intermediate_size = 32;
    c.num_hidden_layers = layers;
    c.vocab_size = 24;
    c.max_position_embeddings = 32;
    c
}

fn ts_base_cfg() -> TransformerTrainConfig {
    TransformerTrainConfig::new(ts_tiny_model_config(2))
        .with_lr(0.01)
        .with_use_cuda(false)
        .with_seed(42)
}

fn ts_lora_cfg(targets: &[&str]) -> TransformerTrainConfig {
    ts_base_cfg().with_lora(4, 8.0, targets.iter().map(|s| (*s).to_string()).collect())
}

fn ts_one_batch() -> LMBatch {
    let seqs = vec![vec![2_u32, 3, 4, 5, 6, 7], vec![8_u32, 9, 10, 11, 12, 13]];
    LMBatch::from_sequences(&seqs, 0, 1)
}

fn ts_named_weights(tr: &TransformerTrainer) -> Vec<(String, Vec<f32>)> {
    tr.model().named_parameters().into_iter().map(|(n, p)| (n, p.data().to_vec())).collect()
}

fn ts_loss_of(tr: &TransformerTrainer) -> f32 {
    tr.forward_single(&[2, 3, 4, 5, 6], &[3, 4, 5, 6, 7]).0
}

fn ts_max_weight_diff(a: &[(String, Vec<f32>)], b: &[(String, Vec<f32>)]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|((_, xs), (_, ys))| xs.iter().zip(ys).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f32, f32::max)
}

fn ts_merge_lora_into_weight(w: &mut crate::Tensor, lora: &crate::lora::LoRALayer) {
    let a = lora.lora_a().data().to_vec();
    let b = lora.lora_b().data().to_vec();
    let r = lora.rank();
    let d_in = a.len() / r;
    let d_out = b.len() / r;
    let scale = lora.scale();
    let wd = w.data_mut();
    for o in 0..d_out {
        for j in 0..d_in {
            let s: f32 = (0..r).map(|k| b[o * r + k] * a[k * d_in + j]).sum();
            wd[o * d_in + j] += scale * s;
        }
    }
}

fn ts_copy_base_weights(dst: &mut TransformerTrainer, src: &TransformerTrainer) {
    let src_vals: Vec<Vec<f32>> =
        src.model().parameters().iter().map(|p| p.data().to_vec()).collect();
    for (p, vals) in dst.model_mut().parameters_mut().into_iter().zip(src_vals) {
        p.data_mut().assign(&ndarray::Array1::from(vals));
    }
}

fn ts_merge_named_projection(
    model: &mut Transformer,
    layer_idx: usize,
    proj: &str,
    lora: &crate::lora::LoRALayer,
) {
    let block = &mut model.layers[layer_idx];
    let w = match proj {
        "q_proj" => &mut block.self_attn.w_q,
        "k_proj" => &mut block.self_attn.w_k,
        "v_proj" => &mut block.self_attn.w_v,
        "o_proj" => &mut block.self_attn.w_o,
        "gate_proj" => &mut block.ffn.w_gate,
        "up_proj" => &mut block.ffn.w_up,
        "down_proj" => &mut block.ffn.w_down,
        other => panic!("unexpected projection name '{other}'"),
    };
    ts_merge_lora_into_weight(w, lora);
}

/// TRAIN-lora-single-target-wrong-projection: requesting a single attention projection
/// (`q_proj`, `k_proj`, `v_proj`, or `o_proj`) must adapt that exact projection, not `q_proj`.
#[test]
fn ts_lora_single_target_adapts_named_projection() {
    let ids = [2_u32, 3, 4, 5, 6];
    let batch = ts_one_batch();

    for target in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        let mut tr = TransformerTrainer::new(ts_lora_cfg(&[target]));
        for _ in 0..10 {
            tr.train_batch(&batch);
        }
        let lora_layers = tr.lora_layers().expect("LoRA layers must exist");
        let max_b = lora_layers
            .iter()
            .flat_map(|l| l.lora_b().data().iter().copied().map(f32::abs))
            .fold(0.0_f32, f32::max);
        assert!(max_b > 1e-5, "precondition ({target}): adapter B must become non-zero");

        let lora_logits = tr.model().forward_with_lora(&ids, lora_layers).data().to_vec();

        let mut merged = TransformerTrainer::new(ts_lora_cfg(&[target]));
        ts_copy_base_weights(&mut merged, &tr);
        for (layer_idx, lora) in lora_layers.iter().enumerate() {
            ts_merge_named_projection(merged.model_mut(), layer_idx, target, lora);
        }
        let merged_logits = merged.model().forward(&ids).data().to_vec();
        let max_diff = merged_logits
            .iter()
            .zip(&lora_logits)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_diff < 1e-3,
            "TRAIN-lora-single-target-wrong-projection: target '{target}' adapter was not applied \
             to '{target}' (max logit diff after merging into '{target}' = {max_diff})"
        );
    }
}

/// TRAIN-lora-single-target-wrong-projection: MLP targets (`gate_proj`, `mlp`) and non-QV pairs
/// (`q_proj` + `k_proj`) must not panic and must adapt the requested projections.
#[test]
fn ts_lora_mlp_and_qk_targets_adapt_named_projections() {
    let ids = [2_u32, 3, 4, 5, 6];
    let batch = ts_one_batch();

    let cases: &[(&[&str], &[&str])] = &[
        (&["gate_proj"], &["gate_proj"]),
        (&["mlp"], &["gate_proj", "up_proj", "down_proj"]),
        (&["q_proj", "k_proj"], &["q_proj", "k_proj"]),
    ];

    for &(requested, expanded) in cases {
        let mut tr = TransformerTrainer::new(ts_lora_cfg(requested));
        for _ in 0..5 {
            tr.train_batch(&batch);
        }
        let lora_layers = tr.lora_layers().expect("LoRA layers must exist");
        let per_layer = expanded.len();
        assert_eq!(
            lora_layers.len(),
            tr.model().layers.len() * per_layer,
            "unexpected LoRA layer count for {requested:?}"
        );
        for (idx, l) in lora_layers.iter().enumerate() {
            let max_b = l.lora_b().data().iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            assert!(
                max_b > 1e-6,
                "precondition ({requested:?}): adapter[{idx}] B must become non-zero"
            );
        }

        let lora_logits = tr.model().forward_with_lora(&ids, lora_layers).data().to_vec();

        let mut merged = TransformerTrainer::new(ts_lora_cfg(requested));
        ts_copy_base_weights(&mut merged, &tr);
        for (layer_idx, chunk) in lora_layers.chunks_exact(per_layer).enumerate() {
            for (&proj, lora) in expanded.iter().zip(chunk) {
                ts_merge_named_projection(merged.model_mut(), layer_idx, proj, lora);
            }
        }
        let merged_logits = merged.model().forward(&ids).data().to_vec();
        let max_diff = merged_logits
            .iter()
            .zip(&lora_logits)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_diff < 1e-3,
            "TRAIN-lora-single-target-wrong-projection: targets {requested:?} did not adapt \
             {expanded:?} (max logit diff after merge = {max_diff})"
        );
    }
}

/// TRAIN-lora-adapter-drops-trained-norms: base model plus saved LoRA adapter must reproduce
/// the trained model (no silent loss of trained norm weights).
#[test]
fn ts_lora_adapter_reproduces_trained_model() {
    let ids = [2_u32, 3, 4, 5, 6];
    let batch = ts_one_batch();
    let cfg = ts_lora_cfg(&["q_proj", "v_proj"]);

    let mut tr = TransformerTrainer::new(cfg.clone());
    for _ in 0..15 {
        tr.train_batch(&batch);
    }
    let trained_loss = ts_loss_of(&tr);
    let trained_lora = tr.lora_layers().expect("LoRA layers must exist");
    let max_b = trained_lora
        .iter()
        .flat_map(|l| l.lora_b().data().iter().copied().map(f32::abs))
        .fold(0.0_f32, f32::max);
    assert!(max_b > 1e-5, "precondition: LoRA adapters must train");
    let trained_logits = tr.model().forward_with_lora(&ids, trained_lora).data().to_vec();

    let dir = tempfile::tempdir().expect("tempdir creation should succeed");
    tr.save_lora_adapter(dir.path(), Some("tiny-base")).expect("save_lora_adapter should succeed");
    let (_peft_cfg, saved_tensors) =
        crate::lora::load_adapter_peft(dir.path()).expect("load_adapter_peft should succeed");

    let mut fresh = TransformerTrainer::new(cfg);
    let num_layers = fresh.model().layers.len();
    let mut loaded_ab = 0_usize;
    {
        let fresh_lora = fresh.lora_layers_mut().expect("fresh LoRA layers must exist");
        for layer_idx in 0..num_layers {
            for (proj_idx, proj) in ["q_proj", "v_proj"].iter().enumerate() {
                let idx = layer_idx * 2 + proj_idx;
                let a_key = format!(
                    "base_model.model.model.layers.{layer_idx}.self_attn.{proj}.lora_A.weight"
                );
                let b_key = format!(
                    "base_model.model.model.layers.{layer_idx}.self_attn.{proj}.lora_B.weight"
                );
                if let Some((_, vals)) = saved_tensors.iter().find(|(k, _)| k == &a_key) {
                    *fresh_lora[idx].lora_a_mut() = crate::Tensor::from_vec(vals.clone(), true);
                    loaded_ab += 1;
                }
                if let Some((_, vals)) = saved_tensors.iter().find(|(k, _)| k == &b_key) {
                    *fresh_lora[idx].lora_b_mut() = crate::Tensor::from_vec(vals.clone(), true);
                    loaded_ab += 1;
                }
            }
        }
    }
    assert_eq!(loaded_ab, num_layers * 4, "all saved LoRA A/B tensors must load");

    // If the adapter also saved any non-LoRA modules (e.g. modules_to_save norms), apply them.
    for (name, vals) in &saved_tensors {
        if name.contains(".lora_A.") || name.contains(".lora_B.") {
            continue;
        }
        let stripped = name.strip_prefix("base_model.model.").unwrap_or(name);
        let param_name = stripped.replace(".modules_to_save.default", "");
        let _ = fresh
            .model_mut()
            .set_named_parameter(&param_name, crate::Tensor::from_vec(vals.clone(), false));
    }

    let rebuilt_loss = ts_loss_of(&fresh);
    let fresh_lora = fresh.lora_layers().expect("fresh LoRA layers must exist");
    let rebuilt_logits = fresh.model().forward_with_lora(&ids, fresh_lora).data().to_vec();
    let max_logit_diff = trained_logits
        .iter()
        .zip(&rebuilt_logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        (trained_loss - rebuilt_loss).abs() < 1e-4 && max_logit_diff < 1e-4,
        "TRAIN-lora-adapter-drops-trained-norms: base + saved adapter does not reproduce trained \
         model (loss {trained_loss} vs {rebuilt_loss}, max logit diff {max_logit_diff})"
    );
}

/// TRAIN-transformer-warmup-ignored: `warmup_steps` must actually scale the optimizer learning
/// rate during steps, not only `current_lr()`.
#[test]
fn ts_transformer_warmup_reaches_optimizer() {
    let batch = ts_one_batch();

    // Control: without warmup, one step moves weights substantially.
    let mut no_warmup = TransformerTrainer::new(ts_base_cfg());
    let before_ctrl = ts_named_weights(&no_warmup);
    no_warmup.train_batch(&batch);
    let move_ctrl = ts_max_weight_diff(&before_ctrl, &ts_named_weights(&no_warmup));
    assert!(move_ctrl > 1e-3, "precondition: step without warmup must move weights ({move_ctrl})");

    // Huge warmup: first step's lr is ~0 or ~1e-8, so weights must barely move.
    let mut warmup = TransformerTrainer::new(ts_base_cfg().with_warmup_steps(1_000_000));
    let before = ts_named_weights(&warmup);
    warmup.train_batch(&batch);
    let moved = ts_max_weight_diff(&before, &ts_named_weights(&warmup));
    assert!(
        moved < 1e-4,
        "TRAIN-transformer-warmup-ignored: with warmup_steps=1_000_000 a weight moved {moved} \
         (without warmup: {move_ctrl})"
    );

    // Moderate warmup over 2 steps must produce different weights than no warmup.
    let mut w_mod = TransformerTrainer::new(ts_base_cfg().with_warmup_steps(4));
    let mut w_none = TransformerTrainer::new(ts_base_cfg());
    for _ in 0..2 {
        w_mod.train_batch(&batch);
        w_none.train_batch(&batch);
    }
    assert_ne!(
        ts_named_weights(&w_mod),
        ts_named_weights(&w_none),
        "TRAIN-transformer-warmup-ignored: warmup_steps=4 produced identical weights to warmup=0"
    );
}

/// TRAIN-transformer-wd-beta-ignored: `weight_decay`, `beta2`, and `beta1` in
/// `TransformerTrainConfig` must be wired into the AdamW optimizer.
#[test]
fn ts_transformer_weight_decay_and_betas_are_used() {
    let batch = ts_one_batch();
    let run = |cfg: TransformerTrainConfig| {
        let mut tr = TransformerTrainer::new(cfg);
        for _ in 0..3 {
            tr.train_batch(&batch);
        }
        ts_named_weights(&tr)
    };

    let base = run(ts_base_cfg());
    let wd = run(ts_base_cfg().with_weight_decay(10.0));
    let b2 = run(ts_base_cfg().with_beta2(0.5));
    let mut c_b1 = ts_base_cfg();
    c_b1.beta1 = 0.1;
    let b1 = run(c_b1);

    assert_ne!(
        base, wd,
        "TRAIN-transformer-wd-beta-ignored: with_weight_decay(10.0) had no effect"
    );
    assert_ne!(base, b2, "TRAIN-transformer-wd-beta-ignored: with_beta2(0.5) had no effect");
    assert_ne!(base, b1, "TRAIN-transformer-wd-beta-ignored: config.beta1=0.1 had no effect");
}

/// TRAIN-transformer-last-partial-window: `train_epoch` must flush a trailing partial gradient
/// accumulation window instead of silently discarding it.
#[test]
fn ts_transformer_accumulation_flushes_last_partial_window() {
    let batch = ts_one_batch();

    // Fewer batches than accumulation_steps (3 < 4): must flush 1 step and update weights.
    let mut tr = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(4));
    let before = ts_named_weights(&tr);
    let loss = tr.train_epoch(&[batch.clone(), batch.clone(), batch.clone()]);
    assert!(loss > 0.0 && loss.is_finite(), "epoch loss must be positive and finite");
    assert_eq!(
        tr.step(),
        1,
        "TRAIN-transformer-last-partial-window: 3 batches with accumulation_steps=4 performed {} \
         optimizer steps (expected 1)",
        tr.step()
    );
    assert_ne!(
        before,
        ts_named_weights(&tr),
        "TRAIN-transformer-last-partial-window: epoch reported loss {loss} but left weights unchanged"
    );

    // One full window + 1 trailing batch (5 with accumulation_steps=4): must perform 2 steps.
    let mut tr4 = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(4));
    let mut tr5 = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(4));
    tr4.train_epoch(&[batch.clone(), batch.clone(), batch.clone(), batch.clone()]);
    tr5.train_epoch(&[batch.clone(), batch.clone(), batch.clone(), batch.clone(), batch]);
    assert_eq!(tr4.step(), 1, "4 batches with accumulation_steps=4 must perform 1 step");
    assert_eq!(
        tr5.step(),
        2,
        "TRAIN-transformer-last-partial-window: 5 batches with accumulation_steps=4 must flush \
         the 5th batch as step 2"
    );
    assert_ne!(
        ts_named_weights(&tr4),
        ts_named_weights(&tr5),
        "TRAIN-transformer-last-partial-window: trailing 5th batch was silently discarded"
    );
}

/// TRAIN-transformer-loss-divided-by-accum: reported `train_batch`, `train_epoch`, and recorded
/// step loss must not be divided by `accumulation_steps`.
#[test]
fn ts_transformer_reported_loss_independent_of_accumulation() {
    let batch = ts_one_batch();

    let mut tr1 = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(1));
    let mut tr4 = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(4));

    let loss1 = tr1.train_batch(&batch);
    let loss4 = tr4.train_batch(&batch);

    assert!(loss1 > 0.1 && loss1.is_finite(), "precondition: base loss must be positive ({loss1})");
    assert!(
        (loss1 - loss4).abs() < 1e-5,
        "TRAIN-transformer-loss-divided-by-accum: train_batch loss depends on accumulation_steps \
         (accum=1 -> {loss1}, accum=4 -> {loss4})"
    );

    // Full accumulation window of 4 identical batches (all evaluated on identical initial weights).
    let mut tr4_epoch = TransformerTrainer::new(ts_base_cfg().with_accumulation_steps(4));
    let epoch_loss4 = tr4_epoch.train_epoch(&[batch.clone(), batch.clone(), batch.clone(), batch]);
    assert!(
        (loss1 - epoch_loss4).abs() < 1e-5,
        "TRAIN-transformer-loss-divided-by-accum: train_epoch loss depends on accumulation_steps \
         (accum=1 -> {loss1}, accum=4 -> {epoch_loss4})"
    );
    assert_eq!(tr4_epoch.metrics.losses.len(), 1, "expected 1 recorded optimizer step loss");
    assert!(
        (loss1 - tr4_epoch.metrics.losses[0]).abs() < 1e-5,
        "TRAIN-transformer-loss-divided-by-accum: recorded step loss {} != mean loss {loss1}",
        tr4_epoch.metrics.losses[0]
    );
}

/// TRAIN-lora-single-target-wrong-projection: a target the forward pass cannot
/// apply is refused instead of training nothing under that name.
#[test]
#[should_panic(expected = "Unsupported LoRA target module")]
fn ts_lora_unsupported_target_is_refused() {
    let config = TransformerTrainConfig::new(TransformerConfig::tiny()).with_lora(
        4,
        8.0,
        vec!["q_proj".to_string(), "lm_head".to_string()],
    );
    let _trainer = TransformerTrainer::new(config);
}
