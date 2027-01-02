//! B2: Response-only loss contract integration tests (#8633, F-INST-002).
//!
//! Exercises `InstructPipeline` (`train_step`, `evaluate`, and
//! `compute_causal_lm_loss`) directly without mocks to pin:
//! - prompt tokens (`0..prompt_len`) contribute zero loss and zero gradient;
//! - response tokens (`prompt_len..`) contribute non-zero loss and gradient;
//! - edge cases (`prompt_len == 0`, `prompt_len >= seq_len`, empty response,
//!   `max_seq_len == 0`, empty/inverted windows) fail safely without panic or NaN.

use entrenar::finetune::{InstructConfig, InstructPipeline};
use entrenar::transformer::TransformerConfig;

const FROZEN_LR: f32 = 1e-30;
const LORA_DRIFT_BOUND: f32 = 1e-25;

fn pipeline_with(learning_rate: f32, max_seq_len: usize) -> InstructPipeline {
    let model_config = TransformerConfig::tiny();
    let instruct_config = InstructConfig {
        lora_rank: 4,
        learning_rate,
        max_seq_len,
        gradient_clip_norm: None,
        ..InstructConfig::default()
    };
    InstructPipeline::new(&model_config, instruct_config).expect("create instruct pipeline")
}

fn lora_snapshot(pipeline: &InstructPipeline) -> Vec<Vec<f32>> {
    pipeline
        .lora_layers()
        .iter()
        .flat_map(|layer| [layer.lora_a(), layer.lora_b()])
        .map(|tensor| tensor.data().iter().copied().collect())
        .collect()
}

fn max_lora_drift(before: &[Vec<f32>], after: &[Vec<f32>]) -> f32 {
    before
        .iter()
        .zip(after)
        .flat_map(|(b, a)| b.iter().zip(a).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f32, f32::max)
}

fn row_argmax_argmin(row: &[f32]) -> (u32, u32) {
    let mut best = (0usize, f32::NEG_INFINITY);
    let mut worst = (0usize, f32::INFINITY);
    for (idx, &val) in row.iter().enumerate() {
        if val > best.1 {
            best = (idx, val);
        }
        if val < worst.1 {
            worst = (idx, val);
        }
    }
    (best.0 as u32, worst.0 as u32)
}

fn build_optimal_two_token_response(pipeline: &InstructPipeline, prompt: &[u32]) -> Vec<u32> {
    let vocab_size = pipeline.model_config().vocab_size;

    let mut ids_0 = prompt.to_vec();
    ids_0.push(0);
    let logits_0 =
        pipeline.cpu_model().expect("cpu model").forward_with_lora(&ids_0, pipeline.lora_layers());
    let data_0 = logits_0.data();
    let slice_0 = data_0.as_slice().expect("contiguous logits_0");
    let pos_0 = prompt.len() - 1;
    let (r0, _) = row_argmax_argmin(&slice_0[pos_0 * vocab_size..(pos_0 + 1) * vocab_size]);

    let mut ids_1 = prompt.to_vec();
    ids_1.extend_from_slice(&[r0, 0]);
    let logits_1 =
        pipeline.cpu_model().expect("cpu model").forward_with_lora(&ids_1, pipeline.lora_layers());
    let data_1 = logits_1.data();
    let slice_1 = data_1.as_slice().expect("contiguous logits_1");
    let pos_1 = prompt.len();
    let (r1, _) = row_argmax_argmin(&slice_1[pos_1 * vocab_size..(pos_1 + 1) * vocab_size]);

    vec![r0, r1]
}

#[test]
fn compute_causal_lm_loss_prompt_targets_have_zero_loss_and_zero_gradient() {
    let seq_len = 10usize;
    let prompt_len = 6usize;
    let vocab_size = 16usize;
    let loss_start = prompt_len - 1;
    let loss_end = seq_len - 1;

    let logits: Vec<f32> = (0..seq_len * vocab_size)
        .map(|i| ((i % vocab_size) as f32 - 7.5) * 0.3 + (i / vocab_size) as f32 * 0.05)
        .collect();

    let full_ids_a = vec![1_u32, 2, 3, 4, 5, 6, 10, 11, 12, 13];
    let full_ids_b = vec![14_u32, 15, 0, 9, 8, 7, 10, 11, 12, 13];

    let (loss_a, grad_a) = InstructPipeline::compute_causal_lm_loss(
        &logits,
        &full_ids_a,
        loss_start,
        loss_end,
        vocab_size,
    );
    let (loss_b, grad_b) = InstructPipeline::compute_causal_lm_loss(
        &logits,
        &full_ids_b,
        loss_start,
        loss_end,
        vocab_size,
    );

    assert!(
        (loss_a - loss_b).abs() < 1e-12,
        "changing prompt tokens must not change loss: {loss_a} vs {loss_b}"
    );
    assert_eq!(loss_a.to_bits(), loss_b.to_bits());
    assert_eq!(grad_a, grad_b);

    assert!(
        grad_a[..loss_start * vocab_size].iter().all(|&g| g == 0.0),
        "all prompt-position logit gradients must be exactly 0.0"
    );
    assert!(
        grad_a[(seq_len - 1) * vocab_size..].iter().all(|&g| g == 0.0),
        "terminal logit position without a next token must have 0.0 gradient"
    );

    for pos in loss_start..loss_end {
        let row_grad = &grad_a[pos * vocab_size..(pos + 1) * vocab_size];
        assert!(
            row_grad.iter().any(|&g| g.abs() > 1e-6),
            "response position {pos} must receive non-zero gradient"
        );
    }

    let mut full_ids_changed_first_resp = full_ids_a.clone();
    full_ids_changed_first_resp[prompt_len] = 0;
    let (loss_first, _) = InstructPipeline::compute_causal_lm_loss(
        &logits,
        &full_ids_changed_first_resp,
        loss_start,
        loss_end,
        vocab_size,
    );
    assert!(
        (loss_a - loss_first).abs() > 1e-3,
        "changing first response token must change loss: {loss_a} vs {loss_first}"
    );

    let mut full_ids_changed_last_resp = full_ids_a;
    full_ids_changed_last_resp[seq_len - 1] = 1;
    let (loss_last, _) = InstructPipeline::compute_causal_lm_loss(
        &logits,
        &full_ids_changed_last_resp,
        loss_start,
        loss_end,
        vocab_size,
    );
    assert!(
        (loss_a - loss_last).abs() > 1e-3,
        "changing last response token must change loss: {loss_a} vs {loss_last}"
    );
}

#[test]
fn train_step_and_evaluate_score_response_only_not_full_sequence() {
    let mut pipeline = pipeline_with(1e-2, 64);
    let prompt: Vec<u32> = (1..=8).collect();
    let response = build_optimal_two_token_response(&pipeline, &prompt);
    let full_ids: Vec<u32> = prompt.iter().chain(&response).copied().collect();
    let vocab_size = pipeline.model_config().vocab_size;

    let logits = pipeline
        .cpu_model()
        .expect("cpu model")
        .forward_with_lora(&full_ids, pipeline.lora_layers());
    let logits_data = logits.data();
    let logits_slice = logits_data.as_slice().expect("contiguous logits");

    let loss_start = prompt.len() - 1;
    let loss_end = full_ids.len() - 1;
    let (expected_loss, _) = InstructPipeline::compute_causal_lm_loss(
        logits_slice,
        &full_ids,
        loss_start,
        loss_end,
        vocab_size,
    );
    let (mutant_full_seq_loss, _) =
        InstructPipeline::compute_causal_lm_loss(logits_slice, &full_ids, 0, loss_end, vocab_size);
    let (mutant_shifted_loss, _) = InstructPipeline::compute_causal_lm_loss(
        logits_slice,
        &full_ids,
        prompt.len() - 2,
        full_ids.len() - 2,
        vocab_size,
    );

    let eval_res =
        pipeline.evaluate(std::slice::from_ref(&prompt), std::slice::from_ref(&response));
    assert_eq!(eval_res.total_response_tokens, response.len());
    assert!(
        (eval_res.avg_loss - expected_loss).abs() < 1e-6,
        "evaluate loss must match response-only window: {} vs {expected_loss}",
        eval_res.avg_loss
    );

    let before = lora_snapshot(&pipeline);
    let step_res = pipeline.train_step(&prompt, &response).expect("train_step");
    let drift = max_lora_drift(&before, &lora_snapshot(&pipeline));

    assert_eq!(step_res.num_response_tokens, response.len());
    assert!(
        (step_res.loss - expected_loss).abs() < 1e-6,
        "train_step loss must match response-only window: {} vs {expected_loss}",
        step_res.loss
    );
    assert!(
        (step_res.loss - mutant_full_seq_loss).abs() > 1e-3,
        "response-only loss ({}) must differ from full-sequence mutant ({mutant_full_seq_loss})",
        step_res.loss
    );
    assert!(
        (step_res.loss - mutant_shifted_loss).abs() > 1e-3,
        "response-only loss ({}) must differ from shifted-window mutant ({mutant_shifted_loss})",
        step_res.loss
    );
    assert!(drift > 1e-6, "response loss must produce non-zero LoRA weight updates: drift={drift}");
}

#[test]
fn train_step_changing_response_target_strictly_changes_loss_with_frozen_lr() {
    let mut pipeline = pipeline_with(FROZEN_LR, 64);
    let prompt: Vec<u32> = (1..=8).collect();
    let prefix: Vec<u32> = prompt.iter().copied().chain([100, 101]).collect();
    let vocab_size = pipeline.model_config().vocab_size;

    let mut probe_ids = prefix.clone();
    probe_ids.push(0);
    let logits = pipeline
        .cpu_model()
        .expect("cpu model")
        .forward_with_lora(&probe_ids, pipeline.lora_layers());
    let logits_data = logits.data();
    let logits_slice = logits_data.as_slice().expect("contiguous logits");
    let last_pos = probe_ids.len() - 2;
    let (best_tok, worst_tok) =
        row_argmax_argmin(&logits_slice[last_pos * vocab_size..(last_pos + 1) * vocab_size]);

    let response_best = vec![100, 101, best_tok];
    let response_worst = vec![100, 101, worst_tok];
    let before = lora_snapshot(&pipeline);

    let first = pipeline.train_step(&prompt, &response_best).expect("train_step best 1");
    let repeat = pipeline.train_step(&prompt, &response_best).expect("train_step best 2");
    let worst = pipeline.train_step(&prompt, &response_worst).expect("train_step worst");
    let drift = max_lora_drift(&before, &lora_snapshot(&pipeline));

    assert!(drift < LORA_DRIFT_BOUND, "frozen LR moved LoRA by {drift}");
    assert_eq!(first.num_response_tokens, response_best.len());
    assert_eq!(first.loss.to_bits(), repeat.loss.to_bits());
    assert!(
        (worst.loss - first.loss).abs() > 1e-3,
        "changing last response token must strictly change loss: {} vs {}",
        first.loss,
        worst.loss
    );
}

#[test]
fn edge_cases_prompt_len_zero_overflow_and_empty_response() {
    let mut pipeline = pipeline_with(1e-2, 8);
    let before = lora_snapshot(&pipeline);

    // 1. Empty response -> zero scored tokens, zero loss, zero parameter update.
    let empty_resp_step = pipeline.train_step(&[1, 2, 3], &[]).expect("empty response");
    assert_eq!(empty_resp_step.num_response_tokens, 0);
    assert_eq!(empty_resp_step.loss, 0.0);
    assert_eq!(empty_resp_step.perplexity, 1.0);

    let empty_resp_eval = pipeline.evaluate(&[vec![1, 2, 3]], &[vec![]]);
    assert_eq!(empty_resp_eval.total_response_tokens, 0);
    assert_eq!(empty_resp_eval.avg_loss, 0.0);
    assert_eq!(empty_resp_eval.perplexity, 1.0);

    // 2. prompt_len >= max_seq_len -> response truncated away, zero loss, zero update.
    let overflow_step = pipeline.train_step(&[1; 10], &[10, 11, 12]).expect("prompt overflow");
    assert_eq!(overflow_step.num_response_tokens, 0);
    assert_eq!(overflow_step.loss, 0.0);
    assert_eq!(overflow_step.perplexity, 1.0);

    let overflow_eval = pipeline.evaluate(&[vec![1; 8]], &[vec![10, 11, 12]]);
    assert_eq!(overflow_eval.total_response_tokens, 0);
    assert_eq!(overflow_eval.avg_loss, 0.0);
    assert_eq!(overflow_eval.perplexity, 1.0);

    // 3. prompt_len == 0 with single response token -> cannot form (input, target) pair.
    let single_step = pipeline.train_step(&[], &[42]).expect("single token");
    assert_eq!(single_step.num_response_tokens, 0);
    assert_eq!(single_step.loss, 0.0);
    assert_eq!(single_step.perplexity, 1.0);

    let single_eval = pipeline.evaluate(&[vec![]], &[vec![42]]);
    assert_eq!(single_eval.total_response_tokens, 0);
    assert_eq!(single_eval.avg_loss, 0.0);
    assert_eq!(single_eval.perplexity, 1.0);

    assert_eq!(
        max_lora_drift(&before, &lora_snapshot(&pipeline)),
        0.0,
        "skipped/unscored samples must produce zero LoRA parameter update"
    );

    // 4. prompt_len == 0 with multi-token response -> scores response_len - 1 tokens safely.
    let zero_prompt_step = pipeline.train_step(&[], &[10, 11, 12, 13]).expect("prompt_len 0");
    assert_eq!(zero_prompt_step.num_response_tokens, 3);
    assert!(zero_prompt_step.loss.is_finite() && zero_prompt_step.loss > 0.0);

    let zero_prompt_eval = pipeline.evaluate(&[vec![]], &[vec![10, 11, 12, 13]]);
    assert_eq!(zero_prompt_eval.total_response_tokens, 3);
    assert!(zero_prompt_eval.avg_loss.is_finite() && zero_prompt_eval.avg_loss > 0.0);

    // 5. max_seq_len == 0 -> safe no-op without panic or NaN in both train_step and evaluate.
    let mut zero_seq_pipeline = pipeline_with(1e-2, 0);
    let zero_seq_step = zero_seq_pipeline.train_step(&[1, 2], &[3, 4]).expect("max_seq_len 0");
    assert_eq!(zero_seq_step.num_response_tokens, 0);
    assert_eq!(zero_seq_step.loss, 0.0);
    assert_eq!(zero_seq_step.perplexity, 1.0);

    let zero_seq_eval = zero_seq_pipeline.evaluate(&[vec![1, 2]], &[vec![3, 4]]);
    assert_eq!(zero_seq_eval.total_response_tokens, 0);
    assert_eq!(zero_seq_eval.avg_loss, 0.0);
    assert_eq!(zero_seq_eval.perplexity, 1.0);
}

#[test]
fn compute_causal_lm_loss_edge_cases_fail_safe() {
    let vocab_size = 8usize;

    let (loss_empty, grad_empty) =
        InstructPipeline::compute_causal_lm_loss(&[], &[], 0, 0, vocab_size);
    assert_eq!(loss_empty, 0.0);
    assert!(grad_empty.is_empty());

    let logits = vec![0.25_f32; 4 * vocab_size];
    let ids = vec![0_u32, 1, 2, 3];

    let (loss_equal, grad_equal) =
        InstructPipeline::compute_causal_lm_loss(&logits, &ids, 2, 2, vocab_size);
    assert_eq!(loss_equal, 0.0);
    assert!(grad_equal.iter().all(|&g| g == 0.0));

    let (loss_inverted, grad_inverted) =
        InstructPipeline::compute_causal_lm_loss(&logits, &ids, 3, 1, vocab_size);
    assert_eq!(loss_inverted, 0.0);
    assert!(grad_inverted.iter().all(|&g| g == 0.0));

    let (loss_clamped, grad_clamped) =
        InstructPipeline::compute_causal_lm_loss(&logits, &ids, 1, 99, vocab_size);
    assert!(loss_clamped.is_finite() && loss_clamped > 0.0);
    assert_eq!(grad_clamped.len(), 4 * vocab_size);
    assert!(grad_clamped[..vocab_size].iter().all(|&g| g == 0.0));
}
