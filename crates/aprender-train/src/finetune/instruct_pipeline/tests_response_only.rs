//! Response-only loss contract (F-INST-002), #8633 B2.
//!
//! The causal LM loss must score response tokens and nothing else. The count of
//! scored tokens is observable from `train_step`, so a loss window that starts
//! at the prompt (`loss_start = 0`) fails here: it would score `prompt + response - 1`
//! positions.

use super::*;

fn tiny_pipeline(max_seq_len: usize) -> InstructPipeline {
    let model_config = TransformerConfig::tiny();
    let instruct_config = InstructConfig {
        lora_rank: 4,
        max_seq_len,
        gradient_clip_norm: None,
        ..InstructConfig::default()
    };
    InstructPipeline::new(&model_config, instruct_config).expect("pipeline")
}

#[test]
fn response_only_loss_scores_exactly_the_response_tokens() {
    for (prompt_len, response_len) in [(10_usize, 10_usize), (1, 3), (12, 1)] {
        let mut pipeline = tiny_pipeline(64);
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|t| 1 + t).collect();
        let response: Vec<u32> = (0..response_len as u32).map(|t| 100 + t).collect();

        let result = pipeline.train_step(&prompt, &response).expect("train_step");

        assert_eq!(
            result.num_response_tokens, response_len,
            "prompt_len={prompt_len} response_len={response_len}: scored {} tokens; \
             prompt tokens must be masked out of the loss",
            result.num_response_tokens
        );
    }
}

#[test]
fn response_only_loss_is_finite_and_positive_with_long_prompt() {
    let mut pipeline = tiny_pipeline(64);
    let prompt: Vec<u32> = (1..=40).collect();
    let response: Vec<u32> = (100..104).collect();

    let result = pipeline.train_step(&prompt, &response).expect("train_step");

    assert_eq!(result.num_response_tokens, response.len());
    assert!(result.loss.is_finite() && result.loss > 0.0, "loss={}", result.loss);
}

/// Learning rate small enough that one `train_step` moves every LoRA parameter by at
/// most about 1e-30 (AdamW's first step is about `lr` in size), while still satisfying
/// AdamW's `lr > 0` precondition. The base transformer is never updated by `train_step`.
const FROZEN_LR: f32 = 1e-30;

/// Largest LoRA parameter movement the drift check accepts for one or two frozen steps.
const LORA_DRIFT_BOUND: f32 = 1e-25;

/// Same tiny pipeline with a frozen learning rate, so `train_step` reports every loss
/// from one fixed parameter state.
fn frozen_pipeline(max_seq_len: usize) -> InstructPipeline {
    let model_config = TransformerConfig::tiny();
    let instruct_config = InstructConfig {
        lora_rank: 4,
        learning_rate: FROZEN_LR,
        max_seq_len,
        gradient_clip_norm: None,
        ..InstructConfig::default()
    };
    InstructPipeline::new(&model_config, instruct_config).expect("pipeline")
}

/// Every LoRA `lora_a` and `lora_b` value, in layer order.
fn lora_snapshot(pipeline: &InstructPipeline) -> Vec<Vec<f32>> {
    pipeline
        .lora_layers()
        .iter()
        .flat_map(|layer| [layer.lora_a(), layer.lora_b()])
        .map(|tensor| tensor.data().iter().copied().collect::<Vec<f32>>())
        .collect()
}

/// Largest absolute change of any LoRA parameter between two snapshots.
fn max_lora_drift(before: &[Vec<f32>], after: &[Vec<f32>]) -> f32 {
    before
        .iter()
        .zip(after)
        .flat_map(|(b, a)| b.iter().zip(a).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f32, f32::max)
}

/// Control: identical inputs from an identical state give a bit-identical loss.
#[test]
fn response_only_loss_identical_inputs_give_identical_loss() {
    let mut pipeline = frozen_pipeline(64);
    let prompt: Vec<u32> = (1..=10).collect();
    let response: Vec<u32> = (100..110).collect();
    let before = lora_snapshot(&pipeline);

    let first = pipeline.train_step(&prompt, &response).expect("train_step");
    let drift_after_first = max_lora_drift(&before, &lora_snapshot(&pipeline));
    assert!(drift_after_first < LORA_DRIFT_BOUND, "frozen step moved LoRA by {drift_after_first}");

    let second = pipeline.train_step(&prompt, &response).expect("train_step");
    let drift_after_second = max_lora_drift(&before, &lora_snapshot(&pipeline));
    assert!(
        drift_after_second < LORA_DRIFT_BOUND,
        "frozen steps moved LoRA by {drift_after_second}"
    );

    assert_eq!(
        first.loss.to_bits(),
        second.loss.to_bits(),
        "identical inputs must give an identical loss"
    );
}

/// Pins WHICH positions are scored. The last response token is the target of the final
/// scored position (the window is `pos` in `[prompt_len - 1, seq_len - 1)`, target
/// `full_ids[pos + 1]`), so changing it must change the loss. A window shifted one
/// position into the prompt (`loss_start = prompt_len - 2`, `loss_end = seq_len - 2`)
/// keeps the scored count but never reads that token, and the loss would not move.
#[test]
fn response_only_loss_depends_on_last_response_token() {
    let mut pipeline = frozen_pipeline(64);
    let prompt: Vec<u32> = (1..=10).collect();
    let response_a: Vec<u32> = (100..110).collect();
    let mut response_b = response_a.clone();
    *response_b.last_mut().expect("non-empty response") = 500;
    let before = lora_snapshot(&pipeline);

    let a = pipeline.train_step(&prompt, &response_a).expect("train_step");
    let drift_a = max_lora_drift(&before, &lora_snapshot(&pipeline));
    assert!(drift_a < LORA_DRIFT_BOUND, "run A moved LoRA by {drift_a}");

    let b = pipeline.train_step(&prompt, &response_b).expect("train_step");
    let drift_b = max_lora_drift(&before, &lora_snapshot(&pipeline));
    assert!(drift_b < LORA_DRIFT_BOUND, "run B did not start from run A's state: drift {drift_b}");

    assert_eq!(a.num_response_tokens, b.num_response_tokens);
    assert!(
        (a.loss - b.loss).abs() > 1e-6,
        "changing the last response token did not change the loss ({} vs {}): \
         the final response token is not scored",
        a.loss,
        b.loss
    );
}

#[test]
fn qwen4_response_only_loss_masks_prompt_and_scores_thinking_and_response() {
    use crate::finetune::instruct_corpus::{parse_instruct_line, InstructChatTemplate};
    let j = r#"{"instruction":"q","response":"<think>\nA\n</think>\n\n4","system":"S"}"#;
    let s = parse_instruct_line(j).expect("s");
    let (p, r) = InstructChatTemplate::Qwen4Exp.format(&s).expect("q4");
    assert!(p.ends_with("<|im_start|>assistant\n") && r.starts_with("<think>\nA\n</think>\n\n4"));
    let mut pipe = frozen_pipeline(512);
    let (pi, ri) = (pipe.tokenize(&p), pipe.tokenize(&r));
    assert_eq!(pipe.train_step(&pi, &ri).expect("step").num_response_tokens, ri.len());
    let full: Vec<u32> = pi.iter().chain(&ri).copied().collect();
    let v = pipe.model.config().vocab_size;
    let w = super::training::cpu_loss_window(pi.len(), ri.len(), 512);
    let mut logits = vec![0.1_f32; full.len() * v];
    let ce =
        |l: &[f32]| InstructPipeline::compute_causal_lm_loss(l, &full, w.loss_start, w.loss_end, v);
    let (base, grad) = ce(&logits);
    assert!(grad[..w.loss_start * v].iter().all(|&g| g == 0.0));
    (0..w.loss_start).for_each(|k| logits[k * v] += 5.0);
    assert_eq!(ce(&logits).0.to_bits(), base.to_bits());
    for pos in [w.loss_start, w.loss_end - 1] {
        logits[pos * v] += 5.0;
        assert!((ce(&logits).0 - base).abs() > 1e-4);
        logits[pos * v] -= 5.0;
    }
}
