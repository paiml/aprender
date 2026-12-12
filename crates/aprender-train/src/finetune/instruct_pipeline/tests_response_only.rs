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
